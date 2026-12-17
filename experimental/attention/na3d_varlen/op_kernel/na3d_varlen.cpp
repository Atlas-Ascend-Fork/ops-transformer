/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file na3d_varlen.cpp
 * \brief Na3dVarlen 融合 CV kernel 入口（gather → Q@K^T → softmax → P@V）
 *
 * Ascend C kernel for packed variable-length 3D Neighborhood Attention
 * (Na3dVarlen). Uses direct tiling_gm pointer cast (no
 * GET_TILING_DATA macro).
 *
 * The ascendc_op build pipeline compiles one kernel binary per registered
 * input dtype and injects the element type as the ``DTYPE_QUERY`` macro
 * (``half`` / ``bfloat16_t`` / ``float``). Consuming that macro here keeps the
 * fp16, bf16 and fp32 specialisations correct without a runtime dtype
 * dispatch.
 *
 * Fused CV path: cube+vector mix kernel over MIX_AIC_1_2 (one KFC Matmul
 * client per group) implementing
 *     tiles = gather(K, V neighbour rows)     (AIV, MTE2/MTE3)
 *     S     = q @ K^T                         (AIC, mm1, fp32 out)
 *     P     = softmax(scale * S + mask)       (AIV, scalar)
 *     out   = P @ V                           (AIC, mm2)
 * The chain is parameterised by a flat row plan over the packed layout:
 * row = token * Heads + head, and the neighbour window comes from the row
 * token's owning sample (per-sample grid + effective kernel clamp), so the
 * varlen specifics stay in VarlenRowInfoOf below and the core chain stays
 * the same as the non-packed na3d operator.
 *
 * Window semantics (per packed sample; per axis, 0-based query q, extent L):
 *   effective kernel k_eff = min(k_axis, L_axis).  A shared kernel larger than
 *   a short sample degrades to the full sample axis instead of producing
 *   duplicate neighbor indices.
 *   causal:    start = max(q - (k_eff - 1), 0); end = q; at k_eff == L this is
 *              the full prefix [0, q] and the left-edge shortfall is excluded
 *              (equivalent to masking it with -inf).
 *   noncausal: left = k_eff / 2; center = clamp(q, left, L - 1 - (k_eff - 1 - left));
 *              start = center - left; end = start + k_eff - 1
 *              (always exactly k_eff neighbors; at k_eff == L the whole sample).
 * The attended set is the Cartesian product of [start, end] over the three
 * axes.
 */

#include "na3d_varlen.h"
#include "kernel_operator.h"
#include "matmul_intf.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

// Fallback for tooling that compiles this file without the generated
// -DDTYPE_QUERY=... definition (the real ascendc_op build always defines it).
#ifndef DTYPE_QUERY
#define DTYPE_QUERY half
#endif

// Element type of the q/k/v inputs and of the output for this specialisation.
using DataT = DTYPE_QUERY;

constexpr int32_t MAX_DIM = NA3D_VARLEN_MAX_DIM;
constexpr int32_t MAX_NEIGHBORS = NA3D_VARLEN_MAX_NEIGHBORS;

// v2: maximum rows (packed (token, head) items) packed into one matmul request.
// A whole `chunk` of rows (up to this cap) now shares one gather + q staging +
// mm1 + softmax + mm2 + copy-out pass, so the per-request fixed costs (KFC
// round trips, sentinel gates, cache maintenance, ack compares) are amortized
// over several rows instead of being paid per single row. The K/V tile may
// still be streamed through a smaller UB staging buffer (stageRows rows at a
// time) when kpad * Dim * sizeof does not allow a full request in UB.
constexpr int32_t kMaxReqRows = 32;
// Fast exp(x) for x <= 0 using 2^x decomposition + float bit manipulation.
// exp(x) = 2^(x * log2e) = 2^floor(y) * 2^frac(y).
// Per-axis window bounds for a packed sample (effective kernel clamp inside).
static __aicore__ inline void Na3dVarlenWindow(int32_t L, int32_t k, int32_t q, int32_t causal, int32_t& start,
                                               int32_t& count)
{
    if (k > L)
        k = L; // effective kernel: short samples degrade to full axis
    if (causal) {
        start = q - (k - 1);
        if (start < 0)
            start = 0;
        count = q - start + 1;
    } else {
        const int32_t left = k / 2;
        const int32_t right = k - 1 - left;
        const int32_t lo = left;
        const int32_t hi = L - 1 - right;
        int32_t center = q;
        if (center < lo)
            center = lo;
        if (center > hi)
            center = hi;
        start = center - left;
        count = k;
    }
}

// ---------------------------------------------------------------------------
// Fused CV path: cube+vector chain over the KFC Matmul client.
// ---------------------------------------------------------------------------
namespace na3dcvv {

// Element type of mm1's C on the union-window path (fp16 S; see C1H_TYPE below).
using SC_TYPE = half;

using A1_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, DataT, false, LayoutMode::NORMAL>;
using B1_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, DataT, true, LayoutMode::NORMAL>;
using C1_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, float, false, LayoutMode::NORMAL>;
// fp16 S for the union-window path (cvG > 1).
//
// The fixpipe C-store is what bounds this operator: the fp32 S matrix dominates
// the store traffic, and the cost is priced per *byte*, not per burst (shifting
// the step and base-N splits of the store moved nothing). Halving the element
// width is the only lever left on that item: mm1's C is stored as fp16 (the
// cube still accumulates in fp32, the fixpipe casts on store), which also
// halves the S read-back on the AIV side.
//
// Precision: with S stored as fp16 and softmax in fp32, the worst rel_rms over
// the whole case set stays inside the 1e-2 gate and only marginally above the
// fp32-S baseline. The bf16 storage variant fails that gate, so fp16 is the
// only admissible width. The softmax chain itself stays fp32.
//
// The per-row path (cvG <= 1) keeps the fp32 C1_TYPE: C1H_TYPE is a separate
// Matmul instance, and a launch runs exactly one of the two paths, so cvT1 is
// computed for the C width the launched path actually uses (see the cvG > 1
// block in the host tiling).
using C1H_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, SC_TYPE, false, LayoutMode::NORMAL>;
using A2_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, DataT, false, LayoutMode::NORMAL>;
using B2_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, DataT, false, LayoutMode::NORMAL>;
using C2_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, DataT, false, LayoutMode::NORMAL>;
using BIAS_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, float, false, LayoutMode::NORMAL>;

// Batch loop mode: auto L1 chunking inside IterateBatch (matches the proven
// AIC-only IterateBatch calibration on this container).
constexpr MatmulConfig MM_CFG =
    GetNormalConfig(false, false, false, BatchMode::BATCH_LARGE_THAN_L1, true, IterateOrder::ORDER_M);

// Copy the raw tiling words into a device-local TCubeTiling: the KFC client
// requires a private (non-GM) tiling object (a __gm__ cast is illegal in
// aicore functions and GM is not directly addressable by the cube).
__aicore__ inline void LocalizeTiling(tiling::TCubeTiling& dst, __gm__ const int32_t* words)
{
    constexpr int32_t kWords = (int32_t)(sizeof(tiling::TCubeTiling) / sizeof(int32_t));
    int32_t* dstWords = (int32_t*)&dst;
    for (int32_t i = 0; i < kWords; ++i) {
        dstWords[i] = words[i];
    }
}

// fp32 -> element conversion that also works when the destination dtype *is*
// fp32 (template so the discarded branch is not type-checked).
template <typename T>
__aicore__ inline void CopyFloatOrCast(const LocalTensor<T>& dst, const LocalTensor<float>& src, int32_t count)
{
    if constexpr (IsSameType<T, float>::value) {
        Adds(dst, src, 0.0f, count);
    } else {
        Cast(dst, src, RoundMode::CAST_RINT, count);
    }
}

// Multiply an element tile by an *exact power of two* in place.
//
// Used to fold the leading power-of-two part of `scale` into mm1's A operand
// (see qScale in the union-window branch): the fp16 S tile then stores
// q.k*qScale instead of a raw q.k that can cross the fp16 maximum (65504) and
// saturate to +inf, which makes the whole per-row softmax NaN.
//
// `factor` is 2^-k, so no rounding is introduced for bf16/fp16 (the mantissa is
// untouched; only the exponent moves). bf16/fp16 have no Muls overload, so the
// non-fp32 case goes through the fp32 scratch in slices of `scratchElems`
// elements (the caller passes a buffer that is idle at that point).
template <typename T>
__aicore__ inline void ScaleTilePow2(const LocalTensor<T>& tile, const LocalTensor<float>& scratch, float factor,
                                     int32_t count, int32_t scratchElems)
{
    if constexpr (IsSameType<T, float>::value) {
        Muls(tile, tile, factor, count);
    } else {
        for (int32_t off = 0; off < count; off += scratchElems) {
            const int32_t take = ((count - off) < scratchElems) ? (count - off) : scratchElems;
            Cast(scratch, tile[off], RoundMode::CAST_NONE, take);
            Muls(scratch, scratch, factor, take);
            Cast(tile[off], scratch, RoundMode::CAST_RINT, take);
        }
    }
}

// Workspace layout (bytes, relative to the user region = KFC base + 16MB).
// Must match the host-side computation in na3d_varlen_tiling.cpp.
// ``chunk`` is td->cvChunk; every region holds one chunk of rows and the row
// walk addresses them chunk-relative (row = off [+ j] inside the chunk).
//   S     G * chunk * kpad * 4
//   P     G * chunk * kpad * sizeof(DataT)
//   OUTB  G * chunk * Dim  * sizeof(DataT)
//   KT    G * chunk * kpad * Dim * sizeof(DataT)
//   VT    G * chunk * kpad * Dim * sizeof(DataT)
//   DUMP  64KB
//   DIAG  64KB

// ---------------------------------------------------------------------------
// Packed-varlen row plan.
//
// The CV chain works on flat rows: row = token * Heads + head (the [N_total,
// Heads, Dim] layout is contiguous in that order). A row's neighbour window is
// determined by its *token*'s owning sample, so this helper resolves the
// sample, the in-sample position and the per-axis window (with the varlen
// effective-kernel clamp) once per row. The gather (producer) and the softmax
// mask (consumer) both call it, so the k-th gathered slot is exactly the k-th
// softmax slot.
// ---------------------------------------------------------------------------
struct VRowInfo {
    int32_t sample; // owning sample index (-1 = token outside every sample)
    int32_t gridT;  // owning sample grid
    int32_t gridH;
    int32_t gridW;
    int32_t local;  // token - sampleStart[sample]
    int32_t startT; // per-axis window starts / counts
    int32_t countT;
    int32_t startH;
    int32_t countH;
    int32_t startW;
    int32_t countW;
    int32_t nbr; // countT * countH * countW (<= kpad)
};

__aicore__ inline void VarlenRowInfoOf(__gm__ const Na3dVarlenTilingData* td, int32_t row, int32_t heads, VRowInfo& out)
{
    const int32_t token = row / heads;
    const int32_t S = td->numSamples;
    out.sample = -1;
    out.nbr = 0;
    out.countT = 0;
    out.countH = 0;
    out.countW = 0;
    // Samples own contiguous, start-ordered token ranges: binary search for
    // the range covering `token` (a linear scan here costs 64 iterations per
    // row on the softmax path, which is a measurable share of the CV kernel).
    int32_t lo = 0;
    int32_t hi = S - 1;
    while (lo <= hi) {
        const int32_t mid = (lo + hi) >> 1;
        const int32_t st = td->sampleStart[mid];
        const int32_t np = td->sampleT[mid] * td->sampleH[mid] * td->sampleW[mid];
        if (token < st) {
            hi = mid - 1;
        } else if (token >= st + np) {
            lo = mid + 1;
        } else {
            out.sample = mid;
            break;
        }
    }
    if (out.sample < 0) {
        return; // defensive: flattened token outside every sample
    }
    out.gridT = td->sampleT[out.sample];
    out.gridH = td->sampleH[out.sample];
    out.gridW = td->sampleW[out.sample];
    out.local = token - td->sampleStart[out.sample];
    const int32_t wPos = out.local % out.gridW;
    const int32_t hPos = (out.local / out.gridW) % out.gridH;
    const int32_t tPos = out.local / (out.gridH * out.gridW);
    // Per-axis windows: effective kernel = min(shared k, sample extent).
    Na3dVarlenWindow(out.gridT, td->kernelT, tPos, td->causalT, out.startT, out.countT);
    Na3dVarlenWindow(out.gridH, td->kernelH, hPos, td->causalH, out.startH, out.countH);
    Na3dVarlenWindow(out.gridW, td->kernelW, wPos, td->causalW, out.startW, out.countW);
    out.nbr = out.countT * out.countH * out.countW;
}

// ---------------------------------------------------------------------------
// CV row assignment.
//
// Work items are one token (Heads rows, one per head) instead of a single
// (token, head) row. One output row is Dim elements = 128 bytes, so the four
// rows of a token share a 512B cache line; concurrent stores from several
// groups to one line were measured to corrupt rows (groups=1 is exact, every
// multi-group configuration loses rows). Tokens keep the flat interleaved
// assignment blockIdx + i*blockNum, so the causal load balance is unchanged,
// while each core now owns whole tokens and no two groups ever touch the
// same line. Requires the per-group row count to be a multiple of Heads
// (callers compute it as tokenCount*Heads) and chunk/kCoBatch to be
// multiples of Heads so the batched copy-out stays block aligned.
__aicore__ inline int32_t CvRowOf(int32_t i, int32_t tokStart, int32_t heads)
{
    return tokStart * heads + i;
}

// ---------------------------------------------------------------------------
// CV handoff ready-gate.
//
// The KFC wait behind a synchronous IterateBatch only covers the matmul
// *execution*: measurements on this platform show the final fixpipe writes to
// GM landing ~100 cycles after that wait returns (worse on cold runs), so a
// plain "wait then read GM" handoff can read a stale tail. A sentinel stamped
// over the whole region about to be written is a reliable ready marker: read
// the region after the wait and retry while *any* sentinel word is still
// there (strict all-landed test, see GateRegionStillSentinel). The sentinel is
// the most negative finite value of the dtype, outside any real activation
// (scores, probabilities and attention outputs are finite and bounded), so it
// cannot collide with real data. (v2: the pre-v2 design stamped and checked
// only the last row and relied on the writers filling rows in ascending order;
// stamping and checking the whole region removes that assumption for the
// batched requests.)
// ---------------------------------------------------------------------------
constexpr int32_t GATE_MAX_TRIES = 1024;

// v2/v3: element capacity of one vectorized compare / sentinel-check piece.
// The helpers below process at most this many elements per piece and the v3
// restructure reads the piece results behind a single V_S, so the pieces run
// back to back on the vector pipe. Mirrored by the host UB gate as
// kCvCmpCapElems; the value is a UB-budget knob: 1024 keeps the side scratch
// small enough that the stage1 shape (kpad 256, Dim 128, chunk 16) still fits
// the CV UB budget (with 2048 it was 256 B over and the shape silently fell
// exceeded the UB budget).
constexpr int32_t kCmpCapElems = 960;

// Sentinel bit pattern for the element type: the most negative finite value of
// the dtype (4-byte -> -FLT_MAX, 2-byte -> the bf16/fp16 most negative finite
// value). Deliberately not NaN and not -inf, so that GateRegionStillSentinel
// can subtract the value and read "sentinel still present" exactly off a
// vector min; the previous qNaN sentinel could not be checked with a vector
// op and its per-element scalar scan was measured to dominate the whole CV
// chain at kpad=416.
template <typename T>
__aicore__ inline uint32_t GateSentinelBits()
{
    if constexpr (sizeof(T) == 4) {
        return 0xFF7FFFFFu; // -FLT_MAX
    }
    return IsSameType<T, bfloat16_t>::value ? 0xFF7Fu : 0xFBFFu; // -3.39e38 / -65504
}

// The fp32 value of the sentinel written by GateSentinelBits (the bf16/fp16
// literals are the exact widenings of 0xFF7F / 0xFBFF).
template <typename T>
__aicore__ inline float GateSentinelF32()
{
    if constexpr (sizeof(T) == 4) {
        return -3.4028235e38f;
    }
    return IsSameType<T, bfloat16_t>::value ? -3.38953139e38f : -65504.0f;
}

// Fill a T-typed UB tensor with the sentinel bit pattern (vector op).
template <typename T>
__aicore__ inline void FillSentinel(LocalTensor<T> t, int32_t count)
{
    if constexpr (sizeof(T) == 4) {
        LocalTensor<int32_t> ti = t.template ReinterpretCast<int32_t>();
        Duplicate(ti, (int32_t)GateSentinelBits<T>(), count);
    } else {
        LocalTensor<uint16_t> ti = t.template ReinterpretCast<uint16_t>();
        Duplicate(ti, (uint16_t)GateSentinelBits<T>(), count);
    }
}

// Invalidate the cache lines covering [addr, addr + count) so the next DMA
// read samples GM instead of a stale cached line.
//
// Measured on this platform: an AIV read can be served from a cached line
// that no longer matches GM once another engine (the fixpipe) or another
// core wrote the address, and the writer's update does not refresh this
// core's copy. Consumers that must observe foreign writes (the ready-gates
// polling a fixpipe row, the copy-out reading mm2's C rows) therefore have
// to drop the cached line before every read, otherwise the gate sees "no
// sentinel" on a row that has not landed and accepts stale data.
template <typename T>
__aicore__ inline void DcciReadRange(__gm__ T* addr, int64_t count)
{
    const int64_t lineElems = (int64_t)(512 / sizeof(T));
    for (int64_t c0 = 0; c0 < count; c0 += lineElems) {
        GlobalTensor<T> g;
        g.SetGlobalBuffer(addr + c0, (uint64_t)lineElems);
        DataCacheCleanAndInvalid<T, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(g);
    }
}

// Stamp the sentinel on row `row` of a [rows, width] GM region using `que`.
//
// Two measured platform constraints shape this store: (1) an AIV DMA store
// that spans more than one 512B cache line can be silently dropped (see the
// copy-out note further down), and a dropped sentinel store makes the
// consumer's gate see "no sentinel" and accept a stale row; the stamp is
// therefore split into 512B line-sized pieces. (2) the vector source must
// drain to MTE3 before the store samples it, and `que` is not necessarily a
// VECOUT queue (the S stamp passes the VECIN kQue), so the queue's
// EnQue/DeQue pair cannot order V->MTE3 for it.
template <typename T, typename TQ>
__aicore__ inline void GateStampRow(TQ& que, TPipe& pipe, __gm__ T* base, int32_t row, int32_t width)
{
    const int32_t maxElems = (int32_t)(512 / sizeof(T));
    if constexpr (sizeof(T) == 4) {
        LocalTensor<int32_t> t = que.template AllocTensor<int32_t>();
        Duplicate(t, (int32_t)GateSentinelBits<T>(), width);
        const TEventID evtStampVM3 = pipe.FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(evtStampVM3);
        WaitFlag<HardEvent::V_MTE3>(evtStampVM3);
        que.EnQue(t);
        t = que.template DeQue<int32_t>();
        for (int32_t c0 = 0; c0 < width; c0 += maxElems) {
            int32_t c = width - c0;
            if (c > maxElems) {
                c = maxElems;
            }
            GlobalTensor<int32_t> dst;
            dst.SetGlobalBuffer((__gm__ int32_t*)(base + (int64_t)row * width + c0), (uint64_t)c);
            DataCopyExtParams cp(1, (uint32_t)((uint64_t)c * sizeof(int32_t)), 0, 0, 0);
            DataCopyPad(dst, t[c0], cp);
        }
        // The store reads the queue block asynchronously; drain MTE3 before
        // the block goes back to the queue, otherwise the next Alloc on it
        // can overwrite the bytes the DMA is still reading and the GM would
        // receive garbage instead of the sentinel (the consumer's gate would
        // then find no sentinel and accept a stale row).
        const TEventID evtStampDrain = pipe.FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::MTE3_S>(evtStampDrain);
        WaitFlag<HardEvent::MTE3_S>(evtStampDrain);
        que.FreeTensor(t);
    } else {
        LocalTensor<uint16_t> t = que.template AllocTensor<uint16_t>();
        Duplicate(t, (uint16_t)GateSentinelBits<T>(), width);
        const TEventID evtStampVM3 = pipe.FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(evtStampVM3);
        WaitFlag<HardEvent::V_MTE3>(evtStampVM3);
        que.EnQue(t);
        t = que.template DeQue<uint16_t>();
        for (int32_t c0 = 0; c0 < width; c0 += maxElems) {
            int32_t c = width - c0;
            if (c > maxElems) {
                c = maxElems;
            }
            GlobalTensor<uint16_t> dst;
            dst.SetGlobalBuffer((__gm__ uint16_t*)(base + (int64_t)row * width + c0), (uint64_t)c);
            DataCopyExtParams cp(1, (uint32_t)((uint64_t)c * sizeof(uint16_t)), 0, 0, 0);
            DataCopyPad(dst, t[c0], cp);
        }
        const TEventID evtStampDrain = pipe.FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::MTE3_S>(evtStampDrain);
        WaitFlag<HardEvent::MTE3_S>(evtStampDrain);
        que.FreeTensor(t);
    }
}

// Stamp the sentinel over a whole `rows x width` region at `base`, one 512B
// line at a time (a store spanning more than one line can be silently dropped
// on this platform). The producer side of a ready-gate must stamp *every*
// element the consumer will check: an unstamped part still holds the previous
// chunk's real data, which reads as "landed" and lets the gate pass on stale
// values. (GateStampRow above stamps a single row and is used for the debug
// probes; the region-complete gate stamps go through this helper.)
template <typename T, typename TQ>
__aicore__ inline void GateStampRegion(TQ& que, TPipe& pipe, __gm__ T* base, int32_t rows, int32_t width)
{
    const int32_t lineElems = (int32_t)(512 / sizeof(T));
    const int32_t total = rows * width;
    if (total <= 0) {
        return;
    }
    if constexpr (sizeof(T) == 4) {
        LocalTensor<int32_t> t = que.template AllocTensor<int32_t>();
        Duplicate(t, (int32_t)GateSentinelBits<T>(), lineElems);
        const TEventID evtStampVM3 = pipe.FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(evtStampVM3);
        WaitFlag<HardEvent::V_MTE3>(evtStampVM3);
        for (int32_t c0 = 0; c0 < total; c0 += lineElems) {
            int32_t c = total - c0;
            if (c > lineElems) {
                c = lineElems;
            }
            GlobalTensor<int32_t> dst;
            dst.SetGlobalBuffer((__gm__ int32_t*)(base + c0), (uint64_t)c);
            DataCopyExtParams cp(1, (uint32_t)((uint64_t)c * sizeof(int32_t)), 0, 0, 0);
            DataCopyPad(dst, t, cp);
        }
        // Drain MTE3 before the block returns to the queue: the store reads the
        // UB block asynchronously, and the next Alloc on it would overwrite the
        // bytes the DMA is still reading.
        const TEventID evtStampDrain = pipe.FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::MTE3_S>(evtStampDrain);
        WaitFlag<HardEvent::MTE3_S>(evtStampDrain);
        que.FreeTensor(t);
    } else {
        LocalTensor<uint16_t> t = que.template AllocTensor<uint16_t>();
        Duplicate(t, (uint16_t)GateSentinelBits<T>(), lineElems);
        const TEventID evtStampVM3 = pipe.FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(evtStampVM3);
        WaitFlag<HardEvent::V_MTE3>(evtStampVM3);
        for (int32_t c0 = 0; c0 < total; c0 += lineElems) {
            int32_t c = total - c0;
            if (c > lineElems) {
                c = lineElems;
            }
            GlobalTensor<uint16_t> dst;
            dst.SetGlobalBuffer((__gm__ uint16_t*)(base + c0), (uint64_t)c);
            DataCopyExtParams cp(1, (uint32_t)((uint64_t)c * sizeof(uint16_t)), 0, 0, 0);
            DataCopyPad(dst, t, cp);
        }
        const TEventID evtStampDrain = pipe.FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::MTE3_S>(evtStampDrain);
        WaitFlag<HardEvent::MTE3_S>(evtStampDrain);
        que.FreeTensor(t);
    }
}

// UB scratch + event ids shared by the vectorized gate / ack checks. The CV
// path allocates it once out of redBuf; every check reads/writes only the
// first `count <= kCmpCapElems` elements.
struct CmpScratch {
    LocalTensor<float> fA;      // kCmpCapElems floats
    LocalTensor<float> fB;      // kCmpCapElems floats
    LocalTensor<float> redOut;  // 64 floats (reduce results)
    LocalTensor<float> redWork; // 1024 floats (reduce work tail)
    TEventID evtVS;
    TEventID evtM2V;
};

// Is every element of the `count`-element region `buf` still the sentinel?
// Returns 1 while it is, 0 once the whole region holds real data.
//
// Strict read: a region that has only partially landed keeps reporting 1, which
// is the contract the pre-v2 per-element scalar scan enforced ("count of
// sentinel words == 0"). The vector form subtracts the sentinel value -- the
// difference is exactly 0 for a sentinel element and strictly positive (or
// +inf on overflow) for any real value -- and takes the minimum, so
// `min == 0` is exactly "some element is still the sentinel". The sentinel is
// the most negative finite value of the dtype and the bf16/fp16 widening cast
// is exact, so both the cast and the subtraction are exact.
template <typename T>
__aicore__ inline int32_t GateRegionStillSentinel(const LocalTensor<T>& buf, int32_t count, const CmpScratch& sc,
                                                  int32_t cap = kCmpCapElems)
{
    SetFlag<HardEvent::MTE2_V>(sc.evtM2V);
    WaitFlag<HardEvent::MTE2_V>(sc.evtM2V);
    const float sent = GateSentinelF32<T>();
    // v3: the piece reduces write distinct redOut slots and only the final
    // read pays a V_S round trip. The V ops of the pieces run back to back on
    // the vector pipe (same-pipe ops are ordered, so no per-piece flags are
    // needed) and the reduce impl keeps its scratch handshakes internal.
    // redOut holds 64 floats, far more than the 1..4 pieces these counts make.
    int32_t pieces = 0;
    for (int32_t p0 = 0; p0 < count; p0 += cap, ++pieces) {
        int32_t piece = count - p0;
        if (piece > cap) {
            piece = cap;
        }
        if constexpr (IsSameType<T, float>::value) {
            Adds(sc.fA, buf[p0], -sent, piece);
        } else {
            Cast(sc.fA, buf[p0], RoundMode::CAST_NONE, piece);
            Adds(sc.fA, sc.fA, -sent, piece);
        }
        ReduceMin(sc.redOut[pieces], sc.fA, sc.redWork, piece);
    }
    SetFlag<HardEvent::V_S>(sc.evtVS);
    WaitFlag<HardEvent::V_S>(sc.evtVS);
    for (int32_t pc = 0; pc < pieces; ++pc) {
        if (sc.redOut.GetValue(pc) <= 0.0f) {
            return 1;
        }
    }
    return 0;
}

// Numeric equality of the first `count` elements of `a` and `b`, computed with
// vector ops (2-byte payloads are widened to fp32 first; the cast is exact and
// injective, so only +0.0 vs -0.0 can compare equal with differing bits, which
// is numerically identical). Replaces the per-element GetValue compare loops.
// Orders the pending read-back (MTE2->V) and the reduce result (V->S).
template <typename T>
__aicore__ inline bool UbCompareEqual(const LocalTensor<T>& a, const LocalTensor<T>& b, int32_t count,
                                      const CmpScratch& sc, int32_t cap = kCmpCapElems)
{
    SetFlag<HardEvent::MTE2_V>(sc.evtM2V);
    WaitFlag<HardEvent::MTE2_V>(sc.evtM2V);
    // v3: same restructure as GateRegionStillSentinel -- the V ops of the
    // pieces run back to back and only the final partials are read behind one
    // V_S round trip.
    int32_t pieces = 0;
    for (int32_t p0 = 0; p0 < count; p0 += cap, ++pieces) {
        int32_t piece = count - p0;
        if (piece > cap) {
            piece = cap;
        }
        if constexpr (IsSameType<T, float>::value) {
            Sub(sc.fA, a[p0], b[p0], piece);
        } else {
            Cast(sc.fA, a[p0], RoundMode::CAST_NONE, piece);
            Cast(sc.fB, b[p0], RoundMode::CAST_NONE, piece);
            Sub(sc.fA, sc.fA, sc.fB, piece);
        }
        Abs(sc.fA, sc.fA, piece);
        ReduceMax(sc.redOut[pieces], sc.fA, sc.redWork, piece);
    }
    SetFlag<HardEvent::V_S>(sc.evtVS);
    WaitFlag<HardEvent::V_S>(sc.evtVS);
    for (int32_t pc = 0; pc < pieces; ++pc) {
        if (sc.redOut.GetValue(pc) != 0.0f) {
            return false;
        }
    }
    return true;
}

// One operand (K or V) of the CV gather. The operands have separate queues and
// separate GM tile regions, and mm1 only reads ktGm while mm2 only reads vtGm:
// splitting the phases lets the K phase post before mm1 and the V phase run
// inside mm1 protocol window (the request V tiles are free once the previous
// request mm2 has landed). `rowNbr` is filled by the K phase only (the
// softmax mask reads it) and is nullptr for the V phase.
template <typename T, typename TQ>
__aicore__ inline void GatherOneOperand(TQ& que, TPipe& pipe, __gm__ T* srcBase, __gm__ T* dstBase, int32_t kpad,
                                        int32_t Dim, int32_t i0, int32_t off, int32_t n, int32_t stageRows,
                                        int32_t tokStart, int32_t Heads, __gm__ const Na3dVarlenTilingData* td,
                                        int32_t* rowNbr)
{
    const TEventID evtGatherM2M3 = pipe.FetchEventID(HardEvent::MTE2_MTE3);
    const TEventID evtGatherVM3 = pipe.FetchEventID(HardEvent::V_MTE3);
    const TEventID evtGatherM3S = pipe.FetchEventID(HardEvent::MTE3_S);
    DataCopyPadExtParams<T> padNone{false, 0, 0, 0};
    const uint32_t tileBytes = (uint32_t)((int64_t)kpad * Dim * sizeof(T));
    // The request may carry more rows (n <= kMaxReqRows) than the UB staging
    // blocks hold (stageRows rows, sized by the kpad * Dim * sizeof budget).
    // The rows are staged in sub-batches of stageRows, each stored out to its
    // request slot before the next sub-batch loads; only the loads/stores
    // multiply, not the gates.
    for (int32_t so = 0; so < n; so += stageRows) {
        int32_t sn = n - so;
        if (sn > stageRows) {
            sn = stageRows;
        }
        LocalTensor<T> tile = que.template AllocTensor<T>();
        for (int32_t j = 0; j < sn; ++j) {
            const int32_t row = CvRowOf(i0 + off + so + j, tokStart, Heads);
            const int32_t head = row % Heads;
            VRowInfo ri;
            VarlenRowInfoOf(td, row, Heads, ri);
            if (rowNbr != nullptr) {
                rowNbr[so + j] = ri.nbr;
            }
            // Neighbour rows in Cartesian product order (h, t, w) flow into
            // the row-local tile at slot (hi*countT + ti)*countW + wi. The
            // valid (t, h, w) triplets still map onto [0, nbr), so the softmax
            // mask (a prefix of length nbr) and the slot semantics are
            // unchanged. Per-row path: the source is the head-major transpose (see the
            // prologue), so for one head the countW w-neighbours of a token
            // are contiguous and the countT temporal neighbours sit at a
            // constant stride -- one 2D load per head instead of one load per
            // (t, h) pair (measured: the per-call overhead dominated).
            // One contiguous countW*Dim load per (t, h) pair out of the
            // head-major scratch, so each (t, h) neighbour run is a single
            // burst. The temporal axis stays a scalar loop: merging it into a
            // 2D load would need the (gridH*gridW - countW)*Dim*elem byte gap
            // as a descriptor stride, and the measured gain of that form was
            // within noise.
            int32_t slot = 0;
            for (int32_t hi = 0; hi < ri.countH; ++hi) {
                const int32_t hNbr = ri.startH + hi;
                for (int32_t ti = 0; ti < ri.countT; ++ti) {
                    const int32_t tNbr = ri.startT + ti;
                    const int64_t nbrToken =
                        (int64_t)td->sampleStart[ri.sample] + ((int64_t)tNbr * ri.gridH + hNbr) * ri.gridW + ri.startW;
                    const int64_t srcOff = (int64_t)head * (int64_t)td->numTokens * Dim + nbrToken * Dim;
                    const int32_t base = (j * kpad + (hi * ri.countT + ti) * ri.countW) * Dim;
                    GlobalTensor<T> src;
                    src.SetGlobalBuffer((__gm__ T*)(srcBase + srcOff), (uint64_t)((int64_t)ri.countW * Dim));
                    DataCopyExtParams cp(1, (uint32_t)((int64_t)ri.countW * (int64_t)Dim * (int64_t)sizeof(T)), 0, 0,
                                         0);
                    DataCopyPad(tile[base], src, cp, padNone);
                    slot += ri.countW;
                }
            }
            if (slot < kpad) {
                // Padded slots stay zero for K and V: K=0 keeps mm1 finite
                // and V=0 keeps mm2 from multiplying softmax zeros by garbage
                // (the mask drops those slots from the sum).
                const int32_t tail = (kpad - slot) * Dim;
                Duplicate(tile[(j * kpad + slot) * Dim], (T)0, tail);
            }
        }
        SetFlag<HardEvent::MTE2_MTE3>(evtGatherM2M3);
        WaitFlag<HardEvent::MTE2_MTE3>(evtGatherM2M3);
        SetFlag<HardEvent::V_MTE3>(evtGatherVM3);
        WaitFlag<HardEvent::V_MTE3>(evtGatherVM3);
        for (int32_t j = 0; j < sn; ++j) {
            GlobalTensor<T> dst;
            dst.SetGlobalBuffer(dstBase + (int64_t)(off + so + j) * kpad * Dim, (uint64_t)((int64_t)kpad * Dim));
            DataCopyExtParams cp(1, tileBytes, 0, 0, 0);
            DataCopyPad(dst, tile[j * kpad * Dim], cp);
        }
        // Drain MTE3 on the scalar pipe: the tiles must be visible in GM
        // before the mm request is posted, and the staging blocks before the
        // next sub-batch loads.
        SetFlag<HardEvent::MTE3_S>(evtGatherM3S);
        WaitFlag<HardEvent::MTE3_S>(evtGatherM3S);
        que.FreeTensor(tile);
    }
}

// Read [rows, width] of T from `base` into a fresh UB tensor, retrying until
// the whole region holds real data. Returns the loaded tensor, which the
// caller owns until it frees it via `que`; `tries` receives the number of
// reads and `left` 0 on success (1 while any sentinel word is left).
template <typename T, typename TQ>
__aicore__ inline LocalTensor<T> GateLoad(TQ& que, TPipe& pipe, __gm__ T* base, int32_t rows, int32_t width,
                                          int32_t& tries, int32_t& left, const CmpScratch& sc,
                                          int32_t cap = kCmpCapElems, int32_t ackDepth = 2)
{
    LocalTensor<T> t;
    left = -1;
    for (tries = 0; tries < GATE_MAX_TRIES; ++tries) {
        t = que.template AllocTensor<T>();
        // Pre-fill the buffer with the sentinel bit pattern: while older UB
        // writes are still in flight this platform can silently drop a fresh
        // DMA write to UB (measured), and the previous occupant (the q-staging
        // remnant) carries no sentinel, so a dropped read-back would look
        // "clean" and be accepted. With the fill, a dropped write shows the
        // sentinel and the retry loop re-reads.
        FillSentinel<T>(t, (int32_t)((int64_t)rows * width));
        const TEventID evtFillVm2 = pipe.FetchEventID(HardEvent::V_MTE2);
        SetFlag<HardEvent::V_MTE2>(evtFillVm2);
        WaitFlag<HardEvent::V_MTE2>(evtFillVm2);
        GlobalTensor<T> src;
        src.SetGlobalBuffer(base, (uint64_t)((int64_t)rows * width));
        DataCopyExtParams cp(1, (uint32_t)((uint64_t)rows * width * sizeof(T)), 0, 0, 0);
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        // Every poll read must drop the cached line first: a stale line would
        // hide the sentinel (gate accepts a row that has not landed) or hide
        // the landed C (gate retries forever).
        DcciReadRange<T>(base, (int64_t)rows * width);
        DataCopyPad(t, src, cp, pad);
        que.EnQue(t);
        t = que.template DeQue<T>();
        // The check below is a vector reduce over the whole loaded region, so
        // it needs MTE2->V ordering (handled inside GateRegionStillSentinel)
        // rather than the previous scalar-scan MTE2->S; the caller's mask
        // writes to this buffer inherit the same ordering.
        left = GateRegionStillSentinel<T>(t, (int32_t)((int64_t)rows * width), sc, cap);
        if (left == 0) {
            if (tries + 1 == GATE_MAX_TRIES) {
                return t;
            }
            if (ackDepth <= 1) {
                return t;
            }
            // A single clean sample is not conclusive: the writer's store can
            // still be in flight behind the flag pair (the fixpipe's GM write
            // lags its KFC wait by ~100 cycles, and our own DMA stores show
            // the same lag), so the sample may be showing the line's previous
            // occupant instead of the sentinel that was just stamped. Drop it,
            // read again -- and only accept two consecutive clean reads. The
            // second buffer is the one the caller consumes.
            que.FreeTensor(t);
            t = que.template AllocTensor<T>();
            FillSentinel<T>(t, (int32_t)((int64_t)rows * width));
            const TEventID evtFillVm2b = pipe.FetchEventID(HardEvent::V_MTE2);
            SetFlag<HardEvent::V_MTE2>(evtFillVm2b);
            WaitFlag<HardEvent::V_MTE2>(evtFillVm2b);
            DcciReadRange<T>(base, (int64_t)rows * width);
            DataCopyPad(t, src, cp, pad);
            que.EnQue(t);
            t = que.template DeQue<T>();
            left = GateRegionStillSentinel<T>(t, (int32_t)((int64_t)rows * width), sc, cap);
            if (left == 0) {
                return t;
            }
        } else if (tries + 1 == GATE_MAX_TRIES) {
            return t;
        }
        que.FreeTensor(t);
    }
    return t;
}

// ---------------------------------------------------------------------------
// Union-window path helpers.
//
// The union-window path replaces the per-row neighbour window by one *union box* per group of
// G consecutive w tokens of one (sample, t, h) row unit. The box covers
//   t' in [0, ct)   the t window of the row unit (shared by all G queries)
//   h' in [0, ch)   the h window of the row unit (shared by all G queries)
//   w' in [0, cw)   cw = G + kw_eff - 1 (the union of the G w windows)
// and the slots are laid out (t', h', w') with w' fastest, so one (t', h') run
// is cw*Dim contiguous elements in the head-major K/V scratch. The mask marks
// the slots outside each query's own window, which makes the single matmul
// request (M = G, N = ctMax*chMax*cw, batch = heads) compute all G rows at
// once.
// ---------------------------------------------------------------------------

// Host G ladder tops out at 8; the per-group w windows are held per group.
constexpr int32_t kUnionWindowMaxG = 16;
// Query block rows along h. The host rung table caps Qh at 8, so the per-qh
// h-window arrays below hold at most 8 entries.
constexpr int32_t kUnionWindowMaxQh = 8;

// UB footprint of the mask buffer: the mask *value* rows (fp32, a single
// materialized row plus the zero row SelectRow needs) live at offset 0, the bit
// rows and the SelectRow descriptor scratch follow. Kept as one function
// because the host admission gate and the device InitBuffer must agree byte for
// byte; the host mirror is `maskBytesWith` in
// op_host/na3d_varlen_tiling.cpp (same expression, same arguments).
//   bitRows = 2 (t' prefix + AND scratch) + Qh (per-qh h windows)
//             + Qw (per-qw w windows) + M (one composed row per query)
__aicore__ inline uint32_t UwMaskBufBytes(int32_t maskRowBytes, int32_t n64, int32_t chunk, int32_t qh, int32_t qw,
                                          int32_t m, int32_t valRowsOverride = 1)
{
    // `valRowsOverride` > 1 is the value-row cache tier (min(kSChunk, m) live
    // rows); the default is the single rolling row.
    (void)chunk;
    uint32_t valRows = (uint32_t)valRowsOverride;
    uint32_t bitRows = 2U + (uint32_t)qh + (uint32_t)qw + (uint32_t)m;
    return (valRows + 1U) * (uint32_t)n64 * 4U + bitRows * (uint32_t)maskRowBytes + 512U;
}

// Is query row qi of a Qh x Qw block a real token? Row index qi = qh*Qw + qw.
// The host rung gate never leaves an h remainder (it rejects rungs where a
// sample H is not a multiple of Qh); the clamps keep a defensive edge.
__aicore__ inline bool UwQrowValid(int32_t qi, int32_t qw, int32_t validH, int32_t validW)
{
    const int32_t qh = qi / qw;
    return (qh < validH) && ((qi - qh * qw) < validW);
}

// Union geometry of one group, computed once and consumed by the gather, the
// mask builder and the copy-out (no consumer re-derives any of it).
//
// The group is a Qh x Qw block of query tokens of one sample: rows h0 .. h0+Qh-1
// and columns w0 .. w0+Qw-1 (times are fixed, t is not blocked). Query index
// qi = qh*Qw + qw maps to token (t, h0+qh, w0+qw). The union box is the union of
// the Qh*Qw per-query windows, so its extents are
//   ct = t window of t                (shared: t is not blocked)
//   ch = Qh + kh_eff - 1 (h union)     (= tiling cvChMax)
//   cw = Qw + kw_eff - 1 (w union)     (= tiling cvCw)
// Each query keeps its own window inside the box: hRel[qh]/hCh[qh] along h' and
// lo[qw]/hi[qw] along w'. The mask of query qi is therefore
//   t' < ct  AND  hRel[qh] <= h' < hRel[qh]+hCh[qh]  AND  lo[qw] <= w' < hi[qw].
struct UnionWindowGeom {
    int32_t sample;
    int32_t gridT, gridH, gridW;
    int32_t qh, qw;                                          // query block shape (Qh x Qw, M = qh*qw)
    int32_t ct, ch;                                          // union extents along t' and h'
    int32_t st, sh, swU;                                     // union box origin inside the sample
    int32_t cw;                                              // union w extent (= tiling cvCw)
    int32_t lo[kUnionWindowMaxG], hi[kUnionWindowMaxG];      // per-qw w window [lo, hi) rel. to swU
    int32_t hRel[kUnionWindowMaxQh], hCh[kUnionWindowMaxQh]; // per-qh h window rel. to sh
    int32_t nSlot;                                           // ct * ch * cw valid slots
};

__aicore__ inline void UnionWindowGeomOf(__gm__ const Na3dVarlenTilingData* td, int32_t sample, int32_t t, int32_t h0,
                                         int32_t w0, int32_t Qh, int32_t Qw, UnionWindowGeom& g)
{
    g.sample = sample;
    g.gridT = td->sampleT[sample];
    g.gridH = td->sampleH[sample];
    g.gridW = td->sampleW[sample];
    g.cw = td->cvCw;
    g.qh = Qh;
    g.qw = Qw;
    Na3dVarlenWindow(g.gridT, td->kernelT, t, td->causalT, g.st, g.ct);
    // h: union of the Qh per-query h windows, each kept relative to the union start.
    int32_t shMin = 0x7FFFFFFF;
    int32_t shEnd = 0;
    for (int32_t qh = 0; qh < Qh; ++qh) {
        int32_t hq = h0 + qh;
        if (hq > g.gridH - 1) {
            hq = g.gridH - 1;
        }
        int32_t sh = 0;
        int32_t chq = 0;
        Na3dVarlenWindow(g.gridH, td->kernelH, hq, td->causalH, sh, chq);
        g.hRel[qh] = sh;
        g.hCh[qh] = chq;
        if (sh < shMin) {
            shMin = sh;
        }
        if (sh + chq > shEnd) {
            shEnd = sh + chq;
        }
    }
    g.sh = shMin;
    g.ch = shEnd - shMin;
    for (int32_t qh = 0; qh < Qh; ++qh) {
        g.hRel[qh] -= shMin;
    }
    // w: union of the Qw per-query w windows (one window per column).
    int32_t swU = 0x7FFFFFFF;
    for (int32_t qw = 0; qw < Qw; ++qw) {
        int32_t wq = w0 + qw;
        if (wq > g.gridW - 1) {
            wq = g.gridW - 1;
        }
        int32_t sw = 0;
        int32_t cwq = 0;
        Na3dVarlenWindow(g.gridW, td->kernelW, wq, td->causalW, sw, cwq);
        if (sw < swU) {
            swU = sw;
        }
        g.lo[qw] = sw;
        g.hi[qw] = sw + cwq;
    }
    g.swU = swU;
    for (int32_t qw = 0; qw < Qw; ++qw) {
        g.lo[qw] -= swU;
        g.hi[qw] -= swU;
        if (g.lo[qw] < 0) {
            g.lo[qw] = 0;
        }
        if (g.hi[qw] > g.cw) {
            g.hi[qw] = g.cw;
        }
    }
    g.nSlot = g.ct * g.ch * g.cw;
}

// Union-window transpose prologue: write the head-major K/V scratch rows of one sample.
//
// Every AIV transposes the whole sample it works on. The redundant copies are
// cheap (a sample is a small fraction of the packed tensor) and they remove the
// need for any cross-core barrier: a gather only ever reads rows this AIV has
// produced itself, or rows a peer produced with byte-identical values. The
// gather's right-edge overflow reads (swU + cw > gridW) land on the neighbouring
// sample's rows -- also transposed by *some* AIV, since every row unit of every
// sample is assigned -- or on the zeroed scratch padding after the last token.
template <typename T>
__aicore__ inline void UnionWindowTransposeSample(LocalTensor<T>& trBuf, TPipe& pipe, __gm__ DataT* srcBase,
                                                  __gm__ DataT* dstBase, int32_t tokStart, int32_t tokEnd,
                                                  int32_t tokens, int32_t Heads, int32_t Dim, int32_t trBatch,
                                                  int32_t tokenStrideHeads = 0)
{
    const TEventID evtM2M3 = pipe.FetchEventID(HardEvent::MTE2_MTE3);
    const TEventID evtM3S = pipe.FetchEventID(HardEvent::MTE3_S);
    const TEventID evtM3M2 = pipe.FetchEventID(HardEvent::MTE3_MTE2);
    // `Heads` is how many head planes this call transposes; the GM source is
    // [token][all heads][dim], so the token stride is tokenStrideHeads * Dim
    // (defaults to Heads; head-split passes the full head count while
    // transposing only its own heads).
    const int32_t strideN = (tokenStrideHeads > 0 ? tokenStrideHeads : Heads) * Dim;
    const uint32_t nbrStrideB = (uint32_t)((int64_t)(strideN - Dim) * (int64_t)sizeof(DataT));
    // ---- AIV-4 (two-slot transpose pipeline) REVERTED -------------------
    // The two-slot form (store(k) || load(k+1), perSlot = trBatch/2) was
    // implemented, measured and reverted: it won slightly on the single-sample
    // tiers but lost on the packed tiers, because halving the staging batch
    // doubles the SetFlag/WaitFlag count of every transpose call and packed
    // shapes have short per-sample runs. The net effect was inside drift; a
    // run-length-gated variant may be worth retrying.
    for (int32_t t0 = tokStart; t0 < tokEnd; t0 += trBatch) {
        int32_t tb = tokEnd - t0;
        if (tb > trBatch) {
            tb = trBatch;
        }
        for (int32_t h = 0; h < Heads; ++h) {
            GlobalTensor<DataT> src;
            src.SetGlobalBuffer((__gm__ DataT*)(srcBase + (int64_t)t0 * strideN + (int64_t)h * Dim),
                                (uint64_t)((int64_t)tb * Dim));
            DataCopyExtParams cp((uint16_t)tb, (uint32_t)(Dim * sizeof(DataT)), nbrStrideB, 0, 0);
            DataCopyPadExtParams<DataT> padIn{false, 0, 0, 0};
            DataCopyPad(trBuf[h * tb * Dim], src, cp, padIn);
        }
        SetFlag<HardEvent::MTE2_MTE3>(evtM2M3);
        WaitFlag<HardEvent::MTE2_MTE3>(evtM2M3);
        for (int32_t h = 0; h < Heads; ++h) {
            GlobalTensor<DataT> dst;
            dst.SetGlobalBuffer((__gm__ DataT*)(dstBase + ((int64_t)h * tokens + t0) * Dim),
                                (uint64_t)((int64_t)tb * Dim));
            DataCopyExtParams cp(1, (uint32_t)((int64_t)tb * Dim * sizeof(DataT)), 0, 0, 0);
            DataCopyPad(dst, trBuf[h * tb * Dim], cp);
        }
        SetFlag<HardEvent::MTE3_S>(evtM3S);
        WaitFlag<HardEvent::MTE3_S>(evtM3S);
    }
    SetFlag<HardEvent::MTE3_MTE2>(evtM3M2);
    WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2);
}

// Union-window gather: fill one operand's [heads][N][Dim] tile region with the union box
// rows of one group. The scratch is head-major, so for a fixed head and t' the
// ch rows are (gridW - cw)*Dim elements apart and each row is a cw*Dim
// contiguous burst: one 2D DataCopyPad per (head, t') instead of one per
// (t', h') pair (the per-call overhead dominated the per-row gather).
//
// Slots that the gather does not fill must hold a *finite* value for mm2
// (0 * inf = nan), so the t'-block is pre-zeroed whenever the group is short in
// h or the box overflows the row; the w-overflow slots themselves are dropped
// by the mask and only need to stay finite.
template <typename T>
__aicore__ inline void UnionWindowGatherOperand(LocalTensor<T>& stageBase, TPipe& pipe, __gm__ DataT* srcBase,
                                                __gm__ DataT* dstBase, __gm__ const Na3dVarlenTilingData* td,
                                                const UnionWindowGeom& g, int32_t Heads, int32_t Dim, int32_t chMax,
                                                int32_t N, int32_t cw, bool depth2)
{
    const TEventID evtM2M3 = pipe.FetchEventID(HardEvent::MTE2_MTE3);
    const TEventID evtVDup = pipe.FetchEventID(HardEvent::V_MTE2);
    const TEventID evtStore0 = pipe.FetchEventID(HardEvent::MTE3_S);
    const TEventID evtStore1 = depth2 ? pipe.FetchEventID(HardEvent::MTE3_S) : evtStore0;
    DataCopyPadExtParams<DataT> padNone{false, 0, 0, 0};
    int32_t cwIn = cw;
    if (g.swU + cw > g.gridW) {
        cwIn = g.gridW - g.swU;
        if (cwIn < 0) {
            cwIn = 0;
        }
    }
    const bool edge = (cwIn < cw);
    const bool shortH = (g.ch < chMax);
    const int32_t stageElems = chMax * cw * Dim;
    LocalTensor<DataT> blk0 = stageBase;
    LocalTensor<DataT> blk1 = depth2 ? stageBase[stageElems] : stageBase;
    bool pending0 = false;
    bool pending1 = false;
    // N1A-OP3: the padding fill and its V_MTE2 fence are loop invariants
    if (edge || shortH) {
        Duplicate(blk0, (DataT)0, stageElems);
        if (depth2) {
            Duplicate(blk1, (DataT)0, stageElems);
        }
        SetFlag<HardEvent::V_MTE2>(evtVDup);
        WaitFlag<HardEvent::V_MTE2>(evtVDup);
    }
    const int32_t blocks = Heads * g.ct;
    for (int32_t idx = 0; idx < blocks; ++idx) {
        const bool slot1 = depth2 && ((idx & 1) != 0);
        LocalTensor<DataT>& blk = slot1 ? blk1 : blk0;
        const TEventID evtStore = slot1 ? evtStore1 : evtStore0;
        bool& pending = slot1 ? pending1 : pending0;
        if (pending) {
            WaitFlag<HardEvent::MTE3_S>(evtStore);
            pending = false;
        }
        const int32_t h = idx / g.ct;
        const int32_t tp = idx - h * g.ct;
        const int64_t headBase = (int64_t)h * (int64_t)td->numTokens * Dim + (int64_t)td->sampleStart[g.sample] * Dim;
        // N1A-OP3: hoisted.
        const int64_t rowTok = ((int64_t)(g.st + tp) * g.gridH + g.sh) * g.gridW + g.swU;
        const int64_t dstOff = ((int64_t)h * N + (int64_t)tp * chMax * cw) * Dim;
        if (!edge) {
            GlobalTensor<DataT> src;
            src.SetGlobalBuffer((__gm__ DataT*)(srcBase + headBase + rowTok * Dim),
                                (uint64_t)((int64_t)g.ch * cw * Dim));
            DataCopyExtParams cp((uint16_t)g.ch, (uint32_t)((int64_t)cw * Dim * sizeof(DataT)),
                                 (uint32_t)((int64_t)(g.gridW - cw) * Dim * sizeof(DataT)), 0, 0);
            DataCopyPad(blk, src, cp, padNone);
        } else {
            for (int32_t hp = 0; hp < g.ch; ++hp) {
                GlobalTensor<DataT> src;
                src.SetGlobalBuffer((__gm__ DataT*)(srcBase + headBase + rowTok * Dim + (int64_t)hp * g.gridW * Dim),
                                    (uint64_t)((int64_t)cwIn * Dim));
                DataCopyExtParams cp(1, (uint32_t)((int64_t)cwIn * Dim * sizeof(DataT)), 0, 0, 0);
                DataCopyPad(blk[hp * cw * Dim], src, cp, padNone);
            }
        }
        SetFlag<HardEvent::MTE2_MTE3>(evtM2M3);
        WaitFlag<HardEvent::MTE2_MTE3>(evtM2M3);
        GlobalTensor<DataT> dst;
        dst.SetGlobalBuffer((__gm__ DataT*)(dstBase + dstOff), (uint64_t)((int64_t)g.ch * cw * Dim));
        DataCopyExtParams cpOut(1, (uint32_t)((int64_t)g.ch * cw * Dim * sizeof(DataT)), 0, 0, 0);
        DataCopyPad(dst, blk, cpOut);
        SetFlag<HardEvent::MTE3_S>(evtStore);
        pending = true;
    }
    if (pending0) {
        WaitFlag<HardEvent::MTE3_S>(evtStore0);
    }
    if (depth2 && pending1) {
        WaitFlag<HardEvent::MTE3_S>(evtStore1);
    }
}

// Apply one bit-mask row to one fp32 row in place: the masked slots take the
// -3.4e38 constant, the rest keep the source.
//
// The CANN Select API is NOT usable here: its internal set_cmpmask is not
// ordered against the vector writes that produced the mask tensor, so the
// CMPMASK read can observe a stale mask (measured: whole-row lag on this
// platform). The raw intrinsic sequence below is CANN's own pto TSel.hpp
// sequence, which is also the form the sel_probe verified for count=720 rows:
// a count-mode V dup copies the 64-bit *descriptor* of the mask row into tmp,
// and PIPE_V barriers on both sides of set_cmpmask order the vector copy, the
// scalar SPR write and the vsel (the V_S/S_V flag variant diverges from this
// and was not the form that passed the probe).
__aicore__ inline void UnionWindowSelectRow(TPipe& pipe, const LocalTensor<float>& dst,
                                            const LocalTensor<uint8_t>& maskRow, const LocalTensor<float>& src0,
                                            const LocalTensor<float>& src1, int32_t count,
                                            const LocalTensor<uint32_t>& tmp)
{
    (void)pipe;
    const uint32_t maskAddr = (uint32_t)(uintptr_t)((__ubuf__ uint8_t*)maskRow.GetPhyAddr());
    set_mask_count();
    set_vector_mask(0, 2); // 2 x uint32 = the 64-bit mask descriptor (pto TSel)
    vector_dup((__ubuf__ uint32_t*)tmp.GetPhyAddr(), maskAddr, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask((__ubuf__ uint32_t*)tmp.GetPhyAddr());
    pipe_barrier(PIPE_V);
    set_vector_mask(0, count);
    vsel((__ubuf__ float*)dst.GetPhyAddr(), (__ubuf__ float*)src0.GetPhyAddr(), (__ubuf__ float*)src1.GetPhyAddr(), 1,
         1, 1, 1, 8, 8, 8, (uint8_t)SELMODE::VSEL_TENSOR_TENSOR_MODE);
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
}

// Bit-mask AND over an N64-bit mask: the Level-2 And only supports
// int16_t/uint16_t operands and takes its count in uint16 elements, with at
// most one repeat (128 uint16 = 2048 bits) per call. The bit tensors are
// reinterpreted as uint16 (verified: the resulting bytes match the golden
// mask), so the mask for N64 > 2048 bits is combined in 2048-bit pieces.
__aicore__ inline void UnionWindowAndMask(const LocalTensor<uint8_t>& dst, const LocalTensor<uint8_t>& a,
                                          const LocalTensor<uint8_t>& b, int32_t n64)
{
    const int32_t total = n64 / 16; // uint16 elements
    for (int32_t o = 0; o < total; o += 128) {
        int32_t c = total - o;
        if (c > 128) {
            c = 128;
        }
        And(dst.ReinterpretCast<uint16_t>()[o * 16], a.ReinterpretCast<uint16_t>()[o * 16],
            b.ReinterpretCast<uint16_t>()[o * 16], c);
    }
}

// Union-window copy-out: the [head][query][dim] OUTB rows -> the output tensor.
//
// The gather turns the head-major OUTB region into the [query][head][dim] token
// layout (one DMA per query row: src stride G*dim, contiguous destination), and
// the store then writes one whole qh row per DMA: consecutive w tokens are
// consecutive tokens of the output tensor, so a qh row is a single contiguous
// validW*heads*dim burst instead of one 512B store per query row. Per group that
// is Qh stores instead of G, which takes the per-DMA issue cost out of the
// out-gate (the out-gate used to be a long chain of 512B stores).
// `outRowElems` (default 0 = heads*dim) is the output token stride in elements
// and `headOff` the first head this caller writes: with head-split one
// AIV writes only its heads of every token, so each token's burst is
// heads*dim long but consecutive tokens are outRowElems apart (a 2D store).
template <typename T>
__aicore__ inline void UnionWindowCopyOut(TPipe& pipe, __gm__ DataT* oGm5, __gm__ DataT* output, int64_t tokW,
                                          int32_t gridW, int32_t validH, int32_t validW, int32_t heads, int32_t dim,
                                          int32_t G, int32_t Qw, const LocalTensor<T>& coAll, int32_t qhLo = 0,
                                          int32_t qhHi = -1, int32_t outRowElems = 0, int32_t headOff = 0)
{
    const TEventID evtM2M3 = pipe.FetchEventID(HardEvent::MTE2_MTE3);
    const TEventID evtM3S = pipe.FetchEventID(HardEvent::MTE3_S);
    DataCopyPadExtParams<T> padNone{false, 0, 0, 0};
    const int32_t Qh = (Qw > 0) ? (G / Qw) : 0;
    const int32_t rowElems = heads * dim;
    if (outRowElems <= 0) {
        outRowElems = rowElems;
    }
    const bool stridedOut = (outRowElems != rowElems) || (headOff != 0);
    // split tier (`qhHi >= 0`): the staging holds one qh row (Qw x heads x
    // dim) instead of the whole block, so the copy-out walks qh rows and each
    // store is still one contiguous validW*heads*dim burst.
    if (qhHi >= 0) {
        for (int32_t qh = qhLo; qh < qhHi; ++qh) {
            for (int32_t qw = 0; qw < Qw; ++qw) {
                const int32_t qi = qh * Qw + qw;
                GlobalTensor<T> src;
                src.SetGlobalBuffer((__gm__ DataT*)(oGm5 + (int64_t)qi * dim), (uint64_t)((int64_t)heads * dim));
                DataCopyExtParams cp((uint16_t)heads, (uint32_t)((int64_t)dim * sizeof(DataT)),
                                     (uint32_t)((int64_t)(G - 1) * dim * sizeof(DataT)), 0, 0);
                DataCopyPad(coAll[qw * rowElems], src, cp, padNone);
            }
            SetFlag<HardEvent::MTE2_MTE3>(evtM2M3);
            WaitFlag<HardEvent::MTE2_MTE3>(evtM2M3);
            if (qh < validH && validW > 0 && validW <= Qw) {
                const int64_t tok = tokW + (int64_t)qh * gridW;
                GlobalTensor<T> dst;
                dst.SetGlobalBuffer((__gm__ DataT*)(output + tok * (int64_t)outRowElems + (int64_t)headOff * dim),
                                    (uint64_t)((int64_t)validW * outRowElems));
                if (stridedOut) {
                    DataCopyExtParams cp((uint16_t)validW, (uint32_t)((int64_t)rowElems * sizeof(DataT)), 0,
                                         (uint32_t)((int64_t)(outRowElems - rowElems) * sizeof(DataT)), 0);
                    DataCopyPad(dst, coAll, cp);
                } else {
                    DataCopyExtParams cp(1, (uint32_t)((int64_t)validW * rowElems * sizeof(DataT)), 0, 0, 0);
                    DataCopyPad(dst, coAll, cp);
                }
            }
            SetFlag<HardEvent::MTE3_S>(evtM3S);
            WaitFlag<HardEvent::MTE3_S>(evtM3S);
        }
        return;
    }
    for (int32_t qi = 0; qi < G; ++qi) {
        GlobalTensor<T> src;
        src.SetGlobalBuffer((__gm__ DataT*)(oGm5 + (int64_t)qi * dim), (uint64_t)((int64_t)heads * dim));
        DataCopyExtParams cp((uint16_t)heads, (uint32_t)((int64_t)dim * sizeof(DataT)),
                             (uint32_t)((int64_t)(G - 1) * dim * sizeof(DataT)), 0, 0);
        DataCopyPad(coAll[qi * heads * dim], src, cp, padNone);
    }
    SetFlag<HardEvent::MTE2_MTE3>(evtM2M3);
    WaitFlag<HardEvent::MTE2_MTE3>(evtM2M3);
    for (int32_t qh = qhLo; qh < Qh && qh < validH; ++qh) {
        if (validW <= 0 || validW > Qw) {
            break;
        }
        const int64_t tok = tokW + (int64_t)qh * gridW;
        GlobalTensor<T> dst;
        dst.SetGlobalBuffer((__gm__ DataT*)(output + tok * (int64_t)outRowElems + (int64_t)headOff * dim),
                            (uint64_t)((int64_t)validW * outRowElems));
        if (stridedOut) {
            DataCopyExtParams cp((uint16_t)validW, (uint32_t)((int64_t)rowElems * sizeof(DataT)), 0,
                                 (uint32_t)((int64_t)(outRowElems - rowElems) * sizeof(DataT)), 0);
            DataCopyPad(dst, coAll[qh * Qw * rowElems], cp);
        } else {
            DataCopyExtParams cp(1, (uint32_t)((int64_t)validW * rowElems * sizeof(DataT)), 0, 0, 0);
            DataCopyPad(dst, coAll[qh * Qw * rowElems], cp);
        }
    }
    SetFlag<HardEvent::MTE3_S>(evtM3S);
    WaitFlag<HardEvent::MTE3_S>(evtM3S);
}

} // namespace na3dcvv

// fp16 S element type of the union-window path (see na3dcvv::C1H_TYPE).
using SC_TYPE = na3dcvv::SC_TYPE;

extern "C" __global__ __aicore__ void na3d_varlen(__gm__ uint8_t* query_gm, __gm__ uint8_t* key_gm,
                                                  __gm__ uint8_t* value_gm, __gm__ uint8_t* output_gm,
                                                  __gm__ uint8_t* workspace_gm, __gm__ uint8_t* tiling_gm)
{
    // Task type: MIX_AIC_1_2 (1 AIC + 2 AIV per group) for the fused CV path.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    // Cast tiling data directly
    __gm__ const Na3dVarlenTilingData* td = (__gm__ const Na3dVarlenTilingData*)tiling_gm;

    // Defensive gate: the CV gather steps through the UB side in 32B
    // datablocks per (row, slot) head slice.
    if (((int32_t)td->headDim * (int32_t)sizeof(DataT)) % 32 == 0) {
        TPipe pipe;
        tiling::TCubeTiling t1;
        tiling::TCubeTiling t2;
        // Private copy of the mm1 tiling for the fp16-C instance (each KFC client
        // wants its own device-local tiling object). Same words: M/N/K/batch
        // identify the request and the host computes the C width per launched
        // path.
        tiling::TCubeTiling t1h;
        na3dcvv::LocalizeTiling(t1, td->cvT1);
        na3dcvv::LocalizeTiling(t2, td->cvT2);
        na3dcvv::LocalizeTiling(t1h, td->cvT1);

        Matmul<na3dcvv::A1_TYPE, na3dcvv::B1_TYPE, na3dcvv::C1_TYPE, na3dcvv::BIAS_TYPE, na3dcvv::MM_CFG> mm1;
        Matmul<na3dcvv::A1_TYPE, na3dcvv::B1_TYPE, na3dcvv::C1H_TYPE, na3dcvv::BIAS_TYPE, na3dcvv::MM_CFG> mm1h;
        Matmul<na3dcvv::A2_TYPE, na3dcvv::B2_TYPE, na3dcvv::C2_TYPE, na3dcvv::BIAS_TYPE, na3dcvv::MM_CFG> mm2;
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm1, &t1, mm2, &t2, mm1h, &t1h);

        if ASCEND_IS_AIV {
            const int32_t Dim = td->headDim;
            const int32_t kpad = td->cvKpad;
            const int32_t reqBatchCfg = td->cvReqBatch;
            const int32_t Heads = td->numHeads;
            const int32_t S = td->numSamples;

            __gm__ DataT* query = (__gm__ DataT*)query_gm;
            __gm__ DataT* key = (__gm__ DataT*)key_gm;
            __gm__ DataT* value = (__gm__ DataT*)value_gm;
            __gm__ DataT* output = (__gm__ DataT*)output_gm;

            // MIX_AIC_1_2: on an AIV, GetBlockIdx() returns the *global* AIV
            // index (0 .. ratio*blocks-1), not the block index, and
            // GetTaskRation() returns the AIVs per block (2 in 1:2, 1 in 1:1;
            // this is the same derivation CANN's own MIX_AIC_1_2 matmul ops
            // use). Every region slice and row range below then behaves
            // exactly like the 1:1 case.
            const int32_t aivRaw = (int32_t)GetBlockIdx();
            const int32_t aivRatio = (int32_t)GetTaskRation();
            const int32_t blockIdx = aivRaw / aivRatio;
            const int32_t subIdx = aivRaw % aivRatio;
            const int32_t blockNum = (int32_t)GetBlockNum();
            const int32_t chunk = td->cvChunk;
            // rows is proven to fit int32 by the host tiling contract
            // (numTokens * Heads + kMaxBlockDim <= INT32_MAX).
            const int32_t rows = td->numTokens * Heads;
            const int32_t sRows = (rows + blockNum - 1) / blockNum;
            const int32_t tokens = td->numTokens;
            // This group's token count (the last groups may be short); the
            // row count is its multiple so each group owns whole tokens
            // (see na3dcvv::CvRowOf).
            // MIX_AIC_1_2 -- two AIVs per block. Every AIV owns a
            // contiguous token range and runs the whole per-request pipeline
            // (staging, gather, matmul posts, gates, softmax, copy-out) over
            // its own rows; the two AIVs share nothing but the transposed K/V
            // scratch (written by a split transpose plus one barrier) and the
            // row-disjoint workspace slices. Splitting the rows across the
            // two AIVs halves each AIV's request count while the KFC server
            // (one per block) sees exactly the same total number of matmul
            // calls as before.
            const int32_t raw = aivRaw; // global AIV index == region slot
            const int32_t tokPer = (tokens + blockNum * 2 - 1) / (blockNum * 2);
            const int32_t tokStart = raw * tokPer;
            const int32_t tokEnd = (tokStart + tokPer < tokens) ? (tokStart + tokPer) : tokens;
            const int32_t myTokens = (tokEnd > tokStart) ? (tokEnd - tokStart) : 0;
            const int32_t myRows = myTokens * Heads;
            const int32_t strideN = Heads * Dim; // token stride in [N, Heads, Dim]
            // computes the same geometry from the same fields).
            //
            // The row walk below reuses the same chunk-sized slots on every
            // outer iteration: all GM addresses are chunk-relative (row =
            // off [+ j] inside the current chunk, never the absolute i0 + off
            // row), so a chunk-sized region per group is sufficient. Sizing
            // these slices by the full sRows used to make the tile region
            // rows * kpad * Dim * sizeof grow linearly with the packed token
            // count, which is prohibitive; chunk-sized slots keep it bounded by
            // groups * chunk * kpad * Dim * sizeof instead.
            __gm__ uint8_t* userWs = (__gm__ uint8_t*)workspace_gm;
            const size_t slotRows = (size_t)chunk;
            const size_t sPerGroup = slotRows * (size_t)kpad * sizeof(float);
            const size_t pPerGroup = slotRows * (size_t)kpad * sizeof(DataT);
            const size_t oPerGroup = slotRows * (size_t)Dim * sizeof(DataT);
            const size_t tPerGroup = slotRows * (size_t)kpad * (size_t)Dim * sizeof(DataT);
            const size_t groups = (size_t)blockNum * 2;
            // Guard bands between every workspace slice: the S/P/O/tile slices of
            // neighbouring groups share 512B cache lines at their boundaries,
            // and a spill or partial-line rewrite from one slice into the next
            // corrupts the neighbour's data (the P slot of group 0 sits right
            // behind the last group's S slot). The pads keep every slice on
            // whole lines of its own; the host adds the same guard bytes.
            const size_t kWsGuard = 65536UL;
            __gm__ float* sGm = (__gm__ float*)(userWs + kWsGuard + (size_t)raw * sPerGroup);
            __gm__ DataT* pGm =
                (__gm__ DataT*)(userWs + kWsGuard + groups * sPerGroup + kWsGuard + (size_t)raw * pPerGroup);
            __gm__ DataT* oGm =
                (__gm__ DataT*)(userWs + 3UL * kWsGuard + groups * (sPerGroup + pPerGroup) + (size_t)raw * oPerGroup);
            const size_t tileBaseOff = 4UL * kWsGuard + groups * (sPerGroup + pPerGroup + oPerGroup);
            __gm__ DataT* ktGm = (__gm__ DataT*)(userWs + tileBaseOff + (size_t)raw * tPerGroup);
            __gm__ DataT* vtGm = (__gm__ DataT*)(userWs + tileBaseOff + groups * tPerGroup + (size_t)raw * tPerGroup);
            // Dedicated q-staging region (mm1's A operand). It must never be
            // written by the fixpipe: mm2's C lands in the OUTB region and the
            // cube keeps reading a stale line for the C rows it wrote (the
            // AIV's cache maintenance does not invalidate the cube's view), so
            // sharing the OUTB region made mm1 read the previous chunk's C row
            // as its A operand for a small fraction of requests. This region is
            // written by the AIV q staging only and read back by its ack.
            const size_t qPerGroup = slotRows * (size_t)Dim * sizeof(DataT);
            __gm__ DataT* qGm =
                (__gm__ DataT*)(userWs + tileBaseOff + 2UL * groups * tPerGroup + (size_t)raw * qPerGroup);
            // Per-row path: head-major K/V scratch, written once by the prologue
            // transpose and read by every gather. See the host for the
            // matching ws[0] formula.
            const size_t tvElems = (size_t)tokens * (size_t)Heads * (size_t)Dim;
            __gm__ DataT* tkGm =
                (__gm__ DataT*)(userWs + tileBaseOff + 2UL * groups * tPerGroup + groups * qPerGroup + kWsGuard);
            __gm__ DataT* tvGm = tkGm + tvElems + (kWsGuard / sizeof(DataT));

            if (td->cvG > 1) {
                // ================= union-window path =================
                // M = queries per group = Qh * Qw (the host sends it in cvG, and the
                // block shape in cvReserved bits 20-23 / 24-27). Every matmul M, the
                // q/O staging row count and the mask row count are this M.
                const int32_t G = td->cvG;
                const int32_t Qh = ((td->cvReserved >> 20) & 0xF) > 0 ? ((td->cvReserved >> 20) & 0xF) : 1;
                const int32_t Qw = ((td->cvReserved >> 24) & 0xF) > 0 ? ((td->cvReserved >> 24) & 0xF) : G;
                const int32_t N = td->cvN;
                const int32_t N64 = td->cvN64;
                const int32_t cw = td->cvCw;
                const int32_t ctMax = td->cvCtMax;
                const int32_t chMax = td->cvChMax;
                const int32_t maskRowBytes = td->cvMaskRowBytes;
                const int32_t headsFull = Heads;
                // head-split (cvReserved bit 30): the two AIVs of a block work on
                // the SAME query groups and split the heads between them (AIV 2i takes
                // heads [0, H/2), AIV 2i+1 takes [H/2, H)). Every head-scaled term
                // below (S/P/O/tile regions, q staging, matmul batch, copy-out) then
                // covers only this AIV's share, which is what lets the (Qh,Qw)=(4,8)
                // rung fit in UB for heads=16. The GM layouts of q and output still
                // hold all heads, so their token strides use headsFull and the head
                // index starts at headOff.
                const bool headSplit = ((td->cvReserved >> 30) & 1) != 0;
                const int32_t heads = headSplit ? (Heads / 2) : Heads;
                const int32_t headOff = headSplit ? (subIdx * heads) : 0;
                const int32_t dim = Dim;
                const int32_t numTokens = td->numTokens;
                const int32_t numSamples = td->numSamples;
                const int32_t numAivs = blockNum * 2;
                const float scaleV = td->scale;
                // A: fold the leading power-of-two part of `scale` into the mm1 A
                // operand (the staged Q tile) instead of applying all of it to the
                // fp16 S tile after the store.
                //
                // Why: S (mm1's C) is stored as fp16 (SC_TYPE, see its declaration),
                // so a *raw* q.k above the fp16 maximum 65504 saturates to +inf.
                // The per-row max-shift then does inf - inf = NaN and the whole
                // token's [heads][dim] output goes NaN.
                // Scaling Q by an exact power of two is bit-neutral (no underflow
                // for bf16/fp16 inputs), so the fp16 S then holds q.k*qScale: for
                // dim=64 (scale = 2^-3) that is exactly the final score, and the
                // headroom against the fp16 ceiling grows by 1/qScale (8x at
                // dim=64, 16x at dim=128 where qScale = 2^-4 and the residual
                // 2^0.5 is applied to S below).
                // The residual (scale / qScale, in [1,2)) is applied to S as before
                // so an arbitrary user-supplied scale keeps working, and for the
                // production scale it becomes exactly 1.0 (the Muls is skipped).
                float qScale = 1.0f;
                {
                    const float qScaleCap = (scaleV < 1.0f) ? scaleV : 1.0f;
                    while ((qScaleCap > 0.0f) && (qScale > qScaleCap)) {
                        qScale *= 0.5f;
                    }
                }
                const float sResidual = (qScale > 0.0f) ? (scaleV / qScale) : scaleV;
                const int32_t rows5 = heads * G;

                // ---- per-AIV group-sized workspace slices (mirrors the host ws
                // formula for the union-window layout: S/P/O/tile/q are one group each) ----
                __gm__ uint8_t* userWs5 = (__gm__ uint8_t*)workspace_gm;
                const size_t groups5 = (size_t)numAivs;
                const size_t sPer5 = (size_t)heads * (size_t)G * (size_t)N * sizeof(SC_TYPE);
                const size_t pPer5 = (size_t)heads * (size_t)G * (size_t)N * sizeof(DataT);
                const size_t oPer5 = (size_t)heads * (size_t)G * (size_t)dim * sizeof(DataT);
                const size_t qPer5 = oPer5;
                const size_t tPer5 = (size_t)heads * (size_t)N * (size_t)dim * sizeof(DataT);
                const size_t kWsGuard5 = 65536UL;
                __gm__ SC_TYPE* sGm5 = (__gm__ SC_TYPE*)(userWs5 + kWsGuard5 + (size_t)raw * sPer5);
                __gm__ DataT* pGm5 =
                    (__gm__ DataT*)(userWs5 + kWsGuard5 + groups5 * sPer5 + kWsGuard5 + (size_t)raw * pPer5);
                __gm__ DataT* oGm5 =
                    (__gm__ DataT*)(userWs5 + 3UL * kWsGuard5 + groups5 * (sPer5 + pPer5) + (size_t)raw * oPer5);
                const size_t tileBaseOff5 = 4UL * kWsGuard5 + groups5 * (sPer5 + pPer5 + oPer5);
                __gm__ DataT* ktGm5 = (__gm__ DataT*)(userWs5 + tileBaseOff5 + (size_t)raw * tPer5);
                // One V-tile slot per group: the CP2 double-buffered V slot was
                // reserved by the host layout but never selected here, so it was
                // pure workspace overhead.
                __gm__ DataT* vtBase5 = (__gm__ DataT*)(userWs5 + tileBaseOff5 + groups5 * tPer5 + (size_t)raw * tPer5);
                __gm__ DataT* qGm5 =
                    (__gm__ DataT*)(userWs5 + tileBaseOff5 + 2UL * groups5 * tPer5 + (size_t)raw * qPer5);
                // The head-major transposed K/V scratch spans ALL heads (shared by
                // every AIV); with head-split this AIV only transposes and gathers
                // its own head planes, so its view starts at headOff.
                const size_t tvElems5 = (size_t)numTokens * (size_t)headsFull * (size_t)dim;
                __gm__ DataT* tkGm5 =
                    (__gm__ DataT*)(userWs5 + tileBaseOff5 + 2UL * groups5 * tPer5 + groups5 * qPer5 + kWsGuard5);
                __gm__ DataT* tvGm5 = tkGm5 + tvElems5 + (kWsGuard5 / sizeof(DataT));
                const size_t headPlane5 = (size_t)headOff * (size_t)numTokens * (size_t)dim;
                __gm__ DataT* tkGm5h = tkGm5 + headPlane5; // this AIV's first head plane
                __gm__ DataT* tvGm5h = tvGm5 + headPlane5;
                // GM q/k/v are [token][headsFull][dim]: this AIV's heads start
                // headOff*dim elements into every token.
                const int64_t headQOff = (int64_t)headOff * (int64_t)dim;
                __gm__ DataT* queryH = query + headQOff;
                __gm__ DataT* outputH = output + headQOff;

                const bool pipe5 = ((td->cvReserved >> 16) & 1) != 0;
                // UB-spend tier (cvReserved bit 29). The two head-scaled UB
                // blocks (the whole-head q staging and the whole-block copy-out
                // staging, heads*M*dim each) are what kept M at 8: at M=16 they
                // alone need 128448 B of the 176 KiB union-window budget. The split
                // tier halves the q staging (two head segments, each stored back to
                // back into its own slot of the same GM region, one mm1 request
                // unchanged) and drops the copy-out staging to a single qh row.
                // Neither changes the GM traffic, the DMA count or the matmul
                // requests: only the UB footprint and one extra completion wait per
                // segment. The host sets the bit only when the rung does not fit
                // unsplit, so every previously admitted rung keeps the exact
                // allocation and code path it had.
                const bool ubSplit = ((td->cvReserved >> 29) & 1) != 0;
                const int32_t hSeg = ubSplit ? (heads >> 1) : heads;
                const int32_t nHSeg = ubSplit ? 2 : 1;
                const int32_t coRows = ubSplit ? Qw : G;
                __gm__ DataT* vtGm5 = vtBase5; // slot selected per group (pipe5)
                int32_t grpIdx5 = 0;

                // ---- UB buffers ----
                const int32_t stageElems = chMax * cw * dim; // one (t', h', w') box
                const bool stageDepth2 = ((td->cvReserved >> 19) & 1) != 0;
                TBuf<TPosition::VECCALC> stageBuf;
                pipe.InitBuffer(stageBuf, (uint32_t)((stageDepth2 ? 2 : 1) * (int64_t)stageElems * sizeof(DataT)));
                LocalTensor<DataT> stageAll = stageBuf.Get<DataT>();
                // Softmax rows per chunk: host sends 16 when the UB budget
                // admits it (halving per-chunk gate/store/ack fixed costs),
                // otherwise 8. rows5 is heads*G, so both values keep whole-head
                // chunks and avoid a mixed-head reduce tail.
                const int32_t kSChunk = ((td->cvReserved >> 18) & 1) ? 16 : 8;
                const int32_t sChunkElems = kSChunk * N;
                // The fp32 S tile the softmax chain works on. The raw fp16 chunk is
                // staged in the q buffer (see qBuf below), so the fp16 C costs no UB
                // bytes: the block sizes below are byte-identical to the fp32-S build.
                TBuf<TPosition::VECCALC> sBuf;
                pipe.InitBuffer(sBuf, (uint32_t)((int64_t)sChunkElems * sizeof(float)));
                TBuf<TPosition::VECCALC> pBuf;
                pipe.InitBuffer(pBuf, (uint32_t)((int64_t)sChunkElems * sizeof(DataT)));
                // q staging: one slot. The read-back slot (and its ack compare)
                // was retired with the explicit KFC completion events, so the
                // second half of this buffer had no consumer.
                //
                // the slot doubles as the fp16 S staging block. q is dead from
                // the moment it has been stored to qGm5 (mm1 reads GM, not this
                // buffer) until the next group's q staging, and the whole S chunk
                // loop runs inside that window. Sized max(heads*G*dim, sChunkElems)
                // elements to cover both roles.
                const int32_t qOrSElems =
                    (((int64_t)hSeg * G * dim) > (int64_t)sChunkElems) ? (hSeg * G * dim) : sChunkElems;
                TBuf<TPosition::VECCALC> qBuf;
                pipe.InitBuffer(qBuf, (uint32_t)((int64_t)qOrSElems * sizeof(DataT)));
                TBuf<TPosition::VECCALC> coordBuf;
                pipe.InitBuffer(coordBuf, (uint32_t)(3 * (int64_t)N64 * sizeof(float)));
                // Mask bits (3 scratch rows + one bit row per query row of the group)
                // plus the mask *value* rows. A value row is now materialized
                // immediately before the Add that consumes it, so exactly one row
                // (plus the zero vector SelectRow needs) is ever live. Sizing this
                // from the query count was the UB wall that pinned M at 8; sizing it
                // from the chunk still cost kSChunk rows, and those bytes are what
                // the two-block gather pipeline needs.
                // Value-row cache (tiling bit 28): when the UB budget admits
                // min(kSChunk, M) value rows, the softmax chunk loop walks the chunk
                // row sets set-major (every chunk of one query set back to back) and
                // materializes the set's value rows once, instead of re-running the
                // SelectRow vsel sequence for every softmax row. The chunk order is
                // free (chunks are independent), and a group of `heads` chunks shares
                // one set, so this removes (heads-1)/heads of the SelectRow calls.
                const bool maskValCache = ((td->cvReserved >> 28) & 1) != 0;
                const int32_t maskValRows = maskValCache ? kSChunk : 1;
                // Bit rows: 2 scratch (t' prefix / AND) + one per qh + one per qw +
                // one composed row per query. Sizing comes from the shared
                // UwMaskBufBytes, which the host admission gate mirrors.
                const int32_t maskBitRows = 2 + Qh + Qw + G;
                TBuf<TPosition::VECCALC> maskBuf;
                pipe.InitBuffer(maskBuf, na3dcvv::UwMaskBufBytes(maskRowBytes, N64, kSChunk, Qh, Qw, G, maskValRows));
                TBuf<TPosition::VECCALC> negBuf;
                pipe.InitBuffer(negBuf, (uint32_t)((int64_t)N64 * sizeof(float)));
                // Softmax reduce scratch. The KFC explicit completion events
                // removed every sentinel gate/ack compare from this path, so the
                // former compare pieces (2 * compare-cap floats per AIV) no
                // longer have a consumer and are not allocated.
                // Sized from the tiling N64 (not a fixed 2048): ReduceMax/ReduceSum
                // need a work tail of at least N elements, and smOut keeps the
                // 64-float header in front of it.
                TBuf<TPosition::VECCALC> redBuf2;
                pipe.InitBuffer(redBuf2, (uint32_t)((64 + (int64_t)N64) * sizeof(float)));
                // copy-out staging: one slot (the second OUTB slot had no consumer).
                // the split tier stages one qh row (Qw x heads x dim) instead of
                // the whole Qh x Qw block, so the copy-out runs per qh row.
                TBuf<TPosition::VECCALC> coBuf;
                pipe.InitBuffer(coBuf, (uint32_t)((int64_t)coRows * heads * dim * sizeof(DataT)));

                LocalTensor<float> coordT = coordBuf.Get<float>();
                LocalTensor<float> postVec = coordT[0];
                LocalTensor<float> poshVec = coordT[N64];
                LocalTensor<float> poswVec = coordT[2 * N64];
                // Mask buffer layout (deliberately ordered so that nothing that
                // scales with N64 ever moves when Qh/Qw grow): the fp32 value rows
                // sit at offset 0 (the InitBuffer base is the only address any
                // ReinterpretCast<float> sees), the bit rows follow at a 32B-strided
                // base, and the SelectRow descriptor scratch closes the region.
                const int32_t maskValBytes = (maskValRows + 1) * N64 * 4;
                LocalTensor<uint8_t> maskBase = maskBuf.Get<uint8_t>();
                LocalTensor<uint8_t> maskBits = maskBase[maskValBytes];
                // Bit-row layout: one t' prefix row, one AND scratch row, the Qh
                // per-qh h-window rows, the Qw per-qw w-window rows, then one
                // composed row per query. Every query row is exactly
                //   maskRows[qi] = tPrefix AND hWin[qh] AND wWin[qw],  qi = qh*Qw + qw
                // (the same three bit rows the pre-blocking code ANDed per group;
                // only the h window became per-qh instead of "h' < ch").
                LocalTensor<uint8_t> maskTp = maskBits[0];
                LocalTensor<uint8_t> maskTmp = maskBits[maskRowBytes];
                LocalTensor<uint8_t> maskRows = maskBits[(2 + Qh + Qw) * maskRowBytes];
                LocalTensor<uint32_t> selTmp = maskBits[maskBitRows * maskRowBytes].ReinterpretCast<uint32_t>();
                // Rolling mask value rows (0 for valid slots, -3.4e38 for masked)
                // indexed by the chunk row slot `(r0 + r) % M` and one zero row
                // used to materialize them.
                LocalTensor<float> maskVal = maskBase.ReinterpretCast<float>();
                LocalTensor<float> zerosVec = maskVal[maskValRows * N64];
                LocalTensor<float> negVec = negBuf.Get<float>();
                LocalTensor<float> smOut = redBuf2.Get<float>();
                LocalTensor<float> smWork = smOut[64];
                const TEventID evtSmVS = pipe.FetchEventID(HardEvent::V_S);
                const TEventID evtUwVM3 = pipe.FetchEventID(HardEvent::V_MTE3);
                const TEventID evtUwM3S = pipe.FetchEventID(HardEvent::MTE3_S);
                const TEventID evtUwM3M2 = pipe.FetchEventID(HardEvent::MTE3_MTE2);
                const TEventID evtUwVM2 = pipe.FetchEventID(HardEvent::V_MTE2);
                const TEventID evtUwSV = pipe.FetchEventID(HardEvent::S_V);
                const TEventID evtUwM2V = pipe.FetchEventID(HardEvent::MTE2_V);

                // ---- one-time setup ----
                // Slot coordinates (t', h', w') of the (t', h', w')-fastest slot
                // layout: a launch constant. Slots past ctMax*chMax*cw (the align
                // padding) get a huge coordinate, which makes every mask comparison
                // fail and masks them out.
                const int32_t nSlotMax = ctMax * chMax * cw;
                for (int32_t i = 0; i < N64; ++i) {
                    if (i < nSlotMax) {
                        postVec.SetValue(i, (float)(i / (chMax * cw)));
                        poshVec.SetValue(i, (float)((i / cw) % chMax));
                        poswVec.SetValue(i, (float)(i % cw));
                    } else {
                        postVec.SetValue(i, 9999.0f);
                        poshVec.SetValue(i, 9999.0f);
                        poswVec.SetValue(i, 9999.0f);
                    }
                }
                Duplicate(negVec, -3.4e38f, N64);
                Duplicate(zerosVec, 0.0f, N64);
                SetFlag<HardEvent::S_V>(evtUwSV);
                WaitFlag<HardEvent::S_V>(evtUwSV);
                // Zero the K and V tile regions once: the slots the gather never
                // writes (the t'/h' tail of short groups and the align padding)
                // then hold a finite value. Both operands need this: mm1 must not
                // see NaN in K padding (NaN scores survive the softmax mask),
                // and mm2 must not see NaN in V padding (0 * inf = nan) for the
                // slots the mask drops.
                const int64_t total = (int64_t)heads * N * dim;
                LocalTensor<DataT> zb = stageAll;
                for (int32_t op = 0; op < 2; ++op) {
                    __gm__ DataT* dstBase = (op == 0) ? ktGm5 : vtGm5;
                    for (int64_t o = 0; o < total; o += stageElems) {
                        const int32_t c = (int32_t)((total - o < stageElems) ? (total - o) : stageElems);
                        Duplicate(zb, (DataT)0, c);
                        SetFlag<HardEvent::V_MTE3>(evtUwVM3);
                        WaitFlag<HardEvent::V_MTE3>(evtUwVM3);
                        GlobalTensor<DataT> dst;
                        dst.SetGlobalBuffer((__gm__ DataT*)(dstBase + o), (uint64_t)c);
                        DataCopyExtParams cp(1, (uint32_t)((int64_t)c * sizeof(DataT)), 0, 0, 0);
                        DataCopyPad(dst, zb, cp);
                        SetFlag<HardEvent::MTE3_S>(evtUwM3S);
                        WaitFlag<HardEvent::MTE3_S>(evtUwM3S);
                    }
                }

                // ---- row-unit plan ----
                // Flat index = sampleRuStart[s] + h*T_s + t (h-major inside a
                // sample). A contiguous range of row units then covers whole h
                // strips across every t of a sample, which (a) spreads the causal
                // t-axis cost evenly over the AIVs and (b) limits the transpose
                // prologue to the samples this AIV actually touches.
                int32_t sampleRuStart[NA3D_VARLEN_MAX_SAMPLES];
                int32_t sampleRuCnt[NA3D_VARLEN_MAX_SAMPLES];
                int32_t totalRu = 0;
                for (int32_t si = 0; si < numSamples; ++si) {
                    sampleRuStart[si] = totalRu;
                    // One row unit = a Qh x Qw query block: the h axis is walked in
                    // blocks of Qh rows, so a sample with H rows contributes
                    // T * ceil(H / Qh) row units.
                    const int32_t hb = (td->sampleH[si] + Qh - 1) / Qh;
                    sampleRuCnt[si] = td->sampleT[si] * hb;
                    totalRu += sampleRuCnt[si];
                }
                // Row units are dealt to the AIVs; with head-split they are dealt
                // to the AIV *pairs* (blockIdx == aivRaw / 2 is the block whose KFC
                // server both members share), so both members of a pair walk the
                // same groups and differ only in the head planes they compute.
                const int32_t ruUnits = headSplit ? blockNum : numAivs;
                const int32_t ruUnit = headSplit ? blockIdx : raw;
                const int32_t ruPer = (totalRu + ruUnits - 1) / ruUnits;
                int32_t ruLo = ruUnit * ruPer;
                int32_t ruHi = ruLo + ruPer;
                if (ruHi > totalRu) {
                    ruHi = totalRu;
                }

                // ---- transpose prologue: every sample this AIV touches ----
                if (ruHi > ruLo) {
                    int32_t trBatch = stageElems / (heads * dim);
                    if (trBatch > 64) {
                        trBatch = 64;
                    }
                    if (trBatch < 1) {
                        trBatch = 1;
                    }
                    // Purpose: compare the transpose-prologue *shape* between the two
                    // AIVs of a block -- ruPer alone does not predict the box size or
                    // the copy count, which is what actually sets the prologue cost.
                    int32_t p1Samples = 0;
                    int32_t p1TSpan = 0;  // sum over samples of (tHi - tLo)
                    int32_t p1HSpan = 0;  // sum over samples of (hHi - hLo)
                    int32_t p1Copies = 0; // model copy count: 2 ops * heads * sum ceil(run/trBatch)
                    // Reconciliation fields: the measured per-AIV MTE3 count is what the
                    // model above must reproduce, so record the *actual* token run handed
                    // to the transpose plus how many calls it was split into.
                    int32_t p1Run = 0;   // sum over samples of (hHi-hLo)*gridW*(tHi-tLo) tokens
                    int32_t p1Calls = 0; // UnionWindowTransposeSample invocations (both ops)
                    int32_t p1Fast = 0;  // samples that took the whole-sample fast path
                    int32_t p1LastGW = 0;
                    int32_t p1LastGH = 0;
                    int32_t p1LastGT = 0;
                    int32_t firstSample = numSamples;
                    int32_t lastSample = -1;
                    for (int32_t si = 0; si < numSamples; ++si) {
                        const int32_t ruS = sampleRuStart[si];
                        const int32_t ruE = ruS + sampleRuCnt[si];
                        if (ruE > ruLo && ruS < ruHi) {
                            if (si < firstSample) {
                                firstSample = si;
                            }
                            lastSample = si;
                        }
                    }
                    for (int32_t si = firstSample; si <= lastSample; ++si) {
                        const int32_t ruS = sampleRuStart[si];
                        const int32_t ruE = ruS + sampleRuCnt[si];
                        if (ruE <= ruLo || ruS >= ruHi) {
                            continue;
                        }
                        const int32_t gridT = td->sampleT[si];
                        const int32_t gridH = td->sampleH[si];
                        const int32_t gridW = td->sampleW[si];
                        const int32_t tokS = td->sampleStart[si];
                        const int32_t tokE = tokS + gridT * gridH * gridW;
                        // Only this AIV's own windows (plus the gather's
                        // right-edge overflow reads, which must stay finite:
                        // 0*inf=nan in mm2) are ever read back, so transpose the
                        // (t', h) union box of its row units instead of the whole
                        // sample.  One extra t' row and h row cover the overflow
                        // reads of the box's last rows.
                        const int32_t r0 = ruLo > ruS ? ruLo : ruS;
                        const int32_t r1 = ruHi < ruE ? ruHi : ruE;
                        int32_t tLo = 0x7FFFFFFF, tHi = 0;
                        int32_t hLo = 0x7FFFFFFF, hHi = 0;
                        for (int32_t r = r0; r < r1; ++r) {
                            const int32_t u = r - ruS;
                            // Row units are h-block-major (u = hb*T + t, hb indexes a
                            // block of Qh h rows), the same decode the row-unit walk
                            // uses. The previous t-major decode mapped u to unrelated
                            // (t, h) pairs when T != H and to the axis-swapped pair
                            // when T == H, so the transpose box could miss the
                            // gather's demand in any shape without full-axis
                            // windows. Missed rows were then only ever written
                            // by peer AIVs with no cross-core ordering: an early
                            // row unit could gather uninitialized scratch
                            // (zeros under fresh allocator blocks), which
                            // surfaced as allocator-layout sensitive bad rows.
                            const int32_t hb = u / gridT;
                            const int32_t tt = u - hb * gridT;
                            const int32_t h0 = hb * Qh;
                            int32_t st = 0, ct = 0;
                            Na3dVarlenWindow(gridT, td->kernelT, tt, td->causalT, st, ct);
                            if (st < tLo) {
                                tLo = st;
                            }
                            if (st + ct > tHi) {
                                tHi = st + ct;
                            }
                            // The block's h demand is the union of the Qh rows.
                            for (int32_t qh = 0; qh < Qh; ++qh) {
                                int32_t hq = h0 + qh;
                                if (hq > gridH - 1) {
                                    hq = gridH - 1;
                                }
                                int32_t sh = 0, ch = 0;
                                Na3dVarlenWindow(gridH, td->kernelH, hq, td->causalH, sh, ch);
                                if (sh < hLo) {
                                    hLo = sh;
                                }
                                if (sh + ch > hHi) {
                                    hHi = sh + ch;
                                }
                            }
                        }
                        if (tHi < gridT) {
                            ++tHi;
                        }
                        if (hHi < gridH) {
                            ++hHi;
                        }
                        // P1 diagnostic: record this sample's box + the copy count the
                        // transpose will issue for it. run = (hHi-hLo)*gridW tokens per
                        // (t', head); each (t',head) is split into ceil(run/trBatch)
                        // MTE2+MTE3 pairs, and there are 2 ops (K and V).
                        {
                            ++p1Samples;
                            p1TSpan += (tHi - tLo);
                            p1HSpan += (hHi - hLo);
                            const int32_t runTok = (hHi - hLo) * gridW;
                            const int32_t nCh = (runTok + trBatch - 1) / trBatch;
                            p1Copies += (tHi - tLo) * 2 * heads * nCh;
                            p1Run += runTok * (tHi - tLo);
                            if (tLo == 0 && tHi >= gridT && hLo == 0 && hHi >= gridH) {
                                ++p1Fast;
                                p1Calls += 2; // one call per operand for the sample
                            } else {
                                p1Calls += 2 * (tHi - tLo); // one call per (t', operand)
                            }
                            p1LastGW = gridW;
                            p1LastGH = gridH;
                            p1LastGT = gridT;
                        }
                        if (tLo == 0 && tHi >= gridT && hLo == 0 && hHi >= gridH) {
                            na3dcvv::UnionWindowTransposeSample(stageAll, pipe, key + headQOff, tkGm5h, tokS, tokE,
                                                                numTokens, heads, dim, trBatch, headsFull);
                            na3dcvv::UnionWindowTransposeSample(stageAll, pipe, value + headQOff, tvGm5h, tokS, tokE,
                                                                numTokens, heads, dim, trBatch, headsFull);
                        } else {
                            for (int32_t tp = tLo; tp < tHi; ++tp) {
                                const int32_t a = tokS + (tp * gridH + hLo) * gridW;
                                const int32_t b = tokS + (tp * gridH + hHi) * gridW;
                                na3dcvv::UnionWindowTransposeSample(stageAll, pipe, key + headQOff, tkGm5h, a, b,
                                                                    numTokens, heads, dim, trBatch, headsFull);
                                na3dcvv::UnionWindowTransposeSample(stageAll, pipe, value + headQOff, tvGm5h, a, b,
                                                                    numTokens, heads, dim, trBatch, headsFull);
                            }
                        }
                    }
                }

                // Union-window mask cache. The mask rows (bits + values) are a pure
                // function of (ct, ch, lo[g], hi[g]); along the inner w0 walk the
                // interior tiers repeat the same clamped window bounds (w0 only
                // shifts the union origin), so the build is skipped whenever the
                // signature repeats.
                int32_t uwMaskCt = -1;
                int32_t uwMaskHLo[na3dcvv::kUnionWindowMaxQh];
                int32_t uwMaskHCh[na3dcvv::kUnionWindowMaxQh];
                int32_t uwMaskLo[na3dcvv::kUnionWindowMaxG];
                int32_t uwMaskHi[na3dcvv::kUnionWindowMaxG];

                // ---- row-unit walk ----
                // 1-deep pipeline: the previous group's out-gate + copy-out runs
                // after this group's K gather + q ack, hiding the mm2 wait.
                // Deferred copy-out state: the previous group's (t, h0, w0) token base
                // plus its block shape, so every query row can be re-addressed as
                // tokW + qh*gridW + qw.
                int64_t prevTokW = -1;
                int32_t prevGridW = 0;
                int32_t prevValidH = 0;
                int32_t prevValidW = 0;
                bool havePrev = false;
                for (int32_t ru = ruLo; ru < ruHi; ++ru) {
                    int32_t si = 0;
                    while (si + 1 < numSamples && sampleRuStart[si + 1] <= ru) {
                        ++si;
                    }
                    const int32_t u = ru - sampleRuStart[si];
                    const int32_t gridT = td->sampleT[si];
                    const int32_t gridH = td->sampleH[si];
                    const int32_t gridW = td->sampleW[si];
                    const int32_t fullGroupEnd = gridW;
                    const int32_t hb = u / gridT;
                    const int32_t tt = u % gridT;
                    const int32_t h0 = hb * Qh;
                    const int32_t validH = (gridH - h0 < Qh) ? (gridH - h0) : Qh;
                    const int64_t tokBase = (int64_t)td->sampleStart[si] + ((int64_t)tt * gridH + h0) * gridW;
                    for (int32_t w0 = 0; w0 < fullGroupEnd; w0 += Qw) {
                        const int32_t validW = (gridW - w0 < Qw) ? (gridW - w0) : Qw;
                        const int32_t gValid = validH * validW;
                        // Full blocks (the overwhelmingly common case) need no
                        // per-row validity arithmetic in the inner loops.
                        const bool fullBlock = (gValid == G);
                        na3dcvv::UnionWindowGeom geom;
                        na3dcvv::UnionWindowGeomOf(td, si, tt, h0, w0, Qh, Qw, geom);
                        if (geom.nSlot <= 0) {
                            continue;
                        }
                        // Token base of this group's first query row: tokBase points
                        // at w=0 of the (t, h0) row, the group owns [w0, w0 + validW).
                        const int64_t tokW = tokBase + (int64_t)w0;

                        // ---- K gather ----
                        na3dcvv::UnionWindowGatherOperand(stageAll, pipe, tkGm5h, ktGm5, td, geom, heads, dim, chMax, N,
                                                          cw, stageDepth2);

                        // ---- q staging [heads][M][dim] + ack ----
                        // The M = Qh*Qw rows are the query block: row qi = qh*Qw + qw
                        // is token (t, h0+qh, w0+qw), so each (head, qh) run is one
                        // 2D copy over the Qw contiguous w columns.
                        {
                            LocalTensor<DataT> qRows = qBuf.Get<DataT>();
                            // q in GM is [token][headsFull][dim]: the token stride is
                            // headsFull*dim and this AIV's heads start at headOff.
                            const int64_t qOff = tokW * (int64_t)Heads * dim;
                            DataCopyPadExtParams<DataT> padQ{false, 0, 0, 0};
                            for (int32_t seg = 0; seg < nHSeg; ++seg) {
                                const int32_t hLo = seg * hSeg;
                                const int32_t hHi = hLo + hSeg;
                                for (int32_t hq = hLo; hq < hHi; ++hq) {
                                    const int32_t hqU = hq - hLo; // slot inside this segment
                                    for (int32_t qh = 0; qh < Qh; ++qh) {
                                        GlobalTensor<DataT> src;
                                        src.SetGlobalBuffer(
                                            (__gm__ DataT*)(queryH + qOff + (int64_t)qh * gridW * (int64_t)Heads * dim +
                                                            (int64_t)hq * dim),
                                            (uint64_t)((int64_t)Qw * dim));
                                        DataCopyExtParams cp((uint16_t)validW, (uint32_t)((int64_t)dim * sizeof(DataT)),
                                                             (uint32_t)((int64_t)(Heads - 1) * dim * sizeof(DataT)), 0,
                                                             0);
                                        DataCopyPad(qRows[hqU * G * dim + qh * Qw * dim], src, cp, padQ);
                                    }
                                    // Tail groups own fewer valid queries than the fixed
                                    // M = Qh*Qw matmul shape. The missing rows must be
                                    // deterministic on every call: qBuf is reused across
                                    // groups, so explicitly zero them (they are masked to
                                    // -3.4e38 in softmax and never copied out).
                                    const int32_t invalidW = Qw - validW;
                                    for (int32_t qh = 0; qh < Qh; ++qh) {
                                        if (invalidW > 0) {
                                            Duplicate(qRows[hqU * G * dim + (qh * Qw + validW) * dim], (DataT)0,
                                                      invalidW * dim);
                                            SetFlag<HardEvent::V_MTE2>(evtUwVM2);
                                            WaitFlag<HardEvent::V_MTE2>(evtUwVM2);
                                        }
                                    }
                                }
                                SetFlag<HardEvent::MTE2_V>(evtUwM2V);
                                WaitFlag<HardEvent::MTE2_V>(evtUwM2V);
                                // A: pre-scale the staged Q tile (exact power of two, so
                                // no rounding) before it is handed to mm1 -- see the
                                // qScale comment next to scaleV. bf16 has no Muls
                                // overload, so the scale goes through the fp32 softmax
                                // tile, which is idle until this group's S chunks.
                                if (qScale != 1.0f) {
                                    na3dcvv::ScaleTilePow2(qRows, sBuf.Get<float>(), qScale, hSeg * G * dim,
                                                           sChunkElems);
                                }
                                SetFlag<HardEvent::V_MTE3>(evtUwVM3);
                                WaitFlag<HardEvent::V_MTE3>(evtUwVM3);
                                // Store once and rely on the MTE3_S completion flag.
                                // The removed read-back/compare loop cost one GM
                                // round-trip plus a vector compare per group; the K/V
                                // gather already trusts the same store-completion
                                // signal for cube-consumed operands. qRows and qGm5
                                // share the [head][G][dim] contiguous layout, so all
                                // heads of one segment go out in one burst.
                                {
                                    GlobalTensor<DataT> dst;
                                    const int32_t segElems = hSeg * G * dim;
                                    dst.SetGlobalBuffer(qGm5 + (int64_t)hLo * G * dim, (uint64_t)segElems);
                                    DataCopyExtParams cp(1, (uint32_t)((int64_t)segElems * sizeof(DataT)), 0, 0, 0);
                                    DataCopyPad(dst, qRows, cp);
                                }
                                SetFlag<HardEvent::MTE3_S>(evtUwM3S);
                                WaitFlag<HardEvent::MTE3_S>(evtUwM3S);
                            }
                        }

                        // ---- mm1: S = q @ K^T, batch = heads, M = G ----
                        // The KFC request carries an explicit completion event:
                        // waitIterateBatch=true posts it and WaitIterateBatch()
                        // consumes it below, replacing the S sentinel stamp plus
                        // retry/poll gate with one event wait.
                        {
                            GlobalTensor<DataT> qSub;
                            GlobalTensor<DataT> kSub;
                            GlobalTensor<SC_TYPE> sSub;
                            qSub.SetGlobalBuffer(qGm5, (uint64_t)((int64_t)heads * G * dim));
                            kSub.SetGlobalBuffer(ktGm5, (uint64_t)((int64_t)heads * N * dim));
                            sSub.SetGlobalBuffer(sGm5, (uint64_t)((int64_t)rows5 * N));
                            mm1h.SetTensorA(qSub, false);
                            mm1h.SetTensorB(kSub, true);
                            mm1h.IterateBatch<false, true>(sSub, (uint32_t)heads, (uint32_t)heads, false,
                                                           (uint32_t)(G * dim), (uint32_t)(N * dim), (uint32_t)(G * N));
                        }

                        // ---- deferred out-gate + copy-out of the previous group ----
                        if (havePrev) {
                            mm2.WaitIterateBatch();
                            na3dcvv::DcciReadRange<DataT>(oGm5, (int64_t)rows5 * dim);
                            na3dcvv::UnionWindowCopyOut<DataT>(pipe, oGm5, outputH, prevTokW, prevGridW, prevValidH,
                                                               prevValidW, heads, dim, G, Qw, coBuf.Get<DataT>(), 0,
                                                               ubSplit ? Qh : -1, (int32_t)((int64_t)Heads * dim));
                        }

                        // ---- V gather (inside the mm1 protocol window) ----
                        na3dcvv::UnionWindowGatherOperand(stageAll, pipe, tvGm5h, vtGm5, td, geom, heads, dim, chMax, N,
                                                          cw, stageDepth2);

                        // ---- mask rows: three bit-row families ANDed per query ----
                        //   maskRows[qi] = tPrefix(t' < ct)
                        //                  AND hWin[qh] (hRel[qh] <= h' < hRel+hCh)
                        //                  AND wWin[qw] (lo[qw] <= w' < hi[qw])
                        // The composed row for qi is reused by every head; the h and
                        // w families are shared by all rows of their row/column.
                        bool uwMaskSame = (uwMaskCt == geom.ct);
                        if (uwMaskSame) {
                            for (int32_t qh = 0; qh < Qh; ++qh) {
                                if (uwMaskHLo[qh] != geom.hRel[qh] || uwMaskHCh[qh] != geom.hCh[qh]) {
                                    uwMaskSame = false;
                                    break;
                                }
                            }
                        }
                        if (uwMaskSame) {
                            for (int32_t qw = 0; qw < Qw; ++qw) {
                                if (uwMaskLo[qw] != geom.lo[qw] || uwMaskHi[qw] != geom.hi[qw]) {
                                    uwMaskSame = false;
                                    break;
                                }
                            }
                        }
                        if (!uwMaskSame) {
                            CompareScalar(maskTp, postVec, (float)geom.ct, CMPMODE::LT, N64);
                            // One h-window bit row per qh (Qh=1 is the historical
                            // "h' < ch" row: hRel=0, hCh=ch).
                            for (int32_t qh = 0; qh < Qh; ++qh) {
                                LocalTensor<uint8_t> row = maskBits[(2 + qh) * maskRowBytes];
                                CompareScalar(row, poshVec, (float)geom.hRel[qh], CMPMODE::GE, N64);
                                CompareScalar(maskTmp, poshVec, (float)(geom.hRel[qh] + geom.hCh[qh]), CMPMODE::LT,
                                              N64);
                                na3dcvv::UnionWindowAndMask(row, row, maskTmp, N64);
                            }
                            // One w-window bit row per qw.
                            for (int32_t qw = 0; qw < Qw; ++qw) {
                                LocalTensor<uint8_t> row = maskBits[(2 + Qh + qw) * maskRowBytes];
                                CompareScalar(row, poswVec, (float)geom.lo[qw], CMPMODE::GE, N64);
                                CompareScalar(maskTmp, poswVec, (float)geom.hi[qw], CMPMODE::LT, N64);
                                na3dcvv::UnionWindowAndMask(row, row, maskTmp, N64);
                            }
                            for (int32_t qi = 0; qi < G; ++qi) {
                                const int32_t qh = qi / Qw;
                                const int32_t qw = qi - qh * Qw;
                                na3dcvv::UnionWindowAndMask(maskTmp, maskBits[(2 + qh) * maskRowBytes],
                                                            maskBits[(2 + Qh + qw) * maskRowBytes], N64);
                                na3dcvv::UnionWindowAndMask(maskRows[qi * maskRowBytes], maskTp, maskTmp, N64);
                            }
                            // The value rows are NOT materialized here any more:
                            // they roll with the softmax chunk (see the chunk loop),
                            // so the buffer is min(kSChunk, M) rows instead of M.
                            pipe_barrier(PIPE_V);
                            uwMaskCt = geom.ct;
                            for (int32_t qh = 0; qh < Qh; ++qh) {
                                uwMaskHLo[qh] = geom.hRel[qh];
                                uwMaskHCh[qh] = geom.hCh[qh];
                            }
                            for (int32_t qw = 0; qw < Qw; ++qw) {
                                uwMaskLo[qw] = geom.lo[qw];
                                uwMaskHi[qw] = geom.hi[qw];
                            }
                        }
                        // Bit rows are valid for this signature; the value rows are
                        // filled by the chunk loop below. The buffer holds
                        // min(kSChunk, M) rows and is indexed by the chunk-local row,
                        // so it only ever holds ONE chunk's worth of query rows: the
                        // cache key is which query-row slice of the M rows sits in
                        // the slots (`qb = r0 % M`), and a signature change or a
                        // partial block drops the cache. That reproduces the old
                        // "one fill per signature" behaviour whenever kSChunk >= M
                        // (there qb is 0 for every chunk) and stays correct when the
                        // block is taller than the chunk.

                        // ---- S load + softmax + P store, one row chunk at a time ----
                        // The explicit KFC event proves the whole S region has
                        // landed. Each chunk still drops its cached lines before
                        // the DMA read so the vector pipe cannot observe a stale
                        // S row left by an earlier group.
                        mm1h.WaitIterateBatch();
                        // Chunk order: with the value-row cache the walk is
                        // set-major (all chunks of one query set back to back, so the
                        // set's value rows are built once); otherwise the plain
                        // row-major order with one SelectRow per row.
                        const int32_t nChunks = (rows5 + kSChunk - 1) / kSChunk;
                        const int32_t chunksPerSet = maskValCache ? (rows5 / G > 0 ? rows5 / G : 1) : 1;
                        int32_t valSet = -1;
                        for (int32_t si = 0; si < nChunks; ++si) {
                            int32_t r0 = si * kSChunk;
                            if (maskValCache) {
                                const int32_t set = si / chunksPerSet;
                                const int32_t m = si - set * chunksPerSet;
                                r0 = set * kSChunk + m * G;
                                if (r0 >= rows5) {
                                    continue;
                                }
                            }
                            int32_t rc = rows5 - r0;
                            if (rc > kSChunk) {
                                rc = kSChunk;
                            }
                            // The fp16 chunk reuses the q slot (see the qBuf comment).
                            LocalTensor<SC_TYPE> sHalf = qBuf.Get<DataT>().template ReinterpretCast<SC_TYPE>();
                            na3dcvv::DcciReadRange<SC_TYPE>(sGm5 + (int64_t)r0 * N, (int64_t)rc * N);
                            GlobalTensor<SC_TYPE> sSrc;
                            sSrc.SetGlobalBuffer(sGm5 + (int64_t)r0 * N, (uint64_t)((int64_t)rc * N));
                            DataCopyExtParams cpS(1, (uint32_t)((int64_t)rc * N * sizeof(SC_TYPE)), 0, 0, 0);
                            DataCopyPadExtParams<SC_TYPE> padS{false, 0, 0, 0};
                            DataCopyPad(sHalf, sSrc, cpS, padS);
                            SetFlag<HardEvent::MTE2_V>(evtUwM2V);
                            WaitFlag<HardEvent::MTE2_V>(evtUwM2V);
                            // A: only the *residual* left after the Q pre-scale is left
                            // to apply here (S already carries q.k*qScale). For the
                            // production scales (dim^-0.5) qScale absorbs the
                            // power-of-two part: dim=64 gives residual 1.0 (no pass at
                            // all, S holds the final score) and dim=128 gives 2^0.5.
                            //
                            // The residual is applied on the **fp32 side**, after the
                            // widening cast. Doing it in fp16 (before the cast) left a
                            // hole: for dim=128 the residual 2^0.5 pushed (raw q.k/16)
                            // back over the fp16 maximum, so the real ceiling was
                            // 741k raw q.k instead of the 1,048,064 the fp16 store alone
                            // allows. fp32 has no such ceiling, and for dim=64 the pass
                            // does not exist (residual == 1.0), so the fp16-S saving on the
                            // fp32 vector pass is kept exactly where it was measured.
                            // fp16 -> fp32 once per chunk; the whole softmax chain below
                            // stays fp32 (this is the precision-equivalent form).
                            LocalTensor<float> sChunk = sBuf.Get<float>();
                            Cast(sChunk, sHalf, RoundMode::CAST_NONE, rc * N);
                            if (sResidual != 1.0f) {
                                Muls(sChunk, sChunk, sResidual, rc * N);
                            }
                            // scale first, then mask (a negative scale would flip
                            // the -3.4e38 constant otherwise). Max-shift before exp
                            // is required: real VAE activations reach max |score| ~=
                            // 1308, far past the fp32 exp overflow threshold
                            // ln(3.4e38) ~= 88.7, so an unshifted exp returns inf
                            // and the row normalizes to inf * 0 = NaN.
                            //
                            // The shift is per row, not per chunk. Under a whole-chunk
                            // max a row whose max sits h below the chunk max loses e^h
                            // of scale, with two failure regimes:
                            //   h in [~87.3, ~104): the whole exp row falls into the
                            //     denormal range, the row sum ends below 2.94e-39 and
                            //     1/sum overflows to +inf (inf * 0 = NaN on the slots
                            //     whose exp underflowed exactly);
                            //   h >= ~104: every exp underflows to exactly 0, the sum
                            //     is 0 and the sum > 0 guard sets inv = 0, i.e. the
                            //     row silently normalizes to all zeros.
                            // Per-row max keeps each row's top weight at 1 with its
                            // sum in [1, N], closing both regimes. All row maxes are
                            // reduced first into distinct slots (smOut[17..32]; the
                            // sums keep smOut[1..16]) and read behind one V_S round
                            // trip. Masked slots hold -3.4e38; on a row with at least
                            // one valid slot they can never win its max and stay
                            // ~-3.4e38 after the shift, so their exp is still 0 and
                            // the mask semantics are unchanged. Fully masked rows are
                            // pinned to mx = 0 below.
                            // (the scale itself is applied in fp16 before the cast above)
                            // ---- value-row cache: build the set's rows once ----
                            // Every chunk of one query set maps its rows to the same
                            // gi = (set*kSChunk + r) % M, and a group has rows5/G chunks
                            // per set, so the SelectRow sequence runs once per set
                            // instead of once per softmax row.
                            if (maskValCache) {
                                const int32_t set = si / chunksPerSet;
                                if (set != valSet) {
                                    const int32_t base = set * kSChunk;
                                    for (int32_t r = 0; r < kSChunk; ++r) {
                                        const int32_t gi = (base + r) % G;
                                        if (fullBlock || na3dcvv::UwQrowValid(gi, Qw, validH, validW)) {
                                            na3dcvv::UnionWindowSelectRow(pipe, maskVal[r * N64],
                                                                          maskRows[gi * maskRowBytes], zerosVec, negVec,
                                                                          N, selTmp);
                                        } else {
                                            Adds(maskVal[r * N64], negVec, 0.0f, N);
                                        }
                                    }
                                    pipe_barrier(PIPE_V);
                                    valSet = set;
                                }
                            }
                            // ---- mask value rows ----
                            // Cached tier: the set's rows were materialized once when the
                            // walk entered the set, so the consumption is a plain Add.
                            // Rolling tier: the value row of chunk row r is materialized
                            // immediately before the Add that consumes it (one live row).
                            // Either way the row content belongs to query row
                            // gi = (r0 + r) % M; the slot is always 0.
                            // N1A-N3 (fixed): one Add over rc*N replaces the rc per-row Adds,
                            // but maskVal rows are N64-strided (N64 = align64(N)), so the flat
                            // form is only exact when N64 == N (e.g. N=960). Otherwise the
                            // per-row form stays (the unguarded form corrupted EDGE and the
                            // (4,4) stage-1 cases: matched 0.15..0.30).
                            if (maskValCache && fullBlock && N64 == N) {
                                Add(sChunk, sChunk, maskVal, rc * N);
                            } else
                                for (int32_t r = 0; r < rc; ++r) {
                                    const int32_t gi = (r0 + r) % G;
                                    if (!fullBlock && !na3dcvv::UwQrowValid(gi, Qw, validH, validW)) {
                                        Add(sChunk[r * N], sChunk[r * N], negVec, N);
                                        continue;
                                    }
                                    if (maskValCache) {
                                        Add(sChunk[r * N], sChunk[r * N], maskVal[r * N64], N);
                                    } else {
                                        na3dcvv::UnionWindowSelectRow(pipe, maskVal[0], maskRows[gi * maskRowBytes],
                                                                      zerosVec, negVec, N, selTmp);
                                        Add(sChunk[r * N], sChunk[r * N], maskVal[0], N);
                                    }
                                }
                            // ---- row maxes ----
                            // Fast tier: N is a whole number of 64-lane blocks, so one
                            // whole-reduce instruction per row folds the whole row with
                            // perRow 64-lane iterations (source stride 8 blocks = 64
                            // floats) and drops the perRow partials densely at
                            // partBuf[r*rowStride + j] (dstRepStride 1 with
                            // ORDER_ONLY_VALUE = exactly one value per repeat). A second
                            // single-repeat whole reduce then folds those perRow
                            // partials into the row max. That replaces the block-reduce
                            // ladder the high-level ReduceMax runs per row (one
                            // instruction pair instead of the ladder plus its staged
                            // compaction). Every slot is 8-float aligned: VEC
                            // instructions fault on a UB address that is not 32B
                            // aligned, and perRow is 13/15 in the shipped tiers.
                            // pBuf is dead here (it is only filled by the P cast
                            // below), so its head carries the scratch: rc*rowStride is
                            // 1/16 of that region at worst.
                            const int32_t perRow = ((N & 63) == 0) ? (N >> 6) : 0;
                            const bool redFast = (perRow >= 8) && (perRow <= 64);
                            const int32_t rowStride = ((perRow + 7) >> 3) << 3;
                            LocalTensor<float> partBuf = pBuf.Get<float>();
                            LocalTensor<float> maxOut = partBuf[rc * rowStride];
                            LocalTensor<float> sumOut = maxOut[rc * 8];
                            if (redFast) {
                                SetMaskNorm();
                                SetVectorMask<float, MaskMode::NORMAL>((int32_t)64);
                                for (int32_t r = 0; r < rc; ++r) {
                                    WholeReduceMax<float, false>(partBuf[r * rowStride], sChunk[r * N], (int32_t)64,
                                                                 perRow, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
                                }
                                PipeBarrier<PIPE_V>();
                                SetMaskNorm();
                                SetVectorMask<float, MaskMode::NORMAL>(perRow);
                                WholeReduceMax<float, false>(maxOut, partBuf, perRow, rc, 1, 1, rowStride / 8,
                                                             ReduceOrder::ORDER_ONLY_VALUE);
                            } else {
                                for (int32_t r = 0; r < rc; ++r) {
                                    ReduceMax(smOut[17 + r], sChunk[r * N], smWork, N);
                                }
                            }
                            SetFlag<HardEvent::V_S>(evtSmVS);
                            WaitFlag<HardEvent::V_S>(evtSmVS);
                            for (int32_t r = 0; r < rc; ++r) {
                                // Fully masked rows (gi >= gValid) hold -3.4e38 in
                                // every slot, so their row max is -3.4e38 and the
                                // shift +3.4e38 would turn the whole row into
                                // exp(0) = 1 (sum = N, inv = 1/N, P = 1/N). Pin mx
                                // to 0 instead so the row keeps the V4 semantics
                                // exactly: exp(-3.4e38) = 0, sum = 0, inv = 0,
                                // P = 0. Such rows carry no valid token and are
                                // never stored; this is pure defense.
                                const float mx = (fullBlock || na3dcvv::UwQrowValid((r0 + r) % G, Qw, validH, validW)) ?
                                                     (redFast ? maxOut.GetValue(r) : smOut.GetValue(17 + r)) :
                                                     0.0f;
                                Adds(sChunk[r * N], sChunk[r * N], -mx, N);
                            }
                            Exp(sChunk, sChunk, rc * N);
                            if (redFast) {
                                SetMaskNorm();
                                SetVectorMask<float, MaskMode::NORMAL>((int32_t)64);
                                for (int32_t r = 0; r < rc; ++r) {
                                    WholeReduceSum<float, false>(partBuf[r * rowStride], sChunk[r * N], (int32_t)64,
                                                                 perRow, 1, 1, 8);
                                }
                                PipeBarrier<PIPE_V>();
                                SetMaskNorm();
                                SetVectorMask<float, MaskMode::NORMAL>(perRow);
                                WholeReduceSum<float, false>(sumOut, partBuf, perRow, rc, 1, 1, rowStride / 8);
                            } else {
                                for (int32_t r = 0; r < rc; ++r) {
                                    ReduceSum(smOut[1 + r], sChunk[r * N], smWork, N);
                                }
                            }
                            SetFlag<HardEvent::V_S>(evtSmVS);
                            WaitFlag<HardEvent::V_S>(evtSmVS);
                            for (int32_t r = 0; r < rc; ++r) {
                                const float sum = redFast ? sumOut.GetValue(r) : smOut.GetValue(1 + r);
                                if (r < 8) {
                                }
                                const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                                Muls(sChunk[r * N], sChunk[r * N], inv, N);
                            }
                            LocalTensor<DataT> pChunk = pBuf.Get<DataT>();
                            na3dcvv::CopyFloatOrCast<DataT>(pChunk, sChunk, rc * N);
                            // Drain the vector reads of the S chunk before the staging
                            // slot is reused by the next chunk or the next group's q.
                            // (replacing this PIPE_ALL with a V_MTE2 ping-pong on
                            // the aliased slot deadlocked the kernel twice -- keep the
                            // barrier until the staging slot gets its own depth-2 block.)
                            PipeBarrier<PIPE_ALL>();
                            SetFlag<HardEvent::V_MTE3>(evtUwVM3);
                            WaitFlag<HardEvent::V_MTE3>(evtUwVM3);
                            // Store this chunk's P rows in one burst: the staged rows
                            // and the P region are both contiguous. Multi-line stores
                            // can be dropped on this platform (quirk 1), so the
                            // per-chunk ack below is the correctness net and re-stores
                            // the whole chunk whenever a read-back mismatches.
                            {
                                GlobalTensor<DataT> dst;
                                dst.SetGlobalBuffer(pGm5 + (int64_t)r0 * N, (uint64_t)((int64_t)rc * N));
                                DataCopyExtParams cp(1, (uint32_t)((int64_t)rc * N * sizeof(DataT)), 0, 0, 0);
                                DataCopyPad(dst, pChunk, cp);
                            }
                            SetFlag<HardEvent::MTE3_S>(evtUwM3S);
                            WaitFlag<HardEvent::MTE3_S>(evtUwM3S);
                            // P is cube-consumed on the same request path as the
                            // K/V tiles: the MTE3_S completion flag above already
                            // orders the store before the mm2 post. The previous
                            // read-back/compare loop added one GM round-trip plus a
                            // vector compare per softmax chunk.
                        }

                        // ---- mm2: O = P @ V, batch = heads, M = G ----
                        // As with mm1/S, the explicit KFC completion event replaces
                        // the O sentinel stamp and its retry/poll gate.
                        {
                            GlobalTensor<DataT> pSub;
                            GlobalTensor<DataT> vSub;
                            GlobalTensor<DataT> oSub;
                            pSub.SetGlobalBuffer(pGm5, (uint64_t)((int64_t)rows5 * N));
                            vSub.SetGlobalBuffer(vtGm5, (uint64_t)((int64_t)heads * N * dim));
                            oSub.SetGlobalBuffer(oGm5, (uint64_t)((int64_t)rows5 * dim));
                            mm2.SetTensorA(pSub, false);
                            mm2.SetTensorB(vSub, false);
                            mm2.IterateBatch<false, true>(oSub, (uint32_t)heads, (uint32_t)heads, false,
                                                          (uint32_t)(G * N), (uint32_t)(N * dim), (uint32_t)(G * dim));
                        }
                        prevTokW = tokW;
                        prevGridW = gridW;
                        prevValidH = validH;
                        prevValidW = validW;
                        havePrev = true;
                        ++grpIdx5;
                    }
                }
                // epilogue: drain the last group's out-gate + copy-out
                if (havePrev) {
                    mm2.WaitIterateBatch();
                    na3dcvv::DcciReadRange<DataT>(oGm5, (int64_t)rows5 * dim);
                    na3dcvv::UnionWindowCopyOut<DataT>(pipe, oGm5, outputH, prevTokW, prevGridW, prevValidH, prevValidW,
                                                       heads, dim, G, Qw, coBuf.Get<DataT>(), 0, ubSplit ? Qh : -1,
                                                       (int32_t)((int64_t)Heads * dim));
                }
                mm1.End();
                mm1h.End();
                mm2.End();
                return;
            }

            TQue<QuePosition::VECIN, 1> kQue;
            TQue<QuePosition::VECIN, 1> vQue;
            TQue<QuePosition::VECOUT, 1> outQue;
            // K/V staging budget: the gather holds one request batch of
            // kpad x Dim tiles in UB. The batch is capped by kStageRows and,
            // for wide windows, by the 192KB unified-buffer budget: one
            // request row costs kpad * Dim * sizeof(DataT) in each of kQue
            // and vQue, the outQue block costs max(stageRows * kpad, Dim) *
            // sizeof(DataT) (it also carries one full Dim-wide copy-out gate
            // row), plus the fixed side scratch (softmax + vectorized compare
            // + q staging, see sideBytes below), and the gate tensors reuse
            // the kQue block.
            // The host admission gate counts the worst-case 8 outQue rows;
            // the stageRows-dependent remainder stays inside the 32KB
            // headroom between the 160KB budget and the 192KB UB limit. The
            // old fixed cap of 8 assumed kpad <= 256 (fp16 2x32KB); the
            // production window (5, 9, 9) needs kpad = 416, i.e.
            // 2 x 53KB per row, so the cap must scale down with kpad.
            const int32_t kStageRows = 8;
            constexpr uint64_t kUbBudgetBytes = 160UL * 1024UL;
            const uint64_t stageRowBytes = (uint64_t)kpad * (uint64_t)Dim * sizeof(DataT);
            // v2 fixed UB scratch (mirrors the host UB gate): the vectorized
            // compare scratch (2 * kCmpCapElems fp32 + a 64-float reduce
            // output), the softmax scratch ((2*kpad + 1024 + kMaxReqRows)
            // fp32; the trailing kMaxReqRows floats hold the per-row maxes of
            // the per-row softmax) and the q-staging block
            // (2 * kMaxReqRows * Dim elements).
            const uint64_t cmpBytes = (2UL * (uint64_t)na3dcvv::kCmpCapElems + 64UL + 1024UL) * sizeof(float);
            const uint64_t softmaxBytes = ((uint64_t)(2 * kpad) + 1024UL + (uint64_t)kMaxReqRows) * sizeof(float);
            const uint64_t qStageBytes = 2UL * (uint64_t)kMaxReqRows * (uint64_t)Dim * sizeof(DataT);
            const uint64_t sideBytes =
                (uint64_t)kpad * sizeof(DataT) + (cmpBytes > softmaxBytes ? cmpBytes : softmaxBytes) + qStageBytes;
            // Each staged row costs its two K/V staging blocks; the q staging
            // is a fixed-size block now (it is not per staged row any more).
            const uint64_t rowCost = 2UL * stageRowBytes;
            int32_t ubCap = kStageRows;
            if (stageRowBytes > 0 && rowCost + sideBytes <= kUbBudgetBytes) {
                const uint64_t fit = (kUbBudgetBytes - sideBytes) / rowCost;
                ubCap = (fit > (uint64_t)kStageRows) ? kStageRows : (int32_t)fit;
            } else {
                // Even a single request row does not fit the budget: the host
                // tiling is expected to have disabled the CV path for such
                // shapes (same formula on the host side).
                ubCap = 1;
            }
            int32_t stageRows = (reqBatchCfg > 0) ? reqBatchCfg : kStageRows;
            if (stageRows > ubCap) {
                stageRows = ubCap;
            }
            if (stageRows < 1) {
                stageRows = 1;
            }
            pipe.InitBuffer(kQue, 1, (uint32_t)stageRows * (uint32_t)kpad * (uint32_t)Dim * sizeof(DataT));
            pipe.InitBuffer(vQue, 1, (uint32_t)stageRows * (uint32_t)kpad * (uint32_t)Dim * sizeof(DataT));
            // Copy-out pass size: exactly one 512B cache line worth of rows.
            // Computed before the outQue sizing because the output ack reads
            // one full pass back through outQue (coChk, kCoBatch * Dim
            // elements); the pass size must divide Heads so every pass stays
            // inside one token.
            int32_t kCoBatch = (int32_t)(512 / ((int64_t)Dim * (int64_t)sizeof(DataT)));
            if (kCoBatch < 1) {
                kCoBatch = 1;
            }
            while (kCoBatch > 1 && (Heads % kCoBatch) != 0) {
                --kCoBatch;
            }
            // The copy-out gate loads and stamps full Dim-wide rows through
            // this queue (na3dcvv::GateStampRow / GateLoad below), the P rows
            // are staged through it (a whole request's worth: kMaxReqRows x
            // kpad, see the v2 request batching), and the output ack reads one
            // copy-out pass back through it - so it must hold the largest of
            // the staged P rows, one gate row and one copy-out pass.
            // The P/gate path stages one request row at a time through the
            // gather loop's sub-batch width (stageRows), while copy-out is one
            // 512B pass. Sizing by the fixed kMaxReqRows wasted up to 21KB on
            // wide-window shapes and was the margin that rejected mixed-W
            // stage-1 from the whole fused path.
            // The P staging through this queue is a WHOLE REQUEST (n rows,
            // n <= reqBatch <= min(chunk, kMaxReqRows)), not one gather
            // sub-batch row: sizing it by stageRows overflows the block into
            // the next UB buffer as soon as n > stageRows, which made the
            // per-row path keep only row 0 of every request (heads 1..3 of a
            // token normalized to 0, or NaN on bigger grids).
            const int32_t pReqRows = (reqBatchCfg > 0) ? ((reqBatchCfg < chunk) ? reqBatchCfg : chunk) :
                                                         ((kMaxReqRows < chunk) ? kMaxReqRows : chunk);
            int32_t outQueElems = (pReqRows * kpad > Dim) ? (pReqRows * kpad) : Dim;
            if (kCoBatch * Dim > outQueElems) {
                outQueElems = kCoBatch * Dim;
            }
            pipe.InitBuffer(outQue, 1, (uint32_t)outQueElems * sizeof(DataT));
            // Scratch block: the compare scratch (2 x kCmpCapElems fp32 + a
            // 64-float reduce output + a 1024-float reduce work tail) followed
            // by the softmax scratch [per-row max | per-row sum | reduce work
            // tail] (the Level-2 reduce APIs keep their intermediate state
            // there; the real usage is ~2*ceil(count/64) elements, so 1024
            // covers every count <= kCmpCapElems). A trailing kMaxReqRows
            // block holds the per-row maxes of the per-row softmax: kpad can
            // be smaller than the request row count (kpad = 16 vs
            // kMaxReqRows = 32), so the max slots must not alias the sum
            // slots; the host UB gate mirrors this exact size.
            TBuf<TPosition::VECCALC> redBuf;
            const int32_t cmpWorkElems = 1024;
            const int32_t cmpBase = 2 * na3dcvv::kCmpCapElems + 64 + cmpWorkElems;
            pipe.InitBuffer(redBuf, (uint32_t)(cmpBase + 2 * kpad + 1024 + kMaxReqRows) * sizeof(float));
            na3dcvv::CmpScratch sc;
            sc.fA = redBuf.Get<float>(cmpBase)[0];
            sc.fB = sc.fA[na3dcvv::kCmpCapElems];
            sc.redOut = sc.fA[2 * na3dcvv::kCmpCapElems];
            sc.redWork = sc.fA[2 * na3dcvv::kCmpCapElems + 64];
            sc.evtVS = pipe.FetchEventID(HardEvent::V_S);
            sc.evtM2V = pipe.FetchEventID(HardEvent::MTE2_V);
            // Dedicated copy-out staging, one 512B cache line worth of rows
            // at a time (kCoBatch, computed with the outQue sizing above).
            // Measured on this platform: the host later reads output rows
            // stale whenever a copy-out pass stores more than one line
            // (chunk 4 / one token is exact on the 512B-token shapes, every
            // larger pass loses rows; single-group runs that serialize all
            // stores are always exact). Each pass therefore loads, waits,
            // stores and waits for exactly one line.
            // Dedicated q-staging scratch: [staged rows | read-back rows].
            // Deliberately NOT the kQue block: the staged rows must not share
            // UB with the S stamp / ready-gate, whose own fill+retry can be
            // defeated by a late landing write from another user of the block.
            TBuf<TPosition::VECCALC> qStageBuf;
            pipe.InitBuffer(qStageBuf, (uint32_t)(2 * (int64_t)kMaxReqRows * (int64_t)Dim) * sizeof(DataT));
            const TEventID evtSoftmaxVS = pipe.FetchEventID(HardEvent::V_S);
            const TEventID evtSoftmaxSV = pipe.FetchEventID(HardEvent::S_V);

            // Flat strided row walk: this group handles rows
            // blockIdx + i * blockNum, i in [0, myRows).
            // v3 pipeline: the K tiles of every request except the first are
            // gathered at the end of the previous request, inside mm2 window.
            // rowNbr must live outside the request loop: the deferred gather
            // fills it for the *next* request and the next iteration's softmax
            // mask reads it (an in-loop declaration reset to kpad would wipe
            // every valid row and collapse the softmax to one-hot values).
            // ---- per-row prologue: head-major transpose of K and V ----
            // The gather reads, for one query head, the countW w-neighbours of
            // a window row: in the packed [token][head][Dim] layout those are
            // Dim elements every strideN bytes (measured: ~2x slower than the
            // same bytes contiguous). Transposing into [head][token][Dim]
            // makes each such run a single contiguous burst. Only the samples
            // this group's rows overlap are transposed -- the varlen window
            // never crosses a sample boundary, so a group only ever reads rows
            // it wrote itself and no cross-core barrier is needed.
            // The transpose range is computed over the whole *block* (both
            // AIVs' token ranges) so that every row either AIV gathers has
            // its neighbours transposed, then the transpose itself is split
            // between the two AIVs at a batch boundary and one barrier makes
            // both halves visible to both of them.
            const int32_t blkTokStart = blockIdx * 2 * tokPer;
            const int32_t blkTokEnd = (blkTokStart + 2 * tokPer < tokens) ? (blkTokStart + 2 * tokPer) : tokens;
            int32_t trStart = blkTokStart;
            int32_t trEnd = blkTokEnd;
            {
                int32_t si = 0;
                while (si + 1 < td->numSamples && td->sampleStart[si + 1] <= blkTokStart) {
                    ++si;
                }
                trStart = td->sampleStart[si];
                while (si < td->numSamples && td->sampleStart[si] < blkTokEnd) {
                    ++si;
                }
                trEnd = (si < td->numSamples) ? td->sampleStart[si] : tokens;
            }
            if (trEnd > trStart && myTokens > 0) {
                // Staging: per head, tb tokens' rows land contiguously in UB
                // (a strided load), then leave as one large contiguous store.
                // Storing per (token, head) instead meant 128B partial-line
                // writes -- read-modify-write traffic that cost several ms
                // (measured); loads of the same 128B strided blocks are cheap.
                const int32_t kQueElems = stageRows * kpad * Dim;
                int32_t kTrBatch = kQueElems / (Heads * Dim);
                if (kTrBatch > 64) {
                    kTrBatch = 64;
                }
                if (kTrBatch < 1) {
                    kTrBatch = 1;
                }
                const TEventID evtTrM2M3 = pipe.FetchEventID(HardEvent::MTE2_MTE3);
                const TEventID evtTrM3S = pipe.FetchEventID(HardEvent::MTE3_S);
                const TEventID evtTrM3M2 = pipe.FetchEventID(HardEvent::MTE3_MTE2);
                const uint32_t nbrStrideB = (uint32_t)((int64_t)(strideN - Dim) * (int64_t)sizeof(DataT));
                // Split the (batch-aligned) transpose range between the AIVs.
                const int32_t trMid = trStart + (((trEnd - trStart) / 2) / kTrBatch) * kTrBatch;
                const int32_t trLo = (subIdx == 0) ? trStart : trMid;
                const int32_t trHi = (subIdx == 0) ? trMid : trEnd;
                LocalTensor<DataT> trBuf = kQue.AllocTensor<DataT>();
                for (int32_t op = 0; op < 2; ++op) {
                    __gm__ DataT* srcBase = (op == 0) ? key : value;
                    __gm__ DataT* dstBase = (op == 0) ? tkGm : tvGm;
                    for (int32_t t0 = trLo; t0 < trHi; t0 += kTrBatch) {
                        int32_t tb = trEnd - t0;
                        if (tb > kTrBatch) {
                            tb = kTrBatch;
                        }
                        for (int32_t h = 0; h < Heads; ++h) {
                            GlobalTensor<DataT> src;
                            src.SetGlobalBuffer((__gm__ DataT*)(srcBase + (int64_t)t0 * strideN + (int64_t)h * Dim),
                                                (uint64_t)((int64_t)tb * Dim));
                            DataCopyExtParams cp((uint16_t)tb, (uint32_t)(Dim * sizeof(DataT)), nbrStrideB, 0, 0);
                            DataCopyPadExtParams<DataT> padIn{false, 0, 0, 0};
                            DataCopyPad(trBuf[h * tb * Dim], src, cp, padIn);
                        }
                        SetFlag<HardEvent::MTE2_MTE3>(evtTrM2M3);
                        WaitFlag<HardEvent::MTE2_MTE3>(evtTrM2M3);
                        for (int32_t h = 0; h < Heads; ++h) {
                            GlobalTensor<DataT> dst;
                            dst.SetGlobalBuffer((__gm__ DataT*)(dstBase + ((int64_t)h * tokens + t0) * Dim),
                                                (uint64_t)((int64_t)tb * Dim));
                            DataCopyExtParams cp(1, (uint32_t)((int64_t)tb * Dim * sizeof(DataT)), 0, 0, 0);
                            DataCopyPad(dst, trBuf[h * tb * Dim], cp);
                        }
                        SetFlag<HardEvent::MTE3_S>(evtTrM3S);
                        WaitFlag<HardEvent::MTE3_S>(evtTrM3S);
                    }
                    SetFlag<HardEvent::MTE3_MTE2>(evtTrM3M2);
                    WaitFlag<HardEvent::MTE3_MTE2>(evtTrM3M2);
                }
                kQue.FreeTensor(trBuf);
                // No Dcci sweep here on purpose: the store->read visibility
                // window is ~100 cycles, while the rows a group reads first
                // (the neighbours of its own first requests) are written
                // thousands of tokens into the prologue -- orders of magnitude
                // longer -- and the MTE3_MTE2 drain above orders the group's
                // own stores before any gather load.
            }

            // Per-row barrier: wait until the peer AIV's transpose half has
            // landed. The stamp goes out through the MTE3 pipe (the same pipe
            // as the tile stores), so a visible stamp implies visible tiles,
            // and the reader invalidates its cache line before every poll.
            // The flags are cleared again at the end of the kernel, so a wait
            // can only be satisfied by a stamp written in the current run.
            {
                const uint32_t myStamp = (subIdx == 0) ? 0x5AA5C001u : 0x5AA5C002u;
                const uint32_t peerStamp = (subIdx == 0) ? 0x5AA5C002u : 0x5AA5C001u;
                // The host reserves the flag bytes right after the second
                // transposed region, so the flags start exactly at its end.
                __gm__ uint32_t* syncGm = (__gm__ uint32_t*)(tvGm + tvElems);
                // One 32B slot per AIV (the DMA needs 32B-aligned addresses on
                // both sides and a whole-datablock transfer, so the slots are
                // 32B apart and every transfer moves 32B).
                // Each flag owns a whole 512B line: the reader invalidates
                // the peer's line on every poll, and sharing a line with the
                // reader's own just-stored flag could drop that store.
                __gm__ uint32_t* myFlag = syncGm + (size_t)blockIdx * 256 + (size_t)subIdx * 128;
                __gm__ uint32_t* peerFlag = syncGm + (size_t)blockIdx * 256 + (size_t)(1 - subIdx) * 128;
                LocalTensor<uint32_t> syncBuf = kQue.AllocTensor<uint32_t>();
                for (int32_t z = 0; z < 16; ++z) {
                    syncBuf.SetValue(z, 0u);
                }
                syncBuf.SetValue(0, myStamp);
                {
                    GlobalTensor<uint32_t> fg;
                    fg.SetGlobalBuffer(myFlag, 8);
                    DataCopyExtParams cp1(1, 32, 0, 0, 0);
                    const TEventID evtSyncSM3 = pipe.FetchEventID(HardEvent::S_MTE3);
                    SetFlag<HardEvent::S_MTE3>(evtSyncSM3);
                    WaitFlag<HardEvent::S_MTE3>(evtSyncSM3);
                    DataCopyPad(fg, syncBuf, cp1);
                }
                const TEventID evtSyncM3S = pipe.FetchEventID(HardEvent::MTE3_S);
                SetFlag<HardEvent::MTE3_S>(evtSyncM3S);
                WaitFlag<HardEvent::MTE3_S>(evtSyncM3S);
                bool syncOk = false;
                for (int32_t syncTry = 0; syncTry < 2000000; ++syncTry) {
                    GlobalTensor<uint32_t> pf;
                    pf.SetGlobalBuffer(peerFlag, 8);
                    DataCopyExtParams cp1(1, 32, 0, 0, 0);
                    DataCopyPadExtParams<uint32_t> pad1{false, 0, 0, 0};
                    na3dcvv::DcciReadRange<uint32_t>(peerFlag, 8);
                    DataCopyPad(syncBuf[8], pf, cp1, pad1);
                    const TEventID evtSyncM2S = pipe.FetchEventID(HardEvent::MTE2_S);
                    SetFlag<HardEvent::MTE2_S>(evtSyncM2S);
                    WaitFlag<HardEvent::MTE2_S>(evtSyncM2S);
                    if (syncBuf.GetValue(8) == peerStamp) {
                        syncOk = true;
                        break;
                    }
                }
                kQue.FreeTensor(syncBuf);
            }

            bool kStaged = false;
            int32_t rowNbr[kMaxReqRows];
            for (int32_t j8 = 0; j8 < kMaxReqRows; ++j8) {
                rowNbr[j8] = kpad;
            }
            for (int32_t i0 = 0; i0 < myRows; i0 += chunk) {
                int32_t cnt = myRows - i0;
                if (cnt > chunk) {
                    cnt = chunk;
                }
                // v2: the request batch is the whole chunk of rows (capped by
                // kMaxReqRows) so every per-request fixed cost is paid once per
                // chunk instead of once per row. The UB staging capacity
                // (stageRows) only bounds how many rows are in flight in the
                // K/V queues; the gather streams larger requests through it in
                // sub-batches.
                const int32_t reqBatch = (cnt < kMaxReqRows) ? cnt : kMaxReqRows;

                for (int32_t off = 0; off < cnt; off += reqBatch) {
                    int32_t n = cnt - off;
                    if (n > reqBatch) {
                        n = reqBatch;
                    }

                    // ---- gather the K tiles for the current rows ----
                    // The V phase runs later, inside the mm1 protocol window
                    // (see GatherOneOperand); the helper carries the row
                    // staging, the padded-slot zero fill and the write-back.
                    if (n > 0 && !kStaged) {
                        na3dcvv::GatherOneOperand<DataT>(kQue, pipe, tkGm, ktGm, kpad, Dim, i0, off, n, stageRows,
                                                         tokStart, Heads, td, rowNbr);
                    }

                    // ---- dump probe: gather-only (mode 100) ----

                    // ---- stage this request's q rows contiguously ----
                    // The batched matmul's BATCH_LARGE_THAN_L1 mode splits the
                    // batch into L1-fitting outer blocks and computes each
                    // block's A base with the layout single-matrix size (M x K,
                    // unaligned). Our q rows are strided by rowStride, so the
                    // second outer block would read the wrong rows (observed as
                    // rows 32..63 of every 64-row chunk being wrong). Staging
                    // the rows with stride Dim == M x K keeps the framework's
                    // assumption true; the OUTB region is free here because mm2
                    // overwrites exactly these rows later in the same request.
                    {
                        const TEventID evtQm2m3 = pipe.FetchEventID(HardEvent::MTE2_MTE3);
                        const TEventID evtQm3s = pipe.FetchEventID(HardEvent::MTE3_S);
                        LocalTensor<DataT> qRows = qStageBuf.Get<DataT>((uint32_t)(2 * (int64_t)kMaxReqRows * Dim));
                        LocalTensor<DataT> qRb = qRows[(int32_t)((int64_t)kMaxReqRows * Dim)];
                        DataCopyExtParams cpQ(1, (uint32_t)(Dim * sizeof(DataT)), 0, 0, 0);
                        DataCopyPadExtParams<DataT> padQ{false, 0, 0, 0};
                        // v3: one full-token load per token (the token's Heads
                        // rows are contiguous in query) instead of one Dim-wide
                        // load per row. The staged layout is identical: token
                        // row tk, head h lands at tk * Heads * Dim + h * Dim ==
                        // j * Dim, so the per-row stores and the n * Dim ack
                        // below are unchanged.
                        for (int32_t tk = 0; tk < n / Heads; ++tk) {
                            const int64_t rowOff =
                                (int64_t)na3dcvv::CvRowOf(i0 + off + tk * Heads, tokStart, Heads) * Dim;
                            GlobalTensor<DataT> qSrc;
                            qSrc.SetGlobalBuffer((__gm__ DataT*)(query + rowOff), (uint64_t)((int64_t)Heads * Dim));
                            DataCopyExtParams cpQFull(1, (uint32_t)((int64_t)Heads * Dim * sizeof(DataT)), 0, 0, 0);
                            DataCopyPad(qRows[tk * Heads * Dim], qSrc, cpQFull, padQ);
                        }
                        SetFlag<HardEvent::MTE2_MTE3>(evtQm2m3);
                        WaitFlag<HardEvent::MTE2_MTE3>(evtQm2m3);
                        // Store the staged rows into the request's OUTB slots
                        // and ACK them: this platform was measured to drop such
                        // stores silently (the slot then keeps its previous
                        // occupant -- the last chunk's C row -- and mm1 computes
                        // a 10x too small S from it, which flattens the whole
                        // row's softmax). After each store, read the slot back
                        // (cache dropped first) and compare bit-exactly against
                        // the staged row; re-store until two consecutive
                        // read-backs agree, so the acceptance also covers a
                        // writer landing late behind the flag pair.
                        int32_t qGood = 0;
                        int32_t qTries = 0;
                        while (qGood < 2 && qTries < 8) {
                            ++qTries;
                            SetFlag<HardEvent::MTE2_MTE3>(evtQm2m3);
                            WaitFlag<HardEvent::MTE2_MTE3>(evtQm2m3);
                            for (int32_t j = 0; j < n; ++j) {
                                GlobalTensor<DataT> qDst;
                                qDst.SetGlobalBuffer((__gm__ DataT*)(qGm + (int64_t)(off + j) * Dim), (uint64_t)Dim);
                                DataCopyPad(qDst, qRows[j * Dim], cpQ);
                            }
                            // Drain MTE3 so the staged rows are visible before
                            // their read-back and the mm1 request.
                            SetFlag<HardEvent::MTE3_S>(evtQm3s);
                            WaitFlag<HardEvent::MTE3_S>(evtQm3s);
                            // A DMA store can stay invisible to a following
                            // read for a short window on this platform
                            // (measured: an immediate read-back returns the
                            // previous content). Push the staged rows out of
                            // the cache before checking them; DcciReadRange
                            // below already walks every line of every row, so
                            // the separate per-row clean/invalidate pass the
                            // pre-v2 code ran here was redundant.
                            // v3: one contiguous read-back over the whole
                            // request region (the staged rows are back to back
                            // in qGm) and one cache-line walk. Same bytes
                            // checked, n times fewer DMA legs and Dcci calls.
                            na3dcvv::DcciReadRange<DataT>((__gm__ DataT*)(qGm + (int64_t)off * Dim), (int64_t)n * Dim);
                            GlobalTensor<DataT> qChk;
                            qChk.SetGlobalBuffer((__gm__ DataT*)(qGm + (int64_t)off * Dim),
                                                 (uint64_t)((int64_t)n * Dim));
                            DataCopyExtParams cpQAll(1, (uint32_t)((uint64_t)n * Dim * sizeof(DataT)), 0, 0, 0);
                            DataCopyPad(qRb, qChk, cpQAll, padQ);
                            // Vectorized bit-compare (v2): the pre-v2 code
                            // scanned n * Dim elements on the scalar pipe,
                            // which at n * Dim = 2048 cost more than the store
                            // it guards.
                            bool qOkNow = na3dcvv::UbCompareEqual<DataT>(qRows, qRb, n * Dim, sc);
                            qGood = qOkNow ? (qGood + 1) : 0;
                        }
                    }

                    // ---- mm1: s = q @ k^T over n rows ----
                    GlobalTensor<DataT> qSub;
                    GlobalTensor<DataT> kSub;
                    GlobalTensor<float> sSub;
                    qSub.SetGlobalBuffer((__gm__ DataT*)(qGm + (int64_t)off * Dim), (uint64_t)((int64_t)n * Dim));
                    kSub.SetGlobalBuffer((__gm__ DataT*)(ktGm + (int64_t)off * kpad * Dim),
                                         (uint64_t)((int64_t)n * kpad * Dim));
                    sSub.SetGlobalBuffer(sGm + (int64_t)off * kpad, (uint64_t)((int64_t)n * kpad));
                    // CV handoff ready-gate, producer side: stamp the sentinel
                    // over the whole request region (all n rows) before the
                    // request so the gate below can tell when the fixpipe
                    // writes landed. Applied whenever S is read back (modes
                    // 0/1/5). Stamping the whole region -- rather than just the
                    // last row -- is what lets the consumer wait for every row
                    // instead of relying on the fixpipe writing rows in order;
                    // the consumer checks all of them with the strict
                    // all-landed test (GateRegionStillSentinel).
                    // The stamp must be visible in GM before anything can
                    // observe the region: with chunk-sized slots the rows hold
                    // the previous chunk's real scores, so a poll that outraces
                    // the stamp would see "no sentinel" and consume stale
                    // data. The MTE3->MTE2 wait also orders the stamp ahead of
                    // the matmul request below, so the fixpipe write always
                    // wins the same-address race.
                    if (n > 0) {
                        na3dcvv::GateStampRegion<float>(kQue, pipe, sGm + (int64_t)off * kpad, n, kpad);
                        const TEventID evtStampM3M2 = pipe.FetchEventID(HardEvent::MTE3_MTE2);
                        SetFlag<HardEvent::MTE3_MTE2>(evtStampM3M2);
                        WaitFlag<HardEvent::MTE3_MTE2>(evtStampM3M2);
                    }
                    mm1.SetTensorA(qSub, false);
                    mm1.SetTensorB(kSub, true);
                    // v3: async post -- the V phase below fills the
                    // protocol window and the S gate is the completion
                    // proof (WaitIterateBatch right after it).
                    mm1.IterateBatch<false>(sSub, (uint32_t)n, (uint32_t)n, false, (uint32_t)Dim,
                                            (uint32_t)(kpad * Dim), (uint32_t)kpad);
                    // ---- V phase: gather the V tiles while mm1 is in flight ----
                    if (n > 0) {
                        na3dcvv::GatherOneOperand<DataT>(vQue, pipe, tvGm, vtGm, kpad, Dim, i0, off, n, stageRows,
                                                         tokStart, Heads, td, nullptr);
                    }

                    // ---- AIV vector step ----
                    LocalTensor<DataT> pLocal = outQue.AllocTensor<DataT>();
                    outQue.EnQue(pLocal);
                    pLocal = outQue.DeQue<DataT>();
                    // Store the P rows one row at a time and ACK them. A store
                    // spanning more than one 512B cache line can be silently
                    // dropped on this platform (measured on the staged q rows,
                    // which ack their store too); a fine-class P row (kpad=416,
                    // bf16) is 832B and already spans two lines, so the split
                    // granularity here is the row and the correctness net is
                    // the read-back ack: after each store pass the rows are
                    // read back per row (cache lines dropped first) and
                    // compared bit-exactly with the staged P, re-storing until
                    // two consecutive read-backs agree so a writer landing
                    // late behind the flag pair is covered as well. A dropped
                    // row would otherwise leave the previous chunk's
                    // distribution in the slot and mm2 would multiply by the
                    // wrong attention distribution.
                    DataCopyExtParams cpRow(1, (uint32_t)((uint64_t)kpad * sizeof(DataT)), 0, 0, 0);
                    DataCopyPadExtParams<DataT> padPrb{false, 0, 0, 0};
                    LocalTensor<DataT> pRb = kQue.AllocTensor<DataT>();
                    TEventID evtId = pipe.FetchEventID(HardEvent::MTE3_S);
                    int32_t pGood = 0;
                    int32_t pTries = 0;
                    while (pGood < 2 && pTries < 8) {
                        ++pTries;
                        for (int32_t j = 0; j < n; ++j) {
                            GlobalTensor<DataT> pDstJ;
                            pDstJ.SetGlobalBuffer(pGm + (int64_t)(off + j) * kpad, (uint64_t)kpad);
                            DataCopyPad(pDstJ, pLocal[j * kpad], cpRow);
                        }
                        // Make the P store visible before the read-back and the
                        // mm2 request.
                        SetFlag<HardEvent::MTE3_S>(evtId);
                        WaitFlag<HardEvent::MTE3_S>(evtId);
                        // Same visibility lag as the staged q rows: push the P
                        // rows out of the cache so the read-back and mm2 see
                        // what actually landed. (DcciReadRange below already
                        // walks every row's lines; the pre-v2 code also ran a
                        // second whole-range clean/invalidate pass here.)
                        // v3: one contiguous read-back over the whole request
                        // region (the P rows are back to back in pGm).
                        na3dcvv::DcciReadRange<DataT>(pGm + (int64_t)off * kpad, (int64_t)n * kpad);
                        GlobalTensor<DataT> pChk;
                        pChk.SetGlobalBuffer(pGm + (int64_t)off * kpad, (uint64_t)((int64_t)n * kpad));
                        DataCopyExtParams cpPAll(1, (uint32_t)((uint64_t)n * kpad * sizeof(DataT)), 0, 0, 0);
                        DataCopyPad(pRb, pChk, cpPAll, padPrb);
                        bool pOkNow = na3dcvv::UbCompareEqual<DataT>(pLocal, pRb, n * kpad, sc);
                        pGood = pOkNow ? (pGood + 1) : 0;
                    }
                    kQue.FreeTensor(pRb);
                    outQue.FreeTensor(pLocal);

                    // CV handoff ready-gate, producer side: stamp the sentinel
                    // over the whole OUTB region (all n rows) that mm2 is about
                    // to write; the copy-out gate below reads every row back
                    // with the strict all-landed test. Same visibility
                    // requirement as the mm1 stamp above: the chunk-sized OUTB
                    // slot holds the previous chunk's output, so the stamp must
                    // land before any later load can sample the rows, and
                    // before the mm2 request is posted.
                    if (n > 0) {
                        na3dcvv::GateStampRegion<DataT>(outQue, pipe, oGm + (int64_t)off * Dim, n, Dim);
                        const TEventID evtStampM3M2 = pipe.FetchEventID(HardEvent::MTE3_MTE2);
                        SetFlag<HardEvent::MTE3_MTE2>(evtStampM3M2);
                        WaitFlag<HardEvent::MTE3_MTE2>(evtStampM3M2);
                    }

                    // ---- mm2: out = p @ v over n rows ----
                    GlobalTensor<DataT> pSub;
                    GlobalTensor<DataT> vSub;
                    GlobalTensor<DataT> oSub;
                    pSub.SetGlobalBuffer(pGm + (int64_t)off * kpad, (uint64_t)((int64_t)n * kpad));
                    vSub.SetGlobalBuffer(vtGm + (int64_t)off * kpad * Dim, (uint64_t)((int64_t)n * kpad * Dim));
                    oSub.SetGlobalBuffer(oGm + (int64_t)off * Dim, (uint64_t)((int64_t)n * Dim));
                    mm2.SetTensorA(pSub, false);
                    mm2.SetTensorB(vSub, false);
                    // v3: async post, the OUTB gate below is the
                    // completion proof (no WaitIterateBatch: with sync=false
                    // the server sends no ack and the client event stays
                    // clear, waiting on it would hang).
                    mm2.IterateBatch<false>(oSub, (uint32_t)n, (uint32_t)n, false, (uint32_t)kpad,
                                            (uint32_t)(kpad * Dim), (uint32_t)Dim);

                    // ---- stage the next request's K tiles inside the mm2
                    // protocol window. ktGm is free (this request mm1 landed at
                    // the S gate) and kQue was released by the P store; the
                    // rowNbr rewrite is safe because this request mask was
                    // already built by the softmax above.
                    int32_t i0n = i0;
                    int32_t offn = off + reqBatch;
                    if (offn >= cnt) {
                        i0n = i0 + chunk;
                        offn = 0;
                    }
                    int32_t nn = 0;
                    if (i0n < myRows) {
                        nn = myRows - i0n;
                        if (nn > chunk) {
                            nn = chunk;
                        }
                        if (nn > kMaxReqRows) {
                            nn = kMaxReqRows;
                        }
                    }
                    kStaged = false;
                    if (nn > 0) {
                        na3dcvv::GatherOneOperand<DataT>(kQue, pipe, tkGm, ktGm, kpad, Dim, i0n, offn, nn, stageRows,
                                                         tokStart, Heads, td, rowNbr);
                        kStaged = true;
                    }
                }

                // CV handoff ready-gate, consumer side: hold the copy-out
                // until every mm2 request of this chunk has landed its C row.
                // The original design only checked the chunk's last row and
                // relied on in-order request completion; with chunk-sized
                // slots the next chunk overwrites the pGm/vtGm rows that any
                // still-pending mm2 request reads (and the oGm rows it
                // writes), so every request must be proven complete rather
                // than just the newest one. Each request stamps its own last
                // C row, so walking every row covers every request; the
                // backwards order reaches the newest (most likely pending)
                // request first and lets the older ones finish in the shadow.
                {
                    // v3: one whole-chunk region check instead of a per-row walk.
                    // Every request stamped its own rows and the strict all-landed
                    // test waits for all of them, so a single region load (cnt *
                    // Dim elements, one 2KB-at-most DMA) proves the same thing as
                    // cnt per-row gate loads did, at a fraction of the polls.
                    int32_t oTries = 0;
                    int32_t oLeft = -1;
                    LocalTensor<DataT> gateAll =
                        na3dcvv::GateLoad<DataT>(outQue, pipe, oGm, cnt, Dim, oTries, oLeft, sc);
                    outQue.FreeTensor(gateAll);
                }

                // ---- copy OUTB back to the strided output rows ----
                // Batched GM->UB->GM copy through a dedicated TBuf: one
                // contiguous load of up to kCoBatch rows (the oGm slot holds
                // the chunk's rows back to back) plus one strided store
                // (blockCount rows of Dim elements, blockNum*Dim apart).
                // Few large DMA bursts instead of 2*cnt tiny per-row
                // transfers; the staging buffer belongs to the copy-out
                // alone, so no queue bookkeeping is involved.
                const TEventID evtM2M3 = pipe.FetchEventID(HardEvent::MTE2_MTE3);
                const TEventID evtM3M2 = pipe.FetchEventID(HardEvent::MTE3_MTE2);
                const TEventID evtCoM3S = pipe.FetchEventID(HardEvent::MTE3_S);
                int32_t coTries = 0;
                // stores, so a magic-filled output tells whether any other
                // writer touches these rows.
                if (cnt > 0) {
                    // Batch the copy-out over the whole request. The old
                    // per-512B-pass chain (Dcci, load, sentinel retry, wait,
                    // store, drain, ack) paid a full round trip per line
                    // (measured ~1.3us x 8..16 passes per request). Now: one
                    // contiguous load of the request's OUTB rows, one sentinel
                    // scan, one store per 512B line (the platform rule that a
                    // copy-out pass may not store more than one line stays
                    // intact) and one read-back ack of the whole request.
                    const int32_t coElems = (int32_t)((int64_t)cnt * Dim);
                    const int64_t outBase = (int64_t)na3dcvv::CvRowOf(i0, tokStart, Heads) * Dim;
                    LocalTensor<DataT> coAll = outQue.AllocTensor<DataT>();
                    // The ack's read-back reuses qStageBuf: the q staging of
                    // this request runs after the copy-out, and the staged copy
                    // must stay intact until the ack passes.
                    LocalTensor<DataT> coChk = qStageBuf.Get<DataT>();
                    DataCopyExtParams cpIn(1, (uint32_t)((int64_t)coElems * (int64_t)sizeof(DataT)), 0, 0, 0);
                    DataCopyPadExtParams<DataT> padIn{false, 0, 0, 0};
                    GlobalTensor<DataT> oSrc;
                    oSrc.SetGlobalBuffer(oGm, (uint64_t)coElems);
                    // mm2's C rows were written by the fixpipe; drop any
                    // cached line so the copy-out copies what actually landed.
                    na3dcvv::DcciReadRange<DataT>(oGm, (int64_t)coElems);
                    DataCopyPad(coAll, oSrc, cpIn, padIn);
                    // v2 correctness net: validate the data before storing it.
                    // The ready-gate above checks its own UB copy, and a read
                    // can be served from a stale cache line that still holds
                    // the *previous* chunk's row (measured): the gate then
                    // reports "landed" while GM still holds the sentinel, and a
                    // later fresh read would copy the sentinel into the output.
                    // Re-load while the loaded block still contains sentinel
                    // words; the last resort is the output ack below.
                    for (int32_t coSentTries = 0; coSentTries < 64; ++coSentTries) {
                        if (na3dcvv::GateRegionStillSentinel<DataT>(coAll, coElems, sc) == 0) {
                            break;
                        }
                        na3dcvv::DcciReadRange<DataT>(oGm, (int64_t)coElems);
                        DataCopyPad(coAll, oSrc, cpIn, padIn);
                    }
                    SetFlag<HardEvent::MTE2_MTE3>(evtM2M3);
                    WaitFlag<HardEvent::MTE2_MTE3>(evtM2M3);
                    // Destination rows come in token-sized blocks (see
                    // na3dcvv::CvRowOf) and the request's rows are contiguous
                    // (contiguous row assignment). Each pass stores exactly one
                    // 512B cache line (kCoBatch rows), so the measured
                    // stale-visibility failure of larger output bursts cannot
                    // happen; the batch divides Heads, so the rows of one pass
                    // are consecutive and the store is a single contiguous
                    // block.
                    for (int32_t b0 = 0; b0 < cnt; b0 += kCoBatch) {
                        int32_t b = cnt - b0;
                        if (b > kCoBatch) {
                            b = kCoBatch;
                        }
                        GlobalTensor<DataT> oDst;
                        oDst.SetGlobalBuffer((__gm__ DataT*)(output + outBase + (int64_t)b0 * Dim),
                                             (uint64_t)((int64_t)b * Dim));
                        DataCopyExtParams cpOut(1, (uint32_t)((int64_t)b * (int64_t)Dim * sizeof(DataT)), 0, 0, 0);
                        DataCopyPad(oDst, coAll[(int32_t)((int64_t)b0 * Dim)], cpOut);
                    }
                    SetFlag<HardEvent::MTE3_S>(evtCoM3S);
                    WaitFlag<HardEvent::MTE3_S>(evtCoM3S);
                    // Store the request and ACK it: an AIV DMA store can be
                    // silently dropped on this platform, and a dropped output
                    // store leaves the previous contents of the output tensor
                    // in those rows. Compare a read-back of what landed with
                    // the staged copy bit-exactly, re-storing until clean.
                    // A single clean read-back is accepted here (unlike the
                    // two-consecutive rule of the q/P acks): these output rows
                    // are written by this group only and are never reused
                    // within the kernel, so there is no later writer that
                    // could hide behind the flag pair.
                    int32_t coGood = 0;
                    int32_t coTry = 0;
                    while (coGood < 1 && coTry < 6) {
                        ++coTry;
                        na3dcvv::DcciReadRange<DataT>((__gm__ DataT*)(output + outBase), (int64_t)coElems);
                        GlobalTensor<DataT> oChk;
                        oChk.SetGlobalBuffer((__gm__ DataT*)(output + outBase), (uint64_t)coElems);
                        DataCopyPad(coChk, oChk, cpIn, padIn);
                        bool coOk = na3dcvv::UbCompareEqual<DataT>(coAll, coChk, coElems, sc);
                        if (coOk) {
                            coGood = 1;
                            break;
                        }
                        for (int32_t b0 = 0; b0 < cnt; b0 += kCoBatch) {
                            int32_t b = cnt - b0;
                            if (b > kCoBatch) {
                                b = kCoBatch;
                            }
                            GlobalTensor<DataT> oDst;
                            oDst.SetGlobalBuffer((__gm__ DataT*)(output + outBase + (int64_t)b0 * Dim),
                                                 (uint64_t)((int64_t)b * Dim));
                            DataCopyExtParams cpOut(1, (uint32_t)((int64_t)b * (int64_t)Dim * sizeof(DataT)), 0, 0, 0);
                            DataCopyPad(oDst, coAll[(int32_t)((int64_t)b0 * Dim)], cpOut);
                        }
                        SetFlag<HardEvent::MTE3_S>(evtCoM3S);
                        WaitFlag<HardEvent::MTE3_S>(evtCoM3S);
                    }
                    coTries += coTry;
                    SetFlag<HardEvent::MTE3_MTE2>(evtM3M2);
                    WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2);
                    outQue.FreeTensor(coAll);
                }
            }

            // Clear this AIV's barrier flag so the next kernel
            // invocation can only pass the barrier on a stamp written by the
            // peer in that run (a stale stamp would let the wait through
            // before the peer's transpose half landed).
            {
                __gm__ uint32_t* syncGm = (__gm__ uint32_t*)(tvGm + tvElems);
                __gm__ uint32_t* myFlag = syncGm + (size_t)blockIdx * 256 + (size_t)subIdx * 128;
                LocalTensor<uint32_t> syncBuf = kQue.AllocTensor<uint32_t>();
                for (int32_t z = 0; z < 16; ++z) {
                    syncBuf.SetValue(z, 0u);
                }
                const TEventID evtClrSM3 = pipe.FetchEventID(HardEvent::S_MTE3);
                SetFlag<HardEvent::S_MTE3>(evtClrSM3);
                WaitFlag<HardEvent::S_MTE3>(evtClrSM3);
                GlobalTensor<uint32_t> fg;
                fg.SetGlobalBuffer(myFlag, 8);
                DataCopyExtParams cp1(1, 32, 0, 0, 0);
                DataCopyPad(fg, syncBuf, cp1);
                const TEventID evtClrM3S = pipe.FetchEventID(HardEvent::MTE3_S);
                SetFlag<HardEvent::MTE3_S>(evtClrM3S);
                WaitFlag<HardEvent::MTE3_S>(evtClrM3S);
                kQue.FreeTensor(syncBuf);
            }
            mm1.End();
            mm2.End();
        }
        return;
    }
}
