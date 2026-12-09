/**
 * DSV4 MLAPrologue, MXFP8 path — single fused kernel, v1.
 *
 * The B0 baseline dispatches 12 library kernels across two streams.  This
 * kernel does the whole prologue in one __mix__(1,2) launch:
 *
 *   S1  AIV   MX-quantize x                            -> xq, xScale   (ws)
 *   S2  AIC   WqA on cores 0..3, Wkv on cores 4..5      -> qa, kv       (ws)
 *   S3  AIV   qr  = quant(RmsNorm(qa))                  -> qr, qrScale  (out)
 *             kv' = RoPE(RmsNorm(kv)) -> 608B pack      -> kv_cache     (out)
 *   S4  AIC   WqB, 32 stripes over 28 cores             -> qb           (ws)
 *   S5  AIV   q   = RoPE(RmsNorm(qb)) per (token,head)  -> q            (out)
 *
 * v1 deliberately stages every intermediate through GM, exactly like the
 * baseline does, so the only variable against the 12-kernel graph is dispatch
 * and scheduling.  Keeping the data in L1/UB is a later step and needs the
 * L0C->UB path (task #6) to be settled first.
 *
 * Two hard rules this file follows, both learned the expensive way:
 *
 *   1. Every core reaches every SyncAll.  Stage helpers guard with `if`, never
 *      with an early `return`; a core that skips a barrier deadlocks the
 *      launch.
 *   2. At most one BlockMmad object is alive at a time.  Its constructor and
 *      destructor Set/Wait a fixed set of MTE1_MTE2 and M_MTE1 event IDs, so
 *      two overlapping instances would double-set the same flags.  Each matmul
 *      stage scopes its instance in a block and is separated from the next by
 *      a SyncAll.
 *
 * The E8M0 rounding rules differ between the two quantizers used here and are
 * NOT interchangeable:
 *   activation (MxDynamicQuantVf) floor:    u8 = exp_field(amax) - 8
 *   cache pack (PackMxFp8CacheVf)  round-up: u8 = exp_field(amax/448) + (mantissa != 0)
 */

#pragma once

#include "mx_dynamic_quant_kernel.h"
#include "mx_matmul_identity_kernel.h"
#include "mla_prologue_mxfp8_tp4_contract.h"

// Build-time A/B selection; no Python ABI, tiling ABI or runtime env lookup.
// 0: existing M8 GM path; 1: direct UB + per-head Q post; 2: also prefetch.
#ifndef DSV4_MLA_M8TP4_MODE
#define DSV4_MLA_M8TP4_MODE 1
#endif
static_assert(DSV4_MLA_M8TP4_MODE >= 0 && DSV4_MLA_M8TP4_MODE <= 2, "DSV4_MLA_M8TP4_MODE must be 0, 1 or 2");

namespace Dsv4Mla950::MxV1 {

// ---------------------------------------------------------------------------
// Problem shape (M=4 decode, TP=4)
// ---------------------------------------------------------------------------
constexpr uint32_t kTokens = 4;
constexpr uint32_t kHidden = 4096;
constexpr uint32_t kQLora = 1024;
constexpr uint32_t kHeadDim = 512;
constexpr uint32_t kNopeDim = 448;
constexpr uint32_t kRopeDim = 64;
constexpr uint32_t kLocalHeads = 16;                 // 64 heads / TP4
constexpr uint32_t kQWidth = kLocalHeads * kHeadDim; // 8192
// 717-compatible KV-cache row: 128B RoPE + 448B no-RoPE + 14B BF16 scales
// and 18B zero padding.  The complete row remains 608B.
constexpr uint32_t kCacheRowBytes = 608;
constexpr uint32_t kCacheRopeBytes = 128;
constexpr uint32_t kCacheScaleOffset = 576;
constexpr uint32_t kCacheScaleGroups = 7;
constexpr uint32_t kCacheScaleBytes = kCacheScaleGroups * sizeof(bfloat16_t);
constexpr uint32_t kCacheScaleTailBytes = 32;
constexpr uint32_t kCachePaddingBytes = kCacheScaleTailBytes - kCacheScaleBytes;

constexpr uint32_t kMxGroup = Mx::kMxGroup;
constexpr uint32_t kFp32Lanes = 64;
constexpr float kEpsilon = 1.0e-6f;

// Column stripe of the Cube stages.  TileN * BaseK must fit one 32 KiB L0B
// ping-pong half; 256 x 128 is the configuration the identity probes proved
// bit-exact on all three projections.
constexpr int64_t kTileN = 256;
constexpr int64_t kBaseK = 128;
constexpr int64_t kKL1 = 256;
constexpr int64_t kScaleKL1 = 256;
constexpr int64_t kLogicalCores = 28;

using QuantFp8 = Mx::QuantFp8;

// ---------------------------------------------------------------------------
// Workspace (GM), byte offsets
// ---------------------------------------------------------------------------
constexpr uint32_t kWsXq = 0;                                          // fp8  [4,4096]
constexpr uint32_t kWsXScale = kWsXq + kTokens * kHidden;              // u8   [4,128]
constexpr uint32_t kWsQa = kWsXScale + kTokens * (kHidden / kMxGroup); // bf16 [4,1024]
constexpr uint32_t kWsKv = kWsQa + kTokens * kQLora * 2;               // bf16 [4,512]
constexpr uint32_t kWsQb = kWsKv + kTokens * kHeadDim * 2;             // bf16 [4,8192]
constexpr uint32_t kWorkspaceBytes = kWsQb + kTokens * kQWidth * 2;
// P23 reuses the otherwise-unused direct-UB qb region for an official
// GroupBarrier.  Four Q AIVs arrive; the 32 AIVs paired with 16 WqB AICs wait.
constexpr uint32_t kWsQReadyCounter = kWsQb;
constexpr uint32_t kP23WqbFp32UbOffset = 64u * 1024u;
constexpr uint32_t kP23QReadyAivCount = 4;
constexpr uint32_t kP23WqbAivCount = 32;
constexpr uint32_t kP23BarrierGroup0Waiters = 28;
constexpr uint32_t kP23BarrierGroup1Waiters = kP23WqbAivCount - kP23BarrierGroup0Waiters;
constexpr uint32_t kP23BarrierGroup1OffsetBytes = 16u * 1024u;
constexpr uint32_t kP23BarrierStrideBytes = 512;
constexpr uint32_t kP23BarrierWaitOffsetBytes = 64;

// P7 reuses the otherwise idle qb region during S2 for two FP32 K partials.
// WqB consumes qr later and the accepted direct-UB path never reads qb GM.
constexpr uint32_t kWsS2SplitWqa = kWsQb;
constexpr uint32_t kWsS2SplitWkv = kWsS2SplitWqa + 2 * kTokens * kQLora * sizeof(float);
constexpr uint32_t kWsS2SplitEnd = kWsS2SplitWkv + 2 * kTokens * kHeadDim * sizeof(float);
static_assert(kWsS2SplitEnd <= kWorkspaceBytes, "S2 FP32 partials must fit in the existing qb workspace");

// P8a1 uses one isolated 32-byte GM slot per producer.  This avoids concurrent
// sub-line writes losing updates when eight Wkv tiles publish RMS partials or
// seven cache-scale bytes.
constexpr uint32_t kWsWkvRmsSlots = kWsQb;
constexpr uint32_t kWsWkvScaleSlots = kWsWkvRmsSlots + kTokens * 8 * 32;
constexpr uint32_t kWsWkvRopeSlots = kWsWkvScaleSlots + kTokens * kCacheScaleGroups * 32;
constexpr uint32_t kWsWkvDirectEnd = kWsWkvRopeSlots + kTokens * kCacheRopeBytes;
static_assert(kWsWkvDirectEnd <= kWorkspaceBytes, "distributed Wkv scratch must fit in the qb workspace");

// Per-core stage trace, only allocated by the Trace=true entry point.
// slot = logical core for AIC, 28 + vector core for AIV; one 512 B line each so
// neighbouring cores never share a cache line while stamping.
constexpr uint32_t kTraceSlots = kLogicalCores * 3; // 28 AIC + 56 AIV
constexpr uint32_t kTracePhases = 6;                // entry + one per stage
constexpr uint32_t kTraceStrideBytes = 512;
constexpr uint32_t kWsTraceOffset = kWorkspaceBytes;
constexpr uint32_t kStageTraceBytes = kTracePhases * kTraceSlots * kTraceStrideBytes;

// Trace-only Q-post detail.  P5b has 16 heads and two AIV subblocks per head;
// each slot records entry plus six boundaries for each of its two token rows.
constexpr uint32_t kQPostTraceSlots = kLocalHeads * 2;
constexpr uint32_t kQPostTracePoints = 1 + 2 * 6;
constexpr uint32_t kQPostTraceStrideBytes = 512;
constexpr uint32_t kWsQPostTraceOffset = kWsTraceOffset + kStageTraceBytes;
constexpr uint32_t kQPostTraceBytes = kQPostTraceSlots * kQPostTracePoints * kQPostTraceStrideBytes;
// Trace-only S3 KV detail.  Four AIVs each keep seven timestamps locally in
// UB, then copy one aligned 64-byte record to GM after the real KV work ends.
// This avoids putting a GM store between every measured boundary.
constexpr uint32_t kKvTraceSlots = kTokens;
constexpr uint32_t kKvTracePoints = 7;
constexpr uint32_t kKvTraceRecordBytes = 64;
constexpr uint32_t kWsKvTraceOffset = kWsQPostTraceOffset + kQPostTraceBytes;
constexpr uint32_t kKvTraceBytes = kKvTraceSlots * kKvTraceRecordBytes;
// Trace-only DCP lifecycle.  Points bracket the DCP call and the existing
// SyncAll for S1/S2/S3, so asynchronous issue and synchronization cost are
// measured separately without changing the production entry.
constexpr uint32_t kDcpTracePoints = 9;
constexpr uint32_t kWsDcpTraceOffset = kWsKvTraceOffset + kKvTraceBytes;
constexpr uint32_t kDcpTraceBytes = kDcpTracePoints * kTraceSlots * kTraceStrideBytes;
constexpr uint32_t kTraceWorkspaceBytes = kWsDcpTraceOffset + kDcpTraceBytes;

// ---------------------------------------------------------------------------
// UB map, identical on every AIV (each AIV addresses its own 248 KiB).
// ---------------------------------------------------------------------------
constexpr uint32_t kUbA = 0;         // 8192 B  raw bf16 input
constexpr uint32_t kUbB = 8192;      // 8192 B  normalized bf16
constexpr uint32_t kUbGamma = 16384; // 2048 B
constexpr uint32_t kUbCos = 18432;   //  256 B
constexpr uint32_t kUbSin = 18688;   //  256 B
constexpr uint32_t kUbStats = 18944; //  256 B
constexpr uint32_t kUbOut = 19200;   // 4096 B  fp8 payload
constexpr uint32_t kUbScale = 23296; //  256 B  E8M0 bytes
constexpr uint32_t kUbCache = 23552; //  608 B  packed cache row

constexpr uint32_t kUbWkvPartial = 32768;     // 2 x 32 B publication slots
constexpr uint32_t kUbWkvAllPartials = 33024; // 2 x 8 x 32 B loaded slots
constexpr uint32_t kUbWkvInv = 33792;         // 2 x 32 B inverse-RMS slots
constexpr uint32_t kUbWkvPayload = 34048;     // 64 B E4M3 payload
constexpr uint32_t kUbWkvScale = 34304;       // 32 B scale publication slot
constexpr uint32_t kUbWkvScaleInputs = 34560; // 7 x 32 B scale slots
constexpr uint32_t kUbWkvCacheTail = 35072;   // 32 B scales + zero padding
constexpr uint32_t kUbWkvRopeStage = 35328;   // 2 x 128 B RoPE staging
constexpr uint32_t kUbKvTrace = 36096;        // trace-only 8 x uint64 record

static constexpr AscendC::Reg::CastTrait kBf16ToFp32 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                        AscendC::Reg::MaskMergeMode::ZEROING,
                                                        AscendC::RoundMode::UNKNOWN};

static constexpr AscendC::Reg::CastTrait kFp32ToBf16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                        AscendC::Reg::MaskMergeMode::ZEROING,
                                                        AscendC::RoundMode::CAST_RINT};

static constexpr AscendC::Reg::CastTrait kCacheFp32ToFp8 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};

static constexpr AscendC::Reg::DivSpecificMode kCacheDivMode = {AscendC::Reg::MaskMergeMode::ZEROING, false};

// ---------------------------------------------------------------------------
// Vector primitives
// ---------------------------------------------------------------------------

/**
 * invRms = 1 / sqrt(mean(x^2) + eps).
 *
 * The 717_op_tp RMSNorm implementation uses ReduceSumHalfInterval rather
 * than reducing each 64-element chunk to a scalar and then accumulating the
 * scalars.  For a 1024-wide row the reduction tree is:
 *
 *   [0:512) + [512:1024) -> 512
 *   512 -> 256 -> 128 -> 64 -> WholeReduceSum(64 lanes)
 *
 * Keeping the same tree is required for BF16 bit-level agreement at rounding
 * boundaries.  ``reduced`` holds at most the eight 64-lane partial vectors
 * needed by the largest row in this kernel; the pairwise additions are done
 * in the same left-half/right-half order as reduce_common.h in 717_op_tp.
 */
__simd_vf__ inline void RmsStatsVf(__ubuf__ float* stats, __ubuf__ bfloat16_t* input, uint32_t chunks, float invWidth)
{
    AscendC::Reg::RegTensor<bfloat16_t> packed0;
    AscendC::Reg::RegTensor<bfloat16_t> packed1;
    AscendC::Reg::RegTensor<float> value0;
    AscendC::Reg::RegTensor<float> value1;
    AscendC::Reg::RegTensor<float> square0;
    AscendC::Reg::RegTensor<float> square1;
    AscendC::Reg::RegTensor<float> partial;
    AscendC::Reg::RegTensor<float> sum;
    AscendC::Reg::RegTensor<float> one;
    AscendC::Reg::RegTensor<float> r0;
    AscendC::Reg::RegTensor<float> r1;
    AscendC::Reg::RegTensor<float> r2;
    AscendC::Reg::RegTensor<float> r3;
    AscendC::Reg::RegTensor<float> r4;
    AscendC::Reg::RegTensor<float> r5;
    AscendC::Reg::RegTensor<float> r6;
    AscendC::Reg::RegTensor<float> r7;
    uint32_t fullCount = kFp32Lanes;
    uint32_t scalarCount = 1;
    auto fullMask = AscendC::Reg::UpdateMask<float>(fullCount);
    auto scalarMask = AscendC::Reg::UpdateMask<float>(scalarCount);
    if (chunks == 0 || chunks > 16) {
        AscendC::Reg::Duplicate(sum, 0.0f, scalarMask);
    } else if (chunks == 1) {
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Mul(r0, value0, value0, fullMask);
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(partial, r0, fullMask);
        AscendC::Reg::Muls(sum, partial, 1.0f, scalarMask);
    } else if (chunks == 8) {
        // Match ReduceSumHalfInterval for a 512-wide row:
        // (0..255)+(256..511), then 128, 64, and WholeReduceSum.
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input + 0);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed1, input + 256);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value1, packed1, fullMask);
        AscendC::Reg::Mul(square0, value0, value0, fullMask);
        AscendC::Reg::Mul(square1, value1, value1, fullMask);
        AscendC::Reg::Add(r0, square0, square1, fullMask);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input + 64);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed1, input + 320);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value1, packed1, fullMask);
        AscendC::Reg::Mul(square0, value0, value0, fullMask);
        AscendC::Reg::Mul(square1, value1, value1, fullMask);
        AscendC::Reg::Add(r1, square0, square1, fullMask);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input + 128);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed1, input + 384);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value1, packed1, fullMask);
        AscendC::Reg::Mul(square0, value0, value0, fullMask);
        AscendC::Reg::Mul(square1, value1, value1, fullMask);
        AscendC::Reg::Add(r2, square0, square1, fullMask);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input + 192);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed1, input + 448);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value1, packed1, fullMask);
        AscendC::Reg::Mul(square0, value0, value0, fullMask);
        AscendC::Reg::Mul(square1, value1, value1, fullMask);
        AscendC::Reg::Add(r3, square0, square1, fullMask);
        AscendC::Reg::Add(r0, r0, r2, fullMask);
        AscendC::Reg::Add(r1, r1, r3, fullMask);
        AscendC::Reg::Add(r0, r0, r1, fullMask);
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(partial, r0, fullMask);
        AscendC::Reg::Muls(sum, partial, 1.0f, scalarMask);
    } else {
        // Match ReduceSumHalfInterval for a 1024-wide row.  The first level
        // pairs the two 512-element halves; the following three adds reduce
        // 8 vectors to one 64-lane vector.
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input + 0);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed1, input + 512);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value1, packed1, fullMask);
        AscendC::Reg::Mul(square0, value0, value0, fullMask);
        AscendC::Reg::Mul(square1, value1, value1, fullMask);
        AscendC::Reg::Add(r0, square0, square1, fullMask);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input + 64);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed1, input + 576);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value1, packed1, fullMask);
        AscendC::Reg::Mul(square0, value0, value0, fullMask);
        AscendC::Reg::Mul(square1, value1, value1, fullMask);
        AscendC::Reg::Add(r1, square0, square1, fullMask);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input + 128);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed1, input + 640);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value1, packed1, fullMask);
        AscendC::Reg::Mul(square0, value0, value0, fullMask);
        AscendC::Reg::Mul(square1, value1, value1, fullMask);
        AscendC::Reg::Add(r2, square0, square1, fullMask);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input + 192);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed1, input + 704);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value1, packed1, fullMask);
        AscendC::Reg::Mul(square0, value0, value0, fullMask);
        AscendC::Reg::Mul(square1, value1, value1, fullMask);
        AscendC::Reg::Add(r3, square0, square1, fullMask);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input + 256);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed1, input + 768);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value1, packed1, fullMask);
        AscendC::Reg::Mul(square0, value0, value0, fullMask);
        AscendC::Reg::Mul(square1, value1, value1, fullMask);
        AscendC::Reg::Add(r4, square0, square1, fullMask);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input + 320);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed1, input + 832);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value1, packed1, fullMask);
        AscendC::Reg::Mul(square0, value0, value0, fullMask);
        AscendC::Reg::Mul(square1, value1, value1, fullMask);
        AscendC::Reg::Add(r5, square0, square1, fullMask);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input + 384);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed1, input + 896);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value1, packed1, fullMask);
        AscendC::Reg::Mul(square0, value0, value0, fullMask);
        AscendC::Reg::Mul(square1, value1, value1, fullMask);
        AscendC::Reg::Add(r6, square0, square1, fullMask);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed0, input + 448);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed1, input + 960);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value0, packed0, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value1, packed1, fullMask);
        AscendC::Reg::Mul(square0, value0, value0, fullMask);
        AscendC::Reg::Mul(square1, value1, value1, fullMask);
        AscendC::Reg::Add(r7, square0, square1, fullMask);
        AscendC::Reg::Add(r0, r0, r4, fullMask);
        AscendC::Reg::Add(r1, r1, r5, fullMask);
        AscendC::Reg::Add(r2, r2, r6, fullMask);
        AscendC::Reg::Add(r3, r3, r7, fullMask);
        AscendC::Reg::Add(r0, r0, r2, fullMask);
        AscendC::Reg::Add(r1, r1, r3, fullMask);
        AscendC::Reg::Add(r0, r0, r1, fullMask);
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(partial, r0, fullMask);
        AscendC::Reg::Muls(sum, partial, 1.0f, scalarMask);
    }
    AscendC::Reg::Muls(sum, sum, invWidth, scalarMask);
    AscendC::Reg::Adds(sum, sum, kEpsilon, scalarMask);
    AscendC::Reg::Sqrt(sum, sum, scalarMask);
    AscendC::Reg::Duplicate(one, 1.0f, scalarMask);
    AscendC::Reg::Div(sum, one, sum, scalarMask);
    AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(stats, sum, scalarMask);
}

/**
 * RMS statistic used by the public AscendC RmsNorm implementation on DAV3510.
 *
 * This is intentionally separate from RmsStatsVf: the public kernel accumulates
 * the FP32 squares in one vector (one Add per 64-element chunk), then performs
 * Reg::ReduceSum, and computes rsqrt as exp(-0.5 * ln(x)).  Matching that
 * sequence is required for bit-level agreement with torch_npu.npu_rms_norm.
 */
__simd_vf__ inline void RmsStatsPublicVfPrecisionAligned(__ubuf__ float* stats, __ubuf__ bfloat16_t* input,
                                                         uint32_t chunks, float invWidth)
{
    AscendC::Reg::RegTensor<bfloat16_t> packed;
    AscendC::Reg::RegTensor<float> value;
    AscendC::Reg::RegTensor<float> accum;
    AscendC::Reg::RegTensor<float> scalar;
    AscendC::Reg::RegTensor<float> one;
    constexpr float kRsqrtExponent = -0.5f;
    static constexpr AscendC::Reg::LnSpecificMode kLnMode = {AscendC::Reg::MaskMergeMode::ZEROING,
                                                             AscendC::LnAlgo::INTRINSIC};
    static constexpr AscendC::Reg::ExpSpecificMode kExpMode = {AscendC::Reg::MaskMergeMode::ZEROING,
                                                               AscendC::ExpAlgo::INTRINSIC};
    uint32_t fullCount = kFp32Lanes;
    uint32_t scalarCount = 1;
    auto fullMask = AscendC::Reg::UpdateMask<float>(fullCount);
    auto scalarMask = AscendC::Reg::UpdateMask<float>(scalarCount);

    AscendC::Reg::Duplicate(accum, 0.0f, fullMask);
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        const uint32_t offset = chunk * kFp32Lanes;
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed, input + offset);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value, packed, fullMask);
        AscendC::Reg::Mul(value, value, value, fullMask);
        AscendC::Reg::Add(accum, accum, value, fullMask);
    }
    AscendC::Reg::ReduceSum(accum, accum, fullMask);
    AscendC::Reg::Muls(scalar, accum, invWidth, scalarMask);
    AscendC::Reg::Adds(scalar, scalar, kEpsilon, scalarMask);
    AscendC::Reg::Ln<float, &kLnMode>(scalar, scalar, scalarMask);
    AscendC::Reg::Muls(scalar, scalar, kRsqrtExponent, scalarMask);
    AscendC::Reg::Exp<float, &kExpMode>(scalar, scalar, scalarMask);
    AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(stats, scalar, scalarMask);
}

/** output = cast_bf16(fp32(input) * invRms * fp32(gamma)) */
__simd_vf__ inline void RmsApplyVf(__ubuf__ bfloat16_t* output, __ubuf__ bfloat16_t* input, __ubuf__ bfloat16_t* gamma,
                                   __ubuf__ float* stats, uint32_t chunks)
{
    AscendC::Reg::RegTensor<bfloat16_t> inputPacked;
    AscendC::Reg::RegTensor<bfloat16_t> gammaPacked;
    AscendC::Reg::RegTensor<bfloat16_t> outputPacked;
    AscendC::Reg::RegTensor<float> value;
    AscendC::Reg::RegTensor<float> gammaValue;
    AscendC::Reg::RegTensor<float> invRms;
    AscendC::Reg::RegTensor<float> result;
    uint32_t fullCount = kFp32Lanes;
    auto fullMask = AscendC::Reg::UpdateMask<float>(fullCount);
    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(invRms, stats);
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        const uint32_t offset = chunk * kFp32Lanes;
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inputPacked, input + offset);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(gammaPacked, gamma + offset);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value, inputPacked, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(gammaValue, gammaPacked, fullMask);
        AscendC::Reg::Mul(result, value, invRms, fullMask);
        AscendC::Reg::Mul(result, result, gammaValue, fullMask);
        AscendC::Reg::Cast<bfloat16_t, float, kFp32ToBf16>(outputPacked, result, fullMask);
        AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(output + offset, outputPacked,
                                                                                     fullMask);
    }
}

/**
 * rotary_mode="interleave" over the 64-wide RoPE tail.  The rotated vector is
 * [-x1, x0, -x3, x2, ...] in the original adjacent-pair layout, not the
 * even-half/odd-half concatenation.  Source is fully register-buffered, so
 * ropeOutput == ropeSource is safe.
 */
__simd_vf__ inline void RopeInterleaveVf(__ubuf__ bfloat16_t* ropeSource, __ubuf__ float* cos, __ubuf__ float* sin,
                                         __ubuf__ bfloat16_t* ropeOutput)
{
    AscendC::Reg::RegTensor<bfloat16_t> packedB16;
    AscendC::Reg::RegTensor<bfloat16_t> outputB16;
    AscendC::Reg::RegTensor<float> packed;
    AscendC::Reg::RegTensor<float> even;
    AscendC::Reg::RegTensor<float> odd;
    AscendC::Reg::RegTensor<float> negativeOdd;
    AscendC::Reg::RegTensor<float> rotated;
    AscendC::Reg::RegTensor<float> rotatedTail;
    AscendC::Reg::RegTensor<float> cosValue;
    AscendC::Reg::RegTensor<float> sinValue;
    AscendC::Reg::RegTensor<float> term0;
    AscendC::Reg::RegTensor<float> term1;
    AscendC::Reg::RegTensor<float> result;
    uint32_t halfCount = kRopeDim / 2;
    uint32_t fullCount = kRopeDim;
    auto halfMask = AscendC::Reg::UpdateMask<float>(halfCount);
    auto fullMask = AscendC::Reg::UpdateMask<float>(fullCount);
    AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packedB16, ropeSource);
    AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(packed, packedB16, fullMask);
    AscendC::Reg::DeInterleave<float>(even, odd, packed, packed);
    AscendC::Reg::Muls(negativeOdd, odd, -1.0f, halfMask);
    AscendC::Reg::Interleave(rotated, rotatedTail, negativeOdd, even);
    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(cosValue, cos);
    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(sinValue, sin);
    AscendC::Reg::Mul(term0, packed, cosValue, fullMask);
    AscendC::Reg::Mul(term1, rotated, sinValue, fullMask);
    AscendC::Reg::Add(result, term0, term1, fullMask);
    AscendC::Reg::Cast<bfloat16_t, float, kFp32ToBf16>(outputB16, result, fullMask);
    AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(ropeOutput, outputB16, fullMask);
}

/**
 * 608-byte KV cache row, matching 717 KvCompressEpilog with
 * quant_group_size=64, quant_mode=0, round_scale_flag=True:
 *
 *   [  0, 128)  64 RoPE bf16, copied verbatim from input[448:512]
 *   [128, 576)  448 no-RoPE E4M3, 7 groups of 64
 *   [576, 590)  7 BF16 scales, one per group
 *   [590, 608)  zero
 *
 * The scale values are assembled in UB and shipped with the single 32 B tail
 * write. Seven separate 2-byte GM stores would share one cache line and each
 * could become a read-modify-write, so all scales are kept in the UB row.
 */
template <bool UseReciprocalMultiply, bool ClearOnlyPadding = false, bool SkipRedundantClamp = false>
__simd_callee__ inline void PackMxFp8CacheBody(__ubuf__ uint8_t* output, __ubuf__ bfloat16_t* input)
{
    uint32_t scalarCount = 1;
    constexpr uint32_t floatLanes = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    uint32_t fullCount = floatLanes;
    uint32_t ropeCount = kRopeDim;
    auto scalarMask = AscendC::Reg::UpdateMask<float>(scalarCount);
    auto fullMask = AscendC::Reg::UpdateMask<float>(fullCount);
    auto ropeMask = AscendC::Reg::UpdateMask<bfloat16_t>(ropeCount);

    AscendC::Reg::RegTensor<uint8_t> zeroBytes;
    if constexpr (ClearOnlyPadding) {
        // The seven BF16 scales are overwritten below; this zeros the remaining
        // bytes in the 32-byte 717-compatible tail.
        uint32_t tailCount = kCacheScaleTailBytes;
        auto tailMask = AscendC::Reg::UpdateMask<uint8_t>(tailCount);
        AscendC::Reg::Duplicate(zeroBytes, static_cast<uint8_t>(0), tailMask);
        AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(output + kCacheScaleOffset, zeroBytes,
                                                                                 tailMask);
    } else {
        for (uint32_t offset = 0; offset < kCacheRowBytes; offset += AscendC::VECTOR_REG_WIDTH) {
            uint32_t remaining = kCacheRowBytes - offset;
            auto byteMask = AscendC::Reg::UpdateMask<uint8_t>(remaining);
            AscendC::Reg::Duplicate(zeroBytes, static_cast<uint8_t>(0), byteMask);
            AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(output + offset, zeroBytes,
                                                                                     byteMask);
        }
    }

    AscendC::Reg::RegTensor<bfloat16_t> rope;
    AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_NORM>(rope, input + kNopeDim);
    AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_NORM_B16>(
        reinterpret_cast<__ubuf__ bfloat16_t*>(output), rope, ropeMask);

    AscendC::Reg::RegTensor<uint32_t> maskFF;
    AscendC::Reg::RegTensor<uint32_t> maskMantissa;
    AscendC::Reg::RegTensor<uint32_t> zeroU32;
    AscendC::Reg::RegTensor<uint32_t> oneU32;
    AscendC::Reg::RegTensor<uint32_t> reciprocalBiasU32;
    AscendC::Reg::Duplicate(maskFF, static_cast<uint32_t>(0xFF), scalarMask);
    AscendC::Reg::Duplicate(maskMantissa, static_cast<uint32_t>(0x7FFFFF), scalarMask);
    AscendC::Reg::Duplicate(zeroU32, static_cast<uint32_t>(0), scalarMask);
    AscendC::Reg::Duplicate(oneU32, static_cast<uint32_t>(1), scalarMask);
    if constexpr (UseReciprocalMultiply) {
        // scale = 2^(newExponent - 127), so the exact normal FP32 reciprocal
        // has exponent field 254-newExponent.  The 1e-4 floor keeps this
        // problem's scale and reciprocal away from subnormal boundaries.
        AscendC::Reg::Duplicate(reciprocalBiasU32, static_cast<uint32_t>(254), scalarMask);
    }

    for (uint32_t group = 0; group < kCacheScaleGroups; ++group) {
        AscendC::Reg::RegTensor<bfloat16_t> packed;
        AscendC::Reg::RegTensor<float> value;
        AscendC::Reg::RegTensor<float> absValue;
        AscendC::Reg::RegTensor<float> maxValue;
        AscendC::Reg::RegTensor<float> normalized;
        AscendC::Reg::RegTensor<float> fp8Min;
        AscendC::Reg::RegTensor<float> fp8Max;
        AscendC::Reg::RegTensor<QuantFp8> quantized;
        AscendC::Reg::RegTensor<uint32_t> exponent;
        AscendC::Reg::RegTensor<uint32_t> mantissa;
        AscendC::Reg::RegTensor<uint32_t> increment;
        AscendC::Reg::RegTensor<uint32_t> newExponent;
        AscendC::Reg::RegTensor<float> roundedScale;
        AscendC::Reg::RegTensor<bfloat16_t> scaleBf16;
        AscendC::Reg::MaskReg hasMantissa;

        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed,
                                                                                     input + group * floatLanes);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value, packed, fullMask);
        AscendC::Reg::Abs(absValue, value, fullMask);
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(maxValue, absValue, fullMask);
        AscendC::Reg::Maxs(maxValue, maxValue, 1.0e-4f, scalarMask);
        AscendC::Reg::Muls(maxValue, maxValue, 1.0f / 448.0f, scalarMask);

        AscendC::Reg::ShiftRights(exponent, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(maxValue),
                                  static_cast<int16_t>(23), scalarMask);
        AscendC::Reg::And(exponent, exponent, maskFF, scalarMask);
        AscendC::Reg::And(mantissa, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(maxValue), maskMantissa,
                          scalarMask);
        AscendC::Reg::Compare<uint32_t, AscendC::CMPMODE::NE>(hasMantissa, mantissa, zeroU32, scalarMask);
        AscendC::Reg::Select(increment, oneU32, zeroU32, hasMantissa);
        AscendC::Reg::Add(newExponent, exponent, increment, scalarMask);
        if constexpr (UseReciprocalMultiply) {
            AscendC::Reg::RegTensor<uint32_t> reciprocalExponent;
            AscendC::Reg::RegTensor<float> reciprocalScale;
            AscendC::Reg::RegTensor<float> reciprocalBroadcast;
            AscendC::Reg::Sub(reciprocalExponent, reciprocalBiasU32, newExponent, scalarMask);
            AscendC::Reg::ShiftLefts(reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(reciprocalScale),
                                     reciprocalExponent, static_cast<int16_t>(23), scalarMask);
            AscendC::Reg::Duplicate(reciprocalBroadcast, reciprocalScale, fullMask);
            AscendC::Reg::Mul(normalized, value, reciprocalBroadcast, fullMask);
        } else {
            AscendC::Reg::RegTensor<float> scaleBroadcast;
            AscendC::Reg::ShiftLefts(reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(roundedScale), newExponent,
                                     static_cast<int16_t>(23), scalarMask);
            AscendC::Reg::Duplicate(scaleBroadcast, roundedScale, fullMask);
            AscendC::Reg::Div<float, &kCacheDivMode>(normalized, value, scaleBroadcast, fullMask);
        }
        if constexpr (!SkipRedundantClamp) {
            AscendC::Reg::Duplicate(fp8Min, -448.0f, fullMask);
            AscendC::Reg::Duplicate(fp8Max, 448.0f, fullMask);
            AscendC::Reg::Max(normalized, normalized, fp8Min, fullMask);
            AscendC::Reg::Min(normalized, normalized, fp8Max, fullMask);
        }
        AscendC::Reg::Cast<QuantFp8, float, kCacheFp32ToFp8>(quantized, normalized, fullMask);
        AscendC::Reg::StoreAlign<QuantFp8, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
            reinterpret_cast<__ubuf__ QuantFp8*>(output + kCacheRopeBytes + group * floatLanes), quantized, fullMask);

        AscendC::Reg::Cast<bfloat16_t, float, kFp32ToBf16>(scaleBf16, roundedScale, scalarMask);
        AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(
            reinterpret_cast<__ubuf__ bfloat16_t*>(output + kCacheScaleOffset) + group, scaleBf16, scalarMask);
    }
}

__simd_vf__ inline void PackMxFp8CacheVf(__ubuf__ uint8_t* output, __ubuf__ bfloat16_t* input)
{
    PackMxFp8CacheBody<false>(output, input);
}

__simd_vf__ inline void PackMxFp8CacheReciprocalVf(__ubuf__ uint8_t* output, __ubuf__ bfloat16_t* input)
{
    PackMxFp8CacheBody<true>(output, input);
}

__simd_vf__ inline void PackMxFp8CacheTailClearVf(__ubuf__ uint8_t* output, __ubuf__ bfloat16_t* input)
{
    PackMxFp8CacheBody<false, true>(output, input);
}

__simd_vf__ inline void PackMxFp8CacheNoClampVf(__ubuf__ uint8_t* output, __ubuf__ bfloat16_t* input)
{
    PackMxFp8CacheBody<false, false, true>(output, input);
}

/**
 * P30: fuse RMS apply, RoPE and MXFP8 cache packing into one Vector program.
 *
 * The accepted path materializes a 512-element BF16 normalized row in UB,
 * reloads its 64-element tail for RoPE, then reloads all eight chunks while
 * packing the 608-byte cache row.  This program keeps the same arithmetic and
 * the same BF16 rounding boundary, but forwards the rounded BF16 register
 * directly into RoPE/quantization instead of round-tripping through normLocal.
 */
__simd_vf__ inline void KvApplyRopePackFusedVf(__ubuf__ uint8_t* output, __ubuf__ bfloat16_t* input,
                                               __ubuf__ bfloat16_t* gamma, __ubuf__ float* stats, __ubuf__ float* cos,
                                               __ubuf__ float* sin)
{
    uint32_t scalarCount = 1;
    uint32_t fullCount = kFp32Lanes;
    auto scalarMask = AscendC::Reg::UpdateMask<float>(scalarCount);
    auto fullMask = AscendC::Reg::UpdateMask<float>(fullCount);

    AscendC::Reg::RegTensor<uint8_t> zeroBytes;
    for (uint32_t offset = 0; offset < kCacheRowBytes; offset += AscendC::VECTOR_REG_WIDTH) {
        uint32_t remaining = kCacheRowBytes - offset;
        auto byteMask = AscendC::Reg::UpdateMask<uint8_t>(remaining);
        AscendC::Reg::Duplicate(zeroBytes, static_cast<uint8_t>(0), byteMask);
        AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(output + offset, zeroBytes, byteMask);
    }

    AscendC::Reg::RegTensor<float> invRms;
    AscendC::Reg::RegTensor<uint32_t> maskFF;
    AscendC::Reg::RegTensor<uint32_t> maskMantissa;
    AscendC::Reg::RegTensor<uint32_t> zeroU32;
    AscendC::Reg::RegTensor<uint32_t> oneU32;
    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(invRms, stats);
    AscendC::Reg::Duplicate(maskFF, static_cast<uint32_t>(0xFF), scalarMask);
    AscendC::Reg::Duplicate(maskMantissa, static_cast<uint32_t>(0x7FFFFF), scalarMask);
    AscendC::Reg::Duplicate(zeroU32, static_cast<uint32_t>(0), scalarMask);
    AscendC::Reg::Duplicate(oneU32, static_cast<uint32_t>(1), scalarMask);

    // Seven no-RoPE groups.  The BF16 cast and immediate re-expand preserve
    // the exact rounding point of RmsApplyVf -> normLocal -> cache pack.
    for (uint32_t group = 0; group < kCacheScaleGroups; ++group) {
        AscendC::Reg::RegTensor<bfloat16_t> inputPacked;
        AscendC::Reg::RegTensor<bfloat16_t> gammaPacked;
        AscendC::Reg::RegTensor<bfloat16_t> roundedPacked;
        AscendC::Reg::RegTensor<float> value;
        AscendC::Reg::RegTensor<float> gammaValue;
        AscendC::Reg::RegTensor<float> applied;
        AscendC::Reg::RegTensor<float> rounded;
        AscendC::Reg::RegTensor<float> absValue;
        AscendC::Reg::RegTensor<float> maxValue;
        AscendC::Reg::RegTensor<float> roundedScale;
        AscendC::Reg::RegTensor<float> scaleBroadcast;
        AscendC::Reg::RegTensor<float> normalized;
        AscendC::Reg::RegTensor<float> fp8Min;
        AscendC::Reg::RegTensor<float> fp8Max;
        AscendC::Reg::RegTensor<QuantFp8> quantized;
        AscendC::Reg::RegTensor<uint32_t> exponent;
        AscendC::Reg::RegTensor<uint32_t> mantissa;
        AscendC::Reg::RegTensor<uint32_t> increment;
        AscendC::Reg::RegTensor<uint32_t> newExponent;
        AscendC::Reg::RegTensor<bfloat16_t> scaleBf16;
        AscendC::Reg::MaskReg hasMantissa;

        const uint32_t elemOffset = group * kFp32Lanes;
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inputPacked, input + elemOffset);
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(gammaPacked, gamma + elemOffset);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value, inputPacked, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(gammaValue, gammaPacked, fullMask);
        AscendC::Reg::Mul(applied, value, invRms, fullMask);
        AscendC::Reg::Mul(applied, applied, gammaValue, fullMask);
        AscendC::Reg::Cast<bfloat16_t, float, kFp32ToBf16>(roundedPacked, applied, fullMask);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(rounded, roundedPacked, fullMask);

        AscendC::Reg::Abs(absValue, rounded, fullMask);
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(maxValue, absValue, fullMask);
        AscendC::Reg::Maxs(maxValue, maxValue, 1.0e-4f, scalarMask);
        AscendC::Reg::Muls(maxValue, maxValue, 1.0f / 448.0f, scalarMask);
        AscendC::Reg::ShiftRights(exponent, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(maxValue),
                                  static_cast<int16_t>(23), scalarMask);
        AscendC::Reg::And(exponent, exponent, maskFF, scalarMask);
        AscendC::Reg::And(mantissa, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(maxValue), maskMantissa,
                          scalarMask);
        AscendC::Reg::Compare<uint32_t, AscendC::CMPMODE::NE>(hasMantissa, mantissa, zeroU32, scalarMask);
        AscendC::Reg::Select(increment, oneU32, zeroU32, hasMantissa);
        AscendC::Reg::Add(newExponent, exponent, increment, scalarMask);
        AscendC::Reg::ShiftLefts(reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(roundedScale), newExponent,
                                 static_cast<int16_t>(23), scalarMask);
        AscendC::Reg::Duplicate(scaleBroadcast, roundedScale, fullMask);
        AscendC::Reg::Div<float, &kCacheDivMode>(normalized, rounded, scaleBroadcast, fullMask);
        AscendC::Reg::Duplicate(fp8Min, -448.0f, fullMask);
        AscendC::Reg::Duplicate(fp8Max, 448.0f, fullMask);
        AscendC::Reg::Max(normalized, normalized, fp8Min, fullMask);
        AscendC::Reg::Min(normalized, normalized, fp8Max, fullMask);
        AscendC::Reg::Cast<QuantFp8, float, kCacheFp32ToFp8>(quantized, normalized, fullMask);
        AscendC::Reg::StoreAlign<QuantFp8, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
            reinterpret_cast<__ubuf__ QuantFp8*>(output + kCacheRopeBytes + group * kFp32Lanes), quantized, fullMask);
        AscendC::Reg::Cast<bfloat16_t, float, kFp32ToBf16>(scaleBf16, roundedScale, scalarMask);
        AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(
            reinterpret_cast<__ubuf__ bfloat16_t*>(output + kCacheScaleOffset) + group, scaleBf16, scalarMask);
    }

    // Normalize the tail, round it to BF16 exactly as the baseline does, then
    // apply the interleaved rotary transform and place it at cache byte zero.
    AscendC::Reg::RegTensor<bfloat16_t> inputTailB16;
    AscendC::Reg::RegTensor<bfloat16_t> gammaTailB16;
    AscendC::Reg::RegTensor<bfloat16_t> normalizedTailB16;
    AscendC::Reg::RegTensor<bfloat16_t> outputB16;
    AscendC::Reg::RegTensor<float> inputTail;
    AscendC::Reg::RegTensor<float> gammaTail;
    AscendC::Reg::RegTensor<float> normalizedTailFp32;
    AscendC::Reg::RegTensor<float> normalizedTail;
    AscendC::Reg::RegTensor<float> even;
    AscendC::Reg::RegTensor<float> odd;
    AscendC::Reg::RegTensor<float> negativeOdd;
    AscendC::Reg::RegTensor<float> rotated;
    AscendC::Reg::RegTensor<float> rotatedTail;
    AscendC::Reg::RegTensor<float> cosValue;
    AscendC::Reg::RegTensor<float> sinValue;
    AscendC::Reg::RegTensor<float> term0;
    AscendC::Reg::RegTensor<float> term1;
    AscendC::Reg::RegTensor<float> result;
    uint32_t halfCount = kRopeDim / 2;
    auto halfMask = AscendC::Reg::UpdateMask<float>(halfCount);
    AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inputTailB16, input + kNopeDim);
    AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(gammaTailB16, gamma + kNopeDim);
    AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(inputTail, inputTailB16, fullMask);
    AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(gammaTail, gammaTailB16, fullMask);
    AscendC::Reg::Mul(normalizedTailFp32, inputTail, invRms, fullMask);
    AscendC::Reg::Mul(normalizedTailFp32, normalizedTailFp32, gammaTail, fullMask);
    AscendC::Reg::Cast<bfloat16_t, float, kFp32ToBf16>(normalizedTailB16, normalizedTailFp32, fullMask);
    AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(normalizedTail, normalizedTailB16, fullMask);
    AscendC::Reg::DeInterleave<float>(even, odd, normalizedTail, normalizedTail);
    AscendC::Reg::Muls(negativeOdd, odd, -1.0f, halfMask);
    AscendC::Reg::Interleave(rotated, rotatedTail, negativeOdd, even);
    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(cosValue, cos);
    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(sinValue, sin);
    AscendC::Reg::Mul(term0, normalizedTail, cosValue, fullMask);
    AscendC::Reg::Mul(term1, rotated, sinValue, fullMask);
    AscendC::Reg::Add(result, term0, term1, fullMask);
    AscendC::Reg::Cast<bfloat16_t, float, kFp32ToBf16>(outputB16, result, fullMask);
    AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(
        reinterpret_cast<__ubuf__ bfloat16_t*>(output), outputB16, fullMask);
}

/** Publish two 64-element squared-sum partials in separate 32-byte slots. */
__simd_vf__ inline void WkvRmsPartialVf(__ubuf__ float* slots, __ubuf__ bfloat16_t* input)
{
    AscendC::Reg::RegTensor<float> zeros;
    AscendC::Reg::RegTensor<bfloat16_t> packed;
    AscendC::Reg::RegTensor<float> value;
    AscendC::Reg::RegTensor<float> square;
    AscendC::Reg::RegTensor<float> partial;
    uint32_t slotCount = 16;
    uint32_t fullCount = kFp32Lanes;
    auto slotMask = AscendC::Reg::UpdateMask<float>(slotCount);
    auto fullMask = AscendC::Reg::UpdateMask<float>(fullCount);
    AscendC::Reg::Duplicate(zeros, 0.0f, slotMask);
    AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(slots, zeros, slotMask);
    for (uint32_t row = 0; row < 2; ++row) {
        AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed, input + row * kFp32Lanes);
        AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value, packed, fullMask);
        AscendC::Reg::Mul(square, value, value, fullMask);
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(partial, square, fullMask);
        AscendC::Reg::Store<float>(slots + row * 8, partial, 1);
    }
}

/** Merge eight 32-byte RMS slots per row in the original left-to-right order. */
__simd_vf__ inline void WkvRmsMergeVf(__ubuf__ float* invRms, __ubuf__ float* slots)
{
    AscendC::Reg::RegTensor<float> sum;
    AscendC::Reg::RegTensor<float> partial;
    AscendC::Reg::RegTensor<float> one;
    uint32_t scalarCount = 1;
    auto scalarMask = AscendC::Reg::UpdateMask<float>(scalarCount);
    for (uint32_t row = 0; row < 2; ++row) {
        AscendC::Reg::Duplicate(sum, 0.0f, scalarMask);
        for (uint32_t tile = 0; tile < 8; ++tile) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(partial, slots + row * 64 + tile * 8);
            AscendC::Reg::Add(sum, sum, partial, scalarMask);
        }
        AscendC::Reg::Muls(sum, sum, 1.0f / static_cast<float>(kHeadDim), scalarMask);
        AscendC::Reg::Adds(sum, sum, kEpsilon, scalarMask);
        AscendC::Reg::Sqrt(sum, sum, scalarMask);
        AscendC::Reg::Duplicate(one, 1.0f, scalarMask);
        AscendC::Reg::Div(sum, one, sum, scalarMask);
        AscendC::Reg::Store<float>(invRms + row * 8, sum, 1);
    }
}

/** Quantize one 64-element no-RoPE cache group and publish its BF16 scale. */
__simd_vf__ inline void PackMxFp8CacheGroupVf(__ubuf__ uint8_t* payload, __ubuf__ uint8_t* scaleSlot,
                                              __ubuf__ bfloat16_t* input)
{
    constexpr uint32_t lanes = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    uint32_t scalarCount = 1;
    uint32_t fullCount = lanes;
    uint32_t scaleSlotCount = 32;
    auto scalarMask = AscendC::Reg::UpdateMask<float>(scalarCount);
    auto fullMask = AscendC::Reg::UpdateMask<float>(fullCount);
    auto scaleSlotMask = AscendC::Reg::UpdateMask<uint8_t>(scaleSlotCount);

    AscendC::Reg::RegTensor<uint8_t> zeroBytes;
    AscendC::Reg::Duplicate(zeroBytes, static_cast<uint8_t>(0), scaleSlotMask);
    AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(scaleSlot, zeroBytes, scaleSlotMask);

    AscendC::Reg::RegTensor<bfloat16_t> packed;
    AscendC::Reg::RegTensor<float> value;
    AscendC::Reg::RegTensor<float> absValue;
    AscendC::Reg::RegTensor<float> maxValue;
    AscendC::Reg::RegTensor<float> roundedScale;
    AscendC::Reg::RegTensor<float> scaleBroadcast;
    AscendC::Reg::RegTensor<float> normalized;
    AscendC::Reg::RegTensor<float> fp8Min;
    AscendC::Reg::RegTensor<float> fp8Max;
    AscendC::Reg::RegTensor<QuantFp8> quantized;
    AscendC::Reg::RegTensor<uint32_t> exponent;
    AscendC::Reg::RegTensor<uint32_t> mantissa;
    AscendC::Reg::RegTensor<uint32_t> increment;
    AscendC::Reg::RegTensor<uint32_t> newExponent;
    AscendC::Reg::RegTensor<uint32_t> maskFF;
    AscendC::Reg::RegTensor<uint32_t> maskMantissa;
    AscendC::Reg::RegTensor<uint32_t> zeroU32;
    AscendC::Reg::RegTensor<uint32_t> oneU32;
    AscendC::Reg::RegTensor<bfloat16_t> scaleBf16;
    AscendC::Reg::MaskReg hasMantissa;

    AscendC::Reg::Duplicate(maskFF, static_cast<uint32_t>(0xFF), scalarMask);
    AscendC::Reg::Duplicate(maskMantissa, static_cast<uint32_t>(0x7FFFFF), scalarMask);
    AscendC::Reg::Duplicate(zeroU32, static_cast<uint32_t>(0), scalarMask);
    AscendC::Reg::Duplicate(oneU32, static_cast<uint32_t>(1), scalarMask);
    AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed, input);
    AscendC::Reg::Cast<float, bfloat16_t, kBf16ToFp32>(value, packed, fullMask);
    AscendC::Reg::Abs(absValue, value, fullMask);
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(maxValue, absValue, fullMask);
    AscendC::Reg::Maxs(maxValue, maxValue, 1.0e-4f, scalarMask);
    AscendC::Reg::Muls(maxValue, maxValue, 1.0f / 448.0f, scalarMask);
    AscendC::Reg::ShiftRights(exponent, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(maxValue),
                              static_cast<int16_t>(23), scalarMask);
    AscendC::Reg::And(exponent, exponent, maskFF, scalarMask);
    AscendC::Reg::And(mantissa, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(maxValue), maskMantissa,
                      scalarMask);
    AscendC::Reg::Compare<uint32_t, AscendC::CMPMODE::NE>(hasMantissa, mantissa, zeroU32, scalarMask);
    AscendC::Reg::Select(increment, oneU32, zeroU32, hasMantissa);
    AscendC::Reg::Add(newExponent, exponent, increment, scalarMask);
    AscendC::Reg::ShiftLefts(reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(roundedScale), newExponent,
                             static_cast<int16_t>(23), scalarMask);
    AscendC::Reg::Duplicate(scaleBroadcast, roundedScale, fullMask);
    AscendC::Reg::Div<float, &kCacheDivMode>(normalized, value, scaleBroadcast, fullMask);
    AscendC::Reg::Duplicate(fp8Min, -448.0f, fullMask);
    AscendC::Reg::Duplicate(fp8Max, 448.0f, fullMask);
    AscendC::Reg::Max(normalized, normalized, fp8Min, fullMask);
    AscendC::Reg::Min(normalized, normalized, fp8Max, fullMask);
    AscendC::Reg::Cast<QuantFp8, float, kCacheFp32ToFp8>(quantized, normalized, fullMask);
    AscendC::Reg::StoreAlign<QuantFp8, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
        reinterpret_cast<__ubuf__ QuantFp8*>(payload), quantized, fullMask);
    AscendC::Reg::Cast<bfloat16_t, float, kFp32ToBf16>(scaleBf16, roundedScale, scalarMask);
    AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(
        reinterpret_cast<__ubuf__ bfloat16_t*>(scaleSlot), scaleBf16, scalarMask);
}

/** Gather seven BF16 values from isolated 32-byte scale slots into a 32-byte tail. */
__simd_vf__ inline void GatherWkvScaleSlotsVf(__ubuf__ uint8_t* output, __ubuf__ uint8_t* slots)
{
    AscendC::Reg::RegTensor<uint8_t> source;
    AscendC::Reg::RegTensor<uint8_t> index;
    AscendC::Reg::RegTensor<uint8_t> slotOffset;
    AscendC::Reg::RegTensor<uint8_t> byteOffset;
    AscendC::Reg::RegTensor<uint8_t> one;
    AscendC::Reg::RegTensor<uint8_t> evenMask;
    AscendC::Reg::RegTensor<uint8_t> gathered;
    AscendC::Reg::RegTensor<uint8_t> zeros;
    AscendC::Reg::RegTensor<uint8_t> result;
    uint32_t vectorCount = AscendC::VECTOR_REG_WIDTH;
    uint32_t outputCount = kCacheScaleTailBytes;
    uint32_t scaleByteCount = kCacheScaleBytes;
    auto vectorMask = AscendC::Reg::UpdateMask<uint8_t>(vectorCount);
    auto outputMask = AscendC::Reg::UpdateMask<uint8_t>(outputCount);
    auto scaleMask = AscendC::Reg::UpdateMask<uint8_t>(scaleByteCount);

    AscendC::Reg::LoadAlign<uint8_t>(source, slots);
    AscendC::Reg::Arange<int8_t>(reinterpret_cast<AscendC::Reg::RegTensor<int8_t>&>(index), static_cast<int8_t>(0));
    AscendC::Reg::Duplicate(one, static_cast<uint8_t>(1), vectorMask);
    AscendC::Reg::Duplicate(evenMask, static_cast<uint8_t>(0xFE), vectorMask);
    AscendC::Reg::And(byteOffset, index, one, vectorMask);
    AscendC::Reg::And(slotOffset, index, evenMask, vectorMask);
    AscendC::Reg::ShiftLefts(slotOffset, slotOffset, static_cast<int16_t>(4), vectorMask);
    AscendC::Reg::Add(index, slotOffset, byteOffset, vectorMask);
    AscendC::Reg::Gather<uint8_t, uint8_t>(gathered, source, index);
    AscendC::Reg::Duplicate(zeros, static_cast<uint8_t>(0), outputMask);
    AscendC::Reg::Select(result, gathered, zeros, scaleMask);
    AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(output, result, outputMask);
}

// ---------------------------------------------------------------------------
// Core indexing
// ---------------------------------------------------------------------------

__aicore__ inline uint32_t LogicalCoreIndex()
{
    return AscendC::GetBlockIdx() / AscendC::GetTaskRation();
}

__aicore__ inline uint32_t VectorCoreIndex()
{
    return LogicalCoreIndex() * AscendC::GetTaskRation() + AscendC::GetSubBlockIdx();
}

/**
 * Stamp this core's cycle counter for `phase`.  Called immediately *before*
 * each SyncAll, so t[phase] is when this core finished that stage while
 * max(t[phase]) over all cores is when the barrier released.  Hence
 *
 *     stage wall time  = max(t[phase+1]) - max(t[phase])
 *     per-core busy    = t[phase+1]      - max(t[phase])
 *
 * and the gap between the two is that core's idle time inside the stage.
 */
template <bool Trace>
__aicore__ inline void RecordStage(GM_ADDR workspace, uint32_t phase)
{
    if constexpr (!Trace)
        return;
    uint32_t slot;
    if ASCEND_IS_AIC {
        slot = LogicalCoreIndex();
    } else {
        slot = kLogicalCores + VectorCoreIndex();
    }
    const uint32_t point = phase * kTraceSlots + slot;
    __gm__ uint64_t* trace = reinterpret_cast<__gm__ uint64_t*>(workspace + kWsTraceOffset + point * kTraceStrideBytes);
    trace[0] = static_cast<uint64_t>(AscendC::GetSystemCycle());
}

template <bool Trace>
__aicore__ inline void RecordDcpLifecycle(GM_ADDR workspace, uint32_t point)
{
    if constexpr (!Trace)
        return;
    uint32_t slot;
    if ASCEND_IS_AIC {
        slot = LogicalCoreIndex();
    } else {
        slot = kLogicalCores + VectorCoreIndex();
    }
    __gm__ uint64_t* trace = reinterpret_cast<__gm__ uint64_t*>(workspace + kWsDcpTraceOffset +
                                                                (point * kTraceSlots + slot) * kTraceStrideBytes);
    trace[0] = static_cast<uint64_t>(AscendC::GetSystemCycle());
}

template <bool Enable>
__aicore__ inline void ResetQReadyCounter(GM_ADDR workspace)
{
    if constexpr (!Enable)
        return;
    if ASCEND_IS_AIV {
        if (VectorCoreIndex() == 0) {
            for (uint32_t i = 0; i < kP23BarrierGroup0Waiters; ++i) {
                __gm__ uint32_t* arrive =
                    reinterpret_cast<__gm__ uint32_t*>(workspace + kWsQReadyCounter + i * kP23BarrierStrideBytes);
                __gm__ uint32_t* wait = reinterpret_cast<__gm__ uint32_t*>(
                    workspace + kWsQReadyCounter + kP23BarrierWaitOffsetBytes + i * kP23BarrierStrideBytes);
                AscendC::AtomicExch<uint32_t>(arrive, 0U);
                AscendC::AtomicExch<uint32_t>(wait, 0U);
            }
            for (uint32_t i = 0; i < kP23BarrierGroup1Waiters; ++i) {
                __gm__ uint32_t* arrive = reinterpret_cast<__gm__ uint32_t*>(
                    workspace + kWsQReadyCounter + kP23BarrierGroup1OffsetBytes + i * kP23BarrierStrideBytes);
                __gm__ uint32_t* wait =
                    reinterpret_cast<__gm__ uint32_t*>(workspace + kWsQReadyCounter + kP23BarrierGroup1OffsetBytes +
                                                       kP23BarrierWaitOffsetBytes + i * kP23BarrierStrideBytes);
                AscendC::AtomicExch<uint32_t>(arrive, 0U);
                AscendC::AtomicExch<uint32_t>(wait, 0U);
            }
        }
    }
}

template <bool Enable>
__aicore__ inline void PublishQReady(GM_ADDR workspace)
{
    if constexpr (!Enable)
        return;
    __gm__ uint32_t* counter = reinterpret_cast<__gm__ uint32_t*>(workspace + kWsQReadyCounter);
    AscendC::AtomicAdd<uint32_t>(counter, 1U);
    AscendC::GlobalTensor<uint32_t> counterGm;
    counterGm.SetGlobalBuffer(counter);
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(
        counterGm);
}

template <bool Enable>
__aicore__ inline void WaitQReady(GM_ADDR workspace)
{
    if constexpr (!Enable)
        return;
    constexpr uint16_t kQReadyAiv0Flag = 2;
    constexpr uint16_t kQReadyAiv1Flag = 18;

    if ASCEND_IS_AIV {
        const uint32_t vc = VectorCoreIndex();
        if (vc < kP23WqbAivCount) {
            if (vc < kP23QReadyAivCount) {
                AscendC::GroupBarrier<AscendC::PipeMode::MTE3_MODE> group0(
                    workspace + kWsQReadyCounter, kP23QReadyAivCount, kP23BarrierGroup0Waiters);
                AscendC::GroupBarrier<AscendC::PipeMode::MTE3_MODE> group1(
                    workspace + kWsQReadyCounter + kP23BarrierGroup1OffsetBytes, kP23QReadyAivCount,
                    kP23BarrierGroup1Waiters);
                group0.Arrive(vc);
                group1.Arrive(vc);
                group0.Wait(vc);
            } else if (vc < kP23BarrierGroup0Waiters) {
                AscendC::GroupBarrier<AscendC::PipeMode::MTE3_MODE> group0(
                    workspace + kWsQReadyCounter, kP23QReadyAivCount, kP23BarrierGroup0Waiters);
                group0.Wait(vc);
            } else {
                AscendC::GroupBarrier<AscendC::PipeMode::MTE3_MODE> group1(
                    workspace + kWsQReadyCounter + kP23BarrierGroup1OffsetBytes, kP23QReadyAivCount,
                    kP23BarrierGroup1Waiters);
                group1.Wait(vc - kP23BarrierGroup0Waiters);
            }
            AscendC::CrossCoreSetFlag<4, PIPE_V>(AscendC::GetSubBlockIdx() == 0 ? kQReadyAiv0Flag : kQReadyAiv1Flag);
        }
    }
    if ASCEND_IS_AIC {
        const uint32_t core = LogicalCoreIndex();
        if (core < kP23WqbAivCount / AscendC::GetTaskRation()) {
            AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(kQReadyAiv0Flag);
            AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(kQReadyAiv1Flag);
        }
    }
}

template <bool Trace>
__aicore__ inline void RecordQPostPoint(GM_ADDR workspace, uint32_t slot, uint32_t point)
{
    if constexpr (!Trace)
        return;
    const uint32_t index = point * kQPostTraceSlots + slot;
    __gm__ uint64_t* trace =
        reinterpret_cast<__gm__ uint64_t*>(workspace + kWsQPostTraceOffset + index * kQPostTraceStrideBytes);
    trace[0] = static_cast<uint64_t>(AscendC::GetSystemCycle());
}

template <bool Trace>
__aicore__ inline void RecordKvPoint(__ubuf__ uint64_t* local, uint32_t point)
{
    if constexpr (!Trace)
        return;
    local[point] = static_cast<uint64_t>(AscendC::GetSystemCycle());
}

template <bool Trace>
__aicore__ inline void FlushKvTrace(GM_ADDR workspace, uint32_t token, __ubuf__ uint64_t* local)
{
    if constexpr (!Trace)
        return;
    AscendC::GlobalTensor<uint64_t> traceGm;
    traceGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(workspace + kWsKvTraceOffset));
    AscendC::LocalTensor<uint64_t> traceLocal{AscendC::TPosition::VECOUT, kUbKvTrace, 8};
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(traceGm[token * 8], traceLocal, 8);
    AscendC::PipeBarrier<PIPE_MTE3>();
}

// ---------------------------------------------------------------------------
// Cube stage
// ---------------------------------------------------------------------------

/**
 * Run the column stripes {firstStripe, firstStripe+stripeStep, ...} of one
 * MX projection.  The whole K dimension is consumed inside BlockMmad, so a
 * stripe costs exactly one Fixpipe.
 *
 * Caller must guarantee no other BlockMmad instance is alive (see file header).
 */
template <int64_t M, int64_t K, int64_t N, int64_t TileN = kTileN, int64_t KL1 = kKL1, int64_t ScaleKL1 = kScaleKL1,
          int64_t BaseK = kBaseK, int64_t L1BufNum = 2, bool WeightNz = false>
__aicore__ inline void MxMatmulStripes(GM_ADDR a, GM_ADDR b, GM_ADDR scaleA, GM_ADDR scaleB, GM_ADDR c,
                                       int64_t firstStripe, int64_t stripeStep)
{
    using namespace Dsv4Mla950::PhaseBMx;
    using SelectedLayoutB =
        AscendC::Std::conditional_t<WeightNz, AscendC::Te::NZLayoutPtn, AscendC::Te::NDExtLayoutPtn>;
    using SelectedMmad = MxMmadFor<SelectedLayoutB>;
    static_assert(K % KL1 == 0, "K must tile evenly over L1");
    static_assert(ScaleKL1 % KL1 == 0, "scaleKL1 must be a multiple of kL1");
    static_assert(TileN * BaseK <= 32 * 1024, "L0B ping-pong half is 32 KiB");

    constexpr int64_t kStripes = (N + TileN - 1) / TileN;
    constexpr int64_t kScaleKLen =
        ((K + Blaze::Gemm::MXFP_DIVISOR_SIZE - 1) / Blaze::Gemm::MXFP_DIVISOR_SIZE) * Blaze::Gemm::MXFP_MULTI_BASE_SIZE;

    auto gmA = AscendC::Te::MakeTensor(
        AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ Fp8*>(a)), MakeLayoutA{}(M, K));
    auto gmB =
        AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ Fp8*>(b)),
                                MakeLayoutBFor<SelectedLayoutB>{}(K, N));
    auto gmScaleA = AscendC::Te::MakeTensor(
        AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ E8m0*>(scaleA)),
        MakeLayoutScaleA{}(M, kScaleKLen));
    auto gmScaleB = AscendC::Te::MakeTensor(
        AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ E8m0*>(scaleB)),
        MakeLayoutScaleB{}(kScaleKLen, N));
    auto gmC = AscendC::Te::MakeTensor(
        AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ bfloat16_t*>(c)),
        MakeLayoutC{}(M, N));
    // Bias is disabled; the tensor only has to be well formed.
    auto gmBias =
        AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ float*>(c)),
                                AscendC::Te::MakeFrameLayout<AscendC::Te::NDExtLayoutPtn>(1L, N));

    SelectedMmad mm;
    typename SelectedMmad::L1Params l1Params;
    l1Params.kL1 = KL1;
    l1Params.scaleKL1 = ScaleKL1;
    l1Params.l1BufNum = L1BufNum;
    // baseM is the L0A tile height, not the problem M; passing the raw M=4
    // traps the AIC (507015).
    mm.Init(ProblemShape{M, N, K, 1}, BlockShape{16, TileN, BaseK, 0}, l1Params,
            /*isBias=*/false,
            /*dbL0C=*/false,
            /*splitKNum=*/1);

    for (int64_t stripe = firstStripe; stripe < kStripes; stripe += stripeStep) {
        const int64_t nPos = stripe * TileN;
        const int64_t curN = N - nPos < TileN ? N - nPos : TileN;
        auto blockA = gmA.Slice(AscendC::Te::MakeCoord(0L, 0L), AscendC::Te::MakeShape(M, K));
        auto blockScaleA = gmScaleA.Slice(AscendC::Te::MakeCoord(0L, 0L), AscendC::Te::MakeShape(M, kScaleKLen));
        auto blockB = gmB.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(K, curN));
        auto blockScaleB = gmScaleB.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(kScaleKLen, curN));
        auto blockBias = gmBias.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(1L, curN));
        auto blockC = gmC.Slice(AscendC::Te::MakeCoord(0L, nPos), AscendC::Te::MakeShape(M, curN));
        mm(blockA, blockB, blockScaleA, blockScaleB, blockBias, blockC, BlockShape{M, curN, K, 1});
    }
}

// ---------------------------------------------------------------------------
// S1: MX-quantize x
// ---------------------------------------------------------------------------

__aicore__ inline void QuantXStage(GM_ADDR x, GM_ADDR workspace)
{
    constexpr uint32_t kGroupsPerCore = 16;
    constexpr uint32_t kElemsPerCore = kGroupsPerCore * kMxGroup;        // 512
    constexpr uint32_t kActiveCores = kTokens * kHidden / kElemsPerCore; // 32

    if ASCEND_IS_AIV {
        const uint32_t vc = VectorCoreIndex();
        if (vc < kActiveCores) {
            AscendC::GlobalTensor<bfloat16_t> xGm;
            AscendC::GlobalTensor<QuantFp8> xqGm;
            AscendC::GlobalTensor<uint8_t> scaleGm;
            xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
            xqGm.SetGlobalBuffer(reinterpret_cast<__gm__ QuantFp8*>(workspace + kWsXq));
            scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(workspace + kWsXScale));

            AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, kUbA, kElemsPerCore};
            AscendC::LocalTensor<QuantFp8> outputLocal{AscendC::TPosition::VECOUT, kUbOut, kElemsPerCore};
            AscendC::LocalTensor<uint8_t> scaleLocal{AscendC::TPosition::VECOUT, kUbScale, 32};

            AscendC::DataCopy(inputLocal, xGm[vc * kElemsPerCore], kElemsPerCore);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            asc_vf_call<Mx::MxDynamicQuantVf>(reinterpret_cast<__ubuf__ QuantFp8*>(outputLocal.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ uint8_t*>(scaleLocal.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()),
                                              kGroupsPerCore);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(xqGm[vc * kElemsPerCore], outputLocal, kElemsPerCore);
            AscendC::DataCopyExtParams scaleCopy{1, kGroupsPerCore, 0, 0, 0};
            AscendC::DataCopyPad(scaleGm[vc * kGroupsPerCore], scaleLocal, scaleCopy);
            AscendC::PipeBarrier<PIPE_MTE3>();
        }
    }
}

// ---------------------------------------------------------------------------
// S2: WqA and Wkv run concurrently; TileN determines each branch's core count
// ---------------------------------------------------------------------------

/**
 * WqA and Wkv share the 28 cores: the first kQLora/TileN cores take WqA
 * stripes, the next kHeadDim/TileN take Wkv.
 *
 * TileN sets how many cores this stage can use at all, and the stage is purely
 * memory bound at M=4, so it also sets the stage's bandwidth.  Measured on the
 * TileN=256 build: 6 cores moved 6.2 MB in 15.32 us = 425 GB/s, about a third
 * of the 1.34 TB/s HBM — one core sustains only ~45-70 GB/s, so core count buys
 * bandwidth almost linearly until HBM saturates.
 *
 *   TileN=256   4 + 2 = 6 cores
 *   TileN=128   8 + 4 = 12
 *   TileN=64   16 + 8 = 24
 */
template <int64_t TileN, int64_t KL1 = kKL1, int64_t BaseK = kBaseK, int64_t L1BufNum = 2, bool WeightNz = false>
__aicore__ inline void FrontMatmulStage(GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale, GM_ADDR workspace)
{
    constexpr int64_t kQaStripes = kQLora / TileN;
    constexpr int64_t kKvStripes = kHeadDim / TileN;
    static_assert(kQaStripes + kKvStripes <= kLogicalCores, "front stage assumes one stripe per core");

    if ASCEND_IS_AIC {
        const int64_t core = static_cast<int64_t>(LogicalCoreIndex());
        if (core < kQaStripes) {
            MxMatmulStripes<kTokens, kHidden, kQLora, TileN, KL1, KL1, BaseK, L1BufNum, WeightNz>(
                workspace + kWsXq, wqa, workspace + kWsXScale, wqaScale, workspace + kWsQa, core, kQaStripes);
        } else if (core < kQaStripes + kKvStripes) {
            MxMatmulStripes<kTokens, kHidden, kHeadDim, TileN, KL1, KL1, BaseK, L1BufNum, WeightNz>(
                workspace + kWsXq, wkv, workspace + kWsXScale, wkvScale, workspace + kWsKv, core - kQaStripes,
                kKvStripes);
        }
    }
}

/**
 * P14a single-variable S2 schedule: keep P5b's K tiling and redistribute only
 * the final 256 WqA columns over the four AICs that P5b leaves idle.
 *
 *   cores  0..11: WqA [0, 768),       12 x N64
 *   cores 12..19: WqA [768, 1024),     8 x N32
 *   cores 20..27: Wkv [0, 512),        8 x N64
 *
 * Every output column still owns the complete K reduction in one AIC, so this
 * changes neither accumulation order nor the GM output layout.
 */
__aicore__ inline void FrontMatmulP14aStage(GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                            GM_ADDR workspace)
{
    if ASCEND_IS_AIC {
        const int64_t core = static_cast<int64_t>(LogicalCoreIndex());
        if (core < 12) {
            MxMatmulStripes<kTokens, kHidden, kQLora, 64, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wqa, workspace + kWsXScale, wqaScale, workspace + kWsQa, core, 16);
        } else if (core < 20) {
            // N32 stripe indices 24..31 exactly cover columns 768..1023.
            MxMatmulStripes<kTokens, kHidden, kQLora, 32, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wqa, workspace + kWsXScale, wqaScale, workspace + kWsQa, 24 + core - 12, 32);
        } else {
            MxMatmulStripes<kTokens, kHidden, kHeadDim, 64, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wkv, workspace + kWsXScale, wkvScale, workspace + kWsKv, core - 20, 8);
        }
    }
}

/**
 * P14b keeps the critical WqA branch exactly as P5b and changes only Wkv from
 * eight N64 stripes to four N128 stripes.  Prior traces show WqA retires after
 * Wkv, so this tests whether four fewer FIX operations and less MTE2 contention
 * fit inside the existing WqA critical path.
 */
__aicore__ inline void FrontMatmulP14bStage(GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                            GM_ADDR workspace)
{
    if ASCEND_IS_AIC {
        const int64_t core = static_cast<int64_t>(LogicalCoreIndex());
        if (core < 16) {
            MxMatmulStripes<kTokens, kHidden, kQLora, 64, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wqa, workspace + kWsXScale, wqaScale, workspace + kWsQa, core, 16);
        } else if (core < 20) {
            MxMatmulStripes<kTokens, kHidden, kHeadDim, 128, 1024, 1024, 256, 2, true>(
                workspace + kWsXq, wkv, workspace + kWsXScale, wkvScale, workspace + kWsKv, core - 16, 4);
        }
    }
}

/**
 * P14c balances Wkv inside the measured WqA tail: four N96 tiles plus two N64
 * tiles cover all 512 columns with six AICs.  WqA remains exactly P5b.
 */
__aicore__ inline void FrontMatmulP14cStage(GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                            GM_ADDR workspace)
{
    if ASCEND_IS_AIC {
        const int64_t core = static_cast<int64_t>(LogicalCoreIndex());
        if (core < 16) {
            MxMatmulStripes<kTokens, kHidden, kQLora, 64, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wqa, workspace + kWsXScale, wqaScale, workspace + kWsQa, core, 16);
        } else if (core < 20) {
            MxMatmulStripes<kTokens, kHidden, kHeadDim, 96, 1024, 1024, 256, 2, true>(
                workspace + kWsXq, wkv, workspace + kWsXScale, wkvScale, workspace + kWsKv, core - 16, 6);
        } else if (core < 22) {
            // N64 stripe indices 6 and 7 cover columns [384, 512).
            MxMatmulStripes<kTokens, kHidden, kHeadDim, 64, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wkv, workspace + kWsXScale, wkvScale, workspace + kWsKv, 6 + core - 20, 8);
        }
    }
}

/**
 * P14d uses all 28 AICs without P14a's inefficient N32 tail.  WqA uses
 * sixteen N48 tiles for columns [0,768) and four N64 tiles for [768,1024);
 * Wkv remains the accepted P5b 8xN64 schedule.
 */
__aicore__ inline void FrontMatmulP14dStage(GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                            GM_ADDR workspace)
{
    if ASCEND_IS_AIC {
        const int64_t core = static_cast<int64_t>(LogicalCoreIndex());
        if (core < 16) {
            MxMatmulStripes<kTokens, kHidden, kQLora, 48, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wqa, workspace + kWsXScale, wqaScale, workspace + kWsQa, core, 22);
        } else if (core < 20) {
            // N64 stripe indices 12..15 exactly cover columns [768,1024).
            MxMatmulStripes<kTokens, kHidden, kQLora, 64, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wqa, workspace + kWsXScale, wqaScale, workspace + kWsQa, 12 + core - 16, 16);
        } else {
            MxMatmulStripes<kTokens, kHidden, kHeadDim, 64, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wkv, workspace + kWsXScale, wkvScale, workspace + kWsKv, core - 20, 8);
        }
    }
}

/** P14e changes only P14a's eight N32 tiles from BaseK512 to BaseK1024. */
__aicore__ inline void FrontMatmulP14eStage(GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                            GM_ADDR workspace)
{
    if ASCEND_IS_AIC {
        const int64_t core = static_cast<int64_t>(LogicalCoreIndex());
        if (core < 12) {
            MxMatmulStripes<kTokens, kHidden, kQLora, 64, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wqa, workspace + kWsXScale, wqaScale, workspace + kWsQa, core, 16);
        } else if (core < 20) {
            MxMatmulStripes<kTokens, kHidden, kQLora, 32, 1024, 1024, 1024, 2, true>(
                workspace + kWsXq, wqa, workspace + kWsXScale, wqaScale, workspace + kWsQa, 24 + core - 12, 32);
        } else {
            MxMatmulStripes<kTokens, kHidden, kHeadDim, 64, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wkv, workspace + kWsXScale, wkvScale, workspace + kWsKv, core - 20, 8);
        }
    }
}

/**
 * P7 single-variable S2 schedule: keep 24 AIC tasks but replace 64-column N
 * stripes with 128-column stripes split into two contiguous K halves.
 */
__aicore__ inline void FrontMatmulSplitK2Stage(GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                               GM_ADDR workspace)
{
    constexpr int64_t kQaStripes = kQLora / 128;
    constexpr int64_t kKvStripes = kHeadDim / 128;
    constexpr int64_t kQaTasks = kQaStripes * 2;
    constexpr int64_t kKvTasks = kKvStripes * 2;
    const int64_t core = static_cast<int64_t>(LogicalCoreIndex());

    if ASCEND_IS_AIC {
        if (core < kQaTasks) {
            PhaseBMx::RunMxMatmulIdentityNzSplitK2AicTask<kHidden, kQLora>(
                workspace + kWsXq, wqa, workspace + kWsXScale, wqaScale, workspace + kWsS2SplitWqa, core);
        } else if (core < kQaTasks + kKvTasks) {
            PhaseBMx::RunMxMatmulIdentityNzSplitK2AicTask<kHidden, kHeadDim>(
                workspace + kWsXq, wkv, workspace + kWsXScale, wkvScale, workspace + kWsS2SplitWkv, core - kQaTasks);
        }
    }

    // The deterministic AIV merge cannot start until both K halves of every
    // stripe have completed their FP32 FIX write.
    AscendC::SyncAll<false>();

    if ASCEND_IS_AIV {
        if (core < kQaStripes) {
            PhaseBMx::MergeMxMatmulIdentityNzSplitK2AivStripe<kQLora>(workspace + kWsS2SplitWqa, workspace + kWsQa,
                                                                      core);
        } else if (core < kQaStripes + kKvStripes) {
            PhaseBMx::MergeMxMatmulIdentityNzSplitK2AivStripe<kHeadDim>(workspace + kWsS2SplitWkv, workspace + kWsKv,
                                                                        core - kQaStripes);
        }
    }
}

/** P8a0 control: only Wkv changes from direct BF16 GM FIX to L0C->UB->BF16 GM. */
__aicore__ inline void FrontMatmulWkvUbGmStage(GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                               GM_ADDR workspace)
{
    constexpr int64_t kQaStripes = kQLora / 64;
    constexpr int64_t kKvStripes = kHeadDim / 64;
    const int64_t core = static_cast<int64_t>(LogicalCoreIndex());

    if (core < kQaStripes) {
        if ASCEND_IS_AIC {
            MxMatmulStripes<kTokens, kHidden, kQLora, 64, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wqa, workspace + kWsXScale, wqaScale, workspace + kWsQa, core, kQaStripes);
        }
    } else if (core < kQaStripes + kKvStripes) {
        PhaseBMx::RunMxNzL0cToUbTile<kTokens, kHidden, kHeadDim, 64, 1024, 512, true>(
            workspace + kWsXq, wkv, workspace + kWsXScale, wkvScale, workspace + kWsKv, core - kQaStripes);
    }
}

__aicore__ inline void WkvPublishRmsPartial(GM_ADDR workspace, uint32_t tile)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t kRowsPerAiv = kTokens / 2;
        constexpr uint32_t kTileN = 64;
        const uint32_t firstToken = AscendC::GetSubBlockIdx() * kRowsPerAiv;
        AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, PhaseBMx::kWqbPersistentBf16Offset,
                                                    kRowsPerAiv * kTileN};
        AscendC::LocalTensor<float> partialLocal{AscendC::TPosition::VECOUT, kUbWkvPartial, 16};
        AscendC::GlobalTensor<float> partialGm;
        partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + kWsWkvRmsSlots));

        asc_vf_call<WkvRmsPartialVf>(reinterpret_cast<__ubuf__ float*>(partialLocal.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        for (uint32_t row = 0; row < kRowsPerAiv; ++row) {
            const uint32_t token = firstToken + row;
            AscendC::DataCopy(partialGm[(token * 8 + tile) * 8], partialLocal[row * 8], 8);
        }
        AscendC::PipeBarrier<PIPE_MTE3>();
    }
}

__aicore__ inline void WkvApplyAndWriteCacheTile(GM_ADDR workspace, GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin,
                                                 GM_ADDR slotMapping, GM_ADDR kvCache, uint32_t tile)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t kRowsPerAiv = kTokens / 2;
        constexpr uint32_t kTileN = 64;
        const uint32_t firstToken = AscendC::GetSubBlockIdx() * kRowsPerAiv;

        AscendC::GlobalTensor<float> partialGm;
        AscendC::GlobalTensor<uint8_t> scaleSlotGm;
        AscendC::GlobalTensor<bfloat16_t> ropeSlotGm;
        AscendC::GlobalTensor<bfloat16_t> gammaGm;
        AscendC::GlobalTensor<float> cosGm;
        AscendC::GlobalTensor<float> sinGm;
        AscendC::GlobalTensor<int32_t> slotGm;
        AscendC::GlobalTensor<uint8_t> cacheGm;
        partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + kWsWkvRmsSlots));
        scaleSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(workspace + kWsWkvScaleSlots));
        ropeSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + kWsWkvRopeSlots));
        gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kvGamma));
        cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
        sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin));
        slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotMapping));
        cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(kvCache));

        AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, PhaseBMx::kWqbPersistentBf16Offset,
                                                    kRowsPerAiv * kTileN};
        AscendC::LocalTensor<bfloat16_t> normLocal{AscendC::TPosition::VECOUT, kUbA, kRowsPerAiv * kTileN};
        AscendC::LocalTensor<bfloat16_t> gammaLocal{AscendC::TPosition::VECIN, kUbGamma, kTileN};
        AscendC::LocalTensor<float> allPartialsLocal{AscendC::TPosition::VECIN, kUbWkvAllPartials, kRowsPerAiv * 8 * 8};
        AscendC::LocalTensor<float> invLocal{AscendC::TPosition::VECCALC, kUbWkvInv, kRowsPerAiv * 8};
        AscendC::LocalTensor<float> cosLocal{AscendC::TPosition::VECIN, kUbCos, kRopeDim};
        AscendC::LocalTensor<float> sinLocal{AscendC::TPosition::VECIN, kUbSin, kRopeDim};
        AscendC::LocalTensor<uint8_t> payloadLocal{AscendC::TPosition::VECOUT, kUbWkvPayload, kTileN};
        AscendC::LocalTensor<uint8_t> scaleLocal{AscendC::TPosition::VECOUT, kUbWkvScale, 32};

        AscendC::DataCopy(gammaLocal, gammaGm[tile * kTileN], kTileN);
        for (uint32_t row = 0; row < kRowsPerAiv; ++row) {
            const uint32_t token = firstToken + row;
            for (uint32_t sourceTile = 0; sourceTile < 8; ++sourceTile) {
                AscendC::DataCopy(allPartialsLocal[row * 64 + sourceTile * 8], partialGm[(token * 8 + sourceTile) * 8],
                                  8);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        asc_vf_call<WkvRmsMergeVf>(reinterpret_cast<__ubuf__ float*>(invLocal.GetPhyAddr()),
                                   reinterpret_cast<__ubuf__ float*>(allPartialsLocal.GetPhyAddr()));
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < kRowsPerAiv; ++row) {
            asc_vf_call<RmsApplyVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal[row * kTileN].GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal[row * kTileN].GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ bfloat16_t*>(gammaLocal.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ float*>(invLocal[row * 8].GetPhyAddr()), 1);
        }
        AscendC::PipeBarrier<PIPE_V>();

        if (tile < kCacheScaleGroups) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
        }
        for (uint32_t row = 0; row < kRowsPerAiv; ++row) {
            const uint32_t token = firstToken + row;
            const int32_t slot = slotGm.GetValue(token);
            auto rowNorm = normLocal[row * kTileN];
            if (tile < kCacheScaleGroups) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
                asc_vf_call<PackMxFp8CacheGroupVf>(reinterpret_cast<__ubuf__ uint8_t*>(payloadLocal.GetPhyAddr()),
                                                   reinterpret_cast<__ubuf__ uint8_t*>(scaleLocal.GetPhyAddr()),
                                                   reinterpret_cast<__ubuf__ bfloat16_t*>(rowNorm.GetPhyAddr()));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                if (slot >= 0) {
                    const uint64_t cacheBase = static_cast<uint64_t>(slot) * kCacheRowBytes;
                    AscendC::DataCopy(cacheGm[cacheBase + kCacheRopeBytes + tile * kTileN], payloadLocal, kTileN);
                    AscendC::DataCopy(scaleSlotGm[(token * kCacheScaleGroups + tile) * 32], scaleLocal, 32);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3);
                AscendC::DataCopy(cosLocal, cosGm[token * kRopeDim], kRopeDim);
                AscendC::DataCopy(sinLocal, sinGm[token * kRopeDim], kRopeDim);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
                asc_vf_call<RopeInterleaveVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(rowNorm.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ float*>(cosLocal.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ float*>(sinLocal.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ bfloat16_t*>(rowNorm.GetPhyAddr()));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(ropeSlotGm[token * kRopeDim], rowNorm, kRopeDim);
                AscendC::PipeBarrier<PIPE_MTE3>();
            }
        }
        if (tile < kCacheScaleGroups) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3);
        }
    }
}

/** Write RoPE only after payload writers sharing its 256-byte line finish. */
__aicore__ inline void WkvWriteRopeTile(GM_ADDR workspace, GM_ADDR slotMapping, GM_ADDR kvCache)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t kRowsPerAiv = kTokens / 2;
        const uint32_t firstToken = AscendC::GetSubBlockIdx() * kRowsPerAiv;
        AscendC::GlobalTensor<int32_t> slotGm;
        AscendC::GlobalTensor<bfloat16_t> ropeSlotGm;
        AscendC::GlobalTensor<bfloat16_t> cacheRopeGm;
        slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotMapping));
        ropeSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + kWsWkvRopeSlots));
        cacheRopeGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kvCache));
        AscendC::LocalTensor<bfloat16_t> ropeLocal{AscendC::TPosition::VECIN, kUbWkvRopeStage, kRowsPerAiv * kRopeDim};

        AscendC::DataCopy(ropeLocal, ropeSlotGm[firstToken * kRopeDim], kRowsPerAiv * kRopeDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(2);
        for (uint32_t row = 0; row < kRowsPerAiv; ++row) {
            const uint32_t token = firstToken + row;
            const int32_t slot = slotGm.GetValue(token);
            if (slot >= 0) {
                AscendC::DataCopy(cacheRopeGm[static_cast<uint64_t>(slot) * kCacheRowBytes / 2],
                                  ropeLocal[row * kRopeDim], kRopeDim);
            }
        }
        AscendC::PipeBarrier<PIPE_MTE3>();
    }
}

__aicore__ inline void WkvGatherScaleTail(GM_ADDR workspace, GM_ADDR slotMapping, GM_ADDR kvCache)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t kRowsPerAiv = kTokens / 2;
        const uint32_t firstToken = AscendC::GetSubBlockIdx() * kRowsPerAiv;
        AscendC::GlobalTensor<uint8_t> scaleSlotGm;
        AscendC::GlobalTensor<int32_t> slotGm;
        AscendC::GlobalTensor<uint8_t> cacheGm;
        scaleSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(workspace + kWsWkvScaleSlots));
        slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotMapping));
        cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(kvCache));
        AscendC::LocalTensor<uint8_t> scaleInputsLocal{AscendC::TPosition::VECIN, kUbWkvScaleInputs,
                                                       kCacheScaleGroups * 32};
        AscendC::LocalTensor<uint8_t> tailLocal{AscendC::TPosition::VECOUT, kUbWkvCacheTail, kCacheScaleTailBytes};

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
        for (uint32_t row = 0; row < kRowsPerAiv; ++row) {
            const uint32_t token = firstToken + row;
            const int32_t slot = slotGm.GetValue(token);
            if (slot < 0)
                continue;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3);
            for (uint32_t group = 0; group < kCacheScaleGroups; ++group) {
                AscendC::DataCopy(scaleInputsLocal[group * 32], scaleSlotGm[(token * kCacheScaleGroups + group) * 32],
                                  32);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            asc_vf_call<GatherWkvScaleSlotsVf>(reinterpret_cast<__ubuf__ uint8_t*>(tailLocal.GetPhyAddr()),
                                               reinterpret_cast<__ubuf__ uint8_t*>(scaleInputsLocal.GetPhyAddr()));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(cacheGm[static_cast<uint64_t>(slot) * kCacheRowBytes + kCacheScaleOffset], tailLocal,
                              kCacheScaleTailBytes);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3);
    }
}

/** P8a1: Wkv stays in paired AIV UB and directly produces the KV cache. */
__aicore__ inline void FrontMatmulWkvDirectStage(GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                                 GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin, GM_ADDR slotMapping,
                                                 GM_ADDR kvCache, GM_ADDR workspace)
{
    constexpr int64_t kQaStripes = kQLora / 64;
    constexpr int64_t kKvStripes = kHeadDim / 64;
    const int64_t core = static_cast<int64_t>(LogicalCoreIndex());
    if (core < kQaStripes) {
        if ASCEND_IS_AIC {
            MxMatmulStripes<kTokens, kHidden, kQLora, 64, 1024, 1024, 512, 2, true>(
                workspace + kWsXq, wqa, workspace + kWsXScale, wqaScale, workspace + kWsQa, core, kQaStripes);
        }
    } else if (core < kQaStripes + kKvStripes) {
        const uint32_t tile = static_cast<uint32_t>(core - kQaStripes);
        PhaseBMx::RunMxNzL0cToUbTile<kTokens, kHidden, kHeadDim, 64, 1024, 512, false>(
            workspace + kWsXq, wkv, workspace + kWsXScale, wkvScale, workspace + kWsKv, tile);
        WkvPublishRmsPartial(workspace, tile);
    }

    AscendC::SyncAll<false>();
    if (core >= kQaStripes && core < kQaStripes + kKvStripes) {
        WkvApplyAndWriteCacheTile(workspace, kvGamma, cos, sin, slotMapping, kvCache,
                                  static_cast<uint32_t>(core - kQaStripes));
    }
    AscendC::SyncAll<false>();
    if (core == kQaStripes + kKvStripes - 1) {
        WkvWriteRopeTile(workspace, slotMapping, kvCache);
    }
    if (core == kQaStripes) {
        WkvGatherScaleTail(workspace, slotMapping, kvCache);
    }
}

// ---------------------------------------------------------------------------
// S3: qr path (AIV 0..3) and KV cache path (AIV 4..7)
// ---------------------------------------------------------------------------

/** qr[t] = MX-quantize(RmsNorm(qa[t], gamma)); one AIV per token. */
__aicore__ inline void QrStage(GM_ADDR workspace, GM_ADDR qGamma, GM_ADDR qr, GM_ADDR qrScale, uint32_t token)
{
    constexpr uint32_t kGroups = kQLora / kMxGroup; // 32

    AscendC::GlobalTensor<bfloat16_t> qaGm;
    AscendC::GlobalTensor<bfloat16_t> gammaGm;
    AscendC::GlobalTensor<QuantFp8> qrGm;
    AscendC::GlobalTensor<uint8_t> scaleGm;
    qaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + kWsQa));
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qGamma));
    qrGm.SetGlobalBuffer(reinterpret_cast<__gm__ QuantFp8*>(qr));
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(qrScale));

    AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, kUbA, kQLora};
    AscendC::LocalTensor<bfloat16_t> gammaLocal{AscendC::TPosition::VECIN, kUbGamma, kQLora};
    AscendC::LocalTensor<bfloat16_t> normLocal{AscendC::TPosition::VECCALC, kUbB, kQLora};
    AscendC::LocalTensor<float> statsLocal{AscendC::TPosition::VECCALC, kUbStats, 8};
    AscendC::LocalTensor<QuantFp8> quantLocal{AscendC::TPosition::VECOUT, kUbOut, kQLora};
    AscendC::LocalTensor<uint8_t> scaleLocal{AscendC::TPosition::VECOUT, kUbScale, 64};

    AscendC::DataCopy(inputLocal, qaGm[token * kQLora], kQLora);
    AscendC::DataCopy(gammaLocal, gammaGm, kQLora);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    asc_vf_call<RmsStatsVf>(reinterpret_cast<__ubuf__ float*>(statsLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()), kQLora / kFp32Lanes,
                            1.0f / static_cast<float>(kQLora));
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<RmsApplyVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(gammaLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ float*>(statsLocal.GetPhyAddr()), kQLora / kFp32Lanes);
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<Mx::MxDynamicQuantVf>(reinterpret_cast<__ubuf__ QuantFp8*>(quantLocal.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ uint8_t*>(scaleLocal.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()), kGroups);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(qrGm[token * kQLora], quantLocal, kQLora);
    AscendC::DataCopyExtParams scaleCopy{1, kGroups, 0, 0, 0};
    AscendC::DataCopyPad(scaleGm[token * kGroups], scaleLocal, scaleCopy);
    AscendC::PipeBarrier<PIPE_MTE3>();
}

/** RmsNorm -> partial RoPE -> 608B pack -> kv_cache[slot]; one AIV per token. */
template <bool UsePackReciprocal = false, bool Trace = false, bool ClearOnlyPackPadding = false,
          bool SkipPackClamp = false, bool FuseApplyRopePack = false>
__aicore__ inline void KvStage(GM_ADDR workspace, GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin, GM_ADDR slotMapping,
                               GM_ADDR kvCache, uint32_t token)
{
    __ubuf__ uint64_t* traceLocal = reinterpret_cast<__ubuf__ uint64_t*>(kUbKvTrace);
    RecordKvPoint<Trace>(traceLocal, 0);

    AscendC::GlobalTensor<bfloat16_t> kvGm;
    AscendC::GlobalTensor<bfloat16_t> gammaGm;
    AscendC::GlobalTensor<float> cosGm;
    AscendC::GlobalTensor<float> sinGm;
    AscendC::GlobalTensor<int32_t> slotGm;
    AscendC::GlobalTensor<uint8_t> cacheGm;
    kvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + kWsKv));
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kvGamma));
    cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
    sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin));
    slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotMapping));
    cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(kvCache));

    AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, kUbA, kHeadDim};
    AscendC::LocalTensor<bfloat16_t> gammaLocal{AscendC::TPosition::VECIN, kUbGamma, kHeadDim};
    AscendC::LocalTensor<float> cosLocal{AscendC::TPosition::VECIN, kUbCos, kRopeDim};
    AscendC::LocalTensor<float> sinLocal{AscendC::TPosition::VECIN, kUbSin, kRopeDim};
    AscendC::LocalTensor<bfloat16_t> normLocal{AscendC::TPosition::VECCALC, kUbB, kHeadDim};
    AscendC::LocalTensor<float> statsLocal{AscendC::TPosition::VECCALC, kUbStats, 8};
    AscendC::LocalTensor<uint8_t> cacheLocal{AscendC::TPosition::VECOUT, kUbCache, kCacheRowBytes};

    AscendC::DataCopy(inputLocal, kvGm[token * kHeadDim], kHeadDim);
    AscendC::DataCopy(gammaLocal, gammaGm, kHeadDim);
    AscendC::DataCopy(cosLocal, cosGm[token * kRopeDim], kRopeDim);
    AscendC::DataCopy(sinLocal, sinGm[token * kRopeDim], kRopeDim);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    RecordKvPoint<Trace>(traceLocal, 1);
    asc_vf_call<RmsStatsVf>(reinterpret_cast<__ubuf__ float*>(statsLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()), kHeadDim / kFp32Lanes,
                            1.0f / static_cast<float>(kHeadDim));
    AscendC::PipeBarrier<PIPE_V>();
    RecordKvPoint<Trace>(traceLocal, 2);
    if constexpr (!FuseApplyRopePack) {
        asc_vf_call<RmsApplyVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ bfloat16_t*>(gammaLocal.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ float*>(statsLocal.GetPhyAddr()), kHeadDim / kFp32Lanes);
        AscendC::PipeBarrier<PIPE_V>();
        RecordKvPoint<Trace>(traceLocal, 3);
        // In-place on the [448,512) tail: the source is fully register-buffered
        // before the first store.
        asc_vf_call<RopeInterleaveVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()) + kNopeDim,
                                      reinterpret_cast<__ubuf__ float*>(cosLocal.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ float*>(sinLocal.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()) + kNopeDim);
        AscendC::PipeBarrier<PIPE_V>();
        RecordKvPoint<Trace>(traceLocal, 4);
    } else {
        static_assert(!UsePackReciprocal && !ClearOnlyPackPadding && !SkipPackClamp,
                      "P30 fuses exactly the accepted P21a KV arithmetic");
        asc_vf_call<KvApplyRopePackFusedVf>(reinterpret_cast<__ubuf__ uint8_t*>(cacheLocal.GetPhyAddr()),
                                            reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()),
                                            reinterpret_cast<__ubuf__ bfloat16_t*>(gammaLocal.GetPhyAddr()),
                                            reinterpret_cast<__ubuf__ float*>(statsLocal.GetPhyAddr()),
                                            reinterpret_cast<__ubuf__ float*>(cosLocal.GetPhyAddr()),
                                            reinterpret_cast<__ubuf__ float*>(sinLocal.GetPhyAddr()));
        RecordKvPoint<Trace>(traceLocal, 3);
        RecordKvPoint<Trace>(traceLocal, 4);
    }

    const int32_t slot = slotGm.GetValue(token);
    if (slot >= 0) {
        if constexpr (FuseApplyRopePack) {
            // cacheLocal was produced by the fused Vector program above.
        } else if constexpr (UsePackReciprocal) {
            asc_vf_call<PackMxFp8CacheReciprocalVf>(reinterpret_cast<__ubuf__ uint8_t*>(cacheLocal.GetPhyAddr()),
                                                    reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()));
        } else if constexpr (ClearOnlyPackPadding) {
            asc_vf_call<PackMxFp8CacheTailClearVf>(reinterpret_cast<__ubuf__ uint8_t*>(cacheLocal.GetPhyAddr()),
                                                   reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()));
        } else if constexpr (SkipPackClamp) {
            asc_vf_call<PackMxFp8CacheNoClampVf>(reinterpret_cast<__ubuf__ uint8_t*>(cacheLocal.GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()));
        } else {
            asc_vf_call<PackMxFp8CacheVf>(reinterpret_cast<__ubuf__ uint8_t*>(cacheLocal.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()));
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        RecordKvPoint<Trace>(traceLocal, 5);
        AscendC::DataCopy(cacheGm[static_cast<uint64_t>(slot) * kCacheRowBytes], cacheLocal, kCacheRowBytes);
        AscendC::PipeBarrier<PIPE_MTE3>();
        RecordKvPoint<Trace>(traceLocal, 6);
    }
    FlushKvTrace<Trace>(workspace, token, traceLocal);
}

template <bool RunQr, bool RunKv, bool UseKvPackReciprocal = false, bool Trace = false,
          bool ClearOnlyKvPackPadding = false, bool SkipKvPackClamp = false, bool FuseKvPost = false,
          bool PublishQrCompletion = false>
__aicore__ inline void MidVectorStage(GM_ADDR workspace, GM_ADDR qGamma, GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin,
                                      GM_ADDR slotMapping, GM_ADDR qr, GM_ADDR qrScale, GM_ADDR kvCache)
{
    if ASCEND_IS_AIV {
        const uint32_t vc = VectorCoreIndex();
        if constexpr (RunQr) {
            if (vc < kTokens) {
                QrStage(workspace, qGamma, qr, qrScale, vc);
                PublishQReady<PublishQrCompletion>(workspace);
            }
        }
        if constexpr (RunKv) {
            if (vc >= kTokens && vc < 2 * kTokens) {
                KvStage<UseKvPackReciprocal, Trace, ClearOnlyKvPackPadding, SkipKvPackClamp, FuseKvPost>(
                    workspace, kvGamma, cos, sin, slotMapping, kvCache, vc - kTokens);
            }
        }
    }
}

/**
 * P26 phase A: keep the original full-row RMSNorm order, apply RoPE to the
 * 64-element tail, then overwrite the no-longer-needed raw Wkv row in GM.
 * Four AIVs still own one token each; only the later cache packing is split.
 */
__aicore__ inline void KvNormalizeToWorkspaceStage(GM_ADDR workspace, GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin,
                                                   uint32_t token)
{
    AscendC::GlobalTensor<bfloat16_t> kvGm;
    AscendC::GlobalTensor<bfloat16_t> gammaGm;
    AscendC::GlobalTensor<float> cosGm;
    AscendC::GlobalTensor<float> sinGm;
    kvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + kWsKv));
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kvGamma));
    cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
    sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin));

    AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, kUbA, kHeadDim};
    AscendC::LocalTensor<bfloat16_t> gammaLocal{AscendC::TPosition::VECIN, kUbGamma, kHeadDim};
    AscendC::LocalTensor<float> cosLocal{AscendC::TPosition::VECIN, kUbCos, kRopeDim};
    AscendC::LocalTensor<float> sinLocal{AscendC::TPosition::VECIN, kUbSin, kRopeDim};
    AscendC::LocalTensor<bfloat16_t> normLocal{AscendC::TPosition::VECCALC, kUbB, kHeadDim};
    AscendC::LocalTensor<float> statsLocal{AscendC::TPosition::VECCALC, kUbStats, 8};

    AscendC::DataCopy(inputLocal, kvGm[token * kHeadDim], kHeadDim);
    AscendC::DataCopy(gammaLocal, gammaGm, kHeadDim);
    AscendC::DataCopy(cosLocal, cosGm[token * kRopeDim], kRopeDim);
    AscendC::DataCopy(sinLocal, sinGm[token * kRopeDim], kRopeDim);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    asc_vf_call<RmsStatsVf>(reinterpret_cast<__ubuf__ float*>(statsLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()), kHeadDim / kFp32Lanes,
                            1.0f / static_cast<float>(kHeadDim));
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<RmsApplyVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(gammaLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ float*>(statsLocal.GetPhyAddr()), kHeadDim / kFp32Lanes);
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<RopeInterleaveVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()) + kNopeDim,
                                  reinterpret_cast<__ubuf__ float*>(cosLocal.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ float*>(sinLocal.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()) + kNopeDim);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(kvGm[token * kHeadDim], normLocal, kHeadDim);
    AscendC::PipeBarrier<PIPE_MTE3>();
}

/** P26 phase B: one of the 28 AIVs quantizes one token x 64-element group. */
__aicore__ inline void KvPackGroupTask(GM_ADDR workspace, GM_ADDR slotMapping, GM_ADDR kvCache, uint32_t task)
{
    const uint32_t token = task / kCacheScaleGroups;
    const uint32_t group = task % kCacheScaleGroups;

    AscendC::GlobalTensor<bfloat16_t> normalizedGm;
    AscendC::GlobalTensor<uint8_t> scaleSlotGm;
    AscendC::GlobalTensor<int32_t> slotGm;
    AscendC::GlobalTensor<uint8_t> cacheGm;
    normalizedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + kWsKv));
    scaleSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(workspace + kWsWkvScaleSlots));
    slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotMapping));
    cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(kvCache));

    AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, kUbA, kFp32Lanes};
    AscendC::LocalTensor<uint8_t> payloadLocal{AscendC::TPosition::VECOUT, kUbWkvPayload, kFp32Lanes};
    AscendC::LocalTensor<uint8_t> scaleLocal{AscendC::TPosition::VECOUT, kUbWkvScale, 32};

    AscendC::DataCopy(inputLocal, normalizedGm[token * kHeadDim + group * kFp32Lanes], kFp32Lanes);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    asc_vf_call<PackMxFp8CacheGroupVf>(reinterpret_cast<__ubuf__ uint8_t*>(payloadLocal.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ uint8_t*>(scaleLocal.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

    const int32_t slot = slotGm.GetValue(token);
    if (slot >= 0) {
        const uint64_t cacheBase = static_cast<uint64_t>(slot) * kCacheRowBytes;
        AscendC::DataCopy(cacheGm[cacheBase + kCacheRopeBytes + group * kFp32Lanes], payloadLocal, kFp32Lanes);
        AscendC::DataCopy(scaleSlotGm[(token * kCacheScaleGroups + group) * 32], scaleLocal, 32);
        AscendC::PipeBarrier<PIPE_MTE3>();
    }
}

/** P26 phase C: write one token's RoPE bytes after all payload writers finish. */
__aicore__ inline void KvWriteRopeTask(GM_ADDR workspace, GM_ADDR slotMapping, GM_ADDR kvCache, uint32_t token)
{
    AscendC::GlobalTensor<bfloat16_t> normalizedGm;
    AscendC::GlobalTensor<int32_t> slotGm;
    AscendC::GlobalTensor<bfloat16_t> cacheGm;
    normalizedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + kWsKv));
    slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotMapping));
    cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kvCache));
    AscendC::LocalTensor<bfloat16_t> ropeLocal{AscendC::TPosition::VECIN, kUbWkvRopeStage, kRopeDim};

    AscendC::DataCopy(ropeLocal, normalizedGm[token * kHeadDim + kNopeDim], kRopeDim);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
    const int32_t slot = slotGm.GetValue(token);
    if (slot >= 0) {
        AscendC::DataCopy(cacheGm[static_cast<uint64_t>(slot) * kCacheRowBytes / 2], ropeLocal, kRopeDim);
        AscendC::PipeBarrier<PIPE_MTE3>();
    }
}

/** P26 phase C: gather seven isolated scale bytes and write the 64-byte tail. */
__aicore__ inline void KvGatherTailTask(GM_ADDR workspace, GM_ADDR slotMapping, GM_ADDR kvCache, uint32_t token)
{
    AscendC::GlobalTensor<uint8_t> scaleSlotGm;
    AscendC::GlobalTensor<int32_t> slotGm;
    AscendC::GlobalTensor<uint8_t> cacheGm;
    scaleSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(workspace + kWsWkvScaleSlots));
    slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotMapping));
    cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(kvCache));
    AscendC::LocalTensor<uint8_t> scaleInputsLocal{AscendC::TPosition::VECIN, kUbWkvScaleInputs,
                                                   kCacheScaleGroups * 32};
    AscendC::LocalTensor<uint8_t> tailLocal{AscendC::TPosition::VECOUT, kUbWkvCacheTail, kCacheScaleTailBytes};

    const int32_t slot = slotGm.GetValue(token);
    if (slot < 0)
        return;
    for (uint32_t group = 0; group < kCacheScaleGroups; ++group) {
        AscendC::DataCopy(scaleInputsLocal[group * 32], scaleSlotGm[(token * kCacheScaleGroups + group) * 32], 32);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    asc_vf_call<GatherWkvScaleSlotsVf>(reinterpret_cast<__ubuf__ uint8_t*>(tailLocal.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ uint8_t*>(scaleInputsLocal.GetPhyAddr()));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(cacheGm[static_cast<uint64_t>(slot) * kCacheRowBytes + kCacheScaleOffset], tailLocal,
                      kCacheScaleTailBytes);
    AscendC::PipeBarrier<PIPE_MTE3>();
}

template <bool PublishQrCompletion = false>
__aicore__ inline void MidVectorSplitKvNormalizeStage(GM_ADDR workspace, GM_ADDR qGamma, GM_ADDR kvGamma, GM_ADDR cos,
                                                      GM_ADDR sin, GM_ADDR qr, GM_ADDR qrScale)
{
    if ASCEND_IS_AIV {
        const uint32_t vc = VectorCoreIndex();
        if (vc < kTokens) {
            QrStage(workspace, qGamma, qr, qrScale, vc);
            PublishQReady<PublishQrCompletion>(workspace);
        } else if (vc < 2 * kTokens) {
            KvNormalizeToWorkspaceStage(workspace, kvGamma, cos, sin, vc - kTokens);
        }
    }
}

__aicore__ inline void MidVectorSplitKvPackStage(GM_ADDR workspace, GM_ADDR slotMapping, GM_ADDR kvCache)
{
    if ASCEND_IS_AIV {
        const uint32_t vc = VectorCoreIndex();
        if (vc < kTokens * kCacheScaleGroups) {
            KvPackGroupTask(workspace, slotMapping, kvCache, vc);
        }
    }
}

__aicore__ inline void MidVectorSplitKvFinalizeStage(GM_ADDR workspace, GM_ADDR slotMapping, GM_ADDR kvCache)
{
    if ASCEND_IS_AIV {
        const uint32_t vc = VectorCoreIndex();
        if (vc < kTokens) {
            KvGatherTailTask(workspace, slotMapping, kvCache, vc);
        } else if (vc < 2 * kTokens) {
            KvWriteRopeTask(workspace, slotMapping, kvCache, vc - kTokens);
        }
    }
}

/** P27 phase A: publish only one isolated 32-byte inverse-RMS slot per token. */
__aicore__ inline void KvPublishInvRmsStage(GM_ADDR workspace, uint32_t token)
{
    AscendC::GlobalTensor<bfloat16_t> kvGm;
    AscendC::GlobalTensor<float> invGm;
    kvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + kWsKv));
    invGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + kWsWkvRmsSlots));
    AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, kUbA, kHeadDim};
    AscendC::LocalTensor<float> statsLocal{AscendC::TPosition::VECCALC, kUbStats, 8};

    AscendC::DataCopy(inputLocal, kvGm[token * kHeadDim], kHeadDim);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    asc_vf_call<RmsStatsVf>(reinterpret_cast<__ubuf__ float*>(statsLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()), kHeadDim / kFp32Lanes,
                            1.0f / static_cast<float>(kHeadDim));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(invGm[token * 8], statsLocal, 8);
    AscendC::PipeBarrier<PIPE_MTE3>();
}

/** P27 phase B: normalize one raw BF16 group locally, then reuse P26's pack. */
__aicore__ inline void KvPackGroupFromRawTask(GM_ADDR workspace, GM_ADDR kvGamma, GM_ADDR slotMapping, GM_ADDR kvCache,
                                              uint32_t task)
{
    const uint32_t token = task / kCacheScaleGroups;
    const uint32_t group = task % kCacheScaleGroups;
    AscendC::GlobalTensor<bfloat16_t> rawGm;
    AscendC::GlobalTensor<bfloat16_t> gammaGm;
    AscendC::GlobalTensor<float> invGm;
    AscendC::GlobalTensor<uint8_t> scaleSlotGm;
    AscendC::GlobalTensor<int32_t> slotGm;
    AscendC::GlobalTensor<uint8_t> cacheGm;
    rawGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + kWsKv));
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kvGamma));
    invGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + kWsWkvRmsSlots));
    scaleSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(workspace + kWsWkvScaleSlots));
    slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotMapping));
    cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(kvCache));

    AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, kUbA, kFp32Lanes};
    AscendC::LocalTensor<bfloat16_t> gammaLocal{AscendC::TPosition::VECIN, kUbGamma, kFp32Lanes};
    AscendC::LocalTensor<float> invLocal{AscendC::TPosition::VECIN, kUbWkvInv, 8};
    AscendC::LocalTensor<bfloat16_t> normLocal{AscendC::TPosition::VECCALC, kUbB, kFp32Lanes};
    AscendC::LocalTensor<uint8_t> payloadLocal{AscendC::TPosition::VECOUT, kUbWkvPayload, kFp32Lanes};
    AscendC::LocalTensor<uint8_t> scaleLocal{AscendC::TPosition::VECOUT, kUbWkvScale, 32};

    const uint32_t groupOffset = group * kFp32Lanes;
    AscendC::DataCopy(inputLocal, rawGm[token * kHeadDim + groupOffset], kFp32Lanes);
    AscendC::DataCopy(gammaLocal, gammaGm[groupOffset], kFp32Lanes);
    AscendC::DataCopy(invLocal, invGm[token * 8], 8);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    asc_vf_call<RmsApplyVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(gammaLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ float*>(invLocal.GetPhyAddr()), 1);
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<PackMxFp8CacheGroupVf>(reinterpret_cast<__ubuf__ uint8_t*>(payloadLocal.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ uint8_t*>(scaleLocal.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

    const int32_t slot = slotGm.GetValue(token);
    if (slot >= 0) {
        const uint64_t cacheBase = static_cast<uint64_t>(slot) * kCacheRowBytes;
        AscendC::DataCopy(cacheGm[cacheBase + kCacheRopeBytes + groupOffset], payloadLocal, kFp32Lanes);
        AscendC::DataCopy(scaleSlotGm[(token * kCacheScaleGroups + group) * 32], scaleLocal, 32);
        AscendC::PipeBarrier<PIPE_MTE3>();
    }
}

/** P27 phase C: normalize and rotate the raw 64-element RoPE tail locally. */
__aicore__ inline void KvWriteRopeFromRawTask(GM_ADDR workspace, GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin,
                                              GM_ADDR slotMapping, GM_ADDR kvCache, uint32_t token)
{
    AscendC::GlobalTensor<bfloat16_t> rawGm;
    AscendC::GlobalTensor<bfloat16_t> gammaGm;
    AscendC::GlobalTensor<float> invGm;
    AscendC::GlobalTensor<float> cosGm;
    AscendC::GlobalTensor<float> sinGm;
    AscendC::GlobalTensor<int32_t> slotGm;
    AscendC::GlobalTensor<bfloat16_t> cacheGm;
    rawGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + kWsKv));
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kvGamma));
    invGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + kWsWkvRmsSlots));
    cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
    sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin));
    slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotMapping));
    cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kvCache));

    AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, kUbA, kRopeDim};
    AscendC::LocalTensor<bfloat16_t> gammaLocal{AscendC::TPosition::VECIN, kUbGamma, kRopeDim};
    AscendC::LocalTensor<float> invLocal{AscendC::TPosition::VECIN, kUbWkvInv, 8};
    AscendC::LocalTensor<float> cosLocal{AscendC::TPosition::VECIN, kUbCos, kRopeDim};
    AscendC::LocalTensor<float> sinLocal{AscendC::TPosition::VECIN, kUbSin, kRopeDim};
    AscendC::LocalTensor<bfloat16_t> normLocal{AscendC::TPosition::VECCALC, kUbB, kRopeDim};

    AscendC::DataCopy(inputLocal, rawGm[token * kHeadDim + kNopeDim], kRopeDim);
    AscendC::DataCopy(gammaLocal, gammaGm[kNopeDim], kRopeDim);
    AscendC::DataCopy(invLocal, invGm[token * 8], 8);
    AscendC::DataCopy(cosLocal, cosGm[token * kRopeDim], kRopeDim);
    AscendC::DataCopy(sinLocal, sinGm[token * kRopeDim], kRopeDim);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    asc_vf_call<RmsApplyVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(gammaLocal.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ float*>(invLocal.GetPhyAddr()), 1);
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<RopeInterleaveVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ float*>(cosLocal.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ float*>(sinLocal.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    const int32_t slot = slotGm.GetValue(token);
    if (slot >= 0) {
        AscendC::DataCopy(cacheGm[static_cast<uint64_t>(slot) * kCacheRowBytes / 2], normLocal, kRopeDim);
        AscendC::PipeBarrier<PIPE_MTE3>();
    }
}

__aicore__ inline void MidVectorSplitKvStatsStage(GM_ADDR workspace, GM_ADDR qGamma, GM_ADDR qr, GM_ADDR qrScale)
{
    if ASCEND_IS_AIV {
        const uint32_t vc = VectorCoreIndex();
        if (vc < kTokens) {
            QrStage(workspace, qGamma, qr, qrScale, vc);
        } else if (vc < 2 * kTokens) {
            KvPublishInvRmsStage(workspace, vc - kTokens);
        }
    }
}

__aicore__ inline void MidVectorSplitKvPackFromRawStage(GM_ADDR workspace, GM_ADDR kvGamma, GM_ADDR slotMapping,
                                                        GM_ADDR kvCache)
{
    if ASCEND_IS_AIV {
        const uint32_t vc = VectorCoreIndex();
        if (vc < kTokens * kCacheScaleGroups) {
            KvPackGroupFromRawTask(workspace, kvGamma, slotMapping, kvCache, vc);
        }
    }
}

__aicore__ inline void MidVectorSplitKvFinalizeFromRawStage(GM_ADDR workspace, GM_ADDR kvGamma, GM_ADDR cos,
                                                            GM_ADDR sin, GM_ADDR slotMapping, GM_ADDR kvCache)
{
    if ASCEND_IS_AIV {
        const uint32_t vc = VectorCoreIndex();
        if (vc < kTokens) {
            KvGatherTailTask(workspace, slotMapping, kvCache, vc);
        } else if (vc < 2 * kTokens) {
            KvWriteRopeFromRawTask(workspace, kvGamma, cos, sin, slotMapping, kvCache, vc - kTokens);
        }
    }
}

// ---------------------------------------------------------------------------
// S4: WqB, 32 stripes over 28 cores
// ---------------------------------------------------------------------------

/**
 * 8192 columns over 28 cores.  TileN decides the round structure, and because
 * every core walks its stripes serially the stage costs ceil(stripes/28)
 * rounds no matter how little work the last round has:
 *
 *   TileN=256   32 stripes -> 2 rounds, last round only 4/28 cores busy (57%)
 *   TileN=128   64         -> 3 rounds, last 8/28                       (76%)
 *   TileN=64   128         -> 5 rounds, last 16/28                      (91%)
 *
 * Measured on the TileN=256 build: cores 0-3 took 11.66 us for two stripes
 * while the other 24 finished their single stripe in 5.7 us and then idled.
 * The accepted v2_nz instead uses TileN=512: 16 complete 512-column heads,
 * one per active AIC, with no half-head split or second round.
 */
template <int64_t TileN, int64_t KL1 = kKL1, int64_t BaseK = kBaseK, bool WeightNz = false>
__aicore__ inline void QbMatmulStage(GM_ADDR qr, GM_ADDR qrScale, GM_ADDR wqb, GM_ADDR wqbScale, GM_ADDR workspace)
{
    if ASCEND_IS_AIC {
        const int64_t core = static_cast<int64_t>(LogicalCoreIndex());
        MxMatmulStripes<kTokens, kQLora, kQWidth, TileN, KL1, KL1, BaseK, 2, WeightNz>(
            qr, wqb, qrScale, wqbScale, workspace + kWsQb, core, kLogicalCores);
    }
}

/**
 * P15a changes only the WqB column-to-AIC mapping.  The first twelve heads
 * use two N256 stripes each and the final four heads use one N512 stripe each,
 * so all 28 AICs complete one stripe in a single round.  Every stripe still
 * writes BF16 to the original GM layout; no UB handoff or Q-post is involved.
 */
__aicore__ inline void QbMatmulP15aStage(GM_ADDR qr, GM_ADDR qrScale, GM_ADDR wqb, GM_ADDR wqbScale, GM_ADDR workspace)
{
    if ASCEND_IS_AIC {
        const int64_t core = static_cast<int64_t>(LogicalCoreIndex());
        if (core < 24) {
            MxMatmulStripes<kTokens, kQLora, kQWidth, 256, 256, 256, 128, 2, true>(qr, wqb, qrScale, wqbScale,
                                                                                   workspace + kWsQb, core, 32);
        } else {
            // N512 stripe indices 12..15 cover the final four complete heads.
            MxMatmulStripes<kTokens, kQLora, kQWidth, 512, 256, 256, 64, 2, true>(
                qr, wqb, qrScale, wqbScale, workspace + kWsQb, 12 + core - 24, 16);
        }
    }
}

// ---------------------------------------------------------------------------
// S5: q post-processing, one AIV per (token, head)
// ---------------------------------------------------------------------------

__aicore__ inline void QPostStagePrecisionAligned(GM_ADDR workspace, GM_ADDR qbGamma, GM_ADDR cos, GM_ADDR sin,
                                                  GM_ADDR q)
{
    constexpr uint32_t kPairs = kTokens * kLocalHeads; // 64

    if ASCEND_IS_AIV {
        const uint32_t vc = VectorCoreIndex();
        const uint32_t vectorCores = kLogicalCores * AscendC::GetTaskRation(); // 56

        AscendC::GlobalTensor<bfloat16_t> qbGm;
        AscendC::GlobalTensor<bfloat16_t> gammaGm;
        AscendC::GlobalTensor<float> cosGm;
        AscendC::GlobalTensor<float> sinGm;
        AscendC::GlobalTensor<bfloat16_t> qGm;
        qbGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + kWsQb));
        gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qbGamma));
        cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
        sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin));
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));

        AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, kUbA, kHeadDim};
        AscendC::LocalTensor<bfloat16_t> gammaLocal{AscendC::TPosition::VECIN, kUbGamma, kHeadDim};
        AscendC::LocalTensor<float> cosLocal{AscendC::TPosition::VECIN, kUbCos, kRopeDim};
        AscendC::LocalTensor<float> sinLocal{AscendC::TPosition::VECIN, kUbSin, kRopeDim};
        AscendC::LocalTensor<bfloat16_t> normLocal{AscendC::TPosition::VECOUT, kUbB, kHeadDim};
        AscendC::LocalTensor<float> statsLocal{AscendC::TPosition::VECCALC, kUbStats, 8};

        for (uint32_t pair = vc; pair < kPairs; pair += vectorCores) {
            const uint32_t token = pair / kLocalHeads;
            AscendC::DataCopy(inputLocal, qbGm[pair * kHeadDim], kHeadDim);
            AscendC::DataCopy(gammaLocal, gammaGm, kHeadDim);
            AscendC::DataCopy(cosLocal, cosGm[token * kRopeDim], kRopeDim);
            AscendC::DataCopy(sinLocal, sinGm[token * kRopeDim], kRopeDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            // Q-post follows the production-main public DAV3510 RMSNorm statistic.
            asc_vf_call<RmsStatsPublicVfPrecisionAligned>(
                reinterpret_cast<__ubuf__ float*>(statsLocal.GetPhyAddr()),
                reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()), kHeadDim / kFp32Lanes,
                1.0f / static_cast<float>(kHeadDim));
            AscendC::PipeBarrier<PIPE_V>();
            asc_vf_call<RmsApplyVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ bfloat16_t*>(inputLocal.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ bfloat16_t*>(gammaLocal.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ float*>(statsLocal.GetPhyAddr()), kHeadDim / kFp32Lanes);
            AscendC::PipeBarrier<PIPE_V>();
            asc_vf_call<RopeInterleaveVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()) + kNopeDim,
                                          reinterpret_cast<__ubuf__ float*>(cosLocal.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ float*>(sinLocal.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()) + kNopeDim);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(qGm[pair * kHeadDim], normLocal, kHeadDim);
            AscendC::PipeBarrier<PIPE_MTE3>();
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
    }
}

/**
 * P4b Q-post consumes the two token rows retained in each paired AIV's UB.
 * The preceding global barrier is deliberately kept, so this version measures
 * direct UB consumption only; P4c will remove the barrier and add overlap.
 */
template <bool GammaPreloaded = false, bool ReuseGammaWithinQpost = false, bool Trace = false,
          uint32_t Tokens = kTokens>
__aicore__ inline void QPostPersistentUbStagePrecisionAligned(GM_ADDR workspace, GM_ADDR qbGamma, GM_ADDR cos,
                                                              GM_ADDR sin, GM_ADDR q)
{
    if ASCEND_IS_AIV {
        const uint32_t head = LogicalCoreIndex();
        if (head >= kLocalHeads)
            return;

        static_assert(Tokens == 4 || Tokens == 8, "Q post supports M4/M8");
        static_assert(!Trace || Tokens == kTokens, "historical trace slots reserve two rows per AIV");
        constexpr uint32_t kRowsPerAiv = Tokens / 2;
        constexpr uint32_t kLocalElements = kRowsPerAiv * kHeadDim;
        static_assert(PhaseBMx::kWqbPersistentBf16Offset + kLocalElements * sizeof(bfloat16_t) <= kUbGamma,
                      "persistent BF16 rows must not overlap gamma or scratch");
        static_assert(kUbA + kHeadDim * sizeof(bfloat16_t) <= PhaseBMx::kWqbPersistentBf16Offset,
                      "row output must not overwrite unconsumed BF16 rows");
        const uint32_t firstToken = AscendC::GetSubBlockIdx() * kRowsPerAiv;
        const uint32_t traceSlot = head * 2 + AscendC::GetSubBlockIdx();
        RecordQPostPoint<Trace>(workspace, traceSlot, 0);

        AscendC::GlobalTensor<bfloat16_t> gammaGm;
        AscendC::GlobalTensor<float> cosGm;
        AscendC::GlobalTensor<float> sinGm;
        AscendC::GlobalTensor<bfloat16_t> qGm;
        gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qbGamma));
        cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
        sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin));
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));

        AscendC::LocalTensor<bfloat16_t> inputLocal{AscendC::TPosition::VECIN, PhaseBMx::kWqbPersistentBf16Offset,
                                                    kLocalElements};
        // The original FP32 FIX tile at UB offset 0 is dead after the cast.
        AscendC::LocalTensor<bfloat16_t> normLocal{AscendC::TPosition::VECOUT, kUbA, kHeadDim};
        AscendC::LocalTensor<bfloat16_t> gammaLocal{AscendC::TPosition::VECIN, kUbGamma, kHeadDim};
        AscendC::LocalTensor<float> cosLocal{AscendC::TPosition::VECIN, kUbCos, kRopeDim};
        AscendC::LocalTensor<float> sinLocal{AscendC::TPosition::VECIN, kUbSin, kRopeDim};
        AscendC::LocalTensor<float> statsLocal{AscendC::TPosition::VECCALC, kUbStats, 8};

        if constexpr (GammaPreloaded) {
            // QPostGammaPreload issued this event while the paired AIC ran
            // WqB.  The cast from FIX FP32 to persistent BF16 uses PIPE_V and
            // executes before this wait, so gamma MTE2 can overlap it too.
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
        } else if constexpr (ReuseGammaWithinQpost) {
            // Gamma is identical for both token rows owned by this AIV.  Load
            // it when Q-post starts, then include it in row 0's MTE2->V wait.
            // This avoids the rejected P6b behavior of competing with WqB.
            AscendC::DataCopy(gammaLocal, gammaGm, kHeadDim);
        }
        for (uint32_t row = 0; row < kRowsPerAiv; ++row) {
            const uint32_t token = firstToken + row;
            if constexpr (!GammaPreloaded && !ReuseGammaWithinQpost) {
                AscendC::DataCopy(gammaLocal, gammaGm, kHeadDim);
            }
            AscendC::DataCopy(cosLocal, cosGm[token * kRopeDim], kRopeDim);
            AscendC::DataCopy(sinLocal, sinGm[token * kRopeDim], kRopeDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            const uint32_t pointBase = 1 + row * 6;
            RecordQPostPoint<Trace>(workspace, traceSlot, pointBase);

            auto rowInput = inputLocal[row * kHeadDim];
            // Keep persistent-UB Q-post on the production-main public RMSNorm
            // sequence.
            asc_vf_call<RmsStatsPublicVfPrecisionAligned>(reinterpret_cast<__ubuf__ float*>(statsLocal.GetPhyAddr()),
                                                          reinterpret_cast<__ubuf__ bfloat16_t*>(rowInput.GetPhyAddr()),
                                                          kHeadDim / kFp32Lanes, 1.0f / static_cast<float>(kHeadDim));
            AscendC::PipeBarrier<PIPE_V>();
            RecordQPostPoint<Trace>(workspace, traceSlot, pointBase + 1);
            asc_vf_call<RmsApplyVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ bfloat16_t*>(rowInput.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ bfloat16_t*>(gammaLocal.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ float*>(statsLocal.GetPhyAddr()), kHeadDim / kFp32Lanes);
            AscendC::PipeBarrier<PIPE_V>();
            RecordQPostPoint<Trace>(workspace, traceSlot, pointBase + 2);
            asc_vf_call<RopeInterleaveVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()) + kNopeDim,
                                          reinterpret_cast<__ubuf__ float*>(cosLocal.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ float*>(sinLocal.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ bfloat16_t*>(normLocal.GetPhyAddr()) + kNopeDim);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            RecordQPostPoint<Trace>(workspace, traceSlot, pointBase + 3);
            AscendC::DataCopy(qGm[(token * kLocalHeads + head) * kHeadDim], normLocal, kHeadDim);
            AscendC::PipeBarrier<PIPE_MTE3>();
            RecordQPostPoint<Trace>(workspace, traceSlot, pointBase + 4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            RecordQPostPoint<Trace>(workspace, traceSlot, pointBase + 5);
        }
    }
}

/** Load the head-shared gamma once while the paired AIC starts WqB. */
__aicore__ inline void QPostGammaPreload(GM_ADDR qbGamma)
{
    if ASCEND_IS_AIV {
        if (LogicalCoreIndex() >= kLocalHeads)
            return;

        AscendC::GlobalTensor<bfloat16_t> gammaGm;
        gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qbGamma));
        AscendC::LocalTensor<bfloat16_t> gammaLocal{AscendC::TPosition::VECIN, kUbGamma, kHeadDim};
        AscendC::DataCopy(gammaLocal, gammaGm, kHeadDim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
    }
}

// ---------------------------------------------------------------------------
// Weight L2 prefetch
// ---------------------------------------------------------------------------

/**
 * P31: while S1 quantization occupies only the AIV array, each S2 AIC owner
 * streams the leading K rows of its own physical N64 WqA/Wkv stripe through
 * L1.  The destination is temporary; the intended reuse is the later S2
 * demand load hitting L2.  Ownership exactly matches FrontMatmulStage.
 */
template <int64_t N, uint32_t FirstCore, uint32_t CoreCount, uint32_t BytesPerStripe, AscendC::Te::CacheMode Mode>
__aicore__ inline void PrefetchFrontNzProjectionPrefix(GM_ADDR weight)
{
    constexpr int64_t kStripeN = 64;
    constexpr int64_t kPrefetchK = BytesPerStripe / kStripeN;
    static_assert(BytesPerStripe > 0 && BytesPerStripe <= kHidden * kStripeN,
                  "front prefetch must stay within one N64 stripe");
    static_assert(BytesPerStripe % kStripeN == 0 && kPrefetchK % 32 == 0,
                  "front NZ prefetch must contain complete K32 physical blocks");
    static_assert(CoreCount * kStripeN == N, "front prefetch owners must cover the projection once");

    if ASCEND_IS_AIC {
        const uint32_t core = LogicalCoreIndex();
        if (core >= FirstCore && core < FirstCore + CoreCount) {
            const int64_t stripe = static_cast<int64_t>(core - FirstCore);
            auto gmB = AscendC::Te::MakeTensor(
                AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ QuantFp8*>(weight)),
                PhaseBMx::MakeLayoutBFor<AscendC::Te::NZLayoutPtn>{}(kHidden, N));
            auto gmPrefix =
                gmB.Slice(AscendC::Te::MakeCoord(0L, stripe * kStripeN), AscendC::Te::MakeShape(kPrefetchK, kStripeN));
            gmPrefix.SetL2CacheHint(Mode);

            auto l1Prefix =
                AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::L1, QuantFp8>(0),
                                        PhaseBMx::MakeLayoutBFor<AscendC::Te::NZLayoutPtn>{}(kPrefetchK, kStripeN));
            auto copyGM2L1 = AscendC::Te::MakeCopy(AscendC::Te::CopyGM2L1{});
            AscendC::Te::Copy(copyGM2L1, l1Prefix, gmPrefix);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
    }
}

template <uint32_t BytesPerStripe>
__aicore__ inline void PrefetchFrontNzPerOwner(GM_ADDR wqa, GM_ADDR wkv)
{
    constexpr uint32_t kWqaOwners = kQLora / 64;
    constexpr uint32_t kWkvOwners = kHeadDim / 64;
    PrefetchFrontNzProjectionPrefix<kQLora, 0, kWqaOwners, BytesPerStripe, AscendC::Te::CacheMode::CACHE_MODE_NORMAL>(
        wqa);
    PrefetchFrontNzProjectionPrefix<kHeadDim, kWqaOwners, kWkvOwners, BytesPerStripe,
                                    AscendC::Te::CacheMode::CACHE_MODE_NORMAL>(wkv);
}

/**
 * Issue L2 preloads for [begin, end) of the WqB weight block.
 *
 * WqB's B operand does not depend on anything computed in S1..S3 — only its A
 * operand (qr) does — so its 8.65 MB can be dragged into the 112 MiB L2 while
 * the AIC array is otherwise idle.  S4's L1 loads then hit L2 (~2.84 TB/s
 * measured previously in this project) instead of HBM (1.343 TB/s measured by
 * dsv4_mx_scrub here).
 *
 * The DAV_3510 implementation forwards the second argument directly to
 * dc_preload.  CANN's ListTensor implementation computes that argument with
 * sizeof(uint64_t), proving it is a byte offset even though the base pointer
 * type is uint64_t.  On 950PR, one instruction covers 256 B: two adjacent
 * 128 B sectors, or half of one 512 B cache line.
 */
template <uint32_t Begin, uint32_t End>
__aicore__ inline void PrefetchWqbToL2(GM_ADDR wqb)
{
    if constexpr (Begin >= End)
        return;
    if ASCEND_IS_AIC {
        constexpr uint32_t kPreloadBytes = 256;
        // The signature fixes the element type to uint64_t and the offset to
        // int16_t/int64_t.  Begin/End are byte offsets into the WqB payload:
        // the E8M0 scale is a separate allocation, and running off the end of
        // wqb into it traps the AIC (507015).
        AscendC::GlobalTensor<uint64_t> weightGm;
        weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(wqb));
        const uint32_t core = LogicalCoreIndex();
        for (uint32_t offset = Begin + core * kPreloadBytes; offset < End; offset += kLogicalCores * kPreloadBytes) {
            AscendC::DataCachePreload(weightGm, static_cast<int64_t>(offset));
        }
    }
}

/**
 * Partition prefetch addresses by the production N512 WqB schedule.  For FP8 NZ,
 * MakeNzFrameLayout uses C0=32, so one [K=1024,N=512] head occupies sixteen
 * consecutive 32 KiB N blocks, or exactly 512 KiB.  L2 is shared across AICs;
 * the head mapping avoids duplicate requests and follows S4's access order,
 * but reuse does not require the prefetching and consuming AIC to be the same.
 */
template <uint32_t BytesPerHead>
__aicore__ inline void PrefetchWqbNzPerHead(GM_ADDR wqb)
{
    constexpr uint32_t kPreloadBytes = 256;
    constexpr uint32_t kHeadBytes = kQLora * kHeadDim;
    static_assert(BytesPerHead % kPreloadBytes == 0, "prefetch range must contain whole 256B requests");
    static_assert(BytesPerHead <= kHeadBytes, "prefetch range cannot cross the owning N512 head");
    if ASCEND_IS_AIC {
        const uint32_t head = LogicalCoreIndex();
        if (head < kLocalHeads) {
            AscendC::GlobalTensor<uint64_t> weightGm;
            weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(wqb));
            const uint32_t begin = head * kHeadBytes;
            for (uint32_t offset = 0; offset < BytesPerHead; offset += kPreloadBytes) {
                AscendC::DataCachePreload(weightGm, static_cast<int64_t>(begin + offset));
            }
        }
    }
}

/**
 * Issue DataCachePreload only from an explicitly idle AIC range.
 *
 * BeginPerHead/EndPerHead describe the same byte interval in every physical
 * N512 head.  The requests are flattened across all 16 heads and distributed
 * over [FirstCore, FirstCore + CoreCount), so every requested 256 B region is
 * touched exactly once even when there are fewer or more workers than heads.
 */
template <uint32_t BeginPerHead, uint32_t EndPerHead, uint32_t FirstCore, uint32_t CoreCount>
__aicore__ inline void PrefetchWqbNzHeadRangeToL2(GM_ADDR wqb)
{
    constexpr uint32_t kPreloadBytes = 256;
    constexpr uint32_t kHeadBytes = kQLora * kHeadDim;
    static_assert(CoreCount > 0 && FirstCore + CoreCount <= kLogicalCores,
                  "prefetch workers must be valid logical AICs");
    static_assert(BeginPerHead <= EndPerHead && EndPerHead <= kHeadBytes,
                  "prefetch range must stay within each N512 head");
    static_assert(BeginPerHead % kPreloadBytes == 0 && EndPerHead % kPreloadBytes == 0,
                  "prefetch range must be 256B aligned");
    if constexpr (BeginPerHead == EndPerHead)
        return;

    if ASCEND_IS_AIC {
        const uint32_t core = LogicalCoreIndex();
        if (core < FirstCore || core >= FirstCore + CoreCount)
            return;

        constexpr uint32_t kRequestsPerHead = (EndPerHead - BeginPerHead) / kPreloadBytes;
        constexpr uint32_t kTotalRequests = kLocalHeads * kRequestsPerHead;
        const uint32_t worker = core - FirstCore;

        AscendC::GlobalTensor<uint64_t> weightGm;
        weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(wqb));
        for (uint32_t request = worker; request < kTotalRequests; request += CoreCount) {
            const uint32_t head = request / kRequestsPerHead;
            const uint32_t requestInHead = request % kRequestsPerHead;
            const uint32_t byteOffset = head * kHeadBytes + BeginPerHead + requestInHead * kPreloadBytes;
            AscendC::DataCachePreload(weightGm, static_cast<int64_t>(byteOffset));
        }
    }
}

/**
 * Pull the leading K rows of each physical N512 head through L1 with an
 * explicit Tensor API cache policy.  Unlike DataCachePreload, CopyGM2L1
 * forwards the source tensor's CacheMode to DAV_3510's l2_cache_ctl field.
 * L1 is only a streaming destination here; the following stage barrier makes
 * the copy complete before BlockMmad reuses the same per-core L1 storage.
 */
template <uint32_t BytesPerHead, AscendC::Te::CacheMode Mode>
__aicore__ inline void PrefetchWqbNzPerHeadGmToL1(GM_ADDR wqb)
{
    constexpr uint32_t kHeadBytes = kQLora * kHeadDim;
    constexpr uint32_t kPrefetchK = BytesPerHead / kHeadDim;
    static_assert(BytesPerHead > 0 && BytesPerHead <= kHeadBytes, "prefetch range must stay within one N512 head");
    static_assert(BytesPerHead % kHeadDim == 0 && kPrefetchK % 32 == 0,
                  "NZ prefetch must contain complete K32 physical blocks");

    if ASCEND_IS_AIC {
        const uint32_t head = LogicalCoreIndex();
        if (head < kLocalHeads) {
            auto gmB = AscendC::Te::MakeTensor(
                AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ QuantFp8*>(wqb)),
                PhaseBMx::MakeLayoutBFor<AscendC::Te::NZLayoutPtn>{}(kQLora, kQWidth));
            auto gmHeadPrefix =
                gmB.Slice(AscendC::Te::MakeCoord(0L, static_cast<int64_t>(head * kHeadDim)),
                          AscendC::Te::MakeShape(static_cast<int64_t>(kPrefetchK), static_cast<int64_t>(kHeadDim)));
            gmHeadPrefix.SetL2CacheHint(Mode);

            auto l1Prefix =
                AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::L1, QuantFp8>(0),
                                        PhaseBMx::MakeLayoutBFor<AscendC::Te::NZLayoutPtn>{}(kPrefetchK, kHeadDim));
            auto copyGM2L1 = AscendC::Te::MakeCopy(AscendC::Te::CopyGM2L1{});
            AscendC::Te::Copy(copyGM2L1, l1Prefix, gmHeadPrefix);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
    }
}

/**
 * Pull one complete WqB E8M0 scale head through L1 during the S3 AIC idle
 * window.  WqB scale is logically [K/64*2, N] = [32, 8192]; one N512 head is
 * therefore 16 KiB.  ScaleBND -> NN is the same official Tensor API route
 * used by BlockMmad::CopyScalesInL1.  L1 is only a streaming destination: the
 * benefit, if any, comes from the later WqB scale demand load hitting L2.
 */
template <AscendC::Te::CacheMode Mode>
__aicore__ inline void PrefetchWqbScalePerHeadGmToL1(GM_ADDR wqbScale)
{
    constexpr int64_t kScaleKLen = (kQLora / Blaze::Gemm::MXFP_DIVISOR_SIZE) * Blaze::Gemm::MXFP_MULTI_BASE_SIZE;

    if ASCEND_IS_AIC {
        const uint32_t head = LogicalCoreIndex();
        if (head < kLocalHeads) {
            auto gmScaleB = AscendC::Te::MakeTensor(
                AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ PhaseBMx::E8m0*>(wqbScale)),
                PhaseBMx::MakeLayoutScaleB{}(kScaleKLen, kQWidth));
            auto gmScaleHead = gmScaleB.Slice(AscendC::Te::MakeCoord(0L, static_cast<int64_t>(head * kHeadDim)),
                                              AscendC::Te::MakeShape(kScaleKLen, static_cast<int64_t>(kHeadDim)));
            gmScaleHead.SetL2CacheHint(Mode);

            using MakeScaleBL1 =
                AscendC::Te::FrameLayoutFormat<AscendC::Te::NNLayoutPtn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>;
            auto l1ScaleHead =
                AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::L1, PhaseBMx::E8m0>(0),
                                        MakeScaleBL1{}(kScaleKLen, kHeadDim));
            auto copyGM2L1 = AscendC::Te::MakeCopy(AscendC::Te::CopyGM2L1{});
            AscendC::Te::Copy(copyGM2L1, l1ScaleHead, gmScaleHead);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
    }
}

/**
 * Stream a compile-time range of 64 KiB WqB tiles through one reusable L1
 * buffer.  WqB is [K=1024,N=8192] in physical NZ; one N512 head is split into
 * eight [K=128,N=512] tiles.  The source tiles are disjoint, while every
 * participating AIC reuses L1 offset 0 after the preceding MTE2 copy finishes.
 */
template <uint32_t BeginTile, uint32_t EndTile, uint32_t FirstCore, uint32_t CoreCount, AscendC::Te::CacheMode Mode>
__aicore__ inline void PrefetchWqbNzTilesGmToL1(GM_ADDR wqb)
{
    constexpr int64_t kTileK = 128;
    constexpr int64_t kTilesPerHead = kQLora / kTileK;
    constexpr uint32_t kTotalTiles = kLocalHeads * kTilesPerHead;
    static_assert(BeginTile < EndTile && EndTile <= kTotalTiles, "WqB prefetch tile range is invalid");
    static_assert(FirstCore + CoreCount <= kLogicalCores && CoreCount > 0, "WqB prefetch core range is invalid");

    if ASCEND_IS_AIC {
        const uint32_t core = LogicalCoreIndex();
        if (core < FirstCore || core >= FirstCore + CoreCount)
            return;

        auto gmB = AscendC::Te::MakeTensor(
            AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(reinterpret_cast<__gm__ QuantFp8*>(wqb)),
            PhaseBMx::MakeLayoutBFor<AscendC::Te::NZLayoutPtn>{}(kQLora, kQWidth));
        auto l1Tile = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::L1, QuantFp8>(0),
                                              PhaseBMx::MakeLayoutBFor<AscendC::Te::NZLayoutPtn>{}(kTileK, kHeadDim));
        auto copyGM2L1 = AscendC::Te::MakeCopy(AscendC::Te::CopyGM2L1{});

        const uint32_t worker = core - FirstCore;
        for (uint32_t tile = BeginTile + worker; tile < EndTile; tile += CoreCount) {
            const int64_t head = tile / kTilesPerHead;
            const int64_t tileInHead = tile % kTilesPerHead;
            auto gmTile = gmB.Slice(AscendC::Te::MakeCoord(tileInHead * kTileK, head * kHeadDim),
                                    AscendC::Te::MakeShape(kTileK, kHeadDim));
            gmTile.SetL2CacheHint(Mode);
            AscendC::Te::Copy(copyGM2L1, l1Tile, gmTile);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
    }
}

/**
 * @tparam Trace          stamp per-core cycle counters at every stage boundary
 * @tparam PrefetchBytes  bytes of WqB to pull into L2 during S1..S3 (0 = off)
 * @tparam FrontTileN     column stripe of S2; sets its core count (and so its
 *                        bandwidth)
 * @tparam QbTileN        column stripe of S4; sets its round structure
 * @tparam FrontKL1       S2 L1 K step; K/KL1 is the serial iteration count
 * @tparam QbKL1          S4 L1 K step
 * @tparam QbBaseK         S4 L0B K depth; QbTileN*QbBaseK must fit 32 KiB
 * @tparam FrontBaseK      S2 L0B K depth; FrontTileN*FrontBaseK <= 32 KiB
 * @tparam FrontL1BufNum   S2 L1 buffer count
 * @tparam SkipFinalBarrier omit only the redundant kernel-exit SyncAll after
 *                          an already synchronized merged WqB/Q-post stage
 * @tparam PreloadQpostGamma load gamma once during WqB and reuse for both rows
 * @tparam WqbHeadPrefetchBytes bytes each WqB-owning AIC preloads from its own
 *                              physical N512 head while S3 runs on the AIVs
 */
template <
    bool Trace, uint32_t PrefetchBytes, int64_t FrontTileN = kTileN, int64_t QbTileN = kTileN, int64_t FrontKL1 = kKL1,
    int64_t QbKL1 = kKL1, int64_t QbBaseK = kBaseK, bool WeightNz = false, bool OverlapKvWithQb = false,
    bool QbViaUbGm = false, bool QbDirectUb = false, bool QbQpostOverlap = false, bool SkipMergedStageBarrier = false,
    int64_t FrontBaseK = kBaseK, int64_t FrontL1BufNum = 2, bool SkipFinalBarrier = false,
    bool PreloadQpostGamma = false, bool FrontSplitK2 = false, bool WkvViaUbGm = false, bool WkvDirect = false,
    bool ReuseQpostGamma = false, bool UseKvPackReciprocal = false, bool ClearOnlyKvPackPadding = false,
    bool SkipKvPackClamp = false, bool FrontRedistribute28 = false, bool FrontWkvN128 = false,
    bool FrontWkvBalanced6 = false, bool FrontWqaBalanced20 = false, bool FrontRedistribute28N32Bk1024 = false,
    uint32_t WqbHeadPrefetchBytes = 0, uint32_t WqbTensorPrefetchBytes = 0,
    AscendC::Te::CacheMode WqbPrefetchCacheMode = AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
    AscendC::Te::CacheMode WqbDemandCacheMode = AscendC::Te::CacheMode::CACHE_MODE_NORMAL, bool FineQReady = false,
    bool SplitKvPack = false, bool SplitKvPackInvOnly = false, bool WqbScaleTensorPrefetch = false,
    AscendC::Te::CacheMode WqbScalePrefetchCacheMode = AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
    bool FuseKvPost = false, uint32_t FrontTensorPrefetchBytes = 0, bool WqbFullPayloadPrefetch = false,
    uint32_t WqbS2PrefetchTiles = 0,
    AscendC::Te::CacheMode WqbFullPrefetchCacheMode = AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
    uint32_t WqbDcpS1BytesPerHead = 0, uint32_t WqbDcpS2BytesPerHead = 0, uint32_t WqbDcpS3BytesPerHead = 0,
    uint32_t WqbDcpBaseBytesPerHead = 0>
__aicore__ inline void RunPrologueV1(GM_ADDR x, GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                     GM_ADDR wqb, GM_ADDR wqbScale, GM_ADDR qGamma, GM_ADDR qbGamma, GM_ADDR kvGamma,
                                     GM_ADDR cos, GM_ADDR sin, GM_ADDR slotMapping, GM_ADDR q, GM_ADDR qr,
                                     GM_ADDR qrScale, GM_ADDR kvCache, GM_ADDR workspace)
{
    // Legacy exploratory path.  New experiments use the stage-specific DCP
    // ranges below because S2 has only four idle AICs on the accepted schedule.
    constexpr uint32_t kThird = PrefetchBytes / 3;
    constexpr uint32_t kDcpTotalBytesPerHead = WqbDcpS1BytesPerHead + WqbDcpS2BytesPerHead + WqbDcpS3BytesPerHead;
    constexpr bool kUseStagedDcp = kDcpTotalBytesPerHead != 0;
    static_assert(WqbDcpBaseBytesPerHead + kDcpTotalBytesPerHead <= kQLora * kHeadDim,
                  "staged DCP cannot cross a physical N512 head");
    static_assert(
        !kUseStagedDcp || (WeightNz && FrontTileN == 64 && FrontKL1 == 1024 && FrontBaseK == 512 && FrontL1BufNum == 2),
        "staged DCP is defined only on the accepted 24-AIC S2 schedule");
    static_assert(!kUseStagedDcp || (PrefetchBytes == 0 && WqbHeadPrefetchBytes == 0 && !WqbScaleTensorPrefetch &&
                                     !WqbFullPayloadPrefetch),
                  "staged DCP cannot overlap legacy or full-payload prefetch");
    static_assert(!kUseStagedDcp || WqbTensorPrefetchBytes == 0 || WqbDcpBaseBytesPerHead >= WqbTensorPrefetchBytes,
                  "DCP must start after the Tensor API WqB prefix");

    RecordStage<Trace>(workspace, 0);
    RecordDcpLifecycle<Trace>(workspace, 0); // S1 entry

    ResetQReadyCounter<FineQReady>(workspace);
    QuantXStage(x, workspace);
    if constexpr (FrontTensorPrefetchBytes != 0) {
        static_assert(WeightNz && FrontTileN == 64 && FrontKL1 == 1024 && FrontBaseK == 512 && FrontL1BufNum == 2,
                      "P31 is defined only on the accepted P21a S2 schedule");
        PrefetchFrontNzPerOwner<FrontTensorPrefetchBytes>(wqa, wkv);
    }
    // S1 is AIV-only.  All 28 AICs are idle and issue the latest per-head
    // interval, which S4 will consume after the S3 and S2 intervals.
    PrefetchWqbNzHeadRangeToL2<WqbDcpBaseBytesPerHead + WqbDcpS3BytesPerHead + WqbDcpS2BytesPerHead,
                               WqbDcpBaseBytesPerHead + kDcpTotalBytesPerHead, 0, kLogicalCores>(wqb);
    PrefetchWqbToL2<0, kThird>(wqb);
    RecordDcpLifecycle<Trace>(workspace, 1); // S1 DCP returned
    RecordStage<Trace>(workspace, 1);
    AscendC::SyncAll<false>();
    RecordDcpLifecycle<Trace>(workspace, 2); // S1 SyncAll exited / S2 entry

    if constexpr (FrontRedistribute28N32Bk1024) {
        static_assert(WeightNz, "P14e is defined only for FRACTAL_NZ weights");
        static_assert(FrontTileN == 64 && FrontKL1 == 1024 && FrontBaseK == 512 && FrontL1BufNum == 2,
                      "P14e must retain P14a except for the N32 BaseK");
        FrontMatmulP14eStage(wqa, wqaScale, wkv, wkvScale, workspace);
    } else if constexpr (FrontWqaBalanced20) {
        static_assert(WeightNz, "P14d is defined only for FRACTAL_NZ weights");
        static_assert(FrontTileN == 64 && FrontKL1 == 1024 && FrontBaseK == 512 && FrontL1BufNum == 2,
                      "P14d must retain the accepted P5b S2 K tiling");
        FrontMatmulP14dStage(wqa, wqaScale, wkv, wkvScale, workspace);
    } else if constexpr (FrontRedistribute28) {
        static_assert(WeightNz, "P14a is defined only for FRACTAL_NZ weights");
        static_assert(FrontTileN == 64 && FrontKL1 == 1024 && FrontBaseK == 512 && FrontL1BufNum == 2,
                      "P14a must retain the accepted P5b S2 tiling");
        FrontMatmulP14aStage(wqa, wqaScale, wkv, wkvScale, workspace);
    } else if constexpr (FrontWkvN128) {
        static_assert(WeightNz, "P14b is defined only for FRACTAL_NZ weights");
        static_assert(FrontTileN == 64 && FrontKL1 == 1024 && FrontBaseK == 512 && FrontL1BufNum == 2,
                      "P14b must retain the accepted P5b WqA tiling");
        FrontMatmulP14bStage(wqa, wqaScale, wkv, wkvScale, workspace);
    } else if constexpr (FrontWkvBalanced6) {
        static_assert(WeightNz, "P14c is defined only for FRACTAL_NZ weights");
        static_assert(FrontTileN == 64 && FrontKL1 == 1024 && FrontBaseK == 512 && FrontL1BufNum == 2,
                      "P14c must retain the accepted P5b WqA tiling");
        FrontMatmulP14cStage(wqa, wqaScale, wkv, wkvScale, workspace);
    } else if constexpr (FrontSplitK2) {
        static_assert(WeightNz, "P7 is defined only for FRACTAL_NZ weights");
        FrontMatmulSplitK2Stage(wqa, wqaScale, wkv, wkvScale, workspace);
    } else if constexpr (WkvDirect) {
        static_assert(WeightNz, "P8a1 is defined only for FRACTAL_NZ weights");
        FrontMatmulWkvDirectStage(wqa, wqaScale, wkv, wkvScale, kvGamma, cos, sin, slotMapping, kvCache, workspace);
    } else if constexpr (WkvViaUbGm) {
        static_assert(WeightNz, "P8a0 is defined only for FRACTAL_NZ weights");
        FrontMatmulWkvUbGmStage(wqa, wqaScale, wkv, wkvScale, workspace);
    } else {
        FrontMatmulStage<FrontTileN, FrontKL1, FrontBaseK, FrontL1BufNum, WeightNz>(wqa, wqaScale, wkv, wkvScale,
                                                                                    workspace);
    }
    // The accepted S2 mapping is WqA on AIC 0..15 and Wkv on AIC 16..23.
    // Only the four otherwise idle AICs 24..27 may issue this interval.
    PrefetchWqbNzHeadRangeToL2<WqbDcpBaseBytesPerHead + WqbDcpS3BytesPerHead,
                               WqbDcpBaseBytesPerHead + WqbDcpS3BytesPerHead + WqbDcpS2BytesPerHead, 24, 4>(wqb);
    if constexpr (WqbFullPayloadPrefetch && WqbS2PrefetchTiles != 0) {
        static_assert(WeightNz && FrontTileN == 64 && FrontKL1 == 1024 && FrontBaseK == 512 && FrontL1BufNum == 2,
                      "staged WqB prefetch requires the accepted P21a S2 schedule");
        static_assert(WqbS2PrefetchTiles == 32, "S2 prefetch is fixed to 2 MiB on AIC 24..27");
        PrefetchWqbNzTilesGmToL1<0, WqbS2PrefetchTiles, 24, 4, WqbFullPrefetchCacheMode>(wqb);
    }
    RecordDcpLifecycle<Trace>(workspace, 3); // S2 DCP returned
    RecordStage<Trace>(workspace, 2);
    AscendC::SyncAll<false>();
    RecordDcpLifecycle<Trace>(workspace, 4); // S2 SyncAll exited / S3 entry

    static_assert(!WkvDirect || !OverlapKvWithQb, "direct Wkv already completes KV post-processing in S2");
    static_assert(!SplitKvPackInvOnly || SplitKvPack, "inverse-only KV pack is a P26 scheduling variant");
    static_assert(!SplitKvPack || (!FineQReady && !OverlapKvWithQb && !WkvDirect),
                  "split KV pack requires the normal P21a S3 boundary");
    if constexpr (SplitKvPack) {
        if constexpr (SplitKvPackInvOnly) {
            MidVectorSplitKvStatsStage(workspace, qGamma, qr, qrScale);
        } else {
            MidVectorSplitKvNormalizeStage<false>(workspace, qGamma, kvGamma, cos, sin, qr, qrScale);
        }
    } else if constexpr (FineQReady) {
        static_assert(!OverlapKvWithQb, "fine Q-ready already overlaps KV with WqB");
        MidVectorStage<true, true, UseKvPackReciprocal, Trace, ClearOnlyKvPackPadding, SkipKvPackClamp, FuseKvPost>(
            workspace, qGamma, kvGamma, cos, sin, slotMapping, qr, qrScale, kvCache);
    } else if constexpr (OverlapKvWithQb) {
        // WqB depends only on qr.  Delay the independent KV post-processing
        // until the next stage, where its AIV work overlaps WqB on the AICs.
        MidVectorStage<true, false, UseKvPackReciprocal, Trace, ClearOnlyKvPackPadding, SkipKvPackClamp, FuseKvPost>(
            workspace, qGamma, kvGamma, cos, sin, slotMapping, qr, qrScale, kvCache);
    } else if constexpr (WkvDirect) {
        MidVectorStage<true, false, UseKvPackReciprocal, Trace, ClearOnlyKvPackPadding, SkipKvPackClamp, FuseKvPost>(
            workspace, qGamma, kvGamma, cos, sin, slotMapping, qr, qrScale, kvCache);
    } else {
        MidVectorStage<true, true, UseKvPackReciprocal, Trace, ClearOnlyKvPackPadding, SkipKvPackClamp, FuseKvPost>(
            workspace, qGamma, kvGamma, cos, sin, slotMapping, qr, qrScale, kvCache);
    }
    // P21a uses AIC 0..15 for its GM->L1 prefix.  Additive DCP may therefore
    // use only AIC 16..27; pure-DCP variants may use all 28 idle S3 AICs.
    if constexpr (WqbTensorPrefetchBytes != 0) {
        PrefetchWqbNzHeadRangeToL2<WqbDcpBaseBytesPerHead, WqbDcpBaseBytesPerHead + WqbDcpS3BytesPerHead, kLocalHeads,
                                   kLogicalCores - kLocalHeads>(wqb);
    } else {
        PrefetchWqbNzHeadRangeToL2<WqbDcpBaseBytesPerHead, WqbDcpBaseBytesPerHead + WqbDcpS3BytesPerHead, 0,
                                   kLogicalCores>(wqb);
    }
    static_assert((PrefetchBytes == 0) + (WqbHeadPrefetchBytes == 0) + (WqbTensorPrefetchBytes == 0) >= 2,
                  "only one WqB prefetch mechanism may be enabled");
    if constexpr (WqbHeadPrefetchBytes != 0) {
        // AIC reaches this call immediately because MidVectorStage is AIV-only.
        // Its preload therefore runs while the paired AIV is still processing
        // qr/KV.  Each active AIC touches only the physical N512 head that it
        // will consume after the following stage barrier.
        PrefetchWqbNzPerHead<WqbHeadPrefetchBytes>(wqb);
    }
    if constexpr (WqbTensorPrefetchBytes != 0) {
        PrefetchWqbNzPerHeadGmToL1<WqbTensorPrefetchBytes, WqbPrefetchCacheMode>(wqb);
    }
    if constexpr (WqbScaleTensorPrefetch) {
        PrefetchWqbScalePerHeadGmToL1<WqbScalePrefetchCacheMode>(wqbScale);
    }
    if constexpr (WqbFullPayloadPrefetch) {
        static_assert(WqbHeadPrefetchBytes == 0 && WqbTensorPrefetchBytes == 0 && PrefetchBytes == 0,
                      "full-payload prefetch cannot overlap another WqB prefetch path");
        PrefetchWqbNzTilesGmToL1<WqbS2PrefetchTiles, 128, 0, kLogicalCores, WqbFullPrefetchCacheMode>(wqb);
    }
    PrefetchWqbToL2<kThird, PrefetchBytes>(wqb);
    if constexpr (SplitKvPack) {
        // Phase A publishes normalized BF16 rows.  Phase B distributes the
        // 4x7 independent MXFP8 groups over all 28 logical AIV owners.  The
        // second barrier protects each 256 B Phase-B output region before
        // Phase C writes RoPE and the scale/padding tail.
        AscendC::SyncAll<false>();
        if constexpr (SplitKvPackInvOnly) {
            MidVectorSplitKvPackFromRawStage(workspace, kvGamma, slotMapping, kvCache);
        } else {
            MidVectorSplitKvPackStage(workspace, slotMapping, kvCache);
        }
        AscendC::SyncAll<false>();
        if constexpr (SplitKvPackInvOnly) {
            MidVectorSplitKvFinalizeFromRawStage(workspace, kvGamma, cos, sin, slotMapping, kvCache);
        } else {
            MidVectorSplitKvFinalizeStage(workspace, slotMapping, kvCache);
        }
    }
    RecordDcpLifecycle<Trace>(workspace, 5); // S3 DCP returned
    RecordStage<Trace>(workspace, 3);
    if constexpr (FineQReady) {
        WaitQReady<true>(workspace);
    } else {
        AscendC::SyncAll<false>();
    }
    RecordDcpLifecycle<Trace>(workspace, 6); // S3 SyncAll exited / S4 entry

    if constexpr (OverlapKvWithQb) {
        MidVectorStage<false, true, UseKvPackReciprocal, Trace, ClearOnlyKvPackPadding, SkipKvPackClamp, FuseKvPost>(
            workspace, qGamma, kvGamma, cos, sin, slotMapping, qr, qrScale, kvCache);
    }
    static_assert(!(QbViaUbGm && QbDirectUb), "WqB can use only one L0C-to-UB experiment path");
    static_assert(!QbQpostOverlap || QbDirectUb, "WqB/Q-post overlap requires persistent UB input");
    static_assert(!FineQReady || (QbDirectUb && QbQpostOverlap), "fine Q-ready requires direct-UB paired WqB/Q-post");
    static_assert(!SkipMergedStageBarrier || QbQpostOverlap, "only the merged WqB/Q-post stage can elide its boundary");
    static_assert(!SkipFinalBarrier || (QbQpostOverlap && !SkipMergedStageBarrier),
                  "final SyncAll is redundant only after the merged-stage SyncAll");
    static_assert(!PreloadQpostGamma || QbQpostOverlap, "gamma preload requires paired persistent-UB Q-post");
    static_assert(!ReuseQpostGamma || QbQpostOverlap, "gamma reuse requires paired persistent-UB Q-post");
    static_assert(!(PreloadQpostGamma && ReuseQpostGamma), "gamma can be loaded either before WqB or at Q-post entry");
    if constexpr (PreloadQpostGamma) {
        QPostGammaPreload(qbGamma);
    }
    if constexpr (QbViaUbGm || QbDirectUb) {
        static_assert(WeightNz && QbTileN == 512 && QbBaseK == 64,
                      "the P4 L0C-to-UB path requires full-head NZ WqB tiling");
        static_assert(kQLora % QbKL1 == 0, "WqB K must tile evenly over the L1 K window");
        PhaseBMx::RunWqbNzL0cToUbIdentity<!QbDirectUb, QbKL1, QbKL1, 2, false, WqbDemandCacheMode,
                                          FineQReady ? kP23WqbFp32UbOffset : 0>(qr, wqb, qrScale, wqbScale,
                                                                                workspace + kWsQb);
    } else {
        QbMatmulStage<QbTileN, QbKL1, QbBaseK, WeightNz>(qr, qrScale, wqb, wqbScale, workspace);
    }
    if constexpr (QbQpostOverlap) {
        // The paired AIV has already copied FIX output to persistent UB and
        // acknowledged its AIC.  Consume this head immediately instead of
        // waiting for every other WqB block to finish.
        QPostPersistentUbStagePrecisionAligned<PreloadQpostGamma, ReuseQpostGamma, Trace>(workspace, qbGamma, cos, sin,
                                                                                          q);
    }
    RecordDcpLifecycle<Trace>(workspace, 7); // S4 work returned
    RecordStage<Trace>(workspace, 4);
    if constexpr (!SkipMergedStageBarrier) {
        AscendC::SyncAll<false>();
    }
    RecordDcpLifecycle<Trace>(workspace, 8); // S4 SyncAll exited

    if constexpr (QbDirectUb && !QbQpostOverlap) {
        QPostPersistentUbStagePrecisionAligned<false, false, Trace>(workspace, qbGamma, cos, sin, q);
    } else if constexpr (!QbDirectUb) {
        QPostStagePrecisionAligned(workspace, qbGamma, cos, sin, q);
    }
    RecordStage<Trace>(workspace, 5);
    if constexpr (!SkipFinalBarrier) {
        AscendC::SyncAll<false>();
    }
}

template <bool Trace, uint32_t S2PrefetchTiles, AscendC::Te::CacheMode PrefetchMode>
__aicore__ inline void RunP35FullWqbPrefetch(GM_ADDR x, GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                             GM_ADDR wqb, GM_ADDR wqbScale, GM_ADDR qGamma, GM_ADDR qbGamma,
                                             GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin, GM_ADDR slotMapping, GM_ADDR q,
                                             GM_ADDR qr, GM_ADDR qrScale, GM_ADDR kvCache, GM_ADDR workspace)
{
    RunPrologueV1<
        /*Trace=*/Trace, /*PrefetchBytes=*/0,
        /*FrontTileN=*/64, /*QbTileN=*/512,
        /*FrontKL1=*/1024, /*QbKL1=*/256,
        /*QbBaseK=*/64, /*WeightNz=*/true,
        /*OverlapKvWithQb=*/false, /*QbViaUbGm=*/false,
        /*QbDirectUb=*/true, /*QbQpostOverlap=*/true,
        /*SkipMergedStageBarrier=*/false,
        /*FrontBaseK=*/512, /*FrontL1BufNum=*/2,
        /*SkipFinalBarrier=*/false, /*PreloadQpostGamma=*/false,
        /*FrontSplitK2=*/false, /*WkvViaUbGm=*/false,
        /*WkvDirect=*/false, /*ReuseQpostGamma=*/false,
        /*UseKvPackReciprocal=*/false,
        /*ClearOnlyKvPackPadding=*/false, /*SkipKvPackClamp=*/false,
        /*FrontRedistribute28=*/false, /*FrontWkvN128=*/false,
        /*FrontWkvBalanced6=*/false, /*FrontWqaBalanced20=*/false,
        /*FrontRedistribute28N32Bk1024=*/false,
        /*WqbHeadPrefetchBytes=*/0, /*WqbTensorPrefetchBytes=*/0,
        /*WqbPrefetchCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
        /*WqbDemandCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
        /*FineQReady=*/false, /*SplitKvPack=*/false,
        /*SplitKvPackInvOnly=*/false, /*WqbScaleTensorPrefetch=*/false,
        /*WqbScalePrefetchCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
        /*FuseKvPost=*/false, /*FrontTensorPrefetchBytes=*/0,
        /*WqbFullPayloadPrefetch=*/true,
        /*WqbS2PrefetchTiles=*/S2PrefetchTiles,
        /*WqbFullPrefetchCacheMode=*/PrefetchMode>(x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma, qbGamma,
                                                   kvGamma, cos, sin, slotMapping, q, qr, qrScale, kvCache, workspace);
}

/**
 * P36 keeps the accepted P5b compute, tiling and barriers, but replaces P21a's
 * blocking GM->L1 cache fill with non-blocking DataCachePreload requests.  The
 * byte counts are per N512 head; only AICs idle in each stage can issue them.
 */
template <bool Trace, uint32_t S1BytesPerHead, uint32_t S2BytesPerHead, uint32_t S3BytesPerHead>
__aicore__ inline void RunP36StagedDcp(GM_ADDR x, GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                       GM_ADDR wqb, GM_ADDR wqbScale, GM_ADDR qGamma, GM_ADDR qbGamma, GM_ADDR kvGamma,
                                       GM_ADDR cos, GM_ADDR sin, GM_ADDR slotMapping, GM_ADDR q, GM_ADDR qr,
                                       GM_ADDR qrScale, GM_ADDR kvCache, GM_ADDR workspace)
{
    RunPrologueV1<
        /*Trace=*/Trace, /*PrefetchBytes=*/0,
        /*FrontTileN=*/64, /*QbTileN=*/512,
        /*FrontKL1=*/1024, /*QbKL1=*/256,
        /*QbBaseK=*/64, /*WeightNz=*/true,
        /*OverlapKvWithQb=*/false, /*QbViaUbGm=*/false,
        /*QbDirectUb=*/true, /*QbQpostOverlap=*/true,
        /*SkipMergedStageBarrier=*/false,
        /*FrontBaseK=*/512, /*FrontL1BufNum=*/2,
        /*SkipFinalBarrier=*/false, /*PreloadQpostGamma=*/false,
        /*FrontSplitK2=*/false, /*WkvViaUbGm=*/false,
        /*WkvDirect=*/false, /*ReuseQpostGamma=*/false,
        /*UseKvPackReciprocal=*/false,
        /*ClearOnlyKvPackPadding=*/false, /*SkipKvPackClamp=*/false,
        /*FrontRedistribute28=*/false, /*FrontWkvN128=*/false,
        /*FrontWkvBalanced6=*/false, /*FrontWqaBalanced20=*/false,
        /*FrontRedistribute28N32Bk1024=*/false,
        /*WqbHeadPrefetchBytes=*/0, /*WqbTensorPrefetchBytes=*/0,
        /*WqbPrefetchCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
        /*WqbDemandCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
        /*FineQReady=*/false, /*SplitKvPack=*/false,
        /*SplitKvPackInvOnly=*/false, /*WqbScaleTensorPrefetch=*/false,
        /*WqbScalePrefetchCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
        /*FuseKvPost=*/false, /*FrontTensorPrefetchBytes=*/0,
        /*WqbFullPayloadPrefetch=*/false, /*WqbS2PrefetchTiles=*/0,
        /*WqbFullPrefetchCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
        /*WqbDcpS1BytesPerHead=*/S1BytesPerHead,
        /*WqbDcpS2BytesPerHead=*/S2BytesPerHead,
        /*WqbDcpS3BytesPerHead=*/S3BytesPerHead>(x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma, qbGamma,
                                                 kvGamma, cos, sin, slotMapping, q, qr, qrScale, kvCache, workspace);
}

/**
 * P37 retains P21a's accepted 64 KiB/head GM->L1 prefix and adds DCP only for
 * the immediately following, disjoint WqB bytes.  Every request is issued by
 * AICs that are idle in that stage: S1 0..27, S2 24..27, S3 16..27.
 */
template <bool Trace, uint32_t S1BytesPerHead, uint32_t S2BytesPerHead, uint32_t S3BytesPerHead>
__aicore__ inline void RunP37P21aPlusDcp(GM_ADDR x, GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                         GM_ADDR wqb, GM_ADDR wqbScale, GM_ADDR qGamma, GM_ADDR qbGamma,
                                         GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin, GM_ADDR slotMapping, GM_ADDR q,
                                         GM_ADDR qr, GM_ADDR qrScale, GM_ADDR kvCache, GM_ADDR workspace)
{
    constexpr uint32_t kP21aPrefixBytesPerHead = 64u * 1024u;
    RunPrologueV1<
        /*Trace=*/Trace, /*PrefetchBytes=*/0,
        /*FrontTileN=*/64, /*QbTileN=*/512,
        /*FrontKL1=*/1024, /*QbKL1=*/256,
        /*QbBaseK=*/64, /*WeightNz=*/true,
        /*OverlapKvWithQb=*/false, /*QbViaUbGm=*/false,
        /*QbDirectUb=*/true, /*QbQpostOverlap=*/true,
        /*SkipMergedStageBarrier=*/false,
        /*FrontBaseK=*/512, /*FrontL1BufNum=*/2,
        /*SkipFinalBarrier=*/false, /*PreloadQpostGamma=*/false,
        /*FrontSplitK2=*/false, /*WkvViaUbGm=*/false,
        /*WkvDirect=*/false, /*ReuseQpostGamma=*/false,
        /*UseKvPackReciprocal=*/false,
        /*ClearOnlyKvPackPadding=*/false, /*SkipKvPackClamp=*/false,
        /*FrontRedistribute28=*/false, /*FrontWkvN128=*/false,
        /*FrontWkvBalanced6=*/false, /*FrontWqaBalanced20=*/false,
        /*FrontRedistribute28N32Bk1024=*/false,
        /*WqbHeadPrefetchBytes=*/0,
        /*WqbTensorPrefetchBytes=*/kP21aPrefixBytesPerHead,
        /*WqbPrefetchCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
        /*WqbDemandCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
        /*FineQReady=*/false, /*SplitKvPack=*/false,
        /*SplitKvPackInvOnly=*/false, /*WqbScaleTensorPrefetch=*/false,
        /*WqbScalePrefetchCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
        /*FuseKvPost=*/false, /*FrontTensorPrefetchBytes=*/0,
        /*WqbFullPayloadPrefetch=*/false, /*WqbS2PrefetchTiles=*/0,
        /*WqbFullPrefetchCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
        /*WqbDcpS1BytesPerHead=*/S1BytesPerHead,
        /*WqbDcpS2BytesPerHead=*/S2BytesPerHead,
        /*WqbDcpS3BytesPerHead=*/S3BytesPerHead,
        /*WqbDcpBaseBytesPerHead=*/kP21aPrefixBytesPerHead>(x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma,
                                                            qbGamma, kvGamma, cos, sin, slotMapping, q, qr, qrScale,
                                                            kvCache, workspace);
}

} // namespace Dsv4Mla950::MxV1

// ---------------------------------------------------------------------------
// Shape/TP-generic fused implementation.
//
// The production P21a entry above is intentionally kept byte-for-byte on its
// validated M=4/TP=4 path.  The implementation below uses the same fused
// stage graph and the same MXFP8/FP16 arithmetic, but makes M and TP compile
// time parameters.  The host tiler selects one of these instances from the
// input shape; it never decomposes the operation into a Python/operator chain.
// ---------------------------------------------------------------------------
namespace Dsv4Mla950::MxGeneric {

template <uint32_t M_, uint32_t Tp_>
struct Config {
    static_assert(dsv4_mla_contract::Supported(M_, Tp_), "Only M=4/8 and TP=4/8 are implemented");
    static constexpr uint32_t M = M_;
    static constexpr uint32_t TP = Tp_;
    static constexpr uint32_t LogicalCores = dsv4_mla_contract::LaunchBlocks(M, TP);
    static constexpr uint32_t QaWorkers = dsv4_mla_contract::FrontQaWorkers(M, TP);
    static constexpr uint32_t KvWorkers = 8;
    static_assert(QaWorkers + KvWorkers <= LogicalCores, "all front projection owners must be launched");
    static constexpr uint32_t Hidden = 4096;
    static constexpr uint32_t QLora = 1024;
    static constexpr uint32_t HeadDim = 512;
    static constexpr uint32_t NopeDim = 448;
    static constexpr uint32_t RopeDim = 64;
    static constexpr uint32_t LocalHeads = 64 / TP;
    static constexpr uint32_t QWidth = LocalHeads * HeadDim;
    static constexpr uint32_t CacheRowBytes = 608;
    static constexpr uint32_t CacheRopeBytes = 128;
    static constexpr uint32_t MxGroup = 32;

    // All offsets are bytes.  The layout deliberately matches the existing
    // kernel's intermediate contract; only the leading M/QWidth dimensions
    // change.
    static constexpr uint32_t WsXq = 0;
    static constexpr uint32_t WsXScale = WsXq + M * Hidden;
    static constexpr uint32_t WsQa = WsXScale + M * (Hidden / MxGroup);
    static constexpr uint32_t WsKv = WsQa + M * QLora * sizeof(bfloat16_t);
    static constexpr uint32_t WsQb = WsKv + M * HeadDim * sizeof(bfloat16_t);
    static constexpr uint32_t WorkspaceBytes = WsQb + M * QWidth * sizeof(bfloat16_t);
    static_assert(WorkspaceBytes == dsv4_mla_contract::Workspace(M, TP).usedBytes,
                  "Host and device workspace offsets must agree");
};

template <class C>
__aicore__ inline void QuantX(GM_ADDR x, GM_ADDR workspace)
{
    // Preserve the production-main schedule for M=4. M=8 uses 1024-element
    // tasks so each AIV publishes one complete 32-byte scale pair; this keeps
    // adjacent scale stores independent when the task count doubles.
    constexpr uint32_t kElemsPerTask = (C::M == 4) ? 512 : 1024;
    constexpr uint32_t kGroupsPerTask = kElemsPerTask / C::MxGroup;
    constexpr uint32_t kTaskCount = C::M * C::Hidden / kElemsPerTask;
    if ASCEND_IS_AIV {
        const uint32_t vc = Dsv4Mla950::MxV1::VectorCoreIndex();
        const uint32_t vcCount = C::LogicalCores * AscendC::GetTaskRation();
        AscendC::GlobalTensor<bfloat16_t> xGm;
        AscendC::GlobalTensor<Dsv4Mla950::MxV1::QuantFp8> xqGm;
        AscendC::GlobalTensor<uint8_t> scaleGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
        xqGm.SetGlobalBuffer(reinterpret_cast<__gm__ Dsv4Mla950::MxV1::QuantFp8*>(workspace + C::WsXq));
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(workspace + C::WsXScale));
        AscendC::LocalTensor<bfloat16_t> input{AscendC::TPosition::VECIN, Dsv4Mla950::MxV1::kUbA, kElemsPerTask};
        AscendC::LocalTensor<Dsv4Mla950::MxV1::QuantFp8> output{AscendC::TPosition::VECOUT, Dsv4Mla950::MxV1::kUbOut,
                                                                kElemsPerTask};
        AscendC::LocalTensor<uint8_t> scale{AscendC::TPosition::VECOUT, Dsv4Mla950::MxV1::kUbScale, 32};
        for (uint32_t task = vc; task < kTaskCount; task += vcCount) {
            AscendC::DataCopy(input, xGm[task * kElemsPerTask], kElemsPerTask);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            asc_vf_call<Dsv4Mla950::Mx::MxDynamicQuantVf>(
                reinterpret_cast<__ubuf__ Dsv4Mla950::MxV1::QuantFp8*>(output.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint8_t*>(scale.GetPhyAddr()),
                reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()), kGroupsPerTask);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(xqGm[task * kElemsPerTask], output, kElemsPerTask);
            AscendC::DataCopyExtParams copy{1, kGroupsPerTask, 0, 0, 0};
            AscendC::DataCopyPad(scaleGm[task * kGroupsPerTask], scale, copy);
            AscendC::PipeBarrier<PIPE_MTE3>();
        }
    }
}

template <class C>
__aicore__ inline void FrontMatmul(GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale, GM_ADDR workspace)
{
    if ASCEND_IS_AIC {
        const int64_t core = static_cast<int64_t>(Dsv4Mla950::MxV1::LogicalCoreIndex());
        // Same N64 / K1024 / baseK512 arithmetic. For M8TP4, AIC 0..7
        // each execute WqA stripes {core, core+8}; AIC 8..15 each execute
        // one Wkv stripe. Other shapes retain the original 16+8 owners.
        if (core < C::QaWorkers) {
            Dsv4Mla950::MxV1::MxMatmulStripes<C::M, C::Hidden, C::QLora, 64, 1024, 1024, 512, 2, true>(
                workspace + C::WsXq, wqa, workspace + C::WsXScale, wqaScale, workspace + C::WsQa, core, C::QaWorkers);
        } else if (core < C::QaWorkers + C::KvWorkers) {
            Dsv4Mla950::MxV1::MxMatmulStripes<C::M, C::Hidden, C::HeadDim, 64, 1024, 1024, 512, 2, true>(
                workspace + C::WsXq, wkv, workspace + C::WsXScale, wkvScale, workspace + C::WsKv, core - C::QaWorkers,
                C::KvWorkers);
        }
    }
}

template <class C>
__aicore__ inline void Qr(GM_ADDR workspace, GM_ADDR qGamma, GM_ADDR qr, GM_ADDR qrScale, uint32_t token)
{
    constexpr uint32_t kGroups = C::QLora / C::MxGroup;
    using QuantFp8 = Dsv4Mla950::MxV1::QuantFp8;
    AscendC::GlobalTensor<bfloat16_t> qaGm;
    AscendC::GlobalTensor<bfloat16_t> gammaGm;
    AscendC::GlobalTensor<QuantFp8> qrGm;
    AscendC::GlobalTensor<uint8_t> scaleGm;
    qaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + C::WsQa));
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qGamma));
    qrGm.SetGlobalBuffer(reinterpret_cast<__gm__ QuantFp8*>(qr));
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(qrScale));
    AscendC::LocalTensor<bfloat16_t> input{AscendC::TPosition::VECIN, Dsv4Mla950::MxV1::kUbA, C::QLora};
    AscendC::LocalTensor<bfloat16_t> gamma{AscendC::TPosition::VECIN, Dsv4Mla950::MxV1::kUbGamma, C::QLora};
    AscendC::LocalTensor<bfloat16_t> norm{AscendC::TPosition::VECCALC, Dsv4Mla950::MxV1::kUbB, C::QLora};
    AscendC::LocalTensor<float> stats{AscendC::TPosition::VECCALC, Dsv4Mla950::MxV1::kUbStats, 8};
    AscendC::LocalTensor<QuantFp8> output{AscendC::TPosition::VECOUT, Dsv4Mla950::MxV1::kUbOut, C::QLora};
    AscendC::LocalTensor<uint8_t> scale{AscendC::TPosition::VECOUT, Dsv4Mla950::MxV1::kUbScale, 64};
    AscendC::DataCopy(input, qaGm[token * C::QLora], C::QLora);
    AscendC::DataCopy(gamma, gammaGm, C::QLora);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    asc_vf_call<Dsv4Mla950::MxV1::RmsStatsVf>(reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
                                              C::QLora / Dsv4Mla950::MxV1::kFp32Lanes,
                                              1.0f / static_cast<float>(C::QLora));
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<Dsv4Mla950::MxV1::RmsApplyVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(norm.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ bfloat16_t*>(gamma.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr()),
                                              C::QLora / Dsv4Mla950::MxV1::kFp32Lanes);
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<Dsv4Mla950::Mx::MxDynamicQuantVf>(reinterpret_cast<__ubuf__ QuantFp8*>(output.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ uint8_t*>(scale.GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ bfloat16_t*>(norm.GetPhyAddr()), kGroups);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(qrGm[token * C::QLora], output, C::QLora);
    AscendC::DataCopyExtParams copy{1, kGroups, 0, 0, 0};
    AscendC::DataCopyPad(scaleGm[token * kGroups], scale, copy);
    AscendC::PipeBarrier<PIPE_MTE3>();
}

template <class C>
__aicore__ inline void Kv(GM_ADDR workspace, GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin, GM_ADDR slotMapping,
                          GM_ADDR kvCache, uint32_t token)
{
    using namespace Dsv4Mla950::MxV1;
    AscendC::GlobalTensor<bfloat16_t> kvGm;
    AscendC::GlobalTensor<bfloat16_t> gammaGm;
    AscendC::GlobalTensor<float> cosGm;
    AscendC::GlobalTensor<float> sinGm;
    AscendC::GlobalTensor<int32_t> slotGm;
    AscendC::GlobalTensor<uint8_t> cacheGm;
    kvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + C::WsKv));
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kvGamma));
    cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
    sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin));
    slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotMapping));
    cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(kvCache));
    AscendC::LocalTensor<bfloat16_t> input{AscendC::TPosition::VECIN, kUbA, C::HeadDim};
    AscendC::LocalTensor<bfloat16_t> gamma{AscendC::TPosition::VECIN, kUbGamma, C::HeadDim};
    AscendC::LocalTensor<float> cosLocal{AscendC::TPosition::VECIN, kUbCos, C::RopeDim};
    AscendC::LocalTensor<float> sinLocal{AscendC::TPosition::VECIN, kUbSin, C::RopeDim};
    AscendC::LocalTensor<bfloat16_t> norm{AscendC::TPosition::VECCALC, kUbB, C::HeadDim};
    AscendC::LocalTensor<float> stats{AscendC::TPosition::VECCALC, kUbStats, 8};
    AscendC::LocalTensor<uint8_t> packed{AscendC::TPosition::VECOUT, kUbCache, C::CacheRowBytes};
    AscendC::DataCopy(input, kvGm[token * C::HeadDim], C::HeadDim);
    AscendC::DataCopy(gamma, gammaGm, C::HeadDim);
    AscendC::DataCopy(cosLocal, cosGm[token * C::RopeDim], C::RopeDim);
    AscendC::DataCopy(sinLocal, sinGm[token * C::RopeDim], C::RopeDim);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    asc_vf_call<RmsStatsVf>(reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()), C::HeadDim / kFp32Lanes,
                            1.0f / static_cast<float>(C::HeadDim));
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<RmsApplyVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(norm.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ bfloat16_t*>(gamma.GetPhyAddr()),
                            reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr()), C::HeadDim / kFp32Lanes);
    AscendC::PipeBarrier<PIPE_V>();
    asc_vf_call<RopeInterleaveVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(norm.GetPhyAddr()) + C::NopeDim,
                                  reinterpret_cast<__ubuf__ float*>(cosLocal.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ float*>(sinLocal.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ bfloat16_t*>(norm.GetPhyAddr()) + C::NopeDim);
    AscendC::PipeBarrier<PIPE_V>();
    const int32_t slot = slotGm.GetValue(token);
    if (slot >= 0) {
        asc_vf_call<PackMxFp8CacheVf>(reinterpret_cast<__ubuf__ uint8_t*>(packed.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ bfloat16_t*>(norm.GetPhyAddr()));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(cacheGm[static_cast<uint64_t>(slot) * C::CacheRowBytes], packed, C::CacheRowBytes);
        AscendC::PipeBarrier<PIPE_MTE3>();
    }
}

template <class C>
__aicore__ inline void QPost(GM_ADDR workspace, GM_ADDR qbGamma, GM_ADDR cos, GM_ADDR sin, GM_ADDR q)
{
    if ASCEND_IS_AIV {
        const uint32_t vc = Dsv4Mla950::MxV1::VectorCoreIndex();
        const uint32_t vcCount = C::LogicalCores * AscendC::GetTaskRation();
        const uint32_t pairs = C::M * C::LocalHeads;
        AscendC::GlobalTensor<bfloat16_t> qbGm;
        AscendC::GlobalTensor<bfloat16_t> gammaGm;
        AscendC::GlobalTensor<float> cosGm;
        AscendC::GlobalTensor<float> sinGm;
        AscendC::GlobalTensor<bfloat16_t> qGm;
        qbGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace + C::WsQb));
        gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qbGamma));
        cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
        sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin));
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
        AscendC::LocalTensor<bfloat16_t> input{AscendC::TPosition::VECIN, Dsv4Mla950::MxV1::kUbA, C::HeadDim};
        AscendC::LocalTensor<bfloat16_t> gamma{AscendC::TPosition::VECIN, Dsv4Mla950::MxV1::kUbGamma, C::HeadDim};
        AscendC::LocalTensor<float> cosLocal{AscendC::TPosition::VECIN, Dsv4Mla950::MxV1::kUbCos, C::RopeDim};
        AscendC::LocalTensor<float> sinLocal{AscendC::TPosition::VECIN, Dsv4Mla950::MxV1::kUbSin, C::RopeDim};
        AscendC::LocalTensor<bfloat16_t> norm{AscendC::TPosition::VECOUT, Dsv4Mla950::MxV1::kUbB, C::HeadDim};
        AscendC::LocalTensor<float> stats{AscendC::TPosition::VECCALC, Dsv4Mla950::MxV1::kUbStats, 8};
        for (uint32_t pair = vc; pair < pairs; pair += vcCount) {
            const uint32_t token = pair / C::LocalHeads;
            AscendC::DataCopy(input, qbGm[pair * C::HeadDim], C::HeadDim);
            AscendC::DataCopy(gamma, gammaGm, C::HeadDim);
            AscendC::DataCopy(cosLocal, cosGm[token * C::RopeDim], C::RopeDim);
            AscendC::DataCopy(sinLocal, sinGm[token * C::RopeDim], C::RopeDim);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            // Keep the generic path on the production-main public RMSNorm
            // sequence: FP32 square accumulation, Reg::ReduceSum, then
            // exp(-0.5*ln(x)).
            asc_vf_call<Dsv4Mla950::MxV1::RmsStatsPublicVfPrecisionAligned>(
                reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr()),
                reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()), C::HeadDim / Dsv4Mla950::MxV1::kFp32Lanes,
                1.0f / static_cast<float>(C::HeadDim));
            AscendC::PipeBarrier<PIPE_V>();
            asc_vf_call<Dsv4Mla950::MxV1::RmsApplyVf>(reinterpret_cast<__ubuf__ bfloat16_t*>(norm.GetPhyAddr()),
                                                      reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
                                                      reinterpret_cast<__ubuf__ bfloat16_t*>(gamma.GetPhyAddr()),
                                                      reinterpret_cast<__ubuf__ float*>(stats.GetPhyAddr()),
                                                      C::HeadDim / Dsv4Mla950::MxV1::kFp32Lanes);
            AscendC::PipeBarrier<PIPE_V>();
            asc_vf_call<Dsv4Mla950::MxV1::RopeInterleaveVf>(
                reinterpret_cast<__ubuf__ bfloat16_t*>(norm.GetPhyAddr()) + C::NopeDim,
                reinterpret_cast<__ubuf__ float*>(cosLocal.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(sinLocal.GetPhyAddr()),
                reinterpret_cast<__ubuf__ bfloat16_t*>(norm.GetPhyAddr()) + C::NopeDim);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(qGm[pair * C::HeadDim], norm, C::HeadDim);
            // The next pair may reuse kUbA/kUbB on the same AIV.  A PIPE_MTE3
            // barrier orders writes only; it does not make a subsequent MTE2
            // wait for this pair's VECOUT -> GM transfer to finish.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
    }
}

template <uint32_t M, uint32_t TP, bool DirectUb = false, bool Prefetch = false>
__aicore__ inline void Run(GM_ADDR x, GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale, GM_ADDR wqb,
                           GM_ADDR wqbScale, GM_ADDR qGamma, GM_ADDR qbGamma, GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin,
                           GM_ADDR slotMapping, GM_ADDR q, GM_ADDR qr, GM_ADDR qrScale, GM_ADDR kvCache,
                           GM_ADDR workspace)
{
    using C = Config<M, TP>;
    static_assert(!DirectUb || (M == 8 && TP == 4), "new UB schedule is restricted to M8TP4");
    static_assert(!Prefetch || DirectUb, "prefetch belongs to the M8 UB path");
    QuantX<C>(x, workspace);
    AscendC::SyncAll<false>();
    FrontMatmul<C>(wqa, wqaScale, wkv, wkvScale, workspace);
    AscendC::SyncAll<false>();
    if ASCEND_IS_AIV {
        const uint32_t vc = Dsv4Mla950::MxV1::VectorCoreIndex();
        const uint32_t vcCount = C::LogicalCores * AscendC::GetTaskRation();
        if (vc < C::M)
            Qr<C>(workspace, qGamma, qr, qrScale, vc);
        if (vc >= C::M && vc < 2 * C::M)
            Kv<C>(workspace, kvGamma, cos, sin, slotMapping, kvCache, vc - C::M);
        (void)vcCount;
    }
    if constexpr (Prefetch) {
        // S3 has no matmul object alive. Use the same 16 x 64 KiB prefix
        // and NORMAL cache hint as M4TP4, while AIVs compute Qr/KV.
        Dsv4Mla950::MxV1::PrefetchWqbNzPerHeadGmToL1<64u * 1024u, AscendC::Te::CacheMode::CACHE_MODE_NORMAL>(wqb);
    }
    AscendC::SyncAll<false>();
    if constexpr (DirectUb) {
        // Each of 16 heads owns one AIC and two AIVs. The existing handshake
        // waits for FIX before the RINT BF16 cast, then acknowledges both AIVs.
        Dsv4Mla950::PhaseBMx::RunWqbNzL0cToUbIdentity<false, 256, 256, 2, false,
                                                      AscendC::Te::CacheMode::CACHE_MODE_NORMAL, 0, false, M>(
            qr, wqb, qrScale, wqbScale, workspace + C::WsQb);
        Dsv4Mla950::MxV1::QPostPersistentUbStagePrecisionAligned<false, false, false, M>(workspace, qbGamma, cos, sin,
                                                                                         q);
    } else if ASCEND_IS_AIC {
        const uint32_t core = Dsv4Mla950::MxV1::LogicalCoreIndex();
        Dsv4Mla950::MxV1::MxMatmulStripes<C::M, C::QLora, C::QWidth, 512, 256, 256, 64, 2, true>(
            qr, wqb, qrScale, wqbScale, workspace + C::WsQb, core, C::LogicalCores);
    }
    AscendC::SyncAll<false>();
    if constexpr (!DirectUb) {
        QPost<C>(workspace, qbGamma, cos, sin, q);
    }
    // Preserve all existing full-core barriers, including the final one.
    // Idle AICs/AIVs reach the same barriers as the active 16 head owners.
    AscendC::SyncAll<false>();
}

template <uint32_t M, uint32_t TP>
__aicore__ inline void RunSelected(GM_ADDR x, GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale, GM_ADDR wqb,
                                   GM_ADDR wqbScale, GM_ADDR qGamma, GM_ADDR qbGamma, GM_ADDR kvGamma, GM_ADDR cos,
                                   GM_ADDR sin, GM_ADDR slotMapping, GM_ADDR q, GM_ADDR qr, GM_ADDR qrScale,
                                   GM_ADDR kvCache, GM_ADDR workspace)
{
    if constexpr (M == 4 && TP == 4) {
        // Config<4,4> is the validated production instantiation.  It is
        // selected by the same M/TP dispatcher as every other variant,
        // but preserves the complete P21a direct-UB overlap schedule.
        Dsv4Mla950::MxV1::RunPrologueV1<
            /*Trace=*/false, /*PrefetchBytes=*/0,
            /*FrontTileN=*/64, /*QbTileN=*/512,
            /*FrontKL1=*/1024, /*QbKL1=*/256,
            /*QbBaseK=*/64, /*WeightNz=*/true,
            /*OverlapKvWithQb=*/false, /*QbViaUbGm=*/false,
            /*QbDirectUb=*/true, /*QbQpostOverlap=*/true,
            /*SkipMergedStageBarrier=*/false,
            /*FrontBaseK=*/512, /*FrontL1BufNum=*/2,
            /*SkipFinalBarrier=*/false, /*PreloadQpostGamma=*/false,
            /*FrontSplitK2=*/false, /*WkvViaUbGm=*/false,
            /*WkvDirect=*/false, /*ReuseQpostGamma=*/false,
            /*UseKvPackReciprocal=*/false,
            /*ClearOnlyKvPackPadding=*/false, /*SkipKvPackClamp=*/false,
            /*FrontRedistribute28=*/false, /*FrontWkvN128=*/false,
            /*FrontWkvBalanced6=*/false, /*FrontWqaBalanced20=*/false,
            /*FrontRedistribute28N32Bk1024=*/false,
            /*WqbHeadPrefetchBytes=*/0,
            /*WqbTensorPrefetchBytes=*/64u * 1024u,
            /*WqbPrefetchCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL,
            /*WqbDemandCacheMode=*/AscendC::Te::CacheMode::CACHE_MODE_NORMAL>(
            x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma, qbGamma, kvGamma, cos, sin, slotMapping, q, qr,
            qrScale, kvCache, workspace);
    } else if constexpr (M == 8 && TP == 4 && DSV4_MLA_M8TP4_MODE != 0) {
        Run<M, TP, true, (DSV4_MLA_M8TP4_MODE == 2)>(x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma, qbGamma,
                                                     kvGamma, cos, sin, slotMapping, q, qr, qrScale, kvCache,
                                                     workspace);
    } else {
        Run<M, TP>(x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma, qbGamma, kvGamma, cos, sin, slotMapping, q,
                   qr, qrScale, kvCache, workspace);
    }
}

template <uint32_t M>
__aicore__ inline void DispatchTp(uint32_t tp, GM_ADDR x, GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv, GM_ADDR wkvScale,
                                  GM_ADDR wqb, GM_ADDR wqbScale, GM_ADDR qGamma, GM_ADDR qbGamma, GM_ADDR kvGamma,
                                  GM_ADDR cos, GM_ADDR sin, GM_ADDR slotMapping, GM_ADDR q, GM_ADDR qr, GM_ADDR qrScale,
                                  GM_ADDR kvCache, GM_ADDR workspace)
{
    switch (tp) {
        case 4:
            RunSelected<M, 4>(x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma, qbGamma, kvGamma, cos, sin,
                              slotMapping, q, qr, qrScale, kvCache, workspace);
            break;
        case 8:
            RunSelected<M, 8>(x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma, qbGamma, kvGamma, cos, sin,
                              slotMapping, q, qr, qrScale, kvCache, workspace);
            break;
        default:
            break;
    }
}

__aicore__ inline void Dispatch(uint32_t m, uint32_t tp, GM_ADDR x, GM_ADDR wqa, GM_ADDR wqaScale, GM_ADDR wkv,
                                GM_ADDR wkvScale, GM_ADDR wqb, GM_ADDR wqbScale, GM_ADDR qGamma, GM_ADDR qbGamma,
                                GM_ADDR kvGamma, GM_ADDR cos, GM_ADDR sin, GM_ADDR slotMapping, GM_ADDR q, GM_ADDR qr,
                                GM_ADDR qrScale, GM_ADDR kvCache, GM_ADDR workspace)
{
    switch (m) {
        case 4:
            DispatchTp<4>(tp, x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma, qbGamma, kvGamma, cos, sin,
                          slotMapping, q, qr, qrScale, kvCache, workspace);
            break;
        case 8:
            DispatchTp<8>(tp, x, wqa, wqaScale, wkv, wkvScale, wqb, wqbScale, qGamma, qbGamma, kvGamma, cos, sin,
                          slotMapping, q, qr, qrScale, kvCache, workspace);
            break;
        default:
            break;
    }
}

} // namespace Dsv4Mla950::MxGeneric
