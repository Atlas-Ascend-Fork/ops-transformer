/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file mhc_post_project.h
 * \brief
 */

#ifndef FUSED_MHC_POST_PROJECT_H
#define FUSED_MHC_POST_PROJECT_H

#include "c_api/asc_simd.h"

namespace FusedMhcPreNorm {
constexpr uint32_t kTokens = 8; // Physical token capacity; logical launches use 6 or 8.
constexpr uint32_t kStreams = 4;
constexpr uint32_t kWidth = 5120;
// Production numerical partition: 26 x 192 + 128. Extra physical Cubes
// split the coefficient N dimension, preserving K partition and reduction order.
constexpr uint32_t kSplits = 27;
constexpr uint32_t kTile = 192;
constexpr uint32_t kTail = 128;
constexpr uint32_t kPartialStride = kSplits * 64;
constexpr uint32_t kPartialBytes = 16 * kPartialStride * sizeof(float);
// Mode-2 notifications are paired within each MIX group, including helpers.
constexpr int64_t BLOCK_FLAG_POST_READY = 3;
constexpr int64_t INTER_FLAG_POST_DONE = 9;
constexpr int64_t BLOCK_FLAG_FINISH_READY = 8;

// ---- Unified on-chip memory layout (all-reduce mHC) ----
// The kernel entry declares ONE pool per on-chip space (UB / L1) and every
// stage carves its buffers from the pool by offsets.
// The AIV-wide reduce-done barrier orders the FP32 AR GM writes before
// PostProject MTE2 reads; the AIV MTE3->MTE2 hand-off protects UB reuse,
// while the AIC drains its prefetch MTE1 wave. MixedBarrier joins all AICs
// after FIX and then releases each group's AIVs for Finish. The stages
// overlay the same pool from offset 0,
// sized for their largest carve. Different template instances
// (W=kTile / kTail) share that same pool.
//
// 32B alignment contract: every carve boundary inside the UB pool is a
// multiple of 32B. This is enforced at compile time by static_assert for
// both W instantiations (MTE align-copy and UB bank geometry require it).
//
// EXCEPTION — r is carved OUTSIDE the AR-reusable prefix:
//   PostProject non-r carve (offset 0..kPostUbNoRBytes):
//     b | c | p | a | ss | zo | yo | nz
//   r carve (fixed base kPostUbNoRBytes, size 16*W*2):
//     lives beyond every AR-phase layout (peer/init/acc max 16896B) and
//     beyond the Finish carves, so writing r has NO pipeline dependency on
//     the AR phase data lifetime. A future early load of r can therefore
//     never collide with live AR data (see the README experiment log for
//     the r staging history).
constexpr uint32_t kPostUbNoRBytes = 4 * kTile * sizeof(float)                       // b (FP32 AR)
                                     + (16 * kTile + 4 * kTile) * sizeof(bfloat16_t) // zo yo
                                     + (64 + 16 + 16 + 8) * sizeof(float)            // c p a ss
                                     + 16 * 4 * kTile * sizeof(float);               // nz
// PostProject total (for the pool bound): non-r + r(kTile).
constexpr uint32_t kPostUbRegionBytes = kPostUbNoRBytes + 16 * kTile * 2;
static_assert(kPostUbNoRBytes % 32U == 0U, "r slice base must be 32B aligned");
static_assert(kPostUbRegionBytes % 32U == 0U, "PostProject UB region must be 32B aligned");
// L1 pool shared by the AIC and both producer AIVs of the same block:
//   l1x  [16, 4*W] fp32 NZ staging
//   l1w  4 streams x [32, W] fp32 fn staging
//   l1r  2 subs x [16, W] bf16 residual staging; the AIC loads both subs'
//        r tiles during the AR wave and pushes each sub's tile into that
//        AIV's dedicated r slice via asc_copy_l12ub (sub_blockid selects
//        the target AIV), publishing readiness with the mode-4 intra
//        signal INTRA_R_READY_ID — the scheme 24 pattern.
constexpr uint32_t kL1rBytes = 2 * 16 * kTile * 2;
constexpr uint32_t kL1PoolFloats = (16 + 32) * 4 * kTile + kL1rBytes / 4;
// Mode-4 intra-group sync IDs: the AIC signals AIV sub-block s with
// INTRA_R_READY_ID + 16*s; each AIV waits on the base ID (scheme 24 mapping).
constexpr int64_t INTRA_R_READY_ID = 5;
// The r path (GM->L1 load, MTE2 drain, L1->UB push, mode-4 notify) must
// COMPLETE inside PostProjectPrefetch, before PostProject consumes r: a
// variant that deferred the drain and the push to the Cube stage corrupted
// the AIVs' acc GM write-back at 8-rank. Keep the scheme 24 arrangement
// exactly — the explicit gm2l1 loop config and the immediate drain are part
// of the contract.

__simd_callee__ inline vector_float LoadPostBf16(__ubuf__ bfloat16_t* src, vector_bool mask)
{
    vector_bfloat16_t packed;
    vector_float value;
    asc_loadalign_unpack(packed, src);
    asc_bfloat162float(value, packed, mask, ASC_POSITION_EVEN);
    return value;
}

template <uint32_t W, uint16_t Out, bool Publish>
__simd_callee__ inline vector_float EmitPostProjectValue(vector_float value, vector_float mixed,
                                                         vector_float& squareAccumulator, __ubuf__ bfloat16_t* z,
                                                         __ubuf__ float* nz, __ubuf__ float* pre, vector_int32_t nzLane,
                                                         uint16_t token, uint32_t offset, vector_bool mask)
{
    vector_bfloat16_t packed;
    asc_float2bfloat16_rn(packed, value, mask, ASC_POSITION_EVEN);
    asc_bfloat162float(value, packed, mask, ASC_POSITION_EVEN);
    if constexpr (Publish) {
        asc_storealign_pack((__ubuf__ uint32_t*)(z + (token * 4 + Out) * W + offset), (vector_uint32_t)packed, mask);
    }
    vector_int32_t indices;
    asc_add_scalar(indices, nzLane, int32_t((Out * W + offset) * 16 + token * 8), mask);
    asc_scatter(nz, value, (vector_uint32_t)indices, mask);
    if constexpr (Publish) {
        vector_float product;
        asc_mul(product, value, value, mask);
        asc_add(squareAccumulator, squareAccumulator, product, mask);
        vector_float coefficient;
        asc_loadalign_brc_elem(coefficient, pre + token * 4 + Out);
        asc_mul(product, value, coefficient, mask);
        asc_add(mixed, mixed, product, mask);
    }
    return mixed;
}

// Exactly the production z -> BF16 -> FP32 round trip, followed by y and NZ scatter.
template <uint32_t W, uint16_t TokenBase, bool Publish>
__simd_vf__ inline void PostProjectVF(__ubuf__ bfloat16_t* r, __ubuf__ float* b, __ubuf__ float* comb,
                                      __ubuf__ float* post, __ubuf__ float* pre, __ubuf__ bfloat16_t* z,
                                      __ubuf__ bfloat16_t* y, __ubuf__ float* nz, __ubuf__ float* square)
{
    static_assert(W % 64U == 0U, "PostProjectVF W must be a multiple of 64");
    constexpr uint16_t kSegments = static_cast<uint16_t>(W / 64U);
    vector_bool full = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_int32_t hi;
    vector_int32_t lo;
    vector_int32_t seven;
    vector_int32_t nzLane;
    asc_shiftright_scalar(hi, lane, 3, full);
    asc_shiftleft_scalar(hi, hi, 7, full);
    asc_duplicate_scalar(seven, int32_t(7), full);
    asc_and(lo, lane, seven, full);
    asc_add(nzLane, hi, lo, full);
    // A pair is the logical double-buffer slot.  The caller launches this VF
    // twice (TokenBase=0 and TokenBase=2), allowing MTE3 to drain one pair
    // while PIPE_V computes the other pair.  The input tensors remain resident
    // in UB and are read-only, while each pair writes disjoint output lanes.
    for (uint16_t tokenOffset = 0; tokenOffset < 2; ++tokenOffset) {
        const uint16_t token = TokenBase + tokenOffset;
        vector_float square0;
        vector_float square1;
        vector_float square2;
        vector_float square3;
        if constexpr (Publish) {
            asc_duplicate_scalar(square0, 0.0f, full);
            asc_duplicate_scalar(square1, 0.0f, full);
            asc_duplicate_scalar(square2, 0.0f, full);
            asc_duplicate_scalar(square3, 0.0f, full);
        }
        for (uint16_t segment = 0; segment < kSegments; ++segment) {
            const uint32_t offset = segment * 64;
            vector_bool mask = full;
            vector_float bv;
            asc_loadalign(bv, b + token * W + offset);
            vector_float coefficient;
            vector_float value0;
            vector_float value1;
            vector_float value2;
            vector_float value3;
            asc_loadalign_brc_elem(coefficient, post + token * 4 + 0);
            asc_mul(value0, bv, coefficient, mask);
            asc_loadalign_brc_elem(coefficient, post + token * 4 + 1);
            asc_mul(value1, bv, coefficient, mask);
            asc_loadalign_brc_elem(coefficient, post + token * 4 + 2);
            asc_mul(value2, bv, coefficient, mask);
            asc_loadalign_brc_elem(coefficient, post + token * 4 + 3);
            asc_mul(value3, bv, coefficient, mask);
            vector_float mixed;
            asc_duplicate_scalar(mixed, 0.0f, full);
            for (uint16_t in = 0; in < 4; ++in) {
                vector_float rv = LoadPostBf16(r + (token * 4 + in) * W + offset, mask);
                asc_loadalign_brc_elem(coefficient, comb + token * 16 + in * 4 + 0);
                value0 = asc_fma(rv, coefficient, value0, mask);
                asc_loadalign_brc_elem(coefficient, comb + token * 16 + in * 4 + 1);
                value1 = asc_fma(rv, coefficient, value1, mask);
                asc_loadalign_brc_elem(coefficient, comb + token * 16 + in * 4 + 2);
                value2 = asc_fma(rv, coefficient, value2, mask);
                asc_loadalign_brc_elem(coefficient, comb + token * 16 + in * 4 + 3);
                value3 = asc_fma(rv, coefficient, value3, mask);
            }
            mixed =
                EmitPostProjectValue<W, 0, Publish>(value0, mixed, square0, z, nz, pre, nzLane, token, offset, mask);
            mixed =
                EmitPostProjectValue<W, 1, Publish>(value1, mixed, square1, z, nz, pre, nzLane, token, offset, mask);
            mixed =
                EmitPostProjectValue<W, 2, Publish>(value2, mixed, square2, z, nz, pre, nzLane, token, offset, mask);
            mixed =
                EmitPostProjectValue<W, 3, Publish>(value3, mixed, square3, z, nz, pre, nzLane, token, offset, mask);
            if constexpr (Publish) {
                vector_bfloat16_t packedY;
                asc_float2bfloat16_rn(packedY, mixed, mask, ASC_POSITION_EVEN);
                asc_storealign_pack((__ubuf__ uint32_t*)(y + token * W + offset), (vector_uint32_t)packedY, mask);
            }
        }
        if constexpr (Publish) {
            uint32_t oneCount = 1;
            vector_bool one = asc_update_mask_b32(oneCount);
            vector_float total;
            asc_duplicate_scalar(total, 0.0f, one);
            asc_mul_scalar(square0, square0, 1.0f / (4.0f * 5120.0f), full);
            asc_mul_scalar(square1, square1, 1.0f / (4.0f * 5120.0f), full);
            asc_mul_scalar(square2, square2, 1.0f / (4.0f * 5120.0f), full);
            asc_mul_scalar(square3, square3, 1.0f / (4.0f * 5120.0f), full);
            vector_float reduced;
            asc_reduce_sum(reduced, square0, full);
            asc_add(total, total, reduced, one);
            asc_reduce_sum(reduced, square1, full);
            asc_add(total, total, reduced, one);
            asc_reduce_sum(reduced, square2, full);
            asc_add(total, total, reduced, one);
            asc_reduce_sum(reduced, square3, full);
            asc_add(total, total, reduced, one);
            asc_storealign_1st(square, total, token);
        }
    }
}

// Keep the Cube M=8 input layout when the second AIV owns only tokens 4/5.
// Its second pair must publish zero NZ rows without touching absent GM rows.
template <uint32_t W>
__simd_vf__ inline void PadPostProjectPairVF(__ubuf__ float* nz)
{
    static_assert(W % 64U == 0U, "PadPostProjectPairVF W must be a multiple of 64");
    vector_bool full = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(int32_t(0));
    vector_int32_t hi;
    vector_int32_t lo;
    vector_int32_t seven;
    vector_int32_t nzLane;
    asc_shiftright_scalar(hi, lane, 3, full);
    asc_shiftleft_scalar(hi, hi, 7, full);
    asc_duplicate_scalar(seven, int32_t(7), full);
    asc_and(lo, lane, seven, full);
    asc_add(nzLane, hi, lo, full);
    vector_float zero;
    asc_duplicate_scalar(zero, 0.0f, full);
    for (uint16_t tokenOffset = 0; tokenOffset < 2; ++tokenOffset) {
        const uint16_t token = 2U + tokenOffset;
        for (uint16_t out = 0; out < 4; ++out) {
            for (uint16_t segment = 0; segment < W / 64U; ++segment) {
                const uint32_t offset = segment * 64U;
                vector_int32_t indices;
                asc_add_scalar(indices, nzLane, int32_t((out * W + offset) * 16U + token * 8U), full);
                asc_scatter(nz, zero, (vector_uint32_t)indices, full);
            }
        }
    }
}

// Loads this AIV's PostProject inputs from GM into the unified UB pool and
// runs the vector compute + write-backs. All carve offsets are 32B aligned:
//   b@0 | c | p | a | ss | zo | yo | nz | r@kPostUbNoRBytes (dedicated slice)
// The caller completes the MTE3->MTE2 hand-off and drains MTE2 before entry.
// r is NOT loaded here: the AIC has already pushed this AIV's r tile into
// the dedicated slice from L1 (PostProjectPrefetch); this AIV only waits
// the mode-4 intra signal before its VF consumes r.
template <uint32_t W>
__aicore__ inline void PostProjectVector(uint32_t block, uint32_t sub, __gm__ float* comb, __gm__ float* reduced,
                                         __gm__ float* post, __gm__ float* pre, __gm__ bfloat16_t* z,
                                         __gm__ bfloat16_t* y, __gm__ float* square, __cbuf__ float* l1x,
                                         __ubuf__ uint8_t* ubPool, bool publish, uint32_t tokenCount)
{
    const uint32_t validTokens = sub == 0U ? 4U : tokenCount - 4U;
    __ubuf__ bfloat16_t* r = reinterpret_cast<__ubuf__ bfloat16_t*>(ubPool + kPostUbNoRBytes);
    __ubuf__ float* b = reinterpret_cast<__ubuf__ float*>(ubPool);
    __ubuf__ float* c = b + 4 * W;
    __ubuf__ float* p = c + 64;
    __ubuf__ float* a = p + 16;
    __ubuf__ float* ss = a + 16;
    __ubuf__ bfloat16_t* zo = reinterpret_cast<__ubuf__ bfloat16_t*>(ss + 8);
    __ubuf__ bfloat16_t* yo = zo + 16 * W;
    __ubuf__ float* nz = reinterpret_cast<__ubuf__ float*>(yo + 4 * W);
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    // 3510 align-copy uses head-to-head byte strides in BOTH GM and UB.
    asc_copy_gm2ub_align(c, comb + sub * 64, sizeof(float) * validTokens * 16U);
    asc_copy_gm2ub_align(p, post + sub * 16, sizeof(float) * validTokens * 4U);
    if (publish) {
        asc_copy_gm2ub_align(a, pre + sub * 16, sizeof(float) * validTokens * 4U);
    }
    // Read the FP32 accumulation published by CalcCoreReduce. Its MTE3
    // writes precede the AIV-wide reduce-done arrive/wait in the entry kernel.
    asc_copy_gm2ub_align(b, reduced + sub * 4 * kWidth + block * kTile, validTokens, W * sizeof(float), 0, 0, false,
                         cache, kWidth * sizeof(float), W * sizeof(float));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // Mode 4 maps the AIC signal (INTRA_R_READY_ID + 16*sub) to this AIV
    // only. Block PIPE_V so the VF cannot consume a half-written r slice.
    asc_sync_intra_wait(PIPE_V, INTRA_R_READY_ID);
    // Two 2-token VF launches form a double-buffered V->MTE3 pipeline.  The
    // output layout is already token-major for z/y/square.  NZ is the only
    // non-contiguous output: each 16-block group contains four token slices,
    // so a pair is copied as two datablocks with a 14-datablock gap.  The
    // second pair therefore fills the other half of every NZ group in L1.
    constexpr uint16_t kNzBurstCount = static_cast<uint16_t>(4 * W / 8);
    constexpr auto storeCache = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    for (uint16_t pair = 0; pair < 2; ++pair) {
        const bool validPair = static_cast<uint32_t>(pair) * 2U < validTokens;
        if (!validPair) {
            asc_vf_call<PadPostProjectPairVF<W>>(nz);
        } else if (publish) {
            if (pair == 0) {
                asc_vf_call<PostProjectVF<W, 0, true>>(r, b, c, p, a, zo, yo, nz, ss);
            } else {
                asc_vf_call<PostProjectVF<W, 2, true>>(r, b, c, p, a, zo, yo, nz, ss);
            }
        } else {
            if (pair == 0) {
                asc_vf_call<PostProjectVF<W, 0, false>>(r, b, c, p, a, zo, yo, nz, ss);
            } else {
                asc_vf_call<PostProjectVF<W, 2, false>>(r, b, c, p, a, zo, yo, nz, ss);
            }
        }
        const event_t vfDone = static_cast<event_t>(EVENT_ID1 + pair);
        asc_sync_notify(PIPE_V, PIPE_MTE3, vfDone);
        asc_sync_wait(PIPE_V, PIPE_MTE3, vfDone);

        // Cube only consumes the NZ tile in L1.  This copy is issued before
        // the next pair's VF launch can finish, so MTE3 and PIPE_V overlap.
        constexpr uint32_t kTokenPairFloats = 2 * 8;
        __ubuf__ float* nzPair = nz + pair * kTokenPairFloats;
        asc_copy_ub2l1(l1x + sub * 32 + pair * kTokenPairFloats, nzPair, kNzBurstCount, 2, 14, 14);

        if (publish && validPair) {
            const uint32_t tokenOffset = static_cast<uint32_t>(pair) * 2U;
            asc_copy_ub2gm_align(z + sub * 16 * kWidth + tokenOffset * 4U * kWidth + block * kTile,
                                 zo + tokenOffset * 4U * W, 8, W * 2, storeCache, kWidth * 2, W * 2);
            asc_copy_ub2gm_align(y + sub * 4 * kWidth + tokenOffset * kWidth + block * kTile, yo + tokenOffset * W, 2,
                                 W * 2, storeCache, kWidth * 2, W * 2);
        }
    }
    // ss contains the valid two or four token reductions. Keep one aligned
    // transfer: the second pair starts at ss+2 (8B), which is not a valid
    // aligned-copy source address on 3510.
    if (publish) {
        asc_copy_ub2gm_align(square + block * kTokens + sub * 4, ss, validTokens * sizeof(float));
    }
    // Publish NZ and every GM output before the local AIC starts Cube work.
    asc_sync_block_arrive(PIPE_MTE3, BLOCK_FLAG_POST_READY);
}

// AIC-side early load, executed while the AIVs are still in the AR phase.
// The AIC owns both AIVs of this block. Following the scheme 24 pattern:
// 1. load both subs' r rows into L1 staging,
// 2. issue the four-stream fn ND2NZ prefetch,
// 3. drain the whole MTE2 wave (r + fn) into MTE1,
// 4. push each sub's r tile from L1 into that AIV's dedicated r slice via
//    asc_copy_l12ub (sub_blockid selects the target AIV),
// 5. publish both mode-4 intra signals so each AIV's VF may consume its r.
// Steps 3-5 must happen HERE (not in PostProjectCube): the mode-4 notify
// fires after the l12ub MTE1 copies, so each AIV waits for its r slice
// before the VF consumes it.
template <uint32_t W>
__aicore__ inline void PostProjectPrefetch(uint32_t block, __gm__ bfloat16_t* residual, __gm__ float* fn,
                                           __cbuf__ float* l1w, __cbuf__ uint8_t* l1r, __ubuf__ uint8_t* ubPool,
                                           uint32_t coeffStart, uint16_t coeffCount, uint32_t tokenCount)
{
    constexpr uint32_t rowBytes = W * sizeof(uint16_t);
    constexpr uint32_t burstLen = rowBytes / 32U;      // per-row 32B blocks
    constexpr uint32_t gmRowStride = kWidth * 2 / 32U; // head-to-head, 32B units
    const uint16_t sub1Rows = static_cast<uint16_t>((tokenCount - 4U) * kStreams);
    __ubuf__ uint8_t* rDst = ubPool + kPostUbNoRBytes;
    asc_set_gm2l1_loop_size(1, 1);
    // Sub 0 owns four tokens; sub 1 owns two or four. Preserve both staging
    // offsets while loading and pushing only the valid residual rows.
    // The high-dim overload's strides are head-to-head distances in 32B
    // units; packing rows back-to-back means dst_stride == burstLen.
    asc_copy_gm2l1(l1r, residual + block * kTile, 16, burstLen, asc_channel_pad_mode::NONE, gmRowStride, burstLen);
    asc_copy_gm2l1(l1r + 16U * rowBytes, residual + 16U * kWidth + block * kTile, sub1Rows, burstLen,
                   asc_channel_pad_mode::NONE, gmRowStride, burstLen);
    // fn four-stream ND2NZ prefetch.
    asc_set_gm2l1_nz_para((uint64_t(32) << 32) | (uint64_t(1) << 16) | 1);
    for (uint32_t hc = 0; hc < 4; ++hc) {
        asc_copy_gm2l1_nd2nz(l1w + hc * 32 * W, fn + coeffStart * 4 * kWidth + hc * kWidth + block * kTile,
                             4 * kWidth * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, coeffCount, W, 0,
                             false);
    }
    // Drain BOTH the residual and fn GM->L1 copies before pushing r to the
    // two AIV UB sub-blocks.
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    asc_copy_l12ub(rDst, l1r, 0, 1, 16U * rowBytes / 32U, 0, 0);
    asc_copy_l12ub(rDst, l1r + 16U * rowBytes, 1, 1, sub1Rows * rowBytes / 32U, 0, 0);
    // Mode 4 maps AIC IDs INTRA_R_READY_ID / INTRA_R_READY_ID+16 to AIV0/AIV1;
    // each AIV waits on the base ID (post-MTE1, so the l12ub pushes land first).
    asc_sync_intra_arrive(PIPE_MTE1, INTRA_R_READY_ID);
    asc_sync_intra_arrive(PIPE_MTE1, INTRA_R_READY_ID + 16);
}

// AIC-side Cube stage. The fn prefetch has already happened in
// PostProjectPrefetch (pre-barrier, including the r L1->UB push and its
// mode-4 notify); this function consumes the fn staging and runs the
// MMAD/Fixpipe path.
template <uint32_t W>
__aicore__ inline void PostProjectCube(uint32_t block, __gm__ float* partial, __cbuf__ float* l1x, __cbuf__ float* l1w,
                                       __ca__ float* l0a, __cb__ float* l0b, __cc__ float* l0c, uint32_t coeffStart,
                                       uint16_t coeffCount)
{
    // The kernel owns the widest ping-pong pools and shares them between the
    // kTile/kTail instantiations. Per-instantiation double L0B storage would
    // be 2*32*192 + 2*32*128 floats (80 KiB), over the 64 KiB L0B budget.
    // Each slot is reused only after the preceding MMAD releases it.
    asc_set_gm2l1_loop_size(1, 1);
    asc_set_l0c_copy_config(0, 0, false);
    asc_set_l0c_copy_channel_para(0);
    asc_enable_hf32();
    asc_set_hf32_round_mode(asc_hf32_round_mode::NEAREST_AWAY);
    // The pre-barrier MTE2 wave (r + fn GM->L1) was already drained inside
    // PostProjectPrefetch before the r L1->UB push; nothing left to wait.
    // Both local AIVs publish all PostProject writes with one per-group flag.
    // Gate L1->L0 copies; MMAD and FIX follow via their events.
    asc_sync_block_wait(PIPE_MTE1, BLOCK_FLAG_POST_READY);
    const uint8_t nFractals = static_cast<uint8_t>((coeffCount + 15) / 16);
    for (uint32_t hc = 0; hc < 4; ++hc) {
        const uint32_t slot = hc & 1U;
        // ready[slot] protects MMAD from reading an incompletely filled slot;
        // free[slot] protects MTE1 from overwriting a slot still read by MMAD.
        const event_t readyEvent = static_cast<event_t>(EVENT_ID1 + slot);
        const event_t freeEvent = static_cast<event_t>(EVENT_ID3 + slot);
        __ca__ float* l0aSlot = l0a + slot * 16 * W;
        __cb__ float* l0bSlot = l0b + slot * 32 * W;
        if (hc >= 2U) {
            asc_sync_wait(PIPE_M, PIPE_MTE1, freeEvent);
        }
        asc_copy_l12l0a(l0aSlot, l1x + hc * 16 * W, 0, 0, 1, W / 8, 1, 1);
        asc_copy_l12l0b(l0bSlot, l1w + hc * 32 * W, 0, 0, nFractals, W / 8, 2, nFractals);
        asc_sync_notify(PIPE_MTE1, PIPE_M, readyEvent);
        asc_sync_wait(PIPE_MTE1, PIPE_M, readyEvent);
        asc_mmad(l0c, l0aSlot, l0bSlot, 8, W, coeffCount,
                 hc < 3 ? asc_unit_flag_mode::ENABLE_KEEP : asc_unit_flag_mode::ENABLE_UPDATE, true, false, hc == 0);
        if (hc + 2U < 4U) {
            asc_sync_notify(PIPE_M, PIPE_MTE1, freeEvent);
        }
    }
    asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID5);
    asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID5);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2gm(partial + block * 64 + coeffStart, l0c, coeffCount, 8, kPartialStride, 16,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant,
                    asc_relu_pre_mode::NONE, false, true, false, false);
}

// All AICs join after their FIX writes. Each then releases its two AIVs.
// The earlier Post-ready flag covers all local AIV writes, including square,
// so this AIC-wide join also covers every PostProject GM input to Finish.
__aicore__ inline void MixedBarrier()
{
    if ASC_IS_AIC {
        asc_sync_inter_arrive(PIPE_FIX, INTER_FLAG_POST_DONE);
        // Keep the per-group release behind the completed AIC-wide join.
        asc_sync_inter_wait(PIPE_S, INTER_FLAG_POST_DONE);
        asc_sync_block_arrive(PIPE_FIX, BLOCK_FLAG_FINISH_READY);
    }
    if ASC_IS_AIV {
        // Also hold Scalar phase updates and no-Finish exits behind the join.
        asc_sync_block_wait(PIPE_S, BLOCK_FLAG_FINISH_READY);
    }
}
} // namespace FusedMhcPreNorm
#endif
