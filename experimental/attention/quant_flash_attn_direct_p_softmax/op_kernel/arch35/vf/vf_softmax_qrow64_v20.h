/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_SOFTMAX_QROW64_V20_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_SOFTMAX_QROW64_V20_H_

#include "kernel_tensor.h"
#include "../cra_config.h"
#include "../cra_stage_debug.h"
#include "../cra_cube_rescale_layout.h"
#include "../cra_qrow64_ub_layout.h"
#include "vf_common_def.h"

#if !CRA_V20_ENABLE || !CRA_FIXPIPE_AFFINE_ENABLE || CRA_FIXPIPE_SCALE_VECTOR_ENABLE
#error Q64 candidate requires the selected V20 and Fixpipe affine scale path
#endif

namespace Mxfp4Api {
using namespace AscendC;
using namespace Reg;

// This private layout owns one fixed common UB region. S is selected by one
// byte offset and remains compact [KV256][Q64] on the executing AIV.
// ON removes rho0 and the extra static shift. OFF retains byte-exact R11.
constexpr int Q64V20_REFERENCE_SHIFT = CRA_QROW64_CUBE_RESCALE_ENABLE ? 0 : CRA_UNIFORM_SHIFT;
constexpr uint32_t Q64V20_P_BYTES = 8192U;
constexpr uint32_t Q64V20_PS_BYTES = 640U;
constexpr uint32_t Q64V20_PS_OFFSET = 16384U;
constexpr uint32_t Q64V20_RAW_OFFSET = 17664U;
constexpr uint32_t Q64V20_INDEX_OFFSET = 19712U;
constexpr uint32_t Q64V20_ANCHOR_OFFSET = 20736U;
constexpr uint32_t Q64V20_COMMON_BYTES = CraQ64Ub::CommonBytes;
constexpr uint32_t Q64V20_COMMON_UB_BYTE_BASE = CraQ64Ub::CommonBase;

__simd_vf__ inline void InitQuery64V20IndexesVF(__ubuf__ uint8_t* common)
{
    __ubuf__ uint8_t* indexes = common + Q64V20_INDEX_OFFSET;
    MaskReg low32 = CreateMask<uint8_t, MaskPattern::VL32>();
    MaskReg low64 = CreateMask<uint16_t, MaskPattern::VL64>();
    MaskReg all8 = CreateMask<uint8_t, MaskPattern::ALL>();
    RegTensor<uint8_t> lane8, base8, part8, odd8, one8;
    Arange((RegTensor<int8_t>&)lane8, 0);
    ShiftLefts(base8, lane8, static_cast<int16_t>(2), low32);
    for (uint16_t key = 0U; key < 8U; ++key) {
        Adds(part8, base8, static_cast<uint8_t>(key / 2U + 128U * (key % 2U)), low32);
        StoreAlign(indexes + key * 32U, part8, low32);
    }
    RegTensor<uint16_t> lane16;
    Arange((RegTensor<int16_t>&)lane16, 64);
    StoreAlign((__ubuf__ uint16_t*)(indexes + 256U), lane16, low64);
    Arange((RegTensor<int16_t>&)lane16, 0);
    StoreAlign((__ubuf__ uint16_t*)(indexes + 256U) + 64U, lane16, low64);
    ShiftLefts(lane16, lane16, static_cast<int16_t>(1), low64);
    StoreAlign((__ubuf__ uint16_t*)(indexes + 512U), lane16, low64);
    StoreAlign((__ubuf__ uint16_t*)(indexes + 512U) + 64U, lane16, low64);
    Duplicate(one8, static_cast<uint8_t>(1));
    And(odd8, lane8, one8, all8);
    ShiftLefts(odd8, odd8, static_cast<int16_t>(7), all8);
    ShiftRights(base8, lane8, static_cast<int16_t>(1), all8);
    ShiftLefts(base8, base8, static_cast<int16_t>(1), all8);
    Or(part8, base8, odd8, all8);
    StoreAlign(indexes + 768U, part8, all8);
}

// One 32-bit S byte offset. Fixed P/PS/anchor addresses and group coefficient
// follow this candidate's checked UB/Fixpipe contract, without a pointer tuple.
// This preserves the best kernel's V20 FP16 operations and signed FP4 code.
#include "vf_v20_tail_masks.h"
#include "vf_v20_full_tile.h"
template <uint16_t Bank, bool StoreRawK, bool FusePS, bool Cached = false
#if CRA_UB_GUARD_FUSION_ENABLE
          ,
          bool FusedGuard = false
#endif
          ,
          bool TailKeys = false, bool TailQueries = false>
__simd_vf__ inline void DirectPQuery64V20VF(uint32_t scoreByteOffset, uint16_t validKeys, uint16_t validQueries)
{
    __ubuf__ uint8_t* common = (__ubuf__ uint8_t*)(uint64_t)Q64V20_COMMON_UB_BYTE_BASE;
    __ubuf__ half* s = (__ubuf__ half*)(uint64_t)scoreByteOffset;
    const half groupScale = static_cast<half>(V19_2_INV_GROUP_STEP);
    static_assert(Bank < 2U, "Two independent local P/PS scratch banks");
    __ubuf__ uint8_t* pDest = common + Bank * Q64V20_P_BYTES;
    __ubuf__ uint8_t* psDest = common + Q64V20_PS_OFFSET + Bank * Q64V20_PS_BYTES;
    __ubuf__ half* rawK = (__ubuf__ half*)(common + Q64V20_RAW_OFFSET + Bank * 1024U);
    __ubuf__ uint8_t* indexes = common + Q64V20_INDEX_OFFSET;
    __ubuf__ half* anchor = (__ubuf__ half*)(common + Q64V20_ANCHOR_OFFSET);
    MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg all8 = CreateMask<uint8_t, MaskPattern::ALL>();
    MaskReg low64 = CreateMask<half, MaskPattern::VL64>();
    MaskReg low128 = CreateMask<uint8_t, MaskPattern::VL128>();
    RegTensor<half> c0, c1, c2, c3, n0, n1, n2, n3;
    RegTensor<half> currentMax, nextMax, swapped, linearBase, fixedAdjusted, psExponent;
    RegTensor<uint8_t> pIndex, psCarry, psOdd;
    RegTensor<uint16_t> swapIndex;
    RegTensor<int4x2_t> quant0, quant1, quant2, quant3;
    LoadAlign(pIndex, indexes);
    LoadAlign(swapIndex, (__ubuf__ uint16_t*)(indexes + 256U));
#if CRA_QROW64_HYBRID_ENABLE && !CRA_QROW64_STATE_QUEUE_ENABLE
    RegTensor<half> hybridTileMax;
    Duplicate(hybridTileMax, MIN_VALUE);
#endif
#if CRA_UB_GUARD_FUSION_ENABLE
    RegTensor<half> fusedTileMax;
    if constexpr (FusedGuard) {
        static_assert(StoreRawK && FusePS, "R58 steady Quant needs raw E and speculative PS");
        Duplicate(fusedTileMax, MIN_VALUE);
    }
#endif
    if constexpr (FusePS) {
        RegTensor<uint16_t> duplicateIndex;
        LoadAlign(duplicateIndex, (__ubuf__ uint16_t*)(indexes + 512U));
#if CRA_QROW64_HYBRID_ENABLE
        LoadAlign<half, LoadDist::DIST_US_B16>(fixedAdjusted, (__ubuf__ half*)(uint64_t)CraHybrid::ActualBUb);
#else
        LoadAlign<half, LoadDist::DIST_US_B16>(fixedAdjusted, anchor);
#endif
        Gather<half, uint16_t>(fixedAdjusted, fixedAdjusted, duplicateIndex);
#if !CRA_QROW64_CUBE_RESCALE_ENABLE && !CRA_QROW64_HYBRID_ENABLE
        Adds(fixedAdjusted, fixedAdjusted, static_cast<half>(-125.0f + Q64V20_REFERENCE_SHIFT), all16);
#endif
    }

    RegTensor<uint16_t> cachedIndex;
    if constexpr (Cached) {
        LoadAlign(cachedIndex, (__ubuf__ uint16_t*)(indexes + 512U));
        LoadAlign<half, LoadDist::DIST_US_B16>(currentMax, rawK);
        Gather<half, uint16_t>(currentMax, currentMax, cachedIndex);
    } else {
        Duplicate(currentMax, MIN_VALUE);
        for (uint16_t part = 0U; part < 4U; ++part) {
            const uint16_t offset = part * 512U;
            LoadAlign(c0, s + offset);
            LoadAlign(c1, s + offset + 128U);
            LoadAlign(c2, s + offset + 256U);
            LoadAlign(c3, s + offset + 384U);
            if constexpr (TailKeys)
                V20MaskFourKeyPairs(c0, c1, c2, c3, part * 8U, validKeys, MIN_VALUE, low64);
            Max(c0, c0, c1, all16);
            Max(c2, c2, c3, all16);
            Max(currentMax, currentMax, c0, all16);
            Max(currentMax, currentMax, c2, all16);
        }
        Gather<half, uint16_t>(swapped, currentMax, swapIndex);
        Max(currentMax, currentMax, swapped, all16);
        Muls(currentMax, currentMax, groupScale, all16);
        Truncate<half, RoundMode::CAST_CEIL>(currentMax, currentMax, all16);
    }

#if CRA_QROW64_HYBRID_ENABLE && !CRA_QROW64_STATE_QUEUE_ENABLE
#define Q64_HYBRID_COLLECT Max(hybridTileMax, hybridTileMax, currentMax, all16);
#elif CRA_UB_GUARD_FUSION_ENABLE
#define Q64_HYBRID_COLLECT \
    if constexpr (FusedGuard) { \
        Max(fusedTileMax, fusedTileMax, currentMax, all16); \
    }
#else
#define Q64_HYBRID_COLLECT
#endif
    // Compile-time groups avoid a runtime outer-loop condition nested in
    // the SIMD loop, and do not create reference-argument helper frames.
#define Q64_V20_GROUP(GROUP) \
    do { \
        constexpr uint16_t group = GROUP; \
        Q64_HYBRID_COLLECT \
        if constexpr (StoreRawK) { \
            StoreAlign(rawK + group * 64U, currentMax, low64); \
        } \
        if constexpr (FusePS) { \
            Sub(psExponent, currentMax, fixedAdjusted, all16); \
            if constexpr (group % 2U == 0U) { \
                Cast<uint8_t, half, castTraitZero>(psCarry, psExponent, all16); \
            } else { \
                Cast<uint8_t, half, castTraitOne>(psOdd, psExponent, all16); \
                Or(psOdd, psCarry, psOdd, all8); \
                StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(psDest + (group / 2U) * 32U, psOdd, 5, low128); \
            } \
        } \
        Muls(linearBase, currentMax, V19_2_GROUP_STEP, all16); \
        Adds(linearBase, linearBase, V19_2_CODE_OFFSET, all16); \
        Duplicate(nextMax, MIN_VALUE); \
        for (uint16_t part = 0U; part < 4U; ++part) { \
            if constexpr (group < 7U && !Cached) { \
                const uint16_t offsetNext = (group + 1U) * 2048U + part * 512U; \
                LoadAlign(n0, s + offsetNext); \
                LoadAlign(n1, s + offsetNext + 128U); \
                LoadAlign(n2, s + offsetNext + 256U); \
                LoadAlign(n3, s + offsetNext + 384U); \
                if constexpr (TailKeys) \
                    V20MaskFourKeyPairs(n0, n1, n2, n3, (group + 1U) * 32U + part * 8U, validKeys, MIN_VALUE, low64); \
                Max(n0, n0, n1, all16); \
                Max(n2, n2, n3, all16); \
                Max(nextMax, nextMax, n0, all16); \
                Max(nextMax, nextMax, n2, all16); \
            } \
            const uint16_t offset = group * 2048U + part * 512U; \
            LoadAlign(c0, s + offset); \
            LoadAlign(c1, s + offset + 128U); \
            LoadAlign(c2, s + offset + 256U); \
            LoadAlign(c3, s + offset + 384U); \
            Sub(c0, c0, linearBase, all16); \
            Sub(c1, c1, linearBase, all16); \
            Sub(c2, c2, linearBase, all16); \
            Sub(c3, c3, linearBase, all16); \
            CRA_STAGE_SAVE_MAPPING(offset, c0, c1, c2, c3, all16); \
            if constexpr (TailKeys) \
                V20MaskFourKeyPairs(c0, c1, c2, c3, group * 32U + part * 8U, validKeys, static_cast<half>(-8.0f), \
                                    low64); \
            Cast<int4x2_t, half, castTraitInt4Zero>(quant0, c0, all16); \
            Cast<int4x2_t, half, castTraitInt4One>(quant1, c1, all16); \
            Cast<int4x2_t, half, castTraitInt4Two>(quant2, c2, all16); \
            Cast<int4x2_t, half, castTraitInt4Three>(quant3, c3, all16); \
            Or((RegTensor<uint8_t>&)quant0, (RegTensor<uint8_t>&)quant0, (RegTensor<uint8_t>&)quant1, all8); \
            Or((RegTensor<uint8_t>&)quant2, (RegTensor<uint8_t>&)quant2, (RegTensor<uint8_t>&)quant3, all8); \
            Or((RegTensor<uint8_t>&)quant0, (RegTensor<uint8_t>&)quant0, (RegTensor<uint8_t>&)quant2, all8); \
            Gather((RegTensor<uint8_t>&)quant0, (RegTensor<uint8_t>&)quant0, pIndex); \
            StoreAlign(pDest + group * 1024U + part * 256U, (RegTensor<uint8_t>&)quant0, all8); \
        } \
        if constexpr (group < 7U) { \
            if constexpr (!Cached) { \
                Gather<half, uint16_t>(swapped, nextMax, swapIndex); \
                Max(currentMax, nextMax, swapped, all16); \
                Muls(currentMax, currentMax, groupScale, all16); \
                Truncate<half, RoundMode::CAST_CEIL>(currentMax, currentMax, all16); \
            } \
            if constexpr (Cached) { \
                LoadAlign<half, LoadDist::DIST_US_B16>(currentMax, rawK + (group + 1U) * 64U); \
                Gather<half, uint16_t>(currentMax, currentMax, cachedIndex); \
            } \
        } \
    } while (false)
    Q64_V20_GROUP(0U);
    Q64_V20_GROUP(1U);
    Q64_V20_GROUP(2U);
    Q64_V20_GROUP(3U);
    Q64_V20_GROUP(4U);
    Q64_V20_GROUP(5U);
    Q64_V20_GROUP(6U);
    Q64_V20_GROUP(7U);
#undef Q64_V20_GROUP
#undef Q64_HYBRID_COLLECT
#if CRA_UB_GUARD_FUSION_ENABLE
    if constexpr (FusedGuard) {
        RegTensor<half> prefix, reference, gap, rows, zero, one, count;
        RegTensor<uint16_t> duplicateIndex;
        LoadAlign(duplicateIndex, (__ubuf__ uint16_t*)(indexes + 512U));
#if !CRA_UB_LAZY_REFERENCE_ENABLE
        LoadAlign<half, LoadDist::DIST_US_B16>(prefix, (__ubuf__ half*)(uint64_t)CraCubeRescale::RunningMaxUb);
        Gather<half, uint16_t>(prefix, prefix, duplicateIndex);
        Max(prefix, prefix, fusedTileMax, all16);
        StoreAlign((__ubuf__ half*)(uint64_t)CraCubeRescale::RunningMaxUb, prefix, low64);
        __ubuf__ half* snapshot = (__ubuf__ half*)(uint64_t)(CraHybrid::SnapshotUb + Bank * CraHybrid::SnapshotBytes);
        StoreAlign(snapshot, fusedTileMax, low64);
        StoreAlign(snapshot + 64U, prefix, low64);
#endif
        LoadAlign<half, LoadDist::DIST_US_B16>(reference, anchor);
        Gather<half, uint16_t>(reference, reference, duplicateIndex);
        Sub(gap, fusedTileMax, reference, all16);
#if CRA_UB_SCALAR_GAP_ENABLE
        V20StoreDecision<Bank, TailQueries>(gap, low64, validQueries);
#else
        Duplicate(zero, static_cast<half>(0));
        Duplicate(one, static_cast<half>(1));
        MaskReg trigger;
        CompareScalar<half, CMPMODE::GE>(trigger, gap, static_cast<half>(CraHybrid::TriggerGap), all16);
        Select(rows, one, zero, trigger);
        Reduce<ReduceType::SUM>(count, rows, low64);
        RegTensor<int32_t> decision;
        Cast<int32_t, half, h2iZero>(decision, count, all16);
        MaskReg low8 = CreateMask<int32_t, MaskPattern::VL8>();
        StoreAlign((__ubuf__ int32_t*)(uint64_t)(CraHybrid::DecisionUb + Bank * 32U), decision, low8);
#endif
    }
#endif
#if CRA_QROW64_HYBRID_ENABLE && !CRA_QROW64_STATE_QUEUE_ENABLE
    // Only the eight already-computed local E maxima are collected; no new S
    // read and no second normal VF. Raw E supports a rare whole-PS rebase.
    RegTensor<half> hybridRunning, hybridRef, hybridGap, hybridRows, hybridZero, hybridOne, hybridCount;
    RegTensor<uint16_t> hybridDup;
    LoadAlign(hybridDup, (__ubuf__ uint16_t*)(indexes + 512U));
    Duplicate(hybridZero, static_cast<half>(0));
    Duplicate(hybridOne, static_cast<half>(1));
    if constexpr (FusePS) {
        LoadAlign<half, LoadDist::DIST_US_B16>(hybridRunning, (__ubuf__ half*)(uint64_t)CraCubeRescale::RunningMaxUb);
        Gather<half, uint16_t>(hybridRunning, hybridRunning, hybridDup);
        Max(hybridRunning, hybridRunning, hybridTileMax, all16);
        LoadAlign<half, LoadDist::DIST_US_B16>(hybridRef, anchor);
        Gather<half, uint16_t>(hybridRef, hybridRef, hybridDup);
        Sub(hybridGap, hybridTileMax, hybridRef, all16);
        MaskReg trigger;
        CompareScalar<half, CMPMODE::GE>(trigger, hybridGap, static_cast<half>(CraHybrid::TriggerGap), all16);
        Select(hybridRows, hybridOne, hybridZero, trigger);
    } else {
        Adds(hybridRunning, hybridTileMax, static_cast<half>(0), all16);
        Adds(hybridRows, hybridZero, static_cast<half>(0), all16);
    }
    StoreAlign((__ubuf__ half*)(uint64_t)CraCubeRescale::RunningMaxUb, hybridRunning, low64);
    Reduce<ReduceType::SUM>(hybridCount, hybridRows, low64);
    RegTensor<int32_t> hybridDecision;
    Cast<int32_t, half, h2iZero>(hybridDecision, hybridCount, all16);
    MaskReg low8 = CreateMask<int32_t, MaskPattern::VL8>();
    StoreAlign((__ubuf__ int32_t*)(uint64_t)(CraHybrid::DecisionUb + Bank * 32U), hybridDecision, low8);
#endif
}

__simd_vf__ inline void MakeQuery64V20AnchorVF(__ubuf__ uint8_t* common)
{
    MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg low64 = CreateMask<half, MaskPattern::VL64>();
    __ubuf__ half* rawK = (__ubuf__ half*)(common + Q64V20_RAW_OFFSET);
    __ubuf__ half* anchor = (__ubuf__ half*)(common + Q64V20_ANCHOR_OFFSET);
    RegTensor<half> maximum, pair, swapped;
    RegTensor<uint16_t> swapIndex;
    LoadAlign(swapIndex, (__ubuf__ uint16_t*)(common + Q64V20_INDEX_OFFSET + 256U));
    LoadAlign(maximum, rawK);
    for (uint16_t groupPair = 1U; groupPair < 4U; ++groupPair) {
        LoadAlign(pair, rawK + groupPair * 128U);
        Max(maximum, maximum, pair, all16);
    }
    Gather<half, uint16_t>(swapped, maximum, swapIndex);
    Max(maximum, maximum, swapped, all16);
    StoreAlign(anchor, maximum, low64);
}

__simd_vf__ inline void FirstQuery64V20PscaleVF(__ubuf__ uint8_t* common)
{
    MaskReg all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg low128 = CreateMask<uint8_t, MaskPattern::VL128>();
    __ubuf__ half* rawK = (__ubuf__ half*)(common + Q64V20_RAW_OFFSET);
    __ubuf__ half* anchor = (__ubuf__ half*)(common + Q64V20_ANCHOR_OFFSET);
    __ubuf__ uint8_t* indexes = common + Q64V20_INDEX_OFFSET;
    RegTensor<half> adjusted, exponent;
    RegTensor<uint16_t> duplicateIndex;
    RegTensor<uint8_t> psIndex, psBytes;
    LoadAlign(duplicateIndex, (__ubuf__ uint16_t*)(indexes + 512U));
    LoadAlign(psIndex, indexes + 768U);
    LoadAlign<half, LoadDist::DIST_US_B16>(adjusted, anchor);
    Gather<half, uint16_t>(adjusted, adjusted, duplicateIndex);
    Adds(adjusted, adjusted, static_cast<half>(-125.0f + Q64V20_REFERENCE_SHIFT), all16);
    for (uint16_t pair = 0U; pair < 4U; ++pair) {
        LoadAlign(exponent, rawK + pair * 128U);
        Sub(exponent, exponent, adjusted, all16);
        Cast<uint8_t, half, castTraitZero>(psBytes, exponent, all16);
        Gather(psBytes, psBytes, psIndex);
        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(common + Q64V20_PS_OFFSET + pair * 32U, psBytes, 5, low128);
    }
}

#include "vf_hybrid_reference.h"
#include "vf_hybrid_queue_reference.h"
#include "vf_ub_history.h"

#if CRA_QROW64_CUBE_RESCALE_ENABLE
constexpr CastTrait q64ToHalfUp = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_CEIL};
constexpr CastTrait q64HalfToFloatZero = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                          RoundMode::UNKNOWN};
constexpr CastTrait q64HalfToFloatOne = {RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
__simd_vf__ inline void InitCubeRescaleIdentityVF()
{
    // FP16 I64 in NZ16x16. Build two FP16 elements in each u32 lane.
    __ubuf__ uint32_t* out = (__ubuf__ uint32_t*)(uint64_t)CraCubeRescale::IdentityUb;
    MaskReg all = CreateMask<uint32_t, MaskPattern::ALL>();
    MaskReg diag0, diag1;
    RegTensor<uint32_t> lane, word, row, col, block, tmp, mask7, mask63;
    RegTensor<uint32_t> oneLo, oneHi, zero, lo, hi, result;
    Arange((RegTensor<int32_t>&)lane, 0);
    Duplicate(mask7, uint32_t(7));
    Duplicate(mask63, uint32_t(63));
    Duplicate(oneLo, uint32_t(0x3c00));
    Duplicate(oneHi, uint32_t(0x3c000000));
    Duplicate(zero, uint32_t(0));
    for (uint16_t chunk = 0U; chunk < 32U; ++chunk) {
        Adds(word, lane, uint32_t(chunk * 64U), all);
        ShiftRights(row, word, int16_t(3), all);
        And(row, row, mask63, all);
        ShiftRights(block, word, int16_t(9), all);
        ShiftLefts(block, block, int16_t(4), all);
        And(col, word, mask7, all);
        ShiftLefts(col, col, int16_t(1), all);
        Add(col, col, block, all);
        Compare<uint32_t, CMPMODE::EQ>(diag0, row, col, all);
        Adds(tmp, col, uint32_t(1), all);
        Compare<uint32_t, CMPMODE::EQ>(diag1, row, tmp, all);
        Select(lo, oneLo, zero, diag0);
        Select(hi, oneHi, zero, diag1);
        Or(result, lo, hi, all);
        StoreAlign(out + chunk * 64U, result, all);
    }
}

template <uint16_t Bank, bool First>
__simd_vf__ inline void CollectCubeRunningReferenceVF(uint32_t scoreByteOffset, uint32_t headroom)
{
    __ubuf__ uint8_t* common = (__ubuf__ uint8_t*)(uint64_t)Q64V20_COMMON_UB_BYTE_BASE;
    __ubuf__ half* s = (__ubuf__ half*)(uint64_t)scoreByteOffset;
    __ubuf__ half* raw = (__ubuf__ half*)(common + Q64V20_RAW_OFFSET + Bank * 1024U);
    __ubuf__ half* anchor = (__ubuf__ half*)(common + Q64V20_ANCHOR_OFFSET);
    __ubuf__ half* running = (__ubuf__ half*)(uint64_t)CraCubeRescale::RunningMaxUb;
    __ubuf__ uint8_t* indexes = common + Q64V20_INDEX_OFFSET;
    MaskReg all16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg low64 = CreateMask<half, MaskPattern::VL64>();
    MaskReg all32 = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<half> maximum, tileMax, c0, c1, c2, c3, swapped;
    RegTensor<half> oldBase, newBase, delta, runningMax;
    RegTensor<uint16_t> swapIndex, duplicateIndex;
    LoadAlign(swapIndex, (__ubuf__ uint16_t*)(indexes + 256U));
    LoadAlign(duplicateIndex, (__ubuf__ uint16_t*)(indexes + 512U));
    Duplicate(tileMax, MIN_VALUE);
    for (uint16_t group = 0U; group < 8U; ++group) {
        Duplicate(maximum, MIN_VALUE);
        for (uint16_t part = 0U; part < 4U; ++part) {
            const uint16_t offset = group * 2048U + part * 512U;
            LoadAlign(c0, s + offset);
            LoadAlign(c1, s + offset + 128U);
            LoadAlign(c2, s + offset + 256U);
            LoadAlign(c3, s + offset + 384U);
            Max(c0, c0, c1, all16);
            Max(c2, c2, c3, all16);
            Max(maximum, maximum, c0, all16);
            Max(maximum, maximum, c2, all16);
        }
        Gather<half, uint16_t>(swapped, maximum, swapIndex);
        Max(maximum, maximum, swapped, all16);
        Muls(maximum, maximum, static_cast<half>(V19_2_INV_GROUP_STEP), all16);
        Truncate<half, RoundMode::CAST_CEIL>(maximum, maximum, all16);
        StoreAlign(raw + group * 64U, maximum, low64);
        Max(tileMax, tileMax, maximum, all16);
    }
    if constexpr (First) {
        Adds(runningMax, tileMax, static_cast<half>(0), all16);
    } else {
        LoadAlign<half, LoadDist::DIST_US_B16>(oldBase, anchor);
        Gather<half, uint16_t>(oldBase, oldBase, duplicateIndex);
        LoadAlign<half, LoadDist::DIST_US_B16>(runningMax, running);
        Gather<half, uint16_t>(runningMax, runningMax, duplicateIndex);
        Max(runningMax, runningMax, tileMax, all16);
    }
    // Store the actual Pscale subtractor directly, rather than half(gmax+H)
    // followed by a second half -125. At large exponents the latter loses H.
    // FP32 target plus an upward FP16 cast guarantees B >= gmax+H-125.
    RegTensor<float> evenMax, oddMax, floatMax, unusedMax;
    Cast<float, half, q64HalfToFloatZero>(evenMax, runningMax, all16);
    Cast<float, half, q64HalfToFloatOne>(oddMax, runningMax, all16);
    Interleave(floatMax, unusedMax, evenMax, oddMax);
    Adds(floatMax, floatMax, static_cast<float>(headroom) - 125.0f, all32);
    Cast<half, float, q64ToHalfUp>(newBase, floatMax, all32);
    Gather<half, uint16_t>(newBase, newBase, duplicateIndex);
    if constexpr (First) {
        Adds(oldBase, newBase, static_cast<half>(0), all16);
    } else {
        Max(newBase, newBase, oldBase, all16);
    }
    StoreAlign(anchor, newBase, low64);
    StoreAlign(running, runningMax, low64);
    // oldBase/newBase are exactly the values read by the Pscale encoder.
    Sub(delta, oldBase, newBase, all16);
    Maxs(delta, delta, static_cast<half>(-127), all16);
    Adds(delta, delta, static_cast<half>(127), all16);
    RegTensor<int32_t> even, odd, exponent, unused, zero, lo, hi;
    Cast<int32_t, half, h2iZero>(even, delta, all16);
    Cast<int32_t, half, h2iOne>(odd, delta, all16);
    Interleave(exponent, unused, even, odd);
    ShiftLefts(exponent, exponent, int16_t(23), all32);
    Duplicate(zero, int32_t(0));
    Interleave(lo, hi, exponent, zero);
    __ubuf__ int32_t* alpha = (__ubuf__ int32_t*)(uint64_t)(CraCubeRescale::AlphaUb + Bank * 512U);
    StoreAlign(alpha, lo, all32);
    StoreAlign(alpha + 64U, hi, all32);
}

#endif
} // namespace Mxfp4Api
#endif
