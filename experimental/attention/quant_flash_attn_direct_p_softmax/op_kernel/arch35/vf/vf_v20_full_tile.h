// Exact original R67/V20 single-offset VF. Included inside Mxfp4Api.
#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_V20_FULL_TILE_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_VF_VF_V20_FULL_TILE_H_
template <uint16_t Bank, bool StoreRawK, bool FusePS, bool Cached = false
#if CRA_UB_GUARD_FUSION_ENABLE
          ,
          bool FusedGuard = false
#endif
          >
__simd_vf__ inline void DirectPQuery64V20VF(uint32_t scoreByteOffset)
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
        Reduce<ReduceType::MAX>(count, gap, low64);
        MaskReg low1 = CreateMask<half, MaskPattern::VL1>();
        StoreAlign((__ubuf__ half*)(uint64_t)(CraHybrid::DecisionUb + Bank * 32U), count, low1);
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
#endif
