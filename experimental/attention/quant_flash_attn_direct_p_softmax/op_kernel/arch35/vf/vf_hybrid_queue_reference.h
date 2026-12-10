/* Included inside Mxfp4Api. State-only VF has no S read or P write. */
#if CRA_QROW64_HYBRID_ENABLE && CRA_QROW64_STATE_QUEUE_ENABLE
template <uint16_t Bank, bool First>
__simd_vf__ inline void StateHybridQueueVF()
{
    __ubuf__ uint8_t* common = (__ubuf__ uint8_t*)(uint64_t)Q64V20_COMMON_UB_BYTE_BASE;
    __ubuf__ uint8_t* indexes = common + Q64V20_INDEX_OFFSET;
    __ubuf__ half* raw = (__ubuf__ half*)(common + Q64V20_RAW_OFFSET + Bank * 1024U);
    __ubuf__ half* anchor = (__ubuf__ half*)(common + Q64V20_ANCHOR_OFFSET);
    __ubuf__ half* actual = (__ubuf__ half*)(uint64_t)CraHybrid::ActualBUb;
    __ubuf__ half* running = (__ubuf__ half*)(uint64_t)CraCubeRescale::RunningMaxUb;
    MaskReg all16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg low64 = CreateMask<half, MaskPattern::VL64>();
    MaskReg low128 = CreateMask<uint8_t, MaskPattern::VL128>();
    RegTensor<uint16_t> swapIndex, duplicateIndex;
    RegTensor<uint8_t> psIndex, psBytes;
    LoadAlign(swapIndex, (__ubuf__ uint16_t*)(indexes + 256U));
    LoadAlign(duplicateIndex, (__ubuf__ uint16_t*)(indexes + 512U));
    LoadAlign(psIndex, indexes + 768U);
    RegTensor<half> tileMax, pair, swapped, base, runMax, ref, rows, zero, one, gap, count;
    // This is exactly the original first-anchor pair reduction. The four
    // 128half vectors contain all8 groups' perquery E in the same raw order.
    LoadAlign(tileMax, raw);
    for (uint16_t p = 1U; p < 4U; ++p) {
        LoadAlign(pair, raw + p * 128U);
        Max(tileMax, tileMax, pair, all16);
    }
    Gather<half, uint16_t>(swapped, tileMax, swapIndex);
    Max(tileMax, tileMax, swapped, all16);
    Duplicate(zero, static_cast<half>(0));
    if constexpr (First) {
        StoreAlign(anchor, tileMax, low64);
        Adds(base, tileMax, static_cast<half>(-125.0f + CRA_UNIFORM_SHIFT), all16);
        StoreAlign(actual, base, low64);
        Adds(runMax, tileMax, static_cast<half>(0), all16);
        Adds(rows, zero, static_cast<half>(0), all16);
    } else {
        LoadAlign<half, LoadDist::DIST_US_B16>(base, actual);
        Gather<half, uint16_t>(base, base, duplicateIndex);
        LoadAlign<half, LoadDist::DIST_US_B16>(runMax, running);
        Gather<half, uint16_t>(runMax, runMax, duplicateIndex);
        Max(runMax, runMax, tileMax, all16);
        LoadAlign<half, LoadDist::DIST_US_B16>(ref, anchor);
        Gather<half, uint16_t>(ref, ref, duplicateIndex);
        Sub(gap, tileMax, ref, all16);
        Duplicate(one, static_cast<half>(1));
        MaskReg trigger;
        CompareScalar<half, CMPMODE::GE>(trigger, gap, static_cast<half>(CraHybrid::TriggerGap), all16);
        Select(rows, one, zero, trigger);
    }
#if !CRA_UB_LAZY_REFERENCE_ENABLE
    StoreAlign(running, runMax, low64);
#if CRA_UB_GUARD_FUSION_ENABLE
    if constexpr (First) {
        __ubuf__ half* snapshot = (__ubuf__ half*)(uint64_t)CraHybrid::SnapshotUb;
        StoreAlign(snapshot, tileMax, low64);
        StoreAlign(snapshot + 64U, runMax, low64);
    }
#endif
#endif
#if CRA_UB_SCALAR_GAP_ENABLE
    if constexpr (First)
        Duplicate(count, static_cast<half>(0));
    else
        Reduce<ReduceType::MAX>(count, gap, low64);
    MaskReg low1 = CreateMask<half, MaskPattern::VL1>();
    StoreAlign((__ubuf__ half*)(uint64_t)(CraHybrid::DecisionUb + Bank * 32U), count, low1);
#else
    Reduce<ReduceType::SUM>(count, rows, low64);
    RegTensor<int32_t> decision;
    Cast<int32_t, half, h2iZero>(decision, count, all16);
    MaskReg low8 = CreateMask<int32_t, MaskPattern::VL8>();
    StoreAlign((__ubuf__ int32_t*)(uint64_t)(CraHybrid::DecisionUb + Bank * 32U), decision, low8);
#endif
    // Same pair encoder as original FirstPscale; no recoding of FP4 P.
    for (uint16_t p = 0U; p < 4U; ++p) {
        LoadAlign(pair, raw + p * 128U);
        Sub(pair, pair, base, all16);
        Cast<uint8_t, half, castTraitZero>(psBytes, pair, all16);
        Gather(psBytes, psBytes, psIndex);
        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(common + Q64V20_PS_OFFSET + Bank * Q64V20_PS_BYTES + p * 32U,
                                                           psBytes, 5, low128);
    }
}
#endif
