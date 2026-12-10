/* R57 helpers, included inside Mxfp4Api after the exact V20/State bodies. */
#if CRA_QROW64_HYBRID_ENABLE && CRA_QROW64_STATE_QUEUE_ENABLE
template <uint16_t Bank
#if CRA_UB_GUARD_FUSION_ENABLE
          ,
          bool RepairSpeculation = false, bool HasNext = false
#endif
          >
__simd_vf__ inline void RebaseHybridHistoryReferenceVF(uint32_t headroom, uint16_t validQueries = 64U)
{
    __ubuf__ uint8_t* common = (__ubuf__ uint8_t*)(uint64_t)Q64V20_COMMON_UB_BYTE_BASE;
    __ubuf__ uint8_t* indexes = common + Q64V20_INDEX_OFFSET;
    __ubuf__ half* anchor = (__ubuf__ half*)(common + Q64V20_ANCHOR_OFFSET);
    __ubuf__ half* actual = (__ubuf__ half*)(uint64_t)CraHybrid::ActualBUb;
    MaskReg all16 = CreateMask<half, MaskPattern::ALL>();
    MaskReg low64 = CreateMask<half, MaskPattern::VL64>();
    MaskReg all32 = CreateMask<float, MaskPattern::ALL>();
    RegTensor<uint16_t> duplicateIndex;
    LoadAlign(duplicateIndex, (__ubuf__ uint16_t*)(indexes + 512U));
    RegTensor<half> running, oldBase, newBase;
#if CRA_UB_LAZY_REFERENCE_ENABLE
    // Quant has preserved all eight raw E groups; only the rare path reduces
    // them again. Quiet rows retain both reference and actual B unchanged.
    __ubuf__ half* currentRaw = (__ubuf__ half*)(common + Q64V20_RAW_OFFSET + Bank * 1024U);
    RegTensor<half> pairMax, swappedMax, previousAnchor, gapToAnchor;
    RegTensor<uint16_t> swapIndex;
    LoadAlign(swapIndex, (__ubuf__ uint16_t*)(indexes + 256U));
    LoadAlign(running, currentRaw);
    for (uint16_t pair = 1U; pair < 4U; ++pair) {
        LoadAlign(pairMax, currentRaw + pair * 128U);
        Max(running, running, pairMax, all16);
    }
    Gather<half, uint16_t>(swappedMax, running, swapIndex);
    Max(running, running, swappedMax, all16);
    LoadAlign<half, LoadDist::DIST_US_B16>(previousAnchor, anchor);
    Gather<half, uint16_t>(previousAnchor, previousAnchor, duplicateIndex);
    Sub(gapToAnchor, running, previousAnchor, all16);
    MaskReg rowTrigger;
    CompareScalar<half, CMPMODE::GE>(rowTrigger, gapToAnchor, static_cast<half>(CraHybrid::TriggerGap), all16);
    Select(running, running, previousAnchor, rowTrigger);
#elif CRA_UB_GUARD_FUSION_ENABLE
    if constexpr (RepairSpeculation) {
        LoadAlign<half, LoadDist::DIST_US_B16>(
            running, (__ubuf__ half*)(uint64_t)(CraHybrid::SnapshotUb + Bank * CraHybrid::SnapshotBytes + 128U));
    } else {
        LoadAlign<half, LoadDist::DIST_US_B16>(running, (__ubuf__ half*)(uint64_t)CraCubeRescale::RunningMaxUb);
    }
#else
    LoadAlign<half, LoadDist::DIST_US_B16>(running, (__ubuf__ half*)(uint64_t)CraCubeRescale::RunningMaxUb);
#endif
#if !CRA_UB_LAZY_REFERENCE_ENABLE
    Gather<half, uint16_t>(running, running, duplicateIndex);
#endif
    LoadAlign<half, LoadDist::DIST_US_B16>(oldBase, actual);
    Gather<half, uint16_t>(oldBase, oldBase, duplicateIndex);
    StoreAlign(anchor, running, low64);
    RegTensor<float> even, odd, runningF, unused, oldF, newF;
    Cast<float, half, hybridH2FZero>(even, running, all16);
    Cast<float, half, hybridH2FOne>(odd, running, all16);
    Interleave(runningF, unused, even, odd);
    Adds(runningF, runningF, static_cast<float>(headroom) - 125.0f, all32);
    Cast<half, float, hybridF2HUp>(newBase, runningF, all32);
    Gather<half, uint16_t>(newBase, newBase, duplicateIndex);
#if CRA_UB_LAZY_REFERENCE_ENABLE
    Select(newBase, newBase, oldBase, rowTrigger);
#endif
    StoreAlign(actual, newBase, low64);
    Cast<float, half, hybridH2FZero>(even, oldBase, all16);
    Cast<float, half, hybridH2FOne>(odd, oldBase, all16);
    Interleave(oldF, unused, even, odd);
    Cast<float, half, hybridH2FZero>(even, newBase, all16);
    Cast<float, half, hybridH2FOne>(odd, newBase, all16);
    Interleave(newF, unused, even, odd);
    RegTensor<float> delta;
    Sub(delta, oldF, newF, all32);
    StoreAlign((__ubuf__ float*)(uint64_t)CraHybrid::DeltaUb, delta, all32);

    // P FP4 bytes are unchanged; regenerate every PS group using the actual
    // newly rounded common B, including groups before the triggering group.
    RegTensor<uint8_t> psIndex, psBytes;
    RegTensor<half> psExponent;
    LoadAlign(psIndex, indexes + 768U);
    __ubuf__ half* raw = (__ubuf__ half*)(common + Q64V20_RAW_OFFSET + Bank * 1024U);
    MaskReg low128 = CreateMask<uint8_t, MaskPattern::VL128>();
    for (uint16_t pair = 0U; pair < 4U; ++pair) {
        LoadAlign(psExponent, raw + pair * 128U);
        Sub(psExponent, psExponent, newBase, all16);
        Cast<uint8_t, half, castTraitZero>(psBytes, psExponent, all16);
        Gather(psBytes, psBytes, psIndex);
        StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(
            common + Q64V20_PS_OFFSET + Bank * Q64V20_PS_BYTES + pair * 32U, psBytes, 5, low128);
    }
#if CRA_UB_GUARD_FUSION_ENABLE
    if constexpr (RepairSpeculation && HasNext) {
        constexpr uint16_t NextBank = 1U - Bank;
        __ubuf__ half* nextRaw = (__ubuf__ half*)(common + Q64V20_RAW_OFFSET + NextBank * 1024U);
#if CRA_UB_LAZY_REFERENCE_ENABLE
        RegTensor<half> nextMax, nextSwapped;
        Duplicate(nextMax, MIN_VALUE);
#endif
        for (uint16_t pair = 0U; pair < 4U; ++pair) {
            LoadAlign(psExponent, nextRaw + pair * 128U);
#if CRA_UB_LAZY_REFERENCE_ENABLE
            Max(nextMax, nextMax, psExponent, all16);
#endif
            Sub(psExponent, psExponent, newBase, all16);
            Cast<uint8_t, half, castTraitZero>(psBytes, psExponent, all16);
            Gather(psBytes, psBytes, psIndex);
            StoreAlign<uint8_t, DataCopyMode::DATA_BLOCK_COPY>(
                common + Q64V20_PS_OFFSET + NextBank * Q64V20_PS_BYTES + pair * 32U, psBytes, 5, low128);
        }
        // Re-evaluate only next guard after the current anchor changed. This
        // does not commit its B or write any next k into shared DeltaUb.
        RegTensor<half> gap, rows, zeroH, oneH, count;
#if CRA_UB_LAZY_REFERENCE_ENABLE
        Gather<half, uint16_t>(nextSwapped, nextMax, swapIndex);
        Max(nextMax, nextMax, nextSwapped, all16);
#else
        RegTensor<half> nextMax;
        LoadAlign<half, LoadDist::DIST_US_B16>(
            nextMax, (__ubuf__ half*)(uint64_t)(CraHybrid::SnapshotUb + NextBank * CraHybrid::SnapshotBytes));
        Gather<half, uint16_t>(nextMax, nextMax, duplicateIndex);
#endif
        Sub(gap, nextMax, running, all16);
#if CRA_UB_SCALAR_GAP_ENABLE
        if (validQueries == 64U)
            V20StoreDecision<NextBank, false>(gap, low64, 64U);
        else
            V20StoreDecision<NextBank, true>(gap, low64, validQueries);
#else
        Duplicate(zeroH, static_cast<half>(0));
        Duplicate(oneH, static_cast<half>(1));
        MaskReg trigger;
        CompareScalar<half, CMPMODE::GE>(trigger, gap, static_cast<half>(CraHybrid::TriggerGap), all16);
        Select(rows, oneH, zeroH, trigger);
        Reduce<ReduceType::SUM>(count, rows, low64);
        RegTensor<int32_t> decision;
        Cast<int32_t, half, h2iZero>(decision, count, all16);
        MaskReg low8 = CreateMask<int32_t, MaskPattern::VL8>();
        StoreAlign((__ubuf__ int32_t*)(uint64_t)(CraHybrid::DecisionUb + NextBank * 32U), decision, low8);
#endif
    }
#endif
}

template <bool HasHistory>
__simd_vf__ inline void MergeHybridHistoryVF()
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> delta, step0, step1, step2, remaining, zero;
    LoadAlign(delta, (__ubuf__ float*)(uint64_t)CraHybrid::DeltaUb);
    Duplicate(zero, 0.0f);
    MaskReg discarded;
    CompareScalar<float, CMPMODE::LE>(discarded, delta, -278.0f, all);
    Maxs(step0, delta, -126.0f, all);
    Mins(step0, step0, 127.0f, all);
    Sub(remaining, delta, step0, all);
    Maxs(step1, remaining, -126.0f, all);
    Mins(step1, step1, 127.0f, all);
    Sub(step2, remaining, step1, all);
    // Discarded rows have true FP32 RNE zero for every finite old value. Use
    // harmless normal1 coefficients before selecting zero, never a NaN bitset.
    Select(step0, zero, step0, discarded);
    Select(step1, zero, step1, discarded);
    Select(step2, zero, step2, discarded);
    RegTensor<int32_t> bits;
    RegTensor<float> factor0, factor1, factor2;
    Adds(step0, step0, 127.0f, all);
    Cast<int32_t, float, hybridF2IZero>(bits, step0, all);
    ShiftLefts(bits, bits, int16_t(23), all);
    Adds(factor0, (RegTensor<float>&)bits, 0.0f, all);
    Adds(step1, step1, 127.0f, all);
    Cast<int32_t, float, hybridF2IZero>(bits, step1, all);
    ShiftLefts(bits, bits, int16_t(23), all);
    Adds(factor1, (RegTensor<float>&)bits, 0.0f, all);
    Adds(step2, step2, 127.0f, all);
    Cast<int32_t, float, hybridF2IZero>(bits, step2, all);
    ShiftLefts(bits, bits, int16_t(23), all);
    Adds(factor2, (RegTensor<float>&)bits, 0.0f, all);
    __ubuf__ float* chunk = (__ubuf__ float*)(uint64_t)CraQ64Ub::ResultBase;
    __ubuf__ float* history = (__ubuf__ float*)(uint64_t)CraHybrid::HistoryUb;
    for (uint16_t feature = 0U; feature < 129U; ++feature) {
        RegTensor<float> current, old;
        LoadAlign(current, chunk + feature * 64U);
        if constexpr (HasHistory) {
            LoadAlign(old, history + feature * 64U);
            // H and C share the exact actual B and disjoint key sets.
            // The declared total-N/headroom bound also bounds H+C before
            // scaling (<2^121 including the conservative FP32 error margin).
            Add(current, current, old, all);
        }
        Mul(current, current, factor0, all);
        Mul(current, current, factor1, all);
        Mul(current, current, factor2, all);
        Select(current, zero, current, discarded);
        StoreAlign(history + feature * 64U, current, all);
    }
}

__simd_vf__ inline void FinalizeHybridHistoryVF()
{
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    __ubuf__ float* chunk = (__ubuf__ float*)(uint64_t)CraQ64Ub::ResultBase;
    __ubuf__ float* history = (__ubuf__ float*)(uint64_t)CraHybrid::HistoryUb;
    for (uint16_t feature = 0U; feature < 129U; ++feature) {
        RegTensor<float> current, old;
        LoadAlign(current, chunk + feature * 64U);
        LoadAlign(old, history + feature * 64U);
        Add(current, current, old, all);
        StoreAlign(chunk + feature * 64U, current, all);
    }
}
#endif
