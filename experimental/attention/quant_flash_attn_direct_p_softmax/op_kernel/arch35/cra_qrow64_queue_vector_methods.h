// Included in the Vector class public section, R57 preserves the frozen R55 normal queue.
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
#define CRA_Q64_V20_LENGTH_ARGS , validKeys, validQueries
#define CRA_Q64_VALID_QUERY_ARG , validQueries
#define CRA_Q64_TAIL_TEMPLATE_ARG , TailKeys, TailQueries
#else
#define CRA_Q64_V20_LENGTH_ARGS
#define CRA_Q64_VALID_QUERY_ARG
#define CRA_Q64_TAIL_TEMPLATE_ARG
#endif
// Select outside the VF. The full-tile instantiation contains no key-mask
// branches; only the final partial tile needs the runtime mask machinery.
template <bool TailKeys, bool TailQueries>
__aicore__ static inline void Q64QueueQuantBody(uint32_t tile, uint32_t slot, uint32_t bank, uint16_t validKeys,
                                                uint16_t validQueries)
{
#if CRA_UB_GUARD_FUSION_ENABLE
    if (tile != 0U) {
        if (bank == 0U)
            Mxfp4Api::DirectPQuery64V20VF<0U, true, true, false, true CRA_Q64_TAIL_TEMPLATE_ARG>(
                slot * 32768U CRA_Q64_V20_LENGTH_ARGS);
        else
            Mxfp4Api::DirectPQuery64V20VF<1U, true, true, false, true CRA_Q64_TAIL_TEMPLATE_ARG>(
                slot * 32768U CRA_Q64_V20_LENGTH_ARGS);
    } else {
        Mxfp4Api::DirectPQuery64V20VF<0U, true, false, false, false CRA_Q64_TAIL_TEMPLATE_ARG>(
            slot * 32768U CRA_Q64_V20_LENGTH_ARGS);
    }
#else
    if (bank == 0U)
        Mxfp4Api::DirectPQuery64V20VF<0U, true, false, false, false CRA_Q64_TAIL_TEMPLATE_ARG>(
            slot * 32768U CRA_Q64_V20_LENGTH_ARGS);
    else
        Mxfp4Api::DirectPQuery64V20VF<1U, true, false, false, false CRA_Q64_TAIL_TEMPLATE_ARG>(
            slot * 32768U CRA_Q64_V20_LENGTH_ARGS);
#endif
}

template <bool TailKeys>
__aicore__ static inline void Q64QueueQuantRows(uint32_t tile, uint32_t slot, uint32_t bank, uint16_t validKeys,
                                                uint16_t validQueries)
{
    if (validQueries < 64U) {
        Q64QueueQuantBody<TailKeys, true>(tile, slot, bank, validKeys, validQueries);
    } else {
        Q64QueueQuantBody<TailKeys, false>(tile, slot, bank, validKeys, 64U);
    }
}

// Keep tail argument marshalling and its VF variants out of the normal
// caller frame. Only boundary tiles pay this ordinary Scalar call.
__aicore__ static __attribute__((noinline)) void Q64QueueQuantBoundary(uint32_t tile, uint32_t slot, uint32_t bank,
                                                                       uint16_t validKeys, uint16_t validQueries)
{
    if (validKeys < 256U) {
        Q64QueueQuantRows<true>(tile, slot, bank, validKeys, validQueries);
    } else {
        Q64QueueQuantBody<false, true>(tile, slot, bank, 256U, validQueries);
    }
}

__aicore__ inline void Q64QueueQuant(uint32_t tile, uint16_t validKeys, uint16_t validQueries)
{
    const uint32_t bank = tile % 2U;
    const uint32_t slot = tile % 3U;
#if CRA_STAGE_DEBUG_ENABLE
    StageDebugRawQk(tile, validKeys);
#endif
    CrossCoreWaitFlag<4, PIPE_V>(9U + slot);
#if CRA_STAGE_DEBUG_ENABLE
    StageDebugScores(tile, validKeys);
#endif
    WaitFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + bank);
    if (likely(validKeys == 256U && validQueries == 64U)) {
#if CRA_UB_GUARD_FUSION_ENABLE
        if (tile != 0U) {
            if (bank == 0U)
                Mxfp4Api::DirectPQuery64V20VF<0U, true, true, false, true>(slot * 32768U);
            else
                Mxfp4Api::DirectPQuery64V20VF<1U, true, true, false, true>(slot * 32768U);
        } else {
            Mxfp4Api::DirectPQuery64V20VF<0U, true, false>(slot * 32768U);
        }
#else
        if (bank == 0U)
            Mxfp4Api::DirectPQuery64V20VF<0U, true, false>(slot * 32768U);
        else
            Mxfp4Api::DirectPQuery64V20VF<1U, true, false>(slot * 32768U);
#endif
    } else {
        Q64QueueQuantBoundary(tile, slot, bank, validKeys, validQueries);
    }
#if CRA_STAGE_DEBUG_ENABLE
    StageDebugMapping(tile, validKeys);
#endif
    CrossCoreSetFlag<4, PIPE_V>(9U + slot);
}

__aicore__ inline void Q64QueueProduce(const RunInfo& queryFirst, uint32_t tileCount)
{
    LocalTensor<uint8_t> common(TPosition::VECCALC, Mxfp4Api::Q64V20_COMMON_UB_BYTE_BASE,
                                Mxfp4Api::Q64V20_COMMON_BYTES);
    const uint32_t rail = constInfo.subBlockIdx;
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
    const uint32_t firstRow = rail * 64U;
    const uint32_t remainingRows = queryFirst.actMSize > firstRow ? queryFirst.actMSize - firstRow : 0U;
    const uint16_t validQueries = remainingRows < 64U ? static_cast<uint16_t>(remainingRows) : 64U;
#endif
    // Hoist all query-invariant lengths out of the tile loop. Every
    // complete-query tile except the last has exactly 256 real keys.
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
    const uint16_t lastKeys = static_cast<uint16_t>((queryFirst.actS2Size - 1U) % 256U + 1U);
#else
    constexpr uint16_t validQueries = 64U;
    constexpr uint16_t lastKeys = 256U;
#endif
#if CRA_STAGE_DEBUG_ENABLE
    StageDebugBegin(queryFirst, tileCount);
#endif
    ubHistoryValid = false;
    if (tileCount != 0U)
        Q64QueueQuant(0U, tileCount == 1U ? lastKeys : 256U, validQueries);
    for (uint32_t tile = 0U; tile < tileCount; ++tile) {
        const uint32_t bank = tile % 2U;
        const uint32_t pSlot = tile % 4U;
        const uint32_t pFlag = 3U + bank;
        if (tile == 0U)
            Mxfp4Api::StateHybridQueueVF<0U, true>();
#if !CRA_UB_GUARD_FUSION_ENABLE
        else if (bank == 0U)
            Mxfp4Api::StateHybridQueueVF<0U, false>();
        else
            Mxfp4Api::StateHybridQueueVF<1U, false>();
#endif
#if CRA_STAGE_DEBUG_ENABLE
        StageDebugState(tile);
#endif
        const bool skipFirst = CRA_HYBRID_SKIP_FIRST_SS && tile == 0U;
        if (!skipFirst)
            SetFlag<HardEvent::V_S>(EVENT_ID2);
        // Current state-ready is ahead of future Quant in V queue. MTE3
        // can publish current P/PS during that future arithmetic.
        SetFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + bank);
        if (!CRA_STAGE_DEBUG_ENABLE && tile + 1U < tileCount) {
            Q64QueueQuant(tile + 1U, tile + 2U == tileCount ? lastKeys : 256U, validQueries);
        }
        bool fallback = false;
        if (!skipFirst) {
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
#if CRA_UB_SCALAR_GAP_ENABLE
            // Positive IEEE half encodings preserve numeric ordering.
            // Signed bits reject every negative gap, including -0/-Inf.
            LocalTensor<int16_t> decision(TPosition::VECCALC, CraHybrid::DecisionUb + bank * 32U, 16U);
            fallback = tile != 0U && decision.GetValue(0U) >= int16_t(0x4c00);
#else
            LocalTensor<uint32_t> decision(TPosition::VECCALC, CraHybrid::DecisionUb + bank * 32U, 8U);
            fallback = tile != 0U && decision.GetValue(0U) != 0U;
#endif
        }
        // Consume initial State ready exactly once even when rare needs a
        // second producer (Rebase) on a separate event.
        WaitFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + bank);
        if (fallback) {
            uint64_t bound = uint64_t(tileCount) * 256U * 9U;
            uint32_t logBound = 0U;
            uint64_t power = 1U;
            while (power < bound) {
                power <<= 1U;
                ++logBound;
            }
            const uint32_t headroom =
                logBound + 127U + CraHybrid::TriggerGap > 120U ? logBound + 127U + CraHybrid::TriggerGap - 120U : 0U;

#if CRA_UB_GUARD_FUSION_ENABLE
            // The speculative next Quant already ran on V. Rebase uses
            // only current R_i, repairs both PS and next decision, and
            // leaves next k unmaterialized until its own Scalar decision.
            if (!CRA_STAGE_DEBUG_ENABLE && tile + 1U < tileCount) {
                if (bank == 0U)
                    Mxfp4Api::RebaseHybridHistoryReferenceVF<0U, true, true>(headroom CRA_Q64_VALID_QUERY_ARG);
                else
                    Mxfp4Api::RebaseHybridHistoryReferenceVF<1U, true, true>(headroom CRA_Q64_VALID_QUERY_ARG);
            } else {
                if (bank == 0U)
                    Mxfp4Api::RebaseHybridHistoryReferenceVF<0U, true, false>(headroom CRA_Q64_VALID_QUERY_ARG);
                else
                    Mxfp4Api::RebaseHybridHistoryReferenceVF<1U, true, false>(headroom CRA_Q64_VALID_QUERY_ARG);
            }
#else
            if (bank == 0U)
                Mxfp4Api::RebaseHybridHistoryReferenceVF<0U>(headroom CRA_Q64_VALID_QUERY_ARG);
            else
                Mxfp4Api::RebaseHybridHistoryReferenceVF<1U>(headroom CRA_Q64_VALID_QUERY_ARG);
#endif
            // Consume the earlier State/Quant token above exactly once;
            // this separate rare token covers the final current PS write.
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        }
#if CRA_STAGE_DEBUG_ENABLE
        StageDebugState(tile);
#endif
        CrossCoreWaitFlag<4, PIPE_MTE3>(pFlag);
        DataCopy(pL1Tensor[pSlot * L1_P_SIZE + rail * 8192U], common[bank * Mxfp4Api::Q64V20_P_BYTES], {1, 256, 0, 0});
        DataCopy(pScaleL1[pSlot * SINGLE_PSCALE_SPACE_SIZE + rail * 640U],
                 common[Mxfp4Api::Q64V20_PS_OFFSET + bank * Mxfp4Api::Q64V20_PS_BYTES], {4, 4, 1, 1});
        CrossCoreSetFlag<4, PIPE_MTE3>(pFlag);
        SetFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + bank);
        // Normal data work is already submitted before Scalar SS traffic.
        if (!skipFirst)
            CraScalarFallback::VectorPublish(bank, fallback);
        if (fallback) {
            // P/PS and SS are already published: Cube can produce the
            // old-C dump without waiting for this Vector consumer.
            CrossCoreWaitFlag<4, PIPE_V>(CraHybrid::DumpReadyFlag);
            if (ubHistoryValid)
                Mxfp4Api::MergeHybridHistoryVF<true>();
            else
                Mxfp4Api::MergeHybridHistoryVF<false>();
#if CRA_STAGE_DEBUG_ENABLE
            StageDebugAccumulator(CraHybrid::HistoryUb, CraStageDebug::HistoryMerge, CraStageDebug::HistoryMerge);
#endif
            CrossCoreSetFlag<4, PIPE_V>(CraHybrid::MergeAckFlag);
            ubHistoryValid = true;
        }
#if CRA_STAGE_DEBUG_ENABLE
        StageDebugPv(tile);
        if (tile + 1U < tileCount) {
            Q64QueueQuant(tile + 1U, tile + 2U == tileCount ? lastKeys : 256U, validQueries);
        }
#endif
    }
    CrossCoreWaitFlag<4, PIPE_V>(2U);
    Q64V20ComputeOutput(queryFirst);
    CrossCoreSetFlag<4, PIPE_V>(1U);
}
#undef CRA_Q64_V20_LENGTH_ARGS
#undef CRA_Q64_VALID_QUERY_ARG
#undef CRA_Q64_TAIL_TEMPLATE_ARG
