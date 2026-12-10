/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
// Included inside QuantFlashAttnDirectPSoftmaxBlockVectorDn's public section.
#if CRA_QROW64_V20_ENABLE
#if CRA_QROW64_HYBRID_ENABLE && CRA_QROW64_STATE_QUEUE_ENABLE
#include "cra_qrow64_queue_vector_methods.h"
#endif
__aicore__ inline void Q64V20ProduceQuery(const RunInfo& queryFirst, uint32_t tileCount)
{
#if CRA_QROW64_HYBRID_ENABLE && CRA_QROW64_STATE_QUEUE_ENABLE
    Q64QueueProduce(queryFirst, tileCount);
#elif CRA_QROW64_HYBRID_ENABLE
    LocalTensor<uint8_t> common(TPosition::VECCALC, Mxfp4Api::Q64V20_COMMON_UB_BYTE_BASE,
                                Mxfp4Api::Q64V20_COMMON_BYTES);
    const uint32_t rail = constInfo.subBlockIdx;
    for (uint32_t tile = 0U; tile < tileCount; ++tile) {
        const uint32_t bank = tile % 2U;
        const uint32_t pSlot = tile % 4U;
        const uint32_t sSlot = tile % 3U;
        const uint32_t pFlag = 3U + bank;
        CrossCoreWaitFlag<4, PIPE_V>(9U + sSlot);
        WaitFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + bank);
        __ubuf__ uint8_t* base = (__ubuf__ uint8_t*)common.GetPhyAddr();
        if (tile == 0U) {
            Mxfp4Api::DirectPQuery64V20VF<0U, true, false>(sSlot * 32768U);
            CrossCoreSetFlag<4, PIPE_V>(9U + sSlot);
            Mxfp4Api::MakeQuery64V20AnchorVF(base);
            Mxfp4Api::FirstQuery64V20PscaleVF(base);
            Mxfp4Api::InitHybridActualBaseVF();
        } else {
            if (bank == 0U)
                Mxfp4Api::DirectPQuery64V20VF<0U, true, true>(sSlot * 32768U);
            else
                Mxfp4Api::DirectPQuery64V20VF<1U, true, true>(sSlot * 32768U);
            CrossCoreSetFlag<4, PIPE_V>(9U + sSlot);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        LocalTensor<uint32_t> decision(TPosition::VECCALC, CraHybrid::DecisionUb + bank * 32U, 8U);
        const bool fallback = tile != 0U && decision.GetValue(0U) != 0U;
        CraScalarFallback::VectorPublish(bank, fallback);
        if (fallback) {
            if (!tileFallbackIdentityInitialized) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                Mxfp4Api::InitHybridStorageVF();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                LocalTensor<uint8_t> diagUb(TPosition::VECCALC, CraHybrid::DiagUb, CraHybrid::DiagBytes);
                for (uint32_t bank = 0U; bank < 2U; ++bank) {
                    LocalTensor<uint8_t> diagL1(TPosition::A1,
                                                CraHybrid::DiagL1 + (rail * 2U + bank) * CraHybrid::DiagBytes,
                                                CraHybrid::DiagBytes);
                    DataCopy(diagL1, diagUb, {1, 256, 0, 0});
                }
                LocalTensor<uint8_t> onesUb(TPosition::VECCALC, CraHybrid::OnesUb, CraHybrid::OnesBytes);
                LocalTensor<uint8_t> onesL1(TPosition::A1, CraHybrid::OnesL1 + rail * CraHybrid::OnesBytes,
                                            CraHybrid::OnesBytes);
                DataCopy(onesL1, onesUb, {1, 64, 0, 0});
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
                tileFallbackIdentityInitialized = true;
            }
#if CRA_HYBRID_RESTORE_BF16
            uint64_t bound = uint64_t(tileCount) * 256U * 9U;
            uint32_t logBound = 0U;
            uint64_t power = 1U;
            while (power < bound) {
                power <<= 1U;
                ++logBound;
            }
            const uint32_t headroom =
                logBound + 127U + CraHybrid::TriggerGap > 120U ? logBound + 127U + CraHybrid::TriggerGap - 120U : 0U;
#else
            const uint32_t headroom = CRA_HYBRID_FP16_HEADROOM_BITS;
#endif
            if (bank == 0U)
                Mxfp4Api::RebaseHybridReferenceVF<0U>(headroom);
            else
                Mxfp4Api::RebaseHybridReferenceVF<1U>(headroom);
        }
        SetFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + bank);
        WaitFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + bank);
        CrossCoreWaitFlag<4, PIPE_MTE3>(pFlag);
        if (fallback) {
            LocalTensor<uint64_t> alphaUb(TPosition::VECCALC, CraCubeRescale::AlphaUb + bank * 512U, 64U);
            LocalTensor<uint64_t> alphaL1(TPosition::A1, CraCubeRescale::AlphaL1 + rail * 1024U + bank * 512U, 64U);
            DataCopy(alphaL1, alphaUb, {1, 16, 0, 0});
            LocalTensor<uint8_t> diagUb(TPosition::VECCALC, CraHybrid::DiagUb + bank * 2048U, 2048U);
            LocalTensor<uint8_t> diagL1(TPosition::A1, CraHybrid::DiagL1 + (rail * 2U + bank) * CraHybrid::DiagBytes,
                                        CraHybrid::DiagBytes);
            DataCopy(diagL1, diagUb, {4, 16, 0, 64});
            // Packed UB payload has two2KiB banks. The same original
            // local P-bank MTE3_V credit guards its next VF overwrite.
        }
        DataCopy(pL1Tensor[pSlot * L1_P_SIZE + rail * 8192U], common[bank * Mxfp4Api::Q64V20_P_BYTES], {1, 256, 0, 0});
        DataCopy(pScaleL1[pSlot * SINGLE_PSCALE_SPACE_SIZE + rail * 640U],
                 common[Mxfp4Api::Q64V20_PS_OFFSET + bank * Mxfp4Api::Q64V20_PS_BYTES], {4, 4, 1, 1});
        CrossCoreSetFlag<4, PIPE_MTE3>(pFlag);
        SetFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + bank);
    }
    CrossCoreWaitFlag<4, PIPE_V>(2U);
    Q64V20ComputeOutput(queryFirst);
    CrossCoreSetFlag<4, PIPE_V>(1U);
#else
    LocalTensor<uint8_t> common(TPosition::VECCALC, Mxfp4Api::Q64V20_COMMON_UB_BYTE_BASE,
                                Mxfp4Api::Q64V20_COMMON_BYTES);
#if CRA_QROW64_CUBE_RESCALE_ENABLE
    // Borrow the inactive GMAX event only after consuming its initial
    // credit; return it once at the query boundary for FreeEventID.
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    if (!tileFallbackIdentityInitialized) {
        Mxfp4Api::InitCubeRescaleIdentityVF();
        LocalTensor<half> identityUb(TPosition::VECCALC, CraCubeRescale::IdentityUb, 4096U);
        LocalTensor<half> identityL1(
            TPosition::A1, CraCubeRescale::IdentityL1 + constInfo.subBlockIdx * CraCubeRescale::IdentityStride, 4096U);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(identityL1, identityUb, {1, 256, 0, 0});
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        tileFallbackIdentityInitialized = true;
    }
#endif
#if CRA_QROW64_CUBE_RESCALE_ENABLE
    // One fixed common offset for this query's entire KV traversal.
    // This is a declared reference headroom, not an additional rho multiply.
    uint32_t headroom = 0U;
    uint64_t bound = uint64_t(tileCount) * 256U * CRA_EVERY_TILE_V_ABS_BOUND * 3U;
    while (bound > 32768U) {
        ++headroom;
        bound = (bound + 1U) / 2U;
    }
#endif
    for (uint32_t tile = 0U; tile < tileCount; ++tile) {
        const uint32_t bank = tile % 2U;
        const uint32_t pSlot = tile % 4U;
        const uint32_t sSlot = tile % 3U;
        const uint32_t pFlag = 3U + bank;
        CrossCoreWaitFlag<4, PIPE_V>(9U + sSlot);
        WaitFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + bank);
        __ubuf__ uint8_t* base = (__ubuf__ uint8_t*)common.GetPhyAddr();
#if CRA_QROW64_CUBE_RESCALE_ENABLE
        if (tile == 0U) {
            Mxfp4Api::CollectCubeRunningReferenceVF<0U, true>(sSlot * 32768U, headroom);
        } else if (bank == 0U) {
            Mxfp4Api::CollectCubeRunningReferenceVF<0U, false>(sSlot * 32768U, headroom);
        } else {
            Mxfp4Api::CollectCubeRunningReferenceVF<1U, false>(sSlot * 32768U, headroom);
        }
#if CRA_EVERY_TILE_OVERLAP
        // Publish the small alpha table before the long P VF. The P-bank
        // credit also protects this alpha bank until Cube's previous read.
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        CrossCoreWaitFlag<4, PIPE_MTE3>(pFlag);
        if (tile != 0U) {
            LocalTensor<uint64_t> earlyAlphaUb(TPosition::VECCALC, CraCubeRescale::AlphaUb + bank * 512U, 64U);
            LocalTensor<uint64_t> earlyAlphaL1(
                TPosition::A1, CraCubeRescale::AlphaL1 + constInfo.subBlockIdx * 1024U + bank * 512U, 64U);
            DataCopy(earlyAlphaL1, earlyAlphaUb, {1, 16, 0, 0});
            // The old-C UB wait no longer serializes adjacent tiles.
            // Banked flags plus P credit prevent double-Set/token loss.
            CrossCoreSetFlag<4, PIPE_MTE3>(14U + bank);
        }
#endif
        if (bank == 0U) {
            Mxfp4Api::DirectPQuery64V20VF<0U, false, true, true>(sSlot * 32768U);
        } else {
            Mxfp4Api::DirectPQuery64V20VF<1U, false, true, true>(sSlot * 32768U);
        }
        CrossCoreSetFlag<4, PIPE_V>(9U + sSlot);
#else
        if (tile == 0U) {
            Mxfp4Api::DirectPQuery64V20VF<0U, true, false>(sSlot * 32768U);
            CrossCoreSetFlag<4, PIPE_V>(9U + sSlot);
            Mxfp4Api::MakeQuery64V20AnchorVF(base);
            Mxfp4Api::FirstQuery64V20PscaleVF(base);
        } else {
            if (bank == 0U) {
                Mxfp4Api::DirectPQuery64V20VF<0U, false, true>(sSlot * 32768U);
            } else {
                Mxfp4Api::DirectPQuery64V20VF<1U, false, true>(sSlot * 32768U);
            }
            CrossCoreSetFlag<4, PIPE_V>(9U + sSlot);
        }
#endif
        SetFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + bank);
        WaitFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + bank);
#if !CRA_QROW64_CUBE_RESCALE_ENABLE || !CRA_EVERY_TILE_OVERLAP
        CrossCoreWaitFlag<4, PIPE_MTE3>(pFlag);
#endif
        const uint32_t rail = constInfo.subBlockIdx;
#if CRA_QROW64_CUBE_RESCALE_ENABLE && !CRA_EVERY_TILE_OVERLAP
        if (tile != 0U) {
            LocalTensor<uint64_t> alphaUb(TPosition::VECCALC, CraCubeRescale::AlphaUb + bank * 512U, 64U);
            LocalTensor<uint64_t> alphaL1(TPosition::A1, CraCubeRescale::AlphaL1 + rail * 1024U + bank * 512U, 64U);
            DataCopy(alphaL1, alphaUb, {1, 16, 0, 0});
        }
#endif
        DataCopy(pL1Tensor[pSlot * L1_P_SIZE + rail * 8192U], common[bank * Mxfp4Api::Q64V20_P_BYTES], {1, 256, 0, 0});
        DataCopy(pScaleL1[pSlot * SINGLE_PSCALE_SPACE_SIZE + rail * 640U],
                 common[Mxfp4Api::Q64V20_PS_OFFSET + bank * Mxfp4Api::Q64V20_PS_BYTES], {4, 4, 1, 1});
        CrossCoreSetFlag<4, PIPE_MTE3>(pFlag);
        SetFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + bank);
    }
    CrossCoreWaitFlag<4, PIPE_V>(2U);
    Q64V20ComputeOutput(queryFirst);
#if CRA_QROW64_CUBE_RESCALE_ENABLE
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
#endif
    CrossCoreSetFlag<4, PIPE_V>(1U);
#endif
}

__aicore__ inline void Q64V20ComputeOutput(const RunInfo& queryFirst)
{
    WaitFlag<HardEvent::MTE3_V>(SYNC_ATTN_BUF_FLAG);
    PipeBarrier<PIPE_V>();
#if CRA_QROW64_HYBRID_ENABLE && CRA_QROW64_STATE_QUEUE_ENABLE
    if (ubHistoryValid)
        Mxfp4Api::FinalizeHybridHistoryVF();
#endif
#if CRA_STAGE_DEBUG_ENABLE
    StageDebugAccumulator(CraQ64Ub::ResultBase, CraStageDebug::FinalNumerator, CraStageDebug::FinalDenominator, true);
#endif
    Mxfp4Api::processOut<128>(attentionOutUB, mm2ResUB, localRowsumUB
#if CRA_STAGE_DEBUG_ENABLE
                              ,
                              stageDebugActive
#endif
    );
#if CRA_STAGE_DEBUG_ENABLE
    StageDebugNormalized();
#endif
    PipeBarrier<PIPE_V>();
    LocalTensor<OUT_T> output = attentionOutUB.template ReinterpretCast<OUT_T>();
    SetFlag<HardEvent::V_MTE3>(SYNC_ATTN_BUF_FLAG);
    WaitFlag<HardEvent::V_MTE3>(SYNC_ATTN_BUF_FLAG);
    GmCoord gmCoord;
    gmCoord.bIdx = queryFirst.bIdx;
    gmCoord.n2Idx = queryFirst.n2Idx;
    gmCoord.gS1Idx = queryFirst.gS1Idx + constInfo.subBlockIdx * 64U;
    gmCoord.dIdx = 0U;
    const uint32_t firstRow = static_cast<uint32_t>(constInfo.subBlockIdx) * 64U;
    const uint32_t remainingRows = queryFirst.actMSize > firstRow ? queryFirst.actMSize - firstRow : 0U;
    const uint32_t validRows = remainingRows < 64U ? remainingRows : 64U;
    gmCoord.gS1DealSize = validRows;
    gmCoord.dDealSize = constInfo.dSize;
    FaUbTensor<OUT_T> ubTensor{
        .tensor = output,
        .rowCount = validRows,
        .colCount = static_cast<uint32_t>(constInfo.dSize + AttentionCommon::BYTE_BLOCK / sizeof(OUT_T))};
    // Even an empty rail still consumes/publishes every normal credit.
    // Only its GM store is omitted; it never exits the query early.
    if (validRows != 0U)
        AttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
    SetFlag<HardEvent::MTE3_V>(SYNC_ATTN_BUF_FLAG);
}
#endif
