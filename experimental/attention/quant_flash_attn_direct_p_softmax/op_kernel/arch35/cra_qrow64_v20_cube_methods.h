/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
// Included inside QuantFlashAttnDirectPSoftmaxBlockCubeDn's public section.
#include "cra_stage_debug_cube.h"
#if CRA_QROW64_V20_ENABLE
#if CRA_QROW64_KS_WINDOW_ENABLE
__aicore__ inline void Q64V20PrefetchKScaleWindow(const RunInfo& first, uint32_t windowTiles)
{
    const uint32_t bank = first.curS2LoopIdx / 8U % 2U;
    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + bank);
    // P data uses only slots0..3. Two8KiB MX windows fit in unused slot4.
    const uint32_t byteOffset = 4U * L1_P_SIZE + bank * 8192U;
    FaL1Tensor<SCALE_T, L1Format::NZ> scale{
        .tensor = pL1Tensor.template ReinterpretCast<SCALE_T>()[byteOffset / sizeof(SCALE_T)],
        .rowCount = windowTiles * 256U};
    GmKvCoord coord{.bIdx = first.bIdx,
                    .n2Idx = first.n2Idx,
                    .s2Idx = first.s2Idx,
                    .dIdx = 0U,
                    .s2DealSize = windowTiles * 256U,
                    .dDealSize = constInfo.dSize / MXFP_GROUP_SIZE};
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
    const uint64_t remaining = first.actS2Size > first.s2Idx ? first.actS2Size - first.s2Idx : 0U;
    const uint32_t physicalRows = windowTiles * 256U;
    const uint32_t actualRows = remaining < physicalRows ? static_cast<uint32_t>(remaining) : physicalRows;
    if (actualRows < physicalRows) {
        // This 8KiB MX window is held by the credit acquired above.
        // Preserve its padded row stride and clear only a tail window;
        // its last GM rows must not cross into the following head.
        CraTailZeroL1(pL1Tensor[byteOffset], 8192U);
        coord.s2DealSize = actualRows;
    }
    if (actualRows != 0U) {
        copyKeyScaleGmToL1(scale, keyScaleGm, coord);
    }
#else
    copyKeyScaleGmToL1(scale, keyScaleGm, coord);
#endif
    // Existing K data-ready flags follow this DMA before any consumer.
}

__aicore__ inline void Q64V20SubmitKData(const RunInfo& info, uint32_t kSlot)
{
    WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kSlot);
    TileReadyCopyKLeaf(info, kSlot);
    SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kSlot);
}

__aicore__ inline void Q64V20LoadKScaleWindowLeaf(const RunInfo& info, uint32_t parity)
{
    LoadData2DParamsV2 data;
    data.mStartPosition = 0U;
    data.kStartPosition = 0U;
    data.mStep = 16U;
    data.kStep = 2U;
    data.srcStride = info.actSingleLoopS2SizeAlign / 16U;
    data.dstStride = 16U;
    data.ifTranspose = false;
    LoadData2DMxParams mx;
    mx.xStartPosition = 0U;
    mx.yStartPosition = 0U;
    mx.xStep = 16U;
    mx.yStep = 2U;
    mx.srcStride = 2U;
    mx.dstStride = 2U;
    const uint32_t scaleBank = info.curS2LoopIdx / 8U % 2U;
    const uint32_t scaleByteOffset = 4U * L1_P_SIZE + scaleBank * 8192U + info.curS2LoopIdx % 8U * 1024U;
    LoadData(qkL0BTensor[parity * 16384U].ReinterpretCast<QUANT_T>(),
             kvL1Tensor[parity * L1_KV_SIZE].ReinterpretCast<QUANT_T>(),
             pL1Tensor.template ReinterpretCast<SCALE_T>()[scaleByteOffset / sizeof(SCALE_T)], data, mx);
}
#endif

#if CRA_QROW64_CUBE_RESCALE_ENABLE
__aicore__ inline void Q64V20InitRescaleOutput(__gm__ uint8_t* out)
{
    // Fixed per-tile update needs no GM decision mailbox.
    (void)out;
}
#endif
__aicore__ inline void Q64V20BeginQuery(const RunInfo& info, uint32_t qSlot)
{
#if CRA_QROW64_CUBE_RESCALE_ENABLE
    // The two K read credits also cover every previous query's Q reader.
    // Acquire/release only at a query boundary; no steady-state rail barrier.
    for (uint32_t bank = 0U; bank < 2U; ++bank) {
        WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + bank);
        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + bank);
    }
#endif
    TileReadyBeginQuery(info, qSlot);
#if CRA_QROW64_FIXCFG_REUSE_ENABLE
    // All steady score copies use this same layout. Do not drain the
    // preceding rail's Fixpipe conversion before submitting the next S.
    // Final O/L copies retain their own generic Fixpipe configuration.
    SetFixpipeNz2ndFlag(1, 0, 0);
    PipeBarrier<PIPE_FIX>();
#endif
    for (uint32_t rail = 0U; rail < 2U; ++rail) {
        LoadData2DParamsV2 data;
        data.mStartPosition = 4U * rail;
        data.kStartPosition = 0U;
        data.mStep = 4U;
        data.kStep = 2U;
        data.srcStride = 8U;
        data.dstStride = 4U;
        data.ifTranspose = false;
        LoadData2DMxParams mx;
        mx.xStartPosition = 4U * rail;
        mx.yStartPosition = 0U;
        mx.xStep = 4U;
        mx.yStep = 2U;
        mx.srcStride = 2U;
        mx.dstStride = 2U;
        LoadData(qkL0ATensor[(CRA_QROW64_CUBE_RESCALE_ENABLE ? 0U : qSlot * 8192U) + rail * 4096U]
                     .ReinterpretCast<QUANT_T>(),
                 qL1Tensor[qSlot * L1_Q_SIZE].ReinterpretCast<QUANT_T>(),
                 qDescaleL1Tensor[qSlot * (L1_Q_DESCALE_SIZE / sizeof(SCALE_T))], data, mx);
    }
    SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qSlot);
}

__aicore__ inline void Q64V20LoadK(const RunInfo& info, uint32_t kParity)
{
    WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kParity);
    WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + kParity);
#if CRA_QROW64_KS_WINDOW_ENABLE
    Q64V20LoadKScaleWindowLeaf(info, kParity);
    if ((info.curS2LoopIdx + 1U) % 8U == 0U || info.isLastS2Loop) {
        // Release only after this window's final MTE1 MX reader.
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0 + info.curS2LoopIdx / 8U % 2U);
    }
#else
    TileReadyLoadKLeaf(info, 0U, 256U, kParity, kParity);
#endif
    SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + kParity);
    SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kParity);
}

__aicore__ inline void Q64V20IssueQK(const RunInfo& info, uint32_t kParity, uint32_t rail)
{
    if (rail == 0U) {
        WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + kParity);
    }
    // A rail may overwrite its C0 only after its preceding S read ends.
    // This credit is local to that rail; it never waits for the peer P.
    WaitFlag<HardEvent::FIX_M>(EVENT_ID0 + rail);
    MmadParams params;
    params.unitFlag = CRA_STAGE_DEBUG_ENABLE ? 0U : 3U;
    params.m = 64U;
    params.n = 256U;
    params.k = 128U;
    params.cmatrixInitVal = true;
    params.cmatrixSource = false;
    params.disableGemv = true;
    const uint32_t qSlot = info.mloop % 2U;
    Mmad(qkL0CTensor[rail * 16384U],
         qkL0ATensor[(CRA_QROW64_CUBE_RESCALE_ENABLE ? 0U : qSlot * 8192U) + rail * 4096U].ReinterpretCast<QUANT_T>(),
         qkL0BTensor[kParity * 16384U].ReinterpretCast<QUANT_T>(), params);
    if (rail == 1U) {
        // QB is the last reader of this read-only K parity bank.
        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + kParity);
    }
#if CRA_STAGE_DEBUG_ENABLE
    StageDebugQk(info, rail);
#endif
    const uint32_t slot = info.curS2LoopIdx % 3U;
    const uint32_t flag = 9U + slot + rail * 16U;
    CrossCoreWaitFlag<4, PIPE_FIX>(flag);
#if !CRA_QROW64_FIXCFG_REUSE_ENABLE
    SetFixpipeNz2ndFlag(1, 0, 0);
    PipeBarrier<PIPE_FIX>();
#endif
    LocalTensor<half> score(TPosition::VECCALC, slot * 32768U, 16384U);
    asc_copy_l0c2ub((__ubuf__ half*)score.GetPhyAddr(), (__cc__ COMPUTE_T*)qkL0CTensor[rail * 16384U].GetPhyAddr(), 256,
                    64, 64, 64, 0, rail, 0, (CRA_STAGE_DEBUG_ENABLE ? 0 : 3),
                    static_cast<uint64_t>(QuantMode_t::QF322F16_PRE), 0, false, false,
                    static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, 0, false, false, false, true);
    CrossCoreSetFlag<4, PIPE_FIX>(flag);
    SetFlag<HardEvent::FIX_M>(EVENT_ID0 + rail);
}

__aicore__ inline void Q64V20StageV(const RunInfo& info, uint32_t vSlot)
{
    const uint32_t parity = CRA_QROW64_CUBE_RESCALE_ENABLE ? 0U : info.curS2LoopIdx % 2U;
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID4 + parity);
    WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + vSlot);
    // One L0A V bank, guarded by its last reader (rail B PV).
    // GM-to-L1 prefetch keeps its independent two L1 slots.
    TileReadyLoadVLeaf(info, vSlot, parity);
    SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + vSlot);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID4 + parity);
}

#if CRA_QROW64_CUBE_RESCALE_ENABLE
__aicore__ inline void Q64V20BeginRescaleC(const RunInfo& info, uint32_t rail)
{
    const uint32_t bank = info.curS2LoopIdx % 2U;
    const uint32_t pFlag = 3U + bank + rail * 16U;
    if (info.isFirstS2Loop) {
#if !CRA_EVERY_TILE_OVERLAP
        CrossCoreWaitFlag<4, PIPE_MTE1>(pFlag);
#endif
        return;
    }
#if CRA_EVERY_TILE_OVERLAP
    // The previous PV publishes C with UnitFlag=3. Its paired Fixpipe
    // waits per fractal; the long P VF need not finish first.
    CrossCoreWaitFlag<4, PIPE_FIX>(14U + bank + rail * 16U);
#else
    CrossCoreWaitFlag<4, PIPE_FIX>(pFlag);
    SetFlag<HardEvent::M_FIX>(EVENT_ID0 + rail);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0 + rail);
#endif
    FixpipeParamsArch3510<CO2Layout::NZ> fp;
    fp.nSize = 64U;
    fp.mSize = 144U;
    fp.srcStride = 144U;
    fp.dstStride = 2304U;
    fp.quantPre = QuantMode_t::VQF322F16_PRE;
    fp.unitFlag = CRA_EVERY_TILE_OVERLAP ? 3U : 0U;
    fp.subBlockId = rail;
    LocalTensor<half> old(TPosition::A1, CraCubeRescale::ResultL1 + rail * CraCubeRescale::ResultBytes, 144U * 64U);
    LocalTensor<uint64_t> alpha(TPosition::A1, CraCubeRescale::AlphaL1 + rail * 1024U + bank * 512U, 64U);
    Fixpipe<half, float, CFG_NZ>(old, pvL0CTensor[rail * 9216U], alpha, fp);
    SetFlag<HardEvent::FIX_MTE1>(EVENT_ID0 + rail);
    // Generic Fixpipe configures tensor quantization and loop registers.
    // Re-establish the score export's immutable scalar coefficient/layout.
    PipeBarrier<PIPE_FIX>();
    union {
        float value;
        uint32_t bits;
    } coefficient;
    coefficient.value = Mxfp4Api::CraFixpipeAffineEll(constInfo.scaleValue);
    SetFixpipePreQuantFlag(static_cast<uint64_t>(coefficient.bits));
    SetFixpipeNz2ndFlag(1, 0, 0);
    asc_set_l0c2gm_channel_para(uint64_t(1) << 48);
}

__aicore__ inline void Q64V20RestoreC(const RunInfo& info, uint32_t rail)
{
    if (info.isFirstS2Loop)
        return;
    WaitFlag<HardEvent::FIX_MTE1>(EVENT_ID0 + rail);
    const uint32_t event = EVENT_ID0 + rail;
    WaitFlag<HardEvent::M_MTE1>(event);
    LocalTensor<half> scaled(TPosition::A1, CraCubeRescale::ResultL1 + rail * CraCubeRescale::ResultBytes, 144U * 64U);
    LocalTensor<half> scratchA(TPosition::A2, CraCubeRescale::ScratchA + rail * CraCubeRescale::ScratchABytes,
                               144U * 64U);
    LocalTensor<half> scratchB(TPosition::B2, CraCubeRescale::ScratchB, 4096U);
    LoadData2DParamsV2 d;
    d.mStartPosition = 0U;
    d.kStartPosition = 0U;
    d.mStep = 9U;
    d.kStep = 4U;
    d.srcStride = 9U;
    d.dstStride = 9U;
    d.ifTranspose = false;
    LoadData(scratchA, scaled, d);
    if (!cubeRestoreIdentityLoaded) {
        LocalTensor<half> identity(TPosition::B1, CraCubeRescale::IdentityL1 + rail * CraCubeRescale::IdentityStride,
                                   4096U);
        d.mStep = 4U;
        d.kStep = 4U;
        d.srcStride = 4U;
        d.dstStride = 4U;
        d.ifTranspose = true;
        LoadData(scratchB, identity, d);
        cubeRestoreIdentityLoaded = true;
    }
    SetFlag<HardEvent::MTE1_M>(event);
    WaitFlag<HardEvent::MTE1_M>(event);
    MmadParams m;
    m.m = 144U;
    m.n = 64U;
    m.k = 64U;
    m.cmatrixInitVal = true;
    m.cmatrixSource = false;
    m.unitFlag = CRA_EVERY_TILE_OVERLAP ? 2U : 0U;
    m.disableGemv = true;
    Mmad(pvL0CTensor[rail * 9216U], scratchA, scratchB, m);
    SetFlag<HardEvent::M_MTE1>(event);
}

#endif

#if CRA_QROW64_HYBRID_ENABLE
__aicore__ inline void Q64HybridPreparePV(const RunInfo& info, uint32_t pSlot, uint32_t rail)
{
    const uint32_t parity = info.curS2LoopIdx % 2U;
    const uint32_t vBank = CRA_QROW64_CUBE_RESCALE_ENABLE ? 0U : parity;
    if (rail == 0U) {
        if (info.isFirstS2Loop) {
            WaitFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
        }
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID4 + vBank);
    }
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID6 + rail);
    const uint32_t pFlag = 3U + parity + rail * 16U;
#if !CRA_QROW64_CUBE_RESCALE_ENABLE || CRA_EVERY_TILE_OVERLAP
    CrossCoreWaitFlag<4, PIPE_MTE1>(pFlag);
#endif
    LoadData2DParamsV2 data;
    data.mStartPosition = 0U;
    data.kStartPosition = 0U;
    data.mStep = 16U;
    data.kStep = 1U;
    data.srcStride = 16U;
    data.dstStride = 4U;
    data.ifTranspose = true;
    LoadData2DMxParams mx;
    mx.xStartPosition = 0U;
    mx.yStartPosition = 0U;
    mx.xStep = 4U;
    mx.yStep = 4U;
    mx.srcStride = 5U;
    mx.dstStride = 4U;
    const uint32_t pOffset = pSlot * L1_P_SIZE + rail * 8192U;
    const uint32_t psOffset = (pSlot * L1_P_DESCALE_SIZE + rail * 640U) / sizeof(SCALE_T);
    LoadData(pvL0BTensor[rail * 8192U].ReinterpretCast<QUANT_T>(), pL1Tensor[pOffset].ReinterpretCast<QUANT_T>(),
             pDescaleL1Tensor[psOffset], data, mx);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID6 + rail);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID6 + rail);
}
__aicore__ inline void Q64HybridCommitPV(const RunInfo& info, uint32_t pSlot, uint32_t rail, bool restart)
{
    const uint32_t parity = info.curS2LoopIdx % 2U;
    const uint32_t vBank = parity;
    // Unlike ordinary P data, rare diag/alpha remain live through restore.
    // Delay the existing bank-credit return until every L1 reader ended.
    CrossCoreSetFlag<4, PIPE_MTE1>(3U + parity + rail * 16U);
    MmadParams params;
#if CRA_QROW64_CUBE_RESCALE_ENABLE
    // Only intermediate PV is paired with the next old-C NZ export.
    // Final ROW_MAJOR export uses the explicit M->FIX completion fence.
    params.unitFlag = (CRA_EVERY_TILE_OVERLAP && !info.isLastS2Loop) ? 3U : 0U;
#else
    params.unitFlag = 0U;
#endif
    params.m = 144U;
    params.n = 64U;
    params.k = 256U;
    params.cmatrixInitVal = info.isFirstS2Loop || restart;
    params.cmatrixSource = false;
    params.disableGemv = true;
    Mmad(pvL0CTensor[rail * 9216U], pvL0ATensor[vBank * 18432U].ReinterpretCast<QUANT_T>(),
         pvL0BTensor[rail * 8192U].ReinterpretCast<QUANT_T>(), params);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID6 + rail);
    if (rail == 1U) {
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4 + vBank);
    }
#if CRA_STAGE_DEBUG_ENABLE
    StageDebugPv(info, rail);
#endif
    if (info.isLastS2Loop && rail == 1U) {
        SetFlag<HardEvent::M_FIX>(PV_L0C_EVENT0);
        WaitFlag<HardEvent::M_FIX>(PV_L0C_EVENT0);
        for (uint32_t outputRail = 0U; outputRail < 2U; ++outputRail) {
            // The final destination aliases rare dump scratch. A previous
            // merge must finish before this rail can overwrite it.
            Q64HybridWaitDumpReader(outputRail);
            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fp;
            fp.nSize = 64U;
            fp.mSize = 129U;
            fp.srcStride = 144U;
            fp.dstStride = 64U;
            fp.quantPre = QuantMode_t::NoQuant;
            fp.unitFlag = 0U;
            fp.dualDstCtl = 0U;
            fp.subBlockId = outputRail;
            LocalTensor<float> result(TPosition::VECCALC, 128U * 1024U, fp.mSize * 64U);
            Fixpipe<COMPUTE_T, COMPUTE_T, CFG_ROW_MAJOR_UB>(result, pvL0CTensor[outputRail * 9216U], fp);
            CrossCoreSetFlag<4, PIPE_FIX>(2U + outputRail * 16U);
        }
        SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
    }
}
#else
__aicore__ inline void Q64V20IssuePV(const RunInfo& info, uint32_t pSlot, uint32_t rail)
{
    const uint32_t parity = info.curS2LoopIdx % 2U;
    const uint32_t vBank = CRA_QROW64_CUBE_RESCALE_ENABLE ? 0U : parity;
    if (rail == 0U) {
        if (info.isFirstS2Loop) {
            WaitFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
        }
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID4 + vBank);
    }
    WaitFlag<HardEvent::M_MTE1>(EVENT_ID6 + rail);
    const uint32_t pFlag = 3U + parity + rail * 16U;
#if !CRA_QROW64_CUBE_RESCALE_ENABLE || CRA_EVERY_TILE_OVERLAP
    CrossCoreWaitFlag<4, PIPE_MTE1>(pFlag);
#endif
    LoadData2DParamsV2 data;
    data.mStartPosition = 0U;
    data.kStartPosition = 0U;
    data.mStep = 16U;
    data.kStep = 1U;
    data.srcStride = 16U;
    data.dstStride = 4U;
    data.ifTranspose = true;
    LoadData2DMxParams mx;
    mx.xStartPosition = 0U;
    mx.yStartPosition = 0U;
    mx.xStep = 4U;
    mx.yStep = 4U;
    mx.srcStride = 5U;
    mx.dstStride = 4U;
    const uint32_t pOffset = pSlot * L1_P_SIZE + rail * 8192U;
    const uint32_t psOffset = (pSlot * L1_P_DESCALE_SIZE + rail * 640U) / sizeof(SCALE_T);
    LoadData(pvL0BTensor[rail * 8192U].ReinterpretCast<QUANT_T>(), pL1Tensor[pOffset].ReinterpretCast<QUANT_T>(),
             pDescaleL1Tensor[psOffset], data, mx);
    CrossCoreSetFlag<4, PIPE_MTE1>(pFlag);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID6 + rail);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID6 + rail);
    MmadParams params;
#if CRA_QROW64_CUBE_RESCALE_ENABLE
    // Only intermediate PV is paired with the next old-C NZ export.
    // Final ROW_MAJOR export uses the explicit M->FIX completion fence.
    params.unitFlag = (CRA_EVERY_TILE_OVERLAP && !info.isLastS2Loop) ? 3U : 0U;
#else
    params.unitFlag = 0U;
#endif
    params.m = 144U;
    params.n = 64U;
    params.k = 256U;
    params.cmatrixInitVal = info.isFirstS2Loop;
    params.cmatrixSource = false;
    params.disableGemv = true;
    Mmad(pvL0CTensor[rail * 9216U], pvL0ATensor[vBank * 18432U].ReinterpretCast<QUANT_T>(),
         pvL0BTensor[rail * 8192U].ReinterpretCast<QUANT_T>(), params);
    SetFlag<HardEvent::M_MTE1>(EVENT_ID6 + rail);
    if (rail == 1U) {
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4 + vBank);
    }
#if CRA_STAGE_DEBUG_ENABLE
    StageDebugPv(info, rail);
#endif
    if (info.isLastS2Loop && rail == 1U) {
        SetFlag<HardEvent::M_FIX>(PV_L0C_EVENT0);
        WaitFlag<HardEvent::M_FIX>(PV_L0C_EVENT0);
        for (uint32_t outputRail = 0U; outputRail < 2U; ++outputRail) {
            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fp;
            fp.nSize = 64U;
            fp.mSize = 129U;
            fp.srcStride = 144U;
            fp.dstStride = 64U;
            fp.quantPre = QuantMode_t::NoQuant;
            fp.unitFlag = 0U;
            fp.dualDstCtl = 0U;
            fp.subBlockId = outputRail;
            LocalTensor<float> result(TPosition::VECCALC, 128U * 1024U, fp.mSize * 64U);
            Fixpipe<COMPUTE_T, COMPUTE_T, CFG_ROW_MAJOR_UB>(result, pvL0CTensor[outputRail * 9216U], fp);
            CrossCoreSetFlag<4, PIPE_FIX>(2U + outputRail * 16U);
        }
        SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
    }
}
#endif
#endif
