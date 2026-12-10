/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
// Included inside QuantFlashAttnDirectPSoftmaxBlockCubeDn. R57 never reloads old C to Cube.
#if CRA_QROW64_V20_ENABLE && CRA_QROW64_HYBRID_ENABLE
__aicore__ inline void Q64HybridWaitDumpReader(uint32_t rail)
{
    if (ubHistoryDumpPending[rail]) {
        CrossCoreWaitFlag<4, PIPE_FIX>(CraHybrid::MergeAckFlag + rail * 16U);
        ubHistoryDumpPending[rail] = false;
    }
}

__aicore__ inline void Q64HybridExportOldC(const RunInfo& info, uint32_t rail)
{
    if (info.isFirstS2Loop)
        return;
    // Result/Rowsum are a single reusable129x64 FP32 dump. Only its old
    // reader is awaited; the new merge never delays current PV startup.
    Q64HybridWaitDumpReader(rail);
    const uint32_t event = EVENT_ID2 + rail;
    SetFlag<HardEvent::M_FIX>(event);
    WaitFlag<HardEvent::M_FIX>(event);
    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fp;
    fp.nSize = 64U;
    fp.mSize = 129U;
    fp.srcStride = 144U;
    fp.dstStride = 64U;
    fp.quantPre = QuantMode_t::NoQuant;
    fp.unitFlag = 0U;
    fp.dualDstCtl = 0U;
    fp.subBlockId = rail;
    LocalTensor<float> old(TPosition::VECCALC, 131072U, 129U * 64U);
    Fixpipe<float, float, CFG_ROW_MAJOR_UB>(old, pvL0CTensor[rail * 9216U], fp);
    CrossCoreSetFlag<4, PIPE_FIX>(CraHybrid::DumpReadyFlag + rail * 16U);
    // These local event IDs have no normal Q64 FIX_M seed. Do not use0/1
    // (QK source credits) or4 (whole-query final PV source credit).
    SetFlag<HardEvent::FIX_M>(event);
    WaitFlag<HardEvent::FIX_M>(event);
    ubHistoryDumpPending[rail] = true;
    // Generic Fixpipe changes score-export configuration. Restore the
    // mandatory affine*attentionScale path before any later score store.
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
#endif
