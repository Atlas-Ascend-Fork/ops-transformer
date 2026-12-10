/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Included in QuantFlashAttnDirectPSoftmaxBlockCubeDn's public section. Debug build only.
#if CRA_STAGE_DEBUG_ENABLE
__aicore__ inline bool StageDebugSelected(const RunInfo& info, uint32_t rail)
{
    const uint32_t first = rail * 64U;
    const uint32_t remaining = info.actMSize > first ? info.actMSize - first : 0U;
    return CraStageDebug::Selected(info.n2Idx, info.gS1Idx + first, remaining < 64U ? remaining : 64U);
}

__aicore__ inline void StageDebugRestoreFixpipe()
{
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

__aicore__ inline void StageDebugQk(const RunInfo& info, uint32_t rail)
{
    // The diagnostic MMAD has unitFlag=0. Its explicit fence covers both
    // the unconverted FP32 read and the ordinary scaled FP16 score copy.
    const uint32_t event = EVENT_ID2 + rail;
    SetFlag<HardEvent::M_FIX>(event);
    WaitFlag<HardEvent::M_FIX>(event);
    if (StageDebugSelected(info, rail)) {
        for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
            FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fp;
            fp.nSize = 256U;
            fp.mSize = 16U;
            fp.srcStride = 64U;
            fp.dstStride = 256U;
            fp.quantPre = QuantMode_t::NoQuant;
            fp.unitFlag = 0U;
            fp.dualDstCtl = 0U;
            fp.subBlockId = rail;
            LocalTensor<float> raw(TPosition::VECCALC, CraStageDebug::Base, 16U * 256U);
            // L0C NZ offset: row * C0(16), with the original M64 stride.
            Fixpipe<float, float, CFG_ROW_MAJOR_UB>(raw, qkL0CTensor[rail * 16384U + chunk * 16U * 16U], fp);
            CrossCoreSetFlag<4, PIPE_FIX>(CraStageDebug::Ready + rail * 16U);
            CrossCoreWaitFlag<4, PIPE_FIX>(CraStageDebug::Ack + rail * 16U);
        }
        StageDebugRestoreFixpipe();
    }
}

__aicore__ inline void StageDebugPv(const RunInfo& info, uint32_t rail)
{
    if (!StageDebugSelected(info, rail))
        return;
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
    LocalTensor<float> raw(TPosition::VECCALC, CraStageDebug::Base, 129U * 64U);
    Fixpipe<float, float, CFG_ROW_MAJOR_UB>(raw, pvL0CTensor[rail * 9216U], fp);
    CrossCoreSetFlag<4, PIPE_FIX>(CraStageDebug::Ready + rail * 16U);
    CrossCoreWaitFlag<4, PIPE_FIX>(CraStageDebug::Ack + rail * 16U);
    StageDebugRestoreFixpipe();
}
#endif
