/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Included in QuantFlashAttnDirectPSoftmaxBlockVectorDn's public section. Debug build only.
#if CRA_STAGE_DEBUG_ENABLE
RunInfo stageDebugQuery;
uint64_t stageDebugOutput = 0U;
uint64_t stageDebugSeen = 0U;
uint32_t stageDebugRows = 0U;
uint32_t stageDebugTile = 0U;
bool stageDebugActive = false;
#if CRA_STAGE_DEBUG_CAPTURE
__gm__ uint64_t* stageDebugCapture = nullptr;
uint32_t stageDebugRecordCount = 0U;
__aicore__ inline void SetStageDebugCapture(__gm__ uint8_t* buffer)
{
    stageDebugCapture = reinterpret_cast<__gm__ uint64_t*>(buffer);
}
__aicore__ inline void CaptureStageDebug(uint64_t type, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4,
                                         uint64_t a5, uint64_t a6 = 0U, uint64_t a7 = 0U, uint64_t a8 = 0U,
                                         uint64_t a9 = 0U, uint64_t a10 = 0U, uint64_t a11 = 0U)
{
    if (stageDebugCapture == nullptr || stageDebugRecordCount >= CraStageCapture::RecordsPerRail)
        return;
    const uint64_t segment = uint64_t(stageDebugQuery.gS1Idx / 128U) * 2U + constInfo.subBlockIdx;
    __gm__ uint64_t* record =
        stageDebugCapture +
        (segment * CraStageCapture::RecordsPerRail + stageDebugRecordCount++) * CraStageCapture::Words;
    record[0] = type;
    record[1] = a0;
    record[2] = a1;
    record[3] = a2;
    record[4] = a3;
    record[5] = a4;
    record[6] = a5;
    record[7] = a6;
    record[8] = a7;
    record[9] = a8;
    record[10] = a9;
    record[11] = a10;
    record[12] = a11;
    record[15] = CraStageCapture::Magic;
    GlobalTensor<uint64_t> packet;
    packet.SetGlobalBuffer(record, CraStageCapture::Words);
    DataCacheCleanAndInvalid<uint64_t, CacheLine::ENTIRE_DATA_CACHE>(packet);
}
#endif

__aicore__ inline bool StageDebugRowPending(uint32_t row)
{
    const uint64_t query = stageDebugQuery.gS1Idx + constInfo.subBlockIdx * 64U + row;
    return stageDebugActive && row < stageDebugRows && !(stageDebugSeen & (uint64_t(1) << row)) &&
           (CRA_STAGE_DEBUG_QUERY_TOKEN < 0 || query == uint64_t(CRA_STAGE_DEBUG_QUERY_TOKEN));
}

__aicore__ inline void StageDebugFence()
{
    // V_S 7 is private to this synchronous checker; the queue owns V_S 2.
    SetFlag<HardEvent::V_S>(EVENT_ID7);
    WaitFlag<HardEvent::V_S>(EVENT_ID7);
}

__aicore__ inline void StageDebugBegin(const RunInfo& query, uint32_t tileCount)
{
    stageDebugQuery = query;
    stageDebugSeen = 0U;
#if CRA_STAGE_DEBUG_CAPTURE
    stageDebugRecordCount = 0U;
#endif
    const uint32_t first = constInfo.subBlockIdx * 64U;
    stageDebugRows = query.actMSize > first ? query.actMSize - first : 0U;
    if (stageDebugRows > 64U)
        stageDebugRows = 64U;
    const uint64_t begin = query.gS1Idx + first;
    stageDebugActive = CraStageDebug::Selected(query.n2Idx, begin, stageDebugRows);
    if (stageDebugActive) {
#if CRA_STAGE_DEBUG_CAPTURE
        CaptureStageDebug(1U, stageDebugOutput, GetBlockIdx(), constInfo.subBlockIdx, query.bIdx, query.n2Idx, begin,
                          stageDebugRows, tileCount);
#else
        AscendC::printf("[CRA_STAGE_BEGIN] %llx %u %u %u %u %llu %u %u\n", (unsigned long long)stageDebugOutput,
                        GetBlockIdx(), constInfo.subBlockIdx, query.bIdx, query.n2Idx, (unsigned long long)begin,
                        stageDebugRows, tileCount);
#endif
    }
}

__aicore__ inline void StageDebugCheck(uint32_t stage, uint32_t row, uint32_t coord, uint32_t bits, uint32_t format,
                                       bool checkZero = false)
{
    if (!stageDebugActive || row >= stageDebugRows || (stageDebugSeen & (uint64_t(1) << row)))
        return;
    const uint64_t query = stageDebugQuery.gS1Idx + constInfo.subBlockIdx * 64U + row;
    if (CRA_STAGE_DEBUG_QUERY_TOKEN >= 0 && query != uint64_t(CRA_STAGE_DEBUG_QUERY_TOKEN))
        return;
    const uint32_t exponentMask =
        format == CraStageDebug::Fp32 ? 0x7f800000U : (format == CraStageDebug::Fp16 ? 0x7c00U : 0x7f80U);
    const uint32_t magnitude = bits & (format == CraStageDebug::Fp32 ? 0x7fffffffU : 0x7fffU);
    uint32_t issue = 0U;
    if (format == CraStageDebug::E8m0) {
        if (bits == 255U)
            issue = CraStageDebug::NanScale;
    } else if ((bits & exponentMask) == exponentMask) {
        issue = CraStageDebug::Nonfinite;
    } else if (checkZero && magnitude == 0U) {
        issue = CraStageDebug::ZeroDenominator;
    }
    if (!issue)
        return;
    stageDebugSeen |= uint64_t(1) << row;
#if CRA_STAGE_DEBUG_CAPTURE
    CaptureStageDebug(2U, stageDebugOutput, GetBlockIdx(), constInfo.subBlockIdx, stageDebugQuery.bIdx,
                      stageDebugQuery.n2Idx, query, stageDebugTile, coord, stage, bits, format, issue);
#else
    AscendC::printf("[CRA_STAGE_BAD] %llx %u %u %u %u %llu %u %u %u %x %u %u\n", (unsigned long long)stageDebugOutput,
                    GetBlockIdx(), constInfo.subBlockIdx, stageDebugQuery.bIdx, stageDebugQuery.n2Idx,
                    (unsigned long long)query, stageDebugTile, coord, stage, bits, format, issue);
#endif
}

__aicore__ inline void StageDebugRawQk(uint32_t tile, uint16_t validKeys)
{
    stageDebugTile = tile;
    if (!stageDebugActive)
        return;
    for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
        CrossCoreWaitFlag<4, PIPE_V>(CraStageDebug::Ready);
        StageDebugFence();
        LocalTensor<uint32_t> raw(TPosition::VECCALC, CraStageDebug::Base, 16U * 256U);
        for (uint32_t row = chunk * 16U; row < (chunk + 1U) * 16U && row < stageDebugRows; ++row) {
            if (!StageDebugRowPending(row))
                continue;
            for (uint32_t key = 0U; key < validKeys; ++key) {
                StageDebugCheck(CraStageDebug::QkFp32, row, tile * 256U + key, raw.GetValue((row % 16U) * 256U + key),
                                CraStageDebug::Fp32);
            }
        }
        CrossCoreSetFlag<4, PIPE_S>(CraStageDebug::Ack);
    }
}

__aicore__ inline void StageDebugScores(uint32_t tile, uint16_t validKeys)
{
    if (!stageDebugActive)
        return;
    StageDebugFence();
    LocalTensor<uint16_t> score(TPosition::VECCALC, (tile % 3U) * 32768U, 16384U);
    for (uint32_t row = 0U; row < stageDebugRows; ++row) {
        if (!StageDebugRowPending(row))
            continue;
        for (uint32_t key = 0U; key < validKeys; ++key) {
            StageDebugCheck(CraStageDebug::QkFp16, row, tile * 256U + key, score.GetValue(key * 64U + row),
                            CraStageDebug::Fp16);
        }
    }
}

__aicore__ inline void StageDebugMapping(uint32_t tile, uint16_t validKeys)
{
    if (!stageDebugActive)
        return;
    StageDebugFence();
    LocalTensor<uint16_t> raw(TPosition::VECCALC,
                              Mxfp4Api::Q64V20_COMMON_UB_BYTE_BASE + Mxfp4Api::Q64V20_RAW_OFFSET + (tile % 2U) * 1024U,
                              512U);
    LocalTensor<uint16_t> mapping(TPosition::VECCALC, CraStageDebug::Base, 16384U);
    for (uint32_t row = 0U; row < stageDebugRows; ++row) {
        if (!StageDebugRowPending(row))
            continue;
        for (uint32_t group = 0U; group * 32U < validKeys; ++group) {
            StageDebugCheck(CraStageDebug::GroupExponent, row, group, raw.GetValue(group * 64U + row),
                            CraStageDebug::Fp16);
        }
        for (uint32_t key = 0U; key < validKeys; ++key) {
            StageDebugCheck(CraStageDebug::PMappingFp16, row, tile * 256U + key, mapping.GetValue(key * 64U + row),
                            CraStageDebug::Fp16);
        }
    }
}

__aicore__ inline void StageDebugState(uint32_t tile)
{
    if (!stageDebugActive)
        return;
    stageDebugTile = tile;
    StageDebugFence();
    LocalTensor<uint16_t> actual(TPosition::VECCALC, CraHybrid::ActualBUb, 64U);
    LocalTensor<uint16_t> anchor(TPosition::VECCALC,
                                 Mxfp4Api::Q64V20_COMMON_UB_BYTE_BASE + Mxfp4Api::Q64V20_ANCHOR_OFFSET, 64U);
    LocalTensor<uint8_t> scales(TPosition::VECCALC,
                                Mxfp4Api::Q64V20_COMMON_UB_BYTE_BASE + Mxfp4Api::Q64V20_PS_OFFSET + (tile % 2U) * 640U,
                                640U);
    const uint32_t remaining = stageDebugQuery.actS2Size - tile * 256U;
    const uint32_t keys = remaining < 256U ? remaining : 256U;
    for (uint32_t row = 0U; row < stageDebugRows; ++row) {
        if (!StageDebugRowPending(row))
            continue;
        StageDebugCheck(CraStageDebug::Reference, row, 0U, actual.GetValue(row), CraStageDebug::Fp16);
        StageDebugCheck(CraStageDebug::Reference, row, 1U, anchor.GetValue(row), CraStageDebug::Fp16);
        for (uint32_t group = 0U; group * 32U < keys; ++group) {
            const uint32_t index = (row / 16U) * 160U + (group / 2U) * 32U + (row % 16U) * 2U + group % 2U;
            StageDebugCheck(CraStageDebug::PScale, row, group, scales.GetValue(index), CraStageDebug::E8m0);
        }
    }
}

__aicore__ inline void StageDebugAccumulator(uint32_t address, uint32_t numeratorStage, uint32_t denominatorStage,
                                             bool checkZero = false)
{
    if (!stageDebugActive)
        return;
    StageDebugFence();
    LocalTensor<uint32_t> data(TPosition::VECCALC, address, 129U * 64U);
    for (uint32_t row = 0U; row < stageDebugRows; ++row) {
        if (!StageDebugRowPending(row))
            continue;
        StageDebugCheck(denominatorStage, row, 128U, data.GetValue(128U * 64U + row), CraStageDebug::Fp32, checkZero);
        for (uint32_t dim = 0U; dim < 128U; ++dim) {
            StageDebugCheck(numeratorStage, row, dim, data.GetValue(dim * 64U + row), CraStageDebug::Fp32);
        }
    }
}

__aicore__ inline void StageDebugPv(uint32_t tile)
{
    if (!stageDebugActive)
        return;
    stageDebugTile = tile;
    CrossCoreWaitFlag<4, PIPE_V>(CraStageDebug::Ready);
    StageDebugAccumulator(CraStageDebug::Base, CraStageDebug::PvNumerator, CraStageDebug::PvDenominator);
    CrossCoreSetFlag<4, PIPE_S>(CraStageDebug::Ack);
}

__aicore__ inline void StageDebugNormalized()
{
    if (!stageDebugActive)
        return;
    StageDebugFence();
    LocalTensor<uint32_t> reciprocal(TPosition::VECCALC, CraStageDebug::Reciprocal, 64U);
    LocalTensor<uint32_t> normalized(TPosition::VECCALC, CraStageDebug::Base, 128U * 64U);
    auto output = attentionOutUB.template ReinterpretCast<uint16_t>();
    for (uint32_t row = 0U; row < stageDebugRows; ++row) {
        if (!StageDebugRowPending(row))
            continue;
        StageDebugCheck(CraStageDebug::ReciprocalFp32, row, 0U, reciprocal.GetValue(row), CraStageDebug::Fp32);
        for (uint32_t dim = 0U; dim < 128U; ++dim) {
            StageDebugCheck(CraStageDebug::NormalizeFp32, row, dim, normalized.GetValue(dim * 64U + row),
                            CraStageDebug::Fp32);
            StageDebugCheck(CraStageDebug::OutputBf16, row, dim, output.GetValue(row * 144U + dim),
                            CraStageDebug::Bf16);
        }
    }
#if CRA_STAGE_DEBUG_CAPTURE
    CaptureStageDebug(3U, stageDebugOutput, GetBlockIdx(), constInfo.subBlockIdx, stageDebugQuery.n2Idx,
                      stageDebugQuery.gS1Idx + constInfo.subBlockIdx * 64U, stageDebugSeen);
#else
    AscendC::printf("[CRA_STAGE_END] %llx %u %u %u %llu %llx\n", (unsigned long long)stageDebugOutput, GetBlockIdx(),
                    constInfo.subBlockIdx, stageDebugQuery.n2Idx,
                    (unsigned long long)(stageDebugQuery.gS1Idx + constInfo.subBlockIdx * 64U),
                    (unsigned long long)stageDebugSeen);
#endif
}
#endif
