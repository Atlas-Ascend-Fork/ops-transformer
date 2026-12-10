/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_EXPERT_COUNT_VF_H
#define MEGA_MOE_EXPERT_COUNT_VF_H

#include "../common/mega_moe_utils.h"

namespace MegaMoeImpl {

/*
 * 只检查 UB 快照的轮次位，不修改 count；成功后由前缀和计算去除整个标签。
 * expectedSyncRoundTag 使用 GetSyncRoundTag 返回的高 8 位标签；pending[0] 为零时才可消费快照。
 * pending 的各 lane 累积所有向量的失败结果，尾部无效 lane 不参与比较或写回。
 */
template <uint32_t EpochShift>
__simd_vf__ inline void CheckCountRoundTagsVF(__ubuf__ uint32_t* counts, __ubuf__ uint32_t* pending,
                                              uint32_t elementCount, uint32_t expectedSyncRoundTag)
{
#if defined(MEGA_MOE_ARCH92_DEVICE)
    constexpr uint32_t ELEMENTS_PER_VECTOR = AscendC::GetVecLen() / sizeof(uint32_t);
    AscendC::Reg::RegTensor<uint32_t> countReg;
    AscendC::Reg::RegTensor<uint32_t> epochReg;
    AscendC::Reg::RegTensor<uint32_t> pendingReg;
    AscendC::Reg::RegTensor<uint32_t> oneReg;
    AscendC::Reg::RegTensor<uint32_t> resultReg;
    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg firstLaneMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::VL1>();
    AscendC::Reg::Duplicate(pendingReg, 0U, fullMask);
    AscendC::Reg::Duplicate(oneReg, 1U, fullMask);
    for (uint32_t offset = 0U; offset < elementCount; offset += ELEMENTS_PER_VECTOR) {
        uint32_t validCount = elementCount - offset;
        AscendC::Reg::MaskReg activeMask = AscendC::Reg::UpdateMask<uint32_t>(validCount);
        AscendC::Reg::MaskReg mismatchMask;
        AscendC::Reg::LoadAlign(countReg, counts + offset);
        AscendC::Reg::ShiftRights(epochReg, countReg, static_cast<int16_t>(EpochShift), activeMask);
        AscendC::Reg::Compares<uint32_t, AscendC::CMPMODE::NE>(mismatchMask, epochReg,
                                                               expectedSyncRoundTag >> EpochShift, activeMask);
        AscendC::Reg::Select(pendingReg, oneReg, pendingReg, mismatchMask);
    }
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(resultReg, pendingReg, fullMask);
    AscendC::Reg::StoreAlign(pending, resultReg, firstLaneMask);
#else
    constexpr uint32_t ELEMENTS_PER_VECTOR = static_cast<uint32_t>(asc_get_vf_len()) / sizeof(uint32_t);
    vector_uint32_t countReg;
    vector_uint32_t epochReg;
    vector_uint32_t pendingReg;
    vector_uint32_t oneReg;
    vector_uint32_t resultReg;
    vector_bool fullMask = asc_create_mask_b32(PAT_ALL);
    asc_duplicate_scalar(pendingReg, 0U, fullMask);
    asc_duplicate_scalar(oneReg, 1U, fullMask);
    for (uint32_t offset = 0U; offset < elementCount; offset += ELEMENTS_PER_VECTOR) {
        uint32_t validCount = elementCount - offset;
        vector_bool activeMask = asc_update_mask_b32(validCount);
        vector_bool mismatchMask;
        asc_loadalign(countReg, counts + offset);
        asc_shiftright_scalar(epochReg, countReg, static_cast<int16_t>(EpochShift), activeMask);
        asc_ne_scalar(mismatchMask, epochReg, expectedSyncRoundTag >> EpochShift, activeMask);
        asc_select(pendingReg, oneReg, pendingReg, mismatchMask);
    }
    asc_reduce_max(resultReg, pendingReg, fullMask);
    asc_storealign_1st(pending, resultReg);
#endif
}

// 复用 Dispatch 首个搬运缓冲区；三个向量标量写各占一个对齐位置。
struct TailCountStats {
    alignas(32) int32_t candidateVotes;
    alignas(32) int32_t minRows;
    alignas(32) int32_t maxRows;
};

/*
 * MegaMoe count 表的融合版本：先复用 int32 prefix-scan，再在同一次 VF 中提取每个专家的累计尾值
 * 并作差。相比先调用通用前缀和、再启动第二个 VF，融合实现省去一次 VF 启动和外部流水同步。
 */
template <int32_t CountMask = 0x00FFFFFF, bool ExportRawCounts = false, bool ExportTailStats = false>
__simd_vf__ inline void ComputeExpertCountTablesVF(__ubuf__ int32_t* count, __ubuf__ int32_t* expertCounts,
                                                   uint32_t expertCount, uint32_t worldSize, uint32_t maxOutputSize,
                                                   __ubuf__ int32_t* rawExpertCounts = nullptr,
                                                   __ubuf__ TailCountStats* tailStats = nullptr)
{
#ifdef MEGA_MOE_ARCH35_DEVICE
    vector_int32_t minRows;
    vector_int32_t maxRows;
    if constexpr (ExportTailStats) {
        // 前缀和将覆盖标签。先从首个专家取各源卡的候选位，包括路由数为零的源卡。
        uint32_t sources = worldSize;
        vector_bool active = asc_update_mask_b32(sources);
        vector_int32_t indices;
        vector_uint32_t tags;
        vector_uint32_t bit;
        vector_uint32_t vote;
        asc_arange(indices, 0);
        asc_gather(tags, reinterpret_cast<__ubuf__ uint32_t*>(count), reinterpret_cast<vector_uint32_t&>(indices),
                   active);
        asc_duplicate_scalar(bit, MTE_TAIL_VOTE, active);
        asc_and(tags, tags, bit, active);
        asc_reduce_max(vote, tags, active);
        asc_storealign_1st(reinterpret_cast<__ubuf__ uint32_t*>(&tailStats->candidateVotes), vote);
        const auto full = asc_create_mask_b32(PAT_ALL);
        asc_duplicate_scalar(minRows, INT32_MAX, full);
        asc_duplicate_scalar(maxRows, 0, full);
    }
#endif
    // MTE 计数含轮次标签，Layered 槽保存完整计数。
    InclusivePrefixSumInt32<CountMask>(count, expertCount * worldSize);

    // prefix 已写回 UB；后续从同一区域 Gather 前建立 VEC_STORE -> VEC_LOAD 可见性。
#if defined(MEGA_MOE_ARCH92_DEVICE)
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();

    constexpr uint32_t ELEMENTS_PER_VECTOR = GetVecLen() / sizeof(int32_t);
    AscendC::Reg::RegTensor<int32_t> expertEndPrefixReg;
    AscendC::Reg::RegTensor<int32_t> previousEndPrefixReg;
    AscendC::Reg::RegTensor<int32_t> expertCountReg;
    AscendC::Reg::RegTensor<int32_t> previousVectorEndReg;
    AscendC::Reg::RegTensor<int32_t> maxOutputSizeReg;
    AscendC::Reg::RegTensor<int32_t> laneIndexReg;
    AscendC::Reg::RegTensor<int32_t> gatherIndexReg;
    AscendC::Reg::RegTensor<int32_t> previousLaneIndexReg;
    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg firstLaneMask = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::VL1>();

    int32_t maxOutputSizeInt32 = static_cast<int32_t>(maxOutputSize);
    AscendC::Reg::Arange(laneIndexReg, 0);
    AscendC::Reg::Duplicate(previousVectorEndReg, 0, fullMask);
    AscendC::Reg::Duplicate(maxOutputSizeReg, maxOutputSizeInt32, fullMask);
    for (uint32_t expertOffset = 0U; expertOffset < expertCount; expertOffset += ELEMENTS_PER_VECTOR) {
        uint32_t validCount = expertCount - expertOffset;
        validCount = validCount < ELEMENTS_PER_VECTOR ? validCount : ELEMENTS_PER_VECTOR;
        uint32_t maskCount = validCount;
        AscendC::Reg::MaskReg activeMask = AscendC::Reg::UpdateMask<int32_t>(maskCount);

        AscendC::Reg::Adds(gatherIndexReg, laneIndexReg, static_cast<int32_t>(expertOffset), fullMask);
        AscendC::Reg::Muls(gatherIndexReg, gatherIndexReg, static_cast<int32_t>(worldSize), fullMask);
        AscendC::Reg::Adds(gatherIndexReg, gatherIndexReg, static_cast<int32_t>(worldSize - 1U), fullMask);
        AscendC::Reg::Gather(expertEndPrefixReg, count,
                             reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(gatherIndexReg), activeMask);

        AscendC::Reg::Adds(previousLaneIndexReg, laneIndexReg, -1, fullMask);
        AscendC::Reg::Maxs(previousLaneIndexReg, previousLaneIndexReg, 0, fullMask);
        AscendC::Reg::Gather(previousEndPrefixReg, expertEndPrefixReg,
                             reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(previousLaneIndexReg));
        AscendC::Reg::Select(previousEndPrefixReg, previousVectorEndReg, previousEndPrefixReg, firstLaneMask);
        if constexpr (ExportRawCounts) {
            AscendC::Reg::Sub(expertCountReg, expertEndPrefixReg, previousEndPrefixReg, activeMask);
            AscendC::Reg::StoreAlign(rawExpertCounts + expertOffset, expertCountReg, activeMask);
        }
        AscendC::Reg::MaskReg overflowMask;
        AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::GE>(overflowMask, expertEndPrefixReg, maxOutputSizeInt32,
                                                              activeMask);
        AscendC::Reg::Select(expertCountReg, maxOutputSizeReg, expertEndPrefixReg, overflowMask);
        AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::GE>(overflowMask, previousEndPrefixReg, maxOutputSizeInt32,
                                                              activeMask);
        AscendC::Reg::Select(previousEndPrefixReg, maxOutputSizeReg, previousEndPrefixReg, overflowMask);
        AscendC::Reg::Sub(expertCountReg, expertCountReg, previousEndPrefixReg, activeMask);
        AscendC::Reg::StoreAlign(expertCounts + expertOffset, expertCountReg, activeMask);

        AscendC::Reg::Duplicate(previousLaneIndexReg, static_cast<int32_t>(validCount - 1U), fullMask);
        AscendC::Reg::Gather(previousVectorEndReg, expertEndPrefixReg,
                             reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(previousLaneIndexReg));
    }
#else
    asc_mem_bar(VST_VLD);

    constexpr uint32_t ELEMENTS_PER_VECTOR = static_cast<uint32_t>(asc_get_vf_len()) / sizeof(int32_t);
    vector_int32_t expertEndPrefixReg;
    vector_int32_t previousEndPrefixReg;
    vector_int32_t expertCountReg;
    vector_int32_t previousVectorEndReg;
    vector_int32_t laneIndexReg;
    vector_int32_t gatherIndexReg;
    vector_int32_t previousLaneIndexReg;
    vector_bool fullMask = asc_create_mask_b32(PAT_ALL);
    vector_bool firstLaneMask = asc_create_mask_b32(PAT_VL1);

    int32_t maxOutputSizeInt32 = static_cast<int32_t>(maxOutputSize);
    asc_arange(laneIndexReg, 0);
    asc_duplicate_scalar(previousVectorEndReg, 0, fullMask);
    const uint16_t repeatCount = static_cast<uint16_t>((expertCount + ELEMENTS_PER_VECTOR - 1U) / ELEMENTS_PER_VECTOR);
    for (uint16_t i = 0U; i < repeatCount; ++i) {
        const uint32_t expertOffset = static_cast<uint32_t>(i) * ELEMENTS_PER_VECTOR;
        uint32_t validCount = expertCount - expertOffset;
        uint32_t maskCount = validCount;
        vector_bool activeMask = asc_update_mask_b32(maskCount);
        validCount -= maskCount;

        asc_add_scalar(gatherIndexReg, laneIndexReg, static_cast<int32_t>(expertOffset), fullMask);
        asc_mul_scalar(gatherIndexReg, gatherIndexReg, static_cast<int32_t>(worldSize), fullMask);
        asc_add_scalar(gatherIndexReg, gatherIndexReg, static_cast<int32_t>(worldSize - 1U), fullMask);
        asc_gather(expertEndPrefixReg, count, reinterpret_cast<vector_uint32_t&>(gatherIndexReg), activeMask);

        asc_add_scalar(previousLaneIndexReg, laneIndexReg, -1, fullMask);
        asc_max_scalar(previousLaneIndexReg, previousLaneIndexReg, 0, fullMask);
        asc_gather(previousEndPrefixReg, expertEndPrefixReg, reinterpret_cast<vector_uint32_t&>(previousLaneIndexReg));
        asc_select(previousEndPrefixReg, previousVectorEndReg, previousEndPrefixReg, firstLaneMask);
        if constexpr (ExportRawCounts) {
            asc_sub(expertCountReg, expertEndPrefixReg, previousEndPrefixReg, activeMask);
            asc_storealign(rawExpertCounts + expertOffset, expertCountReg, activeMask);
        }
        asc_min_scalar(expertCountReg, expertEndPrefixReg, maxOutputSizeInt32, activeMask);
        asc_min_scalar(previousEndPrefixReg, previousEndPrefixReg, maxOutputSizeInt32, activeMask);
        asc_sub(expertCountReg, expertCountReg, previousEndPrefixReg, activeMask);
        asc_storealign(expertCounts + expertOffset, expertCountReg, activeMask);
#ifdef MEGA_MOE_ARCH35_DEVICE
        if constexpr (ExportTailStats) {
            vector_int32_t chunkMin;
            vector_int32_t chunkMax;
            asc_reduce_min(chunkMin, expertCountReg, activeMask);
            asc_reduce_max(chunkMax, expertCountReg, activeMask);
            asc_min(minRows, minRows, chunkMin, firstLaneMask);
            asc_max(maxRows, maxRows, chunkMax, firstLaneMask);
        }
#endif

        asc_duplicate_scalar(previousLaneIndexReg, static_cast<int32_t>(validCount - 1U), fullMask);
        asc_gather(previousVectorEndReg, expertEndPrefixReg, reinterpret_cast<vector_uint32_t&>(previousLaneIndexReg));
    }
#ifdef MEGA_MOE_ARCH35_DEVICE
    if constexpr (ExportTailStats) {
        asc_storealign_1st(&tailStats->minRows, minRows);
        asc_storealign_1st(&tailStats->maxRows, maxRows);
    }
#endif
#endif
}

} // namespace MegaMoeImpl

#endif // MEGA_MOE_EXPERT_COUNT_VF_H
