/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mega_moe_layered_vf.h
 * \brief Layered 通信 wave 元数据计算的 VF 实现。
 */

#ifndef MEGA_MOE_LAYERED_VF_H
#define MEGA_MOE_LAYERED_VF_H

#include "kernel_operator.h"
#include "../common/mega_moe_constants.h"

namespace MegaMoeImpl {

using namespace AscendC;

// Cast 的 trait 是引用模板参数，配置对象须具有静态存储期。
static constexpr Reg::CastTrait UNPERMUTE_BF16_TO_FP32_CAST_TRAIT = {
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

#ifdef MEGA_MOE_ARCH92_DEVICE
__simd_vf__ inline void FillUbVF(__ubuf__ int32_t* dst, int32_t value, uint32_t count)
{
    constexpr uint32_t ELEMENTS_PER_VECTOR = AscendC::GetVecLen() / sizeof(int32_t);
    AscendC::Reg::RegTensor<int32_t> values;
    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Duplicate(values, value, fullMask);
    for (uint32_t offset = 0; offset < count; offset += ELEMENTS_PER_VECTOR) {
        uint32_t remaining = count - offset;
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<int32_t>(remaining);
        AscendC::Reg::StoreAlign(dst + offset, values, mask);
    }
}
#endif

#ifdef MEGA_MOE_ARCH35_DEVICE
// 每张源卡一个完整 uint32 epoch；pending 为零表示整表均属于当前调用。
__simd_vf__ inline void CheckLayeredEpochsVF(__ubuf__ uint32_t* epochs, __ubuf__ uint32_t* pending, uint32_t rankCount,
                                             uint32_t expectedEpoch)
{
    constexpr uint32_t ELEMENTS_PER_VECTOR = AscendC::GetVecLen() / sizeof(uint32_t);
    AscendC::Reg::RegTensor<uint32_t> epochReg;
    AscendC::Reg::RegTensor<uint32_t> pendingReg;
    AscendC::Reg::RegTensor<uint32_t> oneReg;
    AscendC::Reg::RegTensor<uint32_t> resultReg;
    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg firstLaneMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::VL1>();
    AscendC::Reg::Duplicate(pendingReg, 0U, fullMask);
    AscendC::Reg::Duplicate(oneReg, 1U, fullMask);
    for (uint32_t offset = 0U; offset < rankCount; offset += ELEMENTS_PER_VECTOR) {
        uint32_t remaining = rankCount - offset;
        AscendC::Reg::MaskReg activeMask = AscendC::Reg::UpdateMask<uint32_t>(remaining);
        AscendC::Reg::MaskReg mismatchMask;
        AscendC::Reg::LoadAlign(epochReg, epochs + offset);
        AscendC::Reg::Compares<uint32_t, AscendC::CMPMODE::NE>(mismatchMask, epochReg, expectedEpoch, activeMask);
        AscendC::Reg::Select(pendingReg, oneReg, pendingReg, mismatchMask);
    }
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(resultReg, pendingReg, fullMask);
    AscendC::Reg::StoreAlign(pending, resultReg, firstLaneMask);
}

// 按连续专家区间合并本核 token 的依赖，普通模式每组一张卡，Server 去重模式每组一个 Server。
template <bool FirstBatch>
__simd_vf__ inline void CollectCombineDependenciesVF(__ubuf__ int32_t* expertIds, __ubuf__ uint32_t* requiredGroups,
                                                     uint32_t idCount, uint32_t groupCount, int32_t expertsPerGroup,
                                                     int32_t expertCount, uint32_t localGroup)
{
    constexpr uint32_t ELEMENTS_PER_VECTOR = AscendC::GetVecLen() / sizeof(uint32_t);
    AscendC::Reg::RegTensor<int32_t> expertReg, laneReg;
    AscendC::Reg::RegTensor<uint32_t> requiredReg, hitReg, oneReg, zeroReg, resultReg;
    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Arange(laneReg, 0);
    AscendC::Reg::Duplicate(oneReg, 1U, fullMask);
    AscendC::Reg::Duplicate(zeroReg, 0U, fullMask);
    for (uint32_t groupStart = 0U; groupStart < groupCount; groupStart += ELEMENTS_PER_VECTOR) {
        if constexpr (FirstBatch) {
            AscendC::Reg::Duplicate(requiredReg, 0U, fullMask);
        } else {
            AscendC::Reg::LoadAlign(requiredReg, requiredGroups + groupStart);
        }
        const uint32_t remainingGroups = groupCount - groupStart;
        const uint32_t groups = remainingGroups < ELEMENTS_PER_VECTOR ? remainingGroups : ELEMENTS_PER_VECTOR;
        for (uint32_t groupOffset = 0U; groupOffset < groups; ++groupOffset) {
            const uint32_t group = groupStart + groupOffset;
            const int32_t expertBegin = static_cast<int32_t>(group) * expertsPerGroup;
            const int32_t groupExpertEnd = expertBegin + expertsPerGroup;
            const int32_t expertEnd = groupExpertEnd < expertCount ? groupExpertEnd : expertCount;
            AscendC::Reg::Duplicate(hitReg, 0U, fullMask);
            for (uint32_t offset = 0U; offset < idCount; offset += ELEMENTS_PER_VECTOR) {
                uint32_t remaining = idCount - offset;
                AscendC::Reg::MaskReg activeMask = AscendC::Reg::UpdateMask<uint32_t>(remaining);
                AscendC::Reg::MaskReg lowerMask, hitMask;
                AscendC::Reg::LoadAlign(expertReg, expertIds + offset);
                AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::GE>(lowerMask, expertReg, expertBegin, activeMask);
                AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::LT>(hitMask, expertReg, expertEnd, lowerMask);
                AscendC::Reg::Select(hitReg, oneReg, hitReg, hitMask);
            }
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(resultReg, hitReg, fullMask);
            AscendC::Reg::Duplicate(resultReg, resultReg, fullMask);
            AscendC::Reg::MaskReg groupMask;
            AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::EQ>(groupMask, laneReg, static_cast<int32_t>(groupOffset),
                                                                  fullMask);
            AscendC::Reg::Select(resultReg, resultReg, zeroReg, groupMask);
            AscendC::Reg::Or(requiredReg, requiredReg, resultReg, fullMask);
        }
        // 用向量 mask 清除本地组，本地结果已由入口处的本卡会合保证就绪。
        AscendC::Reg::MaskReg remoteMask;
        AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::NE>(
            remoteMask, laneReg, static_cast<int32_t>(localGroup) - static_cast<int32_t>(groupStart), fullMask);
        AscendC::Reg::Select(requiredReg, requiredReg, zeroReg, remoteMask);
        AscendC::Reg::StoreAlign(requiredGroups + groupStart, requiredReg, fullMask);
    }
}

// 全量模式只构建等待目标，不扫描 topk；本卡来源由前置本卡会合保证就绪。
__simd_vf__ inline void BuildAllRemoteCombineDependenciesVF(__ubuf__ uint32_t* requiredGroups, uint32_t groupCount,
                                                            uint32_t localGroup)
{
    constexpr uint32_t ELEMENTS_PER_VECTOR = AscendC::GetVecLen() / sizeof(uint32_t);
    AscendC::Reg::RegTensor<int32_t> groupReg;
    AscendC::Reg::RegTensor<uint32_t> requiredReg, oneReg, zeroReg;
    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Duplicate(oneReg, 1U, fullMask);
    AscendC::Reg::Duplicate(zeroReg, 0U, fullMask);
    for (uint32_t offset = 0U; offset < groupCount; offset += ELEMENTS_PER_VECTOR) {
        AscendC::Reg::MaskReg remoteMask;
        AscendC::Reg::Arange(groupReg, static_cast<int32_t>(offset));
        AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::NE>(remoteMask, groupReg, static_cast<int32_t>(localGroup),
                                                              fullMask);
        AscendC::Reg::Select(requiredReg, oneReg, zeroReg, remoteMask);
        AscendC::Reg::StoreAlign(requiredGroups + offset, requiredReg, fullMask);
    }
}

// 按等待目标表统一检查当前轮次；无关来源不影响就绪判断。
__simd_vf__ inline void CheckCombineResultsReadyVF(__ubuf__ uint32_t* epochs, __ubuf__ uint32_t* requiredGroups,
                                                   __ubuf__ uint32_t* pending, uint32_t groupCount,
                                                   uint32_t expectedEpoch)
{
    constexpr uint32_t ELEMENTS_PER_VECTOR = AscendC::GetVecLen() / sizeof(uint32_t);
    AscendC::Reg::RegTensor<uint32_t> epochReg, requiredReg, pendingReg, oneReg, resultReg;
    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg firstLaneMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::VL1>();
    AscendC::Reg::Duplicate(pendingReg, 0U, fullMask);
    AscendC::Reg::Duplicate(oneReg, 1U, fullMask);
    for (uint32_t offset = 0U; offset < groupCount; offset += ELEMENTS_PER_VECTOR) {
        uint32_t remaining = groupCount - offset;
        AscendC::Reg::MaskReg activeMask = AscendC::Reg::UpdateMask<uint32_t>(remaining);
        AscendC::Reg::MaskReg requiredMask, mismatchMask;
        AscendC::Reg::LoadAlign(requiredReg, requiredGroups + offset);
        AscendC::Reg::Compares<uint32_t, AscendC::CMPMODE::NE>(requiredMask, requiredReg, 0U, activeMask);
        AscendC::Reg::LoadAlign(epochReg, epochs + offset);
        AscendC::Reg::Compares<uint32_t, AscendC::CMPMODE::NE>(mismatchMask, epochReg, expectedEpoch, requiredMask);
        AscendC::Reg::Select(pendingReg, oneReg, pendingReg, mismatchMask);
    }
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(resultReg, pendingReg, fullMask);
    AscendC::Reg::StoreAlign(pending, resultReg, firstLaneMask);
}
#endif

// 普通 Unpermute 按专家槽累加；转换、乘权结果只保留在寄存器中。
// 首项直接初始化，不读取旧累加值；权重已预乘时不访问 weightUb。
template <typename InputType, bool ApplyWeight, bool InitAccum>
__simd_vf__ inline void AccumulateUnpermuteExpertVF(__ubuf__ float* accumUb, __ubuf__ InputType* inputUb,
                                                    __ubuf__ float* weightUb, uint32_t elementCount)
{
    constexpr uint32_t ELEMENTS_PER_VECTOR = AscendC::GetVecLen() / sizeof(float);
    // 使用 uint16_t、从 0 开始且步长为 1 的循环，满足 Hardware Loop 编码规范。
    const uint16_t repeatCount = static_cast<uint16_t>((elementCount + ELEMENTS_PER_VECTOR - 1U) / ELEMENTS_PER_VECTOR);
    AscendC::Reg::RegTensor<float> valueReg;
    AscendC::Reg::RegTensor<float> accumReg;
    AscendC::Reg::RegTensor<float> weightReg;
    AscendC::Reg::RegTensor<bfloat16_t> inputReg;
    if constexpr (ApplyWeight) {
        // topk 权重为连续 float，单个权重只需 4B 对齐。
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(weightReg, weightUb);
    }
    uint32_t remaining = elementCount;
    for (uint16_t repeatIdx = 0U; repeatIdx < repeatCount; ++repeatIdx) {
        const uint32_t offset = static_cast<uint32_t>(repeatIdx) * ELEMENTS_PER_VECTOR;
        AscendC::Reg::MaskReg activeMask = AscendC::Reg::UpdateMask<float>(remaining);
        if constexpr (Std::IsSame<InputType, bfloat16_t>::value) {
            AscendC::Reg::LoadAlign<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inputReg, inputUb + offset);
            AscendC::Reg::Cast<float, bfloat16_t, UNPERMUTE_BF16_TO_FP32_CAST_TRAIT>(valueReg, inputReg, activeMask);
        } else {
            AscendC::Reg::LoadAlign(valueReg, inputUb + offset);
        }
        if constexpr (ApplyWeight) {
            // 保留独立 FP32 Mul 和 Add，不使用 FMA。
            AscendC::Reg::Mul(valueReg, valueReg, weightReg, activeMask);
        }
        if constexpr (!InitAccum) {
            AscendC::Reg::LoadAlign(accumReg, accumUb + offset);
            AscendC::Reg::Add(valueReg, accumReg, valueReg, activeMask);
        }
        AscendC::Reg::StoreAlign(accumUb + offset, valueReg, activeMask);
    }
}

// 计算 layered 规划所需的专家计数元数据：
//   result[0] = Σ ceil(expertCount[i] / L1_TILE_M_256)
//   result[8] = 最后一个 expertCount[i] != 0 的下标；全部为空时为 -1
//
// counts 为连续 UB 上的 per-expert token count，长度为 expertCount；
// result 为至少 64B 的 UB 输出区，result[0] 与 result[8] 分别占一个 32B 对齐槽，
// 调用方读取 result[0] 和 result[8]。调用方保证 expertCount > 0，且只在 AIV 上执行。
__simd_vf__ inline void ComputeLayeredWaveMetaVF(__ubuf__ int32_t* counts, __ubuf__ int32_t* result,
                                                 uint32_t expertCount)
{
    constexpr uint32_t ELEMENTS_PER_VECTOR = AscendC::GetVecLen() / sizeof(int32_t);
    static_assert(L1_TILE_M_256 == 256U, "layered GMM1 tile must be 256 rows");
    constexpr int32_t GROUP_ROUND = static_cast<int32_t>(L1_TILE_M_256 - 1U);
    constexpr int16_t GROUP_SHIFT = 8;

    AscendC::Reg::RegTensor<int32_t> countReg;
    AscendC::Reg::RegTensor<int32_t> groupReg;
    AscendC::Reg::RegTensor<int32_t> groupSumReg;
    AscendC::Reg::RegTensor<int32_t> laneIndexReg;
    AscendC::Reg::RegTensor<int32_t> indexReg;
    AscendC::Reg::RegTensor<int32_t> lastIndexReg;

    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg firstLaneMask = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::VL1>();

    AscendC::Reg::Arange(laneIndexReg, static_cast<int32_t>(0));
    AscendC::Reg::Duplicate(groupSumReg, static_cast<int32_t>(0), fullMask);
    AscendC::Reg::Duplicate(lastIndexReg, static_cast<int32_t>(-1), fullMask);

    for (uint32_t offset = 0U; offset < expertCount; offset += ELEMENTS_PER_VECTOR) {
        uint32_t validCount = expertCount - offset;
        validCount = validCount < ELEMENTS_PER_VECTOR ? validCount : ELEMENTS_PER_VECTOR;
        uint32_t maskCount = validCount;
        AscendC::Reg::MaskReg activeMask = AscendC::Reg::UpdateMask<int32_t>(maskCount);

        AscendC::Reg::LoadAlign(countReg, counts + offset);

        // 每个专家的 M-group 数：ceil(count / 256) = (count + 255) >> 8。
        AscendC::Reg::Adds(groupReg, countReg, GROUP_ROUND, activeMask);
        AscendC::Reg::ShiftRights(groupReg, groupReg, GROUP_SHIFT, activeMask);
        AscendC::Reg::Add<int32_t, AscendC::Reg::MaskMergeMode::MERGING>(groupSumReg, groupSumReg, groupReg,
                                                                         activeMask);

        // 非零 count 的 lane 保存当前专家下标，最终对下标取 MAX 得到最后一个非空专家。
        AscendC::Reg::Adds(indexReg, laneIndexReg, static_cast<int32_t>(offset), fullMask);
        AscendC::Reg::MaskReg nonZeroMask;
        AscendC::Reg::Compares<int32_t, AscendC::CMPMODE::NE>(nonZeroMask, countReg, static_cast<int32_t>(0),
                                                              activeMask);
        AscendC::Reg::Select(lastIndexReg, indexReg, lastIndexReg, nonZeroMask);
    }

    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(groupSumReg, groupSumReg, fullMask);
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(lastIndexReg, lastIndexReg, fullMask);

    AscendC::Reg::StoreAlign(result, groupSumReg, firstLaneMask);
    AscendC::Reg::StoreAlign(result + 8, lastIndexReg, firstLaneMask);
}

// 每个 token 输出一行 64 个 uint32 位图，对应当前 Server 段；未使用位置写零。
__simd_vf__ inline void BuildDispatchRelayCandidatesByServerVF(__ubuf__ int32_t* topkIds, __ubuf__ uint32_t* bitmaps,
                                                               uint32_t tokenCount, uint32_t topK, int32_t expertCount,
                                                               int32_t expertsPerServer, uint32_t serverStart,
                                                               uint32_t serverCount)
{
    constexpr uint32_t ROW_ELEMENTS = AscendC::GetVecLen() / sizeof(int32_t);
    AscendC::Reg::RegTensor<int32_t> expertReg, laneReg;
    AscendC::Reg::RegTensor<uint32_t> oneReg, zeroReg, bitsReg, groupReg, bitmapReg, outputReg;
    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg activeMask, lowerMask, groupMask, laneMask;
    uint32_t activeCount = topK;
    activeMask = AscendC::Reg::UpdateMask<uint32_t>(activeCount);
    AscendC::Reg::Arange(laneReg, 0);
    AscendC::Reg::Duplicate(oneReg, 1U, fullMask);
    AscendC::Reg::Duplicate(zeroReg, 0U, fullMask);
    AscendC::Reg::ShiftLeft(bitsReg, oneReg, laneReg, activeMask);
    for (uint32_t token = 0; token < tokenCount; ++token) {
        AscendC::Reg::LoadAlign(expertReg, topkIds + token * ROW_ELEMENTS);
        AscendC::Reg::Duplicate(outputReg, 0U, fullMask);
        for (uint32_t index = 0; index < serverCount; ++index) {
            const uint32_t server = serverStart + index;
            int32_t begin = static_cast<int32_t>(static_cast<uint64_t>(server) * expertsPerServer);
            uint64_t end = static_cast<uint64_t>(server + 1U) * expertsPerServer;
            int32_t limit = end < static_cast<uint64_t>(expertCount) ? static_cast<int32_t>(end) : expertCount;
            AscendC::Reg::Compares<int32_t, CMPMODE::GE>(lowerMask, expertReg, begin, activeMask);
            AscendC::Reg::Compares<int32_t, CMPMODE::LT>(groupMask, expertReg, limit, lowerMask);
            AscendC::Reg::Select(groupReg, bitsReg, zeroReg, groupMask);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(bitmapReg, groupReg, fullMask);
            AscendC::Reg::Duplicate(bitmapReg, bitmapReg, fullMask);
            AscendC::Reg::Compares<int32_t, CMPMODE::EQ>(laneMask, laneReg, static_cast<int32_t>(index), fullMask);
            AscendC::Reg::Select(outputReg, bitmapReg, outputReg, laneMask);
        }
        AscendC::Reg::StoreAlign(bitmaps + token * ROW_ELEMENTS, outputReg, fullMask);
    }
}

/* 整批匹配贡献位图，仅输出一个 pending：0 表示全部到齐，1 表示仍有缺失。 */
__simd_vf__ inline void CheckServerContributionsVF(__ubuf__ uint32_t* arrivedBitmaps,
                                                   __ubuf__ uint32_t* expectedBitmaps, __ubuf__ uint32_t* pending,
                                                   uint32_t tokenCount)
{
    constexpr uint32_t ELEMENTS_PER_VECTOR = AscendC::GetVecLen() / sizeof(uint32_t);
    AscendC::Reg::RegTensor<uint32_t> arrivedReg, expectedReg, matchedReg, pendingReg, oneReg, resultReg;
    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg firstLaneMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::VL1>();
    AscendC::Reg::MaskReg activeMask, mismatchMask;
    AscendC::Reg::Duplicate(pendingReg, 0U, fullMask);
    AscendC::Reg::Duplicate(oneReg, 1U, fullMask);
    for (uint32_t offset = 0U; offset < tokenCount; offset += ELEMENTS_PER_VECTOR) {
        uint32_t validCount = tokenCount - offset;
        activeMask = AscendC::Reg::UpdateMask<uint32_t>(validCount);
        AscendC::Reg::LoadAlign(arrivedReg, arrivedBitmaps + offset);
        AscendC::Reg::LoadAlign(expectedReg, expectedBitmaps + offset);
        AscendC::Reg::And(matchedReg, arrivedReg, expectedReg, activeMask);
        AscendC::Reg::Compare<uint32_t, AscendC::CMPMODE::NE>(mismatchMask, matchedReg, expectedReg, activeMask);
        AscendC::Reg::Select(pendingReg, oneReg, pendingReg, mismatchMask);
    }
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(resultReg, pendingReg, fullMask);
    AscendC::Reg::StoreAlign(pending, resultReg, firstLaneMask);
}

} // namespace MegaMoeImpl

#endif
