/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RECURRENT_GATED_DELTA_RULE_ARCH92_VF_COMPUTE_H
#define RECURRENT_GATED_DELTA_RULE_ARCH92_VF_COMPUTE_H

#include "kernel_operator.h"

namespace RecurrentGatedDeltaRule {
namespace MicroAPI = AscendC::Reg;
using AscendC::LocalTensor;
using AscendC::RoundMode;

constexpr uint16_t FP32_LANES = 64;
constexpr MicroAPI::CastTrait BF16_TO_FP32_CAST_TRAIT = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                         MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

constexpr uint16_t SUM_BLOCK_LANES = 32 / sizeof(float);
constexpr uint16_t SCALAR_GATE_ROW_STRIDE = 32 / sizeof(float);
constexpr uint16_t MAX_DK_SEGMENTS = 8; // 最大Dk=512，每段64列。
constexpr uint16_t SUM_PAIR_SIZE = 2;
constexpr uint16_t HALF_MAX_DK_SEGMENTS = 4;

// 每对乘积的列段间隔：1～2段为1，3～4段为2，5～8段为4。
template <uint16_t segments>
constexpr uint16_t PAIR_SEGMENT_STEP =
    segments <= SUM_PAIR_SIZE ? 1 : (segments <= HALF_MAX_DK_SEGMENTS ? SUM_PAIR_SIZE : HALF_MAX_DK_SEGMENTS);

struct QkvCastParams {
    __local_mem__ float* query;
    __local_mem__ float* key;
    __local_mem__ float* value;
    __local_mem__ bfloat16_t* queryIn;
    __local_mem__ bfloat16_t* keyIn;
    __local_mem__ bfloat16_t* valueIn;
    uint16_t qkSegments;
    uint16_t valueSegments;
    float scale;
};

struct POrOParams {
    __local_mem__ float* stateAddr;
    __local_mem__ float* stateOutAddr = nullptr;
    __local_mem__ float* gOrKAddr;
    __local_mem__ float* kOrQAddr;
    __local_mem__ float* deltaAddr;
    uint32_t Dk;
    uint32_t alignDk;
    uint16_t rowCount;
};

struct StateMasks {
    MicroAPI::MaskReg full;
    MicroAPI::MaskReg validTail;
    MicroAPI::MaskReg storeTail;
};

template <uint16_t segments>
struct POrOInputs {
    MicroAPI::RegTensor<float> gOrK[segments];
    MicroAPI::RegTensor<float> kOrQ[segments];
};

template <typename sourceType, bool applyScale>
__simd_callee__ inline void ConvertInputBlocks(__local_mem__ float* output, __local_mem__ sourceType* input,
                                               uint16_t segments, float scale)
{
    MicroAPI::RegTensor<float> result;
    MicroAPI::MaskReg mask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    for (uint16_t segmentIdx = 0; segmentIdx < segments; ++segmentIdx) {
        uint64_t offset = static_cast<uint64_t>(segmentIdx) * FP32_LANES;
        if constexpr (AscendC::IsSameType<sourceType, float>::value) {
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(result, input + offset);
        } else {
            MicroAPI::RegTensor<bfloat16_t> source;
            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_US_B16>(source, input + offset);
            MicroAPI::Cast<float, bfloat16_t, BF16_TO_FP32_CAST_TRAIT>(result, source, mask);
        }
        if constexpr (applyScale) {
            MicroAPI::Muls<float>(result, result, scale, mask);
        }
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(output + offset, result, mask);
    }
}

// Q/K/V转换：三路加载、转换、存储交错；Q只在这里乘一次scale。
__simd_callee__ inline void CastQkvBlock(const QkvCastParams& params, uint16_t segments)
{
    MicroAPI::RegTensor<bfloat16_t> queryIn, keyIn, valueIn;
    MicroAPI::RegTensor<float> query, key, value;
    MicroAPI::MaskReg mask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    for (uint16_t segmentIdx = 0; segmentIdx < segments; ++segmentIdx) {
        MicroAPI::AddrReg inputOffset = MicroAPI::CreateAddrReg<bfloat16_t>(segmentIdx, FP32_LANES);
        MicroAPI::AddrReg outputOffset = MicroAPI::CreateAddrReg<float>(segmentIdx, FP32_LANES);
        MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_US_B16>(queryIn, params.queryIn, inputOffset);
        MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_US_B16>(keyIn, params.keyIn, inputOffset);
        MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_US_B16>(valueIn, params.valueIn, inputOffset);
        MicroAPI::Cast<float, bfloat16_t, BF16_TO_FP32_CAST_TRAIT>(query, queryIn, mask);
        MicroAPI::Cast<float, bfloat16_t, BF16_TO_FP32_CAST_TRAIT>(key, keyIn, mask);
        MicroAPI::Cast<float, bfloat16_t, BF16_TO_FP32_CAST_TRAIT>(value, valueIn, mask);
        MicroAPI::Muls<float>(query, query, params.scale, mask);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(params.query, query, outputOffset, mask);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(params.key, key, outputOffset, mask);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(params.value, value, outputOffset, mask);
    }
}

template <bool sameLength>
__simd_vf__ inline void CastQkvVf(QkvCastParams params)
{
    uint16_t shared = params.qkSegments;
    if constexpr (!sameLength) {
        shared = params.qkSegments < params.valueSegments ? params.qkSegments : params.valueSegments;
    }
    CastQkvBlock(params, shared);
    if constexpr (!sameLength) {
        uint64_t offset = static_cast<uint64_t>(shared) * FP32_LANES;
        ConvertInputBlocks<bfloat16_t, true>(params.query + offset, params.queryIn + offset, params.qkSegments - shared,
                                             params.scale);
        ConvertInputBlocks<bfloat16_t, false>(params.key + offset, params.keyIn + offset, params.qkSegments - shared,
                                              1.0f);
        ConvertInputBlocks<bfloat16_t, false>(params.value + offset, params.valueIn + offset,
                                              params.valueSegments - shared, 1.0f);
    }
}

// 一次处理一个head的所有token：G=exp(g+gk)，行内无效列置零。
template <bool hasKeyGate>
__simd_vf__ inline void ComputeGVf(__local_mem__ float* gateAddr, __local_mem__ float* inputAddr, uint32_t Dk,
                                   uint32_t alignDk, uint16_t seqLength, __local_mem__ float* scalarGateAddr)
{
    MicroAPI::RegTensor<float> input, gate, scalarGate;
    MicroAPI::MaskReg full = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Duplicate(scalarGate, 0.0f, full);
    if constexpr (!hasKeyGate) {
        MicroAPI::Duplicate(input, 0.0f, full);
    }
    uint16_t segments = (alignDk + FP32_LANES - 1) / FP32_LANES;
    for (uint16_t tokenIdx = 0; tokenIdx < seqLength; ++tokenIdx) {
        uint32_t rowOffset = tokenIdx * alignDk;
        if (scalarGateAddr != nullptr) {
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(
                scalarGate, scalarGateAddr + tokenIdx * SCALAR_GATE_ROW_STRIDE);
        }
        for (uint16_t segmentIdx = 0; segmentIdx < segments; ++segmentIdx) {
            uint32_t offset = segmentIdx * FP32_LANES;
            MicroAPI::AddrReg colOffset = MicroAPI::CreateAddrReg<float>(segmentIdx, FP32_LANES);
            // UpdateMask自动截到64个lane，末片段只存对齐行宽内的位置。
            uint32_t validCount = Dk - offset;
            uint32_t storeCount = alignDk - offset;
            MicroAPI::MaskReg valid = MicroAPI::UpdateMask<float>(validCount);
            MicroAPI::MaskReg store = MicroAPI::UpdateMask<float>(storeCount);
            if constexpr (hasKeyGate) {
                MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(input, inputAddr + rowOffset, colOffset);
            }
            MicroAPI::Add<float>(gate, input, scalarGate, valid);
            MicroAPI::Exp<float, MicroAPI::MaskMergeMode::ZEROING>(gate, gate, valid);
            MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(gateAddr + rowOffset, gate, colOffset, store);
        }
    }
}

// 初始S准备：BF16转FP32，FP32直接复制；每个S块只在搬入后执行一次。
template <typename sourceType>
__simd_vf__ inline void CopyStateToWorkVf(__local_mem__ float* output, __local_mem__ sourceType* input,
                                          uint16_t segments)
{
    ConvertInputBlocks<sourceType, false>(output, input, segments, 1.0f);
}

// VF入口缓存当前token的各列段，供本块所有S行复用。
// 算p时gOrK/kOrQ为G/K；算O时为K/Q_hat，其中Q_hat=Q*scale。
template <uint16_t segments, uint16_t segmentIdx = 0>
__simd_callee__ inline void LoadPOrOInputs(const POrOParams& params, POrOInputs<segments>& inputs)
{
    constexpr uint64_t offset = static_cast<uint64_t>(segmentIdx) * FP32_LANES;
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(inputs.gOrK[segmentIdx], params.gOrKAddr + offset);
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(inputs.kOrQ[segmentIdx], params.kOrQAddr + offset);
    if constexpr (segmentIdx + 1 < segments) {
        LoadPOrOInputs<segments, segmentIdx + 1>(params, inputs);
    }
}

// 计算当前S行的colIdx段，P_segmentIdx为该段的64个乘积。
// 算p(computeO=false)：S_gated=S_prev*G，P_segmentIdx=S_gated*K。
// 算O(computeO=true)：S_new=S_gated+delta[i]*K，P_segmentIdx=S_new*Q_hat。
template <bool computeO, uint16_t segments, uint16_t segmentIdx, bool separateOutput = false>
__simd_callee__ inline void ComputeSAndProduct(const POrOParams& params, MicroAPI::RegTensor<float>& delta,
                                               MicroAPI::RegTensor<float>& product, StateMasks& masks,
                                               POrOInputs<segments>& inputs)
{
    constexpr uint64_t offset = static_cast<uint64_t>(segmentIdx) * FP32_LANES;
    MicroAPI::MaskReg valid = masks.full;
    MicroAPI::MaskReg store = masks.full;
    if constexpr (segmentIdx + 1 == segments) {
        valid = masks.validTail;
        store = masks.storeTail;
    }
    MicroAPI::RegTensor<float> state;
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(state, params.stateAddr + offset);
    if constexpr (computeO) {
        MicroAPI::MulAddDst<float, MicroAPI::MaskMergeMode::ZEROING>(state, inputs.gOrK[segmentIdx], delta, valid);
    } else {
        MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(state, state, inputs.gOrK[segmentIdx], valid);
    }
    MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(product, state, inputs.kOrQ[segmentIdx], valid);
    if constexpr (separateOutput) {
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(params.stateOutAddr + offset, state, store);
    } else {
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(params.stateAddr + offset, state, store);
    }
}

// 当前行的一对列段逐位置相加：sum=P_segmentIdx+P_(segmentIdx+PAIR_SEGMENT_STEP)。
// 后一段为末段时，storeTail范围以外保留原sum。
template <bool computeO, uint16_t segments, uint16_t segmentIdx, bool separateOutput = false>
__simd_callee__ inline void SumProductPair(const POrOParams& params, MicroAPI::RegTensor<float>& delta,
                                           MicroAPI::RegTensor<float>& sum, MicroAPI::RegTensor<float>& product,
                                           StateMasks& masks, POrOInputs<segments>& inputs)
{
    constexpr uint16_t secondSegment = segmentIdx + PAIR_SEGMENT_STEP<segments>;
    ComputeSAndProduct<computeO, segments, segmentIdx, separateOutput>(params, delta, sum, masks, inputs);
    // 兼容奇数段数：配对的第二段存在才相加，落单的一段直接保留在sum中。
    if constexpr (secondSegment < segments) {
        ComputeSAndProduct<computeO, segments, secondSegment, separateOutput>(params, delta, product, masks, inputs);
        MicroAPI::MaskReg mask = masks.full;
        if constexpr (secondSegment + 1 == segments) {
            mask = masks.storeTail;
        }
        MicroAPI::Add<float, MicroAPI::MaskMergeMode::MERGING>(sum, sum, product, mask);
    }
}

// 将当前行的各段乘积合并成64个位置的小计，交给SumRow求和。
// 8段时result=((P0+P4)+(P2+P6))+((P1+P5)+(P3+P7))；最多复用四个中间寄存器。
// 下方步骤注释按8段表示；不足8段时，按实际配对间隔计算已有项。
template <bool computeO, uint16_t segments, bool separateOutput = false>
__simd_callee__ inline void AddCompute(const POrOParams& params, MicroAPI::RegTensor<float>& delta,
                                       MicroAPI::RegTensor<float>& result, StateMasks& masks,
                                       POrOInputs<segments>& inputs)
{
    MicroAPI::RegTensor<float> regBaseAdd0, regBaseAdd1, regBaseAdd2, regBaseAdd3;
    // 首对：8段时regBaseAdd0=P0+P4。
    SumProductPair<computeO, segments, 0, separateOutput>(params, delta, regBaseAdd0, regBaseAdd1, masks, inputs);
    if constexpr (segments > HALF_MAX_DK_SEGMENTS) { // segments > 4：有5～8段。
        // regBaseAdd1=P2+P6，再合并为(P0+P4)+(P2+P6)。
        SumProductPair<computeO, segments, SUM_PAIR_SIZE, separateOutput>(params, delta, regBaseAdd1, regBaseAdd2,
                                                                          masks, inputs);
        MicroAPI::Add<float>(regBaseAdd0, regBaseAdd0, regBaseAdd1, masks.full);
        // 复用regBaseAdd1，计算P1+P5。
        SumProductPair<computeO, segments, 1, separateOutput>(params, delta, regBaseAdd1, regBaseAdd2, masks, inputs);
        // regBaseAdd2=P3+P7，再合并为(P1+P5)+(P3+P7)。
        SumProductPair<computeO, segments, SUM_PAIR_SIZE + 1, separateOutput>(params, delta, regBaseAdd2, regBaseAdd3,
                                                                              masks, inputs);
        MicroAPI::Add<float>(regBaseAdd1, regBaseAdd1, regBaseAdd2, masks.full);
        MicroAPI::Add<float>(regBaseAdd0, regBaseAdd0, regBaseAdd1, masks.full);
    } else if constexpr (segments > SUM_PAIR_SIZE) { // 剩余情况为3～4段。
        SumProductPair<computeO, segments, 1, separateOutput>(params, delta, regBaseAdd1, regBaseAdd2, masks, inputs);
        MicroAPI::Add<float>(regBaseAdd0, regBaseAdd0, regBaseAdd1, masks.full);
    }
    result = regBaseAdd0;
}

// 将64个位置的小计求和，得到本行的p[i]或O[i]。
// alignDk=16沿用先算(第0列+第8列)...(第7列+第15列)、再求和的顺序，保持FP32舍入顺序。
template <bool shortRow>
__simd_callee__ inline void SumRow(MicroAPI::RegTensor<float>& result, MicroAPI::RegTensor<float>& product,
                                   MicroAPI::RegTensor<uint32_t>& upperIndex, MicroAPI::MaskReg& mask)
{
    if constexpr (shortRow) {
        MicroAPI::RegTensor<float> upper;
        MicroAPI::Gather<float, uint32_t>(upper, product, upperIndex);
        MicroAPI::Add<float>(upper, upper, product, mask);
        MicroAPI::ReduceSumWithDataBlock<float>(result, upper, mask);
    } else {
        MicroAPI::ReduceSum<float>(result, product, mask);
    }
}

template <bool computeO, uint16_t segments, bool shortRow = false, bool separateOutput = false>
__simd_vf__ inline void ComputePOrOVf(POrOParams params, __local_mem__ float* resultAddr)
{
    StateMasks masks;
    // validTail覆盖Dk内的有效列，storeTail覆盖alignDk内的写回列。
    masks.full = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    uint64_t tailColumn = (static_cast<uint64_t>(params.Dk) - 1) / FP32_LANES * FP32_LANES;
    uint32_t validCount = params.Dk - tailColumn;
    uint32_t storeCount = params.alignDk - tailColumn;
    masks.validTail = MicroAPI::UpdateMask<float>(validCount);
    masks.storeTail = MicroAPI::UpdateMask<float>(storeCount);
    POrOInputs<segments> inputs;
    LoadPOrOInputs<segments>(params, inputs);
    uint32_t sumCount = shortRow ? SUM_BLOCK_LANES : params.alignDk;
    MicroAPI::MaskReg sumMask = MicroAPI::UpdateMask<float>(sumCount);
    MicroAPI::RegTensor<uint32_t> upperIndex;
    MicroAPI::UnalignReg outReg;
    if constexpr (shortRow) {
        MicroAPI::Arange<int32_t>(reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(upperIndex),
                                  static_cast<int32_t>(SUM_BLOCK_LANES));
    }
    for (uint16_t rowIdx = 0; rowIdx < params.rowCount; ++rowIdx) {
        MicroAPI::RegTensor<float> delta, product, result;
        if constexpr (computeO) {
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(delta, params.deltaAddr);
        }
        AddCompute<computeO, segments, separateOutput>(params, delta, product, masks, inputs);
        SumRow<shortRow>(result, product, upperIndex, sumMask);
        MicroAPI::StoreUnAlign<float>(resultAddr, result, outReg, 1);
        params.stateAddr += params.alignDk;
        if constexpr (separateOutput) {
            params.stateOutAddr += params.alignDk;
        }
        if constexpr (computeO) {
            params.deltaAddr += 1;
        }
    }
    MicroAPI::StoreUnAlignPost<float>(resultAddr, outReg, 0);
}

// delta[i]=(V[i]-p[i])*beta；先Sub再Muls，保留两次FP32舍入。
__simd_vf__ inline void ComputeDeltaVf(__local_mem__ float* output, __local_mem__ float* value,
                                       __local_mem__ float* prediction, float beta, uint16_t rows)
{
    uint16_t segments = (rows + FP32_LANES - 1) / FP32_LANES;
    uint32_t remaining = rows;
    MicroAPI::RegTensor<float> valueReg;
    MicroAPI::RegTensor<float> predictionReg;
    for (uint16_t segmentIdx = 0; segmentIdx < segments; ++segmentIdx) {
        uint64_t offset = static_cast<uint64_t>(segmentIdx) * FP32_LANES;
        MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(remaining);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(valueReg, value + offset);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(predictionReg, prediction + offset);
        MicroAPI::Sub<float>(valueReg, valueReg, predictionReg, mask);
        MicroAPI::Muls<float>(valueReg, valueReg, beta, mask);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM>(output + offset, valueReg, mask);
    }
}

// VF调用入口。

__aicore__ inline void CastQkv(LocalTensor<float>& query, LocalTensor<float>& key, LocalTensor<float>& value,
                               const LocalTensor<bfloat16_t>& queryIn, const LocalTensor<bfloat16_t>& keyIn,
                               const LocalTensor<bfloat16_t>& valueIn, uint64_t qkElements, uint64_t valueElements,
                               float scale)
{
    QkvCastParams params;
    params.query = reinterpret_cast<__local_mem__ float*>(query.GetPhyAddr());
    params.key = reinterpret_cast<__local_mem__ float*>(key.GetPhyAddr());
    params.value = reinterpret_cast<__local_mem__ float*>(value.GetPhyAddr());
    params.queryIn = reinterpret_cast<__local_mem__ bfloat16_t*>(queryIn.GetPhyAddr());
    params.keyIn = reinterpret_cast<__local_mem__ bfloat16_t*>(keyIn.GetPhyAddr());
    params.valueIn = reinterpret_cast<__local_mem__ bfloat16_t*>(valueIn.GetPhyAddr());
    params.qkSegments = static_cast<uint16_t>((qkElements + FP32_LANES - 1) / FP32_LANES);
    params.valueSegments = static_cast<uint16_t>((valueElements + FP32_LANES - 1) / FP32_LANES);
    params.scale = scale;
    if (params.qkSegments == params.valueSegments) {
        AscendC::VF_CALL<CastQkvVf<true>>(params);
    } else {
        AscendC::VF_CALL<CastQkvVf<false>>(params);
    }
}

__aicore__ inline void ComputeG(const LocalTensor<float>& output, const LocalTensor<float>& input,
                                const LocalTensor<float>& scalarInput, uint32_t Dk, uint32_t alignDk,
                                uint16_t seqLength, bool hasScalarGate, bool hasKeyGate)
{
    __local_mem__ float* outputAddr = reinterpret_cast<__local_mem__ float*>(output.GetPhyAddr());
    __local_mem__ float* inputAddr = reinterpret_cast<__local_mem__ float*>(input.GetPhyAddr());
    __local_mem__ float* scalarGateAddr =
        hasScalarGate ? reinterpret_cast<__local_mem__ float*>(scalarInput.GetPhyAddr()) : nullptr;
    if (hasKeyGate) {
        AscendC::VF_CALL<ComputeGVf<true>>(outputAddr, inputAddr, Dk, alignDk, seqLength, scalarGateAddr);
    } else {
        AscendC::VF_CALL<ComputeGVf<false>>(outputAddr, inputAddr, Dk, alignDk, seqLength, scalarGateAddr);
    }
}

template <typename sourceType>
__aicore__ inline void CopyStateToWork(LocalTensor<float>& output, const LocalTensor<sourceType>& input,
                                       uint64_t elements)
{
    uint16_t segments = static_cast<uint16_t>((elements + FP32_LANES - 1) / FP32_LANES);
    __local_mem__ float* outputAddr = reinterpret_cast<__local_mem__ float*>(output.GetPhyAddr());
    __local_mem__ sourceType* inputAddr = reinterpret_cast<__local_mem__ sourceType*>(input.GetPhyAddr());
    AscendC::VF_CALL<CopyStateToWorkVf<sourceType>>(outputAddr, inputAddr, segments);
}

// 按alignDk折半选择VF，minSegments/maxColumns为候选列段范围。
template <bool computeO, uint16_t minSegments = 1, uint16_t maxSegments = MAX_DK_SEGMENTS, bool separateOutput = false>
__aicore__ inline __attribute__((always_inline)) void SelectPOrOVf(const POrOParams& params,
                                                                   __local_mem__ float* resultAddr)
{
    if constexpr (minSegments < maxSegments) {
        constexpr uint16_t midSegments = (minSegments + maxSegments) / SUM_PAIR_SIZE;
        if (params.alignDk <= midSegments * FP32_LANES) {
            SelectPOrOVf<computeO, minSegments, midSegments, separateOutput>(params, resultAddr);
        } else {
            SelectPOrOVf<computeO, midSegments + 1, maxSegments, separateOutput>(params, resultAddr);
        }
    } else {
        if constexpr (minSegments == 1) {
            constexpr uint16_t shortAlignDk = SUM_PAIR_SIZE * SUM_BLOCK_LANES;
            if (params.alignDk == shortAlignDk) {
                AscendC::VF_CALL<ComputePOrOVf<computeO, 1, true, separateOutput>>(params, resultAddr);
                return;
            }
        }
        AscendC::VF_CALL<ComputePOrOVf<computeO, minSegments, false, separateOutput>>(params, resultAddr);
    }
}

// 组装p/O计算的VF参数；computeO=false算p，true执行delta更新并算O。
template <bool computeO, bool separateOutput = false>
__aicore__ inline void ComputePOrO(const AscendC::LocalTensor<float>& stateLocalTensor,
                                   const AscendC::LocalTensor<float>& resultLocalTensor,
                                   const AscendC::LocalTensor<float>& gOrKLocalTensor,
                                   const AscendC::LocalTensor<float>& kOrQLocalTensor,
                                   const AscendC::LocalTensor<float>& deltaLocalTensor, uint16_t rowCount, uint32_t Dk,
                                   uint32_t alignDk, const AscendC::LocalTensor<float>& stateOutLocalTensor)
{
    POrOParams params;
    params.stateAddr = reinterpret_cast<__local_mem__ float*>(stateLocalTensor.GetPhyAddr());
    if constexpr (separateOutput) {
        params.stateOutAddr = reinterpret_cast<__local_mem__ float*>(stateOutLocalTensor.GetPhyAddr());
    }
    params.gOrKAddr = reinterpret_cast<__local_mem__ float*>(gOrKLocalTensor.GetPhyAddr());
    params.kOrQAddr = reinterpret_cast<__local_mem__ float*>(kOrQLocalTensor.GetPhyAddr());
    params.deltaAddr = reinterpret_cast<__local_mem__ float*>(deltaLocalTensor.GetPhyAddr());
    params.Dk = Dk;
    params.alignDk = alignDk;
    params.rowCount = rowCount;
    __local_mem__ float* resultAddr = reinterpret_cast<__local_mem__ float*>(resultLocalTensor.GetPhyAddr());
    SelectPOrOVf<computeO, 1, MAX_DK_SEGMENTS, separateOutput>(params, resultAddr);
}

__aicore__ inline void ComputeDelta(const AscendC::LocalTensor<float>& output, const AscendC::LocalTensor<float>& value,
                                    const AscendC::LocalTensor<float>& prediction, float beta, uint16_t rows)
{
    __local_mem__ float* outputAddr = reinterpret_cast<__local_mem__ float*>(output.GetPhyAddr());
    __local_mem__ float* valueAddr = reinterpret_cast<__local_mem__ float*>(value.GetPhyAddr());
    __local_mem__ float* predictionAddr = reinterpret_cast<__local_mem__ float*>(prediction.GetPhyAddr());
    AscendC::VF_CALL<ComputeDeltaVf>(outputAddr, valueAddr, predictionAddr, beta, rows);
}

} // namespace RecurrentGatedDeltaRule
#endif
