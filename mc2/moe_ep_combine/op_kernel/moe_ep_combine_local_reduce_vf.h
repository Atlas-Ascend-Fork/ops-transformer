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
 * \file moe_ep_combine_local_reduce_vf.h
 * \brief Native-precision partial sums for Local Reduce.
 */
#ifndef MOE_EP_COMBINE_LOCAL_REDUCE_VF_H
#define MOE_EP_COMBINE_LOCAL_REDUCE_VF_H

#include "moe_ep_combine_base.h"

#if defined(ENABLE_MOE_EP_COMBINE_KERNEL)
#include "basic_api/kernel_basic_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_datacopy_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_binary_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_binary_scalar_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_duplicate_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_cmpsel_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_vec_data_reorder_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_gather_mask_intf.h"
#include "basic_api/reg_compute/kernel_reg_compute_maskreg_intf.h"

namespace MoeEpLocalReduceVf {

using namespace AscendC;
using namespace MoeEpLocalReduceLayout;

template <typename T>
__simd_callee__ inline void ReduceGroupChunk(__ubuf__ T* input, __ubuf__ T* output, uint32_t hidden, uint32_t rowElems,
                                             uint16_t members, bool firstChunk, bool reverse)
{
    constexpr uint32_t elementsPerRegister = VECTOR_BYTES / sizeof(T);
    constexpr uint16_t registersPerRound = 8U;
    constexpr uint32_t elementsPerRound = registersPerRound * elementsPerRegister;
    const uint16_t rounds = static_cast<uint16_t>(hidden / elementsPerRound);
    Reg::MaskReg all = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    // For full rounds, seed the sum with the first row or the preceding partial sum.
    // For a reversed pair, seed from UB row 1 and add row 0 in the original TopK order.
    __ubuf__ T* seed = reverse ? input + rowElems : (firstChunk ? input : output);
    __ubuf__ T* addRows = firstChunk && !reverse ? input + rowElems : input;
    const uint16_t addCount = members - static_cast<uint16_t>(firstChunk);
    for (uint16_t round = 0; round < rounds; ++round) {
        const uint32_t h = round * elementsPerRound;
        Reg::RegTensor<T> sums[registersPerRound];
        Reg::RegTensor<T> values[registersPerRound];
        __ubuf__ T* initial = seed + h;
#pragma unroll
        for (uint16_t lane = 0; lane < registersPerRound; ++lane) {
            Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(sums[lane], initial, elementsPerRegister);
        }
        for (uint16_t member = 0; member < addCount; ++member) {
            __ubuf__ T* src = addRows + member * rowElems + h;
#pragma unroll
            for (uint16_t lane = 0; lane < registersPerRound; ++lane) {
                Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(values[lane], src, elementsPerRegister);
            }
#pragma unroll
            for (uint16_t lane = 0; lane < registersPerRound; ++lane) {
                Reg::Add<T, Reg::MaskMergeMode::ZEROING>(sums[lane], sums[lane], values[lane], all);
            }
        }
        __ubuf__ T* dst = output + h;
#pragma unroll
        for (uint16_t lane = 0; lane < registersPerRound; ++lane) {
            Reg::StoreAlign<T, Reg::PostLiteral::POST_MODE_UPDATE>(dst, sums[lane], elementsPerRegister, all);
        }
    }
    const uint32_t tailBegin = rounds * elementsPerRound;
    uint32_t remaining = hidden - tailBegin;
    const uint16_t repeats = static_cast<uint16_t>((remaining + elementsPerRegister - 1U) / elementsPerRegister);
    for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
        const uint32_t h = tailBegin + repeat * elementsPerRegister;
        Reg::MaskReg active = Reg::UpdateMask<T>(remaining);
        Reg::RegTensor<T> sum;
        Reg::RegTensor<T> value;
        if (firstChunk) {
            Reg::Duplicate(sum, static_cast<T>(0.0F), all);
        } else {
            Reg::LoadAlign(sum, output + h);
        }
        for (uint16_t member = 0; member < members; ++member) {
            const uint16_t row = reverse ? 1U - member : member;
            Reg::LoadAlign(value, input + row * rowElems + h);
            Reg::Add<T, Reg::MaskMergeMode::ZEROING>(sum, sum, value, active);
        }
        // StoreX includes the 32-byte alignment gap before weights. The masked add zeros these lanes.
        Reg::StoreAlign(output + h, sum, all);
    }
}

template <typename T>
__simd_vf__ __aicore__ inline void ReduceGroupChunkBatch(__ubuf__ T* input, __ubuf__ T* output, __ubuf__ uint32_t* bank,
                                                         uint32_t groups, uint32_t hidden, uint32_t rowElems,
                                                         uint32_t chunkBegin, uint32_t chunkEnd, uint32_t groupOffset,
                                                         uint32_t memberOffset)
{
    // Input rows restart at each chunk. Output rows retain their position across partial sums.
    uint32_t inputRow = 0U;
    uint32_t packet = 0U;
    uint32_t groupBegin = memberOffset;
    const uint16_t groupCount = static_cast<uint16_t>(groups);
    for (uint16_t g = 0; g < groupCount; ++g) {
        const uint32_t taggedEnd = bank[groupOffset + g];
        const uint32_t groupEnd = taggedEnd & MEMBER_END_MASK;
        const uint32_t begin = chunkBegin > groupBegin ? chunkBegin : groupBegin;
        const uint32_t end = chunkEnd < groupEnd ? chunkEnd : groupEnd;
        if ((taggedEnd & DIRECT_X_FLAG) == 0U) {
            if (begin < end) {
                const bool reverse = (taggedEnd & REVERSED_PAIR_FLAG) != 0U;
                const uint16_t members = static_cast<uint16_t>(end - begin);
                ReduceGroupChunk(input + inputRow * rowElems, output + packet * rowElems, hidden, rowElems, members,
                                 begin == groupBegin, reverse);
                inputRow += members;
            }
            ++packet;
        }
        groupBegin = groupEnd;
    }
}

} // namespace MoeEpLocalReduceVf
#endif
#endif // MOE_EP_COMBINE_LOCAL_REDUCE_VF_H
