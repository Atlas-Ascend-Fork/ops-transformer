/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_DISPATCH_PHASE_VF_H
#define MEGA_MOE_DISPATCH_PHASE_VF_H

#include "kernel_operator.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/reg_compute/kernel_reg_compute_intf.h"
#endif
#include "../mega_moe_tiling.h"

namespace MegaMoeImpl {

// 每个源卡占一个向量元素。按当前轮次筛出尚有数据的源卡，并计算下一次有源卡耗尽的行号。
struct DispatchPhaseUb {
    alignas(32) uint32_t lowSources;
    alignas(32) uint32_t highSources;
    alignas(32) uint32_t ordinalEnd;
};

__simd_vf__ inline void GetDispatchPhaseVF(__ubuf__ uint32_t* prefix, __ubuf__ DispatchPhaseUb* out,
                                           uint32_t expertBegin, uint32_t ranks, uint32_t ordinal)
{
    using namespace AscendC;
    using namespace AscendC::Reg;
    static_assert(MAX_DISPATCH_RANK_COUNT <= GetVecLen() / sizeof(uint32_t));
    auto full = CreateMask<uint32_t, MaskPattern::ALL>();
    auto valid = UpdateMask<uint32_t>(ranks);
    auto first = CreateMask<uint32_t, MaskPattern::VL1>();
    RegTensor<int32_t> lane;
    RegTensor<int32_t> previousLane;
    RegTensor<uint32_t> ends;
    RegTensor<uint32_t> starts;
    RegTensor<uint32_t> zero;
    RegTensor<uint32_t> rows;
    RegTensor<uint32_t> base;
    Arange(lane, 0);
    Gather(ends, prefix, reinterpret_cast<RegTensor<uint32_t>&>(lane), valid);
    Duplicate(base, expertBegin, full);
    Sub(ends, ends, base, valid);
    // 用各源实际贡献的行数计算交织顺序，目标行的可写范围由调用方控制。
    Adds(previousLane, lane, -1, full);
    Maxs(previousLane, previousLane, 0, full);
    Gather(starts, ends, reinterpret_cast<RegTensor<uint32_t>&>(previousLane));
    Duplicate(zero, 0U, full);
    Select(starts, zero, starts, first);
    Sub(rows, ends, starts, valid);

    MaskReg live;
    RegTensor<uint32_t> limit;
    RegTensor<uint32_t> reduced;
    Compares<uint32_t, CMPMODE::GT>(live, rows, ordinal, valid);
    Duplicate(limit, UINT32_MAX, full);
    Select(limit, rows, limit, live);
    Reduce<ReduceType::MIN>(reduced, limit, valid);
    StoreAlign(&out->ordinalEnd, reduced, first);

    // 每个活跃源对应一个独立的位；分两组归约，覆盖最多 64 张源卡。
    constexpr uint32_t WORD_BITS = sizeof(uint32_t) * 8U;
    static_assert(MAX_DISPATCH_RANK_COUNT <= 2U * WORD_BITS);
    RegTensor<uint32_t> bits;
    RegTensor<uint32_t> shift;
    RegTensor<uint32_t> lowBits;
    Duplicate(shift, WORD_BITS - 1U, full);
    And(shift, reinterpret_cast<RegTensor<uint32_t>&>(lane), shift, full);
    Duplicate(bits, 1U, full);
    ShiftLeft(bits, bits, reinterpret_cast<RegTensor<int32_t>&>(shift), full);
    Select(bits, bits, zero, live);
    auto low = CreateMask<uint32_t, MaskPattern::VL32>();
    Select(lowBits, bits, zero, low);
    Reduce<ReduceType::SUM>(reduced, lowBits, full);
    StoreAlign(&out->lowSources, reduced, first);
    Select(bits, zero, bits, low);
    Reduce<ReduceType::SUM>(reduced, bits, full);
    StoreAlign(&out->highSources, reduced, first);
}

} // namespace MegaMoeImpl

#endif // MEGA_MOE_DISPATCH_PHASE_VF_H
