/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ffn_antiquant_msd_offset.h
 * \brief FFN antiquant MSD GM offset calculation helpers.
 */

#ifndef ASCENDC_FFN_ANTIQUANT_MSD_OFFSET_H
#define ASCENDC_FFN_ANTIQUANT_MSD_OFFSET_H

#include <cstdint>

#ifndef __aicore__
#define __aicore__
#endif

namespace FFN {
constexpr uint32_t ANTIQUANT_MSD_STEP = 2;

__aicore__ inline bool SafeMulU64(uint64_t lhs, uint32_t rhs, uint64_t& product)
{
    const uint32_t lhs0 = static_cast<uint16_t>(lhs);
    const uint32_t lhs1 = static_cast<uint16_t>(lhs >> 16);
    const uint32_t lhs2 = static_cast<uint16_t>(lhs >> 32);
    const uint32_t lhs3 = static_cast<uint16_t>(lhs >> 48);
    const uint32_t rhs0 = static_cast<uint16_t>(rhs);
    const uint32_t rhs1 = static_cast<uint16_t>(rhs >> 16);

    // The device toolchain lowers uint64_t multiplication to __multi3, which is not linked in kernels.
    // Split operands into 16-bit limbs so every multiplication stays in uint32_t.
    uint64_t parts[5] = {
        uint64_t(lhs0 * rhs0),
        uint64_t(lhs1 * rhs0) + uint64_t(lhs0 * rhs1),
        uint64_t(lhs2 * rhs0) + uint64_t(lhs1 * rhs1),
        uint64_t(lhs3 * rhs0) + uint64_t(lhs2 * rhs1),
        uint64_t(lhs3 * rhs1),
    };
    uint64_t carry = 0;
    uint64_t normalized[5] = {0};
    for (uint32_t i = 0; i < 5; ++i) {
        const uint64_t value = parts[i] + carry;
        normalized[i] = value & UINT16_MAX;
        carry = value >> 16;
    }
    if (normalized[4] != 0 || carry != 0) {
        return false;
    }
    product = normalized[0] | (normalized[1] << 16) | (normalized[2] << 32) | (normalized[3] << 48);
    return true;
}

__aicore__ inline bool SafeAddU64(uint64_t lhs, uint64_t rhs, uint64_t& sum)
{
    if (rhs > UINT64_MAX - lhs) {
        return false;
    }
    sum = lhs + rhs;
    return true;
}

__aicore__ inline uint64_t MulU64U32(uint64_t lhs, uint32_t rhs)
{
    uint64_t product = 0;
    (void)SafeMulU64(lhs, rhs, product);
    return product;
}

__aicore__ inline uint64_t AddU64(uint64_t lhs, uint64_t rhs)
{
    uint64_t sum = 0;
    (void)SafeAddU64(lhs, rhs, sum);
    return sum;
}

__aicore__ inline uint64_t CalcMsdWeightOffset(uint32_t expertIdx, uint32_t n, uint32_t k, uint32_t offsetN)
{
    uint64_t product = MulU64U32(expertIdx, n);
    product = MulU64U32(product, k);
    return AddU64(product, offsetN);
}

__aicore__ inline uint64_t CalcMsdAMatrixOffset(uint32_t localOffset, uint32_t k)
{
    uint64_t product = MulU64U32(localOffset, ANTIQUANT_MSD_STEP);
    return MulU64U32(product, k);
}

__aicore__ inline uint64_t CalcMsdOutOffset(uint32_t localOffset, uint32_t n, uint32_t offsetN)
{
    uint64_t product = MulU64U32(localOffset, ANTIQUANT_MSD_STEP);
    product = MulU64U32(product, n);
    return AddU64(product, offsetN);
}
} // namespace FFN

#endif // ASCENDC_FFN_ANTIQUANT_MSD_OFFSET_H
