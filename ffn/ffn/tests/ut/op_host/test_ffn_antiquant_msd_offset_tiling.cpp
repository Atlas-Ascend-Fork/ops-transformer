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
 * \file test_ffn_antiquant_msd_offset_tiling.cpp
 * \brief FFN antiquant MSD GM offset calculation UT cases.
 */

#include <gtest/gtest.h>

#include <cstdint>

#include "../../../op_kernel/ffn_antiquant_msd_offset.h"

namespace {
using namespace FFN;

TEST(FFNAntiQuantMsdOffsetTest, Mm1WeightOffsetCrossesUint32Boundary)
{
    constexpr uint32_t k1 = 4096;
    constexpr uint32_t n1 = 8192;
    constexpr uint64_t stride = static_cast<uint64_t>(k1) * n1;

    EXPECT_EQ(CalcMsdWeightOffset(0, n1, k1, 0), 0ULL);
    EXPECT_EQ(CalcMsdWeightOffset(127, n1, k1, 0), 127ULL * stride);
    EXPECT_LT(CalcMsdWeightOffset(127, n1, k1, 0), (1ULL << 32));
    EXPECT_EQ(CalcMsdWeightOffset(128, n1, k1, 0), (1ULL << 32));
    EXPECT_GT(CalcMsdWeightOffset(128, n1, k1, 0), (1ULL << 32) - 1);
    EXPECT_EQ(CalcMsdWeightOffset(129, n1, k1, 0), 129ULL * stride);
}

TEST(FFNAntiQuantMsdOffsetTest, Mm2WeightOffsetDistinguishesExpertFromExpert0)
{
    constexpr uint32_t k2 = 8192;
    constexpr uint32_t n2 = 4096;

    const uint64_t expert0Offset = CalcMsdWeightOffset(0, n2, k2, 0);
    const uint64_t expert128Offset = CalcMsdWeightOffset(128, n2, k2, 0);
    EXPECT_EQ(expert0Offset, 0ULL);
    EXPECT_EQ(expert128Offset, (1ULL << 32));
    EXPECT_NE(expert128Offset, expert0Offset);
    EXPECT_EQ(CalcMsdWeightOffset(129, n2, k2, 0), expert128Offset + static_cast<uint64_t>(k2) * n2);
}

TEST(FFNAntiQuantMsdOffsetTest, WeightOffsetPreservesNonZeroNBlockOffset)
{
    constexpr uint32_t k1 = 4096;
    constexpr uint32_t n1 = 8192;
    constexpr uint32_t k2 = 8192;
    constexpr uint32_t n2 = 4096;
    constexpr uint32_t offsetN = 1024;

    EXPECT_EQ(CalcMsdWeightOffset(128, n1, k1, offsetN), (1ULL << 32) + offsetN);
    EXPECT_EQ(CalcMsdWeightOffset(128, n2, k2, offsetN), (1ULL << 32) + offsetN);
    EXPECT_EQ(CalcMsdWeightOffset(128, n2, k2, offsetN) - CalcMsdWeightOffset(0, n2, k2, offsetN), (1ULL << 32));
}

TEST(FFNAntiQuantMsdOffsetTest, SafeMulU64UsesLimbMultiplication)
{
    constexpr uint64_t lhs = (1ULL << 40) + 12345ULL;
    constexpr uint32_t rhs = 0x10001U;
    uint64_t product = 0;

    EXPECT_TRUE(SafeMulU64(lhs, rhs, product));
    EXPECT_EQ(product, lhs * rhs);
    EXPECT_FALSE(SafeMulU64(UINT64_MAX, 2U, product));
}

TEST(FFNAntiQuantMsdOffsetTest, AMatrixAndOutputOffsetsUse64Bit)
{
    constexpr uint32_t localOffset = 1U << 20;
    constexpr uint32_t n = 8192;
    constexpr uint32_t k = 4096;
    constexpr uint32_t offsetN = 1024;

    EXPECT_EQ(CalcMsdAMatrixOffset(localOffset, k), static_cast<uint64_t>(localOffset) * 2ULL * k);
    EXPECT_GT(CalcMsdAMatrixOffset(localOffset, k), static_cast<uint64_t>(UINT32_MAX));
    EXPECT_EQ(CalcMsdOutOffset(localOffset, n, offsetN), static_cast<uint64_t>(localOffset) * 2ULL * n + offsetN);
    EXPECT_GT(CalcMsdOutOffset(localOffset, n, offsetN), static_cast<uint64_t>(UINT32_MAX));
}
} // namespace
