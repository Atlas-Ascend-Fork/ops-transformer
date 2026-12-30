/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "../../../op_graph/fallback_grouped_matmul_finalize_routing.cpp"

TEST(GroupedMatmulFinalizeRoutingFallback, LastTwoDimensionsRequireRankAtLeastTwo)
{
    std::vector<int64_t> shape{8};
    std::vector<int64_t> strides{1};
    EXPECT_FALSE(fallback::SetShapeAndStrideForLastTwoDimForGMMFinalizeRouting(shape, strides));
    EXPECT_EQ(shape, std::vector<int64_t>({8}));
    EXPECT_EQ(strides, std::vector<int64_t>({1}));

    shape = {8, 16};
    strides = {16, 1};
    ASSERT_TRUE(fallback::SetShapeAndStrideForLastTwoDimForGMMFinalizeRouting(shape, strides));
    EXPECT_EQ(shape, std::vector<int64_t>({16, 8}));
    EXPECT_EQ(strides, std::vector<int64_t>({1, 16}));
}
