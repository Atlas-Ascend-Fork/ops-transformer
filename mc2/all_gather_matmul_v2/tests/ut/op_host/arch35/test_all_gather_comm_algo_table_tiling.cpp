/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <string>

#include "op_host/util/op_const_def.h"
#include "../../../../../common/op_host/op_tiling/mc2_tiling_utils.h"
// 表/选择器实现由 test_all_gather_hccl_utils_tiling.cpp 白盒编入（全库一份）。
#include "../../../../op_host/op_tiling/arch35/all_gather_comm_algo_table.h"

namespace {

using namespace Mc2Tiling;

TEST(AllGatherCommAlgoTableTest, GetTableDefaultAndByArchA5)
{
    uint32_t count = 0;
    auto* table = GetAllGatherCommAlgoTable(count);
    ASSERT_NE(table, nullptr);
    EXPECT_GT(count, 0U);

    uint32_t countA5 = 0;
    auto* tableA5 = GetAllGatherCommAlgoTable(countA5, static_cast<uint32_t>(Ops::Base::DAV_3510));
    ASSERT_NE(tableA5, nullptr);
    EXPECT_EQ(countA5, count);
}

TEST(AllGatherCommAlgoTableTest, GetTableByArchA6)
{
    uint32_t count = 0;
    auto* table = GetAllGatherCommAlgoTable(count, static_cast<uint32_t>(Ops::Base::DAV_9201));
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(count, 2U);
}

TEST(AllGatherCommAlgoTableTest, SelectAllGatherAlgoNameCoversLegacyEntry)
{
    auto name = SelectAllGatherAlgoName("AllGatherMatmulV2", "group",
                                        static_cast<uint8_t>(mc2tiling::A5_AICPU_TS_ENGINE), 256, 1024, 2, 8);
    EXPECT_FALSE(name.empty());
}

TEST(AllGatherCommAlgoTableTest, SelectAllGatherAlgoNameByArchA6)
{
    auto name =
        SelectAllGatherAlgoNameByArch("AllGatherMatmulV2", "group", static_cast<uint8_t>(mc2tiling::A5_CCU_ENGINE), 256,
                                      1024, 2, 8, static_cast<uint32_t>(Ops::Base::DAV_9201));
    EXPECT_FALSE(name.empty());
}

} // namespace
