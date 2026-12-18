/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "../../../../tests/ut/framework_normal/common/gmm_csv_parse_utils.h"

namespace GmmMxAswUt {
// Host 用输入列生成 tiling，适配层用同一行的期望值检查字段传递。
struct AswCase {
    std::string name;
    bool hiF4, hasBias;
    uint32_t cores, groups, m, k, n, l1KiB;
    uint32_t baseM, baseN, baseK, stepKa, stepKb, stages, dbL0C;
};

inline std::vector<AswCase> LoadCases()
{
    const auto path = ops::ut::ResolveCsvPath("test_mx_asw_cases.csv", "gmm/grouped_matmul/tests/ut", __FILE__);
    std::ifstream csv(path);
    std::vector<AswCase> cases;
    std::string line;
    std::getline(csv, line);
    while (std::getline(csv, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        AswCase c{};
        std::string extra;
        if (!(row >> c.name >> c.hiF4 >> c.hasBias >> c.cores >> c.groups >> c.m >> c.k >> c.n >> c.l1KiB >> c.baseM >>
              c.baseN >> c.baseK >> c.stepKa >> c.stepKb >> c.stages >> c.dbL0C) ||
            row >> extra) {
            ADD_FAILURE() << path << " invalid row: " << line;
            continue;
        }
        cases.push_back(c);
    }
    EXPECT_FALSE(cases.empty()) << path;
    return cases;
}

inline std::string CaseName(const testing::TestParamInfo<AswCase>& info)
{
    return info.param.name;
}
} // namespace GmmMxAswUt
