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
 * \file test_grouped_matmul_add_arch35_tiling.cpp
 * \brief CSV-driven unit tests for GroupedMatmulAdd arch35 tiling (Ascend950),
 * covering the UB inplace-add path selection and its fallback conditions.
 */

#include <gtest/gtest.h>

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../../../op_host/op_tiling/arch35/grouped_matmul_add_no_quant_tiling.h"
#include "gmm_csv_ge_parse_utils.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

namespace {

struct Arch35TilingCase {
    string caseName;
    string prefix;
    int64_t coreNum = 32;
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
    int64_t groupNum = 1;
    bool result = false;
    bool expectUbAdd = false;
    int64_t aivRatio = 2; // AIV:AIC 配比，缺省 1:2（MIX 1v2）
    // k分组 s-s-s weight 双页表：总量超 L2 且对齐时 host 置位（与 m分组同条件）
    bool expectWeightNoL2Cache = false;
};

vector<gert::TilingContextPara::OpAttr> GetGroupedMatmulAddAttrs()
{
    return {
        {"transpose_x", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        {"transpose_weight", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"group_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
        {"group_list_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
    };
}

void PrepareCompileInfo(optiling::GMMCompileInfo& compileInfo, int64_t coreNum, int64_t aivRatio = 2)
{
    compileInfo = {static_cast<uint32_t>(coreNum),
                   static_cast<uint32_t>(coreNum * aivRatio),
                   262144,
                   524288,
                   134217728,
                   262144,
                   65536,
                   65536,
                   platform_ascendc::SocVersion::ASCEND950,
                   NpuArch::DAV_3510};
}

void RunCase(const Arch35TilingCase& tc)
{
    optiling::GMMCompileInfo compileInfo;
    PrepareCompileInfo(compileInfo, tc.coreNum, tc.aivRatio);

    auto xShape = ops::ut::MakeGertStorageShape({tc.k, tc.m}, {tc.k, tc.m}); // transposeX: [k, m]
    auto wShape = ops::ut::MakeGertStorageShape({tc.k, tc.n}, {tc.k, tc.n}); // [k, n]
    auto groupListShape = ops::ut::MakeGertStorageShape({tc.groupNum}, {tc.groupNum});
    auto yRefShape = ops::ut::MakeGertStorageShape({tc.m, tc.n}, {tc.m, tc.n});
    // 累计分组值：均分 k 到 groupNum 组，供 host 侧分组 K 门控读取。
    std::vector<int64_t> groupListData(static_cast<size_t>(tc.groupNum));
    for (int64_t i = 0; i < tc.groupNum; ++i) {
        groupListData[static_cast<size_t>(i)] = (i + 1) * tc.k / tc.groupNum;
    }

    gert::TilingContextPara tilingContextPara(
        "GroupedMatmulAdd",
        {
            {xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
            {wShape, ge::DT_FLOAT16, ge::FORMAT_ND},
            {groupListShape, ge::DT_INT64, ge::FORMAT_ND, true, groupListData.data()},
            {yRefShape, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {{ops::ut::MakeGertStorageShape({tc.m, tc.n}, {tc.m, tc.n}), ge::DT_FLOAT, ge::FORMAT_ND}},
        GetGroupedMatmulAddAttrs(), &compileInfo, "3510", compileInfo.aicNum, compileInfo.ubSize);

    TilingInfo tilingInfo;
    bool tilingResult = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_EQ(tilingResult, tc.result) << "prefix=" << tc.prefix << ", case=" << tc.caseName;
    if (!tilingResult) {
        return;
    }

    // KERNEL_TYPE 模板参数（ASCENDC_TPL 索引编码）：0 = split_k GM 原子加，1 = UB 显式累加独立 key
    const uint64_t expectTilingKey = tc.expectUbAdd ? 1UL : 0UL;
    ASSERT_EQ(tilingInfo.tilingKey, expectTilingKey) << "prefix=" << tc.prefix;
    ASSERT_GT(tilingInfo.blockNum, 0U) << "prefix=" << tc.prefix;
    auto tilingData = reinterpret_cast<const GroupedMatmulAdd::GmmAddTilingDataParams*>(tilingInfo.tilingData.get());
    ASSERT_EQ(tilingData->gmmAddParams.weightNoL2Cache, tc.expectWeightNoL2Cache ? 1U : 0U) << "prefix=" << tc.prefix;
}

vector<Arch35TilingCase> GetCases()
{
    vector<Arch35TilingCase> cases;
    string csvPath = ops::ut::ResolveCsvPath("test_grouped_matmul_add_arch35_tiling.csv",
                                             "gmm/grouped_matmul_add/tests/ut/op_host", __FILE__);
    ifstream csvData(csvPath, ios::in);
    if (!csvData.is_open()) {
        cout << "cannot open case file " << csvPath << ", maybe not exist" << endl;
        return cases;
    }

    string line;
    size_t lineNo = 0U;
    while (getline(csvData, line)) {
        ++lineNo;
        if (line.empty() || line[0] == '#') {
            continue;
        }
        vector<string> items;
        ops::ut::SplitStr2Vec(line, ",", items);
        if (items.empty() || items[0] == "caseName" || items.size() < 9U) {
            continue;
        }
        try {
            Arch35TilingCase tc;
            size_t idx = 0UL;
            tc.caseName = items[idx++];
            tc.prefix = items[idx++];
            tc.coreNum = stoll(items[idx++]);
            tc.m = stoll(items[idx++]);
            tc.k = stoll(items[idx++]);
            tc.n = stoll(items[idx++]);
            tc.groupNum = stoll(items[idx++]);
            tc.result = ops::ut::ParseBool(items[idx++]);
            tc.expectUbAdd = ops::ut::ParseBool(items[idx++]);
            if (items.size() > idx) {
                tc.aivRatio = stoll(items[idx++]);
            }
            if (items.size() > idx) {
                tc.expectWeightNoL2Cache = ops::ut::ParseBool(items[idx++]);
            }
            cases.push_back(tc);
        } catch (const std::exception& error) {
            ADD_FAILURE() << ops::ut::BuildCsvParseErrorMessage(csvPath, lineNo, "GroupedMatmulAdd arch35 tiling",
                                                                error);
        }
    }
    return cases;
}

string MakeParamName(const testing::TestParamInfo<Arch35TilingCase>& info)
{
    return ops::ut::MakeSafeParamName(info.param.prefix);
}

} // namespace

namespace GroupedMatmulAddArch35TilingUT {

class TestGroupedMatmulAddArch35Tiling : public testing::TestWithParam<Arch35TilingCase> {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_P(TestGroupedMatmulAddArch35Tiling, generalTest)
{
    RunCase(GetParam());
}

INSTANTIATE_TEST_SUITE_P(GROUPED_MATMUL_ADD_950, TestGroupedMatmulAddArch35Tiling, testing::ValuesIn(GetCases()),
                         MakeParamName);

} // namespace GroupedMatmulAddArch35TilingUT
