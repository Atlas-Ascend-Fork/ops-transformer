/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "../../../op_api/grouped_matmul_weight_quant_950_checker.h"
#include "../../../op_api/aclnn_grouped_matmul_v4.h"
#include "../../../op_api/aclnn_grouped_matmul_v5.h"
#include "gmm_api_version_test_utils.h"
#include "gmm_csv_acl_parse_utils.h"
#include "op_api_csv_case_loader.h"
#include "opdev/platform.h"

bool& GroupedMatmulInferShapeStubEnabled();
std::vector<op::Shape>& GroupedMatmulInputShapesForUt();

namespace {

using TensorListPtr = std::unique_ptr<aclTensorList, void (*)(aclTensorList*)>;

TensorListPtr MakeTensorList(const csv_map& values, const std::string& name)
{
    const auto shape = ReadMap(values, name + "Shape");
    const auto destroyList = [](aclTensorList* tensors) { aclDestroyTensorList(tensors); };
    // NULL omits an optional list; NULL_ELEMENT creates a list containing one null tensor.
    if (shape == "NULL") {
        return TensorListPtr(nullptr, destroyList);
    }
    if (shape == "NULL_ELEMENT") {
        const aclTensor* nullTensor = nullptr;
        TensorListPtr tensors(aclCreateTensorList(&nullTensor, 1), destroyList);
        EXPECT_NE(tensors.get(), nullptr);
        return tensors;
    }
    auto tensors =
        ops::ut::BuildAclTensorListDesc(shape, ReadMap(values, name + "Dtype"), ReadMap(values, name + "Format"), false)
            .ToAclType();
    EXPECT_NE(tensors.get(), nullptr);
    return tensors;
}

struct A16W4OpApiCase {
    explicit A16W4OpApiCase(const csv_map& csvValues)
        : caseName(ReadMap(csvValues, "caseName")),
          values(csvValues)
    {}

    void Run() const
    {
        auto x = MakeTensorList(values, "x");
        auto weight = MakeTensorList(values, "weight");
        auto y = MakeTensorList(values, "y");
        auto bias = MakeTensorList(values, "bias");
        auto scale = MakeTensorList(values, "antiquantScale");
        auto offset = MakeTensorList(values, "antiquantOffset");
        std::unique_ptr<aclTensor, void (*)(aclTensor*)> groupList(nullptr,
                                                                   [](aclTensor* tensor) { aclDestroyTensor(tensor); });
        if (ReadMap(values, "groupListShape") != "NULL") {
            groupList = ops::ut::BuildAclTensorDescFromSpec(ReadMap(values, "groupListShape"),
                                                            ReadMap(values, "groupListDtype"),
                                                            ReadMap(values, "groupListFormat"))
                            .ToAclType();
            ASSERT_NE(groupList.get(), nullptr);
            ASSERT_EQ(groupList->GetPlacement(), op::TensorPlacement::kOnDeviceHbm);
        }
        ASSERT_NE(x.get(), nullptr);
        ASSERT_NE(weight.get(), nullptr);
        ASSERT_NE(y.get(), nullptr);
        ASSERT_NE(scale.get(), nullptr);

        gmm::GroupedMatmulParams params;
        params.x = x.get();
        params.weight = weight.get();
        params.y = y.get();
        params.biasOptional = bias.get();
        params.antiquantScaleOptional = scale.get();
        params.antiquantOffsetOptional = offset.get();
        params.groupTensorOptional = groupList.get();
        params.xDtype = static_cast<op::DataType>(ops::ut::ParseAclDtype(ReadMap(values, "xDtype")));
        // Match the public API's stride-based transpose detection.
        params.transposeWeight = gmm::IsTransposeLastTwoDims((*weight)[0]);
        params.transposeX = ops::ut::ParseBool(ReadMap(values, "transposeX"));
        params.apiVersion = gmm_test::ParseApiVersion(ReadMap(values, "api"));
        params.groupType = std::stoll(ReadMap(values, "groupType"));
        params.splitItem = std::stoll(ReadMap(values, "splitItem"));
        params.groupListType = std::stoll(ReadMap(values, "groupListType"));
        params.activeType = std::stoll(ReadMap(values, "activeType"));
        EXPECT_EQ(gmm::AclnnGroupedMatmulWeightQuantDAV3510Checker(params).CheckGroupedMatmulWeightQuantDAV3510(),
                  ops::ut::ParseAclnnStatus(ReadMap(values, "expectRet")));
    }

    std::string caseName;
    csv_map values;
};

std::vector<A16W4OpApiCase> LoadCases(const std::string& csvPath)
{
    return GetCasesFromCsv<A16W4OpApiCase>(csvPath);
}

std::string MakeCaseName(const testing::TestParamInfo<A16W4OpApiCase>& info)
{
    return ops::ut::MakeSafeParamName(info.param.caseName);
}

TEST(GroupedMatmulA16W4CsvLoad, CsvHasCases)
{
    const auto cases = LoadCases(
        ops::ut::ResolveCsvPath("test_aclnn_grouped_matmul_a16w4.csv", "gmm/grouped_matmul/tests/ut/op_api", __FILE__));
    EXPECT_FALSE(cases.empty());
}

class GroupedMatmulA16W4OpApiTest : public testing::TestWithParam<A16W4OpApiCase> {
protected:
    void SetUp() override
    {
        previousSoc_ = op::GetCurrentPlatformInfo().GetSocVersion();
        previousArch_ = op::GetCurrentPlatformInfo().GetCurNpuArch();
        const auto& values = GetParam().values;
        const auto socToken = ReadMap(values, "socVersion");
        static const std::map<std::string, NpuArch> archMap = {
            {"DAV_9201", NpuArch::DAV_9201}, {"DAV_9202", NpuArch::DAV_9202}, {"DAV_3510", NpuArch::DAV_3510}};
        auto archIt = archMap.find(socToken);
        if (archIt == archMap.end()) {
            ADD_FAILURE() << "Unsupported socVersion in CSV: " << socToken;
            archIt = archMap.find("DAV_9201");
        }
        const auto expectedArch = archIt->second;
        op::SetPlatformSocVersion(expectedArch == NpuArch::DAV_9202 ? op::SocVersion::ASCEND960DT :
                                                                      GetCaseSocVersion(values, "socVersion"));
        if (expectedArch == NpuArch::DAV_9202) {
            op::SetPlatformNpuArch(expectedArch);
        }
        ASSERT_EQ(op::GetCurrentPlatformInfo().GetCurNpuArch(), expectedArch);
    }

    void TearDown() override
    {
        op::SetPlatformSocVersion(previousSoc_);
        if (op::GetCurrentPlatformInfo().GetCurNpuArch() != previousArch_) {
            op::SetPlatformNpuArch(previousArch_);
        }
    }

private:
    op::SocVersion previousSoc_ = op::SocVersion::ASCEND910B;
    NpuArch previousArch_ = NpuArch::DAV_RESV;
};

TEST_P(GroupedMatmulA16W4OpApiTest, CsvDrivenCase)
{
    GetParam().Run();
}

INSTANTIATE_TEST_SUITE_P(GROUPED_MATMUL_A16W4_CSV, GroupedMatmulA16W4OpApiTest,
                         testing::ValuesIn(LoadCases(ops::ut::ResolveCsvPath(
                             "test_aclnn_grouped_matmul_a16w4.csv", "gmm/grouped_matmul/tests/ut/op_api", __FILE__))),
                         MakeCaseName);

class GroupedMatmulA16W4HighRankOpApiTest : public testing::Test {
protected:
    void SetUp() override
    {
        previousSoc_ = op::GetCurrentPlatformInfo().GetSocVersion();
        previousArch_ = op::GetCurrentPlatformInfo().GetCurNpuArch();
        previousStub_ = GroupedMatmulInferShapeStubEnabled();
        op::SetPlatformSocVersion(op::SocVersion::ASCEND960DT);
        GroupedMatmulInferShapeStubEnabled() = true;
    }

    void TearDown() override
    {
        GroupedMatmulInputShapesForUt().clear();
        GroupedMatmulInferShapeStubEnabled() = previousStub_;
        op::SetPlatformSocVersion(previousSoc_);
        if (op::GetCurrentPlatformInfo().GetCurNpuArch() != previousArch_) {
            op::SetPlatformNpuArch(previousArch_);
        }
    }

    void CheckPublicApi(bool v5, const std::string& xShape, const std::string& yShape, aclnnStatus expected,
                        const op::Shape& expectedL0Shape)
    {
        auto x = ops::ut::BuildAclTensorListDesc(xShape, "FLOAT16", "ND").ToAclType();
        auto weight = ops::ut::BuildAclTensorListDesc("24:16", "INT4", "ND").ToAclType();
        auto scale = ops::ut::BuildAclTensorListDesc("16", "FLOAT16", "ND").ToAclType();
        auto y = ops::ut::BuildAclTensorListDesc(yShape, "FLOAT16", "ND", false).ToAclType();
        const auto originalShape = (*y)[0]->GetViewShape();
        GroupedMatmulInputShapesForUt().clear();
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        auto status =
            v5 ? aclnnGroupedMatmulV5GetWorkspaceSize(x.get(), weight.get(), nullptr, nullptr, nullptr, scale.get(),
                                                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, -1, 0, 0,
                                                      nullptr, y.get(), nullptr, nullptr, &workspaceSize, &executor) :
                 aclnnGroupedMatmulV4GetWorkspaceSize(x.get(), weight.get(), nullptr, nullptr, nullptr, scale.get(),
                                                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, -1, 0, 0,
                                                      y.get(), nullptr, nullptr, &workspaceSize, &executor);
        EXPECT_EQ(status, expected);
        EXPECT_EQ((*y)[0]->GetViewShape(), originalShape);
        if (expected == ACLNN_SUCCESS) {
            ASSERT_EQ(GroupedMatmulInputShapesForUt().size(), 1U);
            EXPECT_EQ(GroupedMatmulInputShapesForUt()[0], expectedL0Shape);
        }
        if (executor != nullptr) {
            aclDestroyAclOpExecutor(executor);
        }
    }

private:
    op::SocVersion previousSoc_{};
    NpuArch previousArch_{};
    bool previousStub_ = false;
};

TEST_F(GroupedMatmulA16W4HighRankOpApiTest, FlattenRestoreV4V5)
{
    for (auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        op::SetPlatformNpuArch(arch);
        for (bool v5 : {false, true}) {
            CheckPublicApi(v5, "2:3:24", "2:3:16", ACLNN_SUCCESS, op::Shape{6, 24});
            CheckPublicApi(v5, "2:2:3:24", "2:2:3:16", ACLNN_SUCCESS, op::Shape{12, 24});
            // A remaining strided view must be rejected before creating the flattened ND view.
            CheckPublicApi(v5, "2:3:24#24:48:1", "2:3:16", ACLNN_ERR_PARAM_INVALID, op::Shape{});
            CheckPublicApi(v5, "2:3:24", "6:16", ACLNN_ERR_PARAM_INVALID, op::Shape{});
            CheckPublicApi(v5, "2:3:24", "2:3:18", ACLNN_ERR_PARAM_INVALID, op::Shape{});
        }
    }
}

} // namespace
