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
#include "../../../op_api/grouped_matmul_950_checker.h"
#include "gmm_api_version_test_utils.h"
#include "gmm_csv_acl_parse_utils.h"
#include "op_api_csv_case_loader.h"
#include "opdev/platform.h"

namespace {

using TensorListPtr = std::unique_ptr<aclTensorList, void (*)(aclTensorList*)>;

class ScopedPlatformSoc {
public:
    explicit ScopedPlatformSoc(op::SocVersion target)
        : previousSoc_(op::GetCurrentPlatformInfo().GetSocVersion()),
          previousArch_(op::GetCurrentPlatformInfo().GetCurNpuArch())
    {
        op::SetPlatformSocVersion(target);
    }

    ~ScopedPlatformSoc()
    {
        op::SetPlatformSocVersion(previousSoc_);
        if (op::GetCurrentPlatformInfo().GetCurNpuArch() != previousArch_) {
            op::SetPlatformNpuArch(previousArch_);
        }
    }

    ScopedPlatformSoc(const ScopedPlatformSoc&) = delete;
    ScopedPlatformSoc& operator=(const ScopedPlatformSoc&) = delete;

private:
    op::SocVersion previousSoc_;
    NpuArch previousArch_;
};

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

struct A16W8OpApiCase {
    explicit A16W8OpApiCase(const csv_map& csvValues)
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

std::vector<A16W8OpApiCase> LoadCases(const std::string& csvPath)
{
    return GetCasesFromCsv<A16W8OpApiCase>(csvPath);
}

std::string MakeCaseName(const testing::TestParamInfo<A16W8OpApiCase>& info)
{
    return ops::ut::MakeSafeParamName(info.param.caseName);
}

TEST(GroupedMatmulA16W8CsvLoad, CsvHasCases)
{
    const auto cases = LoadCases(
        ops::ut::ResolveCsvPath("test_aclnn_grouped_matmul_a16w8.csv", "gmm/grouped_matmul/tests/ut/op_api", __FILE__));
    EXPECT_FALSE(cases.empty());
}

class GroupedMatmulA16W8OpApiTest : public testing::TestWithParam<A16W8OpApiCase> {
protected:
    void SetUp() override
    {
        previousSoc_ = op::GetCurrentPlatformInfo().GetSocVersion();
        previousArch_ = op::GetCurrentPlatformInfo().GetCurNpuArch();
        const auto& values = GetParam().values;
        op::SetPlatformSocVersion(GetCaseSocVersion(values, "socVersion"));
        const auto expectedArch = ReadMap(values, "socVersion") == "DAV_9201" ? NpuArch::DAV_9201 : NpuArch::DAV_3510;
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

TEST_P(GroupedMatmulA16W8OpApiTest, CsvDrivenCase)
{
    GetParam().Run();
}

INSTANTIATE_TEST_SUITE_P(GROUPED_MATMUL_A16W8_CSV, GroupedMatmulA16W8OpApiTest,
                         testing::ValuesIn(LoadCases(ops::ut::ResolveCsvPath(
                             "test_aclnn_grouped_matmul_a16w8.csv", "gmm/grouped_matmul/tests/ut/op_api", __FILE__))),
                         MakeCaseName);

} // namespace

namespace {

using TensorPtr = std::unique_ptr<aclTensor, void (*)(aclTensor*)>;
using ListPtr = std::unique_ptr<aclTensorList, void (*)(aclTensorList*)>;

TensorPtr MakeTensor(const std::vector<int64_t>& shape, aclDataType dtype)
{
    return TensorDesc(shape, dtype, ACL_FORMAT_ND).ToAclType();
}

void DestroyTensorList(aclTensorList* list)
{
    if (list != nullptr) {
        (void)aclDestroyTensorList(list);
    }
}

ListPtr MakeList(const aclTensor* tensor)
{
    const aclTensor* tensors[] = {tensor};
    return ListPtr(aclCreateTensorList(tensors, 1), DestroyTensorList);
}

TEST(Gmm950CheckerExtra, NullInputsCoverOpNameSwitch)
{
    ScopedPlatformSoc socGuard(op::SocVersion::ASCEND950);
    // Out-of-range enum only exercises the checker's generic op-name default branch.
    constexpr auto kUnknownApiVersion = static_cast<gmm::GMMApiVersion>(0xFFFFFFFFU);
    const std::vector<gmm::GMMApiVersion> versions = {gmm::GMMApiVersion::V1,
                                                      gmm::GMMApiVersion::V2,
                                                      gmm::GMMApiVersion::V3,
                                                      gmm::GMMApiVersion::V4,
                                                      gmm::GMMApiVersion::V5,
                                                      gmm::GMMApiVersion::WeightNz,
                                                      gmm::GMMApiVersion::QuantGroupedMatmulInplaceAdd,
                                                      kUnknownApiVersion};
    for (auto version : versions) {
        gmm::GroupedMatmulParams params;
        params.apiVersion = version;
        gmm::AclnnGroupedMatmulDAV3510Checker<aclTensorList> checker(params);
        checker.SetInputName("x", "weight", "perTokenScale", "scale", "groupList");
        EXPECT_EQ(checker.CheckGroupedMatmulDAV3510(), ACLNN_ERR_PARAM_NULLPTR);
    }
}

TEST(Gmm950CheckerExtra, EmptyAndNullElementInputs)
{
    ScopedPlatformSoc socGuard(op::SocVersion::ASCEND950);
    {
        gmm::GroupedMatmulParams params;
        params.apiVersion = gmm::GMMApiVersion::V5;
        ListPtr emptyList(aclCreateTensorList(nullptr, 0), DestroyTensorList);
        ASSERT_NE(emptyList.get(), nullptr);
        params.x = emptyList.get();
        gmm::AclnnGroupedMatmulDAV3510Checker<aclTensorList> checker(params);
        checker.SetInputName("x", "weight", "perTokenScale", "scale", "groupList");
        EXPECT_EQ(checker.CheckGroupedMatmulDAV3510(), ACLNN_ERR_PARAM_INVALID);
    }
    {
        gmm::GroupedMatmulParams params;
        params.apiVersion = gmm::GMMApiVersion::V5;
        const aclTensor* nullTensor = nullptr;
        ListPtr nullElementList(aclCreateTensorList(&nullTensor, 1), DestroyTensorList);
        ASSERT_NE(nullElementList.get(), nullptr);
        params.x = nullElementList.get();
        gmm::AclnnGroupedMatmulDAV3510Checker<aclTensorList> checker(params);
        checker.SetInputName("x", "weight", "perTokenScale", "scale", "groupList");
        EXPECT_EQ(checker.CheckGroupedMatmulDAV3510(), ACLNN_ERR_PARAM_NULLPTR);
    }
    {
        auto x = MakeTensor({64, 32}, ACL_FLOAT16);
        auto weight = MakeTensor({2, 32, 16}, ACL_INT8);
        auto y = MakeTensor({64, 16}, ACL_FLOAT16);
        // aclDestroyTensorList also destroys its member tensors, so transfer tensor ownership to the list.
        auto xList = MakeList(x.get());
        ASSERT_NE(xList.get(), nullptr);
        (void)x.release();
        auto weightList = MakeList(weight.get());
        ASSERT_NE(weightList.get(), nullptr);
        (void)weight.release();
        auto yList = MakeList(y.get());
        ASSERT_NE(yList.get(), nullptr);
        (void)y.release();
        gmm::GroupedMatmulParams params;
        params.apiVersion = gmm::GMMApiVersion::V5;
        params.x = xList.get();
        params.weight = weightList.get();
        params.y = yList.get();
        params.groupTensorOptional = nullptr;
        gmm::AclnnGroupedMatmulDAV3510Checker<aclTensorList> checker(params);
        checker.SetInputName("x", "weight", "perTokenScale", "scale", "groupList");
        EXPECT_EQ(checker.CheckGroupedMatmulDAV3510(), ACLNN_ERR_PARAM_NULLPTR);
    }
}

} // namespace
