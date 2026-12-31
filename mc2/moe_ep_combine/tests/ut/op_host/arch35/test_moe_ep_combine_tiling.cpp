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
 * \file test_moe_ep_combine_tiling.cpp
 * \brief MoeEpCombine host tiling UT
 */

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "../../../../op_kernel/moe_ep_combine_base.h"
#include "../../../../op_kernel/moe_ep_combine_tiling.h"
#include "../../../../../common/moe/op_host/op_tiling/moe_ep_window_layout.h"
#include "../../../../../common/moe/op_kernel/moe_shared_jetty_context.h"

namespace MoeEpCombineUT {

static const std::string OP_NAME = "MoeEpCombine";
static constexpr uint64_t WIN_ALIGN = 512UL;
static constexpr uint64_t SKIP_KEY = UINT64_MAX;

static uint64_t AlignWin(uint64_t value)
{
    return (value + WIN_ALIGN - 1UL) / WIN_ALIGN * WIN_ALIGN;
}

static int64_t CalcPackedMetadataElements(int64_t epWorldSize, int64_t numTokens, int64_t topK, int64_t recvCapacity)
{
    uint64_t metadataRankOffsetsOffset = AlignWin(static_cast<uint64_t>(recvCapacity) * 4UL * sizeof(int32_t));
    uint64_t localRecvIndexOffset =
        metadataRankOffsetsOffset + AlignWin((static_cast<uint64_t>(epWorldSize) + 1UL) * sizeof(int32_t));
    uint64_t packedBytes = localRecvIndexOffset +
                           AlignWin(static_cast<uint64_t>(numTokens) * static_cast<uint64_t>(topK) * sizeof(int32_t)) +
                           4UL * AlignWin(static_cast<uint64_t>(recvCapacity) * sizeof(int32_t));
    return static_cast<int64_t>(packedBytes / sizeof(int32_t));
}

struct MoeEpCombineTestParam {
    std::string caseName;
    int64_t epWorldSize;
    int64_t epRankId;
    int64_t numExperts;
    int64_t nmt;
    int64_t cclBufferSize;
    int64_t topoType;
    int64_t rankNumPerServer;
    std::initializer_list<int64_t> contextShape;
    ge::DataType contextDtype;
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    std::initializer_list<int64_t> topkIdxShape;
    ge::DataType topkIdxDtype;
    ge::DataType metadataDtype;
    ge::DataType numRecvDtype;
    bool withTopkWeights;
    ge::DataType topkWeightsDtype;
    bool useWrongMetadataLen;
    ge::graphStatus status;
};

inline std::ostream& operator<<(std::ostream& os, const MoeEpCombineTestParam& param)
{
    return os << param.caseName;
}

static MoeEpCombineTestParam g_testCases[] = {
    // success: direct, no weights
    {"success_direct_no_weights",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_SUCCESS},
    // success: with topk weights
    {"success_with_weights",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_FLOAT16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     true,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_SUCCESS},
    // success: hybrid topo (serverNum>1)
    {"success_hybrid",
     8,
     0,
     16,
     4,
     16 * 1024 * 1024,
     1,
     4,
     {2052},
     ge::DT_INT32,
     {16, 256},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_SUCCESS},
    // fail attrs
    {"fail_ep_world_size_1",
     1,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_ep_rank_id",
     2,
     2,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_num_experts_not_divisible",
     2,
     0,
     5,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_nmt_zero",
     2,
     0,
     4,
     0,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_ccl_zero",
     2,
     0,
     4,
     4,
     0,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_topo_invalid",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     3,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_rank_per_server",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     3,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    // fail dtypes
    {"fail_context_dtype",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_BF16,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_x_dtype",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_FLOAT,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_topk_idx_dtype",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT64,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_metadata_dtype",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT64,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_num_recv_dtype",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT32,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_weights_dtype",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     true,
     ge::DT_BF16,
     false,
     ge::GRAPH_FAILED},
    // fail shapes
    {"fail_x_hidden",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 9000},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_topk_dim0",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {0, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_x_capacity",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {100, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
    {"fail_metadata_len",
     2,
     0,
     4,
     4,
     4 * 1024 * 1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     true,
     ge::GRAPH_FAILED},
    {"fail_ccl_too_small",
     2,
     0,
     4,
     4,
     1024,
     0,
     1,
     {2052},
     ge::DT_INT32,
     {8, 128},
     ge::DT_BF16,
     {4, 2},
     ge::DT_INT32,
     ge::DT_INT32,
     ge::DT_INT64,
     false,
     ge::DT_FLOAT,
     false,
     ge::GRAPH_FAILED},
};

class MoeEpCombineArch35TilingTest : public testing::TestWithParam<MoeEpCombineTestParam> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MoeEpCombineArch35TilingTest SetUp." << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MoeEpCombineArch35TilingTest TearDown." << std::endl;
    }
};

static struct MoeEpCombineCompileInfo {
} compileInfo;

static gert::TilingContextPara BuildTilingContextPara(const MoeEpCombineTestParam& param,
                                                      const std::string& commAlg = "auto", int64_t contextElements = 0,
                                                      bool allowMultipleReduction = false)
{
    std::cout << "[TEST_CASE] " << param.caseName << std::endl;
    gert::StorageShape contextShape = {param.contextShape, param.contextShape};
    if (contextElements > 0) {
        contextShape = {{contextElements}, {contextElements}};
    }
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape topkIdxShape = {param.topkIdxShape, param.topkIdxShape};

    int64_t numLocalExperts = param.numExperts / (param.epWorldSize == 0 ? 1 : param.epWorldSize);
    if (param.epWorldSize <= 0 || param.numExperts % param.epWorldSize != 0) {
        numLocalExperts = 2;
    }
    gert::StorageShape numRecvShape = {{numLocalExperts}, {numLocalExperts}};

    int64_t numTokens = 4;
    int64_t topK = 2;
    int64_t recvCapacity = 8;
    auto xIt = param.xShape.begin();
    if (param.xShape.size() >= 1) {
        recvCapacity = *xIt;
    }
    auto tkIt = param.topkIdxShape.begin();
    if (param.topkIdxShape.size() >= 2) {
        numTokens = *tkIt;
        topK = *(tkIt + 1);
    }
    int64_t packed =
        CalcPackedMetadataElements(param.epWorldSize > 0 ? param.epWorldSize : 2, numTokens > 0 ? numTokens : 4,
                                   topK > 0 ? topK : 2, recvCapacity > 0 ? recvCapacity : 8);
    if (param.useWrongMetadataLen) {
        packed = packed + 1;
    }
    gert::StorageShape metadataShape = {{packed}, {packed}};

    using TD = gert::TilingContextPara::TensorDescription;
    static const TD ABSENT = {{}, ge::DT_UNDEFINED, ge::FORMAT_NULL};

    std::vector<TD> inputTensorDesc_ = {
        {contextShape, param.contextDtype, ge::FORMAT_ND}, {xShape, param.xDtype, ge::FORMAT_ND},
        {topkIdxShape, param.topkIdxDtype, ge::FORMAT_ND}, {metadataShape, param.metadataDtype, ge::FORMAT_ND},
        {numRecvShape, param.numRecvDtype, ge::FORMAT_ND},
    };
    if (param.withTopkWeights) {
        gert::StorageShape weightsShape = {{recvCapacity}, {recvCapacity}};
        inputTensorDesc_.push_back({weightsShape, param.topkWeightsDtype, ge::FORMAT_ND});
    } else {
        inputTensorDesc_.push_back(ABSENT);
    }

    inputTensorDesc_.push_back(ABSENT); // Optional num_recv_tokens_per_rank.

    // OpDef 无 Output；占位以通过 CreateComputeNodeInfo（同 attention_to_ffn）
    std::vector<TD> outputTensorDesc_ = {{{}, ge::DT_INT64, ge::FORMAT_ND}};

    std::vector<gert::TilingContextPara::OpAttr> attrs_ = {
        {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.epWorldSize)},
        {"ep_rank_id", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.epRankId)},
        {"num_experts", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.numExperts)},
        {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.nmt)},
        {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.cclBufferSize)},
        {"topo_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.topoType)},
        {"rank_num_per_server", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.rankNumPerServer)},
        {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>(commAlg)},
        {"allow_multiple_reduction", Ops::Transformer::AnyValue::CreateFrom<bool>(allowMultipleReduction)},
    };

    return gert::TilingContextPara(OP_NAME, inputTensorDesc_, outputTensorDesc_, attrs_, &compileInfo, "3510");
}

TEST_P(MoeEpCombineArch35TilingTest, GeneralCases)
{
    auto param = GetParam();
    auto tilingContextPara = BuildTilingContextPara(param);
    ExecuteTestCase(tilingContextPara, param.status, SKIP_KEY, "", {});
}

INSTANTIATE_TEST_CASE_P(MoeEpCombineTilingUT, MoeEpCombineArch35TilingTest, testing::ValuesIn(g_testCases));

TEST(MoeEpCombineArch35RoutingTest, RejectsMissingSlotTokenIds)
{
    const auto& param = g_testCases[0];
    auto inputs = BuildTilingContextPara(param);
    auto& shape = inputs.inputTensorDesc_[3].shape_; // recv_src_metadata
    const int64_t capacity = *param.xShape.begin();
    const int64_t truncated =
        shape.GetStorageShape().GetDim(0) - AlignWin(capacity * sizeof(int32_t)) / sizeof(int32_t);
    shape = {{truncated}, {truncated}};
    ExecuteTestCase(inputs, ge::GRAPH_FAILED, SKIP_KEY, "", {});
}

TEST(MoeEpCombineArch35RoutingTest, OptionalRankCounts)
{
    const auto& param = g_testCases[0];
    const int64_t ep = param.epWorldSize;
    auto inputs = BuildTilingContextPara(param);
    auto& counts = inputs.inputTensorDesc_.back();
    TilingInfo withoutCounts;
    ASSERT_TRUE(ExecuteTiling(inputs, withoutCounts));
    counts = {{{ep}, {ep}}, ge::DT_INT32, ge::FORMAT_ND};
    TilingInfo withCounts;
    ASSERT_TRUE(ExecuteTiling(inputs, withCounts));
    EXPECT_EQ(withoutCounts.tilingKey, withCounts.tilingKey);

    counts.dtype_ = ge::DT_INT64;
    ExecuteTestCase(inputs, ge::GRAPH_FAILED, SKIP_KEY, "", {});
    counts = {{{ep + 1}, {ep + 1}}, ge::DT_INT32, ge::FORMAT_ND};
    ExecuteTestCase(inputs, ge::GRAPH_FAILED, SKIP_KEY, "", {});
}

TEST(MoeEpCombineArch35RoutingTest, MissingReductionAttrUsesDefaultKey)
{
    auto params = BuildTilingContextPara(g_testCases[0]);
    TilingInfo explicitDefault;
    ASSERT_TRUE(ExecuteTiling(params, explicitDefault));
    params.attrs_.pop_back();
    TilingInfo implicitDefault;
    ASSERT_TRUE(ExecuteTiling(params, implicitDefault));
    EXPECT_EQ(implicitDefault.tilingKey, explicitDefault.tilingKey);
}

TEST(MoeEpCombineArch35RoutingTest, DirectAutoSharesCombineReceiveWindow)
{
    using namespace Mc2Tiling;
    // H=225, K=32: the ordinary slot is 512 bytes and the partial slot is 1024 bytes.
    for (uint32_t ep : {4U, 16U, 32U}) {
        MoeEpWindowLayoutParams params{ep, 8U, 16U, 32U, 225U, MOE_EP_NETWORK_DIRECT, ep, 1U, MOE_EP_COMM_ALG_AUTO};
        MoeEpWindowLayout regular{}, reduced{};
        ASSERT_EQ(CalcMoeEpWindowLayout(params, regular), ge::GRAPH_SUCCESS);
        params.allowMultipleReduction = true;
        ASSERT_EQ(CalcMoeEpWindowLayout(params, reduced), ge::GRAPH_SUCCESS);

        const uint64_t receiveBytes = std::max(16U * 32U * 512U, 16U * ep * 1024U);
        EXPECT_EQ(regular.combineReservedPerSlotBytes, 512U);
        EXPECT_EQ(regular.combineWeightOffset, 450U);
        EXPECT_EQ(reduced.combineReservedPerSlotBytes, 1024U);
        EXPECT_EQ(reduced.combineWeightOffset, 480U);
        EXPECT_EQ(regular.combineDataSize, receiveBytes);
        EXPECT_EQ(reduced.combineDataSize, receiveBytes);
        EXPECT_EQ(reduced.winDataOffset, regular.winDataOffset);
        EXPECT_LE(16U * ep * 1024U, reduced.dispatchRecvDataSize);
        EXPECT_EQ(regular.combineDataWinOffset, regular.winDataOffset + regular.dispatchRecvDataSize);
        EXPECT_EQ(reduced.combineDataWinOffset, regular.combineDataWinOffset);
        EXPECT_EQ(regular.payloadStashWinOffset, regular.combineDataWinOffset + receiveBytes);
        EXPECT_EQ(reduced.payloadStashWinOffset, regular.payloadStashWinOffset);
        EXPECT_EQ(regular.requiredBytes, regular.payloadStashWinOffset + regular.payloadStashWinSize);
        EXPECT_EQ(reduced.requiredBytes, regular.requiredBytes);
    }
}

TEST(MoeEpCombineArch35RoutingTest, HybridAutoSharesCombineReceiveWindow)
{
    using namespace Mc2Tiling;
    MoeEpWindowLayoutParams params{32U, 8U, 16U, 32U, 225U, MOE_EP_NETWORK_HYBRID, 16U, 2U, MOE_EP_COMM_ALG_AUTO};
    MoeEpWindowLayout regular{}, reduced{};
    ASSERT_EQ(CalcMoeEpWindowLayout(params, regular), ge::GRAPH_SUCCESS);
    params.allowMultipleReduction = true;
    ASSERT_EQ(CalcMoeEpWindowLayout(params, reduced), ge::GRAPH_SUCCESS);

    constexpr uint64_t receiveBytes = 16U * 32U * 1024U;
    EXPECT_EQ(regular.combineReservedPerSlotBytes, 512U);
    EXPECT_EQ(reduced.combineReservedPerSlotBytes, 1024U);
    EXPECT_EQ(regular.combineDataSize, receiveBytes);
    EXPECT_EQ(reduced.combineDataSize, receiveBytes);
    EXPECT_LE(reduced.winDataOffset + receiveBytes, reduced.scaleoutRecvStatusOffset);
    EXPECT_EQ(reduced.scaleoutRecvStatusSize, 2U * 16U * 512U);
    EXPECT_EQ(reduced.combineDataWinOffset, reduced.scaleoutRecvStatusOffset + reduced.scaleoutRecvStatusSize);
    EXPECT_EQ(reduced.combineDataWinOffset, regular.combineDataWinOffset);
    EXPECT_EQ(reduced.payloadStashWinOffset, regular.payloadStashWinOffset);
    EXPECT_EQ(reduced.requiredBytes, regular.requiredBytes);
}

TEST(MoeEpCombineArch35RoutingTest, ClosOnlyReservesOrdinaryWindowAndRejectsLocalReduce)
{
    using namespace Mc2Tiling;
    MoeEpWindowLayoutParams params{
        32U, 8U, 16U, 32U, 225U, MOE_EP_NETWORK_DIRECT, 32U, 1U, MOE_EP_COMM_ALG_SHARED_JETTY};
    MoeEpWindowLayout layout{};
    ASSERT_EQ(CalcMoeEpWindowLayout(params, layout), ge::GRAPH_SUCCESS);
    EXPECT_EQ(layout.combineDataSize, 16U * 32U * 512U);
    EXPECT_EQ(layout.payloadStashWinOffset, layout.combineDataWinOffset + layout.combineDataSize);
    params.allowMultipleReduction = true;
    MoeEpWindowLayout reduced{};
    EXPECT_EQ(CalcMoeEpWindowLayout(params, reduced), ge::GRAPH_FAILED);
}

TEST(MoeEpCombineArch35RoutingTest, TokenCountLimit)
{
    auto param = g_testCases[0];
    const std::initializer_list<int64_t> atLimit = {param.nmt, 2};
    const std::initializer_list<int64_t> overLimit = {param.nmt + 1, 2};
    param.topkIdxShape = atLimit;
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(BuildTilingContextPara(param), result));
    param.topkIdxShape = overLimit;
    ExecuteTestCase(BuildTilingContextPara(param), ge::GRAPH_FAILED, SKIP_KEY, "", {});
}

TEST(MoeEpCombineArch35RoutingTest, HybridLocalReduceUsesAutoTemplate)
{
    for (bool weights : {false, true}) {
        auto param = g_testCases[2];
        param.withTopkWeights = weights;
        const int64_t ep = param.epWorldSize;
        auto args = BuildTilingContextPara(param, "auto", 2052, true);
        args.inputTensorDesc_.back() = {{{ep}, {ep}}, ge::DT_INT32, ge::FORMAT_ND};
        TilingInfo reduced;
        ASSERT_TRUE(ExecuteTiling(args, reduced));
        auto regular = BuildTilingContextPara(param);
        TilingInfo ordinary;
        ASSERT_TRUE(ExecuteTiling(regular, ordinary));
        EXPECT_NE(reduced.tilingKey, ordinary.tilingKey);
    }
}

TEST(MoeEpCombineArch35RoutingTest, DirectLocalReduceRequiresGroupMetadataAndRankCounts)
{
    for (bool weights : {false, true}) {
        auto param = g_testCases[0];
        param.withTopkWeights = weights;
        param.topkWeightsDtype = ge::DT_FLOAT;
        auto args = BuildTilingContextPara(param, "auto", 2052, true);
        const int64_t ep = param.epWorldSize;
        auto& counts = args.inputTensorDesc_.back();
        counts = {{{ep}, {ep}}, ge::DT_INT32, ge::FORMAT_ND};
        TilingInfo reduced;
        ASSERT_TRUE(ExecuteTiling(args, reduced));
        auto regular = BuildTilingContextPara(param);
        TilingInfo direct;
        ASSERT_TRUE(ExecuteTiling(regular, direct));
        EXPECT_NE(reduced.tilingKey, direct.tilingKey);
        counts.dtype_ = ge::DT_INT64;
        ExecuteTestCase(args, ge::GRAPH_FAILED, SKIP_KEY, "", {});
        counts = {{{ep + 1}, {ep + 1}}, ge::DT_INT32, ge::FORMAT_ND};
        ExecuteTestCase(args, ge::GRAPH_FAILED, SKIP_KEY, "", {});
        counts = {{{1, ep}, {1, ep}}, ge::DT_INT32, ge::FORMAT_ND};
        ExecuteTestCase(args, ge::GRAPH_FAILED, SKIP_KEY, "", {});
        counts = {{}, ge::DT_UNDEFINED, ge::FORMAT_NULL};
        ExecuteTestCase(args, ge::GRAPH_FAILED, SKIP_KEY, "", {});
    }
}

TEST(MoeEpCombineArch35RoutingTest, LocalReduceRejectsInsufficientUb)
{
    const auto& param = g_testCases[0];
    const int64_t ep = param.epWorldSize;
    auto args = BuildTilingContextPara(param, "auto", 2052, true);
    args.inputTensorDesc_.back() = {{{ep}, {ep}}, ge::DT_INT32, ge::FORMAT_ND};
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(args, result));
    args.ubSize_ = 1024U;
    ExecuteTestCase(args, ge::GRAPH_FAILED, SKIP_KEY, "", {});
}

TEST(MoeEpCombineArch35RoutingTest, LocalReducePrefetchesMultipleBatchesWithinUbBudget)
{
    using namespace MoeEpLocalReduceLayout;
    struct Case {
        int64_t ep;
        int64_t hidden;
        int64_t topK;
    };
    const Case cases[] = {{4, 7168, 6}, {8, 7168, 6}, {8, 8192, 32}};
    for (const auto& item : cases) {
        const int64_t ep = item.ep;
        for (const bool weighted : {false, true}) {
            auto param = g_testCases[0];
            const std::initializer_list<int64_t> xShape = {64, item.hidden};
            const std::initializer_list<int64_t> topkShape = {4, item.topK};
            param.xShape = xShape;
            param.topkIdxShape = topkShape;
            param.epWorldSize = ep;
            param.rankNumPerServer = ep;
            param.numExperts = 256;
            param.cclBufferSize = 64 * 1024 * 1024;
            param.withTopkWeights = weighted;
            auto args = BuildTilingContextPara(param, "auto", 2052, true);
            args.inputTensorDesc_.back() = {{{ep}, {ep}}, ge::DT_INT32, ge::FORMAT_ND};
            TilingInfo result;
            ASSERT_TRUE(ExecuteTiling(args, result));
            ASSERT_GE(result.tilingDataSize, sizeof(MoeEpCombineTilingData));
            const auto* data = reinterpret_cast<const MoeEpCombineTilingData*>(result.tilingData.get());
            const auto& info = data->moeEpCombineInfo;
            const auto& cfg = info.localReduce;
            EXPECT_GE(cfg.planGroups, MIN_PLAN_GROUPS);
            EXPECT_LE(cfg.planGroups, MAX_PLAN_GROUPS);
            EXPECT_GE(cfg.chunkRows, cfg.batchGroups);
            EXPECT_LE(cfg.chunkRows, cfg.batchGroups * info.cfg.topK);
            EXPECT_EQ(cfg.planGroups % UB_BLOCK_WORDS, 0U);
            const uint32_t columns = (weighted || ep >= item.topK) ? 2U : 1U;
            const bool simt = weighted;
            const uint32_t weightPitch =
                simt ? Mc2Tiling::AlignMoeEpUb(info.cfg.topK * sizeof(float)) / sizeof(float) : 0U;
            const uint32_t words = UB_BLOCK_WORDS + cfg.planGroups * (2U + columns * info.cfg.topK + weightPitch);
            EXPECT_EQ(cfg.packetBytes, cfg.batchGroups * cfg.rowBytes);
            EXPECT_EQ(cfg.bankBytes, (GROUP_HEADER_WORDS + 4U * cfg.memberPitch) * sizeof(uint32_t));
            EXPECT_EQ(cfg.planBytes, words * sizeof(uint32_t));
            const uint64_t fixed = MoeEpCombineLayout::HCOMM_INIT_BYTES + MoeEpCombineLayout::HCOMM_BATCH_BYTES +
                                   Mc2Tiling::MOE_EP_WIN_ALIGN + Mc2Tiling::AlignMoeEpUb((ep + 1) * sizeof(int32_t)) +
                                   MOE_EP_CORE_DIAG_RECORD_BYTES + 2U * Mc2Tiling::MOE_EP_UB_ALIGN;
            const uint64_t rowBytes = cfg.rowBytes;
            const uint64_t used =
                fixed + cfg.planBytes + BANK_COUNT * cfg.bankBytes + 2U * (cfg.packetBytes + cfg.chunkRows * rowBytes);
            EXPECT_LE(used, std::min(info.totalUbSize, simt ? MIXED_UB_LIMIT : LOCAL_REDUCE_UB_LIMIT));
            if (item.topK == 32 && weighted) {
                EXPECT_LT(cfg.planGroups, MAX_PLAN_GROUPS);
            }
            if (item.topK == 6 && info.totalUbSize >= (simt ? MIXED_UB_LIMIT : LOCAL_REDUCE_UB_LIMIT)) {
                // With only one member column, the smaller plan leaves room for a fourth output group.
                if (columns == 1U) {
                    EXPECT_EQ(cfg.planGroups, MIN_PLAN_GROUPS);
                    EXPECT_EQ(cfg.batchGroups, 4U);
                } else {
                    EXPECT_EQ(cfg.planGroups, MAX_PLAN_GROUPS);
                    EXPECT_EQ(cfg.batchGroups, simt ? 2U : 3U);
                }
                EXPECT_EQ(cfg.chunkRows, 4U);
            }
        }
    }
}

TEST(MoeEpCombineArch35RoutingTest, ClosOnlyAlwaysUsesSharedTemplate)
{
    for (int64_t ep : {2, 8, 15, 16, 32, 64}) {
        SCOPED_TRACE(ep);
        auto param = g_testCases[0];
        param.epWorldSize = ep;
        param.epRankId = 0;
        param.numExperts = ep * 2;
        param.rankNumPerServer = ep;
        param.topoType = 0;
        param.cclBufferSize = 64 * 1024 * 1024;
        TilingInfo automatic;
        TilingInfo closOnly;
        ASSERT_TRUE(ExecuteTiling(BuildTilingContextPara(param, "auto", 2052), automatic));
        ASSERT_TRUE(ExecuteTiling(
            BuildTilingContextPara(param, "clos_only", sizeof(Mc2Kernel::MoeSharedJettyContext) / sizeof(int32_t)),
            closOnly));
        EXPECT_NE(closOnly.tilingKey, automatic.tilingKey);
        ExecuteTestCase(BuildTilingContextPara(param, "clos_only", 2052), ge::GRAPH_FAILED, SKIP_KEY, "", {});
        ExecuteTestCase(BuildTilingContextPara(param, "", 2052), ge::GRAPH_FAILED, SKIP_KEY, "", {});
    }
}

TEST(MoeEpCombineArch35RoutingTest, ClosOnlyRejectsHybridTopology)
{
    auto param = g_testCases[0];
    param.epWorldSize = 8;
    param.numExperts = 16;
    param.topoType = 1;
    param.rankNumPerServer = 4;
    ExecuteTestCase(
        BuildTilingContextPara(param, "clos_only", sizeof(Mc2Kernel::MoeSharedJettyContext) / sizeof(int32_t)),
        ge::GRAPH_FAILED, SKIP_KEY, "", {});
}

} // namespace MoeEpCombineUT
