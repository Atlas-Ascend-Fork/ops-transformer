/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <map>
#include <vector>
#include <string>
#include <cmath>
#include <limits>
#include <utility>

#include <gtest/gtest.h>
#include <initializer_list>
#include "experiment/metadef/common/util/error_manager/error_manager.h"

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

#include "mc2_tiling_case_executor.h"

#include "../../../../op_kernel/arch22/mega_moe_tiling_a2a3.h"
#include "../../../../op_kernel/arch22/mega_moe_shared_schedule.h"
#include "../../../../op_kernel/arch22/utils/token_quant_scale.hpp"

namespace MegaMoeUT {

namespace {
template <typename Reports>
void CheckFormalReport(const Reports& reports, const std::string& errorId,
                       std::initializer_list<std::pair<std::string, std::string>> exactFields,
                       std::initializer_list<std::string> nonEmptyFields = {},
                       std::initializer_list<std::pair<std::string, std::string>> containsFields = {})
{
    ASSERT_EQ(reports.size(), 1U);
    ASSERT_EQ(reports[0].error_id, errorId);
    const auto& fields = reports[0].args_map;
    for (const auto& item : exactFields) {
        ASSERT_EQ(fields.count(item.first), 1U) << item.first;
    }
    for (const auto& key : nonEmptyFields) {
        ASSERT_EQ(fields.count(key), 1U) << key;
    }
    for (const auto& item : containsFields) {
        ASSERT_EQ(fields.count(item.first), 1U) << item.first;
    }
    for (const auto& item : exactFields) {
        EXPECT_EQ(fields.at(item.first), item.second) << item.first;
    }
    for (const auto& key : nonEmptyFields) {
        EXPECT_FALSE(fields.at(key).empty()) << key;
    }
    for (const auto& item : containsFields) {
        EXPECT_NE(fields.at(item.first).find(item.second), std::string::npos) << item.first;
    }
}

// Sets an environment variable for the lifetime of the object and restores the previous value afterwards.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value)
        : name_(name)
    {
        const char* old = std::getenv(name);
        hadValue_ = old != nullptr;
        oldValue_ = hadValue_ ? old : "";
        Set(value);
    }
    ~ScopedEnv()
    {
        Set(hadValue_ ? oldValue_.c_str() : nullptr);
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    void Set(const char* value)
    {
        if (value != nullptr) {
            (void)setenv(name_.c_str(), value, 1);
        } else {
            (void)unsetenv(name_.c_str());
        }
    }
    std::string name_;
    bool hadValue_{false};
    std::string oldValue_;
};

} // namespace

TEST(MegaMoeTokenScaleTest, AllNanTokenPreservesNanScale)
{
    // ReduceMax(abs(x)) returns NaN for an all-NaN token on A2/A3.
    const auto scales = MegaMoeImpl::ComputeTokenQuantScales(std::numeric_limits<float>::quiet_NaN());
    EXPECT_TRUE(std::isnan(scales.quant));
    EXPECT_TRUE(std::isnan(scales.dequant));
}

TEST(MegaMoeTokenScaleTest, ZeroTokenUsesFiniteFallback)
{
    const auto scales = MegaMoeImpl::ComputeTokenQuantScales(0.0F);
    EXPECT_FLOAT_EQ(scales.quant, 127.0F);
    EXPECT_FLOAT_EQ(scales.dequant, 1.0F / 127.0F);
}

TEST(MegaMoeTokenScaleTest, FiniteTokenUsesAbsoluteMaximum)
{
    const auto scales = MegaMoeImpl::ComputeTokenQuantScales(2.0F);
    EXPECT_FLOAT_EQ(scales.quant, 63.5F);
    EXPECT_FLOAT_EQ(scales.dequant, 2.0F / 127.0F);
}

class MegaMoeArch22TilingTest : public testing::Test {
protected:
    void SetUp() override
    {
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
    }
    void TearDown() override
    {
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
    }

    static void SetUpTestCase()
    {
        std::cout << "MegaMoeArch22TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MegaMoeArch22TilingTest TearDown" << std::endl;
    }
};

using QuantCaseTensors = std::vector<gert::TilingContextPara::TensorDescription>;

static void AppendExpertBiases(QuantCaseTensors& inputs, bool provided, uint32_t expertCount, int64_t n,
                               int64_t hiddenSize)
{
    if (provided) {
        inputs.insert(inputs.end(), expertCount, {{{n}, {n}}, ge::DT_FLOAT, ge::FORMAT_ND});
        inputs.insert(inputs.end(), expertCount, {{{hiddenSize}, {hiddenSize}}, ge::DT_FLOAT, ge::FORMAT_ND});
    } else {
        inputs.insert(inputs.end(), 2, {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND});
    }
}

static void AppendRoutedExpertInputs(QuantCaseTensors& inputs, uint32_t expertCount, int64_t hiddenSize,
                                     int64_t intermediate, ge::DataType weightDtype, ge::Format weightFormat)
{
    const int64_t n = intermediate * 2;
    inputs.insert(inputs.end(), expertCount, {{{hiddenSize, n}, {hiddenSize, n}}, weightDtype, weightFormat});
    inputs.insert(inputs.end(), expertCount,
                  {{{intermediate, hiddenSize}, {intermediate, hiddenSize}}, weightDtype, weightFormat});
    inputs.insert(inputs.end(), expertCount, {{{n}, {n}}, ge::DT_UINT64, ge::FORMAT_ND});
    inputs.insert(inputs.end(), expertCount, {{{hiddenSize}, {hiddenSize}}, ge::DT_UINT64, ge::FORMAT_ND});
    AppendExpertBiases(inputs, weightDtype == ge::DT_INT4, expertCount, n, hiddenSize);
}

static void AppendSharedWeights(QuantCaseTensors& inputs, uint32_t sharedCount, int64_t hiddenSize, int64_t sharedN,
                                ge::DataType sharedDtype, ge::Format weightFormat, bool sharedGmm2Bf16,
                                bool heterogeneousSharedW2, bool sharedDownNd, bool heterogeneousSharedFormat)
{
    inputs.insert(inputs.end(), sharedCount,
                  {{{hiddenSize, sharedN}, {hiddenSize, sharedN}}, sharedDtype, weightFormat});
    for (uint32_t i = 0; i < sharedCount; ++i) {
        const auto dtype = sharedGmm2Bf16 && !(heterogeneousSharedW2 && i == 1U) ? ge::DT_BF16 : sharedDtype;
        const auto format = sharedDownNd && !(heterogeneousSharedFormat && i == 1U) ? ge::FORMAT_ND : weightFormat;
        inputs.push_back({{{sharedN / 2, hiddenSize}, {sharedN / 2, hiddenSize}}, dtype, format});
    }
}

static void AppendSharedScales(QuantCaseTensors& inputs, uint32_t sharedCount, bool provideSharedScales,
                               bool hasDownScale, int64_t sharedScale1Dim, int64_t sharedScale2Dim)
{
    if (!provideSharedScales) {
        inputs.insert(inputs.end(), 2, {{{0}, {0}}, ge::DT_UINT64, ge::FORMAT_ND});
        return;
    }
    inputs.insert(inputs.end(), sharedCount, {{{sharedScale1Dim}, {sharedScale1Dim}}, ge::DT_UINT64, ge::FORMAT_ND});
    if (hasDownScale) {
        inputs.insert(inputs.end(), sharedCount,
                      {{{sharedScale2Dim}, {sharedScale2Dim}}, ge::DT_UINT64, ge::FORMAT_ND});
    } else {
        inputs.push_back({{{0}, {0}}, ge::DT_UINT64, ge::FORMAT_ND});
    }
}

static std::vector<gert::TilingContextPara::OpAttr> MakeQuantSharedExpertAttrs(
    uint32_t expertPerRank, int64_t ep, int64_t cclBufferSize, const char* socVersion, int64_t a3RecvBudget,
    int64_t combineCommMode, int64_t maxTokensPerRank)
{
    return {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(expertPerRank * ep)},
            {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ep)},
            {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(cclBufferSize)},
            {"max_recv_token_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(
                                       std::string(socVersion) == "Ascend910B" ? 0 : a3RecvBudget)},
            {"dispatch_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"dispatch_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"shared_expert_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(-1)},
            {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
            {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(maxTokensPerRank)},
            {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>("swiglu")},
            {"activation_params", Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>({})},
            {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"topo_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"rank_num_per_server", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"topk_weights_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"combine_comm_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(combineCommMode)}};
}

struct QuantSharedExpertCaseConfig {
    ge::DataType weightDtype = ge::DT_INT8;
    bool provideSharedScales = true;
    bool provideSharedBiases = false;
    ge::graphStatus expectedStatus = ge::GRAPH_SUCCESS;
    int64_t sharedScale1Dim = 1024;
    int64_t sharedScale2Dim = 1024;
    bool sharedGmm2Bf16 = false;
    bool provideBf16Scale2 = false;
    bool heterogeneousSharedW2 = false;
    ge::Format weightFormat = ge::FORMAT_FRACTAL_NZ;
    const char* socVersion = "Ascend910_93";
    int64_t kBs = 1;
    bool withActiveMask = false;
    int64_t hiddenSize = 1024;
    int64_t intermediate = 512;
    int64_t topk = 2;
    int64_t ep = 2;
    uint32_t expertPerRank = 2;
    uint32_t sharedCount = 2;
    ge::DataType sharedDtype = ge::DT_UNDEFINED;
    int64_t sharedIntermediate = 0;
    bool sharedDownNd = false;
    bool heterogeneousSharedFormat = false;
    int64_t combineCommMode = 0;
    ge::DataType topkWeightsDtype = ge::DT_FLOAT;
    TilingInfo* tilingInfo = nullptr;
    int64_t cclBufferSize = 2LL * 1024 * 1024 * 1024;
    int64_t a3RecvBudget = 4;
    int64_t maxTokensPerRank = 0;
    uint64_t coreNum = 24;
};

static void RunQuantSharedExpertCase(const QuantSharedExpertCaseConfig& config)
{
    const ge::DataType weightDtype = config.weightDtype;
    const bool provideSharedScales = config.provideSharedScales;
    const bool provideSharedBiases = config.provideSharedBiases;
    const ge::graphStatus expectedStatus = config.expectedStatus;
    const int64_t sharedScale1Dim = config.sharedScale1Dim;
    const int64_t sharedScale2Dim = config.sharedScale2Dim;
    const bool sharedGmm2Bf16 = config.sharedGmm2Bf16;
    const bool provideBf16Scale2 = config.provideBf16Scale2;
    const bool heterogeneousSharedW2 = config.heterogeneousSharedW2;
    const ge::Format weightFormat = config.weightFormat;
    const char* socVersion = config.socVersion;
    const int64_t kBs = config.kBs;
    const bool withActiveMask = config.withActiveMask;
    const int64_t hiddenSize = config.hiddenSize;
    const int64_t intermediate = config.intermediate;
    const int64_t topk = config.topk;
    const int64_t ep = config.ep;
    const uint32_t expertPerRank = config.expertPerRank;
    const uint32_t sharedCount = config.sharedCount;
    const ge::DataType sharedDtype = config.sharedDtype;
    const int64_t sharedIntermediate = config.sharedIntermediate;
    const bool sharedDownNd = config.sharedDownNd;
    const bool heterogeneousSharedFormat = config.heterogeneousSharedFormat;
    const int64_t combineCommMode = config.combineCommMode;
    const ge::DataType topkWeightsDtype = config.topkWeightsDtype;
    TilingInfo* tilingInfo = config.tilingInfo;
    const int64_t cclBufferSize = config.cclBufferSize;
    const int64_t a3RecvBudget = config.a3RecvBudget;
    const int64_t maxTokensPerRank = config.maxTokensPerRank;
    struct MegaMoeCompileInfo {};
    MegaMoeCompileInfo compileInfo;
    const uint64_t coreNum = config.coreNum;
    constexpr uint64_t ubSize = 196608;
    const int64_t sharedN = 2 * (sharedIntermediate ? sharedIntermediate : intermediate);
    const bool hasDownScale = !sharedGmm2Bf16 || provideBf16Scale2;
    QuantCaseTensors inputs;
    inputs.push_back({{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND});
    inputs.push_back({{{kBs, hiddenSize}, {kBs, hiddenSize}}, ge::DT_BF16, ge::FORMAT_ND});
    inputs.push_back({{{kBs, topk}, {kBs, topk}}, ge::DT_INT32, ge::FORMAT_ND});
    inputs.push_back({{{kBs, topk}, {kBs, topk}}, topkWeightsDtype, ge::FORMAT_ND});
    AppendRoutedExpertInputs(inputs, expertPerRank, hiddenSize, intermediate, weightDtype, weightFormat);
    if (withActiveMask) {
        inputs.push_back({{{kBs}, {kBs}}, ge::DT_INT8, ge::FORMAT_ND});
    }
    AppendSharedWeights(inputs, sharedCount, hiddenSize, sharedN,
                        sharedDtype == ge::DT_UNDEFINED ? weightDtype : sharedDtype, weightFormat, sharedGmm2Bf16,
                        heterogeneousSharedW2, sharedDownNd, heterogeneousSharedFormat);
    AppendSharedScales(inputs, sharedCount, provideSharedScales, hasDownScale, sharedScale1Dim, sharedScale2Dim);
    AppendExpertBiases(inputs, provideSharedBiases, sharedCount, sharedN, hiddenSize);

    const uint32_t routedBiasListLen = weightDtype == ge::DT_INT4 ? expertPerRank : 1U;
    const uint32_t sharedScaleListLen = provideSharedScales ? sharedCount : 1U;
    const uint32_t sharedBiasListLen = provideSharedBiases ? sharedCount : 1U;
    gert::TilingContextPara tilingContextPara(
        "MegaMoe", inputs,
        {
            {{{kBs, hiddenSize}, {kBs, hiddenSize}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{expertPerRank}, {expertPerRank}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        MakeQuantSharedExpertAttrs(expertPerRank, ep, cclBufferSize, socVersion, a3RecvBudget, combineCommMode,
                                   maxTokensPerRank),
        {1, 1, 1, 1, expertPerRank, expertPerRank, expertPerRank, expertPerRank, routedBiasListLen, routedBiasListLen,
         withActiveMask ? 1U : 0U, 0, sharedCount, sharedCount, sharedScaleListLen,
         hasDownScale ? sharedScaleListLen : 1U, sharedBiasListLen, sharedBiasListLen},
        {1, 1}, &compileInfo, socVersion, coreNum, ubSize);

    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", ep}};
    if (tilingInfo != nullptr) {
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues(hcomTopologyMockValues);
        const bool ok = ExecuteTiling(tilingContextPara, *tilingInfo);
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
        ASSERT_TRUE(ok);
    } else {
        Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, expectedStatus, UINT64_MAX);
    }
}

// Positional wrapper for the existing test cases; new cases use QuantSharedExpertCaseConfig.
static void RunQuantSharedExpertCase(
    ge::DataType weightDtype, bool provideSharedScales, bool provideSharedBiases, ge::graphStatus expectedStatus,
    int64_t sharedScale1Dim = 1024, int64_t sharedScale2Dim = 1024, bool sharedGmm2Bf16 = false,
    bool provideBf16Scale2 = false, bool heterogeneousSharedW2 = false, ge::Format weightFormat = ge::FORMAT_FRACTAL_NZ,
    const char* socVersion = "Ascend910_93", int64_t kBs = 1, bool withActiveMask = false, int64_t hiddenSize = 1024,
    int64_t intermediate = 512, int64_t topk = 2, int64_t ep = 2, uint32_t expertPerRank = 2, uint32_t sharedCount = 2,
    ge::DataType sharedDtype = ge::DT_UNDEFINED, int64_t sharedIntermediate = 0, bool sharedDownNd = false,
    bool heterogeneousSharedFormat = false, int64_t combineCommMode = 0, ge::DataType topkWeightsDtype = ge::DT_FLOAT,
    TilingInfo* tilingInfo = nullptr, int64_t cclBufferSize = 2LL * 1024 * 1024 * 1024, int64_t a3RecvBudget = 4,
    int64_t maxTokensPerRank = 0)
{
    QuantSharedExpertCaseConfig config;
    config.weightDtype = weightDtype;
    config.provideSharedScales = provideSharedScales;
    config.provideSharedBiases = provideSharedBiases;
    config.expectedStatus = expectedStatus;
    config.sharedScale1Dim = sharedScale1Dim;
    config.sharedScale2Dim = sharedScale2Dim;
    config.sharedGmm2Bf16 = sharedGmm2Bf16;
    config.provideBf16Scale2 = provideBf16Scale2;
    config.heterogeneousSharedW2 = heterogeneousSharedW2;
    config.weightFormat = weightFormat;
    config.socVersion = socVersion;
    config.kBs = kBs;
    config.withActiveMask = withActiveMask;
    config.hiddenSize = hiddenSize;
    config.intermediate = intermediate;
    config.topk = topk;
    config.ep = ep;
    config.expertPerRank = expertPerRank;
    config.sharedCount = sharedCount;
    config.sharedDtype = sharedDtype;
    config.sharedIntermediate = sharedIntermediate;
    config.sharedDownNd = sharedDownNd;
    config.heterogeneousSharedFormat = heterogeneousSharedFormat;
    config.combineCommMode = combineCommMode;
    config.topkWeightsDtype = topkWeightsDtype;
    config.tilingInfo = tilingInfo;
    config.cclBufferSize = cclBufferSize;
    config.a3RecvBudget = a3RecvBudget;
    config.maxTokensPerRank = maxTokensPerRank;
    RunQuantSharedExpertCase(config);
}

TEST_F(MegaMoeArch22TilingTest, BatchedDispatchRetainedWithSharedExperts)
{
    constexpr int64_t cclBytes = 64LL * 1024 * 1024 * 1024;
    constexpr uint64_t systemBytes = 16U * 1024U * 1024U;
    struct ReceiveCase {
        int64_t maxRecvTokens;
        uint64_t roundBudget;
        uint64_t rounds;
    };
    // One A3 communication batch of routed rows (A3_COMM_CHUNK * EP * topK)
    // determines the receive budget; the large limit adds the 1/16
    // quantized-input allowance (A3_QUANT_RECV_ROW_GROWTH_LIMIT_DIVISOR).
    constexpr uint64_t routesPerChunk = static_cast<uint64_t>(MegaMoeConfig::A3_COMM_CHUNK) * 2U * 8U;
    constexpr uint64_t smallRecvBudget = 4096U;
    constexpr uint64_t largeRecvBudget = routesPerChunk + routesPerChunk / 16U;
    constexpr ReceiveCase receiveCases[] = {
        {4096, smallRecvBudget, (routesPerChunk + smallRecvBudget - 1U) / smallRecvBudget},
        {131072, largeRecvBudget, 1U}};
    for (auto routed : {ge::DT_INT8, ge::DT_INT4}) {
        for (uint32_t sharedCount : {1U, 2U}) {
            for (int64_t sharedIntermediate : {512, 768}) {
                for (bool mixedDown : {false, true}) {
                    if (mixedDown && routed != ge::DT_INT8) {
                        continue; // The upstream INT8/BF16 pair requires INT8 routing.
                    }
                    // Covers fused and independent shared FFNs, including a tail chunk
                    // and a budget that forces multiple routed receive rounds.
                    for (const auto& receiveCase : receiveCases) {
                        const auto budget = receiveCase.maxRecvTokens;
                        SCOPED_TRACE(testing::Message()
                                     << "route=" << routed << " shared=" << sharedCount << " I_s=" << sharedIntermediate
                                     << " mixed=" << mixedDown << " budget=" << budget);
                        TilingInfo info;
                        RunQuantSharedExpertCase(routed, true, false, ge::GRAPH_SUCCESS, 2 * sharedIntermediate, 2048,
                                                 mixedDown, false, false, ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 8193,
                                                 false, 2048, 512, 8, 2, 128, sharedCount, ge::DT_INT8,
                                                 sharedIntermediate, false, false, 0, ge::DT_FLOAT, &info, cclBytes,
                                                 budget);
                        ASSERT_NE(info.tilingData.get(), nullptr);
                        ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeTilingDataQuant));
                        const auto& common =
                            reinterpret_cast<const MegaMoeTilingDataQuant*>(info.tilingData.get())->common;
                        EXPECT_EQ(common.useBatchedDispatch, 1U);
                        EXPECT_EQ(common.sharedExpertNum, sharedCount);
                        EXPECT_EQ(common.sharedN, 2U * sharedIntermediate);
                        EXPECT_EQ(common.sharedGmm2Bf16, mixedDown ? 1U : 0U);
                        EXPECT_EQ(common.recvRoundBudget, receiveCase.roundBudget);
                        EXPECT_EQ(common.recvRoundsMax, receiveCase.rounds);
                        EXPECT_EQ(common.sharedWorkspaceOffset % 512U, 0U);
                        ASSERT_EQ(info.workspaceSizes.size(), 1U);
                        EXPECT_GT(info.workspaceSizes[0], systemBytes + common.sharedWorkspaceOffset);
                    }
                }
            }
        }
    }
}

TEST_F(MegaMoeArch22TilingTest, SharedGmm2SchedulingUsesRoutedChunk)
{
    using namespace MegaMoeSharedGmm2;
    for (uint32_t chunkTokens : {1024U, 8192U}) {
        for (uint32_t sharedCount : {1U, 2U}) {
            const uint64_t required = static_cast<uint64_t>(chunkTokens) * 2U * 8U;
            EXPECT_TRUE(CanOverlap(8193, sharedCount, true, false, 1, required, 2, 8, 128, chunkTokens));
            EXPECT_FALSE(CanOverlap(8193, sharedCount, true, false, 1, required - 1, 2, 8, 128, chunkTokens));
            EXPECT_FALSE(CanOverlap(8193, sharedCount, true, false, 2, required, 2, 8, 128, chunkTokens));
            EXPECT_FALSE(CanOverlap(8193, sharedCount, true, true, 1, required, 2, 8, 128, chunkTokens));
            EXPECT_FALSE(CanOverlap(8193, sharedCount, false, false, 1, required, 2, 8, 128, chunkTokens));
            for (uint32_t m : {1U, 64U, 1024U, 1025U, 8192U, 8193U, 16385U}) {
                uint32_t covered = 0;
                uint32_t activations = 0;
                uint32_t fullBatchRuns = 0;
                const uint32_t chunks = (m + chunkTokens - 1U) / chunkTokens;
                for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
                    const auto range = TokenRange(m, chunk, chunkTokens);
                    EXPECT_EQ(range.base, covered);
                    EXPECT_GT(range.rows, 0U);
                    EXPECT_LE(range.rows, chunkTokens);
                    covered += range.rows;
                    for (uint64_t round = 0; round < 3; ++round) {
                        const auto chunked = ForRound(sharedCount, true, chunk, round);
                        activations += chunked.activation ? 1U : 0U;
                        EXPECT_EQ(chunked.gmm2, round == 0);
                        const auto full = ForRound(sharedCount, false, chunk, round);
                        fullBatchRuns += full.gmm2 ? 1U : 0U;
                    }
                }
                EXPECT_EQ(covered, m);
                EXPECT_EQ(activations, 1U);
                EXPECT_EQ(fullBatchRuns, 1U);
                EXPECT_EQ(TokenRange(m, chunks, chunkTokens).rows, 0U);
            }
        }
    }
    EXPECT_FALSE(CanOverlap(8193, 0, true, false, 1, 131072, 2, 8, 128, 8192));
    EXPECT_FALSE(CanOverlap(8193, 1, true, false, 1, 16384, 2, 8, 128, 8192));
    EXPECT_FALSE(ForRound(0, true, 0, 0).activation);
    EXPECT_FALSE(ForRound(0, true, 0, 0).gmm2);
    EXPECT_EQ(ExpertOffset(1, 8193, 8192, 2048), (8193ULL + 8192ULL) * 2048ULL);
}

TEST_F(MegaMoeArch22TilingTest, A3AcceptsGeneralizedSharedIntermediate)
{
    for (int64_t sharedIntermediate : {256, 640}) {
        RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_SUCCESS, 2 * sharedIntermediate, 2048, false,
                                 false, false, ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 2048, 512, 8, 2, 128, 1,
                                 ge::DT_INT8, sharedIntermediate);
    }
}

TEST_F(MegaMoeArch22TilingTest, A3SharedWorkspaceAlignmentWithBf16TopkWeights)
{
    TilingInfo info;
    RunQuantSharedExpertCase(ge::DT_INT4, true, false, ge::GRAPH_SUCCESS, 1024, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_INT8, 0,
                             false, false, 0, ge::DT_BF16, &info);
    ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeTilingDataQuant));
    const auto* data = reinterpret_cast<const MegaMoeTilingDataQuant*>(info.tilingData.get());
    ASSERT_NE(data, nullptr);
    ASSERT_GT(data->common.sharedWorkspaceOffset, 0U);
    EXPECT_EQ(data->common.sharedWorkspaceOffset % 512U, 0U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_GT(info.workspaceSizes[0], data->common.sharedWorkspaceOffset);
}

TEST_F(MegaMoeArch22TilingTest, A3SharedW8AccumulatorWorkspace)
{
    // Two shared experts, M=6, H=1024, I=1536. Both matmuls reuse the
    // larger C allocation. Each scale buffer has its own 512-byte slot.
    constexpr uint64_t systemBytes = 16U * 1024U * 1024U;
    for (bool mixedDown : {false, true}) {
        TilingInfo info;
        RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_SUCCESS, 3072, 1024, mixedDown, false, false,
                                 ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 6, true, 1024, 1536, 1, 2, 8, 2, ge::DT_INT8,
                                 1536, false, false, 0, ge::DT_FLOAT, &info);
        ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeTilingDataQuant));
        const auto* data = reinterpret_cast<const MegaMoeTilingDataQuant*>(info.tilingData.get());
        ASSERT_NE(data, nullptr);
        ASSERT_EQ(info.workspaceSizes.size(), 1U);
        EXPECT_EQ(data->common.sharedWorkspaceOffset % 512U, 0U);
        const uint64_t cBytes = 2U * 6U * 3072U * (mixedDown ? sizeof(int16_t) : sizeof(int32_t));
        const uint64_t activationBytes = 2U * 6U * 1536U * (mixedDown ? sizeof(int16_t) : sizeof(int8_t));
        constexpr uint64_t inputBytes = 6U * 1024U;
        constexpr uint64_t resultBytes = 2U * 6U * 1024U * sizeof(int16_t);
        EXPECT_EQ(info.workspaceSizes[0], systemBytes + data->common.sharedWorkspaceOffset + cBytes + activationBytes +
                                              inputBytes + 2U * 512U + resultBytes);
    }
}

TEST_F(MegaMoeArch22TilingTest, A2W8RoutingW8SharedWorkspace)
{
    // W8A8 routing with two W8A8 shared experts on A2, M=6, H=1024, I=1536. The shared stage uses the
    // same layout as on A3 (see A3SharedW8AccumulatorWorkspace) and starts at a 512-byte aligned
    // offset behind the routed workspace.
    constexpr uint64_t systemBytes = 16U * 1024U * 1024U;
    QuantSharedExpertCaseConfig sharedConfig;
    sharedConfig.sharedScale1Dim = 3072;
    sharedConfig.sharedScale2Dim = 1024;
    sharedConfig.socVersion = "Ascend910B";
    sharedConfig.kBs = 6;
    sharedConfig.withActiveMask = true;
    sharedConfig.hiddenSize = 1024;
    sharedConfig.intermediate = 1536;
    sharedConfig.topk = 1;
    sharedConfig.ep = 2;
    sharedConfig.expertPerRank = 8;
    sharedConfig.sharedCount = 2;
    sharedConfig.sharedDtype = ge::DT_INT8;
    sharedConfig.sharedIntermediate = 1536;
    TilingInfo info;
    sharedConfig.tilingInfo = &info;
    RunQuantSharedExpertCase(sharedConfig);
    ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeTilingDataQuant));
    const auto* data = reinterpret_cast<const MegaMoeTilingDataQuant*>(info.tilingData.get());
    ASSERT_NE(data, nullptr);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(data->common.sharedExpertNum, 2U);
    // Same arguments with shared experts disabled give the routed-only workspace independently of the
    // shared tiling: the routed tiling key and layout must match, and the shared stage must start at the
    // 512-byte aligned end of that routed workspace.
    TilingInfo baselineInfo;
    QuantSharedExpertCaseConfig baselineConfig = sharedConfig;
    baselineConfig.provideSharedScales = false;
    baselineConfig.sharedCount = 0;
    baselineConfig.tilingInfo = &baselineInfo;
    RunQuantSharedExpertCase(baselineConfig);
    ASSERT_EQ(baselineInfo.tilingDataSize, sizeof(MegaMoeTilingDataQuant));
    const auto* baseData = reinterpret_cast<const MegaMoeTilingDataQuant*>(baselineInfo.tilingData.get());
    ASSERT_NE(baseData, nullptr);
    ASSERT_EQ(baselineInfo.workspaceSizes.size(), 1U);
    EXPECT_EQ(baselineInfo.tilingKey, info.tilingKey);
    EXPECT_EQ(baseData->common.sharedExpertNum, 0U);
    EXPECT_EQ(baseData->common.useBatchedDispatch, data->common.useBatchedDispatch);
    EXPECT_EQ(baseData->common.M, data->common.M);
    EXPECT_EQ(baseData->common.K, data->common.K);
    EXPECT_EQ(baseData->common.N, data->common.N);
    EXPECT_EQ(baseData->common.topK, data->common.topK);
    EXPECT_EQ(baseData->common.epWorldSize, data->common.epWorldSize);
    EXPECT_EQ(baseData->common.expertPerRank, data->common.expertPerRank);
    EXPECT_EQ(baseData->common.maxRecvTokenNum, data->common.maxRecvTokenNum);
    EXPECT_EQ(baseData->common.recvRoundBudget, data->common.recvRoundBudget);
    ASSERT_GE(baselineInfo.workspaceSizes[0], systemBytes);
    const uint64_t routedWorkspace = baselineInfo.workspaceSizes[0] - systemBytes;
    EXPECT_EQ(baseData->common.sharedWorkspaceOffset, routedWorkspace);
    const uint64_t expectedSharedOffset = (routedWorkspace + 511U) / 512U * 512U;
    EXPECT_EQ(data->common.sharedWorkspaceOffset, expectedSharedOffset);
    EXPECT_GE(data->common.sharedWorkspaceOffset, routedWorkspace);
    const uint64_t cBytes = 2U * 6U * 3072U * sizeof(int32_t);
    const uint64_t activationBytes = 2U * 6U * 1536U * sizeof(int8_t);
    constexpr uint64_t inputBytes = 6U * 1024U;
    constexpr uint64_t resultBytes = 2U * 6U * 1024U * sizeof(int16_t);
    EXPECT_EQ(info.workspaceSizes[0],
              systemBytes + expectedSharedOffset + cBytes + activationBytes + inputBytes + 2U * 512U + resultBytes);
}

TEST_F(MegaMoeArch22TilingTest, Test0)
{
    struct MegaMoeCompileInfo {};
    MegaMoeCompileInfo compileInfo;
    uint64_t coreNum = 20;
    uint64_t ubSize = 196608;
    constexpr int64_t kHiddenSize = 7168;
    constexpr int64_t kN = 8192;
    constexpr int64_t kNHalf = kN / 2;
    constexpr uint32_t kExpertPerRank = 8;

    std::vector<gert::TilingContextPara::TensorDescription> inputs;
    inputs.push_back({{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND});
    inputs.push_back({{{32, kHiddenSize}, {32, kHiddenSize}}, ge::DT_FLOAT16, ge::FORMAT_ND});
    inputs.push_back({{{32, 8}, {32, 8}}, ge::DT_INT32, ge::FORMAT_ND});
    inputs.push_back({{{32, 8}, {32, 8}}, ge::DT_FLOAT, ge::FORMAT_ND});
    for (uint32_t i = 0; i < kExpertPerRank; i++) {
        inputs.push_back({{{kHiddenSize, kN}, {kHiddenSize, kN}}, ge::DT_INT4, ge::FORMAT_ND});
    }
    for (uint32_t i = 0; i < kExpertPerRank; i++) {
        inputs.push_back({{{kNHalf, kHiddenSize}, {kNHalf, kHiddenSize}}, ge::DT_INT4, ge::FORMAT_ND});
    }
    for (uint32_t i = 0; i < kExpertPerRank; i++) {
        inputs.push_back({{{kN}, {kN}}, ge::DT_UINT64, ge::FORMAT_ND});
    }
    for (uint32_t i = 0; i < kExpertPerRank; i++) {
        inputs.push_back({{{kHiddenSize}, {kHiddenSize}}, ge::DT_UINT64, ge::FORMAT_ND});
    }
    for (uint32_t i = 0; i < kExpertPerRank; i++) {
        inputs.push_back({{{kN}, {kN}}, ge::DT_FLOAT, ge::FORMAT_ND});
    }
    for (uint32_t i = 0; i < kExpertPerRank; i++) {
        inputs.push_back({{{kHiddenSize}, {kHiddenSize}}, ge::DT_FLOAT, ge::FORMAT_ND});
    }

    gert::TilingContextPara tilingContextPara(
        "MegaMoe", inputs,
        {
            {{{32, kHiddenSize}, {32, kHiddenSize}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{kExpertPerRank}, {kExpertPerRank}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(64)},
         {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"max_recv_token_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(64)},
         {"dispatch_quant_mode",
          Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)}, // INT4/INT8 -> dispatch_quant_mode=2
         {"dispatch_quant_out_dtype",
          Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)}, // INT4/INT8 -> dispatch_quant_out_dtype=INT8
         {"shared_expert_quant_out_dtype",
          Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
         {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
         {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>("swiglu")},
         {"activation_params",
          Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>({std::numeric_limits<float>::max()})},
         {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        {1, 1, 1, 1, kExpertPerRank, kExpertPerRank, kExpertPerRank, kExpertPerRank, kExpertPerRank, kExpertPerRank},
        {1, 1}, &compileInfo, "Ascend910B", coreNum, ubSize);

    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, ge::GRAPH_FAILED, UINT64_MAX);
}

TEST_F(MegaMoeArch22TilingTest, ActivationParamValidationWithLargeIntermediateHidden)
{
    struct MegaMoeCompileInfo {};
    MegaMoeCompileInfo compileInfo;
    constexpr uint64_t coreNum = 20;
    constexpr uint64_t ubSize = 196608;
    constexpr int64_t kBs = 32;
    constexpr int64_t kHiddenSize = 7168;
    constexpr int64_t kN = 8192;
    constexpr int64_t kIntermediateHidden = kN / 2;
    constexpr uint32_t kExpertPerRank = 8;

    std::vector<gert::TilingContextPara::TensorDescription> inputs;
    inputs.push_back({{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND});
    inputs.push_back({{{kBs, kHiddenSize}, {kBs, kHiddenSize}}, ge::DT_BF16, ge::FORMAT_ND});
    inputs.push_back({{{kBs, 8}, {kBs, 8}}, ge::DT_INT32, ge::FORMAT_ND});
    inputs.push_back({{{kBs, 8}, {kBs, 8}}, ge::DT_FLOAT, ge::FORMAT_ND});
    for (uint32_t i = 0; i < kExpertPerRank; ++i) {
        inputs.push_back({{{kHiddenSize, kN}, {kHiddenSize, kN}}, ge::DT_BF16, ge::FORMAT_ND});
    }
    for (uint32_t i = 0; i < kExpertPerRank; ++i) {
        inputs.push_back(
            {{{kIntermediateHidden, kHiddenSize}, {kIntermediateHidden, kHiddenSize}}, ge::DT_BF16, ge::FORMAT_ND});
    }

    struct ActivationCase {
        std::string activation;
        std::vector<float> params;
        ge::graphStatus expectedStatus;
        const char* expectedCode = "EZ0026";
    };
    const std::vector<ActivationCase> activationCases = {
        {"swiglu", {}, ge::GRAPH_SUCCESS},
        {"swiglustep", {}, ge::GRAPH_SUCCESS},
        {"swigluoai", {}, ge::GRAPH_SUCCESS},
        {"situglu", {}, ge::GRAPH_SUCCESS},
        {"swiglu", {std::numeric_limits<float>::max()}, ge::GRAPH_SUCCESS},
        {"swiglu", {0.0f}, ge::GRAPH_SUCCESS},
        {"swiglustep", {std::numeric_limits<float>::max()}, ge::GRAPH_SUCCESS},
        {"swigluoai", {std::numeric_limits<float>::max(), 0.0f, 0.0f}, ge::GRAPH_SUCCESS},
        {"swigluoai", {std::numeric_limits<float>::max(), -1.702f, -1.0f}, ge::GRAPH_SUCCESS},
        {"situglu", {2.0f}, ge::GRAPH_SUCCESS},
        {"situglu", {2.0f, 2.0f}, ge::GRAPH_SUCCESS},
        {"swiglu", {-1.0f}, ge::GRAPH_FAILED},
        {"swiglu", {1.0f, 2.0f}, ge::GRAPH_FAILED, "EZ0038"},
        {"swigluoai",
         {std::numeric_limits<float>::max(), std::numeric_limits<float>::quiet_NaN(), 1.0f},
         ge::GRAPH_FAILED},
        {"swigluoai",
         {std::numeric_limits<float>::max(), 1.702f, std::numeric_limits<float>::infinity()},
         ge::GRAPH_FAILED},
        {"situglu", {0.0f}, ge::GRAPH_FAILED},
        {"situglu", {1.0f, 0.0f}, ge::GRAPH_FAILED},
        {"situglu", {std::numeric_limits<float>::quiet_NaN()}, ge::GRAPH_FAILED},
        {"situglu", {1.0f, std::numeric_limits<float>::infinity()}, ge::GRAPH_FAILED},
    };
    for (const auto& activationCase : activationCases) {
        SCOPED_TRACE(activationCase.activation + " params=" + std::to_string(activationCase.params.size()));
        ErrorManager::GetInstance().GetRawErrorMessages();
        gert::TilingContextPara tilingContextPara(
            "MegaMoe", inputs,
            {
                {{{kBs, kHiddenSize}, {kBs, kHiddenSize}}, ge::DT_BF16, ge::FORMAT_ND},
                {{{kExpertPerRank}, {kExpertPerRank}}, ge::DT_INT32, ge::FORMAT_ND},
            },
            {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(64)},
             {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
             {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2LL * 1024 * 1024 * 1024)},
             {"max_recv_token_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(64)},
             {"dispatch_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"dispatch_quant_out_dtype",
              Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
             {"shared_expert_quant_out_dtype",
              Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
             {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
             {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>(activationCase.activation)},
             {"activation_params", Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>(activationCase.params)},
             {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
             {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
             {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
            {1, 1, 1, 1, kExpertPerRank, kExpertPerRank, 0, 0, 0, 0, 0, 0}, {1, 1}, &compileInfo, "Ascend910B", coreNum,
            ubSize);

        Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
        Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, activationCase.expectedStatus, UINT64_MAX);
        const auto reports = ErrorManager::GetInstance().GetRawErrorMessages();
        if (activationCase.expectedStatus == ge::GRAPH_FAILED) {
            const char* actualKey =
                std::string(activationCase.expectedCode) == "EZ0038" ? "incorrect_size" : "incorrect_value";
            CheckFormalReport(reports, activationCase.expectedCode, {{"op_name", "MegaMoe"}}, {actualKey, "reason"},
                              {{"param_name", "activation_params"}});
        } else {
            EXPECT_TRUE(reports.empty());
        }
        if (activationCase.activation == "swiglu" && activationCase.params.empty()) {
            const auto checkFailure = [&](const gert::TilingContextPara& invalid, const char* code, const char* field,
                                          const char* expected) {
                SCOPED_TRACE(code);
                ErrorManager::GetInstance().GetRawErrorMessages();
                Mc2ExecuteTestCase(invalid, hcomTopologyMockValues, ge::GRAPH_FAILED, UINT64_MAX);
                const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
                CheckFormalReport(errors, code, {{field, expected}});
            };
            auto missingAttr = tilingContextPara;
            missingAttr.attrs_.pop_back();
            checkFailure(missingAttr, "EZ0004", "param_name", "weight1_interleave");

            auto mismatchedTranspose = tilingContextPara;
            for (auto& attr : mismatchedTranspose.attrs_) {
                if (attr.attrName_ == "transpose_weight1") {
                    attr.attr_ = Ops::Transformer::AnyValue::CreateFrom<bool>(true);
                }
            }
            checkFailure(mismatchedTranspose, "EZ0027", "param_names", "transpose_weight1, transpose_weight2");

            auto maskCase = tilingContextPara;
            maskCase.inputInstanceNum_.resize(19, 0);
            maskCase.inputInstanceNum_[18] = 1;
            int32_t maskValues[8] = {};
            maskCase.inputTensorDesc_.push_back({{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND, true, maskValues});
            checkFailure(maskCase, "EZ0037", "param_name", "mask_buffer");
            maskCase.socVersion_ = "Ascend910_93";
            maskCase.inputTensorDesc_.back().shape_ = gert::StorageShape({7}, {7});
            checkFailure(maskCase, "EZ0009", "param_name", "mask_buffer");
            maskCase.inputTensorDesc_.back().shape_ = gert::StorageShape({8}, {8});
            maskCase.inputTensorDesc_.back().dtype_ = ge::DT_FLOAT;
            checkFailure(maskCase, "EZ0019", "param_name", "mask_buffer");
        }
    }
}

static std::vector<gert::TilingContextPara::TensorDescription> BuildBf16Inputs(
    int64_t kBs, int64_t kHiddenSize, int64_t kIntermediateHidden, uint32_t kExpertPerRank,
    uint32_t kSharedExpertNum = 0, int64_t sharedIntermediate = 0, bool withRankMask = false)
{
    const int64_t kN = 2 * kIntermediateHidden;
    const int64_t sharedN = sharedIntermediate > 0 ? sharedIntermediate * 2 : kN;

    std::vector<gert::TilingContextPara::TensorDescription> inputs;
    inputs.push_back({{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND});
    inputs.push_back({{{kBs, kHiddenSize}, {kBs, kHiddenSize}}, ge::DT_BF16, ge::FORMAT_ND});
    inputs.push_back({{{kBs, 8}, {kBs, 8}}, ge::DT_INT32, ge::FORMAT_ND});
    inputs.push_back({{{kBs, 8}, {kBs, 8}}, ge::DT_FLOAT, ge::FORMAT_ND});
    for (uint32_t i = 0; i < kExpertPerRank; ++i) {
        inputs.push_back({{{kHiddenSize, kN}, {kHiddenSize, kN}}, ge::DT_BF16, ge::FORMAT_ND});
    }
    for (uint32_t i = 0; i < kExpertPerRank; ++i) {
        inputs.push_back(
            {{{kIntermediateHidden, kHiddenSize}, {kIntermediateHidden, kHiddenSize}}, ge::DT_BF16, ge::FORMAT_ND});
    }
    inputs.push_back({{{0}, {0}}, ge::DT_UINT64, ge::FORMAT_ND}); // weight_scales1 placeholder
    inputs.push_back({{{0}, {0}}, ge::DT_UINT64, ge::FORMAT_ND}); // weight_scales2 placeholder
    inputs.push_back({{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND});  // bias1 placeholder
    inputs.push_back({{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND});  // bias2 placeholder
    for (uint32_t i = 0; i < kSharedExpertNum; ++i) {
        inputs.push_back({{{kHiddenSize, sharedN}, {kHiddenSize, sharedN}}, ge::DT_BF16, ge::FORMAT_ND});
    }
    for (uint32_t i = 0; i < kSharedExpertNum; ++i) {
        inputs.push_back({{{sharedN / 2, kHiddenSize}, {sharedN / 2, kHiddenSize}}, ge::DT_BF16, ge::FORMAT_ND});
    }
    if (kSharedExpertNum == 0) {
        // aclnn keeps one shape-{0} placeholder per omitted dynamic weight group.
        inputs.push_back({{{0}, {0}}, ge::DT_BF16, ge::FORMAT_ND}); // shared_weight1
        inputs.push_back({{{0}, {0}}, ge::DT_BF16, ge::FORMAT_ND}); // shared_weight2
    }
    inputs.push_back({{{0}, {0}}, ge::DT_UINT64, ge::FORMAT_ND}); // shared_weight_scales1 placeholder
    inputs.push_back({{{0}, {0}}, ge::DT_UINT64, ge::FORMAT_ND}); // shared_weight_scales2 placeholder
    inputs.push_back({{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND});  // shared_bias1 placeholder
    inputs.push_back({{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND});  // shared_bias2 placeholder
    if (withRankMask) {
        inputs.push_back({{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND});
    }
    return inputs;
}

static void RunBf16SharedExpertCase(int64_t kBs, bool withRankMask = false, const char* socVersion = "Ascend910_93",
                                    int64_t sharedIntermediate = 0)
{
    struct MegaMoeCompileInfo {};
    MegaMoeCompileInfo compileInfo;
    constexpr uint64_t coreNum = 24;
    constexpr uint64_t ubSize = 196608;
    constexpr int64_t kHiddenSize = 7168;
    constexpr uint32_t kExpertPerRank = 8;
    constexpr uint32_t kSharedExpertNum = 2;

    auto inputs =
        BuildBf16Inputs(kBs, kHiddenSize, 3072, kExpertPerRank, kSharedExpertNum, sharedIntermediate, withRankMask);

    gert::TilingContextPara tilingContextPara(
        "MegaMoe", inputs,
        {
            {{{kBs, kHiddenSize}, {kBs, kHiddenSize}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{kExpertPerRank}, {kExpertPerRank}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(64)},
         {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
         {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2LL * 1024 * 1024 * 1024)},
         {"max_recv_token_num",
          Ops::Transformer::AnyValue::CreateFrom<int64_t>(std::string(socVersion) == "Ascend910B" ? 0 : 64)},
         {"dispatch_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"dispatch_quant_out_dtype",
          Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
         {"shared_expert_quant_out_dtype",
          Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
         {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
         {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>("swiglu")},
         {"activation_params", Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>({})},
         {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        {1, 1, 1, 1, kExpertPerRank, kExpertPerRank, 1, 1, 1, 1, 0, 0, kSharedExpertNum, kSharedExpertNum, 1, 1, 1, 1,
         withRankMask ? 1U : 0U},
        {1, 1}, &compileInfo, socVersion, coreNum, ubSize);

    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", 8}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, ge::GRAPH_SUCCESS, UINT64_MAX);
}

TEST_F(MegaMoeArch22TilingTest, Bf16SharedExpertsOnAscend910_93)
{
    RunBf16SharedExpertCase(32);
}

TEST_F(MegaMoeArch22TilingTest, Bf16SharedExpertsAcrossChunksAndRecvRounds)
{
    // M > 1024 with a tail; max_recv_token_num=64 forces receive-round workspace.
    RunBf16SharedExpertCase(1025);
}

TEST_F(MegaMoeArch22TilingTest, Bf16SharedExpertsWithRankMask)
{
    RunBf16SharedExpertCase(1025, true);
}

TEST_F(MegaMoeArch22TilingTest, Bf16SharedExpertsWithIndependentIntermediate)
{
    RunBf16SharedExpertCase(33, false, "Ascend910_93", 512);
}

TEST_F(MegaMoeArch22TilingTest, MixedSharedExpertsWithIndependentIntermediate)
{
    for (bool downNd : {false, true}) {
        RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_SUCCESS, 1536, 1024, true, false, false,
                                 ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 33, false, 1024, 512, 2, 2, 2, 2, ge::DT_INT8,
                                 768, downNd);
    }
}

static bool ExecuteA3Bf16Tiling(TilingInfo& info, int64_t bs, int64_t hidden, int64_t intermediate,
                                uint32_t expertsPerRank, int64_t maxRecvTokens)
{
    struct MegaMoeCompileInfo {};
    MegaMoeCompileInfo compileInfo;
    constexpr uint64_t coreNum = 24;
    constexpr uint64_t ubSize = 196608;
    constexpr int64_t ep = 8;
    auto inputs = BuildBf16Inputs(bs, hidden, intermediate, expertsPerRank);
    gert::TilingContextPara tilingContextPara(
        "MegaMoe", inputs,
        {
            {{{bs, hidden}, {bs, hidden}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{expertsPerRank}, {expertsPerRank}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(expertsPerRank * ep)},
         {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ep)},
         {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2LL * 1024 * 1024 * 1024)},
         {"max_recv_token_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(maxRecvTokens)},
         {"dispatch_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"dispatch_quant_out_dtype",
          Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
         {"shared_expert_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(-1)},
         {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
         {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>("swiglu")},
         {"activation_params", Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>({})},
         {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        {1, 1, 1, 1, expertsPerRank, expertsPerRank, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1}, {1, 1}, &compileInfo,
        "Ascend910_93", coreNum, ubSize);

    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues({{"rankNum", ep}});
    return ExecuteTiling(tilingContextPara, info);
}

TEST_F(MegaMoeArch22TilingTest, Bf16NoSharedExpertsWithAclnnPlaceholdersOnAscend910_93)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteA3Bf16Tiling(info, 32, 7168, 3072, 8, 64));
    ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeTilingDataNonQuant));
    const auto& data = reinterpret_cast<const MegaMoeTilingDataNonQuant*>(info.tilingData.get())->common;
    EXPECT_EQ(data.sharedExpertNum, 0U);
}

TEST_F(MegaMoeArch22TilingTest, A3Bf16CompactReceiveBudgetAndWorkspace)
{
    constexpr int64_t tokens = 2048;
    constexpr int64_t hidden = 2048;
    constexpr uint32_t expertsPerRank = 32;
    // EP8, topK 8: the 2K batch fits in one round. After reserving 1/16 for metadata,
    // 122880 rows of width 2H fit 140434 compact rows (H + 3I), capped at the full batch.
    constexpr uint64_t routesPerBatch = static_cast<uint64_t>(MegaMoeConfig::A3_COMM_CHUNK) * 8U * 8U;
    constexpr uint64_t smallBudget = 4096U;
    struct ReceiveCase {
        int64_t maxRecvTokens;
        uint64_t budget;
        uint64_t rounds;
    };
    constexpr ReceiveCase cases[] = {
        {0, routesPerBatch, 1},
        {smallBudget, smallBudget, (routesPerBatch + smallBudget - 1U) / smallBudget},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::Message() << "max_recv_token_num=" << test.maxRecvTokens);
        TilingInfo batched;
        ASSERT_TRUE(ExecuteA3Bf16Tiling(batched, tokens, hidden, 512, expertsPerRank, test.maxRecvTokens));
        ASSERT_EQ(batched.tilingDataSize, sizeof(MegaMoeTilingDataNonQuant));
        const auto& data = reinterpret_cast<const MegaMoeTilingDataNonQuant*>(batched.tilingData.get())->common;
        EXPECT_EQ(data.useBatchedDispatch, 1U);
        EXPECT_EQ(data.isQuantRouting, 0U);
        EXPECT_EQ(data.recvRoundBudget, test.budget);
        EXPECT_EQ(data.recvRoundsMax, test.rounds);

        // I = 1024 selects standard dispatch with the same two H-wide GMM buffers.
        TilingInfo standard;
        ASSERT_TRUE(ExecuteA3Bf16Tiling(standard, tokens, hidden, 1024, expertsPerRank, test.maxRecvTokens));
        ASSERT_EQ(standard.tilingDataSize, sizeof(MegaMoeTilingDataNonQuant));
        const auto& ref = reinterpret_cast<const MegaMoeTilingDataNonQuant*>(standard.tilingData.get())->common;
        EXPECT_EQ(ref.useBatchedDispatch, 0U);
        ASSERT_EQ(batched.workspaceSizes.size(), 1U);
        EXPECT_EQ(batched.workspaceSizes, standard.workspaceSizes);
    }
}

TEST_F(MegaMoeArch22TilingTest, W8RoutingW8SharedOnAscend910B)
{
    // A2 runs the shared FFN as the independent serial stage under W8A8 routing as well.
    TilingInfo info;
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_SUCCESS, 1024, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910B", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_UNDEFINED, 0,
                             false, false, 0, ge::DT_FLOAT, &info);
    ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
    const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
    EXPECT_EQ(data->isW4A8, 0U);
    EXPECT_EQ(data->sharedExpertNum, 2U);
    EXPECT_EQ(data->sharedIsQuant, 1U);
    EXPECT_EQ(data->sharedIsW4A8, 0U);
    EXPECT_EQ(data->sharedGmm2Bf16, 0U);

    // Shared I has the same range as the routed intermediate size: 4096 passes and 4224 is rejected.
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_SUCCESS, 8192, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910B", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_UNDEFINED,
                             4096);
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 8448, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910B", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_UNDEFINED,
                             4224);

    // The scales rule is shared with A3 and still rejects.
    RunQuantSharedExpertCase(ge::DT_INT8, false, false, ge::GRAPH_FAILED, 1024, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910B");
    // A2 keeps rejecting an INT4 shared FFN (with both shared biases provided so this tests the platform
    // restriction) and the mixed INT8/BF16 shared FFN.
    RunQuantSharedExpertCase(ge::DT_INT8, true, true, ge::GRAPH_FAILED, 1024, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910B", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_INT4);
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, 1024, true, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910B");
}

TEST_F(MegaMoeArch22TilingTest, Int8SharedExpertsOnAscend910_93)
{
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_SUCCESS);
}

TEST_F(MegaMoeArch22TilingTest, Int8Bf16SharedExpertsNz)
{
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_SUCCESS, 1024, 1024, true);
}

TEST_F(MegaMoeArch22TilingTest, Int8Bf16SharedExpertsRejectNdRouting)
{
    // Routed quantized weights require NZ even though the kernel has ND specializations.
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, 1024, true, false, false, ge::FORMAT_ND);
}

TEST_F(MegaMoeArch22TilingTest, Int8Bf16SharedExpertsRequireScale1)
{
    RunQuantSharedExpertCase(ge::DT_INT8, false, false, ge::GRAPH_FAILED, 1024, 1024, true);
}

TEST_F(MegaMoeArch22TilingTest, Int8Bf16SharedExpertsRejectScale2)
{
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, 1024, true, true);
}

TEST_F(MegaMoeArch22TilingTest, Int8Bf16SharedExpertsRejectBias)
{
    RunQuantSharedExpertCase(ge::DT_INT8, true, true, ge::GRAPH_FAILED, 1024, 1024, true);
}

TEST_F(MegaMoeArch22TilingTest, Int8Bf16SharedExpertsRejectHeterogeneousWeight2)
{
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, 1024, true, false, true);
}

TEST_F(MegaMoeArch22TilingTest, Int4Bf16SharedExpertsRemainUnsupported)
{
    RunQuantSharedExpertCase(ge::DT_INT4, true, true, ge::GRAPH_FAILED, 1024, 1024, true);
}

TEST_F(MegaMoeArch22TilingTest, Int4SharedExpertsOnAscend910_93)
{
    RunQuantSharedExpertCase(ge::DT_INT4, true, true, ge::GRAPH_SUCCESS);
}

TEST_F(MegaMoeArch22TilingTest, Int8SharedExpertsRequireScales)
{
    RunQuantSharedExpertCase(ge::DT_INT8, false, false, ge::GRAPH_FAILED);
}

TEST_F(MegaMoeArch22TilingTest, Int4SharedExpertsRequireBiases)
{
    RunQuantSharedExpertCase(ge::DT_INT4, true, false, ge::GRAPH_FAILED);
}

TEST_F(MegaMoeArch22TilingTest, QuantSharedExpertsRejectWrongScale1Shape)
{
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 512, 1024);
}

TEST_F(MegaMoeArch22TilingTest, QuantSharedExpertsRejectWrongScale2Shape)
{
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, 512);
}

// Final A3 support contract: both shared weight dtype and intermediate are independent.
TEST_F(MegaMoeArch22TilingTest, FullRangeA3EP16MinAndMax)
{
    for (auto dtype : {ge::DT_INT8, ge::DT_INT4}) {
        RunQuantSharedExpertCase(dtype, true, dtype == ge::DT_INT4, ge::GRAPH_SUCCESS, 1024, 1024, false, false, false,
                                 ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 1024, 512, 1, 16, 4, 2);
        RunQuantSharedExpertCase(dtype, true, dtype == ge::DT_INT4, ge::GRAPH_SUCCESS, 6144, 8192, false, false, false,
                                 ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 8192, 3072, 16, 16, 4, 2);
    }
}

TEST_F(MegaMoeArch22TilingTest, FullRangeA3IndependentDtypeAndIntermediate)
{
    for (auto route : {ge::DT_INT8, ge::DT_INT4}) {
        for (auto shared : {ge::DT_INT8, ge::DT_INT4}) {
            RunQuantSharedExpertCase(route, true, shared == ge::DT_INT4, ge::GRAPH_SUCCESS, 1536, 1536, false, false,
                                     false, ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 1536, 512, 16, 16, 4, 2,
                                     shared, 768);
        }
    }
}

TEST_F(MegaMoeArch22TilingTest, Int4SharedExpertsWithMultipleRows)
{
    for (auto routed : {ge::DT_INT8, ge::DT_INT4}) {
        for (int64_t tokens : {2, 31, 32, 33}) {
            RunQuantSharedExpertCase(routed, true, true, ge::GRAPH_SUCCESS, 1536, 1024, false, false, false,
                                     ge::FORMAT_FRACTAL_NZ, "Ascend910_93", tokens, false, 1024, 512, 2, 2, 2, 2,
                                     ge::DT_INT4, 768);
        }
    }
}

TEST_F(MegaMoeArch22TilingTest, FullRangeA3RejectsOutsideContract)
{
    for (int64_t badH : {512, 1152, 8704}) {
        RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, badH, false, false, false,
                                 ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, badH, 512, 2, 16, 4, 1);
    }
    for (int64_t badI : {128, 320}) {
        RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, 1024, false, false, false,
                                 ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 1024, badI, 2, 16, 4, 1);
        RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 2 * badI, 1024, false, false, false,
                                 ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 1024, 512, 2, 16, 4, 1, ge::DT_INT8,
                                 badI);
    }
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 1024, 512, 17, 16, 4, 1);
    for (uint32_t sharedCount : {3U, 4U}) {
        RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, 1024, false, false, false,
                                 ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 1024, 512, 2, 16, 4, sharedCount);
    }
}

TEST_F(MegaMoeArch22TilingTest, W4RoutingW8SharedOverlapShapes)
{
    // Both FFNs have two quantized layers. Only routed weights need MSD biases.
    for (uint32_t sharedCount : {0U, 1U, 2U}) {
        for (int64_t tokens : {1, 1025}) {
            for (int64_t sharedI : {512, 768, 1024}) {
                RunQuantSharedExpertCase(ge::DT_INT4, sharedCount > 0U, false, ge::GRAPH_SUCCESS, sharedI * 2, 1024,
                                         false, false, false, ge::FORMAT_FRACTAL_NZ, "Ascend910_93", tokens, true, 1024,
                                         512, 2, 2, 2, sharedCount, ge::DT_INT8, sharedI);
            }
        }
    }
}

TEST_F(MegaMoeArch22TilingTest, W4RoutingW8SharedRejectsMissingScalesAndSharedBias)
{
    RunQuantSharedExpertCase(ge::DT_INT4, false, false, ge::GRAPH_FAILED, 1024, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_INT8);
    RunQuantSharedExpertCase(ge::DT_INT4, true, true, ge::GRAPH_FAILED, 1024, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_INT8);
}

TEST_F(MegaMoeArch22TilingTest, W4RoutingW8SharedOnAscend910B)
{
    // A2 runs the same arch22 INT8 shared ABI as A3, so W4 routing + W8 shared is
    // accepted there once the shared scales are present.
    RunQuantSharedExpertCase(ge::DT_INT4, true, false, ge::GRAPH_SUCCESS, 1024, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910B", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_INT8);
    // The scales / shared-bias rules are shared with A3 and still reject.
    RunQuantSharedExpertCase(ge::DT_INT4, false, false, ge::GRAPH_FAILED, 1024, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910B", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_INT8);
    RunQuantSharedExpertCase(ge::DT_INT4, true, true, ge::GRAPH_FAILED, 1024, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910B", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_INT8);
}

TEST_F(MegaMoeArch22TilingTest, A3MixedNzNdAndLegacyNzNz)
{
    for (uint32_t count : {1U, 2U}) {
        for (bool nd : {false, true}) {
            for (int64_t bs : {1, 1025}) {
                RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_SUCCESS, 1024, 1024, true, false, false,
                                         ge::FORMAT_FRACTAL_NZ, "Ascend910_93", bs, false, 1024, 512, 2, 2, 2, count,
                                         ge::DT_UNDEFINED, 0, nd);
            }
        }
    }
}

TEST_F(MegaMoeArch22TilingTest, RejectUnsupportedSharedDownFormats)
{
    // Quantized down still requires NZ; A2 is not extended; each expert uses
    // the same format; mixed BF16 down must not receive a quantization scale.
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, 1024, false, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_UNDEFINED,
                             0, true);
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, 1024, true, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910B", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_UNDEFINED, 0,
                             true);
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, 1024, true, false, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_UNDEFINED,
                             0, true, true);
    RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_FAILED, 1024, 1024, true, true, false,
                             ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1, false, 1024, 512, 2, 2, 2, 2, ge::DT_UNDEFINED,
                             0, true);
}
TEST_F(MegaMoeArch22TilingTest, CombineCommModeValidation)
{
    struct MegaMoeCompileInfo {};
    MegaMoeCompileInfo compileInfo;
    constexpr uint64_t coreNum = 20;
    constexpr uint64_t ubSize = 196608;
    constexpr int64_t kBs = 32;
    constexpr int64_t kHiddenSize = 7168;
    constexpr int64_t kN = 8192;
    constexpr int64_t kNHalf = kN / 2;
    constexpr uint32_t kExpertPerRank = 8;
    constexpr int64_t kEpWorldSize = 8;
    constexpr int64_t kTopK = 8;
    // 单轮接收界 = bs * epWorldSize * min(topK, expertPerRank)，取等号即可行
    constexpr int64_t kFeasibleMaxRecv = kBs * kEpWorldSize * kTopK;
    constexpr int64_t kSufficientCclBuffer = 2LL * 1024 * 1024 * 1024;

    struct DedupCase {
        std::string name;
        std::string socVersion;
        int64_t combineCommMode;
        bool isW4A8;
        int64_t maxRecvTokenNum;
        ge::graphStatus expectedStatus;
    };
    // combine 去重开关校验：值域 {0,1}；开启需 A3 + W4A8 路径（能力边界，显式报错）；
    // 单轮不满足时自动回基线（成功、Dedup 字段全 0）；各控制组（ccm=0）须成功。
    const std::vector<DedupCase> dedupCases = {
        {"a3_w4a8_ccm0_baseline", "Ascend910_93", 0, true, kFeasibleMaxRecv, ge::GRAPH_SUCCESS},
        {"a3_w4a8_ccm1_dedup_enabled", "Ascend910_93", 1, true, kFeasibleMaxRecv, ge::GRAPH_SUCCESS},
        {"a3_w4a8_ccm2_rejected", "Ascend910_93", 2, true, kFeasibleMaxRecv, ge::GRAPH_FAILED},
        {"a3_w4a8_ccm1_single_round_fallback_baseline", "Ascend910_93", 1, true, 64, ge::GRAPH_SUCCESS},
        {"a3_bf16_ccm0_baseline", "Ascend910_93", 0, false, kFeasibleMaxRecv, ge::GRAPH_SUCCESS},
        {"a3_bf16_ccm1_rejected", "Ascend910_93", 1, false, kFeasibleMaxRecv, ge::GRAPH_FAILED},
        {"a2_w4a8_ccm0_baseline", "Ascend910B", 0, true, kFeasibleMaxRecv, ge::GRAPH_SUCCESS},
        {"a2_w4a8_ccm1_rejected", "Ascend910B", 1, true, kFeasibleMaxRecv, ge::GRAPH_FAILED},
    };

    for (const auto& dedupCase : dedupCases) {
        std::vector<gert::TilingContextPara::TensorDescription> inputs;
        inputs.push_back({{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND});
        inputs.push_back({{{kBs, kHiddenSize}, {kBs, kHiddenSize}}, ge::DT_BF16, ge::FORMAT_ND});
        inputs.push_back({{{kBs, kTopK}, {kBs, kTopK}}, ge::DT_INT32, ge::FORMAT_ND});
        inputs.push_back({{{kBs, kTopK}, {kBs, kTopK}}, ge::DT_FLOAT, ge::FORMAT_ND});
        // INT4/INT8 权重按真实 GE 路径为分形布局（CheckWeight1/2Input 格式门），BF16 为 ND
        const ge::Format weightFormat = dedupCase.isW4A8 ? ge::FORMAT_FRACTAL_NZ : ge::FORMAT_ND;
        for (uint32_t i = 0; i < kExpertPerRank; ++i) {
            inputs.push_back(
                {{{kHiddenSize, kN}, {kHiddenSize, kN}}, dedupCase.isW4A8 ? ge::DT_INT4 : ge::DT_BF16, weightFormat});
        }
        for (uint32_t i = 0; i < kExpertPerRank; ++i) {
            inputs.push_back({{{kNHalf, kHiddenSize}, {kNHalf, kHiddenSize}},
                              dedupCase.isW4A8 ? ge::DT_INT4 : ge::DT_BF16,
                              weightFormat});
        }
        std::vector<uint32_t> inputNumList = {1, 1, 1, 1, kExpertPerRank, kExpertPerRank};
        if (dedupCase.isW4A8) {
            for (uint32_t i = 0; i < kExpertPerRank; ++i) {
                inputs.push_back({{{kN}, {kN}}, ge::DT_UINT64, ge::FORMAT_ND});
            }
            for (uint32_t i = 0; i < kExpertPerRank; ++i) {
                inputs.push_back({{{kHiddenSize}, {kHiddenSize}}, ge::DT_UINT64, ge::FORMAT_ND});
            }
            for (uint32_t i = 0; i < kExpertPerRank; ++i) {
                inputs.push_back({{{kN}, {kN}}, ge::DT_FLOAT, ge::FORMAT_ND});
            }
            for (uint32_t i = 0; i < kExpertPerRank; ++i) {
                inputs.push_back({{{kHiddenSize}, {kHiddenSize}}, ge::DT_FLOAT, ge::FORMAT_ND});
            }
            inputNumList.insert(inputNumList.end(), {kExpertPerRank, kExpertPerRank, kExpertPerRank, kExpertPerRank});
        } else {
            inputNumList.insert(inputNumList.end(), {0, 0, 0, 0, 0, 0});
        }

        gert::TilingContextPara tilingContextPara(
            "MegaMoe", inputs,
            {
                {{{kBs, kHiddenSize}, {kBs, kHiddenSize}}, ge::DT_BF16, ge::FORMAT_ND},
                {{{kExpertPerRank}, {kExpertPerRank}}, ge::DT_INT32, ge::FORMAT_ND},
            },
            {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(64)},
             {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(kEpWorldSize)},
             {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(kSufficientCclBuffer)},
             {"max_recv_token_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(dedupCase.maxRecvTokenNum)},
             {"dispatch_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(dedupCase.isW4A8 ? 2 : 0)},
             {"dispatch_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(
                                              dedupCase.isW4A8 ? 2 : static_cast<int64_t>(ge::DT_UNDEFINED))},
             {"shared_expert_quant_out_dtype",
              Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
             {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
             {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>("swiglu")},
             {"activation_params",
              Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>({std::numeric_limits<float>::max()})},
             {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
             {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
             {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             // 16-18 位占位：combine_comm_mode 须落在 tiling 读取的索引 19
             {"topo_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"rank_num_per_server", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
             {"topk_weights_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"combine_comm_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(dedupCase.combineCommMode)}},
            inputNumList, {1, 1}, &compileInfo, dedupCase.socVersion, coreNum, ubSize);

        Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", kEpWorldSize}};
        std::cout << "CombineCommModeValidation case: " << dedupCase.name << std::endl;
        Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, dedupCase.expectedStatus, UINT64_MAX);
    }
}

// ccm=0/1 同形孪生断言 Dedup 字段透传与 workspace 增量（期望值独立硬编码，不随 dedup_layout 漂移）：
//   FP/LP = AlignUp(EP·bs·4, 32) = 416；B = min(1024·EP·min(topK,epr), maxRecv) = 784，
//   rowMeta = B×32 = 25088；增量 = 416×2 + 25088 = 25920。
TEST_F(MegaMoeArch22TilingTest, CombineCommModeDedupTilingEffect)
{
    struct MegaMoeCompileInfo {};
    MegaMoeCompileInfo compileInfo;
    constexpr uint64_t coreNum = 20;
    constexpr uint64_t ubSize = 196608;
    constexpr int64_t kBs = 49; // EP·bs=98 非 8 倍数，覆盖 32B 对齐垫量
    constexpr int64_t kHiddenSize = 7168;
    constexpr int64_t kN = 8192;
    constexpr int64_t kNHalf = kN / 2;
    constexpr uint32_t kExpertPerRank = 8;
    constexpr int64_t kEpWorldSize = 2;
    constexpr int64_t kTopK = 8;
    constexpr int64_t kSufficientCclBuffer = 2LL * 1024 * 1024 * 1024;

    auto buildPara = [&](int64_t combineCommMode, int64_t bs, int64_t perWindow = 1LL * 1024 * 1024 * 1024) {
        std::vector<gert::TilingContextPara::TensorDescription> inputs;
        inputs.push_back({{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND});
        inputs.push_back({{{bs, kHiddenSize}, {bs, kHiddenSize}}, ge::DT_BF16, ge::FORMAT_ND});
        inputs.push_back({{{bs, kTopK}, {bs, kTopK}}, ge::DT_INT32, ge::FORMAT_ND});
        inputs.push_back({{{bs, kTopK}, {bs, kTopK}}, ge::DT_FLOAT, ge::FORMAT_ND});
        for (uint32_t i = 0; i < kExpertPerRank; ++i) {
            inputs.push_back({{{kHiddenSize, kN}, {kHiddenSize, kN}}, ge::DT_INT4, ge::FORMAT_FRACTAL_NZ});
        }
        for (uint32_t i = 0; i < kExpertPerRank; ++i) {
            inputs.push_back({{{kNHalf, kHiddenSize}, {kNHalf, kHiddenSize}}, ge::DT_INT4, ge::FORMAT_FRACTAL_NZ});
        }
        for (uint32_t i = 0; i < kExpertPerRank; ++i) {
            inputs.push_back({{{kN}, {kN}}, ge::DT_UINT64, ge::FORMAT_ND});
        }
        for (uint32_t i = 0; i < kExpertPerRank; ++i) {
            inputs.push_back({{{kHiddenSize}, {kHiddenSize}}, ge::DT_UINT64, ge::FORMAT_ND});
        }
        for (uint32_t i = 0; i < kExpertPerRank; ++i) {
            inputs.push_back({{{kN}, {kN}}, ge::DT_FLOAT, ge::FORMAT_ND});
        }
        for (uint32_t i = 0; i < kExpertPerRank; ++i) {
            inputs.push_back({{{kHiddenSize}, {kHiddenSize}}, ge::DT_FLOAT, ge::FORMAT_ND});
        }
        return gert::TilingContextPara(
            "MegaMoe", inputs,
            {
                {{{bs, kHiddenSize}, {bs, kHiddenSize}}, ge::DT_BF16, ge::FORMAT_ND},
                {{{kExpertPerRank}, {kExpertPerRank}}, ge::DT_INT32, ge::FORMAT_ND},
            },
            {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
             {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(kEpWorldSize)},
             {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2 * perWindow)},
             {"max_recv_token_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(bs * kEpWorldSize * kTopK)},
             {"dispatch_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
             {"dispatch_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
             {"shared_expert_quant_out_dtype",
              Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
             {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
             {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>("swiglu")},
             {"activation_params",
              Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>({std::numeric_limits<float>::max()})},
             {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
             {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
             {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             // 16-18 位占位：combine_comm_mode 须落在 tiling 读取的索引 19
             {"topo_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"rank_num_per_server", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
             {"topk_weights_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"combine_comm_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(combineCommMode)}},
            {1, 1, 1, 1, kExpertPerRank, kExpertPerRank, kExpertPerRank, kExpertPerRank, kExpertPerRank,
             kExpertPerRank},
            {1, 1}, &compileInfo, "Ascend910_93", coreNum, ubSize);
    };

    TilingInfo offInfo;
    TilingInfo onInfo;
    {
        Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", kEpWorldSize}};
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues(hcomTopologyMockValues);
        ASSERT_TRUE(ExecuteTiling(buildPara(0, kBs), offInfo));
        ASSERT_TRUE(ExecuteTiling(buildPara(1, kBs), onInfo));
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
    }

    // faker blob 即裸结构体（无 Mc2 头），按 sizeof 校验后直接强转
    ASSERT_EQ(onInfo.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
    ASSERT_EQ(offInfo.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
    const auto* offData = reinterpret_cast<const MegaMoeA2A3TilingData*>(offInfo.tilingData.get());
    const auto* onData = reinterpret_cast<const MegaMoeA2A3TilingData*>(onInfo.tilingData.get());

    EXPECT_EQ(onData->dedupOn, 1U);
    EXPECT_EQ(offData->dedupOn, 0U);
    EXPECT_EQ(onData->compactIndexLayout.indexStride, 0U);
    EXPECT_NE(offData->compactIndexLayout.indexStride, 0U);
    // 打包区基址 = 10MB 预留 + bs×(h+512) = 10862080；D 基址 = AlignUp(+pack, 128)。
    // pack（两平面 [slots|probs]，§14.10 rankOrdinal 内联）= EP·bs·topK·8B = 6272B，
    // 恰 128 倍数 → AlignUp 恒等
    EXPECT_EQ(onData->offsetExpandedDstToSrcRow, 10862080);
    EXPECT_EQ(onData->dedupOffsetD, 10868352);
    EXPECT_EQ(onData->distTokenFirstPosSize, 416);
    EXPECT_EQ(onData->distTokenLastPosSize, 416);
    EXPECT_EQ(onData->dedupRowMetaSize, 25088);
    // 关闭态：Dedup 字段全 0，kernel 走基线布局
    EXPECT_EQ(offData->offsetExpandedDstToSrcRow, 0);
    EXPECT_EQ(offData->dedupOffsetD, 0);
    EXPECT_EQ(offData->distTokenFirstPosSize, 0);
    EXPECT_EQ(offData->distTokenLastPosSize, 0);
    EXPECT_EQ(offData->dedupRowMetaSize, 0);
    // Non-dedup also reserves CompactIndex metadata and one progress slot per AIV.
    ASSERT_EQ(offData->aivNum, coreNum);
    constexpr uint64_t progressBytes = coreNum * MegaMoeConfig::DISPATCH_PROGRESS_STRIDE_BYTES;
    ASSERT_EQ(onInfo.workspaceSizes.size(), offInfo.workspaceSizes.size());
    for (size_t i = 0; i < onInfo.workspaceSizes.size(); ++i) {
        const auto compactBytes = 1024 + offData->recvRoundBudget * sizeof(int32_t);
        EXPECT_EQ(onInfo.workspaceSizes[i] + compactBytes + progressBytes, offInfo.workspaceSizes[i] + 25920U)
            << "workspace idx " << i;
    }

    // G 收益门控：同形状小 bs（G = 8·8·dup(2,8)·7168·3/8 ≈ 129KB < θ_G）时 ccm=1 被门
    // 静默拒绝（dedupOn=0 回基线；默认 bs=49 → G≈791KB 过门开启，见上）
    TilingInfo gatedInfo;
    {
        Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", kEpWorldSize}};
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues(hcomTopologyMockValues);
        ASSERT_TRUE(ExecuteTiling(buildPara(1, 8), gatedInfo));
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
    }
    const auto* gatedData = reinterpret_cast<const MegaMoeA2A3TilingData*>(gatedInfo.tilingData.get());
    EXPECT_EQ(gatedData->dedupOn, 0U);

    // Adaptive chunk: a window that only fits 1K must fall back to 1K and keep Dedup on the same chunk.
    TilingInfo tightInfo;
    {
        Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", kEpWorldSize}};
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues(hcomTopologyMockValues);
        ASSERT_TRUE(ExecuteTiling(buildPara(1, 2048, 250LL * 1000 * 1000), tightInfo));
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
    }
    ASSERT_EQ(tightInfo.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
    const auto* tightData = reinterpret_cast<const MegaMoeA2A3TilingData*>(tightInfo.tilingData.get());
    EXPECT_EQ(tightData->permuteChunkTokens, static_cast<uint32_t>(MegaMoeConfig::A3_SMALL_PERMUTE_CHUNK_TOKENS));
    EXPECT_EQ(tightData->dedupOn, 1U);
    EXPECT_EQ(tightData->recvRoundBudget, 16384U);
    EXPECT_EQ(tightData->distTokenFirstPosSize, 8192);
    EXPECT_EQ(tightData->distTokenLastPosSize, 8192);
    EXPECT_EQ(tightData->dedupRowMetaSize, 524288);
    EXPECT_EQ(tightData->offsetExpandedDstToSrcRow, 18350080);
    EXPECT_EQ(tightData->dedupOffsetD - tightData->offsetExpandedDstToSrcRow, 131072);
}

static void CheckA3SingleWindowWorkspace(QuantSharedExpertCaseConfig config, bool expectDedup, bool expectProgress)
{
    // 固定无共享专家的单窗口布局，只改变 AIV 数，隔离每核进度槽的工作区增量。
    constexpr uint32_t baseCores = 24;
    constexpr uint64_t systemBytes = 16U * 1024U * 1024U;
    uint64_t baseBytes = 0;
    for (uint32_t cores : {baseCores, 40U}) {
        SCOPED_TRACE(cores);
        TilingInfo info;
        config.coreNum = cores;
        config.tilingInfo = &info;
        RunQuantSharedExpertCase(config);
        ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
        EXPECT_EQ(data->aivNum, cores);
        EXPECT_EQ(data->useBatchedDispatch, 0U);
        EXPECT_EQ(data->isQuantRouting, 1U);
        EXPECT_EQ(data->isW4A8, config.weightDtype == ge::DT_INT4);
        EXPECT_EQ(data->dedupOn, expectDedup);
        EXPECT_EQ(MegaMoeConfig::UseA3SingleWindowProgress(data->epWorldSize, data->K, data->isQuantRouting,
                                                           data->isW4A8, data->dedupOn),
                  expectProgress);
        ASSERT_EQ(info.workspaceSizes.size(), 1U);
        EXPECT_GT(data->sharedWorkspaceOffset, 0U);
        EXPECT_EQ(info.workspaceSizes[0], systemBytes + data->sharedWorkspaceOffset);
        if (cores == baseCores) {
            baseBytes = info.workspaceSizes[0];
            continue;
        }
        const uint64_t extraBytes =
            expectProgress ? (cores - baseCores) * MegaMoeConfig::DISPATCH_PROGRESS_STRIDE_BYTES : 0;
        EXPECT_EQ(info.workspaceSizes[0], baseBytes + extraBytes);
    }
}

TEST_F(MegaMoeArch22TilingTest, A3SingleWindowProgressWorkspaceBoundaries)
{
    struct Case {
        ge::DataType weightDtype;
        int64_t ep;
        int64_t hiddenSize;
        bool expectProgress;
    };
    const Case cases[] = {{ge::DT_INT8, 8, 2048, true},
                          {ge::DT_INT8, 8, 2560, false},
                          {ge::DT_INT4, 16, 4096, true},
                          {ge::DT_INT4, 16, 4608, false},
                          {ge::DT_INT4, 32, 1024, false}};
    QuantSharedExpertCaseConfig config;
    config.sharedCount = 0;
    config.provideSharedScales = false;
    config.kBs = 64;
    config.expertPerRank = 8;
    config.a3RecvBudget = 4096;
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::Message() << "ep=" << test.ep << " hidden=" << test.hiddenSize);
        config.weightDtype = test.weightDtype;
        config.ep = test.ep;
        config.hiddenSize = test.hiddenSize;
        CheckA3SingleWindowWorkspace(config, /*expectDedup=*/false, test.expectProgress);
    }
}

TEST_F(MegaMoeArch22TilingTest, A3SingleWindowPreservesRequestedDedup)
{
    QuantSharedExpertCaseConfig config;
    config.weightDtype = ge::DT_INT4;
    config.sharedCount = 0;
    config.provideSharedScales = false;
    config.kBs = 1024;
    config.hiddenSize = 4096;
    config.intermediate = 1024;
    config.ep = 4;
    config.expertPerRank = 32;
    config.topk = 8;
    config.a3RecvBudget = 32768;
    config.combineCommMode = 1;
    CheckA3SingleWindowWorkspace(config, /*expectDedup=*/true, /*expectProgress=*/false);
}

TEST_F(MegaMoeArch22TilingTest, A3DedupWindowSelectsLargestFeasibleChunk)
{
    constexpr int64_t mib = 1024 * 1024;
    QuantSharedExpertCaseConfig config;
    config.weightDtype = ge::DT_INT4;
    config.sharedCount = 0;
    config.provideSharedScales = false;
    config.kBs = 32768;
    config.ep = 128;
    config.expertPerRank = 1;
    config.topk = 2;
    config.combineCommMode = 1;
    config.a3RecvBudget = 0;

    // At 26 MiB even the 1K Dedup layout is too large, although standard 1K fits.
    config.cclBufferSize = 2 * 26 * mib;
    config.expectedStatus = ge::GRAPH_FAILED;
    RunQuantSharedExpertCase(config);

    struct WindowCase {
        int64_t windowMiB;
        int64_t mode;
        int64_t recvLimit;
        uint32_t chunk;
        uint32_t dedupOn;
        uint64_t budget;
    };
    // 33 MiB fits standard 2K, but Dedup needs 34 MiB unless multi-round receive disables it.
    const WindowCase cases[] = {{33, 1, 0, 1024, 1, 131072},
                                {34, 1, 0, 2048, 1, 262144},
                                {33, 1, 131072, 2048, 0, 131072},
                                {33, 0, 0, 2048, 0, 262144}};
    config.expectedStatus = ge::GRAPH_SUCCESS;
    for (const auto& test : cases) {
        SCOPED_TRACE(test.windowMiB);
        TilingInfo info;
        config.tilingInfo = &info;
        config.cclBufferSize = 2 * test.windowMiB * mib;
        config.combineCommMode = test.mode;
        config.a3RecvBudget = test.recvLimit;
        RunQuantSharedExpertCase(config);
        ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
        EXPECT_EQ(data->permuteChunkTokens, test.chunk);
        EXPECT_EQ(data->dedupOn, test.dedupOn);
        EXPECT_EQ(data->recvRoundBudget, test.budget);
    }
}

TEST_F(MegaMoeArch22TilingTest, SharedExpertsRejectDedupRequest)
{
    // Valid shared configurations with ccm=0; ccm=1 must fail even when the
    // receive budget would otherwise cause Dedup to fall back to baseline.
    for (auto shared : {ge::DT_INT8, ge::DT_INT4}) {
        for (int64_t ccm : {0, 1}) {
            RunQuantSharedExpertCase(ge::DT_INT4, true, shared == ge::DT_INT4,
                                     ccm == 0 ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED, 1024, 1024, false, false, false,
                                     ge::FORMAT_FRACTAL_NZ, "Ascend910_93", 1025, false, 1024, 512, 2, 2, 2, 2, shared,
                                     512, false, false, ccm);
        }
    }
}

static std::vector<gert::TilingContextPara::TensorDescription> BuildW4A8TilingInputs(int64_t bs, int64_t hiddenSize,
                                                                                     int64_t intermediateHidden,
                                                                                     uint32_t expertsPerRank,
                                                                                     int64_t topK)
{
    const int64_t n = 2 * intermediateHidden;
    using Tensor = gert::TilingContextPara::TensorDescription;
    std::vector<Tensor> inputs{
        {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{bs, hiddenSize}, {bs, hiddenSize}}, ge::DT_BF16, ge::FORMAT_ND},
        {{{bs, topK}, {bs, topK}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{bs, topK}, {bs, topK}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    inputs.insert(inputs.end(), expertsPerRank,
                  Tensor{{{hiddenSize, n}, {hiddenSize, n}}, ge::DT_INT4, ge::FORMAT_FRACTAL_NZ});
    inputs.insert(
        inputs.end(), expertsPerRank,
        Tensor{
            {{intermediateHidden, hiddenSize}, {intermediateHidden, hiddenSize}}, ge::DT_INT4, ge::FORMAT_FRACTAL_NZ});
    for (const auto dtype : {ge::DT_UINT64, ge::DT_FLOAT}) {
        inputs.insert(inputs.end(), expertsPerRank, Tensor{{{n}, {n}}, dtype, ge::FORMAT_ND});
        inputs.insert(inputs.end(), expertsPerRank, Tensor{{{hiddenSize}, {hiddenSize}}, dtype, ge::FORMAT_ND});
    }
    return inputs;
}

// One tiling context of MegaMoe on Atlas A2 for every weight dtype. `inputs` holds the weight tensors behind
// the four common inputs and `inputGroups` the sizes of their lists (weights, scales and biases); the remaining
// arguments are the same for the W4A8, the W8A8 and the BF16 weights.
static bool ExecuteA2MegaMoeTiling(TilingInfo& info, const char* socVersion,
                                   const std::vector<gert::TilingContextPara::TensorDescription>& inputs,
                                   const std::vector<uint32_t>& inputGroups, int64_t hiddenSize,
                                   uint32_t expertsPerRank, int64_t epWorldSize, int64_t topK,
                                   const std::string& activation, const std::vector<float>& activationParams,
                                   int64_t dispatchQuantMode, int64_t dispatchQuantOutDtype, int64_t combineCommMode,
                                   int64_t tokens, int64_t cclBufferSize = 64LL * 1024 * 1024 * 1024)
{
    struct MegaMoeCompileInfo {};
    MegaMoeCompileInfo compileInfo;
    const int64_t bs = tokens;
    constexpr uint64_t coreNum = 32;
    constexpr uint64_t ubSize = 196608;
    gert::TilingContextPara para(
        "MegaMoe", inputs,
        {{{{bs, hiddenSize}, {bs, hiddenSize}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{expertsPerRank}, {expertsPerRank}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(expertsPerRank * epWorldSize)},
         {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(epWorldSize)},
         {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(cclBufferSize)},
         {"max_recv_token_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(bs * epWorldSize * topK)},
         {"dispatch_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(dispatchQuantMode)},
         {"dispatch_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(dispatchQuantOutDtype)},
         {"shared_expert_quant_out_dtype",
          Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
         {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
         {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>(activation)},
         {"activation_params", Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>(activationParams)},
         {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         // 16-18 位占位：combine_comm_mode 须落在 tiling 读取的索引 19
         {"topo_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"rank_num_per_server", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
         {"topk_weights_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"combine_comm_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(combineCommMode)}},
        inputGroups, {1, 1}, &compileInfo, socVersion, coreNum, ubSize);
    Mc2Hcom::MockValues values{{"rankNum", epWorldSize}};
    auto& topology = Mc2Hcom::MC2HcomTopologyMocker::GetInstance();
    topology.SetValues(values);
    const bool success = ExecuteTiling(para, info);
    topology.Reset();
    return success;
}

static bool ExecuteW4A8Tiling(TilingInfo& info, const char* socVersion, int64_t hiddenSize, int64_t intermediateHidden,
                              uint32_t expertsPerRank, int64_t epWorldSize, int64_t topK, const std::string& activation,
                              const std::vector<float>& activationParams, int64_t combineCommMode = 0,
                              int64_t tokens = 8193)
{
    return ExecuteA2MegaMoeTiling(
        info, socVersion, BuildW4A8TilingInputs(tokens, hiddenSize, intermediateHidden, expertsPerRank, topK),
        {1, 1, 1, 1, expertsPerRank, expertsPerRank, expertsPerRank, expertsPerRank, expertsPerRank, expertsPerRank},
        hiddenSize, expertsPerRank, epWorldSize, topK, activation, activationParams, 2, 2, combineCommMode, tokens);
}

TEST_F(MegaMoeArch22TilingTest, IntermediateHiddenValidation)
{
    TilingInfo info;
    const std::vector<float> params{std::numeric_limits<float>::max()};
    EXPECT_TRUE(ExecuteW4A8Tiling(info, "Ascend910B", 2048, 256, 128, 2, 8, "swiglu", params));
    EXPECT_FALSE(ExecuteW4A8Tiling(info, "Ascend910B", 2048, 320, 128, 2, 8, "swiglu", params));
    for (const char* socVersion : {"Ascend910B", "Ascend910_93"}) {
        SCOPED_TRACE(socVersion);
        EXPECT_TRUE(ExecuteW4A8Tiling(info, socVersion, 2048, 4096, 128, 2, 8, "swiglu", params));
        EXPECT_FALSE(ExecuteW4A8Tiling(info, socVersion, 2048, 4224, 128, 2, 8, "swiglu", params));
    }
}

// The hidden 4096 shape with gate/up 2048: Atlas A3 admits it at EP8 and Atlas A2 at EP8 and EP16. The A2 side,
// including its tiling, is covered by A2Hidden4096E512BatchedDispatch.
TEST_F(MegaMoeArch22TilingTest, BatchedDispatchOfHidden4096WithGateUp2048)
{
    using MegaMoeConfig::Platform;
    EXPECT_TRUE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A3, 4096, 2048, 512, 10, 8, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A3, 4096, 2048, 512, 10, 8, false));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A3, 4096, 2048, 512, 10, 4, true));
    for (const auto platform : {Platform::A2, Platform::A3}) {
        EXPECT_TRUE(MegaMoeConfig::SupportsBatchedDispatch(platform, 2048, 1024, 256, 8, 2, true));
        EXPECT_TRUE(MegaMoeConfig::SupportsBatchedDispatch(platform, 2560, 1280, 512, 10, 8, true));
    }
}

// DeepSeek-V4.1-Flash W4A8 on Atlas A2: hidden 5120, gate/up 2 * 2304 = 4608, 384 experts, topK 6, EP8.
TEST_F(MegaMoeArch22TilingTest, A2W4A8LargeHiddenBatchedDispatch)
{
    using MegaMoeConfig::Platform;
    EXPECT_TRUE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 5120, 4608, 384, 6, 8, true));
    // The BF16 output and the exact shape are both required.
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 5120, 4608, 384, 6, 8, false));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 5120, 4608, 384, 8, 8, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 5120, 4608, 384, 6, 4, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4608, 384, 6, 8, true));

    ScopedEnv clearSwitch("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "0");
    const std::vector<float> params{std::numeric_limits<float>::max()};
    TilingInfo info;
    ASSERT_TRUE(ExecuteW4A8Tiling(info, "Ascend910B", 5120, 2304, 48, 8, 6, "swiglu", params));
    ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
    const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
    EXPECT_TRUE(data->useBatchedDispatch);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_GT(info.workspaceSizes[0], 0U);

    // The batched layout is sized for chunks of BATCHED_PERMUTE_CHUNK_TOKENS (8192): 8192 tokens are one
    // chunk and 8193 are two, so the two token counts below make the tiling check the batched layout on
    // both sides of that chunk boundary. The expected values are the workspace sizes the tiling reports
    // for this shape at these two token counts.
    struct WorkspaceAtTokens {
        int64_t tokens;
        uint64_t workspaceBytes;
    };
    constexpr WorkspaceAtTokens kExpected[]{{8192, 10086609408ULL}, {8193, 10087854976ULL}};
    for (const auto& expected : kExpected) {
        SCOPED_TRACE(expected.tokens);
        TilingInfo batchedInfo;
        ASSERT_TRUE(
            ExecuteW4A8Tiling(batchedInfo, "Ascend910B", 5120, 2304, 48, 8, 6, "swiglu", params, 0, expected.tokens));
        ASSERT_EQ(batchedInfo.workspaceSizes.size(), 1U);
        EXPECT_EQ(batchedInfo.workspaceSizes[0], expected.workspaceBytes);

        // With the rollback switch the same shape takes the standard dispatch. With the batched dispatch
        // on, the host also sizes the workspace for the standard dispatch and reports that size; the
        // batched layout has to fit into it, otherwise the tiling fails. The reported workspace is
        // therefore the same with and without the switch.
        ScopedEnv on("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "1");
        TilingInfo legacyInfo;
        ASSERT_TRUE(
            ExecuteW4A8Tiling(legacyInfo, "Ascend910B", 5120, 2304, 48, 8, 6, "swiglu", params, 0, expected.tokens));
        ASSERT_EQ(legacyInfo.workspaceSizes.size(), 1U);
        EXPECT_EQ(legacyInfo.workspaceSizes[0], batchedInfo.workspaceSizes[0]);
    }
}

// Hidden 6144 on Atlas A2: gate/up 6144, 128 routed experts, topK 4, EP8 (one server) or EP16
// (two servers of eight ranks). The shape gate does not look at the weight dtype, so it admits the
// W4A8 and the W8A8 weights alike.
TEST_F(MegaMoeArch22TilingTest, A2Hidden6144BatchedDispatch)
{
    using MegaMoeConfig::Platform;
    for (const int64_t ep : {8, 16}) {
        SCOPED_TRACE(ep);
        EXPECT_TRUE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 6144, 6144, 128, 4, ep, true));
        // The BF16 output and the exact shape are both required, and A3 keeps its own clauses.
        EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 6144, 6144, 128, 4, ep, false));
        EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A3, 6144, 6144, 128, 4, ep, true));
    }
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 6144, 6144, 128, 8, 16, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 6144, 6144, 256, 4, 16, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 6144, 6144, 128, 4, 4, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 5120, 6144, 128, 4, 16, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 6144, 4608, 128, 4, 16, true));

    // The host tiling selects the batched dispatch for this shape, at EP8 and at EP16 alike.
    ScopedEnv clearSwitch("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "0");
    const std::vector<float> params{std::numeric_limits<float>::max()};
    for (const int64_t ep : {8, 16}) {
        SCOPED_TRACE(ep);
        TilingInfo info;
        ASSERT_TRUE(ExecuteW4A8Tiling(info, "Ascend910B", 6144, 3072, 128 / ep, ep, 4, "swiglu", params));
        ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
        EXPECT_TRUE(data->useBatchedDispatch);
        ASSERT_EQ(info.workspaceSizes.size(), 1U);
        EXPECT_GT(info.workspaceSizes[0], 0U);
    }
    {
        // The rollback switch keeps the legacy dispatch on the same build, at EP8 and at EP16 alike.
        ScopedEnv disable("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "1");
        for (const int64_t ep : {8, 16}) {
            SCOPED_TRACE(ep);
            TilingInfo info;
            ASSERT_TRUE(ExecuteW4A8Tiling(info, "Ascend910B", 6144, 3072, 128 / ep, ep, 4, "swiglu", params));
            ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
            const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
            EXPECT_FALSE(data->useBatchedDispatch);
        }
    }
}

// W8A8 weights: int8 FRACTAL_NZ per expert with int64 scales and no bias (bias is only accepted for INT4 weights).
static std::vector<gert::TilingContextPara::TensorDescription> BuildW8A8TilingInputs(int64_t bs, int64_t hiddenSize,
                                                                                     int64_t intermediateHidden,
                                                                                     uint32_t expertsPerRank,
                                                                                     int64_t topK)
{
    const int64_t n = 2 * intermediateHidden;
    using Tensor = gert::TilingContextPara::TensorDescription;
    std::vector<Tensor> inputs{
        {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{bs, hiddenSize}, {bs, hiddenSize}}, ge::DT_BF16, ge::FORMAT_ND},
        {{{bs, topK}, {bs, topK}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{bs, topK}, {bs, topK}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    inputs.insert(inputs.end(), expertsPerRank,
                  Tensor{{{hiddenSize, n}, {hiddenSize, n}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ});
    inputs.insert(
        inputs.end(), expertsPerRank,
        Tensor{
            {{intermediateHidden, hiddenSize}, {intermediateHidden, hiddenSize}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ});
    inputs.insert(inputs.end(), expertsPerRank, Tensor{{{n}, {n}}, ge::DT_UINT64, ge::FORMAT_ND});
    inputs.insert(inputs.end(), expertsPerRank, Tensor{{{hiddenSize}, {hiddenSize}}, ge::DT_UINT64, ge::FORMAT_ND});
    return inputs;
}

static bool ExecuteW8A8Tiling(TilingInfo& info, const char* socVersion, int64_t hiddenSize, int64_t intermediateHidden,
                              uint32_t expertsPerRank, int64_t epWorldSize, int64_t topK, const std::string& activation,
                              const std::vector<float>& activationParams, int64_t tokens = 8193,
                              int64_t cclBufferSize = 64LL * 1024 * 1024 * 1024)
{
    return ExecuteA2MegaMoeTiling(
        info, socVersion, BuildW8A8TilingInputs(tokens, hiddenSize, intermediateHidden, expertsPerRank, topK),
        {1, 1, 1, 1, expertsPerRank, expertsPerRank, expertsPerRank, expertsPerRank, 0, 0}, hiddenSize, expertsPerRank,
        epWorldSize, topK, activation, activationParams, 2, 2, 0, tokens, cclBufferSize);
}

// BF16 weights: one ND matrix per expert for each projection, followed by the empty placeholders of the weight
// scales and the biases, in the order of the quantized inputs (scales 1 and 2, biases 1 and 2).
static std::vector<gert::TilingContextPara::TensorDescription> BuildBf16TilingInputs(int64_t bs, int64_t hiddenSize,
                                                                                     int64_t intermediateHidden,
                                                                                     uint32_t expertsPerRank,
                                                                                     int64_t topK)
{
    const int64_t n = 2 * intermediateHidden;
    using Tensor = gert::TilingContextPara::TensorDescription;
    std::vector<Tensor> inputs{
        {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{bs, hiddenSize}, {bs, hiddenSize}}, ge::DT_BF16, ge::FORMAT_ND},
        {{{bs, topK}, {bs, topK}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{bs, topK}, {bs, topK}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    inputs.insert(inputs.end(), expertsPerRank, Tensor{{{hiddenSize, n}, {hiddenSize, n}}, ge::DT_BF16, ge::FORMAT_ND});
    inputs.insert(
        inputs.end(), expertsPerRank,
        Tensor{{{intermediateHidden, hiddenSize}, {intermediateHidden, hiddenSize}}, ge::DT_BF16, ge::FORMAT_ND});
    inputs.push_back(Tensor{{{0}, {0}}, ge::DT_UINT64, ge::FORMAT_ND}); // weight scales 1
    inputs.push_back(Tensor{{{0}, {0}}, ge::DT_UINT64, ge::FORMAT_ND}); // weight scales 2
    inputs.push_back(Tensor{{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND});  // biases 1
    inputs.push_back(Tensor{{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND});  // biases 2
    return inputs;
}

// BF16 weights travel as they are, so the dispatch has no quantization.
static bool ExecuteA2Bf16Tiling(TilingInfo& info, const char* socVersion, int64_t hiddenSize,
                                int64_t intermediateHidden, uint32_t expertsPerRank, int64_t epWorldSize, int64_t topK,
                                int64_t tokens = 8193)
{
    return ExecuteA2MegaMoeTiling(
        info, socVersion, BuildBf16TilingInputs(tokens, hiddenSize, intermediateHidden, expertsPerRank, topK),
        {1, 1, 1, 1, expertsPerRank, expertsPerRank, 1, 1, 1, 1}, hiddenSize, expertsPerRank, epWorldSize, topK,
        "swiglu", {}, 0, static_cast<int64_t>(ge::DT_UNDEFINED), 0, tokens);
}

// Hidden 4096 MoE shape on Atlas A2: hidden 4096, gate/up 4096, 256 experts, topK 6, EP8.
TEST_F(MegaMoeArch22TilingTest, A2Hidden4096BatchedDispatch)
{
    using MegaMoeConfig::Platform;
    EXPECT_TRUE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 256, 6, 8, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 256, 6, 8, false));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 256, 8, 8, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 512, 6, 8, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 2048, 256, 6, 8, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 256, 6, 16, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A3, 4096, 4096, 256, 6, 8, true));

    // The shape gate does not look at the weight dtype, so the tiling selects the batched dispatch for the exact
    // shape with W8A8, W4A8 and BF16 weights alike. The workspace it reports is the standard-dispatch size that
    // the batched layout has to fit into, so switching the dispatch with the rollback switch must not change the
    // reported size for the same input.
    enum class Weights : uint32_t {
        W8A8,
        W4A8,
        BF16
    };
    const auto runTiling = [](Weights weights, TilingInfo& out, const std::vector<float>& params) {
        switch (weights) {
            case Weights::W8A8:
                return ExecuteW8A8Tiling(out, "Ascend910B", 4096, 2048, 32, 8, 6, "swiglu", params);
            case Weights::W4A8:
                return ExecuteW4A8Tiling(out, "Ascend910B", 4096, 2048, 32, 8, 6, "swiglu", params);
            case Weights::BF16:
            default:
                return ExecuteA2Bf16Tiling(out, "Ascend910B", 4096, 2048, 32, 8, 6);
        }
    };
    const std::vector<float> params{std::numeric_limits<float>::max()};
    for (const Weights weights : {Weights::W8A8, Weights::W4A8, Weights::BF16}) {
        SCOPED_TRACE(static_cast<uint32_t>(weights));
        ScopedEnv clearSwitch("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "0");
        TilingInfo info;
        ASSERT_TRUE(runTiling(weights, info, params));
        ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
        EXPECT_TRUE(data->useBatchedDispatch);
        ASSERT_EQ(info.workspaceSizes.size(), 1U);
        EXPECT_GT(info.workspaceSizes[0], 0U);
        TilingInfo legacyInfo;
        {
            // The rollback switch keeps the legacy dispatch on the same build, whichever weights are used.
            ScopedEnv disable("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "1");
            ASSERT_TRUE(runTiling(weights, legacyInfo, params));
        }
        ASSERT_EQ(legacyInfo.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        const auto* legacyData = reinterpret_cast<const MegaMoeA2A3TilingData*>(legacyInfo.tilingData.get());
        EXPECT_FALSE(legacyData->useBatchedDispatch);
        ASSERT_EQ(legacyInfo.workspaceSizes.size(), 1U);
        EXPECT_EQ(legacyInfo.workspaceSizes[0], info.workspaceSizes[0]);
    }
}

// The winOut TPE reserve holds the cross-server allgather staging that the kernel places inside it, so it must
// be at least as large as the staging end the kernel computes for the same epSize and expertPerRank. The
// expected reserves are written out as numbers and the staging layout is checked on fixed inputs, so the test
// does not restate the formulas of the implementation.
TEST(MegaMoeConfigBudgetTest, A2TokenPerExpertReserveCoversAllgatherStaging)
{
    struct ReserveCase {
        int64_t ep;
        int64_t expertPerRank;
        int64_t expectedBytes;
    };
    // The TPE rows sized for 128 experts per rank decide the reserves of (2,1), (8,8) and (32,9); the staging
    // decides the other three.
    for (const ReserveCase& c :
         {ReserveCase{2, 1, 3072}, ReserveCase{8, 8, 36864}, ReserveCase{16, 64, 148480}, ReserveCase{32, 9, 540672},
          ReserveCase{8, 128, 74240}, ReserveCase{32, 128, 1083392}}) {
        EXPECT_EQ(MegaMoeConfig::A2TokenPerExpertReservedBytes(c.ep, c.expertPerRank), c.expectedBytes)
            << "ep=" << c.ep << " expertPerRank=" << c.expertPerRank;
    }

    // Staging layout of the kernel: the data blocks follow the TPE rows in use, the flag slots follow them.
    const auto staging16 = MegaMoeConfig::MakeA2AllGatherStagingLayout(16, 1152);
    EXPECT_EQ(staging16.usedBytes, 73728);
    EXPECT_EQ(staging16.dataStagingOffset, 73728);
    EXPECT_EQ(staging16.flagStagingOffset, 147456);
    EXPECT_EQ(staging16.stagingEnd, 148480);
    const auto staging32 = MegaMoeConfig::MakeA2AllGatherStagingLayout(32, 384);
    EXPECT_EQ(staging32.usedBytes, 49152);
    EXPECT_EQ(staging32.dataStagingOffset, 49152);
    EXPECT_EQ(staging32.flagStagingOffset, 98304);
    EXPECT_EQ(staging32.stagingEnd, 100352);

    for (int64_t ep : {2, 4, 8, 16, 32, 48, 64, 96, 128}) {
        for (int64_t expertPerRank : {1, 8, 9, 16, 32, 64, 128}) {
            SCOPED_TRACE(testing::Message() << "ep=" << ep << " expertPerRank=" << expertPerRank);
            const int64_t reserve = MegaMoeConfig::A2TokenPerExpertReservedBytes(ep, expertPerRank);
            // Smallest multiple of 128 int32 that holds one TPE row of epSize * expertPerRank counts.
            int64_t paddedExpertNum = 0;
            while (paddedExpertNum < ep * expertPerRank + 1) {
                paddedExpertNum += 128;
            }
            EXPECT_LE(MegaMoeConfig::MakeA2AllGatherStagingLayout(ep, paddedExpertNum).stagingEnd, reserve);
            // One TPE row of epSize * 128 counts, each row padded the same way.
            int64_t paddedMaxExpertNum = 0;
            while (paddedMaxExpertNum < ep * 128 + 1) {
                paddedMaxExpertNum += 128;
            }
            EXPECT_LE(ep * paddedMaxExpertNum * static_cast<int64_t>(sizeof(int32_t)), reserve);
        }
    }
}

// Both A2 kernels take the layout of the route-table caches at the top of UB from MakeA2RouteCacheUbLayout:
// three flat route tables, the padded receive layout and, with the batched dispatch, the batch send and receive
// bases. The bytes of every tensor's element count must fit what the layout gives it, the caches must fill the
// top of the 192 KB UB exactly, and the shapes admitted to the batched dispatch must leave most of the UB free.
TEST(MegaMoeConfigBudgetTest, A2RouteCacheUbLayout)
{
    constexpr int64_t ubSize = 192 * 1024;
    constexpr int64_t int32Bytes = static_cast<int64_t>(sizeof(int32_t));
    const auto check = [ubSize, int32Bytes](int64_t ep, int64_t expertPerRank, bool batched) {
        SCOPED_TRACE(testing::Message() << "ep=" << ep << " expertPerRank=" << expertPerRank << " batched=" << batched);
        const auto layout = MegaMoeConfig::MakeA2RouteCacheUbLayout(ep, expertPerRank, batched);
        EXPECT_EQ(layout.routeCacheNum, ep * expertPerRank);
        // Receive bases are indexed [peer][group] with the padded expert count, 32 bytes per row at least.
        EXPECT_GE(layout.expertPerRankAligned, expertPerRank);
        EXPECT_LT(layout.expertPerRankAligned, expertPerRank + 8);
        EXPECT_EQ(layout.tpeCacheBytes, ep * layout.expertPerRankAligned * int32Bytes);
        EXPECT_EQ(layout.tpeCacheBytes % 32, 0);
        // Flat tables hold every entry and no more than one block of padding.
        EXPECT_LE(layout.routeCacheNum * int32Bytes, layout.routeCacheBytes);
        EXPECT_GT(layout.routeCacheBytes, (layout.routeCacheNum - 1) * int32Bytes);
        EXPECT_EQ(layout.routeCacheBytes % 32, 0);
        EXPECT_EQ(layout.batchSendBytes, batched ? layout.routeCacheBytes : 0);
        EXPECT_EQ(layout.batchRecvBytes, batched ? layout.tpeCacheBytes : 0);
        // [TPE send][TPE receive][preSum dispatch][preSum combine] ends where the batch send bases begin.
        const int64_t routeCacheUbOffset = ubSize - layout.totalBytes;
        EXPECT_EQ(routeCacheUbOffset + 3 * layout.routeCacheBytes + layout.tpeCacheBytes,
                  ubSize - layout.batchSendBytes - layout.batchRecvBytes);
        return layout;
    };
    for (int64_t ep : {2, 8, 16, 32, 128}) {
        for (int64_t expertPerRank : {1, 8, 9, 64, 128}) {
            for (bool batched : {false, true}) {
                check(ep, expertPerRank, batched);
            }
        }
    }

    // Admitted batched-dispatch shapes on Atlas A2 as (epSize, expertPerRank): 256 experts on EP2/4/8,
    // 384 experts on EP8, 512 experts on EP8/EP16, 128 experts on EP8/EP16, 256 and 288 experts on EP32.
    struct Shape {
        int64_t ep;
        int64_t expertPerRank;
    };
    for (const Shape& shape : {Shape{2, 128}, Shape{4, 64}, Shape{8, 32}, Shape{8, 48}, Shape{8, 64}, Shape{16, 32},
                               Shape{16, 8}, Shape{32, 8}, Shape{32, 9}}) {
        const auto layout = check(shape.ep, shape.expertPerRank, true);
        EXPECT_LE(layout.totalBytes, ubSize / 4) << "ep=" << shape.ep << " expertPerRank=" << shape.expertPerRank;
    }
    // With the batched send bases the admitted shapes with the largest tables are the 512-expert shapes on
    // EP8 and EP16, which take the same bytes.
    const auto largest = MegaMoeConfig::MakeA2RouteCacheUbLayout(8, 64, true);
    EXPECT_EQ(largest.routeCacheNum, 512);
    EXPECT_EQ(largest.routeCacheBytes, 2048);
    EXPECT_EQ(largest.tpeCacheBytes, 2048);
    EXPECT_EQ(largest.totalBytes, 12288);
    // Padding case of the batch receive bases: 9 experts per rank take 16 int32 per peer row.
    const auto padded = MegaMoeConfig::MakeA2RouteCacheUbLayout(32, 9, true);
    EXPECT_EQ(padded.expertPerRankAligned, 16);
    EXPECT_EQ(padded.tpeCacheBytes, 2048);
    EXPECT_EQ(padded.totalBytes, 8704);
    // A configuration wider than UB is reported by totalBytes; the kernels stop on it.
    EXPECT_GT(MegaMoeConfig::MakeA2RouteCacheUbLayout(128, 128, true).totalBytes, ubSize);
}

// The allowlist of the batched dispatch is one table of shapes for both platforms and one table per platform. An
// entry admits the powers of two from its minEpSize to its maxEpSize when hidden, gate/up width, expert count and
// topK are equal, so a shape is admitted on a platform exactly when one of the tables that apply to the platform
// holds such an entry. The tables are sorted by shape, so no entry repeats and none hides behind another one.
TEST(MegaMoeConfigBudgetTest, BatchedDispatchShapeTables)
{
    using MegaMoeConfig::BatchedDispatchShape;
    using MegaMoeConfig::Platform;
    const auto entryCount = [](const BatchedDispatchShape* table, size_t bytes) {
        return bytes / sizeof(BatchedDispatchShape);
    };
    const auto admittedOn = [](Platform platform, int64_t hidden, int64_t width, int64_t experts, int64_t topK,
                               int64_t ep) {
        return MegaMoeConfig::MatchesBatchedDispatchShape(platform, hidden, width, experts, topK, ep);
    };
    const auto shapeLess = [](const BatchedDispatchShape& a, const BatchedDispatchShape& b) {
        if (a.hiddenSize != b.hiddenSize) {
            return a.hiddenSize < b.hiddenSize;
        }
        if (a.firstProjectionWidth != b.firstProjectionWidth) {
            return a.firstProjectionWidth < b.firstProjectionWidth;
        }
        if (a.expertCount != b.expertCount) {
            return a.expertCount < b.expertCount;
        }
        if (a.topK != b.topK) {
            return a.topK < b.topK;
        }
        return a.minEpSize < b.minEpSize;
    };
    // Entry matching on a single row: the powers of two of its range and nothing else.
    const BatchedDispatchShape row[] = {{4096, 4096, 288, 8, 8, 32}};
    EXPECT_TRUE(MegaMoeConfig::MatchesBatchedDispatchShapes(row, 1, 4096, 4096, 288, 8, 8));
    EXPECT_TRUE(MegaMoeConfig::MatchesBatchedDispatchShapes(row, 1, 4096, 4096, 288, 8, 16));
    EXPECT_TRUE(MegaMoeConfig::MatchesBatchedDispatchShapes(row, 1, 4096, 4096, 288, 8, 32));
    for (int64_t ep : {-2, 0, 1, 2, 3, 4, 5, 6, 7, 12, 24, 31, 33, 48, 64, 128}) {
        EXPECT_FALSE(MegaMoeConfig::MatchesBatchedDispatchShapes(row, 1, 4096, 4096, 288, 8, ep)) << "ep=" << ep;
    }
    EXPECT_FALSE(MegaMoeConfig::MatchesBatchedDispatchShapes(row, 1, 4608, 4096, 288, 8, 8));
    EXPECT_FALSE(MegaMoeConfig::MatchesBatchedDispatchShapes(row, 1, 4096, 4608, 288, 8, 8));
    EXPECT_FALSE(MegaMoeConfig::MatchesBatchedDispatchShapes(row, 1, 4096, 4096, 289, 8, 8));
    EXPECT_FALSE(MegaMoeConfig::MatchesBatchedDispatchShapes(row, 1, 4096, 4096, 288, 9, 8));
    EXPECT_FALSE(MegaMoeConfig::MatchesBatchedDispatchShapes(row, 0, 4096, 4096, 288, 8, 8));
    // What the tables describe for a shape: the shared table and the platform's own table, each read as "the four
    // shape fields are equal and the EP size lies in the range of an entry".
    const auto inTable = [&](const BatchedDispatchShape* table, size_t bytes, int64_t hidden, int64_t width,
                             int64_t experts, int64_t topK, int64_t ep) {
        for (size_t i = 0; i < entryCount(table, bytes); ++i) {
            const BatchedDispatchShape& shape = table[i];
            if (hidden == shape.hiddenSize && width == shape.firstProjectionWidth && experts == shape.expertCount &&
                topK == shape.topK && ep >= shape.minEpSize && ep <= shape.maxEpSize) {
                return true;
            }
        }
        return false;
    };
    const auto described = [&](Platform platform, int64_t hidden, int64_t width, int64_t experts, int64_t topK,
                               int64_t ep) {
        if (inTable(MegaMoeConfig::kA2A3BatchedDispatchShapes, sizeof(MegaMoeConfig::kA2A3BatchedDispatchShapes),
                    hidden, width, experts, topK, ep)) {
            return true;
        }
        if (platform == Platform::A2) {
            return inTable(MegaMoeConfig::kA2BatchedDispatchShapes, sizeof(MegaMoeConfig::kA2BatchedDispatchShapes),
                           hidden, width, experts, topK, ep);
        }
        if (platform == Platform::A3) {
            return inTable(MegaMoeConfig::kA3BatchedDispatchShapes, sizeof(MegaMoeConfig::kA3BatchedDispatchShapes),
                           hidden, width, experts, topK, ep);
        }
        return false;
    };
    const auto checkTable = [&](const BatchedDispatchShape* table, size_t bytes, Platform platform) {
        for (size_t i = 0; i < entryCount(table, bytes); ++i) {
            const BatchedDispatchShape& shape = table[i];
            SCOPED_TRACE(testing::Message()
                         << "platform=" << static_cast<uint32_t>(platform) << " hidden=" << shape.hiddenSize
                         << " experts=" << shape.expertCount << " topK=" << shape.topK);
            EXPECT_GE(shape.minEpSize, 2);
            EXPECT_LE(shape.minEpSize, shape.maxEpSize);
            // Every EP size up to the largest one the tiling admits: admitted only as a power of two that an
            // entry of the platform's tables covers. A neighbouring entry may cover the next power of two.
            for (int64_t ep = 1; ep <= 128; ++ep) {
                const bool powerOfTwo = (ep & (ep - 1)) == 0;
                EXPECT_EQ(admittedOn(platform, shape.hiddenSize, shape.firstProjectionWidth, shape.expertCount,
                                     shape.topK, ep),
                          powerOfTwo && described(platform, shape.hiddenSize, shape.firstProjectionWidth,
                                                  shape.expertCount, shape.topK, ep))
                    << " ep=" << ep;
            }
            EXPECT_FALSE(admittedOn(platform, shape.hiddenSize + 512, shape.firstProjectionWidth, shape.expertCount,
                                    shape.topK, shape.minEpSize));
            EXPECT_FALSE(admittedOn(platform, shape.hiddenSize, shape.firstProjectionWidth + 512, shape.expertCount,
                                    shape.topK, shape.minEpSize));
            EXPECT_FALSE(admittedOn(platform, shape.hiddenSize, shape.firstProjectionWidth, shape.expertCount + 1,
                                    shape.topK, shape.minEpSize));
            EXPECT_FALSE(admittedOn(platform, shape.hiddenSize, shape.firstProjectionWidth, shape.expertCount,
                                    shape.topK + 1, shape.minEpSize));
            if (i > 0) {
                EXPECT_TRUE(shapeLess(table[i - 1], shape));
            }
        }
    };
    checkTable(MegaMoeConfig::kA2A3BatchedDispatchShapes, sizeof(MegaMoeConfig::kA2A3BatchedDispatchShapes),
               Platform::A2);
    checkTable(MegaMoeConfig::kA2A3BatchedDispatchShapes, sizeof(MegaMoeConfig::kA2A3BatchedDispatchShapes),
               Platform::A3);
    checkTable(MegaMoeConfig::kA2BatchedDispatchShapes, sizeof(MegaMoeConfig::kA2BatchedDispatchShapes), Platform::A2);
    checkTable(MegaMoeConfig::kA3BatchedDispatchShapes, sizeof(MegaMoeConfig::kA3BatchedDispatchShapes), Platform::A3);
    EXPECT_EQ(entryCount(MegaMoeConfig::kA2A3BatchedDispatchShapes, sizeof(MegaMoeConfig::kA2A3BatchedDispatchShapes)),
              2U);
    EXPECT_EQ(entryCount(MegaMoeConfig::kA2BatchedDispatchShapes, sizeof(MegaMoeConfig::kA2BatchedDispatchShapes)), 6U);
    EXPECT_EQ(entryCount(MegaMoeConfig::kA3BatchedDispatchShapes, sizeof(MegaMoeConfig::kA3BatchedDispatchShapes)), 2U);
    // The EP16 size of the 2560-hidden shape is admitted on Atlas A3 only; EP8 is admitted on both.
    EXPECT_FALSE(admittedOn(Platform::A2, 2560, 1280, 512, 10, 16));
    EXPECT_TRUE(admittedOn(Platform::A3, 2560, 1280, 512, 10, 16));
    EXPECT_TRUE(admittedOn(Platform::A2, 2560, 1280, 512, 10, 8));
    EXPECT_TRUE(admittedOn(Platform::A3, 2560, 1280, 512, 10, 8));
    // A platform value outside the enum admits the shared table only.
    const Platform unknown = static_cast<Platform>(7);
    EXPECT_TRUE(admittedOn(unknown, 2048, 1024, 256, 8, 4));
    EXPECT_TRUE(admittedOn(unknown, 2560, 1280, 512, 10, 8));
    EXPECT_FALSE(admittedOn(unknown, 2560, 1280, 512, 10, 16));
    EXPECT_FALSE(admittedOn(unknown, 4096, 4096, 288, 8, 32));
    EXPECT_FALSE(admittedOn(unknown, 4096, 2048, 512, 10, 8));
}

// GLM-5.3-Flash and GLM-5.3 MoE shapes on Atlas A2 at EP32 (four servers of eight ranks): hidden 4096 with
// gate/up 4096, 288 experts, topK 8; and hidden 6144 with gate/up 4096, 256 experts, topK 8. The shape gate
// does not look at the weight dtype, so both W8A8 and W4A8 weights must select the batched dispatch.
TEST_F(MegaMoeArch22TilingTest, A2Glm53BatchedDispatch)
{
    using MegaMoeConfig::Platform;
    EXPECT_TRUE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 288, 8, 32, true));
    EXPECT_TRUE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 6144, 4096, 256, 8, 32, true));
    // Shapes that differ from the two entries in one field keep the legacy dispatch.
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 288, 8, 32, false));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A3, 4096, 4096, 288, 8, 32, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A3, 6144, 4096, 256, 8, 32, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 288, 8, 16, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 288, 8, 8, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 288, 8, 64, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 288, 6, 32, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 256, 8, 32, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 2048, 288, 8, 32, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 5120, 4096, 288, 8, 32, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 6144, 4096, 256, 8, 16, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 6144, 4096, 256, 8, 8, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 6144, 4096, 256, 8, 64, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 6144, 4096, 128, 8, 32, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 6144, 6144, 256, 8, 32, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 256, 8, 32, true));

    struct ShapeCase {
        int64_t hidden;
        int64_t intermediate;
        uint32_t experts;
        uint32_t expertsPerRank;
    };
    const std::vector<float> params{std::numeric_limits<float>::max()};
    for (const ShapeCase& shape : {ShapeCase{4096, 2048, 288, 9}, ShapeCase{6144, 2048, 256, 8}}) {
        SCOPED_TRACE(testing::Message() << "hidden=" << shape.hidden << " experts=" << shape.experts);
        enum class Weights : uint32_t {
            W8A8,
            W4A8
        };
        for (const Weights weights : {Weights::W8A8, Weights::W4A8}) {
            SCOPED_TRACE(static_cast<uint32_t>(weights));
            auto runTiling = [&](TilingInfo& out) {
                if (weights == Weights::W8A8) {
                    return ExecuteW8A8Tiling(out, "Ascend910B", shape.hidden, shape.intermediate, shape.expertsPerRank,
                                             32, 8, "swiglu", params);
                }
                return ExecuteW4A8Tiling(out, "Ascend910B", shape.hidden, shape.intermediate, shape.expertsPerRank, 32,
                                         8, "swiglu", params);
            };
            ScopedEnv clearSwitch("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "0");
            TilingInfo info;
            ASSERT_TRUE(runTiling(info));
            ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
            const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
            EXPECT_TRUE(data->useBatchedDispatch);
            ASSERT_EQ(info.workspaceSizes.size(), 1U);
            EXPECT_GT(info.workspaceSizes[0], 0U);

            TilingInfo legacyInfo;
            {
                ScopedEnv disable("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "1");
                ASSERT_TRUE(runTiling(legacyInfo));
            }
            ASSERT_EQ(legacyInfo.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
            const auto* legacyData = reinterpret_cast<const MegaMoeA2A3TilingData*>(legacyInfo.tilingData.get());
            EXPECT_FALSE(legacyData->useBatchedDispatch);
            ASSERT_EQ(legacyInfo.workspaceSizes.size(), 1U);
            EXPECT_EQ(legacyInfo.workspaceSizes[0], info.workspaceSizes[0]);
        }
    }
}

// Hidden 4096 MoE shape on Atlas A2 with W8A8 weights: the batched sender chunk (8192 tokens) enlarges the A2
// winOut A region over the legacy chunk (1024 tokens). A ccl_buffer_size that fits only the legacy chunk must
// fall back to the legacy dispatch instead of failing tiling.
TEST_F(MegaMoeArch22TilingTest, A2BatchedDispatchFallsBackToLegacyForSmallCclBuffer)
{
    const std::vector<float> params{std::numeric_limits<float>::max()};
    constexpr int64_t kMaxCcl = 64LL * 1024 * 1024 * 1024;
    ScopedEnv clearSwitch("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "0");
    auto run = [&params](int64_t ccl, TilingInfo& info) {
        return ExecuteW8A8Tiling(info, "Ascend910B", 4096, 2048, 32, 8, 6, "swiglu", params, 8193, ccl);
    };
    auto useBatchedAt = [&run](int64_t ccl) {
        TilingInfo info;
        if (!run(ccl, info) || info.tilingDataSize != sizeof(MegaMoeA2A3TilingData) || info.tilingData == nullptr) {
            return false;
        }
        return reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get())->useBatchedDispatch != 0U;
    };
    auto legacyTilingSucceeds = [&run](int64_t ccl) {
        ScopedEnv disable("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "1");
        TilingInfo info;
        return run(ccl, info) && info.tilingDataSize == sizeof(MegaMoeA2A3TilingData);
    };
    auto minCcl = [](auto ok) {
        int64_t lo = 0;
        int64_t hi = kMaxCcl;
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (ok(mid)) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return lo;
    };
    const int64_t batchedMin = minCcl(useBatchedAt);
    const int64_t legacyMin = minCcl(legacyTilingSucceeds);
    ASSERT_LT(legacyMin, batchedMin);
    {
        // Between the two minima: the buffer is enough for the legacy chunk but not for the batched one, so the
        // tiling succeeds with the legacy dispatch and the legacy workspace size.
        TilingInfo fallbackInfo;
        ASSERT_TRUE(run((legacyMin + batchedMin) / 2, fallbackInfo));
        ASSERT_EQ(fallbackInfo.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        EXPECT_FALSE(reinterpret_cast<const MegaMoeA2A3TilingData*>(fallbackInfo.tilingData.get())->useBatchedDispatch);
        TilingInfo legacyInfo;
        {
            ScopedEnv disable("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "1");
            ASSERT_TRUE(run(legacyMin, legacyInfo));
        }
        ASSERT_EQ(fallbackInfo.workspaceSizes.size(), legacyInfo.workspaceSizes.size());
        for (size_t i = 0; i < fallbackInfo.workspaceSizes.size(); ++i) {
            EXPECT_EQ(fallbackInfo.workspaceSizes[i], legacyInfo.workspaceSizes[i]);
        }
    }
    {
        // At the batched minimum the batched dispatch is selected; one byte below the legacy minimum still
        // fails tiling.
        TilingInfo batchedInfo;
        ASSERT_TRUE(run(batchedMin, batchedInfo));
        ASSERT_EQ(batchedInfo.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        EXPECT_TRUE(reinterpret_cast<const MegaMoeA2A3TilingData*>(batchedInfo.tilingData.get())->useBatchedDispatch);
        TilingInfo tooSmall;
        EXPECT_FALSE(run(legacyMin - 1, tooSmall));
    }
}

// The rollback switch only applies to Atlas A2. Hidden 4096, gate/up 2048, 512 experts, topK 10, EP8 is admitted
// by the Atlas A3 whitelist; the full tiling must keep the batched dispatch for both switch values.
TEST_F(MegaMoeArch22TilingTest, A3BatchedDispatchIgnoresRollbackSwitch)
{
    const std::vector<float> params{std::numeric_limits<float>::max()};
    for (const char* value : {"0", "1"}) {
        SCOPED_TRACE(value);
        ScopedEnv sw("MEGA_MOE_DISABLE_BATCHED_DISPATCH", value);
        TilingInfo info;
        ASSERT_TRUE(ExecuteW8A8Tiling(info, "Ascend910_93", 4096, 1024, 64, 8, 10, "swiglu", params));
        ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        EXPECT_TRUE(reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get())->useBatchedDispatch);
    }
}

// Hidden 4096 with 512 routed experts on Atlas A2: gate/up 2048, topK 10, EP8 (one server) or EP16 (two
// servers of eight ranks). The shape gate does not look at the weight dtype; the tiling runs with W8A8,
// W4A8 and BF16 weights alike, so every weight type must select the batched dispatch.
TEST_F(MegaMoeArch22TilingTest, A2Hidden4096E512BatchedDispatch)
{
    using MegaMoeConfig::Platform;
    for (const int64_t ep : {8, 16}) {
        SCOPED_TRACE(ep);
        EXPECT_TRUE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 2048, 512, 10, ep, true));
        // The BF16 output is required, and A3 keeps its own clause for this shape (EP8 only).
        EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 2048, 512, 10, ep, false));
        EXPECT_EQ(MegaMoeConfig::SupportsBatchedDispatch(Platform::A3, 4096, 2048, 512, 10, ep, true), ep == 8);
    }
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 2048, 512, 10, 4, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 2048, 512, 10, 32, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 2048, 256, 10, 8, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 2048, 512, 8, 8, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 4096, 4096, 512, 10, 8, true));
    EXPECT_FALSE(MegaMoeConfig::SupportsBatchedDispatch(Platform::A2, 2560, 2048, 512, 10, 16, true));

    // The host tiling selects the batched dispatch at EP8 and EP16 for W8A8, W4A8 and BF16 weights alike, and
    // the A2-wide rollback switch turns the same tiling back to legacy dispatch without changing the workspace
    // size or the weight quantization mode.
    enum class Weights : uint32_t {
        W8A8,
        W4A8,
        BF16
    };
    const std::vector<float> params{std::numeric_limits<float>::max()};
    for (const int64_t ep : {8, 16}) {
        for (const Weights weights : {Weights::W8A8, Weights::W4A8, Weights::BF16}) {
            SCOPED_TRACE(testing::Message() << "ep=" << ep << " weights=" << static_cast<uint32_t>(weights));
            const uint32_t expertsPerRank = static_cast<uint32_t>(512 / ep);
            auto runTiling = [&](TilingInfo& out) {
                if (weights == Weights::W8A8) {
                    return ExecuteW8A8Tiling(out, "Ascend910B", 4096, 1024, expertsPerRank, ep, 10, "swiglu", params);
                }
                if (weights == Weights::W4A8) {
                    return ExecuteW4A8Tiling(out, "Ascend910B", 4096, 1024, expertsPerRank, ep, 10, "swiglu", params);
                }
                return ExecuteA2Bf16Tiling(out, "Ascend910B", 4096, 1024, expertsPerRank, ep, 10);
            };
            const uint32_t expectedIsW4A8 = weights == Weights::W4A8 ? 1U : 0U;
            const uint32_t expectedIsQuantRouting = weights == Weights::BF16 ? 0U : 1U;
            ScopedEnv clearSwitch("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "0");
            TilingInfo info;
            ASSERT_TRUE(runTiling(info));
            ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
            const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
            EXPECT_TRUE(data->useBatchedDispatch);
            EXPECT_EQ(data->isQuantRouting, expectedIsQuantRouting);
            EXPECT_EQ(data->isW4A8, expectedIsW4A8);
            ASSERT_EQ(info.workspaceSizes.size(), 1U);
            EXPECT_GT(info.workspaceSizes[0], 0U);
            TilingInfo legacyInfo;
            {
                ScopedEnv disable("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "1");
                ASSERT_TRUE(runTiling(legacyInfo));
            }
            ASSERT_EQ(legacyInfo.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
            const auto* legacyData = reinterpret_cast<const MegaMoeA2A3TilingData*>(legacyInfo.tilingData.get());
            EXPECT_FALSE(legacyData->useBatchedDispatch);
            EXPECT_EQ(legacyData->isQuantRouting, expectedIsQuantRouting);
            EXPECT_EQ(legacyData->isW4A8, expectedIsW4A8);
            ASSERT_EQ(legacyInfo.workspaceSizes.size(), 1U);
            EXPECT_EQ(legacyInfo.workspaceSizes[0], info.workspaceSizes[0]);
        }
    }
}

// A MoE shape in the terms used by the tiling: hidden size, gate/up output width per expert divided by two,
// experts per rank, EP world size and topK.
struct Shape {
    int64_t hidden;
    int64_t intermediate;
    uint32_t expertsPerRank;
    int64_t ep;
    int64_t topK;
};

// One batch row of the sender-MSD int8 -> int4 preprocess takes 10 * hidden + 64 bytes, plus a fixed
// 320 bytes: for hidden 2048 one row needs 20,864 bytes and four rows 82,496; for hidden 5120 three rows
// need 154,112 bytes and four rows 205,376, more than the 192 KB UB of an Atlas A2 vector core.
TEST_F(MegaMoeArch22TilingTest, MsdBatchRowsFitTheUbBudget)
{
    EXPECT_EQ(MegaMoeConfig::SelectMsdBatchRows(2048U, 20863U), 0U);
    EXPECT_EQ(MegaMoeConfig::SelectMsdBatchRows(2048U, 20864U), 1U);
    EXPECT_EQ(MegaMoeConfig::SelectMsdBatchRows(2048U, 82495U), 3U);
    EXPECT_EQ(MegaMoeConfig::SelectMsdBatchRows(2048U, 82496U), 4U);
    EXPECT_EQ(MegaMoeConfig::SelectMsdBatchRows(5120U, 154111U), 2U);
    EXPECT_EQ(MegaMoeConfig::SelectMsdBatchRows(5120U, 154112U), 3U);
    EXPECT_EQ(MegaMoeConfig::SelectMsdBatchRows(5120U, 205375U), 3U);
    EXPECT_EQ(MegaMoeConfig::SelectMsdBatchRows(5120U, 205376U), 4U);
}

// Task ownership of the Atlas A2 batched-dispatch sender. The two kernels (mega_moe_kernel_a2.hpp and
// mega_moe_kernel_a2_bf16_w4a8.hpp) send the cells (destination rank, expert group) of a batch through the
// same two loops: the cross-server loop, in which the one core that owns a rank on another server sends
// all of its groups, and the local-server task loop, in which the vector cores split the cells of the
// ranks on the local server. Both kernels visit their cells through ForEachOwnedSendCell in the tiling
// policy header, and this test runs that function on the host: every cell of a rank on another server is
// visited once by the core that owns the rank, no local-server cell is visited as a cross-server one or
// twice by one core, and every row of every cell is delivered exactly once.
TEST_F(MegaMoeArch22TilingTest, A2BatchedSendOwnership)
{
    // Rows of a cell; some cells are empty, so the loops also visit cells that have nothing to send.
    auto rowsOf = [](uint32_t peer, uint32_t group) { return (peer * 7U + group * 3U) % 5U; };
    auto checkBatch = [&](uint32_t coreNum, uint32_t ep, int32_t serverId, uint32_t firstGroup, uint32_t groups) {
        const uint32_t tasks = groups * ep;
        const uint32_t workers =
            MegaMoeConfig::DispatchWorkerCount(false, coreNum, tasks, MegaMoeConfig::A2_DISPATCH_PEER_WORKERS);
        ASSERT_GE(coreNum / workers, 1U);
        const auto cellOf = [&](uint32_t peer, uint32_t group) { return (group - firstGroup) * ep + peer; };
        // The local ranks of this server are [serverId * 8, (serverId + 1) * 8); write the range out
        // independently of IsCrossServerRank, which is under test here.
        const uint32_t localBegin = static_cast<uint32_t>(serverId) * 8U;
        const uint32_t localEnd = localBegin + 8U;
        const auto isLocalPeer = [&](uint32_t peer) { return peer >= localBegin && peer < localEnd; };
        // Per cell: visits as a cross-server cell, cores with rows in the local-server share, rows delivered
        // and which rows were delivered (rowsOf returns less than 8).
        std::vector<uint32_t> ownerVisits(tasks, 0U);
        std::vector<uint32_t> rowSenders(tasks, 0U);
        std::vector<uint32_t> rowsSent(tasks, 0U);
        std::vector<uint8_t> rowMask(tasks, 0U);
        for (uint32_t coreIdx = 0; coreIdx < coreNum; ++coreIdx) {
            bool localCellSeen = false;
            MegaMoeConfig::ForEachOwnedSendCell(
                coreIdx, coreNum, workers, tasks, ep, serverId, [&](uint32_t task, bool crossServer) {
                    const uint32_t peer = task % ep;
                    const uint32_t group = firstGroup + task / ep;
                    const uint32_t cell = cellOf(peer, group);
                    const uint32_t rows = rowsOf(peer, group);
                    if (crossServer) {
                        // The other-server cells come first, and only the core that
                        // owns the rank sends them.
                        ASSERT_FALSE(localCellSeen);
                        ASSERT_FALSE(isLocalPeer(peer));
                        ASSERT_EQ(MegaMoeConfig::CrossServerSendOwner(peer, coreNum), coreIdx);
                        ++ownerVisits[cell];
                        rowsSent[cell] += rows;
                        rowMask[cell] |= static_cast<uint8_t>((1U << rows) - 1U);
                        return;
                    }
                    // A cell of a rank on another server is never sent in the
                    // local-server share.
                    ASSERT_TRUE(isLocalPeer(peer));
                    localCellSeen = true;
                    uint32_t first = 0U;
                    const uint32_t slice = MegaMoeConfig::SplitCellRows(rows, workers, coreIdx % workers, first);
                    if (first >= rows) {
                        return;
                    }
                    ASSERT_GT(slice, 0U);
                    ASSERT_LE(first + slice, rows);
                    ++rowSenders[cell];
                    rowsSent[cell] += slice;
                    rowMask[cell] |= static_cast<uint8_t>(((1U << slice) - 1U) << first);
                });
        }
        for (uint32_t group = firstGroup; group < firstGroup + groups; ++group) {
            for (uint32_t peer = 0; peer < ep; ++peer) {
                SCOPED_TRACE(testing::Message() << "coreNum=" << coreNum << " ep=" << ep << " serverId=" << serverId
                                                << " peer=" << peer << " group=" << group);
                const uint32_t cell = cellOf(peer, group);
                const uint32_t rows = rowsOf(peer, group);
                if (!isLocalPeer(peer)) {
                    EXPECT_EQ(ownerVisits[cell], 1U);
                    EXPECT_EQ(rowSenders[cell], 0U);
                } else {
                    EXPECT_EQ(ownerVisits[cell], 0U);
                    // SplitCellRows gives each worker ceil(rows / workers) rows, so the last workers may
                    // get nothing.
                    const uint32_t capacity = (rows + workers - 1U) / workers;
                    EXPECT_EQ(rowSenders[cell], rows == 0U ? 0U : (rows + capacity - 1U) / capacity);
                }
                EXPECT_EQ(rowsSent[cell], rows);
                EXPECT_EQ(rowMask[cell], static_cast<uint8_t>((1U << rows) - 1U));
            }
        }
    };
    // 40 and 48 are the vector-core counts of the Atlas A2 chip variants; 64 covers a wider layout.
    for (const uint32_t coreNum : {40U, 48U, 64U}) {
        for (const uint32_t ep : {8U, 16U, 24U, 32U}) {
            for (int32_t serverId = 0; serverId < static_cast<int32_t>(ep / MegaMoeConfig::A2_RANKS_PER_SERVER);
                 ++serverId) {
                // Expert counts below, around and above coreNum / EP give 1 to 4 workers per cell.
                for (const uint32_t expertPerRank : {1U, 3U, 8U, 9U}) {
                    checkBatch(coreNum, ep, serverId, 0U, expertPerRank);
                    if (expertPerRank >= 3U) {
                        checkBatch(coreNum, ep, serverId, 1U, expertPerRank - 2U);
                    }
                }
            }
        }
    }
    EXPECT_EQ(MegaMoeConfig::IsCrossServerRank(8U, 0), true);
    EXPECT_EQ(MegaMoeConfig::IsCrossServerRank(7U, 0), false);
    // Server 1 owns ranks 8..15; peer 7 and peer 16 are its neighbours on server 0 and 2.
    EXPECT_EQ(MegaMoeConfig::IsCrossServerRank(7U, 1), true);
    EXPECT_EQ(MegaMoeConfig::IsCrossServerRank(8U, 1), false);
    EXPECT_EQ(MegaMoeConfig::IsCrossServerRank(15U, 1), false);
    EXPECT_EQ(MegaMoeConfig::IsCrossServerRank(16U, 1), true);
}

TEST_F(MegaMoeArch22TilingTest, A2W4A8Gmm1RowStride)
{
    // GMM2 of the W4A8 kernel reads the intermediate columns as int4 pairs, so its input row is as many
    // bytes long as there are intermediate columns.
    const auto gmm2RowBytes = [](const Shape& shape) { return static_cast<uint32_t>(shape.intermediate); };
    const auto dispatchedRowStride = [](const Shape& shape) {
        return static_cast<uint32_t>(shape.hidden) + MegaMoeConfig::A2_BATCHED_ROW_PADDING;
    };
    // The shapes that the batched dispatch admits on Atlas A2 with W4A8 weights.
    constexpr Shape kW4A8Shapes[]{{2048, 512, 32, 8, 8},    {2560, 640, 64, 8, 10}, {4096, 1024, 64, 8, 10},
                                  {4096, 1024, 32, 16, 10}, {4096, 2048, 32, 8, 6}, {5120, 2304, 48, 8, 6},
                                  {6144, 3072, 8, 16, 4}};
    for (const auto& shape : kW4A8Shapes) {
        SCOPED_TRACE(testing::Message() << "hidden=" << shape.hidden << " intermediate=" << shape.intermediate);
        // Batched dispatch: GMM1 reads the receive window with the stride of a dispatched token row, which
        // is also the stride of a token row that arrives from another server.
        EXPECT_EQ(MegaMoeConfig::W4A8Gmm1RowStride(static_cast<uint32_t>(shape.hidden), gmm2RowBytes(shape), true),
                  dispatchedRowStride(shape));
        // Legacy dispatch: GMM1 reads the workspace and the stride carries no padding.
        EXPECT_EQ(MegaMoeConfig::W4A8Gmm1RowStride(static_cast<uint32_t>(shape.hidden), gmm2RowBytes(shape), false),
                  static_cast<uint32_t>(shape.hidden));
    }
    // A GMM2 input row wider than the hidden size keeps the stride that covers it in both modes.
    EXPECT_EQ(MegaMoeConfig::W4A8Gmm1RowStride(2048U, 4096U, true), 4096U);
    EXPECT_EQ(MegaMoeConfig::W4A8Gmm1RowStride(2048U, 4096U, false), 4096U);
    EXPECT_EQ(MegaMoeConfig::W4A8Gmm1RowStride(2048U, 2048U, true), 2048U + MegaMoeConfig::A2_BATCHED_ROW_PADDING);
    // The padding is one 32-byte block.
    EXPECT_EQ(MegaMoeConfig::A2_BATCHED_ROW_PADDING, 32U);
}

TEST_F(MegaMoeArch22TilingTest, A2W4A8BatchedDispatchRollbackSwitch)
{
    const std::vector<float> params{std::numeric_limits<float>::max()};
    auto batched = [&params](const char* soc, const Shape& shape) {
        TilingInfo info;
        // A failed tiling leaves info.tilingData empty, so return before reading it.
        if (!ExecuteW4A8Tiling(info, soc, shape.hidden, shape.intermediate, shape.expertsPerRank, shape.ep, shape.topK,
                               "swiglu", params)) {
            ADD_FAILURE() << "tiling failed: soc=" << soc << " hidden=" << shape.hidden;
            return false;
        }
        EXPECT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        if (info.tilingDataSize != sizeof(MegaMoeA2A3TilingData) || info.tilingData == nullptr) {
            ADD_FAILURE() << "unexpected tiling data: soc=" << soc << " hidden=" << shape.hidden;
            return false;
        }
        return reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get())->useBatchedDispatch != 0U;
    };
    // DeepSeek-V4.1-Flash W4A8 and the already supported Qwen3.6 shape, both A2 + W4A8.
    constexpr Shape kA2Shapes[]{{5120, 2304, 48, 8, 6}, {2048, 512, 32, 8, 8}};
    {
        ScopedEnv off("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "0");
        for (const auto& shape : kA2Shapes) {
            EXPECT_TRUE(batched("Ascend910B", shape)) << "hidden=" << shape.hidden;
        }
    }
    {
        // =1 keeps the legacy dispatch for every A2 W4A8 shape; A3 is not affected.
        ScopedEnv on("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "1");
        for (const auto& shape : kA2Shapes) {
            EXPECT_FALSE(batched("Ascend910B", shape)) << "hidden=" << shape.hidden;
        }
        EXPECT_TRUE(batched("Ascend910_93", {2048, 512, 128, 2, 8}));
    }
    {
        // Any other value leaves the batched dispatch on.
        ScopedEnv other("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "true");
        EXPECT_TRUE(batched("Ascend910B", kA2Shapes[0]));
    }
}

TEST_F(MegaMoeArch22TilingTest, A3BatchedPermuteChunkIgnoresA2RollbackSwitch)
{
    const std::vector<float> params{std::numeric_limits<float>::max()};
    ScopedEnv disable("MEGA_MOE_DISABLE_BATCHED_DISPATCH", "1");
    // The batched path of A3 keeps its compile-time 8192-token chunk and is not rolled back.
    TilingInfo info;
    ASSERT_TRUE(ExecuteW4A8Tiling(info, "Ascend910_93", 2048, 512, 128, 2, 8, "swiglu", params));
    ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
    const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
    EXPECT_TRUE(data->useBatchedDispatch);
    EXPECT_EQ(data->permuteChunkTokens, static_cast<uint32_t>(MegaMoeConfig::BATCHED_PERMUTE_CHUNK_TOKENS));
}

static gert::TilingContextPara BuildA3NormalQuantPara(int64_t bs, int64_t window, uint32_t expertsPerRank, int64_t topK,
                                                      int64_t hidden, int64_t intermediate, int64_t ep,
                                                      void* compileInfo, int64_t maxTokensPerRank = 0)
{
    const int64_t experts = ep * static_cast<int64_t>(expertsPerRank);
    using Tensor = gert::TilingContextPara::TensorDescription;
    std::vector<Tensor> inputs{
        {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{bs, hidden}, {bs, hidden}}, ge::DT_BF16, ge::FORMAT_ND},
        {{{bs, topK}, {bs, topK}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{bs, topK}, {bs, topK}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    inputs.insert(inputs.end(), expertsPerRank,
                  Tensor{{{hidden, 2 * intermediate}, {hidden, 2 * intermediate}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ});
    inputs.insert(inputs.end(), expertsPerRank,
                  Tensor{{{intermediate, hidden}, {intermediate, hidden}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ});
    inputs.insert(inputs.end(), expertsPerRank,
                  Tensor{{{2 * intermediate}, {2 * intermediate}}, ge::DT_UINT64, ge::FORMAT_ND});
    inputs.insert(inputs.end(), expertsPerRank, Tensor{{{hidden}, {hidden}}, ge::DT_UINT64, ge::FORMAT_ND});

    return gert::TilingContextPara(
        "MegaMoe", inputs,
        {{{{bs, hidden}, {bs, hidden}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{expertsPerRank}, {expertsPerRank}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(experts)},
         {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ep)},
         {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2 * window)},
         {"max_recv_token_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4096)},
         {"dispatch_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
         {"dispatch_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)},
         {"shared_expert_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ge::DT_UNDEFINED)},
         {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
         {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(maxTokensPerRank)},
         {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>("swiglu")},
         {"activation_params",
          Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>({std::numeric_limits<float>::max()})},
         {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        {1, 1, 1, 1, expertsPerRank, expertsPerRank, expertsPerRank, expertsPerRank}, {1, 1}, compileInfo,
        "Ascend910_93", 48, 196608);
}

static gert::TilingContextPara BuildA3NormalBf16Para(int64_t bs, int64_t window, uint32_t expertsPerRank, int64_t topK,
                                                     int64_t hidden, int64_t intermediate, int64_t ep,
                                                     void* compileInfo)
{
    const int64_t experts = ep * static_cast<int64_t>(expertsPerRank);
    using Tensor = gert::TilingContextPara::TensorDescription;
    std::vector<Tensor> inputs{
        {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{bs, hidden}, {bs, hidden}}, ge::DT_BF16, ge::FORMAT_ND},
        {{{bs, topK}, {bs, topK}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{bs, topK}, {bs, topK}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    inputs.insert(inputs.end(), expertsPerRank,
                  Tensor{{{hidden, 2 * intermediate}, {hidden, 2 * intermediate}}, ge::DT_BF16, ge::FORMAT_ND});
    inputs.insert(inputs.end(), expertsPerRank,
                  Tensor{{{intermediate, hidden}, {intermediate, hidden}}, ge::DT_BF16, ge::FORMAT_ND});
    // Routed scales/biases are unused for A16W16, keep placeholders to match the input contract.
    inputs.push_back({{{0}, {0}}, ge::DT_UINT64, ge::FORMAT_ND});
    inputs.push_back({{{0}, {0}}, ge::DT_UINT64, ge::FORMAT_ND});
    inputs.push_back({{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND});
    inputs.push_back({{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND});
    // No shared experts: shared weight lists are empty, shared scales/biases stay placeholders.
    inputs.push_back({{{0}, {0}}, ge::DT_UINT64, ge::FORMAT_ND});
    inputs.push_back({{{0}, {0}}, ge::DT_UINT64, ge::FORMAT_ND});
    inputs.push_back({{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND});
    inputs.push_back({{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND});

    return gert::TilingContextPara(
        "MegaMoe", inputs,
        {{{{bs, hidden}, {bs, hidden}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{expertsPerRank}, {expertsPerRank}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(experts)},
         {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ep)},
         {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2 * window)},
         {"max_recv_token_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4096)},
         {"dispatch_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"dispatch_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ge::DT_UNDEFINED)},
         {"shared_expert_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ge::DT_UNDEFINED)},
         {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
         {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>("swiglu")},
         {"activation_params", Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>({})},
         {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        {1, 1, 1, 1, expertsPerRank, expertsPerRank, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0}, {1, 1}, compileInfo,
        "Ascend910_93", 48, 196608);
}

TEST_F(MegaMoeArch22TilingTest, A3PipeScheduleDerivation)
{
    struct MegaMoeCompileInfo {};
    constexpr int64_t ep = 2;
    struct Case {
        uint32_t expertsPerRank;
        uint32_t actBatch;
        uint32_t gmm2Lag;
        uint32_t combineLag;
        uint32_t combineBatch;
    };
    // Exercise the half-way batch boundaries, the four-batch cap and the flag channel limit.
    const Case cases[] = {
        {1, 1, 1, 1, 1},    {2, 2, 2, 1, 2},     {3, 2, 2, 1, 2},    {7, 2, 2, 1, 2},    {8, 2, 4, 3, 2},
        {9, 2, 4, 3, 2},    {11, 2, 4, 3, 2},    {12, 2, 6, 5, 2},   {15, 2, 6, 5, 2},   {16, 2, 8, 7, 2},
        {18, 2, 8, 7, 2},   {30, 2, 8, 7, 2},    {31, 3, 12, 11, 3}, {32, 3, 12, 11, 3}, {36, 3, 12, 11, 3},
        {64, 5, 20, 19, 5}, {128, 9, 36, 35, 8},
    };
    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues({{"rankNum", ep}});
    for (const auto& item : cases) {
        SCOPED_TRACE(testing::Message() << "expertsPerRank=" << item.expertsPerRank);
        MegaMoeCompileInfo compileInfo;
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(
            BuildA3NormalQuantPara(2048, 1LL << 30, item.expertsPerRank, 2, 1024, 512, ep, &compileInfo), info));
        ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
        EXPECT_EQ(data->expertPerRank, item.expertsPerRank);
        EXPECT_EQ(data->actBatch, item.actBatch);
        EXPECT_EQ(data->gmm2Lag, item.gmm2Lag);
        EXPECT_EQ(data->combineLag, item.combineLag);
        EXPECT_EQ(data->combineBatch, item.combineBatch);
        // Invariants the device side relies on: flag slots, lag bounds and combine clamping.
        EXPECT_GE(data->actBatch, (item.expertsPerRank + 14U) / 15U);
        EXPECT_LE(data->actBatch, item.expertsPerRank);
        ASSERT_GT(data->actBatch, 0U);
        EXPECT_EQ(data->gmm2Lag % data->actBatch, 0U);
        EXPECT_GE(data->gmm2Lag, data->actBatch);
        EXPECT_LE(data->gmm2Lag, item.expertsPerRank);
        EXPECT_LE(data->combineLag, item.expertsPerRank);
        EXPECT_GE(data->combineBatch, 1U);
        EXPECT_LE(data->combineBatch, 8U);
    }
    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
}

TEST_F(MegaMoeArch22TilingTest, A3NormalPermuteChunkBf16AdaptsToCclWindow)
{
    struct MegaMoeCompileInfo {};
    constexpr int64_t ep = 2;
    constexpr uint32_t expertsPerRank = 4;
    constexpr int64_t bs = 2048;
    constexpr int64_t topK = 8;
    constexpr int64_t hidden = 1024;
    constexpr int64_t intermediate = 512;
    // 非量化 A3：1K/2K 的窗口差 = 1024 * topK * hidden * 4 = 33.55 MiB。
    // need(1K)=44,567,552，need(2K)=78,121,984；55 MB / 90 MB 分别只够 1K / 足够 2K。
    constexpr int64_t smallWindow = 55LL * 1000 * 1000;
    constexpr int64_t largeWindow = 90LL * 1000 * 1000;

    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues({{"rankNum", ep}});
    MegaMoeCompileInfo smallCompile;
    MegaMoeCompileInfo largeCompile;
    TilingInfo small;
    TilingInfo large;
    ASSERT_TRUE(ExecuteTiling(
        BuildA3NormalBf16Para(bs, smallWindow, expertsPerRank, topK, hidden, intermediate, ep, &smallCompile), small));
    ASSERT_TRUE(ExecuteTiling(
        BuildA3NormalBf16Para(bs, largeWindow, expertsPerRank, topK, hidden, intermediate, ep, &largeCompile), large));
    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();

    ASSERT_EQ(small.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
    ASSERT_EQ(large.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
    const auto* smallData = reinterpret_cast<const MegaMoeA2A3TilingData*>(small.tilingData.get());
    const auto* largeData = reinterpret_cast<const MegaMoeA2A3TilingData*>(large.tilingData.get());
    EXPECT_EQ(smallData->useBatchedDispatch, 0U);
    EXPECT_EQ(largeData->useBatchedDispatch, 0U);
    EXPECT_EQ(smallData->permuteChunkTokens, static_cast<uint32_t>(MegaMoeConfig::A3_SMALL_PERMUTE_CHUNK_TOKENS));
    EXPECT_EQ(largeData->permuteChunkTokens, static_cast<uint32_t>(MegaMoeConfig::DEFAULT_PERMUTE_CHUNK_TOKENS));
}

TEST_F(MegaMoeArch22TilingTest, A3NormalPermuteChunkWindowBoundaries)
{
    struct MegaMoeCompileInfo {};
    constexpr int64_t ep = 2;
    constexpr uint32_t expertsPerRank = 4;
    constexpr int64_t topK = 2;
    constexpr int64_t hidden = 1024;
    constexpr int64_t intermediate = 512;
    // Quant A3 normal path: need(1K)=18,361,344，need(2K)=25,709,568。
    constexpr int64_t kNeed1K = 18361344;
    constexpr int64_t kNeed2K = 25709568;

    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues({{"rankNum", ep}});
    {
        MegaMoeCompileInfo compileInfo;
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(
            BuildA3NormalQuantPara(2048, kNeed2K, expertsPerRank, topK, hidden, intermediate, ep, &compileInfo, 4096),
            info));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
        EXPECT_EQ(data->permuteChunkTokens, static_cast<uint32_t>(MegaMoeConfig::DEFAULT_PERMUTE_CHUNK_TOKENS));
    }
    {
        MegaMoeCompileInfo compileInfo;
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(BuildA3NormalQuantPara(2048, kNeed2K - 1, expertsPerRank, topK, hidden, intermediate,
                                                         ep, &compileInfo, 4096),
                                  info));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
        EXPECT_EQ(data->permuteChunkTokens, static_cast<uint32_t>(MegaMoeConfig::A3_SMALL_PERMUTE_CHUNK_TOKENS));
    }
    {
        MegaMoeCompileInfo compileInfo;
        TilingInfo info;
        EXPECT_FALSE(ExecuteTiling(BuildA3NormalQuantPara(2048, kNeed1K - 1, expertsPerRank, topK, hidden, intermediate,
                                                          ep, &compileInfo, 4096),
                                   info));
    }
    {
        // bs <= 1K: both candidates see the same chunkTokens, so 2K must win.
        MegaMoeCompileInfo compileInfo;
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(
            BuildA3NormalQuantPara(1024, kNeed1K, expertsPerRank, topK, hidden, intermediate, ep, &compileInfo, 4096),
            info));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
        EXPECT_EQ(data->permuteChunkTokens, static_cast<uint32_t>(MegaMoeConfig::DEFAULT_PERMUTE_CHUNK_TOKENS));
    }
    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
}

TEST_F(MegaMoeArch22TilingTest, A3NormalPermuteChunkAdaptsToCclWindow)
{
    struct MegaMoeCompileInfo {};
    MegaMoeCompileInfo compileInfo;
    constexpr int64_t ep = 2;
    constexpr uint32_t expertsPerRank = 4;
    constexpr int64_t bs = 2048;
    constexpr int64_t topK = 2;
    constexpr int64_t hidden = 1024;
    constexpr int64_t intermediate = 512;
    const int64_t experts = ep * expertsPerRank;
    // The 17 MiB window fits CompactIndex at 1K, but cannot hold the standard 1K layout.
    constexpr int64_t compactOnlyWindow = 17LL * 1024 * 1024;
    constexpr int64_t smallWindow = 21LL * 1000 * 1000;
    constexpr int64_t largeWindow = 30LL * 1000 * 1000;

    auto buildPara = [&](int64_t window) {
        using Tensor = gert::TilingContextPara::TensorDescription;
        std::vector<Tensor> inputs{
            {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{bs, hidden}, {bs, hidden}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{bs, topK}, {bs, topK}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{bs, topK}, {bs, topK}}, ge::DT_FLOAT, ge::FORMAT_ND},
        };
        inputs.insert(
            inputs.end(), expertsPerRank,
            Tensor{{{hidden, 2 * intermediate}, {hidden, 2 * intermediate}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ});
        inputs.insert(inputs.end(), expertsPerRank,
                      Tensor{{{intermediate, hidden}, {intermediate, hidden}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ});
        inputs.insert(inputs.end(), expertsPerRank,
                      Tensor{{{2 * intermediate}, {2 * intermediate}}, ge::DT_UINT64, ge::FORMAT_ND});
        inputs.insert(inputs.end(), expertsPerRank, Tensor{{{hidden}, {hidden}}, ge::DT_UINT64, ge::FORMAT_ND});

        return gert::TilingContextPara(
            "MegaMoe", inputs,
            {{{{bs, hidden}, {bs, hidden}}, ge::DT_BF16, ge::FORMAT_ND},
             {{{expertsPerRank}, {expertsPerRank}}, ge::DT_INT32, ge::FORMAT_ND}},
            {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(experts)},
             {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ep)},
             {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2 * window)},
             {"max_recv_token_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(4096)},
             {"dispatch_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
             {"dispatch_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)},
             {"shared_expert_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ge::DT_UNDEFINED)},
             {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
             {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>("swiglu")},
             {"activation_params",
              Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>({std::numeric_limits<float>::max()})},
             {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
             {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
             {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
            {1, 1, 1, 1, expertsPerRank, expertsPerRank, expertsPerRank, expertsPerRank}, {1, 1}, &compileInfo,
            "Ascend910_93", 48, 196608);
    };

    for (const int64_t window : {compactOnlyWindow, smallWindow, largeWindow}) {
        SCOPED_TRACE(window);
        TilingInfo info;
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues({{"rankNum", ep}});
        const bool ok = ExecuteTiling(buildPara(window), info);
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
        ASSERT_TRUE(ok);
        ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
        const auto& layout = data->compactIndexLayout;
        EXPECT_EQ(data->useBatchedDispatch, 0U);
        EXPECT_EQ(data->permuteChunkTokens, window == largeWindow ? 2048U : 1024U);
        EXPECT_EQ(layout.chunkTokens, data->permuteChunkTokens);
        EXPECT_EQ(layout.indexStride, static_cast<uint32_t>(bs));
        EXPECT_EQ(layout.indexOffset, data->permuteChunkTokens * (hidden + 512));
        EXPECT_EQ(layout.aBytes, layout.indexOffset + experts * bs * static_cast<int64_t>(sizeof(int16_t)));
    }
}

TEST_F(MegaMoeArch22TilingTest, BatchedDispatchActivationSelection)
{
    struct ActivationCase {
        std::string activation;
        std::vector<float> params;
    };
    const float limit = std::numeric_limits<float>::max();
    for (const auto& activationCase : std::vector<ActivationCase>{
             {"swiglu", {limit}}, {"swiglustep", {limit}}, {"swigluoai", {limit, 1.702f, 1.0f}}, {"situglu", {1.0f}}}) {
        SCOPED_TRACE(activationCase.activation);
        TilingInfo info;
        ASSERT_TRUE(ExecuteW4A8Tiling(info, "Ascend910B", 2048, 512, 128, 2, 8, activationCase.activation,
                                      activationCase.params));
        ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        EXPECT_TRUE(reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get())->useBatchedDispatch);
    }
}

TEST_F(MegaMoeArch22TilingTest, BatchedDispatchCombineCommModeSelection)
{
    const std::vector<float> params{std::numeric_limits<float>::max()};
    TilingInfo offInfo;
    TilingInfo onInfo;
    EXPECT_FALSE(ExecuteW4A8Tiling(onInfo, "Ascend910B", 2048, 512, 128, 2, 8, "swiglu", params, 1));
    ASSERT_TRUE(ExecuteW4A8Tiling(offInfo, "Ascend910_93", 2560, 640, 64, 8, 10, "swiglu", params));
    ASSERT_TRUE(ExecuteW4A8Tiling(onInfo, "Ascend910_93", 2560, 640, 64, 8, 10, "swiglu", params, 1));
    ASSERT_EQ(onInfo.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
    ASSERT_EQ(offInfo.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
    const auto* offData = reinterpret_cast<const MegaMoeA2A3TilingData*>(offInfo.tilingData.get());
    const auto* onData = reinterpret_cast<const MegaMoeA2A3TilingData*>(onInfo.tilingData.get());
    EXPECT_TRUE(offData->useBatchedDispatch);
    EXPECT_TRUE(onData->useBatchedDispatch);
    EXPECT_EQ(offData->dedupOn, 0U);
    EXPECT_EQ(onData->dedupOn, 0U);
    EXPECT_EQ(onData->dedupOffsetD, 0);
    EXPECT_EQ(onData->dedupRowMetaSize, 0);
    EXPECT_EQ(onData->recvRoundBudget, offData->recvRoundBudget);
    EXPECT_EQ(onData->recvRoundsMax, offData->recvRoundsMax);

    // The selected batched kernel keeps Dedup off. The standard workspace budget
    // still includes the requested A3 communication-chunk Dedup layout: two rank
    // tables and row metadata, both scaled by A3_COMM_CHUNK.
    constexpr size_t dedupChunkTokens = static_cast<size_t>(MegaMoeConfig::A3_COMM_CHUNK);
    constexpr size_t rankTableBytes = 2U * 8U * dedupChunkTokens * sizeof(int32_t);
    constexpr size_t rowMetaBytes = dedupChunkTokens * 8U * 10U * 32U;
    ASSERT_EQ(offInfo.workspaceSizes.size(), 1U);
    ASSERT_EQ(onInfo.workspaceSizes.size(), 1U);
    EXPECT_EQ(offData->compactIndexLayout.indexBytes, sizeof(int32_t));
    EXPECT_EQ(offInfo.tilingKey, 29764U);
    EXPECT_EQ(onInfo.tilingKey, 1092U);
    EXPECT_EQ(onInfo.workspaceSizes[0], offInfo.workspaceSizes[0] + rankTableBytes + rowMetaBytes);
}

TEST_F(MegaMoeArch22TilingTest, A3W4A8CombineWindowAlignment)
{
    using MegaMoeConfig::A3W4A8CombineOffset;
    constexpr int64_t rows = 1023 * 10; // BS=1023，TopK=10。
    constexpr int64_t hidden = 2560;
    constexpr int64_t alignment = 512;
    constexpr int64_t scaleEnd = rows * (hidden + alignment + sizeof(float));
    constexpr int64_t outputBytes = rows * hidden * sizeof(int16_t);
    constexpr int64_t aligned = scaleEnd + 40; // Scale 末尾距离下一个 512 B 边界还有 40 B。
    constexpr int64_t tail = aligned + outputBytes;
    EXPECT_EQ(A3W4A8CombineOffset(scaleEnd, outputBytes, tail), aligned);
    EXPECT_EQ(A3W4A8CombineOffset(scaleEnd, outputBytes, tail - 1), scaleEnd);
    EXPECT_EQ(A3W4A8CombineOffset(scaleEnd, outputBytes, scaleEnd + outputBytes), scaleEnd);
    EXPECT_EQ(A3W4A8CombineOffset(aligned, outputBytes, tail + alignment), aligned);
}

TEST_F(MegaMoeArch22TilingTest, W4A8CompactIndexTilingKey)
{
    const std::vector<float> params{std::numeric_limits<float>::max()};
    for (const auto tokens : {50, 2560}) {
        TilingInfo info;
        ASSERT_TRUE(ExecuteW4A8Tiling(info, "Ascend910_93", 4096, 1024, 64, 8, 10, "swiglu", params, 0, tokens));
        ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
        EXPECT_EQ(data->compactIndexLayout.indexBytes, sizeof(int16_t));
        EXPECT_EQ(info.tilingKey, tokens == 50 ? 5188U : 13380U);
    }
}

TEST_F(MegaMoeArch22TilingTest, W4A8CompactIndexSlotWidthBoundary)
{
    QuantSharedExpertCaseConfig config;
    config.weightDtype = ge::DT_INT4;
    config.sharedCount = 0;
    config.provideSharedScales = false;
    config.hiddenSize = 2048;
    config.intermediate = 512;
    config.ep = 2;
    config.expertPerRank = 128;
    config.topk = 8;
    config.a3RecvBudget = 0;

    // The slot domain spans the whole batch, but the communication window holds only one 2K chunk.
    for (const int64_t tokens : {4096, 4097}) {
        SCOPED_TRACE(tokens);
        TilingInfo info;
        config.kBs = tokens;
        config.maxTokensPerRank = tokens;
        config.tilingInfo = &info;
        RunQuantSharedExpertCase(config);
        ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
        EXPECT_EQ(data->useBatchedDispatch, 1U);
        EXPECT_EQ(data->compactIndexLayout.indexStride, MegaMoeConfig::A3_COMM_CHUNK);
        EXPECT_EQ(data->compactIndexLayout.indexBytes, tokens == 4096 ? sizeof(int16_t) : sizeof(int32_t));
        EXPECT_EQ(info.tilingKey, tokens == 4096 ? 13380U : 29764U);
    }
}

TEST_F(MegaMoeArch22TilingTest, CompactIndexAutoRecvUsesActualTokens)
{
    QuantSharedExpertCaseConfig config;
    config.sharedCount = 0;
    config.provideSharedScales = false;
    config.kBs = 16;
    config.maxTokensPerRank = 2048;
    config.hiddenSize = 4096;
    config.intermediate = 1024;
    config.ep = 8;
    config.expertPerRank = 64;

    for (const auto dtype : {ge::DT_INT8, ge::DT_INT4}) {
        config.weightDtype = dtype;
        // TopK 2 走普通 Dispatch，TopK 10 走 Batched Dispatch。两者均按容量布局通信窗口。
        for (const int64_t topK : {2, 10}) {
            SCOPED_TRACE(testing::Message() << "weightDtype=" << dtype << " topK=" << topK);
            config.topk = topK;
            const int64_t rows = config.kBs * config.ep * topK;
            TilingInfo automatic;
            config.tilingInfo = &automatic;
            config.a3RecvBudget = 0;
            RunQuantSharedExpertCase(config);
            ASSERT_EQ(automatic.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
            const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(automatic.tilingData.get());
            EXPECT_EQ(data->useBatchedDispatch, topK == 10);
            EXPECT_EQ(data->maxRecvTokenNum, rows);
            EXPECT_EQ(data->recvRoundBudget, rows);
            EXPECT_EQ(automatic.tilingKey, 5188U); // 单轮预算小于窗口槽位数，按行写回。
            const auto& layout = data->compactIndexLayout;
            EXPECT_EQ(layout.chunkTokens, config.maxTokensPerRank);
            EXPECT_EQ(layout.indexStride, config.maxTokensPerRank);
            EXPECT_EQ(layout.indexBytes, sizeof(int16_t));

            TilingInfo explicitBudget;
            config.tilingInfo = &explicitBudget;
            config.a3RecvBudget = rows;
            RunQuantSharedExpertCase(config);
            ASSERT_EQ(explicitBudget.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
            const auto* ref = reinterpret_cast<const MegaMoeA2A3TilingData*>(explicitBudget.tilingData.get());
            EXPECT_EQ(layout.indexOffset, ref->compactIndexLayout.indexOffset);
            EXPECT_EQ(layout.aBytes, ref->compactIndexLayout.aBytes);
            ASSERT_EQ(automatic.workspaceSizes.size(), 1U);
            EXPECT_EQ(automatic.workspaceSizes, explicitBudget.workspaceSizes);
            EXPECT_EQ(automatic.tilingKey, explicitBudget.tilingKey);
        }
    }
}

TEST_F(MegaMoeArch22TilingTest, W8A8CompactIndexTilingKeyAndWorkspace)
{
    struct MegaMoeCompileInfo {};
    MegaMoeCompileInfo compileInfo;
    constexpr int64_t ep = 2;

    // 基线包含 10 MiB 保留区、512 KiB 标志区、3072 B 计数区及 387 行数据，每行 3588 B。
    constexpr int64_t baselineWindow = 12401676;
    // CompactIndex 窗口含固定区、A 区 200704 B、D 区 792576 B 和两个 512 B 就绪槽。
    constexpr int64_t compactIndexWindow = 12007424;
    // 扩大索引槽容量，使普通窗口在此场景下触发 Permute 回退。
    constexpr int64_t fallbackMaxTokens = 32768;
    constexpr uint64_t baselineKey = 1092;       // 1092：A3 W8A8 普通路由的 tiling key。
    constexpr uint64_t rowKey = 5188;            // 5188：CompactIndex 按行写回的 tiling key。
    constexpr uint64_t blockedKey = 13380;       // 13380：CompactIndex 分块写回的 tiling key。
    constexpr uint64_t int32KeyBit = 1ULL << 14; // 第 14 位选择 int32 通信索引。

    auto buildPara = [&](int64_t window, int64_t receiveBudget, int64_t bs = 129, int64_t topK = 3,
                         int64_t hidden = 1024, int64_t intermediate = 512, uint32_t expertsPerRank = 4,
                         int64_t maxTokensPerRank = 0, int64_t epSize = 2) {
        const int64_t experts = epSize * expertsPerRank;
        using Tensor = gert::TilingContextPara::TensorDescription;
        std::vector<Tensor> inputs{
            {{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{bs, hidden}, {bs, hidden}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{bs, topK}, {bs, topK}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{bs, topK}, {bs, topK}}, ge::DT_FLOAT, ge::FORMAT_ND},
        };
        inputs.insert(
            inputs.end(), expertsPerRank,
            Tensor{{{hidden, 2 * intermediate}, {hidden, 2 * intermediate}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ});
        inputs.insert(inputs.end(), expertsPerRank,
                      Tensor{{{intermediate, hidden}, {intermediate, hidden}}, ge::DT_INT8, ge::FORMAT_FRACTAL_NZ});
        inputs.insert(inputs.end(), expertsPerRank,
                      Tensor{{{2 * intermediate}, {2 * intermediate}}, ge::DT_UINT64, ge::FORMAT_ND});
        inputs.insert(inputs.end(), expertsPerRank, Tensor{{{hidden}, {hidden}}, ge::DT_UINT64, ge::FORMAT_ND});

        return gert::TilingContextPara(
            "MegaMoe", inputs,
            {{{{bs, hidden}, {bs, hidden}}, ge::DT_BF16, ge::FORMAT_ND},
             {{{expertsPerRank}, {expertsPerRank}}, ge::DT_INT32, ge::FORMAT_ND}},
            {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(experts)},
             {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(epSize)},
             {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2 * window)},
             {"max_recv_token_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(receiveBudget)},
             {"dispatch_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
             {"dispatch_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)},
             {"shared_expert_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ge::DT_UNDEFINED)},
             {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
             {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(maxTokensPerRank)},
             {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>("swiglu")},
             {"activation_params",
              Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>({std::numeric_limits<float>::max()})},
             {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
             {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
             {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
             {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
            {1, 1, 1, 1, expertsPerRank, expertsPerRank, expertsPerRank, expertsPerRank}, {1, 1}, &compileInfo,
            "Ascend910_93", 48, 196608);
    };

    struct LayoutCase {
        int64_t budget;
        uint64_t tilingKey;
        size_t workspaceIncrement;
    };
    // 小预算由 Permute 工作区覆盖，大预算另留对齐余量和每个接收行的返回索引。
    const LayoutCase cases[] = {{64, rowKey, 0},
                                {6144, blockedKey, 1024 + 6144 * sizeof(int32_t)}}; // 1024：2 个 512 B 对齐块。
    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues({{"rankNum", ep}});
    for (const auto& testCase : cases) {
        SCOPED_TRACE(testing::Message() << "receive budget=" << testCase.budget);
        TilingInfo fallback;
        TilingInfo compactIndex;
        ASSERT_TRUE(ExecuteTiling(buildPara(baselineWindow, testCase.budget, 129, 3, 1024, 512, 4, fallbackMaxTokens),
                                  fallback));
        ASSERT_TRUE(ExecuteTiling(buildPara(compactIndexWindow, testCase.budget), compactIndex));
        EXPECT_EQ(fallback.tilingKey, baselineKey);
        EXPECT_EQ(compactIndex.tilingKey, testCase.tilingKey);
        ASSERT_EQ(compactIndex.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(compactIndex.tilingData.get());
        // 2K + CompactIndex 能装下时必须保留 2K，不能仅因基础 2K 窗口不足就回退 1K。
        EXPECT_EQ(data->permuteChunkTokens, static_cast<uint32_t>(MegaMoeConfig::DEFAULT_PERMUTE_CHUNK_TOKENS));
        EXPECT_EQ(data->numMaxTokensPerRank, 129U);
        EXPECT_EQ(data->compactIndexLayout.indexStride * data->compactIndexLayout.indexBytes, 288U);
        ASSERT_EQ(fallback.workspaceSizes.size(), 1U);
        ASSERT_EQ(compactIndex.workspaceSizes.size(), 1U);
        EXPECT_EQ(compactIndex.workspaceSizes[0], fallback.workspaceSizes[0] + testCase.workspaceIncrement);
    }
    constexpr int64_t tokens = 512;
    constexpr int64_t topK = 8;
    constexpr int64_t hidden = 2048;
    constexpr uint32_t expertsPerRank = 128;
    constexpr int64_t fixedWindow = 10 * 1024 * 1024 + 512 * 1024 + 3072;
    constexpr int64_t window = fixedWindow + tokens * (hidden + 512) + ep * expertsPerRank * tokens * sizeof(int16_t) +
                               tokens * topK * hidden * sizeof(int16_t) + ep * 512;
    for (const int64_t intermediate : {512, 1024}) {
        const bool batched = intermediate == 512;
        TilingInfo extra;
        ASSERT_TRUE(
            ExecuteTiling(buildPara(window, tokens * topK, tokens, topK, hidden, intermediate, expertsPerRank), extra));
        EXPECT_EQ(extra.tilingKey, blockedKey);
        ASSERT_EQ(extra.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
        const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(extra.tilingData.get());
        EXPECT_EQ(data->useBatchedDispatch, batched);
    }

    // Distinct local shapes share the capacity-based layout and the same non-batched fallback decision.
    constexpr int64_t largeWindow = 512 * 1024 * 1024;
    for (const int64_t localTokens : {512, 513}) {
        TilingInfo fallback;
        ASSERT_TRUE(
            ExecuteTiling(buildPara(largeWindow, 0, localTokens, topK, hidden, 1024, expertsPerRank, 513), fallback));
        EXPECT_EQ(fallback.tilingKey, baselineKey);
    }

    struct IndexWidthCase {
        int64_t capacity;
        uint32_t indexBytes;
        uint32_t slotBytes;
        uint64_t widthKeyBit;
    };
    // The slot width uses the domain token limit, but each window holds only one 2K batch.
    constexpr uint32_t compactBatchTokens = 2048;
    constexpr int64_t payloadBytes = compactBatchTokens * (hidden + 512);
    constexpr int64_t rowIndexBytes = compactBatchTokens * topK * sizeof(int32_t);
    const IndexWidthCase indexCases[] = {{4096, sizeof(int16_t), 4096, 0}, {4097, sizeof(int32_t), 8192, int32KeyBit}};
    for (const auto& width : indexCases) {
        for (const int64_t localTokens : {width.capacity - 1, width.capacity}) {
            for (const int64_t receiveBudget : {0, 64}) {
                SCOPED_TRACE(testing::Message() << "capacity=" << width.capacity << " local tokens=" << localTokens
                                                << " receive budget=" << receiveBudget);
                TilingInfo compactIndex;
                ASSERT_TRUE(ExecuteTiling(buildPara(largeWindow, receiveBudget, localTokens, topK, hidden, 512,
                                                    expertsPerRank, width.capacity),
                                          compactIndex));
                ASSERT_EQ(compactIndex.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
                const auto* data = reinterpret_cast<const MegaMoeA2A3TilingData*>(compactIndex.tilingData.get());
                const auto& layout = data->compactIndexLayout;
                EXPECT_EQ(compactIndex.tilingKey, (receiveBudget == 0 ? blockedKey : rowKey) | width.widthKeyBit);
                EXPECT_EQ(data->numMaxTokensPerRank, width.capacity);
                EXPECT_EQ(layout.chunkTokens, compactBatchTokens);
                EXPECT_EQ(layout.indexOffset, payloadBytes);
                EXPECT_EQ(layout.indexBytes, width.indexBytes);
                EXPECT_EQ(layout.indexStride * layout.indexBytes, width.slotBytes);
                EXPECT_EQ(layout.aBytes, payloadBytes + ep * expertsPerRank * width.slotBytes + rowIndexBytes);
            }
        }
    }

    for (const int64_t epSize : {32, 64}) {
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues({{"rankNum", epSize}});
        TilingInfo fallback;
        ASSERT_TRUE(ExecuteTiling(buildPara(largeWindow, 6144, 129, 3, 1024, 512, 4, 129, epSize), fallback));
        EXPECT_EQ(fallback.tilingKey, baselineKey);
    }
    Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues({{"rankNum", ep}});
    TilingInfo tooSmall;
    EXPECT_FALSE(ExecuteTiling(buildPara(compactIndexWindow - 1, cases[0].budget), tooSmall)); // 减 1：少 1 B。
}

TEST_F(MegaMoeArch22TilingTest, W8A8CompactIndexAndFallbackWithSharedExperts)
{
    constexpr int64_t bs = 129;
    constexpr int64_t hidden = 1024;
    constexpr int64_t intermediate = 512;
    constexpr int64_t baselineWindow = 12401676;     // 普通 Permute 的最小单窗口容量。
    constexpr int64_t compactIndexWindow = 12007424; // 默认 token 上限下 CompactIndex 的最小单窗口容量。
    constexpr int64_t fallbackMaxTokens = 32768;     // 扩大索引槽以触发普通 Permute 回退。
    constexpr uint64_t systemBytes = 16U * 1024U * 1024U;
    const auto align512 = [](uint64_t bytes) { return (bytes + 511U) / 512U * 512U; };
    struct LayoutCase {
        int64_t window;
        int64_t maxTokensPerRank;
        int64_t budget;
        uint64_t tilingKey;
    };
    // The shared workspace offset is derived from the tiling data below, so the
    // cases do not need to encode the current permute chunk length.
    const LayoutCase layouts[] = {
        {baselineWindow, fallbackMaxTokens, 64, 1092},
        {compactIndexWindow, 0, 64, 5188},
        {baselineWindow, fallbackMaxTokens, 6144, 1092},
        {compactIndexWindow, 0, 6144, 13380},
    };
    for (const auto& layout : layouts) {
        for (uint32_t sharedCount : {1U, 2U}) {
            for (bool mixedDown : {false, true}) {
                SCOPED_TRACE(testing::Message() << "key=" << layout.tilingKey << " budget=" << layout.budget
                                                << " shared=" << sharedCount << " mixedDown=" << mixedDown);
                TilingInfo info;
                RunQuantSharedExpertCase(ge::DT_INT8, true, false, ge::GRAPH_SUCCESS, 2 * intermediate, hidden,
                                         mixedDown, false, false, ge::FORMAT_FRACTAL_NZ, "Ascend910_93", bs, true,
                                         hidden, intermediate, 3, 2, 4, sharedCount, ge::DT_INT8, intermediate,
                                         mixedDown, false, 0, ge::DT_BF16, &info, 2 * layout.window, layout.budget,
                                         layout.maxTokensPerRank);
                ASSERT_EQ(info.tilingDataSize, sizeof(MegaMoeTilingDataQuant));
                ASSERT_NE(info.tilingData.get(), nullptr);
                ASSERT_EQ(info.workspaceSizes.size(), 1U);
                const auto& common = reinterpret_cast<const MegaMoeTilingDataQuant*>(info.tilingData.get())->common;
                EXPECT_EQ(info.tilingKey, layout.tilingKey);
                EXPECT_EQ(common.recvRoundBudget, layout.budget);
                EXPECT_EQ(common.sharedExpertNum, sharedCount);
                EXPECT_EQ(common.sharedGmm2Bf16, mixedDown ? 1U : 0U);
                EXPECT_EQ(common.dedupOn, 0U);
                EXPECT_EQ(common.aivNum, 24U);
                EXPECT_EQ(common.sharedWorkspaceOffset % 512U, 0U);
                const uint64_t sharedRows = bs * sharedCount;
                const uint64_t cBytes = align512(sharedRows * hidden * (mixedDown ? sizeof(int16_t) : sizeof(int32_t)));
                const uint64_t activationBytes =
                    align512(sharedRows * intermediate * (mixedDown ? sizeof(int16_t) : sizeof(int8_t)));
                const uint64_t sharedBytes = cBytes + activationBytes + align512(bs * hidden) +
                                             align512(bs * sizeof(float)) + align512(sharedRows * sizeof(float)) +
                                             align512(sharedRows * hidden * sizeof(int16_t));
                EXPECT_EQ(info.workspaceSizes[0], systemBytes + common.sharedWorkspaceOffset + sharedBytes);
            }
        }
    }
}

static bool ExecuteBf16WeightCase(TilingInfo& info, const char* socVersion, const QuantCaseTensors& inputs,
                                  uint32_t expertsPerRank)
{
    struct MegaMoeCompileInfo {};
    MegaMoeCompileInfo compileInfo;
    constexpr int64_t bs = 32;
    constexpr int64_t hidden = 7168;
    constexpr int64_t ep = 8;
    constexpr uint64_t ubSize = 196608;
    const uint64_t coreNum = std::string(socVersion) == "Ascend910B" ? 20U : 24U;
    const int64_t maxRecvTokens = std::string(socVersion) == "Ascend910B" ? 0 : 64;

    gert::TilingContextPara tilingContextPara(
        "MegaMoe", inputs,
        {
            {{{bs, hidden}, {bs, hidden}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{expertsPerRank}, {expertsPerRank}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {{"moe_expert_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(expertsPerRank * ep)},
         {"ep_world_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(ep)},
         {"ccl_buffer_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2LL * 1024 * 1024 * 1024)},
         {"max_recv_token_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(maxRecvTokens)},
         {"dispatch_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"dispatch_quant_out_dtype",
          Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
         {"shared_expert_quant_out_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(-1)},
         {"combine_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"comm_alg", Ops::Transformer::AnyValue::CreateFrom<std::string>("")},
         {"num_max_tokens_per_rank", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"activation", Ops::Transformer::AnyValue::CreateFrom<std::string>("swiglu")},
         {"activation_params", Ops::Transformer::AnyValue::CreateFrom<std::vector<float>>({})},
         {"activation_quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
         {"transpose_weight1", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"transpose_weight2", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
         {"weight1_interleave", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}},
        {1, 1, 1, 1, expertsPerRank, expertsPerRank, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1}, {1, 1}, &compileInfo,
        socVersion, coreNum, ubSize);

    auto& topology = Mc2Hcom::MC2HcomTopologyMocker::GetInstance();
    topology.SetValues({{"rankNum", ep}});
    const bool success = ExecuteTiling(tilingContextPara, info);
    topology.Reset();
    return success;
}

static bool ExecuteBf16Weight1ShapeCase(TilingInfo& info, const char* socVersion,
                                        const std::vector<int64_t>& weight1Cols, int64_t weight2Dim0)
{
    constexpr int64_t hidden = 7168;
    const uint32_t expertsPerRank = static_cast<uint32_t>(weight1Cols.size());
    auto inputs = BuildBf16Inputs(32, hidden, weight2Dim0, expertsPerRank);
    for (uint32_t i = 0; i < expertsPerRank; ++i) {
        inputs[4U + i] = {{{hidden, weight1Cols[i]}, {hidden, weight1Cols[i]}}, ge::DT_BF16, ge::FORMAT_ND};
    }
    return ExecuteBf16WeightCase(info, socVersion, inputs, expertsPerRank);
}

TEST_F(MegaMoeArch22TilingTest, Weight1ColumnWidthValidationRejectsOddAndInvalidWidths)
{
    constexpr uint32_t expertsPerRank = 8U;
    for (const char* socVersion : {"Ascend910B", "Ascend910_93"}) {
        SCOPED_TRACE(socVersion);
        // 768 is aligned to 256 but not 512. Also exercise both inclusive bounds.
        for (uint32_t n : {512U, 768U, 6144U, 8192U}) {
            SCOPED_TRACE(n);
            TilingInfo info;
            ASSERT_TRUE(ExecuteBf16Weight1ShapeCase(info, socVersion, std::vector<int64_t>(expertsPerRank, n), n / 2));
            ASSERT_GE(info.tilingDataSize, sizeof(MegaMoeA2A3TilingData));
            ASSERT_NE(info.tilingData.get(), nullptr);
            const auto* common = reinterpret_cast<const MegaMoeA2A3TilingData*>(info.tilingData.get());
            EXPECT_EQ(common->N, n);
        }

        TilingInfo info;
        // Odd column width whose integer half (3072) still satisfies 128 alignment must be rejected.
        EXPECT_FALSE(ExecuteBf16Weight1ShapeCase(info, socVersion, std::vector<int64_t>(expertsPerRank, 6145), 3072));
        EXPECT_FALSE(ExecuteBf16Weight1ShapeCase(info, socVersion, std::vector<int64_t>(expertsPerRank, 6147), 3073));
        // Out-of-range or non-256-aligned column widths must be rejected.
        EXPECT_FALSE(ExecuteBf16Weight1ShapeCase(info, socVersion, std::vector<int64_t>(expertsPerRank, 256), 128));
        EXPECT_FALSE(ExecuteBf16Weight1ShapeCase(info, socVersion, std::vector<int64_t>(expertsPerRank, 8448), 4224));
        EXPECT_FALSE(ExecuteBf16Weight1ShapeCase(info, socVersion, std::vector<int64_t>(expertsPerRank, 640), 320));
    }
}

TEST_F(MegaMoeArch22TilingTest, Weight1PerExpertColumnWidthConsistencyValidation)
{
    constexpr uint32_t expertsPerRank = 8U;
    for (const char* socVersion : {"Ascend910B", "Ascend910_93"}) {
        SCOPED_TRACE(socVersion);
        TilingInfo info;
        std::vector<int64_t> consistentCols(expertsPerRank, 6144);
        EXPECT_TRUE(ExecuteBf16Weight1ShapeCase(info, socVersion, consistentCols, 3072));

        std::vector<int64_t> narrowerCols = consistentCols;
        narrowerCols[1] = 4096;
        EXPECT_FALSE(ExecuteBf16Weight1ShapeCase(info, socVersion, narrowerCols, 3072));

        std::vector<int64_t> widerCols = consistentCols;
        widerCols[1] = 8192;
        EXPECT_FALSE(ExecuteBf16Weight1ShapeCase(info, socVersion, widerCols, 3072));
    }
}

TEST_F(MegaMoeArch22TilingTest, RoutedWeightsRejectInconsistentExpertDescriptors)
{
    constexpr uint32_t expertsPerRank = 8U;
    constexpr uint32_t w1Index = 4U;
    constexpr uint32_t w2Index = w1Index + expertsPerRank;
    const auto inputs = BuildBf16Inputs(32, 7168, 3072, expertsPerRank);
    for (const char* socVersion : {"Ascend910B", "Ascend910_93"}) {
        SCOPED_TRACE(socVersion);
        TilingInfo info;
        ASSERT_TRUE(ExecuteBf16WeightCase(info, socVersion, inputs, expertsPerRank));
        const auto checkFailure = [&](const QuantCaseTensors& invalid, const char* code, const char* name) {
            (void)ErrorManager::GetInstance().GetRawErrorMessages();
            EXPECT_FALSE(ExecuteBf16WeightCase(info, socVersion, invalid, expertsPerRank));
            CheckFormalReport(ErrorManager::GetInstance().GetRawErrorMessages(), code, {{"param_name", name}});
        };
        for (uint32_t index : {w1Index, w2Index}) {
            const char* name = index == w1Index ? "weight1[1]" : "weight2[1]";
            SCOPED_TRACE(name);
            auto mixedDtype = inputs;
            mixedDtype[index + 1].dtype_ = ge::DT_FLOAT16;
            checkFailure(mixedDtype, "EZ0020", name);
            auto mixedFormat = inputs;
            mixedFormat[index + 1].format_ = ge::FORMAT_FRACTAL_NZ;
            checkFailure(mixedFormat, "EZ0017", name);
        }
        // 2048 is legal in isolation, but the actual W2 rows must equal W1 columns / 2.
        auto wrongRows = inputs;
        wrongRows[w2Index + 1] = {{{2048, 7168}, {2048, 7168}}, ge::DT_BF16, ge::FORMAT_ND};
        checkFailure(wrongRows, "EZ0009", "weight2[1]");
    }
}

} // namespace MegaMoeUT
