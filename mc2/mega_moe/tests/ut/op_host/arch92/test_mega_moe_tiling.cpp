/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "common/include/op_host/op_const_def_transformer.h"
#include "../../../../op_host/op_tiling/mega_moe_tiling_host.h"
#include "../../../../op_kernel/arch35_92/mega_moe_tiling.h"
#include "mc2_tiling_case_executor.h"

namespace {
using MegaMoeImpl::StorageFormat;
using Ops::Transformer::AnyValue;
using Ops::Transformer::DT_HIFLOAT4;
using Ops::Transformer::DT_HIFLOAT4_SCALE;

constexpr optiling::MegaMoeConfig CONFIG{};

struct ExpertQuant {
    ge::DataType input;
    ge::DataType weight;
    int64_t activation;
};

constexpr ExpertQuant A4W4_HIF4{DT_HIFLOAT4, DT_HIFLOAT4, 1};
constexpr ExpertQuant A4W4_MXFP8{DT_HIFLOAT4, DT_HIFLOAT4, 0};
constexpr ExpertQuant A8W4{ge::DT_FLOAT8_E4M3FN, DT_HIFLOAT4, 0};
constexpr ExpertQuant A8W8{ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, 0};

class MegaMoeArch92TilingTest : public testing::Test {
protected:
    void SetUp() override
    {
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues({{"rankNum", 4}});
    }

    void TearDown() override
    {
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
    }
};

static gert::TilingContextPara MakeContext(ExpertQuant moe,
                                           ExpertQuant shared = {ge::DT_UNDEFINED, ge::DT_UNDEFINED, 0})
{
    static struct MegaMoeCompileInfo {
    } compileInfo;
    using Tensor = gert::TilingContextPara::TensorDescription;
    std::vector<Tensor> inputs{
        {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{128, 4096}, {128, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
        {{{128, 8}, {128, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{128, 8}, {128, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    const auto appendExpert = [&inputs](ExpertQuant expert, int64_t count) {
        const auto scale = expert.weight == DT_HIFLOAT4 ? DT_HIFLOAT4_SCALE : ge::DT_FLOAT8_E8M0;
        const int64_t pack = expert.weight == DT_HIFLOAT4 ? 1 : 2;
        if (expert.weight == ge::DT_UNDEFINED) {
            inputs.insert(inputs.end(), 2, Tensor{{}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND});
            inputs.insert(inputs.end(), 2, Tensor{{}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND});
        } else {
            inputs.push_back({{{count, 2048, 4096}, {count, 2048, 4096}}, expert.weight, ge::FORMAT_FRACTAL_NZ});
            inputs.push_back({{{count, 4096, 1024}, {count, 4096, 1024}}, expert.weight, ge::FORMAT_FRACTAL_NZ});
            inputs.push_back({{{count, 2048, 64, pack}, {count, 2048, 64, pack}}, scale, ge::FORMAT_ND});
            inputs.push_back({{{count, 4096, 16, pack}, {count, 4096, 16, pack}}, scale, ge::FORMAT_ND});
        }
        inputs.insert(inputs.end(), 2, Tensor{{}, ge::DT_FLOAT, ge::FORMAT_ND});
    };
    appendExpert(moe, 4);
    inputs.push_back({{}, ge::DT_INT8, ge::FORMAT_ND});
    inputs.push_back({{}, ge::DT_FLOAT, ge::FORMAT_ND});
    appendExpert(shared, 1);
    return gert::TilingContextPara(
        "MegaMoeArch92UT", inputs,
        {
            {{{128, 4096}, {128, 4096}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {"moe_expert_num", AnyValue::CreateFrom<int64_t>(16)},
            {"ep_world_size", AnyValue::CreateFrom<int64_t>(4)},
            {"ccl_buffer_size", AnyValue::CreateFrom<int64_t>(1024LL * 1024 * 1024)},
            {"max_recv_token_num", AnyValue::CreateFrom<int64_t>(0)},
            {"dispatch_quant_mode", AnyValue::CreateFrom<int64_t>(4)},
            {"dispatch_quant_out_dtype", AnyValue::CreateFrom<int64_t>(moe.input)},
            {"shared_expert_quant_out_dtype", AnyValue::CreateFrom<int64_t>(shared.input)},
            {"combine_quant_mode", AnyValue::CreateFrom<int64_t>(0)},
            {"comm_alg", AnyValue::CreateFrom<std::string>("")},
            {"num_max_tokens_per_rank", AnyValue::CreateFrom<int64_t>(0)},
            {"activation", AnyValue::CreateFrom<std::string>("swiglu")},
            {"activation_params", AnyValue::CreateFrom<std::vector<float>>({std::numeric_limits<float>::max()})},
            {"activation_quant_type", AnyValue::CreateFrom<int64_t>(moe.activation)},
            {"transpose_weight1", AnyValue::CreateFrom<bool>(false)},
            {"transpose_weight2", AnyValue::CreateFrom<bool>(false)},
            {"weight1_interleave", AnyValue::CreateFrom<int64_t>(0)},
            {"topo_type", AnyValue::CreateFrom<int64_t>(0)},
            {"rank_num_per_server", AnyValue::CreateFrom<int64_t>(2)},
            {"topk_weights_type", AnyValue::CreateFrom<int64_t>(0)},
            {"combine_comm_mode", AnyValue::CreateFrom<int64_t>(0)},
            {"shared_activation_quant_type", AnyValue::CreateFrom<int64_t>(shared.activation)},
        },
        &compileInfo, "Ascend960DT", 64, 385024, 4096,
        R"({"hardware_info": {
            "CORE_NUM": 64, "cube_core_cnt": 64, "vector_core_cnt": 64,
            "UB_SIZE": 385024, "L1_SIZE": 524288, "L0A_SIZE": 65536,
            "L0B_SIZE": 65536, "L0C_SIZE": 131072, "BT_SIZE": 0,
            "L2_SIZE": 33554432, "VECTOR_REG_WIDTH": 256, "load3d_constraints": "1"}})");
}

static void SetPreQuantizedX(gert::TilingContextPara& para)
{
    para.attrs_[CONFIG.attrDispatchQuantModeIndex].attr_ = AnyValue::CreateFrom<int64_t>(0);
    para.inputTensorDesc_[CONFIG.xIndex].dtype_ = DT_HIFLOAT4;
    para.inputTensorDesc_[CONFIG.scalesIndex] = {{{128, 64}, {128, 64}}, DT_HIFLOAT4_SCALE, ge::FORMAT_ND};
}

TEST_F(MegaMoeArch92TilingTest, IndependentActivationTypesShareTilingKey)
{
    TilingInfo first;
    TilingInfo second;
    auto para = MakeContext(A4W4_HIF4, A4W4_MXFP8);
    SetPreQuantizedX(para);
    ASSERT_TRUE(ExecuteTiling(para, first));
    para = MakeContext(A4W4_MXFP8, A4W4_HIF4);
    SetPreQuantizedX(para);
    ASSERT_TRUE(ExecuteTiling(para, second));
    EXPECT_EQ(first.tilingKey, second.tilingKey);
    for (const auto* info : {&first, &second}) {
        MegaMoeTilingData data{};
        ASSERT_GE(info->tilingDataSize, sizeof(data));
        std::memcpy(&data, info->tilingData.get(), sizeof(data));
        EXPECT_FALSE(data.compute.sharedInputIndependent);
        EXPECT_EQ(data.comm.dispatchStorage.format, StorageFormat::HIF4);
        EXPECT_EQ(data.compute.sharedInputStorage.format, StorageFormat::HIF4);
        EXPECT_GT(data.preQuantTileTokens, 0U);
        EXPECT_EQ(data.compute.activationOutputStorage.format,
                  info == &first ? StorageFormat::HIF4 : StorageFormat::MXFP8);
        EXPECT_EQ(data.compute.sharedActivationStorage.format,
                  info == &first ? StorageFormat::MXFP8 : StorageFormat::HIF4);
    }
}

TEST_F(MegaMoeArch92TilingTest, InternalQuantWithDifferentExpertInputs)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakeContext(A8W4, A4W4_HIF4), info));
    MegaMoeTilingData data{};
    ASSERT_GE(info.tilingDataSize, sizeof(data));
    std::memcpy(&data, info.tilingData.get(), sizeof(data));
    EXPECT_TRUE(data.compute.sharedInputIndependent);
    EXPECT_EQ(data.compute.dispatchInputStorage.format, StorageFormat::MXFP8);
    EXPECT_EQ(data.compute.activationOutputStorage.format, StorageFormat::MXFP8);
    EXPECT_EQ(data.compute.sharedInputStorage.format, StorageFormat::HIF4);
    EXPECT_EQ(data.compute.sharedActivationStorage.format, StorageFormat::HIF4);
}

TEST_F(MegaMoeArch92TilingTest, NdWeightRequiresHif4InputForEachGmm)
{
    TilingInfo info;
    auto para = MakeContext(A4W4_HIF4);
    para.inputTensorDesc_[CONFIG.weight1Index].format_ = ge::FORMAT_ND;
    para.inputTensorDesc_[CONFIG.weight2Index].format_ = ge::FORMAT_ND;
    ASSERT_TRUE(ExecuteTiling(para, info));
    para.attrs_[CONFIG.attrActivationQuantTypeIndex].attr_ = AnyValue::CreateFrom<int64_t>(0);
    EXPECT_FALSE(ExecuteTiling(para, info));
    para.inputTensorDesc_[CONFIG.weight2Index].format_ = ge::FORMAT_FRACTAL_NZ;
    EXPECT_TRUE(ExecuteTiling(para, info));
}

TEST_F(MegaMoeArch92TilingTest, RejectsWrongPreQuantizedScale)
{
    auto para = MakeContext(A4W4_HIF4);
    SetPreQuantizedX(para);
    TilingInfo info;
    para.inputTensorDesc_[CONFIG.scalesIndex].dtype_ = ge::DT_FLOAT8_E8M0;
    EXPECT_FALSE(ExecuteTiling(para, info));
    para.inputTensorDesc_[CONFIG.scalesIndex] = {{{128, 128}, {128, 128}}, DT_HIFLOAT4_SCALE, ge::FORMAT_ND};
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(MegaMoeArch92TilingTest, RejectsMixedFourBitWeights)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakeContext(A4W4_HIF4, A8W8), info));
    const ExpertQuant mx4{ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT4_E2M1, 0};
    EXPECT_FALSE(ExecuteTiling(MakeContext(A4W4_HIF4, mx4), info));
    EXPECT_FALSE(ExecuteTiling(MakeContext(mx4, A4W4_HIF4), info));
}

TEST_F(MegaMoeArch92TilingTest, RejectsUnsupportedActivationTypes)
{
    TilingInfo info;
    auto para = MakeContext(A8W4);
    para.attrs_[CONFIG.attrActivationQuantTypeIndex].attr_ = AnyValue::CreateFrom<int64_t>(1);
    EXPECT_FALSE(ExecuteTiling(para, info));
    para = MakeContext(A4W4_HIF4);
    para.attrs_[CONFIG.attrActivationQuantTypeIndex].attr_ = AnyValue::CreateFrom<int64_t>(2);
    EXPECT_FALSE(ExecuteTiling(para, info));
    para = MakeContext(A4W4_HIF4);
    para.attrs_[CONFIG.attrSharedActivationQuantTypeIndex].attr_ = AnyValue::CreateFrom<int64_t>(1);
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(MegaMoeArch92TilingTest, MxExpertsRetainDefaultActivationOnMteAndUrma)
{
    TilingInfo info;
    auto para = MakeContext(A8W8);
    ASSERT_TRUE(ExecuteTiling(para, info));
    para.attrs_[CONFIG.attrNumMaxTokensPerRankIndex].attr_ = AnyValue::CreateFrom<int64_t>(128);
    para.attrs_[CONFIG.attrTopoTypeIndex].attr_ = AnyValue::CreateFrom<int64_t>(MegaMoeImpl::TOPO_TYPE_URMA);
    ASSERT_TRUE(ExecuteTiling(para, info));
    para.attrs_[CONFIG.attrActivationQuantTypeIndex].attr_ = AnyValue::CreateFrom<int64_t>(1);
    EXPECT_FALSE(ExecuteTiling(para, info));
}
} // namespace
