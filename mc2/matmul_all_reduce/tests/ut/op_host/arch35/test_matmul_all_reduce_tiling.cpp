/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include <cstring>
#include <string_view>
#include <gtest/gtest.h>
#include "../matmul_all_reduce_host_ut_param.h"
#include "../../../../op_kernel/arch35/matmul_all_reduce_tiling_struct_ar35.h"
#include "hccl/hccl_types.h"
#include "mc2_tiling_case_executor.h"
#include "mc2_hcom_topo_info.h"
#include "op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"

// 960dt 拟合实现由 agmm op_host/test_mc2_formulaic_common_symbols_tiling.cpp 统一编入。
#include "../../../../../common/op_host/op_tiling/hccl_performance.h"
#include "../../../../../common/matmul/op_host/op_tiling/hccl_performance_arch35.h"

namespace MatmulAllReduceUT {

namespace {

constexpr uint64_t SKIP_TILING_KEY_VALIDATION = UINT64_MAX;

struct MatmulAllReduceCompileInfo {
} g_arch35ExtraTestCompileInfo;

gert::TilingContextPara::TensorDescription MakeArch35TensorDesc(const std::string& shapeStr, ge::DataType dtype)
{
    if (shapeStr.empty()) {
        return TD_DEFAULT;
    }
    return gert::TilingContextPara::TensorDescription(GetStorageShape(shapeStr), dtype, ge::FORMAT_ND);
}

std::vector<gert::TilingContextPara::OpAttr> MakeArch35DefaultAttrs(bool isTransB = false, int64_t groupSize = 0)
{
    return {{"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
            {"reduce_op", Ops::Transformer::AnyValue::CreateFrom<std::string>("sum")},
            {"is_trans_a", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"is_trans_b", Ops::Transformer::AnyValue::CreateFrom<bool>(isTransB)},
            {"comm_turn", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"antiquant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(groupSize)},
            {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
            {"comm_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"comm_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")}};
}

void RunArch35MatmulAllReduceTilingCase(const gert::TilingContextPara& tilingContextPara, uint64_t ranksize,
                                        ge::graphStatus expectResult = ge::GRAPH_SUCCESS)
{
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", ranksize}};
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, expectResult, SKIP_TILING_KEY_VALIDATION, "", {}, 0,
                       false);
}

class EnvVarGuard {
public:
    EnvVarGuard(const char* key, const char* value)
        : key_(key)
    {
        const char* old = getenv(key_);
        if (old != nullptr) {
            hadOld_ = true;
            old_ = old;
        }
        setenv(key_, value, 1);
    }
    ~EnvVarGuard()
    {
        if (hadOld_) {
            setenv(key_, old_.c_str(), 1);
        } else {
            unsetenv(key_);
        }
    }

private:
    const char* key_;
    bool hadOld_{false};
    std::string old_;
};

void ExpectCcuCommTiling(const Mc2CcTiling& commTiling, HcclCMDType expectedOpType)
{
    // Mc2CcTiling stores the HCCL configuration in an opaque byte buffer.
    static_assert(sizeof(Mc2Tiling::MC2HcommCfg) <= sizeof(Mc2CcTiling));
    Mc2Tiling::MC2HcommCfg config{};
    std::memcpy(&config, &commTiling, sizeof(config));
    EXPECT_EQ(config.opType, static_cast<uint32_t>(expectedOpType));

    const std::string_view algConfig(config.algConfig, sizeof(config.algConfig));
    EXPECT_EQ(algConfig.substr(0, algConfig.find('\0')), "sole[mesh]");
}

} // namespace

class MatmulAllReduceArch35TilingTest : public testing::TestWithParam<MatmulAllReduceTilingUtParam> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MatmulAllReduceArch35TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MatmulAllReduceArch35TilingTest TearDown" << std::endl;
    }
};

TEST_P(MatmulAllReduceArch35TilingTest, param)
{
    auto param = GetParam();
    struct MatmulAllReduceCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MatmulAllReduce",
        {param.x1, param.x2, param.bias, param.x3, param.antiquant_scale, param.antiquant_offset, param.dequant_scale,
         param.pertoken_scale, param.comm_quant_scale_1, param.comm_quant_scale_2},
        {param.y},
        {{"group", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.group)},
         {"reduce_op", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.reduce_op)},
         {"is_trans_a", Ops::Transformer::AnyValue::CreateFrom<bool>(param.is_trans_a)},
         {"is_trans_b", Ops::Transformer::AnyValue::CreateFrom<bool>(param.is_trans_b)},
         {"comm_turn", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.comm_turn)},
         {"antiquant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.antiquant_group_size)},
         {"group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.group_size)},
         {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.y_dtype)},
         {"comm_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.comm_quant_mode)},
         {"comm_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.comm_mode)}},
        param.inputInstance, param.outputInstance, &compileInfo, param.soc, param.coreNum, param.ubsize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", param.ranksize}};
    if (param.case_name.find("A6Ccu_") == 0) {
        const bool clos = param.case_name.find("_clos") != std::string::npos;
        const bool mixed = param.case_name.find("_mixed") != std::string::npos;
        const bool fullmeshExtra = param.case_name.find("_fullmesh_extra") != std::string::npos;
        hcomTopologyMockValues.emplace_back(
            "l0InstTypeSet", clos ? 1ULL << COMM_TOPO_CLOS :
                                    (mixed || fullmeshExtra ? (1ULL << COMM_TOPO_1DMESH) | (1ULL << COMM_TOPO_CLOS) :
                                                              1ULL << COMM_TOPO_1DMESH));
        hcomTopologyMockValues.emplace_back(
            "l0CoverTypeSet", clos || mixed ? 1ULL << COMM_TOPO_CLOS :
                                              (fullmeshExtra ? (1ULL << COMM_TOPO_1DMESH) | (1ULL << COMM_TOPO_CLOS) :
                                                               1ULL << COMM_TOPO_1DMESH));
        hcomTopologyMockValues.emplace_back("level0Topo", static_cast<uint64_t>(Mc2Hcom::Mc2Level0Topo::MESH_1D));
        hcomTopologyMockValues.emplace_back("topoLevelNums",
                                            param.case_name.find("_multilevel") != std::string::npos ? 2U : 1U);
        hcomTopologyMockValues.emplace_back(
            "getTopoInfoRet", param.case_name.find("_queryfail") != std::string::npos ? HCCL_E_PARA : HCCL_SUCCESS);
        hcomTopologyMockValues.emplace_back("userRankSize", param.ranksize);
    }
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, param.expectResult, param.expectTilingKey,
                       param.expectTilingDataHash, {}, 0, true);
    if ((param.soc == "9201" || param.soc == "9202") && param.comm_mode == "ccu" &&
        param.expectResult == ge::GRAPH_SUCCESS) {
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues(hcomTopologyMockValues);
        TilingInfo tilingInfo;
        const bool tilingOk = ExecuteTiling(tilingContextPara, tilingInfo);
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
        ASSERT_TRUE(tilingOk);
        ASSERT_NE(tilingInfo.tilingData, nullptr);
        if (param.case_name.find("A6Ccu_a8w8_comm_quant_m3000_ranksize_4_fullmesh") == 0 ||
            param.case_name == "A6Ccu_a8w8_comm_quant_m3000_ranksize_16_fullmesh") {
            Mc2Tiling::QuantMatmulAllReduceTilingDataA5 tilingData{};
            ASSERT_GE(tilingInfo.tilingDataSize, sizeof(tilingData));
            std::memcpy(&tilingData, tilingInfo.tilingData.get(), sizeof(tilingData));
            if (param.ranksize == 16) {
                EXPECT_EQ(tilingData.param.isInputCommQuantScale, 1U);
            }
            ExpectCcuCommTiling(tilingData.mc2CcTiling, HCCL_CMD_ALLTOALL);
            ExpectCcuCommTiling(tilingData.mc2CcTilingComm, HCCL_CMD_ALLGATHER);
            return;
        }
        const std::string rawTiling(reinterpret_cast<const char*>(tilingInfo.tilingData.get()),
                                    tilingInfo.tilingDataSize);
        EXPECT_NE(rawTiling.find("sole[mesh]"), std::string::npos);
        EXPECT_EQ(rawTiling.find("level0:fullmesh"), std::string::npos);
    }
}

INSTANTIATE_TEST_SUITE_P(
    MatmulAllReduce, MatmulAllReduceArch35TilingTest,
    testing::ValuesIn(GetCasesFromCsv<MatmulAllReduceTilingUtParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<MatmulAllReduceTilingUtParam>);

class MatmulAllReduceArch35TilingExtraTest : public testing::Test {};

constexpr int64_t MXFP_GROUP_SIZE_ATTR = 4295032864;

TEST_F(MatmulAllReduceArch35TilingExtraTest, Mxfp8QuantTiling)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        MakeArch35TensorDesc("256 1024", ge::DT_FLOAT8_E4M3FN),
        MakeArch35TensorDesc("1024 8192", ge::DT_FLOAT8_E4M3FN),
        TD_DEFAULT,
        TD_DEFAULT,
        TD_DEFAULT,
        TD_DEFAULT,
        MakeArch35TensorDesc("8192 16 2", ge::DT_FLOAT8_E8M0),
        MakeArch35TensorDesc("256 16 2", ge::DT_FLOAT8_E8M0),
        TD_DEFAULT,
        TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("256 8192", ge::DT_FLOAT16)};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs,
                                              MakeArch35DefaultAttrs(true, MXFP_GROUP_SIZE_ATTR),
                                              &g_arch35ExtraTestCompileInfo, "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, AicpuCommModeFloat16)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("256 512", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("512 8192", ge::DT_FLOAT16),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("256 8192", ge::DT_FLOAT16)};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
        {"reduce_op", Ops::Transformer::AnyValue::CreateFrom<std::string>("sum")},
        {"is_trans_a", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"is_trans_b", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"comm_turn", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"antiquant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
        {"comm_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"comm_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")}};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, attrs, &g_arch35ExtraTestCompileInfo,
                                              "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, AicpuCommModeRank2AllReduce)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("256 512", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("512 8192", ge::DT_FLOAT16),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("256 8192", ge::DT_FLOAT16)};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
        {"reduce_op", Ops::Transformer::AnyValue::CreateFrom<std::string>("sum")},
        {"is_trans_a", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"is_trans_b", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"comm_turn", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"antiquant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
        {"comm_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"comm_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")}};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, attrs, &g_arch35ExtraTestCompileInfo,
                                              "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 2);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, Mxfp4BatchTiling)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        MakeArch35TensorDesc("2 256 1024", ge::DT_FLOAT4_E2M1),
        MakeArch35TensorDesc("1024 8192", ge::DT_FLOAT4_E2M1),
        TD_DEFAULT,
        TD_DEFAULT,
        TD_DEFAULT,
        TD_DEFAULT,
        MakeArch35TensorDesc("8192 16 2", ge::DT_FLOAT8_E8M0),
        MakeArch35TensorDesc("256 16 2", ge::DT_FLOAT8_E8M0),
        TD_DEFAULT,
        TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("2 256 8192", ge::DT_FLOAT16)};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs,
                                              MakeArch35DefaultAttrs(true, MXFP_GROUP_SIZE_ATTR),
                                              &g_arch35ExtraTestCompileInfo, "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, Fp8Hif8PerblockTiling)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        MakeArch35TensorDesc("256 1024", ge::DT_HIFLOAT8),
        MakeArch35TensorDesc("1024 8192", ge::DT_HIFLOAT8),
        TD_DEFAULT,
        TD_DEFAULT,
        TD_DEFAULT,
        TD_DEFAULT,
        MakeArch35TensorDesc("8 64", ge::DT_FLOAT),
        MakeArch35TensorDesc("2 8", ge::DT_FLOAT),
        TD_DEFAULT,
        TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("256 8192", ge::DT_FLOAT16)};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, MakeArch35DefaultAttrs(true),
                                              &g_arch35ExtraTestCompileInfo, "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, A16W8PerGroupTailM)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("1025 1536", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("1536 8192", ge::DT_INT8),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      MakeArch35TensorDesc("8192", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("8192", ge::DT_FLOAT16),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("1025 8192", ge::DT_FLOAT16)};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
        {"reduce_op", Ops::Transformer::AnyValue::CreateFrom<std::string>("sum")},
        {"is_trans_a", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"is_trans_b", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        {"comm_turn", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"antiquant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(64)},
        {"group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
        {"comm_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"comm_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")}};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, attrs, &g_arch35ExtraTestCompileInfo,
                                              "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, A16W8PerGroupTailRank2Aicpu)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("1025 1024", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("1024 4096", ge::DT_INT8),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      MakeArch35TensorDesc("4096", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("4096", ge::DT_FLOAT16),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("1025 4096", ge::DT_FLOAT16)};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
        {"reduce_op", Ops::Transformer::AnyValue::CreateFrom<std::string>("sum")},
        {"is_trans_a", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"is_trans_b", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        {"comm_turn", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"antiquant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(64)},
        {"group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
        {"comm_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"comm_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")}};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, attrs, &g_arch35ExtraTestCompileInfo,
                                              "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 2);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, A16W8PerChannelTail4097)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("4097 1536", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("1536 8192", ge::DT_INT8),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      MakeArch35TensorDesc("8192", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("8192", ge::DT_FLOAT16),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("4097 8192", ge::DT_FLOAT16)};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, MakeArch35DefaultAttrs(true),
                                              &g_arch35ExtraTestCompileInfo, "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, Int8QuantTail4097)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("4097 512", ge::DT_INT8),
                                                                      MakeArch35TensorDesc("512 8192", ge::DT_INT8),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      MakeArch35TensorDesc("8192", ge::DT_UINT64),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("4097 8192", ge::DT_FLOAT16)};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, MakeArch35DefaultAttrs(),
                                              &g_arch35ExtraTestCompileInfo, "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, QuantFp8AicpuPertileFitBalanceRank8)
{
    // FitBalance AICPU + pertile FP8 + rank>=8 → AdjustAicpuPertileEqualSplit
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("4096 1536", ge::DT_INT8),
                                                                      MakeArch35TensorDesc("1536 8192", ge::DT_INT8),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      MakeArch35TensorDesc("8192", ge::DT_UINT64),
                                                                      TD_DEFAULT,
                                                                      MakeArch35TensorDesc("8192", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("8192", ge::DT_FLOAT16)};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("4096 8192", ge::DT_FLOAT16)};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
        {"reduce_op", Ops::Transformer::AnyValue::CreateFrom<std::string>("sum")},
        {"is_trans_a", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"is_trans_b", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"comm_turn", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"antiquant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
        // SetCommQuantScale: Attr==1 → isInputCommQuantScale=QUANT_MODE_FP8(2)
        {"comm_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
        {"comm_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")}};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, attrs, &g_arch35ExtraTestCompileInfo,
                                              "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, QuantFp8AicpuPertileFitBalanceLargeM)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("10000 1536", ge::DT_INT8),
                                                                      MakeArch35TensorDesc("1536 8192", ge::DT_INT8),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      MakeArch35TensorDesc("8192", ge::DT_UINT64),
                                                                      TD_DEFAULT,
                                                                      MakeArch35TensorDesc("8192", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("8192", ge::DT_FLOAT16)};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("10000 8192", ge::DT_FLOAT16)};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
        {"reduce_op", Ops::Transformer::AnyValue::CreateFrom<std::string>("sum")},
        {"is_trans_a", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"is_trans_b", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"comm_turn", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"antiquant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
        {"comm_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
        {"comm_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")}};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, attrs, &g_arch35ExtraTestCompileInfo,
                                              "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, Float16Rank4FitBalanceLargeM)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        MakeArch35TensorDesc("12290 15360", ge::DT_FLOAT16),
        MakeArch35TensorDesc("15360 12288", ge::DT_FLOAT16),
        TD_DEFAULT,
        TD_DEFAULT,
        TD_DEFAULT,
        TD_DEFAULT,
        TD_DEFAULT,
        TD_DEFAULT,
        TD_DEFAULT,
        TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("12290 12288", ge::DT_FLOAT16)};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, MakeArch35DefaultAttrs(),
                                              &g_arch35ExtraTestCompileInfo, "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 4);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, TilingParseSuccess)
{
    gert::OpTilingParseContextBuilder builder;
    auto holder = builder.Build();
    auto parseContext = holder.GetContext();

    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MatmulAllReduce");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    auto ret = opImpl->tiling_parse(reinterpret_cast<gert::KernelContext*>(parseContext));
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, DebugModeAicpuBufferType)
{
    EnvVarGuard debugMode("ASCEND_MC2_DEBUG_MODE", "4");
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("256 512", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("512 8192", ge::DT_FLOAT16),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("256 8192", ge::DT_FLOAT16)};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, MakeArch35DefaultAttrs(),
                                              &g_arch35ExtraTestCompileInfo, "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, HcclBuffsizeValidAndOverflow)
{
    // window=0 → tileSendOff+tailSendOff >= maxWindowSize 恒成立，强制 OUTPUT 分支
    EnvVarGuard buffsize("HCCL_BUFFSIZE", "0");
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("4096 1536", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("1536 8192", ge::DT_FLOAT16),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("4096 8192", ge::DT_FLOAT16)};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, MakeArch35DefaultAttrs(),
                                              &g_arch35ExtraTestCompileInfo, "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 2);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, HcclBuffsizeInvalid)
{
    EnvVarGuard buffsize("HCCL_BUFFSIZE", "invalid");
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("256 512", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("512 8192", ge::DT_FLOAT16),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("256 8192", ge::DT_FLOAT16)};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, MakeArch35DefaultAttrs(),
                                              &g_arch35ExtraTestCompileInfo, "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 2);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, InvalidCommModeFoo)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("256 512", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("512 8192", ge::DT_FLOAT16),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("256 8192", ge::DT_FLOAT16)};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
        {"reduce_op", Ops::Transformer::AnyValue::CreateFrom<std::string>("sum")},
        {"is_trans_a", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"is_trans_b", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"comm_turn", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"antiquant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
        {"comm_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"comm_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("foo")}};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, attrs, &g_arch35ExtraTestCompileInfo,
                                              "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8, ge::GRAPH_FAILED);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, CommModeOmittedDefaultsAicpu)
{
    // 不传 comm_mode → GetAndConvertCommMode / GetCommMode 走 nullptr 默认 AICPU
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("256 512", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("512 8192", ge::DT_FLOAT16),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("256 8192", ge::DT_FLOAT16)};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
        {"reduce_op", Ops::Transformer::AnyValue::CreateFrom<std::string>("sum")},
        {"is_trans_a", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"is_trans_b", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"comm_turn", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"antiquant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
        {"comm_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)}};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, attrs, &g_arch35ExtraTestCompileInfo,
                                              "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 2);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, EmptyKZeroBufferType)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("256 0", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("0 8192", ge::DT_FLOAT16),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("256 8192", ge::DT_FLOAT16)};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, MakeArch35DefaultAttrs(),
                                              &g_arch35ExtraTestCompileInfo, "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, A16W8BadAntiquantOffset)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MakeArch35TensorDesc("256 1024", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("1024 4096", ge::DT_INT8),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      MakeArch35TensorDesc("4096", ge::DT_FLOAT16),
                                                                      MakeArch35TensorDesc("2048", ge::DT_FLOAT16),
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT,
                                                                      TD_DEFAULT};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        MakeArch35TensorDesc("256 4096", ge::DT_FLOAT16)};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"group", Ops::Transformer::AnyValue::CreateFrom<std::string>("group")},
        {"reduce_op", Ops::Transformer::AnyValue::CreateFrom<std::string>("sum")},
        {"is_trans_a", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
        {"is_trans_b", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        {"comm_turn", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"antiquant_group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_UNDEFINED))},
        {"comm_quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"comm_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>("ai_cpu")}};
    gert::TilingContextPara tilingContextPara("MatmulAllReduce", inputs, outputs, attrs, &g_arch35ExtraTestCompileInfo,
                                              "3510", 32, 262144);
    RunArch35MatmulAllReduceTilingCase(tilingContextPara, 8, ge::GRAPH_FAILED);
}

TEST_F(MatmulAllReduceArch35TilingExtraTest, Hccl960dtCurveRoundTrip)
{
    // A6 AllReduce 2P直标曲线（"5_0_0_2"）命中加载后，通信正逆函数需往返自洽
    constexpr uint64_t commShapeN = 5120U;     // N轴（hidden size）
    constexpr uint64_t commDtypeBytes = 2U;    // FP16字节数
    constexpr double forwardInverseTol = 0.01; // 前向→逆向往返相对误差容限
    constexpr double inverseForwardTol = 0.02; // 逆向→前向往返相对误差容限
    // 采样点覆盖曲线各分段：512抛物线中段，4096/65536/524288线性段
    constexpr uint64_t sampleM[] = {512U, 4096U, 65536U, 524288U};
    // 中段校验点（μs），覆盖逆函数窗口
    constexpr double sampleT[] = {90.0, 120.0, 180.0};

    HCCLPerformance960dt commPerf(2U, KernelType::ALL_REDUCE, TopoType::STANDARD_CARD);
    ASSERT_TRUE(commPerf.GetComm960dtParameters());
    commPerf.SetCommShapeLen(commShapeN);
    commPerf.SetCommDTypeSize(commDtypeBytes);
    for (uint64_t m : sampleM) { // 前向→逆向
        double t = commPerf.CommTime(m);
        uint64_t mInv = commPerf.InverseCommTime(t);
        EXPECT_NEAR(static_cast<double>(mInv), static_cast<double>(m), static_cast<double>(m) * forwardInverseTol);
    }
    for (double t : sampleT) { // 逆向→前向
        uint64_t mInv = commPerf.InverseCommTime(t);
        double tBack = commPerf.CommTime(mInv);
        EXPECT_NEAR(tBack, t, t * inverseForwardTol);
    }
    // 窄带覆盖：t∈(T_b1, T(b1))时sqrt可返回负值，下界保护后应返回0而非uint64 UB
    // 5_0_0_2窄带约（81.28，83.87）μs
    for (double t : {81.5, 82.0, 83.0, 83.5}) {
        uint64_t mInv = commPerf.InverseCommTime(t);
        EXPECT_EQ(mInv, 0U); // 窄带内负值经逆函数出口std::max下界保护后返回0
    }
}

} // namespace MatmulAllReduceUT
