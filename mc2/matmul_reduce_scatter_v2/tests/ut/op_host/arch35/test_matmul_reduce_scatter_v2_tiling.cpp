/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "../matmul_reduce_scatter_v2_host_ut_param.h"
#include "hccl/hccl_types.h"
#include "mc2_hcom_topo_info.h"
#include "mc2_hcom_topology_mocker.h"
#include "mc2_tiling_case_executor.h"
// 通信算法表符号对 UT executable 不可见(arch35 源码按 SoC 条件编入), 同 hccl_utils 通过 #include 编入本 TU;
// 选择器符号(GetTopoFlags 等)不在此编入, 链接期由 all_gather hccl_utils TU 提供以免重复定义
#include "mc2_tiling_utils.h"
#include "../../../../op_host/op_tiling/arch35/reduce_scatter_comm_algo_table.cpp"

namespace matmul_reduce_scatter_v2_ut {

class MatmulReduceScatterV2Arch35TilingTest : public testing::TestWithParam<MatmulReduceScatterV2TilingUtParam> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MatmulReduceScatterV2 Arch35TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MatmulReduceScatterV2 Arch35TilingTest TearDown" << std::endl;
    }
};

TEST_P(MatmulReduceScatterV2Arch35TilingTest, param)
{
    auto param = GetParam();
    struct MatmulReduceScatterV2CompileInfo {};
    MatmulReduceScatterV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MatmulReduceScatterV2",
        {
            param.x1, param.x2, param.bias, param.x1_scale, param.x2_scale, param.quant_scale,
            // 还差一个
        },
        {
            param.y,
            param.amax_out,
        },
        {{"group", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.group)},
         {"reduce_op", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.reduce_op)},
         {"is_trans_a", Ops::Transformer::AnyValue::CreateFrom<bool>(param.is_trans_a)},
         {"is_trans_b", Ops::Transformer::AnyValue::CreateFrom<bool>(param.is_trans_b)},
         {"comm_turn", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.comm_turn)},
         {"rank_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.rank_size)},
         {"block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.block_size)},
         {"group_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.group_size)},
         {"is_amax_out", Ops::Transformer::AnyValue::CreateFrom<bool>(param.is_amax_out)},
         {"y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.y_dtype)},
         {"comm_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.comm_mode)}},
        param.inputInstance, param.outputInstance, &compileInfo, param.soc, param.coreNum, param.ubsize);
    Mc2Hcom::MockValues hcomTopologyMockValues{{"rankNum", param.rank_size}};
    // 960dt(A6)+CCU：按 case_name 后缀注入组网 mock（默认 mocker 为 Mesh+CLOS 混联，会命中白名单拦截）
    if (param.case_name.find("A6Ccu_") == 0) {
        const bool clos = param.case_name.find("_clos") != std::string::npos;
        const bool mixed = param.case_name.find("_mixed") != std::string::npos;
        const bool fullmesh = param.case_name.find("_fullmesh") != std::string::npos;
        const bool multilevel = param.case_name.find("_multilevel") != std::string::npos;
        const bool queryfail = param.case_name.find("_queryfail") != std::string::npos;
        const bool ranklarge = param.case_name.find("_ranklarge") != std::string::npos;
        if (fullmesh || multilevel || queryfail || ranklarge) {
            hcomTopologyMockValues.emplace_back("l0InstTypeSet", 1ULL << COMM_TOPO_1DMESH);
            hcomTopologyMockValues.emplace_back("l0CoverTypeSet", 1ULL << COMM_TOPO_1DMESH);
            hcomTopologyMockValues.emplace_back("level0Topo", static_cast<uint64_t>(Mc2Hcom::Mc2Level0Topo::MESH_1D));
            hcomTopologyMockValues.emplace_back("topoLevelNums", multilevel ? 2U : 1U);
            hcomTopologyMockValues.emplace_back(
                "getTopoInfoRet", queryfail ? static_cast<uint64_t>(HCCL_E_PARA) : static_cast<uint64_t>(HCCL_SUCCESS));
            hcomTopologyMockValues.emplace_back("userRankSize",
                                                ranklarge ? 32U : static_cast<uint64_t>(param.rank_size));
        } else if (clos) {
            hcomTopologyMockValues.emplace_back("l0InstTypeSet", 1ULL << COMM_TOPO_CLOS);
            hcomTopologyMockValues.emplace_back("l0CoverTypeSet", 1ULL << COMM_TOPO_CLOS);
            hcomTopologyMockValues.emplace_back("level0Topo", static_cast<uint64_t>(Mc2Hcom::Mc2Level0Topo::CLOS));
            hcomTopologyMockValues.emplace_back("topoLevelNums", 1U);
            hcomTopologyMockValues.emplace_back("userRankSize", static_cast<uint64_t>(param.rank_size));
        } else if (mixed) {
            hcomTopologyMockValues.emplace_back("l0InstTypeSet", (1ULL << COMM_TOPO_1DMESH) | (1ULL << COMM_TOPO_CLOS));
            hcomTopologyMockValues.emplace_back("l0CoverTypeSet", 1ULL << COMM_TOPO_CLOS);
            hcomTopologyMockValues.emplace_back("topoLevelNums", 1U);
            hcomTopologyMockValues.emplace_back("userRankSize", static_cast<uint64_t>(param.rank_size));
        }
        // 无后缀：保持 mocker 默认混联，供拦截面用例
    }
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, param.expectResult, param.expectTilingKey,
                       param.expectTilingDataHash, {}, MC2_TILING_DATA_RESERVED_LEN, true);
    if (param.soc == "9201" && param.comm_mode == "ccu" && param.expectResult == ge::GRAPH_SUCCESS &&
        param.case_name.find("_fullmesh") != std::string::npos) {
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().SetValues(hcomTopologyMockValues);
        TilingInfo tilingInfo;
        const bool tilingOk = ExecuteTiling(tilingContextPara, tilingInfo);
        Mc2Hcom::MC2HcomTopologyMocker::GetInstance().Reset();
        ASSERT_TRUE(tilingOk);
        ASSERT_NE(tilingInfo.tilingData, nullptr);
        // rank!=2 走 SelectAndSetCommAlgo，A6+CCU 强制 sole[mesh]；rank==2 peer-only 写 PEER_ONLY 算法名
        if (param.rank_size != 2) {
            const std::string rawTiling(reinterpret_cast<const char*>(tilingInfo.tilingData.get()),
                                        tilingInfo.tilingDataSize);
            EXPECT_NE(rawTiling.find("sole[mesh]"), std::string::npos);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    MatmulReduceScatterV2, MatmulReduceScatterV2Arch35TilingTest,
    testing::ValuesIn(GetCasesFromCsv<MatmulReduceScatterV2TilingUtParam>(ReplaceFileExtension2Csv(__FILE__))),
    GetCaseInfoString<MatmulReduceScatterV2TilingUtParam>);

// 通信算法表直接测试: 覆盖 CheckA6CcuCommTopo/SelectReduceScatterAlgoName 的 960dt/960pr 判定分支
// (mrs 的 tiling csv 全部 A6 行为 ai_cpu, CCU 白名单分支仅能通过直接调用触达)
TEST(MatmulReduceScatterV2CommAlgoTableTest, A6CcuTopoWhitelistAndAlgoSelection)
{
    auto& mocker = Mc2Hcom::MC2HcomTopologyMocker::GetInstance();
    mocker.Reset();
    // 1) 非A6架构(3510) + CCU: 白名单零干预直接放行
    EXPECT_TRUE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_3510, mc2tiling::A5_CCU_ENGINE));
    // 2) 960pr + 非CCU引擎: 白名单零干预
    EXPECT_TRUE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9202, mc2tiling::A5_AICPU_TS_ENGINE));
    // 3) 960pr + CCU + 默认混联组网(单层Mesh+CLOS): 白名单不匹配拦截
    EXPECT_FALSE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE));
    // 4) 960dt + CCU + 默认混联组网: 同样拦截
    EXPECT_FALSE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9201, mc2tiling::A5_CCU_ENGINE));
    // 5) 960pr + CCU + 组网查询失败(HCCL_E_PARA): fail-closed 拦截
    Mc2Hcom::MockValues queryFail{{"rankNum", 8}};
    queryFail.emplace_back("getTopoInfoRet", static_cast<uint64_t>(HCCL_E_PARA));
    mocker.SetValues(queryFail);
    EXPECT_FALSE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE));
    // 6) 960pr + CCU + 单层纯fullmesh 1D rank8: 白名单放行
    // (六键显式设置, 不隐式依赖 mocker 默认值; 对齐 allto_allv_quant_grouped 的 mock 用例形态)
    Mc2Hcom::MockValues fullmesh1d{{"rankNum", 8}};
    fullmesh1d.emplace_back("l0InstTypeSet", 1ULL << COMM_TOPO_1DMESH);
    fullmesh1d.emplace_back("l0CoverTypeSet", 1ULL << COMM_TOPO_1DMESH);
    fullmesh1d.emplace_back("level0Topo", static_cast<uint64_t>(Mc2Hcom::Mc2Level0Topo::MESH_1D));
    fullmesh1d.emplace_back("topoLevelNums", 1ULL);
    fullmesh1d.emplace_back("getTopoInfoRet", static_cast<uint64_t>(HCCL_SUCCESS));
    fullmesh1d.emplace_back("userRankSize", 8ULL);
    mocker.SetValues(fullmesh1d);
    EXPECT_TRUE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE));
    // 7) 960pr + CCU + fullmesh 但超rank上限(32>16): 拦截
    Mc2Hcom::MockValues rank32 = fullmesh1d;
    rank32[6].second = 32ULL; // userRankSize
    mocker.SetValues(rank32);
    EXPECT_FALSE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE));
    // 8) 960pr + CCU + fullmesh 白名单下算法选择: 强制 sole[mesh]
    mocker.SetValues(fullmesh1d);
    auto select9202 = [](uint8_t engine) {
        return Mc2Tiling::SelectReduceScatterAlgoName("m", "g", engine, 128U, 128U, 2U, 8U, "r", Ops::Base::DAV_9202);
    };
    auto algo = select9202(mc2tiling::A5_CCU_ENGINE);
    EXPECT_EQ(algo, std::string("sole[mesh]"));
    // 9) 960pr + AICPU 引擎: 不走白名单(引擎前置过滤), 按A5标定表选择, 不因组网返回空
    auto algoAicpu = select9202(mc2tiling::A5_AICPU_TS_ENGINE);
    EXPECT_FALSE(algoAicpu.empty());
    // 10) 960pr + CCU + 拦截组网: SelectReduceScatterAlgoName 返回空串(tiling失败口径)
    mocker.Reset(); // 清掉第8步残留的fullmesh六键(SetValues逐键合并不清表)
    mocker.SetValues(Mc2Hcom::MockValues{{"rankNum", 8}}); // 默认混联, 无 fullmesh 键
    auto algoBlocked = select9202(mc2tiling::A5_CCU_ENGINE);
    EXPECT_TRUE(algoBlocked.empty());
    mocker.Reset();
}

} // namespace matmul_reduce_scatter_v2_ut
