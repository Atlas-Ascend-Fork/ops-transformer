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
#include "mc2_tiling_case_executor.h"
// 通信算法表与选择器符号(GetTopoFlags/SelectAlgoName/CalcCommDataBytes等)对 UT executable 不可见
// (arch35 源码按 SoC 条件编入), 同 hccl_utils 通过 #include 编入本 TU;
// 选择器在本 TU 改名为 MRS UT 专用符号: 本 TU 不依赖其他算子(如 all_gather_matmul_v2)的 UT TU 在链接期提供符号
// (PR_UT 仅编入 PR 涉及算子), 同时避免全量 UT 下与编入同一选择器源文件的其他算子 UT TU 重复定义
#define Mc2CommAlgoSelector Mc2MrsV2UtCommAlgoSelector
#define CalcCommDataBytes Mc2MrsV2UtCalcCommDataBytes
#include "mc2_tiling_utils.h"
#include "../../../../../common/utils/mc2_comm_algo_selector.cpp"
#include "../../../../op_host/op_tiling/arch35/reduce_scatter_comm_algo_table.cpp"
#undef Mc2CommAlgoSelector
#undef CalcCommDataBytes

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
    Mc2ExecuteTestCase(tilingContextPara, hcomTopologyMockValues, param.expectResult, param.expectTilingKey,
                       param.expectTilingDataHash, {}, MC2_TILING_DATA_RESERVED_LEN, true);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulReduceScatterV2, MatmulReduceScatterV2Arch35TilingTest,
    testing::ValuesIn(GetCasesFromCsv<MatmulReduceScatterV2TilingUtParam>(ReplaceFileExtension2Csv(__FILE__))),
    GetCaseInfoString<MatmulReduceScatterV2TilingUtParam>);

// 通信算法表直接测试: 覆盖 CheckA6CcuCommTopo/SelectReduceScatterAlgoName 的 960dt/960pr 判定分支
// (mrs 的 tiling csv 全部 A6 行为 ai_cpu, CCU 分支仅能通过直接调用触达)
TEST(MatmulReduceScatterV2CommAlgoTableTest, A6CcuTopoCheckAndAlgoSelection)
{
    auto& mocker = Mc2Hcom::MC2HcomTopologyMocker::GetInstance();
    mocker.Reset();
    // 1) 非A6架构(3510) + CCU: 零干预直接放行
    EXPECT_TRUE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_3510, mc2tiling::A5_CCU_ENGINE));
    // 2) 960pr + 非CCU引擎: 零干预
    EXPECT_TRUE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9202, mc2tiling::A5_AICPU_TS_ENGINE));
    // 3) 960pr + CCU + 单层Mesh+CLOS混联组网(mocker默认形态): 组网形态不限, 放行
    EXPECT_TRUE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE));
    // 4) 960dt + CCU + 单层Mesh+CLOS混联组网: 同样放行
    EXPECT_TRUE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9201, mc2tiling::A5_CCU_ENGINE));
    // 5) 960pr + CCU + 单层纯CLOS组网: 放行
    Mc2Hcom::MockValues pureClos{{"rankNum", 8}};
    pureClos.emplace_back("l0InstTypeSet", 1ULL << COMM_TOPO_CLOS);
    pureClos.emplace_back("l0CoverTypeSet", 1ULL << COMM_TOPO_CLOS);
    mocker.SetValues(pureClos);
    EXPECT_TRUE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE));
    // 6) 960pr + CCU + 多层组网: 放行
    Mc2Hcom::MockValues multiLevel = pureClos;
    multiLevel.emplace_back("topoLevelNums", 2ULL);
    mocker.SetValues(multiLevel);
    EXPECT_TRUE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE));
    // 7) 960pr + CCU + 组网查询失败(HCCL_E_PARA): fail-closed 拦截
    Mc2Hcom::MockValues queryFail = pureClos;
    queryFail.emplace_back("getTopoInfoRet", static_cast<uint64_t>(HCCL_E_PARA));
    mocker.SetValues(queryFail);
    EXPECT_FALSE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE));
    // 8) 960pr + CCU + 单层纯fullmesh 1D rank8: 放行
    // (六键显式设置, 不隐式依赖 mocker 默认值与前序步骤残留; 对齐 allto_allv_quant_grouped 的 mock 用例形态)
    Mc2Hcom::MockValues fullmesh1d{{"rankNum", 8}};
    fullmesh1d.emplace_back("l0InstTypeSet", 1ULL << COMM_TOPO_1DMESH);
    fullmesh1d.emplace_back("l0CoverTypeSet", 1ULL << COMM_TOPO_1DMESH);
    fullmesh1d.emplace_back("level0Topo", static_cast<uint64_t>(Mc2Hcom::Mc2Level0Topo::MESH_1D));
    fullmesh1d.emplace_back("topoLevelNums", 1ULL);
    fullmesh1d.emplace_back("getTopoInfoRet", static_cast<uint64_t>(HCCL_SUCCESS));
    fullmesh1d.emplace_back("userRankSize", 8ULL);
    mocker.SetValues(fullmesh1d);
    EXPECT_TRUE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE));
    // 9) 960pr + CCU + fullmesh 但超rank上限(32>16): 拦截
    Mc2Hcom::MockValues rank32 = fullmesh1d;
    rank32[6].second = 32ULL; // userRankSize
    mocker.SetValues(rank32);
    EXPECT_FALSE(Mc2Tiling::CheckA6CcuCommTopo("ut_mrs", "group", Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE));
    // 10) 960pr + CCU + 单层纯fullmesh 1D下算法选择: 强制 sole[mesh]
    mocker.SetValues(fullmesh1d);
    auto selectA6 = [](auto arch, uint8_t engine) {
        return Mc2Tiling::SelectReduceScatterAlgoName("m", "g", engine, 128U, 128U, 2U, 8U, "r", arch);
    };
    EXPECT_EQ(selectA6(Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE), std::string("sole[mesh]"));
    // 11) 960dt + CCU + 单层纯CLOS下算法选择: 强制 sole[mesh]
    mocker.Reset(); // SetValues逐键合并不清表, 切换组网形态前先清掉上一形态的键
    mocker.SetValues(pureClos);
    EXPECT_EQ(selectA6(Ops::Base::DAV_9201, mc2tiling::A5_CCU_ENGINE), std::string("sole[mesh]"));
    // 12) 960pr + CCU + 多层组网下算法选择: 强制 sole[mesh]
    mocker.SetValues(multiLevel);
    EXPECT_EQ(selectA6(Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE), std::string("sole[mesh]"));
    // 13) 960pr + CCU + 单层Mesh+CLOS混联(mocker默认形态)下算法选择: 强制 sole[mesh]
    mocker.Reset();
    mocker.SetValues(Mc2Hcom::MockValues{{"rankNum", 8}});
    EXPECT_EQ(selectA6(Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE), std::string("sole[mesh]"));
    // 14) 960pr + AICPU 引擎: 不走CCU分支(引擎前置过滤), 按A5标定表选择, 不因组网返回空
    EXPECT_FALSE(selectA6(Ops::Base::DAV_9202, mc2tiling::A5_AICPU_TS_ENGINE).empty());
    // 15) 960pr + CCU + rank超上限(32>16): SelectReduceScatterAlgoName 返回空串(tiling失败口径)
    mocker.SetValues(rank32);
    EXPECT_TRUE(selectA6(Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE).empty());
    // 16) 960pr + CCU + 组网查询失败: SelectReduceScatterAlgoName 返回空串(tiling失败口径)
    mocker.SetValues(queryFail);
    EXPECT_TRUE(selectA6(Ops::Base::DAV_9202, mc2tiling::A5_CCU_ENGINE).empty());
    mocker.Reset();
}

} // namespace matmul_reduce_scatter_v2_ut
