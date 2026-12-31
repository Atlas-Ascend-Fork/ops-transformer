/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "mc2_tiling_case_executor.h"
#include "../../../../../common/op_kernel/mc2_kernel_context.h"
#include "../../../../../moe_distribute_combine_v2/op_kernel/moe_distribute_combine_v2_tiling_key_decl.h"

namespace {
using Attr = gert::TilingContextPara::OpAttr;
using Tensor = gert::TilingContextPara::TensorDescription;
using Ops::Transformer::AnyValue;

constexpr int64_t EP = 8;
constexpr int64_t H = 2048;
constexpr int64_t K = 4;
constexpr int64_t URMA_BS = 513;
constexpr int64_t CONTEXT_SIZE = Mc2Aclnn::MC2_CONTEXT_ELEMS;

struct CombineCase {
    int64_t bs = URMA_BS;
    int64_t ep = EP;
    std::string commAlg;
    int64_t globalBs = 0;
    int64_t quantMode = 0;
    int64_t ranksPerServer = EP;
    int64_t windowBytes = 512 * 1024 * 1024;
    int64_t zeroExperts = 0;
    bool withConstExpert = false;
    int64_t sharedRanks = 0;
};

std::vector<Attr> CombineAttrs(const CombineCase& c)
{
    return {{"ep_world_size", AnyValue::CreateFrom<int64_t>(c.ep)},
            {"ep_rank_id", AnyValue::CreateFrom<int64_t>(0)},
            {"moe_expert_num", AnyValue::CreateFrom<int64_t>(c.ep - c.sharedRanks)},
            {"ccl_buffer_size", AnyValue::CreateFrom<int64_t>(c.windowBytes)},
            {"tp_world_size", AnyValue::CreateFrom<int64_t>(1)},
            {"tp_rank_id", AnyValue::CreateFrom<int64_t>(0)},
            {"expert_shard_type", AnyValue::CreateFrom<int64_t>(0)},
            {"shared_expert_num", AnyValue::CreateFrom<int64_t>(c.sharedRanks)},
            {"shared_expert_rank_num", AnyValue::CreateFrom<int64_t>(c.sharedRanks)},
            {"global_bs", AnyValue::CreateFrom<int64_t>(c.globalBs)},
            {"out_dtype", AnyValue::CreateFrom<int64_t>(0)},
            {"comm_quant_mode", AnyValue::CreateFrom<int64_t>(c.quantMode)},
            {"group_list_type", AnyValue::CreateFrom<int64_t>(0)},
            {"comm_alg", AnyValue::CreateFrom<std::string>(c.commAlg)},
            {"zero_expert_num", AnyValue::CreateFrom<int64_t>(c.zeroExperts)},
            {"copy_expert_num", AnyValue::CreateFrom<int64_t>(0)},
            {"const_expert_num", AnyValue::CreateFrom<int64_t>(c.withConstExpert ? 1 : 0)},
            {"enable_pre_reduce", AnyValue::CreateFrom<bool>(false)},
            {"rank_size_per_server", AnyValue::CreateFrom<int64_t>(c.ranksPerServer)}};
}

// The V3 context entry drives the shared V2 tiling implementation. One MoE expert per rank gives A = globalBs.
gert::TilingContextPara MakeCombineParams(const CombineCase& c = {})
{
    static struct MoeDistributeCombineV3CompileInfo {
    } compileInfo;
    const int64_t rows = c.globalBs == 0 ? c.bs * c.ep : c.globalBs;
    const int64_t assistSize = rows * 128;
    const Tensor x = {{{c.bs, H}, {c.bs, H}}, ge::DT_FLOAT16, ge::FORMAT_ND};
    const Tensor absent = {{}, ge::DT_FLOAT16, ge::FORMAT_ND};
    const Tensor coeff = {{{1, H}, {1, H}}, ge::DT_FLOAT16, ge::FORMAT_ND};
    const std::vector<Tensor> inputs = {{{{CONTEXT_SIZE}, {CONTEXT_SIZE}}, ge::DT_INT32, ge::FORMAT_ND},
                                        {{{rows, H}, {rows, H}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                        {{{c.bs, K}, {c.bs, K}}, ge::DT_INT32, ge::FORMAT_ND},
                                        {{{assistSize}, {assistSize}}, ge::DT_INT32, ge::FORMAT_ND},
                                        {{{c.ep}, {c.ep}}, ge::DT_INT32, ge::FORMAT_ND},
                                        {{{c.bs, K}, {c.bs, K}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                        {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
                                        {{}, ge::DT_BOOL, ge::FORMAT_ND},
                                        {{}, ge::DT_FLOAT, ge::FORMAT_ND},
                                        {{}, ge::DT_FLOAT, ge::FORMAT_ND},
                                        {{}, ge::DT_INT64, ge::FORMAT_ND},
                                        {{}, ge::DT_FLOAT, ge::FORMAT_ND},
                                        absent,
                                        {{}, ge::DT_INT32, ge::FORMAT_ND},
                                        c.withConstExpert ? x : absent,
                                        c.withConstExpert ? coeff : absent,
                                        c.withConstExpert ? coeff : absent,
                                        c.withConstExpert ? coeff : absent,
                                        {{}, ge::DT_INT64, ge::FORMAT_ND}};
    return gert::TilingContextPara("MoeDistributeCombineV3", inputs, {x}, CombineAttrs(c), &compileInfo, "3510", 32,
                                   262144, 4096, R"({"hardware_info":{"CORE_NUM":32,"cube_core_cnt":32,
                                   "vector_core_cnt":64,"UB_SIZE":262144}})");
}

TEST(MoeDistributeCombineV3UrmaTiling, SelectsProtocolByConfiguredMaxBs)
{
    CombineCase c;
    c.bs = 512;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_SUCCESS, 128U);
    c.globalBs = URMA_BS * EP;
    c.ranksPerServer = 0; // V5 has already validated the UB domain.
#if MC2_MOE_A5_URMA_SUPPORTED
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_SUCCESS, 144U);
#else
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_FAILED);
#endif
}

TEST(MoeDistributeCombineV3UrmaTiling, HierarchyNeverFallsBackToUrma)
{
    CombineCase c;
    c.commAlg = "hierarchy";
    c.ranksPerServer = EP / 2;
    c.bs = 512;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_SUCCESS, 140U);
    c.globalBs = URMA_BS * EP;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_FAILED);
    c.bs = URMA_BS;
    c.globalBs = 0;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_FAILED);
    c.ranksPerServer = EP;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_FAILED);
}

#if MC2_MOE_A5_URMA_SUPPORTED
TEST(MoeDistributeCombineV3UrmaTiling, QuantizationKeysAndWorkspace)
{
    // System scratch and epoch control bytes, followed only for quantized modes by one aligned row per result.
    constexpr size_t fixedBytes = 16U * 1024U * 1024U + 512U;
    constexpr size_t rows = URMA_BS * EP;
    CombineCase c;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_SUCCESS, 144U, "", {fixedBytes});
    c.quantMode = 2;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_SUCCESS, 145U, "",
                       {fixedBytes + rows * (H + 16U * 32U)});
    for (int64_t mode : {3, 4}) {
        SCOPED_TRACE(mode);
        c.quantMode = mode;
        Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_SUCCESS, 143U + mode, "",
                           {fixedBytes + rows * (H + 32U * 4U)});
    }
}

TEST(MoeDistributeCombineV3UrmaTiling, MaskedConstExpertWithPerformanceInfo)
{
    CombineCase c;
    c.withConstExpert = true;
    auto params = MakeCombineParams(c);
    params.inputTensorDesc_[7] = {{{c.bs, K}, {c.bs, K}}, ge::DT_BOOL, ge::FORMAT_ND};
    params.inputTensorDesc_.back() = {{{EP}, {EP}}, ge::DT_INT64, ge::FORMAT_ND};
    Mc2ExecuteTestCase(params, {{"rankNum", EP}}, ge::GRAPH_SUCCESS, 144U);
}

TEST(MoeDistributeCombineV3UrmaTiling, ChecksSharedContextLayout)
{
    auto params = MakeCombineParams();
    auto& context = params.inputTensorDesc_.front();
    context = {{{CONTEXT_SIZE - 1}, {CONTEXT_SIZE - 1}}, ge::DT_INT32, ge::FORMAT_ND};
    Mc2ExecuteTestCase(params, {{"rankNum", EP}}, ge::GRAPH_FAILED);
    context = {{{CONTEXT_SIZE}, {CONTEXT_SIZE}}, ge::DT_INT64, ge::FORMAT_ND};
    Mc2ExecuteTestCase(params, {{"rankNum", EP}}, ge::GRAPH_FAILED);
    context = {{{CONTEXT_SIZE}, {CONTEXT_SIZE}}, ge::DT_INT32, ge::FORMAT_NCHW};
    Mc2ExecuteTestCase(params, {{"rankNum", EP}}, ge::GRAPH_SUCCESS, 144U);
    context = {{{CONTEXT_SIZE}, {CONTEXT_SIZE}}, ge::DT_INT32, ge::FORMAT_FRACTAL_NZ};
    Mc2ExecuteTestCase(params, {{"rankNum", EP}}, ge::GRAPH_FAILED);
}

TEST(MoeDistributeCombineV3UrmaTiling, RejectsInsufficientResources)
{
    CombineCase c;
    c.windowBytes = 1024 * 1024;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_FAILED);
    auto params = MakeCombineParams();
    params.socInfoString_ =
        R"({"hardware_info":{"CORE_NUM":32,"cube_core_cnt":32,"vector_core_cnt":64,"UB_SIZE":4096}})";
    Mc2ExecuteTestCase(params, {{"rankNum", EP}}, ge::GRAPH_FAILED);
}

TEST(MoeDistributeCombineV3UrmaTiling, SingleCoreAndElasticRanks)
{
    auto params = MakeCombineParams();
    params.socInfoString_ =
        R"({"hardware_info":{"CORE_NUM":1,"cube_core_cnt":1,"vector_core_cnt":1,"UB_SIZE":262144}})";
    Mc2ExecuteTestCase(params, {{"rankNum", EP}}, ge::GRAPH_SUCCESS, 144U);
    auto elastic = MakeCombineParams();
    constexpr int64_t elasticSize = 4 + 2 * EP;
    elastic.inputTensorDesc_[13] = {{{elasticSize}, {elasticSize}}, ge::DT_INT32, ge::FORMAT_ND};
    Mc2ExecuteTestCase(elastic, {{"rankNum", EP}}, ge::GRAPH_SUCCESS, 144U);
}

TEST(MoeDistributeCombineV3UrmaTiling, MultipleDomainsAndLargeEp)
{
    CombineCase c;
    c.ranksPerServer = EP / 2;
    for (int64_t ep : {8, 16, 32, 64}) {
        SCOPED_TRACE(ep);
        c.ep = ep;
        Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", ep}}, ge::GRAPH_SUCCESS, 144U);
    }
}

TEST(MoeDistributeCombineV3UrmaTiling, ExactSharedWindowCapacity)
{
    // EP16, H2048, K4, BS515, 64 AIVs. The caller has already deducted the default rank offset.
    CombineCase c;
    c.ep = 16;
    c.bs = 515;
    c.windowBytes = 32 * 1024 * 1024;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", c.ep}}, ge::GRAPH_SUCCESS, 144U);
    --c.windowBytes;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", c.ep}}, ge::GRAPH_FAILED);
}

TEST(MoeDistributeCombineV3UrmaTiling, SharedExpertAddsOneRoutePerToken)
{
    CombineCase c;
    c.sharedRanks = 1;
    // EP8, H2048, BS513, K4 + one shared route. The window excludes the default rank offset.
    c.windowBytes = 22823424;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_SUCCESS, 144U);
    --c.windowBytes;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_FAILED);
}

TEST(MoeDistributeCombineV3UrmaTiling, RejectsExpertCountOverflow)
{
    CombineCase c;
    c.zeroExperts = INT32_MAX - EP + 1;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_FAILED);
    c.zeroExperts = INT64_MAX;
    Mc2ExecuteTestCase(MakeCombineParams(c), {{"rankNum", EP}}, ge::GRAPH_FAILED);
}
#endif
} // namespace
