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
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "../quant_flash_mla_param.h"
#include "tiling_case_executor.h"

namespace QuantFlashMlaUT {

class QuantFlashMlaArch35TilingTest : public testing::TestWithParam<QuantFlashMlaTilingUtParam> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "QuantFlashMla Arch35 TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "QuantFlashMla Arch35 TilingTest TearDown" << std::endl;
    }
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QuantFlashMlaArch35TilingTest);

TEST_P(QuantFlashMlaArch35TilingTest, param)
{
    auto param = GetParam();
    optiling::quant_flash_mla::QuantFlashMlaCompileInfo compileInfo = {};

    const std::string A5SocInfo = "{\n"
                                  "  \"hardware_info\": {\n"
                                  "    \"BT_SIZE\": 0,\n"
                                  "    \"load3d_constraints\": \"1\",\n"
                                  "    \"Intrinsic_fix_pipe_l0c2out\": false,\n"
                                  "    \"Intrinsic_data_move_l12ub\": true,\n"
                                  "    \"Intrinsic_data_move_l0c2ub\": true,\n"
                                  "    \"Intrinsic_data_move_out2l1_nd2nz\": false,\n"
                                  "    \"UB_SIZE\": 196608,\n"
                                  "    \"L2_SIZE\": 117440512,\n"
                                  "    \"L1_SIZE\": 524288,\n"
                                  "    \"L0A_SIZE\": 65536,\n"
                                  "    \"L0B_SIZE\": 65536,\n"
                                  "    \"L0C_SIZE\": 65536,\n"
                                  "    \"vector_core_cnt\": 64,\n"
                                  "    \"cube_core_cnt\": 32,\n"
                                  "    \"socVersion\": \"Ascend950\"\n"
                                  "  }\n"
                                  "}";

    gert::TilingContextPara tilingContextPara(
        "QuantFlashMla",
        {param.q, param.k_cache, param.q_descale, param.k_descale, param.block_table, param.cache_seqlens,
         param.cu_seqlens_q, param.seqused_q, param.attn_mask, param.metadata},
        {param.attn_out, param.softmax_lse},
        {
            {"quant_compute_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.quant_compute_mode)},
            {"softmax_scale", Ops::Transformer::AnyValue::CreateFrom<float>(param.softmax_scale)},
            {"mask_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.mask_mode)},
            {"max_seqlen_q", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.max_seqlen_q)},
            {"max_seqlen_kv", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.max_seqlen_kv)},
            {"head_dim_v", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.head_dim_v)},
            {"layout_q", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.layout_q)},
            {"layout_kv", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.layout_kv)},
            {"layout_out", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.layout_out)},
            {"return_softmax_lse", Ops::Transformer::AnyValue::CreateFrom<bool>(param.return_softmax_lse)},
        },
        &compileInfo, "Ascend950", 64, 196608, 16384, A5SocInfo);
    ExecuteTestCase(tilingContextPara, param.expectResult, param.expectTilingKey, param.expectTilingDataHash, {}, 0,
                    true);
}

INSTANTIATE_TEST_SUITE_P(
    QuantFlashMla, QuantFlashMlaArch35TilingTest,
    testing::ValuesIn(GetCasesFromCsv<QuantFlashMlaTilingUtParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<QuantFlashMlaTilingUtParam>);

// Tiling 与 TilingParse 入口收到空指针时必须直接返回失败，避免下游解引用空 context
TEST(QuantFlashMlaTilingDirect, RejectsNullContexts)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("QuantFlashMla");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    EXPECT_EQ(opImpl->tiling(nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(opImpl->tiling_parse(nullptr), ge::GRAPH_FAILED);
}

namespace {
using ErrorCodeTD = gert::TilingContextPara::TensorDescription;
using ErrorCodeAnyValue = Ops::Transformer::AnyValue;

constexpr uint64_t ERROR_CODE_SKIP_TILING_KEY = UINT64_MAX;

optiling::quant_flash_mla::QuantFlashMlaCompileInfo& GetErrorCodeCompileInfo()
{
    static optiling::quant_flash_mla::QuantFlashMlaCompileInfo compileInfo = {};
    return compileInfo;
}

// 仅替换 socVersion，使流程在 GetNpuInfo 的 NpuArch 校验处失败
gert::TilingContextPara MakeUnsupportedNpuArchCase(const std::string& socVersion)
{
    ErrorCodeTD q(gert::StorageShape({2, 2, 1, 576}, {2, 2, 1, 576}), ge::DT_FLOAT16, ge::FORMAT_ND);
    ErrorCodeTD kCache(gert::StorageShape({4, 16, 1, 576}, {4, 16, 1, 576}), ge::DT_FLOAT16, ge::FORMAT_ND);
    ErrorCodeTD qDescale(gert::StorageShape({1}, {1}), ge::DT_FLOAT, ge::FORMAT_ND);
    ErrorCodeTD kDescale(gert::StorageShape({1}, {1}), ge::DT_FLOAT, ge::FORMAT_ND);
    ErrorCodeTD attnOut(gert::StorageShape({2, 2, 1, 512}, {2, 2, 1, 512}), ge::DT_FLOAT16, ge::FORMAT_ND);
    ErrorCodeTD softmaxLse(gert::StorageShape({0}, {0}), ge::DT_FLOAT, ge::FORMAT_ND);

    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"quant_compute_mode", ErrorCodeAnyValue::CreateFrom<int64_t>(1)},
        {"softmax_scale", ErrorCodeAnyValue::CreateFrom<float>(0.041666666666666664F)},
        {"mask_mode", ErrorCodeAnyValue::CreateFrom<int64_t>(0)},
        {"max_seqlen_q", ErrorCodeAnyValue::CreateFrom<int64_t>(2)},
        {"max_seqlen_kv", ErrorCodeAnyValue::CreateFrom<int64_t>(-1)},
        {"head_dim_v", ErrorCodeAnyValue::CreateFrom<int64_t>(512)},
        {"layout_q", ErrorCodeAnyValue::CreateFrom<std::string>("BSND")},
        {"layout_kv", ErrorCodeAnyValue::CreateFrom<std::string>("PA_BBND")},
        {"layout_out", ErrorCodeAnyValue::CreateFrom<std::string>("BSND")},
        {"return_softmax_lse", ErrorCodeAnyValue::CreateFrom<bool>(false)},
    };
    const std::string socInfo = "{\n"
                                "  \"hardware_info\": {\n"
                                "    \"BT_SIZE\": 0,\n"
                                "    \"load3d_constraints\": \"1\",\n"
                                "    \"Intrinsic_fix_pipe_l0c2out\": false,\n"
                                "    \"Intrinsic_data_move_l12ub\": true,\n"
                                "    \"Intrinsic_data_move_l0c2ub\": true,\n"
                                "    \"Intrinsic_data_move_out2l1_nd2nz\": false,\n"
                                "    \"UB_SIZE\": 196608,\n"
                                "    \"L2_SIZE\": 117440512,\n"
                                "    \"L1_SIZE\": 524288,\n"
                                "    \"L0A_SIZE\": 65536,\n"
                                "    \"L0B_SIZE\": 65536,\n"
                                "    \"L0C_SIZE\": 65536,\n"
                                "    \"vector_core_cnt\": 64,\n"
                                "    \"cube_core_cnt\": 32,\n"
                                "    \"socVersion\": \"Ascend950\"\n"
                                "  }\n"
                                "}";
    return gert::TilingContextPara(
        "QuantFlashMla",
        {q, kCache, qDescale, kDescale, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT},
        {attnOut, softmaxLse}, attrs, {1, 1, 1, 1, 0, 0, 0, 0, 0, 0}, {1, 1}, &GetErrorCodeCompileInfo(), socVersion,
        64, 196608, 16384, socInfo);
}

void ExpectReportedError(const std::string& expectCode, const std::string& expectField)
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    auto it = std::find_if(errors.begin(), errors.end(),
                           [&expectCode](const auto& item) { return item.error_id == expectCode; });
    ASSERT_TRUE(it != errors.end()) << "expected error code: " << expectCode;
    if (!expectField.empty()) {
        EXPECT_NE(it->error_message.find(expectField), std::string::npos) << "actual message: " << it->error_message;
    }
}
} // namespace

// 外部平台场景: 在不支持的 NpuArch 上运行 -> 期望外部错误码 EZ0026，而非 EZ9999 兜底
TEST(QuantFlashMlaErrorCodeTest, UnsupportedNpuArchReportsEz0026)
{
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    ExecuteTestCase(MakeUnsupportedNpuArchCase("Ascend310P"), ge::GRAPH_FAILED, ERROR_CODE_SKIP_TILING_KEY, "", {}, 0,
                    true);
    ExpectReportedError("EZ0026", "npuArch");
}

} // namespace QuantFlashMlaUT
