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
#include <cstring>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/registry/op_impl_space_registry_v2.h"
#include "tiling_case_executor.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "../quant_flash_attn_param.h"
#include "../../../../op_host/checkers/quant_checker.h"
#include "../../../../op_host/qfa_tiling_info.h"
#include "../../../../op_host/quant_flash_attn_tiling_common.h"
#include "../../../../op_kernel/arch35/quant_flash_attn_template_tiling_key.h"

namespace QuantFlashAttnUT {

constexpr uint64_t A5_UB_SIZE_BYTES = 253952ULL;  // Ascend950 平台 UB 容量
constexpr uint32_t UT_TILING_DATA_BYTES = 16384U; // 测试 TilingData 缓冲区容量
constexpr float KEEP_PROB_UINT8_SCALE = 255.0f;   // keep_prob 量化到 uint8 的满量程

class QuantFlashAttnArch35TilingTest : public testing::TestWithParam<QuantFlashAttnTilingUtParam> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "QuantFlashAttn Arch35 TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "QuantFlashAttn Arch35 TilingTest TearDown" << std::endl;
    }
};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(QuantFlashAttnArch35TilingTest);

TEST_P(QuantFlashAttnArch35TilingTest, param)
{
    auto param = GetParam();
    optiling::quant_flash_attn::QuantFlashAttnCompileInfo compileInfo = {};

    const std::string A5SocInfo = "{\n"
                                  "  \"hardware_info\": {\n"
                                  "    \"BT_SIZE\": 0,\n"
                                  "    \"load3d_constraints\": \"1\",\n"
                                  "    \"Intrinsic_fix_pipe_l0c2out\": false,\n"
                                  "    \"Intrinsic_data_move_l12ub\": true,\n"
                                  "    \"Intrinsic_data_move_l0c2ub\": true,\n"
                                  "    \"Intrinsic_data_move_out2l1_nd2nz\": false,\n"
                                  "    \"UB_SIZE\": " +
                                  std::to_string(A5_UB_SIZE_BYTES) +
                                  ",\n"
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

    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"quant_compute_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.quant_compute_mode)},
        {"softmax_scale", Ops::Transformer::AnyValue::CreateFrom<float>(param.softmax_scale)},
        {"mask_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.mask_mode)},
        {"win_left", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.win_left)},
        {"win_right", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.win_right)},
        {"max_seqlen_q", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.max_seqlen_q)},
        {"max_seqlen_kv", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.max_seqlen_kv)},
        {"layout_q", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.layout_q)},
        {"layout_q_descale", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.layout_q_descale)},
        {"layout_kv", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.layout_kv)},
        {"layout_out", Ops::Transformer::AnyValue::CreateFrom<std::string>(param.layout_out)},
        {"return_softmax_lse", Ops::Transformer::AnyValue::CreateFrom<bool>(param.return_softmax_lse)},
    };
    // CSV dropout_p 留空时不下发 attr，覆盖 parser 默认值（GetAttrPointer 为 nullptr）分支。
    if (param.dropout_attr_present) {
        attrs.emplace_back("dropout_p", Ops::Transformer::AnyValue::CreateFrom<float>(param.dropout_p));
    }

    gert::TilingContextPara tilingContextPara("QuantFlashAttn",
                                              {param.q,
                                               param.k,
                                               param.v,
                                               param.q_descale,
                                               param.k_descale,
                                               param.v_descale,
                                               param.block_table,
                                               param.p_scale,
                                               param.cu_seqlens_q,
                                               param.cu_seqlens_kv,
                                               param.seqused_q,
                                               param.seqused_kv,
                                               param.sinks,
                                               param.attn_mask,
                                               param.metadata,
                                               param.v_tail,
                                               param.block_table_tail,
                                               param.seqused_v_tail,
                                               param.seed,
                                               param.offset},
                                              {param.attn_out, param.softmax_lse}, attrs, &compileInfo, "Ascend950", 64,
                                              A5_UB_SIZE_BYTES, UT_TILING_DATA_BYTES, A5SocInfo);
    ExecuteTestCase(tilingContextPara, param.expectResult, param.expectTilingKey, param.expectTilingDataHash, {}, 0,
                    true);

    // HIF8 FD 的新增行为不能只验证 tiling 成功：还需锁定 FD 模板 key 和三段 GM workspace 布局。
    if (param.expectResult == ge::GRAPH_SUCCESS && param.quant_compute_mode == 0) {
        ::TilingInfo tilingInfo;
        ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));

        uint64_t inputLayout = InOutLayoutType_BSND_BSND;
        if (param.layout_q == "BNSD") {
            inputLayout = InOutLayoutType_BNSD_BNSD;
        } else if (param.layout_q == "TND") {
            inputLayout = InOutLayoutType_TND_TND;
        }
        const uint64_t expectedFdKey =
            GET_TPL_TILING_KEY(inputLayout, Config_S1Aligned128_S2Aligned256_DAligned128_DVAligned128, QFA_HIF8_FP32,
                               param.mask_mode != 0, KvLayoutType_NO_PA, true, false, false, param.dropout_p > 0.0f);
        EXPECT_EQ(static_cast<uint64_t>(tilingInfo.tilingKey), expectedFdKey);

        ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(optiling::QuantFlashAttnTilingData));
        optiling::QuantFlashAttnTilingData tilingData{};
        std::memcpy(&tilingData, tilingInfo.tilingData.get(), sizeof(tilingData));
        const auto& baseParams = tilingData.baseTiling.quantFlashAttnBaseParams;
        const auto& workspaceParams = tilingData.baseTiling.quantFlashAttnWorkspaceParams;

        // Dropout 属性必须贯通到 tiling data：dropout_p=0 时 hasDrop=0 走原 Attention 路径。
        const float keepProb = 1.0f - param.dropout_p;
        EXPECT_FLOAT_EQ(baseParams.keepProb, keepProb);
        EXPECT_EQ(static_cast<uint32_t>(baseParams.hasDrop), param.dropout_p > 0.0f ? 1U : 0U);
        EXPECT_EQ(static_cast<uint32_t>(baseParams.keepProbUint8),
                  static_cast<uint32_t>(static_cast<uint8_t>(static_cast<uint32_t>(keepProb * KEEP_PROB_UINT8_SCALE))));

        constexpr uint32_t HIF8_M_BASE_SIZE = 64U;
        constexpr uint32_t HIF8_CV_RATIO = 2U;
        constexpr uint32_t FD_DOUBLE_BUFFER = 2U;
        constexpr uint32_t FD_LSE_VECTOR_WIDTH = 8U;
        const uint32_t mSize = HIF8_M_BASE_SIZE * HIF8_CV_RATIO;
        const uint32_t blockNum = static_cast<uint32_t>(tilingInfo.blockNum);
        const uint32_t expectedAccumOutSize = blockNum * FD_DOUBLE_BUFFER * mSize * baseParams.dSizeV;
        const uint32_t expectedLogSumExpSize = blockNum * FD_DOUBLE_BUFFER * mSize * FD_LSE_VECTOR_WIDTH;
        EXPECT_EQ(workspaceParams.accumOutSize, expectedAccumOutSize);
        EXPECT_EQ(workspaceParams.logSumExpSize, expectedLogSumExpSize);

        ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
        const size_t fdWorkspaceBytes =
            static_cast<size_t>(expectedAccumOutSize + 2U * expectedLogSumExpSize) * sizeof(float);
        EXPECT_GE(tilingInfo.workspaceSizes[0], fdWorkspaceBytes);
    }
}

INSTANTIATE_TEST_SUITE_P(
    QuantFlashAttn, QuantFlashAttnArch35TilingTest,
    testing::ValuesIn(GetCasesFromCsv<QuantFlashAttnTilingUtParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<QuantFlashAttnTilingUtParam>);

// Tiling 与 TilingParse 入口收到空指针时必须直接返回失败，避免下游解引用空 context
TEST(QuantFlashAttnTilingDirect, RejectsNullContexts)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("QuantFlashAttn");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    EXPECT_EQ(opImpl->tiling(nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(opImpl->tiling_parse(nullptr), ge::GRAPH_FAILED);
}

namespace {
using ErrorCodeTD = gert::TilingContextPara::TensorDescription;
using ErrorCodeAnyValue = Ops::Transformer::AnyValue;
using optiling::quant_flash_attn::QfaQuantMode;
using optiling::quant_flash_attn::QfaTilingInfo;
using optiling::quant_flash_attn::QuantChecker;

constexpr uint64_t ERROR_CODE_SKIP_TILING_KEY = UINT64_MAX;

optiling::quant_flash_attn::QuantFlashAttnCompileInfo& GetErrorCodeCompileInfo()
{
    static optiling::quant_flash_attn::QuantFlashAttnCompileInfo compileInfo = {};
    return compileInfo;
}

// 形状/dtype 取 MxFP8 合法基线，仅替换 socVersion，使流程在 GetNpuInfo 的 NpuArch 校验处失败
gert::TilingContextPara MakeUnsupportedNpuArchCase(const std::string& socVersion)
{
    ErrorCodeTD q(gert::StorageShape({256, 8, 64}, {256, 8, 64}), ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND);
    ErrorCodeTD k(gert::StorageShape({256, 1, 64}, {256, 1, 64}), ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND);
    ErrorCodeTD v(gert::StorageShape({256, 1, 64}, {256, 1, 64}), ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND);
    ErrorCodeTD qDescale(gert::StorageShape({256, 8, 1, 2}, {256, 8, 1, 2}), ge::DT_FLOAT8_E8M0, ge::FORMAT_ND);
    ErrorCodeTD kDescale(gert::StorageShape({256, 1, 1, 2}, {256, 1, 1, 2}), ge::DT_FLOAT8_E8M0, ge::FORMAT_ND);
    ErrorCodeTD vDescale(gert::StorageShape({256, 1, 64, 2}, {256, 1, 64, 2}), ge::DT_FLOAT8_E8M0, ge::FORMAT_ND);
    ErrorCodeTD attnOut(gert::StorageShape({256, 8, 64}, {256, 8, 64}), ge::DT_BF16, ge::FORMAT_ND);
    ErrorCodeTD softmaxLse(gert::StorageShape({0}, {0}), ge::DT_FLOAT, ge::FORMAT_ND);

    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"quant_compute_mode", ErrorCodeAnyValue::CreateFrom<int64_t>(1)},
        {"softmax_scale", ErrorCodeAnyValue::CreateFrom<float>(1.0F)},
        {"mask_mode", ErrorCodeAnyValue::CreateFrom<int64_t>(0)},
        {"win_left", ErrorCodeAnyValue::CreateFrom<int64_t>(-1)},
        {"win_right", ErrorCodeAnyValue::CreateFrom<int64_t>(-1)},
        {"max_seqlen_q", ErrorCodeAnyValue::CreateFrom<int64_t>(128)},
        {"max_seqlen_kv", ErrorCodeAnyValue::CreateFrom<int64_t>(128)},
        {"layout_q", ErrorCodeAnyValue::CreateFrom<std::string>("TND")},
        {"layout_q_descale", ErrorCodeAnyValue::CreateFrom<std::string>("TND")},
        {"layout_kv", ErrorCodeAnyValue::CreateFrom<std::string>("TND")},
        {"layout_out", ErrorCodeAnyValue::CreateFrom<std::string>("TND")},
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
    // 可选输入实例数必须为 0，否则 faker 会按 TD_DEFAULT 建张量
    return gert::TilingContextPara("QuantFlashAttn",
                                   {q, k, v, qDescale, kDescale, vDescale, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT,
                                    TD_DEFAULT, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT},
                                   {attnOut, softmaxLse}, attrs, {1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 1},
                                   &GetErrorCodeCompileInfo(), socVersion, 64, 196608, 16384, socInfo);
}

void DrainErrorMessages()
{
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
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

void FillHiF4Base(QfaTilingInfo& info)
{
    info.opName = "QuantFlashAttn";
    info.quantMode = QfaQuantMode::A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16;
    info.qkHeadDim = 128;
    info.vHeadDim = 128;
    info.bSize = 1;
    info.n1Size = 2;
    info.n2Size = 1;
    info.s1Size = 4;
    info.s2Size = 4;
}

} // namespace

// 外部平台场景: 在不支持的 NpuArch 上运行 -> 期望外部错误码 EZ0026，而非 EZ9999 兜底
TEST(QuantFlashAttnErrorCodeTest, UnsupportedNpuArchReportsEz0026)
{
    DrainErrorMessages();
    ExecuteTestCase(MakeUnsupportedNpuArchCase("Ascend310P"), ge::GRAPH_FAILED, ERROR_CODE_SKIP_TILING_KEY, "", {}, 0,
                    true);
    ExpectReportedError("EZ0026", "npuArch");
}

// HiF4 q_descale 非 4D -> EZ0009（该分支端到端被 CheckSinglePara 前置守卫拦截，故直接校验 checker 返回值）
TEST(QuantFlashAttnErrorCodeTest, HiF4QDescaleUnsupportedRankReportsEz0009)
{
    QfaTilingInfo info;
    FillHiF4Base(info);
    gert::StorageShape badShape({1, 2, 4}, {1, 2, 4});
    info.opParamInfo.qDescale.shape = &badShape;

    DrainErrorMessages();
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(info), ge::GRAPH_FAILED);
    ExpectReportedError("EZ0009", "q_descale");
}

// HiF4 k_descale 非 4D -> EZ0009
TEST(QuantFlashAttnErrorCodeTest, HiF4KDescaleUnsupportedRankReportsEz0009)
{
    QfaTilingInfo info;
    FillHiF4Base(info);
    gert::StorageShape qShape({1, 2, 4, 2}, {1, 2, 4, 2});
    gert::StorageShape badKShape({1, 1, 4}, {1, 1, 4});
    info.opParamInfo.qDescale.shape = &qShape;
    info.opParamInfo.kDescale.shape = &badKShape;

    DrainErrorMessages();
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(info), ge::GRAPH_FAILED);
    ExpectReportedError("EZ0009", "k_descale");
}

// HiF4 v_descale 非 4D -> EZ0009
TEST(QuantFlashAttnErrorCodeTest, HiF4VDescaleUnsupportedRankReportsEz0009)
{
    QfaTilingInfo info;
    FillHiF4Base(info);
    gert::StorageShape qShape({1, 2, 4, 2}, {1, 2, 4, 2});
    gert::StorageShape kShape({1, 1, 4, 2}, {1, 1, 4, 2});
    gert::StorageShape badVShape({1, 1, 128}, {1, 1, 128});
    info.opParamInfo.qDescale.shape = &qShape;
    info.opParamInfo.kDescale.shape = &kShape;
    info.opParamInfo.vDescale.shape = &badVShape;

    DrainErrorMessages();
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(info), ge::GRAPH_FAILED);
    ExpectReportedError("EZ0009", "v_descale");
}

} // namespace QuantFlashAttnUT
