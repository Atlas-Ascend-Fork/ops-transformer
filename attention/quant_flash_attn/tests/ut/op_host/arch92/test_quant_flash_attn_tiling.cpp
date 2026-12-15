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
#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "../quant_flash_attn_param.h"
#include "../../../../op_host/quant_flash_attn_tiling_common.h"
#include "../../../../op_kernel/arch92/quant_flash_attn_template_tiling_key_arch92.h"

namespace QuantFlashAttnUT {

struct QuantFlashAttnArch92TilingUtParam : public QuantFlashAttnTilingUtParam {
    std::string expectErrorField;

    explicit QuantFlashAttnArch92TilingUtParam(const csv_map& csvMap)
        : QuantFlashAttnTilingUtParam(csvMap),
          expectErrorField(ReadMap(csvMap, "expectErrorField"))
    {
        if (expectResult == ge::GRAPH_FAILED) {
            expectTilingKey = UINT64_MAX;
        }
    }
};

class QuantFlashAttnArch92TilingTest : public testing::TestWithParam<QuantFlashAttnArch92TilingUtParam> {
protected:
    void SetUp() override
    {
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
    }

    void TearDown() override
    {
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
    }
};

TEST_P(QuantFlashAttnArch92TilingTest, param)
{
    const auto& param = GetParam();
    optiling::quant_flash_attn::QuantFlashAttnCompileInfo compileInfo{};
    const std::string socInfo = R"({"hardware_info": {
        "BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "UB_SIZE": 393216, "L2_SIZE": 134217728,
        "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
        "vector_core_cnt": 64, "cube_core_cnt": 64, "socVersion": "Ascend960PR"
    }})";

    gert::TilingContextPara tilingContextPara(
        "QuantFlashAttn",
        {param.q, param.k, param.v, param.q_descale, param.k_descale, param.v_descale, param.block_table, param.p_scale,
         param.cu_seqlens_q, param.cu_seqlens_kv, param.seqused_q, param.seqused_kv, param.sinks, param.attn_mask,
         param.metadata, TD_DEFAULT, TD_DEFAULT, TD_DEFAULT},
        {param.attn_out, param.softmax_lse},
        {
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
        },
        &compileInfo, "9202", 64, 393216, 16384, socInfo);

    if (param.expectResult == ge::GRAPH_FAILED) {
        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
        const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
        EXPECT_TRUE(std::any_of(errors.begin(), errors.end(),
                                [&param](const auto& error) {
                                    return error.error_message.find(param.expectErrorField) != std::string::npos;
                                }))
            << "Expected an error for " << param.expectErrorField;
        return;
    }

    ExecuteTestCase(tilingContextPara, param.expectResult, param.expectTilingKey, param.expectTilingDataHash, {}, 0,
                    true);
    ::TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, result));
    uint64_t expectedKey;
    if (param.quant_compute_mode == 7) {
        expectedKey =
            GET_TPL_TILING_KEY(InOutLayoutType_BNSD_BNSD, Config_S1Aligned256_S2Aligned128_DAligned128_DVAligned128,
                               QFA_HIF4_LEVEL1_FP16_PREFILL, false, KvLayoutType_NO_PA, false, false);
    } else if (param.layout_q_descale == "BN2SGD") {
        expectedKey =
            GET_TPL_TILING_KEY(InOutLayoutType_BSND_BSND, Config_S1Aligned64_S2Aligned512_DAligned128_DVAligned128,
                               QFA_MXFP8_FP32_DECODE, false, KvLayoutType_NO_PA, true, false);
    } else {
        expectedKey =
            GET_TPL_TILING_KEY(InOutLayoutType_BNSD_BNSD, Config_S1Aligned128_S2Aligned512_DAligned128_DVAligned128,
                               QFA_MXFP8_FP32_PREFILL, false, KvLayoutType_NO_PA, true, false);
    }
    EXPECT_EQ(static_cast<uint64_t>(result.tilingKey), expectedKey);
    EXPECT_EQ(result.tilingDataSize, sizeof(optiling::QuantFlashAttnTilingData));
    EXPECT_GT(result.blockNum, 0U);
    ASSERT_EQ(result.workspaceSizes.size(), 1U);
    if (param.quant_compute_mode == 1) {
        EXPECT_GT(result.workspaceSizes[0], 0);
    }
}

INSTANTIATE_TEST_SUITE_P(
    QuantFlashAttn, QuantFlashAttnArch92TilingTest,
    testing::ValuesIn(GetCasesFromCsv<QuantFlashAttnArch92TilingUtParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<QuantFlashAttnArch92TilingUtParam>);

} // namespace QuantFlashAttnUT
