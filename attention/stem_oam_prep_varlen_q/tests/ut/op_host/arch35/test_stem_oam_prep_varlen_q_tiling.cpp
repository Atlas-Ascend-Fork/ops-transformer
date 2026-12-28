/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <gtest/gtest.h>
#include "../stem_oam_prep_varlen_q_tiling_param.h"
#include "tiling_case_executor.h"

namespace StemOamPrepVarlenQUT {

class StemPrepQArch35TilingTest : public testing::TestWithParam<StemPrepQTilingUtParam> {
protected:
    static void SetUpTestCase()
    {
        std::cout << "StemOamPrepVarlenQ Arch35 TilingTest SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "StemOamPrepVarlenQ Arch35 TilingTest TearDown" << std::endl;
    }
};

TEST_P(StemPrepQArch35TilingTest, tiling)
{
    auto param = GetParam();
    auto qSeqLensDesc = param.qSeqLens;
    if (!param.qSeqLensData.empty()) {
        qSeqLensDesc = gert::TilingContextPara::TensorDescription(
            param.qSeqLens.shape_, param.qSeqLens.dtype_, param.qSeqLens.format_, true, param.qSeqLensData.data());
    }
    auto cuSeqLensQDesc = param.cuSeqLensQ;
    if (!param.cuSeqLensQData.empty()) {
        cuSeqLensQDesc =
            gert::TilingContextPara::TensorDescription(param.cuSeqLensQ.shape_, param.cuSeqLensQ.dtype_,
                                                       param.cuSeqLensQ.format_, true, param.cuSeqLensQData.data());
    }

    gert::TilingContextPara tilingContextPara(
        "StemOamPrepVarlenQ",
        {
            param.q,
            qSeqLensDesc,
            cuSeqLensQDesc,
            param.qScale,
        },
        {
            param.qFlat,
        },
        {
            {"stemBlockSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.stemBlockSize)},
            {"stemStride", Ops::Transformer::AnyValue::CreateFrom<int64_t>(param.stem_stride)},
        },
        param.inputInstance, param.outputInstance, &param.compileInfo, "Ascend950", 64, 262144, 4096);

    ExecuteTestCase(tilingContextPara, param.expectResult, param.expectTilingKey, param.expectTilingDataHash, {}, 0,
                    true);
}

INSTANTIATE_TEST_SUITE_P(StemOamPrepVarlenQ, StemPrepQArch35TilingTest,
                         testing::ValuesIn(GetCasesFromCsv<StemPrepQTilingUtParam>(ReplaceFileExtension2Csv(__FILE__))),
                         PrintCaseInfoString<StemPrepQTilingUtParam>);

class StemPrepQDataTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

namespace {
gert::TilingContextPara BuildDataPara(const std::vector<int64_t>& qSeqLensData,
                                      const std::vector<int64_t>& cuSeqLensQData,
                                      optiling::StemPrepQCompileInfo& compileInfo, int64_t totalTokens = 128,
                                      int64_t numHeads = 2)
{
    int64_t batch = static_cast<int64_t>(qSeqLensData.size());
    gert::TilingContextPara::TensorDescription qDesc({{totalTokens, numHeads, 128}, {totalTokens, numHeads, 128}},
                                                     ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription qSeqLensDesc({{batch}, {batch}}, ge::DT_INT64, ge::FORMAT_ND, true,
                                                            (void*)qSeqLensData.data());
    gert::TilingContextPara::TensorDescription cuSeqLensQDesc({{batch + 1}, {batch + 1}}, ge::DT_INT64, ge::FORMAT_ND,
                                                              true, (void*)cuSeqLensQData.data());
    gert::TilingContextPara::TensorDescription qScaleDesc({{totalTokens, numHeads}, {totalTokens, numHeads}},
                                                          ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription qFlatDesc({{batch, numHeads, 1, 2048}, {batch, numHeads, 1, 2048}},
                                                         ge::DT_BF16, ge::FORMAT_ND);
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"stemBlockSize", Ops::Transformer::AnyValue::CreateFrom<int64_t>(128)},
        {"stemStride", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)}};
    return gert::TilingContextPara("StemOamPrepVarlenQ", {qDesc, qSeqLensDesc, cuSeqLensQDesc, qScaleDesc}, {qFlatDesc},
                                   attrs, {}, {}, &compileInfo, "Ascend950", 64, 262144, 4096);
}
} // namespace

TEST_F(StemPrepQDataTilingTest, tiling_valid_seq_lens_success)
{
    std::vector<int64_t> qSeqLensData = {128};
    std::vector<int64_t> cuSeqLensQData = {0, 128};
    optiling::StemPrepQCompileInfo compileInfo = {64};
    auto para = BuildDataPara(qSeqLensData, cuSeqLensQData, compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS);
}

TEST_F(StemPrepQDataTilingTest, tiling_negative_q_seq_lens_rejected)
{
    std::vector<int64_t> qSeqLensData = {-1};
    std::vector<int64_t> cuSeqLensQData = {0, -1};
    optiling::StemPrepQCompileInfo compileInfo = {64};
    auto para = BuildDataPara(qSeqLensData, cuSeqLensQData, compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(StemPrepQDataTilingTest, tiling_prefix_sum_mismatch_rejected)
{
    std::vector<int64_t> qSeqLensData = {8};
    std::vector<int64_t> cuSeqLensQData = {0, 4};
    optiling::StemPrepQCompileInfo compileInfo = {64};
    auto para = BuildDataPara(qSeqLensData, cuSeqLensQData, compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(StemPrepQDataTilingTest, tiling_non_monotonic_cu_seq_lens_rejected)
{
    // cuSeqLensQ[1] - cuSeqLensQ[0] would overflow int64_t unless monotonicity is checked first.
    std::vector<int64_t> qSeqLensData = {1, 0};
    std::vector<int64_t> cuSeqLensQData = {0, 1, -9223372036854775807LL - 1};
    optiling::StemPrepQCompileInfo compileInfo = {64};
    auto para = BuildDataPara(qSeqLensData, cuSeqLensQData, compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(StemPrepQDataTilingTest, tiling_q_seq_lens_exceeds_total_tokens_rejected)
{
    // qSeqLens[b] > total_tokens: maxQb computation must reject it instead of deriving from an overflowed value.
    std::vector<int64_t> qSeqLensData = {9223372036854775807LL};
    std::vector<int64_t> cuSeqLensQData = {0, 9223372036854775807LL};
    optiling::StemPrepQCompileInfo compileInfo = {64};
    auto para = BuildDataPara(qSeqLensData, cuSeqLensQData, compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(StemPrepQDataTilingTest, tiling_cu_seq_lens_final_not_total_tokens_rejected)
{
    // Prefix sum is consistent but cuSeqLensQ[batch] != total_tokens.
    std::vector<int64_t> qSeqLensData = {64};
    std::vector<int64_t> cuSeqLensQData = {0, 64};
    optiling::StemPrepQCompileInfo compileInfo = {64};
    auto para = BuildDataPara(qSeqLensData, cuSeqLensQData, compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(StemPrepQDataTilingTest, tiling_q_heads_above_128_accepted)
{
    std::vector<int64_t> qSeqLensData = {128};
    std::vector<int64_t> cuSeqLensQData = {0, 128};
    optiling::StemPrepQCompileInfo compileInfo = {64};
    auto para = BuildDataPara(qSeqLensData, cuSeqLensQData, compileInfo, 128, 129);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS);
}

TEST_F(StemPrepQDataTilingTest, tiling_zero_q_heads_launches_single_core)
{
    std::vector<int64_t> qSeqLensData = {128};
    std::vector<int64_t> cuSeqLensQData = {0, 128};
    optiling::StemPrepQCompileInfo compileInfo = {64};
    auto para = BuildDataPara(qSeqLensData, cuSeqLensQData, compileInfo, 128, 0);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS);
}

TEST_F(StemPrepQDataTilingTest, tiling_all_zero_seq_lens_success)
{
    // totalBlocks == 0 must still produce a launchable block_dim instead of 0.
    std::vector<int64_t> qSeqLensData = {0, 0};
    std::vector<int64_t> cuSeqLensQData = {0, 0, 0};
    optiling::StemPrepQCompileInfo compileInfo = {64};
    auto para = BuildDataPara(qSeqLensData, cuSeqLensQData, compileInfo, 0, 2);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS);
}

} // namespace StemOamPrepVarlenQUT
