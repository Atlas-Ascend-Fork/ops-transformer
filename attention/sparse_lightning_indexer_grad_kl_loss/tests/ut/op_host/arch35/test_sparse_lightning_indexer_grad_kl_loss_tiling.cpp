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
#include <limits>
#include <string>
#include <vector>

#include "error_manager/error_manager.h"
#include "../../../../op_host/sparse_lightning_indexer_grad_kl_loss_tiling_common.h"
#include "../../../../op_kernel/arch35/sparse_lightning_indexer_grad_kl_loss_tiling_regbase.h"
#include "../../../../op_kernel/arch35/sparse_lightning_indexer_grad_kl_loss_template_tiling_key_regbase.h"
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

namespace {
using OpAttr = gert::TilingContextPara::OpAttr;

constexpr const char* kOpName = "SparseLightningIndexerGradKLLoss";
constexpr uint32_t kCoreNum = 1U;
constexpr uint64_t kUbSize = 196608ULL;
constexpr uint64_t kL1Size = 524288ULL;
constexpr uint64_t kL0CSize = 131072ULL;
constexpr uint64_t kL2Size = 33554432ULL;
constexpr size_t kTilingDataSize = 8192;

// A5 (Ascend950, DAV_3510) 平台信息，供 regbase tiling 读取 aiv/aic 核数与内存规格
const std::string kA5SocInfo = "{\n"
                               "  \"hardware_info\": {\n"
                               "    \"BT_SIZE\": 0,\n"
                               "    \"load3d_constraints\": \"1\",\n"
                               "    \"Intrinsic_fix_pipe_l0c2out\": false,\n"
                               "    \"Intrinsic_data_move_l12ub\": true,\n"
                               "    \"Intrinsic_data_move_l0c2ub\": true,\n"
                               "    \"Intrinsic_data_move_out2l1_nd2nz\": false,\n"
                               "    \"UB_SIZE\": 196608,\n"
                               "    \"L2_SIZE\": 33554432,\n"
                               "    \"L1_SIZE\": 524288,\n"
                               "    \"L0A_SIZE\": 65536,\n"
                               "    \"L0B_SIZE\": 65536,\n"
                               "    \"L0C_SIZE\": 131072,\n"
                               "    \"vector_core_cnt\": 40,\n"
                               "    \"cube_core_cnt\": 20,\n"
                               "    \"socVersion\": \"Ascend950\"\n"
                               "  }\n"
                               "}";

static const uint64_t kTilingKeyBsndFp16 = GET_TPL_TILING_KEY(
    1, static_cast<uint8_t>(TopKRangeRegbase::RANGE_0_2K), static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_BSND),
    static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_BSND), 3, 0, 0);
static const uint64_t kTilingKeyTndBf16 = GET_TPL_TILING_KEY(
    1, static_cast<uint8_t>(TopKRangeRegbase::RANGE_0_2K), static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_TND),
    static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_TND), 3, 0, 0);

optiling::SparseLightningIndexerGradKLLossCompileInfo MakeCompileInfo()
{
    optiling::SparseLightningIndexerGradKLLossCompileInfo info{};
    info.core_num = kCoreNum;
    info.aivNum = kCoreNum;
    info.aicNum = kCoreNum;
    info.ubSize = kUbSize;
    info.l1Size = kL1Size;
    info.l0cSize = kL0CSize;
    info.l2CacheSize = kL2Size;
    return info;
}

std::vector<OpAttr> MakeAttrs(const std::string& layout, int64_t sparseMode = 3, bool deterministic = false)
{
    return {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.088388f)},
            {"layout", Ops::Transformer::AnyValue::CreateFrom<std::string>(layout)},
            {"sparse_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(sparseMode)},
            {"pre_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2147483647)},
            {"next_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2147483647)},
            {"deterministic", Ops::Transformer::AnyValue::CreateFrom<bool>(deterministic)}};
}

gert::TilingContextPara MakeBsndPara(optiling::SparseLightningIndexerGradKLLossCompileInfo& compileInfo,
                                     ge::DataType dataType = ge::DT_FLOAT16, ge::DataType weightType = ge::DT_FLOAT16,
                                     const std::string& layout = "BSND", int64_t sparseMode = 3, int64_t topK = 2048,
                                     int64_t queryHeadNum = 32)
{
    constexpr int64_t b = 1;
    constexpr int64_t s1 = 128;
    constexpr int64_t s2 = 256;
    constexpr int64_t n2 = 1;
    constexpr int64_t nIdx = 8;
    constexpr int64_t d = 512;
    constexpr int64_t dIdx = 128;
    constexpr int64_t dRope = 64;

    return gert::TilingContextPara(
        kOpName,
        {{{{b, s1, queryHeadNum, d}, {b, s1, queryHeadNum, d}}, dataType, ge::FORMAT_ND},
         {{{b, s2, n2, d}, {b, s2, n2, d}}, dataType, ge::FORMAT_ND},
         {{{b, s1, nIdx, dIdx}, {b, s1, nIdx, dIdx}}, dataType, ge::FORMAT_ND},
         {{{b, s2, n2, dIdx}, {b, s2, n2, dIdx}}, dataType, ge::FORMAT_ND},
         {{{b, s1, nIdx}, {b, s1, nIdx}}, weightType, ge::FORMAT_ND},
         {{{b, s1, n2, topK}, {b, s1, n2, topK}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{b, n2, s1, queryHeadNum}, {b, n2, s1, queryHeadNum}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{b, n2, s1, queryHeadNum}, {b, n2, s1, queryHeadNum}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{b, s1, queryHeadNum, dRope}, {b, s1, queryHeadNum, dRope}}, dataType, ge::FORMAT_ND},
         {{{b, s2, n2, dRope}, {b, s2, n2, dRope}}, dataType, ge::FORMAT_ND},
         {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{b, s1, nIdx, dIdx}, {b, s1, nIdx, dIdx}}, dataType, ge::FORMAT_ND},
         {{{b, s2, n2, dIdx}, {b, s2, n2, dIdx}}, dataType, ge::FORMAT_ND},
         {{{b, s1, nIdx}, {b, s1, nIdx}}, weightType, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        MakeAttrs(layout, sparseMode), &compileInfo, "Ascend950", kA5SocInfo, kTilingDataSize);
}

gert::TilingContextPara MakeTndPara(optiling::SparseLightningIndexerGradKLLossCompileInfo& compileInfo,
                                    int64_t* actualSeqQuery, int64_t* actualSeqKey)
{
    constexpr int64_t t1 = 128;
    constexpr int64_t t2 = 256;
    constexpr int64_t n1 = 64;
    constexpr int64_t n2 = 1;
    constexpr int64_t nIdx = 16;
    constexpr int64_t d = 512;
    constexpr int64_t dIdx = 128;
    constexpr int64_t dRope = 64;
    constexpr int64_t topK = 2048;
    constexpr int64_t batch = 1;

    return gert::TilingContextPara(kOpName,
                                   {{{{t1, n1, d}, {t1, n1, d}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{t2, n2, d}, {t2, n2, d}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{t1, nIdx, dIdx}, {t1, nIdx, dIdx}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{t2, n2, dIdx}, {t2, n2, dIdx}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{t1, nIdx}, {t1, nIdx}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                    {{{t1, n2, topK}, {t1, n2, topK}}, ge::DT_INT32, ge::FORMAT_ND},
                                    {{{n2, t1, n1}, {n2, t1, n1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                    {{{n2, t1, n1}, {n2, t1, n1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                    {{{t1, n1, dRope}, {t1, n1, dRope}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{t2, n2, dRope}, {t2, n2, dRope}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{batch}, {batch}}, ge::DT_INT64, ge::FORMAT_ND, true, actualSeqQuery},
                                    {{{batch}, {batch}}, ge::DT_INT64, ge::FORMAT_ND, true, actualSeqKey}},
                                   {{{{t1, nIdx, dIdx}, {t1, nIdx, dIdx}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{t2, n2, dIdx}, {t2, n2, dIdx}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{t1, nIdx}, {t1, nIdx}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                    {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   MakeAttrs("TND"), &compileInfo, "Ascend950", kA5SocInfo, kTilingDataSize);
}

void ExpectInputError(gert::TilingContextPara& para, const char* code, const std::vector<std::string>& details)
{
    ErrorManager::GetInstance().GetRawErrorMessages();
    ExecuteTestCase(para, ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U) << "The operator must report only the root input error";
    EXPECT_EQ(errors.front().error_id, code);
    for (const auto& detail : details) {
        EXPECT_NE(errors.front().error_message.find(detail), std::string::npos) << errors.front().error_message;
    }
}
} // namespace

class SparseLightningIndexerGradKLLossTilingRegbase : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        GTEST_LOG_(INFO) << "SparseLightningIndexerGradKLLossTilingRegbase SetUp";
    }

    static void TearDownTestCase()
    {
        GTEST_LOG_(INFO) << "SparseLightningIndexerGradKLLossTilingRegbase TearDown";
    }
};

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_bsnd_fp16_success)
{
    auto compileInfo = MakeCompileInfo();
    auto para = MakeBsndPara(compileInfo);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, kTilingKeyBsndFp16);
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_tnd_bf16_success)
{
    auto compileInfo = MakeCompileInfo();
    int64_t actualSeqQuery[] = {128};
    int64_t actualSeqKey[] = {256};
    auto para = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, kTilingKeyTndBf16);
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_tnd_sparse_indices_row_mismatch_failed)
{
    for (const int64_t rows : {64, 256}) {
        SCOPED_TRACE(rows);
        auto compileInfo = MakeCompileInfo();
        int64_t actualSeqQuery[] = {128};
        int64_t actualSeqKey[] = {256};
        auto para = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
        para.inputTensorDesc_[optiling::SPARSE_INDICES_INPUT_INDEX].shape_ = {{rows, 1, 2048}, {rows, 1, 2048}};
        ExecuteTestCase(para, ge::GRAPH_FAILED);
    }
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_tnd_sparse_indices_head_mismatch_failed)
{
    auto compileInfo = MakeCompileInfo();
    int64_t actualSeqQuery[] = {128};
    int64_t actualSeqKey[] = {256};
    auto para = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
    para.inputTensorDesc_[optiling::SPARSE_INDICES_INPUT_INDEX].shape_ = {{128, 2, 2048}, {128, 2, 2048}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_tnd_sparse_indices_rank_mismatch_failed)
{
    auto compileInfo = MakeCompileInfo();
    int64_t actualSeqQuery[] = {128};
    int64_t actualSeqKey[] = {256};
    auto para = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
    para.inputTensorDesc_[optiling::SPARSE_INDICES_INPUT_INDEX].shape_ = {{128, 1}, {128, 1}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    auto extraDimPara = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
    extraDimPara.inputTensorDesc_[optiling::SPARSE_INDICES_INPUT_INDEX].shape_ = {{128, 1, 2048, 1}, {128, 1, 2048, 1}};
    ExecuteTestCase(extraDimPara, ge::GRAPH_FAILED);
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_tnd_sparse_indices_reference_rank_mismatch_failed)
{
    for (const auto index : {optiling::QUERY_INPUT_INDEX, optiling::KEY_INDEX_INPUT_INDEX}) {
        SCOPED_TRACE(index);
        auto compileInfo = MakeCompileInfo();
        int64_t actualSeqQuery[] = {128};
        int64_t actualSeqKey[] = {256};
        auto para = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
        para.inputTensorDesc_[index].shape_ = {{128, 1}, {128, 1}};
        ExecuteTestCase(para, ge::GRAPH_FAILED);

        auto extraDimPara = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
        extraDimPara.inputTensorDesc_[index].shape_ = {{128, 1, 128, 1}, {128, 1, 128, 1}};
        ExecuteTestCase(extraDimPara, ge::GRAPH_FAILED);
    }
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_invalid_layout_failed)
{
    auto compileInfo = MakeCompileInfo();
    auto para = MakeBsndPara(compileInfo, ge::DT_FLOAT16, ge::DT_FLOAT16, "BNSD");
    ExpectInputError(para, "EZ0035", {"layout", "BNSD", "BSND"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_invalid_sparse_mode_failed)
{
    auto compileInfo = MakeCompileInfo();
    auto para = MakeBsndPara(compileInfo, ge::DT_FLOAT16, ge::DT_FLOAT16, "BSND", 0);
    ExpectInputError(para, "EZ0024", {"sparse_mode", "0", "3"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_invalid_dtype_failed)
{
    auto compileInfo = MakeCompileInfo();
    auto para = MakeBsndPara(compileInfo, ge::DT_FLOAT16, ge::DT_BF16);
    ExpectInputError(para, "EZ0021", {"weight", "FLOAT16", "BFLOAT16"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_invalid_topk_failed)
{
    auto compileInfo = MakeCompileInfo();
    auto para = MakeBsndPara(compileInfo, ge::DT_FLOAT16, ge::DT_FLOAT16, "BSND", 3, 1536);
    ExpectInputError(para, "EZ0009", {"sparse_indices", "1536", "1024"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_invalid_query_head_num_failed)
{
    auto compileInfo = MakeCompileInfo();
    auto para = MakeBsndPara(compileInfo, ge::DT_FLOAT16, ge::DT_FLOAT16, "BSND", 3, 2048, 16);
    ExpectInputError(para, "EZ0009", {"query", "16", "32"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_invalid_rope_dtype_failed)
{
    for (const auto index : {8U, 9U}) {
        for (const auto dtype : {ge::DT_INT8, ge::DT_INT32}) {
            SCOPED_TRACE(index);
            SCOPED_TRACE(dtype);
            auto compileInfo = MakeCompileInfo();
            auto para = MakeBsndPara(compileInfo);
            para.inputTensorDesc_[index].dtype_ = dtype;
            ExecuteTestCase(para, ge::GRAPH_FAILED);
        }
    }
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, tiling_invalid_softmax_rank_failed)
{
    for (const auto index : {6U, 7U}) {
        SCOPED_TRACE(index);
        auto compileInfo = MakeCompileInfo();
        auto para = MakeBsndPara(compileInfo);
        para.inputTensorDesc_[index].shape_ = {{1, 1, 128, 8, 1, 1, 1, 1, 1}, {1, 1, 128, 8, 1, 1, 1, 1, 1}};
        ExecuteTestCase(para, ge::GRAPH_FAILED);

        int64_t actualSeqQuery[] = {128};
        int64_t actualSeqKey[] = {256};
        auto tndPara = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
        tndPara.inputTensorDesc_[index].shape_ = {{1, 128, 16, 1, 1, 1, 1, 1, 1}, {1, 128, 16, 1, 1, 1, 1, 1, 1}};
        ExecuteTestCase(tndPara, ge::GRAPH_FAILED);
    }
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, invalid_query_dimension_has_shape_error)
{
    auto compileInfo = MakeCompileInfo();
    int64_t actualSeqQuery[] = {128};
    int64_t actualSeqKey[] = {256};
    auto para = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
    para.inputTensorDesc_[0].shape_ = {{128, 64, 256}, {128, 64, 256}};
    ExpectInputError(para, "EZ0009", {"query", "256", "512"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, invalid_input_ranks_have_rank_error)
{
    for (const auto index : {0U, 2U, 4U, 5U, 8U, 9U}) {
        SCOPED_TRACE(index);
        auto compileInfo = MakeCompileInfo();
        int64_t actualSeqQuery[] = {128};
        int64_t actualSeqKey[] = {256};
        auto para = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
        para.inputTensorDesc_[index].shape_ = {{128}, {128}};
        const char* expectedCode = (index == 0U || index == 5U) ? "EZ0012" : "EZ0011";
        ExpectInputError(para, expectedCode, {"shape dim", "1"});
    }
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, invalid_sparse_indices_relationships_have_shape_error)
{
    for (const auto shape : {gert::Shape{64, 1, 2048}, gert::Shape{256, 1, 2048}, gert::Shape{128, 2, 2048}}) {
        auto compileInfo = MakeCompileInfo();
        int64_t actualSeqQuery[] = {128};
        int64_t actualSeqKey[] = {256};
        auto para = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
        para.inputTensorDesc_[5].shape_.MutableOriginShape() = shape;
        para.inputTensorDesc_[5].shape_.MutableStorageShape() = shape;
        ExpectInputError(para, "EZ0009", {"sparse_indices", "query T1", "key_index Nidx2"});
    }
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, missing_required_input_has_missing_input_error)
{
    for (const auto index : {0U, 6U, 8U, 9U}) {
        auto compileInfo = MakeCompileInfo();
        auto para = MakeBsndPara(compileInfo);
        para.inputTensorDesc_[index].shape_ = {{}, {}};
        ExpectInputError(para, "EZ0004", {"required"});
    }
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, incorrect_output_shape_has_shape_error)
{
    auto compileInfo = MakeCompileInfo();
    auto para = MakeBsndPara(compileInfo);
    para.outputTensorDesc_[0].shape_ = {{1, 128, 8, 64}, {1, 128, 8, 64}};
    ExpectInputError(para, "EZ0008", {"d_query_index", "64", "128"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, incorrect_output_dtype_has_dtype_error)
{
    auto compileInfo = MakeCompileInfo();
    auto para = MakeBsndPara(compileInfo);
    para.outputTensorDesc_[3].dtype_ = ge::DT_INT32;
    ExpectInputError(para, "EZ0019", {"loss", "INT32", "FLOAT"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, invalid_sequence_values_have_value_error)
{
    for (const auto lastQuery : {-1LL, 129LL}) {
        auto compileInfo = MakeCompileInfo();
        int64_t actualSeqQuery[] = {lastQuery};
        int64_t actualSeqKey[] = {256};
        auto para = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
        ExpectInputError(para, lastQuery < 0 ? "EZ0026" : "EZ0027", {"actual_seq_lengths_query"});
    }
    auto compileInfo = MakeCompileInfo();
    int64_t actualSeqQuery[] = {100, 99};
    int64_t actualSeqKey[] = {128, 256};
    auto para = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
    para.inputTensorDesc_[10].shape_ = {{2}, {2}};
    para.inputTensorDesc_[11].shape_ = {{2}, {2}};
    ExpectInputError(para, "EZ0026", {"actual_seq_lengths_query", "99", "nondecreasing"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, missing_sequence_data_has_missing_input_error)
{
    auto compileInfo = MakeCompileInfo();
    int64_t actualSeqKey[] = {256};
    auto para = MakeTndPara(compileInfo, nullptr, actualSeqKey);
    ExpectInputError(para, "EZ0004", {"actual_seq_lengths_query", "required"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, empty_workload_has_external_error)
{
    auto compileInfo = MakeCompileInfo();
    int64_t actualSeqQuery[] = {0};
    int64_t actualSeqKey[] = {256};
    auto para = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
    ExpectInputError(para, "EZ0027", {"actual_seq_lengths_query", "positive"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, nonfinite_scale_has_value_error)
{
    auto compileInfo = MakeCompileInfo();
    auto para = MakeBsndPara(compileInfo);
    para.attrs_[0].attr_ = Ops::Transformer::AnyValue::CreateFrom<float>(std::numeric_limits<float>::infinity());
    ExpectInputError(para, "EZ0026", {"scale_value", "finite"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, invalid_softmax_heads_has_cross_shape_error)
{
    auto compileInfo = MakeCompileInfo();
    auto para = MakeBsndPara(compileInfo);
    para.inputTensorDesc_[6].shape_ = {{1, 1, 128, 8}, {1, 1, 128, 8}};
    ExpectInputError(para, "EZ0010", {"query", "softmax_max", "head count"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, large_key_workspace_does_not_overflow_int32)
{
    auto compileInfo = MakeCompileInfo();
    auto para = MakeBsndPara(compileInfo);
    constexpr int64_t keyLength = 1LL << 24;
    for (const auto index : {1U, 3U, 9U}) {
        para.inputTensorDesc_[index].shape_.MutableOriginShape().SetDim(1, keyLength);
        para.inputTensorDesc_[index].shape_.MutableStorageShape().SetDim(1, keyLength);
    }
    para.outputTensorDesc_[1].shape_ = para.inputTensorDesc_[3].shape_;
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    // The scatter buffer alone is 8 GiB; the old INT32 product wrapped before conversion to bytes.
    EXPECT_GT(info.workspaceSizes[0], 8LL * 1024 * 1024 * 1024);
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, oversized_bsnd_output_has_shape_error)
{
    auto compileInfo = MakeCompileInfo();
    auto para = MakeBsndPara(compileInfo);
    constexpr int64_t batch = 1LL << 24;
    for (size_t index = 0; index < 10; ++index) {
        para.inputTensorDesc_[index].shape_.MutableOriginShape().SetDim(0, batch);
        para.inputTensorDesc_[index].shape_.MutableStorageShape().SetDim(0, batch);
    }
    for (size_t index = 0; index < 3; ++index) {
        para.outputTensorDesc_[index].shape_.MutableOriginShape().SetDim(0, batch);
        para.outputTensorDesc_[index].shape_.MutableStorageShape().SetDim(0, batch);
    }
    ExpectInputError(para, "EZ0009", {"d_key_index", "UINT32_MAX"});
}

TEST_F(SparseLightningIndexerGradKLLossTilingRegbase, oversized_tnd_output_has_shape_error)
{
    for (const int64_t keyTokens : std::vector<int64_t>{1LL << 40, std::numeric_limits<int64_t>::max() / 128 + 1}) {
        auto compileInfo = MakeCompileInfo();
        int64_t actualSeqQuery[] = {128};
        int64_t actualSeqKey[] = {256};
        auto para = MakeTndPara(compileInfo, actualSeqQuery, actualSeqKey);
        for (const auto index : {1U, 3U, 9U}) {
            para.inputTensorDesc_[index].shape_.MutableOriginShape().SetDim(0, keyTokens);
            para.inputTensorDesc_[index].shape_.MutableStorageShape().SetDim(0, keyTokens);
        }
        para.outputTensorDesc_[1].shape_ = para.inputTensorDesc_[3].shape_;
        ExpectInputError(para, "EZ0009", {"d_key_index", keyTokens == (1LL << 40) ? "UINT32_MAX" : "INT64"});
    }
}
