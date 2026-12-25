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
#include <iostream>
#include "infer_shape_context_faker.h"
#include "infer_datatype_context_faker.h"
#include "infer_shape_case_executor.h"
#include "base/registry/op_impl_space_registry_v2.h"

class ExpQuantSparseLightningIndexerInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ExpQuantSparseLightningIndexerInfershapeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ExpQuantSparseLightningIndexerInfershapeTest TearDown" << std::endl;
    }
};

TEST_F(ExpQuantSparseLightningIndexerInfershapeTest, BsndPaBbnd_Topk512_Success)
{
    gert::InfershapeContextPara ctxPara(
        "QuantSparseLightningIndexer",
        {
            {{{1, 8, 64, 128}, {1, 8, 64, 128}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{16, 16, 1, 128}, {16, 16, 1, 128}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{1, 8, 64}, {1, 8, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 8, 64}, {1, 8, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 16, 1}, {16, 16, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{1, 16}, {1, 16}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{1024}, {1024}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1, 8, 1, 2048}, {1, 8, 1, 2048}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {"topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(512)},
            {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"max_seqlen_q", Ops::Transformer::AnyValue::CreateFrom<int64_t>(-1)},
            {"layout_q", Ops::Transformer::AnyValue::CreateFrom<std::string>("BSND")},
            {"layout_k", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_BBND")},
            {"mask_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"return_value", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"candidate_block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
        });

    std::vector<std::vector<int64_t>> expectShape = {{1, 8, 1, 512}, {0}};
    ExecuteTestCase(ctxPara, ge::GRAPH_SUCCESS, expectShape);
}

TEST_F(ExpQuantSparseLightningIndexerInfershapeTest, TndPaBbnd_Topk1024_Success)
{
    gert::InfershapeContextPara ctxPara(
        "QuantSparseLightningIndexer",
        {
            {{{16, 32, 128}, {16, 32, 128}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{32, 16, 1, 128}, {32, 16, 1, 128}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{16, 32}, {16, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 32}, {16, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{32, 16, 1}, {32, 16, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{1, 32}, {1, 32}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{1024}, {1024}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{16, 1, 2048}, {16, 1, 2048}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {"topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1024)},
            {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"max_seqlen_q", Ops::Transformer::AnyValue::CreateFrom<int64_t>(16)},
            {"layout_q", Ops::Transformer::AnyValue::CreateFrom<std::string>("TND")},
            {"layout_k", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_BBND")},
            {"mask_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"return_value", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"candidate_block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
        });

    std::vector<std::vector<int64_t>> expectShape = {{16, 1, 1024}, {0}};
    ExecuteTestCase(ctxPara, ge::GRAPH_SUCCESS, expectShape);
}

TEST_F(ExpQuantSparseLightningIndexerInfershapeTest, InvalidLayoutQ_Failed)
{
    gert::InfershapeContextPara ctxPara(
        "QuantSparseLightningIndexer",
        {
            {{{1, 8, 64, 128}, {1, 8, 64, 128}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{16, 16, 1, 128}, {16, 16, 1, 128}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{1, 8, 64}, {1, 8, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 8, 64}, {1, 8, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 16, 1}, {16, 16, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{1, 16}, {1, 16}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
            {{{1024}, {1024}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1, 8, 1, 2048}, {1, 8, 1, 2048}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND, true},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {"topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(512)},
            {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
            {"max_seqlen_q", Ops::Transformer::AnyValue::CreateFrom<int64_t>(-1)},
            {"layout_q", Ops::Transformer::AnyValue::CreateFrom<std::string>("BNSD")},
            {"layout_k", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_BBND")},
            {"mask_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
            {"return_value", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"candidate_block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(8)},
        });

    std::vector<std::vector<int64_t>> expectShape = {{}, {}};
    ExecuteTestCase(ctxPara, ge::GRAPH_FAILED, expectShape);
}
