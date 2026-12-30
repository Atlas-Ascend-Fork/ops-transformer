/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_qsag_arch22_tiling.cpp
 * \brief QSAG on DAV_2201: verify template selection for both input types.
 */

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "tiling_case_executor.h"
#include "tiling_context_faker.h"
#include "attention/generic_block_sparse_attention_grad/op_kernel/arc22/gbsag_template_tiling_key.h"
#include "attention/generic_block_sparse_attention_grad/op_host/generic_block_sparse_attention_grad_tiling.h"

namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kNq = 8;
constexpr int64_t kNk = 2;
constexpr int64_t kHeadDim = 64;
constexpr int64_t kSq = 16;
constexpr int64_t kSk = 32;
constexpr int64_t kTopK = 4;
constexpr int64_t kQcap = kSq;
constexpr float kScale = 0.125f;

const uint64_t kTilingKeyBf16 = GET_TPL_TILING_KEY(false, false, true, 0);
const uint64_t kTilingKeyFp16 = GET_TPL_TILING_KEY(false, false, false, 0);

using TensorDescription = gert::TilingContextPara::TensorDescription;
using OpAttr = gert::TilingContextPara::OpAttr;

TensorDescription Absent()
{
    return TensorDescription({}, ge::DT_UNDEFINED, ge::FORMAT_ND);
}

gert::StorageShape MakeShape(const std::vector<int64_t>& shape)
{
    gert::StorageShape storage;
    for (int64_t dim : shape) {
        storage.MutableOriginShape().AppendDim(dim);
        storage.MutableStorageShape().AppendDim(dim);
    }
    return storage;
}

std::vector<TensorDescription> MakeInputs(const std::string& layout, ge::DataType dtype, int64_t nq = kNq,
                                          int64_t nk = kNk, int64_t headDim = kHeadDim)
{
    std::vector<int64_t> query;
    std::vector<int64_t> key;
    std::vector<int64_t> lse;
    if (layout == "TND") {
        query = {kSq, nq, headDim};
        key = {kSk, nk, headDim};
        lse = {kSq, nq, 1};
    } else if (layout == "BNSD") {
        query = {kBatch, nq, kSq, headDim};
        key = {kBatch, nk, kSk, headDim};
        lse = {kBatch, nq, kSq, 1};
    } else {
        query = {kBatch, kSq, nq, headDim};
        key = {kBatch, kSk, nk, headDim};
        lse = {kBatch, nq, kSq, 1};
    }
    const std::vector<int64_t> indices = {kBatch, nk, kQcap, kTopK};
    const std::vector<int64_t> counts = {kBatch, nk, kQcap};
    std::vector<TensorDescription> inputs;
    inputs.emplace_back(MakeShape(query), dtype, ge::FORMAT_ND);          // query
    inputs.emplace_back(MakeShape(key), dtype, ge::FORMAT_ND);            // key
    inputs.emplace_back(MakeShape(key), dtype, ge::FORMAT_ND);            // value
    inputs.emplace_back(MakeShape(query), dtype, ge::FORMAT_ND);          // dout
    inputs.emplace_back(MakeShape(query), dtype, ge::FORMAT_ND);          // out
    inputs.emplace_back(MakeShape(lse), ge::DT_FLOAT, ge::FORMAT_ND);     // lse
    inputs.emplace_back(MakeShape(indices), ge::DT_INT32, ge::FORMAT_ND); // sparse indices
    inputs.emplace_back(MakeShape(counts), ge::DT_INT32, ge::FORMAT_ND);  // sparse counts
    inputs.emplace_back(Absent());                                        // metadata: QSAG requires null
    inputs.emplace_back(Absent());                                        // atten_mask: QSAG requires null
    inputs.emplace_back(Absent());                                        // cu_seqlens_q
    inputs.emplace_back(Absent());                                        // cu_seqlens_kv
    inputs.emplace_back(Absent());                                        // seqused_q
    inputs.emplace_back(Absent());                                        // seqused_kv
    if (layout == "TND") {
        const std::vector<int64_t> lengths = {kBatch + 1};
        inputs[10] = TensorDescription(MakeShape(lengths), ge::DT_INT64, ge::FORMAT_ND);
        inputs[11] = TensorDescription(MakeShape(lengths), ge::DT_INT64, ge::FORMAT_ND);
    }
    return inputs;
}

std::vector<TensorDescription> MakeOutputs(const std::string& layout, ge::DataType dtype, int64_t nq = kNq,
                                           int64_t nk = kNk, int64_t headDim = kHeadDim)
{
    std::vector<int64_t> qShape;
    std::vector<int64_t> kShape;
    if (layout == "TND") {
        qShape = {kSq, nq, headDim};
        kShape = {kSk, nk, headDim};
    } else if (layout == "BNSD") {
        qShape = {kBatch, nq, kSq, headDim};
        kShape = {kBatch, nk, kSk, headDim};
    } else {
        qShape = {kBatch, kSq, nq, headDim};
        kShape = {kBatch, kSk, nk, headDim};
    }
    return {
        TensorDescription(MakeShape(qShape), dtype, ge::FORMAT_ND),
        TensorDescription(MakeShape(kShape), dtype, ge::FORMAT_ND),
        TensorDescription(MakeShape(kShape), dtype, ge::FORMAT_ND),
    };
}

std::vector<OpAttr> MakeAttrs(const std::string& layout, const std::vector<int64_t>& blockShape = {1, 64})
{
    return {
        {"block_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(blockShape)},
        {"layout_q", Ops::Transformer::AnyValue::CreateFrom<std::string>(layout)},
        {"layout_kv", Ops::Transformer::AnyValue::CreateFrom<std::string>(layout)},
        {"layout_sparse_pattern", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(kScale)},
        {"mask_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
        {"softmax_precision", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
        {"win_left", Ops::Transformer::AnyValue::CreateFrom<int64_t>(-1)},
        {"win_right", Ops::Transformer::AnyValue::CreateFrom<int64_t>(-1)},
        {"residual_block_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
        {"is_consistent_topk", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
    };
}

void RunTilingCase(const std::string& layout, ge::DataType dtype, uint64_t expectedTilingKey, int64_t nq = kNq,
                   int64_t nk = kNk, const std::vector<int64_t>& blockShape = {1, 64}, int64_t headDim = kHeadDim)
{
    optiling::GenericBlockSparseAttentionGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttentionGrad",
                                              MakeInputs(layout, dtype, nq, nk, headDim),
                                              MakeOutputs(layout, dtype, nq, nk, headDim),
                                              MakeAttrs(layout, blockShape), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectedTilingKey);
    tilingContextPara.deterministicInfo_ = 1;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, GET_TPL_TILING_KEY(true, false, dtype == ge::DT_BF16, 0));
}
} // namespace

class QsagArch22TilingTest : public testing::Test {};

TEST_F(QsagArch22TilingTest, tnd_fp16_template_key)
{
    RunTilingCase("TND", ge::DT_FLOAT16, kTilingKeyFp16);
}

TEST_F(QsagArch22TilingTest, tnd_bf16_template_key)
{
    RunTilingCase("TND", ge::DT_BF16, kTilingKeyBf16);
}

TEST_F(QsagArch22TilingTest, bnsd_fp16_template_key)
{
    RunTilingCase("BNSD", ge::DT_FLOAT16, kTilingKeyFp16);
}

TEST_F(QsagArch22TilingTest, bsnd_bf16_template_key)
{
    RunTilingCase("BSND", ge::DT_BF16, kTilingKeyBf16);
}

TEST_F(QsagArch22TilingTest, tnd_fp16_block_shape_equals_ktile)
{
    // G=32 keeps base Ktile=128; Bs=128 gives one sparse block per tile.
    RunTilingCase("TND", ge::DT_FLOAT16, kTilingKeyFp16, 32, 1, {1, 128});
}

TEST_F(QsagArch22TilingTest, tnd_fp16_block_y_8_and_head_dim_192)
{
    RunTilingCase("TND", ge::DT_FLOAT16, kTilingKeyFp16, 8, 1, {1, 8}, 192);
}

TEST_F(QsagArch22TilingTest, bnsd_bf16_block_y_8_and_head_dim_192)
{
    RunTilingCase("BNSD", ge::DT_BF16, kTilingKeyBf16, 8, 1, {1, 8}, 192);
}

TEST_F(QsagArch22TilingTest, accepts_consistent_topk_true)
{
    optiling::GenericBlockSparseAttentionGradCompileInfo compileInfo;
    auto attrs = MakeAttrs("TND");
    attrs.back() = {"is_consistent_topk", Ops::Transformer::AnyValue::CreateFrom<bool>(true)};
    gert::TilingContextPara context("GenericBlockSparseAttentionGrad", MakeInputs("TND", ge::DT_FLOAT16),
                                    MakeOutputs("TND", ge::DT_FLOAT16), attrs, &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, kTilingKeyFp16);
}

TEST_F(QsagArch22TilingTest, rejects_architecture_limits)
{
    optiling::GenericBlockSparseAttentionGradCompileInfo compileInfo;
    for (const auto& spec :
         std::vector<std::vector<int64_t>>{{514, 2, 64, 32}, {8, 2, 272, 64}, {8, 2, 64, 129}, {129, 1, 64, 65}}) {
        gert::TilingContextPara context("GenericBlockSparseAttentionGrad",
                                        MakeInputs("TND", ge::DT_FLOAT16, spec[0], spec[1], spec[2]),
                                        MakeOutputs("TND", ge::DT_FLOAT16, spec[0], spec[1], spec[2]),
                                        MakeAttrs("TND", {1, spec[3]}), &compileInfo, "Ascend910B", 40, 196608);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
}

TEST_F(QsagArch22TilingTest, mla_serializes_split_dimensions_with_new_keys)
{
    constexpr auto socInfo = R"({"hardware_info":{"L1_SIZE":524288,"UB_SIZE":196608,
        "L0A_SIZE":65536,"L0B_SIZE":65536,"L0C_SIZE":131072,"CORE_NUM":20,
        "cube_core_cnt":20,"vector_core_cnt":40,"socVersion":"Ascend910B"}})";
    optiling::GenericBlockSparseAttentionGradCompileInfo compileInfo;
    for (const auto dtype : {ge::DT_BF16, ge::DT_FLOAT16}) {
        auto inputs = MakeInputs("TND", dtype, kNq, kNk, 576);
        auto outputs = MakeOutputs("TND", dtype, kNq, kNk, 576);
        auto valueShape = MakeShape({kSk, kNk, 512});
        valueShape.MutableStorageShape().SetDim(2, 576);
        inputs[2] = TensorDescription(valueShape, dtype, ge::FORMAT_ND);
        inputs[3] = inputs[4] = TensorDescription(MakeShape({kSq, kNq, 512}), dtype, ge::FORMAT_ND);
        outputs[2] = TensorDescription(MakeShape({kSk, kNk, 512}), dtype, ge::FORMAT_ND);
        for (auto index : {1, 2}) {
            inputs[index].stride_ = gert::Stride({kNk * 576, 576, 1});
            inputs[index].hasStride_ = true;
        }
        gert::TilingContextPara context("GenericBlockSparseAttentionGrad", inputs, outputs, MakeAttrs("TND", {1, 4}),
                                        &compileInfo, "Ascend910B", socInfo, 4096);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(context, info));
        EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(false, false, dtype == ge::DT_BF16, 1));

        optiling::QsagMlaTilingDataArch22 schema;
        ASSERT_EQ(info.tilingDataSize, schema.GetDataSize());
        ASSERT_GT(info.tilingDataSize, optiling::QsagTilingDataArch22().GetDataSize());
        const std::array<uint64_t, 4> expectedMlaFields{512, 512, 576, 4096};
        std::array<uint64_t, 4> mlaFields{};
        std::memcpy(mlaFields.data(), info.tilingData.get() + info.tilingDataSize - sizeof(mlaFields),
                    sizeof(mlaFields));
        EXPECT_EQ(mlaFields, expectedMlaFields);

        auto deterministicContext = context;
        deterministicContext.deterministicInfo_ = 1;
        TilingInfo deterministic;
        ASSERT_TRUE(ExecuteTiling(deterministicContext, deterministic));
        EXPECT_EQ(deterministic.tilingKey, GET_TPL_TILING_KEY(true, false, dtype == ge::DT_BF16, 1));
        ASSERT_EQ(info.workspaceSizes.size(), 1U);
        ASSERT_EQ(deterministic.workspaceSizes.size(), 1U);
        EXPECT_GT(deterministic.workspaceSizes[0], info.workspaceSizes[0]);
        EXPECT_EQ(deterministic.tilingDataSize, info.tilingDataSize);

        auto wrongPitch = context;
        wrongPitch.inputTensorDesc_[2].stride_ = gert::Stride({kNk * 512, 512, 1});
        ExecuteTestCase(wrongPitch, ge::GRAPH_FAILED);

        // A 64 KiB L1 cannot hold both selected-K slots alongside Q/dOut and P/dS.
        const std::string l1Size = "524288";
        context.socInfoString_.replace(context.socInfoString_.find(l1Size), l1Size.size(), "65536");
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
}

TEST_F(QsagArch22TilingTest, rejects_tnd_query_capacity_too_small)
{
    optiling::GenericBlockSparseAttentionGradCompileInfo compileInfo;
    auto inputs = MakeInputs("TND", ge::DT_FLOAT16);
    inputs[6] = TensorDescription(MakeShape({kBatch, kNk, kSq / 2, kTopK}), ge::DT_INT32, ge::FORMAT_ND);
    inputs[7] = TensorDescription(MakeShape({kBatch, kNk, kSq / 2}), ge::DT_INT32, ge::FORMAT_ND);
    gert::TilingContextPara context("GenericBlockSparseAttentionGrad", inputs, MakeOutputs("TND", ge::DT_FLOAT16),
                                    MakeAttrs("TND"), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST_F(QsagArch22TilingTest, legacy_layout_one_falls_back_to_gbsag)
{
    optiling::GenericBlockSparseAttentionGradCompileInfo compileInfo;
    std::vector<int32_t> metadata(198, 0);
    const std::vector<std::string> layouts{"TND", "BNSD", "BSND"};
    for (size_t i = 0; i < layouts.size(); ++i) {
        const auto& layout = layouts[i];
        for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
            auto inputs = MakeInputs(layout, dtype, kNq, kNk, 128);
            inputs[6] = TensorDescription(MakeShape({kBatch, kNk, 1, kSq}), ge::DT_INT32, ge::FORMAT_ND);
            inputs[7] = TensorDescription(MakeShape({kBatch, kNk, 1}), ge::DT_INT32, ge::FORMAT_ND);
            inputs[8] = TensorDescription(MakeShape({198}), ge::DT_INT32, ge::FORMAT_ND, true, metadata.data());
            auto attrs = MakeAttrs(layout, {1, 128});
            attrs[3] = {"layout_sparse_pattern", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)};
            attrs[9] = {"residual_block_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)};
            gert::TilingContextPara context("GenericBlockSparseAttentionGrad", inputs,
                                            MakeOutputs(layout, dtype, kNq, kNk, 128), attrs, &compileInfo,
                                            "Ascend910B", 40, 196608);
            for (bool deterministic : {false, true}) {
                context.deterministicInfo_ = deterministic;
                ExecuteTestCase(context, ge::GRAPH_SUCCESS,
                                GET_TPL_TILING_KEY(deterministic, true, dtype == ge::DT_BF16, i));
            }
        }
    }
}
