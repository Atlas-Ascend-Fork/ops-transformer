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
#include <array>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "attention/generic_block_sparse_attention/op_host/generic_block_sparse_attention_tiling.h"
// UT-only cross-check against device Union UB packing.
#include "attention/generic_block_sparse_attention/op_kernel/arch35/gbsa_layout_utils.hpp"
#include "attention/generic_block_sparse_attention/op_kernel/arch92/gbsa_layout_utils_arch92.hpp"

using namespace std;
using namespace ge;
using namespace optiling;

class generic_block_sparse_attention_tiling_ut : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "generic_block_sparse_attention_tiling_ut SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "generic_block_sparse_attention_tiling_ut TearDown" << endl;
    }
};

namespace {
constexpr int64_t kBatch = 1;
constexpr int64_t kS1 = 4;
constexpr int64_t kS2 = 256;
constexpr int64_t kN1 = 4;
constexpr int64_t kN2 = 1;
constexpr int64_t kFp8HighPrecisionHeads = 16 * kN2;
constexpr int64_t kD = 128;
constexpr int64_t kTopK = 2;
constexpr int64_t kBlockSize = 128;
constexpr int64_t kBlockShapeX = 1;
constexpr int64_t kUnionBlockShapeX = 8;
constexpr uint64_t kUnionLseKeyOffset = 100000000ULL;
constexpr int64_t kT = kBatch * kS1;
constexpr int64_t kMaxBlocks = (kS2 + kBlockSize - 1) / kBlockSize;
constexpr int64_t kTotalQBlocks = kT;
constexpr float kScale = 1.0f / sqrt(static_cast<float>(kD));

// Expected host tiling keys (BSA-style bitfields; must match GenerateTilingKey).
constexpr uint64_t kFp16Tiling910B = 9200000071001002ULL;
constexpr uint64_t kFp16TndTndTiling910B = 9200000030001002ULL;
constexpr uint64_t kBf16Tiling910B = 9200000071023222ULL;
constexpr uint64_t kFp16HalfSmTiling910B = 9200000071101002ULL;
constexpr uint64_t kFp16Tiling950 = 9250000071101002ULL;
constexpr uint64_t kBf16Tiling950 = 9250000071123222ULL;
constexpr uint64_t kFp8Fp16Tiling950 = 9250000071101012ULL;
constexpr uint64_t kFp8Bf16Tiling950 = 9250000071101022ULL;
constexpr uint64_t kFp16BnbdTiling950 = 9250000081101002ULL;
constexpr uint64_t kBf16BnbdTiling950 = 9250000081123222ULL;
constexpr uint64_t kFp16BnbdNoMaskTiling950 = 9250000081100002ULL;

std::vector<int64_t> kBlockShape = {kBlockShapeX, kBlockSize};
std::vector<int64_t> kUnionBlockShape = {kUnionBlockShapeX, kBlockSize};

std::vector<gert::TilingContextPara::TensorDescription> MakeInputs(ge::DataType qkvDtype, int64_t headDim = kD,
                                                                   int64_t numHeads = kN1, int64_t kvHeads = kN2)
{
    return {
        {{{kT, numHeads, headDim}, {kT, numHeads, headDim}}, qkvDtype, ge::FORMAT_ND},
        {{{kMaxBlocks, kBlockSize, kvHeads, headDim}, {kMaxBlocks, kBlockSize, kvHeads, headDim}},
         qkvDtype,
         ge::FORMAT_ND},
        {{{kMaxBlocks, kBlockSize, kvHeads, headDim}, {kMaxBlocks, kBlockSize, kvHeads, headDim}},
         qkvDtype,
         ge::FORMAT_ND},
        {{{kvHeads, kTotalQBlocks, kTopK}, {kvHeads, kTotalQBlocks, kTopK}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{kvHeads, kTotalQBlocks}, {kvHeads, kTotalQBlocks}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{1024}, {1024}}, ge::DT_INT32, ge::FORMAT_ND},
        {{}, ge::DT_UNDEFINED, ge::FORMAT_ND},
        {{}, ge::DT_UNDEFINED, ge::FORMAT_ND},
        {{}, ge::DT_UNDEFINED, ge::FORMAT_ND},
        {{}, ge::DT_UNDEFINED, ge::FORMAT_ND},
        {{}, ge::DT_UNDEFINED, ge::FORMAT_ND},
        {{{kBatch + 1}, {kBatch + 1}}, ge::DT_INT64, ge::FORMAT_ND},
        {{}, ge::DT_UNDEFINED, ge::FORMAT_ND},
        {{}, ge::DT_UNDEFINED, ge::FORMAT_ND},
        {{{kBatch}, {kBatch}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{kBatch, kMaxBlocks}, {kBatch, kMaxBlocks}}, ge::DT_INT32, ge::FORMAT_ND},
    };
}

std::vector<gert::TilingContextPara::TensorDescription> MakeDenseInputs(ge::DataType qkvDtype, int64_t headDim = kD,
                                                                        int64_t topK = kTopK)
{
    auto inputs = MakeInputs(qkvDtype, headDim);
    inputs[1] = {{{kS2, kN2, headDim}, {kS2, kN2, headDim}}, qkvDtype, ge::FORMAT_ND};
    inputs[2] = inputs[1];
    inputs[3] = {{{kN2, kTotalQBlocks, topK}, {kN2, kTotalQBlocks, topK}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[12] = {{{kBatch + 1}, {kBatch + 1}}, ge::DT_INT64, ge::FORMAT_ND};
    inputs[15] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    return inputs;
}

uint32_t ReadTilingU32(const TilingInfo& tilingInfo, size_t byteOffset)
{
    uint32_t value = 0;
    std::memcpy(&value, tilingInfo.tilingData.get() + byteOffset, sizeof(uint32_t));
    return value;
}

uint64_t ReadTilingU64(const TilingInfo& tilingInfo, size_t byteOffset)
{
    uint64_t value = 0;
    std::memcpy(&value, tilingInfo.tilingData.get() + byteOffset, sizeof(uint64_t));
    return value;
}

std::vector<gert::TilingContextPara::TensorDescription> MakeOutputs(ge::DataType outDtype, bool returnLse,
                                                                    int64_t headDim = kD, int64_t numHeads = kN1)
{
    if (returnLse) {
        return {
            {{{kT, numHeads, headDim}, {kT, numHeads, headDim}}, outDtype, ge::FORMAT_ND},
            {{{kT, numHeads, 1}, {kT, numHeads, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        };
    }
    return {
        {{{kT, numHeads, headDim}, {kT, numHeads, headDim}}, outDtype, ge::FORMAT_ND},
        {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
    };
}

std::vector<gert::TilingContextPara::OpAttr> MakeAttrs(
    int64_t maskType, int64_t quantType, int64_t softmaxPrec, int64_t returnLse, float dstTypeMax = 0.0f,
    int64_t winLeft = -1, int64_t winRight = -1, int64_t layoutSparsePattern = 4, const std::string& layoutQ = "TND",
    const std::string& layoutKv = "PA_BBND", int64_t residualBlockMode = 0, bool isConsistentTopk = false,
    const std::vector<int64_t>& blockShape = kBlockShape, float scaleValue = kScale)
{
    return {
        {"block_shape", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(blockShape)},
        {"layout_q", Ops::Transformer::AnyValue::CreateFrom<std::string>(layoutQ)},
        {"layout_kv", Ops::Transformer::AnyValue::CreateFrom<std::string>(layoutKv)},
        {"layout_sparse_pattern", Ops::Transformer::AnyValue::CreateFrom<int64_t>(layoutSparsePattern)},
        {"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(scaleValue)},
        {"mask_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(maskType)},
        {"quant_type", Ops::Transformer::AnyValue::CreateFrom<int64_t>(quantType)},
        {"dst_type_max", Ops::Transformer::AnyValue::CreateFrom<float>(dstTypeMax)},
        {"softmax_precision", Ops::Transformer::AnyValue::CreateFrom<int64_t>(softmaxPrec)},
        {"win_left", Ops::Transformer::AnyValue::CreateFrom<int64_t>(winLeft)},
        {"win_right", Ops::Transformer::AnyValue::CreateFrom<int64_t>(winRight)},
        {"return_softmax_lse", Ops::Transformer::AnyValue::CreateFrom<int64_t>(returnLse)},
        {"residual_block_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(residualBlockMode)},
        {"is_consistent_topk", Ops::Transformer::AnyValue::CreateFrom<bool>(isConsistentTopk)},
    };
}

gert::TilingContextPara::TensorDescription MakeTensorDescription(const gert::Shape& shape, ge::DataType dtype)
{
    gert::StorageShape storageShape;
    storageShape.MutableOriginShape() = shape;
    storageShape.MutableStorageShape() = shape;
    return {storageShape, dtype, ge::FORMAT_ND};
}

void CheckA8C4Tiling(const std::string& layoutQ, const std::string& layoutKv, int64_t qSeq, int64_t kvHeads,
                     ge::graphStatus expectedStatus, uint64_t expectedKey = 0)
{
    SCOPED_TRACE(testing::Message() << "Q layout: " << layoutQ << ", KV layout: " << layoutKv << ", Qs: " << qSeq
                                    << ", KV heads: " << kvHeads);
    const int64_t qHeads = kvHeads * kN1;
    const bool paged = layoutKv == "PA_BBND" || layoutKv == "PA_BNBD";
    const bool tnd = layoutQ == "TND";
    const bool bnsd = layoutQ == "BNSD";
    const auto qShape = tnd  ? gert::Shape({qSeq, qHeads, kD}) :
                        bnsd ? gert::Shape({kBatch, qHeads, qSeq, kD}) :
                               gert::Shape({kBatch, qSeq, qHeads, kD});
    gert::Shape kvShape;
    if (paged) {
        kvShape = layoutKv == "PA_BNBD" ? gert::Shape({kMaxBlocks, kvHeads, kBlockSize, kD}) :
                                          gert::Shape({kMaxBlocks, kBlockSize, kvHeads, kD});
    } else if (tnd) {
        kvShape = gert::Shape({kS2, kvHeads, kD});
    } else {
        kvShape = bnsd ? gert::Shape({kBatch, kvHeads, kS2, kD}) : gert::Shape({kBatch, kS2, kvHeads, kD});
    }
    auto scaleShape = kvShape;
    scaleShape.SetDim(scaleShape.GetDimNum() - 1U, kD / 16);
    auto inputs = MakeInputs(ge::DT_FLOAT8_E4M3FN, kD, qHeads, kvHeads);
    inputs[0] = MakeTensorDescription(qShape, ge::DT_FLOAT8_E4M3FN);
    inputs[1] = MakeTensorDescription(kvShape, ge::DT_FLOAT4_E2M1);
    inputs[2] = inputs[1];
    const int64_t qBlocks = kBatch * qSeq;
    inputs[3] = {{{kvHeads, qBlocks, kTopK}, {kvHeads, qBlocks, kTopK}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{kvHeads, qBlocks}, {kvHeads, qBlocks}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[8] = MakeTensorDescription(scaleShape, ge::DT_BF16);
    inputs[9] = inputs[8];
    if (!tnd) {
        inputs[11] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
        inputs[13] = {{{kBatch}, {kBatch}}, ge::DT_INT32, ge::FORMAT_ND};
    } else if (!paged) {
        inputs[12] = inputs[11];
    }
    if (!paged) {
        inputs[15] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    }
    auto outputs = MakeOutputs(ge::DT_BF16, false, kD, qHeads);
    outputs[0] = MakeTensorDescription(qShape, ge::DT_BF16);

    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara ctx("GenericBlockSparseAttention", inputs, outputs,
                                MakeAttrs(0, 8, 0, 0, 0.0f, -1, -1, 4, layoutQ, layoutKv), &compileInfo, "Ascend950",
                                32, 262144);
    if (expectedStatus == ge::GRAPH_SUCCESS) {
        ExecuteTestCase(ctx, expectedStatus, expectedKey);
    } else {
        ExecuteTestCase(ctx, expectedStatus);
    }
}
} // namespace

namespace {
constexpr int64_t kMxfp4Mode = 4;
constexpr int64_t kMxfp4KvHeads = 2;
constexpr int64_t kMxfp4QHeads = kN1 * kMxfp4KvHeads;
constexpr std::array<size_t, 4> kMxfp4PageInputs{1, 2, 8, 9};

std::vector<gert::TilingContextPara::TensorDescription> MakeMxfp4PagedInputs(bool bnbd, int64_t dim)
{
    auto inputs = MakeInputs(ge::DT_FLOAT4_E2M1, dim, kMxfp4QHeads, kMxfp4KvHeads);
    const int64_t first = bnbd ? kMxfp4KvHeads : kBlockSize;
    const int64_t second = bnbd ? kBlockSize : kMxfp4KvHeads;
    inputs[1] = MakeTensorDescription({kMaxBlocks, first, second, dim}, ge::DT_FLOAT4_E2M1);
    inputs[2] = inputs[1];
    inputs[7] = MakeTensorDescription({kT, kMxfp4QHeads, dim / 64, 2}, ge::DT_FLOAT8_E8M0);
    inputs[8] = MakeTensorDescription({kMaxBlocks, first, second, dim / 64, 2}, ge::DT_FLOAT8_E8M0);
    constexpr int64_t pairs = kBlockSize / 64;
    inputs[9] = MakeTensorDescription({kMaxBlocks, bnbd ? kMxfp4KvHeads : pairs, bnbd ? pairs : kMxfp4KvHeads, dim, 2},
                                      ge::DT_FLOAT8_E8M0);
    return inputs;
}

void SetPageStride(gert::TilingContextPara::TensorDescription& tensor, int64_t pageStride)
{
    const auto& logical = tensor.shape_.GetOriginShape();
    tensor.hasStride_ = true;
    tensor.stride_.SetDimNum(logical.GetDimNum());
    int64_t pageSpan = 1;
    for (size_t axis = logical.GetDimNum() - 1; axis > 0; --axis) {
        tensor.stride_.SetStride(axis, pageSpan);
        pageSpan *= logical.GetDim(axis);
    }
    tensor.stride_.SetStride(0, pageStride);
    // ACLNN's view has an independent flat backing allocation for paged inputs.
    tensor.shape_.MutableStorageShape() = gert::Shape({(logical.GetDim(0) - 1) * pageStride + pageSpan});
}

bool RunMxfp4PagedTiling(const std::vector<gert::TilingContextPara::TensorDescription>& inputs, bool bnbd, int64_t dim,
                         TilingInfo& info)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara ctx(
        "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_BF16, false, dim, kMxfp4QHeads),
        MakeAttrs(0, kMxfp4Mode, 0, 0, 0.0f, -1, -1, 4, "TND", bnbd ? "PA_BNBD" : "PA_BBND", 0, false, {1, 16}),
        &compileInfo, "Ascend950", 32, 262144);
    return ExecuteTiling(ctx, info);
}

} // namespace

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp4_paged_independent_strides)
{
    // Offsets in the serialized GenericBlockSparseAttentionTilingData layout.
    constexpr std::array<size_t, 4> pitchOffsets{104, 112, 280, 288};
    constexpr size_t wordsOffset = 240;
    for (const bool bnbd : {false, true}) {
        const int64_t dim = bnbd ? 256 : 192;
        SCOPED_TRACE(bnbd ? "PA_BNBD" : "PA_BBND");
        const int64_t page = kBlockSize * kMxfp4KvHeads * dim;
        const int64_t scalePage = page / 32;
        const std::array<int64_t, 4> compact{page, page, scalePage, scalePage};
        const std::array<int64_t, 4> padding{kMxfp4KvHeads * dim, 2 * kMxfp4KvHeads * dim, 3 * kMxfp4KvHeads * dim / 32,
                                             kMxfp4KvHeads * dim * 2};
        const uint64_t compactKey = bnbd ? 9250006081000022ULL : 9250006071000022ULL;
        const auto dense = MakeMxfp4PagedInputs(bnbd, dim);
        TilingInfo compactInfo;
        ASSERT_TRUE(RunMxfp4PagedTiling(dense, bnbd, dim, compactInfo));
        ASSERT_GE(compactInfo.tilingDataSize, pitchOffsets.back() + sizeof(uint64_t));
        EXPECT_EQ(compactInfo.tilingKey, compactKey);
        EXPECT_EQ(ReadTilingU64(compactInfo, pitchOffsets[0]), page);
        EXPECT_EQ(ReadTilingU64(compactInfo, pitchOffsets[1]), page);
        EXPECT_EQ(ReadTilingU64(compactInfo, pitchOffsets[2]), scalePage);
        EXPECT_EQ(ReadTilingU64(compactInfo, pitchOffsets[3]), scalePage);
        const uint32_t compactWords = ReadTilingU32(compactInfo, wordsOffset);
        ASSERT_GT(compactWords, 0U);
        // Shared proportional padding and independent page strides both reuse the same PA tiling key.
        {
            auto sharedInputs = dense;
            const std::array<int64_t, 4> shared{2 * page, 2 * page, 2 * scalePage, 2 * scalePage};
            for (size_t i = 0; i < kMxfp4PageInputs.size(); ++i) {
                SetPageStride(sharedInputs[kMxfp4PageInputs[i]], shared[i]);
            }
            TilingInfo sharedInfo;
            ASSERT_TRUE(RunMxfp4PagedTiling(sharedInputs, bnbd, dim, sharedInfo));
            EXPECT_EQ(sharedInfo.tilingKey, compactKey);
            for (size_t i = 0; i < shared.size(); ++i) {
                EXPECT_EQ(ReadTilingU64(sharedInfo, pitchOffsets[i]), shared[i])
                    << "Tensor slot " << kMxfp4PageInputs[i];
            }
            EXPECT_EQ(ReadTilingU32(sharedInfo, wordsOffset), compactWords);
        }
        for (const unsigned gaps : {1U, 2U, 4U, 8U, 15U}) {
            SCOPED_TRACE(gaps);
            auto inputs = dense;
            auto expected = compact;
            for (size_t i = 0; i < kMxfp4PageInputs.size(); ++i) {
                if ((gaps & (1U << i)) != 0U) {
                    expected[i] += padding[i];
                    SetPageStride(inputs[kMxfp4PageInputs[i]], expected[i]);
                }
            }
            TilingInfo info;
            ASSERT_TRUE(RunMxfp4PagedTiling(inputs, bnbd, dim, info));
            ASSERT_GE(info.tilingDataSize, pitchOffsets.back() + sizeof(uint64_t));
            EXPECT_EQ(info.tilingKey, compactKey);
            for (size_t i = 0; i < expected.size(); ++i) {
                EXPECT_EQ(ReadTilingU64(info, pitchOffsets[i]), expected[i]) << "Tensor slot " << kMxfp4PageInputs[i];
            }
            EXPECT_EQ(ReadTilingU32(info, wordsOffset), compactWords);
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp4_rejects_malformed_page_strides)
{
    constexpr int64_t dim = 192;
    const int64_t page = kBlockSize * kMxfp4KvHeads * dim;
    const int64_t scalePage = page / 32;
    for (const size_t slot : kMxfp4PageInputs) {
        SCOPED_TRACE(slot);
        const int64_t compact = slot < 8 ? page : scalePage;
        for (const int64_t stride : {int64_t{0}, -compact, compact - 1, compact + 1}) {
            SCOPED_TRACE(stride);
            auto inputs = MakeMxfp4PagedInputs(false, dim);
            SetPageStride(inputs[slot], compact);
            inputs[slot].stride_.SetStride(0, stride);
            TilingInfo info;
            EXPECT_FALSE(RunMxfp4PagedTiling(inputs, false, dim, info));
        }
        auto inputs = MakeMxfp4PagedInputs(false, dim);
        SetPageStride(inputs[slot], compact);
        auto& stride = inputs[slot].stride_;
        const size_t rank = stride.GetDimNum();
        stride.SetDimNum(rank - 1);
        TilingInfo info;
        EXPECT_FALSE(RunMxfp4PagedTiling(inputs, false, dim, info));
        stride.SetDimNum(rank);
        stride.SetStride(rank - 1, 2);
        EXPECT_FALSE(RunMxfp4PagedTiling(inputs, false, dim, info));
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, a8c4_batched_q_sequence_boundary)
{
    CheckA8C4Tiling("BSND", "BSND", 16, 1, ge::GRAPH_SUCCESS, 9251000020000024ULL);
    CheckA8C4Tiling("BSND", "BSND", 17, 1, ge::GRAPH_FAILED);
    CheckA8C4Tiling("BNSD", "BNSD", 16, 1, ge::GRAPH_SUCCESS, 9251000010000023ULL);
    CheckA8C4Tiling("BNSD", "BNSD", 17, 1, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, a8c4_interleaved_kv_head_boundary)
{
    struct LayoutCase {
        const char* q;
        const char* kv;
        uint64_t key;
    };
    for (const auto& layout :
         {LayoutCase{"TND", "TND", 9251000030000022ULL}, LayoutCase{"BSND", "BSND", 9251000020000024ULL},
          LayoutCase{"TND", "PA_BBND", 9251000071000022ULL}}) {
        CheckA8C4Tiling(layout.q, layout.kv, 16, 1, ge::GRAPH_SUCCESS, layout.key);
        CheckA8C4Tiling(layout.q, layout.kv, 16, 5, ge::GRAPH_SUCCESS, layout.key);
        CheckA8C4Tiling(layout.q, layout.kv, 16, 6, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, a8c4_contiguous_kv_allows_six_heads)
{
    CheckA8C4Tiling("BNSD", "BNSD", 16, 1, ge::GRAPH_SUCCESS, 9251000010000023ULL);
    CheckA8C4Tiling("BNSD", "BNSD", 16, 6, ge::GRAPH_SUCCESS, 9251000010000023ULL);
    CheckA8C4Tiling("TND", "PA_BNBD", 16, 1, ge::GRAPH_SUCCESS, 9251000081000022ULL);
    CheckA8C4Tiling("TND", "PA_BNBD", 16, 6, ge::GRAPH_SUCCESS, 9251000081000022ULL);
}

TEST_F(generic_block_sparse_attention_tiling_ut, arch22_small_m_kv_tile_after_quantization_removal)
{
    // Serialized baseTileInfo.kvBaseTile; guard the original small-M boundary.
    constexpr size_t kKvBaseTileOffset = 180U;
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int64_t dim : {128, 192, 256}) {
            for (int64_t heads : {1, 16, 17}) {
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara context("GenericBlockSparseAttention", MakeInputs(dtype, dim, heads, 1),
                                                MakeOutputs(dtype, false, dim, heads), MakeAttrs(1, 0, 0, 0),
                                                &compileInfo, "Ascend910B", 40, 196608);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(context, info));
                EXPECT_EQ(ReadTilingU32(info, kKvBaseTileOffset), heads <= 16 ? 512U : 256U)
                    << "dtype=" << dtype << ", D=" << dim << ", G=" << heads;
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, generalized_y_arch35)
{
    for (int64_t y : {1, 3, 16, 17, 63, 64, 65, 95, 127, 128}) {
        for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
            for (bool paged : {false, true}) {
                auto inputs = MakeInputs(dtype);
                if (!paged) {
                    inputs[1] = {{{kS2, kN2, kD}, {kS2, kN2, kD}}, dtype, ge::FORMAT_ND};
                    inputs[2] = inputs[1];
                    inputs[12] = {{{kBatch + 1}, {kBatch + 1}}, ge::DT_INT64, ge::FORMAT_ND};
                    inputs[15] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                }
                GenericBlockSparseAttentionCompileInfo compileInfo;
                const uint64_t key = paged ? (dtype == ge::DT_FLOAT16 ? kFp16Tiling950 : kBf16Tiling950) :
                                             (dtype == ge::DT_FLOAT16 ? 9250000030101002ULL : 9250000030123222ULL);
                gert::TilingContextPara ctx(
                    "GenericBlockSparseAttention", inputs, MakeOutputs(dtype, false),
                    MakeAttrs(1, 0, 1, 0, 0.0f, -1, -1, 4, "TND", paged ? "PA_BBND" : "TND", 0, false, {1, y}),
                    &compileInfo, "Ascend950", 32, 262144);
                ExecuteTestCase(ctx, ge::GRAPH_SUCCESS, key);
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, generalized_y_rejects_out_of_range)
{
    for (int64_t y : {int64_t(0), int64_t(-1), int64_t(129), int64_t(256), int64_t(257), int64_t(4294967297LL)}) {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                    MakeOutputs(ge::DT_FLOAT16, false),
                                    MakeAttrs(1, 0, 1, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {1, y}),
                                    &compileInfo, "Ascend950", 32, 262144);
        ExecuteTestCase(ctx, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, tnd_paged_fp16_910b)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 0, 0, 0), &compileInfo,
                                              "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp16Tiling910B);
}

namespace {
auto MakeInt8Inputs(ge::DataType scaleDtype = ge::DT_FLOAT, int64_t dim = 256)
{
    auto inputs = MakeInputs(ge::DT_INT8, dim);
    inputs[7] = {{{kT, kN1}, {kT, kN1}}, scaleDtype, ge::FORMAT_ND};
    inputs[8] = {{{kMaxBlocks, kN2, kBlockSize}, {kMaxBlocks, kN2, kBlockSize}}, scaleDtype, ge::FORMAT_ND};
    inputs[9] = {{{kN2, dim}, {kN2, dim}}, scaleDtype, ge::FORMAT_ND};
    inputs[10] = {{{1}, {1}}, scaleDtype, ge::FORMAT_ND};
    return inputs;
}
} // namespace

TEST_F(generic_block_sparse_attention_tiling_ut, int8_external_scales_910b)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara context("GenericBlockSparseAttention", MakeInt8Inputs(), MakeOutputs(dtype, false, 256),
                                        MakeAttrs(1, 7, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
        ExecuteTestCase(context, ge::GRAPH_SUCCESS,
                        dtype == ge::DT_FLOAT16 ? 9200000071001032ULL : 9200000071001042ULL);
    }
}

namespace {
// Serialized tiling-data offsets (declaration order, natural alignment).
constexpr size_t kKScaleStride0Offset = 280U;
constexpr size_t kVScaleStride0Offset = 288U;

// Paged ACLNN inputs are views over a flat allocation; origin shape and stride carry the layout.
void SetPagedFirstAxisStride(gert::TilingContextPara::TensorDescription& tensor, int64_t dim0Stride)
{
    const auto& logical = tensor.shape_.GetOriginShape();
    int64_t innerSpan = 1;
    tensor.hasStride_ = true;
    tensor.stride_.SetDimNum(logical.GetDimNum());
    for (size_t axis = logical.GetDimNum() - 1; axis > 0; --axis) {
        tensor.stride_.SetStride(axis, innerSpan);
        innerSpan *= logical.GetDim(axis);
    }
    tensor.stride_.SetStride(0, dim0Stride);
    tensor.shape_.MutableStorageShape() = gert::Shape({(logical.GetDim(0) - 1) * dim0Stride + innerSpan});
}

std::vector<gert::TilingContextPara::TensorDescription> MakeInt8PagedInputs(const std::string& layoutKv, int64_t dim,
                                                                            int64_t kvHeads, int64_t groupSize = kN1)
{
    const int64_t qHeads = groupSize * kvHeads;
    auto inputs = MakeInputs(ge::DT_INT8, dim, qHeads, kvHeads);
    if (layoutKv == "PA_BNBD") {
        inputs[1] = {{{kMaxBlocks, kvHeads, kBlockSize, dim}, {kMaxBlocks, kvHeads, kBlockSize, dim}},
                     ge::DT_INT8,
                     ge::FORMAT_ND};
        inputs[2] = inputs[1];
    }
    inputs[7] = {{{kT, qHeads}, {kT, qHeads}}, ge::DT_FLOAT, ge::FORMAT_ND};
    inputs[8] = {{{kMaxBlocks, kvHeads, kBlockSize}, {kMaxBlocks, kvHeads, kBlockSize}}, ge::DT_FLOAT, ge::FORMAT_ND};
    inputs[9] = {{{kvHeads, dim}, {kvHeads, dim}}, ge::DT_FLOAT, ge::FORMAT_ND};
    inputs[10] = {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND};
    return inputs;
}

bool RunInt8PagedTiling(const std::vector<gert::TilingContextPara::TensorDescription>& inputs,
                        const std::string& layoutKv, int64_t dim, int64_t kvHeads, TilingInfo& info)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara context("GenericBlockSparseAttention", inputs,
                                    MakeOutputs(ge::DT_FLOAT16, false, dim, kN1 * kvHeads),
                                    MakeAttrs(1, 7, 0, 0, 0.0f, -1, -1, 4, "TND", layoutKv, 0, false, {1, 4}),
                                    &compileInfo, "Ascend910B", 40, 196608);
    return ExecuteTiling(context, info);
}
} // namespace

TEST_F(generic_block_sparse_attention_tiling_ut, int8_paged_independent_scale_strides)
{
    constexpr int64_t kvHeads = 2;
    constexpr int64_t dim = 256;
    const int64_t compactKScale = kvHeads * kBlockSize;
    const int64_t kvStride = kBlockSize * kvHeads * dim + kvHeads * dim;
    for (const std::string layoutKv : {"PA_BBND", "PA_BNBD"}) {
        SCOPED_TRACE(layoutKv);
        auto inputs = MakeInt8PagedInputs(layoutKv, dim, kvHeads);
        TilingInfo compactInfo;
        ASSERT_TRUE(RunInt8PagedTiling(inputs, layoutKv, dim, kvHeads, compactInfo));
        EXPECT_EQ(ReadTilingU64(compactInfo, kKScaleStride0Offset), static_cast<uint64_t>(compactKScale));
        EXPECT_EQ(ReadTilingU64(compactInfo, kVScaleStride0Offset), static_cast<uint64_t>(dim));
        SetPagedFirstAxisStride(inputs[1], kvStride);
        SetPagedFirstAxisStride(inputs[2], kvStride);
        SetPagedFirstAxisStride(inputs[8], compactKScale + 37);
        SetPagedFirstAxisStride(inputs[9], dim + 9);
        TilingInfo stridedInfo;
        ASSERT_TRUE(RunInt8PagedTiling(inputs, layoutKv, dim, kvHeads, stridedInfo));
        EXPECT_EQ(stridedInfo.tilingKey, compactInfo.tilingKey);
        EXPECT_EQ(ReadTilingU64(stridedInfo, kKScaleStride0Offset), static_cast<uint64_t>(compactKScale + 37));
        EXPECT_EQ(ReadTilingU64(stridedInfo, kVScaleStride0Offset), static_cast<uint64_t>(dim + 9));
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_rejects_malformed_scale_strides)
{
    struct BadStride {
        size_t slot;
        int64_t stride;
    };
    constexpr int64_t kvHeads = 2;
    constexpr int64_t dim = 256;
    const int64_t compactKScale = kvHeads * kBlockSize;
    for (const auto& bad :
         {BadStride{8U, compactKScale - 1}, BadStride{8U, 0}, BadStride{9U, dim - 1}, BadStride{9U, -dim}}) {
        SCOPED_TRACE(testing::Message() << "slot " << bad.slot << ", stride " << bad.stride);
        auto inputs = MakeInt8PagedInputs("PA_BBND", dim, kvHeads);
        SetPagedFirstAxisStride(inputs[bad.slot], bad.stride);
        TilingInfo info;
        EXPECT_FALSE(RunInt8PagedTiling(inputs, "PA_BBND", dim, kvHeads, info));
    }
    // Only dim0 may carry a hole; an explicit stride must match the scale rank.
    auto inner = MakeInt8PagedInputs("PA_BBND", dim, kvHeads);
    inner[8].hasStride_ = true;
    inner[8].stride_ = gert::Stride({compactKScale, 1, kvHeads});
    TilingInfo innerInfo;
    EXPECT_FALSE(RunInt8PagedTiling(inner, "PA_BBND", dim, kvHeads, innerInfo));
    auto rank = MakeInt8PagedInputs("PA_BBND", dim, kvHeads);
    SetPagedFirstAxisStride(rank[8], compactKScale);
    rank[8].stride_.SetDimNum(2);
    TilingInfo rankInfo;
    EXPECT_FALSE(RunInt8PagedTiling(rank, "PA_BBND", dim, kvHeads, rankInfo));
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_tnd_seqused_q)
{
    auto inputs = MakeInt8Inputs();
    inputs[13] = {{{kBatch}, {kBatch}}, ge::DT_INT32, ge::FORMAT_ND};
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara context("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false, 256),
                                    MakeAttrs(1, 7, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, 9200000071001032ULL);
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_rejects_token_head_scale_layout)
{
    auto inputs = MakeInt8Inputs();
    inputs[8] = {{{kMaxBlocks, kBlockSize, kN2}, {kMaxBlocks, kBlockSize, kN2}}, ge::DT_FLOAT, ge::FORMAT_ND};
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara context("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false, 256),
                                    MakeAttrs(1, 7, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_dense_tnd_head_token_scales)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (bool usedKv : {false, true}) {
            auto inputs = MakeDenseInputs(ge::DT_INT8, 256);
            auto scales = MakeInt8Inputs();
            for (uint32_t i : {7U, 9U, 10U}) {
                inputs[i] = scales[i];
            }
            inputs[8] = {{{kN2, kS2}, {kN2, kS2}}, ge::DT_FLOAT, ge::FORMAT_ND};
            if (!usedKv) {
                inputs[14] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
            }
            GenericBlockSparseAttentionCompileInfo compileInfo;
            gert::TilingContextPara context("GenericBlockSparseAttention", inputs, MakeOutputs(dtype, false, 256),
                                            MakeAttrs(1, 7, 0, 0, 0.0f, -1, -1, 4, "TND", "TND"), &compileInfo,
                                            "Ascend910B", 40, 196608);
            ExecuteTestCase(context, ge::GRAPH_SUCCESS,
                            dtype == ge::DT_FLOAT16 ? 9200000071001032ULL : 9200000071001042ULL);
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_dense_rejects_wrong_scale_or_missing_cu)
{
    for (uint32_t option = 0; option < 3; ++option) {
        auto inputs = MakeDenseInputs(ge::DT_INT8, 256);
        auto scales = MakeInt8Inputs();
        for (uint32_t i : {7U, 9U, 10U}) {
            inputs[i] = scales[i];
        }
        inputs[8] = {{{kN2, kS2}, {kN2, kS2}}, ge::DT_FLOAT, ge::FORMAT_ND};
        if (option == 0) {
            inputs[8] = {{{kS2, kN2}, {kS2, kN2}}, ge::DT_FLOAT, ge::FORMAT_ND};
        } else if (option == 1) {
            inputs[8] = scales[8];
        } else {
            inputs[12] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
        }
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara context("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false, 256),
                                        MakeAttrs(1, 7, 0, 0, 0.0f, -1, -1, 4, "TND", "TND"), &compileInfo,
                                        "Ascend910B", 40, 196608);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_power_of_two_block_y)
{
    for (int64_t residual : {0, 1}) {
        for (int64_t y : {4, 8, 16, 32, 64, 128}) {
            for (bool paged : {false, true}) {
                auto inputs = paged ? MakeInt8Inputs() : MakeDenseInputs(ge::DT_INT8, 256);
                if (!paged) {
                    auto scales = MakeInt8Inputs();
                    for (uint32_t i : {7U, 9U, 10U}) {
                        inputs[i] = scales[i];
                    }
                    inputs[8] = {{{kN2, kS2}, {kN2, kS2}}, ge::DT_FLOAT, ge::FORMAT_ND};
                }
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara context(
                    "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false, 256),
                    MakeAttrs(1, 7, 0, 0, 0.0f, -1, -1, 4, "TND", paged ? "PA_BBND" : "TND", residual, false, {1, y}),
                    &compileInfo, "Ascend910B", 40, 196608);
                ExecuteTestCase(context, ge::GRAPH_SUCCESS, 9200000071001032ULL);
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_lse_power_of_two_block_y)
{
    for (int64_t residual : {0, 1}) {
        for (int64_t y : {4, 8, 16, 32, 64, 128}) {
            for (bool paged : {false, true}) {
                auto inputs = paged ? MakeInt8Inputs() : MakeDenseInputs(ge::DT_INT8, 256);
                if (!paged) {
                    auto scales = MakeInt8Inputs();
                    for (uint32_t i : {7U, 9U, 10U}) {
                        inputs[i] = scales[i];
                    }
                    inputs[8] = {{{kN2, kS2}, {kN2, kS2}}, ge::DT_FLOAT, ge::FORMAT_ND};
                }
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara context(
                    "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, true, 256),
                    MakeAttrs(1, 7, 0, 1, 0.0f, -1, -1, 4, "TND", paged ? "PA_BBND" : "TND", residual, false, {1, y}),
                    &compileInfo, "Ascend910B", 40, 196608);
                ExecuteTestCase(context, ge::GRAPH_SUCCESS, 9200000171001032ULL);
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_generalized_head_dimension)
{
    for (int64_t dim : {128, 192, 256}) {
        for (bool paged : {false, true}) {
            for (int64_t residual : {0, 1}) {
                auto scales = MakeInt8Inputs(ge::DT_FLOAT, dim);
                auto inputs = paged ? scales : MakeDenseInputs(ge::DT_INT8, dim);
                if (!paged) {
                    for (uint32_t i : {7U, 9U, 10U}) {
                        inputs[i] = scales[i];
                    }
                    inputs[8] = {{{kN2, kS2}, {kN2, kS2}}, ge::DT_FLOAT, ge::FORMAT_ND};
                }
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara context(
                    "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false, dim),
                    MakeAttrs(1, 7, 0, 0, 0.0f, -1, -1, 4, "TND", paged ? "PA_BBND" : "TND", residual, false, {1, 4}),
                    &compileInfo, "Ascend910B", 40, 196608);
                ExecuteTestCase(context, ge::GRAPH_SUCCESS, 9200000071001032ULL);
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_requires_all_four_scales)
{
    for (uint32_t input = 7; input <= 10; ++input) {
        auto inputs = MakeInt8Inputs();
        inputs[input] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara context("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false, 256),
                                        MakeAttrs(1, 7, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_no_mask_910b)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara context("GenericBlockSparseAttention", MakeInt8Inputs(),
                                    MakeOutputs(ge::DT_FLOAT16, false, 256), MakeAttrs(0, 7, 0, 0), &compileInfo,
                                    "Ascend910B", 40, 196608);
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, 9200000071001032ULL);
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_generalized_group_size)
{
    for (int64_t group : {1, 12, 16, 129}) {
        auto inputs = MakeInt8Inputs();
        inputs[0] = MakeInputs(ge::DT_INT8, 256, group)[0];
        inputs[7] = {{{kT, group}, {kT, group}}, ge::DT_FLOAT, ge::FORMAT_ND};
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara context("GenericBlockSparseAttention", inputs,
                                        MakeOutputs(ge::DT_FLOAT16, false, 256, group), MakeAttrs(1, 7, 0, 0),
                                        &compileInfo, "Ascend910B", 40, 196608);
        ExecuteTestCase(context, group <= 16 ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED,
                        group <= 16 ? 9200000071001032ULL : 0ULL);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_rejects_unsupported_shapes)
{
    for (int64_t dim : {257, 512}) {
        auto inputs = MakeInt8Inputs();
        auto qkv = MakeInputs(ge::DT_INT8, dim);
        for (uint32_t i = 0; i < 3; ++i) {
            inputs[i] = qkv[i];
        }
        inputs[9] = {{{kN2, dim}, {kN2, dim}}, ge::DT_FLOAT, ge::FORMAT_ND};
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara context("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false, dim),
                                        MakeAttrs(1, 7, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
    for (int64_t y : {0, 3, 7, 127, 256}) {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara context("GenericBlockSparseAttention", MakeInt8Inputs(),
                                        MakeOutputs(ge::DT_FLOAT16, false, 256),
                                        MakeAttrs(1, 7, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {1, y}),
                                        &compileInfo, "Ascend910B", 40, 196608);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_rejects_unimplemented_options)
{
    for (uint32_t option : {0U, 2U}) {
        auto inputs = MakeInt8Inputs();
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara context(
            "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false, 256),
            MakeAttrs(1, option == 0 ? 0 : 7, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", option == 2 ? 2 : 0),
            &compileInfo, "Ascend910B", 40, 196608);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_rejects_incorrect_scale_dtype_and_shape)
{
    for (uint32_t input = 7; input <= 10; ++input) {
        for (bool wrongDtype : {false, true}) {
            auto inputs = MakeInt8Inputs();
            if (wrongDtype) {
                inputs[input] = MakeInt8Inputs(ge::DT_FLOAT16)[input];
            } else {
                inputs[input] = {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND};
            }
            GenericBlockSparseAttentionCompileInfo compileInfo;
            gert::TilingContextPara context("GenericBlockSparseAttention", inputs,
                                            MakeOutputs(ge::DT_FLOAT16, false, 256), MakeAttrs(1, 7, 0, 0),
                                            &compileInfo, "Ascend910B", 40, 196608);
            ExecuteTestCase(context, ge::GRAPH_FAILED);
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_rejects_unsupported_precision_and_soc)
{
    for (bool arch35 : {false, true}) {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara context("GenericBlockSparseAttention", MakeInt8Inputs(),
                                        MakeOutputs(ge::DT_FLOAT16, false, 256), MakeAttrs(1, 7, arch35 ? 0 : 1, 0),
                                        &compileInfo, arch35 ? "Ascend950" : "Ascend910B", 40, 196608);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, tnd_paged_fp16_halfsm_910b)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 0, 1, 0), &compileInfo,
                                              "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp16HalfSmTiling910B);
}

TEST_F(generic_block_sparse_attention_tiling_ut, tnd_paged_bf16_910b)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_BF16),
                                              MakeOutputs(ge::DT_BF16, false), MakeAttrs(1, 0, 0, 0), &compileInfo,
                                              "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kBf16Tiling910B);
}

TEST_F(generic_block_sparse_attention_tiling_ut, return_softmax_lse_sets_tiling_key)
{
    constexpr uint64_t kFp16Tiling910BLse = kFp16Tiling910B + 100000000ULL;
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                              MakeOutputs(ge::DT_FLOAT16, true), MakeAttrs(1, 0, 0, 1), &compileInfo,
                                              "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp16Tiling910BLse);
}

TEST_F(generic_block_sparse_attention_tiling_ut, tnd_paged_fp16_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 0, 1, 0), &compileInfo,
                                              "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp16Tiling950);
}

TEST_F(generic_block_sparse_attention_tiling_ut, nonquant_950_rejects_head_dim_over_256)
{
    for (int64_t headDim : {257, 384, 511, 512}) {
        for (int64_t precision : {0, 1}) {
            GenericBlockSparseAttentionCompileInfo compileInfo;
            gert::TilingContextPara tilingContextPara(
                "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16, headDim),
                MakeOutputs(ge::DT_FLOAT16, false, headDim), MakeAttrs(1, 0, precision, 0), &compileInfo, "Ascend950",
                56, 262144);
            ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, tnd_paged_bf16_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_BF16),
                                              MakeOutputs(ge::DT_BF16, false), MakeAttrs(1, 0, 1, 0), &compileInfo,
                                              "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kBf16Tiling950);
}

TEST_F(generic_block_sparse_attention_tiling_ut, tnd_paged_fp8_out_fp16_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT8_E4M3FN),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 5, 1, 0), &compileInfo,
                                              "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp8Fp16Tiling950);
}

TEST_F(generic_block_sparse_attention_tiling_ut, tnd_paged_fp8_out_bf16_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT8_E4M3FN),
                                              MakeOutputs(ge::DT_BF16, false), MakeAttrs(1, 5, 1, 0), &compileInfo,
                                              "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp8Bf16Tiling950);
}

TEST_F(generic_block_sparse_attention_tiling_ut, fp8_gather_reserves_descriptor_workspace)
{
    for (int64_t numHeads : {16, 128}) {
        for (auto outDtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
            GenericBlockSparseAttentionCompileInfo compileInfo;
            gert::TilingContextPara nonQuantCtx("GenericBlockSparseAttention", MakeInputs(outDtype, kD, numHeads),
                                                MakeOutputs(outDtype, false, kD, numHeads), MakeAttrs(1, 0, 1, 0),
                                                &compileInfo, "Ascend950", 32, 262144);
            gert::TilingContextPara quantCtx("GenericBlockSparseAttention",
                                             MakeInputs(ge::DT_FLOAT8_E4M3FN, kD, numHeads),
                                             MakeOutputs(outDtype, false, kD, numHeads), MakeAttrs(1, 5, 1, 0),
                                             &compileInfo, "Ascend950", 32, 262144);
            TilingInfo nonQuantInfo;
            TilingInfo quantInfo;
            ASSERT_TRUE(ExecuteTiling(nonQuantCtx, nonQuantInfo));
            ASSERT_TRUE(ExecuteTiling(quantCtx, quantInfo));
            ASSERT_EQ(quantInfo.workspaceSizes.size(), 1U);
            EXPECT_EQ(quantInfo.workspaceSizes, nonQuantInfo.workspaceSizes);
            EXPECT_EQ(quantInfo.tilingKey,
                      static_cast<int64_t>(outDtype == ge::DT_FLOAT16 ? kFp8Fp16Tiling950 : kFp8Bf16Tiling950));
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, fp8_d512_reserves_lo_gm_workspace)
{
    // D=512 + groupSize>64 enables LO GM transit (emb>256 && qBaseTile>64). Non-quant cannot
    // reach this path on 950 (headDim capped at 256), so assert an absolute workspace floor.
    constexpr int64_t kEmb512 = 512;
    constexpr int64_t kNumHeads = 128; // groupSize = 128 / 1 > 64 → qBaseTile = 128
    constexpr uint64_t kBlockDim = 32;
    constexpr uint64_t kQBaseTile = 128;
    constexpr uint64_t kMm1L1TileN = 128;
    constexpr uint64_t kKvBaseTile = 128;
    constexpr uint64_t kFdAlign = 512;
    constexpr uint64_t kBlockShapeY = 128;
    auto alignUp = [](uint64_t value, uint64_t alignment) { return (value + alignment - 1U) / alignment * alignment; };
    const uint64_t loBytes = kBlockDim * 2U * kQBaseTile * alignUp(static_cast<uint64_t>(kEmb512), 16U) * sizeof(float);
    const uint64_t sparseBlocks = (kMm1L1TileN + 2ULL * kBlockShapeY - 2U) / kBlockShapeY;
    const uint64_t copyBlocks = std::min(kMm1L1TileN, sparseBlocks * 2U); // paged
    const uint64_t groupBytes = alignUp(64U + copyBlocks * 4U * sizeof(uint64_t), 64U);
    const uint64_t tileWords = ((kKvBaseTile + kMm1L1TileN - 1U) / kMm1L1TileN) * groupBytes / sizeof(uint64_t);
    const uint64_t kvOffsetBytes = kBlockDim * 4U * tileWords * sizeof(uint64_t);
    const int64_t workspaceFloor = static_cast<int64_t>(alignUp(loBytes, kFdAlign) + kvOffsetBytes);

    const float scale512 = 1.0f / sqrt(static_cast<float>(kEmb512));
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara quantCtx(
        "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT8_E4M3FN, kEmb512, kNumHeads),
        MakeOutputs(ge::DT_FLOAT16, false, kEmb512, kNumHeads),
        MakeAttrs(1, 5, 1, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kBlockShape, scale512), &compileInfo,
        "Ascend950", kBlockDim, 262144);
    TilingInfo quantInfo;
    ASSERT_TRUE(ExecuteTiling(quantCtx, quantInfo));
    ASSERT_EQ(quantInfo.workspaceSizes.size(), 1U);
    EXPECT_GE(quantInfo.workspaceSizes[0], workspaceFloor);
}

std::vector<gert::TilingContextPara::TensorDescription> MakeBnbdInputs(ge::DataType qkvDtype, int64_t numHeads = kN1)
{
    auto inputs = MakeInputs(qkvDtype, kD, numHeads);
    // PA_BNBD KV: [numBlocks, Nkv, blockSize, D] (middle two axes swapped vs PA_BBND).
    inputs[1] = {{{kMaxBlocks, kN2, kBlockSize, kD}, {kMaxBlocks, kN2, kBlockSize, kD}}, qkvDtype, ge::FORMAT_ND};
    inputs[2] = inputs[1];
    return inputs;
}

TEST_F(generic_block_sparse_attention_tiling_ut, tnd_paged_bnbd_fp16_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeBnbdInputs(ge::DT_FLOAT16), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(1, 0, 1, 0, 0.0f, -1, -1, 4, "TND", "PA_BNBD"), &compileInfo, "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp16BnbdTiling950);
}

TEST_F(generic_block_sparse_attention_tiling_ut, tnd_paged_bnbd_bf16_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeBnbdInputs(ge::DT_BF16), MakeOutputs(ge::DT_BF16, false),
        MakeAttrs(1, 0, 1, 0, 0.0f, -1, -1, 4, "TND", "PA_BNBD"), &compileInfo, "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kBf16BnbdTiling950);
}

TEST_F(generic_block_sparse_attention_tiling_ut, tnd_paged_bnbd_fp8_rejected_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeBnbdInputs(ge::DT_FLOAT8_E4M3FN), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(1, 5, 1, 0, 0.0f, -1, -1, 4, "TND", "PA_BNBD"), &compileInfo, "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, tnd_paged_bnbd_fp8_high_precision_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeBnbdInputs(ge::DT_FLOAT8_E4M3FN, kFp8HighPrecisionHeads),
        MakeOutputs(ge::DT_FLOAT16, false, kD, kFp8HighPrecisionHeads),
        MakeAttrs(1, 5, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BNBD"), &compileInfo, "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 9250000081001012ULL);
}

TEST_F(generic_block_sparse_attention_tiling_ut, tnd_paged_bnbd_fp16_mask0_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeBnbdInputs(ge::DT_FLOAT16), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(0, 0, 1, 0, 0.0f, -1, -1, 4, "TND", "PA_BNBD"), &compileInfo, "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp16BnbdNoMaskTiling950);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_layout)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "TND"), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_layout_sparse_pattern)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 1), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_residual_block_mode)
{
    for (int64_t residualMode : {-1, 2}) {
        SCOPED_TRACE(residualMode);
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara tilingContextPara(
            "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16), MakeOutputs(ge::DT_FLOAT16, false),
            MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", residualMode), &compileInfo, "Ascend910B", 40,
            196608);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, residual_block_mode_arch35_non_quant)
{
    for (bool paged : {false, true}) {
        for (bool returnLse : {false, true}) {
            auto inputs = MakeInputs(ge::DT_FLOAT16);
            if (!paged) {
                inputs[1] = {{{kS2, kN2, kD}, {kS2, kN2, kD}}, ge::DT_FLOAT16, ge::FORMAT_ND};
                inputs[2] = inputs[1];
                inputs[12] = {{{kBatch + 1}, {kBatch + 1}}, ge::DT_INT64, ge::FORMAT_ND};
                inputs[15] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
            }
            const uint64_t baseKey = paged ? kFp16Tiling950 : 9250000030101002ULL;
            const uint64_t lseOffset = returnLse ? 100000000ULL : 0ULL;
            constexpr uint64_t residualOffset = 1000000000ULL;
            GenericBlockSparseAttentionCompileInfo compileInfo;
            gert::TilingContextPara ctx(
                "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, returnLse),
                MakeAttrs(1, 0, 1, returnLse, 0.0f, -1, -1, 4, "TND", paged ? "PA_BBND" : "TND", 1), &compileInfo,
                "Ascend950", 56, 262144);
            ExecuteTestCase(ctx, ge::GRAPH_SUCCESS, baseKey + lseOffset + residualOffset);
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, residual_block_mode_rejects_arch35_quant)
{
    // residual_block_mode=1 only supports non-quant.
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara ctx(
        "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT8_E4M3FN), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(1, 5, 1, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 1), &compileInfo, "Ascend950", 56, 262144);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, residual_none_and_consistent_topk_910b)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, true), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp16Tiling910B);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_mask_type)
{
    for (int64_t maskType : {-1, 2}) {
        SCOPED_TRACE(maskType);
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                                  MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(maskType, 0, 0, 0),
                                                  &compileInfo, "Ascend910B", 40, 196608);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_block_shape_x)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    std::vector<int64_t> badBlockShape = {128, 128};
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, badBlockShape), &compileInfo, "Ascend910B",
        40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_win_left)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 0, 0, 0, 0.0f, 127, -1),
                                              &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_bf16_halfsm_910b)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_BF16),
                                              MakeOutputs(ge::DT_BF16, false), MakeAttrs(1, 0, 1, 0), &compileInfo,
                                              "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_fp8_on_910b)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT8_E4M3FN),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 5, 0, 0), &compileInfo,
                                              "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, quant_type_dtype_mismatch)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 5, 0, 0), &compileInfo,
                                              "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, missing_metadata)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[5] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, missing_cu_seq_lengths_q)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[11] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, missing_seqused_kv)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[14] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, pa_rejects_cu_seq_lengths_kv)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[12] = {{{kBatch + 1}, {kBatch + 1}}, ge::DT_INT64, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, scale_value_zero_defaults_to_rsqrt_d)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kBlockShape, 0.0f), &compileInfo,
        "Ascend910B", 40, 196608);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<int64_t>(kFp16Tiling910B));
    ASSERT_NE(tilingInfo.tilingData, nullptr);
    // scaleValue follows the 10 uint32 fields in the POD tiling layout.
    constexpr size_t kScaleValueOffset = 10U * sizeof(uint32_t);
    ASSERT_GT(tilingInfo.tilingDataSize, kScaleValueOffset + sizeof(float));
    float scaleValue = 0.0f;
    std::memcpy(&scaleValue, tilingInfo.tilingData.get() + kScaleValueOffset, sizeof(float));
    EXPECT_FLOAT_EQ(scaleValue, kScale);
}

TEST_F(generic_block_sparse_attention_tiling_ut, high_precision_softmax_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 0, 0, 0), &compileInfo,
                                              "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 9250000071001002ULL);
}

TEST_F(generic_block_sparse_attention_tiling_ut, missing_block_table)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[15] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_metadata_size)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[5] = {{{512}, {512}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_fp8_with_lse_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT8_E4M3FN),
                                              MakeOutputs(ge::DT_FLOAT16, true), MakeAttrs(1, 5, 1, 1), &compileInfo,
                                              "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, fp8_high_precision_lse_out_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention",
                                              MakeInputs(ge::DT_FLOAT8_E4M3FN, kD, kFp8HighPrecisionHeads),
                                              MakeOutputs(ge::DT_FLOAT16, true, kD, kFp8HighPrecisionHeads),
                                              MakeAttrs(1, 5, 0, 1), &compileInfo, "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 9250000171001012ULL);
}

TEST_F(generic_block_sparse_attention_tiling_ut, fp8_high_precision_rejects_non128_head_dim)
{
    for (const int64_t headDim : {64, 256}) {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention",
                                                  MakeInputs(ge::DT_FLOAT8_E4M3FN, headDim, kFp8HighPrecisionHeads),
                                                  MakeOutputs(ge::DT_FLOAT16, false, headDim, kFp8HighPrecisionHeads),
                                                  MakeAttrs(1, 5, 0, 0), &compileInfo, "Ascend950", 56, 262144);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, fp8_high_precision_rejects_unsupported_group_sizes)
{
    for (const int64_t group : {17, 32}) {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention",
                                                  MakeInputs(ge::DT_FLOAT8_E4M3FN, kD, group * kN2),
                                                  MakeOutputs(ge::DT_FLOAT16, false, kD, group * kN2),
                                                  MakeAttrs(1, 5, 0, 0), &compileInfo, "Ascend950", 56, 262144);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, fp8_high_precision_supports_groups_1_to_16)
{
    for (int64_t group = 1; group <= 16; ++group) {
        SCOPED_TRACE(group);
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention",
                                                  MakeInputs(ge::DT_FLOAT8_E4M3FN, kD, group * kN2),
                                                  MakeOutputs(ge::DT_FLOAT16, false, kD, group * kN2),
                                                  MakeAttrs(1, 5, 0, 0), &compileInfo, "Ascend950", 56, 262144);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 9250000071001012ULL);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, fp8_high_precision_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention",
                                              MakeInputs(ge::DT_FLOAT8_E4M3FN, kD, kFp8HighPrecisionHeads),
                                              MakeOutputs(ge::DT_FLOAT16, false, kD, kFp8HighPrecisionHeads),
                                              MakeAttrs(1, 5, 0, 0), &compileInfo, "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 9250000071001012ULL);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_block_table_dims)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[15] = {{{kBatch, kMaxBlocks, 2}, {kBatch, kMaxBlocks, 2}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_block_table_dtype)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[15] = {{{kBatch, kMaxBlocks}, {kBatch, kMaxBlocks}}, ge::DT_INT64, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_cu_seq_lengths_q_dtype)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[11] = {{{kBatch + 1}, {kBatch + 1}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_cu_seq_lengths_q_size)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // Missing the trailing +1 prefix-sum entry (size B instead of B+1) must be rejected.
    inputs[11] = {{{kBatch}, {kBatch}}, ge::DT_INT64, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_seqused_kv_dtype)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[14] = {{{kBatch}, {kBatch}}, ge::DT_INT64, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_seqused_kv_size)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[14] = {{{kBatch + 1}, {kBatch + 1}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, key_kv_heads_mismatch)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // key Nkv=2 while sparseBlockIdx dim0 (N_kv)=1 must be rejected.
    inputs[1] = {
        {{kMaxBlocks, kBlockSize, kN2 + 1, kD}, {kMaxBlocks, kBlockSize, kN2 + 1, kD}}, ge::DT_FLOAT16, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_block_table_batch_zero)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // blockTable with batch=0 must be rejected instead of silently passing batch_+1 size checks.
    inputs[15] = {{{0, kMaxBlocks}, {0, kMaxBlocks}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_cu_seq_lengths_q_dims)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // 2D cuSeqLengthsQ with the same element count must still be rejected: only 1D is valid.
    inputs[11] = {{{1, kBatch + 1}, {1, kBatch + 1}}, ge::DT_INT64, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_seqused_kv_dims)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // 2D sequsedKv with the same element count must still be rejected: only 1D is valid.
    inputs[14] = {{{1, kBatch}, {1, kBatch}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_sparse_idx_dtype)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // Kernel reads sparseBlockIdx as int32; INT64 indices would be misread as garbage block ids.
    inputs[3] = {{{kN2, kTotalQBlocks, kTopK}, {kN2, kTotalQBlocks, kTopK}}, ge::DT_INT64, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_sparse_count_dtype)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // Kernel reads sparseBlockCount as int32; INT64 counts would be misread as garbage block counts.
    inputs[4] = {{{kN2, kTotalQBlocks}, {kN2, kTotalQBlocks}}, ge::DT_INT64, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_seqused_q_dtype)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // sequsedQ is optional, but when present the kernel reads it as int32 [batch].
    inputs[13] = {{{kBatch}, {kBatch}}, ge::DT_INT64, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_seqused_q_size)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // sequsedQ present with wrong element count must be rejected.
    inputs[13] = {{{kBatch + 1}, {kBatch + 1}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_block_table_batch_negative)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // Dynamic-shape -1 must be rejected on int64_t: after uint32_t narrowing it wraps to 4294967295.
    inputs[15] = {{{-1, kMaxBlocks}, {-1, kMaxBlocks}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, seqused_q_present_valid_910b)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // sequsedQ optional-present happy path: int32 1D [batch] must keep tiling successful.
    inputs[13] = {{{kBatch}, {kBatch}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp16Tiling910B);
}

TEST_F(generic_block_sparse_attention_tiling_ut, batched_layouts_arch35)
{
    for (const std::string layout : {"BNSD", "BSND"}) {
        for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
            for (int64_t flags = 0; flags < 48; ++flags) {
                const bool paged = flags >= 16;
                const bool bnbd = flags >= 32;
                const int64_t mask = flags & 1;
                const int64_t precision = (flags >> 1) & 1;
                const int64_t lse = (flags >> 2) & 1;
                const int64_t residual = (flags >> 3) & 1;
                auto inputs = MakeInputs(dtype);
                if (layout == "BSND") {
                    inputs[0] = {{{2, 3, 6, 65}, {2, 3, 6, 65}}, dtype, ge::FORMAT_ND};
                    inputs[1] = {{{2, 257, 2, 65}, {2, 257, 2, 65}}, dtype, ge::FORMAT_ND};
                } else {
                    inputs[0] = {{{2, 6, 3, 65}, {2, 6, 3, 65}}, dtype, ge::FORMAT_ND};
                    inputs[1] = {{{2, 2, 257, 65}, {2, 2, 257, 65}}, dtype, ge::FORMAT_ND};
                }
                if (paged) {
                    inputs[1] = {{{8, 128, 2, 65}, {8, 128, 2, 65}}, dtype, ge::FORMAT_ND};
                }
                if (bnbd) {
                    inputs[1] = {{{8, 2, 128, 65}, {8, 2, 128, 65}}, dtype, ge::FORMAT_ND};
                }
                inputs[2] = inputs[1];
                inputs[3] = {{{2, 6, 512}, {2, 6, 512}}, ge::DT_INT32, ge::FORMAT_ND};
                inputs[4] = {{{2, 6}, {2, 6}}, ge::DT_INT32, ge::FORMAT_ND};
                for (int index = 11; index < 16; ++index) {
                    inputs[index] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                }
                inputs[13] = {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND};
                inputs[14] = inputs[13];
                if (paged) {
                    inputs[15] = {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND};
                }
                // Optional cu inputs never replace the required seqused inputs.
                if (flags & 1) {
                    inputs[11] = {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND};
                    if (!paged) {
                        inputs[12] = inputs[11];
                    }
                }
                auto outputs = MakeOutputs(dtype, lse != 0);
                outputs[0] = inputs[0];
                if (lse != 0) {
                    outputs[1] = {{{2, 6, 3, 1}, {2, 6, 3, 1}}, ge::DT_FLOAT, ge::FORMAT_ND};
                }
                const uint64_t key =
                    9250000000000000ULL +
                    (paged ? (bnbd ? 81000000ULL : 71000000ULL) : (layout == "BNSD" ? 10000000ULL : 20000000ULL)) +
                    (layout == "BNSD" ? 3ULL : 4ULL) + (dtype == ge::DT_BF16 ? 22220ULL : 0ULL) + mask * 1000ULL +
                    precision * 100000ULL + lse * 100000000ULL + residual * 1000000000ULL;
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara ctx(
                    "GenericBlockSparseAttention", inputs, outputs,
                    MakeAttrs(mask, 0, precision, lse, 0.0f, -1, -1, 4, layout,
                              paged ? (bnbd ? "PA_BNBD" : "PA_BBND") : layout, residual, false, {1, 17}),
                    &compileInfo, "Ascend950", 32, 262144);
                ExecuteTestCase(ctx, ge::GRAPH_SUCCESS, key);
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, layout_matrix_arch22)
{
    for (const std::string layout : {"TND", "BSND", "BNSD"}) {
        for (int storage = 0; storage < 3; ++storage) {
            for (int precisionMode = 0; precisionMode < 3; ++precisionMode) {
                const auto dtype = precisionMode == 2 ? ge::DT_BF16 : ge::DT_FLOAT16;
                const int64_t precision = precisionMode == 1 ? 1 : 0;
                for (int flags = 0; flags < 16; ++flags) {
                    SCOPED_TRACE(layout + "/" + std::to_string(storage) + "/" + std::to_string(precisionMode) + "/" +
                                 std::to_string(flags));
                    const bool paged = storage != 0;
                    const int64_t mask = flags & 1;
                    const int64_t lse = (flags >> 1) & 1;
                    const int64_t residual = (flags >> 2) & 1;
                    const int64_t y = (flags & 8) ? 16 : 128;
                    auto inputs = MakeInputs(dtype, 65, 6, 2);
                    inputs[0] =
                        layout == "TND" ?
                            gert::TilingContextPara::TensorDescription{{{6, 6, 65}, {6, 6, 65}}, dtype, ge::FORMAT_ND} :
                        layout == "BSND" ?
                            gert::TilingContextPara::TensorDescription{
                                {{2, 3, 6, 65}, {2, 3, 6, 65}}, dtype, ge::FORMAT_ND} :
                            gert::TilingContextPara::TensorDescription{
                                {{2, 6, 3, 65}, {2, 6, 3, 65}}, dtype, ge::FORMAT_ND};
                    inputs[1] = layout == "TND" ?
                                    gert::TilingContextPara::TensorDescription{
                                        {{514, 2, 65}, {514, 2, 65}}, dtype, ge::FORMAT_ND} :
                                layout == "BSND" ?
                                    gert::TilingContextPara::TensorDescription{
                                        {{2, 257, 2, 65}, {2, 257, 2, 65}}, dtype, ge::FORMAT_ND} :
                                    gert::TilingContextPara::TensorDescription{
                                        {{2, 2, 257, 65}, {2, 2, 257, 65}}, dtype, ge::FORMAT_ND};
                    if (paged) {
                        inputs[1] = storage == 1 ?
                                        gert::TilingContextPara::TensorDescription{
                                            {{8, 128, 2, 65}, {8, 128, 2, 65}}, dtype, ge::FORMAT_ND} :
                                        gert::TilingContextPara::TensorDescription{
                                            {{8, 2, 128, 65}, {8, 2, 128, 65}}, dtype, ge::FORMAT_ND};
                    }
                    inputs[2] = inputs[1];
                    inputs[3] = {{{2, 6, 12}, {2, 6, 12}}, ge::DT_INT32, ge::FORMAT_ND};
                    inputs[4] = {{{2, 6}, {2, 6}}, ge::DT_INT32, ge::FORMAT_ND};
                    for (int index = 11; index < 16; ++index) {
                        inputs[index] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                    }
                    if (layout == "TND") {
                        inputs[11] = {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND};
                        if (!paged) {
                            inputs[12] = inputs[11];
                        }
                    }
                    inputs[13] = {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND};
                    inputs[14] = inputs[13];
                    if (paged) {
                        inputs[15] = {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND};
                    }
                    auto outputs = MakeOutputs(dtype, lse != 0);
                    outputs[0] = inputs[0];
                    if (lse != 0) {
                        outputs[1] = layout == "TND" ?
                                         gert::TilingContextPara::TensorDescription{
                                             {{6, 6, 1}, {6, 6, 1}}, ge::DT_FLOAT, ge::FORMAT_ND} :
                                         gert::TilingContextPara::TensorDescription{
                                             {{2, 6, 3, 1}, {2, 6, 3, 1}}, ge::DT_FLOAT, ge::FORMAT_ND};
                    }
                    const uint64_t key = 9200000000000000ULL + (paged ? 71000000ULL : 30000000ULL) + 2ULL +
                                         (dtype == ge::DT_BF16 ? 22220ULL : 0ULL) + mask * 1000ULL +
                                         precision * 100000ULL + lse * 100000000ULL + residual * 1000000000ULL;
                    GenericBlockSparseAttentionCompileInfo compileInfo;
                    gert::TilingContextPara ctx(
                        "GenericBlockSparseAttention", inputs, outputs,
                        MakeAttrs(mask, 0, precision, lse, 0.0f, -1, -1, 4, layout,
                                  paged ? (storage == 2 ? "PA_BNBD" : "PA_BBND") : layout, residual, false, {1, y}),
                        &compileInfo, "Ascend910B", 40, 196608);
                    ExecuteTestCase(ctx, ge::GRAPH_SUCCESS, key);
                }
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, batched_layout_rejects_invalid_shapes_and_mixed_layouts)
{
    for (int invalid = 0; invalid < 7; ++invalid) {
        auto inputs = MakeInputs(ge::DT_FLOAT16);
        inputs[0] = {{{2, 6, 3, 65}, {2, 6, 3, 65}}, ge::DT_FLOAT16, ge::FORMAT_ND};
        inputs[1] = {{{2, 2, 257, 65}, {2, 2, 257, 65}}, ge::DT_FLOAT16, ge::FORMAT_ND};
        inputs[2] = inputs[1];
        inputs[3] = {{{2, 6, 4}, {2, 6, 4}}, ge::DT_INT32, ge::FORMAT_ND};
        inputs[4] = {{{2, 6}, {2, 6}}, ge::DT_INT32, ge::FORMAT_ND};
        for (int index = 11; index < 16; ++index) {
            inputs[index] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
        }
        inputs[11] = {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND};
        inputs[12] = inputs[11];
        inputs[13] = {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND};
        inputs[14] = inputs[13];
        if (invalid == 5 || invalid == 6) {
            inputs[invalid == 5 ? 13 : 14] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
        }
        if (invalid == 0) {
            inputs[1] = {{{3, 2, 257, 65}, {3, 2, 257, 65}}, ge::DT_FLOAT16, ge::FORMAT_ND};
            inputs[2] = inputs[1];
        } else if (invalid == 1) {
            inputs[13] = {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND};
        } else if (invalid == 2) {
            inputs[3] = {{{2, 3, 4}, {2, 3, 4}}, ge::DT_INT32, ge::FORMAT_ND};
        } else if (invalid == 4) {
            // Arch22 now supports BNSD; retain negative coverage with an invalid KV length vector.
            inputs[14] = {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND};
        }
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                    MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "BNSD", invalid == 3 ? "BSND" : "BNSD"),
                                    &compileInfo, invalid == 4 ? "Ascend910B" : "Ascend950", 32, 262144);
        ExecuteTestCase(ctx, ge::GRAPH_FAILED);
    }
}

// ============================================================================
// Incremental coverage for error-reporting refactor: attr validation branches
// ============================================================================

TEST_F(generic_block_sparse_attention_tiling_ut, zero_aicore_num_rejected)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    // Platform reporting 0 AIC cores must fail tiling instead of launching 0 blocks.
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 0, 0, 0), &compileInfo,
                                              "Ascend910B", 0, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_block_shape_size)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    // blockShape with a single element must be rejected: exactly [x, y] is required.
    std::vector<int64_t> badBlockShape = {kBlockShapeX};
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, badBlockShape), &compileInfo, "Ascend910B",
        40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_block_shape_value)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    // Non-positive blockShape elements must be rejected before narrowing to uint32_t.
    std::vector<int64_t> badBlockShape = {0, kBlockSize};
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, badBlockShape), &compileInfo, "Ascend910B",
        40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_block_shape_y)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    // blockShapeY must be within [1, 128]; 256 must be rejected.
    std::vector<int64_t> badBlockShape = {kBlockShapeX, 256};
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, badBlockShape), &compileInfo, "Ascend910B",
        40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_softmax_precision_value)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    // softmaxPrecision only accepts 0 (fp32 SM) or 1 (half/low SM).
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 0, 2, 0), &compileInfo,
                                              "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_quant_type_value)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    // quantType accepts 0 (none), 5 (FP8), 7 (INT8), or 8 (A8C4).
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 3, 0, 0), &compileInfo,
                                              "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_dst_type_max)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    // dst_type_max is reserved and must stay disabled (0).
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 0, 0, 0, 1.0f),
                                              &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_win_right)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    // Windowed attention is not wired yet: win_right must stay -1.
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                              MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 0, 0, 0, 0.0f, -1, 127),
                                              &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_layout_q)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16), MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "BNSD", "PA_BBND"), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, fp8_invalid_out_dtype_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    // FP8 Q/K/V requires attentionOut to be float16/bfloat16; float32 output must be rejected.
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT8_E4M3FN),
                                              MakeOutputs(ge::DT_FLOAT, false), MakeAttrs(1, 5, 1, 0), &compileInfo,
                                              "Ascend950", 56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// ============================================================================
// Incremental coverage: PA_BBND KV stride validation branches
// ============================================================================

TEST_F(generic_block_sparse_attention_tiling_ut, kv_dim0_stride_valid_910b)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // Dim0-only holes are legal for PA_BBND: stride0 >= pageElems and aligned to Nkv*D.
    inputs[1].stride_ = gert::Stride({kMaxBlocks * 2 * kBlockSize * kN2 * kD, kD, kD, 1});
    inputs[1].hasStride_ = true;
    inputs[2].stride_ = gert::Stride({kMaxBlocks * 2 * kBlockSize * kN2 * kD, kD, kD, 1});
    inputs[2].hasStride_ = true;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp16Tiling910B);
}

TEST_F(generic_block_sparse_attention_tiling_ut, kv_non_dim0_stride_rejected)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // Non-contiguous dim1 (blockSize axis) must be rejected: only dim0 may be strided.
    inputs[1].stride_ = gert::Stride({kMaxBlocks * kBlockSize * kN2 * kD, kD * 2, kD, 1});
    inputs[1].hasStride_ = true;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, kv_dim0_stride_below_page_rejected)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // key stride0 smaller than one page (blockSize*Nkv*D) must be rejected.
    inputs[1].stride_ = gert::Stride({kD, kD, kD, 1});
    inputs[1].hasStride_ = true;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, kv_dim0_stride_unaligned_rejected)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // key stride0 >= pageElems but not aligned to Nkv*D must be rejected.
    inputs[1].stride_ = gert::Stride({kMaxBlocks * kBlockSize * kN2 * kD + 1, kD, kD, 1});
    inputs[1].hasStride_ = true;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, value_dim0_stride_below_page_rejected)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // Valid key stride but value stride0 below one page must be rejected on the value branch.
    inputs[1].stride_ = gert::Stride({kMaxBlocks * 2 * kBlockSize * kN2 * kD, kD, kD, 1});
    inputs[1].hasStride_ = true;
    inputs[2].stride_ = gert::Stride({kD, kD, kD, 1});
    inputs[2].hasStride_ = true;
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// ============================================================================
// Incremental coverage: query/key/sparse shape validation branches
// ============================================================================

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_head_dim)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    // headDim above the 512 upper limit must be rejected on Ascend910B.
    auto inputs = MakeInputs(ge::DT_FLOAT16, 576);
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs,
                                              MakeOutputs(ge::DT_FLOAT16, false, 576), MakeAttrs(1, 0, 0, 0),
                                              &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, key_block_size_mismatch)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // KV page blockSize must equal blockShapeY (128); 256 must be rejected.
    inputs[1] = {{{kMaxBlocks, 256, kN2, kD}, {kMaxBlocks, 256, kN2, kD}}, ge::DT_FLOAT16, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, sparse_idx_not_3d)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // sparseBlockIdx must be 3D [N_kv, totalQBlocks, topK].
    inputs[3] = {{{kN2, kTotalQBlocks}, {kN2, kTotalQBlocks}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, kv_heads_not_divisible)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // numHeads=4 is not divisible by N_kv=3: the GQA group split is impossible.
    inputs[1] = {{{kMaxBlocks, kBlockSize, 3, kD}, {kMaxBlocks, kBlockSize, 3, kD}}, ge::DT_FLOAT16, ge::FORMAT_ND};
    inputs[2] = {{{kMaxBlocks, kBlockSize, 3, kD}, {kMaxBlocks, kBlockSize, 3, kD}}, ge::DT_FLOAT16, ge::FORMAT_ND};
    inputs[3] = {{{3, kTotalQBlocks, kTopK}, {3, kTotalQBlocks, kTopK}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{3, kTotalQBlocks}, {3, kTotalQBlocks}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, zero_kv_heads_rejected)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // N_kv=0 must be rejected before the modulo division.
    inputs[3] = {{{0, kTotalQBlocks, kTopK}, {0, kTotalQBlocks, kTopK}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{0, kTotalQBlocks}, {0, kTotalQBlocks}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, group_size_exceeds_max)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // groupSize = numHeads/N_kv = 256 exceeds the L0C/UB-safe bound (128).
    inputs[0] = {{{kT, 256, kD}, {kT, 256, kD}}, ge::DT_FLOAT16, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, arch22_nonquant_large_topk)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    for (int64_t topK : {512LL, 513LL, 1024LL, 2147483647LL}) {
        auto inputs = MakeInputs(ge::DT_FLOAT16);
        inputs[3] = {{{kN2, kTotalQBlocks, topK}, {kN2, kTotalQBlocks, topK}}, ge::DT_INT32, ge::FORMAT_ND};
        gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs,
                                                  MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 0, 0, 0),
                                                  &compileInfo, "Ascend910B", 40, 196608);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp16Tiling910B);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, topk_exceeds_int32_max)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    constexpr int64_t topK = 2147483648LL;
    inputs[3] = {{{kN2, kTotalQBlocks, topK}, {kN2, kTotalQBlocks, topK}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, sparse_count_not_2d)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // sparseBlockCount must be 2D [N_kv, totalQBlocks].
    inputs[4] = {{{kN2, kTotalQBlocks, 2}, {kN2, kTotalQBlocks, 2}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, sparse_count_shape_mismatch)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // sparseBlockCount must match sparseBlockIdx [N_kv, totalQBlocks].
    inputs[4] = {{{kN2, kTotalQBlocks + 1}, {kN2, kTotalQBlocks + 1}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, qkv_dtype_mismatch)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // key dtype (bf16) diverging from query (fp16) must be rejected.
    inputs[1] = {{{kMaxBlocks, kBlockSize, kN2, kD}, {kMaxBlocks, kBlockSize, kN2, kD}}, ge::DT_BF16, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_qkv_dtype)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    // fp32 Q/K/V is not supported: only fp16/bf16/fp8_e4m3fn.
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT),
                                              MakeOutputs(ge::DT_FLOAT, false), MakeAttrs(1, 0, 0, 0), &compileInfo,
                                              "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// ============================================================================
// Incremental coverage: metadata / reserved optional input branches
// ============================================================================

TEST_F(generic_block_sparse_attention_tiling_ut, metadata_not_1d)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // metadata is a fixed-size 1D protocol buffer; 2D must be rejected.
    inputs[5] = {{{2, 512}, {2, 512}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, invalid_metadata_dtype)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // Kernel reads metadata as int32; int64 must be rejected.
    inputs[5] = {{{1024}, {1024}}, ge::DT_INT64, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, atten_mask_not_supported)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // atten_mask is reserved and must stay absent.
    inputs[6] = {{{2}, {2}}, ge::DT_FLOAT16, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, q_dequant_scale_not_supported)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // q/k/v_dequant_scale are reserved and must stay absent.
    inputs[7] = {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, p_quant_scale_not_supported)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // p_quant_scale is reserved and must stay absent.
    inputs[10] = {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, seqused_q_not_1d)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    // sequsedQ is optional, but when present it must be 1D [batch].
    inputs[13] = {{{1, kBatch}, {1, kBatch}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
                                              MakeAttrs(1, 0, 0, 0), &compileInfo, "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, supported_dense_head_dim_910b)
{
    constexpr size_t kEmbeddingSizeOffset = 3U * sizeof(uint32_t);
    constexpr size_t kFdStaticEnabledOffset = 120U;
    for (int64_t headDim : {1, 17, 64, 128, 240, 256}) {
        SCOPED_TRACE(headDim);
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara tilingContextPara(
            "GenericBlockSparseAttention", MakeDenseInputs(ge::DT_FLOAT16, headDim),
            MakeOutputs(ge::DT_FLOAT16, false, headDim), MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "TND"),
            &compileInfo, "Ascend910B", 40, 196608);
        TilingInfo tilingInfo;
        ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
        EXPECT_EQ(tilingInfo.tilingKey, static_cast<int64_t>(kFp16TndTndTiling910B));
        ASSERT_NE(tilingInfo.tilingData, nullptr);
        ASSERT_GT(tilingInfo.tilingDataSize, kFdStaticEnabledOffset + sizeof(uint32_t));
        EXPECT_EQ(ReadTilingU32(tilingInfo, kEmbeddingSizeOffset), static_cast<uint32_t>(headDim));
        EXPECT_EQ(ReadTilingU32(tilingInfo, kFdStaticEnabledOffset), 0U);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, fd_enabled_dense_head_dim_17_910b)
{
    constexpr int64_t headDim = 17;
    constexpr int64_t topK = 12;
    constexpr size_t kEmbeddingSizeOffset = 3U * sizeof(uint32_t);
    constexpr size_t kFdStaticEnabledOffset = 120U;
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", MakeDenseInputs(ge::DT_FLOAT16, headDim, topK),
        MakeOutputs(ge::DT_FLOAT16, false, headDim), MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "TND"), &compileInfo,
        "Ascend910B", 40, 196608);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<int64_t>(kFp16TndTndTiling910B));
    ASSERT_NE(tilingInfo.tilingData, nullptr);
    ASSERT_GT(tilingInfo.tilingDataSize, kFdStaticEnabledOffset + sizeof(uint32_t));
    EXPECT_EQ(ReadTilingU32(tilingInfo, kEmbeddingSizeOffset), static_cast<uint32_t>(headDim));
    EXPECT_EQ(ReadTilingU32(tilingInfo, kFdStaticEnabledOffset), 1U);
}

TEST_F(generic_block_sparse_attention_tiling_ut, unsupported_dense_head_dim_910b)
{
    for (int64_t headDim : {int64_t(0), int64_t(257)}) {
        SCOPED_TRACE(headDim);
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara tilingContextPara(
            "GenericBlockSparseAttention", MakeDenseInputs(ge::DT_FLOAT16, headDim),
            MakeOutputs(ge::DT_FLOAT16, false, headDim), MakeAttrs(1, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "TND"),
            &compileInfo, "Ascend910B", 40, 196608);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, lse_all_arch22_layouts_and_residual_modes)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (bool paged : {false, true}) {
            for (int64_t residual : {0, 1}) {
                for (int64_t mask : {0, 1}) {
                    for (int64_t precision : {0, 1}) {
                        if (dtype == ge::DT_BF16 && precision == 1) {
                            continue;
                        }
                        GenericBlockSparseAttentionCompileInfo compileInfo;
                        auto inputs = paged ? MakeInputs(dtype) : MakeDenseInputs(dtype);
                        gert::TilingContextPara ctx("GenericBlockSparseAttention", inputs, MakeOutputs(dtype, true),
                                                    MakeAttrs(mask, 0, precision, 1, 0.0f, -1, -1, 4, "TND",
                                                              paged ? "PA_BBND" : "TND", residual),
                                                    &compileInfo, "Ascend910B", 40, 196608);
                        const uint64_t key = 9200000000000000ULL + (paged ? 71000000ULL : 30000000ULL) +
                                             (dtype == ge::DT_BF16 ? 22220ULL : 0ULL) + precision * 100000ULL +
                                             mask * 1000ULL + 2ULL + 100000000ULL + residual * 1000000000ULL;
                        ExecuteTestCase(ctx, ge::GRAPH_SUCCESS, key);
                    }
                }
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mode_requires_exact_mask_910b)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    constexpr int64_t kUnionG = 2;
    constexpr int64_t kUnionU = 2;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[3] = {{{kN2, kUnionG, kUnionU}, {kN2, kUnionG, kUnionU}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{kN2, kUnionG}, {kN2, kUnionG}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kUnionBlockShape), &compileInfo,
        "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mode_nonquant_910b)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    constexpr int64_t kUnionG = 2;
    constexpr int64_t kUnionU = 2;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[3] = {{{kN2, kUnionG, kUnionU}, {kN2, kUnionG, kUnionU}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{kN2, kUnionG}, {kN2, kUnionG}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[6] = {
        {{kN2, kUnionG, kUnionU * kBlockSize}, {kN2, kUnionG, kUnionU * kBlockSize}}, ge::DT_INT32, ge::FORMAT_ND};
    constexpr uint64_t kFp16UnionTiling910B = 9200002071000002ULL;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kUnionBlockShape), &compileInfo,
        "Ascend910B", 40, 196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp16UnionTiling910B);
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mode_rejects_block_shape_x_not_8)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    constexpr int64_t kUnionG = 2;
    constexpr int64_t kUnionU = 2;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[3] = {{{kN2, kUnionG, kUnionU}, {kN2, kUnionG, kUnionU}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{kN2, kUnionG}, {kN2, kUnionG}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[6] = {
        {{kN2, kUnionG, kUnionU * kBlockSize}, {kN2, kUnionG, kUnionU * kBlockSize}}, ge::DT_INT32, ge::FORMAT_ND};
    // Regular-mode [1, Y] is invalid in Union mode.
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kBlockShape), &compileInfo, "Ascend910B", 40,
        196608);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mode_requires_exact_mask_950)
{
    // maskType=3 without atten_mask must fail.
    GenericBlockSparseAttentionCompileInfo compileInfo;
    constexpr int64_t kUnionG = 2;
    constexpr int64_t kUnionU = 2;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[3] = {{{kN2, kUnionG, kUnionU}, {kN2, kUnionG, kUnionU}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{kN2, kUnionG}, {kN2, kUnionG}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kUnionBlockShape), &compileInfo, "Ascend950",
        56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mode_rejects_block_shape_x_1)
{
    // Union reads unionSize from blockShapeX; X=1 must be rejected.
    GenericBlockSparseAttentionCompileInfo compileInfo;
    constexpr int64_t kUnionG = 2;
    constexpr int64_t kUnionU = 2;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[3] = {{{kN2, kUnionG, kUnionU}, {kN2, kUnionG, kUnionU}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{kN2, kUnionG}, {kN2, kUnionG}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[6] = {
        {{kN2, kUnionG, kUnionU * kBlockSize}, {kN2, kUnionG, kUnionU * kBlockSize}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kBlockShape), &compileInfo, "Ascend950", 56,
        262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mode_nonquant_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    constexpr int64_t kUnionG = 2;
    constexpr int64_t kUnionU = 2;
    auto inputs = MakeInputs(ge::DT_FLOAT16);
    inputs[3] = {{{kN2, kUnionG, kUnionU}, {kN2, kUnionG, kUnionU}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{kN2, kUnionG}, {kN2, kUnionG}}, ge::DT_INT32, ge::FORMAT_ND};
    // exactMask INT32 [kvHeads, G, U * blockShapeY]
    inputs[6] = {
        {{kN2, kUnionG, kUnionU * kBlockSize}, {kN2, kUnionG, kUnionU * kBlockSize}}, ge::DT_INT32, ge::FORMAT_ND};
    // SoftmaxPrecision=0 (FP32 SoftmaxUnion); expected key matches tilingkey.h UNION macro.
    constexpr uint64_t kFp16UnionTiling950 = 9250002071000002ULL;
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kUnionBlockShape), &compileInfo, "Ascend950",
        56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, kFp16UnionTiling950);
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mode_pa_bnbd_fp8_950)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    constexpr int64_t kUnionG = 2;
    constexpr int64_t kUnionU = 2;
    auto inputs = MakeInputs(ge::DT_FLOAT8_E4M3FN);
    // PA_BNBD KV axes.
    inputs[1] = {
        {{kMaxBlocks, kN2, kBlockSize, kD}, {kMaxBlocks, kN2, kBlockSize, kD}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
    inputs[2] = inputs[1];
    inputs[3] = {{{kN2, kUnionG, kUnionU}, {kN2, kUnionG, kUnionU}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{kN2, kUnionG}, {kN2, kUnionG}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[6] = {
        {{kN2, kUnionG, kUnionU * kBlockSize}, {kN2, kUnionG, kUnionU * kBlockSize}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara tilingContextPara(
        "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false),
        MakeAttrs(3, 5, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BNBD", 0, false, kUnionBlockShape), &compileInfo, "Ascend950",
        56, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 9250002081000012ULL);
}

namespace {
// Byte offsets in the serialized GBSA tiling protocol (not TilingDef getter caches).
auto MakeUnionInputs(ge::DataType dtype, int64_t dim, int64_t heads, int64_t blockY)
{
    auto inputs = MakeInputs(dtype, dim, heads);
    inputs[3] = {{{1, 1, 2}, {1, 1, 2}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[6] = {{{1, 1, 2 * blockY}, {1, 1, 2 * blockY}}, ge::DT_INT32, ge::FORMAT_ND};
    return inputs;
}
} // namespace

TEST_F(generic_block_sparse_attention_tiling_ut, union_fp8_paged_rejects_y_not_dividing_page)
{
    // FP8+PA skips actualKvLen clip; Y must divide pageSize 128.
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara ctx(
        "GenericBlockSparseAttention", MakeUnionInputs(ge::DT_FLOAT8_E4M3FN, 128, 16, 100),
        MakeOutputs(ge::DT_FLOAT16, false, 128, 16),
        MakeAttrs(3, 5, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {kUnionBlockShapeX, 100}), &compileInfo,
        "Ascend950", 56, 262144);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mxfp4_paged_tiles)
{
    constexpr int64_t kDim = 256;
    constexpr int64_t kHeads = 8;
    struct TileCase {
        int64_t x;
        uint32_t qTile, kvTile;
    };
    constexpr TileCase cases[] = {{8, 64, 256}, {10, 96, 256}, {14, 128, 128}};
    auto inputs = MakeUnionInputs(ge::DT_FLOAT4_E2M1, kDim, kHeads, kBlockSize);
    inputs[7] = MakeTensorDescription({kT, kHeads, kDim / 64, 2}, ge::DT_FLOAT8_E8M0);
    inputs[8] = MakeTensorDescription({kMaxBlocks, kBlockSize, kN2, kDim / 64, 2}, ge::DT_FLOAT8_E8M0);
    inputs[9] = MakeTensorDescription({kMaxBlocks, kBlockSize / 64, kN2, kDim, 2}, ge::DT_FLOAT8_E8M0);
    for (const auto& c : cases) {
        SCOPED_TRACE(testing::Message() << "X=" << c.x);
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx(
            "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_BF16, false, kDim, kHeads),
            MakeAttrs(3, kMxfp4Mode, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {c.x, kBlockSize}),
            &compileInfo, "Ascend950", 32, 262144);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        EXPECT_EQ(info.tilingKey, 9250006000003020ULL);
        EXPECT_EQ(ReadTilingU32(info, 120U), 0U);
        EXPECT_EQ(ReadTilingU32(info, 176U), c.qTile);
        EXPECT_EQ(ReadTilingU32(info, 180U), c.kvTile);
        EXPECT_EQ(ReadTilingU32(info, 188U), c.kvTile);
        EXPECT_EQ(ReadTilingU32(info, 208U), c.kvTile);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_wide_tile_reserves_complete_ub_tail)
{
    using namespace GbsaKernelArch35;
    for (uint32_t dim : {192U, 256U}) {
        for (uint32_t y = 1U; y < 128U; y *= 2U) {
            const auto layout = MakeUnionUbLayout(128U, 256U, dim, 128U, y, true, false, true);
            EXPECT_EQ(layout.sBuffers, 1U);
            EXPECT_EQ(layout.pBuffers, dim == 192U ? 2U : 1U);
            EXPECT_EQ(layout.partialMax - layout.exactMask, EXACT_MASK_STAGES * 256U * sizeof(int32_t));
            EXPECT_LE(layout.end, USABLE_UB_BYTES);
            const auto fallback = MakeUnionUbLayout(128U, 128U, dim, 128U, y, true, false, false);
            EXPECT_EQ(fallback.sBuffers, 2U);
            EXPECT_EQ(fallback.pBuffers, 2U);
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_wide_tile_host_selects_and_falls_back)
{
    constexpr size_t kQTileOffset = 176U;
    constexpr size_t kKvTileOffset = 180U;
    constexpr size_t kMm1L1TileNOffset = 188U;
    constexpr size_t kMm2L1TileKLeftOffset = 208U;
    constexpr size_t kMm2L1TileKRightOffset = 212U;
    constexpr size_t kVL1BufNumOffset = 224U;
    constexpr size_t kUnionIoPackOffset = 264U;
    constexpr size_t kUnionIoPackORowStrideOffset = 272U;
    constexpr int64_t kWideHeads = 16;
    auto checkPackReserved = [&](const TilingInfo& info) {
        EXPECT_GE(info.tilingDataSize, kUnionIoPackORowStrideOffset + sizeof(uint32_t));
        EXPECT_EQ(ReadTilingU64(info, kUnionIoPackOffset), 0U);
        EXPECT_EQ(ReadTilingU32(info, kUnionIoPackORowStrideOffset), 0U);
    };
    auto expectWide = [&](const TilingInfo& info) {
        EXPECT_EQ(ReadTilingU32(info, kQTileOffset), 128U);
        EXPECT_EQ(ReadTilingU32(info, kKvTileOffset), 256U);
        EXPECT_EQ(ReadTilingU32(info, kMm1L1TileNOffset), 128U);
        EXPECT_EQ(ReadTilingU32(info, kMm2L1TileKLeftOffset), 256U);
        EXPECT_EQ(ReadTilingU32(info, kMm2L1TileKRightOffset), 256U);
        EXPECT_EQ(ReadTilingU32(info, kVL1BufNumOffset), 1U);
        checkPackReserved(info);
    };
    auto expectNarrow = [&](const TilingInfo& info, uint32_t kvTile) {
        EXPECT_EQ(ReadTilingU32(info, kQTileOffset), 128U);
        EXPECT_EQ(ReadTilingU32(info, kKvTileOffset), kvTile);
        EXPECT_EQ(ReadTilingU32(info, kMm2L1TileKLeftOffset), kvTile);
        checkPackReserved(info);
    };

    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (int64_t dim : {192, 256}) {
            for (int64_t y : {1, 8, 32, 64}) {
                SCOPED_TRACE(testing::Message() << "widen TND D=" << dim << " Y=" << y);
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara ctx(
                    "GenericBlockSparseAttention", MakeUnionInputs(dtype, dim, kWideHeads, y),
                    MakeOutputs(dtype, false, dim, kWideHeads),
                    MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {kUnionBlockShapeX, y}),
                    &compileInfo, "Ascend950", 56, 262144);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(ctx, info));
                expectWide(info);
            }
        }
    }

    {
        // D=128 keeps the original 128-token KV tile; q tile 128 is still required to enter the second check.
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx(
            "GenericBlockSparseAttention", MakeUnionInputs(ge::DT_FLOAT16, 128, kWideHeads, 64),
            MakeOutputs(ge::DT_FLOAT16, false, 128, kWideHeads),
            MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {kUnionBlockShapeX, 64}), &compileInfo,
            "Ascend950", 56, 262144);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        expectNarrow(info, 128U);
        EXPECT_EQ(ReadTilingU32(info, kVL1BufNumOffset), 2U);
    }
    {
        // Y=128 fills one L1 group, so the wide 256-token tile is not selected.
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx(
            "GenericBlockSparseAttention", MakeUnionInputs(ge::DT_BF16, 256, kWideHeads, 128),
            MakeOutputs(ge::DT_BF16, false, 256, kWideHeads),
            MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kUnionBlockShape), &compileInfo,
            "Ascend950", 56, 262144);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        expectNarrow(info, 128U);
    }
    {
        // D=160 is inside the 950 range but is not a 64-element PV fragment.
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx(
            "GenericBlockSparseAttention", MakeUnionInputs(ge::DT_FLOAT16, 160, kWideHeads, 8),
            MakeOutputs(ge::DT_FLOAT16, false, 160, kWideHeads),
            MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {kUnionBlockShapeX, 8}), &compileInfo,
            "Ascend950", 56, 262144);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        expectNarrow(info, 128U);
    }
    {
        // 950 non-quant Union accepts Y=3, but 128 is not divisible by 3.
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx(
            "GenericBlockSparseAttention", MakeUnionInputs(ge::DT_BF16, 192, kWideHeads, 3),
            MakeOutputs(ge::DT_BF16, false, 192, kWideHeads),
            MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {kUnionBlockShapeX, 3}), &compileInfo,
            "Ascend950", 56, 262144);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        expectNarrow(info, 128U);
    }
    {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        auto inputs = MakeUnionInputs(ge::DT_FLOAT16, 256, kWideHeads, 8);
        inputs[1] = {
            {{kMaxBlocks, 1, kBlockSize, 256}, {kMaxBlocks, 1, kBlockSize, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND};
        inputs[2] = inputs[1];
        gert::TilingContextPara ctx(
            "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false, 256, kWideHeads),
            MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BNBD", 0, false, {kUnionBlockShapeX, 8}), &compileInfo,
            "Ascend950", 56, 262144);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        expectNarrow(info, 128U);
    }
    {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx(
            "GenericBlockSparseAttention", MakeUnionInputs(ge::DT_FLOAT8_E4M3FN, 128, kWideHeads, 64),
            MakeOutputs(ge::DT_FLOAT16, false, 128, kWideHeads),
            MakeAttrs(3, 5, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {kUnionBlockShapeX, 64}), &compileInfo,
            "Ascend950", 56, 262144);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        EXPECT_EQ(ReadTilingU32(info, kQTileOffset), 128U);
        checkPackReserved(info);
    }
    {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx(
            "GenericBlockSparseAttention", MakeUnionInputs(ge::DT_FLOAT16, 256, kWideHeads, 8),
            MakeOutputs(ge::DT_FLOAT16, false, 256, kWideHeads),
            MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {kUnionBlockShapeX, 8}), &compileInfo,
            "Ascend910B", 40, 196608);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        checkPackReserved(info);
        EXPECT_NE(ReadTilingU32(info, kKvTileOffset), 256U);
    }

    for (bool returnLse : {false, true}) {
        SCOPED_TRACE(testing::Message() << "BSND LSE=" << returnLse);
        auto inputs = MakeUnionInputs(ge::DT_BF16, 256, kWideHeads, 8);
        inputs[0] = {{{2, 17, kWideHeads, 256}, {2, 17, kWideHeads, 256}}, ge::DT_BF16, ge::FORMAT_ND};
        inputs[1] = {{{4, kBlockSize, 1, 256}, {4, kBlockSize, 1, 256}}, ge::DT_BF16, ge::FORMAT_ND};
        inputs[2] = inputs[1];
        inputs[11] = inputs[12] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
        inputs[13] = inputs[14] = {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND};
        inputs[15] = {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND};
        auto outputs = MakeOutputs(ge::DT_BF16, returnLse, 256, kWideHeads);
        outputs[0] = {{{2, 17, kWideHeads, 256}, {2, 17, kWideHeads, 256}}, ge::DT_BF16, ge::FORMAT_ND};
        if (returnLse) {
            outputs[1] = {{{2, kWideHeads, 17, 1}, {2, kWideHeads, 17, 1}}, ge::DT_FLOAT, ge::FORMAT_ND};
        }
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx(
            "GenericBlockSparseAttention", inputs, outputs,
            MakeAttrs(3, 0, 0, returnLse, 0.0f, -1, -1, 4, "BSND", "PA_BBND", 0, false, {kUnionBlockShapeX, 8}),
            &compileInfo, "Ascend950", 56, 262144);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        if (returnLse) {
            expectNarrow(info, 128U);
        } else {
            expectWide(info);
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_ub_budget_includes_exact_mask)
{
    const auto unsafe = GbsaKernelArch35::MakeUbLayout(32, 512, 256, 128, 1, true, false);
    EXPECT_GT(unsafe.end, 256U * 1024U);
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx(
            "GenericBlockSparseAttention", MakeUnionInputs(dtype, 256, 4, 1), MakeOutputs(dtype, false, 256, 4),
            MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {kUnionBlockShapeX, 1}), &compileInfo,
            "Ascend950", 56, 262144);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        EXPECT_EQ(ReadTilingU32(info, 176U), 32U);
        EXPECT_EQ(ReadTilingU32(info, 180U), 256U);
        EXPECT_EQ(ReadTilingU32(info, 120U), 0U);
        const auto ub = GbsaKernelArch35::MakeUbLayout(32, 256, 256, ReadTilingU32(info, 188U), 1, true, false);
        EXPECT_LE(ub.end, GbsaKernelArch35::USABLE_UB_BYTES);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_fp8_l1_and_lse_all_output_types)
{
    for (int64_t dim : {128}) {
        for (int64_t heads : {1, 4, 8, 16}) {
            for (auto out : {ge::DT_FLOAT16, ge::DT_BF16}) {
                for (bool lse : {false, true}) {
                    SCOPED_TRACE(std::to_string(dim) + "/" + std::to_string(heads));
                    GenericBlockSparseAttentionCompileInfo compileInfo;
                    gert::TilingContextPara ctx(
                        "GenericBlockSparseAttention", MakeUnionInputs(ge::DT_FLOAT8_E4M3FN, dim, heads, 128),
                        MakeOutputs(out, lse, dim, heads),
                        MakeAttrs(3, 5, 0, lse, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kUnionBlockShape),
                        &compileInfo, "Ascend950", 56, 262144);
                    TilingInfo info;
                    ASSERT_TRUE(ExecuteTiling(ctx, info));
                    const uint32_t qK = ReadTilingU32(info, 192U);
                    EXPECT_GE(qK, static_cast<uint32_t>(dim));
                    const uint32_t qBytes = ReadTilingU32(info, 184U) * qK * ReadTilingU32(info, 216U);
                    const uint32_t kBytes =
                        ReadTilingU32(info, 188U) * ReadTilingU32(info, 196U) * ReadTilingU32(info, 220U);
                    const uint32_t pBytes =
                        ReadTilingU32(info, 200U) * ReadTilingU32(info, 208U) * ReadTilingU32(info, 228U);
                    const uint32_t vBytes =
                        ReadTilingU32(info, 204U) * ReadTilingU32(info, 212U) * ReadTilingU32(info, 224U);
                    EXPECT_GE(qBytes, ReadTilingU32(info, 184U) * GbsaKernelArch35::AlignUp(dim, 32U));
                    EXPECT_LE(qBytes + kBytes + pBytes + vBytes, 512U * 1024U);
                    EXPECT_EQ(ReadTilingU32(info, 120U), 0U);
                    EXPECT_EQ(info.tilingKey,
                              static_cast<int64_t>((out == ge::DT_FLOAT16 ? 9250002071000012ULL : 9250002071000022ULL) +
                                                   (lse ? 100000000ULL : 0ULL)));
                    const auto ub = GbsaKernelArch35::MakeUbLayout(ReadTilingU32(info, 176U), ReadTilingU32(info, 180U),
                                                                   dim, ReadTilingU32(info, 188U), 128, true, true);
                    EXPECT_LE(ub.end, GbsaKernelArch35::USABLE_UB_BYTES);
                }
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_fp8_rejects_unsupported_head_dim)
{
    for (int64_t dim : {1, 64, 127, 129, 192, 256, 512}) {
        for (bool lse : {false, true}) {
            GenericBlockSparseAttentionCompileInfo compileInfo;
            gert::TilingContextPara ctx(
                "GenericBlockSparseAttention", MakeUnionInputs(ge::DT_FLOAT8_E4M3FN, dim, 16, 128),
                MakeOutputs(ge::DT_FLOAT16, lse, dim, 16),
                MakeAttrs(3, 5, 0, lse, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kUnionBlockShape), &compileInfo,
                "Ascend950", 56, 262144);
            ExecuteTestCase(ctx, ge::GRAPH_FAILED);
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_fp8_rejects_softmax_precision_1)
{
    // SoftmaxUnion runs FP32 S for FP8 as well; only softmaxPrecision=0 is valid.
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara ctx("GenericBlockSparseAttention", MakeUnionInputs(ge::DT_FLOAT8_E4M3FN, 128, 16, 128),
                                MakeOutputs(ge::DT_FLOAT16, false, 128, 16),
                                MakeAttrs(3, 5, 1, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kUnionBlockShape),
                                &compileInfo, "Ascend950", 56, 262144);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mode_rejects_mxfp8)
{
    // MXFP8 Union requires headDim=192/256; D128 must still fail.
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara ctx("GenericBlockSparseAttention", MakeUnionInputs(ge::DT_FLOAT8_E4M3FN, 128, 16, 128),
                                MakeOutputs(ge::DT_FLOAT16, false, 128, 16),
                                MakeAttrs(3, 6, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kUnionBlockShape),
                                &compileInfo, "Ascend950", 56, 262144);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mxfp8_layout_dispatch)
{
    constexpr int64_t dim = 192;
    constexpr int64_t heads = 4;
    constexpr int64_t kvHeads = 1;
    constexpr int64_t scalePairs = (dim + 63) / 64;
    for (const std::string layout : {"TND", "BSND", "BNSD"}) {
        for (auto outDtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
            for (const std::string& kvLayout : {layout, std::string("PA_BBND"), std::string("PA_BNBD")}) {
                const bool paged = kvLayout != layout;
                auto inputs = MakeUnionInputs(ge::DT_FLOAT8_E4M3FN, dim, heads, 128);
                if (layout == "TND") {
                    inputs[0] = MakeTensorDescription({kT, heads, dim}, ge::DT_FLOAT8_E4M3FN);
                    inputs[7] = MakeTensorDescription({kT, heads, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
                } else if (layout == "BSND") {
                    inputs[0] = MakeTensorDescription({kBatch, kS1, heads, dim}, ge::DT_FLOAT8_E4M3FN);
                    inputs[1] = MakeTensorDescription({kBatch, kS2, kvHeads, dim}, ge::DT_FLOAT8_E4M3FN);
                    inputs[7] = MakeTensorDescription({kBatch, kS1, heads, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
                } else {
                    inputs[0] = MakeTensorDescription({kBatch, heads, kS1, dim}, ge::DT_FLOAT8_E4M3FN);
                    inputs[1] = MakeTensorDescription({kBatch, kvHeads, kS2, dim}, ge::DT_FLOAT8_E4M3FN);
                    inputs[7] = MakeTensorDescription({kBatch, heads, kS1, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
                }
                if (kvLayout == "PA_BBND") {
                    inputs[1] = MakeTensorDescription({kMaxBlocks, kBlockSize, kvHeads, dim}, ge::DT_FLOAT8_E4M3FN);
                    inputs[8] =
                        MakeTensorDescription({kMaxBlocks, kBlockSize, kvHeads, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
                    inputs[9] =
                        MakeTensorDescription({kMaxBlocks, kBlockSize / 64, kvHeads, dim, 2}, ge::DT_FLOAT8_E8M0);
                } else if (kvLayout == "PA_BNBD") {
                    inputs[1] = MakeTensorDescription({kMaxBlocks, kvHeads, kBlockSize, dim}, ge::DT_FLOAT8_E4M3FN);
                    inputs[8] =
                        MakeTensorDescription({kMaxBlocks, kvHeads, kBlockSize, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
                    inputs[9] =
                        MakeTensorDescription({kMaxBlocks, kvHeads, kBlockSize / 64, dim, 2}, ge::DT_FLOAT8_E8M0);
                } else if (layout == "TND") {
                    inputs[1] = MakeTensorDescription({kS2, kvHeads, dim}, ge::DT_FLOAT8_E4M3FN);
                    inputs[8] = MakeTensorDescription({kS2, kvHeads, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
                    inputs[9] = MakeTensorDescription({kBatch, kvHeads, dim, 2}, ge::DT_FLOAT8_E8M0);
                } else if (layout == "BSND") {
                    inputs[8] = MakeTensorDescription({kBatch, kS2, kvHeads, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
                    inputs[9] = MakeTensorDescription({kBatch, kvHeads, dim, 2}, ge::DT_FLOAT8_E8M0);
                } else {
                    inputs[8] = MakeTensorDescription({kBatch, kvHeads, kS2, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
                    inputs[9] = MakeTensorDescription({kBatch, kvHeads, dim, 2}, ge::DT_FLOAT8_E8M0);
                }
                inputs[2] = inputs[1];
                if (layout == "TND") {
                    inputs[11] = MakeTensorDescription({kBatch + 1}, ge::DT_INT64);
                    inputs[12] = kvLayout == "TND" ?
                                     MakeTensorDescription({kBatch + 1}, ge::DT_INT64) :
                                     gert::TilingContextPara::TensorDescription{{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                    inputs[13] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                    inputs[14] = paged ?
                                     MakeTensorDescription({kBatch}, ge::DT_INT32) :
                                     gert::TilingContextPara::TensorDescription{{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                } else {
                    inputs[11] = inputs[12] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                    inputs[13] = inputs[14] = MakeTensorDescription({kBatch}, ge::DT_INT32);
                }
                inputs[15] = paged ? MakeTensorDescription({kBatch, kMaxBlocks}, ge::DT_INT32) :
                                     gert::TilingContextPara::TensorDescription{{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                const bool bnsd = layout == "BNSD";
                const bool bsnd = layout == "BSND";
                const uint64_t kvField = kvLayout == "PA_BNBD" ? 81000000ULL :
                                         paged                 ? 71000000ULL :
                                         bnsd                  ? 10000000ULL :
                                         bsnd                  ? 20000000ULL :
                                                                 30000000ULL;
                const uint64_t dtypeField = outDtype == ge::DT_FLOAT16 ? 10ULL : 20ULL;
                const uint64_t qField = bnsd ? 3ULL : bsnd ? 4ULL : 2ULL;
                const uint64_t baseKey = 9250004000000000ULL + kvField + dtypeField + qField;
                for (bool returnLse : {false, true}) {
                    auto outputs = MakeOutputs(outDtype, returnLse, dim, heads);
                    if (bnsd) {
                        outputs[0] = MakeTensorDescription({kBatch, heads, kS1, dim}, outDtype);
                    } else if (bsnd) {
                        outputs[0] = MakeTensorDescription({kBatch, kS1, heads, dim}, outDtype);
                    }
                    if (returnLse) {
                        outputs[1] = bnsd || bsnd ? MakeTensorDescription({kBatch, heads, kS1, 1}, ge::DT_FLOAT) :
                                                    MakeTensorDescription({kT, heads, 1}, ge::DT_FLOAT);
                    }
                    GenericBlockSparseAttentionCompileInfo compileInfo;
                    gert::TilingContextPara ctx(
                        "GenericBlockSparseAttention", inputs, outputs,
                        MakeAttrs(3, 6, 0, returnLse, 0.0f, -1, -1, 4, layout, kvLayout, 0, false, kUnionBlockShape),
                        &compileInfo, "Ascend950", 56, 262144);
                    ExecuteTestCase(ctx, ge::GRAPH_SUCCESS, baseKey + (returnLse ? kUnionLseKeyOffset : 0ULL));
                }
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mxfp8_block_shape_x)
{
    constexpr int64_t dim = 192;
    constexpr int64_t heads = 8;
    constexpr int64_t kvHeads = 1;
    constexpr int64_t scalePairs = (dim + 63) / 64;
    auto inputs = MakeUnionInputs(ge::DT_FLOAT8_E4M3FN, dim, heads, 128);
    inputs[0] = MakeTensorDescription({kT, heads, dim}, ge::DT_FLOAT8_E4M3FN);
    inputs[1] = MakeTensorDescription({kMaxBlocks, kBlockSize, kvHeads, dim}, ge::DT_FLOAT8_E4M3FN);
    inputs[2] = inputs[1];
    inputs[7] = MakeTensorDescription({kT, heads, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
    inputs[8] = MakeTensorDescription({kMaxBlocks, kBlockSize, kvHeads, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
    inputs[9] = MakeTensorDescription({kMaxBlocks, kBlockSize / 64, kvHeads, dim, 2}, ge::DT_FLOAT8_E8M0);
    inputs[11] = MakeTensorDescription({kBatch + 1}, ge::DT_INT64);
    inputs[12] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    inputs[13] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
    inputs[14] = MakeTensorDescription({kBatch}, ge::DT_INT32);
    inputs[15] = MakeTensorDescription({kBatch, kMaxBlocks}, ge::DT_INT32);
    auto outputs = MakeOutputs(ge::DT_BF16, false, dim, heads);
    for (int64_t blockX : {2, 4, 6, 8, 10, 12, 14, 16}) {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx(
            "GenericBlockSparseAttention", inputs, outputs,
            MakeAttrs(3, 6, 0, false, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {blockX, 128}), &compileInfo,
            "Ascend950", 56, 262144);
        ExecuteTestCase(ctx, ge::GRAPH_SUCCESS, 9250004071000022ULL);
    }
    for (int64_t blockX : {1, 3, 15, 18}) {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx(
            "GenericBlockSparseAttention", inputs, outputs,
            MakeAttrs(3, 6, 0, false, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {blockX, 128}), &compileInfo,
            "Ascend950", 56, 262144);
        ExecuteTestCase(ctx, ge::GRAPH_FAILED);
    }
    // Unified Union bound: groupSize * blockShapeX must stay <= 128 (16 * 10 = 160 fails).
    inputs[0] = MakeTensorDescription({kT, 16, dim}, ge::DT_FLOAT8_E4M3FN);
    inputs[7] = MakeTensorDescription({kT, 16, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
    auto outputs16 = MakeOutputs(ge::DT_BF16, false, dim, 16);
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara ctx("GenericBlockSparseAttention", inputs, outputs16,
                                MakeAttrs(3, 6, 0, false, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {10, 128}),
                                &compileInfo, "Ascend950", 56, 262144);
    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_batched_layout_dispatch)
{
    for (const std::string layout : {"BSND", "BNSD"}) {
        for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN}) {
            const bool fp8 = dtype == ge::DT_FLOAT8_E4M3FN;
            for (const std::string& kvLayout : {layout, std::string("PA_BBND"), std::string("PA_BNBD")}) {
                const bool paged = kvLayout != layout;
                auto inputs = MakeUnionInputs(dtype, 128, 4, 128);
                if (layout == "BSND") {
                    inputs[0] = {{{2, 17, 4, 128}, {2, 17, 4, 128}}, dtype, ge::FORMAT_ND};
                    inputs[1] = {{{2, 129, 1, 128}, {2, 129, 1, 128}}, dtype, ge::FORMAT_ND};
                } else {
                    inputs[0] = {{{2, 4, 17, 128}, {2, 4, 17, 128}}, dtype, ge::FORMAT_ND};
                    inputs[1] = {{{2, 1, 129, 128}, {2, 1, 129, 128}}, dtype, ge::FORMAT_ND};
                }
                if (kvLayout == "PA_BBND") {
                    inputs[1] = {{{4, 128, 1, 128}, {4, 128, 1, 128}}, dtype, ge::FORMAT_ND};
                } else if (kvLayout == "PA_BNBD") {
                    inputs[1] = {{{4, 1, 128, 128}, {4, 1, 128, 128}}, dtype, ge::FORMAT_ND};
                }
                inputs[2] = inputs[1];
                inputs[11] = inputs[12] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                inputs[13] = inputs[14] = {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND};
                inputs[15] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                if (paged) {
                    inputs[15] = {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND};
                }
                const auto outDtype = fp8 ? ge::DT_FLOAT16 : dtype;
                const bool bnsd = layout == "BNSD";
                const uint64_t kvField = kvLayout == "PA_BNBD" ? 81000000ULL :
                                         paged                 ? 71000000ULL :
                                         bnsd                  ? 10000000ULL :
                                                                 20000000ULL;
                const uint64_t dtypeField = fp8 ? 10ULL : dtype == ge::DT_BF16 ? 22220ULL : 0ULL;
                for (bool arch35 : {false, true}) {
                    if (!arch35 && fp8) {
                        continue;
                    }
                    const uint64_t base = arch35 ? 9250002000000000ULL : 9200002000000000ULL;
                    const uint64_t baseKey = base + kvField + dtypeField + (bnsd ? 3ULL : 4ULL);
                    for (bool returnLse : {false, true}) {
                        auto outputs = MakeOutputs(outDtype, returnLse);
                        if (bnsd) {
                            outputs[0] = {{{2, 4, 17, 128}, {2, 4, 17, 128}}, outDtype, ge::FORMAT_ND};
                        } else {
                            outputs[0] = {{{2, 17, 4, 128}, {2, 17, 4, 128}}, outDtype, ge::FORMAT_ND};
                        }
                        if (returnLse) {
                            outputs[1] = {{{2, 4, 17, 1}, {2, 4, 17, 1}}, ge::DT_FLOAT, ge::FORMAT_ND};
                        }
                        const uint64_t key = baseKey + (returnLse ? kUnionLseKeyOffset : 0ULL);
                        GenericBlockSparseAttentionCompileInfo compileInfo;
                        gert::TilingContextPara ctx("GenericBlockSparseAttention", inputs, outputs,
                                                    MakeAttrs(3, fp8 ? 5 : 0, 0, returnLse, 0.0f, -1, -1, 4, layout,
                                                              kvLayout, 0, false, kUnionBlockShape),
                                                    &compileInfo, arch35 ? "Ascend950" : "Ascend910B", arch35 ? 56 : 40,
                                                    arch35 ? 262144 : 196608);
                        ExecuteTestCase(ctx, ge::GRAPH_SUCCESS, key);
                    }
                }
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mode_tnd_pa_bnbd)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        auto inputs = MakeUnionInputs(dtype, 128, 4, 128);
        // PA_BNBD: [numBlocks, Nkv, blockSize, D]
        inputs[1] = {{{kMaxBlocks, 1, kBlockSize, 128}, {kMaxBlocks, 1, kBlockSize, 128}}, dtype, ge::FORMAT_ND};
        inputs[2] = inputs[1];
        for (bool arch35 : {false, true}) {
            const uint64_t base = arch35 ? 9250002081000002ULL : 9200002081000002ULL;
            const uint64_t baseKey = base + (dtype == ge::DT_BF16 ? 22220ULL : 0ULL);
            for (bool returnLse : {false, true}) {
                const uint64_t key = baseKey + (returnLse ? kUnionLseKeyOffset : 0ULL);
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara ctx(
                    "GenericBlockSparseAttention", inputs, MakeOutputs(dtype, returnLse, 128, 4),
                    MakeAttrs(3, 0, 0, returnLse, 0.0f, -1, -1, 4, "TND", "PA_BNBD", 0, false, kUnionBlockShape),
                    &compileInfo, arch35 ? "Ascend950" : "Ascend910B", arch35 ? 56 : 40, arch35 ? 262144 : 196608);
                ExecuteTestCase(ctx, ge::GRAPH_SUCCESS, key);
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mode_accepts_multi_kv_heads)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    constexpr int64_t kQHeads = 8;
    constexpr int64_t kKvHeads = 2;
    auto inputs = MakeInputs(ge::DT_FLOAT16, 128, kQHeads, kKvHeads);
    inputs[3] = {{{kKvHeads, 1, 2}, {kKvHeads, 1, 2}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{kKvHeads, 1}, {kKvHeads, 1}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[6] = {{{kKvHeads, 1, 2 * 128}, {kKvHeads, 1, 2 * 128}}, ge::DT_INT32, ge::FORMAT_ND};
    gert::TilingContextPara ctx("GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_FLOAT16, false, 128, kQHeads),
                                MakeAttrs(3, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, kUnionBlockShape),
                                &compileInfo, "Ascend950", 56, 262144);
    ExecuteTestCase(ctx, ge::GRAPH_SUCCESS, 9250002071000002ULL);
}

TEST_F(generic_block_sparse_attention_tiling_ut, quant_type_dtype_and_soc_matrix)
{
    for (const std::string soc : {"Ascend910B", "Ascend950"}) {
        for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN, ge::DT_INT8}) {
            for (int64_t quantType : {0, 3, 5, 6, 7}) {
                const bool arch35 = soc == "Ascend950";
                const bool supported = (quantType == 0 && (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16)) ||
                                       (quantType == 5 && arch35 && dtype == ge::DT_FLOAT8_E4M3FN) ||
                                       (quantType == 7 && !arch35 && dtype == ge::DT_INT8);
                auto inputs = dtype == ge::DT_INT8 ? MakeInt8Inputs(ge::DT_FLOAT, 128) : MakeInputs(dtype, 128);
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara context(
                    "GenericBlockSparseAttention", inputs,
                    MakeOutputs(dtype == ge::DT_BF16 ? ge::DT_BF16 : ge::DT_FLOAT16, false, 128),
                    MakeAttrs(1, quantType, arch35 && dtype == ge::DT_FLOAT8_E4M3FN ? 1 : 0, 0), &compileInfo,
                    soc.c_str(), 40, 262144);
                TilingInfo info;
                EXPECT_EQ(ExecuteTiling(context, info), supported)
                    << "soc=" << soc << ", dtype=" << dtype << ", quantType=" << quantType;
                if (supported && dtype == ge::DT_INT8) {
                    EXPECT_EQ(info.tilingKey, 9200000071001032ULL);
                }
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_rejects_legacy_quant_type_six)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara context("GenericBlockSparseAttention", MakeInt8Inputs(),
                                    MakeOutputs(ge::DT_FLOAT16, false, 256), MakeAttrs(1, 6, 0, 0), &compileInfo,
                                    "Ascend910B", 40, 196608);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

namespace {}

namespace {
std::vector<gert::TilingContextPara::TensorDescription> MakeMxfp8Inputs(int64_t headDim = kD, bool withPScale = false,
                                                                        bool bnbd = false)
{
    auto inputs = MakeInputs(ge::DT_FLOAT8_E4M3FN, headDim);
    const int64_t first = bnbd ? kN2 : kBlockSize;
    const int64_t second = bnbd ? kBlockSize : kN2;
    constexpr int64_t pairs = kBlockSize / 64;
    const int64_t scalePairs = (headDim + 63) / 64;
    inputs[1] = MakeTensorDescription({kMaxBlocks, first, second, headDim}, ge::DT_FLOAT8_E4M3FN);
    inputs[2] = inputs[1];
    inputs[7] = MakeTensorDescription({kT, kN1, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
    inputs[8] = MakeTensorDescription({kMaxBlocks, first, second, scalePairs, 2}, ge::DT_FLOAT8_E8M0);
    inputs[9] =
        MakeTensorDescription({kMaxBlocks, bnbd ? kN2 : pairs, bnbd ? pairs : kN2, headDim, 2}, ge::DT_FLOAT8_E8M0);
    if (withPScale) {
        inputs[10] = {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND};
    }
    return inputs;
}

bool RunMxfp8Validation(const std::vector<gert::TilingContextPara::TensorDescription>& inputs,
                        std::vector<gert::TilingContextPara::TensorDescription> outputs = MakeOutputs(ge::DT_BF16,
                                                                                                      false, 256),
                        bool returnLse = false, const char* layoutKv = "PA_BBND", TilingInfo* result = nullptr)
{
    outputs[0].shape_ = inputs[0].shape_;
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara context("GenericBlockSparseAttention", inputs, outputs,
                                    MakeAttrs(0, 6, 0, returnLse, 0.0f, -1, -1, 4, "TND", layoutKv, 0, false, {1, 4}),
                                    &compileInfo, "Ascend950", 28, 262144);
    TilingInfo info;
    return ExecuteTiling(context, result ? *result : info);
}
} // namespace

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_scale_validation_errors)
{
    ASSERT_TRUE(RunMxfp8Validation(MakeMxfp8Inputs(256)));
    const auto validInputs = MakeMxfp8Inputs(256, true);
    ASSERT_TRUE(RunMxfp8Validation(validInputs));
    for (int index : {7, 8, 9, 10}) {
        for (int error : {0, 1, 2, 3}) {
            if (index == 10 && error == 0) {
                continue; // P scale is optional.
            }
            SCOPED_TRACE(testing::Message() << "scale index=" << index << ", error=" << error);
            auto inputs = validInputs;
            if (error == 0) {
                inputs[index] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
            } else if (error == 1) {
                inputs[index].dtype_ = ge::DT_UINT8;
            } else {
                auto& shape = (index == 8 || index == 9) ? inputs[index].shape_.MutableOriginShape() :
                                                           inputs[index].shape_.MutableStorageShape();
                if (error == 2) {
                    shape.SetDimNum(2);
                    shape.SetDim(1, 1);
                } else {
                    const size_t axis = shape.GetDimNum() - 1U;
                    shape.SetDim(axis, shape.GetDim(axis) + 1);
                }
            }
            EXPECT_FALSE(RunMxfp8Validation(inputs));
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_paged_independent_strides)
{
    constexpr std::array<size_t, 4> slots{1, 2, 8, 9};
    constexpr std::array<size_t, 4> pitchOffsets{104, 112, 280, 288};
    for (const bool bnbd : {false, true}) {
        const char* layout = bnbd ? "PA_BNBD" : "PA_BBND";
        SCOPED_TRACE(layout);
        const int64_t dim = bnbd ? 256 : 192;
        const int64_t row = kN2 * dim;
        const int64_t page = kBlockSize * row;
        const std::array<int64_t, 4> pitches{page + row, page + 2 * row, (page + 3 * row) / 32, page / 32 + 2 * row};
        auto inputs = MakeMxfp8Inputs(dim, false, bnbd);
        auto outputs = MakeOutputs(ge::DT_BF16, false, dim);
        TilingInfo compact, strided;
        ASSERT_TRUE(RunMxfp8Validation(inputs, outputs, false, layout, &compact));
        for (size_t i = 0; i < slots.size(); ++i) {
            SetPageStride(inputs[slots[i]], pitches[i]);
        }
        ASSERT_TRUE(RunMxfp8Validation(inputs, outputs, false, layout, &strided));
        ASSERT_GE(strided.tilingDataSize, pitchOffsets.back() + sizeof(uint64_t));
        EXPECT_EQ(strided.tilingKey, compact.tilingKey);
        for (size_t i = 0; i < slots.size(); ++i) {
            SCOPED_TRACE(slots[i]);
            EXPECT_EQ(ReadTilingU64(strided, pitchOffsets[i]), pitches[i]);
            auto invalid = inputs;
            for (const int64_t badPitch : {int64_t{0}, int64_t{1}, pitches[i] + 1}) {
                invalid[slots[i]].stride_.SetStride(0, badPitch);
                EXPECT_FALSE(RunMxfp8Validation(invalid, outputs, false, layout));
            }
            auto& stride = invalid[slots[i]].stride_;
            stride.SetStride(0, pitches[i]);
            stride.SetStride(stride.GetDimNum() - 1, 2);
            EXPECT_FALSE(RunMxfp8Validation(invalid, outputs, false, layout));
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_group_size_validation_boundary)
{
    for (int64_t group : {64, 65}) {
        SCOPED_TRACE(group);
        auto inputs = MakeMxfp8Inputs(256);
        inputs[0] = {{{kT, group, 256}, {kT, group, 256}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
        inputs[7] = {{{kT, group, 4, 2}, {kT, group, 4, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
        EXPECT_EQ(RunMxfp8Validation(inputs), group <= 64);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_kv512_runtime_batch_and_descriptor_workspace)
{
    for (int64_t batch : {0, 1, 2, 3, 4, 8, 16}) {
        for (int64_t d : {192, 256}) {
            for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
                const int64_t q = 129, kv = 4608, nq = d == 192 ? 64 : 24, nkv = d == 192 ? 4 : 2;
                const int64_t y = d == 192 ? 8 : 4;
                auto inputs = MakeMxfp8Inputs(d);
                inputs[0] = {{{batch, q, nq, d}, {batch, q, nq, d}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
                inputs[1] = {{{batch, kv, nkv, d}, {batch, kv, nkv, d}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
                inputs[2] = inputs[1];
                inputs[3] = {{{nkv, batch * q, 513}, {nkv, batch * q, 513}}, ge::DT_INT32, ge::FORMAT_ND};
                inputs[4] = {{{nkv, batch * q}, {nkv, batch * q}}, ge::DT_INT32, ge::FORMAT_ND};
                inputs[7] = {{{batch, q, nq, d / 64, 2}, {batch, q, nq, d / 64, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
                inputs[8] = {
                    {{batch, kv, nkv, d / 64, 2}, {batch, kv, nkv, d / 64, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
                inputs[9] = {{{batch, nkv, d, 2}, {batch, nkv, d, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
                for (int index : {11, 12, 15})
                    inputs[index] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                inputs[13] = {{{batch}, {batch}}, ge::DT_INT32, ge::FORMAT_ND};
                inputs[14] = inputs[13];
                auto outputs = MakeOutputs(dtype, false, d, nq);
                outputs[0] = inputs[0];
                outputs[0].dtype_ = dtype;
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara ctx("GenericBlockSparseAttention", inputs, outputs,
                                            MakeAttrs(1, 6, 0, 0, 0.0f, -1, -1, 4, "BSND", "BSND", 0, false, {1, y}),
                                            &compileInfo, "Ascend950", 28, 262144);
                if (batch == 0) {
                    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
                    continue;
                }
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(ctx, info));
                const uint64_t expectedBase = 9250002900000020ULL;
                EXPECT_EQ(info.tilingKey, expectedBase + (dtype == ge::DT_FLOAT16 ? 0U : 1U));
                const uint64_t tile = 512U;
                // Descriptor rings precede the independently aligned FP32 FD
                // partials. Host reserves them even if metadata selects prefill.
                uint64_t bytes = 512U + 28U * 12U * 8U * Mxfp8Tiling::DescriptorTileWords(256U, y, false);
                constexpr uint64_t partialCapacity = 8U + 28U - 1U;
                bytes = (bytes + 511U) / 512U * 512U;
                bytes += partialCapacity * 2U * 8U * sizeof(float);
                bytes = (bytes + 511U) / 512U * 512U;
                bytes += partialCapacity * (nq / nkv) * d * sizeof(float);
                ASSERT_EQ(info.workspaceSizes.size(), 1U);
                EXPECT_EQ(info.workspaceSizes[0], bytes + 16U * 1024U * 1024U);
                // Descriptor rings start at the source-compatible 64B offset and carry a Host-selected per-tile stride.
                constexpr size_t cacheOffset = 232;
                uint64_t cacheBegin = 0U;
                uint32_t tensorWords = 0U;
                ASSERT_GE(info.tilingDataSize, cacheOffset + sizeof(cacheBegin) + sizeof(tensorWords));
                std::memcpy(&cacheBegin, info.tilingData.get() + cacheOffset, sizeof(cacheBegin));
                std::memcpy(&tensorWords, info.tilingData.get() + cacheOffset + sizeof(cacheBegin),
                            sizeof(tensorWords));
                EXPECT_EQ(cacheBegin, 512U);
                EXPECT_EQ(tensorWords, Mxfp8Tiling::DescriptorTileWords(256U, y, false));
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_implicit_residual_mode_dispatch)
{
    for (int64_t dim : {192, 256}) {
        for (int64_t mode : {0, 1, 2}) {
            GenericBlockSparseAttentionCompileInfo compileInfo;
            gert::TilingContextPara context(
                "GenericBlockSparseAttention", MakeMxfp8Inputs(dim), MakeOutputs(ge::DT_BF16, false, dim),
                MakeAttrs(1, 6, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", mode, false, {1, 4}), &compileInfo,
                "Ascend950", 28, 262144);
            ExecuteTestCase(context, mode <= 1 ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED,
                            mode == 1 ? 9250002900000153ULL : 9250002900000053ULL);
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_tnd_paged_grouped_shape_boundary)
{
    for (int64_t headDim : {1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 192, 255, 256}) {
        for (int64_t blockY : {0, 1, 2, 4, 8, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256}) {
            auto inputs = MakeMxfp8Inputs(headDim);
            inputs[3] = {{{kN2, kTotalQBlocks, 512}, {kN2, kTotalQBlocks, 512}}, ge::DT_INT32, ge::FORMAT_ND};
            GenericBlockSparseAttentionCompileInfo compileInfo;
            gert::TilingContextPara ctx("GenericBlockSparseAttention", inputs,
                                        MakeOutputs(ge::DT_FLOAT16, false, headDim),
                                        MakeAttrs(1, 6, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {1, blockY}),
                                        &compileInfo, "Ascend950", 56, 262144);
            const bool grouped = (headDim == 192 || headDim == 256) && (blockY == 4 || blockY == 8 || blockY == 16 ||
                                                                        blockY == 32 || blockY == 64 || blockY == 128);
            ExecuteTestCase(ctx, grouped ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED, 9250002900000052ULL);
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_tnd_layout_dispatch_and_lse_boundary)
{
    constexpr int64_t dim = 256;
    for (const std::string layout : {"TND", "PA_BBND", "PA_BNBD"}) {
        for (auto outputType : {ge::DT_FLOAT16, ge::DT_BF16}) {
            for (bool lse : {false, true}) {
                auto inputs = MakeMxfp8Inputs(dim);
                if (layout == "TND") {
                    inputs[1] = {{{kS2, kN2, dim}, {kS2, kN2, dim}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
                    inputs[2] = inputs[1];
                    inputs[8] = {{{kS2, kN2, dim / 64, 2}, {kS2, kN2, dim / 64, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
                    inputs[9] = {{{kBatch, kN2, dim, 2}, {kBatch, kN2, dim, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
                    inputs[12] = inputs[11];
                    inputs[14] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                    inputs[15] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                } else if (layout == "PA_BNBD") {
                    inputs[1] = {{{kMaxBlocks, kN2, kBlockSize, dim}, {kMaxBlocks, kN2, kBlockSize, dim}},
                                 ge::DT_FLOAT8_E4M3FN,
                                 ge::FORMAT_ND};
                    inputs[2] = inputs[1];
                    inputs[8] = {
                        {{kMaxBlocks, kN2, kBlockSize, dim / 64, 2}, {kMaxBlocks, kN2, kBlockSize, dim / 64, 2}},
                        ge::DT_FLOAT8_E8M0,
                        ge::FORMAT_ND};
                    inputs[9] = {
                        {{kMaxBlocks, kN2, kBlockSize / 64, dim, 2}, {kMaxBlocks, kN2, kBlockSize / 64, dim, 2}},
                        ge::DT_FLOAT8_E8M0,
                        ge::FORMAT_ND};
                }
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara ctx("GenericBlockSparseAttention", inputs, MakeOutputs(outputType, lse, dim),
                                            MakeAttrs(0, 6, 0, lse, 0.0f, -1, -1, 4, "TND", layout, 0, false, {1, 4}),
                                            &compileInfo, "Ascend950", 56, 262144);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(ctx, info));
                const uint64_t base = layout == "TND"     ? 9250002900000050ULL :
                                      layout == "PA_BBND" ? 9250002900000052ULL :
                                                            9250002900000054ULL;
                EXPECT_EQ(info.tilingKey, base + (outputType == ge::DT_FLOAT16 ? 0U : 1U));
                // The physical key stays shared; bit 8 of the decimal logical
                // key in tiling data selects the optional output specialization.
                constexpr size_t logicalKeyOffset = 88U;
                uint64_t logicalKey = 0U;
                ASSERT_GE(info.tilingDataSize, logicalKeyOffset + sizeof(logicalKey));
                std::memcpy(&logicalKey, info.tilingData.get() + logicalKeyOffset, sizeof(logicalKey));
                EXPECT_EQ((logicalKey / 100000000ULL) % 10ULL, static_cast<uint64_t>(lse));
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_pipeline_bounded_scale_reservation)
{
    EXPECT_EQ(Mxfp8Tiling::RAW_STAGES, 3U);
    EXPECT_LE(Mxfp8Tiling::UbBytes(), Mxfp8Tiling::UB_CAPACITY);
    EXPECT_EQ(Mxfp8Tiling::DescriptorRows(192, true), 128U);
    EXPECT_EQ(Mxfp8Tiling::DescriptorRows(192, false), 256U);
    EXPECT_EQ(Mxfp8Tiling::DescriptorRows(256, true), 256U);
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_fp32_scores_precision_contract)
{
    // MXFP8 accepts only FP32 precision 0 for either dense layout and output type.
    for (const std::string layout : {"BSND", "BNSD"}) {
        for (auto outputType : {ge::DT_FLOAT16, ge::DT_BF16}) {
            for (int64_t precision : {0LL, 1LL, -1LL, 2LL, 4294967296LL}) {
                auto inputs = MakeMxfp8Inputs(256);
                const bool headMajor = layout == "BNSD";
                SCOPED_TRACE(layout + "/" + std::to_string(outputType) + "/" + std::to_string(precision));
                const int64_t q1 = headMajor ? 24 : 4096;
                const int64_t q2 = headMajor ? 4096 : 24;
                const int64_t k1 = headMajor ? 2 : 16384;
                const int64_t k2 = headMajor ? 16384 : 2;
                inputs[0] = {{{1, q1, q2, 256}, {1, q1, q2, 256}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
                inputs[1] = {{{1, k1, k2, 256}, {1, k1, k2, 256}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
                inputs[2] = inputs[1];
                inputs[3] = {{{2, 4096, 512}, {2, 4096, 512}}, ge::DT_INT32, ge::FORMAT_ND};
                inputs[4] = {{{2, 4096}, {2, 4096}}, ge::DT_INT32, ge::FORMAT_ND};
                inputs[7] = {{{1, q1, q2, 4, 2}, {1, q1, q2, 4, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
                inputs[8] = {{{1, k1, k2, 4, 2}, {1, k1, k2, 4, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
                inputs[9] = {{{1, 2, 256, 2}, {1, 2, 256, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
                for (int index : {11, 12, 15}) {
                    inputs[index] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
                }
                inputs[13] = {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND};
                inputs[14] = inputs[13];
                auto outputs = MakeOutputs(outputType, false, 256, 24);
                outputs[0] = inputs[0];
                outputs[0].dtype_ = outputType;
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara ctx(
                    "GenericBlockSparseAttention", inputs, outputs,
                    MakeAttrs(0, 6, precision, 0, 0.0f, -1, -1, 4, layout, layout, 0, false, {1, 4}), &compileInfo,
                    "Ascend950", 56, 262144);
                if (precision != 0) {
                    ExecuteTestCase(ctx, ge::GRAPH_FAILED);
                    continue;
                }
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(ctx, info));
                EXPECT_EQ(info.tilingKey, (headMajor ? 9250002900000032ULL : 9250002900000020ULL) +
                                              (outputType == ge::DT_BF16 ? 1U : 0U));
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_grouped_raw_ring_capacity)
{
    // Per-AIV Raw three tiles retain 24 KiB; total includes the source's local descriptor capacity.
    EXPECT_EQ(Mxfp8Tiling::RAW_STAGES * 256U * 32U, 24576U);
    EXPECT_EQ(Mxfp8Tiling::UbBytes(), 171136U);
    EXPECT_EQ(Mxfp8Tiling::L1Bytes(), 463104U);
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_full_tile_group_gate_and_l1_contract)
{
    for (int64_t dim : {192, 256}) {
        for (int64_t group : {1, 12, 16, 17, 31, 32, 33, 48, 64, 65, 128}) {
            auto inputs = MakeMxfp8Inputs(dim);
            inputs[0] = {{{kT, group, dim}, {kT, group, dim}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
            inputs[7] = {{{kT, group, dim / 64, 2}, {kT, group, dim / 64, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
            GenericBlockSparseAttentionCompileInfo compileInfo;
            gert::TilingContextPara context("GenericBlockSparseAttention", inputs,
                                            MakeOutputs(ge::DT_BF16, false, dim, group),
                                            MakeAttrs(0, 6, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, {1, 4}),
                                            &compileInfo, "Ascend950", 28, 262144);
            if (group > 64) {
                ExecuteTestCase(context, ge::GRAPH_FAILED);
                continue;
            }
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(context, info));
            // Host selects complete groups: Q32/KV512 through G32, then Q64/KV256.
            const uint32_t q = group <= 32 ? 32U : 64U;
            const uint32_t kv = group <= 32 ? 512U : 256U;
            EXPECT_EQ(ReadTilingU32(info, 176U), q);
            EXPECT_EQ(ReadTilingU32(info, 180U), kv);
            const uint32_t expected[] = {q, kv, 256, 256, q, 256, kv, kv, 1, 1, 2, 3};
            for (size_t i = 0; i < 12; ++i) {
                EXPECT_EQ(ReadTilingU32(info, 184U + i * sizeof(uint32_t)), expected[i]);
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_q64_capacity_and_descriptor_contract)
{
    EXPECT_EQ(Mxfp8Tiling::UbBytes(64), 220800U);
    EXPECT_EQ(Mxfp8Tiling::L1Bytes(64), 268800U);
    EXPECT_LE(Mxfp8Tiling::UbBytes(64), Mxfp8Tiling::UB_CAPACITY);
    EXPECT_LE(Mxfp8Tiling::L1Bytes(64), Mxfp8Tiling::L1_CAPACITY);
    for (uint32_t dim : {192U, 256U}) {
        for (bool paged : {false, true}) {
            EXPECT_EQ(Mxfp8Tiling::DescriptorRows(dim, paged, 256), 128U);
            for (uint32_t y : {4U, 8U, 16U, 32U, 64U, 128U}) {
                EXPECT_EQ(Mxfp8Tiling::DescriptorTileWords(128, y, paged, 256),
                          2U * GbsaKernelArch35::Mxfp8Descriptor::GroupWords(128, y, paged));
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_block_y16_preserves_capacity_tiers)
{
    for (int64_t dim : {192, 256}) {
        for (int64_t group : {1, 12, 16, 32, 33, 64}) {
            for (int64_t residual : {0, 1}) {
                auto inputs = MakeMxfp8Inputs(dim);
                inputs[0] = {{{kT, group, dim}, {kT, group, dim}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
                inputs[7] = {{{kT, group, dim / 64, 2}, {kT, group, dim / 64, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara context(
                    "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_BF16, false, dim, group),
                    MakeAttrs(0, 6, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", residual, false, {1, 16}), &compileInfo,
                    "Ascend950", 28, 262144);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(context, info));
                EXPECT_EQ(info.tilingKey, 9250002900000053ULL + (group > 32 ? 200U : 0U) + residual * 100U);
                EXPECT_EQ(ReadTilingU32(info, 176U), group <= 32 ? 32U : 64U);
                EXPECT_EQ(ReadTilingU32(info, 180U), group <= 32 ? 512U : 256U);
                // The Host-selected descriptor tile stride is smaller for Y16;
                // the Q/K/V/P capacities and buffer counts remain unchanged.
                const uint32_t tileWords = group > 32 ? 160U : (dim == 192 ? 320U : 288U);
                EXPECT_EQ(ReadTilingU32(info, 240U), tileWords);
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_block_y32_preserves_capacity_tiers)
{
    for (int64_t dim : {192, 256}) {
        for (int64_t group : {1, 12, 16, 32, 33, 64}) {
            for (int64_t residual : {0, 1}) {
                auto inputs = MakeMxfp8Inputs(dim);
                inputs[0] = {{{kT, group, dim}, {kT, group, dim}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
                inputs[7] = {{{kT, group, dim / 64, 2}, {kT, group, dim / 64, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara context(
                    "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_BF16, false, dim, group),
                    MakeAttrs(0, 6, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", residual, false, {1, 32}), &compileInfo,
                    "Ascend950", 28, 262144);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(context, info));
                EXPECT_EQ(info.tilingKey, 9250002900000053ULL + (group > 32 ? 200U : 0U) + residual * 100U);
                EXPECT_EQ(ReadTilingU32(info, 176U), group <= 32 ? 32U : 64U);
                EXPECT_EQ(ReadTilingU32(info, 180U), group <= 32 ? 512U : 256U);
                // The Host-selected descriptor tile stride is smaller for Y32;
                // the Q/K/V/P capacities and buffer counts remain unchanged.
                const uint32_t tileWords = group > 32 ? 96U : (dim == 192 ? 192U : 160U);
                EXPECT_EQ(ReadTilingU32(info, 240U), tileWords);
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_large_sparse_blocks_preserve_capacity_tiers)
{
    for (int64_t blockY : {64, 128}) {
        for (int64_t dim : {192, 256}) {
            for (int64_t group : {1, 12, 16, 32, 33, 64}) {
                for (int64_t residual : {0, 1}) {
                    auto inputs = MakeMxfp8Inputs(dim);
                    inputs[0] = {{{kT, group, dim}, {kT, group, dim}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND};
                    inputs[7] = {
                        {{kT, group, dim / 64, 2}, {kT, group, dim / 64, 2}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND};
                    GenericBlockSparseAttentionCompileInfo compileInfo;
                    gert::TilingContextPara context(
                        "GenericBlockSparseAttention", inputs, MakeOutputs(ge::DT_BF16, false, dim, group),
                        MakeAttrs(0, 6, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", residual, false, {1, blockY}),
                        &compileInfo, "Ascend950", 28, 262144);
                    TilingInfo info;
                    ASSERT_TRUE(ExecuteTiling(context, info));
                    EXPECT_EQ(info.tilingKey, 9250002900000053ULL + (group > 32 ? 200U : 0U) + residual * 100U);
                    const uint32_t q = group <= 32 ? 32U : 64U;
                    const uint32_t kv = group <= 32 ? 512U : 256U;
                    EXPECT_EQ(ReadTilingU32(info, 176U), q);
                    EXPECT_EQ(ReadTilingU32(info, 180U), kv);
                    const uint32_t expected[] = {q, kv, 256, 256, q, 256, kv, kv, 1, 1, 2, 3};
                    for (size_t i = 0; i < 12; ++i) {
                        EXPECT_EQ(ReadTilingU32(info, 184U + i * sizeof(uint32_t)), expected[i]);
                    }
                    // Larger sparse blocks reduce descriptor records, not the data/scale buffer capacities.
                    const uint32_t tileWords = blockY == 64 ? (group > 32 ? 64U : (dim == 192 ? 128U : 96U)) :
                                                              (group > 32 ? 48U : (dim == 192 ? 96U : 64U));
                    EXPECT_EQ(ReadTilingU32(info, 240U), tileWords);
                }
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, mxfp8_rejects_invalid_lse_output)
{
    const auto inputs = MakeMxfp8Inputs(256);
    const auto validOutputs = MakeOutputs(ge::DT_BF16, true, 256);
    ASSERT_TRUE(RunMxfp8Validation(inputs, validOutputs, true));
    for (int error : {0, 1, 2}) {
        SCOPED_TRACE(error);
        auto outputs = validOutputs;
        if (error == 0) {
            outputs[1].dtype_ = ge::DT_BF16;
        } else if (error == 1) {
            outputs[1] = {{{kT, kN1, 2}, {kT, kN1, 2}}, ge::DT_FLOAT, ge::FORMAT_ND};
        } else {
            outputs[1] = {{{kT, kN1, 1, 1}, {kT, kN1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND};
        }
        EXPECT_FALSE(RunMxfp8Validation(inputs, outputs, true));
    }
}

// ============================================================================
// Incremental coverage: structured error-log branches (PR #17031).
// Each case first asserts a known-good baseline, then breaks exactly one field so
// the failure lands on the intended OP_LOGE_FOR_* line.
// ============================================================================
namespace {
constexpr int64_t kA4C4D = 256; // A4C4 only supports headDim 192/256.
constexpr int64_t kMxfp4ScalePair = 2;
constexpr int64_t kA8C4ScaleGroup = 16;
constexpr int64_t kA8C4QSeq = 16;

struct TensorCase {
    std::vector<gert::TilingContextPara::TensorDescription> inputs;
    std::vector<gert::TilingContextPara::TensorDescription> outputs;
};

void SetDescShape(gert::TilingContextPara::TensorDescription& desc, const gert::Shape& shape)
{
    desc.shape_.MutableOriginShape() = shape;
    desc.shape_.MutableStorageShape() = shape;
}

TensorCase MakeA4C4Case(int64_t headDim = kA4C4D, int64_t numHeads = kN1, int64_t kvHeads = kN2)
{
    const gert::Shape qShape({kT, numHeads, headDim});
    const gert::Shape kvShape({kMaxBlocks, kBlockSize, kvHeads, headDim});
    const gert::Shape vScaleShape({kMaxBlocks, kMxfp4ScalePair, kvHeads, headDim, kMxfp4ScalePair});
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        MakeTensorDescription(qShape, ge::DT_FLOAT4_E2M1),
        MakeTensorDescription(kvShape, ge::DT_FLOAT4_E2M1),
        MakeTensorDescription(kvShape, ge::DT_FLOAT4_E2M1),
        {{{kvHeads, kT, kTopK}, {kvHeads, kT, kTopK}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{kvHeads, kT}, {kvHeads, kT}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{1024}, {1024}}, ge::DT_INT32, ge::FORMAT_ND},
        {{}, ge::DT_UNDEFINED, ge::FORMAT_ND},
        MakeTensorDescription(gert::Shape({kT, numHeads, headDim / 64, kMxfp4ScalePair}), ge::DT_FLOAT8_E8M0),
        MakeTensorDescription(gert::Shape({kMaxBlocks, kBlockSize, kvHeads, headDim / 64, kMxfp4ScalePair}),
                              ge::DT_FLOAT8_E8M0),
        MakeTensorDescription(vScaleShape, ge::DT_FLOAT8_E8M0),
        {{}, ge::DT_UNDEFINED, ge::FORMAT_ND},
        {{{kBatch + 1}, {kBatch + 1}}, ge::DT_INT64, ge::FORMAT_ND},
        {{}, ge::DT_UNDEFINED, ge::FORMAT_ND},
        {{}, ge::DT_UNDEFINED, ge::FORMAT_ND},
        {{{kBatch}, {kBatch}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{kBatch, kMaxBlocks}, {kBatch, kMaxBlocks}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    return {inputs, MakeOutputs(ge::DT_FLOAT16, false, headDim, numHeads)};
}

bool RunA4C4(const TensorCase& testCase, const std::string& soc = "Ascend950", int64_t softmaxPrec = 0,
             const std::vector<int64_t>& blockShape = kBlockShape)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara ctx(
        "GenericBlockSparseAttention", testCase.inputs, testCase.outputs,
        MakeAttrs(0, 4, softmaxPrec, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, blockShape), &compileInfo, soc, 32,
        262144);
    TilingInfo info;
    return ExecuteTiling(ctx, info);
}

TensorCase MakeA8C4PagedCase(int64_t kvHeads = kN2, int64_t headDim = kD, int64_t groupSize = kN1)
{
    const int64_t qHeads = kvHeads * groupSize;
    const gert::Shape qShape({kA8C4QSeq, qHeads, headDim});
    const gert::Shape kvShape({kMaxBlocks, kBlockSize, kvHeads, headDim});
    auto inputs = MakeInputs(ge::DT_FLOAT8_E4M3FN, headDim, qHeads, kvHeads);
    inputs[0] = MakeTensorDescription(qShape, ge::DT_FLOAT8_E4M3FN);
    inputs[1] = MakeTensorDescription(kvShape, ge::DT_FLOAT4_E2M1);
    inputs[2] = inputs[1];
    inputs[3] = {{{kvHeads, kA8C4QSeq, kTopK}, {kvHeads, kA8C4QSeq, kTopK}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{kvHeads, kA8C4QSeq}, {kvHeads, kA8C4QSeq}}, ge::DT_INT32, ge::FORMAT_ND};
    auto scaleShape = kvShape;
    scaleShape.SetDim(scaleShape.GetDimNum() - 1U, headDim / kA8C4ScaleGroup);
    inputs[8] = MakeTensorDescription(scaleShape, ge::DT_BF16);
    inputs[9] = inputs[8];
    auto outputs = MakeOutputs(ge::DT_BF16, false, headDim, qHeads);
    outputs[0] = MakeTensorDescription(qShape, ge::DT_BF16);
    return {inputs, outputs};
}

bool RunA8C4(const TensorCase& testCase, const std::string& soc = "Ascend950",
             const std::vector<int64_t>& blockShape = kBlockShape)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara ctx("GenericBlockSparseAttention", testCase.inputs, testCase.outputs,
                                MakeAttrs(0, 8, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", 0, false, blockShape),
                                &compileInfo, soc, 32, 262144);
    TilingInfo info;
    return ExecuteTiling(ctx, info);
}

std::vector<gert::TilingContextPara::TensorDescription> MakeUnionCase(ge::DataType dtype, int64_t dim, int64_t heads,
                                                                      int64_t blockY, int64_t group, int64_t capacity)
{
    auto inputs = MakeInputs(dtype, dim, heads);
    inputs[3] = {{{kN2, group, capacity}, {kN2, group, capacity}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[4] = {{{kN2, group}, {kN2, group}}, ge::DT_INT32, ge::FORMAT_ND};
    inputs[6] = {{{kN2, group, capacity * blockY}, {kN2, group, capacity * blockY}}, ge::DT_INT32, ge::FORMAT_ND};
    return inputs;
}

bool RunUnion(const std::vector<gert::TilingContextPara::TensorDescription>& inputs,
              const std::vector<gert::TilingContextPara::TensorDescription>& outputs,
              const std::vector<int64_t>& blockShape, int64_t softmaxPrec = 0, const std::string& soc = "Ascend910B",
              int64_t residualMode = 0, bool consistentTopk = false)
{
    const bool arch35 = soc == "Ascend950";
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara ctx(
        "GenericBlockSparseAttention", inputs, outputs,
        MakeAttrs(3, 0, softmaxPrec, 0, 0.0f, -1, -1, 4, "TND", "PA_BBND", residualMode, consistentTopk, blockShape),
        &compileInfo, soc, arch35 ? 56 : 40, arch35 ? 262144 : 196608);
    TilingInfo info;
    return ExecuteTiling(ctx, info);
}
} // namespace

TEST_F(generic_block_sparse_attention_tiling_ut, a4c4_config_combination_errors)
{
    // Baseline: 950, quantType=4, FP4 Q/K/V, D=256, TND/PA_BBND, blockShape={1,128}, groupSize=4.
    ASSERT_TRUE(RunA4C4(MakeA4C4Case())) << "A4C4 baseline must succeed";
    // headDim must be 192 or 256.
    EXPECT_FALSE(RunA4C4(MakeA4C4Case(128)));
    // blockShapeY must be a power of two inside [4, 128].
    EXPECT_FALSE(RunA4C4(MakeA4C4Case(), "Ascend950", 0, {1, 3}));
    // softmaxPrecision must be 0 (FP32 softmax).
    EXPECT_FALSE(RunA4C4(MakeA4C4Case(), "Ascend950", 1));
    // A4C4 is Ascend950 only.
    EXPECT_FALSE(RunA4C4(MakeA4C4Case(), "Ascend910B"));
    // groupSize must stay in [1, 16].
    EXPECT_FALSE(RunA4C4(MakeA4C4Case(kA4C4D, 17 * kN2)));
    // Q/K/V must be FLOAT4_E2M1.
    {
        auto testCase = MakeA4C4Case();
        for (int index : {0, 1, 2}) {
            testCase.inputs[index].dtype_ = ge::DT_FLOAT16;
        }
        testCase.outputs = MakeOutputs(ge::DT_FLOAT16, false, kA4C4D, kN1);
        EXPECT_FALSE(RunA4C4(testCase));
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, a4c4_scale_validation_errors)
{
    ASSERT_TRUE(RunA4C4(MakeA4C4Case()));
    // Q/K/V scales must be E8M0.
    for (int index : {7, 8, 9}) {
        auto testCase = MakeA4C4Case();
        testCase.inputs[index].dtype_ = ge::DT_UINT8;
        EXPECT_FALSE(RunA4C4(testCase)) << "scale index=" << index;
    }
    // Q/K scales must append [D/64, 2] after the data prefix.
    for (int index : {7, 8}) {
        for (int error : {0, 1, 2}) {
            SCOPED_TRACE(testing::Message() << "scale index=" << index << ", error=" << error);
            auto testCase = MakeA4C4Case();
            auto shape = testCase.inputs[index].shape_.GetStorageShape();
            if (error == 0) {
                shape.SetDim(shape.GetDimNum() - 2U, 3); // D/64 mismatch
            } else if (error == 1) {
                shape.SetDim(shape.GetDimNum() - 1U, 1); // pair count mismatch
            } else {
                shape.SetDimNum(shape.GetDimNum() - 1U); // rank off by one
            }
            SetDescShape(testCase.inputs[index], shape);
            EXPECT_FALSE(RunA4C4(testCase));
        }
    }
    // Q/K scale prefix dims must match Q/K.
    {
        auto testCase = MakeA4C4Case();
        auto shape = testCase.inputs[7].shape_.GetStorageShape();
        shape.SetDim(0, kT + 1);
        SetDescShape(testCase.inputs[7], shape);
        EXPECT_FALSE(RunA4C4(testCase));
    }
    {
        auto testCase = MakeA4C4Case();
        auto shape = testCase.inputs[8].shape_.GetStorageShape();
        shape.SetDim(1, kBlockSize / 2);
        SetDescShape(testCase.inputs[8], shape);
        EXPECT_FALSE(RunA4C4(testCase));
    }
    // p_quant_scale must stay absent.
    {
        auto testCase = MakeA4C4Case();
        testCase.inputs[10] = MakeTensorDescription(gert::Shape({1}), ge::DT_FLOAT);
        EXPECT_FALSE(RunA4C4(testCase));
    }
    // V scale must be [numBlocks, 2, Nkv, D, 2].
    for (int error : {0, 1, 2, 3}) {
        SCOPED_TRACE(testing::Message() << "v-scale error=" << error);
        auto testCase = MakeA4C4Case();
        auto shape = testCase.inputs[9].shape_.GetStorageShape();
        if (error == 0) {
            shape.SetDim(0, kMaxBlocks + 1); // numBlocks mismatch
        } else if (error == 1) {
            shape.SetDim(1, 1); // ceil(page/64) mismatch
        } else if (error == 2) {
            shape.SetDim(3, kA4C4D / 2); // D mismatch
        } else {
            shape.SetDimNum(4); // rank mismatch
        }
        SetDescShape(testCase.inputs[9], shape);
        EXPECT_FALSE(RunA4C4(testCase));
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, a4c4_paged_kv_only_dim0_may_be_strided)
{
    ASSERT_TRUE(RunA4C4(MakeA4C4Case()));
    constexpr int64_t pageElems = kBlockSize * kN2 * kA4C4D;
    for (int index : {1, 2}) {
        SCOPED_TRACE(index);
        // Dim0-only holes are legal: packed MXFP4 keeps an independent physical page pitch.
        {
            auto testCase = MakeA4C4Case();
            testCase.inputs[index].hasStride_ = true;
            testCase.inputs[index].stride_ = gert::Stride({2 * pageElems, kN2 * kA4C4D, kA4C4D, 1});
            EXPECT_TRUE(RunA4C4(testCase));
        }
        // Non-dim0 axes must stay contiguous.
        {
            auto testCase = MakeA4C4Case();
            testCase.inputs[index].hasStride_ = true;
            testCase.inputs[index].stride_ = gert::Stride({pageElems, kN2 * kA4C4D + 1, kA4C4D, 1});
            EXPECT_FALSE(RunA4C4(testCase));
        }
        // Dim0 must be aligned to Nkv*D.
        {
            auto testCase = MakeA4C4Case();
            testCase.inputs[index].hasStride_ = true;
            testCase.inputs[index].stride_ = gert::Stride({pageElems + 1, kN2 * kA4C4D, kA4C4D, 1});
            EXPECT_FALSE(RunA4C4(testCase));
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, arch22_rejects_head_dim_above_256)
{
    // Baseline D=128 succeeds on Ascend910B.
    {
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16),
                                    MakeOutputs(ge::DT_FLOAT16, false), MakeAttrs(1, 0, 0, 0), &compileInfo,
                                    "Ascend910B", 40, 196608);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
    }
    // 384 stays under the 512 storage limit but exceeds the A2/A3 256 headDim cap.
    GenericBlockSparseAttentionCompileInfo compileInfo;
    gert::TilingContextPara ctx("GenericBlockSparseAttention", MakeInputs(ge::DT_FLOAT16, 384),
                                MakeOutputs(ge::DT_FLOAT16, false, 384), MakeAttrs(1, 0, 0, 0), &compileInfo,
                                "Ascend910B", 40, 196608);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(ctx, info));
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_sparse_pattern_bounds)
{
    const auto outputs = MakeOutputs(ge::DT_FLOAT16, false);
    ASSERT_TRUE(RunUnion(MakeUnionCase(ge::DT_FLOAT16, kD, kN1, kBlockSize, 2, kTopK), outputs, kUnionBlockShape));
    // blockShapeX(8) * groupSize must stay <= 128 rows.
    EXPECT_FALSE(RunUnion(MakeUnionCase(ge::DT_FLOAT16, kD, 17 * kN2, kBlockSize, 2, kTopK),
                          MakeOutputs(ge::DT_FLOAT16, false, kD, 17 * kN2), kUnionBlockShape));
    // Union group count (dim1) and capacity (dim2) must be positive.
    EXPECT_FALSE(RunUnion(MakeUnionCase(ge::DT_FLOAT16, kD, kN1, kBlockSize, 0, kTopK), outputs, kUnionBlockShape));
    EXPECT_FALSE(RunUnion(MakeUnionCase(ge::DT_FLOAT16, kD, kN1, kBlockSize, 1, 0), outputs, kUnionBlockShape));
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_block_shape_x_and_packed_row_limit)
{
    for (const auto* soc : {"Ascend910B", "Ascend950"}) {
        for (int64_t blockX : {2, 4, 6, 8, 10, 12, 14, 16}) {
            SCOPED_TRACE(soc);
            SCOPED_TRACE(blockX);
            const int64_t maxGroup = 128 / blockX;
            const int64_t heads = maxGroup * kN2;
            const auto inputs = MakeUnionCase(ge::DT_FLOAT16, kD, heads, kBlockSize, 2, kTopK);
            const auto outputs = MakeOutputs(ge::DT_FLOAT16, false, kD, heads);
            EXPECT_TRUE(RunUnion(inputs, outputs, {blockX, kBlockSize}, 0, soc));

            const int64_t tooManyHeads = (maxGroup + 1) * kN2;
            EXPECT_FALSE(RunUnion(MakeUnionCase(ge::DT_FLOAT16, kD, tooManyHeads, kBlockSize, 2, kTopK),
                                  MakeOutputs(ge::DT_FLOAT16, false, kD, tooManyHeads), {blockX, kBlockSize}, 0, soc));
        }

        const auto inputs = MakeUnionCase(ge::DT_FLOAT16, kD, kN1, kBlockSize, 2, kTopK);
        const auto outputs = MakeOutputs(ge::DT_FLOAT16, false);
        for (int64_t invalidX : {0, 1, 3, 15, 17, 18}) {
            SCOPED_TRACE(invalidX);
            EXPECT_FALSE(RunUnion(inputs, outputs, {invalidX, kBlockSize}, 0, soc));
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_exact_mask_value_contract)
{
    const auto outputs = MakeOutputs(ge::DT_FLOAT16, false);
    ASSERT_TRUE(RunUnion(MakeUnionCase(ge::DT_FLOAT16, kD, kN1, kBlockSize, 2, kTopK), outputs, kUnionBlockShape));
    for (int error : {0, 1, 2}) {
        SCOPED_TRACE(error);
        auto inputs = MakeUnionCase(ge::DT_FLOAT16, kD, kN1, kBlockSize, 2, kTopK);
        if (error == 0) {
            inputs[6].dtype_ = ge::DT_FLOAT16;
        } else {
            auto shape = inputs[6].shape_.GetStorageShape();
            if (error == 1) {
                shape.SetDimNum(2);
            } else {
                shape.SetDim(2, kTopK * kBlockSize - 1);
            }
            SetDescShape(inputs[6], shape);
        }
        EXPECT_FALSE(RunUnion(inputs, outputs, kUnionBlockShape));
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_mode_rejects_residual_and_consistent_topk)
{
    const auto inputs = MakeUnionCase(ge::DT_FLOAT16, kD, kN1, kBlockSize, 2, kTopK);
    const auto outputs = MakeOutputs(ge::DT_FLOAT16, false);
    ASSERT_TRUE(RunUnion(inputs, outputs, kUnionBlockShape));
    EXPECT_FALSE(RunUnion(inputs, outputs, kUnionBlockShape, 0, "Ascend910B", 1));
    EXPECT_FALSE(RunUnion(inputs, outputs, kUnionBlockShape, 0, "Ascend910B", 0, true));
}

TEST_F(generic_block_sparse_attention_tiling_ut, union_arch22_requires_fp32_softmax)
{
    const auto inputs = MakeUnionCase(ge::DT_FLOAT16, kD, kN1, kBlockSize, 2, kTopK);
    const auto outputs = MakeOutputs(ge::DT_FLOAT16, false);
    ASSERT_TRUE(RunUnion(inputs, outputs, kUnionBlockShape, 0, "Ascend910B"));
    EXPECT_FALSE(RunUnion(inputs, outputs, kUnionBlockShape, 1, "Ascend910B"));
}

TEST_F(generic_block_sparse_attention_tiling_ut, a8c4_config_combination_errors)
{
    ASSERT_TRUE(RunA8C4(MakeA8C4PagedCase())) << "A8C4 baseline must succeed";
    // blockShapeY must be 128.
    EXPECT_FALSE(RunA8C4(MakeA8C4PagedCase(), "Ascend950", {1, 64}));
    // A8C4 is Ascend950 only.
    EXPECT_FALSE(RunA8C4(MakeA8C4PagedCase(), "Ascend910B"));
    // headDim must be 128.
    EXPECT_FALSE(RunA8C4(MakeA8C4PagedCase(kN2, 192)));
    // Query must be FLOAT8_E4M3FN.
    {
        auto testCase = MakeA8C4PagedCase();
        testCase.inputs[0].dtype_ = ge::DT_FLOAT16;
        testCase.outputs[0].dtype_ = ge::DT_FLOAT16;
        EXPECT_FALSE(RunA8C4(testCase));
    }
    // groupSize must stay <= 32.
    EXPECT_FALSE(RunA8C4(MakeA8C4PagedCase(kN2, kD, 33)));
    // q/p scales must stay absent.
    for (int index : {7, 10}) {
        auto testCase = MakeA8C4PagedCase();
        testCase.inputs[index] = MakeTensorDescription(gert::Shape({1}), ge::DT_FLOAT);
        EXPECT_FALSE(RunA8C4(testCase)) << "scale index=" << index;
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, a8c4_kv_scale_contract_errors)
{
    ASSERT_TRUE(RunA8C4(MakeA8C4PagedCase()));
    constexpr int64_t scalesPerHead = kD / kA8C4ScaleGroup;
    constexpr int64_t pageElems = kBlockSize * kN2 * scalesPerHead;
    for (int index : {8, 9}) {
        for (int error : {0, 1, 2, 3, 4}) {
            SCOPED_TRACE(testing::Message() << "scale index=" << index << ", error=" << error);
            auto testCase = MakeA8C4PagedCase();
            auto& desc = testCase.inputs[index];
            auto shape = desc.shape_.GetStorageShape();
            if (error == 0) {
                desc.dtype_ = ge::DT_FLOAT16; // must be BF16
            } else if (error == 1) {
                shape.SetDimNum(3); // rank must match K/V
                SetDescShape(desc, shape);
            } else if (error == 2) {
                shape.SetDim(shape.GetDimNum() - 1U, scalesPerHead / 2); // D/16 mismatch
                SetDescShape(desc, shape);
            } else if (error == 3) {
                desc.hasStride_ = true; // stride rank must match scale rank
                desc.stride_ = gert::Stride({kMaxBlocks, kD, 1});
            } else {
                desc.hasStride_ = true; // dim0 stride must align to Nkv * (D/16)
                desc.stride_ = gert::Stride({pageElems + 1, scalesPerHead, scalesPerHead, 1});
            }
            EXPECT_FALSE(RunA8C4(testCase));
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, fd_partial_capacity_respects_arch_and_available_cores)
{
    struct FdCase {
        const char* soc;
        uint32_t cores;
        uint32_t expectedCapacity;
    };
    // The FD gate allows 4 or 19 base tasks on 16 or 64 A6 cores.
    constexpr FdCase cases[] = {{"Ascend960DT", 16, 19}, {"Ascend960DT", 64, 82}};
    constexpr size_t fdPartialCapacityOffset = 128U;
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::Message() << test.soc << " cores=" << test.cores);
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx("GenericBlockSparseAttention", MakeDenseInputs(ge::DT_BF16, kD, 16),
                                    MakeOutputs(ge::DT_BF16, false),
                                    MakeAttrs(0, 0, 0, 0, 0.0f, -1, -1, 4, "TND", "TND"), &compileInfo, test.soc,
                                    test.cores, GbsaRegularA6::UB_CAPACITY_BYTES);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        ASSERT_GE(info.tilingDataSize, fdPartialCapacityOffset + sizeof(uint32_t));
        EXPECT_EQ(ReadTilingU32(info, fdPartialCapacityOffset), test.expectedCapacity);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, arch92_bnsd_union_tiles)
{
    struct UnionCase {
        ge::DataType dtype;
        int64_t headDim;
        int64_t blockY;
        uint32_t qTile;
        uint32_t kvTile;
        int64_t batch = kBatch;
        int64_t kvLen = kS2;
        bool returnLse = false;
    };
    constexpr UnionCase cases[] = {
        {ge::DT_BF16, 128, 128, 64, 256},
        {ge::DT_FLOAT8_E4M3FN, 128, 128, 64, 256},
        {ge::DT_BF16, 192, 8, 64, 128},
        {ge::DT_BF16, 256, 4, 128, 64},
        // B5 with LSE enabled: one full KV tile, a partial second tile, or two full tiles.
        {ge::DT_BF16, 128, 128, 64, 256, 5, 256, true},
        {ge::DT_BF16, 128, 128, 64, 256, 5, 384, true},
        {ge::DT_BF16, 128, 128, 64, 256, 5, 512, true},
        {ge::DT_FLOAT8_E4M3FN, 128, 128, 64, 256, 5, 256, true},
        {ge::DT_FLOAT8_E4M3FN, 128, 128, 64, 256, 5, 384, true},
        {ge::DT_FLOAT8_E4M3FN, 128, 128, 64, 256, 5, 512, true},
    };
    constexpr int64_t heads = 16;
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::Message() << "dtype=" << test.dtype << ", headDim=" << test.headDim
                                        << ", kvLen=" << test.kvLen << ", lse=" << test.returnLse);
        const bool fp8 = test.dtype == ge::DT_FLOAT8_E4M3FN;
        const gert::Shape qShape({test.batch, heads, kUnionBlockShapeX, test.headDim});
        auto inputs = MakeUnionCase(test.dtype, test.headDim, heads, test.blockY, test.batch, test.kvLen / test.blockY);
        inputs[0] = MakeTensorDescription(qShape, test.dtype);
        inputs[1] = MakeTensorDescription(gert::Shape({test.batch, kN2, test.kvLen, test.headDim}), test.dtype);
        inputs[2] = inputs[1];
        // BNSD uses actual Q/KV lengths instead of cumulative lengths or a page table.
        inputs[11] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
        inputs[13] = MakeTensorDescription(gert::Shape({test.batch}), ge::DT_INT32);
        inputs[14] = inputs[13];
        inputs[15] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
        auto outputs = MakeOutputs(ge::DT_BF16, test.returnLse, test.headDim, heads);
        outputs[0] = MakeTensorDescription(qShape, ge::DT_BF16);
        if (test.returnLse) {
            outputs[1] = MakeTensorDescription(gert::Shape({test.batch, heads, kUnionBlockShapeX, 1}), ge::DT_FLOAT);
        }

        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx("GenericBlockSparseAttention", inputs, outputs,
                                    MakeAttrs(3, fp8 ? 5 : 0, 0, test.returnLse, 0.0f, -1, -1, 4, "BNSD", "BNSD", 0,
                                              false, {kUnionBlockShapeX, test.blockY}),
                                    &compileInfo, "Ascend960DT", 64, GbsaRegularA6::UB_CAPACITY_BYTES);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        EXPECT_EQ(info.blockNum, 64U);
        const uint64_t baseKey = fp8 ? 9260002010000023ULL : 9260002010022223ULL;
        EXPECT_EQ(info.tilingKey, baseKey + (test.returnLse ? kUnionLseKeyOffset : 0ULL));
        ASSERT_GE(info.tilingDataSize, 204U);
        EXPECT_EQ(ReadTilingU32(info, 176U), test.qTile);
        EXPECT_EQ(ReadTilingU32(info, 180U), test.kvTile);
        // QK keeps all eight tokens in L1 even when PV processes two halves.
        EXPECT_EQ(ReadTilingU32(info, 184U), heads * kUnionBlockShapeX);
        EXPECT_EQ(ReadTilingU32(info, 200U), test.qTile);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, arch92_regular_gqa_tile_boundaries)
{
    struct TileCase {
        ge::DataType dtype;
        int64_t group;
        int64_t dim;
        uint32_t qTile;
        uint32_t kvTile;
        uint32_t l1TileN;
    };
    constexpr TileCase cases[] = {
        {ge::DT_BF16, 16, 128, 16, 512, 256},    {ge::DT_FLOAT8_E4M3FN, 16, 128, 16, 512, 256},
        {ge::DT_FLOAT16, 17, 192, 32, 512, 128}, {ge::DT_BF16, 32, 256, 32, 512, 128},
        {ge::DT_BF16, 33, 128, 64, 256, 256},    {ge::DT_FLOAT16, 65, 256, 64, 256, 128},
    };
    constexpr int64_t kvHeads = 2;
    for (const auto& test : cases) {
        SCOPED_TRACE(test.group);
        const int64_t heads = test.group * kvHeads;
        const bool fp8 = test.dtype == ge::DT_FLOAT8_E4M3FN;
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara ctx("GenericBlockSparseAttention", MakeInputs(test.dtype, test.dim, heads, kvHeads),
                                    MakeOutputs(fp8 ? ge::DT_BF16 : test.dtype, false, test.dim, heads),
                                    MakeAttrs(1, fp8 ? 5 : 0, 0, 0), &compileInfo, "Ascend960DT", 64,
                                    GbsaRegularA6::UB_CAPACITY_BYTES);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        ASSERT_GE(info.tilingDataSize, 192U);
        EXPECT_EQ(ReadTilingU32(info, 176U), test.qTile);
        EXPECT_EQ(ReadTilingU32(info, 180U), test.kvTile);
        EXPECT_EQ(ReadTilingU32(info, 188U), test.l1TileN);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, arch92_regular_bf16_ub_capacity)
{
    GenericBlockSparseAttentionCompileInfo compileInfo;
    const auto inputs = MakeInputs(ge::DT_BF16);
    const auto outputs = MakeOutputs(ge::DT_BF16, false);
    const auto attrs = MakeAttrs(0, 0, 0, 0);
    const auto ub = GbsaRegularA6::MakeUbLayout(16, 512, kD, 256, kBlockSize, true);
    gert::TilingContextPara ctx("GenericBlockSparseAttention", inputs, outputs, attrs, &compileInfo, "Ascend960PR", 64,
                                ub.end);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(ctx, info));
    ASSERT_GE(info.tilingDataSize, 184U);
    EXPECT_EQ(ReadTilingU32(info, 176U), 16U);
    EXPECT_EQ(ReadTilingU32(info, 180U), 512U);

    gert::TilingContextPara smallUb("GenericBlockSparseAttention", inputs, outputs, attrs, &compileInfo, "Ascend960PR",
                                    64, ub.end - 1U);
    EXPECT_FALSE(ExecuteTiling(smallUb, info));
}

TEST_F(generic_block_sparse_attention_tiling_ut, arch92_step5_union_v2_layout)
{
    using namespace GbsaRegularA6;
    const auto baseline = MakeUbLayout(128, 64, 192, 128, 8, false, true);
    EXPECT_EQ(UnionMaskEnd(baseline), 305152U);
    EXPECT_EQ(baseline.loBuffers, 1U);
    const auto split = MakeUbLayout(64, 128, 192, 128, 8, false, true, true);
    EXPECT_EQ(split.loBuffers, 2U);
    EXPECT_EQ(split.descriptorBuffers, 2U);
    EXPECT_EQ(split.statsRows, 128U);
    EXPECT_EQ(split.lm - split.go, 128U * 192U * sizeof(float));
    EXPECT_EQ(UnionMaskEnd(split, true), 305408U);
    EXPECT_LE(UnionMaskEnd(split, true), 376U * 1024U);
}

TEST_F(generic_block_sparse_attention_tiling_ut, arch92_union_fp8_p_slots)
{
    using namespace GbsaRegularA6;
    for (uint32_t rows : {16U, 32U, 64U, 128U}) {
        const uint32_t kv = rows <= 32U ? 512U : (rows == 64U ? 256U : 128U);
        const uint32_t l1Kv = rows == 128U ? 128U : 256U;
        for (bool paged : {false, true}) {
            const auto ub = MakeUbLayout(rows, kv, 128U, l1Kv, 4U, paged, false, false, true);
            const uint32_t slot = (ub.lo - ub.p) / 2U;
            const uint32_t original = rows * kv * sizeof(uint16_t);
            const uint32_t padded = (rows < 64U ? 64U : rows) * (kv + 4U);
            const uint32_t expected = UNION_PADDED_P8 && padded > original ? padded : original;
            EXPECT_EQ(slot, expected);
            EXPECT_EQ(slot % 32U, 0U);
            EXPECT_LE(UnionMaskEnd(ub), UB_CAPACITY_BYTES);
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, arch92_d128_union_v2_capacity)
{
    using namespace GbsaRegularA6;
    constexpr uint32_t l1Bytes = 384U * 1024U;
    for (bool fp8 : {false, true}) {
        const bool enabled = fp8 ? ENABLE_D128_FP8_UNION_V2 : ENABLE_D128_BF16_UNION_V2;
        const auto ub = MakeUbLayout(64U, 256U, 128U, 256U, 128U, false, !fp8, true, fp8);
        const uint32_t bytes = UnionMaskEnd(ub, true);
        EXPECT_EQ(bytes, fp8 ? 337792U : 338304U);
        EXPECT_LE(bytes, 376U * 1024U);
        EXPECT_EQ(ub.loBuffers, 2U);
        EXPECT_EQ(ub.descriptorBuffers, 2U);
        EXPECT_EQ(SplitUnionKvTile(128, 128, fp8, bytes, l1Bytes), enabled ? 256U : 0U);
        EXPECT_EQ(SplitUnionKvTile(128, 128, fp8, bytes - 1U, l1Bytes), 0U);
        EXPECT_EQ(SplitUnionKvTile(128, 128, fp8, bytes, l1Bytes - 1U), 0U);
        EXPECT_EQ(SplitUnionKvTile(128, 64, fp8, UB_CAPACITY_BYTES, l1Bytes), 0U);
    }
    EXPECT_EQ(SplitUnionKvTile(192, 8, false, UB_CAPACITY_BYTES, l1Bytes), ENABLE_STEP5_UNION_V2 ? 128U : 0U);
    EXPECT_EQ(SplitUnionKvTile(192, 8, true, UB_CAPACITY_BYTES, l1Bytes), 0U);
    EXPECT_EQ(SplitUnionKvTile(256, 4, false, UB_CAPACITY_BYTES, l1Bytes), 0U);
}

namespace {
constexpr int64_t kInt8UnionGroups = 2;
constexpr int64_t kInt8UnionTopK = 16; // Large enough for regular FD.
constexpr int64_t kInt8UnionDim = 256;
constexpr int64_t kInt8UnionBlockY = 4;
constexpr int64_t kInt8UnionKvHeads = 2;

auto MakeInt8UnionPagedInputs(int64_t groupSize, int64_t dim = kInt8UnionDim, int64_t blockY = kInt8UnionBlockY)
{
    auto inputs = MakeInt8PagedInputs("PA_BNBD", dim, kInt8UnionKvHeads, groupSize);
    inputs[3] = MakeTensorDescription(gert::Shape({kInt8UnionKvHeads, kInt8UnionGroups, kInt8UnionTopK}), ge::DT_INT32);
    inputs[4] = MakeTensorDescription(gert::Shape({kInt8UnionKvHeads, kInt8UnionGroups}), ge::DT_INT32);
    inputs[6] = MakeTensorDescription(gert::Shape({kInt8UnionKvHeads, kInt8UnionGroups, kInt8UnionTopK * blockY}),
                                      ge::DT_INT32);
    return inputs;
}
} // namespace

TEST_F(generic_block_sparse_attention_tiling_ut, int8_union_layout_dispatch)
{
    struct LayoutCase {
        std::string q;
        std::string kv;
        uint64_t fp16Key;
    };
    const LayoutCase layouts[] = {
        {"TND", "TND", 9200002030000032ULL},      {"TND", "PA_BBND", 9200002071000032ULL},
        {"TND", "PA_BNBD", 9200002081000032ULL},  {"BNSD", "BNSD", 9200002010000033ULL},
        {"BNSD", "PA_BBND", 9200002071000033ULL}, {"BNSD", "PA_BNBD", 9200002081000033ULL},
        {"BSND", "BSND", 9200002020000034ULL},    {"BSND", "PA_BBND", 9200002071000034ULL},
        {"BSND", "PA_BNBD", 9200002081000034ULL},
    };
    constexpr int64_t heads = kN1 * kInt8UnionKvHeads;
    for (const auto& layout : layouts) {
        const bool tnd = layout.q == "TND";
        const bool bnsd = layout.q == "BNSD";
        auto inputs = MakeInt8PagedInputs(layout.kv, kD, kInt8UnionKvHeads);
        const auto qShape = tnd  ? gert::Shape({kT, heads, kD}) :
                            bnsd ? gert::Shape({kBatch, heads, kS1, kD}) :
                                   gert::Shape({kBatch, kS1, heads, kD});
        inputs[0] = MakeTensorDescription(qShape, ge::DT_INT8);
        inputs[3] = MakeTensorDescription({kInt8UnionKvHeads, 1, kInt8UnionTopK}, ge::DT_INT32);
        inputs[4] = MakeTensorDescription({kInt8UnionKvHeads, 1}, ge::DT_INT32);
        inputs[6] = MakeTensorDescription({kInt8UnionKvHeads, 1, kInt8UnionTopK * kInt8UnionBlockY}, ge::DT_INT32);
        if (!tnd) {
            inputs[7] = MakeTensorDescription(
                bnsd ? gert::Shape({kBatch, heads, kS1}) : gert::Shape({kBatch, kS1, heads}), ge::DT_FLOAT);
            inputs[11] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
            inputs[13] = MakeTensorDescription({kBatch}, ge::DT_INT32);
        }
        if (layout.kv == layout.q) {
            const auto kvShape = tnd  ? gert::Shape({kS2, kInt8UnionKvHeads, kD}) :
                                 bnsd ? gert::Shape({kBatch, kInt8UnionKvHeads, kS2, kD}) :
                                        gert::Shape({kBatch, kS2, kInt8UnionKvHeads, kD});
            inputs[1] = inputs[2] = MakeTensorDescription(kvShape, ge::DT_INT8);
            inputs[8] = MakeTensorDescription(
                tnd ? gert::Shape({kInt8UnionKvHeads, kS2}) : gert::Shape({kBatch, kInt8UnionKvHeads, kS2}),
                ge::DT_FLOAT);
            inputs[15] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
            if (tnd) {
                inputs[12] = inputs[11];
            }
        }
        for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
            for (bool lse : {false, true}) {
                SCOPED_TRACE(testing::Message()
                             << layout.q << "/" << layout.kv << " dtype=" << dtype << " LSE=" << lse);
                auto outputs = MakeOutputs(dtype, lse, kD, heads);
                outputs[0] = MakeTensorDescription(qShape, dtype);
                if (lse && !tnd) {
                    outputs[1] = MakeTensorDescription({kBatch, heads, kS1, 1}, ge::DT_FLOAT);
                }
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara context("GenericBlockSparseAttention", inputs, outputs,
                                                MakeAttrs(3, 7, 0, lse, 0.0f, -1, -1, 4, layout.q, layout.kv, 0, false,
                                                          {kUnionBlockShapeX, kInt8UnionBlockY}),
                                                &compileInfo, "Ascend910B", 40, 196608);
                const uint64_t expected =
                    layout.fp16Key + (dtype == ge::DT_BF16 ? 10ULL : 0ULL) + (lse ? kUnionLseKeyOffset : 0ULL);
                ExecuteTestCase(context, ge::GRAPH_SUCCESS, expected);
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_union_keys_and_workspace)
{
    constexpr size_t qTileOffset = 176U;
    constexpr size_t kvTileOffset = 180U;
    constexpr size_t fdEnabledOffset = 120U;
    for (int64_t blockY : {4, 8, 16, 32, 64, 128}) {
        SCOPED_TRACE(blockY);
        for (int64_t groupSize : {3, 16}) {
            const auto inputs = MakeInt8UnionPagedInputs(groupSize, kInt8UnionDim, blockY);
            const uint64_t rows = groupSize == 3 ? 32U : 128U;
            for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
                for (bool lse : {false, true}) {
                    SCOPED_TRACE(testing::Message() << "GQA=" << groupSize << " dtype=" << dtype << " LSE=" << lse);
                    GenericBlockSparseAttentionCompileInfo compileInfo;
                    gert::TilingContextPara context(
                        "GenericBlockSparseAttention", inputs,
                        MakeOutputs(dtype, lse, kInt8UnionDim, groupSize * kInt8UnionKvHeads),
                        MakeAttrs(3, 7, 0, lse, 0.0f, -1, -1, 4, "TND", "PA_BNBD", 0, false,
                                  {kUnionBlockShapeX, blockY}),
                        &compileInfo, "Ascend910B", 40, 196608);
                    TilingInfo info;
                    ASSERT_TRUE(ExecuteTiling(context, info));
                    const int64_t key = dtype == ge::DT_FLOAT16 ? 9200002081000032LL : 9200002081000042LL;
                    EXPECT_EQ(info.tilingKey, key + (lse ? kUnionLseKeyOffset : 0U));
                    EXPECT_EQ(ReadTilingU32(info, qTileOffset), rows);
                    EXPECT_EQ(ReadTilingU32(info, kvTileOffset), 512U);
                    EXPECT_EQ(ReadTilingU32(info, fdEnabledOffset), 0U);
                    const uint64_t stageRows = info.blockNum * 3U * rows;
                    EXPECT_EQ(ReadTilingU64(info, 48U), stageRows * 512U * sizeof(int32_t)); // S
                    EXPECT_EQ(ReadTilingU64(info, 56U), stageRows * 512U);                   // P
                    EXPECT_EQ(ReadTilingU64(info, 64U), stageRows * 256U * sizeof(int32_t)); // OTmp
                    EXPECT_EQ(ReadTilingU64(info, 72U), 0U);                                 // OUpdate
                }
            }
        }
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_union_rejects_incompatible_inputs)
{
    constexpr int64_t groupSize = 4;
    constexpr int64_t blockYs[] = {
        kInt8UnionBlockY, kInt8UnionBlockY, kInt8UnionBlockY, kInt8UnionBlockY, 2, kInt8UnionBlockY, 12, 256};
    for (size_t option = 0; option < std::size(blockYs); ++option) {
        SCOPED_TRACE(option);
        const int64_t dim = option == 3 ? 96 : kInt8UnionDim;
        const int64_t blockY = blockYs[option];
        auto inputs = MakeInt8UnionPagedInputs(groupSize, dim, blockY);
        if (option == 0) {
            inputs[6] = {{}, ge::DT_UNDEFINED, ge::FORMAT_ND};
        }
        GenericBlockSparseAttentionCompileInfo compileInfo;
        gert::TilingContextPara context("GenericBlockSparseAttention", inputs,
                                        MakeOutputs(ge::DT_FLOAT16, false, dim, groupSize * kInt8UnionKvHeads),
                                        MakeAttrs(3, 7, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BNBD", option == 1 ? 1 : 0,
                                                  option == 2, {option == 5 ? 1 : kUnionBlockShapeX, blockY}),
                                        &compileInfo, "Ascend910B", 40, 196608);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
}

TEST_F(generic_block_sparse_attention_tiling_ut, int8_union_shape_and_platform_support)
{
    constexpr int64_t groupSize = 4;
    for (int64_t dim : {128, 192, 256}) {
        for (int64_t blockY : {4, 8, 16, 32, 64, 128}) {
            SCOPED_TRACE(testing::Message() << "headDim=" << dim << " blockY=" << blockY);
            const auto inputs = MakeInt8UnionPagedInputs(groupSize, dim, blockY);
            for (const auto* soc : {"Ascend910B", "Ascend950"}) {
                SCOPED_TRACE(soc);
                GenericBlockSparseAttentionCompileInfo compileInfo;
                gert::TilingContextPara context(
                    "GenericBlockSparseAttention", inputs,
                    MakeOutputs(ge::DT_FLOAT16, false, dim, groupSize * kInt8UnionKvHeads),
                    MakeAttrs(3, 7, 0, 0, 0.0f, -1, -1, 4, "TND", "PA_BNBD", 0, false, {kUnionBlockShapeX, blockY}),
                    &compileInfo, soc, 40, 196608);
                TilingInfo info;
                EXPECT_EQ(ExecuteTiling(context, info), std::string(soc) == "Ascend910B");
            }
        }
    }
}
