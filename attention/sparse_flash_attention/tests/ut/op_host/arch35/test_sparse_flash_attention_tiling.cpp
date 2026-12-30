/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "securec.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "register/tilingdata_base.h"
#include "../../../../op_host/sparse_flash_attention_tiling.h"

using namespace std;

namespace {
template <typename Mutator>
size_t FindTilingDataFieldOffset(Mutator mutate)
{
    optiling::SparseFlashAttentionTilingDataMla schema;
    std::vector<uint8_t> before(schema.GetDataSize());
    std::vector<uint8_t> after(schema.GetDataSize());
    schema.SaveToBuffer(before.data(), before.size());
    mutate(schema);
    schema.SaveToBuffer(after.data(), after.size());
    size_t offset = 0;
    while (offset < before.size() && before[offset] == after[offset]) {
        ++offset;
    }
    return offset;
}

uint32_t ReadTilingUint32Field(const TilingInfo& info, size_t offset)
{
    uint32_t value = 0;
    EXPECT_GE(info.tilingDataSize, offset + sizeof(value));
    if (info.tilingDataSize < offset + sizeof(value)) {
        return value;
    }
    EXPECT_EQ(memcpy_s(&value, sizeof(value), info.tilingData.get() + offset, sizeof(value)), EOK);
    return value;
}

struct SparseFlashAttentionCompileInfoStub {};

gert::TilingContextPara MakeBase950TilingContext()
{
    static SparseFlashAttentionCompileInfoStub compileInfo;
    static int64_t actualSeqQ[] = {113};
    static int64_t actualSeqKv[] = {113};
    return gert::TilingContextPara("SparseFlashAttention",
                                   {{{{1, 128, 128, 512}, {1, 128, 128, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{1, 128, 1, 512}, {1, 128, 1, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{1, 128, 1, 512}, {1, 128, 1, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{1, 128, 1, 2048}, {1, 128, 1, 2048}}, ge::DT_INT32, ge::FORMAT_ND},
                                    {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                    {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, actualSeqQ},
                                    {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, actualSeqKv},
                                    {{{1, 128, 128, 64}, {1, 128, 128, 64}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{1, 128, 1, 64}, {1, 128, 1, 64}}, ge::DT_BF16, ge::FORMAT_ND}},
                                   {{{{1, 128, 128, 512}, {1, 128, 128, 512}}, ge::DT_BF16, ge::FORMAT_ND},
                                    {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                    {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.0416666666666667)},
                                    {"sparse_block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                    {"layout_query", Ops::Transformer::AnyValue::CreateFrom<std::string>("BSND")},
                                    {"layout_kv", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_BSND")},
                                    {"sparse_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
                                    {"pre_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(INT64_MAX)},
                                    {"next_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(INT64_MAX)},
                                    {"attention_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
                                    {"return_softmax_lse", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
                                   &compileInfo, "Ascend950", 56, 262144, 16384);
}
} // namespace

// DAV_3510 (Ascend950) tiling cases for SparseFlashAttention
class SparseFlashAttentionTilingArch35 : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SparseFlashAttentionTilingArch35 SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SparseFlashAttentionTilingArch35 TearDown" << std::endl;
    }
};

// BSND query and PA_BSND key layout with valid params, success on Ascend950
TEST_F(SparseFlashAttentionTilingArch35, SparseFlashAttention_950_tiling_0)
{
    struct SparseFlashAttentionCompileInfo {
    } compileInfo;
    int64_t actual_seq_qlist[] = {113};
    int64_t actual_seq_kvlist[] = {113};
    gert::TilingContextPara tilingContextPara(
        "SparseFlashAttention",
        {
            {{{1, 128, 128, 512}, {1, 128, 128, 512}}, ge::DT_BF16, ge::FORMAT_ND}, // query            input0
            {{{1, 128, 1, 512}, {1, 128, 1, 512}}, ge::DT_BF16, ge::FORMAT_ND},     // key              input1
            {{{1, 128, 1, 512}, {1, 128, 1, 512}}, ge::DT_BF16, ge::FORMAT_ND},     // value            input2
            {{{1, 128, 1, 2048}, {1, 128, 1, 2048}}, ge::DT_INT32, ge::FORMAT_ND},  // sparse_indices   input3
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND},                        // block_table      input4
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, actual_seq_qlist},      // actual_seq_lengths_query
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, actual_seq_kvlist},     // actual_seq_lengths_kv
            {{{1, 128, 128, 64}, {1, 128, 128, 64}}, ge::DT_BF16, ge::FORMAT_ND},   // query_rope       input5
            {{{1, 128, 1, 64}, {1, 128, 1, 64}}, ge::DT_BF16, ge::FORMAT_ND}        // key_rope         input6
        },
        {
            {{{1, 128, 128, 512}, {1, 128, 128, 512}}, ge::DT_BF16, ge::FORMAT_ND}, // attention_out
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},                              // softmax_max
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND}                               // softmax_sum
        },
        {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.0416666666666667)},
         {"sparse_block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"layout_query", Ops::Transformer::AnyValue::CreateFrom<std::string>("BSND")},
         {"layout_kv", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_BSND")},
         {"sparse_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
         {"pre_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(INT64_MAX)},
         {"next_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(INT64_MAX)},
         {"attention_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
         {"return_softmax_lse", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &compileInfo, "Ascend950", 56, 262144, 16384);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, UINT64_MAX);

    // key/key_rope may use independent physical page pitches on Ascend950.
    auto padded = tilingContextPara;
    padded.inputTensorDesc_[1].stride_ = gert::Stride({128 * 512, 512, 512, 1});
    padded.inputTensorDesc_[2].stride_ = gert::Stride({128 * 512, 512, 512, 1});
    padded.inputTensorDesc_[8].stride_ = gert::Stride({160 * 64, 64, 64, 1});
    for (auto index : {1, 2, 8}) {
        padded.inputTensorDesc_[index].hasStride_ = true;
    }
    ExecuteTestCase(padded, ge::GRAPH_SUCCESS, UINT64_MAX);

    optiling::SparseFlashAttentionTilingDataMla schema;
    std::vector<uint8_t> before(schema.GetDataSize());
    std::vector<uint8_t> after(schema.GetDataSize());
    schema.baseParams.set_keyRopeStride0(0);
    schema.SaveToBuffer(before.data(), before.size());
    schema.baseParams.set_keyRopeStride0(0x01010101);
    schema.SaveToBuffer(after.data(), after.size());
    size_t strideOffset = 0;
    while (strideOffset < before.size() && before[strideOffset] == after[strideOffset]) {
        ++strideOffset;
    }
    ASSERT_LT(strideOffset + sizeof(uint32_t), before.size());
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(padded, result));
    ASSERT_GE(result.tilingDataSize, strideOffset + sizeof(uint32_t));
    uint32_t actualKeyRopeStride = 0;
    ASSERT_EQ(memcpy_s(&actualKeyRopeStride, sizeof(actualKeyRopeStride), result.tilingData.get() + strideOffset,
                       sizeof(actualKeyRopeStride)),
              EOK);
    EXPECT_EQ(actualKeyRopeStride, 160U);

    constexpr int64_t bigPitch = (static_cast<int64_t>(1) << 32) + 128;
    auto paddedOverU32Rope = padded;
    paddedOverU32Rope.inputTensorDesc_[8].stride_ = gert::Stride({bigPitch * 64, 64, 64, 1});
    ExecuteTestCase(paddedOverU32Rope, ge::GRAPH_FAILED);

    auto paddedOverU32Key = padded;
    paddedOverU32Key.inputTensorDesc_[1].stride_ = gert::Stride({bigPitch * 512, 512, 512, 1});
    paddedOverU32Key.inputTensorDesc_[2].stride_ = gert::Stride({bigPitch * 512, 512, 512, 1});
    ExecuteTestCase(paddedOverU32Key, ge::GRAPH_FAILED);
}

// layout_kv is invalid
TEST_F(SparseFlashAttentionTilingArch35, SparseFlashAttention_950_tiling_1)
{
    struct SparseFlashAttentionCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SparseFlashAttention",
        {{{{1, 128, 128, 512}, {1, 128, 128, 512}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{1, 128, 1, 512}, {1, 128, 1, 512}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{1, 128, 1, 512}, {1, 128, 1, 512}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{1, 128, 1, 2048}, {1, 128, 1, 2048}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{1, 128, 128, 64}, {1, 128, 128, 64}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{1, 128, 1, 64}, {1, 128, 1, 64}}, ge::DT_BF16, ge::FORMAT_ND}},
        {{{{1, 128, 128, 512}, {1, 128, 128, 512}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.0416666666666667)},
         {"sparse_block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"layout_query", Ops::Transformer::AnyValue::CreateFrom<std::string>("BSND")},
         {"layout_kv", Ops::Transformer::AnyValue::CreateFrom<std::string>("INVALID")},
         {"sparse_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
         {"pre_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(INT64_MAX)},
         {"next_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(INT64_MAX)},
         {"attention_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
         {"return_softmax_lse", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
        &compileInfo, "Ascend950", 56, 262144, 16384);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// return_softmax_lse is true while layout_kv is PA_BSND, supported on Ascend950 only
TEST_F(SparseFlashAttentionTilingArch35, SparseFlashAttention_950_tiling_2)
{
    struct SparseFlashAttentionCompileInfo {
    } compileInfo;
    int64_t actual_seq_qlist[] = {113};
    int64_t actual_seq_kvlist[] = {113};
    gert::TilingContextPara tilingContextPara(
        "SparseFlashAttention",
        {
            {{{1, 128, 128, 512}, {1, 128, 128, 512}}, ge::DT_BF16, ge::FORMAT_ND}, // query            input0
            {{{1, 128, 1, 512}, {1, 128, 1, 512}}, ge::DT_BF16, ge::FORMAT_ND},     // key              input1
            {{{1, 128, 1, 512}, {1, 128, 1, 512}}, ge::DT_BF16, ge::FORMAT_ND},     // value            input2
            {{{1, 128, 1, 2048}, {1, 128, 1, 2048}}, ge::DT_INT32, ge::FORMAT_ND},  // sparse_indices   input3
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND},                        // block_table      input4
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, actual_seq_qlist},      // actual_seq_lengths_query
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, actual_seq_kvlist},     // actual_seq_lengths_kv
            {{{1, 128, 128, 64}, {1, 128, 128, 64}}, ge::DT_BF16, ge::FORMAT_ND},   // query_rope       input5
            {{{1, 128, 1, 64}, {1, 128, 1, 64}}, ge::DT_BF16, ge::FORMAT_ND}        // key_rope         input6
        },
        {
            {{{1, 128, 128, 512}, {1, 128, 128, 512}}, ge::DT_BF16, ge::FORMAT_ND}, // attention_out
            {{{1, 1, 128, 128}, {1, 1, 128, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},    // softmax_max
            {{{1, 1, 128, 128}, {1, 1, 128, 128}}, ge::DT_FLOAT, ge::FORMAT_ND}     // softmax_sum
        },
        {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.0416666666666667)},
         {"sparse_block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
         {"layout_query", Ops::Transformer::AnyValue::CreateFrom<std::string>("BSND")},
         {"layout_kv", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_BSND")},
         {"sparse_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
         {"pre_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(INT64_MAX)},
         {"next_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(INT64_MAX)},
         {"attention_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
         {"return_softmax_lse", Ops::Transformer::AnyValue::CreateFrom<bool>(true)}},
        &compileInfo, "Ascend950", 56, 262144, 16384);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, UINT64_MAX);
}

TEST_F(SparseFlashAttentionTilingArch35, SparseFlashAttention_950_tiling_rejects_scalar_and_empty_indices)
{
    const auto base = MakeBase950TilingContext();
    ExecuteTestCase(base, ge::GRAPH_SUCCESS, UINT64_MAX);

    const std::vector<gert::Shape> invalidShapes = {{}, {1, 128, 1, 0}, {0, 128, 1, 2048}, {1, 128, 0, 2048}};
    for (const auto& shape : invalidShapes) {
        auto params = base;
        auto& indicesShape = params.inputTensorDesc_[3].shape_;
        indicesShape.MutableOriginShape() = shape;
        indicesShape.MutableStorageShape() = shape;
        ExecuteTestCase(params, ge::GRAPH_FAILED);
    }
}

// A5/A6 parser caches key and key_rope page pitches independently.
TEST_F(SparseFlashAttentionTilingArch35, SparseFlashAttention_950_tiling_cache_page_pitch_variants)
{
    const gert::TilingContextPara base = MakeBase950TilingContext();
    optiling::SparseFlashAttentionTilingDataMla schema;
    const size_t keyStrideOffset =
        FindTilingDataFieldOffset([](auto& data) { data.baseParams.set_keyStride0(0x01010101); });
    const size_t keyRopeStrideOffset =
        FindTilingDataFieldOffset([](auto& data) { data.baseParams.set_keyRopeStride0(0x01010101); });
    ASSERT_LT(keyStrideOffset, schema.GetDataSize());
    ASSERT_LT(keyRopeStrideOffset, schema.GetDataSize());
    ASSERT_NE(keyStrideOffset, keyRopeStrideOffset);

    auto expectPagePitch = [&](const char* label, const gert::TilingContextPara& params, uint32_t expectedKey,
                               uint32_t expectedRope) {
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(params, info)) << label;
        EXPECT_EQ(ReadTilingUint32Field(info, keyStrideOffset), expectedKey) << label;
        EXPECT_EQ(ReadTilingUint32Field(info, keyRopeStrideOffset), expectedRope) << label;
    };

    expectPagePitch("default pitches", base, 128U, 128U);

    auto keyOnlyPadded = base;
    keyOnlyPadded.inputTensorDesc_[1].stride_ = gert::Stride({160 * 512, 512, 512, 1});
    keyOnlyPadded.inputTensorDesc_[1].hasStride_ = true;
    expectPagePitch("key only padded", keyOnlyPadded, 160U, 128U);

    auto ropeOnlyPadded = base;
    ropeOnlyPadded.inputTensorDesc_[8].stride_ = gert::Stride({160 * 64, 64, 64, 1});
    ropeOnlyPadded.inputTensorDesc_[8].hasStride_ = true;
    expectPagePitch("rope only padded", ropeOnlyPadded, 128U, 160U);

    auto independent = base;
    independent.inputTensorDesc_[1].stride_ = gert::Stride({160 * 512, 512, 512, 1});
    independent.inputTensorDesc_[2].stride_ = gert::Stride({160 * 512, 512, 512, 1});
    independent.inputTensorDesc_[8].stride_ = gert::Stride({161 * 64, 64, 64, 1});
    for (auto index : {1, 2, 8}) {
        independent.inputTensorDesc_[index].hasStride_ = true;
    }
    expectPagePitch("independent key and rope pitches", independent, 160U, 161U);

    auto valueIgnored = independent;
    valueIgnored.inputTensorDesc_[2].stride_ = gert::Stride({127 * 512, 1024, 512, 1});
    expectPagePitch("A5/A6 skips value stride validation", valueIgnored, 160U, 161U);

    auto noRope = independent;
    noRope.inputTensorDesc_[7] = {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND};
    noRope.inputTensorDesc_[8] = {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND};
    expectPagePitch("key padded without rope", noRope, 160U, 0U);

    auto maxUint32Pitch = base;
    maxUint32Pitch.inputTensorDesc_[8].stride_ = gert::Stride({0xffffffffLL * 64, 64, 64, 1});
    maxUint32Pitch.inputTensorDesc_[8].hasStride_ = true;
    expectPagePitch("uint32 max rope pitch", maxUint32Pitch, 128U, 0xffffffffU);

    auto nonPageAttention = base;
    nonPageAttention.attrs_[3].attr_ = Ops::Transformer::AnyValue::CreateFrom<std::string>("BSND");
    nonPageAttention.inputTensorDesc_[4] = {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND};
    nonPageAttention.inputTensorDesc_[1].stride_ = gert::Stride({128 * 512, 512, 512, 1});
    nonPageAttention.inputTensorDesc_[1].hasStride_ = true;
    nonPageAttention.inputTensorDesc_[8].stride_ = gert::Stride({128 * 64, 64, 64, 1});
    nonPageAttention.inputTensorDesc_[8].hasStride_ = true;
    expectPagePitch("non-PA clears page pitches", nonPageAttention, 0U, 0U);
}

// A5/A6 cache stride validation rejects malformed key/key_rope tensors.
TEST_F(SparseFlashAttentionTilingArch35, SparseFlashAttention_950_tiling_invalid_cache_strides)
{
    const gert::TilingContextPara base = MakeBase950TilingContext();
    auto expectFail = [&](const char* label, const gert::TilingContextPara& params) {
        TilingInfo info;
        EXPECT_FALSE(ExecuteTiling(params, info)) << label;
    };

    auto badRopeStride = base;
    badRopeStride.inputTensorDesc_[8].stride_ = gert::Stride({160 * 64 + 1, 64, 64, 1});
    badRopeStride.inputTensorDesc_[8].hasStride_ = true;
    expectFail("rope stride not a multiple of token elements", badRopeStride);

    auto badKeyStride = base;
    badKeyStride.inputTensorDesc_[1].stride_ = gert::Stride({160 * 512 + 1, 512, 512, 1});
    badKeyStride.inputTensorDesc_[1].hasStride_ = true;
    expectFail("key stride not a multiple of token elements", badKeyStride);

    auto overlapRope = base;
    overlapRope.inputTensorDesc_[8].stride_ = gert::Stride({127 * 64, 64, 64, 1});
    overlapRope.inputTensorDesc_[8].hasStride_ = true;
    expectFail("rope pitch smaller than block size", overlapRope);

    auto overlapKey = base;
    overlapKey.inputTensorDesc_[1].stride_ = gert::Stride({127 * 512, 512, 512, 1});
    overlapKey.inputTensorDesc_[1].hasStride_ = true;
    expectFail("key pitch smaller than block size", overlapKey);

    auto badRopeInner = base;
    badRopeInner.inputTensorDesc_[8].stride_ = gert::Stride({160 * 64, 128, 64, 1});
    badRopeInner.inputTensorDesc_[8].hasStride_ = true;
    expectFail("rope inner axis non-contiguous", badRopeInner);

    auto badKeyInner = base;
    badKeyInner.inputTensorDesc_[1].stride_ = gert::Stride({160 * 512, 1024, 512, 1});
    badKeyInner.inputTensorDesc_[1].hasStride_ = true;
    expectFail("key inner axis non-contiguous", badKeyInner);

    auto zeroRopeStride = base;
    zeroRopeStride.inputTensorDesc_[8].stride_ = gert::Stride({0, 64, 64, 1});
    zeroRopeStride.inputTensorDesc_[8].hasStride_ = true;
    expectFail("rope axis0 zero stride", zeroRopeStride);

    auto zeroKeyInnerStride = base;
    zeroKeyInnerStride.inputTensorDesc_[1].stride_ = gert::Stride({160 * 512, 0, 512, 1});
    zeroKeyInnerStride.inputTensorDesc_[1].hasStride_ = true;
    expectFail("key axis1 zero stride", zeroKeyInnerStride);

    auto badRopeStrideRank = base;
    badRopeStrideRank.inputTensorDesc_[8].stride_ = gert::Stride({160 * 64, 64, 1});
    badRopeStrideRank.inputTensorDesc_[8].hasStride_ = true;
    expectFail("rope stride rank differs from shape rank", badRopeStrideRank);

    auto badRopeShape = base;
    badRopeShape.inputTensorDesc_[8].shape_ = gert::StorageShape{{1, 128, 64}, {1, 128, 64}};
    expectFail("rope rank invalid in PA_BSND", badRopeShape);

    auto negativeKeyDim = base;
    negativeKeyDim.inputTensorDesc_[1].shape_ = gert::StorageShape{{1, 128, 1, -512}, {1, 128, 1, -512}};
    expectFail("negative key dimension", negativeKeyDim);

    auto zeroPageDim = base;
    zeroPageDim.inputTensorDesc_[1].shape_ = gert::StorageShape{{0, 128, 1, 512}, {0, 128, 1, 512}};
    expectFail("zero PA page dimension", zeroPageDim);

    auto hugeStorageSpan = base;
    hugeStorageSpan.inputTensorDesc_[8].shape_ =
        gert::StorageShape{{1000000000000000LL, 128, 1, 64}, {1000000000000000LL, 128, 1, 64}};
    hugeStorageSpan.inputTensorDesc_[8].stride_ = gert::Stride({160 * 64, 64, 64, 1});
    hugeStorageSpan.inputTensorDesc_[8].hasStride_ = true;
    expectFail("PA storage span overflow", hugeStorageSpan);

    auto denseOverflow = base;
    denseOverflow.inputTensorDesc_[1].shape_ =
        gert::StorageShape{{1, 128, 1 << 30, 1 << 30}, {1, 128, 1 << 30, 1 << 30}};
    expectFail("stride dense multiplication overflow", denseOverflow);

    auto zeroRowElements = base;
    zeroRowElements.inputTensorDesc_[1].shape_ = gert::StorageShape{{1, 1, 1, 0}, {1, 1, 1, 0}};
    zeroRowElements.inputTensorDesc_[1].stride_ = gert::Stride({1, 1, 1, 1});
    zeroRowElements.inputTensorDesc_[1].hasStride_ = true;
    expectFail("zero token elements per page", zeroRowElements);
}

// Ascend950 and Ascend960 require an even number of AIC cores when N1 > 64.
TEST_F(SparseFlashAttentionTilingArch35, SparseFlashAttention_950_960_tiling_aic_pairing)
{
    struct SparseFlashAttentionCompileInfo {
    } compileInfo;
    int32_t actual_seq_qlist[] = {113};
    int32_t actual_seq_kvlist[] = {113};
    struct AicPairingCase {
        const char* socVersion;
        int64_t n1;
        uint32_t aicNum;
        uint32_t aivNum;
        ge::graphStatus expected;
    };
    const AicPairingCase cases[] = {
        {"Ascend950", 65, 27, 54, ge::GRAPH_FAILED},    {"Ascend950", 64, 27, 54, ge::GRAPH_SUCCESS},
        {"Ascend950", 65, 28, 56, ge::GRAPH_SUCCESS},   {"Ascend960DT", 65, 27, 27, ge::GRAPH_FAILED},
        {"Ascend960DT", 64, 27, 27, ge::GRAPH_SUCCESS}, {"Ascend960DT", 65, 28, 28, ge::GRAPH_SUCCESS},
    };
    for (const auto& [socVersion, n1, aicNum, aivNum, expected] : cases) {
        SCOPED_TRACE(testing::Message() << socVersion << " N1=" << n1 << " AIC=" << aicNum);
        std::string socInfo = R"({"hardware_info":{"L2_SIZE":33554432,"cube_core_cnt":)" + std::to_string(aicNum) +
                              R"(,"vector_core_cnt":)" + std::to_string(aivNum) + "}}";
        gert::TilingContextPara tilingContextPara(
            "SparseFlashAttention",
            {
                {{{1, 128, n1, 512}, {1, 128, n1, 512}}, ge::DT_BF16, ge::FORMAT_ND},  // query            input0
                {{{1, 128, 1, 512}, {1, 128, 1, 512}}, ge::DT_BF16, ge::FORMAT_ND},    // key              input1
                {{{1, 128, 1, 512}, {1, 128, 1, 512}}, ge::DT_BF16, ge::FORMAT_ND},    // value            input2
                {{{1, 128, 1, 2048}, {1, 128, 1, 2048}}, ge::DT_INT32, ge::FORMAT_ND}, // sparse_indices   input3
                {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND},                       // block_table      input4
                {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, actual_seq_qlist},     // actual_seq_lengths_query
                {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, actual_seq_kvlist},    // actual_seq_lengths_kv
                {{{1, 128, n1, 64}, {1, 128, n1, 64}}, ge::DT_BF16, ge::FORMAT_ND},    // query_rope       input5
                {{{1, 128, 1, 64}, {1, 128, 1, 64}}, ge::DT_BF16, ge::FORMAT_ND}       // key_rope         input6
            },
            {
                {{{1, 128, n1, 512}, {1, 128, n1, 512}}, ge::DT_BF16, ge::FORMAT_ND}, // attention_out
                {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},                            // softmax_max
                {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND}                             // softmax_sum
            },
            {{"scale_value", Ops::Transformer::AnyValue::CreateFrom<float>(0.0416666666666667)},
             {"sparse_block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
             {"layout_query", Ops::Transformer::AnyValue::CreateFrom<std::string>("BSND")},
             {"layout_kv", Ops::Transformer::AnyValue::CreateFrom<std::string>("PA_BSND")},
             {"sparse_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
             {"pre_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(INT64_MAX)},
             {"next_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(INT64_MAX)},
             {"attention_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(2)},
             {"return_softmax_lse", Ops::Transformer::AnyValue::CreateFrom<bool>(false)}},
            &compileInfo, socVersion, aivNum, 262144, 16384, socInfo);
        ExecuteTestCase(tilingContextPara, expected, UINT64_MAX);
    }
}

// Tiling data classes are registered for the op
TEST_F(SparseFlashAttentionTilingArch35, SparseFlashAttention_tiling_data_class_registered)
{
    auto& factory = optiling::CTilingDataClassFactory::GetInstance();
    EXPECT_NE(factory.CreateTilingDataInstance("SparseFlashAttention"), nullptr);
    EXPECT_NE(factory.CreateTilingDataInstance("SparseFlashAttentionBaseParamsMlaOp"), nullptr);
    EXPECT_NE(factory.CreateTilingDataInstance("SparseFlashAttentionSingleCoreParamsMlaOp"), nullptr);
    EXPECT_NE(factory.CreateTilingDataInstance("SparseFlashAttentionSingleCoreTensorSizeMlaOp"), nullptr);
    EXPECT_NE(factory.CreateTilingDataInstance("SparseFlashAttentionSplitKVParamsMlaOp"), nullptr);
    EXPECT_NE(factory.CreateTilingDataInstance("SparseFlashAttentionInnerSplitParamsOp"), nullptr);
}
