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
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "register/tilingdata_base.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

namespace {
struct ExpQsliTilingPayloadView {
    uint32_t bSize = 0;
    uint32_t n2Size = 0;
    uint32_t gSize = 0;
    uint32_t s1Size = 0;
    uint32_t s2Size = 0;
    uint32_t sparseCount = 0;
    uint32_t usedCoreNum = 0;
    uint32_t blockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    uint32_t sparseMode = 0;
    uint32_t cmpRatio = 0;
    uint32_t returnValue = 0;
    int32_t maxSeqlenQ = 0;
    uint32_t keyStride0 = 0;
    uint32_t keyDequantScaleStride0 = 0;
    uint32_t quantMode = 0;
    uint32_t candidateMode = 0;
    uint32_t candidateTopkBlocks = 0;
    uint32_t candidateBlockSize = 0;
};
static_assert(sizeof(ExpQsliTilingPayloadView) == 76U, "Expected 76-byte QLIV2TilingDataConsumer payload");

struct ExpQSLITilingCaseParam {
    std::string soc = "Ascend910B";
    uint64_t coreNum = 64;
    uint64_t ubSize = 262144;
    std::vector<int64_t> qShape = {1, 8, 64, 128};
    std::vector<int64_t> kShape = {4, 16, 1, 128};
    std::vector<int64_t> wShape = {1, 8, 64};
    std::vector<int64_t> qScaleShape = {1, 8, 64};
    std::vector<int64_t> kScaleShape = {4, 16, 1};
    std::vector<int64_t> outShape = {1, 8, 1, 512};
    std::vector<int64_t> valuesShape = {0};
    std::vector<int64_t> cuSeqQ;
    std::vector<int64_t> cuSeqK;
    std::vector<int64_t> sequsedQ;
    std::vector<int64_t> sequsedK = {1};
    std::vector<int64_t> cmpResidual;
    std::vector<int64_t> blockTable = {1, 4};
    std::vector<int64_t> idxOffset;
    std::vector<int64_t> metadata = {1024};
    std::vector<int64_t> candIdxShape = {1, 8, 1, 2048};
    ge::DataType candIdxDtype = ge::DT_INT32;
    std::vector<int64_t> candBlkLenShape;
    std::string layoutQ = "BSND";
    std::string layoutK = "PA_BBND";
    int64_t topk = 512;
    int64_t quantMode = 2;
    int64_t maxSeqlenQ = -1;
    int64_t maskMode = 0;
    int64_t cmpRatio = 1;
    int64_t returnValue = 0;
    int64_t candBlockSize = 8;
};

gert::StorageShape ToStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    if (dims.empty()) {
        return shape;
    }
    shape.MutableOriginShape().SetDimNum(dims.size());
    shape.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.MutableOriginShape().SetDim(i, dims[i]);
        shape.MutableStorageShape().SetDim(i, dims[i]);
    }
    return shape;
}

gert::TilingContextPara::TensorDescription MakeDesc(const std::vector<int64_t>& dims, ge::DataType dtype)
{
    return gert::TilingContextPara::TensorDescription(ToStorageShape(dims), dtype, ge::FORMAT_ND);
}

gert::TilingContextPara BuildTilingPara(const ExpQSLITilingCaseParam& p, void* compileInfo)
{
    return gert::TilingContextPara(
        "QuantSparseLightningIndexer",
        {
            MakeDesc(p.qShape, ge::DT_INT8),
            MakeDesc(p.kShape, ge::DT_INT8),
            MakeDesc(p.wShape, ge::DT_FLOAT16),
            MakeDesc(p.qScaleShape, ge::DT_FLOAT16),
            MakeDesc(p.kScaleShape, ge::DT_FLOAT16),
            MakeDesc(p.cuSeqQ, ge::DT_INT32),
            MakeDesc(p.cuSeqK, ge::DT_INT32),
            MakeDesc(p.sequsedQ, ge::DT_INT32),
            MakeDesc(p.sequsedK, ge::DT_INT32),
            MakeDesc(p.cmpResidual, ge::DT_INT32),
            MakeDesc(p.blockTable, ge::DT_INT32),
            MakeDesc(p.idxOffset, ge::DT_INT32),
            MakeDesc(p.metadata, ge::DT_INT32),
            MakeDesc(p.candIdxShape, p.candIdxDtype),
            MakeDesc(p.candBlkLenShape, ge::DT_INT32),
        },
        {
            MakeDesc(p.outShape, ge::DT_INT32),
            MakeDesc(p.valuesShape, ge::DT_BF16),
        },
        {
            {"topk", Ops::Transformer::AnyValue::CreateFrom<int64_t>(p.topk)},
            {"quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(p.quantMode)},
            {"max_seqlen_q", Ops::Transformer::AnyValue::CreateFrom<int64_t>(p.maxSeqlenQ)},
            {"layout_q", Ops::Transformer::AnyValue::CreateFrom<std::string>(p.layoutQ)},
            {"layout_k", Ops::Transformer::AnyValue::CreateFrom<std::string>(p.layoutK)},
            {"mask_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(p.maskMode)},
            {"cmp_ratio", Ops::Transformer::AnyValue::CreateFrom<int64_t>(p.cmpRatio)},
            {"return_value", Ops::Transformer::AnyValue::CreateFrom<int64_t>(p.returnValue)},
            {"candidate_block_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(p.candBlockSize)},
        },
        compileInfo, p.soc, p.coreNum, p.ubSize);
}

TilingInfo RunValidTilingAndDecode(const ExpQSLITilingCaseParam& p, ExpQsliTilingPayloadView* payloadOut)
{
    struct ExpQSLICompileInfo {};
    ExpQSLICompileInfo compileInfo{};
    gert::TilingContextPara para = BuildTilingPara(p, &compileInfo);
    TilingInfo info;
    EXPECT_TRUE(ExecuteTiling(para, info));
    EXPECT_GE(info.tilingDataSize, sizeof(ExpQsliTilingPayloadView));
    EXPECT_GT(info.blockNum, 0U);
    // Match QuantSparseLightningIndexerTiling::DoTiling: single workspace entry covering at least
    // 1 AIC of MM1 (256*2048*4*2) + LD data (2*4*2*2048*4) + LD meta (2*4*16*8) = 4,326,400 B/AIC
    constexpr size_t kMm1WorkspacePerAic = 256ULL * 2048ULL * 4ULL * 2ULL;
    constexpr size_t kLdDataWorkspacePerAic = 2ULL * 4ULL * 2ULL * 2048ULL * 4ULL;
    constexpr size_t kLdMetaWorkspacePerAic = 2ULL * 4ULL * 16ULL * 8ULL;
    constexpr size_t kPerAicWorkspaceBytes = kMm1WorkspacePerAic + kLdDataWorkspacePerAic + kLdMetaWorkspacePerAic;
    EXPECT_EQ(info.workspaceSizes.size(), 1U);
    if (!info.workspaceSizes.empty()) {
        EXPECT_GE(info.workspaceSizes[0], kPerAicWorkspaceBytes * std::max<size_t>(1ULL, p.coreNum / 2ULL));
    }
    if (info.tilingData != nullptr && info.tilingDataSize >= sizeof(ExpQsliTilingPayloadView)) {
        std::memcpy(payloadOut, info.tilingData.get(), sizeof(ExpQsliTilingPayloadView));
        EXPECT_EQ(info.blockNum, payloadOut->usedCoreNum);
    }
    return info;
}

void ExpectTilingFailure(const ExpQSLITilingCaseParam& p)
{
    struct ExpQSLICompileInfo {};
    ExpQSLICompileInfo compileInfo{};
    gert::TilingContextPara para = BuildTilingPara(p, &compileInfo);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}
} // namespace

class ExpQuantSparseLightningIndexerTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ExpQuantSparseLightningIndexerTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ExpQuantSparseLightningIndexerTilingTest TearDown" << std::endl;
    }
};

TEST_F(ExpQuantSparseLightningIndexerTilingTest, Bsnd_Topk512_G64_Success)
{
    ExpQSLITilingCaseParam p;
    ExpQsliTilingPayloadView td{};
    TilingInfo info = RunValidTilingAndDecode(p, &td);
    EXPECT_EQ(td.bSize, 1U);
    EXPECT_EQ(td.n2Size, 0U); // validated as 1 on host; op_host leaves serialized field default 0
    EXPECT_EQ(td.gSize, 64U);
    EXPECT_EQ(td.s1Size, 8U);
    EXPECT_EQ(td.s2Size, 64U);
    EXPECT_EQ(td.sparseCount, 512U);
    EXPECT_EQ(td.blockSize, 16U);
    EXPECT_EQ(td.maxBlockNumPerBatch, 4U);
    EXPECT_EQ(td.quantMode, 2U);
    EXPECT_EQ(td.candidateMode, 2U);
    EXPECT_EQ(td.candidateTopkBlocks, 2048U);
    EXPECT_EQ(td.candidateBlockSize, 8U);
    EXPECT_EQ(td.maxSeqlenQ, -1);
    EXPECT_NE(info.tilingKey, 0U);
}

TEST_F(ExpQuantSparseLightningIndexerTilingTest, Bsnd_Topk1024_G32_Success)
{
    ExpQSLITilingCaseParam bsndBase;
    ExpQsliTilingPayloadView baseTd{};
    TilingInfo bsndBaseInfo = RunValidTilingAndDecode(bsndBase, &baseTd);

    ExpQSLITilingCaseParam p;
    p.qShape = {2, 8, 32, 128};
    p.wShape = {2, 8, 32};
    p.qScaleShape = {2, 8, 32};
    p.kShape = {8, 64, 1, 128};
    p.kScaleShape = {8, 64, 1};
    p.sequsedK = {2};
    p.blockTable = {2, 4};
    p.candIdxShape = {2, 8, 1, 2048};
    p.outShape = {2, 8, 1, 1024};
    p.topk = 1024;
    ExpQsliTilingPayloadView td{};
    TilingInfo info = RunValidTilingAndDecode(p, &td);
    EXPECT_EQ(td.bSize, 2U);
    EXPECT_EQ(td.n2Size, 0U); // validated as 1 on host; op_host leaves serialized field default 0
    EXPECT_EQ(td.gSize, 32U);
    EXPECT_EQ(td.s1Size, 8U);
    EXPECT_EQ(td.s2Size, 256U);
    EXPECT_EQ(td.sparseCount, 1024U);
    EXPECT_EQ(td.blockSize, 64U);
    EXPECT_EQ(td.maxBlockNumPerBatch, 4U);
    EXPECT_EQ(td.quantMode, 2U);
    EXPECT_EQ(td.candidateMode, 2U);
    EXPECT_EQ(td.candidateTopkBlocks, 2048U);
    EXPECT_EQ(td.candidateBlockSize, 8U);
    EXPECT_EQ(info.tilingKey, bsndBaseInfo.tilingKey);
}

TEST_F(ExpQuantSparseLightningIndexerTilingTest, Tnd_WithOutputOffset_Topk512_Success)
{
    ExpQSLITilingCaseParam bsndBase;
    ExpQsliTilingPayloadView baseTd{};
    TilingInfo bsndBaseInfo = RunValidTilingAndDecode(bsndBase, &baseTd);

    ExpQSLITilingCaseParam p;
    p.layoutQ = "TND";
    p.qShape = {16, 64, 128};
    p.wShape = {16, 64};
    p.qScaleShape = {16, 64};
    p.cuSeqQ = {2};
    p.sequsedK = {1};
    p.blockTable = {1, 4};
    p.idxOffset = {16, 1};
    p.candIdxShape = {16, 1, 2048};
    p.outShape = {16, 1, 512};
    p.maxSeqlenQ = 16;
    p.topk = 512;
    ExpQsliTilingPayloadView td{};
    TilingInfo info = RunValidTilingAndDecode(p, &td);
    EXPECT_EQ(td.bSize, 1U);
    EXPECT_EQ(td.n2Size, 0U); // validated as 1 on host; op_host leaves serialized field default 0
    EXPECT_EQ(td.gSize, 64U);
    EXPECT_EQ(td.s1Size, 16U);
    EXPECT_EQ(td.s2Size, 64U);
    EXPECT_EQ(td.sparseCount, 512U);
    EXPECT_EQ(td.blockSize, 16U);
    EXPECT_EQ(td.maxBlockNumPerBatch, 4U);
    EXPECT_EQ(td.quantMode, 2U);
    EXPECT_EQ(td.candidateMode, 2U);
    EXPECT_EQ(td.candidateTopkBlocks, 2048U);
    EXPECT_EQ(td.candidateBlockSize, 8U);
    EXPECT_EQ(td.maxSeqlenQ, 16);
    EXPECT_NE(info.tilingKey, bsndBaseInfo.tilingKey);
}

TEST_F(ExpQuantSparseLightningIndexerTilingTest, InvalidCandidateTopkDim_Failed)
{
    ExpQSLITilingCaseParam p;
    p.candIdxShape = {1, 8, 1, 1024};
    ExpectTilingFailure(p);
}

TEST_F(ExpQuantSparseLightningIndexerTilingTest, InvalidCandidateBlockSize_Failed)
{
    ExpQSLITilingCaseParam p;
    p.candBlockSize = 16;
    ExpectTilingFailure(p);
}
