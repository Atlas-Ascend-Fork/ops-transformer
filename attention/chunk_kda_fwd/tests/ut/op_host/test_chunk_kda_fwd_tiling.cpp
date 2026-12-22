/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "securec.h"

#include "../../../op_host/chunk_kda_fwd_tiling.h"
#include "../../../op_kernel/chunk_kda_fwd_tiling_key.h"
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

namespace {

using TensorDesc = gert::TilingContextPara::TensorDescription;
using OpAttr = gert::TilingContextPara::OpAttr;

constexpr uint64_t kAlignment = 512ULL;
constexpr uint64_t kArch22PrepareGroupBytes = 4ULL * 0x26000ULL;
constexpr uint64_t kTilingBufSize = 4096ULL;
constexpr uint32_t kA5CubeCores = 36U;
constexpr uint32_t kA5VectorCores = 72U;
constexpr int64_t kBatchTwo = 2;
constexpr int64_t kBatchOver1024 = 1025;
constexpr int64_t kCuSeqlensOver1024Len = kBatchOver1024 + 1;
constexpr int64_t kSeqLen16 = 16;
constexpr int64_t kSeqLen64 = 64;
constexpr int64_t kSeqLen128 = 128;
constexpr int64_t kSeqLen130 = 130;
constexpr int64_t kSeqLen192 = 192;
constexpr int64_t kHeads2 = 2;
constexpr int64_t kHeads3Invalid = 3;
constexpr int64_t kHeads4 = 4;
constexpr int64_t kHeads8 = 8;
constexpr int64_t kHeads128 = 128;
constexpr int64_t kHeadsOverMax = 132;
constexpr int64_t kDim16 = 16;
constexpr int64_t kDim24Unaligned = 24;
constexpr int64_t kDim64 = 64;
constexpr int64_t kDim128 = 128;
constexpr int64_t kDim144OverMax = 144;
constexpr int64_t kChunk32Invalid = 32;
constexpr int64_t kChunk64 = 64;
constexpr int64_t kChunk128 = 128;
constexpr double kDefaultScale = 0.125;
constexpr int64_t kRequiredAttrPrefixCount = 5;
constexpr int64_t kOverflowBatchShift = 24;
constexpr int64_t kOverflowChunksPerBatch = 16;

std::string MakeSocInfo(uint32_t cubeCores, uint32_t vectorCores, uint32_t ubSize = 196608U, uint32_t l1Size = 524288U,
                        uint32_t l0ASize = 65536U, uint32_t l0BSize = 65536U, uint32_t l0CSize = 131072U)
{
    return std::string(
               R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": true, )"
               R"("Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, )"
               R"("Intrinsic_data_move_out2l1_nd2nz": true, "UB_SIZE": )") +
           std::to_string(ubSize) + R"(, "L2_SIZE": 33554432, "L1_SIZE": )" + std::to_string(l1Size) +
           R"(, "L0A_SIZE": )" + std::to_string(l0ASize) + R"(, "L0B_SIZE": )" + std::to_string(l0BSize) +
           R"(, "L0C_SIZE": )" + std::to_string(l0CSize) + R"(, "CORE_NUM": )" + std::to_string(cubeCores) +
           R"(, "cube_core_cnt": )" + std::to_string(cubeCores) + R"(, "vector_core_cnt": )" +
           std::to_string(vectorCores) + R"(}})";
}

int64_t DoubleToAttrBits(double value)
{
    int64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "double and int64_t must have equal size");
    const errno_t ret = memcpy_s(&bits, sizeof(bits), &value, sizeof(value));
    EXPECT_EQ(ret, EOK);
    return bits;
}

gert::StorageShape MakeShape(std::initializer_list<int64_t> dims)
{
    return gert::StorageShape(dims, dims);
}

TensorDesc EmptyOptional(ge::DataType dtype = ge::DT_FLOAT)
{
    return TensorDesc({{}, {}}, dtype, ge::FORMAT_ND);
}

struct CaseSpec {
    std::string socVersion = "Ascend910B";
    uint32_t cubeCores = 24;
    uint32_t vectorCores = 48;
    uint32_t ubSize = 0; // 0 = auto from socVersion
    uint32_t l1Size = 524288U;
    uint32_t l0ASize = 65536U;
    uint32_t l0BSize = 65536U;
    uint32_t l0CSize = 0; // 0 = auto from socVersion
    std::string layout = "BSND";
    int64_t batch = 2;
    int64_t seqLen = 128;
    int64_t qHeads = 4;
    int64_t vHeads = 8;
    int64_t kDim = 64;
    int64_t vDim = 64;
    ge::DataType qkvDtype = ge::DT_BF16;
    ge::DataType gateDtype = ge::DT_FLOAT;
    ge::DataType betaDtype = ge::DT_FLOAT;
    double scale = 0.125;
    int64_t chunkSize = 64;
    bool safeGate = false;
    float lowerBound = -5.0F;
    bool useGateInKernel = false;
    bool hasALog = false;
    bool hasDtBias = false;
    bool hasInitialState = false;
    bool enableOptionalOutputs = true;
    bool omitOptionalOutputs = false;
    bool mismatchKShape = false;
    bool mismatchVSeqLen = false;
    bool mismatchVBatch = false;
    bool badRank = false;
    bool badKRank = false;
    bool badVRank = false;
    bool cuSeqlensRank2 = false;
    bool cuSeqlensNullData = false;
    bool chunkIndicesNullData = false;
    int64_t attrCount = 7;
    std::vector<int64_t> cuSeqlens;
    std::vector<int64_t> chunkIndices;
};

gert::StorageShape MakeQkvShape(const CaseSpec& spec, bool rank3, bool seqMajor, int64_t heads, int64_t dim,
                                int64_t seqOverride = -1)
{
    const int64_t seq = seqOverride > 0 ? seqOverride : spec.seqLen;
    if (spec.badRank) {
        return MakeShape({spec.batch, seq, heads, dim, 1});
    }
    if (rank3) {
        return seqMajor ? MakeShape({seq, heads, dim}) : MakeShape({heads, seq, dim});
    }
    return seqMajor ? MakeShape({spec.batch, seq, heads, dim}) : MakeShape({spec.batch, heads, seq, dim});
}

TensorDesc BuildVarLenDesc(std::vector<int64_t>& data, bool nullData, bool rank2)
{
    if (nullData) {
        return TensorDesc(MakeShape({2}), ge::DT_INT64, ge::FORMAT_ND);
    }
    if (data.empty()) {
        return EmptyOptional(ge::DT_INT64);
    }
    const auto count = static_cast<int64_t>(data.size());
    const gert::StorageShape shape = rank2 ? MakeShape({1, count}) : MakeShape({count});
    return TensorDesc(shape, ge::DT_INT64, ge::FORMAT_ND, true, data.data());
}

std::vector<TensorDesc> BuildOutputDescs(const CaseSpec& spec, const gert::StorageShape& vShape)
{
    const gert::StorageShape dummyShape = MakeShape({1});
    const int64_t numChunks = (spec.seqLen + spec.chunkSize - 1) / spec.chunkSize;
    auto makeOptOut = [&](const gert::StorageShape& shape, ge::DataType dtype) -> TensorDesc {
        if (spec.omitOptionalOutputs) {
            return EmptyOptional(dtype);
        }
        return TensorDesc(spec.enableOptionalOutputs ? shape : dummyShape, dtype, ge::FORMAT_ND);
    };
    return {
        TensorDesc(vShape, spec.qkvDtype, ge::FORMAT_ND),
        makeOptOut(MakeShape({spec.batch, spec.vHeads, spec.kDim, spec.vDim}), ge::DT_FLOAT),
        makeOptOut(MakeShape({spec.batch, spec.vHeads, spec.seqLen, spec.kDim}), ge::DT_FLOAT),
        TensorDesc(MakeShape({spec.batch, spec.vHeads, spec.seqLen, spec.chunkSize}), spec.qkvDtype, ge::FORMAT_ND),
        TensorDesc(MakeShape({spec.batch, spec.vHeads, spec.seqLen, spec.chunkSize}), spec.qkvDtype, ge::FORMAT_ND),
        makeOptOut(MakeShape({spec.batch, spec.vHeads, spec.seqLen, spec.kDim}), spec.qkvDtype),
        makeOptOut(MakeShape({spec.batch, spec.vHeads, spec.seqLen, spec.vDim}), spec.qkvDtype),
        makeOptOut(MakeShape({spec.batch, spec.vHeads, spec.seqLen, spec.kDim}), spec.qkvDtype),
        makeOptOut(MakeShape({spec.batch, spec.vHeads, spec.seqLen, spec.kDim}), spec.qkvDtype),
        makeOptOut(MakeShape({spec.batch, spec.vHeads, spec.seqLen, spec.vDim}), spec.qkvDtype),
        makeOptOut(MakeShape({spec.batch, spec.vHeads, numChunks, spec.kDim, spec.vDim}), spec.qkvDtype),
    };
}

gert::TilingContextPara BuildCase(const CaseSpec& spec, optiling::ChunkKdaFwdCompileInfo& compileInfo,
                                  std::vector<int64_t>& cuKeepAlive, std::vector<int64_t>& idxKeepAlive)
{
    const bool rank3 = (spec.layout == "TND" || spec.layout == "NTD");
    const bool seqMajor = (spec.layout == "BSND" || spec.layout == "TND");
    const gert::StorageShape qShape = MakeQkvShape(spec, rank3, seqMajor, spec.qHeads, spec.kDim);
    gert::StorageShape kShape = qShape;
    if (spec.badKRank) {
        kShape = MakeShape({spec.batch, spec.seqLen, spec.qHeads, spec.kDim, 1});
    } else if (spec.mismatchKShape) {
        kShape = MakeQkvShape(spec, rank3, seqMajor, spec.qHeads, spec.kDim, spec.seqLen + 1);
    }
    gert::StorageShape vShape = MakeQkvShape(spec, rank3, seqMajor, spec.vHeads, spec.vDim);
    if (spec.badVRank) {
        vShape = MakeShape({spec.batch, spec.seqLen, spec.vHeads, spec.vDim, 1});
    } else if (spec.mismatchVBatch) {
        vShape = MakeShape({spec.batch + 1, spec.seqLen, spec.vHeads, spec.vDim});
    } else if (spec.mismatchVSeqLen) {
        vShape = MakeQkvShape(spec, rank3, seqMajor, spec.vHeads, spec.vDim, spec.seqLen + 1);
    }
    const gert::StorageShape gShape = MakeQkvShape(spec, rank3, seqMajor, spec.vHeads, spec.kDim);
    const gert::StorageShape betaShape =
        rank3 ? MakeShape({spec.vHeads, spec.seqLen}) : MakeShape({spec.batch, spec.vHeads, spec.seqLen});

    cuKeepAlive = spec.cuSeqlens;
    idxKeepAlive = spec.chunkIndices;
    std::vector<TensorDesc> inputs = {
        TensorDesc(qShape, spec.qkvDtype, ge::FORMAT_ND),
        TensorDesc(kShape, spec.qkvDtype, ge::FORMAT_ND),
        TensorDesc(vShape, spec.qkvDtype, ge::FORMAT_ND),
        TensorDesc(gShape, spec.gateDtype, ge::FORMAT_ND),
        TensorDesc(betaShape, spec.betaDtype, ge::FORMAT_ND),
        spec.hasALog ? TensorDesc(MakeShape({spec.vHeads}), ge::DT_FLOAT, ge::FORMAT_ND) : EmptyOptional(ge::DT_FLOAT),
        spec.hasDtBias ? TensorDesc(MakeShape({spec.vHeads, spec.kDim}), ge::DT_FLOAT, ge::FORMAT_ND) :
                         EmptyOptional(ge::DT_FLOAT),
        spec.hasInitialState ?
            TensorDesc(MakeShape({spec.batch, spec.vHeads, spec.kDim, spec.vDim}), ge::DT_FLOAT, ge::FORMAT_ND) :
            EmptyOptional(ge::DT_FLOAT),
        BuildVarLenDesc(cuKeepAlive, spec.cuSeqlensNullData, spec.cuSeqlensRank2),
        BuildVarLenDesc(idxKeepAlive, spec.chunkIndicesNullData, false),
    };
    std::vector<TensorDesc> outputs = BuildOutputDescs(spec, vShape);
    std::vector<OpAttr> attrs = {
        {"layout", Ops::Transformer::AnyValue::CreateFrom<std::string>(spec.layout)},
        {"scale", Ops::Transformer::AnyValue::CreateFrom<int64_t>(DoubleToAttrBits(spec.scale))},
        {"chunk_size", Ops::Transformer::AnyValue::CreateFrom<int64_t>(spec.chunkSize)},
        {"safe_gate", Ops::Transformer::AnyValue::CreateFrom<bool>(spec.safeGate)},
        {"lower_bound", Ops::Transformer::AnyValue::CreateFrom<float>(spec.lowerBound)},
        {"use_gate_in_kernel", Ops::Transformer::AnyValue::CreateFrom<bool>(spec.useGateInKernel)},
        {"state_v_first", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
    };
    while (static_cast<int64_t>(attrs.size()) > spec.attrCount) {
        attrs.pop_back();
    }

    const bool isAscend950 = spec.socVersion == "Ascend950";
    const uint32_t ubSize = spec.ubSize != 0U ? spec.ubSize : (isAscend950 ? 253952U : 196608U);
    const uint32_t l0CSize = spec.l0CSize != 0U ? spec.l0CSize : (isAscend950 ? 262144U : 131072U);
    return gert::TilingContextPara(
        "ChunkKdaFwd", inputs, outputs, attrs, &compileInfo, spec.socVersion,
        MakeSocInfo(spec.cubeCores, spec.vectorCores, ubSize, spec.l1Size, spec.l0ASize, spec.l0BSize, l0CSize),
        kTilingBufSize);
}

struct ChunkKdaFwdTilingView {
    uint32_t batch;
    uint32_t seqNum;
    uint32_t qHeadNum;
    uint32_t vHeadNum;
    uint32_t seqlen;
    uint32_t validKDim;
    uint32_t validVDim;
    uint32_t chunkSize;
    uint32_t totalChunks;
    uint32_t inputRank;
    uint32_t usedCoreNum;
    uint32_t ubSize;
    uint32_t l1Size;
    uint32_t l0ASize;
    uint32_t l0BSize;
    uint32_t l0CSize;
    float scale;
    float lowerBound;
    bool hasInitialState;
    bool isVarLen;
    bool safeGate;
    bool inputSequenceMajor;
    bool useGateInKernel;
    bool hasALog;
    bool hasDtBias;
    bool storeFinalState;
    bool storeGk;
    bool storeW;
    bool storeU;
    bool storeQG;
    bool storeKg;
    bool storeVNew;
    bool storeH;
    int64_t gkStorageOffset;
    int64_t wStorageOffset;
    int64_t uStorageOffset;
    int64_t qgStorageOffset;
    int64_t kgStorageOffset;
    int64_t vNewStorageOffset;
    int64_t hStorageOffset;
    int64_t qgScaledOffset;
    int64_t prepareScratchOffset;
    int64_t fwdHProductOffset;
    int64_t fwdHUpdateOffset;
};

const ChunkKdaFwdTilingView* ViewTilingData(const TilingInfo& info)
{
    EXPECT_NE(info.tilingData, nullptr);
    EXPECT_EQ(info.tilingDataSize, sizeof(ChunkKdaFwdTilingView));
    return reinterpret_cast<const ChunkKdaFwdTilingView*>(info.tilingData.get());
}

class ChunkKdaFwdTilingTest : public testing::Test {};

TEST_F(ChunkKdaFwdTilingTest, Ascend910BChunk64BsndAllOptionals)
{
    CaseSpec spec;
    spec.socVersion = "Ascend910B";
    spec.layout = "BSND";
    spec.batch = kBatchTwo;
    spec.seqLen = kSeqLen192;
    spec.qHeads = kHeads4;
    spec.vHeads = kHeads8;
    spec.kDim = kDim64;
    spec.vDim = kDim64;
    spec.chunkSize = kChunk64;
    spec.scale = kDefaultScale;
    spec.safeGate = true;
    spec.lowerBound = -4.0F;
    spec.useGateInKernel = true;
    spec.hasALog = true;
    spec.hasDtBias = true;
    spec.hasInitialState = true;
    spec.enableOptionalOutputs = true;

    optiling::ChunkKdaFwdCompileInfo compileInfo{};
    std::vector<int64_t> cu;
    std::vector<int64_t> idx;
    auto para = BuildCase(spec, compileInfo, cu, idx);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(GET_TPL_TILING_KEY(CHUNK_KDA_FWD_CHUNK_64)));
    EXPECT_EQ(info.blockNum, 24U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_GT(info.workspaceSizes[0], 0);

    const auto* tiling = ViewTilingData(info);
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(tiling->batch, 2U);
    EXPECT_EQ(tiling->seqNum, 2U);
    EXPECT_EQ(tiling->qHeadNum, 4U);
    EXPECT_EQ(tiling->vHeadNum, 8U);
    EXPECT_EQ(tiling->seqlen, 192U);
    EXPECT_EQ(tiling->validKDim, 64U);
    EXPECT_EQ(tiling->validVDim, 64U);
    EXPECT_EQ(tiling->chunkSize, 64U);
    EXPECT_EQ(tiling->totalChunks, 3U);
    EXPECT_EQ(tiling->inputRank, 4U);
    EXPECT_EQ(tiling->usedCoreNum, 24U);
    EXPECT_GE(tiling->ubSize, 0x2F800U);
    EXPECT_LE(tiling->ubSize, 196608U);
    EXPECT_GE(tiling->l1Size, 0x30000U);
    EXPECT_LE(tiling->l1Size, 524288U);
    EXPECT_EQ(tiling->l0ASize, 65536U);
    EXPECT_EQ(tiling->l0BSize, 65536U);
    EXPECT_EQ(tiling->l0CSize, 131072U);
    EXPECT_FLOAT_EQ(tiling->scale, 0.125F);
    EXPECT_FLOAT_EQ(tiling->lowerBound, -4.0F);
    EXPECT_TRUE(tiling->hasInitialState);
    EXPECT_FALSE(tiling->isVarLen);
    EXPECT_TRUE(tiling->safeGate);
    EXPECT_TRUE(tiling->inputSequenceMajor);
    EXPECT_TRUE(tiling->useGateInKernel);
    EXPECT_TRUE(tiling->hasALog);
    EXPECT_TRUE(tiling->hasDtBias);
    EXPECT_TRUE(tiling->storeFinalState);
    EXPECT_TRUE(tiling->storeGk);
    EXPECT_TRUE(tiling->storeW);
    EXPECT_TRUE(tiling->storeU);
    EXPECT_TRUE(tiling->storeQG);
    EXPECT_TRUE(tiling->storeKg);
    EXPECT_TRUE(tiling->storeVNew);
    EXPECT_TRUE(tiling->storeH);
    EXPECT_EQ(tiling->gkStorageOffset % static_cast<int64_t>(kAlignment), 0LL);
    EXPECT_EQ(tiling->prepareScratchOffset % static_cast<int64_t>(kAlignment), 0LL);
    EXPECT_EQ(tiling->fwdHProductOffset - tiling->prepareScratchOffset,
              24LL * static_cast<int64_t>(kArch22PrepareGroupBytes));
}

TEST_F(ChunkKdaFwdTilingTest, Ascend950Chunk64And128WorkspaceLayout)
{
    CaseSpec spec64;
    spec64.socVersion = "Ascend950";
    spec64.cubeCores = kA5CubeCores;
    spec64.vectorCores = kA5VectorCores;
    spec64.layout = "BNSD";
    spec64.batch = 1;
    spec64.seqLen = kSeqLen128;
    spec64.qHeads = kHeads4;
    spec64.vHeads = kHeads8;
    spec64.kDim = kDim128;
    spec64.vDim = kDim128;
    spec64.qkvDtype = ge::DT_FLOAT16;
    spec64.chunkSize = kChunk64;
    spec64.enableOptionalOutputs = false;

    optiling::ChunkKdaFwdCompileInfo compileInfo{};
    std::vector<int64_t> cu;
    std::vector<int64_t> idx;
    auto para64 = BuildCase(spec64, compileInfo, cu, idx);

    TilingInfo info64;
    ASSERT_TRUE(ExecuteTiling(para64, info64));
    EXPECT_EQ(info64.tilingKey, static_cast<int64_t>(GET_TPL_TILING_KEY(CHUNK_KDA_FWD_CHUNK_64)));
    EXPECT_EQ(info64.blockNum, 16U); // tasks = 2 chunks * 8 heads = 16 < 36
    const auto* t64 = ViewTilingData(info64);
    ASSERT_NE(t64, nullptr);
    EXPECT_FALSE(t64->inputSequenceMajor);
    EXPECT_FALSE(t64->storeFinalState);
    EXPECT_FALSE(t64->storeGk);
    EXPECT_FALSE(t64->storeW);
    EXPECT_FALSE(t64->storeU);
    EXPECT_FALSE(t64->storeQG);
    EXPECT_FALSE(t64->storeKg);
    EXPECT_FALSE(t64->storeVNew);
    EXPECT_FALSE(t64->storeH);
    EXPECT_EQ(t64->fwdHProductOffset - t64->prepareScratchOffset, 16LL * 4LL * 0x1A400LL);
    EXPECT_EQ(t64->ubSize, 253952U);
    EXPECT_EQ(t64->l1Size, 524288U);
    EXPECT_EQ(t64->l0ASize, 65536U);
    EXPECT_EQ(t64->l0BSize, 65536U);
    EXPECT_EQ(t64->l0CSize, 262144U);

    CaseSpec spec128 = spec64;
    spec128.chunkSize = kChunk128;
    spec128.omitOptionalOutputs = true;
    auto para128 = BuildCase(spec128, compileInfo, cu, idx);

    TilingInfo info128;
    ASSERT_TRUE(ExecuteTiling(para128, info128));
    EXPECT_EQ(info128.tilingKey, static_cast<int64_t>(GET_TPL_TILING_KEY(CHUNK_KDA_FWD_CHUNK_128)));
    EXPECT_EQ(info128.blockNum, 8U); // tasks = 1 chunk * 8 heads = 8
    const auto* t128 = ViewTilingData(info128);
    ASSERT_NE(t128, nullptr);
    EXPECT_EQ(t128->chunkSize, 128U);
    EXPECT_EQ(t128->totalChunks, 1U);
    EXPECT_EQ(t128->fwdHProductOffset - t128->prepareScratchOffset, 8LL * 0x60000LL);
    EXPECT_EQ(t128->fwdHUpdateOffset - t128->fwdHProductOffset,
              8LL * 2LL * 128LL * static_cast<int64_t>(KdaForward::PAD_DIM * sizeof(float)));
}

TEST_F(ChunkKdaFwdTilingTest, VarLenTndAndNtdWithAndWithoutChunkIndices)
{
    CaseSpec spec;
    spec.layout = "TND";
    spec.batch = 1;
    spec.seqLen = kSeqLen130;
    spec.qHeads = kHeads2;
    spec.vHeads = kHeads4;
    spec.kDim = kDim16;
    spec.vDim = kDim16;
    spec.chunkSize = kChunk64;
    // Includes an empty sequence (65..65) to verify zero-chunk sequences are accepted.
    spec.cuSeqlens = {0, 65, 65, 130};
    spec.chunkIndices = {0, 0, 0, 1, 2, 0, 2, 1};

    optiling::ChunkKdaFwdCompileInfo compileInfo{};
    std::vector<int64_t> cu;
    std::vector<int64_t> idx;
    auto para = BuildCase(spec, compileInfo, cu, idx);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto* tiling = ViewTilingData(info);
    ASSERT_NE(tiling, nullptr);
    EXPECT_TRUE(tiling->isVarLen);
    EXPECT_EQ(tiling->inputRank, 3U);
    EXPECT_TRUE(tiling->inputSequenceMajor);
    EXPECT_EQ(tiling->seqNum, 3U);
    EXPECT_EQ(tiling->totalChunks, 4U);
    EXPECT_EQ(tiling->usedCoreNum, 16U);

    // NTD without explicit chunk_indices.
    spec.layout = "NTD";
    spec.chunkIndices.clear();
    auto paraNtd = BuildCase(spec, compileInfo, cu, idx);
    TilingInfo infoNtd;
    ASSERT_TRUE(ExecuteTiling(paraNtd, infoNtd));
    const auto* tilingNtd = ViewTilingData(infoNtd);
    ASSERT_NE(tilingNtd, nullptr);
    EXPECT_TRUE(tilingNtd->isVarLen);
    EXPECT_EQ(tilingNtd->inputRank, 3U);
    EXPECT_FALSE(tilingNtd->inputSequenceMajor);
    EXPECT_EQ(tilingNtd->totalChunks, 4U);
}

TEST_F(ChunkKdaFwdTilingTest, SupportsMoreThan1024SequencesAndBatches)
{
    optiling::ChunkKdaFwdCompileInfo compileInfo{};
    std::vector<int64_t> cu;
    std::vector<int64_t> idx;

    // Varlen with 1025 logical sequences (each of length 1).
    CaseSpec varlenSpec;
    varlenSpec.layout = "TND";
    varlenSpec.batch = 1;
    varlenSpec.seqLen = kBatchOver1024;
    varlenSpec.qHeads = 1;
    varlenSpec.vHeads = 1;
    varlenSpec.kDim = kDim16;
    varlenSpec.vDim = kDim16;
    varlenSpec.chunkSize = kChunk64;
    varlenSpec.cuSeqlens.resize(static_cast<size_t>(kCuSeqlensOver1024Len));
    for (int64_t i = 0; i <= kBatchOver1024; ++i) {
        varlenSpec.cuSeqlens[static_cast<size_t>(i)] = i;
    }

    TilingInfo varlenInfo;
    ASSERT_TRUE(ExecuteTiling(BuildCase(varlenSpec, compileInfo, cu, idx), varlenInfo));
    const auto* varlenTiling = ViewTilingData(varlenInfo);
    ASSERT_NE(varlenTiling, nullptr);
    EXPECT_TRUE(varlenTiling->isVarLen);
    EXPECT_EQ(varlenTiling->seqNum, 1025U);
    EXPECT_EQ(varlenTiling->totalChunks, 1025U);

    // Fixed-length with B = 1025.
    CaseSpec fixedSpec;
    fixedSpec.layout = "BSND";
    fixedSpec.batch = kBatchOver1024;
    fixedSpec.seqLen = kSeqLen16;
    fixedSpec.qHeads = 1;
    fixedSpec.vHeads = 1;
    fixedSpec.kDim = kDim16;
    fixedSpec.vDim = kDim16;
    fixedSpec.chunkSize = kChunk64;

    TilingInfo fixedInfo;
    ASSERT_TRUE(ExecuteTiling(BuildCase(fixedSpec, compileInfo, cu, idx), fixedInfo));
    const auto* fixedTiling = ViewTilingData(fixedInfo);
    ASSERT_NE(fixedTiling, nullptr);
    EXPECT_FALSE(fixedTiling->isVarLen);
    EXPECT_EQ(fixedTiling->batch, 1025U);
    EXPECT_EQ(fixedTiling->seqNum, 1025U);
}

TEST_F(ChunkKdaFwdTilingTest, SupportsUnequalKAndVHeadDims)
{
    optiling::ChunkKdaFwdCompileInfo compileInfo{};
    std::vector<int64_t> cu;
    std::vector<int64_t> idx;

    const std::array<std::pair<int64_t, int64_t>, 3> dimPairs = {{{128, 64}, {64, 128}, {32, 96}}};
    for (const auto& pair : dimPairs) {
        CaseSpec spec;
        spec.layout = "BSND";
        spec.batch = kBatchTwo;
        spec.seqLen = kSeqLen128;
        spec.qHeads = kHeads2;
        spec.vHeads = kHeads4;
        spec.kDim = pair.first;
        spec.vDim = pair.second;
        spec.chunkSize = kChunk64;

        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
        const auto* tiling = ViewTilingData(info);
        ASSERT_NE(tiling, nullptr);
        EXPECT_EQ(tiling->validKDim, static_cast<uint32_t>(pair.first));
        EXPECT_EQ(tiling->validVDim, static_cast<uint32_t>(pair.second));
    }
}

TEST_F(ChunkKdaFwdTilingTest, RejectsInvalidChunkSizeLayoutShapeDtypeAndCores)
{
    optiling::ChunkKdaFwdCompileInfo compileInfo{};
    std::vector<int64_t> cu;
    std::vector<int64_t> idx;
    TilingInfo info;

    // Unsupported chunk_size
    {
        CaseSpec spec;
        spec.chunkSize = kChunk32Invalid;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Unsupported layout
    {
        CaseSpec spec;
        spec.layout = "BHSD";
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Wrong rank
    {
        CaseSpec spec;
        spec.badRank = true;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // q/k shape mismatch
    {
        CaseSpec spec;
        spec.mismatchKShape = true;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // v seqlen mismatch
    {
        CaseSpec spec;
        spec.mismatchVSeqLen = true;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Invalid head mapping (vHeads % qHeads != 0 and vHeads > 128)
    {
        CaseSpec spec;
        spec.qHeads = kHeads3Invalid;
        spec.vHeads = kHeads8;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    {
        CaseSpec spec;
        spec.qHeads = kHeads4;
        spec.vHeads = kHeadsOverMax;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Unaligned K/V or K/V > 128 (independently)
    {
        CaseSpec spec;
        spec.kDim = kDim128;
        spec.vDim = kDim24Unaligned;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    {
        CaseSpec spec;
        spec.kDim = kDim24Unaligned;
        spec.vDim = kDim128;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    {
        CaseSpec spec;
        spec.kDim = kDim128;
        spec.vDim = kDim144OverMax;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    {
        CaseSpec spec;
        spec.kDim = kDim144OverMax;
        spec.vDim = kDim64;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Unsupported dtype
    {
        CaseSpec spec;
        spec.qkvDtype = ge::DT_FLOAT;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Zero cores
    {
        CaseSpec spec;
        spec.cubeCores = 0;
        spec.vectorCores = 0;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Insufficient platform UB / L1 / L0C sizes
    {
        CaseSpec spec;
        spec.socVersion = "Ascend950";
        spec.ubSize = 196608U;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    {
        CaseSpec spec;
        spec.socVersion = "Ascend950";
        spec.l0CSize = 131072U;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    {
        CaseSpec spec;
        spec.socVersion = "Ascend910B";
        spec.l1Size = 65536U;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
}

TEST_F(ChunkKdaFwdTilingTest, RejectsInvalidVarLenAndChunkIndices)
{
    optiling::ChunkKdaFwdCompileInfo compileInfo{};
    std::vector<int64_t> cu;
    std::vector<int64_t> idx;
    TilingInfo info;

    // chunk_indices without cu_seqlens
    {
        CaseSpec spec;
        spec.batch = 1;
        spec.seqLen = kSeqLen64;
        spec.chunkIndices = {0, 0};
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // varlen with batch > 1
    {
        CaseSpec spec;
        spec.batch = kBatchTwo;
        spec.seqLen = kSeqLen64;
        spec.cuSeqlens = {0, 64};
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // cu_seqlens not starting at 0
    {
        CaseSpec spec;
        spec.batch = 1;
        spec.seqLen = kSeqLen64;
        spec.cuSeqlens = {1, 64};
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // cu_seqlens end != seqLen
    {
        CaseSpec spec;
        spec.batch = 1;
        spec.seqLen = kSeqLen64;
        spec.cuSeqlens = {0, 63};
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Non-monotonic cu_seqlens
    {
        CaseSpec spec;
        spec.batch = 1;
        spec.seqLen = kSeqLen64;
        spec.cuSeqlens = {0, 40, 30, 64};
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Wrong chunk_indices length
    {
        CaseSpec spec;
        spec.batch = 1;
        spec.seqLen = kSeqLen128;
        spec.chunkSize = kChunk64;
        spec.cuSeqlens = {0, 128};
        spec.chunkIndices = {0, 0};
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Non-canonical chunk_indices content
    {
        CaseSpec spec;
        spec.batch = 1;
        spec.seqLen = kSeqLen128;
        spec.chunkSize = kChunk64;
        spec.cuSeqlens = {0, 128};
        spec.chunkIndices = {0, 1, 0, 0};
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
}

TEST_F(ChunkKdaFwdTilingTest, RejectsMissingAttrsRankMismatchesNullVarLenDataAndTaskOverflow)
{
    optiling::ChunkKdaFwdCompileInfo compileInfo{};
    std::vector<int64_t> cu;
    std::vector<int64_t> idx;
    TilingInfo info;

    // Missing required runtime attributes (scale, chunk_size, safe_gate, lower_bound, use_gate_in_kernel)
    for (int64_t count = 1; count <= kRequiredAttrPrefixCount; ++count) {
        CaseSpec spec;
        spec.attrCount = count;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Wrong rank for k and v individually
    {
        CaseSpec spec;
        spec.badKRank = true;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    {
        CaseSpec spec;
        spec.badVRank = true;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // v batch mismatch with q
    {
        CaseSpec spec;
        spec.mismatchVBatch = true;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Non-positive batch and seqLen
    {
        CaseSpec spec;
        spec.batch = 0;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    {
        CaseSpec spec;
        spec.seqLen = 0;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // 2D cu_seqlens, too-short cu_seqlens, and null host data pointers
    {
        CaseSpec spec;
        spec.batch = 1;
        spec.seqLen = kSeqLen64;
        spec.cuSeqlens = {0, 64};
        spec.cuSeqlensRank2 = true;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    {
        CaseSpec spec;
        spec.batch = 1;
        spec.seqLen = kSeqLen64;
        spec.cuSeqlens = {0};
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    {
        CaseSpec spec;
        spec.batch = 1;
        spec.seqLen = kSeqLen64;
        spec.cuSeqlensNullData = true;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    {
        CaseSpec spec;
        spec.batch = 1;
        spec.seqLen = kSeqLen64;
        spec.cuSeqlens = {0, 64};
        spec.chunkIndicesNullData = true;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
    // Task count exceeding UINT32_MAX
    {
        CaseSpec spec;
        spec.batch = 1LL << kOverflowBatchShift;
        spec.seqLen = kChunk64 * kOverflowChunksPerBatch;
        spec.qHeads = 1;
        spec.vHeads = kHeads128;
        spec.chunkSize = kChunk64;
        EXPECT_FALSE(ExecuteTiling(BuildCase(spec, compileInfo, cu, idx), info));
    }
}

} // namespace
