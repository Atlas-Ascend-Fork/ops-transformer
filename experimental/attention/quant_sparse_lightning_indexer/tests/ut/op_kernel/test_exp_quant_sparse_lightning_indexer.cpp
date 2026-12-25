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
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"

#include "../../../op_kernel/quant_sparse_lightning_indexer.cpp"

namespace {
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kGSize = 32;
constexpr uint32_t kN2Size = 1;
constexpr uint32_t kBlockSize = 16;
constexpr uint32_t kCandTopkBlocks = 2048;
constexpr uint32_t kCandBlockSize = 8;
constexpr uint32_t kMetadataElems = optiling::QLI_V2_METADATA_TOTAL_SIZE;

uint16_t FloatToHalfBits(float val)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    uint16_t sign = static_cast<uint16_t>((bits >> 16U) & 0x8000U);
    int32_t exp = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFU;
    if (exp <= 0) {
        return sign;
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10U) | static_cast<uint16_t>(mant >> 13U));
}

struct GmDeleter {
    void operator()(uint8_t* ptr) const
    {
        if (ptr != nullptr) {
            AscendC::GmFree(ptr);
        }
    }
};

using GmPtr = std::unique_ptr<uint8_t, GmDeleter>;

GmPtr AllocGmZero(size_t bytes)
{
    size_t aligned = std::max<size_t>(bytes, 64U);
    uint8_t* raw = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(aligned));
    if (raw != nullptr) {
        std::memset(raw, 0, aligned);
    }
    return GmPtr(raw);
}

struct QsliRunParams {
    uint32_t batch = 1;
    uint32_t s1 = 4;
    uint32_t s2 = 2600;
    uint32_t topk = 512;
    uint32_t usedCoreNum = 1;
    bool useIdxOffset = false;
    bool useCustomKvPool = false;
    uint32_t startTileIdx = 0;
    uint32_t customPhysBlocks = 0;
    std::vector<int32_t> customBlockTable;
    std::vector<int32_t> customPhysLevels; // [customPhysBlocks * kBlockSize]
    std::vector<int32_t> idxOffsetVals;
    std::vector<int32_t> tokenLevels; // [s2], integer value in [0..63] written into k[tok, 0..3]
    std::vector<int32_t> candBlocks;  // [s1 * kCandTopkBlocks]
};

std::vector<int32_t> RunKernelCase(const QsliRunParams& p)
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint32_t maxBlocks = (p.s2 + kBlockSize - 1U) / kBlockSize;
    const uint32_t physBlocks = p.useCustomKvPool ? p.customPhysBlocks : maxBlocks;
    const uint32_t qElems = p.batch * p.s1 * kGSize * kHeadDim;
    const uint32_t kElems = physBlocks * kBlockSize * kN2Size * kHeadDim;
    const uint32_t wElems = p.batch * p.s1 * kGSize;
    const uint32_t kScaleElems = physBlocks * kBlockSize * kN2Size;
    const uint32_t outElems = p.batch * p.s1 * kN2Size * p.topk;

    GmPtr qGm = AllocGmZero(qElems * sizeof(int8_t));
    GmPtr kGm = AllocGmZero(kElems * sizeof(int8_t));
    GmPtr wGm = AllocGmZero(wElems * sizeof(uint16_t));
    GmPtr qScaleGm = AllocGmZero(wElems * sizeof(uint16_t));
    GmPtr kScaleGm = AllocGmZero(kScaleElems * sizeof(uint16_t));
    GmPtr seqKGm = AllocGmZero(p.batch * sizeof(int32_t));
    GmPtr blockTableGm = AllocGmZero(p.batch * maxBlocks * sizeof(int32_t));
    GmPtr idxOffsetGm = p.useIdxOffset ? AllocGmZero(p.batch * p.s1 * kN2Size * sizeof(int32_t)) : GmPtr(nullptr);
    GmPtr metadataGm = AllocGmZero(kMetadataElems * sizeof(int32_t));
    GmPtr candGm = AllocGmZero(p.batch * p.s1 * kN2Size * kCandTopkBlocks * sizeof(int32_t));
    GmPtr outIdxGm = AllocGmZero(outElems * sizeof(int32_t));
    GmPtr outValGm = AllocGmZero(64);
    const size_t wsBytes = std::max<size_t>(p.usedCoreNum * 8ULL * 1024ULL * 1024ULL, 8ULL * 1024ULL * 1024ULL);
    GmPtr workspaceGm = AllocGmZero(wsBytes);
    GmPtr tilingGm = AllocGmZero(sizeof(optiling::QLIV2TilingDataConsumer));

    int8_t* qPtr = reinterpret_cast<int8_t*>(qGm.get());
    int8_t* kPtr = reinterpret_cast<int8_t*>(kGm.get());
    uint16_t* wPtr = reinterpret_cast<uint16_t*>(wGm.get());
    uint16_t* qsPtr = reinterpret_cast<uint16_t*>(qScaleGm.get());
    uint16_t* ksPtr = reinterpret_cast<uint16_t*>(kScaleGm.get());
    int32_t* seqKPtr = reinterpret_cast<int32_t*>(seqKGm.get());
    int32_t* btPtr = reinterpret_cast<int32_t*>(blockTableGm.get());
    int32_t* metaPtr = reinterpret_cast<int32_t*>(metadataGm.get());
    int32_t* candPtr = reinterpret_cast<int32_t*>(candGm.get());
    int32_t* outPtr = reinterpret_cast<int32_t*>(outIdxGm.get());

    const uint16_t oneHalf = FloatToHalfBits(1.0f);
    for (uint32_t i = 0; i < wElems; ++i) {
        wPtr[i] = oneHalf;
        qsPtr[i] = oneHalf;
    }
    for (uint32_t i = 0; i < kScaleElems; ++i) {
        ksPtr[i] = oneHalf;
    }
    // Set q[..., g, 0..3] = 16 so integer dot with k[tok, 0..3] = lvl gives exact 64 * lvl per head
    for (uint32_t b = 0; b < p.batch; ++b) {
        for (uint32_t s = 0; s < p.s1; ++s) {
            for (uint32_t g = 0; g < kGSize; ++g) {
                uint32_t base = ((b * p.s1 + s) * kGSize + g) * kHeadDim;
                for (uint32_t d = 0; d < 4; ++d) {
                    qPtr[base + d] = 16;
                }
            }
        }
    }
    if (p.useCustomKvPool) {
        for (uint32_t tok = 0; tok < physBlocks * kBlockSize; ++tok) {
            int8_t lvl = static_cast<int8_t>(p.customPhysLevels[tok]);
            uint32_t base = tok * kHeadDim;
            for (uint32_t d = 0; d < 4; ++d) {
                kPtr[base + d] = lvl;
            }
        }
        std::memcpy(btPtr, p.customBlockTable.data(), p.customBlockTable.size() * sizeof(int32_t));
        for (uint32_t b = 0; b < p.batch; ++b) {
            seqKPtr[b] = static_cast<int32_t>(p.s2);
        }
    } else {
        for (uint32_t tok = 0; tok < p.s2; ++tok) {
            int8_t lvl = static_cast<int8_t>(p.tokenLevels[tok]);
            uint32_t base = tok * kHeadDim;
            for (uint32_t d = 0; d < 4; ++d) {
                kPtr[base + d] = lvl;
            }
        }
        for (uint32_t b = 0; b < p.batch; ++b) {
            seqKPtr[b] = static_cast<int32_t>(p.s2);
            for (uint32_t blk = 0; blk < maxBlocks; ++blk) {
                btPtr[b * maxBlocks + blk] = static_cast<int32_t>(blk);
            }
        }
    }
    if (p.useIdxOffset) {
        std::memcpy(idxOffsetGm.get(), p.idxOffsetVals.data(), p.idxOffsetVals.size() * sizeof(int32_t));
    }
    std::memcpy(candPtr, p.candBlocks.data(), p.candBlocks.size() * sizeof(int32_t));
    std::fill_n(outPtr, outElems, -999);

    auto* meta = reinterpret_cast<optiling::detail::QliV2Metadata*>(metaPtr);
    if (p.usedCoreNum == 1U && p.startTileIdx == 0U) {
        meta->qliV2Metadata[0][optiling::QLI_V2_CORE_ENABLE_INDEX] = 1U;
        meta->qliV2Metadata[0][optiling::QLI_V2_BN2_START_INDEX] = 0U;
        meta->qliV2Metadata[0][optiling::QLI_V2_M_START_INDEX] = 0U;
        meta->qliV2Metadata[0][optiling::QLI_V2_S2_START_INDEX] = 0U;
        meta->qliV2Metadata[0][optiling::QLI_V2_BN2_END_INDEX] = p.batch;
        meta->qliV2Metadata[0][optiling::QLI_V2_M_END_INDEX] = 0U;
        meta->qliV2Metadata[0][optiling::QLI_V2_S2_END_INDEX] = 0U;
        meta->qliV2Metadata[0][optiling::QLI_V2_FIRST_QLD_V2_DATA_WORKSPACE_IDX_INDEX] = 0U;
    } else if (p.usedCoreNum == 2U) {
        // 2-core split across s2 tiles ([0, 1) and [1, totalTiles)), merged via QLD on vecCore 0
        uint32_t totalTiles = (p.s2 + 2047U) / 2048U;
        meta->qliV2Metadata[0][optiling::QLI_V2_CORE_ENABLE_INDEX] = 1U;
        meta->qliV2Metadata[0][optiling::QLI_V2_S2_START_INDEX] = 0U;
        meta->qliV2Metadata[0][optiling::QLI_V2_BN2_END_INDEX] = 0U;
        meta->qliV2Metadata[0][optiling::QLI_V2_M_END_INDEX] = 0U;
        meta->qliV2Metadata[0][optiling::QLI_V2_S2_END_INDEX] = 1U;
        meta->qliV2Metadata[0][optiling::QLI_V2_FIRST_QLD_V2_DATA_WORKSPACE_IDX_INDEX] = 0U;

        meta->qliV2Metadata[1][optiling::QLI_V2_CORE_ENABLE_INDEX] = 1U;
        meta->qliV2Metadata[1][optiling::QLI_V2_S2_START_INDEX] = 1U;
        meta->qliV2Metadata[1][optiling::QLI_V2_BN2_END_INDEX] = 0U;
        meta->qliV2Metadata[1][optiling::QLI_V2_M_END_INDEX] = 0U;
        meta->qliV2Metadata[1][optiling::QLI_V2_S2_END_INDEX] = totalTiles;
        meta->qliV2Metadata[1][optiling::QLI_V2_FIRST_QLD_V2_DATA_WORKSPACE_IDX_INDEX] = 1U;

        meta->qldV2Metadata[0][optiling::QLD_V2_CORE_ENABLE_INDEX] = 1U;
        meta->qldV2Metadata[0][optiling::QLD_V2_BN2_IDX_INDEX] = 0U;
        meta->qldV2Metadata[0][optiling::QLD_V2_M_IDX_INDEX] = 0U;
        meta->qldV2Metadata[0][optiling::QLD_V2_WORKSPACE_IDX_INDEX] = 0U;
        meta->qldV2Metadata[0][optiling::QLD_V2_WORKSPACE_NUM_INDEX] = 2U;
        meta->qldV2Metadata[0][optiling::QLD_V2_M_START_INDEX] = 0U;
        meta->qldV2Metadata[0][optiling::QLD_V2_M_NUM_INDEX] = p.s1;
    } else {
        // 4-core sparse tile split (workspaceNum=4 hits ldProcessNum=1, ldTailLen=0 in ProcessLD):
        // core 0: [0, 1) (core 0 ignores QLI_V2_S2_START_INDEX),
        // core 1: [startTile, startTile+1), core 2: [startTile+1, startTile+2), core 3: [startTile+2, totalTiles)
        if (p.usedCoreNum != 4U) {
            ADD_FAILURE() << "Expected 4 cores for sparse tile split, got " << p.usedCoreNum;
            return {};
        }
        uint32_t totalTiles = (p.s2 + 2047U) / 2048U;
        uint32_t splitTile1 = p.startTileIdx + 1U;
        uint32_t splitTile2 = p.startTileIdx + 2U;
        if (totalTiles < splitTile2 + 1U) {
            ADD_FAILURE() << "Insufficient totalTiles=" << totalTiles << " for 4-core split";
            return {};
        }

        const std::array<uint32_t, 4> tileStarts = {0U, p.startTileIdx, splitTile1, splitTile2};
        const std::array<uint32_t, 4> tileEnds = {1U, splitTile1, splitTile2, totalTiles};
        for (uint32_t c = 0U; c < 4U; ++c) {
            meta->qliV2Metadata[c][optiling::QLI_V2_CORE_ENABLE_INDEX] = 1U;
            meta->qliV2Metadata[c][optiling::QLI_V2_S2_START_INDEX] = tileStarts[c];
            meta->qliV2Metadata[c][optiling::QLI_V2_BN2_END_INDEX] = 0U;
            meta->qliV2Metadata[c][optiling::QLI_V2_M_END_INDEX] = 0U;
            meta->qliV2Metadata[c][optiling::QLI_V2_S2_END_INDEX] = tileEnds[c];
            meta->qliV2Metadata[c][optiling::QLI_V2_FIRST_QLD_V2_DATA_WORKSPACE_IDX_INDEX] = c;
        }

        meta->qldV2Metadata[0][optiling::QLD_V2_CORE_ENABLE_INDEX] = 1U;
        meta->qldV2Metadata[0][optiling::QLD_V2_BN2_IDX_INDEX] = 0U;
        meta->qldV2Metadata[0][optiling::QLD_V2_M_IDX_INDEX] = 0U;
        meta->qldV2Metadata[0][optiling::QLD_V2_WORKSPACE_IDX_INDEX] = 0U;
        meta->qldV2Metadata[0][optiling::QLD_V2_WORKSPACE_NUM_INDEX] = 4U;
        meta->qldV2Metadata[0][optiling::QLD_V2_M_START_INDEX] = 0U;
        meta->qldV2Metadata[0][optiling::QLD_V2_M_NUM_INDEX] = p.s1;
    }

    auto* td = reinterpret_cast<optiling::QLIV2TilingDataConsumer*>(tilingGm.get());
    td->bSize = p.batch;
    // op_host validates n2Size == 1 in ParseAndCheck but omits set_n2Size, serializing 0U (kernel uses K_HEAD_NUM = 1)
    td->n2Size = 0U;
    td->gSize = kGSize;
    td->s1Size = p.s1;
    td->s2Size = maxBlocks * kBlockSize;
    td->sparseCount = p.topk;
    td->usedCoreNum = p.usedCoreNum;
    td->blockSize = kBlockSize;
    td->maxBlockNumPerBatch = maxBlocks;
    td->sparseMode = 0;
    td->cmpRatio = 1;
    td->returnValue = 0;
    td->maxSeqlenQ = -1;
    td->keyStride0 = kBlockSize * kN2Size * kHeadDim;
    td->keyDequantScaleStride0 = kBlockSize * kN2Size;
    td->quantMode = 2;
    td->candidateMode = 2;
    td->candidateTopkBlocks = kCandTopkBlocks;
    td->candidateBlockSize = kCandBlockSize;

    auto kernelFn = [](GM_ADDR query, GM_ADDR key, GM_ADDR weights, GM_ADDR queryScale, GM_ADDR keyScale,
                       GM_ADDR cuSeqlensQ, GM_ADDR cuSeqlensK, GM_ADDR sequsedQ, GM_ADDR sequsedK, GM_ADDR cmpResidualK,
                       GM_ADDR blockTable, GM_ADDR outputIdxOffset, GM_ADDR metadata, GM_ADDR candidateTopkIndex,
                       GM_ADDR candidateBlockLength, GM_ADDR sparseIndices, GM_ADDR sparseValues, GM_ADDR workspace,
                       GM_ADDR tiling) {
        quant_sparse_lightning_indexer<QLIV2_TPL_INT8, QLIV2_TPL_INT8, QLIV2_TPL_INT32, 1, QLIV2_LAYOUT_BSND,
                                       QLIV2_LAYOUT_PA_BBND>(
            query, key, weights, queryScale, keyScale, cuSeqlensQ, cuSeqlensK, sequsedQ, sequsedK, cmpResidualK,
            blockTable, outputIdxOffset, metadata, candidateTopkIndex, candidateBlockLength, sparseIndices,
            sparseValues, workspace, tiling);
    };

    ICPU_RUN_KF(kernelFn, p.usedCoreNum, qGm.get(), kGm.get(), wGm.get(), qScaleGm.get(), kScaleGm.get(), nullptr,
                nullptr, nullptr, seqKGm.get(), nullptr, blockTableGm.get(),
                p.useIdxOffset ? idxOffsetGm.get() : nullptr, metadataGm.get(), candGm.get(), nullptr, outIdxGm.get(),
                outValGm.get(), workspaceGm.get(), tilingGm.get());

    std::vector<int32_t> result(outPtr, outPtr + outElems);
    return result;
}

std::vector<bool> BuildCandMaskRef(const std::vector<int32_t>& candRow, uint32_t s2)
{
    std::vector<bool> hit(s2, false);
    for (int32_t blk : candRow) {
        if (blk >= 0) {
            uint64_t start = static_cast<uint64_t>(blk) * kCandBlockSize;
            for (uint64_t k = 0; k < kCandBlockSize && (start + k) < s2; ++k) {
                hit[static_cast<size_t>(start + k)] = true;
            }
        }
    }
    return hit;
}

int32_t AlignS2Ref(int32_t len)
{
    if (len <= 128) {
        return ((len + 31) / 32) * 32;
    }
    if (len <= 512) {
        return ((len + 127) / 128) * 128;
    }
    return ((len + 511) / 512) * 512;
}

std::vector<int32_t> RunUntrimmedMergeOracle(const std::vector<int32_t>& tokenLevels,
                                             const std::vector<int32_t>& candRow, uint32_t s2, uint32_t topk)
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const std::vector<bool> isHit = BuildCandMaskRef(candRow, s2);
    const uint32_t numTiles = (s2 + 2047U) / 2048U;
    const uint32_t topkWidth = ((topk + 63U) / 64U) * 64U;

    GmPtr accInitGm = AllocGmZero(2U * topkWidth * sizeof(int32_t));
    GmPtr tileScoresGm = AllocGmZero(numTiles * 2048U * sizeof(float));
    GmPtr tileIdxGm = AllocGmZero(numTiles * 2048U * sizeof(int32_t));
    GmPtr tileMetaGm = AllocGmZero((2U + numTiles) * sizeof(int32_t));
    GmPtr outIdxGm = AllocGmZero(topk * sizeof(int32_t));

    int32_t* accInitPtr = reinterpret_cast<int32_t*>(accInitGm.get());
    for (uint32_t i = 0; i < topkWidth; ++i) {
        accInitPtr[2U * i] = QLIV2ServiceVec::NEG_INF;
        accInitPtr[2U * i + 1U] = -1;
    }
    float* scorePtr = reinterpret_cast<float*>(tileScoresGm.get());
    int32_t* idxPtr = reinterpret_cast<int32_t*>(tileIdxGm.get());
    int32_t* metaPtr = reinterpret_cast<int32_t*>(tileMetaGm.get());
    metaPtr[0] = static_cast<int32_t>(numTiles);
    metaPtr[1] = static_cast<int32_t>(topk);

    for (uint32_t t = 0; t < numTiles; ++t) {
        uint32_t tileBase = t * 2048U;
        int32_t tileLen = static_cast<int32_t>(std::min<uint32_t>(2048U, s2 - tileBase));
        int32_t tileAlign = AlignS2Ref(tileLen);
        metaPtr[2U + t] = tileAlign;
        for (int32_t j = 0; j < tileAlign; ++j) {
            uint32_t dstPos = tileBase + static_cast<uint32_t>(j);
            if (j < tileLen) {
                if (isHit[dstPos]) {
                    scorePtr[dstPos] = static_cast<float>(2 * tokenLevels[dstPos]);
                } else {
                    std::memcpy(&scorePtr[dstPos], &QLIV2ServiceVec::NEG_HUGE_F32, sizeof(float));
                }
                idxPtr[dstPos] = static_cast<int32_t>(dstPos);
            } else {
                std::memcpy(&scorePtr[dstPos], &QLIV2ServiceVec::NEG_INF, sizeof(float));
                idxPtr[dstPos] = -1;
            }
        }
    }

    auto oracleFn = [](GM_ADDR accInitAddr, GM_ADDR tileScoresAddr, GM_ADDR tileIdxAddr, GM_ADDR tileMetaAddr,
                       GM_ADDR outIdxAddr) {
        if ASCEND_IS_AIV {
            if (AscendC::GetBlockIdx() != 0) {
                return;
            }
            AscendC::GlobalTensor<int32_t> accInitGt;
            AscendC::GlobalTensor<float> scoresGt;
            AscendC::GlobalTensor<int32_t> idxGt;
            AscendC::GlobalTensor<int32_t> metaGt;
            AscendC::GlobalTensor<int32_t> outGt;
            accInitGt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(accInitAddr));
            scoresGt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tileScoresAddr));
            idxGt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tileIdxAddr));
            metaGt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tileMetaAddr));
            outGt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(outIdxAddr));

            int32_t nTiles = metaGt.GetValue(0);
            uint32_t topkCnt = static_cast<uint32_t>(metaGt.GetValue(1));
            uint32_t tWidth = ((topkCnt + 63U) / 64U) * 64U;
            uint32_t pairWidth = 2U * tWidth;

            AscendC::TPipe pipe;
            AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQue;
            AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQue;
            AscendC::TBuf<AscendC::TPosition::VECCALC> accBuf;
            AscendC::TBuf<AscendC::TPosition::VECCALC> tileBuf;
            pipe.InitBuffer(inQue, 1, 16384);
            pipe.InitBuffer(outQue, 1, 8192);
            pipe.InitBuffer(accBuf, 16384);
            pipe.InitBuffer(tileBuf, 65536);

            AscendC::LocalTensor<float> accUb = accBuf.Get<float>();
            AscendC::LocalTensor<float> sortBuff = tileBuf.Get<float>();

            AscendC::LocalTensor<int32_t> initLocal = inQue.AllocTensor<int32_t>();
            AscendC::DataCopy(initLocal, accInitGt, pairWidth);
            inQue.EnQue<int32_t>(initLocal);
            initLocal = inQue.DeQue<int32_t>();
            AscendC::DataCopy(accUb.template ReinterpretCast<int32_t>(), initLocal, pairWidth);
            AscendC::PipeBarrier<PIPE_V>();
            inQue.FreeTensor(initLocal);

            for (int32_t t = 0; t < nTiles; ++t) {
                int32_t tileAlign = metaGt.GetValue(2 + t);
                uint32_t tileBase = static_cast<uint32_t>(t) * 2048U;

                AscendC::LocalTensor<float> sLocal = inQue.AllocTensor<float>();
                AscendC::DataCopy(sLocal, scoresGt[tileBase], tileAlign);
                inQue.EnQue<float>(sLocal);
                sLocal = inQue.DeQue<float>();
                AscendC::DataCopy(sortBuff, sLocal, tileAlign);
                AscendC::PipeBarrier<PIPE_V>();
                inQue.FreeTensor(sLocal);

                AscendC::LocalTensor<int32_t> iLocal = inQue.AllocTensor<int32_t>();
                AscendC::DataCopy(iLocal, idxGt[tileBase], tileAlign);
                inQue.EnQue<int32_t>(iLocal);
                iLocal = inQue.DeQue<int32_t>();
                AscendC::DataCopy(sortBuff[tileAlign].template ReinterpretCast<int32_t>(), iLocal, tileAlign);
                AscendC::PipeBarrier<PIPE_V>();
                inQue.FreeTensor(iLocal);

                AscendC::LocalTensor<float> tmpSortBuf = sortBuff[2 * tileAlign];
                QLIV2ServiceVec::SortAll(sortBuff, tmpSortBuf, tileAlign);
                AscendC::PipeBarrier<PIPE_V>();
                QLIV2ServiceVec::MergeSort(accUb, tWidth, sortBuff, tileAlign, tmpSortBuf);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::LocalTensor<uint32_t> outIdxLocal = outQue.AllocTensor<uint32_t>();
            AscendC::Extract(sortBuff, outIdxLocal, accUb, tWidth / 32U);
            AscendC::PipeBarrier<PIPE_V>();
            outQue.EnQue<uint32_t>(outIdxLocal);
            outIdxLocal = outQue.DeQue<uint32_t>();
            AscendC::DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(topkCnt * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPad(outGt, outIdxLocal.template ReinterpretCast<int32_t>(), copyOutParams);
            outQue.FreeTensor(outIdxLocal);
        }
    };

    ICPU_RUN_KF(oracleFn, 1, accInitGm.get(), tileScoresGm.get(), tileIdxGm.get(), tileMetaGm.get(), outIdxGm.get());
    int32_t* outPtr = reinterpret_cast<int32_t*>(outIdxGm.get());
    return std::vector<int32_t>(outPtr, outPtr + topk);
}

void VerifyTopkRowMatchesRef(const std::vector<int32_t>& outRow, const std::vector<int32_t>& tokenLevels,
                             const std::vector<int32_t>& candRow, uint32_t s2, uint32_t topk, int32_t idxOffset = 0)
{
    ASSERT_EQ(outRow.size(), topk);
    std::vector<bool> isHit = BuildCandMaskRef(candRow, s2);

    std::vector<std::pair<int32_t, int32_t>> expectedRanks;
    expectedRanks.reserve(s2);
    for (uint32_t i = 0; i < s2; ++i) {
        // Hit blocks keep integer score (1000 + lvl); miss blocks tie uniformly at NEG_HUGE (rankKey = 0)
        int32_t rankKey = isHit[i] ? (1000 + tokenLevels[i]) : 0;
        expectedRanks.emplace_back(rankKey, static_cast<int32_t>(i));
    }
    std::sort(expectedRanks.begin(), expectedRanks.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    uint32_t validExpected = std::min(s2, topk);
    int32_t cutoffRankKey = validExpected > 0 ? expectedRanks[validExpected - 1].first : -1;

    std::set<int32_t> seen;
    int32_t prevKey = std::numeric_limits<int32_t>::max();
    for (uint32_t pos = 0; pos < topk; ++pos) {
        int32_t val = outRow[pos];
        if (pos >= validExpected) {
            EXPECT_EQ(val, -1) << "Expected -1 pad at slot " << pos;
            continue;
        }
        int32_t rawIdx = val - idxOffset;
        ASSERT_GE(rawIdx, 0) << "Unexpected negative index at slot " << pos;
        ASSERT_LT(static_cast<uint32_t>(rawIdx), s2) << "Out of range index at slot " << pos;
        EXPECT_TRUE(seen.insert(rawIdx).second) << "Duplicate index " << rawIdx << " at slot " << pos;

        int32_t rankKey = isHit[rawIdx] ? (1000 + tokenLevels[rawIdx]) : 0;
        EXPECT_EQ(rankKey, expectedRanks[pos].first)
            << "Rank key mismatch at slot " << pos << " (idx " << rawIdx << ")";
        EXPECT_GE(rankKey, cutoffRankKey)
            << "Index " << rawIdx << " rankKey " << rankKey << " < cutoff " << cutoffRankKey;
        EXPECT_LE(rankKey, prevKey) << "Result not sorted descending at slot " << pos;
        prevKey = rankKey;
    }
}
} // namespace

class ExpQuantSparseLightningIndexerKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ExpQuantSparseLightningIndexerKernelTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ExpQuantSparseLightningIndexerKernelTest TearDown" << std::endl;
    }
};

TEST_F(ExpQuantSparseLightningIndexerKernelTest, MultiQuery_VariedCands_TailTile_Topk512)
{
    QsliRunParams p;
    p.s1 = 4;
    p.s2 = 2600; // Tile 0: [0, 2048), non-divisible tail Tile 1: [2048, 2600)
    p.topk = 512;
    p.tokenLevels.resize(p.s2);
    for (uint32_t i = 0; i < p.s2; ++i) {
        p.tokenLevels[i] = static_cast<int32_t>(i % 50U);
    }

    p.candBlocks.assign(p.s1 * kCandTopkBlocks, -1);
    // Query 0: unsorted + duplicate candidate blocks spanning tile 0 and tail tile 1 (and tail block 324)
    std::vector<int32_t> q0 = {324, 320, 256, 255, 10, 0, 320, 255, 15, 257, 258, 259, 260, 261};
    for (int32_t b = 20; b < 90; ++b) {
        q0.push_back(b);
    }
    std::copy(q0.begin(), q0.end(), p.candBlocks.begin() + 0 * kCandTopkBlocks);

    // Query 1: candidates strictly in tile 1 (hi == lo empty range in tile 0!)
    std::vector<int32_t> q1;
    for (int32_t b = 256; b < 325; ++b) {
        q1.push_back(b);
    }
    std::copy(q1.begin(), q1.end(), p.candBlocks.begin() + 1 * kCandTopkBlocks);

    // Query 2: zero valid candidates (all -1): every token degraded, still outputs top 512 reachable tokens
    // Query 3: OOB + negative candidates mixed with valid tile 0/1 blocks
    std::vector<int32_t> q3 = {99999, -2, 324, 300, 1, 2, 3, 4};
    for (int32_t b = 100; b < 180; ++b) {
        q3.push_back(b);
    }
    std::copy(q3.begin(), q3.end(), p.candBlocks.begin() + 3 * kCandTopkBlocks);

    std::vector<int32_t> out = RunKernelCase(p);
    for (uint32_t row = 0; row < p.s1; ++row) {
        std::vector<int32_t> outRow(out.begin() + row * p.topk, out.begin() + (row + 1) * p.topk);
        std::vector<int32_t> candRow(p.candBlocks.begin() + row * kCandTopkBlocks,
                                     p.candBlocks.begin() + (row + 1) * kCandTopkBlocks);
        VerifyTopkRowMatchesRef(outRow, p.tokenLevels, candRow, p.s2, p.topk);
    }
}

TEST_F(ExpQuantSparseLightningIndexerKernelTest, TieBreak_AtRank512_IntraAndCrossTile_Topk512)
{
    QsliRunParams p;
    p.s1 = 4;
    p.s2 = 2600;
    p.topk = 512;
    p.tokenLevels.assign(p.s2, 1);

    // 200 high tokens in tile 0 ([0..199]) with level 20
    for (uint32_t i = 0; i < 200; ++i) {
        p.tokenLevels[i] = 20;
    }
    // 240 tie tokens in tile 0 ([200..439]) and 160 tie tokens in tile 1 ([2048..2207]) with level 10
    for (uint32_t i = 200; i < 440; ++i) {
        p.tokenLevels[i] = 10;
    }
    for (uint32_t i = 2048; i < 2208; ++i) {
        p.tokenLevels[i] = 10;
    }
    // Separate intra-tile-only >512 tie region in tile 0 ([800..1439]) with level 10 vs query 1 candidates
    for (uint32_t i = 800; i < 1440; ++i) {
        p.tokenLevels[i] = 10;
    }

    p.candBlocks.assign(p.s1 * kCandTopkBlocks, -1);
    // Query 0: covers blocks [0..60] (tile 0) + [256..280] (tile 1) -> tie group spans tile 0 & tile 1 across 512!
    for (int32_t b = 0; b <= 60; ++b) {
        p.candBlocks[0 * kCandTopkBlocks + b] = b;
    }
    for (int32_t b = 256; b <= 280; ++b) {
        p.candBlocks[0 * kCandTopkBlocks + 61 + (b - 256)] = b;
    }
    // Query 1: >512 tie tokens strictly inside tile 0 ([100..179] = tokens [800..1439]) + tile 1 level-1 [276..285]
    for (int32_t b = 100; b <= 179; ++b) {
        p.candBlocks[1 * kCandTopkBlocks + (b - 100)] = b;
    }
    for (int32_t b = 276; b <= 285; ++b) {
        p.candBlocks[1 * kCandTopkBlocks + 80 + (b - 276)] = b;
    }

    std::vector<int32_t> out = RunKernelCase(p);
    for (uint32_t row = 0; row < p.s1; ++row) {
        std::vector<int32_t> outRow(out.begin() + row * p.topk, out.begin() + (row + 1) * p.topk);
        std::vector<int32_t> candRow(p.candBlocks.begin() + row * kCandTopkBlocks,
                                     p.candBlocks.begin() + (row + 1) * kCandTopkBlocks);
        VerifyTopkRowMatchesRef(outRow, p.tokenLevels, candRow, p.s2, p.topk);
    }

    // Compare full index vectors (including exact ties) against untrimmed full-tile MergeSort oracle
    for (uint32_t row : {0U, 1U}) {
        std::vector<int32_t> outRow(out.begin() + row * p.topk, out.begin() + (row + 1) * p.topk);
        std::vector<int32_t> candRow(p.candBlocks.begin() + row * kCandTopkBlocks,
                                     p.candBlocks.begin() + (row + 1) * kCandTopkBlocks);
        std::vector<int32_t> untrimmedRef = RunUntrimmedMergeOracle(p.tokenLevels, candRow, p.s2, p.topk);
        ASSERT_EQ(outRow.size(), untrimmedRef.size());
        for (uint32_t pos = 0; pos < p.topk; ++pos) {
            EXPECT_EQ(outRow[pos], untrimmedRef[pos]) << "Tie-break index mismatch on row " << row << " slot " << pos;
        }
    }

    // Explicitly assert src1-first cross-tile tie preference on Query 0 (tile 1 [2048..2207]=160 vs tile 0
    // [200..439]=152)
    uint32_t tile0Tier10 = 0;
    uint32_t tile1Tier10 = 0;
    for (int32_t idx : std::vector<int32_t>(out.begin(), out.begin() + p.topk)) {
        if (idx >= 200 && idx < 440) {
            ++tile0Tier10;
        } else if (idx >= 2048 && idx < 2208) {
            ++tile1Tier10;
        }
    }
    EXPECT_EQ(tile0Tier10, 152U);
    EXPECT_EQ(tile1Tier10, 160U);
}

TEST_F(ExpQuantSparseLightningIndexerKernelTest, Topk1024_RegressionGuard_PreservesItemsBeyond512)
{
    QsliRunParams p;
    p.s1 = 4;
    p.s2 = 2600;
    p.topk = 1024;
    p.tokenLevels.assign(p.s2, 1);

    // Tile 0 has 900 high-scoring candidate tokens (level 25), Tile 1 has 200 lower-scoring tokens (level 15).
    // If mergeSrcLen were mistakenly trimmed to 512 for topk == 1024, ranks [512..899] would be lost!
    for (uint32_t i = 0; i < 900; ++i) {
        p.tokenLevels[i] = 25;
    }
    for (uint32_t i = 2048; i < 2248; ++i) {
        p.tokenLevels[i] = 15;
    }

    p.candBlocks.assign(p.s1 * kCandTopkBlocks, -1);
    for (uint32_t row = 0; row < p.s1; ++row) {
        int32_t pos = 0;
        for (int32_t b = 0; b < 120; ++b) {
            p.candBlocks[row * kCandTopkBlocks + (pos++)] = b;
        }
        for (int32_t b = 256; b < 290; ++b) {
            p.candBlocks[row * kCandTopkBlocks + (pos++)] = b;
        }
    }

    std::vector<int32_t> out = RunKernelCase(p);
    for (uint32_t row = 0; row < p.s1; ++row) {
        std::vector<int32_t> outRow(out.begin() + row * p.topk, out.begin() + (row + 1) * p.topk);
        std::vector<int32_t> candRow(p.candBlocks.begin() + row * kCandTopkBlocks,
                                     p.candBlocks.begin() + (row + 1) * kCandTopkBlocks);
        VerifyTopkRowMatchesRef(outRow, p.tokenLevels, candRow, p.s2, p.topk);
        uint32_t tile0HighCount = 0;
        for (int32_t idx : outRow) {
            if (idx >= 0 && idx < 900) {
                ++tile0HighCount;
            }
        }
        EXPECT_EQ(tile0HighCount, 900U) << "Row " << row << " lost items beyond 512 under topk=1024!";
    }
}

TEST_F(ExpQuantSparseLightningIndexerKernelTest, ShortSeqLessThan512_NegativeOnePad)
{
    // Note: pre-existing ProcessVec1/ProcessLD offset addition (Adds idx, rowOff) shifts -1 pads by rowOff
    // when s2 < sparseCount && output_idx_offset != 0; kept unchanged for #7252 equivalence with origin/master.
    // Zero-offset padding and non-zero offset (with s2 >= sparseCount) are therefore tested separately below.
    QsliRunParams p;
    p.s1 = 4;
    p.s2 = 300;
    p.topk = 512;
    p.tokenLevels.resize(p.s2);
    for (uint32_t i = 0; i < p.s2; ++i) {
        p.tokenLevels[i] = static_cast<int32_t>(i % 32U);
    }
    // Give the partially populated final block 37 (tokens [296..299]) the highest level 60
    for (uint32_t i = 296; i < p.s2; ++i) {
        p.tokenLevels[i] = 60;
    }

    p.candBlocks.assign(p.s1 * kCandTopkBlocks, -1);
    for (int32_t b = 0; b < 10; ++b) {
        p.candBlocks[0 * kCandTopkBlocks + b] = b;
    }
    p.candBlocks[0 * kCandTopkBlocks + 10] = 37;

    std::vector<int32_t> out = RunKernelCase(p);
    for (uint32_t row = 0; row < p.s1; ++row) {
        std::vector<int32_t> outRow(out.begin() + row * p.topk, out.begin() + (row + 1) * p.topk);
        std::vector<int32_t> candRow(p.candBlocks.begin() + row * kCandTopkBlocks,
                                     p.candBlocks.begin() + (row + 1) * kCandTopkBlocks);
        VerifyTopkRowMatchesRef(outRow, p.tokenLevels, candRow, p.s2, p.topk);
    }
    std::set<int32_t> top4(out.begin(), out.begin() + 4);
    EXPECT_EQ(top4, (std::set<int32_t>{296, 297, 298, 299}));
}

TEST_F(ExpQuantSparseLightningIndexerKernelTest, OutputIdxOffset_And_MultiCoreLD_Topk512)
{
    QsliRunParams p;
    p.s1 = 4;
    p.s2 = 4096;
    p.topk = 512;
    p.usedCoreNum = 2;
    p.useIdxOffset = true;
    ASSERT_GE(p.s2, p.topk); // See ShortSeqLessThan512 note on pre-existing sentinel offset arithmetic
    p.idxOffsetVals = {100, 200, 300, 400};
    p.tokenLevels.resize(p.s2);
    for (uint32_t i = 0; i < p.s2; ++i) {
        p.tokenLevels[i] = static_cast<int32_t>(i % 40U);
    }

    p.candBlocks.assign(p.s1 * kCandTopkBlocks, -1);
    for (uint32_t row = 0; row < p.s1; ++row) {
        int32_t pos = 0;
        for (int32_t b = 0; b < 64; ++b) {
            p.candBlocks[row * kCandTopkBlocks + (pos++)] = b;
        }
        for (int32_t b = 256; b < 320; ++b) {
            p.candBlocks[row * kCandTopkBlocks + (pos++)] = b;
        }
    }

    std::vector<int32_t> out = RunKernelCase(p);
    for (uint32_t row = 0; row < p.s1; ++row) {
        std::vector<int32_t> outRow(out.begin() + row * p.topk, out.begin() + (row + 1) * p.topk);
        std::vector<int32_t> candRow(p.candBlocks.begin() + row * kCandTopkBlocks,
                                     p.candBlocks.begin() + (row + 1) * kCandTopkBlocks);
        VerifyTopkRowMatchesRef(outRow, p.tokenLevels, candRow, p.s2, p.topk, p.idxOffsetVals[row]);
    }
}

TEST_F(ExpQuantSparseLightningIndexerKernelTest, LargeCandidateBlockIds_AboveFp32ExactRange_Topk512)
{
    // Regression test around 2^24 = 16,777,216 where fp32 rounds consecutive odd integers (B+1 -> B, B+255 -> B+256).
    // Spans tiles [0..1), 65535 ([B-256..B-1]), 65536 ([B..B+255]), and 65537 ([B+256..B+257]) via 4-core metadata +
    // QLD.
    constexpr int32_t kBoundaryBlk = 16777216;
    QsliRunParams p;
    p.s1 = 2;
    p.s2 = 65537U * 2048U + 16U; // 134,219,792 tokens = 8,388,737 PA blocks of size 16
    p.topk = 512;
    p.usedCoreNum = 4;
    p.useCustomKvPool = true;
    p.startTileIdx = 65535U;
    p.customPhysBlocks = 6U;
    const uint32_t maxBlocks = (p.s2 + kBlockSize - 1U) / kBlockSize;
    p.customBlockTable.assign(maxBlocks, 0);
    // PA blocks map 2 candidate blocks each: [8388607]=(B-2, B-1), [8388608]=(B, B+1), [8388609]=(B+2, B+3),
    // [8388735]=(B+254, B+255), [8388736]=(B+256, B+257); all others point to physical block 0 (level 5).
    p.customBlockTable[8388607U] = 1;
    p.customBlockTable[8388608U] = 2;
    p.customBlockTable[8388609U] = 3;
    p.customBlockTable[8388735U] = 4;
    p.customBlockTable[8388736U] = 5;

    p.customPhysLevels.assign(p.customPhysBlocks * kBlockSize, 5);
    auto setHalfBlockLevel = [&](uint32_t physBlk, uint32_t halfIdx, int32_t lvl) {
        for (uint32_t i = 0; i < 8U; ++i) {
            p.customPhysLevels[physBlk * kBlockSize + halfIdx * 8U + i] = lvl;
        }
    };
    setHalfBlockLevel(1U, 0U, 60); // Non-candidate B-2 trap
    setHalfBlockLevel(1U, 1U, 40); // Candidate B-1 (16,777,215, tile 65535 upper edge)
    setHalfBlockLevel(2U, 0U, 10); // Candidate B   (16,777,216)
    setHalfBlockLevel(2U, 1U, 50); // Candidate B+1 (16,777,217, fp32 aliases to B)
    setHalfBlockLevel(3U, 0U, 20); // Candidate B+2 (16,777,218)
    setHalfBlockLevel(3U, 1U, 15); // Candidate B+3 (16,777,219, fp32 aliases to B+4)
    setHalfBlockLevel(4U, 0U, 60); // Non-candidate B+254 trap
    setHalfBlockLevel(4U, 1U, 45); // Candidate B+255 (16,777,471, fp32 aliases to B+256 = tileEnd)
    setHalfBlockLevel(5U, 0U, 60); // Non-candidate B+256 trap

    p.candBlocks.assign(p.s1 * kCandTopkBlocks, -1);
    // Row 0: 2042 small IDs + [B-1, B, B+1, B+2, B+3, B+255]
    for (int32_t i = 0; i < 2042; ++i) {
        p.candBlocks[0 * kCandTopkBlocks + i] = i;
    }
    const std::array<int32_t, 6> row0Hi = {kBoundaryBlk - 1, kBoundaryBlk,     kBoundaryBlk + 1,
                                           kBoundaryBlk + 2, kBoundaryBlk + 3, kBoundaryBlk + 255};
    std::copy(row0Hi.begin(), row0Hi.end(), p.candBlocks.begin() + 2042);

    // Row 1: selects 62 ordinary tile-0 blocks (0..61 = 496 lvl-5 tokens) plus [B-1, B+255] = 512 exact candidates;
    // any erroneous promotion among B/B+1/B+2/B+3/B+254/B+256 strictly outscores lvl 5 and displaces [0..495]
    for (int32_t i = 0; i < 62; ++i) {
        p.candBlocks[1 * kCandTopkBlocks + i] = i;
    }
    p.candBlocks[1 * kCandTopkBlocks + 62] = kBoundaryBlk - 1;
    p.candBlocks[1 * kCandTopkBlocks + 63] = kBoundaryBlk + 255;

    std::vector<int32_t> out = RunKernelCase(p);
    auto checkRangeSet = [](const std::vector<int32_t>& slice, int32_t expectedStart) {
        std::set<int32_t> actual(slice.begin(), slice.end());
        std::set<int32_t> expected;
        for (int32_t off = 0; off < 8; ++off) {
            expected.insert(expectedStart + off);
        }
        EXPECT_EQ(actual, expected) << "Expected token range starting at " << expectedStart;
    };

    // Row 0 ranking: B+1 (lvl 50), B+255 (lvl 45), B-1 (lvl 40), B+2 (lvl 20), B+3 (lvl 15), B (lvl 10)
    std::vector<int32_t> r0(out.begin(), out.begin() + p.topk);
    checkRangeSet(std::vector<int32_t>(r0.begin() + 0, r0.begin() + 8), (kBoundaryBlk + 1) * 8);
    checkRangeSet(std::vector<int32_t>(r0.begin() + 8, r0.begin() + 16), (kBoundaryBlk + 255) * 8);
    checkRangeSet(std::vector<int32_t>(r0.begin() + 16, r0.begin() + 24), (kBoundaryBlk - 1) * 8);
    checkRangeSet(std::vector<int32_t>(r0.begin() + 24, r0.begin() + 32), (kBoundaryBlk + 2) * 8);
    checkRangeSet(std::vector<int32_t>(r0.begin() + 32, r0.begin() + 40), (kBoundaryBlk + 3) * 8);
    checkRangeSet(std::vector<int32_t>(r0.begin() + 40, r0.begin() + 48), kBoundaryBlk * 8);

    // Non-candidates B-2, B+254, B+256 had level 60 and must never enter top 48
    std::set<int32_t> r0Top48(r0.begin(), r0.begin() + 48);
    EXPECT_EQ(r0Top48.size(), 48U);

    // Row 1 ranking: B+255 (lvl 45), B-1 (lvl 40), followed by exact 496 tokens [0..495] (lvl 5)
    std::vector<int32_t> r1(out.begin() + p.topk, out.begin() + 2 * p.topk);
    checkRangeSet(std::vector<int32_t>(r1.begin() + 0, r1.begin() + 8), (kBoundaryBlk + 255) * 8);
    checkRangeSet(std::vector<int32_t>(r1.begin() + 8, r1.begin() + 16), (kBoundaryBlk - 1) * 8);
    std::set<int32_t> r1Tail(r1.begin() + 16, r1.end());
    std::set<int32_t> expectedTail;
    for (int32_t tok = 0; tok < 496; ++tok) {
        expectedTail.insert(tok);
    }
    EXPECT_EQ(r1Tail, expectedTail) << "Row 1 tail displaced by unexpectedly promoted high candidate or trap";
}
