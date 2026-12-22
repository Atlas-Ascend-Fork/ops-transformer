/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file inplace_rope_regbase_tiling_bab.cc
 * \brief
 */

#include <limits>
#include "inplace_partial_rotary_mul_tiling.h"

namespace optiling {
constexpr uint64_t ROPE_BAB_TILING_PRIORITY = 20000;
constexpr uint32_t MIN_UB_LOAD_D_NUM = 4; // x, y或in, cos输入开doubleBuffer
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr int64_t MAX_COPY_BLOCK_COUNT = 4095;
constexpr size_t WORK_SPACE_SIZE = static_cast<size_t>(16) * 1024 * 1024;
constexpr int64_t TILING_KEY_BAB = 20020;
constexpr int64_t TILING_KEY_BAB_BF16_FP32 = 20120;
constexpr int64_t TILING_KEY_BAB_FP16_FP32 = 20220;
// HALF BAB kernel 峰值并行存活 4 个 X/Y 槽（X、Y 各双缓冲）和 2 个 COS/SIN 槽。
constexpr int64_t BAB_XY_BUFFER_SLOTS = 4;
constexpr int64_t BAB_COS_SIN_BUFFER_SLOTS = 2;

namespace {
// 按峰值并行存活槽数将 UB 总空间折算到每个 S 行：
// 峰值占用 = rowBytes * S * (BAB_XY_BUFFER_SLOTS * B * N + BAB_COS_SIN_BUFFER_SLOTS)。
int64_t CalculateHalfBabBytesPerS(int64_t rowBytes, int64_t factorB, int64_t factorN)
{
    __int128 bytesPerS = static_cast<__int128>(rowBytes) *
                         (BAB_XY_BUFFER_SLOTS * static_cast<__int128>(factorB) * factorN + BAB_COS_SIN_BUFFER_SLOTS);
    if (bytesPerS <= 0 || bytesPerS > std::numeric_limits<int64_t>::max()) {
        return 0;
    }
    return static_cast<int64_t>(bytesPerS);
}

bool PlanHalfBabUb(int64_t ubSize, int64_t rowBytes, int64_t totalB, int64_t totalS, int64_t totalN, int64_t& factorB,
                   int64_t& factorS, int64_t& factorN)
{
    factorB = 0;
    factorS = 0;
    factorN = 0;
    int64_t bestRows = 0;
    int64_t maxFactorN = std::min(totalN, MAX_COPY_BLOCK_COUNT);
    for (int64_t candidateN = maxFactorN; candidateN >= 1; --candidateN) {
        // 仅当全部 N 头都驻留时才允许多个 B 行共用一个描述符，否则保持 B=1。
        int64_t maxFactorB = (candidateN == totalN) ? std::min(totalB, MAX_COPY_BLOCK_COUNT / candidateN) : 1;
        for (int64_t candidateB = maxFactorB; candidateB >= 1; --candidateB) {
            int64_t bytesPerS = CalculateHalfBabBytesPerS(rowBytes, candidateB, candidateN);
            if (bytesPerS <= 0 || bytesPerS > ubSize) {
                continue;
            }
            int64_t maxSByCopy = MAX_COPY_BLOCK_COUNT / (candidateB * candidateN);
            int64_t maxSByUb = ubSize / bytesPerS;
            int64_t candidateS = std::min(totalS, std::min(maxSByCopy, maxSByUb));
            if (candidateS < 1) {
                continue;
            }
            int64_t candidateRows = candidateB * candidateS * candidateN;
            if (candidateRows > bestRows || (candidateRows == bestRows && candidateB > factorB)) {
                bestRows = candidateRows;
                factorB = candidateB;
                factorS = candidateS;
                factorN = candidateN;
            }
        }
    }
    return bestRows > 0;
}
} // namespace

ge::graphStatus InplacePartialRopeRegBaseTilingClassBAB::DoOpTiling()
{
    ubSize_ = aicoreParams_.ubSize;
    coreNum_ = aicoreParams_.blockDim;
    ge::graphStatus status = SplitUb();
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "SplitUb failed, rc=%d", static_cast<int>(status));
        return status;
    }
    status = SplitCore();
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "SplitCore failed, rc=%d", static_cast<int>(status));
        return status;
    }
    if (rotaryMode_ == InplacePartialRotaryPosEmbeddingMode::HALF) {
        const uint32_t typeSize = ge::GetSizeByDataType(dtype_);
        const uint32_t cosTypeSize = ge::GetSizeByDataType(context_->GetInputDesc(1)->GetDataType());
        const bool useHalfBatchedPath =
            typeSize == cosTypeSize && typeSize != sizeof(float) && (sliceStart_ == 0 || sliceEnd_ == d_);
        if (useHalfBatchedPath) {
            const int64_t dAlignX = CeilAlign(sliceLength_ * typeSize / dSplitCoef_, blockSize_) * dSplitCoef_;
            OP_CHECK_IF(
                !PlanHalfBabUb(ubSize_, dAlignX, blockFactorB_, blockFactorS_, n_, ubFactorB_, ubFactorS_, ubFactorN_),
                OP_LOGE(context_->GetNodeName(),
                        "No valid HALF BAB tile fits UB: ubSize=%ld, rowBytes=%ld, B=%ld, S=%ld, N=%ld.", ubSize_,
                        dAlignX, blockFactorB_, blockFactorS_, n_),
                return ge::GRAPH_FAILED);
            ubLoopNumN_ = CeilDiv(n_, ubFactorN_);
            ubTailFactorN_ = (n_ % ubFactorN_ == 0) ? ubFactorN_ : n_ % ubFactorN_;
        }
    }
    if (blockNumB_ * blockNumS_ > coreNum_) {
        OP_LOGE(context_->GetNodeName(), "split coreNum [%ld] larger than coreNum [%ld]", blockNumB_ * blockNumS_,
                coreNum_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InplacePartialRopeRegBaseTilingClassBAB::SplitCore()
{
    // 尝试先对B分核，再尝试优先对S分核，比较二者切分之后的总核数
    auto blockFactorB1 = CeilDiv(b_, coreNum_);
    auto blockNumB1 = CeilDiv(b_, blockFactorB1);
    if (blockNumB1 == 0) {
        OP_LOGE(context_->GetNodeName(), "InplacePartialRopeRegBaseTilingClassBAB SplitCore error, blockNumB1 == 0");
        return ge::GRAPH_FAILED;
    }
    auto blockNumS1 = std::min(coreNum_ / blockNumB1, s_);
    auto blockFactorS1 = CeilDiv(s_, blockNumS1);
    blockNumS1 = CeilDiv(s_, blockFactorS1);
    auto usedCoreNum1 = blockNumB1 * blockNumS1;

    auto blockFactorS2 = CeilDiv(s_, coreNum_);
    auto blockNumS2 = CeilDiv(s_, blockFactorS2);
    if (blockNumS2 == 0) {
        OP_LOGE(context_->GetNodeName(), "InplacePartialRopeRegBaseTilingClassBAB SplitCore error, blockNumS2 == 0");
        return ge::GRAPH_FAILED;
    }
    auto blockNumB2 = std::min(coreNum_ / blockNumS2, b_);
    auto blockFactorB2 = CeilDiv(b_, blockNumB2);
    blockNumB2 = CeilDiv(b_, blockFactorB2);
    auto usedCoreNum2 = blockNumB2 * blockNumS2;

    // ubFactorS 很小的时候，选择核数多的，ubFactorS大于blockFactorS时， 综合考虑分核和UB切分
    auto ubFactorS1 = std::min(ubFactorS_, blockFactorS1);
    auto ubFactorS2 = std::min(ubFactorS_, blockFactorS2);
    if (usedCoreNum1 * ubFactorS1 >= usedCoreNum2 * ubFactorS2) {
        blockNumB_ = blockNumB1;
        blockFactorB_ = blockFactorB1;
        blockNumS_ = blockNumS1;
        blockFactorS_ = blockFactorS1;
        usedCoreNum_ = usedCoreNum1;
        ubFactorS_ = ubFactorS1;
    } else {
        blockNumB_ = blockNumB2;
        blockFactorB_ = blockFactorB2;
        blockNumS_ = blockNumS2;
        blockFactorS_ = blockFactorS2;
        usedCoreNum_ = usedCoreNum2;
        ubFactorS_ = ubFactorS2;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InplacePartialRopeRegBaseTilingClassBAB::SplitUb()
{
    uint32_t typeSize = ge::GetSizeByDataType(dtype_);
    auto cosDtype = context_->GetInputDesc(1)->GetDataType();
    uint32_t cosTypeSize = ge::GetSizeByDataType(cosDtype);

    // For mixed precision (x is BF16/FP16, cos/sin is FP32):
    // UB needs to store: x(dtype_), cos(float32), sin(float32), output(dtype_)
    // In mixed precision case, cos/sin use 4 bytes, x uses 2 bytes
    int64_t dAlignX = CeilAlign(sliceLength_ * typeSize / dSplitCoef_, blockSize_) * dSplitCoef_;
    int64_t dAlignCosSin = CeilAlign(sliceLength_ * cosTypeSize / dSplitCoef_, blockSize_) * dSplitCoef_;

    const bool useHalfBatchedPath = rotaryMode_ == InplacePartialRotaryPosEmbeddingMode::HALF &&
                                    typeSize == cosTypeSize && typeSize != sizeof(float) &&
                                    (sliceStart_ == 0 || sliceEnd_ == d_);
    if (useHalfBatchedPath) {
        OP_CHECK_IF(!PlanHalfBabUb(ubSize_, dAlignX, b_, s_, n_, ubFactorB_, ubFactorS_, ubFactorN_),
                    OP_LOGE(context_->GetNodeName(),
                            "No valid HALF BAB tile fits UB: ubSize=%ld, rowBytes=%ld, B=%ld, S=%ld, N=%ld.", ubSize_,
                            dAlignX, b_, s_, n_),
                    return ge::GRAPH_FAILED);
        ubLoopNumN_ = CeilDiv(n_, ubFactorN_);
        ubTailFactorN_ = (n_ % ubFactorN_ == 0) ? ubFactorN_ : n_ % ubFactorN_;
        return ge::GRAPH_SUCCESS;
    }

    // Total buffer needed per element: x buffer + cos buffer + sin buffer + output buffer
    // For double buffer mode, need to multiply by DOUBLE_BUFFER
    // x/y queue double buffer + cos/sin queue double buffer
    int64_t totalDAlign = dAlignX * DOUBLE_BUFFER + dAlignCosSin * DOUBLE_BUFFER;

    int64_t canLoadDNum = FloorDiv(ubSize_, totalDAlign);
    if (canLoadDNum < MIN_UB_LOAD_D_NUM) {
        OP_LOGE(context_->GetNodeName(), "ubSize_ can't load enough d_, d_ = %ld.", d_);
        return ge::GRAPH_FAILED;
    }
    canLoadDNum = canLoadDNum / MIN_UB_LOAD_D_NUM;
    int64_t ubLoopNum = CeilDiv(n_, (canLoadDNum - 1));
    ubFactorN_ = std::min(CeilDiv(n_, ubLoopNum), MAX_COPY_BLOCK_COUNT / dSplitCoef_);
    ubLoopNumN_ = CeilDiv(n_, ubFactorN_);
    if (ubFactorN_ == 0) {
        OP_LOGE(context_->GetNodeName(), "InplacePartialRopeRegBaseTilingClassBAB SplitUb error, ubFactorN_ == 0");
        return ge::GRAPH_FAILED;
    }
    ubTailFactorN_ = (n_ % ubFactorN_ == 0) ? ubFactorN_ : n_ % ubFactorN_;
    int64_t ubFactorS = FloorDiv(canLoadDNum, n_ + 1);
    ubFactorS_ = (ubFactorS == 0) ? 1 : ubFactorS;

    return ge::GRAPH_SUCCESS;
}

void InplacePartialRopeRegBaseTilingClassBAB::PrintTilingData()
{
    OP_LOGI(context_->GetNodeName(),
            "InplacePartialRopeRegBaseTilingClassBAB tilingData: useCoreNum is %ld,"
            "B is %ld, CosB is %ld, S is %ld, D is %ld, N is %ld, blockNumB %ld,"
            "blockFactorB_ is %ld, blockNumS %ld, blockFactorS is %ld, ubLoopNumS is %ld,"
            "ubFactorS is %ld, ubTailFactorS %ld, ubLoopNumB is %ld, ubFactorB is %ld,"
            "ubTailFactorB is %ld, ubLoopNumN is %ld, ubFactorN is %ld, ubTailFactorN is %ld,"
            "rotaryMode is %ld, tilingKey is %ld, sliceStart is %ld, sliceEnd is %ld, sliceLength is %ld",
            usedCoreNum_, tilingData_.get_B(), tilingData_.get_CosB(), tilingData_.get_S(), tilingData_.get_D(),
            tilingData_.get_N(), tilingData_.get_blockNumB(), tilingData_.get_blockFactorB(),
            tilingData_.get_blockNumS(), tilingData_.get_blockFactorS(), tilingData_.get_ubLoopNumS(),
            tilingData_.get_ubFactorS(), tilingData_.get_ubTailFactorS(), tilingData_.get_ubLoopNumB(),
            tilingData_.get_ubFactorB(), tilingData_.get_ubTailFactorB(), tilingData_.get_ubLoopNumN(),
            tilingData_.get_ubFactorN(), tilingData_.get_ubTailFactorN(), tilingData_.get_rotaryMode(), tilingKey_,
            tilingData_.get_sliceStart(), tilingData_.get_sliceEnd(), tilingData_.get_sliceLength());
    return;
}

ge::graphStatus InplacePartialRopeRegBaseTilingClassBAB::PostTiling()
{
    tilingData_.set_B(b_);
    tilingData_.set_CosB(0);
    tilingData_.set_S(s_);
    tilingData_.set_D(d_);
    tilingData_.set_N(n_);
    tilingData_.set_blockNumB(blockNumB_);
    tilingData_.set_blockFactorB(blockFactorB_);
    tilingData_.set_blockNumS(blockNumS_);
    tilingData_.set_blockFactorS(blockFactorS_);
    tilingData_.set_ubLoopNumS(ubLoopNumS_);
    tilingData_.set_ubFactorS(ubFactorS_);
    tilingData_.set_ubTailFactorS(ubTailFactorS_);
    tilingData_.set_ubLoopNumB(ubLoopNumB_);
    tilingData_.set_ubFactorB(ubFactorB_);
    tilingData_.set_ubTailFactorB(ubTailFactorB_);
    tilingData_.set_ubLoopNumN(ubLoopNumN_);
    tilingData_.set_ubFactorN(ubFactorN_);
    tilingData_.set_ubTailFactorN(ubTailFactorN_);
    tilingData_.set_rotaryMode(static_cast<int64_t>(rotaryMode_));
    tilingData_.set_sliceStart(static_cast<int64_t>(sliceStart_));
    tilingData_.set_sliceEnd(static_cast<int64_t>(sliceEnd_));
    tilingData_.set_sliceLength(static_cast<int64_t>(sliceLength_));
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    context_->SetBlockDim(usedCoreNum_);
    context_->SetTilingKey(tilingKey_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    workspaces[0] = WORK_SPACE_SIZE;
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t InplacePartialRopeRegBaseTilingClassBAB::GetTilingKey() const
{
    auto xDtype = context_->GetInputDesc(0)->GetDataType();
    auto cosDtype = context_->GetInputDesc(1)->GetDataType();
    if (xDtype == ge::DT_BF16 && cosDtype == ge::DT_FLOAT) {
        return TILING_KEY_BAB_BF16_FP32;
    } else if (xDtype == ge::DT_FLOAT16 && cosDtype == ge::DT_FLOAT) {
        return TILING_KEY_BAB_FP16_FP32;
    }

    return TILING_KEY_BAB;
}

} // namespace optiling
