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
 * \file mhc_sinkhorn_backward_tiling.cpp
 * \brief mhc_sinkhorn_backward_tiling
 */

#include <vector>
#include "util/platform_util.h"
#include "util/shape_util.h"
#include "platform/platform_info.h"
#include "log/log.h"
#include "mhc_sinkhorn_base_tiling.h"

using namespace AscendC;
namespace optiling {

constexpr int64_t BUFFER_NUM = 3;
constexpr int64_t DOUBLE_SIZE = 2;
constexpr int64_t VL_SIZE = 256;
constexpr int64_t MASK_BUFFER = 64;
constexpr int64_t MAX_BUFFER_BACKWARD = 256 * BUFFER_NUM; // backward kernel: temp/index/broadcast 各 256B
constexpr int64_t MAX_BUFFER_FORWARD = 256 * DOUBLE_SIZE; // forward kernel: 广播/gather 索引各 256B
constexpr int64_t NORM_OUT_QUE_DEPTH = 3; // forward kernel normOutQue_ 槽位（与 arch35.h TRIPLE_BUFFER 一致）

ge::graphStatus MhcSinkhornBaseTiling::BaseSplitCores(int64_t tSize, int64_t nSize, int64_t xDtypeSize,
                                                      MhcSinkhornSplitCoreInfo& splitInfo, int64_t outFlag)
{
    MhcSinkhornSplitCoreInfo forwardInfo;
    MhcSinkhornSplitCoreInfo backwardInfo;
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    int64_t totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    if (totalCoreNum <= 0) {
        OP_LOGE(context_, "Failed to get core num, totalCoreNum = %ld.", totalCoreNum);
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    // 预留 scratch 上界取前后向较大值（backward 768B），防止 BackwardSplitCore 的
    // 无符号减法下溢与 ForwardSplitCore 的负数除法路径
    if (ubSize <= static_cast<uint64_t>(MASK_BUFFER + MAX_BUFFER_BACKWARD)) {
        OP_LOGE(context_, "Failed to get ub size or ub size too small, ubSize = %lu.", ubSize);
        return ge::GRAPH_FAILED;
    }

    BackwardSplitCore(ubSize, totalCoreNum, tSize, nSize, xDtypeSize, backwardInfo);
    ForwardSplitCore(ubSize, totalCoreNum, tSize, nSize, xDtypeSize, outFlag, forwardInfo);
    splitInfo = forwardInfo.tUbFactor <= backwardInfo.tUbFactor ? forwardInfo : backwardInfo;
    return ge::GRAPH_SUCCESS;
}

int64_t MhcSinkhornBaseTiling::BackwardCalOccupySize(int64_t ubFactor, int64_t nSize, int64_t xDtypeSize)
{
    // UB分配：[(t n n + t n n + n t align_n + max(t align_n, n * align8(t))) * 4B] + 256 * 3 + 64 < 可用UB大小/2
    // 各队列均为单buffer大小，BackwardSplitCore中按double buffer整体除以2
    // gradInQueue: t n n
    // gradOutQueue: t n n
    // normInQueue: n t align_n
    // sumInQueue: max(t align_n, n * align8(t))
    // tempBuff: 256B
    // indexBuff: 256B
    // broadcastBuff: 256B
    // maskBuff: 64B
    int64_t ubBlock = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_));
    int64_t dataBlockNum = Ops::Base::FloorDiv(ubBlock, xDtypeSize);
    int64_t nAlignSize = Ops::Base::CeilAlign(nSize, dataBlockNum);

    int64_t inQueSize = Ops::Base::CeilAlign(ubFactor * nSize * nSize, dataBlockNum);
    int64_t outQueSize = Ops::Base::CeilAlign(ubFactor * nSize * nSize, dataBlockNum);
    int64_t normOutSize = Ops::Base::CeilAlign(ubFactor * nSize * nAlignSize, dataBlockNum);
    int64_t sumFlatSize = ubFactor * nAlignSize;
    int64_t sumPadSize = nSize * Ops::Base::CeilAlign(ubFactor, dataBlockNum);
    int64_t sumMaxPerBuf = sumFlatSize > sumPadSize ? sumFlatSize : sumPadSize;
    int64_t sumOutSize = Ops::Base::CeilAlign(sumMaxPerBuf, dataBlockNum);
    int64_t occupySize = (inQueSize + outQueSize + normOutSize + sumOutSize) * xDtypeSize;
    return occupySize;
}

void MhcSinkhornBaseTiling::BackwardSplitCore(uint64_t ubSize, int64_t totalCoreNum, int64_t tSize, int64_t nSize,
                                              int64_t xDtypeSize, MhcSinkhornSplitCoreInfo& splitInfo)
{
    splitInfo.tNormCore = Ops::Base::CeilDiv(tSize, totalCoreNum);
    splitInfo.usedCoreNum = Ops::Base::CeilDiv(tSize, splitInfo.tNormCore);
    splitInfo.tTailCore = tSize - splitInfo.tNormCore * (splitInfo.usedCoreNum - 1);
    int64_t availableUbSize = ubSize - MASK_BUFFER - MAX_BUFFER_BACKWARD;
    // 所有buffer开启double buffer
    int64_t singleUbSize = availableUbSize / DOUBLE_SIZE;
    int64_t occupySize = BackwardCalOccupySize(splitInfo.tNormCore, nSize, xDtypeSize);
    if (occupySize <= singleUbSize) {
        splitInfo.tUbFactor = splitInfo.tNormCore;
    } else {
        int64_t onePiceSize = BackwardCalOccupySize(1, nSize, xDtypeSize);
        splitInfo.tUbFactor = singleUbSize / onePiceSize;
        // kernel约束: tUbFactor向下跟8对齐, 8=nAlignSize
        int64_t tVlFactor = Ops::Base::FloorDiv(VL_SIZE, (8 * xDtypeSize));
        splitInfo.tUbFactor = Ops::Base::FloorAlign(splitInfo.tUbFactor, tVlFactor);
    }
    splitInfo.tNormCoreLoop =
        splitInfo.tUbFactor == 0 ? 1 : Ops::Base::CeilDiv(splitInfo.tNormCore, splitInfo.tUbFactor);
    splitInfo.tTailCoreLoop =
        splitInfo.tUbFactor == 0 ? 1 : Ops::Base::CeilDiv(splitInfo.tTailCore, splitInfo.tUbFactor);

    splitInfo.tUbFactorTail = splitInfo.tNormCore - (splitInfo.tNormCoreLoop - 1) * splitInfo.tUbFactor;
    splitInfo.tUbTailTail = splitInfo.tTailCore - (splitInfo.tTailCoreLoop - 1) * splitInfo.tUbFactor;
}

int64_t MhcSinkhornBaseTiling::ForwardCalOccupySize(int64_t ubFactor, int64_t nSize, int64_t xDtypeSize,
                                                    int64_t outFlag)
{
    int64_t ubBlock = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_));
    int64_t dataBlockNum = ubBlock / xDtypeSize;

    int64_t nnSize = nSize * nSize;
    int64_t nAlign = Ops::Base::CeilAlign(nSize, dataBlockNum);

    int64_t inQueSize = Ops::Base::CeilAlign(ubFactor * nnSize, dataBlockNum);
    int64_t outQueSize = Ops::Base::CeilAlign(ubFactor * nnSize, dataBlockNum);
    int64_t normOutSize = Ops::Base::CeilAlign(nSize * ubFactor * nAlign, dataBlockNum);
    int64_t sumColSize = Ops::Base::CeilAlign(ubFactor * nAlign, dataBlockNum);
    int64_t sumRowSize = Ops::Base::CeilAlign(ubFactor * nAlign, dataBlockNum);

    int64_t sumQueSize = outFlag == 1 ? sumColSize + sumRowSize : sumColSize;
    int64_t occupySize =
        (DOUBLE_SIZE * (inQueSize + outQueSize + sumQueSize) + NORM_OUT_QUE_DEPTH * normOutSize) * xDtypeSize;
    return occupySize;
}

void MhcSinkhornBaseTiling::ForwardSplitCore(uint64_t ubSize, int64_t totalCoreNum, int64_t tSize, int64_t nSize,
                                             int64_t xDtypeSize, int64_t outFlag, MhcSinkhornSplitCoreInfo& splitInfo)
{
    splitInfo.tNormCore = Ops::Base::CeilDiv(tSize, totalCoreNum);
    splitInfo.usedCoreNum = Ops::Base::CeilDiv(tSize, splitInfo.tNormCore);
    splitInfo.tTailCore = tSize - splitInfo.tNormCore * (splitInfo.usedCoreNum - 1);
    // forward kernel scratch：mask 64B + 广播/gather 索引 2*256B（MAX_BUFFER_FORWARD）
    int64_t availableUbSize = static_cast<int64_t>(ubSize) - MASK_BUFFER - MAX_BUFFER_FORWARD;

    splitInfo.tUbFactor = splitInfo.tNormCore;
    int64_t occupySize = ForwardCalOccupySize(splitInfo.tUbFactor, nSize, xDtypeSize, outFlag);
    if (occupySize > availableUbSize) {
        auto onePiceSize = ForwardCalOccupySize(1, nSize, xDtypeSize, outFlag);
        splitInfo.tUbFactor = availableUbSize / onePiceSize;
        splitInfo.tUbFactor = Ops::Base::FloorAlign(splitInfo.tUbFactor, static_cast<int64_t>(8));
    }
    splitInfo.tUbFactor = splitInfo.tUbFactor == 0 ? 8 : splitInfo.tUbFactor;

    splitInfo.tNormCoreLoop = Ops::Base::CeilDiv(splitInfo.tNormCore, splitInfo.tUbFactor);
    splitInfo.tTailCoreLoop = Ops::Base::CeilDiv(splitInfo.tTailCore, splitInfo.tUbFactor);

    splitInfo.tUbFactorTail = splitInfo.tNormCore - (splitInfo.tNormCoreLoop - 1) * splitInfo.tUbFactor;
    splitInfo.tUbTailTail = splitInfo.tTailCore - (splitInfo.tTailCoreLoop - 1) * splitInfo.tUbFactor;
}

} // namespace optiling
