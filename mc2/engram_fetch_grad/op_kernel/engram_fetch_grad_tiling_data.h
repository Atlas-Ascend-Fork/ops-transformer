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
 * \file engram_fetch_grad_tiling_data.h
 * \brief kernel侧tiling data结构 — EngramFetchGrad
 */

#ifndef ASCENDC_ENGRAM_FETCH_GRAD_TILING_H
#define ASCENDC_ENGRAM_FETCH_GRAD_TILING_H

#include <cstddef>
#include <cstdint>
#include "../../common/moe/op_kernel/engram_rail_route.h"
#include "../../common/moe/op_kernel/engram_window.h"

namespace Mc2Kernel {

constexpr uint32_t UB_ALIGN = 32U;                                    // UB 32B 对齐
constexpr uint32_t TILE_BYTES = 64U * 1024U;                          // grad 单 tile 整缓冲容量
constexpr uint32_t GRAD_PING_BYTES = 32U * 1024U;                     // grad ping/pong 半缓冲容量
constexpr uint32_t COMM_BUF_BYTES = ENTRY_BUF_BYTES + GRAD_BUF_BYTES; // entryBuf + gradBuf
constexpr uint32_t HCOMM_INIT_SIZE = 512U;
constexpr uint32_t STATE_OFFSET = 32U;         // 通信窗口状态槽步长
constexpr uint32_t ENTRY_BUF_INT32_SLOTS = 5U; // entryBuf 头部被 int32 槽位占用的批数
constexpr uint32_t ACCUM_BUF_COPIES = 2U;      // fp32 累加行双缓冲份数（AccumBufBytes）
constexpr uint32_t STAGE_BUF_NUM = 2U; // 多阶段落地环双缓冲半区数：块 k 落在半区 k&1，两半区在 workspace 内连续
constexpr uint32_t FLUSH_CAST_HEAD_BYTES =
    static_cast<uint32_t>(ENTRY_BUF_INT32_SLOTS * ENTRY_BATCH_CAP * sizeof(int32_t));
constexpr uint32_t HIDDEN_CHUNK_ELEMS = 2048U;
constexpr uint32_t A2A_COPY_HALF_BYTES = 32U * 1024U;

struct GradExchangeUbLayout {
    uint32_t statusBytes;
    uint32_t indicesBytes;
    uint32_t unsortBatch;
    uint32_t tempBytes;
    uint32_t runBytes;
    uint64_t requiredBytes;
};

#ifdef __aicore__
#define ENGRAM_GRAD_UB_INLINE __aicore__ inline
#else
#define ENGRAM_GRAD_UB_INLINE inline
#endif

ENGRAM_GRAD_UB_INLINE GradExchangeUbLayout PlanGradExchangeUb(uint32_t ranks, uint32_t blocks, int64_t hiddenBytes,
                                                              bool shared, bool dedup = false)
{
    GradExchangeUbLayout plan{};
    plan.statusBytes = (ranks * STATE_OFFSET + UB_ALIGN - 1U) / UB_ALIGN * UB_ALIGN;
    // 收发计数各占一段，每个rank按UB_ALIGN对齐。
    constexpr uint32_t countSegments = 2U;
    const uint32_t stagingBytes = countSegments * ranks * UB_ALIGN;
    plan.indicesBytes = IDX_BUF_BYTES > plan.statusBytes ? IDX_BUF_BYTES : plan.statusBytes;
    if (plan.indicesBytes < stagingBytes) {
        plan.indicesBytes = stagingBytes;
    }
    if (hiddenBytes > 0 && hiddenBytes <= TILE_BYTES && hiddenBytes % UB_ALIGN == 0) {
        const uint32_t byTile = TILE_BYTES / static_cast<uint32_t>(hiddenBytes);
        const uint32_t byIndices = plan.indicesBytes / sizeof(int32_t);
        plan.unsortBatch = byTile < byIndices ? byTile : byIndices;
    }
    // 重排偏移与软同步页复用同一临时缓冲。
    const uint32_t offsets = (plan.unsortBatch * sizeof(int64_t) + UB_ALIGN - 1U) / UB_ALIGN * UB_ALIGN;
    const uint32_t barrier = blocks * STATE_OFFSET;
    plan.tempBytes = barrier > offsets ? barrier : offsets;
    // Run starts stay live while LoadGradChunk overwrites the offsets in tempBuf_.
    plan.runBytes = dedup ? ENTRY_BATCH_CAP * sizeof(int32_t) : 0U;
    plan.requiredBytes = static_cast<uint64_t>(HCOMM_INIT_SIZE) + plan.statusBytes + plan.tempBytes + plan.runBytes +
                         plan.indicesBytes + COMM_BUF_BYTES + (shared ? EngramWindow::TRAIN_JETTY_BYTES : 0U);
    return plan;
}

#undef ENGRAM_GRAD_UB_INLINE
} // namespace Mc2Kernel

struct EngramFetchGradTilingData {
    int64_t numTokens;         // gradFetched dim0
    int32_t numEntriesPerRank; // 每 rank entry 数
    int64_t hiddenDim;         // hidden 维度（从 gradFetched dim1 获取）
    int64_t hiddenBytes;       // hiddenDim * sizeof(inputDtype)（a2a 交换 stride）
    uint32_t aivNum;           // AIV 核数
    uint64_t ubSize;           // UB 空间
    uint32_t rankSize;         // 通信域 rank 数（从 sendCounts dim0 获取）
    int64_t totalRecv;         // recvLocalEntry dim0（a2a 接收上界）
    int64_t stageRows; // 直连路径落地缓冲行数（numRecv<=stageRows 为单阶段，行为与旧版一致）
    int64_t chunkRows; // 直连路径 numRecv>stageRows 时每个溢出块的落地容量（<=stageRows），0=单阶段
    int64_t
        stageAccumRows; // 多阶段 + 非 fp32 输出：跨块 fp32 部分和表行数(=min(numEntriesPerRank,totalRecv))，0=不需要
    int64_t commBufferSize;   // a2a GM 收发缓冲大小（即 commBuffer 200MB）
    int32_t inputDtype;       // 交换和接收端累加的输入类型，去重时为 FP32
    int32_t outputDtype;      // gradUniqueOut 的 dtype（ge::DataType）
    uint32_t gradSubBatch;    // unique 阶段每批处理的 grad 数量
    uint32_t sortNumTileData; // SortLib: 每 tile 元素数
    uint32_t sortTileCount;   // SortLib: tile 数
    uint32_t sortTmpUbSize;   // SortLib: AscendC::Sort 临时 UB 字节
    uint32_t sortCoreCnt;     // sort 参与核数
    uint32_t chunkElems;
    uint32_t ranksPerSupernode; // 每超节点卡数（感知透传）
    uint32_t numRows;           // N：收件区行格数（按 commBufferSize 分满反解，非 2 的幂）
    uint32_t batchRows;         // 发送批行数 ≈ 64KB / P
    uint32_t sendCoreCnt;       // S 发送组核数
    uint32_t fwdCoreCnt;        // F 转发组核数（M/R 合并后的统一转发循环）
    uint32_t ownerCoreCnt;      // O 收集组核数
    uint32_t dedupMode;         // 直连训练去重，分轨路径置零
};

static_assert(offsetof(EngramFetchGradTilingData, hiddenDim) == 16, "hiddenDim offset changed");
static_assert(offsetof(EngramFetchGradTilingData, ownerCoreCnt) == 148, "legacy tiling layout changed");
static_assert(offsetof(EngramFetchGradTilingData, dedupMode) == 152, "dedupMode must follow the legacy layout");
static_assert(sizeof(EngramFetchGradTilingData) == 160, "unexpected gradient tiling size");

namespace Mc2Kernel {

constexpr uint32_t CTX_RAIL_ELEMS = RAIL_CTX_TOTAL_BYTES / 4U; // 平铺 rail ctx int32 数（头部 + node 表两张）
constexpr uint32_t CTX_LEGACY_ELEMS = 16400U / 4U;             // 4100

} // namespace Mc2Kernel
#endif
