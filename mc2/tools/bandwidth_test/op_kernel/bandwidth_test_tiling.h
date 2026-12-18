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
 * \file bandwidth_test_tiling.h
 * \brief
 */
#ifndef BANDWIDTH_TEST_TILING_H
#define BANDWIDTH_TEST_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace BandwidthTestTiling {
constexpr uint32_t URMA_WQE_BYTES = 64;          // WQE bytes reserved per URMA WriteNbi request
constexpr uint32_t URMA_MAX_BATCH_TOKENS = 2048; // Software batch limit per BatchCommit
constexpr uint32_t URMA_MAX_SHARED_JETTYS = 56;  // Shared jetty count limit, also the sending core count limit
// URMA hidden constraints enforced by the host tiling; the examples tool keeps a mirrored copy
constexpr int64_t URMA_HIDDEN_ALIGN = 16;  // Hidden size must be a multiple of 16
constexpr int64_t URMA_MAX_HIDDEN = 32768; // Hidden size upper bound (exclusive)
} // namespace BandwidthTestTiling

struct BandwidthTestTilingData {
    // HCCL communication tiling
    int32_t dataSize;  // Hidden size, i.e. the feature dimension
    int32_t worldSize; // EP size, i.e. the total number of communicating ranks
    int32_t maxBs;     // Batch size, i.e. the token count
    int32_t mode;      // Execution mode: 0 = full flow (send + sync + receive), 1 = business send (send + notify +
                       // wait, output not collected), 2 = direct Win streaming (URMA), 3 = every jetty to all peers,
                       // 4 = one jetty per peer (shared jetty only), 5 = RTT latency measurement (MTE: DataCopy to
                       // MTE3 end; URMA: WriteNbi to Drain end)
    int32_t aivNum;    // Total AIV core count, used for task distribution
    uint32_t batchBufferBytes; // URMA batch interface WQE buffer size in bytes
    uint32_t batchTokens;      // Valid WQEs per URMA commit as selected by tiling
    uint32_t drainThreshold;   // Per-channel in-flight WQE limit; Drain when exceeded
    uint64_t totalUbSize;      // Total UB size, used for memory planning
    uint64_t totalWinSize;     // Total HCCL communication window size
    int32_t sharedJettyNum;    // Shared jetty count, also the sending core count
    uint32_t peersPerJetty;    // mode 3: peers per jetty, 0 = all peers; unused in other modes
};

#endif // BANDWIDTH_TEST_TILING_H
