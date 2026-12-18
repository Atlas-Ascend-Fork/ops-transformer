/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

#pragma once

#include <cstdint>

#include "apace/core/aiv_comm/collective_comm_context.h"

namespace all_reduce_mhc_norm_comm {

// The kernel uses the prefix of each rank's HCCL buffer as a ping/pong
// receive window followed by a ping/pong notify area.  Keep these values in a
// host/device shared header so the resource preparation and kernel address
// arithmetic cannot drift apart.
constexpr uint32_t kMaxRanks = 8U;
constexpr uint32_t kMaxTokens = 8U;
constexpr uint32_t kHiddenSize = 5120U;
constexpr uint32_t kCommSlotBytes = kMaxTokens * kHiddenSize * sizeof(uint16_t);
constexpr uint32_t kNotifySlotBytes = 32U;
constexpr uint64_t kRecvPhaseBytes = static_cast<uint64_t>(kMaxRanks) * kCommSlotBytes;
constexpr uint64_t kNotifyBaseOffset = 2ULL * kRecvPhaseBytes;
constexpr uint64_t kNotifyAreaBytes = 2ULL * kMaxRanks * kNotifySlotBytes;
constexpr uint64_t kCommMemBytes = kNotifyBaseOffset + kNotifyAreaBytes;
constexpr uint64_t kPhaseStateBytes = 32U;
constexpr uint64_t kPhaseOffset = (kCommMemBytes + 31U) / 32U * 32U;
constexpr uint64_t kRequiredHcclBufferBytes = kPhaseOffset + kPhaseStateBytes;

using CommContext = Apace::AivComm::CommUdmaContext;

constexpr uint32_t kCommContextBytes = sizeof(CommContext);
constexpr uint32_t kCommContextElements = kCommContextBytes / sizeof(int32_t);

static_assert(sizeof(CommContext) == 1032U, "unexpected CommUdmaContext layout");
static_assert(kCommContextBytes % sizeof(int32_t) == 0U, "communication context must be int32 aligned");
static_assert(kCommMemBytes == 1311232U, "all-reduce mHC communication window ABI changed");
static_assert(kRequiredHcclBufferBytes == 1311264U, "phase reservation ABI changed");

} // namespace all_reduce_mhc_norm_comm
