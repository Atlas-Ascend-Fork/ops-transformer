/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "../../chunk_kda_fwd_struct.h"
namespace KdaPrepare {
namespace ExpDomain {
constexpr float kLn2 = KdaMath::kLn2;
constexpr float kRcpLn2 = KdaMath::kRcpLn2;
constexpr float kScoreLowerBase2 = KdaMath::kScoreExpLowerBase2;
constexpr float kScoreUpperBase2 = KdaMath::kScoreExpUpperBase2;
constexpr float kGateScaleLowerBase2 = KdaMath::kGateScaleLowerBase2;
constexpr float kGateScaleUpperBase2 = KdaMath::kGateScaleUpperBase2;
} // namespace ExpDomain

// Gate 累加值以 log2 域保存；调用自然指数函数前转换为 ln 域。
struct ExpDomainTraits {
    static constexpr float stepScale = ExpDomain::kRcpLn2;
    static constexpr float expInputScale = ExpDomain::kLn2;

    static constexpr float StoredBound(float base2Bound)
    {
        return base2Bound;
    }

    static constexpr float ClampStored(float value, float base2Lower, float base2Upper)
    {
        const float lower = StoredBound(base2Lower);
        const float upper = StoredBound(base2Upper);
        return value < lower ? lower : (value > upper ? upper : value);
    }

    static constexpr float ToExpInput(float storedExponent)
    {
        return storedExponent * expInputScale;
    }
};

enum class GateMode : uint8_t {
    PrecomputedStep = 0,
    Softplus = 1,
    SafeSigmoid = 2
};
template <GateMode GATE_MODE, bool SAFE_GATE>
struct PrepareCompilePolicy {
    static constexpr GateMode gateMode = GATE_MODE;
    static constexpr bool safeGate = SAFE_GATE;
};
using InputT = DTYPE_Q;
constexpr auto OutputQuantMode = std::is_same<InputT, half>::value ? QuantMode_t::F322F16 : QuantMode_t::F322BF16;
// 每个 AIC 工作组处理四个 head，由两个 AIV 各处理两个 head。
// 每个 AIV 以两个计算槽保存两个 head 的独立状态；物理硬件容量由 Host Tiling 通过 PlatformAscendC 传入。
struct PrepareSlotPolicy {
    static constexpr uint32_t kHeadsPerGroup = 4;
    static constexpr uint32_t kComputeSlotCount = 2;
    static constexpr uint32_t kComputeSlotBytes = 0x1C000;
    static constexpr uint32_t kStateBytes = 0x03000;
};

// UB 按计算槽和状态槽分区，各槽偏移由算法所需字节数推导，不写死特定芯片物理容量。
// 每个阶段在自己的计算槽内复用固定偏移，状态区保存该 head 的持久数据。
template <typename SlotPolicy>
struct UbLayout {
    static constexpr uint32_t kComputeSlotCount = SlotPolicy::kComputeSlotCount;
    static constexpr uint32_t kComputeSlotBytes = SlotPolicy::kComputeSlotBytes;
    static constexpr uint32_t kStateBytes = SlotPolicy::kStateBytes;
    static constexpr uint32_t kRequiredBytes = kComputeSlotCount * (kComputeSlotBytes + kStateBytes);

    // 计算槽从 0 依次排开，每槽 kComputeSlotBytes；state 槽紧跟其后，按 slot 等距。
    static constexpr uint32_t ComputeSlotBase(uint32_t slot)
    {
        return slot * kComputeSlotBytes;
    }

    static constexpr uint32_t StateBase(uint32_t slot)
    {
        return kComputeSlotCount * kComputeSlotBytes + slot * kStateBytes;
    }
};

using PrepareUbLayout = UbLayout<PrepareSlotPolicy>;

namespace Shape {
constexpr uint32_t kChunkRows = 64;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kValueDim = 128;
constexpr uint32_t kSubChunkRows = 16;
constexpr uint32_t kSubChunkCount = 4;
constexpr uint32_t kFractalSize = 16;
constexpr uint32_t kQuadrantDim = 32;
constexpr uint32_t kQuadrantElems = kQuadrantDim * kQuadrantDim;
constexpr uint32_t kStackedGramCount = 2;
constexpr uint32_t kFp32FractalM = 2;
constexpr uint32_t kFp32FractalK = 4;
constexpr uint32_t kFp32BlockElems = 8;
constexpr uint32_t kKMinusTotalBytes = 40 * 1024;
// 一个工作组的四个 head 分给两个 AIV；每个 AIV 的两个 head 各占一个计算槽。
constexpr uint32_t kHeadsPerGroup = PrepareSlotPolicy::kHeadsPerGroup;
constexpr uint32_t kComputeSlotCount = PrepareSlotPolicy::kComputeSlotCount;
constexpr uint32_t kBf16MatrixBytes = 0x4000;   // [64,128] * BF16
constexpr uint32_t kGateMatrixBytes = 0x8000;   // [64,128] * FP32
constexpr uint32_t kScoreMatrixBytes = 0x4000;  // [64,64] * FP32
constexpr uint32_t kQuadrantFp32Bytes = 0x1000; // [32,32] * FP32
constexpr uint32_t kQuadrantBf16Bytes = 0x0800; // [32,32] * BF16
constexpr uint32_t kPrefixRows[kSubChunkCount] = {16, 32, 48, 64};
constexpr uint32_t kKMinusBytes[kSubChunkCount] = {0x1000, 0x2000, 0x3000, 0x4000};
constexpr uint32_t kScorePayloadBytes = 0x12000; // 16K Q+ + 16K K+ + 40K K-
} // namespace Shape

namespace Workspace {
// 每个 head 的 workspace 槽占 105 KiB：33 KiB context + 72 KiB stage payload。
constexpr uint32_t kQInput = 0x00000;
constexpr uint32_t kKInput = 0x04000;
constexpr uint32_t kBetaEff = 0x08000;
constexpr uint32_t kPayload = 0x08400;
constexpr uint32_t kSlotStride = 0x1A400;
constexpr uint32_t kArch35SlotStride = kSlotStride;

// payload 在不同 Stage 原址换义，不在 UB/L1 内搬位。
constexpr uint32_t kX0 = 0x0000;
constexpr uint32_t kNegX1 = 0x2000;
constexpr uint32_t kB = 0x3000;
constexpr uint32_t kAkk = 0x5800;
constexpr uint32_t kKBetaG = 0x7800;
constexpr uint32_t kVBeta = 0xB800;

constexpr uint32_t kArch35SlotCount = 4;
constexpr uint32_t kArch35WorkgroupStride = kArch35SlotCount * kSlotStride;
// Host 按每个工作组四个槽分配 Prepare workspace。
} // namespace Workspace

namespace ScorePayload {
constexpr uint32_t kQPlus = 0x0000;
constexpr uint32_t kKPlus = 0x4000;
constexpr uint32_t kKMinus[Shape::kSubChunkCount] = {0x8000, 0x9000, 0xB000, 0xE000};
} // namespace ScorePayload

namespace L1 {
constexpr uint32_t kHeadLaneBytes = 0x12000;
// 每个 head 的 L1 lane 占 0x12000 字节，四个 lane 分别保存四个 head 的数据。
constexpr uint32_t kHeadLane[4] = {0x00000, 0x12000, 0x24000, 0x36000};
constexpr uint32_t kX0 = 0x48000;
constexpr uint32_t kNegX1 = 0x4C000;
constexpr uint32_t kT = 0x50000;
constexpr uint32_t kAkk = 0x54000;
constexpr uint32_t kQuadrantStride = 0x1000;
constexpr uint32_t kAkkStride = 0x2000;
// BF16 NZ 为 [N1,M1,M0,N0]；q10=(row 32,col 0) 的元素偏移。
constexpr uint32_t kAkkQ10Elements = 32 * 16;

constexpr uint32_t kPeak = 0x7C000;
constexpr uint32_t kRequiredBytes = kPeak;
} // namespace L1

namespace Arch35Ub {
// UB 所需最小字节数、计算槽大小及状态区大小由 PrepareUbLayout 统一推导；实际容量由 Tiling 传入。
constexpr uint32_t kRequiredBytes = PrepareUbLayout::kRequiredBytes;
constexpr uint32_t kComputeSlotBytes = PrepareUbLayout::kComputeSlotBytes;
constexpr uint32_t kStateBytes = PrepareUbLayout::kStateBytes;
constexpr uint32_t kComputeSlotBase[4] = {PrepareUbLayout::ComputeSlotBase(0), PrepareUbLayout::ComputeSlotBase(1),
                                          PrepareUbLayout::ComputeSlotBase(2), PrepareUbLayout::ComputeSlotBase(3)};
constexpr uint32_t kStateBase[4] = {PrepareUbLayout::StateBase(0), PrepareUbLayout::StateBase(1),
                                    PrepareUbLayout::StateBase(2), PrepareUbLayout::StateBase(3)};

// V0/V1 的主计算区。
constexpr uint32_t kQ = 0x0000;
constexpr uint32_t kK = 0x4000;
constexpr uint32_t kG = 0x8000;
constexpr uint32_t kGateInput = 0x10000;
constexpr uint32_t kV0Work = 0x18000;
// V1 先生成四段 Kminus，再原位把 Q/K 改写为 Qplus/Kplus。
// 最终布局为 Qplus 16 KiB + Kplus 16 KiB + G 32 KiB + Kminus 40 KiB。
constexpr uint32_t kKMinus = 0x10000;

// V3 主计算区。
constexpr uint32_t kRawScore = 0x0000;
constexpr uint32_t kAqk = 0x5000;
constexpr uint32_t kLkk = 0x9000;
constexpr uint32_t kB = 0xD000;
constexpr uint32_t kX0 = 0xE000;
constexpr uint32_t kX1 = 0xF000;
constexpr uint32_t kNegX1 = 0x10000;
constexpr uint32_t kAkkPack = 0x11000;

// V6 主计算区。
constexpr uint32_t kQg = 0x0000;
constexpr uint32_t kKg = 0x4000;
constexpr uint32_t kVBeta = 0x8000;
constexpr uint32_t kGForPost = 0xC000;
constexpr uint32_t kKBetaG = 0x14000;
constexpr uint32_t kQgScaled = 0x18000;

// 每个 local head 的向量状态与临时区。
// sequence-major beta 按每行一个 32 Byte data block 搬入；head-major
// beta 仍从同一起点连续存放。后续状态避开完整的 2 KiB 暂存区。
constexpr uint32_t kBetaRaw = 0x0000;
constexpr uint32_t kBetaEff = 0x0800;
constexpr uint32_t kGRef[4] = {0x0A00, 0x0C00, 0x0E00, 0x1000};
constexpr uint32_t kGLast = 0x1400;
constexpr uint32_t kVfScratch = 0x1600;

// Stage 偏移不越界：计算槽内最深的 Stage（V6 的 qgScaled）连同其 BF16 [64,128]
// 负载仍落在单槽内（0x18000 + 0x4000 = 0x1C000 = kComputeSlotBytes）。
} // namespace Arch35Ub

} // namespace KdaPrepare
