/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MEGA_MOE_GMM1_TAIL_ROTATION_H
#define MEGA_MOE_GMM1_TAIL_ROTATION_H

#include "../../arch35_92/common/mega_moe_gmm_common.h"
#include "../../arch35_92/common/mega_moe_utils.h"

namespace MegaMoeImpl {
namespace Gmm1TailRotation {

// 使用当前的 <3,0> 分块映射时，尾行组若宽于半圈 Cube 核，就无法落在连续的半圈内。
// 此条件仅用于判断本卡的计算形状是否适合轮换。
__aicore__ inline bool Candidate(const CclComputeLayoutParams& c)
{
    return c.topoType == TOPO_TYPE_MTE && c.epWorldSize == MTE_TAIL_RANKS && c.aicNum >= 2 && c.hiddenDim > 0 &&
           c.hiddenDim <= (c.aicNum / 2) * L1_TILE_N;
}

constexpr uint32_t INVALID_COUNTS = UINT32_MAX;

// 编码最小行数及最大、最小行数之差（0 或 1）。零值表示摘要槽为空。
__aicore__ inline uint32_t PackCounts(uint32_t low, uint32_t high, bool clipped)
{
    return clipped || high - low > 1U ? INVALID_COUNTS : 1U + 2U * low + (high - low);
}

// 每个源卡在每张目标卡上占一个 512 字节的计数槽。发送和清零只访问槽首的 int32，
// 带轮次标签的摘要保存在同一槽内另一条缓存行中。
__aicore__ inline __gm__ uint64_t* CountMailbox(GM_ADDR base, uint32_t source)
{
    return reinterpret_cast<__gm__ uint64_t*>(base + source * MTE_COUNT_SLOT_BYTES + 64U);
}

__aicore__ inline void PublishCounts(const Params& p, GM_ADDR* windows, uint32_t rank, uint32_t ranks, uint32_t round,
                                     uint32_t packed)
{
    const auto& comm = p.communication;
    const uint64_t message = (static_cast<uint64_t>(round) << 32U) | packed;
    for (uint32_t peer = 0; peer < ranks; ++peer) {
        if (peer == rank) {
            continue;
        }
        GmWrite(CountMailbox(comm.layout.expertCountRecv.get_ptr(windows[peer]), rank), message);
    }
    GmDataBarrier();
}

__aicore__ inline bool CollectCounts(const Params& p, uint32_t round, uint32_t ranks, uint32_t rank,
                                     uint32_t localCounts)
{
    const auto& comm = p.communication;
    uint32_t low = UINT32_MAX;
    uint32_t high = 0U;
    bool valid = true;
    for (uint32_t peer = 0; peer < ranks; ++peer) {
        uint32_t code = localCounts;
        if (peer != rank) {
            auto* slot = CountMailbox(comm.layout.expertCountRecv.get_ptr(comm.base), peer);
            uint64_t entry;
            do {
                entry = GmRead(slot);
            } while (static_cast<uint32_t>(entry >> 32U) != round || static_cast<uint32_t>(entry) == 0U);
            code = static_cast<uint32_t>(entry);
            GmWrite(slot, uint64_t{0});
        }
        valid = valid && code != INVALID_COUNTS;
        const uint32_t minRows = (code - 1U) / 2U;
        const uint32_t maxRows = minRows + ((code - 1U) & 1U);
        low = minRows < low ? minRows : low;
        high = maxRows > high ? maxRows : high;
    }
    // 进入已有的输出跨卡握手前，各卡均已读取并清空本卡的所有摘要槽。
    GmDataBarrier();
    return valid && high - low <= 1U && (low % L1_TILE_M_256 != 0U || high % L1_TILE_M_256 != 0U);
}

// 游标和偏移均小于实际核数；用环形加减保留 GMM1 在本波内推进的块数。
__aicore__ inline uint32_t AdvanceCore(uint32_t core, uint32_t offset, uint32_t coreCount)
{
    const uint32_t toEnd = coreCount - core;
    return offset >= toEnd ? offset - toEnd : core + offset;
}

__aicore__ inline uint32_t RestoreCore(uint32_t core, uint32_t offset, uint32_t coreCount)
{
    return core < offset ? coreCount - (offset - core) : core - offset;
}

constexpr uint32_t MASK_WORD_BITS = sizeof(uint64_t) * 8U;

// 仅回放不足一个 M 块的尾行组。完整行组按原调度方式推进游标。
__aicore__ inline uint64_t WaveMaskWord(GM_ADDR counts, const BlockWorkspaceContext& workspace, uint32_t expertCount,
                                        ExpertTokenPosition position, uint32_t target, uint32_t columns, uint32_t start,
                                        uint32_t firstCore)
{
    uint64_t mask = 0U;
    uint32_t groups = 0U;
    const uint32_t coreCount = workspace.blockNum;
    while (position.expertIdx < expertCount && groups < target) {
        const auto slice =
            PlanNextExpertTokenRangeInWave<L1_TILE_M_256>(counts, workspace, expertCount, target, groups, position);
        position = slice.end;
        const uint32_t rows = slice.end.globalTokenIndex - slice.begin.globalTokenIndex;
        const uint32_t mGroups = GetMGroupCountForRows(rows, L1_TILE_M_256);
        if (rows % L1_TILE_M_256 != 0U) {
            GmmKernel::BlockScheduler scheduler(
                {rows, columns * L1_TILE_N, 1},
                GmmKernel::BlockScheduler::Params{asc::te::make_coord(int64_t{L1_TILE_M_256}, int64_t{L1_TILE_N})});
            uint32_t first;
            uint32_t stride;
            scheduler.GetMGroupOrdinals(mGroups - 1U, first, stride);
            uint32_t core = (static_cast<uint64_t>(start) + first) % coreCount;
            const uint32_t step = stride < coreCount ? stride : stride % coreCount;
            for (uint32_t n = 0U; n < columns; ++n) {
                const uint32_t bit = core - firstCore;
                if (bit < MASK_WORD_BITS) {
                    mask |= uint64_t{1} << bit;
                }
                core = AdvanceCore(core, step, coreCount);
            }
        }
        start = (start + static_cast<uint64_t>(mGroups) * columns) % coreCount;
    }
    return mask;
}

struct WaveHistory {
    uint64_t previousFirstWord{0U};
    ExpertTokenPosition previousPosition{};
    uint32_t previousStart{0U};
    uint32_t previousTarget{0U};
    bool hasPrevious{false};
    bool rotated{false};

    __aicore__ inline uint32_t Next(GM_ADDR counts, const BlockWorkspaceContext& workspace, uint32_t expertCount,
                                    ExpertTokenPosition position, uint32_t target, uint32_t columns, uint32_t start)
    {
        const uint32_t coreCount = workspace.blockNum;
        const uint32_t half = coreCount / 2U;
        const uint64_t firstWord = WaveMaskWord(counts, workspace, expertCount, position, target, columns, start, 0U);
        bool same = hasPrevious && !rotated && firstWord == previousFirstWord;
        uint32_t firstOccupied = coreCount;
        uint32_t lastOccupied = 0U;
        bool hasGap = false;
        // 常用核数只读取本波一次。超出一个掩码字时，按需回放前一波，逐字比较完整核集合。
        for (uint32_t base = 0U; same && base < coreCount;) {
            uint64_t word = firstWord;
            if (base != 0U) {
                word = WaveMaskWord(counts, workspace, expertCount, position, target, columns, start, base);
                if (word != WaveMaskWord(counts, workspace, expertCount, previousPosition, previousTarget, columns,
                                         previousStart, base)) {
                    same = false;
                    break;
                }
            }
            while (word != 0U && !hasGap) {
                const uint32_t core = base + static_cast<uint32_t>(__builtin_ctzll(word));
                if (firstOccupied == coreCount) {
                    firstOccupied = core;
                } else {
                    hasGap = core - lastOccupied > coreCount - half;
                }
                lastOccupied = core;
                word &= word - 1U;
            }
            if (coreCount - base <= MASK_WORD_BITS) {
                break;
            }
            base += MASK_WORD_BITS;
        }
        // 尾核之间或跨环首尾有足够大的空段，才能把全部尾核放进连续半圈。
        rotated = same && firstOccupied != coreCount && (hasGap || lastOccupied - firstOccupied < half);
        previousFirstWord = firstWord;
        if (coreCount > MASK_WORD_BITS) {
            previousPosition = position;
            previousStart = start;
            previousTarget = target;
        }
        hasPrevious = true;
        return rotated ? half : 0U;
    }
};

} // namespace Gmm1TailRotation
} // namespace MegaMoeImpl

#endif
