/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_KV_PARTIAL_PV_EXECUTOR_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_KV_PARTIAL_PV_EXECUTOR_H_

namespace QFA_DIRECT_P_SOFTMAX_KERNEL {

template <typename CubeOps, typename Tile>
__aicore__ inline void ExecutePartialPvCubeQuery(CubeOps& cube, const Tile& queryFirst, uint32_t tileCount,
                                                 uint32_t qSlot)
{
    if (tileCount == 0U) {
        return;
    }
    Tile ring[4];
    cube.TileReadyBeginQuery(queryFirst, qSlot);
    const uint32_t initialCount = tileCount < 2U ? tileCount : 2U;
    for (uint32_t tile = 0U; tile < initialCount; ++tile) {
        ring[tile] = MakeTileReadyInfo(queryFirst, tile, tileCount);
        cube.TileReadyPrepareQK(ring[tile], tile % 2U, qSlot, tile % 2U);
        cube.TileReadyIssueQK(ring[tile], tile % 2U);
    }
    for (uint32_t tile = 0U; tile < tileCount; ++tile) {
        const Tile& pv = ring[tile % 4U];
        const uint32_t next = tile + 2U;
        const uint32_t vSlot = 2U + tile % 2U;
        cube.TileReadyPrepareV(pv, vSlot);
        if (next < tileCount) {
            ring[next % 4U] = MakeTileReadyInfo(queryFirst, next, tileCount);
            cube.TileReadySubmitK(ring[next % 4U], next % 2U);
        }

        // A owns only its native half. No B-ready or B-free wait precedes PA.
        cube.PartialPvStageVHalf(pv, vSlot, 0U);
        if (tile == 0U) {
            cube.TileReadyRelayAnchor();
        }
        cube.PartialPvIssueHalf(pv, tile % 4U, 0U);

        // The future QK is submitted before the late rail's first input wait.
        if (next < tileCount) {
            cube.TileReadyLoadQK(ring[next % 4U], next % 2U, qSlot, next % 2U);
            cube.TileReadyIssueQK(ring[next % 4U], next % 2U);
        }

        // The shared V L1 packet remains leased until B's data and MX reads.
        cube.PartialPvStageVHalf(pv, vSlot, 1U);
        cube.PartialPvIssueHalf(pv, tile % 4U, 1U);
    }
}

} // namespace QFA_DIRECT_P_SOFTMAX_KERNEL
#endif
