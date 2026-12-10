/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_TILE_READY_EXECUTOR_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_TILE_READY_EXECUTOR_H_

namespace QFA_DIRECT_P_SOFTMAX_KERNEL {

// queryFirst contains only indices and dimensions. Every slot is query-local;
// hardware ready/free is owned by CubeOps and is never inferred from this ring.
template <typename Tile>
__aicore__ inline Tile MakeTileReadyInfo(const Tile& queryFirst, uint32_t tile, uint32_t tileCount)
{
    Tile info = queryFirst;
    info.loop = tile;
    info.curS2LoopIdx = tile;
    info.s2Idx = queryFirst.s2Idx + tile * 256U;
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
    const uint64_t remaining = info.actS2Size > info.s2Idx ? info.actS2Size - info.s2Idx : 0U;
    info.actSingleLoopS2Size = remaining < 256U ? static_cast<uint32_t>(remaining) : 256U;
    // MX LoadData/MMAD/Fixpipe retain their full physical256-key layout.
    info.actSingleLoopS2SizeAlign = 256U;
    info.actSingleLoopS2SizeAlign16 = 256U;
    info.actSingleLoopS2SizeAlign64 = 256U;
#endif
    info.isFirstS2Loop = tile == 0;
    info.isLastS2Loop = tile + 1 == tileCount;
    return info;
}

template <typename CubeOps, typename Tile>
__aicore__ inline void ExecuteTileReadyCubeQuery(CubeOps& cube, const Tile& queryFirst, uint32_t tileCount,
                                                 uint32_t qSlot)
{
    if (tileCount == 0) {
        return;
    }
    Tile ring[4];
    cube.TileReadyBeginQuery(queryFirst, qSlot);
    const uint32_t initialCount = tileCount < 2U ? tileCount : 2U;
    for (uint32_t tile = 0; tile < initialCount; ++tile) {
        ring[tile] = MakeTileReadyInfo(queryFirst, tile, tileCount);
        cube.TileReadyPrepareQK(ring[tile], tile % 2U, qSlot, tile % 2U);
#if CRA_KV_OVERLAP_ENABLE
        // Submit QK0 before preparing K1: no K1 startup gate on QK0.
        cube.TileReadyIssueQK(ring[tile], tile % 2U);
#endif
    }
#if !CRA_KV_OVERLAP_ENABLE
    for (uint32_t tile = 0; tile < initialCount; ++tile) {
        cube.TileReadyIssueQK(ring[tile], tile % 2U);
    }
#endif
    for (uint32_t tile = 0; tile < tileCount; ++tile) {
        const uint32_t next = tile + 2U;
#if CRA_KV_OVERLAP_ENABLE
        const Tile& pv = ring[tile % 4U];
        const uint32_t vSlot = 2U + tile % 2U;
        // Current PV data takes MTE2 priority over the future QK.
        cube.TileReadyPrepareV(pv, vSlot);
        if (next < tileCount) {
            ring[next % 4U] = MakeTileReadyInfo(queryFirst, next, tileCount);
            cube.TileReadySubmitK(ring[next % 4U], next % 2U);
        }
        // V is loaded into the single PV bank before either P or anchor WAIT.
        cube.TileReadyStageV(pv, vSlot, 0U);
        if (tile == 0) {
            cube.TileReadyRelayAnchor();
        }
        cube.TileReadyIssuePreparedPV(pv, tile % 4U, 0U);
        if (next < tileCount) {
            // Blocking future-K consumption follows the current PV M submit.
            cube.TileReadyLoadQK(ring[next % 4U], next % 2U, qSlot, next % 2U);
            cube.TileReadyIssueQK(ring[next % 4U], next % 2U);
        }
#else
        if (next < tileCount) {
            ring[next % 4U] = MakeTileReadyInfo(queryFirst, next, tileCount);
            // The next QK's MTE1_M ready is enqueued before this PV's P WAIT.
            // Its M instruction is deliberately held until after this PV.
            cube.TileReadyPrepareQK(ring[next % 4U], next % 2U, qSlot, next % 2U);
        }
        const Tile& pv = ring[tile % 4U];
        cube.TileReadyPrepareV(pv, 2U + tile % 2U);
        if (tile == 0) {
            cube.TileReadyRelayAnchor();
        }
        cube.TileReadyIssuePV(pv, tile % 4U, 2U + tile % 2U, tile % 2U);
        if (next < tileCount) {
            cube.TileReadyIssueQK(ring[next % 4U], next % 2U);
        }
#endif
    }
}

} // namespace QFA_DIRECT_P_SOFTMAX_KERNEL
#endif
