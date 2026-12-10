/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_QROW64_V20_EXECUTOR_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_QROW64_V20_EXECUTOR_H_
namespace QFA_DIRECT_P_SOFTMAX_KERNEL {
// This executor owns complete queries, so only the final KV tile is partial.
template <typename Tile>
__aicore__ inline Tile MakeQ64V20TileInfo(const Tile& queryFirst, uint32_t tile, uint32_t tileCount)
{
    Tile info = queryFirst;
    info.loop = tile;
    info.curS2LoopIdx = tile;
    info.s2Idx = queryFirst.s2Idx + tile * 256U;
    info.isFirstS2Loop = tile == 0U;
    info.isLastS2Loop = tile + 1U == tileCount;
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
    if (info.isLastS2Loop) {
        info.actSingleLoopS2Size = static_cast<uint32_t>(info.actS2Size - info.s2Idx);
    }
#endif
    return info;
}
template <typename CubeOps, typename Tile>
__aicore__ inline void SubmitQ64V20K(CubeOps& cube, const Tile& queryFirst, const Tile& info, uint32_t tileCount,
                                     uint32_t kSlot)
{
#if CRA_QROW64_KS_WINDOW_ENABLE
    if (info.curS2LoopIdx == 0U) {
        cube.Q64V20PrefetchKScaleWindow(info, tileCount < 8U ? tileCount : 8U);
    }
    cube.Q64V20SubmitKData(info, kSlot);
    const uint32_t nextWindow = (info.curS2LoopIdx / 8U + 1U) * 8U;
    if (info.curS2LoopIdx % 8U == 4U && nextWindow < tileCount) {
        const Tile first = MakeQ64V20TileInfo(queryFirst, nextWindow, tileCount);
        const uint32_t remaining = tileCount - nextWindow;
        cube.Q64V20PrefetchKScaleWindow(first, remaining < 8U ? remaining : 8U);
    }
#else
    cube.TileReadySubmitK(info, kSlot);
#endif
}

template <typename CubeOps, typename Tile>
__aicore__ inline void ExecuteQ64V20CubeQuery(CubeOps& cube, const Tile& queryFirst, uint32_t tileCount, uint32_t qSlot)
{
    if (tileCount == 0U) {
        return;
    }
#if CRA_STAGE_DEBUG_ENABLE
    cube.Q64V20BeginQuery(queryFirst, qSlot);
    for (uint32_t tile = 0U; tile < tileCount; ++tile) {
        Tile info = MakeQ64V20TileInfo(queryFirst, tile, tileCount);
        SubmitQ64V20K(cube, queryFirst, info, tileCount, tile % 2U);
        cube.Q64V20LoadK(info, tile % 2U);
        cube.Q64V20IssueQK(info, tile % 2U, 0U);
        cube.Q64V20IssueQK(info, tile % 2U, 1U);
        cube.TileReadyPrepareV(info, 2U + tile % 2U);
        cube.Q64V20StageV(info, 2U + tile % 2U);
        for (uint32_t rail = 0U; rail < 2U; ++rail) {
            cube.Q64HybridPreparePV(info, tile % 4U, rail);
            const bool fallback =
                !(CRA_HYBRID_SKIP_FIRST_SS && tile == 0U) && CraScalarFallback::CubeConsume(rail, tile % 2U);
            if (fallback)
                cube.Q64HybridExportOldC(info, rail);
            cube.Q64HybridCommitPV(info, tile % 4U, rail, fallback);
        }
    }
    return;
#endif
    Tile ring[4];
    cube.Q64V20BeginQuery(queryFirst, qSlot);
    const uint32_t initialCount = tileCount < 2U ? tileCount : 2U;
    for (uint32_t tile = 0U; tile < initialCount; ++tile) {
        ring[tile] = MakeQ64V20TileInfo(queryFirst, tile, tileCount);
        SubmitQ64V20K(cube, queryFirst, ring[tile], tileCount, tile % 2U);
        cube.Q64V20LoadK(ring[tile], tile % 2U);
        cube.Q64V20IssueQK(ring[tile], tile % 2U, 0U);
        cube.Q64V20IssueQK(ring[tile], tile % 2U, 1U);
    }
    for (uint32_t tile = 0U; tile < tileCount; ++tile) {
        const Tile& pv = ring[tile % 4U];
        const uint32_t next = tile + 2U;
        const uint32_t vSlot = 2U + tile % 2U;
#if CRA_QROW64_V_GM_PREFETCH_ENABLE
        if (tile == 0U) {
            cube.TileReadyPrepareV(pv, vSlot);
        }
#else
        cube.TileReadyPrepareV(pv, vSlot);
#endif
        const uint32_t prefetch = tile == 0U ? next : tile + 3U;
        if (prefetch < tileCount) {
            ring[prefetch % 4U] = MakeQ64V20TileInfo(queryFirst, prefetch, tileCount);
            SubmitQ64V20K(cube, queryFirst, ring[prefetch % 4U], tileCount, prefetch % 2U);
        }
#if CRA_QROW64_V_GM_PREFETCH_ENABLE
        // Same GM FIFO as the frozen parent; V(i-1)'s StageV is the last
        // reader of this L1 slot. UB-history rare dumps do not read V L1.
        if (tile != 0U && tile + 1U < tileCount) {
            cube.TileReadyPrepareV(ring[(tile + 1U) % 4U], 2U + (tile + 1U) % 2U);
        }
#endif
#if CRA_QROW64_CUBE_RESCALE_ENABLE
        if (tile != 0U && next < tileCount) {
            cube.Q64V20LoadK(ring[next % 4U], next % 2U);
        }
#if CRA_EVERY_TILE_OVERLAP
        // Early alpha is independent of the long P VF. Submit each rail's
        // old-C export before its future QK, with UnitFlag waiting only for
        // that rail's preceding PV result.
        cube.Q64V20BeginRescaleC(pv, 0U);
        if (tile != 0U && next < tileCount) {
            cube.Q64V20IssueQK(ring[next % 4U], next % 2U, 0U);
        }
        cube.Q64V20BeginRescaleC(pv, 1U);
        if (tile != 0U && next < tileCount) {
            cube.Q64V20IssueQK(ring[next % 4U], next % 2U, 1U);
        }
#else
        // Conservative control: future QK is submitted before the explicit
        // M->FIX fence, retaining its whole-Cube-queue wait deliberately.
        if (tile != 0U && next < tileCount) {
            cube.Q64V20IssueQK(ring[next % 4U], next % 2U, 0U);
            cube.Q64V20IssueQK(ring[next % 4U], next % 2U, 1U);
        }
        cube.Q64V20BeginRescaleC(pv, 0U);
#endif
        // Load the next V while old-C export / future QK can still run.
        // Its single-bank credit waits only for the previous tile's last PV.
        cube.Q64V20StageV(pv, vSlot);
        cube.Q64V20RestoreC(pv, 0U);
        cube.Q64V20IssuePV(pv, tile % 4U, 0U);
#else
        if (tile != 0U && next < tileCount) {
            cube.Q64V20LoadK(ring[next % 4U], next % 2U);
            cube.Q64V20IssueQK(ring[next % 4U], next % 2U, 0U);
#if CRA_QROW64_QKB_EARLY_ENABLE
            cube.Q64V20IssueQK(ring[next % 4U], next % 2U, 1U);
#endif
        }
#if CRA_QROW64_CUBE_RESCALE_ENABLE
        cube.Q64V20RescaleC(pv, 0U);
#endif
        cube.Q64V20StageV(pv, vSlot);
#if CRA_QROW64_HYBRID_ENABLE
        cube.Q64HybridPreparePV(pv, tile % 4U, 0U);
#if CRA_QROW64_STATE_QUEUE_ENABLE && CRA_HYBRID_SKIP_FIRST_SS
        const bool fallbackA = tile != 0U && CraScalarFallback::CubeConsume(0U, tile % 2U);
#else
        const bool fallbackA = CraScalarFallback::CubeConsume(0U, tile % 2U);
#endif
        if (fallbackA) {
            cube.Q64HybridExportOldC(pv, 0U);
        }
        cube.Q64HybridCommitPV(pv, tile % 4U, 0U, fallbackA);
#else
        cube.Q64V20IssuePV(pv, tile % 4U, 0U);
#endif
#if !CRA_QROW64_QKB_EARLY_ENABLE
        if (tile != 0U && next < tileCount) {
            cube.Q64V20IssueQK(ring[next % 4U], next % 2U, 1U);
        }
#endif
#endif
        if (tile == 0U) {
            if (next < tileCount) {
                cube.Q64V20LoadK(ring[next % 4U], next % 2U);
                cube.Q64V20IssueQK(ring[next % 4U], next % 2U, 0U);
                cube.Q64V20IssueQK(ring[next % 4U], next % 2U, 1U);
            }
            if (3U < tileCount) {
                ring[3U] = MakeQ64V20TileInfo(queryFirst, 3U, tileCount);
                SubmitQ64V20K(cube, queryFirst, ring[3U], tileCount, 1U);
            }
#if CRA_QROW64_V_GM_PREFETCH_ENABLE
            // V1 is needed for N=2/3 even when no K3 was submitted.
            if (1U < tileCount) {
                cube.TileReadyPrepareV(ring[1U], 3U);
            }
#endif
        }
#if CRA_QROW64_CUBE_RESCALE_ENABLE
#if !CRA_EVERY_TILE_OVERLAP
        cube.Q64V20BeginRescaleC(pv, 1U);
#endif
        cube.Q64V20RestoreC(pv, 1U);
#endif
#if CRA_QROW64_HYBRID_ENABLE
        cube.Q64HybridPreparePV(pv, tile % 4U, 1U);
#if CRA_QROW64_STATE_QUEUE_ENABLE && CRA_HYBRID_SKIP_FIRST_SS
        const bool fallbackB = tile != 0U && CraScalarFallback::CubeConsume(1U, tile % 2U);
#else
        const bool fallbackB = CraScalarFallback::CubeConsume(1U, tile % 2U);
#endif
        if (fallbackB) {
            cube.Q64HybridExportOldC(pv, 1U);
        }
        cube.Q64HybridCommitPV(pv, tile % 4U, 1U, fallbackB);
#else
        cube.Q64V20IssuePV(pv, tile % 4U, 1U);
#endif
    }
}
} // namespace QFA_DIRECT_P_SOFTMAX_KERNEL
#endif
