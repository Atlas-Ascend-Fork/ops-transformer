/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_KV_PARTIAL_PV_DENSE_S3_EXECUTOR_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_CRA_KV_PARTIAL_PV_DENSE_S3_EXECUTOR_H_

namespace QFA_DIRECT_P_SOFTMAX_KERNEL {

template <typename CubeOps, typename Tile>
__aicore__ inline void ExecutePartialPvDenseS3CubeQuery(CubeOps& cube, const Tile& queryFirst, uint32_t tileCount,
                                                        uint32_t qSlot)
{
    if (tileCount == 0U) {
        return;
    }
#if CRA_DENSE64_C0_RING_RAIL_ENABLE
    Tile ring[4];
    cube.TileReadyBeginQuery(queryFirst, qSlot);
    const uint32_t initialCount = tileCount < 2U ? tileCount : 2U;
    for (uint32_t tile = 0U; tile < initialCount; ++tile) {
        ring[tile] = MakeTileReadyInfo(queryFirst, tile, tileCount);
        cube.DenseRailPrepareFullQK(ring[tile], tile % 2U, qSlot, tile % 2U);
        cube.DenseRailIssueFullQK(ring[tile], tile % 2U);
    }
    for (uint32_t tile = 0U; tile < tileCount; ++tile) {
        const Tile& pv = ring[tile % 4U];
        const uint32_t next = tile + 2U;
        const uint32_t vSlot = 2U + tile % 2U;
        cube.TileReadyPrepareV(pv, vSlot);
        const uint32_t prefetch = tile == 0U ? next : tile + 3U;
        if (prefetch < tileCount) {
            ring[prefetch % 4U] = MakeTileReadyInfo(queryFirst, prefetch, tileCount);
            cube.TileReadySubmitK(ring[prefetch % 4U], prefetch % 2U);
        }
        if (tile != 0U && next < tileCount) {
            cube.DenseRailLoadK(ring[next % 4U], next % 2U, next % 2U, 0U);
            cube.DenseRailIssueQK(ring[next % 4U], next % 2U, 0U);
        }
        cube.PartialPvStageVHalf(pv, vSlot, 0U);
        if (tile == 0U) {
            cube.TileReadyRelayAnchor();
        }
        cube.PartialPvIssueHalf(pv, tile % 4U, 0U);
        if (tile != 0U && next < tileCount) {
            cube.DenseRailLoadK(ring[next % 4U], next % 2U, next % 2U, 1U);
            cube.DenseRailIssueQK(ring[next % 4U], next % 2U, 1U);
        }
        if (tile == 0U) {
            if (next < tileCount) {
                cube.DenseRailLoadFullQK(ring[next % 4U], next % 2U, qSlot, next % 2U);
                cube.DenseRailIssueFullQK(ring[next % 4U], next % 2U);
            }
            // Prime K3 data only; no fixed-N QK computation preload.
            if (3U < tileCount) {
                ring[3U] = MakeTileReadyInfo(queryFirst, 3U, tileCount);
                cube.TileReadySubmitK(ring[3U], 1U);
            }
        }
        cube.PartialPvStageVHalf(pv, vSlot, 1U);
        cube.PartialPvIssueHalf(pv, tile % 4U, 1U);
    }
#else
    Tile ring[4];
    cube.TileReadyBeginQuery(queryFirst, qSlot);
    const uint32_t initialCount = tileCount < 2U ? tileCount : 2U;
    for (uint32_t tile = 0U; tile < initialCount; ++tile) {
        ring[tile] = MakeTileReadyInfo(queryFirst, tile, tileCount);
        cube.TileReadyPrepareQK(ring[tile], tile % 2U, qSlot, tile % 2U);
        cube.PartialPvDenseS3IssueQK(ring[tile], tile % 2U);
    }
    for (uint32_t tile = 0U; tile < tileCount; ++tile) {
        const Tile& pv = ring[tile % 4U];
        const uint32_t next = tile + 2U;
        const uint32_t vSlot = 2U + tile % 2U;
        cube.TileReadyPrepareV(pv, vSlot);
#if CRA_DENSE64_QK_ADVANCE_ENABLE
        // Loop0 keeps the original K2 path; later loops prepare the following K.
        const uint32_t prefetch = tile == 0U ? next : tile + 3U;
        if (prefetch < tileCount) {
            ring[prefetch % 4U] = MakeTileReadyInfo(queryFirst, prefetch, tileCount);
            cube.TileReadySubmitK(ring[prefetch % 4U], prefetch % 2U);
        }
        if (tile != 0U && next < tileCount) {
#if CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE
            cube.PartialPvDenseS3LoadRailQK(ring[next % 4U], next % 2U, qSlot, next % 2U);
            cube.PartialPvDenseS3IssueRailQK(ring[next % 4U], next % 2U, 0U);
#else
            cube.TileReadyLoadQK(ring[next % 4U], next % 2U, qSlot, next % 2U);
            cube.PartialPvDenseS3IssueQK(ring[next % 4U], next % 2U);
#endif
        }
#else
        if (next < tileCount) {
            ring[next % 4U] = MakeTileReadyInfo(queryFirst, next, tileCount);
            cube.TileReadySubmitK(ring[next % 4U], next % 2U);
        }
#endif
        cube.PartialPvStageVHalf(pv, vSlot, 0U);
        if (tile == 0U) {
            cube.TileReadyRelayAnchor();
        }
#if CRA_DENSE64_PPS_STREAM_ENABLE
        cube.PartialPvDenseS3IssuePpsHalf(pv, tile % 4U, 0U);
#else
        cube.PartialPvIssueHalf(pv, tile % 4U, 0U);
#endif
#if CRA_DENSE64_QK_ADVANCE_ENABLE
#if CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE
        if (tile != 0U && next < tileCount) {
            cube.PartialPvDenseS3IssueRailQK(ring[next % 4U], next % 2U, 1U);
        }
#endif
        if (tile == 0U) {
            if (next < tileCount) {
                cube.TileReadyLoadQK(ring[next % 4U], next % 2U, qSlot, next % 2U);
                cube.PartialPvDenseS3IssueQK(ring[next % 4U], next % 2U);
            }
            // Prime exactly K3 for the first advanced steady iteration, without computing it.
            if (3U < tileCount) {
                ring[3U] = MakeTileReadyInfo(queryFirst, 3U, tileCount);
                cube.TileReadySubmitK(ring[3U], 1U);
            }
        }
#else
        if (next < tileCount) {
            cube.TileReadyLoadQK(ring[next % 4U], next % 2U, qSlot, next % 2U);
            cube.PartialPvDenseS3IssueQK(ring[next % 4U], next % 2U);
        }
#endif
        cube.PartialPvStageVHalf(pv, vSlot, 1U);
#if CRA_DENSE64_PPS_STREAM_ENABLE
        cube.PartialPvDenseS3IssuePpsHalf(pv, tile % 4U, 1U);
#else
        cube.PartialPvIssueHalf(pv, tile % 4U, 1U);
#endif
    }
#endif
}

} // namespace QFA_DIRECT_P_SOFTMAX_KERNEL
#endif
