/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sparse_flash_mla_grad_pre_regbase_arch92.h
 * \brief
 */
#ifndef SPARSE_FLASH_MLA_GRAD_PRE_KERNEL_REGBASE_ARCH92_H_
#define SPARSE_FLASH_MLA_GRAD_PRE_KERNEL_REGBASE_ARCH92_H_
#include "kernel_operator.h"
#include "sparse_flash_mla_grad_swa_utils_arch92.h"
#include "vector_api/vf_softmax_grad_front_cast_sfmg_arch92.h"

using namespace AscendC;

template <typename T1, typename T2, const uint32_t IS_TND = 0, const bool isOriKVExist = 0, const bool isCmpKVExist = 0,
          const bool IsOriKVSparse = 0, const bool IsCmpKVSparse = 0, const bool IsDETER = 0>
class SparseFlashMlaGradPreRegbase {
public:
    __aicore__ inline SparseFlashMlaGradPreRegbase(){};
    __aicore__ inline void Init(__gm__ uint8_t* workspace, __gm__ uint8_t* dsinks, __gm__ uint8_t* ori_softmax_l1,
                                __gm__ uint8_t* cmp_softmax_l1,
                                const optiling::smlag::SparseFlashMlaGradTilingDataRegbase* ordTilingData,
                                TPipe* pipe_in);
    __aicore__ inline void ComputeDelta(GM_ADDR dy, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void ComputeKv64Delta(GM_ADDR dy, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void CopyInSoftmaxGrad(int64_t rowOffset, uint32_t rows);
    __aicore__ inline void Process();
    __aicore__ inline void SyncALLCores();

    constexpr static uint32_t SFMG_ROWS = 32;
    constexpr static uint32_t SFMG_D = 512;
    GlobalTensor<T1> sfmgDyGm, sfmgYGm;
    TPipe* pipe;
    TQue<QuePosition::VECIN, 1> helpQue;
    TQue<QuePosition::VECIN, 2> inputQue;
    TQue<QuePosition::VECIN, 2> castQue;
    TQue<QuePosition::VECOUT, 1> outQue;

    GlobalTensor<float> dqWorkSpaceGm, dorikvWorkSpaceGm, dcmpkvWorkSpaceGm, dsinkWorkSpaceGm;
    GlobalTensor<float> dOriVWorkSpaceGm, dCmpVWorkSpaceGm;
    GlobalTensor<float> dsinkGm, orisoftmaxl1Gm, cmpsoftmaxl1Gm;

    const optiling::smlag::SparseFlashMlaGradTilingDataRegbase* TilingData;

    uint32_t cBlockIdx;
    // query
    uint32_t ubBaseSize;
    uint32_t qPreBlockFactor;
    uint32_t qPreBlockTotal;
    uint32_t qPreBlockTail;
    uint32_t qPostBlockTotal;
    uint32_t orikvPreBlockFactor;
    uint32_t orikvPreBlockTotal;
    uint32_t orikvPreBlockTail;
    uint32_t orikvPostBlockTotal;
    uint32_t cmpkvPreBlockFactor;
    uint32_t cmpkvPreBlockTotal;
    uint32_t cmpkvPreBlockTail;
    uint32_t cmpkvPostBlockTotal;
    uint32_t orisoftmaxl1PreBlockFactor;
    uint32_t orisoftmaxl1PreBlockTotal;
    uint32_t orisoftmaxl1PreBlockTail;
    uint32_t cmpsoftmaxl1PreBlockFactor;
    uint32_t cmpsoftmaxl1PreBlockTotal;
    uint32_t cmpsoftmaxl1PreBlockTail;

    uint64_t initdqSize;
    uint64_t dqOffset;
    uint64_t initdorikvSize;
    uint64_t dorikvOffset;
    uint64_t initdcmpkvSize;
    uint64_t dcmpkvOffset;
    uint64_t dsinkOffset;
    uint64_t initdsinkSize;
    uint64_t orisoftmaxl1Offset;
    uint64_t initorisoftmaxl1Size;
    uint64_t cmpsoftmaxl1Offset;
    uint64_t initcmpsoftmaxl1Size;
};

template <typename T1, typename T2, const uint32_t IS_TND, const bool isOriKVExist, const bool isCmpKVExist,
          const bool IsOriKVSparse, const bool IsCmpKVSparse, const bool IsDETER>
__aicore__ inline void SparseFlashMlaGradPreRegbase<T1, T2, IS_TND, isOriKVExist, isCmpKVExist, IsOriKVSparse,
                                                    IsCmpKVSparse, IsDETER>::CopyInSoftmaxGrad(int64_t rowOffset,
                                                                                               uint32_t rows)
{
    LocalTensor<T1> dyTensor = inputQue.AllocTensor<T1>();
    LocalTensor<T1> yTensor = castQue.AllocTensor<T1>();
    // Both supported layouts (BSND/TND) store a complete D=512 row contiguously.
    DataCopy(dyTensor, sfmgDyGm[rowOffset * SFMG_D], rows * SFMG_D);
    DataCopy(yTensor, sfmgYGm[rowOffset * SFMG_D], rows * SFMG_D);
    inputQue.EnQue(dyTensor);
    castQue.EnQue(yTensor);
}

template <typename T1, typename T2, const uint32_t IS_TND, const bool isOriKVExist, const bool isCmpKVExist,
          const bool IsOriKVSparse, const bool IsCmpKVSparse, const bool IsDETER>
__aicore__ inline void SparseFlashMlaGradPreRegbase<T1, T2, IS_TND, isOriKVExist, isCmpKVExist, IsOriKVSparse,
                                                    IsCmpKVSparse, IsDETER>::ComputeKv64Delta(GM_ADDR dy, GM_ADDR y,
                                                                                              GM_ADDR workspace)
{
    if (g_coreType != AIV) {
        return;
    }
    PipeBarrier<PIPE_ALL>();
    sfmgDyGm.SetGlobalBuffer((__gm__ T1*)dy);
    sfmgYGm.SetGlobalBuffer((__gm__ T1*)y);
    GlobalTensor<T2> sfmgWorkspaceGm;
    sfmgWorkspaceGm.SetGlobalBuffer((__gm__ T2*)(workspace + TilingData->preSfmgTilingData.workspaceOffset));
    pipe->InitBuffer(inputQue, 2, SFMG_ROWS * SFMG_D * sizeof(T1));
    pipe->InitBuffer(castQue, 2, SFMG_ROWS * SFMG_D * sizeof(T1));
    pipe->InitBuffer(outQue, 1, SFMG_ROWS * sizeof(T2));
    const auto& sfmg = TilingData->preSfmgTilingData;
    int64_t begin = static_cast<int64_t>(cBlockIdx) * sfmg.rowsPerCore;
    if (begin >= sfmg.totalRows) {
        return;
    }
    int64_t end = begin + sfmg.rowsPerCore;
    end = end < sfmg.totalRows ? end : sfmg.totalRows;
    uint32_t rows = static_cast<uint32_t>(end - begin < SFMG_ROWS ? end - begin : SFMG_ROWS);
    CopyInSoftmaxGrad(begin, rows);
    for (int64_t row = begin; row < end; row += SFMG_ROWS) {
        int64_t nextRow = row + SFMG_ROWS;
        if (nextRow < end) {
            uint32_t nextRows = static_cast<uint32_t>(end - nextRow < SFMG_ROWS ? end - nextRow : SFMG_ROWS);
            CopyInSoftmaxGrad(nextRow, nextRows);
        }
        rows = static_cast<uint32_t>(end - row < SFMG_ROWS ? end - row : SFMG_ROWS);
        LocalTensor<T1> dyTensor = inputQue.DeQue<T1>();
        LocalTensor<T1> yTensor = castQue.DeQue<T1>();
        LocalTensor<T2> result = outQue.AllocTensor<T2>();
        // Reuse the original FP32 reduction tree; apply the attention scale later as before.
        MySoftmaxGradFrontCast<T1, T2, SFMG_D, SFMG_D>(result, yTensor, dyTensor, rows, SFMG_D);
        inputQue.FreeTensor(dyTensor);
        castQue.FreeTensor(yTensor);
        outQue.EnQue(result);
        result = outQue.DeQue<T2>();
        DataCopyPad(sfmgWorkspaceGm[row], result, {1, static_cast<uint32_t>(rows * sizeof(T2)), 0, 0, 0});
        outQue.FreeTensor(result);
    }
}

template <typename T1, typename T2, const uint32_t IS_TND, const bool isOriKVExist, const bool isCmpKVExist,
          const bool IsOriKVSparse, const bool IsCmpKVSparse, const bool IsDETER>
__aicore__ inline void SparseFlashMlaGradPreRegbase<T1, T2, IS_TND, isOriKVExist, isCmpKVExist, IsOriKVSparse,
                                                    IsCmpKVSparse, IsDETER>::ComputeDelta(GM_ADDR dy, GM_ADDR y,
                                                                                          GM_ADDR workspace)
{
    if (g_coreType != AIV) {
        return;
    }
    constexpr uint32_t rowsPerTile = 64;
    constexpr uint32_t dim = 512;
    const auto& p = TilingData->baseParams;
    const int64_t tokens = IS_TND ? p.s1 : p.b * p.s1;
    const int64_t rows = tokens * p.n2 * p.g;
    // Split whole, aligned row tiles. A physical token/head always has the same address in Main.
    const int64_t tiles = (rows + rowsPerTile - 1) / rowsPerTile;
    const int64_t first = tiles * cBlockIdx / GetBlockNum();
    const int64_t end = tiles * (cBlockIdx + 1) / GetBlockNum();
    if (first == end) {
        return;
    }
    // InitOutput uses temporary UB. Finish the clears before reusing it for Delta.
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<T1> dyGm, yGm;
    GlobalTensor<float> deltaGm;
    dyGm.SetGlobalBuffer((__gm__ T1*)dy);
    yGm.SetGlobalBuffer((__gm__ T1*)y);
    deltaGm.SetGlobalBuffer((__gm__ float*)workspace);
    pipe->InitBuffer(inputQue, 2, rowsPerTile * dim * sizeof(T1));
    pipe->InitBuffer(castQue, 2, rowsPerTile * dim * sizeof(T1));
    pipe->InitBuffer(outQue, 2, rowsPerTile * sizeof(float));
    for (int64_t tile = first; tile < end; ++tile) {
        const int64_t row = tile * rowsPerTile;
        const uint32_t count = rows - row < rowsPerTile ? static_cast<uint32_t>(rows - row) : rowsPerTile;
        auto dyLocal = inputQue.AllocTensor<T1>();
        auto yLocal = castQue.AllocTensor<T1>();
        DataCopy(dyLocal, dyGm[row * dim], count * dim);
        DataCopy(yLocal, yGm[row * dim], count * dim);
        inputQue.EnQue(dyLocal);
        castQue.EnQue(yLocal);
        dyLocal = inputQue.DeQue<T1>();
        yLocal = castQue.DeQue<T1>();
        auto result = outQue.AllocTensor<float>();
        MySoftmaxGradFrontCast<T1, float, dim, dim>(result, yLocal, dyLocal, count, dim);
        inputQue.FreeTensor(dyLocal);
        castQue.FreeTensor(yLocal);
        outQue.EnQue(result);
        result = outQue.DeQue<float>();
        DataCopyPad(deltaGm[row], result, {1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0});
        outQue.FreeTensor(result);
    }
}

template <typename T1, typename T2, const uint32_t IS_TND, const bool isOriKVExist, const bool isCmpKVExist,
          const bool IsOriKVSparse, const bool IsCmpKVSparse, const bool IsDETER>
__aicore__ inline void
SparseFlashMlaGradPreRegbase<T1, T2, IS_TND, isOriKVExist, isCmpKVExist, IsOriKVSparse, IsCmpKVSparse, IsDETER>::Init(
    __gm__ uint8_t* workspace, __gm__ uint8_t* dsinks, __gm__ uint8_t* ori_softmax_l1, __gm__ uint8_t* cmp_softmax_l1,
    const optiling::smlag::SparseFlashMlaGradTilingDataRegbase* orgTilingData, TPipe* pipe_in)
{
    cBlockIdx = GetBlockIdx();

    TilingData = orgTilingData;
    pipe = pipe_in;

    // tiling_data
    qPreBlockFactor = TilingData->preTilingData.qPreBlockFactor;
    qPreBlockTotal = TilingData->preTilingData.qPreBlockTotal;
    qPreBlockTail = TilingData->preTilingData.qPreBlockTail;
    qPostBlockTotal = TilingData->postTilingData.qPostBlockTotal;
    orikvPreBlockFactor = TilingData->preTilingData.oriKVPreBlockFactor;
    orikvPreBlockTotal = TilingData->preTilingData.oriKVPreBlockTotal;
    orikvPreBlockTail = TilingData->preTilingData.oriKVPreBlockTail;
    orikvPostBlockTotal = TilingData->postTilingData.oriKVPostBlockTotal;
    cmpkvPreBlockFactor = TilingData->preTilingData.cmpKVPreBlockFactor;
    cmpkvPreBlockTotal = TilingData->preTilingData.cmpKVPreBlockTotal;
    cmpkvPreBlockTail = TilingData->preTilingData.cmpKVPreBlockTail;
    cmpkvPostBlockTotal = TilingData->postTilingData.cmpKVPostBlockTotal;
    orisoftmaxl1PreBlockFactor = TilingData->preTilingData.oriSoftmaxL1PreBlockFactor;
    orisoftmaxl1PreBlockTotal = TilingData->preTilingData.oriSoftmaxL1PreBlockTotal;
    orisoftmaxl1PreBlockTail = TilingData->preTilingData.oriSoftmaxL1PreBlockTail;
    cmpsoftmaxl1PreBlockFactor = TilingData->preTilingData.cmpSoftmaxL1PreBlockFactor;
    cmpsoftmaxl1PreBlockTotal = TilingData->preTilingData.cmpSoftmaxL1PreBlockTotal;
    cmpsoftmaxl1PreBlockTail = TilingData->preTilingData.cmpSoftmaxL1PreBlockTail;

    dqWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace + TilingData->postTilingData.dqWorkSpaceOffset / sizeof(T2));
    if constexpr (isOriKVExist) {
        dorikvWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace +
                                          TilingData->postTilingData.dOriKVWorkSpaceOffset / sizeof(T2));
        if constexpr (!IsOriKVSparse && !IsDETER) {
            dOriVWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace +
                                             TilingData->postTilingData.dOriVWorkSpaceOffset / sizeof(T2));
        }
    }
    if constexpr (isCmpKVExist) {
        dcmpkvWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace +
                                          TilingData->postTilingData.dCmpKVWorkSpaceOffset / sizeof(T2));
        if constexpr (!IsCmpKVSparse && !IsDETER) {
            dCmpVWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace +
                                             TilingData->postTilingData.dCmpVWorkSpaceOffset / sizeof(T2));
        }
    }
    if (TilingData->baseParams.isSink) {
        dsinkWorkSpaceGm.SetGlobalBuffer((__gm__ float*)workspace +
                                         TilingData->baseParams.dSinkWorkSpaceOffset / sizeof(T2));
        dsinkGm.SetGlobalBuffer((__gm__ float*)dsinks);
    }
    if constexpr (IsOriKVSparse) {
        orisoftmaxl1Gm.SetGlobalBuffer((__gm__ float*)ori_softmax_l1);
    }
    if constexpr (IsCmpKVSparse) {
        cmpsoftmaxl1Gm.SetGlobalBuffer((__gm__ float*)cmp_softmax_l1);
    }

    initdqSize = cBlockIdx == qPreBlockTotal - 1 ? qPreBlockTail : qPreBlockFactor;
    if (cBlockIdx >= qPreBlockTotal) {
        initdqSize = 0;
    }
    dqOffset = ((uint64_t)cBlockIdx) * qPreBlockFactor;
    initdorikvSize = cBlockIdx == orikvPreBlockTotal - 1 ? orikvPreBlockTail : orikvPreBlockFactor;
    if (cBlockIdx >= orikvPreBlockTotal) {
        initdorikvSize = 0;
    }
    dorikvOffset = ((uint64_t)cBlockIdx) * orikvPreBlockFactor;
    initdcmpkvSize = cBlockIdx == cmpkvPreBlockTotal - 1 ? cmpkvPreBlockTail : cmpkvPreBlockFactor;
    if (cBlockIdx >= cmpkvPreBlockTotal) {
        initdcmpkvSize = 0;
    }
    dcmpkvOffset = ((uint64_t)cBlockIdx) * cmpkvPreBlockFactor;
    dsinkOffset = ((uint64_t)cBlockIdx) * TilingData->baseParams.g;
    initdsinkSize = TilingData->baseParams.g;
    initorisoftmaxl1Size =
        cBlockIdx == orisoftmaxl1PreBlockTotal - 1 ? orisoftmaxl1PreBlockTail : orisoftmaxl1PreBlockFactor;
    orisoftmaxl1Offset = ((uint64_t)cBlockIdx) * orisoftmaxl1PreBlockFactor;
    initcmpsoftmaxl1Size =
        cBlockIdx == cmpsoftmaxl1PreBlockTotal - 1 ? cmpsoftmaxl1PreBlockTail : cmpsoftmaxl1PreBlockFactor;
    const auto& p = TilingData->baseParams;
    if (optiling::smlag::WritesDirectDq(p.kernelPath)) {
        initdqSize = 0;
    }
    if constexpr (isOriKVExist && !isCmpKVExist && !IsOriKVSparse && !IS_TND && !IsDETER) {
        if (optiling::smlag::UsesActiveSwaKv(p.kernelPath)) {
            const auto range = optiling::smlag::swa::SplitRows(
                optiling::smlag::swa::SwaKvBegin(p.s1, p.s2, p.oriWinLeft), p.s2, cBlockIdx, GetBlockNum());
            dorikvOffset = range.begin * p.d;
            initdorikvSize = (range.end - range.begin) * p.d;
        }
    }
    cmpsoftmaxl1Offset = ((uint64_t)cBlockIdx) * cmpsoftmaxl1PreBlockFactor;
}

template <typename T1, typename T2, const uint32_t IS_TND, const bool isOriKVExist, const bool isCmpKVExist,
          const bool IsOriKVSparse, const bool IsCmpKVSparse, const bool IsDETER>
__aicore__ inline void SparseFlashMlaGradPreRegbase<T1, T2, IS_TND, isOriKVExist, isCmpKVExist, IsOriKVSparse,
                                                    IsCmpKVSparse, IsDETER>::Process()
{
    // process
    if (g_coreType == AIV) {
        // clear dq dk dv workspace
        if (initdqSize != 0) {
            InitOutput<float>(dqWorkSpaceGm[dqOffset], initdqSize, 0);
        }
        if constexpr (isOriKVExist) {
            if (initdorikvSize != 0) {
                InitOutput<float>(dorikvWorkSpaceGm[dorikvOffset], initdorikvSize, 0);
                if constexpr (!IsOriKVSparse && !IsDETER) {
                    InitOutput<float>(dOriVWorkSpaceGm[dorikvOffset], initdorikvSize, 0);
                }
            }
        }
        if constexpr (isCmpKVExist) {
            if (initdcmpkvSize != 0) {
                InitOutput<float>(dcmpkvWorkSpaceGm[dcmpkvOffset], initdcmpkvSize, 0);
                if constexpr (!IsCmpKVSparse && !IsDETER) {
                    InitOutput<float>(dCmpVWorkSpaceGm[dcmpkvOffset], initdcmpkvSize, 0);
                }
            }
        }
        if (TilingData->baseParams.isSink) {
            const uint32_t slots = TilingData->baseParams.groupDsinks ? optiling::smlag::DSINK_GROUPS : 1;
            InitOutput<float>(dsinkWorkSpaceGm[dsinkOffset * slots], initdsinkSize * slots, 0);
            InitOutput<float>(dsinkGm, initdsinkSize, 0);
        }
        if constexpr (IsOriKVSparse) {
            if (cBlockIdx < orisoftmaxl1PreBlockTotal) {
                InitOutput<float>(orisoftmaxl1Gm[orisoftmaxl1Offset], initorisoftmaxl1Size, 0);
            }
        }
        if constexpr (IsCmpKVSparse) {
            if (cBlockIdx < cmpsoftmaxl1PreBlockTotal) {
                InitOutput<float>(cmpsoftmaxl1Gm[cmpsoftmaxl1Offset], initcmpsoftmaxl1Size, 0);
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_TND, const bool isOriKVExist, const bool isCmpKVExist,
          const bool IsOriKVSparse, const bool IsCmpKVSparse, const bool IsDETER>
__aicore__ inline void SparseFlashMlaGradPreRegbase<T1, T2, IS_TND, isOriKVExist, isCmpKVExist, IsOriKVSparse,
                                                    IsCmpKVSparse, IsDETER>::SyncALLCores()
{
    SyncAll<false>();
}
#endif // SPARSE_FLASH_MLA_GRAD_PRE_KERNEL_REGBASE_ARCH92_H_
