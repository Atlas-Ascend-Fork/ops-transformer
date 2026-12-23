/* *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file sparse_lightning_indexer_kl_loss_grad_kernel_base_arch92.h
 * \brief
 */

#ifndef SPARSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_KERNEL_BASE_ARCH92_H
#define SPARSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_KERNEL_BASE_ARCH92_H

#include "sparse_lightning_indexer_kl_loss_grad_tiling_regbase_arch92.h"
#include "sparse_lightning_indexer_kl_loss_grad_regbase_common_arch92.h"
#include "sparse_lightning_indexer_kl_loss_grad_cube_block_arch92.h"
#include "sparse_lightning_indexer_kl_loss_grad_vector_block_arch92.h"

namespace Slig {
enum class TndRowPipeline {
    STANDARD,
    RESIDENT,
    REUSED_RESIDENT,
    PREFETCH,
    SHORT,
    MIXED_SHORT,
    SHORT_CAUSAL_WINDOW,
    SHORT_SHARED_KEYS
};

__aicore__ inline void LoadRegBaseTiling(GM_ADDR tiling, optiling::SparseLightningIndexerGradRegBaseTilingData& data)
{
    auto* gm = reinterpret_cast<const __gm__ optiling::SparseLightningIndexerGradRegBaseTilingData*>(tiling);
    data.baseParams.bSize = gm->baseParams.bSize;
    data.baseParams.n2Size = gm->baseParams.n2Size;
    data.baseParams.gSizeQueryIndex = gm->baseParams.gSizeQueryIndex;
    data.baseParams.s1Size = gm->baseParams.s1Size;
    data.baseParams.s2Size = gm->baseParams.s2Size;
    data.baseParams.kSize = gm->baseParams.kSize;
    data.baseParams.sparseMode = gm->baseParams.sparseMode;
    data.baseParams.cmpRatio = gm->baseParams.cmpRatio;
    data.multiCoreParams.totalSize = gm->multiCoreParams.totalSize;
    if ASCEND_IS_AIV {
        data.multiCoreParams.qPreBlockFactor = gm->multiCoreParams.qPreBlockFactor;
        data.multiCoreParams.qPreBlockTotal = gm->multiCoreParams.qPreBlockTotal;
        data.multiCoreParams.qPreBlockTail = gm->multiCoreParams.qPreBlockTail;
        data.multiCoreParams.weightPreBlockFactor = gm->multiCoreParams.weightPreBlockFactor;
        data.multiCoreParams.weightPreBlockTotal = gm->multiCoreParams.weightPreBlockTotal;
        data.multiCoreParams.weightPreBlockTail = gm->multiCoreParams.weightPreBlockTail;
        data.multiCoreParams.softmaxOutPreBlockFactor = gm->multiCoreParams.softmaxOutPreBlockFactor;
        data.multiCoreParams.softmaxOutPreBlockTotal = gm->multiCoreParams.softmaxOutPreBlockTotal;
        data.multiCoreParams.softmaxOutPreBlockTail = gm->multiCoreParams.softmaxOutPreBlockTail;
    }
}

__aicore__ inline void LoadShortTndTiling(GM_ADDR tiling, optiling::SparseLightningIndexerGradRegBaseTilingData& data)
{
    auto* gm = reinterpret_cast<const __gm__ optiling::SparseLightningIndexerGradRegBaseTilingData*>(tiling);
    // The host selects this key for 64-head causal TND with a 512-slot index row.
    data.baseParams.n2Size = 1;
    data.baseParams.gSizeQueryIndex = 64;
    data.baseParams.kSize = 512;
    data.baseParams.cmpRatio = 4;
    data.baseParams.sparseMode = 3;
    data.baseParams.s1Size = gm->baseParams.s1Size;
    data.baseParams.bSize = gm->baseParams.bSize;
    data.baseParams.s2Size = gm->baseParams.s2Size;
    data.multiCoreParams.totalSize = gm->multiCoreParams.totalSize;
    if ASCEND_IS_AIV {
        data.multiCoreParams.qPreBlockFactor = gm->multiCoreParams.qPreBlockFactor;
        data.multiCoreParams.qPreBlockTotal = gm->multiCoreParams.qPreBlockTotal;
        data.multiCoreParams.qPreBlockTail = gm->multiCoreParams.qPreBlockTail;
        data.multiCoreParams.weightPreBlockFactor = gm->multiCoreParams.weightPreBlockFactor;
        data.multiCoreParams.weightPreBlockTotal = gm->multiCoreParams.weightPreBlockTotal;
        data.multiCoreParams.weightPreBlockTail = gm->multiCoreParams.weightPreBlockTail;
        data.multiCoreParams.softmaxOutPreBlockFactor = gm->multiCoreParams.softmaxOutPreBlockFactor;
        data.multiCoreParams.softmaxOutPreBlockTotal = gm->multiCoreParams.softmaxOutPreBlockTotal;
        data.multiCoreParams.softmaxOutPreBlockTail = gm->multiCoreParams.softmaxOutPreBlockTail;
    }
}

namespace SingleHeadPanel {
using namespace AscendC;
using namespace fa_base_matmul;
constexpr uint32_t ROWS = 8;
constexpr uint32_t WIDTH = 512;
constexpr uint32_t TILE = 128;
constexpr uint32_t DIM = 128;
constexpr uint8_t PREFIX_CHECKED = 5;
constexpr uint8_t SCORES_READY = 6;
constexpr uint8_t GRADIENT_READY = 7;
constexpr uint8_t PANEL_RELEASED = 15;

template <HardEvent E>
__aicore__ inline void SyncPipeline()
{
    auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(E));
    SetFlag<E>(id);
    WaitFlag<E>(id);
}

template <typename E>
__aicore__ inline __ubuf__ E* UbAddress(LocalTensor<E> x)
{
    return reinterpret_cast<__ubuf__ E*>(x.GetPhyAddr());
}

__aicore__ inline DataCopyExtParams OneBlockCopy(uint32_t size)
{
    return {1, size, 0, 0, 0};
}

__aicore__ inline FixpipeParamsC310<CO2Layout::ROW_MAJOR> MakeFixpipeParams(uint32_t rows, uint32_t cols,
                                                                            uint32_t stride)
{
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> p{};
    p.mSize = rows;
    p.nSize = cols;
    p.srcStride = (rows + 15) / 16 * 16;
    p.dstStride = stride;
    p.params.ndNum = 1;
    return p;
}

struct Scratch {
    // Fixed views in the two 64 KiB MM2 score buffers, idle during the panel.
    LocalTensor<float> indicesAndScores;
    LocalTensor<float> targetsAndGradients;

    __aicore__ inline LocalTensor<uint32_t> Indices(uint32_t row)
    {
        return indicesAndScores.template ReinterpretCast<uint32_t>()[row * WIDTH];
    }
    __aicore__ inline LocalTensor<float> Scores(uint32_t row)
    {
        return indicesAndScores[(ROWS + row) * WIDTH];
    }
    __aicore__ inline LocalTensor<float> Slots(uint32_t row)
    {
        return indicesAndScores[(2 * ROWS + row) * WIDTH];
    }
    __aicore__ inline LocalTensor<float> VectorScratch()
    {
        return indicesAndScores[3 * ROWS * WIDTH];
    }
    __aicore__ inline LocalTensor<float> PhysicalScratch()
    {
        return indicesAndScores[(3 * ROWS + 1) * WIDTH];
    }
    __aicore__ inline LocalTensor<float> Weight()
    {
        return indicesAndScores[(3 * ROWS + 2) * WIDTH];
    }
    __aicore__ inline LocalTensor<float> DWeight()
    {
        return indicesAndScores[(3 * ROWS + 2) * WIDTH + 64];
    }
    __aicore__ inline LocalTensor<float> Sum()
    {
        return indicesAndScores[(3 * ROWS + 2) * WIDTH + 128];
    }
    __aicore__ inline LocalTensor<float> Marker()
    {
        return indicesAndScores[(3 * ROWS + 2) * WIDTH + 192];
    }
    __aicore__ inline LocalTensor<float> Target(uint32_t row)
    {
        return targetsAndGradients[row * WIDTH];
    }
    __aicore__ inline LocalTensor<half> GradRow(uint32_t row)
    {
        return targetsAndGradients[ROWS * WIDTH].template ReinterpretCast<half>()[row * WIDTH];
    }
    __aicore__ inline LocalTensor<half> GradTile()
    {
        return targetsAndGradients[(ROWS + ROWS) * WIDTH].template ReinterpretCast<half>();
    }
    __aicore__ inline LocalTensor<half> GradNz()
    {
        return targetsAndGradients[(ROWS + ROWS) * WIDTH + ROWS * TILE].template ReinterpretCast<half>();
    }

    // InitMMResBuf reserves L1; one-head <=512-key ordinary tiles stay below KEY_OFFSET.
    static constexpr uint32_t KEY_OFFSET = 192 * 1024;
    static constexpr uint32_t QUERY_OFFSET = KEY_OFFSET + WIDTH * DIM * sizeof(half);
    static constexpr uint32_t GRAD_OFFSET = QUERY_OFFSET + 16 * 1024;
    static_assert(WIDTH * DIM * sizeof(half) + 2 * 16 * DIM * sizeof(half) <= KEY_OFFSET);
    static_assert(GRAD_OFFSET + 16 * WIDTH * sizeof(half) <= L1_MAX_SIZE);
    static_assert(((3 * ROWS + 2) * WIDTH + 192 + 8) * sizeof(float) <= 64 * 1024);
    static_assert(((ROWS + ROWS) * WIDTH + ROWS * TILE) * sizeof(float) + 16 * TILE * sizeof(half) <= 64 * 1024);
    LocalTensor<half> keys{TPosition::A1, KEY_OFFSET, WIDTH* DIM};
    LocalTensor<half> query{TPosition::A1, QUERY_OFFSET, 16 * DIM};
    LocalTensor<half> grad{TPosition::A1, GRAD_OFFSET, 16 * WIDTH};
};

template <typename Vec>
__aicore__ inline bool ValidatePrefixes(Scratch& scratch, Vec& vec, int64_t row, uint32_t keyCount)
{
    DataCopyPad(scratch.Weight(), vec.weightGm[row], OneBlockCopy(ROWS * sizeof(float)), DataCopyPadExtParams<float>{});
    for (uint32_t r = 0; r < ROWS; ++r) {
        DataCopyPad(scratch.Indices(r).template ReinterpretCast<int32_t>(), vec.topKGm[(row + r) * keyCount],
                    OneBlockCopy(keyCount * 4), DataCopyPadExtParams<int32_t>{});
        DataCopyPad(scratch.Target(r), vec.attnSoftmaxL1Gm[(row + r) * keyCount], OneBlockCopy(keyCount * 4),
                    DataCopyPadExtParams<float>{});
    }
    SyncPipeline<HardEvent::MTE2_V>();
    for (uint32_t r = 0; r < ROWS; ++r) {
        Duplicate(scratch.VectorScratch(), 0.f, WIDTH);
        PipeBarrier<PIPE_V>();
        MarkPhysicalPrefix(UbAddress(scratch.VectorScratch()), UbAddress(scratch.Indices(r)), keyCount);
        PipeBarrier<PIPE_V>();
        ReduceSumVf(scratch.Sum()[r * 8], scratch.VectorScratch(), keyCount);
        PipeBarrier<PIPE_V>();
    }
    SyncPipeline<HardEvent::V_S>();
    for (uint32_t r = 0; r < ROWS; ++r) {
        if (scratch.Sum().GetValue(r * 8) != static_cast<float>(keyCount)) {
            return false;
        }
    }
    return true;
}

template <typename Vec>
__aicore__ inline void ComputeGradients(Scratch& scratch, Vec& vec, int64_t row, uint32_t keyCount)
{
    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SCORES_READY);
    SyncPipeline<HardEvent::MTE2_S>();
    for (uint32_t r = 0; r < ROWS; ++r) {
        auto score = scratch.Scores(r);
        auto slots = scratch.Slots(r);
        auto delta = scratch.VectorScratch();
        auto physical = scratch.PhysicalScratch();
        auto target = scratch.Target(r);
        auto dw = scratch.DWeight()[r * 8];
        Muls(physical, score, scratch.Weight().GetValue(r), keyCount);
        PipeBarrier<PIPE_V>();
        MapPhysicalPrefix<false>(UbAddress(slots), UbAddress(physical), UbAddress(scratch.Indices(r)), keyCount);
        PipeBarrier<PIPE_V>();
        if (keyCount % 64 == 0) {
            ProcessVec2SingleVf<float, true>(slots, slots, keyCount);
        } else {
            ProcessVec2SingleVf<float, false>(slots, slots, keyCount);
        }
        ReduceSumVf(scratch.Sum(), target, keyCount);
        SyncPipeline<HardEvent::V_S>();
        Muls(delta, slots, scratch.Sum().GetValue(0), keyCount);
        PipeBarrier<PIPE_V>();
        Sub(delta, delta, target, keyCount);
        PipeBarrier<PIPE_V>();
        MapPhysicalPrefix<true>(UbAddress(physical), UbAddress(delta), UbAddress(scratch.Indices(r)), keyCount);
        PipeBarrier<PIPE_V>();
        BuildSingleHeadRowGradient(UbAddress(scratch.GradRow(r)), UbAddress(score), UbAddress(physical),
                                   UbAddress(delta), UbAddress(scratch.Weight()[r]), keyCount);
        PipeBarrier<PIPE_V>();
        ReduceSumVf(dw, delta, keyCount);
        SyncPipeline<HardEvent::V_MTE3>();
        DataCopyPad(vec.softmaxOutGm[(row + r) * keyCount], slots, OneBlockCopy(keyCount * 4));
        DataCopyPad(vec.dWeightGm[row + r], dw, OneBlockCopy(4));
    }
    for (uint32_t k = 0; k < keyCount; k += TILE) {
        DataCopy(scratch.GradTile(), scratch.GradRow(0)[k], DataCopyParams{ROWS, 8, (WIDTH - TILE) / 16, 0});
        PipeBarrier<PIPE_V>();
        Ub2UbNd2Nz<half>(scratch.GradNz(), scratch.GradTile(), ROWS, TILE);
        SyncPipeline<HardEvent::V_MTE3>();
        DataCopy(scratch.grad[k * 16], scratch.GradNz(), DataCopyParams{8, ROWS, 0, 16 - ROWS});
        SyncPipeline<HardEvent::MTE3_V>();
    }
    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(GRADIENT_READY);
    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(PANEL_RELEASED);
}

template <typename Cube>
__aicore__ inline void ComputePanel(Scratch& scratch, Cube& cube, GlobalTensor<half>& keys, GlobalTensor<float>& dk,
                                    int64_t row, uint32_t keyCount)
{
    Nd2NzParams copyParams{};
    copyParams.ndNum = 1;
    copyParams.dValue = copyParams.srcDValue = DIM;
    copyParams.dstNzNStride = 1;
    copyParams.dstNzC0Stride = 16;
    copyParams.nValue = ROWS;
    DataCopy(scratch.query, cube.queryIndexGm[row * DIM], copyParams);
    for (uint32_t t = 0; t < keyCount; t += TILE) {
        copyParams.nValue = Min(keyCount - t, TILE);
        copyParams.dstNzC0Stride = (copyParams.nValue + 15) / 16 * 16;
        DataCopy(scratch.keys[t * DIM], keys[t * DIM], copyParams);
    }
    SyncPipeline<HardEvent::MTE2_MTE1>();
    for (uint32_t t = 0; t < keyCount; t += TILE) {
        const uint32_t size = Min(keyCount - t, TILE);
        auto acc = cube.commonL0CBuf.Get();
        acc.template Wait<HardEvent::FIX_M>();
        MMParam scoreParams{ROWS, size, DIM, false, true, true, true, UNITFLAG_DISABLE};
        MatmulBase<half, half, float, 128, 128, 128, ABLayout::MK, ABLayout::KN>(
            scratch.query, scratch.keys[t * DIM], cube.l0aBuf, cube.l0bBuf, acc.template GetTensor<float>(),
            scoreParams);
        acc.template Set<HardEvent::M_FIX>();
        acc.template Wait<HardEvent::M_FIX>();
        auto fixParams = MakeFixpipeParams(ROWS, (size + 7) / 8 * 8, WIDTH);
        fixParams.reluEn = true;
        fixParams.dualDstCtl = 0;
        fixParams.subBlockId = 0;
        Fixpipe<float, float, PFA_CFG_ROW_MAJOR_UB>(scratch.Scores(0)[t], acc.template GetTensor<float>(), fixParams);
        acc.template Set<HardEvent::FIX_M>();
    }
    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SCORES_READY);
    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(GRADIENT_READY);
    auto dqAccumulator = cube.mm4L0CSpecialBuf.Get();
    dqAccumulator.template Wait<HardEvent::FIX_M>();
    for (uint32_t t = 0; t < keyCount; t += TILE) {
        const uint32_t size = Min(keyCount - t, TILE);
        auto acc = cube.commonL0CBuf.Get();
        acc.template Wait<HardEvent::FIX_M>();
        MMParam dkParams{size, DIM, ROWS, true, false, true, true, UNITFLAG_DISABLE};
        MatmulBase<half, half, float, 128, 128, 128, ABLayout::MK, ABLayout::KN>(
            scratch.grad[t * 16], scratch.query, cube.l0aBuf, cube.l0bBuf, acc.template GetTensor<float>(), dkParams);
        acc.template Set<HardEvent::M_FIX>();
        acc.template Wait<HardEvent::M_FIX>();
        SetAtomicAdd<float>();
        Fixpipe<float, float, PFA_CFG_ROW_MAJOR_GM>(dk[t * DIM], acc.template GetTensor<float>(),
                                                    MakeFixpipeParams(size, DIM, DIM));
        SetAtomicNone();
        acc.template Set<HardEvent::FIX_M>();
        MMParam dqParams{ROWS, DIM, size, false, false, true, t == 0, UNITFLAG_DISABLE};
        MatmulBase<half, half, float, 128, 128, 128, ABLayout::MK, ABLayout::KN>(
            scratch.grad[t * 16], scratch.keys[t * DIM], cube.l0aBuf, cube.l0bBuf,
            dqAccumulator.template GetTensor<float>(), dqParams);
    }
    dqAccumulator.template Set<HardEvent::M_FIX>();
    dqAccumulator.template Wait<HardEvent::M_FIX>();
    auto fixParams = MakeFixpipeParams(ROWS, DIM, DIM);
    fixParams.quantPre = QuantMode_t::F322F16;
    Fixpipe<half, float, PFA_CFG_ROW_MAJOR_GM>(cube.mm4ResGm[row * DIM], dqAccumulator.template GetTensor<float>(),
                                               fixParams);
    dqAccumulator.template Set<HardEvent::FIX_M>();
    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(PANEL_RELEASED);
}
} // namespace SingleHeadPanel

template <bool Enabled, typename DT>
struct PrefixKeySource {};

template <typename DT>
struct PrefixKeySource<true, DT> {
    GlobalTensor<DT> inputKeys;
};

template <typename CubeBlockType, typename VecBlockType>
class SparseLightningIndexerKLLossGradKernelBase
    : private PrefixKeySource<VecBlockType::PreloadsCausalKeys,
                              typename CubeBlockTraits<CubeBlockType>::INPUT_T_TRAITS> {
public:
    ARGS_TRAITS;
    static constexpr bool CompensateGrad = CubeBlockTraits<CubeBlockType>::compensatesGradient;

    struct ShortKeySlots {
        int64_t base[2] = {-1, -1};
        uint32_t rows[2] = {};
    };

    __aicore__ inline SparseLightningIndexerKLLossGradKernelBase(){};
    template <bool Preload = false>
    __aicore__ inline void Init(GM_ADDR query, GM_ADDR key, GM_ADDR weight, GM_ADDR sparseIndices,
                                GM_ADDR attnSoftmaxL1, GM_ADDR cuSeqlensQ, GM_ADDR cuSeqlensK, GM_ADDR sequsedQ,
                                GM_ADDR sequsedK, GM_ADDR cmpResidualK, GM_ADDR metadata, GM_ADDR dQuery, GM_ADDR dKey,
                                GM_ADDR dWeight, GM_ADDR softmaxOut, GM_ADDR workspace,
                                const optiling::SparseLightningIndexerGradRegBaseTilingData* __restrict tiling,
                                TPipe* tPipe);
    __aicore__ inline void Process();
    template <TndRowPipeline Mode = TndRowPipeline::STANDARD>
    __aicore__ inline void ProcessNormal();
    __aicore__ inline void ProcessDeter();
    __aicore__ inline void ProcessSingleHeadPanels(GM_ADDR key);

private:
    template <TndRowPipeline Mode>
    __aicore__ inline void ProcessResidentRow(SLIGradRunInfo& row);
    __aicore__ inline void ProcessResidentDeterRow(SLIGradRunInfo& row);
    template <bool SharedKeys>
    __aicore__ inline void ProcessSingleRow(SLIGradRunInfo& row, uint32_t slot, bool overlap, ShortKeySlots& held);
    __aicore__ inline void ProcessSY(SLIGradRunInfo& runInfo, int64_t taskId, int64_t bIdx, int64_t s1Idx);
    __aicore__ inline void ProcessP(SLIGradRunInfo& runInfo, int64_t taskId, int64_t bIdx, int64_t s1Idx);
    __aicore__ inline void PreloadPrefixKeys(const SLIGradRunInfo& runInfo);

    __aicore__ inline void GetTndSeqLen(const int64_t t1Idx, int64_t& bIdx);
    __aicore__ inline void FindPhysicalQuerySentence(int64_t rank, int64_t& sentenceEnd);
    __aicore__ inline int32_t GetS2SparseLen(int32_t s1Idx, int32_t actualSeqLensQ, int32_t actualSeqLensK,
                                             int32_t cmpResidualK, int64_t cmpRatio, SLISparseMode sparseMode);
    __aicore__ inline int32_t GetCmpResidualK(int32_t bIdx, int32_t defaultLens);
    __aicore__ inline void SetRunInfo(SLIGradRunInfo& runInfo, int64_t taskId);
    __aicore__ inline void SetRunInfoP(SLIGradRunInfo& runInfo);
    __aicore__ inline void SetSYRunInfo(SLIGradKRunInfo& kRunInfo, SLIGradRunInfo& runInfo, int64_t s2TaskId);
    __aicore__ inline void SetPRunInfo(SLIGradKRunInfo& kRunInfo, SLIGradRunInfo& runInfo, int64_t s2TaskId);
    __aicore__ inline void SetSYSingleRunInfo(SLIGradKRunInfo& kRunInfo, SLIGradRunInfo& runInfo, int64_t s2TaskId,
                                              int64_t taskId);
    __aicore__ inline void SetPSingleRunInfo(SLIGradKRunInfo& kRunInfo, SLIGradRunInfo& runInfo, int64_t s2TaskId,
                                             int64_t taskId);
    __aicore__ inline SLIGradKRunInfo ResidentTile(const SLIGradRunInfo& row, uint32_t t) const;
    __aicore__ inline int64_t GetEmptyDeterWaveCount(const SLIGradRunInfo& runInfo) const;

    __aicore__ inline void SetConstInfo();
    __aicore__ inline void InitMMResBuf();
    __aicore__ inline void InitWorkspace(__gm__ uint8_t* workspace);
    template <typename DT>
    __aicore__ inline void WriteZeroSpan(const LocalTensor<uint8_t>& zeros, GlobalTensor<DT> dst, uint64_t elements);
    __aicore__ inline void FreeBuf();

    TPipe* pipe = nullptr;
    const optiling::SparseLightningIndexerGradRegBaseTilingData* __restrict tilingData = nullptr;

    GM_ADDR actualSeqQlenAddr;
    GM_ADDR actualSeqKvlenAddr;
    GM_ADDR usedSeqQlenAddr;
    GM_ADDR usedSeqKvlenAddr;
    GM_ADDR cmpResidualKAddr;
    GM_ADDR metadataGm;
    GM_ADDR sparseIndicesGm;

    // workspace & outputs
    GlobalTensor<T> reduceSumRes;
    GlobalTensor<T> reluRes;
    GlobalTensor<INPUT_T> gatherSYRes;
    GlobalTensor<T> scatterAddResGm;
    GlobalTensor<T> scatterAddResPong;
    GlobalTensor<T> softmaxOutGm;
    GlobalTensor<T> dWeightGm;
    GlobalTensor<OUT_T> dqGm;
    GlobalTensor<T> bmm3Res;

    // CV shared buffers
    BufferManager<BufferType::UB> ubBufferManager;
    BufferManager<BufferType::L1> l1BufferManager;
    ScoreBuffers bmm1Buffers;
    BuffersPolicyDB<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> bmm3Buffer;
    LocalTensor<INPUT_T> gatheredKeysL1;
    BuffersPolicySingleBuffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_BOTH> reluGradResL1Buf;

    SLIGradConstInfo constInfo;
    CubeBlockType cubeBlock;
    VecBlockType vecBlock;

    int64_t coreNum = 0;
    int64_t curS1 = 0;
    int64_t curS2 = 0;
    int64_t usedS1 = 0;
    int64_t usedS2 = 0;
    int64_t curT1Start = 0;
    int64_t cachedBatchIdx = -1;
    int32_t curCmpResidualK = 0;

    int64_t processBS1ByCore = 0;
    int64_t usedCoreNum = 0;
    uint32_t cBlockIdx = 0;
    uint32_t vBlockIdx = 0;
    int64_t usedT1Index = 0;
    int64_t usedT1Offset = 0;
    int64_t nextUsedT1Offset = 0;
    int64_t bIndex = HasSequsedQ ? -1 : 0;
    int64_t s1Index = 0;
    int64_t t1Index = 0;
    int64_t t2Index = 0;

    uint32_t qPreBlockFactor = 0;
    uint32_t qPreBlockTotal = 0;
    uint32_t qPreBlockTail = 0;
    uint32_t weightPreBlockFactor = 0;
    uint32_t weightPreBlockTotal = 0;
    uint32_t weightPreBlockTail = 0;
    uint32_t softmaxOutPreBlockFactor = 0;
    uint32_t softmaxOutPreBlockTotal = 0;
    uint32_t softmaxOutPreBlockTail = 0;
    uint32_t initdqSize = 0;
    uint64_t dqOffset = 0;
    uint32_t initdweightSize = 0;
    uint64_t dweightOffset = 0;
    uint32_t initsoftMaxSize = 0;
    uint64_t softMaxOffset = 0;
};

template <typename CubeBlockType, typename VecBlockType>
template <bool Preload>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::Init(
    GM_ADDR query, GM_ADDR key, GM_ADDR weight, GM_ADDR sparseIndices, GM_ADDR attnSoftmaxL1, GM_ADDR cuSeqlensQ,
    GM_ADDR cuSeqlensK, GM_ADDR sequsedQ, GM_ADDR sequsedK, GM_ADDR cmpResidualK, GM_ADDR metadata, GM_ADDR dQuery,
    GM_ADDR dKey, GM_ADDR dWeight, GM_ADDR softmaxOut, GM_ADDR workspace,
    const optiling::SparseLightningIndexerGradRegBaseTilingData* __restrict tiling, TPipe* tPipe)
{
    pipe = tPipe;
    tilingData = tiling;
    metadataGm = metadata;
    sparseIndicesGm = sparseIndices;
    SetConstInfo();
    actualSeqQlenAddr = cuSeqlensQ;
    actualSeqKvlenAddr = cuSeqlensK;
    usedSeqQlenAddr = sequsedQ;
    usedSeqKvlenAddr = sequsedK;
    cmpResidualKAddr = cmpResidualK;
    softmaxOutGm.SetGlobalBuffer((__gm__ T*)softmaxOut);
    dWeightGm.SetGlobalBuffer((__gm__ T*)dWeight);
    dqGm.SetGlobalBuffer((__gm__ OUT_T*)dQuery);

    InitMMResBuf();
    InitWorkspace(workspace);

    if ASCEND_IS_AIV {
        vecBlock.InitParams(constInfo, tilingData);
        vecBlock.InitGlobalBuffer(key, weight, sparseIndices, attnSoftmaxL1, dKey, dWeight, softmaxOut, gatherSYRes,
                                  reluRes, reduceSumRes, scatterAddResGm, scatterAddResPong, bmm3Res, cuSeqlensQ,
                                  cuSeqlensK, sequsedQ, sequsedK, cmpResidualK);
        vecBlock.InitBuffers(pipe);
    } else if ASCEND_IS_AIC {
        cubeBlock.SetCubeBlockParams(tPipe, &l1BufferManager);
        cubeBlock.InitCubeBuffers(constInfo);
        if constexpr (Preload) {
            // This resident pipeline holds every gathered tile in L1. Reuse the idle spill descriptor for input K.
            gatherSYRes.SetGlobalBuffer(reinterpret_cast<__gm__ INPUT_T*>(key));
        }
        if constexpr (VecBlockType::PreloadsCausalKeys) {
            this->inputKeys.SetGlobalBuffer(reinterpret_cast<__gm__ INPUT_T*>(key));
        }
        cubeBlock.InitGlobalBuffer(query, dQuery, reluRes, gatherSYRes, bmm3Res);
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::Process()
{
    if constexpr (Deterministic) {
        ProcessDeter();
    } else {
        ProcessNormal();
    }
}

template <typename CubeBlockType, typename VecBlockType>
template <TndRowPipeline Mode>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::ProcessNormal()
{
    int64_t taskId = 0;
    int64_t sentenceEnd = 0;
    SLIGradRunInfo runInfo;
    ShortKeySlots held;
    bool lastSingle = false;
    uint32_t slot = 0;
    for (int32_t i = 0; i < processBS1ByCore; i++) {
        this->usedT1Index = this->cBlockIdx + this->usedCoreNum * i;
        if constexpr (Mode == TndRowPipeline::SHORT_CAUSAL_WINDOW && Layout_Q == SLILayout::TND && !HasSequsedQ) {
            FindPhysicalQuerySentence(usedT1Index, sentenceEnd);
        } else {
            GetTndSeqLen(usedT1Index, bIndex);
        }
        SetRunInfo(runInfo, taskId);
        if constexpr (Mode == TndRowPipeline::REUSED_RESIDENT) {
            // MM2 owns two full score slots, disjoint from both MM3 destinations.
            runInfo.firstResidentReluTile = Max(runInfo.s2LoopTimes - static_cast<int32_t>(MODE_NUM_2), 0);
        }
        if (runInfo.s2LoopTimes == 0) {
            if constexpr ((Layout_Q == SLILayout::TND || HasSequsedQ || HasSequsedK) &&
                          SparseMode == SLISparseMode::RightDown) {
                // Every following task on this core advances one core stride in the same sentence.
                const int64_t remaining = static_cast<int64_t>(runInfo.actS1Size) - runInfo.s1Idx - 1;
                if (remaining >= usedCoreNum) {
                    const int64_t ratio = constInfo.cmpRatio;
                    const int64_t visibleTail = runInfo.actS2Size == 0 ?
                                                    0 :
                                                    (static_cast<int64_t>(runInfo.actS2Size) - 1) * ratio +
                                                        (ratio == 1 ? 0 : runInfo.cmpResidualK) + 1;
                    const int64_t emptyRemaining = remaining - Max(visibleTail, static_cast<int64_t>(0));
                    if (emptyRemaining >= usedCoreNum) {
                        const int64_t skip = Min(emptyRemaining / usedCoreNum, processBS1ByCore - i - 1);
                        i += skip;
                        taskId += skip;
                    }
                }
            }
            taskId++;
            continue;
        }
        constexpr bool shortCausalWindow = Mode == TndRowPipeline::SHORT_CAUSAL_WINDOW;
        constexpr bool sharedKeys = Mode == TndRowPipeline::SHORT_SHARED_KEYS || Mode == TndRowPipeline::MIXED_SHORT;
        if constexpr (Mode == TndRowPipeline::MIXED_SHORT || shortCausalWindow || sharedKeys) {
            constexpr int32_t mixedMaxKeys =
                VEC_SY_BASESIZE < (ARCH92_MM3_SLAB_BYTES / (SLIGradConstInfo::dSizeQueryIndex * sizeof(T))) ?
                    static_cast<int32_t>(VEC_SY_BASESIZE) :
                    static_cast<int32_t>(ARCH92_MM3_SLAB_BYTES / (SLIGradConstInfo::dSizeQueryIndex * sizeof(T)));
            constexpr int32_t maxSingleKeys = shortCausalWindow ? 31 : mixedMaxKeys;
            if (runInfo.kRealSize <= maxSingleKeys) {
                ProcessSingleRow<sharedKeys>(runInfo, slot, lastSingle, held);
                slot ^= 1;
                lastSingle = true;
                ++taskId;
                continue;
            }
            if constexpr (sharedKeys) {
                if (lastSingle) {
                    held.base[0] = held.base[1] = -1;
                }
            }
            lastSingle = false;
            if constexpr (sharedKeys && mixedMaxKeys == VEC_SY_BASESIZE) {
                if (runInfo.s2LoopTimes <= constInfo.gatherL1Slots) {
                    runInfo.firstResidentReluTile =
                        Max(runInfo.s2LoopTimes - MaxSliceReluSlots(constInfo.gSizeQueryIndex), 0);
                    ProcessResidentRow<TndRowPipeline::REUSED_RESIDENT>(runInfo);
                    ++taskId;
                    continue;
                }
            }
            if constexpr (shortCausalWindow) {
                if (runInfo.s2LoopTimes <= 2 && runInfo.s2LoopTimes <= constInfo.gatherL1Slots) {
                    runInfo.firstResidentReluTile = 0;
                    ProcessResidentRow<Mode>(runInfo);
                    ++taskId;
                    continue;
                }
            }
        }
        if constexpr (Mode != TndRowPipeline::STANDARD && Mode != TndRowPipeline::MIXED_SHORT && !shortCausalWindow &&
                      !sharedKeys) {
            // Host selects this pipeline only when all of the row's key tiles fit in L1.
            ProcessResidentRow<Mode>(runInfo);
        } else {
            ProcessSY(runInfo, taskId, bIndex, s1Index);
            if ASCEND_IS_AIV {
                if (runInfo.firstResidentReluTile > 0) {
                    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_RELU_TO_V6_FLAG);
                }
                CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_ST_TO_P_FLAG);
            } else {
                if (runInfo.firstResidentReluTile > 0) {
                    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_RELU_TO_V6_FLAG);
                }
                CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_ST_TO_P_FLAG);
            }
            SetRunInfoP(runInfo);
            ProcessP(runInfo, taskId, bIndex, s1Index);
        }
        taskId++;
    }
    SyncAll<false>();
    if constexpr (Mode == TndRowPipeline::REUSED_RESIDENT || Mode == TndRowPipeline::SHORT_SHARED_KEYS) {
        // Drain the resident row's cross-core flags before V8 resets the vector buffers.
        FreeBuf();
    }
    if ASCEND_IS_AIV {
        if constexpr (Mode == TndRowPipeline::SHORT) {
            vecBlock.ProcessPairedVector8(bmm3Buffer.GetPre().template GetTensor<T>(), PreviousTile<T>(bmm3Buffer, 1),
                                          bmm1Buffers.GetPre().template GetTensor<OUT_T>(),
                                          PreviousTile<OUT_T>(bmm1Buffers, 1));
        } else if (!vecBlock.TryShortVector8()) {
            vecBlock.ReInitBuffers(pipe);
            vecBlock.ProcessVector8();
        }
    }
    if constexpr (Mode != TndRowPipeline::REUSED_RESIDENT && Mode != TndRowPipeline::SHORT_SHARED_KEYS) {
        FreeBuf();
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::ProcessDeter()
{
    int64_t taskId = 0;
    DeterBatchCursor batchCursor;
    SLIGradRunInfo runInfo;
    for (; taskId < processBS1ByCore; ++taskId) {
        if ASCEND_IS_AIV {
            vecBlock.ResetShortIndices();
        }
        this->usedT1Index = this->cBlockIdx + this->usedCoreNum * taskId;
        GetTndSeqLen(usedT1Index, bIndex);
        SetRunInfo(runInfo, taskId);
        if (runInfo.s2LoopTimes == 0) {
            const int64_t emptyWaves = GetEmptyDeterWaveCount(runInfo);
            if (emptyWaves != 0) {
                taskId += emptyWaves - 1;
                continue;
            }
            if ASCEND_IS_AIC {
                CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V7_TO_C3_FLAG[runInfo.taskIdMod2]);
                CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C3_TO_V7_FLAG[runInfo.taskIdMod2]);
            }
            if ASCEND_IS_AIV {
                vecBlock.ProcessVector7Deter(runInfo, batchCursor, this->bmm3Buffer.Get());
                CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V7_TO_C3_FLAG[runInfo.taskIdMod2]);
            }
            continue;
        }
        if (runInfo.s2LoopTimes <= constInfo.gatherL1Slots) {
            ProcessResidentDeterRow(runInfo);
        } else {
            ProcessSY(runInfo, taskId, bIndex, s1Index);
            if ASCEND_IS_AIV {
                if (runInfo.firstResidentReluTile > 0) {
                    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_RELU_TO_V6_FLAG);
                }
                CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_ST_TO_P_FLAG);
            } else {
                if (runInfo.firstResidentReluTile > 0) {
                    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_RELU_TO_V6_FLAG);
                }
                CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_ST_TO_P_FLAG);
            }
            SetRunInfoP(runInfo);
            if ASCEND_IS_AIC {
                CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V7_TO_C3_FLAG[runInfo.taskIdMod2]);
            }
            ProcessP(runInfo, taskId, bIndex, s1Index);
            if ASCEND_IS_AIC {
                CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C3_TO_V7_FLAG[runInfo.taskIdMod2]);
            }
        }
        if ASCEND_IS_AIV {
            vecBlock.ProcessVector7Deter(runInfo, batchCursor, this->bmm3Buffer.Get());
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V7_TO_C3_FLAG[runInfo.taskIdMod2]);
        }
    }
    if (processBS1ByCore < constInfo.formerCoreProcessNNum) {
        const uint32_t extraSlot = taskId & 1;
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V7_TO_C3_FLAG[extraSlot]);
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C3_TO_V7_FLAG[extraSlot]);
        }
        if ASCEND_IS_AIV {
            vecBlock.ResetShortIndices();
            SLIGradRunInfo runInfoExtra{};
            runInfoExtra.taskId = taskId;
            runInfoExtra.taskIdMod2 = extraSlot;
            vecBlock.ProcessVector7Deter(runInfoExtra, batchCursor, this->bmm3Buffer.Get());
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V7_TO_C3_FLAG[extraSlot]);
        }
    }
    FreeBuf();
    SyncAll<false>();
    if ASCEND_IS_AIV {
        if (!vecBlock.TryShortVector8()) {
            vecBlock.ReInitBuffers(pipe);
            vecBlock.ProcessVector8();
        }
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::ProcessSingleHeadPanels(
    GM_ADDR key)
{
    using namespace SingleHeadPanel;
    if (usedCoreNum == 0 || constInfo.totalNum < static_cast<int64_t>(ROWS) * usedCoreNum) {
        ProcessNormal<TndRowPipeline::REUSED_RESIDENT>();
        return;
    }
    GlobalTensor<half> physicalK;
    physicalK.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(key));
    const int64_t qCount = constInfo.totalNum;
    const uint32_t width = constInfo.kSize;
    const uint32_t groups = usedCoreNum;
    // Panel scratch needs two 64 KiB views; reuse idle MM2 score slots so MM3 can stay at 4 KiB on dav_3510.
    Scratch scratch{bmm1Buffers.GetPre().template GetTensor<float>(), PreviousTile<float>(bmm1Buffers, 1)};
    for (int64_t first = static_cast<int64_t>(cBlockIdx) * ROWS; groups && cBlockIdx < groups && first < qCount;
         first += static_cast<int64_t>(groups) * ROWS) {
        const uint32_t rows = Min(static_cast<int64_t>(ROWS), qCount - first);
        usedT1Index = first;
        GetTndSeqLen(usedT1Index, bIndex);
        SLIGradRunInfo row;
        SetRunInfo(row, first);
        bool fullPanel = rows == ROWS && row.s1Idx + static_cast<int32_t>(ROWS) <= curS1 && row.kRealSize == width &&
                         row.s2LoopTimes > 0 && width <= WIDTH;
        if (fullPanel) {
            PipeBarrier<PIPE_ALL>();
            if ASCEND_IS_AIV {
                fullPanel = ValidatePrefixes(scratch, vecBlock, first, width);
                Duplicate(scratch.Marker(), fullPanel ? 1.f : 0.f, 8);
                SyncPipeline<HardEvent::V_MTE3>();
                DataCopy(reduceSumRes, scratch.Marker(), 8);
                CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(PREFIX_CHECKED);
                CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(PREFIX_CHECKED);
            } else {
                CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(PREFIX_CHECKED);
                SyncPipeline<HardEvent::MTE2_S>();
                DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(reduceSumRes);
                fullPanel = reduceSumRes.GetValue(0) == 1.f;
                CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(PREFIX_CHECKED);
            }
        }
        if (fullPanel) {
            if ASCEND_IS_AIV {
                ComputeGradients(scratch, vecBlock, first, width);
            } else {
                ComputePanel(scratch, cubeBlock, physicalK, scatterAddResGm, first, width);
            }
            continue;
        }
        for (uint32_t i = 0; i < rows; ++i) {
            usedT1Index = first + i;
            GetTndSeqLen(usedT1Index, bIndex);
            SetRunInfo(row, first + i);
            if (row.s2LoopTimes == 0) {
                continue;
            }
            row.firstResidentReluTile = Max(row.s2LoopTimes - static_cast<int32_t>(MODE_NUM_2), 0);
            ProcessResidentRow<TndRowPipeline::REUSED_RESIDENT>(row);
        }
    }
    SyncAll<false>();
    if ASCEND_IS_AIV {
        if (!vecBlock.TryShortVector8()) {
            vecBlock.ReInitBuffers(pipe);
            vecBlock.ProcessVector8();
        }
    }
    FreeBuf();
}

template <typename CubeBlockType, typename VecBlockType>
template <TndRowPipeline Mode>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::ProcessResidentRow(
    SLIGradRunInfo& row)
{
    constexpr bool preload = Mode == TndRowPipeline::PREFETCH || Mode == TndRowPipeline::SHORT;
    constexpr bool shortRows = Mode == TndRowPipeline::SHORT;
    const uint32_t tiles = row.s2LoopTimes;
    row.s2TailSize = (row.s2RealSize - 1) % VEC_SY_BASESIZE + 1;
    if ASCEND_IS_AIV {
        // The preceding row's MM4 must release its L1 key slots before V0 starts a new row.
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_RELU_FLAG);
        vecBlock.CopyInWeight(row);
        vecBlock.template PrepareRowIndices<shortRows, Mode == TndRowPipeline::SHORT_CAUSAL_WINDOW>(row);
        if constexpr (preload) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_PREFIX_K_READY);
        }
        auto last = ResidentTile(row, 0);
        row.s2CurSize = 0;
        vecBlock.template ProcessVector0<preload>(gatheredKeysL1, row, last);
        for (uint32_t t = 1; t < tiles; ++t) {
            auto curr = ResidentTile(row, t);
            row.s2CurSize = t * VEC_SY_BASESIZE;
            vecBlock.template ProcessVector0<preload>(gatheredKeysL1[curr.gatherL1Offset], row, curr);
            row.s2CurSize -= VEC_SY_BASESIZE;
            auto sy = bmm1Buffers.Get();
            vecBlock.ProcessVector1(sy, row, last);
            last = curr;
        }
        row.s2CurSize = (tiles - 1) * VEC_SY_BASESIZE;
        auto sy = bmm1Buffers.Get();
        if (shortRows && tiles == 1 && vecBlock.CanFuseShortGradient(row)) {
            vecBlock.ShortPrefixGradient(sy, reluGradResL1Buf.Get(), row);
            vecBlock.ProcessVector7(bmm3Buffer.Get(), row, last);
            return;
        }
        vecBlock.ProcessVector1(sy, row, last);
        vecBlock.ProcessVector2(row);
        if (row.firstResidentReluTile > 0) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_RELU_TO_V6_FLAG);
        }
        row.s2CurSize = 0;
        last = ResidentTile(row, 0);
        vecBlock.ProcessVector6(reluGradResL1Buf.Get(), gatheredKeysL1, bmm1Buffers, row, last);
        for (uint32_t t = 1; t < tiles; ++t) {
            auto curr = ResidentTile(row, t);
            row.s2CurSize = t * VEC_P_BASESIZE;
            vecBlock.ProcessVector6(reluGradResL1Buf.Get(), gatheredKeysL1[curr.gatherL1Offset], bmm1Buffers, row,
                                    curr);
            row.s2CurSize -= VEC_P_BASESIZE;
            vecBlock.ProcessVector7(bmm3Buffer.Get(), row, last);
            last = curr;
        }
        row.s2CurSize = (tiles - 1) * VEC_P_BASESIZE;
        vecBlock.ProcessVector7(bmm3Buffer.Get(), row, last);
    } else {
        if constexpr (preload) {
            auto reuse = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE1_MTE2));
            SetFlag<HardEvent::MTE1_MTE2>(reuse);
            WaitFlag<HardEvent::MTE1_MTE2>(reuse);
            for (uint32_t t = 0; t < tiles; ++t) {
                auto tile = ResidentTile(row, t);
                Nd2NzParams nd{};
                nd.ndNum = 1;
                nd.nValue = tile.s2RealBaseSize;
                nd.dValue = nd.srcDValue = SLIGradConstInfo::dSizeQueryIndex;
                nd.dstNzC0Stride = AlignTo(tile.s2RealBaseSize, static_cast<uint32_t>(BLOCK_SINGLE_LEN));
                nd.dstNzNStride = 1;
                DataCopy(gatheredKeysL1[tile.gatherL1Offset],
                         gatherSYRes[(row.accumS2Idx + t * VEC_SY_BASESIZE) * SLIGradConstInfo::dSizeQueryIndex], nd);
            }
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_PREFIX_K_READY);
        }
        for (uint32_t t = 0; t < tiles; ++t) {
            auto tile = ResidentTile(row, t);
            cubeBlock.ComputeMmSy(bmm1Buffers.Get(), gatheredKeysL1[tile.gatherL1Offset], row, constInfo, tile);
        }
        if (row.firstResidentReluTile > 0) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_RELU_TO_V6_FLAG);
        }
        for (uint32_t t = 0; t < tiles; ++t) {
            auto tile = ResidentTile(row, t);
            if constexpr (Layout_Q == SLILayout::BSND && std::is_same<INPUT_T, bfloat16_t>::value) {
                if (tile.isS2end && row.peakCorrection) {
                    ++tile.kProcessSize;
                }
            }
            cubeBlock.ComputeMm3(bmm3Buffer, reluGradResL1Buf.Get(), row, constInfo, tile);
            cubeBlock.ComputeMm4(reluGradResL1Buf.Get(), gatheredKeysL1[tile.gatherL1Offset], row, constInfo, tile,
                                 tile.isS2end);
        }
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V6_TO_RELU_FLAG);
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::ProcessResidentDeterRow(
    SLIGradRunInfo& row)
{
    const uint32_t tiles = row.s2LoopTimes;
    row.s2TailSize = (row.s2RealSize - 1) % VEC_SY_BASESIZE + 1;
    if ASCEND_IS_AIV {
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_RELU_FLAG);
        if (vecBlock.CanFuseShortDirectRow(row)) {
            auto tile = ResidentTile(row, 0);
            row.s2CurSize = 0;
            vecBlock.PrefetchShortDirectRow(row);
            vecBlock.template ProcessVector0<false, false, true>(gatheredKeysL1, row, tile);
            auto sy = bmm1Buffers.Get();
            vecBlock.ShortDirectGradient(sy, reluGradResL1Buf.Get(), row, tile);
            return;
        }
        vecBlock.CopyInWeight(row);
        vecBlock.PrepareRowIndices(row);
        auto last = ResidentTile(row, 0);
        row.s2CurSize = 0;
        vecBlock.ProcessVector0(gatheredKeysL1, row, last);
        for (uint32_t t = 1; t < tiles; ++t) {
            auto curr = ResidentTile(row, t);
            row.s2CurSize = t * VEC_SY_BASESIZE;
            vecBlock.ProcessVector0(gatheredKeysL1[curr.gatherL1Offset], row, curr);
            row.s2CurSize -= VEC_SY_BASESIZE;
            auto sy = bmm1Buffers.Get();
            vecBlock.ProcessVector1(sy, row, last);
            last = curr;
        }
        row.s2CurSize = (tiles - 1) * VEC_SY_BASESIZE;
        auto sy = bmm1Buffers.Get();
        vecBlock.ProcessVector1(sy, row, last);
        vecBlock.ProcessVector2(row);
        if (row.firstResidentReluTile > 0) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_RELU_TO_V6_FLAG);
        }
        for (uint32_t t = 0; t < tiles; ++t) {
            auto curr = ResidentTile(row, t);
            row.s2CurSize = t * VEC_P_BASESIZE;
            vecBlock.ProcessVector6(reluGradResL1Buf.Get(), gatheredKeysL1[curr.gatherL1Offset], bmm1Buffers, row,
                                    curr);
        }
    } else {
        for (uint32_t t = 0; t < tiles; ++t) {
            auto tile = ResidentTile(row, t);
            cubeBlock.ComputeMmSy(bmm1Buffers.Get(), gatheredKeysL1[tile.gatherL1Offset], row, constInfo, tile);
        }
        if (row.firstResidentReluTile > 0) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_RELU_TO_V6_FLAG);
        }
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V7_TO_C3_FLAG[row.taskIdMod2]);
        for (uint32_t t = 0; t < tiles; ++t) {
            auto tile = ResidentTile(row, t);
            cubeBlock.ComputeMm3(bmm3Buffer, reluGradResL1Buf.Get(), row, constInfo, tile);
            cubeBlock.ComputeMm4(reluGradResL1Buf.Get(), gatheredKeysL1[tile.gatherL1Offset], row, constInfo, tile,
                                 tile.isS2end);
        }
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V6_TO_RELU_FLAG);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C3_TO_V7_FLAG[row.taskIdMod2]);
    }
}

template <typename CubeBlockType, typename VecBlockType>
template <bool SharedKeys>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::ProcessSingleRow(
    SLIGradRunInfo& row, uint32_t slot, bool overlap, ShortKeySlots& held)
{
    row.s2TailSize = row.s2RealSize;
    row.s2CurSize = 0;
    row.firstResidentReluTile = 0;
    auto tile = ResidentTile(row, 0);
    auto keys = gatheredKeysL1[slot * ARCH92_KEY_TILE_ELEMENTS];
    if ASCEND_IS_AIV {
        if (!overlap) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_RELU_FLAG);
        }
        vecBlock.CopyInWeight(row);
        if constexpr (SharedKeys) {
            if (vecBlock.PrepareShortPrefix(row)) {
                const uint32_t stride = AlignTo(row.kRealSize, static_cast<uint32_t>(BLOCK_SINGLE_LEN));
                const uint32_t fill = Min(stride, row.actS2Size);
                if (held.base[slot] == row.accumS2Idx && held.rows[slot] == fill) {
                    vecBlock.ReuseShortKeys(row, tile);
                } else {
                    auto copy = tile;
                    copy.s2RealBaseSize = fill;
                    vecBlock.ProcessVector0(keys, row, copy);
                    held.base[slot] = row.accumS2Idx;
                    held.rows[slot] = fill;
                }
            } else {
                held.base[slot] = -1;
                vecBlock.template ProcessVector0<false, false, true>(keys, row, tile);
            }
        } else {
            vecBlock.ResetKeyHistory();
            vecBlock.template ProcessVector0<false, true>(keys, row, tile);
        }
        if (overlap) {
            // Only V0 uses the alternate K slot before the preceding MM4 releases its operands.
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_RELU_FLAG);
        }
        auto score = bmm1Buffers.Get();
        vecBlock.ProcessVector1(score, row, tile);
        vecBlock.ProcessVector2(row);
        vecBlock.ProcessVector6(reluGradResL1Buf.Get(), keys, bmm1Buffers, row, tile);
        vecBlock.template ScatterShortRow<SharedKeys>(bmm3Buffer.Get(), row, tile);
    } else {
        cubeBlock.ComputeMmSy(bmm1Buffers.Get(), keys, row, constInfo, tile);
        cubeBlock.ComputeMm3(bmm3Buffer, reluGradResL1Buf.Get(), row, constInfo, tile);
        cubeBlock.ComputeMm4(reluGradResL1Buf.Get(), keys, row, constInfo, tile, true);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V6_TO_RELU_FLAG);
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::PreloadPrefixKeys(
    const SLIGradRunInfo& runInfo)
{
    auto slotReleased = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE1_MTE2));
    SetFlag<HardEvent::MTE1_MTE2>(slotReleased);
    WaitFlag<HardEvent::MTE1_MTE2>(slotReleased);
    constexpr uint32_t dim = SLIGradConstInfo::dSizeQueryIndex;
    for (int32_t tile = 0; tile < runInfo.s2LoopTimes; ++tile) {
        const uint32_t rows = tile + 1 == runInfo.s2LoopTimes ? runInfo.s2TailSize : VEC_SY_BASESIZE;
        Nd2NzParams layout{};
        layout.ndNum = 1;
        layout.nValue = rows;
        layout.dValue = layout.srcDValue = dim;
        layout.dstNzC0Stride = AlignTo(rows, static_cast<uint32_t>(BLOCK_SINGLE_LEN));
        layout.dstNzNStride = 1;
        const int64_t firstKey = runInfo.accumS2Idx + tile * VEC_SY_BASESIZE;
        DataCopy(gatheredKeysL1[tile * ARCH92_KEY_TILE_ELEMENTS], this->inputKeys[firstKey * dim], layout);
    }
    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_PREFIX_K_READY);
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::ProcessSY(
    SLIGradRunInfo& runInfo, int64_t taskId, int64_t bIdx, int64_t s1Idx)
{
    bool notLastLoop = true;
    SLIGradKRunInfo kRunInfos[MODE_NUM_2];
    if ASCEND_IS_AIV {
        // MM4 must finish reading the preceding row before V0 can recycle its L1 slots.
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_RELU_FLAG);
        vecBlock.CopyInWeight(runInfo);
        vecBlock.PrepareRowIndices(runInfo);
        if constexpr (VecBlockType::PreloadsCausalKeys) {
            if (CanPreloadPrefixKeys(runInfo, constInfo)) {
                CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_PREFIX_K_READY);
            }
        }
    } else if constexpr (VecBlockType::PreloadsCausalKeys) {
        if (CanPreloadPrefixKeys(runInfo, constInfo)) {
            PreloadPrefixKeys(runInfo);
        }
    }
    for (int32_t s2TaskId = 0; s2TaskId < runInfo.s2LoopTimes + 1; ++s2TaskId) {
        SLIGradKRunInfo& kRunInfoNeg0 = kRunInfos[s2TaskId % MODE_NUM_2];
        SLIGradKRunInfo& kRunInfoNeg1 = kRunInfos[(s2TaskId + 1) % MODE_NUM_2];
        if (s2TaskId == runInfo.s2LoopTimes) {
            notLastLoop = false;
        }
        if (s2TaskId >= 0 && notLastLoop) {
            SetSYRunInfo(kRunInfoNeg0, runInfo, s2TaskId);
            if ASCEND_IS_AIV {
                for (int32_t s2InnerIdx = 0; s2InnerIdx < kRunInfoNeg0.s2SingleLoopTimes; ++s2InnerIdx) {
                    SetSYSingleRunInfo(kRunInfoNeg0, runInfo, s2TaskId, s2InnerIdx);
                    vecBlock.ProcessVector0(gatheredKeysL1[kRunInfoNeg0.gatherL1Offset], runInfo, kRunInfoNeg0);
                }
            }
            if ASCEND_IS_AIC {
                cubeBlock.ComputeMmSy(this->bmm1Buffers.Get(), gatheredKeysL1[kRunInfoNeg0.gatherL1Offset], runInfo,
                                      constInfo, kRunInfoNeg0);
            }
        }
        if (s2TaskId >= 1) {
            if ASCEND_IS_AIV {
                Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> bmm1Res = this->bmm1Buffers.Get();
                for (int32_t s2InnerIdx = 0; s2InnerIdx < kRunInfoNeg1.s2SingleLoopTimes; ++s2InnerIdx) {
                    SetSYSingleRunInfo(kRunInfoNeg1, runInfo, s2TaskId - 1, s2InnerIdx);
                    vecBlock.ProcessVector1(bmm1Res, runInfo, kRunInfoNeg1);
                }
            }
        }
    }
    if ASCEND_IS_AIV {
        vecBlock.ProcessVector2(runInfo);
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::ProcessP(
    SLIGradRunInfo& runInfo, int64_t taskId, int64_t bIdx, int64_t s1Idx)
{
    bool notLastLoop = true;
    bool notLastSecondLoop = true;
    bool notSecondLast = true;
    SLIGradKRunInfo kRunInfos[MODE_NUM_3];
    bool isFixOut = false;
    for (int32_t s2TaskId = 0; s2TaskId < runInfo.s2LoopTimes + 2; ++s2TaskId) {
        SLIGradKRunInfo& kRunInfoNeg0 = kRunInfos[s2TaskId % MODE_NUM_3];
        SLIGradKRunInfo& kRunInfoNeg2 = kRunInfos[(s2TaskId + 1) % MODE_NUM_3];
        SLIGradKRunInfo& kRunInfoNeg1 = kRunInfos[(s2TaskId + 2) % MODE_NUM_3];
        if (s2TaskId == runInfo.s2LoopTimes + 1) {
            notLastLoop = false;
        } else if (s2TaskId == runInfo.s2LoopTimes) {
            notSecondLast = false;
        }
        notLastSecondLoop = notLastLoop && notSecondLast;
        if (s2TaskId >= 0 && notLastSecondLoop) {
            SetPRunInfo(kRunInfoNeg0, runInfo, s2TaskId);
            if ASCEND_IS_AIV {
                for (int32_t s2InnerIdx = 0; s2InnerIdx < kRunInfoNeg0.s2SingleLoopTimes; ++s2InnerIdx) {
                    SetPSingleRunInfo(kRunInfoNeg0, runInfo, s2TaskId, s2InnerIdx);
                }
            }
        }
        if (s2TaskId >= 1 && notLastLoop) {
            if ASCEND_IS_AIV {
                for (int32_t s2InnerIdx = 0; s2InnerIdx < kRunInfoNeg1.s2SingleLoopTimes; ++s2InnerIdx) {
                    SetPSingleRunInfo(kRunInfoNeg1, runInfo, s2TaskId - 1, s2InnerIdx);
                    vecBlock.ProcessVector6(this->reluGradResL1Buf.Get(), gatheredKeysL1[kRunInfoNeg1.gatherL1Offset],
                                            this->bmm1Buffers, runInfo, kRunInfoNeg1);
                }
            }
        }
        if (s2TaskId >= 2) {
            if ASCEND_IS_AIC {
                isFixOut = !notLastLoop;
                if constexpr (Layout_Q == SLILayout::BSND && !Deterministic &&
                              std::is_same<INPUT_T, bfloat16_t>::value) {
                    if (isFixOut && runInfo.peakCorrection) {
                        ++kRunInfoNeg2.kProcessSize;
                    }
                }
                cubeBlock.ComputeMm3(bmm3Buffer, this->reluGradResL1Buf.Get(), runInfo, constInfo, kRunInfoNeg2);
                cubeBlock.ComputeMm4(reluGradResL1Buf.Get(), gatheredKeysL1[kRunInfoNeg2.gatherL1Offset], runInfo,
                                     constInfo, kRunInfoNeg2, isFixOut);
            }
            if ASCEND_IS_AIV {
                if constexpr (!Deterministic) {
                    for (int32_t s2InnerIdx = 0; s2InnerIdx < kRunInfoNeg2.s2SingleLoopTimes; ++s2InnerIdx) {
                        SetPSingleRunInfo(kRunInfoNeg2, runInfo, s2TaskId - 2, s2InnerIdx);
                        vecBlock.ProcessVector7(this->bmm3Buffer.Get(), runInfo, kRunInfoNeg2);
                    }
                }
            }
        }
    }
    if ASCEND_IS_AIC {
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V6_TO_RELU_FLAG);
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::GetTndSeqLen(
    const int64_t t1Idx, int64_t& bIdx)
{
    (void)t1Idx;
    (void)bIdx;
    if constexpr (!HasSequsedQ) {
        if constexpr (Layout_Q == SLILayout::TND) {
            if (cachedBatchIdx >= 0 && usedT1Index < nextUsedT1Offset) {
                s1Index = usedT1Index - curT1Start;
                t1Index = usedT1Index;
                return;
            }
            const auto* cuQ = reinterpret_cast<__gm__ const int32_t*>(actualSeqQlenAddr);
            if (cachedBatchIdx < 0) {
                bIndex = 0;
            } else {
                ++bIndex;
            }
            int64_t end = cuQ[bIndex + 1];
            while (usedT1Index >= end) {
                end = cuQ[++bIndex + 1];
            }
            curT1Start = (cachedBatchIdx >= 0 && bIndex == cachedBatchIdx + 1) ? nextUsedT1Offset :
                                                                                 (bIndex == 0 ? 0 : cuQ[bIndex]);
            nextUsedT1Offset = end;
            s1Index = usedT1Index - curT1Start;
            t1Index = usedT1Index;
        } else {
            bIndex = usedT1Index / constInfo.s1Size;
            s1Index = usedT1Index % constInfo.s1Size;
            t1Index = usedT1Index;
            if (bIndex == cachedBatchIdx) {
                return;
            }
        }
    } else {
        const auto* usedQ = reinterpret_cast<__gm__ const int32_t*>(usedSeqQlenAddr);
        while (usedT1Index >= nextUsedT1Offset && bIndex + 1 < constInfo.bSize) {
            usedT1Offset = nextUsedT1Offset;
            nextUsedT1Offset += Max<int64_t>(usedQ[++bIndex], 0);
        }
        s1Index = usedT1Index - usedT1Offset;
        if (bIndex == cachedBatchIdx) {
            t1Index = curT1Start + s1Index;
            return;
        }
    }

    cachedBatchIdx = bIndex;
    if constexpr (Layout_Q == SLILayout::TND) {
        const auto* cuQ = reinterpret_cast<__gm__ const int32_t*>(actualSeqQlenAddr);
        const auto* cuK = reinterpret_cast<__gm__ const int32_t*>(actualSeqKvlenAddr);
        if constexpr (HasSequsedQ) {
            curT1Start = bIndex == 0 ? 0 : cuQ[bIndex];
            curS1 = Max<int64_t>(cuQ[bIndex + 1] - curT1Start, 0);
        } else {
            curS1 = Max<int64_t>(nextUsedT1Offset - curT1Start, 0);
        }
        t2Index = bIndex == 0 ? 0 : cuK[bIndex];
        curS2 = Max<int64_t>(cuK[bIndex + 1] - t2Index, 0);
    } else {
        curT1Start = bIndex * constInfo.s1Size;
        t2Index = bIndex * curS2;
    }

    if constexpr (HasSequsedQ) {
        usedS1 = Min<int64_t>(Max<int64_t>(nextUsedT1Offset - usedT1Offset, 0), curS1);
        t1Index = curT1Start + s1Index;
    } else {
        usedS1 = curS1;
    }
    if constexpr (HasSequsedK) {
        usedS2 =
            Max<int64_t>(0, Min<int64_t>(reinterpret_cast<__gm__ const int32_t*>(usedSeqKvlenAddr)[bIndex], curS2));
    } else {
        usedS2 = curS2;
    }
    curCmpResidualK = GetCmpResidualK(bIndex, 0);
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void
SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::FindPhysicalQuerySentence(int64_t rank,
                                                                                                   int64_t& sentenceEnd)
{
    if (rank >= sentenceEnd) {
        const auto q = reinterpret_cast<__gm__ const int32_t*>(actualSeqQlenAddr);
        int64_t upper = bIndex + 1;
        int64_t end = q[upper];
        if (rank >= end) {
            int64_t lower = upper;
            int64_t stride = 1;
            do {
                upper = Min<int64_t>(constInfo.bSize, lower + stride);
                end = q[upper];
                if (rank < end) {
                    break;
                }
                lower = upper;
                stride *= 2;
            } while (upper < constInfo.bSize);
            while (upper - lower > 1) {
                const int64_t middle = lower + (upper - lower) / 2;
                const int64_t value = q[middle];
                if (rank < value) {
                    upper = middle;
                    end = value;
                } else {
                    lower = middle;
                }
            }
        }
        bIndex = upper - 1;
        sentenceEnd = end;
        curS1 = end - q[bIndex];
        usedS1 = curS1;
        const auto k = reinterpret_cast<__gm__ const int32_t*>(actualSeqKvlenAddr);
        t2Index = bIndex == 0 ? 0 : k[bIndex];
        curS2 = Max<int64_t>(k[upper] - t2Index, 0);
        if constexpr (HasSequsedK) {
            usedS2 =
                Max<int64_t>(0, Min<int64_t>(reinterpret_cast<__gm__ const int32_t*>(usedSeqKvlenAddr)[bIndex], curS2));
        } else {
            usedS2 = curS2;
        }
        curCmpResidualK = GetCmpResidualK(bIndex, 0);
        cachedBatchIdx = bIndex;
    }
    t1Index = rank;
    s1Index = usedS1 - (sentenceEnd - rank);
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline int32_t SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::GetS2SparseLen(
    int32_t s1Idx, int32_t actualSeqLensQ, int32_t actualSeqLensK, int32_t cmpResidualK, int64_t cmpRatio,
    SLISparseMode sparseMode)
{
    if (sparseMode == SLISparseMode::RightDown) {
        if (cmpRatio == 1) {
            return Max(actualSeqLensK - actualSeqLensQ + s1Idx + 1, 0);
        }
        return Max(((actualSeqLensK * cmpRatio + cmpResidualK) - actualSeqLensQ + s1Idx + 1) / cmpRatio, 0);
    } else if (sparseMode == SLISparseMode::DefaultMask) {
        return actualSeqLensK;
    }
    return 0;
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline int32_t SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::GetCmpResidualK(
    int32_t bIdx, int32_t defaultLens)
{
    if constexpr (HasCmpResidualK) {
        return ((__gm__ const uint32_t*)cmpResidualKAddr)[bIdx];
    } else {
        return defaultLens;
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::SetRunInfo(
    SLIGradRunInfo& runInfo, int64_t taskId)
{
    runInfo.taskId = taskId;
    runInfo.taskIdMod2 = taskId & 1;
    runInfo.bIdx = bIndex;
    runInfo.t1Index = t1Index;
    runInfo.t2Index = t2Index;
    runInfo.s1Idx = s1Index;
    runInfo.actS1Size = usedS1;
    runInfo.actS2Size = usedS2;
    runInfo.accumS1Idx = runInfo.t1Index;
    runInfo.accumS2Idx = runInfo.t2Index;

    runInfo.cmpResidualK =
        (cachedBatchIdx == static_cast<int64_t>(runInfo.bIdx)) ? curCmpResidualK : GetCmpResidualK(runInfo.bIdx, 0);
    runInfo.kBaseSize = 2048;
    if constexpr (HasSequsedQ) {
        if (s1Index < 0 || s1Index >= curS1) {
            runInfo.s2SparseLen = 0;
            runInfo.s2RealSize = 0;
            runInfo.kRealSize = 0;
            runInfo.kRealSizeAlign8 = 0;
            runInfo.s2LoopTimes = 0;
            return;
        }
    }
    runInfo.s2SparseLen = GetS2SparseLen(runInfo.s1Idx, runInfo.actS1Size, runInfo.actS2Size, runInfo.cmpResidualK,
                                         constInfo.cmpRatio, constInfo.sparseMode);
    runInfo.s2SparseLen = Min(runInfo.s2SparseLen, runInfo.actS2Size);
    runInfo.s2RealSize = Min(constInfo.kSize, runInfo.s2SparseLen);
    runInfo.topkGmBaseOffset = runInfo.t1Index * constInfo.kSize;
    if (runInfo.s2RealSize > 0 && ((__gm__ const int32_t*)sparseIndicesGm)[runInfo.topkGmBaseOffset] < 0) {
        // Padding is a suffix. Outputs for an entirely padded row were zeroed at initialization.
        runInfo.s2RealSize = 0;
    }
    runInfo.kRealSize = runInfo.s2RealSize;
    runInfo.kRealSizeAlign8 = (runInfo.kRealSize + 7) >> 3 << 3;
    if constexpr (Deterministic) {
        runInfo.s2LoopTimes =
            static_cast<int32_t>((static_cast<uint32_t>(runInfo.s2RealSize) + VEC_SY_BASESIZE - 1U) / VEC_SY_BASESIZE);
        if (runInfo.s2LoopTimes == 0) {
            return;
        }
    } else {
        runInfo.s2LoopTimes = CeilDiv(runInfo.s2RealSize, constInfo.syKBaseSize);
    }

    if constexpr (Layout_Q == SLILayout::BSND && !Deterministic && std::is_same<INPUT_T, bfloat16_t>::value) {
        runInfo.peakCorrection = constInfo.bSize <= 32 && constInfo.kSize <= 1024 &&
                                 runInfo.s2LoopTimes <= constInfo.gatherL1Slots &&
                                 runInfo.s2RealSize % BLOCK_SINGLE_LEN != 0;
    }
    // Only the final tiles can retain their MM2 slots until softmax has finished the row.
    // Large-B GeneralShape must keep reluSlots=0: those shapes always spill ReLU to GM so V1 releases SYNC_MM2_TO_V1.
    int32_t reluSlots = (Deterministic || constInfo.bSize <= 32) ? MODE_NUM_2 : 0;
    if constexpr (CubeBlockTraits<CubeBlockType>::retainsNarrowRelu) {
        reluSlots = MaxSliceReluSlots(constInfo.gSizeQueryIndex);
    } else if constexpr (CubeBlockTraits<CubeBlockType>::multiSliceRelu) {
        if (Deterministic || constInfo.bSize <= 32) {
            reluSlots = MaxSliceReluSlots(constInfo.gSizeQueryIndex);
        }
    }
    runInfo.firstResidentReluTile = Max(runInfo.s2LoopTimes - reluSlots, 0);
    if constexpr (Deterministic) {
        const uint32_t s2Rem = static_cast<uint32_t>(runInfo.s2RealSize) & (VEC_SY_BASESIZE - 1U);
        runInfo.s2TailSize = (s2Rem == 0U) ? static_cast<int32_t>(VEC_SY_BASESIZE) : static_cast<int32_t>(s2Rem);
        runInfo.s2BaseSize = VEC_SY_BASESIZE;

        constexpr uint32_t kBaseConst = 2048U;
        runInfo.kLoopTimes = (runInfo.kRealSize + kBaseConst - 1U) / kBaseConst;
        const uint32_t kRem = runInfo.kRealSize & (kBaseConst - 1U);
        runInfo.kTailSize = (kRem == 0U) ? kBaseConst : kRem;
    } else {
        runInfo.s2TailSize = (runInfo.s2RealSize % constInfo.syKBaseSize == 0) ?
                                 constInfo.syKBaseSize :
                                 (runInfo.s2RealSize % constInfo.syKBaseSize);
        runInfo.s2BaseSize = VEC_SY_BASESIZE;

        runInfo.kLoopTimes = CeilDiv(runInfo.kRealSize, runInfo.kBaseSize);
        runInfo.kTailSize =
            (runInfo.kRealSize % runInfo.kBaseSize == 0) ? runInfo.kBaseSize : (runInfo.kRealSize % runInfo.kBaseSize);
    }

    runInfo.queryIndexTensorOffset = runInfo.t1Index * constInfo.gSizeQueryIndex * constInfo.dSizeQueryIndex;
    runInfo.firstNIndexSize = constInfo.gSizeQueryIndex;
    runInfo.nIndexSize = constInfo.gSizeQueryIndex;
    runInfo.nVecSize = constInfo.gSizeQuery;

    runInfo.weightOffset = runInfo.t1Index * constInfo.gSizeQueryIndex;
    runInfo.softmaxInputOffset = runInfo.t1Index * constInfo.gSizeQuery;
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::SetRunInfoP(
    SLIGradRunInfo& runInfo)
{
    runInfo.s2LoopTimes = CeilDiv(runInfo.s2RealSize, constInfo.pKBaseSize);
    runInfo.s2TailSize = (runInfo.s2RealSize % constInfo.pKBaseSize == 0) ? constInfo.pKBaseSize :
                                                                            (runInfo.s2RealSize % constInfo.pKBaseSize);
    runInfo.s2BaseSize = VEC_P_BASESIZE;
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::SetSYRunInfo(
    SLIGradKRunInfo& kRunInfo, SLIGradRunInfo& runInfo, int64_t s2TaskId)
{
    runInfo.s2TailSize =
        (runInfo.s2RealSize % VEC_SY_BASESIZE == 0) ? VEC_SY_BASESIZE : (runInfo.s2RealSize % VEC_SY_BASESIZE);
    kRunInfo.kTaskId = s2TaskId;
    kRunInfo.kTaskIdMod2 = kRunInfo.kTaskId & 1;
    SetGatherTile(kRunInfo, constInfo.gatherL1Slots, runInfo.s2LoopTimes, false);
    kRunInfo.kProcessSize = (kRunInfo.kTaskId == runInfo.s2LoopTimes - 1) ?
                                (runInfo.s2RealSize - (runInfo.s2LoopTimes - 1) * constInfo.syKBaseSize) :
                                constInfo.syKBaseSize;
    kRunInfo.s2SingleLoopTimes = CeilDiv(kRunInfo.kProcessSize, VEC_SY_BASESIZE);
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::SetPRunInfo(
    SLIGradKRunInfo& kRunInfo, SLIGradRunInfo& runInfo, int64_t s2TaskId)
{
    runInfo.s2TailSize =
        (runInfo.s2RealSize % VEC_P_BASESIZE == 0) ? VEC_P_BASESIZE : (runInfo.s2RealSize % VEC_P_BASESIZE);
    kRunInfo.kTaskId = s2TaskId;
    kRunInfo.kTaskIdMod2 = kRunInfo.kTaskId & 1;
    SetGatherTile(kRunInfo, constInfo.gatherL1Slots, runInfo.s2LoopTimes, true);
    kRunInfo.kProcessSize = (kRunInfo.kTaskId == runInfo.s2LoopTimes - 1) ?
                                (runInfo.s2RealSize - (runInfo.s2LoopTimes - 1) * constInfo.pKBaseSize) :
                                constInfo.pKBaseSize;
    kRunInfo.s2SingleLoopTimes = CeilDiv(kRunInfo.kProcessSize, VEC_P_BASESIZE);
    kRunInfo.dRopeValue = constInfo.dSizeRope;
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::SetSYSingleRunInfo(
    SLIGradKRunInfo& kRunInfo, SLIGradRunInfo& runInfo, int64_t s2TaskId, int64_t taskId)
{
    kRunInfo.s2SingleIdx = taskId;
    kRunInfo.s2Idx = s2TaskId * constInfo.syKBaseSize / VEC_SY_BASESIZE + kRunInfo.s2SingleIdx;
    kRunInfo.isS2end = kRunInfo.s2SingleIdx >= kRunInfo.s2SingleLoopTimes - 1 && s2TaskId >= runInfo.s2LoopTimes - 1;
    kRunInfo.s2RealBaseSize = kRunInfo.isS2end ? runInfo.s2TailSize : VEC_SY_BASESIZE;
    runInfo.s2CurSize = s2TaskId * constInfo.syKBaseSize + kRunInfo.s2SingleIdx * VEC_SY_BASESIZE;
    kRunInfo.s2SingleCurSize = kRunInfo.s2SingleIdx * VEC_SY_BASESIZE;
    kRunInfo.isAlign64 = (!kRunInfo.isS2end) || (kRunInfo.isS2end && runInfo.s2TailSize % 64 == 0);
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::SetPSingleRunInfo(
    SLIGradKRunInfo& kRunInfo, SLIGradRunInfo& runInfo, int64_t s2TaskId, int64_t taskId)
{
    kRunInfo.s2SingleIdx = taskId;
    kRunInfo.s2Idx = s2TaskId * constInfo.pKBaseSize / VEC_P_BASESIZE + kRunInfo.s2SingleIdx;
    kRunInfo.isS2end = kRunInfo.s2SingleIdx >= kRunInfo.s2SingleLoopTimes - 1 && s2TaskId >= runInfo.s2LoopTimes - 1;
    kRunInfo.s2RealBaseSize = kRunInfo.isS2end ? runInfo.s2TailSize : VEC_P_BASESIZE;
    runInfo.s2CurSize = s2TaskId * constInfo.pKBaseSize + kRunInfo.s2SingleIdx * VEC_P_BASESIZE;
    kRunInfo.s2SingleCurSize = kRunInfo.s2SingleIdx * VEC_P_BASESIZE;
    kRunInfo.isAlign64 = (!kRunInfo.isS2end) || (kRunInfo.isS2end && runInfo.s2TailSize % 64 == 0);
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline SLIGradKRunInfo SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::ResidentTile(
    const SLIGradRunInfo& row, uint32_t t) const
{
    static_assert(VEC_SY_BASESIZE == VEC_P_BASESIZE, "SY and P must address the same resident key tiles");
    SLIGradKRunInfo tile;
    tile.kTaskId = tile.s2Idx = t;
    tile.kTaskIdMod2 = t & 1;
    tile.gatherL1Offset = t * ARCH92_KEY_TILE_ELEMENTS;
    tile.spillGather = false;
    tile.isS2end = t + 1 == row.s2LoopTimes;
    tile.kProcessSize = tile.s2RealBaseSize = tile.isS2end ? row.s2TailSize : VEC_SY_BASESIZE;
    tile.s2SingleIdx = tile.s2SingleCurSize = 0;
    tile.s2SingleLoopTimes = 1;
    tile.isAlign64 = (tile.kProcessSize & 63) == 0;
    tile.dRopeValue = constInfo.dSizeRope;
    return tile;
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline int64_t
SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::GetEmptyDeterWaveCount(
    const SLIGradRunInfo& runInfo) const
{
    const int64_t firstS1 = static_cast<int64_t>(runInfo.s1Idx) - cBlockIdx;
    if (usedCoreNum != coreNum || firstS1 < 0 ||
        firstS1 + MODE_NUM_2 * coreNum > static_cast<int64_t>(runInfo.actS1Size)) {
        return 0;
    }

    int64_t emptyPrefix = runInfo.actS1Size;
    if (runInfo.actS2Size != 0) {
        if (constInfo.sparseMode != SLISparseMode::RightDown) {
            return 0;
        }
        const int64_t ratio = constInfo.cmpRatio;
        const int64_t residual = ratio == 1 ? 0 : runInfo.cmpResidualK;
        emptyPrefix -= (static_cast<int64_t>(runInfo.actS2Size) - 1) * ratio + residual + 1;
    }
    if (emptyPrefix <= firstS1) {
        return 0;
    }
    // Skip whole pairs of rounds so both scatter slots retain their phase.
    const int64_t emptyWaves = (emptyPrefix - firstS1) / coreNum;
    return emptyWaves - emptyWaves % MODE_NUM_2;
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::SetConstInfo()
{
    if ASCEND_IS_AIV {
        // mix(1,2) enumerates AIVs with GetBlockIdx()=0,1,2,...; divide by task ratio so
        // AIV/AIC share the same cBlockIdx for CrossCore sync and row ownership.
        constInfo.aivIdx = GetBlockIdx() / GetTaskRation();
        constInfo.aicIdx = constInfo.aivIdx;
        constInfo.subBlockIdx = 0;
        cBlockIdx = constInfo.aicIdx;
        vBlockIdx = constInfo.aivIdx;
    } else {
        constInfo.aicIdx = GetBlockIdx();
        cBlockIdx = constInfo.aicIdx;
    }
    coreNum = static_cast<int64_t>(GetBlockNum());
    constInfo.totalSize = tilingData->multiCoreParams.totalSize;
    auto& baseInfo = tilingData->baseParams;
    constInfo.bSize = baseInfo.bSize;
    constInfo.n2Size = baseInfo.n2Size;
    constInfo.gSizeQuery = 128;
    constInfo.gSizeQueryIndex = baseInfo.gSizeQueryIndex;
    constInfo.s1Size = baseInfo.s1Size;
    constInfo.s2Size = baseInfo.s2Size;
    constInfo.kSize = baseInfo.kSize;
    constInfo.kSizeAlign128 = (constInfo.kSize + 127) >> 7 << 7;
    constInfo.dSizeQuery = 512;
    constInfo.dSizeRope = 64;
    constInfo.sparseMode = static_cast<SLISparseMode>(baseInfo.sparseMode);
    constInfo.cmpRatio = baseInfo.cmpRatio;
    constInfo.gatherKBaseSize = 128;
    constInfo.pKBaseSize = VEC_P_BASESIZE;
    constInfo.syKBaseSize = VEC_SY_BASESIZE;
    constInfo.pScaler = 1.0f / static_cast<float>(static_cast<int64_t>(constInfo.gSizeQuery));
    constInfo.totalNum = ((__gm__ uint32_t*)metadataGm)[0];
    constInfo.formerCoreProcessNNum = ((__gm__ uint32_t*)metadataGm)[1];
    constInfo.remainCoreProcessNNum = ((__gm__ uint32_t*)metadataGm)[2];
    constInfo.remainCoreNum = ((__gm__ uint32_t*)metadataGm)[3];
    constInfo.usedCoreNum = ((__gm__ uint32_t*)metadataGm)[4];
    usedCoreNum = constInfo.usedCoreNum;
    int64_t totalCoreNum = static_cast<int64_t>(GetBlockNum());
    if (cBlockIdx >= constInfo.usedCoreNum) {
        processBS1ByCore = 0;
    } else if (cBlockIdx < totalCoreNum - constInfo.remainCoreNum) {
        processBS1ByCore = constInfo.formerCoreProcessNNum;
    } else {
        processBS1ByCore = constInfo.remainCoreProcessNNum;
    }

    if constexpr (Layout_Q == SLILayout::BSND) {
        curS1 = constInfo.s1Size;
        curS2 = constInfo.s2Size;
    }
    if constexpr (Deterministic) {
        constInfo.bmm3BaseOffset = constInfo.aicIdx * constInfo.kSize * constInfo.dSizeQueryIndex * MODE_NUM_2;
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::InitMMResBuf()
{
    l1BufferManager.Init(pipe, L1_MAX_SIZE);
    const uint32_t headTileBytes =
        AlignTo(constInfo.gSizeQueryIndex, static_cast<uint32_t>(BLOCK_SINGLE_LEN)) * VEC_SY_BASESIZE * sizeof(INPUT_T);
    const uint32_t keyTileBytes = ARCH92_KEY_TILE_ELEMENTS * sizeof(INPUT_T);
    uint32_t gradBytes = headTileBytes;
    uint32_t maxSlots = (L1_MAX_SIZE - 2 * headTileBytes) / keyTileBytes;
    if constexpr (CompensateGrad) {
        if (constInfo.UsesGradientResidual()) {
            gradBytes += headTileBytes;
            maxSlots = (L1_MAX_SIZE - headTileBytes - gradBytes) / keyTileBytes;
        }
    }
    const uint32_t tiles = constInfo.kSizeAlign128 / VEC_SY_BASESIZE;
    constInfo.gatherL1Slots =
        Min(CubeBlockTraits<CubeBlockType>::alternateKeySlots ? Max(tiles, static_cast<uint32_t>(2)) : tiles, maxSlots);
    auto keyTiles =
        l1BufferManager.template AllocBuffer<SyncType::CROSS_CORE_SYNC_BOTH>(constInfo.gatherL1Slots * keyTileBytes);
    gatheredKeysL1 = keyTiles.template GetTensor<INPUT_T>();
    reluGradResL1Buf.Init(l1BufferManager, gradBytes);
    ubBufferManager.Init(pipe, SHARED_UB_MANAGER_SIZE);
    bmm1Buffers.Init(ubBufferManager, ARCH92_SY_RESULT_BYTES);
    bmm3Buffer.Init(ubBufferManager, ARCH92_MM3_SLAB_BYTES);
    if ASCEND_IS_AIV {
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_MM2_TO_V1_FLAG[0]);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_MM2_TO_V1_FLAG[1]);
        if constexpr (!Deterministic) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_C3_TO_V7_FLAG[0]);
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_C3_TO_V7_FLAG[1]);
        } else {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V7_TO_C3_FLAG[0]);
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V7_TO_C3_FLAG[1]);
        }
    } else if ASCEND_IS_AIC {
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_GATHER_TO_MM12_FLAG[0]);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_GATHER_TO_MM12_FLAG[1]);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V6_TO_C3_FLAG);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(SYNC_V6_TO_RELU_FLAG);
    }
}

template <typename CubeBlockType, typename VecBlockType>
template <typename DT>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::WriteZeroSpan(
    const LocalTensor<uint8_t>& zeros, GlobalTensor<DT> dst, uint64_t elements)
{
    constexpr uint32_t capacity = 32768 / sizeof(DT);
    if constexpr (Deterministic) {
        constexpr uint32_t blockElems = SLIGradConstInfo::BUFFER_SIZE_BYTE_32 / sizeof(DT);
        const bool alignedDst =
            reinterpret_cast<uint64_t>(dst.GetPhyAddr()) % SLIGradConstInfo::BUFFER_SIZE_BYTE_32 == 0;
        for (uint64_t start = 0; start < elements; start += capacity) {
            const uint32_t count = Min(static_cast<uint64_t>(capacity), elements - start);
            if (alignedDst && count % blockElems == 0) {
                DataCopy(dst[start], zeros.template ReinterpretCast<DT>(), count);
            } else {
                const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(DT)), 0, 0, 0};
                DataCopyPad(dst[start], zeros.template ReinterpretCast<DT>(), copy);
            }
        }
    } else {
        for (uint64_t start = 0; start < elements; start += capacity) {
            const uint32_t count = Min(static_cast<uint64_t>(capacity), elements - start);
            const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(DT)), 0, 0, 0};
            DataCopyPad(dst[start], zeros.template ReinterpretCast<DT>(), copy);
        }
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::InitWorkspace(
    __gm__ uint8_t* workspace)
{
    const int64_t reduceSumOffset = 2LL * constInfo.kSizeAlign128 * sizeof(float);
    const int64_t reluOffset =
        static_cast<int64_t>(constInfo.gSizeQueryIndex) * constInfo.kSizeAlign128 * sizeof(float);
    const int64_t gatherSYOffset =
        static_cast<int64_t>(constInfo.kSizeAlign128) * constInfo.dSizeQueryIndex * sizeof(INPUT_T);
    const int64_t blockNum = GetBlockNum();
    int64_t totalOffset = blockNum * (reduceSumOffset + reluOffset + gatherSYOffset);

    if constexpr (Layout_Q == SLILayout::TND) {
        constInfo.totalCost = ((__gm__ int32_t*)actualSeqKvlenAddr)[constInfo.bSize];
    } else {
        constInfo.totalCost = static_cast<int64_t>(constInfo.bSize) * constInfo.s2Size;
    }
    const int64_t scatterAddResOffset = constInfo.totalCost * constInfo.dSizeQueryIndex * sizeof(float);

    if constexpr (Deterministic) {
        // Pack all cores' wave prefix flags contiguously at workspace base for single-burst reads in V7.
        reduceSumRes.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace));
        const int64_t perCoreOffset =
            blockNum * reduceSumOffset + static_cast<int64_t>(constInfo.aicIdx) * (reluOffset + gatherSYOffset);
        reluRes.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + perCoreOffset));
        gatherSYRes.SetGlobalBuffer(reinterpret_cast<__gm__ INPUT_T*>(workspace + perCoreOffset + reluOffset));
    } else {
        const int64_t coreTotalOffset =
            static_cast<int64_t>(constInfo.aicIdx) * (reduceSumOffset + reluOffset + gatherSYOffset);
        reduceSumRes.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + coreTotalOffset));
        reluRes.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + coreTotalOffset + reduceSumOffset));
        gatherSYRes.SetGlobalBuffer(
            reinterpret_cast<__gm__ INPUT_T*>(workspace + coreTotalOffset + reduceSumOffset + reluOffset));
    }
    scatterAddResGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + totalOffset));
    if constexpr (Deterministic) {
        constInfo.deterScatterPlanes = MODE_NUM_2;
        constInfo.scatterPlaneElems = static_cast<uint64_t>(constInfo.totalCost) * constInfo.dSizeQueryIndex;
        if constexpr (Layout_Q == SLILayout::BSND && !HasSequsedQ) {
            const int64_t logicalQueries = static_cast<int64_t>(constInfo.bSize) * constInfo.s1Size;
            const int64_t physicalKeys = static_cast<int64_t>(constInfo.bSize) * constInfo.s2Size;
            if (blockNum > 0 && blockNum <= static_cast<int64_t>(optiling::MAX_CORE_NUM_REGBASE) &&
                static_cast<uint64_t>(blockNum) * SLIGradConstInfo::dSizeQueryIndex * sizeof(T) <=
                    ARCH92_MM3_SLAB_BYTES &&
                static_cast<int64_t>(constInfo.kSize) <= blockNum && physicalKeys > 0 && physicalKeys <= 16384 &&
                logicalQueries >= 2 * physicalKeys && logicalQueries >= 2 * blockNum) {
                constInfo.deterScatterPlanes = SLIGradConstInfo::MAX_DETER_SCATTER_PLANES;
            }
        }
        totalOffset += scatterAddResOffset;
        scatterAddResPong.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + totalOffset));
        totalOffset += static_cast<int64_t>(constInfo.deterScatterPlanes - 1) * scatterAddResOffset;
        bmm3Res.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + totalOffset));
    }

    if ASCEND_IS_AIV {
        int64_t t2Start = 0;
        uint64_t dkSpanElems = 0;
        if constexpr (Deterministic) {
            const int64_t totalCost = constInfo.totalCost * constInfo.deterScatterPlanes;
            const int64_t totalCoreNum = blockNum * CV_CORE_RATIO;
            const int64_t avgCost = CeilDiv(totalCost, totalCoreNum);
            t2Start = Min(static_cast<int64_t>(constInfo.aivIdx) * avgCost, totalCost);
            const int64_t t2End = Min(t2Start + avgCost, totalCost);
            dkSpanElems = static_cast<uint64_t>(t2End - t2Start) * constInfo.dSizeQueryIndex;
        } else {
            const int64_t totalCost = constInfo.totalCost;
            const int64_t totalCoreNum = blockNum * CV_CORE_RATIO;
            const int64_t avgCost = CeilDiv(totalCost, totalCoreNum);
            const int32_t t2Start32 = Min(constInfo.aivIdx * avgCost, totalCost);
            const int32_t t2End32 = Min(t2Start32 + avgCost, totalCost);
            t2Start = t2Start32;
            dkSpanElems = static_cast<uint64_t>(t2End32 - t2Start32) * constInfo.dSizeQueryIndex;
        }

        qPreBlockFactor = tilingData->multiCoreParams.qPreBlockFactor;
        qPreBlockTotal = tilingData->multiCoreParams.qPreBlockTotal;
        qPreBlockTail = tilingData->multiCoreParams.qPreBlockTail;
        weightPreBlockFactor = tilingData->multiCoreParams.weightPreBlockFactor;
        weightPreBlockTotal = tilingData->multiCoreParams.weightPreBlockTotal;
        weightPreBlockTail = tilingData->multiCoreParams.weightPreBlockTail;
        softmaxOutPreBlockFactor = tilingData->multiCoreParams.softmaxOutPreBlockFactor;
        softmaxOutPreBlockTotal = tilingData->multiCoreParams.softmaxOutPreBlockTotal;
        softmaxOutPreBlockTail = tilingData->multiCoreParams.softmaxOutPreBlockTail;

        initdqSize = vBlockIdx == qPreBlockTotal - 1 ? qPreBlockTail : qPreBlockFactor;
        dqOffset = static_cast<uint64_t>(vBlockIdx) * qPreBlockFactor;
        initdweightSize = vBlockIdx == weightPreBlockTotal - 1 ? weightPreBlockTail : weightPreBlockFactor;
        dweightOffset = static_cast<uint64_t>(vBlockIdx) * weightPreBlockFactor;
        initsoftMaxSize = vBlockIdx == softmaxOutPreBlockTotal - 1 ? softmaxOutPreBlockTail : softmaxOutPreBlockFactor;
        softMaxOffset = static_cast<uint64_t>(vBlockIdx) * softmaxOutPreBlockFactor;

        // MM2 score slots (64 KiB each) are idle before the initialization barrier. Copy the policy locally so
        // producer / consumer ping-pong counters remain untouched.
        auto scratchSlots = bmm1Buffers;
        auto zeros = scratchSlots.Get().template GetTensor<uint8_t>();
        Duplicate(zeros.template ReinterpretCast<float>(), 0.0f, 32768 / sizeof(float));
        auto ready = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(ready);
        WaitFlag<HardEvent::V_MTE3>(ready);
        WriteZeroSpan(zeros, scatterAddResGm[static_cast<uint64_t>(t2Start) * constInfo.dSizeQueryIndex], dkSpanElems);
        if (vBlockIdx < softmaxOutPreBlockTotal) {
            WriteZeroSpan(zeros, softmaxOutGm[softMaxOffset], initsoftMaxSize);
        }
        if (vBlockIdx < weightPreBlockTotal) {
            WriteZeroSpan(zeros, dWeightGm[dweightOffset], initdweightSize);
        }
        if (vBlockIdx < qPreBlockTotal) {
            WriteZeroSpan(zeros, dqGm[dqOffset], initdqSize);
        }
        auto done = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(done);
        WaitFlag<HardEvent::MTE3_V>(done);
    }
    SyncAll<false>();
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void SparseLightningIndexerKLLossGradKernelBase<CubeBlockType, VecBlockType>::FreeBuf()
{
    if ASCEND_IS_AIV {
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_GATHER_TO_MM12_FLAG[0]);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_GATHER_TO_MM12_FLAG[1]);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_C3_FLAG);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_RELU_FLAG);
    } else if ASCEND_IS_AIC {
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_MM2_TO_V1_FLAG[0]);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_MM2_TO_V1_FLAG[1]);
        if constexpr (!Deterministic) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C3_TO_V7_FLAG[0]);
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_C3_TO_V7_FLAG[1]);
        } else {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V7_TO_C3_FLAG[0]);
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(SYNC_V7_TO_C3_FLAG[1]);
        }
    }
}
} // namespace Slig

#endif
