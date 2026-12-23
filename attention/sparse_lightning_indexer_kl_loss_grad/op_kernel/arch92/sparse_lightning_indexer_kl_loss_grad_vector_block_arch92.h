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
 * \file sparse_lightning_indexer_kl_loss_grad_vector_block_arch92.h
 * \brief
 */

#ifndef SPARSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_VECTOR_BLOCK_ARCH92_H
#define SPARSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_VECTOR_BLOCK_ARCH92_H
#include "sparse_lightning_indexer_kl_loss_grad_regbase_common_arch92.h"
#include "vf/vf_reduce_sum_kl_loss_grad_arch92.h"
#include "vf/vf_process_vec0_kl_loss_grad_arch92.h"
#include "vf/vf_process_vec1_kl_loss_grad_arch92.h"
#include "vf/vf_process_vec2_kl_loss_grad_arch92.h"
#include "vf/vf_process_vec4_kl_loss_grad_arch92.h"
#include "vf/vf_process_vec5_kl_loss_grad_arch92.h"
#include "vf/vf_process_vec6_kl_loss_grad_arch92.h"
#include "vf/vf_cast_dup_kl_loss_grad_arch92.h"

namespace Slig {
// The deterministic scatter visits producer rows in increasing global query order on each AIV.
struct DeterBatchCursor {
    int64_t batchIdx = -1;
    int64_t usedQStart = 0;
    int64_t usedQEnd = 0;
    int64_t tndQStart = 0;
    int64_t tndKStart = 0;
    int32_t tndQCap = 0;
    int32_t tndKSize = 0;
    int32_t cmpResidualK = 0;
};

template <bool Enabled>
struct TndKeyHistory {};

template <>
struct TndKeyHistory<true> {
    int64_t keyBase = -1;
    uint32_t keyCount = 0;
};

TEMPLATES_DEF
class SligBlockVec : private TndKeyHistory<ReuseVerifiedKeys || Deterministic> {
public:
    template <HardEvent Event>
    __aicore__ inline void GradWait()
    {
        auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(Event));
        SetFlag<Event>(id);
        WaitFlag<Event>(id);
    }
    static constexpr bool MULTI_SLICE_RELU = RetainNarrowRelu || GeneralShape;

    __aicore__ inline bool CanFuseShortGradient(const SLIGradRunInfo& row) const
    {
        return physicalPrefix && row.nIndexSize == 64 && row.s2RealSize > 0 && row.s2RealSize <= 64;
    }
    __aicore__ inline void ShortPrefixGradient(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& sy,
                                               Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_BOTH>& output,
                                               const SLIGradRunInfo& row)
    {
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_MM2_TO_V1_FLAG[0]);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_C3_FLAG);
        auto slot = reluQue.template AllocTensor<float>();
        auto weights = weightInQue.template AllocTensor<float>();
        auto dw = dwOutQue.template AllocTensor<float>();
        auto grad = reluGradQue.template AllocTensor<INPUT_T>();
        ShortPrefixGrad(FloatAddr(slot), reinterpret_cast<__ubuf__ INPUT_T*>(grad.GetPhyAddr()), FloatAddr(dw),
                        FloatAddr(sy.template GetTensor<float>()), FloatAddr(weights),
                        FloatAddr(gatherTbuf.Get<float>()), FloatAddr(softmaxReduceSumBuf.template Get<float>()),
                        PrefixIndices(), row.s2RealSize);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_MM2_TO_V1_FLAG[0]);
        auto ready = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(ready);
        WaitFlag<HardEvent::V_MTE3>(ready);
        auto l1 = output.template GetTensor<INPUT_T>();
        DataCopy(l1, grad, {static_cast<uint16_t>((row.s2RealSize + 15) / 16), 64, 0, 0});
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_C3_FLAG);
        DataCopy(dWeightGm[row.weightOffset], dw, 64);
        const DataCopyExtParams copy{1, static_cast<uint32_t>(row.s2RealSize * sizeof(float)), 0, 0, 0};
        DataCopyPad(softmaxOutGm[row.t1Index * constInfo.kSize], slot, copy);
        auto done = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(done);
        WaitFlag<HardEvent::MTE3_V>(done);
        reluQue.FreeTensor(slot);
        weightInQue.FreeTensor(weights);
        dwOutQue.FreeTensor(dw);
        reluGradQue.FreeTensor(grad);
    }
    __aicore__ inline bool CanFuseShortDirectRow(const SLIGradRunInfo& row) const
    {
        if constexpr (CompensateGrad || !Deterministic) {
            return false;
        }
        return constInfo.kSize <= 64 && row.s2LoopTimes == 1 && row.firstResidentReluTile == 0 && row.s2RealSize > 0 &&
               row.s2RealSize <= 64;
    }
    __aicore__ inline void PrefetchShortDirectRow(const SLIGradRunInfo& row)
    {
        ResetKeyHistory();
        GradWait<HardEvent::S_MTE2>();
        DataCopyExtParams idxCopy{1, static_cast<uint32_t>(row.kRealSize * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(gatherIndexTbuf.Get<int32_t>(), topKGm[row.topkGmBaseOffset], idxCopy,
                    DataCopyPadExtParams<int32_t>{});
        auto mte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(mte2ToS);

        LocalTensor<float> weights = weightInQue.template AllocTensor<float>();
        DataCopyExtParams wCopy{1, static_cast<uint32_t>(row.nIndexSize * sizeof(float)), 0, 0, 0};
        DataCopyPad(weights, weightGm[row.weightOffset], wCopy, DataCopyPadExtParams<float>{});
        GradWait<HardEvent::V_MTE2>();
        CopyInTarget(row);
        weightInQue.template EnQue(weights);
        WaitFlag<HardEvent::MTE2_S>(mte2ToS);
    }
    __aicore__ inline void ShortDirectGradient(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& sy,
                                               Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_BOTH>& output,
                                               const SLIGradRunInfo& row, const SLIGradKRunInfo& tile)
    {
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_MM2_TO_V1_FLAG[tile.kTaskIdMod2]);
        LocalTensor<T> mmRes = sy.template GetTensor<T>();
        if constexpr (MULTI_SLICE_RELU) {
            mmRes = mmRes[ReluSliceOffset<true>(row, tile.kTaskId)];
        }
        auto weights = weightInQue.template DeQue<float>();
        auto slot = reduceSumOutQue.template AllocTensor<float>();
        auto dw = dwOutQue.template AllocTensor<float>();
        auto reluGradUb = reluGradQue.template AllocTensor<INPUT_T>();

        ShortDirectGrad<INPUT_T>(FloatAddr(slot), reinterpret_cast<__ubuf__ INPUT_T*>(reluGradUb.GetPhyAddr()),
                                 FloatAddr(dw), FloatAddr(mmRes), FloatAddr(weights),
                                 FloatAddr(gatherTbuf.Get<float>()), row.nIndexSize, row.s2RealSize, constInfo.kSize);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_MM2_TO_V1_FLAG[tile.kTaskIdMod2]);

        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_C3_FLAG);
        reluGradQue.template EnQue(reluGradUb);
        reluGradUb = reluGradQue.template DeQue<INPUT_T>();
        LocalTensor<INPUT_T> mm3AL1Tensor = output.template GetTensor<INPUT_T>();
        const uint32_t gRealSizeAlignTo16 = (constInfo.gSizeQueryIndex + 15) / 16 * 16;
        const uint16_t keyBlocks = CeilDiv<uint32_t>(tile.kProcessSize, BLOCK_SINGLE_LEN);
        const uint16_t headBlocks = static_cast<uint16_t>(row.nIndexSize);
        const uint16_t dstGapBlocks = static_cast<uint16_t>(gRealSizeAlignTo16 - row.nIndexSize);
        DataCopy(mm3AL1Tensor[0], reluGradUb, {keyBlocks, headBlocks, 0, dstGapBlocks});
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_C3_FLAG);

        reduceSumOutQue.template EnQue(slot);
        slot = reduceSumOutQue.template DeQue<float>();
        const DataCopyExtParams smCopy{1, static_cast<uint32_t>(row.s2RealSize * sizeof(float)), 0, 0, 0};
        DataCopyPad(softmaxOutGm[row.t1Index * constInfo.kSize], slot, smCopy);

        dwOutQue.template EnQue(dw);
        dw = dwOutQue.template DeQue<float>();
        const DataCopyExtParams dwCopy{1, static_cast<uint32_t>(row.nIndexSize * sizeof(float)), 0, 0, 0};
        DataCopyPad(dWeightGm[row.weightOffset], dw, dwCopy);

        reluGradQue.template FreeTensor(reluGradUb);
        reduceSumOutQue.template FreeTensor(slot);
        dwOutQue.template FreeTensor(dw);
        weightInQue.template FreeTensor(weights);
    }
    static constexpr bool PreloadsCausalKeys = CausalPreload;
    __aicore__ inline SligBlockVec(){};
    __aicore__ inline void FinishDeterScatter(const event_t* eventIdArr)
    {
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdArr[0]);
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdArr[1]);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(eventIdArr[0]);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(eventIdArr[1]);
        SetAtomicNone();
    }
    __aicore__ inline void InitParams(const SLIGradConstInfo& vecConstInfo,
                                      const optiling::SparseLightningIndexerGradRegBaseTilingData* tiling);
    __aicore__ inline void InitGlobalBuffer(GM_ADDR key, GM_ADDR weight, GM_ADDR sparseIndices, GM_ADDR attnSoftmaxL1,
                                            GM_ADDR dKey, GM_ADDR dWeight, GM_ADDR softmaxOut,
                                            GlobalTensor<INPUT_T>& gatherSYRes, GlobalTensor<T>& relu,
                                            GlobalTensor<T>& reduceSumRes, GlobalTensor<T>& scatterAddRes,
                                            GlobalTensor<T>& scatterAddResPong, GlobalTensor<T>& bmm3Res,
                                            GM_ADDR cuSeqlensQ, GM_ADDR cuSeqlensK, GM_ADDR sequsedQ, GM_ADDR sequsedK,
                                            GM_ADDR cmpResidualK);
    __aicore__ inline void InitBuffers(TPipe* pipe);
    template <bool Direct, bool CachedShort = false>
    __aicore__ inline auto GetTileIndices(SLIGradRunInfo& row, SLIGradKRunInfo& tile)
    {
        if constexpr (Direct) {
            return topKGm[row.topkGmBaseOffset];
        } else if constexpr (CachedShort) {
            return gatherIndexTbuf.Get<int32_t>();
        } else {
            return GetGatherIndices(row, tile);
        }
    }
    __aicore__ inline void ReuseShortKeys(const SLIGradRunInfo& row, const SLIGradKRunInfo& tile)
    {
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_GATHER_TO_MM12_FLAG[tile.kTaskIdMod2]);
        if constexpr (CACHE_PAIR_TILE) {
            if (UseTndPairDma()) {
                gatherIndexTbuf.Get<int64_t>().SetValue(PAIR_DMA_MAX_TOPK / 2,
                                                        row.accumS2Idx * SLIGradConstInfo::dSizeQueryIndex);
            }
        }
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_GATHER_TO_MM12_FLAG[tile.kTaskIdMod2]);
    }
    __aicore__ inline bool PrepareShortPrefix(const SLIGradRunInfo& row)
    {
        ResetKeyHistory();
        auto consumed = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(consumed);
        WaitFlag<HardEvent::V_MTE2>(consumed);
        CopyInIndices(row.topkGmBaseOffset, row.kRealSize);
        if (row.kRealSize >= 16 || (row.kRealSize >= 4 && row.kRealSize == row.actS2Size)) {
            physicalPrefix = TryPhysicalPrefix<false, false, true>(row);
        }
        return physicalPrefix;
    }
    __aicore__ inline void ResetKeyHistory()
    {
        physicalPrefix = false;
        reusableFullTiles = 0;
        if constexpr (ReuseVerifiedKeys || Deterministic) {
            this->keyBase = -1;
            this->keyCount = 0;
        }
    }
    __aicore__ inline void ResetShortIndices()
    {
        physicalPrefix = false;
    }
    template <bool SharedKeys>
    __aicore__ inline void ScatterShortRow(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& buf,
                                           SLIGradRunInfo& row, SLIGradKRunInfo& tile)
    {
        if constexpr (SharedKeys) {
            ScatterTile<true, false>(buf, row, tile);
            return;
        }
        ScatterTile<false>(buf, row, tile);
    }
    template <bool Preload = false, bool DirectIndices = false, bool CachedShort = false>
    __aicore__ inline void ProcessVector0(const LocalTensor<INPUT_T>& gatheredKeyL1, SLIGradRunInfo& runInfo,
                                          SLIGradKRunInfo& kRunInfo);
    __aicore__ inline void CopyInWeight(SLIGradRunInfo& runInfo);
    template <bool Overlap = false, bool ShortWindow = false>
    __aicore__ inline void PrepareRowIndices(const SLIGradRunInfo& runInfo);
    __aicore__ inline void ProcessVector1(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& bmm1ResBuf,
                                          SLIGradRunInfo& runInfo, SLIGradKRunInfo& kRunInfo);
    __aicore__ inline void ProcessVector2(SLIGradRunInfo& runInfo);
    __aicore__ inline void ProcessVector6(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_BOTH>& outputBuf,
                                          const LocalTensor<INPUT_T>& gatheredKeyL1, ScoreBuffers& mm2Buffers,
                                          SLIGradRunInfo& runInfo, SLIGradKRunInfo& kRunInfo);
    __aicore__ inline void ProcessVector7(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& bmm3ResBuf,
                                          SLIGradRunInfo& runInfo, SLIGradKRunInfo& kRunInfo);
    __aicore__ inline void DeterScatterAdd(int32_t vRealKSize, GlobalTensor<T>& srcGm,
                                           Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& tmpBuf,
                                           int64_t coreKOffset, SLIGradRunInfo& runInfo, GlobalTensor<T>& scatterAddGm,
                                           const event_t* eventIdArr, int32_t& scatterAddPingpong,
                                           const LocalTensor<int32_t>& idxScratch, bool isPhysicalPrefix = false);
    __aicore__ inline void ProcessVector7Deter(SLIGradRunInfo& runInfo, DeterBatchCursor& cursor,
                                               Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& tmpBuf);
    __aicore__ inline void ReInitBuffers(TPipe* pipe);
    __aicore__ inline void ProcessPairedVector8(LocalTensor<T> in0, LocalTensor<T> in1, LocalTensor<OUT_T> out0,
                                                LocalTensor<OUT_T> out1)
    {
        // MM3 ping/pong slabs hold float inputs and MM2 score slots hold bf16/fp16 outputs.
        constexpr int32_t dim = 128;
        constexpr int32_t rows = ARCH92_MM3_SLAB_BYTES / (dim * sizeof(T));
        static_assert(rows * dim * sizeof(OUT_T) <= ARCH92_SY_RESULT_BYTES);
        static_assert(rows * dim * sizeof(T) <= ARCH92_MM3_SLAB_BYTES);
        const int32_t span = CeilDiv(constInfo.totalCost, GetBlockNum());
        const int32_t first = constInfo.aivIdx * span;
        const int32_t lastKey = Min(static_cast<int64_t>(first) + span, constInfo.totalCost);
        auto pipe = GetTPipePtr();
        const auto loaded = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_V));
        const auto ready = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_MTE3));
        const auto drained = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE3_MTE2));
        for (int32_t start = first; start < lastKey; start += 2 * rows) {
            const uint32_t n0 = Min(lastKey - start, rows) * dim;
            const int32_t second = start + rows;
            DataCopy(in0, scatterAddResGm[static_cast<int64_t>(start) * dim], n0);
            SetFlag<HardEvent::MTE2_V>(loaded);
            const uint32_t n1 = second < lastKey ? Min(lastKey - second, rows) * dim : 0;
            if (n1 != 0) {
                DataCopy(in1, scatterAddResGm[static_cast<int64_t>(second) * dim], n1);
            }
            WaitFlag<HardEvent::MTE2_V>(loaded);
            Cast(out0, in0, RoundMode::CAST_ROUND, n0);
            SetFlag<HardEvent::V_MTE3>(ready);
            WaitFlag<HardEvent::V_MTE3>(ready);
            DataCopy(dKeyIndexGm[static_cast<int64_t>(start) * dim], out0, n0);
            if (n1 != 0) {
                SetFlag<HardEvent::MTE2_V>(loaded);
                WaitFlag<HardEvent::MTE2_V>(loaded);
                Cast(out1, in1, RoundMode::CAST_ROUND, n1);
                SetFlag<HardEvent::V_MTE3>(ready);
                WaitFlag<HardEvent::V_MTE3>(ready);
                DataCopy(dKeyIndexGm[static_cast<int64_t>(second) * dim], out1, n1);
            }
            SetFlag<HardEvent::MTE3_MTE2>(drained);
            WaitFlag<HardEvent::MTE3_MTE2>(drained);
        }
    }
    __aicore__ inline bool TryShortVector8();
    __aicore__ inline void ProcessVector8();

    // gm addr
    GlobalTensor<INPUT_T> keyIndexGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<int32_t> topKGm;
    GlobalTensor<T> attnSoftmaxL1Gm;

    // workspace
    GlobalTensor<INPUT_T> gatherSYResGm;
    GlobalTensor<T> reduceSumResGm;
    GlobalTensor<T> reluGm;
    GlobalTensor<T> scatterAddResGm;
    GlobalTensor<T> scatterAddResGmPong;
    GlobalTensor<T> mm3DeterResGm;

    GlobalTensor<T> softmaxOutGm;
    GlobalTensor<T> dWeightGm;
    GlobalTensor<OUT_T> dKeyIndexGm;

    GM_ADDR actualSeqQlenAddr;
    GM_ADDR actualSeqKvlenAddr;
    GM_ADDR usedSeqQlenAddr;
    GM_ADDR usedSeqKvlenAddr;
    GM_ADDR cmpResidualKAddr;

    const optiling::SparseLightningIndexerGradRegBaseTilingData* tilingData;
    TPipe* pipe;

private:
    static constexpr int64_t UB_ROW_SIZE =
        SLIGradConstInfo::BUFFER_SIZE_BYTE_32K / (SLIGradConstInfo::dSizeQueryIndex * sizeof(T));
    static constexpr uint32_t PAIR_DMA_MAX_TOPK = 1024;
    static constexpr bool SUPPORTS_PEAK =
        Layout_Q == SLILayout::BSND && !Deterministic && std::is_same<INPUT_T, bfloat16_t>::value;
    // The target occupies the first 1024 floats. Each full tile reserves two descriptor flags after that.
    static constexpr uint32_t PEAK_RESIDUAL_OFFSET = PAIR_DMA_MAX_TOPK + 2 * PAIR_DMA_MAX_TOPK / VEC_SY_BASESIZE;
    int32_t peakSlot;
    int32_t peakPhysicalSlot;
    int32_t peakKey;

    __aicore__ inline void SetPeakSlot(const LocalTensor<T>& result, const LocalTensor<T>& prediction,
                                       const LocalTensor<T>& target, const SLIGradRunInfo& runInfo)
    {
        auto index = result.template ReinterpretCast<int32_t>()[8];
        FindPeakGradient(reinterpret_cast<__ubuf__ int32_t*>(index.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ float*>(prediction.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ float*>(target.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ float*>(result.GetPhyAddr()), runInfo.kRealSize);
        auto ready = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(ready);
        WaitFlag<HardEvent::V_S>(ready);
        peakSlot = index.GetValue(0);
        peakPhysicalSlot = peakSlot;
        peakKey = -1;
        if (static_cast<uint32_t>(peakSlot) >= runInfo.kRealSize) {
            return;
        }
        if constexpr (CAN_USE_PREFIX) {
            if (physicalPrefix) {
                // The comparator breaks ties in slot order. V6 consumes physical key order.
                peakKey = gatherIndexTbuf.Get<int32_t>().GetValue(peakSlot);
                peakSlot = peakKey;
                peakPhysicalSlot = peakKey;
                return;
            }
        }
        auto indices = gatherIndexTbuf.Get<int32_t>();
        peakKey = indices.GetValue(peakSlot);
        if (peakSlot < runInfo.kRealSize / VEC_SY_BASESIZE * VEC_SY_BASESIZE) {
            const int32_t even = indices.GetValue(peakSlot & ~1);
            if (even < -1) {
                peakPhysicalSlot ^= 1;
                if ((peakSlot & 1) == 0) {
                    peakKey = ~even;
                }
            }
        }
        if (peakKey >= runInfo.s2SparseLen) {
            peakKey = -1;
        }
    }

    __aicore__ inline void CopyPeakKey(const LocalTensor<INPUT_T>& gatheredKeyL1, const SLIGradRunInfo& runInfo,
                                       uint32_t rows)
    {
        // The tail MM2 result is resident. Its idle VECIN queue can stage one original key for MM4.
        constexpr uint32_t dim = SLIGradConstInfo::dSizeQueryIndex;
        auto key = reluQue.template AllocTensor<INPUT_T>();
        if (peakKey >= 0) {
            DataCopy(key, keyIndexGm[(runInfo.accumS2Idx + peakKey) * dim], dim);
        } else {
            Duplicate(key, static_cast<INPUT_T>(0), dim);
        }
        reluQue.template EnQue(key);
        key = reluQue.template DeQue<INPUT_T>();
        auto ready = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(ready);
        WaitFlag<HardEvent::V_MTE3>(ready);
        DataCopy(gatheredKeyL1[rows * BLOCK_SINGLE_LEN], key,
                 {dim / BLOCK_SINGLE_LEN, 1, 0, static_cast<uint16_t>(AlignTo<uint32_t>(rows, BLOCK_SINGLE_LEN) - 1)});
        auto done = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(done);
        WaitFlag<HardEvent::MTE3_V>(done);
        reluQue.template FreeTensor(key);
    }

    static constexpr bool CAN_USE_PREFIX =
        (Deterministic && !PreloadsCausalKeys) || (!Deterministic && (ReuseVerifiedKeys || Layout_Q == SLILayout::TND ||
                                                                      std::is_same<INPUT_T, bfloat16_t>::value));
    // Keep the established medium-head DefaultMask route. The wider scratch can hold one full index row.
    static constexpr bool SHORT_CAUSAL_PREFIX = !GeneralShape && SparseMode == SLISparseMode::RightDown;
    static constexpr uint32_t MIN_TND_PREFIX_KEYS = SHORT_CAUSAL_PREFIX && !PreloadsCausalKeys ? 32 : VEC_SY_BASESIZE;
    __aicore__ inline bool CanProbeTndPrefix() const
    {
        if constexpr ((ReuseVerifiedKeys && !RetainNarrowRelu) || SHORT_CAUSAL_PREFIX) {
            return true;
        }
        if constexpr (!Deterministic && Layout_Q == SLILayout::TND) {
            if constexpr (!GeneralShape && SparseMode == SLISparseMode::DefaultMask) {
                if (constInfo.bSize > 32 && constInfo.gSizeQueryIndex <= 48 && constInfo.kSize > PAIR_DMA_MAX_TOPK &&
                    constInfo.kSize <= ARCH92_ROW_INDEX_BYTES / sizeof(int32_t)) {
                    return true;
                }
            }
            // Keep the proven B>32 && N1<=64 path, and only extend N1 past 64 for compact-B
            // shapes (e.g. 0.5g_276 B=11,N1=91). Broad N1<=128 with huge B reallocates the
            // 8 KiB row-index buffer on every TND probe and shifts the whole UB layout.
            return constInfo.kSize >= VEC_SY_BASESIZE && constInfo.kSize <= ARCH92_ROW_INDEX_BYTES / sizeof(int32_t) &&
                   (SparseMode == SLISparseMode::RightDown || constInfo.gSizeQueryIndex > 3 * BLOCK_SINGLE_LEN) &&
                   ((constInfo.bSize > 32 && constInfo.gSizeQueryIndex <= 64) ||
                    (constInfo.bSize <= 32 && constInfo.gSizeQueryIndex > 64 &&
                     constInfo.gSizeQueryIndex <= ARCH92_MAX_HEADS));
        }
        return false;
    }
    bool physicalPrefix = false;
    static constexpr bool CACHE_PAIR_TILE = GeneralShape && !Deterministic && !ReuseVerifiedKeys && !CausalPreload &&
                                            Layout_Q == SLILayout::TND && SparseMode == SLISparseMode::DefaultMask;
    __aicore__ inline bool UseFullHeadTile(const SLIGradKRunInfo& tile) const
    {
        if constexpr (SUPPORTS_PEAK && SparseMode == SLISparseMode::RightDown && !HasSequsedQ && !HasSequsedK) {
            return physicalPrefix && constInfo.bSize == 1 && constInfo.gSizeQueryIndex == floatRepSize &&
                   constInfo.kSize == 1024 && constInfo.s2Size == constInfo.kSize &&
                   tile.s2RealBaseSize == 2 * floatRepSize;
        }
        return false;
    }
    uint32_t previousFullTiles = 0;
    uint32_t reusableFullTiles = 0;
    uint32_t mm3Slot = 0;
    bool cacheMediumTndRow = false;
    __aicore__ inline bool ReserveMediumTndIndices() const
    {
        return Layout_Q == SLILayout::TND && !Deterministic && SparseMode == SLISparseMode::DefaultMask &&
               constInfo.bSize > 32 && constInfo.gSizeQueryIndex > BLOCK_SINGLE_LEN &&
               constInfo.gSizeQueryIndex <= 3 * BLOCK_SINGLE_LEN && constInfo.kSize <= PAIR_DMA_MAX_TOPK;
    }
    __aicore__ inline __ubuf__ uint32_t* PrefixIndices()
    {
        return reinterpret_cast<__ubuf__ uint32_t*>(gatherIndexTbuf.Get<uint32_t>().GetPhyAddr());
    }
    __aicore__ inline __ubuf__ float* FloatAddr(const LocalTensor<float>& buffer)
    {
        return reinterpret_cast<__ubuf__ float*>(buffer.GetPhyAddr());
    }
    template <bool Overlap, bool ShortWindow, bool ShortKeys = false>
    __aicore__ inline bool TryPhysicalPrefix(const SLIGradRunInfo& row)
    {
        if constexpr (Deterministic) {
            const uint32_t minDeterKeys = row.kRealSize == row.s2SparseLen ? 4U : 32U;
            if (constInfo.kSize <= 64 || constInfo.kSize > GRAD_ROW_CAPACITY || row.kRealSize < minDeterKeys) {
                return false;
            }
        } else if constexpr (Layout_Q == SLILayout::TND) {
            // A row that already caches DMA pairs can reuse one contiguous span in V0 and V7
            // when the actual indices prove a permutation of the physical prefix.
            const bool cachedPairs = CACHE_PAIR_TILE && UseTndPairDma();
            const uint32_t minTndKeys =
                (ShortWindow || SHORT_CAUSAL_PREFIX || (ReuseVerifiedKeys && !RetainNarrowRelu)) ?
                    (row.kRealSize == row.actS2Size ? 4U : 32U) :
                    VEC_SY_BASESIZE;
            if (!ShortKeys && ((!CanProbeTndPrefix() && !cachedPairs) || row.kRealSize < minTndKeys)) {
                return false;
            }
        } else if constexpr (PreloadsCausalKeys || ReuseVerifiedKeys) {
            const uint32_t minReuseKeys =
                PreloadsCausalKeys ? VEC_SY_BASESIZE : (row.kRealSize == row.actS2Size ? 4U : 32U);
            if (row.kRealSize < minReuseKeys) {
                return false;
            }
        } else {
            const bool narrowCausal = HasSequsedK && SparseMode == SLISparseMode::RightDown && constInfo.bSize > 1 &&
                                      constInfo.gSizeQueryIndex <= BLOCK_SINGLE_LEN;
            // For these bounded causal windows two full tiles amortize the permutation check.
            const uint32_t minRows =
                (SparseMode == SLISparseMode::RightDown &&
                         (constInfo.kSize == 512 || (constInfo.kSize == 1024 && constInfo.s2Size == constInfo.kSize)) ?
                     2 :
                     4) *
                VEC_SY_BASESIZE;
            const bool narrowFullSet = SparseMode == SLISparseMode::DefaultMask &&
                                       constInfo.gSizeQueryIndex <= BLOCK_SINGLE_LEN &&
                                       row.s2SparseLen == row.kRealSize;
            if (!UseShortBsndPairs() || (constInfo.bSize != 1 && !narrowCausal) ||
                (constInfo.gSizeQueryIndex != 64 && !narrowFullSet && !narrowCausal) || row.kRealSize < minRows) {
                return false;
            }
        }
        // Widely separated sparse keys usually fail this inexpensive test before the full proof.
        auto indices = gatherIndexTbuf.Get<uint32_t>();
        if (row.s2SparseLen > row.kRealSize &&
            (indices.GetValue(0) >= row.kRealSize || indices.GetValue(row.kRealSize - 1) >= row.kRealSize)) {
            return false;
        }
        auto scratch = reluQue.template AllocTensor<float>();
        auto sum = softmaxReduceSumBuf.template Get<float>();
        const uint32_t count = row.kRealSize;
        auto target = scratch[GRAD_ROW_CAPACITY];
        if constexpr (Overlap) {
            DataCopyExtParams copy{1, static_cast<uint32_t>(constInfo.kSize * sizeof(T)), 0, 0, 0};
            DataCopyPad(target, attnSoftmaxL1Gm[row.t1Index * constInfo.kSize], copy, DataCopyPadExtParams<T>{});
        }
        Duplicate(scratch, 0.0f, (count + 63) / 64 * 64);
        auto loaded = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(loaded);
        WaitFlag<HardEvent::MTE2_V>(loaded);
        PipeBarrier<PIPE_V>();
        MarkPhysicalPrefix(FloatAddr(scratch), PrefixIndices(), count);
        PipeBarrier<PIPE_V>();
        ReduceSumVf(sum, scratch, count);
        auto checked = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(checked);
        WaitFlag<HardEvent::V_S>(checked);
        const bool valid = sum.GetValue(0) == static_cast<float>(count);
        if (valid) {
            constexpr bool deferTargetToV2 = CompensateGrad;
            if (!(deferTargetToV2 && constInfo.UsesGradientResidual())) {
                // Preserve the native full-slot target sum, including any unused suffix.
                if constexpr (!Overlap) {
                    DataCopyExtParams copy{1, static_cast<uint32_t>(constInfo.kSize * sizeof(T)), 0, 0, 0};
                    DataCopyPad(target, attnSoftmaxL1Gm[row.t1Index * constInfo.kSize], copy,
                                DataCopyPadExtParams<T>{});
                    SetFlag<HardEvent::MTE2_V>(loaded);
                    WaitFlag<HardEvent::MTE2_V>(loaded);
                }
                ReduceSumVf(sum, target, constInfo.kSize);
                MapPhysicalPrefix<true>(FloatAddr(gatherTbuf.Get<float>()), FloatAddr(target), PrefixIndices(), count);
            }
        }
        auto consumed = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(consumed);
        WaitFlag<HardEvent::V_MTE2>(consumed);
        reluQue.template FreeTensor(scratch);
        return valid;
    }
    static constexpr bool PREFETCH_FIRST_RELU =
        !Deterministic && Layout_Q == SLILayout::TND && SparseMode == SLISparseMode::DefaultMask;
    __aicore__ inline void CopyReluTile(const LocalTensor<T>& tile, const SLIGradRunInfo& runInfo, int64_t offset)
    {
        DataCopyExtParams copy;
        DataCopyPadExtParams<T> pad;
        copy.blockCount = runInfo.nIndexSize;
        copy.blockLen = VEC_P_BASESIZE * sizeof(T);
        copy.srcStride = (constInfo.kSizeAlign128 - VEC_P_BASESIZE) * sizeof(T);
        copy.dstStride = 0;
        DataCopyPad(tile, reluGm[offset], copy, pad);
    }
    // The dav_3510 simulator UB is 256 KiB. A full 8 KiB index cache on top of the shared
    // score slots and vector queues overruns it by about 1.6 KiB. Size the cache to the
    // aligned row, and keep the historical 8 KiB only while pair-DMA tags occupy the upper half.
    __aicore__ inline uint32_t IndexBufferBytes() const
    {
        const bool wide = CompensateGrad || UseRowIndexCache() || ReserveMediumTndIndices() || CanProbeTndPrefix();
        if (!wide) {
            return ARCH92_GATHER_INDEX_BYTES;
        }
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
        return ARCH92_ROW_INDEX_BYTES;
#else
        const bool pairTags =
            constInfo.kSize <= PAIR_DMA_MAX_TOPK && (UsePairDmaDescriptors() || ReserveMediumTndIndices());
        uint32_t elems = constInfo.kSize < VEC_SY_BASESIZE ? VEC_SY_BASESIZE : constInfo.kSize;
        elems = (elems + VEC_SY_BASESIZE - 1) / VEC_SY_BASESIZE * VEC_SY_BASESIZE;
        if (pairTags) {
            elems = ARCH92_ROW_INDEX_BYTES / static_cast<uint32_t>(sizeof(int32_t));
        }
        uint32_t bytes = elems * static_cast<uint32_t>(sizeof(int32_t));
        if (bytes < ARCH92_GATHER_INDEX_BYTES) {
            bytes = ARCH92_GATHER_INDEX_BYTES;
        }
        if (bytes > ARCH92_ROW_INDEX_BYTES) {
            bytes = ARCH92_ROW_INDEX_BYTES;
        }
        return bytes;
#endif
    }
    __aicore__ inline bool UseRowIndexCache() const
    {
        if constexpr (Deterministic) {
            return constInfo.kSize <= ARCH92_ROW_INDEX_BYTES / sizeof(int32_t);
        }
        if constexpr (ReuseVerifiedKeys && !RetainNarrowRelu) {
            if (constInfo.kSize <= ARCH92_ROW_INDEX_BYTES / sizeof(int32_t)) {
                return true;
            }
        }
        if constexpr (Layout_Q == SLILayout::TND && !Deterministic) {
            if (physicalPrefix) {
                return true;
            }
        }
        if constexpr (Layout_Q == SLILayout::TND && SparseMode == SLISparseMode::DefaultMask && !Deterministic) {
            // Long rows leave room for indices, but not the short-row DMA descriptors.
            if (constInfo.kSize > PAIR_DMA_MAX_TOPK && constInfo.kSize <= ARCH92_ROW_INDEX_BYTES / sizeof(int32_t)) {
                return true;
            }
        }
        if (!Deterministic && (constInfo.bSize <= 32 || UseTndPairDma())) {
            return true;
        }
        if constexpr (Layout_Q == SLILayout::TND && !Deterministic && std::is_same<INPUT_T, bfloat16_t>::value) {
            // Long two-head rows reuse the tagged indices in V7. The second half of this
            // buffer holds indices too, so the compact DMA descriptor limit stays unchanged.
            return constInfo.gSizeQueryIndex == 2 && constInfo.kSize <= ARCH92_ROW_INDEX_BYTES / sizeof(int32_t);
        }
        return false;
    }
    __aicore__ inline bool UseTndPairDma() const
    {
        if constexpr (Layout_Q == SLILayout::TND && !Deterministic && SparseMode == SLISparseMode::DefaultMask) {
            if (cacheMediumTndRow) {
                return true;
            }
        }
        // The entire row and its DMA descriptors fit in the two halves of the index buffer.
        return Layout_Q == SLILayout::TND && !Deterministic && constInfo.gSizeQueryIndex <= BLOCK_SINGLE_LEN &&
               constInfo.kSize <= PAIR_DMA_MAX_TOPK;
    }
    __aicore__ inline bool UsePairDmaDescriptors() const
    {
        return UseShortBsndPairs() || UseTndPairDma();
    }
    __aicore__ inline bool UseShortBsndPairs() const
    {
        return Layout_Q == SLILayout::BSND && !Deterministic && constInfo.bSize <= 32 &&
               constInfo.kSize <= PAIR_DMA_MAX_TOPK;
    }
    __aicore__ inline void CopyInTarget(const SLIGradRunInfo& runInfo)
    {
        DataCopyExtParams copy{1, static_cast<uint32_t>(constInfo.kSize * sizeof(T)), 0, 0, 0};
        DataCopyPad(gatherTbuf.Get<T>(), attnSoftmaxL1Gm[runInfo.t1Index * constInfo.kSize], copy,
                    DataCopyPadExtParams<T>{});
    }
    __aicore__ inline __ubuf__ uint64_t* GetPairDmaDescriptors(const SLIGradKRunInfo& kRunInfo, bool& compact)
    {
        if (!UsePairDmaDescriptors() || kRunInfo.s2RealBaseSize != VEC_SY_BASESIZE) {
            return nullptr;
        }
        auto flags = gatherTbuf.Get<uint64_t>();
        // The two 64-key halves each classify their pairs as compact (0), extended (1), or invalid (2).
        const uint64_t kinds = flags.GetValue(PAIR_DMA_MAX_TOPK / 2 + kRunInfo.s2Idx);
        constexpr uint64_t invalidHalfMask = (uint64_t{2} << 32) | 2;
        if ((kinds & invalidHalfMask) != 0) {
            return nullptr;
        }
        compact = kinds == 0;
        auto indices = gatherIndexTbuf.Get<uint64_t>();
        return reinterpret_cast<__ubuf__ uint64_t*>(indices.GetPhyAddr()) +
               (PAIR_DMA_MAX_TOPK + kRunInfo.s2Idx * VEC_SY_BASESIZE) / 2;
    }
    template <bool Scatter, bool Compact, typename Elem>
    __aicore__ inline void CopyKeyPairs(__ubuf__ uint64_t* descriptors, const LocalTensor<Elem>& tile,
                                        const GlobalTensor<Elem>& keys)
    {
        constexpr uint32_t dim = SLIGradConstInfo::dSizeQueryIndex;
        constexpr uint32_t rowBytes = dim * sizeof(Elem);
#pragma unroll 4
        for (uint32_t pair = 0; pair < VEC_SY_BASESIZE / 2; ++pair) {
            uint64_t descriptor = descriptors[pair];
            int64_t offset = static_cast<int64_t>(static_cast<uint32_t>(descriptor)) * dim;
            const uint32_t skipped = static_cast<uint32_t>(descriptor >> 32);
            if constexpr (Compact) {
                constexpr uint16_t blocks = rowBytes / SLIGradConstInfo::BUFFER_SIZE_BYTE_32;
                const uint16_t stride = static_cast<uint16_t>(skipped * blocks);
                if constexpr (Scatter) {
                    DataCopy(keys[offset], tile[pair * 2 * dim], DataCopyParams{2, blocks, 0, stride});
                } else {
                    DataCopy(tile[pair * 2 * dim], keys[offset], DataCopyParams{2, blocks, stride, 0});
                }
            } else if constexpr (Scatter) {
                uint32_t stride = skipped * rowBytes;
                DataCopyExtParams copy{2, rowBytes, 0, stride, 0};
                DataCopyPad(keys[offset], tile[pair * 2 * dim], copy);
            } else {
                uint32_t stride = skipped * rowBytes;
                DataCopyExtParams copy{2, rowBytes, stride, 0, 0};
                DataCopyPad(tile[pair * 2 * dim], keys[offset], copy, DataCopyPadExtParams<Elem>{});
            }
        }
    }
    template <bool Scatter, typename Elem>
    __aicore__ inline bool TryCopyKeyPairs(const SLIGradKRunInfo& info, const LocalTensor<Elem>& tile,
                                           const GlobalTensor<Elem>& keys)
    {
        bool compact = false;
        auto descriptors = GetPairDmaDescriptors(info, compact);
        if (descriptors == nullptr) {
            return false;
        }
        if (compact && reinterpret_cast<uint64_t>(keys.GetPhyAddr()) % SLIGradConstInfo::BUFFER_SIZE_BYTE_32 == 0) {
            CopyKeyPairs<Scatter, true>(descriptors, tile, keys);
        } else {
            CopyKeyPairs<Scatter, false>(descriptors, tile, keys);
        }
        return true;
    }
    __aicore__ inline __ubuf__ int32_t* GetPairTags(const SLIGradKRunInfo& kRunInfo)
    {
        if constexpr (Deterministic) {
            return nullptr;
        }
        if constexpr (CAN_USE_PREFIX) {
            if (physicalPrefix) {
                return nullptr;
            }
        }
        if (!UseRowIndexCache() || kRunInfo.s2RealBaseSize != VEC_SY_BASESIZE) {
            return nullptr;
        }
        auto indices = gatherIndexTbuf.Get<int32_t>();
        return reinterpret_cast<__ubuf__ int32_t*>(indices.GetPhyAddr()) + kRunInfo.s2Idx * VEC_SY_BASESIZE;
    }
    __aicore__ inline void CopyInIndices(int64_t offset, uint32_t count);
    static constexpr int32_t DETER_SOURCE_GROUP = 4;
    __aicore__ inline bool TryScatterSingleKeyWave(SLIGradRunInfo& runInfo, DeterBatchCursor& cursor, int32_t coreNum,
                                                   Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& tmpBuf,
                                                   const LocalTensor<int32_t>& idxScratch,
                                                   const __ubuf__ int32_t* deterPrefixFlags);
    __aicore__ inline int32_t ScatterShortTndWave(SLIGradRunInfo& runInfo, DeterBatchCursor& cursor, int32_t coreNum,
                                                  Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& tmpBuf,
                                                  int32_t firstSource, bool& hasScatter, const event_t* fallbackEvents,
                                                  const __ubuf__ int32_t* deterPrefixFlags);
    __aicore__ inline bool ScatterThreeKeys(const __ubuf__ int32_t* ids, const LocalTensor<T>& gradients,
                                            const GlobalTensor<T>& output, int32_t limit);
    template <bool Cached, bool PairDescriptors = Cached>
    __aicore__ inline void ScatterTile(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& bmm3ResBuf,
                                       SLIGradRunInfo& runInfo, SLIGradKRunInfo& kRunInfo);

    __aicore__ inline LocalTensor<int32_t> GetGatherIndices(const SLIGradRunInfo& runInfo,
                                                            const SLIGradKRunInfo& kRunInfo);
    template <bool Tagged = true, typename IndexTensor>
    __aicore__ inline bool GatherKeyTile(const LocalTensor<INPUT_T>& tile, const IndexTensor& indices,
                                         const SLIGradRunInfo& runInfo, uint32_t rows);
    template <typename IndexTensor>
    __aicore__ inline void ClearInvalidKeys(const LocalTensor<INPUT_T>& tile, const IndexTensor& indices, uint32_t rows,
                                            int32_t limit);
    __aicore__ inline int64_t GetKeyGmOffset(int64_t realS2Idx, const SLIGradRunInfo& runInfo, int64_t s2IdLimit);
    __aicore__ inline void GetRealS2Idx(int64_t s2GmOffset, int64_t& realS2Idx, const SLIGradRunInfo& runInfo,
                                        SLIGradKRunInfo& kRunInfo);
    __aicore__ inline bool GetBS1Index(int64_t usedT1Index, DeterBatchCursor& cursor, int64_t& bIdx, int64_t& s1Idx,
                                       int64_t& accumS1Len, int64_t& accumS2Len, int32_t& actualSeqLensQ,
                                       int32_t& actualSeqLensK);
    __aicore__ inline void GetRunInfo(int64_t taskId, int64_t bIdx, int64_t s1Idx, SLIGradRunInfo& runInfo,
                                      int64_t accumS1Len, int64_t accumS2Len, int32_t actualSeqLensQ,
                                      int32_t actualSeqLensK, int32_t cmpResidualK);
    __aicore__ inline int32_t GetS2SparseLen(int32_t bIdx, int32_t s1Idx, int32_t actualSeqLensQ,
                                             int32_t actualSeqLensK, int32_t cmpResidualK);
    SLIGradConstInfo constInfo;
    TBuf<> gatherTbuf;
    TBuf<> gatherIndexTbuf;
    TQue<QuePosition::VECOUT, 1> reduceSumOutQue;
    TBuf<> softmaxReduceSumBuf;
    TQue<QuePosition::VECIN, 1> weightInQue;
    TQue<QuePosition::VECOUT, 1> gatherKeyQue[2];
    TQue<QuePosition::VECOUT, 1> gatherKeyIndexQue[2];
    TQue<QuePosition::VECIN, 1> maxInQue;
    TQue<QuePosition::VECIN, 1> sumInQue;
    TQue<QuePosition::VECIN, 1> lseInQue;
    TQue<QuePosition::VECOUT, 1> mulsResQue;
    TQue<QuePosition::VECIN, 1> mulsInQue;
    TQue<QuePosition::VECOUT, 1> lossSumQue;
    TQue<QuePosition::VECIN, 1> reluQue;
    TQue<QuePosition::VECOUT, 1> reluGradQue;
    TQue<QuePosition::VECOUT, 1> dwQue;
    TQue<QuePosition::VECOUT, 1> dwOutQue;
    TQue<QuePosition::VECIN, 1> scatterAddInQue[2];
    TQue<QuePosition::VECIN, 1> scatterAddInQue2[2];
    TQue<QuePosition::VECOUT, 1> dKeyOutQue[2];
};

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::InitParams(
    const SLIGradConstInfo& vecConstInfo, const optiling::SparseLightningIndexerGradRegBaseTilingData* tiling)
{
    this->constInfo = vecConstInfo;
    tilingData = tiling;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::InitGlobalBuffer(
    GM_ADDR key, GM_ADDR weight, GM_ADDR sparseIndices, GM_ADDR attnSoftmaxL1, GM_ADDR dKey, GM_ADDR dWeight,
    GM_ADDR softmaxOut, GlobalTensor<INPUT_T>& gatherSYRes, GlobalTensor<T>& relu, GlobalTensor<T>& reduceSumRes,
    GlobalTensor<T>& scatterAddRes, GlobalTensor<T>& scatterAddResPong, GlobalTensor<T>& bmm3Res, GM_ADDR cuSeqlensQ,
    GM_ADDR cuSeqlensK, GM_ADDR sequsedQ, GM_ADDR sequsedK, GM_ADDR cmpResidualK)
{
    keyIndexGm.SetGlobalBuffer((__gm__ INPUT_T*)key);
    weightGm.SetGlobalBuffer((__gm__ T*)weight);
    topKGm.SetGlobalBuffer((__gm__ int32_t*)sparseIndices);
    attnSoftmaxL1Gm.SetGlobalBuffer((__gm__ T*)attnSoftmaxL1);

    dKeyIndexGm.SetGlobalBuffer((__gm__ OUT_T*)dKey);
    dWeightGm.SetGlobalBuffer((__gm__ T*)dWeight);
    softmaxOutGm.SetGlobalBuffer((__gm__ T*)softmaxOut);

    this->gatherSYResGm = gatherSYRes;
    this->reluGm = relu;
    this->reduceSumResGm = reduceSumRes;
    this->scatterAddResGm = scatterAddRes;

    actualSeqQlenAddr = cuSeqlensQ;
    actualSeqKvlenAddr = cuSeqlensK;
    usedSeqQlenAddr = sequsedQ;
    usedSeqKvlenAddr = sequsedK;
    cmpResidualKAddr = cmpResidualK;

    if constexpr (Deterministic) {
        this->mm3DeterResGm = bmm3Res;
        this->scatterAddResGmPong = scatterAddResPong;
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::InitBuffers(TPipe* pipe)
{
    pipe->InitBuffer(this->gatherTbuf, ARCH92_GATHER_SCRATCH_BYTES);
    pipe->InitBuffer(this->gatherIndexTbuf, IndexBufferBytes());
    pipe->InitBuffer(this->reduceSumOutQue, 1, ARCH92_SOFTMAX_BYTES);
    pipe->InitBuffer(this->weightInQue, 1, 128 * sizeof(float));
    pipe->InitBuffer(this->reluQue, 1, ARCH92_MAX_HEADS * VEC_P_BASESIZE * sizeof(T));
    pipe->InitBuffer(this->reluGradQue, 1, ARCH92_MAX_HEADS * VEC_P_BASESIZE * sizeof(INPUT_T));
    pipe->InitBuffer(this->dwQue, 1, 128 * sizeof(float));
    pipe->InitBuffer(this->dwOutQue, 1, 128 * sizeof(float));
    pipe->InitBuffer(this->softmaxReduceSumBuf, SLIGradConstInfo::BUFFER_SIZE_BYTE_64);
    auto dwUb = this->dwQue.template AllocTensor<T>();
    Duplicate(dwUb, 0.0f, 128);
    this->dwQue.template FreeTensor(dwUb);
    if constexpr (CompensateGrad) {
        auto dwLowUb = this->dwOutQue.template AllocTensor<T>();
        Duplicate(dwLowUb, 0.0f, 128);
        this->dwOutQue.template FreeTensor(dwLowUb);
    }
}

TEMPLATES_DEF_NO_DEFAULT
template <bool Preload, bool DirectIndices, bool CachedShort>
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::ProcessVector0(const LocalTensor<INPUT_T>& gatheredKeyL1,
                                                                   SLIGradRunInfo& runInfo, SLIGradKRunInfo& kRunInfo)
{
    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_GATHER_TO_MM12_FLAG[kRunInfo.kTaskIdMod2]);
    if constexpr (ReuseVerifiedKeys || Deterministic ||
                  (CAN_USE_PREFIX && Layout_Q == SLILayout::BSND && SparseMode == SLISparseMode::RightDown)) {
        if (kRunInfo.s2Idx < reusableFullTiles) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_GATHER_TO_MM12_FLAG[kRunInfo.kTaskIdMod2]);
            return;
        }
    }
    if constexpr (Preload || PreloadsCausalKeys) {
        if ((Preload || CanPreloadPrefixKeys(runInfo, constInfo)) && physicalPrefix) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_GATHER_TO_MM12_FLAG[kRunInfo.kTaskIdMod2]);
            return;
        }
    }
    // V0 and V6 run in separate row phases. The two queues provide the MTE2 -> V -> MTE3 handoff.
    auto ndTile = this->reluQue.template AllocTensor<INPUT_T>();
    auto indices = GetTileIndices<DirectIndices, CachedShort>(runInfo, kRunInfo);
    uint16_t rows = static_cast<uint16_t>(kRunInfo.s2RealBaseSize);
    bool hasInvalidKeys = false;
    if constexpr (DirectIndices) {
        hasInvalidKeys = GatherKeyTile(ndTile, topKGm[runInfo.topkGmBaseOffset], runInfo, rows);
    } else if (CAN_USE_PREFIX && physicalPrefix) {
        constexpr uint32_t dim = SLIGradConstInfo::dSizeQueryIndex;
        const int64_t offset = (runInfo.accumS2Idx + kRunInfo.s2Idx * runInfo.s2BaseSize) * dim;
        if constexpr (CACHE_PAIR_TILE) {
            if (UseTndPairDma()) {
                // A proven prefix needs no pair descriptors. Reuse their UB space until this row's V7.
                gatherIndexTbuf.Get<int64_t>().SetValue(PAIR_DMA_MAX_TOPK / 2 + kRunInfo.s2Idx, offset);
            }
        }
        DataCopy(ndTile, keyIndexGm[offset], rows * dim);
    } else if (!CachedShort &&
               !TryCopyKeyPairs<false>(kRunInfo, ndTile,
                                       keyIndexGm[runInfo.accumS2Idx * SLIGradConstInfo::dSizeQueryIndex])) {
        hasInvalidKeys = GatherKeyTile(ndTile, indices, runInfo, rows);
    } else if constexpr (CachedShort) {
        hasInvalidKeys = GatherKeyTile<false>(ndTile, indices, runInfo, rows);
    }
    this->reluQue.template EnQue(ndTile);
    ndTile = this->reluQue.template DeQue<INPUT_T>();
    if (unlikely(hasInvalidKeys)) {
        ClearInvalidKeys(ndTile, indices, rows, runInfo.s2SparseLen);
    }
    auto nzTile = this->reluGradQue.template AllocTensor<INPUT_T>();
    Ub2UbNd2Nz<INPUT_T>(nzTile, ndTile, rows, kRunInfo.dValue);
    this->reluGradQue.template EnQue(nzTile);
    nzTile = this->reluGradQue.template DeQue<INPUT_T>();
    uint32_t dstNzC0Stride = AlignTo(kRunInfo.s2RealBaseSize, static_cast<uint32_t>(BLOCK_SINGLE_LEN));
    DataCopy(gatheredKeyL1, nzTile,
             {static_cast<uint16_t>(kRunInfo.dValue >> 4), rows, 0, static_cast<uint16_t>(dstNzC0Stride - rows)});
    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_GATHER_TO_MM12_FLAG[kRunInfo.kTaskIdMod2]);
    this->reluGradQue.template FreeTensor(nzTile);

    if (kRunInfo.spillGather) {
        int64_t gmOffset = static_cast<int64_t>(kRunInfo.s2Idx) * runInfo.s2BaseSize * kRunInfo.dValue;
        DataCopy(gatherSYResGm[gmOffset], ndTile, rows * kRunInfo.dValue);
        // This VECIN slot also feeds MTE3 on a spill. Return it after that reader has finished.
        auto spillDone = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(spillDone);
        WaitFlag<HardEvent::MTE3_V>(spillDone);
    }
    this->reluQue.template FreeTensor(ndTile);
}

TEMPLATES_DEF_NO_DEFAULT
template <typename IndexTensor>
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::ClearInvalidKeys(const LocalTensor<INPUT_T>& tile,
                                                                     const IndexTensor& indices, uint32_t rows,
                                                                     int32_t limit)
{
    constexpr uint32_t dim = SLIGradConstInfo::dSizeQueryIndex;
    for (uint32_t row = 0; row < rows; ++row) {
        int32_t index = indices.GetValue(row);
        if (index < 0 && (index == -1 || !UseRowIndexCache() || rows != VEC_SY_BASESIZE)) {
            // A -1 suffix can start before the scheduled end of the tile.
            Duplicate(tile[row * dim], static_cast<INPUT_T>(0), (rows - row) * dim);
            break;
        }
        if (index >= limit) {
            Duplicate(tile[row * dim], static_cast<INPUT_T>(0), dim);
        }
    }
    PipeBarrier<PIPE_V>();
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline int64_t SligBlockVec<TEMPLATE_ARGS>::GetKeyGmOffset(int64_t realS2Idx, const SLIGradRunInfo& runInfo,
                                                                      int64_t s2IdLimit)
{
    if (realS2Idx < 0 || realS2Idx >= s2IdLimit) {
        return -1;
    }
    int64_t realKeyGmOffset = runInfo.accumS2Idx + realS2Idx;
    return realKeyGmOffset;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::GetRealS2Idx(int64_t s2GmOffset, int64_t& realS2Idx,
                                                                 const SLIGradRunInfo& runInfo,
                                                                 SLIGradKRunInfo& kRunInfo)
{
    int64_t topkGmIdx = (s2GmOffset + kRunInfo.s2Idx * runInfo.s2BaseSize);
    realS2Idx = -1;
    if (topkGmIdx >= 0 && topkGmIdx < runInfo.kRealSize) {
        realS2Idx = topKGm.GetValue(runInfo.topkGmBaseOffset + topkGmIdx);
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::CopyInIndices(int64_t offset, uint32_t count)
{
    auto sToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
    SetFlag<HardEvent::S_MTE2>(sToMte2);
    WaitFlag<HardEvent::S_MTE2>(sToMte2);
    DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0};
    DataCopyPad(gatherIndexTbuf.Get<int32_t>(), topKGm[offset], copy, DataCopyPadExtParams<int32_t>{});
    auto mte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(mte2ToS);
    WaitFlag<HardEvent::MTE2_S>(mte2ToS);
}

TEMPLATES_DEF_NO_DEFAULT
template <bool Overlap, bool ShortWindow>
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::PrepareRowIndices(const SLIGradRunInfo& runInfo)
{
    int64_t priorBase = -1;
    uint32_t priorKeys = 0;
    if constexpr (ReuseVerifiedKeys || Deterministic) {
        priorBase = this->keyBase;
        priorKeys = this->keyCount;
        this->keyCount = reusableFullTiles = 0;
    }
    if constexpr ((Layout_Q == SLILayout::TND && !Deterministic) || Deterministic) {
        physicalPrefix = false;
    }
    if constexpr (Layout_Q == SLILayout::TND && !Deterministic && SparseMode == SLISparseMode::DefaultMask) {
        cacheMediumTndRow = runInfo.kRealSize >= 2 * VEC_SY_BASESIZE && ReserveMediumTndIndices();
    }
    const uint32_t minProbeKeys = (ShortWindow || SHORT_CAUSAL_PREFIX || (ReuseVerifiedKeys && !RetainNarrowRelu)) ?
                                      (runInfo.kRealSize == runInfo.actS2Size ? 4U : 32U) :
                                      VEC_SY_BASESIZE;
    if (UseRowIndexCache() || (CanProbeTndPrefix() && runInfo.kRealSize >= minProbeKeys)) {
        // V1 and V6 can still be reading the preceding row's cached pair tags.
        if constexpr (!Deterministic) {
            auto done = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
            SetFlag<HardEvent::V_MTE2>(done);
            WaitFlag<HardEvent::V_MTE2>(done);
        }
        CopyInIndices(runInfo.topkGmBaseOffset, runInfo.kRealSize);
        if constexpr (CAN_USE_PREFIX) {
            physicalPrefix = TryPhysicalPrefix<Overlap, ShortWindow>(runInfo);
            if constexpr (ReuseVerifiedKeys || Deterministic) {
                if (physicalPrefix && runInfo.s2LoopTimes <= constInfo.gatherL1Slots) {
                    if (priorBase == runInfo.accumS2Idx) {
                        reusableFullTiles = priorKeys == runInfo.kRealSize ?
                                                runInfo.s2LoopTimes :
                                                Min(priorKeys, runInfo.kRealSize) / VEC_SY_BASESIZE;
                    }
                    this->keyBase = runInfo.accumS2Idx;
                    this->keyCount = runInfo.kRealSize;
                }
            }
            if constexpr (!ReuseVerifiedKeys && !Deterministic && Layout_Q == SLILayout::BSND &&
                          SparseMode == SLISparseMode::RightDown) {
                // A single batch has one immutable K. Only complete tiles use the same NZ stride on every row.
                reusableFullTiles = previousFullTiles;
                previousFullTiles = physicalPrefix && constInfo.bSize == 1 && constInfo.gSizeQueryIndex == 64 &&
                                            constInfo.kSize == 1024 && constInfo.s2Size == constInfo.kSize &&
                                            runInfo.s2LoopTimes <= constInfo.gatherL1Slots ?
                                        runInfo.kRealSize / VEC_SY_BASESIZE :
                                        0;
                reusableFullTiles = Min(reusableFullTiles, previousFullTiles);
            }
            if (physicalPrefix) {
                return;
            }
        }
        if constexpr (Layout_Q == SLILayout::TND && !Deterministic) {
            if (!UseRowIndexCache()) {
                return;
            }
        }
        uint32_t fullTiles = Deterministic ? 0 : runInfo.kRealSize / VEC_SY_BASESIZE;
        if (fullTiles != 0) {
            auto ready = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(ready);
            WaitFlag<HardEvent::MTE2_V>(ready);
            auto indices = gatherIndexTbuf.Get<int32_t>();
            auto indexAddr = reinterpret_cast<__ubuf__ int32_t*>(indices.GetPhyAddr());
            if (UsePairDmaDescriptors()) {
                // Short rows leave the upper half of both scratch buffers free for V0 through V7.
                auto scratch = gatherTbuf.Get<uint32_t>();
                auto flags = reinterpret_cast<__ubuf__ uint32_t*>(scratch.GetPhyAddr()) + PAIR_DMA_MAX_TOPK;
                MarkDescendingKeyPairs<true>(indexAddr, fullTiles * 2, runInfo.s2SparseLen,
                                             indexAddr + PAIR_DMA_MAX_TOPK, flags);
            } else {
                MarkDescendingKeyPairs(indexAddr, fullTiles * 2, runInfo.s2SparseLen);
            }
            auto tagged = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(tagged);
            WaitFlag<HardEvent::V_S>(tagged);
        }
        // V6 consumes the lower scratch half. Pair flags in the upper half remain live through V7.
        if (UseShortBsndPairs()) {
            CopyInTarget(runInfo);
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline LocalTensor<int32_t> SligBlockVec<TEMPLATE_ARGS>::GetGatherIndices(const SLIGradRunInfo& runInfo,
                                                                                     const SLIGradKRunInfo& kRunInfo)
{
    const int64_t tileOffset = static_cast<int64_t>(kRunInfo.s2Idx) * runInfo.s2BaseSize;
    LocalTensor<int32_t> indices = gatherIndexTbuf.Get<int32_t>();
    if (UseRowIndexCache()) {
        return indices[tileOffset];
    }
    CopyInIndices(runInfo.topkGmBaseOffset + tileOffset, kRunInfo.s2RealBaseSize);
    return indices;
}

TEMPLATES_DEF_NO_DEFAULT
template <bool Tagged, typename IndexTensor>
__aicore__ inline bool SligBlockVec<TEMPLATE_ARGS>::GatherKeyTile(const LocalTensor<INPUT_T>& tile,
                                                                  const IndexTensor& indices,
                                                                  const SLIGradRunInfo& runInfo, uint32_t rows)
{
    constexpr uint32_t dim = SLIGradConstInfo::dSizeQueryIndex;
    constexpr uint32_t rowBytes = dim * sizeof(INPUT_T);
    bool hasInvalidKeys = false;
    auto keys = keyIndexGm[runInfo.accumS2Idx * dim];
    if constexpr (Deterministic) {
        constexpr uint16_t rowBlocks = rowBytes / SLIGradConstInfo::BUFFER_SIZE_BYTE_32;
        const bool alignedKeys =
            reinterpret_cast<uint64_t>(keys.GetPhyAddr()) % SLIGradConstInfo::BUFFER_SIZE_BYTE_32 == 0;
        for (uint32_t row = 0; row < rows; row += 2) {
            int32_t first = indices.GetValue(row);
            int32_t second = row + 1 < rows ? indices.GetValue(row + 1) : -1;
            if (unlikely(first < 0)) {
                return true;
            }
            const int64_t skipped = static_cast<int64_t>(second) - first - 1;
            if (alignedKeys && second < runInfo.s2SparseLen && skipped >= 0 && skipped <= UINT16_MAX / rowBlocks) {
                DataCopy(tile[row * dim], keys[static_cast<int64_t>(first) * dim],
                         DataCopyParams{2, rowBlocks, static_cast<uint16_t>(skipped * rowBlocks), 0});
            } else if (second < runInfo.s2SparseLen - 1 && skipped >= 0 && skipped * rowBytes < INT32_MAX) {
                DataCopyExtParams copy{2, rowBytes, static_cast<uint32_t>(skipped * rowBytes), 0, 0};
                DataCopyPad(tile[row * dim], keys[static_cast<int64_t>(first) * dim], copy,
                            DataCopyPadExtParams<INPUT_T>{});
            } else {
                if (first < runInfo.s2SparseLen) {
                    DataCopy(tile[row * dim], keys[static_cast<int64_t>(first) * dim], dim);
                } else {
                    hasInvalidKeys = true;
                }
                if (row + 1 < rows) {
                    if (second >= 0 && second < runInfo.s2SparseLen) {
                        DataCopy(tile[(row + 1) * dim], keys[static_cast<int64_t>(second) * dim], dim);
                    } else {
                        hasInvalidKeys = true;
                    }
                }
            }
        }
        return hasInvalidKeys;
    }
    const bool taggedTile = Tagged && !Deterministic && UseRowIndexCache() && rows == VEC_SY_BASESIZE;
    for (uint32_t row = 0; row < rows; row += 2) {
        int32_t first = indices.GetValue(row);
        int32_t second = row + 1 < rows ? indices.GetValue(row + 1) : -1;
        if (taggedTile && first < -1) {
            int32_t high = ~first;
            first = second;
            second = high;
        }
        if (unlikely(first < 0)) {
            return true;
        }
        int64_t stride = (static_cast<int64_t>(second) - first - 1) * rowBytes;
        if (second < runInfo.s2SparseLen - 1 && stride >= 0 && stride < INT32_MAX) {
            DataCopyExtParams copy{2, rowBytes, static_cast<uint32_t>(stride), 0, 0};
            DataCopyPad(tile[row * dim], keys[static_cast<int64_t>(first) * dim], copy,
                        DataCopyPadExtParams<INPUT_T>{});
        } else {
            if (first < runInfo.s2SparseLen) {
                DataCopy(tile[row * dim], keys[static_cast<int64_t>(first) * dim], dim);
            } else {
                hasInvalidKeys = true;
            }
            if (row + 1 < rows) {
                if (second >= 0 && second < runInfo.s2SparseLen) {
                    DataCopy(tile[(row + 1) * dim], keys[static_cast<int64_t>(second) * dim], dim);
                } else {
                    hasInvalidKeys = true;
                }
            }
        }
    }
    return hasInvalidKeys;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline bool SligBlockVec<TEMPLATE_ARGS>::GetBS1Index(int64_t usedT1Index, DeterBatchCursor& cursor,
                                                                int64_t& bIdx, int64_t& s1Idx, int64_t& accumS1Len,
                                                                int64_t& accumS2Len, int32_t& actualSeqLensQ,
                                                                int32_t& actualSeqLensK)
{
    if (usedT1Index >= constInfo.totalNum) {
        return false;
    }
    const int64_t previousBatch = cursor.batchIdx;
    if constexpr (Layout_Q == SLILayout::BSND && !HasSequsedQ) {
        bIdx = usedT1Index / constInfo.s1Size;
        s1Idx = usedT1Index % constInfo.s1Size;
        actualSeqLensQ = constInfo.s1Size;
    } else {
        while (usedT1Index >= cursor.usedQEnd && cursor.batchIdx + 1 < constInfo.bSize) {
            ++cursor.batchIdx;
            cursor.usedQStart = cursor.usedQEnd;
            if constexpr (HasSequsedQ) {
                cursor.usedQEnd += Max<int32_t>(((__gm__ int32_t*)usedSeqQlenAddr)[cursor.batchIdx], 0);
            } else {
                cursor.usedQEnd = ((__gm__ int32_t*)actualSeqQlenAddr)[cursor.batchIdx + 1];
            }
        }
        bIdx = cursor.batchIdx;
        s1Idx = usedT1Index - cursor.usedQStart;
        actualSeqLensQ = cursor.usedQEnd - cursor.usedQStart;
    }

    if constexpr (Layout_Q == SLILayout::TND) {
        // All producer rows in this batch share the same packed offsets, used K length and residual.
        if (bIdx != previousBatch) {
            if constexpr (HasSequsedQ) {
                cursor.tndQStart = ((__gm__ int32_t*)actualSeqQlenAddr)[bIdx];
            } else {
                cursor.tndQStart = cursor.usedQStart;
            }
            cursor.tndQCap = Max<int32_t>(
                ((__gm__ int32_t*)actualSeqQlenAddr)[bIdx + 1] - static_cast<int32_t>(cursor.tndQStart), 0);
            cursor.tndKStart = ((__gm__ int32_t*)actualSeqKvlenAddr)[bIdx];
            const int32_t physKSize = Max<int32_t>(
                ((__gm__ int32_t*)actualSeqKvlenAddr)[bIdx + 1] - static_cast<int32_t>(cursor.tndKStart), 0);
            if constexpr (HasSequsedK) {
                cursor.tndKSize = Max<int32_t>(0, Min<int32_t>(((__gm__ int32_t*)usedSeqKvlenAddr)[bIdx], physKSize));
            } else {
                cursor.tndKSize = physKSize;
            }
            if constexpr (HasCmpResidualK) {
                if (constInfo.sparseMode == SLISparseMode::RightDown && constInfo.cmpRatio != 1) {
                    cursor.cmpResidualK = ((__gm__ int32_t*)cmpResidualKAddr)[bIdx];
                }
            }
        }
        accumS1Len = cursor.tndQStart;
        accumS2Len = cursor.tndKStart;
        actualSeqLensK = cursor.tndKSize;
    } else {
        accumS1Len = bIdx * constInfo.s1Size;
        accumS2Len = bIdx * constInfo.s2Size;
        if (bIdx != previousBatch) {
            cursor.batchIdx = bIdx;
            cursor.tndQCap = static_cast<int32_t>(constInfo.s1Size);
            const int32_t physKSize = static_cast<int32_t>(constInfo.s2Size);
            if constexpr (HasSequsedK) {
                cursor.tndKSize = Max<int32_t>(0, Min<int32_t>(((__gm__ int32_t*)usedSeqKvlenAddr)[bIdx], physKSize));
            } else {
                cursor.tndKSize = physKSize;
            }
            if constexpr (HasCmpResidualK) {
                if (constInfo.sparseMode == SLISparseMode::RightDown && constInfo.cmpRatio != 1) {
                    cursor.cmpResidualK = ((__gm__ int32_t*)cmpResidualKAddr)[bIdx];
                }
            }
        }
        actualSeqLensK = cursor.tndKSize;
    }
    if constexpr (HasSequsedQ) {
        if (s1Idx < 0 || s1Idx >= cursor.tndQCap) {
            actualSeqLensQ = 0;
            actualSeqLensK = 0;
            return true;
        }
        actualSeqLensQ = Min<int32_t>(actualSeqLensQ, cursor.tndQCap);
    }
    return true;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::GetRunInfo(int64_t taskId, int64_t bIdx, int64_t s1Idx,
                                                               SLIGradRunInfo& runInfo, int64_t accumS1Len,
                                                               int64_t accumS2Len, int32_t actualSeqLensQ,
                                                               int32_t actualSeqLensK, int32_t cmpResidualK)
{
    runInfo.taskId = taskId;
    runInfo.taskIdMod2 = taskId & 1;

    runInfo.bIdx = bIdx;
    runInfo.s1Idx = s1Idx;
    runInfo.actS1Size = actualSeqLensQ;
    runInfo.actS2Size = actualSeqLensK;
    runInfo.accumS1Idx = accumS1Len + s1Idx;
    runInfo.accumS2Idx = accumS2Len;
    runInfo.s2SparseLen =
        GetS2SparseLen(runInfo.bIdx, runInfo.s1Idx, runInfo.actS1Size, runInfo.actS2Size, cmpResidualK);
    runInfo.s2SparseLen = Min(runInfo.s2SparseLen, runInfo.actS2Size);
    runInfo.s2RealSize = Min(constInfo.kSize, runInfo.s2SparseLen);

    runInfo.kRealSize = runInfo.s2RealSize;

    runInfo.topkGmBaseOffset = runInfo.accumS1Idx * constInfo.kSize;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline int32_t SligBlockVec<TEMPLATE_ARGS>::GetS2SparseLen(int32_t bIdx, int32_t s1Idx,
                                                                      int32_t actualSeqLensQ, int32_t actualSeqLensK,
                                                                      int32_t cmpResidualK)
{
    if (constInfo.sparseMode == SLISparseMode::RightDown) {
        if (constInfo.cmpRatio == 1) {
            return Max(actualSeqLensK - actualSeqLensQ + s1Idx + 1, 0);
        }
        const int64_t cmpRatio = constInfo.cmpRatio;
        return Max(((actualSeqLensK * cmpRatio + cmpResidualK) - actualSeqLensQ + s1Idx + 1) / cmpRatio, 0);
    } else if (constInfo.sparseMode == SLISparseMode::DefaultMask) {
        return actualSeqLensK;
    } else {
        return 0;
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::CopyInWeight(SLIGradRunInfo& runInfo)
{
    LocalTensor<float> weightInUb = weightInQue.template AllocTensor<float>();
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = runInfo.nIndexSize * sizeof(float);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPadExtParams<float> padParams;
    DataCopyPad(weightInUb, weightGm[runInfo.weightOffset], dataCopyParams, padParams);
    this->weightInQue.template EnQue(weightInUb);
    this->weightInQue.template DeQue<float>();
    this->weightInQue.template FreeTensor(weightInUb);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::ProcessVector1(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& bmm1ResBuf, SLIGradRunInfo& runInfo,
    SLIGradKRunInfo& kRunInfo)
{
    if (kRunInfo.s2SingleIdx == 0) {
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_MM2_TO_V1_FLAG[kRunInfo.kTaskIdMod2]);
    }
    LocalTensor<float> weightInUb = weightInQue.template AllocTensor<float>();
    auto reduceSumTensor = this->reduceSumOutQue.template AllocTensor<T>();

    LocalTensor<T> mmRes = bmm1ResBuf.template GetTensor<T>();
    if constexpr (MULTI_SLICE_RELU) {
        mmRes = mmRes[ReluSliceOffset<true>(runInfo, kRunInfo.kTaskId)];
    }
    if (CompensateGrad && constInfo.UsesGradientResidual()) {
        GradScores(FloatAddr(reduceSumTensor[runInfo.s2CurSize]), FloatAddr(gatherTbuf.Get<float>()[runInfo.s2CurSize]),
                   FloatAddr(mmRes[kRunInfo.s2SingleCurSize]), FloatAddr(weightInUb), runInfo.nIndexSize,
                   kRunInfo.s2RealBaseSize);
    } else if (UseFullHeadTile(kRunInfo)) {
        ReduceFullHeadTile(FloatAddr(reduceSumTensor[runInfo.s2CurSize]), FloatAddr(mmRes[kRunInfo.s2SingleCurSize]),
                           FloatAddr(weightInUb));
    } else {
        ProcessVec1Vf<T, float, Deterministic>(reduceSumTensor[runInfo.s2CurSize], mmRes[kRunInfo.s2SingleCurSize],
                                               weightInUb, runInfo.nIndexSize, constInfo.syKBaseSize,
                                               kRunInfo.s2RealBaseSize, GetPairTags(kRunInfo));
    }
    // Earlier tiles release their handoff token once V1 reads them. Their ReLU slabs remain untouched until V6.
    // When firstResidentReluTile == s2LoopTimes (large-B GeneralShape GM spill), every tile must release here:
    // V6 only returns the token for keepReluInUb tiles, so the multi-slice "kTaskId+2" rule would deadlock.
    const bool multiSliceResident = MULTI_SLICE_RELU && runInfo.firstResidentReluTile < runInfo.s2LoopTimes;
    const bool releaseSlot = Deterministic ? ((kRunInfo.kTaskId < runInfo.firstResidentReluTile) ||
                                              (MULTI_SLICE_RELU && kRunInfo.kTaskId + 2 < runInfo.s2LoopTimes)) :
                                             (multiSliceResident ? kRunInfo.kTaskId + 2 < runInfo.s2LoopTimes :
                                                                   kRunInfo.kTaskId < runInfo.firstResidentReluTile);
    if (releaseSlot && kRunInfo.s2SingleIdx >= kRunInfo.s2SingleLoopTimes - 1) {
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_MM2_TO_V1_FLAG[kRunInfo.kTaskIdMod2]);
    }
    if (kRunInfo.isS2end) {
        // The single AIV already reduced the complete GIndex dimension.  The
        // tensor stays in the queue backing storage for ProcessVector2.
        this->reduceSumOutQue.template EnQue(reduceSumTensor);
        this->reduceSumOutQue.template DeQue<T>();
    }
    if constexpr (PREFETCH_FIRST_RELU) {
        if ((!MULTI_SLICE_RELU || runInfo.firstResidentReluTile > 0) && (!CAN_USE_PREFIX || !physicalPrefix) &&
            kRunInfo.kTaskId > 0 && kRunInfo.kTaskId + 2 == runInfo.s2LoopTimes &&
            kRunInfo.s2SingleIdx + 1 == kRunInfo.s2SingleLoopTimes) {
            // The last V0 has released reluQue. The penultimate tile's FIX-to-V signal follows tile zero's GM spill.
            auto ready = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
            SetFlag<HardEvent::V_MTE2>(ready);
            WaitFlag<HardEvent::V_MTE2>(ready);
            LocalTensor<T> first = this->reluQue.template AllocTensor<T>();
            CopyReluTile(first, runInfo, 0);
            this->reluQue.template EnQue(first);
        }
    }
    this->weightInQue.template FreeTensor(weightInUb);
    this->reduceSumOutQue.template FreeTensor(reduceSumTensor);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::ProcessVector2(SLIGradRunInfo& runInfo)
{
    auto reduceSumTensor = this->reduceSumOutQue.template AllocTensor<T>();
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = runInfo.s2RealSize * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    LocalTensor<T> slotValues = reduceSumTensor;
    if constexpr (CompensateGrad) {
        if (constInfo.UsesGradientResidual()) {
            CenterGradScores(FloatAddr(reduceSumTensor), FloatAddr(gatherTbuf.Get<float>()), runInfo.s2RealSize);
        }
    }
    if constexpr (CAN_USE_PREFIX) {
        if (physicalPrefix) {
            slotValues = reluQue.template AllocTensor<T>();
            PipeBarrier<PIPE_V>();
            MapPhysicalPrefix<false>(FloatAddr(slotValues), FloatAddr(reduceSumTensor), PrefixIndices(),
                                     runInfo.kRealSize);
            PipeBarrier<PIPE_V>();
        }
    }
    if (runInfo.s2TailSize == VEC_SY_BASESIZE) {
        ProcessVec2SingleVf<T, true>(slotValues, slotValues, runInfo.s2RealSize);
    } else {
        ProcessVec2SingleVf<T, false>(slotValues, slotValues, runInfo.s2RealSize);
    }
    this->reduceSumOutQue.template EnQue(reduceSumTensor);
    this->reduceSumOutQue.template DeQue<T>();
    int64_t softmaxOutOffset = runInfo.t1Index * constInfo.kSize;
    dataCopyParams.dstStride = constInfo.kSize;
    DataCopyPad(softmaxOutGm[softmaxOutOffset], slotValues, dataCopyParams);
    if constexpr (CAN_USE_PREFIX) {
        if (physicalPrefix) {
            PipeBarrier<PIPE_V>();
            if (SUPPORTS_PEAK && runInfo.peakCorrection) {
                auto slotTarget = slotValues[PAIR_DMA_MAX_TOPK];
                MapPhysicalPrefix<false>(FloatAddr(slotTarget), FloatAddr(gatherTbuf.Get<float>()), PrefixIndices(),
                                         runInfo.kRealSize);
                PipeBarrier<PIPE_V>();
                SetPeakSlot(softmaxReduceSumBuf.Get<T>(), slotValues, slotTarget, runInfo);
            }
            MapPhysicalPrefix<true>(FloatAddr(reduceSumTensor), FloatAddr(slotValues), PrefixIndices(),
                                    runInfo.kRealSize);
            if constexpr (CompensateGrad) {
                if (constInfo.UsesGradientResidual()) {
                    auto target = slotValues[GRAD_ROW_CAPACITY];
                    DataCopyExtParams copy{1, static_cast<uint32_t>(constInfo.kSize * sizeof(T)), 0, 0, 0};
                    DataCopyPad(target, attnSoftmaxL1Gm[runInfo.t1Index * constInfo.kSize], copy,
                                DataCopyPadExtParams<T>{});
                    auto loaded = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
                    SetFlag<HardEvent::MTE2_V>(loaded);
                    WaitFlag<HardEvent::MTE2_V>(loaded);
                    GradTargetMass(FloatAddr(softmaxReduceSumBuf.Get<T>()), FloatAddr(target), constInfo.kSize);
                    MapPhysicalPrefix<true>(FloatAddr(gatherTbuf.Get<float>()), FloatAddr(target), PrefixIndices(),
                                            runInfo.kRealSize);
                }
            }
            auto sent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(sent);
            WaitFlag<HardEvent::MTE3_MTE2>(sent);
            auto used = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
            SetFlag<HardEvent::V_MTE2>(used);
            WaitFlag<HardEvent::V_MTE2>(used);
            reluQue.template FreeTensor(slotValues);
        }
    }
    this->reduceSumOutQue.template FreeTensor(reduceSumTensor);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::ProcessVector6(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_BOTH>& outputBuf, const LocalTensor<INPUT_T>& gatheredKeyL1,
    ScoreBuffers& mm2Buffers, SLIGradRunInfo& runInfo, SLIGradKRunInfo& kRunInfo)
{
    if (kRunInfo.s2SingleIdx == 0) {
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_C3_FLAG);
    }
    const bool keepReluInUb = kRunInfo.kTaskId >= runInfo.firstResidentReluTile;
    // SY advanced MM2 once per tile. Look back from its final physical slot, including after odd-length rows.
    const bool prefetched = PREFETCH_FIRST_RELU && (!MULTI_SLICE_RELU || runInfo.firstResidentReluTile > 0) &&
                            (!CAN_USE_PREFIX || !physicalPrefix) && kRunInfo.kTaskId == 0 && runInfo.s2LoopTimes > 2;
    LocalTensor<T> reluUb;
    if (keepReluInUb) {
        reluUb = PreviousTile<T>(
            mm2Buffers,
            runInfo.s2LoopTimes - 1 - kRunInfo.kTaskId)[ReluSliceOffset<MULTI_SLICE_RELU>(runInfo, kRunInfo.kTaskId)];
    } else if (prefetched) {
        reluUb = this->reluQue.template DeQue<T>();
    } else {
        reluUb = this->reluQue.template AllocTensor<T>();
    }
    auto reluGradUb = this->reluGradQue.template AllocTensor<INPUT_T>();
    constexpr bool compactTail = GeneralShape || Deterministic;
    const bool useResidual = CompensateGrad && constInfo.UsesGradientResidual();
    const bool wideCompensated = useResidual && static_cast<uint32_t>(runInfo.nIndexSize) > GRAD_PLANE_HEADS;
    if constexpr ((Layout_Q != SLILayout::BSND && !SHORT_CAUSAL_PREFIX) || Deterministic) {
        // The VF writes 64 lanes per register and zeros inactive tail lanes. Clear only active NZ key blocks.
        if (wideCompensated) {
            if (kRunInfo.s2RealBaseSize < 64U) {
                const uint32_t clearKeys0 =
                    CeilDiv<uint32_t>(kRunInfo.kProcessSize, BLOCK_SINGLE_LEN) * BLOCK_SINGLE_LEN;
                Duplicate(reluGradUb, static_cast<INPUT_T>(0), runInfo.nIndexSize * clearKeys0);
                Duplicate(reluGradUb[runInfo.nIndexSize * 64], static_cast<INPUT_T>(0),
                          runInfo.nIndexSize * clearKeys0);
            }
        } else if (kRunInfo.s2RealBaseSize < VEC_P_BASESIZE) {
            const uint32_t clearKeys =
                compactTail ? CeilDiv<uint32_t>(kRunInfo.kProcessSize, BLOCK_SINGLE_LEN) * BLOCK_SINGLE_LEN :
                              VEC_P_BASESIZE;
            if constexpr (Deterministic) {
                const uint32_t writtenKeys =
                    kRunInfo.s2RealBaseSize > 0 ?
                        CeilDiv<uint32_t>(kRunInfo.s2RealBaseSize, BLOCK_SINGLE_LEN) * BLOCK_SINGLE_LEN :
                        0U;
                if (clearKeys > writtenKeys || useResidual) {
                    Duplicate(reluGradUb, static_cast<INPUT_T>(0), runInfo.nIndexSize * clearKeys);
                    if constexpr (CompensateGrad) {
                        if (useResidual) {
                            Duplicate(reluGradUb[runInfo.nIndexSize * VEC_P_BASESIZE], static_cast<INPUT_T>(0),
                                      runInfo.nIndexSize * clearKeys);
                        }
                    }
                }
            } else {
                Duplicate(reluGradUb, static_cast<INPUT_T>(0), runInfo.nIndexSize * clearKeys);
                if constexpr (CompensateGrad) {
                    if (useResidual) {
                        Duplicate(reluGradUb[runInfo.nIndexSize * VEC_P_BASESIZE], static_cast<INPUT_T>(0),
                                  runInfo.nIndexSize * clearKeys);
                    }
                }
            }
        }
    }
    LocalTensor<T> weightInUb = weightInQue.template AllocTensor<T>();
    auto reduceSumTensor = this->reduceSumOutQue.template AllocTensor<T>();
    auto dwTensor = this->dwQue.template AllocTensor<T>();
    LocalTensor<T> dwLowTensor;
    __ubuf__ float* dwLowPtr = nullptr;
    if constexpr (CompensateGrad) {
        if (wideCompensated) {
            dwLowTensor = this->dwOutQue.template AllocTensor<T>();
            dwLowPtr = FloatAddr(dwLowTensor);
        }
    }
    // The first V6 tile produces this row sum and all later tiles read it.
    auto softmaxReduceSumTensor = this->softmaxReduceSumBuf.template Get<T>();
    LocalTensor<T> softmaxTensor = gatherTbuf.Get<T>();
    if (kRunInfo.kTaskId == 0) {
        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        if (!UseShortBsndPairs() && (!CAN_USE_PREFIX || !physicalPrefix)) {
            CopyInTarget(runInfo);
        }
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        if (!CAN_USE_PREFIX || !physicalPrefix) {
            if (useResidual) {
                GradTargetMass(FloatAddr(softmaxReduceSumTensor), FloatAddr(softmaxTensor), constInfo.kSize);
            } else {
                ReduceSumVf(softmaxReduceSumTensor, softmaxTensor, constInfo.kSize);
            }
        }
        if constexpr (SUPPORTS_PEAK) {
            if (runInfo.peakCorrection && !physicalPrefix) {
                SetPeakSlot(softmaxReduceSumTensor, reduceSumTensor, softmaxTensor, runInfo);
            }
        }
    }
    if (!keepReluInUb && !prefetched) {
        CopyReluTile(reluUb, runInfo, runInfo.s2CurSize);
        this->reluQue.template EnQue(reluUb);
        this->reluQue.template DeQue<T>();
    }

    int32_t peakLane = -1;
    if constexpr (SUPPORTS_PEAK) {
        if (runInfo.peakCorrection && peakKey >= 0) {
            int32_t lane = peakPhysicalSlot - runInfo.s2CurSize;
            if (static_cast<uint32_t>(lane) < kRunInfo.s2RealBaseSize) {
                peakLane = lane;
                auto residual = gatherTbuf.Get<float>()[PEAK_RESIDUAL_OFFSET];
                SavePeakGradient(reinterpret_cast<__ubuf__ float*>(residual.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ float*>(weightInUb.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ float*>(reluUb.GetPhyAddr()) + lane,
                                 reinterpret_cast<__ubuf__ float*>(reduceSumTensor.GetPhyAddr()) + peakSlot,
                                 reinterpret_cast<__ubuf__ float*>(softmaxTensor.GetPhyAddr()) + peakSlot,
                                 reinterpret_cast<__ubuf__ float*>(softmaxReduceSumTensor.GetPhyAddr()),
                                 runInfo.nIndexSize);
            }
        }
    }
    if (wideCompensated) {
        const uint32_t half0Keys = Min<uint32_t>(kRunInfo.s2RealBaseSize, 64U);
        if (half0Keys == 64U) {
            ProcessVec6Vf<T, INPUT_T, true, false, true>(
                reluGradUb, dwTensor, softmaxTensor[runInfo.s2CurSize], softmaxReduceSumTensor, weightInUb,
                reduceSumTensor[runInfo.s2CurSize], reluUb, 64U, runInfo.nIndexSize, VEC_P_BASESIZE, nullptr, -1,
                dwLowPtr, 64U);
        } else {
            ProcessVec6Vf<T, INPUT_T, false, false, true>(
                reluGradUb, dwTensor, softmaxTensor[runInfo.s2CurSize], softmaxReduceSumTensor, weightInUb,
                reduceSumTensor[runInfo.s2CurSize], reluUb, half0Keys, runInfo.nIndexSize, VEC_P_BASESIZE, nullptr, -1,
                dwLowPtr, 64U);
        }
    } else if (useResidual) {
        if (kRunInfo.isAlign64) {
            ProcessVec6Vf<T, INPUT_T, true, false, true>(reluGradUb, dwTensor, softmaxTensor[runInfo.s2CurSize],
                                                         softmaxReduceSumTensor, weightInUb,
                                                         reduceSumTensor[runInfo.s2CurSize], reluUb,
                                                         kRunInfo.s2RealBaseSize, runInfo.nIndexSize, VEC_P_BASESIZE);
        } else {
            ProcessVec6Vf<T, INPUT_T, false, false, true>(reluGradUb, dwTensor, softmaxTensor[runInfo.s2CurSize],
                                                          softmaxReduceSumTensor, weightInUb,
                                                          reduceSumTensor[runInfo.s2CurSize], reluUb,
                                                          kRunInfo.s2RealBaseSize, runInfo.nIndexSize, VEC_P_BASESIZE);
        }
    } else if (kRunInfo.isAlign64) {
        ProcessVec6Vf<T, INPUT_T, true, SUPPORTS_PEAK>(
            reluGradUb[kRunInfo.s2SingleCurSize * runInfo.nIndexSize], dwTensor, softmaxTensor[runInfo.s2CurSize],
            softmaxReduceSumTensor, weightInUb, reduceSumTensor[runInfo.s2CurSize], reluUb, kRunInfo.s2RealBaseSize,
            runInfo.nIndexSize, VEC_P_BASESIZE, GetPairTags(kRunInfo), peakLane);
    } else {
        ProcessVec6Vf<T, INPUT_T, false, SUPPORTS_PEAK, false, Deterministic>(
            reluGradUb[kRunInfo.s2SingleCurSize * runInfo.nIndexSize], dwTensor, softmaxTensor[runInfo.s2CurSize],
            softmaxReduceSumTensor, weightInUb, reduceSumTensor[runInfo.s2CurSize], reluUb, kRunInfo.s2RealBaseSize,
            runInfo.nIndexSize, VEC_P_BASESIZE, nullptr, peakLane);
    }
    if constexpr (SUPPORTS_PEAK) {
        if (runInfo.peakCorrection && kRunInfo.isS2end) {
            const uint32_t rows = kRunInfo.s2RealBaseSize;
            if (peakKey >= 0) {
                auto residual = gatherTbuf.Get<float>()[PEAK_RESIDUAL_OFFSET];
                uint32_t offset =
                    rows / BLOCK_SINGLE_LEN * runInfo.nIndexSize * BLOCK_SINGLE_LEN + rows % BLOCK_SINGLE_LEN;
                PipeBarrier<PIPE_V>();
                WritePeakGradient(reinterpret_cast<__ubuf__ bfloat16_t*>(reluGradUb.GetPhyAddr()) + offset,
                                  reinterpret_cast<__ubuf__ float*>(residual.GetPhyAddr()), runInfo.nIndexSize);
            }
            CopyPeakKey(gatheredKeyL1, runInfo, rows);
        }
    }
    if (kRunInfo.s2SingleIdx >= kRunInfo.s2SingleLoopTimes - 1) {
        this->reluGradQue.template EnQue(reluGradUb);
        this->reluGradQue.template DeQue<INPUT_T>();
        LocalTensor<INPUT_T> mm3AL1Tensor = outputBuf.GetTensor<INPUT_T>();
        uint32_t gRealSizeAlignTo16 = (constInfo.gSizeQueryIndex + 15) / 16 * 16;
        uint16_t keyBlocks = constInfo.pKBaseSize / BLOCK_SINGLE_LEN;
        if constexpr (((Layout_Q == SLILayout::BSND || SHORT_CAUSAL_PREFIX) && !Deterministic) || compactTail) {
            // The VF writes 64 lanes per register, zeroing inactive lanes in the final NZ block.
            keyBlocks = CeilDiv<uint32_t>(kRunInfo.kProcessSize, BLOCK_SINGLE_LEN);
        }
        const uint16_t headBlocks = static_cast<uint16_t>(runInfo.nIndexSize);
        const uint16_t dstGapBlocks = static_cast<uint16_t>(gRealSizeAlignTo16 - runInfo.nIndexSize);
        if (wideCompensated) {
            const uint16_t half0Blocks = Min<uint16_t>(keyBlocks, 4U);
            DataCopy(mm3AL1Tensor[0], reluGradUb, {half0Blocks, headBlocks, 0, dstGapBlocks});
            DataCopy(mm3AL1Tensor[constInfo.GradientPlaneOffset()], reluGradUb[runInfo.nIndexSize * 64],
                     {half0Blocks, headBlocks, 0, dstGapBlocks});
            if (kRunInfo.s2RealBaseSize > 64U) {
                GradWait<HardEvent::MTE3_V>();
                const uint32_t half1Keys = kRunInfo.s2RealBaseSize - 64U;
                const uint16_t half1Blocks = keyBlocks - 4U;
                if (half1Keys < 64U) {
                    const uint32_t clearKeys1 = static_cast<uint32_t>(half1Blocks) * BLOCK_SINGLE_LEN;
                    Duplicate(reluGradUb, static_cast<INPUT_T>(0), runInfo.nIndexSize * clearKeys1);
                    Duplicate(reluGradUb[runInfo.nIndexSize * 64], static_cast<INPUT_T>(0),
                              runInfo.nIndexSize * clearKeys1);
                }
                if (half1Keys == 64U) {
                    ProcessVec6Vf<T, INPUT_T, true, false, true>(
                        reluGradUb, dwTensor, softmaxTensor[runInfo.s2CurSize + 64], softmaxReduceSumTensor, weightInUb,
                        reduceSumTensor[runInfo.s2CurSize + 64], reluUb[64], 64U, runInfo.nIndexSize, VEC_P_BASESIZE,
                        nullptr, -1, dwLowPtr, 64U);
                } else {
                    ProcessVec6Vf<T, INPUT_T, false, false, true>(
                        reluGradUb, dwTensor, softmaxTensor[runInfo.s2CurSize + 64], softmaxReduceSumTensor, weightInUb,
                        reduceSumTensor[runInfo.s2CurSize + 64], reluUb[64], half1Keys, runInfo.nIndexSize,
                        VEC_P_BASESIZE, nullptr, -1, dwLowPtr, 64U);
                }
                GradWait<HardEvent::V_MTE3>();
                const uint32_t l1HalfOffset = 4U * gRealSizeAlignTo16 * BLOCK_SINGLE_LEN;
                DataCopy(mm3AL1Tensor[l1HalfOffset], reluGradUb, {half1Blocks, headBlocks, 0, dstGapBlocks});
                DataCopy(mm3AL1Tensor[constInfo.GradientPlaneOffset() + l1HalfOffset],
                         reluGradUb[runInfo.nIndexSize * 64], {half1Blocks, headBlocks, 0, dstGapBlocks});
            }
        } else {
            DataCopy(mm3AL1Tensor[0], reluGradUb, {keyBlocks, headBlocks, 0, dstGapBlocks});
            if constexpr (CompensateGrad) {
                if (useResidual) {
                    DataCopy(mm3AL1Tensor[constInfo.GradientPlaneOffset()],
                             reluGradUb[runInfo.nIndexSize * VEC_P_BASESIZE], {keyBlocks, headBlocks, 0, dstGapBlocks});
                }
            }
        }
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(SYNC_V6_TO_C3_FLAG);
    }
    if (kRunInfo.isS2end) {
        this->dwQue.template EnQue(dwTensor);
        this->dwQue.template DeQue<T>();
        LocalTensor<T> dwOutTensor = wideCompensated ? dwLowTensor : dwOutQue.template AllocTensor<T>();
        CastDupVf<T, T>(dwOutTensor, dwTensor, runInfo.nIndexSize);
        if constexpr (CompensateGrad) {
            if (useResidual && !wideCompensated) {
                Duplicate(dwTensor[64], 0.0f, 64);
            }
        }
        this->dwOutQue.template EnQue(dwOutTensor);
        this->dwOutQue.template DeQue<T>();
        DataCopyExtParams dataCopyParams1;
        dataCopyParams1.blockCount = 1;
        dataCopyParams1.blockLen = runInfo.nIndexSize * sizeof(T);
        dataCopyParams1.srcStride = 0;
        dataCopyParams1.dstStride = 0;
        DataCopyPad(dWeightGm[runInfo.weightOffset], dwOutTensor, dataCopyParams1);
        if constexpr (CompensateGrad) {
            if (wideCompensated) {
                GradWait<HardEvent::MTE3_V>();
                Duplicate(dwOutTensor, 0.0f, ARCH92_MAX_HEADS);
            }
        }
        this->dwOutQue.template FreeTensor(dwOutTensor);
    } else if constexpr (CompensateGrad) {
        if (wideCompensated) {
            this->dwOutQue.template FreeTensor(dwLowTensor);
        }
    }
    this->reluGradQue.template FreeTensor(reluGradUb);
    if (keepReluInUb) {
        if ((!MULTI_SLICE_RELU || kRunInfo.kTaskId + 2 >= runInfo.s2LoopTimes) &&
            kRunInfo.s2SingleIdx == kRunInfo.s2SingleLoopTimes - 1) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_V>(SYNC_MM2_TO_V1_FLAG[kRunInfo.kTaskIdMod2]);
        }
    } else {
        this->reluQue.template FreeTensor(reluUb);
    }
    this->weightInQue.template FreeTensor(weightInUb);
    this->dwQue.template FreeTensor(dwTensor);
    this->reduceSumOutQue.template FreeTensor(reduceSumTensor);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::ProcessVector7(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& bmm3ResBuf, SLIGradRunInfo& runInfo,
    SLIGradKRunInfo& kRunInfo)
{
    if (UseRowIndexCache()) {
        ScatterTile<true>(bmm3ResBuf, runInfo, kRunInfo);
    } else {
        ScatterTile<false>(bmm3ResBuf, runInfo, kRunInfo);
    }
}

TEMPLATES_DEF_NO_DEFAULT
template <bool Cached, bool PairDescriptors>
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::ScatterTile(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& bmm3ResBuf, SLIGradRunInfo& runInfo,
    SLIGradKRunInfo& kRunInfo)
{
    const uint8_t mm3Flag = SYNC_C3_TO_V7_FLAG[SharedShortKeys ? mm3Slot : kRunInfo.kTaskIdMod2];
    if constexpr (SharedShortKeys) {
        mm3Slot ^= 1U;
    }
    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(mm3Flag);
    int32_t vRealKSize = kRunInfo.s2RealBaseSize;
    if (vRealKSize <= 0) {
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(mm3Flag);
        return;
    }

    LocalTensor<T> scatterAddTmpUb = bmm3ResBuf.template GetTensor<T>();
    int64_t realS2Idx1;
    int64_t realS2Idx2;
    int64_t s2GmOffset;
    SetAtomicAdd<T>();
    if constexpr (CAN_USE_PREFIX && Cached) {
        if (physicalPrefix) {
            constexpr uint32_t dim = SLIGradConstInfo::dSizeQueryIndex;
            int64_t offset = (runInfo.accumS2Idx + kRunInfo.s2Idx * runInfo.s2BaseSize) * dim;
            if constexpr (CACHE_PAIR_TILE && PairDescriptors) {
                if (UseTndPairDma()) {
                    offset = gatherIndexTbuf.Get<int64_t>().GetValue(PAIR_DMA_MAX_TOPK / 2 + kRunInfo.s2Idx);
                }
            }
            DataCopy(scatterAddResGm[offset], scatterAddTmpUb, vRealKSize * dim);
            if (runInfo.peakCorrection && kRunInfo.isS2end && peakKey >= 0) {
                DataCopy(scatterAddResGm[(runInfo.accumS2Idx + peakKey) * dim], scatterAddTmpUb[vRealKSize * dim], dim);
            }
            SetAtomicNone();
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(mm3Flag);
            return;
        }
    }
    constexpr int32_t topKSplitSize = 2;
    int32_t topKTailSize = (vRealKSize % topKSplitSize == 0) ? topKSplitSize : (vRealKSize % topKSplitSize);
    int32_t topKProcessSize = topKSplitSize;
    int32_t topKLoopTimes = CeilDiv(vRealKSize, topKSplitSize);
    constexpr bool cachedTnd =
        Cached && PairDescriptors && Layout_Q == SLILayout::TND && SparseMode == SLISparseMode::DefaultMask;
    constexpr uint32_t dim = SLIGradConstInfo::dSizeQueryIndex;
    constexpr uint16_t rowBlocks = dim * sizeof(T) / SLIGradConstInfo::BUFFER_SIZE_BYTE_32;
    const int64_t limit = runInfo.s2SparseLen;
    auto keys = scatterAddResGm[runInfo.accumS2Idx * dim];
    const bool compactPairs =
        cachedTnd && constInfo.kSize > PAIR_DMA_MAX_TOPK && vRealKSize == VEC_SY_BASESIZE && limit > 1 &&
        reinterpret_cast<uint64_t>(keys.GetPhyAddr()) % SLIGradConstInfo::BUFFER_SIZE_BYTE_32 == 0;
    LocalTensor<int32_t> indices;
    if constexpr (Cached) {
        if constexpr (PairDescriptors) {
            if (TryCopyKeyPairs<true>(kRunInfo, scatterAddTmpUb,
                                      scatterAddResGm[runInfo.accumS2Idx * SLIGradConstInfo::dSizeQueryIndex])) {
                SetAtomicNone();
                CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(mm3Flag);
                return;
            }
        }
        indices = gatherIndexTbuf.Get<int32_t>()[kRunInfo.s2Idx * runInfo.s2BaseSize];
    }
    for (int32_t topKIdx = 0; topKIdx < topKLoopTimes; ++topKIdx) {
        if (topKIdx >= topKLoopTimes - 1) {
            topKProcessSize = topKTailSize;
        }
        s2GmOffset = topKIdx * topKSplitSize;
        if constexpr (Cached) {
            realS2Idx1 = indices.GetValue(s2GmOffset);
            realS2Idx2 = topKProcessSize == topKSplitSize ? indices.GetValue(s2GmOffset + 1) : -1;
            if (PairDescriptors && vRealKSize == VEC_SY_BASESIZE && realS2Idx1 < -1) {
                int64_t high = ~realS2Idx1;
                realS2Idx1 = realS2Idx2;
                realS2Idx2 = high;
            }
        } else {
            GetRealS2Idx(s2GmOffset, realS2Idx1, runInfo, kRunInfo);
            GetRealS2Idx(s2GmOffset + 1, realS2Idx2, runInfo, kRunInfo);
            if (topKProcessSize % topKSplitSize != 0) {
                realS2Idx2 = -1;
            }
        }

        int64_t s2IdLimit = runInfo.s2SparseLen;
        if constexpr (cachedTnd) {
            // A full tile stores descending pairs in DMA order. Keep duplicates and the boundary on the scalar path.
            const uint64_t skipped = static_cast<uint64_t>(realS2Idx2 - realS2Idx1 - 1);
            if (compactPairs && realS2Idx1 >= 0 && realS2Idx2 < limit - 1 && skipped <= UINT16_MAX / rowBlocks) {
                DataCopy(keys[realS2Idx1 * dim], scatterAddTmpUb[s2GmOffset * dim],
                         DataCopyParams{2, rowBlocks, 0, static_cast<uint16_t>(skipped * rowBlocks)});
                continue;
            }
        }
        int64_t keyOffset1 = GetKeyGmOffset(realS2Idx1, runInfo, s2IdLimit);
        int64_t keyOffset2 = GetKeyGmOffset(realS2Idx2, runInfo, s2IdLimit);
        if (unlikely(keyOffset1 < 0 && keyOffset2 < 0)) {
            if (realS2Idx1 < 0) {
                break;
            }
            continue;
        }

        int64_t keySrcStride = 0;
        keySrcStride = ((keyOffset1 > keyOffset2 ? (keyOffset1 - keyOffset2) : (keyOffset2 - keyOffset1)) -
                        constInfo.sparseBlockSize) *
                       constInfo.dSizeQueryIndex * sizeof(T);

        bool strideInvalid = (keySrcStride >= INT32_MAX) || (keySrcStride < 0);
        bool copyOutOfRange = (realS2Idx1 + constInfo.sparseBlockSize >= s2IdLimit ||
                               realS2Idx2 + constInfo.sparseBlockSize >= s2IdLimit);
        bool key1LessThankey2 = (realS2Idx1 > realS2Idx2);

        int64_t ub1Offset = topKIdx * topKSplitSize * constInfo.dSizeQueryIndex;
        int64_t ub2Offset = ub1Offset + constInfo.dSizeQueryIndex;
        if (strideInvalid || copyOutOfRange || key1LessThankey2) {
            // stride溢出、stride为负数、s2超长、topK降序等场景，还原成2条搬运指令
            if (keyOffset1 >= 0) {
                LocalTensor<T> srcTmpUb1 = scatterAddTmpUb[ub1Offset].template ReinterpretCast<T>();
                DataCopy(scatterAddResGm[keyOffset1 * constInfo.dSizeQueryIndex], srcTmpUb1, constInfo.dSizeQueryIndex);
            }
            if (keyOffset2 >= 0) {
                LocalTensor<T> srcTmpUb2 = scatterAddTmpUb[ub2Offset].template ReinterpretCast<T>();
                DataCopy(scatterAddResGm[keyOffset2 * constInfo.dSizeQueryIndex], srcTmpUb2, constInfo.dSizeQueryIndex);
            }
        } else {
            DataCopyExtParams dataCopyParams;
            dataCopyParams.blockLen = constInfo.dSizeQueryIndex * sizeof(T);
            dataCopyParams.srcStride = 0;
            dataCopyParams.blockCount = (keyOffset1 >= 0) + (keyOffset2 >= 0);
            dataCopyParams.dstStride = keySrcStride;
            int64_t keyStartOffset = (keyOffset1 >= 0) ? keyOffset1 : keyOffset2;
            int64_t ubStartOffset = (keyOffset1 >= 0) ? ub1Offset : ub2Offset;
            LocalTensor<T> srcTmpUb = scatterAddTmpUb.template ReinterpretCast<T>();
            DataCopyPad(scatterAddResGm[keyStartOffset * constInfo.dSizeQueryIndex], srcTmpUb[ubStartOffset],
                        dataCopyParams);
        }
    }
    if constexpr (SUPPORTS_PEAK && Cached) {
        if (runInfo.peakCorrection && kRunInfo.isS2end && peakKey >= 0) {
            constexpr uint32_t dim = SLIGradConstInfo::dSizeQueryIndex;
            DataCopy(scatterAddResGm[(runInfo.accumS2Idx + peakKey) * dim], scatterAddTmpUb[vRealKSize * dim], dim);
        }
    }
    SetAtomicNone();
    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE3>(mm3Flag);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline bool SligBlockVec<TEMPLATE_ARGS>::TryScatterSingleKeyWave(
    SLIGradRunInfo& runInfo, DeterBatchCursor& cursor, int32_t coreNum,
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& tmpBuf, const LocalTensor<int32_t>& idxScratch,
    const __ubuf__ int32_t* deterPrefixFlags)
{
    if (coreNum <= 0 || coreNum > static_cast<int32_t>(optiling::MAX_CORE_NUM_REGBASE)) {
        return false;
    }
    const int64_t firstUsed = static_cast<int64_t>(runInfo.taskId) * coreNum;
    const int32_t waveCount = static_cast<int32_t>(
        Min<int64_t>(coreNum, Max<int64_t>(static_cast<int64_t>(constInfo.totalNum) - firstUsed, 0)));
    if (waveCount <= 0) {
        return true;
    }
    DeterBatchCursor savedCursor = cursor;
    int32_t waveKStart[optiling::MAX_CORE_NUM_REGBASE];
    int32_t waveLimit[optiling::MAX_CORE_NUM_REGBASE];
    int32_t waveQPhys[optiling::MAX_CORE_NUM_REGBASE];
    int32_t maxKReal = 0;
    int32_t firstActive = -1;
    int32_t lastActive = -1;
    int64_t bIdx = 0;
    int64_t s1Idx = 0;
    int64_t accumS1Len = 0;
    int64_t accumS2Len = 0;
    int32_t actualSeqLensQ = 0;
    int32_t actualSeqLensK = 0;
    if constexpr (Layout_Q == SLILayout::BSND && !HasSequsedQ) {
        bIdx = firstUsed / constInfo.s1Size;
        s1Idx = firstUsed % constInfo.s1Size;
        actualSeqLensQ = static_cast<int32_t>(constInfo.s1Size);
    }
    const bool rightDown = constInfo.sparseMode == SLISparseMode::RightDown;
    const bool defaultMask = constInfo.sparseMode == SLISparseMode::DefaultMask;
    const int64_t ratio = static_cast<int64_t>(constInfo.cmpRatio);
    int64_t prevVisBatch = -1;
    int64_t prevVisS1 = -2;
    int32_t prevVisQ = -1;
    int32_t prevVisK = -1;
    int64_t visNum = 0;
    int32_t visQuot = 0;
    int64_t visRem = 0;
    for (int32_t idx = 0; idx < waveCount; ++idx) {
        if constexpr (Layout_Q == SLILayout::BSND && !HasSequsedQ) {
            if (idx > 0 && ++s1Idx == constInfo.s1Size) {
                s1Idx = 0;
                ++bIdx;
            }
            accumS1Len = bIdx * constInfo.s1Size;
            accumS2Len = bIdx * constInfo.s2Size;
            if (bIdx != cursor.batchIdx) {
                cursor.batchIdx = bIdx;
                cursor.tndQCap = static_cast<int32_t>(constInfo.s1Size);
                const int32_t physKSize = static_cast<int32_t>(constInfo.s2Size);
                if constexpr (HasSequsedK) {
                    cursor.tndKSize =
                        Max<int32_t>(0, Min<int32_t>(((__gm__ int32_t*)usedSeqKvlenAddr)[bIdx], physKSize));
                } else {
                    cursor.tndKSize = physKSize;
                }
                if constexpr (HasCmpResidualK) {
                    if (rightDown && constInfo.cmpRatio != 1) {
                        cursor.cmpResidualK = ((__gm__ int32_t*)cmpResidualKAddr)[bIdx];
                    }
                }
            }
            actualSeqLensK = cursor.tndKSize;
        } else if (!GetBS1Index(firstUsed + idx, cursor, bIdx, s1Idx, accumS1Len, accumS2Len, actualSeqLensQ,
                                actualSeqLensK)) {
            waveLimit[idx] = 0;
            continue;
        }
        int32_t sparseLen = defaultMask ? actualSeqLensK : 0;
        if (rightDown) {
            if (bIdx == prevVisBatch && s1Idx == prevVisS1 + 1 && actualSeqLensQ == prevVisQ &&
                actualSeqLensK == prevVisK) {
                if (++visNum > 0) {
                    if (visNum == 1) {
                        visQuot = (ratio == 1) ? 1 : 0;
                        visRem = (ratio == 1) ? 0 : 1;
                    } else if (++visRem == ratio) {
                        visRem = 0;
                        ++visQuot;
                    }
                }
            } else {
                visNum = static_cast<int64_t>(actualSeqLensK) * ratio + (ratio == 1 ? 0 : cursor.cmpResidualK) -
                         actualSeqLensQ + s1Idx + 1;
                visQuot =
                    visNum > 0 ? (ratio == 1 ? static_cast<int32_t>(visNum) : static_cast<int32_t>(visNum / ratio)) : 0;
                visRem = (visNum > 0 && ratio != 1) ? (visNum % ratio) : 0;
            }
            prevVisBatch = bIdx;
            prevVisS1 = s1Idx;
            prevVisQ = actualSeqLensQ;
            prevVisK = actualSeqLensK;
            sparseLen = visQuot;
        }
        const int32_t lim = Min(actualSeqLensK, sparseLen);
        const int32_t kr = Min(static_cast<int32_t>(constInfo.kSize), Max<int32_t>(lim, 0));
        if (kr > coreNum) {
            cursor = savedCursor;
            return false;
        }
        maxKReal = Max(maxKReal, kr);
        if (static_cast<int32_t>(constInfo.aicIdx) < kr) {
            waveKStart[idx] = static_cast<int32_t>(accumS2Len);
            waveLimit[idx] = lim;
            waveQPhys[idx] = static_cast<int32_t>(accumS1Len + s1Idx);
            if (firstActive < 0) {
                firstActive = idx;
            }
            lastActive = idx;
        } else {
            waveLimit[idx] = 0;
        }
    }
    if (maxKReal == 0) {
        CrossCoreWaitFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
        CrossCoreSetFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
        return true;
    }
    const int32_t planes = static_cast<int32_t>(constInfo.deterScatterPlanes);
    if (lastActive < 0) {
        const int32_t groups = CeilDiv<int32_t>(waveCount, planes);
        for (int32_t g = 0; g < groups; ++g) {
            CrossCoreWaitFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
            CrossCoreSetFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
        }
        return true;
    }
    constexpr uint32_t dim = SLIGradConstInfo::dSizeQueryIndex;
    constexpr uint16_t rowBlocks = dim * sizeof(T) / SLIGradConstInfo::BUFFER_SIZE_BYTE_32;
    const uint32_t activeSpan = static_cast<uint32_t>(lastActive - firstActive + 1);
    auto gradUb = tmpBuf.template GetTensor<T>();
    const int64_t mm3Base =
        ((static_cast<int64_t>(firstActive) * 2 + runInfo.taskIdMod2) * constInfo.kSize + constInfo.aicIdx) * dim;
    const uint64_t skipBlocks = static_cast<uint64_t>(2 * constInfo.kSize - 1) * rowBlocks;
    bool contiguousUnproven = deterPrefixFlags == nullptr && activeSpan > 1 &&
                              static_cast<uint64_t>(constInfo.kSize - 1) * sizeof(int32_t) <= UINT32_MAX;
    for (int32_t idx = firstActive; contiguousUnproven && idx <= lastActive; ++idx) {
        if (waveLimit[idx] > 0 && waveQPhys[idx] != waveQPhys[firstActive] + (idx - firstActive)) {
            contiguousUnproven = false;
        }
    }
    GradWait<HardEvent::S_MTE2>();
    bool anyUnproven = false;
    if (contiguousUnproven) {
        DataCopyExtParams idCopy{static_cast<uint16_t>(activeSpan), sizeof(int32_t),
                                 static_cast<uint32_t>((constInfo.kSize - 1) * sizeof(int32_t)), 0, 0};
        DataCopyPad(idxScratch[firstActive * 8],
                    topKGm[static_cast<int64_t>(waveQPhys[firstActive]) * constInfo.kSize + constInfo.aicIdx], idCopy,
                    DataCopyPadExtParams<int32_t>{});
        anyUnproven = true;
    } else {
        for (int32_t idx = firstActive; idx <= lastActive; ++idx) {
            if (waveLimit[idx] > 0 && !(deterPrefixFlags != nullptr && deterPrefixFlags[idx * 8] != 0)) {
                DataCopyExtParams idCopy{1, sizeof(int32_t), 0, 0, 0};
                DataCopyPad(idxScratch[idx * 8],
                            topKGm[static_cast<int64_t>(waveQPhys[idx]) * constInfo.kSize + constInfo.aicIdx], idCopy,
                            DataCopyPadExtParams<int32_t>{});
                anyUnproven = true;
            }
        }
    }
    auto idxReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    if (anyUnproven) {
        SetFlag<HardEvent::MTE2_S>(idxReady);
    }
    if (skipBlocks <= UINT16_MAX) {
        DataCopy(gradUb, mm3DeterResGm[mm3Base],
                 DataCopyParams{static_cast<uint16_t>(activeSpan), rowBlocks, static_cast<uint16_t>(skipBlocks), 0});
    } else {
        DataCopyExtParams copyGrad{static_cast<uint16_t>(activeSpan), dim * static_cast<uint32_t>(sizeof(T)),
                                   static_cast<uint32_t>((2 * constInfo.kSize - 1) * dim * sizeof(T)), 0, 0};
        DataCopyPad(gradUb, mm3DeterResGm[mm3Base], copyGrad, DataCopyPadExtParams<T>{});
    }
    auto gradReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
    SetFlag<HardEvent::MTE2_MTE3>(gradReady);
    if (anyUnproven) {
        WaitFlag<HardEvent::MTE2_S>(idxReady);
    }
    WaitFlag<HardEvent::MTE2_MTE3>(gradReady);
    const auto* idsUb = reinterpret_cast<const __ubuf__ int32_t*>(idxScratch.GetPhyAddr());
    const uint64_t planeElems = constInfo.scatterPlaneElems;
    SetAtomicAdd<T>();
    for (int32_t idx = 0; idx < waveCount; ++idx) {
        const int32_t plane = idx % planes;
        if (plane == 0) {
            CrossCoreWaitFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
        }
        const int32_t lim = waveLimit[idx];
        if (lim > 0) {
            const int32_t keyId = (deterPrefixFlags != nullptr && deterPrefixFlags[idx * 8] != 0) ?
                                      static_cast<int32_t>(constInfo.aicIdx) :
                                      idsUb[idx * 8];
            if (static_cast<uint32_t>(keyId) < static_cast<uint32_t>(lim)) {
                const uint64_t dstOffset = static_cast<uint64_t>(plane) * planeElems +
                                           static_cast<uint64_t>(static_cast<int64_t>(waveKStart[idx]) + keyId) * dim;
                DataCopy(scatterAddResGm[dstOffset], gradUb[static_cast<uint32_t>(idx - firstActive) * dim], dim);
            }
        }
        if (plane == planes - 1 || idx == waveCount - 1) {
            CrossCoreSetFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
        }
    }
    auto scatterDone = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(scatterDone);
    WaitFlag<HardEvent::MTE3_MTE2>(scatterDone);
    SetAtomicNone();
    return true;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::ProcessVector7Deter(
    SLIGradRunInfo& runInfo, DeterBatchCursor& cursor, Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& tmpBuf)
{
    int32_t coreNum = GetBlockNum();
    const bool canSharePrefix = CAN_USE_PREFIX && constInfo.kSize > 64 && constInfo.kSize <= GRAD_ROW_CAPACITY &&
                                constInfo.totalCost >= 4 * static_cast<int64_t>(coreNum);
    LocalTensor<int32_t> flagScratch;
    const __ubuf__ int32_t* deterPrefixFlags = nullptr;
    auto allFlagsGm = reduceSumResGm.template ReinterpretCast<int32_t>();
    if (canSharePrefix) {
        flagScratch = this->reluGradQue.template AllocTensor<int32_t>();
        auto myFlagUb = flagScratch[2040];
        PipeBarrier<PIPE_V>();
        Duplicate(myFlagUb, physicalPrefix ? 1 : 0, 8);
        GradWait<HardEvent::V_MTE3>();
        DataCopy(allFlagsGm[(runInfo.taskIdMod2 * coreNum + constInfo.aicIdx) * 8], myFlagUb, 8);
        GradWait<HardEvent::MTE3_MTE2>();
    }

    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE2>(SYNC_C3_TO_V7_FLAG[runInfo.taskIdMod2]);
    CrossCoreSetFlag<0, PIPE_MTE2>(SYNC_C3_TO_V7_DETER_MTE2_FLAG[runInfo.taskIdMod2]);
    CrossCoreWaitFlag<0, PIPE_MTE2>(SYNC_C3_TO_V7_DETER_MTE2_FLAG[runInfo.taskIdMod2]);

    if (canSharePrefix) {
        DataCopy(flagScratch, allFlagsGm[runInfo.taskIdMod2 * coreNum * 8], coreNum * 8);
        GradWait<HardEvent::MTE2_S>();
        deterPrefixFlags = reinterpret_cast<const __ubuf__ int32_t*>(flagScratch.GetPhyAddr());
    }

    auto idxScratch = this->reluQue.template AllocTensor<int32_t>();
    CrossCoreSetFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
    const bool preferSingleKeyWave =
        constInfo.kSize <= static_cast<uint32_t>(coreNum) ||
        (Layout_Q == SLILayout::TND && constInfo.totalCost <= 4LL * static_cast<int64_t>(constInfo.bSize));
    if (preferSingleKeyWave &&
        static_cast<uint32_t>(coreNum) * SLIGradConstInfo::dSizeQueryIndex * sizeof(T) <= ARCH92_MM3_SLAB_BYTES &&
        TryScatterSingleKeyWave(runInfo, cursor, coreNum, tmpBuf, idxScratch, deterPrefixFlags)) {
        this->reluQue.template FreeTensor(idxScratch);
        if (canSharePrefix) {
            this->reluGradQue.template FreeTensor(flagScratch);
        }
        CrossCoreWaitFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
        return;
    }
    bool hasScatter = false;
    event_t eventIdArr[MODE_NUM_2];
    int64_t bIdx;
    int64_t s1Idx;
    int64_t accumS1Len = 0;
    int64_t accumS2Len = 0;
    int32_t actualSeqLensQ = 0;
    int32_t actualSeqLensK = 0;
    GlobalTensor<T> scatterAddGm[2] = {scatterAddResGm, scatterAddResGmPong};
    int64_t usedBS1Index = -1;
    int64_t usedBS1IndexEnd = constInfo.totalNum - 1;
    // Seed only on the first active source. MTE3 returns a slot after its last scatter write.
    const bool groupSources = coreNum % MODE_NUM_2 == 0 && runInfo.taskId * coreNum + coreNum <= constInfo.totalNum;
    int32_t scatterAddPingpong = 0;

    for (int32_t idx = 0; idx < coreNum; idx++) {
        if (groupSources && idx % MODE_NUM_2 == 0) {
            int32_t count =
                ScatterShortTndWave(runInfo, cursor, coreNum, tmpBuf, idx, hasScatter, eventIdArr, deterPrefixFlags);
            if (count > 0) {
                idx += count - 1;
                scatterAddPingpong = 0;
                continue;
            }
        }
        usedBS1Index = runInfo.taskId * coreNum + idx;
        if (!GetBS1Index(usedBS1Index, cursor, bIdx, s1Idx, accumS1Len, accumS2Len, actualSeqLensQ, actualSeqLensK)) {
            continue;
        }

        GetRunInfo(runInfo.taskId, bIdx, s1Idx, runInfo, accumS1Len, accumS2Len, actualSeqLensQ, actualSeqLensK,
                   cursor.cmpResidualK);
        int32_t perCoreKSize = CeilDiv<int32_t>(runInfo.kRealSize, coreNum);
        int32_t usedCoreNum = CeilDiv<int32_t>(runInfo.kRealSize, perCoreKSize);
        if (constInfo.aicIdx >= usedCoreNum) {
            if (idx % MODE_NUM_2 == 0) {
                CrossCoreWaitFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
            }
            if (idx % MODE_NUM_2 == 1 || usedBS1Index == usedBS1IndexEnd) {
                CrossCoreSetFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
            }
            continue;
        }
        int32_t tailCoreKSize = runInfo.kRealSize - (usedCoreNum - 1) * perCoreKSize;
        int32_t vRealKSize = constInfo.aicIdx == usedCoreNum - 1 ? tailCoreKSize : perCoreKSize;
        int64_t coreKOffset = constInfo.aicIdx * perCoreKSize;
        if (vRealKSize <= 0) {
            if (idx % MODE_NUM_2 == 0) {
                CrossCoreWaitFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
            }
            if (idx % MODE_NUM_2 == 1 || usedBS1Index == usedBS1IndexEnd) {
                CrossCoreSetFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
            }
            continue;
        }

        int64_t mm3GmBaseOffset = idx * constInfo.kSize * constInfo.dSizeQueryIndex * MODE_NUM_2;
        GlobalTensor<T> srcGm = mm3DeterResGm[mm3GmBaseOffset + (runInfo.taskIdMod2 * constInfo.kSize + coreKOffset) *
                                                                    constInfo.dSizeQueryIndex];
        if (!hasScatter) {
            for (int32_t slot = 0; slot < MODE_NUM_2; ++slot) {
                eventIdArr[slot] = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>());
                SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdArr[slot]);
            }
        }
        if (idx % MODE_NUM_2 == 0) {
            CrossCoreWaitFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
        }
        if (!hasScatter) {
            SetAtomicAdd<T>();
            hasScatter = true;
        }
        DeterScatterAdd(vRealKSize, srcGm, tmpBuf, coreKOffset, runInfo, scatterAddGm[idx % MODE_NUM_2], eventIdArr,
                        scatterAddPingpong, idxScratch, deterPrefixFlags != nullptr && deterPrefixFlags[idx * 8] != 0);
        if (idx % MODE_NUM_2 == 1 || usedBS1Index == usedBS1IndexEnd) {
            CrossCoreSetFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
        }
    }
    if (hasScatter) {
        FinishDeterScatter(eventIdArr);
    }
    this->reluQue.template FreeTensor(idxScratch);
    if (canSharePrefix) {
        this->reluGradQue.template FreeTensor(flagScratch);
    }
    CrossCoreWaitFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline bool SligBlockVec<TEMPLATE_ARGS>::ScatterThreeKeys(const __ubuf__ int32_t* ids,
                                                                     const LocalTensor<T>& gradients,
                                                                     const GlobalTensor<T>& output, int32_t limit)
{
    constexpr uint32_t dim = SLIGradConstInfo::dSizeQueryIndex;
    constexpr uint32_t rowBytes = dim * sizeof(T);
    const int32_t a = ids[0];
    const int32_t b = ids[1];
    const int32_t c = ids[2];
    // Validate all three addresses before issuing the writes, avoiding a scalar UB read between atomic transfers.
    if (static_cast<uint32_t>(a) >= static_cast<uint32_t>(limit) ||
        static_cast<uint32_t>(b) >= static_cast<uint32_t>(limit) ||
        static_cast<uint32_t>(c) >= static_cast<uint32_t>(limit)) {
        return false;
    }
    auto dstA = output[static_cast<int64_t>(a) * dim];
    auto dstB = output[static_cast<int64_t>(b) * dim];
    auto dstC = output[static_cast<int64_t>(c) * dim];
    if (b > a && b < limit - 1 && static_cast<int64_t>(b - a - 1) * rowBytes < INT32_MAX) {
        DataCopyExtParams pair{2, rowBytes, 0, static_cast<uint32_t>(b - a - 1) * rowBytes, 0};
        DataCopyPad(dstA, gradients, pair);
    } else {
        DataCopy(dstA, gradients, dim);
        DataCopy(dstB, gradients[dim], dim);
    }
    DataCopy(dstC, gradients[2 * dim], dim);
    return true;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline int32_t SligBlockVec<TEMPLATE_ARGS>::ScatterShortTndWave(
    SLIGradRunInfo& runInfo, DeterBatchCursor& cursor, int32_t coreNum,
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& tmpBuf, int32_t firstSource, bool& hasScatter,
    const event_t* fallbackEvents, const __ubuf__ int32_t* deterPrefixFlags)
{
    constexpr uint32_t maxRowsGroup4 = 15;
    constexpr uint32_t maxRowsGroup2 = 26;
    constexpr uint32_t dim = SLIGradConstInfo::dSizeQueryIndex;
    constexpr uint32_t rowBytes = dim * sizeof(T);
    constexpr uint32_t maxSlotElements = DETER_SOURCE_GROUP * maxRowsGroup4 * dim;
    const int64_t first = runInfo.taskId * coreNum + firstSource;
    int64_t bIdx, s1Idx, qStart, kStart;
    int32_t qSize, kSize;
    GetBS1Index(first, cursor, bIdx, s1Idx, qStart, kStart, qSize, kSize);
    const int32_t firstLen = Min(static_cast<int32_t>(constInfo.kSize),
                                 Min(kSize, GetS2SparseLen(bIdx, s1Idx, qSize, kSize, cursor.cmpResidualK)));
    // Keep all cores (full, partial tail, and zero-key idle shards) on the grouped wave path to avoid stragglers.
    const uint32_t rows = CeilDiv<int32_t>(firstLen, coreNum);
    const uint32_t offset = constInfo.aicIdx * rows;
    if (rows == 0 || rows > maxRowsGroup2) {
        return 0;
    }
    const int32_t sourceGroup =
        (rows <= maxRowsGroup4 && firstSource % DETER_SOURCE_GROUP == 0) ? DETER_SOURCE_GROUP : MODE_NUM_2;
    const int64_t batchQEnd = first + (qSize - s1Idx);
    int32_t sources = coreNum - firstSource;
    if (first + sources > batchQEnd) {
        sources = static_cast<int32_t>((batchQEnd - first) / sourceGroup * sourceGroup);
        if (sources == 0) {
            return 0;
        }
    }
    auto sameShard = [&](int32_t count) __aicore__ {
        int32_t endLen = Min(static_cast<int32_t>(constInfo.kSize),
                             Min(kSize, GetS2SparseLen(bIdx, s1Idx + count - 1, qSize, kSize, cursor.cmpResidualK)));
        return endLen <= static_cast<int32_t>(rows) * coreNum;
    };
    if (!sameShard(sources)) {
        int32_t groups = 0;
        while ((groups + 1) * sourceGroup < sources && sameShard((groups + 1) * sourceGroup)) {
            ++groups;
        }
        sources = groups * sourceGroup;
        if (sources == 0) {
            return 0;
        }
    }
    // Both paths use tmpBuf. Retire its outstanding fallback readers before the first grouped prefetch.
    if (hasScatter) {
        FinishDeterScatter(fallbackEvents);
        hasScatter = false;
    }
    const int32_t endLen =
        Min(static_cast<int32_t>(constInfo.kSize),
            Min(kSize, GetS2SparseLen(bIdx, s1Idx + sources - 1, qSize, kSize, cursor.cmpResidualK)));
    if (offset >= static_cast<uint32_t>(endLen)) {
        for (int32_t pair = 0; pair < sources; pair += MODE_NUM_2) {
            CrossCoreWaitFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
            CrossCoreSetFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
        }
        return sources;
    }
    const uint32_t myRows = Min<uint32_t>(rows, static_cast<uint32_t>(endLen) - offset);
    bool allPrefix = deterPrefixFlags != nullptr;
    for (int32_t s = 0; allPrefix && s < sources; ++s) {
        if (deterPrefixFlags[(firstSource + s) * 8] == 0) {
            allPrefix = false;
        }
    }
    const uint32_t maxIndexStride = AlignTo(rows, static_cast<uint32_t>(8));
    const uint32_t indexStride = AlignTo(myRows, static_cast<uint32_t>(8));
    constexpr uint32_t maxSlotRows = DETER_SOURCE_GROUP * maxRowsGroup4;
    constexpr uint32_t maxSlotIndexInts = 512;
    const uint32_t wideCap = (ARCH92_MM3_SLAB_BYTES >= SLIGradConstInfo::BUFFER_SIZE_BYTE_64K) ?
                                 (Min<uint32_t>(maxSlotRows / rows, maxSlotIndexInts / maxIndexStride) & ~1U) :
                                 static_cast<uint32_t>(sourceGroup);
    const int32_t fetchGroup = Min<int32_t>(sources, Max<int32_t>(sourceGroup, static_cast<int32_t>(wideCap)));
    const uint32_t slotElements = static_cast<uint32_t>(fetchGroup) * myRows * dim;
    auto gradientSlots = tmpBuf.template GetTensor<T>();
    auto indexSlots = gradientSlots.template ReinterpretCast<int32_t>()[MODE_NUM_2 * maxSlotElements];
    auto mm3 = mm3DeterResGm[((firstSource * 2 + runInfo.taskIdMod2) * constInfo.kSize + offset) * dim];
    auto topk = topKGm[(qStart + s1Idx) * constInfo.kSize + offset];
    GlobalTensor<T> outputs[2] = {scatterAddResGm[kStart * dim], scatterAddResGmPong[kStart * dim]};
    auto read = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    event_t ready[MODE_NUM_2];
    event_t done[MODE_NUM_2];
    for (uint32_t slot = 0; slot < MODE_NUM_2; ++slot) {
        ready[slot] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>());
        done[slot] = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
    }
    SetAtomicAdd<T>();
    constexpr uint16_t gradBlocks = rowBytes / SLIGradConstInfo::BUFFER_SIZE_BYTE_32;
    const uint64_t gradSkipBlocks = static_cast<uint64_t>(2 * constInfo.kSize - myRows) * gradBlocks;
    for (int32_t next = 0; next < sources + fetchGroup; next += fetchGroup) {
        uint32_t nextSlot = (next / fetchGroup) % MODE_NUM_2;
        if (next < sources) {
            if (next >= MODE_NUM_2 * fetchGroup) {
                WaitFlag<HardEvent::MTE3_MTE2>(done[nextSlot]);
            }
            uint16_t count = Min(fetchGroup, sources - next);
            if (!allPrefix) {
                DataCopyExtParams copyIds{count, static_cast<uint32_t>(myRows * sizeof(int32_t)),
                                          static_cast<uint32_t>((constInfo.kSize - myRows) * sizeof(int32_t)), 0, 0};
                // Each short index row is padded to a 32-byte block in UB.
                DataCopyPad(indexSlots[nextSlot * fetchGroup * indexStride], topk[next * constInfo.kSize], copyIds,
                            DataCopyPadExtParams<int32_t>{});
            }
            if (gradSkipBlocks <= UINT16_MAX) {
                DataCopy(gradientSlots[nextSlot * slotElements],
                         mm3[static_cast<int64_t>(next) * 2 * constInfo.kSize * dim],
                         DataCopyParams{count, static_cast<uint16_t>(myRows * gradBlocks),
                                        static_cast<uint16_t>(gradSkipBlocks), 0});
            } else {
                DataCopyExtParams copyGrad{count, myRows * rowBytes, (2 * constInfo.kSize - myRows) * rowBytes, 0, 0};
                DataCopyPad(gradientSlots[nextSlot * slotElements],
                            mm3[static_cast<int64_t>(next) * 2 * constInfo.kSize * dim], copyGrad,
                            DataCopyPadExtParams<T>{});
            }
            SetFlag<HardEvent::MTE2_MTE3>(ready[nextSlot]);
        }
        if (!allPrefix && next != 0) {
            WaitFlag<HardEvent::MTE2_S>(read);
        }
        if (!allPrefix && next < sources) {
            SetFlag<HardEvent::MTE2_S>(read);
        }
        if (next == 0) {
            continue;
        }
        // Issue the next read before scattering the preceding group. Retire its MTE3 reader before reusing a slot.
        uint32_t slot = 1 - nextSlot;
        WaitFlag<HardEvent::MTE2_MTE3>(ready[slot]);
        auto gradients = gradientSlots[slot * slotElements];
        // MTE2_S retired this index slot. MTE3 reads the disjoint gradient slot and never touches these indices.
        auto indices =
            reinterpret_cast<const __ubuf__ int32_t*>(indexSlots.GetPhyAddr()) + slot * fetchGroup * indexStride;
        int32_t base = next - fetchGroup;
        uint32_t count = Min(fetchGroup, sources - base);
        const bool rightDown = constInfo.sparseMode == SLISparseMode::RightDown;
        const bool defaultMask = constInfo.sparseMode == SLISparseMode::DefaultMask;
        const int64_t ratio = static_cast<int64_t>(constInfo.cmpRatio);
        int64_t visNum = rightDown ? (static_cast<int64_t>(kSize) * ratio + (ratio == 1 ? 0 : cursor.cmpResidualK) -
                                      qSize + s1Idx + base + 1) :
                                     0;
        int32_t visQuot = (rightDown && visNum > 0) ? static_cast<int32_t>(visNum / ratio) : 0;
        int64_t visRem = (rightDown && visNum > 0) ? (visNum % ratio) : 0;
        for (uint32_t source = 0; source < count; ++source) {
            auto output = outputs[source % MODE_NUM_2];
            if (source % MODE_NUM_2 == 0) {
                CrossCoreWaitFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
            }
            if (rightDown && source > 0 && ++visNum > 0) {
                if (visNum == 1) {
                    visQuot = static_cast<int32_t>(1 / ratio);
                    visRem = 1 % ratio;
                } else if (++visRem == ratio) {
                    visRem = 0;
                    ++visQuot;
                }
            }
            const int32_t limit = rightDown ? Min(kSize, visQuot) : (defaultMask ? kSize : 0);
            const int32_t srcLen = Min(static_cast<int32_t>(constInfo.kSize), limit);
            const uint32_t validRows = srcLen > static_cast<int32_t>(offset) ?
                                           Min<uint32_t>(myRows, static_cast<uint32_t>(srcLen) - offset) :
                                           0U;
            if (deterPrefixFlags != nullptr && deterPrefixFlags[(firstSource + base + source) * 8] != 0) {
                if (validRows > 0) {
                    DataCopy(output[static_cast<int64_t>(offset) * dim], gradients[source * myRows * dim],
                             validRows * dim);
                }
            } else {
                const bool written =
                    validRows == 3 &&
                    ScatterThreeKeys(indices + source * indexStride, gradients[source * myRows * dim], output, limit);
                for (uint32_t key = 0; !written && key < validRows; key += 2) {
                    const int32_t a = indices[source * indexStride + key];
                    const int32_t b = key + 1 < validRows ? indices[source * indexStride + key + 1] : -1;
                    auto grad = gradients[(source * myRows + key) * dim];
                    const int64_t skipped = static_cast<int64_t>(b) - a - 1;
                    if (a >= 0 && skipped >= 0 && b < limit && skipped <= UINT16_MAX / gradBlocks) {
                        DataCopy(output[static_cast<int64_t>(a) * dim], grad,
                                 DataCopyParams{2, gradBlocks, 0, static_cast<uint16_t>(skipped * gradBlocks)});
                    } else if (a >= 0 && b > a && b < limit - 1 && skipped * rowBytes < INT32_MAX) {
                        DataCopyExtParams pair{2, rowBytes, 0, static_cast<uint32_t>(skipped * rowBytes), 0};
                        DataCopyPad(output[static_cast<int64_t>(a) * dim], grad, pair);
                    } else {
                        if (static_cast<uint32_t>(a) < static_cast<uint32_t>(limit)) {
                            DataCopy(output[static_cast<int64_t>(a) * dim], grad, dim);
                        }
                        if (static_cast<uint32_t>(b) < static_cast<uint32_t>(limit)) {
                            DataCopy(output[static_cast<int64_t>(b) * dim], grad[dim], dim);
                        } else if (a < 0) {
                            break;
                        }
                    }
                }
            }
            if (source % MODE_NUM_2 == 1) {
                CrossCoreSetFlag<0, PIPE_MTE3>(SYNC_C3_TO_V7_DETER_SA_FLAG);
            }
        }
        if (next + fetchGroup < sources) {
            SetFlag<HardEvent::MTE3_MTE2>(done[slot]);
        }
    }
    SetFlag<HardEvent::MTE3_MTE2>(done[0]);
    WaitFlag<HardEvent::MTE3_MTE2>(done[0]);
    for (uint32_t slot = 0; slot < MODE_NUM_2; ++slot) {
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(ready[slot]);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(done[slot]);
    }
    SetAtomicNone();
    return sources;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::DeterScatterAdd(
    int32_t vRealKSize, GlobalTensor<T>& srcGm, Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& tmpBuf,
    int64_t coreKOffset, SLIGradRunInfo& runInfo, GlobalTensor<T>& scatterAddGm, const event_t* eventIdArr,
    int32_t& scatterAddPingpong, const LocalTensor<int32_t>& idxScratch, bool isPhysicalPrefix)
{
    constexpr int32_t topKSplitSize = MODE_NUM_2;
    LocalTensor<T> scatterAddTmpUb = tmpBuf.template GetTensor<T>();
    int32_t kSplitSize = SLIGradConstInfo::BUFFER_SIZE_BYTE_32K / (MODE_NUM_2 * sizeof(T) * constInfo.dSizeQueryIndex);
    int32_t tailSize = vRealKSize % kSplitSize;
    int32_t kTailSize = (!tailSize) ? kSplitSize : tailSize;
    int32_t kProcessSize = kSplitSize;
    int32_t kLoopTimes = CeilDiv(vRealKSize, kSplitSize);
    int64_t realS2Idx1;
    int64_t realS2Idx2;
    for (int32_t kLoopIdx = 0; kLoopIdx < kLoopTimes; ++kLoopIdx) {
        if (kLoopIdx == kLoopTimes - 1) {
            kProcessSize = kTailSize;
        }
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdArr[scatterAddPingpong]);
        LocalTensor<T> scatterUb = scatterAddTmpUb[scatterAddPingpong * kSplitSize * constInfo.dSizeQueryIndex];
        DataCopy(scatterUb, srcGm[kLoopIdx * kSplitSize * constInfo.dSizeQueryIndex],
                 kProcessSize * constInfo.dSizeQueryIndex);
        if (isPhysicalPrefix) {
            SetFlag<AscendC::HardEvent::MTE2_MTE3>(eventIdArr[scatterAddPingpong]);
            WaitFlag<AscendC::HardEvent::MTE2_MTE3>(eventIdArr[scatterAddPingpong]);
            const int64_t dstKey = runInfo.accumS2Idx + coreKOffset + kLoopIdx * kSplitSize;
            DataCopy(scatterAddGm[dstKey * constInfo.dSizeQueryIndex], scatterUb,
                     kProcessSize * constInfo.dSizeQueryIndex);
            SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdArr[scatterAddPingpong]);
            scatterAddPingpong = 1 - scatterAddPingpong;
            continue;
        }
        auto cachedIdxTensor = idxScratch[4096 + scatterAddPingpong * 64];
        DataCopyExtParams idxCopy{1, static_cast<uint32_t>(kProcessSize * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(cachedIdxTensor, topKGm[runInfo.topkGmBaseOffset + coreKOffset + kLoopIdx * kSplitSize], idxCopy,
                    DataCopyPadExtParams<int32_t>{});
        SetFlag<AscendC::HardEvent::MTE2_MTE3>(eventIdArr[scatterAddPingpong]);
        GradWait<HardEvent::MTE2_S>();
        WaitFlag<AscendC::HardEvent::MTE2_MTE3>(eventIdArr[scatterAddPingpong]);
        const auto* cachedIds = reinterpret_cast<const __ubuf__ int32_t*>(cachedIdxTensor.GetPhyAddr());
        int32_t chunkTail = kProcessSize % topKSplitSize;
        int32_t topKTailSize = (!chunkTail) ? topKSplitSize : chunkTail;
        int32_t topKProcessSize = topKSplitSize;
        int32_t topKLoopTimes = CeilDiv(kProcessSize, topKSplitSize);
        for (int32_t topKIdx = 0; topKIdx < topKLoopTimes; ++topKIdx) {
            if (topKIdx >= topKLoopTimes - 1) {
                topKProcessSize = topKTailSize;
            }
            const int32_t localIdx = topKIdx * topKSplitSize;
            realS2Idx1 = cachedIds[localIdx];
            realS2Idx2 = (topKProcessSize == topKSplitSize) ? cachedIds[localIdx + 1] : -1;

            int64_t s2IdLimit = runInfo.s2SparseLen;
            int64_t keyOffset1 = GetKeyGmOffset(realS2Idx1, runInfo, s2IdLimit);
            int64_t keyOffset2 = GetKeyGmOffset(realS2Idx2, runInfo, s2IdLimit);
            bool keyOffset1Pass = (keyOffset1 >= 0);
            bool keyOffset2Pass = (keyOffset2 >= 0);
            if (unlikely(keyOffset1 < 0 && keyOffset2 < 0)) {
                if (realS2Idx1 < 0) {
                    break;
                }
                continue;
            }

            int64_t keySrcStride = 0;
            keySrcStride = ((keyOffset1 > keyOffset2 ? (keyOffset1 - keyOffset2) : (keyOffset2 - keyOffset1)) -
                            constInfo.sparseBlockSize) *
                           constInfo.dSizeQueryIndex * sizeof(T);

            bool strideInvalid = (keySrcStride >= INT32_MAX) || (keySrcStride < 0);
            bool copyOutOfRange = (realS2Idx1 + constInfo.sparseBlockSize >= s2IdLimit ||
                                   realS2Idx2 + constInfo.sparseBlockSize >= s2IdLimit);
            bool key1LessThankey2 = (realS2Idx1 > realS2Idx2);

            int64_t ub1Offset = topKIdx * topKSplitSize * constInfo.dSizeQueryIndex;
            int64_t ub2Offset = ub1Offset + constInfo.dSizeQueryIndex;

            if (strideInvalid || copyOutOfRange || key1LessThankey2) {
                // stride溢出、stride为负数、s2超长、topK降序等场景，还原成2条搬运指令
                if (keyOffset1 >= 0) {
                    LocalTensor<T> srcTmpUb1 = scatterUb[ub1Offset].template ReinterpretCast<T>();
                    DataCopy(scatterAddGm[keyOffset1 * constInfo.dSizeQueryIndex], srcTmpUb1,
                             constInfo.dSizeQueryIndex);
                }
                if (keyOffset2 >= 0) {
                    LocalTensor<T> srcTmpUb2 = scatterUb[ub2Offset].template ReinterpretCast<T>();
                    DataCopy(scatterAddGm[keyOffset2 * constInfo.dSizeQueryIndex], srcTmpUb2,
                             constInfo.dSizeQueryIndex);
                }
            } else {
                constexpr uint16_t gradBlocks =
                    SLIGradConstInfo::dSizeQueryIndex * sizeof(T) / SLIGradConstInfo::BUFFER_SIZE_BYTE_32;
                int64_t keyStartOffset = keyOffset1Pass ? keyOffset1 : keyOffset2;
                int64_t ubStartOffset = keyOffset1Pass ? ub1Offset : ub2Offset;
                if (keyOffset1Pass && keyOffset2Pass && (keyOffset2 - keyOffset1 - 1) <= UINT16_MAX / gradBlocks) {
                    DataCopy(scatterAddGm[keyStartOffset * constInfo.dSizeQueryIndex], scatterUb[ubStartOffset],
                             DataCopyParams{2, gradBlocks, 0,
                                            static_cast<uint16_t>((keyOffset2 - keyOffset1 - 1) * gradBlocks)});
                } else {
                    DataCopyExtParams dataCopyParams;
                    dataCopyParams.blockLen = constInfo.dSizeQueryIndex * sizeof(T);
                    dataCopyParams.srcStride = 0;
                    dataCopyParams.blockCount = keyOffset1Pass + keyOffset2Pass;
                    dataCopyParams.dstStride = keySrcStride;
                    LocalTensor<T> srcTmpUb = scatterUb.template ReinterpretCast<T>();
                    DataCopyPad(scatterAddGm[keyStartOffset * constInfo.dSizeQueryIndex], srcTmpUb[ubStartOffset],
                                dataCopyParams);
                }
            }
        }
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdArr[scatterAddPingpong]);
        scatterAddPingpong = 1 - scatterAddPingpong;
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::ReInitBuffers(TPipe* pipe)
{
    pipe->Reset();
    pipe->InitBuffer(this->scatterAddInQue[0], 1, SLIGradConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(this->scatterAddInQue[1], 1, SLIGradConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(this->scatterAddInQue2[0], 1, SLIGradConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(this->scatterAddInQue2[1], 1, SLIGradConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(this->dKeyOutQue[0], 1, SLIGradConstInfo::BUFFER_SIZE_BYTE_16K);
    pipe->InitBuffer(this->dKeyOutQue[1], 1, SLIGradConstInfo::BUFFER_SIZE_BYTE_16K);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline bool SligBlockVec<TEMPLATE_ARGS>::TryShortVector8()
{
    const int64_t span = CeilDiv(constInfo.totalCost, GetBlockNum());
    if (span > 64) {
        return false;
    }
    const int64_t start = constInfo.aivIdx * span;
    if (start < constInfo.totalCost) {
        const uint32_t elems = Min(span, constInfo.totalCost - start) * SLIGradConstInfo::dSizeQueryIndex;
        const int64_t offset = start * SLIGradConstInfo::dSizeQueryIndex;
        auto src = reluQue.template AllocTensor<T>();
        DataCopy(src, scatterAddResGm[offset], elems);
        if constexpr (Deterministic) {
            auto rawPong = reluGradQue.template AllocTensor<INPUT_T>();
            auto pong = rawPong.template ReinterpretCast<T>();
            DataCopy(pong, scatterAddResGmPong[offset], elems);
            reluQue.template EnQue(src);
            src = reluQue.template DeQue<T>();
            GradWait<HardEvent::MTE2_V>();
            Add(src, src, pong, elems);
            for (uint32_t p = MODE_NUM_2; p < constInfo.deterScatterPlanes; ++p) {
                GradWait<HardEvent::V_MTE2>();
                DataCopy(pong,
                         scatterAddResGm[static_cast<uint64_t>(p) * constInfo.scatterPlaneElems +
                                         static_cast<uint64_t>(offset)],
                         elems);
                GradWait<HardEvent::MTE2_V>();
                Add(src, src, pong, elems);
            }
            PipeBarrier<PIPE_V>();
            auto dst = rawPong.template ReinterpretCast<OUT_T>();
            Cast(dst, src, RoundMode::CAST_ROUND, elems);
            GradWait<HardEvent::V_MTE3>();
            DataCopy(dKeyIndexGm[offset], dst, elems);
            GradWait<HardEvent::MTE3_V>();
            reluQue.template FreeTensor(src);
            reluGradQue.template FreeTensor(rawPong);
            return true;
        }
        reluQue.template EnQue(src);
        src = reluQue.template DeQue<T>();
        auto dst = reluGradQue.template AllocTensor<OUT_T>();
        Cast(dst, src, RoundMode::CAST_ROUND, elems);
        reluGradQue.template EnQue(dst);
        dst = reluGradQue.template DeQue<OUT_T>();
        DataCopy(dKeyIndexGm[offset], dst, elems);
        reluQue.template FreeTensor(src);
        reluGradQue.template FreeTensor(dst);
    }
    return true;
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SligBlockVec<TEMPLATE_ARGS>::ProcessVector8()
{
    int64_t avgCost = CeilDiv(constInfo.totalCost, GetBlockNum());
    int32_t t2Start = Min(constInfo.aivIdx * avgCost, constInfo.totalCost);
    int32_t t2End = Min(t2Start + avgCost, constInfo.totalCost);

    int32_t t2ProcessSize = UB_ROW_SIZE;
    int32_t t2TailSize = ((t2End - t2Start) % UB_ROW_SIZE == 0) ? UB_ROW_SIZE : ((t2End - t2Start) % UB_ROW_SIZE);
    int32_t pingPongIdx = 0;

    LocalTensor<T> copyInUb;
    LocalTensor<T> copyInUbPong;
    LocalTensor<OUT_T> copyOutUb;
    for (int32_t t2Idx = t2Start; t2Idx < t2End; t2Idx += UB_ROW_SIZE) {
        if (t2Idx + UB_ROW_SIZE >= t2End) {
            t2ProcessSize = t2TailSize;
        }
        if constexpr (Deterministic) {
            copyInUb = this->scatterAddInQue[pingPongIdx].template AllocTensor<T>();
            copyInUbPong = this->scatterAddInQue2[pingPongIdx].template AllocTensor<T>();
            const uint64_t baseOffset = static_cast<uint64_t>(t2Idx) * constInfo.dSizeQueryIndex;
            const uint32_t copyElems = t2ProcessSize * constInfo.dSizeQueryIndex;
            DataCopy(copyInUb, scatterAddResGm[baseOffset], copyElems);
            DataCopy(copyInUbPong, scatterAddResGmPong[baseOffset], copyElems);
            this->scatterAddInQue[pingPongIdx].template EnQue(copyInUb);
            this->scatterAddInQue[pingPongIdx].template DeQue<T>();
            this->scatterAddInQue2[pingPongIdx].template EnQue(copyInUbPong);
            this->scatterAddInQue2[pingPongIdx].template DeQue<T>();
            Add(copyInUb, copyInUb, copyInUbPong, copyElems);
            if (constInfo.deterScatterPlanes > MODE_NUM_2) {
                for (uint32_t p = MODE_NUM_2; p < constInfo.deterScatterPlanes; ++p) {
                    GradWait<HardEvent::V_MTE2>();
                    DataCopy(copyInUbPong,
                             scatterAddResGm[static_cast<uint64_t>(p) * constInfo.scatterPlaneElems + baseOffset],
                             copyElems);
                    GradWait<HardEvent::MTE2_V>();
                    Add(copyInUb, copyInUb, copyInUbPong, copyElems);
                }
                PipeBarrier<PIPE_V>();
            }
            this->scatterAddInQue2[pingPongIdx].template FreeTensor(copyInUbPong);
        } else {
            copyInUb = this->scatterAddInQue[pingPongIdx].template AllocTensor<T>();
            DataCopy(copyInUb, scatterAddResGm[t2Idx * constInfo.dSizeQueryIndex],
                     t2ProcessSize * constInfo.dSizeQueryIndex);
            this->scatterAddInQue[pingPongIdx].template EnQue(copyInUb);
            this->scatterAddInQue[pingPongIdx].template DeQue<T>();
        }
        copyOutUb = this->dKeyOutQue[pingPongIdx].template AllocTensor<OUT_T>();
        Cast(copyOutUb, copyInUb, RoundMode::CAST_ROUND, t2ProcessSize * constInfo.dSizeQueryIndex);
        this->dKeyOutQue[pingPongIdx].template EnQue(copyOutUb);
        this->dKeyOutQue[pingPongIdx].template DeQue<OUT_T>();
        DataCopy(dKeyIndexGm[t2Idx * constInfo.dSizeQueryIndex], copyOutUb, t2ProcessSize * constInfo.dSizeQueryIndex);
        this->scatterAddInQue[pingPongIdx].template FreeTensor(copyInUb);
        this->dKeyOutQue[pingPongIdx].template FreeTensor(copyOutUb);
        pingPongIdx = 1 - pingPongIdx;
    }
}

TEMPLATES_DEF
class SligBlockVecDummy {
public:
    __aicore__ inline bool CanFuseShortGradient(const SLIGradRunInfo&) const
    {
        return false;
    }
    __aicore__ inline void ShortPrefixGradient(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& sy,
                                               Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_BOTH>& output,
                                               const SLIGradRunInfo& row)
    {}
    __aicore__ inline bool CanFuseShortDirectRow(const SLIGradRunInfo&) const
    {
        return false;
    }
    __aicore__ inline void PrefetchShortDirectRow(const SLIGradRunInfo&) {}
    __aicore__ inline void ShortDirectGradient(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>&,
                                               Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_BOTH>&,
                                               const SLIGradRunInfo&, const SLIGradKRunInfo&)
    {}
    static constexpr bool PreloadsCausalKeys = CausalPreload;
    __aicore__ inline void InitGlobalBuffer(GM_ADDR key, GM_ADDR weight, GM_ADDR sparseIndices, GM_ADDR attnSoftmaxL1,
                                            GM_ADDR dKey, GM_ADDR dWeight, GM_ADDR softmaxOut,
                                            GlobalTensor<INPUT_T>& gatherSYRes, GlobalTensor<T>& relu,
                                            GlobalTensor<T>& reduceSumRes, GlobalTensor<T>& scatterAddRes,
                                            GlobalTensor<T>& scatterAddResPong, GlobalTensor<T>& bmm3Res,
                                            GM_ADDR cuSeqlensQ, GM_ADDR cuSeqlensK, GM_ADDR sequsedQ, GM_ADDR sequsedK,
                                            GM_ADDR cmpResidualK) {};
    __aicore__ inline void InitBuffers(TPipe* pipe) {};
    __aicore__ inline void ReuseShortKeys(const SLIGradRunInfo&, const SLIGradKRunInfo&) {}
    __aicore__ inline bool PrepareShortPrefix(const SLIGradRunInfo&)
    {
        return false;
    }
    __aicore__ inline void ResetKeyHistory() {}
    __aicore__ inline void ResetShortIndices() {}
    template <bool SharedKeys>
    __aicore__ inline void ScatterShortRow(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& buf,
                                           SLIGradRunInfo& row, SLIGradKRunInfo& tile)
    {}
    template <bool Preload = false, bool DirectIndices = false, bool CachedShort = false>
    __aicore__ inline void ProcessVector0(const LocalTensor<INPUT_T>& gatheredKeyL1, SLIGradRunInfo& runInfo,
                                          SLIGradKRunInfo& kRunInfo) {};
    __aicore__ inline void CopyInWeight(SLIGradRunInfo& runInfo) {};
    template <bool Overlap = false, bool ShortWindow = false>
    __aicore__ inline void PrepareRowIndices(const SLIGradRunInfo& runInfo) {};
    __aicore__ inline void ProcessVector1(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& bmm1ResBuf,
                                          SLIGradRunInfo& runInfo, SLIGradKRunInfo& kRunInfo) {};
    __aicore__ inline void ProcessVector2(SLIGradRunInfo& runInfo) {};
    __aicore__ inline void ProcessVector6(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_BOTH>& outputBuf,
                                          const LocalTensor<INPUT_T>& gatheredKeyL1, ScoreBuffers& mm2Buffers,
                                          SLIGradRunInfo& runInfo, SLIGradKRunInfo& kRunInfo) {};
    __aicore__ inline void ProcessVector7(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& bmm3ResBuf,
                                          SLIGradRunInfo& runInfo, SLIGradKRunInfo& kRunInfo) {};
    __aicore__ inline void DeterScatterAdd(int32_t vRealKSize, GlobalTensor<T>& srcGm,
                                           Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& tmpBuf,
                                           int64_t coreKOffset, SLIGradRunInfo& runInfo, GlobalTensor<T>& scatterAddGm,
                                           const event_t* eventIdArr, int32_t& scatterAddPingpong,
                                           const LocalTensor<int32_t>& idxScratch, bool isPhysicalPrefix = false) {};
    __aicore__ inline void ProcessVector7Deter(SLIGradRunInfo& runInfo, DeterBatchCursor& cursor,
                                               Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>& tmpBuf) {};
    __aicore__ inline void ReInitBuffers(TPipe* pipe) {};
    __aicore__ inline void ProcessPairedVector8(LocalTensor<T> in0, LocalTensor<T> in1, LocalTensor<OUT_T> out0,
                                                LocalTensor<OUT_T> out1)
    {}
    __aicore__ inline bool TryShortVector8()
    {
        return false;
    }
    __aicore__ inline void ProcessVector8() {};
};
} // namespace Slig
#endif
