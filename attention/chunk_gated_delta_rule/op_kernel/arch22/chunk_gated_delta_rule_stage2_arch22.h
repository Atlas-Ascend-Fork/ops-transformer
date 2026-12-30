/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file chunk_gated_delta_rule_stage2_arch22.h
 * \brief
 */
#ifndef CHUNK_GATED_DELTA_RULE_STAGE2_ARCH22_H
#define CHUNK_GATED_DELTA_RULE_STAGE2_ARCH22_H

#include "kernel_tiling/kernel_tiling.h"
#include "chunk_gated_delta_rule_utils.h"
#include "../chunk_gated_delta_rule_tiling_data.h"

namespace ChunkGatedDeltaRule {
using namespace AscendC;
using namespace matmul;

using aT2 = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
using bT2 = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
using cT2 = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
template <typename cType>
using StageTwoMTT = matmul::MatmulImpl<aT2, bT2, MatmulType<TPosition::GM, CubeFormat::ND, cType>>;
using StageTwoMT = StageTwoMTT<bfloat16_t>;
using StageTwoMTFp32C = StageTwoMTT<float>;

template <typename stateType = bfloat16_t>
struct StageTwoParams {
    GlobalTensor<bfloat16_t> qPrime;    // (Nv, Sp, Dk)
    GlobalTensor<bfloat16_t> vInner;    // (Nv, Sp, Dv)
    GlobalTensor<float> gCum;           // (Nv, Sp)
    GlobalTensor<bfloat16_t> kCumdecay; // (Nv, Sp, Dk)
    GlobalTensor<stateType> curState;   // (Nv, Dv, Dk)
    GlobalTensor<stateType> finalState; // (Nv, Dv, Dk)
    GlobalTensor<bfloat16_t> stateAlt;  // (Nv, Dv, Dk) 状态递推双缓冲，复用 highState_ 的 workspace 空间
    GlobalTensor<bfloat16_t> curStateBf16; // (Nv, Dv, Dk) FP32 state 路径：供 AIC 使用的状态 BF16 副本
    GlobalTensor<bfloat16_t> kg;
    GlobalTensor<bfloat16_t> out;
    GM_ADDR ws;
    StageTwoMT* mm1;
    StageTwoMTFp32C* mm1Fp32;
    TPipe* pipe;
    ChunkGroup* cg;
    int64_t Nv;
    int64_t Nk;
    int64_t Dv;
    int64_t Dk;
    bool gOptional;
};

template <typename stateType = bfloat16_t>
class Stage2 {
public:
    static constexpr bool kStateIsFp32 = std::is_same_v<stateType, float>;

    __aicore__ inline void Init(StageTwoParams<stateType>* initParams, int32_t coreNum)
    {
        sTP_ = initParams;
        pipe_ = sTP_->pipe;
        chunkSize_ = sTP_->cg->chunkSize;
        seqLength_ = sTP_->cg->length;
        Sp_ = (seqLength_ + chunkSize_ - 1) / chunkSize_ * chunkSize_;
        chunkNum_ = Sp_ / chunkSize_;
        coreNum_ = coreNum;
        Nv_ = sTP_->Nv;
        Nk_ = sTP_->Nk;
        Dv_ = sTP_->Dv;
        Dk_ = sTP_->Dk;
        curDk_ = Ceil(Dk_, BLOCK_SIZE / sizeof(bfloat16_t)) * (BLOCK_SIZE / sizeof(bfloat16_t));
        curChunkSize_ = chunkSize_;
        gOptional_ = sTP_->gOptional;
        // 两个 AIV subblock 分摊状态行的搬运与缩放（每行独立，结果逐位不变）
        splitAiv_ = (Dv_ >= TASK_RATIO);
        if ASCEND_IS_AIV {
            const int64_t subIdx = GetSubBlockIdx();
            if (splitAiv_) {
                const int64_t halfDv = Dv_ / TASK_RATIO;
                dvStart_ = (subIdx == 0) ? 0 : halfDv;
                curDv_ = (subIdx == 0) ? halfDv : (Dv_ - halfDv);
            } else {
                dvStart_ = 0;
                curDv_ = (subIdx == 0) ? Dv_ : 0;
            }
        }
        InitLocalBuffers();
    }

    __aicore__ inline void InitLocalBuffers()
    {
        if ASCEND_IS_AIC {
            return;
        }
        if constexpr (kStateIsFp32) {
            const uint64_t maxRows = static_cast<uint64_t>(splitAiv_ ? (Dv_ - Dv_ / TASK_RATIO) : Dv_);
            const uint64_t stateElems = maxRows * curDk_;
            // 按行切两片流水：delta 读回 / UB 累加 / BF16 发布 按 tile 重叠 MTE2、V、MTE3
            const uint64_t maxTileRows = (maxRows + 1) / 2;
            tileElems_ = maxTileRows * static_cast<uint64_t>(curDk_);
            pipe_->InitBuffer(stateBuf_, static_cast<uint32_t>(stateElems * sizeof(float)));
            stateUb_ = stateBuf_.GetWithOffset<float>(static_cast<uint32_t>(stateElems), 0);
            pipe_->InitBuffer(deltaBuf_, static_cast<uint32_t>(2 * tileElems_ * sizeof(float)));
            pipe_->InitBuffer(bf16Buf_, static_cast<uint32_t>(4 * tileElems_ * sizeof(bfloat16_t)));
            pipe_->InitBuffer(tmpBuff_, BLOCK_FLOAT_NUM * sizeof(float));
            lastGCum_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(BLOCK_FLOAT_NUM), 0);
        } else {
            pipe_->InitBuffer(inQueue_, BUFFER_NUM_ONE,
                              Std::max((uint64_t)chunkSize_, (uint64_t)Dv_) * curDk_ * sizeof(bfloat16_t));
            uint64_t outQueueSize = Std::max((uint64_t)chunkSize_ * chunkSize_ * sizeof(bfloat16_t),
                                             (uint64_t)Dv_ * curDk_ * sizeof(bfloat16_t));
            pipe_->InitBuffer(outQueue_, BUFFER_NUM_ONE, outQueueSize);
            pipe_->InitBuffer(
                tmpBuff_, (Std::max((uint64_t)chunkSize_, (uint64_t)Dv_) * curDk_ + BLOCK_FLOAT_NUM) * sizeof(float));
            uint32_t buffOffset = 0;
            tmpBuffer1_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(Dv_ * curDk_), buffOffset);
            buffOffset += Ceil(Dv_ * curDk_ * sizeof(float), BLOCK_SIZE) * BLOCK_SIZE;
            // 暂存所取的最后一位数
            lastGCum_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(NUM_ONE), buffOffset);
        }
    }

    __aicore__ inline void Process()
    {
        if constexpr (kStateIsFp32) {
            ProcessFp32();
        } else {
            int64_t coreId = GetBlockIdx();
            if ASCEND_IS_AIV {
                coreId /= AIC_AIV_1_1;
            }
            int64_t nvPerCore = (Nv_ + coreNum_ - 1) / coreNum_;
            int64_t nvStart = coreId * nvPerCore;
            int64_t nvEnd = nvStart + nvPerCore;
            nvEnd = nvEnd > Nv_ ? Nv_ : nvEnd;
            int64_t lastChunkSize = seqLength_ % chunkSize_ == 0 ? chunkSize_ : seqLength_ % chunkSize_;
            for (int64_t nvId = nvStart; nvId < nvEnd; nvId++) {
                curChunkSize_ = chunkSize_;
                int64_t stateOffset = nvId * Dv_ * Dk_;
                for (int64_t cId = 0; cId < chunkNum_; cId++) {
                    int64_t length = cId * chunkSize_;
                    if (cId == chunkNum_ - 1) {
                        curChunkSize_ = lastChunkSize;
                    }
                    // 状态双缓冲：偶数 chunk 写 stateAlt，奇数 chunk 写 finalState。
                    // AIV 把衰减后的旧状态写到与当前状态不同的缓冲区，无需等待 AIC 读完旧状态，
                    // 可与 AIC 的两个 matmul 重叠；两个缓冲区交替使用，最后一块的结果落在 finalState。
                    auto curState = (cId == 0) ? sTP_->curState[stateOffset] :
                                                 ((((cId - 1) & 1) != 0) ? sTP_->finalState[stateOffset] :
                                                                           sTP_->stateAlt[stateOffset]);
                    auto nextState = ((cId & 1) != 0) ? sTP_->finalState[stateOffset] : sTP_->stateAlt[stateOffset];
                    if ASCEND_IS_AIV {
                        if (curDv_ > 0) {
                            const int64_t dvOffset = dvStart_ * Dk_;
                            CopyIn(curState[dvOffset], static_cast<int32_t>(curDv_), Dk_);
                            CalGCumExp(sTP_->gCum[nvId * Sp_ + length]);
                            CopyOutState(nextState[dvOffset]);
                        }
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(0x5);
                        CrossCoreWaitFlag(0x4);
                    }
                    if ASCEND_IS_AIC {
                        uint64_t mm_offset0 = nvId * Sp_ * Dk_ + length * Dk_;
                        uint64_t mm_offset1 = nvId * Sp_ * Dv_ + length * Dv_;
                        CalVPrime(sTP_->kCumdecay[mm_offset0], curState, sTP_->vInner[mm_offset1]);
                        CalAttnInter(sTP_->qPrime[mm_offset0], curState,
                                     sTP_->out[nvId * Dv_ + cId * chunkSize_ * Nv_ * Dv_]);
                        CrossCoreWaitFlag(0x5);
                        CalStateNew(sTP_->vInner[mm_offset1], sTP_->kg[mm_offset0], nextState);
                        SetFlag<HardEvent::FIX_MTE2>(FIX_MTE2_EVENT);
                        WaitFlag<HardEvent::FIX_MTE2>(FIX_MTE2_EVENT);
                        CrossCoreSetFlag<0x2, PIPE_FIX>(0x4);
                    }
                }
                if ((chunkNum_ & 1) != 0) {
                    // chunk 数为奇数时最后一块结果在 stateAlt，拷回 finalState
                    if ASCEND_IS_AIV {
                        if (GetSubBlockIdx() == 0) {
                            CopyAltToFinal(stateOffset);
                        }
                    }
                }
            }
        }
    }

    // FP32 state 路径：主状态常驻 AIV UB，按 head 跨 chunk 递推，仅在 head 首尾访问 GM 状态；
    // 每 chunk AIV 把 FP32 状态转成 BF16 副本写 curStateBf16 供 AIC 使用，AIC 用 FP32 C matmul
    // 计算 state delta 写入 finalState 临时区，AIV 读回后在 UB 中完成 S_next = exp(G_last)*S + delta。
    // 同步流程：AIV 写 curStateBf16(0x3) -> AIC 计算 vInner/out/delta 并通知(0x4)。
    // 状态行分两片流水：delta 读回、UB 累加、下一块 BF16 发布按 tile 重叠；BF16 槽位按全局 chunk 序号
    // 奇偶交替，跨 head 也保证相邻发布不覆盖同一槽位。
    __aicore__ inline void ProcessFp32()
    {
        int64_t coreId = GetBlockIdx();
        if ASCEND_IS_AIV {
            coreId /= AIC_AIV_1_1;
        }
        int64_t nvPerCore = (Nv_ + coreNum_ - 1) / coreNum_;
        int64_t nvStart = coreId * nvPerCore;
        int64_t nvEnd = nvStart + nvPerCore;
        nvEnd = nvEnd > Nv_ ? Nv_ : nvEnd;
        int64_t lastChunkSize = seqLength_ % chunkSize_ == 0 ? chunkSize_ : seqLength_ % chunkSize_;
        const int64_t dvOffset = dvStart_ * Dk_;
        const int64_t stateBf16HeadStride = Nv_ * Dv_ * Dk_;
        uint32_t slotInUseMask = 0;
        for (int64_t nvId = nvStart; nvId < nvEnd; nvId++) {
            curChunkSize_ = chunkSize_;
            const int64_t stateOffset = nvId * Dv_ * Dk_;
            const int64_t headIter = nvId - nvStart;
            const int32_t rows0 = curDv_ > 0 ? static_cast<int32_t>((curDv_ + 1) / 2) : 0;
            const int32_t rows1 = curDv_ > 0 ? static_cast<int32_t>(curDv_ - rows0) : 0;
            if ASCEND_IS_AIV {
                if (curDv_ > 0) {
                    CopyInFp32State(stateUb_, sTP_->curState[stateOffset + dvOffset], static_cast<int32_t>(curDv_),
                                    Dk_);
                    SetFlag<HardEvent::MTE2_V>(0);
                    WaitFlag<HardEvent::MTE2_V>(0);
                    // 发布 chunk 0 的 BF16 状态副本
                    const int64_t slot0 = (headIter * chunkNum_) & 1;
                    if ((slotInUseMask & (1u << slot0)) != 0) {
                        WaitFlag<HardEvent::MTE3_V>(static_cast<int32_t>(slot0));
                        slotInUseMask &= ~(1u << slot0);
                    }
                    PublishStateTile(slot0, 0, 0, rows0, stateOffset, dvOffset, stateBf16HeadStride);
                    if (rows1 > 0) {
                        PublishStateTile(slot0, 1, rows0, rows1, stateOffset, dvOffset, stateBf16HeadStride);
                    }
                    SetFlag<HardEvent::MTE3_V>(static_cast<int32_t>(slot0));
                    slotInUseMask |= (1u << slot0);
                }
                CrossCoreSetFlag<0x2, PIPE_MTE3>(0x3);
            }
            for (int64_t cId = 0; cId < chunkNum_; cId++) {
                const int64_t length = cId * chunkSize_;
                if (cId == chunkNum_ - 1) {
                    curChunkSize_ = lastChunkSize;
                }
                if ASCEND_IS_AIV {
                    if (curDv_ > 0 && gOptional_) {
                        auto gCum = sTP_->gCum[nvId * Sp_ + length];
                        DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
                            gCum[curChunkSize_ - 1]);
                        lastGCum_.SetValue(0, gCum.GetValue(curChunkSize_ - 1));
                        SetFlag<HardEvent::S_V>(0);
                        WaitFlag<HardEvent::S_V>(0);
                        Exp<float, 0, true>(lastGCum_, lastGCum_, 1);
                        SetFlag<HardEvent::V_S>(0);
                        WaitFlag<HardEvent::V_S>(0);
                        const float decay = lastGCum_.GetValue(0);
                        Muls(stateUb_, stateUb_, decay, static_cast<uint32_t>(curDv_ * curDk_));
                    }
                    CrossCoreWaitFlag(0x4);
                    const bool hasNext = (cId + 1 < chunkNum_);
                    const int64_t publishIdx = headIter * chunkNum_ + cId;
                    const int64_t nextSlot = (publishIdx + 1) & 1;
                    if (curDv_ > 0) {
                        // 先发起两片 delta 的 MTE2 读回，再按 tile 依次做 Add + BF16 发布
                        LocalTensor<float> delta0 =
                            deltaBuf_.GetWithOffset<float>(static_cast<uint32_t>(rows0 * curDk_), 0);
                        CopyInFp32State(delta0, sTP_->finalState[stateOffset + dvOffset], rows0, Dk_);
                        SetFlag<HardEvent::MTE2_V>(0);
                        LocalTensor<float> delta1;
                        if (rows1 > 0) {
                            delta1 = deltaBuf_.GetWithOffset<float>(static_cast<uint32_t>(rows1 * curDk_),
                                                                    static_cast<uint32_t>(tileElems_ * sizeof(float)));
                            CopyInFp32State(
                                delta1, sTP_->finalState[stateOffset + dvOffset + static_cast<int64_t>(rows0) * Dk_],
                                rows1, Dk_);
                            SetFlag<HardEvent::MTE2_V>(1);
                        }
                        if (hasNext && ((slotInUseMask & (1u << nextSlot)) != 0)) {
                            WaitFlag<HardEvent::MTE3_V>(static_cast<int32_t>(nextSlot));
                            slotInUseMask &= ~(1u << nextSlot);
                        }
                        WaitFlag<HardEvent::MTE2_V>(0);
                        Add(stateUb_, stateUb_, delta0, static_cast<uint32_t>(rows0 * curDk_));
                        PipeBarrier<PIPE_V>();
                        if (hasNext) {
                            PublishStateTile(nextSlot, 0, 0, rows0, stateOffset, dvOffset, stateBf16HeadStride);
                        }
                        if (rows1 > 0) {
                            WaitFlag<HardEvent::MTE2_V>(1);
                            const int32_t off = rows0 * curDk_;
                            Add(stateUb_[off], stateUb_[off], delta1, static_cast<uint32_t>(rows1 * curDk_));
                            PipeBarrier<PIPE_V>();
                            if (hasNext) {
                                PublishStateTile(nextSlot, 1, rows0, rows1, stateOffset, dvOffset, stateBf16HeadStride);
                            }
                        }
                        if (hasNext) {
                            SetFlag<HardEvent::MTE3_V>(static_cast<int32_t>(nextSlot));
                            slotInUseMask |= (1u << nextSlot);
                        }
                    }
                    if (hasNext) {
                        CrossCoreSetFlag<0x2, PIPE_MTE3>(0x3);
                    }
                }
                if ASCEND_IS_AIC {
                    CrossCoreWaitFlag(0x3);
                    const int64_t publishIdx = headIter * chunkNum_ + cId;
                    auto curStateBf16 = sTP_->curStateBf16[(publishIdx & 1) * stateBf16HeadStride + stateOffset];
                    const uint64_t mmOffset0 = static_cast<uint64_t>(nvId) * Sp_ * Dk_ + length * Dk_;
                    const uint64_t mmOffset1 = static_cast<uint64_t>(nvId) * Sp_ * Dv_ + length * Dv_;
                    CalVPrime(sTP_->kCumdecay[mmOffset0], curStateBf16, sTP_->vInner[mmOffset1]);
                    SetFlag<HardEvent::FIX_MTE2>(FIX_MTE2_EVENT);
                    WaitFlag<HardEvent::FIX_MTE2>(FIX_MTE2_EVENT);
                    CalStateNew(sTP_->vInner[mmOffset1], sTP_->kg[mmOffset0], sTP_->finalState[stateOffset]);
                    CrossCoreSetFlag<0x2, PIPE_FIX>(0x4);
                    // delta 已就绪，先通知 AIV 更新状态；CalAttnInter 与 AIV 的状态更新/下一块发布重叠
                    CalAttnInter(sTP_->qPrime[mmOffset0], curStateBf16,
                                 sTP_->out[static_cast<uint64_t>(nvId) * Dv_ + cId * chunkSize_ * Nv_ * Dv_]);
                }
            }
            if ASCEND_IS_AIV {
                if (curDv_ > 0) {
                    SetFlag<HardEvent::V_MTE3>(2);
                    WaitFlag<HardEvent::V_MTE3>(2);
                    CopyOutRows(sTP_->finalState[stateOffset + dvOffset], stateUb_, static_cast<int32_t>(curDv_), Dk_,
                                curDk_);
                    SetFlag<HardEvent::MTE3_S>(0);
                    WaitFlag<HardEvent::MTE3_S>(0);
                }
            }
        }
        if ASCEND_IS_AIV {
            if ((slotInUseMask & 1u) != 0) {
                WaitFlag<HardEvent::MTE3_V>(0);
            }
            if ((slotInUseMask & 2u) != 0) {
                WaitFlag<HardEvent::MTE3_V>(1);
            }
        }
    }

    // 把 stateUb_ 的 [rowOffset, rowOffset+rows) 行 Cast 成 BF16 并写到 curStateBf16 的指定槽位/tile
    __aicore__ inline void PublishStateTile(int64_t slot, int32_t tileId, int32_t rowOffset, int32_t rows,
                                            int64_t stateOffset, int64_t dvOffset, int64_t headStride)
    {
        if (rows <= 0) {
            return;
        }
        LocalTensor<bfloat16_t> bfTile = bf16Buf_.GetWithOffset<bfloat16_t>(
            static_cast<uint32_t>(rows * curDk_),
            static_cast<uint32_t>((slot * 2 + tileId) * tileElems_ * sizeof(bfloat16_t)));
        Cast(bfTile, stateUb_[rowOffset * curDk_], RoundMode::CAST_RINT, static_cast<uint32_t>(rows * curDk_));
        SetFlag<HardEvent::V_MTE3>(tileId);
        WaitFlag<HardEvent::V_MTE3>(tileId);
        const int64_t dstOffset = slot * headStride + stateOffset + dvOffset + static_cast<int64_t>(rowOffset) * Dk_;
        CopyOutRows(sTP_->curStateBf16[dstOffset], bfTile, rows, Dk_, curDk_);
    }

    // FP32 状态按行搬入 UB：每行在 UB 内按 curDk_ 步长对齐，不足 32B 对齐部分由 DataCopyPad 补零。
    __aicore__ inline void CopyInFp32State(LocalTensor<float> dstLocal, GlobalTensor<float> srcGm, int32_t row,
                                           int32_t col)
    {
        if (col == curDk_) {
            const uint32_t blockLen =
                static_cast<uint32_t>(static_cast<uint64_t>(row) * col * sizeof(float) / BLOCK_SIZE);
            DataCopyParams dp(static_cast<uint16_t>(1), static_cast<uint16_t>(blockLen), 0, 0);
            DataCopy(dstLocal, srcGm, dp);
            return;
        }
        const int32_t floatAligned = Ceil(col, static_cast<int32_t>(BLOCK_FLOAT_NUM)) * BLOCK_FLOAT_NUM;
        const int32_t padding = floatAligned - col;
        uint32_t dstStride = 0;
        if (floatAligned < curDk_) {
            const uint32_t dataBlocks = static_cast<uint32_t>(floatAligned * sizeof(float) / BLOCK_SIZE);
            const uint32_t rowBlocks = static_cast<uint32_t>(curDk_ * sizeof(float) / BLOCK_SIZE);
            dstStride = rowBlocks - dataBlocks;
            Duplicate(dstLocal, static_cast<float>(0.0f), row * curDk_);
            const int32_t vToMte2 = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::V_MTE2));
            SetFlag<HardEvent::V_MTE2>(vToMte2);
            WaitFlag<HardEvent::V_MTE2>(vToMte2);
        }
        DataCopyExtParams inParams{static_cast<uint16_t>(row), static_cast<uint32_t>(col * sizeof(float)), 0, dstStride,
                                   0};
        DataCopyPadExtParams<float> padParams{true, 0, static_cast<uint8_t>(padding), 0};
        DataCopyPad(dstLocal, srcGm, inParams, padParams);
    }

    template <typename T>
    __aicore__ inline void CopyOutRows(GlobalTensor<T> dstGm, LocalTensor<T> srcLocal, int32_t rows, int32_t cols,
                                       int32_t srcCols)
    {
        if (rows <= 0) {
            return;
        }
        if (cols == srcCols) {
            const uint32_t blockLen =
                static_cast<uint32_t>(static_cast<uint64_t>(rows) * cols * sizeof(T) / BLOCK_SIZE);
            DataCopyParams dp(static_cast<uint16_t>(1), static_cast<uint16_t>(blockLen), 0, 0);
            DataCopy(dstGm, srcLocal, dp);
            return;
        }
        DataCopyExtParams outParams;
        outParams.blockCount = static_cast<uint16_t>(rows);
        outParams.blockLen = static_cast<uint32_t>(cols * sizeof(T));
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        const uint32_t actualReadBytes =
            static_cast<uint32_t>(Ceil(cols * static_cast<int32_t>(sizeof(T)), static_cast<int32_t>(BLOCK_SIZE))) *
            BLOCK_SIZE;
        const uint32_t srcRowBytes = static_cast<uint32_t>(srcCols) * sizeof(T);
        if (srcRowBytes >= actualReadBytes && (srcRowBytes - actualReadBytes) % BLOCK_SIZE == 0) {
            outParams.srcStride = (srcRowBytes - actualReadBytes) / BLOCK_SIZE;
        }
        DataCopyPad(dstGm, srcLocal, outParams);
    }

    __aicore__ inline void CopyAltToFinal(int64_t stateOffset)
    {
        auto src = sTP_->stateAlt[stateOffset];
        auto dst = sTP_->finalState[stateOffset];
        LocalTensor<bfloat16_t> stateIn = inQueue_.AllocTensor<bfloat16_t>();
        DataCopyExtParams inParams{static_cast<uint16_t>(Dv_), static_cast<uint32_t>(Dk_ * sizeof(bfloat16_t)), 0, 0,
                                   0};
        int padding = Ceil(Dk_, BLOCK_SIZE / sizeof(bfloat16_t)) * (BLOCK_SIZE / sizeof(bfloat16_t)) - Dk_;
        DataCopyPadExtParams<bfloat16_t> padParams{true, 0, static_cast<uint8_t>(padding), 0};
        DataCopyPad(stateIn, src, inParams, padParams);
        SetFlag<HardEvent::MTE2_MTE3>(MTE2_V_EVENT);
        WaitFlag<HardEvent::MTE2_MTE3>(MTE2_V_EVENT);
        DataCopyExtParams outParams{static_cast<uint16_t>(Dv_), static_cast<uint32_t>(Dk_ * sizeof(bfloat16_t)), 0, 0,
                                    0};
        DataCopyPad(dst, stateIn, outParams);
        SetFlag<HardEvent::MTE3_S>(MTE2_V_EVENT);
        WaitFlag<HardEvent::MTE3_S>(MTE2_V_EVENT);
        inQueue_.FreeTensor(stateIn);
    }

    __aicore__ inline void CalGCumExp(GlobalTensor<float> gCum)
    {
        if (gOptional_) {
            // 刷新cache
            DataCacheCleanAndInvalid<float, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
                gCum[curChunkSize_ - 1]);
            float tmpFloat = gCum.GetValue(curChunkSize_ - 1);
            lastGCum_.SetValue(0, tmpFloat);
            SetFlag<HardEvent::S_V>(S_V_EVENT);
            WaitFlag<HardEvent::S_V>(S_V_EVENT);
            Exp<float, 0, true>(lastGCum_, lastGCum_, 1);
        } else {
            lastGCum_.SetValue(0, 1.0f);
        }
        float tmpFloat = lastGCum_.GetValue(0);
        auto stateIn = inQueue_.DeQue<bfloat16_t>();
        auto stateOut = outQueue_.AllocTensor<bfloat16_t>();
        SetFlag<HardEvent::MTE2_V>(MTE2_V_EVENT);
        WaitFlag<HardEvent::MTE2_V>(MTE2_V_EVENT);
        const uint32_t stateCount = static_cast<uint32_t>(curDv_ * curDk_);
        Cast(tmpBuffer1_, stateIn, RoundMode::CAST_NONE, stateCount);
        SetFlag<HardEvent::S_V>(S_V_EVENT);
        WaitFlag<HardEvent::S_V>(S_V_EVENT);
        Muls(tmpBuffer1_, tmpBuffer1_, tmpFloat, stateCount);
        Cast(stateOut, tmpBuffer1_, RoundMode::CAST_RINT, stateCount);
        SetFlag<HardEvent::V_MTE3>(V_MTE3_EVENT);
        WaitFlag<HardEvent::V_MTE3>(V_MTE3_EVENT);
        outQueue_.EnQue(stateOut);
        inQueue_.FreeTensor(stateIn);
    }

    __aicore__ inline void CalAttnInter(GlobalTensor<bfloat16_t> qPrime, GlobalTensor<bfloat16_t> state,
                                        GlobalTensor<bfloat16_t> out)
    {
        // q_prime @ state.transpose(0, 1)
        sTP_->mm1->SetOrgShape(curChunkSize_, Dv_, Dk_, Dk_, Nv_ * Dv_); // MNKaKbN
        sTP_->mm1->SetSingleShape(curChunkSize_, Dv_, Dk_);              // SingleCoreMNK
        sTP_->mm1->SetTensorA(qPrime, false);
        sTP_->mm1->SetTensorB(state, true);
        sTP_->mm1->IterateAll(out);
        sTP_->mm1->End();
    }

    __aicore__ inline void CalVPrime(GlobalTensor<bfloat16_t> kCumdecay, GlobalTensor<bfloat16_t> state,
                                     GlobalTensor<bfloat16_t> vPrime)
    {
        // v_inner += k_cumdecay @ state.transpose(0, 1)
        sTP_->mm1->SetOrgShape(curChunkSize_, Dv_, Dk_);    // MNK
        sTP_->mm1->SetSingleShape(curChunkSize_, Dv_, Dk_); // SingleCoreMNK
        sTP_->mm1->SetTensorA(kCumdecay, false);
        sTP_->mm1->SetTensorB(state, true);
        sTP_->mm1->IterateAll(vPrime, 1);
        sTP_->mm1->End();
    }

    __aicore__ inline void CalStateNew(GlobalTensor<bfloat16_t> vInner, GlobalTensor<bfloat16_t> kg,
                                       GlobalTensor<stateType> state)
    {
        // state_out = v_new.transpose(0, 1) @ kg
        if constexpr (kStateIsFp32) {
            // FP32 state 路径：state 作为 delta 临时区覆盖写入，由 AIV 读回 UB 做衰减/累加
            sTP_->mm1Fp32->SetOrgShape(Dv_, Dk_, curChunkSize_);    // MNK
            sTP_->mm1Fp32->SetSingleShape(Dv_, Dk_, curChunkSize_); // SingleCoreMNK
            sTP_->mm1Fp32->SetTensorA(vInner, true);
            sTP_->mm1Fp32->SetTensorB(kg, false);
            sTP_->mm1Fp32->IterateAll(state);
            sTP_->mm1Fp32->End();
        } else {
            sTP_->mm1->SetOrgShape(Dv_, Dk_, curChunkSize_);    // MNK
            sTP_->mm1->SetSingleShape(Dv_, Dk_, curChunkSize_); // SingleCoreMNK
            sTP_->mm1->SetTensorA(vInner, true);
            sTP_->mm1->SetTensorB(kg, false);
            sTP_->mm1->IterateAll(state, 1);
            sTP_->mm1->End();
        }
    }

    template <typename inType>
    __aicore__ inline void CopyIn(GlobalTensor<inType> tmpGM, int32_t row, int32_t col)
    {
        LocalTensor<inType> inLocal = inQueue_.AllocTensor<inType>();
        if (col == curDk_) {
            // Dk 已按 32B 对齐时，状态行连续，合并为一次大块搬运（512B 对齐地址，带宽更好）
            const uint32_t blockLen =
                static_cast<uint32_t>(static_cast<uint64_t>(row) * col * sizeof(inType) / BLOCK_SIZE);
            DataCopyParams dp(static_cast<uint16_t>(1), static_cast<uint16_t>(blockLen), 0, 0);
            DataCopy(inLocal, tmpGM, dp);
        } else {
            DataCopyExtParams inParams{static_cast<uint16_t>(row),
                                       static_cast<uint32_t>(col * sizeof(inType)), // 非对齐情况需要补0
                                       static_cast<uint32_t>(0), 0, 0};
            int padding = Ceil(col, BLOCK_SIZE / sizeof(inType)) * (BLOCK_SIZE / sizeof(inType)) - col;
            DataCopyPadExtParams<inType> copyPadParams{true, 0, static_cast<uint8_t>(padding), 0};
            DataCopyPad(inLocal, tmpGM, inParams, copyPadParams);
        }
        inQueue_.EnQue(inLocal);
    }

    __aicore__ inline void CopyOutState(GlobalTensor<bfloat16_t> stateNew)
    {
        CopyOut<bfloat16_t>(stateNew, static_cast<int32_t>(curDv_), Dk_, false);
    }

    template <typename outType>
    __aicore__ inline void CopyOut(GlobalTensor<outType> tmpGM, int32_t row, int32_t col, bool setAtomic = false)
    {
        auto outLocal = outQueue_.DeQue<outType>();
        if (setAtomic) {
            SetAtomicAdd<outType>();
        }
        if (col == curDk_ && !setAtomic) {
            const uint32_t blockLen =
                static_cast<uint32_t>(static_cast<uint64_t>(row) * col * sizeof(outType) / BLOCK_SIZE);
            DataCopyParams dp(static_cast<uint16_t>(1), static_cast<uint16_t>(blockLen), 0, 0);
            DataCopy(tmpGM, outLocal, dp);
        } else {
            DataCopyExtParams copyParams;
            copyParams.blockCount = static_cast<uint16_t>(row);
            copyParams.blockLen = static_cast<uint32_t>(col * sizeof(outType));
            copyParams.srcStride = static_cast<uint32_t>(0);
            copyParams.dstStride = static_cast<uint32_t>(0);
            DataCopyPad(tmpGM, outLocal, copyParams);
        }
        if (setAtomic) {
            SetAtomicNone();
        }
        outQueue_.FreeTensor(outLocal);
    }

private:
    StageTwoParams<stateType>* sTP_;
    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM_ONE> inQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM_ONE> outQueue_;
    TBuf<TPosition::VECCALC> tmpBuff_;
    TBuf<TPosition::VECCALC> stateBuf_;
    TBuf<TPosition::VECCALC> deltaBuf_;
    TBuf<TPosition::VECCALC> bf16Buf_;
    uint64_t tileElems_ = 0;
    LocalTensor<float> stateUb_;
    LocalTensor<float> tmpBuffer1_;
    LocalTensor<float> lastGCum_;
    int64_t Nk_;
    int64_t Nv_;
    int64_t Dk_;
    int64_t Dv_;
    int64_t seqLength_;
    int32_t chunkSize_;
    int32_t curChunkSize_;
    int32_t curDk_;
    int64_t Sp_;
    int32_t chunkNum_;
    int32_t coreNum_;
    int64_t dvStart_ = 0;
    int64_t curDv_ = 0;
    bool splitAiv_ = false;
    bool gOptional_;
};
} // namespace ChunkGatedDeltaRule
#endif // CHUNK_GATED_DELTA_RULE_STAGE2_ARCH22_H
