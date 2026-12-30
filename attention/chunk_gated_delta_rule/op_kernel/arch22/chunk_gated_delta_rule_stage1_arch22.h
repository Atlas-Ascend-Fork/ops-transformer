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
 * \file chunk_gated_delta_rule_stage1_arch22.h
 * \brief
 */
#ifndef CHUNK_GATED_DELTA_RULE_STAGE1_ARCH22_H
#define CHUNK_GATED_DELTA_RULE_STAGE1_ARCH22_H

#include "kernel_tiling/kernel_tiling.h"
#include "chunk_gated_delta_rule_utils.h"
#include "../chunk_gated_delta_rule_tiling_data.h"

namespace ChunkGatedDeltaRule {
using namespace AscendC;
using namespace matmul;

using aT1 = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using bT1 = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using cT1 = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using StageOneMT = matmul::MatmulImpl<aT1, bT1, cT1>;

constexpr uint64_t UB_REST_BYTES = 156 * 1024; // 153KB，含掩码 Q^T 所用的下三角掩码 16KB、单位阵 4KB、求逆重排临时区等
constexpr uint64_t INVERSE_SHAPE = 32; // 对角块边长
constexpr uint64_t INVERSE_COUNT = 5;  // 求逆所需空间
constexpr uint32_t ALIGN_SIZE = 16;
constexpr uint32_t MAX_PARALLEL_NUM = 6;
constexpr uint32_t INVERSE_BATCH_SLOTS = 4; // 批量求逆一次最多处理的 chunk 数，相关缓冲区按它分配
constexpr uint32_t HALF_TWO = 2;

// Matmul 形状参数结构体
struct MatmulShapeParams {
    uint64_t m;  // 原始 M 维度
    uint64_t n;  // 原始 N 维度
    uint64_t k;  // 原始 K 维度
    uint64_t sm; // 单次计算 M 维度
    uint64_t sn; // 单次计算 N 维度
    uint64_t sk; // 单次计算 K 维度
};

struct GDRStageOneInitParams {
    // input
    GlobalTensor<bfloat16_t> query; // (T, Nk, Dk)
    GlobalTensor<bfloat16_t> key;   // (T, Nk, Dk)
    GlobalTensor<bfloat16_t> value; // (T, Nv, Dv)
    GlobalTensor<bfloat16_t> beta;  // (T, Nv)
    GlobalTensor<float> g;          // (T, Nv)
    // ouput
    GlobalTensor<float> gCumExp;        // (Nv, cg_len)
    GlobalTensor<bfloat16_t> kCumdecay; // (Nv, cg_len, Dk)
    GlobalTensor<bfloat16_t> vInner;    // (Nv, cg_len, Dv)
    GlobalTensor<bfloat16_t> qPrime;    // (Nv, cg_len, Dk)
    GlobalTensor<bfloat16_t> kG;        // (Nv, cg_len, Dk)
    GlobalTensor<bfloat16_t> qK;        // (Nv, cg_len, C)
    // other
    GM_ADDR ws;
    GlobalTensor<float> stageOneMask;   // (Nv, cg_len, C)
    GlobalTensor<float> stageThreeMask; // 含对角线的下三角掩码，用于在 stage1 内生成 masked qkt
    ChunkGroup cg;
    bool gOptional;
    // 若 g/beta 已按 (Nv, Sp) 连续转置（arch22 预转置缓冲），stage1 直接连续读取
    GlobalTensor<float> gTrans;
    GlobalTensor<bfloat16_t> betaTrans;
    bool useGBTrans = false;
    int32_t coreStart = 0;
    int32_t coreNum = 0;
    bool useFullGB = false;
    int64_t gbRowStride = 0;
    GlobalTensor<bfloat16_t> qTrans;
    GlobalTensor<bfloat16_t> kTrans;
    bool useQKTrans = false;
    bool reuseConstUb = false;
};

class Stage1 {
public:
    __aicore__ inline Stage1(StageOneMT& mm)
        : mm(mm)
    {}
    __aicore__ inline void SetGlobalTensors(const GDRStageOneInitParams& initParams)
    {
        queryGm_ = initParams.query;
        keyGm_ = initParams.key;
        valueGm_ = initParams.value;
        betaGm_ = initParams.beta;

        outGCumExpGm_ = initParams.gCumExp;
        outKCumdecayGm_ = initParams.kCumdecay;
        outVInnerGm_ = initParams.vInner;
        outQPrimeGm_ = initParams.qPrime;
        outKgBaseGm_ = initParams.kG;
        outQkGm_ = initParams.qK;
        stageOneMask_ = initParams.stageOneMask;
        stageThreeMask_ = initParams.stageThreeMask;
        useGBTrans_ = initParams.useGBTrans;
        useFullGB_ = initParams.useFullGB;
        gbRowStride_ = initParams.gbRowStride;
        useQKTrans_ = initParams.useQKTrans;
        useStackQK_ = useQKTrans_;
        if (useQKTrans_) {
            qTransGm_ = initParams.qTrans;
            kTransGm_ = initParams.kTrans;
        }
        if (useGBTrans_) {
            gTransGm_ = initParams.gTrans;
            betaTransGm_ = initParams.betaTrans;
        }

        if (gOptional_) {
            gGm_ = initParams.g;
        }
        // ckOffset_
        uint64_t workSpaceOffset = 0;
        uint64_t curWS = coreIdx_ * paraNum_ * ckOffset_ * sizeof(bfloat16_t);
        gBKWsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(initParams.ws + workSpaceOffset + curWS));
        workSpaceOffset += coreNum_ * paraNum_ * ckOffset_ * sizeof(bfloat16_t);

        queryConGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(initParams.ws + workSpaceOffset + curWS));
        workSpaceOffset += coreNum_ * paraNum_ * ckOffset_ * sizeof(bfloat16_t);

        keyConGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(initParams.ws + workSpaceOffset + curWS));
        workSpaceOffset += coreNum_ * paraNum_ * ckOffset_ * sizeof(bfloat16_t);

        // ccOffset_
        curWS = coreIdx_ * paraNum_ * ccOffset_ * sizeof(bfloat16_t);
        kkWsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(initParams.ws + workSpaceOffset + curWS));
        workSpaceOffset += coreNum_ * paraNum_ * ccOffset_ * sizeof(bfloat16_t);

        attnWsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(initParams.ws + workSpaceOffset + curWS));
        workSpaceOffset += coreNum_ * paraNum_ * ccOffset_ * sizeof(bfloat16_t);

        // cvOffset_
        curWS = coreIdx_ * paraNum_ * cvOffset_ * sizeof(bfloat16_t);
        vBetaWsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(initParams.ws + workSpaceOffset + curWS));
    }

    __aicore__ inline void InitLocalBuffers()
    {
        maxLen_ = AscendC::Std::max(AscendC::Std::max(dvAligned_ / HALF_TWO, dkAligned_ / HALF_TWO), chunkSize_);
        pipe_->InitBuffer(inQueue_, BUFFER_NUM_ONE, chunkSize_ * maxLen_ * sizeof(float));
        pipe_->InitBuffer(outQueue_, BUFFER_NUM_ONE, chunkSize_ * maxLen_ * sizeof(bfloat16_t));
        if (gOptional_) {
            pipe_->InitBuffer(gOutQueue_, BUFFER_NUM_ONE, chunkSize_ * sizeof(float));
        }

        pipe_->InitBuffer(tmpBuff_, UB_REST_BYTES);
        uint32_t buffOffset = 0;
        betaUbBfloat16_ = tmpBuff_.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(halfChunkSize_), buffOffset);
        buffOffset += halfChunkSize_ * sizeof(bfloat16_t);

        gCumUbFloat_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(chunkSize_), buffOffset);
        buffOffset += chunkSize_ * sizeof(float);

        gBUbFloat_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(halfChunkSize_), buffOffset);
        buffOffset += halfChunkSize_ * sizeof(float);

        gEndBroadUbFloat_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(halfChunkSize_), buffOffset);
        buffOffset += halfChunkSize_ * sizeof(float);

        betaUbFloat_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(halfChunkSize_ * paraNum_), buffOffset);
        buffOffset += halfChunkSize_ * sizeof(float) * paraNum_;

        uint64_t tmpBufferLen = chunkSize_ * maxLen_ * paraNum_;
        valueUbFloat_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(tmpBufferLen), buffOffset);
        qUbFloat_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(tmpBufferLen), buffOffset);
        buffOffset += tmpBufferLen * sizeof(float);

        // 批量求逆用的 L tile：[INVERSE_BATCH_SLOTS 个 chunk][32 行][64 列] fp32，共 32KB。
        // gTransBroad/gCumExpBroad 以及 qUbFloatCon/kUbFloatCon 在求逆结束之后才使用，与之分时复用同一区域。
        tmpBufferLen = INVERSE_BATCH_SLOTS * halfChunkSize_ * chunkSize_;
        batchL_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(tmpBufferLen), buffOffset);
        gTransBroadUbFloat_ = batchL_;
        gCumExpBroadUbFloat_ = batchL_;
        qUbFloatCon_ = batchL_[tmpBufferLen / 2];
        kUbFloatCon_ = qUbFloatCon_;
        buffOffset += tmpBufferLen * sizeof(float);

        // 批量求逆的其余临时区，复用 valueUbFloat_（它在之后的 v_beta 步骤才被写入）
        // valueUbFloat_ 共 64KB，按使用阶段分时复用：
        //   生成 L tile 时：batchGamma_ [0, 8192) 浮点；batchBroadA_/B_ 为广播临时区 [8192, 12272)
        //   求逆时：batchLT_ [0, 4096)、batchCol_ [4096, 8192)、batchY_ [8192, 12288)、batchX_ [12288, 16384)
        batchGamma_ = valueUbFloat_;
        batchLT_ = valueUbFloat_;
        batchCol_ = valueUbFloat_[2 * chunkSize_ * halfChunkSize_];
        batchY_ = valueUbFloat_[4 * chunkSize_ * halfChunkSize_];
        batchX_ = valueUbFloat_[6 * chunkSize_ * halfChunkSize_];
        batchBroadA_ = valueUbFloat_[4 * chunkSize_ * halfChunkSize_];
        batchBroadB_ = batchBroadA_[chunkSize_ * halfChunkSize_];

        inputGatherBuffer_ = tmpBuff_.GetWithOffset<uint32_t>(static_cast<uint32_t>(chunkSize_), buffOffset);
        buffOffset += chunkSize_ * sizeof(uint32_t);

        gCumSumUbFloat_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(chunkSize_ * paraNum_), buffOffset);
        buffOffset += chunkSize_ * sizeof(float) * paraNum_;

        gCumExpUbFloat_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(chunkSize_ * paraNum_), buffOffset);
        buffOffset += chunkSize_ * sizeof(float) * paraNum_;

        tmpBufferLen = halfChunkSize_ * halfChunkSize_ * INVERSE_COUNT;
        qPrimeUbFloat_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(tmpBufferLen), buffOffset);
        vBetaUbFloat_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(tmpBufferLen), buffOffset);
        gBKUbFloat_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(tmpBufferLen), buffOffset);
        kgUbFloat_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(tmpBufferLen), buffOffset);
        kkLocal_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(tmpBufferLen), buffOffset);
        buffOffset += tmpBufferLen * sizeof(float);

        maskedQktMask_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(chunkSize_ * chunkSize_), buffOffset);
        buffOffset += chunkSize_ * chunkSize_ * sizeof(float);

        identity_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(INVERSE_SHAPE * INVERSE_SHAPE), buffOffset);
        buffOffset += INVERSE_SHAPE * INVERSE_SHAPE * sizeof(float);

        ltUpperMask_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(INVERSE_SHAPE * INVERSE_SHAPE), buffOffset);
        buffOffset += INVERSE_SHAPE * INVERSE_SHAPE * sizeof(float);

        // stage1 下三角掩码本 subblock 负责的 32 行，每个 chunk group 搬入一次，后续各 chunk 复用
        stageOneMaskUb_ = tmpBuff_.GetWithOffset<float>(static_cast<uint32_t>(halfChunkSize_ * chunkSize_), buffOffset);
        buffOffset += halfChunkSize_ * chunkSize_ * sizeof(float);

        // L 对角块转置为 LT 的 Gather 偏移：每次处理 8 行 j（1024 个 float），共 4 次
        const uint32_t gatherElems = static_cast<uint32_t>(INVERSE_SHAPE * INVERSE_BATCH_SLOTS * 8);
        gatherOffsets_ = tmpBuff_.GetWithOffset<uint32_t>(gatherElems, buffOffset);
        buffOffset += gatherElems * sizeof(uint32_t);
    }

    __aicore__ inline void InitGatherBuffer()
    {
        for (uint32_t i = 0; i < chunkSize_; ++i) {
            inputGatherBuffer_.SetValue(i, i * BLOCK_SIZE);
        }
        Duplicate(identity_, static_cast<float>(0.0f), INVERSE_SHAPE * INVERSE_SHAPE);
        // 严格上三角 mask（行 j、列 t，t > j 取 1.0），生成 L 对角块的转置时使用。
        // 行列下标由 CreateVecIndex 生成，mask = clamp(列下标 - 行下标, 0, 1)。
        LocalTensor<int32_t> rowIdx = batchBroadA_.ReinterpretCast<int32_t>();
        LocalTensor<int32_t> rowBase = batchBroadB_.ReinterpretCast<int32_t>();
        LocalTensor<int32_t> diff = batchBroadA_[INVERSE_SHAPE * INVERSE_SHAPE].ReinterpretCast<int32_t>();
        const int32_t maskCount = INVERSE_SHAPE * INVERSE_SHAPE;
        CreateVecIndex<int32_t>(diff, static_cast<int32_t>(0), maskCount); // diff = idx = j * 32 + t
        PipeBarrier<PIPE_V>();
        // 行下标 j = idx >> 5，列下标 t = idx - j * 32（不用带符号的移位取低位）
        ShiftRight<int32_t, int32_t>(rowIdx, diff, static_cast<int32_t>(5), maskCount);
        PipeBarrier<PIPE_V>();
        ShiftLeft<int32_t, int32_t>(rowBase, rowIdx, static_cast<int32_t>(5), maskCount);
        PipeBarrier<PIPE_V>();
        Sub(diff, diff, rowBase, maskCount); // diff = t
        PipeBarrier<PIPE_V>();
        Sub(diff, diff, rowIdx, maskCount); // diff = t - j
        PipeBarrier<PIPE_V>();
        Cast(ltUpperMask_, diff, RoundMode::CAST_NONE, maskCount);
        PipeBarrier<PIPE_V>();
        Maxs(ltUpperMask_, ltUpperMask_, static_cast<float>(0.0f), maskCount);
        PipeBarrier<PIPE_V>();
        Mins(ltUpperMask_, ltUpperMask_, static_cast<float>(1.0f), maskCount);
        PipeBarrier<PIPE_V>();
        // 先等向量写完成，再用标量写对角线，避免被 Duplicate 覆盖
        const int32_t identityEvent = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(identityEvent);
        WaitFlag<HardEvent::V_S>(identityEvent);
        for (uint32_t i = 0; i < INVERSE_SHAPE; ++i) {
            identity_.SetValue(i * INVERSE_SHAPE + i, static_cast<float>(1.0f));
        }
        // L 对角块转置 Gather 偏移（向量生成）：a = jl*128 + t*4 + slot ->
        // source = slot*count + t*chunkSize + jl
        {
            constexpr uint32_t G = 1024;
            LocalTensor<int32_t> A = qPrimeUbFloat_.ReinterpretCast<int32_t>();
            LocalTensor<int32_t> B = qPrimeUbFloat_[G].ReinterpretCast<int32_t>();
            LocalTensor<int32_t> C = qPrimeUbFloat_[2 * G].ReinterpretCast<int32_t>();
            LocalTensor<int32_t> D = qPrimeUbFloat_[3 * G].ReinterpretCast<int32_t>();
            LocalTensor<int32_t> go = gatherOffsets_.ReinterpretCast<int32_t>();
            const int32_t count = static_cast<int32_t>(halfChunkSize_ * chunkSize_);
            const int32_t cs = static_cast<int32_t>(chunkSize_);
            CreateVecIndex<int32_t>(A, static_cast<int32_t>(0), G);
            PipeBarrier<PIPE_V>();
            ShiftRight<int32_t, int32_t>(B, A, static_cast<int32_t>(2), G); // jl*32 + t
            PipeBarrier<PIPE_V>();
            ShiftLeft<int32_t, int32_t>(C, B, static_cast<int32_t>(2), G);
            PipeBarrier<PIPE_V>();
            Sub(C, A, C, G); // slot
            PipeBarrier<PIPE_V>();
            ShiftRight<int32_t, int32_t>(D, A, static_cast<int32_t>(7), G); // jl
            PipeBarrier<PIPE_V>();
            ShiftLeft<int32_t, int32_t>(A, D, static_cast<int32_t>(5), G); // jl*32
            PipeBarrier<PIPE_V>();
            Sub(B, B, A, G); // t
            PipeBarrier<PIPE_V>();
            Muls(C, C, count, G); // slot*count
            PipeBarrier<PIPE_V>();
            Muls(B, B, cs, G); // t*chunkSize
            PipeBarrier<PIPE_V>();
            Add(C, C, B, G);
            PipeBarrier<PIPE_V>();
            Add(C, C, D, G);
            PipeBarrier<PIPE_V>();
            ShiftLeft<int32_t, int32_t>(C, C, static_cast<int32_t>(2), G); // bytes
            PipeBarrier<PIPE_V>();
            Adds(go, C, static_cast<int32_t>(0), G);
            PipeBarrier<PIPE_V>();
        }
        int32_t eventID = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventID);
        WaitFlag<HardEvent::S_V>(eventID);
    }

    __aicore__ inline void Init(const GDRStageOneInitParams& initParams, TPipe* pipe,
                                const ChunkGatedDeltaRuleTilingData* tilingData)
    {
        pipe_ = pipe;
        tiling_ = tilingData;
        nk_ = tiling_->nk;
        nv_ = tiling_->nv;
        chunkSize_ = tiling_->chunkSize;
        dk_ = tiling_->dk;
        dv_ = tiling_->dv;
        // 一个 para-batch 的 chunk 数不超过批量求逆缓冲区的 slot 数（当前 tiling 取 4，与之一致）
        paraNum_ = AscendC::Std::min(static_cast<uint32_t>(tiling_->stageOneParaNum), INVERSE_BATCH_SLOTS);
        dkAligned_ = (dk_ + ALIGN_SIZE - 1) / ALIGN_SIZE * ALIGN_SIZE;
        dvAligned_ = (dv_ + ALIGN_SIZE - 1) / ALIGN_SIZE * ALIGN_SIZE;
        scale_ = tiling_->scale;
        coreNum_ = static_cast<uint32_t>(initParams.coreNum);
        cg_ = initParams.cg;
        gOptional_ = initParams.gOptional;
        vRowStride_ = nv_ * dv_;
        numChunk_ = (cg_.length + chunkSize_ - 1) / chunkSize_;
        subBlockIdx_ = GetSubBlockIdx();
        halfChunkSize_ = chunkSize_ / TASK_RATIO;
        subOffset_ = subBlockIdx_ * halfChunkSize_;
        uint32_t physCore = static_cast<uint32_t>(GetBlockIdx());
        ccOffset_ = chunkSize_ * chunkSize_;
        ckOffset_ = chunkSize_ * dk_;
        cvOffset_ = chunkSize_ * dv_;
        bool needConstInit = true;
        if ASCEND_IS_AIV {
            physCore /= TASK_RATIO;
            needConstInit = !(initParams.reuseConstUb && ubConstReady_);
            if (needConstInit) {
                InitLocalBuffers();
                InitGatherBuffer();
            }
        }
        coreIdx_ = physCore - static_cast<uint32_t>(initParams.coreStart);
        SetGlobalTensors(initParams);
        if ASCEND_IS_AIV {
            if (needConstInit) {
                // 本 subblock 负责的 32 行下三角掩码（含对角线），每个 chunk group 搬入一次
                DataCopyExtParams maskInParams{static_cast<uint16_t>(chunkSize_),
                                               static_cast<uint32_t>(chunkSize_ * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> maskPadParams{false, 0, 0, 0};
                DataCopyPad(maskedQktMask_, stageThreeMask_[0], maskInParams, maskPadParams);
                DataCopyExtParams s1MaskParams{static_cast<uint16_t>(halfChunkSize_),
                                               static_cast<uint32_t>(chunkSize_ * sizeof(float)), 0, 0, 0};
                DataCopyPad(stageOneMaskUb_, stageOneMask_[subOffset_ * chunkSize_], s1MaskParams, maskPadParams);
                const int32_t maskEvent = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::MTE2_V));
                SetFlag<HardEvent::MTE2_V>(maskEvent);
                WaitFlag<HardEvent::MTE2_V>(maskEvent);
                ubConstReady_ = true;
            }
        }
    }

    __aicore__ inline void Process()
    {
        uint32_t totalChunk = nv_ * numChunk_;
        uint32_t tailChunkNum = totalChunk / coreNum_;  // tail核处理的块数
        uint32_t formerChunkNum = tailChunkNum + 1;     // former核处理的块数
        uint32_t formerCoreNum = totalChunk % coreNum_; // former核数量
        uint32_t start;
        uint32_t end;
        if (coreIdx_ < formerCoreNum) {
            start = coreIdx_ * formerChunkNum;
            end = start + formerChunkNum;
        } else {
            start = formerCoreNum * formerChunkNum + (coreIdx_ - formerCoreNum) * tailChunkNum;
            end = start + tailChunkNum;
        }

        for (uint32_t taskId = start; taskId < end; taskId += paraNum_) {
            uint32_t curParaNum = paraNum_ < end - taskId ? paraNum_ : end - taskId;
            // 获取每个chunk有效长度
            for (uint32_t i = 0; i < curParaNum; ++i) {
                uint32_t curTaskId = taskId + i;
                uint64_t curNId = curTaskId % nv_;
                uint64_t curCgId = curTaskId / nv_;
                SetChunkOffset(i, curNId, curCgId);
            }
            ProcessParaChunk(curParaNum);
        }
    }

private:
    // ----------------------------------------------------------
    // SetChunkOffset
    //   curNId  : head 编号 (Nv 维度)
    //   curCgId : CG 内的 chunk 编号 (0 ~ CG_CHUNKS-1)
    // ----------------------------------------------------------
    __aicore__ inline void SetChunkOffset(uint64_t id, uint64_t curNId, uint64_t curCgId)
    {
        validLenBatch_[id] = chunkSize_;
        // 尾chunk处理
        if (curCgId == numChunk_ - 1 && cg_.length % chunkSize_ != 0) {
            validLenBatch_[id] = cg_.length % chunkSize_;
        }
        if (validLenBatch_[id] < halfChunkSize_) {
            subValidLenBatch_[id] = (subBlockIdx_ == 0) ? validLenBatch_[id] : 0;
        } else {
            subValidLenBatch_[id] = (subBlockIdx_ == 0) ? halfChunkSize_ : validLenBatch_[id] - halfChunkSize_;
        }
        // offset
        uint64_t cgLenPad = (cg_.length + chunkSize_ - 1) / chunkSize_ * chunkSize_;
        chunkRowBase_[id] = curNId * cgLenPad + curCgId * chunkSize_;
        if (useFullGB_) {
            transRowBase_[id] = curNId * static_cast<uint64_t>(gbRowStride_) + cg_.startPos + curCgId * chunkSize_;
        } else {
            transRowBase_[id] = chunkRowBase_[id];
        }
        if (useQKTrans_) {
            const uint64_t keyHead = curNId * nk_ / nv_;
            const uint64_t globalRow = cg_.startPos + curCgId * chunkSize_;
            qkTransRowBase_[id] = keyHead * (2 * static_cast<uint64_t>(gbRowStride_)) + 2 * globalRow;
        }

        chunkStartRowBatch_[id] = cg_.startPos + curCgId * chunkSize_;
        nIdBatch_[id] = curNId;
        bgOffsetBatch_[id] = chunkStartRowBatch_[id] * nv_ + curNId;
    }

    __aicore__ inline void ProcessParaChunk(int32_t curParaNum)
    {
        if ASCEND_IS_AIC {
            ParaChunkAIC(curParaNum);
        }
        if ASCEND_IS_AIV {
            ParaChunkAIV(curParaNum);
        }
    }

    __aicore__ inline void ParaChunkAIC(int32_t curParaNum)
    {
        AscendC::CrossCoreWaitFlag(0x9); // 同步0
        // key @ key.transpose(-1,-2)，整块 chunk 时将 query@key^T 与 key@key^T 合并为一次 matmul
        for (uint32_t i = 0; i < curParaNum; ++i) {
            if (useStackQK_ && validLenBatch_[i] == chunkSize_) {
                auto qkSlice = qTransGm_[qkTransRowBase_[i] * dk_];
                auto keySlice = qTransGm_[(qkTransRowBase_[i] + chunkSize_) * dk_];
                auto outStack = queryConGm_[i * ckOffset_];
                AICProcess(qkSlice, keySlice, outStack,
                           {2 * chunkSize_, chunkSize_, dk_, 2 * chunkSize_, chunkSize_, dk_}, true);
            } else if (useQKTrans_) {
                auto keySlice = qTransGm_[(qkTransRowBase_[i] + chunkSize_) * dk_];
                AICProcess(keySlice, keySlice, kkWsGm_[i * ccOffset_],
                           {chunkSize_, chunkSize_, dk_, chunkSize_, chunkSize_, dk_}, true);
            } else {
                AICProcess(keyConGm_[i * ckOffset_], keyConGm_[i * ckOffset_], kkWsGm_[i * ccOffset_],
                           {chunkSize_, chunkSize_, dk_, chunkSize_, chunkSize_, dk_}, true);
            }
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(0x8); // 同步1

        // query @ key.transpose(-1,-2)   stage1 out（合并 matmul 已完成，仅尾块补算）
        for (uint32_t i = 0; i < curParaNum; ++i) {
            if (useStackQK_ && validLenBatch_[i] == chunkSize_) {
                continue;
            }
            if (useQKTrans_) {
                auto querySlice = qTransGm_[qkTransRowBase_[i] * dk_];
                auto keySlice = qTransGm_[(qkTransRowBase_[i] + chunkSize_) * dk_];
                AICProcess(querySlice, keySlice, outQkGm_[chunkRowBase_[i] * chunkSize_],
                           {validLenBatch_[i], validLenBatch_[i], dk_, validLenBatch_[i], validLenBatch_[i], dk_},
                           true);
            } else {
                AICProcess(
                    queryConGm_[i * ckOffset_], keyConGm_[i * ckOffset_], outQkGm_[chunkRowBase_[i] * chunkSize_],
                    {validLenBatch_[i], validLenBatch_[i], dk_, validLenBatch_[i], validLenBatch_[i], dk_}, true);
            }
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(0xA); // 同步5
        AscendC::CrossCoreWaitFlag(0x7);               // 同步2

        // 求逆左下角矩阵
        for (uint32_t i = 0; i < curParaNum; ++i) {
            AttnInverseMMCompute(i * ccOffset_);
        }
        AscendC::CrossCoreWaitFlag(0x6); // 同步3

        // attn @ k_cumdecay
        for (uint32_t i = 0; i < curParaNum; ++i) {
            AICProcess(attnWsGm_[i * ccOffset_], gBKWsGm_[i * ckOffset_], outKCumdecayGm_[chunkRowBase_[i] * dk_],
                       {chunkSize_, dk_, chunkSize_, chunkSize_, dk_, chunkSize_});
        }
        AscendC::CrossCoreWaitFlag(0x5); // 同步4

        // attn @ v_beta    stage1 out
        for (uint32_t i = 0; i < curParaNum; ++i) {
            AICProcess(attnWsGm_[i * ccOffset_], vBetaWsGm_[i * cvOffset_], outVInnerGm_[chunkRowBase_[i] * dv_],
                       {chunkSize_, dv_, chunkSize_, chunkSize_, dv_, chunkSize_});
        }
    }

    __aicore__ inline void ParaChunkAIV(int32_t curParaNum)
    {
        // 获取连续QK（已全序列预转置时直接跳过）
        if (!useQKTrans_) {
            for (uint32_t i = 0; i < curParaNum; ++i) {
                uint64_t subRow = chunkStartRowBatch_[i] + subOffset_;
                uint64_t qk_base = subRow * nk_ * dk_ + nIdBatch_[i] * nk_ / nv_ * dk_;
                uint64_t wsOffset_ = i * ckOffset_ + subOffset_ * dk_;
                outKgGm_ = outKgBaseGm_[chunkRowBase_[i] * dk_];
                QKPreProcess(queryGm_[qk_base], queryConGm_[wsOffset_], outKgGm_, subValidLenBatch_[i]);
                QKPreProcess(keyGm_[qk_base], keyConGm_[wsOffset_], outKgGm_, subValidLenBatch_[i], true);
            }
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0x9); // 同步0
        if (gOptional_) {
            if (useGBTrans_) {
                GCumExpBatchContig(curParaNum);
            } else {
                for (uint32_t i = 0; i < curParaNum; ++i) {
                    GCumExpCompute(gGm_[bgOffsetBatch_[i]], outGCumExpGm_[chunkRowBase_[i]],
                                   gCumSumUbFloat_[i * chunkSize_], gCumExpUbFloat_[i * chunkSize_], validLenBatch_[i]);
                }
            }
            for (uint32_t i = 0; i < curParaNum; ++i) {
                // attn_1 = (g_cum_exp[:None] / g_cum_exp[None,:]) * mask
                // 只生成本 subblock 负责的 32 行 gamma，紧凑存放到 batchGamma_ 的第 i 个 slot
                GammaCompute(i, gCumSumUbFloat_[i * chunkSize_]);
            }
        }

        for (uint32_t i = 0; i < curParaNum; ++i) {
            uint64_t betaUbOffset = i * halfChunkSize_;
            if (useGBTrans_) {
                BetaCopyInContig(betaTransGm_[transRowBase_[i] + subOffset_], betaUbFloat_[betaUbOffset]);
            } else {
                BetaCopyInWithStride(betaGm_[bgOffsetBatch_[i]], betaUbFloat_[betaUbOffset], subValidLenBatch_[i]);
            }
        }
        AscendC::CrossCoreWaitFlag(0x8); // 同步1

        // attn_1 = kkt * beta * gamma，本 para-batch 的各 chunk 的 L tile 先全部生成，
        // 再对最多 4 个 chunk 的 32x32 对角块一次性做前代求逆（各 chunk 的同名向量指令合并执行）
        if (gOptional_) {
            BuildBatchLAll(curParaNum);
            if (curParaNum < INVERSE_BATCH_SLOTS) {
                Duplicate(batchL_[curParaNum * halfChunkSize_ * chunkSize_], static_cast<float>(0.0f),
                          (INVERSE_BATCH_SLOTS - curParaNum) * halfChunkSize_ * chunkSize_);
                PipeBarrier<PIPE_V>();
            }
        } else {
            for (uint32_t i = 0; i < curParaNum; ++i) {
                BuildBatchL(i, betaUbFloat_[i * halfChunkSize_]);
            }
            for (uint32_t i = curParaNum; i < INVERSE_BATCH_SLOTS; ++i) {
                // 不足 4 个 chunk 时把空 slot 清零，求逆结果不会被使用
                Duplicate(batchL_[i * halfChunkSize_ * chunkSize_], static_cast<float>(0.0f),
                          halfChunkSize_ * chunkSize_);
                PipeBarrier<PIPE_V>();
            }
        }
        BatchedInverse(curParaNum);
        StoreInverseTiles(curParaNum);
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0x7); // 同步2

        // 前两个 slot 的 batchGamma_（valueUbFloat_ 前半）在求逆后仍保留，
        // 在 VBeta/QPrime 覆盖 valueUbFloat_ 之前直接复用 gamma 计算 masked qkt
        AscendC::CrossCoreWaitFlag(0xA); // 同步5
        for (uint32_t i = 0; i < curParaNum; ++i) {
            if (gOptional_ && validLenBatch_[i] == chunkSize_ && i < 2) {
                auto qktSrc = useStackQK_ ? queryConGm_[i * ckOffset_] : outQkGm_[chunkRowBase_[i] * chunkSize_];
                auto qktDst = outQkGm_[chunkRowBase_[i] * chunkSize_];
                MaskedQKTGamma(i, qktSrc, qktDst);
            }
        }

        for (uint32_t i = 0; i < curParaNum; ++i) {
            // kg = key * (g_cum_exp[-1, None] / g_cum_exp)[..., None]
            // k_cumdecay = -1.0 * k * beta * g_cum_exp
            outKgGm_ = outKgBaseGm_[chunkRowBase_[i] * dk_];
            uint64_t wsOffset_ = i * ckOffset_ + subOffset_ * dk_;
            auto keySrc =
                useQKTrans_ ? kTransGm_[(qkTransRowBase_[i] + chunkSize_ + subOffset_) * dk_] : keyConGm_[wsOffset_];
            GBKCompute(gBKWsGm_[i * ckOffset_], outKgGm_, betaUbFloat_[i * halfChunkSize_],
                       gCumSumUbFloat_[i * chunkSize_], gCumExpUbFloat_[i * chunkSize_], keySrc);
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0x6); // 同步3

        for (uint32_t i = 0; i < curParaNum; ++i) {
            // v_beta = value * beta.unsqueeze(-1)  # (C, Dv)
            uint64_t betaUbOffset = i * halfChunkSize_;
            uint64_t vOffset = chunkStartRowBatch_[i] * vRowStride_ + nIdBatch_[i] * dv_;
            uint64_t valueUbOffset = i * chunkSize_ * maxLen_;
            VBetaCompute(valueGm_[vOffset], vBetaWsGm_[i * cvOffset_], betaUbFloat_[betaUbOffset],
                         valueUbFloat_[valueUbOffset], subValidLenBatch_[i]);
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(0x5); // 同步4

        for (uint32_t i = 0; i < curParaNum; ++i) {
            // q_prime = query * scale_ * g_cum_exp[:, None]  # (C, Dk)
            uint64_t wsOffset_ = i * ckOffset_ + subOffset_ * dk_;
            auto qSrc = useQKTrans_ ? qTransGm_[(qkTransRowBase_[i] + subOffset_) * dk_] : queryConGm_[wsOffset_];
            QPrimeCompute(outQPrimeGm_[chunkRowBase_[i] * dk_], gCumSumUbFloat_[i * chunkSize_],
                          gCumExpUbFloat_[i * chunkSize_], qSrc);
        }
        // masked qkt 原在 stage3 由 AIV 逐 tile 计算并与 AIC 握手；这里在 stage1 末尾一次算完，
        // 就地写回 qkt workspace，stage3 只剩 AIC 的 matmul。
        for (uint32_t i = 0; i < curParaNum; ++i) {
            if (gOptional_ && validLenBatch_[i] == chunkSize_ && i < 2) {
                continue;
            }
            auto qktDst = outQkGm_[chunkRowBase_[i] * chunkSize_];
            if (useStackQK_ && validLenBatch_[i] == chunkSize_) {
                MaskedQKT(queryConGm_[i * ckOffset_], qktDst, gCumSumUbFloat_[i * chunkSize_], validLenBatch_[i]);
            } else {
                MaskedQKT(qktDst, qktDst, gCumSumUbFloat_[i * chunkSize_], validLenBatch_[i]);
            }
        }
    }
    __aicore__ inline void MaskedQKTGamma(uint32_t slot, GlobalTensor<bfloat16_t> qktSrcGm,
                                          GlobalTensor<bfloat16_t> qktDstGm)
    {
        const uint32_t rows = halfChunkSize_;
        const uint32_t count = rows * chunkSize_;
        LocalTensor<float> gammaWork = batchBroadA_;
        LocalTensor<float> diagMask = batchBroadA_[count];
        LocalTensor<float> qktFp32 = valueUbFloat_[6 * chunkSize_ * halfChunkSize_];
        LocalTensor<float> gammaSrc = batchGamma_[slot * count];
        LocalTensor<bfloat16_t> qktBf16 = inQueue_.AllocTensor<bfloat16_t>();
        DataCopyPadExtParams<bfloat16_t> padParams{false, 0, 0, 0};
        DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(chunkSize_ * sizeof(bfloat16_t)),
                                   0, 0, 0};
        DataCopyPad(qktBf16, qktSrcGm[subOffset_ * chunkSize_], inParams, padParams);
        inQueue_.EnQue(qktBf16);
        qktBf16 = inQueue_.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> outBf16 = outQueue_.AllocTensor<bfloat16_t>();
        Cast(qktFp32, qktBf16, RoundMode::CAST_NONE, count);
        Muls(qktFp32, qktFp32, scale_, count);
        Sub(diagMask, maskedQktMask_[subOffset_ * chunkSize_], stageOneMaskUb_, count);
        PipeBarrier<PIPE_V>();
        Add(gammaWork, gammaSrc, diagMask, count);
        PipeBarrier<PIPE_V>();
        Mul(qktFp32, qktFp32, gammaWork, count);
        Cast(outBf16, qktFp32, RoundMode::CAST_RINT, count);
        outQueue_.EnQue(outBf16);
        outBf16 = outQueue_.DeQue<bfloat16_t>();
        DataCopyExtParams outParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(chunkSize_ * sizeof(bfloat16_t)),
                                    0, 0, 0};
        DataCopyPad(qktDstGm[subOffset_ * chunkSize_], outBf16, outParams);
        outQueue_.FreeTensor(outBf16);
        inQueue_.FreeTensor(qktBf16);
    }

    // M = tril(scale * (Q@K^T) * exp(G_i - G_j))，只算本 subblock 负责的行（token 下标 [subOffset_, subOffset_+32)）。
    // 运算顺序与原 stage3 实现保持一致，结果逐位相同。
    __aicore__ inline void MaskedQKT(GlobalTensor<bfloat16_t> srcQktGm, GlobalTensor<bfloat16_t> dstQktGm,
                                     LocalTensor<float> gCumSumUbFloat, uint32_t validRows)
    {
        // 整块：两个 subblock 各处理 32 行，结果按行距 chunkSize 就地写回 qkt tile。
        // 尾块（有效行数 < 64）：Q@K^T 由 Cube 按行距 validRows 紧凑写出，结果也要按紧凑行距存放，由 subblock 0
        // 独自处理全部有效行。不能让两个 subblock 分摊：就地写回时行距变大，会覆盖另一个 subblock 尚未读取的输入。
        const bool isTail = validRows != chunkSize_;
        const uint32_t rows =
            isTail ? validRows :
                     (validRows > subOffset_ ? AscendC::Std::min(validRows - subOffset_, halfChunkSize_) : 0);
        if (rows == 0 || (isTail && subOffset_ != 0)) {
            return;
        }
        // 尾块结果的行距：validRows 按 16 个 BF16（32B）向上取整，补齐的列为 0，矩阵乘的 K 取该行距
        const uint32_t pitch = isTail ? (validRows + ALIGN_SIZE - 1) / ALIGN_SIZE * ALIGN_SIZE : chunkSize_;
        const uint32_t count = rows * chunkSize_;
        // 两个 [rows, C] 的 fp32 临时区，复用此时空闲的 valueUbFloat_ 缓冲
        LocalTensor<float> gamma = valueUbFloat_[0];
        LocalTensor<float> qktFp32 = valueUbFloat_[chunkSize_ * maxLen_];
        if (gOptional_) {
            uint32_t dstShape[2] = {rows, chunkSize_};
            uint32_t rowShape[2] = {rows, 1};
            uint32_t colShape[2] = {1, chunkSize_};
            Broadcast<float, BROADCAST_AXIS, 1>(gamma, gCumSumUbFloat[subOffset_], dstShape, rowShape);
            Broadcast<float, BROADCAST_AXIS, 0>(qktFp32, gCumSumUbFloat, dstShape, colShape);
            PipeBarrier<PIPE_V>();
            Sub(gamma, gamma, qktFp32, count);
            PipeBarrier<PIPE_V>();
            Mul(gamma, gamma, maskedQktMask_[subOffset_ * chunkSize_], count);
            PipeBarrier<PIPE_V>();
            Exp<float, 0, true>(gamma, gamma, count);
            PipeBarrier<PIPE_V>();
        } else {
            Duplicate(gamma, static_cast<float>(1.0f), count);
            PipeBarrier<PIPE_V>();
        }

        // 读入 Q@K^T：整块行距为 chunkSize，尾块行距为 validRows。读入 UB 后统一按行距 chunkSize 排放；
        // 尾块每行补齐到 32B 的部分先清零，避免补齐区的残留数据参与后续乘法。
        const uint32_t qktPitch = isTail ? validRows : chunkSize_;
        const uint32_t paddedPitch = (qktPitch + ALIGN_SIZE - 1) / ALIGN_SIZE * ALIGN_SIZE;
        DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(qktPitch * sizeof(bfloat16_t)), 0,
                                   static_cast<uint32_t>((chunkSize_ - paddedPitch) * sizeof(bfloat16_t) / BLOCK_SIZE),
                                   0};
        DataCopyPadExtParams<bfloat16_t> inPadParams{false, 0, 0, 0};
        LocalTensor<bfloat16_t> qktBf16 = inQueue_.AllocTensor<bfloat16_t>();
        if (isTail) {
            Duplicate(qktBf16, static_cast<bfloat16_t>(0), count);
            const int32_t zeroEvent = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::V_MTE2));
            SetFlag<HardEvent::V_MTE2>(zeroEvent);
            WaitFlag<HardEvent::V_MTE2>(zeroEvent);
        }
        DataCopyPad(qktBf16, srcQktGm[subOffset_ * qktPitch], inParams, inPadParams);
        inQueue_.EnQue(qktBf16);
        qktBf16 = inQueue_.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> outBf16 = outQueue_.AllocTensor<bfloat16_t>();
        Cast(qktFp32, qktBf16, RoundMode::CAST_NONE, count);
        Muls(qktFp32, qktFp32, scale_, count);
        Mul(qktFp32, qktFp32, gamma, count);
        // 乘下三角掩码
        Mul(qktFp32, qktFp32, maskedQktMask_[subOffset_ * chunkSize_], count);
        Cast(outBf16, qktFp32, RoundMode::CAST_RINT, count);
        outQueue_.EnQue(outBf16);
        outBf16 = outQueue_.DeQue<bfloat16_t>();
        // 写出：每行取前 pitch 个元素。整块时 pitch = chunkSize；尾块时超出 validRows 的列已被 mask 置 0。
        DataCopyExtParams outParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(pitch * sizeof(bfloat16_t)),
                                    static_cast<uint32_t>((chunkSize_ - pitch) * sizeof(bfloat16_t) / BLOCK_SIZE), 0,
                                    0};
        DataCopyPad(dstQktGm[subOffset_ * pitch], outBf16, outParams);
        outQueue_.FreeTensor(outBf16);
        inQueue_.FreeTensor(qktBf16);
    }

    __aicore__ inline void QKPreProcess(const GlobalTensor<bfloat16_t>& srcGm, const GlobalTensor<bfloat16_t>& dstGm,
                                        const GlobalTensor<bfloat16_t>& outKgGm, uint32_t subValidRows,
                                        bool kgFlag = false)
    {
        // copyOut
        auto tmpTensor = outQueue_.AllocTensor<bfloat16_t>();
        if (subValidRows > 0) {
            // copyIn
            DataCopyInBf16WithStride(subValidRows, dk_, srcGm, nk_ * dk_);
            LocalTensor<bfloat16_t> bf16Tensor = inQueue_.DeQue<bfloat16_t>();
            DataCopy(tmpTensor, bf16Tensor, subValidRows * dkAligned_);
            inQueue_.FreeTensor(bf16Tensor);
        }

        if (subValidRows < halfChunkSize_) {
            Duplicate(tmpTensor[subValidRows * dkAligned_], static_cast<bfloat16_t>(0.0f),
                      (halfChunkSize_ - subValidRows) * dkAligned_);
            PipeBarrier<PIPE_V>();
        }
        outQueue_.EnQue(tmpTensor);
        tmpTensor = outQueue_.DeQue<bfloat16_t>();

        uint32_t srcStride = (dkAligned_ - dk_) * sizeof(bfloat16_t) / BLOCK_SIZE;
        DataCopyExtParams outParams{static_cast<uint16_t>(halfChunkSize_),
                                    static_cast<uint32_t>(dk_ * sizeof(bfloat16_t)), srcStride, 0, 0};
        DataCopyPad(dstGm, tmpTensor, outParams);
        if (!gOptional_ && kgFlag) {
            DataCopyPad(outKgGm[subOffset_ * dk_], tmpTensor, outParams);
        }
        outQueue_.FreeTensor(tmpTensor);
    }

    __aicore__ inline void GCumExpBatchContig(uint32_t curParaNum)
    {
        LocalTensor<float> gIn = inQueue_.AllocTensor<float>();
        DataCopyParams inParams{static_cast<uint16_t>(1),
                                static_cast<uint16_t>(chunkSize_ * sizeof(float) / BLOCK_SIZE), 0, 0};
        for (uint32_t i = 0; i < curParaNum; ++i) {
            DataCopy(gIn[i * chunkSize_], gTransGm_[transRowBase_[i]], inParams);
        }
        inQueue_.EnQue(gIn);
        gIn = inQueue_.DeQue<float>();
        // 多 slot 合并一次 CumSum/Exp，减少逐 chunk 的向量指令与同步开销
        CumSumInfo cumSumInfo{curParaNum, chunkSize_};
        CumSum<float>(gCumSumUbFloat_, gCumUbFloat_, gIn, cumSumInfo);
        PipeBarrier<PIPE_V>();
        inQueue_.FreeTensor(gIn);
        Exp<float, 0, true>(gCumExpUbFloat_, gCumSumUbFloat_, curParaNum * chunkSize_);
        PipeBarrier<PIPE_V>();
        if (subBlockIdx_ == 0) {
            DataCopyExtParams outParams{static_cast<uint16_t>(1), 0, 0, 0, 0};
            for (uint32_t i = 0; i < curParaNum; ++i) {
                auto tmpOut = gOutQueue_.AllocTensor<float>();
                DataCopy(tmpOut, gCumSumUbFloat_[i * chunkSize_], chunkSize_);
                gOutQueue_.EnQue(tmpOut);
                tmpOut = gOutQueue_.DeQue<float>();
                outParams.blockLen = static_cast<uint32_t>(validLenBatch_[i] * sizeof(float));
                DataCopyPad(outGCumExpGm_[chunkRowBase_[i]], tmpOut, outParams);
                gOutQueue_.FreeTensor(tmpOut);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void GCumExpComputeContig(const GlobalTensor<float> src, const GlobalTensor<float> dst,
                                                LocalTensor<float> gCumSumUbFloat, LocalTensor<float> gCumExpUbFloat,
                                                uint32_t validLen)
    {
        DataCopyParams inParams{static_cast<uint16_t>(1),
                                static_cast<uint16_t>(chunkSize_ * sizeof(float) / BLOCK_SIZE), 0, 0};
        LocalTensor<float> gIn = inQueue_.AllocTensor<float>();
        DataCopy(gIn, src, inParams);
        inQueue_.EnQue(gIn);
        gIn = inQueue_.DeQue<float>();
        uint32_t outer = 1;
        uint32_t inner = chunkSize_;
        CumSumInfo cumSumInfo{outer, inner};
        CumSum<float>(gCumSumUbFloat, gCumUbFloat_, gIn, cumSumInfo);
        PipeBarrier<PIPE_V>();
        inQueue_.FreeTensor(gIn);
        // Exp计算
        Exp<float, 0, true>(gCumExpUbFloat, gCumSumUbFloat, chunkSize_);
        PipeBarrier<PIPE_V>();

        if (subBlockIdx_ == 0) {
            auto tmpOut = gOutQueue_.AllocTensor<float>();
            DataCopy(tmpOut, gCumSumUbFloat, chunkSize_);
            gOutQueue_.EnQue(tmpOut);
            tmpOut = gOutQueue_.DeQue<float>();
            DataCopyExtParams params{static_cast<uint16_t>(1), static_cast<uint32_t>(validLen * sizeof(float)), 0, 0,
                                     0};
            DataCopyPad(dst, tmpOut, params);
            gOutQueue_.FreeTensor(tmpOut);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void GCumExpCompute(const GlobalTensor<float> src, const GlobalTensor<float> dst,
                                          LocalTensor<float> gCumSumUbFloat, LocalTensor<float> gCumExpUbFloat,
                                          uint32_t validLen)
    {
        // Copy g
        GCopyInWithStride(src, validLen);
        // CumSum计算
        uint32_t outer = 1;
        uint32_t inner = chunkSize_;
        CumSumInfo cumSumInfo{outer, inner};
        CumSum<float>(gCumSumUbFloat, gCumUbFloat_, gCumUbFloat_, cumSumInfo);
        PipeBarrier<PIPE_V>();
        // Exp计算
        Exp<float, 0, true>(gCumExpUbFloat, gCumSumUbFloat, chunkSize_);
        PipeBarrier<PIPE_V>();

        if (subBlockIdx_ == 0) {
            auto tmpOut = gOutQueue_.AllocTensor<float>();
            DataCopy(tmpOut, gCumSumUbFloat, chunkSize_);
            gOutQueue_.EnQue(tmpOut);
            tmpOut = gOutQueue_.DeQue<float>();
            DataCopyExtParams params{static_cast<uint16_t>(1), static_cast<uint32_t>(validLen * sizeof(float)), 0, 0,
                                     0};
            DataCopyPad(dst, tmpOut, params);
            gOutQueue_.FreeTensor(tmpOut);
        }
        PipeBarrier<PIPE_V>();
    }

    // gamma = exp(G_i - G_j) * mask，只算本 subblock 负责的行，写入 batchGamma_ 的第 slot 个 slot（[32, 64] fp32）。
    // 运算与原来对全部 64 行的计算逐元素相同，因此数值逐位一致。
    __aicore__ inline void GammaCompute(uint32_t slot, LocalTensor<float> gCumSumUbFloat)
    {
        const uint32_t rows = halfChunkSize_;
        const uint32_t count = rows * chunkSize_;
        LocalTensor<float> gamma = batchGamma_[slot * count];
        uint32_t divShape[2] = {rows, chunkSize_};
        uint32_t gShape[2] = {rows, 1};
        uint32_t gTransShape[2] = {1, chunkSize_};
        Broadcast<float, BROADCAST_AXIS, 1>(batchBroadA_, gCumSumUbFloat[subOffset_], divShape, gShape);
        Broadcast<float, BROADCAST_AXIS, 0>(batchBroadB_, gCumSumUbFloat, divShape, gTransShape);
        PipeBarrier<PIPE_V>();
        // div
        Sub(gamma, batchBroadA_, batchBroadB_, count);
        PipeBarrier<PIPE_V>();
        // mask  1
        Mul(gamma, gamma, stageOneMaskUb_, count);
        PipeBarrier<PIPE_V>();
        // exp
        Exp<float, 0, true>(gamma, gamma, count);
        PipeBarrier<PIPE_V>();
        // mask  2
        Mul(gamma, gamma, stageOneMaskUb_, count);
        PipeBarrier<PIPE_V>();
    }

    // 批量生成 para-batch 内各 slot 的 L tile：一次读入 kk 缓存块并向量化乘 beta/gamma
    __aicore__ inline void BuildBatchLAll(uint32_t curParaNum)
    {
        const uint32_t count = halfChunkSize_ * chunkSize_;
        LocalTensor<bfloat16_t> kkIn = inQueue_.AllocTensor<bfloat16_t>();
        DataCopyExtParams inParams{static_cast<uint16_t>(1), static_cast<uint32_t>(count * sizeof(bfloat16_t)), 0, 0,
                                   0};
        DataCopyPadExtParams<bfloat16_t> padParams{false, 0, 0, 0};
        for (uint32_t i = 0; i < curParaNum; ++i) {
            if (useStackQK_ && validLenBatch_[i] == chunkSize_) {
                const uint64_t kkOff = i * ckOffset_ + chunkSize_ * chunkSize_ + subOffset_ * chunkSize_;
                DataCopyPad(kkIn[i * count], queryConGm_[kkOff], inParams, padParams);
            } else {
                DataCopyPad(kkIn[i * count], kkWsGm_[i * ccOffset_][subOffset_ * chunkSize_], inParams, padParams);
            }
        }
        inQueue_.EnQue(kkIn);
        kkIn = inQueue_.DeQue<bfloat16_t>();
        Cast(batchL_, kkIn, RoundMode::CAST_NONE, curParaNum * count);
        PipeBarrier<PIPE_V>();
        inQueue_.FreeTensor(kkIn);
        const uint32_t rowsAll = curParaNum * halfChunkSize_;
        uint32_t dstShape[2] = {rowsAll, chunkSize_};
        uint32_t srcShape[2] = {rowsAll, 1};
        Broadcast<float, BROADCAST_AXIS, 1>(batchBroadA_, betaUbFloat_, dstShape, srcShape);
        PipeBarrier<PIPE_V>();
        Mul(batchL_, batchL_, batchBroadA_, curParaNum * count);
        PipeBarrier<PIPE_V>();
        Mul(batchL_, batchL_, batchGamma_, curParaNum * count);
        PipeBarrier<PIPE_V>();
    }

    // 生成本 subblock 负责的 32 行 L tile：attn_1 = kkt * beta * gamma（无 g 时乘下三角 mask），写入 batchL_[slot]。
    // 乘法顺序与原 KKBetaCompute + InverseCompute 一致。
    __aicore__ inline void BuildBatchL(uint32_t slot, LocalTensor<float> betaUbFloat)
    {
        const uint32_t count = halfChunkSize_ * chunkSize_;
        uint64_t kkBeginOffset = subOffset_ * chunkSize_;
        DataCopyInBf16(count, kkWsGm_[slot * ccOffset_][kkBeginOffset]);
        auto bf16Local = inQueue_.DeQue<bfloat16_t>();
        Cast(kkLocal_, bf16Local, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        inQueue_.FreeTensor(bf16Local);

        uint32_t betaShape[2] = {halfChunkSize_, 1};
        uint32_t kkShape[2] = {halfChunkSize_, chunkSize_};
        // beta 广播临时区复用 batchBroadA_（gamma 计算已结束），不能与 kkLocal_ 同址
        Broadcast<float, BROADCAST_AXIS, 1>(batchBroadA_, betaUbFloat, kkShape, betaShape);
        PipeBarrier<PIPE_V>();
        Mul(batchBroadA_, kkLocal_, batchBroadA_, count);
        PipeBarrier<PIPE_V>();
        LocalTensor<float> tile = batchL_[slot * count];
        if (gOptional_) {
            Mul(tile, batchBroadA_, batchGamma_[slot * count], count);
        } else {
            Mul(tile, batchBroadA_, stageOneMaskUb_, count);
        }
        PipeBarrier<PIPE_V>();
    }

    // 生成 L 对角块的转置 batchLT_[slot]（[32, 32] fp32，行 j 对应 L 的列、列 t 对应 L 的行）。
    // K@K^T 对称，所以 KKT[j][t] 直接按行主序读取；元素值为 KKT[j][t] * beta[t] * exp(G[t] - G[j])，
    // 并用严格上三角 mask 压掉 t <= j 的部分（对应 L 的上三角为 0）。乘法顺序与 L tile 相同。
    __aicore__ inline void BuildBatchLT(uint32_t slot, LocalTensor<float> betaUbFloat,
                                        LocalTensor<float> gCumSumUbFloat)
    {
        const uint32_t rows = halfChunkSize_;
        const uint32_t count = rows * rows;
        // KKT 对角块：32 行，每行 32 个 bf16（64B），源行间距 128B
        // DataCopyPad 的 srcStride 以字节为单位：每行读完 64B 后跳过本 subblock 之外的 32 列（64B）
        DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(rows * sizeof(bfloat16_t)),
                                   static_cast<uint32_t>((chunkSize_ - rows) * sizeof(bfloat16_t)), 0, 0};
        DataCopyPadExtParams<bfloat16_t> inPadParams{false, 0, 0, 0};
        LocalTensor<bfloat16_t> kkBlock = inQueue_.AllocTensor<bfloat16_t>();
        if (useStackQK_ && validLenBatch_[slot] == chunkSize_) {
            const uint64_t kkOff = slot * ckOffset_ + chunkSize_ * chunkSize_ + subOffset_ * chunkSize_ + subOffset_;
            DataCopyPad(kkBlock, queryConGm_[kkOff], inParams, inPadParams);
        } else {
            DataCopyPad(kkBlock, kkWsGm_[slot * ccOffset_][subOffset_ * chunkSize_ + subOffset_], inParams,
                        inPadParams);
        }
        inQueue_.EnQue(kkBlock);
        kkBlock = inQueue_.DeQue<bfloat16_t>();
        Cast(kkLocal_, kkBlock, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        inQueue_.FreeTensor(kkBlock);

        uint32_t divShape[2] = {rows, rows};
        uint32_t colShape[2] = {1, rows};
        uint32_t rowShape[2] = {rows, 1};
        // 先在 batchCol_ 临时区算出一个 slot 的 [j][t]，再按 [j][t][slot] 写入 batchLT_
        LocalTensor<float> lt = batchCol_;
        if (gOptional_) {
            // exp(G[t] - G[j])：列方向广播 G[t]，行方向广播 G[j]
            Broadcast<float, BROADCAST_AXIS, 0>(batchBroadA_, gCumSumUbFloat[subOffset_], divShape, colShape);
            Broadcast<float, BROADCAST_AXIS, 1>(batchBroadB_, gCumSumUbFloat[subOffset_], divShape, rowShape);
            PipeBarrier<PIPE_V>();
            Sub(batchBroadA_, batchBroadA_, batchBroadB_, count);
            PipeBarrier<PIPE_V>();
            Mul(batchBroadA_, batchBroadA_, ltUpperMask_, count);
            PipeBarrier<PIPE_V>();
            Exp<float, 0, true>(batchBroadA_, batchBroadA_, count);
            PipeBarrier<PIPE_V>();
            Mul(batchBroadA_, batchBroadA_, ltUpperMask_, count);
            PipeBarrier<PIPE_V>();
        }
        // beta 按列广播（转置后 beta[t] 位于列方向）
        Broadcast<float, BROADCAST_AXIS, 0>(batchBroadB_, betaUbFloat, divShape, colShape);
        PipeBarrier<PIPE_V>();
        Mul(lt, kkLocal_, batchBroadB_, count);
        PipeBarrier<PIPE_V>();
        if (gOptional_) {
            Mul(lt, lt, batchBroadA_, count);
        } else {
            Mul(lt, lt, ltUpperMask_, count);
        }
        PipeBarrier<PIPE_V>();
        const uint32_t slots = INVERSE_BATCH_SLOTS;
        DataCopyParams toBatchLt(static_cast<uint16_t>(rows), static_cast<uint16_t>(rows / BLOCK_FLOAT_NUM), 0,
                                 static_cast<uint16_t>((slots * rows - rows) / BLOCK_FLOAT_NUM));
        DataCopy(batchLT_[slot * rows], lt, toBatchLt);
        PipeBarrier<PIPE_V>();
    }

    // 对一个 para-batch 内各 chunk 的 32x32 单位下三角阵 (I + L) 求逆（前代法）。
    // 对第 i 行：y_t += L[t][i-1] * x_{i-1} (t >= i)，随后 x_i = e_i - y_i。
    //   batchLT_  : [chunk][j][t]，L 对角块的转置；第 i 步要用的列元素 L[t][i-1] (t >= i) 就是它第 i-1 行的连续一段
    //   batchCol_ : [chunk][t][32]，列元素在行内展开后的乘加操作数
    //   batchY_   : [chunk][t][32]，累加器
    //   batchX_   : [chunk][i][32]，逆矩阵的行
    // 每个 chunk 用一条带 repeat 的向量指令完成本步对全部 t >= i 的更新；chunk 内的乘加顺序与逐 chunk 求逆相同。
    __aicore__ inline void BatchedInverse(uint32_t validSlots)
    {
        (void)validSlots;
        constexpr uint32_t N = INVERSE_SHAPE;
        constexpr uint32_t SLOTS = INVERSE_BATCH_SLOTS;
        // 布局：[N 行][SLOTS][N 列]
        // batchLT_ 布局为 [j][t][slot]，一次 Broadcast 生成全部 slot 的列广播；
        // batchCol_/batchY_/batchX_ 均为 [t][slot][N]，一次 MulAddDst 处理 2 个 slot（64 lane）。
        Duplicate(batchY_, static_cast<float>(0.0), SLOTS * N * N);
        // 直接从 batchL_ 的对角块转置得到 LT（LT[j][t] = L[t][j]），放入 kkLocal_ 的 [j][t][slot]
        for (uint32_t gp = 0; gp < 4; ++gp) {
            const uint32_t baseBytes = (subOffset_ + gp * 8) * static_cast<uint32_t>(sizeof(float));
            Gather(kkLocal_[gp * 1024], batchL_, gatherOffsets_, baseBytes, 1024);
        }
        PipeBarrier<PIPE_V>();
        // 第 0 行：x_0 = e_0
        Sub(batchX_, identity_, batchY_, N, SLOTS,
            BinaryRepeatParams(1, 1, 1, N / BLOCK_FLOAT_NUM, 0, N / BLOCK_FLOAT_NUM));
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 1; i < N; ++i) {
            const uint32_t t0 = (i / 2) * 2; // 保证 source 32B 对齐；奇数 i 多带一行零
            const uint32_t bcastRows = (N - t0) * SLOTS;
            uint32_t dstShape[2] = {bcastRows, N};
            uint32_t srcShape[2] = {bcastRows, 1};
            Broadcast<float, BROADCAST_AXIS, 1>(batchCol_[t0 * SLOTS * N], kkLocal_[(i - 1) * N * SLOTS + t0 * SLOTS],
                                                dstShape, srcShape);
            PipeBarrier<PIPE_V>();
            const uint32_t validRows = N - i;
            const uint32_t base = i * SLOTS * N;
            const uint64_t rowStrideBlocks = (SLOTS * N) / BLOCK_FLOAT_NUM;
            MulAddDst(batchY_[base], batchCol_[base], batchX_[(i - 1) * SLOTS * N], 2 * N, validRows,
                      BinaryRepeatParams(1, 1, 1, rowStrideBlocks, rowStrideBlocks, 0));
            MulAddDst(batchY_[base + 2 * N], batchCol_[base + 2 * N], batchX_[(i - 1) * SLOTS * N + 2 * N], 2 * N,
                      validRows, BinaryRepeatParams(1, 1, 1, rowStrideBlocks, rowStrideBlocks, 0));
            PipeBarrier<PIPE_V>();
            Sub(batchX_[base], identity_[i * N], batchY_[base], N, SLOTS,
                BinaryRepeatParams(1, 1, 1, N / BLOCK_FLOAT_NUM, 0, N / BLOCK_FLOAT_NUM));
            PipeBarrier<PIPE_V>();
        }
    }

    // 把求逆结果写回 attn workspace：tile = -L，对角块位置换成逆矩阵 x，再转 BF16 写出。
    __aicore__ inline void StoreInverseTiles(uint32_t validSlots)
    {
        constexpr uint32_t N = INVERSE_SHAPE;
        constexpr uint32_t SLOTS = INVERSE_BATCH_SLOTS;
        const uint32_t count = halfChunkSize_ * chunkSize_;
        Muls(batchL_, batchL_, static_cast<float>(-1.0), SLOTS * count);
        PipeBarrier<PIPE_V>();
        // 对角块 [32s, 32s+32) 列写入 x：每个 slot 32 行，每行 4 个 32B 块
        // batchX_ 布局为 [row][slot][N]：行间距 SLOTS*N 浮点，slot 偏移 slot*N
        const DataCopyParams diagParams(static_cast<uint16_t>(N), static_cast<uint16_t>(N / BLOCK_FLOAT_NUM),
                                        static_cast<uint16_t>((INVERSE_BATCH_SLOTS * N - N) / BLOCK_FLOAT_NUM),
                                        static_cast<uint16_t>(chunkSize_ / BLOCK_FLOAT_NUM - N / BLOCK_FLOAT_NUM));
        for (uint32_t slot = 0; slot < validSlots; ++slot) {
            DataCopy(batchL_[slot * count + subOffset_], batchX_[slot * N], diagParams);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t slot = 0; slot < validSlots; ++slot) {
            auto tmp = outQueue_.AllocTensor<bfloat16_t>();
            Cast(tmp, batchL_[slot * count], RoundMode::CAST_RINT, count);
            outQueue_.EnQue(tmp);
            DataCopyOutBf16(halfChunkSize_, chunkSize_, chunkSize_,
                            attnWsGm_[slot * ccOffset_][subOffset_ * chunkSize_]);
        }
    }

    __aicore__ inline void GBKCompute(const GlobalTensor<bfloat16_t> gBKWsGm, const GlobalTensor<bfloat16_t> outKgGm,
                                      LocalTensor<float> betaUbFloat, LocalTensor<float> gCumSumUbFloat,
                                      LocalTensor<float> gCumExpUbFloat, const GlobalTensor<bfloat16_t> keyContinousGm)
    {
        if (gOptional_) {
            // tmp = -1.0 * beta * exp(g_cum)
            Mul(gBUbFloat_, betaUbFloat, gCumExpUbFloat[subOffset_], halfChunkSize_);
            PipeBarrier<PIPE_V>();
            Muls(gBUbFloat_, gBUbFloat_, static_cast<float>(-1), halfChunkSize_);
        } else {
            Muls(gBUbFloat_, betaUbFloat, static_cast<float>(-1), halfChunkSize_);
        }
        PipeBarrier<PIPE_V>();
        // k_cumdecay = k * tmp =  -1.0 * k * beta * g_cum_exp
        uint32_t betaShape[2] = {halfChunkSize_, 1};
        uint32_t kShape[2] = {halfChunkSize_, dkAligned_};
        Broadcast<float, BROADCAST_AXIS, 1>(gBKUbFloat_, gBUbFloat_, kShape, betaShape);
        PipeBarrier<PIPE_V>();
        // data copy in kUbFloatCon_
        DataCopyInBf16WithStride(halfChunkSize_, dk_, keyContinousGm, dk_);
        auto bf16Key = inQueue_.DeQue<bfloat16_t>();
        Cast(kUbFloatCon_, bf16Key, RoundMode::CAST_NONE, halfChunkSize_ * dkAligned_);
        PipeBarrier<PIPE_V>();
        inQueue_.FreeTensor(bf16Key);
        // compute
        Mul(gBKUbFloat_, gBKUbFloat_, kUbFloatCon_, halfChunkSize_ * dkAligned_);
        PipeBarrier<PIPE_V>();
        gBKLocal_ = outQueue_.AllocTensor<bfloat16_t>();
        Cast(gBKLocal_, gBKUbFloat_, RoundMode::CAST_RINT, halfChunkSize_ * dkAligned_);
        outQueue_.EnQue<bfloat16_t>(gBKLocal_);
        uint64_t gBKBeginOffset = subOffset_ * dk_;
        DataCopyOutBf16(halfChunkSize_, dk_, dkAligned_, gBKWsGm[gBKBeginOffset]);
        PipeBarrier<PIPE_V>();
        if (gOptional_) {
            // kg = k * (g_cum_exp[-1, None] / g_cum_exp)[..., None]
            uint32_t gEndShape[2] = {1, 1};
            uint32_t gBroadShape[2] = {halfChunkSize_, 1};
            Broadcast<float, BROADCAST_AXIS, 0>(gEndBroadUbFloat_, gCumSumUbFloat[chunkSize_ - 1], gBroadShape,
                                                gEndShape);
            PipeBarrier<PIPE_V>();
            Sub(gEndBroadUbFloat_, gEndBroadUbFloat_, gCumSumUbFloat[subOffset_], halfChunkSize_);
            PipeBarrier<PIPE_V>();
            Exp<float, 0, true>(gEndBroadUbFloat_, gEndBroadUbFloat_, halfChunkSize_);
            PipeBarrier<PIPE_V>();
            Broadcast<float, BROADCAST_AXIS, 1>(kgUbFloat_, gEndBroadUbFloat_, kShape, gBroadShape);
            PipeBarrier<PIPE_V>();
            Mul(kgUbFloat_, kgUbFloat_, kUbFloatCon_, halfChunkSize_ * dkAligned_);
            PipeBarrier<PIPE_V>();
            uint64_t kgBeginOffset = subOffset_ * dk_;
            kgLocal_ = outQueue_.AllocTensor<bfloat16_t>();
            Cast(kgLocal_, kgUbFloat_, RoundMode::CAST_RINT, halfChunkSize_ * dkAligned_);
            outQueue_.EnQue<bfloat16_t>(kgLocal_);
            DataCopyOutBf16(halfChunkSize_, dk_, dkAligned_, outKgGm[kgBeginOffset]); // stage1 out
        }
    }

    __aicore__ inline void VBetaCompute(const GlobalTensor<bfloat16_t> valueGm,
                                        const GlobalTensor<bfloat16_t> vBetaWsGm, LocalTensor<float> betaUbFloat,
                                        LocalTensor<float> valueUbFloat, uint32_t subValidRows)
    {
        uint64_t vBeginOffset = subOffset_ * vRowStride_;
        // subValidRows 为 0 时源指针会越过 value 张量末尾，跳过拷入，仅保留清零填充路径
        if (subValidRows > 0) {
            DataCopyInBf16WithStride(subValidRows, dv_, valueGm[vBeginOffset], vRowStride_);
            valueLocal_ = inQueue_.DeQue<bfloat16_t>();
            Cast(valueUbFloat, valueLocal_, AscendC::RoundMode::CAST_NONE, subValidRows * dvAligned_);
            PipeBarrier<PIPE_V>();
            inQueue_.FreeTensor(valueLocal_);
        }
        if (subValidRows < halfChunkSize_) {
            Duplicate(valueUbFloat[subValidRows * dvAligned_], static_cast<float>(0.0f),
                      (halfChunkSize_ - subValidRows) * dvAligned_);
            PipeBarrier<PIPE_V>();
        }
        uint32_t betaShape[2] = {halfChunkSize_, 1};
        uint32_t vShape[2] = {halfChunkSize_, dvAligned_};
        Broadcast<float, BROADCAST_AXIS, 1>(vBetaUbFloat_, betaUbFloat, vShape, betaShape);
        PipeBarrier<PIPE_V>();
        Mul(vBetaUbFloat_, valueUbFloat, vBetaUbFloat_, halfChunkSize_ * dvAligned_);
        PipeBarrier<PIPE_V>();
        vBetaLocal_ = outQueue_.AllocTensor<bfloat16_t>();
        Cast(vBetaLocal_, vBetaUbFloat_, RoundMode::CAST_RINT, halfChunkSize_ * dvAligned_);
        outQueue_.EnQue<bfloat16_t>(vBetaLocal_);
        DataCopyOutBf16(halfChunkSize_, dv_, dvAligned_, vBetaWsGm[subOffset_ * dv_]);
    }

    __aicore__ inline void QPrimeCompute(const GlobalTensor<bfloat16_t> outQPrimeGm, LocalTensor<float> gCumSumUbFloat,
                                         LocalTensor<float> gCumExpUbFloat,
                                         const GlobalTensor<bfloat16_t> queryContinousGm)
    {
        // data copy in qUbFloatCon_
        DataCopyInBf16WithStride(halfChunkSize_, dk_, queryContinousGm, dk_);
        auto bf16Query = inQueue_.DeQue<bfloat16_t>();
        Cast(qUbFloatCon_, bf16Query, RoundMode::CAST_NONE, halfChunkSize_ * dkAligned_);
        PipeBarrier<PIPE_V>();
        inQueue_.FreeTensor(bf16Query);
        // query * scale * exp(g_cum)[:, None]       # (C, Dk)
        // 结果直接落在 qPrimeUbFloat_，不再借用 valueUbFloat_ 起始区，避免与 VBeta 输入缓冲区重叠
        if (gOptional_) {
            Muls(qPrimeUbFloat_, qUbFloatCon_, scale_, halfChunkSize_ * dkAligned_);
            PipeBarrier<PIPE_V>();
            uint32_t gCumExpShape[2] = {halfChunkSize_, 1};
            uint32_t qShape[2] = {halfChunkSize_, dkAligned_};
            Broadcast<float, BROADCAST_AXIS, 1>(gCumExpBroadUbFloat_, gCumExpUbFloat[subOffset_], qShape, gCumExpShape);
            PipeBarrier<PIPE_V>();
            Mul(qPrimeUbFloat_, qPrimeUbFloat_, gCumExpBroadUbFloat_, halfChunkSize_ * dkAligned_);
        } else {
            Muls(qPrimeUbFloat_, qUbFloatCon_, scale_, halfChunkSize_ * dkAligned_);
        }
        PipeBarrier<PIPE_V>();
        uint64_t qgBeginOffset = subOffset_ * dk_;
        qPrimeLocal_ = outQueue_.AllocTensor<bfloat16_t>();
        Cast(qPrimeLocal_, qPrimeUbFloat_, RoundMode::CAST_RINT, halfChunkSize_ * dkAligned_);
        outQueue_.EnQue<bfloat16_t>(qPrimeLocal_);
        DataCopyOutBf16(halfChunkSize_, dk_, dkAligned_, outQPrimeGm[qgBeginOffset]); // stage1 out
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void DataCopyInFp32(uint64_t len, GlobalTensor<float> y)
    {
        DataCopyPadExtParams<float> padParams;
        DataCopyExtParams kkParams{static_cast<uint16_t>(1), static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
        fp32InLocal_ = inQueue_.AllocTensor<float>();
        DataCopyPad(fp32InLocal_, y, kkParams, padParams);
        inQueue_.EnQue<float>(fp32InLocal_);
    }

    __aicore__ inline void DataCopyInBf16(uint64_t len, GlobalTensor<bfloat16_t> y)
    {
        DataCopyPadExtParams<bfloat16_t> padParams;
        DataCopyExtParams kkParams{static_cast<uint16_t>(1), static_cast<uint32_t>(len * sizeof(bfloat16_t)), 0, 0, 0};
        bf16InLocal_ = inQueue_.AllocTensor<bfloat16_t>();
        DataCopyPad(bf16InLocal_, y, kkParams, padParams);
        inQueue_.EnQue<bfloat16_t>(bf16InLocal_);
    }

    __aicore__ inline void BetaCopyInWithStride(const GlobalTensor<bfloat16_t> src, LocalTensor<float> betaUbFloat,
                                                uint32_t subValidRows)
    {
        uint64_t betaBeginOffset = subOffset_ * nv_;
        // subValidRows 为 0 时源指针会越过 beta 张量末尾，跳过拷入，仅保留清零填充路径
        if (subValidRows > 0) {
            DataCopyInBf16WithStride(subValidRows, 1, src[betaBeginOffset], nv_);
            betaLocal_ = inQueue_.DeQue<bfloat16_t>();
        }
        if (subValidRows < halfChunkSize_) {
            Duplicate(betaUbBfloat16_, bfloat16_t(0.0f), halfChunkSize_);
            PipeBarrier<PIPE_V>();
        }
        if (subValidRows > 0) {
            Gather(betaUbBfloat16_, betaLocal_, inputGatherBuffer_, static_cast<uint32_t>(0), subValidRows);
            PipeBarrier<PIPE_V>();
        }

        Cast(betaUbFloat, betaUbBfloat16_, AscendC::RoundMode::CAST_NONE, halfChunkSize_);
        PipeBarrier<PIPE_V>();
        if (subValidRows > 0) {
            inQueue_.FreeTensor(betaLocal_);
        }
    }

    __aicore__ inline void BetaCopyInContig(const GlobalTensor<bfloat16_t> src, LocalTensor<float> betaUbFloat)
    {
        // 转置后的 beta 连续存放，直接搬入本 subblock 的 32 个值
        DataCopyParams inParams{static_cast<uint16_t>(1),
                                static_cast<uint16_t>(halfChunkSize_ * sizeof(bfloat16_t) / BLOCK_SIZE), 0, 0};
        betaLocal_ = inQueue_.AllocTensor<bfloat16_t>();
        DataCopy(betaLocal_, src, inParams);
        inQueue_.EnQue<bfloat16_t>(betaLocal_);
        betaLocal_ = inQueue_.DeQue<bfloat16_t>();
        Cast(betaUbFloat, betaLocal_, AscendC::RoundMode::CAST_NONE, halfChunkSize_);
        PipeBarrier<PIPE_V>();
        inQueue_.FreeTensor(betaLocal_);
    }

    __aicore__ inline void GCopyInWithStride(const GlobalTensor<float> src, uint32_t validLen)
    {
        DataCopyInFp32WithStride(validLen, 1, src, nv_);
        gLocal_ = inQueue_.DeQue<float>();
        if (validLen < chunkSize_) {
            Duplicate(gCumUbFloat_, 0.0f, chunkSize_);
            PipeBarrier<PIPE_V>();
        }
        Gather(gCumUbFloat_, gLocal_, inputGatherBuffer_, static_cast<uint32_t>(0), validLen);
        PipeBarrier<PIPE_V>();

        inQueue_.FreeTensor(gLocal_);
    }

    __aicore__ inline void DataCopyInFp32WithStride(uint64_t rows, // 要搬的行数
                                                    uint64_t cols, // 每行的元素数
                                                    const GlobalTensor<float> src,
                                                    uint64_t srcRowStride, // GM上相邻行的间距(元素数)
                                                    uint32_t dstRowStride = 0)
    {
        DataCopyPadExtParams<float> padParams = {false, static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                                 static_cast<float>(0)};
        uint32_t srcGap = (srcRowStride - cols) * sizeof(float);
        DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(float)),
                                 static_cast<uint32_t>(srcGap), static_cast<uint32_t>(dstRowStride), 0};
        fp32InLocal_ = inQueue_.AllocTensor<float>();
        DataCopyPad(fp32InLocal_, src, params, padParams);
        inQueue_.EnQue<float>(fp32InLocal_);
    }

    __aicore__ inline void DataCopyInBf16WithStride(uint64_t rows, // 要搬的行数
                                                    uint64_t cols, // 每行的元素数
                                                    GlobalTensor<bfloat16_t> src,
                                                    uint64_t srcRowStride) // GM上相邻行的间距(元素数)
    {
        DataCopyPadExtParams<bfloat16_t> padParams = {false, static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                                      static_cast<float>(0)};
        uint32_t srcGap = (srcRowStride - cols) * sizeof(bfloat16_t);
        DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(bfloat16_t)),
                                 static_cast<uint32_t>(srcGap), 0, 0};
        bf16InLocal_ = inQueue_.AllocTensor<bfloat16_t>();
        DataCopyPad(bf16InLocal_, src, params, padParams);
        inQueue_.EnQue<bfloat16_t>(bf16InLocal_);
    }

    __aicore__ inline void DataCopyOutBf16(uint32_t rows, uint32_t cols, uint32_t colsAligned,
                                           GlobalTensor<bfloat16_t> y)
    {
        auto tmpLocal = outQueue_.DeQue<bfloat16_t>();
        uint32_t srcStride = (colsAligned - cols) * sizeof(bfloat16_t) / BLOCK_SIZE;
        DataCopyExtParams yGMParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(bfloat16_t)),
                                    static_cast<uint32_t>(srcStride), 0, 0};
        DataCopyPad(y, tmpLocal, yGMParams);
        outQueue_.FreeTensor(tmpLocal);
    }

    __aicore__ inline void AttnInverseMMCompute(uint64_t offset)
    {
        uint64_t leftDown = offset + chunkSize_ * INVERSE_SHAPE;
        uint64_t rightDown = leftDown + INVERSE_SHAPE;
        // 右矩阵左下角 @ 右矩阵左上角 -> 右矩阵左下角
        InverseAICProcess(attnWsGm_[leftDown], attnWsGm_[offset], attnWsGm_[leftDown]);
        int32_t eventID = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::FIX_MTE2));
        SetFlag<HardEvent::FIX_MTE2>(eventID);
        WaitFlag<HardEvent::FIX_MTE2>(eventID);
        // 右矩阵右下角 @ 右矩阵左下角 -> 右矩阵左下角
        InverseAICProcess(attnWsGm_[rightDown], attnWsGm_[leftDown], attnWsGm_[leftDown]);
        eventID = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::FIX_MTE2));
        SetFlag<HardEvent::FIX_MTE2>(eventID);
        WaitFlag<HardEvent::FIX_MTE2>(eventID);
    }

    __aicore__ inline void AICProcess(GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> y,
                                      GlobalTensor<bfloat16_t> z, const MatmulShapeParams& shape, bool transB = false)
    {
        mm.SetOrgShape(shape.m, shape.n, shape.k);
        mm.SetSingleShape(shape.sm, shape.sn, shape.sk);
        mm.SetTensorA(x);
        mm.SetTensorB(y, transB);
        mm.IterateAll(z);
        mm.End();
    }

    __aicore__ inline void InverseAICProcess(GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> y,
                                             GlobalTensor<bfloat16_t> z)
    {
        mm.SetOrgShape(chunkSize_, chunkSize_, chunkSize_);
        mm.SetSingleShape(INVERSE_SHAPE, INVERSE_SHAPE, INVERSE_SHAPE);
        mm.SetTensorA(x);
        mm.SetTensorB(y);
        mm.IterateAll(z);
        mm.End();
    }

    TPipe* pipe_;
    StageOneMT& mm;
    const ChunkGatedDeltaRuleTilingData* tiling_;
    ChunkGroup cg_;
    uint32_t nk_;
    uint32_t nv_;
    uint32_t dk_;
    uint32_t dv_;
    uint32_t dkAligned_;
    uint32_t dvAligned_;
    uint32_t numChunk_;
    uint64_t vRowStride_;
    uint32_t halfChunkSize_;
    uint32_t subBlockIdx_;
    uint32_t subOffset_;
    uint32_t coreIdx_;
    uint64_t transRowBase_[MAX_PARALLEL_NUM];
    bool useFullGB_ = false;
    int64_t gbRowStride_ = 0;
    uint32_t chunkSize_;
    uint32_t maxLen_;
    uint32_t coreNum_;
    float scale_;
    bool gOptional_;
    uint32_t paraNum_;
    uint64_t ccOffset_;
    uint64_t ckOffset_;
    uint64_t cvOffset_;
    uint32_t validLenBatch_[MAX_PARALLEL_NUM];
    uint32_t subValidLenBatch_[MAX_PARALLEL_NUM];
    uint32_t chunkRowBase_[MAX_PARALLEL_NUM];
    uint64_t chunkStartRowBatch_[MAX_PARALLEL_NUM];
    uint64_t nIdBatch_[MAX_PARALLEL_NUM];
    uint64_t bgOffsetBatch_[MAX_PARALLEL_NUM];

    // chunk GM pointers
    GlobalTensor<bfloat16_t> queryGm_;
    GlobalTensor<bfloat16_t> keyGm_;
    GlobalTensor<bfloat16_t> valueGm_;
    GlobalTensor<bfloat16_t> betaGm_;
    GlobalTensor<float> gGm_;
    GlobalTensor<float> outGCumExpGm_;
    GlobalTensor<bfloat16_t> outKCumdecayGm_;
    GlobalTensor<bfloat16_t> outVInnerGm_;
    GlobalTensor<bfloat16_t> outQPrimeGm_;
    GlobalTensor<bfloat16_t> outKgBaseGm_;
    GlobalTensor<bfloat16_t> outKgGm_;
    GlobalTensor<bfloat16_t> outQkGm_;
    GlobalTensor<bfloat16_t> vBetaWsGm_;
    GlobalTensor<bfloat16_t> kkWsGm_;
    GlobalTensor<bfloat16_t> attnWsGm_;
    GlobalTensor<bfloat16_t> gBKWsGm_;
    GlobalTensor<bfloat16_t> queryConGm_;
    GlobalTensor<bfloat16_t> keyConGm_;
    GlobalTensor<float> stageOneMask_;
    GlobalTensor<float> stageThreeMask_;
    GlobalTensor<float> gTransGm_;
    GlobalTensor<bfloat16_t> betaTransGm_;
    GlobalTensor<bfloat16_t> qTransGm_;
    GlobalTensor<bfloat16_t> kTransGm_;
    bool useGBTrans_ = false;
    bool useQKTrans_ = false;
    bool useStackQK_ = false;
    bool ubConstReady_ = false;
    uint64_t qkTransRowBase_[MAX_PARALLEL_NUM];

    // UB queues
    TQue<QuePosition::VECIN, 1> inQueue_;
    TQue<QuePosition::VECOUT, 1> outQueue_;
    TQue<QuePosition::VECOUT, 1> gOutQueue_;

    TBuf<TPosition::VECCALC> tmpBuff_;

    // UB tensors
    LocalTensor<bfloat16_t> betaUbBfloat16_;
    LocalTensor<float> betaUbFloat_;
    LocalTensor<float> valueUbFloat_;
    LocalTensor<float> batchL_;           // [4][32][64] fp32，批量求逆的 L tile
    LocalTensor<float> batchGamma_;       // [4][32][64] fp32，本 subblock 行的 gamma
    LocalTensor<float> batchY_;           // [4][32][32] fp32，累加器
    LocalTensor<float> batchX_;           // [4][32][32] fp32
    LocalTensor<float> batchLT_;          // [4][32][32] fp32，L 对角块的转置
    LocalTensor<float> batchCol_;         // [4][32][32] fp32，行内展开后的列操作数
    LocalTensor<float> ltUpperMask_;      // [32, 32] fp32 严格上三角 mask
    LocalTensor<uint32_t> gatherOffsets_; // 求逆 Gather 重排偏移
    LocalTensor<float> batchBroadA_;      // [32][64] fp32，gamma 计算的行广播临时区
    LocalTensor<float> batchBroadB_;      // [32][64] fp32，gamma 计算的列广播临时区
    LocalTensor<float> maskedQktMask_;    // [C, C] fp32 下三角（含对角线）掩码
    LocalTensor<float> identity_;         // [32, 32] fp32 单位阵
    LocalTensor<float> stageOneMaskUb_;   // [32, 64] fp32 本 subblock 行的下三角掩码
    LocalTensor<float> gCumUbFloat_;
    LocalTensor<float> gCumSumUbFloat_;
    LocalTensor<float> gCumExpUbFloat_;
    LocalTensor<float> gCumExpBroadUbFloat_;
    LocalTensor<float> gBUbFloat_;
    LocalTensor<float> qUbFloat_;
    LocalTensor<float> gTransBroadUbFloat_;
    LocalTensor<float> gEndBroadUbFloat_;
    LocalTensor<float> qUbFloatCon_;
    LocalTensor<float> kUbFloatCon_;
    LocalTensor<float> gBKUbFloat_;
    LocalTensor<float> kgUbFloat_;
    LocalTensor<float> vBetaUbFloat_;
    LocalTensor<float> qPrimeUbFloat_;
    LocalTensor<uint32_t> inputGatherBuffer_;

    LocalTensor<bfloat16_t> betaLocal_;
    LocalTensor<bfloat16_t> valueLocal_;
    LocalTensor<bfloat16_t> qPrimeLocal_;
    LocalTensor<bfloat16_t> vBetaLocal_;
    LocalTensor<float> kkLocal_;
    LocalTensor<float> gLocal_;
    LocalTensor<bfloat16_t> gBKLocal_;
    LocalTensor<bfloat16_t> kgLocal_;

    LocalTensor<bfloat16_t> bf16InLocal_;
    LocalTensor<float> fp32InLocal_;
};
} // namespace ChunkGatedDeltaRule
#endif // CHUNK_GATED_DELTA_RULE_STAGE1_ARCH22_H
