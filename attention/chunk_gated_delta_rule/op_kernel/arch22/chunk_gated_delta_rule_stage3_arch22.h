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
 * \file chunk_gated_delta_rule_stage3_arch22.h
 * \brief
 */
#ifndef CHUNK_GATED_DELTA_RULE_STAGE3_ARCH22_H
#define CHUNK_GATED_DELTA_RULE_STAGE3_ARCH22_H

#include "kernel_tiling/kernel_tiling.h"
#include "chunk_gated_delta_rule_utils.h"
#include "../chunk_gated_delta_rule_tiling_data.h"

namespace ChunkGatedDeltaRule {
using namespace AscendC;
using namespace matmul;

using aT3 = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
using bT3 = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
using cT3 = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using StageThreeMT = matmul::MatmulImpl<aT3, bT3, cT3>;

struct StageThreeParams {
    GlobalTensor<bfloat16_t> qkt; // (Nv, Sp, Dk)，已乘掩码
    GlobalTensor<bfloat16_t> vInner;
    GlobalTensor<bfloat16_t> attnOut;
    StageThreeMT* mm3;
    ChunkGroup* cg;
    int64_t Nv;
    int64_t Dv;
    int64_t coreStart = 0;
};

constexpr uint32_t MASKED_QKT_ALIGN = 16; // BF16 一个 32B 块的元素个数

class Stage3 {
public:
    __aicore__ inline void Init(StageThreeParams* initParams, int32_t coreNum)
    {
        sTP_ = initParams;
        coreId_ = GetBlockIdx() - sTP_->coreStart;
        chunkSize_ = sTP_->cg->chunkSize;
        seqLength_ = sTP_->cg->length;
        Sp_ = (seqLength_ + chunkSize_ - 1) / chunkSize_ * chunkSize_;
        chunkNum_ = (seqLength_ + chunkSize_ - 1) / chunkSize_;
        coreNum_ = coreNum;
        Nv_ = sTP_->Nv;
        Dv_ = sTP_->Dv;
        if ASCEND_IS_AIV {
            return;
        }
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIV {
            // masked qkt 已在 stage1 生成，本阶段没有 AIV 工作
            return;
        }
        int64_t totalChunks = Nv_ * chunkNum_; // Nv Nc 融合
        int64_t chunksPerCore = (totalChunks + coreNum_ - 1) / coreNum_;
        int64_t lastChunkSize = seqLength_ % chunkSize_ == 0 ? chunkSize_ : seqLength_ % chunkSize_;
        int64_t startChunk = coreId_ * chunksPerCore;
        int64_t endChunk = startChunk + chunksPerCore > totalChunks ? totalChunks : startChunk + chunksPerCore;
        for (int64_t idx = startChunk; idx < endChunk; idx++) {
            int64_t nvId = idx / chunkNum_;
            int64_t chunkId = idx % chunkNum_;
            int64_t chunkPos = chunkId * chunkSize_;                                 // 当前chunk起始位置
            curChunkSize_ = (chunkId == chunkNum_ - 1) ? lastChunkSize : chunkSize_; // 尾块
            // masked_qkt @ v_inner，累加到 out。masked qkt 就地存放在 qkt workspace：整块时行距为 64，
            // 尾块时行距为有效行数按 16 个元素向上取整（补齐的列为 0），矩阵乘的 K 取该行距。
            const uint32_t maskedQktPitch = (curChunkSize_ == chunkSize_) ? chunkSize_ :
                                                                            (curChunkSize_ + MASKED_QKT_ALIGN - 1) /
                                                                                MASKED_QKT_ALIGN * MASKED_QKT_ALIGN;
            AICProcess(sTP_->qkt[nvId * Sp_ * chunkSize_ + chunkPos * chunkSize_],
                       sTP_->vInner[nvId * Sp_ * Dv_ + chunkPos * Dv_],
                       sTP_->attnOut[nvId * Dv_ + chunkPos * Nv_ * Dv_], maskedQktPitch);
        }
    }

    __aicore__ inline void AICProcess(GlobalTensor<bfloat16_t> tmpGM, GlobalTensor<bfloat16_t> vInner,
                                      GlobalTensor<bfloat16_t> attnInter, uint32_t k)
    {
        // masked_qkt @ v_inner
        sTP_->mm3->SetOrgShape(curChunkSize_, Dv_, k, k, Nv_ * Dv_); // MNK
        sTP_->mm3->SetSingleShape(curChunkSize_, Dv_, k);            // SingleCoreMNK
        sTP_->mm3->SetTensorA(tmpGM);
        sTP_->mm3->SetTensorB(vInner);
        sTP_->mm3->IterateAll(attnInter, 1);
        sTP_->mm3->End();
    }

private:
    StageThreeParams* sTP_;
    int64_t seqLength_;
    int64_t Sp_;
    int64_t Nv_;
    int64_t Dv_;
    int32_t chunkNum_;
    int32_t coreNum_;
    int32_t curChunkSize_;
    int32_t chunkSize_;
    int32_t coreId_;
};

} // namespace ChunkGatedDeltaRule
#endif // CHUNK_GATED_DELTA_RULE_STAGE3_ARCH22_H
