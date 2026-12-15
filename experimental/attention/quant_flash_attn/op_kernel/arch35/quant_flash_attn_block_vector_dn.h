/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_flash_attn_block_vector_dn.h
 * \brief
 */
#ifndef QUANT_FLASH_ATTN_BLOCK_VECTOR_DN_H_
#define QUANT_FLASH_ATTN_BLOCK_VECTOR_DN_H_

#include "vf/vf_softmax_dn_cast_nz_mxfp4_qs128_kvs256.h"
#include "vf/vf_softmax_nd_cast_nz_mxfp4.h"
#include "vf/vf_softmax_dn_cast_nz_mxfp4_align_qs128_kvs32.h"
#include "vf/vf_softmax_dn_cast_nz_mxfp4_align_qs128_kvs32_multi.h"
#include "vf/vf_nd2nz_indexes_dn_mxfp4.h"
#include "vf/vf_computeScale_dn_mxfp4.h"
#include "vf/vf_updateScale_dn_mxfp4.h"
#include "vf/vf_attenOut_dn_mxfp4.h"
#include "vf/vf_onlyUpdateScale_dn_mxfp4.h"
#include "vf/vf_mm1_res_pre_padding_align_kvs32_multi.h"

#include "quant_flash_attn_template_tiling_key.h"
#include "quant_flash_attn_common_def.h"
#include "quant_flash_attn_block_vec_fd_dn.h"
#include "../../common/op_kernel/memcopy/fa_gm_tensor.h"
#include "../../common/op_kernel/memcopy/fa_ub_tensor.h"
#include "../../common/op_kernel/memcopy/copy_ub_to_gm.h"

using namespace AscendC;
using namespace AscendC::Impl::Detail;

namespace QFA_KERNEL {

template <QFA_LAYOUT LAYOUT_OUT>
__aicore__ inline constexpr GmFormat GetAttentionOutGmFormat()
{
    static_assert(
        (LAYOUT_OUT == QFA_LAYOUT::BSND) || (LAYOUT_OUT == QFA_LAYOUT::BNSD) || (LAYOUT_OUT == QFA_LAYOUT::TND),
        "Get OUT GmFormat fail, LAYOUT_OUT is incorrect");
    if constexpr (LAYOUT_OUT == QFA_LAYOUT::BSND) {
        return GmFormat::BSNGD;
    } else if constexpr (LAYOUT_OUT == QFA_LAYOUT::BNSD) {
        return GmFormat::BNGSD;
    } else if constexpr (LAYOUT_OUT == QFA_LAYOUT::TND) {
        return GmFormat::TNGD;
    }
}

template <QFA_LAYOUT LAYOUT_OUT>
__aicore__ inline constexpr UbFormat GetOutUbFormat()
{
    static_assert(
        (LAYOUT_OUT == QFA_LAYOUT::BNSD) || (LAYOUT_OUT == QFA_LAYOUT::BSND) || (LAYOUT_OUT == QFA_LAYOUT::TND),
        "Get OutAttention UB GmFormat fail, LAYOUT is incorrect");
    if constexpr (LAYOUT_OUT == QFA_LAYOUT::TND) {
        return UbFormat::S1G; // TND: M 行 t-major (r=t*G+g), 写出走 S1G 分支
    } else {
        return UbFormat::GS1; // BSND/BNSD 摊平: 行序 GS1
    }
}

template <typename QFAT, const bool IS_ND = false>
class QuantFlashAttnBlockVectorDn {
public:
    /* =================编译期常量的基本块信息================= */
    using OUT_T = typename QFAT::outputType;
    using SEQLEN_T = uint32_t;
    static constexpr bool PAGE_ATTENTION = QFAT::pageAttention;
    static constexpr bool HAS_MASK = QFAT::hasMask;

    static constexpr QFA_LAYOUT LAYOUT_Q = QFAT::qLayout;
    static constexpr QFA_LAYOUT LAYOUT_KV = QFAT::kvLayout;
    static constexpr QFA_LAYOUT LAYOUT_OUT = QFAT::outLayout;

private:
    // 初始化基础常量
    const ConstInfo& constInfo;
    const SeqLensTool<LAYOUT_Q, SEQLEN_T>& qSeqLensTool;
    const SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool;

    static constexpr uint32_t L1_PAIR_GMAX_ELEMS = L1_SINGLE_GLOBAL_MAX_ELEMS * AIV_SUB_BLOCK_NUM;
    static constexpr uint16_t GMAX_COPY_BLOCKS = (L1_SINGLE_GLOBAL_MAX_ELEMS * sizeof(half)) >> C0_SHIFT;
    static constexpr uint16_t PSCALE_COPY_BLOCKS = SINGLE_PSCALE_BYTES >> C0_SHIFT;

public:
    using MemLayout = QfaMxfp4MemLayout<IS_ND>;
    using VecFdBlockType = QuantFlashAttnBlockVecFdDn<QFAT>;
    static constexpr uint32_t FD_UB_A_OFFSET = MemLayout::FD_UB_BASE - VecFdBlockType::GetFdAUbBytes();
    static constexpr uint32_t FD_UB_B_OFFSET = MemLayout::FD_UB_BASE + MemLayout::UB_PEER_GLOBAL_MAX_BYTES;
    static_assert(FD_UB_B_OFFSET + VecFdBlockType::GetFdBUbBytes() <= UB_CAPACITY_SIZE,
                  "FD UB B region exceeds capacity");

private:
    LocalTensor<half> mm1ResUB;
    LocalTensor<float> mm2ResUB;
    LocalTensor<uint8_t> pscaleUB;
    LocalTensor<half> peerGlobalMaxUB;
    LocalTensor<uint8_t> vec1ResUB;
    LocalTensor<float> localRowsumUB;
    LocalTensor<float> attentionOutUB;
    LocalTensor<bfloat16_t> attentionTransUB;
    LocalTensor<float> globalRowsumUB;
    LocalTensor<half> localGroupMaxUB;
    LocalTensor<half> localGlobalMaxUB;
    LocalTensor<half> softmaxMaxUB;
    LocalTensor<float> updateScaleUB;
    LocalTensor<uint8_t> nd2nzIndexUB;
    LocalTensor<half> ndMaxStageUB;

    LocalTensor<float> sumFDUB;
    LocalTensor<half> maxFDUB;

    // ===== L1 Tensors（基址由 QfaMxfp4MemLayout<IS_ND> 编译期计算）=====
    LocalTensor<uint8_t> pL1Tensor;
    LocalTensor<uint8_t> pScaleL1;
    LocalTensor<half> localGlobalMaxL1;

    /* =====================GM变量==================== */

    static constexpr GmFormat OUT_FORMAT = GetAttentionOutGmFormat<LAYOUT_OUT>();

    // V2 attentionOut 变量
    static constexpr bool OUT_IS_TND = IS_TND<LAYOUT_OUT>();
    FaGmTensor<OUT_T, OUT_FORMAT, SEQLEN_T, OUT_IS_TND> outGmTensor;
    CopyAttenOutUbToGm<OUT_T, OUT_FORMAT, GetOutUbFormat<LAYOUT_OUT>()> AttenOutUbToGm;
    // FD partial workspace
    GlobalTensor<float> fdAccumOutFdGm; // [slot][d=128][m=128] fp32 未归一化局部分子
    GlobalTensor<float> fdSumFdGm;      // [slot][m] fp32 局部分母
    GlobalTensor<float> fdMaxFdGm;      // [slot][m] fp32 局部行 max (ln 域)
    LocalTensor<float> fdMaxStage_;     // FA 侧 max partial 暂存 [m=64] fp32

    static constexpr uint32_t SYNC_VEC1_RES_BUF0_MUTEX_ID = 17;
    static constexpr uint32_t SYNC_VEC1_RES_BUF1_MUTEX_ID = 18;
    static constexpr uint32_t SYNC_GMAX_UB_TO_L1_BUF0_MUTEX_ID = 19;
    static constexpr uint32_t SYNC_GMAX_UB_TO_L1_BUF1_MUTEX_ID = 20;
    static constexpr uint32_t SYNC_GMAX_UB_TO_L1_BUF2_MUTEX_ID = 21;
    static constexpr uint32_t SYNC_GMAX_UB_TO_L1_BUF3_MUTEX_ID = 22;
    static constexpr uint32_t SYNC_ATTN_BUF_MUTEX_ID = 23;
    static constexpr uint32_t SYNC_INIT_OUTPUT_MUTEX_ID = 24;

public:
    // 初始化 Vec Block 层
    __aicore__ inline QuantFlashAttnBlockVectorDn(ConstInfo& constInfo, SeqLensTool<LAYOUT_Q, SEQLEN_T>& qSeqLensTool,
                                                  SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool)
        : constInfo(constInfo),
          qSeqLensTool(qSeqLensTool),
          kvSeqLensTool(kvSeqLensTool){};

    __aicore__ inline void InitInput(__gm__ uint8_t* attentionOut, __gm__ uint8_t* workspace)
    {
        // 初始化 attentionOut GM Buffer 及 GmTensor
        InitAttentionOutBuffer(constInfo.bSize, constInfo.n2Size, constInfo.gSize, constInfo.s1Size, constInfo.dSize,
                               qSeqLensTool, outGmTensor, attentionOut);
        // FD partial workspace 三段: accumOut [slot][d=128][m=128] fp32 / sum、max 各 [slot][m=128] 1 个 fp32
        fdAccumOutFdGm.SetGlobalBuffer((__gm__ float*)workspace);
        fdSumFdGm.SetGlobalBuffer((__gm__ float*)(workspace + constInfo.accumOutSize));
        fdMaxFdGm.SetGlobalBuffer((__gm__ float*)(workspace + constInfo.accumOutSize + constInfo.logSumExpSize));
    }

    // FD 归约复用的转置暂存 (FA 段结束后空闲)
    __aicore__ inline LocalTensor<float> GetFdTransUb()
    {
        return attentionTransUB.template ReinterpretCast<float>();
    }

    // FA 侧 max partial 暂存绑到 FD 独占区, 与 FA 段 UB 不再共用
    __aicore__ inline void InitFdMaxStage(uint32_t ubOffset)
    {
        fdMaxStage_ = LocalTensor<float>(TPosition::VECIN, ubOffset, MemLayout::UB_FD_MAX_STAGE_ELEMS);
    }

    // 初始化 L1 / UB Tensor（基址全部由 QfaMxfp4MemLayout<IS_ND> 编译期计算，与 Cube 侧共享）
    __aicore__ inline void InitTensors()
    {
        // =================================L1 Tensor Init=================================
        pL1Tensor = LocalTensor<uint8_t>(TPosition::A1, MemLayout::L1_P_BASE, MemLayout::L1_P_SLOT_SIZE * L1_P_BUFCNT);
        pScaleL1 = LocalTensor<uint8_t>(TPosition::A1, MemLayout::L1_P_DESCALE_BASE,
                                        MemLayout::L1_P_DESCALE_SLOT_SIZE * L1_P_BUFCNT);
        localGlobalMaxL1 =
            LocalTensor<half>(TPosition::A1, MemLayout::L1_GLOBAL_MAX_BASE, MemLayout::L1_GLOBAL_MAX_ELEMS);

        // =================================UB Tensor Init=================================
        mm1ResUB = LocalTensor<half>(TPosition::VECCALC, MemLayout::UB_MM1_RES_BASE,
                                     MemLayout::UB_S_ELEMS * MemLayout::UB_S_BUFCNT);
        mm2ResUB = LocalTensor<float>(TPosition::VECCALC, MemLayout::UB_MM2_RES_BASE,
                                      MemLayout::UB_PV_ELEMS * MemLayout::UB_PV_BUFCNT);
        localRowsumUB = LocalTensor<float>(TPosition::VECCALC, MemLayout::UB_LOCAL_ROWSUM_BASE,
                                           MemLayout::UB_ROWSUM_ELEMS * MemLayout::UB_ROWSUM_BUFCNT);
        globalRowsumUB = LocalTensor<float>(TPosition::VECCALC, MemLayout::UB_GLOBAL_ROWSUM_BASE,
                                            MemLayout::UB_ROWSUM_ELEMS * MemLayout::UB_ROWSUM_BUFCNT);
        vec1ResUB = LocalTensor<uint8_t>(TPosition::VECCALC, MemLayout::UB_VEC1_RES_BASE,
                                         MemLayout::UB_P_ELEMS * MemLayout::UB_P_BUFCNT);

        // 与 vec1ResUB 分时复用的子段
        attentionTransUB = LocalTensor<bfloat16_t>(TPosition::VECCALC, MemLayout::UB_ATTN_TRANS_BASE,
                                                   MemLayout::UB_ATTN_TRANS_ELEMS * MemLayout::UB_ATTN_OUT_BUFCNT);
        pscaleUB = LocalTensor<uint8_t>(TPosition::VECCALC, MemLayout::UB_PSCALE_BASE,
                                        MemLayout::UB_PSCALE_SLOT_BYTES * MemLayout::UB_PSCALE_BUFCNT);
        sumFDUB = LocalTensor<float>(TPosition::VECCALC, MemLayout::UB_SUM_FD_BASE,
                                     MemLayout::UB_ROWSUM_ELEMS * MemLayout::UB_FD_BUFCNT);
        maxFDUB = LocalTensor<half>(TPosition::VECCALC, MemLayout::UB_MAX_FD_BASE,
                                    MemLayout::UB_MAX_ELEMS * MemLayout::UB_FD_BUFCNT);

        attentionOutUB = LocalTensor<float>(TPosition::VECCALC, MemLayout::UB_ATTN_OUT_BASE,
                                            MemLayout::UB_ATTN_OUT_ELEMS * MemLayout::UB_ATTN_OUT_BUFCNT);
        peerGlobalMaxUB = LocalTensor<half>(TPosition::VECCALC, MemLayout::UB_PEER_GLOBAL_MAX_BASE,
                                            MemLayout::UB_PEER_GLOBAL_MAX_ELEMS);
        softmaxMaxUB = LocalTensor<half>(TPosition::VECCALC, MemLayout::UB_SOFTMAX_MAX_BASE, MemLayout::UB_MAX_ELEMS);
        localGroupMaxUB = LocalTensor<half>(TPosition::VECCALC, MemLayout::UB_LOCAL_GROUP_MAX_BASE,
                                            MemLayout::UB_LOCAL_GROUP_MAX_ELEMS * MemLayout::UB_LOCAL_GROUP_MAX_BUFCNT);
        localGlobalMaxUB = LocalTensor<half>(TPosition::VECCALC, MemLayout::UB_LOCAL_GLOBAL_MAX_BASE,
                                             MemLayout::UB_MAX_ELEMS * TILE_MAX_BUFCNT);
        updateScaleUB = LocalTensor<float>(TPosition::VECCALC, MemLayout::UB_UPDATE_SCALE_BASE,
                                           MemLayout::UB_UPDATE_SCALE_ELEMS * UPDATE_SCALE_BUFCNT);
        nd2nzIndexUB =
            LocalTensor<uint8_t>(TPosition::VECCALC, MemLayout::UB_ND2NZ_IDX_BASE, MemLayout::UB_ND2NZ_IDX_BYTES);
        if constexpr (IS_ND) {
            ndMaxStageUB = LocalTensor<half>(TPosition::VECCALC, MemLayout::UB_ND_MAX_STAGE_BASE,
                                             MemLayout::UB_ND_MAX_STAGE_ELEMS);
        }

        // ================================= Init Value =================================
        Mxfp4Api::InitIndexesAndDuplicateCallVF<half>(nd2nzIndexUB, localGlobalMaxUB);
        if constexpr (IS_ND) {
            Mxfp4Api::InitNdIndexesCallVF<half>(nd2nzIndexUB);
        }
    }

    __aicore__ inline void ComputeVec1(const VecRunInfo& runInfo)
    {
        uint32_t buffIdx = GetBufferIdx(runInfo.loop);
        if (unlikely(runInfo.isS2FirstTilePerCore)) { // 1/8结构频率, 每个vector core都需要一个跨tile的同步
            Mutex::Lock<PIPE_V>(SYNC_GMAX_UB_TO_L1_BUF0_MUTEX_ID + runInfo.tileMaxIdx);
        }
        Mutex::Lock<PIPE_V>(SYNC_VEC1_RES_BUF0_MUTEX_ID + buffIdx);

        LocalTensor<uint8_t> vec1Res = vec1ResUB[buffIdx * MemLayout::UB_P_SLOT_STRIDE_BYTES];
        LocalTensor<half> mm1Res = mm1ResUB[buffIdx * MemLayout::UB_S_SLOT_STRIDE_ELEMS];
        LocalTensor<half> localGrpMax = GetLocalGrpMaxUbByLoopIdx(runInfo.loop);
        LocalTensor<half> localGlobalMax = GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx);
        if constexpr (IS_ND) {
            // 每个 128 个 s2 一片: P 分形直接按 [平面][行][32B] 写, 组标量写 4 组 x 128 M
            const uint32_t actMAlign4 = AlignUp4(runInfo.actMSize);
            // CAUSAL: 本 tile 全可见时用无 mask 实例, 否则用带掩码实例
            const bool isTileAllVisible = (!HAS_MASK) || ((runInfo.maskBase + static_cast<int32_t>(S2_BASE_SIZE) - 1) *
                                                              static_cast<int32_t>(constInfo.gSize) <=
                                                          0);
            for (uint32_t chunkIdx = 0; chunkIdx < AIV_SUB_BLOCK_NUM; ++chunkIdx) {
                uint32_t s2Done = chunkIdx * QK_L0_S2_SPLIT_SIZE;
                if (s2Done >= runInfo.actSingleLoopS2Size) {
                    break;
                }
                uint32_t s2Rest = runInfo.actSingleLoopS2Size - s2Done;
                uint32_t actS2Chunk = s2Rest < QK_L0_S2_SPLIT_SIZE ? s2Rest : QK_L0_S2_SPLIT_SIZE;
                LocalTensor<uint8_t> pChunk = vec1Res[chunkIdx * ND_P_CHUNK_BYTES];
                LocalTensor<half> sChunk = mm1Res[chunkIdx * ND_S_CHUNK_ELEMS];
                LocalTensor<half> localGrpMaxChunk = localGrpMax[chunkIdx * SINGLE_GROUP_MAX_ELEMS];
                if (runInfo.isFirstS2Loop && chunkIdx == 0U) {
                    if (isTileAllVisible) {
                        Mxfp4Api::SoftmaxNdCastNzMxfp4CallVF<true, false, half, uint8_t>(
                            pChunk, sChunk, ndMaxStageUB, localGrpMaxChunk, localGlobalMax, nd2nzIndexUB, actMAlign4,
                            actS2Chunk, runInfo.maskBase, static_cast<int32_t>(constInfo.gSize), s2Done);
                    } else {
                        Mxfp4Api::SoftmaxNdCastNzMxfp4CallVF<true, true, half, uint8_t>(
                            pChunk, sChunk, ndMaxStageUB, localGrpMaxChunk, localGlobalMax, nd2nzIndexUB, actMAlign4,
                            actS2Chunk, runInfo.maskBase, static_cast<int32_t>(constInfo.gSize), s2Done);
                    }
                } else {
                    if (isTileAllVisible) {
                        Mxfp4Api::SoftmaxNdCastNzMxfp4CallVF<false, false, half, uint8_t>(
                            pChunk, sChunk, ndMaxStageUB, localGrpMaxChunk, localGlobalMax, nd2nzIndexUB, actMAlign4,
                            actS2Chunk, runInfo.maskBase, static_cast<int32_t>(constInfo.gSize), s2Done);
                    } else {
                        Mxfp4Api::SoftmaxNdCastNzMxfp4CallVF<false, true, half, uint8_t>(
                            pChunk, sChunk, ndMaxStageUB, localGrpMaxChunk, localGlobalMax, nd2nzIndexUB, actMAlign4,
                            actS2Chunk, runInfo.maskBase, static_cast<int32_t>(constInfo.gSize), s2Done);
                    }
                }
            }
        } else {
            // CAUSAL: 全可见 tile (末行阈值 <= 0) 走无 mask 编译实例, 逐行 mask 开销整块不生成
            // 逐行阈值 = (maskBase + kvRow)*gSize - maskRem, 取 tile 内最大 kvRow 判全可见
            bool tileAllVisible =
                (runInfo.maskBase + static_cast<int32_t>(S2_BASE_SIZE) - 1) * static_cast<int32_t>(constInfo.gSize) -
                    runInfo.maskRem <=
                0;
            // CAUSAL: maskBase = k_tile - q_tile - (sk-sq), 逐行阈值 t = maskBase + kvRow,
            // 可见 ⇔ lane >= t*gSize - maskRem (lane 为 tile 内 M 行号; S1G 合轴 r=gS1*mBaseSize+lane)
            if (unlikely(runInfo.isFirstS2Loop)) {
                if (likely(runInfo.actMSize == S1_BASE_SIZE &&
                           runInfo.actSingleLoopS2Size == S2_BASE_SIZE)) { // s1=128, s2=256 softmax
                    if (HAS_MASK && tileAllVisible) {
                        Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<true, half, uint8_t, false, S2_BASE_SIZE,
                                                                       S1_BASE_SIZE>(
                            vec1Res, mm1Res, localGrpMax, localGlobalMax, nd2nzIndexUB,
                            static_cast<int32_t>(constInfo.gSize), runInfo.maskBase, runInfo.maskRem);
                    } else {
                        Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<true, half, uint8_t, HAS_MASK, S2_BASE_SIZE,
                                                                       S1_BASE_SIZE>(
                            vec1Res, mm1Res, localGrpMax, localGlobalMax, nd2nzIndexUB,
                            static_cast<int32_t>(constInfo.gSize), runInfo.maskBase, runInfo.maskRem);
                    }
                } else {
                    // s2 padding 32 multi
                    if (runInfo.actSingleLoopS2Size != runInfo.actSingleLoopS2SizeAlign) {
                        Mxfp4Api::Mm1ResPrePaddingAlignKvs32MultiCallVF<half>(
                            mm1Res, static_cast<uint16_t>(runInfo.actSingleLoopS2Size),
                            static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign));
                        PipeBarrier<PIPE_V>();
                    }
                    // softmax
                    if (runInfo.actSingleLoopS2SizeAlign == AttentionCommon::BYTE_BLOCK) { // softmax_padding_32
                        Mxfp4Api::SoftmaxWithGroupMaxAlignQs128Kvs32CallVF<true, half, uint8_t, HAS_MASK>(
                            vec1Res, mm1Res, localGrpMax, localGlobalMax, nd2nzIndexUB,
                            static_cast<int32_t>(constInfo.gSize), runInfo.maskBase, runInfo.maskRem);
                    } else { // softmax_padding_32_multi >= 64
                        Mxfp4Api::SoftmaxWithGroupMaxAlignQs128Kvs32MultiCallVF<true, half, uint8_t, HAS_MASK>(
                            vec1Res, mm1Res, localGrpMax, localGlobalMax, nd2nzIndexUB,
                            static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign),
                            static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign64),
                            static_cast<int32_t>(constInfo.gSize), runInfo.maskBase, runInfo.maskRem);
                    }
                }
            } else {
                if (likely(runInfo.actMSize == S1_BASE_SIZE &&
                           runInfo.actSingleLoopS2Size == S2_BASE_SIZE)) { // s1=128, s2=256 softmax
                    if (HAS_MASK && tileAllVisible) {
                        Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<false, half, uint8_t, false, S2_BASE_SIZE,
                                                                       S1_BASE_SIZE>(
                            vec1Res, mm1Res, localGrpMax, localGlobalMax, nd2nzIndexUB,
                            static_cast<int32_t>(constInfo.gSize), runInfo.maskBase, runInfo.maskRem);
                    } else {
                        Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<false, half, uint8_t, HAS_MASK, S2_BASE_SIZE,
                                                                       S1_BASE_SIZE>(
                            vec1Res, mm1Res, localGrpMax, localGlobalMax, nd2nzIndexUB,
                            static_cast<int32_t>(constInfo.gSize), runInfo.maskBase, runInfo.maskRem);
                    }
                } else {
                    // s2 padding 32 multi
                    if (runInfo.actSingleLoopS2Size != runInfo.actSingleLoopS2SizeAlign) {
                        Mxfp4Api::Mm1ResPrePaddingAlignKvs32MultiCallVF<half>(
                            mm1Res, static_cast<uint16_t>(runInfo.actSingleLoopS2Size),
                            static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign));
                        PipeBarrier<PIPE_V>();
                    }
                    // softmax
                    if (runInfo.actSingleLoopS2SizeAlign == AttentionCommon::BYTE_BLOCK) { // softmax_padding_32
                        Mxfp4Api::SoftmaxWithGroupMaxAlignQs128Kvs32CallVF<false, half, uint8_t, HAS_MASK>(
                            vec1Res, mm1Res, localGrpMax, localGlobalMax, nd2nzIndexUB,
                            static_cast<int32_t>(constInfo.gSize), runInfo.maskBase, runInfo.maskRem);
                    } else { // softmax_padding_32_multi >= 64
                        Mxfp4Api::SoftmaxWithGroupMaxAlignQs128Kvs32MultiCallVF<false, half, uint8_t, HAS_MASK>(
                            vec1Res, mm1Res, localGrpMax, localGlobalMax, nd2nzIndexUB,
                            static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign),
                            static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign64),
                            static_cast<int32_t>(constInfo.gSize), runInfo.maskBase, runInfo.maskRem);
                    }
                }
            }
        }

        Mutex::Unlock<PIPE_V>(SYNC_VEC1_RES_BUF0_MUTEX_ID + buffIdx);
        Mutex::Lock<PIPE_MTE3>(SYNC_VEC1_RES_BUF0_MUTEX_ID + buffIdx);

        if constexpr (IS_ND) {
            // P 在 L1 为 [s2/64 平面][M 行][32B], UB 侧为 [M 行][s2 的 fp4] 密排,
            // 按 32B 跨步各搬一个平面 (源行距 64B, 目的行距 32B)
            const uint32_t actMAlign4 = AlignUp4(runInfo.actMSize);
            // 每个 chunk 的 plane 跟随实际 actM 行数(512B 粒度), 与 cube 端 LoadPToL0 的 srcStride 对齐
            const uint32_t l1PlaneBytes = (AlignUp16(actMAlign4) >> FRACTAL_M_SHIFT) * BUFFER_SIZE_BYTE_512B;
            const uint32_t l1ChunkBytes = l1PlaneBytes * 2U;
            const uint32_t pL1SlotBase = (runInfo.loop % L1_P_BUFCNT) * MemLayout::L1_P_SLOT_SIZE;
            for (uint32_t chunkIdx = 0; chunkIdx < AIV_SUB_BLOCK_NUM; ++chunkIdx) {
                if (chunkIdx * QK_L0_S2_SPLIT_SIZE >= runInfo.actSingleLoopS2Size) {
                    break;
                }
                LocalTensor<uint8_t> pL1 = pL1Tensor[pL1SlotBase + chunkIdx * l1ChunkBytes];
                LocalTensor<uint8_t> pUb = vec1Res[chunkIdx * ND_P_CHUNK_BYTES];
                DataCopy(pL1, pUb, {static_cast<uint16_t>(actMAlign4), 1, 1, 0});
                DataCopy(pL1[l1PlaneBytes], pUb[C0_BYTES], {static_cast<uint16_t>(actMAlign4), 1, 1, 0});
            }
        } else if (likely(runInfo.actMSize == S1_BASE_SIZE &&
                          runInfo.actSingleLoopS2Size == S2_BASE_SIZE)) { // s1=128, s2=256 softmax
            constexpr uint16_t pRowBlocks = BUFFER_SIZE_BYTE_256B >> C0_SHIFT;
            constexpr uint32_t s2FullRepeatShift = 2U; // S2/4 次 256B 搬运覆盖双半平面
            DataCopy(pL1Tensor[(runInfo.loop % L1_P_BUFCNT) * MemLayout::L1_P_SLOT_SIZE], vec1Res,
                     {static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign >> s2FullRepeatShift), pRowBlocks,
                      pRowBlocks, 0});
        } else {
            constexpr uint16_t pRowBlocks = BUFFER_SIZE_BYTE_256B >> C0_SHIFT;
            constexpr uint32_t s2HalfRepeatShift = 3U; // S2/8 次 256B 搬运覆盖单半平面
            const uint32_t pL1SlotBase = (runInfo.loop % L1_P_BUFCNT) * MemLayout::L1_P_SLOT_SIZE;
            const uint16_t blockCnt = static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign >> s2HalfRepeatShift);
            DataCopy(pL1Tensor[pL1SlotBase], vec1Res, {blockCnt, pRowBlocks, pRowBlocks, 0});
            DataCopy(pL1Tensor[pL1SlotBase +
                               (runInfo.actSingleLoopS2SizeAlign64 >> s2HalfRepeatShift) * BUFFER_SIZE_BYTE_256B],
                     vec1Res[BUFFER_SIZE_BYTE_16K], {blockCnt, pRowBlocks, pRowBlocks, 0});
        }
        Mutex::Unlock<PIPE_MTE3>(SYNC_VEC1_RES_BUF0_MUTEX_ID + buffIdx);
    }

    __aicore__ inline void CopyGMaxUbToL1(const VecRunInfo& runInfo)
    {
        LocalTensor<half> localGlobalMax = GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx);
        const uint32_t l1DstOffset =
            runInfo.tileMaxIdx * L1_PAIR_GMAX_ELEMS + (1U - constInfo.subBlockIdx) * L1_SINGLE_GLOBAL_MAX_ELEMS;

        if (unlikely(runInfo.s2FirstStartVecCore != constInfo.subBlockIdx && runInfo.isC2Sync)) { // ~1/32结构频率
            DataCopy(localGlobalMaxL1[l1DstOffset], localGlobalMax, {1, GMAX_COPY_BLOCKS, 0, 0});
            return;
        }

        Mutex::Unlock<PIPE_V>(SYNC_GMAX_UB_TO_L1_BUF0_MUTEX_ID + runInfo.tileMaxIdx);
        Mutex::Lock<PIPE_MTE3>(SYNC_GMAX_UB_TO_L1_BUF0_MUTEX_ID + runInfo.tileMaxIdx);
        DataCopy(localGlobalMaxL1[l1DstOffset], localGlobalMax, {1, GMAX_COPY_BLOCKS, 0, 0});
    }

    __aicore__ inline void UpdatePScale(const VecRunInfo& runInfo)
    {
        LocalTensor<half> localGlobalMax1 = GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx);
        LocalTensor<half> localGlobalMax2 = GetPeerGlobalMaxUbByCurIdx(runInfo.tileMaxIdx);
        LocalTensor<half> softmaxMaxOld = softmaxMaxUB;
        LocalTensor<float> urs = GetUpdateScaleByCurIdx(runInfo.updateScaleNum);

        if (unlikely(runInfo.s2FirstStartVecCore != constInfo.subBlockIdx && runInfo.isC2Sync)) { // ~1/32结构频率
            if (unlikely(runInfo.curS2LoopIdx / 16 == 0)) {
                Mxfp4Api::computeOnlyScale<true, half, S1_BASE_SIZE>(localGlobalMax1, localGlobalMax2, softmaxMaxOld,
                                                                     urs, constInfo.subBlockIdx);
            } else {
                Mxfp4Api::computeOnlyScale<false, half, S1_BASE_SIZE>(localGlobalMax1, localGlobalMax2, softmaxMaxOld,
                                                                      urs, constInfo.subBlockIdx);
            }
            PipeBarrier<PIPE_V>();
            // FD: softmaxMaxUB 会被后续任务覆盖, 最终 max 须当场写 workspace 槽
            if (unlikely(runInfo.isLastS2Loop && runInfo.isS2SplitCore)) {
                CopyFdMaxOut(runInfo);
            }
            return;
        }

        uint16_t firstLoop = 0;
        uint16_t secondLoop = 0;
        uint16_t firstLoopStart = 0;
        uint16_t secondLoopStart = 0;

        GetPScaleParams(runInfo, firstLoopStart, firstLoop, secondLoopStart, secondLoop);

        LocalTensor<uint8_t> pscale1 = this->pscaleUB;
        LocalTensor<uint8_t> pscale2 = this->pscaleUB[firstLoop * SINGLE_PSCALE_BYTES];
        LocalTensor<half> localGroupMax1 = this->localGroupMaxUB[firstLoopStart * SINGLE_GROUP_MAX_ELEMS];
        LocalTensor<half> localGroupMax2 = this->localGroupMaxUB[secondLoopStart * SINGLE_GROUP_MAX_ELEMS];

        Mutex::Lock<PIPE_V>(SYNC_VEC1_RES_BUF0_MUTEX_ID);
        Mutex::Lock<PIPE_V>(SYNC_VEC1_RES_BUF1_MUTEX_ID);
        if (unlikely(runInfo.curS2LoopIdx / 16 == 0)) {
            Mxfp4Api::computePscale<true, half, S1_BASE_SIZE>(pscale1, pscale2, localGroupMax1, localGroupMax2,
                                                              localGlobalMax1, localGlobalMax2, softmaxMaxOld, urs,
                                                              firstLoop, secondLoop, constInfo.subBlockIdx);
        } else {
            Mxfp4Api::computePscale<false, half, S1_BASE_SIZE>(pscale1, pscale2, localGroupMax1, localGroupMax2,
                                                               localGlobalMax1, localGlobalMax2, softmaxMaxOld, urs,
                                                               firstLoop, secondLoop, constInfo.subBlockIdx);
        }
        Mutex::Unlock<PIPE_MTE3>(SYNC_GMAX_UB_TO_L1_BUF0_MUTEX_ID + runInfo.tileMaxIdx);
        Mutex::Unlock<PIPE_V>(SYNC_VEC1_RES_BUF0_MUTEX_ID);
        Mutex::Unlock<PIPE_V>(SYNC_VEC1_RES_BUF1_MUTEX_ID);
        Mutex::Lock<PIPE_MTE3>(SYNC_VEC1_RES_BUF0_MUTEX_ID);
        Mutex::Lock<PIPE_MTE3>(SYNC_VEC1_RES_BUF1_MUTEX_ID);

        DataCopy(pScaleL1[(constInfo.subBlockIdx + firstLoopStart) * SINGLE_PSCALE_BYTES], pscale1,
                 {static_cast<uint16_t>(firstLoop), PSCALE_COPY_BLOCKS, 0, PSCALE_COPY_BLOCKS});
        if (secondLoop != 0) {
            DataCopy(pScaleL1[(constInfo.subBlockIdx + secondLoopStart) * SINGLE_PSCALE_BYTES],
                     pscale1[firstLoop * SINGLE_PSCALE_BYTES],
                     {static_cast<uint16_t>(secondLoop), PSCALE_COPY_BLOCKS, 0, PSCALE_COPY_BLOCKS});
        }
        Mutex::Unlock<PIPE_MTE3>(SYNC_VEC1_RES_BUF0_MUTEX_ID);
        Mutex::Unlock<PIPE_MTE3>(SYNC_VEC1_RES_BUF1_MUTEX_ID);
        // FD: softmaxMaxUB 会被后续任务覆盖, 最终 max 须当场写 workspace 槽
        if (unlikely(runInfo.isLastS2Loop && runInfo.isS2SplitCore)) {
            CopyFdMaxOut(runInfo);
        }
    }

    // FD max partial: softmaxMaxUB 本 subblock 行段 [sub*64, +actM) 转 fp32 后写 workspace 槽
    // (softmaxMaxUB 会被后续任务覆盖, 须在 UpdatePScale 出终值处当场写)
    // 暂存借用 FA reuse 区 (与 pscaleUB/attentionTransUB 同区), 必须持 vec1Res 所有权锁: V 写一段、MTE3 读一段
    __aicore__ inline void CopyFdMaxOut(const VecRunInfo& runInfo)
    {
        uint32_t vec2MBaseSize = S1_SUB_BLOCK_SIZE;
        uint32_t rowBase = constInfo.subBlockIdx * vec2MBaseSize;
        uint32_t actDealMSize = (constInfo.subBlockIdx == 0) ?
                                    (runInfo.actMSize < vec2MBaseSize ? runInfo.actMSize : vec2MBaseSize) :
                                    (runInfo.actMSize > vec2MBaseSize ? runInfo.actMSize - vec2MBaseSize : 0);
        if (actDealMSize == 0) {
            return;
        }
        uint64_t slotRow = (uint64_t)runInfo.faTmpOutWsPos * S1_BASE_SIZE + rowBase;
        Mutex::Lock<PIPE_V>(SYNC_VEC1_RES_BUF0_MUTEX_ID);
        Mutex::Lock<PIPE_V>(SYNC_VEC1_RES_BUF1_MUTEX_ID);
        Cast(fdMaxStage_, softmaxMaxUB[rowBase], RoundMode::CAST_NONE, actDealMSize);
        // 管线 max 为 log2 域, 归约侧按 exp(差值) 重标定, 此处换算到 ln 域存储
        Muls(fdMaxStage_, fdMaxStage_, Mxfp4Api::LN2, actDealMSize);
        Mutex::Unlock<PIPE_V>(SYNC_VEC1_RES_BUF0_MUTEX_ID);
        Mutex::Unlock<PIPE_V>(SYNC_VEC1_RES_BUF1_MUTEX_ID);
        Mutex::Lock<PIPE_MTE3>(SYNC_VEC1_RES_BUF0_MUTEX_ID);
        Mutex::Lock<PIPE_MTE3>(SYNC_VEC1_RES_BUF1_MUTEX_ID);
        DataCopyExtParams params{1, static_cast<uint32_t>(actDealMSize * sizeof(float)), 0, 0, 0};
        DataCopyPad(fdMaxFdGm[slotRow], fdMaxStage_, params);
        Mutex::Unlock<PIPE_MTE3>(SYNC_VEC1_RES_BUF0_MUTEX_ID);
        Mutex::Unlock<PIPE_MTE3>(SYNC_VEC1_RES_BUF1_MUTEX_ID);
    }

    // FD partial 写出: acc 槽存未归一化局部分子 (attentionOutUB [d=128][m=64] fp32 → [slot][d=128][m=128]),
    // sum 紧凑 1 fp32/行; max 已在 UpdatePScale 写出, 最终 out 由归并 pass 合成
    __aicore__ inline void CopyFdPartialOut(const VecRunInfo& runInfo, uint32_t actDealMSize)
    {
        uint32_t mSize = S1_BASE_SIZE / 2;
        uint32_t rowBase = constInfo.subBlockIdx * mSize;
        uint64_t slotRow = (uint64_t)runInfo.faTmpOutWsPos * S1_BASE_SIZE + rowBase;
        // acc/sum 均由 V 段产出, 经 attn buffer mutex 把 V 完成态传给 MTE3
        Mutex::Unlock<PIPE_V>(SYNC_ATTN_BUF_MUTEX_ID);
        Mutex::Lock<PIPE_MTE3>(SYNC_ATTN_BUF_MUTEX_ID);
        // acc: UB [d][m] 行距 256B → GM [d][m=128] 行距 512B, 只落本 subblock 的 m 段
        DataCopyExtParams accParams{static_cast<uint16_t>(constInfo.dSize),
                                    static_cast<uint32_t>(mSize * sizeof(float)), 0,
                                    static_cast<uint32_t>(mSize * sizeof(float)), 0};
        DataCopyPad(fdAccumOutFdGm[(uint64_t)runInfo.faTmpOutWsPos * D_BASE_SIZE * S1_BASE_SIZE + rowBase],
                    attentionOutUB, accParams);
        // sum 紧凑 fp32 槽直出 (槽内每行 1 个 fp32; globalRowsumUB 为本 subblock 行段)
        DataCopyExtParams compactParams{1, static_cast<uint32_t>(actDealMSize * sizeof(float)), 0, 0, 0};
        DataCopyPad(fdSumFdGm[slotRow], globalRowsumUB, compactParams);
        Mutex::Unlock<PIPE_MTE3>(SYNC_ATTN_BUF_MUTEX_ID);
    }

    __aicore__ inline void ComputeVec2(const VecRunInfo& runInfo)
    {
        LocalTensor<float> urs = GetUpdateScaleByCurIdx(runInfo.updateScaleNum);

        // 锁与数值初始化必须分开判定：
        //   锁：沿用 master 的"前 16 个 tile 都取锁"语义。本 subblock 在 actDealMSize==0 的收尾路径
        //       有一次未配对的 Unlock，依赖这段超配的锁计数；若收紧成"只首 tile 取锁"，两个 AIV
        //       子块变成严格互斥，持有方等 peer 数据、peer 等锁 → 死锁
        //       （实测 B=33/4K、B=64/64K 必挂，与 FD、与 batch>核数均无关）。
        //   数值：只有本核 s2 循环的第一个 tile 做初始化，其后一律累加。
        if (unlikely(runInfo.curS2LoopIdx / 16 == 0)) {
            Mutex::Lock<PIPE_V>(SYNC_ATTN_BUF_MUTEX_ID);
            Mxfp4Api::processUpdate<false>(attentionOutUB, mm2ResUB, urs, globalRowsumUB, localRowsumUB);
        } else {
            Mxfp4Api::processUpdate<true>(attentionOutUB, mm2ResUB, urs, globalRowsumUB, localRowsumUB);
        }

        if (unlikely(runInfo.isLastS2Loop)) {
            uint32_t vec2MBaseSize = S1_SUB_BLOCK_SIZE;
            uint32_t actDealMSize = runInfo.actMSize < vec2MBaseSize ? runInfo.actMSize : vec2MBaseSize;
            if (constInfo.subBlockIdx != 0) {
                actDealMSize = runInfo.actMSize < vec2MBaseSize ? 0 : (runInfo.actMSize - vec2MBaseSize);
            }
            PipeBarrier<PIPE_V>();
            if (unlikely(runInfo.isS2SplitCore)) { // FD: 本行 S2 被切, partial 写 workspace, 最终 out 由归并 pass 写出
                if (actDealMSize != 0) {
                    CopyFdPartialOut(runInfo, actDealMSize);
                } else {
                    Mutex::Unlock<PIPE_V>(SYNC_ATTN_BUF_MUTEX_ID);
                }
                return;
            }
            if (actDealMSize != 0) {
                Mutex::Lock<PIPE_V>(SYNC_VEC1_RES_BUF0_MUTEX_ID);
                Mutex::Lock<PIPE_V>(SYNC_VEC1_RES_BUF1_MUTEX_ID);
                LocalTensor<float> outTensorFp32Ub = attentionTransUB.template ReinterpretCast<float>();
                Mxfp4Api::processOut(outTensorFp32Ub, attentionOutUB, globalRowsumUB);
                Mutex::Unlock<PIPE_V>(SYNC_VEC1_RES_BUF0_MUTEX_ID);
                Mutex::Unlock<PIPE_V>(SYNC_VEC1_RES_BUF1_MUTEX_ID);
                Mutex::Lock<PIPE_MTE3>(SYNC_VEC1_RES_BUF0_MUTEX_ID);
                Mutex::Lock<PIPE_MTE3>(SYNC_VEC1_RES_BUF1_MUTEX_ID);
                LocalTensor<OUT_T> outTensorBf16Ub = attentionTransUB.template ReinterpretCast<OUT_T>();
                LocalTensor<OUT_T> attentionOutUBBf16 = attentionOutUB.template ReinterpretCast<OUT_T>();
                uint32_t columnCnt = constInfo.dSize + AttentionCommon::BYTE_BLOCK / sizeof(OUT_T);
                DataCopy(attentionOutUBBf16, outTensorBf16Ub, actDealMSize * columnCnt);
                Mutex::Unlock<PIPE_MTE3>(SYNC_VEC1_RES_BUF0_MUTEX_ID);
                Mutex::Unlock<PIPE_MTE3>(SYNC_VEC1_RES_BUF1_MUTEX_ID);

                Mutex::Unlock<PIPE_V>(SYNC_ATTN_BUF_MUTEX_ID);
                Mutex::Lock<PIPE_MTE3>(SYNC_ATTN_BUF_MUTEX_ID);

                GmCoord gmCoord;
                gmCoord.bIdx = runInfo.bIdx;
                gmCoord.n2Idx = runInfo.n2Idx;
                gmCoord.gS1Idx = runInfo.gS1Idx + constInfo.subBlockIdx * vec2MBaseSize;
                gmCoord.dIdx = 0;
                gmCoord.gS1DealSize = actDealMSize;
                gmCoord.dDealSize = constInfo.dSize;

                FaUbTensor<OUT_T> ubTensor{
                    .tensor = attentionOutUBBf16, .rowCount = actDealMSize, .colCount = columnCnt};

                AttenOutUbToGm(outGmTensor, ubTensor, gmCoord);
            } else {
                Mutex::Unlock<PIPE_V>(SYNC_ATTN_BUF_MUTEX_ID);
                return;
            }
            Mutex::Unlock<PIPE_MTE3>(SYNC_ATTN_BUF_MUTEX_ID);
        }
    }

    __aicore__ inline void ClearOutput()
    {
        InitOutputSingleCore();
        SyncAll();
    }

    __aicore__ inline void InitOutputSingleCore()
    {
        int64_t tSize =
            (LAYOUT_Q == QFA_LAYOUT::TND) ? static_cast<int64_t>(constInfo.t1Size) : constInfo.bSize * constInfo.s1Size;

        int64_t totalOutputSize = tSize * constInfo.n2Size * constInfo.gSize * constInfo.dSizeV;
        int64_t singleCoreSize =
            (totalOutputSize + (2 * constInfo.coreNum) - 1) / (2 * constInfo.coreNum); // 2 means c:v = 1:2
        int64_t tailSize = totalOutputSize - constInfo.aivIdx * singleCoreSize;
        int64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;

        if (likely(singleInitOutputSize > 0)) {
            Mutex::Lock<PIPE_V>(SYNC_INIT_OUTPUT_MUTEX_ID);
            constexpr int64_t initChunkSize = MemLayout::UB_INIT_OUTPUT_BYTES / sizeof(OUT_T);
            LocalTensor<OUT_T> initUb(TPosition::VECCALC, MemLayout::UB_MM1_RES_BASE,
                                      static_cast<uint32_t>(initChunkSize));
            Duplicate<OUT_T>(initUb, static_cast<OUT_T>(0), initChunkSize);
            Mutex::Unlock<PIPE_V>(SYNC_INIT_OUTPUT_MUTEX_ID);
            Mutex::Lock<PIPE_MTE3>(SYNC_INIT_OUTPUT_MUTEX_ID);
            int64_t yOffset = constInfo.aivIdx * singleCoreSize;
            int64_t movRound = singleInitOutputSize / initChunkSize;
            int64_t movTail = singleInitOutputSize - movRound * initChunkSize;
            DataCopyExtParams ub2GmParams{1, static_cast<uint32_t>(initChunkSize * sizeof(OUT_T)), 0, 0, 0};
            for (int64_t i = 0; i < movRound; ++i) {
                DataCopyPad(outGmTensor.gmTensor[yOffset], initUb, ub2GmParams);
                yOffset += initChunkSize;
            }
            if (movTail != 0) {
                ub2GmParams.blockLen = static_cast<uint32_t>(movTail * sizeof(OUT_T));
                DataCopyPad(outGmTensor.gmTensor[yOffset], initUb, ub2GmParams);
            }
            Mutex::Unlock<PIPE_MTE3>(SYNC_INIT_OUTPUT_MUTEX_ID);
        }
    }

    // V2 attentionOut GM初始化
    __aicore__ inline void InitAttentionOutBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize,
                                                  uint32_t qSeqSize, uint32_t headDim,
                                                  const SeqLensTool<LAYOUT_Q, SEQLEN_T>& qSeqLensTool,
                                                  FaGmTensor<OUT_T, OUT_FORMAT, SEQLEN_T, OUT_IS_TND>& outGmTensor,
                                                  __gm__ uint8_t* attentionOut)
    {
        outGmTensor.gmTensor.SetGlobalBuffer((__gm__ OUT_T*)attentionOut);
        if constexpr (GmLayoutParams<OUT_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_BNGSD) {
            outGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim, qSeqLensTool.seqUsedParser);
        } else if constexpr (GmLayoutParams<OUT_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_TND) {
            outGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, qSeqLensTool.cuSeqLensParser);
        }
    }

    // buffer id 获取
    __aicore__ inline uint32_t GetBufferIdx(const uint32_t loop)
    {
        uint32_t vecNum = 2;
        uint32_t doubleBuffer = 2;
        return loop / vecNum % doubleBuffer;
    }

    __aicore__ inline LocalTensor<half> GetPeerGlobalMaxUbByCurIdx(uint32_t spaceIdx)
    {
        return peerGlobalMaxUB[spaceIdx * L1_SINGLE_GLOBAL_MAX_ELEMS];
    }

    __aicore__ inline LocalTensor<half> GetLocalGlobalMaxUbByCurIdx(uint32_t spaceIdx)
    {
        return localGlobalMaxUB[spaceIdx * L1_SINGLE_GLOBAL_MAX_ELEMS];
    }

    __aicore__ inline LocalTensor<half> GetLocalGrpMaxUbByLoopIdx(uint32_t loop)
    {
        uint32_t spaceIdx = (loop & ~1U) % L1_P_BUFCNT;
        return localGroupMaxUB[spaceIdx * SINGLE_GROUP_MAX_ELEMS];
    }

    __aicore__ inline LocalTensor<float> GetUpdateScaleByCurIdx(uint32_t spaceIdx)
    {
        return updateScaleUB[spaceIdx * MemLayout::UB_UPDATE_SCALE_ELEMS];
    }

    __aicore__ inline void GetPScaleParams(const VecRunInfo& runInfo, uint16_t& firstLoopStart, uint16_t& firstLoop,
                                           uint16_t& secondLoopStart, uint16_t& secondLoop)
    {
        uint32_t subBlockIdx = constInfo.subBlockIdx;
        uint16_t isLoopFirstTaskVecCore = (subBlockIdx == runInfo.s2FirstStartVecCore);
        uint32_t loop = runInfo.loop;
        constexpr uint32_t groupMaxSpaceLen = L1_P_BUFCNT;
        constexpr uint32_t wholeProcessLoop = S2_LOOP_BATCH;

        uint32_t curS2LoopIdx = runInfo.curS2LoopIdx;
        // 求单核目前为止，计算对应的第几个softmax(即第几个groupmax 8*128)（跨batch）
        // 等价groupMaxEndLoop = (loop % 2 == 0) ? ((subBlockIdx == 0) ? (loop / 2) : ((loop / 2) - 1)) : (loop / 2);
        uint32_t groupMaxEndLoop = (loop >> 1) - (subBlockIdx != 0 && loop % 2 == 0);
        // 这一轮pscale的任务loop在groupMax空间下发的groupMaxEndIdx，*2的原因是因为groupmax一片空间承载4*128
        uint32_t groupMaxEndIdx = groupMaxEndLoop * 2 % groupMaxSpaceLen + 1;

        // toProcessGroupMaxLoopLen 求当前FD切核对应的Tile(16个softmax是一个tile)在每个核上有占用几片groupmax(4*128)空间
        uint16_t toProcessGroupMaxLoopLen =
            (curS2LoopIdx + 1) - (curS2LoopIdx / wholeProcessLoop) * wholeProcessLoop + isLoopFirstTaskVecCore;
        toProcessGroupMaxLoopLen = toProcessGroupMaxLoopLen / 2 * 2;
        toProcessGroupMaxLoopLen =
            toProcessGroupMaxLoopLen < wholeProcessLoop ? toProcessGroupMaxLoopLen : wholeProcessLoop;
        firstLoop = (toProcessGroupMaxLoopLen / 2 + 1) / 2 * 2;
        secondLoop = toProcessGroupMaxLoopLen - firstLoop;
        int32_t firstLoopStartNotU = groupMaxEndIdx - toProcessGroupMaxLoopLen + 1;
        if (firstLoopStartNotU < 0) {
            firstLoopStart = firstLoopStartNotU + groupMaxSpaceLen;
            firstLoop = groupMaxSpaceLen - firstLoopStart;
            secondLoop = toProcessGroupMaxLoopLen - firstLoop;
            secondLoopStart = 0;
        } else {
            firstLoopStart = firstLoopStartNotU;
            secondLoopStart = firstLoopStart + firstLoop; // 向上对齐到2
        }
        // 两片groupmax空间对应其中的一个softmax任务
        firstLoop /= 2;
        secondLoop /= 2;
    }
};
} // namespace QFA_KERNEL
#endif // QUANT_FLASH_ATTN_BLOCK_VECTOR_DN_H_
