/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fia_kernel_legacy_arch31.h
 * \brief arch31 通用在线 softmax kernel（BNSD / BSH / BSND 共用一套循环）
 *
 * 单核单 kernel + AIC/AIV 混合执行，模板参数 FIAT::layout 选择 offset/stride 策略：
 *  for b in [0, B):
 *    for hIdx in [0, H):
 *      for s1Tile in [0, S1, M_BASE):
 *        for s2Tile in [0, S2, N_BASE):
 *          Mm1(QK^T) -> online softmax -> Mm2(PV) -> AccumulateO
 *        FinalizeAndCopyOut
 */
#ifndef FIA_KERNEL_LEGACY_ARCH31_H
#define FIA_KERNEL_LEGACY_ARCH31_H

#include "fia_kernel_base_arch31.h"
#include "fia_layout_traits_arch31.h"
#include "fia_block_cube_nonquant_arch31.h"
#include "fia_block_vec_nonquant_arch31.h"

namespace AttentionCommonArch31 {

template <typename FIAT, typename CubeBlockType = FiaBlockCubeNonQuantArch31<FIAT>,
          typename VecBlockType = FiaBlockVecNonQuantArch31<FIAT>>
class FiaKernelLegacyArch31 : public FiaKernelBaseArch31<FIAT> {
public:
    using Base = FiaKernelBaseArch31<FIAT>;
    using LayoutTraits = FiaLayoutTraitsArch31<FIAT::layout>;
    using Q_T = typename FIAT::queryType;
    using KV_T = typename FIAT::kvType;
    using OUT_T = typename FIAT::outputType;

    using Base::attentionOutGm;
    using Base::attenMaskGm;
    using Base::constInfo;
    using Base::HeadDim;
    using Base::keyGm;
    using Base::mm1ResGm;
    using Base::mm2ResGm;
    using Base::queryGm;
    using Base::softmaxPFp16Gm;
    using Base::valueGm;

    // 带宽微基准：单条搬运指令使用尽量大的 L1 分块（X90 L1 1MB / 9030 L1 512KB）。
    // 单 burst 上限 32KB，用 blockCount 把整块拼成一条指令（块间 gap=0，地址连续）。
    static constexpr uint32_t BW_BENCH_MAX_BURST_BYTES = 32U * 1024U;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
    static constexpr uint32_t BW_BENCH_CHUNK_BYTES = 960U * 1024U;
#else
    static constexpr uint32_t BW_BENCH_CHUNK_BYTES = 480U * 1024U;
#endif
    static_assert(BW_BENCH_CHUNK_BYTES / BW_BENCH_MAX_BURST_BYTES <= 4095U,
                  "blockCount exceeds hardware limit (UINT12_MAX)");

    __aicore__ inline FiaKernelLegacyArch31() {}

    __aicore__ inline void Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                __gm__ uint8_t* attenMask, __gm__ uint8_t* attentionOut, __gm__ uint8_t* workspace,
                                __gm__ uint8_t* tiling, TPipe* pipe)
    {
        this->InitBase(query, key, value, attenMask, attentionOut, workspace, tiling);
        if (constInfo.bwBench) {
            pipe->InitBuffer(bwBenchL1Buf, BW_BENCH_CHUNK_BYTES);
            return;
        }
        cubeService.Init(queryGm, keyGm, valueGm, mm1ResGm, softmaxPFp16Gm, mm2ResGm, constInfo, pipe);
        vecService.Init(mm1ResGm, softmaxPFp16Gm, mm2ResGm, attentionOutGm, attenMaskGm, attenMask, constInfo, pipe);
    }

    __aicore__ inline void Process()
    {
        if (constInfo.bwBench) {
            ProcessBwBench();
            return;
        }
        ProcessLegacy();
    }

private:
    // 只做 GM->L1（MTE2）与 L1->GM（MTE3）搬运，两个方向严格串行，便于单独测带宽。
    __aicore__ inline void ProcessBwBench()
    {
        const uint64_t totalElems = constInfo.batchSize * constInfo.qHeadNum * constInfo.qSeqSize * constInfo.headDim;
        if (totalElems == 0) {
            return;
        }
        constexpr uint32_t kBlockBytes = 32U;
        constexpr uint64_t kChunkElems = BW_BENCH_CHUNK_BYTES / sizeof(half);
        const uint32_t repeat = (constInfo.bwBenchRepeat != 0) ? constInfo.bwBenchRepeat : 1U;
        const uint64_t chunkCnt = (totalElems + kChunkElems - 1ULL) / kChunkElems;
        LocalTensor<half> l1Tensor = bwBenchL1Buf.Get<half>();

        SetFlag<HardEvent::MTE3_MTE2>(0);
        for (uint32_t r = 0; r < repeat; r++) {
            for (uint64_t c = 0; c < chunkCnt; c++) {
                const uint64_t off = c * kChunkElems;
                const uint64_t left = totalElems - off;
                const uint32_t n = static_cast<uint32_t>((left < kChunkElems) ? left : kChunkElems);
                const uint32_t nBytes = n * static_cast<uint32_t>(sizeof(half));
                // 整 burst 部分一次指令搬完；不足一个 burst 的尾块单独发一条。
                const uint32_t fullBursts = nBytes / BW_BENCH_MAX_BURST_BYTES;
                const uint32_t tailBytes = nBytes - fullBursts * BW_BENCH_MAX_BURST_BYTES;
                constexpr uint32_t kBurstElems = BW_BENCH_MAX_BURST_BYTES / sizeof(half);
                const uint64_t tailElemOff = static_cast<uint64_t>(fullBursts) * kBurstElems;

                WaitFlag<HardEvent::MTE3_MTE2>(0);
                if (fullBursts > 0) {
                    DataCopyParams copyParams;
                    copyParams.blockCount = static_cast<uint16_t>(fullBursts);
                    copyParams.blockLen = static_cast<uint16_t>(BW_BENCH_MAX_BURST_BYTES / kBlockBytes);
                    copyParams.srcStride = 0;
                    copyParams.dstStride = 0;
                    DataCopy(l1Tensor, queryGm[off], copyParams);
                }
                if (tailBytes > 0) {
                    DataCopyParams copyParams;
                    copyParams.blockCount = 1;
                    copyParams.blockLen = static_cast<uint16_t>(tailBytes / kBlockBytes);
                    copyParams.srcStride = 0;
                    copyParams.dstStride = 0;
                    DataCopy(l1Tensor[tailElemOff], queryGm[off + tailElemOff], copyParams);
                }
                SetFlag<HardEvent::MTE2_MTE3>(0);
                WaitFlag<HardEvent::MTE2_MTE3>(0);
                if (fullBursts > 0) {
                    DataCopyParams copyParams;
                    copyParams.blockCount = static_cast<uint16_t>(fullBursts);
                    copyParams.blockLen = static_cast<uint16_t>(BW_BENCH_MAX_BURST_BYTES / kBlockBytes);
                    copyParams.srcStride = 0;
                    copyParams.dstStride = 0;
                    DataCopy(attentionOutGm[off], l1Tensor, copyParams);
                }
                if (tailBytes > 0) {
                    DataCopyParams copyParams;
                    copyParams.blockCount = 1;
                    copyParams.blockLen = static_cast<uint16_t>(tailBytes / kBlockBytes);
                    copyParams.srcStride = 0;
                    copyParams.dstStride = 0;
                    DataCopy(attentionOutGm[off + tailElemOff], l1Tensor[tailElemOff], copyParams);
                }
                SetFlag<HardEvent::MTE3_MTE2>(0);
            }
        }
        WaitFlag<HardEvent::MTE3_MTE2>(0);
    }

    __aicore__ inline void ProcessLegacy()
    {
        uint32_t B = static_cast<uint32_t>(constInfo.batchSize);
        uint32_t H = static_cast<uint32_t>(constInfo.qHeadNum);
        uint32_t KvH = static_cast<uint32_t>(constInfo.kvHeadNum);
        uint32_t group = H / KvH;
        uint32_t S1 = static_cast<uint32_t>(constInfo.qSeqSize);
        uint32_t S2 = static_cast<uint32_t>(constInfo.kvSeqSize);
        uint32_t D = static_cast<uint32_t>(constInfo.headDim);
        uint32_t M_BASE = constInfo.mBaseSize;
        uint32_t N_BASE = constInfo.nBaseSize;
        uint32_t dInner = constInfo.dInner;

        if (this->hasTensorMask_) {
            SetFlag<HardEvent::V_MTE2>(ARCH31_EVENT_ID_MASK);
        }
        SetFlag<HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_K);
        SetFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_V);
        SetFlag<HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C);

        FiaSeqCtxArch31 seq;
        seq.s1Size = S1;
        seq.s2Size = S2;

        // pOut 只有一个 slot：每个 tile 的 AccO 读完 PV 后，下一 tile 的 Fixpipe 才能覆盖写。
        bool pvFree = false;
        for (uint32_t bIdx = 0; bIdx < B; bIdx++) {
            for (uint32_t hIdx = 0; hIdx < H; hIdx++) {
                uint32_t kvHeadIdx = hIdx / group;
                for (uint32_t s1Tile = 0; s1Tile < S1; s1Tile += M_BASE) {
                    uint32_t mDeal = Min(M_BASE, S1 - s1Tile);
                    vecService.InitAccumulators(mDeal, dInner);

                    RunInfoArch31 info;
                    info.bIdx = bIdx;
                    info.hIdx = hIdx;
                    info.kvHeadIdx = kvHeadIdx;
                    info.s1Tile = s1Tile;
                    info.mDeal = mDeal;
                    info.dInner = dInner;
                    LayoutTraits::FillRowOffsets(info, constInfo, bIdx, hIdx, s1Tile, seq);

                    for (uint32_t s2Tile = 0; s2Tile < S2; s2Tile += N_BASE) {
                        uint32_t nDeal = Min(N_BASE, S2 - s2Tile);
                        info.s2Tile = s2Tile;
                        info.nDeal = nDeal;
                        info.isFirstS2Loop = (s2Tile == 0);
                        info.isLastS2Loop = (s2Tile + N_BASE >= S2);
                        info.isGlobalLastTile =
                            (bIdx + 1 == B) && (hIdx + 1 == H) && (s1Tile + M_BASE >= S1) && info.isLastS2Loop;
                        LayoutTraits::FillTileOffsets(info, constInfo, bIdx, hIdx, kvHeadIdx, s1Tile, s2Tile, seq);

                        // Cube Stage 1: QK^T -> UB（pOut，省去 L0C->GM->UB 往返）
                        if (pvFree) {
                            WaitFlag<HardEvent::V_FIX>(ARCH31_EVENT_ID_MM1FREE_P0);
                        }
                        cubeService.ComputeMm1(info, true, vecService.POutTensor(info));
                        SetFlag<HardEvent::FIX_V>(ARCH31_EVENT_ID_MM1);

                        vecService.CopyAttenMaskGmToUb(info);

                        // Vector Stage 1: online softmax
                        WaitFlag<HardEvent::FIX_V>(ARCH31_EVENT_ID_MM1);
                        // 在线 softmax + scale + mask + P Cast
                        vecService.ComputeVec1OnlineSoftmax(info);
                        SetFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_P);
                        WaitFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_P);
                        // P 落 L1（on-chip），供 Mm2 直接读取
                        vecService.CopyPUbToL1Nd2Nz(info, cubeService.GetPL1Tensor(0U));
                        SetFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_PL1RDY);
                        WaitFlag<HardEvent::MTE3_MTE1>(ARCH31_EVENT_ID_PL1RDY);

                        // Cube Stage 2: attn V -> UB（pOut）
                        cubeService.ComputeMm2(info, true, vecService.POutTensor(info));
                        SetFlag<HardEvent::FIX_V>(ARCH31_EVENT_ID_MM2);
                        WaitFlag<HardEvent::FIX_V>(ARCH31_EVENT_ID_MM2);

                        // Vector Stage 2: 在线 O 累积
                        vecService.AccumulateO(info);
                        SetFlag<HardEvent::V_FIX>(ARCH31_EVENT_ID_MM1FREE_P0);
                        pvFree = true;
                    }
                    // S2 循环结束：最终归一化 + Cast
                    vecService.FinalizeAndCopyOut(info);
                    SetFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_OUT);
                    WaitFlag<HardEvent::V_MTE3>(ARCH31_EVENT_ID_OUT);
                    vecService.CopyOutFp16UbToGm(info);
                    SetFlag<HardEvent::MTE3_MTE2>(ARCH31_EVENT_ID_MTE3_DRAIN);
                    WaitFlag<HardEvent::MTE3_MTE2>(ARCH31_EVENT_ID_MTE3_DRAIN);
                }
            }
        }
        if (pvFree) {
            WaitFlag<HardEvent::V_FIX>(ARCH31_EVENT_ID_MM1FREE_P0);
        }
        if (this->hasTensorMask_) {
            WaitFlag<HardEvent::V_MTE2>(ARCH31_EVENT_ID_MASK);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_QP);
        WaitFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_K);
        WaitFlag<HardEvent::MTE1_MTE2>(ARCH31_EVENT_ID_L1_V);
        WaitFlag<HardEvent::M_MTE1>(ARCH31_EVENT_ID_L0AB);
        WaitFlag<HardEvent::FIX_M>(ARCH31_EVENT_ID_L0C);
    }

    CubeBlockType cubeService;
    VecBlockType vecService;
    TBuf<TPosition::A1> bwBenchL1Buf;
};

} // namespace AttentionCommonArch31

#endif // FIA_KERNEL_LEGACY_ARCH31_H
