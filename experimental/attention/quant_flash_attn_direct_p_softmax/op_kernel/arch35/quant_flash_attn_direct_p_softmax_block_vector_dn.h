/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 */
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
 * \file quant_flash_attn_direct_p_softmax_block_vector_dn.h
 * \brief
 */
#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_QUANT_FLASH_ATTN_DIRECT_P_SOFTMAX_BLOCK_VECTOR_DN_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_QUANT_FLASH_ATTN_DIRECT_P_SOFTMAX_BLOCK_VECTOR_DN_H_

#include "vf/vf_softmax_dn_cast_nz_mxfp4_qs128_kvs256.h"
#include "vf/vf_softmax_dn_cast_nz_mxfp4_align_qs128_kvs32.h"
#include "vf/vf_softmax_dn_cast_nz_mxfp4_align_qs128_kvs32_multi.h"
#include "vf/vf_nd2nz_indexes_dn_mxfp4.h"
#include "vf/vf_computeScale_dn_mxfp4.h"
#include "vf/vf_updateScale_dn_mxfp4.h"
#include "vf/vf_attenOut_dn_mxfp4.h"
#include "vf/vf_onlyUpdateScale_dn_mxfp4.h"
#include "cra_config.h"
#include "cra_stage_debug.h"
#if CRA_QROW64_HYBRID_ENABLE
#include "cra_scalar_fallback_message.h"
#endif
#if CRA_QROW64_V20_ENABLE
#include "vf/vf_softmax_qrow64_v20.h"
#endif
#if CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
#include "vf/vf_softmax_qs128_kvs64_dense_s.h"
#endif
#if CRA_DENSE64_STATIC_GROUP_ENABLE
#include "vf/vf_softmax_qs128_kvs64_dense_s_static.h"
#endif
#if CRA_DENSE64_ADDRESS_ABI_ENABLE
#include "vf/vf_softmax_qs128_kvs64_dense_s_address.h"
#endif
#if CRA_TILE_READY_EXECUTOR_ENABLE
#include "cra_tile_ready_executor.h"
#endif
#include "vf/vf_mm1_res_pre_padding_align_kvs32_multi.h"

#include "quant_flash_attn_direct_p_softmax_template_tiling_key.h"
#include "quant_flash_attn_direct_p_softmax_common_def.h"
#include "../../common/op_kernel/memcopy/fa_gm_tensor.h"
#include "../../common/op_kernel/memcopy/fa_ub_tensor.h"
#include "../../common/op_kernel/memcopy/copy_ub_to_gm.h"

using namespace AscendC;
using namespace AscendC::Impl::Detail;

namespace QFA_DIRECT_P_SOFTMAX_KERNEL {

template <QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_OUT>
__aicore__ inline constexpr GmFormat GetAttentionOutGmFormat()
{
    static_assert((LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) ||
                      (LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) ||
                      (LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND),
                  "Get OUT GmFormat fail, LAYOUT_OUT is incorrect");
    if constexpr (LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) {
        return GmFormat::BSNGD;
    } else if constexpr (LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) {
        return GmFormat::BNGSD;
    } else if constexpr (LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND) {
        return GmFormat::TNGD;
    }
}

template <QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_OUT>
__aicore__ inline constexpr UbFormat GetOutUbFormat()
{
    static_assert((LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) ||
                      (LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) ||
                      (LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND),
                  "Get OutAttention UB GmFormat fail, LAYOUT is incorrect");
    if constexpr (LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND || LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND) {
        return UbFormat::S1G;
    } else if constexpr (LAYOUT_OUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) {
        return UbFormat::GS1;
    }
}

template <typename QFAT>
class QuantFlashAttnDirectPSoftmaxBlockVectorDn {
public:
    /* =================编译期常量的基本块信息================= */
    using OUT_T = typename QFAT::outputType;
    using SEQLEN_T = uint32_t;
    static constexpr bool SOFTMAX_DN = true;
    static constexpr bool PAGE_ATTENTION = QFAT::pageAttention;
    static constexpr bool HAS_MASK = QFAT::hasMask;

    static constexpr QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_Q = QFAT::qLayout;
    static constexpr QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_KV = QFAT::kvLayout;
    static constexpr QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_OUT = QFAT::outLayout;

private:
#if CRA_QROW64_V20_ENABLE && CRA_QROW64_UB_CLEAN_ENABLE
    // The existing executor eligibility is decided once, before output clear.
    // Other runtime shapes keep the complete legacy UB path.
    bool useCompactQuery64Ub = false;
#endif
    // 初始化基础常量
    const ConstInfo& constInfo;
#if CRA_FIXPIPE_AFFINE_ENABLE
    half craFixpipeGroupScale;
#endif
    const SeqLensTool<LAYOUT_Q, SEQLEN_T>& qSeqLensTool;
    const SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool;

    static constexpr uint16_t s1BaseSize = 128;
    static constexpr uint16_t s2BaseSize = 256;
    static constexpr uint32_t dBaseSize = 128;
    static constexpr uint32_t dVBaseSize = 128;

    static constexpr half MINNEG_VALUE = -65504;
    static constexpr uint32_t UPDATE_LEN_SIZE = 64;

    static constexpr uint32_t LOCAL_GROUP_MAX_SIZE = 128 * 128 / 32 * sizeof(half);
    static constexpr uint32_t LOCAL_GLOBAL_MAX_SIZE = 128 * sizeof(half);
    static constexpr uint32_t L1_SINGLE_GLOBAL_MAX_SIZE = 128;
    static constexpr uint32_t SINGLE_PSCALE_SPACE_SIZE = 32 * 5 * 8;
    static constexpr uint32_t SINGLE_GROUP_MAX_SPACE_SIZE = 4 * 128;

    static constexpr uint32_t mm1ResOffset = 128;
    static constexpr uint32_t ve1ResOffset = 256;

    // =================================UB Buffer=================================
    static constexpr uint32_t UB_S_SIZE = 128 * 256;
    static constexpr uint32_t UB_PV_SIZE = 128 * 64;
    static constexpr uint32_t UB_PSCALE_SIZE = 32 * 5 * 8;
    static constexpr uint32_t UB_ROWSUM_SIZE = 64;
    static constexpr uint32_t UB_P_SIZE = 64 * 256;
    static constexpr uint32_t UB_ATTENTIONOUT_SIZE = 128 * 64;
    static constexpr uint32_t UB_ATTENTIONTRANS_SIZE = 128 * 64 * 9 / 8;
    static constexpr uint32_t UB_MAX_SIZE = 128;
    static constexpr uint32_t UB_LOCALGROUPMAX_SIZE = 128 * 4;
    static constexpr uint32_t UB_UPDATE_SIZE = 64;
    static constexpr uint32_t UB_INDEX_SIZE = 256;

    static constexpr uint32_t UB_S_BUFCNT = 2;
    static constexpr uint32_t UB_PV_BUFCNT = 1;
    static constexpr uint32_t UB_PSCALE_BUFCNT = 8;
    static constexpr uint32_t UB_ROWSUM_BUFCNT = 1;
    static constexpr uint32_t UB_P_BUFCNT = 2;
    static constexpr uint32_t UB_ATTENTIONOUT_BUFCNT = 1;
    static constexpr uint32_t UB_MAX_BUFCNT = 1;
    static constexpr uint32_t UB_PEER_MAX_BUFCNT = 4;
    static constexpr uint32_t UB_LOCALGLOBALMAX_BUFCNT = 4;
    static constexpr uint32_t UB_LOCALGROUPMAX_BUFCNT = 20;
    static constexpr uint32_t UB_UPDATE_BUFCNT = 4;
    static constexpr uint32_t UB_INDEX_BUFCNT = 1;
    static constexpr uint32_t UB_FD_BUFCNT = 8;
    static constexpr uint32_t INIT_OUTPUT_UB_BYTES =
        UB_S_SIZE * UB_S_BUFCNT * sizeof(half) + UB_PV_SIZE * UB_PV_BUFCNT * sizeof(float) +
        UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT * sizeof(float) + UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT * sizeof(float) +
        UB_P_SIZE * UB_P_BUFCNT * sizeof(uint8_t) + UB_ATTENTIONOUT_SIZE * UB_ATTENTIONOUT_BUFCNT * sizeof(float) +
        UB_MAX_SIZE * UB_MAX_BUFCNT * sizeof(half) + UB_MAX_SIZE * UB_MAX_BUFCNT * sizeof(half) +
        UB_LOCALGROUPMAX_SIZE * UB_LOCALGROUPMAX_BUFCNT * sizeof(half);

    LocalTensor<half> mm1ResUB;
    LocalTensor<float> mm2ResUB;
    LocalTensor<uint8_t> pscaleUB;
#if CRA_TILE_STREAM_ENABLE
    LocalTensor<uint8_t> steadyPscaleUB;
#endif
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

    LocalTensor<float> sumFDUB;
    LocalTensor<half> maxFDUB;
#if CRA_QROW64_CUBE_RESCALE_ENABLE || CRA_QROW64_HYBRID_ENABLE
    bool tileFallbackIdentityInitialized = false;
#if CRA_QROW64_HYBRID_ENABLE
    bool ubHistoryValid = false;
#endif
#endif

    // =================================L1 Buffer=================================
    static constexpr uint32_t L1_P_SIZE = 128 * 256 / 2;      // 16K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t L1_P_DESCALE_SIZE = 32 * 5 * 8; // 1.25K
    static constexpr uint32_t L1_P_BUFCNT = CRA_P_SLOT_COUNT;

    LocalTensor<uint8_t> pL1Tensor;
    LocalTensor<uint8_t> pScaleL1;
    LocalTensor<half> localGlobalMaxL1;

    /* =====================GM变量==================== */

    static constexpr GmFormat OUT_FORMAT = GetAttentionOutGmFormat<LAYOUT_OUT>();

    // V2 attentionOut 变量
    static constexpr bool OUT_IS_TND = IS_TND<LAYOUT_OUT>();
    FaGmTensor<OUT_T, OUT_FORMAT, SEQLEN_T, OUT_IS_TND> outGmTensor;
    CopyAttenOutUbToGm<OUT_T, OUT_FORMAT, GetOutUbFormat<LAYOUT_OUT>()> AttenOutUbToGm;

    // 同步eventID
    static constexpr uint64_t SYNC_VEC1_RES_BUF0_FLAG = 0;
    static constexpr uint64_t SYNC_VEC1_RES_BUF1_FLAG = 1;
    static constexpr uint64_t SYNC_GMAX_UB_TO_L1_BUF0_FLAG = 2;
    static constexpr uint64_t SYNC_GMAX_UB_TO_L1_BUF1_FLAG = 3;
    static constexpr uint64_t SYNC_GMAX_UB_TO_L1_BUF2_FLAG = 4;
    static constexpr uint64_t SYNC_GMAX_UB_TO_L1_BUF3_FLAG = 5;
    static constexpr uint64_t SYNC_ATTN_BUF_FLAG = 6;
    static constexpr uint64_t SYNC_INIT_OUTPUT = 7;
    // ClearOutput consumes INIT_OUTPUT before Process/InitTensors starts.
    // Reuse this ID in a disjoint phase; stay within the existing 0..7 IDs.
    static constexpr uint64_t SYNC_PSCALE_BUF_FLAG = 7;

public:
#if CRA_QROW64_V20_ENABLE && CRA_QROW64_UB_CLEAN_ENABLE
    __aicore__ inline void UseCompactQuery64Ub(bool eligible)
    {
        useCompactQuery64Ub = eligible;
    }
#endif
    // 初始化 Vec Block 层
    __aicore__ inline QuantFlashAttnDirectPSoftmaxBlockVectorDn(ConstInfo& constInfo,
                                                                SeqLensTool<LAYOUT_Q, SEQLEN_T>& qSeqLensTool,
                                                                SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool)
        : constInfo(constInfo),
          qSeqLensTool(qSeqLensTool),
          kvSeqLensTool(kvSeqLensTool){};

    __aicore__ inline void InitInput(__gm__ uint8_t* attentionOut)
    {
#if CRA_STAGE_DEBUG_ENABLE
        stageDebugOutput = reinterpret_cast<uint64_t>(attentionOut);
#endif
        // 初始化 attentionOut GM Buffer 及 GmTensor
        InitAttentionOutBuffer(constInfo.bSize, constInfo.n2Size, constInfo.gSize, constInfo.s1Size, constInfo.dSize,
                               qSeqLensTool, outGmTensor, attentionOut);
    }

    // 初始化 UB
    __aicore__ inline void InitTensors()
    {
#if CRA_FIXPIPE_AFFINE_ENABLE
        // Preserve old GROUP_FOLD=0 half coefficient; no private tiling/GM tail.
        craFixpipeGroupScale = static_cast<half>(Mxfp4Api::CraFixpipeAffineGroupScale(constInfo.scaleValue));
#endif
        AllocEventID();

        // =================================L1 Tensor Init=================================
        uint32_t addrL1Start = 0; // 16K * 20 = 320K
        pL1Tensor = LocalTensor<uint8_t>(TPosition::A1, addrL1Start, L1_P_SIZE * L1_P_BUFCNT);
        addrL1Start += L1_P_SIZE * L1_P_BUFCNT;
        pScaleL1 = LocalTensor<uint8_t>(TPosition::A1, addrL1Start, L1_P_DESCALE_SIZE * L1_P_BUFCNT); // 1K * 20 = 20K

        localGlobalMaxL1 = LocalTensor<half>(TPosition::A1, 498 * 1024, 256);

#if CRA_QROW64_V20_ENABLE && CRA_QROW64_UB_CLEAN_ENABLE
        if (useCompactQuery64Ub) {
            mm2ResUB =
                LocalTensor<float>(TPosition::VECCALC, CraQ64Ub::ResultBase, CraQ64Ub::ResultBytes / sizeof(float));
            localRowsumUB = LocalTensor<float>(TPosition::VECCALC, CraQ64Ub::RowsumBase, 64U);
            attentionOutUB =
                LocalTensor<float>(TPosition::VECCALC, CraQ64Ub::OutputBase, CraQ64Ub::OutputBytes / sizeof(float));
            LocalTensor<uint8_t> common(TPosition::VECCALC, CraQ64Ub::CommonBase, CraQ64Ub::CommonBytes);
            Mxfp4Api::InitQuery64V20IndexesVF((__ubuf__ uint8_t*)common.GetPhyAddr());
            return;
        }
#endif

        // =================================UB Tensor Init=================================
        uint32_t addrUBStart = 0;
        uint32_t addrUBReuseStart = 0;
        mm1ResUB = LocalTensor<half>(TPosition::VECCALC, addrUBStart, UB_S_SIZE * UB_S_BUFCNT);

        addrUBStart += UB_S_SIZE * UB_S_BUFCNT * sizeof(half);
        mm2ResUB = LocalTensor<float>(TPosition::VECCALC, addrUBStart, UB_PV_SIZE * UB_PV_BUFCNT);

        addrUBStart += UB_PV_SIZE * UB_PV_BUFCNT * sizeof(float);
        localRowsumUB = LocalTensor<float>(TPosition::VECCALC, addrUBStart, UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT);

        addrUBStart += UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT * sizeof(float);
        globalRowsumUB = LocalTensor<float>(TPosition::VECCALC, addrUBStart, UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT);

        addrUBStart += UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT * sizeof(float);
        vec1ResUB = LocalTensor<uint8_t>(TPosition::VECCALC, addrUBStart, UB_P_SIZE * UB_P_BUFCNT);

        addrUBReuseStart = addrUBStart;
        attentionTransUB = LocalTensor<bfloat16_t>(TPosition::VECCALC, addrUBReuseStart,
                                                   UB_ATTENTIONTRANS_SIZE * UB_ATTENTIONOUT_BUFCNT);

        addrUBReuseStart += UB_ATTENTIONTRANS_SIZE * UB_ATTENTIONOUT_BUFCNT * sizeof(bfloat16_t);
        pscaleUB = LocalTensor<uint8_t>(TPosition::VECCALC, addrUBReuseStart, UB_PSCALE_SIZE * UB_PSCALE_BUFCNT);

        addrUBReuseStart += UB_PSCALE_SIZE * UB_PSCALE_BUFCNT * sizeof(uint8_t);
        sumFDUB = LocalTensor<float>(TPosition::VECCALC, addrUBReuseStart, UB_ROWSUM_SIZE * UB_FD_BUFCNT);

        addrUBReuseStart += UB_ROWSUM_SIZE * UB_FD_BUFCNT * sizeof(float);
        maxFDUB = LocalTensor<half>(TPosition::VECCALC, addrUBReuseStart, UB_MAX_SIZE * UB_FD_BUFCNT);

        addrUBStart += UB_P_SIZE * UB_P_BUFCNT * sizeof(uint8_t);
        attentionOutUB =
            LocalTensor<float>(TPosition::VECCALC, addrUBStart, UB_ATTENTIONOUT_SIZE * UB_ATTENTIONOUT_BUFCNT);

        // CRA processOut writes BF16 directly into the first 18 KiB.
        // The remaining 14 KiB is independent of both interleaved P banks.
        constexpr uint32_t outputBytes = UB_ATTENTIONTRANS_SIZE * sizeof(bfloat16_t);
        constexpr uint32_t scaleBytes = UB_PSCALE_SIZE * UB_PSCALE_BUFCNT;
        static_assert(dVBaseSize == 128 && sizeof(OUT_T) == sizeof(bfloat16_t),
                      "Recheck output/scale layout for another output shape or dtype");
        static_assert(outputBytes + scaleBytes <= UB_ATTENTIONOUT_SIZE * sizeof(float),
                      "Pscale exceeds the unused output UB tail");
        pscaleUB = LocalTensor<uint8_t>(TPosition::VECCALC, addrUBStart + outputBytes, scaleBytes);
#if CRA_TILE_STREAM_ENABLE
        constexpr uint32_t steadyScaleBytes = 2 * SINGLE_PSCALE_SPACE_SIZE;
        static_assert(outputBytes + scaleBytes + steadyScaleBytes <= UB_ATTENTIONOUT_SIZE * sizeof(float),
                      "Steady Pscale exceeds the independent output UB tail");
        steadyPscaleUB =
            LocalTensor<uint8_t>(TPosition::VECCALC, addrUBStart + outputBytes + scaleBytes, steadyScaleBytes);
#endif

        addrUBStart += UB_ATTENTIONOUT_SIZE * UB_ATTENTIONOUT_BUFCNT * sizeof(float);
        peerGlobalMaxUB = LocalTensor<half>(TPosition::VECCALC, addrUBStart, UB_MAX_SIZE * UB_PEER_MAX_BUFCNT);

        addrUBStart += UB_MAX_SIZE * UB_PEER_MAX_BUFCNT * sizeof(half);
        softmaxMaxUB = LocalTensor<half>(TPosition::VECCALC, addrUBStart, UB_MAX_SIZE * UB_MAX_BUFCNT);

        addrUBStart += UB_MAX_SIZE * UB_MAX_BUFCNT * sizeof(half);
        localGroupMaxUB =
            LocalTensor<half>(TPosition::VECCALC, addrUBStart, UB_LOCALGROUPMAX_SIZE * UB_LOCALGROUPMAX_BUFCNT);

        addrUBStart += UB_LOCALGROUPMAX_SIZE * UB_LOCALGROUPMAX_BUFCNT * sizeof(half);
        localGlobalMaxUB = LocalTensor<half>(TPosition::VECCALC, addrUBStart, UB_MAX_SIZE * UB_LOCALGLOBALMAX_BUFCNT);

        addrUBStart += UB_MAX_SIZE * UB_LOCALGLOBALMAX_BUFCNT * sizeof(half);
        updateScaleUB = LocalTensor<float>(TPosition::VECCALC, addrUBStart, UB_UPDATE_SIZE * UB_UPDATE_BUFCNT);

        addrUBStart += UB_UPDATE_SIZE * UB_UPDATE_BUFCNT * sizeof(float);
        nd2nzIndexUB = LocalTensor<uint8_t>(TPosition::VECCALC, addrUBStart, UB_INDEX_SIZE * UB_INDEX_BUFCNT);

        // ================================= Init Value =================================
        Mxfp4Api::InitIndexesAndDuplicateCallVF<half>(nd2nzIndexUB, localGlobalMaxUB);
#if CRA_QROW64_V20_ENABLE
        LocalTensor<uint8_t> query64Common(TPosition::VECCALC, Mxfp4Api::Q64V20_COMMON_UB_BYTE_BASE,
                                           Mxfp4Api::Q64V20_COMMON_BYTES);
        Mxfp4Api::InitQuery64V20IndexesVF((__ubuf__ uint8_t*)query64Common.GetPhyAddr());
#endif
    }

    __aicore__ inline void ReleaseTensors()
    {
        FreeEventID();
    }

#include "cra_stage_debug_vector.h"
#include "cra_qrow64_v20_vector_methods.h"

#if CRA_TILE_READY_EXECUTOR_ENABLE
    // This producer has no bootstrap/group scheduler. The executor owns the
    // query's initial free tokens and final lease drain on both AIVs.
    __aicore__ inline void TileReadyProduceQuery(const RunInfo& queryFirst, uint32_t tileCount)
    {
#if CRA_KV_QUARTER_STREAM_ENABLE
        TileReadyProduceQuarterRailQuery(queryFirst, tileCount);
        return;
#elif CRA_KV_HALF_PARALLEL_ENABLE
        TileReadyProduceDualRailQuery(queryFirst, tileCount);
        return;
#endif
        if (tileCount == 0) {
            return;
        }
        bool peerAnchorConsumed = false;
        for (uint32_t tile = constInfo.subBlockIdx; tile < tileCount; tile += 2U) {
            const uint32_t ubSlot = (tile / 2U) % 2U;
            const uint32_t pSlot = tile % 4U;
            CrossCoreWaitFlag<4, PIPE_V>(9U + ubSlot);
            WaitFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
            TileReadyDirectPAndRawK(ubSlot);
            // The P VF performs the last S read; PS only reads raw-k/anchor.
            CrossCoreSetFlag<4, PIPE_V>(9U + ubSlot);
            if (tile == 0) {
                TileReadyMakeAnchor(ubSlot);
            }
            if (constInfo.subBlockIdx == 1 && !peerAnchorConsumed) {
                // Peer P/raw-k has already run. Tile0's owner never waits here.
                CrossCoreWaitFlag<4, PIPE_V>(7);
                peerAnchorConsumed = true;
            }
            TileReadyComputePscale(ubSlot);
            TileReadyPublishPAndPscale(ubSlot, pSlot);
        }
        if (constInfo.subBlockIdx == 1 && !peerAnchorConsumed) {
            // N=1 still has one relay: consume it before final output/drain.
            CrossCoreWaitFlag<4, PIPE_V>(7);
        }
        const RunInfo finalInfo = MakeTileReadyInfo(queryFirst, tileCount - 1U, tileCount);
        CrossCoreWaitFlag<4, PIPE_V>(2);
        ComputeVec2(finalInfo);
        CrossCoreSetFlag<4, PIPE_V>(1);
    }

#if CRA_KV_HALF_PARALLEL_ENABLE
    __aicore__ inline void TileReadyProduceDualRailQuery(const RunInfo& queryFirst, uint32_t tileCount)
    {
        if (tileCount == 0) {
            return;
        }
        bool peerAnchorConsumed = false;
        // AIV1 skips tile0 but still participates in the original output tail.
        for (uint32_t tile = constInfo.subBlockIdx; tile < tileCount; ++tile) {
            const uint32_t ubSlot = tile % 2U;
            const uint32_t pSlot = tile % 4U;
            CrossCoreWaitFlag<4, PIPE_V>(9U + ubSlot);
            WaitFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
            if (tile == 0) {
                TileReadyDirectPAndRawK(ubSlot);
            } else {
                TileReadyDirectPHalfAndRawK(ubSlot);
            }
            // Raw-k is independent of S; release only after the last P read.
            CrossCoreSetFlag<4, PIPE_V>(9U + ubSlot);
            if (tile == 0) {
                TileReadyMakeAnchor(ubSlot);
            }
            if (constInfo.subBlockIdx == 1U && !peerAnchorConsumed) {
                CrossCoreWaitFlag<4, PIPE_V>(7);
                peerAnchorConsumed = true;
            }
            if (tile == 0) {
                TileReadyComputePscale(ubSlot);
                TileReadyPublishPAndPscale(ubSlot, pSlot);
            } else {
                TileReadyComputeHalfPscale(ubSlot);
                TileReadyPublishHalfPAndPscale(ubSlot, pSlot);
            }
        }
        if (constInfo.subBlockIdx == 1U && !peerAnchorConsumed) {
            // N=1 still has the same query anchor relay and final output.
            CrossCoreWaitFlag<4, PIPE_V>(7);
        }
        const RunInfo finalInfo = MakeTileReadyInfo(queryFirst, tileCount - 1U, tileCount);
        CrossCoreWaitFlag<4, PIPE_V>(2);
        ComputeVec2(finalInfo);
        CrossCoreSetFlag<4, PIPE_V>(1);
    }

    __aicore__ inline void TileReadyDirectPHalfAndRawK(uint32_t ubSlot)
    {
        // Same Q128 lanes, 32-key groups, quantization and sparse P packing.
        // Only GROUP_COUNT changes from eight to four; retain full UB bounds.
        Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<true, half, uint8_t, false, 128, s1BaseSize
#if CRA_TILE_STREAM_ENABLE
                                                       ,
                                                       false, false
#if CRA_PS_SEPARATE_VF_ENABLE
                                                       ,
                                                       true
#endif
#endif
                                                       ,
                                                       true>(
            vec1ResUB[ubSlot * ve1ResOffset], mm1ResUB[ubSlot * mm1ResOffset],
            localGroupMaxUB[ubSlot * 8U * s1BaseSize], localGlobalMaxUB, nd2nzIndexUB, craFixpipeGroupScale,
            pscaleUB[ubSlot * SINGLE_PSCALE_SPACE_SIZE], softmaxMaxUB);
    }

    __aicore__ inline void TileReadyComputeHalfPscale(uint32_t ubSlot)
    {
        const LocalTensor<half> anchor = constInfo.subBlockIdx == 0 ? softmaxMaxUB : peerGlobalMaxUB;
        Mxfp4Api::computeHalfTilePscale<half, s1BaseSize>(pscaleUB[ubSlot * SINGLE_PSCALE_SPACE_SIZE],
                                                          localGroupMaxUB[ubSlot * 8U * s1BaseSize], anchor);
    }

    __aicore__ inline void TileReadyPublishHalfPAndPscale(uint32_t ubSlot, uint32_t pSlot)
    {
        SetFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
        WaitFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
        CrossCoreWaitFlag<4, PIPE_MTE3>(3U + ubSlot);
        const uint32_t halfIdx = constInfo.subBlockIdx;
        const uint32_t pBase = pSlot * L1_P_SIZE;
        const uint32_t pUb = ubSlot * ve1ResOffset;
        // Preserve both Q64 slabs of the full-tile L1 P layout.
        DataCopy(pL1Tensor[pBase + halfIdx * 4096U], vec1ResUB[pUb], {16, 8, 8, 0});
        DataCopy(pL1Tensor[pBase + 8192U + halfIdx * 4096U], vec1ResUB[pUb + 16384U], {16, 8, 8, 0});
        // Each Q16 block retains stride160B: h0 writes cols0/1, h1 cols2/3.
        DataCopy(pScaleL1[pSlot * SINGLE_PSCALE_SPACE_SIZE + halfIdx * 64U],
                 pscaleUB[ubSlot * SINGLE_PSCALE_SPACE_SIZE], {8, 2, 3, 3});
        CrossCoreSetFlag<4, PIPE_MTE3>(3U + ubSlot);
        SetFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
    }
#endif

#if CRA_KV_QUARTER_STREAM_ENABLE
    __aicore__ inline void TileReadyProduceQuarterRailQuery(const RunInfo& queryFirst, uint32_t tileCount)
    {
        if (tileCount == 0) {
            return;
        }
        bool peerAnchorConsumed = false;
        if (constInfo.subBlockIdx == 0U) {
            // Bootstrap remains one full original P/raw-k/anchor/PS tile.
            CrossCoreWaitFlag<4, PIPE_V>(9U);
            WaitFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG);
            TileReadyDirectPAndRawK(0);
            CrossCoreSetFlag<4, PIPE_V>(9U);
            TileReadyMakeAnchor(0);
            TileReadyComputePscale(0);
            TileReadyPublishPAndPscale(0, 0);
        }
        for (uint32_t tile = 1U; tile < tileCount; ++tile) {
            const uint32_t pSlot = tile % 4U;
            for (uint32_t quarter = 0; quarter < 2U; ++quarter) {
                // q0/q1 occupy the existing two disjoint interleaved UB slots.
                const uint32_t ubSlot = quarter;
                CrossCoreWaitFlag<4, PIPE_V>(9U + ubSlot);
                WaitFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
#if CRA_TILE_READY_FUSED_PS_ENABLE
                // Fused PS reads the fixed anchor during this VF, not afterwards.
                if (constInfo.subBlockIdx == 1U && !peerAnchorConsumed) {
                    CrossCoreWaitFlag<4, PIPE_V>(7);
                    peerAnchorConsumed = true;
                }
                TileReadyDirectPQuarterWithPscale(ubSlot);
#else
                TileReadyDirectPQuarterAndRawK(ubSlot);
#endif
                // Keep this after the whole generic VF, including lookahead reads.
                CrossCoreSetFlag<4, PIPE_V>(9U + ubSlot);
#if !CRA_TILE_READY_FUSED_PS_ENABLE
                if (constInfo.subBlockIdx == 1U && !peerAnchorConsumed) {
                    CrossCoreWaitFlag<4, PIPE_V>(7);
                    peerAnchorConsumed = true;
                }
                TileReadyComputeQuarterPscale(ubSlot);
#endif
                TileReadyPublishQuarterPAndPscale(ubSlot, pSlot);
            }
        }
        if (constInfo.subBlockIdx == 1U && !peerAnchorConsumed) {
            CrossCoreWaitFlag<4, PIPE_V>(7);
        }
        const RunInfo finalInfo = MakeTileReadyInfo(queryFirst, tileCount - 1U, tileCount);
        CrossCoreWaitFlag<4, PIPE_V>(2);
        ComputeVec2(finalInfo);
        CrossCoreSetFlag<4, PIPE_V>(1);
    }

#if CRA_TILE_READY_FUSED_PS_ENABLE
    __aicore__ inline void TileReadyDirectPQuarterWithPscale(uint32_t ubSlot)
    {
        const LocalTensor<half> anchor = constInfo.subBlockIdx == 0 ? softmaxMaxUB : peerGlobalMaxUB;
        // Reuse the original fused PS arithmetic: no gmax update or raw-k store.
        Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<true, half, uint8_t, false, 64, s1BaseSize
#if CRA_TILE_STREAM_ENABLE
                                                       ,
                                                       false, true
#if CRA_PS_SEPARATE_VF_ENABLE
                                                       ,
                                                       false
#endif
#endif
                                                       ,
                                                       false>(
            vec1ResUB[ubSlot * ve1ResOffset], mm1ResUB[ubSlot * mm1ResOffset],
            localGroupMaxUB[ubSlot * 8U * s1BaseSize], localGlobalMaxUB, nd2nzIndexUB, craFixpipeGroupScale,
            pscaleUB[ubSlot * SINGLE_PSCALE_SPACE_SIZE], anchor);
    }
#endif

    __aicore__ inline void TileReadyDirectPQuarterAndRawK(uint32_t ubSlot)
    {
        // The same direct-P function and 32-key arithmetic, now with two groups.
        Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<true, half, uint8_t, false, 64, s1BaseSize
#if CRA_TILE_STREAM_ENABLE
                                                       ,
                                                       false, false
#if CRA_PS_SEPARATE_VF_ENABLE
                                                       ,
                                                       true
#endif
#endif
                                                       ,
                                                       true>(
            vec1ResUB[ubSlot * ve1ResOffset], mm1ResUB[ubSlot * mm1ResOffset],
            localGroupMaxUB[ubSlot * 8U * s1BaseSize], localGlobalMaxUB, nd2nzIndexUB, craFixpipeGroupScale,
            pscaleUB[ubSlot * SINGLE_PSCALE_SPACE_SIZE], softmaxMaxUB);
    }

    __aicore__ inline void TileReadyComputeQuarterPscale(uint32_t ubSlot)
    {
        const LocalTensor<half> anchor = constInfo.subBlockIdx == 0 ? softmaxMaxUB : peerGlobalMaxUB;
        Mxfp4Api::computeQuarterTilePscale<half, s1BaseSize>(pscaleUB[ubSlot * SINGLE_PSCALE_SPACE_SIZE],
                                                             localGroupMaxUB[ubSlot * 8U * s1BaseSize], anchor);
    }

    __aicore__ inline void TileReadyPublishQuarterPAndPscale(uint32_t ubSlot, uint32_t pSlot)
    {
        SetFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
        WaitFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
        CrossCoreWaitFlag<4, PIPE_MTE3>(3U + ubSlot);
        const uint32_t group = 2U * constInfo.subBlockIdx + ubSlot;
        const uint32_t pBase = pSlot * L1_P_SIZE;
        const uint32_t pUb = ubSlot * ve1ResOffset;
        DataCopy(pL1Tensor[pBase + group * 2048U], vec1ResUB[pUb], {8, 8, 8, 0});
        DataCopy(pL1Tensor[pBase + 8192U + group * 2048U], vec1ResUB[pUb + 16384U], {8, 8, 8, 0});
        DataCopy(pScaleL1[pSlot * SINGLE_PSCALE_SPACE_SIZE + group * 32U], pscaleUB[ubSlot * SINGLE_PSCALE_SPACE_SIZE],
                 {8, 1, 4, 4});
        CrossCoreSetFlag<4, PIPE_MTE3>(3U + ubSlot);
        SetFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
    }
#endif

#if CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE
    __aicore__ inline void PartialPvS3ProduceQuery(const RunInfo& queryFirst, uint32_t tileCount)
    {
        if (tileCount == 0U) {
            return;
        }
        bool peerAnchorConsumed = false;
        if (constInfo.subBlockIdx == 0U) {
            CrossCoreWaitFlag<4, PIPE_V>(9U);
            WaitFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG);
            PartialPvS3DirectPFullAndRawK();
            // Release the full S0 read lease exactly once, before anchor/P0.
            // The other five slot credits were deliberately withheld at start.
            for (uint32_t flag = 9U; flag < 9U + 2U * CRA_S3_SLOT_COUNT; ++flag) {
                CrossCoreSetFlag<4, PIPE_V>(flag);
            }
            TileReadyMakeAnchor(0U);
            TileReadyComputePscale(0U);
            TileReadyPublishPAndPscale(0U, 0U);
        }
        for (uint32_t tile = 1U; tile < tileCount; ++tile) {
            const uint32_t pSlot = tile % 4U;
            const uint32_t slot = tile % CRA_S3_SLOT_COUNT;
            for (uint32_t quarter = 0U; quarter < 2U; ++quarter) {
                const uint32_t flag = 9U + 2U * slot + quarter;
                CrossCoreWaitFlag<4, PIPE_V>(flag);
                // Each quarter retains its own P/PS scratch-reuse credit.
                WaitFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + quarter);
                if (constInfo.subBlockIdx == 1U && !peerAnchorConsumed) {
                    CrossCoreWaitFlag<4, PIPE_V>(7U);
                    peerAnchorConsumed = true;
                }
                PartialPvS3DirectPQuarterWithPscale(tile, quarter);
                CrossCoreSetFlag<4, PIPE_V>(flag);
                TileReadyPublishQuarterPAndPscale(quarter, pSlot);
            }
        }
        if (constInfo.subBlockIdx == 1U && !peerAnchorConsumed) {
            CrossCoreWaitFlag<4, PIPE_V>(7U);
        }
        const RunInfo finalInfo = MakeTileReadyInfo(queryFirst, tileCount - 1U, tileCount);
        CrossCoreWaitFlag<4, PIPE_V>(2U);
        ComputeVec2(finalInfo);
        CrossCoreSetFlag<4, PIPE_V>(1U);
    }

    __aicore__ inline void PartialPvS3DirectPFullAndRawK()
    {
        // Bootstrap also declares all unconditional lookahead reads legally.
        LocalTensor<half> sView(TPosition::VECCALC, 0U, CRA_S3_VIEW_HALF_ELEMENTS);
        Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<true, half, uint8_t, false, s2BaseSize, s1BaseSize
#if CRA_TILE_STREAM_ENABLE
                                                       ,
                                                       false, false
#if CRA_PS_SEPARATE_VF_ENABLE
                                                       ,
                                                       true
#endif
#endif
                                                       ,
                                                       true>(vec1ResUB, sView, localGroupMaxUB, localGlobalMaxUB,
                                                             nd2nzIndexUB, craFixpipeGroupScale, pscaleUB,
                                                             softmaxMaxUB);
    }

    __aicore__ inline void PartialPvS3DirectPQuarterWithPscale(uint32_t tile, uint32_t quarter)
    {
        const LocalTensor<half> anchor = constInfo.subBlockIdx == 0U ? softmaxMaxUB : peerGlobalMaxUB;
        const uint32_t slot = tile % CRA_S3_SLOT_COUNT;
        const uint32_t sOffset = slot * (CRA_S3_SLOT_BYTES / sizeof(half)) + quarter * mm1ResOffset;
        LocalTensor<half> sView(TPosition::VECCALC, 0U, CRA_S3_VIEW_HALF_ELEMENTS);
        Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<true, half, uint8_t, false, 64, s1BaseSize
#if CRA_TILE_STREAM_ENABLE
                                                       ,
                                                       false, true
#if CRA_PS_SEPARATE_VF_ENABLE
                                                       ,
                                                       false
#endif
#endif
                                                       ,
                                                       false>(
            vec1ResUB[quarter * ve1ResOffset], sView[sOffset], localGroupMaxUB[quarter * 8U * s1BaseSize],
            localGlobalMaxUB, nd2nzIndexUB, craFixpipeGroupScale, pscaleUB[quarter * SINGLE_PSCALE_SPACE_SIZE], anchor);
    }
#endif

#if CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
    __aicore__ inline void PartialPvDenseS3ProduceQuery(const RunInfo& queryFirst, uint32_t tileCount)
    {
        if (tileCount == 0U) {
            return;
        }
        bool peerAnchorConsumed = false;
        if (constInfo.subBlockIdx == 0U) {
            CrossCoreWaitFlag<4, PIPE_V>(9U);
            WaitFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG);
            PartialPvS3DirectPFullAndRawK();
            // Release the full S0 read lease exactly once, before anchor/P0.
            // The other five slot credits were deliberately withheld at start.
            for (uint32_t flag = 9U; flag < 9U + 2U * CRA_S3_SLOT_COUNT; ++flag) {
                CrossCoreSetFlag<4, PIPE_V>(flag);
            }
            TileReadyMakeAnchor(0U);
            TileReadyComputePscale(0U);
            TileReadyPublishPAndPscale(0U, 0U);
        }
        for (uint32_t tile = 1U; tile < tileCount; ++tile) {
            const uint32_t pSlot = tile % 4U;
            const uint32_t slot = tile % CRA_S3_SLOT_COUNT;
            for (uint32_t quarter = 0U; quarter < 2U; ++quarter) {
                const uint32_t flag = 9U + 2U * slot + quarter;
                CrossCoreWaitFlag<4, PIPE_V>(flag);
                // P and PS still use their original two quarter banks.
                WaitFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + quarter);
                if (constInfo.subBlockIdx == 1U && !peerAnchorConsumed) {
                    CrossCoreWaitFlag<4, PIPE_V>(7U);
                    peerAnchorConsumed = true;
                }
                PartialPvDenseS3DirectPQuarterWithPscale(tile, quarter);
                CrossCoreSetFlag<4, PIPE_V>(flag);
#if CRA_DENSE64_COMPACT_P_ENABLE
                PartialPvDenseS3PublishCompactQuarterPAndPscale(quarter, pSlot);
#else
                TileReadyPublishQuarterPAndPscale(quarter, pSlot);
#endif
            }
        }
        if (constInfo.subBlockIdx == 1U && !peerAnchorConsumed) {
            CrossCoreWaitFlag<4, PIPE_V>(7U);
        }
        const RunInfo finalInfo = MakeTileReadyInfo(queryFirst, tileCount - 1U, tileCount);
        CrossCoreWaitFlag<4, PIPE_V>(2U);
        ComputeVec2(finalInfo);
        CrossCoreSetFlag<4, PIPE_V>(1U);
    }

#if CRA_DENSE64_COMPACT_P_ENABLE
    __aicore__ inline void PartialPvDenseS3PublishCompactQuarterPAndPscale(uint32_t ubSlot, uint32_t pSlot)
    {
        SetFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
        WaitFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
        CrossCoreWaitFlag<4, PIPE_MTE3>(3U + ubSlot);
        const uint32_t group = 2U * constInfo.subBlockIdx + ubSlot;
        const uint32_t pBase = pSlot * L1_P_SIZE;
        const uint32_t pUb = ubSlot * 4096U;
        DataCopy(pL1Tensor[pBase + group * 2048U], vec1ResUB[pUb], {16, 4, 4, 0});
#if CRA_DENSE64_PPS_STREAM_ENABLE
        CrossCoreSetFlag<4, PIPE_MTE3>(CRA_DENSE64_PPS_DATA0_FLAG(ubSlot));
#endif
        DataCopy(pL1Tensor[pBase + 8192U + group * 2048U], vec1ResUB[pUb + 128U], {16, 4, 4, 0});
#if CRA_DENSE64_PPS_STREAM_ENABLE
        CrossCoreSetFlag<4, PIPE_MTE3>(CRA_DENSE64_PPS_DATA1_FLAG(ubSlot));
#endif
        DataCopy(pScaleL1[pSlot * SINGLE_PSCALE_SPACE_SIZE + group * 32U], pscaleUB[ubSlot * SINGLE_PSCALE_SPACE_SIZE],
                 {8, 1, 4, 4});
        CrossCoreSetFlag<4, PIPE_MTE3>(3U + ubSlot);
        SetFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
    }
#endif

    __aicore__ inline void PartialPvDenseS3DirectPQuarterWithPscale(uint32_t tile, uint32_t quarter)
    {
        const LocalTensor<half> anchor = constInfo.subBlockIdx == 0U ? softmaxMaxUB : peerGlobalMaxUB;
        const uint32_t slot = tile % CRA_S3_SLOT_COUNT;
#if CRA_DENSE64_QPHASE_ENABLE
        const uint32_t sOffset = slot * (CRA_DENSE_S3_SLOT_BYTES / sizeof(half)) +
                                 (quarter == 0U ? 0U : CRA_DENSE_S3_QPHASE_QUARTER_HALF_STRIDE);
#else
        const uint32_t sOffset = slot * (CRA_DENSE_S3_SLOT_BYTES / sizeof(half)) + quarter * 64U * s1BaseSize;
#endif
        LocalTensor<half> sView(TPosition::VECCALC, 0U, CRA_DENSE_S3_VIEW_HALF_ELEMENTS);
#if CRA_DENSE64_ADDRESS_ABI_ENABLE
        constexpr uint32_t commonBaseBytes = UB_S_SIZE * UB_S_BUFCNT * sizeof(half) +
                                             UB_PV_SIZE * UB_PV_BUFCNT * sizeof(float) +
                                             2U * UB_ROWSUM_SIZE * UB_ROWSUM_BUFCNT * sizeof(float);
        constexpr uint32_t psDeltaBytes = UB_P_SIZE * UB_P_BUFCNT * sizeof(uint8_t) +
                                          UB_ATTENTIONTRANS_SIZE * UB_ATTENTIONOUT_BUFCNT * sizeof(bfloat16_t);
        constexpr uint32_t indexDeltaBytes =
            UB_P_SIZE * UB_P_BUFCNT * sizeof(uint8_t) + UB_ATTENTIONOUT_SIZE * UB_ATTENTIONOUT_BUFCNT * sizeof(float) +
            UB_MAX_SIZE * (UB_PEER_MAX_BUFCNT + UB_MAX_BUFCNT) * sizeof(half) +
            UB_LOCALGROUPMAX_SIZE * UB_LOCALGROUPMAX_BUFCNT * sizeof(half) +
            UB_MAX_SIZE * UB_LOCALGLOBALMAX_BUFCNT * sizeof(half) + UB_UPDATE_SIZE * UB_UPDATE_BUFCNT * sizeof(float);
        constexpr uint32_t commonViewBytes = indexDeltaBytes + UB_INDEX_SIZE * UB_INDEX_BUFCNT * sizeof(uint8_t);
        static_assert(commonBaseBytes == 164352U && commonBaseBytes + commonViewBytes == 253952U &&
                          commonViewBytes == 89600U && psDeltaBytes == 51200U && indexDeltaBytes == 89344U &&
                          ve1ResOffset == 256U && SINGLE_PSCALE_SPACE_SIZE == 1280U && s1BaseSize == 128U,
                      "Recheck the actual Dense64 P/PS/index UB layout");
        LocalTensor<uint8_t> commonView(TPosition::VECCALC, commonBaseBytes, commonViewBytes);
        if (quarter == 0U) {
            Mxfp4Api::softmaxWithGroupMaxQs128Kvs64DenseSAddressCallVF<0U, ve1ResOffset, SINGLE_PSCALE_SPACE_SIZE,
                                                                       psDeltaBytes, indexDeltaBytes, commonViewBytes>(
                commonView, sView[sOffset], craFixpipeGroupScale, anchor);
        } else {
            Mxfp4Api::softmaxWithGroupMaxQs128Kvs64DenseSAddressCallVF<1U, ve1ResOffset, SINGLE_PSCALE_SPACE_SIZE,
                                                                       psDeltaBytes, indexDeltaBytes, commonViewBytes>(
                commonView, sView[sOffset], craFixpipeGroupScale, anchor);
        }
#else
#if CRA_DENSE64_STATIC_GROUP_ENABLE
        Mxfp4Api::softmaxWithGroupMaxQs128Kvs64DenseSStaticCallVF<true, half, uint8_t, false, 64, s1BaseSize
#else
        Mxfp4Api::softmaxWithGroupMaxQs128Kvs64DenseSCallVF<true, half, uint8_t, false, 64, s1BaseSize
#endif
#if CRA_TILE_STREAM_ENABLE
                                                                  ,
                                                                  false, true
#if CRA_PS_SEPARATE_VF_ENABLE
                                                                  ,
                                                                  false
#endif
#endif
                                                                  ,
                                                                  false>(
            vec1ResUB[quarter * ve1ResOffset], sView[sOffset], localGroupMaxUB[quarter * 8U * s1BaseSize],
            localGlobalMaxUB, nd2nzIndexUB, craFixpipeGroupScale, pscaleUB[quarter * SINGLE_PSCALE_SPACE_SIZE], anchor);
#endif
    }
#endif

    __aicore__ inline void TileReadyDirectPAndRawK(uint32_t ubSlot)
    {
        // Full256 direct-P is lane independent for valid M rows, including an
        // M tail. The final Vec2 retains its original actMSize output bounds.
        // tileReadyRawK bypasses all old gmax updates even when the old stream
        // macros are disabled. It changes no P math, packing or narrow loops.
        Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<true, half, uint8_t, false, s2BaseSize, s1BaseSize
#if CRA_TILE_STREAM_ENABLE
                                                       ,
                                                       false, false
#if CRA_PS_SEPARATE_VF_ENABLE
                                                       ,
                                                       true
#endif
#endif
                                                       ,
                                                       true>(
            vec1ResUB[ubSlot * ve1ResOffset], mm1ResUB[ubSlot * mm1ResOffset],
            localGroupMaxUB[ubSlot * 8U * s1BaseSize], localGlobalMaxUB, nd2nzIndexUB,
#if CRA_FIXPIPE_AFFINE_ENABLE
            craFixpipeGroupScale
#else
            static_cast<half>(constInfo.scaleValue)
#endif
#if CRA_TILE_STREAM_ENABLE
            ,
            pscaleUB[ubSlot * SINGLE_PSCALE_SPACE_SIZE], softmaxMaxUB
#endif
        );
    }

    __aicore__ inline void TileReadyMakeAnchor(uint32_t ubSlot)
    {
        WaitFlag<HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG);
        Mxfp4Api::computeTileReadyAnchor<half, s1BaseSize>(softmaxMaxUB, localGroupMaxUB[ubSlot * 8U * s1BaseSize]);
        SetFlag<HardEvent::V_MTE3>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG);
        WaitFlag<HardEvent::V_MTE3>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG);
        // Immutable for this query. Cube relays this one mailbox to VEC1.
        DataCopy(localGlobalMaxL1[L1_SINGLE_GLOBAL_MAX_SIZE], softmaxMaxUB, {1, 8, 0, 0});
        CrossCoreSetFlag<4, PIPE_MTE3>(5);
        SetFlag<HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG);
    }

    __aicore__ inline void TileReadyComputePscale(uint32_t ubSlot)
    {
        const LocalTensor<half> anchor = constInfo.subBlockIdx == 0 ? softmaxMaxUB : peerGlobalMaxUB;
        // Reuse the independent output UB tail for two PS buffers. The VF
        // preserves h(k - h(g* - 117)) and the original UINT8 SAT/RINT packing.
        Mxfp4Api::computeTilePscale<half, s1BaseSize>(pscaleUB[ubSlot * SINGLE_PSCALE_SPACE_SIZE],
                                                      localGroupMaxUB[ubSlot * 8U * s1BaseSize], anchor);
    }

    __aicore__ inline void TileReadyPublishPAndPscale(uint32_t ubSlot, uint32_t pSlot)
    {
        SetFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
        WaitFlag<HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
        CrossCoreWaitFlag<4, PIPE_MTE3>(3U + ubSlot);
        DataCopy(pL1Tensor[pSlot * L1_P_SIZE], vec1ResUB[ubSlot * ve1ResOffset], {64, 8, 8, 0});
        DataCopy(pScaleL1[pSlot * SINGLE_PSCALE_SPACE_SIZE], pscaleUB[ubSlot * SINGLE_PSCALE_SPACE_SIZE],
                 {1, 40, 0, 0});
        // Both L1 writes must complete before ready and before either UB is
        // reused. The paired AIC free follows both P and PS L1 reads.
        CrossCoreSetFlag<4, PIPE_MTE3>(3U + ubSlot);
        SetFlag<HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + ubSlot);
    }
#endif

    __aicore__ inline void ComputeVec1(const RunInfo& runInfo)
    {
        if (runInfo.curS2LoopIdx < 16) {
            ComputeVec1Impl<true>(runInfo);
        } else {
            ComputeVec1Impl<false>(runInfo);
        }
    }

    // Optional VF code-generation control: keep Vec1's gmax arithmetic after
    // bootstrap, while updateGmax still controls the original DMA ownership
    // wait. These post-anchor local maxima never feed softmaxMaxUB: CRA
    // skips later CopyGMax and keeps its original first-group anchor. This
    // neither restores the historical O/L update nor changes P arithmetic.
    template <bool updateGmax>
    __aicore__ inline void ComputeVec1Impl(const RunInfo& runInfo)
    {
        uint32_t buffIdx = GetBufferIdx(runInfo.loop);
        if (updateGmax && runInfo.isS2FirstTilePerCore) { // global-max slot reuse
            WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG + runInfo.tileMaxIdx);
        }
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + buffIdx);

        if (unlikely(runInfo.isFirstS2Loop || runInfo.isS2FirstTilePerCore)) {
            if (likely(runInfo.actMSize == s1BaseSize &&
                       runInfo.actSingleLoopS2Size == s2BaseSize)) { // s1=128, s2=256 softmax
                Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<true, half, uint8_t, false, s2BaseSize, s1BaseSize
#if CRA_TILE_STREAM_ENABLE
#if CRA_PS_SEPARATE_VF_ENABLE
                                                               ,
                                                               updateGmax, false, !updateGmax
#else
                                                               ,
                                                               updateGmax, !updateGmax
#endif
#endif
                                                               >(
                    vec1ResUB[buffIdx * ve1ResOffset], mm1ResUB[buffIdx * mm1ResOffset],
                    GetLocalGrpMaxUbByLoopIdx(runInfo.loop), GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx),
                    nd2nzIndexUB,
#if CRA_FIXPIPE_AFFINE_ENABLE
                    craFixpipeGroupScale
#else
                    static_cast<half>(constInfo.scaleValue)
#endif

#if CRA_TILE_STREAM_ENABLE
                    ,
                    steadyPscaleUB[buffIdx * SINGLE_PSCALE_SPACE_SIZE], softmaxMaxUB
#endif
                );
            } else {
                // s2 padding 32 multi
                if (runInfo.actSingleLoopS2Size != runInfo.actSingleLoopS2SizeAlign) {
                    Mxfp4Api::Mm1ResPrePaddingAlignKvs32MultiCallVF<half>(
                        mm1ResUB[buffIdx * mm1ResOffset], static_cast<uint16_t>(runInfo.actSingleLoopS2Size),
                        static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign));
                    PipeBarrier<PIPE_V>();
                }
                // softmax
                if (runInfo.actSingleLoopS2SizeAlign == AttentionCommon::BYTE_BLOCK) { // softmax_padding_32
                    Mxfp4Api::SoftmaxWithGroupMaxAlignQs128Kvs32CallVF<true, half, uint8_t, false, 32, s1BaseSize
#if CRA_TILE_STREAM_ENABLE
                                                                       ,
                                                                       updateGmax, !updateGmax
#endif
                                                                       >(
                        vec1ResUB[buffIdx * ve1ResOffset], mm1ResUB[buffIdx * mm1ResOffset],
                        GetLocalGrpMaxUbByLoopIdx(runInfo.loop), GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx),
                        nd2nzIndexUB,
#if CRA_FIXPIPE_AFFINE_ENABLE
                        craFixpipeGroupScale
#else
                        static_cast<half>(constInfo.scaleValue)
#endif

#if CRA_TILE_STREAM_ENABLE
                        ,
                        steadyPscaleUB[buffIdx * SINGLE_PSCALE_SPACE_SIZE], softmaxMaxUB
#endif
                    );
                } else { // softmax_padding_32_multi >= 64
                    Mxfp4Api::SoftmaxWithGroupMaxAlignQs128Kvs32MultiCallVF<true, half, uint8_t, false, s1BaseSize
#if CRA_TILE_STREAM_ENABLE
                                                                            ,
                                                                            updateGmax, !updateGmax
#endif
                                                                            >(
                        vec1ResUB[buffIdx * ve1ResOffset], mm1ResUB[buffIdx * mm1ResOffset],
                        GetLocalGrpMaxUbByLoopIdx(runInfo.loop), GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx),
                        nd2nzIndexUB,
#if CRA_FIXPIPE_AFFINE_ENABLE
                        craFixpipeGroupScale
#else
                        static_cast<half>(constInfo.scaleValue)
#endif
                        ,
                        static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign),
                        static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign64)
#if CRA_TILE_STREAM_ENABLE
                            ,
                        steadyPscaleUB[buffIdx * SINGLE_PSCALE_SPACE_SIZE], softmaxMaxUB
#endif
                    );
                }
            }
        } else {
            if (likely(runInfo.actMSize == s1BaseSize &&
                       runInfo.actSingleLoopS2Size == s2BaseSize)) { // s1=128, s2=256 softmax
                Mxfp4Api::softmaxWithGroupMaxQs128Kvs256CallVF<false, half, uint8_t, false, s2BaseSize, s1BaseSize
#if CRA_TILE_STREAM_ENABLE
#if CRA_PS_SEPARATE_VF_ENABLE
                                                               ,
                                                               updateGmax, false, !updateGmax
#else
                                                               ,
                                                               updateGmax, !updateGmax
#endif
#endif
                                                               >(
                    vec1ResUB[buffIdx * ve1ResOffset], mm1ResUB[buffIdx * mm1ResOffset],
                    GetLocalGrpMaxUbByLoopIdx(runInfo.loop), GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx),
                    nd2nzIndexUB,
#if CRA_FIXPIPE_AFFINE_ENABLE
                    craFixpipeGroupScale
#else
                    static_cast<half>(constInfo.scaleValue)
#endif

#if CRA_TILE_STREAM_ENABLE
                    ,
                    steadyPscaleUB[buffIdx * SINGLE_PSCALE_SPACE_SIZE], softmaxMaxUB
#endif
                );
            } else {
                // s2 padding 32 multi
                if (runInfo.actSingleLoopS2Size != runInfo.actSingleLoopS2SizeAlign) {
                    Mxfp4Api::Mm1ResPrePaddingAlignKvs32MultiCallVF<half>(
                        mm1ResUB[buffIdx * mm1ResOffset], static_cast<uint16_t>(runInfo.actSingleLoopS2Size),
                        static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign));
                    PipeBarrier<PIPE_V>();
                }
                // softmax
                if (runInfo.actSingleLoopS2SizeAlign == AttentionCommon::BYTE_BLOCK) { // softmax_padding_32
                    Mxfp4Api::SoftmaxWithGroupMaxAlignQs128Kvs32CallVF<false, half, uint8_t, false, 32, s1BaseSize
#if CRA_TILE_STREAM_ENABLE
                                                                       ,
                                                                       updateGmax, !updateGmax
#endif
                                                                       >(
                        vec1ResUB[buffIdx * ve1ResOffset], mm1ResUB[buffIdx * mm1ResOffset],
                        GetLocalGrpMaxUbByLoopIdx(runInfo.loop), GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx),
                        nd2nzIndexUB,
#if CRA_FIXPIPE_AFFINE_ENABLE
                        craFixpipeGroupScale
#else
                        static_cast<half>(constInfo.scaleValue)
#endif

#if CRA_TILE_STREAM_ENABLE
                        ,
                        steadyPscaleUB[buffIdx * SINGLE_PSCALE_SPACE_SIZE], softmaxMaxUB
#endif
                    );
                } else { // softmax_padding_32_multi >= 64
                    Mxfp4Api::SoftmaxWithGroupMaxAlignQs128Kvs32MultiCallVF<false, half, uint8_t, false, s1BaseSize
#if CRA_TILE_STREAM_ENABLE
                                                                            ,
                                                                            updateGmax, !updateGmax
#endif
                                                                            >(
                        vec1ResUB[buffIdx * ve1ResOffset], mm1ResUB[buffIdx * mm1ResOffset],
                        GetLocalGrpMaxUbByLoopIdx(runInfo.loop), GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx),
                        nd2nzIndexUB,
#if CRA_FIXPIPE_AFFINE_ENABLE
                        craFixpipeGroupScale
#else
                        static_cast<half>(constInfo.scaleValue)
#endif
                        ,
                        static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign),
                        static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign64)
#if CRA_TILE_STREAM_ENABLE
                            ,
                        steadyPscaleUB[buffIdx * SINGLE_PSCALE_SPACE_SIZE], softmaxMaxUB
#endif
                    );
                }
            }
        }

#if CRA_PS_SEPARATE_VF_ENABLE
        if constexpr (!updateGmax) {
            if (runInfo.actMSize == s1BaseSize && runInfo.actSingleLoopS2Size == s2BaseSize) {
                // Two real VF dispatches; VF-to-VF memory order is hardware-managed on 3510.
                // Do not turn this into a callee/epilogue of the P VF.
                Mxfp4Api::computeTilePscale<half, s1BaseSize>(steadyPscaleUB[buffIdx * SINGLE_PSCALE_SPACE_SIZE],
                                                              GetLocalGrpMaxUbByLoopIdx(runInfo.loop), softmaxMaxUB);
            }
        }
#endif
    }

    __aicore__ inline void PublishVec1P(const RunInfo& runInfo)
    {
        uint32_t buffIdx = GetBufferIdx(runInfo.loop);
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + buffIdx);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_VEC1_RES_BUF0_FLAG + buffIdx);

        if (likely(runInfo.actMSize == s1BaseSize &&
                   runInfo.actSingleLoopS2Size == s2BaseSize)) { // s1=128, s2=256 softmax
            DataCopy(pL1Tensor[(runInfo.loop % 20) * (128 * 256 / 2)], vec1ResUB[buffIdx * ve1ResOffset],
                     {static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign / 4), 8, 8, 0});
        } else {
            DataCopy(pL1Tensor[(runInfo.loop % 20) * (128 * 256 / 2)], vec1ResUB[buffIdx * ve1ResOffset],
                     {static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign / AttentionCommon::BYTE_BLOCK * 8 / 2), 8,
                      8, 0});
            DataCopy(pL1Tensor[(runInfo.loop % 20) * (128 * 256 / 2) +
                               runInfo.actSingleLoopS2SizeAlign64 / AttentionCommon::BYTE_BLOCK * 8 / 2 * 256],
                     vec1ResUB[buffIdx * ve1ResOffset + BUFFER_SIZE_BYTE_16K],
                     {static_cast<uint16_t>(runInfo.actSingleLoopS2SizeAlign / AttentionCommon::BYTE_BLOCK * 8 / 2), 8,
                      8, 0});
        }
#if CRA_TILE_STREAM_ENABLE
        if (runInfo.curS2LoopIdx >= 16) {
            DataCopy(pScaleL1[(runInfo.loop % CRA_P_SLOT_COUNT) * SINGLE_PSCALE_SPACE_SIZE],
                     steadyPscaleUB[buffIdx * SINGLE_PSCALE_SPACE_SIZE], {1, 40, 0, 0});
        }
#endif
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG + buffIdx);
    }

    __aicore__ inline void CopyGMaxUbToL1(const RunInfo& runInfo)
    {
        LocalTensor<half> localGlobalMax = GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx);

        if (runInfo.s2FirstStartVecCore != constInfo.subBlockIdx && runInfo.isC2Sync) {
            WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG + runInfo.tileMaxIdx);
            Duplicate(localGlobalMax, static_cast<half>(Mxfp4Api::MIN_VALUE), UB_MAX_SIZE);
            SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG + runInfo.tileMaxIdx);
            WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG + runInfo.tileMaxIdx);
            DataCopy(
                localGlobalMaxL1[runInfo.tileMaxIdx * 256 + (1 - constInfo.subBlockIdx) * L1_SINGLE_GLOBAL_MAX_SIZE],
                localGlobalMax, {1, 8, 0, 0});
            SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG + runInfo.tileMaxIdx);
            return;
        }

        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG + runInfo.tileMaxIdx);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG + runInfo.tileMaxIdx);

        DataCopy(localGlobalMaxL1[runInfo.tileMaxIdx * 256 + (1 - constInfo.subBlockIdx) * L1_SINGLE_GLOBAL_MAX_SIZE],
                 localGlobalMax, {1, 8, 0, 0});
    }

    __aicore__ inline void UpdatePScale(const RunInfo& runInfo)
    {
        LocalTensor<half> localGlobalMax1 = GetLocalGlobalMaxUbByCurIdx(runInfo.tileMaxIdx);
        LocalTensor<half> localGlobalMax2 = GetPeerGlobalMaxUbByCurIdx(runInfo.tileMaxIdx);

        if (runInfo.s2FirstStartVecCore != constInfo.subBlockIdx && runInfo.isC2Sync) {
            return;
        }

        uint16_t firstLoop = 0;
        uint16_t secondLoop = 0;
        uint16_t firstLoopStart = 0;
        uint16_t secondLoopStart = 0;

        GetPScaleParams(runInfo, firstLoopStart, firstLoop, secondLoopStart, secondLoop);

        LocalTensor<uint8_t> pscale1 = this->pscaleUB;
        LocalTensor<uint8_t> pscale2 = this->pscaleUB[firstLoop * SINGLE_PSCALE_SPACE_SIZE];
        LocalTensor<half> localGroupMax1 = this->localGroupMaxUB[firstLoopStart * SINGLE_GROUP_MAX_SPACE_SIZE];
        LocalTensor<half> localGroupMax2 = this->localGroupMaxUB[secondLoopStart * SINGLE_GROUP_MAX_SPACE_SIZE];

        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_PSCALE_BUF_FLAG);
        if (unlikely(runInfo.curS2LoopIdx / 16 == 0)) {
            Mxfp4Api::computePscale<true, half, s1BaseSize>(pscale1, pscale2, localGroupMax1, localGroupMax2,
                                                            localGlobalMax1, localGlobalMax2, softmaxMaxUB, firstLoop,
                                                            secondLoop);
        } else {
            Mxfp4Api::computePscale<false, half, s1BaseSize>(pscale1, pscale2, localGroupMax1, localGroupMax2,
                                                             localGlobalMax1, localGlobalMax2, softmaxMaxUB, firstLoop,
                                                             secondLoop);
        }
        if (runInfo.curS2LoopIdx < 16) {
            SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG + runInfo.tileMaxIdx);
        }
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_PSCALE_BUF_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_PSCALE_BUF_FLAG);

        DataCopy(pScaleL1[constInfo.subBlockIdx * (32 * 5 * 8) + firstLoopStart * (32 * 5 * 8)], pscale1,
                 {static_cast<uint16_t>(firstLoop), 40, 0, 40});
        if (secondLoop != 0) {
            DataCopy(pScaleL1[constInfo.subBlockIdx * (32 * 5 * 8) + secondLoopStart * (32 * 5 * 8)],
                     pscale1[firstLoop * (32 * 5 * 8)], {static_cast<uint16_t>(secondLoop), 40, 0, 40});
        }
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_PSCALE_BUF_FLAG);
    }

    __aicore__ inline void ComputeVec2(const RunInfo& runInfo)
    {
        // Only the final S2 tile reaches Vec2. Normalize the persistent Cube
        // result directly, including its extra ones row at localRowsumUB.
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_ATTN_BUF_FLAG);

        if (unlikely(runInfo.isLastS2Loop)) {
            uint32_t vec2MBaseSize = (s1BaseSize + 1) / 2;
            uint32_t actDealMSize = runInfo.actMSize < vec2MBaseSize ? runInfo.actMSize : vec2MBaseSize;
            if (constInfo.subBlockIdx != 0) {
                actDealMSize = runInfo.actMSize < vec2MBaseSize ? 0 : (runInfo.actMSize - vec2MBaseSize);
            }
            PipeBarrier<PIPE_V>();
            if (actDealMSize != 0) {
                // processOut already packs/transposes into the padded BF16 layout.
                // Its 18 KiB destination fits the independent 32 KiB output UB.
                Mxfp4Api::processOut(attentionOutUB, mm2ResUB, localRowsumUB);
                PipeBarrier<PIPE_V>();
                LocalTensor<OUT_T> attentionOutUBBf16 = attentionOutUB.template ReinterpretCast<OUT_T>();
                uint32_t columnCnt = constInfo.dSize + AttentionCommon::BYTE_BLOCK / sizeof(OUT_T);

                SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_ATTN_BUF_FLAG);
                WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_ATTN_BUF_FLAG);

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
            }
            SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_ATTN_BUF_FLAG);
        }
    }

    __aicore__ inline void ClearOutput()
    {
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_INIT_OUTPUT);
#if CRA_QROW64_V20_ENABLE && CRA_QROW64_UB_CLEAN_ENABLE
        if (useCompactQuery64Ub) {
            InitOutputSingleCore<true>();
        } else {
            InitOutputSingleCore<false>();
        }
#else
        InitOutputSingleCore<false>();
#endif
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_INIT_OUTPUT);
        SyncAll();
    }

    template <bool CompactUb>
    __aicore__ inline void InitOutputSingleCore()
    {
        int64_t tSize = constInfo.bSize * constInfo.s1Size;

        int64_t totalOutputSize = tSize * constInfo.n2Size * constInfo.gSize * constInfo.dSizeV;
        int64_t singleCoreSize =
            (totalOutputSize + (2 * constInfo.coreNum) - 1) / (2 * constInfo.coreNum); // 2 means c:v = 1:2
        int64_t tailSize = totalOutputSize - constInfo.aivIdx * singleCoreSize;
        int64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;

        if (likely(singleInitOutputSize > 0)) {
            WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_INIT_OUTPUT);
#if CRA_QROW64_V20_ENABLE && CRA_QROW64_UB_CLEAN_ENABLE
            constexpr int64_t initBytes = CompactUb ? CraQ64Ub::End : INIT_OUTPUT_UB_BYTES;
#else
            constexpr int64_t initBytes = INIT_OUTPUT_UB_BYTES;
#endif
            constexpr int64_t initChunkSize = initBytes / sizeof(OUT_T);
            // ClearOutput runs before InitTensors; bind its scratch explicitly.
            // The existing pointer was not initialized at this call site.
            LocalTensor<OUT_T> initUb(TPosition::VECCALC, 0U, initChunkSize);
            Duplicate<OUT_T>(initUb, static_cast<OUT_T>(0), initChunkSize);
            SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_INIT_OUTPUT);
            WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_INIT_OUTPUT);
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
            SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_INIT_OUTPUT);
        }
    }

private:
    // // 同步初始化及释放
    __aicore__ inline void AllocEventID()
    {
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_PSCALE_BUF_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF1_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_ATTN_BUF_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF1_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF2_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF3_FLAG);
    }

    __aicore__ inline void FreeEventID()
    {
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_PSCALE_BUF_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF0_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_VEC1_RES_BUF1_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_ATTN_BUF_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF0_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF1_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF2_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_GMAX_UB_TO_L1_BUF3_FLAG);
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
        return peerGlobalMaxUB[spaceIdx * L1_SINGLE_GLOBAL_MAX_SIZE];
    }

    __aicore__ inline LocalTensor<half> GetLocalGlobalMaxUbByCurIdx(uint32_t spaceIdx)
    {
        return localGlobalMaxUB[spaceIdx * L1_SINGLE_GLOBAL_MAX_SIZE];
    }

    __aicore__ inline LocalTensor<half> GetLocalGrpMaxUbByLoopIdx(uint32_t loop)
    {
        uint32_t spaceIdx = loop / 2 * 2 % 20;
        return localGroupMaxUB[spaceIdx * SINGLE_GROUP_MAX_SPACE_SIZE];
    }

    __aicore__ inline LocalTensor<float> GetUpdateScaleByCurIdx(uint32_t spaceIdx)
    {
        return updateScaleUB[spaceIdx * UB_UPDATE_SIZE];
    }

    __aicore__ inline void GetPScaleParams(const RunInfo& runInfo, uint16_t& firstLoopStart, uint16_t& firstLoop,
                                           uint16_t& secondLoopStart, uint16_t& secondLoop)
    {
        uint32_t subBlockIdx = constInfo.subBlockIdx;
        uint16_t isLoopFirstTaskVecCore = (subBlockIdx == runInfo.s2FirstStartVecCore);
        uint32_t loop = runInfo.loop;
        uint32_t GROUP_MAX_SPACE_LEN = 20;
        uint32_t WHOLE_PROCESS_LOOP = 16;

        uint32_t curS2LoopIdx = runInfo.curS2LoopIdx;
        // 求单核目前为止，计算对应的第几个softmax(即第几个groupmax 8*128)（跨batch）
        // 等价groupMaxEndLoop = (loop % 2 == 0) ? ((subBlockIdx == 0) ? (loop / 2) : ((loop / 2) - 1)) : (loop / 2);
        uint32_t groupMaxEndLoop = (loop >> 1) - (subBlockIdx != 0 && loop % 2 == 0);
        // 这一轮pscale的任务loop在groupMax空间下发的groupMaxEndIdx，*2的原因是因为groupmax一片空间承载4*128
        uint32_t groupMaxEndIdx = groupMaxEndLoop * 2 % GROUP_MAX_SPACE_LEN + 1;

        // toProcessGroupMaxLoopLen 求当前FD切核对应的Tile(16个softmax是一个tile)在每个核上有占用几片groupmax(4*128)空间
        uint16_t toProcessGroupMaxLoopLen =
            (curS2LoopIdx + 1) - (curS2LoopIdx / WHOLE_PROCESS_LOOP) * WHOLE_PROCESS_LOOP + isLoopFirstTaskVecCore;
        toProcessGroupMaxLoopLen = toProcessGroupMaxLoopLen / 2 * 2;
        toProcessGroupMaxLoopLen =
            toProcessGroupMaxLoopLen < WHOLE_PROCESS_LOOP ? toProcessGroupMaxLoopLen : WHOLE_PROCESS_LOOP;
        firstLoop = (toProcessGroupMaxLoopLen / 2 + 1) / 2 * 2;
        secondLoop = toProcessGroupMaxLoopLen - firstLoop;
        int32_t firstLoopStartNotU = groupMaxEndIdx - toProcessGroupMaxLoopLen + 1;
        if (firstLoopStartNotU < 0) {
            firstLoopStart = firstLoopStartNotU + GROUP_MAX_SPACE_LEN;
            firstLoop = GROUP_MAX_SPACE_LEN - firstLoopStart;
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
} // namespace QFA_DIRECT_P_SOFTMAX_KERNEL
#endif // QUANT_FLASH_ATTN_BLOCK_VECTOR_DN_H_
