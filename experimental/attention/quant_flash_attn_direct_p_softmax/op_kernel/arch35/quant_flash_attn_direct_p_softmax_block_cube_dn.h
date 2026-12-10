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
 * \file quant_flash_atten_block_cube_dn.h
 * \brief
 */
#ifndef QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_QUANT_FLASH_ATTN_DIRECT_P_SOFTMAX_BLOCK_CUBE_DN_H_
#define QFA_DIRECT_P_SOFTMAX_OP_KERNEL_ARCH35_QUANT_FLASH_ATTN_DIRECT_P_SOFTMAX_BLOCK_CUBE_DN_H_

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_vec_intf.h"
#include "kernel_cube_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "quant_flash_attn_direct_p_softmax_template_tiling_key.h"
#include "quant_flash_attn_direct_p_softmax_common_def.h"
#include "cra_config.h"
#include "cra_stage_debug.h"
#if CRA_QROW64_HYBRID_ENABLE
#include "cra_scalar_fallback_message.h"
#endif
#include "../../common/op_kernel/memcopy/copy_gm_to_l1.h"

#ifndef CRA_FIXPIPE_AFFINE_ENABLE
#define CRA_FIXPIPE_AFFINE_ENABLE 0
#endif
#if CRA_FIXPIPE_AFFINE_ENABLE || CRA_QK_ORIENTATION_ENABLE
#include "c_api/cube_datamove/cube_datamove.h"
#endif
#if CRA_QK_ORIENTATION_ENABLE
#include "c_api/sys_var/sys_var.h"
#endif
#if CRA_FIXPIPE_AFFINE_ENABLE
#include "vf/vf_common_def.h"
#endif

#ifndef CRA_PV_L0AB_ALIAS_ENABLE
#define CRA_PV_L0AB_ALIAS_ENABLE 0
#endif

using namespace AscendC;
using namespace AscendC::Impl::Detail;

namespace QFA_DIRECT_P_SOFTMAX_KERNEL {

template <QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_Q>
__aicore__ inline constexpr GmFormat GetQueryGmFormat()
{
    static_assert((LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) || (LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) ||
                      (LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND),
                  "Get Query GmFormat fail, LAYOUT_Q is incorrect");
    if constexpr (LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) {
        return GmFormat::BSNGD;
    } else if constexpr (LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) {
        return GmFormat::BNGSD;
    } else if constexpr (LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND) {
        return GmFormat::TNGD;
    }
}

template <QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_KV, bool PAGE_ATTENTION>
__aicore__ inline constexpr GmFormat GetKVGmFormat()
{
    if constexpr (PAGE_ATTENTION) {
        static_assert(
            (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) || (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD),
            "Get Key or Value GmFormat fail, LAYOUT_KV is incorrect when PageAttention");
        if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) {
            return GmFormat::PA_BnBsND;
        } else if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) {
            return GmFormat::PA_BnNBsD;
        }
    } else {
        static_assert((LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) ||
                          (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) ||
                          (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND),
                      "Get Key or Value GmFormat fail, LAYOUT_KV is incorrect when KV Continuous");
        if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) {
            return GmFormat::BSND;
        } else if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) {
            return GmFormat::BNSD;
        } else if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND) {
            return GmFormat::TND;
        }
    }
}

template <QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_Q>
__aicore__ inline constexpr GmFormat GetQueryScaleGmFormat()
{
    if constexpr (LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) {
        return GmFormat::BNGSD2;
    } else if constexpr (LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) {
        return GmFormat::NBSGD2;
    } else if constexpr (LAYOUT_Q == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND) {
        return GmFormat::NTGD;
    }
}

template <QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_KV, bool PAGE_ATTENTION>
__aicore__ inline constexpr GmFormat GetKeyScaleGmFormat()
{
    if constexpr (PAGE_ATTENTION) {
        static_assert(
            (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) || (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD),
            "Get Key DeScale GmFormat fail, LAYOUT_KV is incorrect when PageAttention");
        if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) {
            return GmFormat::PA_BnBsND;
        } else if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) {
            return GmFormat::PA_BnNBsD;
        }
    } else {
        static_assert((LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) ||
                          (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) ||
                          (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND),
                      "Get Key DeScale GmFormat fail, LAYOUT_KV is incorrect when KV Continuous");
        if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) {
            return GmFormat::BSND;
        } else if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) {
            return GmFormat::BNSD;
        } else if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND) {
            return GmFormat::TND;
        }
    }
}

template <QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_KV, bool PAGE_ATTENTION>
__aicore__ inline constexpr GmFormat GetValueScaleGmFormat()
{
    if constexpr (PAGE_ATTENTION) {
        static_assert(
            (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) || (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD),
            "Get Key DeScale GmFormat fail, LAYOUT_KV is incorrect when PageAttention");
        if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) {
            return GmFormat::PA_BnBsND;
        } else if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) {
            return GmFormat::PA_BnNBsD;
        }
    } else {
        static_assert((LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) ||
                          (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) ||
                          (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND),
                      "Get Key DeScale GmFormat fail, LAYOUT_KV is incorrect when KV Continuous");
        if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BSND) {
            return GmFormat::BSND;
        } else if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::BNSD) {
            return GmFormat::BNSD;
        } else if constexpr (LAYOUT_KV == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND) {
            return GmFormat::TND2;
        }
    }
}

template <QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT>
__aicore__ inline constexpr bool IS_TND()
{
    return (LAYOUT == QFA_DIRECT_P_SOFTMAX_LAYOUT::TND);
}

template <typename T>
__aicore__ inline constexpr uint32_t GetBlockElemCnt()
{
    if constexpr (IS_4_BIT_WIDTH<T>()) {
        return AttentionCommon::BYTE_BLOCK * 2;
    } else {
        return AttentionCommon::BYTE_BLOCK / sizeof(T);
    }
}

template <typename QFAT>
class QuantFlashAttnDirectPSoftmaxBlockCubeDn {
public:
    using QUANT_T = typename QFAT::quantType;
    using SCALE_T = typename QFAT::scaleType;
    using OUT_T = typename QFAT::outputType;
    using SEQLEN_T = uint32_t;
    static constexpr bool SOFTMAX_DN = true;
    static constexpr bool PAGE_ATTENTION = QFAT::pageAttention;
    static constexpr bool HAS_MASK = QFAT::hasMask;
    static constexpr QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_Q = QFAT::qLayout;
    static constexpr QFA_DIRECT_P_SOFTMAX_LAYOUT LAYOUT_KV = QFAT::kvLayout;

    static constexpr uint32_t mBaseSize = 128;
    static constexpr uint32_t s2BaseSize = 256;
    static constexpr uint32_t dBaseSize = 128;
    static constexpr uint32_t dVBaseSize = 128;

    static constexpr GmFormat Q_FORMAT = GetQueryGmFormat<LAYOUT_Q>();
    static constexpr GmFormat KV_FORMAT = GetKVGmFormat<LAYOUT_KV, PAGE_ATTENTION>();
    static constexpr GmFormat Q_SCALE_FORMAT = GetQueryScaleGmFormat<LAYOUT_Q>();
    static constexpr GmFormat K_SCALE_FORMAT = GetKeyScaleGmFormat<LAYOUT_KV, PAGE_ATTENTION>();
    static constexpr GmFormat V_SCALE_FORMAT = GetValueScaleGmFormat<LAYOUT_KV, PAGE_ATTENTION>();

private:
    static constexpr AscendC::FixpipeConfig CFG_ROW_MAJOR_UB = {AscendC::CO2Layout::ROW_MAJOR, true};
    static constexpr uint32_t MXFP_GROUP_SIZE = 32U;
    static constexpr uint32_t QK_L0_S2_SPLIT_SIZE = 256;
    static constexpr bool Q_IS_TND = IS_TND<LAYOUT_Q>();
    static constexpr bool KV_IS_TND = IS_TND<LAYOUT_KV>();
    using COMPUTE_T = float;
    using DATA_T = uint8_t;
    static constexpr uint8_t VEC0 = 0;
    static constexpr uint8_t VEC1 = 1;

    const ConstInfo& constInfo;
    const SeqLensTool<LAYOUT_Q, SEQLEN_T>& qSeqLensTool;
    const SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool;

    GlobalTensor<int32_t> blockTableGm;
    FaGmTensor<DATA_T, Q_FORMAT, SEQLEN_T, Q_IS_TND> queryGm;
    FaGmTensor<DATA_T, KV_FORMAT, SEQLEN_T, KV_IS_TND> keyGm;
    FaGmTensor<DATA_T, KV_FORMAT, SEQLEN_T, KV_IS_TND> valueGm;
    FaGmTensor<SCALE_T, Q_SCALE_FORMAT, SEQLEN_T, Q_IS_TND> queryScaleGm;
    FaGmTensor<SCALE_T, K_SCALE_FORMAT, SEQLEN_T, KV_IS_TND> keyScaleGm;
    FaGmTensor<SCALE_T, V_SCALE_FORMAT, SEQLEN_T, KV_IS_TND> valueScaleGm;

    CopyQueryGmToL1<DATA_T, Q_FORMAT> copyQueryGmToL1;
    CopyKvGmToL1<DATA_T, KV_FORMAT> copyKvGmToL1;
    CopyQueryScaleGmToL1<SCALE_T, Q_SCALE_FORMAT> copyQueryScaleGmToL1;
    CopyKeyScaleGmToL1<SCALE_T, K_SCALE_FORMAT> copyKeyScaleGmToL1;
    CopyValueScaleGmToL1<SCALE_T, V_SCALE_FORMAT> copyValueScaleGmToL1;

    // =================================L1 Buffer=================================
    static constexpr uint32_t L1_Q_SIZE = 128 * 128 / 2;                               // 8K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t L1_Q_DESCALE_SIZE = 128 * (128 / 32) * sizeof(SCALE_T);  // 0.5K
    static constexpr uint32_t L1_KV_SIZE = 512 * 128 / 2;                              // 32K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t L1_KV_DESCALE_SIZE = 512 * (128 / 32) * sizeof(SCALE_T); // 2K
    static constexpr uint32_t L1_P_SIZE = 128 * 256 / 2;                               // 16K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t L1_P_DESCALE_SIZE = 128 * 2 * (256 / 64 + 1) * sizeof(SCALE_T); // 1.25K
    static constexpr uint32_t L1_Q_BUFCNT = 2;
    static constexpr uint32_t L1_KV_BUFCNT = 4;
    static constexpr uint32_t L1_P_BUFCNT = 20;

    static constexpr uint32_t L1_SINGLE_GLOBAL_MAX_SIZE = 128;

    // 静态
    LocalTensor<DATA_T> pL1Tensor;
    LocalTensor<SCALE_T> pDescaleL1Tensor;
    LocalTensor<DATA_T> qL1Tensor;
    LocalTensor<SCALE_T> qDescaleL1Tensor;
    LocalTensor<DATA_T> kvL1Tensor;
    LocalTensor<SCALE_T> kvDescaleL1Tensor;
    LocalTensor<half> localGlobalMaxL1;

    // =================================L0 Buffer=================================
    static constexpr uint32_t QK_L0A_SIZE = 256 * 128 / 2; // 8K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t QK_L0B_SIZE = 128 * 128 / 2; // 8K, 2个fp4_e2m1元素为1B
#if CRA_QROW64_V20_ENABLE
    static constexpr uint32_t QK_L0C_SIZE = 2U * 64U * 256U * sizeof(COMPUTE_T);
#elif CRA_DENSE64_C0_RING_RAIL_ENABLE
    static constexpr uint32_t QK_L0C_SIZE = 5U * 64U * 128U * sizeof(COMPUTE_T);
#else
    static constexpr uint32_t QK_L0C_SIZE = 256 * 128 * sizeof(COMPUTE_T); // 64K
#endif
    static constexpr uint32_t QK_L0AB_BUFCNT = 2;
    static constexpr uint32_t QK_L0C_BUFCNT = 1;
    static constexpr uint32_t PV_L0A_SIZE = 256 * (128 + 16) / 2;                 // 18K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t PV_L0B_SIZE = 256 * (128 + 16) / 2;                 // 18K, 2个fp4_e2m1元素为1B
    static constexpr uint32_t PV_L0C_SIZE = (128 + 16) * 128 * sizeof(COMPUTE_T); // 72K
    static constexpr uint32_t V_SCALE_L0A_SIZE = (256 / 64) * ((128 + 16) / 16) * 32;
#if CRA_PV_L0AB_ALIAS_ENABLE
    static constexpr uint32_t PV_L0AB_BUFCNT = 2;
#else
    static constexpr uint32_t PV_L0AB_BUFCNT = 1;
#endif
    static constexpr uint32_t PV_L0C_BUFCNT = 1;
#if CRA_DENSE64_C0_RING_RAIL_ENABLE
    static_assert(QK_L0C_SIZE * QK_L0C_BUFCNT + PV_L0C_SIZE * PV_L0C_BUFCNT <= 256U * 1024U);
#endif

    // 静态
    // L0A
#if CRA_QROW64_CUBE_RESCALE_ENABLE
    bool cubeRestoreIdentityLoaded = false;
#endif
#if CRA_QROW64_HYBRID_ENABLE
    bool ubHistoryDumpPending[2] = {false, false};
#endif
    LocalTensor<DATA_T> qkL0ATensor;
    LocalTensor<DATA_T> pvL0ATensor;

    // L0B
    LocalTensor<DATA_T> qkL0BTensor;
    LocalTensor<DATA_T> pvL0BTensor;

    // L0C
    LocalTensor<float> qkL0CTensor;
    LocalTensor<float> pvL0CTensor;

    // UB
    LocalTensor<half> mm1ResUB;
    LocalTensor<float> mm2ResUB;
    LocalTensor<half> peerGlobalMaxUB;

    // =================================Event&Buffer ID===========================
    // mte2 <> mte1 EventID
    static constexpr uint32_t Q_EVENT0 = EVENT_ID2;
    static constexpr uint32_t Q_EVENT1 = EVENT_ID3;
    uint32_t qBufId = 0;
    static constexpr uint32_t KV_EVENT0 = EVENT_ID4;
    static constexpr uint32_t KV_EVENT1 = EVENT_ID5;
    static constexpr uint32_t KV_EVENT2 = EVENT_ID6;
    static constexpr uint32_t KV_EVENT3 = EVENT_ID7;
    uint32_t kvBufId = 0;

    // mte1 <> mmad EventID
    static constexpr uint32_t QK_L0AB_EVENT0 = EVENT_ID2;
    static constexpr uint32_t QK_L0AB_EVENT1 = EVENT_ID3;
#if CRA_PV_L0AB_ALIAS_ENABLE
    // PV0 A/MX prefix aliases QK1 A/MX tail; both own the same credit.
    static constexpr uint32_t PV_L0AB_EVENT0 = EVENT_ID3;
#else
    static constexpr uint32_t PV_L0AB_EVENT0 = EVENT_ID4;
#endif
    static constexpr uint32_t PV_L0AB_EVENT1 = EVENT_ID5;
    uint32_t qkL0abBufId = 0;
    uint32_t pvL0abBufId = 0;
    // mmad <> fixpipe EventID
    static constexpr uint32_t QK_L0C_EVENT0 = EVENT_ID2;
    static constexpr uint32_t QK_L0C_EVENT1 = EVENT_ID3;
    static constexpr uint32_t PV_L0C_EVENT0 = EVENT_ID4;
    uint32_t qkL0cBufId = 0;
    uint32_t pvL0cBufId = 0;

    uint32_t headDimInt8 = 0;

public:
    __aicore__ inline QuantFlashAttnDirectPSoftmaxBlockCubeDn(ConstInfo& constInfo,
                                                              SeqLensTool<LAYOUT_Q, SEQLEN_T>& qSeqLensTool,
                                                              SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool)
        : constInfo(constInfo),
          qSeqLensTool(qSeqLensTool),
          kvSeqLensTool(kvSeqLensTool){};

    __aicore__ inline void InitInput(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                     __gm__ uint8_t* dequantScaleQuery, __gm__ uint8_t* dequantScaleKey,
                                     __gm__ uint8_t* dequantScaleValue, __gm__ uint8_t* blockTable)
    {
        if constexpr (PAGE_ATTENTION) {
            blockTableGm.SetGlobalBuffer((__gm__ int32_t*)blockTable);
        }

        headDimInt8 = (constInfo.dSize / GetBlockElemCnt<QUANT_T>()) * GetBlockElemCnt<DATA_T>();
        InitQBuffer(constInfo.bSize, constInfo.n2Size, constInfo.gSize, constInfo.s1Size, headDimInt8, qSeqLensTool,
                    queryGm, query);
        InitKVBuffer(constInfo.bSize, constInfo.s2Size, constInfo.n2Size, constInfo.blockSize, headDimInt8,
                     kvSeqLensTool, keyGm, key);
        InitKVBuffer(constInfo.bSize, constInfo.s2Size, constInfo.n2Size, constInfo.blockSize, headDimInt8,
                     kvSeqLensTool, valueGm, value);
        InitQScaleBuffer(constInfo.bSize, constInfo.n2Size, constInfo.gSize, constInfo.s1Size,
                         constInfo.dSize / MXFP_GROUP_SIZE, qSeqLensTool, queryScaleGm, dequantScaleQuery);
        InitKScaleBuffer(constInfo.bSize, constInfo.s2Size, constInfo.n2Size, constInfo.blockSize,
                         constInfo.dSize / MXFP_GROUP_SIZE, kvSeqLensTool, keyScaleGm, dequantScaleKey);

        InitVScaleBuffer(
            constInfo.bSize, static_cast<uint32_t>((constInfo.maxSeqlenKv + 63) / 64 * 64 / (2 * MXFP_GROUP_SIZE)),
            constInfo.n2Size, constInfo.blockSize, 2 * constInfo.dSize, kvSeqLensTool, valueScaleGm, dequantScaleValue);
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void InitTensors()
    {
        // Initialize UnitFlag before issuing any MMAD/Fixpipe. The CO1 address
        // is only the inactive quant-table pointer; FPC bit 63 resets flags.
        LocalTensor<uint64_t> unitFlagConfig(TPosition::CO1, 0, 1);
        SetFixPipeConfig(unitFlagConfig, true);
#if CRA_QK_ORIENTATION_ENABLE
        if constexpr (OrientQK) {
            // One fixed direction per section, before any MMAD; never switch in a tile loop.
            SetMMColumnMajor();
            asc_set_l0c2gm_channel_para(uint64_t(1) << 48); // NZ2DN srcNzC0Stride=1
        } else
#endif
        {
            SetMMRowMajor(); // original QK NZ2ND traversal
        }
#if CRA_FIXPIPE_AFFINE_ENABLE
        // One coefficient for the kernel: the supplied attention scale is immutable.
        // PV uses NoQuant and does not overwrite the scalar quant-pre register.
        union {
            float value;
            uint32_t bits;
        } coefficient;
        coefficient.value = Mxfp4Api::CraFixpipeAffineEll(constInfo.scaleValue);
        SetFixpipePreQuantFlag(static_cast<uint64_t>(coefficient.bits));
        PipeBarrier<PIPE_FIX>();
#endif
#if CRA_QROW64_CUBE_RESCALE_ENABLE
        if constexpr (OrientQK) {
            SetHF32Mode(HF32Mode::DISABLE);
        }
#endif
        AllocEventID CRA_QK_ORIENT_ARGS();

        // L1
        uint32_t addrL1Start = 0;
        pL1Tensor = LocalTensor<DATA_T>(TPosition::A1, addrL1Start, L1_P_SIZE * L1_P_BUFCNT); // 16K * 20 = 320K

        addrL1Start += L1_P_SIZE * L1_P_BUFCNT;
        pDescaleL1Tensor =
            LocalTensor<SCALE_T>(TPosition::A1, addrL1Start, L1_P_DESCALE_SIZE * L1_P_BUFCNT); // 1.25K * 20 = 25K

        addrL1Start += L1_P_DESCALE_SIZE * L1_P_BUFCNT;
        qL1Tensor = LocalTensor<DATA_T>(TPosition::A1, addrL1Start, L1_Q_SIZE * L1_Q_BUFCNT); // 8K * 2 = 16K

        addrL1Start += L1_Q_SIZE * L1_Q_BUFCNT;
        qDescaleL1Tensor =
            LocalTensor<SCALE_T>(TPosition::A1, addrL1Start, L1_Q_DESCALE_SIZE * L1_Q_BUFCNT); // 0.5K * 2 = 1K

        addrL1Start += L1_Q_DESCALE_SIZE * L1_Q_BUFCNT;
        kvL1Tensor = LocalTensor<DATA_T>(TPosition::A1, addrL1Start, L1_KV_SIZE * L1_KV_BUFCNT); // 32K * 4 = 128K

        addrL1Start += L1_KV_SIZE * L1_KV_BUFCNT;
        kvDescaleL1Tensor =
            LocalTensor<SCALE_T>(TPosition::A1, addrL1Start, L1_KV_DESCALE_SIZE * L1_KV_BUFCNT); // 2K * 4 = 8K

        addrL1Start += L1_KV_DESCALE_SIZE * L1_KV_BUFCNT;
        localGlobalMaxL1 = LocalTensor<half>(TPosition::A1, addrL1Start, 256 * 4); // 512b

        // L0A: the running-reference path has one resident Q and one V.
        uint32_t addrL0AStart = 0;
#if CRA_QROW64_CUBE_RESCALE_ENABLE
        if constexpr (OrientQK) {
            qkL0ATensor = LocalTensor<DATA_T>(TPosition::A2, 0, CraCubeRescale::QueryBytes);
            pvL0ATensor = LocalTensor<DATA_T>(TPosition::A2, CraCubeRescale::QueryBytes, CraCubeRescale::ValueBytes);
            cubeRestoreIdentityLoaded = false;
        } else
#endif
        {
            qkL0ATensor = LocalTensor<DATA_T>(TPosition::A2, addrL0AStart,
                                              CRA_QK_LAYOUT_VALUE(8192U, QK_L0A_SIZE) * QK_L0AB_BUFCNT); // 8K * 2 = 16K

#if CRA_PV_L0AB_ALIAS_ENABLE
            // QK A: [0,32KiB), PV A: [28KiB,46KiB), [46KiB,64KiB).
            // MX destinations inherit this 4KiB alias at data_address / 16.
            addrL0AStart = CRA_QK_LAYOUT_VALUE(16 * 1024, 28 * 1024);
#else
            addrL0AStart += CRA_QK_LAYOUT_VALUE(8192U, QK_L0A_SIZE) * QK_L0AB_BUFCNT;
#endif
            pvL0ATensor = LocalTensor<DATA_T>(TPosition::A2, addrL0AStart,
                                              PV_L0A_SIZE *
#if CRA_QROW64_V20_ENABLE
                                                  CRA_QK_LAYOUT_VALUE(2U, PV_L0AB_BUFCNT)
#else
                                                  PV_L0AB_BUFCNT
#endif
            ); // 18K * 2 = 36K
        }

        // L0B
        uint32_t addrL0BStart = 0;
        qkL0BTensor = LocalTensor<DATA_T>(TPosition::B2, addrL0BStart,
                                          CRA_QK_LAYOUT_VALUE(16384U, QK_L0B_SIZE) * QK_L0AB_BUFCNT); // 8K * 2 = 16K

        addrL0BStart += CRA_QK_LAYOUT_VALUE(16384U, QK_L0B_SIZE) * QK_L0AB_BUFCNT;
        pvL0BTensor = LocalTensor<DATA_T>(TPosition::B2, addrL0BStart,
                                          CRA_QK_LAYOUT_VALUE(16384U, PV_L0B_SIZE) * PV_L0AB_BUFCNT); // 8K * 2 = 16K

        // L0C
        uint32_t addrL0CStart = 0;
        qkL0CTensor = LocalTensor<float>(TPosition::CO1, addrL0CStart,
                                         QK_L0C_SIZE * QK_L0C_BUFCNT / sizeof(float)); // 64K * 2 = 128K

        addrL0CStart += QK_L0C_SIZE * QK_L0C_BUFCNT;
        pvL0CTensor = LocalTensor<float>(TPosition::CO1, addrL0CStart,
                                         PV_L0C_SIZE * PV_L0C_BUFCNT / sizeof(float)); // 72K * 1 = 72K

        // Initialize the extra ones row for the persistent PV denominator.
#if CRA_PV_L0AB_ALIAS_ENABLE
        for (uint32_t slot = 0; slot < PV_L0AB_BUFCNT; ++slot) {
            pvL0abBufId = slot;
            InitL0BufferForReduceSum CRA_QK_ORIENT_ARGS();
        }
        pvL0abBufId = 0;
#else
#if CRA_QROW64_V20_ENABLE
        for (uint32_t slot = 0U; slot < CRA_QK_LAYOUT_VALUE(
#if CRA_QROW64_CUBE_RESCALE_ENABLE
                                            1U,
#else
                                            2U,
#endif
                                            1U);
             ++slot) {
            pvL0abBufId = slot;
            InitL0BufferForReduceSum CRA_QK_ORIENT_ARGS();
        }
        pvL0abBufId = 0U;
#else
        InitL0BufferForReduceSum CRA_QK_ORIENT_ARGS();
#endif
#endif

        // Vector UB
        mm1ResUB = LocalTensor<half>(TPosition::VECCALC, 0, 256 * 128 * 2);
        mm2ResUB = LocalTensor<float>(TPosition::VECCALC, 128 * 1024, 128 * 64);
        peerGlobalMaxUB = LocalTensor<half>(TPosition::VECCALC, 229888, 128 * 4);
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void ReleaseTensors()
    {
        FreeEventID CRA_QK_ORIENT_ARGS();
    }

#include "cra_qrow64_v20_cube_methods.h"
#include "cra_hybrid_restore_helpers.h"

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void ComputeMm1(const RunInfo& info)
    {
        if (unlikely(info.isFirstS2Loop)) {
            WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qBufId);
            CopyQGmToL1(info); // 单次最大128行
            CopyQScaleGmToL1(info);
            SetFlag<HardEvent::MTE2_MTE1>(Q_EVENT0 + qBufId);
            WaitFlag<HardEvent::MTE2_MTE1>(Q_EVENT0 + qBufId);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        CopyKGmToL1(info); // 单次最大256行
        CopyKScaleGmToL1(info);
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);
        {
            uint32_t loopCnt = CeilDiv((uint32_t)info.actSingleLoopS2Size, (uint32_t)QK_L0_S2_SPLIT_SIZE);
            uint32_t actS2Size = QK_L0_S2_SPLIT_SIZE;
            uint32_t actS2SizeAlign = QK_L0_S2_SPLIT_SIZE;
            for (uint32_t loop = 0; loop < loopCnt; ++loop) {
                if (loop + 1 == loopCnt) {
                    actS2Size = info.actSingleLoopS2Size - loop * QK_L0_S2_SPLIT_SIZE;
                    actS2SizeAlign = info.actSingleLoopS2SizeAlign16 - loop * QK_L0_S2_SPLIT_SIZE;
                }

                {
                    WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkL0abBufId);
#if CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE
                    if constexpr (OrientQK) {
                        // The first two relative tiles populate both Q banks.
                        // K/P/V and the ones helper never write oriented Q's A banks.
                        if (info.curS2LoopIdx < QK_L0AB_BUFCNT) {
                            LoadQToL0 CRA_QK_ORIENT_ARGS(info);
                        }
                    } else {
                        LoadQToL0 CRA_QK_ORIENT_ARGS(info);
                    }
#else
                    LoadQToL0 CRA_QK_ORIENT_ARGS(info); // 128 * 128
#endif
                    LoadKToL0 CRA_QK_ORIENT_ARGS(info, loop, actS2SizeAlign); // 128 * 128
                    SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkL0abBufId);
                    WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkL0abBufId);
                    MatmulQK CRA_QK_ORIENT_ARGS(info, actS2Size); // 128 * 128 * 128
                    SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkL0abBufId);
                    qkL0abBufId = (qkL0abBufId + 1) % QK_L0AB_BUFCNT;
                }
                FixpipeMm1 CRA_QK_ORIENT_ARGS(info, loop, actS2Size); // 128 * 256
                qkL0cBufId = (qkL0cBufId + 1) % QK_L0C_BUFCNT;
            }
        }
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        kvBufId = (kvBufId + 1) % L1_KV_BUFCNT;

        if (unlikely(info.isLastS2Loop)) {
            SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qBufId);
            qBufId = (qBufId + 1) % L1_Q_BUFCNT;
        }
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void ComputeMm2(const RunInfo& info)
    {
        // The ones-row helper owns and restores its KV and L0A events.
        // Run it before acquiring either event for the actual PV inputs.
        if (info.isLastS2Loop) {
            InitL0BufferForReduceSum CRA_QK_ORIENT_ARGS();
        }
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        if (info.actSingleLoopS2SizeAlign != info.actSingleLoopS2SizeAlign64) {
            InitConstValueParams<uint16_t> PL1InitParams(
                1, static_cast<uint16_t>(info.actSingleLoopS2SizeAlign64 - info.actSingleLoopS2SizeAlign), 0, 0x0000);
            uint32_t l1P_Base_Offset = (info.loop % 20) * L1_P_SIZE;
            Fill(pL1Tensor[l1P_Base_Offset + info.actSingleLoopS2SizeAlign * 32].template ReinterpretCast<uint16_t>(),
                 PL1InitParams);
            if (info.actMSizeAlign128 == mBaseSize) {
                Fill(pL1Tensor[l1P_Base_Offset + 2 * info.actSingleLoopS2SizeAlign * 32 + 32 * 32]
                         .template ReinterpretCast<uint16_t>(),
                     PL1InitParams);
            }
        }
        if (info.actSingleLoopS2Size != info.actSingleLoopS2SizeAlign64) {
            InitConstValueParams<uint16_t> kvL1InitParams(
                1, static_cast<uint16_t>((info.actSingleLoopS2SizeAlign64 - info.actSingleLoopS2Size)), 0, 0x0000);
            uint32_t l1V_Base_Offset = kvBufId * L1_KV_SIZE;
            uint32_t vOffset = constInfo.dSize / 4 * info.actSingleLoopS2Size;
            Fill(kvL1Tensor[l1V_Base_Offset + constInfo.dSize / 4 * info.actSingleLoopS2Size]
                     .template ReinterpretCast<uint16_t>(),
                 kvL1InitParams);
            Fill(kvL1Tensor[l1V_Base_Offset + constInfo.dSize / 4 * info.actSingleLoopS2Size * 2 +
                            (info.actSingleLoopS2SizeAlign64 - info.actSingleLoopS2Size) * constInfo.dSize / 4]
                     .template ReinterpretCast<uint16_t>(),
                 kvL1InitParams);
        }
        CopyVGmToL1(info);
        CopyVScaleGmToL1(info);
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);
        {
            if (info.isFirstS2Loop) {
                WaitFlag<HardEvent::FIX_M>(PV_L0C_EVENT0 + pvL0cBufId);
            }
            {
#if CRA_PV_L0AB_ALIAS_ENABLE
                const uint32_t pvL0abEvent =
                    pvL0abBufId == 0 ? CRA_QK_LAYOUT_VALUE(EVENT_ID4, PV_L0AB_EVENT0) : PV_L0AB_EVENT1;
                WaitFlag<HardEvent::M_MTE1>(pvL0abEvent);
#else
                WaitFlag<HardEvent::M_MTE1>(CRA_QK_LAYOUT_VALUE(EVENT_ID4, PV_L0AB_EVENT0) + pvL0abBufId);
#endif
                LoadPToL0 CRA_QK_ORIENT_ARGS(info);
                LoadVToL0 CRA_QK_ORIENT_ARGS(info);
#if CRA_PV_L0AB_ALIAS_ENABLE
                SetFlag<HardEvent::MTE1_M>(pvL0abEvent);
                WaitFlag<HardEvent::MTE1_M>(pvL0abEvent);
#else
                SetFlag<HardEvent::MTE1_M>(CRA_QK_LAYOUT_VALUE(EVENT_ID4, PV_L0AB_EVENT0) + pvL0abBufId);
                WaitFlag<HardEvent::MTE1_M>(CRA_QK_LAYOUT_VALUE(EVENT_ID4, PV_L0AB_EVENT0) + pvL0abBufId);
#endif
                MatmulPV CRA_QK_ORIENT_ARGS(info);
#if CRA_PV_L0AB_ALIAS_ENABLE
                SetFlag<HardEvent::M_MTE1>(pvL0abEvent);
#else
                SetFlag<HardEvent::M_MTE1>(CRA_QK_LAYOUT_VALUE(EVENT_ID4, PV_L0AB_EVENT0) + pvL0abBufId);
#endif
            }
            if (info.isLastS2Loop) {
                SetFlag<HardEvent::M_FIX>(PV_L0C_EVENT0 + pvL0cBufId);
                WaitFlag<HardEvent::M_FIX>(PV_L0C_EVENT0 + pvL0cBufId);
                // Reuse L0C under FIX_M independently; acquire output UB only
                // immediately before its next Fixpipe overwrite.
                CrossCoreWaitFlag<CRA_OUTPUT_ACK_SYNC_MODE, PIPE_FIX>(CRA_OUTPUT_ACK_FLAG);
                CrossCoreWaitFlag<CRA_OUTPUT_ACK_SYNC_MODE, PIPE_FIX>(CRA_OUTPUT_ACK_FLAG + 16);
                FixpipeMm2(info);
                SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0 + pvL0cBufId);
            }
        }
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        kvBufId = (kvBufId + 1) % L1_KV_BUFCNT;
#if CRA_PV_L0AB_ALIAS_ENABLE
        pvL0abBufId = (pvL0abBufId + 1) % PV_L0AB_BUFCNT;
#endif
    }

#if CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE
#if CRA_NEXT_K_STAGE_ENABLE
    // The consumer cursor identifies this turn's already-submitted V packet.
    // Keep the normal K,V,Knext,Vnext MTE2 packet order without a producer cursor.
    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void SubmitNextK(const RunInfo& nextQk)
    {
        static_assert(OrientQK, "Next-K staging requires oriented full tiles");
        const uint32_t slot = (kvBufId + 1) % L1_KV_BUFCNT;
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + slot);
        CopyNextKGmToL1(nextQk, slot);
        CopyNextKScaleGmToL1(nextQk, slot);
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + slot);
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void StageKOnly(const RunInfo& nextQk)
    {
        static_assert(OrientQK, "Next-K staging requires oriented full tiles");
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);
        WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkL0abBufId);
        LoadKToL0 CRA_QK_ORIENT_ARGS(nextQk, 0, QK_L0_S2_SPLIT_SIZE);
        // This ready event precedes every following P/PS wait on MTE1.
        SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkL0abBufId);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        kvBufId = (kvBufId + 1) % L1_KV_BUFCNT;
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void SubmitCurrentV(const RunInfo& nextPv)
    {
        static_assert(OrientQK, "Next-K staging requires oriented full tiles");
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        CopyPreparedVGmToL1(nextPv, kvBufId);
        CopyPreparedVScaleGmToL1(nextPv, kvBufId);
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void StagePOnly(const RunInfo& nextPv)
    {
        static_assert(OrientQK, "Next-K staging requires oriented full tiles");
        // PV1..15 already follow PV0's original dual-PS wait on MTE1.
        if (nextPv.curS2LoopIdx >= 16) {
            constexpr uint16_t jointReadyFlag = 0;
            CrossCoreWaitFlag<4, PIPE_MTE1>(jointReadyFlag + (nextPv.loop % 2) * 16);
        }
#if CRA_PV_L0AB_ALIAS_ENABLE
        const uint32_t pvL0abEvent = pvL0abBufId == 0 ? EVENT_ID4 : PV_L0AB_EVENT1;
        WaitFlag<HardEvent::M_MTE1>(pvL0abEvent);
#else
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4 + pvL0abBufId);
#endif
        LoadPToL0 CRA_QK_ORIENT_ARGS(nextPv);
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void IssueStagedQK(const RunInfo& qk)
    {
        static_assert(OrientQK, "Next-K staging requires oriented full tiles");
        // StageKOnly has already returned the L1 packet and advanced its
        // consumer cursor. Only the L0 ready/free generation is owned here.
        WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkL0abBufId);
        MatmulQK CRA_QK_ORIENT_ARGS(qk, QK_L0_S2_SPLIT_SIZE);
        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkL0abBufId);
        qkL0abBufId = (qkL0abBufId + 1) % QK_L0AB_BUFCNT;
        FixpipeMm1 CRA_QK_ORIENT_ARGS(qk, 0, QK_L0_S2_SPLIT_SIZE);
        qkL0cBufId = (qkL0cBufId + 1) % QK_L0C_BUFCNT;
    }
#endif

    // Kernel guards: oriented full S256, warm Q banks, an ordinary non-first/
    // non-last PV, same query, and the existing QK-first P-ring ownership bound.
    // No cursor advances here: C and C+1 are this turn's two GM packets only.
    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void PrepareQKAndP(const RunInfo& qk, const RunInfo& pv)
    {
        static_assert(OrientQK, "Prepared operands require the oriented full-tile path");
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        CopyKGmToL1(qk);
        CopyKScaleGmToL1(qk);
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);

        const uint32_t vSlot = (kvBufId + 1) % L1_KV_BUFCNT;
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + vSlot);
        CopyPreparedVGmToL1(pv, vSlot);
        CopyPreparedVScaleGmToL1(pv, vSlot);
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + vSlot);

        // Bootstrap PV1..15 follows PV0's existing PS waits on MTE1.
        // Later tiles have exactly one joint P+PS producer, selected by loop.
        if (pv.curS2LoopIdx >= 16) {
            constexpr uint16_t jointReadyFlag = 0;
            CrossCoreWaitFlag<4, PIPE_MTE1>(jointReadyFlag + (pv.loop % 2) * 16);
        }
#if CRA_PV_L0AB_ALIAS_ENABLE
        const uint32_t pvL0abEvent = pvL0abBufId == 0 ? EVENT_ID4 : PV_L0AB_EVENT1;
        WaitFlag<HardEvent::M_MTE1>(pvL0abEvent);
#else
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4 + pvL0abBufId);
#endif
        LoadPToL0 CRA_QK_ORIENT_ARGS(pv);
    }

    // Return immediately after QK Fixpipe submission. Kernel must publish its
    // original score-ready flag before calling FinishVAndPV.
    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void IssuePreparedQK(const RunInfo& qk)
    {
        static_assert(OrientQK, "Prepared operands require the oriented full-tile path");
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);
        WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkL0abBufId);
        LoadKToL0 CRA_QK_ORIENT_ARGS(qk, 0, QK_L0_S2_SPLIT_SIZE);
        SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkL0abBufId);
        WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkL0abBufId);
        MatmulQK CRA_QK_ORIENT_ARGS(qk, QK_L0_S2_SPLIT_SIZE);
        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkL0abBufId);
        qkL0abBufId = (qkL0abBufId + 1) % QK_L0AB_BUFCNT;
        FixpipeMm1 CRA_QK_ORIENT_ARGS(qk, 0, QK_L0_S2_SPLIT_SIZE);
        qkL0cBufId = (qkL0cBufId + 1) % QK_L0C_BUFCNT;

        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        kvBufId = (kvBufId + 1) % L1_KV_BUFCNT;
        if (unlikely(qk.isLastS2Loop)) {
            SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qBufId);
            qBufId = (qBufId + 1) % L1_Q_BUFCNT;
        }
    }

    // Prepare holds the PV bank. Only V remains to load; do not reacquire
    // the same M_MTE1 credit or consume the joint-ready flag a second time.
    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void FinishVAndPV(const RunInfo& pv)
    {
        static_assert(OrientQK, "Prepared operands require the oriented full-tile path");
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kvBufId);
        LoadVToL0 CRA_QK_ORIENT_ARGS(pv);
#if CRA_PV_L0AB_ALIAS_ENABLE
        const uint32_t pvL0abEvent = pvL0abBufId == 0 ? EVENT_ID4 : PV_L0AB_EVENT1;
        SetFlag<HardEvent::MTE1_M>(pvL0abEvent);
        WaitFlag<HardEvent::MTE1_M>(pvL0abEvent);
#else
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4 + pvL0abBufId);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID4 + pvL0abBufId);
#endif
        MatmulPV CRA_QK_ORIENT_ARGS(pv);
#if CRA_PV_L0AB_ALIAS_ENABLE
        SetFlag<HardEvent::M_MTE1>(pvL0abEvent);
#else
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4 + pvL0abBufId);
#endif
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kvBufId);
        kvBufId = (kvBufId + 1) % L1_KV_BUFCNT;
#if CRA_PV_L0AB_ALIAS_ENABLE
        pvL0abBufId = (pvL0abBufId + 1) % PV_L0AB_BUFCNT;
#endif
    }
#endif

#if CRA_TILE_READY_EXECUTOR_ENABLE && CRA_QK_ORIENTATION_ENABLE
    // This executor never advances the legacy Q/KV/QK/PV cursors. All physical
    // destinations are explicit and remain query-local until the tail drain.
    __aicore__ inline void TileReadyBeginQuery(const RunInfo& info, uint32_t qSlot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qSlot);
        TileReadyCopyQLeaf(info, qSlot);
        TileReadyCopyQScaleLeaf(info, qSlot);
        SetFlag<HardEvent::MTE2_MTE1>(Q_EVENT0 + qSlot);
        WaitFlag<HardEvent::MTE2_MTE1>(Q_EVENT0 + qSlot);
    }

    __aicore__ inline void TileReadyPrepareQK(const RunInfo& info, uint32_t kSlot, uint32_t qSlot, uint32_t qkSlot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kSlot);
        TileReadyCopyKLeaf(info, kSlot);
        TileReadyCopyKScaleLeaf(info, kSlot);
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kSlot);
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kSlot);
        WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkSlot);
        if (info.curS2LoopIdx < QK_L0AB_BUFCNT) {
            TileReadyLoadQLeaf(info, qSlot, qkSlot);
        }
        TileReadyLoadKLeaf(info, 0, QK_L0_S2_SPLIT_SIZE, kSlot, qkSlot);
        SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkSlot);
        // Both K data and MX scale have been consumed on MTE1.
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kSlot);
        if (info.isLastS2Loop) {
            SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qSlot);
        }
    }

#if CRA_KV_OVERLAP_ENABLE
    // GM prefetch has no MTE1 ready WAIT: it cannot hold up the current PV.
    __aicore__ inline void TileReadySubmitK(const RunInfo& info, uint32_t kSlot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kSlot);
        TileReadyCopyKLeaf(info, kSlot);
        TileReadyCopyKScaleLeaf(info, kSlot);
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kSlot);
    }

    // Consume the prefetched K only after the preceding PV M is submitted.
    __aicore__ inline void TileReadyLoadQK(const RunInfo& info, uint32_t kSlot, uint32_t qSlot, uint32_t qkSlot)
    {
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kSlot);
        WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkSlot);
        if (info.curS2LoopIdx < QK_L0AB_BUFCNT) {
            TileReadyLoadQLeaf(info, qSlot, qkSlot);
        }
        TileReadyLoadKLeaf(info, 0, QK_L0_S2_SPLIT_SIZE, kSlot, qkSlot);
        SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkSlot);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kSlot);
        if (info.isLastS2Loop) {
            SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qSlot);
        }
    }
#endif

    __aicore__ inline void TileReadyIssueQK(const RunInfo& info, uint32_t qkSlot)
    {
        WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkSlot);
        TileReadyMatmulQKLeaf(info, QK_L0_S2_SPLIT_SIZE, qkSlot);
        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkSlot);
#if CRA_KV_QUARTER_STREAM_ENABLE
        if (info.isFirstS2Loop) {
            CrossCoreWaitFlag<4, PIPE_FIX>(9U);
            TileReadyFixpipeQKLeaf(info, 0);
            CrossCoreSetFlag<4, PIPE_FIX>(9U);
        } else {
            // Interleave rails: g0, g2, g1, g3. Each q has its own S credit.
            for (uint32_t quarter = 0; quarter < 2U; ++quarter) {
                for (uint32_t producer = 0; producer < 2U; ++producer) {
                    CrossCoreWaitFlag<4, PIPE_FIX>(9U + quarter + producer * 16U);
                    TileReadyFixpipeQuarterQKLeaf(info, producer, quarter);
                    CrossCoreSetFlag<4, PIPE_FIX>(9U + quarter + producer * 16U);
                }
            }
        }
#elif CRA_KV_HALF_PARALLEL_ENABLE
        const uint32_t sSlot = info.curS2LoopIdx % 2U;
        if (info.isFirstS2Loop) {
            // Tile0 owns the complete original S/raw-k/anchor on AIV0.
            CrossCoreWaitFlag<4, PIPE_FIX>(9U + sSlot);
            TileReadyFixpipeQKLeaf(info, 0);
            CrossCoreSetFlag<4, PIPE_FIX>(9U + sSlot);
        } else {
            for (uint32_t producer = 0; producer < 2U; ++producer) {
                // Each disjoint KV half independently acquires and publishes S.
                CrossCoreWaitFlag<4, PIPE_FIX>(9U + sSlot + producer * 16U);
                TileReadyFixpipeHalfQKLeaf(info, producer);
                CrossCoreSetFlag<4, PIPE_FIX>(9U + sSlot + producer * 16U);
            }
        }
#else
        const uint32_t producer = info.curS2LoopIdx % 2U;
        const uint32_t sSlot = (info.curS2LoopIdx / 2U) % 2U;
        CrossCoreWaitFlag<4, PIPE_FIX>(9U + sSlot + producer * 16U);
        TileReadyFixpipeQKLeaf(info, 0);
        CrossCoreSetFlag<4, PIPE_FIX>(9U + sSlot + producer * 16U);
#endif
    }

    __aicore__ inline void TileReadyPrepareV(const RunInfo& info, uint32_t vSlot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + vSlot);
        TileReadyCopyVLeaf(info, vSlot);
        TileReadyCopyVScaleLeaf(info, vSlot);
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + vSlot);
    }

    __aicore__ inline void TileReadyRelayAnchor()
    {
        // AIV0 uploads one common per-row reference; it already owns PS0.
        // Relay neither waits for peer Vec1 nor obtains an owner ACK.
        CrossCoreWaitFlag<4, PIPE_MTE1>(5);
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = 8;
        copyParams.srcGap = 0;
        copyParams.dstGap = 0;
        DataCopyL1ToUB<half, VEC1>(peerGlobalMaxUB, localGlobalMaxL1[128], copyParams);
        CrossCoreSetFlag<4, PIPE_MTE1>(7 + 16);
    }

#if CRA_KV_OVERLAP_ENABLE
    // Hold one PV operand lease across early V and late P/PS loading.
    __aicore__ inline void TileReadyStageV(const RunInfo& info, uint32_t vSlot, uint32_t pvSlot)
    {
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4 + pvSlot);
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + vSlot);
        TileReadyLoadVLeaf(info, vSlot, pvSlot);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + vSlot);
    }

    // StageV owns this bank already. Do not acquire or load V a second time.
    __aicore__ inline void TileReadyIssuePreparedPV(const RunInfo& info, uint32_t pSlot, uint32_t pvSlot)
    {
#if CRA_KV_HALF_PARALLEL_ENABLE
        const uint32_t localSlot = info.curS2LoopIdx % 2U;
#else
        const uint32_t producer = info.curS2LoopIdx % 2U;
        const uint32_t localSlot = (info.curS2LoopIdx / 2U) % 2U;
#endif
        if (info.isFirstS2Loop) {
            WaitFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
        }
#if CRA_KV_QUARTER_STREAM_ENABLE
        if (info.isFirstS2Loop) {
            CrossCoreWaitFlag<4, PIPE_MTE1>(3U);
            TileReadyLoadPLeaf(info, pSlot, pvSlot);
            CrossCoreSetFlag<4, PIPE_MTE1>(3U);
        } else {
            // StageV holds the single bank until all four data/MX pieces arrive.
            for (uint32_t quarter = 0; quarter < 2U; ++quarter) {
                for (uint32_t producer = 0; producer < 2U; ++producer) {
                    CrossCoreWaitFlag<4, PIPE_MTE1>(3U + quarter + producer * 16U);
                    TileReadyLoadPQuarterLeaf(info, pSlot, pvSlot, 2U * producer + quarter);
                    CrossCoreSetFlag<4, PIPE_MTE1>(3U + quarter + producer * 16U);
                }
            }
        }
#elif CRA_KV_HALF_PARALLEL_ENABLE
        CrossCoreWaitFlag<4, PIPE_MTE1>(3U + localSlot);
        if (!info.isFirstS2Loop) {
            CrossCoreWaitFlag<4, PIPE_MTE1>(3U + localSlot + 16U);
        }
        // Both producers assemble the original full P/PS layout in L1.
        TileReadyLoadPLeaf(info, pSlot, pvSlot);
        CrossCoreSetFlag<4, PIPE_MTE1>(3U + localSlot);
        if (!info.isFirstS2Loop) {
            CrossCoreSetFlag<4, PIPE_MTE1>(3U + localSlot + 16U);
        }
#else
        CrossCoreWaitFlag<4, PIPE_MTE1>(3U + localSlot + producer * 16U);
        TileReadyLoadPLeaf(info, pSlot, pvSlot);
        // The producer may reuse P/PS only after both MTE1 reads finish.
        CrossCoreSetFlag<4, PIPE_MTE1>(3U + localSlot + producer * 16U);
#endif
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4 + pvSlot);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID4 + pvSlot);
        TileReadyMatmulPVLeaf(info, pvSlot);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4 + pvSlot);
        if (info.isLastS2Loop) {
            SetFlag<HardEvent::M_FIX>(PV_L0C_EVENT0);
            WaitFlag<HardEvent::M_FIX>(PV_L0C_EVENT0);
            TileReadyFixpipePVLeaf(info);
            SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
            CrossCoreSetFlag<4, PIPE_FIX>(2);
            CrossCoreSetFlag<4, PIPE_FIX>(2 + 16);
        }
    }
#endif

    __aicore__ inline void TileReadyIssuePV(const RunInfo& info, uint32_t pSlot, uint32_t vSlot, uint32_t pvSlot)
    {
        const uint32_t producer = info.curS2LoopIdx % 2U;
        const uint32_t localSlot = (info.curS2LoopIdx / 2U) % 2U;
        if (info.isFirstS2Loop) {
            WaitFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
        }
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4 + pvSlot);
        CrossCoreWaitFlag<4, PIPE_MTE1>(3U + localSlot + producer * 16U);
        TileReadyLoadPLeaf(info, pSlot, pvSlot);
        // LoadData includes P and PS. Return the joint lease only after both.
        CrossCoreSetFlag<4, PIPE_MTE1>(3U + localSlot + producer * 16U);
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + vSlot);
        TileReadyLoadVLeaf(info, vSlot, pvSlot);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + vSlot);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4 + pvSlot);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID4 + pvSlot);
        TileReadyMatmulPVLeaf(info, pvSlot);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4 + pvSlot);
        if (info.isLastS2Loop) {
            SetFlag<HardEvent::M_FIX>(PV_L0C_EVENT0);
            WaitFlag<HardEvent::M_FIX>(PV_L0C_EVENT0);
            TileReadyFixpipePVLeaf(info);
            SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
            CrossCoreSetFlag<4, PIPE_FIX>(2);
            CrossCoreSetFlag<4, PIPE_FIX>(2 + 16);
        }
    }

    __aicore__ inline void TileReadyDrainQuery(uint32_t qSlot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qSlot);
        SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qSlot);
        for (uint32_t slot = 0; slot < L1_KV_BUFCNT; ++slot) {
            WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + slot);
            SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + slot);
        }
        for (uint32_t slot = 0; slot < 2U; ++slot) {
            WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + slot);
            SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + slot);
#if !CRA_KV_OVERLAP_ENABLE
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4 + slot);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4 + slot);
#endif
        }
#if CRA_KV_OVERLAP_ENABLE
        // Only bank0 participates. Unused event5 stays for final FreeEventID.
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
#endif
        WaitFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
        SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
    }
#endif

#if CRA_KV_PARTIAL_PV_STREAM_ENABLE
    // The existing PV allocation is partitioned into complementary K128 inputs.
    // Its full, uniform initialization also seeds both native ones rows.
    __aicore__ inline void PartialPvStageVHalf(const RunInfo& info, uint32_t vSlot, uint32_t rail)
    {
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID4 + rail);
        if (rail == 0U) {
            // A alone acquires the complete V packet's ready token.
            WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + vSlot);
        }
        PartialPvLoadVHalfLeaf(info, vSlot, rail);
        if (rail == 1U) {
            // Both halves have now consumed their data and scale from L1.
            SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + vSlot);
        }
    }

    __aicore__ inline void PartialPvIssueHalf(const RunInfo& info, uint32_t pSlot, uint32_t rail)
    {
        if (info.isFirstS2Loop) {
            if (rail == 0U) {
                WaitFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
                // P0 is published once by AIV0, covering both halves.
                CrossCoreWaitFlag<4, PIPE_MTE1>(3U);
            }
            for (uint32_t quarter = 0U; quarter < 2U; ++quarter) {
                PartialPvLoadPQuarterLeaf(info, pSlot, rail, quarter);
            }
            if (rail == 1U) {
                // The joint P0 lease returns only after the second half's MX.
                CrossCoreSetFlag<4, PIPE_MTE1>(3U);
            }
        } else {
            for (uint32_t quarter = 0U; quarter < 2U; ++quarter) {
                const uint32_t flag = 3U + quarter + 16U * rail;
                CrossCoreWaitFlag<4, PIPE_MTE1>(flag);
                PartialPvLoadPQuarterLeaf(info, pSlot, rail, quarter);
                CrossCoreSetFlag<4, PIPE_MTE1>(flag);
            }
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4 + rail);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID4 + rail);
        PartialPvMatmulHalfLeaf(info, rail);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4 + rail);
        if (info.isLastS2Loop && rail == 1U) {
            SetFlag<HardEvent::M_FIX>(PV_L0C_EVENT0);
            WaitFlag<HardEvent::M_FIX>(PV_L0C_EVENT0);
            TileReadyFixpipePVLeaf(info);
            SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
            CrossCoreSetFlag<4, PIPE_FIX>(2U);
            CrossCoreSetFlag<4, PIPE_FIX>(2U + 16U);
        }
    }

    __aicore__ inline void PartialPvLoadPQuarterLeaf(const RunInfo& info, uint32_t pSlot, uint32_t rail,
                                                     uint32_t quarter)
    {
        const uint32_t group = 2U * rail + quarter;
        LoadData2DParamsV2 data;
        data.mStartPosition = 4U * group;
        data.kStartPosition = 0U;
        data.mStep = 4U;
        data.kStep = 2U;
        data.srcStride = 16U;
        data.dstStride = 8U;
        data.ifTranspose = true;

        const uint32_t pL1Offset = pSlot * (L1_P_SIZE / sizeof(DATA_T));
        const uint32_t pScaleL1Offset = pSlot * (L1_P_DESCALE_SIZE / sizeof(SCALE_T));
        const uint32_t halfOffset = rail * (8192U / sizeof(DATA_T));
        LoadData(pvL0BTensor[halfOffset + quarter * (4096U / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                 pL1Tensor[pL1Offset].ReinterpretCast<QUANT_T>(), data);

        // Native K128 MX has two columns, independent of the data slab offset.
        const uint64_t mxBase = (uint64_t)pvL0BTensor[halfOffset].GetPhyAddr() / 16U;
        asc_copy_l12l0b_mx(mxBase + 32U * quarter, (__cbuf__ fp8_e8m0_t*)pDescaleL1Tensor[pScaleL1Offset].GetPhyAddr(),
                           0, group, 8, 1, 5, 2);
    }

#if CRA_DENSE64_PPS_STREAM_ENABLE
    __aicore__ inline void PartialPvDenseS3LoadPPlaneLeaf(const RunInfo& info, uint32_t pSlot, uint32_t rail,
                                                          uint32_t quarter, uint32_t plane)
    {
        const uint32_t group = 2U * rail + quarter;
        LoadData2DParamsV2 data;
        data.mStartPosition = 4U * group;
        data.kStartPosition = plane;
        data.mStep = 4U;
        data.kStep = 1U;
        data.srcStride = 16U;
        data.dstStride = 8U;
        data.ifTranspose = true;

        const uint32_t pL1Offset = pSlot * (L1_P_SIZE / sizeof(DATA_T));
        const uint32_t dataOffset =
            rail * (8192U / sizeof(DATA_T)) + quarter * (4096U / sizeof(DATA_T)) + plane * (2048U / sizeof(DATA_T));
        LoadData(pvL0BTensor[dataOffset].ReinterpretCast<QUANT_T>(), pL1Tensor[pL1Offset].ReinterpretCast<QUANT_T>(),
                 data);
    }

    __aicore__ inline void PartialPvDenseS3LoadPscaleQuarterLeaf(const RunInfo& info, uint32_t pSlot, uint32_t rail,
                                                                 uint32_t quarter)
    {
        const uint32_t group = 2U * rail + quarter;
        const uint32_t pScaleL1Offset = pSlot * (L1_P_DESCALE_SIZE / sizeof(SCALE_T));
        const uint32_t halfOffset = rail * (8192U / sizeof(DATA_T));
        // Preserve native K128's two MX columns, independent of the data planes.
        const uint64_t mxBase = (uint64_t)pvL0BTensor[halfOffset].GetPhyAddr() / 16U;
        asc_copy_l12l0b_mx(mxBase + 32U * quarter, (__cbuf__ fp8_e8m0_t*)pDescaleL1Tensor[pScaleL1Offset].GetPhyAddr(),
                           0, group, 8, 1, 5, 2);
    }

    __aicore__ inline void PartialPvDenseS3IssuePpsHalf(const RunInfo& info, uint32_t pSlot, uint32_t rail)
    {
        // Full0 retains the original joint P lease and complete loading path.
        if (info.isFirstS2Loop) {
            PartialPvIssueHalf(info, pSlot, rail);
            return;
        }
        for (uint32_t quarter = 0U; quarter < 2U; ++quarter) {
            const uint32_t data0 = CRA_DENSE64_PPS_DATA0_FLAG(quarter) + 16U * rail;
            const uint32_t data1 = CRA_DENSE64_PPS_DATA1_FLAG(quarter) + 16U * rail;
            const uint32_t psReady = 3U + quarter + 16U * rail;
            CrossCoreWaitFlag<4, PIPE_MTE1>(data0);
            PartialPvDenseS3LoadPPlaneLeaf(info, pSlot, rail, quarter, 0U);
            CrossCoreWaitFlag<4, PIPE_MTE1>(data1);
            PartialPvDenseS3LoadPPlaneLeaf(info, pSlot, rail, quarter, 1U);
            CrossCoreWaitFlag<4, PIPE_MTE1>(psReady);
            PartialPvDenseS3LoadPscaleQuarterLeaf(info, pSlot, rail, quarter);
            // Both data planes and MX have finished reading this quarter's L1 lease.
            CrossCoreSetFlag<4, PIPE_MTE1>(psReady);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID4 + rail);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID4 + rail);
        PartialPvMatmulHalfLeaf(info, rail);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID4 + rail);
        if (info.isLastS2Loop && rail == 1U) {
            SetFlag<HardEvent::M_FIX>(PV_L0C_EVENT0);
            WaitFlag<HardEvent::M_FIX>(PV_L0C_EVENT0);
            TileReadyFixpipePVLeaf(info);
            SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
            CrossCoreSetFlag<4, PIPE_FIX>(2U);
            CrossCoreSetFlag<4, PIPE_FIX>(2U + 16U);
        }
    }
#endif

    __aicore__ inline void PartialPvLoadVHalfLeaf(const RunInfo& info, uint32_t vSlot, uint32_t rail)
    {
        LoadData2DParamsV2 data;
        data.mStartPosition = 8U * rail;
        data.kStartPosition = 0U;
        data.mStep = 8U;
        data.kStep = 2U;
        data.srcStride = 16U;
        data.dstStride = 9U;
        data.ifTranspose = true;

        LoadData2DMxParams scale;
        scale.xStartPosition = 0U;
        scale.yStartPosition = 2U * rail;
        scale.xStep = 8U;
        scale.yStep = 2U;
        scale.srcStride = 4U;
        scale.dstStride = 2U;

        const uint32_t halfOffset = rail * (9216U / sizeof(DATA_T));
        const uint32_t vL1Offset = vSlot * (L1_KV_SIZE / sizeof(DATA_T));
        const uint32_t vScaleL1Offset = vSlot * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        // Only eight D16 rows are overwritten. The ninth ones row is retained.
        LoadData(pvL0ATensor[halfOffset].ReinterpretCast<QUANT_T>(), kvL1Tensor[vL1Offset].ReinterpretCast<QUANT_T>(),
                 kvDescaleL1Tensor[vScaleL1Offset], data, scale);
    }

    __aicore__ inline void PartialPvMatmulHalfLeaf(const RunInfo& info, uint32_t rail)
    {
        MmadParams params;
        params.m = 144U;
        params.n = 128U;
        params.k = 128U;
        params.cmatrixInitVal = info.isFirstS2Loop && rail == 0U;
        params.cmatrixSource = false;
        params.disableGemv = true;
        params.unitFlag = 0U;
        const uint32_t aOffset = rail * (9216U / sizeof(DATA_T));
        const uint32_t bOffset = rail * (8192U / sizeof(DATA_T));
        Mmad(pvL0CTensor, pvL0ATensor[aOffset].ReinterpretCast<QUANT_T>(),
             pvL0BTensor[bOffset].ReinterpretCast<QUANT_T>(), params);
    }

    __aicore__ inline void PartialPvDrainQuery(uint32_t qSlot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qSlot);
        SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qSlot);
        for (uint32_t slot = 0U; slot < L1_KV_BUFCNT; ++slot) {
            WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + slot);
            SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + slot);
        }
        for (uint32_t slot = 0U; slot < 2U; ++slot) {
            WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + slot);
            SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + slot);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4 + slot);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4 + slot);
        }
        WaitFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
        SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
    }
#endif

#if CRA_KV_PARTIAL_PV_S3_STREAM_ENABLE
    __aicore__ inline void PartialPvS3IssueQK(const RunInfo& info, uint32_t qkSlot)
    {
        WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkSlot);
        TileReadyMatmulQKLeaf(info, QK_L0_S2_SPLIT_SIZE, qkSlot);
        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkSlot);
        if (info.isFirstS2Loop) {
            // Full S0 owns the complete three-slot view on AIV0.
            CrossCoreWaitFlag<4, PIPE_FIX>(9U);
            TileReadyFixpipeQKLeaf(info, 0U);
            CrossCoreSetFlag<4, PIPE_FIX>(9U);
        } else {
            const uint32_t slot = info.curS2LoopIdx % CRA_S3_SLOT_COUNT;
            for (uint32_t quarter = 0U; quarter < 2U; ++quarter) {
                for (uint32_t producer = 0U; producer < 2U; ++producer) {
                    const uint32_t flag = 9U + 2U * slot + quarter + 16U * producer;
                    CrossCoreWaitFlag<4, PIPE_FIX>(flag);
                    PartialPvS3FixpipeQuarterQKLeaf(info, producer, quarter);
                    CrossCoreSetFlag<4, PIPE_FIX>(flag);
                }
            }
        }
    }

    __aicore__ inline void PartialPvS3FixpipeQuarterQKLeaf(const RunInfo& info, uint32_t producer, uint32_t quarter)
    {
        const uint32_t group = 2U * producer + quarter;
        const uint32_t qkL0COffset = group * 4U * 16U * 128U;
        const uint32_t slot = info.curS2LoopIdx % CRA_S3_SLOT_COUNT;
        const uint32_t sOffset = slot * (CRA_S3_SLOT_BYTES / sizeof(half)) + quarter * 128U;
        // Explicit view includes the final VF's read-only lookahead/PV alias.
        LocalTensor<half> sView(TPosition::VECCALC, 0U, CRA_S3_VIEW_HALF_ELEMENTS);
        SetFixpipeNz2ndFlag(1, 0, 0);
        PipeBarrier<PIPE_FIX>();
        asc_copy_l0c2ub(
            (__ubuf__ half*)sView[sOffset].GetPhyAddr(), (__cc__ COMPUTE_T*)qkL0CTensor[qkL0COffset].GetPhyAddr(), 64,
            128, 256, 128, 0, producer, 0, 3,
            static_cast<uint64_t>(CRA_FIXPIPE_SCALE_VECTOR_ENABLE ? QuantMode_t::F322F16 : QuantMode_t::QF322F16_PRE),
            0, false, false, static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, 0, false, false, false, true);
    }
#endif

#if CRA_KV_PARTIAL_PV_DENSE_S3_ENABLE
#if CRA_DENSE64_C0_RING_RAIL_ENABLE
    __aicore__ inline uint32_t DenseRailC0Quarter(uint32_t tile, uint32_t group)
    {
        return tile < 3U ? group : (4U * tile + 2U + group) % 5U;
    }

    __aicore__ inline void DenseRailPrepareFullQK(const RunInfo& info, uint32_t kSlot, uint32_t qSlot, uint32_t qkSlot)
    {
        WaitFlag<HardEvent::M_MTE1>(qkSlot);
        TileReadyPrepareQK(info, kSlot, qSlot, qkSlot);
    }

    __aicore__ inline void DenseRailLoadFullQK(const RunInfo& info, uint32_t kSlot, uint32_t qSlot, uint32_t qkSlot)
    {
        WaitFlag<HardEvent::M_MTE1>(qkSlot);
        TileReadyLoadQK(info, kSlot, qSlot, qkSlot);
    }

    __aicore__ inline void DenseRailIssueFullQK(const RunInfo& info, uint32_t qkSlot)
    {
        PartialPvDenseS3IssueQK(info, qkSlot);
        SetFlag<HardEvent::M_MTE1>(qkSlot);
    }

    __aicore__ inline void DenseRailLoadK(const RunInfo& info, uint32_t kSlot, uint32_t qkSlot, uint32_t rail)
    {
        if (rail == 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kSlot);
        }
        const uint32_t event = 2U * rail + qkSlot;
        WaitFlag<HardEvent::M_MTE1>(event);
        const uint32_t cSlot = DenseRailC0Quarter(info.curS2LoopIdx, 2U * rail);
        if (cSlot != 4U) {
            PartialPvDenseS3LoadKHalfLeaf(info, kSlot, qkSlot, rail);
        } else {
            DenseRailLoadWrappedK(info, kSlot, qkSlot, rail);
        }
        SetFlag<HardEvent::MTE1_M>(event);
        if (rail == 1U) {
            // The shared L1 packet returns only after both half reads complete.
            SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kSlot);
            if (info.isLastS2Loop) {
                SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + info.mloop % 2U);
            }
        }
    }

    __aicore__ inline void DenseRailLoadWrappedK(const RunInfo& info, uint32_t kSlot, uint32_t qkSlot, uint32_t rail)
    {
        const uint32_t halfOffset = (qkSlot * 16384U + rail * 8192U) / sizeof(DATA_T);
        const uint32_t kOffset = kSlot * (L1_KV_SIZE / sizeof(DATA_T));
        const uint32_t scaleOffset = kSlot * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        for (uint32_t quarter = 0U; quarter < 2U; ++quarter) {
            LoadData2DParamsV2 data;
            data.mStartPosition = 8U * rail + 4U * quarter;
            data.kStartPosition = 0U;
            data.mStep = 4U;
            data.kStep = constInfo.dSize / GetBlockElemCnt<QUANT_T>();
            data.srcStride = info.actSingleLoopS2SizeAlign / 16U;
            data.dstStride = 4U;
            data.ifTranspose = false;
            LoadData(qkL0BTensor[halfOffset + quarter * (4096U / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                     kvL1Tensor[kOffset].ReinterpretCast<QUANT_T>(), data);
        }
        // N8xK2 MX equals two adjacent N4xK2 views, unlike the data planes.
        const uint64_t mxBase = (uint64_t)qkL0BTensor[halfOffset].GetPhyAddr() / 16U;
        asc_copy_l12l0b_mx(mxBase, (__cbuf__ fp8_e8m0_t*)kvDescaleL1Tensor[scaleOffset].GetPhyAddr(), 8U * rail, 0, 8,
                           constInfo.dSize / GetBlockElemCnt<QUANT_T>(), constInfo.dSize / GetBlockElemCnt<QUANT_T>(),
                           constInfo.dSize / GetBlockElemCnt<QUANT_T>());
    }

    __aicore__ inline void DenseRailIssueQK(const RunInfo& info, uint32_t qkSlot, uint32_t rail)
    {
        const uint32_t event = 2U * rail + qkSlot;
        WaitFlag<HardEvent::MTE1_M>(event);
        const uint32_t cSlot = DenseRailC0Quarter(info.curS2LoopIdx, 2U * rail);
        const uint32_t pieces = cSlot == 4U ? 2U : 1U;
        for (uint32_t part = 0U; part < pieces; ++part) {
            MmadParams params;
            params.unitFlag = 3U;
            params.m = info.actMSizeAlign128;
            params.n = pieces == 1U ? 128U : 64U;
            params.k = constInfo.dSize;
            params.cmatrixInitVal = true;
            params.cmatrixSource = false;
            params.disableGemv = true;
            const uint32_t aOffset = qkSlot * (8192U / sizeof(DATA_T));
            const uint32_t bOffset = (qkSlot * 16384U + rail * 8192U + part * 4096U) / sizeof(DATA_T);
            const uint32_t cOffset = ((cSlot + part) % 5U) * 8192U;
            Mmad(qkL0CTensor[cOffset], qkL0ATensor[aOffset].ReinterpretCast<QUANT_T>(),
                 qkL0BTensor[bOffset].ReinterpretCast<QUANT_T>(), params);
        }
        SetFlag<HardEvent::M_MTE1>(event);
        const uint32_t slot = info.curS2LoopIdx % CRA_S3_SLOT_COUNT;
        for (uint32_t quarter = 0U; quarter < 2U; ++quarter) {
            const uint32_t flag = 9U + 2U * slot + quarter + 16U * rail;
            CrossCoreWaitFlag<4, PIPE_FIX>(flag);
            PartialPvDenseS3FixpipeOrderedQuarterQKLeaf(info, rail, quarter);
            CrossCoreSetFlag<4, PIPE_FIX>(flag);
        }
    }
#endif

#if CRA_DENSE64_QK_RAIL_INTERLEAVE_ENABLE
    __aicore__ inline void PartialPvDenseS3LoadRailQK(const RunInfo& info, uint32_t kSlot, uint32_t qSlot,
                                                      uint32_t qkSlot)
    {
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + kSlot);
        WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkSlot);
        if (info.curS2LoopIdx < QK_L0AB_BUFCNT) {
            TileReadyLoadQLeaf(info, qSlot, qkSlot);
        }
        for (uint32_t rail = 0U; rail < 2U; ++rail) {
            PartialPvDenseS3LoadKHalfLeaf(info, kSlot, qkSlot, rail);
        }
        SetFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkSlot);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + kSlot);
        if (info.isLastS2Loop) {
            SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qSlot);
        }
    }

    __aicore__ inline void PartialPvDenseS3LoadKHalfLeaf(const RunInfo& info, uint32_t kSlot, uint32_t qkSlot,
                                                         uint32_t rail)
    {
        LoadData2DParamsV2 data;
        data.mStartPosition = 8U * rail;
        data.kStartPosition = 0U;
        data.mStep = 8U;
        data.kStep = constInfo.dSize / GetBlockElemCnt<QUANT_T>();
        data.srcStride = info.actSingleLoopS2SizeAlign / 16U;
        data.dstStride = 8U;
        data.ifTranspose = false;

        LoadData2DMxParams scale;
        scale.xStartPosition = 8U * rail;
        scale.yStartPosition = 0U;
        scale.xStep = 8U;
        scale.yStep = data.kStep;
        scale.srcStride = scale.yStep;
        scale.dstStride = scale.yStep;

        const uint32_t bOffset = (qkSlot * 16384U + rail * 8192U) / sizeof(DATA_T);
        const uint32_t kOffset = kSlot * (L1_KV_SIZE / sizeof(DATA_T));
        const uint32_t scaleOffset = kSlot * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        LoadData(qkL0BTensor[bOffset].ReinterpretCast<QUANT_T>(), kvL1Tensor[kOffset].ReinterpretCast<QUANT_T>(),
                 kvDescaleL1Tensor[scaleOffset], data, scale);
    }

    __aicore__ inline void PartialPvDenseS3MatmulQKHalfLeaf(const RunInfo& info, uint32_t qkSlot, uint32_t rail)
    {
        MmadParams params;
        params.unitFlag = 3U;
        params.m = info.actMSizeAlign128;
        params.n = 128U;
        params.k = constInfo.dSize;
        params.cmatrixInitVal = true;
        params.cmatrixSource = false;
        params.disableGemv = true;
        const uint32_t aOffset = qkSlot * (8192U / sizeof(DATA_T));
        const uint32_t bOffset = (qkSlot * 16384U + rail * 8192U) / sizeof(DATA_T);
        const uint32_t cOffset = rail * 16384U;
        Mmad(qkL0CTensor[cOffset], qkL0ATensor[aOffset].ReinterpretCast<QUANT_T>(),
             qkL0BTensor[bOffset].ReinterpretCast<QUANT_T>(), params);
    }

    __aicore__ inline void PartialPvDenseS3IssueRailQK(const RunInfo& info, uint32_t qkSlot, uint32_t rail)
    {
        if (rail == 0U) {
            WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkSlot);
        }
        PartialPvDenseS3MatmulQKHalfLeaf(info, qkSlot, rail);
        if (rail == 1U) {
            // Both native K halves and the shared Q remain leased through B.
            SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkSlot);
        }
        const uint32_t slot = info.curS2LoopIdx % CRA_S3_SLOT_COUNT;
        for (uint32_t quarter = 0U; quarter < 2U; ++quarter) {
            const uint32_t flag = 9U + 2U * slot + quarter + 16U * rail;
            CrossCoreWaitFlag<4, PIPE_FIX>(flag);
            PartialPvDenseS3FixpipeOrderedQuarterQKLeaf(info, rail, quarter);
            CrossCoreSetFlag<4, PIPE_FIX>(flag);
        }
    }
#endif

    __aicore__ inline void PartialPvDenseS3IssueQK(const RunInfo& info, uint32_t qkSlot)
    {
        WaitFlag<HardEvent::MTE1_M>(QK_L0AB_EVENT0 + qkSlot);
        TileReadyMatmulQKLeaf(info, QK_L0_S2_SPLIT_SIZE, qkSlot);
        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0 + qkSlot);
        if (info.isFirstS2Loop) {
            CrossCoreWaitFlag<4, PIPE_FIX>(9U);
            TileReadyFixpipeQKLeaf(info, 0U);
            CrossCoreSetFlag<4, PIPE_FIX>(9U);
        } else {
            const uint32_t slot = info.curS2LoopIdx % CRA_S3_SLOT_COUNT;
#if CRA_DENSE64_ORDERED_FIX_ENABLE
            for (uint32_t producer = 0U; producer < 2U; ++producer) {
                for (uint32_t quarter = 0U; quarter < 2U; ++quarter) {
                    const uint32_t flag = 9U + 2U * slot + quarter + 16U * producer;
                    CrossCoreWaitFlag<4, PIPE_FIX>(flag);
                    PartialPvDenseS3FixpipeOrderedQuarterQKLeaf(info, producer, quarter);
                    CrossCoreSetFlag<4, PIPE_FIX>(flag);
                }
            }
#else
            for (uint32_t producer = 0U; producer < 2U; ++producer) {
                const uint32_t flag = 9U + 2U * slot + 16U * producer;
                // A dense whole-half writer must own both quarter read leases.
                CrossCoreWaitFlag<4, PIPE_FIX>(flag);
                CrossCoreWaitFlag<4, PIPE_FIX>(flag + 1U);
                PartialPvDenseS3FixpipeHalfQKLeaf(info, producer);
                // Both ready tokens follow the same complete KV128 FIX.
                CrossCoreSetFlag<4, PIPE_FIX>(flag);
                CrossCoreSetFlag<4, PIPE_FIX>(flag + 1U);
            }
#endif
        }
    }

    __aicore__ inline void PartialPvDenseS3FixpipeHalfQKLeaf(const RunInfo& info, uint32_t producer)
    {
        const uint32_t qkL0COffset = 16384U * producer;
        const uint32_t slot = info.curS2LoopIdx % CRA_S3_SLOT_COUNT;
        const uint32_t sOffset = slot * (CRA_DENSE_S3_SLOT_BYTES / sizeof(half));
        LocalTensor<half> sView(TPosition::VECCALC, 0U, CRA_DENSE_S3_VIEW_HALF_ELEMENTS);
#if !CRA_KV_PARTIAL_PV_DENSE_FIXCFG_ENABLE
        SetFixpipeNz2ndFlag(1, 0, 0);
        PipeBarrier<PIPE_FIX>();
#endif
        asc_copy_l0c2ub(
            (__ubuf__ half*)sView[sOffset].GetPhyAddr(), (__cc__ COMPUTE_T*)qkL0CTensor[qkL0COffset].GetPhyAddr(), 128,
            128, 128, 128, 0, producer, 0, 3,
            static_cast<uint64_t>(CRA_FIXPIPE_SCALE_VECTOR_ENABLE ? QuantMode_t::F322F16 : QuantMode_t::QF322F16_PRE),
            0, false, false, static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, 0, false, false, false, true);
    }

#if CRA_DENSE64_ORDERED_FIX_ENABLE
    __aicore__ inline void PartialPvDenseS3FixpipeOrderedQuarterQKLeaf(const RunInfo& info, uint32_t producer,
                                                                       uint32_t quarter)
    {
#if CRA_DENSE64_C0_RING_RAIL_ENABLE
        const uint32_t qkL0COffset = DenseRailC0Quarter(info.curS2LoopIdx, 2U * producer + quarter) * 8192U;
#else
        const uint32_t qkL0COffset = (2U * producer + quarter) * 8192U;
#endif
        const uint32_t slot = info.curS2LoopIdx % CRA_S3_SLOT_COUNT;
#if CRA_DENSE64_QPHASE_ENABLE
        const uint32_t sOffset = slot * (CRA_DENSE_S3_SLOT_BYTES / sizeof(half)) +
                                 (quarter == 0U ? 0U : CRA_DENSE_S3_QPHASE_QUARTER_HALF_STRIDE);
#else
        const uint32_t sOffset = slot * (CRA_DENSE_S3_SLOT_BYTES / sizeof(half)) + quarter * 8192U;
#endif
        LocalTensor<half> sView(TPosition::VECCALC, 0U, CRA_DENSE_S3_VIEW_HALF_ELEMENTS);
        asc_copy_l0c2ub(
            (__ubuf__ half*)sView[sOffset].GetPhyAddr(), (__cc__ COMPUTE_T*)qkL0CTensor[qkL0COffset].GetPhyAddr(), 64,
            128, 128, 128, 0, producer, 0, 3,
            static_cast<uint64_t>(CRA_FIXPIPE_SCALE_VECTOR_ENABLE ? QuantMode_t::F322F16 : QuantMode_t::QF322F16_PRE),
            0, false, false, static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, 0, false, false, false, true);
    }
#endif
#endif

    __aicore__ inline void CopyGMaxL1ToUb(const RunInfo& runInfo)
    {
        LocalTensor<half> localGlobalMax0 = localGlobalMaxL1[runInfo.tileMaxIdx * 256];
        LocalTensor<half> localGlobalMax1 = localGlobalMaxL1[runInfo.tileMaxIdx * 256 + L1_SINGLE_GLOBAL_MAX_SIZE];
        LocalTensor<half> peerGlobalMax = peerGlobalMaxUB[runInfo.tileMaxIdx * 128];

        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = 8;
        intriParams.srcGap = 0;
        intriParams.dstGap = 0;

        DataCopyL1ToUB<half, VEC0>(peerGlobalMax, localGlobalMax0, intriParams);
        DataCopyL1ToUB<half, VEC1>(peerGlobalMax, localGlobalMax1, intriParams);
    }

private:
#if CRA_TILE_READY_EXECUTOR_ENABLE && CRA_QK_ORIENTATION_ENABLE
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
    // The caller already owns this L1 bank's MTE1->MTE2 credit. Clear only
    // padded tail banks; an aligned query executes the original copies.
    // This is the same L1 Fill/MTE2 fence used by InitL0BufferForReduceSum.
    __aicore__ static __attribute__((noinline)) void CraTailZeroL1(LocalTensor<DATA_T> tensor, uint32_t bytes)
    {
        InitConstValueParams<uint16_t> params(1, static_cast<uint16_t>(bytes / AttentionCommon::BYTE_BLOCK), 0, 0x0000);
        Fill(tensor.template ReinterpretCast<uint16_t>(), params);
        PipeBarrier<PIPE_MTE2>();
    }
#endif
    __aicore__ inline void TileReadyCopyQLeaf(const RunInfo& info, uint32_t qSlot)
    {
        uint64_t queryL1BaseOffset = qSlot * (L1_Q_SIZE / sizeof(DATA_T));
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
        if (info.actMSize < info.actMSizeAlign128) {
            // Q64 still loads two physical Q64 rails. Rows beyond actual Q
            // must be zero rather than leftover data from the preceding query.
            CraTailZeroL1(qL1Tensor[queryL1BaseOffset], L1_Q_SIZE);
        }
#endif
        uint32_t dstStride = (info.actMSizeAlign128 + 31) >> 5 << 5;
        // dSize是QUANT_T的元素数, 先转换为字节数, 再转成DATA_T的元素数
        FaL1Tensor<DATA_T, L1Format::NZ> l1Tensor{.tensor = qL1Tensor[queryL1BaseOffset], .rowCount = dstStride};

        GmCoord gmCoord{.bIdx = info.bIdx,
                        .n2Idx = info.n2Idx,
                        .gS1Idx = info.gS1Idx,
                        .dIdx = 0,
                        .gS1DealSize = info.actMSize,
                        .dDealSize = headDimInt8};
        copyQueryGmToL1(l1Tensor, queryGm, gmCoord);
    }

    __aicore__ inline void TileReadyCopyQScaleLeaf(const RunInfo& info, uint32_t qSlot)
    {
        uint32_t offset = qSlot * (L1_Q_DESCALE_SIZE / sizeof(SCALE_T));
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
        if (info.actMSize < info.actMSizeAlign128) {
            // E8M0 code0 is finite. Zero Q data with this scale remains zero.
            CraTailZeroL1(qDescaleL1Tensor[offset].template ReinterpretCast<DATA_T>(), L1_Q_DESCALE_SIZE);
        }
#endif
        uint32_t dstStride = (info.actMSizeAlign128 + 31) >> 5 << 5;
        uint32_t dDealSize = constInfo.dSize / MXFP_GROUP_SIZE;
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = qDescaleL1Tensor[offset], .rowCount = dstStride};

        GmCoord gmCoord{.bIdx = info.bIdx,
                        .n2Idx = info.n2Idx,
                        .gS1Idx = info.gS1Idx,
                        .dIdx = 0,
                        .gS1DealSize = info.actMSize,
                        .dDealSize = dDealSize};
        copyQueryScaleGmToL1(l1Tensor, queryScaleGm, gmCoord);
    }

    __aicore__ inline void TileReadyCopyKLeaf(const RunInfo& info, uint32_t kSlot)
    {
        uint64_t l1BaseOffset = kSlot * (L1_KV_SIZE / sizeof(DATA_T));
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
        if (info.actSingleLoopS2Size < info.actSingleLoopS2SizeAlign) {
            // Physical QK remains K256; the GM copy below reads only real K.
            CraTailZeroL1(kvL1Tensor[l1BaseOffset], L1_KV_SIZE);
        }
#endif
        uint32_t dstStride = info.actSingleLoopS2SizeAlign;
        FaL1Tensor<DATA_T, L1Format::NZ> l1Tensor{.tensor = kvL1Tensor[l1BaseOffset], .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2Size,
                          .dDealSize = headDimInt8};
        copyKvGmToL1(l1Tensor, keyGm, gmCoord);
    }

    __aicore__ inline void TileReadyCopyKScaleLeaf(const RunInfo& info, uint32_t kSlot)
    {
        uint32_t offset = kSlot * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
        if (info.actSingleLoopS2Size < info.actSingleLoopS2SizeAlign) {
            CraTailZeroL1(kvDescaleL1Tensor[offset].template ReinterpretCast<DATA_T>(), L1_KV_DESCALE_SIZE);
        }
#endif
        uint32_t dstStride = info.actSingleLoopS2SizeAlign;
        uint32_t dDealSize = constInfo.dSize / MXFP_GROUP_SIZE;
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = kvDescaleL1Tensor[offset], .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2Size,
                          .dDealSize = dDealSize};
        copyKeyScaleGmToL1(l1Tensor, keyScaleGm, gmCoord);
    }

    __aicore__ inline void TileReadyCopyVLeaf(const RunInfo& info, uint32_t vSlot)
    {
        uint64_t l1BaseOffset = vSlot * (L1_KV_SIZE / sizeof(DATA_T));
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
        if (info.actSingleLoopS2Size < info.actSingleLoopS2SizeAlign64) {
            // P is separately zeroed for invalid K. Also keep padded V finite
            // so its physical K256 load never consumes stale/NaN tail values.
            CraTailZeroL1(kvL1Tensor[l1BaseOffset], L1_KV_SIZE);
        }
#endif
        uint32_t dstStride = info.actSingleLoopS2SizeAlign64;
        FaL1Tensor<DATA_T, L1Format::NZ> l1Tensor{.tensor = kvL1Tensor[l1BaseOffset], .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2Size,
                          .dDealSize = headDimInt8};
        copyKvGmToL1(l1Tensor, valueGm, gmCoord);
    }

    __aicore__ inline void TileReadyCopyVScaleLeaf(const RunInfo& info, uint32_t vSlot)
    {
        uint32_t offset = vSlot * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
        if (info.actSingleLoopS2Size < info.actSingleLoopS2SizeAlign64) {
            CraTailZeroL1(kvDescaleL1Tensor[offset].template ReinterpretCast<DATA_T>(), L1_KV_DESCALE_SIZE);
        }
#endif
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = kvDescaleL1Tensor[offset],
                                                   .rowCount = info.actSingleLoopS2SizeAlign64 / 64};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx / 64,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2SizeAlign64 / 64,
                          .dDealSize = 2 * constInfo.dSize};

#if CRA_GENERIC_TAIL_FALLBACK_ENABLE
        // V scales are grouped by64 K positions. Keep the destination's
        // physical group stride, but never read groups beyond real KV length.
        gmCoord.s2DealSize = (info.actSingleLoopS2Size + 63U) / 64U;
#endif
        copyValueScaleGmToL1(l1Tensor, valueScaleGm, gmCoord);
    }

    __aicore__ inline void TileReadyLoadQLeaf(const RunInfo& info, uint32_t qSlot, uint32_t qkSlot)
    {
        constexpr bool OrientQK = true;
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = ((info.actMSizeAlign128 + 31) >> 5 << 5) / 16;
        loadData2DParamsA.kStep = constInfo.dSize / GetBlockElemCnt<QUANT_T>();
        loadData2DParamsA.srcStride = loadData2DParamsA.mStep;
        loadData2DParamsA.dstStride = loadData2DParamsA.mStep;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMxParamsA;
        loadData2DMxParamsA.xStartPosition = 0;
        loadData2DMxParamsA.yStartPosition = 0;
        loadData2DMxParamsA.xStep = ((info.actMSizeAlign128 + 31) >> 5 << 5) / 16; // 128 为 M 轴
        loadData2DMxParamsA.yStep = loadData2DParamsA.kStep;
        loadData2DMxParamsA.srcStride = loadData2DMxParamsA.yStep;
        loadData2DMxParamsA.dstStride = loadData2DMxParamsA.yStep;

        uint32_t qkL0Offset = qkSlot * (CRA_QK_LAYOUT_VALUE(8192U, QK_L0B_SIZE) / sizeof(DATA_T));
        uint32_t qL1Offset = qSlot * (L1_Q_SIZE / sizeof(DATA_T));
        uint32_t qScaleL1Offset = qSlot * (L1_Q_DESCALE_SIZE / sizeof(SCALE_T));
#if CRA_QK_ORIENTATION_ENABLE
        if constexpr (OrientQK) {
            LoadData(qkL0ATensor[qkL0Offset].ReinterpretCast<QUANT_T>(),
                     qL1Tensor[qL1Offset].ReinterpretCast<QUANT_T>(), qDescaleL1Tensor[qScaleL1Offset],
                     loadData2DParamsA, loadData2DMxParamsA);
        } else
#endif
        {
            LoadData(qkL0BTensor[qkL0Offset].ReinterpretCast<QUANT_T>(),
                     qL1Tensor[qL1Offset].ReinterpretCast<QUANT_T>(), qDescaleL1Tensor[qScaleL1Offset],
                     loadData2DParamsA, loadData2DMxParamsA);
        }
    }

    __aicore__ inline void TileReadyLoadKLeaf(const RunInfo& info, uint32_t subLoop, uint32_t actS2SizeAlign,
                                              uint32_t kSlot, uint32_t qkSlot)
    {
        constexpr bool OrientQK = true;
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = subLoop * (QK_L0_S2_SPLIT_SIZE / 16);
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = actS2SizeAlign / 16;
        loadData2DParamsA.kStep = constInfo.dSize / GetBlockElemCnt<QUANT_T>();
        loadData2DParamsA.srcStride = info.actSingleLoopS2SizeAlign / 16;
        loadData2DParamsA.dstStride = actS2SizeAlign / 16;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMxParamsA;
        loadData2DMxParamsA.xStartPosition = subLoop * (QK_L0_S2_SPLIT_SIZE / 16);
        loadData2DMxParamsA.yStartPosition = 0;
        loadData2DMxParamsA.xStep = actS2SizeAlign / 16;
        loadData2DMxParamsA.yStep = loadData2DParamsA.kStep;
        loadData2DMxParamsA.srcStride = loadData2DMxParamsA.yStep;
        loadData2DMxParamsA.dstStride = loadData2DMxParamsA.yStep;

        uint32_t qkL0Offset = qkSlot * (CRA_QK_LAYOUT_VALUE(16384U, QK_L0A_SIZE) / sizeof(DATA_T));
        uint32_t kvL1Offset = kSlot * (L1_KV_SIZE / sizeof(DATA_T));
        uint32_t kvScaleL1Offset = kSlot * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
#if CRA_QK_ORIENTATION_ENABLE
        if constexpr (OrientQK) {
            LoadData(qkL0BTensor[qkL0Offset].ReinterpretCast<QUANT_T>(),
                     kvL1Tensor[kvL1Offset].ReinterpretCast<QUANT_T>(), kvDescaleL1Tensor[kvScaleL1Offset],
                     loadData2DParamsA, loadData2DMxParamsA);
        } else
#endif
        {
            LoadData(qkL0ATensor[qkL0Offset].ReinterpretCast<QUANT_T>(),
                     kvL1Tensor[kvL1Offset].ReinterpretCast<QUANT_T>(), kvDescaleL1Tensor[kvScaleL1Offset],
                     loadData2DParamsA, loadData2DMxParamsA);
        }
    }

    __aicore__ inline void TileReadyLoadPLeaf(const RunInfo& info, uint32_t pSlot, uint32_t pvSlot)
    {
        constexpr bool OrientQK = true;
        LoadData2DParamsV2 loadData2DParamsB;
        loadData2DParamsB.mStartPosition = 0;
        loadData2DParamsB.kStartPosition = 0;
        loadData2DParamsB.mStep = (info.actSingleLoopS2SizeAlign64 + 15) / 16;
        loadData2DParamsB.kStep = info.actMSizeAlign128 / GetBlockElemCnt<QUANT_T>();

        loadData2DParamsB.srcStride = loadData2DParamsB.mStep;
        loadData2DParamsB.dstStride =
            AttentionCommon::Align((uint32_t)info.actMSizeAlign128, (uint32_t)GetBlockElemCnt<QUANT_T>()) / 16;
        loadData2DParamsB.ifTranspose = true;

        LoadData2DMxParams load2DMxParamsB;
        load2DMxParamsB.xStartPosition = 0;
        load2DMxParamsB.yStartPosition = 0;
        load2DMxParamsB.xStep = info.actMSizeAlign128 / 16;
        load2DMxParamsB.yStep = (info.actSingleLoopS2SizeAlign64 + 63) / 64;
        load2DMxParamsB.srcStride =
            5; // S2BaseSIze=256，5由s2BaseSize / 64 + 1得到，1为解UB Bank冲突预留的一个Block，一次全拷过来
        load2DMxParamsB.dstStride = load2DMxParamsB.yStep;

        uint32_t pvL0BOffset = pvSlot * (CRA_QK_LAYOUT_VALUE(16384U, PV_L0B_SIZE) / sizeof(DATA_T));
        uint32_t pL1Offset = pSlot * (L1_P_SIZE / sizeof(DATA_T));
        uint32_t pScaleL1Offset = pSlot * (L1_P_DESCALE_SIZE / sizeof(SCALE_T));

        LoadData(pvL0BTensor[pvL0BOffset].ReinterpretCast<QUANT_T>(), pL1Tensor[pL1Offset].ReinterpretCast<QUANT_T>(),
                 pDescaleL1Tensor[pScaleL1Offset], loadData2DParamsB, load2DMxParamsB);
    }

#if CRA_KV_QUARTER_STREAM_ENABLE
    __aicore__ inline void TileReadyLoadPQuarterLeaf(const RunInfo& info, uint32_t pSlot, uint32_t pvSlot,
                                                     uint32_t group)
    {
        // Data-only transpose: one K64 piece, retaining the full Q128 layout.
        LoadData2DParamsV2 loadData2DParamsB;
        loadData2DParamsB.mStartPosition = 4U * group;
        loadData2DParamsB.kStartPosition = 0;
        loadData2DParamsB.mStep = 4;
        loadData2DParamsB.kStep = 2;
        loadData2DParamsB.srcStride = 16;
        loadData2DParamsB.dstStride = 8;
        loadData2DParamsB.ifTranspose = true;

        const uint32_t pvL0BOffset = pvSlot * (16384U / sizeof(DATA_T));
        const uint32_t pL1Offset = pSlot * (L1_P_SIZE / sizeof(DATA_T));
        const uint32_t pScaleL1Offset = pSlot * (L1_P_DESCALE_SIZE / sizeof(SCALE_T));
        LoadData(pvL0BTensor[pvL0BOffset + group * (4096U / sizeof(DATA_T))].ReinterpretCast<QUANT_T>(),
                 pL1Tensor[pL1Offset].ReinterpretCast<QUANT_T>(), loadData2DParamsB);

        // Combined LoadData would derive MX from this piece's data pointer,
        // producing +256g rather than +32g. Address the MX matrix separately.
        const uint64_t mxBase = (uint64_t)pvL0BTensor[pvL0BOffset].GetPhyAddr() / 16U;
        asc_copy_l12l0b_mx(mxBase + group * 32U, (__cbuf__ fp8_e8m0_t*)pDescaleL1Tensor[pScaleL1Offset].GetPhyAddr(), 0,
                           group, 8, 1, 5, 4);
    }
#endif

    __aicore__ inline void TileReadyLoadVLeaf(const RunInfo& info, uint32_t vSlot, uint32_t pvSlot)
    {
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = info.actSingleLoopS2SizeAlign64 / 16;
        loadData2DParamsA.kStep = constInfo.dSize / GetBlockElemCnt<QUANT_T>();

        loadData2DParamsA.srcStride = info.actSingleLoopS2SizeAlign64 / 16;
        loadData2DParamsA.dstStride = (constInfo.dSize + 15) / 16 + 1;
        loadData2DParamsA.ifTranspose = true;

        LoadData2DMxParams load2DMxParamsA;
        load2DMxParamsA.xStartPosition = 0;
        load2DMxParamsA.yStartPosition = 0;
        load2DMxParamsA.xStep = (constInfo.dSize + 15) / 16;
        load2DMxParamsA.yStep =
            (info.actSingleLoopS2SizeAlign64 + GetBlockElemCnt<QUANT_T>() - 1) /
            GetBlockElemCnt<QUANT_T>(); // 2Byte分形的行数，64个V在S2方向上的元素一组对应一个2Byte分形
        load2DMxParamsA.srcStride = load2DMxParamsA.yStep;
        load2DMxParamsA.dstStride = load2DMxParamsA.yStep;

        uint32_t pvL0AOffset = pvSlot * (PV_L0A_SIZE / sizeof(DATA_T));
        uint32_t kvL1Offset = vSlot * (L1_KV_SIZE / sizeof(DATA_T));
        uint32_t vScaleL1Offset = vSlot * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        LoadData(pvL0ATensor[pvL0AOffset].ReinterpretCast<QUANT_T>(), kvL1Tensor[kvL1Offset].ReinterpretCast<QUANT_T>(),
                 kvDescaleL1Tensor[vScaleL1Offset], loadData2DParamsA, load2DMxParamsA);
    }

    __aicore__ inline void TileReadyMatmulQKLeaf(const RunInfo& info, uint32_t actS2Size, uint32_t qkSlot)
    {
        constexpr bool OrientQK = true;
        MmadParams mmadParams;
        mmadParams.unitFlag = 3; // single complete QK producer, per 512B ownership
        mmadParams.m = CRA_QK_LAYOUT_VALUE(info.actMSizeAlign128, actS2Size);
        mmadParams.n = CRA_QK_LAYOUT_VALUE(actS2Size, info.actMSizeAlign128);
        mmadParams.k = constInfo.dSize;
        mmadParams.cmatrixInitVal = true;
        mmadParams.cmatrixSource = false;
        mmadParams.disableGemv = true;
        uint32_t qkL0AOffset = qkSlot * (CRA_QK_LAYOUT_VALUE(8192U, QK_L0A_SIZE) / sizeof(DATA_T));
        uint32_t qkL0BOffset = qkSlot * (CRA_QK_LAYOUT_VALUE(16384U, QK_L0B_SIZE) / sizeof(DATA_T));
        uint32_t qkL0COffset = 0U * (QK_L0C_SIZE / sizeof(COMPUTE_T));
        Mmad(qkL0CTensor[qkL0COffset], qkL0ATensor[qkL0AOffset].ReinterpretCast<QUANT_T>(),
             qkL0BTensor[qkL0BOffset].ReinterpretCast<QUANT_T>(), mmadParams);
    }

    __aicore__ inline void TileReadyMatmulPVLeaf(const RunInfo& info, uint32_t pvSlot)
    {
        constexpr bool OrientQK = true;
        MmadParams mmadParams;
        mmadParams.m = constInfo.dSize + 16;
        mmadParams.n = info.actMSizeAlign128;
        mmadParams.k = info.actSingleLoopS2SizeAlign64;
        // O and the extra ones row (L) share one persistent L0C matrix.
        // A new Q tile overwrites it; group size only controls P-scale readiness.
        mmadParams.cmatrixInitVal = info.isFirstS2Loop;
        mmadParams.cmatrixSource = false;
        mmadParams.disableGemv = true;
        uint32_t pvL0AOffset = pvSlot * (PV_L0A_SIZE / sizeof(DATA_T));
        uint32_t pvL0BOffset = pvSlot * (CRA_QK_LAYOUT_VALUE(16384U, PV_L0B_SIZE) / sizeof(DATA_T));
        uint32_t pvL0COffset = 0U * (PV_L0C_SIZE / sizeof(COMPUTE_T));
        Mmad(pvL0CTensor[pvL0COffset], pvL0ATensor[pvL0AOffset].ReinterpretCast<QUANT_T>(),
             pvL0BTensor[pvL0BOffset].ReinterpretCast<QUANT_T>(), mmadParams);
    }

    __aicore__ inline void TileReadyFixpipeQKLeaf(const RunInfo& info, uint32_t subLoop)
    {
        // Eligible invocation: every actual S tile is256 and QAlign128 is128.
        const uint32_t qkL0COffset = 0U * (QK_L0C_SIZE / sizeof(COMPUTE_T));
        const uint32_t ubOffset = subLoop * QK_L0_S2_SPLIT_SIZE * 256;
        SetFixpipeNz2ndFlag(1, 0, 0); // dnNum1, no inter-matrix strides
        PipeBarrier<PIPE_FIX>();
        asc_copy_l0c2ub(
            (__ubuf__ half*)mm1ResUB[info.loop / 2 % 2 * 128 + ubOffset].GetPhyAddr(),
            (__cc__ COMPUTE_T*)qkL0CTensor[qkL0COffset].GetPhyAddr(), 256, 128, 256, 128, 0, info.loop % 2, 0, 3,
#if CRA_FIXPIPE_AFFINE_ENABLE
            static_cast<uint64_t>(CRA_FIXPIPE_SCALE_VECTOR_ENABLE ? QuantMode_t::F322F16 : QuantMode_t::QF322F16_PRE),
#else
            static_cast<uint64_t>(QuantMode_t::F322F16),
#endif
            0, false, false, static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, 0, false, false, false, true);
    }

#if CRA_KV_HALF_PARALLEL_ENABLE
    __aicore__ inline void TileReadyFixpipeHalfQKLeaf(const RunInfo& info, uint32_t producer)
    {
        // NZ2DN: eight N16 blocks per half, each 16 * srcStride floats.
        // UnitFlag 3 retires each disjoint half exactly once (official split-N case).
        const uint32_t qkL0COffset = producer * 8U * 16U * 128U;
        const uint32_t ubOffset = (info.curS2LoopIdx % 2U) * 128U;
        SetFixpipeNz2ndFlag(1, 0, 0);
        PipeBarrier<PIPE_FIX>();
        asc_copy_l0c2ub(
            (__ubuf__ half*)mm1ResUB[ubOffset].GetPhyAddr(), (__cc__ COMPUTE_T*)qkL0CTensor[qkL0COffset].GetPhyAddr(),
            128, 128, 256, 128, 0, producer, 0, 3,
            static_cast<uint64_t>(CRA_FIXPIPE_SCALE_VECTOR_ENABLE ? QuantMode_t::F322F16 : QuantMode_t::QF322F16_PRE),
            0, false, false, static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, 0, false, false, false, true);
    }
#endif

#if CRA_KV_QUARTER_STREAM_ENABLE
    __aicore__ inline void TileReadyFixpipeQuarterQKLeaf(const RunInfo& info, uint32_t producer, uint32_t quarter)
    {
        // Four N16 blocks per disjoint KV64 piece; retire every piece with UF3.
        const uint32_t group = 2U * producer + quarter;
        const uint32_t qkL0COffset = group * 4U * 16U * 128U;
        const uint32_t ubOffset = quarter * 128U;
        SetFixpipeNz2ndFlag(1, 0, 0);
        PipeBarrier<PIPE_FIX>();
        asc_copy_l0c2ub(
            (__ubuf__ half*)mm1ResUB[ubOffset].GetPhyAddr(), (__cc__ COMPUTE_T*)qkL0CTensor[qkL0COffset].GetPhyAddr(),
            64, 128, 256, 128, 0, producer, 0, 3,
            static_cast<uint64_t>(CRA_FIXPIPE_SCALE_VECTOR_ENABLE ? QuantMode_t::F322F16 : QuantMode_t::QF322F16_PRE),
            0, false, false, static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, 0, false, false, false, true);
    }
#endif

    __aicore__ inline void TileReadyFixpipePVLeaf(const RunInfo& info)
    {
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixpipeParams;
        // L0C上的bmm1结果矩阵N方向的size大小, 使能NZ2ND, nSize*sizeof(T) 必须是32B的倍数
        fixpipeParams.nSize = (info.actMSizeAlign128 + 7) >> 3 << 3;
        // 有效数据不足16行，只需输出部分行即可
        fixpipeParams.mSize = constInfo.dSize + 1;
        // L0C上matmul结果相邻连续数据片断间隔（前面一个数据块的头与后面数据块的头的间隔），单位为16 *sizeof(T)
        // 源NZ矩阵中相邻Z排布的起始地址偏移
        fixpipeParams.srcStride = constInfo.dSize + 16;
        fixpipeParams.dstStride = 64; // mmResUb上两行之间的间隔，单位：element
        fixpipeParams.quantPre = QuantMode_t::NoQuant;
        fixpipeParams.dualDstCtl = 2; // 双目标模式，按N维度拆分

        uint32_t pvL0COffset = 0U * (PV_L0C_SIZE / sizeof(COMPUTE_T));
        Fixpipe<COMPUTE_T, COMPUTE_T, CFG_ROW_MAJOR_UB>(mm2ResUB, pvL0CTensor[pvL0COffset], fixpipeParams);
    }
#endif

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void AllocEventID()
    {
#if CRA_QROW64_KS_WINDOW_ENABLE
        if constexpr (OrientQK) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        }
#endif
#if CRA_QROW64_V20_ENABLE
        if constexpr (OrientQK) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
#endif
#if CRA_DENSE64_C0_RING_RAIL_ENABLE
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
#endif
        SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0);
        SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT1);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT1);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT2);
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT3);

        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0);
        SetFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT1);
#if CRA_QK_ORIENTATION_ENABLE && CRA_PV_L0AB_ALIAS_ENABLE
        if constexpr (OrientQK) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID4);
        }
#endif
#if !CRA_PV_L0AB_ALIAS_ENABLE
        SetFlag<HardEvent::M_MTE1>(CRA_QK_LAYOUT_VALUE(EVENT_ID4, PV_L0AB_EVENT0));
#endif
        SetFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT1);

        SetFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void FreeEventID()
    {
#if CRA_QROW64_KS_WINDOW_ENABLE
        if constexpr (OrientQK) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        }
#endif
#if CRA_QROW64_V20_ENABLE
        if constexpr (OrientQK) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        }
#endif
#if CRA_DENSE64_C0_RING_RAIL_ENABLE
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
#endif
        WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT1);
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT1);
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT2);
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT3);

        WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT0);
        WaitFlag<HardEvent::M_MTE1>(QK_L0AB_EVENT1);
#if CRA_QK_ORIENTATION_ENABLE && CRA_PV_L0AB_ALIAS_ENABLE
        if constexpr (OrientQK) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID4);
        }
#endif
#if !CRA_PV_L0AB_ALIAS_ENABLE
        WaitFlag<HardEvent::M_MTE1>(CRA_QK_LAYOUT_VALUE(EVENT_ID4, PV_L0AB_EVENT0));
#endif
        WaitFlag<HardEvent::M_MTE1>(PV_L0AB_EVENT1);

        WaitFlag<HardEvent::FIX_M>(PV_L0C_EVENT0);
        SetFlag<HardEvent::FIX_M>(QK_L0C_EVENT0);
        WaitFlag<HardEvent::FIX_M>(QK_L0C_EVENT0);
    }

    __aicore__ inline void InitQBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize, uint32_t qSeqSize,
                                       uint32_t headDim, const SeqLensTool<LAYOUT_Q, SEQLEN_T>& qSeqLensTool,
                                       FaGmTensor<DATA_T, Q_FORMAT, SEQLEN_T, Q_IS_TND>& qGmTensor, __gm__ uint8_t* gm)
    {
        qGmTensor.gmTensor.SetGlobalBuffer((__gm__ DATA_T*)gm);
        if constexpr (GmLayoutParams<Q_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_BNGSD) {
            qGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim, qSeqLensTool.seqUsedParser);
        } else if constexpr (GmLayoutParams<Q_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_TND) {
            qGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, qSeqLensTool.cuSeqLensParser);
        }
    }

    __aicore__ inline void InitQScaleBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize, uint32_t qSeqSize,
                                            uint32_t headDim, const SeqLensTool<LAYOUT_Q, SEQLEN_T>& qSeqLensTool,
                                            FaGmTensor<SCALE_T, Q_SCALE_FORMAT, SEQLEN_T, Q_IS_TND>& qScaleGmTensor,
                                            __gm__ uint8_t* gm)
    {
        qScaleGmTensor.gmTensor.SetGlobalBuffer((__gm__ SCALE_T*)gm);
        if constexpr (GmLayoutParams<Q_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_BNGSD) {
            qScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim,
                                                 qSeqLensTool.seqUsedParser);
        } else if constexpr (GmLayoutParams<Q_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_TND) {
            qScaleGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, qSeqLensTool.cuSeqLensParser);
        } else if constexpr (GmLayoutParams<Q_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_NBSGD2) {
            qScaleGmTensor.offsetCalculator.Init(n2Size, batchSize, gSize, qSeqSize, headDim,
                                                 qSeqLensTool.seqUsedParser);
        }
    }

    __aicore__ inline void InitKVBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                        uint32_t kvCacheBlockSize, uint32_t headDim,
                                        const SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool,
                                        FaGmTensor<DATA_T, KV_FORMAT, SEQLEN_T, KV_IS_TND>& kvGmTensor,
                                        __gm__ uint8_t* gm)
    {
        kvGmTensor.gmTensor.SetGlobalBuffer((__gm__ DATA_T*)gm);
        if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            kvGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm,
                                             constInfo.maxBlockNumPerBatch);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_BNSD) {
            kvGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim, kvSeqLensTool.seqUsedParser);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_TND) {
            kvGmTensor.offsetCalculator.Init(n2Size, headDim, kvSeqLensTool.cuSeqLensParser);
        }
    }

    __aicore__ inline void InitKScaleBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                            uint32_t kvCacheBlockSize, uint32_t headDim,
                                            const SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool,
                                            FaGmTensor<SCALE_T, K_SCALE_FORMAT, SEQLEN_T, KV_IS_TND>& kScaleGmTensor,
                                            __gm__ uint8_t* gm)
    {
        kScaleGmTensor.gmTensor.SetGlobalBuffer((__gm__ SCALE_T*)gm);
        if constexpr (GmLayoutParams<K_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            kScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm,
                                                 constInfo.maxBlockNumPerBatch);
        } else if constexpr (GmLayoutParams<K_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_BNSD) {
            kScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim, kvSeqLensTool.seqUsedParser);
        } else if constexpr (GmLayoutParams<K_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_TND) {
            kScaleGmTensor.offsetCalculator.Init(n2Size, headDim, kvSeqLensTool.cuSeqLensParser);
        }
    }

    __aicore__ inline void InitVScaleBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                            uint32_t kvCacheBlockSize, uint32_t headDim,
                                            const SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool,
                                            FaGmTensor<SCALE_T, V_SCALE_FORMAT, SEQLEN_T, KV_IS_TND>& vScaleGmTensor,
                                            __gm__ uint8_t* gm)
    {
        vScaleGmTensor.gmTensor.SetGlobalBuffer((__gm__ SCALE_T*)gm);
        if constexpr (GmLayoutParams<V_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            vScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm,
                                                 constInfo.maxBlockNumPerBatch);
        } else if constexpr (GmLayoutParams<V_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_BNSD) {
            vScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim, kvSeqLensTool.seqUsedParser);
        } else if constexpr (GmLayoutParams<V_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_TND) {
            vScaleGmTensor.offsetCalculator.Init(n2Size, headDim, kvSeqLensTool.cuSeqLensParser);
        }
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void InitL0BufferForReduceSum()
    {
        uint32_t tmpBufId = (kvBufId + 3) % 4;
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + tmpBufId);

        InitConstValueParams<uint16_t> vL1InitParams(1, static_cast<uint16_t>(PV_L0A_SIZE / 32), 0, 0x6666);
        uint32_t l1BaseOffset = tmpBufId * (L1_KV_SIZE / sizeof(DATA_T));
        Fill(kvL1Tensor[l1BaseOffset].template ReinterpretCast<uint16_t>(), vL1InitParams);

        PipeBarrier<PIPE_MTE2>();

        InitConstValueParams<uint16_t> vScaleL1InitParams(1, static_cast<uint16_t>(V_SCALE_L0A_SIZE / 32), 0, 0x7d7d);
        uint32_t vScaleL1Offset = tmpBufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        Fill(kvDescaleL1Tensor[vScaleL1Offset].template ReinterpretCast<uint16_t>(), vScaleL1InitParams);

        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + tmpBufId);
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + tmpBufId);

        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = (128 + 16) / 16;
        loadData2DParamsA.kStep = 256 / 64;
        loadData2DParamsA.srcStride = loadData2DParamsA.mStep;
        loadData2DParamsA.dstStride = loadData2DParamsA.mStep;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMXParamsA;
        loadData2DMXParamsA.xStartPosition = 0;
        loadData2DMXParamsA.yStartPosition = 0;
        loadData2DMXParamsA.xStep = (128 + 16) / 16;
        loadData2DMXParamsA.yStep = 256 / 64;
        loadData2DMXParamsA.srcStride = loadData2DMXParamsA.yStep;
        loadData2DMXParamsA.dstStride = loadData2DMXParamsA.yStep;

#if CRA_PV_L0AB_ALIAS_ENABLE
        const uint32_t pvL0abEvent = pvL0abBufId == 0 ? CRA_QK_LAYOUT_VALUE(EVENT_ID4, PV_L0AB_EVENT0) : PV_L0AB_EVENT1;
        WaitFlag<HardEvent::M_MTE1>(pvL0abEvent);
#else
        WaitFlag<HardEvent::M_MTE1>(CRA_QK_LAYOUT_VALUE(EVENT_ID4, PV_L0AB_EVENT0) + pvL0abBufId);
#endif
        uint32_t pvL0AOffset = pvL0abBufId * (PV_L0A_SIZE / sizeof(DATA_T));
        LoadData(pvL0ATensor[pvL0AOffset].ReinterpretCast<QUANT_T>(),
                 kvL1Tensor[l1BaseOffset].ReinterpretCast<QUANT_T>(), kvDescaleL1Tensor[vScaleL1Offset],
                 loadData2DParamsA, loadData2DMXParamsA);
#if CRA_PV_L0AB_ALIAS_ENABLE
        // Return the shared credit only after the helper's full A/MX load.
        SetFlag<HardEvent::MTE1_M>(pvL0abEvent);
        WaitFlag<HardEvent::MTE1_M>(pvL0abEvent);
        SetFlag<HardEvent::M_MTE1>(pvL0abEvent);
#else
#if CRA_KV_OVERLAP_ENABLE
        // Return the single-bank credit only after this MTE1 initialization.
        SetFlag<HardEvent::MTE1_M>(CRA_QK_LAYOUT_VALUE(EVENT_ID4, PV_L0AB_EVENT0) + pvL0abBufId);
        WaitFlag<HardEvent::MTE1_M>(CRA_QK_LAYOUT_VALUE(EVENT_ID4, PV_L0AB_EVENT0) + pvL0abBufId);
#endif
        SetFlag<HardEvent::M_MTE1>(CRA_QK_LAYOUT_VALUE(EVENT_ID4, PV_L0AB_EVENT0) + pvL0abBufId);
#endif
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + tmpBufId);
        tmpBufId = (tmpBufId + 1) % L1_KV_BUFCNT;
    }

    __aicore__ inline void CopyQGmToL1(const RunInfo& info)
    {
        uint64_t queryL1BaseOffset = qBufId * (L1_Q_SIZE / sizeof(DATA_T));
        uint32_t dstStride = (info.actMSizeAlign128 + 31) >> 5 << 5;
        // dSize是QUANT_T的元素数, 先转换为字节数, 再转成DATA_T的元素数
        FaL1Tensor<DATA_T, L1Format::NZ> l1Tensor{.tensor = qL1Tensor[queryL1BaseOffset], .rowCount = dstStride};

        GmCoord gmCoord{.bIdx = info.bIdx,
                        .n2Idx = info.n2Idx,
                        .gS1Idx = info.gS1Idx,
                        .dIdx = 0,
                        .gS1DealSize = info.actMSize,
                        .dDealSize = headDimInt8};
        copyQueryGmToL1(l1Tensor, queryGm, gmCoord);
    }

    __aicore__ inline void CopyKGmToL1(const RunInfo& info)
    {
        uint64_t l1BaseOffset = kvBufId * (L1_KV_SIZE / sizeof(DATA_T));
        uint32_t dstStride = info.actSingleLoopS2SizeAlign;
        FaL1Tensor<DATA_T, L1Format::NZ> l1Tensor{.tensor = kvL1Tensor[l1BaseOffset], .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2Size,
                          .dDealSize = headDimInt8};
        copyKvGmToL1(l1Tensor, keyGm, gmCoord);
    }

    __aicore__ inline void CopyVGmToL1(const RunInfo& info)
    {
        uint64_t l1BaseOffset = kvBufId * (L1_KV_SIZE / sizeof(DATA_T));
        uint32_t dstStride = info.actSingleLoopS2SizeAlign64;
        FaL1Tensor<DATA_T, L1Format::NZ> l1Tensor{.tensor = kvL1Tensor[l1BaseOffset], .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2Size,
                          .dDealSize = headDimInt8};
        copyKvGmToL1(l1Tensor, valueGm, gmCoord);
    }

#if CRA_TILE_STREAM_ENABLE && CRA_QK_ORIENTATION_ENABLE
#if CRA_NEXT_K_STAGE_ENABLE
    __aicore__ inline void CopyNextKGmToL1(const RunInfo& info, uint32_t slot)
    {
        uint64_t l1BaseOffset = slot * (L1_KV_SIZE / sizeof(DATA_T));
        uint32_t dstStride = info.actSingleLoopS2SizeAlign;
        FaL1Tensor<DATA_T, L1Format::NZ> l1Tensor{.tensor = kvL1Tensor[l1BaseOffset], .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2Size,
                          .dDealSize = headDimInt8};
        copyKvGmToL1(l1Tensor, keyGm, gmCoord);
    }

    __aicore__ inline void CopyNextKScaleGmToL1(const RunInfo& info, uint32_t slot)
    {
        uint32_t offset = slot * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        uint32_t dstStride = info.actSingleLoopS2SizeAlign;
        uint32_t dDealSize = constInfo.dSize / MXFP_GROUP_SIZE;
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = kvDescaleL1Tensor[offset], .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2Size,
                          .dDealSize = dDealSize};
        copyKeyScaleGmToL1(l1Tensor, keyScaleGm, gmCoord);
    }
#endif

    // Same GM coordinates and layouts as the ordinary V copies. The explicit
    // destination is C+1 while the consumer cursor still identifies K at C.
    __aicore__ inline void CopyPreparedVGmToL1(const RunInfo& info, uint32_t vSlot)
    {
        uint64_t l1BaseOffset = vSlot * (L1_KV_SIZE / sizeof(DATA_T));
        uint32_t dstStride = info.actSingleLoopS2SizeAlign64;
        FaL1Tensor<DATA_T, L1Format::NZ> l1Tensor{.tensor = kvL1Tensor[l1BaseOffset], .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2Size,
                          .dDealSize = headDimInt8};
        copyKvGmToL1(l1Tensor, valueGm, gmCoord);
    }

    __aicore__ inline void CopyPreparedVScaleGmToL1(const RunInfo& info, uint32_t vSlot)
    {
        uint32_t offset = vSlot * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = kvDescaleL1Tensor[offset],
                                                   .rowCount = info.actSingleLoopS2SizeAlign64 / 64};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx / 64,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2SizeAlign64 / 64,
                          .dDealSize = 2 * constInfo.dSize};

        copyValueScaleGmToL1(l1Tensor, valueScaleGm, gmCoord);
    }
#endif

    // copy query scale with full s1g
    __aicore__ inline void CopyQScaleGmToL1(const RunInfo& info)
    {
        uint32_t offset = qBufId * (L1_Q_DESCALE_SIZE / sizeof(SCALE_T));
        uint32_t dstStride = (info.actMSizeAlign128 + 31) >> 5 << 5;
        uint32_t dDealSize = constInfo.dSize / MXFP_GROUP_SIZE;
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = qDescaleL1Tensor[offset], .rowCount = dstStride};

        GmCoord gmCoord{.bIdx = info.bIdx,
                        .n2Idx = info.n2Idx,
                        .gS1Idx = info.gS1Idx,
                        .dIdx = 0,
                        .gS1DealSize = info.actMSize,
                        .dDealSize = dDealSize};
        copyQueryScaleGmToL1(l1Tensor, queryScaleGm, gmCoord);
    }

    // copy key scale with full s2
    __aicore__ inline void CopyKScaleGmToL1(const RunInfo& info)
    {
        uint32_t offset = kvBufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        uint32_t dstStride = info.actSingleLoopS2SizeAlign;
        uint32_t dDealSize = constInfo.dSize / MXFP_GROUP_SIZE;
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = kvDescaleL1Tensor[offset], .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2Size,
                          .dDealSize = dDealSize};
        copyKeyScaleGmToL1(l1Tensor, keyScaleGm, gmCoord);
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void LoadQToL0(const RunInfo& info)
    {
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = ((info.actMSizeAlign128 + 31) >> 5 << 5) / 16;
        loadData2DParamsA.kStep = constInfo.dSize / GetBlockElemCnt<QUANT_T>();
        loadData2DParamsA.srcStride = loadData2DParamsA.mStep;
        loadData2DParamsA.dstStride = loadData2DParamsA.mStep;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMxParamsA;
        loadData2DMxParamsA.xStartPosition = 0;
        loadData2DMxParamsA.yStartPosition = 0;
        loadData2DMxParamsA.xStep = ((info.actMSizeAlign128 + 31) >> 5 << 5) / 16; // 128 为 M 轴
        loadData2DMxParamsA.yStep = loadData2DParamsA.kStep;
        loadData2DMxParamsA.srcStride = loadData2DMxParamsA.yStep;
        loadData2DMxParamsA.dstStride = loadData2DMxParamsA.yStep;

        uint32_t qkL0Offset = qkL0abBufId * (CRA_QK_LAYOUT_VALUE(8192U, QK_L0B_SIZE) / sizeof(DATA_T));
        uint32_t qL1Offset = qBufId * (L1_Q_SIZE / sizeof(DATA_T));
        uint32_t qScaleL1Offset = qBufId * (L1_Q_DESCALE_SIZE / sizeof(SCALE_T));
#if CRA_QK_ORIENTATION_ENABLE
        if constexpr (OrientQK) {
            LoadData(qkL0ATensor[qkL0Offset].ReinterpretCast<QUANT_T>(),
                     qL1Tensor[qL1Offset].ReinterpretCast<QUANT_T>(), qDescaleL1Tensor[qScaleL1Offset],
                     loadData2DParamsA, loadData2DMxParamsA);
        } else
#endif
        {
            LoadData(qkL0BTensor[qkL0Offset].ReinterpretCast<QUANT_T>(),
                     qL1Tensor[qL1Offset].ReinterpretCast<QUANT_T>(), qDescaleL1Tensor[qScaleL1Offset],
                     loadData2DParamsA, loadData2DMxParamsA);
        }
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void LoadKToL0(const RunInfo& info, uint32_t subLoop, uint32_t actS2SizeAlign)
    {
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = subLoop * (QK_L0_S2_SPLIT_SIZE / 16);
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = actS2SizeAlign / 16;
        loadData2DParamsA.kStep = constInfo.dSize / GetBlockElemCnt<QUANT_T>();
        loadData2DParamsA.srcStride = info.actSingleLoopS2SizeAlign / 16;
        loadData2DParamsA.dstStride = actS2SizeAlign / 16;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMxParamsA;
        loadData2DMxParamsA.xStartPosition = subLoop * (QK_L0_S2_SPLIT_SIZE / 16);
        loadData2DMxParamsA.yStartPosition = 0;
        loadData2DMxParamsA.xStep = actS2SizeAlign / 16;
        loadData2DMxParamsA.yStep = loadData2DParamsA.kStep;
        loadData2DMxParamsA.srcStride = loadData2DMxParamsA.yStep;
        loadData2DMxParamsA.dstStride = loadData2DMxParamsA.yStep;

        uint32_t qkL0Offset = qkL0abBufId * (CRA_QK_LAYOUT_VALUE(16384U, QK_L0A_SIZE) / sizeof(DATA_T));
        uint32_t kvL1Offset = kvBufId * (L1_KV_SIZE / sizeof(DATA_T));
        uint32_t kvScaleL1Offset = kvBufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
#if CRA_QK_ORIENTATION_ENABLE
        if constexpr (OrientQK) {
            LoadData(qkL0BTensor[qkL0Offset].ReinterpretCast<QUANT_T>(),
                     kvL1Tensor[kvL1Offset].ReinterpretCast<QUANT_T>(), kvDescaleL1Tensor[kvScaleL1Offset],
                     loadData2DParamsA, loadData2DMxParamsA);
        } else
#endif
        {
            LoadData(qkL0ATensor[qkL0Offset].ReinterpretCast<QUANT_T>(),
                     kvL1Tensor[kvL1Offset].ReinterpretCast<QUANT_T>(), kvDescaleL1Tensor[kvScaleL1Offset],
                     loadData2DParamsA, loadData2DMxParamsA);
        }
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void MatmulQK(const RunInfo& info, uint32_t actS2Size)
    {
        MmadParams mmadParams;
        mmadParams.unitFlag = 3; // single complete QK producer, per 512B ownership
        mmadParams.m = CRA_QK_LAYOUT_VALUE(info.actMSizeAlign128, actS2Size);
        mmadParams.n = CRA_QK_LAYOUT_VALUE(actS2Size, info.actMSizeAlign128);
        mmadParams.k = constInfo.dSize;
        mmadParams.cmatrixInitVal = true;
        mmadParams.cmatrixSource = false;
        mmadParams.disableGemv = true;
        uint32_t qkL0AOffset = qkL0abBufId * (CRA_QK_LAYOUT_VALUE(8192U, QK_L0A_SIZE) / sizeof(DATA_T));
        uint32_t qkL0BOffset = qkL0abBufId * (CRA_QK_LAYOUT_VALUE(16384U, QK_L0B_SIZE) / sizeof(DATA_T));
        uint32_t qkL0COffset = qkL0cBufId * (QK_L0C_SIZE / sizeof(COMPUTE_T));
        Mmad(qkL0CTensor[qkL0COffset], qkL0ATensor[qkL0AOffset].ReinterpretCast<QUANT_T>(),
             qkL0BTensor[qkL0BOffset].ReinterpretCast<QUANT_T>(), mmadParams);
    }

#if CRA_QK_ORIENTATION_ENABLE
    __aicore__ inline void FixpipeMm1Oriented(const RunInfo& info, uint32_t subLoop)
    {
        // Eligible invocation: every actual S tile is256 and QAlign128 is128.
        const uint32_t qkL0COffset = qkL0cBufId * (QK_L0C_SIZE / sizeof(COMPUTE_T));
        const uint32_t ubOffset = subLoop * QK_L0_S2_SPLIT_SIZE * 256;
        SetFixpipeNz2ndFlag(1, 0, 0); // dnNum1, no inter-matrix strides
        PipeBarrier<PIPE_FIX>();
        asc_copy_l0c2ub(
            (__ubuf__ half*)mm1ResUB[info.loop / 2 % 2 * 128 + ubOffset].GetPhyAddr(),
            (__cc__ COMPUTE_T*)qkL0CTensor[qkL0COffset].GetPhyAddr(), 256, 128, 256, 128, 0, info.loop % 2, 0, 3,
#if CRA_FIXPIPE_AFFINE_ENABLE
            static_cast<uint64_t>(CRA_FIXPIPE_SCALE_VECTOR_ENABLE ? QuantMode_t::F322F16 : QuantMode_t::QF322F16_PRE),
#else
            static_cast<uint64_t>(QuantMode_t::F322F16),
#endif
            0, false, false, static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, 0, false, false, false, true);
    }
#endif

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void FixpipeMm1(const RunInfo& info, uint32_t subLoop, uint32_t actS2Size)
    {
#if CRA_QK_ORIENTATION_ENABLE
        if constexpr (OrientQK) {
            FixpipeMm1Oriented(info, subLoop);
            return;
        }
#endif
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.unitFlag = 3; // final/only consumer releases each 512B block
        // L0C上的bmm1结果矩阵N方向的size大小, 使能NZ2ND, nSize*sizeof(T) 必须是32B的倍数
        fixpipeParams.nSize = (info.actMSizeAlign128 + 7) >> 3 << 3;
        // 有效数据不足16行，只需输出部分行即可;L0C上的bmm1结果矩阵M方向的size大小必须是偶数
        fixpipeParams.mSize = (actS2Size + 1) >> 1 << 1;
        // L0C上matmul结果相邻连续数据片断间隔（前面一个数据块的头与后面数据块的头的间隔），单位为16 *sizeof(T)
        // 源NZ矩阵中相邻Z排布的起始地址偏移
        fixpipeParams.srcStride = ((actS2Size + 15) / 16) * 16;
        fixpipeParams.dstStride = 512 / sizeof(half); // mmResUb上两行之间的间隔，单位：element
#if CRA_FIXPIPE_AFFINE_ENABLE
        fixpipeParams.quantPre = CRA_FIXPIPE_SCALE_VECTOR_ENABLE ? QuantMode_t::F322F16 : QuantMode_t::QF322F16_PRE;
#else
        fixpipeParams.quantPre = QuantMode_t::F322F16;
#endif
        fixpipeParams.dualDstCtl = 0; // 双目标模式，按M维度拆分， M / 2 * N写入每个UB，M必须为2的倍数
        fixpipeParams.subBlockId = info.loop % 2;

        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = (actS2Size + 1) >> 1 << 1;
        fixpipeParams.params.dstNdStride = 512 / sizeof(half);

        uint32_t qkL0COffset = qkL0cBufId * (QK_L0C_SIZE / sizeof(COMPUTE_T));
        uint32_t ubOffset = subLoop * QK_L0_S2_SPLIT_SIZE * fixpipeParams.dstStride;
#if CRA_FIXPIPE_AFFINE_ENABLE
        // Public C API consumes the preconfigured scalar SPR without rewriting it.
        // Keep the SDK Fixpipe NZ2ND setup and FIX barrier before each store.
        SetFixpipeNz2ndFlag(fixpipeParams.params.ndNum, fixpipeParams.params.srcNdStride,
                            fixpipeParams.params.dstNdStride);
        PipeBarrier<PIPE_FIX>();
        asc_copy_l0c2ub((__ubuf__ half*)mm1ResUB[info.loop / 2 % 2 * 128 + ubOffset].GetPhyAddr(),
                        (__cc__ COMPUTE_T*)qkL0CTensor[qkL0COffset].GetPhyAddr(), fixpipeParams.nSize,
                        fixpipeParams.mSize, fixpipeParams.dstStride, fixpipeParams.srcStride, fixpipeParams.dualDstCtl,
                        fixpipeParams.subBlockId, 0, fixpipeParams.unitFlag,
                        static_cast<uint64_t>(fixpipeParams.quantPre), 0, false, true,
                        static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, 0, false, false, false, false);
#else
        Fixpipe<half, COMPUTE_T, CFG_ROW_MAJOR_UB>(mm1ResUB[info.loop / 2 % 2 * 128 + ubOffset],
                                                   qkL0CTensor[qkL0COffset], fixpipeParams);
#endif
    }

    __aicore__ inline void CopyVScaleGmToL1(const RunInfo& info)
    {
        uint32_t offset = kvBufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = kvDescaleL1Tensor[offset],
                                                   .rowCount = info.actSingleLoopS2SizeAlign64 / 64};

        GmKvCoord gmCoord{.bIdx = info.bIdx,
                          .n2Idx = info.n2Idx,
                          .s2Idx = info.s2Idx / 64,
                          .dIdx = 0,
                          .s2DealSize = info.actSingleLoopS2SizeAlign64 / 64,
                          .dDealSize = 2 * constInfo.dSize};

        copyValueScaleGmToL1(l1Tensor, valueScaleGm, gmCoord);
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void LoadPToL0(const RunInfo& info)
    {
        LoadData2DParamsV2 loadData2DParamsB;
        loadData2DParamsB.mStartPosition = 0;
        loadData2DParamsB.kStartPosition = 0;
        loadData2DParamsB.mStep = (info.actSingleLoopS2SizeAlign64 + 15) / 16;
        loadData2DParamsB.kStep = info.actMSizeAlign128 / GetBlockElemCnt<QUANT_T>();

        loadData2DParamsB.srcStride = loadData2DParamsB.mStep;
        loadData2DParamsB.dstStride =
            AttentionCommon::Align((uint32_t)info.actMSizeAlign128, (uint32_t)GetBlockElemCnt<QUANT_T>()) / 16;
        loadData2DParamsB.ifTranspose = true;

        LoadData2DMxParams load2DMxParamsB;
        load2DMxParamsB.xStartPosition = 0;
        load2DMxParamsB.yStartPosition = 0;
        load2DMxParamsB.xStep = info.actMSizeAlign128 / 16;
        load2DMxParamsB.yStep = (info.actSingleLoopS2SizeAlign64 + 63) / 64;
        load2DMxParamsB.srcStride =
            5; // S2BaseSIze=256，5由s2BaseSize / 64 + 1得到，1为解UB Bank冲突预留的一个Block，一次全拷过来
        load2DMxParamsB.dstStride = load2DMxParamsB.yStep;

        uint32_t pvL0BOffset = pvL0abBufId * (CRA_QK_LAYOUT_VALUE(16384U, PV_L0B_SIZE) / sizeof(DATA_T));
        uint32_t pL1Offset = (info.loop % 20) * (L1_P_SIZE / sizeof(DATA_T));
        uint32_t pScaleL1Offset = (info.loop % 20) * (L1_P_DESCALE_SIZE / sizeof(SCALE_T));

        LoadData(pvL0BTensor[pvL0BOffset].ReinterpretCast<QUANT_T>(), pL1Tensor[pL1Offset].ReinterpretCast<QUANT_T>(),
                 pDescaleL1Tensor[pScaleL1Offset], loadData2DParamsB, load2DMxParamsB);
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void LoadVToL0(const RunInfo& info)
    {
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = info.actSingleLoopS2SizeAlign64 / 16;
        loadData2DParamsA.kStep = constInfo.dSize / GetBlockElemCnt<QUANT_T>();

        loadData2DParamsA.srcStride = info.actSingleLoopS2SizeAlign64 / 16;
        loadData2DParamsA.dstStride = (constInfo.dSize + 15) / 16 + 1;
        loadData2DParamsA.ifTranspose = true;

        LoadData2DMxParams load2DMxParamsA;
        load2DMxParamsA.xStartPosition = 0;
        load2DMxParamsA.yStartPosition = 0;
        load2DMxParamsA.xStep = (constInfo.dSize + 15) / 16;
        load2DMxParamsA.yStep =
            (info.actSingleLoopS2SizeAlign64 + GetBlockElemCnt<QUANT_T>() - 1) /
            GetBlockElemCnt<QUANT_T>(); // 2Byte分形的行数，64个V在S2方向上的元素一组对应一个2Byte分形
        load2DMxParamsA.srcStride = load2DMxParamsA.yStep;
        load2DMxParamsA.dstStride = load2DMxParamsA.yStep;

        uint32_t pvL0AOffset = pvL0abBufId * (PV_L0A_SIZE / sizeof(DATA_T));
        uint32_t kvL1Offset = kvBufId * (L1_KV_SIZE / sizeof(DATA_T));
        uint32_t vScaleL1Offset = kvBufId * (L1_KV_DESCALE_SIZE / sizeof(SCALE_T));
        LoadData(pvL0ATensor[pvL0AOffset].ReinterpretCast<QUANT_T>(), kvL1Tensor[kvL1Offset].ReinterpretCast<QUANT_T>(),
                 kvDescaleL1Tensor[vScaleL1Offset], loadData2DParamsA, load2DMxParamsA);
    }

    CRA_QK_ORIENT_TEMPLATE
    __aicore__ inline void MatmulPV(const RunInfo& info)
    {
        MmadParams mmadParams;
        mmadParams.m = constInfo.dSize + 16;
        mmadParams.n = info.actMSizeAlign128;
        mmadParams.k = info.actSingleLoopS2SizeAlign64;
        // O and the extra ones row (L) share one persistent L0C matrix.
        // A new Q tile overwrites it; group size only controls P-scale readiness.
        mmadParams.cmatrixInitVal = info.isFirstS2Loop;
        mmadParams.cmatrixSource = false;
        mmadParams.disableGemv = true;
        uint32_t pvL0AOffset = pvL0abBufId * (PV_L0A_SIZE / sizeof(DATA_T));
        uint32_t pvL0BOffset = pvL0abBufId * (CRA_QK_LAYOUT_VALUE(16384U, PV_L0B_SIZE) / sizeof(DATA_T));
        uint32_t pvL0COffset = pvL0cBufId * (PV_L0C_SIZE / sizeof(COMPUTE_T));
        Mmad(pvL0CTensor[pvL0COffset], pvL0ATensor[pvL0AOffset].ReinterpretCast<QUANT_T>(),
             pvL0BTensor[pvL0BOffset].ReinterpretCast<QUANT_T>(), mmadParams);
    }

    __aicore__ inline void FixpipeMm2(const RunInfo& info)
    {
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixpipeParams;
        // L0C上的bmm1结果矩阵N方向的size大小, 使能NZ2ND, nSize*sizeof(T) 必须是32B的倍数
        fixpipeParams.nSize = (info.actMSizeAlign128 + 7) >> 3 << 3;
        // 有效数据不足16行，只需输出部分行即可
        fixpipeParams.mSize = constInfo.dSize + 1;
        // L0C上matmul结果相邻连续数据片断间隔（前面一个数据块的头与后面数据块的头的间隔），单位为16 *sizeof(T)
        // 源NZ矩阵中相邻Z排布的起始地址偏移
        fixpipeParams.srcStride = constInfo.dSize + 16;
        fixpipeParams.dstStride = 64; // mmResUb上两行之间的间隔，单位：element
        fixpipeParams.quantPre = QuantMode_t::NoQuant;
        fixpipeParams.dualDstCtl = 2; // 双目标模式，按N维度拆分

        uint32_t pvL0COffset = pvL0cBufId * (PV_L0C_SIZE / sizeof(COMPUTE_T));
        Fixpipe<COMPUTE_T, COMPUTE_T, CFG_ROW_MAJOR_UB>(mm2ResUB, pvL0CTensor[pvL0COffset], fixpipeParams);
    }
};

} // namespace QFA_DIRECT_P_SOFTMAX_KERNEL
#endif
