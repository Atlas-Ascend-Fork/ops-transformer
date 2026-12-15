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
#ifndef QUANT_FLASH_ATTN_BLOCK_CUBE_DN_H_
#define QUANT_FLASH_ATTN_BLOCK_CUBE_DN_H_

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_vec_intf.h"
#include "kernel_cube_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "quant_flash_attn_template_tiling_key.h"
#include "quant_flash_attn_common_def.h"

using namespace AscendC;
using namespace AscendC::Impl::Detail;

namespace QFA_KERNEL {

template <QFA_LAYOUT LAYOUT>
__aicore__ inline constexpr bool IS_TND()
{
    return (LAYOUT == QFA_LAYOUT::TND);
}

template <typename T>
__aicore__ inline constexpr bool IS_4_BIT_WIDTH()
{
#if (__CCE_AICORE__ == 310) || (defined __DAV_310R6__)
    return (IsSameType<T, int4b_t>::value || IsSameType<T, hifloat4x2_t>::value || IsSameType<T, fp4x2_e2m1_t>::value);
#else
    return IsSameType<T, int4b_t>::value;
#endif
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

template <typename QFAT, const bool IS_ND = false>
class QuantFlashAttnBlockCubeDn {
public:
    using QUANT_T = typename QFAT::quantType;
    using SCALE_T = typename QFAT::scaleType;
    using OUT_T = typename QFAT::outputType;
    using SEQLEN_T = uint32_t;
    static constexpr bool PAGE_ATTENTION = QFAT::pageAttention;
    static constexpr bool HAS_MASK = QFAT::hasMask;
    static constexpr QFA_LAYOUT LAYOUT_Q = QFAT::qLayout;
    static constexpr QFA_LAYOUT LAYOUT_KV = QFAT::kvLayout;

private:
    using MemLayout = QfaMxfp4MemLayout<IS_ND>;
    static constexpr AscendC::FixpipeConfig CFG_ROW_MAJOR_UB = {AscendC::CO2Layout::ROW_MAJOR, true};
    using COMPUTE_T = float;
    using DATA_T = uint8_t;
    static constexpr uint8_t VEC0 = 0;
    static constexpr uint8_t VEC1 = 1;

    const ConstInfo& constInfo;
    const SeqLensTool<LAYOUT_Q, SEQLEN_T>& qSeqLensTool;
    const SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool;

    GlobalTensor<int32_t> blockTableGm;
    GlobalTensor<DATA_T> queryGm;
    GlobalTensor<DATA_T> keyGm;
    GlobalTensor<DATA_T> valueGm;
    GlobalTensor<SCALE_T> queryScaleGm;
    GlobalTensor<SCALE_T> keyScaleGm;
    GlobalTensor<SCALE_T> valueScaleGm;

    static constexpr bool Q_TND = (LAYOUT_Q == QFA_LAYOUT::TND);
    static constexpr bool KV_TND = (LAYOUT_KV == QFA_LAYOUT::TND);
    // PA blockSize ∈ {64..1024} 均为 2 的幂: 页号/块内偏移用移位代替除模
    uint32_t paBlockShift = 0;
    uint32_t paBlockMask = 0;
    uint32_t kvHeadNumCached = 0;
    DataCopyParams kvNzFullTileParams; // PA_NZ: 整 tile 在同一 page 内的常量搬运参数
    Nd2NzParams qNd2NzParams;
    uint64_t qGmStrideB;
    uint64_t qGmStrideN2;
    uint64_t qGmStrideS1;
    Nd2NzParams kvNd2NzParams;
    uint64_t kvGmStrideB;
    uint64_t kvGmStrideN2;
    uint64_t kvGmStrideS2;
    Dn2NzParams qScaleDn2NzParams;
    uint64_t qScaleGmStrideB;
    uint64_t qScaleGmStrideN2;
    uint64_t qScaleGmStrideS1;
    Dn2NzParams kScaleDn2NzParams;
    uint64_t kScaleGmStrideB;
    uint64_t kScaleGmStrideN2;
    uint64_t kScaleGmStrideS2;
    Nd2NzParams vScaleNd2NzParams;
    uint64_t vScaleGmStrideB;
    uint64_t vScaleGmStrideN2;
    uint64_t vScaleGmStrideS2;

    // ===== L1 / L0 / UB Tensors（基址由 QfaMxfp4MemLayout 编译期计算）=====
    LocalTensor<DATA_T> pL1Tensor;
    LocalTensor<SCALE_T> pDescaleL1Tensor;
    LocalTensor<DATA_T> qL1Tensor;
    LocalTensor<SCALE_T> qDescaleL1Tensor;
    LocalTensor<DATA_T> kvL1Tensor;
    LocalTensor<SCALE_T> kvDescaleL1Tensor;
    LocalTensor<half> localGlobalMaxL1;
    LocalTensor<DATA_T> vSumL1Tensor;
    LocalTensor<SCALE_T> vScaleSumL1Tensor;

    // L0A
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

    static constexpr uint32_t Q_MUTEX_ID_BASE = 0;

    static constexpr uint32_t KV_MUTEX_ID_BASE = 1;
    uint32_t kvBufId = 0;
    uint32_t kDataBufId = 0;
    uint32_t vDataBufId = 0;
    static constexpr uint32_t VSUM_MUTEX_ID_BASE = 9;
    static constexpr uint32_t P_FILL_MUTEX_ID = 25;
    static constexpr uint32_t QK_L0AB_MUTEX_ID_BASE = 10;
    uint32_t qkL0abBufId = 0;
    static constexpr uint32_t PV_L0AB_MUTEX_ID_BASE = 12;
    uint32_t pvL0abBufId = 0;
    static constexpr uint32_t QK_L0C_MUTEX_ID_BASE = 14;
    uint32_t qkL0cBufId = 0;
    static constexpr uint32_t PV_L0C_MUTEX_ID_BASE = 16;
    uint32_t pvL0cBufId = 0;

    uint32_t headDimInt8 = 0;

    LoadData2DParamsV2 loadKParamsA;
    LoadData2DMxParams loadKParamsMx;
    MmadParams mmadQKParams;
    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixpipeMm1Params;

public:
    __aicore__ inline QuantFlashAttnBlockCubeDn(ConstInfo& constInfo, SeqLensTool<LAYOUT_Q, SEQLEN_T>& qSeqLensTool,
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
            while ((1U << paBlockShift) < constInfo.blockSize) {
                ++paBlockShift;
            }
            paBlockMask = constInfo.blockSize - 1U;
        }
        kvHeadNumCached = QfaKvHeadNum(constInfo.n2Size, constInfo.gSize, constInfo.gRealSize);

        headDimInt8 = (constInfo.dSize / GetBlockElemCnt<QUANT_T>()) * GetBlockElemCnt<DATA_T>();
        queryGm.SetGlobalBuffer((__gm__ DATA_T*)query);
        keyGm.SetGlobalBuffer((__gm__ DATA_T*)key);
        valueGm.SetGlobalBuffer((__gm__ DATA_T*)value);
        queryScaleGm.SetGlobalBuffer((__gm__ SCALE_T*)dequantScaleQuery);
        keyScaleGm.SetGlobalBuffer((__gm__ SCALE_T*)dequantScaleKey);
        valueScaleGm.SetGlobalBuffer((__gm__ SCALE_T*)dequantScaleValue);

        InitGmCopyConsts();
    }

    __aicore__ inline void InitTensors()
    {
        // L1（基址全部由 QfaMxfp4MemLayout<IS_ND> 编译期计算，与 Vector 侧共享）
        pL1Tensor = LocalTensor<DATA_T>(TPosition::A1, MemLayout::L1_P_BASE, MemLayout::L1_P_SLOT_SIZE * L1_P_BUFCNT);
        pDescaleL1Tensor = LocalTensor<SCALE_T>(TPosition::A1, MemLayout::L1_P_DESCALE_BASE,
                                                MemLayout::L1_P_DESCALE_SLOT_SIZE * L1_P_BUFCNT);
        qL1Tensor = LocalTensor<DATA_T>(TPosition::A1, MemLayout::L1_Q_BASE, MemLayout::L1_Q_SLOT_SIZE * L1_Q_BUFCNT);
        qDescaleL1Tensor = LocalTensor<SCALE_T>(TPosition::A1, MemLayout::L1_Q_DESCALE_BASE,
                                                MemLayout::L1_Q_DESCALE_SLOT_SIZE * L1_Q_BUFCNT);
        kvL1Tensor =
            LocalTensor<DATA_T>(TPosition::A1, MemLayout::L1_KV_BASE, MemLayout::L1_KV_SLOT_SIZE * L1_KV_BUFCNT);
        kvDescaleL1Tensor = LocalTensor<SCALE_T>(TPosition::A1, MemLayout::L1_KV_DESCALE_BASE,
                                                 MemLayout::L1_KV_DESCALE_SLOT_SIZE * L1_KV_BUFCNT);
        vSumL1Tensor = LocalTensor<DATA_T>(TPosition::A1, MemLayout::L1_VSUM_BASE, MemLayout::L1_VSUM_SIZE);
        vScaleSumL1Tensor =
            LocalTensor<SCALE_T>(TPosition::A1, MemLayout::L1_VSCALE_SUM_BASE, MemLayout::L1_VSCALE_SUM_SIZE);
        localGlobalMaxL1 =
            LocalTensor<half>(TPosition::A1, MemLayout::L1_GLOBAL_MAX_BASE, MemLayout::L1_GLOBAL_MAX_ELEMS);

        // L0A
        qkL0ATensor = LocalTensor<DATA_T>(TPosition::A2, MemLayout::L0A_QK_BASE,
                                          MemLayout::QK_L0A_SLOT_SIZE * MemLayout::QK_L0AB_BUFCNT);
        pvL0ATensor = LocalTensor<DATA_T>(TPosition::A2, MemLayout::L0A_PV_BASE,
                                          MemLayout::PV_L0A_SLOT_SIZE * MemLayout::PV_L0AB_BUFCNT);

        // L0B
        qkL0BTensor = LocalTensor<DATA_T>(TPosition::B2, MemLayout::L0B_QK_BASE,
                                          MemLayout::QK_L0B_SLOT_SIZE * MemLayout::QK_L0AB_BUFCNT);
        pvL0BTensor = LocalTensor<DATA_T>(TPosition::B2, MemLayout::L0B_PV_BASE,
                                          MemLayout::PV_L0B_SLOT_SIZE * MemLayout::PV_L0AB_BUFCNT);

        // L0C
        qkL0CTensor = LocalTensor<float>(TPosition::CO1, MemLayout::L0C_QK_BASE,
                                         MemLayout::QK_L0C_SLOT_SIZE * MemLayout::QK_L0C_BUFCNT / sizeof(float));
        pvL0CTensor = LocalTensor<float>(TPosition::CO1, MemLayout::L0C_PV_BASE,
                                         MemLayout::PV_L0C_SLOT_SIZE * MemLayout::PV_L0C_BUFCNT / sizeof(float));

        InitL0BufferForReduceSum();
        InitL0MXBufferForReduceSum();

        // Vector UB（基址与 Vector 侧完全同源）
        mm1ResUB = LocalTensor<half>(TPosition::VECCALC, MemLayout::UB_MM1_RES_BASE,
                                     MemLayout::UB_S_ELEMS * MemLayout::UB_S_BUFCNT);
        mm2ResUB = LocalTensor<float>(TPosition::VECCALC, MemLayout::UB_MM2_RES_BASE, MemLayout::UB_PV_ELEMS);
        peerGlobalMaxUB = LocalTensor<half>(TPosition::VECCALC, MemLayout::UB_PEER_GLOBAL_MAX_BASE,
                                            MemLayout::UB_PEER_GLOBAL_MAX_ELEMS);

        InitComputeParams();
    }

    __aicore__ inline void InitComputeParams()
    {
        loadKParamsA.kStartPosition = 0;
        loadKParamsA.kStep = constInfo.dSize / GetBlockElemCnt<QUANT_T>();
        loadKParamsA.srcStride = (S2_BASE_SIZE * 2U) >> FRACTAL_M_SHIFT;
        loadKParamsA.ifTranspose = false;
        loadKParamsMx.yStartPosition = 0;
        loadKParamsMx.yStep = loadKParamsA.kStep;
        loadKParamsMx.srcStride = loadKParamsMx.yStep;
        loadKParamsMx.dstStride = loadKParamsMx.yStep;

        mmadQKParams.k = constInfo.dSize;
        mmadQKParams.cmatrixInitVal = true;
        mmadQKParams.cmatrixSource = false;
        mmadQKParams.disableGemv = true;

        fixpipeMm1Params.dstStride = BUFFER_SIZE_BYTE_512B / sizeof(half); // S UB 行距 256B, ND/DN 一致
        fixpipeMm1Params.quantPre = QuantMode_t::QF322F16_PRE;
        fixpipeMm1Params.deqScalar = static_cast<uint64_t>(*reinterpret_cast<const int32_t*>(&constInfo.scaleValue));
        fixpipeMm1Params.dualDstCtl = 0;
        fixpipeMm1Params.params.ndNum = 1;
        fixpipeMm1Params.params.dstNdStride = BUFFER_SIZE_BYTE_512B / sizeof(half);

        if constexpr (PAGE_ATTENTION) {
            // 满 tile（rows == S2_BASE_SIZE）时所有字段与块无关，预构一次；blockSize < S2_BASE_SIZE 时不走此路径
            if (constInfo.blockSize >= S2_BASE_SIZE) {
                kvNzFullTileParams.blockCount = PA_NZ_D1_PLANES;
                kvNzFullTileParams.blockLen = S2_BASE_SIZE;
                kvNzFullTileParams.dstStride = S2_BASE_SIZE;
                kvNzFullTileParams.srcStride = constInfo.blockSize - S2_BASE_SIZE;
            }
        }
    }

    __aicore__ inline void ComputeMm1(const CubeRunInfo& info)
    {
        if (unlikely(info.isFirstS2Loop)) {
            Mutex::Lock<PIPE_MTE2>(Q_MUTEX_ID_BASE);
            CopyQGmToL1(info);
            CopyQScaleGmToL1(info);
            Mutex::Unlock<PIPE_MTE2>(Q_MUTEX_ID_BASE);
            Mutex::Lock<PIPE_MTE1>(Q_MUTEX_ID_BASE);
            for (uint32_t i = 0; i < MemLayout::QK_L0AB_BUFCNT; ++i) {
                Mutex::Lock<PIPE_MTE1>(QK_L0AB_MUTEX_ID_BASE + qkL0abBufId);
                LoadQToL0(info); // 128 * 128
                Mutex::Unlock<PIPE_MTE1>(QK_L0AB_MUTEX_ID_BASE + qkL0abBufId);
                qkL0abBufId = (qkL0abBufId + 1U) % MemLayout::QK_L0AB_BUFCNT;
            }
            Mutex::Unlock<PIPE_MTE1>(Q_MUTEX_ID_BASE);
        }

        if (!info.prefetched) {
            Mutex::Lock<PIPE_MTE2>(KV_MUTEX_ID_BASE + kvBufId * 2);
            Mutex::Lock<PIPE_MTE2>(KV_MUTEX_ID_BASE + kvBufId * 2 + 1);
            CopyKvGmToL1(info, keyGm);
            CopyKScaleGmToL1(info);
            Mutex::Unlock<PIPE_MTE2>(KV_MUTEX_ID_BASE + kvBufId * 2);
            Mutex::Unlock<PIPE_MTE2>(KV_MUTEX_ID_BASE + kvBufId * 2 + 1);
            kDataBufId = kvBufId;
            kvBufId = (kvBufId + 1) % L1_KV_BUFCNT;
        }

        {
            uint32_t kHalf = KV_MUTEX_ID_BASE + kDataBufId * 2 + (info.prefetched ? 1 : 0);
            Mutex::Lock<PIPE_MTE1>(kHalf);
            uint32_t loopCnt = CeilDiv((uint32_t)info.actSingleLoopS2Size, (uint32_t)QK_L0_S2_SPLIT_SIZE);
            uint32_t actS2Size = QK_L0_S2_SPLIT_SIZE;
            uint32_t actS2SizeAlign = QK_L0_S2_SPLIT_SIZE;
            for (uint32_t loop = 0; loop < loopCnt; ++loop) {
                if (loop + 1 == loopCnt) {
                    actS2Size = info.actSingleLoopS2Size - loop * QK_L0_S2_SPLIT_SIZE;
                    actS2SizeAlign = info.actSingleLoopS2SizeAlign16 - loop * QK_L0_S2_SPLIT_SIZE;
                }

                Mutex::Lock<PIPE_M>(QK_L0C_MUTEX_ID_BASE + qkL0cBufId);
                {
                    Mutex::Lock<PIPE_MTE1>(QK_L0AB_MUTEX_ID_BASE + qkL0abBufId);
                    LoadKToL0(info, loop, actS2SizeAlign);
                    Mutex::Unlock<PIPE_MTE1>(QK_L0AB_MUTEX_ID_BASE + qkL0abBufId);
                    Mutex::Lock<PIPE_M>(QK_L0AB_MUTEX_ID_BASE + qkL0abBufId);
                    MatmulQK(info, actS2Size);
                    Mutex::Unlock<PIPE_M>(QK_L0AB_MUTEX_ID_BASE + qkL0abBufId);
                    qkL0abBufId = (qkL0abBufId + 1U) % MemLayout::QK_L0AB_BUFCNT;
                }
                Mutex::Unlock<PIPE_M>(QK_L0C_MUTEX_ID_BASE + qkL0cBufId);
                Mutex::Lock<PIPE_FIX>(QK_L0C_MUTEX_ID_BASE + qkL0cBufId);
                FixpipeMm1(info, loop, actS2Size, actS2SizeAlign); // 128 * 256
                Mutex::Unlock<PIPE_FIX>(QK_L0C_MUTEX_ID_BASE + qkL0cBufId);
                qkL0cBufId = (qkL0cBufId + 1U) % MemLayout::QK_L0C_BUFCNT;
            }
            Mutex::Unlock<PIPE_MTE1>(kHalf);
        }
    }

    __aicore__ inline void ComputeMm2(const CubeRunInfo& info)
    {
        if constexpr (!IS_ND) {
            if (info.actSingleLoopS2SizeAlign != info.actSingleLoopS2SizeAlign64) {
                Mutex::Lock<PIPE_MTE2>(P_FILL_MUTEX_ID);
                InitConstValueParams<uint16_t> pL1InitParams(
                    1, static_cast<uint16_t>(info.actSingleLoopS2SizeAlign64 - info.actSingleLoopS2SizeAlign), 0,
                    0x0000);
                uint32_t l1PBaseOffset = (info.loop % L1_P_BUFCNT) * MemLayout::L1_P_SLOT_SIZE;
                Fill(pL1Tensor[l1PBaseOffset + info.actSingleLoopS2SizeAlign * C0_BYTES]
                         .template ReinterpretCast<uint16_t>(),
                     pL1InitParams);
                if (likely(info.actMSizeAlign128 == M_BASE_SIZE)) {
                    Fill(pL1Tensor[l1PBaseOffset + 2U * info.actSingleLoopS2SizeAlign * C0_BYTES + C0_BYTES * C0_BYTES]
                             .template ReinterpretCast<uint16_t>(),
                         pL1InitParams);
                }
                Mutex::Unlock<PIPE_MTE2>(P_FILL_MUTEX_ID);
            }
        }
        uint32_t vBuf = info.prefetched ? vDataBufId : kvBufId;
        uint32_t vHalfA = KV_MUTEX_ID_BASE + vBuf * 2U;
        bool needVFill = (info.actSingleLoopS2Size != info.actSingleLoopS2SizeAlign64);
        if (info.prefetched) {
            if (unlikely(needVFill)) {
                Mutex::Lock<PIPE_MTE2>(vHalfA + 1U); // 预取分支内只有 pad Fill, 无 Fill 时无需加锁
            }
        } else {
            Mutex::Lock<PIPE_MTE2>(vHalfA);
            Mutex::Lock<PIPE_MTE2>(vHalfA + 1U);
        }
        if (needVFill) {
            InitConstValueParams<uint16_t> kvL1InitParams(
                1, static_cast<uint16_t>(info.actSingleLoopS2SizeAlign64 - info.actSingleLoopS2Size), 0, 0x0000);
            uint32_t l1VBaseOffset = vBuf * MemLayout::L1_KV_SLOT_SIZE;
            uint32_t vRowStride = constInfo.dSize / 4U;
            uint32_t vOffset = info.prefetched ? S2_BASE_SIZE * vRowStride : 0U;
            Fill(kvL1Tensor[l1VBaseOffset + vOffset + vRowStride * info.actSingleLoopS2Size]
                     .template ReinterpretCast<uint16_t>(),
                 kvL1InitParams);
            Fill(kvL1Tensor[l1VBaseOffset + vOffset + vRowStride * (2U * S2_BASE_SIZE) +
                            vRowStride * info.actSingleLoopS2Size]
                     .template ReinterpretCast<uint16_t>(),
                 kvL1InitParams);
        }

        if (!info.prefetched) {
            CopyKvGmToL1(info, valueGm);
            CopyVScaleGmToL1(info);
        }

        if (info.prefetched) {
            if (unlikely(needVFill)) {
                Mutex::Unlock<PIPE_MTE2>(vHalfA + 1U);
            }
        } else {
            Mutex::Unlock<PIPE_MTE2>(vHalfA);
            Mutex::Unlock<PIPE_MTE2>(vHalfA + 1U);
        }
        if (!info.prefetched) {
            vDataBufId = kvBufId;
            kvBufId = (kvBufId + 1U) % L1_KV_BUFCNT;
        }
        if (unlikely(info.isLastS2Loop)) {
            InitL0MXBufferForReduceSum(false);
        }
        uint32_t vHalf = vHalfA + (info.prefetched ? 1U : 0U);
        if (unlikely(info.isC2Sync)) {
            Mutex::Lock<PIPE_M>(PV_L0C_MUTEX_ID_BASE);
        }
        Mutex::Lock<PIPE_MTE1>(PV_L0AB_MUTEX_ID_BASE + pvL0abBufId);
        {
            if constexpr (!IS_ND) {
                bool isPadFill = unlikely(info.actSingleLoopS2SizeAlign != info.actSingleLoopS2SizeAlign64);
                if (isPadFill) {
                    Mutex::Lock<PIPE_MTE1>(P_FILL_MUTEX_ID);
                }
                LoadPToL0(info);
                if (isPadFill) {
                    Mutex::Unlock<PIPE_MTE1>(P_FILL_MUTEX_ID);
                }
            } else {
                LoadPToL0(info);
            }
            Mutex::Lock<PIPE_MTE1>(vHalf);
            LoadVToL0(info);
            Mutex::Unlock<PIPE_MTE1>(vHalf);
            Mutex::Unlock<PIPE_MTE1>(PV_L0AB_MUTEX_ID_BASE + pvL0abBufId);
            Mutex::Lock<PIPE_M>(PV_L0AB_MUTEX_ID_BASE + pvL0abBufId);
            MatmulPV(info);
            Mutex::Unlock<PIPE_M>(PV_L0AB_MUTEX_ID_BASE + pvL0abBufId);
            pvL0abBufId = (pvL0abBufId + 1U) % MemLayout::PV_L0AB_BUFCNT;
        }
        if (unlikely(info.isUpdatePScale)) {
            Mutex::Unlock<PIPE_M>(PV_L0C_MUTEX_ID_BASE);
            Mutex::Lock<PIPE_FIX>(PV_L0C_MUTEX_ID_BASE);
            FixpipeMm2(info);
            Mutex::Unlock<PIPE_FIX>(PV_L0C_MUTEX_ID_BASE);
        }
    }

    __aicore__ inline void CopyGMaxL1ToUb(const CubeRunInfo& runInfo)
    {
        constexpr uint32_t l1PairGlobalMaxElems = L1_SINGLE_GLOBAL_MAX_ELEMS * AIV_SUB_BLOCK_NUM;
        LocalTensor<half> localGlobalMax0 = localGlobalMaxL1[runInfo.tileMaxIdx * l1PairGlobalMaxElems];
        LocalTensor<half> localGlobalMax1 =
            localGlobalMaxL1[runInfo.tileMaxIdx * l1PairGlobalMaxElems + L1_SINGLE_GLOBAL_MAX_ELEMS];
        LocalTensor<half> peerGlobalMax = peerGlobalMaxUB[runInfo.tileMaxIdx * L1_SINGLE_GLOBAL_MAX_ELEMS];

        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = (L1_SINGLE_GLOBAL_MAX_ELEMS * sizeof(half)) >> C0_SHIFT;
        intriParams.srcGap = 0;
        intriParams.dstGap = 0;

        DataCopyL1ToUB<half, VEC0>(peerGlobalMax, localGlobalMax0, intriParams);
        DataCopyL1ToUB<half, VEC1>(peerGlobalMax, localGlobalMax1, intriParams);
    }

private:
    __aicore__ inline void InitGmCopyConsts()
    {
        const uint32_t kvHeadNum = kvHeadNumCached; // N_kv
        {
            uint32_t dByte = headDimInt8; // Q数据D维, DATA_T(uint8_t)元素数
            qNd2NzParams.ndNum = 1;
            qNd2NzParams.dValue = dByte;
            qNd2NzParams.dstNzNStride = 1;
            qNd2NzParams.srcNdMatrixStride = 0;
            qNd2NzParams.dstNzMatrixStride = 0;
            if constexpr (Q_TND) {
                // (T, N_q, D), token 行距 = N_q * dByte (S1G 时 N_q = n2Size*gSize)
                qNd2NzParams.srcDValue = static_cast<uint64_t>(constInfo.n2Size) * constInfo.gSize * dByte;
                qGmStrideS1 = static_cast<uint64_t>(constInfo.n2Size) * constInfo.gSize * dByte;
                qGmStrideN2 = dByte;
            } else {
                qNd2NzParams.srcDValue = dByte;
                qGmStrideS1 = dByte;
                qGmStrideN2 = static_cast<uint64_t>(constInfo.gSize) * constInfo.s1Size * dByte;
                qGmStrideB = static_cast<uint64_t>(constInfo.n2Size) * qGmStrideN2;
            }

            uint32_t dScale = constInfo.dSize / MXFP_GROUP_SIZE; // Q/K scale D维, SCALE_T元素数
            qScaleDn2NzParams.dnNum = 1;
            qScaleDn2NzParams.nValue = dScale / 2;
            qScaleDn2NzParams.srcDnMatrixStride = 0;
            qScaleDn2NzParams.dstNzC0Stride = dScale / 2;
            qScaleDn2NzParams.dstNzNStride = 1;
            qScaleDn2NzParams.dstNzMatrixStride = dScale / 2;
            if constexpr (Q_TND) {
                // q_descale (T, N_q, D/64, 2), token 行距 = N_q * dScale (S1G 时 N_q = n2Size*gSize)
                qScaleDn2NzParams.srcDValue = static_cast<uint64_t>(constInfo.n2Size) * constInfo.gSize * dScale / 2;
                qScaleGmStrideS1 = static_cast<uint64_t>(constInfo.n2Size) * constInfo.gSize * dScale;
                qScaleGmStrideN2 = dScale;
            } else {
                qScaleDn2NzParams.srcDValue = dScale / 2;
                qScaleGmStrideS1 = dScale;
                qScaleGmStrideN2 = static_cast<uint64_t>(constInfo.gSize) * constInfo.s1Size * dScale;
                qScaleGmStrideB = static_cast<uint64_t>(constInfo.n2Size) * qScaleGmStrideN2;
            }

            kScaleDn2NzParams.dnNum = 1;
            kScaleDn2NzParams.nValue = dScale / 2;
            kScaleDn2NzParams.srcDnMatrixStride = 0;
            kScaleDn2NzParams.dstNzC0Stride = dScale / 2;
            kScaleDn2NzParams.dstNzNStride = 1;
            kScaleDn2NzParams.dstNzMatrixStride = dScale / 2;
            if constexpr (KV_TND) {
                // k_descale (T, N_kv, D/64, 2), token 行距 = N_kv * dScale
                kScaleDn2NzParams.srcDValue = static_cast<uint64_t>(kvHeadNum) * dScale / 2;
                kScaleGmStrideS2 = static_cast<uint64_t>(kvHeadNum) * dScale;
                kScaleGmStrideN2 = dScale;
            } else if constexpr (PAGE_ATTENTION) {
                if (constInfo.paLayoutType == PA_LAYOUT_BNBD) {
                    // k_descale PA_BNBD: (Bn, N, Bs, D/64, 2), token 行距 = dScale, head 段距 = Bs*dScale
                    kScaleDn2NzParams.srcDValue = dScale / 2;
                    kScaleGmStrideS2 = dScale;
                    kScaleGmStrideN2 = static_cast<uint64_t>(constInfo.blockSize) * dScale;
                } else if (constInfo.paLayoutType == PA_LAYOUT_BBND) {
                    // k_descale PA_BBND: (Bn, Bs, N, D/64, 2), token 行距 = N_kv*dScale, head 段距 = dScale
                    kScaleDn2NzParams.srcDValue = static_cast<uint64_t>(kvHeadNum) * dScale / 2;
                    kScaleGmStrideS2 = static_cast<uint64_t>(kvHeadNum) * dScale;
                    kScaleGmStrideN2 = dScale;
                }
                // PA_NZ 由 CopyKScaleGmToL1 内直拷, 不初始化 Dn2Nz/stride
                kScaleGmStrideB =
                    static_cast<uint64_t>(kvHeadNum) * static_cast<uint64_t>(constInfo.blockSize) * dScale;
            } else if constexpr (LAYOUT_KV == QFA_LAYOUT::BNSD) {
                kScaleDn2NzParams.srcDValue = dScale / 2;
                kScaleGmStrideS2 = dScale;
                kScaleGmStrideN2 = static_cast<uint64_t>(constInfo.s2Size) * dScale;
                kScaleGmStrideB = static_cast<uint64_t>(kvHeadNum) * kScaleGmStrideN2;
            }

            uint32_t dScaleV = 2U * constInfo.dSize; // V scale D维(2*MXFP_GROUP_SIZE分形)
            vScaleNd2NzParams.ndNum = 1;
            vScaleNd2NzParams.dValue = dScaleV >> 1U;
            // MTE1 块主序交织读
            vScaleNd2NzParams.dstNzC0Stride = dScaleV >> C0_SHIFT;
            vScaleNd2NzParams.dstNzNStride = 1;
            vScaleNd2NzParams.srcNdMatrixStride = 0;
            if constexpr (KV_TND) {
                // v_descale (Tg, N_kv, D, 2), group 行距 = N_kv * dScaleV, Tg = Σceil(len_i/64)
                vScaleNd2NzParams.srcDValue = (static_cast<uint64_t>(kvHeadNum) * dScaleV) >> 1U;
                vScaleGmStrideN2 = dScaleV;
                vScaleGmStrideS2 = static_cast<uint64_t>(kvHeadNum) * dScaleV;
            } else if constexpr (PAGE_ATTENTION) {
                uint32_t blockGroups = AlignUp64(constInfo.blockSize) >> V_SCALE_GROUP_SHIFT;
                if (constInfo.paLayoutType == PA_LAYOUT_BNBD) {
                    // v_descale PA_BNBD: (Bn, N, ceil(Bs/64), D, 2), 组行距 = dScaleV, head 段距 = 组数*dScaleV
                    vScaleNd2NzParams.srcDValue = dScaleV >> 1U;
                    vScaleGmStrideS2 = dScaleV;
                    vScaleGmStrideN2 = static_cast<uint64_t>(blockGroups) * dScaleV;
                } else if (constInfo.paLayoutType == PA_LAYOUT_BBND) {
                    // v_descale PA_BBND: (Bn, ceil(Bs/64), N, D, 2), 组行距 = N_kv*dScaleV, head 段距 = dScaleV
                    vScaleNd2NzParams.srcDValue = (static_cast<uint64_t>(kvHeadNum) * dScaleV) >> 1U;
                    vScaleGmStrideS2 = static_cast<uint64_t>(kvHeadNum) * dScaleV;
                    vScaleGmStrideN2 = dScaleV;
                }
                // PA_NZ 由 CopyVScaleGmToL1 内直拷, 不初始化 Nd2Nz/stride
                vScaleGmStrideB = static_cast<uint64_t>(kvHeadNum) * static_cast<uint64_t>(blockGroups) * dScaleV;
            } else if constexpr (LAYOUT_KV == QFA_LAYOUT::BNSD) {
                vScaleNd2NzParams.srcDValue = dScaleV >> 1U;
                vScaleGmStrideN2 =
                    static_cast<uint64_t>((constInfo.maxSeqlenKv + V_SCALE_GROUP_SIZE - 1U) >> V_SCALE_GROUP_SHIFT) *
                    dScaleV;
                vScaleGmStrideB = static_cast<uint64_t>(kvHeadNum) * vScaleGmStrideN2;
                vScaleGmStrideS2 = dScaleV;
            }
        }
        {
            uint32_t dByte = headDimInt8;
            kvNd2NzParams.ndNum = 1;
            kvNd2NzParams.dValue = dByte;
            kvNd2NzParams.dstNzC0Stride = S2_BASE_SIZE * 2;
            kvNd2NzParams.dstNzNStride = 1;
            kvNd2NzParams.srcNdMatrixStride = 0;
            kvNd2NzParams.dstNzMatrixStride = 0;
            if constexpr (KV_TND) {
                // (T, N_kv, D), token 行距 = N_kv * dByte
                kvNd2NzParams.srcDValue = static_cast<uint64_t>(kvHeadNum) * dByte;
                kvGmStrideS2 = static_cast<uint64_t>(kvHeadNum) * dByte;
                kvGmStrideN2 = dByte;
            } else if constexpr (PAGE_ATTENTION) {
                if (constInfo.paLayoutType == PA_LAYOUT_BNBD) {
                    // PA_BNBD: (Bn, N, Bs, D), 块内 token 行距 = dByte, head 段距 = Bs*dByte
                    kvNd2NzParams.srcDValue = dByte;
                    kvGmStrideS2 = dByte;
                    kvGmStrideN2 = static_cast<uint64_t>(constInfo.blockSize) * dByte;
                } else if (constInfo.paLayoutType == PA_LAYOUT_BBND) {
                    // PA_BBND: (Bn, Bs, N, D), 块内 token 行距 = N_kv*dByte, head 段距 = dByte
                    kvNd2NzParams.srcDValue = static_cast<uint64_t>(kvHeadNum) * dByte;
                    kvGmStrideS2 = static_cast<uint64_t>(kvHeadNum) * dByte;
                    kvGmStrideN2 = dByte;
                } else if (constInfo.paLayoutType == PA_LAYOUT_NZ) {
                    // PA_NZ: (Bn, N, D/32, Bs, 16B), 块内 token 行距 = 16B, d1 平面距 = Bs*16B, head 段距 = Bs*64B
                    kvNd2NzParams.srcDValue = FRACTAL_M_SIZE;
                    kvGmStrideS2 = FRACTAL_M_SIZE;
                    kvGmStrideN2 = static_cast<uint64_t>(constInfo.blockSize) * FP4_ROW_BYTES_D128;
                }
                kvGmStrideB = static_cast<uint64_t>(kvHeadNum) * static_cast<uint64_t>(constInfo.blockSize) * dByte;
            } else if constexpr (LAYOUT_KV == QFA_LAYOUT::BNSD) {
                kvNd2NzParams.srcDValue = dByte;
                kvGmStrideS2 = dByte;
                kvGmStrideN2 = static_cast<uint64_t>(constInfo.s2Size) * dByte;
                kvGmStrideB = static_cast<uint64_t>(kvHeadNum) * kvGmStrideN2;
            }
        }
    }

    __aicore__ inline void InitL0BufferForReduceSum()
    {
        Mutex::Lock<PIPE_MTE2>(VSUM_MUTEX_ID_BASE);
        InitConstValueParams<uint16_t> vL1InitParams(1, static_cast<uint16_t>(MemLayout::PV_L0A_SLOT_SIZE >> C0_SHIFT),
                                                     0, 0x6666);
        Fill(vSumL1Tensor.template ReinterpretCast<uint16_t>(), vL1InitParams);

        Mutex::Unlock<PIPE_MTE2>(VSUM_MUTEX_ID_BASE);
        Mutex::Lock<PIPE_MTE2>(VSUM_MUTEX_ID_BASE);

        InitConstValueParams<uint16_t> vScaleL1InitParams(
            1, static_cast<uint16_t>(MemLayout::L1_VSCALE_SUM_SIZE >> C0_SHIFT), 0, 0x7d7d);
        Fill(vScaleSumL1Tensor.template ReinterpretCast<uint16_t>(), vScaleL1InitParams);
        Mutex::Unlock<PIPE_MTE2>(VSUM_MUTEX_ID_BASE);
    }

    __aicore__ inline void InitL0MXBufferForReduceSum(bool flushAllSlots = true)
    {
        Mutex::Lock<PIPE_MTE1>(VSUM_MUTEX_ID_BASE);

        constexpr uint32_t vsumMStep = (D_BASE_SIZE + FRACTAL_M_SIZE) >> FRACTAL_M_SHIFT;
        constexpr uint32_t vsumKStep = S2_BASE_SIZE >> V_SCALE_GROUP_SHIFT;

        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = vsumMStep;
        loadData2DParamsA.kStep = vsumKStep;
        loadData2DParamsA.srcStride = loadData2DParamsA.mStep;
        loadData2DParamsA.dstStride = loadData2DParamsA.mStep;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMXParamsA;
        loadData2DMXParamsA.xStartPosition = 0;
        loadData2DMXParamsA.yStartPosition = 0;
        loadData2DMXParamsA.xStep = vsumMStep;
        loadData2DMXParamsA.yStep = vsumKStep;
        loadData2DMXParamsA.srcStride = loadData2DMXParamsA.yStep;
        loadData2DMXParamsA.dstStride = loadData2DMXParamsA.yStep;

        uint32_t slotBegin = flushAllSlots ? 0U : pvL0abBufId;
        uint32_t slotEnd = flushAllSlots ? MemLayout::PV_L0AB_BUFCNT : pvL0abBufId + 1U;
        for (uint32_t slot = slotBegin; slot < slotEnd; slot++) {
            Mutex::Lock<PIPE_MTE1>(PV_L0AB_MUTEX_ID_BASE + slot);
            uint32_t pvL0AOffset = slot * (MemLayout::PV_L0A_SLOT_SIZE / sizeof(DATA_T));
            LoadData(pvL0ATensor[pvL0AOffset].ReinterpretCast<QUANT_T>(), vSumL1Tensor.ReinterpretCast<QUANT_T>(),
                     vScaleSumL1Tensor, loadData2DParamsA, loadData2DMXParamsA);
            Mutex::Unlock<PIPE_MTE1>(PV_L0AB_MUTEX_ID_BASE + slot);
        }
        Mutex::Unlock<PIPE_MTE1>(VSUM_MUTEX_ID_BASE);
    }

    __aicore__ inline void CopyQGmToL1(const CubeRunInfo& info)
    {
        if constexpr (Q_TND) {
            if (unlikely(constInfo.gSize > 1)) {
                CopyQGmToL1S1G(info);
                return;
            }
        }
        qNd2NzParams.nValue = info.actMSize;
        qNd2NzParams.dstNzC0Stride = info.actMSizeAlign128;
        uint64_t gmOffset;
        if constexpr (Q_TND) {
            gmOffset = (qSeqLensTool.cuSeqLensParser.GetTBase(info.bIdx) + info.gS1Idx) * qGmStrideS1 +
                       info.n2Idx * qGmStrideN2;
        } else {
            gmOffset = info.bIdx * qGmStrideB + info.n2Idx * qGmStrideN2 + info.gS1Idx * qGmStrideS1;
        }
        DataCopy(qL1Tensor, queryGm[gmOffset], qNd2NzParams);
    }

    // S1G 合轴: 行 row=(token,group) 按 token 主序, 目标 L1 布局与摊平 Nd2Nz 一致 (C0 半平面距 actMSizeAlign128*32B)。
    // N_kv=1 (MQA): (token,group) 行在 GM 连续, 单次 Nd2Nz 直拷; GQA: 对齐 tile 逐 (token, 半平面) NDDMA,
    // 非对齐 tile (startGroup!=0 或尾残组) 拆 首残组/中间整组/尾残组 三段 NDDMA (段内 GM 行连续)。
    __aicore__ inline void CopyQGmToL1S1G(const CubeRunInfo& info)
    {
        uint32_t gSize = constInfo.gSize;
        uint32_t qHeadNum = constInfo.n2Size * gSize;
        uint64_t tBase = qSeqLensTool.cuSeqLensParser.GetTBase(info.bIdx);
        qNd2NzParams.nValue = info.actMSize;
        qNd2NzParams.dstNzC0Stride = info.actMSizeAlign128;
        if (constInfo.n2Size == 1) {
            // (token,group) 行 GM 连续: 行距/基址均按 dByte (非 flat 的 qHeadNum 步长)
            qNd2NzParams.srcDValue = headDimInt8;
            uint64_t gmOffset = (tBase * gSize + info.gS1Idx) * headDimInt8;
            DataCopy(qL1Tensor, queryGm[gmOffset], qNd2NzParams);
            return;
        }
        constexpr uint64_t rowBytes = static_cast<uint64_t>(FP4_ROW_BYTES_D128);
        uint32_t startRow = info.gS1Idx;
        uint32_t rowCount = info.actMSize;
        uint32_t startToken = startRow / gSize;
        uint32_t startGroup = startRow % gSize;
        uint64_t headGroupGmOffset = info.n2Idx * gSize * rowBytes;
        if (startGroup == 0 &&
            rowCount % gSize == 0) { // 对齐 tile: 行 = token*G + group (token-major, 与 qscale/out/mask 一致)
            uint32_t tokenCount = rowCount / gSize;
            DataCopyParams copyParams;
            copyParams.blockLen = 1; // 32B 半行
            // G>1: 按 token 逐段 (段内 group 行 GM 连续)
            copyParams.blockCount = gSize;
            copyParams.srcStride = 1; // token 内相邻 group 行距 64B
            copyParams.dstStride = 0;
            for (uint32_t tokenIdx = 0; tokenIdx < tokenCount; tokenIdx++) {
                uint64_t tokenGmOffset = (tBase + startToken + tokenIdx) * qHeadNum * rowBytes + headGroupGmOffset;
                for (uint32_t halfPlane = 0; halfPlane < FP4_ELEMS_PER_BYTE; halfPlane++) {
                    DataCopy(qL1Tensor[halfPlane * info.actMSizeAlign128 * C0_BYTES + tokenIdx * gSize * C0_BYTES],
                             queryGm[tokenGmOffset + halfPlane * C0_BYTES], copyParams);
                }
            }
            return;
        }
        // 非对齐 tile: 段内 (同 token) GM 行连续, 逐段 NDDMA; dst 行号 = 全局行 - startRow
        uint32_t endRow = startRow + rowCount - 1;
        uint32_t endToken = endRow / gSize;
        DataCopyParams segCopyParams;
        segCopyParams.blockLen = 1;
        segCopyParams.srcStride = 1; // token 内相邻 group 行距 64B
        segCopyParams.dstStride = 0;
        uint32_t headSegRows = (startToken == endToken) ? rowCount : (gSize - startGroup);
        segCopyParams.blockCount = headSegRows;
        uint64_t headSegGmOffset =
            (tBase + startToken) * qHeadNum * rowBytes + headGroupGmOffset + startGroup * rowBytes;
        for (uint32_t halfPlane = 0; halfPlane < FP4_ELEMS_PER_BYTE; halfPlane++) {
            DataCopy(qL1Tensor[halfPlane * info.actMSizeAlign128 * C0_BYTES],
                     queryGm[headSegGmOffset + halfPlane * C0_BYTES], segCopyParams);
        }
        if (startToken < endToken) {
            uint32_t copiedRows = headSegRows;
            uint32_t midFullTokens = endToken - startToken - 1;
            if (midFullTokens > 0) {
                segCopyParams.blockCount = midFullTokens;
                segCopyParams.srcStride = qHeadNum * 2U - 1U;
                segCopyParams.dstStride = gSize - 1U; // 同 group 的相邻 token 在 L1 间隔 gSize 行 (token-major)
                uint64_t midSegGmOffset = (tBase + startToken + 1) * qHeadNum * rowBytes + headGroupGmOffset;
                for (uint32_t groupIdx = 0; groupIdx < gSize; groupIdx++) {
                    for (uint32_t halfPlane = 0; halfPlane < FP4_ELEMS_PER_BYTE; halfPlane++) {
                        DataCopy(qL1Tensor[halfPlane * info.actMSizeAlign128 * C0_BYTES +
                                           (copiedRows + groupIdx) * C0_BYTES],
                                 queryGm[midSegGmOffset + groupIdx * rowBytes + halfPlane * C0_BYTES], segCopyParams);
                    }
                }
                copiedRows += midFullTokens * gSize;
            }
            segCopyParams.blockCount = rowCount - copiedRows; // 尾残组: endToken 的前若干 group 行
            segCopyParams.srcStride = 1;
            segCopyParams.dstStride = 0;
            uint64_t tailSegGmOffset = (tBase + endToken) * qHeadNum * rowBytes + headGroupGmOffset;
            for (uint32_t halfPlane = 0; halfPlane < FP4_ELEMS_PER_BYTE; halfPlane++) {
                DataCopy(qL1Tensor[halfPlane * info.actMSizeAlign128 * C0_BYTES + copiedRows * C0_BYTES],
                         queryGm[tailSegGmOffset + halfPlane * C0_BYTES], segCopyParams);
            }
        }
    }

    // PA: 查 blockTable 得物理块号, 拼块内偏移 (head 段 + token 段)
    __aicore__ inline uint64_t GetKvBlockBase(const CubeRunInfo& info, uint32_t s2Idx, uint64_t blockBytes,
                                              uint64_t strideN2, uint64_t strideS2)
    {
        uint32_t blockIdxInBatch = s2Idx >> paBlockShift;
        uint32_t bsIdx = s2Idx & paBlockMask;
        uint64_t blockIdx =
            static_cast<uint64_t>(blockTableGm.GetValue(info.bIdx * constInfo.maxBlockNumPerBatch + blockIdxInBatch));
        return blockIdx * blockBytes + info.kvHeadIdx * strideN2 + bsIdx * strideS2;
    }

    // PA_NZ: 物理块基址 (块字节容量 = kvHeadNum * Bs * 64B)
    __aicore__ inline uint64_t GetNzBlockBase(const CubeRunInfo& info, uint32_t s2Idx, uint64_t headBytes,
                                              uint64_t kvHeadNum)
    {
        uint32_t blockIdxInBatch = s2Idx >> paBlockShift;
        uint64_t blockIdx =
            static_cast<uint64_t>(blockTableGm.GetValue(info.bIdx * constInfo.maxBlockNumPerBatch + blockIdxInBatch));
        return blockIdx * headBytes * kvHeadNum + info.kvHeadIdx * headBytes + (s2Idx & paBlockMask) * C0_BYTES;
    }

    // PA_NZ K/V 数据: 块内 (D/64=2, Bs, 64 逻辑元素=32B), d0=32B 整块。
    // 分块 NDDMA: blockCount=2 (d1 段), blockLen=copyRowCnt 块(32B), srcStride=Bs-copyRowCnt (段间跳 d1 平面),
    // dstStride=rowCount-copyRowCnt → L1 = token 行主序 64B(2C0), 行内 C0 按 d1 排列。
    __aicore__ inline void CopyKvNzGmToL1(const CubeRunInfo& info, const GlobalTensor<DATA_T>& gmTensor,
                                          uint64_t l1BaseOffset)
    {
        uint32_t kvHeadNum = kvHeadNumCached; // N_kv
        uint64_t headBytes = static_cast<uint64_t>(constInfo.blockSize) * FP4_ROW_BYTES_D128;
        uint32_t copied = 0;
        uint32_t curS2 = info.s2Idx;
        while (copied < info.pairKVCopyS2Size) {
            uint32_t rows = constInfo.blockSize - (curS2 & paBlockMask);
            if (copied + rows > info.pairKVCopyS2Size) {
                rows = info.pairKVCopyS2Size - copied;
            }
            uint64_t base = GetNzBlockBase(info, curS2, headBytes, kvHeadNum);
            if (likely(rows == S2_BASE_SIZE)) {
                DataCopy(kvL1Tensor[l1BaseOffset + copied * C0_BYTES], gmTensor[base], kvNzFullTileParams);
            } else {
                DataCopyParams intriParams;
                intriParams.blockCount = PA_NZ_D1_PLANES;           // d1 段数 (D/64)
                intriParams.blockLen = rows;                        // 每段 rows 个 32B 块 (每 token 一块)
                intriParams.dstStride = S2_BASE_SIZE * 2U - rows;   // L1 半平面距 (块)
                intriParams.srcStride = constInfo.blockSize - rows; // GM 段间跳 d1 平面
                DataCopy(kvL1Tensor[l1BaseOffset + copied * C0_BYTES], gmTensor[base], intriParams);
            }
            copied += rows;
            curS2 += rows;
        }
    }

    // K/V 共用: PA 时按 block 边界分块查表, 非 PA 时按 TND/BNSD 整块 ND2NZ
    __aicore__ inline void CopyKvGmToL1(const CubeRunInfo& info, const GlobalTensor<DATA_T>& kvGm)
    {
        uint64_t l1BaseOffset = kvBufId * (MemLayout::L1_KV_SLOT_SIZE / sizeof(DATA_T));
        kvNd2NzParams.nValue = info.pairKVCopyS2Size;
        if constexpr (PAGE_ATTENTION) {
            if (constInfo.paLayoutType == PA_LAYOUT_NZ) {
                CopyKvNzGmToL1(info, kvGm, l1BaseOffset);
                return;
            }
            // 按 block 边界分块 ND2NZ, 每块查一次表; L1 行偏移 = copied*32 (每 token 行 64B=2*C0)
            uint32_t copied = 0;
            uint32_t curS2 = info.s2Idx;
            while (copied < info.pairKVCopyS2Size) {
                uint32_t rows = constInfo.blockSize - (curS2 & paBlockMask);
                if (copied + rows > info.pairKVCopyS2Size) {
                    rows = info.pairKVCopyS2Size - copied;
                }
                Nd2NzParams chunkParams = kvNd2NzParams; // 局部参数, 防跨异步指令重排
                chunkParams.nValue = rows;
                uint64_t gmOffset = GetKvBlockBase(info, curS2, kvGmStrideB, kvGmStrideN2, kvGmStrideS2);
                DataCopy(kvL1Tensor[l1BaseOffset + copied * C0_BYTES], kvGm[gmOffset], chunkParams);
                copied += rows;
                curS2 += rows;
            }
            return;
        }
        uint64_t gmOffset;
        if constexpr (KV_TND) {
            gmOffset = (kvSeqLensTool.cuSeqLensParser.GetTBase(info.bIdx) + info.s2Idx) * kvGmStrideS2 +
                       info.kvHeadIdx * kvGmStrideN2;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::BNSD) {
            gmOffset = info.bIdx * kvGmStrideB + info.kvHeadIdx * kvGmStrideN2 + info.s2Idx * kvGmStrideS2;
        }
        DataCopy(kvL1Tensor[l1BaseOffset], kvGm[gmOffset], kvNd2NzParams);
    }

    // copy query scale with full s1g
    __aicore__ inline void CopyQScaleGmToL1(const CubeRunInfo& info)
    {
        if constexpr (Q_TND) { // TND 统一 N2TGD (G=1 含内): fixed n2 的 (t,g) 行 GM 连续, 单次 Dn2Nz
            CopyQScaleGmToL1S1G(info);
            return;
        }
        qScaleDn2NzParams.dValue = info.actMSize;
        uint64_t gmOffset =
            info.bIdx * qScaleGmStrideB + info.n2Idx * qScaleGmStrideN2 + info.gS1Idx * qScaleGmStrideS1;
        GlobalTensor<bfloat16_t> gmTensorCast;
        gmTensorCast.SetGlobalBuffer((__gm__ bfloat16_t*)(queryScaleGm[gmOffset].GetPhyAddr()));
        DataCopy(qDescaleL1Tensor.template ReinterpretCast<bfloat16_t>(), gmTensorCast, qScaleDn2NzParams);
    }

    // S1G qscale: layout_q_descale=N2TGD (N2,T,G,4B) — fixed n2 的 (t,g) 行 GM 连续 (4B/行)。
    // L1 布局: nValue=2, dstNzC0Stride=dScaleHalf, dstNzNStride=1
    __aicore__ inline void CopyQScaleGmToL1S1G(const CubeRunInfo& info)
    {
        uint32_t dScaleHalf = constInfo.dSize / MXFP_GROUP_SIZE / 2; // bf16 视图列单位 (2B)
        qScaleDn2NzParams.dnNum = 1;
        qScaleDn2NzParams.nValue = dScaleHalf;
        qScaleDn2NzParams.dValue = info.actMSize;
        qScaleDn2NzParams.srcDValue = dScaleHalf;
        qScaleDn2NzParams.srcDnMatrixStride = 0;
        qScaleDn2NzParams.dstNzC0Stride = dScaleHalf;
        qScaleDn2NzParams.dstNzNStride = 1;
        qScaleDn2NzParams.dstNzMatrixStride = 0;
        uint64_t gmOffset = (static_cast<uint64_t>(constInfo.t1Size) * constInfo.gSize * info.n2Idx +
                             qSeqLensTool.cuSeqLensParser.GetTBase(info.bIdx) * constInfo.gSize + info.gS1Idx) *
                            qScaleGmStrideN2;
        GlobalTensor<bfloat16_t> gmTensorCast;
        gmTensorCast.SetGlobalBuffer((__gm__ bfloat16_t*)(queryScaleGm[gmOffset].GetPhyAddr()));
        DataCopy(qDescaleL1Tensor.template ReinterpretCast<bfloat16_t>(), gmTensorCast, qScaleDn2NzParams);
    }

    // copy key scale with full s2
    __aicore__ inline void CopyKScaleGmToL1(const CubeRunInfo& info)
    {
        uint32_t offset = kvBufId * (MemLayout::L1_KV_DESCALE_SLOT_SIZE / sizeof(SCALE_T));
        kScaleDn2NzParams.dValue = info.pairKVCopyS2Size;
        if constexpr (PAGE_ATTENTION) {
            if (constInfo.paLayoutType == PA_LAYOUT_NZ) {
                // PA_NZ k_descale: (Bn, N, Bs/16, 2, 16, 2); 源 cell (t16, d3) 32B 连续, t16 主序与
                // 消费端 MTE1 MX (xStep=tokens/16, srcStride=2 块) 一致 → 每 chunk 连续 slab 直拷
                uint32_t copied = 0;
                uint32_t curS2 = info.s2Idx;
                uint32_t kvHeadNum = kvHeadNumCached; // N_kv
                uint64_t headBytes = static_cast<uint64_t>(constInfo.blockSize) * K_SCALE_ROW_BYTES_D128;
                while (copied < info.pairKVCopyS2Size) {
                    uint32_t rows = constInfo.blockSize - (curS2 & paBlockMask);
                    if (copied + rows > info.pairKVCopyS2Size) {
                        rows = info.pairKVCopyS2Size - copied;
                    }
                    uint32_t blockIdxInBatch = curS2 >> paBlockShift;
                    uint64_t blockIdx = static_cast<uint64_t>(
                        blockTableGm.GetValue(info.bIdx * constInfo.maxBlockNumPerBatch + blockIdxInBatch));
                    uint64_t src = blockIdx * headBytes * kvHeadNum + info.kvHeadIdx * headBytes +
                                   ((curS2 & paBlockMask) >> FRACTAL_M_SHIFT) * PA_NZ_KSCALE_CELL_BYTES;
                    // 消费端以 16-token cell 为单位读 k_descale: 末块不足 16 行也要整 cell 拷入,
                    // 否则尾部 token 读到上一轮残留 scale.
                    uint32_t cellRows = AlignUp16(rows);
                    uint32_t curInBlock = curS2 & paBlockMask;
                    uint32_t availInBlock = constInfo.blockSize - (curInBlock & ~(FRACTAL_M_SIZE - 1U));
                    if (cellRows > availInBlock) {
                        cellRows = availInBlock;
                    }
                    DataCopy(kvDescaleL1Tensor[offset + (copied >> FRACTAL_M_SHIFT) * PA_NZ_KSCALE_CELL_BYTES],
                             keyScaleGm[src], (cellRows >> FRACTAL_M_SHIFT) * PA_NZ_KSCALE_CELL_BYTES);
                    copied += rows;
                    curS2 += rows;
                }
                return;
            }
            uint32_t copied = 0;
            uint32_t curS2 = info.s2Idx;
            while (copied < info.pairKVCopyS2Size) {
                uint32_t rows = constInfo.blockSize - (curS2 & paBlockMask);
                if (copied + rows > info.pairKVCopyS2Size) {
                    rows = info.pairKVCopyS2Size - copied;
                }
                Dn2NzParams chunkParams = kScaleDn2NzParams; // 局部参数, 防跨异步指令重排
                chunkParams.dValue = rows;
                uint64_t gmOffset = GetKvBlockBase(info, curS2, kScaleGmStrideB, kScaleGmStrideN2, kScaleGmStrideS2);
                GlobalTensor<bfloat16_t> gmTensorCast;
                gmTensorCast.SetGlobalBuffer((__gm__ bfloat16_t*)(keyScaleGm[gmOffset].GetPhyAddr()));
                DataCopy(
                    kvDescaleL1Tensor[offset + copied * K_SCALE_ROW_BYTES_D128].template ReinterpretCast<bfloat16_t>(),
                    gmTensorCast, chunkParams);
                copied += rows;
                curS2 += rows;
            }
            return;
        }
        uint64_t gmOffset = 0; // 未支持组合兜底
        if constexpr (KV_TND) {
            gmOffset = (kvSeqLensTool.cuSeqLensParser.GetTBase(info.bIdx) + info.s2Idx) * kScaleGmStrideS2 +
                       info.kvHeadIdx * kScaleGmStrideN2;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::BNSD) {
            gmOffset = info.bIdx * kScaleGmStrideB + info.kvHeadIdx * kScaleGmStrideN2 + info.s2Idx * kScaleGmStrideS2;
        }
        GlobalTensor<bfloat16_t> gmTensorCast;
        gmTensorCast.SetGlobalBuffer((__gm__ bfloat16_t*)(keyScaleGm[gmOffset].GetPhyAddr()));
        DataCopy(kvDescaleL1Tensor[offset].template ReinterpretCast<bfloat16_t>(), gmTensorCast, kScaleDn2NzParams);
    }

    __aicore__ inline void LoadQToL0(const CubeRunInfo& info)
    {
        const uint32_t mBlocksAlign128 = info.actMSizeAlign128 >> FRACTAL_M_SHIFT;
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = 0;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = mBlocksAlign128;
        loadData2DParamsA.kStep = constInfo.dSize / GetBlockElemCnt<QUANT_T>();
        loadData2DParamsA.srcStride = loadData2DParamsA.mStep;
        loadData2DParamsA.dstStride = loadData2DParamsA.mStep;
        loadData2DParamsA.ifTranspose = false;

        LoadData2DMxParams loadData2DMxParamsA;
        loadData2DMxParamsA.xStartPosition = 0;
        loadData2DMxParamsA.yStartPosition = 0;
        loadData2DMxParamsA.xStep = mBlocksAlign128;
        loadData2DMxParamsA.yStep = loadData2DParamsA.kStep;
        loadData2DMxParamsA.srcStride = loadData2DMxParamsA.yStep;
        loadData2DMxParamsA.dstStride = loadData2DMxParamsA.yStep;

        if constexpr (IS_ND) {
            // ND: Q 作 A 操作数 (m=M, k=D); L1 平面行距固定 actMSizeAlign128
            const uint32_t ndMBlocks = AlignUp16(info.actMSize) >> FRACTAL_M_SHIFT;
            loadData2DParamsA.mStep = ndMBlocks;
            loadData2DParamsA.srcStride = mBlocksAlign128;
            loadData2DParamsA.dstStride = ndMBlocks;
            loadData2DMxParamsA.xStep = ndMBlocks;
            uint32_t qkL0AOffset = qkL0abBufId * (MemLayout::QK_L0A_SLOT_SIZE / sizeof(DATA_T));
            LoadData(qkL0ATensor[qkL0AOffset].ReinterpretCast<QUANT_T>(), qL1Tensor.ReinterpretCast<QUANT_T>(),
                     qDescaleL1Tensor, loadData2DParamsA, loadData2DMxParamsA);
            return;
        }
        uint32_t qkL0BOffset = qkL0abBufId * (MemLayout::QK_L0B_SLOT_SIZE / sizeof(DATA_T));
        LoadData(qkL0BTensor[qkL0BOffset].ReinterpretCast<QUANT_T>(), qL1Tensor.ReinterpretCast<QUANT_T>(),
                 qDescaleL1Tensor, loadData2DParamsA, loadData2DMxParamsA);
    }

    __aicore__ inline void LoadKToL0(const CubeRunInfo& info, uint32_t subLoop, uint32_t actS2SizeAlign)
    {
        uint32_t mStart = (info.prefetched ? (S2_BASE_SIZE >> FRACTAL_M_SHIFT) : 0U) +
                          subLoop * (QK_L0_S2_SPLIT_SIZE >> FRACTAL_M_SHIFT);
        uint32_t mStep = actS2SizeAlign >> FRACTAL_M_SHIFT;
        loadKParamsA.mStartPosition = mStart;
        loadKParamsA.mStep = mStep;
        loadKParamsA.dstStride = mStep;
        loadKParamsMx.xStartPosition = mStart;
        loadKParamsMx.xStep = mStep;

        uint32_t kL1Offset = kDataBufId * (MemLayout::L1_KV_SLOT_SIZE / sizeof(DATA_T));
        uint32_t kScaleL1Offset = kDataBufId * (MemLayout::L1_KV_DESCALE_SLOT_SIZE / sizeof(SCALE_T));
        if constexpr (IS_ND) {
            // ND: K 作 B 操作数 (k=D, n=s2), L1 分形与 DN 的 A 操作数一致
            uint32_t qkL0BOffset = qkL0abBufId * (MemLayout::QK_L0B_SLOT_SIZE / sizeof(DATA_T));
            LoadData(qkL0BTensor[qkL0BOffset].ReinterpretCast<QUANT_T>(),
                     kvL1Tensor[kL1Offset].ReinterpretCast<QUANT_T>(), kvDescaleL1Tensor[kScaleL1Offset], loadKParamsA,
                     loadKParamsMx);
            return;
        }
        uint32_t qkL0AOffset = qkL0abBufId * (MemLayout::QK_L0A_SLOT_SIZE / sizeof(DATA_T));
        LoadData(qkL0ATensor[qkL0AOffset].ReinterpretCast<QUANT_T>(), kvL1Tensor[kL1Offset].ReinterpretCast<QUANT_T>(),
                 kvDescaleL1Tensor[kScaleL1Offset], loadKParamsA, loadKParamsMx);
    }

    __aicore__ inline void MatmulQK(const CubeRunInfo& info, uint32_t actS2Size)
    {
        if constexpr (IS_ND) {
            mmadQKParams.m = AlignUp16(info.actMSize);
            mmadQKParams.n = actS2Size;
        } else {
            mmadQKParams.m = actS2Size;
            mmadQKParams.n = info.actMSizeAlign128;
        }
        uint32_t qkL0AOffset = qkL0abBufId * (MemLayout::QK_L0A_SLOT_SIZE / sizeof(DATA_T));
        uint32_t qkL0BOffset = qkL0abBufId * (MemLayout::QK_L0B_SLOT_SIZE / sizeof(DATA_T));
        uint32_t qkL0COffset = qkL0cBufId * (MemLayout::QK_L0C_SLOT_SIZE / sizeof(COMPUTE_T));
        Mmad(qkL0CTensor[qkL0COffset], qkL0ATensor[qkL0AOffset].ReinterpretCast<QUANT_T>(),
             qkL0BTensor[qkL0BOffset].ReinterpretCast<QUANT_T>(), mmadQKParams);
    }

    __aicore__ inline void FixpipeMm1(const CubeRunInfo& info, uint32_t subLoop, uint32_t actS2Size,
                                      uint32_t actS2SizeAlign)
    {
        uint32_t qkL0COffset = qkL0cBufId * (MemLayout::QK_L0C_SLOT_SIZE / sizeof(COMPUTE_T));
        uint32_t pingPongIdx = (info.loop >> 1U) & 1U;
        if constexpr (IS_ND) {
            // ND: L0C 为 [m=M][n=s2], 行主序写 [actM 行][s2] 到 UB, 块 = 32KB (行距 128 half)
            fixpipeMm1Params.nSize = static_cast<uint16_t>(actS2SizeAlign);
            fixpipeMm1Params.mSize = static_cast<uint16_t>(info.actMSize);
            fixpipeMm1Params.srcStride = static_cast<uint16_t>(AlignUp16(info.actMSize));
            fixpipeMm1Params.dstStride = QK_L0_S2_SPLIT_SIZE;
            fixpipeMm1Params.subBlockId = info.loop & 1U;
            fixpipeMm1Params.params.srcNdStride = static_cast<uint16_t>(AlignUp2(actS2Size));
            fixpipeMm1Params.params.dstNdStride = QK_L0_S2_SPLIT_SIZE;
            uint32_t ubOffset = (pingPongIdx * AIV_SUB_BLOCK_NUM + subLoop) * ND_S_CHUNK_ELEMS;
            Fixpipe<half, COMPUTE_T, CFG_ROW_MAJOR_UB>(mm1ResUB[ubOffset], qkL0CTensor[qkL0COffset], fixpipeMm1Params);
            return;
        }
        fixpipeMm1Params.nSize = AlignUp8(info.actMSizeAlign128);
        fixpipeMm1Params.mSize = AlignUp2(actS2Size);
        fixpipeMm1Params.srcStride = AlignUp16(actS2Size);
        fixpipeMm1Params.subBlockId = info.loop & 1U;
        fixpipeMm1Params.params.srcNdStride = AlignUp2(actS2Size);

        uint32_t ubOffset = subLoop * QK_L0_S2_SPLIT_SIZE * S2_BASE_SIZE;
        Fixpipe<half, COMPUTE_T, CFG_ROW_MAJOR_UB>(mm1ResUB[pingPongIdx * M_BASE_SIZE + ubOffset],
                                                   qkL0CTensor[qkL0COffset], fixpipeMm1Params);
    }

    __aicore__ inline void CopyVScaleGmToL1(const CubeRunInfo& info)
    {
        uint32_t offset = kvBufId * (MemLayout::L1_KV_DESCALE_SLOT_SIZE / sizeof(SCALE_T));
        uint32_t groupCnt = AlignUp64(info.pairKVCopyS2Size) >> V_SCALE_GROUP_SHIFT;
        vScaleNd2NzParams.nValue = groupCnt;
        if constexpr (PAGE_ATTENTION) {
            if (constInfo.paLayoutType == PA_LAYOUT_NZ) {
                // PA_NZ v_descale: (Bn, N, D/16, Bs/64, 16, 2); 源 (d3, tg) 均为 32B 连续块,
                // L1 目标为 (tg + 8*d3) 个 C0 → 一次 blockCount=8 的搬运覆盖全部 d3 平面
                uint32_t copied = 0;
                uint32_t curS2 = info.s2Idx;
                uint64_t headBytes = static_cast<uint64_t>(constInfo.blockSize) * K_SCALE_ROW_BYTES_D128;
                uint32_t groupsPerBlock = 1U << (paBlockShift - V_SCALE_GROUP_SHIFT); // blockSize / 64
                while (copied < groupCnt) {
                    uint32_t chunkGroups = groupsPerBlock - ((curS2 >> V_SCALE_GROUP_SHIFT) & (groupsPerBlock - 1U));
                    if (copied + chunkGroups > groupCnt) {
                        chunkGroups = groupCnt - copied;
                    }
                    uint32_t blockIdxInBatch = curS2 >> paBlockShift;
                    uint64_t blockIdx = static_cast<uint64_t>(
                        blockTableGm.GetValue(info.bIdx * constInfo.maxBlockNumPerBatch + blockIdxInBatch));
                    uint64_t blockBase = blockIdx * headBytes * kvHeadNumCached + info.kvHeadIdx * headBytes;
                    uint32_t bsIdx = (curS2 & paBlockMask) >> V_SCALE_GROUP_SHIFT;
                    DataCopyParams vScaleParams;
                    vScaleParams.blockCount = PA_NZ_VSCALE_D3_PLANES;      // d3 = D/16 平面数, 每平面 tg 组 32B
                    vScaleParams.blockLen = chunkGroups;                   // 每平面本 chunk 的组数
                    vScaleParams.srcStride = groupsPerBlock - chunkGroups; // 源平面间距 (组)
                    vScaleParams.dstStride = PA_NZ_VSCALE_D3_PLANES - chunkGroups; // L1 相邻 d3 平面间隔 8 个 C0
                    DataCopy(kvDescaleL1Tensor[offset + copied * C0_BYTES], valueScaleGm[blockBase + bsIdx * C0_BYTES],
                             vScaleParams);
                    copied += chunkGroups;
                    curS2 += chunkGroups << V_SCALE_GROUP_SHIFT;
                }
                return;
            }
            // v_descale 行 = 64-token 组(组不跨块), 每组占 L1 2D 字节
            uint32_t copied = 0;
            uint32_t curS2 = info.s2Idx;
            uint32_t groupsPerBlock = 1U << (paBlockShift - V_SCALE_GROUP_SHIFT); // blockSize / 64
            while (copied < groupCnt) {
                uint32_t chunkGroups = groupsPerBlock - ((curS2 >> V_SCALE_GROUP_SHIFT) & (groupsPerBlock - 1U));
                if (copied + chunkGroups > groupCnt) {
                    chunkGroups = groupCnt - copied;
                }
                Nd2NzParams chunkParams = vScaleNd2NzParams; // 局部参数, 防跨异步指令重排
                chunkParams.nValue = chunkGroups;
                uint32_t blockIdxInBatch = curS2 >> paBlockShift;
                uint32_t bsIdx = (curS2 & paBlockMask) >> V_SCALE_GROUP_SHIFT;
                uint64_t blockIdx = static_cast<uint64_t>(
                    blockTableGm.GetValue(info.bIdx * constInfo.maxBlockNumPerBatch + blockIdxInBatch));
                uint64_t gmOffset =
                    blockIdx * vScaleGmStrideB + info.kvHeadIdx * vScaleGmStrideN2 + bsIdx * vScaleGmStrideS2;
                GlobalTensor<bfloat16_t> gmTensorCast;
                gmTensorCast.SetGlobalBuffer((__gm__ bfloat16_t*)(valueScaleGm[gmOffset].GetPhyAddr()));
                DataCopy(kvDescaleL1Tensor[offset + copied * C0_BYTES].template ReinterpretCast<bfloat16_t>(),
                         gmTensorCast, chunkParams);
                copied += chunkGroups;
                curS2 += chunkGroups << V_SCALE_GROUP_SHIFT;
            }
            return;
        }
        uint64_t gmOffset = 0; // 未支持组合兜底
        if constexpr (KV_TND) {
            // v_descale 按各自长度拼接: 起点 = Σ_{i<b} ceil(len_i/64),
            // len_i 取 cu 差分(物理打包长度), 与 descale 分配口径一致.
            uint64_t vScaleTBase = 0;
            for (uint32_t i = 0; i < info.bIdx; i++) {
                // 物理打包长度(cu 差分), 与 v_descale 分配口径一致
                uint64_t lenI =
                    kvSeqLensTool.cuSeqLensParser.GetTBase(i + 1) - kvSeqLensTool.cuSeqLensParser.GetTBase(i);
                vScaleTBase += (lenI + V_SCALE_GROUP_SIZE - 1U) >> V_SCALE_GROUP_SHIFT;
            }
            gmOffset = (vScaleTBase + (info.s2Idx >> V_SCALE_GROUP_SHIFT)) * vScaleGmStrideS2 +
                       info.kvHeadIdx * vScaleGmStrideN2;
        } else if constexpr (LAYOUT_KV == QFA_LAYOUT::BNSD) {
            gmOffset = info.bIdx * vScaleGmStrideB + info.kvHeadIdx * vScaleGmStrideN2 +
                       (info.s2Idx >> V_SCALE_GROUP_SHIFT) * vScaleGmStrideS2;
        }
        GlobalTensor<bfloat16_t> gmTensorCast;
        gmTensorCast.SetGlobalBuffer((__gm__ bfloat16_t*)(valueScaleGm[gmOffset].GetPhyAddr()));
        DataCopy(kvDescaleL1Tensor[offset].template ReinterpretCast<bfloat16_t>(), gmTensorCast, vScaleNd2NzParams);
    }

    __aicore__ inline void LoadPToL0(const CubeRunInfo& info)
    {
        const uint32_t mBlocksAlign128 = info.actMSizeAlign128 >> FRACTAL_M_SHIFT;
        const uint32_t s2Align64Groups = AlignUp64(info.actSingleLoopS2SizeAlign64) >> V_SCALE_GROUP_SHIFT;
        LoadData2DParamsV2 loadData2DParamsB;
        loadData2DParamsB.mStartPosition = 0;
        loadData2DParamsB.kStartPosition = 0;
        loadData2DParamsB.mStep = AlignUp16(info.actSingleLoopS2SizeAlign64) >> FRACTAL_M_SHIFT;
        loadData2DParamsB.kStep = info.actMSizeAlign128 / GetBlockElemCnt<QUANT_T>();

        loadData2DParamsB.srcStride = loadData2DParamsB.mStep;
        loadData2DParamsB.dstStride =
            AttentionCommon::Align((uint32_t)info.actMSizeAlign128, (uint32_t)GetBlockElemCnt<QUANT_T>()) >>
            FRACTAL_M_SHIFT;
        loadData2DParamsB.ifTranspose = true;

        LoadData2DMxParams load2DMxParamsB;
        load2DMxParamsB.xStartPosition = 0;
        load2DMxParamsB.yStartPosition = 0;
        load2DMxParamsB.xStep = mBlocksAlign128;
        load2DMxParamsB.yStep = s2Align64Groups;
        load2DMxParamsB.srcStride = PSCALE_SRC_STRIDE;
        load2DMxParamsB.dstStride = load2DMxParamsB.yStep;

        if constexpr (IS_ND) {
            // ND: P 在 L1 为 [s2/64 平面][M 行][32B], 与 Q 同构直接作 B 操作数 (k=s2, n=M)
            // 源: P 槽只装真实 M 行(16 行对齐), 目的: L0B 仍按 128 列分形排布, dstStride 保持 128/16=8
            const uint32_t ndMBlocks = AlignUp16(info.actMSize) >> FRACTAL_M_SHIFT;
            loadData2DParamsB.mStep = ndMBlocks;
            loadData2DParamsB.kStep = s2Align64Groups;
            loadData2DParamsB.srcStride = ndMBlocks;
            loadData2DParamsB.dstStride = mBlocksAlign128;
            loadData2DParamsB.ifTranspose = false;
        }

        uint32_t pvL0BOffset = pvL0abBufId * (MemLayout::PV_L0B_SLOT_SIZE / sizeof(DATA_T));
        uint32_t pL1Offset = (info.loop % L1_P_BUFCNT) * (MemLayout::L1_P_SLOT_SIZE / sizeof(DATA_T));
        uint32_t pScaleL1Offset = (info.loop % L1_P_BUFCNT) * (MemLayout::L1_P_DESCALE_SLOT_SIZE / sizeof(SCALE_T));

        LoadData(pvL0BTensor[pvL0BOffset].ReinterpretCast<QUANT_T>(), pL1Tensor[pL1Offset].ReinterpretCast<QUANT_T>(),
                 pDescaleL1Tensor[pScaleL1Offset], loadData2DParamsB, load2DMxParamsB);
    }

    __aicore__ inline void LoadVToL0(const CubeRunInfo& info)
    {
        const uint32_t dBlocks = AlignUp16(constInfo.dSize) >> FRACTAL_M_SHIFT;
        LoadData2DParamsV2 loadData2DParamsA;
        loadData2DParamsA.mStartPosition = info.prefetched ? (S2_BASE_SIZE >> FRACTAL_M_SHIFT) : 0U;
        loadData2DParamsA.kStartPosition = 0;
        loadData2DParamsA.mStep = info.actSingleLoopS2SizeAlign64 >> FRACTAL_M_SHIFT;
        loadData2DParamsA.kStep = constInfo.dSize / GetBlockElemCnt<QUANT_T>();

        loadData2DParamsA.srcStride = (S2_BASE_SIZE * 2U) >> FRACTAL_M_SHIFT;
        loadData2DParamsA.dstStride = dBlocks + 1U;
        loadData2DParamsA.ifTranspose = true;

        LoadData2DMxParams load2DMxParamsA;
        load2DMxParamsA.xStartPosition = 0;
        load2DMxParamsA.yStartPosition = info.prefetched ? (S2_BASE_SIZE >> V_SCALE_GROUP_SHIFT) : 0U;
        load2DMxParamsA.xStep = dBlocks;
        load2DMxParamsA.yStep =
            (info.actSingleLoopS2SizeAlign64 + GetBlockElemCnt<QUANT_T>() - 1U) / GetBlockElemCnt<QUANT_T>();
        load2DMxParamsA.srcStride = (S2_BASE_SIZE * 2U) >> V_SCALE_GROUP_SHIFT;
        load2DMxParamsA.dstStride = load2DMxParamsA.yStep;

        uint32_t pvL0AOffset = pvL0abBufId * (MemLayout::PV_L0A_SLOT_SIZE / sizeof(DATA_T));
        uint32_t vL1Offset = vDataBufId * (MemLayout::L1_KV_SLOT_SIZE / sizeof(DATA_T));

        uint32_t vScaleL1Offset = vDataBufId * (MemLayout::L1_KV_DESCALE_SLOT_SIZE / sizeof(SCALE_T));
        LoadData(pvL0ATensor[pvL0AOffset].ReinterpretCast<QUANT_T>(), kvL1Tensor[vL1Offset].ReinterpretCast<QUANT_T>(),
                 kvDescaleL1Tensor[vScaleL1Offset], loadData2DParamsA, load2DMxParamsA);
    }

    __aicore__ inline void MatmulPV(const CubeRunInfo& info)
    {
        MmadParams mmadParams;
        mmadParams.m = constInfo.dSize + FRACTAL_M_SIZE;
        mmadParams.n = info.actMSizeAlign128;
        mmadParams.k = info.actSingleLoopS2SizeAlign64;
        mmadParams.cmatrixInitVal = info.isC2Sync;
        mmadParams.cmatrixSource = false;
        mmadParams.disableGemv = true;
        uint32_t pvL0AOffset = pvL0abBufId * (MemLayout::PV_L0A_SLOT_SIZE / sizeof(DATA_T));
        uint32_t pvL0BOffset = pvL0abBufId * (MemLayout::PV_L0B_SLOT_SIZE / sizeof(DATA_T));
        uint32_t pvL0COffset = pvL0cBufId * (MemLayout::PV_L0C_SLOT_SIZE / sizeof(COMPUTE_T));
        Mmad(pvL0CTensor[pvL0COffset], pvL0ATensor[pvL0AOffset].ReinterpretCast<QUANT_T>(),
             pvL0BTensor[pvL0BOffset].ReinterpretCast<QUANT_T>(), mmadParams);
    }

    __aicore__ inline void FixpipeMm2(const CubeRunInfo& info)
    {
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.nSize = AlignUp8(info.actMSizeAlign128);
        fixpipeParams.mSize = constInfo.dSize + 1U;
        fixpipeParams.srcStride = constInfo.dSize + FRACTAL_M_SIZE;
        fixpipeParams.dstStride = S1_SUB_BLOCK_SIZE; // mmResUb上两行之间的间隔，单位：element
        fixpipeParams.quantPre = QuantMode_t::NoQuant;
        fixpipeParams.dualDstCtl = 2; // N=128 恒按 64+64 拆给两个 AIV，ND(actM<=64) 落在 subblock0
        fixpipeParams.subBlockId = 0;

        uint32_t pvL0COffset = pvL0cBufId * (MemLayout::PV_L0C_SLOT_SIZE / sizeof(COMPUTE_T));
        Fixpipe<COMPUTE_T, COMPUTE_T, CFG_ROW_MAJOR_UB>(mm2ResUB, pvL0CTensor[pvL0COffset], fixpipeParams);
    }
};

} // namespace QFA_KERNEL
#endif
