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
 * \file flash_attn_block_cube_nd_arch92.h
 * \brief FANoQuantGqaBlockCubeNd
 */
#ifndef FLASH_ATTN_BLOCK_CUBE_ND_ARCH92_H_
#define FLASH_ATTN_BLOCK_CUBE_ND_ARCH92_H_

#include <cstddef>
#include "../utils/flash_attn_type.h"
#include "utils/std/algorithm.h"
#include "../../../common/op_kernel/memcopy/attn_copy_gm_to_l1.h"
#include "../../../common/op_kernel/const_def.h"
#include "../../../common/op_kernel/arch_info.h"

namespace FlashAttnKernel {

template <typename FA_T>
class FANoQuantGqaBlockCubeNd {
public:
    using INPUT_T = typename FA_T::inputType;
    using OUTPUT_T = typename FA_T::outputType;
    static constexpr uint32_t singleM = static_cast<uint32_t>(FA_T::mBaseSize);
    static constexpr uint32_t baseM = FA_T::baseM;
    static constexpr uint32_t singleS2 = static_cast<uint32_t>(FA_T::s2BaseSize);
    static constexpr uint32_t baseS2 = FA_T::baseS2;
    static constexpr uint32_t singleD = static_cast<uint32_t>(FA_T::dBaseSize);
    static constexpr uint32_t baseD = FA_T::baseD;
    static constexpr uint32_t singleDv = static_cast<uint32_t>(FA_T::dVBaseSize);
    static constexpr uint32_t baseDv = FA_T::baseDv;
    static_assert(baseD > 0 && baseD <= singleD && baseD % 16U == 0 && baseDv > 0 && baseDv <= singleDv &&
                      baseDv % 16U == 0,
                  "invalid ND D/Dv tile");
    static constexpr FA_LAYOUT LAYOUT_T = FA_T::qLayout;
    static constexpr FA_LAYOUT LAYOUT_KV = FA_T::kvLayout;
    static constexpr FA_LAYOUT LAYOUT_OUT = FA_T::attnOutLayout;
    static constexpr bool PAGE_ATTENTION = FA_T::pageAttention;

    static constexpr uint32_t UNITFLAG_ENABLE = 2U;
    static constexpr uint32_t UNITFLAG_EN_OUTER_LAST = 3U;
    static constexpr FixpipeConfig FIXPIPE_ROW_MAJOR_UB = {CO2Layout::ROW_MAJOR, true};

    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using MM_T = float;

    using ConstInfoX = ConstInfo_t;
    const ConstInfoX& constInfo_;

    using SEQLEN_T = uint32_t;
    SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool_;
    SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool_;

    static constexpr GmFormat Q_FORMAT = GetQueryGmFormat<LAYOUT_T>();
    static constexpr GmFormat KV_FORMAT = GetKVGmFormat<LAYOUT_KV, PAGE_ATTENTION>();
    using FaGmTensorQ = FaGmTensor<Q_T, Q_FORMAT, SEQLEN_T, IS_TND<LAYOUT_T>()>;
    using FaGmTensorKV = FaGmTensor<KV_T, KV_FORMAT, SEQLEN_T, IS_TND<LAYOUT_KV>()>;
    FaGmTensorQ queryGm_;
    FaGmTensorKV keyGm_;
    FaGmTensorKV valueGm_;
    CopyQueryGmToL1<Q_T, Q_FORMAT> copyQueryGmToL1_;
    CopyKvGmToL1<KV_T, KV_FORMAT> copyKvGmToL1_;
    GlobalTensor<int32_t> blockTableGm_;

    // 核间同步模式
    static constexpr uint64_t CROSS_CORE_SYNC_MODE = 4U;

    // Arch92 ND 核间同步 flagId 分配
    // 共享 UB（仅 config=4）时，MM1 和 MM2 共用三个槽位及对应的 flagId。
    // | config | MM1/MM2 flagId | L1 P flagId |
    // |--------|----------------|-------------|
    // | 4      | 0, 1, 2        | 4, 5, 6, 7  |
    //
    // 独立 UB 时，MM1 和 MM2 分别使用各自的槽位和 flagId。
    // | config      | MM1 flagId | MM2 flagId | L1 P flagId |
    // |-------------|------------|------------|-------------|
    // | 1           | 0, 1       | 2, 3       | 4, 5, 6     |
    // | 2, 5, 6, 11 | 0, 1       | 2          | 4, 5, 6     |
    // P 槽双向复用同一 flagId，MTE3 通知数据就绪，MTE1 通知槽位已释放。
    static constexpr uint32_t MM1_FLAG_BASE = 0U;
    static constexpr uint32_t MM2_FLAG_BASE = 2U;
    static constexpr uint32_t P_FLAG_BASE = 4U;

    static constexpr uint32_t CV_SLOTS = 3;

    // Cube 核内 Mutex ID 固定分区。MMAD 同时持有 L0A 和 L0B 的锁，两者不能共用 ID。
    // | Buffer | Mutex ID | 分配粒度 |
    // |--------|----------|----------|
    // | L1 Q   |  0 ~ 1   | 每槽     |
    // | L1 KV  |  2 ~ 5   | 每槽     |
    // | L0A    |  6 ~ 9   | 每组     |
    // | L0B    | 10 ~ 13  | 每槽     |
    static constexpr uint32_t Q_L1_BUFFER_ID0 = 0U;
    static constexpr uint32_t KV_L1_BUFFER_ID0 = 2U;
    static constexpr uint32_t L0A_BUFFER_ID0 = 6U;
    static constexpr uint32_t L0B_BUFFER_ID0 = 10U;

    // UB
    static constexpr uint32_t UB_MM1_RES_BUFCNT = FA_T::UB_MM1_RES_BUFCNT;
    static constexpr uint32_t UB_MM1_RES_BUF_BYTES = baseM * singleS2 * sizeof(MM_T);
    static constexpr uint32_t UB_MM2_RES_BUFCNT = FA_T::UB_MM2_RES_BUFCNT;
    static constexpr uint32_t UB_MM2_RES_BUF_BYTES = baseM * singleDv * sizeof(MM_T);
    LocalTensor<uint8_t> ubMm1ResBuffers_;
    LocalTensor<uint8_t> ubMm2ResBuffers_;
    // MM2 槽数为 0 时，与 MM1 共用 UB 和核间同步 ID。
    static constexpr bool MM_RES_SEPARATE_BMM2 = (UB_MM2_RES_BUFCNT != 0U);
    static constexpr uint32_t MM2_FLAG_ID0 = MM_RES_SEPARATE_BMM2 ? MM2_FLAG_BASE : MM1_FLAG_BASE;
    static constexpr uint32_t UB_MM1_RES_OFFSET = UB_MM2_RES_BUFCNT * UB_MM2_RES_BUF_BYTES;

    // L1
    static constexpr uint32_t L1_HALF_BYTES = 256U * 1024U;
    static constexpr uint32_t L1_TOTAL_BYTES = 2U * L1_HALF_BYTES;
    static constexpr uint32_t L1_SLOT_BYTES = 64U * 1024U;
    static constexpr uint32_t P_SLOT_BYTES = L1_SLOT_BYTES / 2U;

    // Arch92 ND 统一固定物理区域布局。左侧数字为相对 L1 起始地址的偏移，单位为 KiB。
    //          Bank 0 (0-256 KiB)                Bank 1 (256-512 KiB)
    //          +---------------------+           +---------------------+
    //       0  | Q1             (64) |      256  | Q0             (64) |
    //          +---------------------+           +---------------------+
    //      64  | P0 (32)   P2 (32)   |      320  | P1 (32)   P3 (32)   |
    //          +---------------------+           +---------------------+
    //     128  | KV0            (64) |      384  | KV1            (64) |
    //          +---------------------+           +---------------------+
    //     192  | KV2            (64) |      448  | KV3            (64) |
    //          +---------------------+           +---------------------+
    //     256                                512
    // 括号内为槽位容量。P2、P3 分别从 96、352 KiB 开始。
    // Q、KV 实际用量小于槽位容量时，空余空间保留，后续槽位的偏移不变。

    // P 和 KV 的偶数槽放在 Bank 0，奇数槽放在 Bank 1。三槽配置保留 P3 的空间。
    struct L1BankLayout {
        uint8_t qSlot[L1_SLOT_BYTES];
        uint8_t pSlots[2][P_SLOT_BYTES];
        uint8_t kvSlots[2][L1_SLOT_BYTES];
    };
    static_assert(sizeof(L1BankLayout) == L1_HALF_BYTES, "Each ND L1 bank must occupy 256 KiB");

    static constexpr uint32_t L1_P_HALF_OFFSET = static_cast<uint32_t>(offsetof(L1BankLayout, pSlots));
    static constexpr uint32_t L1_Q_HALF_OFFSET = static_cast<uint32_t>(offsetof(L1BankLayout, qSlot));
    static constexpr uint32_t L1_KV_HALF_OFFSET = static_cast<uint32_t>(offsetof(L1BankLayout, kvSlots));

    static __aicore__ inline constexpr uint32_t L1POffset(uint32_t slot)
    {
        return (slot % 2U) * L1_HALF_BYTES + L1_P_HALF_OFFSET + (slot / 2U) * P_SLOT_BYTES;
    }

    static __aicore__ inline constexpr uint32_t L1QOffset(uint32_t slot)
    {
        return (1U - slot) * L1_HALF_BYTES + L1_Q_HALF_OFFSET;
    }

    static __aicore__ inline constexpr uint32_t L1KvOffset(uint32_t slot)
    {
        return (slot % 2U) * L1_HALF_BYTES + L1_KV_HALF_OFFSET + (slot / 2U) * L1_SLOT_BYTES;
    }

    static constexpr uint32_t L1_P_BUFCNT = FA_T::L1_P_BUFCNT;
    static constexpr uint32_t L1_P_BUF_BYTES = baseM * singleS2 * sizeof(INPUT_T);
    static constexpr uint32_t L1_Q_BUFCNT = FA_T::L1_Q_BUFCNT;
    static constexpr uint32_t L1_Q_BUF_BYTES = singleM * singleD * sizeof(Q_T);
    static constexpr uint32_t L1_KV_BUFCNT = FA_T::L1_KV_BUFCNT;
    static constexpr uint32_t L1_KV_BUF_BYTES = baseS2 * AscendC::Std::max(singleD, singleDv) * sizeof(KV_T);
    LocalTensor<uint8_t> l1Buffers_;
    uint32_t qL1BufId_ = 0U;
    uint32_t kvL1BufId_ = 0U;

    // MM1 的 M/N/K 对应 M/S2/D，MM2 对应 M/Dv/S2。
    static constexpr uint32_t MM1_L0A_ELEMENTS = baseM * baseD;
    static constexpr uint32_t MM1_L0B_ELEMENTS = baseS2 * baseD;
    static constexpr uint32_t MM1_L0C_ELEMENTS = baseM * baseS2;
    static constexpr uint32_t MM2_L0A_ELEMENTS = baseM * baseS2;
    static constexpr uint32_t MM2_L0B_ELEMENTS = baseS2 * baseDv;
    static constexpr uint32_t MM2_L0C_ELEMENTS = baseM * baseDv;

    // 两次矩阵乘共享物理槽及同步 ID，槽间距取两阶段所需空间的较大值。
    static constexpr uint32_t L0A_BUF_BYTES = AscendC::Std::max(MM1_L0A_ELEMENTS, MM2_L0A_ELEMENTS) * sizeof(Q_T);
    static constexpr uint32_t L0B_BUF_BYTES = AscendC::Std::max(MM1_L0B_ELEMENTS, MM2_L0B_ELEMENTS) * sizeof(KV_T);
    static constexpr uint32_t L0C_BUF_BYTES = AscendC::Std::max(MM1_L0C_ELEMENTS, MM2_L0C_ELEMENTS) * sizeof(MM_T);
    static constexpr uint32_t L0A_BUFCNT = BUFFER_SIZE_BYTE_64K / L0A_BUF_BYTES;
    static constexpr uint32_t L0B_BUFCNT = BUFFER_SIZE_BYTE_64K / L0B_BUF_BYTES;
    static constexpr uint32_t L0C_BUFCNT = BUFFER_SIZE_BYTE_256K / L0C_BUF_BYTES;

    // L0A 按 K 分片轮转，每组包含 M_TILES 个物理槽，共用一把锁。L0B 按槽轮转。
    // BMM1/BMM2 的 M、N、K 循环使用编译期上界。编译器可优化循环控制，降低scalar开销。
    // 多块场景在循环内跳过无效分片，末块同步和 L0C、CV 槽位轮转仍按实际有效分片数处理。
    static constexpr uint32_t M_TILES = (singleM + baseM - 1U) / baseM;
    static constexpr uint32_t S2_TILES = (singleS2 + baseS2 - 1U) / baseS2;
    static constexpr uint32_t DV_TILES = (singleDv + baseDv - 1U) / baseDv;
    static constexpr uint32_t L0A_GROUP_CNT = L0A_BUFCNT / M_TILES;

    // 单 K 分片的任务也要跨调用轮转，避免反复使用同一 L0A 组。
    uint32_t aCursor_ = 0;
    uint32_t cvCursor_ = 0;
    uint32_t bCursor_ = 0;
    LocalTensor<uint8_t> l0ABuffers_;
    LocalTensor<uint8_t> l0BBuffers_;
    LocalTensor<uint8_t> l0CBuffers_;
    uint32_t l0cBufId_ = 0;

    __aicore__ inline FANoQuantGqaBlockCubeNd(ConstInfoX& constInfo, SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool,
                                              SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool)
        : constInfo_(constInfo),
          qSeqLensTool_(qSeqLensTool),
          kvSeqLensTool_(kvSeqLensTool){};

    __aicore__ inline void InitBlock(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                     __gm__ uint8_t* blockTable)
    {
        if constexpr (PAGE_ATTENTION) {
            blockTableGm_.SetGlobalBuffer((__gm__ int32_t*)blockTable);
        }

        InitQBuffer(constInfo_.bSize, constInfo_.n2Size, constInfo_.gSize, constInfo_.s1Size, constInfo_.dSize,
                    queryGm_, query);
        InitKVBuffer(constInfo_.bSize, constInfo_.s2Size, constInfo_.n2Size, constInfo_.blockSize, constInfo_.dSize,
                     keyGm_, key, constInfo_.keyBnStride, constInfo_.keyN2Stride);
        InitKVBuffer(constInfo_.bSize, constInfo_.s2Size, constInfo_.n2Size, constInfo_.blockSize, constInfo_.dSizeV,
                     valueGm_, value, constInfo_.valueBnStride, constInfo_.valueN2Stride);
    }

    static __aicore__ inline void CheckBufferCapacity()
    {
        // L1 固定分区，单槽不能侵入相邻区域，即使所有张量的总用量未超过 512 KiB。
        static_assert(L1_P_BUFCNT <= 4U && L1_P_BUF_BYTES <= P_SLOT_BYTES, "L1 P exceeds fixed slots");
        static_assert(L1_Q_BUFCNT <= 2U && L1_Q_BUF_BYTES <= L1_SLOT_BYTES, "L1 Q exceeds fixed slots");
        static_assert(L1_KV_BUFCNT <= 4U && L1_KV_BUF_BYTES <= L1_SLOT_BYTES, "L1 KV exceeds fixed slots");
        static_assert(L1KvOffset(3U) + L1_SLOT_BYTES <= L1_TOTAL_BYTES, "L1 layout exceeds 512 KiB");

        // L0A 至少容纳一组 M 分片，L0B 至少容纳一个可跨 M 复用的 B 块。
        static_assert(L0A_BUFCNT >= M_TILES, "Insufficient L0A buffers");
        static_assert(L0B_BUFCNT >= 1U, "Insufficient L0B buffers");

        // K 方向归约结束前，每个 (M, N) 分片都需要独立的 L0C 槽。MM1 和 MM2 复用同一空间。
        static_assert(M_TILES <= CV_SLOTS, "M tiles exceed shared CV slots");
        static_assert(L0C_BUFCNT >= M_TILES * AscendC::Std::max(S2_TILES, DV_TILES), "Insufficient L0C buffers");
    }

    __aicore__ inline void InitBuffers()
    {
        CheckBufferCapacity();

        /*--------------------------------------------UB--------------------------------------------*/
        ubMm1ResBuffers_ =
            LocalTensor<uint8_t>(TPosition::VECIN, UB_MM1_RES_OFFSET, UB_MM1_RES_BUFCNT * UB_MM1_RES_BUF_BYTES);
        if constexpr (MM_RES_SEPARATE_BMM2) {
            ubMm2ResBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, 0, UB_MM2_RES_BUFCNT * UB_MM2_RES_BUF_BYTES);
        } else {
            ubMm2ResBuffers_ = ubMm1ResBuffers_;
        }

        /*--------------------------------------------L1--------------------------------------------*/
        l1Buffers_ = LocalTensor<uint8_t>(TPosition::A1, 0U, L1_TOTAL_BYTES);

        /*--------------------------------------------L0--------------------------------------------*/
        l0ABuffers_ = LocalTensor<uint8_t>(TPosition::A2, 0U, BUFFER_SIZE_BYTE_64K);
        l0BBuffers_ = LocalTensor<uint8_t>(TPosition::B2, 0U, BUFFER_SIZE_BYTE_64K);
        l0CBuffers_ = LocalTensor<uint8_t>(TPosition::CO1, 0U, L0C_BUFCNT * L0C_BUF_BYTES);
    }

    __aicore__ inline void InitQBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize, uint32_t qSeqSize,
                                       uint32_t headDim, FaGmTensorQ& qGmTensor, __gm__ uint8_t* gm)
    {
        qGmTensor.gmTensor.SetGlobalBuffer((__gm__ Q_T*)gm);
        if constexpr (GmLayoutParams<Q_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_BNGSD) {
            qGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim, qSeqLensTool_.seqUsedParser);
        } else {
            qGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, qSeqLensTool_.cuSeqLensParser);
        }
    }

    __aicore__ inline void InitKVBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                        uint32_t kvCacheBlockSize, uint32_t headDim, FaGmTensorKV& kvGmTensor,
                                        __gm__ uint8_t* gm, uint64_t bnStride = 0, uint64_t n2Stride = 0)
    {
        kvGmTensor.gmTensor.SetGlobalBuffer((__gm__ KV_T*)gm);
        if (constInfo_.disableKvL2) {
            kvGmTensor.gmTensor.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }

        if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            kvGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm_,
                                             constInfo_.maxBlockNumPerBatch, bnStride, n2Stride);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_NZ) {
            uint32_t d0 = 32 / sizeof(KV_T);
            uint32_t d1 = headDim / d0;
            kvGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, d1, d0, blockTableGm_,
                                             constInfo_.maxBlockNumPerBatch, bnStride, n2Stride);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_BNSD) {
            kvGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim, kvSeqLensTool_.seqUsedParser);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_TND) {
            kvGmTensor.offsetCalculator.Init(n2Size, headDim, kvSeqLensTool_.cuSeqLensParser);
        }
    }

    __aicore__ inline void InitCrossCoreSync()
    {
        for (uint32_t p = 0; p < L1_P_BUFCNT; ++p) {
            const uint32_t pFlag = P_FLAG_BASE + p;
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pFlag);
        }
    }

    __aicore__ inline void UnInitCrossCoreSync()
    {
        for (uint32_t i = 0; i < UB_MM1_RES_BUFCNT; ++i) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(MM1_FLAG_BASE + i);
        }
        // Split-M shares the MM1 free flags with MM2.
        if constexpr (MM_RES_SEPARATE_BMM2) {
            for (uint32_t i = 0; i < UB_MM2_RES_BUFCNT; ++i) {
                CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(MM2_FLAG_ID0 + i);
            }
        }
    }

    __aicore__ inline void AllocEventID() {}
    __aicore__ inline void FreeEventID() {}

    __aicore__ inline void CopyQuerySlice(const LocalTensor<Q_T>& dstTensor, uint32_t dOffset, uint32_t dRealSize,
                                          RunInfo& runInfo)
    {
        uint32_t dstStride = AttentionCommon::Align(runInfo.actMSize, 16U);
        FaL1Tensor<Q_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};

        GmCoordGs1Merge gmCoord{.bIdx = runInfo.bIdx,
                                .n2Idx = runInfo.n2Idx,
                                .gS1Idx = runInfo.gS1Idx,
                                .dIdx = dOffset,
                                .gS1DealSize = runInfo.actMSize,
                                .dDealSize = dRealSize};
        copyQueryGmToL1_(l1Tensor, queryGm_, gmCoord);
    }

    // FP16/BF16 的 NZ 分形为 16 x 16。Q、P 的源跨度取 L1 行数，目的跨度只取本次 M 分片。
    __aicore__ inline void LoadL0A(LocalTensor<Q_T>& dst, const LocalTensor<Q_T>& src, uint32_t offset, uint32_t tileM,
                                   uint32_t tileK, uint32_t srcRows)
    {
        LoadData2DParamsV2 param{};
        param.mStartPosition = 0;
        param.kStartPosition = 0;
        param.ifTranspose = false;
        param.mStep = (tileM + 15U) >> 4;
        param.kStep = (tileK + 15U) >> 4;
        param.srcStride = (srcRows + 15U) >> 4;
        param.dstStride = param.mStep;
        LoadData(dst, src[offset], param);
    }

    __aicore__ inline void LoadKeyToL0B(LocalTensor<KV_T>& dst, const LocalTensor<KV_T>& src, uint32_t offset,
                                        uint32_t tileN, uint32_t tileK)
    {
        LoadData2DParamsV2 param{};
        param.mStartPosition = 0;
        param.kStartPosition = 0;
        param.ifTranspose = false;
        param.mStep = (tileN + 15U) >> 4;
        param.kStep = (tileK + 15U) >> 4;
        param.srcStride = param.mStep;
        param.dstStride = param.mStep;
        LoadData(dst, src[offset], param);
    }

    // V 从 L1 搬入 L0B 时转置，源跨度为 K 方向分形数，目的跨度为 N 方向分形数。
    __aicore__ inline void LoadValueToL0B(LocalTensor<KV_T>& dst, const LocalTensor<KV_T>& src, uint32_t offset,
                                          uint32_t tileN, uint32_t tileK)
    {
        LoadData2DParamsV2 param{};
        param.mStartPosition = 0;
        param.kStartPosition = 0;
        param.ifTranspose = true;
        param.mStep = (tileK + 15U) >> 4;
        param.kStep = (tileN + 15U) >> 4;
        param.srcStride = param.mStep;
        param.dstStride = param.kStep;
        LoadData(dst, src[offset], param);
    }

    template <uint32_t dstStride, typename DST_TENSOR_T>
    __aicore__ inline void FixpipePartialN(const DST_TENSOR_T& dstTensor, const LocalTensor<MM_T>& l0C, uint32_t realN,
                                           uint32_t rows)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.nSize = (realN + 7) >> 3 << 3;

        fixpipeParams.mSize = (rows + 1) >> 1 << 1;
        fixpipeParams.srcStride = (fixpipeParams.mSize + 15) >> 4 << 4;
        fixpipeParams.dstStride = (dstStride + 15) >> 4 << 4;
        fixpipeParams.dualDstCtl = 0;
        fixpipeParams.unitFlag = UNITFLAG_EN_OUTER_LAST;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        Fixpipe<MM_T, MM_T, FIXPIPE_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    __aicore__ inline void LoadKvTile(FaGmTensorKV& src, uint32_t width, uint32_t slot, uint32_t offset, uint32_t rows,
                                      const RunInfo& info)
    {
        auto dst = l1Buffers_[L1KvOffset(slot)].template ReinterpretCast<KV_T>();
        FaL1Tensor<KV_T, L1Format::NZ> l1{.tensor = dst, .rowCount = AttentionCommon::Align(rows, 16U)};
        GmKvCoord coord{.bIdx = info.bIdx,
                        .n2Idx = info.n2Idx,
                        .s2Idx = info.s2Idx + offset,
                        .dIdx = 0,
                        .s2DealSize = rows,
                        .dDealSize = width};
        Mutex::Lock<PIPE_MTE2>(KV_L1_BUFFER_ID0 + slot);
        copyKvGmToL1_(l1, src, coord);
        Mutex::Unlock<PIPE_MTE2>(KV_L1_BUFFER_ID0 + slot);
    }

    __aicore__ inline void IterateBmm1(RunInfo& info)
    {
        if (info.actMSize == 0) {
            return;
        }
        const uint32_t mTiles = M_TILES == 1U ? 1U : (info.actMSize + baseM - 1U) / baseM;

        const uint32_t singleN = info.actSingleLoopS2Size;
        const uint32_t singleK = constInfo_.dSize;
        const uint32_t qStride = AttentionCommon::Align(info.actMSize, 16U);
        auto qL1 = l1Buffers_[L1QOffset(qL1BufId_)].template ReinterpretCast<Q_T>();
        if (info.isFirstS2Loop) {
            Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId_);
            CopyQuerySlice(qL1, 0, singleK, info);
            Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId_);
        }
        const uint32_t nTiles = S2_TILES == 1U ? 1U : (singleN + baseS2 - 1U) / baseS2;
        const uint32_t tailM = info.actMSize - (mTiles - 1U) * baseM;
        const uint32_t tailN = (nTiles == 0U) ? 0U : singleN - (nTiles - 1U) * baseS2;
        const uint32_t firstC = l0cBufId_;
        uint32_t separateMmSlot = 0U;
        if constexpr (MM_RES_SEPARATE_BMM2) {
            separateMmSlot = info.loop % UB_MM1_RES_BUFCNT;
        }
        // S2 沿 N 切分，同一 K 矩阵分片跨 D 方向归约复用。
        uint32_t keySlots[S2_TILES];
        for (uint32_t k = 0; k < singleD; k += baseD) {
            if constexpr (singleD > baseD) {
                if (k >= singleK) {
                    break;
                }
            }
            const uint32_t tileK = singleD == baseD ? singleK : AttentionCommon::Min(baseD, singleK - k);
            const bool lastK = singleD == baseD || k + tileK == singleK;
            const uint32_t aGroup = aCursor_;
            aCursor_ = (aGroup + 1U) % L0A_GROUP_CNT;
            const uint32_t aMutex = L0A_BUFFER_ID0 + aGroup;
            for (uint32_t nIdx = 0, n = 0; nIdx < S2_TILES; ++nIdx, n += baseS2) {
                if constexpr (S2_TILES > 1U) {
                    if (nIdx >= nTiles) {
                        break;
                    }
                }
                const bool lastN = (nIdx + 1U) == nTiles;
                const uint32_t tileN = lastN ? tailN : baseS2;
                const uint32_t cubeN = AttentionCommon::Align(tileN, 16U);
                if (k == 0) {
                    keySlots[nIdx] = kvL1BufId_;
                    LoadKvTile(keyGm_, constInfo_.dSize, kvL1BufId_, n, tileN, info);
                    kvL1BufId_ = (kvL1BufId_ + 1) % L1_KV_BUFCNT;
                }
                const uint32_t bi = bCursor_;
                bCursor_ = (bi + 1U) % L0B_BUFCNT;
                auto b = l0BBuffers_[bi * L0B_BUF_BYTES].template ReinterpretCast<KV_T>();
                for (uint32_t h = 0, m = 0; h < M_TILES; ++h, m += baseM) {
                    if constexpr (M_TILES > 1U) {
                        if (h >= mTiles) {
                            break;
                        }
                    }
                    const bool lastM = (h + 1U) == mTiles;
                    const uint32_t tileM = lastM ? tailM : baseM;
                    const uint32_t cubeM = AttentionCommon::Align(tileM, 16U);
                    const uint32_t ai = L0A_GROUP_CNT * h + aGroup;
                    auto a = l0ABuffers_[ai * L0A_BUF_BYTES].template ReinterpretCast<Q_T>();
                    if (nIdx == 0) {
                        if (info.isFirstS2Loop && h == 0 && k == 0) {
                            Mutex::Lock<PIPE_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId_);
                        }
                        if (h == 0) {
                            Mutex::Lock<PIPE_MTE1>(aMutex);
                        }
                        LoadL0A(a, qL1, k * qStride + m * 16U, tileM, tileK, qStride);
                        if (lastM) {
                            Mutex::Unlock<PIPE_MTE1>(aMutex);
                        }
                        if (lastM && lastK && info.isLastS2Loop) {
                            Mutex::Unlock<PIPE_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId_);
                            qL1BufId_ = (qL1BufId_ + 1) % L1_Q_BUFCNT;
                        }
                    }
                    if (h == 0) {
                        const uint32_t keySlot = keySlots[nIdx];
                        if (k == 0) {
                            Mutex::Lock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + keySlot);
                        }
                        auto kL1 = l1Buffers_[L1KvOffset(keySlot)].template ReinterpretCast<KV_T>();
                        Mutex::Lock<PIPE_MTE1>(L0B_BUFFER_ID0 + bi);
                        LoadKeyToL0B(b, kL1, k * cubeN, tileN, tileK);
                        Mutex::Unlock<PIPE_MTE1>(L0B_BUFFER_ID0 + bi);
                        if (lastK) {
                            Mutex::Unlock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + keySlot);
                        }
                        Mutex::Lock<PIPE_M>(L0B_BUFFER_ID0 + bi);
                    }
                    // 双 M 半块时，首块 A 由后搬入的 B 保证就绪，末块再接管整组 A。
                    if (nIdx == 0 && lastM) {
                        Mutex::Lock<PIPE_M>(aMutex);
                    }

                    // All K slices of an (N,M) output accumulate into the same L0C slot.
                    const uint32_t ci = (firstC + nIdx * mTiles + h) % L0C_BUFCNT;
                    auto c = l0CBuffers_[ci * L0C_BUF_BYTES].template ReinterpretCast<MM_T>();
                    MmadParams mm;
                    mm.m = cubeM;
                    mm.n = cubeN;
                    mm.k = tileK;
                    mm.cmatrixInitVal = k == 0;
                    mm.cmatrixSource = false;
                    mm.unitFlag = lastK ? UNITFLAG_EN_OUTER_LAST : UNITFLAG_ENABLE;
                    Mmad(c, a, b, mm);
                    if (lastM) {
                        Mutex::Unlock<PIPE_M>(L0B_BUFFER_ID0 + bi);
                        if (lastN) {
                            Mutex::Unlock<PIPE_M>(aMutex);
                        }
                    }
                    if (lastK) {
                        // 同一 M 分片的所有 N 列共用一个 UB 槽，首列申请，末列写完后通知 Vec1。
                        uint32_t slot;
                        if constexpr (MM_RES_SEPARATE_BMM2) {
                            slot = separateMmSlot;
                        } else {
                            slot = (cvCursor_ + h) % CV_SLOTS;
                        }
                        const uint32_t cv = MM1_FLAG_BASE + slot;
                        if (nIdx == 0) {
                            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(cv);
                        }
                        auto dst = ubMm1ResBuffers_[slot * UB_MM1_RES_BUF_BYTES].template ReinterpretCast<MM_T>();
                        FixpipePartialN<singleS2>(dst[n], c, cubeN, cubeM);
                        if (lastN) {
                            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(cv);
                        }
                    }
                }
            }
        }
        l0cBufId_ = (firstC + nTiles * mTiles) % L0C_BUFCNT;
        if constexpr (!MM_RES_SEPARATE_BMM2) {
            cvCursor_ = (cvCursor_ + mTiles) % CV_SLOTS;
        }
    }

    __aicore__ inline void IterateBmm2(RunInfo& info)
    {
        if (info.actMSize == 0) {
            return;
        }
        const uint32_t mTiles = M_TILES == 1U ? 1U : (info.actMSize + baseM - 1U) / baseM;

        const uint32_t singleN = constInfo_.dSizeV;
        const uint32_t singleK = info.actSingleLoopS2Size;
        const uint32_t firstP = (info.loop * M_TILES) % L1_P_BUFCNT;
        const uint32_t nTiles = DV_TILES == 1U ? 1U : (singleN + baseDv - 1U) / baseDv;
        const uint32_t tailM = info.actMSize - (mTiles - 1U) * baseM;
        const uint32_t tailN = (nTiles == 0U) ? 0U : singleN - (nTiles - 1U) * baseDv;
        const uint32_t firstC = l0cBufId_;
        uint32_t separateMmSlot = 0U;
        if constexpr (MM_RES_SEPARATE_BMM2) {
            separateMmSlot = info.loop % UB_MM2_RES_BUFCNT;
        }
        for (uint32_t k = 0; k < singleS2; k += baseS2) {
            if constexpr (singleS2 > baseS2) {
                if (k >= singleK) {
                    break;
                }
            }
            const uint32_t tileK = singleS2 == baseS2 ? singleK : AttentionCommon::Min(baseS2, singleK - k);
            const uint32_t tileKAlign = AttentionCommon::Align(tileK, 16U);
            const bool lastK = singleS2 == baseS2 || k + tileK == singleK;
            const uint32_t aGroup = aCursor_;
            aCursor_ = (aGroup + 1U) % L0A_GROUP_CNT;
            const uint32_t aMutex = L0A_BUFFER_ID0 + aGroup;
            // S2 沿 K 切分，每轮搬入一次 V，供所有 N 分片复用。
            const uint32_t valueSlot = kvL1BufId_;
            LoadKvTile(valueGm_, constInfo_.dSizeV, valueSlot, k, tileK, info);
            kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
            for (uint32_t nIdx = 0, n = 0; nIdx < DV_TILES; ++nIdx, n += baseDv) {
                if constexpr (DV_TILES > 1U) {
                    if (nIdx >= nTiles) {
                        break;
                    }
                }
                const bool lastN = (nIdx + 1U) == nTiles;
                const uint32_t tileN = lastN ? tailN : baseDv;
                const uint32_t bi = bCursor_;
                bCursor_ = (bi + 1U) % L0B_BUFCNT;
                auto b = l0BBuffers_[bi * L0B_BUF_BYTES].template ReinterpretCast<KV_T>();
                for (uint32_t h = 0, m = 0; h < M_TILES; ++h, m += baseM) {
                    if constexpr (M_TILES > 1U) {
                        if (h >= mTiles) {
                            break;
                        }
                    }
                    const bool lastM = (h + 1U) == mTiles;
                    const uint32_t tileM = lastM ? tailM : baseM;
                    const uint32_t cubeM = AttentionCommon::Align(tileM, 16U);
                    const uint32_t ai = L0A_GROUP_CNT * h + aGroup;
                    auto a = l0ABuffers_[ai * L0A_BUF_BYTES].template ReinterpretCast<Q_T>();
                    if (nIdx == 0) {
                        const uint32_t p = firstP + h;
                        const uint32_t pFlag = P_FLAG_BASE + p;
                        if (k == 0) {
                            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pFlag);
                        }
                        if (h == 0) {
                            Mutex::Lock<PIPE_MTE1>(aMutex);
                        }
                        auto pL1 = l1Buffers_[L1POffset(p)].template ReinterpretCast<Q_T>();
                        LoadL0A(a, pL1, k * baseM, tileM, tileK, baseM);
                        if (lastM) {
                            Mutex::Unlock<PIPE_MTE1>(aMutex);
                        }
                        // 后续 N 分片复用 L0A，当前 P 槽在最后一次 K 搬运后即可归还。
                        if (lastK) {
                            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pFlag);
                        }
                    }
                    if (h == 0) {
                        if (nIdx == 0) {
                            Mutex::Lock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + valueSlot);
                        }
                        auto vL1 = l1Buffers_[L1KvOffset(valueSlot)].template ReinterpretCast<KV_T>();
                        Mutex::Lock<PIPE_MTE1>(L0B_BUFFER_ID0 + bi);
                        // D72 的 L0B 加载按 16 列向上取整，MMAD 和 Fixpipe 使用实际 DV 宽度。
                        LoadValueToL0B(b, vL1, n * tileKAlign, tileN, tileK);
                        Mutex::Unlock<PIPE_MTE1>(L0B_BUFFER_ID0 + bi);
                        if (lastN) {
                            Mutex::Unlock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + valueSlot);
                        }
                        Mutex::Lock<PIPE_M>(L0B_BUFFER_ID0 + bi);
                    }
                    // 双 M 半块时，首块 A 由后搬入的 B 保证就绪，末块再接管整组 A。
                    if (nIdx == 0 && lastM) {
                        Mutex::Lock<PIPE_M>(aMutex);
                    }

                    // All K slices of an (N,M) output accumulate into the same L0C slot.
                    const uint32_t ci = (firstC + nIdx * mTiles + h) % L0C_BUFCNT;
                    auto c = l0CBuffers_[ci * L0C_BUF_BYTES].template ReinterpretCast<MM_T>();
                    MmadParams mm;
                    mm.m = cubeM;
                    mm.n = tileN;
                    mm.k = tileK;
                    mm.cmatrixInitVal = k == 0;
                    mm.cmatrixSource = false;
                    mm.unitFlag = lastK ? UNITFLAG_EN_OUTER_LAST : UNITFLAG_ENABLE;
                    Mmad(c, a, b, mm);
                    if (lastM) {
                        Mutex::Unlock<PIPE_M>(L0B_BUFFER_ID0 + bi);
                        if (lastN) {
                            Mutex::Unlock<PIPE_M>(aMutex);
                        }
                    }
                    if (lastK) {
                        // 同一 M 分片的所有 N 列共用一个 UB 槽，首列申请，末列写完后通知 Vec2。
                        uint32_t slot;
                        if constexpr (MM_RES_SEPARATE_BMM2) {
                            slot = separateMmSlot;
                        } else {
                            slot = (cvCursor_ + h) % CV_SLOTS;
                        }
                        const uint32_t cv = MM2_FLAG_ID0 + slot;
                        if (nIdx == 0) {
                            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(cv);
                        }
                        auto dst = ubMm2ResBuffers_[slot * UB_MM2_RES_BUF_BYTES].template ReinterpretCast<MM_T>();
                        FixpipePartialN<singleDv>(dst[n], c, tileN, cubeM);
                        if (lastN) {
                            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(cv);
                        }
                    }
                }
            }
        }
        l0cBufId_ = (firstC + nTiles * mTiles) % L0C_BUFCNT;
        if constexpr (!MM_RES_SEPARATE_BMM2) {
            cvCursor_ = (cvCursor_ + mTiles) % CV_SLOTS;
        }
    }

}; // FANoQuantGqaBlockCubeNd

// AIC/AIV 分编译占位（Mix kernel 在 AIV 侧重编译时使用）
template <typename FA_T>
class FANoQuantGqaBlockCubeDummyNd {
public:
    static constexpr FA_LAYOUT LAYOUT_T = FA_T::qLayout;
    static constexpr FA_LAYOUT LAYOUT_KV = FA_T::kvLayout;
    using SEQLEN_T = uint32_t;
    using ConstInfoX = ConstInfo_t;

    __aicore__ inline FANoQuantGqaBlockCubeDummyNd(ConstInfoX& constInfo, SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool,
                                                   SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool){};
};

} // namespace FlashAttnKernel

#endif // FLASH_ATTN_BLOCK_CUBE_ND_H_
