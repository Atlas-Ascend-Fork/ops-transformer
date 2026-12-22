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
 * \file flash_attn_block_cube_dn_unmerged_arch92_d192.h
 * \brief FANoQuantGqaBlockCubeDnUnmergedArch92D192 —— arch92 不合轴 DN D192/DV128 专用模板
 *        （templateId=4, config=10）的 Cube block（AIC 侧）。
 *
 * 专用几何（模板宽 D=192、DV=128，S2 base=256）：
 *   - task = 一个 Q block（mBaseSize=128 行 = 两个 64 行 s1 半区）x 一个 S2 base block（256，拆两段 128）；
 *   - L0A/L0B 均为 4x16KB 槽池：L0A 供 K（MM1）与 V（MM2）复用；L0B 供 Q（MM1）与 P（MM2）复用；
 *   - D 轴按 64 列切 3 块（D192=64x3），DV 轴按 64 列切 2 块（DV128=64x2）；
 *     GM->L1 整 D/DV 连续拷贝，MTE1 按 64 列块装载（KV/Q 块各 16KB）；
 *   - MM1：合并两个 s1 半区，Mmad M=s2 段（<=128）、N=Q_ROWS(128)、K=64 块，跨 d 块在 L0C 累加；
 *     loop for s2 段(part) -> for d 块；Q 块按 d 固定占 L0B 槽 d（跨两 s2 段复用）；
 *   - MM2：N=HALF_M(64)，M=DV 块 64、K=s2 段 128，跨 s2 段在 L0C 累加；
 *     loop for s2 段 -> for s1 -> for DV 块；V 在首个 s1 内装入 L0A 两槽并跨 s1 复用，P 块每 (s2Seg,s1) 装一次跨 DV
 * 块复用；
 *   - L0C 4x64KB 共享池（M/FIX Mutex 双锁，unitFlag 全关）：MM1 每 s2 part 一个 64KB 槽（128x128），
 *     MM2 每 task 一个 64KB 槽装 4 个 16KB 块（s1 x DV 块）；
 *   - fixpipe：MM1 Mmad 合并两个 s1（N=128），fixpipe 按 s1 切 N 分两次写两个独立的 s1 score 槽
 *     （每列 64 元素），与通用模板的 score 槽布局完全一致；MM2 每 s1 一条 fixpipe 合并两个 DV 块；
 *   - L1 双半区布局（本 block 内用 L1BankLayout 定义，与 Vec 侧 P 槽地址一致）：KV 2 槽（每半区 1 槽）、
 *     Q 2 槽合并 s1 为 Q_ROWS 行、P 6 槽；KV 槽按 s2 段拆成两个整 D 子块。
 */
#ifndef FLASH_ATTN_BLOCK_CUBE_DN_UNMERGED_ARCH92_D192_H_
#define FLASH_ATTN_BLOCK_CUBE_DN_UNMERGED_ARCH92_D192_H_

#include <cstddef>

#include "../utils/flash_attn_type.h"
#include "../../../common/op_kernel/matmul.h"
#include "../../../common/op_kernel/const_def.h"
#include "../../../common/op_kernel/arch_info.h"
#include "../utils/attn_softmax_dn_bn1s1s2_vf.h"

using namespace fa_base_matmul;

namespace FlashAttnKernel {
using ArchInfo::CV_RATIO;

// BMM1 的一个 S2 处理段 = 一次 MMAD（可多 d chunk）+ 一条 fixpipe 搬出。
//   s2Start  -> A(K) 行起点（LoadData mStartPosition）
//   mmadRows -> MMAD 的 m（同时是 A 装载行数）
//   fixRows  -> fixpipe 的 mSize（单段时也作为源距的折算基数）
//   scoreCol -> fixpipe 写 score 的物理列
//   ndNum    -> 2 = 单 MMAD 按行分两段写出（dstNdStride 在 ndNum=1 时不生效，调用点统一传）
struct DnBmm1PartD192 {
    uint32_t s2Start;
    uint32_t mmadRows;
    uint32_t fixRows;
    uint32_t scoreCol;
    uint16_t ndNum;
};

// 把 actS2 切成 1~2 个 BMM1 段（所有 S2 分割/尾块形态判断的单一来源）：
//   - actS2 > segRows：两段（满 tile / 近满 tile / 大尾块统一），切点 = 16*ceil(actS2/32)；
//   - 其余：单 MMAD，S2 轴补到 2*split（32 对齐），一条 ndNum=2 fixpipe 写两段。
// 段数只由"每段行上限 segRows"（L0C 单块 m<=128）决定；两段时第二段物理列固定 half+GAP。
// 切点公式与 VF 的 part0 / vec 的 r0 一致（arch35/arch92 cube 各一份）。
__aicore__ inline uint32_t BuildDnBmm1PartsD192(uint32_t actS2, uint32_t s2BaseSize, uint32_t segRows, uint32_t gapCols,
                                                DnBmm1PartD192* parts)
{
    const uint32_t secondPhys = s2BaseSize / 2U + gapCols;
    const uint32_t split = ((actS2 + 31U) >> 5) << 4; // 16 对齐，>= 16
    if (actS2 > segRows) {                            // 两段
        parts[0] = {0U, split, split, 0U, 1U};
        parts[1] = {split, actS2 - split, actS2 - split, secondPhys, 1U};
        return 2U;
    }
    // 单 MMAD：S2 轴补到 2*split（32 对齐），一条 ndNum=2 fixpipe 写两段
    parts[0] = {0U, 2U * split, split, 0U, 2U};
    return 1U;
}

template <typename FA_T>
class FANoQuantGqaBlockCubeDnUnmergedArch92D192 {
public:
    using INPUT_T = typename FA_T::inputType;
    using OUTPUT_T = typename FA_T::outputType;
    static constexpr uint32_t mBaseSize = (uint32_t)FA_T::mBaseSize;
    static constexpr uint32_t s2BaseSize = (uint32_t)FA_T::s2BaseSize;
    static constexpr uint32_t dBaseSize = (uint32_t)FA_T::dBaseSize;
    static constexpr uint32_t dVBaseSize = (uint32_t)FA_T::dVBaseSize;
    static constexpr FA_LAYOUT LAYOUT_T = FA_T::qLayout;
    static constexpr FA_LAYOUT LAYOUT_KV = FA_T::kvLayout;
    static constexpr FA_LAYOUT LAYOUT_OUT = FA_T::attnOutLayout;
    static constexpr bool PAGE_ATTENTION = FA_T::pageAttention;
    static constexpr uint32_t L1_P_BUFCNT = FA_T::L1_P_BUFCNT;
    static constexpr uint32_t L1_Q_BUFCNT = FA_T::L1_Q_BUFCNT;
    static constexpr uint32_t L1_KV_BUFCNT = FA_T::L1_KV_BUFCNT;
    static_assert(mBaseSize == 128U, "arch92 DN unmerged requires mBaseSize=128");
    static_assert(s2BaseSize == 256U, "arch92 DN unmerged expects S2 base 256");
    static_assert(dBaseSize == 192U && dVBaseSize == 128U, "D192 dedicated template requires template D=192, DV=128");
    static_assert(L1_P_BUFCNT == 6U && L1_Q_BUFCNT == 2U && L1_KV_BUFCNT == 2U,
                  "D192 dedicated L1 expects 6 P slots, 2 Q slots, 2 KV slots");

    static constexpr FixpipeConfig FIXPIPE_ROW_MAJOR_UB = {CO2Layout::ROW_MAJOR, true};

    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using MM_T = float;

    // 单 AIV(CV 1:1) 串行处理 S1_SUBBLOCK_NUM 个 S1 子块；MM1 合并两子块（N=mBaseSize=128），MM2 保持 N=64。
    static constexpr uint32_t HALF_M = mBaseSize / 2U;
    static constexpr uint32_t S1_SUBBLOCK_NUM = 2U; // 一个 task 的 mBaseSize 行沿 S1/M 切成的子块数
    static constexpr uint32_t N_ONE_S1 = HALF_M;
    // MM1 的 Q 行数：合并两个 s1 半区，一次 Mmad 算满 mBaseSize
    static constexpr uint32_t Q_ROWS = mBaseSize;
    // MM1/MM2 的 s2 分段数（S2 base 256 拆两段 128x2）；s2 只在 Cube 内部切分（MM2 固定按 128 行段）。
    static constexpr uint32_t S2_SEGMENTS = 2U;
    static constexpr uint32_t S2_SEG_ROWS = s2BaseSize / S2_SEGMENTS;
    // L0 物理槽几何固定：L0A 4x16KB、L0B 4x16KB、L0C 4x64KB
    static constexpr uint32_t L0A_BUFCNT = 4U;
    static constexpr uint32_t L0A_BUF_BYTES = BUFFER_SIZE_BYTE_16K;
    static constexpr uint32_t L0B_BUFCNT = 4U;
    static constexpr uint32_t L0B_BUF_BYTES = BUFFER_SIZE_BYTE_16K;
    static constexpr uint32_t L0C_BUFCNT = 4U;
    static constexpr uint32_t L0C_BUF_BYTES = 64U * 1024U;

    // D192/DV128 专用模板固定几何：D 轴 64 列 ×3 块，DV 轴 64 列 ×2 块，MM1 合并 s1（N=128）
    static constexpr uint32_t MM1_D_CHUNK_K = 64U;
    static constexpr uint32_t MM1_D_CHUNKS = dBaseSize / MM1_D_CHUNK_K;
    static constexpr uint32_t MM2_DV_CHUNK_K = 64U;
    static constexpr uint32_t MM2_DV_CHUNKS = dVBaseSize / MM2_DV_CHUNK_K;
    // 一个 32B 的 K 方向分形含多少个元素（fp16/bf16 为 16）。
    static constexpr uint32_t KV_FRACTAL_ELEM = 32U / sizeof(KV_T);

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
    CopyQueryGmToL1<Q_T, Q_FORMAT, L1Format::NZ, InnerMLayout::S1_ONLY_LAYOUT> copyQueryGmToL1_;
    CopyKvGmToL1<KV_T, KV_FORMAT> copyKvGmToL1_;
    GlobalTensor<int32_t> blockTableGm_;

    // 核间同步ID（mode 4，单 AIV，无 AIV0_AIV1 offset）
    static constexpr uint64_t CROSS_CORE_SYNC_MODE = 4U;
    static constexpr uint32_t CROSSCORE_MM_0 = 0U;      // score ready/free，按 s1：0/1
    static constexpr uint32_t CROSSCORE_MM2_RES_0 = 2U; // O_BLOCK ready/free，按 s1：2/3
    static constexpr uint32_t CROSSCORE_L1P_0 = 4U;     // P L1 ready/free，按槽：4..9

    // 核内同步ID（0..23，10/11/24..27 留空）
    static constexpr uint32_t Q_L1_BUFFER_ID0 = 0U;
    static constexpr uint32_t Q_L1_BUFFER_ID1 = 1U;
    static constexpr uint32_t L0A_BUFFER_ID0 = 2U;
    static constexpr uint32_t L0A_BUFFER_ID1 = 3U;
    static constexpr uint32_t L0A_BUFFER_ID2 = 4U;
    static constexpr uint32_t L0A_BUFFER_ID3 = 5U;
    static constexpr uint32_t L0B_BUFFER_ID0 = 6U;
    static constexpr uint32_t L0B_BUFFER_ID1 = 7U;
    static constexpr uint32_t L0B_BUFFER_ID2 = 8U;
    static constexpr uint32_t L0B_BUFFER_ID3 = 9U;
    static constexpr uint32_t L0C_BUFFER_ID0 = 12U;
    static constexpr uint32_t L0C_BUFFER_ID1 = 13U;
    static constexpr uint32_t L0C_BUFFER_ID2 = 14U;
    static constexpr uint32_t L0C_BUFFER_ID3 = 15U;
    // KV L1 按 (槽, s2 段) 交接：2 槽 x 2 段 = 4 个 id（16..19）
    static constexpr uint32_t KV_L1_BUFFER_ID0 = 16U;
    // 每个 KV 槽固定占 2 个同步 ID（段 0/1）；ID 只用于 Mutex 互斥，不表示地址或大小。
    // 映射：slot0 -> 16/17，slot1 -> 18/19。
    static constexpr uint32_t KV_L1_SEG_IDS_PER_SLOT = 2U;
    static __aicore__ inline constexpr uint32_t KvSegSyncId(uint32_t slot, uint32_t s2Seg)
    {
        return KV_L1_BUFFER_ID0 + slot * KV_L1_SEG_IDS_PER_SLOT + s2Seg;
    }

    // UB：score/O_BLOCK 各 2 槽（DB，与 Vec block 的 UbLayout 前两段同序同尺寸）：
    // 每个 score 槽 64 行；MM1 合并 s1 的 Mmad 结果由 fixpipe 按 N 切成这两个槽。
    // 槽数是缓冲区数量，不随 s1 切分数变化（当前恰好同为 2）。
    static constexpr uint32_t UB_MM1_RES_BUFCNT = 2U;
    static constexpr uint32_t UB_MM1_RES_BUF_BYTES = HALF_M * (s2BaseSize + 2U * DN_SCORE_GAP_COLS) * sizeof(MM_T);
    // 每个 s1 独立 score 槽，每列 64 元素；两个 s2 半区列距 = s2Base/2 + GAP
    static constexpr uint32_t UB_MM1_SCORE_ND_DST_STRIDE = (s2BaseSize / 2U + DN_SCORE_GAP_COLS) * N_ONE_S1;
    static constexpr uint32_t UB_MM2_RES_BUFCNT = 2U;
    static constexpr uint32_t UB_MM2_RES_BUF_BYTES = HALF_M * dVBaseSize * sizeof(MM_T);
    LocalTensor<uint8_t> ubMm1ResBuffers_;
    LocalTensor<uint8_t> ubMm2ResBuffers_;

    // L1：两块 256KB 半区（地址 bit18）。每个 bank 按 KV | Q | P 排槽、尾部 padding 补到
    // 256KB；D192 合并 s1，Q 槽为 Q_ROWS(128) 行且 KV 仅 2 槽（每半区 1 槽）。
    static constexpr uint32_t L1_HALF_BYTES = 256U * 1024U;
    // 每个 KV 槽在 L1 内按 s2 段拆成两个整 D 子块（MTE2 整 D 连续拷贝，MTE1 按 64 列块选读）
    static constexpr uint32_t L1_KV_SEG_BYTES = S2_SEG_ROWS * dBaseSize * sizeof(KV_T);
    static constexpr uint32_t L1_KV_BUF_BYTES = S2_SEGMENTS * L1_KV_SEG_BYTES;
    // Q L1 槽合并两个 s1 半区（Q_ROWS=128 行），整 D 一次连续拷贝
    static constexpr uint32_t L1_Q_BUF_BYTES = Q_ROWS * dBaseSize * sizeof(Q_T);
    static constexpr uint32_t L1_P_BUF_BYTES = HALF_M * s2BaseSize * sizeof(INPUT_T);
    // 每个 bank 的显式布局（同 UbLayout）：成员偏移即 bank 内各区域起始地址；
    // bank[1] 的槽地址在表里统一加 L1_HALF_BYTES，故这里不再补 reserved。
    struct L1BankLayout {
        uint8_t kvSlots[L1_KV_BUFCNT / 2U][L1_KV_BUF_BYTES];
        uint8_t qSlots[L1_Q_BUFCNT / 2U][L1_Q_BUF_BYTES];
        uint8_t pSlots[L1_P_BUFCNT / 2U][L1_P_BUF_BYTES];
    };
    static_assert(sizeof(L1BankLayout) <= L1_HALF_BYTES, "D192 L1 bank must be <= 256KB");

    // 每槽起始地址由 bank/槽内下标直接计算，半区偏移取 L1BankLayout 成员偏移常量。
    static constexpr uint32_t L1_KV_HALF_OFFSET = static_cast<uint32_t>(offsetof(L1BankLayout, kvSlots));
    static constexpr uint32_t L1_Q_HALF_OFFSET = static_cast<uint32_t>(offsetof(L1BankLayout, qSlots));
    static constexpr uint32_t L1_P_HALF_OFFSET = static_cast<uint32_t>(offsetof(L1BankLayout, pSlots));
    static_assert(L1_KV_BUFCNT % 2U == 0U && L1_Q_BUFCNT % 2U == 0U && L1_P_BUFCNT % 2U == 0U,
                  "D192 L1 slot counts must be even to split across banks");
    static __aicore__ inline uint32_t L1KvOffset(uint32_t slot)
    {
        return (slot % 2U) * L1_HALF_BYTES + L1_KV_HALF_OFFSET + (slot / 2U) * L1_KV_BUF_BYTES;
    }
    static __aicore__ inline uint32_t L1QOffset(uint32_t slot)
    {
        return (slot / (L1_Q_BUFCNT / 2U)) * L1_HALF_BYTES + L1_Q_HALF_OFFSET +
               (slot % (L1_Q_BUFCNT / 2U)) * L1_Q_BUF_BYTES;
    }
    static __aicore__ inline uint32_t L1POffset(uint32_t slot)
    {
        return (slot / (L1_P_BUFCNT / 2U)) * L1_HALF_BYTES + L1_P_HALF_OFFSET +
               (slot % (L1_P_BUFCNT / 2U)) * L1_P_BUF_BYTES;
    }
    LocalTensor<uint8_t> l1Buffers_;
    uint32_t kvL1BufId_ = 0U; // K/V 共用 L1 槽轮转（每 stage 一次）
    uint32_t qL1BufId_ = 0U;  // Q L1 槽按 Q block 轮转（isLastS2Loop 时翻转）

    // L0A/L0B 均 4x16KB 单槽：每次只装 64 列块（K/Q/V/P 块各 16KB）
    LocalTensor<uint8_t> l0ABuffers_;
    LocalTensor<uint8_t> l0BBuffers_;
    uint32_t l0aSlotRot_ = 0U; // L0A 4 槽轮转（K/V 共用）

    // L0C：4 x 64KB 共享池：MM1 每 s2 part 一个 64KB 槽（128x128 合并 s1），MM2 每 task 一个 64KB 槽
    // 装 4 个 16KB 块（s1 x DV 块）；交接用 L0C 槽 Mutex 双锁（M/FIX），unitFlag 全关
    static constexpr uint32_t L0C_MM2_BLOCK_BYTES = MM2_DV_CHUNK_K * HALF_M * sizeof(MM_T);
    LocalTensor<uint8_t> l0CBuffers_;
    uint32_t l0cBufId_ = 0U;

    __aicore__ inline FANoQuantGqaBlockCubeDnUnmergedArch92D192(ConstInfoX& constInfo,
                                                                SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool,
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

    __aicore__ inline void InitBuffers()
    {
        /*--------------------------------------------UB--------------------------------------------*/
        // 前两段必须与 Vec block 的 UbLayout 同序同尺寸：score 从 0 起，O_BLOCK 紧随其后。
        struct UbLayout {
            uint8_t scoreBuffers[UB_MM1_RES_BUFCNT][UB_MM1_RES_BUF_BYTES];  // CV通信：MM1 score
            uint8_t oBlockBuffers[UB_MM2_RES_BUFCNT][UB_MM2_RES_BUF_BYTES]; // CV通信：MM2 O_BLOCK
        };
        static_assert(sizeof(UbLayout) <= 376U * 1024U, "UB buffer too large");
        ubMm1ResBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, scoreBuffers),
                                                SIZE_OF_MEMBER(UbLayout, scoreBuffers));
        ubMm2ResBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, OFFSET_OF_MEMBER(UbLayout, oBlockBuffers),
                                                SIZE_OF_MEMBER(UbLayout, oBlockBuffers));

        /*--------------------------------------------L1--------------------------------------------*/
        // 双半区布局，槽地址见 L1KvOffset/L1QOffset/L1POffset；P 槽公式与 Vec block 一致。
        l1Buffers_ = LocalTensor<uint8_t>(TPosition::A1, 0U, L1_HALF_BYTES + sizeof(L1BankLayout));

        /*--------------------------------------------L0A--------------------------------------------*/
        l0ABuffers_ = LocalTensor<uint8_t>(TPosition::A2, 0U, L0A_BUFCNT * L0A_BUF_BYTES);

        /*--------------------------------------------L0B--------------------------------------------*/
        l0BBuffers_ = LocalTensor<uint8_t>(TPosition::B2, 0U, L0B_BUFCNT * L0B_BUF_BYTES);

        /*--------------------------------------------L0C--------------------------------------------*/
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

    // score/O 的 free token 由 AIV（消费者）发放；P L1 的消费者是 AIC，
    // 因此 P free 的启动许可必须由 AIC 在本函数发放。
    __aicore__ inline void InitCrossCoreSync()
    {
        for (uint32_t pBufId = 0U; pBufId < L1_P_BUFCNT; ++pBufId) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_L1P_0 + pBufId);
        }
    }

    __aicore__ inline void UnInitCrossCoreSync()
    {
        // 排空 score/O 每个缓冲区槽的 free token，使 flag 计数回到 0。
        // P free 由 AIC 发放、Vec1 消费，其残留 token 在 Vec 侧 UnInitCrossCoreSync 排空。
        for (uint32_t bufId = 0U; bufId < UB_MM1_RES_BUFCNT; ++bufId) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_0 + bufId);
        }
        for (uint32_t bufId = 0U; bufId < UB_MM2_RES_BUFCNT; ++bufId) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM2_RES_0 + bufId);
        }
    }

    __aicore__ inline void AllocEventID() {}

    __aicore__ inline void FreeEventID() {}

    // 本 s1 半区的有效行数（<= HALF_M），与 Vec block 的 GetS1Rows 同口径。
    static __aicore__ inline uint32_t GetS1Rows(const RunInfo& runInfo, uint32_t s1)
    {
        const uint32_t rowBegin = s1 * HALF_M;
        if (runInfo.actMSize <= rowBegin) {
            return 0U;
        }
        const uint32_t rows = runInfo.actMSize - rowBegin;
        return rows > HALF_M ? HALF_M : rows;
    }

    // 第 s2Seg 个 s2 段在本 task 内的行数（段起点固定为 s2Seg*S2_SEG_ROWS，尾块可能为空段）。
    static __aicore__ inline uint32_t GetS2SegmentRows(uint32_t actS2Size, uint32_t s2Seg)
    {
        const uint32_t s2SegStart = s2Seg * S2_SEG_ROWS;
        if (actS2Size <= s2SegStart) {
            return 0U;
        }
        const uint32_t rows = actS2Size - s2SegStart;
        return rows > S2_SEG_ROWS ? S2_SEG_ROWS : rows;
    }

    // 与 Vec block 的 GetPL1BufId 同口径：P L1 槽号 = (loop*S1_SUBBLOCK_NUM+s1)%6。
    static __aicore__ inline uint32_t GetPL1BufId(const RunInfo& runInfo, uint32_t s1)
    {
        return (runInfo.loop * S1_SUBBLOCK_NUM + s1) % L1_P_BUFCNT;
    }

    // 搬 Q 的一个 D 块（合并两个 s1 的 Q_ROWS 行 NZ）：GM 起点 runInfo.s1Idx，行数 actMSize。
    __aicore__ inline void CopyQueryChunk(const LocalTensor<Q_T>& dstTensor, uint32_t dOffset, uint32_t dRealSize,
                                          RunInfo& runInfo)
    {
        FaL1Tensor<Q_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = Q_ROWS};
        GmCoordS1Only gmCoord{.bIdx = runInfo.bIdx,
                              .n2Idx = runInfo.n2Idx,
                              .gIdx = runInfo.gIdx,
                              .s1Idx = runInfo.s1Idx,
                              .dIdx = dOffset,
                              .s1DealSize = static_cast<uint32_t>(runInfo.actMSize),
                              .dDealSize = dRealSize};
        copyQueryGmToL1_(l1Tensor, queryGm_, gmCoord);
    }

    // 搬 K 的一个 s2 段的一个 D 块到 L1 子块：GM 起点 = runInfo.s2Idx + s2Start，行数 segRows，
    // NZ 目的矩阵的行距 rowCountRows（16 对齐，LoadData 的 srcStride 用它）。
    __aicore__ inline void CopyKeySeg(const LocalTensor<KV_T>& dstTensor, uint32_t s2Start, uint32_t segRows,
                                      uint32_t rowCountRows, uint32_t dOffset, uint32_t dRealSize, RunInfo& runInfo)
    {
        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = rowCountRows};
        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = runInfo.s2Idx + s2Start,
                          .dIdx = dOffset,
                          .s2DealSize = segRows,
                          .dDealSize = dRealSize};
        copyKvGmToL1_(l1Tensor, keyGm_, gmCoord);
    }

    __aicore__ inline void CopyValueSeg(const LocalTensor<KV_T>& dstTensor, uint32_t s2Start, uint32_t segRows,
                                        uint32_t rowCountRows, uint32_t dOffset, uint32_t dRealSize, RunInfo& runInfo)
    {
        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = rowCountRows};
        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = runInfo.s2Idx + s2Start,
                          .dIdx = dOffset,
                          .s2DealSize = segRows,
                          .dDealSize = dRealSize};
        copyKvGmToL1_(l1Tensor, valueGm_, gmCoord);
    }

    // 装 Q 的 d 块：源 Q L1 为整 D 的合并 s1 NZ 矩阵（Q_ROWS 行），
    // 按 64 列 d 块从 L1 装入 L0B（Q 在 L0B 中是合并 s1 的 Q_ROWS 行，Mmad N=Q_ROWS）。
    __aicore__ inline void LoadQChunkToL0B(const LocalTensor<Q_T>& qL0BTensor, const LocalTensor<Q_T>& qL1Tensor,
                                           uint32_t dIdx, uint32_t loadK)
    {
        LoadData2DParamsV2 loadDataParamsB;
        loadDataParamsB.mStartPosition = 0;
        loadDataParamsB.kStartPosition = dIdx * (MM1_D_CHUNK_K >> 4);
        loadDataParamsB.ifTranspose = false;
        loadDataParamsB.mStep = Q_ROWS >> 4;
        loadDataParamsB.kStep = loadK >> 4;
        loadDataParamsB.srcStride = Q_ROWS >> 4;
        loadDataParamsB.dstStride = loadDataParamsB.mStep;
        LoadData(qL0BTensor, qL1Tensor, loadDataParamsB);
    }

    // 装 K 的 d 块：源为段子块的整 D NZ 矩阵，按固定 64 网格（kStart）选 d 块；
    // srcRowFracs 是该子块的行距（rowCountRows/16），mStep 是本次 Mmad 的 M 行块数。
    __aicore__ inline void LoadKeyChunkToL0A(const LocalTensor<KV_T>& l0ATensor, const LocalTensor<KV_T>& kL1Tensor,
                                             uint32_t mmadRows, uint32_t srcRowFracs, uint32_t dIdx, uint32_t loadK)
    {
        LoadData2DParamsV2 loadDataParamsA;
        loadDataParamsA.mStartPosition = 0;
        loadDataParamsA.kStartPosition = dIdx * (MM1_D_CHUNK_K / KV_FRACTAL_ELEM);
        loadDataParamsA.ifTranspose = false;
        loadDataParamsA.mStep = (mmadRows + 15U) >> 4;
        loadDataParamsA.kStep = loadK >> 4;
        loadDataParamsA.srcStride = srcRowFracs;
        loadDataParamsA.dstStride = loadDataParamsA.mStep;
        LoadData(l0ATensor, kL1Tensor, loadDataParamsA);
    }

    // 装 V 的 DV 块：转置装载到 L0A（M=chunkDV 行），源为段子块的整 DV NZ 矩阵，
    // 按 MM2_DV_CHUNK_K 网格（kStart = dvChunkIdx * MM2_DV_CHUNK_K/16）选 DV 块。
    __aicore__ inline void LoadVChunkToL0A(const LocalTensor<KV_T>& l0ATensor, const LocalTensor<KV_T>& vL1Tensor,
                                           uint32_t s2Rows, uint32_t srcRowFracs, uint32_t dvChunkIdx,
                                           uint32_t dvChunkK)
    {
        const uint32_t dvFracs = (dvChunkK + 15U) >> 4;
        LoadData2DParamsV2 loadV;
        loadV.mStartPosition = 0;
        loadV.kStartPosition = dvChunkIdx * (MM2_DV_CHUNK_K / KV_FRACTAL_ELEM);
        loadV.ifTranspose = true;
        loadV.mStep = (s2Rows + 15U) >> 4;
        loadV.kStep = dvFracs;
        loadV.srcStride = srcRowFracs;
        loadV.dstStride = dvFracs;
        LoadData(l0ATensor, vL1Tensor, loadV);
    }

    // 装 P 的 s2 段切片到 L0B。
    __aicore__ inline void LoadPSliceToL0B(const LocalTensor<Q_T>& l0BTensor, const LocalTensor<Q_T>& pL1Tensor,
                                           uint32_t s2Seg, uint32_t s2Rows)
    {
        LoadData2DParamsV2 loadP;
        loadP.mStartPosition = (s2Seg * S2_SEG_ROWS) >> 4;
        loadP.kStartPosition = 0;
        loadP.ifTranspose = true;
        loadP.mStep = (s2Rows + 15U) >> 4;
        loadP.kStep = HALF_M / 16U;
        loadP.srcStride = s2BaseSize / 16U;
        loadP.dstStride = HALF_M / 16U;
        LoadData(l0BTensor, pL1Tensor, loadP);
    }

    // MM1 的 fixpipe（按 s1 切 N 写各自 score 槽：nSize=HALF_M=64，s1=1 通过源指针偏移取 N 后半）
    // 两段路径每 part 每 s1 一条 ndNum=1；单段用 mSize=split + ndNum=2 写出前后两半，与通用模板一致。
    __aicore__ inline void FixpipeMm1Score(const LocalTensor<MM_T>& dstTensor, const LocalTensor<MM_T>& l0C,
                                           uint32_t mSize, uint32_t srcRows, uint16_t ndNum, uint16_t srcNdStride,
                                           uint32_t dstNdStride)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.nSize = HALF_M;
        fixpipeParams.mSize = mSize;
        fixpipeParams.srcStride = (srcRows + 15U) >> 4 << 4;
        fixpipeParams.dstStride = N_ONE_S1;
        fixpipeParams.dualDstCtl = 0;
        fixpipeParams.unitFlag = UNITFLAG_DISABLE; // 交接走 L0C 槽 Mutex，fixpipe 加锁与 unitFlag 不能同时用
        fixpipeParams.params.ndNum = ndNum;
        fixpipeParams.params.srcNdStride = srcNdStride;
        fixpipeParams.params.dstNdStride = dstNdStride;
        Fixpipe<MM_T, MM_T, FIXPIPE_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    // MM2 的 fixpipe：每 s1 写 O_BLOCK（64 列）；DV=128 固定两个 64 行块，一条 ndNum=2 合并写出。
    __aicore__ inline void FixpipeMm2OBlock(const LocalTensor<MM_T>& dstTensor, const LocalTensor<MM_T>& l0C)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.nSize = HALF_M;
        fixpipeParams.mSize = MM2_DV_CHUNK_K;
        fixpipeParams.srcStride = MM2_DV_CHUNK_K;
        fixpipeParams.dstStride = N_ONE_S1; // O_BLOCK 行距 = 64
        fixpipeParams.dualDstCtl = 0;
        fixpipeParams.unitFlag = UNITFLAG_DISABLE;
        fixpipeParams.params.ndNum = 2U;
        fixpipeParams.params.srcNdStride = static_cast<uint16_t>((MM2_DV_CHUNK_K / 16U) * HALF_M); // 256
        fixpipeParams.params.dstNdStride = MM2_DV_CHUNK_K * HALF_M;
        Fixpipe<MM_T, MM_T, FIXPIPE_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    // ===================== MM1: K x Qᵀ (M=s2 段, N=Q_ROWS=128, K=64) =====================
    // 循环 for s2 段(part) -> for d 块（D192 固定 64x3 块）：
    //   Q 块按 d 固定占 L0B 槽 d，part==0 的 D 循环内装载、跨两个 s2 part 复用；
    //   L0C 每 part 在 part 首尾加解锁；Q L0B 在 part0 装载后跨 part 持有、最后 part 用完即放；
    //   L0A 每 d 加解锁；同类型 PIPE_M 兄弟锁按自然顺序释放。
    __aicore__ inline void IterateBmm1(RunInfo& runInfo)
    {
        const uint32_t actS2 = (uint32_t)runInfo.actSingleLoopS2Size;
        DnBmm1PartD192 parts[2];
        const uint32_t partCount = BuildDnBmm1PartsD192(actS2, s2BaseSize, S2_SEG_ROWS, DN_SCORE_GAP_COLS, parts);
        const bool twoParts = (partCount == S2_SEGMENTS);

        uint32_t s1Rows[S1_SUBBLOCK_NUM];
        for (uint32_t s1 = 0U; s1 < S1_SUBBLOCK_NUM; ++s1) {
            s1Rows[s1] = GetS1Rows(runInfo, s1);
        }

        // 本 task 各 part 的 L0C 槽由当前 l0cBufId_ 顺序推导，实际切换放到 FIX 用完各槽后。
        uint32_t l0cSlot[2] = {0U, 0U};
        for (uint32_t part = 0U; part < partCount; ++part) {
            l0cSlot[part] = (l0cBufId_ + part) % L0C_BUFCNT;
        }

        LocalTensor<Q_T> qL1Base = l1Buffers_[L1QOffset(qL1BufId_)].template ReinterpretCast<Q_T>();

        // Q L1 整 D 一次连续拷贝；MTE1 读锁跨整个 Q block（首 task 获取、末 task 读完释放），
        // 与 MTE2 每 Q block 一次的写入 1:1 配对。
        if (runInfo.isFirstS2Loop) {
            Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId_);
            CopyQueryChunk(qL1Base, 0U, constInfo_.dSize, runInfo);
            Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId_);
            Mutex::Lock<PIPE_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId_);
        }

        for (uint32_t part = 0U; part < partCount; ++part) {
            const uint32_t mmadRows = twoParts ? parts[0].mmadRows : parts[part].mmadRows;
            const uint32_t copyRows = twoParts ? parts[part].mmadRows : actS2;
            const uint32_t rowCount = twoParts ? parts[0].mmadRows : ((actS2 + 15U) >> 4 << 4);
            LocalTensor<MM_T> l0cTensor = l0CBuffers_[l0cSlot[part] * L0C_BUF_BYTES].template ReinterpretCast<MM_T>();
            const uint32_t kvSegId = KvSegSyncId(kvL1BufId_, part);
            const uint32_t kvSegBase = L1KvOffset(kvL1BufId_) + part * L1_KV_SEG_BYTES;
            LocalTensor<KV_T> kL1Seg = l1Buffers_[kvSegBase].template ReinterpretCast<KV_T>();

            Mutex::Lock<PIPE_M>(L0C_BUFFER_ID0 + l0cSlot[part]);

            // K：整 D 连续拷贝到本 part 的 L1 段子块
            Mutex::Lock<PIPE_MTE2>(kvSegId);
            CopyKeySeg(kL1Seg, parts[part].s2Start, copyRows, rowCount, 0U, constInfo_.dSize, runInfo);
            Mutex::Unlock<PIPE_MTE2>(kvSegId);

            // K L1 段锁覆盖本 part 全部 d 块读取（与 MTE2 写入 1:1 配对）
            Mutex::Lock<PIPE_MTE1>(kvSegId);
            for (uint32_t d = 0U; d < MM1_D_CHUNKS; ++d) {
                const uint32_t chunkD = (d + 1U == MM1_D_CHUNKS) ?
                                            (static_cast<uint32_t>(constInfo_.dSize) - d * MM1_D_CHUNK_K) :
                                            MM1_D_CHUNK_K;
                const uint32_t loadK = (chunkD + 15U) >> 4 << 4;
                LocalTensor<Q_T> qL0BTensor = l0BBuffers_[d * L0B_BUF_BYTES].template ReinterpretCast<Q_T>();

                // ---- Q：L0B 槽 d，part==0 装载、跨 s2 part 复用 ----
                if (part == 0U) {
                    Mutex::Lock<PIPE_MTE1>(L0B_BUFFER_ID0 + d);
                    LoadQChunkToL0B(qL0BTensor, qL1Base, d, loadK);
                    Mutex::Unlock<PIPE_MTE1>(L0B_BUFFER_ID0 + d);
                    Mutex::Lock<PIPE_M>(L0B_BUFFER_ID0 + d);
                }

                // ---- K：L0A 4 槽轮转（K/V 共用），每次装当前 64 列块 ----
                LocalTensor<KV_T> l0ATensor = l0ABuffers_[l0aSlotRot_ * L0A_BUF_BYTES].template ReinterpretCast<KV_T>();
                Mutex::Lock<PIPE_MTE1>(L0A_BUFFER_ID0 + l0aSlotRot_);
                LoadKeyChunkToL0A(l0ATensor, kL1Seg, mmadRows, rowCount >> 4, d, loadK);
                Mutex::Unlock<PIPE_MTE1>(L0A_BUFFER_ID0 + l0aSlotRot_);

                // ---- MMAD：M=s2 段行数, N=Q_ROWS(128), K=64，跨 d 累加到本 part 的 L0C 槽 ----
                MmadParams mmadParams;
                mmadParams.m = mmadRows;
                mmadParams.n = Q_ROWS;
                mmadParams.k = chunkD;
                mmadParams.cmatrixInitVal = (d == 0U);
                mmadParams.cmatrixSource = false;
                mmadParams.unitFlag = UNITFLAG_DISABLE;
                mmadParams.disableGemv = true;
                Mutex::Lock<PIPE_M>(L0A_BUFFER_ID0 + l0aSlotRot_);
                Mmad(l0cTensor, l0ATensor, qL0BTensor, mmadParams);
                Mutex::Unlock<PIPE_M>(L0A_BUFFER_ID0 + l0aSlotRot_);
                l0aSlotRot_ = (l0aSlotRot_ + 1) % L0A_BUFCNT;

                if (part + 1U == partCount) {
                    Mutex::Unlock<PIPE_M>(L0B_BUFFER_ID0 + d); // 最后一个 part 用完即放
                }
            }
            Mutex::Unlock<PIPE_MTE1>(kvSegId);

            Mutex::Unlock<PIPE_M>(L0C_BUFFER_ID0 + l0cSlot[part]);
        }
        if (runInfo.isLastS2Loop) {
            Mutex::Unlock<PIPE_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId_);
            qL1BufId_ = (qL1BufId_ + 1U) % L1_Q_BUFCNT;
        }

        // 等两个 s1 的 score free token（Vec 对空半区也发 free token，必须成对 wait/set）
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_0);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_0 + 1U);
        for (uint32_t part = 0U; part < partCount; ++part) {
            const uint32_t mmadRows = twoParts ? parts[0].mmadRows : parts[part].mmadRows;
            const uint32_t l0cRowsAligned = (mmadRows + 15U) >> 4 << 4;
            LocalTensor<MM_T> l0cTensor = l0CBuffers_[l0cSlot[part] * L0C_BUF_BYTES].template ReinterpretCast<MM_T>();
            Mutex::Lock<PIPE_FIX>(L0C_BUFFER_ID0 + l0cSlot[part]); // 等 M 侧解锁
            for (uint32_t s1 = 0U; s1 < S1_SUBBLOCK_NUM; ++s1) {
                if (unlikely(s1Rows[s1] == 0U)) {
                    continue;
                }
                // L0C N 维前 64 列为 s1=0、后 64 列为 s1=1；Nz 布局中 N 后半区起始偏移 =
                // (Q_ROWS/2) * M_padded 个元素（M_padded 为该 L0C 矩阵按 16 对齐的行数）。
                const uint32_t l0cNSliceOffset = s1 * (Q_ROWS / 2U) * l0cRowsAligned;
                LocalTensor<MM_T> l0cSlice = l0cTensor[l0cNSliceOffset];
                LocalTensor<MM_T> scoreDst =
                    ubMm1ResBuffers_[s1 * UB_MM1_RES_BUF_BYTES].template ReinterpretCast<MM_T>();
                if (!twoParts) {
                    const uint16_t srcNdStride = static_cast<uint16_t>(parts[part].fixRows);
                    FixpipeMm1Score(scoreDst, l0cSlice, parts[part].fixRows, mmadRows,
                                    static_cast<uint16_t>(S2_SEGMENTS), srcNdStride, UB_MM1_SCORE_ND_DST_STRIDE);
                } else {
                    FixpipeMm1Score(scoreDst[part * UB_MM1_SCORE_ND_DST_STRIDE], l0cSlice, mmadRows, mmadRows,
                                    static_cast<uint16_t>(1U), static_cast<uint16_t>(0U), 0U);
                }
            }
            Mutex::Unlock<PIPE_FIX>(L0C_BUFFER_ID0 + l0cSlot[part]); // 读完，下一个复用该槽的 M 才能锁
            l0cBufId_ = (l0cBufId_ + 1U) % L0C_BUFCNT;
        }
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_0);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_0 + 1U);

        kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
    }

    // ===================== MM2: Vᵀ x Pᵀ (M=DV 块 64, N=s1 64, K=s2 段) =====================
    // D192/DV128 固定 DV=64x2 块；循环 for s2Seg -> for s1 -> for dvChunk：
    //   V 在首个非空 s1 的 dvChunk 循环内装入 L0A 两槽并跨 s1 持有；P 每 (s2Seg, s1) 装一次到
    //   L0B 槽、跨 dvChunk 复用；L0C 一个 64KB 槽装 4 个 16KB 块（s1 x DV 块），跨 s2 段累加。
    __aicore__ inline void IterateBmm2(RunInfo& runInfo)
    {
        const uint32_t actS2 = (uint32_t)runInfo.actSingleLoopS2Size;

        uint32_t s1Rows[S1_SUBBLOCK_NUM];
        for (uint32_t s1 = 0U; s1 < S1_SUBBLOCK_NUM; ++s1) {
            s1Rows[s1] = GetS1Rows(runInfo, s1);
        }
        const uint32_t lastS2Seg = (GetS2SegmentRows(actS2, S2_SEGMENTS - 1U) != 0U) ? (S2_SEGMENTS - 1U) : 0U;
        const uint32_t lastS1 = (s1Rows[1] != 0U) ? 1U : 0U;

        // 本 task 的 L0C 槽在 FIX 用完后再切换 l0cBufId_
        const uint32_t l0cBase = l0cBufId_ * L0C_BUF_BYTES;
        Mutex::Lock<PIPE_M>(L0C_BUFFER_ID0 + l0cBufId_); // 4 个块累加完才解锁交给 FIX

        for (uint32_t s2Seg = 0U; s2Seg < S2_SEGMENTS; ++s2Seg) {
            const uint32_t s2Rows = GetS2SegmentRows(actS2, s2Seg);
            if (s2Rows == 0U) {
                continue;
            }
            const uint32_t rowCount = (s2Rows + 15U) >> 4 << 4;
            // ---- V：整 DV 连续拷贝到 L1；首个 s1 的 dvChunk 循环内装入 L0A 两槽并跨 s1 复用 ----
            const uint32_t kvSegId = KvSegSyncId(kvL1BufId_, s2Seg);
            LocalTensor<KV_T> vL1Seg =
                l1Buffers_[L1KvOffset(kvL1BufId_) + s2Seg * L1_KV_SEG_BYTES].template ReinterpretCast<KV_T>();
            Mutex::Lock<PIPE_MTE2>(kvSegId);
            CopyValueSeg(vL1Seg, s2Seg * S2_SEG_ROWS, s2Rows, rowCount, 0U, constInfo_.dSizeV, runInfo);
            Mutex::Unlock<PIPE_MTE2>(kvSegId);

            const uint32_t vL0ABase = l0aSlotRot_; // 快照基址：释放 V 槽后逐个推进 l0aSlotRot_
            for (uint32_t s1 = 0U; s1 < S1_SUBBLOCK_NUM; ++s1) {
                if (unlikely(s1Rows[s1] == 0U)) {
                    if (s2Seg == 0U) {
                        // 空半区：P/O token 每 (task, s1) 交换一次，与 Vec 侧计数对齐；
                        // actS2 > 0 保证 s2Seg=0 一定执行
                        const uint32_t pL1BufId = GetPL1BufId(runInfo, s1);
                        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_L1P_0 + pL1BufId);
                        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_L1P_0 + pL1BufId);
                        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM2_RES_0 + s1);
                        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM2_RES_0 + s1);
                    }
                    continue;
                }
                const uint32_t pL1BufId = GetPL1BufId(runInfo, s1);
                const uint32_t pSlot = (s2Seg * S1_SUBBLOCK_NUM + s1) % L0B_BUFCNT;
                LocalTensor<Q_T> l0BTensor = l0BBuffers_[pSlot * L0B_BUF_BYTES].template ReinterpretCast<Q_T>();
                if (s1 == 0U) {
                    // V L1 段锁覆盖本 s1 的 V L0A 装载（与 MTE2 写入 1:1 配对）
                    Mutex::Lock<PIPE_MTE1>(kvSegId);
                }

                for (uint32_t dvChunk = 0U; dvChunk < MM2_DV_CHUNKS; ++dvChunk) {
                    const uint32_t vL0ASlot = (vL0ABase + dvChunk) % L0A_BUFCNT;
                    LocalTensor<KV_T> l0ATensor =
                        l0ABuffers_[vL0ASlot * L0A_BUF_BYTES].template ReinterpretCast<KV_T>();
                    if (s1 == 0U) {
                        Mutex::Lock<PIPE_MTE1>(L0A_BUFFER_ID0 + vL0ASlot);
                        LoadVChunkToL0A(l0ATensor, vL1Seg, s2Rows, rowCount >> 4, dvChunk, MM2_DV_CHUNK_K);
                        Mutex::Unlock<PIPE_MTE1>(L0A_BUFFER_ID0 + vL0ASlot);
                        Mutex::Lock<PIPE_M>(L0A_BUFFER_ID0 + vL0ASlot);
                    }
                    if (dvChunk == 0U) {
                        if (s2Seg == 0U) {
                            // 每个 s1 只等一次 P L1 就绪（Vec1 在本 s1 的全部 s2 段搬完后置一次）
                            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_L1P_0 + pL1BufId);
                        }
                        LocalTensor<Q_T> pL1Tensor = l1Buffers_[L1POffset(pL1BufId)].template ReinterpretCast<Q_T>();
                        Mutex::Lock<PIPE_MTE1>(L0B_BUFFER_ID0 + pSlot);
                        LoadPSliceToL0B(l0BTensor, pL1Tensor, s2Seg, s2Rows);
                        Mutex::Unlock<PIPE_MTE1>(L0B_BUFFER_ID0 + pSlot);
                        if (s2Seg == lastS2Seg) {
                            // 最后一个非空 s2Seg 的 P 已读入 L0B，立即归还 P L1 槽
                            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_L1P_0 + pL1BufId);
                        }
                        Mutex::Lock<PIPE_M>(L0B_BUFFER_ID0 + pSlot);
                    }
                    LocalTensor<MM_T> l0cBlock =
                        l0CBuffers_[l0cBase + (s1 * MM2_DV_CHUNKS + dvChunk) * L0C_MM2_BLOCK_BYTES]
                            .template ReinterpretCast<MM_T>();
                    MmadParams mmadParams;
                    mmadParams.m = MM2_DV_CHUNK_K;
                    mmadParams.n = HALF_M;
                    mmadParams.k = s2Rows;
                    mmadParams.cmatrixInitVal = (s2Seg == 0U); // L0C 跨 s2 段累加
                    mmadParams.cmatrixSource = false;
                    mmadParams.unitFlag = UNITFLAG_DISABLE;
                    mmadParams.disableGemv = true;
                    Mmad(l0cBlock, l0ATensor, l0BTensor, mmadParams);
                    if (dvChunk + 1U == MM2_DV_CHUNKS) {
                        Mutex::Unlock<PIPE_M>(L0B_BUFFER_ID0 + pSlot); // 最后一个 dvChunk 用完即放
                    }
                    if (s1 == lastS1) {
                        Mutex::Unlock<PIPE_M>(L0A_BUFFER_ID0 + vL0ASlot); // 最后一个 s1 用完即放
                        l0aSlotRot_ = (l0aSlotRot_ + 1) % L0A_BUFCNT;
                    }
                }
                if (s1 == 0U) {
                    Mutex::Unlock<PIPE_MTE1>(kvSegId);
                }
            }
        }

        Mutex::Unlock<PIPE_M>(L0C_BUFFER_ID0 + l0cBufId_);

        // 每个非空 s1：等 O 槽 free、fixpipe 拷出、置 O ready；FIX 锁一次覆盖两个 s1，
        // 避免下一次复用该 L0C 槽的 M 插到两次 fixpipe 之间。
        Mutex::Lock<PIPE_FIX>(L0C_BUFFER_ID0 + l0cBufId_); // 等 M 侧解锁
        for (uint32_t s1 = 0U; s1 < S1_SUBBLOCK_NUM; ++s1) {
            if (unlikely(s1Rows[s1] == 0U)) {
                continue;
            }
            LocalTensor<MM_T> oBlockUb = ubMm2ResBuffers_[s1 * UB_MM2_RES_BUF_BYTES].template ReinterpretCast<MM_T>();
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM2_RES_0 + s1);
            // DV=128 固定两个 64 行块：一条 ndNum=2 合并 dvChunk=0/1 两块的 O_BLOCK
            LocalTensor<MM_T> l0cBlock =
                l0CBuffers_[l0cBase + (s1 * MM2_DV_CHUNKS) * L0C_MM2_BLOCK_BYTES].template ReinterpretCast<MM_T>();
            FixpipeMm2OBlock(oBlockUb, l0cBlock);
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM2_RES_0 + s1);
        }
        Mutex::Unlock<PIPE_FIX>(L0C_BUFFER_ID0 + l0cBufId_); // 读完，下一个复用该槽的 M 才能锁
        l0cBufId_ = (l0cBufId_ + 1U) % L0C_BUFCNT;

        kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
    }
}; // FANoQuantGqaBlockCubeDnUnmergedArch92D192

// AIC/AIV 分编译占位（Mix kernel 在 AIV 侧重编译时使用）
template <typename FA_T>
class FANoQuantGqaBlockCubeDummyDnUnmergedArch92D192 {
public:
    static constexpr FA_LAYOUT LAYOUT_T = FA_T::qLayout;
    static constexpr FA_LAYOUT LAYOUT_KV = FA_T::kvLayout;
    using SEQLEN_T = uint32_t;
    using ConstInfoX = ConstInfo_t;

    __aicore__ inline FANoQuantGqaBlockCubeDummyDnUnmergedArch92D192(ConstInfoX& constInfo,
                                                                     SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool,
                                                                     SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool){};
};

} // namespace FlashAttnKernel

#endif // FLASH_ATTN_BLOCK_CUBE_DN_UNMERGED_ARCH92_D192_H_
