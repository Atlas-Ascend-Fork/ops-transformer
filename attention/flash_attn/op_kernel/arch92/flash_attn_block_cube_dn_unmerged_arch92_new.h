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
 * \file flash_attn_block_cube_dn_unmerged_arch92_new.h
 * \brief FANoQuantGqaBlockCubeDnUnmergedNew —— arch92 不合轴 DN 新模板（templateId=3, config 6-9）
 *        的 Cube block（AIC 侧）。
 *
 * 设计口径：
 *   - task = 一个 Q block（mBaseSize=128 行，内部按 s1=0/1 拆成两个 64 行半区）x 一个 S2 base block，
 *     S2 base 四档统一为 256：这样每个 s1 的 MM1 结果正好 256 行 × 64 列 × 4B = 64KB，占满一个
 *     L0C 槽，整段 S2 base 才能用一条 fixpipe 拷出，而不是每段一条；
 *   - 循环：MM1 为 for s1 -> for s2segment(2)（模板 D 只 64/128，单 d 段；把 Q/K L0B/L0A 装载
 *           和 fixpipe 都放在 s1 循环内本地完成）；
 *           MM2 为 for s1 -> for s2Seg(2)：V 在首个非空 s1 内按 s2Seg 装入 L0A 两槽并复用，
 *           每个 s2Seg 的 P 按 (s1,s2Seg) 装入 P L0B 槽；配合 preloadN=2 给 P 就绪留时间；
 *   - s2 分两段只为 L0C/fixpipe 服务：同一 s1 的两段落在同一个 64KB 槽的 0 / +32KB，段末一条 fixpipe
 *     即可覆盖该半区的两个列区；score 槽内两个半区按 s2 行连续摆放（后半列从 s2Base/2+GAP 起），
 *     因此向量侧每个 s1 只需一次 VF，不必按 s2 分块；
 *   - MM1：K -> Qᵀ，M=s2 段、N=本 s1 有效行数、K=d；K L1 每个 task 拷满 S2base*D 一次，
 *     Q L1 每个 Q block 拷满 D 一次；Q L0B 两个 s1 槽在同一 Q block 的多个 task 间常驻，P L0B 双槽
 *     按 s2 段/s1 轮转；段末只拷出一次以减少 fixpipe 条数，单 AIV 所以 dualDstCtl=0；
 *   - MM2：Vᵀ x Pᵀ，M=DV、N=本 s1 有效行数、K=s2 段；V L1 每个 task 拷满 S2base*DV 一次，
 *     P L1 每个 s1 用一个满槽（64*S2base）；两个 s2 段必须累加在同一 L0C 槽（cmatrixInitVal 只在
 *     首段复位），所以每个 s1 的结果取一个槽拷出。
 *
 * UB 槽（AIC 生产 / AIV 消费，槽号与跨核 flag id 同号；与 Vec block 的 UbLayout 前两段同序同尺寸）：
 *   score 0/1 : s1=0/1 各一个 64*S2base FP32 槽；每个 s1 一次 ready/free（id 0/1）。
 *               空半区也要交换：AIV 对空半区同样发 free token，跳过 wait 会让计数漂移、下一次提前返回。
 *   O     2/3 : s1=0/1 各一个 64 x align16(DV) FP32 槽（模板 DV 恒 16 对齐；DN 累加布局 [d][64]，
 *               行距 HALF_M；D72 档按模板 DV=128 分配，fixpipe 按 align16(72)=80 行写出）；每个 s1 一次
 *               ready/free（id 2/3）。fixpipe 前 wait free，fixpipe 后 set ready。
 *   P L1  4..9: 6 槽，slot=(loop*S1_SUBBLOCK_NUM+s1)%6；每个 s1 一次 ready/free（id 4+slot）。
 *               MM2 在每个 s1 首个段装 P 前 wait ready，两个段的 P L0B 都装完再 set free。
 * AIV 侧 InitCrossCoreSync 发放 score(0/1)、O(2/3) 的初始 free token；P(4..9) 由 AIC 发放。
 * 每个 (task, s1) 严格一次 score/O/P 的 ready+free 交换，与 s1 半区是否为空无关，flag 计数与数据无关。
 *
 * L0C（紧凑布局，总容量 <= 256KB）：score 池、O 池按 bufferId 分配/轮转，不绑定 s1 编号：
 *   D64: score 2x96KB + O 2x16KB = 224KB；D72/D128: score 2x64KB + O 2x32KB = 192KB。
 *   MM1 的两个 s2 part 在 score 槽内按 part 偏移连续写；MM2 O 写各自 O 槽。
 *   score bufferId 用锁 12/13，O bufferId 用锁 14/15。
 * L1（本 block 内用 L1BankLayout 定义双半区布局，与 Vec 侧 P 槽地址一致）：
 *   两个 256KB 半区，每半区按 KV | Q | P 排；槽号成对分到两个半区（KV 相邻 task 异半区、
 *   Q 按 s1 分半区、P 槽 0/1/2 与 3/4/5 分半区），让 MTE1 读与 MTE2/MTE3 写尽量异半区同拍。
 *   P  6 槽 x 64*S2base*2B；Q 2 槽 x 64*D*2B（槽号=s1）；KV 共享池 4 槽（D192 为 2 槽）x S2base*D*2B。
 *   每半区实际占用：D64 248KB、D72/D128 240KB（上限 256KB）。
 *   K/V 共用同一组槽、同一轮转 id：MM1 拷 K 后推进一次，MM2 拷 V 后再推进一次。
 *   每个 KV 槽按 s2 段拆成两个子块，K/V 按段搬、按 (槽,段) 锁交接（MTE1 等首段即可启动）。
 */
#ifndef FLASH_ATTN_BLOCK_CUBE_DN_UNMERGED_ARCH92_NEW_H_
#define FLASH_ATTN_BLOCK_CUBE_DN_UNMERGED_ARCH92_NEW_H_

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
struct DnBmm1Part {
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
__aicore__ inline uint32_t BuildDnBmm1Parts(uint32_t actS2, uint32_t s2BaseSize, uint32_t segRows, uint32_t gapCols,
                                            DnBmm1Part* parts)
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
class FANoQuantGqaBlockCubeDnUnmergedNew {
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
    static_assert(L1_P_BUFCNT == 6U && L1_Q_BUFCNT == 2U && L1_KV_BUFCNT == 4U,
                  "arch92 DN unmerged new L1 expects 6 P slots, 2 Q slots, 4 KV slots");
    static_assert(mBaseSize == 128U, "arch92 DN unmerged new template requires mBaseSize=128");
    static_assert(s2BaseSize == 256U || s2BaseSize == 384U, "arch92 DN unmerged new template expects S2 base 256/384");
    static_assert(dBaseSize == 64U || dBaseSize == 128U,
                  "arch92 DN unmerged new template supports template D 64/128 (D72 uses 128)");
    static_assert(dVBaseSize == dBaseSize, "arch92 DN unmerged new template requires DV == D");

    static constexpr FixpipeConfig FIXPIPE_ROW_MAJOR_UB = {CO2Layout::ROW_MAJOR, true};

    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using MM_T = float;

    // 单 AIV(CV 1:1) 串行处理 S1_SUBBLOCK_NUM 个 S1 子块（每块 HALF_M=64 行）；N=64 指 MM1/MM2 每个子块的 N 轴基本块。
    static constexpr uint32_t HALF_M = mBaseSize / 2U;
    static constexpr uint32_t S1_SUBBLOCK_NUM = 2U; // 一个 task 的 mBaseSize 行沿 S1/M 切成的子块数
    static constexpr uint32_t N_ONE_S1 = HALF_M;
    // MM1 的 s2 分段数（S2 base 256/384 拆两段）；s2 只在 Cube 内部切分。
    static constexpr uint32_t S2_SEGMENTS = 2U;
    static constexpr uint32_t S2_SEG_ROWS = s2BaseSize / S2_SEGMENTS;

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

    // 核内同步ID
    static constexpr uint32_t Q_L1_BUFFER_ID0 = 0U;
    static constexpr uint32_t Q_L1_BUFFER_ID1 = 1U;
    // KV L1 按 (槽, s2 段) 交接：4 槽 x 2 段 = 8 个 id（16..23，2..5 留空）
    static constexpr uint32_t KV_L1_BUFFER_ID0 = 16U;
    static constexpr uint32_t L0A_BUFFER_ID0 = 6U;
    static constexpr uint32_t L0A_BUFFER_ID1 = 7U;
    // L0B 分 Q/P 两区：Q 占 2 槽常驻（ID 8/9），P 占 2 槽 DB（ID 10/11）
    static constexpr uint32_t L0B_Q_BUFFER_ID0 = 8U;
    static constexpr uint32_t L0B_Q_BUFFER_ID1 = 9U;
    static constexpr uint32_t L0B_P_BUFFER_ID0 = 10U;
    static constexpr uint32_t L0B_P_BUFFER_ID1 = 11U;
    static constexpr uint32_t L0C_SCORE_BUFFER_ID0 = 12U; // 12/13: score bufferId 0/1
    static constexpr uint32_t L0C_O_BUFFER_ID0 = 2U;      // 2..5: O_BLOCK bufferId 0..3

    // UB：score/O_BLOCK 各 2 槽（DB），与 Vec block 的 UbLayout 前两段同序同尺寸；
    // 槽数是缓冲区数量，不随 s1 切分数变化（当前恰好同为 2）。
    static constexpr uint32_t UB_MM1_RES_BUFCNT = 2U;
    static constexpr uint32_t UB_MM1_RES_BUF_BYTES = HALF_M * (s2BaseSize + 2U * DN_SCORE_GAP_COLS) * sizeof(MM_T);
    // score 槽两半区的固定列距（元素）：(s2Base/2 + GAP) 列 x N_ONE_S1 行。
    // 由 score 布局决定，与 fixpipe 分几块、每块多少行无关。
    static constexpr uint32_t UB_MM1_SCORE_ND_DST_STRIDE = (s2BaseSize / 2U + DN_SCORE_GAP_COLS) * N_ONE_S1;
    static constexpr uint32_t UB_MM2_RES_BUFCNT = 2U;
    static constexpr uint32_t UB_MM2_RES_BUF_BYTES = HALF_M * dVBaseSize * sizeof(MM_T);
    LocalTensor<uint8_t> ubMm1ResBuffers_;
    LocalTensor<uint8_t> ubMm2ResBuffers_;

    // L1：两块 256KB 半区（地址 bit18）。每个 bank 按 KV | Q | P 放置槽；
    // 槽成对分到两个半区，让 MTE1 读与 MTE2/MTE3 写尽量落在不同半区。
    static constexpr uint32_t L1_HALF_BYTES = 256U * 1024U;
    // 每个 KV 槽在 L1 内按 s2 段拆成两个子块（大小不变）：K/V 才能按段搬、按段通知 MTE1
    static constexpr uint32_t L1_KV_SEG_BYTES = S2_SEG_ROWS * dBaseSize * sizeof(KV_T);
    static constexpr uint32_t L1_KV_BUF_BYTES = S2_SEGMENTS * L1_KV_SEG_BYTES;
    // Q 槽按合并两 s1 的 mBaseSize 行分配，保持原 L1 布局中 P 区起点与 bank 对齐不变。
    static constexpr uint32_t L1_Q_BUF_BYTES = mBaseSize * dBaseSize * sizeof(Q_T);
    static constexpr uint32_t L1_P_BUF_BYTES = HALF_M * s2BaseSize * sizeof(INPUT_T);

    // 每个 bank 的显式布局（同 UbLayout）：成员偏移即 bank 内各区域起始地址；
    // bank[1] 的槽地址在表里统一加 L1_HALF_BYTES，故这里不再补 reserved。
    struct L1BankLayout {
        uint8_t kvSlots[L1_KV_BUFCNT / 2U][L1_KV_BUF_BYTES];
        uint8_t qSlots[L1_Q_BUFCNT / 2U][L1_Q_BUF_BYTES];
        uint8_t pSlots[L1_P_BUFCNT / 2U][L1_P_BUF_BYTES];
    };
    static_assert(sizeof(L1BankLayout) <= L1_HALF_BYTES, "arch92 DN unmerged new L1 bank must be <= 256KB");

    // 每槽起始地址由 bank/槽内下标直接计算，半区偏移取 L1BankLayout 成员偏移常量。
    static constexpr uint32_t L1_KV_HALF_OFFSET = static_cast<uint32_t>(offsetof(L1BankLayout, kvSlots));
    static constexpr uint32_t L1_Q_HALF_OFFSET = static_cast<uint32_t>(offsetof(L1BankLayout, qSlots));
    static constexpr uint32_t L1_P_HALF_OFFSET = static_cast<uint32_t>(offsetof(L1BankLayout, pSlots));
    static_assert(L1_KV_BUFCNT % 2U == 0U && L1_Q_BUFCNT % 2U == 0U && L1_P_BUFCNT % 2U == 0U,
                  "L1 slot counts must be even to split across banks");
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
    // KV L1 每个槽固定占 2 个同步 ID（段 0/1）；ID 只用于 Mutex 互斥，不表示地址或大小。
    // 映射：slot0 -> 16/17，slot1 -> 18/19，slot2 -> 20/21，slot3 -> 22/23。
    static constexpr uint32_t KV_L1_SEG_IDS_PER_SLOT = 2U;
    static __aicore__ inline constexpr uint32_t KvSegSyncId(uint32_t slot, uint32_t s2Seg)
    {
        return KV_L1_BUFFER_ID0 + slot * KV_L1_SEG_IDS_PER_SLOT + s2Seg;
    }
    LocalTensor<uint8_t> l1Buffers_;
    uint32_t kvL1BufId_ = 0U;
    uint32_t l0bPBufId_ = 0U; // P 区 L0B 槽轮转；Q 区槽常驻，不参与轮转

    // L0A：K/V 的 s2 段各占一槽，32KB 双缓冲
    static constexpr uint32_t L0A_BUFCNT = 2U;
    static constexpr uint32_t L0A_BUF_BYTES = BUFFER_SIZE_BYTE_32K;
    static_assert(S2_SEG_ROWS * dBaseSize * sizeof(INPUT_T) <= L0A_BUF_BYTES, "MM1 K segment exceeds one L0A slot");
    static_assert(S2_SEG_ROWS * dVBaseSize * sizeof(INPUT_T) <= L0A_BUF_BYTES, "MM2 V segment exceeds one L0A slot");
    LocalTensor<uint8_t> l0ABuffers_;

    // L0B：Q 2 槽（s1=0/1 各一槽，同 Q block 多 task 常驻）+ P 2 槽（DB 轮转），合计 64KB。
    // D64: Q 2x8KB + P 2x24KB = 64KB；D72/D128: Q 2x16KB + P 2x16KB = 64KB。
    static constexpr uint32_t L0B_Q_BUFCNT = 2U;
    static constexpr uint32_t L0B_P_BUFCNT = 2U;
    static constexpr uint32_t L0B_Q_BUF_BYTES = HALF_M * dBaseSize * sizeof(Q_T);
    static constexpr uint32_t L0B_P_BUF_BYTES = S2_SEG_ROWS * HALF_M * sizeof(INPUT_T);
    static constexpr uint32_t L0B_P_BASE_OFFSET = L0B_Q_BUFCNT * L0B_Q_BUF_BYTES;
    static constexpr uint32_t L0B_TOTAL_BYTES = L0B_P_BASE_OFFSET + L0B_P_BUFCNT * L0B_P_BUF_BYTES;
    static_assert(L0B_TOTAL_BYTES == 64U * 1024U, "arch92 DN unmerged new L0B Q(2x)+P(2x) must fill 64KB");
    LocalTensor<uint8_t> l0BBuffers_;

    // L0C 紧凑布局（256KB 用满）：score 池、O 池各自按 bufferId 分配/轮转，不绑定 s1 编号。
    //   score(bufId): bufId * L0C_SCORE_BYTES，两个 s2 part 在区内按 part * L0C_MM1_SEG_BYTES 排
    //   O(bufId)    : L0C_SCORE_BUFCNT * L0C_SCORE_BYTES + bufId * L0C_O_BYTES
    // 三档统一 score 2 槽；剩余容量全给 O 槽：D72/D128 → O 4×32KB，D64 → O 4×16KB。
    static constexpr uint32_t L0C_MM1_SEG_BYTES = S2_SEG_ROWS * N_ONE_S1 * sizeof(MM_T);
    static constexpr uint32_t L0C_SCORE_BYTES = S2_SEGMENTS * L0C_MM1_SEG_BYTES;
    static constexpr uint32_t L0C_O_BYTES = dVBaseSize * HALF_M * sizeof(MM_T);
    static constexpr uint32_t L0C_TOTAL_LIMIT_BYTES = 256U * 1024U;
    static constexpr uint32_t L0C_SCORE_BUFCNT = 2U;
    static constexpr uint32_t L0C_O_BUFCNT = (L0C_TOTAL_LIMIT_BYTES - L0C_SCORE_BUFCNT * L0C_SCORE_BYTES) / L0C_O_BYTES;
    static constexpr uint32_t L0C_SCORE_TOTAL_BYTES = L0C_SCORE_BUFCNT * L0C_SCORE_BYTES;
    static constexpr uint32_t L0C_TOTAL_BYTES = L0C_SCORE_TOTAL_BYTES + L0C_O_BUFCNT * L0C_O_BYTES;
    static_assert(L0C_TOTAL_BYTES <= L0C_TOTAL_LIMIT_BYTES, "arch92 DN unmerged new L0C compact layout exceeds 256KB");
    static_assert(L0C_SCORE_BUFCNT == 2U && L0C_O_BUFCNT == 4U, "L0C mutex IDs expect 2 score buffers and 4 O buffers");
    // 两个 part 在同一 score 区内的 srcNdStride（单位 C0 块 = 16 元素）：D128=512，D64=768；
    // FixpipeParamsArch3510/C310 的 srcNdStride 取值范围为 [0, 65535]，D64 可直接单条 ndNum=2 合并拷出。
    static constexpr uint32_t L0C_MM1_SEG_STRIDE_C0 = (L0C_MM1_SEG_BYTES / sizeof(MM_T)) / 16U;
    static __aicore__ inline constexpr uint32_t L0CScoreOffset(uint32_t bufId)
    {
        return bufId * L0C_SCORE_BYTES;
    }
    static __aicore__ inline constexpr uint32_t L0COOffset(uint32_t bufId)
    {
        return L0C_SCORE_TOTAL_BYTES + bufId * L0C_O_BYTES;
    }
    // L0C 交接用 bufferId 对应 Mutex：M 侧 Lock/Unlock、FIX 侧 Lock/Unlock；fixpipe 加锁与
    // unit_flag 不能同时用，所以 MM1/MM2 的 Mmad 与 fixpipe 都关闭 unit_flag。
    LocalTensor<uint8_t> l0CBuffers_;
    uint32_t l0cScoreBufId_ = 0U;
    uint32_t l0cOBufId_ = 0U;

    __aicore__ inline FANoQuantGqaBlockCubeDnUnmergedNew(ConstInfoX& constInfo,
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
        l0BBuffers_ = LocalTensor<uint8_t>(TPosition::B2, 0U, L0B_TOTAL_BYTES);

        /*--------------------------------------------L0C--------------------------------------------*/
        l0CBuffers_ = LocalTensor<uint8_t>(TPosition::CO1, 0U, L0C_TOTAL_BYTES);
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

    __aicore__ inline void CopyQueryHalf(const LocalTensor<Q_T>& dstTensor, uint32_t dOffset, uint32_t dRealSize,
                                         uint32_t s1, RunInfo& runInfo)
    {
        const uint32_t s1Rows = GetS1Rows(runInfo, s1);
        // 计算侧固定按 64 行处理，Q L1 也按 64 行布局；尾块只限制实际拷入的行数。
        FaL1Tensor<Q_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = HALF_M};

        // 不合轴: 任务为单 query 头(n1)的 Q block; s1 半区在 block 内偏移 s1*HALF_M 行
        GmCoordS1Only gmCoord{.bIdx = runInfo.bIdx,
                              .n2Idx = runInfo.n2Idx,
                              .gIdx = runInfo.gIdx,
                              .s1Idx = runInfo.s1Idx + s1 * HALF_M,
                              .dIdx = dOffset,
                              .s1DealSize = s1Rows,
                              .dDealSize = dRealSize};
        copyQueryGmToL1_(l1Tensor, queryGm_, gmCoord);
    }

    // 搬 K 的一个 s2 段到自己的 L1 子块：GM 起点 = runInfo.s2Idx + s2Start，行数 segRows，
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

    __aicore__ inline void LoadQChunkToL0B(const LocalTensor<Q_T>& qL0BTensor, const LocalTensor<Q_T>& qL1Tensor,
                                           uint32_t loadK)
    {
        LoadData2DParamsV2 loadDataParamsB;
        loadDataParamsB.mStartPosition = 0;
        loadDataParamsB.kStartPosition = 0;
        loadDataParamsB.ifTranspose = false;
        loadDataParamsB.mStep = HALF_M / 16U;
        loadDataParamsB.kStep = loadK >> 4;
        loadDataParamsB.srcStride = loadDataParamsB.mStep;
        loadDataParamsB.dstStride = loadDataParamsB.mStep;
        LoadData(qL0BTensor, qL1Tensor, loadDataParamsB);
    }

    // MM1 的 A = K 的 s2 段：源是该段自己的 NZ 子块（mStart=0），kStart=0；
    // srcRowFracs 是该子块拷贝时的行距（rowCountRows/16），mStep 是本次要算的行块数。
    __aicore__ inline void LoadKeyChunkToL0A(const LocalTensor<KV_T>& l0ATensor, const LocalTensor<KV_T>& kL1Tensor,
                                             uint32_t mmadRows, uint32_t srcRowFracs)
    {
        LoadData2DParamsV2 loadDataParamsA;
        loadDataParamsA.mStartPosition = 0;
        loadDataParamsA.ifTranspose = false;
        loadDataParamsA.mStep = (mmadRows + 15U) >> 4;
        loadDataParamsA.kStartPosition = 0U;
        loadDataParamsA.kStep = GetBlockNum<KV_T>((uint32_t)constInfo_.dSize);
        loadDataParamsA.srcStride = srcRowFracs;
        loadDataParamsA.dstStride = loadDataParamsA.mStep;
        LoadData(l0ATensor, kL1Tensor, loadDataParamsA);
    }

    // 装 V 的 s2 段到 L0A：源 V L1 为 [s2][DV]，转置装载；srcStride 按实际 s2 行数，dstStride 按 DV
    __aicore__ inline void LoadVSegToL0A(const LocalTensor<KV_T>& l0ATensor, const LocalTensor<KV_T>& vL1Tensor,
                                         uint32_t s2Rows)
    {
        LoadData2DParamsV2 loadV;
        loadV.mStartPosition = 0;
        loadV.kStartPosition = 0;
        loadV.ifTranspose = true;
        loadV.mStep = (s2Rows + 15U) >> 4;
        loadV.kStep = (constInfo_.dSizeV + 15U) >> 4;
        loadV.srcStride = (s2Rows + 15U) >> 4;
        loadV.dstStride = (static_cast<uint32_t>(constInfo_.dSizeV) + 15U) >> 4;
        LoadData(l0ATensor, vL1Tensor, loadV);
    }

    // 装 P 的 s2 段到 L0B：源 P L1 为 [mFrac][kFrac]，转置装载；段起点按 s2Seg*S2_SEG_ROWS
    __aicore__ inline void LoadPSliceToL0B(const LocalTensor<Q_T>& l0BTensor, const LocalTensor<Q_T>& pL1Tensor,
                                           uint32_t s2Seg, uint32_t s2Rows)
    {
        LoadData2DParamsV2 loadP;
        loadP.mStartPosition = (s2Seg * S2_SEG_ROWS) >> 4;
        loadP.kStartPosition = 0;
        loadP.ifTranspose = true;
        loadP.mStep = (s2Rows + 15U) >> 4;
        loadP.kStep = HALF_M / 16U;
        loadP.srcStride = s2BaseSize / 16U; // P L1 行距恒为 s2Base（与尾块无关），V 仍按 actS2
        loadP.dstStride = HALF_M / 16U;
        LoadData(l0BTensor, pL1Tensor, loadP);
    }

    __aicore__ inline void FixpipeMm1Score(const LocalTensor<MM_T>& dstTensor, const LocalTensor<MM_T>& l0C,
                                           uint32_t segRows, uint32_t srcRows, uint16_t ndNum, uint16_t srcNdStride,
                                           uint32_t dstNdStride, uint32_t s1Rows)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        (void)s1Rows;
        fixpipeParams.nSize = HALF_M; // 固定算满 64 行，尾块只影响 Vec 输出
        fixpipeParams.mSize = segRows;
        fixpipeParams.srcStride = (srcRows + 15U) >> 4 << 4;
        fixpipeParams.dstStride = N_ONE_S1; // score 槽行距 = 64，两个 s2 段在槽内按行连续
        fixpipeParams.dualDstCtl = 0;
        fixpipeParams.unitFlag = UNITFLAG_DISABLE; // 交接走 L0C 槽 Mutex，fixpipe 加锁与 unitFlag 不能同时用
        fixpipeParams.params.ndNum = ndNum;
        fixpipeParams.params.srcNdStride = srcNdStride;
        fixpipeParams.params.dstNdStride = dstNdStride;
        Fixpipe<MM_T, MM_T, FIXPIPE_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    __aicore__ inline void FixpipeMm2OBlock(const LocalTensor<MM_T>& dstTensor, const LocalTensor<MM_T>& l0C,
                                            uint32_t s1Rows)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        (void)s1Rows;
        fixpipeParams.nSize = HALF_M; // 固定算满 64 行，尾块只影响 Vec 输出
        fixpipeParams.mSize = ((uint32_t)constInfo_.dSizeV + 15U) >> 4 << 4; // M = align16(DV)，D72 为 80
        fixpipeParams.srcStride = fixpipeParams.mSize;
        fixpipeParams.dstStride = N_ONE_S1; // DN 累加布局 [d][64]，行距 64
        fixpipeParams.dualDstCtl = 0;
        fixpipeParams.unitFlag = UNITFLAG_DISABLE; // 交接走 L0C 槽 Mutex，fixpipe 加锁与 unitFlag 不能同时用
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        Fixpipe<MM_T, MM_T, FIXPIPE_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    // ===================== MM1: K x Qᵀ (M=s2 段, N=s1 行, K=d) =====================
    // 循环顺序 for s1 -> for part（模板 D 只 64/128，单 d 段）：
    //   K 按 part 固定占 L0A 槽，s1=0 装、s1=1 复用；Q 按 s1 固定占 L0B Q 区槽，
    //   同 Q block 的后续 task 直接复用（仅在首个 S2 loop 装载）；L0B P 区 2 槽由 MM2 轮转。
    __aicore__ inline void IterateBmm1(RunInfo& runInfo)
    {
        const uint32_t actS2 = (uint32_t)runInfo.actSingleLoopS2Size;
        DnBmm1Part parts[2];
        // 段数由 BuildDnBmm1Parts 决定：actS2 不超过一个 S2 段时是单段（一次 Mmad 算完两半），否则两段
        const uint32_t partCount = BuildDnBmm1Parts(actS2, s2BaseSize, S2_SEG_ROWS, DN_SCORE_GAP_COLS, parts);

        uint32_t s1Rows[S1_SUBBLOCK_NUM];
        for (uint32_t s1 = 0U; s1 < S1_SUBBLOCK_NUM; ++s1) {
            s1Rows[s1] = GetS1Rows(runInfo, s1);
        }
        // 空半区（s1=0 无行）时 s1=1 仍需自己装 K
        const uint32_t loadKFirstS1 = (s1Rows[0] != 0U) ? 0U : 1U;

        const uint32_t chunkD = (uint32_t)constInfo_.dSize;
        const uint32_t loadK = (chunkD + 15U) >> 4 << 4;

        for (uint32_t s1 = 0U; s1 < S1_SUBBLOCK_NUM; ++s1) {
            if (likely(s1Rows[s1] != 0U)) {
                const uint32_t qL0BSlot = s1;
                LocalTensor<Q_T> qL0BTensor = l0BBuffers_[qL0BSlot * L0B_Q_BUF_BYTES].template ReinterpretCast<Q_T>();
                if (runInfo.isFirstS2Loop) {
                    const uint32_t qL1BufId = s1;
                    LocalTensor<Q_T> qL1Tensor = l1Buffers_[L1QOffset(qL1BufId)].template ReinterpretCast<Q_T>();
                    Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId);
                    CopyQueryHalf(qL1Tensor, 0, constInfo_.dSize, s1, runInfo);
                    Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId);

                    // Q 槽跨同 Q block 的多个 task 常驻：等上一个 Q block 用完再装入，并锁到本 Q block 结束
                    Mutex::Lock<PIPE_MTE1>(L0B_Q_BUFFER_ID0 + qL0BSlot);
                    Mutex::Lock<PIPE_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
                    LoadQChunkToL0B(qL0BTensor, qL1Tensor, loadK);
                    Mutex::Unlock<PIPE_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
                    Mutex::Unlock<PIPE_MTE1>(L0B_Q_BUFFER_ID0 + qL0BSlot);

                    Mutex::Lock<PIPE_M>(L0B_Q_BUFFER_ID0 + qL0BSlot);
                }
                const bool loadKHere = (s1 == loadKFirstS1);
                Mutex::Lock<PIPE_M>(L0C_SCORE_BUFFER_ID0 + l0cScoreBufId_);

                for (uint32_t part = 0U; part < partCount; ++part) {
                    const DnBmm1Part& partInfo = parts[part];
                    // 两段时都按 split 行算：fixpipe 一条指令的两个 ND 块用同一个 mSize（= split 行），
                    // 第二段也得写满 split 行；多算的行只落在 VF 会补 minValue 的列上。单段时一次
                    // Mmad 算完两半（2*split 行，结果在块内连续）。
                    const uint32_t mmadRows = (partCount == S2_SEGMENTS) ? parts[0].mmadRows : partInfo.mmadRows;
                    LocalTensor<KV_T> l0ATensor = l0ABuffers_[part * L0A_BUF_BYTES].template ReinterpretCast<KV_T>();
                    const uint32_t l0cOff = l0cScoreBufId_ * L0C_SCORE_BYTES + part * L0C_MM1_SEG_BYTES;
                    LocalTensor<MM_T> l0CSubTensor = l0CBuffers_[l0cOff].template ReinterpretCast<MM_T>();
                    // K：同一 part 的两个 s1 共用，只在第一个非空 s1 装。
                    // 本段的 MTE2 拷贝放在 s2 段（part）循环内：part1 的拷贝与 part0 的 Mmad 重叠，
                    // MTE1 等本段就绪即可装载。两段时按切点 split 分（满块 128，尾块 80/96/112，
                    // 子块行距 = split）；单段时只搬一块（行距 = align16(actS2)，保持原来多读行行为）。
                    if (loadKHere) {
                        const bool kTwoParts = (partCount == S2_SEGMENTS);
                        const uint32_t split = kTwoParts ? parts[0].mmadRows : 0U;
                        const uint32_t copyStart = (kTwoParts && part == 1U) ? split : 0U;
                        const uint32_t copyRows = kTwoParts ? ((part == 0U) ? split : (actS2 - split)) : actS2;
                        const uint32_t rowCount = kTwoParts ? split : ((actS2 + 15U) >> 4 << 4);
                        const uint32_t kvSegId = KvSegSyncId(kvL1BufId_, part);
                        LocalTensor<KV_T> kL1Seg = l1Buffers_[L1KvOffset(kvL1BufId_) + part * L1_KV_SEG_BYTES]
                                                       .template ReinterpretCast<KV_T>();
                        Mutex::Lock<PIPE_MTE2>(kvSegId);
                        CopyKeySeg(kL1Seg, copyStart, copyRows, rowCount, 0U, constInfo_.dSize, runInfo);
                        Mutex::Unlock<PIPE_MTE2>(kvSegId);

                        const uint32_t srcRowFracs = rowCount >> 4;
                        Mutex::Lock<PIPE_MTE1>(kvSegId);
                        Mutex::Lock<PIPE_MTE1>(L0A_BUFFER_ID0 + part);
                        LoadKeyChunkToL0A(l0ATensor, kL1Seg, mmadRows, srcRowFracs);
                        Mutex::Unlock<PIPE_MTE1>(L0A_BUFFER_ID0 + part);
                        Mutex::Unlock<PIPE_MTE1>(kvSegId);
                    }

                    MmadParams mmadParams;
                    mmadParams.m = mmadRows;
                    mmadParams.n = HALF_M;
                    mmadParams.k = chunkD;
                    mmadParams.cmatrixInitVal = true;
                    mmadParams.cmatrixSource = false;
                    mmadParams.unitFlag = UNITFLAG_DISABLE;
                    mmadParams.disableGemv = true;
                    Mutex::Lock<PIPE_M>(L0A_BUFFER_ID0 + part);
                    Mmad(l0CSubTensor, l0ATensor, qL0BTensor, mmadParams);
                    Mutex::Unlock<PIPE_M>(L0A_BUFFER_ID0 + part);
                }
                Mutex::Unlock<PIPE_M>(L0C_SCORE_BUFFER_ID0 + l0cScoreBufId_); // 交给 FIX 读

                if (runInfo.isLastS2Loop) {
                    Mutex::Unlock<PIPE_M>(L0B_Q_BUFFER_ID0 + qL0BSlot);
                }
            }

            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_0 + s1);
            if (likely(s1Rows[s1] != 0U)) {
                LocalTensor<MM_T> scoreUb =
                    ubMm1ResBuffers_[s1 * UB_MM1_RES_BUF_BYTES].template ReinterpretCast<MM_T>();
                LocalTensor<MM_T> l0cScore =
                    l0CBuffers_[l0cScoreBufId_ * L0C_SCORE_BYTES].template ReinterpretCast<MM_T>();
                Mutex::Lock<PIPE_FIX>(L0C_SCORE_BUFFER_ID0 + l0cScoreBufId_);
                const uint16_t srcNdStride = (partCount == S2_SEGMENTS) ? static_cast<uint16_t>(L0C_MM1_SEG_STRIDE_C0) :
                                                                          static_cast<uint16_t>(parts[0].fixRows);
                FixpipeMm1Score(scoreUb, l0cScore, parts[0].fixRows, parts[0].mmadRows,
                                static_cast<uint16_t>(S2_SEGMENTS), srcNdStride, UB_MM1_SCORE_ND_DST_STRIDE,
                                s1Rows[s1]);
                Mutex::Unlock<PIPE_FIX>(L0C_SCORE_BUFFER_ID0 + l0cScoreBufId_);
                l0cScoreBufId_ = (l0cScoreBufId_ + 1U) % L0C_SCORE_BUFCNT;
            }
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM_0 + s1);
        }

        kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
    }

    // ===================== MM2: Vᵀ x Pᵀ (M=DV, N=s1 行, K=s2 段) =====================
    // 循环顺序 for s2Seg -> for s1：
    //   每个 s2Seg 的 V 装一次 L0A 并跨 s1 复用；同 s1 的两个 s2Seg 累加 Mmad 被另一 s1 的
    //   Mmad 隔开，避免相邻 Mmad 对同一 L0C 累加块背靠背读改写；L0C O 每 s1 一槽，跨 s2Seg 持有，
    //   所有 Mmad 完成后再做 fixpipe 并切换 l0cOBufId_。
    __aicore__ inline void IterateBmm2(RunInfo& runInfo)
    {
        const uint32_t actS2 = (uint32_t)runInfo.actSingleLoopS2Size;

        uint32_t s1Rows[S1_SUBBLOCK_NUM];
        for (uint32_t s1 = 0U; s1 < S1_SUBBLOCK_NUM; ++s1) {
            s1Rows[s1] = GetS1Rows(runInfo, s1);
        }
        const uint32_t lastS2Seg = (GetS2SegmentRows(actS2, S2_SEGMENTS - 1U) != 0U) ? (S2_SEGMENTS - 1U) : 0U;

        // 本 task 各 s1 的 L0C O 槽由当前 l0cOBufId_ 顺序推导，实际切换放到各自 fixpipe 解锁后。
        uint32_t l0cOSlot[S1_SUBBLOCK_NUM] = {0U, 0U};
        uint32_t oSlotCount = 0U;
        for (uint32_t s1 = 0U; s1 < S1_SUBBLOCK_NUM; ++s1) {
            if (likely(s1Rows[s1] != 0U)) {
                l0cOSlot[s1] = (l0cOBufId_ + oSlotCount) % L0C_O_BUFCNT;
                ++oSlotCount;
            }
        }

        for (uint32_t s2Seg = 0U; s2Seg < S2_SEGMENTS; ++s2Seg) {
            const uint32_t s2Rows = GetS2SegmentRows(actS2, s2Seg);
            if (s2Rows == 0U) {
                continue;
            }
            const uint32_t rowCount = (s2Rows + 15U) >> 4 << 4;
            const uint32_t kvSegId = KvSegSyncId(kvL1BufId_, s2Seg);
            const uint32_t vL1SegOffset = L1KvOffset(kvL1BufId_) + s2Seg * L1_KV_SEG_BYTES;
            LocalTensor<KV_T> vL1Seg = l1Buffers_[vL1SegOffset].template ReinterpretCast<KV_T>();
            LocalTensor<KV_T> l0ATensor = l0ABuffers_[s2Seg * L0A_BUF_BYTES].template ReinterpretCast<KV_T>();

            // V：本段一次 L1 拷贝 + L0A 装载，M 锁覆盖本段两个 s1 的 Mmad
            Mutex::Lock<PIPE_MTE2>(kvSegId);
            CopyValueSeg(vL1Seg, s2Seg * S2_SEG_ROWS, s2Rows, rowCount, 0U, constInfo_.dSizeV, runInfo);
            Mutex::Unlock<PIPE_MTE2>(kvSegId);
            Mutex::Lock<PIPE_MTE1>(kvSegId);
            Mutex::Lock<PIPE_MTE1>(L0A_BUFFER_ID0 + s2Seg);
            LoadVSegToL0A(l0ATensor, vL1Seg, s2Rows);
            Mutex::Unlock<PIPE_MTE1>(L0A_BUFFER_ID0 + s2Seg);
            Mutex::Unlock<PIPE_MTE1>(kvSegId);
            Mutex::Lock<PIPE_M>(L0A_BUFFER_ID0 + s2Seg);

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
                LocalTensor<Q_T> pL1Tensor = l1Buffers_[L1POffset(pL1BufId)].template ReinterpretCast<Q_T>();
                LocalTensor<Q_T> l0BTensor =
                    l0BBuffers_[L0B_P_BASE_OFFSET + l0bPBufId_ * L0B_P_BUF_BYTES].template ReinterpretCast<Q_T>();

                if (s2Seg == 0U) {
                    // 每个 s1 只等一次 P L1 就绪，并锁住本 s1 的 L0C O 槽直到最后一个 s2Seg
                    CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_L1P_0 + pL1BufId);
                    Mutex::Lock<PIPE_M>(L0C_O_BUFFER_ID0 + l0cOSlot[s1]);
                }
                Mutex::Lock<PIPE_MTE1>(L0B_P_BUFFER_ID0 + l0bPBufId_);
                LoadPSliceToL0B(l0BTensor, pL1Tensor, s2Seg, s2Rows);
                Mutex::Unlock<PIPE_MTE1>(L0B_P_BUFFER_ID0 + l0bPBufId_);
                if (s2Seg == lastS2Seg) {
                    // 最后一个非空 s2Seg 的 P 已读入 L0B，立即归还 P L1 槽
                    CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(CROSSCORE_L1P_0 + pL1BufId);
                }

                LocalTensor<MM_T> l0CSubTensor = l0CBuffers_[L0COOffset(l0cOSlot[s1])].template ReinterpretCast<MM_T>();
                MmadParams mmadParams;
                mmadParams.m = static_cast<uint32_t>(constInfo_.dSizeV); // DV（D72 的真实 72）
                mmadParams.n = HALF_M;
                mmadParams.k = s2Rows;
                mmadParams.cmatrixInitVal = (s2Seg == 0U); // L0C 跨 s2 段累加
                mmadParams.cmatrixSource = false;
                mmadParams.unitFlag = UNITFLAG_DISABLE;
                mmadParams.disableGemv = true;
                Mutex::Lock<PIPE_M>(L0B_P_BUFFER_ID0 + l0bPBufId_);
                Mmad(l0CSubTensor, l0ATensor, l0BTensor, mmadParams);
                Mutex::Unlock<PIPE_M>(L0B_P_BUFFER_ID0 + l0bPBufId_);
                l0bPBufId_ = (l0bPBufId_ + 1U) % L0B_P_BUFCNT;
                if (s2Seg == lastS2Seg) {
                    Mutex::Unlock<PIPE_M>(L0C_O_BUFFER_ID0 + l0cOSlot[s1]);
                }
            }
            Mutex::Unlock<PIPE_M>(L0A_BUFFER_ID0 + s2Seg);
        }

        // 每个非空 s1：等 O 槽 free，锁 L0C O 槽拷出，置 O ready，随后切换 l0cOBufId_
        for (uint32_t s1 = 0U; s1 < S1_SUBBLOCK_NUM; ++s1) {
            if (unlikely(s1Rows[s1] == 0U)) {
                continue;
            }
            LocalTensor<MM_T> l0CSubTensor = l0CBuffers_[L0COOffset(l0cOSlot[s1])].template ReinterpretCast<MM_T>();
            LocalTensor<MM_T> mm2ResUb = ubMm2ResBuffers_[s1 * UB_MM2_RES_BUF_BYTES].template ReinterpretCast<MM_T>();
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM2_RES_0 + s1);
            Mutex::Lock<PIPE_FIX>(L0C_O_BUFFER_ID0 + l0cOSlot[s1]);
            FixpipeMm2OBlock(mm2ResUb, l0CSubTensor, s1Rows[s1]);
            Mutex::Unlock<PIPE_FIX>(L0C_O_BUFFER_ID0 + l0cOSlot[s1]);
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSSCORE_MM2_RES_0 + s1);
            l0cOBufId_ = (l0cOBufId_ + 1U) % L0C_O_BUFCNT;
        }

        kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
    }
}; // FANoQuantGqaBlockCubeDnUnmergedNew

// AIC/AIV 分编译占位（Mix kernel 在 AIV 侧重编译时使用）
template <typename FA_T>
class FANoQuantGqaBlockCubeDummyDnUnmergedNew {
public:
    static constexpr FA_LAYOUT LAYOUT_T = FA_T::qLayout;
    static constexpr FA_LAYOUT LAYOUT_KV = FA_T::kvLayout;
    using SEQLEN_T = uint32_t;
    using ConstInfoX = ConstInfo_t;

    __aicore__ inline FANoQuantGqaBlockCubeDummyDnUnmergedNew(ConstInfoX& constInfo,
                                                              SeqLensTool<LAYOUT_T, SEQLEN_T>& qSeqLensTool,
                                                              SeqLensTool<LAYOUT_KV, SEQLEN_T>& kvSeqLensTool){};
};

} // namespace FlashAttnKernel

#endif // FLASH_ATTN_BLOCK_CUBE_DN_UNMERGED_ARCH92_NEW_H_
