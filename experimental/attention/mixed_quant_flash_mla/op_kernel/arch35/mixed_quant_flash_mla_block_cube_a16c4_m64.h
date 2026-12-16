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
 * \file mixed_quant_flash_mla_block_cube_a16c4_m64.h
 * \brief A16C4 M=64 cube block: 一个 64 行 query tile 按两个 32 行 cube half 执行，
 *        使调度侧 gS1 分组数减半（KV 反量化/搬运次数减半）。L1 仅保留一个 32 行 Q half（36 KiB）
 *        供两个 half 分时复用，从而容纳 3 个 KV slot（3 x 144 KiB）与 4 个 32 行 P slot（4 x 8 KiB），
 *        合计 500 KiB < 512 KiB；3-slot KV 环消除了 2-slot 下 PrepareKv(L+1) <- Mm2(L-1) 的串行依赖。
 */

#ifndef MIXED_QUANT_FLASH_MLA_BLOCK_CUBE_A16C4_M64_H
#define MIXED_QUANT_FLASH_MLA_BLOCK_CUBE_A16C4_M64_H
#include "mixed_quant_flash_mla_block_cube.h"
namespace BaseApi {
using A16C4CubeBase64 =
    MixedQuantFlashMlaBlockCubeFp8<bfloat16_t, float, LayOutTypeEnum::LAYOUT_TND,
                                   static_cast<S1TemplateType>(A16C4_M64_PROFILE_M), S2TemplateType::Aligned128,
                                   DTemplateType::Aligned576, DTemplateType::Aligned512, KvLayoutType_PA_BNBD>;
struct A16C4Memory64 {
    static constexpr uint32_t M = A16C4_M64_PROFILE_M, S = A16C4_S2_ROWS, D = A16C4_HEAD_DIM_QK;
    static constexpr uint32_t Q_BYTES = qfmla_a16c4::kL1QBytes;       // one 32-row half = 36 KiB
    static constexpr uint32_t KV_BYTES = qfmla_a16c4::kL1KvSlotBytes; // 144 KiB
    static constexpr uint32_t P_BYTES = qfmla_a16c4::kL1PSlotBytes;   // 32 P rows = 8 KiB
    static constexpr uint32_t P_SLOTS = A16C4_P_SLOTS;
    static constexpr uint32_t P_OFFSET = qfmla_a16c4::kL1PStart; // 36 + 432 = 468 KiB
    // BMM1 ping-pongs 32 KiB L0C slots; BMM2 uses a separate 128 KiB buffer.
    static constexpr uint32_t BMM1_SLOT_BYTES = M * S * sizeof(float);              // two 32x128 fp32 halves
    static constexpr uint32_t BMM1_C1_OFFSET = A16C4_HALF_ROWS * S * sizeof(float); // second half tile in slot
    static constexpr uint32_t BMM2_L0C_OFFSET = qfmla_a16c4::kL0cBytes / 2;         // dedicated bmm2 buffer
    // Each 128-column BMM2 block has its own mutex so FIX can overlap later MMAs.
    static constexpr uint32_t L0C_BMM2_MUTEX_ID = 12;                    // + n
    static constexpr uint32_t BMM2_NFRAC_ELEMS = M * A16C4_NOPE_GROUP_D; // one 64x128 C n-block
    // Cross-core flag ids (AIV0/AIV1 offset 16 applied by hardware):
    //   0 + h    : bmm1 UB half h ready/free (one token per physical half)
    //   2 + h    : bmm2 UB half ready/free
    //   4 + s    : P ready (AIV -> AIC)
    //   8 + s    : P free  (AIC -> AIV)
    //  12        : KV ready (AIV -> AIC), counting token over the 3-slot ring
    //  13        : KV free  (AIC -> AIV), counting token over the 3-slot ring
    // The KV ready/free handshakes use one counting token per direction instead
    // of one id per slot: both sides walk the ring strictly in loop order, so a
    // depth-KV_SLOTS counter is equivalent to per-slot flags and fits the 16 ids.
    static constexpr uint32_t MM1_FLAG = A16C4_MM1_FLAG;
    static constexpr uint32_t MM1_SECOND_SLOT_FLAG = MM1_FLAG + 1; // inherited Vec init publishes this slot
    static constexpr uint32_t MM2_FLAG = MM1_SECOND_SLOT_FLAG + 1;
    static constexpr uint32_t PAIR_PV_GROUPS = 2;
    static constexpr uint32_t PAIR_PV_BLOCKS_PER_GROUP = A16C4_OUTPUT_NBLOCKS / PAIR_PV_GROUPS;
    static_assert(A16C4_OUTPUT_NBLOCKS % PAIR_PV_GROUPS == 0);
    static constexpr uint32_t P_READY = MM2_FLAG + A16C4_MAX_HALVES;
    static constexpr uint32_t P_FREE = P_READY + P_SLOTS;
    static constexpr uint32_t KV_READY = P_FREE + P_SLOTS;
    static constexpr uint32_t KV_FREE = KV_READY + 1;
    static_assert(KV_FREE < A16C4_AIV1_FLAG_OFFSET, "A16C4 cross-core flag ranges overlap");
    static constexpr uint32_t KV_SLOTS = A16C4_SLOTS;
};
static_assert(A16C4Memory64::P_OFFSET + A16C4Memory64::P_SLOTS * A16C4Memory64::P_BYTES ==
                  qfmla_a16c4::kRequiredL1Bytes,
              "A16C4 M64 L1 overflow");
// 配对调度（M=96 行：每个 batch 8 个 query token × 12 个 query head）复用现有 flag，使用 2 个 KV slot。
struct A16C4PairMemory {
    static constexpr uint32_t KV_SLOTS = 2U;
    static constexpr uint32_t Q_BYTES = 3U * A16C4Memory64::Q_BYTES;
    static constexpr uint32_t P_OFFSET = Q_BYTES + KV_SLOTS * A16C4Memory64::KV_BYTES;
    static constexpr uint32_t ACC_HALF_BYTES = qfmla_a16c4::kUbStage2Bytes / 2U;
    static constexpr uint32_t NZ_ROWS = qfmla_a16c4::kBf16BlockElements;
    static constexpr uint32_t NZ_PITCH = NZ_ROWS + 1U;
    static constexpr uint32_t NZ_BYTES = NZ_PITCH * qfmla_a16c4::kQkDim * qfmla_a16c4::kBf16Bytes;
    static constexpr uint32_t PREP_BYTES = qfmla_a16c4::kUbPrepareBytes - qfmla_a16c4::kUbRawBytes -
                                           qfmla_a16c4::kUbScaleBytes - qfmla_a16c4::kUbNzBytes + NZ_BYTES;
    static constexpr uint32_t UB_BYTES = qfmla_a16c4::kUbFixedBytes + qfmla_a16c4::kUbLongMaskIndicesBytes +
                                         qfmla_a16c4::kUbShortMaskIndicesBytes + ACC_HALF_BYTES +
                                         qfmla_a16c4::kUbStage1Bytes + PREP_BYTES;
    static_assert(P_OFFSET + A16C4Memory64::P_SLOTS * A16C4Memory64::P_BYTES <= qfmla_a16c4::kL1CapacityBytes);
    // Pair 路径实际 UB 占用不得超过统一的容量校验值。
    static_assert(UB_BYTES <= qfmla_a16c4::kRequiredUbBytes);
};
template <bool WideShortKv, bool CompactRows, bool FiaM12 = false>
class MixedQuantFlashMlaBlockCubeA16C4M64 : public A16C4CubeBase64 {
public:
    __aicore__ inline MixedQuantFlashMlaBlockCubeA16C4M64(ConstInfoX& ci)
        : A16C4CubeBase64(ci)
    {}
    static constexpr uint32_t PAIR_Q_CHUNK1_MUTEX_ID = KV_L1_BUFFER_ID3;
    static constexpr uint32_t Q_SUFFIX_MUTEX_ID = KV_L1_BUFFER_ID2;
    static constexpr uint32_t Q_SUFFIX_START = 3U * A16C4_K_CHUNK;
    static constexpr uint32_t Q_SUFFIX_OFFSET =
        A16C4Memory64::Q_BYTES + A16C4Memory64::M * A16C4_S2_ROWS * A16C4_BYTES_BF16;
    static_assert(Q_SUFFIX_OFFSET + (A16C4Memory64::D - Q_SUFFIX_START) * A16C4_HALF_ROWS * A16C4_BYTES_BF16 <=
                  A16C4_L0A_BYTES);

    template <bool Pair = false>
    __aicore__ inline void InitBuffers()
    {
        constexpr uint32_t qBytes = Pair ? A16C4PairMemory::Q_BYTES : A16C4Memory64::Q_BYTES;
        constexpr uint32_t kvSlots = Pair ? A16C4PairMemory::KV_SLOTS : A16C4Memory64::KV_SLOTS;
        constexpr uint32_t pOffset = Pair ? A16C4PairMemory::P_OFFSET : A16C4Memory64::P_OFFSET;
        ubMmResBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, 0, UB_MM1_RES_BUF_BYTES + UB_MM2_RES_BUF_BYTES);
        l1QBuffers_ = LocalTensor<uint8_t>(TPosition::A1, 0, qBytes);
        l1KvBuffers_ = LocalTensor<uint8_t>(TPosition::A1, qBytes, kvSlots * A16C4Memory64::KV_BYTES);
        l1PBuffers_ = LocalTensor<uint8_t>(TPosition::A1, pOffset, A16C4Memory64::P_SLOTS * A16C4Memory64::P_BYTES);
        l0ABuffers_ = LocalTensor<uint8_t>(TPosition::A2, 0, A16C4_L0A_BYTES);
        l0BBuffers_ = LocalTensor<uint8_t>(TPosition::B2, 0, A16C4_L0B_BYTES);
        l0CBuffers_ = LocalTensor<uint8_t>(TPosition::CO1, 0, A16C4_L0C_BYTES);
    }
    template <bool Pair = false>
    __aicore__ inline void InitCrossCoreSync()
    {
        // Pre-arm P slots so the AIV may fill them before the first Mm2 consumption.
        for (uint32_t i = 0; i < A16C4Memory64::P_SLOTS; ++i) {
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::P_FREE + i);
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::P_FREE + i +
                                                                     A16C4_AIV1_FLAG_OFFSET);
        }
        // Pre-arm the KV free counter to KV_SLOTS (one token per AIV channel for
        // each physically free L1 slot).
        for (uint32_t i = 0; i < (Pair ? A16C4PairMemory::KV_SLOTS : A16C4Memory64::KV_SLOTS); ++i) {
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::KV_FREE);
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::KV_FREE + A16C4_AIV1_FLAG_OFFSET);
        }
    }
    template <bool Pair = false>
    __aicore__ inline void UnInitCrossCoreSync()
    {
        // Consume the final AIV publications so cross-core flag tokens are balanced.
        CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM1_FLAG);
        CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM1_FLAG + A16C4_AIV1_FLAG_OFFSET);
        CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM1_SECOND_SLOT_FLAG);
        CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM1_SECOND_SLOT_FLAG +
                                                                 A16C4_AIV1_FLAG_OFFSET);
        for (uint32_t group = 0; group < (Pair ? A16C4Memory64::PAIR_PV_GROUPS : 1U); ++group) {
            for (uint32_t half = 0; half < A16C4_MAX_HALVES; ++half) {
                CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG + half);
                CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG + half +
                                                                         A16C4_AIV1_FLAG_OFFSET);
            }
        }
    }
    __aicore__ inline void IterateBmm1Load(RunInfoX& ri)
    {
        // AIV owns KV production; the slot ring now holds three buffers.
        ri.kvL1BufId = ri.loop % A16C4Memory64::KV_SLOTS;
        ri.keyPrefetched = true;
    }
    // Copy one 32-row Q half into the single 36 KiB L1 Q buffer. The GM index is
    // advanced by half*32 rows; the destination NZ tile is 32 rows (pitch 32).
    __aicore__ inline void CopyQueryHalf(const LocalTensor<bfloat16_t>& dst, RunInfoX& ri, uint32_t half)
    {
        uint32_t rows = ri.actMSize > half * A16C4_HALF_ROWS ? ri.actMSize - half * A16C4_HALF_ROWS : 0;
        rows = rows > A16C4_HALF_ROWS ? A16C4_HALF_ROWS : rows;
        uint32_t dstStride = (rows + A16C4_HALF_ROWS - 1) / A16C4_HALF_ROWS * A16C4_HALF_ROWS;
        FaL1Tensor<bfloat16_t, L1Format::NZ> l1Tensor{.tensor = dst, .rowCount = dstStride};
        GmCoordGs1Merge gmCoord{.bIdx = ri.bIdx,
                                .n2Idx = ri.realN2Idx,
                                .gS1Idx = ri.gS1Idx + half * A16C4_HALF_ROWS,
                                .dIdx = 0,
                                .gS1DealSize = rows,
                                .dDealSize = constInfo_.dSize};
        copyQueryGmToL1_(l1Tensor, queryGm_, gmCoord);
    }
    // Preload half0 of the next first-S2 task; half1 is loaded inline because the
    // single L1 Q half can only be time-shared between the two cube halves.
    __aicore__ inline void IterateQPreload(RunInfoX& ri)
    {
        LocalTensor<bfloat16_t> q = l1QBuffers_[0].template ReinterpretCast<bfloat16_t>();
        Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0);
        CopyQueryHalf(q, ri, 0);
        Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0);
        ri.qPreloaded = true;
    }
    __aicore__ inline void StagePairQ(RunInfoX& wide, RunInfoX& tail)
    {
        auto q0 = l1QBuffers_.template ReinterpretCast<bfloat16_t>();
        auto q1 = l1QBuffers_[A16C4Memory64::Q_BYTES].template ReinterpretCast<bfloat16_t>();
        auto q2 = l1QBuffers_[2U * A16C4Memory64::Q_BYTES].template ReinterpretCast<bfloat16_t>();
        Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0);
        CopyQueryHalf(q0, wide, 0U);
        CopyQueryHalf(q1, wide, 1U);
        CopyQueryHalf(q2, tail, 0U);
        Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0);
        Mutex::Lock<PIPE_MTE1>(Q_L1_BUFFER_ID0);
        Mutex::Lock<PIPE_MTE1>(L0A_BUFFER_ID0);
        LoadBf16(l0ABuffers_.template ReinterpretCast<bfloat16_t>(), q0, A16C4_HALF_ROWS, constInfo_.dSize, false,
                 A16C4_HALF_ROWS);
        Mutex::Unlock<PIPE_MTE1>(L0A_BUFFER_ID0);
        auto suffix = l0ABuffers_[Q_SUFFIX_OFFSET].template ReinterpretCast<bfloat16_t>();
        Mutex::Lock<PIPE_MTE1>(Q_SUFFIX_MUTEX_ID);
        LoadBf16(suffix, q1, A16C4_HALF_ROWS, A16C4Memory64::D - Q_SUFFIX_START, false, A16C4_HALF_ROWS, 0U,
                 Q_SUFFIX_START / A16C4_BLOCK_ELEMS);
        Mutex::Unlock<PIPE_MTE1>(Q_SUFFIX_MUTEX_ID);
        Mutex::Unlock<PIPE_MTE1>(Q_L1_BUFFER_ID0);
    }
    // Load one 32-row half of Q into L0A. The single L1 Q half uses pitch 32.
    __aicore__ inline void LoadBf16(const LocalTensor<bfloat16_t>& dst, const LocalTensor<bfloat16_t>& src,
                                    uint32_t rows, uint32_t cols, bool trans, uint32_t pitch, uint32_t mStart = 0,
                                    uint32_t kStart = 0)
    {
        LoadData2DParamsV2 p;
        p.mStartPosition = mStart;
        p.kStartPosition = kStart;
        p.mStep = (rows + 15) / 16;
        p.kStep = (cols + 15) / 16;
        p.srcStride = pitch / 16;
        p.dstStride = trans ? (cols + 15) / 16 : (rows + 15) / 16;
        p.ifTranspose = trans;
        LoadData(dst, src, p);
    }
    // For a single short KV history, use only initialized 16-row-aligned K/N
    // extents. L1 still keeps its original 128-token pitch, and V0 still writes
    // the full 32-row physical halves (zeroing invalid rows), so this changes
    // only the Cube working extent and never changes DMA/event ownership.
    __aicore__ inline uint32_t EffectiveKvRows(const RunInfoX& ri)
    {
        constexpr uint32_t shortKvLimit = WideShortKv ? 2 * A16C4_HALF_ROWS : A16C4_HALF_ROWS;
        if (ri.actS2Size == 0 || ri.actS2Size > shortKvLimit) {
            return A16C4_S2_ROWS;
        }
        uint32_t rows = ((ri.actSingleLoopS2Size + 15U) / 16U) * 16U;
        return rows == 0 ? 16U : rows;
    }

    // K chunk outer, cube half inner. The single 36 KiB L1 Q half cannot
    // hold both 32-row halves, so half0 is copied whole into L0A (resident) and
    // its K blocks are read in place, while half1 stays resident in the L1 Q
    // buffer and its K block is streamed into L0A per chunk. This lets each B
    // (KV) tile load L1 -> L0B exactly once per K chunk and be reused by both
    // halves' MMAs, halving the bmm1 L1->L0B traffic. C0 and C1 are the two 16 KiB
    // half tiles of one 32 KiB L0C slot (l0cBufId_); the slot ping-pongs per S2 and
    // bmm2 uses a separate 128 KiB L0C buffer.
    template <bool Pair = false>
    __aicore__ inline void IterateBmm1(RunInfoX& ri, bool preloaded = false, bool tail = false)
    {
        uint32_t slot = ri.loop % (Pair ? A16C4PairMemory::KV_SLOTS : A16C4Memory64::KV_SLOTS);
        ri.kvL1BufId = slot;
        auto kv = l1KvBuffers_[slot * A16C4Memory64::KV_BYTES].template ReinterpretCast<bfloat16_t>();
        uint32_t halfNum = (ri.actMSize + A16C4_HALF_ROWS - 1) / A16C4_HALF_ROWS;
        halfNum = Pair ? (tail ? 1U : A16C4_MAX_HALVES) : (halfNum > A16C4_MAX_HALVES ? A16C4_MAX_HALVES : halfNum);
        const uint32_t cubeM =
            !Pair && CompactRows && ri.actMSize <= A16C4_BLOCK_ELEMS ? A16C4_BLOCK_ELEMS : A16C4_HALF_ROWS;
        const uint32_t qFractalRows = FiaM12 ? A16C4_BLOCK_ELEMS : cubeM;
        // 每个 batch 4 个 query token、12 个 query head 时 actMSize==48，
        // 尾部 half 只有 16 个有效行；该 half 的 QK 按 m=16 发射（共 32+16=48 行），
        // 不再按 32 行补齐。
        const bool tailHalfShort =
            !Pair && !FiaM12 && halfNum == 2 && ri.actMSize == A16C4_HALF_ROWS + A16C4_BLOCK_ELEMS;
        const uint32_t kvRows = Pair ? A16C4_S2_ROWS : EffectiveKvRows(ri);
        auto q =
            l1QBuffers_[Pair ? (tail ? 2U : 1U) * A16C4Memory64::Q_BYTES : 0U].template ReinterpretCast<bfloat16_t>();
        auto l0a0 = l0ABuffers_.template ReinterpretCast<bfloat16_t>();
        // Streamed half1 K block sits just past the 36 KiB resident half0 Q.
        auto q1 =
            l0ABuffers_[A16C4_HALF_ROWS * A16C4Memory64::D * A16C4_BYTES_BF16].template ReinterpretCast<bfloat16_t>();
        const uint32_t qkCSlot = Pair ? (tail ? 1U : 0U) : l0cBufId_;
        auto c0 = l0CBuffers_[qkCSlot * A16C4Memory64::BMM1_SLOT_BYTES].template ReinterpretCast<float>();
        auto c1 = l0CBuffers_[qkCSlot * A16C4Memory64::BMM1_SLOT_BYTES + A16C4Memory64::BMM1_C1_OFFSET]
                      .template ReinterpretCast<float>();
        // Stage half0 Q into L0A. Only the first-S2 half0 may already be resident
        // in L1 (preloaded); otherwise fetch it from GM now.
        // Within one Q block both Q halves are already staged -- half0 in
        // L0A[0,36KiB) and half1 in the L1 Q slot -- and neither is touched by
        // bmm2 (which only uses L0A[36KiB,52KiB) for P). So only the first S2 of
        // a block needs to (re)load Q; every other S2 reuses the resident copies
        // and issues no GM(Q)->L1 or L1->L0A traffic. The Mutex Lock/Unlock pairs
        // are kept in place, only the DMA/LoadData ops are skipped, so the
        // hardware buffer-id sync topology is unchanged.
        if constexpr (!Pair) {
            if (!ri.isFirstS2Loop) {
                Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0);
                Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0);
                Mutex::Lock<PIPE_MTE1>(Q_L1_BUFFER_ID0);
                Mutex::Lock<PIPE_MTE1>(L0A_BUFFER_ID0);
                Mutex::Unlock<PIPE_MTE1>(L0A_BUFFER_ID0);
                Mutex::Unlock<PIPE_MTE1>(Q_L1_BUFFER_ID0);
            } else {
                if (!preloaded) {
                    Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0);
                    CopyQueryHalf(q, ri, 0);
                    Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0);
                }
                Mutex::Lock<PIPE_MTE1>(Q_L1_BUFFER_ID0);
                Mutex::Lock<PIPE_MTE1>(L0A_BUFFER_ID0);
                LoadBf16(l0a0, q, qFractalRows, constInfo_.dSize, false, A16C4_HALF_ROWS);
                Mutex::Unlock<PIPE_MTE1>(L0A_BUFFER_ID0);
                Mutex::Unlock<PIPE_MTE1>(Q_L1_BUFFER_ID0);
                if (halfNum == 2) {
                    // Overwrite the single L1 Q half with half1 so its K blocks can
                    // be streamed into L0A during the K loop (MTE2 waits for the
                    // MTE1 read).
                    Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0);
                    CopyQueryHalf(q, ri, 1);
                    Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0);
                }
            }
        }
        // Pair mode consumes one ready token per page, before the wide QK.
        if (!Pair || !tail) {
            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::KV_READY);
            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::KV_READY + A16C4_AIV1_FLAG_OFFSET);
        }
        const bool streamQ = halfNum == 2 || (Pair && tail);
        Mutex::Lock<PIPE_M>(L0A_BUFFER_ID0);
        if (Pair && !tail) {
            Mutex::Lock<PIPE_M>(Q_SUFFIX_MUTEX_ID);
        }
        auto suffix = l0ABuffers_[Q_SUFFIX_OFFSET].template ReinterpretCast<bfloat16_t>();
        Mutex::Lock<PIPE_M>(L0C_BUFFER_ID0 + qkCSlot);
        if (streamQ) {
            Mutex::Lock<PIPE_MTE1>(Q_L1_BUFFER_ID0);
        }
        // K=128 (last K=64 with RoPE): each B tile is exactly 32 KiB.
        const uint32_t qkDim = Pair ? A16C4Memory64::D : constInfo_.dSize;
        for (uint32_t k = 0; k < qkDim; k += A16C4_K_CHUNK) {
            const uint32_t kd = qkDim - k < A16C4_K_CHUNK ? qkDim - k : A16C4_K_CHUNK;
            uint32_t id = L0B_BUFFER_ID0 + l0ABSlot_;
            auto b = l0BBuffers_[l0ABSlot_ * A16C4_L0B_TILE_BYTES].template ReinterpretCast<bfloat16_t>();
            const uint32_t qChunkSlot = Pair ? l0ABSlot_ : 0U;
            const uint32_t qChunkId = qChunkSlot == 0U ? L0A_BUFFER_ID1 : PAIR_Q_CHUNK1_MUTEX_ID;
            auto qChunk = q1[qChunkSlot * A16C4_HALF_ROWS * A16C4_K_CHUNK];
            Mutex::Lock<PIPE_MTE1>(id);
            LoadBf16(b, kv[k * A16C4_S2_ROWS], kvRows, kd, false, A16C4_S2_ROWS);
            Mutex::Unlock<PIPE_MTE1>(id);
            const bool resident = Pair && !tail && k >= Q_SUFFIX_START;
            if (streamQ && !resident) {
                Mutex::Lock<PIPE_MTE1>(qChunkId);
                const uint32_t qRows = tailHalfShort ? A16C4_BLOCK_ELEMS : A16C4_HALF_ROWS;
                LoadBf16(qChunk, q, qRows, kd, false, A16C4_HALF_ROWS, 0, k / A16C4_BLOCK_ELEMS);
                Mutex::Unlock<PIPE_MTE1>(qChunkId);
            }
            Mutex::Lock<PIPE_M>(id);
            MmadParams p;
            p.m = FiaM12 ? qfmla_a16c4::kFiaDecodeHeads : cubeM;
            p.n = kvRows;
            p.k = kd;
            p.cmatrixInitVal = (k == 0);
            p.cmatrixSource = false;
            p.unitFlag = 0;
            MmadParams pTail = p;
            if (tailHalfShort) {
                pTail.m = A16C4_BLOCK_ELEMS;
            }
            if (!(Pair && tail)) {
                Mmad(c0, l0a0[k * qFractalRows], b, p);
            }
            if (resident) {
                Mmad(c1, suffix[(k - Q_SUFFIX_START) * A16C4_HALF_ROWS], b, p);
            } else if (streamQ) {
                Mutex::Lock<PIPE_M>(qChunkId);
                if (Pair && tail) {
                    Mmad(c0, qChunk, b, p);
                } else {
                    Mmad(c1, qChunk, b, pTail);
                }
                Mutex::Unlock<PIPE_M>(qChunkId);
            }
            Mutex::Unlock<PIPE_M>(id);
            l0ABSlot_ ^= 1;
        }
        if (streamQ) {
            Mutex::Unlock<PIPE_MTE1>(Q_L1_BUFFER_ID0);
        }
        Mutex::Unlock<PIPE_M>(L0C_BUFFER_ID0 + qkCSlot);
        if (Pair && !tail) {
            Mutex::Unlock<PIPE_M>(Q_SUFFIX_MUTEX_ID);
        }
        Mutex::Unlock<PIPE_M>(L0A_BUFFER_ID0);
        // Publish each half, keeping the per-half wait/set MM1 token pattern.
        for (uint32_t half = 0; half < halfNum; ++half) {
            const uint32_t mm1Slot = !Pair && halfNum == 1 ? (ri.loop & 1U) : half;
            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM1_FLAG + mm1Slot);
            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM1_FLAG + mm1Slot +
                                                                     A16C4_AIV1_FLAG_OFFSET);
            auto cc = (half == 0) ? c0 : c1;
            Mutex::Lock<PIPE_FIX>(L0C_BUFFER_ID0 + qkCSlot);
            auto out = ubMmResBuffers_[mm1Slot * (UB_MM1_RES_BUF_BYTES / 2)].template ReinterpretCast<float>();
            FixpipeMm1Half(out, cc, ri, tailHalfShort && half == 1U);
            Mutex::Unlock<PIPE_FIX>(L0C_BUFFER_ID0 + qkCSlot);
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM1_FLAG + mm1Slot);
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM1_FLAG + mm1Slot +
                                                                    A16C4_AIV1_FLAG_OFFSET);
        }
        // KV slot stays live until IterateBmm2 finishes its V reads (KV_FREE there).
    }
    __aicore__ inline void FixpipeMm1Half(const LocalTensor<float>& dstTensor, const LocalTensor<float>& l0C,
                                          RunInfoX& ri, bool shortTail = false)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> f;
        f.nSize = ((uint32_t)ri.actSingleLoopS2Size + A16C4_FP32_ALIGN_ELEMS - 1) / A16C4_FP32_ALIGN_ELEMS *
                  A16C4_FP32_ALIGN_ELEMS;
        const bool singleLane = CompactRows && ri.actMSize <= A16C4_BLOCK_ELEMS;
        f.mSize = singleLane ? A16C4_BLOCK_ELEMS : A16C4_HALF_ROWS; // one cube half; dualDst splits 16 rows per AIV
        if constexpr (FiaM12) {
            // NZ storage still occupies one fractal; FIX delivers six valid rows to each AIV.
            f.mSize = qfmla_a16c4::kFiaDecodeHeads;
        }
        // De-padded tail half produced 16 valid c1 rows -> L0C M extent 16,
        // single 16-row dst to AIV0 (AIV1 owns no tail rows).
        if (shortTail) {
            f.mSize = A16C4_BLOCK_ELEMS;
        }
        f.srcStride = shortTail ? A16C4_BLOCK_ELEMS : (FiaM12 ? A16C4_BLOCK_ELEMS : f.mSize);
        f.dstStride = s2BaseSize;
        f.dualDstCtl = shortTail ? 0 : (singleLane ? 0 : 1);
        f.subBlockId = false;
        f.params.ndNum = 1;
        f.params.srcNdStride = 0;
        f.params.dstNdStride = 0;
        Fixpipe<float, float, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, f);
    }
    // Single m=64 MMA per N block. P[64,128] is assembled directly in
    // L0A from the two 32-row L1 P halves, one 16-row m-fractal at a time, with
    // a 4-fractal k-stride so the tile is a canonical [kfrac][mfrac=4] operand.
    // The 64 rows are ordered [h0_aiv0, h1_aiv0, h0_aiv1, h1_aiv1] so the single
    // 64-row dualDst fixpipe lands each AIV's half0/half1 in the two 16-row
    // sub-regions the (unchanged) vector block expects. C is one 64x512 tile in
    // one 128 KiB L0C buffer, so bmm2 emits 4 MMAs + 1 fixpipe instead of
    // 8 MMAs + 2 fixpipes per task.
    template <bool Pair = false>
    __aicore__ inline void IterateBmm2(RunInfoX& ri, bool tail = false)
    {
        uint32_t slot = ri.loop % (Pair ? A16C4PairMemory::KV_SLOTS : A16C4Memory64::KV_SLOTS);
        auto v = l1KvBuffers_[slot * A16C4Memory64::KV_BYTES].template ReinterpretCast<bfloat16_t>();
        // A[64,128] staged at [36 KiB, 52 KiB), the region P used to occupy.
        auto a =
            l0ABuffers_[A16C4_HALF_ROWS * A16C4Memory64::D * A16C4_BYTES_BF16].template ReinterpretCast<bfloat16_t>();
        uint32_t halfNum = (ri.actMSize + A16C4_HALF_ROWS - 1) / A16C4_HALF_ROWS;
        halfNum = Pair ? (tail ? 1U : A16C4_MAX_HALVES) : (halfNum > A16C4_MAX_HALVES ? A16C4_MAX_HALVES : halfNum);
        const uint32_t pvM = (FiaM12 || (!Pair && CompactRows && ri.actMSize <= A16C4_BLOCK_ELEMS)) ?
                                 A16C4_BLOCK_ELEMS :
                                 (halfNum == 1 ? A16C4_HALF_ROWS : A16C4Memory64::M);
        const uint32_t kvRows = Pair ? A16C4_S2_ROWS : EffectiveKvRows(ri);
        auto c = l0CBuffers_[A16C4Memory64::BMM2_L0C_OFFSET].template ReinterpretCast<float>();
        uint32_t pSlot0 = Pair ? (tail ? 2U : 0U) : (ri.loop * A16C4_MAX_HALVES) % A16C4Memory64::P_SLOTS;
        uint32_t pSlot1 = Pair ? 1U : (ri.loop * A16C4_MAX_HALVES + 1) % A16C4Memory64::P_SLOTS;
        CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::P_READY + pSlot0);
        CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::P_READY + pSlot0 +
                                                                  A16C4_AIV1_FLAG_OFFSET);
        if constexpr (!Pair) {
            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG);
            CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG + A16C4_AIV1_FLAG_OFFSET);
        }
        auto p0 = l1PBuffers_[pSlot0 * A16C4Memory64::P_BYTES].template ReinterpretCast<bfloat16_t>();
        if (halfNum == 2) {
            if constexpr (!Pair) {
                CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::P_READY + pSlot1);
                CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::P_READY + pSlot1 +
                                                                          A16C4_AIV1_FLAG_OFFSET);
            }
            if constexpr (!Pair) {
                CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG + 1);
                CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG + 1 +
                                                                         A16C4_AIV1_FLAG_OFFSET);
            }
        }
        // The 16 KiB P tile overlaps both streamed Q chunk buffers in the paired path.
        Mutex::Lock<PIPE_MTE1>(L0A_BUFFER_ID1);
        if constexpr (Pair) {
            Mutex::Lock<PIPE_MTE1>(PAIR_Q_CHUNK1_MUTEX_ID);
        }
        LoadPFrac(a, 0, p0, 0, pvM, kvRows); // rows 0-15  : half0, AIV0
        if (pvM > A16C4_BLOCK_ELEMS) {
            LoadPFrac(a, halfNum == 1 ? 1 : 2, p0, 1, pvM, kvRows);
        } // rows 32-47 : half0, AIV1
        if (halfNum == 2) {
            if constexpr (Pair) {
                // Both B ping-pong slots can be filled while P1 becomes available.
                for (uint32_t n = 0; n < 2; ++n) {
                    const auto slot = l0ABSlot_ ^ n;
                    const auto id = L0B_BUFFER_ID0 + slot;
                    auto vChunk = l0BBuffers_[slot * A16C4_L0B_TILE_BYTES].template ReinterpretCast<bfloat16_t>();
                    Mutex::Lock<PIPE_MTE1>(id);
                    LoadBf16(vChunk, v[n * A16C4_S2_ROWS * A16C4_NOPE_GROUP_D], kvRows, A16C4_S2_ROWS, true,
                             A16C4_S2_ROWS);
                    Mutex::Unlock<PIPE_MTE1>(id);
                }
                // P0 is safe to load independently of P1. The M pipe still waits
                // for the entire L0A staging lock before the wide PV consumes it.
                CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::P_READY + pSlot1);
                CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::P_READY + pSlot1 +
                                                                          A16C4_AIV1_FLAG_OFFSET);
            }
            auto p1 = l1PBuffers_[pSlot1 * A16C4Memory64::P_BYTES].template ReinterpretCast<bfloat16_t>();
            LoadPFrac(a, 1, p1, 0, pvM, kvRows); // rows 16-31 : half1, AIV0
            LoadPFrac(a, 3, p1, 1, pvM, kvRows); // rows 48-63 : half1, AIV1
        }
        if constexpr (Pair) {
            Mutex::Unlock<PIPE_MTE1>(PAIR_Q_CHUNK1_MUTEX_ID);
        }
        Mutex::Unlock<PIPE_MTE1>(L0A_BUFFER_ID1);
        Mutex::Lock<PIPE_M>(L0A_BUFFER_ID1);
        if constexpr (Pair) {
            Mutex::Lock<PIPE_M>(PAIR_Q_CHUNK1_MUTEX_ID);
        }
        for (uint32_t n = 0; n < A16C4_OUTPUT_NBLOCKS; ++n) {
            uint32_t id = L0B_BUFFER_ID0 + l0ABSlot_;
            auto b = l0BBuffers_[l0ABSlot_ * A16C4_L0B_TILE_BYTES].template ReinterpretCast<bfloat16_t>();
            if (!Pair || halfNum != 2 || n >= 2) {
                Mutex::Lock<PIPE_MTE1>(id);
                LoadBf16(b, v[n * A16C4_S2_ROWS * A16C4_NOPE_GROUP_D], kvRows, A16C4_S2_ROWS, true, A16C4_S2_ROWS);
                Mutex::Unlock<PIPE_MTE1>(id);
            }
            Mutex::Lock<PIPE_M>(id);
            Mutex::Lock<PIPE_M>(A16C4Memory64::L0C_BMM2_MUTEX_ID + n);
            MmadParams mp;
            mp.m = FiaM12 ? qfmla_a16c4::kFiaDecodeHeads : pvM;
            mp.n = A16C4_S2_ROWS;
            mp.k = kvRows;
            mp.cmatrixInitVal = true;
            mp.cmatrixSource = false;
            mp.unitFlag = 0;
            Mmad(c[n * A16C4Memory64::M * A16C4_S2_ROWS], a, b, mp);
            Mutex::Unlock<PIPE_M>(A16C4Memory64::L0C_BMM2_MUTEX_ID + n);
            Mutex::Unlock<PIPE_M>(id);
            l0ABSlot_ ^= 1;
        }
        if constexpr (Pair) {
            Mutex::Unlock<PIPE_M>(PAIR_Q_CHUNK1_MUTEX_ID);
        }
        Mutex::Unlock<PIPE_M>(L0A_BUFFER_ID1);
        // MTE1 queue released both P slots after their LoadPFrac above.
        CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::P_FREE + pSlot0);
        CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::P_FREE + pSlot0 +
                                                                 A16C4_AIV1_FLAG_OFFSET);
        if (halfNum == 2) {
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::P_FREE + pSlot1);
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::P_FREE + pSlot1 +
                                                                     A16C4_AIV1_FLAG_OFFSET);
        }
        auto out0 = ubMmResBuffers_[UB_MM1_RES_BUF_BYTES].template ReinterpretCast<float>();
        for (uint32_t n = 0; n < A16C4_OUTPUT_NBLOCKS; ++n) {
            if constexpr (Pair) {
                if (n % A16C4Memory64::PAIR_PV_BLOCKS_PER_GROUP == 0) {
                    for (uint32_t h = 0; h < halfNum; ++h) {
                        CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG + h);
                        CrossCoreWaitFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG + h +
                                                                                 A16C4_AIV1_FLAG_OFFSET);
                    }
                }
            }
            Mutex::Lock<PIPE_FIX>(A16C4Memory64::L0C_BMM2_MUTEX_ID + n);
            FixpipeMm2Part(out0[n * A16C4_NOPE_GROUP_D], c[n * A16C4Memory64::BMM2_NFRAC_ELEMS], pvM);
            Mutex::Unlock<PIPE_FIX>(A16C4Memory64::L0C_BMM2_MUTEX_ID + n);
            if constexpr (Pair) {
                if ((n + 1U) % A16C4Memory64::PAIR_PV_BLOCKS_PER_GROUP == 0) {
                    for (uint32_t h = 0; h < halfNum; ++h) {
                        CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG + h);
                        CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG + h +
                                                                                A16C4_AIV1_FLAG_OFFSET);
                    }
                }
            }
        }
        // Ping-pong the bmm1 slot so the next S2's bmm1 MMA/fixpipe never waits on
        // this one; bmm2 lives in its own buffer, so nothing here blocks it.
        l0cBufId_ ^= 1;
        if constexpr (!Pair) {
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG);
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG + A16C4_AIV1_FLAG_OFFSET);
            if (halfNum == 2) {
                CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG + 1);
                CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_FIX>(A16C4Memory64::MM2_FLAG + 1 +
                                                                        A16C4_AIV1_FLAG_OFFSET);
            }
        }
        // Both halves have finished their MTE1 reads of the shared KV slot.
        // The paired page remains live after PV64. The MTE1 FIFO releases
        // it only after the last PV32 input DMA, before any new MTE3 writer.
        if (!Pair || tail) {
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::KV_FREE);
            CrossCoreSetFlag<A16C4_CROSS_CORE_FLAG_GROUP, PIPE_MTE1>(A16C4Memory64::KV_FREE + A16C4_AIV1_FLAG_OFFSET);
        }
    }
    // Load one 16-row m-fractal of a 32-row L1 P tile (pitch 32 -> k-stride 2)
    // into m-fractal slot `frac` of the 64-row L0A A tile (k-stride 4).
    __aicore__ inline void LoadPFrac(const LocalTensor<bfloat16_t>& a, uint32_t frac,
                                     const LocalTensor<bfloat16_t>& src, uint32_t mStart, uint32_t pvM, uint32_t kvRows)
    {
        LoadData2DParamsV2 p;
        p.mStartPosition = mStart;
        p.kStartPosition = 0;
        p.mStep = 1;
        p.kStep = kvRows / A16C4_BLOCK_ELEMS;              // aligned short-K extent, <= 128
        p.srcStride = A16C4_HALF_ROWS / A16C4_BLOCK_ELEMS; // 32-row P pitch -> 2 fractals
        p.dstStride = pvM / A16C4_BLOCK_ELEMS;             // 64-row A tile -> 4 fractals per k
        p.ifTranspose = false;
        LoadData(a[frac * A16C4_FRACTAL_ELEMS], src, p); // one fractal = 256 bf16 elements
    }
    // One 128-column slice of the 64x512 bmm2 C tile. nSize=128 keeps
    // dstStride at the full 512-column pitch so the four slices land exactly where
    // the AIV expects the single 512-column result.
    __aicore__ inline void FixpipeMm2Part(const LocalTensor<float>& dstTensor, const LocalTensor<float>& l0C,
                                          uint32_t pvM)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> f;
        f.nSize = A16C4_NOPE_GROUP_D;
        f.mSize = FiaM12 ? qfmla_a16c4::kFiaDecodeHeads : pvM;
        f.srcStride = pvM;
        f.dstStride = ((uint32_t)dVBaseSize + A16C4_BLOCK_ELEMS - 1) / A16C4_BLOCK_ELEMS * A16C4_BLOCK_ELEMS;
        f.dualDstCtl = CompactRows && pvM == A16C4_BLOCK_ELEMS ? 0 : 1;
        f.subBlockId = false;
        f.params.ndNum = 1;
        f.params.srcNdStride = 0;
        f.params.dstNdStride = 0;
        Fixpipe<float, float, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, f);
    }
    __aicore__ inline void FixpipeMm2Full(const LocalTensor<float>& dstTensor, const LocalTensor<float>& l0C)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> f;
        f.nSize = ((uint32_t)constInfo_.dSizeV + A16C4_FP32_ALIGN_ELEMS - 1) / A16C4_FP32_ALIGN_ELEMS *
                  A16C4_FP32_ALIGN_ELEMS;
        f.mSize = A16C4Memory64::M; // one 64-row tile; dualDst splits 32 rows per AIV
        f.srcStride = A16C4Memory64::M;
        f.dstStride = ((uint32_t)dVBaseSize + A16C4_BLOCK_ELEMS - 1) / A16C4_BLOCK_ELEMS * A16C4_BLOCK_ELEMS;
        f.dualDstCtl = 1;
        f.params.ndNum = 1;
        f.params.srcNdStride = 0;
        f.params.dstNdStride = 0;
        Fixpipe<float, float, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, f);
    }
};
} // namespace BaseApi
#endif // MIXED_QUANT_FLASH_MLA_BLOCK_CUBE_A16C4_M64_H
