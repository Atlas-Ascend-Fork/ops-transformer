/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once
#include "../../chunk_gated_delta_rule_paired_config.h"
#include "../../arch35/utils/chunk_gated_delta_rule_layout.h"
#include "chunk_gated_delta_rule_utils_arch92.h"

namespace ChunkGatedDeltaRuleArch92 {
using namespace AscendC;

// This is an operator-private v1 storage contract, not an unverified SDK/Catlass 960 tag.
// The supported target architecture supplies these resources. Static assertions below
// bound the address map; Host does not add a separate runtime capacity-admission rule.
struct FusedLayout : private ChunkGatedDeltaRule::FusedLayout {
    using Shared = ChunkGatedDeltaRule::FusedLayout;

public:
    // Only expose the shared tile and L1 constants. A6 defines its own UB views and slice sizes below.
    using Shared::CHUNK, Shared::HALF_CHUNK, Shared::DIM, Shared::MUTEX_COUNT;
    using Shared::L1_TILE_BYTES, Shared::L1_INVERSE_OFFSET, Shared::L1_RAW_KCD_OFFSET, Shared::L1_VBETA_OFFSET;
    using Shared::L1_KCD_QPRIME_OFFSET, Shared::L1_RESIDUAL_OFFSET, Shared::L1_KG_OFFSET, Shared::L1_MASKED_QKT_OFFSET;
    using Shared::L1_SLOT_BYTES, Shared::L1_SLOT_STRIDE_BYTES, Shared::L1_STATE_OFFSET;

    struct PlatformTraits {
        // Keep the fixed 376 KiB address map; removing Host capacity checks does not
        // expand it. Any space outside this map remains unused by the operator.
        static constexpr uint32_t UB_SIZE = 376 * 1024;
        static constexpr uint32_t L1_SIZE = 512 * 1024;
        static constexpr uint32_t L0A_SIZE = 64 * 1024;
        static constexpr uint32_t L0B_SIZE = 64 * 1024;
        // Temporary [0,64), residual [64,96), output [96,128) KiB.
        // Describe the address map actually used, not the device's total L0C.
        static constexpr uint32_t L0C_SIZE = 128 * 1024;
        static constexpr uint32_t AIVS_PER_GROUP = 1;
    };
    using ArchTag = PlatformTraits; // Keep Compute's capacity accessor names without a Catlass dependency.
    // Views extend from the chosen offset to the storage limit. Their GetSize() is NOT
    // the allocation size of the individual matrix; the address map owns those lifetimes.
    struct BufferViews {
        template <typename T>
        __aicore__ static inline LocalTensor<T> Ub(uint32_t x)
        {
            return At<T, TPosition::VECCALC, ArchTag::UB_SIZE>(x);
        }
        template <typename T>
        __aicore__ static inline LocalTensor<T> L1(uint32_t x)
        {
            return At<T, TPosition::A1, ArchTag::L1_SIZE>(x);
        }
        template <typename T>
        __aicore__ static inline LocalTensor<T> L0A(uint32_t x)
        {
            return At<T, TPosition::A2, ArchTag::L0A_SIZE>(x);
        }
        template <typename T>
        __aicore__ static inline LocalTensor<T> L0B(uint32_t x)
        {
            return At<T, TPosition::B2, ArchTag::L0B_SIZE>(x);
        }
        template <typename T>
        __aicore__ static inline LocalTensor<T> L0C(uint32_t x)
        {
            return At<T, TPosition::CO1, ArchTag::L0C_SIZE>(x);
        }

    private:
        template <typename T, TPosition p, uint32_t size>
        __aicore__ static inline LocalTensor<T> At(uint32_t x)
        {
            return LocalTensor<T>(p, x, x <= size ? (size - x) / sizeof(T) : 0);
        }
    };
    static constexpr uint32_t STATE_SLICE_ELEMS = DIM * DIM;
    static constexpr uint32_t SCORE_SLICE_ELEMS = CHUNK * CHUNK;
    static constexpr uint32_t UB_WORKSPACE_BYTES = PlatformTraits::UB_SIZE;
    static_assert(CHUNK == PairedConfig::CHUNK_SIZE && DIM == PairedConfig::HEAD_DIM,
                  "A6 tiling and kernel tile dimensions must agree");
    static_assert(L1_SLOT_STRIDE_BYTES == PlatformTraits::L1_SIZE / 2, "shared L1 slots must remain half an L1 apart");
    // UB (KiB): S32 [0,64); L [64,80); inverse work [80,96);
    // P pub slots [96,104)/[104,112); inverse pub [112,120)/[120,128);
    // Gram slots [128,144)/[144,160): full producer Gram or compact peer half;
    // Q/K/V [160,208);
    // BF16 state/product staging [208,240); scalar/index [240,248);
    // Paired IB scratch [247,247+1/32)KiB lies in the unused scalar gap.
    // Stage0 [248,312), Stage1 [312,376). No identity matrix in UB.
    static constexpr uint32_t UB_STATE_DELTA_BF16_OFFSET = 208 * 1024;
    static constexpr uint32_t UB_PREFIX_DIRECT_BYTES = 16 * 1024;
    static constexpr uint32_t UB_STAGE1_SLOT_BYTES = 64 * 1024;
    static constexpr uint32_t UB_PREFIX_DIRECT0_OFFSET = 128 * 1024;
    static constexpr uint32_t UB_PREFIX_DIRECT1_OFFSET = 144 * 1024;
    static constexpr uint32_t UB_STAGE1_PUB0_OFFSET = 248 * 1024;
    static constexpr uint32_t UB_STAGE1_PUB1_OFFSET = 312 * 1024;
    __aicore__ static inline uint32_t PrefixDirectOffset(uint32_t s)
    {
        return s == 0 ? UB_PREFIX_DIRECT0_OFFSET : UB_PREFIX_DIRECT1_OFFSET;
    }
    __aicore__ static inline uint32_t PrefixTransformsUbOffset(uint32_t s)
    {
        return s == 0 ? UB_STAGE1_PUB0_OFFSET : UB_STAGE1_PUB1_OFFSET;
    }
    static_assert(UB_STAGE1_PUB1_OFFSET + UB_STAGE1_SLOT_BYTES == UB_WORKSPACE_BYTES,
                  "A6 v1 UB map must occupy exactly 376 KiB");
    static_assert(PlatformTraits::AIVS_PER_GROUP == 1, "arch92 v1 requires a 1C1V kernel type");
    static_assert(2 * HALF_CHUNK == CHUNK, "two 32-row inverse blocks must cover one chunk");
    static_assert(sizeof(bfloat16_t) == 2 && sizeof(float) == 4, "A6 v1 storage map assumes BF16=2B and FP32=4B");
    static_assert(STATE_SLICE_ELEMS * sizeof(float) == 64 * 1024,
                  "reserve the maximum unsplit FP32 state; paired groups consume only their Dv64 rows");
    static_assert(2 * SCORE_SLICE_ELEMS * sizeof(bfloat16_t) == UB_PREFIX_DIRECT_BYTES,
                  "each Gram slot contains complete KKT and QKT matrices");
    static_assert(UB_PREFIX_DIRECT0_OFFSET + UB_PREFIX_DIRECT_BYTES == UB_PREFIX_DIRECT1_OFFSET &&
                      UB_PREFIX_DIRECT1_OFFSET + UB_PREFIX_DIRECT_BYTES == 160 * 1024,
                  "Gram slots must remain separate from the Q/K/V input region");
    static_assert(UB_STATE_DELTA_BF16_OFFSET + STATE_SLICE_ELEMS * sizeof(bfloat16_t) == 240 * 1024,
                  "BF16 state/product staging must end before scalar and index storage");
    static_assert(UB_STAGE1_SLOT_BYTES == 4 * CHUNK * DIM * sizeof(bfloat16_t) &&
                      UB_STAGE1_SLOT_BYTES == STATE_SLICE_ELEMS * sizeof(float),
                  "each Stage holds either four inputs or one complete FP32 product");
    static_assert(248 * 1024 == UB_STAGE1_PUB0_OFFSET &&
                      UB_STAGE1_PUB0_OFFSET + UB_STAGE1_SLOT_BYTES == UB_STAGE1_PUB1_OFFSET,
                  "Stage slots must start after scalar storage and must not overlap");
    static_assert(L1_TILE_BYTES == 16 * 1024 && L1_INVERSE_OFFSET + SCORE_SLICE_ELEMS * sizeof(bfloat16_t) +
                                                        HALF_CHUNK * HALF_CHUNK * sizeof(bfloat16_t) <=
                                                    L1_RAW_KCD_OFFSET,
                  "L1 inverse and its compact intermediate must fit before rawKcd");
    static_assert(L1_RAW_KCD_OFFSET + L1_TILE_BYTES == L1_VBETA_OFFSET &&
                      L1_VBETA_OFFSET + L1_TILE_BYTES == L1_KCD_QPRIME_OFFSET &&
                      L1_KCD_QPRIME_OFFSET + 2 * L1_TILE_BYTES == L1_RESIDUAL_OFFSET &&
                      L1_RESIDUAL_OFFSET + L1_TILE_BYTES == L1_KG_OFFSET &&
                      L1_KG_OFFSET + L1_TILE_BYTES == L1_MASKED_QKT_OFFSET &&
                      L1_MASKED_QKT_OFFSET + SCORE_SLICE_ELEMS * sizeof(bfloat16_t) <= L1_SLOT_BYTES,
                  "L1 chunk operands must keep their shared producer/consumer offsets");
    static_assert(L1_STATE_OFFSET >= L1_SLOT_BYTES, "shared S must not overlap chunk slot 0");
    static_assert(L1_SLOT_STRIDE_BYTES + L1_SLOT_BYTES <= ArchTag::L1_SIZE, "chunk slots exceed L1");
    static_assert(L1_STATE_OFFSET + DIM * DIM * sizeof(bfloat16_t) <= L1_SLOT_STRIDE_BYTES,
                  "shared state overlaps slot 1");
};

// Vector-only UB views. The shared Stage and Gram ranges are checked in FusedLayout.
struct VectorLayout : FusedLayout {
    static constexpr uint32_t RAW_G = 240 * 1024, RAW_BETA = 242 * 1024;
    static constexpr uint32_t BETA_COMPACT = 244 * 1024, BETA_FP32 = BETA_COMPACT + 256;
    static constexpr uint32_t G0 = BETA_FP32 + 256, G1 = G0 + 256;
    static constexpr uint32_t EXP_G = G1 + 256, GATHER = EXP_G + 256;
    static constexpr uint32_t BULK_GATHER_G = GATHER + CHUNK * sizeof(uint32_t);
    static constexpr uint32_t BULK_GATHER_BETA = BULK_GATHER_G + CHUNK * sizeof(uint32_t);
    // BF16 Gather reads two offset registers. Start Kg's FP32 coefficient
    // scratch AFTER that read-only padding, not immediately after its table.
    static constexpr uint32_t KG_DECAY = BULK_GATHER_BETA + 2 * CHUNK * sizeof(uint32_t);
    static constexpr uint32_t MATRIX_ELEMS = CHUNK * DIM;
    static constexpr uint32_t HALF_VALUE_DIM = PairedConfig::VALUE_ROWS;
    static constexpr uint32_t STATE_OFFSET = 0, LOWER_OFFSET = 64 * 1024;
    static constexpr uint32_t INVERSE_WORK_OFFSET = 80 * 1024;
    static constexpr uint32_t P_PUBLISH_OFFSET = 96 * 1024, INVERSE_PUBLISH_OFFSET = 112 * 1024;
    static constexpr uint32_t Q_OFFSET = 160 * 1024, K_OFFSET = 176 * 1024, V_OFFSET = 192 * 1024;
    static constexpr uint32_t BULK_GATE_HEADS = 32;
    // Paired key preparation consumes only the low [32,128] BF16 rows.
    // Reuse Q's upper 8 KiB for g[64,32] FP32 and K's upper 4 KiB for
    // beta[64,32] BF16. Neither range aliases compact gates or a Stage.
    static constexpr uint32_t BULK_G_OFFSET = Q_OFFSET + HALF_CHUNK * DIM * sizeof(bfloat16_t);
    static constexpr uint32_t BULK_BETA_OFFSET = K_OFFSET + HALF_CHUNK * DIM * sizeof(bfloat16_t);
    static_assert(CHUNK * BLOCK_SIZE == RAW_BETA - RAW_G && CHUNK * BLOCK_SIZE == BETA_COMPACT - RAW_BETA,
                  "both padded gate DMA areas must hold a complete chunk");
    static_assert(CHUNK * sizeof(float) == 256 && CHUNK * sizeof(uint32_t) == 256,
                  "G/beta/index vector slots must match the complete chunk");
    static_assert(KG_DECAY % (CHUNK * sizeof(float)) == 0 &&
                      KG_DECAY + CHUNK * sizeof(float) <= PairedConfig::SYNC_UB_OFFSET &&
                      PairedConfig::SYNC_UB_OFFSET + PairedConfig::SIGNAL_BYTES <= UB_STAGE1_PUB0_OFFSET,
                  "Gather padding, aligned Kg coefficients and IB scratch must fit before Stage0");
    static_assert(BULK_G_OFFSET + CHUNK * BULK_GATE_HEADS * sizeof(float) == K_OFFSET &&
                      BULK_BETA_OFFSET + CHUNK * BULK_GATE_HEADS * sizeof(bfloat16_t) <= V_OFFSET,
                  "bulk gates must fit unused Q/K upper rows without touching another input");
    static_assert(Q_OFFSET + MATRIX_ELEMS * sizeof(bfloat16_t) == K_OFFSET &&
                      K_OFFSET + MATRIX_ELEMS * sizeof(bfloat16_t) == V_OFFSET &&
                      V_OFFSET + MATRIX_ELEMS * sizeof(bfloat16_t) == UB_STATE_DELTA_BF16_OFFSET,
                  "the combined QKV clear must stop before BF16 staging");
};
} // namespace ChunkGatedDeltaRuleArch92
