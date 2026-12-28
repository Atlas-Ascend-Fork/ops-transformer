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
 * \file quant_flash_attn_block_cube_mxfp8.h
 * \brief
 */
#ifndef QUANT_FLASH_ATTN_BLOCK_CUBE_MXFP8_H_
#define QUANT_FLASH_ATTN_BLOCK_CUBE_MXFP8_H_
#include "../../../common/op_kernel/offset_calculator.h"
#include "../../../common/op_kernel/matmul.h"
#include "../../../common/op_kernel/FixpipeOut.h"
#include "../../../common/op_kernel/arch35/infer_flash_attention_comm_arch35.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "../../../common/op_kernel/arch35/util_regbase.h"
#include "kernel_operator_list_tensor_intf.h"
#include "memory_copy_arch35_quant_flash_attn.h"
#include "quant_flash_attn_common_def.h"
using namespace AscendC;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace fa_base_matmul;
using namespace AttentionCommon;

namespace BaseApi {

template <LayOutTypeEnum LAYOUT, uint8_t kvLayoutType = 0, bool isPa = false>
__aicore__ inline constexpr GmFormat GetKVGmFormat()
{
    if constexpr (kvLayoutType == 0) {
        if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_BSH) {
            return GmFormat::BSND;
        } else if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_SBH) {
            return GmFormat::SBND;
        } else if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_BNSD) {
            return GmFormat::BNSD;
        } else if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_TND) {
            return GmFormat::TND;
        } else {
            return GmFormat::NTD;
        }
    } else if constexpr (kvLayoutType == 1) {
        return GmFormat::PA_BnBsND;
    } else if constexpr (kvLayoutType == 2) {
        return GmFormat::PA_BnNBsD;
    } else {
        return GmFormat::PA_NZ;
    }
}

// Only the enabled specialization owns the BF16 V-tail addressing objects.
template <bool hasVTail, GmFormat kvFormat>
struct QuantFlashAttnCubeVTailState {};

template <GmFormat kvFormat>
struct QuantFlashAttnCubeVTailState<true, kvFormat> {
    CopyKvGmToL1<bfloat16_t, kvFormat> copyVTailGmToL1_;
    FaGmTensor<bfloat16_t, kvFormat, int32_t, GmLayoutParams<kvFormat>::CATEGORY == FormatCategory::GM_KV_TND> vTailGm_;
    GlobalTensor<int32_t> vTailBttGm_;
};

template <typename INPUT_T, typename T, LayOutTypeEnum layout = LayOutTypeEnum::None,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned128,
          DTemplateType dVTemplateType = DTemplateType::Aligned128, uint8_t KvLayoutType = 0, bool useDn = false,
          bool isDAligned = true, bool hasVTail = false>
class QuantFlashAttnBlockCubeMxfp8
    : private QuantFlashAttnCubeVTailState<hasVTail, GetKVGmFormat<layout, KvLayoutType, (KvLayoutType > 0)>()> {
public:
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType;
    static constexpr uint32_t l1BaseD = 128;
    static constexpr uint32_t s2SplitSize =
        (dBaseSize == static_cast<uint32_t>(DTemplateType::Aligned256)) ? 128U : 256U;
    // K 维分片宽度: 保证 A[s2SplitSize x baseK] 能放进单个 L0A(32KB)
    static constexpr uint32_t L0_BUF_BYTES =
        (L0A_SIZE < L0B_SIZE ? L0A_SIZE : L0B_SIZE) * KB_TO_BYTES / DOUBLE_BUFFER_NUM;
    static constexpr uint32_t dBaseK =
        (dBaseSize <= L0_BUF_BYTES / s2SplitSize) ? dBaseSize : (L0_BUF_BYTES / s2SplitSize);
    static constexpr uint32_t MXFP_GROUP_SIZE = 32U;
    static constexpr uint32_t MXFP_DIVISOR_SIZE = 64U;
    static constexpr uint32_t MXFP_MULTI_BASE_SIZE = 2U;
    static constexpr LayOutTypeEnum LAYOUT = layout;
    static constexpr bool PAGE_ATTENTION = (KvLayoutType > 0);
    static constexpr bool USE_DN = useDn;
    static constexpr bool HAS_V_TAIL = hasVTail;
    // D=192 / D_v=128(config5) 场景 L1 超预算, 定向回退为 3 槽;
    // P 槽深度与 D 无关, producer(AIV) 领先 consumer(AIC) 恒为 2, 3 槽为理论下限
    static constexpr bool IS_MXFP8_D512 = (dBaseSize == 512U && dVBaseSize == 512U);
    static constexpr bool USE_3_P_SLOTS = (dBaseSize == 192U && dVBaseSize == 128U);
    static constexpr InnerMLayout Q_M_LAYOUT = USE_DN ? InnerMLayout::S1_ONLY_LAYOUT : InnerMLayout::GS1_MERGE_LAYOUT;

    static constexpr FixpipeConfig BMM2_FIXPIPE_CONFIG = {CO2Layout::ROW_MAJOR, true};
    static constexpr GmFormat Q_FORMAT = GetQueryGmFormat<layout>();
    static constexpr GmFormat KV_FORMAT = GetKVGmFormat<layout, KvLayoutType, PAGE_ATTENTION>();
    static constexpr GmFormat Q_SCALE_FORMAT = GetQueryScaleGmFormat<layout, USE_DN>();
    static constexpr GmFormat K_SCALE_FORMAT = GetKeyScaleGmFormat<layout, KvLayoutType, PAGE_ATTENTION>();
    static constexpr GmFormat V_SCALE_FORMAT = GetValueScaleGmFormat<layout, KvLayoutType, PAGE_ATTENTION>();

    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using SCALE_T = fp8_e8m0_t;
    using MM_T = T;

    // 静态Tensor布局与原TPipe/BufferManager分配顺序一致: L1 P -> Q -> KV, UB bmm2 -> bmm1
    static constexpr uint32_t L1_P_BUFCNT = (HAS_V_TAIL && !USE_3_P_SLOTS && !IS_MXFP8_D512) ? 4U : 3U;
    static constexpr uint32_t L1_Q_BUFCNT = 2U;
    static constexpr uint32_t L1_KV_BUFCNT = 4U;
    static constexpr uint32_t L1_P_BUF_BYTES =
        mBaseSize * s2BaseSize * sizeof(INPUT_T) + mBaseSize * s2BaseSize / MXFP_GROUP_SIZE +
        (HAS_V_TAIL ? mBaseSize * MXFP8_V_TAIL_BOUNDARY * sizeof(bfloat16_t) : 0U);
    static constexpr uint32_t MM_Q_BUF_BYTES =
        mBaseSize * dBaseSize * sizeof(INPUT_T) + mBaseSize * dBaseSize / MXFP_GROUP_SIZE * sizeof(SCALE_T);
    static constexpr uint32_t KV_SLOT_SIZE_S2 = dBaseSize == static_cast<uint32_t>(DTemplateType::Aligned256) ?
                                                    s2BaseSize :
                                                    (IS_MXFP8_D512 ? s2SplitSize / 2U : s2BaseSize / 2U);
    static constexpr uint32_t BMM2_BASE_K = IS_MXFP8_D512 ? s2SplitSize / 2U : s2SplitSize;
    static constexpr uint32_t BMM2_DV_TILE_SIZE = IS_MXFP8_D512 ? dVBaseSize / 2U : dVBaseSize;
    static constexpr uint32_t KV_SLOT_SIZE_D = (IS_MXFP8_D512 && USE_DN) ? BMM2_DV_TILE_SIZE : dBaseSize;
    static constexpr uint32_t BMM1_K_TILE_S2 = USE_DN ? s2SplitSize : s2SplitSize / 2U;
    static constexpr uint32_t BMM1_K_TILE_D = USE_DN ? dBaseK : KV_SLOT_SIZE_D;
    static constexpr uint32_t BMM1_K_SCALE_OFFSET = BMM1_K_TILE_S2 * BMM1_K_TILE_D;
    static constexpr uint32_t MM_KV_BUF_BYTES = KV_SLOT_SIZE_S2 * KV_SLOT_SIZE_D * sizeof(INPUT_T) +
                                                KV_SLOT_SIZE_S2 * KV_SLOT_SIZE_D / MXFP_GROUP_SIZE * sizeof(SCALE_T);

    // Arch35 MXFP8 D512 的 QK 结果和分两次搬出的 PV 结果分时共用一个 FP32 UB 槽。
    static constexpr uint32_t UB_MM1_RES_BUFCNT = IS_MXFP8_D512 ? 1U : 2U;
    static constexpr uint32_t UB_MM1_RES_BUF_BYTES = (mBaseSize / CV_RATIO) * s2BaseSize * sizeof(T) / 2U;
    static constexpr uint32_t UB_MM2_RES_BUF_BYTES = (mBaseSize / CV_RATIO) * BMM2_DV_TILE_SIZE * sizeof(T);

    static constexpr uint64_t CROSS_CORE_SYNC_MODE = 4U;
    static constexpr uint32_t CC_MM1_READY_0 = 0U;
    static constexpr uint32_t CC_MM1_READY_1 = 1U;
    static constexpr uint32_t CC_MM2_READY = 2U;
    static constexpr uint32_t CC_L1P_0 = 4U;
    static constexpr uint32_t CC_MM1_FREE_0 = 8U;
    static constexpr uint32_t CC_MM1_FREE_1 = 9U;
    static constexpr uint32_t CC_MM2_FREE = IS_MXFP8_D512 ? CC_MM1_FREE_0 : 10U;
    static_assert(CC_L1P_0 + L1_P_BUFCNT <= CC_MM1_FREE_0, "L1 P cross-core flag ids overlap UB free flag ids");

    // D512 无 BF16 V 尾块时，可分别释放两个 256 列的 FP32 结果块。
    static constexpr bool L0C_IS_SMALL_BUF =
        (mBaseSize * s2BaseSize * FLOAT_BYTES <= (L0C_SIZE * KB_TO_BYTES) / NUM_4 &&
         mBaseSize * dVBaseSize * FLOAT_BYTES <= (L0C_SIZE * KB_TO_BYTES) / NUM_4);
    static constexpr bool SPLIT_PV_L0C = IS_MXFP8_D512 && !HAS_V_TAIL;
    static constexpr uint32_t L0C_BUFCNT = (IS_MXFP8_D512 && HAS_V_TAIL) ? 1U : 2U;
    static constexpr uint32_t L0C_BUF_BYTES = (L0C_SIZE / (L0C_IS_SMALL_BUF ? NUM_4 : L0C_BUFCNT)) * KB_TO_BYTES;
    static_assert(L0C_BUFCNT * L0C_BUF_BYTES <= L0C_SIZE * KB_TO_BYTES, "static L0C buffers exceed 256KB");

    // 各HardEvent方向独立编号: L1 Q 0-1/KV 2-5, L0A 0-1/L0B 2-3, L0C 0-1
    static constexpr uint32_t Q_L1_BUFFER_ID0 = 0U;
    static constexpr uint32_t KV_L1_BUFFER_ID0 = 2U;
    static constexpr uint32_t L0A_BUFFER_ID0 = 0U;
    static constexpr uint32_t L0A_BUFFER_ID1 = 1U;
    static constexpr uint32_t L0B_BUFFER_ID0 = 2U;
    static constexpr uint32_t L0B_BUFFER_ID1 = 3U;
    static constexpr uint32_t L0C_BUFFER_ID0 = 0U;

    /* ============确定key scale的类型============= */
    template <uint8_t kvLayoutType>
    struct KeyScaleGmToL1Sel {
        using Type = std::conditional_t<(kvLayoutType == 3), // 3: PA_NZ
                                        CopyKeyScaleGmToL1<SCALE_T, K_SCALE_FORMAT, L1Format::NZ, ScaleTrans::NO_TRANS>,
                                        CopyKeyScaleGmToL1<SCALE_T, K_SCALE_FORMAT, L1Format::NZ, ScaleTrans::DN2NZ>>;
    };

    /* ============确定value scale的类型============= */
    template <uint8_t kvLayoutType>
    struct ValueScaleGmToL1Sel {
        using Type =
            std::conditional_t<(kvLayoutType == 3), // 3: PA_NZ
                               CopyValueScaleGmToL1<SCALE_T, V_SCALE_FORMAT, L1Format::NZ, ScaleTrans::NO_TRANS>,
                               CopyValueScaleGmToL1<SCALE_T, V_SCALE_FORMAT, L1Format::NZ, ScaleTrans::ND2NZ>>;
    };

    using L0AType =
        BuffersPolicyDB<BufferType::L0A, SyncType::INNER_CORE_SYNC, SyncMode::SET_WAIT_FLAG, IdSource::EXTERNAL>;
    using L0BType =
        BuffersPolicyDB<BufferType::L0B, SyncType::INNER_CORE_SYNC, SyncMode::SET_WAIT_FLAG, IdSource::EXTERNAL>;
    using KeyScaleGmToL1Type = typename KeyScaleGmToL1Sel<KvLayoutType>::Type;
    using ValueScaleGmToL1Type = typename ValueScaleGmToL1Sel<KvLayoutType>::Type;

    static constexpr bool IS_TND_LAYOUT =
        (LAYOUT == LayOutTypeEnum::LAYOUT_TND || LAYOUT == LayOutTypeEnum::LAYOUT_NTD);
    static constexpr bool Q_NEEDS_WZH = (GmLayoutParams<Q_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_TND);
    static constexpr bool KV_NEEDS_WZH = (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_TND);

    static constexpr ActualSeqLensMode Q_PARSER_MODE = GetQActSeqMode<LAYOUT>();

    using QSeqParserType = typename std::conditional<IS_TND_LAYOUT, ActualSeqLensParser<Q_PARSER_MODE, int32_t, true>,
                                                     ActualSeqLensParser<Q_PARSER_MODE, int32_t>>::type;

    static constexpr ActualSeqLensMode KV_PARSER_MODE = GetKvActSeqMode<LAYOUT, PAGE_ATTENTION>();

    using KvSeqParserType = typename std::conditional<(!PAGE_ATTENTION && IS_TND_LAYOUT),
                                                      ActualSeqLensParser<KV_PARSER_MODE, int32_t, true>,
                                                      ActualSeqLensParser<KV_PARSER_MODE, int32_t>>::type;

    using FaGmTensorQ = FaGmTensor<Q_T, Q_FORMAT, int32_t, Q_NEEDS_WZH>;
    using FaGmTensorKV = FaGmTensor<KV_T, KV_FORMAT, int32_t, KV_NEEDS_WZH>;
    using FaGmTensorQScale = FaGmTensor<SCALE_T, Q_SCALE_FORMAT, int32_t, Q_NEEDS_WZH>;
    using FaGmTensorKScale = FaGmTensor<SCALE_T, K_SCALE_FORMAT, int32_t, KV_NEEDS_WZH>;
    using FaGmTensorVScale = FaGmTensor<SCALE_T, V_SCALE_FORMAT, int32_t, KV_NEEDS_WZH>;

    using ConstInfoX = std::conditional_t<HAS_V_TAIL, ConstInfoVTail_t, ConstInfo_t>;
    using RunInfoX = std::conditional_t<HAS_V_TAIL, RunInfoVTailX, ::RunInfoX>;
    /* =====================GM变量(with layout)==================== */
    FaGmTensorQ queryGm_;
    FaGmTensorKV keyGm_;
    FaGmTensorKV valueGm_;
    FaGmTensorQScale queryScaleGm_;
    FaGmTensorKScale keyScaleGm_;
    FaGmTensorVScale valueScaleGm_;
    GlobalTensor<int32_t> blockTableGm_;

    QSeqParserType* qSeqParserPtr_ = nullptr;
    KvSeqParserType* kvSeqParserPtr_ = nullptr;

    CopyQueryGmToL1<Q_T, Q_FORMAT, L1Format::NZ, Q_M_LAYOUT> copyQueryGmToL1_;
    CopyKvGmToL1<KV_T, KV_FORMAT> copyKvGmToL1_;
    CopyQueryScaleGmToL1<SCALE_T, Q_SCALE_FORMAT, L1Format::NZ, Q_M_LAYOUT> copyQueryScaleGmToL1_;
    KeyScaleGmToL1Type copyKeyScaleGmToL1_;
    ValueScaleGmToL1Type copyValueScaleGmToL1_;

    /* =====================LocalBuffer变量====================*/
    LocalTensor<uint8_t> ubBmm2ResBuf_;
    LocalTensor<uint8_t> ubBmm1ResBuffers_;
    LocalTensor<uint8_t> l1PBuffers_;
    LocalTensor<uint8_t> l1QBuffers_;
    LocalTensor<uint8_t> l1KVBuffers_;
    LocalTensor<uint8_t> l0CBuffers_;
    uint32_t bmm1ResBufId_ = 0U;
    uint32_t l1PBufId_ = 0U;
    uint32_t qL1BufId_ = 0U;
    uint32_t kvL1BufId_ = 0U;
    // Prefetch state for K slices and the V0 slice; slots come from the shared KV ring (L1_KV_BUFCNT=4).
    uint32_t kPrefetchSlot_ = 0U;
    uint64_t kPrefetchLoop_ = 0U;
    uint32_t kPrefetchSubLoop_ = 0U;
    bool kPrefetchValid_ = false;
    uint32_t vPrefetchSlot_ = 0U;
    uint64_t vPrefetchLoop_ = 0U;
    bool vPrefetchValid_ = false;
    uint32_t l0cBufId_ = 0U;

    // 仅L0A/L0B保留BufferManager, 使用EXTERNAL eventId避免依赖TPipe
    BufferManager<BufferType::L0A> l0aBufferManager_;
    BufferManager<BufferType::L0B> l0bBufferManager_;
    L0AType mmL0ABuffers_;
    L0BType mmL0BBuffers_;

    __gm__ uint8_t* keyPtr_ = nullptr;
    __gm__ uint8_t* valuePtr_ = nullptr;

    const ConstInfoX& constInfo_;

    /*============================================================================== */
    __aicore__ inline QuantFlashAttnBlockCubeMxfp8(ConstInfoX& constInfo)
        : constInfo_(constInfo){};

    __aicore__ inline void InitCubeBlock(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                         __gm__ uint8_t* blockTable, __gm__ uint8_t* dequantScaleQuery,
                                         __gm__ uint8_t* dequantScaleKey, __gm__ uint8_t* dequantScaleValue,
                                         QSeqParserType& qParser, KvSeqParserType& kvParser,
                                         __gm__ uint8_t* vTail = nullptr, __gm__ uint8_t* blockTableTail = nullptr)
    {
        this->qSeqParserPtr_ = &qParser;
        this->kvSeqParserPtr_ = &kvParser;
        InitCubeInput(query, key, value, blockTable, dequantScaleQuery, dequantScaleKey, dequantScaleValue, vTail,
                      blockTableTail);
    }

    __aicore__ inline void InitBuffers()
    {
        ubBmm2ResBuf_ = LocalTensor<uint8_t>(TPosition::VECIN, 0U, UB_MM2_RES_BUF_BYTES);
        constexpr uint32_t mm1UbOffset = IS_MXFP8_D512 ? 0U : UB_MM2_RES_BUF_BYTES;
        ubBmm1ResBuffers_ =
            LocalTensor<uint8_t>(TPosition::VECIN, mm1UbOffset, UB_MM1_RES_BUFCNT * UB_MM1_RES_BUF_BYTES);

        l1PBuffers_ = LocalTensor<uint8_t>(TPosition::A1, 0U, L1_P_BUFCNT * L1_P_BUF_BYTES);
        l1QBuffers_ = LocalTensor<uint8_t>(TPosition::A1, L1_P_BUFCNT * L1_P_BUF_BYTES, L1_Q_BUFCNT * MM_Q_BUF_BYTES);
        l1KVBuffers_ = LocalTensor<uint8_t>(TPosition::A1, L1_P_BUFCNT * L1_P_BUF_BYTES + L1_Q_BUFCNT * MM_Q_BUF_BYTES,
                                            L1_KV_BUFCNT * MM_KV_BUF_BYTES);

        l0aBufferManager_.Init(65536U);
        l0bBufferManager_.Init(65536U);
        l0CBuffers_ = LocalTensor<uint8_t>(TPosition::CO1, 0U, L0C_BUFCNT * L0C_BUF_BYTES);
    }

    __aicore__ inline void InitCubeInput(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                         __gm__ uint8_t* blockTable, __gm__ uint8_t* dequantScaleQuery,
                                         __gm__ uint8_t* dequantScaleKey, __gm__ uint8_t* dequantScaleValue,
                                         __gm__ uint8_t* vTail = nullptr, __gm__ uint8_t* blockTableTail = nullptr)
    {
        if constexpr (PAGE_ATTENTION) {
            blockTableGm_.SetGlobalBuffer((__gm__ int32_t*)blockTable);
        }

        InitQBuffer(constInfo_.bSize, constInfo_.realN2Size, constInfo_.realGSize, constInfo_.s1Size, constInfo_.dSize,
                    queryGm_, query);

        InitQScaleBuffer(constInfo_.bSize, constInfo_.realN2Size, constInfo_.realGSize, constInfo_.s1Size,
                         dBaseSize / MXFP_GROUP_SIZE, queryScaleGm_, dequantScaleQuery);

        keyPtr_ = key;
        valuePtr_ = value;
        InitKVBuffer(constInfo_.bSize, constInfo_.s2Size, constInfo_.n2Size, constInfo_.blockSize, constInfo_.dSize,
                     keyGm_, key, constInfo_.keyStrides.bnStride, constInfo_.keyStrides.n2Stride);
        InitKVBuffer(constInfo_.bSize, constInfo_.s2Size, constInfo_.n2Size, constInfo_.blockSize, constInfo_.dSizeV,
                     valueGm_, value, constInfo_.valueStrides.bnStride, constInfo_.valueStrides.n2Stride);
        InitKScaleBuffer(constInfo_.bSize, constInfo_.s2Size, constInfo_.n2Size, constInfo_.blockSize,
                         dBaseSize / MXFP_GROUP_SIZE, keyScaleGm_, dequantScaleKey);
        InitVScaleBuffer(constInfo_.bSize, CeilDiv(constInfo_.s2Size, MXFP_DIVISOR_SIZE), constInfo_.n2Size,
                         CeilDiv(constInfo_.blockSize, MXFP_DIVISOR_SIZE), constInfo_.dSizeV * MXFP_MULTI_BASE_SIZE,
                         valueScaleGm_, dequantScaleValue);
        if constexpr (HAS_V_TAIL) {
            InitVTailBuffer(vTail, blockTableTail);
        }
    }

    __aicore__ inline bool IsLastDnTask(const RunInfoX& runInfo) const
    {
        if constexpr (HAS_V_TAIL) {
            return runInfo.isLastDnTask;
        }
        return runInfo.isLastS2Loop;
    }

    __aicore__ inline void InitVTailBuffer(__gm__ uint8_t* vTail, __gm__ uint8_t* blockTableTail)
    {
        if (vTail == nullptr) {
            return;
        }
        this->vTailGm_.gmTensor.SetGlobalBuffer((__gm__ bfloat16_t*)vTail);
        if constexpr (PAGE_ATTENTION) {
            // v_tail与主KV同布局, btt=block_table_tail寻址; 尾窗<64落单块(blockIdxInBatch=0)
            this->vTailBttGm_.SetGlobalBuffer((__gm__ int32_t*)blockTableTail);
            if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_NZ) {
                // dSizeV/nzD0整除: host侧vtailDimOk已保证PA_NZ下D%16==0(拒绝D=72), 此处无余数
                constexpr uint32_t nzD0 = 32 / sizeof(bfloat16_t);
                this->vTailGm_.offsetCalculator.Init(
                    constInfo_.n2Size, constInfo_.blockSize, constInfo_.dSizeV / nzD0, nzD0, this->vTailBttGm_,
                    constInfo_.tailMaxBlockNum, constInfo_.vTailStrides.bnStride, constInfo_.vTailStrides.n2Stride);
            } else {
                this->vTailGm_.offsetCalculator.Init(
                    constInfo_.n2Size, constInfo_.blockSize, constInfo_.dSizeV, this->vTailBttGm_,
                    constInfo_.tailMaxBlockNum, constInfo_.vTailStrides.bnStride, constInfo_.vTailStrides.n2Stride);
            }
        }
        // 非PA(TND等)不支持v_tail(checker入口拒绝), 无需初始化
    }

    __aicore__ inline void InitQBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize, uint32_t qSeqLen,
                                       uint32_t headDim, FaGmTensorQ& qGmTensor, __gm__ uint8_t* qGmAddr)
    {
        qGmTensor.gmTensor.SetGlobalBuffer((__gm__ Q_T*)qGmAddr);
        if constexpr (Q_NEEDS_WZH) {
            qGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, *this->qSeqParserPtr_);
        } else {
            qGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqLen, headDim, *this->qSeqParserPtr_);
        }
    }

    __aicore__ inline void InitQScaleBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize, uint32_t qSeqSize,
                                            uint32_t headDim, FaGmTensorQScale& qScaleGmTensor, __gm__ uint8_t* gm)
    {
        qScaleGmTensor.gmTensor.SetGlobalBuffer((__gm__ SCALE_T*)gm);
        if constexpr (Q_NEEDS_WZH) {
            qScaleGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, *this->qSeqParserPtr_);
        } else {
            qScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim, *this->qSeqParserPtr_);
        }
    }

    __aicore__ inline void InitKVBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                        uint32_t kvCacheBlockSize, uint32_t headDim, FaGmTensorKV& kvGmTensor,
                                        __gm__ uint8_t* gm, uint64_t bnStride, uint64_t n2Stride)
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
        } else if constexpr (KV_NEEDS_WZH) {
            kvGmTensor.offsetCalculator.Init(n2Size, headDim, *this->kvSeqParserPtr_);
        } else {
            // BNSD/BSND: GM_KV_BNSD 使用带 parser 的 5 参重载
            kvGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim, *this->kvSeqParserPtr_);
        }
    }

    __aicore__ inline void InitKScaleBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                            uint32_t kvCacheBlockSize, uint32_t headDim,
                                            FaGmTensorKScale& kScaleGmTensor, __gm__ uint8_t* gm)
    {
        kScaleGmTensor.gmTensor.SetGlobalBuffer((__gm__ SCALE_T*)gm);
        if constexpr (GmLayoutParams<K_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            kScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm_,
                                                 constInfo_.maxBlockNumPerBatch, constInfo_.kDescaleStrides.bnStride,
                                                 constInfo_.kDescaleStrides.n2Stride);
        } else if constexpr (GmLayoutParams<K_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_K_SCALE_PA_NZ) {
            uint32_t bs0 = 32 / sizeof(KV_T);
            uint32_t kvCacheBlockSize1 = kvCacheBlockSize / bs0 * MXFP_MULTI_BASE_SIZE;
            kScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize1, headDim / MXFP_MULTI_BASE_SIZE, bs0,
                                                 blockTableGm_, constInfo_.maxBlockNumPerBatch,
                                                 constInfo_.kDescaleStrides.bnStride,
                                                 constInfo_.kDescaleStrides.n2Stride);
        } else if constexpr (KV_NEEDS_WZH) {
            kScaleGmTensor.offsetCalculator.Init(n2Size, headDim, *this->kvSeqParserPtr_);
        } else {
            // BNSD/BSND: GM_KV_BNSD 使用带 parser 的 5 参重载
            kScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim, *this->kvSeqParserPtr_);
        }
    }

    __aicore__ inline void InitVScaleBuffer(uint32_t batchSize, uint32_t kvSeqSize, uint32_t n2Size,
                                            uint32_t kvCacheBlockSize, uint32_t headDim,
                                            FaGmTensorVScale& vScaleGmTensor, __gm__ uint8_t* gm)
    {
        vScaleGmTensor.gmTensor.SetGlobalBuffer((__gm__ SCALE_T*)gm);
        if constexpr (GmLayoutParams<V_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            vScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm_,
                                                 constInfo_.maxBlockNumPerBatch, constInfo_.vDescaleStrides.bnStride,
                                                 constInfo_.vDescaleStrides.n2Stride);
        } else if constexpr (GmLayoutParams<V_SCALE_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_NZ) {
            uint32_t d0 = 32 / sizeof(KV_T);
            uint32_t d1 = headDim / d0;
            vScaleGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, d1, d0, blockTableGm_,
                                                 constInfo_.maxBlockNumPerBatch, constInfo_.vDescaleStrides.bnStride,
                                                 constInfo_.vDescaleStrides.n2Stride);
        } else if constexpr (KV_NEEDS_WZH) {
            vScaleGmTensor.offsetCalculator.Init(n2Size, headDim, *this->kvSeqParserPtr_);
        } else {
            // BNSD/BSND: GM_KV_BNSD 使用带 parser 的 5 参重载
            vScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim, *this->kvSeqParserPtr_);
        }
    }

    __aicore__ inline void InitCrossCoreSync() {}

    __aicore__ inline void UnInitCrossCoreSync()
    {
        if constexpr (!IS_MXFP8_D512) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CC_MM2_FREE);
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CC_MM2_FREE + AIV0_AIV1_OFFSET);
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CC_MM1_FREE_1);
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CC_MM1_FREE_1 + AIV0_AIV1_OFFSET);
        }
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CC_MM1_FREE_0);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CC_MM1_FREE_0 + AIV0_AIV1_OFFSET);
    }

    __aicore__ inline void AllocEventID()
    {
        // 与原Buffer::Init一致, 预置消费端归还给生产端的信用
        for (uint32_t i = 0; i < L1_Q_BUFCNT; ++i) {
            SetFlag<HardEvent::MTE1_MTE2>(Q_L1_BUFFER_ID0 + i);
        }
        for (uint32_t i = 0; i < L1_KV_BUFCNT; ++i) {
            SetFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + i);
        }
        mmL0ABuffers_.Init(l0aBufferManager_, L0_BUF_BYTES, L0A_BUFFER_ID0, L0A_BUFFER_ID1);
        mmL0BBuffers_.Init(l0bBufferManager_, L0_BUF_BYTES, L0B_BUFFER_ID0, L0B_BUFFER_ID1);
        for (uint32_t i = 0; i < L0C_BUFCNT; ++i) {
            SetFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + i);
        }
    }

    __aicore__ inline void FreeEventID()
    {
        for (uint32_t i = 0; i < L1_Q_BUFCNT; ++i) {
            WaitFlag<HardEvent::MTE1_MTE2>(Q_L1_BUFFER_ID0 + i);
        }
        for (uint32_t i = 0; i < L1_KV_BUFCNT; ++i) {
            WaitFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + i);
        }
        mmL0ABuffers_.Uninit(l0aBufferManager_);
        mmL0BBuffers_.Uninit(l0bBufferManager_);
        for (uint32_t i = 0; i < L0C_BUFCNT; ++i) {
            WaitFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + i);
        }
    }

    // copy query with full s1g
    __aicore__ inline void CopyQuerySlice(const LocalTensor<Q_T>& dstTensor, uint32_t dOffset, uint32_t dRealSize,
                                          RunInfoX& runInfo)
    {
        uint32_t dstStride = (runInfo.actMSize + 31) >> 5 << 5;
        uint32_t nopeDealSize = dRealSize;
        FaL1Tensor<Q_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};

        if constexpr (USE_DN) {
            // DN分支下realGSize=1，gS1Idx即s1Idx，gIdx恒为0
            GmCoordS1Only gmQCoord{.bIdx = runInfo.bIdx,
                                   .n2Idx = runInfo.realN2Idx,
                                   .gIdx = 0,
                                   .s1Idx = runInfo.gS1Idx,
                                   .dIdx = dOffset,
                                   .s1DealSize = runInfo.actMSize,
                                   .dDealSize = nopeDealSize};
            copyQueryGmToL1_(l1Tensor, queryGm_, gmQCoord);
        } else {
            GmCoordGs1Merge gmQCoord{.bIdx = runInfo.bIdx,
                                     .n2Idx = runInfo.realN2Idx,
                                     .gS1Idx = runInfo.gS1Idx,
                                     .dIdx = dOffset,
                                     .gS1DealSize = runInfo.actMSize,
                                     .dDealSize = nopeDealSize};
            copyQueryGmToL1_(l1Tensor, queryGm_, gmQCoord);
        }
    }

    __aicore__ inline void CopyQueryTile(const LocalTensor<Q_T>& dstTensor, RunInfoX& runInfo)
    {
        CopyQuerySlice(dstTensor, 0, constInfo_.dSize, runInfo);
    }

    // copy query scale with full s1g
    __aicore__ inline void CopyQueryScaleSlice(const LocalTensor<SCALE_T>& dstTensor, uint32_t dOffset,
                                               uint32_t dRealSize, RunInfoX& runInfo)
    {
        uint32_t dstStride = (runInfo.actMSize + 31) >> 5 << 5;
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};

        if constexpr (USE_DN) {
            // DN分支下realGSize=1，gS1Idx即s1Idx，gIdx恒为0
            GmCoordS1Only gmCoord{.bIdx = runInfo.bIdx,
                                  .n2Idx = runInfo.realN2Idx,
                                  .gIdx = 0,
                                  .s1Idx = runInfo.gS1Idx,
                                  .dIdx = dOffset,
                                  .s1DealSize = runInfo.actMSize,
                                  .dDealSize = dRealSize};
            copyQueryScaleGmToL1_(l1Tensor, queryScaleGm_, gmCoord);
        } else {
            GmCoordGs1Merge gmCoord{.bIdx = runInfo.bIdx,
                                    .n2Idx = runInfo.realN2Idx,
                                    .gS1Idx = runInfo.gS1Idx,
                                    .dIdx = dOffset,
                                    .gS1DealSize = runInfo.actMSize,
                                    .dDealSize = dRealSize};
            copyQueryScaleGmToL1_(l1Tensor, queryScaleGm_, gmCoord);
        }
    }

    __aicore__ inline void CopyQueryScaleTile(const LocalTensor<SCALE_T>& dstTensor, RunInfoX& runInfo)
    {
        if constexpr (IS_MXFP8_D512 && USE_DN) {
            const uint32_t alignedQueryRows = AttentionCommon::Align(static_cast<uint32_t>(runInfo.actMSize), 32U);
            // 按 D128 分四次搬运，使每块 QScale 在 L1 中连续存放，便于 L0B 按块读取。
            constexpr uint32_t queryScaleCopyTimes = dBaseSize / dBaseK;
            constexpr uint32_t scaleColsPerCopy = dBaseK / MXFP_GROUP_SIZE;
            for (uint32_t copyIdx = 0; copyIdx < queryScaleCopyTimes; ++copyIdx) {
                const uint32_t scaleColOffset = copyIdx * scaleColsPerCopy;
                CopyQueryScaleSlice(dstTensor[alignedQueryRows * scaleColOffset], scaleColOffset, scaleColsPerCopy,
                                    runInfo);
            }
        } else {
            CopyQueryScaleSlice(dstTensor, 0, dBaseSize / MXFP_GROUP_SIZE, runInfo);
        }
    }

    // copy key with full s2
    __aicore__ inline void CopyKeySlice(const LocalTensor<KV_T>& dstTensor, uint32_t s2Offset, uint32_t s2RealSize,
                                        uint32_t dOffset, uint32_t dRealSize, RunInfoX& runInfo)
    {
        uint32_t nopeDealSize = dRealSize;
        uint32_t dstStride = (s2RealSize + 31) >> 5 << 5;

        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};
        // CopyKey的控制参数
        GmKvCoord gmKCoord{.bIdx = runInfo.bIdx,
                           .n2Idx = runInfo.n2Idx,
                           .s2Idx = s2Offset,
                           .dIdx = dOffset,
                           .s2DealSize = s2RealSize,
                           .dDealSize = nopeDealSize};
        copyKvGmToL1_(l1Tensor, keyGm_, gmKCoord);
    }

    // 全量拷贝
    __aicore__ inline void CopyKeyTile(const LocalTensor<KV_T>& dstTensor, RunInfoX& runInfo, uint32_t s2RealSize,
                                       uint32_t subLoop)
    {
        uint32_t s2Offset = (subLoop % 2 == 0) ? runInfo.s2Idx : runInfo.s2Idx + s2BaseSize / 2;
        CopyKeySlice(dstTensor, s2Offset, s2RealSize, 0, constInfo_.dSize, runInfo);
    }

    // copy key scale with full s2
    __aicore__ inline void CopyKeyScaleSlice(const LocalTensor<SCALE_T>& dstTensor, uint32_t s2Offset,
                                             uint32_t s2RealSize, uint32_t dOffset, uint32_t dRealSize,
                                             RunInfoX& runInfo)
    {
        if constexpr (IS_MXFP8_D512 && USE_DN && K_SCALE_FORMAT == GmFormat::PA_NZ_K_SCALE) {
            // 每次搬运 D128 对应的 KScale，跨到下一个 16 行分形时跳过其余 D 分片。
            constexpr uint32_t cols = dBaseK / MXFP_GROUP_SIZE;
            if (dRealSize == cols) {
                auto& offsets = keyScaleGm_.offsetCalculator;
                constexpr uint32_t blocks = 16U * cols / 32U;
                const uint32_t dIdx = dOffset / (MXFP_DIVISOR_SIZE / MXFP_GROUP_SIZE);
                for (uint32_t row = 0; row < s2RealSize;) {
                    uint32_t pos = s2Offset + row;
                    uint32_t rows =
                        AttentionCommon::Min(s2RealSize - row, offsets.GetBlockSize() - pos % offsets.GetBlockSize());
                    uint64_t gm = offsets.GetOffset(runInfo.bIdx, runInfo.n2Idx, pos, dIdx);
                    DataCopyParams copy;
                    copy.blockCount = (rows + 15U) / 16U;
                    copy.blockLen = blocks;
                    copy.srcStride = (dBaseSize / dBaseK - 1U) * blocks;
                    copy.dstStride = 0;
                    DataCopy(dstTensor[row * cols], keyScaleGm_.gmTensor[gm], copy);
                    row += rows;
                }
                return;
            }
        }
        uint32_t dstStride = (s2RealSize + 31) >> 5 << 5;
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = s2Offset,
                          .dIdx = dOffset,
                          .s2DealSize = s2RealSize,
                          .dDealSize = dRealSize};
        copyKeyScaleGmToL1_(l1Tensor, keyScaleGm_, gmCoord);
    }

    // 全量拷贝
    __aicore__ inline void CopyKeyScaleTile(const LocalTensor<SCALE_T>& dstTensor, RunInfoX& runInfo,
                                            uint32_t s2RealSize, uint32_t subLoop)
    {
        uint32_t s2Offset = subLoop % 2 == 0 ? runInfo.s2Idx : runInfo.s2Idx + s2BaseSize / 2;
        CopyKeyScaleSlice(dstTensor, s2Offset, s2RealSize, 0, dBaseSize / MXFP_GROUP_SIZE, runInfo);
    }

    // copy key with full s2
    __aicore__ inline void CopyValueSlice(const LocalTensor<KV_T>& dstTensor, uint32_t s2Offset, uint32_t s2RealSize,
                                          uint32_t dOffset, uint32_t dRealSize, RunInfoX& runInfo)
    {
        uint32_t dstStride = (s2RealSize + 63) >> 6 << 6;
        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};

        GmKvCoord gmVCoord{.bIdx = runInfo.bIdx,
                           .n2Idx = runInfo.n2Idx,
                           .s2Idx = s2Offset,
                           .dIdx = dOffset,
                           .s2DealSize = s2RealSize,
                           .dDealSize = dRealSize};
        copyKvGmToL1_(l1Tensor, valueGm_, gmVCoord);
    }

    __aicore__ inline void CopyValueTile(const LocalTensor<KV_T>& dstTensor, RunInfoX& runInfo)
    {
        CopyValueSlice(dstTensor, runInfo.s2Idx, runInfo.actSingleLoopS2Size, 0, constInfo_.dSizeV, runInfo);
    }

    // copy key with full s2
    __aicore__ inline void CopyValueScaleSlice(const LocalTensor<SCALE_T>& dstTensor, uint32_t s2Offset,
                                               uint32_t s2RealSize, uint32_t dOffset, uint32_t dRealSize,
                                               RunInfoX& runInfo)
    {
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = s2RealSize};

        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = s2Offset,
                          .dIdx = dOffset,
                          .s2DealSize = s2RealSize,
                          .dDealSize = dRealSize};
        copyValueScaleGmToL1_(l1Tensor, valueScaleGm_, gmCoord);
    }

    __aicore__ inline void CopyValueScaleTile(const LocalTensor<SCALE_T>& dstTensor, RunInfoX& runInfo)
    {
        CopyValueScaleSlice(dstTensor, runInfo.s2Idx / MXFP_DIVISOR_SIZE,
                            CeilDiv(runInfo.actSingleLoopS2Size, MXFP_DIVISOR_SIZE), 0,
                            constInfo_.dSizeV * MXFP_MULTI_BASE_SIZE, runInfo);
    }

    __aicore__ inline void UpdateKey(uint32_t bIdx)
    {
        ListTensorDesc keyListTensorDesc((__gm__ void*)(this->keyPtr_));
        __gm__ uint8_t* key_ = (__gm__ uint8_t*)keyListTensorDesc.GetDataPtr<__gm__ uint8_t>(bIdx);

        uint64_t s2Size = SeqLenFromTensorList<LAYOUT>(this->keyPtr_, bIdx);
        keyGm_.gmTensor.SetGlobalBuffer((__gm__ KV_T*)key_);
        keyGm_.offsetCalculator.Init(0, constInfo_.n2Size, s2Size, constInfo_.dSize);
        keyGm_.offsetCalculator.Init(*this->kvSeqParserPtr_);
    }

    __aicore__ inline void UpdateValue(uint32_t bIdx)
    {
        ListTensorDesc valueListTensorDesc((__gm__ void*)(this->valuePtr_));
        __gm__ uint8_t* value_ = (__gm__ uint8_t*)valueListTensorDesc.GetDataPtr<__gm__ uint8_t>(bIdx);
        uint64_t s2Size = SeqLenFromTensorList<LAYOUT>(valuePtr_, bIdx);
        valueGm_.gmTensor.SetGlobalBuffer((__gm__ KV_T*)value_);
        valueGm_.offsetCalculator.Init(0, constInfo_.n2Size, s2Size, constInfo_.dSizeV);
        valueGm_.offsetCalculator.Init(*this->kvSeqParserPtr_);
    }

    __aicore__ inline void ResetPrefetchState()
    {
        kPrefetchValid_ = false;
        vPrefetchValid_ = false;
    }

    __aicore__ inline void LoadKeyPanels(RunInfoX& runInfo, uint32_t s2Start, uint32_t s2Size, uint32_t kvL1BufId)
    {
        // Prefill 沿 D 切分，Decode 沿 S2 切分。按相同顺序写入和消费 L1 槽位。
        const uint32_t keyCopyTimes = USE_DN ? dBaseSize / BMM1_K_TILE_D : CeilDiv(s2Size, BMM1_K_TILE_S2);
        for (uint32_t i = 0; i < keyCopyTimes; ++i) {
            const uint32_t s2Offset = USE_DN ? 0U : i * BMM1_K_TILE_S2;
            const uint32_t dOffset = USE_DN ? i * BMM1_K_TILE_D : 0U;
            const uint32_t s2RealSize = USE_DN ? s2Size : AttentionCommon::Min(BMM1_K_TILE_S2, s2Size - s2Offset);
            LocalTensor<uint8_t> kvL1Tile = l1KVBuffers_[kvL1BufId * MM_KV_BUF_BYTES];
            LocalTensor<KV_T> kvTile = kvL1Tile.ReinterpretCast<KV_T>();
            LocalTensor<SCALE_T> kScaleTile = kvL1Tile.ReinterpretCast<SCALE_T>()[BMM1_K_SCALE_OFFSET];
            WaitFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
            CopyKeySlice(kvTile, s2Start + s2Offset, s2RealSize, dOffset, BMM1_K_TILE_D, runInfo);
            CopyKeyScaleSlice(kScaleTile, s2Start + s2Offset, s2RealSize, dOffset / MXFP_GROUP_SIZE,
                              BMM1_K_TILE_D / MXFP_GROUP_SIZE, runInfo);
            SetFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
            kvL1BufId = (kvL1BufId + 1U) % L1_KV_BUFCNT;
        }
        kvL1BufId_ = kvL1BufId;
    }

    __aicore__ inline void ComputeKeyPanels(const LocalTensor<uint8_t>& qL1Tile, const LocalTensor<T>& result,
                                            MMParam param, uint32_t kvL1BufId, uint32_t qScaleOffset)
    {
        LocalTensor<Q_T> qTile = qL1Tile.ReinterpretCast<Q_T>();
        LocalTensor<SCALE_T> qScaleTile = qL1Tile.ReinterpretCast<SCALE_T>()[qScaleOffset];
        constexpr uint32_t baseK = USE_DN ? dBaseK : L0_BUF_BYTES / BMM1_K_TILE_S2;
        const uint32_t s2Size = USE_DN ? param.singleM : param.singleN;
        const uint32_t keyCopyTimes = USE_DN ? dBaseSize / BMM1_K_TILE_D : CeilDiv(s2Size, BMM1_K_TILE_S2);
        const uint32_t qTileSize = qScaleOffset / (dBaseSize / BMM1_K_TILE_D);
        const uint32_t qScaleTileSize = qTileSize / MXFP_GROUP_SIZE;
        const uint32_t l0cOffset = AttentionCommon::Align(param.singleM, 16U) * BMM1_K_TILE_S2;
        if constexpr (USE_DN) {
            param.singleK = BMM1_K_TILE_D;
        }
        for (uint32_t i = 0; i < keyCopyTimes; ++i) {
            LocalTensor<uint8_t> kvL1Tile = l1KVBuffers_[kvL1BufId * MM_KV_BUF_BYTES];
            LocalTensor<KV_T> kvTile = kvL1Tile.ReinterpretCast<KV_T>();
            LocalTensor<SCALE_T> kScaleTile = kvL1Tile.ReinterpretCast<SCALE_T>()[BMM1_K_SCALE_OFFSET];
            WaitFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
            if constexpr (USE_DN) {
                // 仅首个 D 分块初始化 L0C，后续分块累加到同一位置。
                param.isOutKFisrt = i == 0U;
                MatmulKMX<KV_T, Q_T, T, BMM1_K_TILE_S2, mBaseSize, baseK, ABLayout::MK, ABLayout::KN, L0AType, L0BType,
                          SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(kvTile, qTile[i * qTileSize], mmL0ABuffers_,
                                                                          mmL0BBuffers_, result, param, kScaleTile,
                                                                          qScaleTile[i * qScaleTileSize]);
            } else {
                const uint32_t s2Offset = i * BMM1_K_TILE_S2;
                param.singleN = AttentionCommon::Min(BMM1_K_TILE_S2, s2Size - s2Offset);
                MatmulKMX<Q_T, KV_T, T, mBaseSize, BMM1_K_TILE_S2, baseK, ABLayout::MK, ABLayout::KN, L0AType, L0BType,
                          SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                    qTile, kvTile, mmL0ABuffers_, mmL0BBuffers_, result[i * l0cOffset], param, qScaleTile, kScaleTile);
            }
            SetFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
            kvL1BufId = (kvL1BufId + 1U) % L1_KV_BUFCNT;
        }
    }

    __aicore__ inline void IterateBmm1(RunInfoX& runInfo, uint32_t subLoop, RunInfoX* nextBmm2Info = nullptr)
    {
        uint32_t bmm1ResBufId = bmm1ResBufId_;
        bmm1ResBufId_ = (bmm1ResBufId_ + 1U) % UB_MM1_RES_BUFCNT;
        if constexpr (HAS_V_TAIL) {
            if (unlikely(runInfo.isVtailTask)) {
                if constexpr (USE_DN) {
                    IterateBmm1DnTail(bmm1ResBufId, runInfo, subLoop);
                } else {
                    IterateBmm1NdTail(bmm1ResBufId, runInfo, subLoop);
                }
                return;
            }
        }
        if constexpr (USE_DN) {
            IterateBmm1Dn(bmm1ResBufId, runInfo, subLoop);
        } else {
            IterateBmm1Nd(bmm1ResBufId, runInfo, subLoop, nextBmm2Info);
        }
    }

    /* 针对S1Base=128, S2Base = 256, D = 128场景, L1全载/L0全载, 左矩阵驻留. GS1<=80, S=S1*S2 */
    __aicore__ inline void IterateBmm1Nd(uint32_t bmm1ResBufId, RunInfoX& runInfo, uint32_t subLoop,
                                         RunInfoX* nextBmm2Info = nullptr)
    {
        uint32_t s2CurSize = s2SplitSize;
        if (unlikely(runInfo.actSingleLoopS2Size < s2BaseSize)) {
            if (subLoop == 0) {
                s2CurSize = AttentionCommon::Min((int32_t)s2SplitSize, (int32_t)runInfo.actSingleLoopS2Size);
            } else {
                s2CurSize = runInfo.actSingleLoopS2Size - s2SplitSize;
            }
        }
        LocalTensor<uint8_t> mm1A;
        uint32_t qL1BufId = qL1BufId_;
        uint32_t qScaleOffset = ((runInfo.actMSize + 31) >> 5 << 5) * dBaseSize;
        if (unlikely(runInfo.isFirstS2Loop && subLoop == 0)) {
            qL1BufId_ = (qL1BufId_ + 1U) % L1_Q_BUFCNT;
            mm1A = l1QBuffers_[qL1BufId * MM_Q_BUF_BYTES];
            WaitFlag<HardEvent::MTE1_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId);
            LocalTensor<Q_T> mm1ATensor = mm1A.ReinterpretCast<Q_T>();
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(mm1ATensor, mBaseSize, dBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyQueryTile(mm1ATensor, runInfo);

            LocalTensor<SCALE_T> mm1AScaleTensor = mm1A.ReinterpretCast<SCALE_T>()[qScaleOffset];
            CopyQueryScaleTile(mm1AScaleTensor, runInfo);
            SetFlag<HardEvent::MTE2_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
        } else {
            qL1BufId = (qL1BufId_ + 1U) % L1_Q_BUFCNT;
            mm1A = l1QBuffers_[qL1BufId * MM_Q_BUF_BYTES];
            SetFlag<HardEvent::MTE2_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
        }

        uint32_t kvL1BufId = kvL1BufId_;
        LocalTensor<uint8_t> mm1B;
        uint32_t kScaleOffset;
        if constexpr (IS_MXFP8_D512) {
            LoadKeyPanels(runInfo, runInfo.s2Idx + subLoop % 2U * s2SplitSize, s2CurSize, kvL1BufId);
        } else {
            kScaleOffset = ((s2CurSize + 31) >> 5 << 5) * dBaseSize;
            // 上一轮子循环或上一次 BMM2 可能已发起当前 K 分块的搬运。
            bool kvPreloaded = (kPrefetchValid_ && kPrefetchLoop_ == runInfo.loop && kPrefetchSubLoop_ == subLoop);
            if (kvPreloaded) {
                kvL1BufId = kPrefetchSlot_;
                kPrefetchValid_ = false;
            } else {
                kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
            }
            mm1B = l1KVBuffers_[kvL1BufId * MM_KV_BUF_BYTES];
            LocalTensor<KV_T> mm1BTensor = mm1B.ReinterpretCast<KV_T>();
            if (!kvPreloaded) {
                WaitFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
                if constexpr (!isDAligned) {
                    InitValueL1BufferNAxis(mm1BTensor, s2SplitSize, dBaseSize);
                    AscendC::PipeBarrier<PIPE_MTE2>();
                }
                CopyKeyTile(mm1BTensor, runInfo, s2CurSize, subLoop);

                LocalTensor<SCALE_T> mm1BScaleTensor = mm1B.ReinterpretCast<SCALE_T>()[kScaleOffset];
                CopyKeyScaleTile(mm1BScaleTensor, runInfo, s2CurSize, subLoop);
                SetFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
            }
            // 提前搬运下一轮的 K 分块，使搬运与当前轮等待 P 就绪及执行 MMAD 的过程重叠。
            // 每轮仍只占用一个 L1 槽位，不改变 BMM2 使用的 V 槽位。
            const uint32_t pfLoopNum = (runInfo.actSingleLoopS2Size + s2SplitSize - 1U) / s2SplitSize;
            if (subLoop + 1U < pfLoopNum) {
                const uint32_t pfSubLoop = subLoop + 1U;
                const uint32_t pfS2Size = (runInfo.actSingleLoopS2Size < s2BaseSize) ?
                                              (runInfo.actSingleLoopS2Size - s2SplitSize) :
                                              s2SplitSize;
                uint32_t pfSlot = kvL1BufId_;
                kvL1BufId_ = (pfSlot + 1U) % L1_KV_BUFCNT;
                WaitFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + pfSlot);
                LocalTensor<uint8_t> pfBuf = l1KVBuffers_[pfSlot * MM_KV_BUF_BYTES];
                LocalTensor<KV_T> pfTensor = pfBuf.ReinterpretCast<KV_T>();
                if constexpr (!isDAligned) {
                    InitValueL1BufferNAxis(pfTensor, s2SplitSize, dBaseSize);
                    AscendC::PipeBarrier<PIPE_MTE2>();
                }
                CopyKeyTile(pfTensor, runInfo, pfS2Size, pfSubLoop);
                uint32_t pfScaleOffset = ((pfS2Size + 31) >> 5 << 5) * dBaseSize;
                LocalTensor<SCALE_T> pfScaleTensor = pfBuf.ReinterpretCast<SCALE_T>()[pfScaleOffset];
                CopyKeyScaleTile(pfScaleTensor, runInfo, pfS2Size, pfSubLoop);
                SetFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + pfSlot);
                kPrefetchSlot_ = pfSlot;
                kPrefetchLoop_ = runInfo.loop;
                kPrefetchSubLoop_ = pfSubLoop;
                kPrefetchValid_ = true;
            } else if constexpr (!HAS_V_TAIL) {
                if (nextBmm2Info != nullptr) {
                    uint32_t vKMain = nextBmm2Info->actSingleLoopS2Size;
                    uint32_t vKLoops = (vKMain + s2SplitSize - 1U) / s2SplitSize;
                    if (vKLoops > 0U) {
                        vPrefetchSlot_ = IssueValueSlice(*nextBmm2Info, 0U, (vKLoops == 1U) ? vKMain : s2SplitSize);
                        vPrefetchLoop_ = nextBmm2Info->loop;
                        vPrefetchValid_ = true;
                    }
                }
            }
        }

        WaitFlag<HardEvent::MTE2_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
        const uint32_t mmFreeSyncIdx = CC_MM1_FREE_0 + bmm1ResBufId;
        if constexpr (!IS_MXFP8_D512) {
            WaitFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
            // 在 MMAD 前向 FIX 流水线下发等待 AIV 释放 UB 槽位的指令，使等待与 QK 计算重叠。
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmFreeSyncIdx);
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmFreeSyncIdx + AIV0_AIV1_OFFSET);
        }

        uint32_t l0cBufId = l0cBufId_;
        l0cBufId_ = (l0cBufId_ + 1U) % L0C_BUFCNT;
        WaitFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cBufId);
        LocalTensor<T> mm1ResL0C = l0CBuffers_[l0cBufId * L0C_BUF_BYTES].template ReinterpretCast<T>();
        MMParam param = MakeMMParam((uint32_t)runInfo.actMSize, (uint32_t)s2CurSize, dBaseSize, false, true);
        if constexpr (IS_MXFP8_D512) {
            ComputeKeyPanels(mm1A, mm1ResL0C, param, kvL1BufId, qScaleOffset);
        } else if constexpr (dBaseSize == 192) {
            MatmulKMX<Q_T, KV_T, T, MATMUL_BASE_M_128, (s2BaseSize >> 1), dBaseK, ABLayout::MK, ABLayout::KN, L0AType,
                      L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                mm1A.ReinterpretCast<INPUT_T>(), mm1B.ReinterpretCast<INPUT_T>(), mmL0ABuffers_, mmL0BBuffers_,
                mm1ResL0C, param, mm1A.ReinterpretCast<SCALE_T>()[qScaleOffset],
                mm1B.ReinterpretCast<SCALE_T>()[kScaleOffset]);
        } else {
            MatmulFullMX<Q_T, KV_T, T, MATMUL_BASE_M_128, (s2BaseSize >> 1), dBaseSize, ABLayout::MK, ABLayout::KN,
                         L0AType, L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                mm1A.ReinterpretCast<INPUT_T>(), mm1B.ReinterpretCast<INPUT_T>(), mmL0ABuffers_, mmL0BBuffers_,
                mm1ResL0C, param, mm1A.ReinterpretCast<SCALE_T>()[qScaleOffset],
                mm1B.ReinterpretCast<SCALE_T>()[kScaleOffset]);
        }

        // Release Q at the last main task even when a tail task follows.
        if (unlikely(IsLastDnTask(runInfo) && (((runInfo.actSingleLoopS2Size > s2SplitSize) && (subLoop % 2 == 1)) ||
                                               (runInfo.actSingleLoopS2Size <= s2SplitSize)))) {
            SetFlag<HardEvent::MTE1_MTE2>(qL1BufId + Q_L1_BUFFER_ID0);
        }
        if constexpr (!IS_MXFP8_D512) {
            SetFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
        }
        SetFlag<HardEvent::M_FIX>(l0cBufId + L0C_BUFFER_ID0);  // 通知
        WaitFlag<HardEvent::M_FIX>(l0cBufId + L0C_BUFFER_ID0); // 等待L0C

        LocalTensor<T> mmResUbTensor =
            ubBmm1ResBuffers_[UB_MM1_RES_BUF_BYTES * bmm1ResBufId].template ReinterpretCast<T>();
        uint32_t mmReadySyncIdx = bmm1ResBufId + CC_MM1_READY_0;

        if constexpr (IS_MXFP8_D512) {
            // QK 和 PV 共用一个 UB 槽，在 MMAD 完成后、Fixpipe 搬出前等空闲。
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmFreeSyncIdx);
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmFreeSyncIdx + AIV0_AIV1_OFFSET);
        }
        FixpipeMm1(mmResUbTensor, mm1ResL0C, runInfo, s2CurSize);

        SetFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cBufId);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmReadySyncIdx);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmReadySyncIdx + AIV0_AIV1_OFFSET);
    }

    __aicore__ inline void FixpipeMm1(const LocalTensor<T>& dstTensor, const LocalTensor<T>& l0C, RunInfoX& runInfo,
                                      uint32_t s2RealSize)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        // L0C上的bmm1结果矩阵N方向的size大小, 使能NZ2ND, nSize*sizeof(T) 必须是32B的倍数
        fixpipeParams.nSize = (s2RealSize + 7) >> 3 << 3;
        // 有效数据不足16行，只需输出部分行即可;L0C上的bmm1结果矩阵M方向的size大小必须是偶数
        fixpipeParams.mSize = (runInfo.actMSize + 31) >> 5 << 5;
        // L0C上matmul结果相邻连续数据片断间隔（前面一个数据块的头与后面数据块的头的间隔），单位为16 *sizeof(T)
        // 源NZ矩阵中相邻Z排布的起始地址偏移
        fixpipeParams.srcStride = ((runInfo.actMSize + 15) / 16) * 16;
        fixpipeParams.dstStride = s2SplitSize; // mmResUb上两行之间的间隔，单位：element
        fixpipeParams.dualDstCtl = 1; // 双目标模式，按M维度拆分， M / 2 * N写入每个UB，M必须为2的倍数
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;

        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    // The tail VF consumes scores with a 128-element row pitch.
    __aicore__ inline void FixpipeMm1Tail(const LocalTensor<T>& dstTensor, const LocalTensor<T>& l0C, RunInfoX& runInfo,
                                          uint32_t s2RealSize)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.nSize = (s2RealSize + 7) >> 3 << 3;
        fixpipeParams.mSize = (runInfo.actMSize + 31) >> 5 << 5;
        fixpipeParams.srcStride = ((runInfo.actMSize + 15) / 16) * 16;
        fixpipeParams.dstStride = (s2SplitSize == 256) ? (s2SplitSize >> 1) : s2SplitSize;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.dualDstCtl = 1;

        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    __aicore__ inline void FixpipeMm1Dn(const LocalTensor<T>& dstTensor, const LocalTensor<T>& l0C, RunInfoX& runInfo,
                                        uint32_t s2RealSize)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        // L0C上的bmm1结果矩阵N方向的size大小, 使能NZ2ND, nSize*sizeof(T) 必须是32B的倍数
        fixpipeParams.nSize = (runInfo.actMSize + 31) >> 5 << 5;
        // 有效数据不足16行，只需输出部分行即可;L0C上的bmm1结果矩阵M方向的size大小必须是偶数
        fixpipeParams.mSize = (s2RealSize + 7) >> 3 << 3;
        // L0C上matmul结果相邻连续数据片断间隔（前面一个数据块的头与后面数据块的头的间隔），单位为16 *sizeof(T)
        // 源NZ矩阵中相邻Z排布的起始地址偏移
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        fixpipeParams.srcStride = ((fixpipeParams.mSize + 15) / 16) * 16;
        fixpipeParams.dstStride = 64; // mmResUb上两行之间的间隔，单位：element
        fixpipeParams.dualDstCtl = 2; // 双目标模式，按M维度拆分， M * N / 2写入每个UB，M必须为2的倍数

        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    // DN tail score row pitch is half of the aligned M dimension.
    __aicore__ inline void FixpipeMm1DnTail(const LocalTensor<T>& dstTensor, const LocalTensor<T>& l0C,
                                            RunInfoX& runInfo, uint32_t s2RealSize)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.nSize = (runInfo.actMSize + 31) >> 5 << 5;
        fixpipeParams.mSize = (s2RealSize + 7) >> 3 << 3;
        fixpipeParams.srcStride = ((fixpipeParams.mSize + 15) / 16) * 16;
        fixpipeParams.dstStride = fixpipeParams.nSize / 2;
        fixpipeParams.dualDstCtl = 2;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;

        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    /* 针对S1Base=128, S2Base = 256, D = 128场景, L1全载/L0全载, K * Q^T, Q矩阵驻留. GS1>80, S=S1*S2 */
    __aicore__ inline void IterateBmm1Dn(uint32_t bmm1ResBufId, RunInfoX& runInfo, uint32_t subLoop)
    {
        uint32_t s2CalcSize = s2SplitSize;
        if (unlikely(runInfo.actSingleLoopS2Size < s2BaseSize)) { // unlikely告诉编译器大概率走不到
            if (subLoop == 0) {
                s2CalcSize = AttentionCommon::Min((int32_t)s2SplitSize, (int32_t)runInfo.actSingleLoopS2Size);
            } else {
                s2CalcSize = runInfo.actSingleLoopS2Size - s2SplitSize;
            }
        }
        LocalTensor<uint8_t> mm1B;
        uint32_t qL1BufId = qL1BufId_;
        uint32_t qScaleOffset = ((runInfo.actMSize + 31) >> 5 << 5) * dBaseSize;
        if (unlikely(runInfo.isFirstS2Loop && subLoop == 0)) {
            qL1BufId_ = (qL1BufId_ + 1U) % L1_Q_BUFCNT;
            mm1B = l1QBuffers_[qL1BufId * MM_Q_BUF_BYTES];
            WaitFlag<HardEvent::MTE1_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId); // B矩阵常驻，两次Sub中，只有第一次搬B
            LocalTensor<Q_T> mm1BTensor = mm1B.ReinterpretCast<Q_T>();
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(mm1BTensor, mBaseSize, dBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyQueryTile(mm1BTensor, runInfo);

            LocalTensor<SCALE_T> mm1BScaleTensor = mm1B.ReinterpretCast<SCALE_T>()[qScaleOffset];
            CopyQueryScaleTile(mm1BScaleTensor, runInfo);
            SetFlag<HardEvent::MTE2_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
        } else {
            qL1BufId = (qL1BufId_ + 1U) % L1_Q_BUFCNT;
            mm1B = l1QBuffers_[qL1BufId * MM_Q_BUF_BYTES];
            SetFlag<HardEvent::MTE2_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
        }

        uint32_t kvL1BufId = kvL1BufId_;
        LocalTensor<uint8_t> mm1A;
        uint32_t kScaleOffset;
        if constexpr (IS_MXFP8_D512) {
            LoadKeyPanels(runInfo, runInfo.s2Idx + subLoop % 2U * s2SplitSize, s2CalcSize, kvL1BufId);
        } else {
            mm1A = l1KVBuffers_[kvL1BufId * MM_KV_BUF_BYTES];
            kScaleOffset = ((s2CalcSize + 31) >> 5 << 5) * dBaseSize;
            kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
            WaitFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
            LocalTensor<KV_T> mm1ATensor = mm1A.ReinterpretCast<KV_T>();
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(mm1ATensor, s2SplitSize, dBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyKeyTile(mm1ATensor, runInfo, s2CalcSize, subLoop);

            LocalTensor<SCALE_T> mm1AScaleTensor = mm1A.ReinterpretCast<SCALE_T>()[kScaleOffset];
            CopyKeyScaleTile(mm1AScaleTensor, runInfo, s2CalcSize, subLoop);
            SetFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
            WaitFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
        uint32_t l0cBufId = l0cBufId_;
        l0cBufId_ = (l0cBufId_ + 1U) % L0C_BUFCNT;
        WaitFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cBufId);
        LocalTensor<T> mm1ResL0C = l0CBuffers_[l0cBufId * L0C_BUF_BYTES].template ReinterpretCast<T>();
        MMParam param = MakeMMParam((uint32_t)s2CalcSize, (uint32_t)runInfo.actMSize, dBaseSize, false, true);
        if constexpr (IS_MXFP8_D512) {
            ComputeKeyPanels(mm1B, mm1ResL0C, param, kvL1BufId, qScaleOffset);
        } else {
            if constexpr (dBaseSize == 192) {
                MatmulKMX<Q_T, KV_T, T, (s2BaseSize >> 1), MATMUL_BASE_N_128, dBaseK, ABLayout::MK, ABLayout::KN,
                          L0AType, L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                    mm1A.ReinterpretCast<INPUT_T>(), mm1B.ReinterpretCast<INPUT_T>(), mmL0ABuffers_, mmL0BBuffers_,
                    mm1ResL0C, param, mm1A.ReinterpretCast<SCALE_T>()[kScaleOffset],
                    mm1B.ReinterpretCast<SCALE_T>()[qScaleOffset]);
            } else {
                MatmulFullMX<Q_T, KV_T, T, (s2BaseSize >> 1), MATMUL_BASE_N_128, dBaseSize, ABLayout::MK, ABLayout::KN,
                             L0AType, L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                    mm1A.ReinterpretCast<INPUT_T>(), mm1B.ReinterpretCast<INPUT_T>(), mmL0ABuffers_, mmL0BBuffers_,
                    mm1ResL0C, param, mm1A.ReinterpretCast<SCALE_T>()[kScaleOffset],
                    mm1B.ReinterpretCast<SCALE_T>()[qScaleOffset]);
            }
        }

        // Release Q at the last main task even when a tail task follows.
        if (unlikely(IsLastDnTask(runInfo) && (((runInfo.actSingleLoopS2Size > s2SplitSize) && (subLoop % 2 == 1)) ||
                                               (runInfo.actSingleLoopS2Size <= s2SplitSize)))) {
            SetFlag<HardEvent::MTE1_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId);
        }
        if constexpr (!IS_MXFP8_D512) {
            SetFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
        }
        SetFlag<HardEvent::M_FIX>(L0C_BUFFER_ID0 + l0cBufId);  // 通知
        WaitFlag<HardEvent::M_FIX>(L0C_BUFFER_ID0 + l0cBufId); // 等待L0C

        LocalTensor<T> mmResUbTensor =
            ubBmm1ResBuffers_[UB_MM1_RES_BUF_BYTES * bmm1ResBufId].template ReinterpretCast<T>();
        uint32_t mmReadySyncIdx = bmm1ResBufId + CC_MM1_READY_0;
        uint32_t mmFreeSyncIdx = bmm1ResBufId + CC_MM1_FREE_0;
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmFreeSyncIdx);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmFreeSyncIdx + AIV0_AIV1_OFFSET);

        FixpipeMm1Dn(mmResUbTensor, mm1ResL0C, runInfo, s2CalcSize);

        SetFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cBufId);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmReadySyncIdx);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmReadySyncIdx + AIV0_AIV1_OFFSET);
    }

    // Compute tail QK and write scores using the dynamic DN row pitch.
    __aicore__ inline void IterateBmm1DnTail(uint32_t bmm1ResBufId, RunInfoX& runInfo, uint32_t subLoop)
    {
        uint32_t tailS2Size = runInfo.actSingleLoopS2Size; // == kvTailLen(纯尾task判定)
        LocalTensor<uint8_t> qL1Tile;
        uint32_t qL1BufId = qL1BufId_;
        uint32_t qScaleOffset = ((runInfo.actMSize + 31) >> 5 << 5) * dBaseSize;
        if (unlikely(runInfo.isFirstS2Loop && subLoop == 0)) {
            qL1BufId_ = (qL1BufId_ + 1U) % L1_Q_BUFCNT;
            qL1Tile = l1QBuffers_[qL1BufId * MM_Q_BUF_BYTES];
            WaitFlag<HardEvent::MTE1_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId); // B矩阵常驻，两次Sub中，只有第一次搬B
            LocalTensor<Q_T> qTile = qL1Tile.ReinterpretCast<Q_T>();
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(qTile, mBaseSize, dBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyQueryTile(qTile, runInfo);

            LocalTensor<SCALE_T> qScaleTile = qL1Tile.ReinterpretCast<SCALE_T>()[qScaleOffset];
            CopyQueryScaleTile(qScaleTile, runInfo);
            SetFlag<HardEvent::MTE2_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
        } else {
            qL1BufId = (qL1BufId_ + 1U) % L1_Q_BUFCNT;
            qL1Tile = l1QBuffers_[qL1BufId * MM_Q_BUF_BYTES];
            SetFlag<HardEvent::MTE2_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
        }

        uint32_t kvL1BufId = kvL1BufId_;
        LocalTensor<uint8_t> kvL1Tile;
        uint32_t kScaleOffset;
        if constexpr (IS_MXFP8_D512) {
            LoadKeyPanels(runInfo, runInfo.s2Idx, tailS2Size, kvL1BufId);
        } else {
            kvL1Tile = l1KVBuffers_[kvL1BufId * MM_KV_BUF_BYTES];
            kScaleOffset = ((tailS2Size + 31) >> 5 << 5) * dBaseSize;
            kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
            WaitFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
            LocalTensor<KV_T> kvTile = kvL1Tile.ReinterpretCast<KV_T>();
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(kvTile, s2SplitSize, dBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyKeyTile(kvTile, runInfo, tailS2Size, subLoop);

            LocalTensor<SCALE_T> kScaleTile = kvL1Tile.ReinterpretCast<SCALE_T>()[kScaleOffset];
            CopyKeyScaleTile(kScaleTile, runInfo, tailS2Size, subLoop);
            SetFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
            WaitFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId);
        uint32_t l0cBufId = l0cBufId_;
        l0cBufId_ = (l0cBufId_ + 1U) % L0C_BUFCNT;
        WaitFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cBufId);
        LocalTensor<T> mm1L0CTile = l0CBuffers_[l0cBufId * L0C_BUF_BYTES].template ReinterpretCast<T>();
        MMParam mmParam = MakeMMParam((uint32_t)tailS2Size, (uint32_t)runInfo.actMSize, dBaseSize, false, true);
        if constexpr (IS_MXFP8_D512) {
            ComputeKeyPanels(qL1Tile, mm1L0CTile, mmParam, kvL1BufId, qScaleOffset);
        } else {
            if constexpr (dBaseSize == 192) {
                MatmulKMX<Q_T, KV_T, T, (s2BaseSize >> 1), MATMUL_BASE_N_128, dBaseK, ABLayout::MK, ABLayout::KN,
                          L0AType, L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                    kvL1Tile.ReinterpretCast<INPUT_T>(), qL1Tile.ReinterpretCast<INPUT_T>(), mmL0ABuffers_,
                    mmL0BBuffers_, mm1L0CTile, mmParam, kvL1Tile.ReinterpretCast<SCALE_T>()[kScaleOffset],
                    qL1Tile.ReinterpretCast<SCALE_T>()[qScaleOffset]);
            } else {
                MatmulFullMX<Q_T, KV_T, T, (s2BaseSize >> 1), MATMUL_BASE_N_128, dBaseSize, ABLayout::MK, ABLayout::KN,
                             L0AType, L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                    kvL1Tile.ReinterpretCast<INPUT_T>(), qL1Tile.ReinterpretCast<INPUT_T>(), mmL0ABuffers_,
                    mmL0BBuffers_, mm1L0CTile, mmParam, kvL1Tile.ReinterpretCast<SCALE_T>()[kScaleOffset],
                    qL1Tile.ReinterpretCast<SCALE_T>()[qScaleOffset]);
            }
        }

        if (unlikely(IsLastDnTask(runInfo) && (((runInfo.actSingleLoopS2Size > s2SplitSize) && (subLoop % 2 == 1)) ||
                                               (runInfo.actSingleLoopS2Size <= s2SplitSize)))) {
            SetFlag<HardEvent::MTE1_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId);
        }
        if constexpr (!IS_MXFP8_D512) {
            SetFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
        }
        SetFlag<HardEvent::M_FIX>(L0C_BUFFER_ID0 + l0cBufId);  // 通知
        WaitFlag<HardEvent::M_FIX>(L0C_BUFFER_ID0 + l0cBufId); // 等待L0C

        LocalTensor<T> mmResUbTensor =
            ubBmm1ResBuffers_[bmm1ResBufId * UB_MM1_RES_BUF_BYTES].template ReinterpretCast<T>();
        uint32_t mmFreeSyncIdx = CC_MM1_FREE_0 + bmm1ResBufId;
        uint32_t mmReadySyncIdx = CC_MM1_READY_0 + bmm1ResBufId;
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmFreeSyncIdx);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmFreeSyncIdx + AIV0_AIV1_OFFSET);

        FixpipeMm1DnTail(mmResUbTensor, mm1L0CTile, runInfo, tailS2Size);

        SetFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cBufId);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmReadySyncIdx);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmReadySyncIdx + AIV0_AIV1_OFFSET);
    }

    __aicore__ inline void IterateBmm1NdTail(uint32_t bmm1ResBufId, RunInfoX& runInfo, uint32_t subLoop)
    {
        uint32_t tailS2Size = runInfo.actSingleLoopS2Size; // == kvTailLen(纯尾task判定)
        LocalTensor<uint8_t> qL1Tile;
        uint32_t qSlotId = qL1BufId_;
        uint32_t qScaleOffset = ((runInfo.actMSize + 31) >> 5 << 5) * dBaseSize;
        if (unlikely(runInfo.isFirstS2Loop && subLoop == 0)) {
            qL1BufId_ = (qL1BufId_ + 1U) % L1_Q_BUFCNT;
            qL1Tile = l1QBuffers_[qSlotId * MM_Q_BUF_BYTES];
            WaitFlag<HardEvent::MTE1_MTE2>(Q_L1_BUFFER_ID0 + qSlotId);
            LocalTensor<Q_T> qTile = qL1Tile.ReinterpretCast<Q_T>();
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(qTile, mBaseSize, dBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyQueryTile(qTile, runInfo);

            LocalTensor<SCALE_T> qScaleTile = qL1Tile.ReinterpretCast<SCALE_T>()[qScaleOffset];
            CopyQueryScaleTile(qScaleTile, runInfo);
            SetFlag<HardEvent::MTE2_MTE1>(Q_L1_BUFFER_ID0 + qSlotId);
        } else {
            qSlotId = (qL1BufId_ + 1U) % L1_Q_BUFCNT;
            qL1Tile = l1QBuffers_[qSlotId * MM_Q_BUF_BYTES];
            SetFlag<HardEvent::MTE2_MTE1>(Q_L1_BUFFER_ID0 + qSlotId);
        }

        uint32_t kvL1BufId = kvL1BufId_;
        LocalTensor<uint8_t> kvL1Tile;
        uint32_t kScaleOffset;
        if constexpr (IS_MXFP8_D512) {
            LoadKeyPanels(runInfo, runInfo.s2Idx, tailS2Size, kvL1BufId);
        } else {
            kvL1Tile = l1KVBuffers_[kvL1BufId * MM_KV_BUF_BYTES];
            kScaleOffset = ((tailS2Size + 31) >> 5 << 5) * dBaseSize;
            kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
            WaitFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
            LocalTensor<KV_T> kvTile = kvL1Tile.ReinterpretCast<KV_T>();
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(kvTile, s2SplitSize, dBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyKeyTile(kvTile, runInfo, tailS2Size, subLoop);

            LocalTensor<SCALE_T> kScaleTile = kvL1Tile.ReinterpretCast<SCALE_T>()[kScaleOffset];
            CopyKeyScaleTile(kScaleTile, runInfo, tailS2Size, subLoop);
            SetFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(Q_L1_BUFFER_ID0 + qSlotId);
        if constexpr (!IS_MXFP8_D512) {
            WaitFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
        }

        uint32_t l0cSlotId = l0cBufId_;
        l0cBufId_ = (l0cBufId_ + 1U) % L0C_BUFCNT;
        WaitFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cSlotId);
        LocalTensor<T> mm1L0CTile = l0CBuffers_[l0cSlotId * L0C_BUF_BYTES].template ReinterpretCast<T>();
        MMParam mmParam = MakeMMParam((uint32_t)runInfo.actMSize, (uint32_t)tailS2Size, dBaseSize, false, true);
        if constexpr (IS_MXFP8_D512) {
            ComputeKeyPanels(qL1Tile, mm1L0CTile, mmParam, kvL1BufId, qScaleOffset);
        } else if constexpr (dBaseSize == 192) {
            MatmulKMX<Q_T, KV_T, T, MATMUL_BASE_M_128, (s2BaseSize >> 1), dBaseK, ABLayout::MK, ABLayout::KN, L0AType,
                      L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                qL1Tile.ReinterpretCast<INPUT_T>(), kvL1Tile.ReinterpretCast<INPUT_T>(), mmL0ABuffers_, mmL0BBuffers_,
                mm1L0CTile, mmParam, qL1Tile.ReinterpretCast<SCALE_T>()[qScaleOffset],
                kvL1Tile.ReinterpretCast<SCALE_T>()[kScaleOffset]);
        } else {
            MatmulFullMX<Q_T, KV_T, T, MATMUL_BASE_M_128, (s2BaseSize >> 1), dBaseSize, ABLayout::MK, ABLayout::KN,
                         L0AType, L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                qL1Tile.ReinterpretCast<INPUT_T>(), kvL1Tile.ReinterpretCast<INPUT_T>(), mmL0ABuffers_, mmL0BBuffers_,
                mm1L0CTile, mmParam, qL1Tile.ReinterpretCast<SCALE_T>()[qScaleOffset],
                kvL1Tile.ReinterpretCast<SCALE_T>()[kScaleOffset]);
        }

        if (unlikely(IsLastDnTask(runInfo) && (((runInfo.actSingleLoopS2Size > s2SplitSize) && (subLoop % 2 == 1)) ||
                                               (runInfo.actSingleLoopS2Size <= s2SplitSize)))) {
            SetFlag<HardEvent::MTE1_MTE2>(Q_L1_BUFFER_ID0 + qSlotId);
        }
        if constexpr (!IS_MXFP8_D512) {
            SetFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
        }
        SetFlag<HardEvent::M_FIX>(L0C_BUFFER_ID0 + l0cSlotId);  // 通知
        WaitFlag<HardEvent::M_FIX>(L0C_BUFFER_ID0 + l0cSlotId); // 等待L0C

        LocalTensor<T> mmResUbTensor =
            ubBmm1ResBuffers_[bmm1ResBufId * UB_MM1_RES_BUF_BYTES].template ReinterpretCast<T>();
        uint32_t mmFreeSyncIdx = CC_MM1_FREE_0 + bmm1ResBufId;
        uint32_t mmReadySyncIdx = CC_MM1_READY_0 + bmm1ResBufId;
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmFreeSyncIdx);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmFreeSyncIdx + AIV0_AIV1_OFFSET);

        FixpipeMm1Tail(mmResUbTensor, mm1L0CTile, runInfo, tailS2Size);

        SetFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cSlotId);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmReadySyncIdx);
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmReadySyncIdx + AIV0_AIV1_OFFSET);
    }

    __aicore__ inline void IterateBmm2(RunInfoX& runInfo, RunInfoX* curBmm1Info = nullptr)
    {
        uint32_t pL1BufId = l1PBufId_;
        l1PBufId_ = (l1PBufId_ + 1U) % L1_P_BUFCNT;
        if constexpr (USE_DN) {
            if constexpr (HAS_V_TAIL) {
                if (unlikely(runInfo.isVtailTask)) {
                    IterateBmm2DnTail(pL1BufId, runInfo);
                    return;
                }
            }
            IterateBmm2Dn(pL1BufId, runInfo);
        } else {
            if constexpr (HAS_V_TAIL) {
                if (unlikely(runInfo.isVtailTask)) {
                    IterateBmm2NdTail(pL1BufId, runInfo);
                    return;
                }
            }
            IterateBmm2Nd(pL1BufId, runInfo, curBmm1Info);
        }
    }

    // 发一片 V（含 v-scale）到 L1 的一个槽位：只发不等到齐，供双缓冲预取用。
    __aicore__ inline uint32_t IssueValueSlice(RunInfoX& runInfo, uint32_t s2Off, uint32_t realK, uint32_t dOffset = 0U)
    {
        const uint32_t kvL1BufId = kvL1BufId_;
        kvL1BufId_ = (kvL1BufId + 1U) % L1_KV_BUFCNT;
        LocalTensor<uint8_t> kvL1Tile = l1KVBuffers_[kvL1BufId * MM_KV_BUF_BYTES];
        WaitFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
        LocalTensor<KV_T> kvTile = kvL1Tile.ReinterpretCast<KV_T>();
        const uint32_t width = IS_MXFP8_D512 ? KV_SLOT_SIZE_D : constInfo_.dSizeV;
        if (unlikely(runInfo.isLastS2Loop)) {
            InitValueL1BufferNoTrans(kvTile, realK, width);
        }
        if constexpr (!isDAligned) {
            InitValueL1BufferNAxis(kvTile, s2SplitSize + s2SplitSize / MXFP_GROUP_SIZE, dVBaseSize);
            AscendC::PipeBarrier<PIPE_MTE2>();
        }
        CopyValueSlice(kvTile, runInfo.s2Idx + s2Off, realK, dOffset, width, runInfo);
        uint32_t vScaleOffset = (((realK) + 63) >> 6 << 6) * (IS_MXFP8_D512 ? KV_SLOT_SIZE_D : dVBaseSize);
        LocalTensor<SCALE_T> vScaleTile = kvL1Tile.ReinterpretCast<SCALE_T>()[vScaleOffset];
        CopyValueScaleSlice(vScaleTile, (runInfo.s2Idx + s2Off) / MXFP_DIVISOR_SIZE, (realK + 63) / MXFP_DIVISOR_SIZE,
                            dOffset * MXFP_MULTI_BASE_SIZE, width * MXFP_MULTI_BASE_SIZE, runInfo);
        SetFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
        return kvL1BufId;
    }

    __aicore__ inline void IterateBmm2Nd(uint32_t pL1BufId, RunInfoX& runInfo, RunInfoX* curBmm1Info = nullptr)
    {
        LocalTensor<uint8_t> mm2A = l1PBuffers_[pL1BufId * L1_P_BUF_BYTES];
        uint32_t pSyncIdx = CC_L1P_0 + pL1BufId;
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pSyncIdx);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pSyncIdx + AIV0_AIV1_OFFSET);

        uint32_t pScaleOffset = mBaseSize * s2BaseSize; // PScale offset in L1.
        LocalTensor<SCALE_T> mm2AScaleFakeTensor = mm2A.ReinterpretCast<SCALE_T>()[pScaleOffset];

        uint32_t l0cBufId = l0cBufId_;
        if constexpr (SPLIT_PV_L0C) {
            // PV 占用两块 L0C，下一轮 QK 从第一块开始。
            l0cBufId = 0U;
            l0cBufId_ = 0U;
        } else {
            l0cBufId_ = (l0cBufId_ + 1U) % L0C_BUFCNT;
        }
        WaitFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cBufId);
        LocalTensor<T> mm2ResL0C = l0CBuffers_[l0cBufId * L0C_BUF_BYTES].template ReinterpretCast<T>();

        if constexpr (!IS_MXFP8_D512) {
            // 在 MMAD 循环前向 FIX 流水线下发等待 AIV 释放 UB 槽位的指令，使等待与 PV 计算重叠。
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CC_MM2_FREE);
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CC_MM2_FREE + AIV0_AIV1_OFFSET);
        }

        constexpr uint32_t baseK = BMM2_BASE_K;
        uint64_t l1BaseKOffset = baseK * mBaseSize;
        const uint64_t l1ScaleOffset = s2SplitSize / MXFP_GROUP_SIZE * runInfo.actMSizeAlign32;
        // Only the task ending at the sequence boundary contains the tail.
        uint32_t tailLen = 0;
        if constexpr (HAS_V_TAIL) {
            if (runInfo.s2Idx + runInfo.actSingleLoopS2Size >= runInfo.actS2Size) {
                tailLen = runInfo.kvTailLen;
            }
        }
        uint32_t kMainSize = runInfo.actSingleLoopS2Size - tailLen;
        const uint32_t kLoops = CeilDiv(kMainSize, baseK);
        // 双缓冲：先把第 0 片 V 发出去；之后每片都在上一片 MMAD 之前发下一片，
        // 让两片 V 同时在飞（L1 有 L1_KV_BUFCNT 个槽），把单次搬运延迟藏到 PV 计算后面。
        uint32_t curSlot = 0;
        uint32_t nextSlot = 0;
        if constexpr (!IS_MXFP8_D512) {
            if (kLoops > 0) {
                if (vPrefetchValid_ && vPrefetchLoop_ == runInfo.loop) {
                    curSlot = vPrefetchSlot_;
                    vPrefetchValid_ = false;
                } else {
                    curSlot = IssueValueSlice(runInfo, 0, (kLoops == 1) ? kMainSize : baseK);
                }
            }
        }
        for (uint32_t kIdx = 0; kIdx < kLoops; kIdx++) {
            uint32_t realK = (kIdx == kLoops - 1) ? (kMainSize - kIdx * baseK) : baseK;
            MMParam param =
                MakeMMParam((uint32_t)mBaseSize, dVBaseSize, (realK + 63) / MXFP_DIVISOR_SIZE * MXFP_DIVISOR_SIZE,
                            false, false, kIdx == 0, kIdx == 0);
            param.realM = (uint32_t)runInfo.actMSize;
            if constexpr (IS_MXFP8_D512) {
                const uint32_t kvL1BufId = IssueValueSlice(runInfo, kIdx * baseK, realK);
                MatmulPvByN(mm2A, mm2AScaleFakeTensor, mm2ResL0C, runInfo, param, kvL1BufId, kIdx, kIdx + 1U == kLoops,
                            l1ScaleOffset);
            } else {
                if (kIdx + 1 < kLoops) {
                    uint32_t nextRealK = (kIdx + 1 == kLoops - 1) ? (kMainSize - (kIdx + 1) * baseK) : baseK;
                    nextSlot = IssueValueSlice(runInfo, (kIdx + 1) * baseK, nextRealK);
                } else if constexpr (!HAS_V_TAIL) {
                    if (curBmm1Info != nullptr) {
                        uint32_t nextS2Idx = curBmm1Info->s2Idx + s2BaseSize;
                        if (nextS2Idx < curBmm1Info->actS2Size) {
                            uint32_t nextS2Rem = curBmm1Info->actS2Size - nextS2Idx;
                            uint32_t nextS2Size = (nextS2Rem < s2SplitSize) ? nextS2Rem : s2SplitSize;
                            uint32_t pfSlot = kvL1BufId_;
                            kvL1BufId_ = (pfSlot + 1U) % L1_KV_BUFCNT;
                            WaitFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + pfSlot);
                            LocalTensor<uint8_t> pfBuf = l1KVBuffers_[pfSlot * MM_KV_BUF_BYTES];
                            LocalTensor<KV_T> pfTensor = pfBuf.ReinterpretCast<KV_T>();
                            if constexpr (!isDAligned) {
                                InitValueL1BufferNAxis(pfTensor, s2SplitSize, dBaseSize);
                                AscendC::PipeBarrier<PIPE_MTE2>();
                            }
                            CopyKeySlice(pfTensor, nextS2Idx, nextS2Size, 0, constInfo_.dSize, *curBmm1Info);
                            uint32_t pfScaleOff = ((nextS2Size + 31) >> 5 << 5) * dBaseSize;
                            LocalTensor<SCALE_T> pfScaleTensor = pfBuf.ReinterpretCast<SCALE_T>()[pfScaleOff];
                            CopyKeyScaleSlice(pfScaleTensor, nextS2Idx, nextS2Size, 0, dBaseSize / MXFP_GROUP_SIZE,
                                              *curBmm1Info);
                            SetFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + pfSlot);
                            kPrefetchSlot_ = pfSlot;
                            kPrefetchLoop_ = curBmm1Info->loop + 1U;
                            kPrefetchSubLoop_ = 0U;
                            kPrefetchValid_ = true;
                        }
                    }
                }
                LocalTensor<uint8_t> curBuf = l1KVBuffers_[curSlot * MM_KV_BUF_BYTES];
                LocalTensor<KV_T> curTensor = curBuf.ReinterpretCast<KV_T>();
                uint32_t curScaleOff = (((realK) + 63) >> 6 << 6) * dVBaseSize;
                LocalTensor<SCALE_T> curScale = curBuf.ReinterpretCast<SCALE_T>()[curScaleOff];
                WaitFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + curSlot);
                MatmulFullMX<INPUT_T, KV_T, T, MATMUL_BASE_M_128, dVBaseSize, baseK, ABLayout::MK, ABLayout::KN,
                             L0AType, L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                    mm2A.ReinterpretCast<INPUT_T>()[kIdx * l1BaseKOffset], curTensor, mmL0ABuffers_, mmL0BBuffers_,
                    mm2ResL0C, param, mm2AScaleFakeTensor[kIdx * l1ScaleOffset], curScale);
                SetFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + curSlot);
                curSlot = nextSlot;
            }
        }
        const uint32_t dvStartOffset = SPLIT_PV_L0C && kLoops != 0U ? BMM2_DV_TILE_SIZE : 0U;
        FixpipeMm2<IS_MXFP8_D512>(mm2ResL0C, runInfo, l0cBufId, dvStartOffset);
    }

    // Tail PV uses BF16 operands; Vec2 merges its result with the main softmax state.
    __aicore__ inline void IterateBmm2DnTail(uint32_t pL1BufId, RunInfoX& runInfo)
    {
        LocalTensor<uint8_t> mm2A = l1PBuffers_[pL1BufId * L1_P_BUF_BYTES];
        uint32_t pSyncIdx = CC_L1P_0 + pL1BufId;
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pSyncIdx);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pSyncIdx + AIV0_AIV1_OFFSET);

        // P尾区(bf16)在l1P槽的偏移(与V1写侧同公式): 主区(fp8)+scale区之后
        constexpr uint64_t pTailOffset =
            (static_cast<uint64_t>(mBaseSize) * s2BaseSize + mBaseSize * s2BaseSize / 32) / sizeof(bfloat16_t);

        uint32_t l0cBufId = l0cBufId_;
        l0cBufId_ = (l0cBufId_ + 1U) % L0C_BUFCNT;
        WaitFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cBufId);
        LocalTensor<T> mm2ResL0C = l0CBuffers_[l0cBufId * L0C_BUF_BYTES].template ReinterpretCast<T>();
        MMParam tailParam =
            MakeMMParam((uint32_t)mBaseSize, BMM2_DV_TILE_SIZE, MXFP8_V_TAIL_BOUNDARY, USE_DN, false, true, true);
        // D512 的 BF16 V 尾块按 256 列分两次搬入 L1，计算结果按列写入同一块 L0C。
        const uint32_t width = IS_MXFP8_D512 ? BMM2_DV_TILE_SIZE : constInfo_.dSizeV;
        for (uint32_t dvOffset = 0; dvOffset < dVBaseSize; dvOffset += BMM2_DV_TILE_SIZE) {
            uint32_t kvL1BufId = kvL1BufId_;
            kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
            LocalTensor<uint8_t> mm2BTail = l1KVBuffers_[kvL1BufId * MM_KV_BUF_BYTES];
            WaitFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
            {
                LocalTensor<bfloat16_t> mm2BTailTensor = mm2BTail.ReinterpretCast<bfloat16_t>();
                FaL1Tensor<bfloat16_t, L1Format::NZ> l1Tensor{.tensor = mm2BTailTensor,
                                                              .rowCount = MXFP8_V_TAIL_BOUNDARY};
                GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                                  .n2Idx = runInfo.n2Idx,
                                  .s2Idx = 0,
                                  .dIdx = dvOffset,
                                  .s2DealSize = MXFP8_V_TAIL_BOUNDARY, // Padding is cleared before MTE1 reads L1.
                                  .dDealSize = width};
                this->copyVTailGmToL1_(l1Tensor, this->vTailGm_, gmCoord);
            }
            // Finish the GM copy before overwriting its padding in L1.
            AscendC::PipeBarrier<PIPE_MTE2>();
            // Clear unused V rows so zero P cannot multiply NaN/Inf padding.
            if (runInfo.kvTailLen < MXFP8_V_TAIL_BOUNDARY) {
                InitConstValueParams<half> vTailPadParams;
                vTailPadParams.repeatTimes = AttentionCommon::Align(width, 16U) / 16U;
                vTailPadParams.blockNum = MXFP8_V_TAIL_BOUNDARY - runInfo.kvTailLen;
                vTailPadParams.dstGap = runInfo.kvTailLen;
                vTailPadParams.initValue = 0;
                InitConstValue(mm2BTail.ReinterpretCast<bfloat16_t>().ReinterpretCast<half>()[runInfo.kvTailLen * 16U],
                               vTailPadParams);
            }
            // MTE1 must wait for both the GM copy and the padding clear.
            SetFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
            WaitFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
            MatmulFull<bfloat16_t, bfloat16_t, T, MATMUL_BASE_M_128, BMM2_DV_TILE_SIZE, MXFP_DIVISOR_SIZE, ABLayout::MK,
                       ABLayout::KN, L0AType, L0BType>(mm2A.ReinterpretCast<bfloat16_t>()[pTailOffset],
                                                       mm2BTail.ReinterpretCast<bfloat16_t>(), mmL0ABuffers_,
                                                       mmL0BBuffers_, mm2ResL0C[dvOffset * mBaseSize], tailParam);
            SetFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId); // 释放KV slot
        }

        FixpipeMm2(mm2ResL0C, runInfo, l0cBufId);
    }

    __aicore__ inline void IterateBmm2NdTail(uint32_t pL1BufId, RunInfoX& runInfo)
    {
        LocalTensor<uint8_t> mm2A = l1PBuffers_[L1_P_BUF_BYTES * pL1BufId];
        uint32_t pSyncIdx = pL1BufId + CC_L1P_0;
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pSyncIdx);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(AIV0_AIV1_OFFSET + pSyncIdx);

        // P尾区(bf16)在l1P槽的偏移(与V1写侧同公式): 主区(fp8)+scale区之后
        constexpr uint64_t pTailOffset =
            (static_cast<uint64_t>(mBaseSize) * s2BaseSize + mBaseSize * s2BaseSize / 32) / sizeof(bfloat16_t);

        uint32_t l0cBufId = l0cBufId_;
        l0cBufId_ = (l0cBufId_ + 1U) % L0C_BUFCNT;
        WaitFlag<HardEvent::FIX_M>(l0cBufId + L0C_BUFFER_ID0);
        LocalTensor<T> mm2ResL0C = l0CBuffers_[l0cBufId * L0C_BUF_BYTES].template ReinterpretCast<T>();
        MMParam tailParam =
            MakeMMParam((uint32_t)mBaseSize, dVBaseSize, MXFP8_V_TAIL_BOUNDARY, USE_DN, false, true, true);
        tailParam.realM = (uint32_t)runInfo.actMSize;
        {
            uint32_t kvL1BufId = kvL1BufId_;
            kvL1BufId_ = (kvL1BufId_ + 1U) % L1_KV_BUFCNT;
            LocalTensor<uint8_t> mm2BTail = l1KVBuffers_[MM_KV_BUF_BYTES * kvL1BufId];
            WaitFlag<HardEvent::MTE1_MTE2>(kvL1BufId + KV_L1_BUFFER_ID0);
            {
                LocalTensor<bfloat16_t> mm2BTailTensor = mm2BTail.ReinterpretCast<bfloat16_t>();
                FaL1Tensor<bfloat16_t, L1Format::NZ> vTailL1Tensor{.tensor = mm2BTailTensor,
                                                                   .rowCount = MXFP8_V_TAIL_BOUNDARY};
                GmKvCoord vTailCoord{.bIdx = runInfo.bIdx,
                                     .n2Idx = runInfo.n2Idx,
                                     .s2Idx = 0,
                                     .dIdx = 0,
                                     .s2DealSize = MXFP8_V_TAIL_BOUNDARY, // Padding is cleared before MTE1 reads L1.
                                     .dDealSize = constInfo_.dSizeV};
                this->copyVTailGmToL1_(vTailL1Tensor, this->vTailGm_, vTailCoord);
            }
            // Finish the GM copy before overwriting its padding in L1.
            AscendC::PipeBarrier<PIPE_MTE2>();
            // Clear unused V rows so zero P cannot multiply NaN/Inf padding.
            if (runInfo.kvTailLen < MXFP8_V_TAIL_BOUNDARY) {
                InitConstValueParams<half> vTailPadParams;
                vTailPadParams.blockNum = MXFP8_V_TAIL_BOUNDARY - runInfo.kvTailLen;
                vTailPadParams.dstGap = runInfo.kvTailLen;
                vTailPadParams.repeatTimes = AttentionCommon::Align((uint32_t)constInfo_.dSizeV, 16U) / 16U;
                vTailPadParams.initValue = 0;
                InitConstValue(mm2BTail.ReinterpretCast<bfloat16_t>().ReinterpretCast<half>()[runInfo.kvTailLen * 16U],
                               vTailPadParams);
            }
            // MTE1 must wait for both the GM copy and the padding clear.
            SetFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
            WaitFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
            if constexpr (IS_MXFP8_D512) {
                MatmulN<bfloat16_t, bfloat16_t, T, mBaseSize, BMM2_DV_TILE_SIZE, MXFP_DIVISOR_SIZE, ABLayout::MK,
                        ABLayout::KN, L0AType, L0BType>(mm2A.ReinterpretCast<bfloat16_t>()[pTailOffset],
                                                        mm2BTail.ReinterpretCast<bfloat16_t>(), mmL0ABuffers_,
                                                        mmL0BBuffers_, mm2ResL0C, tailParam);
            } else {
                MatmulFull<bfloat16_t, bfloat16_t, T, MATMUL_BASE_M_128, dVBaseSize, MXFP_DIVISOR_SIZE, ABLayout::MK,
                           ABLayout::KN, L0AType, L0BType>(mm2A.ReinterpretCast<bfloat16_t>()[pTailOffset],
                                                           mm2BTail.ReinterpretCast<bfloat16_t>(), mmL0ABuffers_,
                                                           mmL0BBuffers_, mm2ResL0C, tailParam);
            }
            SetFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId); // 释放KV slot
        }

        FixpipeMm2(mm2ResL0C, runInfo, l0cBufId);
    }

    template <bool WAIT_UB = true>
    __aicore__ inline void FixpipeMm2(const LocalTensor<T>& mm2ResL0C, const RunInfoX& runInfo, uint32_t l0cBufId,
                                      uint32_t dvStartOffset = 0U, uint32_t dvEndOffset = dVBaseSize)
    {
        if constexpr (SPLIT_PV_L0C) {
            l0cBufId = dvStartOffset / BMM2_DV_TILE_SIZE;
            if (dvEndOffset - dvStartOffset == dVBaseSize) {
                // 空 K 段未进入 MMAD 循环，需补齐第二块 L0C 的等待。
                WaitFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + 1U);
            }
        }
        SetFlag<HardEvent::M_FIX>(L0C_BUFFER_ID0 + l0cBufId);
        WaitFlag<HardEvent::M_FIX>(L0C_BUFFER_ID0 + l0cBufId);
        auto mm2UbTensor = ubBmm2ResBuf_.template ReinterpretCast<T>();
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C→UB;FixpipeParamsM300:L0C→UB
        fixpipeParams.nSize = IS_MXFP8_D512 ? BMM2_DV_TILE_SIZE : ((constInfo_.dSizeV + 7) >> 3 << 3);

        if constexpr (!USE_DN) {
            fixpipeParams.mSize = (runInfo.actMSize + 31) >> 5 << 5;
            fixpipeParams.srcStride = ((runInfo.actMSize + 15) / 16) * 16;
        } else {
            fixpipeParams.srcStride = ((mBaseSize + 15) / 16) * 16;
            fixpipeParams.mSize = mBaseSize;
        }
        fixpipeParams.dualDstCtl = 1;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.dstStride = (BMM2_DV_TILE_SIZE + 15) >> 4 << 4;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;

        for (uint32_t dvOffset = dvStartOffset; dvOffset < dvEndOffset; dvOffset += BMM2_DV_TILE_SIZE) {
            if constexpr (WAIT_UB) {
                CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CC_MM2_FREE);
                CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CC_MM2_FREE + AIV0_AIV1_OFFSET);
            }
            const uint32_t panel = dvOffset / BMM2_DV_TILE_SIZE;
            const uint32_t resultOffset =
                SPLIT_PV_L0C ? panel * (L0C_BUF_BYTES / sizeof(T)) : dvOffset * fixpipeParams.srcStride;
            Fixpipe<T, T, BMM2_FIXPIPE_CONFIG>(mm2UbTensor, mm2ResL0C[resultOffset], fixpipeParams);
            if constexpr (SPLIT_PV_L0C) {
                SetFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + panel);
            } else if constexpr (!IS_MXFP8_D512) {
                SetFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cBufId);
            }
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CC_MM2_READY);
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CC_MM2_READY + AIV0_AIV1_OFFSET);
        }
        if constexpr (IS_MXFP8_D512 && HAS_V_TAIL) {
            SetFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cBufId);
        }
    }

    // 普通 DN 和 D512 共用 P 准备、K 分块和 V 搬运。
    // D512 复用一次加载的 P，分别与两块 V 相乘，L0A 和 L0B 独立轮转。
    __aicore__ inline void MatmulPvByN(const LocalTensor<uint8_t>& mm2A,
                                       const LocalTensor<SCALE_T>& mm2AScaleFakeTensor, const LocalTensor<T>& mm2ResL0C,
                                       const RunInfoX& runInfo, const MMParam& param, uint32_t firstKvL1BufId,
                                       uint32_t kIdx, bool isLastKTile, uint64_t l1ScaleOffset)
    {
        MMParam pScaleL1Param = param;
        pScaleL1Param.singleK = s2SplitSize;
        auto l0aBuffer = mmL0ABuffers_.Get();
        l0aBuffer.template Wait<HardEvent::M_MTE1>();
        auto pL0 = l0aBuffer.template GetTensor<mx_fp8_e4m3_t>();
        // PScale 在 L1 中按 256 个 token 排布，PV 每次读取其中的 128 个。
        constexpr uint32_t kTilesPerPBlock = s2SplitSize / BMM2_BASE_K;
        const uint32_t scaleKStart = (kIdx % kTilesPerPBlock) * (BMM2_BASE_K / MXFP_DIVISOR_SIZE);
        auto pScaleL1 = mm2AScaleFakeTensor[(kIdx / kTilesPerPBlock) * l1ScaleOffset];
        // DN 的 P 在 L1 中按 [M/32, S2, 32] 排布。
        const uint32_t pOffset =
            USE_DN ? (kIdx / kTilesPerPBlock) * s2SplitSize * mBaseSize + (kIdx % kTilesPerPBlock) * BMM2_BASE_K * 32U :
                     kIdx * BMM2_BASE_K * mBaseSize;
        LoadDataToL0AMx<INPUT_T, mx_fp8_e4m3_t, USE_DN ? s2SplitSize : BMM2_BASE_K>(
            pL0, mm2A.ReinterpretCast<INPUT_T>(), pScaleL1, pScaleL1Param, pOffset, param.singleK, param.singleM,
            scaleKStart);
        MmadParams params;
        params.m = USE_DN ? mBaseSize : (param.realM == 1U ? 16U : param.realM);
        params.n = BMM2_DV_TILE_SIZE;
        params.k = param.singleK;
        params.cmatrixInitVal = param.isOutKFisrt;
        params.cmatrixSource = false;
        params.unitFlag = param.unitFlag;
        const uint32_t alignedResultRows = AttentionCommon::Align(static_cast<uint32_t>(params.m), 16U);
        for (uint32_t dvOffset = 0; dvOffset < dVBaseSize; dvOffset += BMM2_DV_TILE_SIZE) {
            auto l0bBuffer = mmL0BBuffers_.Get();
            l0bBuffer.template Wait<HardEvent::M_MTE1>();
            auto vL0 = l0bBuffer.template GetTensor<mx_fp8_e4m3_t>();
            const uint32_t kvL1BufId = (firstKvL1BufId + dvOffset / KV_SLOT_SIZE_D) % L1_KV_BUFCNT;
            const uint32_t slotDvOffset = dvOffset % KV_SLOT_SIZE_D;
            LocalTensor<uint8_t> kvL1Tile = l1KVBuffers_[kvL1BufId * MM_KV_BUF_BYTES];
            LocalTensor<KV_T> kvTile = kvL1Tile.ReinterpretCast<KV_T>()[slotDvOffset * param.singleK];
            const uint32_t vScaleOffset =
                param.singleK * KV_SLOT_SIZE_D + slotDvOffset * (param.singleK / MXFP_GROUP_SIZE);
            LocalTensor<SCALE_T> vScaleTile = kvL1Tile.ReinterpretCast<SCALE_T>()[vScaleOffset];
            if (slotDvOffset == 0U) {
                WaitFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
            }
            LoadDataToL0BMx<KV_T, mx_fp8_e4m3_t>(vL0, kvTile, vScaleTile, param, 0, param.singleK, BMM2_DV_TILE_SIZE);
            if (slotDvOffset + BMM2_DV_TILE_SIZE == KV_SLOT_SIZE_D) {
                SetFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
            }
            l0bBuffer.template Set<HardEvent::MTE1_M>();
            l0bBuffer.template Wait<HardEvent::MTE1_M>();
            const uint32_t resultOffset = SPLIT_PV_L0C ? (dvOffset / BMM2_DV_TILE_SIZE) * (L0C_BUF_BYTES / sizeof(T)) :
                                                         dvOffset * alignedResultRows;
            if constexpr (SPLIT_PV_L0C) {
                if (kIdx == 0U && dvOffset == BMM2_DV_TILE_SIZE) {
                    // 第二块 L0C 可以等到首次使用前再等待 Fixpipe 释放。
                    WaitFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + 1U);
                }
            }
            Mmad(mm2ResL0C[resultOffset], pL0, vL0, params);
            l0bBuffer.template Set<HardEvent::M_MTE1>();
            if constexpr (SPLIT_PV_L0C) {
                if (dvOffset == 0U && isLastKTile) {
                    FixpipeMm2(mm2ResL0C, runInfo, 0U, 0U, BMM2_DV_TILE_SIZE);
                }
            }
        }
        l0aBuffer.template Set<HardEvent::M_MTE1>();
    }

    __aicore__ inline void IterateBmm2Dn(uint32_t pL1BufId, RunInfoX& runInfo)
    {
        LocalTensor<uint8_t> mm2A = l1PBuffers_[pL1BufId * L1_P_BUF_BYTES];
        uint32_t pSyncIdx = CC_L1P_0 + pL1BufId;
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pSyncIdx);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(pSyncIdx + AIV0_AIV1_OFFSET);

        constexpr uint32_t pScaleOffset = mBaseSize * s2BaseSize;
        // DN 将当前 S2 子块使用的 PScale 初始化为 1.0。
        constexpr uint32_t pScaleSliceSize = mBaseSize * s2SplitSize / MXFP_GROUP_SIZE;
        const uint32_t offset = pScaleOffset + (runInfo.actSingleLoopS2Size > s2SplitSize ? pScaleSliceSize : 0U);
        auto scale = mm2A.ReinterpretCast<int16_t>()[offset / sizeof(int16_t)];
        InitConstValue(scale, {1, pScaleSliceSize * sizeof(SCALE_T) / blockBytes, 0, 0x7f7f});
        LocalTensor<SCALE_T> mm2AScaleFakeTensor = mm2A.ReinterpretCast<SCALE_T>()[pScaleOffset];

        uint32_t l0cBufId = l0cBufId_;
        if constexpr (SPLIT_PV_L0C) {
            // PV 占用两块 L0C，下一轮 QK 从第一块开始。
            l0cBufId = 0U;
            l0cBufId_ = 0U;
        } else {
            l0cBufId_ = (l0cBufId_ + 1U) % L0C_BUFCNT;
        }
        WaitFlag<HardEvent::FIX_M>(L0C_BUFFER_ID0 + l0cBufId);
        LocalTensor<T> mm2ResL0C = l0CBuffers_[l0cBufId * L0C_BUF_BYTES].template ReinterpretCast<T>();

        constexpr uint64_t l1BaseKOffset = BMM2_BASE_K * mBaseSize;
        constexpr uint64_t l1ScaleOffset = s2SplitSize / MXFP_GROUP_SIZE * mBaseSize;
        // Exclude the tail from the main PV task.
        uint32_t tailLen = 0;
        if constexpr (HAS_V_TAIL) {
            if (runInfo.s2Idx + runInfo.actSingleLoopS2Size >= runInfo.actS2Size) {
                tailLen = runInfo.kvTailLen;
            }
        }
        uint32_t kMainSize = runInfo.actSingleLoopS2Size - tailLen;
        const uint32_t kLoops = CeilDiv(kMainSize, BMM2_BASE_K);
        uint32_t realK = BMM2_BASE_K;
        for (uint32_t kIdx = 0; kIdx < kLoops; kIdx++) {
            if (kIdx == kLoops - 1) {
                realK = kMainSize - kIdx * BMM2_BASE_K;
            }
            const uint32_t kvL1BufId = kvL1BufId_;
            constexpr uint32_t valueCopyTimes = IS_MXFP8_D512 ? dVBaseSize / KV_SLOT_SIZE_D : 1U;
            for (uint32_t i = 0; i < valueCopyTimes; ++i) {
                IssueValueSlice(runInfo, kIdx * BMM2_BASE_K, realK, i * KV_SLOT_SIZE_D);
            }
            MMParam param =
                MakeMMParam((uint32_t)mBaseSize, dVBaseSize, (realK + 63) / MXFP_DIVISOR_SIZE * MXFP_DIVISOR_SIZE,
                            USE_DN, false, kIdx == 0, kIdx == 0);
            if constexpr (IS_MXFP8_D512) {
                MatmulPvByN(mm2A, mm2AScaleFakeTensor, mm2ResL0C, runInfo, param, kvL1BufId, kIdx, kIdx + 1U == kLoops,
                            l1ScaleOffset);
            } else {
                WaitFlag<HardEvent::MTE2_MTE1>(KV_L1_BUFFER_ID0 + kvL1BufId);
                auto mm2B = l1KVBuffers_[kvL1BufId * MM_KV_BUF_BYTES];
                const uint32_t vScaleOffset = param.singleK * dVBaseSize;
                MatmulFullMX<INPUT_T, KV_T, T, MATMUL_BASE_M_128, dVBaseSize, BMM2_BASE_K, ABLayout::MK, ABLayout::KN,
                             L0AType, L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                    mm2A.ReinterpretCast<INPUT_T>()[kIdx * l1BaseKOffset], mm2B.template ReinterpretCast<KV_T>(),
                    mmL0ABuffers_, mmL0BBuffers_, mm2ResL0C, param, mm2AScaleFakeTensor[kIdx * l1ScaleOffset],
                    mm2B.template ReinterpretCast<SCALE_T>()[vScaleOffset]);
                SetFlag<HardEvent::MTE1_MTE2>(KV_L1_BUFFER_ID0 + kvL1BufId);
            }
        }
        const uint32_t dvStartOffset = SPLIT_PV_L0C && kLoops != 0U ? BMM2_DV_TILE_SIZE : 0U;
        FixpipeMm2(mm2ResL0C, runInfo, l0cBufId, dvStartOffset);
    }

    __aicore__ inline void InitValueL1BufferNAxis(const LocalTensor<KV_T>& valueL1, const uint32_t k, const uint32_t n)
    {
        InitConstValueParams<half> initConstValueParams;
        initConstValueParams.repeatTimes = n / 32U;
        initConstValueParams.blockNum = k;
        initConstValueParams.dstGap = 0;
        initConstValueParams.initValue = 0;
        InitConstValue(valueL1.template ReinterpretCast<half>(), initConstValueParams);
    }

    __aicore__ inline void InitValueL1BufferNoTrans(const LocalTensor<KV_T>& valueL1, const uint32_t realK,
                                                    const uint32_t curN)
    {
        InitConstValueParams<half> initConstValueParams;
        uint32_t curPadK = (realK + 63) >> 6 << 6;
        // nd2nz pading to k 64 align, (k,n)->(n1,k1,k0,n0)
        uint32_t movK = realK;
        if (curPadK == movK) {
            return;
        }
        uint64_t offset = movK * 16U;
        initConstValueParams.blockNum = curPadK - movK;
        initConstValueParams.dstGap = movK;
        initConstValueParams.repeatTimes = AttentionCommon::Align(curN, 16U) / 32U;
        initConstValueParams.initValue = 0;
        InitConstValue(valueL1.template ReinterpretCast<half>()[offset], initConstValueParams);
    }

    __aicore__ inline void InitValueL1BufferTrans(const LocalTensor<KV_T>& valueL1, const uint32_t realK,
                                                  const uint32_t curN)
    {
        InitConstValueParams<half> initConstValueParams;
        uint64_t offset = 0;
        uint32_t curPadK = ((realK) + 63) >> 6 << 6;
        // nd2nz pading to 64 align, (n,k)->(k1,n1,n0,k0)
        if (curPadK - realK < 32U) {
            return;
        }
        // pad n1, n0, 16 for half
        initConstValueParams.repeatTimes = 1;
        initConstValueParams.blockNum = AttentionCommon::Align(curN, 16U);
        initConstValueParams.dstGap = 0;
        initConstValueParams.initValue = 0;
        uint64_t kAlign = AttentionCommon::Align(realK, 16U) / 32U * 16U;
        offset = curN * kAlign;
        InitConstValue(valueL1.template ReinterpretCast<half>()[offset], initConstValueParams);
    }
}; // QuantFlashAttnBlockCubeMxfp8

template <typename INPUT_T, typename T, LayOutTypeEnum layout = LayOutTypeEnum::None,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned128,
          DTemplateType dVTemplateType = DTemplateType::Aligned128, uint8_t KvLayoutType = 0, bool useDn = false,
          bool hasVTail = false>
class QuantFlashAttnBlockCubeMxfp8Dummy {
public:
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType;
    static constexpr LayOutTypeEnum LAYOUT = layout;
    static constexpr bool PAGE_ATTENTION = (KvLayoutType > 0);
    static constexpr bool USE_DN = useDn;
    static constexpr bool HAS_V_TAIL = hasVTail;
    // D=192 / D_v=128(config5) 场景 L1 超预算, 定向回退为 3 槽;
    // P 槽深度与 D 无关, producer(AIV) 领先 consumer(AIC) 恒为 2, 3 槽为理论下限
    static constexpr bool USE_3_P_SLOTS = (dBaseSize == 192U && dVBaseSize == 128U);

    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using MM_T = T;
    using ConstInfoX = std::conditional_t<HAS_V_TAIL, ConstInfoVTail_t, ConstInfo_t>;
    using RunInfoX = std::conditional_t<HAS_V_TAIL, RunInfoVTailX, ::RunInfoX>;
    __aicore__ inline QuantFlashAttnBlockCubeMxfp8Dummy(ConstInfoX& constInfo){};
    __aicore__ inline void InitCrossCoreSync() {}
    __aicore__ inline void UnInitCrossCoreSync() {}
    __aicore__ inline void ResetPrefetchState() {}
};
} // namespace BaseApi

#endif // QUANT_FLASH_ATTN_BLOCK_CUBE_MXFP8_H_
