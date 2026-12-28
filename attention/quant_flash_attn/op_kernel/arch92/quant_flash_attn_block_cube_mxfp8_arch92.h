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
 * \file quant_flash_attn_block_cube_mxfp8_arch92.h
 * \brief
 */
#ifndef QUANT_FLASH_ATTN_BLOCK_CUBE_MXFP8_ARCH92_H_
#define QUANT_FLASH_ATTN_BLOCK_CUBE_MXFP8_ARCH92_H_

#include "../../../common/op_kernel/offset_calculator.h"
#include "../../../common/op_kernel/matmul.h"
#include "../../../common/op_kernel/FixpipeOut.h"
#include "../../../common/op_kernel/arch35/infer_flash_attention_comm_arch35.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "../arch35/memory_copy_arch35_quant_flash_attn.h"

#include "kernel_operator_list_tensor_intf.h"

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

template <typename INPUT_T, typename T, LayOutTypeEnum layout = LayOutTypeEnum::None,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned128,
          DTemplateType dVTemplateType = DTemplateType::Aligned128, uint8_t KvLayoutType = 0, bool useDn = false,
          bool isDAligned = true, bool hasVTail = false>
class QuantFlashAttnBlockCubeMxfp8 {
public:
    /* ============确定L0A的类型============= */
    struct L0ABuffSel {
        using Type = BuffersPolicyDB<BufferType::L0A>;
    };
    /* ============确定L0B的类型============= */
    template <uint32_t s2BaseSize, uint32_t dBaseSize>
    struct L0BBuffSel {
        using Type = BuffersPolicyDB<BufferType::L0B>;
    };

    /* ============确定L0C的类型============= */
    template <uint32_t mBaseSize, uint32_t s2BaseSize, uint32_t dVBaseSize>
    struct L0CBuffSel {
        using Type = BuffersPolicyDB<BufferType::L0C>;
    };

    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType;
    static constexpr uint32_t l1BaseD = 128;
    static constexpr uint32_t s2SplitSize =
        (dBaseSize == static_cast<uint32_t>(DTemplateType::Aligned256)) ? 128U : 256U;
    static constexpr uint32_t MXFP_GROUP_SIZE = 32U;
    static constexpr uint32_t MXFP_DIVISOR_SIZE = 64U;
    static constexpr uint32_t MXFP_MULTI_BASE_SIZE = 2U;
    // Fixpipe NZ2ND 输出按 32B 对齐对应的元素数
    static constexpr uint32_t FIXPIPE_ALIGN_ELEMENT_CNT = BLOCK_BYTE / sizeof(T);
    // L0C 源 NZ 布局为 16 行分形，Fixpipe srcStride 必须按 16 行对齐
    static constexpr uint32_t L0C_FRACTAL_H = 16;
    static constexpr LayOutTypeEnum LAYOUT = layout;
    static constexpr bool PAGE_ATTENTION = (KvLayoutType > 0);
    static constexpr bool USE_DN = useDn;
    // VEC2 输出也走 DN：[dV][mBaseSize]（mBaseSize==64，每 AIV 一个 64 行 tile）。
    // dV==256 时 s2SplitSize 降为 128，A=V^T 只有 256x128 fp8=32KB，L0A 双缓冲仍放得下；V-tail 沿用 ND。
    static constexpr bool V2_DN_ENABLE = true;
    static constexpr bool V2_DN = V2_DN_ENABLE && USE_DN && !hasVTail && (mBaseSize == 64U) && (dVBaseSize <= 256U);
    // D256 V2_DN 满形状常量快路（Mm2/Mm1/Fixpipe/O1/O3/O6）：对 D256 DN 预填充非 V-tail
    // （s2Base=256/s2Split=128/mBase=64）的全部合法 layout/KV 组合实例化：
    //   input_layout ∈ {TND, BSND(LAYOUT_BSH), BNSD}；
    //   kv_cache_layout ∈ {与 input 同布局的非 PA, PA_BBND, PA_BNBD, PA_NZ}。
    // Q/K/V/scale 的 GM 坐标仍由各布局的 offsetCalculator 与通用 copy 算子给出，快路只把拷贝形状与
    // Mm1/Mm2/Fixpipe 描述符折叠为编译期常量，并启用 O1 分环、O3 L0A/L0B 复用与 O6 Q 常驻 L0B。
    // D128/D64/D72（dBaseSize!=256 或形状不符）、V-tail（V2_DN 已含 !hasVTail）、ND 模板与未列入的
    // layout/KV 组合在 if constexpr 处丢弃，不生成额外代码。
    static constexpr bool D256_FAST_SHAPE = V2_DN && (dBaseSize == 256U) && (dVBaseSize == 256U) &&
                                            (mBaseSize == 64U) && (s2BaseSize == 256U) && (s2SplitSize == 128U);
    static constexpr bool D256_FAST_LAYOUT = (LAYOUT == LayOutTypeEnum::LAYOUT_TND) ||
                                             (LAYOUT == LayOutTypeEnum::LAYOUT_BSH) ||
                                             (LAYOUT == LayOutTypeEnum::LAYOUT_BNSD);
    static constexpr bool D256_FAST_KV = (KvLayoutType == KvLayoutType_NO_PA) ||
                                         (KvLayoutType == KvLayoutType_PA_BBND) ||
                                         (KvLayoutType == KvLayoutType_PA_BNBD) || (KvLayoutType == KvLayoutType_PA_NZ);
    static constexpr bool ENABLE_D256_MM2_FAST = D256_FAST_SHAPE && D256_FAST_LAYOUT && D256_FAST_KV;
    // D256 满块 Mm1 + Fixpipe 常量快路：沿用 Mm2 快路的实例化范围（D256 DN 非 V-tail 全部合法 layout/KV）；
    // 仅当满 S2 块（actSingleLoopS2Size==256）且满行块（actMSize==64）时启用，短块/行尾走原通用路径。
    static constexpr bool ENABLE_D256_MM1_FAST = ENABLE_D256_MM2_FAST;
    // O5: Mm2 的 P 只占 L0B 槽位上半区，与 Q 常驻的下半区（0..16896）分离，避免 Mm2 覆盖 Q。
    static constexpr uint32_t MM2_P_L0B_OFFSET = 17408U;
    static_assert((L0B_SIZE * KB_TO_BYTES) / NUM_2 == 32768U && (MM2_P_L0B_OFFSET % 512U) == 0U &&
                      MM2_P_L0B_OFFSET + 64U * 128U + 256U <= 32768U && 64U * 256U + 512U <= MM2_P_L0B_OFFSET,
                  "unexpected D256 L0B layout");
    static constexpr InnerMLayout Q_M_LAYOUT = InnerMLayout::S1_ONLY_LAYOUT;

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

    using MM1_DBUF_T = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    // 有尾窗沿用四个 P 槽，无尾沿用三个；这不是 softmax 状态缓冲的槽数。
    using MM2_ABUF_POLICY_T =
        std::conditional_t<hasVTail, BuffersPolicy4buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>,
                           BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>>;
    using MM2_ABUF_T = Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>;
    using MM2_DBUF_T = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;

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

    using L1KvType = BuffersPolicy4buff<BufferType::L1>;
    using L0AType = typename L0ABuffSel::Type;
    using L0BType = typename L0BBuffSel<s2BaseSize, dBaseSize>::Type;
    using L0CType = typename L0CBuffSel<mBaseSize, s2BaseSize, dVBaseSize>::Type;
    using KeyScaleGmToL1Type = typename KeyScaleGmToL1Sel<KvLayoutType>::Type;
    using ValueScaleGmToL1Type = typename ValueScaleGmToL1Sel<KvLayoutType>::Type;

    static constexpr bool IS_TND_LAYOUT =
        (LAYOUT == LayOutTypeEnum::LAYOUT_TND || LAYOUT == LayOutTypeEnum::LAYOUT_NTD);
    static constexpr bool Q_NEEDS_WZH = (GmLayoutParams<Q_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_TND);
    static constexpr bool KV_NEEDS_WZH = (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_TND);

    static constexpr ActualSeqLensMode Q_PARSER_MODE = GetQActSeqMode<LAYOUT>();
    static constexpr ActualSeqLensMode KV_PARSER_MODE = GetKvActSeqMode<LAYOUT, PAGE_ATTENTION>();

    using QSeqParserType = typename std::conditional<IS_TND_LAYOUT, ActualSeqLensParser<Q_PARSER_MODE, int32_t, true>,
                                                     ActualSeqLensParser<Q_PARSER_MODE, int32_t>>::type;

    using KvSeqParserType = typename std::conditional<(!PAGE_ATTENTION && IS_TND_LAYOUT),
                                                      ActualSeqLensParser<KV_PARSER_MODE, int32_t, true>,
                                                      ActualSeqLensParser<KV_PARSER_MODE, int32_t>>::type;

    using FaGmTensorQ = FaGmTensor<Q_T, Q_FORMAT, int32_t, Q_NEEDS_WZH>;
    using FaGmTensorKV = FaGmTensor<KV_T, KV_FORMAT, int32_t, KV_NEEDS_WZH>;
    using FaGmTensorQScale = FaGmTensor<SCALE_T, Q_SCALE_FORMAT, int32_t, Q_NEEDS_WZH>;
    using FaGmTensorKScale = FaGmTensor<SCALE_T, K_SCALE_FORMAT, int32_t, KV_NEEDS_WZH>;
    using FaGmTensorVScale = FaGmTensor<SCALE_T, V_SCALE_FORMAT, int32_t, KV_NEEDS_WZH>;

    static constexpr bool HAS_V_TAIL = hasVTail;
    using ConstInfoX = std::conditional_t<HAS_V_TAIL, ConstInfoVTail_t, ConstInfo_t>;
    using RunInfoX = std::conditional_t<HAS_V_TAIL, RunInfoVTailX, ::RunInfoX>;
    TPipe* tPipe_ = nullptr;
    /* =====================GM变量(with layout)==================== */
    FaGmTensorQ queryGm_;
    FaGmTensorKV keyGm_;
    FaGmTensorKV valueGm_;
    FaGmTensorQScale queryScaleGm_;
    FaGmTensorKScale keyScaleGm_;
    FaGmTensorVScale valueScaleGm_;
    GlobalTensor<int32_t> blockTableGm_;

    using FaGmTensorVTail = FaGmTensor<bfloat16_t, KV_FORMAT, int32_t, KV_NEEDS_WZH>;
    std::conditional_t<hasVTail, FaGmTensorVTail, int8_t> vTailGm_;
    std::conditional_t<hasVTail, GlobalTensor<int32_t>, int8_t> vTailBttGm_;
    std::conditional_t<hasVTail, CopyKvGmToL1<bfloat16_t, KV_FORMAT>, int8_t> copyVTailGmToL1_;

    QSeqParserType* qSeqParserPtr_ = nullptr;
    KvSeqParserType* kvSeqParserPtr_ = nullptr;

    CopyQueryGmToL1<Q_T, Q_FORMAT, L1Format::NZ, Q_M_LAYOUT> copyQueryGmToL1_;
    CopyKvGmToL1<KV_T, KV_FORMAT> copyKvGmToL1_;
    CopyQueryScaleGmToL1<SCALE_T, Q_SCALE_FORMAT, L1Format::NZ, Q_M_LAYOUT> copyQueryScaleGmToL1_;
    KeyScaleGmToL1Type copyKeyScaleGmToL1_;
    ValueScaleGmToL1Type copyValueScaleGmToL1_;

    /* =====================LocalBuffer变量====================*/
    BufferManager<BufferType::L1>* l1BufferManagerPtr_;
    BufferManager<BufferType::L0A> l0aBufferManager_;
    BufferManager<BufferType::L0B> l0bBufferManager_;
    BufferManager<BufferType::L0C> l0cBufferManager_;

    BuffersPolicyDB<BufferType::L1> l1QBuffers_;
    L1KvType l1KVBuffers_;

    // 128 行调度单位拆成两个 64 行计算 tile：Q/K/V 各留两份 L1 槽，tile1 复用 tile0 的数据。
    // PAIRED_SLOT_NUM: Q 对应两个 64 行计算 tile；K/V 对应 S2 基本块拆分后的两个半块，二者槽数一致。
    static constexpr uint32_t PAIRED_SLOT_NUM = 2U;
    Buffer<BufferType::L1> pairedQ_[PAIRED_SLOT_NUM];
    Buffer<BufferType::L1> pairedK_[PAIRED_SLOT_NUM];
    Buffer<BufferType::L1> pairedV_[PAIRED_SLOT_NUM];

    L0AType mmL0ABuffers_;
    L0BType mmL0BBuffers_;
    // O6: L0B 低半区常驻的 Q 是否仍然有效。满块 Mm2 的 P 写在 +17408 不破坏 Q；
    // 但短 S2（对角/行尾裁剪）走的通用 MatmulFullMX、尾窗 MatmulFull 和通用 Mm1 都会在槽基址写 L0B，
    // 会覆盖低半区 Q，必须清掉有效标记，使同一 Q 行块内后续满块 Mm1 重新从 L1 装载 Q。
    bool qL0BResident_ = false;
    L0CType mmL0CBuffers_;
    // D256 满形状快路：原 mmL0CBuffers_（2x64KB，地址 0..128KB）专供 Mm2；
    // 另在 L0C 高 128KB 申请 Mm1 专用 4x32KB 环，使 Mm1 四条 MMAD 不再被 Fixpipe/Mm2 槽位反压串行。
    BuffersPolicy4buff<BufferType::L0C> mm1L0CBuffers_;

    __gm__ uint8_t* keyPtr_ = nullptr;
    __gm__ uint8_t* valuePtr_ = nullptr;

    const ConstInfoX& constInfo_;

    /*============================================================================== */
    __aicore__ inline QuantFlashAttnBlockCubeMxfp8(ConstInfoX& constInfo)
        : constInfo_(constInfo){};

    __aicore__ inline void InitCubeBlock(TPipe* pipe, BufferManager<BufferType::L1>* l1BuffMgr, __gm__ uint8_t* query,
                                         __gm__ uint8_t* key, __gm__ uint8_t* value, __gm__ uint8_t* blockTable,
                                         __gm__ uint8_t* dequantScaleQuery, __gm__ uint8_t* dequantScaleKey,
                                         __gm__ uint8_t* dequantScaleValue, QSeqParserType& qParser,
                                         KvSeqParserType& kvParser)
    {
        tPipe_ = pipe;
        l1BufferManagerPtr_ = l1BuffMgr;
        this->qSeqParserPtr_ = &qParser;
        this->kvSeqParserPtr_ = &kvParser;
        InitCubeInput(query, key, value, blockTable, dequantScaleQuery, dequantScaleKey, dequantScaleValue);
    }

    __aicore__ inline void InitBuffers()
    {
        constexpr uint32_t s2BaseSizeCur = s2BaseSize >> 1;
        constexpr uint32_t mm1QSize = mBaseSize * dBaseSize * sizeof(INPUT_T);
        constexpr uint32_t mm1QScaleSize = mBaseSize * dBaseSize / MXFP_GROUP_SIZE * sizeof(SCALE_T);
        constexpr uint32_t mmKVSize = dBaseSize * s2BaseSizeCur * sizeof(INPUT_T);
        constexpr uint32_t mmKVScaleSize = s2BaseSizeCur * dBaseSize / MXFP_GROUP_SIZE * sizeof(SCALE_T);

        constexpr uint32_t mxBytes = mmKVSize + mmKVScaleSize;
        constexpr uint32_t tailBytes = hasVTail ? QFA_VTAIL_SIZE * dVBaseSize * sizeof(bfloat16_t) : 0U;
        for (uint32_t i = 0; i < PAIRED_SLOT_NUM; ++i) {
            pairedQ_[i] =
                l1BufferManagerPtr_->template AllocBuffer<SyncType::INNER_CORE_SYNC>(mm1QSize + mm1QScaleSize);
            pairedK_[i] =
                l1BufferManagerPtr_->template AllocBuffer<SyncType::INNER_CORE_SYNC>(mmKVSize + mmKVScaleSize);
            // 尾 V 预留 64 行 BF16（每元素 2 字节），与原 MX 数据及 scale 槽取较大容量。
            pairedV_[i] = l1BufferManagerPtr_->template AllocBuffer<SyncType::INNER_CORE_SYNC>(
                tailBytes > mxBytes ? tailBytes : mxBytes);
            pairedQ_[i].Init();
            pairedK_[i].Init();
            pairedV_[i].Init();
        }

        // L0A/L0B/L0C 总容量取平台常量（单位 KB）；MM 使用乒乓双缓冲，每个槽位取总容量的一半。
        l0aBufferManager_.Init(tPipe_, L0A_SIZE * KB_TO_BYTES);
        l0bBufferManager_.Init(tPipe_, L0B_SIZE * KB_TO_BYTES);
        l0cBufferManager_.Init(tPipe_, L0C_SIZE * KB_TO_BYTES);
        mmL0ABuffers_.Init(l0aBufferManager_, (L0A_SIZE * KB_TO_BYTES) / NUM_2);
        mmL0BBuffers_.Init(l0bBufferManager_, (L0B_SIZE * KB_TO_BYTES) / NUM_2);

        if constexpr (mBaseSize * s2BaseSize * FLOAT_BYTES <= (L0C_SIZE * KB_TO_BYTES) / NUM_4 &&
                      mBaseSize * dVBaseSize * FLOAT_BYTES <= (L0C_SIZE * KB_TO_BYTES) / NUM_4) {
            mmL0CBuffers_.Init(l0cBufferManager_, (L0C_SIZE / NUM_4) * KB_TO_BYTES);
        } else {
            mmL0CBuffers_.Init(l0cBufferManager_, (L0C_SIZE / NUM_2) * KB_TO_BYTES);
        }
        if constexpr (ENABLE_D256_MM2_FAST) {
            constexpr uint32_t mm1L0CSize = mBaseSize * s2SplitSize * FLOAT_BYTES; // 64*128*4 = 32768
            constexpr uint32_t mm2L0CSize = (L0C_SIZE / NUM_4) * KB_TO_BYTES;      // 64KB slots (2 slots)
            static_assert(L0C_SIZE == 256U && mm1L0CSize == 32768U && mm2L0CSize == 65536U,
                          "unexpected D256 split L0C layout");
            static_assert(NUM_2 * mm2L0CSize + NUM_4 * mm1L0CSize == L0C_SIZE * KB_TO_BYTES,
                          "D256 split L0C rings must exactly fill L0C");
            mm1L0CBuffers_.Init(l0cBufferManager_, mm1L0CSize);
        }
    }

    __aicore__ inline Buffer<BufferType::L0C>& GetMm1L0CBuffer()
    {
        if constexpr (ENABLE_D256_MM2_FAST) {
            return mm1L0CBuffers_.Get();
        } else {
            return mmL0CBuffers_.Get();
        }
    }

    __aicore__ inline void InitCubeInput(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                         __gm__ uint8_t* blockTable, __gm__ uint8_t* dequantScaleQuery,
                                         __gm__ uint8_t* dequantScaleKey, __gm__ uint8_t* dequantScaleValue)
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
        // V 系数的物理序列轴按 64 元素量化组向上取整，不能用有效长度或向下截断的组数作批次跨度。
        InitVScaleBuffer(constInfo_.bSize, (constInfo_.s2Size + MXFP_DIVISOR_SIZE - 1U) / MXFP_DIVISOR_SIZE,
                         constInfo_.n2Size, constInfo_.blockSize / MXFP_DIVISOR_SIZE,
                         constInfo_.dSizeV * MXFP_MULTI_BASE_SIZE, valueScaleGm_, dequantScaleValue);
    }

    __aicore__ inline void InitVTailBuffer(__gm__ uint8_t* vTail, __gm__ uint8_t* blockTableTail)
    {
        if (vTail == nullptr) {
            return;
        }
        this->vTailGm_.gmTensor.SetGlobalBuffer((__gm__ bfloat16_t*)vTail);
        if constexpr (PAGE_ATTENTION) {
            // v_tail 与主 KV 同布局，通过 block_table_tail 寻址；尾窗不足 64，位于单个逻辑页内（blockIdxInBatch=0）。
            this->vTailBttGm_.SetGlobalBuffer((__gm__ int32_t*)blockTableTail);
            if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_NZ) {
                // dSizeV/nzD0 整除：主机侧 vtailDimOk 已保证 PA_NZ 下 D%16==0（拒绝 D=72），此处无余数。
                // 32 是一个存储块的字节数；BF16 每元素 2 字节，因此 NZ 内层每组为 16 个元素。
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
        // 非 PA（如 TND）不支持 v_tail，已在校验入口拒绝，无需初始化。
    }

    __aicore__ inline void InitQBuffer(uint32_t batchSize, uint32_t n2Size, uint32_t gSize, uint32_t qSeqSize,
                                       uint32_t headDim, FaGmTensorQ& qGmTensor, __gm__ uint8_t* gm)
    {
        qGmTensor.gmTensor.SetGlobalBuffer((__gm__ Q_T*)gm);
        if constexpr (Q_NEEDS_WZH) {
            qGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, *this->qSeqParserPtr_);
        } else {
            qGmTensor.offsetCalculator.Init(batchSize, n2Size, gSize, qSeqSize, headDim, *this->qSeqParserPtr_);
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
            kvGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim);
            kvGmTensor.offsetCalculator.Init(*this->kvSeqParserPtr_);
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
            kScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim);
            kScaleGmTensor.offsetCalculator.Init(*this->kvSeqParserPtr_);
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
            vScaleGmTensor.offsetCalculator.Init(batchSize, n2Size, kvSeqSize, headDim);
            vScaleGmTensor.offsetCalculator.Init(*this->kvSeqParserPtr_);
        }
    }

    __aicore__ inline void AllocEventID()
    {
        // InitBuffers阶段已完成eventId申请和SetFlag，这里为空实现
    }

    __aicore__ inline void FreeEventID()
    {
        for (uint32_t i = 0; i < PAIRED_SLOT_NUM; ++i) {
            pairedQ_[i].UnInit();
            pairedK_[i].UnInit();
            pairedV_[i].UnInit();
        }
        mmL0ABuffers_.Uninit(l0aBufferManager_);
        mmL0BBuffers_.Uninit(l0bBufferManager_);
        mmL0CBuffers_.Uninit(l0cBufferManager_);
        if constexpr (ENABLE_D256_MM2_FAST) {
            mm1L0CBuffers_.Uninit(l0cBufferManager_);
        }
    }

    // copy query with full s1g
    __aicore__ inline void CopyQuerySlice(const LocalTensor<Q_T>& dstTensor, uint32_t dOffset, uint32_t dRealSize,
                                          RunInfoX& runInfo)
    {
        constexpr uint32_t blockNumDtype = 32 / sizeof(Q_T);
        uint32_t nopeDealSize = dRealSize;
        uint32_t dstStride = (runInfo.actMSize + 31) >> 5 << 5;
        FaL1Tensor<Q_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};

        // DN分支下realGSize=1，gS1Idx即s1Idx，gIdx恒为0
        GmCoordS1Only gmCoord{.bIdx = runInfo.bIdx,
                              .n2Idx = runInfo.realN2Idx,
                              .gIdx = 0,
                              .s1Idx = runInfo.gS1Idx,
                              .dIdx = dOffset,
                              .s1DealSize = runInfo.actMSize,
                              .dDealSize = nopeDealSize};
        copyQueryGmToL1_(l1Tensor, queryGm_, gmCoord);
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

        // DN分支下realGSize=1，gS1Idx即s1Idx，gIdx恒为0
        GmCoordS1Only gmCoord{.bIdx = runInfo.bIdx,
                              .n2Idx = runInfo.realN2Idx,
                              .gIdx = 0,
                              .s1Idx = runInfo.gS1Idx,
                              .dIdx = dOffset,
                              .s1DealSize = runInfo.actMSize,
                              .dDealSize = dRealSize};
        copyQueryScaleGmToL1_(l1Tensor, queryScaleGm_, gmCoord);
    }

    __aicore__ inline void CopyQueryScaleTile(const LocalTensor<SCALE_T>& dstTensor, RunInfoX& runInfo)
    {
        CopyQueryScaleSlice(dstTensor, 0, dBaseSize / MXFP_GROUP_SIZE, runInfo);
    }

    // copy key with full s2
    __aicore__ inline void CopyKeySlice(const LocalTensor<KV_T>& dstTensor, uint32_t s2Offset, uint32_t s2RealSize,
                                        uint32_t dOffset, uint32_t dRealSize, RunInfoX& runInfo)
    {
        constexpr uint32_t blockNumDtype = 32 / sizeof(KV_T);
        uint32_t dstStride = (s2RealSize + 31) >> 5 << 5;

        uint32_t nopeDealSize = dRealSize;
        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};
        // CopyKey的控制参数
        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = s2Offset,
                          .dIdx = dOffset,
                          .s2DealSize = s2RealSize,
                          .dDealSize = nopeDealSize};
        copyKvGmToL1_(l1Tensor, keyGm_, gmCoord);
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
                                          uint32_t dOffset, uint32_t dRealSize, RunInfoX& runInfo,
                                          bool dnGeometry = false)
    {
        // V 在 L1 的 Nd2Nz 行数决定 K 方向分形步长：
        // ND（V 作 B）按 align64(realK) 拷贝；V2_DN（V 作 A^T）固定按 baseK 拷贝，
        // 与 LoadDataToL0AMx 中按 baseK 计算 srcStride 的转置搬运保持一致。
        uint32_t dstStride = dnGeometry ? s2SplitSize : ((s2RealSize + 63) >> 6 << 6);
        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};

        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = s2Offset,
                          .dIdx = dOffset,
                          .s2DealSize = s2RealSize,
                          .dDealSize = dRealSize};
        copyKvGmToL1_(l1Tensor, valueGm_, gmCoord);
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
        CopyValueScaleSlice(dstTensor, runInfo.s2Idx, runInfo.actSingleLoopS2Size / MXFP_DIVISOR_SIZE, 0,
                            constInfo_.dSizeV * MXFP_MULTI_BASE_SIZE, runInfo);
    }

    // P2 满块快路拷贝入口：task 已保证 actMSize==128（两个 64 行 mTile 均满）、
    // actSingleLoopS2Size==s2BaseSize==256，mTile 与 sub 由调用点常量传入。
    // 仅把坐标展开为常量形状调用现有拷贝算子，数值/布局/描述符语义与通用路径一致。
    __aicore__ inline void CopyQueryTileFull(const LocalTensor<Q_T>& dstTensor, const RunInfoX& task, uint32_t mTile)
    {
        constexpr uint32_t dstStride = mBaseSize; // Align32(actMSize=64)
        FaL1Tensor<Q_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};
        GmCoordS1Only gmCoord{.bIdx = task.bIdx,
                              .n2Idx = task.realN2Idx,
                              .gIdx = 0,
                              .s1Idx = task.gS1Idx + mTile * mBaseSize,
                              .dIdx = 0,
                              .s1DealSize = mBaseSize,
                              .dDealSize = constInfo_.dSize};
        copyQueryGmToL1_(l1Tensor, queryGm_, gmCoord);
    }

    __aicore__ inline void CopyQueryScaleTileFull(const LocalTensor<SCALE_T>& dstTensor, const RunInfoX& task,
                                                  uint32_t mTile)
    {
        constexpr uint32_t dstStride = mBaseSize; // Align32(actMSize=64)
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};
        GmCoordS1Only gmCoord{.bIdx = task.bIdx,
                              .n2Idx = task.realN2Idx,
                              .gIdx = 0,
                              .s1Idx = task.gS1Idx + mTile * mBaseSize,
                              .dIdx = 0,
                              .s1DealSize = mBaseSize,
                              .dDealSize = dBaseSize / MXFP_GROUP_SIZE};
        copyQueryScaleGmToL1_(l1Tensor, queryScaleGm_, gmCoord);
    }

    __aicore__ inline void CopyKeyTileFull(const LocalTensor<KV_T>& dstTensor, const RunInfoX& task, uint32_t subLoop)
    {
        constexpr uint32_t dstStride = s2SplitSize; // Align32(s2RealSize=128)
        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};
        GmKvCoord gmCoord{.bIdx = task.bIdx,
                          .n2Idx = task.n2Idx,
                          .s2Idx = task.s2Idx + subLoop * s2SplitSize,
                          .dIdx = 0,
                          .s2DealSize = s2SplitSize,
                          .dDealSize = constInfo_.dSize};
        copyKvGmToL1_(l1Tensor, keyGm_, gmCoord);
    }

    __aicore__ inline void CopyKeyScaleTileFull(const LocalTensor<SCALE_T>& dstTensor, const RunInfoX& task,
                                                uint32_t subLoop)
    {
        constexpr uint32_t dstStride = s2SplitSize; // Align32(s2RealSize=128)
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};
        GmKvCoord gmCoord{.bIdx = task.bIdx,
                          .n2Idx = task.n2Idx,
                          .s2Idx = task.s2Idx + subLoop * s2SplitSize,
                          .dIdx = 0,
                          .s2DealSize = s2SplitSize,
                          .dDealSize = dBaseSize / MXFP_GROUP_SIZE};
        copyKeyScaleGmToL1_(l1Tensor, keyScaleGm_, gmCoord);
    }

    __aicore__ inline void CopyValueSliceFull(const LocalTensor<KV_T>& dstTensor, const RunInfoX& task, uint32_t k)
    {
        constexpr uint32_t dstStride = s2SplitSize; // V2_DN: dnGeometry=true 固定按 baseK
        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};
        GmKvCoord gmCoord{.bIdx = task.bIdx,
                          .n2Idx = task.n2Idx,
                          .s2Idx = task.s2Idx + k * s2SplitSize,
                          .dIdx = 0,
                          .s2DealSize = s2SplitSize,
                          .dDealSize = constInfo_.dSizeV};
        copyKvGmToL1_(l1Tensor, valueGm_, gmCoord);
    }

    __aicore__ inline void CopyValueScaleSliceFull(const LocalTensor<SCALE_T>& dstTensor, const RunInfoX& task,
                                                   uint32_t k)
    {
        constexpr uint32_t kScaleRows = s2SplitSize / MXFP_DIVISOR_SIZE; // 128/64=2
        FaL1Tensor<SCALE_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = kScaleRows};
        GmKvCoord gmCoord{.bIdx = task.bIdx,
                          .n2Idx = task.n2Idx,
                          .s2Idx = (task.s2Idx + k * s2SplitSize) / MXFP_DIVISOR_SIZE,
                          .dIdx = 0,
                          .s2DealSize = kScaleRows,
                          .dDealSize = constInfo_.dSizeV * MXFP_MULTI_BASE_SIZE};
        copyValueScaleGmToL1_(l1Tensor, valueScaleGm_, gmCoord);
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

    __aicore__ inline void IterateBmm1(MM1_DBUF_T& outputBuf, RunInfoX& runInfo, uint32_t subLoop)
    {
        if constexpr (HAS_V_TAIL) {
            if (runInfo.isVtailTask) {
                IterateBmm1NdTail(outputBuf, runInfo, subLoop);
                return;
            }
        }
        IterateBmm1Dn(outputBuf, runInfo, subLoop);
    }

    __aicore__ inline void FixpipeMm1(const LocalTensor<T>& dstTensor, const LocalTensor<T>& l0C, RunInfoX& runInfo,
                                      uint32_t s2RealSize)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        // L0C上的bmm1结果矩阵N方向的size大小, 使能NZ2ND, nSize*sizeof(T) 必须是32B的倍数
        fixpipeParams.nSize =
            (s2RealSize + FIXPIPE_ALIGN_ELEMENT_CNT - 1) / FIXPIPE_ALIGN_ELEMENT_CNT * FIXPIPE_ALIGN_ELEMENT_CNT;
        // 有效数据不足16行，只需输出部分行即可;L0C上的bmm1结果矩阵M方向的size大小必须是偶数
        // 15: 向16对齐，是因为保证在V1阶段，处理的S1方向要满足16行（scale需要满足16*2分形）
        fixpipeParams.mSize = (runInfo.actMSize + 15) >> 4 << 4;
        // L0C上matmul结果相邻连续数据片断间隔（前面一个数据块的头与后面数据块的头的间隔），单位为16 *sizeof(T)
        // 源NZ矩阵中相邻Z排布的起始地址偏移
        fixpipeParams.srcStride = (runInfo.actMSize + L0C_FRACTAL_H - 1) / L0C_FRACTAL_H * L0C_FRACTAL_H;
        fixpipeParams.dstStride = s2SplitSize; // mmResUb上两行之间的间隔，单位：element
        fixpipeParams.dualDstCtl = 0;          // 单目标模式
        fixpipeParams.subBlockId = 0;          // 单目标模式。需要指定的目标UB的编号
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;

        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    __aicore__ inline void FixpipeMm1Dn(const LocalTensor<T>& dstTensor, const LocalTensor<T>& l0C, RunInfoX& runInfo,
                                        uint32_t s2RealSize)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        // L0C上的bmm1结果矩阵N方向的size大小, 使能NZ2ND, nSize*sizeof(T) 必须是32B的倍数
        // 31: 这里比32B下限（float为8元素）更粗地对齐到32，是因为DN路径S1按32补块：Q在L1的rowCount、
        // Q scale偏移、V1读取mm1结果均使用Align32(actMSize)，此处写入宽度必须与之一致。
        fixpipeParams.nSize = (runInfo.actMSize + 31) >> 5 << 5;
        // 有效数据不足16行，只需输出部分行即可;L0C上的bmm1结果矩阵M方向的size大小必须是偶数
        fixpipeParams.mSize =
            (s2RealSize + FIXPIPE_ALIGN_ELEMENT_CNT - 1) / FIXPIPE_ALIGN_ELEMENT_CNT * FIXPIPE_ALIGN_ELEMENT_CNT;
        // L0C上matmul结果相邻连续数据片断间隔（前面一个数据块的头与后面数据块的头的间隔），单位为16 *sizeof(T)
        // 源NZ矩阵中相邻Z排布的起始地址偏移
        fixpipeParams.srcStride = ((uint32_t)fixpipeParams.mSize + L0C_FRACTAL_H - 1) / L0C_FRACTAL_H * L0C_FRACTAL_H;
        fixpipeParams.dstStride = mBaseSize; // mmResUb上两行之间的间隔，单位：element
        fixpipeParams.dualDstCtl = 0;        // 单目标模式
        fixpipeParams.subBlockId = 0;        // 单目标模式。需要指定的目标UB的编号
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;

        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    // D256 满块（actMSize=64、s2RealSize=128）的 FixpipeMm1Dn 常量版：四个对齐参数均为编译期常量。
    __aicore__ inline void FixpipeMm1DnFull(const LocalTensor<T>& dstTensor, const LocalTensor<T>& l0C)
    {
        constexpr uint32_t fullActMSize = mBaseSize;                   // 64
        constexpr uint32_t fullS2Size = s2SplitSize;                   // 128
        constexpr uint32_t fullNSize = (fullActMSize + 31U) >> 5 << 5; // Align32(actMSize)=64
        constexpr uint32_t fullMSize = (fullS2Size + FIXPIPE_ALIGN_ELEMENT_CNT - 1U) / FIXPIPE_ALIGN_ELEMENT_CNT *
                                       FIXPIPE_ALIGN_ELEMENT_CNT; // Align8(s2RealSize)=128
        constexpr uint32_t fullSrcStride =
            (fullMSize + L0C_FRACTAL_H - 1U) / L0C_FRACTAL_H * L0C_FRACTAL_H; // Align16(mSize)=128
        static_assert(
            fullNSize == 64U && fullMSize == 128U && fullSrcStride == 128U && mBaseSize == 64U && s2SplitSize == 128U,
            "unexpected D256 Mm1 full-shape fixpipe constants");
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.nSize = fullNSize;
        fixpipeParams.mSize = fullMSize;
        fixpipeParams.srcStride = fullSrcStride;
        fixpipeParams.dstStride = mBaseSize; // 64
        fixpipeParams.dualDstCtl = 0;        // 单目标模式
        fixpipeParams.subBlockId = 0;        // 单目标模式。需要指定的目标UB的编号
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    // D256 满块 Mm1 的常量版 MX matmul：形状与左右转置标志均为编译期常量，直接生成 LoadData 描述符与 Mmad 参数。
    // 对应 MatmulFullMX<Q_T, KV_T, T, s2BaseSize>>1=128, mBaseSize=64, dBaseSize=256, MK, KN, ...>，
    // 且 MakeMMParam(s2CalcSize=128, actMSize=64, dBaseSize=256, false, true)（cmatrixInitVal/isOutKFisrt 均为 true）。
    // 第一操作数 A=K（mm1A，L1->L0A，不转置），第二操作数 B=Q（mm1B，isRightTranspose=true => LoadData 不转置）。
    // L0A/L0B 的 Get/Wait/Set 顺序与 MatmulFullMX 一致（只在 L0A 上发 M_MTE1/MTE1_M 事件）。
    // O3: LoadK/LoadQ 允许同一 task 内第二个 mTile 复用 L0A 上的 K（sub0/sub1 各驻留一槽），
    // 第二个 sub 复用 L0B 上的 Q（每个 mTile 一个 L0B 槽）。事件 Wait/Set 与轮转 Get 次数保持不变。
    template <bool LoadK = true, bool LoadQ = true>
    __aicore__ inline void MatmulMm1DnFixed(const LocalTensor<KV_T>& kL1Tensor,
                                            const LocalTensor<SCALE_T>& kScaleL1Tensor,
                                            const LocalTensor<Q_T>& qL1Tensor,
                                            const LocalTensor<SCALE_T>& qScaleL1Tensor, const LocalTensor<T>& cL0Tensor,
                                            Buffer<BufferType::L0B>& l0bBuffer, bool loadQ = true)
    {
        static_assert(IsSameType<KV_T, fp8_e4m3fn_t>::value && IsSameType<Q_T, fp8_e4m3fn_t>::value &&
                          IsSameType<T, float>::value && IsSameType<SCALE_T, fp8_e8m0_t>::value,
                      "D256 Mm1 fast path expects fp8_e4m3fn x fp8_e4m3fn -> fp32 with e8m0 scales");
        constexpr uint32_t singleM = s2BaseSize >> 1; // 128 (满块 s2CalcSize=s2SplitSize)
        constexpr uint32_t singleN = mBaseSize;       // 64
        constexpr uint32_t singleK = dBaseSize;       // 256
        static_assert(singleM == 128U && singleN == 64U && singleK == 256U, "unexpected D256 Mm1 shape");

        // ---- L1 -> L0A（K，左操作数不转置）----
        auto l0aBuffer = mmL0ABuffers_.Get();
        l0aBuffer.template Wait<HardEvent::M_MTE1>();
        // 重新用编译期 TPosition 构造同地址/同大小的 L0A 视图：Buffer 对象保存在栈上，直接复用其
        // LocalTensor 时位置字段需运行时装载，会让 LoadData 生成 L0A/L0B 双分支；显式 A2 后该分支可折叠。
        LocalTensor<mx_fp8_e4m3_t> l0aRawTensor = l0aBuffer.template GetTensor<mx_fp8_e4m3_t>();
        LocalTensor<mx_fp8_e4m3_t> L0ATensor(TPosition::A2, static_cast<uint32_t>(l0aRawTensor.GetPhyAddr()),
                                             l0aRawTensor.GetSize());
        if constexpr (LoadK) {
            LoadData2DParamsV2 loadData2DParamsA;
            loadData2DParamsA.mStartPosition = 0;
            loadData2DParamsA.kStartPosition = 0;
            loadData2DParamsA.ifTranspose = false;
            loadData2DParamsA.mStep = ((singleM + 15U) >> 4 << 4) >> 4;     // 8
            loadData2DParamsA.kStep = (singleK + 31U) >> 5;                 // GetBlockNum<fp8>(singleK)=8
            loadData2DParamsA.srcStride = ((singleM + 31U) >> 5 << 5) >> 4; // 8（左操作数不转置）
            loadData2DParamsA.dstStride = loadData2DParamsA.mStep;          // 8
            LoadData2DMxParams loadData2DMxParamsA;
            loadData2DMxParamsA.xStartPosition = 0;
            loadData2DMxParamsA.yStartPosition = 0;
            loadData2DMxParamsA.xStep = ((singleM + 15U) >> 4 << 4) >> 4; // 8
            loadData2DMxParamsA.yStep = (singleK + 63U) >> 5 >> 1;        // 4
            loadData2DMxParamsA.srcStride = (singleK + 63U) >> 5 >> 1;    // singleK==baseK=256 -> 4
            loadData2DMxParamsA.dstStride = loadData2DMxParamsA.yStep;    // 4
            LoadData(L0ATensor, kL1Tensor[0], kScaleL1Tensor, loadData2DParamsA, loadData2DMxParamsA);
        }

        // ---- L1 -> L0B（Q，右操作数 isRightTranspose=true => LoadData ifTranspose=false）----
        LocalTensor<mx_fp8_e4m3_t> l0bRawTensor = l0bBuffer.template GetTensor<mx_fp8_e4m3_t>();
        LocalTensor<mx_fp8_e4m3_t> L0BTensor(TPosition::B2, static_cast<uint32_t>(l0bRawTensor.GetPhyAddr()),
                                             l0bRawTensor.GetSize());
        if constexpr (LoadQ) {
            if (loadQ) {
                LoadData2DParamsV2 loadData2DParamsB;
                loadData2DParamsB.mStartPosition = 0;
                loadData2DParamsB.kStartPosition = 0;
                loadData2DParamsB.ifTranspose = false;
                loadData2DParamsB.mStep = ((singleN + 15U) >> 4 << 4) >> 4;     // 4
                loadData2DParamsB.kStep = (singleK + 31U) >> 5;                 // 8
                loadData2DParamsB.srcStride = ((singleN + 31U) >> 5 << 5) >> 4; // 4
                loadData2DParamsB.dstStride = loadData2DParamsB.mStep;          // 4
                LoadData2DMxParams loadData2DMxParamsB;
                loadData2DMxParamsB.xStartPosition = 0;
                loadData2DMxParamsB.yStartPosition = 0;
                loadData2DMxParamsB.xStep = ((singleN + 15U) >> 4 << 4) >> 4; // 4
                loadData2DMxParamsB.yStep = (singleK + 63U) >> 5 >> 1;        // 4
                loadData2DMxParamsB.srcStride = (singleK + 63U) >> 5 >> 1;    // 4
                loadData2DMxParamsB.dstStride = loadData2DMxParamsB.yStep;    // 4
                LoadData(L0BTensor, qL1Tensor[0], qScaleL1Tensor, loadData2DParamsB, loadData2DMxParamsB);
            }
        }

        l0aBuffer.template Set<HardEvent::MTE1_M>();
        l0aBuffer.template Wait<HardEvent::MTE1_M>();

        MmadParams mmadParams;
        mmadParams.m = singleM;           // 128
        mmadParams.n = singleN;           // 64
        mmadParams.k = singleK;           // 256
        mmadParams.cmatrixInitVal = true; // Mm1 每次调用均清零累加器
        mmadParams.cmatrixSource = false;
        mmadParams.unitFlag = 0;
        Mmad(cL0Tensor, L0ATensor, L0BTensor, mmadParams);
        l0aBuffer.template Set<HardEvent::M_MTE1>();
    }

    /* 针对S1Base=128, S2Base = 256, D = 128场景, L1全载/L0全载, K * Q^T, Q矩阵驻留. GS1>80, S=S1*S2 */
    __aicore__ inline void IterateBmm1Dn(MM1_DBUF_T& outputBuf, RunInfoX& runInfo, uint32_t subLoop)
    {
        if constexpr (ENABLE_D256_MM1_FAST) {
            qL0BResident_ = false;
        }
        uint32_t s2CalcSize = s2SplitSize;
        if (unlikely(runInfo.actSingleLoopS2Size < s2BaseSize)) { // unlikely告诉编译器大概率走不到
            if (subLoop == 0) {
                s2CalcSize = AttentionCommon::Min((int32_t)s2SplitSize, (int32_t)runInfo.actSingleLoopS2Size);
            } else {
                s2CalcSize = runInfo.actSingleLoopS2Size - s2SplitSize;
            }
        }
        Buffer<BufferType::L1>& mm1B = pairedQ_[runInfo.mTileIdx];
        uint32_t qScaleOffset = ((runInfo.actMSize + 31) >> 5 << 5) * dBaseSize;
        if (unlikely(runInfo.isFirstS2Loop && subLoop == 0)) {
            mm1B.Wait<HardEvent::MTE1_MTE2>(); // B矩阵常驻，两次Sub中，只有第一次搬B
            LocalTensor<Q_T> mm1BTensor = mm1B.GetTensor<Q_T>();
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(mm1BTensor, mBaseSize, dBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyQueryTile(mm1BTensor, runInfo);

            LocalTensor<SCALE_T> mm1BScaleTensor = mm1B.GetTensor<SCALE_T>(qScaleOffset);
            CopyQueryScaleTile(mm1BScaleTensor, runInfo);
            mm1B.Set<HardEvent::MTE2_MTE1>();
        } else {
            mm1B.Set<HardEvent::MTE2_MTE1>();
        }

        Buffer<BufferType::L1>& mm1A = pairedK_[subLoop];
        const uint32_t kScaleOffset = ((s2CalcSize + 31U) / 32U * 32U) * dBaseSize;
        if (runInfo.mTileIdx == 0) { // 仅第一个M搬运K
            mm1A.Wait<HardEvent::MTE1_MTE2>();
            LocalTensor<KV_T> mm1ATensor = mm1A.GetTensor<KV_T>();
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(mm1ATensor, s2SplitSize, dBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyKeyTile(mm1ATensor, runInfo, s2CalcSize, subLoop);

            LocalTensor<SCALE_T> mm1AScaleTensor = mm1A.GetTensor<SCALE_T>(kScaleOffset);
            CopyKeyScaleTile(mm1AScaleTensor, runInfo, s2CalcSize, subLoop);
        }
        mm1A.Set<HardEvent::MTE2_MTE1>();
        mm1A.Wait<HardEvent::MTE2_MTE1>();
        mm1B.Wait<HardEvent::MTE2_MTE1>();

        Buffer<BufferType::L0C> mm1ResL0C = GetMm1L0CBuffer();
        mm1ResL0C.Wait<HardEvent::FIX_M>();
        if constexpr (ENABLE_D256_MM1_FAST) {
            if (likely(runInfo.actSingleLoopS2Size == s2BaseSize && runInfo.actMSize == mBaseSize)) {
                // 满 S2 块（actSingleLoopS2Size=256 => s2CalcSize=s2SplitSize=128）且满行块（actMSize=64）：
                // Q/K scale 槽偏移、Mm1 描述符与 Fixpipe 参数全部按模板常量折叠，事件顺序与通用路径逐项一致。
                constexpr uint32_t kFullScaleOffset = ((s2SplitSize + 31U) / 32U * 32U) * dBaseSize; // 32768
                constexpr uint32_t qFullScaleOffset = ((mBaseSize + 31U) >> 5 << 5) * dBaseSize;     // 16384
                static_assert(kFullScaleOffset == 32768U && qFullScaleOffset == 16384U,
                              "unexpected D256 Mm1 full-shape scale offsets");
                MatmulMm1DnFixed<true, true>(mm1A.GetTensor<KV_T>(), mm1A.GetTensor<SCALE_T>(kFullScaleOffset),
                                             mm1B.GetTensor<Q_T>(), mm1B.GetTensor<SCALE_T>(qFullScaleOffset),
                                             mm1ResL0C.GetTensor<T>(), mmL0BBuffers_.Get());
                // 满块 actSingleLoopS2Size(256) > s2SplitSize(128)，Q 槽只在最后 S2 轮的 subLoop1 释放；
                // 两个 M child 都读完后才释放 K，与通用尾段条件逐项一致。
                if (unlikely(runInfo.isLastS2Loop && (subLoop % 2 == 1))) {
                    mm1B.Set<HardEvent::MTE1_MTE2>();
                }
                if (runInfo.isLastMTile) {
                    mm1A.Set<HardEvent::MTE1_MTE2>();
                }
                mm1ResL0C.Set<HardEvent::M_FIX>();
                mm1ResL0C.Wait<HardEvent::M_FIX>();
                outputBuf.WaitCrossCore();
                FixpipeMm1DnFull(outputBuf.template GetTensor<T>(), mm1ResL0C.GetTensor<T>());
                mm1ResL0C.Set<HardEvent::FIX_M>();
                outputBuf.SetCrossCore();
                return;
            }
        }
        MMParam param = MakeMMParam((uint32_t)s2CalcSize, (uint32_t)runInfo.actMSize, dBaseSize, false, true);
        MatmulFullMX<Q_T, KV_T, T, (s2BaseSize >> 1), mBaseSize, dBaseSize, ABLayout::MK, ABLayout::KN, L0AType,
                     L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
            mm1A.GetTensor<INPUT_T>(), mm1B.GetTensor<INPUT_T>(), mmL0ABuffers_, mmL0BBuffers_,
            mm1ResL0C.GetTensor<T>(), param, mm1A.GetTensor<SCALE_T>(kScaleOffset),
            mm1B.GetTensor<SCALE_T>(qScaleOffset));

        // 此处对 2 取模标识内部 S2 两半中的后一半（余数为 1）
        if (unlikely(IsLastDnTask(runInfo) && (((runInfo.actSingleLoopS2Size > s2SplitSize) && (subLoop % 2 == 1)) ||
                                               (runInfo.actSingleLoopS2Size <= s2SplitSize)))) {
            mm1B.Set<HardEvent::MTE1_MTE2>();
        }
        if (runInfo.isLastMTile) {
            mm1A.Set<HardEvent::MTE1_MTE2>();
        } // 两个 M child 都读完后才释放 K
        mm1ResL0C.Set<HardEvent::M_FIX>();  // 通知
        mm1ResL0C.Wait<HardEvent::M_FIX>(); // 等待L0C

        outputBuf.WaitCrossCore();

        FixpipeMm1Dn(outputBuf.template GetTensor<T>(), mm1ResL0C.GetTensor<T>(), runInfo, s2CalcSize);

        mm1ResL0C.Set<HardEvent::FIX_M>();
        outputBuf.SetCrossCore();
    }

    // P2: D256 满块 Mm1 专用快路，按 (mTile, subLoop) 模板展开。
    // task 已保证 actMSize==128（每个 mTile 均为 64 行满块）、actSingleLoopS2Size==s2BaseSize==256，
    // 因此 s2CalcSize=s2SplitSize=128、qScaleOffset=16384、kScaleOffset=32768 均为编译期常量；
    // 所有 SET/WAIT_FLAG 与 Wait/SetCrossCore 的顺序与 IterateBmm1Dn 快路逐项一致。
    template <uint32_t MTile, uint32_t Sub>
    __aicore__ inline void IterateBmm1DnFull(MM1_DBUF_T& outputBuf, const RunInfoX& task)
    {
        static_assert(ENABLE_D256_MM1_FAST && MTile < PAIRED_SLOT_NUM && Sub < 2U,
                      "D256 Mm1 full fast path only supports tile/sub 0..1");
        static_assert(mBaseSize == 64U && s2BaseSize == 256U && s2SplitSize == 128U && dBaseSize == 256U,
                      "unexpected D256 Mm1 full shape");
        constexpr uint32_t qScaleOffset = ((mBaseSize + 31U) >> 5 << 5) * dBaseSize;     // 16384
        constexpr uint32_t kScaleOffset = ((s2SplitSize + 31U) / 32U * 32U) * dBaseSize; // 32768
        static_assert(qScaleOffset == 16384U && kScaleOffset == 32768U, "unexpected D256 Mm1 scale offsets");

        Buffer<BufferType::L1>& mm1B = pairedQ_[MTile];
        if constexpr (Sub == 0U) {
            if (task.isFirstS2Loop) {
                mm1B.Wait<HardEvent::MTE1_MTE2>(); // B 矩阵常驻，两次 Sub 中只有第一次搬 B
                LocalTensor<Q_T> mm1BTensor = mm1B.GetTensor<Q_T>();
                if constexpr (!isDAligned) {
                    InitValueL1BufferNAxis(mm1BTensor, mBaseSize, dBaseSize);
                    AscendC::PipeBarrier<PIPE_MTE2>();
                }
                CopyQueryTileFull(mm1BTensor, task, MTile);
                LocalTensor<SCALE_T> mm1BScaleTensor = mm1B.GetTensor<SCALE_T>(qScaleOffset);
                CopyQueryScaleTileFull(mm1BScaleTensor, task, MTile);
                mm1B.Set<HardEvent::MTE2_MTE1>();
            } else {
                mm1B.Set<HardEvent::MTE2_MTE1>();
            }
        } else {
            mm1B.Set<HardEvent::MTE2_MTE1>();
        }

        Buffer<BufferType::L1>& mm1A = pairedK_[Sub];
        if constexpr (MTile == 0U) { // 仅第一个 M 搬运 K
            mm1A.Wait<HardEvent::MTE1_MTE2>();
            LocalTensor<KV_T> mm1ATensor = mm1A.GetTensor<KV_T>();
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(mm1ATensor, s2SplitSize, dBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyKeyTileFull(mm1ATensor, task, Sub);
            LocalTensor<SCALE_T> mm1AScaleTensor = mm1A.GetTensor<SCALE_T>(kScaleOffset);
            CopyKeyScaleTileFull(mm1AScaleTensor, task, Sub);
        }
        mm1A.Set<HardEvent::MTE2_MTE1>();
        mm1A.Wait<HardEvent::MTE2_MTE1>();
        mm1B.Wait<HardEvent::MTE2_MTE1>();

        Buffer<BufferType::L0C> mm1ResL0C = GetMm1L0CBuffer();
        mm1ResL0C.Wait<HardEvent::FIX_M>();
        // O3 复用：同一 task 内 K 按 Sub 常驻 L0A（两个槽），Q 按 MTile 驻留 L0B；
        // MTile==1 跳过 K 重装，Sub==1 跳过 Q 重装；事件时序与 Get 轮转不变。
        Buffer<BufferType::L0B>* mm1L0BPtr = nullptr;
        if constexpr (Sub == 0U) {
            mm1L0BPtr = &mmL0BBuffers_.Get();
        } else {
            mm1L0BPtr = &mmL0BBuffers_.GetPre();
        }
        // O6: 满块 Mm2 的 P 在 +17408，不碰低半区 Q；任何通用/tail 路径写过槽基址后 qL0BResident_
        // 会被清零。同一 Q 行块内后续 S2 任务仅在 Q 仍有效时跳过重装，否则两个 mTile 都从 L1 重新装载。
        const bool loadQ = (Sub == 0U) && (task.isFirstS2Loop || !qL0BResident_);
        MatmulMm1DnFixed<(MTile == 0U), (Sub == 0U)>(mm1A.GetTensor<KV_T>(), mm1A.GetTensor<SCALE_T>(kScaleOffset),
                                                     mm1B.GetTensor<Q_T>(), mm1B.GetTensor<SCALE_T>(qScaleOffset),
                                                     mm1ResL0C.GetTensor<T>(), *mm1L0BPtr, loadQ);
        if constexpr (MTile == 1U && Sub == 0U) {
            qL0BResident_ = true;
        }
        // 满块 actSingleLoopS2Size(256) > s2SplitSize(128)，Q 槽在最后 S2 轮的 subLoop1 释放；
        // 两个 M child 都读完后（MTile==1）才释放 K，与通用尾段条件逐项一致。
        if constexpr (Sub == 1U) {
            if (task.isLastS2Loop) {
                mm1B.Set<HardEvent::MTE1_MTE2>();
            }
        }
        if constexpr (MTile == 1U) {
            mm1A.Set<HardEvent::MTE1_MTE2>();
        }
        mm1ResL0C.Set<HardEvent::M_FIX>();
        mm1ResL0C.Wait<HardEvent::M_FIX>();
        outputBuf.WaitCrossCore();
        FixpipeMm1DnFull(outputBuf.template GetTensor<T>(), mm1ResL0C.GetTensor<T>());
        mm1ResL0C.Set<HardEvent::FIX_M>();
        outputBuf.SetCrossCore();
    }

    __aicore__ inline bool IsLastDnTask(const RunInfoX& runInfo) const
    {
        return runInfo.isLastS2Loop;
    }

    __aicore__ inline void FixpipeMm1Tail(const LocalTensor<T>& dstTensor, const LocalTensor<T>& l0C, RunInfoX& runInfo,
                                          uint32_t s2RealSize)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> params;
        // 分数列按 8 向上取整（7=8-1，FP32 的 8 元素为 32 字节），M 按 16 行向上取整（15=16-1）。
        // 输出行跨度仍为 64 列，实际有效尾列由 s2RealSize 表示。
        params.nSize = (s2RealSize + 7U) / 8U * 8U;
        params.mSize = (runInfo.actMSize + 15U) / 16U * 16U;
        params.srcStride = params.mSize;
        params.dstStride = QFA_VTAIL_SIZE;
        params.dualDstCtl = 0;
        params.subBlockId = 0;
        params.params.ndNum = 1;
        params.params.srcNdStride = 0;
        params.params.dstNdStride = 0;
        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, params);
    }

    __aicore__ inline void IterateBmm1NdTail(MM1_DBUF_T& outputBuf, RunInfoX& runInfo, uint32_t subLoop)
    {
        if constexpr (ENABLE_D256_MM1_FAST) {
            qL0BResident_ = false;
        }
        uint32_t s2CurSize = runInfo.actSingleLoopS2Size; // 纯尾任务中，该长度等于 kvTailLen。
        Buffer<BufferType::L1> mm1A;
        // Q 数据行数先向上对齐到 32，再接 scale；31=32-1，右移/左移 5 位对应除/乘 32。
        uint32_t qScaleOffset = ((runInfo.actMSize + 31) >> 5 << 5) * dBaseSize;
        if (unlikely(runInfo.isFirstS2Loop && subLoop == 0)) {
            mm1A = pairedQ_[runInfo.mTileIdx];
            mm1A.Wait<HardEvent::MTE1_MTE2>();
            LocalTensor<Q_T> mm1ATensor = mm1A.GetTensor<Q_T>();
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(mm1ATensor, mBaseSize, dBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyQueryTile(mm1ATensor, runInfo);

            LocalTensor<SCALE_T> mm1AScaleTensor = mm1A.GetTensor<SCALE_T>(qScaleOffset);
            CopyQueryScaleTile(mm1AScaleTensor, runInfo);
            mm1A.Set<HardEvent::MTE2_MTE1>();
        } else {
            mm1A = pairedQ_[runInfo.mTileIdx];
            mm1A.Set<HardEvent::MTE2_MTE1>();
        }

        Buffer<BufferType::L1> mm1B = pairedK_[0];
        const uint32_t kScaleOffset = ((s2CurSize + 31U) / 32U * 32U) * dBaseSize;
        if (runInfo.mTileIdx == 0) {
            mm1B.Wait<HardEvent::MTE1_MTE2>();
            LocalTensor<KV_T> mm1BTensor = mm1B.GetTensor<KV_T>();
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(mm1BTensor, s2SplitSize, dBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyKeyTile(mm1BTensor, runInfo, s2CurSize, subLoop);

            // K 数据的尾行数同样按 32 对齐，后面的 scale 偏移以原 FP8 元素（1 字节）计。
            LocalTensor<SCALE_T> mm1BScaleTensor = mm1B.GetTensor<SCALE_T>(kScaleOffset);
            CopyKeyScaleTile(mm1BScaleTensor, runInfo, s2CurSize, subLoop);
        }
        mm1B.Set<HardEvent::MTE2_MTE1>();
        mm1A.Wait<HardEvent::MTE2_MTE1>();
        mm1B.Wait<HardEvent::MTE2_MTE1>();

        Buffer<BufferType::L0C> mm1ResL0C = GetMm1L0CBuffer();
        mm1ResL0C.Wait<HardEvent::FIX_M>();
        MMParam param = MakeMMParam((uint32_t)runInfo.actMSize, (uint32_t)s2CurSize, dBaseSize, false, true);
        // 尾 QK 仍为 MXFP8；64 是模板分数列容量，真正参与本次 QK 的列数为 s2CurSize。
        MatmulFullMX<Q_T, KV_T, T, mBaseSize, QFA_VTAIL_SIZE, dBaseSize, ABLayout::MK, ABLayout::KN, L0AType, L0BType,
                     SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
            mm1A.GetTensor<INPUT_T>(), mm1B.GetTensor<INPUT_T>(), mmL0ABuffers_, mmL0BBuffers_,
            mm1ResL0C.GetTensor<T>(), param, mm1A.GetTensor<SCALE_T>(qScaleOffset),
            mm1B.GetTensor<SCALE_T>(kScaleOffset));

        // 此处对 2 取模标识内部 S2 两半中的后一半（余数为 1），不是 P 缓冲的槽数。
        if (unlikely(IsLastDnTask(runInfo) && (((runInfo.actSingleLoopS2Size > s2SplitSize) && (subLoop % 2 == 1)) ||
                                               (runInfo.actSingleLoopS2Size <= s2SplitSize)))) {
            mm1A.Set<HardEvent::MTE1_MTE2>();
        }
        if (runInfo.isLastMTile) {
            mm1B.Set<HardEvent::MTE1_MTE2>();
        } // 释放 L1B
        mm1ResL0C.Set<HardEvent::M_FIX>();  // 通知
        mm1ResL0C.Wait<HardEvent::M_FIX>(); // 等待L0C

        outputBuf.WaitCrossCore();

        FixpipeMm1Tail(outputBuf.template GetTensor<T>(), mm1ResL0C.GetTensor<T>(), runInfo, s2CurSize);

        mm1ResL0C.Set<HardEvent::FIX_M>();
        outputBuf.SetCrossCore();
    }

    __aicore__ inline void IterateBmm2(MM2_DBUF_T& outputBuf, MM2_ABUF_POLICY_T& inputBuf, RunInfoX& runInfo)
    {
        if constexpr (HAS_V_TAIL) {
            if (runInfo.isVtailTask) {
                IterateBmm2DnTail(outputBuf, inputBuf, runInfo);
                return;
            }
        }
        IterateBmm2Dn(outputBuf, inputBuf, runInfo);
    }

    __aicore__ inline void IterateBmm2Nd(MM2_DBUF_T& outputBuf, MM2_ABUF_POLICY_T& inputBuf, RunInfoX& runInfo)
    {
        if constexpr (ENABLE_D256_MM2_FAST) {
            qL0BResident_ = false;
        }
        MM2_ABUF_T& mm2A = inputBuf.Get();
        mm2A.WaitCrossCore();

        uint32_t pScaleOffset =
            mBaseSize * s2BaseSize; // PScale在L1P的偏移量（单位：元素）; // VScale在mm1B的偏移量（单位：元素）
        LocalTensor<SCALE_T> mm2AScaleFakeTensor = mm2A.GetTensor<SCALE_T>(pScaleOffset);

        Buffer<BufferType::L0C> mm2ResL0C = mmL0CBuffers_.Get();
        mm2ResL0C.Wait<HardEvent::FIX_M>();

        constexpr uint32_t baseK = s2SplitSize;
        uint64_t l1BaseKOffset = baseK * mBaseSize;
        uint64_t l1ScaleOffset = baseK / 32 * runInfo.actMSizeAlign16;
        uint32_t kLoops = (runInfo.actSingleLoopS2Size + baseK - 1) / baseK;
        uint32_t realK = baseK;
        for (uint32_t kIdx = 0; kIdx < kLoops; kIdx++) {
            Buffer<BufferType::L1>& mm2B = l1KVBuffers_.Get();
            if (kIdx == kLoops - 1) {
                realK = runInfo.actSingleLoopS2Size - kIdx * baseK;
            }
            mm2B.Wait<HardEvent::MTE1_MTE2>();
            LocalTensor<KV_T> mm2BTensor = mm2B.GetTensor<KV_T>();
            if (unlikely(runInfo.isLastS2Loop)) {
                InitValueL1BufferNoTrans(mm2BTensor, realK, (uint32_t)constInfo_.dSizeV);
            }
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(mm2BTensor, baseK + baseK / MXFP_GROUP_SIZE, dVBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyValueSlice(mm2BTensor, runInfo.s2Idx + kIdx * baseK, realK, 0, constInfo_.dSizeV, runInfo);
            uint32_t vScaleOffset = (((realK) + 63) >> 6 << 6) * dVBaseSize; // VScale在mm1B的偏移量（单位：元素）
            LocalTensor<SCALE_T> mm2BScaleTensor = mm2B.GetTensor<SCALE_T>(vScaleOffset);
            CopyValueScaleSlice(mm2BScaleTensor, (runInfo.s2Idx + kIdx * baseK) / MXFP_DIVISOR_SIZE,
                                (realK + MXFP_DIVISOR_SIZE - 1) / MXFP_DIVISOR_SIZE, 0, // 按64向上取整
                                constInfo_.dSizeV * MXFP_MULTI_BASE_SIZE, runInfo);
            mm2B.Set<HardEvent::MTE2_MTE1>();

            mm2B.Wait<HardEvent::MTE2_MTE1>();
            MMParam param =
                MakeMMParam((uint32_t)mBaseSize, dVBaseSize, (realK + 63) / MXFP_DIVISOR_SIZE * MXFP_DIVISOR_SIZE,
                            false, false, kIdx == 0, kIdx == 0);
            if constexpr (!USE_DN) {
                param.realM = (uint32_t)runInfo.actMSize;
            }
            MatmulFullMX<INPUT_T, KV_T, T, mBaseSize, dVBaseSize, baseK, ABLayout::MK, ABLayout::KN, L0AType, L0BType,
                         SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                mm2A.GetTensor<INPUT_T>()[kIdx * l1BaseKOffset], mm2BTensor, mmL0ABuffers_, mmL0BBuffers_,
                mm2ResL0C.GetTensor<T>(), param, mm2AScaleFakeTensor[kIdx * l1ScaleOffset], mm2BScaleTensor);
            mm2B.Set<HardEvent::MTE1_MTE2>();
        }
        mm2ResL0C.Set<HardEvent::M_FIX>();
        mm2ResL0C.Wait<HardEvent::M_FIX>();
        outputBuf.WaitCrossCore();
        FixpipeMm2(outputBuf.template GetTensor<T>(), mm2ResL0C.GetTensor<T>(), runInfo); // 数据搬出
        mm2ResL0C.Set<HardEvent::FIX_M>();
        outputBuf.SetCrossCore();
    }

    template <typename DST_TENSOR_T>
    __aicore__ inline void FixpipeMm2(const DST_TENSOR_T& dstTensor, const LocalTensor<T>& l0C, RunInfoX& runInfo)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C→UB;FixpipeParamsM300:L0C→UB
        fixpipeParams.nSize = (constInfo_.dSizeV + 7) >> 3 << 3;

        if constexpr (!USE_DN) {
            fixpipeParams.mSize = (runInfo.actMSize + 15) >> 4 << 4;
            fixpipeParams.srcStride = (runInfo.actMSize + 15) >> 4 << 4;
        } else {
            fixpipeParams.mSize = mBaseSize;
            fixpipeParams.srcStride = (mBaseSize + 15) >> 4 << 4;
        }

        fixpipeParams.dstStride = ((uint32_t)dVTemplateType + 15) >> 4 << 4;
        fixpipeParams.dualDstCtl = 0; // 单目标模式
        fixpipeParams.subBlockId = 0; // 单目标模式。需要指定的目标UB的编号
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        Fixpipe<T, T, BMM2_FIXPIPE_CONFIG>(dstTensor, l0C, fixpipeParams);
    }

    // DN 输出：L0C [dV][mBaseSize] -> UB [dSizeV][mBaseSize]，供 VEC2 以 acc[d*64+m] 直接消费。
    template <typename DST_TENSOR_T>
    __aicore__ inline void FixpipeMm2Dn(const DST_TENSOR_T& dstTensor, const LocalTensor<T>& l0C,
                                        const RunInfoX& runInfo)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.mSize = ((constInfo_.dSizeV + 15) >> 4) << 4;
        fixpipeParams.nSize = mBaseSize;
        // srcStride 是 L0C 中相邻 N 列的间隔，等于 MMAD 实际 M 轴宽度（此处 singleM=dVBaseSize），
        // 不能取 mSize（dSizeV 未对齐 dVBaseSize 时二者不同，如 D=72 时 80 vs 128）。
        fixpipeParams.srcStride = dVBaseSize;
        fixpipeParams.dstStride = mBaseSize;
        fixpipeParams.dualDstCtl = 0; // arch92 每个 mTile 独立出，单目标
        fixpipeParams.subBlockId = 0;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        Fixpipe<T, T, BMM2_FIXPIPE_CONFIG>(dstTensor, l0C, fixpipeParams);
    }

    // D256 V2_DN 满形状 Mm2 的常量版 MX matmul：形状与转置/清零标志均为编译期常量，
    // 直接生成 LoadData 描述符与 Mmad 参数，不再经过运行期 MMParam 与通用分支。
    // 对应 MatmulFullMX<KV_T, INPUT_T, T, dVBaseSize, mBaseSize, baseK=s2SplitSize, MK, KN,
    //                    L0AType, L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>
    // 且 MakeMMParam(dVBaseSize, mBaseSize, align64(realK)=s2SplitSize, true, false, k==0, k==0,
    //                0, 0, loadK=baseK=s2SplitSize, 0)。
    // L0A/L0B 的 Get/Wait/Set 顺序与 MatmulFullMX 一致（只在 L0A 上发 M_MTE1/MTE1_M 事件）。
    // O3: LoadV 允许同一 task 内第二个 mTile 复用 L0A 上的 V（k0/k1 各驻留一槽），只重装 P(L0B)。
    template <bool IsFirst, bool LoadV = true>
    __aicore__ inline void MatmulMm2DnFixed(const LocalTensor<KV_T>& vL1Tensor,
                                            const LocalTensor<SCALE_T>& vScaleL1Tensor,
                                            const LocalTensor<INPUT_T>& pL1Tensor,
                                            const LocalTensor<SCALE_T>& pScaleL1Tensor, const LocalTensor<T>& cL0Tensor)
    {
        static_assert(IsSameType<KV_T, fp8_e4m3fn_t>::value && IsSameType<INPUT_T, fp8_e4m3fn_t>::value &&
                          IsSameType<T, float>::value && IsSameType<SCALE_T, fp8_e8m0_t>::value,
                      "D256 V2_DN Mm2 fast path expects fp8_e4m3fn x fp8_e4m3fn -> fp32 with e8m0 scales");
        static_assert(IsSameType<Q_T, fp8_e4m3fn_t>::value, "Q_T and KV_T must be the same type");
        constexpr uint32_t singleM = dVBaseSize;  // 256
        constexpr uint32_t singleN = mBaseSize;   // 64
        constexpr uint32_t singleK = s2SplitSize; // 128
        static_assert(singleM == 256U && singleN == 64U && singleK == 128U, "unexpected D256 V2_DN Mm2 shape");

        // ---- L1 -> L0A（V^T，左转置）----
        auto l0aBuffer = mmL0ABuffers_.Get();
        l0aBuffer.template Wait<HardEvent::M_MTE1>();
        LocalTensor<mx_fp8_e4m3_t> L0ATensor = l0aBuffer.template GetTensor<mx_fp8_e4m3_t>();
        if constexpr (LoadV) {
            LoadData2DParamsV2 loadData2DParamsA;
            loadData2DParamsA.mStartPosition = 0;
            loadData2DParamsA.kStartPosition = 0;
            loadData2DParamsA.ifTranspose = true;
            {
                constexpr uint32_t mStepRaw = ((singleK + 15U) >> 4 << 4) >> 4;
                loadData2DParamsA.mStep = (mStepRaw + 1U) >> 1 << 1; // fp8_e4m3fn 偶数分形对齐
                loadData2DParamsA.kStep = (singleM + 31U) >> 5;      // GetBlockNum<fp8>(singleM)
                loadData2DParamsA.srcStride = ((s2SplitSize + 63U) >> 6 << 6) >> 4;
                loadData2DParamsA.dstStride = (singleM + 15U) >> 4; // 偶数，不触发奇数 dstStride 分段
            }
            LoadData2DMxParams loadData2DMxParamsA;
            loadData2DMxParamsA.xStartPosition = 0;
            loadData2DMxParamsA.yStartPosition = 0;
            loadData2DMxParamsA.xStep = ((singleM + 15U) >> 4 << 4) >> 4;
            loadData2DMxParamsA.yStep = (singleK + 63U) >> 5 >> 1;
            loadData2DMxParamsA.srcStride = (singleK + 63U) >> 5 >> 1;
            loadData2DMxParamsA.dstStride = loadData2DMxParamsA.yStep;
            LoadData(L0ATensor, vL1Tensor[0], vScaleL1Tensor, loadData2DParamsA, loadData2DMxParamsA);
        }

        // ---- L1 -> L0B（P，右操作数不转置 => LoadData ifTranspose=true；loadK=baseK=s2SplitSize）----
        auto l0bBuffer = mmL0BBuffers_.Get();
        LocalTensor<mx_fp8_e4m3_t> l0bRawTensor = l0bBuffer.template GetTensor<mx_fp8_e4m3_t>();
        LocalTensor<mx_fp8_e4m3_t> L0BTensor(TPosition::B2,
                                             static_cast<uint32_t>(l0bRawTensor.GetPhyAddr()) + MM2_P_L0B_OFFSET,
                                             l0bRawTensor.GetSize() - MM2_P_L0B_OFFSET);
        LoadData2DParamsV2 loadData2DParamsB;
        loadData2DParamsB.mStartPosition = 0;
        loadData2DParamsB.kStartPosition = 0;
        loadData2DParamsB.ifTranspose = true;
        {
            loadData2DParamsB.mStep = ((singleK + 15U) >> 4 << 4) >> 4;
            loadData2DParamsB.kStep = (singleN + 31U) >> 5; // GetBlockNum<fp8>(singleN)
            loadData2DParamsB.srcStride = ((s2SplitSize + 31U) >> 5 << 5) >> 4;
            loadData2DParamsB.dstStride = (singleN + 15U) >> 4; // 偶数，不触发奇数 dstStride 分段
        }
        LoadData2DMxParams loadData2DMxParamsB;
        loadData2DMxParamsB.xStartPosition = 0;
        loadData2DMxParamsB.yStartPosition = 0;
        loadData2DMxParamsB.xStep = ((singleN + 15U) >> 4 << 4) >> 4;
        loadData2DMxParamsB.yStep = (singleK + 63U) >> 5 >> 1;
        loadData2DMxParamsB.srcStride = (singleK + 63U) >> 5 >> 1;
        loadData2DMxParamsB.dstStride = loadData2DMxParamsB.yStep;
        LoadData(L0BTensor, pL1Tensor[0], pScaleL1Tensor, loadData2DParamsB, loadData2DMxParamsB);

        l0aBuffer.template Set<HardEvent::MTE1_M>();
        l0aBuffer.template Wait<HardEvent::MTE1_M>();

        MmadParams mmadParams;
        mmadParams.m = singleM;
        mmadParams.n = singleN;
        mmadParams.k = singleK;
        mmadParams.cmatrixInitVal = IsFirst;
        mmadParams.cmatrixSource = false;
        mmadParams.unitFlag = 0;
        Mmad(cL0Tensor, L0ATensor, L0BTensor, mmadParams);
        l0aBuffer.template Set<HardEvent::M_MTE1>();
    }

    // 满 S2 块（actSingleLoopS2Size==s2BaseSize==256、kLoops=2）的第 k 个 Mm2 K 步。
    // realK/vScaleOffset/A 与 scale 偏移/加载与累加标志均按模板常量折叠，事件顺序与通用循环逐项一致。
    template <uint32_t k>
    __aicore__ inline void IterateBmm2DnFullStep(Buffer<BufferType::L0C>& mm2ResL0C,
                                                 const LocalTensor<SCALE_T>& mm2AScaleFakeTensor,
                                                 const LocalTensor<INPUT_T>& mm2ADataTensor, uint32_t pChildOffset,
                                                 RunInfoX& runInfo)
    {
        static_assert(k < 2U, "D256 full S2 step index must be 0 or 1");
        constexpr uint32_t baseK = s2SplitSize;               // 128
        constexpr uint32_t realK = baseK;                     // 满块两轮 realK 均为 128
        constexpr uint32_t vScaleOffset = baseK * dVBaseSize; // V2_DN 固定按 baseK 行：128*256=32768
        constexpr uint64_t l1BaseKOffset = static_cast<uint64_t>(baseK) * mBaseSize; // 8192
        constexpr uint64_t l1ScaleOffset = l1BaseKOffset / MXFP_GROUP_SIZE;          // 256
        Buffer<BufferType::L1>& mm2B = pairedV_[k];
        LocalTensor<KV_T> mm2BTensor = mm2B.GetTensor<KV_T>();
        LocalTensor<SCALE_T> mm2BScaleTensor = mm2B.GetTensor<SCALE_T>(vScaleOffset);
        if (runInfo.mTileIdx == 0) {
            mm2B.Wait<HardEvent::MTE1_MTE2>();
            if (unlikely(runInfo.isLastS2Loop)) {
                // realK==baseK 且 padToBaseK=true 时该函数立即返回；保留调用以与通用路径的数据准备一致。
                InitValueL1BufferNoTrans(mm2BTensor, realK, (uint32_t)constInfo_.dSizeV, true);
            }
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(mm2BTensor, baseK + baseK / MXFP_GROUP_SIZE, dVBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyValueSlice(mm2BTensor, runInfo.s2Idx + k * baseK, realK, 0, constInfo_.dSizeV, runInfo, true);
            CopyValueScaleSlice(mm2BScaleTensor, (runInfo.s2Idx + k * baseK) / MXFP_DIVISOR_SIZE,
                                (realK + MXFP_DIVISOR_SIZE - 1) / MXFP_DIVISOR_SIZE, 0,
                                constInfo_.dSizeV * MXFP_MULTI_BASE_SIZE, runInfo);
        }
        mm2B.Set<HardEvent::MTE2_MTE1>();
        mm2B.Wait<HardEvent::MTE2_MTE1>();

        MatmulMm2DnFixed<k == 0>(mm2BTensor, mm2BScaleTensor,
                                 mm2ADataTensor[pChildOffset / sizeof(INPUT_T) + k * l1BaseKOffset],
                                 mm2AScaleFakeTensor[k * l1ScaleOffset], mm2ResL0C.GetTensor<T>());
        if (runInfo.isLastMTile) {
            mm2B.Set<HardEvent::MTE1_MTE2>();
        }
    }

    // 满 S2 块 Mm2 快路：展开 k=0/1 两次 Mmad 后沿用原 M_FIX -> FixpipeMm2Dn -> FIX_M 尾段。
    __aicore__ inline void IterateBmm2DnFullFast(MM2_DBUF_T& outputBuf, Buffer<BufferType::L0C>& mm2ResL0C,
                                                 const LocalTensor<SCALE_T>& mm2AScaleFakeTensor,
                                                 const LocalTensor<INPUT_T>& mm2ADataTensor, uint32_t pChildOffset,
                                                 RunInfoX& runInfo)
    {
        IterateBmm2DnFullStep<0>(mm2ResL0C, mm2AScaleFakeTensor, mm2ADataTensor, pChildOffset, runInfo);
        IterateBmm2DnFullStep<1>(mm2ResL0C, mm2AScaleFakeTensor, mm2ADataTensor, pChildOffset, runInfo);
        mm2ResL0C.Set<HardEvent::M_FIX>();
        mm2ResL0C.Wait<HardEvent::M_FIX>();
        outputBuf.WaitCrossCore();
        FixpipeMm2Dn(outputBuf.template GetTensor<T>(), mm2ResL0C.GetTensor<T>(), runInfo);
        mm2ResL0C.Set<HardEvent::FIX_M>();
        outputBuf.SetCrossCore();
    }

    // P2: D256 满块 Mm2 专用单步（模板化 k 与 mTile）。
    // task 已保证 actMSize==128（两个 mTile 均满 64 行）、actSingleLoopS2Size==s2BaseSize==256：
    // mTileIdx/isLastMTile 为编译期常量，mTile==0 才搬 V 与等待跨核；mTile==1 只消费既有 pairedV_ 并释放。
    template <uint32_t k, uint32_t MTile>
    __aicore__ inline void IterateBmm2DnFullStepT(Buffer<BufferType::L0C>& mm2ResL0C,
                                                  const LocalTensor<SCALE_T>& mm2AScaleFakeTensor,
                                                  const LocalTensor<INPUT_T>& mm2ADataTensor, const RunInfoX& task)
    {
        static_assert(ENABLE_D256_MM2_FAST && k < 2U && MTile < 2U, "invalid D256 Mm2 full step");
        static_assert(mBaseSize == 64U && s2BaseSize == 256U && s2SplitSize == 128U && dVBaseSize == 256U,
                      "unexpected D256 Mm2 full shape");
        constexpr uint32_t baseK = s2SplitSize;                                      // 128
        constexpr uint32_t vScaleOffset = baseK * dVBaseSize;                        // 32768
        constexpr uint64_t l1BaseKOffset = static_cast<uint64_t>(baseK) * mBaseSize; // 8192
        constexpr uint64_t l1ScaleOffset = l1BaseKOffset / MXFP_GROUP_SIZE;          // 256
        constexpr uint32_t pChildOffset = MTile * QfaPBufferLayout<mBaseSize, s2BaseSize, hasVTail>::SLOT_BYTES;
        Buffer<BufferType::L1>& mm2B = pairedV_[k];
        LocalTensor<KV_T> mm2BTensor = mm2B.GetTensor<KV_T>();
        LocalTensor<SCALE_T> mm2BScaleTensor = mm2B.GetTensor<SCALE_T>(vScaleOffset);
        if constexpr (MTile == 0U) {
            mm2B.Wait<HardEvent::MTE1_MTE2>();
            // realK==baseK==128 且固定按 baseK 排布，原 InitValueL1BufferNoTrans 为空操作，快路直接省略。
            if constexpr (!isDAligned) {
                InitValueL1BufferNAxis(mm2BTensor, baseK + baseK / MXFP_GROUP_SIZE, dVBaseSize);
                AscendC::PipeBarrier<PIPE_MTE2>();
            }
            CopyValueSliceFull(mm2BTensor, task, k);
            CopyValueScaleSliceFull(mm2BScaleTensor, task, k);
        }
        mm2B.Set<HardEvent::MTE2_MTE1>();
        mm2B.Wait<HardEvent::MTE2_MTE1>();
        MatmulMm2DnFixed<k == 0, (MTile == 0U)>(mm2BTensor, mm2BScaleTensor,
                                                mm2ADataTensor[pChildOffset / sizeof(INPUT_T) + k * l1BaseKOffset],
                                                mm2AScaleFakeTensor[k * l1ScaleOffset], mm2ResL0C.GetTensor<T>());
        if constexpr (MTile == 1U) { // isLastMTile：两个 M child 都读完后释放 V 槽
            mm2B.Set<HardEvent::MTE1_MTE2>();
        }
    }

    template <uint32_t MTile>
    __aicore__ inline void IterateBmm2DnFull(MM2_DBUF_T& outputBuf, MM2_ABUF_POLICY_T& inputBuf, const RunInfoX& task)
    {
        static_assert(ENABLE_D256_MM2_FAST && MTile < 2U, "invalid D256 Mm2 full tile");
        MM2_ABUF_T& mm2A = (MTile == 0U) ? inputBuf.Get() : inputBuf.GetPre();
        if constexpr (MTile == 0U) {
            mm2A.WaitCrossCore();
        }
        constexpr uint32_t pHalfBytes = QfaPBufferLayout<mBaseSize, s2BaseSize, hasVTail>::SLOT_BYTES;
        constexpr uint32_t pChildOffset = MTile * pHalfBytes;
        constexpr uint32_t pScaleOffset = mBaseSize * s2BaseSize;
        LocalTensor<SCALE_T> mm2AScaleFakeTensor =
            mm2A.GetTensor<SCALE_T>(pChildOffset / sizeof(SCALE_T) + pScaleOffset);
        LocalTensor<INPUT_T> mm2ADataTensor = mm2A.GetTensor<INPUT_T>();
        Buffer<BufferType::L0C> mm2ResL0C = mmL0CBuffers_.Get();
        mm2ResL0C.Wait<HardEvent::FIX_M>();
        IterateBmm2DnFullStepT<0U, MTile>(mm2ResL0C, mm2AScaleFakeTensor, mm2ADataTensor, task);
        IterateBmm2DnFullStepT<1U, MTile>(mm2ResL0C, mm2AScaleFakeTensor, mm2ADataTensor, task);
        mm2ResL0C.Set<HardEvent::M_FIX>();
        mm2ResL0C.Wait<HardEvent::M_FIX>();
        outputBuf.WaitCrossCore();
        FixpipeMm2Dn(outputBuf.template GetTensor<T>(), mm2ResL0C.GetTensor<T>(), task);
        mm2ResL0C.Set<HardEvent::FIX_M>();
        outputBuf.SetCrossCore();
    }

    __aicore__ inline void IterateBmm2Dn(MM2_DBUF_T& outputBuf, MM2_ABUF_POLICY_T& inputBuf, RunInfoX& runInfo)
    {
        MM2_ABUF_T& mm2A = runInfo.mTileIdx == 0 ? inputBuf.Get() : inputBuf.GetPre();
        if (runInfo.mTileIdx == 0) {
            mm2A.WaitCrossCore();
        }
        constexpr uint32_t pHalfBytes = QfaPBufferLayout<mBaseSize, s2BaseSize, hasVTail>::SLOT_BYTES;
        const uint32_t pChildOffset = runInfo.mTileIdx * pHalfBytes;

        constexpr uint32_t pScaleOffset = mBaseSize * s2BaseSize; // pScale在L1的偏移量
        constexpr uint32_t sizeOfInt16 = 2;
        if (runInfo.actSingleLoopS2Size > s2SplitSize) {
            // D256 满形状快路：P 的 K=128..255 半区 scale 恒为 E8M0(1.0)=0x7f7f，AIV 只写 K=0..127 半区；
            // 该常量半区已在 InitMMResBuf 中按 P 环槽一次性初始化，此处不再逐 Mm2 调用重复填充。
            if constexpr (!ENABLE_D256_MM2_FAST) {
                LocalTensor<int16_t> mm2AScaleTensor =
                    mm2A.GetTensor<int16_t>(pChildOffset / sizeof(int16_t) + pScaleOffset / sizeOfInt16 +
                                            mBaseSize * s2SplitSize / MXFP_GROUP_SIZE / sizeOfInt16);
                InitConstValue(
                    mm2AScaleTensor,
                    {1, mBaseSize * s2SplitSize / MXFP_GROUP_SIZE * sizeof(SCALE_T) / blockBytes, 0, 0x7f7f});
            }
        } else if (runInfo.actSingleLoopS2Size <= s2SplitSize) {
            LocalTensor<int16_t> mm2AScaleTensor =
                mm2A.GetTensor<int16_t>(pChildOffset / sizeof(int16_t) + pScaleOffset / sizeOfInt16);
            InitConstValue(mm2AScaleTensor,
                           {1, mBaseSize * s2SplitSize / MXFP_GROUP_SIZE * sizeof(SCALE_T) / blockBytes, 0, 0x7f7f});
        }
        LocalTensor<SCALE_T> mm2AScaleFakeTensor =
            mm2A.GetTensor<SCALE_T>(pChildOffset / sizeof(SCALE_T) + pScaleOffset);

        Buffer<BufferType::L0C> mm2ResL0C = mmL0CBuffers_.Get();
        mm2ResL0C.Wait<HardEvent::FIX_M>();

        if constexpr (ENABLE_D256_MM2_FAST) {
            if (likely(runInfo.actSingleLoopS2Size == s2BaseSize)) {
                // 满 S2 块：kLoops=2、realK=128，显式展开 k=0/1 并走固定描述符快路；
                // 短块/裁剪块继续走下面的通用 k 循环。
                IterateBmm2DnFullFast(outputBuf, mm2ResL0C, mm2AScaleFakeTensor, mm2A.GetTensor<INPUT_T>(),
                                      pChildOffset, runInfo);
                return;
            }
        }
        // O6: 短 S2 的通用 MatmulFullMX 把 P（或 ND 的 V）写在 L0B 槽基址，低半区 Q 已被覆盖。
        if constexpr (ENABLE_D256_MM2_FAST) {
            qL0BResident_ = false;
        }

        constexpr uint32_t baseK = s2SplitSize;
        uint64_t l1BaseKOffset = baseK * mBaseSize;
        uint64_t l1ScaleOffset = l1BaseKOffset / MXFP_GROUP_SIZE;
        uint32_t kLoops = (runInfo.actSingleLoopS2Size + baseK - 1) / baseK;
        uint32_t realK = baseK;
        for (uint32_t k = 0; k < kLoops; k++) {
            Buffer<BufferType::L1>& mm2B = pairedV_[k];
            if (k == kLoops - 1) {
                realK = runInfo.actSingleLoopS2Size - k * baseK;
            }
            LocalTensor<KV_T> mm2BTensor = mm2B.GetTensor<KV_T>();
            // V2_DN 时 V 的 L1 数据按 baseK 行数排布，scale 区固定放在 baseK 行之后的偏移，避免与数据区重叠。
            const uint32_t vScaleOffset = (V2_DN ? baseK : ((realK + 63U) / 64U * 64U)) * dVBaseSize;
            LocalTensor<SCALE_T> mm2BScaleTensor = mm2B.GetTensor<SCALE_T>(vScaleOffset);
            if (runInfo.mTileIdx == 0) {
                mm2B.Wait<HardEvent::MTE1_MTE2>();
                if (unlikely(runInfo.isLastS2Loop)) {
                    InitValueL1BufferNoTrans(mm2BTensor, realK, (uint32_t)constInfo_.dSizeV, V2_DN);
                }
                if constexpr (!isDAligned) {
                    InitValueL1BufferNAxis(mm2BTensor, baseK + baseK / MXFP_GROUP_SIZE, dVBaseSize);
                    AscendC::PipeBarrier<PIPE_MTE2>();
                }
                CopyValueSlice(mm2BTensor, runInfo.s2Idx + k * baseK, realK, 0, constInfo_.dSizeV, runInfo, V2_DN);
                CopyValueScaleSlice(mm2BScaleTensor, (runInfo.s2Idx + k * baseK) / MXFP_DIVISOR_SIZE,
                                    (realK + MXFP_DIVISOR_SIZE - 1) / MXFP_DIVISOR_SIZE, 0, // 按64向上取整
                                    constInfo_.dSizeV * MXFP_MULTI_BASE_SIZE, runInfo);
            }
            mm2B.Set<HardEvent::MTE2_MTE1>();

            mm2B.Wait<HardEvent::MTE2_MTE1>();
            if constexpr (V2_DN) {
                // V2_DN：A=V^T[dV][K]、B=P[m][K]；MMAD 只累加 align64(realK) 行，
                // 而 P 在 L1 中固定按 baseK 行分组，故用 loadK=baseK 描述 K 方向寻址宽度。
                // 注意：不要设置 param.realM（LoadDataToL0AMx 在 transpose 分支会用 realM 覆盖 mStep）。
                MMParam param =
                    MakeMMParam(dVBaseSize, (uint32_t)mBaseSize, (realK + 63) / MXFP_DIVISOR_SIZE * MXFP_DIVISOR_SIZE,
                                true, false, k == 0, k == 0, 0, 0, baseK, 0);
                MatmulFullMX<KV_T, INPUT_T, T, dVBaseSize, mBaseSize, baseK, ABLayout::MK, ABLayout::KN, L0AType,
                             L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                    mm2BTensor, mm2A.GetTensor<INPUT_T>(pChildOffset / sizeof(INPUT_T))[k * l1BaseKOffset],
                    mmL0ABuffers_, mmL0BBuffers_, mm2ResL0C.GetTensor<T>(), param, mm2BScaleTensor,
                    mm2AScaleFakeTensor[k * l1ScaleOffset]);
            } else {
                MMParam param =
                    MakeMMParam((uint32_t)mBaseSize, dVBaseSize, (realK + 63) / MXFP_DIVISOR_SIZE * MXFP_DIVISOR_SIZE,
                                USE_DN, false, k == 0, k == 0);
                if constexpr (!USE_DN) {
                    param.realM = (uint32_t)runInfo.actMSize;
                }
                MatmulFullMX<INPUT_T, KV_T, T, mBaseSize, dVBaseSize, baseK, ABLayout::MK, ABLayout::KN, L0AType,
                             L0BType, SCALE_T, SCALE_T, mx_fp8_e4m3_t, mx_fp8_e4m3_t>(
                    mm2A.GetTensor<INPUT_T>(pChildOffset / sizeof(INPUT_T))[k * l1BaseKOffset], mm2BTensor,
                    mmL0ABuffers_, mmL0BBuffers_, mm2ResL0C.GetTensor<T>(), param,
                    mm2AScaleFakeTensor[k * l1ScaleOffset], mm2BScaleTensor);
            }
            if (runInfo.isLastMTile) {
                mm2B.Set<HardEvent::MTE1_MTE2>();
            }
        }

        mm2ResL0C.Set<HardEvent::M_FIX>();
        mm2ResL0C.Wait<HardEvent::M_FIX>();

        outputBuf.WaitCrossCore();
        if constexpr (V2_DN) {
            FixpipeMm2Dn(outputBuf.template GetTensor<T>(), mm2ResL0C.GetTensor<T>(), runInfo);
        } else {
            FixpipeMm2(outputBuf.template GetTensor<T>(), mm2ResL0C.GetTensor<T>(), runInfo);
        }
        mm2ResL0C.Set<HardEvent::FIX_M>();

        outputBuf.SetCrossCore();
    }

    __aicore__ inline void IterateBmm2DnTail(MM2_DBUF_T& outputBuf, MM2_ABUF_POLICY_T& inputBuf, RunInfoX& runInfo)
    {
        if constexpr (ENABLE_D256_MM2_FAST) {
            qL0BResident_ = false;
        }
        MM2_ABUF_T& mm2A = runInfo.mTileIdx == 0 ? inputBuf.Get() : inputBuf.GetPre();
        if (runInfo.mTileIdx == 0) {
            mm2A.WaitCrossCore();
        }
        constexpr uint32_t pHalfBytes = QfaPBufferLayout<mBaseSize, s2BaseSize, hasVTail>::SLOT_BYTES;
        const uint32_t pChildOffset = runInfo.mTileIdx * pHalfBytes;

        // BF16 尾 P 位于 L1 P 槽的 FP8 主区和量化系数区之后，偏移公式与 V1 写入侧一致。
        // TAIL_OFFSET 是字节偏移，除以 BF16 的 2 字节后才可作为 BF16 元素下标。
        constexpr uint64_t pTailOffset =
            QfaPBufferLayout<mBaseSize, s2BaseSize, hasVTail>::TAIL_OFFSET / sizeof(bfloat16_t);

        Buffer<BufferType::L0C> mm2ResL0C = mmL0CBuffers_.Get();
        mm2ResL0C.Wait<HardEvent::FIX_M>();
        MMParam tailParam = MakeMMParam((uint32_t)mBaseSize, dVBaseSize, QFA_VTAIL_SIZE, false, false, true, true);
        // 按对齐后的 M 块计算，由 Vec2 丢弃超出 actM 的行。
        {
            Buffer<BufferType::L1>& mm2BTail = pairedV_[0];
            if (runInfo.mTileIdx == 0) {
                mm2BTail.Wait<HardEvent::MTE1_MTE2>();
                {
                    LocalTensor<bfloat16_t> mm2BTailTensor = mm2BTail.GetTensor<bfloat16_t>();
                    // 四项为重复 1 次、每次初始化的 32 字节块数、迭代间跳过 0 块、填充值 0。
                    InitConstValue(mm2BTailTensor.template ReinterpretCast<half>(),
                                   {1, QFA_VTAIL_SIZE * dVBaseSize * sizeof(bfloat16_t) / 32U, 0, 0});
                    AscendC::PipeBarrier<PIPE_MTE2>();
                    // 64 是尾 PV 对齐范围，kvTailLen 是真实尾行数；s2Idx=0 是独立尾张量的逻辑起点，非物理页号。
                    FaL1Tensor<bfloat16_t, L1Format::NZ> l1Tensor{.tensor = mm2BTailTensor, .rowCount = QFA_VTAIL_SIZE};
                    GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                                      .n2Idx = runInfo.n2Idx,
                                      .s2Idx = 0,
                                      .dIdx = 0,
                                      .s2DealSize = QFA_VTAIL_SIZE, // 在 MTE1 读取 L1 前清零填充区域。
                                      .dDealSize = constInfo_.dSizeV};
                    this->copyVTailGmToL1_(l1Tensor, this->vTailGm_, gmCoord);
                }
                // 先完成 GM 搬入，再覆盖 L1 中的填充区域。
                AscendC::PipeBarrier<PIPE_MTE2>();
                // 清零无效 V 行，避免零权重 P 与含 NaN/Inf 的填充值相乘。
                if (runInfo.kvTailLen < QFA_VTAIL_SIZE) {
                    // 每个 32 字节块包含 16 个 BF16 元素，即 NZ 的一个 Dv 列组。
                    // 每组清零 [kvTailLen,64) 行，再跳过下一组的有效行；首组起点为 kvTailLen*16 个元素。
                    InitConstValueParams<half> vTailPadParams;
                    vTailPadParams.repeatTimes = AttentionCommon::Align((uint32_t)constInfo_.dSizeV, 16U) / 16U;
                    vTailPadParams.blockNum = QFA_VTAIL_SIZE - runInfo.kvTailLen;
                    vTailPadParams.dstGap = runInfo.kvTailLen;
                    vTailPadParams.initValue = 0;
                    InitConstValue(mm2BTail.GetTensor<bfloat16_t>().ReinterpretCast<half>()[runInfo.kvTailLen * 16U],
                                   vTailPadParams);
                }
            }
            // MTE1 必须同时等待 GM 搬入和填充区域清零完成。
            mm2BTail.Set<HardEvent::MTE2_MTE1>();
            mm2BTail.Wait<HardEvent::MTE2_MTE1>();
            MatmulFull<bfloat16_t, bfloat16_t, T, mBaseSize, dVBaseSize, MXFP_DIVISOR_SIZE, ABLayout::MK, ABLayout::KN,
                       L0AType, L0BType>(mm2A.GetTensor<bfloat16_t>(pChildOffset / sizeof(bfloat16_t) + pTailOffset),
                                         mm2BTail.GetTensor<bfloat16_t>(), mmL0ABuffers_, mmL0BBuffers_,
                                         mm2ResL0C.GetTensor<T>(), tailParam);
            if (runInfo.isLastMTile) {
                mm2BTail.Set<HardEvent::MTE1_MTE2>();
            } // 尾 V 槽在两个 M child 都读完后释放
        }

        mm2ResL0C.Set<HardEvent::M_FIX>();
        mm2ResL0C.Wait<HardEvent::M_FIX>();
        outputBuf.WaitCrossCore();
        FixpipeMm2(outputBuf.template GetTensor<T>(), mm2ResL0C.GetTensor<T>(), runInfo);
        mm2ResL0C.Set<HardEvent::FIX_M>();
        outputBuf.SetCrossCore();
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
                                                    const uint32_t curN, bool padToBaseK = false)
    {
        InitConstValueParams<half> initConstValueParams;
        uint64_t offset = 0;
        // 与 CopyValueSlice 的 Nd2Nz 行数保持一致：padToBaseK 时补齐到 baseK，保证分形步长与搬运一致。
        uint32_t curPadK = padToBaseK ? s2SplitSize : ((realK + 63) >> 6 << 6);
        // nd2nz pading to k 64 align, (k,n)->(n1,k1,k0,n0)
        uint32_t movK = realK;
        if (curPadK == movK) {
            return;
        }
        offset = movK * 16U;
        initConstValueParams.repeatTimes = AttentionCommon::Align(curN, 16U) / 32U;
        initConstValueParams.blockNum = curPadK - movK;
        initConstValueParams.dstGap = movK;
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
    static constexpr bool ENABLE_D256_MM2_FAST = false;

    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using MM_T = T;
    using MM1_DBUF_T = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    using MM2_ABUF_POLICY_T =
        std::conditional_t<hasVTail, BuffersPolicy4buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>,
                           BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>>;
    using MM2_ABUF_T = Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD>;
    using MM2_DBUF_T = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;

    static constexpr bool HAS_V_TAIL = hasVTail;
    using ConstInfoX = std::conditional_t<HAS_V_TAIL, ConstInfoVTail_t, ConstInfo_t>;
    using RunInfoX = std::conditional_t<HAS_V_TAIL, RunInfoVTailX, ::RunInfoX>;
    __aicore__ inline QuantFlashAttnBlockCubeMxfp8Dummy(ConstInfoX& constInfo){};
};
} // namespace BaseApi

#endif // QUANT_FLASH_ATTN_BLOCK_CUBE_MXFP8_ARCH92_H_
