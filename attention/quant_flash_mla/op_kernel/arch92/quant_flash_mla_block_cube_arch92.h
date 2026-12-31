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
 * \file quant_flash_mla_block_cube_arch92.h
 * \brief QuantFlashMla cube block（自FIA MLA block_cube裁剪适配, rope方案A: 576维含rope布局）
 *        静态张量编程: 所有buffer地址为constexpr偏移, 使用Mutex核内同步 + CrossCore核间同步
 */

#ifndef QUANT_FLASH_MLA_BLOCK_CUBE_FP8_ARCH92_H_
#define QUANT_FLASH_MLA_BLOCK_CUBE_FP8_ARCH92_H_

#include "../../../common/op_kernel/offset_calculator.h"
#include "../../../common/op_kernel/matmul.h"
#include "../../../common/op_kernel/FixpipeOut.h"
#include "../arch35/memory_copy_arch35_quant_flash_mla.h"

#include "../../../common/op_kernel/arch35/infer_flash_attention_comm_arch35.h"
#include "../../../common/op_kernel/arch35/flash_attention_score_common_regbase_arch35.h"
#include "kernel_operator_list_tensor_intf.h"
#include "quant_flash_mla_public_def_arch92.h"

using namespace AscendC;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace fa_base_matmul;
using namespace AttentionCommon;

/* ============静态张量编程所需的宏与常量============= */
#ifndef OFFSET_OF_MEMBER
#define OFFSET_OF_MEMBER(TYPE, MEMBER) ((uint64_t) & ((TYPE*)0)->MEMBER)
#endif
#ifndef SIZE_OF_MEMBER
#define SIZE_OF_MEMBER(TYPE, MEMBER) sizeof(((TYPE*)0)->MEMBER)
#endif
#ifndef BUFFER_SIZE_BYTE_64K
#define BUFFER_SIZE_BYTE_64K 65536U
#endif
#ifndef BUFFER_SIZE_BYTE_32K
#define BUFFER_SIZE_BYTE_32K 32768U
#endif

namespace BaseApi {

template <typename INPUT_T, typename T, LayOutTypeEnum layout = LayOutTypeEnum::LAYOUT_TND,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned64,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned576,
          DTemplateType dVTemplateType = DTemplateType::Aligned512, uint8_t KvLayoutType = 0, bool useDn = false,
          bool bmm2Write2Ub = true, bool splitD = false>
class QuantFlashMlaBlockCubeFp8 {
public:
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType;
    static constexpr LayOutTypeEnum LAYOUT = layout;
    static constexpr bool PAGE_ATTENTION = true; // MLA固定PA场景
    // rope方案A: q/k_cache的D维=576(nope 512 + rope 64)拼接, bmm1单次576维matmul
    static constexpr bool BMM2_TOUB = bmm2Write2Ub;
    static constexpr bool USE_DN = useDn;
    static constexpr bool SPLITD = splitD;

    // bmm1 分块: D维(576)按 192 切 3 块, L0B 的 N 方向按 128 切块
    static constexpr uint32_t baseK = 192U;
    static constexpr uint32_t baseN = 128U;

    static constexpr bool isFp8 = IsSameType<INPUT_T, fp8_e5m2_t>::value || IsSameType<INPUT_T, fp8_e4m3fn_t>::value ||
                                  IsSameType<INPUT_T, hifloat8_t>::value;
    static constexpr TPosition bmm2OutPos =
        GetC2Position(dVTemplateType,
                      UbOutCondition<INPUT_T>(IsSameType<INPUT_T, float>::value, PseTypeEnum::PSE_NONE_TYPE, false,
                                              false, false, mBaseSize == 64),
                      (s2BaseSize == 256 && mBaseSize == 64), true);
    static constexpr FixpipeConfig BMM2_FIXPIPE_CONFIG = {CO2Layout::ROW_MAJOR, BMM2_TOUB};

    static constexpr GmFormat Q_FORMAT = GetQueryGmFormat<layout>();
    // 新接口KvLayoutType编码: 0=PA_BBND 1=PA_BNBD 2=PA_NZ
    static constexpr GmFormat KV_FORMAT = GetKVGmFormat<layout, KvLayoutType, PAGE_ATTENTION>();

    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using MM_T = T;

    // Dense layouts use per-batch lengths; TND uses cumulative offsets.
    static constexpr ActualSeqLensMode Q_MODE = GetQActSeqMode<layout>();
    using QSeqParserType = ActualSeqLensParser<Q_MODE, int32_t, Q_MODE == ActualSeqLensMode::ACCUM>;
    // KV: PA, cache_seqlens按batch, int32
    using KvSeqParserType = ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t>;

    // cu 表前导0只存在于TND布局; BSND/BNSD按BY_BATCH解析, 无需该标志
    static constexpr bool Q_NEEDS_WZH = (GmLayoutParams<Q_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_TND);
    using FaGmTensorQ = FaGmTensor<Q_T, Q_FORMAT, int32_t, Q_NEEDS_WZH>;
    using FaGmTensorKV = FaGmTensor<KV_T, KV_FORMAT, int32_t>;

    using ConstInfoX = QfmlaConstInfo;

    /* =====================核间同步ID==================== */
    // Cross-core sync (CROSS_CORE_SYNC_MODE = 4, AIV0_AIV1_OFFSET = 16)
    static constexpr uint64_t CROSS_CORE_SYNC_MODE = 4U;
    static constexpr uint32_t CROSS_CORE_SYNC_C1_V1_BUFFER_0 =
        0U; // slot 0: C1/FIX -> V1 result ready; V1 returns buffer ownership to Cube.
    static constexpr uint32_t CROSS_CORE_SYNC_C2_V2_BUFFER_0 =
        2U; // slot 0: C2/FIX -> V2 result ready; V2 returns buffer ownership to Cube.
    static constexpr uint32_t CROSS_CORE_SYNC_V1_C2_P_READY_0 = 4U; // P L1 slot 0: V1/MTE3 -> C2/MTE1, P data ready.
    static constexpr uint32_t CROSS_CORE_SYNC_V1_C2_P_READY_1 = 5U; // P L1 slot 1: V1/MTE3 -> C2/MTE1, P data ready.
    static constexpr uint32_t CROSS_CORE_SYNC_V1_C2_P_READY_2 = 6U; // P L1 slot 2: V1/MTE3 -> C2/MTE1, P data ready.

    // Cube internal Mutex IDs
    static constexpr uint32_t Q_L1_BUFFER_ID0 = 0U;
    static constexpr uint32_t Q_L1_BUFFER_ID1 = 1U;
    static constexpr uint32_t KV_L1_BUFFER_ID0 = 2U;
    static constexpr uint32_t KV_L1_BUFFER_ID1 = 3U;
    static constexpr uint32_t KV_L1_BUFFER_ID2 = 4U;
    static constexpr uint32_t KV_L1_BUFFER_ID3 = 5U;
    static constexpr uint32_t L0A_BUFFER_ID0 = 6U;
    static constexpr uint32_t L0A_BUFFER_ID1 = 7U;
    static constexpr uint32_t L0B_BUFFER_ID0 = 8U;
    static constexpr uint32_t L0B_BUFFER_ID1 = 9U;
    static constexpr uint32_t L0C_BUFFER_ID0 = 10U;
    static constexpr uint32_t L0C_BUFFER_ID1 = 11U;
    // K子块同步id链: 每个KV子块的copy(MTE2)->load(MTE1)在同一id上严格交替,
    // 每任务子块数上限kLoops(3) x nLoops(2) = 6条链并行, copy(t+LEAD)与load(t)/Mmad(t)重叠;
    // 同id跨任务copy(T+1,t)被load(T,t)节流, MTE2最多领先MTE1一个任务, flag无合并风险
    static constexpr uint32_t KV_SUB_SYNC_ID0 = 12U;
    static constexpr uint32_t KV_SUB_SYNC_CNT = 6U;
    // K子块搬运流水深度: MTE2领先MTE1的子块数
    // 只保持2个子块在途: prologue发2块, 之后每消费一块补发一块, 避免一次灌满整槽
    // 抢占vec侧带宽; 首个Mmad仍只等t=0子块落地
    static constexpr uint32_t KEY_COPY_LEAD = 2U;

    /* =====================Buffer尺寸常量==================== */
    // UB (shared between AIC cube and AIV vec)
    static constexpr uint32_t UB_MM1_RES_BUFCNT = 1U;
    static constexpr uint32_t UB_MM1_RES_BUF_BYTES = mBaseSize / CV_RATIO * s2BaseSize * sizeof(T);
    static constexpr uint32_t UB_MM2_RES_BUFCNT = 1U;
    static constexpr uint32_t UB_MM2_RES_BUF_BYTES = mBaseSize / CV_RATIO * dVBaseSize * sizeof(T);

    // L1 (shared between AIC cube and AIV vec)
    static constexpr uint32_t L1_P_BUFCNT = 3U;
    static constexpr uint32_t L1_P_BUF_BYTES = mBaseSize * s2BaseSize * sizeof(INPUT_T);
    static constexpr uint32_t L1_Q_BUFCNT = 1U;
    static constexpr uint32_t L1_Q_BUF_BYTES = mBaseSize * dBaseSize * sizeof(INPUT_T);
    static constexpr uint32_t L1_KV_BUFCNT = 3U;
    static constexpr uint32_t L1_KV_BUF_BYTES = dBaseSize * s2BaseSize * sizeof(INPUT_T);

    // L0C (static)
    static constexpr uint32_t L0C_BUFCNT = 2U;
    static constexpr uint32_t L0C_BUF_BYTES = 128U * 1024U;

    // Fixpipe NZ2ND 输出按 32B 对齐对应的元素数
    static constexpr uint32_t FIXPIPE_ALIGN_ELEMENT_CNT = BLOCK_BYTE / sizeof(T);
    // L0C 源 NZ 布局为 16 行分形，Fixpipe srcStride 必须按 16 行对齐
    static constexpr uint32_t L0C_FRACTAL_H = 16;

    /* =====================GM变量(with layout)==================== */
    FaGmTensorQ queryGm_;
    FaGmTensorKV keyGm_;
    FaGmTensorKV valueGm_;
    GlobalTensor<int32_t> blockTableGm_;
    GlobalTensor<float> deScaleQGm_;
    GlobalTensor<float> deScaleKGm_;
    GlobalTensor<float> deScaleVGm_;

    QSeqParserType* qSeqParserPtr_ = nullptr;
    KvSeqParserType* kvSeqParserPtr_ = nullptr;

    CopyQueryGmToL1<Q_T, Q_FORMAT> copyQueryGmToL1_;
    CopyKvGmToL1<KV_T, KV_FORMAT> copyKvGmToL1_;

    __gm__ uint8_t* keyPtr_ = nullptr;
    __gm__ uint8_t* valuePtr_ = nullptr;

    const ConstInfoX& constInfo_;

    /* =====================静态LocalTensor变量==================== */
    // UB (shared with vec, same offsets)
    LocalTensor<uint8_t> ubMmResBuffers_;
    // L1 (shared with vec, same offsets)
    LocalTensor<uint8_t> l1PBuffers_;
    LocalTensor<uint8_t> l1QBuffers_;
    LocalTensor<uint8_t> l1KvBuffers_;
    // L0C (static)
    LocalTensor<uint8_t> l0CBuffers_;

    // Buffer ID trackers
    uint32_t qL1BufId_ = 0U;
    uint32_t l0cBufId_ = 0U;

    // L0A: resident Q (36 KiB), then P (16 KiB). L0B: two 32 KiB slots.
    LocalTensor<uint8_t> l0ABuffers_;
    LocalTensor<uint8_t> l0BBuffers_;
    uint32_t l0ABSlot_ = 0U;

    __aicore__ inline QuantFlashMlaBlockCubeFp8(ConstInfoX& constInfo)
        : constInfo_(constInfo){};

    __aicore__ inline void InitCubeBlock(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                         __gm__ uint8_t* blockTable, __gm__ uint8_t* dequantScaleQuery,
                                         __gm__ uint8_t* dequantScaleKey, __gm__ uint8_t* dequantScaleValue,
                                         QSeqParserType& qParser, KvSeqParserType& kvParser)
    {
        qSeqParserPtr_ = &qParser;
        kvSeqParserPtr_ = &kvParser;
        InitCubeInput(query, key, value, blockTable, dequantScaleQuery, dequantScaleKey, dequantScaleValue);
    }

    __aicore__ inline void InitBuffers()
    {
        /*--------------------------------------------UB--------------------------------------------*/
        struct UbLayout {
            uint8_t bmm1Res[UB_MM1_RES_BUFCNT][UB_MM1_RES_BUF_BYTES];
            uint8_t bmm2Res[UB_MM2_RES_BUFCNT][UB_MM2_RES_BUF_BYTES];
        };
        ubMmResBuffers_ = LocalTensor<uint8_t>(TPosition::VECIN, 0, sizeof(UbLayout));

        /*--------------------------------------------L1--------------------------------------------*/
        struct L1Layout {
            uint8_t qBuffers[L1_Q_BUFCNT][L1_Q_BUF_BYTES];
            uint8_t kvBuffers[L1_KV_BUFCNT][L1_KV_BUF_BYTES];
        };
        static_assert(sizeof(L1Layout) <= 512 * 1024, "L1 buffer too large");
        l1PBuffers_ = LocalTensor<uint8_t>(TPosition::A1, OFFSET_OF_MEMBER(L1Layout, kvBuffers),
                                           SIZE_OF_MEMBER(L1Layout, kvBuffers));
        l1QBuffers_ = LocalTensor<uint8_t>(TPosition::A1, OFFSET_OF_MEMBER(L1Layout, qBuffers),
                                           SIZE_OF_MEMBER(L1Layout, qBuffers));
        l1KvBuffers_ = LocalTensor<uint8_t>(TPosition::A1, OFFSET_OF_MEMBER(L1Layout, kvBuffers),
                                            SIZE_OF_MEMBER(L1Layout, kvBuffers));

        /*--------------------------------------------L0A--------------------------------------------*/
        l0ABuffers_ = LocalTensor<uint8_t>(TPosition::A2, 0U, BUFFER_SIZE_BYTE_64K);

        /*--------------------------------------------L0B--------------------------------------------*/
        l0BBuffers_ = LocalTensor<uint8_t>(TPosition::B2, 0U, BUFFER_SIZE_BYTE_64K);

        /*--------------------------------------------L0C--------------------------------------------*/
        l0CBuffers_ = LocalTensor<uint8_t>(TPosition::CO1, 0U, L0C_BUFCNT * L0C_BUF_BYTES);
    }

    __aicore__ inline void InitCubeInput(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                         __gm__ uint8_t* blockTable, __gm__ uint8_t* dequantScaleQuery,
                                         __gm__ uint8_t* dequantScaleKey, __gm__ uint8_t* dequantScaleValue)
    {
        blockTableGm_.SetGlobalBuffer((__gm__ int32_t*)blockTable);

        // rope方案A: q的D维=576(nope 512+rope 64拼接), 整维拷贝
        InitQBuffer(constInfo_.realN2Size, constInfo_.realGSize, constInfo_.dSize, queryGm_, query);

        keyPtr_ = key;
        valuePtr_ = value;
        InitKVBuffer(constInfo_.n2Size, constInfo_.blockSize, constInfo_.dSize, keyGm_, key,
                     constInfo_.keyStrides.bnStride, constInfo_.keyStrides.n2Stride);
        InitKVBuffer(constInfo_.n2Size, constInfo_.blockSize, constInfo_.dSize, valueGm_, value,
                     constInfo_.valueStrides.bnStride, constInfo_.valueStrides.n2Stride);

        // MLA全量化dequantScale: Q per-token-head, KV per-tensor
        if (dequantScaleQuery != nullptr) {
            deScaleQGm_.SetGlobalBuffer((__gm__ float*)dequantScaleQuery);
        }
        if (dequantScaleKey != nullptr) {
            deScaleKGm_.SetGlobalBuffer((__gm__ float*)dequantScaleKey);
        }
        if (dequantScaleValue != nullptr) {
            deScaleVGm_.SetGlobalBuffer((__gm__ float*)dequantScaleValue);
        }
    }

    __aicore__ inline void InitQBuffer(uint32_t n2Size, uint32_t gSize, uint32_t headDim, FaGmTensorQ& qGmTensor,
                                       __gm__ uint8_t* gm)
    {
        qGmTensor.gmTensor.SetGlobalBuffer((__gm__ Q_T*)gm);
        if constexpr (GmLayoutParams<Q_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_TND) {
            // TND: 按累积T索引
            qGmTensor.offsetCalculator.Init(n2Size, gSize, headDim, *this->qSeqParserPtr_);
        } else { // BSNGD/BNGSD: 按batch的s1维度
            qGmTensor.offsetCalculator.Init(constInfo_.bSize, n2Size, gSize, constInfo_.s1Size, headDim,
                                            *this->qSeqParserPtr_);
        }
    }

    __aicore__ inline void InitKVBuffer(uint32_t n2Size, uint32_t kvCacheBlockSize, uint32_t headDim,
                                        FaGmTensorKV& kvGmTensor, __gm__ uint8_t* gm, uint64_t bnStrides,
                                        uint64_t n2Strides)
    {
        kvGmTensor.gmTensor.SetGlobalBuffer((__gm__ KV_T*)gm);
        if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_BNBD) {
            kvGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm_,
                                             constInfo_.maxBlockNumPerBatch, bnStrides, n2Strides);
        } else if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_PA_NZ) {
            constexpr uint32_t d0 = 32 / sizeof(KV_T);
            uint32_t d1 = headDim / d0;
            kvGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, d1, d0, blockTableGm_,
                                             constInfo_.maxBlockNumPerBatch, bnStrides, n2Strides);
        } else { // GM_KV_PA_BBND
            kvGmTensor.offsetCalculator.Init(n2Size, kvCacheBlockSize, headDim, blockTableGm_,
                                             constInfo_.maxBlockNumPerBatch, bnStrides, n2Strides);
        }
    }

    __aicore__ inline void InitCrossCoreSync() {}

    __aicore__ inline void UnInitCrossCoreSync()
    {
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSS_CORE_SYNC_C1_V1_BUFFER_0);
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(CROSS_CORE_SYNC_C2_V2_BUFFER_0);
    }

    __aicore__ inline void AllocEventID() {}
    __aicore__ inline void FreeEventID() {}

    // FP8 NZ uses 32-byte K blocks and 32-row source alignment.
    __aicore__ inline void LoadOperand(const LocalTensor<INPUT_T>& dst, const LocalTensor<INPUT_T>& src, uint32_t rows,
                                       uint32_t cols, bool transpose, uint32_t srcRows = 0U)
    {
        LoadData2DParamsV2 p;
        p.mStartPosition = 0;
        p.kStartPosition = 0;
        p.ifTranspose = transpose;
        p.mStep = (rows + 15U) / 16U;
        p.kStep = (cols + 31U) / 32U;
        p.srcStride = ((srcRows == 0U ? rows : srcRows) + 31U) / 32U * 2U;
        p.dstStride = transpose ? (cols + 15U) / 16U : p.mStep;
        LoadData(dst, src, p);
    }

    // Full default tile: interleave two independent accumulators across K.
    // K按(192x128)子块流水搬运: 子块copy->load走KV_SUB_SYNC专用id链(见CopyKeySubTileAsync),
    // 6条链并行, copy(t+LEAD)与load(t)/Mmad(t)重叠, 首个Mmad只等一个子块的拷贝;
    // 槽位mutex为任务级, 由Mm1MatmulK持有(首子块copy前Lock/末子块copy后Unlock)
    __aicore__ inline void Mm1FullTile(const LocalTensor<INPUT_T>& qCache, const LocalTensor<INPUT_T>& kv,
                                       const LocalTensor<T>& cL0Tensor, RunInfoX& runInfo)
    {
        // 前LEAD个子块通常已由上一任务尾部预取; 仅首个任务(无上一任务)在此补发
        if (unlikely(runInfo.subTilePrefetchedCnt == 0U)) {
#pragma unroll
            for (uint32_t p = 0; p < KEY_COPY_LEAD; ++p) {
                CopyKeySubTileAsync(kv, runInfo, (p >> 1) * 192U, (p & 1U) * 128U, 192U, 128U, 256U, p);
            }
        }
#pragma unroll
        for (uint32_t t = 0; t < KV_SUB_SYNC_CNT; ++t) {
            const uint32_t nt = t + KEY_COPY_LEAD;
            if (nt < KV_SUB_SYNC_CNT) {
                // 提前发LEAD个子块的copy, 与本子块load/Mmad并行
                CopyKeySubTileAsync(kv, runInfo, (nt >> 1) * 192U, (nt & 1U) * 128U, 192U, 128U, 256U, nt);
            }
            const uint32_t k = t >> 1;
            const uint32_t ni = t & 1U;
            const uint32_t subId = KV_SUB_SYNC_ID0 + t;
            const uint32_t bL0BufId = L0B_BUFFER_ID0 + l0ABSlot_;
            auto aL0Tensor = qCache[k * 192U * 64U];
            auto bL0Tensor = l0BBuffers_[l0ABSlot_ * BUFFER_SIZE_BYTE_32K].template ReinterpretCast<INPUT_T>();
            // 子块id: MTE1等copy(t)落地; L0B槽锁等Mmad释放该L0B槽
            Mutex::Lock<PIPE_MTE1>(subId);
            Mutex::Lock<PIPE_MTE1>(bL0BufId);
            LoadOperand(bL0Tensor, kv[k * 192U * 256U + ni * 128U * 32U], 128U, 192U, false, 256U);
            Mutex::Unlock<PIPE_MTE1>(bL0BufId);
            Mutex::Unlock<PIPE_MTE1>(subId);
            Mutex::Lock<PIPE_M>(bL0BufId);
            MmadParams mp;
            mp.m = 64U;
            mp.n = 128U;
            mp.k = 192U;
            mp.cmatrixInitVal = k == 0U;
            mp.cmatrixSource = false;
            mp.unitFlag = 0;
            Mmad(cL0Tensor[ni * 128U * 64U], aL0Tensor, bL0Tensor, mp);
            Mutex::Unlock<PIPE_M>(bL0BufId);
            l0ABSlot_ ^= 1U;
        }
    }

    // QK: three equal K=192 blocks, Q resident across the full S2 loop.
    // MTE1 fills the alternate B slot while Cube consumes the current slot.
    // K的GM->L1搬运下沉至此: 子块流水见Mm1FullTile/CopyKeySubTileAsync;
    // 槽位mutex为任务级: 首子块copy前Lock(等3任务前bmm2读完V释放), 末子块copy后Unlock,
    // bmm2侧Lock槽位即等本任务全部子块copy落地(V就绪语义不变)
    __aicore__ inline void Mm1MatmulK(const LocalTensor<INPUT_T>& qL1Tensor, const LocalTensor<INPUT_T>& kvL1Tensor,
                                      const LocalTensor<T>& cL0Tensor, RunInfoX& runInfo, bool first, bool last)
    {
        static_assert(mBaseSize * baseK <= BUFFER_SIZE_BYTE_32K);
        static_assert(baseN * baseK <= BUFFER_SIZE_BYTE_32K);
        // K子块序号t = n*kLoops + k 恒小于KV_SUB_SYNC_CNT, subId无需取模; 此处静态固化该前提
        static_assert((dBaseSize / baseK) * (s2BaseSize / baseN) <= KV_SUB_SYNC_CNT,
                      "K sub-tile count must fit KV_SUB_SYNC id chain");
        auto qCache = l0ABuffers_.template ReinterpretCast<INPUT_T>();
        const uint32_t mSize = runInfo.actMSize;
        const uint32_t nSize = runInfo.actSingleLoopS2Size;
        if (first) {
            Mutex::Lock<PIPE_MTE1>(L0A_BUFFER_ID0);
            LoadOperand(qCache, qL1Tensor, mSize, dBaseSize, false);
            Mutex::Unlock<PIPE_MTE1>(L0A_BUFFER_ID0);
            Mutex::Lock<PIPE_M>(L0A_BUFFER_ID0);
        }
        Mutex::Lock<PIPE_MTE2>(KV_L1_BUFFER_ID0 + runInfo.kvL1BufId);
        if (likely(mSize == mBaseSize && nSize == s2BaseSize)) {
            Mm1FullTile(qCache, kvL1Tensor, cL0Tensor, runInfo);
        } else {
            // M 方向按 cube 基块 16 对齐
            const uint32_t mAligned = (mSize + 15U) >> 4 << 4;
            // N 方向按 L0B 的 C0=32 对齐(fp8/hif8 的分形基块)
            const uint32_t nAligned = (nSize + 31U) >> 5 << 5;
            const uint32_t kLoops = dBaseSize / baseK;
            const uint32_t nLoops = (nSize + baseN - 1U) / baseN;
            const uint32_t subCnt = nLoops * kLoops; // 子块序号t = n*kLoops + k, ≤ KV_SUB_SYNC_CNT
            // 前LEAD个子块通常已由上一任务尾部预取; 仅首个任务在此补发(尾n块的tileN取实际剩余列数)
            if (unlikely(runInfo.subTilePrefetchedCnt == 0U)) {
#pragma unroll
                for (uint32_t p = 0; p < KEY_COPY_LEAD; ++p) {
                    const uint32_t nP = p / kLoops;
                    const uint32_t tileNP = nP == (nLoops - 1U) ? nSize - nP * baseN : baseN;
                    CopyKeySubTileAsync(kvL1Tensor, runInfo, (p % kLoops) * baseK, nP * baseN, baseK, tileNP, nAligned,
                                        p);
                }
            }
            for (uint32_t t = 0; t < subCnt; ++t) {
                const uint32_t nt = t + KEY_COPY_LEAD;
                if (nt < subCnt) {
                    // 提前发LEAD个子块的copy, 与本子块load/Mmad并行
                    const uint32_t nNext = nt / kLoops;
                    const uint32_t kNext = nt % kLoops;
                    const uint32_t tileNNext = nNext == (nLoops - 1U) ? nSize - nNext * baseN : baseN;
                    CopyKeySubTileAsync(kvL1Tensor, runInfo, kNext * baseK, nNext * baseN, baseK, tileNNext, nAligned,
                                        nt);
                }
                const uint32_t n = t / kLoops;
                const uint32_t k = t % kLoops;
                const uint32_t tileN = n == (nLoops - 1U) ? nSize - n * baseN : baseN;
                const uint32_t cL0Offset = n * baseN * mAligned;
                const uint32_t subId = KV_SUB_SYNC_ID0 + t;
                const uint32_t bL0BufId = L0B_BUFFER_ID0 + l0ABSlot_;
                auto aL0Tensor = qCache[k * baseK * mAligned];
                auto bL0Tensor = l0BBuffers_[l0ABSlot_ * BUFFER_SIZE_BYTE_32K].template ReinterpretCast<INPUT_T>();
                // 子块id: MTE1等copy(t)落地; L0B槽锁等Mmad释放该L0B槽
                Mutex::Lock<PIPE_MTE1>(subId);
                Mutex::Lock<PIPE_MTE1>(bL0BufId);
                // kv 偏移: [D块][n块][C0=32] 排布
                LoadOperand(bL0Tensor, kvL1Tensor[k * baseK * nAligned + n * baseN * 32U], tileN, baseK, false, nSize);
                Mutex::Unlock<PIPE_MTE1>(bL0BufId);
                Mutex::Unlock<PIPE_MTE1>(subId);
                Mutex::Lock<PIPE_M>(bL0BufId);
                MmadParams mmadParams;
                mmadParams.m = mSize == 1U ? 16U : mSize; // m=1 时按 cube 基块 16 补足
                mmadParams.n = tileN;
                mmadParams.k = baseK;
                mmadParams.cmatrixInitVal = k == 0U;
                mmadParams.cmatrixSource = false;
                mmadParams.unitFlag = 0;
                Mmad(cL0Tensor[cL0Offset], aL0Tensor, bL0Tensor, mmadParams);
                Mutex::Unlock<PIPE_M>(bL0BufId);
                l0ABSlot_ ^= 1U;
            }
        }
        Mutex::Unlock<PIPE_MTE2>(KV_L1_BUFFER_ID0 + runInfo.kvL1BufId);
        if (last) {
            Mutex::Unlock<PIPE_M>(L0A_BUFFER_ID0);
        }
    }

    // PV: four N=128 blocks at K=256 fill the 32 KiB B slots.
    // P is loaded once and protected across all four Mmad instructions.
    __aicore__ inline void Mm2MatmulN(const LocalTensor<INPUT_T>& pL1Tensor, const LocalTensor<INPUT_T>& vL1Tensor,
                                      const LocalTensor<T>& cL0Tensor, uint32_t kSize, uint32_t mSize)
    {
        // C2只算实际M行: L0C的M方向按16行分形落位(不满16也占满一个分形),
        // 因此各n块的L0C偏移必须用mAligned; L0A加载行数与Mmad的m用实际值(与Mm1MatmulK一致)
        const uint32_t mAligned = (mSize + 15U) >> 4 << 4;
        auto aL0Tensor = l0ABuffers_[mBaseSize * dBaseSize].template ReinterpretCast<INPUT_T>();
        Mutex::Lock<PIPE_MTE1>(L0A_BUFFER_ID1);
        // P的L1布局恒定按mBaseSize行落位(vec侧写出dstStride=mBaseSize-actVecMSize, 与实际M无关),
        // 故取32列块的跨距必须用srcRows=mBaseSize, 否则mSize<32时跨距算小, 后续K块读错位置
        LoadOperand(aL0Tensor, pL1Tensor, mSize, kSize, false, mBaseSize);
        Mutex::Unlock<PIPE_MTE1>(L0A_BUFFER_ID1);
        Mutex::Lock<PIPE_M>(L0A_BUFFER_ID1);
        // N(V的head dim)按 baseN 切块, K 方向按 C0=32 对齐
        const uint32_t nLoops = dVBaseSize / baseN;
        const uint32_t kAligned = (kSize + 31U) >> 5 << 5;
#pragma unroll
        for (uint32_t n = 0; n < nLoops; ++n) {
            const uint32_t bL0BufId = L0B_BUFFER_ID0 + l0ABSlot_;
            auto bL0Tensor = l0BBuffers_[l0ABSlot_ * BUFFER_SIZE_BYTE_32K].template ReinterpretCast<INPUT_T>();
            Mutex::Lock<PIPE_MTE1>(bL0BufId);
            LoadOperand(bL0Tensor, vL1Tensor[n * baseN * kAligned], kAligned, baseN, true);
            Mutex::Unlock<PIPE_MTE1>(bL0BufId);
            Mutex::Lock<PIPE_M>(bL0BufId);
            MmadParams mmadParams;
            mmadParams.m = mSize == 1U ? 16U : mSize; // m=1 时按 cube 基块 16 补足
            mmadParams.n = baseN;
            mmadParams.k = kSize;
            mmadParams.cmatrixInitVal = true;
            mmadParams.cmatrixSource = false;
            mmadParams.unitFlag = 0;
            Mmad(cL0Tensor[n * mAligned * baseN], aL0Tensor, bL0Tensor, mmadParams);
            Mutex::Unlock<PIPE_M>(bL0BufId);
            l0ABSlot_ ^= 1U;
        }
        Mutex::Unlock<PIPE_M>(L0A_BUFFER_ID1);
    }

    // rope方案A: 整维拷贝q(含rope, D=576)到L1 NZ布局
    __aicore__ inline void CopyQueryTile(const LocalTensor<Q_T>& dstTensor, RunInfoX& runInfo)
    {
        uint32_t dstStride = (runInfo.actMSize + 31) >> 5 << 5;
        FaL1Tensor<Q_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = dstStride};

        GmCoordGs1Merge gmCoord{.bIdx = runInfo.bIdx,
                                .n2Idx = runInfo.realN2Idx,
                                .gS1Idx = runInfo.gS1Idx,
                                .dIdx = 0,
                                .gS1DealSize = runInfo.actMSize,
                                .dDealSize = constInfo_.dSize};
        copyQueryGmToL1_(l1Tensor, queryGm_, gmCoord);
    }

    // rope方案A: 按切分子块拷贝k(含rope)到L1 NZ布局
    // (dOffset, nOffset)为子块起始, dTileSize x nTileSize为子块大小;
    // rowCount保持整块K的n向对齐stride, 子块落位与整块NZ布局一致(供bmm2复用V)
    __aicore__ inline void CopyKeySubTile(const LocalTensor<KV_T>& dstTensor, RunInfoX& runInfo, uint32_t dOffset,
                                          uint32_t nOffset, uint32_t dTileSize, uint32_t nTileSize, uint32_t rowCount)
    {
        FaL1Tensor<KV_T, L1Format::NZ> l1Tensor{.tensor = dstTensor, .rowCount = rowCount};

        GmKvCoord gmCoord{.bIdx = runInfo.bIdx,
                          .n2Idx = runInfo.n2Idx,
                          .s2Idx = runInfo.s2Idx + nOffset,
                          .dIdx = dOffset,
                          .s2DealSize = nTileSize,
                          .dDealSize = dTileSize};
        copyKvGmToL1_(l1Tensor, keyGm_, gmCoord);
    }

    // 发起一个K子块的GM->L1搬运: 子块id交替链的MTE2侧(Lock等上一链消费者load释放, Unlock通知load可载)
    // dst指针落位 = dOffset*nAligned + nOffset*32, 与LoadOperand取数偏移一致(整块NZ布局的切片);
    // 调用后立即返回, 不等落地(由load侧Lock同id等待)
    __aicore__ inline void CopyKeySubTileAsync(const LocalTensor<INPUT_T>& kvL1Tensor, RunInfoX& runInfo,
                                               uint32_t dOffset, uint32_t nOffset, uint32_t dTileSize,
                                               uint32_t nTileSize, uint32_t nAligned, uint32_t subIdx)
    {
        const uint32_t subId = KV_SUB_SYNC_ID0 + subIdx; // subIdx < KV_SUB_SYNC_CNT, 调用方static_assert保证
        Mutex::Lock<PIPE_MTE2>(subId);
        CopyKeySubTile(kvL1Tensor[dOffset * nAligned + nOffset * 32U], runInfo, dOffset, nOffset, dTileSize, nTileSize,
                       nAligned);
        Mutex::Unlock<PIPE_MTE2>(subId);
    }

    // C方案: 任务尾部预取下一任务的前KEY_COPY_LEAD个K子块(各24KB)到下一任务将要使用的L1槽位,
    // 下一任务Mm1FullTile/Mm1MatmulK据此跳过这些子块的重复搬运(subTilePrefetchedCnt);
    // 安全性: 目标槽位(loop+1)%L1_KV_BUFCNT的上一消费者bmm2(loop-2)已在ExecuteTask(loop-1)释放,
    // 本预取的MTE2 get排在bmm2的MTE1 rls之后, 不会覆盖在途V;
    // 子块id取KV_SUB_SYNC_ID0+0/1, 与下一任务t=0/1的MTE1 load天然配对, id链收支平衡
    __aicore__ inline void IterateKeySubTilePreload(RunInfoX& runInfo)
    {
        const uint32_t kvBufId = runInfo.loop % L1_KV_BUFCNT;
        const uint32_t nSize = runInfo.actSingleLoopS2Size;
        // 与Mm1MatmulK通用路径(N方向按C0=32对齐)同式; 全子块路径(nSize==s2BaseSize)下同值
        const uint32_t nAligned = (nSize + 31U) >> 5 << 5;
        LocalTensor<KV_T> kL1Tensor = l1KvBuffers_[kvBufId * L1_KV_BUF_BYTES].template ReinterpretCast<KV_T>();
        Mutex::Lock<PIPE_MTE2>(KV_L1_BUFFER_ID0 + kvBufId);
        if (likely(runInfo.actMSize == mBaseSize && nSize == s2BaseSize)) {
            // 与Mm1FullTile prologue同布局: 子块p = (d=(p>>1)*baseK, n=(p&1)*baseN)
#pragma unroll
            for (uint32_t p = 0; p < KEY_COPY_LEAD; ++p) {
                CopyKeySubTileAsync(kL1Tensor, runInfo, (p >> 1) * baseK, (p & 1U) * baseN, baseK, baseN, nAligned, p);
            }
        } else {
            // 与Mm1MatmulK通用路径同布局: 子块序号t = n*kLoops + k
            static_assert(dBaseSize / baseK >= KEY_COPY_LEAD, "K sub-tile count must cover prefetch depth");
            const uint32_t kLoops = dBaseSize / baseK;
            const uint32_t nLoops = (nSize + baseN - 1U) / baseN;
#pragma unroll
            for (uint32_t p = 0; p < KEY_COPY_LEAD; ++p) {
                const uint32_t nP = p / kLoops;
                const uint32_t tileNP = nP == (nLoops - 1U) ? nSize - nP * baseN : baseN;
                CopyKeySubTileAsync(kL1Tensor, runInfo, (p % kLoops) * baseK, nP * baseN, baseK, tileNP, nAligned, p);
            }
        }
        Mutex::Unlock<PIPE_MTE2>(KV_L1_BUFFER_ID0 + kvBufId);
        runInfo.subTilePrefetchedCnt = KEY_COPY_LEAD;
    }

    // MLA中V = K_nope, bmm2复用K的L1 buffer, 无需独立搬运V

    // Q预加载: 仅MTE2发起Q(含rope, D=576)拷贝到L1 NZ布局
    // 启动首任务(loop==0): 与首任务K同拍发出, 压缩启动期;
    // 换Q块边界: 在上块最后一次bmm1释放MTE1(Q)锁并轮转qL1BufId_之后调用, 预取写新槽与在途读无冲突
    __aicore__ inline void IterateQPreload(RunInfoX& runInfo)
    {
        LocalTensor<Q_T> qL1Tensor = l1QBuffers_[qL1BufId_ * L1_Q_BUF_BYTES].template ReinterpretCast<Q_T>();
        Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId_);
        CopyQueryTile(qL1Tensor, runInfo);
        Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId_);
        runInfo.qPreloaded = true;
    }

    __aicore__ inline void IterateBmm1(RunInfoX& runInfo, bool qPreloaded = false)
    {
        // UB_MM1_RES_BUFCNT == 1：只有唯一 UB slot，跨核同步 ID 也随之固定，无需轮转
        static_assert(UB_MM1_RES_BUFCNT == 1U, "rotation removed: UB_MM1_RES_BUFCNT must stay 1");
        LocalTensor<T> mm1ResUbTensor = ubMmResBuffers_[0].template ReinterpretCast<T>();
        constexpr uint32_t mmSyncIdx = CROSS_CORE_SYNC_C1_V1_BUFFER_0;

        // 等待AIV释放UB bmm1 result slot的同步下移到Fixpipe之前(见IterateBmm1Internal):
        // 该等待只约束Fixpipe写UB, 不能挡住本轮Mmad发射, 否则bmm1(本轮)无法与vec1(上轮)重叠
        IterateBmm1Internal(mm1ResUbTensor, runInfo, qPreloaded, mmSyncIdx);

        // 通知AIV bmm1 result已就绪
        CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmSyncIdx);
    }

    // qPreloaded: Q已由IterateQPreload提前发起MTE2, 跳过重复拷贝, 仅锁MTE1
    // mmSyncIdx: bmm1 result slot对应的跨核同步ID, 仅在Fixpipe写UB前等待
    __aicore__ inline void IterateBmm1Internal(LocalTensor<T>& mm1ResUbTensor, RunInfoX& runInfo, bool qPreloaded,
                                               uint32_t mmSyncIdx)
    {
        // MLA全量化bmm1(rope方案A): Q[64,576] @ K[576,256]单次matmul
        // Q(含rope)首次全载L1，后续s2循环复用
        LocalTensor<Q_T> qL1Tensor = l1QBuffers_[qL1BufId_ * L1_Q_BUF_BYTES].template ReinterpretCast<Q_T>();
        if (unlikely(runInfo.isFirstS2Loop)) {
            if (!qPreloaded) {
                Mutex::Lock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId_);
                CopyQueryTile(qL1Tensor, runInfo);
                Mutex::Unlock<PIPE_MTE2>(Q_L1_BUFFER_ID0 + qL1BufId_);
            }
            Mutex::Lock<PIPE_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId_);
        }

        // 加载当前轮的K(含rope)到L1: GM->L1搬运已下沉到Mm1MatmulK内按切分子块流水执行,
        // 子块copy->load走KV_SUB_SYNC专用id链, copy(t+1)与load(t)/Mmad(t)并行
        uint32_t kvBufId = runInfo.loop % L1_KV_BUFCNT;
        runInfo.kvL1BufId = kvBufId;
        uint32_t s2CurSize = runInfo.actSingleLoopS2Size;
        LocalTensor<KV_T> kL1Tensor = l1KvBuffers_[kvBufId * L1_KV_BUF_BYTES].template ReinterpretCast<KV_T>();
        {
            // MatMul: Q[64,576] @ K[576,256], K维含rope(方案A单次matmul)
            Mutex::Lock<PIPE_M>(L0C_BUFFER_ID0 + l0cBufId_);
            LocalTensor<T> l0CSubTensor = l0CBuffers_[l0cBufId_ * L0C_BUF_BYTES].template ReinterpretCast<T>();
            Mm1MatmulK(qL1Tensor, kL1Tensor, l0CSubTensor, runInfo, runInfo.isFirstS2Loop, runInfo.isLastS2Loop);

            Mutex::Unlock<PIPE_M>(L0C_BUFFER_ID0 + l0cBufId_);
            Mutex::Lock<PIPE_FIX>(L0C_BUFFER_ID0 + l0cBufId_);

            // 等AIV释放UB bmm1 result slot: 只约束Fixpipe写UB, 放在Mmad之后使本轮bmm1的
            // 矩阵乘可与AIV上一轮的vec1并行, 而Fixpipe仍在vec消费完该slot后才落地
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mmSyncIdx);
            FixpipeMm1(mm1ResUbTensor, l0CSubTensor, runInfo, s2CurSize);

            Mutex::Unlock<PIPE_FIX>(L0C_BUFFER_ID0 + l0cBufId_);
            l0cBufId_ = (l0cBufId_ + 1) % L0C_BUFCNT;
        }
        // K的槽位锁由Mm1MatmulK在全部子块copy入队后释放, bmm2锁槽位即等V就绪, 允许复用读取

        if (unlikely(runInfo.isLastS2Loop)) {
            Mutex::Unlock<PIPE_MTE1>(Q_L1_BUFFER_ID0 + qL1BufId_);
            qL1BufId_ = (qL1BufId_ + 1) % L1_Q_BUFCNT;
        }
    }

    __aicore__ inline void FixpipeMm1(const LocalTensor<T>& dstTensor, const LocalTensor<T>& l0C, RunInfoX& runInfo,
                                      uint32_t s2RealSize)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        fixpipeParams.nSize =
            (s2RealSize + FIXPIPE_ALIGN_ELEMENT_CNT - 1) / FIXPIPE_ALIGN_ELEMENT_CNT * FIXPIPE_ALIGN_ELEMENT_CNT;
        fixpipeParams.mSize = (runInfo.actMSize + 1) >> 1 << 1;
        fixpipeParams.srcStride = (runInfo.actMSize + L0C_FRACTAL_H - 1) / L0C_FRACTAL_H * L0C_FRACTAL_H;
        fixpipeParams.dstStride = s2BaseSize;
        fixpipeParams.dualDstCtl = 1;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;

        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(dstTensor, l0C, fixpipeParams);
    }

    __aicore__ inline void IterateBmm2(RunInfoX& runInfo)
    {
        // MLA全量化bmm2: P @ V_nope, V复用K的nope部分(MLA中V=K_nope)

        // UB_MM2_RES_BUFCNT == 1：只有唯一 UB slot，跨核同步 ID 也随之固定，无需轮转
        static_assert(UB_MM2_RES_BUFCNT == 1U, "rotation removed: UB_MM2_RES_BUFCNT must stay 1");
        constexpr uint32_t mm2SyncIdx = CROSS_CORE_SYNC_C2_V2_BUFFER_0;

        // a. 等待AIV vec1通知L1 P就绪
        uint32_t pL1BufId = runInfo.loop % L1_P_BUFCNT;
        uint32_t v1c2CrossCoreSyncIdx = CROSS_CORE_SYNC_V1_C2_P_READY_0 + pL1BufId;
        CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_MTE1>(v1c2CrossCoreSyncIdx);
        LocalTensor<INPUT_T> pL1Tensor =
            l1PBuffers_[pL1BufId * L1_KV_BUF_BYTES + 512U * s2BaseSize].template ReinterpretCast<INPUT_T>();

        // b. 如果bmm2写UB: 等AIV vec2释放UB bmm2 result对应slot的同步下移到Fixpipe之前,
        //    避免挡住本轮bmm2的Mmad发射(该等待只约束Fixpipe写UB slot)

        // c. K复用: MLA中V = K_nope, bmm2复用bmm1加载的K buffer
        //    直接使用bmm1加载/预取时记录的buffer id, 不做轮转推算
        uint32_t kvReuseBufId = runInfo.kvL1BufId;
        LocalTensor<KV_T> vL1Tensor = l1KvBuffers_[kvReuseBufId * L1_KV_BUF_BYTES].template ReinterpretCast<KV_T>();
        Mutex::Lock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + kvReuseBufId);

        // d. L0C + Matmul
        Mutex::Lock<PIPE_M>(L0C_BUFFER_ID0 + l0cBufId_);
        LocalTensor<T> l0CSubTensor = l0CBuffers_[l0cBufId_ * L0C_BUF_BYTES].template ReinterpretCast<T>();
        Mm2MatmulN(pL1Tensor, vL1Tensor, l0CSubTensor, runInfo.actSingleLoopS2Size, runInfo.actMSize);

        Mutex::Unlock<PIPE_M>(L0C_BUFFER_ID0 + l0cBufId_);
        Mutex::Lock<PIPE_FIX>(L0C_BUFFER_ID0 + l0cBufId_);

        // e. 释放K的MTE1锁, 允许下一轮bmm1复用加载K
        Mutex::Unlock<PIPE_MTE1>(KV_L1_BUFFER_ID0 + kvReuseBufId);

        // f. Fixpipe: 写bmm2 result到UB对应slot (写前才等vec2释放该slot)
        LocalTensor<T> mm2ResUbTensor =
            ubMmResBuffers_[UB_MM1_RES_BUFCNT * UB_MM1_RES_BUF_BYTES].template ReinterpretCast<T>();
        if constexpr (BMM2_TOUB) {
            CrossCoreWaitFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mm2SyncIdx);
        }
        FixpipeMm2(mm2ResUbTensor, l0CSubTensor, runInfo);

        // g. 释放L0C
        Mutex::Unlock<PIPE_FIX>(L0C_BUFFER_ID0 + l0cBufId_);
        l0cBufId_ = (l0cBufId_ + 1) % L0C_BUFCNT;

        // h. 通知AIV bmm2 result对应slot已就绪
        if constexpr (BMM2_TOUB) {
            CrossCoreSetFlag<CROSS_CORE_SYNC_MODE, PIPE_FIX>(mm2SyncIdx);
        }
    }

    template <typename DST_TENSOR_T>
    __aicore__ inline void FixpipeMm2(const DST_TENSOR_T& dstTensor, const LocalTensor<T>& l0C, RunInfoX& runInfo)
    {
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
        if constexpr (BMM2_TOUB) {
            fixpipeParams.nSize = ((uint32_t)constInfo_.dSizeV + 7) >> 3 << 3;
        } else {
            fixpipeParams.nSize = constInfo_.dSizeV;
        }
        // mSize给实际行数(同FixpipeMm1, dualDstCtl=1按M对半分核); srcStride是L0C的分形行跨度,
        // 单位为一个分形行(16元素), 必须是16的倍数
        fixpipeParams.mSize = (runInfo.actMSize + 1) >> 1 << 1;
        fixpipeParams.srcStride = (runInfo.actMSize + 15) >> 4 << 4;
        if constexpr (BMM2_TOUB) {
            fixpipeParams.dstStride = ((uint32_t)dVBaseSize + 15) >> 4 << 4;
        } else {
            fixpipeParams.dstStride = (uint32_t)constInfo_.dSizeV;
        }
        fixpipeParams.dualDstCtl = 1;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        Fixpipe<T, T, BMM2_FIXPIPE_CONFIG>(dstTensor, l0C, fixpipeParams);
    }
};

// AIV编译单元使用的Cube空壳: kernel在AIC分支外不会实例化Cube接口, 仅需类型/常量成员
template <typename INPUT_T, typename T, LayOutTypeEnum layout = LayOutTypeEnum::LAYOUT_TND,
          S1TemplateType s1TemplateType = S1TemplateType::Aligned64,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned576,
          DTemplateType dVTemplateType = DTemplateType::Aligned512, uint8_t KvLayoutType = 0, bool useDn = false,
          bool bmm2Write2Ub = true, bool splitD = false>
class QuantFlashMlaBlockCubeFp8Dummy {
public:
    static constexpr uint32_t mBaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType;
    static constexpr LayOutTypeEnum LAYOUT = layout;
    static constexpr bool PAGE_ATTENTION = true;
    static constexpr bool BMM2_TOUB = bmm2Write2Ub;
    static constexpr bool USE_DN = useDn;
    static constexpr bool SPLITD = splitD;

    static constexpr bool isFp8 = IsSameType<INPUT_T, fp8_e5m2_t>::value || IsSameType<INPUT_T, fp8_e4m3fn_t>::value ||
                                  IsSameType<INPUT_T, hifloat8_t>::value;
    using Q_T = INPUT_T;
    using KV_T = INPUT_T;
    using MM_T = T;
    using ConstInfoX = QfmlaConstInfo;
    using QSeqParserType = ActualSeqLensParser<ActualSeqLensMode::ACCUM, int32_t, true>;
    using KvSeqParserType = ActualSeqLensParser<ActualSeqLensMode::BY_BATCH, int32_t>;
    __aicore__ inline QuantFlashMlaBlockCubeFp8Dummy(ConstInfoX& constInfo){};

    __aicore__ inline void InitCubeBlock(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                         __gm__ uint8_t* blockTable, __gm__ uint8_t* dequantScaleQuery,
                                         __gm__ uint8_t* dequantScaleKey, __gm__ uint8_t* dequantScaleValue,
                                         QSeqParserType& qParser, KvSeqParserType& kvParser)
    {}
    __aicore__ inline void InitCrossCoreSync() {}
    __aicore__ inline void UnInitCrossCoreSync() {}
    __aicore__ inline void InitBuffers() {}
    __aicore__ inline void AllocEventID() {}
    __aicore__ inline void FreeEventID() {}
    __aicore__ inline void IterateQPreload(RunInfoX& runInfo) {}
    __aicore__ inline void IterateKeySubTilePreload(RunInfoX& runInfo) {}
    __aicore__ inline void IterateBmm1(RunInfoX& runInfo, bool qPreloaded = false) {}
    __aicore__ inline void IterateBmm2(RunInfoX& runInfo) {}
};

} // namespace BaseApi
#endif // QUANT_FLASH_MLA_BLOCK_CUBE_FP8_H_
