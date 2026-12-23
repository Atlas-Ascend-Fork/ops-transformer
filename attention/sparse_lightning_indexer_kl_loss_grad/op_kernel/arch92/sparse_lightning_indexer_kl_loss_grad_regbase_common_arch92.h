/* *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
  */

/* !
 * \file sparse_lightning_indexer_kl_loss_grad_regbase_common_arch92.h
 * \brief
 */

#ifndef SPARSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_REGBASE_COMMON_ARCH92_H
#define SPARSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_REGBASE_COMMON_ARCH92_H

#include "../../../common/op_kernel/buffers_policy.h"
using namespace fa_base_matmul;

namespace Slig {
// Inspect the previous tile without consuming the next producer slot. Only the local cursor may advance.
template <typename T>
__aicore__ inline AscendC::LocalTensor<T> PreviousTile(
    BuffersPolicyDB<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> slots, uint32_t distance)
{
    return ((distance & 1U) ? slots.Get() : slots.GetPre()).template GetTensor<T>();
}
// The score producer alternates between two UB tiles. V6 can read any retained tile without advancing it.
class ScoreTileBuffers {
public:
    using Tile = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    __aicore__ inline void Init(BufferManager<BufferType::UB>& manager, uint32_t size)
    {
        ping_ = manager.template AllocBuffer<SyncType::CROSS_CORE_SYNC_BOTH, SyncMode::SET_WAIT_FLAG>(size);
        pong_ = manager.template AllocBuffer<SyncType::CROSS_CORE_SYNC_BOTH, SyncMode::SET_WAIT_FLAG>(size);
        ping_.template Init<IdSource::INTERNAL>();
        pong_.template Init<IdSource::INTERNAL>();
    }
    __aicore__ inline Tile& Get()
    {
        if (current_) {
            current_ = 0;
            return ping_;
        }
        current_ = 1;
        return pong_;
    }
    __aicore__ inline Tile& GetPre()
    {
        return Previous(0);
    }
    __aicore__ inline Tile& Previous(uint32_t distance)
    {
        return (current_ ^ (distance & 1U)) ? pong_ : ping_;
    }

private:
    Tile ping_;
    Tile pong_;
    uint32_t current_ = 0;
};
using ScoreBuffers = typename std::conditional<g_coreType == AscendC::AIV, ScoreTileBuffers,
                                               BuffersPolicyDB<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>>::type;
template <typename T>
__aicore__ inline LocalTensor<T> PreviousTile(ScoreTileBuffers& scores, uint32_t distance)
{
    return scores.Previous(distance).template GetTensor<T>();
}
} // namespace Slig

static constexpr uint32_t VEC_SY_BASESIZE = 128;
static constexpr uint32_t VEC_P_BASESIZE = 128;
enum class SLILayout {
    BSND = 0,
    TND = 1
};

enum class SLISparseMode {
    DefaultMask = 0,
    RightDown = 3
};

constexpr uint32_t L0_MAX_SIZE = 64 * 1024;
constexpr uint32_t L1_MAX_SIZE = 512 * 1024;
constexpr uint32_t ARCH92_UB_BYTES = 384 * 1024;
constexpr uint32_t ARCH92_MAX_HEADS = 128;
constexpr uint32_t ARCH92_SY_RESULT_BYTES = ARCH92_MAX_HEADS * VEC_SY_BASESIZE * sizeof(float);
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
constexpr uint32_t ARCH92_MM3_SLAB_BYTES = 64 * 1024;
#else
// Keep the MM3 ping/pong slabs at 4 KiB under dav_3510 simulation (256 KiB UB).
constexpr uint32_t ARCH92_MM3_SLAB_BYTES = 4 * 1024;
#endif
constexpr uint32_t SHARED_UB_MANAGER_SIZE = 2 * ARCH92_SY_RESULT_BYTES + 2 * ARCH92_MM3_SLAB_BYTES;
constexpr uint32_t ARCH92_GATHER_SCRATCH_BYTES = 8 * 1024;
constexpr uint32_t ARCH92_KEY_TILE_ELEMENTS = VEC_SY_BASESIZE * 128;
constexpr uint32_t ARCH92_GATHER_INDEX_BYTES = VEC_SY_BASESIZE * sizeof(int32_t);
constexpr uint32_t ARCH92_ROW_INDEX_BYTES = 2048 * sizeof(int32_t);
constexpr uint32_t ARCH92_SOFTMAX_BYTES = 2048 * sizeof(float);
constexpr uint32_t GRAD_PLANE_HEADS = ARCH92_MAX_HEADS / 2;
constexpr uint32_t GRAD_ROW_CAPACITY = ARCH92_SOFTMAX_BYTES / sizeof(float);
constexpr uint32_t ARCH92_VECTOR_UB_BYTES =
    ARCH92_GATHER_SCRATCH_BYTES + ARCH92_GATHER_INDEX_BYTES + ARCH92_SOFTMAX_BYTES + (64 + 32) * 1024 + 3 * 512 + 64;
static_assert(SHARED_UB_MANAGER_SIZE + ARCH92_VECTOR_UB_BYTES <= ARCH92_UB_BYTES,
              "arch92 UB allocation exceeds 384 KiB");
static_assert(SHARED_UB_MANAGER_SIZE + ARCH92_VECTOR_UB_BYTES - ARCH92_GATHER_INDEX_BYTES + ARCH92_ROW_INDEX_BYTES <=
                  ARCH92_UB_BYTES,
              "arch92 UB allocation with the row index cache exceeds 384 KiB");
constexpr uint32_t L0C_MAX_SIZE = 256 * 1024;
constexpr uint32_t CV_CORE_RATIO = 1;
constexpr uint32_t MODE_NUM_2 = 2;
constexpr uint32_t MODE_NUM_3 = 3;
constexpr uint32_t ALIGN_NUM_2 = 2;
constexpr uint32_t BLOCK_SINGLE_LEN = 16;

struct GatherParams {
    int32_t s2ProcessSize;
    int32_t dValue;
    int32_t dRopeValue;
    // topkIndex two line idx
    int64_t realS2Idx1;
    int64_t realS2Idx2;
    bool needGatherRope;
};

/* * @name 核内数据结构定义
 * @{
 */
struct SLIGradConstInfo {
    static constexpr uint32_t BUFFER_SIZE_BYTE_32 = 32;
    static constexpr uint32_t BUFFER_SIZE_BYTE_64 = 64;
    static constexpr uint32_t BUFFER_SIZE_BYTE_256 = 256;
    static constexpr uint32_t BUFFER_SIZE_BYTE_128 = 128;
    static constexpr uint32_t BUFFER_SIZE_BYTE_512 = 512;
    static constexpr uint32_t BUFFER_SIZE_BYTE_1K = 1024;
    static constexpr uint32_t BUFFER_SIZE_BYTE_2K = 2 * 1024;
    static constexpr uint32_t BUFFER_SIZE_BYTE_4K = 4 * 1024;
    static constexpr uint32_t BUFFER_SIZE_BYTE_8K = 8 * 1024;
    static constexpr uint32_t BUFFER_SIZE_BYTE_9K = 9 * 1024;
    static constexpr uint32_t BUFFER_SIZE_BYTE_11K = 11 * 1024;
    static constexpr uint32_t BUFFER_SIZE_BYTE_16K = 16 * 1024;
    static constexpr uint32_t BUFFER_SIZE_BYTE_32K = 32 * 1024;
    static constexpr uint32_t BUFFER_SIZE_BYTE_33K = 33 * 1024;
    static constexpr uint32_t BUFFER_SIZE_BYTE_64K = 64 * 1024;
    /* * \brief 核信息 */
    uint32_t aicIdx;
    uint32_t aivIdx;
    uint32_t subBlockIdx;
    /* * \brief metadata分核信息 */
    uint32_t totalNum;
    uint32_t formerCoreProcessNNum;
    uint32_t remainCoreProcessNNum;
    uint32_t remainCoreNum;
    uint32_t usedCoreNum;

    /* * \brief TilingData中的信息 */
    static constexpr uint32_t dSizeQueryIndex = 128;
    uint32_t bSize;
    uint32_t totalSize;
    uint32_t n2Size;     // 现阶段n2Size默认等于1
    uint32_t gSizeQuery; // 128或者64
    uint32_t gatherL1Slots;
    uint32_t gSizeQueryIndex;     // 64或者32
    uint32_t s1Size;              // 支持泛化
    uint32_t s2Size;              // 支持泛化
    uint32_t dSizeQuery;          // 默认不带Rope，固定等于512
    uint32_t dSizeQueryRope = 64; // Rope，固定等于64
    uint32_t kSize;               // 现阶段只支持2048
    uint32_t kSizeAlign128;
    uint32_t cmpRatio;
    int64_t totalCost;
    SLISparseMode sparseMode; // 0或者3
    float scaleValue;
    float pScaler;

    // 轴的乘积提取一些公共信息，减少scalar
    int32_t s2BaseSize;
    int32_t dSizeRope;
    int32_t gatherKeyDbNum;
    int32_t gatherKeyIndexDbNum;
    int32_t gatherKeySize;
    int32_t gatherKeyIndexSize;
    static constexpr int32_t sparseBlockSize = 1;

    int32_t gatherKBaseSize; // gather一次做的行数，一般128
    int32_t syKBaseSize;
    int32_t pKBaseSize;
    int64_t bmm3BaseOffset = 0;
    static constexpr uint32_t MAX_DETER_SCATTER_PLANES = 8;
    uint32_t deterScatterPlanes = MODE_NUM_2;
    uint64_t scatterPlaneElems = 0;
    __aicore__ inline bool UsesGradientResidual() const
    {
        return gSizeQueryIndex <= ARCH92_MAX_HEADS;
    }
    __aicore__ inline uint32_t GradientPlaneOffset() const
    {
        return (gSizeQueryIndex + BLOCK_SINGLE_LEN - 1) / BLOCK_SINGLE_LEN * BLOCK_SINGLE_LEN * VEC_P_BASESIZE;
    }
};

struct SLIGradRunInfo {
    uint32_t taskId;
    uint32_t taskIdMod2;
    uint32_t bIdx;
    uint32_t s1Idx;
    uint32_t t1Index;
    uint32_t t2Index;
    uint32_t kIdx;
    int64_t accumS1Idx;    // 当前循环累加的T1
    int64_t accumS2Idx;    // 当前循环累加的T2
    uint32_t actS1Size;    // 当前batch的S1Size
    uint32_t actS2Size;    // 当前batch的S2Size
    uint32_t cmpResidualK; // 当前s2方向压缩的残差
    uint32_t kBaseSize;    // k方向切分的基本块大小，在P和阶段
    uint32_t kRealSize;    // k切分之后的实际大小，在P和阶段
    uint32_t kTailSize;    // k切分之后的尾块大小，在P和阶段
    uint32_t kRealSizeAlign8;
    uint32_t kLoopTimes; // k方向的循环次数，在P和阶段

    uint32_t nBaseSizeP;
    uint32_t nRealSizeP;
    uint32_t nBaseSizeSY;
    uint32_t nRealSizeSY;
    uint32_t nIdxP;
    uint32_t nIdxSY;
    uint32_t nVecSize;

    // 存放一些offset，减少重复计算
    int32_t s2SparseLen;
    int32_t s2RealSize;
    int32_t s2BaseSize;
    int32_t s2LoopTimes;
    int32_t s2TailSize;
    int32_t s2CurSize;
    int32_t nIndexSize;
    int32_t firstNIndexSize;
    int32_t weightOffset;
    int32_t softmaxInputOffset;
    int32_t reduceSumOffset;

    // 根据bIdx、s1Idx算出的偏移
    int64_t queryTensorOffset = 0;
    int64_t queryRopeTensorOffset = 0;
    int64_t queryIndexTensorOffset = 0;
    int64_t topkGmBaseOffset = 0;
    bool isLastK = false;
    bool peakCorrection = false;
    uint32_t firstResidentReluTile;
};

__aicore__ inline int32_t MaxSliceReluSlots(uint32_t heads)
{
    if (heads <= 16) {
        return 16;
    }
    if (heads <= 32) {
        return 8;
    }
    if (heads <= 64) {
        return 4;
    }
    return MODE_NUM_2;
}

template <bool MultiSliceRelu>
__aicore__ inline uint32_t ReluSliceOffset(const SLIGradRunInfo& row, uint32_t tile)
{
    if constexpr (MultiSliceRelu) {
        // Each ping/pong slot holds 16384 floats (64 KiB). Fixpipe rounds its head dimension up to an even number.
        if (row.nIndexSize <= 8) {
            return ((tile >> 1) & 7U) * 8U * VEC_SY_BASESIZE;
        }
        if (row.nIndexSize <= 16) {
            return ((tile >> 1) & 7U) * 16U * VEC_SY_BASESIZE;
        }
        if (row.nIndexSize <= 32) {
            return ((tile >> 1) & 3U) * 32U * VEC_SY_BASESIZE;
        }
        if (row.nIndexSize <= 64) {
            return ((tile >> 1) & 1U) * 64U * VEC_SY_BASESIZE;
        }
    }
    return 0;
}

__aicore__ inline bool CanPreloadPrefixKeys(const SLIGradRunInfo& row, const SLIGradConstInfo& info)
{
    return row.kRealSize >= VEC_SY_BASESIZE && row.kRealSize <= row.actS2Size && row.s2LoopTimes <= info.gatherL1Slots;
}

struct SLIGradKRunInfo {
    uint32_t kTaskId;
    uint32_t kTaskIdMod2;
    uint32_t gatherL1Offset; // elements in the shared NZ key ring
    bool spillGather;
    uint32_t s2RealBaseSize;
    int32_t kProcessSize;
    int32_t s2Idx;
    int32_t s2SingleLoopTimes;
    int32_t s2SingleIdx;
    int32_t s2SingleCurSize;
    bool isS2end;
    bool isAlign64;
    static constexpr int32_t dValue = SLIGradConstInfo::dSizeQueryIndex;
    int32_t dRopeValue;
};

__aicore__ inline void SetGatherTile(SLIGradKRunInfo& info, uint32_t slots, uint32_t tiles, bool forMm4)
{
    uint32_t slot = info.kTaskId;
    info.spillGather = false;
    if (tiles > slots && slot >= slots - MODE_NUM_2) {
        // Keep the prefix and the final ping/pong pair. Only intervening tiles need a GM round trip.
        const uint32_t firstStreamingSlot = slots - MODE_NUM_2;
        const uint32_t lane = (slot - firstStreamingSlot) % MODE_NUM_2;
        info.spillGather = slot + MODE_NUM_2 < tiles;
        // By this point MM4 has consumed the prefix, so it can reload into its first two slots.
        slot = forMm4 && info.spillGather ? lane : firstStreamingSlot + lane;
    }
    info.gatherL1Offset = slot * ARCH92_KEY_TILE_ELEMENTS;
}

struct SLIGradSYRunInfo {
    int32_t kRealBaseSize; // gather一次做的真实行数
    int32_t kIdx;
};
struct SLIGradPRunInfo {
    int32_t kRealBaseSize; //
    int32_t kIdx;
};
// / @}

constexpr uint8_t SYNC_PREFIX_K_READY = 7;
constexpr uint8_t SYNC_GATHER_TO_MM12_FLAG[2] = {9, 10};
constexpr uint8_t SYNC_MM2_TO_V1_FLAG[2] = {0, 1};

constexpr uint8_t SYNC_V6_TO_C3_FLAG = 8;
constexpr uint8_t SYNC_C3_TO_V7_FLAG[2] = {13, 14};
constexpr uint8_t SYNC_V7_TO_C3_FLAG[2] = {3, 4};

constexpr uint8_t SYNC_ST_TO_P_FLAG = 12;
constexpr uint8_t SYNC_V6_TO_RELU_FLAG = 11;
constexpr uint8_t SYNC_RELU_TO_V6_FLAG = 2;

constexpr uint8_t SYNC_C3_TO_V7_DETER_MTE2_FLAG[2] = {5, 6};
constexpr uint8_t SYNC_C3_TO_V7_DETER_SA_FLAG = 15;

template <typename T>
__aicore__ inline T SLIGAlign(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd) * (rnd)));
}

template <typename T>
__aicore__ inline T CeilDiv(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd)));
}

template <typename T>
__aicore__ inline T AlignTo(const T n, const T alignSize)
{
    if (alignSize == 0) {
        return 0;
    }
    return (n + alignSize - 1) & (~(alignSize - 1));
}

#define CUBE_BLOCK_TRAITS_TYPE_FIELDS(X) \
    X(INPUT_T) \
    X(OUT_T) \
    X(T)

#define CUBE_BLOCK_TRAITS_CONST_FIELDS(X) \
    X(Layout_Q, SLILayout, SLILayout::TND) \
    X(Layout_KT, SLILayout, SLILayout::TND) \
    X(SparseMode, SLISparseMode, SLISparseMode::RightDown) \
    X(HasCuSeqlensQ, bool, false) \
    X(HasCuSeqlensK, bool, false) \
    X(HasSequsedQ, bool, false) \
    X(HasSequsedK, bool, false) \
    X(HasCmpResidualK, bool, false) \
    X(Deterministic, bool, false)

/* 1. 生成带默认值的模版Template */
#define GEN_TYPE_PARAM(name) typename name,
#define GEN_CONST_PARAM(name, type, default_val) type(name) = (default_val),
#define TEMPLATES_DEF \
    template <CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_TYPE_PARAM) \
                  CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_CONST_PARAM) bool GeneralShape = true, \
              bool RetainNarrowRelu = false, bool ReuseVerifiedKeys = false, bool CausalPreload = false, \
              bool CompensateGrad = false, bool SharedShortKeys = false>

/* 2. 生成不带带默认值的模版Template */
#define GEN_TEMPLATE_TYPE_NODEF(name) typename name,
#define GEN_TEMPLATE_CONST_NODEF(name, type, default_val) type name,
#define TEMPLATES_DEF_NO_DEFAULT \
    template <CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_TEMPLATE_TYPE_NODEF) \
                  CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_TEMPLATE_CONST_NODEF) bool GeneralShape, \
              bool RetainNarrowRelu, bool ReuseVerifiedKeys, bool CausalPreload, bool CompensateGrad, \
              bool SharedShortKeys>

/* 3. 生成有默认值, 不带ChildClass的Args */
#define GEN_ARG_NAME(name, ...) name,
#define TEMPLATE_ARGS \
    CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_ARG_NAME) \
    CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_ARG_NAME) \
    GeneralShape, RetainNarrowRelu, ReuseVerifiedKeys, CausalPreload, CompensateGrad, SharedShortKeys

/* 4. 生成BASE的有默认值的Template, BASE带ChildClass */
#define TEMPLATES_DEF_BASE \
    template <typename ChildClass, \
              CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_TYPE_PARAM) \
                  CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_CONST_PARAM) bool GeneralShape = true, \
              bool RetainNarrowRelu = false, bool ReuseVerifiedKeys = false, bool CausalPreload = false, \
              bool CompensateGrad = false, bool SharedShortKeys = false>

/* 5. 生成BASE的没有默认值的Template, BASE带ChildClass */
#define TEMPLATES_DEF_BASE_NO_DEFAULT \
    template <typename ChildClass, \
              CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_TEMPLATE_TYPE_NODEF) \
                  CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_TEMPLATE_CONST_NODEF) bool GeneralShape, \
              bool RetainNarrowRelu, bool ReuseVerifiedKeys, bool CausalPreload, bool CompensateGrad, \
              bool SharedShortKeys>

/* 6. 生成BASE的BaseArgs, BASE带ChildClass */
#define TEMPLATE_BASE_ARGS \
    ChildClass, CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_ARG_NAME) CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_ARG_NAME) GeneralShape, \
        RetainNarrowRelu, ReuseVerifiedKeys, CausalPreload, CompensateGrad, SharedShortKeys

template <typename T1, typename T2>
__aicore__ inline T1 Max(T1 a, T2 b)
{
    return (a < b) ? (b) : (a);
}

template <typename T1, typename T2>
__aicore__ inline T1 Min(T1 a, T2 b)
{
    return (a > b) ? (b) : (a);
}

template <typename T>
__aicore__ inline size_t BlockAlign(size_t s)
{
    if constexpr (IsSameType<T, int4b_t>::value) {
        return (s + 63) / 64 * 64;
    }
    size_t n = (32 / sizeof(T));
    return (s + n - 1) / n * n;
}

#endif
