/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_swiglu_quant_v2_utils_kernel.h
 * \brief
 */

#ifndef OP_KERNEL_GROUPED_MATMUL_DEQUANT_SWIGLU_QUANT_V2_UTILS_H
#define OP_KERNEL_GROUPED_MATMUL_DEQUANT_SWIGLU_QUANT_V2_UTILS_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
#include "adv_api/utils/init_global_memory.h"
#endif

// A8W4 MSD场景
#if defined(ORIG_DTYPE_X) && defined(DT_INT8) && ORIG_DTYPE_X == DT_INT8 && defined(ORIG_DTYPE_WEIGHT) && \
    defined(DT_INT4) && ORIG_DTYPE_WEIGHT == DT_INT4
#define GMM_SWIGLU_QUANT_V2_A8W4_MSD
using DTYPE_X_A8W4_MSD = AscendC::int4b_t;
// A4W4 场景
#elif defined(ORIG_DTYPE_X) && defined(DT_INT4) && ORIG_DTYPE_X == DT_INT4 && defined(ORIG_DTYPE_WEIGHT) && \
    defined(DT_INT4) && ORIG_DTYPE_WEIGHT == DT_INT4
#define GMM_SWIGLU_QUANT_V2_A4W4
// A8W8 场景
#elif defined(ORIG_DTYPE_X) && defined(DT_INT8) && ORIG_DTYPE_X == DT_INT8 && defined(ORIG_DTYPE_WEIGHT) && \
    defined(DT_INT8) && ORIG_DTYPE_WEIGHT == DT_INT8
#define GMM_SWIGLU_QUANT_V2_A8W8
#endif // 场景分类

#if defined(FORMAT_WEIGHT) && FORMAT_WEIGHT == FORMAT_FRACTAL_NZ
constexpr CubeFormat wFormat = CubeFormat::NZ;
#elif defined(FORMAT_WEIGHT) && FORMAT_WEIGHT == FORMAT_ND
constexpr CubeFormat wFormat = CubeFormat::ND;
#endif // weight格式分类

namespace GroupedMatmulDequantSwigluQuant {
using namespace AscendC;

constexpr uint32_t UB_BLOCK_UNIT_SIZE = 32;
constexpr uint32_t FLOAT_UB_BLOCK_UNIT_SIZE = 8;
constexpr uint32_t VEC_LEN_ONCE_REPEAT_ELE = 64;
constexpr uint32_t VEC_LEN_ONCE_REPEAT_BLOCK = 8;
constexpr uint32_t FP32_LEN_64_REPEAT = 4096;
constexpr uint32_t REPEAT_64 = 64;
constexpr uint32_t REPEAT_8 = 8;
constexpr uint32_t BISECT = 2;
constexpr uint32_t MOD_32_MASK = 0x1F;
constexpr uint32_t MOD_16_MASK = 0x0F;
constexpr uint32_t ALIGN_8_ELE = 8;
constexpr uint32_t ALIGN_16_ELE = 16;
constexpr uint32_t NUM_2 = 2;
constexpr int64_t SWIGLU_REDUCE_FACTOR = 2;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t DOUBLE_ROW = 2;
constexpr int64_t SIZE_OF_HALF_2 = 2;
constexpr uint8_t NUM_8 = 8;
constexpr float QUANT_SCALE_INT8 = 127.0f;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201)
// Dedicated UB layout and sync constants for Ascend 950 / DAV9201 tail y_scale zeroing.
// The static-UB TensorAPI path does not construct TPipe; place the zero buffer after the
// epilogue Fixpipe input region ([0, 2 * 64 * 256 * sizeof(float)) = 128 KiB) within the
// 248 KiB A5 UB capacity (also valid on DAV9201), and use a dedicated V->MTE3 event ID
// disjoint from epilogue 0/1.
constexpr uint32_t A5_UB_CAPACITY_BYTES = 248U * 1024U;
constexpr uint32_t A5_EPILOGUE_FIXPIPE_HALVES = 2U;
constexpr uint32_t A5_EPILOGUE_MAX_SINGLE_MN = 64U * 256U;
constexpr uint32_t CLEAR_TAIL_SCALE_UB_OFFSET = A5_EPILOGUE_FIXPIPE_HALVES * A5_EPILOGUE_MAX_SINGLE_MN * sizeof(float);
constexpr uint32_t CLEAR_TAIL_SCALE_UB_BYTES = 16U * 1024U;
constexpr event_t CLEAR_TAIL_SCALE_V_MTE3_EVENT_ID = EVENT_ID2;

static_assert(CLEAR_TAIL_SCALE_UB_OFFSET % UB_BLOCK_UNIT_SIZE == 0U,
              "ClearUnprocessedMxScaleRows UB offset must be 32-byte aligned");
static_assert(CLEAR_TAIL_SCALE_UB_BYTES % UB_BLOCK_UNIT_SIZE == 0U,
              "ClearUnprocessedMxScaleRows UB buffer size must be 32-byte aligned");
static_assert(CLEAR_TAIL_SCALE_UB_OFFSET + CLEAR_TAIL_SCALE_UB_BYTES <= A5_UB_CAPACITY_BYTES,
              "ClearUnprocessedMxScaleRows UB buffer exceeds Ascend 950 UB capacity");

// V3 permits group_list to cover fewer than M rows. Those rows have no
// epilogue invocation, so zero their scale codes after the main compute
// kernel finishes and drains MTE3, avoiding any UB0 race with AIC's first-tile
// Fixpipe write and avoiding any TPipe dependency on static-UB TensorAPI paths.
// scaleUnitBytes: 2 for MX E8M0 pairs (two 1B scales per 64 elements), 4 for HIFLOAT4_SCALE (one int32 per 64
// elements).
__aicore__ inline void ClearUnprocessedMxScaleRows(GM_ADDR groupList, GM_ADDR yScale, int64_t m, int64_t outputN,
                                                   uint32_t groupNum, uint8_t groupListType, uint32_t swigluMode,
                                                   uint64_t scaleUnitBytes = 2UL)
{
    if ASCEND_IS_AIC {
        return;
    }
    constexpr uint32_t splitClampSwigluMode = 2;
    if (swigluMode != splitClampSwigluMode || groupNum == 0 || m <= 0 || outputN <= 0 || scaleUnitBytes == 0UL) {
        return;
    }
    GlobalTensor<int64_t> groups;
    groups.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(groupList));
    int64_t processedRows = 0;
    if (groupListType == 0) {
        processedRows = groups.GetValue(groupNum - 1);
    } else if (groupListType == 1) {
        for (uint32_t group = 0; group < groupNum; ++group) {
            const int64_t rows = groups.GetValue(group);
            if (rows < 0 || rows > m - processedRows) {
                return;
            }
            processedRows += rows;
        }
    } else {
        return;
    }
    if (processedRows < 0 || processedRows >= m) {
        return;
    }

    const int64_t blockNum = GetBlockNum();
    const int64_t subBlockNum = GetSubBlockNum();
    const int64_t aivIdxSigned = GetBlockIdx();
    if (blockNum <= 0 || subBlockNum <= 0 || aivIdxSigned < 0) {
        return;
    }
    // On Ascend 950 / DAV9201 MIX mode, GetBlockIdx() on AIV already returns
    // get_block_idx() * get_subblockdim() + get_subblockid() in [0, totalAiv).
    const uint64_t totalAiv = static_cast<uint64_t>(blockNum) * static_cast<uint64_t>(subBlockNum);
    const uint64_t aivIdx = static_cast<uint64_t>(aivIdxSigned);
    if (aivIdx >= totalAiv) {
        return;
    }

    const uint64_t tailRows = static_cast<uint64_t>(m - processedRows);
    const uint64_t baseRowsPerAiv = tailRows / totalAiv;
    const uint64_t remRows = tailRows % totalAiv;
    const uint64_t myRows = baseRowsPerAiv + (aivIdx < remRows ? 1UL : 0UL);
    if (myRows == 0UL) {
        return;
    }
    const uint64_t startTailRow = aivIdx * baseRowsPerAiv + (aivIdx < remRows ? aivIdx : remRows);

    // Each public row contains ceil(outputN / 64) scale units (2B for MX E8M0 pairs, 4B for HIFLOAT4_SCALE).
    constexpr uint64_t mxGroupSize = 64UL;
    const uint64_t rowBytes = ((static_cast<uint64_t>(outputN) + mxGroupSize - 1UL) / mxGroupSize) * scaleUnitBytes;
    const uint64_t startByteOffset = (static_cast<uint64_t>(processedRows) + startTailRow) * rowBytes;
    const uint64_t totalBytes = myRows * rowBytes;

    constexpr uint32_t zeroBufU32Count = CLEAR_TAIL_SCALE_UB_BYTES / sizeof(uint32_t);
    LocalTensor<uint32_t> zeroBufU32{TPosition::VECOUT, CLEAR_TAIL_SCALE_UB_OFFSET, zeroBufU32Count};
    Duplicate<uint32_t>(zeroBufU32, 0U, zeroBufU32Count);
    LocalTensor<uint8_t> zeroBuf = zeroBufU32.ReinterpretCast<uint8_t>();
    SetFlag<HardEvent::V_MTE3>(CLEAR_TAIL_SCALE_V_MTE3_EVENT_ID);
    WaitFlag<HardEvent::V_MTE3>(CLEAR_TAIL_SCALE_V_MTE3_EVENT_ID);

    GlobalTensor<uint8_t> tailScaleGm;
    tailScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(yScale) + startByteOffset);
    DataCopyExtParams copyParams{};
    copyParams.blockCount = 1;
    uint64_t offset = 0UL;
    while (offset < totalBytes) {
        const uint64_t remaining = totalBytes - offset;
        const uint32_t chunkBytes =
            remaining > CLEAR_TAIL_SCALE_UB_BYTES ? CLEAR_TAIL_SCALE_UB_BYTES : static_cast<uint32_t>(remaining);
        copyParams.blockLen = chunkBytes;
        DataCopyPad(tailScaleGm[offset], zeroBuf, copyParams);
        offset += chunkBytes;
    }
}
#endif

constexpr MatmulConfig matmulCFGUnitFlag{false, false, true, 0, 0, 0, false, false, false, false,
                                         false, 0,     0,    0, 0, 0, 0,     0,     false};
constexpr MatmulConfig NZ_CFG_MDL = GetMDLConfig(false, false, 0, true, false, false, false);
constexpr MatmulConfig CUSTOM_CFG_MDL = GetMDLConfig(false, false, 0, true, false, false, true);

template <HardEvent event>
__aicore__ inline void GmmsqSetWaitFlag()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(eventId);
    WaitFlag<event>(eventId);
}

template <class AT_, class BT_, class CT_, class BiasT_, const MatmulConfig& MMCFG_>
struct MMImplType {
    using AT = AT_;
    using BT = BT_;
    using CT = CT_;
    using BiasT = BiasT_;
    using MT = matmul::MatmulImpl<AT, BT, CT, BiasT, MMCFG_>;
};

template <class AT_, class BT_, class CT_>
struct MMImplTypeCustom {
    using AT = AT_;
    using BT = BT_;
    using CT = CT_;
    // bias未被使用但高阶模板参数需要传入
    using BiasT = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, int32_t>;
    using MT = matmul::MatmulImpl<AT, BT, CT, BiasT, CUSTOM_CFG_MDL>;
};

struct MNConfig {
    uint32_t m = 0;
    uint32_t k = 0;
    uint32_t n = 0;
    uint32_t baseM = 0;
    uint32_t baseN = 0;
    uint32_t baseK = 0;
    uint32_t mIdx = 0;
    uint32_t nIdx = 0;
    uint32_t blockDimM = 0;
    uint32_t blockDimN = 0;
    uint32_t singleM = 0;
    uint32_t singleN = 0;
    uint64_t wBaseOffset = 0;
    uint64_t mAxisBaseOffset = 0;
    uint64_t nAxisBaseOffset = 0;
    uint64_t xBaseOffset = 0;
    uint64_t yBaseOffset = 0;
    uint64_t wOutOffset = 0;
    uint64_t workspaceOffset = 0;
};

struct VecConfig {
    int64_t M = 0;
    int64_t usedCoreNum = 0;
    int64_t startOffset = 0;
    int64_t curOffset = 0;
    int64_t startIdx = 0;
    int64_t curIdx = 0;
    int64_t taskNum = 0;
    int64_t curGroupIdx = 0;
    int64_t outLoopNum = 0;
    int64_t innerLoopNum = 0;
    int64_t tailLoopNum = 0;
    int64_t nextUpdateInterVal = 0;
};

struct WorkSpaceSplitConfig {
    int64_t M = 0;
    int64_t loopCount = 0;
    int64_t leftMatrixStartIndex = 0;
    int64_t rightMatrixExpertStartIndex = 0;
    int64_t rightMatrixExpertNextStartIndex = 0;
    int64_t rightMatrixExpertEndIndex = 0;
    int64_t notLastTaskSize = 0;
    int64_t lastLoopTaskSize = 0;
    bool isLastLoop = false;
};

struct GMAddrParams {
    // 输入 GM Tensor
    GM_ADDR xGM;                     // 左矩阵
    GM_ADDR weightGM;                // 右矩阵
    GM_ADDR weightScaleGM;           // 权重scale
    GM_ADDR xScaleGM;                // 激活scale
    GM_ADDR weightAuxiliaryMatrixGM; // 权重辅助矩阵
    GM_ADDR groupListGM;             // 分组矩阵
    GM_ADDR smoothScaleGM;           // 平滑缩放因子
    // 输出 GM Tensor
    GM_ADDR yGM;      // 输出量化矩阵
    GM_ADDR yScaleGM; // 输出scale矩阵
    // workspace GM Tensor
    GM_ADDR workSpaceGM; // 左矩阵前处理结果矩阵 (double workspace) + 中间处理结果矩阵 (double workspace)
    int64_t workSpaceOffset1;
    int64_t workSpaceOffset2;
    int64_t workSpaceOffset3;
};

template <uint32_t base, typename T = uint32_t>
__aicore__ inline auto AlignUp(T a) -> T
{
    if (unlikely(base == 0)) {
        return a;
    }
    return (a + base - 1) / base * base;
}

template <typename T>
__aicore__ inline auto AlignUp(T a, T base) -> T
{
    if (unlikely(base == 0)) {
        return a;
    }
    return (a + base - 1) / base * base;
}

template <>
__aicore__ inline uint32_t AlignUp<4, uint32_t>(uint32_t a)
{
    // to be Multiple of 4, result should be in a format of b(xxxx,x100).
    // This means last two bits should be zero, requiring that
    // result = num & b(1111,1100) = num & (~3).
    // &(~3) operator may reduces num into the range [num, num - 3].
    // As the result should be no less than a (result >= a), it means num - 3 >= a in the worst case.
    // In this case, num >= a+3. On the other hand, num should also be less then a+4, otherwise,
    // the result will not be least multiple of 4 for 3. In other cases like [num, num - 2],
    // num = a + 3 also satisfies the goal condition.
    return (a + 3) & ~3; // & ~3: set last two bits of (a+3) to be zero
}

template <>
__aicore__ inline uint32_t AlignUp<8, uint32_t>(uint32_t a)
{
    // In general, if we want to get the least multiple of b (b is the power of 2) for a,
    // it comes to a conclusion from the above comment: result = (a + (b - 1)) & (~b)
    return (a + 7) & ~7; // & ~7: set last four bits of (a+7) to be zero
}

template <>
__aicore__ inline uint32_t AlignUp<16, uint32_t>(uint32_t a)
{
    // In general, if we want to get the least multiple of b (b is the power of 2) for a,
    // it comes to a conclusion from the above comment: result = (a + (b - 1)) & (~b)
    return (a + 15) & ~15; // & ~15: set last four bits of (a+15) to be zero
}

template <>
__aicore__ inline uint32_t AlignUp<32, uint32_t>(uint32_t a)
{
    // refer to the above comments.
    return (a + 31) & ~31; // & ~31: set last five bits of (a+31) to be zero}
}

__aicore__ inline void ReduceMaxSmall(const LocalTensor<float>& dstLocal, const LocalTensor<float>& workLocal,
                                      const LocalTensor<float>& srcLocal, uint32_t count)
{
    /**
     * @brief ReduceMaxSmall 此函数仅支持入参count小于4096。
     */
    uint32_t repeat = count / VEC_LEN_ONCE_REPEAT_ELE;
    uint32_t tailNum = count % VEC_LEN_ONCE_REPEAT_ELE;
    if (likely(repeat > 0)) {
        WholeReduceMax(workLocal, srcLocal, VEC_LEN_ONCE_REPEAT_ELE, repeat, 1, 1, VEC_LEN_ONCE_REPEAT_BLOCK,
                       ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
    }
    if (unlikely(tailNum != 0)) {
        // tailNum 非 16 倍数时 WholeReduceMax 的 mask/块粒度会纳入口界外未初始化数据,
        // 且 final 归约读"标量写入的 workLocal[repeat]"存在流水可见性问题(实测非确定虚大/NaN)。
        // 结构性规避:主归约结果 workLocal[0..repeat) 由向量写,尾块与最终合并全部走标量,
        // 向量指令不再读任何标量写/未初始化的内存
        if ((tailNum & (ALIGN_16_ELE - 1)) == 0) {
            WholeReduceMax(workLocal[repeat], srcLocal[count - tailNum], tailNum, 1, 1, 1, VEC_LEN_ONCE_REPEAT_BLOCK,
                           ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(dstLocal, workLocal, repeat + 1, 1, 1, 1, VEC_LEN_ONCE_REPEAT_BLOCK,
                           ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            // 等 V 流水(主 WholeReduceMax 与上游 Abs)写完成后再标量合并
            GmmsqSetWaitFlag<HardEvent::V_S>();
            // repeat==0 时 workLocal 尚无任何向量写出,以尾块首元素作初值,避免读未初始化 UB
            float maxVal = (repeat > 0) ? workLocal.GetValue(0) : srcLocal.GetValue(count - tailNum);
            for (uint32_t i = 1; i < repeat; i++) {
                float val = workLocal.GetValue(i);
                if (val > maxVal) {
                    maxVal = val;
                }
            }
            for (uint32_t i = (repeat > 0) ? 0 : 1; i < tailNum; i++) {
                float val = srcLocal.GetValue(count - tailNum + i);
                if (val > maxVal) {
                    maxVal = val;
                }
            }
            dstLocal.SetValue(0, maxVal);
            // 标量写 dst 后,后续向量指令(如 ReduceMaxTemplate 的 Max 合并)读取前需 S->V 同步
            GmmsqSetWaitFlag<HardEvent::S_V>();
        }
        return;
    }
    WholeReduceMax(dstLocal, workLocal, repeat, 1, 1, 1, VEC_LEN_ONCE_REPEAT_BLOCK, ReduceOrder::ORDER_ONLY_VALUE);
}

__aicore__ inline void ReduceMaxTemplate(const LocalTensor<float>& dstLocal, const LocalTensor<float>& workLocal,
                                         const LocalTensor<float>& srcLocal, const LocalTensor<float>& resTmpLocal,
                                         uint32_t count)
{
    /**
     * @brief 当前算子仅支持[32, 10240]长度的词向量维度N，对应此函数count入参范围在[16, 5120]。
     * @param [in] count: 本函数支持count范围为[1,8192]。
     */
    if (count <= FP32_LEN_64_REPEAT) {
        ReduceMaxSmall(dstLocal, workLocal, srcLocal, count);
        PipeBarrier<PIPE_V>();
    } else {
        BlockReduceMax(workLocal, srcLocal, REPEAT_64, VEC_LEN_ONCE_REPEAT_ELE, 1, 1, VEC_LEN_ONCE_REPEAT_BLOCK);
        PipeBarrier<PIPE_V>();

        BlockReduceMax(workLocal, workLocal, REPEAT_8, VEC_LEN_ONCE_REPEAT_ELE, 1, 1, VEC_LEN_ONCE_REPEAT_BLOCK);
        PipeBarrier<PIPE_V>();

        WholeReduceMax(resTmpLocal, workLocal, VEC_LEN_ONCE_REPEAT_ELE, 1, 1, 1, VEC_LEN_ONCE_REPEAT_BLOCK,
                       ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();

        ReduceMaxSmall(dstLocal, workLocal, srcLocal[FP32_LEN_64_REPEAT], count - FP32_LEN_64_REPEAT);
        PipeBarrier<PIPE_V>();

        const BinaryRepeatParams repeatParams = {1, 1, 1, NUM_8, NUM_8, NUM_8};
        Max(dstLocal, dstLocal, resTmpLocal, 1, 1, repeatParams);
    }
}

__aicore__ inline void CastFp32ToInt8Template(LocalTensor<int8_t>& dstLocal, LocalTensor<float>& srcLocal,
                                              LocalTensor<int8_t>& oneBlockWorkspace, int32_t dstOffset,
                                              int32_t srcOffset, int32_t count)
{
    Cast(srcLocal[srcOffset].ReinterpretCast<half>(), srcLocal[srcOffset], RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    if ((count & MOD_16_MASK) != 0 || (dstOffset & MOD_16_MASK) != 0) {
        // count 非 16 倍或 dstOffset 非 16 对齐(N 偶数但非 32 倍时 loopIdx*tokenLen/2 可为 8 对齐)时,
        // Cast 直写 int8 目标不可靠(实测 N%32!=0 时零带/错值),全量分块经 oneBlockWorkspace
        // 标量写入兜底,覆盖 count 内全部元素。
        // 注意:分块源必须在 half 视图上按 done(half 元素数)前进,在 float 视图上加 done 会前进
        // 2*done 个 half,导致第二块起读错地址
        LocalTensor<half> srcHalf = srcLocal[srcOffset].ReinterpretCast<half>();
        for (int32_t done = 0; done < count; done += ALIGN_16_ELE) {
            int32_t segLen = (count - done < static_cast<int32_t>(ALIGN_16_ELE)) ? (count - done) :
                                                                                   static_cast<int32_t>(ALIGN_16_ELE);
            Cast(oneBlockWorkspace, srcHalf[done], RoundMode::CAST_RINT, segLen);
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < segLen; i++) {
                int8_t temp = oneBlockWorkspace.GetValue(i);
                dstLocal.SetValue(dstOffset + done + i, temp);
            }
            PipeBarrier<PIPE_ALL>();
        }
    } else if ((dstOffset & MOD_32_MASK) == 0) {
        Cast(dstLocal[dstOffset], srcLocal[srcOffset].ReinterpretCast<half>(), RoundMode::CAST_RINT, count);
    } else {
        // dstOffset 16 对齐但非 32 对齐: 首 16 元素经 workspace 标量写入,其余可直写
        Cast(dstLocal[dstOffset + ALIGN_16_ELE], srcLocal[srcOffset + ALIGN_8_ELE].ReinterpretCast<half>(),
             RoundMode::CAST_RINT, count - ALIGN_16_ELE);
        PipeBarrier<PIPE_V>();
        Cast(oneBlockWorkspace, srcLocal[srcOffset].ReinterpretCast<half>(), RoundMode::CAST_RINT, ALIGN_16_ELE);
        PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < ALIGN_16_ELE; i++) {
            int8_t temp = oneBlockWorkspace.GetValue(i);
            dstLocal.SetValue(dstOffset + i, temp);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline __gm__ T* GetTensorAddr(uint16_t index, GM_ADDR tensorPtr)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorPtr);
    uint64_t tensorPtrOffset = *dataAddr;

    __gm__ uint64_t* retPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ T*>(*(retPtr + index));
}
} // namespace GroupedMatmulDequantSwigluQuant

#endif
