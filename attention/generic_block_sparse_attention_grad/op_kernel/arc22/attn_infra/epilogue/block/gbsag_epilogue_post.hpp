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
 * \file gbsag_epilogue_post.hpp
 * \brief Block Epliogue Post Kernel Implementation
 */

#ifndef CATLASS_EPILOGUE_BLOCK_GBSAG_EPILOGUE_POST_HPP
#define CATLASS_EPILOGUE_BLOCK_GBSAG_EPILOGUE_POST_HPP

#include "../../../attn_infra/arch/gbsag_resource.hpp"
#include "../../../attn_infra/epilogue/gbsag_epilogue_dispatch_policy.hpp"
#include "kernel_operator.h"
#include "gbsag_deterministic_dq.h"

using namespace AscendC;

namespace NpuArch::Epilogue::Block {

struct ShapeBnsd {
    uint64_t b;
    uint64_t n;
    uint64_t s;
    uint64_t d;
};

template <bool Deterministic>
struct DqReduction {};

template <>
struct DqReduction<true> {
    GlobalTensor<float> detDqWorkSpaceGm;
    LocalTensor<float> reduceTemp;
    const GBSAG::DeterministicDqPlan* detDqPlan;
    uint64_t maskBatch = static_cast<uint64_t>(-1);
    uint64_t maskQRows = 0;
    uint64_t maskedPrefix = 0;
};

template <uint32_t INPUT_LAYOUT, typename OutputDtype_, typename UpdateType_, typename InputType_, bool deterministic>
class BlockPost : private DqReduction<deterministic> {
public:
    using DispatchPolicy = EpilogueAtlasA2FAGPre;
    using ArchTag = typename DispatchPolicy::ArchTag;

    struct Params {
        GM_ADDR dq;
        GM_ADDR dk;
        GM_ADDR dv;
        GM_ADDR dqWrk;
        GM_ADDR dkWrk;
        GM_ADDR dvWrk;
        GM_ADDR tilingData;
        GM_ADDR cuSeqQ;
        GM_ADDR cuSeqKv;

        // Methods
        __aicore__ inline Params() {}

        __aicore__ inline Params(GM_ADDR dq_, GM_ADDR dk_, GM_ADDR dv_, GM_ADDR dqWrk_, GM_ADDR dkWrk_, GM_ADDR dvWrk_,
                                 GM_ADDR tilingData_, GM_ADDR cuSeqQ_, GM_ADDR cuSeqKv_)
            : dq(dq_),
              dk(dk_),
              dv(dv_),
              dqWrk(dqWrk_),
              dkWrk(dkWrk_),
              dvWrk(dvWrk_),
              tilingData(tilingData_),
              cuSeqQ(cuSeqQ_),
              cuSeqKv(cuSeqKv_)
        {}
    };

    NpuArch::Arch::Resource<ArchTag> resource;
    constexpr static uint32_t BUFFER_NUM = 2;
    constexpr static uint64_t INPUT_NUM = 2;
    constexpr static uint64_t BNSD = 1; // [B, N, S, D]
    constexpr static uint64_t BSND = 2; // [B, S, N, D]
    constexpr static uint64_t TND = 0;
    constexpr static uint32_t WORKSPACE_NUM_ALIGN = 256;
    constexpr static uint32_t BASE_BLOCK_BYTE = 32;
    constexpr static int32_t DQ = 1;
    constexpr static int32_t DK = -1;
    GM_ADDR cuSeqQ;
    GM_ADDR cuSeqKv;
    constexpr static int32_t DV = -2;

    GlobalTensor<OutputDtype_> dqGm, dkGm, dvGm;
    GlobalTensor<float> dqWorkSpaceGm, dkWorkSpaceGm, dvWorkSpaceGm;
    LocalTensor<float> input[BUFFER_NUM];
    LocalTensor<OutputDtype_> output[BUFFER_NUM];

    uint64_t usedCoreNum = 0;
    uint64_t cBlockIdx = 0;
    float scaleValue = 0;

    uint64_t computeS1 = 0;
    uint64_t computeS2 = 0;
    uint64_t actualCol = 0;
    uint64_t curBatch1 = 0;
    uint64_t curBatch2 = 0; // k
    uint64_t curN1Idx = 0;  // q_n
    uint64_t curN2Idx = 0;  // k_n
    uint64_t curS1Idx = 0;  // q_s
    uint64_t curS2Idx = 0;  // v_s

    uint64_t curT1Idx = 0;
    uint64_t transpseQStride = 0;
    uint64_t transpseKvStride = 0;

    uint64_t dqOffset = 0;
    uint64_t dkvOffset = 0;

    uint64_t ubBaseSize = 0;
    uint64_t ubBasePreBufferSize = 0;
    uint64_t b = 0;
    uint64_t n1 = 0;
    uint64_t n2 = 0;
    uint64_t s1 = 0;
    uint64_t s2 = 0;
    uint64_t d = 0;

    // Charge one unit for writing each output element and one for each partial read.
    // Both interval endpoints are ordered, so a single sweep locates a work boundary.
    __aicore__ inline uint64_t DqBoundary(uint32_t core, uint64_t total) const
    {
        const auto& plan = *this->detDqPlan;
        uint64_t work = (total + plan.elements) * core / usedCoreNum;
        uint64_t pos = 0;
        uint32_t start = 0;
        uint32_t stop = 0;
        while (pos < total) {
            while (start < plan.cores && plan.begin[start] <= pos) {
                ++start;
            }
            while (stop < plan.cores && plan.end[stop] <= pos) {
                ++stop;
            }
            uint64_t next = start < plan.cores ? plan.begin[start] : total;
            if (stop < plan.cores && plan.end[stop] < next) {
                next = plan.end[stop];
            }
            const uint32_t weight = 1 + start - stop;
            const uint64_t cost = (next - pos) * weight;
            if (work <= cost) {
                return (pos + work / weight) / d;
            }
            work -= cost;
            pos = next;
        }
        return total / d;
    }

    __aicore__ inline BlockPost(Params const& params, const GBSAG::DqPlan<deterministic>& plan)
    {
        if constexpr (deterministic) {
            this->detDqPlan = &plan;
        }
        cBlockIdx = GetBlockIdx();
        __gm__ GenericBlockSparseAttentionGradTilingData* tilingData =
            reinterpret_cast<__gm__ GenericBlockSparseAttentionGradTilingData*>(params.tilingData);
        usedCoreNum = tilingData->usedVecCoreNum;
        if (cBlockIdx >= usedCoreNum) {
            return;
        }

        b = tilingData->batch;
        n1 = tilingData->numHeads;
        n2 = tilingData->kvHeads;
        s1 = tilingData->maxQSeqlen;
        s2 = tilingData->maxKvSeqlen;
        d = tilingData->headDim;
        scaleValue = tilingData->scaleValue;
        if constexpr (deterministic) {
            this->detDqWorkSpaceGm.SetGlobalBuffer((__gm__ float*)params.dqWrk);
        }
        ubBaseSize = tilingData->postUbBaseSize / BUFFER_NUM * BUFFER_NUM / WORKSPACE_NUM_ALIGN * WORKSPACE_NUM_ALIGN;

        uint64_t qPostSize = tilingData->dqSize / d;
        uint64_t kvPostSize = tilingData->dkvSize / d;

        uint64_t qPostBlockTotal = qPostSize;                         // 把d前面合洲，总共的行数
        uint64_t qPostBlockEeachCore = qPostBlockTotal / usedCoreNum; // 每个核处理的行数
        uint64_t qPostBlockNumEeachCore = qPostBlockEeachCore * d;    // 每个核处理的元素数量
        uint64_t qPostTailNum = qPostBlockTotal % usedCoreNum;        // 剩余的行数，给尾核处理

        uint64_t kvPostBlockTotal = kvPostSize;                         // 把d前面合洲，总共的行数
        uint64_t kvPostBlockEeachCore = kvPostBlockTotal / usedCoreNum; // 每个核处理的行数
        uint64_t kvPostBlockNumEeachCore = kvPostBlockEeachCore * d;    // 每个核处理的元素数量
        uint64_t kvPostTailNum = kvPostBlockTotal % usedCoreNum;        // 剩余的行数，给尾核处理

        cuSeqQ = params.cuSeqQ;
        cuSeqKv = params.cuSeqKv;
        if constexpr (INPUT_LAYOUT == TND) {
            transpseQStride = (n1 * d - d) * sizeof(OutputDtype_);
            transpseKvStride = (n2 * d - d) * sizeof(OutputDtype_);
        } else if constexpr (INPUT_LAYOUT == BNSD || INPUT_LAYOUT == BSND) {
            transpseQStride = 0;
            transpseKvStride = 0;
        }

        computeS1 = cBlockIdx == usedCoreNum - 1 ? (qPostTailNum + qPostBlockEeachCore) :
                                                   qPostBlockEeachCore; // 当前核需要计算的dq的行数
        dqOffset = ((uint64_t)cBlockIdx) * qPostBlockNumEeachCore;      // 当前核dq的偏移元素个数
        if constexpr (deterministic) {
            const uint64_t first = DqBoundary(cBlockIdx, tilingData->dqSize);
            computeS1 = DqBoundary(cBlockIdx + 1, tilingData->dqSize) - first;
            dqOffset = first * d;
        }
        computeS2 = cBlockIdx == usedCoreNum - 1 ? (kvPostBlockEeachCore + kvPostTailNum) :
                                                   kvPostBlockEeachCore; // 当前核需要计算的dkv的行数
        dkvOffset = ((uint64_t)cBlockIdx) * kvPostBlockNumEeachCore;     // 当前核dkv的偏移元素个数

        dqWorkSpaceGm.SetGlobalBuffer((__gm__ float*)params.dqWrk + dqOffset);
        dkWorkSpaceGm.SetGlobalBuffer((__gm__ float*)params.dkWrk + dkvOffset);
        dvWorkSpaceGm.SetGlobalBuffer((__gm__ float*)params.dvWrk + dkvOffset);

        if constexpr (INPUT_LAYOUT == TND) {
            dqGm.SetGlobalBuffer((__gm__ OutputDtype_*)params.dq + (deterministic && n2 > 1 ? 0 : dqOffset));
            dkGm.SetGlobalBuffer((__gm__ OutputDtype_*)params.dk + dkvOffset);
            dvGm.SetGlobalBuffer((__gm__ OutputDtype_*)params.dv + dkvOffset);
        } else if constexpr (INPUT_LAYOUT == BNSD || INPUT_LAYOUT == BSND) {
            dqGm.SetGlobalBuffer((__gm__ OutputDtype_*)params.dq);
            dkGm.SetGlobalBuffer((__gm__ OutputDtype_*)params.dk);
            dvGm.SetGlobalBuffer((__gm__ OutputDtype_*)params.dv);
        }

        ubBasePreBufferSize = ubBaseSize / BUFFER_NUM / BASE_BLOCK_BYTE * BASE_BLOCK_BYTE; // double buffer
        if constexpr (deterministic) {
            // Two input/output pairs plus one FP32 reduction staging buffer.
            ubBasePreBufferSize = ubBasePreBufferSize * 3 / 4 / BASE_BLOCK_BYTE * BASE_BLOCK_BYTE;
            this->reduceTemp = resource.ubBuf.template GetBufferByByte<float>(ubBasePreBufferSize * 3 * BUFFER_NUM);
        }
        for (uint64_t i = 0; i < BUFFER_NUM; i++) {
            input[i] = resource.ubBuf.template GetBufferByByte<float>(ubBasePreBufferSize * 3 * i);
            output[i] = resource.ubBuf.template GetBufferByByte<OutputDtype_>(ubBasePreBufferSize * 2 +
                                                                              ubBasePreBufferSize * 3 * i);
        }

        // 获取当前核的dq dk dv 对应的索引序号
        struct ShapeBnsd qShape {
            b, n1, s1, d
        };
        InitIndex(dqOffset, curS1Idx, cuSeqQ, curBatch1, curN1Idx, curS1Idx, qShape);
        if constexpr (INPUT_LAYOUT == BSND) {
            if constexpr (deterministic) {
                // The private dQ intervals use canonical BNSD row order.
                curBatch1 = dqOffset / (n1 * s1 * d);
                curN1Idx = (dqOffset / (s1 * d)) % n1;
                curS1Idx = (dqOffset / d) % s1;
            }
        }
        struct ShapeBnsd kvShape {
            b, n2, s2, d
        };
        InitIndex(dkvOffset, curS2Idx, cuSeqKv, curBatch2, curN2Idx, curS2Idx, kvShape);
    }

    /*
     * 根据当前 Core 的起始偏移量（startIdx），计算要处理的维度索引（bIdx/nIdx/sIdx）；
     *
     * startIdx : input 元素开始序号
     * curS: 当前batch的seqlen, 主要要针对tnd格式，s不等场景
     * seqS: actual seqlen list, s 在list是累加的，例如s1 2, s2 3, s3 10, seqS[0, 2, 5, 15]
     * bIdx, nIdx, sIdx : 当前元素索引
     * shape : 矩阵的shape
     */
    __aicore__ inline uint64_t GetSeqLen(GM_ADDR cuS, uint64_t batchIdx) const
    {
        return static_cast<uint64_t>(((__gm__ int64_t*)cuS)[batchIdx + 1] - ((__gm__ int64_t*)cuS)[batchIdx]);
    }

    __aicore__ inline uint64_t GetSeqPrefix(GM_ADDR cuS, uint64_t batchIdx) const
    {
        return static_cast<uint64_t>(((__gm__ int64_t*)cuS)[batchIdx]);
    }
    __aicore__ inline void InitIndex(uint64_t startIdx, uint64_t& curS, GM_ADDR cuS, uint64_t& bIdx, uint64_t& nIdx,
                                     uint64_t& sIdx, struct ShapeBnsd shape)
    {
        if constexpr (INPUT_LAYOUT == TND) {
            // batch 边界直接取 cuSeq 前缀和（cuS[b+1]*n*d）：每轮仅一次 GM 读，
            // 免差分、免累加（原实现每轮双 GM 读 + prefixSum 累加）。
            // 变长 batch 的定位无法闭式，线性搜索已是最简；b 较大时可再改二分。
            const __gm__ int64_t* cu = (__gm__ int64_t*)cuS;
            for (uint64_t bDimIdx = 0; bDimIdx < shape.b; bDimIdx++) {
                const uint64_t batchEndElements = static_cast<uint64_t>(cu[bDimIdx + 1]) * shape.n * shape.d;
                if (startIdx < batchEndElements) {
                    bIdx = bDimIdx;
                    curS = static_cast<uint64_t>(cu[bDimIdx + 1] - cu[bDimIdx]);

                    const uint64_t bTail = startIdx - static_cast<uint64_t>(cu[bDimIdx]) * shape.n * shape.d;
                    nIdx = bTail / (curS * shape.d);
                    const uint64_t nTail = bTail % (curS * shape.d);
                    sIdx = nTail / shape.d;
                    break;
                }
            }
        } else if constexpr (INPUT_LAYOUT == BSND) {
            bIdx = startIdx / (shape.s * shape.n * shape.d);
            uint64_t bTail = startIdx % (shape.s * shape.n * shape.d);
            sIdx = bTail / (shape.n * shape.d);
            nIdx = (bTail % (shape.n * shape.d)) / shape.d;
        } else {
            bIdx = startIdx / (shape.n * shape.s * shape.d);
            uint64_t bTail = startIdx % (shape.n * shape.s * shape.d);
            nIdx = bTail / (shape.s * shape.d);
            uint64_t nTail = bTail % (shape.s * shape.d);
            sIdx = nTail / shape.d;
        }
    }

    __aicore__ inline ~BlockPost() {}

    template <int32_t CORE_TYPE = g_coreType>
    __aicore__ inline void operator()();

    template <>
    __aicore__ inline void operator()<AscendC::AIC>()
    {}

    template <>
    __aicore__ inline void operator()<AscendC::AIV>()
    {
        if (cBlockIdx >= usedCoreNum) {
            return;
        }
        Process();
    }

    /*
        * 求每个当前core 起始元素所在位置 b n s
        *
        GM_ADDR cuS = (qkvFlag > 0) ? cuSeqQ : cuSeqKv;
        * leftNburst : 当前需要搬运的s的行数
        * curS: 当前batch的seqlen, 主要要针对tnd格式，s不等场景
        * seqS: actual seqlen list, s 在list是累加的，例如s1 2, s2 3, s3 10, seqS[0, 2, 5, 15]
    */
    __aicore__ inline void CopyOutPost(uint64_t leftNburst, LocalTensor<OutputDtype_> output, int32_t qkvFlag)
    {
        uint64_t n = (qkvFlag > 0) ? n1 : n2;
        uint64_t s = (qkvFlag > 0) ? s1 : s2;
        uint64_t dstOffset = 0;
        uint64_t& nIdx = (qkvFlag > 0) ? curN1Idx : curN2Idx;
        GM_ADDR cuS = (qkvFlag > 0) ? cuSeqQ : cuSeqKv;
        uint64_t& sIdx = (qkvFlag > 0) ? curS1Idx : curS2Idx;
        uint64_t& bIdx = (qkvFlag > 0) ? curBatch1 : curBatch2;

        // 要兼容BNSD没有seqList的情况，得从tiling传个参数过来
        uint64_t curS = INPUT_LAYOUT == TND ? GetSeqLen(cuS, bIdx) : s;
        uint64_t count = 0;

        if constexpr (INPUT_LAYOUT == BSND) {
            if (!(deterministic && qkvFlag == DQ)) {
                while (leftNburst > 0) {
                    Copy2Out(1, output, dstOffset, qkvFlag);
                    dstOffset += d;
                    --leftNburst;
                    ++nIdx;
                    if (nIdx == n) {
                        nIdx = 0;
                        ++sIdx;
                        if (sIdx == s) {
                            sIdx = 0;
                            ++bIdx;
                        }
                    }
                }
                return;
            }
        }

        while (leftNburst > 0) { // 当前leftNburst 搬运量不会到下一个n
            uint64_t curNburst = 0;
            count++;
            if (curS - sIdx < leftNburst) { // 需要借N或借B
                curNburst = curS - sIdx;
                if (INPUT_LAYOUT != TND || curNburst != 0) {
                    Copy2Out(curNburst, output, dstOffset, qkvFlag);
                }
                leftNburst = leftNburst - curNburst;
                sIdx = 0;
                if (nIdx < n - 1) { // 需要借N
                    nIdx += 1;
                } else {
                    nIdx = 0;
                    if (bIdx < b - 1) { // 需要借B
                        bIdx += 1;
                        if constexpr (INPUT_LAYOUT == TND) {
                            curS = GetSeqLen(cuS, bIdx);
                        } else {
                            curS = s;
                        }
                    } else { // 没有轴可以借了，end
                        leftNburst = 0;
                    }
                }
            } else { // 当前leftNburst 搬运量不会到下一个n
                curNburst = leftNburst;
                Copy2Out(curNburst, output, dstOffset, qkvFlag);
                sIdx = sIdx + leftNburst;
                leftNburst = 0;
            }
            dstOffset = dstOffset + curNburst * d;
        }
    }

    __aicore__ inline void Copy2Out(uint64_t sCount, LocalTensor<OutputDtype_> output, uint64_t srcOffset,
                                    int32_t qkvFlag)
    {
        uint64_t n = (qkvFlag > 0) ? n1 : n2;
        uint64_t nIdx = (qkvFlag > 0) ? curN1Idx : curN2Idx;
        GM_ADDR cuLen = (qkvFlag > 0) ? cuSeqQ : cuSeqKv;
        uint64_t s = (qkvFlag > 0) ? s1 : s2;
        uint64_t curS = (qkvFlag > 0) ? curS1Idx : curS2Idx;
        uint64_t curBatch = (qkvFlag > 0) ? curBatch1 : curBatch2;
        GlobalTensor<OutputDtype_> outGm = dqGm;
        uint64_t transpseStride = (qkvFlag > 0) ? transpseQStride : transpseKvStride;
        if (qkvFlag == DK) {
            outGm = dkGm;
        } else if (qkvFlag == DV) {
            outGm = dvGm;
        }

        uint64_t bOffset = 0;
        uint64_t outOffset = 0;
        if constexpr (INPUT_LAYOUT == TND) {
            // Compute the prefix only for the current output batch.
            uint64_t prefixSum = GetSeqPrefix(cuLen, curBatch);
            bOffset = prefixSum * n * d;
            outOffset = bOffset + (curS * n + nIdx) * d;
        } else if constexpr (INPUT_LAYOUT == BSND) {
            outOffset = curBatch * (s * n * d) + curS * (n * d) + nIdx * d;
        } else {
            outOffset = curBatch * (n * s * d) + nIdx * (s * d) + curS * d;
        }
        DataCopyExtParams copyParams{static_cast<uint16_t>(sCount), static_cast<uint32_t>(d * sizeof(OutputDtype_)), 0,
                                     static_cast<uint32_t>(transpseStride / BASE_BLOCK_BYTE),
                                     0}; // 结构体DataCopyExtParams最后一个参数是rsv保留位
        // Private dQ spans multiple token-major rows. The destination stride is in bytes.
        if constexpr (deterministic && (INPUT_LAYOUT == TND || INPUT_LAYOUT == BSND)) {
            if (qkvFlag == DQ) {
                copyParams.dstStride = static_cast<uint32_t>((n1 - 1) * d * sizeof(OutputDtype_));
            }
        }
        DataCopyPad(outGm[outOffset], output[srcOffset], copyParams);
    }

    __aicore__ inline void ReduceDq(LocalTensor<float> accum, uint64_t offset, uint32_t count)
    {
        const auto& plan = *this->detDqPlan;
        if constexpr (INPUT_LAYOUT == TND) {
            if (n2 > 1) {
                if (this->maskBatch != curBatch1) {
                    this->maskBatch = curBatch1;
                    this->maskQRows = GetSeqLen(cuSeqQ, curBatch1);
                    const uint64_t kvRows = GetSeqLen(cuSeqKv, curBatch1);
                    this->maskedPrefix = this->maskQRows > kvRows ? this->maskQRows - kvRows : 0;
                }
                // In a bottom-right causal mask these rows cannot see any K.
                // Keep the original reduction when a chunk crosses a head boundary.
                if (curS1Idx < this->maskedPrefix && count <= (this->maskQRows - curS1Idx) * d) {
                    uint64_t zeroCount = (this->maskedPrefix - curS1Idx) * d;
                    zeroCount = zeroCount < count ? zeroCount : count;
                    Duplicate(accum, 0.0f, static_cast<uint32_t>(zeroCount));
                    AscendC::PipeBarrier<PIPE_V>();
                    if (zeroCount == count) {
                        // Preserve the output-buffer reuse dependency even without a DMA read.
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                        return;
                    }
                    accum = accum[zeroCount];
                    offset += zeroCount;
                    count -= static_cast<uint32_t>(zeroCount);
                }
            }
        }
        Duplicate(accum, 0.0f, count);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t core = 0; core < plan.cores; ++core) {
            const uint64_t first = offset > plan.begin[core] ? offset : plan.begin[core];
            const uint64_t end = offset + count < plan.end[core] ? offset + count : plan.end[core];
            if (first >= end) {
                continue;
            }
            const uint32_t size = static_cast<uint32_t>(end - first);
            const uint32_t dst = static_cast<uint32_t>(first - offset);
            DataCopy(this->reduceTemp, this->detDqWorkSpaceGm[plan.base[core] + first - plan.begin[core]], size);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            Add(accum[dst], accum[dst], this->reduceTemp, size);
            AscendC::PipeBarrier<PIPE_V>();
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        }
    }

    __aicore__ inline void ProcessOut(uint64_t conputeS, int32_t qkvFlag)
    {
        uint64_t ubBaseSizeNum = ubBasePreBufferSize / sizeof(OutputDtype_); // 一块buffer处理的元素数量
        uint64_t singleLoopSCount = ubBaseSizeNum / d;
        uint64_t loopTimes = static_cast<uint64_t>(CeilDiv(conputeS, singleLoopSCount));
        uint64_t tailS = conputeS % singleLoopSCount;
        uint64_t curSIdx = (qkvFlag > 0) ? curS1Idx : curS2Idx;
        uint64_t curBatchIdx = (qkvFlag > 0) ? curBatch1 : curBatch2;
        GlobalTensor<float> inGm = dqWorkSpaceGm;
        if (qkvFlag == -1) {
            inGm = dkWorkSpaceGm;
        } else if (qkvFlag == -2) {
            inGm = dvWorkSpaceGm;
        }

        int64_t ping = 0;
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        for (uint64_t i = 0; i < loopTimes; i++) {
            auto event_id = ping ? EVENT_ID0 : EVENT_ID1;
            uint64_t sCount = singleLoopSCount;
            uint64_t totalSCout = i * singleLoopSCount;
            uint64_t gmOffset = totalSCout * d;
            if (i == loopTimes - 1 && tailS != 0) {
                sCount = tailS;
            }

            wait_flag(PIPE_MTE3, PIPE_MTE2, event_id);

            const bool reduceDq = deterministic && qkvFlag == DQ;
            if constexpr (deterministic) {
                if (reduceDq) {
                    ReduceDq(input[ping], dqOffset + gmOffset, static_cast<uint32_t>(sCount * d));
                }
            }
            if (!reduceDq) {
                DataCopy(input[ping], inGm[gmOffset], sCount * d); // d 为32b 对齐场景
                set_flag(PIPE_MTE2, PIPE_V, event_id);
                wait_flag(PIPE_MTE2, PIPE_V, event_id);
            }

            if (qkvFlag != DV) {
                Muls(input[ping], input[ping], (float)scaleValue, sCount * d);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::LocalTensor<float> srcLocal = input[ping];
            AscendC::LocalTensor<OutputDtype_> dstLocal = output[ping];
            Cast(dstLocal, srcLocal, AscendC::RoundMode::CAST_ROUND, sCount * d);

            set_flag(PIPE_V, PIPE_MTE3, event_id);
            wait_flag(PIPE_V, PIPE_MTE3, event_id);

            if constexpr (INPUT_LAYOUT == TND) {
                if (reduceDq && n2 > 1) {
                    CopyOutPost(sCount, output[ping], qkvFlag);
                } else {
                    GlobalTensor<OutputDtype_> outGm = dqGm;
                    if (qkvFlag == DK) {
                        outGm = dkGm;
                    } else if (qkvFlag == DV) {
                        outGm = dvGm;
                    }
                    DataCopy(outGm[gmOffset], dstLocal, sCount * d);
                }
            } else {
                CopyOutPost(sCount, output[ping], qkvFlag);
            }

            set_flag(PIPE_MTE3, PIPE_MTE2, event_id);

            if (BUFFER_NUM == 2) {
                ping = 1 - ping;
            }
        }
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }

    __aicore__ inline void Process()
    {
        // dq
        ProcessOut(computeS1, DQ);
        // dk
        ProcessOut(computeS2, DK);
        // dv
        // 重新初始化索引
        curS2Idx = 0;
        curBatch2 = 0;
        curN2Idx = 0;
        struct ShapeBnsd kvShape {
            b, n2, s2, d
        };
        InitIndex(dkvOffset, curS2Idx, cuSeqKv, curBatch2, curN2Idx, curS2Idx, kvShape);
        ProcessOut(computeS2, DV);
    }
};

} // namespace NpuArch::Epilogue::Block

#endif // CATLASS_EPILOGUE_BLOCK_GBSAG_EPILOGUE_POST_HPP
