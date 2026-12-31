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
 * \file sparse_flash_attention_grad_entry_regbase.h
 * \brief
 */

#ifndef SPARSE_FLASH_ATTENTION_GRAD_ENTRY_REGBASE_H_
#define SPARSE_FLASH_ATTENTION_GRAD_ENTRY_REGBASE_H_

#include "sparse_flash_attention_grad_arch35_common.h"

#include "sparse_flash_attention_grad_post_regbase.h"
#include "sparse_flash_attention_grad_pre_regbase.h"
#include "kernel_operator.h"

#include "sparse_flash_attention_grad_block_vec.h"
#include "sparse_flash_attention_grad_block_cube.h"
#include "sparse_flash_attention_grad_kernel.h"

#include "lib/sort/sort.h"
#include "simt_api/asc_simt.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
namespace SfagTx {
__simt_vf__ __aicore__ __launch_bounds__(512) inline void RouteUnordered(__gm__ int32_t* src, __gm__ int32_t* dst,
                                                                         __gm__ int32_t* bounds, int length, int id,
                                                                         int planes)
{
    int lane = threadIdx.x & 31, w = threadIdx.x / 32;
    for (int q = id * 16 + w; q < length; q += 1024) {
        const int group = 32 / planes;
        const int core = q & (group - 1);
        const int n = q < 2048 ? q + 1 : 2048;
        const int width = (q < 1024 ? q / 32 + 1 : (q / 512 + 1) * 16) * planes;
        auto in = src + q * 2048;
        auto out = dst + q * 2048;
        int bad = 0;
        for (int j = lane; j < n; j += 32) {
            int x = in[j];
            bad |= x < 0 || x > q || (j > 0 && x < in[j - 1]);
        }
        int unsorted = asc_any(bad);
        int sector = (lane + core) & (group - 1);
        int start = 0;
        if (!unsorted) {
            int a = 0, b = n;
            while (a < b) {
                int m = (a + b) / 2;
                if (in[m] < sector * width)
                    a = m + 1;
                else
                    b = m;
            }
            int pivot = asc_shfl(a, 0, 32);
            start = sector >= core ? a - pivot : n - pivot + a;
            for (int j = lane; j < n; j += 32) {
                int j1 = j + pivot;
                if (j1 >= n)
                    j1 -= n;
                out[j] = in[j1];
            }
        } else {
            int cnt = 0;
            for (int j = 0; j < n; j++) {
                int x = in[j];
                int bank = x < 0 ? 0 : (x / width >= group ? group - 1 : x / width);
                cnt += bank == sector;
            }
            int prefix = cnt;
            for (int d = 1; d < 32; d *= 2) {
                int v = asc_shfl_up(prefix, d, 32);
                if (lane >= d)
                    prefix += v;
            }
            start = prefix - cnt;
            int it = start;
            for (int j = 0; j < n; j++) {
                int x = in[j];
                int bank = x < 0 ? 0 : (x / width >= group ? group - 1 : x / width);
                if (lane < group && bank == sector)
                    out[it++] = x;
            }
        }
        for (int j = n + lane; j < 2048; j += 32)
            out[j] = -1;
        if (lane < group)
            bounds[q * 40 + lane] = start;
        if (lane == 0)
            bounds[q * 40 + group] = n;
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ __launch_bounds__(512) inline void Route(__gm__ int32_t* src, __gm__ int32_t* dst,
                                                                __gm__ int32_t* bounds, int length, int id, int planes)
{
    constexpr uint32_t subdivisions = 4;
    constexpr uint32_t metadataStride = 136;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    const int group = 32 / planes;
    const int sectors = group * subdivisions;
    for (int q = id * 16 + warp; q < length; q += 1024) {
        const int n = q < 2048 ? q + 1 : 2048;
        const int shift = (q & (group - 1)) * subdivisions;
        const int previousWidth = (q < 1024 ? q / 32 + 1 : (q / 512 + 1) * 16) * planes;
        const int width = (previousWidth + subdivisions - 1) / subdivisions;
        auto in = src + q * 2048;
        auto out = dst + q * 2048;
        auto cuts = bounds + q * metadataStride;
        int bad = 0;
        for (int j = lane; j < n; j += 32) {
            const int x = in[j];
            bad |= x < 0 || x > q || (j > 0 && x < in[j - 1]);
        }
        if (!asc_any(bad)) {
            int pivot = 0;
            for (int first = 0; first < sectors; first += 32) {
                const int phase = first + lane;
                const int sector = (shift + phase) & (sectors - 1);
                int low = 0, high = n;
                while (low < high) {
                    const int m = (low + high) / 2;
                    if (in[m] < sector * width)
                        low = m + 1;
                    else
                        high = m;
                }
                if (first == 0)
                    pivot = asc_shfl(low, 0, 32);
                if (phase < sectors)
                    cuts[phase] = sector >= shift ? low - pivot : n - pivot + low;
            }
            for (int j = lane; j < n; j += 32) {
                int pos = j + pivot;
                if (pos >= n)
                    pos -= n;
                out[j] = in[pos];
            }
        } else {
            int base = 0;
            for (int first = 0; first < sectors; first += 32) {
                const int phase = first + lane;
                const int sector = (shift + phase) & (sectors - 1);
                int count = 0;
                if (phase < sectors) {
                    for (int j = 0; j < n; ++j) {
                        const int x = in[j];
                        const int bank = x < 0 ? 0 : (x / width >= sectors ? sectors - 1 : x / width);
                        count += bank == sector;
                    }
                }
                int prefix = count;
                for (int d = 1; d < 32; d *= 2) {
                    const int prev = asc_shfl_up(prefix, d, 32);
                    if (lane >= d)
                        prefix += prev;
                }
                int dest = base + prefix - count;
                if (phase < sectors) {
                    cuts[phase] = dest;
                    for (int j = 0; j < n; ++j) {
                        const int x = in[j];
                        const int bank = x < 0 ? 0 : (x / width >= sectors ? sectors - 1 : x / width);
                        if (bank == sector)
                            out[dest++] = x;
                    }
                }
                base += asc_shfl(prefix, 31, 32);
            }
        }
        for (int j = n + lane; j < 2048; j += 32)
            out[j] = -1;
        if (lane == 0)
            cuts[sectors] = n;
    }
    asc_threadfence();
}
__simt_vf__ __aicore__ __launch_bounds__(512) inline void Schedule(__gm__ int32_t* bounds, __gm__ int32_t* rates,
                                                                   int length, int id)
{
    int lane = threadIdx.x & 31, w = threadIdx.x / 32;
    for (int epoch = id * 16 + w; epoch < length / 32; epoch += 1024) {
        auto q = bounds + (epoch * 32 + lane) * 40;
        int cap = 64;
        for (int stage = 0; stage < 32; stage++) {
            int low = q[stage], high = q[stage + 1];
            for (int delta = 16; delta; delta /= 2) {
                int x = asc_shfl_down(low, delta, 32), y = asc_shfl_down(high, delta, 32);
                if (lane + delta < 32) {
                    low = low < x ? low : x;
                    high = high > y ? high : y;
                }
            }
            if (!lane) {
                high = (high + 63) & ~63;
                rates[epoch * 40 + stage] = high;
                int needed = high - low;
                cap = cap > needed ? cap : needed;
            }
        }
        if (!lane)
            rates[epoch * 40 + 32] = (cap + 63) & ~63;
    }
    asc_threadfence();
}
} // namespace SfagTx

#define INVOKE_FAG_GENERAL_S1S2_BN2GS1S2_REGBASE_IMPL(INPUT_TYPE, CALC_TYPE, OUTDTYPE, IS_DROP, IS_TND, IS_ROPE, \
                                                      IS_DETER, KV_MERGE, IS_SINKS, s2TemplateType, dTemplateType) \
    do { \
        FlashAttentionGradPreRegbase<INPUT_TYPE, float, IS_TND, IS_SINKS, IS_DETER, KV_MERGE> opPre; \
        opPre.Init(dq, dk, dv, d_sinks, actual_seq_kvlen, user, tilingData, &pipeIn); \
        opPre.Process(); \
        opPre.SyncALLCores(); \
        pipeIn.Destroy(); \
        TPipe pipeBase; \
        using CubeBlockType = typename std::conditional< \
            g_coreType == AscendC::AIC, \
            SfagBaseApi::FAGBlockCube<INPUT_TYPE, CALC_TYPE, OUTDTYPE, IS_DROP, IS_TND, IS_ROPE, IS_DETER, KV_MERGE, \
                                      IS_SINKS, s2TemplateType, dTemplateType>, \
            SfagBaseApi::FAGBlockCubeDummy<INPUT_TYPE, CALC_TYPE, OUTDTYPE, IS_DROP, IS_TND, IS_ROPE, IS_DETER, \
                                           KV_MERGE, IS_SINKS, s2TemplateType, dTemplateType>>::type; \
        using VecBlockType = typename std::conditional< \
            g_coreType == AscendC::AIC, \
            SfagBaseApi::FAGBlockVecDummy<INPUT_TYPE, CALC_TYPE, OUTDTYPE, IS_DROP, IS_TND, IS_ROPE, IS_DETER, \
                                          KV_MERGE, IS_SINKS, s2TemplateType, dTemplateType>, \
            SfagBaseApi::FAGBlockVec<INPUT_TYPE, CALC_TYPE, OUTDTYPE, IS_DROP, IS_TND, IS_ROPE, IS_DETER, KV_MERGE, \
                                     IS_SINKS, s2TemplateType, dTemplateType>>::type; \
\
        SfagBaseApi::FlashAttentionScoreGradKernel<CubeBlockType, VecBlockType> op; \
        op.SetUnorderedScatter(!deterministic); \
        __gm__ uint8_t* valueIn = KV_MERGE ? key : value; \
        op.Init(query, key, valueIn, sparse_indices, d_out, out, softmax_max, softmax_sum, actual_seq_qlen, \
                actual_seq_kvlen, query_rope, key_rope, dq, dk, dv, dq_rope, dk_rope, user, tilingData, &pipeBase, \
                sinks, d_sinks); \
        op.Process(); \
        if (ORIG_DTYPE_QUERY != DT_FLOAT) { \
            op.SyncALLCores(); \
            pipeBase.Destroy(); \
            TPipe pipePost; \
            SparseFlashAttentionGradPostRegbase<INPUT_TYPE, float, OUTDTYPE, IS_ROPE, IS_TND, KV_MERGE> opPost; \
            opPost.Init(dq, dk, dv, dq_rope, dk_rope, user, tilingData, &pipePost); \
            opPost.Process(); \
        } else { \
            pipeBase.Destroy(); \
        } \
    } while (0)

#define INVOKE_FAG_GENERAL_S1S2_BN2GS1S2_REGBASE_IMPL_FP16(...) \
    if (ORIG_DTYPE_QUERY == DT_FLOAT16) \
    INVOKE_FAG_GENERAL_S1S2_BN2GS1S2_REGBASE_IMPL(__VA_ARGS__)

#define INVOKE_FAG_GENERAL_S1S2_BN2GS1S2_REGBASE_IMPL_BF16(...) \
    if (ORIG_DTYPE_QUERY == DT_BF16) \
    INVOKE_FAG_GENERAL_S1S2_BN2GS1S2_REGBASE_IMPL(__VA_ARGS__)

// implementation of kernel function
template <uint8_t inputDType, bool isTnd, uint16_t gTemplateType, uint16_t s2TemplateType, uint16_t dTemplateType,
          bool isRope, bool deterministic, bool kvMerge, bool isSinks>
inline __aicore__ void RegbaseSFAG(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                   __gm__ uint8_t* sparse_indices, __gm__ uint8_t* d_out, __gm__ uint8_t* out,
                                   __gm__ uint8_t* softmax_max, __gm__ uint8_t* softmax_sum,
                                   __gm__ uint8_t* actual_seq_qlen, __gm__ uint8_t* actual_seq_kvlen,
                                   __gm__ uint8_t* query_rope, __gm__ uint8_t* key_rope, __gm__ uint8_t* dq,
                                   __gm__ uint8_t* dk, __gm__ uint8_t* dv, __gm__ uint8_t* dq_rope,
                                   __gm__ uint8_t* dk_rope, __gm__ uint8_t* sinks, __gm__ uint8_t* d_sinks,
                                   __gm__ uint8_t* workspace, __gm__ uint8_t* tiling_data)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    TPipe pipeIn;
    SetMaskNorm();
    SetSysWorkspace(workspace);
    __gm__ uint8_t* user = GetUserWorkspace(workspace);
    using fagTiling = optiling::sfag::SparseFlashAttentionGradTilingDataRegbase;
    GET_TILING_DATA_WITH_STRUCT(fagTiling, tiling_data_in, tiling_data);
    const optiling::sfag::SparseFlashAttentionGradTilingDataRegbase* __restrict tilingData = &tiling_data_in;
#if (ORIG_DTYPE_QUERY == DT_FLOAT16)
    INVOKE_FAG_GENERAL_S1S2_BN2GS1S2_REGBASE_IMPL_FP16(half, float, half, false, isTnd, isRope, deterministic, kvMerge,
                                                       isSinks, S2TemplateType(s2TemplateType),
                                                       DTemplateType(dTemplateType));
    return;
#endif

#if (ORIG_DTYPE_QUERY == DT_BF16)
    if constexpr (!isTnd && isRope && !kvMerge && !isSinks) {
        if (tilingData->baseParams.g == 96 && tilingData->baseParams.isHeadNLe64) {
            auto idx = reinterpret_cast<__gm__ int32_t*>(user + tilingData->postTilingData.dSinkWorkSpaceOffset);
            const int len = tilingData->baseParams.s1;
            auto cuts = idx + len * 2048;
            auto sorted = reinterpret_cast<__gm__ int32_t*>(user + tilingData->postTilingData.dqWorkSpaceOffset);
            if ASCEND_IS_AIV {
                TBuf<TPosition::VECCALC> inBuffer, outBuffer, scratch;
                pipeIn.InitBuffer(inBuffer, 2048 * sizeof(int32_t));
                pipeIn.InitBuffer(outBuffer, 2048 * sizeof(int32_t));
                pipeIn.InitBuffer(scratch, 160 * 1024);
                auto input = inBuffer.Get<int32_t>();
                auto output = outBuffer.Get<int32_t>();
                auto tmp = scratch.Get<uint8_t>();
                GlobalTensor<int32_t> source, destination;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparse_indices));
                destination.SetGlobalBuffer(sorted);
                for (int row = GetBlockIdx(); row < len; row += 64) {
                    uint32_t count = Min<uint32_t>(row + 1, 2048);
                    DataCopy(input, source[row * 2048], 2048);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Sort<int32_t, true>(output, input, tmp, count);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopy(destination[row * 2048], output, (count + 7) / 8 * 8);
                    PipeBarrier<PIPE_ALL>();
                }
                pipeIn.Reset();
                constexpr int batchRows = 32;
                TBuf<TPosition::VECCALC> inputY, inputDy, grad;
                pipeIn.InitBuffer(inputY, batchRows * 512 * sizeof(bfloat16_t));
                pipeIn.InitBuffer(inputDy, batchRows * 512 * sizeof(bfloat16_t));
                pipeIn.InitBuffer(grad, batchRows * sizeof(float));
                auto yLocal = inputY.Get<bfloat16_t>();
                auto dyLocal = inputDy.Get<bfloat16_t>();
                auto front = grad.Get<float>();
                GlobalTensor<bfloat16_t> yGm, dyGm;
                yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));
                dyGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(d_out));
                GlobalTensor<float> delta;
                delta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cuts + len * 136 + len / 32 * 40 + 64 * 16));
                for (int row = GetBlockIdx() * batchRows; row < len * 96; row += 64 * batchRows) {
                    DataCopy(yLocal, yGm[static_cast<int64_t>(row) * 512], batchRows * 512);
                    DataCopy(dyLocal, dyGm[static_cast<int64_t>(row) * 512], batchRows * 512);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::MySoftmaxGradFrontCast<bfloat16_t, float, 512, 512>(front, yLocal, dyLocal, batchRows,
                                                                                 512);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopy(delta[row], front, batchRows);
                    PipeBarrier<PIPE_ALL>();
                }
                pipeIn.Reset();
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll<false>();
            if ASCEND_IS_AIV {
                if constexpr (deterministic) {
                    asc_vf_call<SfagTx::Route>(dim3(512), sorted, idx, cuts, len, static_cast<int>(GetBlockIdx()),
                                               SfagBaseApi::GetOrderedGradPlanes(tilingData));
                } else {
                    asc_vf_call<SfagTx::RouteUnordered>(dim3(512), sorted, idx, cuts, len,
                                                        static_cast<int>(GetBlockIdx()),
                                                        SfagBaseApi::GetOrderedGradPlanes(tilingData));
                }
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll<false>();
            if ASCEND_IS_AIV {
                GlobalTensor<int32_t> counter;
                if (GetBlockIdx() < 32) {
                    counter.SetGlobalBuffer(cuts + len * 136 + len / 32 * 40 + GetBlockIdx() * 16);
                    counter.SetValue(0, 0);
                    counter.SetValue(8, 0);
                    DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(counter);
                }
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll<false>();
            sparse_indices = reinterpret_cast<GM_ADDR>(idx);
            INVOKE_FAG_GENERAL_S1S2_BN2GS1S2_REGBASE_IMPL_BF16(bfloat16_t, float, bfloat16_t, false, false, true, false,
                                                               false, false, S2TemplateType(s2TemplateType),
                                                               DTemplateType(dTemplateType));
            return;
        }
    }
    INVOKE_FAG_GENERAL_S1S2_BN2GS1S2_REGBASE_IMPL_BF16(bfloat16_t, float, bfloat16_t, false, isTnd, isRope,
                                                       deterministic, kvMerge, isSinks, S2TemplateType(s2TemplateType),
                                                       DTemplateType(dTemplateType));
    return;
#endif
}
#endif // _SPARSE_FLASH_ATTENTION_GRAD_ENTRY_REGBASE_H_
