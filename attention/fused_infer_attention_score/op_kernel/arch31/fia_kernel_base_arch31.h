/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fia_kernel_base_arch31.h
 * \brief arch31 kernel 公共基类：tiling 解析 / GM 绑定 / workspace 切分
 *
 * 各 kernel（legacy / hp_prefill / hp_decode）继承本类，只实现自己的 Process()，
 * 避免 HP_PATH 作为模板参数把所有代码路径编进同一实例。
 */
#ifndef FIA_KERNEL_BASE_ARCH31_H
#define FIA_KERNEL_BASE_ARCH31_H

#include "fia_public_define_arch31.h"

using namespace AttentionCommonArch31;
using AttentionCommon::Min;
using AttentionCommon::Max;
using AttentionCommon::CeilDiv;

namespace AttentionCommonArch31 {

template <typename FIAT>
class FiaKernelBaseArch31 {
public:
    using Q_T = typename FIAT::queryType;
    using KV_T = typename FIAT::kvType;
    using OUT_T = typename FIAT::outputType;

    __aicore__ inline FiaKernelBaseArch31() {}

public:
    __aicore__ inline void ParseTilingData(const FusedInferAttentionScoreTilingData* __restrict tilingData)
    {
        // baseParams
        constInfo.scaleValue = tilingData->baseParams.scaleValue;
        constInfo.batchSize = tilingData->baseParams.bSize;
        constInfo.gSize = tilingData->baseParams.gSize;
        constInfo.kvHeadNum = tilingData->baseParams.n2Size;
        constInfo.qHeadNum = constInfo.gSize * constInfo.kvHeadNum;
        constInfo.qSeqSize = tilingData->baseParams.s1Size;
        constInfo.kvSeqSize = tilingData->baseParams.s2Size;
        constInfo.headDim = tilingData->baseParams.headDim;

        // maskParams：仅保留"是否携带 tensor mask"单一信息
        uint32_t maskFlagField = tilingData->maskParams.attenMaskFlag;
        constInfo.attenMaskTensorFlag = ((maskFlagField & 0x1u) != 0);
        constInfo.attenMaskBatchStride = tilingData->maskParams.attenMaskBatchStride;

        // innerSplitParams
        constInfo.mBaseSize = tilingData->innerSplitParams.mBaseSize;
        constInfo.nBaseSize = tilingData->innerSplitParams.s2BaseSize;
        constInfo.nBaseUb = constInfo.nBaseSize;
        constInfo.dTile = tilingData->innerSplitParams.dTile;
        constInfo.kTileQK = tilingData->innerSplitParams.kTileQK;
        constInfo.nTileV = tilingData->innerSplitParams.nTileV;
        constInfo.mBaseDeal = tilingData->innerSplitParams.mBaseDeal;
        constInfo.needSplitD = (tilingData->innerSplitParams.needSplitD != 0);
        constInfo.dInner = static_cast<uint32_t>(constInfo.headDim);
        constInfo.nDealMax = constInfo.nBaseSize;
        constInfo.kTileV = tilingData->innerSplitParams.kTileV;

        // workspaceParams
        constInfo.mm1ResGmSize = tilingData->workspaceParams.mm1ResSize;
        constInfo.mm2ResGmSize = tilingData->workspaceParams.mm2ResSize;
        constInfo.softmaxPFp16GmSize = constInfo.mm1ResGmSize;

        constInfo.maskMDeal = static_cast<uint32_t>(constInfo.qSeqSize);

        constInfo.bwBench = (tilingData->fdParams.reserved == FIA_ARCH31_BW_BENCH_MAGIC);
        constInfo.bwBenchRepeat = tilingData->baseParams.needInit;
    }

    __aicore__ inline void InitBase(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
                                    __gm__ uint8_t* attenMask, __gm__ uint8_t* attentionOut, __gm__ uint8_t* workspace,
                                    __gm__ uint8_t* tiling)
    {
        GET_TILING_DATA_WITH_STRUCT(FusedInferAttentionScoreTilingData, tiling_data_in_arch31, tiling);
        const FusedInferAttentionScoreTilingData* __restrict tiling_data_arch31 = &tiling_data_in_arch31;

        ParseTilingData(tiling_data_arch31);

        queryGm.SetGlobalBuffer((__gm__ Q_T*)query);
        ListTensorDesc keyListTensorDesc((__gm__ void*)(key));
        __gm__ uint8_t* keyData = (__gm__ uint8_t*)keyListTensorDesc.GetDataPtr<__gm__ uint8_t>(0);
        keyGm.SetGlobalBuffer((__gm__ KV_T*)keyData);
        ListTensorDesc valueListTensorDesc((__gm__ void*)(value));
        __gm__ uint8_t* valueData = (__gm__ uint8_t*)valueListTensorDesc.GetDataPtr<__gm__ uint8_t>(0);
        valueGm.SetGlobalBuffer((__gm__ KV_T*)valueData);
        attentionOutGm.SetGlobalBuffer((__gm__ OUT_T*)attentionOut);
        if (attenMask != nullptr) {
            attenMaskGm.SetGlobalBuffer((__gm__ uint8_t*)attenMask);
        }
        hasTensorMask_ = (attenMask != nullptr && constInfo.attenMaskTensorFlag);

        // HP prefill 不使用 GM 中间缓存，此时 workspace 大小为 0，跳过绑定。
        const uint64_t totalWorkspace = constInfo.mm1ResGmSize + constInfo.softmaxPFp16GmSize + constInfo.mm2ResGmSize;
        if (totalWorkspace > 0) {
            __gm__ uint8_t* user = GetUserWorkspace(workspace);
            uint64_t offset = 0;
            if (constInfo.mm1ResGmSize > 0) {
                mm1ResGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(user + offset));
            }
            offset += constInfo.mm1ResGmSize * sizeof(half);
            if (constInfo.softmaxPFp16GmSize > 0) {
                softmaxPFp16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(user + offset));
            }
            offset += constInfo.softmaxPFp16GmSize * sizeof(half);
            if (constInfo.mm2ResGmSize > 0) {
                mm2ResGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(user + offset));
            }
        }
    }

    __aicore__ inline uint32_t HeadDim() const
    {
        return FIAT::headDim != 0U ? FIAT::headDim : static_cast<uint32_t>(constInfo.headDim);
    }

    GlobalTensor<Q_T> queryGm;
    GlobalTensor<KV_T> keyGm;
    GlobalTensor<KV_T> valueGm;
    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<uint8_t> attenMaskGm;

    GlobalTensor<half> mm1ResGm;
    GlobalTensor<half> softmaxPFp16Gm;
    GlobalTensor<half> mm2ResGm;

    ConstInfoArch31 constInfo{};

    bool hasTensorMask_ = false;
};

} // namespace AttentionCommonArch31

#endif // FIA_KERNEL_BASE_ARCH31_H
