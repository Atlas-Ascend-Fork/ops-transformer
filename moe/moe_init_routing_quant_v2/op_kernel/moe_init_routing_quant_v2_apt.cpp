/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file moe_init_routing_quant_v2_apt.cpp
 * \brief
 */
#include "arch35/moe_v2_sort_one_core_quant_arch35.h"
#include "arch35/moe_v2_sort_multi_core_quant_arch35.h"
#include "arch35/moe_v2_mrgsort_out_quant_arch35.h"
#include "arch35/moe_v2_mrgsort_quant_arch35.h"

#include "arch35/moe_v2_expert_token_out_simt_quant_v2.h"
#include "arch35/moe_v2_expert_token_out_regbase.h"
#include "arch35/moe_v2_src_to_dst_op_simt_quant_arch35.h"
#include "arch35/moe_v2_src_to_dst_with_capacity_simt_quant_v2.h"
#include "arch35/moe_v2_gather_quant_simt.h"
#include "arch35/moe_v2_gather_dynamic_quant_droppad.h"
#include "arch35/moe_v2_gather_dynamic_quant_dropless.h"

using namespace AscendC;
using namespace MoeInitRoutingQuantV2;
extern "C" __global__ __aicore__ void moe_init_routing_quant_v2(
    GM_ADDR x, GM_ADDR expertIdx, GM_ADDR scale, GM_ADDR offset, GM_ADDR expandedX, GM_ADDR expandedRowIdx,
    GM_ADDR expertTokensCountOrCumsum, GM_ADDR expertTokensBeforeCapacity, GM_ADDR dynamicQuantScale, GM_ADDR workspace,
    GM_ADDR tiling)
{
    if (g_coreType == AIC) {
        return;
    }

    REGISTER_TILING_DEFAULT(MoeInitRoutingQuantV2Arch35TilingData);
    GET_TILING_DATA_WITH_STRUCT(MoeInitRoutingQuantV2Arch35TilingData, tilingData, tiling);

    if (workspace == nullptr) {
        return;
    }

    // The host reserves no system prefix; workspace starts at operator scratch.
    GM_ADDR userWS = GetSysWorkSpacePtr();
    if (userWS == nullptr) {
        return;
    }

    auto t = &tilingData;
    if (t->n == 0 || t->k == 0) {
        // 空输入：无 token 数据需要排序/直方图/搬运，绕过常规子算子流程与队列初始化，
        // 清零 API（InitOutput/InitGlobalMemory）依赖 TPipe 提供 UB 栈空间与事件 ID，
        // 必须在本分支内先构造 TPipe；Destroy 会执行 PIPE_ALL 屏障，保证 GM 写完成。
        // 仅按输出语义清零：expertTokensCountOrCumsum（非Drop/Pad且flag>0时）、
        // expertTokensBeforeCapacity（Drop/Pad且flag=1时）、expandedX（Drop/Pad全padding）、
        // dynamicQuantScale（Drop/Pad动态量化）。仅 block 0 写且无核间消费者，
        // kernel 结束排空即全局可见，无需额外 SyncAll
        TPipe clearPipe;
        if (GetBlockIdx() == 0) {
            if (t->expertTokensCountOrCumsumFlag > 0 && t->expertNum > 0) {
                GlobalTensor<int32_t> countOrCumsumGm;
                countOrCumsumGm.SetGlobalBuffer((__gm__ int32_t*)expertTokensCountOrCumsum, t->expertNum);
                InitOutput(countOrCumsumGm, t->expertNum, 0);
            }
            if (t->expertTokensBeforeCapacityFlag == 1 && t->expertNum > 0) {
                GlobalTensor<int32_t> beforeCapacityGm;
                beforeCapacityGm.SetGlobalBuffer((__gm__ int32_t*)expertTokensBeforeCapacity, t->expertNum);
                InitOutput(beforeCapacityGm, t->expertNum, 0);
            }
            // InitOutput 的 MTE3 读可能仍在途，后续 InitGlobalMemory 会复用同一块 UB 栈空间
            PipeBarrier<PIPE_MTE3>();
            if (t->dropPadMode == 1) {
                // H=0（cols==0）时 expandedX 为 0 字节，跳过清零以避免 0 长度搬运；
                // dynamicQuantScale 大小为 E*C，与 cols 无关，Drop/Pad 下恒大于 0
                int64_t expandedXSize = t->expertNum * t->expertCapacity * t->cols;
                if (expandedXSize > 0) {
                    GlobalTensor<uint8_t> expandedXGm;
                    expandedXGm.SetGlobalBuffer((__gm__ uint8_t*)expandedX, expandedXSize);
                    InitGlobalMemory(expandedXGm, expandedXSize, static_cast<uint8_t>(0));
                }
                if (TILING_KEY_IS(11100) || TILING_KEY_IS(11110)) {
                    int64_t dynamicQuantScaleSize = t->expertNum * t->expertCapacity;
                    if (dynamicQuantScaleSize > 0) {
                        GlobalTensor<float> dynamicQuantScaleGm;
                        dynamicQuantScaleGm.SetGlobalBuffer((__gm__ float*)dynamicQuantScale, dynamicQuantScaleSize);
                        InitGlobalMemory(dynamicQuantScaleGm, dynamicQuantScaleSize, 0.0f);
                    }
                }
            }
        }
        clearPipe.Destroy();
        return;
    }
    bool histWithRegBase = t->histWithRegBase == 1;

    // sort
    if (TILING_KEY_IS(10000) || TILING_KEY_IS(10100) || TILING_KEY_IS(11000) || TILING_KEY_IS(11100)) {
        TPipe sortPipe;
        MoeV2SortOneCore op;
        op.Init<MoeInitRoutingQuantV2Arch35TilingData>(expertIdx, expertTokensCountOrCumsum, expertTokensBeforeCapacity,
                                                       userWS, t, &sortPipe);
        op.Process();
        sortPipe.Destroy();
    } else if (TILING_KEY_IS(10010) || TILING_KEY_IS(10110) || TILING_KEY_IS(11010) || TILING_KEY_IS(11110)) {
        TPipe sortPipe;
        MoeV2SortMultiCore op;
        op.Init<MoeInitRoutingQuantV2Arch35TilingData>(expertIdx, expertTokensCountOrCumsum, expertTokensBeforeCapacity,
                                                       userWS, t, &sortPipe);
        op.Process();
        sortPipe.Destroy();
    }

    if (TILING_KEY_IS(10000) || TILING_KEY_IS(10010) || TILING_KEY_IS(11000) || TILING_KEY_IS(11010)) {
        if (t->expertTokensCountOrCumsumFlag != EXERPT_TOKENS_NONE) {
            if (histWithRegBase) {
                TPipe expertTokenRegOutPipe;
                MoeV2ExpertTokenOutRegBase expertTokenRegOutOp;
                expertTokenRegOutOp.Init<MoeInitRoutingQuantV2Arch35TilingData>(
                    expertTokensCountOrCumsum, expertTokensBeforeCapacity, expandedRowIdx, userWS, t,
                    &expertTokenRegOutPipe);
                expertTokenRegOutOp.Process();
                expertTokenRegOutPipe.Destroy();

                TPipe expertTokenOutPipe;
                MoeV2ExpertTokenOutSimt expertTokenOutOpSimt;
                expertTokenOutOpSimt.Init<MoeInitRoutingQuantV2Arch35TilingData>(
                    expertTokensCountOrCumsum, expertTokensBeforeCapacity, expandedRowIdx, userWS, t,
                    &expertTokenOutPipe);
                expertTokenOutOpSimt.Process<false>();
                expertTokenOutPipe.Destroy();
            } else {
                TPipe expertTokenOutPipe;
                MoeV2ExpertTokenOutSimt expertTokenOutOpSimt;
                expertTokenOutOpSimt.Init<MoeInitRoutingQuantV2Arch35TilingData>(
                    expertTokensCountOrCumsum, expertTokensBeforeCapacity, expandedRowIdx, userWS, t,
                    &expertTokenOutPipe);
                expertTokenOutOpSimt.Process<true>();
                expertTokenOutPipe.Destroy();
            }
        }
        MoeV2SrcToDstOpSimt srcToDstOpSimt;
        srcToDstOpSimt.Init<MoeInitRoutingQuantV2Arch35TilingData>(expandedRowIdx, userWS, t);
        srcToDstOpSimt.Process();

    } else if (TILING_KEY_IS(10100) || TILING_KEY_IS(10110) || TILING_KEY_IS(11100) || TILING_KEY_IS(11110)) {
        if (histWithRegBase) {
            TPipe expertTokenRegOutPipe;
            MoeV2ExpertTokenOutRegBase expertTokenRegOutOp;
            expertTokenRegOutOp.Init<MoeInitRoutingQuantV2Arch35TilingData>(expertTokensCountOrCumsum,
                                                                            expertTokensBeforeCapacity, expandedRowIdx,
                                                                            userWS, t, &expertTokenRegOutPipe);
            expertTokenRegOutOp.Process();
            expertTokenRegOutPipe.Destroy();

            TPipe expertTokenOutPipe;
            MoeV2ExpertTokenOutSimt expertTokenOutOpSimt;
            expertTokenOutOpSimt.Init<MoeInitRoutingQuantV2Arch35TilingData>(
                expertTokensCountOrCumsum, expertTokensBeforeCapacity, expandedRowIdx, userWS, t, &expertTokenOutPipe);
            expertTokenOutOpSimt.Process<false>();
            expertTokenOutPipe.Destroy();
        } else {
            TPipe expertTokenOutPipe;
            MoeV2ExpertTokenOutSimt expertTokenOutOpSimt;
            expertTokenOutOpSimt.Init<MoeInitRoutingQuantV2Arch35TilingData>(
                expertTokensCountOrCumsum, expertTokensBeforeCapacity, expandedRowIdx, userWS, t, &expertTokenOutPipe);
            expertTokenOutOpSimt.Process<true>();
            expertTokenOutPipe.Destroy();
        }

        MoeV2SrcToDstWithCapacitySimt<int8_t, MoeInitRoutingQuantV2Arch35TilingData> srcToDstWithCapacityOpSimt;
        srcToDstWithCapacityOpSimt.Init(expandedRowIdx, expandedX, userWS, t);
        srcToDstWithCapacityOpSimt.Process();
    }

    if (TILING_KEY_IS(10000) || TILING_KEY_IS(10010) || TILING_KEY_IS(10100) || TILING_KEY_IS(10110)) {
        TPipe gatherPipe;
        MoeV2GatherQuant<DTYPE_X> gatherQuantOp;
        gatherQuantOp.Init(x, scale, offset, expandedRowIdx, expandedX, userWS, t, &gatherPipe);
        gatherQuantOp.Process();
        gatherPipe.Destroy();
    } else if (TILING_KEY_IS(11000) || TILING_KEY_IS(11010)) {
        TPipe gatherPipe;
        MoeV2GatherDynamicQuantDropless<DTYPE_X> gatherDynamicQuantDroplessOp;
        gatherDynamicQuantDroplessOp.Init(x, scale, expandedRowIdx, expandedX, dynamicQuantScale, userWS, t,
                                          &gatherPipe);
        gatherDynamicQuantDroplessOp.Process();
        gatherPipe.Destroy();
    } else if (TILING_KEY_IS(11100) || TILING_KEY_IS(11110)) {
        TPipe gatherPipe;
        MoeV2GatherDynamicQuantDroppad<DTYPE_X> gatherDynamicQuantDroppadOp;
        gatherDynamicQuantDroppadOp.Init(x, scale, expandedRowIdx, expandedX, dynamicQuantScale, userWS, t,
                                         &gatherPipe);
        gatherDynamicQuantDroppadOp.Process();
        gatherPipe.Destroy();
    }
}
