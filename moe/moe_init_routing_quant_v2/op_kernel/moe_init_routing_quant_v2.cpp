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
 * \file moe_init_routing_quant_v2.cpp
 * \brief
 */
#include "inner/moe_v2_sort_one_core_inner.h"
#include "inner/moe_v2_sort_multi_core_inner.h"
#include "inner/moe_v2_mrgsort_out_inner.h"
#include "inner/moe_v2_mrgsort_inner.h"
#include "inner/moe_v2_expert_token_out_inner.h"
#include "inner/moe_v2_src_to_dst_op_inner.h"
#include "inner/moe_v2_src_to_dst_with_capacity_inner.h"
#include "moe_v2_fullload_quant.h"
#include "moe_v2_fullload_dynamic_quant.h"
#include "moe_v2_gather_quant.h"
#include "moe_v2_gather_dynamic_quant.h"
#include "moe_v2_src_to_dst_and_gather.h"

using namespace AscendC;
using namespace MoeInitRoutingQuantV2;
extern "C" __global__ __aicore__ void moe_init_routing_quant_v2(
    GM_ADDR x, GM_ADDR expertIdx, GM_ADDR scale, GM_ADDR offset, GM_ADDR expandedX, GM_ADDR expandedRowIdx,
    GM_ADDR expertTokensCountOrCumsum, GM_ADDR expertTokensBeforeCapacity, GM_ADDR dynamicQuantScale, GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (g_coreType == AIC) {
        return;
    }

    GET_TILING_DATA(tilingData, tiling);
    if (workspace == nullptr) {
        return;
    }

    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    auto t = &tilingData;
    if (t->n == 0 || t->k == 0) {
        // 空输入：绕过排序/直方图/数据搬运与对应队列初始化，仅按输出语义清零。
        // Drop/Pad 空输入的 expandedX（及动态量化的 dynamicQuantScale）全为 padding，
        // 复用 srcToDst 子算子的空输入填 0 分支：其队列尺寸由 host 空输入 tiling
        // 保证非零，且按列切分逐块写出，字节精确，无需依赖 int8 整块清零接口。
        // count 类输出仅 block 0 写且无核间消费者，kernel 结束排空即全局可见。
        // 清零 API（InitOutput/InitGlobalMemory）依赖 TPipe 提供 UB 栈空间与事件 ID，
        // 必须在本分支内先构造 TPipe；Destroy 会执行 PIPE_ALL 屏障，保证 GM 写完成。
        TPipe clearPipe;
        if (GetBlockIdx() == 0) {
            if (t->expertTokensCountOrCumsumFlag > 0 && t->expertNum > 0) {
                GlobalTensor<int32_t> countOrCumsumGm;
                countOrCumsumGm.SetGlobalBuffer((__gm__ int32_t*)expertTokensCountOrCumsum, t->expertNum);
                InitGlobalMemory(countOrCumsumGm, t->expertNum, 0);
            }
            if (t->expertTokensBeforeCapacityFlag == 1 && t->expertNum > 0) {
                GlobalTensor<int32_t> beforeCapacityGm;
                beforeCapacityGm.SetGlobalBuffer((__gm__ int32_t*)expertTokensBeforeCapacity, t->expertNum);
                InitGlobalMemory(beforeCapacityGm, t->expertNum, 0);
            }
        }
        if (t->dropPadMode == 1) {
            if (t->cols > 0) {
                if (TILING_KEY_IS(10100) || TILING_KEY_IS(10110)) {
                    MoeV2SrcToDstWithCapacity<int8_t, MoeInitRoutingQuantV2TilingData> srcToDstWithCapacityOp;
                    srcToDstWithCapacityOp.Init(expandedRowIdx, expandedX, userWS, t, &clearPipe);
                    srcToDstWithCapacityOp.Process();
                } else if (TILING_KEY_IS(11100) || TILING_KEY_IS(11110)) {
                    MoeV2SrcToDstAndGather<DTYPE_X, MoeInitRoutingQuantV2TilingData> srcToDstAndGatherOp;
                    srcToDstAndGatherOp.Init(x, scale, expandedRowIdx, expandedX, dynamicQuantScale, userWS, t,
                                             &clearPipe);
                    srcToDstAndGatherOp.Process();
                }
            } else if (TILING_KEY_IS(11100) || TILING_KEY_IS(11110)) {
                // H=0（cols==0）：expandedX 为 0 字节无需填 0；绕过 srcToDst 的 0 尺寸
                // 队列初始化，仅由 block 0 直接清零 dynamicQuantScale（大小 E*C 与 cols 无关）
                if (GetBlockIdx() == 0) {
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
    if (TILING_KEY_IS(20000)) { // quant full load
        TPipe sortPipe;
        MoeV2FullLoadQuant<DTYPE_X> op;
        op.Init(x, expertIdx, scale, offset, expandedX, expandedRowIdx, expertTokensCountOrCumsum, userWS, t,
                &sortPipe);
        op.Process();
        sortPipe.Destroy();
        return;
    } else if (TILING_KEY_IS(21000)) { // dynamic quant full load
        TPipe sortPipe;
        MoeV2FullLoadDynamicQuant<DTYPE_X, DTYPE_EXPANDED_X> op;
        op.Init(x, expertIdx, expandedX, expandedRowIdx, expertTokensCountOrCumsum, scale, dynamicQuantScale, userWS, t,
                &sortPipe);
        op.Process();
        sortPipe.Destroy();
        return;
    }

    // sort
    if (TILING_KEY_IS(10000) || TILING_KEY_IS(10100) || TILING_KEY_IS(11000) || TILING_KEY_IS(11100)) {
        TPipe sortPipe;
        MoeV2SortOneCore op;
        op.Init<MoeInitRoutingQuantV2TilingData>(expertIdx, expertTokensCountOrCumsum, expertTokensBeforeCapacity,
                                                 userWS, t, &sortPipe);
        op.Process();
        sortPipe.Destroy();
    } else if (TILING_KEY_IS(10010) || TILING_KEY_IS(10110) || TILING_KEY_IS(11010) || TILING_KEY_IS(11110)) {
        TPipe sortPipe;
        MoeV2SortMultiCore op;
        op.Init<MoeInitRoutingQuantV2TilingData>(expertIdx, expertTokensCountOrCumsum, expertTokensBeforeCapacity,
                                                 userWS, t, &sortPipe);
        op.Process();
        sortPipe.Destroy();
    }

    if (TILING_KEY_IS(10000) || TILING_KEY_IS(10010) || TILING_KEY_IS(11000) || TILING_KEY_IS(11010)) {
        if (t->expertTokensCountOrCumsumFlag != EXERPT_TOKENS_NONE) {
            TPipe expertTokenOutPipe;
            MoeV2ExpertTokenOut expertTokenOutOp;
            expertTokenOutOp.Init<MoeInitRoutingQuantV2TilingData>(
                expertTokensCountOrCumsum, expertTokensBeforeCapacity, expandedRowIdx, userWS, t, &expertTokenOutPipe);
            expertTokenOutOp.Process();
            expertTokenOutPipe.Destroy();
        }
        TPipe srcToDstPipe;
        MoeV2SrcToDstOp srcToDstOp;
        srcToDstOp.Init<MoeInitRoutingQuantV2TilingData>(expandedRowIdx, userWS, t, &srcToDstPipe);
        srcToDstOp.Process();
        srcToDstPipe.Destroy();
    } else if (TILING_KEY_IS(10100) || TILING_KEY_IS(10110) || TILING_KEY_IS(11100) || TILING_KEY_IS(11110)) {
        TPipe expertTokenOutPipe;
        MoeV2ExpertTokenOut expertTokenOutOp;
        expertTokenOutOp.Init<MoeInitRoutingQuantV2TilingData>(expertTokensCountOrCumsum, expertTokensBeforeCapacity,
                                                               expandedRowIdx, userWS, t, &expertTokenOutPipe);
        expertTokenOutOp.Process();
        expertTokenOutPipe.Destroy();

        if (TILING_KEY_IS(10100) || TILING_KEY_IS(10110)) {
            TPipe srcToDstPipe;
            MoeV2SrcToDstWithCapacity<int8_t, MoeInitRoutingQuantV2TilingData> srcToDstWithCapacityOp;
            srcToDstWithCapacityOp.Init(expandedRowIdx, expandedX, userWS, t, &srcToDstPipe);
            srcToDstWithCapacityOp.Process();
            srcToDstPipe.Destroy();
        } else {
            TPipe srcToDstGatherPipe;
            MoeV2SrcToDstAndGather<DTYPE_X, MoeInitRoutingQuantV2TilingData> srcToDstAndGatherOp;
            srcToDstAndGatherOp.Init(x, scale, expandedRowIdx, expandedX, dynamicQuantScale, userWS, t,
                                     &srcToDstGatherPipe);
            srcToDstAndGatherOp.Process();
            srcToDstGatherPipe.Destroy();
            return;
        }
    }

    if (TILING_KEY_IS(10000) || TILING_KEY_IS(10010) || TILING_KEY_IS(10100) || TILING_KEY_IS(10110)) {
        TPipe gatherPipe;
        MoeV2GatherQuant<DTYPE_X> gatherQuantOp;
        gatherQuantOp.Init(x, scale, offset, expandedRowIdx, expandedX, userWS, t, &gatherPipe);
        gatherQuantOp.Process();
        gatherPipe.Destroy();
    } else if (TILING_KEY_IS(11000) || TILING_KEY_IS(11010)) {
        TPipe gatherPipe;
        MoeV2GatherDynamicQuant<DTYPE_X, DTYPE_EXPANDED_X> gatherDynamicQuantOp;
        gatherDynamicQuantOp.Init(x, scale, expandedRowIdx, expandedX, dynamicQuantScale, userWS, t, &gatherPipe);
        gatherDynamicQuantOp.Process();
        gatherPipe.Destroy();
    }
}
