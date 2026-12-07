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
 * \file fused_infer_attention_score_arch31.cpp
 * \brief arch31 (KirinX90 / Kirin9030) kernel 入口：只做 tiling key 解码与分发
 */

#include "fia_kernel_dispatch_arch31.h"

using namespace AttentionCommonArch31;

static __aicore__ void fused_infer_attention_arch31(
    __gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value, __gm__ uint8_t* pse_shift,
    __gm__ uint8_t* attenMask, __gm__ uint8_t* actualSeqLengths, __gm__ uint8_t* actualSeqLengthsKV,
    __gm__ uint8_t* deq_scale1, __gm__ uint8_t* quant_scale1, __gm__ uint8_t* deq_scale2, __gm__ uint8_t* quant_scale2,
    __gm__ uint8_t* quant_offset2, __gm__ uint8_t* antiquantScale, __gm__ uint8_t* antiquantOffset,
    __gm__ uint8_t* blocktable, __gm__ uint8_t* queryPaddingSize, __gm__ uint8_t* kvPaddingSize,
    __gm__ uint8_t* keyAntiquantScale, __gm__ uint8_t* keyAntiquantOffset, __gm__ uint8_t* valueAntiquantScale,
    __gm__ uint8_t* valueAntiquantOffset, __gm__ uint8_t* keySharedPrefix, __gm__ uint8_t* valueSharedPrefix,
    __gm__ uint8_t* actualSharedPrefixLen, __gm__ uint8_t* queryRope, __gm__ uint8_t* keyRope,
    __gm__ uint8_t* keyRopeAntiquantScale, __gm__ uint8_t* dequantScaleQuery, __gm__ uint8_t* learnableSink,
    __gm__ uint8_t* qStartIdx, __gm__ uint8_t* kvStartIdx, __gm__ uint8_t* attentionOut, __gm__ uint8_t* softmaxLse,
    __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    (void)pse_shift;
    (void)deq_scale1;
    (void)quant_scale1;
    (void)deq_scale2;
    (void)quant_scale2;
    (void)quant_offset2;
    (void)antiquantScale;
    (void)antiquantOffset;
    (void)blocktable;
    (void)queryPaddingSize;
    (void)kvPaddingSize;
    (void)keyAntiquantScale;
    (void)keyAntiquantOffset;
    (void)valueAntiquantScale;
    (void)valueAntiquantOffset;
    (void)keySharedPrefix;
    (void)valueSharedPrefix;
    (void)actualSharedPrefixLen;
    (void)queryRope;
    (void)keyRope;
    (void)keyRopeAntiquantScale;
    (void)dequantScaleQuery;
    (void)learnableSink;
    (void)qStartIdx;
    (void)kvStartIdx;
    (void)softmaxLse;
    (void)actualSeqLengths;
    (void)actualSeqLengthsKV;

    InitSocState();
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);

    // 供框架预编译/生成 tiling 结构时扫描 keylist；运行期分发由 DispatchArch31 完成。
    TILING_KEY_IS(FIA_ARCH31_KEY_LEGACY_BNSD);
    TILING_KEY_IS(FIA_ARCH31_KEY_LEGACY_BSH);
    TILING_KEY_IS(FIA_ARCH31_KEY_LEGACY_BSND);
    TILING_KEY_IS(FIA_ARCH31_KEY_HP_PREFILL);
    TILING_KEY_IS(FIA_ARCH31_KEY_HP_DECODE);

    FiaArch31Args args{query, key, value, attenMask, attentionOut, workspace, tiling};
    DispatchArch31(static_cast<uint64_t>(TILING_KEY_VAR), args);
}
