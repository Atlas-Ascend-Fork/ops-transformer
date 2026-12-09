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
 * \file fia_arch38_tiling_data.h
 * \brief FIA arch38 的 kernel regbase 输入序列化契约定义（PFATilingDataconvert 的最终输出）
 *
 * 本头文件声明 kernel 直调（`<<<>>>`）接收的 regbase 输入参数序列化结构：
 * 适配结构字段：InputParamsRegbase / MultiCoreParamsRegbase / InitOutputParams，
 * 以及由它们组合成的 FlashAttentionScoreSimplifiedTilingData（即 faTilingAdapter 的类型）。
 * host 侧先在 fia_arch38_tiling_common.h 的 FiaArch38AttentionBaseParams 等中间态上计算，
 * 再经 PFATilingDataconvert 转换写入本文件的 InputParamsRegbase 等最终态，最后落盘到 tiling context。
 * 注意：这些结构参与序列化，字段顺序不能随意变动。
 */

#ifndef FIA_ARCH38_TILING_DATA_H
#define FIA_ARCH38_TILING_DATA_H

#include "register/tilingdata_base.h"

namespace optiling {
namespace arch38 {

// kernel 直调的输入参数（regbase）：由 PFATilingDataconvert 从 host 中间态转换而来
BEGIN_TILING_DATA_DEF(InputParamsRegbase)
TILING_DATA_FIELD_DEF(int64_t, bSize);
TILING_DATA_FIELD_DEF(int64_t, n2Size);
TILING_DATA_FIELD_DEF(int64_t, gSize);
TILING_DATA_FIELD_DEF(int64_t, s1Size);
TILING_DATA_FIELD_DEF(int64_t, s2Size);
TILING_DATA_FIELD_DEF(int64_t, dSize);
TILING_DATA_FIELD_DEF(int64_t, dSizeV);
TILING_DATA_FIELD_DEF(float, scaleValue);
TILING_DATA_FIELD_DEF(int64_t, preTokens);
TILING_DATA_FIELD_DEF(int64_t, nextTokens);
TILING_DATA_FIELD_DEF(uint32_t, bandIndex);

// 1: BSH/BSND, 2: SBH, 3: BNSD
TILING_DATA_FIELD_DEF(uint8_t, layoutType);
// 0: (B,N2,G,S1,S2), 1: (B,1,1,S1,S2), 2: (1,1,1,S1,S2)
TILING_DATA_FIELD_DEF(uint8_t, attenMaskShapeType);
// ALL: 0, NONE: 1, ANY: 2, CAUSAL: 3, BAND: 4 };
TILING_DATA_FIELD_DEF(uint8_t, attenMaskCompressMode);
// 0: high precise, 1: high performance, 2: invalid line high precise
TILING_DATA_FIELD_DEF(uint8_t, implMode);
TILING_DATA_FIELD_DEF(uint8_t, sparseType);
TILING_DATA_FIELD_DEF(uint32_t, attenMaskS2Size);
TILING_DATA_FIELD_DEF(int64_t, s1SparseValidSize);
TILING_DATA_FIELD_DEF(int64_t, s2SparseValidSize);

// PFA
TILING_DATA_FIELD_DEF(uint8_t, isActualSeqLengthsNull);
TILING_DATA_FIELD_DEF(uint8_t, isActualSeqLengthsKVNull);
TILING_DATA_FIELD_DEF(uint32_t, actualSeqLengthsSize);
TILING_DATA_FIELD_DEF(uint32_t, actualSeqLengthsKVSize);
TILING_DATA_FIELD_DEF(uint8_t, isKvContinuous);
TILING_DATA_FIELD_DEF(uint8_t, fromFused);
TILING_DATA_FIELD_DEF(uint8_t, isBSNDOut);
TILING_DATA_FIELD_DEF(uint8_t, isGqa);
TILING_DATA_FIELD_DEF(uint8_t, isSoftMaxLseEnable);
TILING_DATA_FIELD_DEF(uint8_t, isQHasLeftPadding);
TILING_DATA_FIELD_DEF(uint8_t, isKVHasLeftPadding);
TILING_DATA_FIELD_DEF(uint32_t, headNumRatio);
TILING_DATA_FIELD_DEF(uint32_t, attenMaskS1Size);

TILING_DATA_FIELD_DEF(uint8_t, isRowInvalid);
END_TILING_DATA_DEF;

// 多核切分参数（各 core 的 s1 切分区间与负载）
BEGIN_TILING_DATA_DEF(MultiCoreParamsRegbase)
TILING_DATA_FIELD_DEF(int32_t, coreNum);
TILING_DATA_FIELD_DEF(int64_t, s1OuterSize);
TILING_DATA_FIELD_DEF_ARR(uint32_t, 48, bnStartIdx);
TILING_DATA_FIELD_DEF_ARR(int64_t, 48, sparseStartIdx);
END_TILING_DATA_DEF;

// InitOutput 分支（needInit 路径）的输出尺寸参数
BEGIN_TILING_DATA_DEF(InitOutputParams)
TILING_DATA_FIELD_DEF(uint32_t, singleCoreSize);
TILING_DATA_FIELD_DEF(uint8_t, needInit);
TILING_DATA_FIELD_DEF(uint8_t, isOneN);
TILING_DATA_FIELD_DEF_ARR(uint8_t, 2, rsvd);
TILING_DATA_FIELD_DEF(int64_t, totalOutputSize);
TILING_DATA_FIELD_DEF(int64_t, totalSoftMaxLseOutputSize);
END_TILING_DATA_DEF;

// 注册 regbase 序列化类（供 tiling framework 反射/序列化）
REGISTER_TILING_DATA_CLASS(InputParamsRegbaseOp, InputParamsRegbase)
REGISTER_TILING_DATA_CLASS(MultiCoreParamsRegbaseOp, MultiCoreParamsRegbase)
REGISTER_TILING_DATA_CLASS(InitOutputParamsOp, InitOutputParams)

// kernel 直调输入参数的聚合体（faTilingAdapter 的类型），组合上述三个 regbase struct
BEGIN_TILING_DATA_DEF(FlashAttentionScoreSimplifiedTilingData)
TILING_DATA_FIELD_DEF_STRUCT(InputParamsRegbase, inputParamsRegbase);
TILING_DATA_FIELD_DEF_STRUCT(MultiCoreParamsRegbase, multiCoreParamsRegbase);
TILING_DATA_FIELD_DEF_STRUCT(InitOutputParams, initOutputParams);
END_TILING_DATA_DEF;

} // namespace arch38
} // namespace optiling

#endif // FIA_ARCH38_TILING_DATA_H
