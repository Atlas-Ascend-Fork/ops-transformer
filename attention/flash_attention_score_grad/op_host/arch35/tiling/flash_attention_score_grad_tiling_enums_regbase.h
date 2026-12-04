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
 * \file flash_attention_score_grad_tiling_enums_regbase.h
 * \brief
 */

#pragma once

#include <cstdint>

namespace optiling {
namespace fag {

enum class InputIndex : uint32_t {
    QUERY = 0,
    KEY,
    VALUE,
    DY,
    PSE_SHIFT,
    DROP_MASK,
    PADDING_MASK,
    ATTEN_MASK,
    SOFTMAX_MAX,
    SOFTMAX_SUM,
    SOFTMAX_IN,
    ATTENTION_IN,
    PREFIX_N,
    ACTUAL_SEQ_Q_LEN,
    ACTUAL_SEQ_KV_LEN,
    Q_START_IDX,
    KV_START_IDX,
    D_SCALE_Q,
    D_SCALE_K,
    D_SCALE_V,
    D_SCALE_DY,
    D_SCALE_O,
    QUERY_ROPE_IDX,
    KEY_ROPE_IDX,
    SINK_IDX,
    D_SCALE_DS_IDX,
    D_SCALE_P_IDX
};

enum class AttenMaskCompressMode : uint8_t {
    NO_COMPRESS_MODE = 0,
    LEFT_UP_CAUSAL_MODE,
    RIGHT_DOWN_CAUSAL_MODE,
    BAND_EQUAL_S_MODE,
    PREFIX_COMPRESS_MODE,
    RIGHT_DOWN_CASUAL_BAND_MODE,
    BAND_LEFT_UP_CASUAL_MODE
};

enum class AttrIndex : uint32_t {
    SCALE_VALUE = 0,
    KEEP_PROB,
    PRE_TOKENS,
    NEXT_TOKENS,
    HEAD_NUM,
    INPUT_LAYOUT,
    INNER_PRECISE,
    SPARSE_MODE,
    PSETYPE,
    SEED,
    OFFSET,
    OUT_TYPE,
    TND_SOFTMAX_IN
};

enum class PseShapeType : uint32_t {
    PSE_SHAPE_TYPE_BNSS,
    PSE_SHAPE_TYPE_BN1S,
    PSE_SHAPE_TYPE_1NSS,
    PSE_SHAPE_TYPE_BNHS,
    PSE_SHAPE_TYPE_1NHS,
    PSE_B_N2_G_SLOPE,
    PSE_1_N2_G_SLOPE
};

enum class PseType : uint8_t {
    PSE_OUTER_MUL_ADD_TYPE = 0,
    PSE_OUTER_ADD_MUL_TYPE, // default
    PSE_INNER_MUL_ADD_TYPE,
    PSE_INNER_MUL_ADD_SQRT_TYPE,
    PSE_INVALID_TYPE
};

enum class AttenDataType : uint32_t {
    ATTEN_MASK_TYPE_SAME = 0,   // 0 表示 AttenMask 数据类型与 qkv 一致
    ATTEN_MASK_TYPE_U8_BOOL = 1 // 1 表示 AttenMask 数据类型为 u8 bool
};

enum class SparseMode : uint32_t {
    NO_MASK = 0, // 未传入attenmask，不做mask操作
    ALL_MASK,
    LEFT_UP_CAUSAL,        // 左上角点划分的三角部分
    RIGHT_DOWN_CAUSAL = 3, // 右下角点划分的下三角部分
    BAND = 4,
    PREFIX = 5,
    PREFIX_COMPRESS = 6,
    RIGHT_DOWN_CASUAL_BAND = 7,
    BAND_LEFT_UP_CASUAL = 8
};

enum class ConstAxisTemplateType : uint32_t {
    AlignTo16 = 1,
    AlignTo32 = 2,
    AlignTo64 = 3,
    AlignTo128 = 4,
    AlignTo256 = 5,
    AlignTo512 = 6,

    AlignTo48 = 7,
    AlignTo80 = 8,
    AlignTo96 = 9,
    AlignTo112 = 10,
    AlignTo160 = 11,
    AlignTo192 = 12,
    AlignTo224 = 13,
    Other = 0
};

enum class ConstAxisTemplateNum : uint32_t {
    NUM1 = 1,
    NUM16 = 16,
    NUM32 = 32,
    NUM64 = 64,
    NUM80 = 80,
    NUM96 = 96,
    NUM112 = 112,
    NUM128 = 128,
    NUM114 = 144,
    NUM160 = 160,
    NUM176 = 176,
    NUM192 = 192,
    NUM208 = 208,
    NUM224 = 224,
    NUM240 = 240,
    NUM256 = 256,
    NUM512 = 512,
    NUM768 = 768,
};

enum class SplitAxisEnum : uint32_t {
    BN2GS1S2 = 0,
    BN2 = 1,
    B = 2,
    N2 = 3,
    BN2GS1 = 4,
    BN2S2 = 5,
    NONE = 9
};

enum class AttenMaskShapeType : uint32_t {
    ATTENMASKBN2GS1S2,
    ATTENMASKBS1S2,
    ATTENMASKS1S2,
    ATTENMASKTT = 99
};

enum class PseLayoutType : uint32_t {
    pseS1S2 = 0,
    pse1S2 = 1,
    pseSlopeBn = 2,
    pseSlopeN = 3
};

enum class SparseType : uint8_t {
    DENSE = 0,
    CASUAL = 1,
    BAND = 2,
    UNSUPPORTED = 3 // 超L2优化暂不支持sparse的场景
};

enum class DeterSparseType : uint32_t {
    NO_DETER = 0,  // 非确定性
    DETER_OLD = 1, // 确定性老实现方案
    DETER_DENSE = 2,
    DETER_CAUSAL = 3,
    DETER_BAND = 4
};

} // namespace fag
} // namespace optiling
