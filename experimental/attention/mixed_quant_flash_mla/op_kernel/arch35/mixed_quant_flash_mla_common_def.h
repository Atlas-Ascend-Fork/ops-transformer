/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_flash_mla_common_def.h
 * \brief MixedQuantFlashMla 公共枚举与常量定义（tiling key取值等, 供tiling/kernel/autogen共用）
 *        注意: 常量须位于全局作用域, template_tiling_key的ASCENDC_TPL宏在全局作用域展开
 */

#ifndef MIXED_QUANT_FLASH_MLA_COMMON_DEF_H_
#define MIXED_QUANT_FLASH_MLA_COMMON_DEF_H_
#include "../qfmla_a16c4_contract.h"

// ASCENDC_TPL位宽宏（CANN头文件仅提供1/2/4/8, 与QFA一致在此补充）
#ifndef ASCENDC_TPL_5_BW
#define ASCENDC_TPL_5_BW 5
#endif
#ifndef ASCENDC_TPL_10_BW
#define ASCENDC_TPL_10_BW 10
#endif

// QuantMode（quant_mode 属性在 tiling key 中的取值，本算子仅支持 A16C4）

// InOutLayoutType（本算子仅支持输入/输出均为 TND）
#define InOutLayoutType_TND_TND 0 // 输入TND, 输出TND

// Config: 分块对齐（M=64（cube视角, SOuter=32*cvRatio）, S2Inner=256, D=576, DV=512）
// 与FIA MLA实现及metadata分核mBaseSize=32*cvRatio=64保持一致
#define Config_S1Aligned64_S2Aligned256_DAligned576_DVAligned512 0

// KvLayoutType
#define KvLayoutType_PA_BBND 0
#define KvLayoutType_PA_BNBD 1

// ── A16C4（BF16 Q + FP4 KV）kernel 几何常量 ──────────────────────────────────
// 集中定义 A16C4 路径使用的数据布局与尺寸常量，数值与已验证实现保持一致，
// 避免相同魔数分散在 kernel 各处；命名含义见各常量右侧注释。
constexpr uint32_t A16C4_M_ROWS = qfmla_a16c4::kCubeHalfRows;          // 32-row cube/Q tile (M=32 path)
constexpr uint32_t A16C4_HALF_ROWS = qfmla_a16c4::kCubeHalfRows;       // one 32-row half of an M=64 tile
constexpr uint32_t A16C4_KV_ROWS_PER_AIV = qfmla_a16c4::kKvRowsPerVec; // KV rows prepared per AIV
constexpr uint32_t A16C4_VEC_ROWS_PER_AIV = qfmla_a16c4::kRowsPerVec;  // Q/P rows owned per AIV
constexpr uint32_t A16C4_S2_ROWS = qfmla_a16c4::kKvTileRows;           // KV tile rows (S2 inner)
constexpr uint32_t A16C4_HEAD_DIM_QK = qfmla_a16c4::kQkDim;            // nope 512 + rope 64
constexpr uint32_t A16C4_HEAD_DIM_V = qfmla_a16c4::kValueDim;
constexpr uint32_t A16C4_NOPE_D = qfmla_a16c4::kNopeDim;
constexpr uint32_t A16C4_ROPE_D = qfmla_a16c4::kRopeDim;
constexpr uint32_t A16C4_FP4_ROW_BYTES = qfmla_a16c4::kPackedKvBytes;     // 512 packed E2M1 channels
constexpr uint32_t A16C4_SCALE_GROUP_ELEMS = qfmla_a16c4::kScaleGroup;    // channels per BF16 scale
constexpr uint32_t A16C4_SCALE_GROUPS = qfmla_a16c4::kScaleGroups;        // A16C4_NOPE_D / 32
constexpr uint32_t A16C4_NOPE_GROUP_D = 128;                              // one 4-scale FP4 group
constexpr uint32_t A16C4_NOPE_GROUPS = A16C4_NOPE_D / A16C4_NOPE_GROUP_D; // A16C4_NOPE_D / 128
constexpr uint32_t A16C4_NOPE_GROUP_BYTES = A16C4_NOPE_GROUP_D / qfmla_a16c4::kFp4ValuesPerByte; // 128 packed channels
constexpr uint32_t A16C4_SCALE_GROUPS_PER_CHUNK = A16C4_NOPE_GROUP_D / A16C4_SCALE_GROUP_ELEMS;  // 128 / 32
constexpr uint32_t A16C4_SCALE_GROUP_SHIFT = 5; // log2(A16C4_SCALE_GROUP_ELEMS)
constexpr uint32_t A16C4_SCALE_BCAST_STEP_BLOCKS =
    A16C4_NOPE_GROUP_D / qfmla_a16c4::kBf16BlockElements;                         // 128 elems / 16 per block
constexpr uint32_t A16C4_NZ_TOKEN_STRIDE_ELEMS = qfmla_a16c4::kBf16BlockElements; // one bf16 NZ row
constexpr uint32_t A16C4_NZ_ROW_PITCH = qfmla_a16c4::kNzPitchRows;                // 32 rows + 1 pad row
constexpr uint32_t A16C4_BLOCK_ELEMS = qfmla_a16c4::kBf16BlockElements;           // 32 B of bf16
constexpr uint32_t A16C4_BYTES_BF16 = qfmla_a16c4::kBf16Bytes;
constexpr uint32_t A16C4_FP32_ALIGN_ELEMS = qfmla_a16c4::kFp32BlockElements;     // 32 B of fp32
constexpr uint32_t A16C4_SLOTS = qfmla_a16c4::kKvSlots;                          // KV / softmax ring depth
constexpr uint32_t A16C4_P_SLOTS = qfmla_a16c4::kPSlots;                         // M64 P ring depth
constexpr uint32_t A16C4_K_CHUNK = 128;                                          // K tile per MMAD
constexpr uint32_t A16C4_OUTPUT_NBLOCKS = A16C4_HEAD_DIM_V / A16C4_NOPE_GROUP_D; // A16C4_HEAD_DIM_V / 128
constexpr uint32_t A16C4_P_ROW_BLOCKS =
    A16C4_S2_ROWS * A16C4_BYTES_BF16 / qfmla_a16c4::kDmaBlockBytes;              // 256 B P row / 32 B DMA block
constexpr uint32_t A16C4_P_SRC_PITCH_ROWS = A16C4_HALF_ROWS;                     // 2 x A16C4_VEC_ROWS_PER_AIV
constexpr uint32_t A16C4_SOFTMAX_SLOT_ELEMS = qfmla_a16c4::kSoftmaxHalfElements; // fp32 softmax slot stride
constexpr uint32_t A16C4_INPUT_SLOTS = qfmla_a16c4::kInputSlots;                 // prefetch double buffer
constexpr uint32_t A16C4_MAX_HALVES = qfmla_a16c4::kCubeHalves;                  // M=64 -> two 32-row halves
constexpr uint32_t A16C4_FRACTAL_ELEMS = A16C4_BLOCK_ELEMS * A16C4_BLOCK_ELEMS;  // 16 x 16 bf16 fractal
constexpr uint32_t A16C4_MM1_FLAG = 0;                                           // bmm1 UB half ready/free
constexpr uint32_t A16C4_CROSS_CORE_FLAG_GROUP = 4;                              // CrossCore flag group id
constexpr uint32_t A16C4_PREP_ALIGN_BYTES = qfmla_a16c4::kPrepareGuardBytes;     // UB prep slot guard band
constexpr uint32_t A16C4_L0A_BYTES = qfmla_a16c4::kL0aBytes;
constexpr uint32_t A16C4_L0B_BYTES = qfmla_a16c4::kL0bBytes;
constexpr uint32_t A16C4_L0C_BYTES = qfmla_a16c4::kL0cBytes;
constexpr uint32_t A16C4_L0B_TILE_BYTES = 32 * 1024;
constexpr uint32_t A16C4_AIV1_FLAG_OFFSET = 16; // AIV1 cross-core flag channel
// Metadata profile guard values (words QFMLA_HEAD_M_BASE_SIZE_INDEX / _S2_BASE_SIZE_INDEX).
constexpr uint32_t A16C4_M64_PROFILE_M = qfmla_a16c4::kMRows;
constexpr uint32_t A16C4_PROFILE_S2 = qfmla_a16c4::kKvTileRows;

// 与QFA一致: 编译工具链解析ASCENDC_TPL_BOOL_DECL时通过extract_num提取数字,
// 需将false/true宏替换为0/1, 否则模板tiling参数解析报"values is empty"
#define false 0
#define true 1

// 与kernel侧S1TemplateType/S2TemplateType/DTemplateType（util_regbase.h）取值一致
enum class QfmlaS1TemplateType {
    Aligned16 = 16,
    Aligned64 = 64,
    Aligned128 = 128,
    Aligned256 = 256,
    NotAligned,
};

enum class QfmlaS2TemplateType {
    Aligned16 = 16,
    Aligned32 = 32,
    Aligned64 = 64,
    Aligned128 = 128,
    Aligned256 = 256,
    Aligned512 = 512,
    NotAligned,
};

enum class QfmlaDTemplateType {
    Aligned16 = 16,
    Aligned32 = 32,
    Aligned64 = 64,
    Aligned128 = 128,
    Aligned256 = 256,
    Aligned512 = 512,
    Aligned576 = 576,
    NotAligned,
};

struct QfmlaConfigParams {
    QfmlaS1TemplateType s1;
    QfmlaS2TemplateType s2;
    QfmlaDTemplateType d;
    QfmlaDTemplateType dv;
};

// config → 分块模板参数
static constexpr QfmlaConfigParams ConfigValue[] = {
    {QfmlaS1TemplateType::Aligned64, QfmlaS2TemplateType::Aligned256, QfmlaDTemplateType::Aligned576,
     QfmlaDTemplateType::Aligned512},
};

#endif // MIXED_QUANT_FLASH_MLA_COMMON_DEF_H_
