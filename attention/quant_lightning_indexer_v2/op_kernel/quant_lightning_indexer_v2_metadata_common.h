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
 * \file quant_lightning_indexer_v2_metadata_common.h
 * \brief
 */

#ifndef QUANT_LIGHTNING_INDEXER_V2_METADATA_COMMON_H
#define QUANT_LIGHTNING_INDEXER_V2_METADATA_COMMON_H

#include <cstdint>

namespace optiling {

// Constants
// 总长度按1024个int32元素对齐，扩展区在动态分核信息之后。
inline constexpr uint32_t QLI_V2_METADATA_ALIGNMENT = 1024;

using QLI_V2_METADATA_T = int32_t;

inline constexpr uint32_t QLI_V2_METADATA_SIZE = 8;
inline constexpr uint32_t QLD_V2_METADATA_SIZE = 8;

// 扩展区起点由实际核数确定，与调用方分配的缓冲区总长度无关
#ifdef __CCE_AICORE__
__aicore__ inline constexpr uint64_t GetQliV2MetadataExtensionOffset(uint32_t aicNum, uint32_t aivNum)
#else
inline constexpr uint64_t GetQliV2MetadataExtensionOffset(uint32_t aicNum, uint32_t aivNum)
#endif
{
    return static_cast<uint64_t>(aicNum) * QLI_V2_METADATA_SIZE + static_cast<uint64_t>(aivNum) * QLD_V2_METADATA_SIZE;
}

#ifdef __CCE_AICORE__
__aicore__ inline constexpr uint64_t GetQliV2MetadataSize(uint32_t aicNum, uint32_t aivNum)
#else
inline constexpr uint64_t GetQliV2MetadataSize(uint32_t aicNum, uint32_t aivNum)
#endif
{
    const uint64_t coreSize = GetQliV2MetadataExtensionOffset(aicNum, aivNum);
    return (coreSize + QLI_V2_METADATA_ALIGNMENT - 1) / QLI_V2_METADATA_ALIGNMENT * QLI_V2_METADATA_ALIGNMENT;
}

// LI Metadata Index Definitions
inline constexpr uint32_t QLI_V2_CORE_ENABLE_INDEX = 0;
inline constexpr uint32_t QLI_V2_BN2_START_INDEX = 1;
inline constexpr uint32_t QLI_V2_M_START_INDEX = 2;
inline constexpr uint32_t QLI_V2_S2_START_INDEX = 3;
inline constexpr uint32_t QLI_V2_BN2_END_INDEX = 4;
inline constexpr uint32_t QLI_V2_M_END_INDEX = 5;
inline constexpr uint32_t QLI_V2_S2_END_INDEX = 6;
inline constexpr uint32_t QLI_V2_FIRST_QLD_V2_DATA_WORKSPACE_IDX_INDEX = 7;

// LD Metadata Index Definitions
inline constexpr uint32_t QLD_V2_CORE_ENABLE_INDEX = 0;
inline constexpr uint32_t QLD_V2_BN2_IDX_INDEX = 1;
inline constexpr uint32_t QLD_V2_M_IDX_INDEX = 2;
inline constexpr uint32_t QLD_V2_WORKSPACE_IDX_INDEX = 3;
inline constexpr uint32_t QLD_V2_WORKSPACE_NUM_INDEX = 4;
inline constexpr uint32_t QLD_V2_M_START_INDEX = 5;
inline constexpr uint32_t QLD_V2_M_NUM_INDEX = 6;

// fast模板准入标志使用扩展区第0项，不占用AIC/AIV分核记录
inline constexpr uint32_t QLI_V2_A5_FAST_FLAG_OFFSET = 0;
inline constexpr uint32_t QLI_V2_A5_FAST_DISABLE = 0;
inline constexpr uint32_t QLI_V2_A5_FAST_ENABLE = 1;
// fast准入与Kernel TopK状态使用相同的容量上限
inline constexpr uint32_t QLI_V2_A5_FAST_SPARSE_CAPACITY = 2048U;

// arch22 fast 分核记录（扩展区，3 槽连续）：每 group 依次为 enable、tile 起点与终点
// （左闭右开）；每 group 占 3 槽，group数按对齐后剩余的扩展区容量截断
// 当前 910B AIC 核数不超过 36，即最多 36 group（108 int32）
inline constexpr uint32_t QLI_V2_A3_FAST_GROUP_SLOT_NUM = 3;
inline constexpr uint32_t QLI_V2_A3_FAST_ENABLE_SLOT = 0;
inline constexpr uint32_t QLI_V2_A3_FAST_START_SLOT = 1;
inline constexpr uint32_t QLI_V2_A3_FAST_END_SLOT = 2;

// g 泛化折叠路径共享公式（host/AICPU 单一真值）
inline constexpr uint32_t QLI_V2_FOLD_G_MIN = 1U;
inline constexpr uint32_t QLI_V2_FOLD_G_MAX = 64U;
inline constexpr uint32_t QLI_V2_FOLD_S1_BASE_CAP = 8U;      // 普通态封顶（Vector UB 安全区）
inline constexpr uint32_t QLI_V2_FOLD_S1_BASE_CAP_CAND = 4U; // candidate/DCP 态封顶（blockSortOutBuf 预算）
inline constexpr uint32_t QLI_V2_FOLD_M_TILE_ROWS = 192U;    // 自适应基准行数（LIV2 同源）
inline constexpr uint32_t QLI_V2_FOLD_M_BASE_MAX = 256U;     // mBase = s1b*g 上界校验
inline constexpr uint32_t QLI_V2_FOLD_L0_BLOCK = 128U;       // S L1/L0 槽行数（读窗上界）
inline constexpr uint32_t QLI_V2_FOLD_TOPK_CAP_BASE = 8192U;

/**
 * @brief arch22 慢路径 legacy/折叠分流门。
 *  legacy=true 走未改动的原 per-g 慢路径（按构造零回归）：
 *    g=64（全 mode）或 g=32 且 (candidate 开启或 DCP 开启)。
 *  其余 g（含 4、24 非 fast、32 无 candidate）由通用折叠路径承接。
 *  fast 模板（g=24/32 且 fast 资格）独立判定，不进入本门。
 */
inline bool Qliv2IsLegacySlowPath(uint32_t gSize, bool candidateOn, bool dcpEnable)
{
    return (gSize == 64U) || (gSize == 32U && (candidateOn || dcpEnable));
}

// arch22 fast 模板判定集（host/AICPU 单一真值，错配会导致静默空输出）
inline constexpr uint32_t QLI_V2_FAST_GSIZE_24 = 24U;
inline constexpr uint32_t QLI_V2_FAST_GSIZE_32 = 32U;
inline constexpr int32_t QLI_V2_FAST_SPARSE_MODE_LOWER = 3;

/**
 * @brief arch22 fast 模板资格判定核心（语义条件集，arch/return_value 由调用点前置）。
 * @param gSize g = n1/n2
 * @param layoutQIsTnd layout_q 为 TND（fast 仅接受 TND query）
 * @param layoutKSupported layout_k ∈ {TND, PA_BBND}
 * @param sparseMode sparse_mode（host attr）/ mask_mode（metadata attr）
 * @param cmpRatio 压缩率（fast 仅接受 1）
 * @param candidateOn candidate（两级 TopK source）开启
 * @param dcpEnable DCP（cp_world > 1）开启
 * @param isInt8 query 载体为 int8（host: query dtype==DT_INT8；AICPU: quant_mode==2，
 *               主算子 CheckAttrParaInfo 在 arch22 上硬校验两者互为充要）
 */
inline bool Qliv2IsFastTemplateEligible(uint32_t gSize, bool layoutQIsTnd, bool layoutKSupported, int32_t sparseMode,
                                        uint32_t cmpRatio, bool candidateOn, bool dcpEnable, bool isInt8,
                                        uint64_t s1TileUpperBound = 0U)
{
    const bool baseEligible = isInt8 && !candidateOn && !dcpEnable && (sparseMode == QLI_V2_FAST_SPARSE_MODE_LOWER) &&
                              (cmpRatio == 1U) && (gSize >= 1U && gSize <= 64U) && layoutQIsTnd && layoutKSupported;
    if (!baseEligible || (gSize <= QLI_V2_FAST_GSIZE_32)) {
        return baseEligible;
    }
    // KS=64 class 防御门：tile 上界 > 12 时回落通用（该形态存在同步缺陷）
    return s1TileUpperBound <= 12U;
}

inline constexpr uint32_t QLI_V2_FAST_KS_32 = 32U;            // KS=32 class：g ∈ [1,31]（除 24/32 legacy）
inline constexpr uint32_t QLI_V2_FAST_KS_64 = 64U;            // KS=64 class：g ∈ [33,64]
inline constexpr uint32_t QLI_V2_FAST_CLASS_S1_TILE_32 = 12U; // 384 / KS(32)
inline constexpr uint32_t QLI_V2_FAST_CLASS_S1_TILE_64 = 6U;  // 384 / KS(64)

/** fast 每 tile token 数（host/AICPU/kernel 共享单一真值）。g=24/32→legacy 值，其余→KS class 值。 */
inline uint32_t Qliv2FastS1Tile(uint32_t gSize)
{
    if (gSize == QLI_V2_FAST_GSIZE_24) {
        return 16U;
    }
    if (gSize == QLI_V2_FAST_GSIZE_32) {
        return QLI_V2_FAST_CLASS_S1_TILE_32;
    }
    return (gSize <= 31U) ? QLI_V2_FAST_CLASS_S1_TILE_32 : QLI_V2_FAST_CLASS_S1_TILE_64;
}

/** fast weight 行 stride（元素数，host 与 kernel 同式）。legacy 24 经 Gather 补齐到 40；class 路径为 KS。 */
inline uint32_t Qliv2FastWeightRowStride(uint32_t gSize)
{
    if (gSize == QLI_V2_FAST_GSIZE_24) {
        return 40U;
    }
    return (gSize <= 31U) ? QLI_V2_FAST_KS_32 : QLI_V2_FAST_KS_64;
}

/**
 * @brief 折叠路径自适应 s1Base（与 LIV2 N1 泛化同源公式 + mode/读窗约束封顶）。
 * 推导链：raw=ceil(192/g) 取偶 -> mode 封顶（普通 8 / candidate·DCP 4）
 *   -> S 读窗约束（LoadSToL0b 的读窗 mStartPt+gPad 不得越过 128 行 L1 槽，
 *      即 (s1b-1)*g + gPad <= 128，其中 gPad=CeilAlign(g,16) 为 W K 维零填充宽度）
 *   -> mBase <= 256 校验 -> TopK 联合 cap（topk>2048 时更严）。
 * 尾块保证：mBasicSizeTail=(actS1%s1b)*g 恒为 g 的倍数，行组边界不落在 token 中间。
 * @param gSize g = n1/n2，取值 [1,63]（g=64 不进入折叠路径）
 * @param limit4 candidate 或 DCP 开启时封顶 4（UB 预算）
 * @param topk TopK 选取个数（联合封顶用，0 视为不封顶）
 */
inline uint32_t CalcFoldS1Base(uint32_t gSize, bool limit4, uint32_t topk)
{
    uint32_t raw = (QLI_V2_FOLD_M_TILE_ROWS + gSize - 1U) / gSize;
    uint32_t s1b = (raw % 2U != 0U) ? raw - 1U : raw; // 取偶（UB/双缓冲对齐惯例）
    const uint32_t cap = limit4 ? QLI_V2_FOLD_S1_BASE_CAP_CAND : QLI_V2_FOLD_S1_BASE_CAP;
    if (s1b > cap) {
        s1b = cap;
    }
    // S 读窗约束：gPad = CeilAlign(g,16)，maxR 满足 (maxR-1)*g + gPad <= 128
    const uint32_t gPad = (gSize + 15U) / 16U * 16U;
    const uint32_t maxR = 1U + (QLI_V2_FOLD_L0_BLOCK - gPad) / gSize;
    if (s1b > maxR) {
        s1b = maxR - (maxR % 2U);
    }
    while (s1b > 2U && s1b * gSize > QLI_V2_FOLD_M_BASE_MAX) {
        s1b -= 2U;
    }
    if (topk > 0U) {
        const uint32_t topkCap = QLI_V2_FOLD_TOPK_CAP_BASE / topk * 2U;
        if (s1b > topkCap) {
            s1b = topkCap - (topkCap % 2U);
        }
    }
    if (s1b < 2U) {
        s1b = 2U; // g<=63 时 maxR>=2，兜底防御
    }
    return s1b;
}

/**
 * @brief 获取属性的绝对索引
 * @param coreIdx 核索引
 * @param metaIdx 元数据索引
 * @param isAIV 是否为AIV数据，默认为false
 * @return 返回属性的绝对索引
 */
#ifdef __CCE_AICORE__
__aicore__ inline uint32_t GetAttrAbsIndex(uint32_t coreIdx, uint32_t metaIdx, uint32_t aicNum, bool isAIV = false)
{
    if (isAIV) {
        return QLI_V2_METADATA_SIZE * aicNum + QLD_V2_METADATA_SIZE * coreIdx + metaIdx;
    } else {
        return QLI_V2_METADATA_SIZE * coreIdx + metaIdx;
    }
}
#endif

}; // namespace optiling

#endif // QUANT_LIGHTNING_INDEXER_V2_METADATA_COMMON_H
