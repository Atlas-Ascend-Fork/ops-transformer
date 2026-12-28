/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_FLASH_ATTN_QFA_ADJUST_SINNER_SOUTER_H
#define QUANT_FLASH_ATTN_QFA_ADJUST_SINNER_SOUTER_H

#include <cstdint>

namespace optiling {
namespace quant_flash_attn {
namespace qfa_tiling_util {

constexpr int64_t MAX_SEQ_LEN_DEFAULT = 2147483647;

constexpr uint32_t LAYOUT_BSH = 0;
constexpr uint32_t LAYOUT_BSND = 0;
constexpr uint32_t LAYOUT_BNSD = 1;
constexpr uint32_t LAYOUT_TND = 2;

constexpr uint32_t SOUTER_32 = 32;
constexpr uint32_t SOUTER_64 = 64;
constexpr uint32_t SOUTER_128 = 128;
constexpr uint32_t SOUTER_256 = 256;
constexpr uint32_t SINNER_128 = 128;
constexpr uint32_t SINNER_256 = 256;
constexpr uint32_t SINNER_512 = 512;
constexpr uint32_t SINNER_1024 = 1024;
constexpr uint32_t DSIZE_256 = 256;
constexpr uint32_t DSIZE_512 = 512;

/**
 * @brief 根据算子参数决定 sOuter / sInner 切块大小，纯函数，不依赖任何类。
 *
 * @param vHeadDim   V 的 head dim
 * @param maxSeqQ    Q 的 max sequence length，-1 表示未知（按极大值处理）
 * @param maxSeqKv   KV 的 max sequence length，-1 表示未知（按极大值处理）
 * @param winLeft    左侧窗口，调用方直接传入接口值，-1 表示无限制，函数内部会转为正无穷
 * @param winRight   右侧窗口，调用方直接传入接口值，-1 表示无限制，函数内部会转为正无穷
 * @param quantMode  量化模式（0=HIF8, 1=MXFP8 softmax FP32）
 * @param sOuterFactor [out] sOuter 切块大小
 * @param sInnerFactor [out] sInner 切块大小
 * @param isDecode   是否 decode（true=decode，false=prefill）
 */
inline void AdjustSinnerAndSouter(uint32_t vHeadDim, int64_t maxSeqQ, int64_t maxSeqKv, int64_t winLeft,
                                  int64_t winRight, uint32_t quantMode, uint32_t& sOuterFactor, uint32_t& sInnerFactor,
                                  bool isDecode = false)
{
    if (maxSeqQ == -1) {
        maxSeqQ = MAX_SEQ_LEN_DEFAULT;
    }
    if (maxSeqKv == -1) {
        maxSeqKv = MAX_SEQ_LEN_DEFAULT;
    }
    if (winLeft == -1) {
        winLeft = MAX_SEQ_LEN_DEFAULT;
    }
    if (winRight == -1) {
        winRight = MAX_SEQ_LEN_DEFAULT;
    }
    if (vHeadDim == DSIZE_256) {
        sOuterFactor = SOUTER_64;
        sInnerFactor = SINNER_256;
    } else if (quantMode == 0 || quantMode == 6) {
        // 0: A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32
        // 6: A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32
        sOuterFactor = SOUTER_64;
        sInnerFactor = SINNER_256;
    } else {
        // MXFP8 D512 的 Decode 基本块为 64×512（每个 Vector 32 行），Prefill 为 128×512（每个 Vector 64 行）。
        sOuterFactor = (vHeadDim == DSIZE_512 && quantMode == 1 && isDecode) ? SOUTER_32 : SOUTER_64;
        sInnerFactor = SINNER_512;
    }
}

/**
 * @brief 根据算子参数决定 sOuter / sInner 切块大小，纯函数，不依赖任何类。
 *
 * @param vHeadDim   V 的 head dim
 * @param maxSeqQ    Q 的 max sequence length，-1 表示未知（按极大值处理）
 * @param maxSeqKv   KV 的 max sequence length，-1 表示未知（按极大值处理）
 * @param winLeft    左侧窗口，调用方直接传入接口值，-1 表示无限制，函数内部会转为正无穷
 * @param winRight   右侧窗口，调用方直接传入接口值，-1 表示无限制，函数内部会转为正无穷
 * @param quantMode  量化模式（0=HIF8, 1=MXFP8 softmax FP32）
 * @param isDecode   是否 decode（true=decode，false=prefill）
 * @param sOuterFactor [out] sOuter 切块大小
 * @param sInnerFactor [out] sInner 切块大小
 */
inline void AdjustSinnerAndSouterArch92(uint32_t vHeadDim, int64_t maxSeqQ, int64_t maxSeqKv, int64_t winLeft,
                                        int64_t winRight, uint32_t quantMode, bool isDecode, uint32_t& sOuterFactor,
                                        uint32_t& sInnerFactor)
{
    if (maxSeqQ == -1) {
        maxSeqQ = MAX_SEQ_LEN_DEFAULT;
    }
    if (maxSeqKv == -1) {
        maxSeqKv = MAX_SEQ_LEN_DEFAULT;
    }
    if (winLeft == -1) {
        winLeft = MAX_SEQ_LEN_DEFAULT;
    }
    if (winRight == -1) {
        winRight = MAX_SEQ_LEN_DEFAULT;
    }

    if (quantMode == 10 || quantMode == 11) { // 10: HiF4 prefill; 11: HiF4 decode
        if (isDecode) {
            sOuterFactor = SOUTER_64;
            sInnerFactor = SINNER_1024;
        } else {
            sOuterFactor = SOUTER_128;
            sInnerFactor = SINNER_1024;
        }
    } else {
        if (isDecode) {
            // decode：基本块恒为 64x512，不区分 dim
            sOuterFactor = SOUTER_64;
            sInnerFactor = SINNER_512;
        } else if (vHeadDim == DSIZE_256) {
            // prefill，dim=256：128x256
            sOuterFactor = SOUTER_128;
            sInnerFactor = SINNER_256;
        } else if (quantMode == 7) { // 7: A4C4_QKV_HIF4_P_HIF4_LEVEL1_SOFTMAX_FP16
            sOuterFactor = SOUTER_256;
            sInnerFactor = SINNER_128;
        } else {
            // prefill，其余 dim：128x512
            sOuterFactor = SOUTER_128;
            sInnerFactor = SINNER_512;
        }
    }
}

} // namespace qfa_tiling_util
} // namespace quant_flash_attn
} // namespace optiling

#endif // QUANT_FLASH_ATTN_QFA_ADJUST_SINNER_SOUTER_H
