/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RECURRENT_GATED_DELTA_RULE_COMMON_H
#define RECURRENT_GATED_DELTA_RULE_COMMON_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace RecurrentGatedDeltaRule {

using namespace matmul;
using namespace AscendC;
constexpr uint64_t SINGLE_BUFFER = 1;
constexpr uint64_t DOUBLE_BUFFER = 2;
constexpr uint64_t MAX_MTP = 8;
constexpr uint64_t BF16_NUM_PER_BLOCK = 16;
constexpr uint32_t BLOCK_SIZE_32B = 32;

// BUFFER的字节数
static constexpr uint32_t BUFFER_SIZE_BYTE_256B = 256;
static constexpr uint32_t BUFFER_SIZE_BYTE_512B = 512;
static constexpr uint32_t BUFFER_SIZE_BYTE_1K = 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_2K = 2048;
static constexpr uint32_t BUFFER_SIZE_BYTE_8K = 8192;
static constexpr uint32_t BUFFER_SIZE_BYTE_16K = 16384;
static constexpr uint32_t BUFFER_SIZE_BYTE_32K = 32768;

/*
 * 按行将GM矩阵搬入UB，宽度及行距以元素为单位。
 * dealRowCount: 需要拷贝的行数
 * actDataLen: 一行需要拷贝的元素数
 * srcRowStride: gm上两行数据起始位置之间间隔元素数
 * dstRowStride: ub上两行数据起始位置之间间隔元素数
 * enableLargeStride默认为false, 当srcStrideOfDataCopy超过datacopypad范围时开启
 */
template <typename T, bool enableLargeStride = false>
__aicore__ inline void CopySingleMatrixNDToND(LocalTensor<T> ubTensor, const GlobalTensor<T> gmTensor,
                                              uint32_t dealRowCount, uint32_t actDataLen, uint64_t srcRowStride,
                                              uint64_t dstRowStride)
{
    constexpr uint64_t UINT16_MAX_VALUE = 65535u;
    constexpr uint64_t UINT32_MAX_VALUE = 4294967295u;
    uint32_t blockElemNum = BLOCK_SIZE_32B / sizeof(T);
    if constexpr (IsSameType<T, int4b_t>::value) {
        constexpr uint32_t HALF_SIZE_DIVISOR = 2;
        blockElemNum = blockElemNum * HALF_SIZE_DIVISOR;
        actDataLen = actDataLen / HALF_SIZE_DIVISOR;
        srcRowStride = srcRowStride / HALF_SIZE_DIVISOR;
    }
    if constexpr (enableLargeStride) {
        uint64_t srcStrideOfDataCopyPad = (srcRowStride - actDataLen) * sizeof(T);
        if (unlikely(srcStrideOfDataCopyPad > UINT32_MAX_VALUE)) {
            DataCopyExtParams dataCopyParams;
            dataCopyParams.blockCount = 1;
            dataCopyParams.blockLen = actDataLen * sizeof(T);
            dataCopyParams.srcStride = 0;
            dataCopyParams.dstStride = 0;

            DataCopyPadExtParams<T> dataCopyPadParams;
            dataCopyPadParams.isPad = true;
            dataCopyPadParams.leftPadding = 0;
            dataCopyPadParams.rightPadding = (blockElemNum - (actDataLen % blockElemNum)) % blockElemNum;
            dataCopyPadParams.paddingValue = 0;

            for (uint32_t i = 0; i < dealRowCount; ++i) {
                DataCopyPad(ubTensor[i * dstRowStride], gmTensor[i * srcRowStride], dataCopyParams, dataCopyPadParams);
            }
            return;
        }
    }
    bool isPad = ((actDataLen % blockElemNum) != 0 || (srcRowStride % blockElemNum) != 0 ||
                  (dstRowStride % blockElemNum) != 0); // 判断是否32字节对齐，确定是否走datacopypad
    uint64_t srcStrideOfDataCopy = (srcRowStride - actDataLen) / blockElemNum;
    // 在有pad或srcStrideOfDataCopy不符合datacopy范围时，使用datacopypad拷贝完成
    if (unlikely(isPad || (srcStrideOfDataCopy > UINT16_MAX_VALUE))) {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = static_cast<uint16_t>(dealRowCount); // 外部传入
        dataCopyParams.blockLen = actDataLen * sizeof(T);
        dataCopyParams.srcStride = (srcRowStride - actDataLen) * sizeof(T);
        dataCopyParams.dstStride = (dstRowStride - actDataLen) / blockElemNum; // 外部传入

        DataCopyPadExtParams<T> dataCopyPadParams;
        dataCopyPadParams.isPad = true;
        dataCopyPadParams.leftPadding = 0;
        dataCopyPadParams.rightPadding = (blockElemNum - (actDataLen % blockElemNum)) % blockElemNum;
        dataCopyPadParams.paddingValue = 0;
        DataCopyPad(ubTensor, gmTensor, dataCopyParams, dataCopyPadParams);
    } else { // 其他情况使用datacopy拷贝完成
        DataCopyParams repeatParams;
        repeatParams.blockCount = static_cast<uint16_t>(dealRowCount);
        repeatParams.blockLen = actDataLen / blockElemNum;
        repeatParams.srcStride = (srcRowStride - actDataLen) / blockElemNum;
        repeatParams.dstStride = (dstRowStride - actDataLen) / blockElemNum;
        DataCopy(ubTensor, gmTensor, repeatParams);
    }
}

struct RGDRInitParams {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR gama;
    GM_ADDR gamaK;
    GM_ADDR beta;
    GM_ADDR initState;
    GM_ADDR cuSeqlens;
    GM_ADDR ssmStateIndices;
    GM_ADDR numAcceptedTokens;
    GM_ADDR attnOut;
    GM_ADDR finalState;
};

} // namespace RecurrentGatedDeltaRule
#endif
