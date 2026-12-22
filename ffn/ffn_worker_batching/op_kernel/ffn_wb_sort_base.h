/**
 * Copyright (c) 2024-2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ffn_wb_sort_base.h
 * \brief
 */
#ifndef OP_KERNEL_FFN_WB_SORT_BASE_H
#define OP_KERNEL_FFN_WB_SORT_BASE_H

#include "kernel_operator.h"

namespace FfnWbBatching {
using namespace AscendC;

class SortMaskBase {
public:
    __aicore__ inline SortMaskBase(){};

protected:
    TPipe* pipe;
    TQue<QuePosition::VECIN, 1> sortDataCopyInQueue;
    TQue<QuePosition::VECOUT, 1> sortDataCopyOutQueue;
    TBuf<TPosition::VECCALC> tempBuffer;
    TBuf<TPosition::VECCALC> sortedBuffer;

    GlobalTensor<int32_t> expertIdsGm;
    GlobalTensor<int32_t> rsvdCntGm;
    GlobalTensor<int32_t> sortedexpertIdsGm;
    GlobalTensor<int32_t> sortedRowIdsGm;
    GlobalTensor<int32_t> groupListTmpGm;

    int64_t bufferNum = 1;
    int64_t totalLength = 0;

    int64_t n = 0;
    int64_t k = 0;
    int64_t rowIdxType_ = 0;

    static constexpr int64_t SYNC_GM_NUM = 2;
    static constexpr int64_t WORK_GM_NUM = 2;
    static constexpr int64_t DST_BLK_STRIDE = 1;
    static constexpr int64_t DST_REP_STRIDE = 8;
    static constexpr int32_t INT_MAX = 2147483647;
    static constexpr uint32_t BLOCK_SIZE = 32;
};

} // namespace FfnWbBatching
#endif // OP_KERNEL_FFN_WB_SORT_BASE_H
