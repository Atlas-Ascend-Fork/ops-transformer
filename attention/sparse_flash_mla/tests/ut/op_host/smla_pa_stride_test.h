/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SMLA_PA_STRIDE_TEST_H
#define SMLA_PA_STRIDE_TEST_H

#include <array>
#include <cstdint>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"

namespace smla_ut {
inline gert::TilingContextPara::TensorDescription WithStride(gert::TilingContextPara::TensorDescription desc,
                                                             const std::vector<int64_t>& strides)
{
    if (!strides.empty()) {
        desc.hasStride_ = true;
        desc.stride_.SetDimNum(static_cast<uint32_t>(strides.size()));
        for (size_t i = 0; i < strides.size(); ++i) {
            desc.stride_.SetStride(static_cast<uint32_t>(i), strides[i]);
        }
    }
    return desc;
}

template <typename Case, typename Runner>
void RunPaKvStrideCases(Case testCase, Runner run, int64_t maxPageStride)
{
    const int64_t headDim = testCase.oriKvShape.back();
    SCOPED_TRACE(headDim);
    testCase.cmpKvShape = {32, 128, 1, headDim};
    testCase.cmpBlockTableShape = {4, 8};
    testCase.sequsedCmpKvShape = {4};
    testCase.cmpResidualKvShape = {4};
    testCase.cmpRatio = 128;
    testCase.cmpMaskMode = 3;

    // Page strides may be smaller than a block or unaligned.
    testCase.oriKvStride = {17, headDim, headDim, 1};
    testCase.cmpKvStride = {131073, headDim, headDim, 1};
    run(testCase, ge::GRAPH_SUCCESS, UINT64_MAX);
    for (auto* strides : {&testCase.oriKvStride, &testCase.cmpKvStride}) {
        SCOPED_TRACE(strides == &testCase.oriKvStride ? "ori_kv" : "cmp_kv");
        const int64_t originalPageStride = strides->front();
        for (int64_t pageStride : std::array<int64_t, 2>{1, maxPageStride}) {
            SCOPED_TRACE(pageStride);
            strides->front() = pageStride;
            run(testCase, ge::GRAPH_SUCCESS, UINT64_MAX);
        }
        for (int64_t pageStride : std::array<int64_t, 3>{0, -1, maxPageStride + 1}) {
            SCOPED_TRACE(pageStride);
            strides->front() = pageStride;
            run(testCase, ge::GRAPH_FAILED, UINT64_MAX);
        }
        strides->front() = originalPageStride;

        for (size_t axis = 1; axis <= 3; ++axis) {
            SCOPED_TRACE(axis);
            ++(*strides)[axis];
            run(testCase, ge::GRAPH_FAILED, UINT64_MAX);
            --(*strides)[axis];
        }
        strides->pop_back();
        run(testCase, ge::GRAPH_FAILED, UINT64_MAX);
        strides->push_back(1);
    }
}
} // namespace smla_ut

#endif // SMLA_PA_STRIDE_TEST_H
