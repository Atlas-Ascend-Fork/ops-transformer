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
 * \file test_rope_quant_kvcache.cpp
 * \brief
 */
#include <algorithm>
#include <array>
#include <cstring>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void rope_quant_kvcache(GM_ADDR qkv, GM_ADDR cos, GM_ADDR sin, GM_ADDR quant_scale,
                                                         GM_ADDR quant_offset, GM_ADDR k_cache, GM_ADDR v_cache,
                                                         GM_ADDR indice, GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out,
                                                         GM_ADDR k_cache_out, GM_ADDR v_cache_out, GM_ADDR workspace,
                                                         GM_ADDR tiling);

class rope_quant_kvcache_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "rope_quant_kvcache_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "rope_quant_kvcache_test TearDown\n" << endl;
    }
};

TEST_F(rope_quant_kvcache_test, test_case_half)
{
    size_t qkv_size = 4 * 1 * 1280 * 2;
    size_t cos_size = 4 * 1 * 1 * 128 * 2;
    size_t sin_size = 4 * 1 * 1 * 128 * 2;
    size_t scale_size = 128 * 4;
    size_t offset_size = 128 * 4;
    size_t k_cache_size = 4 * 2048 * 1 * 128;
    size_t v_cache_size = 4 * 2048 * 1 * 128;
    size_t indice_size = 4 * 1 * 4;
    size_t q_out_size = 4 * 1 * 8 * 128 * 2;
    size_t k_out_size = 4 * 1 * 1 * 128 * 2;
    size_t v_out_size = 4 * 1 * 1 * 128 * 2;
    size_t k_cache_out_size = 4 * 2048 * 1 * 128;
    size_t v_cache_out_size = 4 * 2048 * 1 * 128;

    size_t tiling_data_size = sizeof(RopeQuantKvcacheTilingData);
    uint32_t blockDim = 4;

    uint8_t* qkv = (uint8_t*)AscendC::GmAlloc(qkv_size);
    uint8_t* cos = (uint8_t*)AscendC::GmAlloc(cos_size);
    uint8_t* sin = (uint8_t*)AscendC::GmAlloc(sin_size);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(scale_size);
    uint8_t* offset = (uint8_t*)AscendC::GmAlloc(offset_size);
    uint8_t* k_cache = (uint8_t*)AscendC::GmAlloc(k_cache_size);
    uint8_t* v_cache = (uint8_t*)AscendC::GmAlloc(v_cache_size);
    uint8_t* indice = (uint8_t*)AscendC::GmAlloc(indice_size);

    uint8_t* q_out = (uint8_t*)AscendC::GmAlloc(q_out_size);
    uint8_t* k_out = (uint8_t*)AscendC::GmAlloc(k_out_size);
    uint8_t* v_out = (uint8_t*)AscendC::GmAlloc(v_out_size);
    uint8_t* k_cache_out = (uint8_t*)AscendC::GmAlloc(k_cache_out_size);
    uint8_t* v_cache_out = (uint8_t*)AscendC::GmAlloc(v_cache_out_size);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    std::memset(qkv, 0, qkv_size);
    std::memset(cos, 0, cos_size);
    std::memset(sin, 0, sin_size);
    std::memset(offset, 0, offset_size);
    std::memset(indice, 0, indice_size);
    std::fill_n(reinterpret_cast<float*>(scale), scale_size / sizeof(float), 2.0f);

    auto* x = reinterpret_cast<half*>(qkv);
    auto* cosData = reinterpret_cast<half*>(cos);
    auto* sinData = reinterpret_cast<half*>(sin);
    auto* indiceData = reinterpret_cast<int32_t*>(indice);
    // K[0] = 1 + 2^-12. Rounding to half before dividing by 2 changes RNE from 1 to 0.
    constexpr size_t kStart = 8 * 128;
    x[0] = 2.0f;
    x[kStart] = 1.0f;
    x[kStart + 64] = -1.0f;
    cosData[0] = 1.0f;
    sinData[0] = 0.000244140625f;
    // The products exceed FP16 range, but their difference is representable.
    x[1] = 1024.0f;
    x[65] = 1023.0f;
    cosData[1] = 80.0f;
    sinData[1] = 80.0f;

    // Exercise a second Q head in the first batch and a distinct second batch.
    constexpr size_t qHeadStride = 128;
    constexpr size_t qOutputBatchStride = 8 * 128;
    constexpr size_t qBatchStride = 8 * 128 + 128 + 128;
    x[qHeadStride + 2] = 3.0f;
    x[qHeadStride + 66] = 2.0f;
    x[qBatchStride + 2] = 7.0f;
    x[qBatchStride + 66] = 1.0f;
    cosData[2] = 1.0f;
    sinData[2] = 0.5f;
    cosData[66] = 1.0f;
    sinData[66] = 0.5f;
    cosData[128 + 2] = 1.0f;
    sinData[128 + 2] = 0.5f;
    cosData[128 + 66] = 1.0f;
    sinData[128 + 66] = 0.5f;
    cosData[128] = 1.0f;

    // Give the second batch a distinct cache index and value.
    constexpr size_t secondBatchKOffset = qBatchStride + 8 * 128;
    constexpr size_t secondBatchVOffset = secondBatchKOffset + 128;
    x[secondBatchKOffset] = 4.0f;
    x[secondBatchVOffset] = 6.0f;
    indiceData[0] = 0;
    indiceData[1] = 1;

    RopeQuantKvcacheTilingData* tilingDatafromBin = reinterpret_cast<RopeQuantKvcacheTilingData*>(tiling);
    tilingDatafromBin->qHeadNum = 8;
    tilingDatafromBin->kvHeadNum = 1;
    tilingDatafromBin->hiddenSize = 128;
    tilingDatafromBin->cacheSeqlen = 2048;
    tilingDatafromBin->qHiddenSize = 8 * 128;
    tilingDatafromBin->kHiddenSize = 128;
    tilingDatafromBin->vHiddenSize = 128;

    ICPU_RUN_KF(rope_quant_kvcache, blockDim, qkv, cos, sin, scale, offset, k_cache, v_cache, indice, q_out, k_out,
                v_out, k_cache_out, v_cache_out, workspace, (uint8_t*)(tilingDatafromBin));

    EXPECT_EQ(static_cast<float>(reinterpret_cast<half*>(q_out)[0]), 2.0f);
    EXPECT_EQ(static_cast<float>(reinterpret_cast<half*>(q_out)[qHeadStride + 2]), 2.0f);
    EXPECT_EQ(static_cast<float>(reinterpret_cast<half*>(q_out)[qHeadStride + 66]), 3.5f);
    EXPECT_EQ(static_cast<float>(reinterpret_cast<half*>(q_out)[qOutputBatchStride + 2]), 6.5f);
    EXPECT_EQ(static_cast<float>(reinterpret_cast<half*>(q_out)[qOutputBatchStride + 66]), 4.5f);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    EXPECT_EQ(reinterpret_cast<int8_t*>(k_cache_out)[0], 1);
    EXPECT_EQ(static_cast<float>(reinterpret_cast<half*>(q_out)[1]), 80.0f);
#else
    EXPECT_EQ(reinterpret_cast<int8_t*>(k_cache_out)[0], 0);
#endif
    constexpr size_t secondBatchCacheOffset = 2048 * 128 + 128;
    EXPECT_EQ(reinterpret_cast<int8_t*>(k_cache_out)[secondBatchCacheOffset], 2);
    EXPECT_EQ(reinterpret_cast<int8_t*>(v_cache_out)[secondBatchCacheOffset], 3);

    AscendC::GmFree(qkv);
    AscendC::GmFree(cos);
    AscendC::GmFree(sin);
    AscendC::GmFree(scale);
    AscendC::GmFree(offset);
    AscendC::GmFree(k_cache);
    AscendC::GmFree(v_cache);
    AscendC::GmFree(indice);

    AscendC::GmFree(q_out);
    AscendC::GmFree(k_out);
    AscendC::GmFree(v_out);
    AscendC::GmFree(k_cache_out);
    AscendC::GmFree(v_cache_out);

    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
