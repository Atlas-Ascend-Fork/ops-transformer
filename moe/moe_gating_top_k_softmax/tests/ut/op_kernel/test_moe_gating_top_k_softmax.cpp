/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "tiling_case_executor.h"
#include "moe_gating_top_k_softmax_tiling.h"

using namespace std;

extern "C" __global__ __aicore__ void moe_gating_top_k_softmax(GM_ADDR gating, GM_ADDR finished, GM_ADDR out,
                                                               GM_ADDR indicesOut, GM_ADDR sourceRowsOut,
                                                               GM_ADDR workspace, GM_ADDR tiling);

class moe_gating_top_k_softmax_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "moe_gating_top_k_softmax_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "moe_gating_top_k_softmax_test TearDown\n" << endl;
    }
};

TEST_F(moe_gating_top_k_softmax_test, test_case_float32)
{
    size_t inputByteSize = 2 * 48 * 32 * sizeof(float);
    size_t finishedByteSize = 2 * 48 * 32 * sizeof(bool);
    size_t outputByteSize = 2 * 48 * 32 * sizeof(float);
    size_t outputByteSize1 = 2 * 48 * 16 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(MoeGatingTopKSoftmaxEKFullLoadTilingData);
    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* finished = (uint8_t*)AscendC::GmAlloc(finishedByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* expert_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* row_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    MoeGatingTopKSoftmaxEKFullLoadTilingData* tilingDatafromBin =
        reinterpret_cast<MoeGatingTopKSoftmaxEKFullLoadTilingData*>(tiling);

    SoftMaxTiling SoftMaxTilingData;
    TopkTiling TopkTilingData;

    tilingDatafromBin->tilingKey = 1;
    tilingDatafromBin->row = 96;
    tilingDatafromBin->col = 32;
    tilingDatafromBin->colAlign = 32;
    tilingDatafromBin->k = 16;
    tilingDatafromBin->kAlignB16 = 32;
    tilingDatafromBin->kAlignB32 = 64;
    tilingDatafromBin->blockNum = 24;
    tilingDatafromBin->blockFormer = 4;
    tilingDatafromBin->blockTail = 4;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubFormer = 4;
    tilingDatafromBin->ubTailOfFormerBlock = 4;
    tilingDatafromBin->ubTailOfTailBlock = 4;

    SoftMaxTilingData.srcM = 4;
    SoftMaxTilingData.srcK = 32;
    SoftMaxTilingData.srcSize = 128;
    SoftMaxTilingData.outMaxM = 4;
    SoftMaxTilingData.outMaxK = 8;
    SoftMaxTilingData.outMaxSize = 32;
    SoftMaxTilingData.splitM = 4;
    SoftMaxTilingData.splitK = 32;
    SoftMaxTilingData.splitSize = 128;
    SoftMaxTilingData.reduceM = 4;
    SoftMaxTilingData.reduceK = 8;
    SoftMaxTilingData.reduceSize = 32;
    SoftMaxTilingData.rangeM = 1;
    SoftMaxTilingData.tailM = 0;
    SoftMaxTilingData.tailSplitSize = 0;
    SoftMaxTilingData.tailReduceSize = 0;

    TopkTilingData.tmpLocalSize = 128;
    TopkTilingData.allDataSize = 128;
    TopkTilingData.innerDataSize = 0;
    TopkTilingData.sortRepeat = 1;
    TopkTilingData.mrgSortRepeat = 1;
    TopkTilingData.kAlignFourBytes = 16;
    TopkTilingData.kAlignTwoBytes = 16;
    TopkTilingData.maskOffset = 64;
    TopkTilingData.maskVreducev2FourBytes = 32;
    TopkTilingData.maskVreducev2TwoBytes = 64;
    TopkTilingData.mrgSortSrc1offset = 2;
    TopkTilingData.mrgSortSrc2offset = 4;
    TopkTilingData.mrgSortSrc3offset = 6;
    TopkTilingData.mrgSortTwoQueueSrc1Offset = 2;
    TopkTilingData.mrgFourQueueTailPara1 = 64;
    TopkTilingData.mrgFourQueueTailPara2 = 1;
    TopkTilingData.srcIndexOffset = 0;
    TopkTilingData.topkMrgSrc1MaskSizeOffset = 0;
    TopkTilingData.topkNSmallSrcIndexOffset = 0;
    TopkTilingData.vreduceValMask0 = 0;
    TopkTilingData.vreduceValMask1 = 0;
    TopkTilingData.vreduceIdxMask0 = 0;
    TopkTilingData.vreduceIdxMask1 = 0;
    TopkTilingData.vreducehalfValMask0 = 0;
    TopkTilingData.vreducehalfValMask1 = 0;
    TopkTilingData.vreducehalfValMask2 = 0;
    TopkTilingData.vreducehalfValMask3 = 0;
    TopkTilingData.vreducehalfValMask4 = 0;
    TopkTilingData.vreducehalfValMask5 = 0;
    TopkTilingData.vreducehalfValMask6 = 0;
    TopkTilingData.vreducehalfValMask7 = 0;
    TopkTilingData.copyUbToUbBlockCount = 1;
    tilingDatafromBin->formerSoftmaxTilingData = SoftMaxTilingData;
    tilingDatafromBin->formerBlockTailSoftmaxTilingData = SoftMaxTilingData;
    tilingDatafromBin->tailBlockTailSoftmaxTilingData = SoftMaxTilingData;
    tilingDatafromBin->formerTopkTilingData = TopkTilingData;
    tilingDatafromBin->formerBlockTailTopkTilingData = TopkTilingData;
    tilingDatafromBin->tailBlockTailTopkTilingData = TopkTilingData;
    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF(moe_gating_top_k_softmax, blockDim, x, finished, y, expert_idx, row_idx, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(finished);
    AscendC::GmFree(y);
    AscendC::GmFree(expert_idx);
    AscendC::GmFree(row_idx);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(moe_gating_top_k_softmax_test, test_case_bf16)
{
    size_t inputByteSize = 2 * 48 * 32 * sizeof(float);
    size_t finishedByteSize = 2 * 48 * 32 * sizeof(bool);
    size_t outputByteSize = 2 * 48 * 32 * sizeof(float);
    size_t outputByteSize1 = 2 * 48 * 16 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(MoeGatingTopKSoftmaxEKFullLoadTilingData);
    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* finished = (uint8_t*)AscendC::GmAlloc(finishedByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* expert_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* row_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    MoeGatingTopKSoftmaxEKFullLoadTilingData* tilingDatafromBin =
        reinterpret_cast<MoeGatingTopKSoftmaxEKFullLoadTilingData*>(tiling);

    SoftMaxTiling SoftMaxTilingData;
    TopkTiling TopkTilingData;

    tilingDatafromBin->tilingKey = 5;
    tilingDatafromBin->row = 96;
    tilingDatafromBin->col = 32;
    tilingDatafromBin->colAlign = 32;
    tilingDatafromBin->k = 16;
    tilingDatafromBin->kAlignB16 = 32;
    tilingDatafromBin->kAlignB32 = 64;
    tilingDatafromBin->blockNum = 24;
    tilingDatafromBin->blockFormer = 4;
    tilingDatafromBin->blockTail = 4;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubFormer = 4;
    tilingDatafromBin->ubTailOfFormerBlock = 4;
    tilingDatafromBin->ubTailOfTailBlock = 4;

    SoftMaxTilingData.srcM = 4;
    SoftMaxTilingData.srcK = 32;
    SoftMaxTilingData.srcSize = 128;
    SoftMaxTilingData.outMaxM = 4;
    SoftMaxTilingData.outMaxK = 8;
    SoftMaxTilingData.outMaxSize = 32;
    SoftMaxTilingData.splitM = 4;
    SoftMaxTilingData.splitK = 32;
    SoftMaxTilingData.splitSize = 128;
    SoftMaxTilingData.reduceM = 4;
    SoftMaxTilingData.reduceK = 8;
    SoftMaxTilingData.reduceSize = 32;
    SoftMaxTilingData.rangeM = 1;
    SoftMaxTilingData.tailM = 0;
    SoftMaxTilingData.tailSplitSize = 0;
    SoftMaxTilingData.tailReduceSize = 0;

    TopkTilingData.tmpLocalSize = 128;
    TopkTilingData.allDataSize = 128;
    TopkTilingData.innerDataSize = 0;
    TopkTilingData.sortRepeat = 1;
    TopkTilingData.mrgSortRepeat = 1;
    TopkTilingData.kAlignFourBytes = 16;
    TopkTilingData.kAlignTwoBytes = 16;
    TopkTilingData.maskOffset = 64;
    TopkTilingData.maskVreducev2FourBytes = 32;
    TopkTilingData.maskVreducev2TwoBytes = 64;
    TopkTilingData.mrgSortSrc1offset = 2;
    TopkTilingData.mrgSortSrc2offset = 4;
    TopkTilingData.mrgSortSrc3offset = 6;
    TopkTilingData.mrgSortTwoQueueSrc1Offset = 2;
    TopkTilingData.mrgFourQueueTailPara1 = 64;
    TopkTilingData.mrgFourQueueTailPara2 = 1;
    TopkTilingData.srcIndexOffset = 0;
    TopkTilingData.topkMrgSrc1MaskSizeOffset = 0;
    TopkTilingData.topkNSmallSrcIndexOffset = 0;
    TopkTilingData.vreduceValMask0 = 0;
    TopkTilingData.vreduceValMask1 = 0;
    TopkTilingData.vreduceIdxMask0 = 0;
    TopkTilingData.vreduceIdxMask1 = 0;
    TopkTilingData.vreducehalfValMask0 = 0;
    TopkTilingData.vreducehalfValMask1 = 0;
    TopkTilingData.vreducehalfValMask2 = 0;
    TopkTilingData.vreducehalfValMask3 = 0;
    TopkTilingData.vreducehalfValMask4 = 0;
    TopkTilingData.vreducehalfValMask5 = 0;
    TopkTilingData.vreducehalfValMask6 = 0;
    TopkTilingData.vreducehalfValMask7 = 0;
    TopkTilingData.copyUbToUbBlockCount = 1;
    tilingDatafromBin->formerSoftmaxTilingData = SoftMaxTilingData;
    tilingDatafromBin->formerBlockTailSoftmaxTilingData = SoftMaxTilingData;
    tilingDatafromBin->tailBlockTailSoftmaxTilingData = SoftMaxTilingData;
    tilingDatafromBin->formerTopkTilingData = TopkTilingData;
    tilingDatafromBin->formerBlockTailTopkTilingData = TopkTilingData;
    tilingDatafromBin->tailBlockTailTopkTilingData = TopkTilingData;

    ICPU_SET_TILING_KEY(5);
    ICPU_RUN_KF(moe_gating_top_k_softmax, blockDim, x, finished, y, expert_idx, row_idx, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(finished);
    AscendC::GmFree(y);
    AscendC::GmFree(expert_idx);
    AscendC::GmFree(row_idx);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(moe_gating_top_k_softmax_test, test_case_perf_float32_small_col_num)
{
    size_t inputByteSize = 2 * 48 * 8 * sizeof(float);
    size_t finishedByteSize = 2 * 48 * sizeof(bool);
    size_t outputByteSize = 2 * 48 * 8 * sizeof(float);
    size_t outputByteSize1 = 2 * 48 * 4 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(MoeGatingTopKSoftmaxPerfTilingData);
    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* finished = (uint8_t*)AscendC::GmAlloc(finishedByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* expert_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* row_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    MoeGatingTopKSoftmaxPerfTilingData* tilingDatafromBin =
        reinterpret_cast<MoeGatingTopKSoftmaxPerfTilingData*>(tiling);

    tilingDatafromBin->tilingKey = 9;
    tilingDatafromBin->row = 96;
    tilingDatafromBin->col = 8;
    tilingDatafromBin->colAlign = 32;
    tilingDatafromBin->colBytesAlign = 8;
    tilingDatafromBin->k = 4;
    tilingDatafromBin->kAlign = 8;
    tilingDatafromBin->blockNum = 32;
    tilingDatafromBin->blockFormer = 3;
    tilingDatafromBin->blockTail = 3;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubFormer = 3;
    tilingDatafromBin->ubTailOfFormerBlock = 3;
    tilingDatafromBin->ubTailOfTailBlock = 3;
    tilingDatafromBin->topKValuesMask = 85;
    tilingDatafromBin->topKIndicesMask = 170;
    tilingDatafromBin->bufferElemSize = 96;

    ICPU_SET_TILING_KEY(9);
    ICPU_RUN_KF(moe_gating_top_k_softmax, blockDim, x, nullptr, y, expert_idx, row_idx, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(finished);
    AscendC::GmFree(y);
    AscendC::GmFree(expert_idx);
    AscendC::GmFree(row_idx);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(moe_gating_top_k_softmax_test, test_case_perf_float32_middle_col_num)
{
    size_t inputByteSize = 2 * 48 * 64 * sizeof(float);
    size_t finishedByteSize = 2 * 48 * sizeof(bool);
    size_t outputByteSize = 2 * 48 * 64 * sizeof(float);
    size_t outputByteSize1 = 2 * 48 * 4 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(MoeGatingTopKSoftmaxPerfTilingData);
    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* finished = (uint8_t*)AscendC::GmAlloc(finishedByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* expert_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* row_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    MoeGatingTopKSoftmaxPerfTilingData* tilingDatafromBin =
        reinterpret_cast<MoeGatingTopKSoftmaxPerfTilingData*>(tiling);

    tilingDatafromBin->tilingKey = 12;
    tilingDatafromBin->row = 96;
    tilingDatafromBin->col = 64;
    tilingDatafromBin->colAlign = 64;
    tilingDatafromBin->colBytesAlign = 64;
    tilingDatafromBin->k = 4;
    tilingDatafromBin->kAlign = 8;
    tilingDatafromBin->blockNum = 32;
    tilingDatafromBin->blockFormer = 3;
    tilingDatafromBin->blockTail = 3;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubFormer = 3;
    tilingDatafromBin->ubTailOfFormerBlock = 3;
    tilingDatafromBin->ubTailOfTailBlock = 3;
    tilingDatafromBin->topKValuesMask = 85;
    tilingDatafromBin->topKIndicesMask = 170;
    tilingDatafromBin->bufferElemSize = 192;

    ICPU_SET_TILING_KEY(12);
    ICPU_RUN_KF(moe_gating_top_k_softmax, blockDim, x, nullptr, y, expert_idx, row_idx, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(finished);
    AscendC::GmFree(y);
    AscendC::GmFree(expert_idx);
    AscendC::GmFree(row_idx);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(moe_gating_top_k_softmax_test, test_case_perf_float32_big_col_num)
{
    size_t inputByteSize = 2 * 48 * 256 * sizeof(float);
    size_t finishedByteSize = 2 * 48 * 256 * sizeof(bool);
    size_t outputByteSize = 2 * 48 * 256 * sizeof(float);
    size_t outputByteSize1 = 2 * 48 * 4 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(MoeGatingTopKSoftmaxPerfTilingData);
    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* finished = (uint8_t*)AscendC::GmAlloc(finishedByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* expert_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* row_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    MoeGatingTopKSoftmaxPerfTilingData* tilingDatafromBin =
        reinterpret_cast<MoeGatingTopKSoftmaxPerfTilingData*>(tiling);

    tilingDatafromBin->tilingKey = 15;
    tilingDatafromBin->row = 96;
    tilingDatafromBin->col = 256;
    tilingDatafromBin->colAlign = 256;
    tilingDatafromBin->colBytesAlign = 256;
    tilingDatafromBin->k = 4;
    tilingDatafromBin->kAlign = 8;
    tilingDatafromBin->blockNum = 32;
    tilingDatafromBin->blockFormer = 3;
    tilingDatafromBin->blockTail = 3;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubFormer = 3;
    tilingDatafromBin->ubTailOfFormerBlock = 3;
    tilingDatafromBin->ubTailOfTailBlock = 3;
    tilingDatafromBin->topKValuesMask = 85;
    tilingDatafromBin->topKIndicesMask = 170;
    tilingDatafromBin->bufferElemSize = 768;

    ICPU_SET_TILING_KEY(15);
    ICPU_RUN_KF(moe_gating_top_k_softmax, blockDim, x, nullptr, y, expert_idx, row_idx, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(finished);
    AscendC::GmFree(y);
    AscendC::GmFree(expert_idx);
    AscendC::GmFree(row_idx);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(moe_gating_top_k_softmax_test, test_case_perf_bfloat16_big_col_num)
{
    size_t inputByteSize = 2 * 48 * 256 * sizeof(float) / 2;
    size_t finishedByteSize = 2 * 48 * 256 * sizeof(bool);
    size_t outputByteSize = 2 * 48 * 256 * sizeof(float) / 2;
    size_t outputByteSize1 = 2 * 48 * 4 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(MoeGatingTopKSoftmaxPerfTilingData);
    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* finished = (uint8_t*)AscendC::GmAlloc(finishedByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* expert_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* row_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    MoeGatingTopKSoftmaxPerfTilingData* tilingDatafromBin =
        reinterpret_cast<MoeGatingTopKSoftmaxPerfTilingData*>(tiling);

    tilingDatafromBin->tilingKey = 17;
    tilingDatafromBin->row = 96;
    tilingDatafromBin->col = 256;
    tilingDatafromBin->colAlign = 256;
    tilingDatafromBin->colBytesAlign = 256;
    tilingDatafromBin->k = 4;
    tilingDatafromBin->kAlign = 8;
    tilingDatafromBin->blockNum = 32;
    tilingDatafromBin->blockFormer = 3;
    tilingDatafromBin->blockTail = 3;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubFormer = 3;
    tilingDatafromBin->ubTailOfFormerBlock = 3;
    tilingDatafromBin->ubTailOfTailBlock = 3;
    tilingDatafromBin->topKValuesMask = 85;
    tilingDatafromBin->topKIndicesMask = 170;
    tilingDatafromBin->bufferElemSize = 768;

    ICPU_SET_TILING_KEY(17);
    ICPU_RUN_KF(moe_gating_top_k_softmax, blockDim, x, nullptr, y, expert_idx, row_idx, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(finished);
    AscendC::GmFree(y);
    AscendC::GmFree(expert_idx);
    AscendC::GmFree(row_idx);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(moe_gating_top_k_softmax_test, test_case_perf_bfloat16_middle_col_num)
{
    size_t inputByteSize = 2 * 48 * 64 * sizeof(float) / 2;
    size_t finishedByteSize = 2 * 48 * 64 * sizeof(bool);
    size_t outputByteSize = 2 * 48 * 64 * sizeof(float) / 2;
    size_t outputByteSize1 = 2 * 48 * 4 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(MoeGatingTopKSoftmaxPerfTilingData);
    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* finished = (uint8_t*)AscendC::GmAlloc(finishedByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* expert_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* row_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    MoeGatingTopKSoftmaxPerfTilingData* tilingDatafromBin =
        reinterpret_cast<MoeGatingTopKSoftmaxPerfTilingData*>(tiling);

    tilingDatafromBin->tilingKey = 14;
    tilingDatafromBin->row = 96;
    tilingDatafromBin->col = 64;
    tilingDatafromBin->colAlign = 64;
    tilingDatafromBin->colBytesAlign = 64;
    tilingDatafromBin->k = 4;
    tilingDatafromBin->kAlign = 8;
    tilingDatafromBin->blockNum = 32;
    tilingDatafromBin->blockFormer = 3;
    tilingDatafromBin->blockTail = 3;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubFormer = 3;
    tilingDatafromBin->ubTailOfFormerBlock = 3;
    tilingDatafromBin->ubTailOfTailBlock = 3;
    tilingDatafromBin->topKValuesMask = 85;
    tilingDatafromBin->topKIndicesMask = 170;
    tilingDatafromBin->bufferElemSize = 192;

    ICPU_SET_TILING_KEY(14);
    ICPU_RUN_KF(moe_gating_top_k_softmax, blockDim, x, nullptr, y, expert_idx, row_idx, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(finished);
    AscendC::GmFree(y);
    AscendC::GmFree(expert_idx);
    AscendC::GmFree(row_idx);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(moe_gating_top_k_softmax_test, test_case_perf_bfloat16_small_col_num)
{
    size_t inputByteSize = 2 * 48 * 8 * sizeof(float) / 2;
    size_t finishedByteSize = 2 * 48 * 8 * sizeof(bool);
    size_t outputByteSize = 2 * 48 * 8 * sizeof(float) / 2;
    size_t outputByteSize1 = 2 * 48 * 4 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(MoeGatingTopKSoftmaxPerfTilingData);
    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* finished = (uint8_t*)AscendC::GmAlloc(finishedByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* expert_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* row_idx = (uint8_t*)AscendC::GmAlloc(outputByteSize1);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 2);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    MoeGatingTopKSoftmaxPerfTilingData* tilingDatafromBin =
        reinterpret_cast<MoeGatingTopKSoftmaxPerfTilingData*>(tiling);

    tilingDatafromBin->tilingKey = 11;
    tilingDatafromBin->row = 96;
    tilingDatafromBin->col = 8;
    tilingDatafromBin->colAlign = 32;
    tilingDatafromBin->colBytesAlign = 8;
    tilingDatafromBin->k = 4;
    tilingDatafromBin->kAlign = 8;
    tilingDatafromBin->blockNum = 32;
    tilingDatafromBin->blockFormer = 3;
    tilingDatafromBin->blockTail = 3;
    tilingDatafromBin->ubLoopOfFormerBlock = 1;
    tilingDatafromBin->ubLoopOfTailBlock = 1;
    tilingDatafromBin->ubFormer = 3;
    tilingDatafromBin->ubTailOfFormerBlock = 3;
    tilingDatafromBin->ubTailOfTailBlock = 3;
    tilingDatafromBin->topKValuesMask = 85;
    tilingDatafromBin->topKIndicesMask = 170;
    tilingDatafromBin->bufferElemSize = 96;

    ICPU_SET_TILING_KEY(11);
    ICPU_RUN_KF(moe_gating_top_k_softmax, blockDim, x, nullptr, y, expert_idx, row_idx, workspace,
                (uint8_t*)(tilingDatafromBin));

    AscendC::GmFree(x);
    AscendC::GmFree(finished);
    AscendC::GmFree(y);
    AscendC::GmFree(expert_idx);
    AscendC::GmFree(row_idx);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
namespace {
constexpr int32_t UB_SIZE_310P = 245760;
constexpr int32_t BLOCK_NUM_310P = 8;
constexpr uint32_t TILING_KEY_310P = 18;

struct SoftMax310PConst {
    int32_t rows;
    int32_t col;
    uint32_t f[16];
};

const SoftMax310PConst kSoftMax310P[] = {
    {128, 256, {128, 256, 32768, 128, 16, 2048, 32, 256, 8192, 32, 16, 512, 4, 0, 0, 0}},
    {72, 256, {72, 256, 18432, 72, 16, 1152, 36, 256, 9216, 36, 16, 576, 2, 0, 0, 0}},
    {46, 256, {46, 256, 11776, 46, 16, 736, 46, 256, 11776, 46, 16, 736, 1, 0, 0, 0}},
    {44, 256, {44, 256, 11264, 44, 16, 704, 44, 256, 11264, 44, 16, 704, 1, 0, 0, 0}},
    {4, 256, {4, 256, 1024, 4, 16, 64, 4, 256, 1024, 4, 16, 64, 1, 0, 0, 0}},
    {128, 128, {128, 128, 16384, 128, 16, 2048, 64, 128, 8192, 64, 16, 1024, 2, 0, 0, 0}},
    {44, 128, {44, 128, 5632, 44, 16, 704, 44, 128, 5632, 44, 16, 704, 1, 0, 0, 0}},
};

void FillSoftMax310P(SoftMaxTiling& t, int32_t rows, int32_t col)
{
    t = SoftMaxTiling();
    for (const auto& c : kSoftMax310P) {
        if (c.rows == rows && c.col == col) {
            t.srcM = c.f[0];
            t.srcK = c.f[1];
            t.srcSize = c.f[2];
            t.outMaxM = c.f[3];
            t.outMaxK = c.f[4];
            t.outMaxSize = c.f[5];
            t.splitM = c.f[6];
            t.splitK = c.f[7];
            t.splitSize = c.f[8];
            t.reduceM = c.f[9];
            t.reduceK = c.f[10];
            t.reduceSize = c.f[11];
            t.rangeM = c.f[12];
            t.tailM = c.f[13];
            t.tailSplitSize = c.f[14];
            t.tailReduceSize = c.f[15];
            return;
        }
    }
    ADD_FAILURE() << "missing softmax tiling for rows=" << rows << " col=" << col;
}

int32_t FillTopK310P(TopkTiling& t, int32_t rows, int32_t col)
{
    t = TopkTiling();
    bool c256 = (col == 256);
    t.tmpLocalSize = c256 ? 4608 : 2304;
    t.innerDataSize = c256 ? 2048 : 1024;
    t.sortRepeat = c256 ? 16 : 8;
    t.mrgSortRepeat = c256 ? 64 : 32;
    t.kAlignFourBytes = 16;
    t.kAlignTwoBytes = 16;
    t.maskOffset = rows * 16;
    t.mrgSortSrc1offset = 8;
    t.mrgSortSrc2offset = 16;
    t.mrgSortSrc3offset = 24;
    t.srcIndexOffset = c256 ? 4096 : 2048;
    t.copyUbToUbBlockCount = c256 ? 128 : 64;
    return c256 ? 9216 : 4608;
}

void Init310PTiling(MoeGatingTopKSoftmax310PTilingData& td, int32_t rows, int32_t col, int32_t k)
{
    int32_t kAlign = (k + 15) / 16 * 16;
    int32_t ubRowBound = UB_SIZE_310P / (32 * (col + 3 * kAlign));
    int32_t bound = rows < ubRowBound ? rows : ubRowBound;
    int32_t align = 16 * BLOCK_NUM_310P;
    int32_t oneCoreRow = (bound + align - 1) / align * align;
    int32_t activateCore = (rows + oneCoreRow - 1) / oneCoreRow;
    int32_t tailRow = rows - (activateCore - 1) * oneCoreRow;
    auto shardFitsUb = [col](int32_t m) -> bool {
        if (m % 8 == 0) {
            return (m / 4 + 16) * col * 2 * 3 <= UB_SIZE_310P;
        }
        return (m + 16) * col * 2 * 3 <= UB_SIZE_310P;
    };
    while (oneCoreRow > 16 && (!shardFitsUb(oneCoreRow) || !shardFitsUb(tailRow))) {
        oneCoreRow -= 16;
        activateCore = (rows + oneCoreRow - 1) / oneCoreRow;
        tailRow = rows - (activateCore - 1) * oneCoreRow;
    }
    ASSERT_TRUE(shardFitsUb(oneCoreRow) && shardFitsUb(tailRow))
        << "rows=" << rows << " col=" << col << " oneCoreRow=" << oneCoreRow << " tailRow=" << tailRow;
    td = MoeGatingTopKSoftmax310PTilingData();
    td.tilingKey = TILING_KEY_310P;
    td.row = rows;
    td.col = col;
    td.k = k;
    td.kAlign = kAlign;
    td.blockNum = BLOCK_NUM_310P;
    td.hasFinished = 0;
    td.oneCoreRow = oneCoreRow;
    td.activateCore = activateCore;
    td.tailRow = tailRow;
    td.workspaceSize = 1024 + kAlign * rows * (2 + 4 + 4);
    FillSoftMax310P(td.FormerSoftmaxTilingData, oneCoreRow, col);
    FillSoftMax310P(td.TailSoftmaxTilingData, tailRow, col);
    td.FormerTmpMinsize = FillTopK310P(td.FormerTopkTilingData, oneCoreRow, col);
    td.TailTmpMinsize = FillTopK310P(td.TailTopkTilingData, tailRow, col);
}
} // namespace

TEST_F(moe_gating_top_k_softmax_test, test_case_310p_multicore_accuracy)
{
    struct Case {
        int32_t rows;
        int32_t col;
        int32_t k;
    };
    const Case cases[] = {
        {46, 256, 8},
        {200, 256, 8},
        {260, 256, 8},
        {300, 128, 8},
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    for (const auto& c : cases) {
        int32_t rows = c.rows;
        int32_t col = c.col;
        int32_t k = c.k;
        int32_t kAlign = (k + 15) / 16 * 16;
        size_t xBytes = static_cast<size_t>(rows) * col * sizeof(half);
        size_t yBytes = static_cast<size_t>(rows) * k * sizeof(half);
        size_t idxBytes = static_cast<size_t>(rows) * k * sizeof(int32_t);
        size_t wsBytes = 1024 + static_cast<size_t>(kAlign) * rows * (2 + 4 + 4);
        uint8_t* x = (uint8_t*)AscendC::GmAlloc(xBytes);
        uint8_t* y = (uint8_t*)AscendC::GmAlloc(yBytes + 64);
        uint8_t* expert_idx = (uint8_t*)AscendC::GmAlloc(idxBytes + 64);
        uint8_t* row_idx = (uint8_t*)AscendC::GmAlloc(idxBytes + 64);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(wsBytes + 1024);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(MoeGatingTopKSoftmax310PTilingData));

        half* xh = reinterpret_cast<half*>(x);
        for (int32_t i = 0; i < rows; ++i) {
            for (int32_t j = 0; j < col; ++j) {
                float v = static_cast<float>((j * 73 + i * 37) % col) * 0.0625f - 8.0f;
                xh[i * col + j] = static_cast<half>(v);
            }
        }

        std::vector<int32_t> goldenIdx(rows * k);
        std::vector<float> goldenWeight(rows * k);
        for (int32_t i = 0; i < rows; ++i) {
            std::vector<float> prob(col);
            float maxVal = -1e30f;
            for (int32_t j = 0; j < col; ++j) {
                prob[j] = static_cast<float>(xh[i * col + j]);
                maxVal = std::max(maxVal, prob[j]);
            }
            float sum = 0.0f;
            for (int32_t j = 0; j < col; ++j) {
                prob[j] = std::exp(prob[j] - maxVal);
                sum += prob[j];
            }
            for (int32_t j = 0; j < col; ++j) {
                prob[j] /= sum;
            }
            std::vector<int32_t> order(col);
            for (int32_t j = 0; j < col; ++j) {
                order[j] = j;
            }
            std::sort(order.begin(), order.end(), [&prob](int32_t a, int32_t b) { return prob[a] > prob[b]; });
            for (int32_t t = 0; t < k; ++t) {
                goldenIdx[i * k + t] = order[t];
                goldenWeight[i * k + t] = prob[order[t]];
            }
        }

        Init310PTiling(*reinterpret_cast<MoeGatingTopKSoftmax310PTilingData*>(tiling), rows, col, k);
        std::vector<half> firstY(rows * k);
        std::vector<int32_t> firstE(rows * k);
        std::vector<int32_t> firstR(rows * k);
        for (int32_t rep = 0; rep < 3; ++rep) {
            std::memset(y, 0, yBytes);
            std::memset(expert_idx, 0, idxBytes);
            std::memset(row_idx, 0, idxBytes);
            ICPU_SET_TILING_KEY(TILING_KEY_310P);
            ICPU_RUN_KF(moe_gating_top_k_softmax, BLOCK_NUM_310P, x, nullptr, y, expert_idx, row_idx, workspace,
                        tiling);
            half* yh = reinterpret_cast<half*>(y);
            int32_t* ei = reinterpret_cast<int32_t*>(expert_idx);
            int32_t* ri = reinterpret_cast<int32_t*>(row_idx);
            for (int32_t i = 0; i < rows; ++i) {
                for (int32_t t = 0; t < k; ++t) {
                    int32_t idx = i * k + t;
                    EXPECT_EQ(ei[idx], goldenIdx[idx]) << "rows=" << rows << " col=" << col << " k=" << k
                                                       << " rep=" << rep << " row=" << i << " t=" << t;
                    EXPECT_EQ(ri[idx], idx) << "rows=" << rows << " col=" << col << " k=" << k << " rep=" << rep
                                            << " row=" << i << " t=" << t;
                    EXPECT_NEAR(static_cast<float>(yh[idx]), goldenWeight[idx], 2e-3f)
                        << "rows=" << rows << " col=" << col << " k=" << k << " rep=" << rep << " row=" << i
                        << " t=" << t;
                }
            }
            if (rep == 0) {
                std::memcpy(firstY.data(), yh, yBytes);
                std::memcpy(firstE.data(), ei, idxBytes);
                std::memcpy(firstR.data(), ri, idxBytes);
            } else {
                EXPECT_EQ(std::memcmp(firstY.data(), yh, yBytes), 0)
                    << "y differs across runs, rows=" << rows << " col=" << col << " k=" << k;
                EXPECT_EQ(std::memcmp(firstE.data(), ei, idxBytes), 0)
                    << "expertIdx differs across runs, rows=" << rows << " col=" << col << " k=" << k;
                EXPECT_EQ(std::memcmp(firstR.data(), ri, idxBytes), 0)
                    << "rowIdx differs across runs, rows=" << rows << " col=" << col << " k=" << k;
            }
        }

        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(expert_idx);
        AscendC::GmFree(row_idx);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
    }
}
#endif
