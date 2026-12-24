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
 * \file test_aclnn_quant_flash_attn.cpp
 * \brief QuantFlashAttn aclnn op_api UT: 接口层阻塞流程校验
 */

#include "gtest/gtest.h"
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/op_errno.h"
#include "opdev/platform.h"

// qfa op_api 未提供公开头文件，此处声明被测接口签名以直接校验 ACLNN 入口行为。
extern "C" aclnnStatus aclnnQuantFlashAttnGetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* v, const aclTensor* qDescale, const aclTensor* kDescale,
    const aclTensor* vDescale, const aclTensor* blockTableOptional, const aclTensor* pScaleOptional,
    const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional,
    const aclTensor* sequsedKvOptional, const aclTensor* sinksOptional, const aclTensor* attnMaskOptional,
    const aclTensor* metadataOptional, const aclTensor* vTailOptional, const aclTensor* blockTableTailOptional,
    const aclTensor* sequsedVTailOptional, const aclTensor* seedOptional, const aclTensor* offsetOptional,
    int64_t quantMode, double softmaxScale, int64_t maskMode, int64_t winLeft, int64_t winRight, int64_t maxSeqlenQ,
    int64_t maxSeqlenKV, const char* layoutQ, const char* layoutQDescale, const char* layoutKv, const char* layoutOut,
    bool returnSoftmaxLse, double dropoutP, const aclTensor* attnOut, const aclTensor* softmaxLseOptional,
    uint64_t* workspaceSize, aclOpExecutor** executor);

namespace {

constexpr double SOFTMAX_SCALE = 0.125;
constexpr int64_t HIF8_QUANT_MODE = 0;
constexpr int64_t MAX_SEQLEN = 128;

// 参数校验由 tiling 统一完成；接口层仅保留阻塞流程继续执行的校验。
aclnnStatus RunQuantFlashAttn(bool returnSoftmaxLse, const aclTensor* softmaxLseOptional)
{
    char layout[] = "TND";
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    return aclnnQuantFlashAttnGetWorkspaceSize(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, HIF8_QUANT_MODE, SOFTMAX_SCALE, 0, -1,
        -1, MAX_SEQLEN, MAX_SEQLEN, layout, layout, layout, layout, returnSoftmaxLse, 0.0, nullptr, softmaxLseOptional,
        &workspaceSize, &executor);
}

class quant_flash_attn_opapi_ut : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    }
};

TEST_F(quant_flash_attn_opapi_ut, return_softmax_lse_requires_softmax_lse)
{
    EXPECT_EQ(RunQuantFlashAttn(true, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

} // namespace
