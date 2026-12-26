/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transdata.h"
#include "aclnn_kernels/transpose.h"
#include "level0/fill.h"
#include "level0/squeeze.h"
#include "level0/unsqueeze.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

namespace {
int g_fillCalls = 0;
int g_reFormatCalls = 0;
int g_viewCopyCalls = 0;
bool g_failFill = false;
bool g_failReFormat = false;

void ResetMockState()
{
    g_fillCalls = 0;
    g_reFormatCalls = 0;
    g_viewCopyCalls = 0;
    g_failFill = false;
    g_failReFormat = false;
}
} // namespace

namespace l0op {
static const aclTensor* TensorUtilMockFill(const aclTensor* /*dims*/, const aclTensor* value,
                                           const aclIntArray* /*outShape*/, aclOpExecutor* /*executor*/)
{
    ++g_fillCalls;
    return g_failFill ? nullptr : value;
}

static const aclTensor* TensorUtilMockReFormat(const aclTensor* x, const op::Format& /*format*/,
                                               aclOpExecutor* /*executor*/ = nullptr)
{
    ++g_reFormatCalls;
    return g_failReFormat ? nullptr : x;
}

static const aclTensor* TensorUtilMockViewCopy(const aclTensor* x, const aclTensor* /*y*/, aclOpExecutor* /*executor*/)
{
    ++g_viewCopyCalls;
    return x;
}
} // namespace l0op

// Compile the production implementation in this test translation unit and redirect
// only its l0op dependencies to test-local uniquely named mocks, so these mocks do
// not override opapi_stub symbols used by other op_api UT cases.
#define Fill TensorUtilMockFill
#define ReFormat TensorUtilMockReFormat
#define ViewCopy TensorUtilMockViewCopy
#include "util/tensor_util.cpp"
#undef ViewCopy
#undef ReFormat
#undef Fill

namespace {
struct TensorUtilExecutor : aclOpExecutor {
    TensorUtilExecutor() = default;
};

class TensorUtilHostTest : public testing::Test {
protected:
    void SetUp() override
    {
        ResetMockState();
    }

    void TearDown() override
    {
        ResetMockState();
    }

    static aclnnStatus RunProcessEmptyTensorWithValue()
    {
        TensorUtilExecutor executor;
        aclTensor* src = executor.AllocTensor(op::Shape{2, 3}, op::DataType::DT_FLOAT);
        EXPECT_NE(src, nullptr);
        if (src == nullptr) {
            return ACLNN_ERR_INNER;
        }
        return op::ProcessEmptyTensorWithValue(src, 0.0f, &executor);
    }
};

TEST_F(TensorUtilHostTest, FillFailureReturnsNullptrWithoutViewCopy)
{
    g_failFill = true;
    EXPECT_EQ(RunProcessEmptyTensorWithValue(), ACLNN_ERR_INNER_NULLPTR);
    EXPECT_EQ(g_fillCalls, 1);
    EXPECT_EQ(g_reFormatCalls, 0);
    EXPECT_EQ(g_viewCopyCalls, 0);
}

TEST_F(TensorUtilHostTest, ReFormatFailureReturnsNullptrWithoutViewCopy)
{
    g_failReFormat = true;
    EXPECT_EQ(RunProcessEmptyTensorWithValue(), ACLNN_ERR_INNER_NULLPTR);
    EXPECT_EQ(g_fillCalls, 1);
    EXPECT_EQ(g_reFormatCalls, 1);
    EXPECT_EQ(g_viewCopyCalls, 0);
}

TEST_F(TensorUtilHostTest, SuccessCallsViewCopyOnce)
{
    EXPECT_EQ(RunProcessEmptyTensorWithValue(), ACLNN_SUCCESS);
    EXPECT_EQ(g_fillCalls, 1);
    EXPECT_EQ(g_reFormatCalls, 1);
    EXPECT_EQ(g_viewCopyCalls, 1);
}

TEST_F(TensorUtilHostTest, NullSrcReturnsParamNullptrWithoutMockCalls)
{
    TensorUtilExecutor executor;
    EXPECT_EQ(op::ProcessEmptyTensorWithValue(nullptr, 0.0f, &executor), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(g_fillCalls, 0);
    EXPECT_EQ(g_reFormatCalls, 0);
    EXPECT_EQ(g_viewCopyCalls, 0);
}

TEST_F(TensorUtilHostTest, NullExecutorReturnsParamNullptrWithoutMockCalls)
{
    TensorUtilExecutor executor;
    aclTensor* src = executor.AllocTensor(op::Shape{2, 3}, op::DataType::DT_FLOAT);
    ASSERT_NE(src, nullptr);
    EXPECT_EQ(op::ProcessEmptyTensorWithValue(src, 0.0f, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(g_fillCalls, 0);
    EXPECT_EQ(g_reFormatCalls, 0);
    EXPECT_EQ(g_viewCopyCalls, 0);
}
} // namespace
