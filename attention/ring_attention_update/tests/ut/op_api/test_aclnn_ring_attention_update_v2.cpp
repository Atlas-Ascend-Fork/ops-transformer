/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include <gtest/gtest.h>
#include "../../../op_host/op_api/aclnn_ring_attention_update.h"
#include "opdev/op_errno.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

class RingAttentionUpdateApiTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "RingAttentionUpdateApiTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "RingAttentionUpdateApiTest TearDown" << std::endl;
    }
};

TEST_F(RingAttentionUpdateApiTest, aclnn_ring_attention_update_v2_sbh_fp32)
{
    auto prev_attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto prev_softmax_max = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto prev_softmax_sum = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_softmax_max = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_softmax_sum = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    char input_layout[] = "SBH";
    char input_softmax_layout[] = "SBH";

    auto attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT, ACL_FORMAT_ND);
    auto softmax_max = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto softmax_sum = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnRingAttentionUpdateV2,
                        INPUT(prev_attn_out, prev_softmax_max, prev_softmax_sum, cur_attn_out, cur_softmax_max,
                              cur_softmax_sum, nullptr, input_layout, input_softmax_layout),
                        OUTPUT(attn_out, softmax_max, softmax_sum));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(RingAttentionUpdateApiTest, aclnn_ring_attention_update_v2_sbh_fp16)
{
    auto prev_attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto prev_softmax_max = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto prev_softmax_sum = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_softmax_max = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_softmax_sum = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    char input_layout[] = "SBH";
    char input_softmax_layout[] = "SBH";

    auto attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto softmax_max = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto softmax_sum = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnRingAttentionUpdateV2,
                        INPUT(prev_attn_out, prev_softmax_max, prev_softmax_sum, cur_attn_out, cur_softmax_max,
                              cur_softmax_sum, nullptr, input_layout, input_softmax_layout),
                        OUTPUT(attn_out, softmax_max, softmax_sum));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(RingAttentionUpdateApiTest, aclnn_ring_attention_update_v2_rejects_invalid_sbh_shapes)
{
    char inputLayout[] = "SBH";
    char softmaxLayout[] = "";
    auto softmax = TensorDesc({1, 4, 4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    const auto checkShapes = [&](int64_t prevH, int64_t curH) {
        auto prevAttn = TensorDesc({4, 1, prevH}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto curAttn = TensorDesc({4, 1, curH}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto attnOut = TensorDesc({4, 1, prevH}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto ut =
            OP_API_UT(aclnnRingAttentionUpdateV2,
                      INPUT(prevAttn, softmax, softmax, curAttn, softmax, softmax, nullptr, inputLayout, softmaxLayout),
                      OUTPUT(attnOut, softmax, softmax));
        uint64_t workspaceSize = 0;
        return ut.TestGetWorkspaceSize(&workspaceSize);
    };

    EXPECT_EQ(checkShapes(128, 128), ACLNN_SUCCESS);
    EXPECT_EQ(checkShapes(130, 130), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(checkShapes(128, 64), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(RingAttentionUpdateApiTest, aclnn_ring_attention_update_v2_rejects_invalid_tnd_shapes)
{
    char inputLayout[] = "TND";
    char softmaxLayout[] = "TND";
    const std::vector<int64_t> validSoftmaxShape{64, 2, 8};
    const std::array<std::vector<int64_t>, 4> validSoftmaxShapes{validSoftmaxShape, validSoftmaxShape,
                                                                 validSoftmaxShape, validSoftmaxShape};
    auto prevAttn = TensorDesc({64, 2, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto seqLen = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).Value(std::vector<int64_t>{0, 64});
    auto attnOut = TensorDesc({64, 2, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto softmaxOut = TensorDesc(validSoftmaxShape, ACL_FLOAT, ACL_FORMAT_ND);
    const auto checkShapes = [&](int64_t curD, const std::array<std::vector<int64_t>, 4>& softmaxShapes) {
        auto curAttn = TensorDesc({64, 2, curD}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto prevMax = TensorDesc(softmaxShapes[0], ACL_FLOAT, ACL_FORMAT_ND);
        auto prevSum = TensorDesc(softmaxShapes[1], ACL_FLOAT, ACL_FORMAT_ND);
        auto curMax = TensorDesc(softmaxShapes[2], ACL_FLOAT, ACL_FORMAT_ND);
        auto curSum = TensorDesc(softmaxShapes[3], ACL_FLOAT, ACL_FORMAT_ND);
        auto ut =
            OP_API_UT(aclnnRingAttentionUpdateV2,
                      INPUT(prevAttn, prevMax, prevSum, curAttn, curMax, curSum, seqLen, inputLayout, softmaxLayout),
                      OUTPUT(attnOut, softmaxOut, softmaxOut));
        uint64_t workspaceSize = 0;
        return ut.TestGetWorkspaceSize(&workspaceSize);
    };

    EXPECT_EQ(checkShapes(64, validSoftmaxShapes), ACLNN_SUCCESS);
    EXPECT_EQ(checkShapes(128, validSoftmaxShapes), ACLNN_ERR_PARAM_INVALID);
    for (size_t index = 0; index < validSoftmaxShapes.size(); ++index) {
        auto softmaxShapes = validSoftmaxShapes;
        softmaxShapes[index][0] += 1;
        EXPECT_EQ(checkShapes(64, softmaxShapes), ACLNN_ERR_PARAM_INVALID) << "T mismatch at input " << index;
        softmaxShapes[index] = validSoftmaxShape;
        softmaxShapes[index][1] += 1;
        EXPECT_EQ(checkShapes(64, softmaxShapes), ACLNN_ERR_PARAM_INVALID) << "N mismatch at input " << index;
    }
}
// 六个 softmax 张量（四个输入、两个输出）里只要有一个不是 fp32，第一段就必须返回 161002。
// 参数 0..3 依次把 prevMax/prevSum/curMax/curSum 输入改成 INT32，4/5 把两个输出改成 INT32；
// 修复前要求「全部非 fp32」才报错，单个非法 dtype 会漏到执行段并返回 561000。
class RingAttentionUpdateSoftmaxDtypeTest : public testing::TestWithParam<int> {};

TEST_P(RingAttentionUpdateSoftmaxDtypeTest, rejects_each_non_fp32_softmax_tensor)
{
    const int bad = GetParam();
    const auto softmax_dtype = [bad](int index) { return bad == index ? ACL_INT32 : ACL_FLOAT; };
    auto prev_attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto prev_softmax_max = TensorDesc({2, 12, 1024, 8}, softmax_dtype(0), ACL_FORMAT_ND).ValueRange(0, 1);
    auto prev_softmax_sum = TensorDesc({2, 12, 1024, 8}, softmax_dtype(1), ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_softmax_max = TensorDesc({2, 12, 1024, 8}, softmax_dtype(2), ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_softmax_sum = TensorDesc({2, 12, 1024, 8}, softmax_dtype(3), ACL_FORMAT_ND).ValueRange(0, 1);
    char input_layout[] = "SBH";
    char input_softmax_layout[] = "SBH";

    auto attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT, ACL_FORMAT_ND);
    auto softmax_max = TensorDesc({2, 12, 1024, 8}, softmax_dtype(4), ACL_FORMAT_ND);
    auto softmax_sum = TensorDesc({2, 12, 1024, 8}, softmax_dtype(5), ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnRingAttentionUpdateV2,
                        INPUT(prev_attn_out, prev_softmax_max, prev_softmax_sum, cur_attn_out, cur_softmax_max,
                              cur_softmax_sum, nullptr, input_layout, input_softmax_layout),
                        OUTPUT(attn_out, softmax_max, softmax_sum));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID) << "softmax tensor index " << bad;
}

INSTANTIATE_TEST_SUITE_P(SixSoftmaxTensors, RingAttentionUpdateSoftmaxDtypeTest, testing::Range(0, 6));

// inputLayoutOptional 传空指针时必须在第一段返回 161001，而不是在库内构造 std::string
// 抛 std::logic_error 并以 SIGABRT 终止进程。
TEST_F(RingAttentionUpdateApiTest, aclnn_ring_attention_update_v2_null_input_layout)
{
    auto prev_attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto prev_softmax_max = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto prev_softmax_sum = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_softmax_max = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_softmax_sum = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    char input_softmax_layout[] = "SBH";

    auto attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT, ACL_FORMAT_ND);
    auto softmax_max = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto softmax_sum = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnRingAttentionUpdateV2,
                        INPUT(prev_attn_out, prev_softmax_max, prev_softmax_sum, cur_attn_out, cur_softmax_max,
                              cur_softmax_sum, nullptr, static_cast<char*>(nullptr), input_softmax_layout),
                        OUTPUT(attn_out, softmax_max, softmax_sum));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// V1 入口接收同一个 inputLayoutOptional，同样必须在第一段返回 161001。
TEST_F(RingAttentionUpdateApiTest, aclnn_ring_attention_update_v1_null_input_layout)
{
    auto prev_attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto prev_softmax_max = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto prev_softmax_sum = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_softmax_max = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto cur_softmax_sum = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);

    auto attn_out = TensorDesc({1024, 2, 1536}, ACL_FLOAT, ACL_FORMAT_ND);
    auto softmax_max = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto softmax_sum = TensorDesc({2, 12, 1024, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnRingAttentionUpdate,
                        INPUT(prev_attn_out, prev_softmax_max, prev_softmax_sum, cur_attn_out, cur_softmax_max,
                              cur_softmax_sum, nullptr, static_cast<char*>(nullptr)),
                        OUTPUT(attn_out, softmax_max, softmax_sum));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}
