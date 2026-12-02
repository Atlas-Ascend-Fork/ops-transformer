/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include <cstdint>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_prompt_flash_attention_v3.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"
using namespace std;
using namespace op;

class prompt_flash_attention_v3_opapi_ut : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        // cout << "prompt_flash_attention_v3_opapi_ut SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        // cout << "prompt_flash_attention_v3_opapi_ut TearDown" << endl;
    }
};

// dav3510 reject
TEST_F(prompt_flash_attention_v3_opapi_ut, prompt_flash_attention_v3_aclnn_950_unsupported)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    char inputLayout[] = "BNSD";
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus aclRet = aclnnPromptFlashAttentionV3GetWorkspaceSize(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 8,
        0.08838834764831843, INT64_MAX, 0, inputLayout, 8, 0, 1, nullptr, &workspaceSize, &executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_RUNTIME_ERROR);
    EXPECT_EQ(executor, nullptr);

    aclRet = aclnnPromptFlashAttentionV3(nullptr, 0, nullptr, nullptr);
    EXPECT_EQ(aclRet, ACLNN_ERR_RUNTIME_ERROR);
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
}

// dav5102 reject
TEST_F(prompt_flash_attention_v3_opapi_ut, prompt_flash_attention_v3_aclnn_5102_unsupported)
{
    op::ScopedPlatformNpuArch guard(NpuArch::DAV_5102);
    char inputLayout[] = "BNSD";
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus aclRet = aclnnPromptFlashAttentionV3GetWorkspaceSize(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 8,
        1.0, INT64_MAX, 0, inputLayout, 8, 0, 1, nullptr, &workspaceSize, &executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_RUNTIME_ERROR);
    EXPECT_EQ(executor, nullptr);

    aclRet = aclnnPromptFlashAttentionV3(nullptr, 0, nullptr, nullptr);
    EXPECT_EQ(aclRet, ACLNN_ERR_RUNTIME_ERROR);
}

// BNSD layout, FP16, no quantization, standard MHA
TEST_F(prompt_flash_attention_v3_opapi_ut, prompt_flash_attention_v3_aclnn_0)
{
    const int64_t numHeads = 8;
    const double scaleValue = 0.08838834764831843; // 1 / sqrt(128)
    const int64_t preTokens = INT64_MAX;
    const int64_t nextTokens = 0;
    char inputLayout[] = "BNSD";
    const int64_t numKeyValueHeads = 8;
    const int64_t sparseMode = 0;
    const int64_t innerPrecise = 1;

    auto ut = OP_API_UT(
        aclnnPromptFlashAttentionV3,
        INPUT(TensorDesc({2, 8, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1), // query
              TensorDesc({2, 8, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1), // key
              TensorDesc({2, 8, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1), // value
              nullptr,                                                                   // pseShift
              nullptr,                                                                   // attenMask
              nullptr,                                                                   // actualSeqLengths
              nullptr,                                                                   // actualSeqLengthsKv
              nullptr,                                                                   // deqScale1
              nullptr,                                                                   // quantScale1
              nullptr,                                                                   // deqScale2
              nullptr,                                                                   // quantScale2
              nullptr,                                                                   // quantOffset2
              numHeads, scaleValue, preTokens, nextTokens, inputLayout, numKeyValueHeads, sparseMode, innerPrecise),
        OUTPUT(TensorDesc({}, ACL_FLOAT16, ACL_FORMAT_ND) // attentionOut
               ));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// BSH layout, FP16, GQA (N_q=8, N_kv=1)
TEST_F(prompt_flash_attention_v3_opapi_ut, prompt_flash_attention_v3_aclnn_1)
{
    const int64_t numHeads = 8;
    const double scaleValue = 0.08838834764831843; // 1 / sqrt(128)
    const int64_t preTokens = INT64_MAX;
    const int64_t nextTokens = 0;
    char inputLayout[] = "BSH";
    const int64_t numKeyValueHeads = 1;
    const int64_t sparseMode = 0;
    const int64_t innerPrecise = 0;

    auto ut = OP_API_UT(
        aclnnPromptFlashAttentionV3,
        INPUT(TensorDesc({2, 64, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1), // query: B,S,H_q=N_q*D=8*128
              TensorDesc({2, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1),  // key:   B,S,H_kv=N_kv*D=1*128
              TensorDesc({2, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1),  // value: B,S,H_kv
              nullptr,                                                                 // pseShift
              nullptr,                                                                 // attenMask
              nullptr,                                                                 // actualSeqLengths
              nullptr,                                                                 // actualSeqLengthsKv
              nullptr,                                                                 // deqScale1
              nullptr,                                                                 // quantScale1
              nullptr,                                                                 // deqScale2
              nullptr,                                                                 // quantScale2
              nullptr,                                                                 // quantOffset2
              numHeads, scaleValue, preTokens, nextTokens, inputLayout, numKeyValueHeads, sparseMode, innerPrecise),
        OUTPUT(TensorDesc({}, ACL_FLOAT16, ACL_FORMAT_ND) // attentionOut: B,S,H_q
               ));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

namespace {
class PfaV3ValidationTest : public prompt_flash_attention_v3_opapi_ut {
protected:
    using Tensor = decltype(TensorDesc().ToAclType());
    Tensor fp16_ = TensorDesc({1, 2, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    Tensor int8_ = TensorDesc({1, 2, 16, 64}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    Tensor fp32Scale_ = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    Tensor bf16Scale_ = TensorDesc({1}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    Tensor uint64Scale_ = TensorDesc({1}, ACL_UINT64, ACL_FORMAT_ND).ToAclType();
    const aclTensor* query_ = fp16_.get();
    const aclTensor* key_ = fp16_.get();
    const aclTensor* value_ = fp16_.get();
    const aclTensor* output_ = fp16_.get();
    const aclTensor* deq1_ = nullptr;
    const aclTensor* quant1_ = nullptr;
    const aclTensor* deq2_ = nullptr;
    const aclTensor* quant2_ = nullptr;
    const aclIntArray* seq_ = nullptr;
    const aclIntArray* kvSeq_ = nullptr;
    char* layout_ = const_cast<char*>("BNSD");
    int64_t heads_ = 2;
    int64_t kvHeads_ = 2;
    int64_t precise_ = 1;
    int64_t sparse_ = 0;
    uint64_t workspace_ = 0;
    aclOpExecutor* executor_ = nullptr;

    void SetUp() override
    {
        ASSERT_NE(fp16_.get(), nullptr);
        ASSERT_NE(int8_.get(), nullptr);
        ASSERT_NE(fp32Scale_.get(), nullptr);
        ASSERT_NE(bf16Scale_.get(), nullptr);
        ASSERT_NE(uint64Scale_.get(), nullptr);
    }

    aclnnStatus Run(uint64_t* workspace, aclOpExecutor** executor)
    {
        return aclnnPromptFlashAttentionV3GetWorkspaceSize(
            query_, key_, value_, nullptr, nullptr, seq_, kvSeq_, deq1_, quant1_, deq2_, quant2_, nullptr, heads_,
            0.125, INT64_MAX, 0, layout_, kvHeads_, sparse_, precise_, output_, workspace, executor);
    }

    aclnnStatus Run()
    {
        return Run(&workspace_, &executor_);
    }
};
} // namespace

TEST_F(PfaV3ValidationTest, required_pointers_return_param_nullptr)
{
    EXPECT_EQ(Run(nullptr, &executor_), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(Run(&workspace_, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    for (auto pointer : {&query_, &key_, &value_, &output_}) {
        *pointer = nullptr;
        EXPECT_EQ(Run(), ACLNN_ERR_PARAM_NULLPTR);
        *pointer = fp16_.get();
    }
    layout_ = nullptr;
    EXPECT_EQ(Run(), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(executor_, nullptr);
}

TEST_F(PfaV3ValidationTest, invalid_attributes_return_param_invalid)
{
    for (int64_t mode : {-1, 4, 5}) {
        precise_ = mode;
        EXPECT_EQ(Run(), ACLNN_ERR_PARAM_INVALID) << mode;
    }
    precise_ = 1;
    for (int64_t mode : {-1, 5}) {
        sparse_ = mode;
        EXPECT_EQ(Run(), ACLNN_ERR_PARAM_INVALID) << mode;
    }
    op::ScopedPlatformNpuArch guard(NpuArch::DAV_2002);
    sparse_ = 1;
    EXPECT_EQ(Run(), ACLNN_ERR_PARAM_INVALID);
    sparse_ = 0;
    precise_ = 5;
    EXPECT_EQ(Run(), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(executor_, nullptr);
}

TEST_F(PfaV3ValidationTest, tnd_requires_nonempty_equal_length_arrays)
{
    const int64_t lengths[] = {8, 12};
    using IntArray = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;
    IntArray seq(aclCreateIntArray(lengths, 2), aclDestroyIntArray);
    IntArray shorter(aclCreateIntArray(lengths, 1), aclDestroyIntArray);
    IntArray empty(aclCreateIntArray(lengths, 0), aclDestroyIntArray);
    ASSERT_NE(seq.get(), nullptr);
    ASSERT_NE(shorter.get(), nullptr);
    ASSERT_NE(empty.get(), nullptr);
    layout_ = const_cast<char*>("TND");
    seq_ = seq.get();
    EXPECT_EQ(Run(), ACLNN_ERR_PARAM_NULLPTR);
    seq_ = nullptr;
    kvSeq_ = seq.get();
    EXPECT_EQ(Run(), ACLNN_ERR_PARAM_NULLPTR);
    seq_ = empty.get();
    kvSeq_ = empty.get();
    EXPECT_EQ(Run(), ACLNN_ERR_PARAM_INVALID);
    seq_ = seq.get();
    kvSeq_ = shorter.get();
    EXPECT_EQ(Run(), ACLNN_ERR_PARAM_INVALID);

    // Valid length arrays must preserve the existing numHeads validation.
    auto tnd = TensorDesc({12, 8, 192}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    ASSERT_NE(tnd.get(), nullptr);
    query_ = key_ = value_ = output_ = tnd.get();
    kvSeq_ = seq.get();
    kvHeads_ = 8;
    heads_ = 0;
    EXPECT_EQ(Run(), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(executor_, nullptr);
}

TEST_F(PfaV3ValidationTest, quantization_types_and_required_scales)
{
    query_ = key_ = value_ = output_ = int8_.get();
    deq1_ = quant1_ = deq2_ = quant2_ = fp32Scale_.get();
    for (auto pointer : {&deq1_, &quant1_, &deq2_}) {
        *pointer = bf16Scale_.get();
        EXPECT_EQ(Run(), ACLNN_ERR_PARAM_INVALID);
        *pointer = fp32Scale_.get();
    }
    for (auto pointer : {&deq1_, &quant1_, &deq2_, &quant2_}) {
        *pointer = nullptr;
        EXPECT_EQ(Run(), ACLNN_ERR_PARAM_NULLPTR);
        *pointer = fp32Scale_.get();
    }
    query_ = key_ = value_ = fp16_.get();
    deq1_ = quant1_ = deq2_ = quant2_ = nullptr;
    EXPECT_EQ(Run(), ACLNN_ERR_PARAM_NULLPTR);

    // Supported scale types must not bypass the existing numHeads validation.
    query_ = key_ = value_ = int8_.get();
    quant1_ = quant2_ = fp32Scale_.get();
    heads_ = 0;
    for (auto scale : {fp32Scale_.get(), uint64Scale_.get()}) {
        deq1_ = deq2_ = scale;
        EXPECT_EQ(Run(), ACLNN_ERR_PARAM_INVALID);
    }
    EXPECT_EQ(executor_, nullptr);
}
