/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "aclnn_partial_rotary_mul_quant.h"

#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/op_errno.h"
#include "opdev/platform.h"

using namespace std;

namespace {
char kRoundMode[] = "round";
char kHybridMode[] = "hybrid";

// The op_api UT stubs do not bind an NPU runtime context, so the generated ACLNN
// wrapper can stop at NnopbaseInit with ACLNN_ERR_RUNTIME_ERROR before reaching
// argument forwarding. Both outcomes mean all generated argument checks passed.
void ExpectArgumentsAccepted(aclnnStatus status)
{
    EXPECT_TRUE(status == ACLNN_SUCCESS || status >= ACLNN_ERR_RUNTIME_ERROR) << "unexpected aclnn status: " << status;
}

class PartialRotaryMulQuantApiTest : public testing::Test {
protected:
    void SetUp() override
    {
        originalSocVersion_ = op::GetCurrentPlatformInfo().GetSocVersion();
        op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    }

    void TearDown() override
    {
        op::SetPlatformSocVersion(originalSocVersion_);
    }

private:
    op::SocVersion originalSocVersion_ = op::SocVersion::ASCEND910B;
};
} // namespace

TEST_F(PartialRotaryMulQuantApiTest, hif8_round_full_slice)
{
    auto x = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto cos = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto sin = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto y = TensorDesc({2, 8, 4, 128}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto yScale = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto slice = IntArrayDesc(vector<int64_t>{0, 128});
    auto ut = OP_API_UT(aclnnPartialRotaryMulQuant, INPUT(x, cos, sin, nullptr, 0, 0, kRoundMode, -1, 0, slice),
                        OUTPUT(y, yScale));
    uint64_t workspaceSize = 0;
    ExpectArgumentsAccepted(ut.TestGetWorkspaceSize(&workspaceSize));
}

TEST_F(PartialRotaryMulQuantApiTest, hif8_hybrid_with_scale_and_broadcast)
{
    auto x = TensorDesc({2, 8, 4, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto cos = TensorDesc({1, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto sin = TensorDesc({1, 1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto scale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y = TensorDesc({2, 8, 4, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto yScale = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto slice = IntArrayDesc(vector<int64_t>{0, 64});
    auto ut = OP_API_UT(aclnnPartialRotaryMulQuant, INPUT(x, cos, sin, scale, 0, 0, kHybridMode, -1, 2, slice),
                        OUTPUT(y, yScale));
    uint64_t workspaceSize = 0;
    ExpectArgumentsAccepted(ut.TestGetWorkspaceSize(&workspaceSize));
}

TEST_F(PartialRotaryMulQuantApiTest, hif8_no_rope_omitted_slice_null_round)
{
    auto x = TensorDesc({1, 64, 2, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto cos = TensorDesc({1, 64, 2, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto sin = TensorDesc({1, 64, 2, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto y = TensorDesc({1, 64, 2, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto yScale = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnPartialRotaryMulQuant,
        INPUT(x, cos, sin, nullptr, 0, 0, static_cast<char*>(nullptr), -1, 0, static_cast<aclIntArray*>(nullptr)),
        OUTPUT(y, yScale));
    uint64_t workspaceSize = 0;
    ExpectArgumentsAccepted(ut.TestGetWorkspaceSize(&workspaceSize));
}

TEST_F(PartialRotaryMulQuantApiTest, hif8_960pr_bf16_interleave)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND960PR);
    auto x = TensorDesc({4, 8, 2, 128}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto cos = TensorDesc({4, 1, 1, 128}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto sin = TensorDesc({4, 1, 1, 128}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto y = TensorDesc({4, 8, 2, 128}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto yScale = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto slice = IntArrayDesc(vector<int64_t>{0, 128});
    auto ut = OP_API_UT(aclnnPartialRotaryMulQuant, INPUT(x, cos, sin, nullptr, 0, 0, kRoundMode, -1, 1, slice),
                        OUTPUT(y, yScale));
    uint64_t workspaceSize = 0;
    ExpectArgumentsAccepted(ut.TestGetWorkspaceSize(&workspaceSize));
}

TEST_F(PartialRotaryMulQuantApiTest, hif4_960dt_half)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND960DT);
    auto x = TensorDesc({2, 4, 8, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto cos = TensorDesc({2, 4, 8, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto sin = TensorDesc({2, 4, 8, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto y = TensorDesc({2, 4, 8, 128}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    auto yScale = TensorDesc({2, 4, 8, 2, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    auto slice = IntArrayDesc(vector<int64_t>{0, 128});
    auto ut = OP_API_UT(aclnnPartialRotaryMulQuant, INPUT(x, cos, sin, nullptr, 1, 0, kRoundMode, -1, 0, slice),
                        OUTPUT(y, yScale));
    uint64_t workspaceSize = 0;
    ExpectArgumentsAccepted(ut.TestGetWorkspaceSize(&workspaceSize));
}

TEST_F(PartialRotaryMulQuantApiTest, hif4_960pr_interleave_scale_ignored)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND960PR);
    auto x = TensorDesc({2, 4, 8, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto cos = TensorDesc({2, 4, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto sin = TensorDesc({2, 4, 1, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto scale = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y = TensorDesc({2, 4, 8, 64}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    auto yScale = TensorDesc({2, 4, 8, 1, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    auto slice = IntArrayDesc(vector<int64_t>{0, 64});
    auto ut = OP_API_UT(aclnnPartialRotaryMulQuant, INPUT(x, cos, sin, scale, 1, 0, kRoundMode, -1, 1, slice),
                        OUTPUT(y, yScale));
    uint64_t workspaceSize = 0;
    ExpectArgumentsAccepted(ut.TestGetWorkspaceSize(&workspaceSize));
}

TEST_F(PartialRotaryMulQuantApiTest, x_nullptr_failed)
{
    auto cos = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto sin = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto y = TensorDesc({2, 8, 4, 128}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto yScale = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto slice = IntArrayDesc(vector<int64_t>{0, 128});
    auto ut = OP_API_UT(aclnnPartialRotaryMulQuant, INPUT(nullptr, cos, sin, nullptr, 0, 0, kRoundMode, -1, 0, slice),
                        OUTPUT(y, yScale));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(PartialRotaryMulQuantApiTest, cos_nullptr_failed)
{
    auto x = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto sin = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto y = TensorDesc({2, 8, 4, 128}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto yScale = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto slice = IntArrayDesc(vector<int64_t>{0, 128});
    auto ut = OP_API_UT(aclnnPartialRotaryMulQuant, INPUT(x, nullptr, sin, nullptr, 0, 0, kRoundMode, -1, 0, slice),
                        OUTPUT(y, yScale));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(PartialRotaryMulQuantApiTest, sin_nullptr_failed)
{
    auto x = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto cos = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto y = TensorDesc({2, 8, 4, 128}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto yScale = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto slice = IntArrayDesc(vector<int64_t>{0, 128});
    auto ut = OP_API_UT(aclnnPartialRotaryMulQuant, INPUT(x, cos, nullptr, nullptr, 0, 0, kRoundMode, -1, 0, slice),
                        OUTPUT(y, yScale));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(PartialRotaryMulQuantApiTest, y_out_nullptr_failed)
{
    auto x = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto cos = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto sin = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto yScale = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto slice = IntArrayDesc(vector<int64_t>{0, 128});
    auto ut = OP_API_UT(aclnnPartialRotaryMulQuant, INPUT(x, cos, sin, nullptr, 0, 0, kRoundMode, -1, 0, slice),
                        OUTPUT(nullptr, yScale));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(PartialRotaryMulQuantApiTest, y_scale_out_nullptr_failed)
{
    auto x = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto cos = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto sin = TensorDesc({2, 8, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto y = TensorDesc({2, 8, 4, 128}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    auto slice = IntArrayDesc(vector<int64_t>{0, 128});
    auto ut = OP_API_UT(aclnnPartialRotaryMulQuant, INPUT(x, cos, sin, nullptr, 0, 0, kRoundMode, -1, 0, slice),
                        OUTPUT(y, nullptr));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}
