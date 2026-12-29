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
#include "gtest/gtest.h"
#include "opdev/platform.h"
#include "../../../../op_host/op_api/aclnn_moe_finalize_routing_v5.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;
namespace {
// The toolkit has no aclDataType enumerator for HIFLOAT4; 42 is its aclDataType value.
constexpr aclDataType ACL_DTYPE_HIFLOAT4 = static_cast<aclDataType>(42);

// Calls the first stage of aclnnMoeFinalizeRoutingV5. The special expert inputs are fixed to nullptr and the three
// expert ranges are fixed to [-1, -1]. The ranges are created for each call and must not be destroyed or reused
// here on the normal path: the test framework (OpApiUt in tests/ut/framework_normal/op_api/op_api_ut_common) releases
// every aclIntArray passed through INPUT when the OpApiUt object is destroyed, which is at the end of this call.
// When one of the creations fails, the ranges have not been passed to the framework yet and are released here.
// Returns ACLNN_ERR_INNER_NULLPTR when a range could not be created.
void ReleaseIntArrays(const vector<aclIntArray*>& ranges)
{
    for (aclIntArray* range : ranges) {
        if (range != nullptr) {
            aclDestroyIntArray(range);
        }
    }
}

template <typename X1, typename X2, typename Bias, typename Scales, typename ExpertIdx>
aclnnStatus GetV5WorkspaceSize(const TensorDesc& expandedX, const TensorDesc& expandedRowIdx, X1 x1, X2 x2, Bias bias,
                               Scales scales, ExpertIdx expertIdx, const TensorDesc& expandedXScale,
                               int64_t dropPadMode, int64_t k, const TensorDesc& out, aclOpExecutor*& executor)
{
    vector<int64_t> defaultRange = {-1, -1};
    aclIntArray* zeroExpertRange = aclCreateIntArray(defaultRange.data(), defaultRange.size());
    aclIntArray* copyExpertRange = aclCreateIntArray(defaultRange.data(), defaultRange.size());
    aclIntArray* constantExpertRange = aclCreateIntArray(defaultRange.data(), defaultRange.size());
    if (zeroExpertRange == nullptr || copyExpertRange == nullptr || constantExpertRange == nullptr) {
        ReleaseIntArrays({zeroExpertRange, copyExpertRange, constantExpertRange});
        return ACLNN_ERR_INNER_NULLPTR;
    }

    auto ut = OP_API_UT(aclnnMoeFinalizeRoutingV5,
                        INPUT(expandedX, expandedRowIdx, x1, x2, bias, scales, expertIdx, (aclTensor*)nullptr,
                              (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, expandedXScale,
                              dropPadMode, zeroExpertRange, copyExpertRange, constantExpertRange, k),
                        OUTPUT(out));
    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
}

// A valid HIFLOAT4 case: expanded_x has 16 rows and H = 128, 8 tokens with K = 2, index length 16
struct Hif4Case {
    TensorDesc expandedX = TensorDesc({16, 128}, ACL_DTYPE_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc expandedRowIdx = TensorDesc({16}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 15);
    TensorDesc x1 = TensorDesc({8, 128}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2 = TensorDesc({8, 128}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc bias = TensorDesc({4, 128}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc scales = TensorDesc({8, 2}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0.5, 2.0);
    TensorDesc expertIdx = TensorDesc({8, 2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc expandedXScale = TensorDesc({16, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out = TensorDesc({8, 128}, ACL_BF16, ACL_FORMAT_ND);
    int64_t dropPadMode = 0;
    int64_t k = 2;
};
} // namespace

class l2_moe_finalize_routing_v5_test : public testing::Test {};

// HIFLOAT4: routing weights are provided, K is dim 1 of scales, and the explicit k equals it
TEST_F(l2_moe_finalize_routing_v5_test, hif4_with_routing_weights)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND960DT);
    Hif4Case c;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(GetV5WorkspaceSize(c.expandedX, c.expandedRowIdx, c.x1, c.x2, c.bias, c.scales, c.expertIdx,
                                 c.expandedXScale, c.dropPadMode, c.k, c.out, executor),
              ACLNN_SUCCESS);
}

// HIFLOAT4: no routing weights or auxiliary inputs, K is the default attribute k = 1
TEST_F(l2_moe_finalize_routing_v5_test, hif4_without_routing_weights)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND960DT);
    Hif4Case c;
    c.expandedRowIdx = TensorDesc({8}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 15);
    c.out = TensorDesc({8, 128}, ACL_BF16, ACL_FORMAT_ND);
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(GetV5WorkspaceSize(c.expandedX, c.expandedRowIdx, (aclTensor*)nullptr, (aclTensor*)nullptr,
                                 (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr, c.expandedXScale,
                                 c.dropPadMode, 1, c.out, executor),
              ACLNN_SUCCESS);
}

// HIFLOAT4: routing weights are provided and k is the default 1, so K is derived from dim 1 of scales
TEST_F(l2_moe_finalize_routing_v5_test, hif4_derives_k_from_scales_with_default_k)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND960DT);
    Hif4Case c;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(GetV5WorkspaceSize(c.expandedX, c.expandedRowIdx, c.x1, c.x2, c.bias, c.scales, c.expertIdx,
                                 c.expandedXScale, c.dropPadMode, 1, c.out, executor),
              ACLNN_SUCCESS);
}

// HIFLOAT4: the explicit k is greater than 1 and differs from dim 1 of scales
TEST_F(l2_moe_finalize_routing_v5_test, hif4_rejects_k_conflicting_with_scales)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND960DT);
    Hif4Case c;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(GetV5WorkspaceSize(c.expandedX, c.expandedRowIdx, c.x1, c.x2, c.bias, c.scales, c.expertIdx,
                                 c.expandedXScale, c.dropPadMode, 3, c.out, executor),
              ACLNN_ERR_PARAM_INVALID);
}

// HIFLOAT4: the dequantization scale has an invalid dtype or shape, or the column width of bias differs from H
TEST_F(l2_moe_finalize_routing_v5_test, hif4_rejects_invalid_scale_and_bias)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND960DT);
    for (const auto& scale : {TensorDesc({16, 2}, ACL_BF16, ACL_FORMAT_ND),     // Dtype must be FLOAT
                              TensorDesc({16, 3}, ACL_FLOAT, ACL_FORMAT_ND),    // Width must be H / 64 = 2
                              TensorDesc({15, 2}, ACL_FLOAT, ACL_FORMAT_ND)}) { // Rows must equal the 16 physical rows
        Hif4Case c;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(GetV5WorkspaceSize(c.expandedX, c.expandedRowIdx, c.x1, c.x2, c.bias, c.scales, c.expertIdx, scale,
                                     c.dropPadMode, c.k, c.out, executor),
                  ACLNN_ERR_PARAM_INVALID);
    }
    {
        Hif4Case c;
        c.bias = TensorDesc({4, 64}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(GetV5WorkspaceSize(c.expandedX, c.expandedRowIdx, c.x1, c.x2, c.bias, c.scales, c.expertIdx,
                                     c.expandedXScale, c.dropPadMode, c.k, c.out, executor),
                  ACLNN_ERR_PARAM_INVALID);
    }
}

// The routing weights scales and the dequantization scale expandedXScale are two different inputs, and both
// are rejected when their format is not ND.
TEST_F(l2_moe_finalize_routing_v5_test, hif4_rejects_non_nd_scale_and_scales)
{
    // Goes through the interface check: rejected when the format of expandedXScale is not ND
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND960DT);
        Hif4Case h;
        TensorDesc nclScale({16, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(GetV5WorkspaceSize(h.expandedX, h.expandedRowIdx, h.x1, h.x2, h.bias, h.scales, h.expertIdx, nclScale,
                                     h.dropPadMode, h.k, h.out, executor),
                  ACLNN_ERR_PARAM_INVALID);
    }
    // Goes through the interface check: rejected when the format of the routing weights scales is not ND
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND960DT);
        Hif4Case h;
        TensorDesc nclScales({8, 2}, ACL_BF16, ACL_FORMAT_NCHW);
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(GetV5WorkspaceSize(h.expandedX, h.expandedRowIdx, h.x1, h.x2, h.bias, nclScales, h.expertIdx,
                                     h.expandedXScale, h.dropPadMode, h.k, h.out, executor),
                  ACLNN_ERR_PARAM_INVALID);
    }
}

// MXFP8: resolves K by the same rule as HIFLOAT4. expanded_x has 16 rows and H = 64, index length 16
TEST_F(l2_moe_finalize_routing_v5_test, mxfp8_resolves_k_from_scales)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    TensorDesc expandedX({16, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto expandedRowIdx = TensorDesc({16}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 15);
    auto scales = TensorDesc({8, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.5, 2.0);
    TensorDesc expandedXScale({16, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out({8, 64}, ACL_BF16, ACL_FORMAT_ND);
    aclOpExecutor* executor = nullptr;
    // k is the default 1, so K is derived from dim 1 of scales
    EXPECT_EQ(GetV5WorkspaceSize(expandedX, expandedRowIdx, (aclTensor*)nullptr, (aclTensor*)nullptr,
                                 (aclTensor*)nullptr, scales, (aclTensor*)nullptr, expandedXScale, 0, 1, out, executor),
              ACLNN_SUCCESS);
    // scales is absent, so K is k = 2
    EXPECT_EQ(
        GetV5WorkspaceSize(expandedX, expandedRowIdx, (aclTensor*)nullptr, (aclTensor*)nullptr, (aclTensor*)nullptr,
                           (aclTensor*)nullptr, (aclTensor*)nullptr, expandedXScale, 0, 2, out, executor),
        ACLNN_SUCCESS);
    // The explicit k differs from dim 1 of scales
    EXPECT_EQ(GetV5WorkspaceSize(expandedX, expandedRowIdx, (aclTensor*)nullptr, (aclTensor*)nullptr,
                                 (aclTensor*)nullptr, scales, (aclTensor*)nullptr, expandedXScale, 0, 3, out, executor),
              ACLNN_ERR_PARAM_INVALID);
}
