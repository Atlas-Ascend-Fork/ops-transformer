/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <float.h>
#include <thread>
#include <gmock/gmock.h>
#include <vector>
#include <array>
#include "log/log.h"
#include "gtest/gtest.h"
#include "../../../../op_api/aclnn_grouped_matmul_finalize_routing.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

#include <memory>
#include <string>
#include <vector>

#include "../../../../op_api/aclnn_grouped_matmul_finalize_routing_v2.h"
#include "../../../../op_api/aclnn_grouped_matmul_finalize_routing_v3.h"
#include "../../../../op_api/aclnn_grouped_matmul_finalize_routing_weight_nz.h"
#include "../../../../op_api/aclnn_grouped_matmul_finalize_routing_weight_nz_v2.h"
#include "../../../../op_api/grouped_matmul_finalize_routing_950_checker.h"
#include "../../../../op_api/grouped_matmul_finalize_routing_weight_quant_950_checker.h"

using namespace std;
using namespace op;

class l2_GroupedMatmulFinalizeRouting_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "l2_GroupedMatmulFinalizeRouting_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "l2_GroupedMatmulFinalizeRouting_test TearDown" << endl;
    }
};

static const int NORMAL_K_VAL = 2048;
static const int NORMAL_N_VAL = 7168;

TEST_F(l2_GroupedMatmulFinalizeRouting_test, ascend910B2_test_opapi_w4a8_normal_case)
{
    int64_t m = 192;
    int64_t k = NORMAL_K_VAL;
    int64_t n = NORMAL_N_VAL;
    int64_t e = 4;
    int64_t bs = 24;
    int64_t bsdp = 8;
    int64_t quantGroupSize = 256;

    TensorDesc x1_desc = TensorDesc({m, k}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc =
        TensorDesc({e, k, n / 8}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {e, n / 32, k / 16, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({e, k / quantGroupSize, n}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc perTokenScale_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc groupList_desc = TensorDesc({e}, ACL_INT64, ACL_FORMAT_ND).ValueRange(bs, bs);
    TensorDesc bias_desc = TensorDesc({e, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc shared_input_desc = TensorDesc({bsdp, n}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc logits_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc row_index_desc = TensorDesc({m}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({bs, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ut = OP_API_UT(aclnnGroupedMatmulFinalizeRouting,
                        INPUT(x1_desc, x2_desc, scale_desc, bias_desc, perTokenScale_desc, groupList_desc,
                              shared_input_desc, logits_desc, row_index_desc, 0, 1.0, 0, false, false, 1),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_GroupedMatmulFinalizeRouting_test, ascend910B2_test_opapi_w4a8_bias_not_null_case)
{
    int64_t m = 192;
    int64_t k = NORMAL_K_VAL;
    int64_t n = NORMAL_N_VAL;
    int64_t e = 4;
    int64_t bs = 24;
    int64_t bsdp = 8;
    int64_t quantGroupSize = 256;

    TensorDesc x1_desc = TensorDesc({m, k}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc =
        TensorDesc({e, k, n / 8}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {e, n / 32, k / 16, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({e, k / quantGroupSize, n}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc perTokenScale_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc groupList_desc = TensorDesc({e}, ACL_INT64, ACL_FORMAT_ND).ValueRange(bs, bs);

    TensorDesc shared_input_desc = TensorDesc({bsdp, n}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc logits_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc row_index_desc = TensorDesc({m}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({bs, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ut = OP_API_UT(aclnnGroupedMatmulFinalizeRouting,
                        INPUT(x1_desc, x2_desc, scale_desc, nullptr, perTokenScale_desc, groupList_desc,
                              shared_input_desc, logits_desc, row_index_desc, 0, 1.0, 0, false, false, 1),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_GroupedMatmulFinalizeRouting_test, ascend910B2_test_opapi_nd_not_support_w8a8_case)
{
    int64_t m = 192;
    int64_t k = NORMAL_K_VAL;
    int64_t n = NORMAL_N_VAL;
    int64_t e = 4;
    int64_t bs = 24;
    int64_t bsdp = 8;
    int64_t quantGroupSize = 256;

    TensorDesc x1_desc = TensorDesc({m, k}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc =
        TensorDesc({e, k, n / 8}, ACL_INT8, ACL_FORMAT_ND, {}, 0, {e, n / 32, k / 16, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({e, k / quantGroupSize, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc perTokenScale_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc groupList_desc = TensorDesc({e}, ACL_INT64, ACL_FORMAT_ND).ValueRange(bs, bs);
    TensorDesc bias_desc = TensorDesc({e, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc shared_input_desc = TensorDesc({bsdp, n}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc logits_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc row_index_desc = TensorDesc({m}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({bs, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ut = OP_API_UT(aclnnGroupedMatmulFinalizeRouting,
                        INPUT(x1_desc, x2_desc, scale_desc, bias_desc, perTokenScale_desc, groupList_desc,
                              shared_input_desc, logits_desc, row_index_desc, 0, 1.0, 0, false, false, 1),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_GroupedMatmulFinalizeRouting_test, ascend910B2_test_opapi_w4a8_scale_not_int64_case)
{
    int64_t m = 192;
    int64_t k = NORMAL_K_VAL;
    int64_t n = NORMAL_N_VAL;
    int64_t e = 4;
    int64_t bs = 24;
    int64_t bsdp = 8;
    int64_t quantGroupSize = 256;

    TensorDesc x1_desc = TensorDesc({m, k}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc =
        TensorDesc({e, k, n / 8}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {e, n / 32, k / 16, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({e, k / quantGroupSize, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc perTokenScale_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc groupList_desc = TensorDesc({e}, ACL_INT64, ACL_FORMAT_ND).ValueRange(bs, bs);
    TensorDesc bias_desc = TensorDesc({e, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc shared_input_desc = TensorDesc({bsdp, n}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc logits_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc row_index_desc = TensorDesc({m}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({bs, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ut = OP_API_UT(aclnnGroupedMatmulFinalizeRouting,
                        INPUT(x1_desc, x2_desc, scale_desc, bias_desc, perTokenScale_desc, groupList_desc,
                              shared_input_desc, logits_desc, row_index_desc, 0, 1.0, 0, false, false, 1),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_GroupedMatmulFinalizeRouting_test, ascend910B2_test_not_support_k_n_case)
{
    int64_t m = 192;
    int64_t k = 256;
    int64_t n = NORMAL_N_VAL;
    int64_t e = 4;
    int64_t bs = 24;
    int64_t bsdp = 8;
    int64_t quantGroupSize = 256;

    TensorDesc x1_desc = TensorDesc({m, k}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc =
        TensorDesc({e, k, n / 8}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {e, n / 32, k / 16, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({e, k / quantGroupSize, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc perTokenScale_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc groupList_desc = TensorDesc({e}, ACL_INT64, ACL_FORMAT_ND).ValueRange(bs, bs);
    TensorDesc bias_desc = TensorDesc({e, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc shared_input_desc = TensorDesc({bsdp, n}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc logits_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc row_index_desc = TensorDesc({m}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({bs, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ut = OP_API_UT(aclnnGroupedMatmulFinalizeRouting,
                        INPUT(x1_desc, x2_desc, scale_desc, bias_desc, perTokenScale_desc, groupList_desc,
                              shared_input_desc, logits_desc, row_index_desc, 0, 1.0, 0, false, false, 1),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_GroupedMatmulFinalizeRouting_test, ascend910B2_test_scale_dim_not_3_case)
{
    int64_t m = 192;
    int64_t k = NORMAL_K_VAL;
    int64_t n = NORMAL_N_VAL;
    int64_t e = 4;
    int64_t bs = 24;
    int64_t bsdp = 8;
    int64_t quantGroupSize = 256;

    TensorDesc x1_desc = TensorDesc({m, k}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc =
        TensorDesc({e, k, n / 8}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {e, n / 32, k / 16, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({e, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc perTokenScale_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc groupList_desc = TensorDesc({e}, ACL_INT64, ACL_FORMAT_ND).ValueRange(bs, bs);
    TensorDesc bias_desc = TensorDesc({e, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc shared_input_desc = TensorDesc({bsdp, n}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc logits_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc row_index_desc = TensorDesc({m}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({bs, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ut = OP_API_UT(aclnnGroupedMatmulFinalizeRouting,
                        INPUT(x1_desc, x2_desc, scale_desc, bias_desc, perTokenScale_desc, groupList_desc,
                              shared_input_desc, logits_desc, row_index_desc, 0, 1.0, 0, false, false, 1),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_GroupedMatmulFinalizeRouting_test, ascend910B2_test_scale_shape_invalid_case)
{
    int64_t m = 192;
    int64_t k = NORMAL_N_VAL;
    int64_t n = NORMAL_K_VAL;
    int64_t e = 4;
    int64_t bs = 24;
    int64_t bsdp = 8;
    int64_t quantGroupSize = 256;

    TensorDesc x1_desc = TensorDesc({m, k}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc =
        TensorDesc({e, k, n / 8}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {e, n / 32, k / 16, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({e + 1, k / quantGroupSize, n}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc perTokenScale_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc groupList_desc = TensorDesc({e}, ACL_INT64, ACL_FORMAT_ND).ValueRange(bs, bs);
    TensorDesc bias_desc = TensorDesc({e, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc shared_input_desc = TensorDesc({bsdp, n}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc logits_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc row_index_desc = TensorDesc({m}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({bs, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ut = OP_API_UT(aclnnGroupedMatmulFinalizeRouting,
                        INPUT(x1_desc, x2_desc, scale_desc, bias_desc, perTokenScale_desc, groupList_desc,
                              shared_input_desc, logits_desc, row_index_desc, 0, 1.0, 0, false, false, 1),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_GroupedMatmulFinalizeRouting_test, ascend910B2_test_null_ptr_case)
{
    int64_t m = 192;
    int64_t k = NORMAL_K_VAL;
    int64_t n = NORMAL_N_VAL;
    int64_t e = 4;
    int64_t bs = 24;
    int64_t bsdp = 8;
    int64_t quantGroupSize = 256;

    TensorDesc x2_desc =
        TensorDesc({e, k, n / 8}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {e, n / 32, k / 16, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({e, k / quantGroupSize, n}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc perTokenScale_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc groupList_desc = TensorDesc({e}, ACL_INT64, ACL_FORMAT_ND).ValueRange(bs, bs);
    TensorDesc bias_desc = TensorDesc({e, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc shared_input_desc = TensorDesc({bsdp, n}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc logits_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc row_index_desc = TensorDesc({m}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({bs, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ut = OP_API_UT(aclnnGroupedMatmulFinalizeRouting,
                        INPUT(nullptr, x2_desc, scale_desc, bias_desc, perTokenScale_desc, groupList_desc,
                              shared_input_desc, logits_desc, row_index_desc, 0, 1.0, 0, false, false, 1),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_GroupedMatmulFinalizeRouting_test, ascend910B2_test_transpose_true_not_support_case)
{
    int64_t m = 192;
    int64_t k = NORMAL_K_VAL;
    int64_t n = NORMAL_N_VAL;
    int64_t e = 4;
    int64_t bs = 24;
    int64_t bsdp = 8;
    int64_t quantGroupSize = 256;

    TensorDesc x1_desc = TensorDesc({m, k}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc =
        TensorDesc({e, k, n / 8}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {e, n / 32, k / 16, 16, 32}).ValueRange(-1, 1);
    TensorDesc scale_desc = TensorDesc({e, k / quantGroupSize, n}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc perTokenScale_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 3);
    TensorDesc groupList_desc = TensorDesc({e}, ACL_INT64, ACL_FORMAT_ND).ValueRange(bs, bs);
    TensorDesc bias_desc = TensorDesc({e, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc shared_input_desc = TensorDesc({bsdp, n}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc logits_desc = TensorDesc({m}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc row_index_desc = TensorDesc({m}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({bs, n}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ut = OP_API_UT(aclnnGroupedMatmulFinalizeRouting,
                        INPUT(x1_desc, x2_desc, scale_desc, bias_desc, perTokenScale_desc, groupList_desc,
                              shared_input_desc, logits_desc, row_index_desc, 0, 1.0, 0, true, false, 1),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

namespace {

class ScopedPlatformSoc {
public:
    explicit ScopedPlatformSoc(op::SocVersion target)
        : previousSoc_(op::GetCurrentPlatformInfo().GetSocVersion()),
          previousArch_(op::GetCurrentPlatformInfo().GetCurNpuArch())
    {
        op::SetPlatformSocVersion(target);
    }

    ~ScopedPlatformSoc()
    {
        op::SetPlatformSocVersion(previousSoc_);
        if (op::GetCurrentPlatformInfo().GetCurNpuArch() != previousArch_) {
            op::SetPlatformNpuArch(previousArch_);
        }
    }

    ScopedPlatformSoc(const ScopedPlatformSoc&) = delete;
    ScopedPlatformSoc& operator=(const ScopedPlatformSoc&) = delete;

private:
    op::SocVersion previousSoc_;
    NpuArch previousArch_;
};

using TensorPtr = std::unique_ptr<aclTensor, void (*)(aclTensor*)>;

TensorPtr MakeTensor(const std::vector<int64_t>& shape, aclDataType dtype, aclFormat format = ACL_FORMAT_ND,
                     const std::vector<int64_t>& storage = {})
{
    return TensorDesc(shape, dtype, format, {}, 0, storage).ToAclType();
}

TensorPtr NullTensor()
{
    return TensorPtr(nullptr, static_cast<void (*)(aclTensor*)>(Release));
}

struct CheckerParams {
    CheckerParams()
        : x1(NullTensor()),
          x2(NullTensor()),
          scale(NullTensor()),
          bias(NullTensor()),
          pertoken(NullTensor()),
          groupList(NullTensor()),
          shareInput(NullTensor()),
          logit(NullTensor()),
          rowIndex(NullTensor()),
          out(NullTensor())
    {}
    TensorPtr x1;
    TensorPtr x2;
    TensorPtr scale;
    TensorPtr bias;
    TensorPtr pertoken;
    TensorPtr groupList;
    TensorPtr shareInput;
    TensorPtr logit;
    TensorPtr rowIndex;
    TensorPtr out;
    GmmFinalizeRouting::GroupedMatmulParams params;

    void Bind()
    {
        params.x1 = x1.get();
        params.x2 = x2.get();
        params.scale = scale.get();
        params.bias = bias.get();
        params.pertokenScaleOptional = pertoken.get();
        params.groupList = groupList.get();
        params.shareInput = shareInput.get();
        params.logit = logit.get();
        params.rowIndex = rowIndex.get();
        params.out = out.get();
    }
};

CheckerParams BuildMx950Baseline(bool withBias = true, bool withShared = false)
{
    CheckerParams c;
    c.x1 = MakeTensor({192, 2048}, ACL_FLOAT8_E5M2);
    c.x2 = MakeTensor({4, 2048, 7168}, ACL_FLOAT8_E5M2);
    c.scale = MakeTensor({4, 32, 7168, 2}, ACL_FLOAT8_E8M0);
    c.bias = withBias ? MakeTensor({4, 7168}, ACL_BF16) : NullTensor();
    c.pertoken = MakeTensor({192, 32, 2}, ACL_FLOAT8_E8M0);
    c.groupList = MakeTensor({4}, ACL_INT64);
    c.shareInput = withShared ? MakeTensor({8, 7168}, ACL_BF16) : NullTensor();
    c.logit = MakeTensor({192}, ACL_FLOAT);
    c.rowIndex = MakeTensor({192}, ACL_INT64);
    c.out = MakeTensor({24, 7168}, ACL_FLOAT);
    c.params.groupListType = 1;
    c.params.dtype = 0;
    c.params.shareInputOffset = 0;
    c.params.shareInputWeight = 1.0F;
    c.params.transposeX1 = false;
    c.params.transposeX2 = false;
    c.Bind();
    return c;
}

CheckerParams BuildWeightQuantBaseline(bool withBias = true, bool withShared = false)
{
    CheckerParams c;
    c.x1 = MakeTensor({192, 2048}, ACL_FLOAT8_E4M3FN);
    c.x2 = MakeTensor({4, 7168, 2048}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32, {4, 64, 448, 16, 32});
    c.scale = MakeTensor({4, 7168, 32, 2}, ACL_FLOAT8_E8M0);
    c.bias = withBias ? MakeTensor({4, 7168}, ACL_BF16) : NullTensor();
    c.pertoken = MakeTensor({192, 32, 2}, ACL_FLOAT8_E8M0);
    c.groupList = MakeTensor({4}, ACL_INT64);
    c.shareInput = withShared ? MakeTensor({8, 7168}, ACL_BF16) : NullTensor();
    c.logit = MakeTensor({192}, ACL_FLOAT);
    c.rowIndex = MakeTensor({192}, ACL_INT64);
    c.out = MakeTensor({24, 7168}, ACL_FLOAT);
    c.params.groupListType = 1;
    c.params.dtype = 0;
    c.params.shareInputOffset = 0;
    c.params.shareInputWeight = 1.0F;
    c.params.transposeX1 = false;
    c.params.transposeX2 = true;
    c.Bind();
    return c;
}

aclnnStatus Run950(CheckerParams& c)
{
    ScopedPlatformSoc socGuard(op::SocVersion::ASCEND950);
    c.Bind();
    GmmFinalizeRouting::AclnnGroupedMatmulFinalizeRoutingDAV3510Checker checker(
        "aclnnGroupedMatmulFinalizeRoutingV3GetWorkspaceSize");
    return checker.CheckParams(c.params);
}

aclnnStatus RunWeightQuant(CheckerParams& c)
{
    ScopedPlatformSoc socGuard(op::SocVersion::ASCEND950);
    c.Bind();
    GmmFinalizeRouting::GroupedMatmulFinalizeRoutingWeightQuant950Checker checker(
        "aclnnGroupedMatmulFinalizeRoutingWeightNzV2GetWorkspaceSize");
    return checker.CheckParams(c.params);
}

TEST(GmmfrCheckerExtra, Mx950BaselineAndDtypeCases)
{
    auto base = BuildMx950Baseline();
    EXPECT_EQ(Run950(base), ACLNN_SUCCESS);

    auto dtype1 = BuildMx950Baseline();
    dtype1.params.dtype = 1;
    EXPECT_EQ(Run950(dtype1), ACLNN_ERR_PARAM_INVALID);

    auto bf16Valid = BuildMx950Baseline(false, false);
    bf16Valid.x1 = MakeTensor({192, 2048}, ACL_FLOAT8_E4M3FN);
    bf16Valid.x2 = MakeTensor({4, 2048, 7168}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ);
    bf16Valid.rowIndex = MakeTensor({192}, ACL_INT32);
    bf16Valid.logit = MakeTensor({192}, ACL_BF16);
    bf16Valid.out = MakeTensor({24, 7168}, ACL_BF16);
    bf16Valid.params.dtype = 2;
    bf16Valid.Bind();
    EXPECT_EQ(Run950(bf16Valid), ACLNN_SUCCESS);

    auto bf16DtypeMismatch = BuildMx950Baseline(false, false);
    bf16DtypeMismatch.x1 = MakeTensor({192, 2048}, ACL_FLOAT8_E4M3FN);
    bf16DtypeMismatch.x2 = MakeTensor({4, 2048, 7168}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ);
    bf16DtypeMismatch.rowIndex = MakeTensor({192}, ACL_INT32);
    bf16DtypeMismatch.logit = MakeTensor({192}, ACL_BF16);
    bf16DtypeMismatch.params.dtype = 0;
    bf16DtypeMismatch.Bind();
    EXPECT_EQ(Run950(bf16DtypeMismatch), ACLNN_ERR_PARAM_INVALID);

    auto bf16WithBias = BuildMx950Baseline(true, false);
    bf16WithBias.x1 = MakeTensor({192, 2048}, ACL_FLOAT8_E4M3FN);
    bf16WithBias.x2 = MakeTensor({4, 2048, 7168}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ);
    bf16WithBias.rowIndex = MakeTensor({192}, ACL_INT32);
    bf16WithBias.logit = MakeTensor({192}, ACL_BF16);
    bf16WithBias.out = MakeTensor({24, 7168}, ACL_BF16);
    bf16WithBias.params.dtype = 2;
    bf16WithBias.Bind();
    EXPECT_EQ(Run950(bf16WithBias), ACLNN_ERR_PARAM_INVALID);

    auto bf16OutMismatch = BuildMx950Baseline(false, false);
    bf16OutMismatch.x1 = MakeTensor({192, 2048}, ACL_FLOAT8_E4M3FN);
    bf16OutMismatch.x2 = MakeTensor({4, 2048, 7168}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ);
    bf16OutMismatch.rowIndex = MakeTensor({192}, ACL_INT32);
    bf16OutMismatch.logit = MakeTensor({192}, ACL_BF16);
    bf16OutMismatch.params.dtype = 2;
    bf16OutMismatch.Bind();
    EXPECT_EQ(Run950(bf16OutMismatch), ACLNN_ERR_PARAM_INVALID);
}

TEST(GmmfrCheckerExtra, Mx950FormatCases)
{
    {
        auto c = BuildMx950Baseline();
        c.x1 = MakeTensor({192, 2048}, ACL_FLOAT8_E5M2, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(Run950(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildMx950Baseline();
        c.pertoken = MakeTensor({192, 32, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(Run950(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildMx950Baseline();
        c.scale = MakeTensor({4, 32, 7168, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(Run950(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildMx950Baseline();
        c.groupList = MakeTensor({4}, ACL_INT64, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(Run950(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildMx950Baseline();
        c.logit = MakeTensor({192}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(Run950(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildMx950Baseline();
        c.rowIndex = MakeTensor({192}, ACL_INT64, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(Run950(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildMx950Baseline();
        c.out = MakeTensor({24, 7168}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(Run950(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildMx950Baseline();
        c.bias = MakeTensor({4, 7168}, ACL_BF16, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(Run950(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildMx950Baseline(true, true);
        c.shareInput = MakeTensor({8, 7168}, ACL_BF16, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(Run950(c), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST(GmmfrCheckerExtra, WeightQuantBaselineAndTransposeCases)
{
    auto base = BuildWeightQuantBaseline();
    EXPECT_EQ(RunWeightQuant(base), ACLNN_SUCCESS);

    auto transposeX1 = BuildWeightQuantBaseline();
    transposeX1.params.transposeX1 = true;
    EXPECT_EQ(RunWeightQuant(transposeX1), ACLNN_ERR_PARAM_INVALID);

    auto groupListMismatch = BuildWeightQuantBaseline();
    groupListMismatch.groupList = MakeTensor({5}, ACL_INT64);
    EXPECT_EQ(RunWeightQuant(groupListMismatch), ACLNN_ERR_PARAM_INVALID);

    auto zeroK = BuildWeightQuantBaseline();
    zeroK.x1 = MakeTensor({192, 0}, ACL_FLOAT8_E4M3FN);
    zeroK.x2 = MakeTensor({4, 7168, 0}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32, {4, 0, 448, 16, 32});
    zeroK.scale = MakeTensor({4, 7168, 0, 2}, ACL_FLOAT8_E8M0);
    zeroK.pertoken = MakeTensor({192, 0, 2}, ACL_FLOAT8_E8M0);
    EXPECT_EQ(RunWeightQuant(zeroK), ACLNN_ERR_PARAM_INVALID);
}

TEST(GmmfrCheckerExtra, WeightQuantDimCases)
{
    {
        auto c = BuildWeightQuantBaseline();
        c.logit = MakeTensor({192, 1}, ACL_FLOAT);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildWeightQuantBaseline();
        c.rowIndex = MakeTensor({192, 1}, ACL_INT64);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildWeightQuantBaseline();
        c.bias = MakeTensor({4, 7168, 1}, ACL_BF16);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildWeightQuantBaseline(true, true);
        c.shareInput = MakeTensor({8, 7168, 1}, ACL_BF16);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST(GmmfrCheckerExtra, WeightQuantFormatCases)
{
    {
        auto c = BuildWeightQuantBaseline();
        c.x1 = MakeTensor({192, 2048}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildWeightQuantBaseline();
        c.x2 = MakeTensor({4, 7168, 2048}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {4, 64, 448, 16, 32});
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildWeightQuantBaseline();
        c.pertoken = MakeTensor({192, 32, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildWeightQuantBaseline();
        c.scale = MakeTensor({4, 7168, 32, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildWeightQuantBaseline();
        c.groupList = MakeTensor({4}, ACL_INT64, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildWeightQuantBaseline();
        c.logit = MakeTensor({192}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildWeightQuantBaseline();
        c.rowIndex = MakeTensor({192}, ACL_INT64, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildWeightQuantBaseline();
        c.out = MakeTensor({24, 7168}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildWeightQuantBaseline();
        c.bias = MakeTensor({4, 7168}, ACL_BF16, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto c = BuildWeightQuantBaseline(true, true);
        c.shareInput = MakeTensor({8, 7168}, ACL_BF16, ACL_FORMAT_FRACTAL_NZ);
        EXPECT_EQ(RunWeightQuant(c), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST(GmmfrCheckerExtra, Phase2NullExecutorPaths)
{
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRouting(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingV2(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingV3(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingWeightNz(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingWeightNzV2(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

TEST(GmmfrCheckerExtra, Mx950ShapePertokenAndBf16WeightFormatCases)
{
    {
        auto kMismatch = BuildMx950Baseline();
        kMismatch.x2 = MakeTensor({4, 4096, 7168}, ACL_FLOAT8_E5M2);
        EXPECT_EQ(Run950(kMismatch), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto requiredShape = BuildMx950Baseline();
        requiredShape.logit = MakeTensor({191}, ACL_FLOAT);
        EXPECT_EQ(Run950(requiredShape), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto mxfp4 = BuildMx950Baseline();
        mxfp4.x1 = MakeTensor({192, 2048}, ACL_FLOAT4_E2M1);
        mxfp4.x2 = MakeTensor({4, 2048, 7168}, ACL_FLOAT4_E2M1);
        EXPECT_EQ(Run950(mxfp4), ACLNN_SUCCESS);
    }
    {
        auto pertoken = BuildMx950Baseline();
        pertoken.x1 = MakeTensor({192, 2048}, ACL_INT8);
        pertoken.x2 = MakeTensor({4, 2048, 7168}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ);
        pertoken.scale = MakeTensor({4, 1, 7168}, ACL_FLOAT);
        pertoken.pertoken = MakeTensor({192}, ACL_FLOAT);
        EXPECT_EQ(Run950(pertoken), ACLNN_SUCCESS);
    }
    {
        auto pertokenBf16 = BuildMx950Baseline();
        pertokenBf16.x1 = MakeTensor({192, 2048}, ACL_INT8);
        pertokenBf16.x2 = MakeTensor({4, 2048, 7168}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ);
        pertokenBf16.scale = MakeTensor({4, 1, 7168}, ACL_FLOAT);
        pertokenBf16.pertoken = MakeTensor({192}, ACL_FLOAT);
        pertokenBf16.params.dtype = 2;
        EXPECT_EQ(Run950(pertokenBf16), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto bf16NdWeight = BuildMx950Baseline(false, false);
        bf16NdWeight.x1 = MakeTensor({192, 2048}, ACL_FLOAT8_E4M3FN);
        bf16NdWeight.x2 = MakeTensor({4, 2048, 7168}, ACL_FLOAT8_E4M3FN);
        bf16NdWeight.rowIndex = MakeTensor({192}, ACL_INT32);
        bf16NdWeight.logit = MakeTensor({192}, ACL_BF16);
        bf16NdWeight.out = MakeTensor({24, 7168}, ACL_BF16);
        bf16NdWeight.params.dtype = 2;
        EXPECT_EQ(Run950(bf16NdWeight), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST(GmmfrCheckerExtra, ApiInvalidDtypeAndNullScenePaths)
{
    ScopedPlatformSoc socGuard(op::SocVersion::ASCEND950);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto out = MakeTensor({24, 7168}, ACL_FLOAT);
    auto x1 = MakeTensor({192, 2048}, ACL_INT8);
    auto x2 = MakeTensor({4, 2048, 7168}, ACL_INT32);
    auto x1Bf16 = MakeTensor({192, 2048}, ACL_BF16);
    auto x2Bf16 = MakeTensor({4, 2048, 7168}, ACL_BF16);
    auto scale = MakeTensor({4, 1, 7168}, ACL_FLOAT);
    auto bias = MakeTensor({4, 7168}, ACL_BF16);
    auto pertoken = MakeTensor({192}, ACL_FLOAT);
    auto groupList = MakeTensor({4}, ACL_INT64);
    auto logit = MakeTensor({192}, ACL_FLOAT);
    auto rowIndex = MakeTensor({192}, ACL_INT64);

    // WeightNzV2 null-input checks after the out pointer check.
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingWeightNzV2GetWorkspaceSize(
                  nullptr, x2.get(), scale.get(), nullptr, nullptr, nullptr, nullptr, pertoken.get(), groupList.get(),
                  nullptr, logit.get(), rowIndex.get(), 0, 1.0F, 0, false, false, 1, nullptr, out.get(), &workspaceSize,
                  &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingWeightNzV2GetWorkspaceSize(
                  x1.get(), nullptr, scale.get(), nullptr, nullptr, nullptr, nullptr, pertoken.get(), groupList.get(),
                  nullptr, logit.get(), rowIndex.get(), 0, 1.0F, 0, false, false, 1, nullptr, out.get(), &workspaceSize,
                  &executor),
              ACLNN_ERR_PARAM_NULLPTR);

    // WeightNd invalid dtype / rank / transpose paths.
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingGetWorkspaceSize(
                  x1.get(), x2.get(), scale.get(), bias.get(), pertoken.get(), groupList.get(), nullptr, logit.get(),
                  rowIndex.get(), 2, 1.0F, 0, false, false, 1, out.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
    auto x2Rank1 = MakeTensor({1}, ACL_INT32);
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingGetWorkspaceSize(
                  x1.get(), x2Rank1.get(), scale.get(), bias.get(), pertoken.get(), groupList.get(), nullptr,
                  logit.get(), rowIndex.get(), 0, 1.0F, 0, false, false, 1, out.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);

    // V3 distinguishes missing required inputs from a non-null antiquantOffsetOptional.
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingV3GetWorkspaceSize(
                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                  nullptr, 0, 1.0F, 0, false, false, 1, nullptr, out.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingV3GetWorkspaceSize(
                  x1.get(), x2.get(), scale.get(), bias.get(), nullptr, nullptr, out.get(), pertoken.get(),
                  groupList.get(), nullptr, logit.get(), rowIndex.get(), 0, 1.0F, 0, false, false, 1, nullptr,
                  out.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);

    // WeightNzV2 dtype branch on Ascend960DT (DAV_9202).
    {
        ScopedPlatformSoc dtGuard(op::SocVersion::ASCEND960DT);
        EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingWeightNzV2GetWorkspaceSize(
                      x1Bf16.get(), x2Bf16.get(), scale.get(), nullptr, nullptr, nullptr, nullptr, pertoken.get(),
                      groupList.get(), nullptr, logit.get(), rowIndex.get(), 2, 1.0F, 0, false, false, 1, nullptr,
                      out.get(), &workspaceSize, &executor),
                  ACLNN_ERR_PARAM_INVALID);
    }
    if (executor != nullptr) {
        (void)aclDestroyAclOpExecutor(executor);
    }
}

TEST(GmmfrCheckerExtra, WeightNzV2NullInputs)
{
    ScopedPlatformSoc socGuard(op::SocVersion::ASCEND950);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingWeightNzV2GetWorkspaceSize(
                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                  nullptr, 0, 1.0F, 0, false, false, 1, nullptr, nullptr, &workspaceSize, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    auto x = MakeTensor({192, 2048}, ACL_FLOAT8_E4M3FN);
    ASSERT_NE(x.get(), nullptr);
    EXPECT_EQ(aclnnGroupedMatmulFinalizeRoutingWeightNzV2GetWorkspaceSize(
                  x.get(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                  nullptr, 0, 1.0F, 0, false, false, 1, nullptr, nullptr, &workspaceSize, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    if (executor != nullptr) {
        (void)aclDestroyAclOpExecutor(executor);
    }
}

} // namespace
