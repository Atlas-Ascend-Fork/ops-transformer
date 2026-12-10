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
#include "../../../op_api/aclnn_kda_input_proj.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "opdev/common_types.h"

using namespace std;
using namespace op;

namespace {
constexpr int64_t kT = 8;
constexpr int64_t kHidden = 256;
constexpr int64_t kQkv = 128;
constexpr int64_t kBeta = 16;
constexpr int64_t kGate = 64;
constexpr int64_t kG = 64;
constexpr int64_t kMxBlock = 64;
// MX scale 末维高低位打包数，对应算子 op_host 的 WEIGHT_QKV_SCALE_PACK_NUM
constexpr int64_t kScalePackNum = 2;
constexpr int64_t kScaleGenMin = 0; // e8m0 scale 占位数据生成范围下限
constexpr int64_t kScaleGenMax = 2; // e8m0 scale 占位数据生成范围上限（执行器会重新生成真实 scale）
constexpr int64_t kUnitStride = 1; // 列主序单位 stride（转置权重 view stride[-2]）

TensorDesc ContiguousWeight(int64_t kSize, int64_t nSize, aclDataType dtype)
{
    return TensorDesc({kSize, nSize}, dtype, ACL_FORMAT_ND).ValueRange(-1, 1);
}

// 存储 [N, K]，公开 view [K, N] 且 stride[-2]==1、stride[-1]==K → trans=true
TensorDesc TransposedWeight(int64_t kSize, int64_t nSize, aclDataType dtype)
{
    return TensorDesc({kSize, nSize}, dtype, ACL_FORMAT_ND, {1, kSize}, 0, {nSize, kSize}).ValueRange(-1, 1);
}

TensorDesc ScaleKn(int64_t kSize, int64_t nSize)
{
    const int64_t mxK = kSize / kMxBlock;
    return TensorDesc({mxK, nSize, kScalePackNum}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND)
        .ValueRange(kScaleGenMin, kScaleGenMax);
}

// 与 ScaleKn 对称的 NK 排布 scale：[N, ceil(K/kMxBlock), kScalePackNum]
TensorDesc ScaleNk(int64_t kSize, int64_t nSize)
{
    const int64_t mxK = (kSize + kMxBlock - 1) / kMxBlock;
    return TensorDesc({nSize, mxK, kScalePackNum}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND)
        .ValueRange(kScaleGenMin, kScaleGenMax);
}

struct CaseTensors {
    TensorDesc x;
    TensorDesc wQkv;
    TensorDesc wBeta;
    TensorDesc wGate;
    TensorDesc wG;
    TensorDesc scale;
    TensorDesc qkv;
    TensorDesc beta;
    TensorDesc gate;
    TensorDesc gOut;
};

CaseTensors MakeContiguousCase()
{
    CaseTensors c;
    c.x = TensorDesc({kT, kHidden}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    c.wQkv = ContiguousWeight(kHidden, kQkv, ACL_FLOAT8_E4M3FN);
    c.wBeta = ContiguousWeight(kHidden, kBeta, ACL_BF16);
    c.wGate = ContiguousWeight(kHidden, kGate, ACL_BF16);
    c.wG = ContiguousWeight(kHidden, kG, ACL_BF16);
    c.scale = ScaleKn(kHidden, kQkv);
    c.qkv = TensorDesc({kT, kQkv}, ACL_BF16, ACL_FORMAT_ND);
    c.beta = TensorDesc({kT, kBeta}, ACL_FLOAT, ACL_FORMAT_ND);
    c.gate = TensorDesc({kT, kGate}, ACL_BF16, ACL_FORMAT_ND);
    c.gOut = TensorDesc({kT, kG}, ACL_BF16, ACL_FORMAT_ND);
    return c;
}

CaseTensors MakeTransposedCase()
{
    CaseTensors c = MakeContiguousCase();
    c.wQkv = TransposedWeight(kHidden, kQkv, ACL_FLOAT8_E4M3FN);
    c.wBeta = TransposedWeight(kHidden, kBeta, ACL_BF16);
    c.wGate = TransposedWeight(kHidden, kGate, ACL_BF16);
    c.wG = TransposedWeight(kHidden, kG, ACL_BF16);
    // 转置权重 trans=true，scale 须为 NK 排布 [N_qkv, ceil(K/64), 2]；
    // 沿用连续权重的 KN [ceil(K/64), N_qkv, 2] 会触发 tiling 561002（issue #9271 评审）。
    c.scale = ScaleNk(kHidden, kQkv);
    return c;
}

aclnnStatus RunCase(const CaseTensors& c)
{
    auto ut = OP_API_UT(aclnnKdaInputProj, INPUT(c.x, c.wQkv, c.wBeta, c.wGate, c.wG, c.scale),
                        OUTPUT(c.qkv, c.beta, c.gate, c.gOut));
    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

// CheckInputParams 通过后进入 nnopbase Inner。L2 失败固定走 ACLNN_ERR_PARAM_INVALID(161002)。
// Inner 在 UT 桩/流水线上可能返回 SUCCESS、PARAM_NULLPTR、RUNTIME_ERROR 等，不作为 L2 失败。
void ExpectL2Accepted(aclnnStatus ret)
{
    EXPECT_NE(ret, ACLNN_ERR_PARAM_INVALID) << "L2 rejected a valid case, ret=" << ret;
}
} // namespace

class aclnnKdaInputProj_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
        cout << "aclnnKdaInputProj_test SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        cout << "aclnnKdaInputProj_test TearDown" << endl;
    }
};

TEST_F(aclnnKdaInputProj_test, get_workspace_contiguous_kn)
{
    ExpectL2Accepted(RunCase(MakeContiguousCase()));
}

TEST_F(aclnnKdaInputProj_test, get_workspace_transposed_nk_storage)
{
    ExpectL2Accepted(RunCase(MakeTransposedCase()));
}

TEST_F(aclnnKdaInputProj_test, mixed_trans_qkv_only)
{
    auto c = MakeContiguousCase();
    c.wQkv = TransposedWeight(kHidden, kQkv, ACL_FLOAT8_E4M3FN);
    ExpectL2Accepted(RunCase(c));
}

TEST_F(aclnnKdaInputProj_test, null_x)
{
    auto c = MakeContiguousCase();
    auto ut = OP_API_UT(aclnnKdaInputProj, INPUT(nullptr, c.wQkv, c.wBeta, c.wGate, c.wG, c.scale),
                        OUTPUT(c.qkv, c.beta, c.gate, c.gOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnnKdaInputProj_test, null_weight_qkv)
{
    auto c = MakeContiguousCase();
    auto ut = OP_API_UT(aclnnKdaInputProj, INPUT(c.x, nullptr, c.wBeta, c.wGate, c.wG, c.scale),
                        OUTPUT(c.qkv, c.beta, c.gate, c.gOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnnKdaInputProj_test, null_weight_beta)
{
    auto c = MakeContiguousCase();
    auto ut = OP_API_UT(aclnnKdaInputProj, INPUT(c.x, c.wQkv, nullptr, c.wGate, c.wG, c.scale),
                        OUTPUT(c.qkv, c.beta, c.gate, c.gOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnnKdaInputProj_test, null_weight_gate)
{
    auto c = MakeContiguousCase();
    auto ut = OP_API_UT(aclnnKdaInputProj, INPUT(c.x, c.wQkv, c.wBeta, nullptr, c.wG, c.scale),
                        OUTPUT(c.qkv, c.beta, c.gate, c.gOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnnKdaInputProj_test, null_weight_g)
{
    auto c = MakeContiguousCase();
    auto ut = OP_API_UT(aclnnKdaInputProj, INPUT(c.x, c.wQkv, c.wBeta, c.wGate, nullptr, c.scale),
                        OUTPUT(c.qkv, c.beta, c.gate, c.gOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnnKdaInputProj_test, null_scale)
{
    auto c = MakeContiguousCase();
    auto ut = OP_API_UT(aclnnKdaInputProj, INPUT(c.x, c.wQkv, c.wBeta, c.wGate, c.wG, nullptr),
                        OUTPUT(c.qkv, c.beta, c.gate, c.gOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnnKdaInputProj_test, null_qkv_out)
{
    auto c = MakeContiguousCase();
    auto ut = OP_API_UT(aclnnKdaInputProj, INPUT(c.x, c.wQkv, c.wBeta, c.wGate, c.wG, c.scale),
                        OUTPUT(nullptr, c.beta, c.gate, c.gOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnnKdaInputProj_test, null_beta_out)
{
    auto c = MakeContiguousCase();
    auto ut = OP_API_UT(aclnnKdaInputProj, INPUT(c.x, c.wQkv, c.wBeta, c.wGate, c.wG, c.scale),
                        OUTPUT(c.qkv, nullptr, c.gate, c.gOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnnKdaInputProj_test, null_gate_out)
{
    auto c = MakeContiguousCase();
    auto ut = OP_API_UT(aclnnKdaInputProj, INPUT(c.x, c.wQkv, c.wBeta, c.wGate, c.wG, c.scale),
                        OUTPUT(c.qkv, c.beta, nullptr, c.gOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnnKdaInputProj_test, null_g_out)
{
    auto c = MakeContiguousCase();
    auto ut = OP_API_UT(aclnnKdaInputProj, INPUT(c.x, c.wQkv, c.wBeta, c.wGate, c.wG, c.scale),
                        OUTPUT(c.qkv, c.beta, c.gate, nullptr));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(aclnnKdaInputProj_test, dtype_x_fp16)
{
    auto c = MakeContiguousCase();
    c.x = TensorDesc({kT, kHidden}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, dtype_weight_qkv_bf16)
{
    auto c = MakeContiguousCase();
    c.wQkv = ContiguousWeight(kHidden, kQkv, ACL_BF16);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, dtype_scale_fp32)
{
    auto c = MakeContiguousCase();
    c.scale = TensorDesc({kHidden / kMxBlock, kQkv, kScalePackNum}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, dtype_beta_out_bf16)
{
    auto c = MakeContiguousCase();
    c.beta = TensorDesc({kT, kBeta}, ACL_BF16, ACL_FORMAT_ND);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, format_fractal_nz)
{
    auto c = MakeContiguousCase();
    c.x = TensorDesc({kT, kHidden}, ACL_BF16, ACL_FORMAT_FRACTAL_NZ).ValueRange(-1, 1);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, format_ncl_nd_like_pass)
{
    auto c = MakeContiguousCase();
    c.x = TensorDesc({kT, kHidden}, ACL_BF16, ACL_FORMAT_NCL).ValueRange(-1, 1);
    ExpectL2Accepted(RunCase(c));
}

TEST_F(aclnnKdaInputProj_test, x_rank3)
{
    auto c = MakeContiguousCase();
    c.x = TensorDesc({1, kT, kHidden}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, weight_k_mismatch)
{
    auto c = MakeContiguousCase();
    c.wQkv = ContiguousWeight(kHidden + 32, kQkv, ACL_FLOAT8_E4M3FN);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, qkv_out_shape_mismatch)
{
    auto c = MakeContiguousCase();
    c.qkv = TensorDesc({kT, kQkv + 1}, ACL_BF16, ACL_FORMAT_ND);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, beta_out_shape_mismatch)
{
    auto c = MakeContiguousCase();
    c.beta = TensorDesc({kT + 1, kBeta}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, dtype_weight_beta_fp32)
{
    auto c = MakeContiguousCase();
    c.wBeta = ContiguousWeight(kHidden, kBeta, ACL_FLOAT);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, dtype_weight_gate_fp16)
{
    auto c = MakeContiguousCase();
    c.wGate = ContiguousWeight(kHidden, kGate, ACL_FLOAT16);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, dtype_weight_g_fp32)
{
    auto c = MakeContiguousCase();
    c.wG = ContiguousWeight(kHidden, kG, ACL_FLOAT);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, dtype_qkv_out_fp32)
{
    auto c = MakeContiguousCase();
    c.qkv = TensorDesc({kT, kQkv}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, dtype_gate_out_fp32)
{
    auto c = MakeContiguousCase();
    c.gate = TensorDesc({kT, kGate}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, dtype_g_out_fp16)
{
    auto c = MakeContiguousCase();
    c.gOut = TensorDesc({kT, kG}, ACL_FLOAT16, ACL_FORMAT_ND);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, format_nchw_nd_like_pass)
{
    auto c = MakeContiguousCase();
    c.x = TensorDesc({kT, kHidden}, ACL_BF16, ACL_FORMAT_NCHW).ValueRange(-1, 1);
    ExpectL2Accepted(RunCase(c));
}

TEST_F(aclnnKdaInputProj_test, mixed_trans_beta_gate_g)
{
    auto c = MakeContiguousCase();
    c.wBeta = TransposedWeight(kHidden, kBeta, ACL_BF16);
    c.wGate = TransposedWeight(kHidden, kGate, ACL_BF16);
    c.wG = TransposedWeight(kHidden, kG, ACL_BF16);
    ExpectL2Accepted(RunCase(c));
}

TEST_F(aclnnKdaInputProj_test, weight_beta_k_mismatch)
{
    auto c = MakeContiguousCase();
    c.wBeta = ContiguousWeight(kHidden + 32, kBeta, ACL_BF16);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, gate_out_shape_mismatch)
{
    auto c = MakeContiguousCase();
    c.gate = TensorDesc({kT, kGate + 1}, ACL_BF16, ACL_FORMAT_ND);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(aclnnKdaInputProj_test, g_out_shape_mismatch)
{
    auto c = MakeContiguousCase();
    c.gOut = TensorDesc({kT, kG + 1}, ACL_BF16, ACL_FORMAT_ND);
    EXPECT_EQ(RunCase(c), ACLNN_ERR_PARAM_INVALID);
}

// issue #9271 回归（非方阵）：同一组转置权重句柄连续两次 GetWorkspaceSize 必须都被 L2 接受
// （scale 已用合法 NK 排布），且第一段不得改写调用方权重 view。修复前第二次返回 161002 且
// view 被交换成 [N, K]；修复后两次均通过且 view 保持公开 [K, N]。同时显式排除 tiling 561002，
// 避免 ExpectL2Accepted 仅排除 161002 时把非法 scale 的 561002 误判为通过。
TEST_F(aclnnKdaInputProj_test, transposed_weight_handle_reusable_across_calls)
{
    CaseTensors c = MakeTransposedCase();
    auto x = c.x.ToAclType();
    auto wQkv = c.wQkv.ToAclType();
    auto wBeta = c.wBeta.ToAclType();
    auto wGate = c.wGate.ToAclType();
    auto wG = c.wG.ToAclType();
    auto scale = c.scale.ToAclType();
    auto qkv = c.qkv.ToAclType();
    auto beta = c.beta.ToAclType();
    auto gate = c.gate.ToAclType();
    auto gOut = c.gOut.ToAclType();

    uint64_t ws1 = 0;
    uint64_t ws2 = 0;
    aclOpExecutor* ex1 = nullptr;
    aclOpExecutor* ex2 = nullptr;
    auto rc1 = aclnnKdaInputProjGetWorkspaceSize(x.get(), wQkv.get(), wBeta.get(), wGate.get(), wG.get(), scale.get(),
                                                 qkv.get(), beta.get(), gate.get(), gOut.get(), &ws1, &ex1);
    ExpectL2Accepted(rc1);
    EXPECT_NE(rc1, ACLNN_ERR_INNER_TILING_ERROR);
    EXPECT_EQ(wQkv->GetViewShape().GetDim(0), kHidden);
    EXPECT_EQ(wQkv->GetViewShape().GetDim(1), kQkv);

    auto rc2 = aclnnKdaInputProjGetWorkspaceSize(x.get(), wQkv.get(), wBeta.get(), wGate.get(), wG.get(), scale.get(),
                                                 qkv.get(), beta.get(), gate.get(), gOut.get(), &ws2, &ex2);
    ExpectL2Accepted(rc2);
    EXPECT_NE(rc2, ACLNN_ERR_INNER_TILING_ERROR);
    EXPECT_EQ(wQkv->GetViewShape().GetDim(0), kHidden);
    EXPECT_EQ(wQkv->GetViewShape().GetDim(1), kQkv);
    if (ex1 != nullptr) {
        delete ex1;
    }
    if (ex2 != nullptr) {
        delete ex2;
    }
}

// issue #9271 回归（方阵）：方阵交换末两维后 shape 不变，view-shape 断言无法发现改写，
// 必须直接检查 strides。修复前 strides 被改成行主序 [K, 1]；修复后保持列主序 [1, K]。
TEST_F(aclnnKdaInputProj_test, square_transposed_weight_handle_reusable_strides)
{
    CaseTensors c = MakeContiguousCase();
    c.wQkv = TransposedWeight(kHidden, kHidden, ACL_FLOAT8_E4M3FN); // 方阵 [K, K]
    c.scale = ScaleNk(kHidden, kHidden);
    c.qkv = TensorDesc({kT, kHidden}, ACL_BF16, ACL_FORMAT_ND);
    auto x = c.x.ToAclType();
    auto wQkv = c.wQkv.ToAclType();
    auto wBeta = c.wBeta.ToAclType();
    auto wGate = c.wGate.ToAclType();
    auto wG = c.wG.ToAclType();
    auto scale = c.scale.ToAclType();
    auto qkv = c.qkv.ToAclType();
    auto beta = c.beta.ToAclType();
    auto gate = c.gate.ToAclType();
    auto gOut = c.gOut.ToAclType();

    uint64_t ws1 = 0;
    uint64_t ws2 = 0;
    aclOpExecutor* ex1 = nullptr;
    aclOpExecutor* ex2 = nullptr;
    auto rc1 = aclnnKdaInputProjGetWorkspaceSize(x.get(), wQkv.get(), wBeta.get(), wGate.get(), wG.get(), scale.get(),
                                                 qkv.get(), beta.get(), gate.get(), gOut.get(), &ws1, &ex1);
    ExpectL2Accepted(rc1);
    EXPECT_NE(rc1, ACLNN_ERR_INNER_TILING_ERROR);
    EXPECT_EQ(wQkv->GetViewStrides()[0], kUnitStride);
    EXPECT_EQ(wQkv->GetViewStrides()[1], kHidden);

    auto rc2 = aclnnKdaInputProjGetWorkspaceSize(x.get(), wQkv.get(), wBeta.get(), wGate.get(), wG.get(), scale.get(),
                                                 qkv.get(), beta.get(), gate.get(), gOut.get(), &ws2, &ex2);
    ExpectL2Accepted(rc2);
    EXPECT_NE(rc2, ACLNN_ERR_INNER_TILING_ERROR);
    EXPECT_EQ(wQkv->GetViewStrides()[0], kUnitStride);
    EXPECT_EQ(wQkv->GetViewStrides()[1], kHidden);
    if (ex1 != nullptr) {
        delete ex1;
    }
    if (ex2 != nullptr) {
        delete ex2;
    }
}
