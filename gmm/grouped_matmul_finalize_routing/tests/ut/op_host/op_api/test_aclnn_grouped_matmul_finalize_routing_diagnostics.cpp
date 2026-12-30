/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define OP_LOG_LIBOPAPI_ONLY
#include "gtest/gtest.h"

#define aclnnGroupedMatmulFinalizeRoutingWeightNzGetWorkspaceSize \
    aclnnGroupedMatmulFinalizeRoutingWeightNzGetWorkspaceSizeDiagnosticTest
#define aclnnGroupedMatmulFinalizeRoutingWeightNz aclnnGroupedMatmulFinalizeRoutingWeightNzDiagnosticTest
#define aclnnGroupedMatmulFinalizeRoutingWeightNzV2GetWorkspaceSize \
    aclnnGroupedMatmulFinalizeRoutingWeightNzV2GetWorkspaceSizeDiagnosticTest
#define aclnnGroupedMatmulFinalizeRoutingWeightNzV2 aclnnGroupedMatmulFinalizeRoutingWeightNzV2DiagnosticTest
#define aclnnGroupedMatmulFinalizeRoutingGetWorkspaceSize \
    aclnnGroupedMatmulFinalizeRoutingGetWorkspaceSizeDiagnosticTest
#define aclnnGroupedMatmulFinalizeRouting aclnnGroupedMatmulFinalizeRoutingDiagnosticTest
#define aclnnGroupedMatmulFinalizeRoutingV2GetWorkspaceSize \
    aclnnGroupedMatmulFinalizeRoutingV2GetWorkspaceSizeDiagnosticTest
#define aclnnGroupedMatmulFinalizeRoutingV2 aclnnGroupedMatmulFinalizeRoutingV2DiagnosticTest
#define aclnnGroupedMatmulFinalizeRoutingV3GetWorkspaceSize \
    aclnnGroupedMatmulFinalizeRoutingV3GetWorkspaceSizeDiagnosticTest
#define aclnnGroupedMatmulFinalizeRoutingV3 aclnnGroupedMatmulFinalizeRoutingV3DiagnosticTest

#include "../../../../op_api/aclnn_grouped_matmul_finalize_routing.cpp"

#undef aclnnGroupedMatmulFinalizeRoutingWeightNzGetWorkspaceSize
#undef aclnnGroupedMatmulFinalizeRoutingWeightNz
#undef aclnnGroupedMatmulFinalizeRoutingWeightNzV2GetWorkspaceSize
#undef aclnnGroupedMatmulFinalizeRoutingWeightNzV2
#undef aclnnGroupedMatmulFinalizeRoutingGetWorkspaceSize
#undef aclnnGroupedMatmulFinalizeRouting
#undef aclnnGroupedMatmulFinalizeRoutingV2GetWorkspaceSize
#undef aclnnGroupedMatmulFinalizeRoutingV2
#undef aclnnGroupedMatmulFinalizeRoutingV3GetWorkspaceSize
#undef aclnnGroupedMatmulFinalizeRoutingV3

#include "op_api_ut_common/tensor_desc.h"

TEST(GroupedMatmulFinalizeRoutingDiagnostics, EmptyInputReportsShape)
{
    auto x = TensorDesc({0, 128}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    auto weight = TensorDesc({2, 128, 256}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    GroupedMatmulParams params{};
    params.x1 = x.get();
    params.x2 = weight.get();
    EXPECT_FALSE(CheckEmptyTensor(params));
    auto nonempty = TensorDesc({32, 128}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    params.x1 = nonempty.get();
    EXPECT_TRUE(CheckEmptyTensor(params));
}
