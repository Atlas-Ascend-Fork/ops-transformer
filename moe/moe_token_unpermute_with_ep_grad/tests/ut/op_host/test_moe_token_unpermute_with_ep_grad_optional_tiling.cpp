/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>
#include "../../../op_host/moe_token_unpermute_with_ep_grad_tiling.h"
#include "tiling_context_faker.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"

TEST(MoeTokenUnpermuteWithEpGradOptionalTiling, MissingOptionalTokenDtypeDoesNotAffectTiling)
{
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    std::map<std::string, std::string> socInfos = {{"ai_core_cnt", "64"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "262144"}, {"l1_size", "524288"}};
    std::map<std::string, std::string> versions = {{"NpuArch", "3510"}, {"Short_SoC_version", "Ascend950"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("version", versions);

    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    auto impl = registry->GetOpImpl("MoeTokenUnpermuteWithEpGrad");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);

    const gert::StorageFormat format(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    for (const auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        const int64_t topK = dtype == ge::DT_FLOAT ? 2 : 4;
        gert::Tensor grad({{4, 16}, {4, 16}}, format, gert::TensorPlacement::kOnHost, dtype, nullptr);
        gert::Tensor indices({{4 * topK}, {4 * topK}}, format, gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr);
        gert::Tensor optionalTokens({{4 * topK, 16}, {4 * topK, 16}}, format, gert::TensorPlacement::kOnHost, dtype,
                                    nullptr);
        gert::Tensor optionalProbs({{4, topK}, {4, topK}}, format, gert::TensorPlacement::kOnHost, dtype, nullptr);
        gert::Tensor tokensGrad({{4 * topK, 16}, {4 * topK, 16}}, format, gert::TensorPlacement::kOnHost, dtype,
                                nullptr);
        gert::Tensor probsGrad({{4, topK}, {4, topK}}, format, gert::TensorPlacement::kOnHost, dtype, nullptr);
        std::vector<uint8_t> expectedTiling;
        for (const auto optionalDtype : {ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::DT_FLOAT}) {
            SCOPED_TRACE(::testing::Message() << "dtype=" << dtype << ", optional dtype=" << optionalDtype);
            auto tilingData = gert::TilingData::CreateCap(4096);
            auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
            auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
            int compileInfo = 0;
            auto holder = gert::TilingContextFaker()
                              .SetOpType("MoeTokenUnpermuteWithEpGrad")
                              .IrInstanceNum({1, 1, 1, 1}, {1, 1})
                              .InputTensors({&grad, &indices, &optionalTokens, &optionalProbs})
                              .OutputTensors({&tokensGrad, &probsGrad})
                              .Attr("padded_mode", false)
                              .Attr("restore_shape", std::vector<int64_t>{1, 1})
                              .Attr("range", std::vector<int64_t>{-1, -1})
                              .Attr("topk_num", topK)
                              .CompileInfo(&compileInfo)
                              .PlatformInfo(&platformInfo)
                              .TilingData(tilingData.get())
                              .Workspace(workspace)
                              .Build();
            auto context = holder.GetContext();
            ASSERT_NE(context, nullptr);
            // Retain descriptors, as ACLNN does, but mark both optional inputs absent.
            auto nodeInfo = context->GetComputeNodeInfo();
            nodeInfo->MutableInputInstanceInfo(2)->SetInstantiationNum(0);
            nodeInfo->MutableInputInstanceInfo(3)->SetInstantiationNum(0);
            nodeInfo->MutableInputTdInfo(2)->SetDataType(optionalDtype);
            nodeInfo->MutableInputTdInfo(3)->SetDataType(ge::DT_UNDEFINED);
            ASSERT_EQ(context->GetOptionalInputTensor(2), nullptr);
            ASSERT_EQ(context->GetOptionalInputTensor(3), nullptr);
            ASSERT_EQ(context->GetOptionalInputDesc(2), nullptr);
            ASSERT_EQ(impl->tiling(context), ge::GRAPH_SUCCESS);
            EXPECT_EQ(context->GetTilingKey(), 0);
            auto data = static_cast<const uint8_t*>(context->GetRawTilingData()->GetData());
            std::vector<uint8_t> actualTiling(data, data + context->GetRawTilingData()->GetDataSize());
            if (expectedTiling.empty()) {
                expectedTiling = actualTiling;
            } else {
                EXPECT_EQ(actualTiling, expectedTiling);
            }
        }
    }
}
