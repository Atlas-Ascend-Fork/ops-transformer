/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <limits>
#include <vector>
#include "gtest/gtest.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include "log.h"
#include "../../../op_kernel_aicpu/sparse_flash_mla_softmax_l1_norm_metadata_aicpu.h"
#include "../../../../sparse_flash_mla_softmax_l1_norm/op_kernel/sparse_flash_mla_softmax_l1_norm_metadata.h"

namespace aicpu {
namespace {

class SeqUsedQueryTest : public testing::Test {
protected:
    void CheckLengths(std::vector<int32_t> lengths, uint32_t expectedStatus)
    {
        const auto batchSize = static_cast<int64_t>(lengths.size());
        auto node = CpuKernelUtils::CreateNodeDef();
        const std::string opName = "SparseFlashMlaSoftmaxL1NormMetadata";
        NodeDefBuilder(node.get(), opName, opName)
            .Input({"cu_seqlens_q", DT_INT32, {0}, nullptr})
            .Input({"cu_seqlens_k", DT_INT32, {0}, nullptr})
            .Input({"seqused_q", DT_INT32, {batchSize}, lengths.data()})
            .Input({"seqused_k", DT_INT32, {0}, nullptr})
            .Input({"cmp_residual_k", DT_INT32, {0}, nullptr})
            .Input({"topk_length", DT_INT32, {0}, nullptr})
            .Output({"metadata", DT_INT32, {optiling::SMLA_METADATA_SIZE}, metadata.data()})
            .Attr("batch_size", batchSize)
            .Attr("num_heads_q", 128)
            .Attr("num_heads_k", 1)
            .Attr("head_dim", 512)
            .Attr("soc_version", std::string("Ascend950"));
        CpuKernelContext ctx(HOST);
        ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
        SparseFlashMlaSoftmaxL1NormMetadataCpuKernel kernel;
        EXPECT_EQ(kernel.Compute(ctx), expectedStatus);
    }

    std::array<int32_t, optiling::SMLA_METADATA_SIZE> metadata{};
};

TEST_F(SeqUsedQueryTest, RejectsNegativeBatchLengths)
{
    CheckLengths({-1, 2}, KERNEL_STATUS_PARAM_INVALID);
    CheckLengths({2, -2}, KERNEL_STATUS_PARAM_INVALID);
    CheckLengths({std::numeric_limits<int32_t>::min()}, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(SeqUsedQueryTest, SumsNonnegativeBatchLengths)
{
    CheckLengths({2, 0, 3}, KERNEL_STATUS_OK);
    EXPECT_EQ(metadata[0], 5);
    CheckLengths({0, 0}, KERNEL_STATUS_OK);
    EXPECT_EQ(metadata[0], 0);
}

} // namespace
} // namespace aicpu
