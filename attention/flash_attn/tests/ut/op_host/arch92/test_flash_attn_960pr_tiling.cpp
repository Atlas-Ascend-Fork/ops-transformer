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
#include "../flash_attn_param.h"
#include "../../../../op_kernel/arch92/flash_attn_template_tiling_key_arch92.h"
#include "tiling_case_executor.h"

namespace FlashAttnUT {
namespace {
using Ops::Transformer::AnyValue;
using Tensor = gert::TilingContextPara::TensorDescription;

bool RunTiling(int64_t seqQ, int64_t qkDim, int64_t vDim, ge::DataType dtype, ::TilingInfo& result,
               float dropoutP = 0.0f)
{
    const auto tensor = [dtype](int64_t seq, int64_t dim) {
        return Tensor(GetStorageShape("1 " + std::to_string(seq) + " 4 " + std::to_string(dim)), dtype, ge::FORMAT_ND);
    };
    std::vector<Tensor> inputs = {tensor(seqQ, qkDim), tensor(256, qkDim), tensor(256, vDim)};
    inputs.resize(13, TD_DEFAULT);
    inputs[10] = Tensor(GetStorageShape("1"), ge::DT_INT32, ge::FORMAT_ND); // metadata
    FlashAttnCompileInfo compileInfo{};
    const std::string socInfo = R"({"hardware_info": {
        "UB_SIZE": 393216, "L2_SIZE": 134217728, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
        "CORE_NUM": 32, "cube_core_cnt": 32, "vector_core_cnt": 32, "socVersion": "Ascend960PR"
    }})";
    gert::TilingContextPara context("FlashAttn", inputs, {tensor(seqQ, vDim), TD_DEFAULT},
                                    {{"softmax_scale", AnyValue::CreateFrom<float>(0.125f)},
                                     {"mask_mode", AnyValue::CreateFrom<int64_t>(0)},
                                     {"win_left", AnyValue::CreateFrom<int64_t>(-1)},
                                     {"win_right", AnyValue::CreateFrom<int64_t>(-1)},
                                     {"max_seqlen_q", AnyValue::CreateFrom<int64_t>(seqQ)},
                                     {"max_seqlen_kv", AnyValue::CreateFrom<int64_t>(256)},
                                     {"layout_q", AnyValue::CreateFrom<std::string>("BSND")},
                                     {"layout_kv", AnyValue::CreateFrom<std::string>("BSND")},
                                     {"layout_out", AnyValue::CreateFrom<std::string>("BSND")},
                                     {"return_softmax_lse", AnyValue::CreateFrom<int64_t>(0)},
                                     {"dropout_p", AnyValue::CreateFrom<float>(dropoutP)}},
                                    &compileInfo, "9202", 32, 393216, 16384, socInfo);
    return ExecuteTiling(context, result);
}

TEST(FlashAttnAscend960Pr, SelectsArch92KeysForNdAndUnmergedDn)
{
    ::TilingInfo result;
    ASSERT_TRUE(RunTiling(64, 64, 64, ge::DT_FLOAT16, result));
    EXPECT_EQ(result.tilingKey,
              GET_TPL_TILING_KEY(InOutLayoutType_BSND, KvLayoutType_NO_PA, false, false, FA_Template_ND, 1));
    ASSERT_TRUE(RunTiling(128, 128, 128, ge::DT_BF16, result));
    EXPECT_EQ(result.tilingKey, GET_TPL_TILING_KEY(InOutLayoutType_BSND, KvLayoutType_NO_PA, false, false,
                                                   FA_Template_DN_Unmerged_Arch92, 9));
    ASSERT_TRUE(RunTiling(128, 192, 128, ge::DT_BF16, result));
    EXPECT_EQ(result.tilingKey, GET_TPL_TILING_KEY(InOutLayoutType_BSND, KvLayoutType_NO_PA, false, false,
                                                   FA_Template_DN_Unmerged_Arch92_D192, 10));
}

TEST(FlashAttnAscend960Pr, RejectsDropoutOn960Platform)
{
    ::TilingInfo result;
    EXPECT_FALSE(RunTiling(64, 64, 64, ge::DT_FLOAT16, result, 0.5f));
}

} // namespace
} // namespace FlashAttnUT
