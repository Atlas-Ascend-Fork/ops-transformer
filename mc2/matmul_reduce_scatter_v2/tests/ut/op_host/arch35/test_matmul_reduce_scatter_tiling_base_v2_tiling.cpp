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
#include "../../../../op_host/op_tiling/matmul_reduce_scatter_tiling_base_v2.h"

namespace optiling {
// 宿主库符号对 UT 隐藏；为本 TU 提供最小 stub，仅用于命中 header 内联分支
void MatmulReduceScatterTilingBase::Reset()
{
    tileMValue_ = 0UL;
    tailMValue_ = 0UL;
    longTileLen_ = 0UL;
    mmResultLen_ = 0UL;
    isPeerOnly_ = false;
    usingApaceImpl_ = false;
    commAlgoName_.clear();
}
ge::graphStatus MatmulReduceScatterTilingBase::GetPlatformInfo()
{
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus MatmulReduceScatterTilingBase::GetShapeAttrsInfo()
{
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus MatmulReduceScatterTilingBase::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}
uint64_t MatmulReduceScatterTilingBase::GetTilingKey() const
{
    return 0;
}
ge::graphStatus MatmulReduceScatterTilingBase::GetWorkspaceSize()
{
    return ge::GRAPH_SUCCESS;
}
CutResult MatmulReduceScatterTilingBase::GetTilingResult()
{
    return CutResult{};
}
} // namespace optiling

namespace {

class MatmulReduceScatterBaseV2Probe : public optiling::MatmulReduceScatterTilingBase {
public:
    explicit MatmulReduceScatterBaseV2Probe(gert::TilingContext* context)
        : optiling::MatmulReduceScatterTilingBase(context)
    {}

    bool IsCapable() override
    {
        return true;
    }
    ge::graphStatus DoOpTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }
    ge::graphStatus PostTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus CallBaseCheckInput()
    {
        return CheckInput();
    }
};

TEST(MatmulReduceScatterBaseV2HeaderTest, ResetContextAndDefaultCheckInput)
{
    MatmulReduceScatterBaseV2Probe probe(nullptr);
    probe.Reset(nullptr);
    EXPECT_EQ(probe.CallBaseCheckInput(), ge::GRAPH_SUCCESS);
}

} // namespace
