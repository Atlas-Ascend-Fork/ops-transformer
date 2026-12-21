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
#include <string>

#include "graph/types.h"
#include "op_host/op_tiling/mc2_tiling_utils.h"
#include "op_host/op_tiling/matmul_formulaic_tiling.h"

// tiling_base.cpp 对 UT executable 符号不可见；白盒 include + 最小桩（同 comm_algo 白盒惯例）。
namespace mc2tiling {
bool CheckSuppportedFormat(ge::Format)
{
    return true;
}
uint64_t GetDataTypeSize(const std::string&, ge::DataType)
{
    return 2UL;
}
matmul_tiling::DataType ConvertGeTypeToMmType(const std::string&, ge::DataType)
{
    return matmul_tiling::DataType::DT_FLOAT16;
}
HcclDataType ConvertGeTypeToHcclType(const std::string&, ge::DataType)
{
    return HcclDataType::HCCL_DATA_TYPE_FP16;
}
bool GetRankSize(const std::string&, const char*, int64_t& rankSize)
{
    rankSize = 8;
    return true;
}
uint8_t Mc2GetCommAlgo(int64_t, uint64_t, const char*, const gert::TilingContext*)
{
    return 0;
}
uint8_t Mc2TilingUtils::GetDebugMode()
{
    return 0;
}
} // namespace mc2tiling

#include "../../../../op_host/op_tiling/all_gather_matmul_tiling_base.cpp"

namespace {

using optiling::AllGatherMatmulTilingBase;

class TestableAllGatherMatmulTilingBase : public AllGatherMatmulTilingBase {
public:
    explicit TestableAllGatherMatmulTilingBase(gert::TilingContext* context)
        : AllGatherMatmulTilingBase(context)
    {
        opName_ = "AllGatherMatmulV2";
        npuArch_ = Ops::Base::DAV_3510;
        commMode_ = "ai_cpu";
    }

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

    using AllGatherMatmulTilingBase::AllGatherSplitM;
    using AllGatherMatmulTilingBase::CheckInput;
    using AllGatherMatmulTilingBase::GetTilingResult;
    using AllGatherMatmulTilingBase::PostDoSplitMTiling;
    using AllGatherMatmulTilingBase::Reset;
    using AllGatherMatmulTilingBase::args_;
    using AllGatherMatmulTilingBase::commMode_;
    using AllGatherMatmulTilingBase::npuArch_;
    using AllGatherMatmulTilingBase::opName_;
    using AllGatherMatmulTilingBase::tileMValue_;
    using AllGatherMatmulTilingBase::tailMValue_;

    uint64_t CallBaseGetTilingKey() const
    {
        return AllGatherMatmulTilingBase::GetTilingKey();
    }
};

TEST(AllGatherMatmulTilingBaseWhitebox, AllGatherSplitMDtypeAlignAndClamp)
{
    TestableAllGatherMatmulTilingBase tiling(nullptr);
    mc2tiling::TilingArgs args{};
    args.mValue = 2048;
    args.commTurn = 4;
    args.inputDtypeSize = 2;
    EXPECT_GT(tiling.AllGatherSplitM(args, 64), 0U);

    args.inputDtypeSize = 4;
    EXPECT_GT(tiling.AllGatherSplitM(args, 64), 0U);

    args.commTurn = 128;
    args.inputDtypeSize = 2;
    EXPECT_GT(tiling.AllGatherSplitM(args, 64), 0U);

    args.mValue = 8;
    args.commTurn = 2;
    EXPECT_EQ(tiling.AllGatherSplitM(args, 64), 8U);
}

TEST(AllGatherMatmulTilingBaseWhitebox, PostDoSplitMUnalignedTileAdjustsTail)
{
    TestableAllGatherMatmulTilingBase tiling(nullptr);
    tiling.args_ = {};
    tiling.args_.mValue = 384;
    Mc2Tiling::RCSTiling rcf{};
    rcf.tileCnt = 2;
    rcf.tailCnt = 0;
    rcf.tailM = 0;
    tiling.PostDoSplitMTiling(rcf, mc2tiling::Mc2QuantMode::PERBLOCK_MODE);
    EXPECT_EQ(rcf.tailCnt, 1U);
    EXPECT_EQ(tiling.tileMValue_, 128U);
    EXPECT_EQ(tiling.tailMValue_, 128U);
}

TEST(AllGatherMatmulTilingBaseWhitebox, ResetCheckInputGetTilingResultAndKey)
{
    TestableAllGatherMatmulTilingBase tiling(nullptr);
    EXPECT_EQ(tiling.CheckInput(), ge::GRAPH_SUCCESS);
    tiling.Reset();

    tiling.args_ = {};
    tiling.args_.mValue = 512;
    tiling.args_.kValue = 1024;
    tiling.args_.nValue = 512;
    tiling.args_.orgMValue = 512;
    tiling.args_.orgKValue = 1024;
    tiling.args_.orgNValue = 512;
    tiling.args_.rankDim = 8;
    tiling.args_.aicCoreNum = 32;
    tiling.args_.inputDtypeSize = 2;
    tiling.args_.outputDtypeSize = 2;
    tiling.args_.cmdType = mc2tiling::AicpuComType::HCCL_CMD_ALLGATHER;
    tiling.args_.geAType = ge::DT_FLOAT16;
    tiling.args_.geBType = ge::DT_FLOAT16;
    tiling.args_.geCType = ge::DT_FLOAT16;
    tiling.args_.aType = matmul_tiling::DataType::DT_FLOAT16;
    tiling.args_.bType = matmul_tiling::DataType::DT_FLOAT16;
    tiling.args_.cType = matmul_tiling::DataType::DT_FLOAT16;
    tiling.args_.isBTrans = false;
    CutResult cut{};
    EXPECT_EQ(tiling.GetTilingResult(cut), ge::GRAPH_SUCCESS);

    tiling.commMode_ = "ai_cpu";
    EXPECT_NE(tiling.CallBaseGetTilingKey(), 0U);
    tiling.commMode_ = "ccu";
    EXPECT_NE(tiling.CallBaseGetTilingKey(), 0U);
}

} // namespace
