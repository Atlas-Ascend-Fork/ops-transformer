/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include <map>
#include <string>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "gtest/gtest.h"
#include "base/err_mgr.h"
#include "../../../op_api/aclnn_msa_index_score.h"
#include "../../../op_api/aclnn_msa_index_score_v2.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/op_dfx.h"
#include "opdev/op_errno.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"

extern "C" __attribute__((weak)) aclError aclrtCtxGetFloatOverflowAddr(void** overflowAddr)
{
    // Only used by GetWorkspaceSize tests that do not execute a kernel.
    // Keep this weak so SparseFlashAttentionGrad's existing strong stub can coexist.
    // 0x005 is a nonnull sentinel; the test path must not dereference it.
    *overflowAddr = reinterpret_cast<void*>(0x005);
    return ACL_SUCCESS;
}

namespace {
constexpr int64_t QUERY_TOKENS = 2;
constexpr int64_t QUERY_HEADS = 2;
constexpr int64_t HEAD_DIM = 128;
constexpr int64_t PAGE_SIZE = 128;
constexpr int64_t PAGED_LOGICAL_BLOCKS = 2;
constexpr int64_t SEQUENCE_TOKENS = PAGED_LOGICAL_BLOCKS * PAGE_SIZE;
constexpr int64_t ALIGNED_SCORE_BLOCKS = 16;
constexpr int64_t FIRST_EXCESS_PAGED_BLOCKS = PAGED_LOGICAL_BLOCKS + 1;
constexpr int64_t FIRST_EXCESS_SCORE_BLOCKS = ALIGNED_SCORE_BLOCKS + 1;
constexpr int64_t MASK_EXTENT = 2048;
constexpr int64_t RIGHT_DOWN_SPARSE_MODE = 3;
constexpr int64_t UNSUPPORTED_SPARSE_MODE = 2;
constexpr int64_t TOPK_WITH_VALUES = 2;
constexpr int64_t BLOCK_COUNT_WRAP = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1;

class MsaIndexScoreOpapiUt : public testing::Test {
protected:
    static void SetUpTestSuite()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        // The framework stubs workspace execution; register metadata so positive
        // wrapper tests can reach the generated inner API without an installed op.
        static const char opDesc[] = R"({"binList": [{
            "simplifiedKey": ["MsaIndexScore/d=0,p=0/1,2"],
            "binInfo": {"jsonFilePath": "msa_index_score_opapi_ut.json"}
        }]})";
        static const char binDesc[] = R"({"coreType": "AiCore",
            "filePath": "msa_index_score_opapi_ut.json",
            "supportInfo": {"simplifiedKey": ["MsaIndexScore/d=0,p=0/1,2"]}
        })";
        static const uint8_t binary[] = {0};
        const auto* opBegin = reinterpret_cast<const uint8_t*>(opDesc);
        const auto* binBegin = reinterpret_cast<const uint8_t*>(binDesc);
        const op::OP_BINARY_RES binaryResource = {{opBegin, opBegin + sizeof(opDesc) - 1},
                                                  {binBegin, binBegin + sizeof(binDesc) - 1},
                                                  {binary, binary + sizeof(binary)}};
        const op::OP_RESOURCES resources = {
            {"MsaIndexScore", {op::OP_HOST_FUNC_HANDLE{}, binaryResource, op::OP_RUNTIME_KB_RES{}}}};
        op::GenOpTypeId("MsaIndexScore", resources);
    }

    decltype(TensorDesc().ToAclType()) query =
        TensorDesc({QUERY_TOKENS, QUERY_HEADS, HEAD_DIM}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    decltype(TensorDesc().ToAclType()) key =
        TensorDesc({PAGED_LOGICAL_BLOCKS, PAGE_SIZE, 1, HEAD_DIM}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    decltype(TensorDesc().ToAclType()) startLoc = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    decltype(TensorDesc().ToAclType()) table =
        TensorDesc({1, PAGED_LOGICAL_BLOCKS}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    decltype(TensorDesc().ToAclType()) qlen = TensorDesc({QUERY_TOKENS}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    decltype(TensorDesc().ToAclType()) klen = TensorDesc({1}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    decltype(TensorDesc().ToAclType()) score =
        TensorDesc({QUERY_TOKENS, QUERY_HEADS, ALIGNED_SCORE_BLOCKS}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    decltype(TensorDesc().ToAclType()) indices =
        TensorDesc({QUERY_TOKENS, QUERY_HEADS, 1}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    decltype(TensorDesc().ToAclType()) values =
        TensorDesc({QUERY_TOKENS, QUERY_HEADS, 1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    decltype(TensorDesc().ToAclType()) count =
        TensorDesc({QUERY_TOKENS, QUERY_HEADS}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus Workspace(int64_t mode, const aclTensor* mask, const char* layout = "BBND", int64_t initBlocks = 0,
                          int64_t localBlocks = 0, int64_t choice = 0)
    {
        return WorkspaceForOutput(&workspaceSize, mode, mask, layout, initBlocks, localBlocks, choice);
    }

    aclnnStatus WorkspaceForOutput(uint64_t* workspaceSizeOut, int64_t mode, const aclTensor* mask,
                                   const char* layout = "BBND", int64_t initBlocks = 0, int64_t localBlocks = 0,
                                   int64_t choice = 0)
    {
        // Keep all unrelated tensor ranks and axis sizes valid for each layout.
        std::string layoutBuffer = layout == nullptr ? "" : layout;
        const std::string keyLayout = layoutBuffer.empty() ? "BBND" : layoutBuffer;
        const bool tnd = keyLayout == "TND";
        const bool bsnd = keyLayout == "BSND";
        const bool bnsd = keyLayout == "BNSD";
        const bool sequential = tnd || bsnd || bnsd;
        if (tnd) {
            key = TensorDesc({SEQUENCE_TOKENS, 1, HEAD_DIM}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        } else if (bsnd) {
            key = TensorDesc({1, SEQUENCE_TOKENS, 1, HEAD_DIM}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        } else if (bnsd) {
            key = TensorDesc({1, 1, SEQUENCE_TOKENS, HEAD_DIM}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        } else if (keyLayout == "BNBD") {
            key = TensorDesc({PAGED_LOGICAL_BLOCKS, 1, PAGE_SIZE, HEAD_DIM}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        } else {
            key = TensorDesc({PAGED_LOGICAL_BLOCKS, PAGE_SIZE, 1, HEAD_DIM}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        }
        klen = TensorDesc({sequential ? QUERY_TOKENS : 1}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
        return aclnnMsaIndexScoreGetWorkspaceSize(
            query.get(), key.get(), startLoc.get(), sequential ? nullptr : table.get(), nullptr, nullptr, mask,
            qlen.get(), klen.get(), layout == nullptr ? nullptr : layoutBuffer.data(), mode, initBlocks, localBlocks,
            choice, 1, 1, choice == 0 ? score.get() : nullptr, choice == 0 ? nullptr : indices.get(),
            choice == TOPK_WITH_VALUES ? values.get() : nullptr, choice == 0 ? nullptr : count.get(), workspaceSizeOut,
            &executor);
    }

    aclnnStatus WorkspaceV2(const aclTensor* q, const aclTensor* k, const aclTensor* queryScale = nullptr,
                            const aclTensor* keyScale = nullptr)
    {
        auto mask = TensorDesc({MASK_EXTENT, MASK_EXTENT}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
        char keyLayout[] = "BBND", queryLayout[] = "TND";
        return aclnnMsaIndexScoreV2GetWorkspaceSize(q, k, startLoc.get(), table.get(), queryScale, keyScale, mask.get(),
                                                    qlen.get(), klen.get(), keyLayout, RIGHT_DOWN_SPARSE_MODE, 0, 0,
                                                    queryLayout, PAGE_SIZE, 0, 16, 1, score.get(), nullptr, nullptr,
                                                    nullptr, &workspaceSize, &executor);
    }

    void TearDown() override
    {
        DestroyExecutor();
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    }

    void DestroyExecutor()
    {
        if (executor != nullptr) {
            aclDestroyAclOpExecutor(executor);
            executor = nullptr;
        }
    }

    void ExpectSuccess(aclnnStatus status)
    {
        EXPECT_EQ(status, ACL_SUCCESS);
        EXPECT_NE(executor, nullptr);
        DestroyExecutor();
    }

    void ExpectInvalid(aclnnStatus status)
    {
        EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(executor, nullptr);
    }
};

TEST_F(MsaIndexScoreOpapiUt, UnsupportedSparseModes)
{
    for (const int64_t mode : {int64_t{1}, UNSUPPORTED_SPARSE_MODE}) {
        ExpectInvalid(Workspace(mode, nullptr));
    }
}

TEST_F(MsaIndexScoreOpapiUt, MixedInvalidParamsReportOnlyFirstError)
{
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
    struct ErrorMessageDrain {
        ~ErrorMessageDrain()
        {
            (void)error_message::GetErrMgrErrorMessage();
        }
    } drain;

    // Mode is checked first, so invalid layout and block counts must not add reports.
    ExpectInvalid(Workspace(UNSUPPORTED_SPARSE_MODE, nullptr, "invalid", -1, BLOCK_COUNT_WRAP));
    const auto messages = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(messages.size(), 1U);
    const auto& message = messages.front();
    ASSERT_NE(message.error_id.get(), nullptr);
    EXPECT_STREQ(message.error_id.get(), "EZ0026");
    ASSERT_EQ(message.args_key.size(), 4U);
    ASSERT_EQ(message.args_value.size(), 4U);
    std::map<std::string, std::string> fields;
    for (size_t i = 0; i < message.args_key.size(); ++i) {
        ASSERT_NE(message.args_key[i].get(), nullptr);
        ASSERT_NE(message.args_value[i].get(), nullptr);
        fields.emplace(message.args_key[i].get(), message.args_value[i].get());
    }
    const std::map<std::string, std::string> expectedFields = {{"param_name", "sparseMode"},
                                                               {"op_name", "MsaIndexScore"},
                                                               {"incorrect_value", "2"},
                                                               {"reason", "must be 0 or 3"}};
    EXPECT_EQ(fields, expectedFields);
}

TEST_F(MsaIndexScoreOpapiUt, SparseModeMaskMismatch)
{
    ExpectInvalid(Workspace(RIGHT_DOWN_SPARSE_MODE, nullptr));
    auto mask = TensorDesc({MASK_EXTENT, MASK_EXTENT}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    ExpectInvalid(Workspace(0, mask.get()));
    // Rank-zero placeholders have the same absent semantics as in host tiling.
    auto placeholder = TensorDesc({}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    ExpectInvalid(Workspace(RIGHT_DOWN_SPARSE_MODE, placeholder.get()));
}

TEST_F(MsaIndexScoreOpapiUt, InvalidLayoutKey)
{
    for (const char* layout : {"invalid", "tnd", "BNSD "}) {
        ExpectInvalid(Workspace(0, nullptr, layout));
    }
}

TEST_F(MsaIndexScoreOpapiUt, NegativeBlockCounts)
{
    // Reject before narrowing to uint32_t in tiling, including values that wrap
    // back to a small otherwise valid block count.
    for (const int64_t blocks : {int64_t{-1}, -BLOCK_COUNT_WRAP}) {
        ExpectInvalid(Workspace(0, nullptr, "BBND", blocks, 0));
        ExpectInvalid(Workspace(0, nullptr, "BBND", 0, blocks));
    }
    // The sign restriction applies even when no score/table limit is available.
    table.reset();
    score.reset();
    ExpectInvalid(Workspace(0, nullptr, "TND", -1, 0, 1));
    ExpectInvalid(Workspace(0, nullptr, "TND", 0, -1, TOPK_WITH_VALUES));
}

TEST_F(MsaIndexScoreOpapiUt, BlockCountsCannotNarrowToUint32)
{
    // Nonpaged TopK has no shape-derived precheck limit. Still reject values
    // that would wrap to zero or one when host tiling converts to uint32_t.
    for (const int64_t blocks : {BLOCK_COUNT_WRAP, BLOCK_COUNT_WRAP + 1}) {
        ExpectInvalid(Workspace(0, nullptr, "TND", blocks, 0, 1));
        ExpectInvalid(Workspace(0, nullptr, "TND", 0, blocks, TOPK_WITH_VALUES));
    }
}

TEST_F(MsaIndexScoreOpapiUt, V1RejectsInt8Query)
{
    query = TensorDesc({QUERY_TOKENS, QUERY_HEADS, HEAD_DIM}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    ExpectInvalid(Workspace(0, nullptr));
}

TEST_F(MsaIndexScoreOpapiUt, V2RejectsUnsupportedAndMismatchedDtypes)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    ExpectSuccess(WorkspaceV2(query.get(), key.get()));
    for (auto dtype : {ACL_FLOAT, ACL_INT32, ACL_INT64, ACL_DOUBLE, ACL_BOOL, ACL_INT8, ACL_HIFLOAT8}) {
        SCOPED_TRACE(dtype);
        auto q = TensorDesc({QUERY_TOKENS, QUERY_HEADS, HEAD_DIM}, dtype, ACL_FORMAT_ND).ToAclType();
        auto k = TensorDesc({PAGED_LOGICAL_BLOCKS, PAGE_SIZE, 1, HEAD_DIM}, dtype, ACL_FORMAT_ND).ToAclType();
        ExpectInvalid(WorkspaceV2(q.get(), k.get()));
    }
    auto bf16Key = TensorDesc({PAGED_LOGICAL_BLOCKS, PAGE_SIZE, 1, HEAD_DIM}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    ExpectInvalid(WorkspaceV2(query.get(), bf16Key.get()));
    EXPECT_EQ(WorkspaceV2(nullptr, key.get()), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(WorkspaceV2(query.get(), nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(MsaIndexScoreOpapiUt, V2FloatingPointDtypesByPlatform)
{
    constexpr int64_t groups = HEAD_DIM / 32;
    auto qs = TensorDesc({QUERY_TOKENS, QUERY_HEADS, groups}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    auto ks = TensorDesc({PAGED_LOGICAL_BLOCKS, PAGE_SIZE, 1, groups}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    for (auto dtype : {ACL_BF16, ACL_FLOAT8_E5M2, ACL_FLOAT8_E4M3FN, ACL_FLOAT4_E2M1}) {
        SCOPED_TRACE(dtype);
        auto q = TensorDesc({QUERY_TOKENS, QUERY_HEADS, HEAD_DIM}, dtype, ACL_FORMAT_ND).ToAclType();
        auto k = TensorDesc({PAGED_LOGICAL_BLOCKS, PAGE_SIZE, 1, HEAD_DIM}, dtype, ACL_FORMAT_ND).ToAclType();
        for (auto soc : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93, op::SocVersion::ASCEND950}) {
            SCOPED_TRACE(static_cast<int>(soc));
            op::SetPlatformSocVersion(soc);
            const bool mx = dtype == ACL_FLOAT4_E2M1;
            const auto status = WorkspaceV2(q.get(), k.get(), mx ? qs.get() : nullptr, mx ? ks.get() : nullptr);
            if (dtype == ACL_BF16 || soc == op::SocVersion::ASCEND950) {
                ExpectSuccess(status);
            } else {
                ExpectInvalid(status);
            }
        }
    }
}

TEST_F(MsaIndexScoreOpapiUt, V2ForwardsA8c8Pool16VariableCompressionAndTopk)
{
    query = TensorDesc({QUERY_TOKENS, QUERY_HEADS, HEAD_DIM}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    qlen = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto queryScale = TensorDesc({QUERY_TOKENS, QUERY_HEADS}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    for (const int64_t compression : {1, 2, 4, 8, 16}) {
        const int64_t page = 128 / compression;
        key = TensorDesc({PAGED_LOGICAL_BLOCKS, page, 1, HEAD_DIM}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
        auto keyScale = TensorDesc({PAGED_LOGICAL_BLOCKS, 1, page}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        score = TensorDesc({1, QUERY_TOKENS, ALIGNED_SCORE_BLOCKS}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        for (const int64_t k : {1, 7, 16, 127, 128}) {
            indices = TensorDesc({1, QUERY_TOKENS, k}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
            values = TensorDesc({1, QUERY_TOKENS, k}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
            count = TensorDesc({1, QUERY_TOKENS}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
            for (const int64_t choice : {0, 1, 2}) {
                SCOPED_TRACE(testing::Message() << "C=" << compression << " K=" << k << " RC=" << choice);
                char keyLayout[] = "BBND", queryLayout[] = "TND";
                // The mocked inner operator tests forwarding. Host tiling UTs validate these contracts.
                ExpectSuccess(aclnnMsaIndexScoreV2GetWorkspaceSize(
                    query.get(), key.get(), startLoc.get(), table.get(), queryScale.get(), keyScale.get(), nullptr,
                    qlen.get(), klen.get(), keyLayout, 0, 0, 0, queryLayout, 16, choice, k, compression,
                    choice == 0 ? score.get() : nullptr, choice == 0 ? nullptr : indices.get(),
                    choice == 2 ? values.get() : nullptr, choice == 0 ? nullptr : count.get(), &workspaceSize,
                    &executor));
            }
        }
    }
}

TEST_F(MsaIndexScoreOpapiUt, PagedBlockLimitsUseTableWidth)
{
    // score has 16 aligned columns but the table contains only two logical blocks.
    for (const char* layout : {"BBND", "BNBD", "", static_cast<const char*>(nullptr)}) {
        ExpectInvalid(Workspace(0, nullptr, layout, FIRST_EXCESS_PAGED_BLOCKS, 0));
        ExpectInvalid(Workspace(0, nullptr, layout, 0, FIRST_EXCESS_PAGED_BLOCKS));
    }
}

TEST_F(MsaIndexScoreOpapiUt, PagedBlockLimitsClampToScoreWidth)
{
    table = TensorDesc({1, ALIGNED_SCORE_BLOCKS + ALIGNED_SCORE_BLOCKS}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    ExpectInvalid(Workspace(0, nullptr, "BBND", FIRST_EXCESS_SCORE_BLOCKS, 0));
    ExpectInvalid(Workspace(0, nullptr, "BNBD", 0, FIRST_EXCESS_SCORE_BLOCKS));
}

TEST_F(MsaIndexScoreOpapiUt, SequenceBlockLimitsUseScoreWidth)
{
    table.reset();
    for (const char* layout : {"TND", "BSND", "BNSD"}) {
        ExpectInvalid(Workspace(0, nullptr, layout, FIRST_EXCESS_SCORE_BLOCKS, 0));
        ExpectInvalid(Workspace(0, nullptr, layout, 0, FIRST_EXCESS_SCORE_BLOCKS));
    }
}

TEST_F(MsaIndexScoreOpapiUt, PagedTopkBlockLimitsDoNotUseTopkWidth)
{
    score.reset();
    for (const int64_t choice : {int64_t{1}, TOPK_WITH_VALUES}) {
        ExpectInvalid(Workspace(0, nullptr, "BBND", FIRST_EXCESS_PAGED_BLOCKS, 0, choice));
        ExpectInvalid(Workspace(0, nullptr, "BNBD", 0, FIRST_EXCESS_PAGED_BLOCKS, choice));
    }
}

TEST_F(MsaIndexScoreOpapiUt, DefaultLayoutsAndPagedBoundaryRemainValid)
{
    for (const char* layout : {"BBND", "BNBD", "", static_cast<const char*>(nullptr)}) {
        ExpectSuccess(Workspace(0, nullptr, layout, PAGED_LOGICAL_BLOCKS, PAGED_LOGICAL_BLOCKS));
    }
}

TEST_F(MsaIndexScoreOpapiUt, RightDownMaskRemainsValid)
{
    auto mask = TensorDesc({MASK_EXTENT, MASK_EXTENT}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    ExpectSuccess(Workspace(RIGHT_DOWN_SPARSE_MODE, mask.get(), "BBND", PAGED_LOGICAL_BLOCKS, PAGED_LOGICAL_BLOCKS));
}

TEST_F(MsaIndexScoreOpapiUt, RejectsNonInt8Mask)
{
    auto mask = TensorDesc({MASK_EXTENT, MASK_EXTENT}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    ASSERT_NE(mask.get(), nullptr);
    ExpectInvalid(Workspace(RIGHT_DOWN_SPARSE_MODE, mask.get()));
}

TEST_F(MsaIndexScoreOpapiUt, RankZeroMaskRemainsAbsent)
{
    auto placeholder = TensorDesc({}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    ASSERT_NE(placeholder.get(), nullptr);
    ExpectSuccess(Workspace(0, placeholder.get()));
}

TEST_F(MsaIndexScoreOpapiUt, RejectsNullWorkspaceSize)
{
    ExpectSuccess(Workspace(0, nullptr));
    EXPECT_EQ(WorkspaceForOutput(nullptr, 0, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(executor, nullptr);
}

TEST_F(MsaIndexScoreOpapiUt, SequenceScoreBoundaryRemainsValid)
{
    for (const char* layout : {"TND", "BSND", "BNSD"}) {
        ExpectSuccess(Workspace(0, nullptr, layout, ALIGNED_SCORE_BLOCKS, ALIGNED_SCORE_BLOCKS));
    }
}

TEST_F(MsaIndexScoreOpapiUt, PagedTopkBoundaryMayExceedTopkWidth)
{
    // topk=1 controls output width; it does not limit the two logical blocks.
    for (const char* layout : {"BBND", "BNBD"}) {
        for (const int64_t choice : {int64_t{1}, TOPK_WITH_VALUES}) {
            ExpectSuccess(Workspace(0, nullptr, layout, PAGED_LOGICAL_BLOCKS, PAGED_LOGICAL_BLOCKS, choice));
        }
    }
}
} // namespace
