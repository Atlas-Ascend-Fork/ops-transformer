/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_quant_flash_attn_metadata_section_policy.cpp
 * \brief 段数策略 DecideQfaSectionPolicy 的单元测试
 */

#include "gtest/gtest.h"

#include "../../../op_kernel_aicpu/quant_flash_attn_metadata.h"
#include "../../../../quant_flash_attn/op_host/qfa_adjust_sinner_souter.h"

namespace optiling {
namespace {

constexpr int64_t kAic = 32;
constexpr int64_t kMBase = 128;
constexpr int64_t kL2 = 96LL * 1024 * 1024;
constexpr int64_t kSmallQ = 4470;
constexpr int64_t kLargeQ = 20000;
constexpr int64_t kSmallKv = 174LL * 1024 * 1024; // <= 2*L2
constexpr int64_t kLargeKv = 232LL * 1024 * 1024; // > 2*L2
constexpr int64_t kCapQ = kAic * kMBase * NUM_4;

QfaSectionShape MakeShape(bool kvReuse, bool multiRow, bool tnd, bool noMask, int64_t qBlocks, int64_t sections,
                          int64_t totalQTokens = 0, int64_t totalKvBytes = 0)
{
    QfaSectionShape shape;
    shape.kvReusableInL2 = kvReuse;
    shape.multiRowPerHead = multiRow;
    shape.tndLayout = tnd;
    shape.noMask = noMask;
    shape.qBlocks = qBlocks;
    shape.sectionsByL2 = sections;
    shape.totalQTokens = totalQTokens;
    shape.totalKvBytes = totalKvBytes;
    return shape;
}

QfaSectionPolicy Decide(const QfaSectionShape& shape, bool defaultFdOn = true)
{
    return DecideQfaSectionPolicy(shape, kAic, kMBase, kL2, defaultFdOn);
}

// 默认：不关 FD，也不强制单段。
TEST(QfaSectionPolicy, MxFp8D512UsesVectorRowsForSectionPolicy)
{
    for (bool decode : {false, true}) {
        uint32_t mBase = 0;
        uint32_t s2Base = 0;
        quant_flash_attn::qfa_tiling_util::AdjustSinnerAndSouter(512, 128, 16384, -1, -1, 1, mBase, s2Base, decode);
        EXPECT_EQ(mBase, decode ? 32U : 64U);
        EXPECT_EQ(s2Base, 512U);
        const auto shape = MakeShape(true, true, true, true, 1400, 6, 8192, kLargeKv);
        const auto policy = DecideQfaSectionPolicy(shape, kAic, mBase, kL2, true);
        EXPECT_EQ(policy.forceSingle, !decode);
        EXPECT_FALSE(policy.fdOn);
    }
}

TEST(QfaSectionPolicy, DefaultKeepsPlannerDecision)
{
    const auto policy = Decide(MakeShape(false, false, true, true, 200, 4));
    EXPECT_FALSE(policy.forceSingle);
    EXPECT_TRUE(policy.fdOn);
    EXPECT_STREQ("default", policy.reason);
}

// 规则 A 小 Q：关 FD 并强制单段，让同 head 的行按同一节奏复用 KV。
TEST(QfaSectionPolicy, KvReuseSmallQForcesSingle)
{
    const auto policy = Decide(MakeShape(true, true, true, true, 42, 2, kSmallQ, kLargeKv));
    EXPECT_TRUE(policy.forceSingle);
    EXPECT_FALSE(policy.fdOn);
    EXPECT_STREQ("kv-reuse-small-q", policy.reason);
}

// 规则 A 大 Q + 大 KV（> 2*L2）：只关 FD，段数交给 SectionStreamK。
TEST(QfaSectionPolicy, KvReuseLargeQKeepsDefaultSections)
{
    const auto policy = Decide(MakeShape(true, true, true, true, 1400, 6, kLargeQ, kLargeKv));
    EXPECT_FALSE(policy.forceSingle);
    EXPECT_FALSE(policy.fdOn);
    EXPECT_STREQ("kv-reuse-large", policy.reason);
}

// 规则 A 大 Q 但整份 KV 还没超过 2*L2：单段照样装得下，切段只会多一次串行，保持单段。
TEST(QfaSectionPolicy, KvReuseLargeQSmallKvKeepsSingle)
{
    const auto policy = Decide(MakeShape(true, true, true, true, 1400, 6, kLargeQ, kSmallKv));
    EXPECT_TRUE(policy.forceSingle);
    EXPECT_FALSE(policy.fdOn);
    EXPECT_STREQ("kv-reuse-small-kv", policy.reason);
}

// KV 工作集 2*L2 的边界：等于上限保持单段，超过一个字节才放开切段。
TEST(QfaSectionPolicy, KvReuseKvCapBoundary)
{
    const auto atCap = Decide(MakeShape(true, true, true, true, 1400, 6, kLargeQ, 2 * kL2));
    EXPECT_TRUE(atCap.forceSingle);
    const auto overCap = Decide(MakeShape(true, true, true, true, 1400, 6, kLargeQ, 2 * kL2 + 1));
    EXPECT_FALSE(overCap.forceSingle);
}

// 规则 A 的 Q 规模上限边界：等于上限强制单段，超过一个 token 且 KV 也大才放开。
TEST(QfaSectionPolicy, KvReuseQCapBoundary)
{
    const auto atCap = Decide(MakeShape(true, true, true, true, 1400, 6, kCapQ, kLargeKv));
    EXPECT_TRUE(atCap.forceSingle);
    const auto overCap = Decide(MakeShape(true, true, true, true, 1400, 6, kCapQ + 1, kLargeKv));
    EXPECT_FALSE(overCap.forceSingle);
}

// 规则 B：默认每段不足一波、合并后够一波 -> 合并单段并关 FD。
TEST(QfaSectionPolicy, UnderfilledSectionsMergeToSingle)
{
    const auto policy = Decide(MakeShape(false, false, true, true, 42, 4));
    EXPECT_TRUE(policy.forceSingle);
    EXPECT_FALSE(policy.fdOn);
    EXPECT_STREQ("underfilled-sections", policy.reason);
}

// 刚好一波：合并后能铺满，仍应合并。
TEST(QfaSectionPolicy, MergeWhenExactlyOneWave)
{
    const auto policy = Decide(MakeShape(false, false, true, true, 32, 2));
    EXPECT_TRUE(policy.forceSingle);
}

// 默认每段已经够一波（4*32=128 块），保持默认分段与 FD。
TEST(QfaSectionPolicy, KeepDefaultWhenEachSectionAlreadyOneWave)
{
    const auto policy = Decide(MakeShape(false, false, true, true, 128, 4));
    EXPECT_FALSE(policy.forceSingle);
    EXPECT_TRUE(policy.fdOn);
}

// 块数不足以铺满一波（31 < 32），合并会更差，不合并。
TEST(QfaSectionPolicy, NoMergeWhenBlocksCannotFillOneWave)
{
    const auto policy = Decide(MakeShape(false, false, true, true, 31, 2));
    EXPECT_FALSE(policy.forceSingle);
    EXPECT_TRUE(policy.fdOn);
}

// 默认只有一段时无需合并。
TEST(QfaSectionPolicy, SingleSectionDefaultNeedsNoMerge)
{
    const auto policy = Decide(MakeShape(false, false, true, true, 42, 1));
    EXPECT_FALSE(policy.forceSingle);
}

// BSND 不套用规则 B。
TEST(QfaSectionPolicy, BsndNotApplied)
{
    const auto policy = Decide(MakeShape(false, false, false, true, 42, 4));
    EXPECT_FALSE(policy.forceSingle);
}

// 有窗口 mask 时不套用规则 B。
TEST(QfaSectionPolicy, MaskedNotApplied)
{
    const auto policy = Decide(MakeShape(false, false, true, false, 42, 4));
    EXPECT_FALSE(policy.forceSingle);
}

// 没命中任何规则时保留入参的 FD 默认值。
TEST(QfaSectionPolicy, PreservesDefaultFdOff)
{
    const auto policy = Decide(MakeShape(false, false, true, true, 200, 4), false);
    EXPECT_FALSE(policy.fdOn);
    EXPECT_FALSE(policy.forceSingle);
}

// 规则 A 已经强制单段时，规则 B 不再覆盖原因。
TEST(QfaSectionPolicy, KvReuseSmallQKeepsRuleAReason)
{
    const auto policy = Decide(MakeShape(true, true, true, true, 42, 4, kSmallQ, kLargeKv));
    EXPECT_TRUE(policy.forceSingle);
    EXPECT_FALSE(policy.fdOn);
    EXPECT_STREQ("kv-reuse-small-q", policy.reason);
}

// 规则 B 上界：qBlocks == sections*AIC 时不合并，差一个块时合并。
TEST(QfaSectionPolicy, UnderfilledUpperBoundary)
{
    const auto merged = Decide(MakeShape(false, false, true, true, 127, 4));
    EXPECT_TRUE(merged.forceSingle);
    const auto kept = Decide(MakeShape(false, false, true, true, 128, 4));
    EXPECT_FALSE(kept.forceSingle);
}

TEST(QfaPagedNeedInitOutput, HealthyPagedBatchNeedsNoInit)
{
    EXPECT_FALSE(QfaPagedNeedInitOutput(4, 4, 256, 3));
}

TEST(QfaPagedNeedInitOutput, EmptyKvBatchNeedsInit)
{
    EXPECT_TRUE(QfaPagedNeedInitOutput(4, 4, 0, 3));
}

TEST(QfaPagedNeedInitOutput, ZeroOrPaddedQBatchNeedsInit)
{
    EXPECT_TRUE(QfaPagedNeedInitOutput(0, 4, 256, 3));
    EXPECT_TRUE(QfaPagedNeedInitOutput(2, 4, 256, 3));
}

TEST(QfaPagedNeedInitOutput, CausalShortKvNeedsInit)
{
    EXPECT_TRUE(QfaPagedNeedInitOutput(4, 4, 3, 3));
}

TEST(QfaPagedNeedInitOutput, NonCausalShortKvNeedsNoInit)
{
    EXPECT_FALSE(QfaPagedNeedInitOutput(4, 4, 3, 0));
}

} // namespace
} // namespace optiling
