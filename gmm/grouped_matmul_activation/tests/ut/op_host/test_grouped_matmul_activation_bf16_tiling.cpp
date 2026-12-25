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
#include <gtest/gtest.h>
#include "base/registry/op_impl_space_registry_v2.h"
#include "tiling_case_executor.h"
#include "gmm_csv_ge_parse_utils.h"
#include "../../../../grouped_matmul/op_kernel/arch35/grouped_matmul_tiling_data_apt.h"
#include "../../../../grouped_matmul_swiglu_quant_v2/op_host/op_tiling/grouped_matmul_swiglu_quant_v2_tiling.h"

namespace {
using TilingData = GroupedMatmulTilingData::GMMNoQuantSwigluTilingData;

struct NdConfig {
    NpuArch arch = NpuArch::DAV_3510;
    uint32_t cube = 32;
    uint32_t vector = 64;
    ge::DataType x = ge::DT_BF16;
    ge::DataType weight = ge::DT_BF16;
    ge::DataType y = ge::DT_BF16;
};

bool RunNdTiling(bool trans, int64_t groupListType, int64_t n, TilingInfo& result, int64_t k = 128, int64_t experts = 3,
                 int64_t m = 17, int64_t scaleLength = 0, ge::DataType scaleType = ge::DT_FLOAT8_E8M0,
                 ge::Format biasFormat = ge::FORMAT_ND, uint64_t ubSize = 248 * 1024, const NdConfig& config = {})
{
    using Desc = gert::TilingContextPara::TensorDescription;
    using Value = Ops::Transformer::AnyValue;
    const auto tensor = [](const std::vector<int64_t>& shape, ge::DataType dtype) {
        return Desc(ops::ut::MakeGertStorageShape(shape, shape), dtype, ge::FORMAT_ND);
    };
    optiling::GMMSwigluV2CompileInfo info{};
    info.aicNum_ = config.cube;
    info.aivNum_ = config.vector;
    info.ubSize_ = ubSize;
    info.l1Size_ = 524288;
    info.l0ASize_ = 65536;
    info.l0BSize_ = 65536;
    info.l0CSize_ = 262144;
    info.npuArch_ = static_cast<int32_t>(config.arch);
    const std::vector<int64_t> weight = {experts, trans ? n : k, trans ? k : n};
    gert::TilingContextPara context(
        "GroupedMatmulActivation",
        {tensor({m, k}, config.x), tensor({scaleLength}, scaleType), tensor({experts}, ge::DT_INT64),
         tensor(weight, config.weight), tensor({0}, ge::DT_FLOAT8_E8M0),
         Desc(ops::ut::MakeGertStorageShape({0}, {0}), ge::DT_BF16, biasFormat)},
        {tensor({m, n / 2}, config.y)},
        {{"dequant_mode", Value::CreateFrom<int64_t>(2)},
         {"dequant_dtype", Value::CreateFrom<int64_t>(0)},
         {"act_type", Value::CreateFrom<std::string>("swiglu")},
         {"group_list_type", Value::CreateFrom<int64_t>(groupListType)},
         {"tuning_config", Value::CreateFrom<std::vector<int64_t>>({})},
         {"swiglu_mode", Value::CreateFrom<int64_t>(2)},
         {"clamp_limit", Value::CreateFrom<float>(1.5F)},
         {"glu_alpha", Value::CreateFrom<float>(-1.0F)},
         {"glu_bias", Value::CreateFrom<float>(-0.5F)},
         {"transpose_weight", Value::CreateFrom<bool>(trans)}},
        {1, 1, 1, 1, 1, 1}, {1}, &info, std::to_string(info.npuArch_), config.cube, ubSize);
    context.socInfoString_ = R"({"hardware_info":{"CORE_NUM":)" + std::to_string(config.cube) + R"(,"cube_core_cnt":)" +
                             std::to_string(config.cube) + R"(,"vector_core_cnt":)" + std::to_string(config.vector) +
                             R"(,"UB_SIZE":)" + std::to_string(ubSize) +
                             R"(,"L1_SIZE":524288,"L0A_SIZE":65536,"L0B_SIZE":65536,"L0C_SIZE":262144}})";
    return ExecuteTiling(context, result);
}

TEST(GroupedMatmulActivationNd, RejectsMissingXDescriptorBeforeRouting)
{
    const auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* impl = registry->GetOpImpl("GroupedMatmulActivation");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    // The normal tiling builder requires inputs. Exercise the registered router before any dtype is available.
    gert::TilingContext context{};
    ASSERT_EQ(context.GetInputDesc(0), nullptr);
    EXPECT_EQ(impl->tiling(&context), ge::GRAPH_FAILED);
}

TEST(GroupedMatmulActivationNd, MatchesLaunchProfileAndKeepsFullPairs)
{
    for (const auto arch : {NpuArch::DAV_3510, NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        const bool split = arch == NpuArch::DAV_3510;
        for (const auto type : {ge::DT_BF16, ge::DT_FLOAT16}) {
            const NdConfig config{arch, split ? 32U : 64U, 64U, type, type, type};
            for (const bool trans : {false, true}) {
                for (const int64_t groupType : {0L, 1L}) {
                    TilingInfo result;
                    ASSERT_TRUE(RunNdTiling(trans, groupType, 1024, result, 2048, 64, 23207, 0, ge::DT_FLOAT8_E8M0,
                                            ge::FORMAT_ND, (split ? 248U : 384U) * 1024U, config));
                    ASSERT_EQ(result.tilingDataSize, sizeof(TilingData));
                    const auto& gmm = reinterpret_cast<const TilingData*>(result.tilingData.get())->gmmTilingData;
                    EXPECT_EQ(result.blockNum, config.cube);
                    EXPECT_EQ(result.tilingKey, trans ? 5U : 4U);
                    EXPECT_EQ(gmm.gmmNoQuantParam.coreNum, config.cube);
                    EXPECT_EQ(gmm.gmmNoQuantParam.splitM, static_cast<uint32_t>(split));
                    EXPECT_EQ(gmm.mmTilingData.mL1, 256);
                    EXPECT_EQ(gmm.mmTilingData.nL1, 256);
                    EXPECT_EQ(gmm.mmTilingData.baseN, 128);
                }
            }
        }
    }
}

TEST(GroupedMatmulActivationNd, ChecksSingleAivUbAndRejectsInvalidCombinations)
{
    NdConfig config{NpuArch::DAV_9201, 64U, 64U, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16};
    auto run = [&](uint64_t ubKiB, TilingInfo& result) {
        return RunNdTiling(false, 1, 384, result, 128, 3, 257, 0, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ubKiB * 1024,
                           config);
    };
    for (const uint64_t ubKiB : {319U, 320U, 370U}) {
        TilingInfo result;
        ASSERT_TRUE(run(ubKiB, result));
        ASSERT_EQ(result.tilingDataSize, sizeof(TilingData));
        const auto& mm = reinterpret_cast<const TilingData*>(result.tilingData.get())->gmmTilingData.mmTilingData;
        EXPECT_EQ(mm.baseM, ubKiB < 320 ? 240 : 256);
    }
    TilingInfo result;
    EXPECT_FALSE(run(128, result));
    config.y = ge::DT_BF16;
    EXPECT_FALSE(run(384, result));
    config.y = ge::DT_FLOAT16;
    config.weight = ge::DT_BF16;
    EXPECT_FALSE(run(384, result));
    config.x = ge::DT_BF16;
    EXPECT_FALSE(run(384, result));
    config.y = ge::DT_BF16;
    config.cube = 32;
    EXPECT_FALSE(run(384, result));
    config.arch = NpuArch::DAV_3510;
    config.vector = 32;
    EXPECT_FALSE(run(248, result));
}

TEST(GroupedMatmulActivationBf16, SelectsLayoutAndPairedCubeWidth)
{
    for (const bool trans : {false, true}) {
        for (const int64_t type : {0L, 1L}) {
            for (const int64_t n : {128L, 256L, 384L}) {
                SCOPED_TRACE(::testing::Message() << "trans=" << trans << ", groupListType=" << type << ", N=" << n);
                TilingInfo result;
                ASSERT_TRUE(RunNdTiling(trans, type, n, result));
                EXPECT_EQ(result.tilingKey, trans ? 5U : 4U);
                ASSERT_EQ(result.tilingDataSize, sizeof(TilingData));
                const auto* data = reinterpret_cast<const TilingData*>(result.tilingData.get());
                const auto& mm = data->gmmTilingData.mmTilingData;
                EXPECT_EQ(mm.N, n);
                // The scheduler clips M and N tails. The host keeps the full GMM tile for small inputs.
                EXPECT_EQ(mm.baseM, 256);
                EXPECT_EQ(mm.baseN, 256);
                EXPECT_EQ(mm.baseK, 64);
                EXPECT_EQ(mm.kL1, 256);
                EXPECT_EQ(mm.dbL0C, 1);
                EXPECT_EQ(mm.nL1, mm.baseN);
                EXPECT_EQ(result.blockNum, 32U);
                ASSERT_EQ(result.workspaceSizes.size(), 1U);
                EXPECT_EQ(result.workspaceSizes[0], 16 * 1024 * 1024);
                const auto& gmm = data->gmmTilingData.gmmNoQuantParam;
                EXPECT_EQ(gmm.splitM, 1U);
                EXPECT_EQ(gmm.groupListType, static_cast<uint32_t>(type));
                EXPECT_EQ(gmm.groupNum, 3U);
                EXPECT_EQ(gmm.coreNum, result.blockNum);
                EXPECT_EQ(gmm.activeType, 0U);
                EXPECT_EQ(data->swigluMode, 2U);
                EXPECT_FLOAT_EQ(data->gluAlpha, -1.0F);
                EXPECT_FLOAT_EQ(data->gluBias, -0.5F);
                EXPECT_FLOAT_EQ(data->clampLimit, 1.5F);
            }
        }
    }
}

TEST(GroupedMatmulActivationBf16, KeepsNetworkTilesPairedAcrossBothLayouts)
{
    for (const int64_t m : {23207L, 19523L}) {
        for (const bool trans : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "M=" << m << ", trans=" << trans);
            TilingInfo result;
            ASSERT_TRUE(RunNdTiling(trans, 0, 1024, result, 2048, 64, m));
            ASSERT_EQ(result.tilingDataSize, sizeof(TilingData));
            const auto* data = reinterpret_cast<const TilingData*>(result.tilingData.get());
            const auto& mm = data->gmmTilingData.mmTilingData;
            EXPECT_EQ(mm.M, m);
            EXPECT_EQ(mm.N, 1024);
            EXPECT_EQ(mm.Ka, 2048);
            // Match the GMM L0C split. Fixpipe uses the full nL1 for a pair, even when baseN is halved.
            EXPECT_EQ(mm.baseM, 256);
            EXPECT_EQ(mm.baseN, 128);
            EXPECT_EQ(mm.baseK, 64);
            EXPECT_EQ(mm.mL1, mm.baseM);
            EXPECT_EQ(mm.nL1, 256);
            EXPECT_EQ(mm.kL1, 256);
            EXPECT_EQ(mm.stepKa, 4);
            EXPECT_EQ(mm.stepKb, 4);
            EXPECT_EQ(mm.dbL0C, 1);
        }
    }
}

TEST(GroupedMatmulActivationBf16, PreservesPairsAcrossExpertAndL0cBoundaries)
{
    for (const int64_t experts : {1L, 1024L}) {
        for (const int64_t m : {1L, 17L, 255L, 256L, 257L}) {
            SCOPED_TRACE(::testing::Message() << "E=" << experts << ", M=" << m);
            TilingInfo result;
            ASSERT_TRUE(RunNdTiling(true, 1, 384, result, 384, experts, m));
            ASSERT_EQ(result.tilingDataSize, sizeof(TilingData));
            const auto& gmm = reinterpret_cast<const TilingData*>(result.tilingData.get())->gmmTilingData;
            EXPECT_EQ(gmm.gmmNoQuantParam.groupNum, experts);
            EXPECT_EQ(gmm.gmmNoQuantParam.mTailCnt, 1U);
            EXPECT_EQ(gmm.gmmNoQuantParam.nTailCnt, 1U);
            const auto& mm = gmm.mmTilingData;
            if (experts == 1) {
                ASSERT_GT(mm.mL1, 0);
                ASSERT_GT(mm.nL1, 0);
                EXPECT_EQ(mm.nL1 % 32, 0);
                EXPECT_EQ(mm.nL1, mm.baseN);
                EXPECT_EQ(result.blockNum, ((m + mm.mL1 - 1) / mm.mL1) * ((384 + mm.nL1 - 1) / mm.nL1));
            } else {
                EXPECT_EQ(mm.mL1, 256);
                EXPECT_EQ(mm.nL1, 256);
                EXPECT_EQ(mm.baseN, m > 256 ? 128 : 256);
            }
        }
    }
}

TEST(GroupedMatmulActivationNd, RebalancesSingleExpertWithAlignedBranches)
{
    for (const auto dtype : {ge::DT_BF16, ge::DT_FLOAT16}) {
        const NdConfig config{NpuArch::DAV_3510, 32U, 64U, dtype, dtype, dtype};
        for (const bool trans : {false, true}) {
            TilingInfo result;
            ASSERT_TRUE(RunNdTiling(trans, 1, 512, result, 16384, 1, 5, 0, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND,
                                    248 * 1024, config));
            ASSERT_EQ(result.tilingDataSize, sizeof(TilingData));
            const auto& gmm = reinterpret_cast<const TilingData*>(result.tilingData.get())->gmmTilingData;
            const auto& mm = gmm.mmTilingData;
            EXPECT_EQ(mm.mL1, 16);
            EXPECT_EQ(mm.nL1, 32);
            EXPECT_EQ(mm.baseN, 32);
            EXPECT_EQ(mm.baseK, 512);
            EXPECT_EQ(mm.kL1, 2048);
            EXPECT_EQ(gmm.gmmNoQuantParam.coreNum, 16U);
            EXPECT_EQ(result.blockNum, 16U);
            ASSERT_EQ(result.workspaceSizes.size(), 1U);
            EXPECT_EQ(result.workspaceSizes[0], 16U * 1024 * 1024);
        }
    }
}

TEST(GroupedMatmulActivationNd, SchedulesLongKByOutputTiles)
{
    struct TestShape {
        int64_t m, k, n, groups;
    };
    const TestShape cases[] = {{7, 65408, 512, 1}, {1, 4096, 256, 1}, {16, 8192, 1024, 1}, {17, 8192, 512, 1},
                               {5, 3968, 512, 1},  {5, 8192, 384, 1}, {7, 65408, 512, 2},  {5, 8192, 1280, 1}};
    for (const auto& c : cases) {
        TilingInfo result;
        ASSERT_TRUE(RunNdTiling(false, 0, c.n, result, c.k, c.groups, c.m));
        ASSERT_EQ(result.tilingDataSize, sizeof(TilingData));
        const auto& gmm = reinterpret_cast<const TilingData*>(result.tilingData.get())->gmmTilingData;
        ASSERT_EQ(result.workspaceSizes.size(), 1U);
        EXPECT_EQ(result.workspaceSizes[0], 16U * 1024 * 1024);
        EXPECT_EQ(gmm.gmmNoQuantParam.mTailCnt, 1U);
        EXPECT_EQ(gmm.gmmNoQuantParam.nTailCnt, 1U);
        if (c.groups == 1) {
            const auto& mm = gmm.mmTilingData;
            ASSERT_GT(mm.mL1, 0);
            ASSERT_GT(mm.nL1, 0);
            EXPECT_EQ(result.blockNum, ((c.m + mm.mL1 - 1) / mm.mL1) * ((c.n + mm.nL1 - 1) / mm.nL1));
        }
    }
}

TEST(GroupedMatmulActivationNd, KeepsFullGridWithoutSplittingLastPair)
{
    TilingInfo result;
    ASSERT_TRUE(RunNdTiling(false, 0, 8448, result, 128, 1, 5));
    ASSERT_EQ(result.tilingDataSize, sizeof(TilingData));
    const auto& gmm = reinterpret_cast<const TilingData*>(result.tilingData.get())->gmmTilingData;
    EXPECT_EQ(gmm.mmTilingData.nL1, 256);
    EXPECT_EQ(gmm.gmmNoQuantParam.mTailCnt, 1U);
    EXPECT_EQ(gmm.gmmNoQuantParam.nTailCnt, 1U);
    EXPECT_EQ(result.blockNum, 32U);
}

TEST(GroupedMatmulActivationBf16, BoundsPairedTileByPerVectorUb)
{
    // Two FP32 panels occupy 128 KiB. Another 16 KiB fits 64 rows of 128 BF16 outputs on each AIV.
    TilingInfo result;
    ASSERT_TRUE(RunNdTiling(false, 0, 1024, result, 2048, 64, 23207, 0, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, 144 * 1024));
    ASSERT_EQ(result.tilingDataSize, sizeof(TilingData));
    const auto& mm = reinterpret_cast<const TilingData*>(result.tilingData.get())->gmmTilingData.mmTilingData;
    EXPECT_EQ(mm.baseM, 128);
    EXPECT_EQ(mm.mL1, mm.baseM);
    EXPECT_EQ(mm.nL1, 256);
    EXPECT_FALSE(
        RunNdTiling(false, 0, 1024, result, 2048, 64, 23207, 0, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, 128 * 1024));
}

TEST(GroupedMatmulActivationNd, ChecksInt32DimensionLimitsBeforeWritingTilingData)
{
    constexpr int64_t maxDim = std::numeric_limits<int32_t>::max();
    constexpr int64_t maxAligned = maxDim / 128 * 128;
    for (const auto dtype : {ge::DT_FLOAT16, ge::DT_BF16}) {
        const NdConfig config{NpuArch::DAV_3510, 32U, 64U, dtype, dtype, dtype};
        for (const bool trans : {false, true}) {
            auto check = [&](int64_t m, int64_t n, int64_t k, bool valid) {
                TilingInfo result;
                ASSERT_EQ(RunNdTiling(trans, 0, n, result, k, 1, m, 0, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, 248U * 1024U,
                                      config),
                          valid);
                if (valid) {
                    ASSERT_EQ(result.tilingDataSize, sizeof(TilingData));
                    const auto* data = reinterpret_cast<const TilingData*>(result.tilingData.get());
                    const auto& mm = data->gmmTilingData.mmTilingData;
                    EXPECT_EQ(mm.M, m);
                    EXPECT_EQ(mm.N, n);
                    EXPECT_EQ(mm.Ka, k);
                }
            };
            check(maxDim, 128, 128, true);
            check(1, maxAligned, 128, true);
            check(1, 128, maxAligned, true);
            check(maxDim + 1, 128, 128, false);
            check(1, maxDim + 1, 128, false);
            check(1, 128, maxDim + 1, false);
        }
    }
}

TEST(GroupedMatmulActivationNd, BalancesShortKAcrossCubeCores)
{
    struct Case {
        int64_t m;
        int64_t n;
        int64_t experts;
        int32_t tileM;
    };
    const Case cases[] = {
        {8191, 256, 4, 128},   {12987, 256, 3, 208}, {12987, 128, 2, 208}, {2048, 384, 4, 128},  {12987, 128, 4, 208},
        {11776, 256, 33, 256}, {16384, 256, 2, 256}, {16384, 128, 2, 256}, {12987, 512, 2, 256},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(::testing::Message() << c.m << "x" << c.n << ", E=" << c.experts);
        for (const auto dtype : {ge::DT_BF16, ge::DT_FLOAT16}) {
            const NdConfig config{NpuArch::DAV_3510, 32, 64, dtype, dtype, dtype};
            for (bool trans : {false, true}) {
                TilingInfo result;
                ASSERT_TRUE(RunNdTiling(trans, trans ? 1 : 0, c.n, result, 128, c.experts, c.m, 0, ge::DT_FLOAT8_E8M0,
                                        ge::FORMAT_ND, 248 * 1024, config));
                const auto& data = reinterpret_cast<const TilingData*>(result.tilingData.get())->gmmTilingData;
                EXPECT_EQ(result.tilingKey, 4U + static_cast<uint64_t>(trans));
                EXPECT_EQ(data.mmTilingData.baseM, c.tileM);
                EXPECT_EQ(data.mmTilingData.mL1, c.tileM);
                EXPECT_EQ(data.mmTilingData.nL1, 256);
                EXPECT_EQ(data.mmTilingData.baseK, 64);
            }
        }
    }
}

TEST(GroupedMatmulActivationNd, KeepsOriginalTilingForSingleAivAndLongerK)
{
    TilingInfo result;
    ASSERT_TRUE(RunNdTiling(true, 0, 256, result, 256, 3, 12987));
    EXPECT_EQ(result.tilingKey, 5U);
    EXPECT_EQ(reinterpret_cast<const TilingData*>(result.tilingData.get())->gmmTilingData.mmTilingData.baseM, 256);
    for (const auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        const NdConfig config{arch, 64, 64};
        ASSERT_TRUE(RunNdTiling(false, 1, 256, result, 128, 3, 12987, 0, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, 384 * 1024,
                                config));
        EXPECT_EQ(result.tilingKey, 4U);
    }
}

TEST(GroupedMatmulActivationBf16, RejectsInvalidAttributesAndDimensions)
{
    TilingInfo result;
    EXPECT_FALSE(RunNdTiling(false, 2, 384, result));
    EXPECT_FALSE(RunNdTiling(true, 1, 192, result));
    EXPECT_FALSE(RunNdTiling(false, 0, 384, result, 64));
    EXPECT_FALSE(RunNdTiling(true, 1, 384, result, 128, 1025));
    EXPECT_FALSE(RunNdTiling(false, 0, 384, result, 128, 0));
    EXPECT_FALSE(RunNdTiling(false, 0, 384, result, 128, 3, 0));
    EXPECT_FALSE(RunNdTiling(false, 0, 384, result, 128, (1L << 32) + 1));
    EXPECT_FALSE(RunNdTiling(false, 0, 384, result, 128, 3, 17, 1));
    EXPECT_FALSE(RunNdTiling(false, 0, 384, result, 128, 3, 17, 0, ge::DT_BF16));
    EXPECT_FALSE(RunNdTiling(true, 1, 384, result, 128, 3, 17, 0, ge::DT_FLOAT8_E8M0, ge::FORMAT_NCHW));
    // Every dimension fits in int32_t, but E*K*N does not fit in an int64_t element offset.
    constexpr int64_t largeDim = 1L << 30;
    EXPECT_FALSE(RunNdTiling(false, 0, largeDim, result, largeDim, 16));
}
} // namespace
