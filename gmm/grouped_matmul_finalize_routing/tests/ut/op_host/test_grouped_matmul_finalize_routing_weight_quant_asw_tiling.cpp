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

#include <cstdint>
#include <vector>

#include "common/include/op_host/op_const_def_transformer.h"
#include "gmm_csv_ge_parse_utils.h"
#include "tiling_case_executor.h"
#include "../../../op_host/grouped_matmul_finalize_routing_tiling.h"
#include "../../../op_host/op_tiling/arch35/grouped_matmul_finalize_routing_weight_quant_asw_tiling.h"
#include "../../../op_kernel/arch35/grouped_matmul_finalize_routing_tiling_key.h"
#include "../../../op_host/op_tiling/arch35/grouped_matmul_finalize_routing_weight_quant_checker.h"

namespace {

using Desc = gert::TilingContextPara::TensorDescription;
using Value = Ops::Transformer::AnyValue;

struct AswCaseConfig {
    int64_t m = 64;
    int64_t k = 128;
    int64_t n = 128;
    int64_t e = 2;
    int64_t outputBs = 32;
    int64_t dtypeAttr = 0;
    float sharedInputWeight = 1.0F;
    int64_t sharedInputOffset = 0;
    bool transposeX = false;
    bool transposeW = true;
    int64_t groupListType = 1;
    bool hasBias = false;
    bool hasSharedInput = false;
    int64_t sharedInputLen = 16;
    ge::DataType xDtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType wDtype = ge::DT_FLOAT4_E2M1;
    ge::Format wFormat = ge::FORMAT_FRACTAL_NZ;
    ge::DataType scaleDtype = ge::DT_FLOAT8_E8M0;
    ge::DataType biasDtype = ge::DT_BF16;
    ge::DataType pertokenScaleDtype = ge::DT_FLOAT8_E8M0;
    ge::DataType groupListDtype = ge::DT_INT64;
    ge::DataType sharedInputDtype = ge::DT_BF16;
    ge::DataType logitDtype = ge::DT_FLOAT;
    ge::DataType rowIndexDtype = ge::DT_INT64;
    ge::DataType yDtype = ge::DT_FLOAT;
    uint64_t aicNum = 24;
    uint64_t aivNum = 24;
    NpuArch npuArch = NpuArch::DAV_9201;

    // Optional overrides to test invalid shapes
    std::vector<int64_t> overrideXShape;
    std::vector<int64_t> overrideWOrigin;
    std::vector<int64_t> overrideWStorage;
    std::vector<int64_t> overrideGroupListShape;
    std::vector<int64_t> overrideScaleShape;
    std::vector<int64_t> overridePertokenScaleShape;
    std::vector<int64_t> overrideBiasShape;
    std::vector<int64_t> overrideSharedInputShape;
    std::vector<int64_t> overrideRowIndexShape;
    std::vector<int64_t> overrideLogitShape;
    std::vector<int64_t> overrideYShape;
};

optiling::GroupedMatmulFinalizeRoutingCompileInfo MakeAswCompileInfo(const AswCaseConfig& cfg)
{
    optiling::GroupedMatmulFinalizeRoutingCompileInfo info{};
    info.aicNum = cfg.aicNum;
    info.aivNum = cfg.aivNum;
    info.ubSize = 262144;
    info.l1Size = 524288;
    info.l0ASize = 65536;
    info.l0BSize = 65536;
    info.l0CSize = 262144;
    info.l2Size = 134217728;
    info.socVersion = platform_ascendc::SocVersion::ASCEND960DT;
    info.npuArch = cfg.npuArch;
    return info;
}

gert::TilingContextPara BuildAswPara(const AswCaseConfig& cfg,
                                     optiling::GroupedMatmulFinalizeRoutingCompileInfo& compileInfo)
{
    auto mk = [](const std::vector<int64_t>& ori, const std::vector<int64_t>& sto, ge::DataType dt,
                 ge::Format fmt = ge::FORMAT_ND) { return Desc(ops::ut::MakeGertStorageShape(ori, sto), dt, fmt); };
    auto mkNd = [&mk](const std::vector<int64_t>& shape, ge::DataType dt) {
        return mk(shape, shape, dt, ge::FORMAT_ND);
    };

    const int64_t c0 = (cfg.wDtype == ge::DT_FLOAT4_E2M1 || cfg.wDtype == Ops::Transformer::DT_HIFLOAT4) ? 64 : 32;
    const std::vector<int64_t> wOri =
        !cfg.overrideWOrigin.empty() ?
            cfg.overrideWOrigin :
            (cfg.transposeW ? std::vector<int64_t>{cfg.e, cfg.n, cfg.k} : std::vector<int64_t>{cfg.e, cfg.k, cfg.n});
    const std::vector<int64_t> wSto =
        !cfg.overrideWStorage.empty() ?
            cfg.overrideWStorage :
            (cfg.transposeW ? std::vector<int64_t>{cfg.e, (cfg.k + c0 - 1) / c0, (cfg.n + 15) / 16, 16, c0} :
                              std::vector<int64_t>{cfg.e, (cfg.n + c0 - 1) / c0, (cfg.k + 15) / 16, 16, c0});

    const int64_t scaleK = (cfg.k + 63) / 64;
    const int64_t scaleLast = (cfg.wDtype == Ops::Transformer::DT_HIFLOAT4) ? 1 : 2;
    const std::vector<int64_t> scaleShape = !cfg.overrideScaleShape.empty() ?
                                                cfg.overrideScaleShape :
                                                std::vector<int64_t>{cfg.e, cfg.n, scaleK, scaleLast};
    const std::vector<int64_t> ptsShape = !cfg.overridePertokenScaleShape.empty() ?
                                              cfg.overridePertokenScaleShape :
                                              std::vector<int64_t>{cfg.m, scaleK, 2};
    const std::vector<int64_t> biasShape =
        !cfg.overrideBiasShape.empty() ? cfg.overrideBiasShape :
                                         (cfg.hasBias ? std::vector<int64_t>{cfg.e, cfg.n} : std::vector<int64_t>{0});
    const std::vector<int64_t> sharedShape =
        !cfg.overrideSharedInputShape.empty() ?
            cfg.overrideSharedInputShape :
            (cfg.hasSharedInput ? std::vector<int64_t>{cfg.sharedInputLen, cfg.n} : std::vector<int64_t>{0});
    const std::vector<int64_t> rowIdxShape =
        !cfg.overrideRowIndexShape.empty() ? cfg.overrideRowIndexShape : std::vector<int64_t>{cfg.m};
    const std::vector<int64_t> logitShape =
        !cfg.overrideLogitShape.empty() ? cfg.overrideLogitShape : std::vector<int64_t>{cfg.m};
    const std::vector<int64_t> yShape =
        !cfg.overrideYShape.empty() ? cfg.overrideYShape : std::vector<int64_t>{cfg.outputBs, cfg.n};

    const std::vector<int64_t> xShape =
        !cfg.overrideXShape.empty() ? cfg.overrideXShape : std::vector<int64_t>{cfg.m, cfg.k};
    const std::vector<int64_t> groupListShape =
        !cfg.overrideGroupListShape.empty() ? cfg.overrideGroupListShape : std::vector<int64_t>{cfg.e};
    std::vector<Desc> inputs = {
        mkNd(xShape, cfg.xDtype),
        mk(wOri, wSto, cfg.wDtype, cfg.wFormat),
        mkNd(scaleShape, cfg.scaleDtype),
        mkNd(biasShape, cfg.biasDtype),
        mkNd(ptsShape, cfg.pertokenScaleDtype),
        mkNd(groupListShape, cfg.groupListDtype),
        mkNd(sharedShape, cfg.sharedInputDtype),
        mkNd(logitShape, cfg.logitDtype),
        mkNd(rowIdxShape, cfg.rowIndexDtype),
    };
    std::vector<Desc> outputs = {mkNd(yShape, cfg.yDtype)};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"dtype", Value::CreateFrom<int64_t>(cfg.dtypeAttr)},
        {"shared_input_weight", Value::CreateFrom<float>(cfg.sharedInputWeight)},
        {"shared_input_offset", Value::CreateFrom<int64_t>(cfg.sharedInputOffset)},
        {"transpose_x", Value::CreateFrom<bool>(cfg.transposeX)},
        {"transpose_w", Value::CreateFrom<bool>(cfg.transposeW)},
        {"output_bs", Value::CreateFrom<int64_t>(cfg.outputBs)},
        {"group_list_type", Value::CreateFrom<int64_t>(cfg.groupListType)},
        {"tuning_config", Value::CreateFrom<std::vector<int64_t>>({})},
    };
    return gert::TilingContextPara("GroupedMatmulFinalizeRouting", inputs, outputs, attrs, &compileInfo, "Ascend960DT",
                                   static_cast<uint32_t>(cfg.aicNum), static_cast<uint32_t>(compileInfo.ubSize));
}

void ExpectAswTiling(const AswCaseConfig& cfg, bool expectSuccess, uint64_t expectTilingKey = 0UL,
                     optiling::QuantMode expectBQuantMode = optiling::QuantMode::MX_PERGROUP_MODE,
                     int32_t expectBaseM = 256, int32_t expectMxTypePara = 0)
{
    auto compileInfo = MakeAswCompileInfo(cfg);
    auto para = BuildAswPara(cfg, compileInfo);
    if (!expectSuccess) {
        ExecuteTestCase(para, ge::GRAPH_FAILED);
        return;
    }
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, expectTilingKey);
    ASSERT_EQ(info.tilingDataSize, sizeof(GMMFinalizeRoutingArch35Tiling::GMMFinalizeRoutingTilingData));
    const auto* td =
        reinterpret_cast<const GMMFinalizeRoutingArch35Tiling::GMMFinalizeRoutingTilingData*>(info.tilingData.get());
    ASSERT_NE(td, nullptr);
    EXPECT_EQ(td->gmmFinalizeRoutingDataParams.groupNum, static_cast<uint32_t>(cfg.e));
    EXPECT_EQ(td->gmmFinalizeRoutingDataParams.batch, static_cast<uint32_t>(cfg.outputBs));
    EXPECT_EQ(td->gmmFinalizeRoutingDataParams.aQuantMode,
              static_cast<uint32_t>(optiling::QuantMode::MX_PERGROUP_MODE));
    EXPECT_EQ(td->gmmFinalizeRoutingDataParams.bQuantMode, static_cast<uint32_t>(expectBQuantMode));
    EXPECT_EQ(td->gmmFinalizeRoutingDataParams.hasBias, cfg.hasBias ? 1U : 0U);
    EXPECT_EQ(td->gmmFinalizeRoutingDataParams.groupListType, static_cast<uint8_t>(cfg.groupListType));
    EXPECT_EQ(td->gmmFinalizeRoutingDataParams.sharedInputOffset,
              cfg.hasSharedInput ? static_cast<uint32_t>(cfg.sharedInputOffset) : 0U);
    EXPECT_EQ(td->gmmFinalizeRoutingDataParams.sharedInputLen,
              cfg.hasSharedInput ? static_cast<uint32_t>(cfg.sharedInputLen) : 0U);
    EXPECT_EQ(td->matmulTiling.baseM, expectBaseM);
    if (expectMxTypePara != 0) {
        EXPECT_EQ(td->matmulTiling.mxTypePara, expectMxTypePara);
    }
}

TEST(GMMFRWeightQuantAswTilingUT, ValidMxFp8Fp4AndHif4Cases)
{
    using namespace GMMFinalizeRoutingArch35Tiling;
    using namespace optiling::GmmConstant;
    const uint64_t expectedKey = GET_TPL_TILING_KEY(0UL, 1UL, 0UL, 0UL);
    const int32_t expectedFp8Fp4MxTypePara = (SCALER_FACTOR_DEFAULT << SCALER_FACTOR_N_BIT) +
                                             (SCALER_FACTOR_DEFAULT << SCALER_FACTOR_M_BIT) +
                                             (8 << SCALER_FACTOR_B_BIT) + 8;
    const int32_t expectedFp8Hif4MxTypePara = (SCALER_FACTOR_DEFAULT << SCALER_FACTOR_N_BIT) +
                                              (SCALER_FACTOR_DEFAULT << SCALER_FACTOR_M_BIT) +
                                              (4 << SCALER_FACTOR_B_BIT) + 4;

    // Basic MX-FP8 x FP4 without bias / shared_input
    AswCaseConfig cfg;
    ExpectAswTiling(cfg, true, expectedKey, optiling::QuantMode::MX_PERGROUP_MODE, 256, expectedFp8Fp4MxTypePara);

    // MX-FP8 x FP4 with bias (baseM = 240) and shared_input and groupListType = 0
    AswCaseConfig cfgBias = cfg;
    cfgBias.hasBias = true;
    cfgBias.hasSharedInput = true;
    cfgBias.sharedInputOffset = 4;
    cfgBias.sharedInputLen = 16;
    cfgBias.groupListType = 0;
    ExpectAswTiling(cfgBias, true, expectedKey, optiling::QuantMode::MX_PERGROUP_MODE, 240, expectedFp8Fp4MxTypePara);

    // MX-FP8 x HiF4 on DAV_9202 (distinct bQuantMode=HIF4_PERGROUP_MODE, mxTypePara, and baseM=256)
    AswCaseConfig cfgHif4 = cfg;
    cfgHif4.npuArch = NpuArch::DAV_9202;
    cfgHif4.wDtype = Ops::Transformer::DT_HIFLOAT4;
    cfgHif4.scaleDtype = Ops::Transformer::DT_HIFLOAT4_SCALE;
    cfgHif4.hasBias = true;
    ExpectAswTiling(cfgHif4, true, expectedKey, optiling::QuantMode::HIF4_PERGROUP_MODE, 256,
                    expectedFp8Hif4MxTypePara);
}

TEST(GMMFRWeightQuantAswTilingUT, InvalidDtypeAndAttrsCases)
{
    // Unsupported dtype combo (FP8_E5M2 x FP4)
    {
        AswCaseConfig cfg;
        cfg.xDtype = ge::DT_FLOAT8_E5M2;
        ExpectAswTiling(cfg, false);
    }
    // Invalid group_list_type
    {
        AswCaseConfig cfg;
        cfg.groupListType = 2;
        ExpectAswTiling(cfg, false);
    }
    // Invalid output dtype attr (not 0)
    {
        AswCaseConfig cfg;
        cfg.dtypeAttr = 2;
        ExpectAswTiling(cfg, false);
    }
    // Invalid transpose_x = true
    {
        AswCaseConfig cfg;
        cfg.transposeX = true;
        ExpectAswTiling(cfg, false);
    }
    // Invalid transpose_w = false
    {
        AswCaseConfig cfg;
        cfg.transposeW = false;
        ExpectAswTiling(cfg, false);
    }
    // Invalid bias dtype
    {
        AswCaseConfig cfg;
        cfg.hasBias = true;
        cfg.biasDtype = ge::DT_FLOAT;
        ExpectAswTiling(cfg, false);
    }
    // Invalid pertoken_scale dtype
    {
        AswCaseConfig cfg;
        cfg.pertokenScaleDtype = ge::DT_FLOAT;
        ExpectAswTiling(cfg, false);
    }
    // Invalid weight format (ND instead of FRACTAL_NZ)
    {
        AswCaseConfig cfg;
        cfg.wFormat = ge::FORMAT_ND;
        ExpectAswTiling(cfg, false);
    }
    // Invalid common input dtypes: group_list, shared_input, logit, row_index
    {
        AswCaseConfig cfg;
        cfg.groupListDtype = ge::DT_INT32;
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.hasSharedInput = true;
        cfg.sharedInputDtype = ge::DT_FLOAT;
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.logitDtype = ge::DT_BF16;
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.rowIndexDtype = ge::DT_INT32;
        ExpectAswTiling(cfg, false);
    }
}

TEST(GMMFRWeightQuantAswTilingUT, InvalidShapesSharedInputAndCoreNumCases)
{
    // K not aligned to 32
    {
        AswCaseConfig cfg;
        cfg.k = 48;
        ExpectAswTiling(cfg, false);
    }
    // N not aligned to 32
    {
        AswCaseConfig cfg;
        cfg.n = 48;
        ExpectAswTiling(cfg, false);
    }
    // Weight storage shape mismatch
    {
        AswCaseConfig cfg;
        cfg.overrideWStorage = {2, 2, 4, 16, 64};
        ExpectAswTiling(cfg, false);
    }
    // Weight origin shape dim mismatch
    {
        AswCaseConfig cfg;
        cfg.overrideWOrigin = {2, 128, 64};
        ExpectAswTiling(cfg, false);
    }
    // Bias shape mismatch
    {
        AswCaseConfig cfg;
        cfg.hasBias = true;
        cfg.overrideBiasShape = {2, 64};
        ExpectAswTiling(cfg, false);
    }
    // Scale shape mismatch
    {
        AswCaseConfig cfg;
        cfg.overrideScaleShape = {2, 128, 1, 2};
        ExpectAswTiling(cfg, false);
    }
    // Pertoken scale shape mismatch
    {
        AswCaseConfig cfg;
        cfg.overridePertokenScaleShape = {64, 1, 2};
        ExpectAswTiling(cfg, false);
    }
    // Y shape mismatch
    {
        AswCaseConfig cfg;
        cfg.overrideYShape = {16, 128};
        ExpectAswTiling(cfg, false);
    }
    // row_index / logit shape mismatch and invalid output_bs
    {
        AswCaseConfig cfg;
        cfg.overrideRowIndexShape = {32};
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.overrideLogitShape = {32};
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.outputBs = 128; // > m (64)
        ExpectAswTiling(cfg, false);
    }
    // Shared input invalid offset / len / shape
    {
        AswCaseConfig cfg;
        cfg.hasSharedInput = true;
        cfg.sharedInputOffset = -1;
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.hasSharedInput = true;
        cfg.sharedInputOffset = 40; // > outputBs (32)
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.hasSharedInput = true;
        cfg.sharedInputLen = 40; // > outputBs (32)
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.hasSharedInput = true;
        cfg.sharedInputOffset = 24;
        cfg.sharedInputLen = 16; // 24 + 16 > 32
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.hasSharedInput = true;
        cfg.overrideSharedInputShape = {16, 64}; // N mismatch
        ExpectAswTiling(cfg, false);
    }
    // Invalid x/weight/group_list dims and group count limit
    {
        AswCaseConfig cfg;
        cfg.overrideXShape = {64};
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.overrideWOrigin = {2, 128};
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.overrideGroupListShape = {2, 1};
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.e = 1025;
        ExpectAswTiling(cfg, false);
    }
    // row_index rank mismatch, negative output_bs
    {
        AswCaseConfig cfg;
        cfg.overrideRowIndexShape = {64, 1};
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.overrideLogitShape = {64, 1};
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.outputBs = -1;
        ExpectAswTiling(cfg, false);
    }
    // Invalid core num (0 or wrong aic:aiv ratio)
    {
        AswCaseConfig cfg;
        cfg.aicNum = 0;
        ExpectAswTiling(cfg, false);
    }
    {
        AswCaseConfig cfg;
        cfg.aicNum = 24;
        cfg.aivNum = 48; // DAV_9201 expects 1:1
        ExpectAswTiling(cfg, false);
    }
}

} // namespace

TEST(GroupedMatmulFinalizeRoutingWeightQuantChecker, RejectsUnsupportedGroupListType)
{
    optiling::GQmmInputInfo inputs{};
    inputs.aDtype = ge::DT_FLOAT8_E4M3FN;
    inputs.bDtype = ge::DT_FLOAT4_E2M1;
    inputs.scaleDtype = ge::DT_FLOAT8_E8M0;
    inputs.groupListType = 2;
    optiling::GMMFRTilingTools::GMMFRExtraInfo extra{};
    optiling::GMMFinalizeRoutingWeightQuantChecker::GMMFinalizeRoutingWeightQuantChecker checker(nullptr, inputs,
                                                                                                 extra);
    EXPECT_EQ(checker.CheckGroupedMatmulFinalizeRoutingWeightQuant(NpuArch::DAV_9201, 24, 24), ge::GRAPH_FAILED);
}
