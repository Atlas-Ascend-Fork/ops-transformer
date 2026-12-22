/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "../../../op_host/partial_rotary_mul_quant_tiling.h"
#include "common/include/op_host/op_const_def_transformer.h"
#include "securec.h"
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

using namespace std;

namespace {
constexpr uint64_t kCoreNum = 40;
constexpr uint64_t kUbSize = 196608;
constexpr size_t kWorkspaceSize = 16 * 1024 * 1024;

constexpr const char* kSoc950 = "Ascend950";
constexpr const char* kSoc960Dt = "Ascend960DT";
constexpr const char* kSoc960Pr = "Ascend960PR";

struct PartialRotaryMulQuantCase {
    string socVersion = kSoc950;
    uint64_t coreNum = kCoreNum;
    uint64_t ubSize = kUbSize;
    vector<int64_t> xShape{2, 8, 4, 64};
    vector<int64_t> cosShape{2, 8, 4, 64};
    vector<int64_t> sinShape;
    vector<int64_t> yShape;
    vector<int64_t> yScaleShape;
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType cosDtype = ge::DT_FLOAT16;
    ge::DataType sinDtype = ge::DT_FLOAT16;
    ge::DataType yType = Ops::Transformer::DT_HIFLOAT8;
    ge::DataType yScaleType = ge::DT_FLOAT;
    int64_t yDtype = 0;
    int64_t quantMode = 0;
    string roundMode = "round";
    int64_t axis = -1;
    int64_t rotaryMode = 0;
    vector<int64_t> partialSlice{0, 64};
    // Attributes are appended positionally: y_dtype, quant_mode, round_mode, axis, rotary_mode,
    // partial_slice. A smaller count omits trailing attributes, matching optional attributes in IR.
    size_t attrCount = 6;
    bool withScale = false;
    ge::DataType scaleDtype = ge::DT_FLOAT;
    vector<int64_t> scaleShape{1};
};

gert::StorageShape MakeStorageShape(const vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

vector<int64_t> DefaultYScaleShape(const PartialRotaryMulQuantCase& cfg)
{
    if (cfg.yDtype == 1 && cfg.xShape.size() >= 4) {
        int64_t d = cfg.xShape.back();
        int64_t groups = d > 0 ? (d + 63) / 64 : d;
        return {cfg.xShape[0], cfg.xShape[1], cfg.xShape[2], groups, 1};
    }
    return {0};
}

gert::TilingContextPara BuildTilingPara(const PartialRotaryMulQuantCase& cfg)
{
    static optiling::QuantRotaryPositionEmbeddingCompileInfo compileInfo = {40, kUbSize, Ops::Base::DAV_3510};

    const vector<int64_t>& yShape = cfg.yShape.empty() ? cfg.xShape : cfg.yShape;
    const vector<int64_t>& sinShape = cfg.sinShape.empty() ? cfg.cosShape : cfg.sinShape;
    const vector<int64_t> yScaleShape = cfg.yScaleShape.empty() ? DefaultYScaleShape(cfg) : cfg.yScaleShape;

    vector<gert::TilingContextPara::TensorDescription> inputs = {
        {MakeStorageShape(cfg.xShape), cfg.xDtype, ge::FORMAT_ND},
        {MakeStorageShape(cfg.cosShape), cfg.cosDtype, ge::FORMAT_ND},
        {MakeStorageShape(sinShape), cfg.sinDtype, ge::FORMAT_ND},
    };
    if (cfg.withScale) {
        inputs.emplace_back(MakeStorageShape(cfg.scaleShape), cfg.scaleDtype, ge::FORMAT_ND);
    }
    vector<gert::TilingContextPara::TensorDescription> outputs = {
        {MakeStorageShape(yShape), cfg.yType, ge::FORMAT_ND},
        {MakeStorageShape(yScaleShape), cfg.yScaleType, ge::FORMAT_ND},
    };

    vector<gert::TilingContextPara::OpAttr> attrs;
    if (cfg.attrCount > 0) {
        attrs.emplace_back("y_dtype", Ops::Transformer::AnyValue::CreateFrom<int64_t>(cfg.yDtype));
    }
    if (cfg.attrCount > 1) {
        attrs.emplace_back("quant_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(cfg.quantMode));
    }
    if (cfg.attrCount > 2) {
        attrs.emplace_back("round_mode", Ops::Transformer::AnyValue::CreateFrom<string>(cfg.roundMode));
    }
    if (cfg.attrCount > 3) {
        attrs.emplace_back("axis", Ops::Transformer::AnyValue::CreateFrom<int64_t>(cfg.axis));
    }
    if (cfg.attrCount > 4) {
        attrs.emplace_back("rotary_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(cfg.rotaryMode));
    }
    if (cfg.attrCount > 5) {
        attrs.emplace_back("partial_slice", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(cfg.partialSlice));
    }

    return gert::TilingContextPara("PartialRotaryMulQuant", inputs, outputs, attrs, &compileInfo, cfg.socVersion,
                                   cfg.coreNum, cfg.ubSize);
}

PartialRotaryMulQuantCase MakeCase(vector<int64_t> xShape, vector<int64_t> cosShape, vector<int64_t> slice = {0, 64},
                                   int64_t rotaryMode = 0, const string& roundMode = "round",
                                   ge::DataType dtype = ge::DT_FLOAT16, const string& socVersion = kSoc950)
{
    PartialRotaryMulQuantCase cfg;
    cfg.socVersion = socVersion;
    cfg.xShape = std::move(xShape);
    cfg.cosShape = std::move(cosShape);
    cfg.xDtype = dtype;
    cfg.cosDtype = dtype;
    cfg.sinDtype = dtype;
    cfg.rotaryMode = rotaryMode;
    cfg.roundMode = roundMode;
    cfg.partialSlice = std::move(slice);
    return cfg;
}

PartialRotaryMulQuantCase MakeHiF4Case(vector<int64_t> xShape, vector<int64_t> cosShape,
                                       vector<int64_t> slice = {0, 64}, int64_t rotaryMode = 0,
                                       ge::DataType dtype = ge::DT_FLOAT16, const string& socVersion = kSoc960Dt)
{
    auto cfg =
        MakeCase(std::move(xShape), std::move(cosShape), std::move(slice), rotaryMode, "round", dtype, socVersion);
    cfg.yDtype = 1;
    cfg.yType = Ops::Transformer::DT_HIFLOAT4;
    cfg.yScaleType = Ops::Transformer::DT_HIFLOAT4_SCALE;
    return cfg;
}

void ExpectSuccess(const PartialRotaryMulQuantCase& cfg, uint64_t expectedTilingKey,
                   uint64_t expectedWorkspace = kWorkspaceSize, uint64_t expectedBlockNum = 0)
{
    auto para = BuildTilingPara(cfg);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, expectedTilingKey);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], expectedWorkspace);
    EXPECT_GT(info.blockNum, 0U);
    if (expectedBlockNum != 0) {
        EXPECT_EQ(info.blockNum, expectedBlockNum);
    }
}

void ExpectFailure(const PartialRotaryMulQuantCase& cfg)
{
    auto para = BuildTilingPara(cfg);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

const vector<int64_t> X_SHAPE{2, 128, 4, 128};
const vector<int64_t> FULL_BROADCAST{1, 1, 1, 128};
const vector<int64_t> HEAD_BROADCAST{2, 128, 1, 128};

gert::TilingContextPara BuildScaleAlgCase(bool hif4, const vector<int64_t>& trigShape, ge::DataType dtype,
                                          const string& soc, bool noRope = false)
{
    const vector<int64_t> slice{0, noRope ? 0 : X_SHAPE.back()};
    auto cfg = hif4 ? MakeHiF4Case(X_SHAPE, trigShape, slice, 0, dtype, soc) :
                      MakeCase(X_SHAPE, trigShape, slice, 0, "round", dtype, soc);
    cfg.withScale = true;
    return BuildTilingPara(cfg);
}

void AddScaleAlg(gert::TilingContextPara& param, int64_t alg)
{
    param.attrs_.emplace_back("scale_alg", Ops::Transformer::AnyValue::CreateFrom<int64_t>(alg));
}

void CheckScaleAlg(const gert::TilingContextPara& param, int64_t key, int64_t expected)
{
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(param, result));
    ASSERT_EQ(result.tilingKey, key);
    optiling::QuantRopeRegbaseTilingData layout;
    ASSERT_EQ(result.tilingDataSize, layout.GetDataSize());
    // The last int64_t in the serialized tiling buffer is scaleAlg.
    int64_t actual = -1;
    ASSERT_GE(result.tilingDataSize, sizeof(actual));
    const size_t offset = result.tilingDataSize - sizeof(actual);
    ASSERT_EQ(memcpy_s(&actual, sizeof(actual), result.tilingData.get() + offset, sizeof(actual)), EOK);
    EXPECT_EQ(actual, expected);
}
} // namespace

class PartialRotaryMulQuantTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "PartialRotaryMulQuantTiling SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "PartialRotaryMulQuantTiling TearDown" << endl;
    }
};

// ==================== NoRope (HiFloat8) ====================

TEST_F(PartialRotaryMulQuantTiling, no_rope_fp16_round_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 0});
    ExpectSuccess(cfg, 30050, 0);
}

TEST_F(PartialRotaryMulQuantTiling, no_rope_fp32_round_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 0}, 0, "round", ge::DT_FLOAT);
    ExpectSuccess(cfg, 30050, 0);
}

TEST_F(PartialRotaryMulQuantTiling, no_rope_bf16_round_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 0}, 0, "round", ge::DT_BF16);
    ExpectSuccess(cfg, 30050, 0);
}

TEST_F(PartialRotaryMulQuantTiling, no_rope_hybrid_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 0}, 0, "hybrid");
    ExpectSuccess(cfg, 40050, 0);
}

TEST_F(PartialRotaryMulQuantTiling, no_rope_equal_nonzero_slice_odd_d_950)
{
    auto cfg = MakeCase({2, 8, 4, 63}, {2, 8, 4, 63}, {16, 16});
    ExpectSuccess(cfg, 30050, 0);
}

TEST_F(PartialRotaryMulQuantTiling, no_rope_omitted_slice_attr_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 0});
    cfg.attrCount = 5;
    ExpectSuccess(cfg, 30050, 0);
}

TEST_F(PartialRotaryMulQuantTiling, no_rope_empty_slice_list_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {});
    ExpectSuccess(cfg, 30050, 0);
}

TEST_F(PartialRotaryMulQuantTiling, no_rope_missing_trailing_attrs_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 0});
    cfg.attrCount = 1;
    ExpectSuccess(cfg, 30050, 0);
}

TEST_F(PartialRotaryMulQuantTiling, no_rope_with_scale_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 0});
    cfg.withScale = true;
    ExpectSuccess(cfg, 30050, 0);
}

TEST_F(PartialRotaryMulQuantTiling, no_rope_ub_scale_buffer_boundary_failed_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 0});
    cfg.ubSize = 32;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, no_rope_ub_tile_empty_failed_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 0});
    cfg.ubSize = 64;
    ExpectFailure(cfg);
}

// ==================== AAndB (NO_BROADCAST / BROADCAST_BSN) ====================

TEST_F(PartialRotaryMulQuantTiling, aandb_no_broadcast_fp16_round_950)
{
    auto cfg = MakeCase({2, 8, 4, 128}, {2, 8, 4, 128}, {0, 128});
    ExpectSuccess(cfg, 30040);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_broadcast_bsn_bf16_round_950)
{
    auto cfg = MakeCase({2, 8, 4, 128}, {1, 1, 1, 128}, {0, 128}, 0, "round", ge::DT_BF16);
    ExpectSuccess(cfg, 30041);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_round_mode_empty_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64}, 0, "");
    ExpectSuccess(cfg, 30040);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_no_broadcast_fp32_hybrid_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64}, 2, "hybrid", ge::DT_FLOAT);
    ExpectSuccess(cfg, 40040);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_broadcast_bsn_fp16_hybrid_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {1, 1, 1, 64}, {0, 64}, 3, "hybrid");
    ExpectSuccess(cfg, 40041);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_no_broadcast_hif4_fp16_960dt)
{
    auto cfg = MakeHiF4Case({2, 8, 4, 128}, {2, 8, 4, 128}, {0, 128});
    ExpectSuccess(cfg, 20040);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_broadcast_bsn_hif4_fp32_960pr)
{
    auto cfg = MakeHiF4Case({2, 8, 4, 64}, {1, 1, 1, 64}, {0, 64}, 1, ge::DT_FLOAT, kSoc960Pr);
    ExpectSuccess(cfg, 20041);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_hif4_omitted_slice_960dt)
{
    auto cfg = MakeHiF4Case({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 0});
    cfg.attrCount = 5;
    ExpectSuccess(cfg, 20040);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_no_broadcast_hif8_960pr)
{
    auto cfg = MakeCase({2, 8, 4, 128}, {2, 8, 4, 128}, {0, 128}, 0, "round", ge::DT_FLOAT16, kSoc960Pr);
    ExpectSuccess(cfg, 30040);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_broadcast_bsn_hif8_960dt)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {1, 1, 1, 64}, {0, 64}, 1, "round", ge::DT_BF16, kSoc960Dt);
    ExpectSuccess(cfg, 30041);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_hif8_ub_too_small_failed_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.ubSize = 64;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_hif4_ub_too_small_failed_960dt)
{
    auto cfg = MakeHiF4Case({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64}, 1);
    cfg.ubSize = 256;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_hif4_d_not_64_multiple_failed_960dt)
{
    auto cfg = MakeHiF4Case({2, 8, 4, 96}, {2, 8, 4, 96}, {0, 96});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_hif4_slice_start_unaligned_failed_960dt)
{
    auto cfg = MakeHiF4Case({2, 8, 4, 128}, {2, 8, 4, 96}, {32, 128});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_hif4_slice_end_not_d_failed_960dt)
{
    auto cfg = MakeHiF4Case({2, 8, 4, 128}, {2, 8, 4, 64}, {0, 64});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_hif4_quarter_unsupported_failed_960dt)
{
    auto cfg = MakeHiF4Case({2, 8, 4, 128}, {2, 8, 4, 128}, {0, 128}, 2);
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, aandb_hif4_bsnd_layout_failed_960dt)
{
    auto cfg = MakeHiF4Case({2, 8, 4, 128}, {1, 8, 1, 128}, {0, 128});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, mc62_arch_unsupported_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64}, 0, "round", ge::DT_FLOAT16, "MC62");
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, non_regbase_arch_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64}, 0, "round", ge::DT_FLOAT16, "Ascend910B");
    ExpectFailure(cfg);
}

// ==================== AB (SBND) ====================

TEST_F(PartialRotaryMulQuantTiling, ab_sbnd_cosb1_fp16_round_950)
{
    auto cfg = MakeCase({4, 2, 8, 128}, {4, 1, 1, 128}, {0, 128});
    ExpectSuccess(cfg, 30030);
}

TEST_F(PartialRotaryMulQuantTiling, ab_sbnd_cosb_b_fp32_round_950)
{
    auto cfg = MakeCase({64, 2, 8, 128}, {64, 2, 1, 128}, {0, 128}, 0, "round", ge::DT_FLOAT);
    ExpectSuccess(cfg, 30030);
}

TEST_F(PartialRotaryMulQuantTiling, ab_sbnd_hybrid_fp32_950)
{
    auto cfg = MakeCase({4, 2, 8, 64}, {4, 2, 1, 64}, {0, 64}, 3, "hybrid", ge::DT_FLOAT);
    ExpectSuccess(cfg, 40030);
}

TEST_F(PartialRotaryMulQuantTiling, ab_sbnd_quarter_fp16_960pr)
{
    auto cfg = MakeCase({8, 2, 4, 128}, {8, 1, 1, 128}, {0, 128}, 2, "round", ge::DT_FLOAT16, kSoc960Pr);
    ExpectSuccess(cfg, 30030);
}

TEST_F(PartialRotaryMulQuantTiling, ab_sbnd_hif4_fp16_960dt)
{
    auto cfg = MakeHiF4Case({2, 4, 8, 128}, {2, 4, 1, 128}, {0, 128});
    ExpectSuccess(cfg, 20030);
}

TEST_F(PartialRotaryMulQuantTiling, ab_sbnd_hif4_fp32_960pr)
{
    auto cfg = MakeHiF4Case({2, 4, 8, 64}, {2, 4, 1, 64}, {0, 64}, 1, ge::DT_FLOAT, kSoc960Pr);
    ExpectSuccess(cfg, 20030);
}

TEST_F(PartialRotaryMulQuantTiling, ab_sbnd_hif8_ub_too_small_failed_950)
{
    auto cfg = MakeCase({4, 2, 8, 64}, {4, 1, 1, 64}, {0, 64});
    cfg.ubSize = 64;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, ab_sbnd_hif4_ub_too_small_failed_960dt)
{
    auto cfg = MakeHiF4Case({2, 4, 8, 64}, {2, 4, 1, 64}, {0, 64}, 1);
    cfg.ubSize = 128;
    ExpectFailure(cfg);
}

// ==================== ABAAndBA (BNSD) ====================

TEST_F(PartialRotaryMulQuantTiling, aba_bnsd_fp16_round_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 1, 4, 64}, {0, 64});
    ExpectSuccess(cfg, 30010);
}

TEST_F(PartialRotaryMulQuantTiling, ba_bnsd_fp16_round_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {1, 1, 4, 64}, {0, 64});
    ExpectSuccess(cfg, 30011);
}

TEST_F(PartialRotaryMulQuantTiling, ba_bnsd_fp32_hybrid_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {1, 1, 4, 64}, {0, 64}, 1, "hybrid", ge::DT_FLOAT);
    ExpectSuccess(cfg, 40011);
}

TEST_F(PartialRotaryMulQuantTiling, aba_bnsd_bf16_hybrid_950)
{
    auto cfg = MakeCase({2, 8, 4, 128}, {2, 1, 4, 128}, {0, 128}, 2, "hybrid", ge::DT_BF16);
    ExpectSuccess(cfg, 40010);
}

TEST_F(PartialRotaryMulQuantTiling, ba_bnsd_1snd_fp16_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {1, 8, 4, 64}, {0, 64});
    ExpectSuccess(cfg, 30011);
}

TEST_F(PartialRotaryMulQuantTiling, aba_splitcore_b_divisible_950)
{
    auto cfg = MakeCase({40, 2, 2, 64}, {40, 1, 2, 64}, {0, 64});
    ExpectSuccess(cfg, 30010, kWorkspaceSize, 40);
}

TEST_F(PartialRotaryMulQuantTiling, ba_splitcore_s_divisible_950)
{
    auto cfg = MakeCase({2, 4, 40, 64}, {1, 1, 40, 64}, {0, 64});
    ExpectSuccess(cfg, 30011, kWorkspaceSize, 40);
}

TEST_F(PartialRotaryMulQuantTiling, aba_splitcore_general_else_950)
{
    auto cfg = MakeCase({3, 4, 20, 64}, {3, 1, 20, 64}, {0, 64});
    ExpectSuccess(cfg, 30010, kWorkspaceSize, 40);
}

TEST_F(PartialRotaryMulQuantTiling, aba_splitcore_general_b_branch_950)
{
    auto cfg = MakeCase({2, 4, 3, 64}, {2, 1, 3, 64}, {0, 64});
    ExpectSuccess(cfg, 30010, kWorkspaceSize, 6);
}

TEST_F(PartialRotaryMulQuantTiling, aba_bnsd_ub_too_small_failed_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 1, 4, 64}, {0, 64});
    cfg.ubSize = 256;
    ExpectFailure(cfg);
}

// ==================== BAB (BSND, cosB=1) ====================

TEST_F(PartialRotaryMulQuantTiling, bab_bsnd_fp16_round_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {1, 8, 1, 64}, {0, 64});
    ExpectSuccess(cfg, 30020);
}

TEST_F(PartialRotaryMulQuantTiling, bab_bsnd_fp32_hybrid_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {1, 8, 1, 64}, {0, 64}, 0, "hybrid", ge::DT_FLOAT);
    ExpectSuccess(cfg, 40020);
}

TEST_F(PartialRotaryMulQuantTiling, bab_bsnd_n_large_fp16_950)
{
    auto cfg = MakeCase({2, 8, 301, 64}, {1, 8, 1, 64}, {0, 64});
    ExpectSuccess(cfg, 30020);
}

TEST_F(PartialRotaryMulQuantTiling, bab_bsnd_splitcore_else_branch_950)
{
    auto cfg = MakeCase({3, 14, 1, 64}, {1, 14, 1, 64}, {0, 64});
    cfg.ubSize = 1536;
    ExpectSuccess(cfg, 30020, kWorkspaceSize, 28);
}

TEST_F(PartialRotaryMulQuantTiling, bab_bsnd_ub_too_small_failed_950)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {1, 8, 1, 64}, {0, 64});
    cfg.ubSize = 512;
    ExpectFailure(cfg);
}

// ==================== Common attribute / shape validation ====================

TEST_F(PartialRotaryMulQuantTiling, invalid_x_dtype_failed)
{
    auto cfg = MakeCase({2, 128, 4, 128}, {2, 128, 4, 128}, {0, 128}, 0, "round", ge::DT_INT32);
    cfg.yShape = {2, 128, 4, 128};
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, dtype_mismatch_cos_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.cosDtype = ge::DT_FLOAT;
    cfg.sinDtype = ge::DT_FLOAT;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, dtype_mismatch_sin_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.sinDtype = ge::DT_FLOAT;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, y_dtype_mismatch_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.yType = ge::DT_FLOAT16;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, y_scale_dtype_mismatch_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.yScaleType = ge::DT_FLOAT16;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, hif4_y_scale_dtype_mismatch_failed_960dt)
{
    auto cfg = MakeHiF4Case({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.yScaleType = ge::DT_FLOAT;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, y_scale_shape_wrong_hif8_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.yScaleShape = {1};
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, y_scale_dim_wrong_hif4_failed_960dt)
{
    auto cfg = MakeHiF4Case({2, 8, 4, 128}, {2, 8, 4, 128}, {0, 128});
    cfg.yScaleShape = {2, 8, 4, 2};
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, invalid_y_dtype_attr_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.yDtype = 2;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, invalid_rotary_mode_negative_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.rotaryMode = -1;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, invalid_rotary_mode_too_large_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.rotaryMode = 4;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, partial_slice_one_element_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, partial_slice_three_elements_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64, 128});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, partial_slice_negative_start_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {-1, 64});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, partial_slice_start_gt_end_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {64, 32});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, partial_slice_end_gt_d_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 128});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, hif4_empty_slice_failed_960dt)
{
    auto cfg = MakeHiF4Case({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 0});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, cos_last_dim_mismatch_slice_failed)
{
    auto cfg = MakeCase({2, 8, 4, 128}, {2, 8, 4, 96}, {0, 128});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, x_dim_not_4_failed)
{
    auto cfg = MakeCase({8, 4, 64}, {1, 1, 1, 64}, {0, 64});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, cos_dim_not_4_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {8, 4, 64}, {0, 64});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, sin_dim_not_4_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.sinShape = {8, 4, 64};
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, y_dim_not_4_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.yShape = {8, 4, 64};
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, x_y_shape_mismatch_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.yShape = {2, 8, 4, 128};
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, cos_sin_shape_mismatch_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.sinShape = {1, 1, 1, 64};
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, shape_not_broadcastable_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {3, 5, 1, 64}, {0, 64});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, x_zero_dim_failed)
{
    auto cfg = MakeCase({2, 0, 4, 64}, {2, 0, 4, 64}, {0, 64});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, cos_zero_dim_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 0, 1, 64}, {0, 64});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, d_too_large_failed)
{
    auto cfg = MakeCase({1, 1, 1, 1025}, {1, 1, 1, 1025}, {0, 1025});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, d_odd_half_failed)
{
    auto cfg = MakeCase({1, 1, 1, 63}, {1, 1, 1, 63}, {0, 63});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, d_not_mult4_quarter_failed)
{
    auto cfg = MakeCase({1, 1, 1, 66}, {1, 1, 1, 66}, {0, 66}, 2);
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, slice_length_odd_hif8_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 63}, {1, 64});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, slice_length_not_mult4_quarter_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 62}, {2, 64}, 2);
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, hif8_slice_end_not_d_failed)
{
    auto cfg = MakeCase({2, 8, 4, 128}, {2, 8, 4, 64}, {0, 64});
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, hif8_round_mode_invalid_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64}, 0, "nearest");
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, hif8_scale_dtype_invalid_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.withScale = true;
    cfg.scaleDtype = ge::DT_FLOAT16;
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, hif8_scale_shape_invalid_failed)
{
    auto cfg = MakeCase({2, 8, 4, 64}, {2, 8, 4, 64}, {0, 64});
    cfg.withScale = true;
    cfg.scaleShape = {2};
    ExpectFailure(cfg);
}

TEST_F(PartialRotaryMulQuantTiling, Hif4Layouts)
{
    for (const auto& [shape, key] :
         vector<pair<vector<int64_t>, int64_t>>{{HEAD_BROADCAST, 20030}, {X_SHAPE, 20040}, {FULL_BROADCAST, 20041}}) {
        SCOPED_TRACE(key);
        auto legacy = BuildScaleAlgCase(true, shape, ge::DT_FLOAT16, kSoc960Dt);
        CheckScaleAlg(legacy, key, 0);
        for (int64_t alg : {0, 1}) {
            auto param = legacy;
            AddScaleAlg(param, alg);
            CheckScaleAlg(param, key, alg);
        }
    }
}

TEST_F(PartialRotaryMulQuantTiling, Hif4InvalidScaleAlg)
{
    for (int64_t alg : {-1, 2}) {
        auto param = BuildScaleAlgCase(true, FULL_BROADCAST, ge::DT_FLOAT16, kSoc960Dt);
        AddScaleAlg(param, alg);
        ExecuteTestCase(param, ge::GRAPH_FAILED);
    }
}

TEST_F(PartialRotaryMulQuantTiling, Hif8ScaleAlg)
{
    for (const auto& soc : {kSoc950, kSoc960Dt, kSoc960Pr}) {
        SCOPED_TRACE(soc);
        for (bool noRope : {false, true}) {
            auto legacy = BuildScaleAlgCase(false, FULL_BROADCAST, ge::DT_FLOAT16, soc, noRope);
            const uint64_t key = noRope ? 30050 : 30041;
            ExecuteTestCase(legacy, ge::GRAPH_SUCCESS, key);
            for (int64_t alg : {0, 1}) {
                auto param = legacy;
                AddScaleAlg(param, alg);
                ExecuteTestCase(param, alg == 0 ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED, alg == 0 ? key : 0);
            }
        }
    }
}

TEST_F(PartialRotaryMulQuantTiling, InputTypes)
{
    constexpr uint64_t kHiFloat8FullBroadcastKey = 30041;
    constexpr uint64_t kHiFloat4FullBroadcastKey = 20041;
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16}) {
        ExecuteTestCase(BuildScaleAlgCase(false, FULL_BROADCAST, dtype, kSoc950), ge::GRAPH_SUCCESS,
                        kHiFloat8FullBroadcastKey);
        for (const auto& soc : {kSoc960Dt, kSoc960Pr}) {
            SCOPED_TRACE(soc);
            ExecuteTestCase(BuildScaleAlgCase(false, FULL_BROADCAST, dtype, soc), ge::GRAPH_SUCCESS,
                            kHiFloat8FullBroadcastKey);
            ExecuteTestCase(BuildScaleAlgCase(true, FULL_BROADCAST, dtype, soc), ge::GRAPH_SUCCESS,
                            kHiFloat4FullBroadcastKey);
        }
    }
    ExecuteTestCase(BuildScaleAlgCase(false, FULL_BROADCAST, ge::DT_INT32, kSoc950), ge::GRAPH_FAILED);
}
