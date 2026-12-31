/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <array>
#include <cstring>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "../quant_flash_attn_param.h"
#include "../../../../op_host/quant_flash_attn_tiling_common.h"
#include "../../../../op_kernel/arch92/quant_flash_attn_template_tiling_key_arch92.h"
#include "tiling_case_executor.h"

namespace QuantFlashAttnUT {
namespace {
using TD = gert::TilingContextPara::TensorDescription;
using Attr = gert::TilingContextPara::OpAttr;

TD Tensor(const std::string& shape, ge::DataType dtype)
{
    return TD(GetStorageShape(shape), dtype, ge::FORMAT_ND);
}

std::string ShapeStr(std::initializer_list<int64_t> dims)
{
    std::string shape;
    for (int64_t dim : dims) {
        if (!shape.empty()) {
            shape += " ";
        }
        shape += std::to_string(dim);
    }
    return shape;
}

// 与本目录 vtail 单测一致的 9201 平台: UB 384KiB, L2 128MiB, AIC/AIV 各 64 核(cvRatio=1)。
const std::string SOC_9201 = R"({"hardware_info": {
    "BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "UB_SIZE": 393216, "L2_SIZE": 134217728,
    "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
    "vector_core_cnt": 64, "cube_core_cnt": 64, "socVersion": "Ascend960DT"
}})";

// HiF4 decode (quant_mode=10, layout_q_descale=N2TGD) 基本参数:
//   2 batch × 17 token (T=34), N_q=4, N_kv=2 (G=2), D=Dv=128, blockSize 可变(默认128)。
//   layout_kv 仅 PA_NZ 受支持; 构造函数按入参生成布局自洽的张量, 供正/负用例复用。
struct HiF4DecodeParams {
    optiling::quant_flash_attn::QuantFlashAttnCompileInfo compileInfo{};
    std::vector<int32_t> cuQ{0, 17, 34};
    std::vector<int32_t> seqQ{17, 17};
    std::vector<int32_t> seqKV{128, 128};
    std::vector<TD> inputs;
    std::vector<TD> outputs;
    std::vector<Attr> attrs;

    explicit HiF4DecodeParams(const std::string& kvLayout = "PA_NZ", const std::string& qLayout = "TND",
                              const std::string& qDescaleLayout = "N2TGD", const std::string& outLayout = "TND",
                              int64_t blockSize = 128, bool returnSoftmaxLse = false, float dropoutP = 0.0f)
    {
        constexpr int64_t bn = 2;  // totalBlockNum: 2 batch × 1 block (blockSize=128 时)
        constexpr int64_t nkv = 2; // N_kv
        constexpr int64_t nq = 4;  // N_q, G = N_q / N_kv = 2
        constexpr int64_t d = 128; // D = Dv
        constexpr int64_t dg = 2;  // D / 64
        constexpr int64_t t = 34;  // T = 17 × 2
        const int64_t maxBlocks = (128 + blockSize - 1) / blockSize;
        const int64_t bsGroups = (blockSize + 15) / 16; // k_descale 的 Bs/16 维
        const int64_t bsTokens = (blockSize + 63) / 64; // v_descale 的 ceil(Bs/64) 维

        const TD q = qLayout == "TND"  ? Tensor(ShapeStr({t, nq, d}), Ops::Transformer::DT_HIFLOAT4) :
                     qLayout == "BSND" ? Tensor(ShapeStr({2, 17, nq, d}), Ops::Transformer::DT_HIFLOAT4) :
                                         Tensor(ShapeStr({2, nq, 17, d}), Ops::Transformer::DT_HIFLOAT4);
        // q_descale: N2TGD (KV_N, T, G, D/64) 或 BNSD (B, N_q, S1, D/64)
        const TD qDescale = qDescaleLayout == "N2TGD" ?
                                Tensor(ShapeStr({nkv, t, nq / nkv, dg}), Ops::Transformer::DT_HIFLOAT4_SCALE) :
                                Tensor(ShapeStr({2, nq, 17, dg}), Ops::Transformer::DT_HIFLOAT4_SCALE);
        const TD out = outLayout == "TND" ? Tensor(ShapeStr({t, nq, d}), ge::DT_BF16) :
                                            Tensor(ShapeStr({2, nq, 17, d}), ge::DT_BF16);

        // PA 布局 KV: 先按默认 PA_NZ 构造再按入参覆盖, 避免 TD 无默认构造
        TD k = Tensor(ShapeStr({bn, nkv, dg, blockSize, 64}), Ops::Transformer::DT_HIFLOAT4);
        TD v = Tensor(ShapeStr({bn, nkv, dg, blockSize, 64}), Ops::Transformer::DT_HIFLOAT4);
        TD kDescale = Tensor(ShapeStr({bn, nkv, bsGroups, dg, 16}), Ops::Transformer::DT_HIFLOAT4_SCALE);
        TD vDescale = Tensor(ShapeStr({bn, nkv, d / 16, bsTokens, 16}), Ops::Transformer::DT_HIFLOAT4_SCALE);
        if (kvLayout == "PA_BNBD") {
            // 数据 (Bn, N, Bs, D); k_descale (Bn, N, Bs, D/64); v_descale (Bn, N, ceil(Bs/64), D)
            k = Tensor(ShapeStr({bn, nkv, blockSize, d}), Ops::Transformer::DT_HIFLOAT4);
            v = Tensor(ShapeStr({bn, nkv, blockSize, d}), Ops::Transformer::DT_HIFLOAT4);
            kDescale = Tensor(ShapeStr({bn, nkv, blockSize, dg}), Ops::Transformer::DT_HIFLOAT4_SCALE);
            vDescale = Tensor(ShapeStr({bn, nkv, bsTokens, d}), Ops::Transformer::DT_HIFLOAT4_SCALE);
        } else if (kvLayout == "PA_BBND") {
            // PA_BBND: 数据 (Bn, Bs, N, D); k_descale (Bn, Bs, N, D/64); v_descale (Bn, ceil(Bs/64), N, D)
            k = Tensor(ShapeStr({bn, blockSize, nkv, d}), Ops::Transformer::DT_HIFLOAT4);
            v = Tensor(ShapeStr({bn, blockSize, nkv, d}), Ops::Transformer::DT_HIFLOAT4);
            kDescale = Tensor(ShapeStr({bn, blockSize, nkv, dg}), Ops::Transformer::DT_HIFLOAT4_SCALE);
            vDescale = Tensor(ShapeStr({bn, bsTokens, nkv, d}), Ops::Transformer::DT_HIFLOAT4_SCALE);
        }

        inputs = {
            q,                                              // 0: q
            k,                                              // 1: k
            v,                                              // 2: v
            qDescale,                                       // 3: q_descale
            kDescale,                                       // 4: k_descale
            vDescale,                                       // 5: v_descale
            Tensor(ShapeStr({2, maxBlocks}), ge::DT_INT32), // 6: block_table
            Tensor("1", ge::DT_FLOAT),                      // 7: p_scale
            Tensor("3", ge::DT_INT32),                      // 8: cu_seqlens_q
            Tensor("", ge::DT_INT32),                       // 9: cu_seqlens_kv (PA 场景为空)
            Tensor("2", ge::DT_INT32),                      // 10: seqused_q
            Tensor("2", ge::DT_INT32),                      // 11: seqused_kv
            Tensor("", ge::DT_FLOAT),                       // 12: sinks
            Tensor("", ge::DT_UINT8),                       // 13: mask
            Tensor("1", ge::DT_INT32),                      // 14: metadata
            Tensor("", ge::DT_BF16),                        // 15: v_tail
            Tensor("", ge::DT_INT32),                       // 16: block_table_tail
            Tensor("", ge::DT_INT32),                       // 17: seqused_v_tail
        };
        inputs[8].isConst_ = true;
        inputs[8].constValue_ = cuQ.data();
        inputs[10].isConst_ = true;
        inputs[10].constValue_ = seqQ.data();
        inputs[11].isConst_ = true;
        inputs[11].constValue_ = seqKV.data();
        outputs = {out, Tensor("", ge::DT_FLOAT)};
        attrs = {
            {"quant_compute_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(10)},
            {"softmax_scale", Ops::Transformer::AnyValue::CreateFrom<float>(0.125f)},
            {"mask_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(0)},
            {"win_left", Ops::Transformer::AnyValue::CreateFrom<int64_t>(-1)},
            {"win_right", Ops::Transformer::AnyValue::CreateFrom<int64_t>(-1)},
            {"max_seqlen_q", Ops::Transformer::AnyValue::CreateFrom<int64_t>(17)},
            {"max_seqlen_kv", Ops::Transformer::AnyValue::CreateFrom<int64_t>(128)},
            {"layout_q", Ops::Transformer::AnyValue::CreateFrom<std::string>(qLayout)},
            {"layout_q_descale", Ops::Transformer::AnyValue::CreateFrom<std::string>(qDescaleLayout)},
            {"layout_kv", Ops::Transformer::AnyValue::CreateFrom<std::string>(kvLayout)},
            {"layout_out", Ops::Transformer::AnyValue::CreateFrom<std::string>(outLayout)},
            {"return_softmax_lse", Ops::Transformer::AnyValue::CreateFrom<bool>(returnSoftmaxLse)},
            {"dropout_p", Ops::Transformer::AnyValue::CreateFrom<float>(dropoutP)},
        };
    }

    gert::TilingContextPara Context()
    {
        return gert::TilingContextPara("QuantFlashAttn", inputs, outputs, attrs, &compileInfo, "9201", 64, 393216,
                                       16384, SOC_9201);
    }

    // decode 模板: TND_TND + S1Aligned64/S2Aligned1024/D128 + QFA_HIFP4_FP16_DECODE + PA_NZ + IsFd=true
    static uint64_t ExpectedDecodeKey(bool hasMask)
    {
        return GET_TPL_TILING_KEY(InOutLayoutType_TND_TND, Config_S1Aligned64_S2Aligned1024_DAligned128_DVAligned128,
                                  QFA_HIFP4_FP16_DECODE, hasMask, KvLayoutType_PA_NZ, true, false);
    }
};

// 现有 prefill 模板键(与本目录 vtail 单测的 LEGACY_HIFP4_KEY 一致), 用于区分 decode 与 prefill 特化。
constexpr uint64_t PREFILL_KEY = 2623489ULL;

void DrainErrorMessages()
{
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
}

void ExpectReportedError(const std::string& expectCode, const std::string& expectField,
                         const std::string& expectDetail = "")
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    auto it = std::find_if(errors.begin(), errors.end(),
                           [&expectCode](const auto& item) { return item.error_id == expectCode; });
    ASSERT_TRUE(it != errors.end()) << "expected error code: " << expectCode;
    if (!expectField.empty()) {
        EXPECT_NE(it->error_message.find(expectField), std::string::npos) << "actual message: " << it->error_message;
    }
    if (!expectDetail.empty()) {
        EXPECT_NE(it->error_message.find(expectDetail), std::string::npos) << "actual message: " << it->error_message;
    }
}

enum class HiF4DecodeNonContigTarget : size_t {
    KEY = 1U,
    VALUE = 2U,
    K_DESCALE = 4U,
    V_DESCALE = 5U,
};

void RunHiF4DecodeNonContiguousCase(HiF4DecodeNonContigTarget target, const std::string& expectField)
{
    HiF4DecodeParams params;
    for (size_t index : {1U, 2U, 4U, 5U}) {
        params.inputs[index].stride_ = MakeContiguousStride(params.inputs[index].shape_);
        params.inputs[index].hasStride_ = true;
    }
    auto& targetInput = params.inputs[static_cast<size_t>(target)];
    targetInput.stride_.SetStride(0, targetInput.stride_.GetStride(0) * 2);

    DrainErrorMessages();
    ::TilingInfo result;
    EXPECT_FALSE(ExecuteTiling(params.Context(), result));
    ExpectReportedError("EZ0037", expectField);
}
} // namespace

TEST(QuantFlashAttnArch92HiF4DecodeTiling, DecodePANzSelectsTemplateAndReservesFdWorkspace)
{
    HiF4DecodeParams params;
    ::TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(params.Context(), result));
    EXPECT_EQ(static_cast<uint64_t>(result.tilingKey), HiF4DecodeParams::ExpectedDecodeKey(false));
    EXPECT_NE(static_cast<uint64_t>(result.tilingKey), PREFILL_KEY);
    EXPECT_GT(result.blockNum, 0U);

    optiling::QuantFlashAttnTilingData parsed{};
    ASSERT_EQ(result.tilingDataSize, sizeof(parsed));
    std::memcpy(&parsed, result.tilingData.get(), sizeof(parsed));
    // PA_NZ 的 paLayoutType 编码
    const auto& paParams = parsed.baseTiling.quantFlashAttnPageAttentionParams;
    EXPECT_EQ(paParams.paLayoutType, 2U); // 2: QfaLayout::PA_NZ
    EXPECT_EQ(paParams.blockSize, 128U);
    EXPECT_EQ(paParams.maxBlockNumPerBatch, 1U);
    // FD workspace: aicNum(64) × 2 partial × mSize(64) × dSize(128) / lse 每 partial 64×8
    const auto& wsParams = parsed.baseTiling.quantFlashAttnWorkspaceParams;
    EXPECT_EQ(wsParams.accumOutSize, 64U * 2U * 64U * 128U);
    EXPECT_EQ(wsParams.logSumExpSize, 64U * 2U * 64U * 8U);
    EXPECT_EQ(parsed.baseTiling.quantFlashAttnVTailParams.hasVTail, 0);
}

TEST(QuantFlashAttnArch92HiF4DecodeTiling, DecodeSmallestBlockSizeRemainsValid)
{
    HiF4DecodeParams params("PA_NZ", "TND", "N2TGD", "TND", 64);
    ::TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(params.Context(), result));
    EXPECT_EQ(static_cast<uint64_t>(result.tilingKey), HiF4DecodeParams::ExpectedDecodeKey(false));
    optiling::QuantFlashAttnTilingData parsed{};
    ASSERT_EQ(result.tilingDataSize, sizeof(parsed));
    std::memcpy(&parsed, result.tilingData.get(), sizeof(parsed));
    EXPECT_EQ(parsed.baseTiling.quantFlashAttnPageAttentionParams.blockSize, 64U);
    EXPECT_EQ(parsed.baseTiling.quantFlashAttnPageAttentionParams.maxBlockNumPerBatch, 2U);
}

TEST(QuantFlashAttnArch92HiF4DecodeTiling, DecodeRejectsPaBnbdLayout)
{
    // hif4 decode 仅支持 PA_NZ: PA_BNBD 布局(张量布局自洽)应被 layout 约束校验拒绝
    HiF4DecodeParams params("PA_BNBD");
    ::TilingInfo result;
    EXPECT_FALSE(ExecuteTiling(params.Context(), result));
}

TEST(QuantFlashAttnArch92HiF4DecodeTiling, DecodeRejectsPaBbndLayout)
{
    HiF4DecodeParams params("PA_BBND");
    ::TilingInfo result;
    EXPECT_FALSE(ExecuteTiling(params.Context(), result));
}

TEST(QuantFlashAttnArch92HiF4DecodeTiling, DecodeRejectsNonTndQueryLayout)
{
    // N2TGD decode 要求 layout_q/layout_out 为 TND
    HiF4DecodeParams params("PA_NZ", "BSND", "N2TGD", "BSND");
    ::TilingInfo result;
    EXPECT_FALSE(ExecuteTiling(params.Context(), result));
}

TEST(QuantFlashAttnArch92HiF4DecodeTiling, DecodeRejectsMismatchedOutputLayout)
{
    HiF4DecodeParams params("PA_NZ", "TND", "N2TGD", "BNSD");
    ::TilingInfo result;
    EXPECT_FALSE(ExecuteTiling(params.Context(), result));
}

TEST(QuantFlashAttnArch92HiF4DecodeTiling, PrefillRejectsPagedAttentionKV)
{
    // hif4 prefill(BNSD)不支持 Paged Attention
    HiF4DecodeParams params("PA_NZ", "BNSD", "BNSD", "BNSD");
    ::TilingInfo result;
    EXPECT_FALSE(ExecuteTiling(params.Context(), result));
}

TEST(QuantFlashAttnArch92HiF4DecodeTiling, DecodeRejectsKDescaleDim)
{
    // PA_NZ 下 k_descale 必须为 5D (Bn, N, Bs/16, D/64, 16), 传入 4D 应被拒绝
    HiF4DecodeParams params;
    params.inputs[4] = Tensor("2 2 128 2", Ops::Transformer::DT_HIFLOAT4_SCALE);
    ::TilingInfo result;
    EXPECT_FALSE(ExecuteTiling(params.Context(), result));
}

TEST(QuantFlashAttnArch92HiF4DecodeTiling, DecodeRejectsVDescaleDim)
{
    // PA_NZ 下 v_descale 必须为 5D (Bn, N, D/16, ceil(Bs/64), 16), 传入 4D 应被拒绝
    HiF4DecodeParams params;
    params.inputs[5] = Tensor("2 2 8 128", Ops::Transformer::DT_HIFLOAT4_SCALE);
    ::TilingInfo result;
    EXPECT_FALSE(ExecuteTiling(params.Context(), result));
}

TEST(QuantFlashAttnArch92HiF4DecodeTiling, DecodeRejectsKDescaleScaleGroupDim)
{
    // k_descale 末维为 16-token 分形(16 token × 2B = 32B), 传入 8 应被拒绝
    HiF4DecodeParams params;
    params.inputs[4] = Tensor("2 2 8 2 8", Ops::Transformer::DT_HIFLOAT4_SCALE);
    ::TilingInfo result;
    EXPECT_FALSE(ExecuteTiling(params.Context(), result));
}

TEST(QuantFlashAttnArch92HiF4DecodeTiling, DecodeRejectsUnsupportedBlockSize)
{
    // blockSize 仅支持 64/128/256/512/1024
    HiF4DecodeParams params("PA_NZ", "TND", "N2TGD", "TND", 100);
    ::TilingInfo result;
    EXPECT_FALSE(ExecuteTiling(params.Context(), result));
}

// HiF4 decode 不支持 return_softmax_lse -> EZ0026
TEST(QuantFlashAttnArch92HiF4DecodeTiling, HiF4DecodeReturnSoftmaxLseRejected)
{
    HiF4DecodeParams params("PA_NZ", "TND", "N2TGD", "TND", 128, true);
    DrainErrorMessages();
    ::TilingInfo result;
    EXPECT_FALSE(ExecuteTiling(params.Context(), result));
    ExpectReportedError("EZ0026", "return_softmax_lse");
}

// Ascend 960DT 未实现 Dropout: 保持默认 dropout_p=0 时仍走原 HiF4 decode 路径。
TEST(QuantFlashAttnArch92HiF4DecodeTiling, HiF4DecodeDropoutDisabledRemainsValid)
{
    HiF4DecodeParams params("PA_NZ", "TND", "N2TGD", "TND", 128, false, 0.0f);
    ::TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(params.Context(), result));
    EXPECT_EQ(static_cast<uint64_t>(result.tilingKey), HiF4DecodeParams::ExpectedDecodeKey(false));
}

// Ascend 960DT 不支持 Dropout: 合法 HiF4 decode 基线上传 dropout_p>0 -> EZ0026, 且原因明确指出该产品不支持。
TEST(QuantFlashAttnArch92HiF4DecodeTiling, HiF4DecodeDropoutRejectedOnAscend960DT)
{
    HiF4DecodeParams params("PA_NZ", "TND", "N2TGD", "TND", 128, false, 0.5f);
    DrainErrorMessages();
    ::TilingInfo result;
    EXPECT_FALSE(ExecuteTiling(params.Context(), result));
    ExpectReportedError("EZ0026", "dropout_p", "it is not supported on Ascend 960DT");
}

// HiF4 decode 场景下 k 非连续 -> EZ0037
TEST(QuantFlashAttnArch92HiF4DecodeTiling, HiF4DecodeNonContiguousKeyRejected)
{
    RunHiF4DecodeNonContiguousCase(HiF4DecodeNonContigTarget::KEY, "key");
}

// HiF4 decode 场景下 v 非连续 -> EZ0037
TEST(QuantFlashAttnArch92HiF4DecodeTiling, HiF4DecodeNonContiguousValueRejected)
{
    RunHiF4DecodeNonContiguousCase(HiF4DecodeNonContigTarget::VALUE, "value");
}

// HiF4 decode 场景下 k_descale 非连续 -> EZ0037
TEST(QuantFlashAttnArch92HiF4DecodeTiling, HiF4DecodeNonContiguousKDescaleRejected)
{
    RunHiF4DecodeNonContiguousCase(HiF4DecodeNonContigTarget::K_DESCALE, "k_descale");
}

// HiF4 decode 场景下 v_descale 非连续 -> EZ0037
TEST(QuantFlashAttnArch92HiF4DecodeTiling, HiF4DecodeNonContiguousVDescaleRejected)
{
    RunHiF4DecodeNonContiguousCase(HiF4DecodeNonContigTarget::V_DESCALE, "v_descale");
}
} // namespace QuantFlashAttnUT
