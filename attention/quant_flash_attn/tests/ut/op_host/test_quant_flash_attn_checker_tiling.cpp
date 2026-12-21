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
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "platform/platform_infos_def.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "../../../op_host/checkers/common_checker_quant_flash_attn.h"
#include "../../../op_host/checkers/quant_checker.h"
#include "../../../op_host/checkers/softmax_lse_checker_quant_flash_attn.h"
#include "../../../op_host/qfa_tiling_info_parser.h"
#include "../../../op_host/quant_flash_attn_tiling_common.h"

namespace QuantFlashAttnUT {
namespace {
using namespace optiling::quant_flash_attn;

gert::Tensor MakeTensor(const gert::Shape& shape, ge::DataType dtype)
{
    gert::StorageShape storageShape;
    storageShape.MutableOriginShape() = shape;
    storageShape.MutableStorageShape() = shape;
    return gert::Tensor(storageShape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                        gert::TensorPlacement::kOnHost, dtype, nullptr);
}

std::string TakeErrorMessages()
{
    std::string messages;
    for (const auto& error : ErrorManager::GetInstance().GetRawErrorMessages()) {
        messages += error.error_id + ": " + error.error_message + "\n";
    }
    return messages;
}

struct QfaHostCase {
    ~QfaHostCase()
    {
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
    }

    void UseHiF4()
    {
        mode = 7;
        qkvTypes.fill(Ops::Transformer::DT_HIFLOAT4);
        descaleTypes.fill(Ops::Transformer::DT_HIFLOAT4_SCALE);
    }

    template <typename Check>
    void Run(Check check, ge::graphStatus expected = ge::GRAPH_SUCCESS)
    {
        (void)ErrorManager::GetInstance().GetRawErrorMessages();
        auto q = MakeTensor({1, 2, 8, 128}, qkvTypes[0]);
        auto k = MakeTensor({1, 1, 128, 128}, qkvTypes[1]);
        auto v = MakeTensor({1, 1, 128, 128}, qkvTypes[2]);
        const gert::Shape qDescaleShape = mode == 7 ? gert::Shape{1, 2, 8, 2} : gert::Shape{1, 2, 8, 2, 2};
        const gert::Shape kDescaleShape = mode == 7 ? gert::Shape{1, 1, 128, 2} : gert::Shape{1, 1, 128, 2, 2};
        const gert::Shape vDescaleShape = mode == 7 ? gert::Shape{1, 1, 128, 2} : gert::Shape{1, 1, 2, 128, 2};
        auto qDescale = MakeTensor(qDescaleShape, descaleTypes[0]);
        auto kDescale = MakeTensor(kDescaleShape, descaleTypes[1]);
        auto vDescale = MakeTensor(vDescaleShape, descaleTypes[2]);
        auto out = MakeTensor({1, 2, 8, 128}, ge::DT_BF16);

        fe::PlatFormInfos platformInfo;
        platformInfo.Init();
        QuantFlashAttnCompileInfo compileInfo{};
        auto tilingData = gert::TilingData::CreateCap(4096);
        auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
        ASSERT_NE(tilingData, nullptr);
        ASSERT_NE(workspaceHolder, nullptr);
        auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
        std::map<std::string, std::string> socInfo = {{"ai_core_cnt", "64"},
                                                      {"cube_core_cnt", "64"},
                                                      {"vector_core_cnt", "64"},
                                                      {"core_type_list", "CubeCore,VectorCore"},
                                                      {"l2_size", "134217728"}};
        std::map<std::string, std::string> aicoreSpec = {{"ub_size", "393216"},   {"l1_size", "524288"},
                                                         {"l0_a_size", "65536"},  {"l0_b_size", "65536"},
                                                         {"l0_c_size", "262144"}, {"bt_size", "0"}};
        std::map<std::string, std::string> versions = {{"NpuArch", "9202"}, {"Short_SoC_version", "Ascend960PR"}};

        // Optional inputs are absent. Keep tensors and platform information alive throughout the callback.
        std::vector<uint32_t> inputInstances{1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        std::vector<uint32_t> outputInstances{1, 0};
        std::vector<gert::Tensor*> inputs{&q, &k, &v, &qDescale, &kDescale, &vDescale};
        std::vector<gert::Tensor*> outputs{&out};
        auto contextHolder = gert::TilingContextFaker()
                                 .IrInstanceNum(inputInstances, outputInstances)
                                 .InputTensors(inputs)
                                 .OutputTensors(outputs)
                                 .Attr("quant_compute_mode", mode)
                                 .Attr("softmax_scale", 0.125F)
                                 .Attr("mask_mode", int64_t{0})
                                 .Attr("win_left", int64_t{-1})
                                 .Attr("win_right", int64_t{-1})
                                 .Attr("max_seqlen_q", int64_t{8})
                                 .Attr("max_seqlen_kv", int64_t{128})
                                 .Attr("layout_q", ge::AscendString("BNSD"))
                                 .Attr("layout_q_descale", ge::AscendString("BNSD"))
                                 .Attr("layout_kv", ge::AscendString("BNSD"))
                                 .Attr("layout_out", ge::AscendString("BNSD"))
                                 .Attr("return_softmax_lse", false)
                                 .SetOpType("QuantFlashAttn")
                                 .CompileInfo(&compileInfo)
                                 .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                                 .DeterministicInfo(0)
                                 .TilingData(tilingData.get())
                                 .Workspace(workspace)
                                 .Build();
        auto* context = contextHolder.GetContext();
        ASSERT_NE(context, nullptr) << TakeErrorMessages();
        ASSERT_NE(context->GetPlatformInfo(), nullptr) << TakeErrorMessages();
        context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfo);
        context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        context->GetPlatformInfo()->SetPlatformRes("version", versions);

        QfaTilingInfo info;
        info.opName = "QuantFlashAttn";
        QfaInfoParser parser(context);
        ASSERT_EQ(parser.GetOpName(), ge::GRAPH_SUCCESS) << TakeErrorMessages();
        ASSERT_EQ(parser.GetNpuInfo(), ge::GRAPH_SUCCESS) << TakeErrorMessages();
        ASSERT_EQ(parser.GetOpParaInfo(), ge::GRAPH_SUCCESS) << TakeErrorMessages();
        ASSERT_EQ(parser.CheckRequiredParaExistence(), ge::GRAPH_SUCCESS) << TakeErrorMessages();
        // Directly cover both accepted quant modes and the rejection path.
        ASSERT_EQ(parser.GetQuantMode(), expected) << TakeErrorMessages();
        if (expected == ge::GRAPH_FAILED) {
            EXPECT_NE(TakeErrorMessages().find("quant_mode"), std::string::npos);
            return;
        }
        const auto status = parser.Parse(info);
        ASSERT_EQ(status, expected) << TakeErrorMessages();
        if (status == ge::GRAPH_SUCCESS) {
            ASSERT_EQ(static_cast<int32_t>(info.npuArch), 9202);
            ASSERT_EQ(static_cast<int64_t>(info.quantMode), mode);
            check(info);
        }
    }

    int64_t mode = 1;
    std::array<ge::DataType, 3> qkvTypes{ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN};
    std::array<ge::DataType, 3> descaleTypes{ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0};
};

TEST(QuantFlashAttnHostChecker, AcceptsSupportedQuantModes)
{
    for (bool hif4 : {false, true}) {
        SCOPED_TRACE(hif4);
        QfaHostCase params;
        if (hif4) {
            params.UseHiF4();
        }
        params.Run([](const QfaTilingInfo& info) {
            CommonChecker common;
            QuantChecker quant;
            EXPECT_EQ(common.CheckSinglePara(info), ge::GRAPH_SUCCESS);
            EXPECT_EQ(quant.CheckSinglePara(info), ge::GRAPH_SUCCESS);
            EXPECT_EQ(quant.CheckMultiPara(info), ge::GRAPH_SUCCESS);
            EXPECT_EQ(quant.CheckFeature(info), ge::GRAPH_SUCCESS);
        });
    }
}

TEST(QuantFlashAttnHostChecker, ParserRejectsUnsupportedQuantModes)
{
    for (int64_t mode : {int64_t{0}, int64_t{6}, int64_t{10}}) {
        SCOPED_TRACE(mode);
        QfaHostCase params;
        params.mode = mode;
        params.Run([](const QfaTilingInfo&) {}, ge::GRAPH_FAILED);
    }
}

TEST(QuantFlashAttnHostChecker, CheckerRejectsUnsupportedQuantModes)
{
    QfaHostCase params;
    params.Run([](QfaTilingInfo& info) {
        QuantChecker checker;
        for (int64_t mode : {int64_t{0}, int64_t{6}, int64_t{10}}) {
            SCOPED_TRACE(mode);
            info.quantMode = static_cast<QfaQuantMode>(mode);
            EXPECT_EQ(checker.CheckSinglePara(info), ge::GRAPH_FAILED);
        }
    });
}

TEST(QuantFlashAttnHostChecker, RejectsUnsupportedQkvDtypes)
{
    for (size_t i = 0; i < 3; ++i) {
        SCOPED_TRACE(i);
        QfaHostCase params;
        params.qkvTypes[i] = ge::DT_FLOAT;
        params.Run([](const QfaTilingInfo& info) {
            CommonChecker checker;
            EXPECT_EQ(checker.CheckSinglePara(info), ge::GRAPH_FAILED);
        });
    }
}

TEST(QuantFlashAttnHostChecker, RejectsUnsupportedDescaleDtypes)
{
    for (size_t i = 0; i < 3; ++i) {
        SCOPED_TRACE(i);
        QfaHostCase params;
        params.descaleTypes[i] = ge::DT_FLOAT;
        params.Run([](const QfaTilingInfo& info) {
            QuantChecker checker;
            EXPECT_EQ(checker.CheckSinglePara(info), ge::GRAPH_FAILED);
        });
    }
}

TEST(QuantFlashAttnHostChecker, RejectsDescaleTypesFromAnotherQuantMode)
{
    for (bool hif4 : {false, true}) {
        for (size_t i = 0; i < 3; ++i) {
            SCOPED_TRACE(hif4);
            SCOPED_TRACE(i);
            QfaHostCase params;
            if (hif4) {
                params.UseHiF4();
            }
            params.descaleTypes[i] = hif4 ? ge::DT_FLOAT8_E8M0 : Ops::Transformer::DT_HIFLOAT4_SCALE;
            params.Run([](const QfaTilingInfo& info) {
                QuantChecker checker;
                ASSERT_EQ(checker.CheckSinglePara(info), ge::GRAPH_SUCCESS);
                EXPECT_EQ(checker.CheckMultiPara(info), ge::GRAPH_FAILED);
            });
        }
    }
}

TEST(QuantFlashAttnHostChecker, RejectsMismatchedOutputLayout)
{
    QfaHostCase params;
    params.Run([](QfaTilingInfo& info) {
        info.outLayout = QfaLayout::BSND;
        QuantChecker checker;
        EXPECT_EQ(checker.CheckFeature(info), ge::GRAPH_FAILED);
    });
}

TEST(QuantFlashAttnHostChecker, SoftmaxLseRejectedForHiF4Decode)
{
    QfaTilingInfo info;
    info.opName = "QuantFlashAttn";
    info.quantMode = QfaQuantMode::A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16;
    info.layoutQDescale = QfaLayout::N2TGD;
    info.softmaxLseFlag = true;

    SoftmaxLSEChecker checker;
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    EXPECT_EQ(checker.CheckFeature(info), ge::GRAPH_FAILED);
    const std::string messages = TakeErrorMessages();
    EXPECT_NE(messages.find("EZ0026"), std::string::npos) << messages;
    EXPECT_NE(messages.find("return_softmax_lse"), std::string::npos) << messages;
}

TEST(QuantFlashAttnHostChecker, SoftmaxLseAllowedForHiF4DecodeWhenDisabled)
{
    QfaTilingInfo info;
    info.opName = "QuantFlashAttn";
    info.quantMode = QfaQuantMode::A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16;
    info.layoutQDescale = QfaLayout::N2TGD;
    info.softmaxLseFlag = false;

    SoftmaxLSEChecker checker;
    EXPECT_EQ(checker.CheckFeature(info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnHostChecker, SoftmaxLseAllowedOutsideHiF4Decode)
{
    SoftmaxLSEChecker checker;
    {
        QfaTilingInfo info;
        info.opName = "QuantFlashAttn";
        info.quantMode = QfaQuantMode::A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16;
        info.layoutQDescale = QfaLayout::BNSD;
        info.softmaxLseFlag = true;
        EXPECT_EQ(checker.CheckFeature(info), ge::GRAPH_SUCCESS);
    }
    {
        QfaTilingInfo info;
        info.opName = "QuantFlashAttn";
        info.quantMode = QfaQuantMode::A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32;
        info.layoutQDescale = QfaLayout::N2TGD;
        info.softmaxLseFlag = true;
        EXPECT_EQ(checker.CheckFeature(info), ge::GRAPH_SUCCESS);
    }
}
} // namespace
} // namespace QuantFlashAttnUT
