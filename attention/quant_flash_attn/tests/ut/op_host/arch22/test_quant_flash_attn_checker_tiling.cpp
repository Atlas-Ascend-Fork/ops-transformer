/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// HiF4 checker 直调单测: 置于顶层 op_host 目录(arch 无关, 任意 SOC 构建都会编译),
// 910b 默认构建下 tiling 入口在 QfaChecker 之前分流, checker 只能通过直调覆盖;
// 用例对应 PR 变更行(quant_checker 的 HiF4 descale dim/shape/dtype/layout 约束、
// mask_checker 的 HiF4 mask_mode 约束、paged_attention_checker 的 HiF4 blockSize/非连续约束)。

#include <algorithm>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "../../../../op_host/checkers/quant_checker.h"
#include "../../../../op_host/checkers/mask_checker_quant_flash_attn.h"
#include "../../../../op_host/checkers/paged_attention_checker_quant_flash_attn.h"
#include "../../../../op_host/qfa_tiling_info.h"

namespace QuantFlashAttnUT {
namespace {
using namespace optiling::quant_flash_attn;

// HiF4 参数快照: B=1, N_q=2, N_kv=1, G=2, S1=S2=4, D=Dv=128, Bs=128, Bn=2
constexpr int64_t KB = 1;
constexpr int64_t KN1 = 2;
constexpr int64_t KN2 = 1;
constexpr int64_t KS1 = 4;
constexpr int64_t KS2 = 4;
constexpr int64_t KD = 128;
constexpr int64_t KBS = 128;
constexpr int64_t KBN = 2;

// 持有 gert 对象的夹具, 保证 QfaTilingInfo 内的裸指针生命周期
struct HiF4CheckerCase {
    QfaTilingInfo info;
    gert::StorageShape qShape{{KS1, KN1, KD}, {KS1, KN1, KD}};                    // TND decode 3D
    gert::StorageShape qShapeBnsd{{KB, KN1, KS1, KD}, {KB, KN1, KS1, KD}};        // BNSD 4D
    gert::StorageShape kvShapeNz{{KBN, KN2, 2, KBS, 64}, {KBN, KN2, 2, KBS, 64}}; // PA_NZ 5D
    gert::StorageShape kvShapeBnsd{{KB, KN2, KS2, KD}, {KB, KN2, KS2, KD}};       // BNSD 4D
    gert::StorageShape outShape{{KS1, KN1, KD}, {KS1, KN1, KD}};
    gert::StorageShape outShapeBnsd{{KB, KN1, KS1, KD}, {KB, KN1, KS1, KD}};
    gert::StorageShape qDescaleNz{{KN2, KS1, KN1 / KN2, 2}, {KN2, KS1, KN1 / KN2, 2}};       // N2TGD 4D
    gert::StorageShape qDescaleBnsd{{KB, KN1, KS1, 2}, {KB, KN1, KS1, 2}};                   // BNSD 4D
    gert::StorageShape kDescaleNz{{KBN, KN2, KBS / 16, 2, 16}, {KBN, KN2, KBS / 16, 2, 16}}; // PA_NZ 5D
    gert::StorageShape kDescaleBnsd{{KB, KN2, KS2, 2}, {KB, KN2, KS2, 2}};                   // BNSD 4D
    gert::StorageShape vDescaleNz{{KBN, KN2, KD / 16, 2, 16}, {KBN, KN2, KD / 16, 2, 16}};   // PA_NZ 5D
    gert::StorageShape vDescaleBnsd{{KB, KN2, KD, 1}, {KB, KN2, KD, 1}};                     // BNSD 4D
    gert::StorageShape bad3d{{1, 1, 4}, {1, 1, 4}};
    gert::CompileTimeTensorDesc qDesc;
    gert::CompileTimeTensorDesc kDesc;
    gert::CompileTimeTensorDesc vDesc;
    gert::CompileTimeTensorDesc qScaleDesc;
    gert::CompileTimeTensorDesc kScaleDesc;
    gert::CompileTimeTensorDesc vScaleDesc;
    gert::Tensor blockTableTensor; // CheckFeature 仅判空, 默认构造即可
    gert::Tensor sequsedKvTensor;
    gert::Stride badKeyStride{0, 0, 0, 0, 0};              // 非连续: 最内维 stride 与期望(1)不符
    gert::Stride goodKeyStride{16384, 16384, 8192, 64, 1}; // kvShapeNz {2,1,2,128,64} 的连续 stride
    gert::Stride compactKeyStride{1};                      // GE 紧凑写法: 整体连续

    explicit HiF4CheckerCase(bool decode = true)
    {
        info.opName = "QuantFlashAttn";
        info.quantMode = QfaQuantMode::A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16;
        info.npuArch = NpuArch::DAV_9201;
        info.qkHeadDim = KD;
        info.vHeadDim = KD;
        info.bSize = KB;
        info.n1Size = KN1;
        info.n2Size = KN2;
        info.s1Size = KS1;
        info.s2Size = KS2;
        info.gSize = KN1 / KN2;
        info.qTSize = KS1;
        info.kTSize = KS2;
        info.blockSize = KBS;
        info.totalBlockNum = KBN;
        info.maxBlockNumPerBatch = 1;
        info.pageAttentionFlag = decode;
        info.maskMode = 0;
        qDesc.SetDataType(Ops::Transformer::DT_HIFLOAT4);
        kDesc.SetDataType(Ops::Transformer::DT_HIFLOAT4);
        vDesc.SetDataType(Ops::Transformer::DT_HIFLOAT4);
        qScaleDesc.SetDataType(Ops::Transformer::DT_HIFLOAT4_SCALE);
        kScaleDesc.SetDataType(Ops::Transformer::DT_HIFLOAT4_SCALE);
        vScaleDesc.SetDataType(Ops::Transformer::DT_HIFLOAT4_SCALE);
        for (auto* desc : {&qDesc, &kDesc, &vDesc, &qScaleDesc, &kScaleDesc, &vScaleDesc}) {
            desc->SetOriginFormat(ge::FORMAT_ND); // CheckFormatSupport 仅支持 ND
        }
        info.opParamInfo.query.desc = &qDesc;
        info.opParamInfo.key.desc = &kDesc;
        info.opParamInfo.value.desc = &vDesc;
        if (decode) {
            info.qLayout = QfaLayout::TND;
            info.outLayout = QfaLayout::TND;
            info.kvLayout = QfaLayout::PA_NZ;
            info.layoutQDescale = QfaLayout::N2TGD;
            info.opParamInfo.query.shape = &qShape;
            info.opParamInfo.key.shape = &kvShapeNz;
            info.opParamInfo.value.shape = &kvShapeNz;
            info.opParamInfo.attnOut.shape = &outShape;
            info.opParamInfo.qDescale.shape = &qDescaleNz;
            info.opParamInfo.qDescale.desc = &qScaleDesc;
            info.opParamInfo.kDescale.shape = &kDescaleNz;
            info.opParamInfo.kDescale.desc = &kScaleDesc;
            info.opParamInfo.vDescale.shape = &vDescaleNz;
            info.opParamInfo.vDescale.desc = &vScaleDesc;
            info.opParamInfo.blockTable.tensor = &blockTableTensor;
            info.opParamInfo.sequsedKv.tensor = &sequsedKvTensor;
        } else {
            info.qLayout = QfaLayout::BNSD;
            info.outLayout = QfaLayout::BNSD;
            info.kvLayout = QfaLayout::BNSD;
            info.layoutQDescale = QfaLayout::BNSD;
            info.opParamInfo.query.shape = &qShapeBnsd;
            info.opParamInfo.key.shape = &kvShapeBnsd;
            info.opParamInfo.value.shape = &kvShapeBnsd;
            info.opParamInfo.attnOut.shape = &outShapeBnsd;
            info.opParamInfo.qDescale.shape = &qDescaleBnsd;
            info.opParamInfo.qDescale.desc = &qScaleDesc;
            info.opParamInfo.kDescale.shape = &kDescaleBnsd;
            info.opParamInfo.kDescale.desc = &kScaleDesc;
            info.opParamInfo.vDescale.shape = &vDescaleBnsd;
            info.opParamInfo.vDescale.desc = &vScaleDesc;
        }
    }
};
} // namespace

// ================= QuantChecker: CheckMultiPara (HiF4 descale dim/shape) =================

TEST(QuantFlashAttnCheckerTiling, HiF4QDescaleUnsupportedRankFails)
{
    HiF4CheckerCase tc;
    tc.info.opParamInfo.qDescale.shape = &tc.bad3d;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4DecodeDescaleShapesPass)
{
    HiF4CheckerCase tc;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnCheckerTiling, HiF4PrefillDescaleShapesPass)
{
    HiF4CheckerCase tc(false);
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnCheckerTiling, HiF4QDescaleWrongDimValueFails)
{
    HiF4CheckerCase tc;
    tc.qDescaleNz = gert::StorageShape{{KN2, KS1 + 1, KN1 / KN2, 2}, {KN2, KS1 + 1, KN1 / KN2, 2}};
    tc.info.opParamInfo.qDescale.shape = &tc.qDescaleNz;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4KDescaleUnsupportedRankFails)
{
    HiF4CheckerCase tc;
    tc.info.opParamInfo.kDescale.shape = &tc.bad3d;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4KDescalePaNzRequires5D)
{
    // decode(PA_NZ)下 4D BNSD 形状的 k_descale 应回退到 BNSD 4D 契约校验: 形状数值不匹配则失败
    HiF4CheckerCase tc;
    tc.info.opParamInfo.kDescale.shape = &tc.kDescaleBnsd;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4KDescalePrefillBnsdFallbackPasses)
{
    // prefill(BNSD)下 4D BNSD 形状的 k_descale 应通过(回退到 prefill 的 BNSD 契约)
    HiF4CheckerCase tc(false);
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnCheckerTiling, HiF4KDescaleScaleGroupDimFails)
{
    // 末维 16-token 分形(16 token × 2B = 32B)校验: 传入 8 应失败
    HiF4CheckerCase tc;
    tc.kDescaleNz = gert::StorageShape{{KBN, KN2, KBS / 16, 2, 8}, {KBN, KN2, KBS / 16, 2, 8}};
    tc.info.opParamInfo.kDescale.shape = &tc.kDescaleNz;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4VDescaleUnsupportedRankFails)
{
    HiF4CheckerCase tc;
    tc.info.opParamInfo.vDescale.shape = &tc.bad3d;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4VDescalePaNzRequires5D)
{
    HiF4CheckerCase tc;
    tc.info.opParamInfo.vDescale.shape = &tc.vDescaleBnsd;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4VDescalePrefillBnsdFallbackPasses)
{
    HiF4CheckerCase tc(false);
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnCheckerTiling, HiF4VDescaleWrongDimValueFails)
{
    HiF4CheckerCase tc;
    tc.vDescaleNz = gert::StorageShape{{KBN, KN2, KD / 16, 2, 16}, {KBN, KN2, KD / 16, 2, 16}};
    tc.info.opParamInfo.vDescale.shape = &tc.vDescaleNz;
    // v 的 5D 形状本身合法, 需构造维度数值错误: D/16 维改为 4
    tc.vDescaleNz = gert::StorageShape{{KBN, KN2, 4, 2, 16}, {KBN, KN2, 4, 2, 16}};
    tc.info.opParamInfo.vDescale.shape = &tc.vDescaleNz;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4DescaleDtypeMismatchFails)
{
    HiF4CheckerCase tc;
    tc.qScaleDesc.SetDataType(Ops::Transformer::DT_FLOAT);
    QuantChecker checker;
    EXPECT_EQ(checker.CheckMultiPara(tc.info), ge::GRAPH_FAILED);
}

// ================= QuantChecker: CheckSinglePara (HiF4 descale dtype/维度预检) =================

TEST(QuantFlashAttnCheckerTiling, HiF4DecodeSingleParaPasses)
{
    HiF4CheckerCase tc;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckSinglePara(tc.info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnCheckerTiling, HiF4SingleParaDescaleDimFails)
{
    QuantChecker checker;
    {
        HiF4CheckerCase kdim;
        kdim.info.opParamInfo.kDescale.shape = &kdim.bad3d;
        EXPECT_EQ(checker.CheckSinglePara(kdim.info), ge::GRAPH_FAILED);
    }
    {
        HiF4CheckerCase vdim;
        vdim.info.opParamInfo.vDescale.shape = &vdim.bad3d;
        EXPECT_EQ(checker.CheckSinglePara(vdim.info), ge::GRAPH_FAILED);
    }
}

TEST(QuantFlashAttnCheckerTiling, HiF4SingleParaDescaleDtypeFails)
{
    // DAV_9201 下 k/v descale 仅支持 FLOAT8_E8M0/HIFLOAT4_SCALE
    QuantChecker checker;
    HiF4CheckerCase kdt;
    kdt.kScaleDesc.SetDataType(Ops::Transformer::DT_FLOAT);
    EXPECT_EQ(checker.CheckSinglePara(kdt.info), ge::GRAPH_FAILED);
    HiF4CheckerCase vdt;
    vdt.vScaleDesc.SetDataType(Ops::Transformer::DT_FLOAT);
    EXPECT_EQ(checker.CheckSinglePara(vdt.info), ge::GRAPH_FAILED);
}

// ================= QuantChecker: CheckFeature (HiF4 layout/dtype/shapedim 约束) =================

TEST(QuantFlashAttnCheckerTiling, HiF4DecodeLayoutConstraintPasses)
{
    HiF4CheckerCase tc;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnCheckerTiling, HiF4DecodeRejectsPaBnbdKvLayout)
{
    HiF4CheckerCase tc;
    tc.info.kvLayout = QfaLayout::PA_BNBD;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4DecodeRejectsPaBbndKvLayout)
{
    HiF4CheckerCase tc;
    tc.info.kvLayout = QfaLayout::PA_BBND;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4DecodeRejectsNonTndQueryLayout)
{
    HiF4CheckerCase tc;
    tc.info.qLayout = QfaLayout::BSND;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4RejectsMismatchedOutputLayout)
{
    HiF4CheckerCase tc;
    tc.info.outLayout = QfaLayout::BNSD;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4PrefillLayoutConstraintPasses)
{
    HiF4CheckerCase tc(false);
    QuantChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnCheckerTiling, HiF4PrefillRejectsPagedKv)
{
    HiF4CheckerCase tc(false);
    tc.info.kvLayout = QfaLayout::PA_NZ;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4PrefillWithN2TgdTriggersDecodeBranch)
{
    // prefill 布局但 layout_q_descale=N2TGD -> 走 decode 分支, qLayout=BNSD 应失败
    HiF4CheckerCase tc(false);
    tc.info.layoutQDescale = QfaLayout::N2TGD;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4DecodeRejects4DQueryShape)
{
    HiF4CheckerCase tc;
    tc.info.opParamInfo.query.shape = &tc.qShapeBnsd;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4PrefillRejects3DQueryShape)
{
    HiF4CheckerCase tc(false);
    tc.info.opParamInfo.query.shape = &tc.qShape;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4RejectsMismatchedQueryDtype)
{
    HiF4CheckerCase tc;
    tc.qDesc.SetDataType(Ops::Transformer::DT_FLOAT);
    QuantChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4RejectsNon128HeadDim)
{
    HiF4CheckerCase tc;
    tc.info.qkHeadDim = 64;
    QuantChecker checker;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

// ================= MaskChecker: CheckFeature (HiF4 mask_mode 约束) =================

TEST(QuantFlashAttnCheckerTiling, HiF4DecodeMaskModeBoundaries)
{
    MaskChecker checker;
    for (int64_t mode = 0; mode <= 3; ++mode) {
        HiF4CheckerCase tc;
        tc.info.maskMode = mode;
        // decode 支持 0/3; 其余失败
        if (mode == 0 || mode == 3) {
            EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
        } else {
            EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
        }
    }
    HiF4CheckerCase sliding;
    sliding.info.maskMode = 4;
    EXPECT_EQ(checker.CheckFeature(sliding.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4PrefillMaskModeOnlyNoMask)
{
    MaskChecker checker;
    HiF4CheckerCase tc(false);
    tc.info.maskMode = 0;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
    HiF4CheckerCase causal(false);
    causal.info.maskMode = 3;
    EXPECT_EQ(checker.CheckFeature(causal.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, NonHiF4MaskModeStillRejectsSlidingWindow)
{
    MaskChecker checker;
    // MxFP8 / HIF8 / HiF4 LEVEL1 分支: mask_mode=4 失败
    for (auto mode : {QfaQuantMode::A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32,
                      QfaQuantMode::A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32,
                      QfaQuantMode::A4C4_QKV_HIF4_P_HIF4_LEVEL1_SOFTMAX_FP16}) {
        HiF4CheckerCase tc;
        tc.info.quantMode = mode;
        tc.info.maskMode = 4;
        EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
    }
    // GQA_FP8_FULLQUANT 同属第一分支, 同样拒绝 SLIDING_WINDOW
    HiF4CheckerCase gqa;
    gqa.info.quantMode =
        QfaQuantMode::A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32;
    gqa.info.maskMode = 4;
    EXPECT_EQ(checker.CheckFeature(gqa.info), ge::GRAPH_FAILED);
    // INT8 模式不在任何约束分支, 不触发校验
    HiF4CheckerCase int8;
    int8.info.quantMode = QfaQuantMode::A8C8_QK_INT8_PER_TOKEN_HEAD_V_INT8_PER_HEAD_P_INT8_PER_TENSOR;
    int8.info.maskMode = 4;
    EXPECT_EQ(checker.CheckFeature(int8.info), ge::GRAPH_SUCCESS);
}

// ================= PagedAttentionChecker: CheckFeature (blockSize / 非连续) =================

TEST(QuantFlashAttnCheckerTiling, HiF4BlockSizeWhitelist)
{
    PagedAttentionChecker checker;
    HiF4CheckerCase tc;
    // 白名单值全部通过
    for (int64_t bs : {64, 128, 256, 512, 1024}) {
        tc.info.blockSize = bs;
        EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
    }
    // 越界值失败
    tc.info.blockSize = 100;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
    tc.info.blockSize = 0;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, NonHiF4BlockSizeSkipsHiF4Gate)
{
    PagedAttentionChecker checker;
    // MxFP8 白名单与 HiF4 相同: 64 合法, 覆盖 CheckBlockSizeHiF4 的 quantMode 早退分支
    HiF4CheckerCase tc;
    tc.info.quantMode = QfaQuantMode::A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32;
    tc.info.blockSize = 64;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnCheckerTiling, HiF4PaNzBlockSizeDivisibility)
{
    PagedAttentionChecker checker;
    // PA_NZ 分支: 白名单值必然满足 16/64 整除, 通过
    HiF4CheckerCase tc;
    tc.info.kvLayout = QfaLayout::PA_NZ;
    tc.info.blockSize = 256;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
    // 非 PA_NZ 布局跳过整除分支
    tc.info.kvLayout = QfaLayout::PA_BNBD;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
}

TEST(QuantFlashAttnCheckerTiling, HiF4PaRequiresBlockTableAndSequsedKv)
{
    PagedAttentionChecker checker;
    HiF4CheckerCase tc;
    tc.info.opParamInfo.blockTable.tensor = nullptr;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
    HiF4CheckerCase noSeq;
    noSeq.info.opParamInfo.sequsedKv.tensor = nullptr;
    EXPECT_EQ(checker.CheckFeature(noSeq.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4NonPagedRejectsBlockTable)
{
    // 非 PA 场景传入 block_table 应失败
    PagedAttentionChecker checker;
    HiF4CheckerCase tc(false); // BNSD, pageAttentionFlag=false
    tc.info.opParamInfo.blockTable.tensor = &tc.blockTableTensor;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4NonContiguousKeyRejected)
{
    PagedAttentionChecker checker;
    HiF4CheckerCase tc;
    tc.info.keyStrides = &tc.badKeyStride;
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_FAILED);
}

TEST(QuantFlashAttnCheckerTiling, HiF4ContiguousKeyAccepted)
{
    PagedAttentionChecker checker;
    {
        HiF4CheckerCase tc;
        // 显式逐维连续 stride
        tc.info.keyStrides = &tc.goodKeyStride;
        EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
    }
    {
        HiF4CheckerCase tc;
        // GE 紧凑写法 {1} 表示整体连续
        tc.info.keyStrides = &tc.compactKeyStride;
        EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
    }
}

TEST(QuantFlashAttnCheckerTiling, HiF4NonPagedContiguityPath)
{
    // 非 PA 场景: 走通用"非 PA 均需连续"分支, strides 为空时通过
    PagedAttentionChecker checker;
    HiF4CheckerCase tc(false);
    EXPECT_EQ(checker.CheckFeature(tc.info), ge::GRAPH_SUCCESS);
    // 非 PA 且显式非连续 key: 失败
    HiF4CheckerCase bad(false);
    bad.info.keyStrides = &bad.badKeyStride;
    EXPECT_EQ(checker.CheckFeature(bad.info), ge::GRAPH_FAILED);
}
} // namespace QuantFlashAttnUT
