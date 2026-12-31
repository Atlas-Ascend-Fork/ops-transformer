/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include "register/op_def_registry.h"

namespace ops {
// Input and output dtype lists form five signatures by matching their indices.
// (x, fn, RMS weight): (FP16, FP32, FP32), (BF16, FP32, FP32), (FP16, FP32, FP16),
// (BF16, FP32, BF16), and (BF16, BF16 packed, FP32).
static const std::vector<ge::DataType> kActivationTypes = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_BF16,
                                                           ge::DT_BF16};
static const std::vector<ge::DataType> kFnTypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16};
static const std::vector<ge::DataType> kRmsWeightTypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                                                          ge::DT_FLOAT};
static const std::vector<ge::DataType> kFloatTypes(5U, ge::DT_FLOAT);
static const std::vector<ge::DataType> kQuantTypes(5U, ge::DT_FLOAT8_E4M3FN);
static const std::vector<ge::DataType> kScaleTypes(5U, ge::DT_FLOAT8_E8M0);
static const std::vector<ge::Format> kFormats(5U, ge::FORMAT_ND);
class MegaMhc : public OpDef {
public:
    explicit MegaMhc(const char* name)
        : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType(kActivationTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();
        this->Input("residual")
            .ParamType(REQUIRED)
            .DataType(kActivationTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();
        this->Input("post_mix")
            .ParamType(REQUIRED)
            .DataType(kFloatTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();
        this->Input("fn")
            .ParamType(REQUIRED)
            .DataType(kFnTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();
        this->Input("mix_scales")
            .ParamType(REQUIRED)
            .DataType(kFloatTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();
        this->Input("mix_bases")
            .ParamType(REQUIRED)
            .DataType(kFloatTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();
        this->Input("rms_norm_1_weight")
            .ParamType(REQUIRED)
            .DataType(kRmsWeightTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();
        this->Input("comb_res_mix")
            .ParamType(OPTIONAL)
            .DataType(kFloatTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();
        this->Input("shifted_prev_mix")
            .ParamType(OPTIONAL)
            .DataType(kFloatTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();
        this->Input("rms_norm_0_weight")
            .ParamType(OPTIONAL)
            .DataType(kRmsWeightTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();
        this->Input("rms_norm_mid_weight")
            .ParamType(OPTIONAL)
            .DataType(kRmsWeightTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats)
            .AutoContiguous();

        this->Output("new_residual")
            .ParamType(REQUIRED)
            .DataType(kActivationTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats);
        this->Output("new_post_mix")
            .ParamType(REQUIRED)
            .DataType(kFloatTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats);
        this->Output("new_comb_res_mix")
            .ParamType(REQUIRED)
            .DataType(kFloatTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats);
        this->Output("new_prev_mix")
            .ParamType(OPTIONAL)
            .DataType(kFloatTypes)
            .Format(kFormats)
            .UnknownShapeFormat(kFormats);
        this->Output("y").ParamType(OPTIONAL).DataType(kActivationTypes).Format(kFormats).UnknownShapeFormat(kFormats);
        this->Output("y_quant").ParamType(OPTIONAL).DataType(kQuantTypes).Format(kFormats).UnknownShapeFormat(kFormats);
        this->Output("y_scale").ParamType(OPTIONAL).DataType(kScaleTypes).Format(kFormats).UnknownShapeFormat(kFormats);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "mega_mhc_apt")
            .ExtendCfgInfo("opInterface.value", "mega_mhc");
        this->AICore().AddConfig("ascend950", config);
        this->Attr("rms_norm_eps").AttrType(OPTIONAL).Float(1e-6f);
        this->Attr("hc_norm_eps").AttrType(OPTIONAL).Float(1e-6f);
        this->Attr("hc_pre_eps").AttrType(OPTIONAL).Float(1e-6f);
        this->Attr("op_impl_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("hc_mult").AttrType(OPTIONAL).Int(4);
        this->Attr("hc_post_scale").AttrType(OPTIONAL).Float(2.0f);
        this->Attr("sinkhorn_eps").AttrType(OPTIONAL).Float(1e-6f);
        this->Attr("num_sinkhorn_iters").AttrType(OPTIONAL).Int(0);
        this->Attr("rms_norm_scale").AttrType(OPTIONAL).Float(1.0f);
        this->Attr("output_mode").AttrType(OPTIONAL).Int(0);
    }
};

OP_ADD(MegaMhc);
} // namespace ops
