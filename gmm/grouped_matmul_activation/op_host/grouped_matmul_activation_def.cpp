/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"

namespace ops {
namespace {
constexpr int64_t MX_DEQUANT_MODE = 2L;
constexpr int64_t SPLIT_SWIGLU_MODE = 2L;
constexpr float DEFAULT_CLAMP_LIMIT = 7.0F;
constexpr float DEFAULT_GLU_ALPHA = 1.702F;
} // namespace
class GroupedMatmulActivation : public OpDef {
public:
    explicit GroupedMatmulActivation(const char* name) : OpDef(name)
    {
        // Ascend 950 supports MXFP4 WeightNZ and same-type BF16 and FP16 ND tensors.
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT4_E2M1, ge::DT_BF16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("x_scale").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("group_list").ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("weight").ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT4_E2M1, ge::DT_BF16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("weight_scale").ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("bias").ParamType(DYNAMIC)
            .DataType({ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("dequant_mode").AttrType(OPTIONAL).Int(MX_DEQUANT_MODE);
        this->Attr("dequant_dtype").AttrType(OPTIONAL).Int(0);
        this->Attr("act_type").AttrType(OPTIONAL).String("swiglu");
        this->Attr("group_list_type").AttrType(OPTIONAL).Int(0);
        this->Attr("tuning_config").AttrType(OPTIONAL).ListInt({});
        this->Attr("swiglu_mode").AttrType(OPTIONAL).Int(SPLIT_SWIGLU_MODE);
        this->Attr("clamp_limit").AttrType(OPTIONAL).Float(DEFAULT_CLAMP_LIMIT);
        this->Attr("glu_alpha").AttrType(OPTIONAL).Float(DEFAULT_GLU_ALPHA);
        this->Attr("glu_bias").AttrType(OPTIONAL).Float(1.0F);
        // Internal layout attribute: ACLNN derives it from weight/scale strides.
        this->Attr("transpose_weight").AttrType(OPTIONAL).Bool(false);
        OpAICoreConfig config;
        ConfigureCore(config);
        this->AICore().AddConfig("ascend950", config);

        // The 1:1 targets only support the non-quantized ND combinations.
        OpAICoreConfig ndConfig;
        ConfigureCore(ndConfig);
        ndConfig.Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        ndConfig.Input("x_scale").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        ndConfig.Input("group_list").ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        ndConfig.Input("weight").ParamType(DYNAMIC)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        ndConfig.Input("weight_scale").ParamType(DYNAMIC)
            .DataType({ge::DT_FLOAT8_E8M0, ge::DT_FLOAT8_E8M0}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        ndConfig.Input("bias").ParamType(DYNAMIC)
            .DataType({ge::DT_BF16, ge::DT_BF16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        ndConfig.Output("y").ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT16}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->AICore().AddConfig("ascend960dt", ndConfig);
        this->AICore().AddConfig("ascend960pr", ndConfig);
    }

private:
    static void ConfigureCore(OpAICoreConfig& config)
    {
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).PrecisionReduceFlag(true)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque").ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "grouped_matmul_activation_apt");
    }
};
OP_ADD(GroupedMatmulActivation);
} // namespace ops
