/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file na3d_varlen_def.cpp
 * \brief Na3dVarlen —— packed 变长 3D 邻域注意力（前向）算子定义
 *
 * 输入 query/key/value: [N_total, Heads, Dim]，样本沿 dim0 首尾相接打包。
 * 输出 output:          [N_total, Heads, Dim]。
 *
 * 属性（顺序即 tiling 侧索引）：
 *   0 sample_shapes  list<int>  3*S，每样本 (T_i, H_i, W_i)
 *   1 kernel_size    list<int>  3，共享窗口 (kt, kh, kw)
 *   2 is_causal      list<bool> 3，(causal_t, causal_h, causal_w)
 *   3 scale          float      注意力缩放；<=0 表示 Dim ** -0.5
 *
 * dtype：bfloat16 / float16（两字节）。fp32 未被 kernel 的 CV 路径支持
 * （copy-out 的 512B line 假设要求一 token 的 rowBytes 为 128/256），
 * 因此不在算子定义中声明。
 */

#include "register/op_def_registry.h"

namespace ops {
class Na3dVarlen : public OpDef {
public:
    explicit Na3dVarlen(const char *name) : OpDef(name)
    {
        this->Input("query")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});
        this->Input("key")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});
        this->Input("value")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});

        this->Attr("sample_shapes").AttrType(OPTIONAL).ListInt({1, 1, 1});
        this->Attr("kernel_size").AttrType(OPTIONAL).ListInt({3, 3, 3});
        this->Attr("is_causal").AttrType(OPTIONAL).ListBool({false, false, false});
        this->Attr("scale").AttrType(OPTIONAL).Float(0.0f);

        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend910b", aicore_config);
        this->AICore().AddConfig("ascend910_93", aicore_config);
    }
};

OP_ADD(Na3dVarlen);
} // namespace ops
