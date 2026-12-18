/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <float.h>
#include <array>
#include <vector>
#include "gtest/gtest.h"
#include <gmock/gmock.h>
#include "test_allto_all_matmul_api_ut_param.h"
#include "../../../op_api/aclnn_allto_all_matmul_v2.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/op_errno.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class TestAclnnAlltoAllMatmulV2 : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformNpuArch(Ops::Base::DAV_3510);
        cout << "TestAclnnAlltoAllMatmulV2 SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        cout << "TestAclnnAlltoAllMatmulV2 TearDown" << endl;
    }
};

// ut用例结构体
struct AlltoAllMatmulV2AclnnTestParam {
    // 用例名
    string caseName;
    // 通信域卡数，ut测试默认为2
    int world_size;
    // 数据形状
    vector<int64_t> x1Shape;             // x1数据shape，正常为（BS，H1）
    vector<int64_t> x2Shape;             // x2数据shape，正常为（H1，H2）
    vector<int64_t> biasShape;           // bias数据shape，正常为（H2）
    vector<int64_t> outputShape;         // output数据shape，正常为（BS，H2）
    vector<int64_t> alltoalloutputShape; // alltoalloutput数据shape，正常为（BS/ranksize，H1*ranksize）
    // 数据类型
    aclDataType x1Dtype;             // x1数据dtype，仅支持bfloat16和float16
    aclDataType x2Dtype;             // x2数据dtype，仅支持bfloat16和float16
    aclDataType biasDtype;           // bias数据dtype，仅支持float32
    aclDataType outputDtype;         // output数据dtype，支持bfloat16、float16和float32
    aclDataType alltoalloutputDtype; // alltoalloutput数据dtype，仅支持bfloat16和float16
    // 数据格式
    aclFormat x1Format;             // x1数据format，仅支持ND
    aclFormat x2Format;             // x2数据format，仅支持ND
    aclFormat biasFormat;           // bias数据format，仅支持ND
    aclFormat outputFormat;         // output数据format，仅支持ND
    aclFormat alltoalloutputFormat; // alltoalloutputoutput数据format，仅支持ND
    // 其它属性
    vector<int64_t> alltoAllAxesOptional; // alltoall数据交换的方向，只能为空或者[-2,-1]
    char* group;                          // 通信域标识，字符串，长度要求（0，128）
    const char* commMode;                 // 新增：通信引擎参数
    bool transposeX1;                     // x1是否转置，现不支持为true
    bool transposeX2;                     // x2是否转置，为true时x2shape为（H2，H1）
    // ut用例期望返回状态
    aclnnStatus aclnnStatusUt; // 期望状态
};

static AlltoAllMatmulV2AclnnTestParam casesParamsV2[] = {
    // 正常用例
    // 25条，caseid按照[算子名-x1x2output_dtype-alltoallout_dtype-biasDtype-format-transpose-id]构成，按bias分组
    // ========================bfloat16 系列（12条）========================
    // 1. Bias=BF16 (4)
    {"AclnnAlltoAllMatmulV2-bf16-bf16-biasbf16-nd-notrans-01",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-bf16-null-biasbf16-nd-notrans-02",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-bf16-bf16-biasbf16-nd-trans-03",
     2,
     {256, 64},
     {256, 128},
     {256},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     true,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-bf16-null-biasbf16-nd-trans-04",
     2,
     {256, 64},
     {256, 128},
     {256},
     {128, 256},
     {},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     true,
     ACLNN_SUCCESS},
    // 2. Bias=FLOAT32 (4)
    {"AclnnAlltoAllMatmulV2-bf16-bf16-biasf32-nd-notrans-05",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_FLOAT,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-bf16-null-biasf32-nd-notrans-06",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_BF16,
     ACL_BF16,
     ACL_FLOAT,
     ACL_BF16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-bf16-bf16-biasf32-nd-trans-07",
     2,
     {256, 64},
     {256, 128},
     {256},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_FLOAT,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     true,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-bf16-null-biasf32-nd-trans-08",
     2,
     {256, 64},
     {256, 128},
     {256},
     {128, 256},
     {},
     ACL_BF16,
     ACL_BF16,
     ACL_FLOAT,
     ACL_BF16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     true,
     ACLNN_SUCCESS},
    // 3. Bias=Null (4)
    {"AclnnAlltoAllMatmulV2-bf16-bf16-biasnull-nd-notrans-09",
     2,
     {256, 64},
     {128, 256},
     {},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_DT_UNDEFINED,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-bf16-null-biasnull-nd-notrans-10",
     2,
     {256, 64},
     {128, 256},
     {},
     {128, 256},
     {},
     ACL_BF16,
     ACL_BF16,
     ACL_DT_UNDEFINED,
     ACL_BF16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-bf16-bf16-biasnull-nd-trans-11",
     2,
     {256, 64},
     {256, 128},
     {},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_DT_UNDEFINED,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     true,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-bf16-null-biasnull-nd-trans-12",
     2,
     {256, 64},
     {256, 128},
     {},
     {128, 256},
     {},
     ACL_BF16,
     ACL_BF16,
     ACL_DT_UNDEFINED,
     ACL_BF16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     true,
     ACLNN_SUCCESS},
    // ========================float16 系列（12条）========================
    // 1. Bias=FP16 (4)
    {"AclnnAlltoAllMatmulV2-fp16-fp16-biasfp16-nd-notrans-13",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-fp16-null-biasfp16-nd-notrans-14",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-fp16-fp16-biasfp16-nd-trans-15",
     2,
     {256, 64},
     {256, 128},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     true,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-fp16-null-biasfp16-nd-trans-16",
     2,
     {256, 64},
     {256, 128},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     true,
     ACLNN_SUCCESS},
    // 2. Bias=FLOAT32 (4)
    {"AclnnAlltoAllMatmulV2-fp16-fp16-biasf32-nd-notrans-17",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-fp16-null-biasf32-nd-notrans-18",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-fp16-fp16-biasf32-nd-trans-19",
     2,
     {256, 64},
     {256, 128},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     true,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-fp16-null-biasf32-nd-trans-20",
     2,
     {256, 64},
     {256, 128},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     true,
     ACLNN_SUCCESS},
    // 3. Bias=Null (4)
    {"AclnnAlltoAllMatmulV2-fp16-fp16-biasnull-nd-notrans-21",
     2,
     {256, 64},
     {128, 256},
     {},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-fp16-null-biasnull-nd-notrans-22",
     2,
     {256, 64},
     {128, 256},
     {},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-fp16-fp16-biasnull-nd-trans-23",
     2,
     {256, 64},
     {256, 128},
     {},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     true,
     ACLNN_SUCCESS},
    {"AclnnAlltoAllMatmulV2-fp16-null-biasnull-nd-trans-24",
     2,
     {256, 64},
     {256, 128},
     {},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     true,
     ACLNN_SUCCESS},
    // 空tensor场景 1条
    {"AclnnAlltoAllMatmulV2-x1_empty_tensor",
     2,
     {0, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},

    // 异常用例 23条，caseid按照[error-算子名-异常原因-id]构成
    // 1. x1 dtype不合法(ACL_INT8)
    {"error-AclnnAlltoAllMatmulV2-x1dtype_invalid-01",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_INT8,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 2. x2 dtype不合法 (ACL_UINT8)
    {"error-AclnnAlltoAllMatmulV2-x2dtype_invalid-02",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_UINT8,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 3. bias dtype不合法 不等于xdtype或float32(ACL_BF16)
    {"error-AclnnAlltoAllMatmulV2-biasdtype_invalid_03",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_BF16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 4. output dtype不合法
    {"error-AclnnAlltoAllMatmulV2-outdtype_mismatch-04",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 5. alltoallout dtype不合法
    {"error-AclnnAlltoAllMatmulV2-alltoalloutdtype_unsupport-05",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 6. 空tensor (1)
    // 6.1 x1有维度为0
    {"error-AclnnAlltoAllMatmulV2-x1empty-06",
     2,
     {256, 0},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 6.2 x2有维度为0，first dim
    {"error-AclnnAlltoAllMatmulV2-x2empty-07",
     2,
     {256, 64},
     {0, 256},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 6.3 x2有维度为0，second dim
    {"error-AclnnAlltoAllMatmulV2-x2empty-08",
     2,
     {256, 64},
     {128, 0},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 7. format为私有格式(5)
    {"error-AclnnAlltoAllMatmulV2-private_fmt1-09",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_FRACTAL_Z,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    {"error-AclnnAlltoAllMatmulV2-private_fmt2-10",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_FRACTAL_Z,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    {"error-AclnnAlltoAllMatmulV2-private_fmt3-11",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_FRACTAL_Z,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    {"error-AclnnAlltoAllMatmulV2-private_fmt4-12",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_FRACTAL_Z,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    {"error-AclnnAlltoAllMatmulV2-private_fmt5-13",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_FRACTAL_Z,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 8. AlltoAllAxes不合法
    {"error-AclnnAlltoAllMatmulV2-invalid_axes-14",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {3, 2, 1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 9. group不合法
    // 9.1 group为空
    {"error-AclnnAlltoAllMatmulV2-group_empty-15",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 9.2 group长度超过128(group自带'\0'，所以超过127就算异常)
    {"error-AclnnAlltoAllMatmulV2-group_extralong-16",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "01234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123456789012"
     "345678901234567",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 10. transposeX1=true
    {"error-AclnnAlltoAllMatmulV2-transx1-17",
     2,
     {64, 256},
     {128, 256},
     {256},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     true,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 11. shape不合法
    // 11.1 x1维度不合法
    {"error-AclnnAlltoAllMatmulV2-invalid_x1dim-18",
     2,
     {256, 64, 32},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 11.2 x2维度不合法
    {"error-AclnnAlltoAllMatmulV2-invalid_x2dim-19",
     2,
     {256, 64},
     {128, 256, 32},
     {256},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 11.3 output维度不合法
    {"error-AclnnAlltoAllMatmulV2-invalid_outputdim-20",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256, 32},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 11.4 alltoallout维度不合法
    {"error-AclnnAlltoAllMatmulV2-invalid_alltoalloutdim-21",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128, 32},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 11.5 bias维度不合法
    {"error-AclnnAlltoAllMatmulV2-invalid_biasdim-22",
     2,
     {256, 64},
     {128, 256},
     {256, 32},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 11.6 bias shape不合法
    {"error-AclnnAlltoAllMatmulV2-mismatch_biasshape-23",
     2,
     {256, 64},
     {128, 256},
     {32},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 12 comm_mode不合法
    {"error-AclnnAlltoAllMatmulV2-wrong-commMode-24",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "aicpu",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID}};

static void TestV2OneParamCase(const AlltoAllMatmulV2AclnnTestParam& param)
{
    std::cout << "run case " << param.caseName << std::endl;
    // 从结构体list中获取实际用例属性
    vector<int64_t> x1Shape = param.x1Shape;
    vector<int64_t> x2Shape = param.x2Shape;
    vector<int64_t> biasShape = param.biasShape;
    vector<int64_t> outputShape = param.outputShape;
    vector<int64_t> alltoalloutShape = param.alltoalloutputShape;
    aclDataType x1Dtype = param.x1Dtype;
    aclDataType x2Dtype = param.x2Dtype;
    aclDataType biasDtype = param.biasDtype;
    aclDataType outputDtype = param.outputDtype;
    aclDataType alltoalloutDtype = param.alltoalloutputDtype;
    aclFormat x1Format = param.x1Format;
    aclFormat x2Format = param.x2Format;
    aclFormat biasFormat = param.biasFormat;
    aclFormat outputFormat = param.outputFormat;
    aclFormat alltoalloutFormat = param.alltoalloutputFormat;
    vector<int64_t> axesAcl = param.alltoAllAxesOptional;
    aclIntArray* alltoAllAxesOptional = aclCreateIntArray(axesAcl.data(), axesAcl.size());
    const char* group = param.group;
    const char* commMode = param.commMode;
    bool transposeX1 = param.transposeX1;
    bool transposeX2 = param.transposeX2;
    aclnnStatus retStatus = param.aclnnStatusUt;
    TensorDesc x1 = TensorDesc(x1Shape, x1Dtype, x1Format);
    TensorDesc x2 = TensorDesc(x2Shape, x2Dtype, x2Format);
    TensorDesc output = TensorDesc(outputShape, outputDtype, outputFormat);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet;
    aclOpExecutor* executor = nullptr;
    if (biasShape.empty() && alltoalloutShape.empty()) {
        auto ut = OP_API_UT(aclnnAlltoAllMatmulV2,
                            INPUT(x1, x2, nullptr, alltoAllAxesOptional, group, commMode, transposeX1, transposeX2),
                            OUTPUT(output, nullptr));
        aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    } else if (biasShape.empty()) {
        TensorDesc alltoallout = TensorDesc(alltoalloutShape, alltoalloutDtype, alltoalloutFormat);
        auto ut = OP_API_UT(aclnnAlltoAllMatmulV2,
                            INPUT(x1, x2, nullptr, alltoAllAxesOptional, group, commMode, transposeX1, transposeX2),
                            OUTPUT(output, alltoallout));
        aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    } else if (alltoalloutShape.empty()) {
        TensorDesc bias = TensorDesc(biasShape, biasDtype, biasFormat);
        auto ut = OP_API_UT(aclnnAlltoAllMatmulV2,
                            INPUT(x1, x2, bias, alltoAllAxesOptional, group, commMode, transposeX1, transposeX2),
                            OUTPUT(output, nullptr));
        aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    } else {
        TensorDesc bias = TensorDesc(biasShape, biasDtype, biasFormat);
        TensorDesc alltoallout = TensorDesc(alltoalloutShape, alltoalloutDtype, alltoalloutFormat);
        auto ut = OP_API_UT(aclnnAlltoAllMatmulV2,
                            INPUT(x1, x2, bias, alltoAllAxesOptional, group, commMode, transposeX1, transposeX2),
                            OUTPUT(output, alltoallout));
        aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    }
    if (retStatus == ACLNN_SUCCESS) {
        EXPECT_NE(aclRet, ACLNN_ERR_PARAM_INVALID);
    } else {
        EXPECT_EQ(aclRet, retStatus);
    }
    std::cout << "end case " << param.caseName << std::endl;
}

TEST_F(TestAclnnAlltoAllMatmulV2, casesParams)
{
    if (std::size(casesParamsV2) != 0) {
        uint64_t numCases = sizeof(casesParamsV2) / sizeof(casesParamsV2[0]);
        for (size_t idx = 0; idx < numCases; idx += 1) {
            TestV2OneParamCase(casesParamsV2[idx]);
        }
    }
}

// Phase-2 must succeed as a no-op after the empty-tensor phase-1 early exit.
TEST_F(TestAclnnAlltoAllMatmulV2, EmptyTensorM0Phase2Noop)
{
    op::SetPlatformNpuArch(Ops::Base::DAV_3510);
    TensorDesc x1Desc = TensorDesc({0, 64}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2Desc = TensorDesc({128, 256}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc biasDesc = TensorDesc({256}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc outputDesc = TensorDesc({0, 256}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc alltoAllOutDesc = TensorDesc({0, 128}, ACL_BF16, ACL_FORMAT_ND);
    vector<int64_t> axesData = {-2, -1};
    aclIntArray* alltoAllAxesOptional = aclCreateIntArray(axesData.data(), axesData.size());
    aclTensor* x1 = DescToAclContainer(x1Desc);
    aclTensor* x2 = DescToAclContainer(x2Desc);
    aclTensor* bias = DescToAclContainer(biasDesc);
    aclTensor* output = DescToAclContainer(outputDesc);
    aclTensor* alltoAllOut = DescToAclContainer(alltoAllOutDesc);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet =
        aclnnAlltoAllMatmulV2GetWorkspaceSize(x1, x2, bias, alltoAllAxesOptional, "ut_test_allto_all_matmul", "ai_cpu",
                                              false, false, output, alltoAllOut, &workspaceSize, &executor);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
    EXPECT_NE(executor, nullptr);
    if (executor != nullptr) {
        EXPECT_EQ(aclnnAlltoAllMatmulV2(nullptr, workspaceSize, executor, nullptr), ACLNN_SUCCESS);
    }
    delete executor;
    Release(x1);
    Release(x2);
    Release(bias);
    Release(output);
    Release(alltoAllOut);
    aclDestroyIntArray(alltoAllAxesOptional);
}

// workspaceSize 为 0 且 executor 为空时，第二段应报错，不能按空 tensor no-op 处理。
TEST_F(TestAclnnAlltoAllMatmulV2, MissingExecutorReturnsInner)
{
    EXPECT_EQ(aclnnAlltoAllMatmulV2(nullptr, 0, nullptr, nullptr), ACLNN_ERR_INNER);
}

// 960dt(ascend960dt/DAV_9201) commMode合法域为{ai_cpu, ccu}(门禁1放开, 对齐950双模),
// 独立fixture mock DAV_9201平台
class TestAclnnAlltoAllMatmulV2A6 : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformNpuArch(Ops::Base::DAV_9201);
        cout << "TestAclnnAlltoAllMatmulV2A6 SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        cout << "TestAclnnAlltoAllMatmulV2A6 TearDown" << endl;
    }
};

// 960dt commMode门禁用例: ccu通过 / ai_cpu回归 / 缺省按ai_cpu回归 / aiv等非法值拒绝(161002)
static AlltoAllMatmulV2AclnnTestParam casesParamsV2A6[] = {
    // 1. ccu正向(原被门禁1拒绝"A6 has no CCU engine", 现已放开): fp16 + bias fp16 + alltoallout产出
    {"AclnnAlltoAllMatmulV2-a6-ccu-01",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ccu",
     false,
     false,
     ACLNN_SUCCESS},
    // 2. ai_cpu默认回归: 合法值行为不变
    {"AclnnAlltoAllMatmulV2-a6-aicpu-01",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    // 3. 缺省回归(aclnn接口commMode为必传字符串, GE IR属性缺省为"ai_cpu", 以"ai_cpu"表达默认行为;
    //    bias/alltoallout均空, 覆盖全可选输入缺省分支)
    {"AclnnAlltoAllMatmulV2-a6-default-01",
     2,
     {256, 64},
     {128, 256},
     {},
     {128, 256},
     {},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FLOAT16,
     ACL_DT_UNDEFINED,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS},
    // 4. aiv为960dt平台非法值, 拒绝(161002, expected为"ccu" or "ai_cpu")
    {"error-AclnnAlltoAllMatmulV2-a6-wrong-commMode-aiv-01",
     2,
     {256, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FLOAT16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "aiv",
     false,
     false,
     ACLNN_ERR_PARAM_INVALID},
    // 5. 空tensor场景(x1第一维bs=0): 960dt/960pr 走 DealWithEmptyTensor 空tensor早退分支
    {"AclnnAlltoAllMatmulV2-a6-x1-empty-tensor",
     2,
     {0, 64},
     {128, 256},
     {256},
     {128, 256},
     {128, 128},
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_BF16,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     ACL_FORMAT_ND,
     {-2, -1},
     "ut_test_allto_all_matmul",
     "ai_cpu",
     false,
     false,
     ACLNN_SUCCESS}};

TEST_F(TestAclnnAlltoAllMatmulV2A6, casesParams)
{
    if (std::size(casesParamsV2A6) != 0) {
        uint64_t numCases = sizeof(casesParamsV2A6) / sizeof(casesParamsV2A6[0]);
        for (size_t idx = 0; idx < numCases; idx += 1) {
            TestV2OneParamCase(casesParamsV2A6[idx]);
        }
    }
}

// 非连续 x1/bias/output/alltoAllOut 应在第一段被拒（161002），而非按连续布局静默写坏；
// 含全连续正例（证明 fixture 本身合法）与 BS=1 边界正例（长度为 1 的轴 stride 无关紧要）。
static void RunAlltoAllMatmulNonContiguousRejectCase(const char* commMode, op::SocVersion soc)
{
    auto originalSocVersion = op::GetCurrentPlatformInfo().GetSocVersion();
    op::SetPlatformSocVersion(soc);
    TensorDesc x1 = TensorDesc({4, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2 = TensorDesc({16, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_ND);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // 0) 全连续正例：与后续负例相同的 shape/dtype/axes/group/commMode
    {
        TensorDesc output = TensorDesc({2, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
        TensorDesc alltoallout = TensorDesc({2, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
        int64_t axes[2] = {-2, -1};
        aclIntArray* alltoAllAxes = aclCreateIntArray(axes, 2);
        auto ut = OP_API_UT(aclnnAlltoAllMatmulV2,
                            INPUT(x1, x2, bias, alltoAllAxes, "ut_test_allto_all_matmul", commMode, false, false),
                            OUTPUT(output, alltoallout));
        EXPECT_NE(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
    }
    // 1) 非连续 output：view(2,8)、strides{16,1}、storage(2,16)（对应 base[:, :8] 切片）
    {
        TensorDesc output = TensorDesc({2, 8}, ACL_FLOAT16, ACL_FORMAT_ND, {16, 1}, 0, {2, 16});
        int64_t axes[2] = {-2, -1};
        aclIntArray* alltoAllAxes = aclCreateIntArray(axes, 2);
        auto ut = OP_API_UT(aclnnAlltoAllMatmulV2,
                            INPUT(x1, x2, bias, alltoAllAxes, "ut_test_allto_all_matmul", commMode, false, false),
                            OUTPUT(output, nullptr));
        EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
    }
    // 2) 非连续 alltoAllOut：view(2,32)、strides{64,1}、storage(2,64)
    {
        TensorDesc output = TensorDesc({2, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
        TensorDesc alltoallout = TensorDesc({2, 32}, ACL_FLOAT16, ACL_FORMAT_ND, {64, 1}, 0, {2, 64});
        int64_t axes[2] = {-2, -1};
        aclIntArray* alltoAllAxes = aclCreateIntArray(axes, 2);
        auto ut = OP_API_UT(aclnnAlltoAllMatmulV2,
                            INPUT(x1, x2, bias, alltoAllAxes, "ut_test_allto_all_matmul", commMode, false, false),
                            OUTPUT(output, alltoallout));
        EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
    }
    // 3) 非连续 x1：view(4,16)、strides{1,4}、storage(16,4)（转置视图）
    {
        TensorDesc x1View = TensorDesc({4, 16}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 4}, 0, {16, 4});
        TensorDesc output = TensorDesc({2, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
        int64_t axes[2] = {-2, -1};
        aclIntArray* alltoAllAxes = aclCreateIntArray(axes, 2);
        auto ut = OP_API_UT(aclnnAlltoAllMatmulV2,
                            INPUT(x1View, x2, bias, alltoAllAxes, "ut_test_allto_all_matmul", commMode, false, false),
                            OUTPUT(output, nullptr));
        EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
    }
    // 4) 非连续 bias：view(8)、stride{2}、storage(16)
    {
        TensorDesc biasView = TensorDesc({8}, ACL_FLOAT16, ACL_FORMAT_ND, {2}, 0, {16});
        TensorDesc output = TensorDesc({2, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
        int64_t axes[2] = {-2, -1};
        aclIntArray* alltoAllAxes = aclCreateIntArray(axes, 2);
        auto ut = OP_API_UT(aclnnAlltoAllMatmulV2,
                            INPUT(x1, x2, biasView, alltoAllAxes, "ut_test_allto_all_matmul", commMode, false, false),
                            OUTPUT(output, nullptr));
        EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
    }
    // 5) BS=1 边界：x1=[1,16]、strides{1,1}，长度为 1 的轴 stride 无关紧要，应被接受
    {
        TensorDesc x1Single = TensorDesc({1, 16}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 1}, 0, {1, 16});
        TensorDesc output = TensorDesc({2, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
        int64_t axes[2] = {-2, -1};
        aclIntArray* alltoAllAxes = aclCreateIntArray(axes, 2);
        auto ut = OP_API_UT(aclnnAlltoAllMatmulV2,
                            INPUT(x1Single, x2, bias, alltoAllAxes, "ut_test_allto_all_matmul", commMode, false, false),
                            OUTPUT(output, nullptr));
        EXPECT_NE(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
    }

    // 恢复平台，避免影响同 suite 后续用例（如 gtest_shuffle 乱序执行）
    op::SetPlatformSocVersion(originalSocVersion);
}

TEST_F(TestAclnnAlltoAllMatmulV2, NonContiguousRejectedA2)
{
    RunAlltoAllMatmulNonContiguousRejectCase("aiv", op::SocVersion::ASCEND910B);
}

TEST_F(TestAclnnAlltoAllMatmulV2, NonContiguousRejectedA3)
{
    RunAlltoAllMatmulNonContiguousRejectCase("ai_cpu", op::SocVersion::ASCEND910_93);
}

// 960pr(ascend960pr/DAV_9202) commMode合法域为{ai_cpu, ccu}(门禁1放开, 对齐950双模),
// 独立fixture mock DAV_9202平台, 镜像960dt fixture并复用其门禁参数表casesParamsV2A6(行为一致)
class TestAclnnAlltoAllMatmulV2A6Pr : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformNpuArch(Ops::Base::DAV_9202);
        cout << "TestAclnnAlltoAllMatmulV2A6Pr SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        cout << "TestAclnnAlltoAllMatmulV2A6Pr TearDown" << endl;
    }
};

TEST_F(TestAclnnAlltoAllMatmulV2A6Pr, casesParams)
{
    if (std::size(casesParamsV2A6) != 0) {
        uint64_t numCases = sizeof(casesParamsV2A6) / sizeof(casesParamsV2A6[0]);
        for (size_t idx = 0; idx < numCases; idx += 1) {
            TestV2OneParamCase(casesParamsV2A6[idx]);
        }
    }
}

// 960pr 直调 launch 入口(v2 直接委派 base launch): 覆盖 launch 侧 NnopbaseSetHcclServerType 的
// A6 arch 链(9201/9202 判定; executor 空指针在链后按 PARAM_NULLPTR 拒绝, 链本身已被评估)
TEST_F(TestAclnnAlltoAllMatmulV2A6Pr, LaunchCcuCommMode)
{
    op::ScopedPlatformNpuArch scopedNpuArch9202(Ops::Base::DAV_9202);
    char workspace[64] = {};
    (void)aclnnAlltoAllMatmulV2(workspace, sizeof(workspace), nullptr, nullptr);
}

static void RunAlltoAllMatmulV2SlicedX2Rejected(::NpuArch npuArch)
{
    op::ScopedPlatformNpuArch archScope(npuArch);
    TensorDesc x1 = TensorDesc({256, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2 = TensorDesc({128, 128}, ACL_FLOAT16, ACL_FORMAT_ND, {256, 2}, 0, {128, 256});
    TensorDesc bias = TensorDesc({128}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc output = TensorDesc({128, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    int64_t axes[2] = {-2, -1};
    aclIntArray* alltoAllAxes = aclCreateIntArray(axes, 2);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ut = OP_API_UT(aclnnAlltoAllMatmulV2,
                        INPUT(x1, x2, bias, alltoAllAxes, "ut_test_allto_all_matmul", "ai_cpu", false, false),
                        OUTPUT(output, nullptr));
    EXPECT_EQ(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(TestAclnnAlltoAllMatmulV2, NonContiguousSlicedX2Rejected)
{
    RunAlltoAllMatmulV2SlicedX2Rejected(Ops::Base::DAV_3510);
}

TEST_F(TestAclnnAlltoAllMatmulV2, NonContiguousSlicedX2Rejected960Dt)
{
    RunAlltoAllMatmulV2SlicedX2Rejected(Ops::Base::DAV_9201);
}

TEST_F(TestAclnnAlltoAllMatmulV2, NonContiguousSlicedX2Rejected960Pr)
{
    RunAlltoAllMatmulV2SlicedX2Rejected(Ops::Base::DAV_9202);
}

TEST_F(TestAclnnAlltoAllMatmulV2, TransposedViewX2Accepted)
{
    op::ScopedPlatformNpuArch archScope(Ops::Base::DAV_3510);
    TensorDesc x1 = TensorDesc({256, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    // w: [32,128] 连续，x2 = w.t() -> view [128,32]、strides {1,128}
    TensorDesc x2 = TensorDesc({128, 32}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 128}, 0, {32, 128});
    TensorDesc bias = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc output = TensorDesc({128, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    int64_t axes[2] = {-2, -1};
    aclIntArray* alltoAllAxes = aclCreateIntArray(axes, 2);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ut = OP_API_UT(aclnnAlltoAllMatmulV2,
                        INPUT(x1, x2, bias, alltoAllAxes, "ut_test_allto_all_matmul", "ai_cpu", false, false),
                        OUTPUT(output, nullptr));
    EXPECT_NE(ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor), ACLNN_ERR_PARAM_INVALID);
}

static void RunAlltoAllMatmulV2EmptyX1SlicedX2Accepted(::NpuArch npuArch)
{
    op::ScopedPlatformNpuArch archScope(npuArch);
    TensorDesc x1Desc = TensorDesc({0, 64}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2Desc = TensorDesc({128, 128}, ACL_BF16, ACL_FORMAT_ND, {256, 2}, 0, {128, 256});
    TensorDesc biasDesc = TensorDesc({128}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc outputDesc = TensorDesc({0, 128}, ACL_BF16, ACL_FORMAT_ND);
    int64_t axesData[2] = {-2, -1};
    aclIntArray* alltoAllAxes = aclCreateIntArray(axesData, 2);
    aclTensor* x1 = DescToAclContainer(x1Desc);
    aclTensor* x2 = DescToAclContainer(x2Desc);
    aclTensor* bias = DescToAclContainer(biasDesc);
    aclTensor* output = DescToAclContainer(outputDesc);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet =
        aclnnAlltoAllMatmulV2GetWorkspaceSize(x1, x2, bias, alltoAllAxes, "ut_test_allto_all_matmul", "ai_cpu", false,
                                              false, output, nullptr, &workspaceSize, &executor);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
    EXPECT_NE(executor, nullptr);
    if (executor != nullptr) {
        EXPECT_EQ(aclnnAlltoAllMatmulV2(nullptr, workspaceSize, executor, nullptr), ACLNN_SUCCESS);
    }
    delete executor;
    Release(x1);
    Release(x2);
    Release(bias);
    Release(output);
    aclDestroyIntArray(alltoAllAxes);
}

TEST_F(TestAclnnAlltoAllMatmulV2, EmptyX1WithSlicedX2Accepted)
{
    RunAlltoAllMatmulV2EmptyX1SlicedX2Accepted(Ops::Base::DAV_3510);
}

TEST_F(TestAclnnAlltoAllMatmulV2, EmptyX1WithSlicedX2Accepted960Dt)
{
    RunAlltoAllMatmulV2EmptyX1SlicedX2Accepted(Ops::Base::DAV_9201);
}

TEST_F(TestAclnnAlltoAllMatmulV2, EmptyX1WithSlicedX2Accepted960Pr)
{
    RunAlltoAllMatmulV2EmptyX1SlicedX2Accepted(Ops::Base::DAV_9202);
}
