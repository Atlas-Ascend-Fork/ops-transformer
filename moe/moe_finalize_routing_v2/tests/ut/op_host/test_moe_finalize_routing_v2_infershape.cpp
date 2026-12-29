/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infer_shape_context_faker.h"
#include "infer_datatype_context_faker.h"
#include "infer_shape_case_executor.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "common/include/op_host/op_const_def_transformer.h"

namespace {

std::vector<gert::InfershapeContextPara::OpAttr> DropPadModeAttr(int64_t mode)
{
    return {{"drop_pad_mode", Ops::Transformer::AnyValue::CreateFrom<int64_t>(mode)},
            {"zero_expert_range",
             Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
            {"copy_expert_range",
             Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
            {"constant_expert_range",
             Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>{-1, -1})},
            {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)}};
}
} // namespace

class MoeFinalizeRoutingV2Proto : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MoeFinalizeRoutingV2Proto SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MoeFinalizeRoutingV2Proto TearDown" << std::endl;
    }
};

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_infershape_0)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_infershape_1)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 1, 5}, {6, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(1));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_error_shape_0)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5, 1}, {3, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_error_shape_1)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 1, 5}, {6, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(5));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_error_shape_2)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 1, 5}, {6, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5, 1}, {3, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_error_shape_3)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 1, 5}, {6, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5, 1}, {3, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(1));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_error_shape_4) // drop_pad_mode=1
{
    gert::InfershapeContextPara infershapeContextPara(
        "MoeFinalizeRoutingV2",
        {
            {{{6, 1, 6, 1, 5}, {6, 1, 6, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        DropPadModeAttr(1));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_error_shape_5) // drop_pad_mode=0
{
    gert::InfershapeContextPara infershapeContextPara(
        "MoeFinalizeRoutingV2",
        {
            {{{6, 1, 6, 1, 5}, {6, 1, 6, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_error_shape_6)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 1, 5}, {6, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 1}, {6, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_error_shape_7)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 1, 5}, {6, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5, 1}, {3, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_error_shape_8)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 1, 5}, {6, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2, 1}, {3, 2, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_error_shape_9)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 1, 5}, {6, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2, 1}, {3, 2, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_infershape_mode2)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(2));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_infershape_mode3)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 1, 5}, {6, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(3));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

namespace {
using InfershapeDesc = gert::InfershapeContextPara::TensorDescription;
using InfershapeAttr = gert::InfershapeContextPara::OpAttr;

// An absent optional input
const InfershapeDesc kAbsentInput = {{{}, {}}, ge::DT_UNDEFINED, ge::FORMAT_ND};

constexpr size_t MOE_FINALIZE_ROUTING_V2_INPUT_COUNT = 12;

gert::StorageShape SameShape(const gert::Shape& shape)
{
    gert::StorageShape storage;
    storage.MutableOriginShape() = shape;
    storage.MutableStorageShape() = shape;
    return storage;
}

// Builds the infershape context of a quantized input with the runtime semantics: a Tensor is generated only for
// the inputs that are actually provided, and the instance count of an absent optional input is 0, so that
// GetOptionalInputTensor / GetOptionalInputShape returns a null pointer for it. Quantized inputs do not use x,
// alpha1, alpha2 or v.
gert::InfershapeContextPara BuildQuantizedPara(const InfershapeDesc& expandedX, const InfershapeDesc& expandedRowIdx,
                                               const InfershapeDesc& x1, const InfershapeDesc& x2,
                                               const InfershapeDesc& bias, const InfershapeDesc& scales,
                                               const InfershapeDesc& expertIdx, const InfershapeDesc& expandedXScale,
                                               const std::vector<InfershapeAttr>& attrs)
{
    std::vector<InfershapeDesc> descs;
    std::vector<uint32_t> instanceNums(MOE_FINALIZE_ROUTING_V2_INPUT_COUNT, 0);
    auto add = [&](size_t index, const InfershapeDesc& desc) {
        if (desc.dtype_ != ge::DT_UNDEFINED) {
            descs.push_back(desc);
            instanceNums[index] = 1;
        }
    };
    add(0, expandedX);
    add(1, expandedRowIdx);
    add(2, x1);
    add(3, x2);
    add(4, bias);
    add(5, scales);
    add(6, expertIdx);
    add(11, expandedXScale);
    gert::InfershapeContextPara para("MoeFinalizeRoutingV2", descs, {{{{}, {}}, ge::DT_BF16, ge::FORMAT_ND}}, attrs);
    para.inputInstanceNum_ = instanceNums;
    para.outputInstanceNum_ = {1};
    return para;
}
} // namespace

// MXFP8 infershape regression: dynamic/unknown dims (-1) for 3D droppad must be
// accepted, not rejected as E*C overflow. Covers the OP_CHECK_IF at L421 where
// dim0 > 0 && dim1 > 0 distinguishes "unknown dims" from "real overflow".
// Mode 3 (drop pad, row), E=4, C=5, H=128, R=E*C=20, k=1, N=10.
TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_infershape_mx8_mode3)
{
    auto infershapeContextPara =
        BuildQuantizedPara({{{4, 5, 128}, {4, 5, 128}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                           InfershapeDesc{SameShape(gert::Shape{10}), ge::DT_INT32, ge::FORMAT_ND}, kAbsentInput,
                           kAbsentInput, kAbsentInput, kAbsentInput, kAbsentInput,
                           {{{20, 4}, {20, 4}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND}, DropPadModeAttr(3));
    std::vector<std::vector<int64_t>> expectOutputShape = {{10, 128}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Exercise the unknown-dims path of the mode 3 branch: dim0 or dim1 is -1,
// making rows = UNKNOWN_DIM_VALUE_ (-1). The scale's R matches at -1.
// Output stays (10, 128) since it only depends on indexCount/k and H,
// not on E or C.
TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_infershape_mx8_mode3_e_unknown)
{
    auto infershapeContextPara =
        BuildQuantizedPara({{{-1, 5, 128}, {-1, 5, 128}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                           InfershapeDesc{SameShape(gert::Shape{10}), ge::DT_INT32, ge::FORMAT_ND}, kAbsentInput,
                           kAbsentInput, kAbsentInput, kAbsentInput, kAbsentInput,
                           {{{-1, 4}, {-1, 4}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND}, DropPadModeAttr(3));
    std::vector<std::vector<int64_t>> expectOutputShape = {{10, 128}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_infershape_mx8_mode3_c_unknown)
{
    auto infershapeContextPara =
        BuildQuantizedPara({{{4, -1, 128}, {4, -1, 128}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                           InfershapeDesc{SameShape(gert::Shape{10}), ge::DT_INT32, ge::FORMAT_ND}, kAbsentInput,
                           kAbsentInput, kAbsentInput, kAbsentInput, kAbsentInput,
                           {{{-1, 4}, {-1, 4}}, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND}, DropPadModeAttr(3));
    std::vector<std::vector<int64_t>> expectOutputShape = {{10, 128}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_row_idx)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_bias)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-1, -1}, {-1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_skip1)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_scales)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{-1, 5}, {-1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-1, -1}, {-1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_error_mismatch_row)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{4, 5}, {4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_dynamic_shape_0)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(1));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_dynamic_shape_1)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{-1, -1, -1}, {-1, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-1}, {-1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{
                                                                -1,
                                                                -1,
                                                            },
                                                            {
                                                                -1,
                                                                -1,
                                                            }},
                                                           ge::DT_FLOAT,
                                                           ge::FORMAT_ND},
                                                          {{{
                                                                -1,
                                                                -1,
                                                            },
                                                            {
                                                                -1,
                                                                -1,
                                                            }},
                                                           ge::DT_FLOAT,
                                                           ge::FORMAT_ND},
                                                          {{{
                                                                -1,
                                                                -1,
                                                            },
                                                            {
                                                                -1,
                                                                -1,
                                                            }},
                                                           ge::DT_FLOAT,
                                                           ge::FORMAT_ND},
                                                          {{{
                                                                -1,
                                                                -1,
                                                            },
                                                            {
                                                                -1,
                                                                -1,
                                                            }},
                                                           ge::DT_FLOAT,
                                                           ge::FORMAT_ND},
                                                          {{{
                                                                -1,
                                                                -1,
                                                            },
                                                            {
                                                                -1,
                                                                -1,
                                                            }},
                                                           ge::DT_INT32,
                                                           ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(1));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_expanded_x_dim)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{-1, 5}, {-1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_expanded_row_idx_dim)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-1}, {-1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_skip1_partial_dim)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{-1, 5}, {-1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_skip2_partial_dim)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-1, 5}, {-1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_expert_idx_partial_dim)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-1, 2}, {-1, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_bias_rank)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_skip1_rank)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_skip2_rank)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_scales_rank)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_unknown_expert_idx_rank)
{
    gert::InfershapeContextPara infershapeContextPara("MoeFinalizeRoutingV2",
                                                      {
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{6, 5}, {6, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      DropPadModeAttr(0));
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// infer dataType
TEST_F(MoeFinalizeRoutingV2Proto, dtype_infer_0)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto data_type_func = spaceRegistry->GetOpImpl("MoeFinalizeRoutingV2")->infer_datatype;
    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT;
        ge::DataType input_ref1 = ge::DT_INT32;
        ge::DataType output_ref = ge::DT_FLOAT;
        auto context_holder =
            gert::InferDataTypeContextFaker()
                .NodeIoNum(7, 1)
                .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeOutputTd(0, ge::FORMAT_ND, ge::FORMAT_ND)
                .InputDataTypes({&input_ref, &input_ref1, &input_ref, &input_ref, &input_ref, &input_ref, &input_ref1})
                .OutputDataTypes({&output_ref})
                .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetOutputDataType(0), output_ref);
    }
}

TEST_F(MoeFinalizeRoutingV2Proto, dtype_infer_err1)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto data_type_func = spaceRegistry->GetOpImpl("MoeFinalizeRoutingV2")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT;
        ge::DataType input_ref1 = ge::DT_INT32;
        ge::DataType output_ref = ge::DT_FLOAT;
        auto context_holder =
            gert::InferDataTypeContextFaker()
                .NodeIoNum(7, 1)
                .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeOutputTd(0, ge::FORMAT_ND, ge::FORMAT_ND)
                .InputDataTypes({&input_ref1, &input_ref1, &input_ref, &input_ref, &input_ref, &input_ref, &input_ref1})
                .OutputDataTypes({&output_ref})
                .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_FAILED);
    }
}

TEST_F(MoeFinalizeRoutingV2Proto, dtype_infer_err2)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto data_type_func = spaceRegistry->GetOpImpl("MoeFinalizeRoutingV2")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT;
        ge::DataType input_ref1 = ge::DT_INT32;
        ge::DataType output_ref = ge::DT_FLOAT;
        auto context_holder =
            gert::InferDataTypeContextFaker()
                .NodeIoNum(7, 1)
                .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeOutputTd(0, ge::FORMAT_ND, ge::FORMAT_ND)
                .InputDataTypes({&input_ref, &input_ref, &input_ref, &input_ref, &input_ref, &input_ref, &input_ref1})
                .OutputDataTypes({&output_ref})
                .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_FAILED);
    }
}

TEST_F(MoeFinalizeRoutingV2Proto, dtype_infer_err3)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto data_type_func = spaceRegistry->GetOpImpl("MoeFinalizeRoutingV2")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT;
        ge::DataType input_ref1 = ge::DT_INT32;
        ge::DataType output_ref = ge::DT_FLOAT;
        auto context_holder =
            gert::InferDataTypeContextFaker()
                .NodeIoNum(7, 1)
                .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeOutputTd(0, ge::FORMAT_ND, ge::FORMAT_ND)
                .InputDataTypes({&input_ref, &input_ref1, &input_ref1, &input_ref, &input_ref, &input_ref, &input_ref1})
                .OutputDataTypes({&output_ref})
                .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_FAILED);
    }
}

TEST_F(MoeFinalizeRoutingV2Proto, dtype_infer_err4)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto data_type_func = spaceRegistry->GetOpImpl("MoeFinalizeRoutingV2")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT;
        ge::DataType input_ref1 = ge::DT_INT32;
        ge::DataType output_ref = ge::DT_FLOAT;
        auto context_holder =
            gert::InferDataTypeContextFaker()
                .NodeIoNum(7, 1)
                .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeOutputTd(0, ge::FORMAT_ND, ge::FORMAT_ND)
                .InputDataTypes({&input_ref, &input_ref1, &input_ref, &input_ref, &input_ref, &input_ref1, &input_ref1})
                .OutputDataTypes({&output_ref})
                .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_FAILED);
    }
}

TEST_F(MoeFinalizeRoutingV2Proto, dtype_infer_err5)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto data_type_func = spaceRegistry->GetOpImpl("MoeFinalizeRoutingV2")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT;
        ge::DataType input_ref1 = ge::DT_INT32;
        ge::DataType output_ref = ge::DT_FLOAT;
        auto context_holder =
            gert::InferDataTypeContextFaker()
                .NodeIoNum(7, 1)
                .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                .NodeOutputTd(0, ge::FORMAT_ND, ge::FORMAT_ND)
                .InputDataTypes({&input_ref, &input_ref1, &input_ref, &input_ref, &input_ref, &input_ref, &input_ref})
                .OutputDataTypes({&output_ref})
                .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_FAILED);
    }
}

TEST_F(MoeFinalizeRoutingV2Proto, dtype_infer_mxfp4)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto impl = registry->GetOpImpl("MoeFinalizeRoutingV2");
    ASSERT_NE(impl, nullptr);
    const auto infer = impl->infer_datatype;
    ASSERT_NE(infer, nullptr);
    const std::vector<ge::DataType> validTypes = {
        ge::DT_FLOAT4_E2M1, ge::DT_INT32,     ge::DT_BF16,      ge::DT_BF16,      ge::DT_BF16,      ge::DT_FLOAT,
        ge::DT_INT32,       ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_FLOAT8_E8M0};
    constexpr size_t validCase = 0;
    const size_t missingScaleCase = validTypes.size();
    // Exercise the valid combination, invalid auxiliary types and a missing scale.
    for (size_t invalidInput = validCase; invalidInput <= missingScaleCase; ++invalidInput) {
        auto types = validTypes;
        if (invalidInput == missingScaleCase) {
            types.back() = ge::DT_UNDEFINED;
        } else if (invalidInput != validCase) {
            types[invalidInput] = types[invalidInput] == ge::DT_UNDEFINED ? ge::DT_BF16 : ge::DT_FLOAT16;
        }
        std::vector<void*> inputs;
        inputs.reserve(types.size());
        for (auto& type : types) {
            inputs.push_back(&type);
        }
        ge::DataType output = ge::DT_UNDEFINED;
        auto holder = gert::InferDataTypeContextFaker()
                          .NodeIoNum(types.size(), 1)
                          .IrInstanceNum(std::vector<uint32_t>(types.size(), 1))
                          .InputDataTypes(inputs)
                          .OutputDataTypes({&output})
                          .Build();
        auto context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(infer(context), invalidInput == validCase ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED)
            << "invalid input index: " << invalidInput;
        if (invalidInput == validCase) {
            EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
        }
    }
}

TEST_F(MoeFinalizeRoutingV2Proto, dtype_infer_ignores_expanded_x_scale_for_float)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto impl = registry->GetOpImpl("MoeFinalizeRoutingV2");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);

    for (auto scale : {ge::DT_FLOAT8_E8M0, ge::DT_INT32}) {
        std::vector<ge::DataType> types(12, ge::DT_UNDEFINED);
        types[0] = ge::DT_BF16;
        types[1] = ge::DT_INT32;
        types.back() = scale;
        std::vector<void*> inputs;
        for (auto& type : types) {
            inputs.push_back(&type);
        }
        ge::DataType output = ge::DT_UNDEFINED;
        auto holder = gert::InferDataTypeContextFaker()
                          .NodeIoNum(types.size(), 1)
                          .IrInstanceNum(std::vector<uint32_t>(types.size(), 1))
                          .InputDataTypes(inputs)
                          .OutputDataTypes({&output})
                          .Build();
        auto context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
    }
}

TEST_F(MoeFinalizeRoutingV2Proto, dtype_infer_mxfp8)
{
    // Named slot indices of the V5 signature (0-based input order), used by the cases below.
    enum Slot : size_t {
        SLOT_X1 = 2,
        SLOT_X2 = 3,
        SLOT_BIAS = 4,
        SLOT_SCALES = 5,
        SLOT_X = 7,
        SLOT_ALPHA1 = 8,
        SLOT_ALPHA2 = 9,
        SLOT_V = 10,
    };

    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto impl = registry->GetOpImpl("MoeFinalizeRoutingV2");
    ASSERT_NE(impl, nullptr);
    const auto infer = impl->infer_datatype;
    ASSERT_NE(infer, nullptr);

    std::vector<ge::DataType> validTypes = {ge::DT_FLOAT8_E4M3FN, ge::DT_INT32,     ge::DT_BF16,
                                            ge::DT_BF16,          ge::DT_BF16,      ge::DT_FLOAT,
                                            ge::DT_INT32,         ge::DT_UNDEFINED, ge::DT_UNDEFINED,
                                            ge::DT_UNDEFINED,     ge::DT_UNDEFINED, ge::DT_FLOAT8_E8M0};

    // The context keeps raw pointers into these variables, so both live in the
    // enclosing scope of every infer() call below.
    std::vector<ge::DataType> types = validTypes;
    ge::DataType output = ge::DT_UNDEFINED;
    auto buildHolder = [&types, &output]() {
        std::vector<void*> inputs;
        inputs.reserve(types.size());
        for (auto& type : types) {
            inputs.push_back(&type);
        }
        return gert::InferDataTypeContextFaker()
            .NodeIoNum(types.size(), 1)
            .IrInstanceNum(std::vector<uint32_t>(types.size(), 1))
            .InputDataTypes(inputs)
            .OutputDataTypes({&output})
            .Build();
    };

    for (auto quantDtype : {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2}) {
        {
            // The valid combination infers a BF16 output.
            types = validTypes;
            output = ge::DT_UNDEFINED;
            auto holder = buildHolder();
            auto context = holder.GetContext<gert::InferDataTypeContext>();
            EXPECT_EQ(infer(context), ge::GRAPH_SUCCESS);
            EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
        }
        // x1/x2/bias must be BF16 and scales must be FLOAT32 for quantized inputs.
        for (Slot slot : {SLOT_X1, SLOT_X2, SLOT_BIAS, SLOT_SCALES}) {
            types = validTypes;
            types[slot] = ge::DT_FLOAT16;
            output = ge::DT_UNDEFINED;
            auto holder = buildHolder();
            auto context = holder.GetContext<gert::InferDataTypeContext>();
            EXPECT_EQ(infer(context), ge::GRAPH_FAILED) << "aux slot: " << slot;
        }
        // MXFP8 requires empty special expert inputs.
        for (Slot slot : {SLOT_X, SLOT_ALPHA1, SLOT_ALPHA2, SLOT_V}) {
            types = validTypes;
            types[slot] = ge::DT_BF16;
            output = ge::DT_UNDEFINED;
            auto holder = buildHolder();
            auto context = holder.GetContext<gert::InferDataTypeContext>();
            EXPECT_EQ(infer(context), ge::GRAPH_FAILED) << "special expert slot: " << slot;
        }
        {
            // The dequantization scale is required for MXFP8.
            types = validTypes;
            types.back() = ge::DT_UNDEFINED;
            output = ge::DT_UNDEFINED;
            auto holder = buildHolder();
            auto context = holder.GetContext<gert::InferDataTypeContext>();
            EXPECT_EQ(infer(context), ge::GRAPH_FAILED);
        }
        {
            // The scale dtype must be E8M0.
            types = validTypes;
            types.back() = ge::DT_FLOAT;
            output = ge::DT_UNDEFINED;
            auto holder = buildHolder();
            auto context = holder.GetContext<gert::InferDataTypeContext>();
            EXPECT_EQ(infer(context), ge::GRAPH_FAILED);
        }
        {
            // Regression: a non-quantized expanded_x must reject FP8 auxiliary inputs.
            // IsValidType covers only non-quantized paths, so an E4M3FN x1 alongside
            // a BF16 expanded_x fails dtype inference.
            for (Slot slot : {SLOT_X1, SLOT_X2, SLOT_BIAS, SLOT_SCALES}) {
                types = validTypes;
                types[0] = ge::DT_BF16;
                types[slot] = quantDtype;
                output = ge::DT_UNDEFINED;
                auto holder = buildHolder();
                auto context = holder.GetContext<gert::InferDataTypeContext>();
                EXPECT_EQ(infer(context), ge::GRAPH_FAILED) << "non-quantized aux slot: " << slot;
            }
        }
    }
}

// HIFLOAT4: K is resolved by the common rule (dim 1 of scales when scales is present, otherwise the attribute
// k) and the output is (index length / K, H). The dequantization scale is FLOAT of shape (R, H/64),
TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_infershape_hif4)
{
    struct Case {
        int64_t mode;
        int64_t k;
        int64_t indexCount;
        gert::Shape expandedX;
        gert::Shape scale;
        bool withScales;
        ge::graphStatus status;
        std::vector<int64_t> output;
    };
    // The width of the scale is H/64 = 2 when H = 128
    for (const auto& c : {Case{0, 2, 6, {8, 128}, {8, 2}, false, ge::GRAPH_SUCCESS, {3, 128}},
                          Case{2, 2, 6, {8, 128}, {8, 2}, true, ge::GRAPH_SUCCESS, {3, 128}},
                          // In drop/pad mode R = E*C
                          Case{1, 2, 6, {4, 5, 128}, {20, 2}, true, ge::GRAPH_SUCCESS, {3, 128}},
                          Case{3, 2, 6, {4, 5, 128}, {20, 2}, false, ge::GRAPH_SUCCESS, {3, 128}},
                          Case{0, 1, 5, {5, 128}, {5, 2}, false, ge::GRAPH_SUCCESS, {5, 128}},
                          // R may be smaller than NUM_ROWS*K; routes outside [0, R) are skipped
                          Case{0, 2, 8, {6, 128}, {6, 2}, false, ge::GRAPH_SUCCESS, {4, 128}},
                          // Tiling requires NUM_ROWS > 0, so an empty index is rejected by infershape
                          Case{0, 2, 0, {0, 128}, {0, 2}, false, ge::GRAPH_FAILED, {}},
                          Case{0, 2, 0, {8, 128}, {8, 2}, false, ge::GRAPH_FAILED, {}},
                          // Unknown dims (-1) skip the checks
                          Case{0, 2, 6, {-1, 128}, {-1, 2}, false, ge::GRAPH_SUCCESS, {3, 128}},
                          Case{3, 2, 6, {-1, 5, 128}, {-1, 2}, false, ge::GRAPH_SUCCESS, {3, 128}},
                          Case{3, 2, 6, {4, -1, 128}, {-1, 2}, false, ge::GRAPH_SUCCESS, {3, 128}},
                          Case{0, 2, -1, {8, 128}, {8, 2}, false, ge::GRAPH_SUCCESS, {-1, 128}},
                          Case{0, 2, 6, {5, -1}, {5, -1}, false, ge::GRAPH_SUCCESS, {3, -1}},
                          // H must be a multiple of 64
                          Case{0, 2, 6, {8, 96}, {8, 1}, false, ge::GRAPH_FAILED, {}},
                          // The row count of the scale must equal the physical rows of expanded_x
                          Case{0, 2, 6, {8, 128}, {9, 2}, false, ge::GRAPH_FAILED, {}},
                          Case{3, 2, 6, {4, 5, 128}, {4, 2}, false, ge::GRAPH_FAILED, {}},
                          // The width of the scale must be H/64
                          Case{0, 2, 6, {8, 128}, {8, 3}, false, ge::GRAPH_FAILED, {}},
                          // The old logical-row layout (NUM_ROWS, K, H/64) is no longer accepted
                          Case{0, 2, 6, {8, 128}, {3, 2, 2}, false, ge::GRAPH_FAILED, {}},
                          // The index length must be divisible by k, and k must be positive
                          Case{0, 2, 7, {8, 128}, {8, 2}, false, ge::GRAPH_FAILED, {}},
                          Case{0, 0, 6, {8, 128}, {8, 2}, false, ge::GRAPH_FAILED, {}}}) {
        SCOPED_TRACE(testing::Message() << "mode=" << c.mode << " k=" << c.k << " indexCount=" << c.indexCount);
        auto attrs = DropPadModeAttr(c.mode);
        attrs.back() = {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.k)};
        const InfershapeDesc weights =
            c.withScales ? InfershapeDesc{SameShape(gert::Shape{c.indexCount / c.k, c.k}), ge::DT_BF16, ge::FORMAT_ND} :
                           kAbsentInput;
        auto para =
            BuildQuantizedPara(InfershapeDesc{SameShape(c.expandedX), Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND},
                               InfershapeDesc{SameShape(gert::Shape{c.indexCount}), ge::DT_INT32, ge::FORMAT_ND},
                               kAbsentInput, kAbsentInput, kAbsentInput, weights, kAbsentInput,
                               InfershapeDesc{SameShape(c.scale), ge::DT_FLOAT, ge::FORMAT_ND}, attrs);
        ExecuteTestCase(para, c.status, {c.output});
    }
}

// HIFLOAT4: the routing weights scales are optional and must be 2D. K is resolved by the same rule as for
// non-quantized inputs (CheckOptionalShapesAndK), and the output is unknown when the shape of scales is unknown.
// Whether the shape of scales matches the index length is checked by tiling. In drop/pad mode R = E*C, and an
// overflowing product is rejected.
TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_infershape_hif4_scales_and_overflow)
{
    struct Case {
        int64_t mode;
        int64_t k;
        int64_t indexCount;
        gert::Shape expandedX;
        gert::Shape scale;
        gert::Shape scales; // An empty shape means that the routing weights are absent
        ge::graphStatus status;
        std::vector<int64_t> output;
    };
    const int64_t maxDim = 0x7fffffffffffffffLL;
    for (const auto& c : {
             // The routing weights have shape (NUM_ROWS, K)
             Case{0, 2, 6, {8, 128}, {8, 2}, {3, 2}, ge::GRAPH_SUCCESS, {3, 128}},
             Case{3, 2, 6, {4, 5, 128}, {20, 2}, {3, 2}, ge::GRAPH_SUCCESS, {3, 128}},
             Case{0, 1, 5, {5, 128}, {5, 2}, {5, 1}, ge::GRAPH_SUCCESS, {5, 128}},
             // The column count takes part in resolving K (it must equal an explicit k>1);
             // the row count must equal the index length / K
             Case{0, 2, 6, {8, 128}, {8, 2}, {4, 2}, ge::GRAPH_FAILED, {}},
             Case{0, 2, 6, {8, 128}, {8, 2}, {3, 3}, ge::GRAPH_FAILED, {}},
             Case{0, 2, 6, {8, 128}, {8, 2}, {3, 2, 1}, ge::GRAPH_FAILED, {}},
             Case{0, 2, 6, {8, 128}, {8, 2}, {3}, ge::GRAPH_FAILED, {}},
             // Unknown dims or an unknown rank of the routing weights: the output is unknown,
             // as for non-quantized inputs
             Case{0, 2, 6, {8, 128}, {8, 2}, {-1, -1}, ge::GRAPH_SUCCESS, {-1, -1}},
             Case{0, 2, -1, {8, 128}, {8, 2}, {-1, 2}, ge::GRAPH_SUCCESS, {-1, -1}},
             Case{0, 2, 6, {8, 128}, {8, 2}, {-2}, ge::GRAPH_SUCCESS, {-2}},
             // K is resolved as for non-quantized inputs: dim 1 of scales when scales is present, and k
             // (even 0 or negative) is not used; an explicit k>1 that differs is rejected
             Case{0, 0, 6, {8, 128}, {8, 2}, {3, 2}, ge::GRAPH_SUCCESS, {3, 128}},
             Case{0, 1, 6, {8, 128}, {8, 2}, {3, 2}, ge::GRAPH_SUCCESS, {3, 128}},
             Case{0, 3, 6, {8, 128}, {8, 2}, {3, 2}, ge::GRAPH_FAILED, {}},
             Case{0, 0, 6, {8, 128}, {8, 2}, {}, ge::GRAPH_FAILED, {}},
             Case{0, -1, 6, {8, 128}, {8, 2}, {3, 2}, ge::GRAPH_SUCCESS, {3, 128}},
             // An overflowing E*C is rejected in drop/pad mode; large dims that do not overflow pass
             Case{1, 2, 6, {maxDim, maxDim, 128}, {-1, 2}, {}, ge::GRAPH_FAILED, {}},
             Case{3, 2, 6, {maxDim, 1, 128}, {maxDim, 2}, {}, ge::GRAPH_SUCCESS, {3, 128}},
         }) {
        SCOPED_TRACE(testing::Message() << "mode=" << c.mode << " k=" << c.k << " indexCount=" << c.indexCount);
        auto attrs = DropPadModeAttr(c.mode);
        attrs.back() = {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.k)};
        const InfershapeDesc weights =
            c.scales.GetDimNum() == 0 ? kAbsentInput : InfershapeDesc{SameShape(c.scales), ge::DT_BF16, ge::FORMAT_ND};
        auto para =
            BuildQuantizedPara(InfershapeDesc{SameShape(c.expandedX), Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND},
                               InfershapeDesc{SameShape(gert::Shape{c.indexCount}), ge::DT_INT32, ge::FORMAT_ND},
                               kAbsentInput, kAbsentInput, kAbsentInput, weights, kAbsentInput,
                               InfershapeDesc{SameShape(c.scale), ge::DT_FLOAT, ge::FORMAT_ND}, attrs);
        ExecuteTestCase(para, c.status, {c.output});
    }
}

// MXFP8 / MXFP4 use the same K rule as HIFLOAT4 and non-quantized inputs: dim 1 of scales when scales is
// present, otherwise the attribute k (default 1).
TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_infershape_quantized_derives_k_from_scales)
{
    struct Case {
        ge::DataType dtype;
        int64_t k;
        gert::Shape scales; // An empty shape means that the routing weights are absent
        ge::graphStatus status;
        std::vector<int64_t> output;
    };
    // expanded_x=[6,128] (physical rows R=6) and index length 6; the MXFP4 scale is (6,2,2), the MXFP8 scale (6,4)
    for (const auto& c : {
             Case{ge::DT_FLOAT8_E4M3FN, 1, {3, 2}, ge::GRAPH_SUCCESS, {3, 128}},
             Case{ge::DT_FLOAT8_E4M3FN, 2, {3, 2}, ge::GRAPH_SUCCESS, {3, 128}},
             Case{ge::DT_FLOAT8_E4M3FN, 3, {3, 2}, ge::GRAPH_FAILED, {}},
             Case{ge::DT_FLOAT8_E4M3FN, 1, {}, ge::GRAPH_SUCCESS, {6, 128}},
             Case{ge::DT_FLOAT8_E4M3FN, 2, {}, ge::GRAPH_SUCCESS, {3, 128}},
             Case{ge::DT_FLOAT8_E4M3FN, 0, {}, ge::GRAPH_FAILED, {}},
             Case{ge::DT_FLOAT8_E4M3FN, 1, {-1, -1}, ge::GRAPH_SUCCESS, {-1, -1}},
             Case{ge::DT_FLOAT4_E2M1, 1, {3, 2}, ge::GRAPH_SUCCESS, {3, 128}},
             Case{ge::DT_FLOAT4_E2M1, 3, {3, 2}, ge::GRAPH_FAILED, {}},
         }) {
        SCOPED_TRACE(testing::Message() << "dtype=" << c.dtype << " k=" << c.k);
        auto attrs = DropPadModeAttr(0);
        attrs.back() = {"k", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.k)};
        const InfershapeDesc weights =
            c.scales.GetDimNum() == 0 ? kAbsentInput : InfershapeDesc{SameShape(c.scales), ge::DT_FLOAT, ge::FORMAT_ND};
        const bool isMx4 = c.dtype == ge::DT_FLOAT4_E2M1;
        const gert::Shape scale = isMx4 ? gert::Shape{6, 2, 2} : gert::Shape{6, 4};
        auto para = BuildQuantizedPara(InfershapeDesc{SameShape(gert::Shape{6, 128}), c.dtype, ge::FORMAT_ND},
                                       InfershapeDesc{SameShape(gert::Shape{6}), ge::DT_INT32, ge::FORMAT_ND},
                                       kAbsentInput, kAbsentInput, kAbsentInput, weights, kAbsentInput,
                                       InfershapeDesc{SameShape(scale), ge::DT_FLOAT8_E8M0, ge::FORMAT_ND}, attrs);
        ExecuteTestCase(para, c.status, {c.output});
    }
}

// Dtype inference must reject a non-quantized expanded_x that carries an auxiliary input of dtype HIFLOAT4:
// HIFLOAT4 is only valid as the dtype of the quantized main input, not of x1, x2, bias or scales.
TEST_F(MoeFinalizeRoutingV2Proto, dtype_infer_rejects_hifloat4_aux_for_non_quantized_input)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto impl = registry->GetOpImpl("MoeFinalizeRoutingV2");
    ASSERT_NE(impl, nullptr);
    const auto infer = impl->infer_datatype;
    ASSERT_NE(infer, nullptr);

    const std::vector<ge::DataType> base(12, ge::DT_UNDEFINED);
    ge::DataType output = ge::DT_UNDEFINED;
    for (const size_t slot : {2U, 3U, 4U, 5U}) { // x1、x2、bias、scales
        SCOPED_TRACE(testing::Message() << "aux slot: " << slot);
        std::vector<ge::DataType> types = base;
        types[0] = ge::DT_BF16;
        types[1] = ge::DT_INT32;
        types[slot] = Ops::Transformer::DT_HIFLOAT4;
        std::vector<void*> inputs;
        for (auto& type : types) {
            inputs.push_back(&type);
        }
        auto holder = gert::InferDataTypeContextFaker()
                          .NodeIoNum(types.size(), 1)
                          .IrInstanceNum(std::vector<uint32_t>(types.size(), 1))
                          .InputDataTypes(inputs)
                          .OutputDataTypes({&output})
                          .Build();
        EXPECT_EQ(infer(holder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_FAILED);
    }
}

// The shapes of the auxiliary inputs of quantized inputs are checked during shape inference (known dims only):
// x1 and x2 are (NUM_ROWS, H), scales and expert_idx are (NUM_ROWS, K), the column width of bias is H, and
// NUM_ROWS is the index length divided by K. The relation between the physical rows of expanded_x and the index
// length is not checked: the physical rows may be fewer than the index length, and out-of-range routes are skipped.
TEST_F(MoeFinalizeRoutingV2Proto, moe_finalize_routing_v2_infershape_hif4_aux_shapes)
{
    using TensorDescription = InfershapeDesc;
    const int64_t rows = 6; // Smaller than the index length 8
    const int64_t tokens = 4;
    const int64_t k = 2;
    const int64_t h = 128;
    const TensorDescription x = {SameShape(gert::Shape{rows, h}), Ops::Transformer::DT_HIFLOAT4, ge::FORMAT_ND};
    const TensorDescription idx = {SameShape(gert::Shape{tokens * k}), ge::DT_INT32, ge::FORMAT_ND};
    const TensorDescription scale = {SameShape(gert::Shape{rows, h / 64}), ge::DT_FLOAT, ge::FORMAT_ND};
    const TensorDescription bf16 = {SameShape(gert::Shape{tokens, h}), ge::DT_BF16, ge::FORMAT_ND};
    const TensorDescription bias = {SameShape(gert::Shape{4, h}), ge::DT_BF16, ge::FORMAT_ND};
    const TensorDescription weights = {SameShape(gert::Shape{tokens, k}), ge::DT_BF16, ge::FORMAT_ND};
    const TensorDescription expertIdx = {SameShape(gert::Shape{tokens, k}), ge::DT_INT32, ge::FORMAT_ND};
    const auto run = [&](const TensorDescription& x1, const TensorDescription& x2, const TensorDescription& b,
                         const TensorDescription& w, const TensorDescription& e, ge::graphStatus status,
                         const std::vector<std::vector<int64_t>>& output) {
        auto para = BuildQuantizedPara(x, idx, x1, x2, b, w, e, scale, DropPadModeAttr(2));
        ExecuteTestCase(para, status, output);
    };
    // All auxiliary inputs are provided with matching shapes: fewer physical rows (6) than the index
    // length (8) is allowed
    run(bf16, bf16, bias, weights, expertIdx, ge::GRAPH_SUCCESS, {{tokens, h}});
    // An unknown dim in an auxiliary input is not judged here and the output is unknown as well; tiling
    // checks it at runtime, as for non-quantized inputs
    {
        const TensorDescription x1Unknown = {SameShape(gert::Shape{-1, h}), ge::DT_BF16, ge::FORMAT_ND};
        const TensorDescription biasUnknown = {SameShape(gert::Shape{-1, -1}), ge::DT_BF16, ge::FORMAT_ND};
        run(x1Unknown, bf16, biasUnknown, weights, expertIdx, ge::GRAPH_SUCCESS, {{-1, -1}});
    }
    // Inference fails when any auxiliary input mismatches on its own
    const TensorDescription x1BadWidth = {SameShape(gert::Shape{tokens, 64}), ge::DT_BF16, ge::FORMAT_ND};
    const TensorDescription x2BadRows = {SameShape(gert::Shape{tokens + 1, h}), ge::DT_BF16, ge::FORMAT_ND};
    const TensorDescription biasBadCol = {SameShape(gert::Shape{4, 64}), ge::DT_BF16, ge::FORMAT_ND};
    const TensorDescription weightsBad = {SameShape(gert::Shape{tokens + 1, k}), ge::DT_BF16, ge::FORMAT_ND};
    const TensorDescription expertIdxBad = {SameShape(gert::Shape{tokens, k + 1}), ge::DT_INT32, ge::FORMAT_ND};
    run(x1BadWidth, bf16, bias, weights, expertIdx, ge::GRAPH_FAILED, {});
    run(bf16, x2BadRows, bias, weights, expertIdx, ge::GRAPH_FAILED, {});
    run(bf16, bf16, biasBadCol, weights, expertIdx, ge::GRAPH_FAILED, {});
    run(bf16, bf16, bias, weightsBad, expertIdx, ge::GRAPH_FAILED, {});
    run(bf16, bf16, bias, weights, expertIdxBad, ge::GRAPH_FAILED, {});
}

TEST_F(MoeFinalizeRoutingV2Proto, dtype_infer_hif4)
{
    enum Slot : size_t {
        SLOT_SCALES = 5,
        SLOT_X = 7,
        SLOT_ALPHA1 = 8,
        SLOT_ALPHA2 = 9,
        SLOT_V = 10,
    };
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto impl = registry->GetOpImpl("MoeFinalizeRoutingV2");
    ASSERT_NE(impl, nullptr);
    const auto infer = impl->infer_datatype;
    ASSERT_NE(infer, nullptr);

    // HIFLOAT4 input: x1 / x2 / bias / the routing weights are BF16, and the dequantization scale is FLOAT
    const std::vector<ge::DataType> validTypes = {Ops::Transformer::DT_HIFLOAT4,
                                                  ge::DT_INT32,
                                                  ge::DT_BF16,
                                                  ge::DT_BF16,
                                                  ge::DT_BF16,
                                                  ge::DT_BF16,
                                                  ge::DT_INT32,
                                                  ge::DT_UNDEFINED,
                                                  ge::DT_UNDEFINED,
                                                  ge::DT_UNDEFINED,
                                                  ge::DT_UNDEFINED,
                                                  ge::DT_FLOAT};

    // The context keeps raw pointers into these variables, so both live in the
    // enclosing scope of every infer() call below.
    std::vector<ge::DataType> types = validTypes;
    ge::DataType output = ge::DT_UNDEFINED;
    auto buildHolder = [&types, &output]() {
        std::vector<void*> inputs;
        inputs.reserve(types.size());
        for (auto& type : types) {
            inputs.push_back(&type);
        }
        return gert::InferDataTypeContextFaker()
            .NodeIoNum(types.size(), 1)
            .IrInstanceNum(std::vector<uint32_t>(types.size(), 1))
            .InputDataTypes(inputs)
            .OutputDataTypes({&output})
            .Build();
    };
    auto inferExpect = [&](ge::graphStatus status) {
        output = ge::DT_UNDEFINED;
        auto holder = buildHolder();
        auto context = holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(infer(context), status);
        return context->GetOutputDataType(0);
    };

    EXPECT_EQ(inferExpect(ge::GRAPH_SUCCESS), ge::DT_BF16);
    // The routing weights are optional
    types = validTypes;
    types[SLOT_SCALES] = ge::DT_UNDEFINED;
    EXPECT_EQ(inferExpect(ge::GRAPH_SUCCESS), ge::DT_BF16);
    // The routing weights must be BF16
    for (ge::DataType dtype : {ge::DT_FLOAT, ge::DT_FLOAT16}) {
        types = validTypes;
        types[SLOT_SCALES] = dtype;
        inferExpect(ge::GRAPH_FAILED);
    }
    // x1 / x2 / bias must be BF16
    for (size_t slot : {size_t(2), size_t(3), size_t(4)}) {
        types = validTypes;
        types[slot] = ge::DT_FLOAT16;
        inferExpect(ge::GRAPH_FAILED);
    }
    // Zero / copy / constant experts are not supported
    for (Slot slot : {SLOT_X, SLOT_ALPHA1, SLOT_ALPHA2, SLOT_V}) {
        types = validTypes;
        types[slot] = ge::DT_BF16;
        inferExpect(ge::GRAPH_FAILED);
    }
    // The dequantization scale is required and must be FLOAT
    types = validTypes;
    types.back() = ge::DT_UNDEFINED;
    inferExpect(ge::GRAPH_FAILED);
    types = validTypes;
    types.back() = ge::DT_FLOAT8_E8M0;
    inferExpect(ge::GRAPH_FAILED);
}
