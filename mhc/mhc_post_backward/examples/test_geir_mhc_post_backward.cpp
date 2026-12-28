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
 * \file test_geir_mhc_post_backward.cpp
 * \brief GEIR test demo for MhcPostBackward operator, applicable to Ascend 950PR/950DT (SOC_VERSION Ascend950PR)
 */

#include <ctime>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <new>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

#include "../op_graph/mhc_post_backward_proto.h"

#define FAILED (-1)
#define SUCCESS 0

using ge::AscendString;
using ge::DataType;
using ge::FORMAT_ND;
using ge::Graph;
using ge::Operator;
using ge::Session;
using ge::Status;
using ge::Tensor;
using ge::TensorDesc;

namespace {
constexpr int64_t BATCH = 1;
constexpr int64_t SEQ_LEN = 4;
constexpr int64_t HC_MULT = 4;
constexpr int64_t HIDDEN_DIM = 512;
constexpr uint16_t FP16_ONE = 0x3C00;
constexpr char GRAPH_NAME[] = "mhc_post_backward_fp16";
} // namespace

std::string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dtype)
{
    if (dtype == ge::DT_FLOAT) {
        return sizeof(float);
    }
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        return sizeof(uint16_t);
    }
    if (dtype == ge::DT_INT32 || dtype == ge::DT_UINT32) {
        return sizeof(uint32_t);
    }
    if (dtype == ge::DT_INT64 || dtype == ge::DT_UINT64) {
        return sizeof(uint64_t);
    }
    return sizeof(uint8_t);
}

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

int GenTensorData(const std::vector<int64_t>& shape, Tensor& tensor, TensorDesc& desc, DataType dtype)
{
    desc.SetRealDimCnt(shape.size());
    const int64_t elem_num = GetShapeSize(shape);
    const uint32_t dtype_size = GetDataTypeSize(dtype);
    const uint32_t byte_len = static_cast<uint32_t>(elem_num * dtype_size);
    uint8_t* data = new (std::nothrow) uint8_t[byte_len];
    if (data == nullptr) {
        return FAILED;
    }

    if (dtype == ge::DT_FLOAT) {
        auto* float_data = reinterpret_cast<float*>(data);
        for (int64_t i = 0; i < elem_num; ++i) {
            float_data[i] = 1.0f;
        }
    } else {
        auto* half_data = reinterpret_cast<uint16_t*>(data);
        for (int64_t i = 0; i < elem_num; ++i) {
            half_data[i] = FP16_ONE;
        }
    }

    tensor = Tensor(desc, data, byte_len);
    return SUCCESS;
}

int AddDataInput(const std::string& name, uint32_t index, DataType dtype, const std::vector<int64_t>& shape,
                 Graph& graph, std::vector<Tensor>& input_tensors, std::vector<Operator>& input_ops,
                 ge::op::MhcPostBackward& op)
{
    auto data = ge::op::Data(name).set_attr_index(index);
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, dtype);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);

    Tensor tensor;
    if (GenTensorData(shape, tensor, desc, dtype) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate input %s failed\n", GetTime().c_str(), name.c_str());
        return FAILED;
    }

    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    input_tensors.push_back(tensor);
    graph.AddOp(data);
    input_ops.push_back(data);

    if (name == "grad_y") {
        op.set_input_grad_y(data);
    } else if (name == "x") {
        op.set_input_x(data);
    } else if (name == "h_res") {
        op.set_input_h_res(data);
    } else if (name == "h_out") {
        op.set_input_h_out(data);
    } else if (name == "h_post") {
        op.set_input_h_post(data);
    }
    return SUCCESS;
}

int CreateGraph(std::vector<Tensor>& input_tensors, std::vector<Operator>& input_ops, std::vector<Operator>& outputs,
                Graph& graph)
{
    auto mhc_post_backward = ge::op::MhcPostBackward(GRAPH_NAME);

    if (AddDataInput("grad_y", 0, ge::DT_FLOAT16, {BATCH, SEQ_LEN, HC_MULT, HIDDEN_DIM}, graph, input_tensors,
                     input_ops, mhc_post_backward) != SUCCESS) {
        return FAILED;
    }
    if (AddDataInput("x", 1, ge::DT_FLOAT16, {BATCH, SEQ_LEN, HC_MULT, HIDDEN_DIM}, graph, input_tensors, input_ops,
                     mhc_post_backward) != SUCCESS) {
        return FAILED;
    }
    if (AddDataInput("h_res", 2, ge::DT_FLOAT, {BATCH, SEQ_LEN, HC_MULT, HC_MULT}, graph, input_tensors, input_ops,
                     mhc_post_backward) != SUCCESS) {
        return FAILED;
    }
    if (AddDataInput("h_out", 3, ge::DT_FLOAT16, {BATCH, SEQ_LEN, HIDDEN_DIM}, graph, input_tensors, input_ops,
                     mhc_post_backward) != SUCCESS) {
        return FAILED;
    }
    if (AddDataInput("h_post", 4, ge::DT_FLOAT, {BATCH, SEQ_LEN, HC_MULT}, graph, input_tensors, input_ops,
                     mhc_post_backward) != SUCCESS) {
        return FAILED;
    }

    mhc_post_backward.update_output_desc_grad_x(
        TensorDesc(ge::Shape({BATCH, SEQ_LEN, HC_MULT, HIDDEN_DIM}), FORMAT_ND, ge::DT_FLOAT16));
    mhc_post_backward.update_output_desc_grad_h_res(
        TensorDesc(ge::Shape({BATCH, SEQ_LEN, HC_MULT, HC_MULT}), FORMAT_ND, ge::DT_FLOAT));
    mhc_post_backward.update_output_desc_grad_h_out(
        TensorDesc(ge::Shape({BATCH, SEQ_LEN, HIDDEN_DIM}), FORMAT_ND, ge::DT_FLOAT16));
    mhc_post_backward.update_output_desc_grad_h_post(
        TensorDesc(ge::Shape({BATCH, SEQ_LEN, HC_MULT}), FORMAT_ND, ge::DT_FLOAT));

    outputs.push_back(mhc_post_backward);
    return SUCCESS;
}

float Fp16ToFloat(uint16_t fp16)
{
    const uint32_t sign = static_cast<uint32_t>(fp16 & 0x8000U) << 16;
    uint32_t exp = static_cast<uint32_t>((fp16 >> 10) & 0x1FU);
    uint32_t mant = static_cast<uint32_t>(fp16 & 0x3FFU);
    if (exp == 0x1FU) {
        exp = 0xFFU;
    } else if (exp == 0U && mant != 0U) {
        exp = 113U;
        while ((mant & 0x400U) == 0U) {
            mant <<= 1;
            --exp;
        }
        mant &= 0x3FFU;
    } else if (exp != 0U) {
        exp += 112U;
    }
    uint32_t bits = sign | (exp << 23) | (mant << 13);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

bool CheckOutput(const Tensor& tensor, const char* name, float expected)
{
    TensorDesc desc = tensor.GetTensorDesc();
    const uint8_t* data = tensor.GetData();
    const int64_t elem_num = desc.GetShape().GetShapeSize();
    const bool isFp32 = desc.GetDataType() == ge::DT_FLOAT;

    for (int64_t i = 0; i < elem_num; ++i) {
        float value = 0.0f;
        if (isFp32) {
            std::memcpy(&value, data + i * sizeof(float), sizeof(value));
        } else {
            uint16_t fp16 = 0;
            std::memcpy(&fp16, data + i * sizeof(uint16_t), sizeof(fp16));
            value = Fp16ToFloat(fp16);
        }
        if (value != expected) {
            printf("%s - ERROR - [XIR]: %s check FAIL, %s[%lld] = %f, expected %f\n", GetTime().c_str(), name, name,
                   static_cast<long long>(i), value, expected);
            return false;
        }
    }
    printf("%s - INFO - [XIR]: %s check PASS, all %lld elements equal %f\n", GetTime().c_str(), name,
           static_cast<long long>(elem_num), expected);
    return true;
}

int RunCase(Session& session, uint32_t graphId)
{
    Graph graph(GRAPH_NAME);
    std::vector<Tensor> input_tensors;
    std::vector<Operator> input_ops;
    std::vector<Operator> output_ops;

    printf("%s - INFO - [XIR]: Run case %s, grad_y dtype: %d\n", GetTime().c_str(), GRAPH_NAME,
           static_cast<int>(ge::DT_FLOAT16));
    Status ret = CreateGraph(input_tensors, input_ops, output_ops, graph);
    if (ret != SUCCESS) {
        return FAILED;
    }
    graph.SetInputs(input_ops).SetOutputs(output_ops);

    std::map<AscendString, AscendString> graph_options = {};
    ret = session.AddGraph(graphId, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Add graph failed for case %s\n", GetTime().c_str(), GRAPH_NAME);
        return FAILED;
    }

    std::vector<Tensor> output_tensors;
    ret = session.RunGraph(graphId, input_tensors, output_tensors);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed for case %s\n", GetTime().c_str(), GRAPH_NAME);
        ge::AscendString error_msg = ge::GEGetErrorMsgV2();
        ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
        std::cout << "Error message: " << error_msg.GetString() << std::endl;
        std::cout << "Warning message: " << warning_msg.GetString() << std::endl;
        return FAILED;
    }

    printf("%s - INFO - [XIR]: Run graph success for case %s, output num: %zu\n", GetTime().c_str(), GRAPH_NAME,
           output_tensors.size());
    if (output_tensors.size() != 4) {
        return FAILED;
    }

    bool all_pass = CheckOutput(output_tensors[0], "grad_x", static_cast<float>(HC_MULT));
    all_pass = CheckOutput(output_tensors[1], "grad_h_res", static_cast<float>(HIDDEN_DIM)) && all_pass;
    all_pass = CheckOutput(output_tensors[2], "grad_h_out", static_cast<float>(HC_MULT)) && all_pass;
    all_pass = CheckOutput(output_tensors[3], "grad_h_post", static_cast<float>(HIDDEN_DIM)) && all_pass;
    return all_pass ? SUCCESS : FAILED;
}

int main()
{
    printf("%s - INFO - [XIR]: Start to initialize ge\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }

    std::map<AscendString, AscendString> build_options = {};
    auto session = new (std::nothrow) Session(build_options);
    if (session == nullptr) {
        ge::GEFinalize();
        return FAILED;
    }

    ret = RunCase(*session, 0);
    delete session;
    if (ret != SUCCESS) {
        ge::GEFinalize();
        return FAILED;
    }

    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}
