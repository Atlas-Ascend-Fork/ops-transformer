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
 * \file test_geir_causal_conv1d_backward.cpp
 * \brief GEIR example for CausalConv1dBackward operator (training backward).
 */

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "graph/ge_ir_utils.h"
#include "graph/op_proto_defs.h"
#include "graph/operator.h"
#include "graph/types.h"
#include "graph/tensor.h"

using namespace ge;
using std::string;
using std::vector;

const int B = 2;   // batch
const int S = 16;  // seqlen
const int D = 128; // dim
const int K = 4;   // kernel width

#define ADD_INPUT(intputIndex, intputName, intputDtype, inputShape) \
    do { \
        vector<int64_t> placeholder##intputIndex##_shape = inputShape; \
        auto placeholder##intputIndex = op::Data((std::string("placeholder") + std::to_string(intputIndex)).c_str()) \
                                            .set_attr_index(intputIndex - 1); \
        TensorDesc placeholder##intputIndex##_desc = \
            TensorDesc(ge::Shape(placeholder##intputIndex##_shape), FORMAT_ND, intputDtype); \
        placeholder##intputIndex##_desc.SetPlacement(ge::kPlacementHost); \
        placeholder##intputIndex##_desc.SetFormat(FORMAT_ND); \
        Tensor tensor_placeholder##intputIndex; \
        ret = GenOnesData(placeholder##intputIndex##_shape, tensor_placeholder##intputIndex, \
                          placeholder##intputIndex##_desc, intputDtype, 2); \
        if (ret != SUCCESS) { \
            printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str()); \
            return FAILED; \
        } \
        placeholder##intputIndex##_desc.SetRealDimCnt(placeholder##intputIndex##_shape.size()); \
        placeholder##intputIndex.update_input_desc_x(placeholder##intputIndex##_desc); \
        input.push_back(tensor_placeholder##intputIndex); \
        graph.AddOp(placeholder##intputIndex); \
        causal_conv1d_backward.set_input_##intputName(placeholder##intputIndex); \
        inputs.push_back(placeholder##intputIndex); \
    } while (0)

#define LOG_PRINT(message, ...) \
    do { \
        printf(message, ##__VA_ARGS__); \
    } while (0)

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    uint32_t oneByte = 1;
    uint32_t twoByte = 2;
    uint32_t fourByte = 4;
    uint32_t eightByte = 8;

    if (dt == ge::DT_FLOAT) {
        return fourByte;
    } else if (dt == ge::DT_FLOAT16) {
        return twoByte;
    } else if (dt == ge::DT_BF16) {
        return twoByte;
    } else if (dt == ge::DT_INT32) {
        return fourByte;
    } else if (dt == ge::DT_INT64) {
        return eightByte;
    }
    return oneByte;
}

int32_t GenOnesData(vector<int64_t> shapes, Tensor& tensor, TensorDesc& tensor_desc, DataType data_type, int value)
{
    tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * GetDataTypeSize(data_type);
    uint8_t* pData = new (std::nothrow) uint8_t[data_len];
    if (pData == nullptr) {
        printf("%s - ERROR - [XIR]: Allocate input data failed\n", GetTime().c_str());
        return FAILED;
    }
    if (data_type == ge::DT_BF16 || data_type == ge::DT_FLOAT16) {
        uint16_t* pData16 = reinterpret_cast<uint16_t*>(pData);
        const uint16_t encoded = 0x4000; // 2.0 in BF16/FP16
        for (size_t i = 0; i < size; ++i) {
            pData16[i] = encoded;
        }
    } else if (data_type == ge::DT_FLOAT) {
        float* pData32 = reinterpret_cast<float*>(pData);
        for (size_t i = 0; i < size; ++i) {
            pData32[i] = static_cast<float>(value);
        }
    } else if (data_type == ge::DT_INT64) {
        int64_t* pData64 = reinterpret_cast<int64_t*>(pData);
        for (size_t i = 0; i < size; ++i) {
            pData64[i] = static_cast<int64_t>(value);
        }
    } else {
        int32_t* pData32 = reinterpret_cast<int32_t*>(pData);
        for (size_t i = 0; i < size; ++i) {
            pData32[i] = value;
        }
    }
    tensor = Tensor(tensor_desc, pData, data_len);
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp = fopen(bin_file.c_str(), "wb");
    if (fp == nullptr) {
        printf("%s - ERROR - [XIR]: Open file %s failed\n", GetTime().c_str(), bin_file.c_str());
        return FAILED;
    }
    size_t written = fwrite(inputData, sizeof(uint8_t), static_cast<size_t>(data_size), fp);
    int closeRet = fclose(fp);
    if (written != static_cast<size_t>(data_size) || closeRet != 0) {
        printf("%s - ERROR - [XIR]: Write file %s failed\n", GetTime().c_str(), bin_file.c_str());
        return FAILED;
    }
    return SUCCESS;
}

int CreateOppInGraph(std::vector<ge::Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
                     Graph& graph)
{
    Status ret = SUCCESS;

    auto causal_conv1d_backward = op::CausalConv1dBackward("test_geir_causal_conv1d_backward");
    causal_conv1d_backward.set_attr_activation_mode("silu");

    // shapes
    vector<int64_t> grad_y_shape = {B, S, D};
    vector<int64_t> x_shape = {B, S, D};
    vector<int64_t> weight_shape = {K, D};

    // required inputs
    ADD_INPUT(1, grad_y, DT_BF16, grad_y_shape);
    ADD_INPUT(2, x, DT_BF16, x_shape);
    ADD_INPUT(3, weight, DT_BF16, weight_shape);

    // set outputs
    outputs.push_back(causal_conv1d_backward);

    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "tc_ge_irrun_test";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    ret = CreateOppInGraph(input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {};
    printf("%s - INFO - [XIR]: Start to create ir session\n", GetTime().c_str());
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create ir session success\n", GetTime().c_str());

    printf("%s - INFO - [XIR]: Start to add compute graph\n", GetTime().c_str());
    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    printf("%s - INFO - [XIR]: Session add graph success\n", GetTime().c_str());

    printf("%s - INFO - [XIR]: dump graph to txt\n", GetTime().c_str());
    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());

    printf("%s - INFO - [XIR]: Start to run graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    bool execSucceeded = true;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        std::cout << "GE error: " << ge::GEGetErrorMsgV2().GetString() << std::endl;
        printf("%s - INFO - [XIR]: Run graph failed\n", GetTime().c_str());
        execSucceeded = false;
    } else {
        printf("%s - INFO - [XIR]: Run graph success\n", GetTime().c_str());

        int output_num = output.size();
        for (int i = 0; i < output_num; i++) {
            std::cout << "output " << i << " dtype: " << output[i].GetTensorDesc().GetDataType() << std::endl;
            string output_file = "./tc_ge_irrun_test_output_" + std::to_string(i) + ".bin";
            uint8_t* output_data_i = output[i].GetData();
            int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
            std::cout << "this is " << i << "th output, output shape size =" << output_shape << std::endl;
            uint32_t data_size = output_shape * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
            if (WriteDataToFile((const char*)output_file.c_str(), data_size, output_data_i) != SUCCESS) {
                printf("%s - ERROR - [XIR]: Write output %d data failed\n", GetTime().c_str(), i);
                execSucceeded = false;
                break;
            }
        }
    }

    printf("%s - INFO - [XIR]: Start to finalize\n", GetTime().c_str());
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Finalize failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize success\n", GetTime().c_str());
    return execSucceeded ? SUCCESS : FAILED;
}
