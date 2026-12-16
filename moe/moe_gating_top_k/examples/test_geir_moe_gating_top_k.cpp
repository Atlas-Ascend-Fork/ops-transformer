/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <cmath>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include "assert.h"

#include "graph/graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "fusion_ops.h"
#include "nn_other.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define ADD_INPUT(intputIndex, intputName, intputDtype, inputShape) \
    vector<int64_t> placeholder##intputIndex##_shape = inputShape; \
    auto placeholder##intputIndex = op::Data("placeholder" + intputIndex).set_attr_index(0); \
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
    placeholder##intputIndex.update_input_desc_x(placeholder##intputIndex##_desc); \
    input.push_back(tensor_placeholder##intputIndex); \
    graph.AddOp(placeholder##intputIndex); \
    moe_gating_top_k_op.set_input_##intputName(placeholder##intputIndex); \
    inputs.push_back(placeholder##intputIndex);

#define ADD_INPUT_ATTR(attrName, attrValue) moe_gating_top_k_op.set_attr_##attrName(attrValue);

#define ADD_CONST_INPUT(intputIndex, intputName, intputDtype, inputShape) \
    vector<int64_t> placeholder##intputIndex##_shape = inputShape; \
    auto placeholder##intputIndex = op::Const("placeholder" + intputIndex); \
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
    placeholder##intputIndex.SetAttr("value", tensor_placeholder##intputIndex); \
    placeholder##intputIndex.update_output_desc_y(placeholder##intputIndex##_desc); \
    graph.AddOp(placeholder##intputIndex); \
    moe_gating_top_k_op.set_input_##intputName(placeholder##intputIndex); \
    moe_gating_top_k_op.update_input_desc_##intputName(placeholder##intputIndex##_desc); \
    inputs.push_back(placeholder##intputIndex);

#define ADD_OUTPUT(outputIndex, outputName, outputDtype, outputShape) \
    TensorDesc outputName##outputIndex##_desc = TensorDesc(ge::Shape(outputShape), FORMAT_ND, outputDtype); \
    moe_gating_top_k_op.update_output_desc_##outputName(outputName##outputIndex##_desc);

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
    uint32_t dilation = 1;
    uint32_t oneByte = 1;
    uint32_t twoByte = 2;
    uint32_t fourByte = 4;
    uint32_t eightByte = 8;

    if (dt == ge::DT_FLOAT) {
        dilation = fourByte;
    } else if (dt == ge::DT_FLOAT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_BF16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_UINT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_UINT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_INT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_UINT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_INT8) {
        dilation = oneByte;
    }
    return dilation;
}

uint16_t FloatToFp16Bits(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127;
    uint32_t mant = bits & 0x007FFFFFU;
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exp < -14) {
        return sign;
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13));
}

float Fp16BitsToFloat(uint16_t raw)
{
    uint32_t sign = (raw >> 15) & 0x1U;
    uint32_t exp = (raw >> 10) & 0x1FU;
    uint32_t mant = raw & 0x3FFU;
    if (exp == 0) {
        return (sign != 0 ? -1.0f : 1.0f) * (static_cast<float>(mant) / 1024.0f) / 16384.0f;
    }
    if (exp == 31) {
        return (mant == 0) ? (sign != 0 ? -HUGE_VALF : HUGE_VALF) : NAN;
    }
    return (sign != 0 ? -1.0f : 1.0f) * (1.0f + static_cast<float>(mant) / 1024.0f) *
           std::ldexp(1.0f, static_cast<int>(exp) - 15);
}

template <typename T>
vector<uint8_t> MakeFilledBuffer(size_t size, T value)
{
    vector<T> buf(size, value);
    const uint8_t* begin = reinterpret_cast<const uint8_t*>(buf.data());
    return vector<uint8_t>(begin, begin + size * sizeof(T));
}

int32_t GenOnesData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, DataType data_type,
                    int value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    vector<uint8_t> data;
    if (data_type == ge::DT_FLOAT) {
        data = MakeFilledBuffer<float>(size, static_cast<float>(value));
    } else if (data_type == ge::DT_FLOAT16) {
        data = MakeFilledBuffer<uint16_t>(size, FloatToFp16Bits(static_cast<float>(value)));
    } else {
        printf("%s - ERROR - [XIR]: Unsupported input data type %d\n", GetTime().c_str(), static_cast<int>(data_type));
        return FAILED;
    }
    input_tensor = Tensor(input_tensor_desc, data.data(), data.size());
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp;
    fp = fopen(bin_file.c_str(), "w");
    fwrite(inputData, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs,
                     std::vector<Operator>& outputs, Graph& graph)
{
    Status ret = SUCCESS;
    // 自定义代码：添加单算子定义到图中
    auto moe_gating_top_k_op = op::MoeGatingTopK("test_geir_moe_gating_top_k");

    // shape定义
    std::vector<int64_t> inputShape = {3, 256};
    std::vector<int64_t> biasShape = {256};
    std::vector<int64_t> outShape = {3, 8};
    std::vector<int64_t> expertIdOutShape = {3, 8};
    std::vector<int64_t> normOutShape = {3, 256};

    // 添加输入（顺序严格匹配 proto.h）
    ADD_INPUT(1, x, inDtype, inputShape);
    ADD_INPUT(2, bias, inDtype, biasShape);

    // 添加输出（顺序严格匹配 proto.h）
    ADD_OUTPUT(1, y, inDtype, outShape);
    ADD_OUTPUT(2, expert_idx, DT_INT32, expertIdOutShape);
    ADD_OUTPUT(3, out, DT_FLOAT, normOutShape);

    // 添加属性
    ADD_INPUT_ATTR(k, 8);
    ADD_INPUT_ATTR(out_flag, true);

    outputs.push_back(moe_gating_top_k_op);
    // 添加完毕
    return SUCCESS;
}

int main()
{
    const char* graph_name = "tc_ge_irrun_test";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge using ge global options success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    char* endptr;

    DataType inDtype = DT_FLOAT16;
    std::cout << inDtype << std::endl;

    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {

    };
    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    ge::Session* session = new Session(build_options);

    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: Start to add compute graph to ir session\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {

    };
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);

    printf("%s - INFO - [XIR]: Session add ir compute graph to ir session success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: dump graph to txt\n", GetTime().c_str());
    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());
    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Run graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    int input_num = input.size();
    for (int i = 0; i < input_num; i++) {
        std::cout << "input " << i << " dtype :  " << input[i].GetTensorDesc().GetDataType() << std::endl;
        string input_file = "./tc_ge_irrun_test_0008_npu_input_" + std::to_string(i) + ".bin";
        uint8_t* input_data_i = input[i].GetData();
        int64_t input_shape = input[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th input, input shape size =" << input_shape << std::endl;
        uint32_t data_size = input_shape * GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        WriteDataToFile((const char*)input_file.c_str(), data_size, input_data_i);
    }

    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        DataType outputDtype = output[i].GetTensorDesc().GetDataType();
        std::cout << "output " << i << " dtype :  " << outputDtype << std::endl;
        string output_file = "./tc_ge_irrun_test_0008_npu_output_" + std::to_string(i) + ".bin";
        uint8_t* output_data_i = output[i].GetData();
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th output, output shape size =" << output_shape << std::endl;
        uint32_t data_size = output_shape * GetDataTypeSize(outputDtype);
        WriteDataToFile((const char*)output_file.c_str(), data_size, output_data_i);
        for (int64_t j = 0; j < output_shape; j++) {
            if (outputDtype == ge::DT_FLOAT) {
                LOG_PRINT("result[%ld] is: %f\n", j, reinterpret_cast<float*>(output_data_i)[j]);
            } else if (outputDtype == ge::DT_FLOAT16) {
                LOG_PRINT("result[%ld] is: %f\n", j, Fp16BitsToFloat(reinterpret_cast<uint16_t*>(output_data_i)[j]));
            } else if (outputDtype == ge::DT_INT32) {
                LOG_PRINT("result[%ld] is: %d\n", j, reinterpret_cast<int32_t*>(output_data_i)[j]);
            } else {
                printf("%s - ERROR - [XIR]: Unsupported output data type %d, skip printing\n", GetTime().c_str(),
                       static_cast<int>(outputDtype));
                break;
            }
        }
    }

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::string error_str(error_msg.GetString());
    std::cout << "Error message: " << error_str << std::endl;
    ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
    std::string warning_str(warning_msg.GetString());
    std::cout << "Warning message: " << warning_str << std::endl;
    printf("%s - INFO - [XIR]: Start to finalize ir graph session\n", GetTime().c_str());
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}
