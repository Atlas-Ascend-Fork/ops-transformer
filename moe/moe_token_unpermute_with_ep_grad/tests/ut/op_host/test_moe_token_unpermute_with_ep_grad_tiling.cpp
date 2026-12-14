/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_moe_token_unpermute_with_ep_grad_tiling.cpp
 * \brief
 */
#include <iostream>
#include <map>
#include <vector>
#include <limits>

#include <gtest/gtest.h>

#include "../../../op_host/moe_token_unpermute_with_ep_grad_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"
#include <nlohmann/json.hpp>
#include <map>
#include <string>
#include "experiment/metadef/common/util/error_manager/error_manager.h"

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include <cstdarg>
#include <cstdio>
namespace errmsg_capture {
struct ReportedError {
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
    std::string message;
};

inline bool& Enabled()
{
    static bool enabled = false;
    return enabled;
}

inline std::vector<ReportedError>& Store()
{
    static std::vector<ReportedError> store;
    return store;
}
} // namespace errmsg_capture

// Test-side definitions that take precedence over the weak liberror_manager symbols. While a capture is enabled,
// every report is recorded with its error code, keys, values and message, so assertions do not depend on the
// toolkit error registry. Otherwise the report is passed to the real implementation unchanged.
namespace error_message {
__attribute__((weak)) int32_t ReportPredefinedErrMsg(const char* error_code, const std::vector<const char*>& key,
                                                     const std::vector<const char*>& value)
{
    if (!errmsg_capture::Enabled()) {
        std::map<std::string, std::string> argsMap;
        for (size_t i = 0; i < key.size() && i < value.size(); ++i) {
            argsMap.emplace(key[i] != nullptr ? key[i] : "", value[i] != nullptr ? value[i] : "");
        }
        return ErrorManager::GetInstance().ReportErrMessage(error_code != nullptr ? error_code : "", argsMap);
    }
    errmsg_capture::ReportedError error;
    error.code = error_code != nullptr ? error_code : "";
    for (const char* k : key) {
        error.keys.emplace_back(k != nullptr ? k : "");
    }
    for (const char* v : value) {
        error.values.emplace_back(v != nullptr ? v : "");
    }
    errmsg_capture::Store().push_back(std::move(error));
    return 0;
}

__attribute__((weak)) int32_t ReportInnerErrMsg(const char* file_name, const char* func, uint32_t line,
                                                const char* error_code, const char* format, ...)
{
    char message[2048] = {0};
    va_list args;
    va_start(args, format);
    (void)vsnprintf(message, sizeof(message), format != nullptr ? format : "", args);
    va_end(args);
    if (!errmsg_capture::Enabled()) {
        std::string fullMessage = message;
        fullMessage.append("[FUNC:")
            .append(func != nullptr ? func : "")
            .append("][FILE:")
            .append(error_message::TrimPath(file_name != nullptr ? file_name : ""))
            .append("][LINE:")
            .append(std::to_string(line))
            .append("]");
        return ErrorManager::GetInstance().ReportInterErrMessage(error_code != nullptr ? error_code : "", fullMessage);
    }
    errmsg_capture::ReportedError error;
    error.code = error_code != nullptr ? error_code : "";
    error.message = message;
    errmsg_capture::Store().push_back(std::move(error));
    return 0;
}
} // namespace error_message

namespace errmsg_test {
class CaptureGuard {
public:
    CaptureGuard()
    {
        errmsg_capture::Store().clear();
        errmsg_capture::Enabled() = true;
    }

    ~CaptureGuard()
    {
        errmsg_capture::Enabled() = false;
        errmsg_capture::Store().clear();
    }
};

inline void StopCapture()
{
    errmsg_capture::Enabled() = false;
    errmsg_capture::Store().clear();
}

inline std::string Describe(const errmsg_capture::ReportedError& report)
{
    std::string text = report.code;
    for (size_t i = 0; i < report.keys.size() && i < report.values.size(); ++i) {
        text += " " + report.keys[i] + "=" + report.values[i];
    }
    return text + " " + report.message;
}

inline void ExpectReport(const std::string& expectedCode, const std::map<std::string, std::string>& expectedArgs = {},
                         const std::vector<std::string>& expectedPhrases = {})
{
    const auto& reports = errmsg_capture::Store();
    ASSERT_FALSE(reports.empty()) << "no error report was captured";
    std::string captured;
    for (const auto& report : reports) {
        if (report.code == expectedCode) {
            bool matched = true;
            for (const auto& expected : expectedArgs) {
                bool found = false;
                for (size_t i = 0; i < report.keys.size() && i < report.values.size(); ++i) {
                    if (report.keys[i] == expected.first) {
                        found = true;
                        if (report.values[i] != expected.second) {
                            matched = false;
                        }
                    }
                }
                if (!found) {
                    matched = false;
                }
            }
            for (const auto& phrase : expectedPhrases) {
                if (report.message.find(phrase) == std::string::npos) {
                    matched = false;
                }
            }
            if (matched) {
                return;
            }
        }
        captured += "[" + Describe(report) + "]";
    }
    FAIL() << "error " << expectedCode << " with the expected arguments was not reported, captured: " << captured;
}
} // namespace errmsg_test

using namespace std;
using namespace ge;

namespace {
void InitParsePlatformInfo(fe::PlatFormInfos& platformInfo)
{
    platformInfo.Init();
    const char* compileJson =
        R"({"hardware_info": {"UB_SIZE": 262144, "CORE_NUM": 64, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "BT_SIZE": 0, "load3d_constraints": "1", "socVersion":"Ascend910B"}})";
    nlohmann::json compileInfoJson = nlohmann::json::parse(compileJson);
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    socInfos["ai_core_cnt"] = to_string(compileInfoJson["hardware_info"]["CORE_NUM"].get<uint32_t>());
    socInfos["l2_size"] = to_string(compileInfoJson["hardware_info"]["L2_SIZE"].get<uint32_t>());
    socInfos["core_type_list"] = "AICore";
    aicoreSpec["ub_size"] = to_string(compileInfoJson["hardware_info"]["UB_SIZE"].get<uint32_t>());
    aicoreSpec["l1_size"] = to_string(compileInfoJson["hardware_info"]["L1_SIZE"].get<uint32_t>());
    map<string, string> versions = {{"NpuArch", "2201"}, {"Short_SoC_version", "Ascend910B"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("version", versions);
}
} // namespace

class MoeTokenUnpermuteWithEpGradTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MoeTokenUnpermuteWithEpGradTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MoeTokenUnpermuteWithEpGradTiling TearDown" << std::endl;
    }
};

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_not_none_bf16_001)
{
    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEpGrad",
        {
            {{{10, 64}, {10, 64}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{
                  30,
              },
              {
                  30,
              }},
             ge::DT_INT32,
             ge::FORMAT_ND},
            {{{30, 64}, {30, 64}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{10, 3}, {10, 3}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{30, 64}, {30, 64}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{10, 3}, {10, 3}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>({1, 1})},
            {"range", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>({-1, -1})},
            {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "10 3 64 29 10 54 1 0 3 0 256 1 64 3 3 16 261888 29 29 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_not_none_bf16_002)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{
                                                   30,
                                               },
                                               {
                                                   30,
                                               }};
    gert::StorageShape unpermuted_output_d_shape = {{10, 64}, {10, 64}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    // output
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};
    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "10 3 64 30 10 54 1 0 3 0 256 1 64 3 3 8 261888 0 30 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_none_bf16_001)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{
                                                   30,
                                               },
                                               {
                                                   30,
                                               }};
    gert::StorageShape unpermuted_output_d_shape = {{10, 64}, {10, 64}};
    // output
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                                  {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "10 1 64 30 10 54 1 0 1 0 64 1 64 984 984 984 261888 0 30 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_not_none_split_h_bf16_001)
{
    gert::StorageShape permuted_tokens_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape sorted_indices_shape = {{
                                                   30,
                                               },
                                               {
                                                   30,
                                               }};
    gert::StorageShape unpermuted_output_d_shape = {{10, 8192}, {10, 8192}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    // output
    gert::StorageShape permuted_tokens_grad_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "10 3 8192 30 10 54 1 0 3 0 8192 1 8192 1 3 16 261888 0 30 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_not_none_fp16_001)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{
                                                   30,
                                               },
                                               {
                                                   30,
                                               }};
    gert::StorageShape unpermuted_output_d_shape = {{10, 64}, {10, 64}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    // output
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "10 3 64 30 10 54 1 0 3 0 256 1 64 3 3 16 261888 0 30 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_none_fp16_001)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{
                                                   30,
                                               },
                                               {
                                                   30,
                                               }};
    gert::StorageShape unpermuted_output_d_shape = {{10, 64}, {10, 64}};
    // output
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                                  {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "10 1 64 30 10 54 1 0 1 0 64 1 64 984 984 984 261888 0 30 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_not_none_split_h_fp16_001)
{
    gert::StorageShape permuted_tokens_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape sorted_indices_shape = {{
                                                   30,
                                               },
                                               {
                                                   30,
                                               }};
    gert::StorageShape unpermuted_output_d_shape = {{10, 8192}, {10, 8192}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    // output
    gert::StorageShape permuted_tokens_grad_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "10 3 8192 30 10 54 1 0 3 0 8192 1 8192 1 3 16 261888 0 30 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_not_none_split_h_fp16_002)
{
    gert::StorageShape permuted_tokens_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape sorted_indices_shape = {{
                                                   30,
                                               },
                                               {
                                                   30,
                                               }};
    gert::StorageShape unpermuted_output_d_shape = {{10, 8192}, {10, 8192}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    // output
    gert::StorageShape permuted_tokens_grad_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "10 3 8192 30 10 54 1 0 3 0 8192 1 8192 1 3 8 261888 0 30 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_not_none_fp32_001)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{
                                                   30,
                                               },
                                               {
                                                   30,
                                               }};
    gert::StorageShape unpermuted_output_d_shape = {{10, 64}, {10, 64}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    // output
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "10 3 64 30 10 54 1 0 3 0 128 1 64 3 3 8 261888 0 30 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_none_fp32_001)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{
                                                   30,
                                               },
                                               {
                                                   30,
                                               }};
    gert::StorageShape unpermuted_output_d_shape = {{10, 64}, {10, 64}};
    // output
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                                  {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "10 1 64 30 10 54 1 0 1 0 56 2 8 504 504 504 261888 0 30 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_not_none_split_h_fp32_001)
{
    gert::StorageShape permuted_tokens_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape sorted_indices_shape = {{
                                                   30,
                                               },
                                               {
                                                   30,
                                               }};
    gert::StorageShape unpermuted_output_d_shape = {{10, 8192}, {10, 8192}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    // output
    gert::StorageShape permuted_tokens_grad_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "10 3 8192 30 10 54 1 0 3 0 7168 2 1024 1 3 8 261888 0 30 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_not_none_split_h_fp32_error_indices)
{
    gert::StorageShape permuted_tokens_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape sorted_indices_shape = {{30, 1}, {30, 1}};
    gert::StorageShape unpermuted_output_d_shape = {{10, 8192}, {10, 8192}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    // output
    gert::StorageShape permuted_tokens_grad_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "10 3 64 30 10 54 1 0 3 0 128 1 64 3 3 8 261888 0 30 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_not_none_split_h_fp32_002)
{
    gert::StorageShape permuted_tokens_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape sorted_indices_shape = {{
                                                   30,
                                               },
                                               {
                                                   30,
                                               }};
    gert::StorageShape unpermuted_output_d_shape = {{10, 8192}, {10, 8192}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    // output
    gert::StorageShape permuted_tokens_grad_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    // compile info
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    string expectTilingData = "10 3 8192 30 10 54 1 0 3 0 7168 2 1024 1 3 16 261888 0 30 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_indices_int64_dtype)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{30}, {30}};
    gert::StorageShape unpermuted_output_d_shape = {{10, 64}, {10, 64}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT64, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 1);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_tokens_unknown_dtype)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{30}, {30}};
    gert::StorageShape unpermuted_output_d_shape = {{10, 64}, {10, 64}};
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "MoeTokenUnpermuteWithEpGrad",
        {
            {unpermuted_output_d_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
            {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
            {permuted_tokens_shape, static_cast<ge::DataType>(100), ge::FORMAT_ND},
        },
        {
            {permuted_tokens_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
            {probs_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
            {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_rowidmap_unknown_dtype)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{30}, {30}};
    gert::StorageShape unpermuted_output_d_shape = {{10, 64}, {10, 64}};
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, static_cast<ge::DataType>(100), ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                                  {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_none_extreme_small_ub)
{
    gert::StorageShape permuted_tokens_shape = {{10, 8192}, {10, 8192}};
    gert::StorageShape sorted_indices_shape = {{10}, {10}};
    gert::StorageShape unpermuted_output_d_shape = {{10, 8192}, {10, 8192}};
    gert::StorageShape permuted_tokens_grad_shape = {{10, 8192}, {10, 8192}};
    gert::StorageShape probs_grad_shape = {{10, 1}, {10, 1}};

    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                                  {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo, "Ascend910B", 64, 1024);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_none_tiny_ub)
{
    gert::StorageShape permuted_tokens_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape sorted_indices_shape = {{4}, {4}};
    gert::StorageShape unpermuted_output_d_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape permuted_tokens_grad_shape = {{4, 4096}, {4, 4096}};
    gert::StorageShape probs_grad_shape = {{4, 1}, {4, 1}};

    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                                  {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo, "Ascend910B", 64, 256);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_prob_not_none_small_ub_failed)
{
    gert::StorageShape permuted_tokens_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape sorted_indices_shape = {{30}, {30}};
    gert::StorageShape unpermuted_output_d_shape = {{10, 8192}, {10, 8192}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    gert::StorageShape permuted_tokens_grad_shape = {{30, 8192}, {30, 8192}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};

    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                              },
                                              &compileInfo, "Ascend910B", 64, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 1);
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, test_tiling_parse)
{
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo = {};
    fe::PlatFormInfos platformInfo;
    InitParsePlatformInfo(platformInfo);
    const char* compileJson =
        R"({"hardware_info": {"UB_SIZE": 262144, "CORE_NUM": 64, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "BT_SIZE": 0, "load3d_constraints": "1", "socVersion":"Ascend910B"}})";

    gert::OpTilingParseContextBuilder builder;
    auto holder = builder.OpType(ge::AscendString("MoeTokenUnpermuteWithEpGrad"))
                      .OpName(ge::AscendString("MoeTokenUnpermuteWithEpGrad"))
                      .IOInstanceNum({1, 1, 1, 1}, {1, 1})
                      .InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputTensorDesc(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputTensorDesc(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompiledJson(compileJson)
                      .CompiledInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .Build();
    auto* parseContext = holder.GetContext();
    ASSERT_NE(parseContext, nullptr);

    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto opImpl = spaceRegistry->GetOpImpl("MoeTokenUnpermuteWithEpGrad");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    auto ret = opImpl->tiling_parse(reinterpret_cast<gert::KernelContext*>(parseContext));
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

namespace {
struct EpShapeCase {
    const char* name;
    int64_t inputRows;
    int64_t outputRows;
    vector<int64_t> range;
    int64_t topK = 3;
    int64_t outputHidden = 64;
    int64_t probsOutputK = 3;
    bool success = true;
    int64_t probsRows = 10;
};

void CheckEpShapeCase(const EpShapeCase& test, bool hasProbs, const string& soc)
{
    SCOPED_TRACE(test.name);
    SCOPED_TRACE(soc);
    SCOPED_TRACE(hasProbs);
    gert::StorageShape grad = {{10, 64}, {10, 64}};
    gert::StorageShape indices = {{30}, {30}};
    gert::StorageShape tokens = {{test.inputRows, 64}, {test.inputRows, 64}};
    gert::StorageShape probs = {{test.probsRows, 3}, {test.probsRows, 3}};
    gert::StorageShape out = {{test.outputRows, test.outputHidden}, {test.outputRows, test.outputHidden}};
    gert::StorageShape probOut = {{test.probsRows, test.probsOutputK}, {test.probsRows, test.probsOutputK}};
    vector<gert::TilingContextPara::TensorDescription> inputs = {{grad, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                 {indices, ge::DT_INT32, ge::FORMAT_ND},
                                                                 {tokens, ge::DT_FLOAT16, ge::FORMAT_ND}};
    if (hasProbs) {
        inputs.emplace_back(probs, ge::DT_FLOAT16, ge::FORMAT_ND);
    }
    struct MoeTokenUnpermuteWithEpGradCompileInfo {
    } compileInfo;
    gert::TilingContextPara para("MoeTokenUnpermuteWithEpGrad", inputs,
                                 {{out, ge::DT_FLOAT16, ge::FORMAT_ND}, {probOut, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                 {{"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                  {"restore_shape", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>({1, 1})},
                                  {"range", Ops::Transformer::AnyValue::CreateFrom<vector<int64_t>>(test.range)},
                                  {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(test.topK)}},
                                 &compileInfo, soc);
    ExecuteTestCase(para, test.success ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED, hasProbs ? 1 : 0);
}
} // namespace

TEST_F(MoeTokenUnpermuteWithEpGradTiling, ep_buffer_layouts)
{
    const vector<EpShapeCase> cases = {{"full", 30, 30, {0, 30}},
                                       {"local", 12, 12, {5, 17}},
                                       {"full_input_local_output", 30, 12, {5, 17}, 3, 64, 3, false},
                                       {"local_input_full_output", 12, 30, {5, 17}, 3, 64, 3, false},
                                       {"start_zero", 12, 12, {0, 12}},
                                       {"negative_range", 12, 12, {-25, -13}},
                                       {"clipped_range", 25, 25, {5, 100}},
                                       {"empty_local_buffer", 0, 0, {5, 5}, 3, 64, 3, false},
                                       {"empty_range_full_buffer", 30, 30, {5, 5}},
                                       {"full_buffers_ep", 30, 30, {5, 17}},
                                       {"output_too_small", 12, 11, {5, 17}, 3, 64, 3, false},
                                       {"output_too_large", 12, 31, {5, 17}, 3, 64, 3, false},
                                       {"output_hidden", 12, 12, {5, 17}, 3, 32, 3, false},
                                       {"input_too_small", 11, 12, {5, 17}, 3, 64, 3, false},
                                       {"input_too_large", 31, 12, {5, 17}, 3, 64, 3, false},
                                       {"reversed_range", 30, 30, {17, 5}, 3, 64, 3, false},
                                       {"range_wrong_length", 30, 30, {0}, 3, 64, 3, false}};
    for (const string soc : {"Ascend910B", "Ascend950"}) {
        for (bool hasProbs : {false, true}) {
            for (const auto& test : cases) {
                CheckEpShapeCase(test, hasProbs, soc);
            }
        }
    }
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, effective_topk_compatibility)
{
    for (const string soc : {"Ascend910B", "Ascend950"}) {
        for (const int64_t scalar : {std::numeric_limits<int64_t>::min(), int64_t{-1}, int64_t{0}, int64_t{1},
                                     int64_t{513}, std::numeric_limits<int64_t>::max()}) {
            CheckEpShapeCase({"probs_defines_topk", 12, 12, {5, 17}, scalar}, true, soc);
            if (scalar < 1 || scalar > 512) {
                CheckEpShapeCase({"invalid_scalar_without_probs", 12, 12, {5, 17}, scalar, 64, 3, false}, false, soc);
            }
        }
        CheckEpShapeCase({"probs_output_mismatch", 12, 12, {5, 17}, 3, 64, 2, false}, true, soc);
    }
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, probs_rows_compatibility)
{
    for (const string soc : {"Ascend910B", "Ascend910_93"}) {
        for (const int64_t rows : {9, 10, 11}) {
            CheckEpShapeCase({"probs_rows", 30, 30, {0, 30}, 3, 64, 3, true, rows}, true, soc);
        }
    }
}

static constexpr uint64_t kUbWithoutCoreSplitProbsNone = 64;
static constexpr uint64_t kUbWithoutCoreSplitProbsNotNone = 6000;

TEST_F(MoeTokenUnpermuteWithEpGradTiling, errmsg_probs_none_without_ub_for_core_split_reports_ez0037)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{30}, {30}};
    gert::StorageShape unpermuted_output_d_shape = {{10, 64}, {10, 64}};
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                                  {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
                                              },
                                              &compileInfo, "Ascend950", 64, kUbWithoutCoreSplitProbsNone);
    errmsg_test::CaptureGuard capture;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    errmsg_test::ExpectReport("EZ0037", {{"param_name", "probs"}});
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, errmsg_probs_not_none_without_ub_for_core_split_reports_ez0037)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{30}, {30}};
    gert::StorageShape unpermuted_output_d_shape = {{10, 64}, {10, 64}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                                  {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
                                              },
                                              &compileInfo, "Ascend950", 64, kUbWithoutCoreSplitProbsNotNone);
    errmsg_test::CaptureGuard capture;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    errmsg_test::ExpectReport("EZ0037", {{"param_name", "probs"}});
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, errmsg_unpermuted_tokens_grad_rank_reports_ez0012)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{30}, {30}};
    gert::StorageShape unpermuted_output_d_shape = {{10}, {10}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(false)},
                                                  {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
                                              },
                                              &compileInfo, "Ascend950");
    errmsg_test::CaptureGuard capture;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    errmsg_test::ExpectReport("EZ0012", {{"param_name", "unpermuted_tokens_grad"}});
}

TEST_F(MoeTokenUnpermuteWithEpGradTiling, errmsg_padded_mode_true_reports_ez0026)
{
    gert::StorageShape permuted_tokens_shape = {{30, 64}, {30, 64}};
    gert::StorageShape sorted_indices_shape = {{30}, {30}};
    gert::StorageShape unpermuted_output_d_shape = {{10, 64}, {10, 64}};
    gert::StorageShape probs_shape = {{10, 3}, {10, 3}};
    gert::StorageShape permuted_tokens_grad_shape = {{30, 64}, {30, 64}};
    gert::StorageShape probs_grad_shape = {{10, 3}, {10, 3}};
    struct MoeTokenUnpermuteWithEpGradCompileInfo {};
    MoeTokenUnpermuteWithEpGradCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MoeTokenUnpermuteWithEpGrad",
                                              {
                                                  {unpermuted_output_d_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {sorted_indices_shape, ge::DT_INT32, ge::FORMAT_ND},
                                                  {permuted_tokens_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {probs_shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {permuted_tokens_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                                  {probs_grad_shape, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
                                                  {"topk_num", Ops::Transformer::AnyValue::CreateFrom<int64_t>(3)},
                                              },
                                              &compileInfo, "Ascend950");
    errmsg_test::CaptureGuard capture;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    errmsg_test::ExpectReport("EZ0026", {{"param_name", "padded_mode"}});
}
