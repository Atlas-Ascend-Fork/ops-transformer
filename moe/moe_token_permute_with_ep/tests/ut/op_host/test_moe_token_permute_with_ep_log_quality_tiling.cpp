/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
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

namespace errmsg_test {
inline void ClearErrorMessages()
{
    errmsg_capture::Store().clear();
    errmsg_capture::Enabled() = true;
}

inline void ExpectErrorText(const std::string& expectedText)
{
    const auto& reports = errmsg_capture::Store();
    ASSERT_FALSE(reports.empty()) << "no error message was reported, expected " << expectedText;
    for (const auto& report : reports) {
        const std::string text = Describe(report);
        if (text.find(expectedText) != std::string::npos) {
            SUCCEED() << text;
            return;
        }
    }
    FAIL() << "no reported error contains \"" << expectedText << "\"";
}
} // namespace errmsg_test

namespace {} // namespace

#include "../../../op_host/moe_token_permute_with_ep_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

namespace {
struct MoePermuteLogCase {
    std::vector<int64_t> range = {0, 6};
    int64_t numOutTokens = 6;
    bool paddedMode = false;
    std::vector<int64_t> tokens = {2, 5};
    std::vector<int64_t> indices = {2, 3};
    std::vector<int64_t> probs = {2, 3};
    std::vector<int64_t> outSortIndices = {6};
    std::vector<int64_t> outPermuteProbs = {4};
};

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    shape.MutableOriginShape().SetDimNum(dims.size());
    shape.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.MutableOriginShape().SetDim(i, dims[i]);
        shape.MutableStorageShape().SetDim(i, dims[i]);
    }
    return shape;
}

static void RunMoePermute(const MoePermuteLogCase& c, ge::graphStatus expected)
{
    const int64_t rows = c.numOutTokens;
    const gert::StorageShape tokensShape = MakeStorageShape(c.tokens);
    const gert::StorageShape indicesShape = MakeStorageShape(c.indices);
    const gert::StorageShape probsShape = MakeStorageShape(c.probs);
    const gert::StorageShape outTokensShape = MakeStorageShape({rows, 5});
    const gert::StorageShape outSortIndicesShape = MakeStorageShape(c.outSortIndices);
    const gert::StorageShape outPermuteProbsShape = MakeStorageShape(c.outPermuteProbs);
    optiling::MoeTokenPermuteWithEpCompileInfo compileInfo = {};
    gert::TilingContextPara para("MoeTokenPermuteWithEp",
                                 {
                                     {tokensShape, ge::DT_BF16, ge::FORMAT_ND},
                                     {indicesShape, ge::DT_INT64, ge::FORMAT_ND},
                                     {probsShape, ge::DT_BF16, ge::FORMAT_ND},
                                 },
                                 {
                                     {outTokensShape, ge::DT_BF16, ge::FORMAT_ND},
                                     {outSortIndicesShape, ge::DT_INT32, ge::FORMAT_ND},
                                     {outPermuteProbsShape, ge::DT_INT32, ge::FORMAT_ND},
                                 },
                                 {{"range", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(c.range)},
                                  {"num_out_tokens", Ops::Transformer::AnyValue::CreateFrom<int64_t>(c.numOutTokens)},
                                  {"padded_mode", Ops::Transformer::AnyValue::CreateFrom<bool>(c.paddedMode)}},
                                 &compileInfo);
    ExecuteTestCase(para, expected);
}
} // namespace

class MoeTokenPermuteWithEpLogQualityTiling : public testing::Test {
public:
    void TearDown() override
    {
        errmsg_test::StopCapture();
    }

protected:
protected:
    static void SetUpTestCase()
    {
        std::cout << "MoeTokenPermuteWithEpLogQualityTiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "MoeTokenPermuteWithEpLogQualityTiling TearDown" << std::endl;
    }
};

// range 长度不为 2：日志需给出实际长度
TEST_F(MoeTokenPermuteWithEpLogQualityTiling, errmsg_range_size_reports_actual_size)
{
    MoePermuteLogCase c;
    c.range = {0, 6, 1};
    errmsg_test::ClearErrorMessages();
    RunMoePermute(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("the size of range only supports 2, but got 3");
}

// 输出 sort_indices 不是 1 维：日志需给出实际维度数
TEST_F(MoeTokenPermuteWithEpLogQualityTiling, errmsg_sort_indices_dim_reports_actual_dim)
{
    MoePermuteLogCase c;
    c.outSortIndices = {2, 3};
    errmsg_test::ClearErrorMessages();
    RunMoePermute(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("The dim number of Output sort_indices should be 1, but got 2");
}

// 输出 sort_indices 元素数不符：日志需同时给出实际值和期望值
TEST_F(MoeTokenPermuteWithEpLogQualityTiling, errmsg_sort_indices_size_reports_actual_and_expected)
{
    MoePermuteLogCase c;
    c.outSortIndices = {5};
    errmsg_test::ClearErrorMessages();
    RunMoePermute(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("The size of Output sort_indices is [5], which should be [");
}

// 输出 permuteProbs 不是 1 维：日志需给出实际维度数
TEST_F(MoeTokenPermuteWithEpLogQualityTiling, errmsg_permute_probs_dim_reports_actual_dim)
{
    MoePermuteLogCase c;
    c.outPermuteProbs = {2, 2};
    errmsg_test::ClearErrorMessages();
    RunMoePermute(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("The dim number of output permuteProbs should be 1, but got 2");
}

// padded_mode 暂不支持 true：文案语法完整
TEST_F(MoeTokenPermuteWithEpLogQualityTiling, errmsg_padded_mode_unsupported_reason_is_complete)
{
    MoePermuteLogCase c;
    c.paddedMode = true;
    errmsg_test::ClearErrorMessages();
    RunMoePermute(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("Currently only padded_mode = false is supported");
}

// tokens 与 indices 的 dim 0 不一致：文案使用 "the same as" 并给出两侧取值
TEST_F(MoeTokenPermuteWithEpLogQualityTiling, errmsg_tokens_indices_dim0_mismatch_reports_both_sides)
{
    MoePermuteLogCase c;
    c.tokens = {3, 5};
    errmsg_test::ClearErrorMessages();
    RunMoePermute(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("should be the same as indices' dim 0 [2]");
}
