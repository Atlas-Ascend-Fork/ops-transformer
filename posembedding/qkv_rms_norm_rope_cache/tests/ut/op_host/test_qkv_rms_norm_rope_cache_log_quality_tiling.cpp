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

#include <iostream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"

#include <map>
#include <string>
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

inline std::string ErrorText(const errmsg_capture::ReportedError& report)
{
    return Describe(report);
}

inline void ExpectErrorText(const std::string& expectedCode, const std::string& expectedText)
{
    const auto& reports = errmsg_capture::Store();
    ASSERT_FALSE(reports.empty()) << "no error message was reported, expected " << expectedText;
    std::string all;
    for (const auto& report : reports) {
        if (report.code == expectedCode && Describe(report).find(expectedText) != std::string::npos) {
            SUCCEED() << Describe(report);
            return;
        }
        all += "\n  " + Describe(report);
    }
    FAIL() << "no reported error contains \"" << expectedText << "\", reported:" << all;
}
} // namespace errmsg_test

namespace {} // namespace

#include "tiling_case_executor.h"
#include "../../../op_host/qkv_rms_norm_rope_cache_tiling.h"

using namespace std;
using namespace ge;

namespace {
struct QkvLogCase {
    int64_t batchSize = 72;
    int64_t seqLen = 2;
    int64_t nqkv = 18;
    int64_t nq = 16;
    int64_t nk = 1;
    int64_t nv = 1;
    int64_t dim = 128;
    int64_t blockNum = 72;
    int64_t blockSize = 128;
    std::vector<int64_t> qkvSize = {72, 2, 18, 128};
    std::vector<int64_t> headNums = {16, 1, 1};
    std::string cacheMode = "PA_NZ";
    ge::DataType qkvDtype = ge::DT_FLOAT16;
    ge::DataType kCacheDtype = ge::DT_INT8;
};

static void RunQkvLogCase(const QkvLogCase& c, ge::graphStatus expected)
{
    const int64_t bs = c.batchSize;
    const int64_t seq = c.seqLen;
    const int64_t nqkv = c.nqkv;
    const int64_t nq = c.nq;
    const int64_t nk = c.nk;
    const int64_t nv = c.nv;
    const int64_t dim = c.dim;
    const int64_t blockNum = c.blockNum;
    const int64_t blockSize = c.blockSize;
    const int64_t rows = bs * seq;

    // 被测日志位于 arch35(regbase) tiling 模板，需把 SoC 版本设为 Ascend950 才会选择该模板
    optiling::QkvRmsNormRopeCacheCompileInfo compileInfo = {};
    gert::TilingContextPara para(
        "QkvRmsNormRopeCache",
        {
            {{{rows, nqkv * dim}, {rows, nqkv * dim}}, c.qkvDtype, ge::FORMAT_ND},
            {{{dim}, {dim}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{dim}, {dim}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{rows, dim}, {rows, dim}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{rows, dim}, {rows, dim}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{rows}, {rows}}, ge::DT_INT64, ge::FORMAT_ND},
            {{{rows, nq * dim}, {rows, nq * dim}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{blockNum, nk * dim / 32, blockSize, 32}, {blockNum, nk * dim / 32, blockSize, 32}},
             c.kCacheDtype,
             ge::FORMAT_ND},
            {{{blockNum, nv * dim / 32, blockSize, 32}, {blockNum, nv * dim / 32, blockSize, 32}},
             ge::DT_INT8,
             ge::FORMAT_ND},
            {{{nk, dim}, {nk, dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{nv, dim}, {nv, dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"qkv_size", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(c.qkvSize)},
            {"head_nums", Ops::Transformer::AnyValue::CreateFrom<std::vector<int64_t>>(c.headNums)},
            {"epsilon", Ops::Transformer::AnyValue::CreateFrom<float>(1e-06)},
            {"cache_mode", Ops::Transformer::AnyValue::CreateFrom<std::string>(c.cacheMode)},
            {"is_output_qkv", Ops::Transformer::AnyValue::CreateFrom<bool>(true)},
        },
        &compileInfo, "Ascend950", 48, 262144, 4096);

    ExecuteTestCase(para, expected, 0, "");
}
} // namespace

class QkvRmsNormRopeCacheLogQualityTiling : public testing::Test {
public:
    void TearDown() override
    {
        errmsg_test::StopCapture();
    }

protected:
protected:
    static void SetUpTestCase()
    {
        std::cout << "QkvRmsNormRopeCacheLogQualityTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "QkvRmsNormRopeCacheLogQualityTiling TearDown" << std::endl;
    }
};

// qkv_size 长度不为 4：日志需给出实际长度
TEST_F(QkvRmsNormRopeCacheLogQualityTiling, errmsg_qkv_size_len_not_4_reports_actual_len_ez9999)
{
    QkvLogCase c;
    c.qkvSize = {72, 2, 18};
    errmsg_test::ClearErrorMessages();
    RunQkvLogCase(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("EZ0025", "incorrect_size=3");
}

// qkv_size 含非正值：日志需给出四个实际取值
TEST_F(QkvRmsNormRopeCacheLogQualityTiling, errmsg_qkv_size_not_positive_reports_values_ez9999)
{
    QkvLogCase c;
    c.qkvSize = {0, 2, 18, 128};
    errmsg_test::ClearErrorMessages();
    RunQkvLogCase(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("EZ0026", "each value of qkv_size must be greater than 0");
}

// Dqkv 不为 128：日志需给出实际值
TEST_F(QkvRmsNormRopeCacheLogQualityTiling, errmsg_dqkv_not_128_reports_actual_dim_ez9999)
{
    QkvLogCase c;
    c.dim = 129;
    c.qkvSize = {72, 2, 18, 129};
    errmsg_test::ClearErrorMessages();
    RunQkvLogCase(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("EZ0026", "Dqkv must be 128");
}

// head_nums 长度不为 3：日志需给出实际长度
TEST_F(QkvRmsNormRopeCacheLogQualityTiling, errmsg_head_nums_len_not_3_reports_actual_len_ez9999)
{
    QkvLogCase c;
    c.headNums = {16, 1};
    errmsg_test::ClearErrorMessages();
    RunQkvLogCase(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("EZ0025", "incorrect_size=2");
}

// head_nums 含非正值：日志需给出三个实际取值
TEST_F(QkvRmsNormRopeCacheLogQualityTiling, errmsg_head_nums_not_positive_reports_values_ez9999)
{
    QkvLogCase c;
    c.headNums = {16, 1, 0};
    c.nv = 0;
    errmsg_test::ClearErrorMessages();
    RunQkvLogCase(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("EZ0026", "each value of head_nums must be greater than 0");
}

// N != Nq + Nk + Nv：日志需给出两侧实际数值
TEST_F(QkvRmsNormRopeCacheLogQualityTiling, errmsg_head_nums_sum_mismatch_reports_both_sides_ez9999)
{
    QkvLogCase c;
    c.headNums = {16, 2, 1};
    c.nk = 2;
    errmsg_test::ClearErrorMessages();
    RunQkvLogCase(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("EZ0026", "N must equal Nq + Nk + Nv");
}

// Nk != Nv：日志需给出两者实际数值
TEST_F(QkvRmsNormRopeCacheLogQualityTiling, errmsg_nk_not_equal_nv_reports_both_sides_ez9999)
{
    QkvLogCase c;
    c.headNums = {15, 2, 1};
    c.nq = 15;
    c.nk = 2;
    errmsg_test::ClearErrorMessages();
    RunQkvLogCase(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("EZ0026", "Nk must equal Nv");
}

// qkv dtype 不支持：日志需给出实际 dtype 与支持列表
TEST_F(QkvRmsNormRopeCacheLogQualityTiling, errmsg_qkv_dtype_unsupported_reports_actual_dtype_ez9999)
{
    QkvLogCase c;
    c.qkvDtype = ge::DT_FLOAT;
    errmsg_test::ClearErrorMessages();
    RunQkvLogCase(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("EZ0020", "qkv only supports DT_FLOAT16 and DT_BF16");
}

// k_cache dtype 既不等于 qkv 也不是 int8
TEST_F(QkvRmsNormRopeCacheLogQualityTiling, errmsg_k_cache_dtype_invalid_reports_reason_ez9999)
{
    QkvLogCase c;
    c.kCacheDtype = ge::DT_INT32;
    errmsg_test::ClearErrorMessages();
    RunQkvLogCase(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("EZ0020", "k_cache dtype must be the same as qkv or DT_INT8");
}

// cache_mode 不支持：文案语法正确（only supports）
TEST_F(QkvRmsNormRopeCacheLogQualityTiling, errmsg_cache_mode_unsupported_reports_reason_ez9999)
{
    QkvLogCase c;
    c.cacheMode = "NZ";
    errmsg_test::ClearErrorMessages();
    RunQkvLogCase(c, ge::GRAPH_FAILED);
    errmsg_test::ExpectErrorText("EZ0026", "cache_mode only supports PA_NZ now");
}
