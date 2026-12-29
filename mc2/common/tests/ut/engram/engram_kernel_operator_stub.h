/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#define __aicore__
#define __gm__
using GM_ADDR = uint8_t*;

namespace AscendC {
struct DeviceTrap {};
inline void Trap()
{
    throw DeviceTrap{};
}
inline std::string g_engramError;
template <class... Args>
inline void printf(const char* format, Args... args)
{
    if constexpr (sizeof...(Args) == 0) {
        g_engramError += format;
    } else {
        char message[512]{};
        std::snprintf(message, sizeof(message), format, args...);
        g_engramError += message;
    }
}

template <typename Callable>
void ExpectEngramFailure(Callable run, const char* expected)
{
    g_engramError.clear();
    try {
        run();
    } catch (const DeviceTrap&) {
        assert(g_engramError.find(expected) != std::string::npos);
        assert(g_engramError.find('\n') == g_engramError.size() - 1U);
        return;
    }
    assert(false && "expected Engram kernel failure");
}

using Range = std::pair<uint64_t, uint64_t>;
inline std::vector<Range> g_engramRanges;

template <class T>
inline void OOMCheckAddrRange(GM_ADDR base, uint64_t count)
{
    static_assert(std::is_same_v<T, uint8_t>, "Engram registers byte ranges");
    g_engramRanges.emplace_back(reinterpret_cast<uintptr_t>(base), count);
}
} // namespace AscendC
