/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GMM_API_VERSION_TEST_UTILS_H
#define GMM_API_VERSION_TEST_UTILS_H

#include <map>
#include <stdexcept>
#include <string>

#include "../../../op_api/grouped_matmul_util.h"

namespace gmm_test {

inline gmm::GMMApiVersion ParseApiVersion(const std::string& api)
{
    static const std::map<std::string, gmm::GMMApiVersion> apiVersions = {
        {"V1", gmm::GMMApiVersion::V1},
        {"V2", gmm::GMMApiVersion::V2},
        {"V3", gmm::GMMApiVersion::V3},
        {"V4", gmm::GMMApiVersion::V4},
        {"V5", gmm::GMMApiVersion::V5},
        {"WeightNz", gmm::GMMApiVersion::WeightNz},
        {"InplaceAdd", gmm::GMMApiVersion::QuantGroupedMatmulInplaceAdd}};
    const auto it = apiVersions.find(api);
    if (it == apiVersions.end()) {
        throw std::invalid_argument("Unsupported api version: " + api);
    }
    return it->second;
}

} // namespace gmm_test

#endif // GMM_API_VERSION_TEST_UTILS_H
