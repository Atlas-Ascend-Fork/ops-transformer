/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GSAG_METADATA_SOC_ARCH92_H
#define GSAG_METADATA_SOC_ARCH92_H

#include <cstring>

namespace gsag {
namespace arch92 {
inline bool IsArch92Soc(const char* soc)
{
    return soc != nullptr && (std::strncmp(soc, "Ascend960", 9) == 0 || std::strncmp(soc, "ascend960", 9) == 0);
}
} // namespace arch92
} // namespace gsag
#endif
