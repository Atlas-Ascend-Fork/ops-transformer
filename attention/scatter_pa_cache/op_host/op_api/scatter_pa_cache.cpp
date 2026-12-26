/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "scatter_pa_cache.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ScatterPaCache);

std::tuple<const aclTensor*> ScatterPaCache(const aclTensor* key, aclTensor* keyCacheRef, const aclTensor* slotMapping,
                                            const aclTensor* compressLensOptional,
                                            const aclTensor* compressSeqOffsetOptional,
                                            const aclTensor* seqLensOptional, char* cacheModeOptional,
                                            aclOpExecutor* executor)
{
    L0_DFX(ScatterPaCache, key, keyCacheRef, slotMapping, compressLensOptional, compressSeqOffsetOptional,
           seqLensOptional, cacheModeOptional);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ScatterPaCache,
        OP_INPUT(key, keyCacheRef, slotMapping, compressLensOptional, compressSeqOffsetOptional, seqLensOptional),
        OP_OUTPUT(keyCacheRef), OP_ATTR(cacheModeOptional));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(ret, "ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return {nullptr};
    }
    return std::tuple<const aclTensor*>(keyCacheRef);
}

} // namespace l0op
