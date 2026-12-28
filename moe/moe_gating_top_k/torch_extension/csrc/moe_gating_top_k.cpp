/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include "aclnn_common.h"

namespace op_api {
std::tuple<at::Tensor, at::Tensor, at::Tensor> MoeGatingTopK(
    const at::Tensor& x, int64_t k, const c10::optional<at::Tensor>& bias, const c10::optional<at::Tensor>& inputIds,
    const c10::optional<at::Tensor>& tid2eid, const c10::optional<at::Tensor>& additionalBias,
    const c10::optional<at::Tensor>& tokenMask, int64_t kGroup, int64_t groupCount, double routedScalingFactor,
    double eps, int64_t groupSelectMode, int64_t renorm, int64_t normType, bool outFlag)
{
    TORCH_CHECK(x.dim() == 2 && k > 0 && k <= x.size(1), "Expected x of shape [tokens, experts] and 0 < k <= experts");
    auto y = at::empty({x.size(0), k}, x.options());
    auto expertIdx = at::empty({x.size(0), k}, x.options().dtype(at::kInt));
    auto out = at::empty(x.sizes(), x.options().dtype(at::kFloat));
    ACLNN_CMD(aclnnMoeGatingTopKV3, x, bias, inputIds, tid2eid, additionalBias, tokenMask, k, kGroup, groupCount,
              groupSelectMode, renorm, normType, outFlag, routedScalingFactor, eps, y, expertIdx, out);
    return {y, expertIdx, out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("moe_gating_top_k", &MoeGatingTopK);
}
} // namespace op_api
