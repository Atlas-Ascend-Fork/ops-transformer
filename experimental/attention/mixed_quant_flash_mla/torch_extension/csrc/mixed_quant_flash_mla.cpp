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
 * \file mixed_quant_flash_mla.cpp
 * \brief MixedQuantFlashMla/MixedQuantFlashMlaMetadata torch extension: 调用aclnn接口
 */

#include <torch/extension.h>
#include "aclnn_common.h"

namespace op_api {
const int64_t QUANT_MODE_A16C4 = 3;

at::Tensor mixed_quant_flash_mla_metadata(const at::Tensor& cache_seqlens, int64_t num_heads_q, int64_t num_heads_kv,
                                          int64_t quant_mode, const c10::optional<at::Tensor>& cu_seqlens_q,
                                          const c10::optional<at::Tensor>& seqused_q, int64_t max_seqlen_q,
                                          int64_t max_seqlen_kv, int64_t head_dim_qk, int64_t head_dim_v,
                                          int64_t mask_mode, std::string layout_q, const at::Tensor& output)
{
    ACLNN_CMD(aclnnMixedQuantFlashMlaMetadata, cache_seqlens, num_heads_q, num_heads_kv, quant_mode, cu_seqlens_q,
              seqused_q, max_seqlen_q, max_seqlen_kv, head_dim_qk, head_dim_v, mask_mode, layout_q, output);
    return output;
}

std::tuple<at::Tensor, at::Tensor> mixed_quant_flash_mla(
    const at::Tensor& q, const at::Tensor& k_cache, const c10::optional<at::Tensor>& q_descale,
    const at::Tensor& k_descale, const at::Tensor& block_table, const at::Tensor& cache_seqlens, int64_t quant_mode,
    const c10::optional<at::Tensor>& cu_seqlens_q, const c10::optional<at::Tensor>& seqused_q,
    const c10::optional<at::Tensor>& attn_mask, const c10::optional<at::Tensor>& metadata,
    const c10::optional<at::Tensor>& q_rope, const c10::optional<at::Tensor>& k_rope, int64_t head_dim_v,
    double softmax_scale, int64_t mask_mode, int64_t max_seqlen_q, int64_t max_seqlen_kv, std::string layout_q,
    std::string layout_kv, std::string layout_out, bool return_softmax_lse)
{
    TORCH_CHECK(quant_mode == QUANT_MODE_A16C4, "only A16C4 quant_mode=3 is supported");
    TORCH_CHECK(layout_q == "TND" && layout_out == "TND", "Q and output layout must be TND");
    TORCH_CHECK(q.dim() == 3, "q must be BF16 TND");
    TORCH_CHECK(k_cache.scalar_type() == at::kByte, "A16C4 k_cache must contain UINT8 packed FP4");
    const auto options = q.options();
    auto attentionOutput = at::empty({q.size(0), q.size(1), head_dim_v}, options.dtype(at::kBFloat16));
    auto softmaxLse = return_softmax_lse ? at::empty({q.size(1), q.size(0)}, options.dtype(at::kFloat)) :
                                           at::empty({0}, options.dtype(at::kFloat));
    // The FP4 descriptor expresses the packed storage in logical elements, without copying.
    TensorWrapper fp4Cache{k_cache, ACL_FLOAT4_E2M1};
    ACLNN_CMD(aclnnMixedQuantFlashMla, q, fp4Cache, q_descale, k_descale, block_table, cache_seqlens, cu_seqlens_q,
              seqused_q, attn_mask, metadata, q_rope, k_rope, quant_mode, softmax_scale, mask_mode, max_seqlen_q,
              max_seqlen_kv, head_dim_v, layout_q, layout_kv, layout_out, return_softmax_lse, attentionOutput,
              softmaxLse);
    return {attentionOutput, softmaxLse};
}

// Bind the C++ function to Python module
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("mixed_quant_flash_mla_metadata", &mixed_quant_flash_mla_metadata, "mixed_quant_flash_mla_metadata");
    m.def("mixed_quant_flash_mla", &mixed_quant_flash_mla, "mixed_quant_flash_mla");
}
} // namespace op_api
