/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>
#include <string>

#include <ATen/core/Tensor.h>
#include <c10/util/Exception.h>

namespace LightningAttn {
constexpr uint8_t TENSOR_DIMS = 4;
constexpr int64_t DECAY_AIV_CORES_PER_BLOCK = 2;

inline int64_t decay_max_heads(int64_t coreNum)
{
    return DECAY_AIV_CORES_PER_BLOCK * coreNum;
}

inline void verify_num_heads(int64_t coreNum, int64_t numHeads)
{
    const int64_t maxHeads = decay_max_heads(coreNum);
    TORCH_CHECK(numHeads <= maxHeads, "Lightning Attention decay generation covers at most ", maxHeads, " heads (",
                DECAY_AIV_CORES_PER_BLOCK, " vector cores per block x ", coreNum,
                " blocks, one head per core), but got ", numHeads,
                " heads. Heads above the limit would read an uninitialized decay matrix "
                "and produce silently wrong results in both forward and backward. "
                "Reduce the number of heads or use a device with more AI Cores.");
}

inline void verify_slope_rate(const at::Tensor& slopeRate, int64_t numHeads)
{
    TORCH_CHECK(slopeRate.scalar_type() == at::kFloat, "slopeRate must have dtype float32, but got ",
                slopeRate.scalar_type(), ". Call .float() before invoking the operator.");
    TORCH_CHECK(slopeRate.numel() >= numHeads,
                "slopeRate must contain at least one element per attention head: expected ", numHeads,
                " elements, but got ", slopeRate.numel(),
                ". A shorter slope would make the decay generators read past the end of "
                "the tensor and produce silently wrong results in both forward and backward.");
}

inline void verify_tensor(const at::Tensor& tensor, const std::string& name, bool check_shape)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(tensor.data_ptr() != nullptr, "No memory allocated for ", name);
    TORCH_CHECK(!check_shape || tensor.dim() == TENSOR_DIMS, name,
                " must have shape (batch, heads, seq, hidden), but got ", tensor.sizes());
    TORCH_CHECK(tensor.numel() > 0, name, " is an empty tensor");
    TORCH_CHECK(tensor.is_contiguous(), name,
                " must be contiguous; call .contiguous() on views/slices before invoking "
                "the operator (the kernel reads the raw buffer with a flat contiguous layout)");
}

inline void verify_npu_device(const at::Tensor& tensor, const std::string& name)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, name, " must be an NPU tensor, but got device ",
                tensor.device(),
                ". Move it to the query's NPU (e.g. .to('npu:<index>')) before invoking the operator.");
}

inline void verify_same_device(const at::Tensor& reference, const std::string& referenceName, const at::Tensor& tensor,
                               const std::string& name)
{
    TORCH_CHECK(tensor.device() == reference.device(), name, " must be on the same device as ", referenceName, ". ",
                name, ": ", tensor.device(), ", ", referenceName, ": ", reference.device(),
                ". The kernel binds raw pointers on the ", referenceName,
                " stream; mixed devices would cause illegal address access.");
}

// Forward exposes the KV cache as a float32 tensor holding opaque kernel data.
inline void verify_kv_state_cache(const at::Tensor& kvState, int64_t batch, int64_t numHeads, int64_t chunkNum,
                                  int64_t headDim)
{
    verify_tensor(kvState, "kvState", false);
    TORCH_CHECK(kvState.scalar_type() == at::kFloat,
                "kvState must have dtype float32 (as produced by lightning_attention_fwd), but got ",
                kvState.scalar_type());
    TORCH_CHECK(kvState.dim() == 5,
                "kvState must be a forward cache with shape (batch, heads, chunkNum, hidden, hidden), but got ",
                kvState.sizes());
    TORCH_CHECK(kvState.size(0) == batch && kvState.size(1) == numHeads && kvState.size(2) == chunkNum &&
                    kvState.size(3) == headDim && kvState.size(4) == headDim,
                "kvState shape does not match the current Q: expected (", batch, ", ", numHeads, ", ", chunkNum, ", ",
                headDim, ", ", headDim, "), but got ", kvState.sizes(),
                ". The cache must be the forward KV state saved for the same Q/K/V with the same batch, "
                "heads, hidden size and sequence chunking.");
}
} // namespace LightningAttn
