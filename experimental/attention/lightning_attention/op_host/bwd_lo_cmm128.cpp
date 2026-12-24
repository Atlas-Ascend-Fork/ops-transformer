/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bwd_lo_cmm128.h"
#include "host_utils.h"

#include "common/lo_cmm128_tiling_data.h"
#include "tiling/bwd_lo_cmm128_tiling.h"

#include "op_kernel/lightning_attn_cmm128_bwd.h"

#include <ATen/Operators.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/DeviceUtils.h>
#include <torch_npu/csrc/framework/OpCommand.h>

using namespace LightningAttn::Common;
using namespace LightningAttn::Tiling;

namespace LightningAttn::Wrapper::Backward::lo_cmm128 {

constexpr int CUBE_SIZE = 16;

std::tuple<at::Tensor, at::Tensor, at::Tensor> run(const at::Tensor& gradResult, const at::Tensor& query,
                                                   const at::Tensor& key, const at::Tensor& value,
                                                   const at::Tensor& slopeRate, const at::Tensor& kvState)
{
    verify_tensor(gradResult, "gradResult", true);
    verify_tensor(query, "query", true);
    verify_tensor(key, "key", true);
    verify_tensor(value, "value", true);
    verify_tensor(slopeRate, "slopeRate", false);

    verify_npu_device(query, "query");
    verify_same_device(query, "query", gradResult, "gradResult");
    verify_same_device(query, "query", key, "key");
    verify_same_device(query, "query", value, "value");
    verify_same_device(query, "query", slopeRate, "slopeRate");

    auto dtype = query.scalar_type();
    auto device = query.options().device();

    auto b = query.size(0), n = query.size(1), s = query.size(2), d = query.size(3);
    verify_slope_rate(slopeRate, n);

    TORCH_CHECK(d % CUBE_SIZE == 0, "Hidden dimension must be divisible by ", CUBE_SIZE, ", but got ", d);

    // An empty kvState keeps the recalculation branch; a non-empty one is treated as a
    // forward cache and must be validated before its raw buffer is handed to the kernel.
    const bool isTraining = kvState.numel() > 0;
    if (isTraining) {
        verify_same_device(query, "query", kvState, "kvState");
    }

    TORCH_CHECK(dtype == key.scalar_type() && dtype == value.scalar_type(),
                "Q, K and V must have the same dtype. Q: ", dtype, ", K: ", key.scalar_type(),
                ", V: ", value.scalar_type());
    TORCH_CHECK(dtype == at::kBFloat16, "Q, K and V must have dtype BFloat16, but got ", dtype);

    auto q_sizes = query.sizes();
    TORCH_CHECK(q_sizes == key.sizes(), "Q and K must have the same shape. Q: ", q_sizes, ", K: ", key.sizes());
    TORCH_CHECK(q_sizes == value.sizes(), "Q and V must have the same shape. Q: ", q_sizes, ", V: ", value.sizes());
    TORCH_CHECK(gradResult.sizes() == q_sizes,
                "gradResult must have the same shape as Q. gradResult: ", gradResult.sizes(), ", Q: ", q_sizes);
    TORCH_CHECK(gradResult.scalar_type() == at::kBFloat16, "gradResult must have dtype BFloat16, but got ",
                gradResult.scalar_type());

    BwdLoCmm128Tiling bwdLoCmm128Tiling(b, s, n, d, isTraining);
    const bool tilingSucceeded = bwdLoCmm128Tiling.DoTiling(sizeof(uint16_t));
    TORCH_CHECK(tilingSucceeded, "Lightning Attention backward tiling failed");

    LoCmm128TilingData* tilingData = bwdLoCmm128Tiling.GetTilingData();
    verify_num_heads(tilingData->coreNum, n);
    uint32_t blockDim = tilingData->coreNum;

    if (isTraining) {
        // Mirror lightning_attention_fwd: the cache is (B, H, ceil(S / blockSize), D, D).
        const int64_t blockSize = tilingData->blockSize;
        TORCH_CHECK(blockSize > 0, "Invalid tiling blockSize for kvState validation: ", blockSize);
        const int64_t chunkNum = (s + blockSize - 1) / blockSize;
        verify_kv_state_cache(kvState, b, n, chunkNum, d);
    }

    at::Tensor gradQueryOut = at::empty_like(query, at::dtype(at::kFloat));
    at::Tensor gradKeyOut = at::empty_like(query, at::dtype(at::kFloat));
    at::Tensor gradValueOut = at::empty_like(query, at::dtype(at::kFloat));

    auto wsSize = static_cast<int64_t>(bwdLoCmm128Tiling.GetWorkspaceSize());
    auto workspace = at::empty({wsSize}, at::TensorOptions().dtype(at::kByte).device(device));

    int devIdx = query.device().index();
    c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream(devIdx);
    void* aclstream = stream.stream(false);

    auto kernel = [blockDim, aclstream, gradResult, query, key, value, slopeRate, kvState, gradQueryOut, gradKeyOut,
                   gradValueOut, workspace, td = *tilingData]() -> int {
        la_cmm128_backward<<<blockDim, nullptr, aclstream>>>(
            reinterpret_cast<uint8_t*>(gradResult.data_ptr()), reinterpret_cast<uint8_t*>(query.data_ptr()),
            reinterpret_cast<uint8_t*>(key.data_ptr()), reinterpret_cast<uint8_t*>(value.data_ptr()),
            reinterpret_cast<uint8_t*>(slopeRate.data_ptr()), reinterpret_cast<uint8_t*>(kvState.data_ptr()),
            reinterpret_cast<uint8_t*>(gradQueryOut.data_ptr()), reinterpret_cast<uint8_t*>(gradKeyOut.data_ptr()),
            reinterpret_cast<uint8_t*>(gradValueOut.data_ptr()), reinterpret_cast<uint8_t*>(workspace.data_ptr()), td);
        return 0;
    };

    at_npu::native::OpCommand::RunOpApiV2("la_cmm128_backward", kernel);
    return std::make_tuple(gradQueryOut, gradKeyOut, gradValueOut);
}

} // namespace LightningAttn::Wrapper::Backward::lo_cmm128
