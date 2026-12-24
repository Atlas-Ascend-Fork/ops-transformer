/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fwd_lo_cmm128.h"
#include "host_utils.h"

#include "common/lo_cmm128_tiling_data.h"
#include "tiling/fwd_lo_cmm128_tiling.h"

#include "op_kernel/lightning_attn_cmm128_fwd.h"

#include <ATen/Operators.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/DeviceUtils.h>
#include <torch_npu/csrc/framework/OpCommand.h>

using namespace LightningAttn::Common;
using namespace LightningAttn::Tiling;

namespace LightningAttn::Wrapper::Forward::lo_cmm128 {

constexpr int CUBE_SIZE = 16;

std::tuple<at::Tensor, at::Tensor> run(const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
                                       const at::Tensor& slopeRate, const bool isTraining)
{
    verify_tensor(query, "Q", true);
    verify_tensor(key, "K", true);
    verify_tensor(value, "V", true);
    verify_tensor(slopeRate, "slopeRate", false);

    verify_npu_device(query, "query");
    verify_same_device(query, "query", key, "key");
    verify_same_device(query, "query", value, "value");
    verify_same_device(query, "query", slopeRate, "slopeRate");

    auto dtype = query.scalar_type();
    auto device = query.options().device();

    auto b = query.size(0), n = query.size(1), s = query.size(2), d = query.size(3);

    verify_slope_rate(slopeRate, n);

    TORCH_CHECK(d % CUBE_SIZE == 0, "Hidden dimension must be divisible by ", CUBE_SIZE, ", but got ", d);

    TORCH_CHECK(dtype == key.scalar_type() && dtype == value.scalar_type(),
                "Q, K and V must have the same dtype. Q: ", dtype, ", K: ", key.scalar_type(),
                ", V: ", value.scalar_type());
    TORCH_CHECK(dtype == at::kBFloat16, "Q, K and V must have dtype BFloat16, but got ", dtype);

    auto q_sizes = query.sizes();
    TORCH_CHECK(q_sizes == key.sizes(), "Q and K must have the same shape. Q: ", q_sizes, ", K: ", key.sizes());
    TORCH_CHECK(q_sizes == value.sizes(), "Q and V must have the same shape. Q: ", q_sizes, ", V: ", value.sizes());
    FwdLoCmm128Tiling fwdLoCmm128Tiling(b, s, n, d, isTraining);
    const bool tilingSucceeded = fwdLoCmm128Tiling.DoTiling(sizeof(uint16_t));
    TORCH_CHECK(tilingSucceeded, "Lightning Attention forward tiling failed");

    LoCmm128TilingData* tilingData = fwdLoCmm128Tiling.GetTilingData();
    verify_num_heads(tilingData->coreNum, n);
    int64_t cores = tilingData->coreNum;

    int64_t chunkSize = tilingData->blockSize;
    int64_t chunkNum = s / chunkSize + (s % chunkSize != 0);

    auto resultOut = at::empty({b, n, s, d}, at::TensorOptions().dtype(at::kFloat).device(device));
    at::Tensor kvStateOut;
    if (tilingData->isTraining)
        kvStateOut = at::empty({b, n, chunkNum, d, d}, at::TensorOptions().dtype(at::kFloat).device(device));
    else
        kvStateOut = at::empty({0, 0, 0, 0, 0}, at::TensorOptions().dtype(at::kFloat).device(device));

    auto wsSize = static_cast<int64_t>(fwdLoCmm128Tiling.GetWorkspaceSize());
    auto workspace = at::empty({wsSize}, at::TensorOptions().dtype(at::kByte).device(device));

    int devidx = query.device().index();
    c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream(devidx);
    void* aclstream = stream.stream(false);

    auto kernel = [cores, aclstream, query, key, value, slopeRate, kvStateOut, resultOut, workspace,
                   td = *tilingData]() -> int {
        la_cmm128_forward<<<cores, nullptr, aclstream>>>(
            reinterpret_cast<uint8_t*>(query.data_ptr()), reinterpret_cast<uint8_t*>(key.data_ptr()),
            reinterpret_cast<uint8_t*>(value.data_ptr()), reinterpret_cast<uint8_t*>(slopeRate.data_ptr()),
            reinterpret_cast<uint8_t*>(kvStateOut.data_ptr()), reinterpret_cast<uint8_t*>(resultOut.data_ptr()),
            reinterpret_cast<uint8_t*>(workspace.data_ptr()), td);

        return 0;
    };

    at_npu::native::OpCommand::RunOpApiV2("la_cmm128_forward", kernel);
    return std::make_tuple(kvStateOut, resultOut);
}

} // namespace LightningAttn::Wrapper::Forward::lo_cmm128
