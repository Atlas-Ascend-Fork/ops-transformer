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
 * \file kv_compress_epilog.cpp
 * \brief
 */

#include <torch/extension.h>
#include "aclnn_common.h"

namespace op_api {
using namespace at_npu::native;

namespace {
constexpr int64_t MIN_TAIL_DIM = 64;
constexpr int64_t TAIL_DIM_ALIGN = 64;
constexpr int64_t QUANT_MODE_MIN = 0;
constexpr int64_t MXFP_TAIL_DIM_ALIGN = 128;     // mode3/4 的 d 对齐约束（v1.12）
constexpr int64_t HIFLOAT_TAIL_DIM_LIMIT = 8192; // mode5/6 的 d 取值上限
constexpr int64_t HIF4_GROUP_SIZE = 64;          // mode5 固定 64 元素/group
constexpr int64_t QUANT_MODE_NOPE_ROPE_FP4_E8M0 = 7;
constexpr int64_t QUANT_MODE_NOPE_ROPE_FP8_E8M0 = 8;
// 0-2: 分段量化，3/4: 全行 FP8/FP4，5/6: HiF4/HiF8，7/8: 全行 FP4/FP8 + E8M0。
constexpr int64_t QUANT_MODE_MAX = QUANT_MODE_NOPE_ROPE_FP8_E8M0;

void CheckNopeRopeFpE8m0Inputs(const at::Tensor& cache, const at::Tensor& x, const at::Tensor& slotMapping,
                               int64_t quantGroupSize, int64_t quantMode, bool roundScale, double xScale)
{
    // ACLNN 异步下发，参数错误需要在当前 Torch 调用中抛出。
    const bool isFp4 = quantMode == QUANT_MODE_NOPE_ROPE_FP4_E8M0;
    TORCH_CHECK(x.device() == cache.device() && x.device() == slotMapping.device(),
                "cache, x and slot_mapping must be on the same device");
    TORCH_CHECK(quantGroupSize == 32 || (!isFp4 && quantGroupSize == 128), "quant_group_size must be ",
                isFp4 ? "32" : "32 or 128", ", got ", quantGroupSize);
    TORCH_CHECK(roundScale, "round_scale must be true for quant_mode 7/8");
    TORCH_CHECK(xScale == 1.0, "x_scale must be exactly 1.0 for quant_mode 7/8");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16, got ", x.scalar_type());
    TORCH_CHECK(slotMapping.scalar_type() == at::kInt || slotMapping.scalar_type() == at::kLong,
                "slot_mapping must be int32 or int64, got ", slotMapping.scalar_type());
    const auto cacheType = cache.scalar_type();
    TORCH_CHECK(isFp4 ? cacheType == at::kByte : (cacheType == at::kFloat8_e4m3fn || cacheType == at::kFloat8_e5m2),
                "cache must be ", isFp4 ? "uint8" : "float8_e4m3fn or float8_e5m2", ", got ", cacheType);
    TORCH_CHECK(x.dim() == 2 && slotMapping.size(0) == x.size(0), "expected x[T, D] and slot_mapping[T], got ",
                x.sizes(), " and ", slotMapping.sizes());
    const int64_t tailDim = x.size(1);
    const int64_t alignment = quantGroupSize == 32 ? TAIL_DIM_ALIGN : quantGroupSize;
    TORCH_CHECK(tailDim > 0 && tailDim <= 8192 && tailDim % alignment == 0,
                "x last dimension must be in (0, 8192] and divisible by ", alignment, ", got ", tailDim);
    const int64_t recordBytes = (isFp4 ? tailDim / 2 : tailDim) + tailDim / quantGroupSize;
    // ACLNN GetWorkspaceSize 同步校验 cache 步长。
    TORCH_CHECK((cache.dim() == 2 && cache.size(1) == recordBytes) ||
                    (cache.dim() == 4 && cache.size(2) == 1 && cache.size(3) == 8 * recordBytes),
                "expected cache [N, ", recordBytes, "] or [B, H, 1, ", 8 * recordBytes, "], got ", cache.sizes());
}
} // namespace

void KvCompressEpilog(at::Tensor& cache, const at::Tensor& x, const at::Tensor& slotMapping, int64_t quantGroupSize,
                      int64_t quantMode, bool roundScale, double xScale)
{
    TORCH_CHECK(cache.numel() > 0, "Tensor cache is empty.");
    TORCH_CHECK(x.dim() >= 2, "x should be at least 2-dim, but got ", x.dim());
    TORCH_CHECK(slotMapping.dim() == x.dim() - 1, "slot_mapping dim should equal x dim - 1, but got slot_mapping dim ",
                slotMapping.dim(), " and x dim ", x.dim());
    TORCH_CHECK(quantMode >= QUANT_MODE_MIN && quantMode <= QUANT_MODE_MAX,
                "quant_mode should be one of 0/1/2/3/4/5/6/7/8 "
                "(fp8_bf16/fp8_e8m0/hifloat8_fp4/nope_rope_fp8_bf16/nope_rope_fp4_bf16/hifloat4/hifloat8/"
                "nope_rope_fp4_e8m0/nope_rope_fp8_e8m0), but got ",
                quantMode);
    int64_t tailDim = x.size(x.dim() - 1);
    if (quantMode == 3 || quantMode == 4) {
        // mode3/4：全行量化（无 rope/nope 拆分），d > 0 且 d % quant_group_size == 0；
        // cache 支持平铺 2D / 分页 4D；mode3 cache 须为 float8_e4m3fn/float8_e5m2，mode4 须为 uint8。
        TORCH_CHECK(tailDim > 0, "The last dim (d) of x should be positive when quant_mode is 3/4, but got ", tailDim);
        TORCH_CHECK(tailDim % quantGroupSize == 0,
                    "The last dim (d) of x should be divisible by quant_group_size when quant_mode is 3/4, but got d ",
                    tailDim, " and group ", quantGroupSize);
        TORCH_CHECK(tailDim % MXFP_TAIL_DIM_ALIGN == 0,
                    "The last dim (d) of x should be a multiple of 128 when quant_mode is 3/4, but got ", tailDim);
        TORCH_CHECK((quantMode == 3 && quantGroupSize == 32) ||
                        (quantMode == 4 && (quantGroupSize == 16 || quantGroupSize == 32)),
                    "quant_group_size should be 32 when quant_mode==3, and 16 or 32 when quant_mode==4, but got mode ",
                    quantMode, " and group ", quantGroupSize);
        TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x dtype should be bfloat16 when quant_mode is 3/4, but got ",
                    x.scalar_type());
        TORCH_CHECK(slotMapping.scalar_type() == at::kInt || slotMapping.scalar_type() == at::kLong,
                    "slot_mapping dtype should be int32 or int64 when quant_mode is 3/4, but got ",
                    slotMapping.scalar_type());
        TORCH_CHECK(cache.dim() == 2 || cache.dim() == 4,
                    "cache should be 2D (flat) or 4D (paged) when quant_mode is 3/4, but got ", cache.dim(), "-dim");
        if (quantMode == 3) {
            TORCH_CHECK(cache.scalar_type() == at::kFloat8_e4m3fn || cache.scalar_type() == at::kFloat8_e5m2,
                        "cache dtype should be float8_e4m3fn or float8_e5m2 when quant_mode==3, but got ",
                        cache.scalar_type());
        } else {
            TORCH_CHECK(cache.scalar_type() == at::kByte, "cache dtype should be uint8 when quant_mode==4, but got ",
                        cache.scalar_type());
        }
    } else if (quantMode == 5 || quantMode == 6) {
        // mode5/6：全尾轴量化（无 rope/nope 拆分），cache 须为 uint8，支持平铺 2D / 分页 4D。
        // mode5(HiF4)：d 按 64 元素一组，每组一个 fp32 scale；x_scale 为保留参数须为 1.0。
        // mode6(HiF8)：静态量化，整行共用 x_scale，无 scale 段；d 无需 64 对齐。
        TORCH_CHECK(tailDim > 0 && tailDim <= HIFLOAT_TAIL_DIM_LIMIT,
                    "The last dim (d) of x should be in (0, 8192] when quant_mode is 5/6, but got ", tailDim);
        if (quantMode == 5) {
            TORCH_CHECK(tailDim % HIF4_GROUP_SIZE == 0,
                        "The last dim (d) of x should be a multiple of 64 when quant_mode is 5, but got ", tailDim);
            TORCH_CHECK(quantGroupSize == HIF4_GROUP_SIZE, "quant_group_size should be 64 when quant_mode==5, but got ",
                        quantGroupSize);
            TORCH_CHECK(xScale == 1.0, "x_scale is reserved and must be 1.0 when quant_mode==5, but got ", xScale);
        }
        TORCH_CHECK(cache.scalar_type() == at::kByte, "cache dtype should be uint8 when quant_mode is 5/6, but got ",
                    cache.scalar_type());
        TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x dtype should be bfloat16 when quant_mode is 5/6, but got ",
                    x.scalar_type());
        TORCH_CHECK(slotMapping.scalar_type() == at::kInt || slotMapping.scalar_type() == at::kLong,
                    "slot_mapping dtype should be int32 or int64 when quant_mode is 5/6, but got ",
                    slotMapping.scalar_type());
        TORCH_CHECK(cache.dim() == 2 || cache.dim() == 4,
                    "cache should be 2D (flat) or 4D (paged) when quant_mode is 5/6, but got ", cache.dim(), "-dim");
    } else if (quantMode == QUANT_MODE_NOPE_ROPE_FP4_E8M0 || quantMode == QUANT_MODE_NOPE_ROPE_FP8_E8M0) {
        CheckNopeRopeFpE8m0Inputs(cache, x, slotMapping, quantGroupSize, quantMode, roundScale, xScale);
    } else {
        TORCH_CHECK(tailDim > MIN_TAIL_DIM && tailDim % TAIL_DIM_ALIGN == 0,
                    "The last dim (d) of x should be greater than 64 and 64-aligned, but got ", tailDim);
    }

    auto localDevice = c10::Device(cache.device());
    const c10::OptionalDeviceGuard deviceGuard(localDevice);

    float xScaleF = static_cast<float>(xScale);
    StorageShapeTensor xWrapped{x};
    StorageShapeTensor slotMappingWrapped{slotMapping};
    ACLNN_CMD(aclnnKvCompressEpilog, cache, xWrapped, slotMappingWrapped, quantGroupSize, quantMode, roundScale,
              xScaleF);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("kv_compress_epilog", &KvCompressEpilog, "kv_compress_epilog");
}
} // namespace op_api
