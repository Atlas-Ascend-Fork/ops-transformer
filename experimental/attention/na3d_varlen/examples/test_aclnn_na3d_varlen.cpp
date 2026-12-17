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
 * \file test_aclnn_na3d_varlen.cpp
 * \brief Na3dVarlen aclnn 调用示例（eager）。
 *
 * 场景：单个 packed 样本，网格 (T, H, W) = (4, 8, 8)，heads=4，dim=64，
 * 窗口 (3,3,3)，causal=(true,false,false)，scale = 1/sqrt(dim)。
 * 这个形状会在 kernel 内走 union-window 融合 CV 路径，且规模足够小，
 * 便于在示例内直接用 CPU 参考实现逐元素校验。
 *
 * 校验口径：CPU 侧用 float 计算（与 kernel 的 fp32 softmax 核心一致），
 * 与 NPU 的 bf16 输出比较，阈值取 3e-2（bf16 量化台阶约 0.4%，
 * 实测本场景 max|Δ| ≈ 1e-2）。
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_na3d_varlen.h"

namespace {

constexpr int64_t GRID_T = 4;
constexpr int64_t GRID_H = 8;
constexpr int64_t GRID_W = 8;
constexpr int64_t HEADS = 4;
constexpr int64_t DIM = 64;
constexpr int64_t KERNEL_T = 3;
constexpr int64_t KERNEL_H = 3;
constexpr int64_t KERNEL_W = 3;
constexpr int64_t TOKENS = GRID_T * GRID_H * GRID_W;
constexpr float MAX_ABS_TOL = 3.0e-2F;

#define CHECK_ACL(expr) \
    do { \
        const aclError status = (expr); \
        if (status != ACL_SUCCESS) { \
            std::printf("%s failed, status=%d\n", #expr, static_cast<int>(status)); \
            return status; \
        } \
    } while (0)

struct TensorResource {
    void* device = nullptr;
    aclTensor* tensor = nullptr;
};

uint16_t FloatToBf16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<uint16_t>(bits >> 16U);
}

float Bf16ToFloat(uint16_t value)
{
    uint32_t bits = static_cast<uint32_t>(value) << 16U;
    float result = 0.0F;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

aclError CreateBf16Tensor(const std::vector<int64_t>& shape, TensorResource& resource)
{
    int64_t count = 1;
    for (int64_t dim : shape) {
        count *= dim;
    }
    const size_t bytes = static_cast<size_t>(count) * sizeof(uint16_t);
    CHECK_ACL(aclrtMalloc(&resource.device, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemset(resource.device, bytes, 0, bytes));
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    resource.tensor = aclCreateTensor(shape.data(), shape.size(), ACL_BF16, strides.data(), 0, ACL_FORMAT_ND,
                                      shape.data(), shape.size(), resource.device);
    return resource.tensor == nullptr ? ACL_ERROR_INVALID_PARAM : ACL_SUCCESS;
}

void DestroyTensor(TensorResource& resource)
{
    if (resource.tensor != nullptr) {
        aclDestroyTensor(resource.tensor);
        resource.tensor = nullptr;
    }
    if (resource.device != nullptr) {
        aclrtFree(resource.device);
        resource.device = nullptr;
    }
}

// ---------------------------------------------------------------------------
// CPU 参考实现：逐轴窗口 + 笛卡尔积邻域 + softmax
// ---------------------------------------------------------------------------

// 返回某轴上 query q 的起始邻居与个数（causal 左锚定，非 causal 边界内移）
void AxisWindow(int64_t length, int64_t kernel, int64_t q, bool causal, int64_t& start, int64_t& count)
{
    int64_t k = kernel > length ? length : kernel; // k_eff = min(k, L)
    if (causal) {
        start = q - (k - 1);
        if (start < 0) {
            start = 0;
        }
        count = q - start + 1;
        return;
    }
    const int64_t left = k / 2;
    const int64_t right = k - 1 - left;
    int64_t center = q;
    const int64_t lo = left;
    const int64_t hi = length - 1 - right;
    if (center < lo) {
        center = lo;
    }
    if (center > hi) {
        center = hi;
    }
    start = center - left;
    count = k;
}

void Reference(const std::vector<uint16_t>& q, const std::vector<uint16_t>& k, const std::vector<uint16_t>& v,
               std::vector<float>& out, float scale)
{
    out.assign(static_cast<size_t>(TOKENS * HEADS * DIM), 0.0F);
    std::vector<int64_t> nbr;
    std::vector<float> score;

    for (int64_t t = 0; t < GRID_T; ++t) {
        for (int64_t h = 0; h < GRID_H; ++h) {
            for (int64_t w = 0; w < GRID_W; ++w) {
                int64_t st = 0, ct = 0, sh = 0, ch = 0, sw = 0, cw = 0;
                AxisWindow(GRID_T, KERNEL_T, t, true, st, ct);
                AxisWindow(GRID_H, KERNEL_H, h, false, sh, ch);
                AxisWindow(GRID_W, KERNEL_W, w, false, sw, cw);

                nbr.clear();
                for (int64_t dt = 0; dt < ct; ++dt) {
                    for (int64_t dh = 0; dh < ch; ++dh) {
                        for (int64_t dw = 0; dw < cw; ++dw) {
                            const int64_t ti = st + dt;
                            const int64_t hi = sh + dh;
                            const int64_t wi = sw + dw;
                            nbr.push_back((ti * GRID_H + hi) * GRID_W + wi);
                        }
                    }
                }

                const int64_t query = (t * GRID_H + h) * GRID_W + w;
                for (int64_t head = 0; head < HEADS; ++head) {
                    const size_t qBase = (static_cast<size_t>(query) * HEADS + head) * DIM;
                    score.resize(nbr.size());
                    float maxScore = -INFINITY;
                    for (size_t n = 0; n < nbr.size(); ++n) {
                        const size_t kBase = (static_cast<size_t>(nbr[n]) * HEADS + head) * DIM;
                        float acc = 0.0F;
                        for (int64_t d = 0; d < DIM; ++d) {
                            acc += Bf16ToFloat(q[qBase + d]) * Bf16ToFloat(k[kBase + d]);
                        }
                        score[n] = acc * scale;
                        maxScore = std::fmax(maxScore, score[n]);
                    }
                    float sum = 0.0F;
                    for (size_t n = 0; n < nbr.size(); ++n) {
                        score[n] = std::exp(score[n] - maxScore);
                        sum += score[n];
                    }
                    const float invSum = 1.0F / sum;
                    const size_t oBase = (static_cast<size_t>(query) * HEADS + head) * DIM;
                    for (size_t n = 0; n < nbr.size(); ++n) {
                        const float weight = score[n] * invSum;
                        const size_t vBase = (static_cast<size_t>(nbr[n]) * HEADS + head) * DIM;
                        for (int64_t d = 0; d < DIM; ++d) {
                            out[oBase + d] += weight * Bf16ToFloat(v[vBase + d]);
                        }
                    }
                }
            }
        }
    }
}

float DeterministicValue(int64_t index)
{
    // 简单可复现的伪随机：[-1, 1)
    const float x = std::sin(static_cast<float>(index) * 12.9898F) * 43758.5453F;
    return 2.0F * (x - std::floor(x)) - 1.0F;
}

} // namespace

int main()
{
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    const std::vector<int64_t> tokenShape = {TOKENS, HEADS, DIM};
    const int64_t count = TOKENS * HEADS * DIM;
    std::vector<uint16_t> hostQ(static_cast<size_t>(count));
    std::vector<uint16_t> hostK(static_cast<size_t>(count));
    std::vector<uint16_t> hostV(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        hostQ[i] = FloatToBf16(DeterministicValue(i));
        hostK[i] = FloatToBf16(DeterministicValue(i + 7));
        hostV[i] = FloatToBf16(DeterministicValue(i + 13));
    }

    TensorResource q, k, v, out;
    int ret = 0;
    do {
        if (CreateBf16Tensor(tokenShape, q) != ACL_SUCCESS || CreateBf16Tensor(tokenShape, k) != ACL_SUCCESS ||
            CreateBf16Tensor(tokenShape, v) != ACL_SUCCESS || CreateBf16Tensor(tokenShape, out) != ACL_SUCCESS) {
            std::printf("create tensor failed\n");
            ret = 1;
            break;
        }
        const size_t bytes = static_cast<size_t>(count) * sizeof(uint16_t);
        CHECK_ACL(aclrtMemcpy(q.device, bytes, hostQ.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(k.device, bytes, hostK.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(v.device, bytes, hostV.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));

        const int64_t sampleShapesData[3] = {GRID_T, GRID_H, GRID_W};
        const int64_t kernelData[3] = {KERNEL_T, KERNEL_H, KERNEL_W};
        const bool causalData[3] = {true, false, false};
        aclIntArray* sampleShapes = aclCreateIntArray(sampleShapesData, 3);
        aclIntArray* kernelSize = aclCreateIntArray(kernelData, 3);
        aclBoolArray* isCausal = aclCreateBoolArray(causalData, 3);

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        const aclError getWs = aclnnNa3dVarlenGetWorkspaceSize(
            q.tensor, k.tensor, v.tensor, sampleShapes, kernelSize, isCausal,
            static_cast<double>(1.0F / std::sqrt(static_cast<float>(DIM))), out.tensor, &workspaceSize, &executor);
        aclDestroyIntArray(sampleShapes);
        aclDestroyIntArray(kernelSize);
        aclDestroyBoolArray(isCausal);
        if (getWs != 0) {
            std::printf("aclnnNa3dVarlenGetWorkspaceSize failed, status=%d\n", static_cast<int>(getWs));
            ret = 1;
            break;
        }
        std::printf("workspace bytes = %llu\n", static_cast<unsigned long long>(workspaceSize));

        void* workspace = nullptr;
        if (workspaceSize > 0) {
            CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
        }
        const aclError run = aclnnNa3dVarlen(workspace, workspaceSize, executor, stream);
        if (run != 0) {
            std::printf("aclnnNa3dVarlen failed, status=%d\n", static_cast<int>(run));
            ret = 1;
            break;
        }
        CHECK_ACL(aclrtSynchronizeStream(stream));

        std::vector<uint16_t> hostOut(static_cast<size_t>(count));
        CHECK_ACL(aclrtMemcpy(hostOut.data(), bytes, out.device, bytes, ACL_MEMCPY_DEVICE_TO_HOST));

        std::vector<float> expected;
        Reference(hostQ, hostK, hostV, expected, 1.0F / std::sqrt(static_cast<float>(DIM)));

        float maxAbs = 0.0F;
        int64_t bad = 0;
        for (int64_t i = 0; i < count; ++i) {
            const float actual = Bf16ToFloat(hostOut[i]);
            if (!std::isfinite(actual)) {
                ++bad;
                continue;
            }
            maxAbs = std::fmax(maxAbs, std::fabs(actual - expected[static_cast<size_t>(i)]));
        }
        std::printf("max|npu-golden| = %.6f, non-finite = %lld, tol = %.3f\n", maxAbs, static_cast<long long>(bad),
                    MAX_ABS_TOL);
        if (bad != 0 || maxAbs > MAX_ABS_TOL) {
            std::printf("FAIL\n");
            ret = 1;
        } else {
            std::printf("PASS\n");
        }
        if (workspace != nullptr) {
            aclrtFree(workspace);
        }
    } while (false);

    DestroyTensor(q);
    DestroyTensor(k);
    DestroyTensor(v);
    DestroyTensor(out);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ret;
}
