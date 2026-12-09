// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
// See LICENSE in the repository root.

#include <acl/acl.h>
#include "aclnnop/aclnn_mla_prologue_mxfp8_tp4.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void Check(int status, const char* operation)
{
    if (status != 0) {
        throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
    }
}

void Require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct Buffer {
    void* data = nullptr;
    explicit Buffer(size_t bytes)
    {
        if (bytes != 0) {
            Check(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        }
    }
    ~Buffer()
    {
        if (data != nullptr) {
            aclrtFree(data);
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Tensor {
    std::vector<uint8_t> host;
    Buffer buffer;
    aclTensor* tensor = nullptr;

    template <typename T>
    Tensor(std::vector<int64_t> shape, aclDataType dtype, T value, aclFormat format = ACL_FORMAT_ND)
        : host(Elements(shape) * sizeof(T)),
          buffer(host.size())
    {
        for (size_t offset = 0; offset < host.size(); offset += sizeof(T)) {
            std::memcpy(host.data() + offset, &value, sizeof(T));
        }
        Upload();
        std::vector<int64_t> strides(shape.size(), 1);
        for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        // UINT8 NZ stores [N/32, K/16, 16, 32] for the aligned [K,N] weights.
        auto storage = shape;
        if (format == ACL_FORMAT_FRACTAL_NZ) {
            storage = {shape[1] / 32, shape[0] / 16, 16, 32};
        }
        tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, format, storage.data(),
                                 storage.size(), buffer.data);
        Require(tensor != nullptr, "aclCreateTensor returned null");
    }
    ~Tensor()
    {
        if (tensor != nullptr) {
            aclDestroyTensor(tensor);
        }
    }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    static size_t Elements(const std::vector<int64_t>& shape)
    {
        size_t count = 1;
        for (auto dimension : shape) {
            count *= dimension;
        }
        return count;
    }
    void Upload()
    {
        Check(aclrtMemcpy(buffer.data, host.size(), host.data(), host.size(), ACL_MEMCPY_HOST_TO_DEVICE), "upload");
    }
    std::vector<uint8_t> Download() const
    {
        std::vector<uint8_t> result(host.size());
        Check(aclrtMemcpy(result.data(), result.size(), buffer.data, result.size(), ACL_MEMCPY_DEVICE_TO_HOST),
              "download");
        return result;
    }
};

void Run(int64_t m, int64_t tp, aclrtStream stream)
{
    const int64_t width = 32768 / tp;
    // Nonzero BF16 x, zero FP8 weights and unit E8M0 scales give exactly zero
    // projections. Gamma=1, cos=1 and sin=0 preserve zero through RMS/RoPE.
    Tensor x({m, 4096}, ACL_BF16, uint16_t{0x3f80});
    Tensor wqa({4096, 1024}, ACL_UINT8, uint8_t{0}, ACL_FORMAT_FRACTAL_NZ);
    Tensor wqaScale({64, 1024, 2}, ACL_UINT8, uint8_t{127});
    Tensor wkv({4096, 512}, ACL_UINT8, uint8_t{0}, ACL_FORMAT_FRACTAL_NZ);
    Tensor wkvScale({64, 512, 2}, ACL_UINT8, uint8_t{127});
    Tensor wqb({1024, width}, ACL_UINT8, uint8_t{0}, ACL_FORMAT_FRACTAL_NZ);
    Tensor wqbScale({16, width, 2}, ACL_UINT8, uint8_t{127});
    Tensor qGamma({1024}, ACL_BF16, uint16_t{0x3f80});
    Tensor headGamma({512}, ACL_BF16, uint16_t{0x3f80});
    Tensor cos({m, 1, 1, 64}, ACL_FLOAT, 1.0f);
    Tensor sin({m, 1, 1, 64}, ACL_FLOAT, 0.0f);
    Tensor slots({m}, ACL_INT32, int32_t{-1});
    Tensor cache({1, 128, 1, 608}, ACL_UINT8, uint8_t{0xa5});
    Tensor q({m, width}, ACL_BF16, uint16_t{0x7fc0});
    Tensor qr({m, 1024}, ACL_UINT8, uint8_t{0xa5});
    Tensor qrScale({m, 16, 2}, ACL_UINT8, uint8_t{0xa5});
    // Last token is invalid; other tokens write distinct rows 0 .. M-2.
    for (int32_t token = 0; token < m - 1; ++token) {
        std::memcpy(slots.host.data() + token * sizeof(token), &token, sizeof(token));
    }
    slots.Upload();
    auto invoke = [&]() {
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        // Reuse the exact cache descriptor for input AND output: no cache copy.
        Check(aclnnMlaPrologueMxfp8Tp4GetWorkspaceSize(
                  x.tensor, wqa.tensor, wqaScale.tensor, wkv.tensor, wkvScale.tensor, wqb.tensor, wqbScale.tensor,
                  qGamma.tensor, headGamma.tensor, headGamma.tensor, cos.tensor, sin.tensor, slots.tensor, cache.tensor,
                  m, tp, q.tensor, qr.tensor, qrScale.tensor, cache.tensor, &bytes, &executor),
              "GetWorkspaceSize");
        Buffer workspace(bytes);
        Check(aclnnMlaPrologueMxfp8Tp4(workspace.data, bytes, executor, stream), "execute");
        Check(aclrtSynchronizeStream(stream), "synchronize");
    };
    invoke();
    const auto qBytes = q.Download();
    const auto qrBytes = qr.Download();
    const auto scaleBytes = qrScale.Download();
    const auto cacheBytes = cache.Download();
    for (size_t i = 0; i < qBytes.size(); i += 2) {
        Require(qBytes[i] == 0 && (qBytes[i + 1] & 0x7f) == 0, "nonzero Q");
    }
    for (auto value : qrBytes) {
        Require((value & 0x7f) == 0, "nonzero Qr");
    }
    for (int64_t row = 0; row < 128; ++row) {
        const size_t offset = row * 608;
        if (row >= m - 1) {
            Require(
                std::equal(cacheBytes.begin() + offset, cacheBytes.begin() + offset + 608, cache.host.begin() + offset),
                "unselected KV row changed");
        } else {
            for (size_t i = 0; i < 128; i += 2) {
                Require(cacheBytes[offset + i] == 0 && (cacheBytes[offset + i + 1] & 0x7f) == 0, "nonzero KV RoPE");
            }
            for (size_t i = 128; i < 576; ++i) {
                Require((cacheBytes[offset + i] & 0x7f) == 0, "nonzero KV no-RoPE");
            }
            for (size_t i = 590; i < 608; ++i) {
                Require(cacheBytes[offset + i] == 0, "KV padding is not zero");
            }
        }
    }
    invoke();
    Require(q.Download() == qBytes && qr.Download() == qrBytes && qrScale.Download() == scaleBytes &&
                cache.Download() == cacheBytes,
            "repeated invocation differs bitwise");
    std::cout << "PASS M=" << m << " TP=" << tp << ": zero projection, KV slots, repeatability\n";
}
} // namespace

int main(int argc, char** argv)
{
    const int device = argc > 1 ? std::stoi(argv[1]) : 0;
    aclrtStream stream = nullptr;
    bool initialized = false;
    bool deviceSet = false;
    int result = 0;
    try {
        Check(aclInit(nullptr), "aclInit");
        initialized = true;
        Check(aclrtSetDevice(device), "aclrtSetDevice");
        deviceSet = true;
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        for (int64_t m : {4, 8}) {
            for (int64_t tp : {4, 8}) {
                Run(m, tp, stream);
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    if (deviceSet) {
        aclrtResetDevice(device);
    }
    if (initialized) {
        aclFinalize();
    }
    return result;
}
