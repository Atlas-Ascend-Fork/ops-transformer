/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */

#include <torch/extension.h>
#include <cstdint>
#include <cmath>
#include <mutex>
#include <string>

#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "aclnn_common.h"
#include "hccl_common.h"
#include "apace/core/aiv_comm/collective_comm_context.h"
#include "apace/utils/comm_channel_builder.h"
#include "torch_npu/csrc/aten/common/from_blob.h"

namespace all_reduce_mhc_norm_comm {
constexpr uint32_t kMaxRanks = 8U;
constexpr uint32_t kMaxTokens = 8U;
constexpr uint32_t kHiddenSize = 5120U;
constexpr uint32_t kCommSlotBytes = kMaxTokens * kHiddenSize * sizeof(uint16_t);
constexpr uint32_t kNotifySlotBytes = 32U;
constexpr uint64_t kRecvPhaseBytes = static_cast<uint64_t>(kMaxRanks) * kCommSlotBytes;
constexpr uint64_t kNotifyBaseOffset = 2ULL * kRecvPhaseBytes;
constexpr uint64_t kNotifyAreaBytes = 2ULL * kMaxRanks * kNotifySlotBytes;
constexpr uint64_t kCommMemBytes = kNotifyBaseOffset + kNotifyAreaBytes;
constexpr uint64_t kPhaseStateBytes = 32U;
constexpr uint64_t kPhaseOffset = (kCommMemBytes + 31U) / 32U * 32U;
constexpr uint64_t kRequiredHcclBufferBytes = kPhaseOffset + kPhaseStateBytes;

using CommContext = Apace::AivComm::CommUdmaContext;

constexpr uint32_t kCommContextBytes = sizeof(CommContext);
constexpr uint32_t kCommContextElements = kCommContextBytes / sizeof(int32_t);

static_assert(sizeof(CommContext) == 1032U, "unexpected CommUdmaContext layout");
static_assert(kCommContextElements == 258U, "unexpected communication context element count");
static_assert(kRequiredHcclBufferBytes == 1311264U, "phase reservation ABI changed");

using Builder = CommChannelBuilder<ChannelMode::URMA>;
namespace {
void CheckHccl(HcclResult result, const char* operation)
{
    TORCH_CHECK(result == HCCL_SUCCESS, "all-reduce mHC ", operation, " failed, ret=", static_cast<int>(result));
}

at::Tensor WrapContext(void* deviceContext, int32_t deviceIndex)
{
    const c10::Device device(c10::DeviceType::PrivateUse1, deviceIndex);
    auto context = at_npu::native::from_blob(
        deviceContext, {static_cast<int64_t>(kCommContextElements)}, [](void*) {},
        at::TensorOptions().dtype(at::kInt).device(device), device);
    TORCH_CHECK(context.defined() && context.is_contiguous(), "cannot wrap all-reduce mHC communication context");
    return context;
}
} // namespace

at::Tensor CreateUrmaContext(const std::string& groupName, const std::string& contextTag)
{
    TORCH_CHECK(!groupName.empty(), "group name must not be empty");
    TORCH_CHECK(!contextTag.empty(), "context tag must not be empty");
    static std::mutex preparationMutex;
    std::lock_guard<std::mutex> lock(preparationMutex);

    InitHcclEngineCtxFunctions();

    HcclComm comm = nullptr;
    CheckHccl(HcomGetCommHandleByGroupFunc(groupName.c_str(), &comm), "HcomGetCommHandleByGroup");
    TORCH_CHECK(comm != nullptr, "HCCL returned a null communicator for ", groupName);

    uint32_t rankId = 0U;
    uint32_t rankSize = 0U;
    CheckHccl(HcclGetRankIdFunc(comm, &rankId), "HcclGetRankId");
    CheckHccl(HcclGetRankSizeFunc(comm, &rankSize), "HcclGetRankSize");
    TORCH_CHECK(rankSize >= 2U && rankSize <= kMaxRanks && rankId < rankSize, "invalid HCCL rank/size");

    void* localBuffer = nullptr;
    uint64_t bufferBytes = 0U;
    CheckHccl(HcclGetHcclBufferFunc(comm, &localBuffer, &bufferBytes), "HcclGetHcclBuffer");
    const uint64_t bufferAddress = reinterpret_cast<uint64_t>(localBuffer);
    TORCH_CHECK(localBuffer != nullptr && bufferAddress % 32U == 0U && bufferBytes >= kRequiredHcclBufferBytes,
                "HCCL buffer must be 32B aligned and provide at least ", kRequiredHcclBufferBytes, " bytes, got ",
                bufferBytes);

    Builder builder(comm);
    Apace::AivComm::CommUdmaContext hostContext{};
    void* deviceContext =
        builder.CreateDeviceContext(&hostContext, sizeof(CommContext), contextTag.c_str(), &hostContext, nullptr);
    TORCH_CHECK(deviceContext != nullptr, "CreateDeviceContext failed, ctxTag: ", contextTag);

    // The Builder clears the HCCL buffer on first creation.  The phase lives in
    // the reserved tail and must remain untouched on context reuse.
    int32_t currentDevice = 0;
    TORCH_CHECK(aclrtGetDevice(&currentDevice) == ACL_SUCCESS, "aclrtGetDevice failed");
    return WrapContext(deviceContext, currentDevice);
}

int64_t GetHcclBufferSize(const std::string& groupName)
{
    TORCH_CHECK(!groupName.empty(), "group name must not be empty");
    InitHcclEngineCtxFunctions();
    HcclComm comm = nullptr;
    CheckHccl(HcomGetCommHandleByGroupFunc(groupName.c_str(), &comm), "HcomGetCommHandleByGroup");
    TORCH_CHECK(comm != nullptr, "HCCL returned a null communicator for ", groupName);
    void* buffer = nullptr;
    uint64_t bytes = 0U;
    CheckHccl(HcclGetHcclBufferFunc(comm, &buffer, &bytes), "HcclGetHcclBuffer");
    TORCH_CHECK(buffer != nullptr, "HcclGetHcclBuffer returned a null buffer");
    return static_cast<int64_t>(bytes);
}

} // namespace all_reduce_mhc_norm_comm
namespace op_api {

static void check_inputs(const at::Tensor& h, const at::Tensor& residual, const at::Tensor& comb,
                         const at::Tensor& post, const at::Tensor& fn, const at::Tensor& scale, const at::Tensor& base,
                         const at::Tensor& pre, const at::Tensor& weight)
{
    TORCH_CHECK(h.dtype() == at::kBFloat16 && h.dim() == 2 &&
                    (h.size(0) == 6 || h.size(0) == all_reduce_mhc_norm_comm::kMaxTokens) && h.size(1) == 5120 &&
                    h.is_contiguous(),
                "h_out must be contiguous bf16 [T, 5120], T=6 or T=8");
    const int64_t tokenCount = h.size(0);
    TORCH_CHECK(residual.dtype() == at::kBFloat16 && residual.dim() == 3 && residual.size(0) == tokenCount &&
                    residual.size(1) == 4 && residual.size(2) == 5120,
                "residual must be bf16 [T, 4, 5120] with the same T as h_out");
    TORCH_CHECK(comb.dtype() == at::kFloat && comb.dim() == 3 && comb.size(0) == tokenCount && comb.size(1) == 4 &&
                    comb.size(2) == 4,
                "comb must be fp32 [T, 4, 4] with the same T as h_out");
    TORCH_CHECK(post.dtype() == at::kFloat && post.dim() == 2 && post.size(0) == tokenCount && post.size(1) == 4,
                "post must be fp32 [T, 4] with the same T as h_out");
    TORCH_CHECK(fn.dtype() == at::kFloat && fn.dim() == 2 && fn.size(0) == 24 && fn.size(1) == 20480,
                "fn must be fp32 [24, 20480]");
    TORCH_CHECK(scale.dtype() == at::kFloat && scale.numel() == 3 && base.dtype() == at::kFloat && base.numel() == 24 &&
                    pre.dtype() == at::kFloat && pre.dim() == 2 && pre.size(0) == tokenCount && pre.size(1) == 4 &&
                    weight.dtype() == at::kBFloat16 && weight.numel() == 5120,
                "invalid all_reduce_mhc_norm auxiliary tensors; pre must share h_out's T");
    for (const auto& t : {h, residual, comb, post, fn, scale, base, pre, weight}) {
        TORCH_CHECK(t.is_contiguous(), "all_reduce_mhc_norm inputs must be contiguous");
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> npu_all_reduce_mhc_norm(
    const at::Tensor& comm_context, const at::Tensor& h, const at::Tensor& residual, const at::Tensor& comb,
    const at::Tensor& post, const at::Tensor& fn, const at::Tensor& scale, const at::Tensor& base,
    const at::Tensor& pre, const at::Tensor& weight, int64_t world_size, int64_t hc_mult, int64_t sinkhorn_iters,
    double norm_eps, double hc_eps)
{
    TORCH_CHECK(comm_context.dtype() == at::kInt && comm_context.dim() == 1 &&
                    comm_context.numel() == static_cast<int64_t>(all_reduce_mhc_norm_comm::kCommContextElements) &&
                    comm_context.is_contiguous(),
                "comm_context must be contiguous int32 [258]");
    TORCH_CHECK(world_size >= 2 && world_size <= static_cast<int64_t>(all_reduce_mhc_norm_comm::kMaxRanks),
                "world_size must be in [2, 8]");
    TORCH_CHECK(hc_mult == 4 && sinkhorn_iters >= 1 && sinkhorn_iters <= 20,
                "hc_mult must be 4 and sinkhorn_iters must be in [1, 20]");
    TORCH_CHECK(std::isfinite(norm_eps) && norm_eps > 0.0 && std::isfinite(hc_eps) && hc_eps > 0.0,
                "norm_eps and hc_eps must be finite positive values");
    check_inputs(h, residual, comb, post, fn, scale, base, pre, weight);
    for (const auto& t : {h, residual, comb, post, fn, scale, base, pre, weight}) {
        TORCH_CHECK(t.device() == h.device(), "all_reduce_mhc_norm inputs must share device");
    }
    TORCH_CHECK(comm_context.device() == h.device(), "comm_context must share device");
    auto reduced = at::empty_like(h);
    auto z = at::empty_like(residual);
    auto y = at::empty_like(h);
    auto new_post = at::empty_like(post);
    auto new_comb = at::empty_like(comb);
    auto new_pre = at::empty_like(pre);
    auto norm = at::empty_like(h);
    ACLNN_CMD(aclnnAllReduceMhcNorm, comm_context, h, residual, comb, post, fn, scale, base, pre, weight, world_size,
              norm_eps, hc_eps, hc_mult, sinkhorn_iters, reduced, z, y, new_post, new_comb, new_pre, norm);
    return {reduced, z, y, new_post, new_comb, new_pre, norm};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("create_urma_context", &all_reduce_mhc_norm_comm::CreateUrmaContext,
          "create URMA all-reduce communication context", py::arg("group"), py::arg("ctx_tag"));
    m.def("get_hccl_buffer_size", &all_reduce_mhc_norm_comm::GetHcclBufferSize, "get HCCL buffer size",
          py::arg("group"));
    m.def("npu_all_reduce_mhc_norm", &npu_all_reduce_mhc_norm, "run all-reduce mHC pre norm split notify");
}

} // namespace op_api
