/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file distribute_barrier_gen_task.cpp
 * \brief
 */
#include <array>
#include <cstring>
#include <memory>
#include "fallback/fallback_2stages.h"
#include "common/utils/mc2_gen_task_common_inc.h"
#include "hccl/hccl_types.h"
#include "register/register_custom_pass.h"
#include "../op_api/distribute_barrier_base.h"
#include "op_host/util/op_const_def.h"

namespace ops {
constexpr size_t X_REF_INDEX = 0U;
constexpr size_t TIME_OUT_INDEX = 1U;
constexpr size_t ELASTIC_INFO_INDEX = 2U;
constexpr size_t GROUP_INDEX = 0U;
constexpr size_t WORLD_SIZE_INDEX = 1U;

static ge::Status ReportBarrierGraphFailure(const char* name, ge::CustomPassContext& context, const std::string& reason)
{
    ge::AscendString soc("unavailable");
    (void)context.GetOptionValue("ge.socVersion", soc);
    const std::string message =
        "GE graph compilation rejected: socVersion=" + std::string(soc.GetString()) + "; " + reason;
    context.SetErrorMessage(ge::AscendString(message.c_str()));
    OP_LOGE_WITHOUT_REPORT(name, "%s", message.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1009", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{name, message.c_str()}));
    return ge::GRAPH_FAILED;
}

static ge::Status ReportBarrierGraphArgument(const char* name, ge::CustomPassContext& context, const char* argument,
                                             const std::string& reason)
{
    context.SetErrorMessage(ge::AscendString(reason.c_str()));
    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(name, argument, reason.c_str());
    return ge::GRAPH_FAILED;
}

static bool ParseBarrierArch(const std::string& value, uint32_t& arch)
{
    if (value.empty()) {
        return false;
    }
    uint64_t parsed = 0U;
    for (const char digit : value) {
        if (digit < '0' || digit > '9') {
            return false;
        }
        parsed = parsed * 10U + static_cast<uint64_t>(digit - '0');
        if (parsed > 0xFFFFFFFFULL) {
            return false;
        }
    }
    arch = static_cast<uint32_t>(parsed);
    return arch != 0U;
}

static bool GetBarrierGraphArch(const char* name, const ge::CustomPassContext& context, uint32_t& arch)
{
    ge::AscendString soc;
    fe::PlatFormInfos platform;
    fe::OptionalInfos optional;
    auto& manager = fe::PlatformInfoManager::GeInstance();
    const bool hasTarget = context.GetOptionValue("ge.socVersion", soc) == ge::GRAPH_SUCCESS &&
                           soc.GetString() != nullptr && soc.GetLength() != 0U;
    const auto status = hasTarget ? manager.GetPlatformInfos(soc.GetString(), platform, optional) :
                                    manager.GetPlatformInfoWithOutSocVersion(platform, optional);
    std::string value;
    if (status != 0U || !platform.GetPlatformResWithLock("version", "NpuArch", value) ||
        !ParseBarrierArch(value, arch)) {
        OP_LOGW(name, "Target NpuArch is unavailable; defer barrier graph support validation to GE execution");
        return false;
    }
    return true;
}

static int32_t QueryBarrierGraphSupport(const char* group, int64_t worldSize, uint32_t arch, std::string& reason)
{
    constexpr size_t reasonCapacity = 512U;
    reason.clear();
    if (arch != static_cast<uint32_t>(Ops::Base::DAV_3510) && arch != static_cast<uint32_t>(Ops::Base::DAV_9201) &&
        arch != static_cast<uint32_t>(Ops::Base::DAV_9202)) {
        return BARRIER_GRAPH_SUPPORTED;
    }
    auto address = dlsym(RTLD_DEFAULT, "BarrierCheckGraphSupportForArch");
    if (address == nullptr) {
        address = fallback::GetOpApiFuncAddr("BarrierCheckGraphSupportForArch");
    }
    auto query = reinterpret_cast<decltype(&BarrierCheckGraphSupportForArch)>(address);
    if (query == nullptr) {
        reason = "npuArch=" + std::to_string(arch) + ", group=" + group + ", world_size=" + std::to_string(worldSize) +
                 ": BarrierCheckGraphSupportForArch is unavailable; check the matching CANN opapi installation";
        return BARRIER_GRAPH_UNSUPPORTED;
    }
    std::array<char, reasonCapacity> buffer{};
    const auto result = query(group, worldSize, arch, buffer.data(), buffer.size());
    reason = buffer.data();
    if (result != BARRIER_GRAPH_SUPPORTED && result != BARRIER_GRAPH_UNSUPPORTED && result != BARRIER_GRAPH_DEFERRED) {
        reason = "BarrierCheckGraphSupportForArch returned invalid status=" + std::to_string(result);
        return BARRIER_GRAPH_UNSUPPORTED;
    }
    return result;
}

static ge::Status SetBarrierGraphMode(ge::GNode& node, ge::CustomPassContext& context, const char* name,
                                      int32_t support)
{
    if (support == BARRIER_GRAPH_DEFERRED) {
        OP_LOGD(name, "Barrier graph support validation is deferred to GE fallback execution");
        bool forceUnknownShape = true;
        if (node.SetAttr("_force_unknown_shape", forceUnknownShape) != ge::GRAPH_SUCCESS) {
            return ReportBarrierGraphFailure(name, context, "Failed to select unknown-shape fallback");
        }
    }
    bool native = support == BARRIER_GRAPH_SUPPORTED;
    if (node.SetAttr("_barrier_native_graph", native) != ge::GRAPH_SUCCESS) {
        return ReportBarrierGraphFailure(name, context, "Failed to set barrier graph mode");
    }
    return ge::GRAPH_SUCCESS;
}

static ge::Status CheckBarrierGraphNode(ge::GNode& node, ge::CustomPassContext& context)
{
    ge::AscendString name("DistributeBarrier");
    ge::AscendString group;
    int64_t worldSize = 0;
    node.GetName(name);
    if (node.GetAttr("group", group) != ge::GRAPH_SUCCESS ||
        node.GetAttr("world_size", worldSize) != ge::GRAPH_SUCCESS || group.GetString() == nullptr) {
        return ReportBarrierGraphArgument(name.GetString(), context, "group or world_size",
                                          "Required group or world_size attribute is absent");
    }
    const size_t length = strnlen(group.GetString(), COMM_NAME_MAX_LENGTH);
    if (length == 0U || length >= COMM_NAME_MAX_LENGTH) {
        return ReportBarrierGraphArgument(name.GetString(), context, "group",
                                          "Invalid group length=" + std::to_string(length) + "; expected [1, " +
                                              std::to_string(COMM_NAME_MAX_LENGTH - 1U) + "]");
    }
    uint32_t arch = 0;
    std::string reason;
    const auto support = GetBarrierGraphArch(name.GetString(), context, arch) ?
                             QueryBarrierGraphSupport(group.GetString(), worldSize, arch, reason) :
                             BARRIER_GRAPH_DEFERRED;
    if (support == BARRIER_GRAPH_UNSUPPORTED) {
        return ReportBarrierGraphFailure(name.GetString(), context, reason);
    }
    return SetBarrierGraphMode(node, context, name.GetString(), support);
}

static ge::Status CheckDistributeBarrierGraph(ge::GraphPtr& graph, ge::CustomPassContext& context)
{
    for (auto& node : graph->GetAllNodes()) {
        ge::AscendString type;
        if (node.GetType(type) != ge::GRAPH_SUCCESS || type != "DistributeBarrier") {
            continue;
        }
        if (CheckBarrierGraphNode(node, context) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

REGISTER_CUSTOM_PASS("DistributeBarrierGraphCheck")
    .CustomPassFn(CheckDistributeBarrierGraph)
    .Stage(ge::CustomPassStage::kBeforeInferShape);

struct BarrierFallbackParams : fallback::OpApiParams {
    ~BarrierFallbackParams()
    {
        for (auto& value : converted_params) {
            if (value.deleter != nullptr) {
                value.deleter(value.pointer);
            }
        }
    }
};

static ge::Status ReportBarrierFallbackFailure(const char* name, const std::string& reason)
{
    OP_LOGE_WITHOUT_REPORT(name, "%s", reason.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1009", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{name, reason.c_str()}));
    return ge::GRAPH_FAILED;
}

static ge::Status PrepareBarrierAclnn(gert::OpExecutePrepareContext* context, const gert::Tensor* xRef,
                                      const gert::Tensor* timeOut, const gert::Tensor* elasticInfo, const char* group,
                                      int64_t worldSize)
{
    auto reset = reinterpret_cast<fallback::ResetCacheThreadLocal>(fallback::GetOpApiFuncAddr("ResetCacheThreadLocal"));
    auto workspace = fallback::GetOpApiFuncAddr("aclnnDistributeBarrierV2GetWorkspaceSize");
    auto launch = reinterpret_cast<fallback::OpApiFunc>(fallback::GetOpApiFuncAddr("aclnnDistributeBarrierV2"));
    if (reset == nullptr || workspace == nullptr || launch == nullptr) {
        return ReportBarrierFallbackFailure(context->GetNodeName(), "Required barrier ACLNN symbols are unavailable");
    }
    std::unique_ptr<BarrierFallbackParams> params(new (std::nothrow) BarrierFallbackParams());
    if (params == nullptr) {
        return ReportBarrierFallbackFailure(context->GetNodeName(), "Failed to allocate barrier fallback parameters");
    }
    reset();
    params->op_api_func = launch;
    uint64_t bytes = 0;
    auto* bytesAddr = &bytes;
    auto** executorAddr = &params->executor;
    auto converted = fallback::ConvertTypes(xRef, timeOut, elasticInfo, group, worldSize, bytesAddr, executorAddr);
    fallback::CollectConvertedTypes(converted, params->converted_params);
    auto prepare = fallback::ConvertToOpApiFunc(converted, workspace);
    const auto status = fallback::call(prepare, converted);
    if (status != 0) {
        return ReportBarrierFallbackFailure(context->GetNodeName(),
                                            "Barrier ACLNN prepare failed, status=" + std::to_string(status));
    }
    if (context->SetWorkspaceSizes({bytes}) != ge::GRAPH_SUCCESS) {
        return ReportBarrierFallbackFailure(context->GetNodeName(), "Failed to set barrier workspace size");
    }
    auto deleter = [](void* value) {
        delete static_cast<BarrierFallbackParams*>(static_cast<fallback::OpApiParams*>(value));
    };
    if (context->SetOpApiParams(static_cast<fallback::OpApiParams*>(params.get()), deleter) != ge::GRAPH_SUCCESS) {
        return ReportBarrierFallbackFailure(context->GetNodeName(), "Failed to set barrier fallback parameters");
    }
    (void)params.release();
    return ge::GRAPH_SUCCESS;
}

ge::Status DistributeBarrierPrepareFunc(gert::OpExecutePrepareContext* context)
{
    constexpr size_t npuArchCapacity = 32U;
    if (context == nullptr) {
        return ReportBarrierFallbackFailure("DistributeBarrier", "Fallback prepare context is null");
    }
    const auto* attrs = context->GetAttrs();
    const auto* xRef = context->GetInputTensor(X_REF_INDEX);
    const auto* group = attrs == nullptr ? nullptr : attrs->GetStr(GROUP_INDEX);
    const auto* worldSize = attrs == nullptr ? nullptr : attrs->GetInt(WORLD_SIZE_INDEX);
    if (xRef == nullptr || group == nullptr || worldSize == nullptr) {
        return ReportBarrierFallbackFailure(context->GetNodeName(), "Required barrier input or attribute is absent");
    }
    std::array<char, npuArchCapacity> value{};
    uint32_t arch = 0;
    if (rtGetSocSpec("version", "NpuArch", value.data(), value.size()) != RT_ERROR_NONE ||
        !ParseBarrierArch(value.data(), arch)) {
        return ReportBarrierFallbackFailure(context->GetNodeName(), "Runtime NpuArch is unavailable");
    }
    std::string reason;
    if (QueryBarrierGraphSupport(group, *worldSize, arch, reason) != BARRIER_GRAPH_SUPPORTED) {
        return ReportBarrierFallbackFailure(context->GetNodeName(), "GE fallback execution rejected: " + reason);
    }
    return PrepareBarrierAclnn(context, xRef, context->GetOptionalInputTensor(TIME_OUT_INDEX),
                               context->GetOptionalInputTensor(ELASTIC_INFO_INDEX), group, *worldSize);
}

ge::Status DistributeBarrierLaunchFunc(gert::OpExecuteLaunchContext* context)
{
    if (context == nullptr) {
        return ReportBarrierFallbackFailure("DistributeBarrier", "Fallback launch context is null");
    }
    auto* params = static_cast<fallback::OpApiParams*>(context->GetOpApiParams());
    const auto* sizes = context->GetWorkspaceSizes();
    if (params == nullptr || sizes == nullptr || sizes->GetSize() == 0U || params->op_api_func == nullptr) {
        return ReportBarrierFallbackFailure(context->GetNodeName(), "Barrier fallback parameters are unavailable");
    }
    void* workspace = nullptr;
    const auto bytes = sizes->GetData()[0];
    if (bytes != 0U) {
        const auto* addresses = context->GetWorkspaceAddrs();
        if (addresses == nullptr || addresses->GetData()[0] == nullptr ||
            addresses->GetData()[0]->GetAddr() == nullptr) {
            return ReportBarrierFallbackFailure(context->GetNodeName(), "Barrier workspace address is unavailable");
        }
        workspace = addresses->GetData()[0]->GetAddr();
    }
    const auto status = params->op_api_func(workspace, bytes, params->executor, context->GetStream());
    return status == 0 ? ge::GRAPH_SUCCESS :
                         ReportBarrierFallbackFailure(context->GetNodeName(),
                                                      "Barrier ACLNN launch failed, status=" + std::to_string(status));
}

ge::Status DistributeBarrierCalcParamFunc(gert::ExeResGenerationContext* context)
{
    const ge::AscendString name = "aicpu kfc server";
    const ge::AscendString reuseKey = "kfc_stream";
    return Mc2GenTaskOpsUtils::CommonKFCMc2CalcParamFunc(context, name, reuseKey);
}

ge::Status DistributeBarrierGenTaskFunc(const gert::ExeResGenerationContext* context,
                                        std::vector<std::vector<uint8_t>>& tasks)
{
    return Mc2MoeGenTaskOpsUtils::Mc2MoeGenTaskCallbackV2(context, tasks);
}

IMPL_OP(DistributeBarrier)
    .CalcOpParam(DistributeBarrierCalcParamFunc)
    .GenerateTask(DistributeBarrierGenTaskFunc)
    .Op2StageExecuteFuncs(DistributeBarrierPrepareFunc, DistributeBarrierLaunchFunc);
} // namespace ops
