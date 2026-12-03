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
#include "fallback/fallback.h"
#include "common/utils/mc2_gen_task_common_inc.h"
#include "hccl/hccl_types.h"
#include "register/register_custom_pass.h"
#include "../op_api/distribute_barrier_base.h"
#include "op_host/util/op_const_def.h"

namespace ops {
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
        parsed = parsed * 10U + (static_cast<uint64_t>(digit) - static_cast<uint64_t>('0'));
        if (parsed > 0xFFFFFFFFULL) {
            return false;
        }
    }
    arch = static_cast<uint32_t>(parsed);
    return arch != 0U;
}

static bool GetBarrierGraphArch(const ge::CustomPassContext& context, uint32_t& arch)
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
    return status == 0U && platform.GetPlatformResWithLock("version", "NpuArch", value) &&
           ParseBarrierArch(value, arch);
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
    if (result != BARRIER_GRAPH_SUPPORTED && result != BARRIER_GRAPH_UNSUPPORTED) {
        reason = "BarrierCheckGraphSupportForArch returned invalid status=" + std::to_string(result);
        return BARRIER_GRAPH_UNSUPPORTED;
    }
    return result;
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
    if (!GetBarrierGraphArch(context, arch)) {
        return ReportBarrierGraphFailure(
            name.GetString(), context,
            "Target NpuArch is unavailable; set ge.socVersion or compilation platform metadata");
    }
    std::string reason;
    if (QueryBarrierGraphSupport(group.GetString(), worldSize, arch, reason) != BARRIER_GRAPH_SUPPORTED) {
        return ReportBarrierGraphFailure(name.GetString(), context, reason);
    }
    return ge::GRAPH_SUCCESS;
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

IMPL_OP(DistributeBarrier).CalcOpParam(DistributeBarrierCalcParamFunc).GenerateTask(DistributeBarrierGenTaskFunc);
} // namespace ops
