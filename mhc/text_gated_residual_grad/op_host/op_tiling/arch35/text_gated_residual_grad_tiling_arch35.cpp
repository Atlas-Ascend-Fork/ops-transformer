/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstdint>
#include "tiling/tiling_api.h"
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>
#include "register/op_def_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_base.h"
#include "platform/platform_info.h"
#include "log/log.h"
#include "../text_gated_residual_grad_tiling.h"
#include "../../../op_kernel/arch35/text_gated_residual_grad_tiling_data_arch35.h"
#include "../../../op_kernel/arch35/text_gated_residual_grad_tiling_key_arch35.h"
#include "../../../op_kernel/arch35/text_gated_residual_grad_pipeline_arch35.h"

namespace optiling {
namespace {
namespace hcgrad = TextGatedResidualGrad;
constexpr size_t INPUT_RANK = 3;
constexpr size_t MATRIX_RANK = 2;
constexpr size_t BATCH_DIM = 0;
constexpr size_t SEQUENCE_DIM = 1;
constexpr size_t FEATURE_DIM = 2;
constexpr size_t MATRIX_ROW_DIM = 0;
constexpr size_t MATRIX_COLUMN_DIM = 1;
constexpr int64_t FLOAT_BYTES = sizeof(float);
constexpr uint32_t BATCH_SCHEDULE_MODE = 1U;
constexpr size_t WORKSPACE_COUNT = 1;
constexpr size_t USER_WORKSPACE_INDEX = 0;
constexpr uint32_t TILING_TEMPLATE_PRIORITY = 0;

constexpr int64_t SINGLE_TASK_COUNT = 1;
constexpr int64_t CHUNK_PIPELINE_MIN_TASKS = 2;
constexpr size_t IDX_GRAD_MIXED = 0;
constexpr size_t IDX_X = 1;
constexpr size_t IDX_W_DOWN = 2;
constexpr size_t IDX_W_UP = 3;
constexpr size_t IDX_INV_RMS = 4;
constexpr size_t IDX_DOWN_PRE = 5;
constexpr size_t IDX_UP = 6;
constexpr size_t IDX_GRAD_INJECT = 7;
constexpr size_t IDX_W_GATE = 8;
constexpr size_t IDX_GAMMA = 9;
constexpr size_t IDX_INJECT = 10;
constexpr size_t IDX_ATTR_CHANNELS = 0;
static_assert(IDX_X == HC_GRAD_TPL_INPUT_X, "Template dtype binding must use the registered x input.");
constexpr size_t OUT_DW_GATE = 3;
constexpr size_t OUT_DGAMMA = 4;

// Shared tiling for A5 (DAV_3510) and A2/A3 (DAV_2201), with platform-specific Cube tiles, UB budgets and transpose
// scratch.
const std::vector<int32_t> supportedNpuArch = {HC_GRAD_ARCH_A2, HC_GRAD_ARCH_A5};

ge::graphStatus CheckInputShape(gert::TilingContext* context, size_t irIndex, std::initializer_list<int64_t> dims,
                                const char* name, bool optional = false)
{
    auto shape = optional ? context->GetOptionalInputShape(irIndex) : context->GetRequiredInputShape(irIndex);
    if (shape == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context), name);
        return ge::GRAPH_FAILED;
    }
    const auto& storage = shape->GetStorageShape();
    if (storage.GetDimNum() != dims.size()) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(Ops::Base::GetOpInfo(context), name, std::to_string(storage.GetDimNum()),
                                     std::to_string(dims.size()));
        return ge::GRAPH_FAILED;
    }
    size_t i = 0;
    for (int64_t expect : dims) {
        if (storage.GetDim(i) != expect) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(Ops::Base::GetOpInfo(context), name, Ops::Base::ToString(storage),
                                                  "dim[" + std::to_string(i) + "] must be " + std::to_string(expect));
            return ge::GRAPH_FAILED;
        }
        ++i;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckInputDtype(gert::TilingContext* context, size_t irIndex, ge::DataType expect, const char* name,
                                bool optional = false)
{
    auto desc = optional ? context->GetOptionalInputDesc(irIndex) : context->GetRequiredInputDesc(irIndex);
    if (desc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context), name);
        return ge::GRAPH_FAILED;
    }
    if (desc->GetDataType() != expect) {
        OP_LOGE_FOR_INVALID_DTYPE(Ops::Base::GetOpInfo(context), name, Ops::Base::ToString(desc->GetDataType()),
                                  Ops::Base::ToString(expect));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

const gert::StorageShape* GetOutputShapeByIrIndex(gert::TilingContext* context, size_t irIndex)
{
    const auto* instance = context->GetIrOutputInstanceInfo(irIndex);
    if (instance == nullptr || instance->GetInstanceNum() == 0) {
        return nullptr;
    }
    return context->GetOutputShape(instance->GetInstanceStart());
}
} // namespace

class TextGatedResidualGradTiling : public Ops::Transformer::OpTiling::TilingBaseClass {
public:
    explicit TextGatedResidualGradTiling(gert::TilingContext* context)
        : Ops::Transformer::OpTiling::TilingBaseClass(context)
    {
        Reset();
    }
    ~TextGatedResidualGradTiling() override = default;

    void Reset(gert::TilingContext* context) override
    {
        TilingBaseClass::Reset(context);
        Reset();
    }

protected:
    bool IsCapable() override
    {
        return true;
    }

    ge::graphStatus GetPlatformInfo() override
    {
        auto platformInfo = context_->GetPlatformInfo();
        OP_CHECK_IF(platformInfo == nullptr, OP_LOGE_WITHOUT_REPORT(context_, "Tiling platform info is missing."),
                    return ge::GRAPH_FAILED);
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        aicNum_ = static_cast<int64_t>(ascendcPlatform.GetCoreNumAic());
        aivNum_ = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
        npuArch_ = static_cast<int64_t>(ascendcPlatform.GetCurNpuArch());
        // Match token scheduling to each backend's C1a output tile.
        // A2/A3 use 128x256 FP32 tiles, fitting their 128 KiB L0C.
        cubeTileM_ = (npuArch_ == HC_GRAD_ARCH_A2) ? hcgrad::HC_GRAD_PROJECTION_TILE_M : hcgrad::HC_GRAD_CUBE_TILE_M_A5;
        cubeTileN_ = (npuArch_ == HC_GRAD_ARCH_A2) ? hcgrad::HC_GRAD_PROJECTION_TILE_N : hcgrad::HC_GRAD_C1A_TILE_N;
        OP_CHECK_IF(aicNum_ <= 0 || aivNum_ <= 0 || aivNum_ > TextGatedResidualGrad::HC_GRAD_MAX_AIV,
                    OP_LOGE_WITHOUT_REPORT(context_,
                                           "Unsupported core counts for arch=%ld: AIC=%ld, AIV=%ld, "
                                           "expected positive counts and at most %ld AIV cores.",
                                           npuArch_, aicNum_, aivNum_, static_cast<int64_t>(hcgrad::HC_GRAD_MAX_AIV)),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus GetShapeAttrsInfo() override
    {
        // Shape planning runs before the framework's platform hook; budgets need the SoC first.
        if (GetPlatformInfo() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        int64_t b = 0;
        int64_t s = 0;
        ge::DataType xDtype = ge::DT_UNDEFINED;
        if (ReadInputDimensions(b, s) != ge::GRAPH_SUCCESS || ReadProjectionDimension() != ge::GRAPH_SUCCESS ||
            CheckChannelCoreCount() != ge::GRAPH_SUCCESS || ConfigureVectorBuffers() != ge::GRAPH_SUCCESS ||
            CheckRequiredShapes(b, s) != ge::GRAPH_SUCCESS || CheckRequiredDtypes(xDtype) != ge::GRAPH_SUCCESS ||
            ConfigureTokenTasks() != ge::GRAPH_SUCCESS || CheckGamma() != ge::GRAPH_SUCCESS ||
            CheckGate(b, s, xDtype) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        return ConfigureSchedule();
    }

    ge::graphStatus DoOpTiling() override
    {
        auto* tilingData = context_->GetTilingData<TextGatedResidualGradTilingDataArch35>();
        OP_CHECK_IF(tilingData == nullptr, OP_LOGE_WITHOUT_REPORT(context_, "Tiling data buffer is unavailable."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(splitkFactor_ <= 0,
                    OP_LOGE_WITHOUT_REPORT(context_, "Invalid split-K factor %ld for tokens=%ld and taskRows=%ld.",
                                           splitkFactor_, n_, taskRows_),
                    return ge::GRAPH_FAILED);
        tilingData->taskRows = taskRows_;
        tilingData->fullBatchRows = UseChunkedFullBatch() ? ChunkRows() : 0;
        tilingData->recomputeDirect = RecomputeDirectInV6() ? 1 : 0;
        // V6 combines DX with the direct path before both RMS backprop and dgamma.
        tilingData->lowpDx = 0;
        tilingData->directWeightOutput = npuArch_ == HC_GRAD_ARCH_A2 && taskCount_ == SINGLE_TASK_COUNT;
        tilingData->n = n_;
        tilingData->c = c_;
        tilingData->h = h_;
        tilingData->r = r_;
        tilingData->d = d_;
        tilingData->taskCount = taskCount_;
        tilingData->workspaceSlots = workspaceSlots_;
        tilingData->splitkFactor = splitkFactor_;
        tilingData->hasGamma = hasGamma_;
        tilingData->hasGate = hasGate_;
        tilingData->aicNum = aicNum_;
        tilingData->aivNum = aivNum_;
        tilingData->scheduleBeatCount = scheduleBeatCount_;
        const uint64_t operandsEnd = WorkspaceLayout().totalBytes;
        tilingData->weightPackOffset = UseA2PackedOperands() ? operandsEnd : 0U;
        tilingData->workspaceSize = UserWorkspaceBytes(operandsEnd);
        tilingData->xnPanelRows = XnPanelRows();
        tilingData->vectorUbBytes = ubBytes_;
        tilingData->pipeStages = pipeStages_;
        tilingData->vectorRowBlock = rowBlock_;
        tilingData->panelG56 = npuArch_ == HC_GRAD_ARCH_A5 && UseChunkedFullBatch() &&
                               n_ >= hcgrad::HC_GRAD_CHUNK_ROWS && aicNum_ == hcgrad::HC_GRAD_A5_TUNED_AIC_COUNT &&
                               aivNum_ == hcgrad::HC_GRAD_A5_TUNED_AIV_COUNT;
        tilingData->preparedG56 = tilingData->panelG56 && n_ % hcgrad::HC_GRAD_VECTOR_ALIGN == 0 &&
                                  rowBlock_ == hcgrad::HC_GRAD_V6_ROW_BLOCK &&
                                  pipeStages_ == hcgrad::HC_GRAD_PIPE_MAX_STAGES;
        tilingData->c1aToUb = tilingData->preparedG56 && ubBytes_ >= hcgrad::HC_GRAD_C1A_UB_LIMIT;
        tilingData->scheduleMode = UseChunkedFullBatch() ? hcgrad::HC_GRAD_FULL_BATCH_SCHEDULE : 1U;
        return ge::GRAPH_SUCCESS;
    }

    // GEMM tiles are CATLASS policies compiled into the device binary.
    ge::graphStatus DoLibApiTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus GetWorkspaceSize() override
    {
        auto platformInfo = context_->GetPlatformInfo();
        OP_CHECK_IF(platformInfo == nullptr,
                    OP_LOGE_WITHOUT_REPORT(context_, "Platform info is missing for workspace."),
                    return ge::GRAPH_FAILED);
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        userWorkspaceSize_ = UserWorkspaceBytes(WorkspaceLayout().totalBytes);
        workspaceSize_ = userWorkspaceSize_ + ascendcPlatform.GetLibApiWorkSpaceSize();
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus PostTiling() override
    {
        context_->SetBlockDim(static_cast<uint32_t>(aicNum_));
        // All platforms synchronize all cores. Batch scheduling avoids mutual core waits across concurrent streams.
        context_->SetScheduleMode(BATCH_SCHEDULE_MODE);
        size_t* ws = context_->GetWorkspaceSizes(WORKSPACE_COUNT);
        OP_CHECK_IF(
            ws == nullptr,
            OP_LOGE_WITHOUT_REPORT(context_, "Workspace size storage is unavailable for %zu entries.", WORKSPACE_COUNT),
            return ge::GRAPH_FAILED);
        ws[USER_WORKSPACE_INDEX] = workspaceSize_;
        return ge::GRAPH_SUCCESS;
    }

    uint64_t GetTilingKey() const override
    {
        const uint32_t dtypeKey = isBf16_ ? static_cast<uint32_t>(ge::DT_BF16) : static_cast<uint32_t>(ge::DT_FLOAT16);
        return GET_TPL_TILING_KEY(dtypeKey, static_cast<uint32_t>(hasGamma_));
    }

    void Reset()
    {
        n_ = 0;
        c_ = 0;
        h_ = 0;
        r_ = 0;
        d_ = 0;
        taskRows_ = hcgrad::HC_GRAD_TASK_ROWS;
        taskCount_ = 0;
        workspaceSlots_ = 0;
        splitkFactor_ = 0;
        hasGamma_ = 0;
        hasGate_ = 0;
        aicNum_ = 0;
        aivNum_ = 0;
        npuArch_ = 0;
        cubeTileM_ = hcgrad::HC_GRAD_CUBE_TILE_M_A5;
        cubeTileN_ = hcgrad::HC_GRAD_C1A_TILE_N;
        scheduleBeatCount_ = 0;
        isBf16_ = true;
        workspaceSize_ = 0;
        userWorkspaceSize_ = 0;
    }

private:
    ge::graphStatus ReadInputDimensions(int64_t& b, int64_t& s)
    {
        auto attrs = context_->GetAttrs();
        const auto* channelsPtr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(IDX_ATTR_CHANNELS);
        OP_CHECK_IF(channelsPtr == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Ops::Base::GetOpInfo(context_), "channels",
                                                             "the required integer attribute is missing"),
                    return ge::GRAPH_FAILED);
        c_ = *channelsPtr;

        auto xShape = context_->GetRequiredInputShape(IDX_X);
        OP_CHECK_IF(xShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context_), "x"),
                    return ge::GRAPH_FAILED);
        const auto& xStorage = xShape->GetStorageShape();
        OP_CHECK_IF(xStorage.GetDimNum() != INPUT_RANK,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(Ops::Base::GetOpInfo(context_), "x",
                                                 std::to_string(xStorage.GetDimNum()), std::to_string(INPUT_RANK)),
                    return ge::GRAPH_FAILED);
        b = xStorage.GetDim(BATCH_DIM);
        s = xStorage.GetDim(SEQUENCE_DIM);
        d_ = xStorage.GetDim(FEATURE_DIM);
        OP_CHECK_IF(
            b < 0 || s < 0 || (s > 0 && b > std::numeric_limits<int64_t>::max() / s),
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(Ops::Base::GetOpInfo(context_), "x", Ops::Base::ToString(xStorage),
                                                  "B and S must be non-negative and B*S must fit in int64"),
            return ge::GRAPH_FAILED);
        n_ = b * s;
        OP_CHECK_IF(c_ <= 0 || c_ > hcgrad::HC_GRAD_MAX_CHANNELS,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        Ops::Base::GetOpInfo(context_), "channels", std::to_string(c_),
                        "must be in [1, " + std::to_string(hcgrad::HC_GRAD_MAX_CHANNELS) + "]"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(d_ <= 0 || d_ % c_ != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        Ops::Base::GetOpInfo(context_), "x", Ops::Base::ToString(xStorage),
                        "the last dimension must be positive and divisible by channels=" + std::to_string(c_)),
                    return ge::GRAPH_FAILED);
        h_ = d_ / c_;
        OP_CHECK_IF(
            d_ > std::numeric_limits<uint32_t>::max() || h_ > std::numeric_limits<uint32_t>::max(),
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(Ops::Base::GetOpInfo(context_), "x", Ops::Base::ToString(xStorage),
                                                  "D and H must fit in the kernel 32-bit shape range"),
            return ge::GRAPH_FAILED);
        // Each channel transfers H 16-bit elements, so H*2 must be a multiple of 32 bytes.
        // Misaligned DataCopyPad block lengths cause AIVEC traps, observed for H=1688/1692.
        OP_CHECK_IF(h_ % hcgrad::HC_GRAD_VECTOR_ALIGN != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        Ops::Base::GetOpInfo(context_), "x", Ops::Base::ToString(xStorage),
                        "the last dimension divided by channels=" + std::to_string(c_) +
                            " gives H=" + std::to_string(h_) + ", which must be a multiple of 16"),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus ReadProjectionDimension()
    {
        auto wDownShape = context_->GetRequiredInputShape(IDX_W_DOWN);
        OP_CHECK_IF(wDownShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context_), "w_down"),
                    return ge::GRAPH_FAILED);
        const auto& wDownStorage = wDownShape->GetStorageShape();
        OP_CHECK_IF(wDownStorage.GetDimNum() != MATRIX_RANK || wDownStorage.GetDim(MATRIX_COLUMN_DIM) != d_,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        Ops::Base::GetOpInfo(context_), "w_down", Ops::Base::ToString(wDownStorage),
                        "must have two dimensions [R, C*H] with C*H=" + std::to_string(d_)),
                    return ge::GRAPH_FAILED);
        r_ = wDownStorage.GetDim(MATRIX_ROW_DIM);
        OP_CHECK_IF(r_ <= 0 || r_ > hcgrad::HC_GRAD_MAX_PROJECTION,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        Ops::Base::GetOpInfo(context_), "w_down", Ops::Base::ToString(wDownStorage),
                        "the first dimension R must be in [1, " + std::to_string(hcgrad::HC_GRAD_MAX_PROJECTION) + "]"),
                    return ge::GRAPH_FAILED);
        // Cube uses R as dwDown's M dimension and R+C as dx's K dimension, with 16-element tail alignment.
        // Misaligned R causes MTE alignment errors on A2/A3 and incorrect dwDown/dgamma/dx on A5.
        // Observed failures at R=248/250/252/260 require rejecting this configuration on both architectures.
        OP_CHECK_IF(r_ % hcgrad::HC_GRAD_GATE_ALIGN != 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(Ops::Base::GetOpInfo(context_), "w_down",
                                                          Ops::Base::ToString(wDownStorage),
                                                          "the first dimension R must be a multiple of 16"),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus CheckChannelCoreCount()
    {
        // Each AIV handles one channel and retains H gamma/dgamma/Kahan elements.
        // Reject C greater than the AIV count: multiple channels per core cannot share this resident layout.
        {
            int64_t aivNum = aivNum_;
            if (aivNum <= 0) {
                auto platformInfo = context_->GetPlatformInfo();
                OP_CHECK_IF(platformInfo == nullptr,
                            OP_LOGE_WITHOUT_REPORT(context_, "Platform info is missing for the AIV channel check."),
                            return ge::GRAPH_FAILED);
                platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
                aivNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
            }
            OP_CHECK_IF(c_ > aivNum,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            Ops::Base::GetOpInfo(context_), "channels", std::to_string(c_),
                            "must not exceed the available " + std::to_string(aivNum) + " AIV cores"),
                        return ge::GRAPH_FAILED);
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus ConfigureVectorBuffers()
    {
        uint64_t ubSizeDetected = 0;
        {
            auto platformInfo = context_->GetPlatformInfo();
            OP_CHECK_IF(platformInfo == nullptr,
                        OP_LOGE_WITHOUT_REPORT(context_, "Platform info is missing for the vector UB budget."),
                        return ge::GRAPH_FAILED);
            platform_ascendc::PlatformAscendC probePlatform(platformInfo);
            probePlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizeDetected);
        }
        const uint64_t vectorCapacity =
            (npuArch_ == HC_GRAD_ARCH_A2) ? hcgrad::HC_GRAD_VECTOR_UB_A2 : hcgrad::HC_GRAD_VECTOR_UB_FALLBACK;
        // CATLASS owns a fixed-size UB resource even if the platform reports more memory.
        const int64_t kUbBytes = ubSizeDetected > 0 ? std::min(ubSizeDetected, vectorCapacity) : vectorCapacity;
        ubBytes_ = kUbBytes;
        // pipeStages=0 selects serial blocks. V1/V6 buffer budgets depend on this setting.
        pipeStages_ = hcgrad::HC_GRAD_PIPE_MAX_STAGES;
        int64_t rowBlock = 1;
        if (h_ > 0) {
            while (rowBlock < hcgrad::HC_GRAD_MAX_ROW_BLOCK && PoolBytes(rowBlock + 1) + InvBytes(rowBlock + 1) +
                                                                       hcgrad::HC_GRAD_GAMMA_RESIDENT_BYTES * h_ +
                                                                       FixedBytes(rowBlock + 1) <=
                                                                   kUbBytes) {
                ++rowBlock;
            }
        }
        rowBlock_ = rowBlock;
        const int64_t fullPool = PoolBytes(rowBlock);
        const int64_t fullBytes =
            fullPool + InvBytes(rowBlock) + hcgrad::HC_GRAD_GAMMA_RESIDENT_BYTES * h_ + FixedBytes(rowBlock);
        OP_CHECK_IF(fullBytes > kUbBytes,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        Ops::Base::GetOpInfo(context_), "x, w_down, channels",
                        "H=" + std::to_string(h_) + ", R=" + std::to_string(r_) + ", channels=" + std::to_string(c_) +
                            " require " + std::to_string(fullBytes) + " vector UB bytes; available " +
                            std::to_string(kUbBytes) + " bytes"),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus CheckRequiredShapes(int64_t b, int64_t s)
    {
        OP_CHECK_IF(n_ > std::numeric_limits<uint32_t>::max(),
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Ops::Base::GetOpInfo(context_), "x",
                                                             "B*S=" + std::to_string(n_) +
                                                                 " exceeds the kernel scheduler limit " +
                                                                 std::to_string(std::numeric_limits<uint32_t>::max())),
                    return ge::GRAPH_FAILED);
        if (CheckInputShape(context_, IDX_GRAD_MIXED, {b, s, h_}, "grad_mixed") != ge::GRAPH_SUCCESS ||
            CheckInputShape(context_, IDX_W_UP, {d_, r_}, "w_up") != ge::GRAPH_SUCCESS ||
            CheckInputShape(context_, IDX_INV_RMS, {b, s, c_}, "inv_rms") != ge::GRAPH_SUCCESS ||
            CheckInputShape(context_, IDX_DOWN_PRE, {b, s, r_}, "down_pre_act") != ge::GRAPH_SUCCESS ||
            CheckInputShape(context_, IDX_UP, {b, s, d_}, "up") != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus ConfigureTokenTasks()
    {
        const bool tuned =
            npuArch_ == HC_GRAD_ARCH_A5 && aicNum_ == hcgrad::HC_GRAD_A5_TUNED_AIC_COUNT && IsTunedModel();
        const uint32_t tileM = tuned ? hcgrad::HC_GRAD_C1A_UB_TILE_M : static_cast<uint32_t>(cubeTileM_);
        const uint32_t tileN = tuned ? hcgrad::HC_GRAD_C1A_UB_TILE_N : static_cast<uint32_t>(cubeTileN_);
        const uint32_t targetRows = hcgrad::ChooseHcGradTaskRows(n_, aicNum_, r_, tileM, tileN);
        const uint32_t minimumRows = ((hcgrad::HC_GRAD_TASK_ROWS + tileM - 1U) / tileM) * tileM;
        taskRows_ = std::max(targetRows, minimumRows);
        if (n_ > 0 && n_ < taskRows_) {
            taskRows_ = hcgrad::HcGradAlign16(static_cast<uint32_t>(n_));
        }
        taskCount_ = (n_ + taskRows_ - 1) / taskRows_;
        workspaceSlots_ = std::min<int64_t>(taskCount_, hcgrad::HC_GRAD_RING_SLOTS);
        splitkFactor_ = 1;
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus CheckRequiredDtypes(ge::DataType& xDtype)
    {
        auto xDesc = context_->GetRequiredInputDesc(IDX_X);
        OP_CHECK_IF(xDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context_), "x"),
                    return ge::GRAPH_FAILED);
        xDtype = xDesc->GetDataType();
        OP_CHECK_IF(
            xDtype != ge::DataType::DT_BF16 && xDtype != ge::DataType::DT_FLOAT16,
            OP_LOGE_FOR_INVALID_DTYPE(Ops::Base::GetOpInfo(context_), "x", Ops::Base::ToString(xDtype), "BF16 or FP16"),
            return ge::GRAPH_FAILED);
        isBf16_ = xDtype == ge::DataType::DT_BF16;
        if (CheckInputDtype(context_, IDX_GRAD_MIXED, xDtype, "grad_mixed") != ge::GRAPH_SUCCESS ||
            CheckInputDtype(context_, IDX_W_DOWN, xDtype, "w_down") != ge::GRAPH_SUCCESS ||
            CheckInputDtype(context_, IDX_W_UP, xDtype, "w_up") != ge::GRAPH_SUCCESS ||
            CheckInputDtype(context_, IDX_DOWN_PRE, xDtype, "down_pre_act") != ge::GRAPH_SUCCESS ||
            CheckInputDtype(context_, IDX_UP, xDtype, "up") != ge::GRAPH_SUCCESS ||
            CheckInputDtype(context_, IDX_INV_RMS, ge::DataType::DT_FLOAT, "inv_rms") != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus CheckGamma()
    {
        auto gammaTensor = context_->GetOptionalInputTensor(IDX_GAMMA);
        hasGamma_ = gammaTensor != nullptr && gammaTensor->GetShapeSize() > 0 ? 1 : 0;
        OP_CHECK_IF(hasGamma_ != 0 && GetOutputShapeByIrIndex(context_, OUT_DGAMMA) == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Ops::Base::GetOpInfo(context_), "dgamma",
                                                             "the output is required when gamma is provided"),
                    return ge::GRAPH_FAILED);
        if (hasGamma_ != 0 &&
            (CheckInputShape(context_, IDX_GAMMA, {d_}, "gamma", true) != ge::GRAPH_SUCCESS ||
             CheckInputDtype(context_, IDX_GAMMA, ge::DataType::DT_FLOAT, "gamma", true) != ge::GRAPH_SUCCESS)) {
            return ge::GRAPH_FAILED;
        }
        // Kahan compensation has the same size as the dgamma accumulator and remains resident in UB.
        // ConfigureVectorBuffers already budgets 12H bytes for accumulator, compensation and gamma cache; verify the
        // fit.
        if (hasGamma_ != 0) {
            const int64_t kahanBytes =
                PoolBytes(rowBlock_) + hcgrad::HC_GRAD_KAHAN_RESIDENT_BYTES * h_ + FixedBytes(rowBlock_);
            OP_CHECK_IF(kahanBytes > ubBytes_,
                        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                            Ops::Base::GetOpInfo(context_), "gamma",
                            "dgamma with H=" + std::to_string(h_) + ", R=" + std::to_string(r_) + " requires " +
                                std::to_string(kahanBytes) + " vector UB bytes; available " + std::to_string(ubBytes_) +
                                " bytes"),
                        return ge::GRAPH_FAILED);
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus CheckGate(int64_t b, int64_t s, ge::DataType xDtype)
    {
        auto wGateTensor = context_->GetOptionalInputTensor(IDX_W_GATE);
        hasGate_ = wGateTensor != nullptr && wGateTensor->GetShapeSize() > 0 ? 1 : 0;
        OP_CHECK_IF(hasGate_ != 0 && GetOutputShapeByIrIndex(context_, OUT_DW_GATE) == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Ops::Base::GetOpInfo(context_), "dw_gate",
                                                             "the output is required when w_gate is provided"),
                    return ge::GRAPH_FAILED);
        if (hasGate_ != 0 &&
            (CheckInputShape(context_, IDX_W_GATE, {c_, d_}, "w_gate", true) != ge::GRAPH_SUCCESS ||
             CheckInputShape(context_, IDX_GRAD_INJECT, {b, s, c_}, "grad_inject", true) != ge::GRAPH_SUCCESS ||
             CheckInputShape(context_, IDX_INJECT, {b, s, c_}, "inject", true) != ge::GRAPH_SUCCESS ||
             CheckInputDtype(context_, IDX_W_GATE, xDtype, "w_gate", true) != ge::GRAPH_SUCCESS ||
             CheckInputDtype(context_, IDX_GRAD_INJECT, xDtype, "grad_inject", true) != ge::GRAPH_SUCCESS ||
             CheckInputDtype(context_, IDX_INJECT, xDtype, "inject", true) != ge::GRAPH_SUCCESS)) {
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus ConfigureSchedule()
    {
        if (UseChunkedFullBatch()) {
            if (npuArch_ == HC_GRAD_ARCH_A5 && taskCount_ == SINGLE_TASK_COUNT) {
                // Two aligned tasks keep gamma resident during V1 and V6 even when one chunk holds all rows.
                const auto tokensPerTask = (n_ + CHUNK_PIPELINE_MIN_TASKS - 1) / CHUNK_PIPELINE_MIN_TASKS;
                taskRows_ = hcgrad::HcGradAlign16(static_cast<uint32_t>(tokensPerTask));
                taskCount_ = (n_ + taskRows_ - 1) / taskRows_;
                workspaceSlots_ = taskCount_;
            }
            return ge::GRAPH_SUCCESS;
        }
        if (MaterializeDupT()) {
            scheduleBeatCount_ = TextGatedResidualGrad::CountHcGradBeats<true>(
                static_cast<uint32_t>(taskCount_), static_cast<uint32_t>(workspaceSlots_), hasGamma_ != 0);
        } else {
            scheduleBeatCount_ = TextGatedResidualGrad::CountHcGradBeats<false, false>(
                static_cast<uint32_t>(taskCount_), static_cast<uint32_t>(workspaceSlots_), hasGamma_ != 0);
        }
        OP_CHECK_IF(n_ > 0 && scheduleBeatCount_ == 0,
                    OP_LOGE_WITHOUT_REPORT(context_,
                                           "CV dependency scheduler failed to drain for tokens=%ld, "
                                           "taskRows=%ld, tasks=%ld, slots=%ld, hasGate=%ld, hasGamma=%ld.",
                                           n_, taskRows_, taskCount_, workspaceSlots_, hasGate_, hasGamma_),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    // Allocate the pool per row block: V1/V6 process rowBlock rows at a time.
    // With pipeStages=2, each input has two stages and outputs reuse their stage's input slots.
    // V1 and V6 run separately and share the pool; allocate the larger of their layouts:
    //   V1: five block-sized FP32 buffers (three scratch, two direct outputs) and six 16-bit input/output buffers
    //       = 32 * bufCount bytes.
    //   V6: two stages of direct/dx2, x and row-sized scratch; dx reuses the 16-bit x slot
    //       = 24 * bufCount + 16 * H bytes.
    // Serial execution (pipeStages=0) uses six FP32 and three 16-bit buffers = 30 * bufCount bytes.
    // Resident storage is 4H bytes each for dgamma, Kahan compensation and gamma cache.
    // Both platforms read packed directly as ColumnMajor; A2/A3 retain scratch for the transpose fallback.
    // Size scalar storage from the actual rowBlock instead of reserving the 128-row maximum.
    // Use detected UB capacity, with architecture-specific fallbacks: 248 KiB on A5 and 192 KiB on A2/A3.
    int64_t FixedBytes(int64_t rowBlock) const
    {
        const int64_t scalarBytes = hcgrad::HC_GRAD_SCALAR_SLOTS * rowBlock * hcgrad::HC_GRAD_DATA_BLOCK_BYTES;
        // V6 reductions share the UB tail reserved for transpose on A2/A3.
        const int64_t a2ReductionBytes =
            hcgrad::HC_GRAD_SCALAR_SLOTS * rowBlock * hcgrad::HC_GRAD_A2_REDUCTION_SLOT_BYTES;
        const int64_t tailBytes =
            npuArch_ == HC_GRAD_ARCH_A2 ? std::max<int64_t>(hcgrad::HC_GRAD_TRANSPOSE_SCRATCH, a2ReductionBytes) : 0;
        return hcgrad::HC_GRAD_SIGMOID_SCRATCH + scalarBytes + tailBytes;
    }

    int64_t InvBytes(int64_t rows) const
    {
        return ((FLOAT_BYTES * c_ * rows + hcgrad::HC_GRAD_DATA_BLOCK_MASK) / hcgrad::HC_GRAD_DATA_BLOCK_BYTES *
                hcgrad::HC_GRAD_DATA_BLOCK_BYTES) *
               ((pipeStages_ != 0) ? pipeStages_ : 1);
    }

    int64_t PoolBytes(int64_t rowBlock) const
    {
        const int64_t elems = (rowBlock * h_ > r_) ? rowBlock * h_ : r_;
        const int64_t buf =
            (elems + hcgrad::HC_GRAD_VECTOR_ALIGN_MASK) / hcgrad::HC_GRAD_VECTOR_ALIGN * hcgrad::HC_GRAD_VECTOR_ALIGN;
        if (pipeStages_ == 0) {
            return hcgrad::HC_GRAD_SERIAL_POOL_BYTES * buf;
        }
        const int64_t v1 = hcgrad::HC_GRAD_V1_POOL_BYTES * buf;
        int64_t v6 = hcgrad::HC_GRAD_V6_POOL_BYTES * buf + hcgrad::HC_GRAD_V6_ROW_BYTES * h_;
        if ((npuArch_ == HC_GRAD_ARCH_A2 || npuArch_ == HC_GRAD_ARCH_A5) && IsTunedModel()) {
            v6 += hcgrad::HC_GRAD_V6_DIRECT_RECOMP_EXTRA_BYTES * buf;
        }
        return v1 > v6 ? v1 : v6;
    }

    // The transpose fallback materializes dup^T in Vector and requires both workspace and scheduling dependencies.
    bool MaterializeDupT() const
    {
        return npuArch_ == HC_GRAD_ARCH_A2 && TextGatedResidualGrad::HC_GRAD_USE_DUP_T;
    }

    int64_t ChunkRows() const
    {
        return n_ < hcgrad::HC_GRAD_CHUNK_ROWS ? n_ : hcgrad::HC_GRAD_CHUNK_ROWS;
    }

    bool IsTunedModel() const
    {
        return c_ == hcgrad::HC_GRAD_TUNED_CHANNELS && h_ == hcgrad::HC_GRAD_TUNED_HIDDEN_SIZE &&
               r_ == hcgrad::HC_GRAD_TUNED_PROJECTION_SIZE;
    }

    bool RecomputeDirectInV6() const
    {
        return UseChunkedFullBatch() && IsTunedModel() && taskCount_ >= CHUNK_PIPELINE_MIN_TASKS && pipeStages_ != 0;
    }

    bool UseA2PackedOperands() const
    {
        // Streaming V1 slabs requires at least one Vector core per channel.
        return npuArch_ == HC_GRAD_ARCH_A2 && UseChunkedFullBatch() && IsTunedModel() && hasGamma_ && hasGate_ &&
               aivNum_ >= c_ && n_ >= hcgrad::HC_GRAD_TASK_ROWS;
    }

    uint32_t XnPanelRows() const
    {
        // G56 is the sole reader. Keep its K panels contiguous without
        // changing token boundaries or the FP32 accumulation order.
        if (npuArch_ != HC_GRAD_ARCH_A2 || !IsTunedModel() || !hasGate_ || !hasGamma_) {
            return 0U;
        }
        return !UseChunkedFullBatch() && taskCount_ > 1 ? static_cast<uint32_t>(taskRows_) : 0U;
    }

    uint64_t UserWorkspaceBytes(uint64_t operandsEnd) const
    {
        return UseA2PackedOperands() ? hcgrad::BuildHcGradA2WeightNzLayout(operandsEnd, ChunkRows(), c_, r_, d_).end :
                                       operandsEnd;
    }

    bool UseChunkedFullBatch() const
    {
        if (npuArch_ == HC_GRAD_ARCH_A2) {
            return n_ >= taskRows_ && n_ % hcgrad::HC_GRAD_VECTOR_ALIGN == 0 &&
                   r_ % hcgrad::HC_GRAD_VECTOR_ALIGN == 0 && !MaterializeDupT() &&
                   ubBytes_ >= hcgrad::HC_GRAD_CHUNK_MIN_UB_BYTES;
        }
        // A5 uses the same bounded retained-chunk layout, but only for the tuned production shape.
        return npuArch_ == HC_GRAD_ARCH_A5 && IsTunedModel() && hasGate_ != 0 && hasGamma_ != 0 &&
               ((taskCount_ >= CHUNK_PIPELINE_MIN_TASKS && n_ >= taskRows_) ||
                (taskCount_ == SINGLE_TASK_COUNT && n_ >= hcgrad::HC_GRAD_TASK_ROWS / CHUNK_PIPELINE_MIN_TASKS &&
                 n_ % hcgrad::HC_GRAD_VECTOR_ALIGN == 0)) &&
               r_ % hcgrad::HC_GRAD_VECTOR_ALIGN == 0 && pipeStages_ != 0 &&
               ubBytes_ >= hcgrad::HC_GRAD_CHUNK_MIN_UB_BYTES;
    }

    TextGatedResidualGrad::HcGradWorkspaceLayout WorkspaceLayout() const
    {
        const bool fullBatch = UseChunkedFullBatch();
        const uint32_t retainedRows = fullBatch ? static_cast<uint32_t>(ChunkRows()) : 0U;
        // Both input dtypes use the first R+C entries of each aligned G56 row for DX.
        const uint32_t dxColumns =
            npuArch_ == HC_GRAD_ARCH_A5 && fullBatch ?
                hcgrad::HcGradAlign16(static_cast<uint32_t>(r_) + hcgrad::HcGradAlign16(static_cast<uint32_t>(c_))) :
                static_cast<uint32_t>(r_ + (hasGate_ != 0 ? c_ : 0));
        return TextGatedResidualGrad::BuildHcGradWorkspaceLayout(
            static_cast<uint32_t>(workspaceSlots_), static_cast<uint32_t>(splitkFactor_),
            static_cast<uint32_t>(aivNum_), static_cast<uint32_t>(c_), static_cast<uint32_t>(h_),
            static_cast<uint32_t>(r_), static_cast<uint32_t>(d_), sizeof(uint16_t), hasGamma_ != 0, MaterializeDupT(),
            static_cast<uint32_t>(taskRows_), retainedRows, fullBatch, dxColumns, RecomputeDirectInV6(), fullBatch,
            fullBatch, fullBatch);
    }

    int64_t n_{0};
    int64_t c_{0};
    int64_t h_{0};
    int64_t r_{0};
    int64_t d_{0};
    int64_t taskRows_{hcgrad::HC_GRAD_TASK_ROWS};
    int64_t taskCount_{0};
    int64_t workspaceSlots_{0};
    int64_t splitkFactor_{0};
    int64_t hasGamma_{0};
    int64_t hasGate_{0};
    int64_t aicNum_{0};
    int64_t aivNum_{0};
    int64_t npuArch_{0};
    int64_t cubeTileM_{hcgrad::HC_GRAD_CUBE_TILE_M_A5};
    int64_t cubeTileN_{hcgrad::HC_GRAD_C1A_TILE_N};
    int64_t scheduleBeatCount_{0};
    int64_t ubBytes_{hcgrad::HC_GRAD_VECTOR_UB_FALLBACK};
    int64_t pipeStages_{0};
    int64_t rowBlock_{1};
    bool isBf16_{true};
    size_t workspaceSize_{0};
    uint64_t userWorkspaceSize_{0};
};

REGISTER_TILING_TEMPLATE_WITH_ARCH(TextGatedResidualGrad, TextGatedResidualGradTiling, supportedNpuArch,
                                   TILING_TEMPLATE_PRIORITY);
} // namespace optiling
