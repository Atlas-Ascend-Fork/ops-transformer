// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <algorithm>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>
#include <torch/extension.h>
#include "aclnn_common.h"
#include "attention_ffn_schedule.h"

namespace op_api {
using npu_utils = at_npu::native::NpuUtils;
const int DIM_ONE = 1;
const int DIM_TWO = 2;
const int DIM_THREE = 3;

/**
 * @brief Send tokens through the HCCL window and write the destination rank mask to the local window.
 */
void NpuAttentionToFfn(const at::Tensor& context, const at::Tensor& x, const at::Tensor& sessionId,
                       const at::Tensor& microBatchId, const at::Tensor& layerId, const at::Tensor& expertIds,
                       const at::Tensor& expertRankTable, const c10::optional<at::Tensor>& scalesOptional,
                       const c10::optional<at::Tensor>& activeMaskOptional, std::string group, int64_t worldSize,
                       const std::vector<int64_t>& ffnTokenInfoTableShape,
                       const std::vector<int64_t>& ffnTokenDataShape,
                       const std::vector<int64_t>& attnTokenInfoTableShape, int64_t moeExpertNum, int64_t quantMode,
                       int64_t syncFlag, int64_t ffnStartRankId, int64_t cclBufferSize)
{
    TORCH_CHECK((x.dim() == DIM_THREE), "The x should be 3D, current dim is: ", x.dim());
    TORCH_CHECK((sessionId.dim() == DIM_ONE) && (microBatchId.dim() == DIM_ONE) && (layerId.dim() == DIM_ONE),
                "sessionId, microBatchId, layerId should be 1D.");
    TORCH_CHECK((expertIds.dim() == DIM_THREE), "The expertIds should be 3D, current dim is: ", expertIds.dim());
    TORCH_CHECK((expertRankTable.dim() == DIM_THREE),
                "The expertRankTable should be 3D, current dim is: ", expertRankTable.dim());
    TORCH_CHECK((worldSize > 0), "The world_size should be greater than 0, current is: ", worldSize);
    TORCH_CHECK(!group.empty(), "group should not be empty.");
    TORCH_CHECK((ffnTokenInfoTableShape.size() == 3),
                "ffn_token_info_table_shape should be 3D, current size is: ", ffnTokenInfoTableShape.size());
    TORCH_CHECK((ffnTokenDataShape.size() == 5),
                "ffn_token_data_shape should be 5D, current size is: ", ffnTokenDataShape.size());
    TORCH_CHECK((attnTokenInfoTableShape.size() == 3),
                "attn_token_info_table_shape should be 3D, current size is: ", attnTokenInfoTableShape.size());
    TORCH_CHECK((moeExpertNum > 0), "The moe_expert_num should be greater than 0, current is: ", moeExpertNum);
    TORCH_CHECK(((x.scalar_type() == at::kBFloat16) || (x.scalar_type() == at::kHalf)),
                "dtype of x should be bfloat16 or float16, but got ", x.scalar_type());
    TORCH_CHECK((sessionId.scalar_type() == at::kInt), "dtype of sessionId should be int32.");
    TORCH_CHECK((microBatchId.scalar_type() == at::kInt), "dtype of microBatchId should be int32.");
    TORCH_CHECK((layerId.scalar_type() == at::kInt), "dtype of layerId should be int32.");
    TORCH_CHECK((expertIds.scalar_type() == at::kInt), "dtype of expertIds should be int32.");
    TORCH_CHECK((expertRankTable.scalar_type() == at::kInt), "dtype of expertRankTable should be int32.");

    // Set DeviceGuard on x (the first input tensor that lives on NPU)
    auto localDevice = c10::Device(x.device());
    const c10::OptionalDeviceGuard deviceGuard(localDevice);

    std::string groupStr = std::string(group);
    char* groupPtr = const_cast<char*>(groupStr.c_str());

    at::IntArrayRef ffnTokenInfoTableShapeRef(ffnTokenInfoTableShape);
    at::IntArrayRef ffnTokenDataShapeRef(ffnTokenDataShape);
    at::IntArrayRef attnTokenInfoTableShapeRef(attnTokenInfoTableShape);
    ACLNN_CMD(aclnnAttentionToFfnV2, context, x, sessionId, microBatchId, layerId, expertIds, expertRankTable,
              scalesOptional, activeMaskOptional, groupPtr, worldSize, ffnTokenInfoTableShapeRef, ffnTokenDataShapeRef,
              attnTokenInfoTableShapeRef, moeExpertNum, quantMode, syncFlag, ffnStartRankId, cclBufferSize);
}

namespace {
constexpr int64_t WINDOW_ALIGN = 2LL * 1024 * 1024;
constexpr int64_t WIN_REGION_ALIGN = 512;
constexpr int64_t COMPLETION_FLAGS_PER_RANK = 8;
constexpr int64_t FFN_INFO_HEADER_ELEMENTS = COMPLETION_FLAGS_PER_RANK + 1;
constexpr int64_t BYTES_PER_FP16 = sizeof(uint16_t);
constexpr int64_t FP4_PACK_FACTOR = 2;
constexpr int64_t USER_QUANT_MODE_PERTOKEN_INT8 = 2;
constexpr int64_t USER_QUANT_MODE_MX_E2M1 = 5;
constexpr int64_t USER_QUANT_MODE_MX_CLIP_E4M3 = 7;
constexpr int64_t MAX_HIDDEN_SIZE = 8192;
constexpr int64_t MAX_WORLD_SIZE = 1024;
constexpr int32_t SCHEDULE_MODE_ATTENTION = 1;

int64_t GetDispatchElementBytes(int64_t quantMode)
{
    TORCH_CHECK(
        quantMode == 0 || (quantMode >= USER_QUANT_MODE_PERTOKEN_INT8 && quantMode <= USER_QUANT_MODE_MX_CLIP_E4M3),
        "Invalid quant_mode");
    return quantMode == 0 ? BYTES_PER_FP16 : 1;
}

int64_t CeilAlign(int64_t value, int64_t align)
{
    TORCH_CHECK(align > 0 && value >= 0 && value <= std::numeric_limits<int64_t>::max() - (align - 1),
                "Buffer alignment overflow");
    return (value + align - 1) / align * align;
}

int64_t CheckedMul(int64_t lhs, int64_t rhs)
{
    TORCH_CHECK(lhs >= 0 && rhs >= 0 && (rhs == 0 || lhs <= std::numeric_limits<int64_t>::max() / rhs),
                "Buffer size multiplication overflow");
    return lhs * rhs;
}

int64_t CheckedAdd(int64_t lhs, int64_t rhs)
{
    TORCH_CHECK(lhs >= 0 && rhs >= 0 && lhs <= std::numeric_limits<int64_t>::max() - rhs,
                "Buffer size addition overflow");
    return lhs + rhs;
}
} // namespace

// Derive offsets and the FFN capacity attribute from shapes, without allocating a window.
static std::tuple<int64_t, int64_t, int64_t> GetAttentionWindowLayout(
    const std::vector<int64_t>& ffnTokenInfoTableShape, const std::vector<int64_t>& ffnTokenDataShape,
    int64_t quantMode)
{
    TORCH_CHECK(ffnTokenInfoTableShape.size() == 3, "ffn_token_info_table_shape should have 3 elements, but got ",
                ffnTokenInfoTableShape.size());
    TORCH_CHECK(ffnTokenDataShape.size() == 5, "ffn_token_data_shape should have 5 elements, but got ",
                ffnTokenDataShape.size());

    int64_t attentionWorkerNum = ffnTokenDataShape[0];
    int64_t microBatchNum = ffnTokenDataShape[1];
    int64_t bs = ffnTokenDataShape[2];
    int64_t kPlusShared = ffnTokenDataShape[3];
    int64_t hs = ffnTokenDataShape[4];
    int64_t infoTableLastDim = ffnTokenInfoTableShape[2];
    TORCH_CHECK(attentionWorkerNum > 0 && microBatchNum > 0 && hs > 0, "Token dimensions must be positive");
    const int64_t elementBytes = GetDispatchElementBytes(quantMode);

    constexpr int64_t infoHeaderElements = FFN_INFO_HEADER_ELEMENTS;
    TORCH_CHECK(
        bs > 0 && kPlusShared > 0 && bs <= (std::numeric_limits<int64_t>::max() - infoHeaderElements) / kPlusShared,
        "BS * (K + sharedExpertNum) must be positive and fit the info table size");
    TORCH_CHECK(ffnTokenInfoTableShape[0] == attentionWorkerNum && ffnTokenInfoTableShape[1] == microBatchNum &&
                    infoTableLastDim == infoHeaderElements + bs * kPlusShared,
                "ffn_token_info_table_shape must be [attnWorkerNum, microBatchNum, 9 + BS * (K + sharedExpertNum)]");

    const int64_t sessions = CheckedMul(attentionWorkerNum, microBatchNum);
    const int64_t entries = bs * kPlusShared;
    const int64_t slot = CheckedMul(infoTableLastDim, sizeof(int32_t));
    const int64_t offset = CeilAlign(CheckedMul(sessions, slot), WIN_REGION_ALIGN);
    const int64_t tokenCount = CheckedMul(sessions, entries);
    const int64_t dataBytes = CheckedMul(CheckedMul(tokenCount, hs), elementBytes);
    const int64_t needed = CheckedAdd(offset, CeilAlign(dataBytes, WIN_REGION_ALIGN));
    return {slot, offset, CeilAlign(needed, WINDOW_ALIGN)};
}

int64_t GetAttentionToFfnCclBufferSize(const std::vector<int64_t>& ffnTokenInfoTableShape,
                                       const std::vector<int64_t>& ffnTokenDataShape, int64_t quantMode,
                                       int64_t worldSize)
{
    const auto dispatch = GetAttentionWindowLayout(ffnTokenInfoTableShape, ffnTokenDataShape, quantMode);
    TORCH_CHECK(worldSize > 0 && worldSize <= MAX_WORLD_SIZE, "Invalid world size");
    const auto maskBytes = CheckedMul(ffnTokenDataShape[1], worldSize);
    const int64_t packing = quantMode == USER_QUANT_MODE_MX_E2M1 ? FP4_PACK_FACTOR : 1;
    const auto width = std::min(ffnTokenDataShape[4], MAX_HIDDEN_SIZE / packing) * packing;
    const auto slots = CheckedMul(CheckedMul(ffnTokenDataShape[1], ffnTokenDataShape[2]), ffnTokenDataShape[3]);
    const auto completionBytes = CheckedMul(maskBytes, COMPLETION_FLAGS_PER_RANK * sizeof(int32_t));
    const auto header = CheckedAdd(CeilAlign(maskBytes, sizeof(int32_t)), CeilAlign(completionBytes, WIN_REGION_ALIGN));
    const auto required = CheckedAdd(header, CheckedMul(slots, width * BYTES_PER_FP16));
    return CeilAlign(std::max(std::get<2>(dispatch), required), WINDOW_ALIGN);
}

static aicpu::ScheduleContext BuildScheduleContext(int64_t windowAddress, int64_t windowSize, int64_t worldSize,
                                                   const std::vector<int64_t>& ffnTokenDataShape, int64_t quantMode,
                                                   int64_t hiddenSize, int64_t expertNum, int64_t firstMicroBatchId,
                                                   bool needSchedule, int64_t scheduleMode)
{
    TORCH_CHECK(scheduleMode == aicpu::kScheduleModeFfn || scheduleMode == SCHEDULE_MODE_ATTENTION,
                "schedule_mode must be 0 (FFN) or 1 (Attention)");
    TORCH_CHECK(windowAddress > 0 && windowAddress % alignof(int32_t) == 0 && windowSize > 0 &&
                    windowSize <= std::numeric_limits<int64_t>::max() - windowAddress,
                "Invalid schedule window address or size");
    TORCH_CHECK(ffnTokenDataShape.size() == 5, "ffn_token_data_shape must have 5 elements");
    const int64_t elementBytes = GetDispatchElementBytes(quantMode);
    const int64_t sessionNum = ffnTokenDataShape[0];
    const int64_t microBatchNum = ffnTokenDataShape[1];
    const int64_t microBatchSize = ffnTokenDataShape[2];
    const int64_t selectedExpertNum = ffnTokenDataShape[3];
    const int64_t dispatchSlotBytes = CheckedMul(ffnTokenDataShape[4], elementBytes);
    const int64_t returnRowBytes = CheckedMul(hiddenSize, BYTES_PER_FP16);
    constexpr int64_t maxFieldValue = std::numeric_limits<uint32_t>::max();
    TORCH_CHECK(sessionNum > 0 && sessionNum < worldSize && worldSize <= maxFieldValue && microBatchNum > 0 &&
                    microBatchNum <= maxFieldValue && microBatchSize > 0 && microBatchSize <= maxFieldValue &&
                    selectedExpertNum > 0 && selectedExpertNum <= expertNum && expertNum <= maxFieldValue &&
                    dispatchSlotBytes > 0 && dispatchSlotBytes <= maxFieldValue && returnRowBytes > 0 &&
                    returnRowBytes <= maxFieldValue,
                "Invalid dimensions or token sizes for ScheduleContext");
    TORCH_CHECK(firstMicroBatchId >= 0 && firstMicroBatchId < microBatchNum, "first_micro_batch_id must be in [0, ",
                microBatchNum, ")");

    aicpu::ScheduleContext schedule{};
    schedule.common.session_num = static_cast<uint32_t>(sessionNum);
    schedule.common.micro_batch_num = static_cast<uint32_t>(microBatchNum);
    schedule.common.micro_batch_size = static_cast<uint32_t>(microBatchSize);
    schedule.common.selected_expert_num = static_cast<uint32_t>(selectedExpertNum);
    schedule.common.expert_num = static_cast<uint32_t>(expertNum);
    schedule.common.attn_to_ffn_token_size = static_cast<uint32_t>(dispatchSlotBytes);
    schedule.common.ffn_to_attn_token_size = static_cast<uint32_t>(returnRowBytes);
    schedule.common.schedule_mode = static_cast<int32_t>(scheduleMode);
    schedule.common.world_size = static_cast<uint32_t>(worldSize);
    schedule.control.run_flag = 1;
    if (scheduleMode == aicpu::kScheduleModeFfn) {
        const int64_t entries = CheckedMul(microBatchSize, selectedExpertNum);
        const std::vector<int64_t> infoShape = {sessionNum, microBatchNum,
                                                CheckedAdd(FFN_INFO_HEADER_ELEMENTS, entries)};
        const int64_t tokenOffset = std::get<1>(GetAttentionWindowLayout(infoShape, ffnTokenDataShape, quantMode));
        const int64_t tokenBytes =
            CheckedMul(CheckedMul(CheckedMul(sessionNum, microBatchNum), entries), dispatchSlotBytes);
        TORCH_CHECK(CheckedAdd(tokenOffset, tokenBytes) <= windowSize, "FFN receive window is too small");
        schedule.ffn.token_info_buf = static_cast<uint64_t>(windowAddress);
        schedule.ffn.token_info_buf_size = static_cast<uint64_t>(tokenOffset);
        schedule.ffn.token_data_buf = static_cast<uint64_t>(windowAddress + tokenOffset);
        schedule.ffn.token_data_buf_size = static_cast<uint64_t>(tokenBytes);
        schedule.ffn.polling_index = static_cast<uint64_t>(firstMicroBatchId);
    } else {
        // A2F worker mask, then the F2A completion table and its aligned token region.
        const int64_t workerMaskBytes = CheckedMul(microBatchNum, worldSize);
        const int64_t infoOffset = CeilAlign(workerMaskBytes, sizeof(int32_t));
        const int64_t infoBytes = CheckedMul(workerMaskBytes, COMPLETION_FLAGS_PER_RANK * sizeof(int32_t));
        const int64_t tokenOffset = CheckedAdd(infoOffset, CeilAlign(infoBytes, WIN_REGION_ALIGN));
        const int64_t tokenBytes =
            CheckedMul(CheckedMul(CheckedMul(microBatchNum, microBatchSize), selectedExpertNum), returnRowBytes);
        TORCH_CHECK(CheckedAdd(tokenOffset, tokenBytes) <= windowSize, "Attention return window is too small");
        schedule.attention.ffn_worker_flag_buf = static_cast<uint64_t>(windowAddress);
        schedule.attention.ffn_worker_flag_buf_size = static_cast<uint64_t>(workerMaskBytes);
        schedule.attention.token_info_buf = static_cast<uint64_t>(windowAddress + infoOffset);
        schedule.attention.token_info_buf_size = static_cast<uint64_t>(infoBytes);
        schedule.attention.token_data_buf = static_cast<uint64_t>(windowAddress + tokenOffset);
        schedule.attention.token_data_buf_size = static_cast<uint64_t>(tokenBytes);
        // Scheduled Combine advances the saved micro-batch before reading it.
        schedule.attention.micro_batch_id = static_cast<uint32_t>(
            needSchedule ? (firstMicroBatchId + microBatchNum - 1) % microBatchNum : firstMicroBatchId);
    }
    return schedule;
}

static at::Tensor CreateScheduleContext(const at::Tensor& commContext, int64_t windowAddress, int64_t windowSize,
                                        int64_t worldSize, const std::vector<int64_t>& ffnTokenDataShape,
                                        int64_t quantMode, int64_t hiddenSize, int64_t expertNum,
                                        int64_t firstMicroBatchId, bool needSchedule, int64_t scheduleMode)
{
    TORCH_CHECK(commContext.device().type() == c10::DeviceType::PrivateUse1,
                "The communication context must be on NPU");
    auto schedule = BuildScheduleContext(windowAddress, windowSize, worldSize, ffnTokenDataShape, quantMode, hiddenSize,
                                         expertNum, firstMicroBatchId, needSchedule, scheduleMode);
    auto hostContext = at::from_blob(&schedule, {static_cast<int64_t>(sizeof(schedule))}, at::kChar);
    auto deviceContext = at::empty(hostContext.sizes(), commContext.options().dtype(at::kChar));
    deviceContext.copy_(hostContext);
    return deviceContext;
}

// Bind the C++ function to Python module
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("create_schedule_context", &CreateScheduleContext, py::arg("comm_context"), py::arg("window_address"),
          py::arg("window_size"), py::arg("world_size"), py::arg("ffn_token_data_shape"), py::arg("quant_mode"),
          py::arg("hidden_size"), py::arg("expert_num"), py::arg("first_micro_batch_id"), py::arg("need_schedule"),
          py::arg("schedule_mode") = SCHEDULE_MODE_ATTENTION);
    m.def("get_attention_window_layout", &GetAttentionWindowLayout);
    m.def("npu_attention_to_ffn", &NpuAttentionToFfn, "npu_attention_to_ffn");
    m.def("get_attention_to_ffn_ccl_buffer_size", &GetAttentionToFfnCclBufferSize, py::arg("info_shape"),
          py::arg("data_shape"), py::arg("quant_mode"), py::arg("world_size") = MAX_WORLD_SIZE);
}
} // namespace op_api
