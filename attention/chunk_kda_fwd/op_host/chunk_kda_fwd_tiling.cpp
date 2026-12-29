/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "chunk_kda_fwd_tiling.h"
#include "../op_kernel/chunk_kda_fwd_tiling_key.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <register/op_impl_registry.h>
#include "log/log.h"
#include "platform/soc_spec.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr uint64_t ALIGNMENT = 512;
constexpr uint32_t BATCH_MODE = 1;
constexpr int64_t CHUNK_SIZE_64 = 64;
constexpr int64_t CHUNK_SIZE_128 = 128;
constexpr int64_t MAX_HEAD_NUM = 128;
constexpr int64_t MIN_HEAD_DIM = 16;
constexpr int64_t MAX_HEAD_DIM = 128;
constexpr int64_t HEAD_DIM_ALIGN = 16;
constexpr uint64_t AIV_PER_GROUP = 2;

// Prepare scratch layout constants (always padded to PAD_DIM=128, independent of validKDim/validVDim).
constexpr uint64_t PREPARE_C64_ROWS = static_cast<uint64_t>(CHUNK_SIZE_64);
constexpr uint64_t PREPARE_PAD_DIM = KdaForward::PAD_DIM;
constexpr uint64_t PREPARE_LOW_BYTES = sizeof(uint16_t);
constexpr uint64_t PREPARE_FP32_BYTES = sizeof(float);
// [64, 128] * BF16 = 16 KiB; shared by Q/K/RHS tiles.
constexpr uint64_t PREPARE_BF16_MATRIX_BYTES = PREPARE_C64_ROWS * PREPARE_PAD_DIM * PREPARE_LOW_BYTES;
// Score payload = Q+ (16 KiB) + K+ (16 KiB) + K- prefix bands (16+32+48+64 rows = 40 KiB) = 72 KiB.
constexpr uint64_t PREPARE_KMINUS_ROWS = 16 + 32 + 48 + 64;
constexpr uint64_t PREPARE_SCORE_PAYLOAD_BYTES =
    PREPARE_BF16_MATRIX_BYTES + PREPARE_BF16_MATRIX_BYTES + PREPARE_KMINUS_ROWS * PREPARE_PAD_DIM * PREPARE_LOW_BYTES;

// Arch35 (A5) C64 Prepare: 4 head slots per workgroup, each matching KdaPrepare::Workspace
// (kQInput 16 KiB + kKInput 16 KiB + kBetaEff 1 KiB + kPayload 72 KiB = 105 KiB = 0x1A400).
constexpr uint64_t ARCH35_SLOTS_PER_GROUP = 4;
constexpr uint64_t ARCH35_Q_INPUT_BYTES = PREPARE_BF16_MATRIX_BYTES;   // kQInput
constexpr uint64_t ARCH35_K_INPUT_BYTES = PREPARE_BF16_MATRIX_BYTES;   // kKInput
constexpr uint64_t ARCH35_BETA_EFF_BYTES = 256 * PREPARE_FP32_BYTES;   // kBetaEff (1 KiB aligned)
constexpr uint64_t ARCH35_PAYLOAD_BYTES = PREPARE_SCORE_PAYLOAD_BYTES; // kPayload (reused across stages)
constexpr uint64_t ARCH35_SLOT_BYTES =
    ARCH35_Q_INPUT_BYTES + ARCH35_K_INPUT_BYTES + ARCH35_BETA_EFF_BYTES + ARCH35_PAYLOAD_BYTES;
constexpr uint64_t ARCH35_PREPARE_GROUP_BYTES = ARCH35_SLOTS_PER_GROUP * ARCH35_SLOT_BYTES;
static_assert(ARCH35_SLOT_BYTES == 0x1A400ULL, "Arch35 prepare slot size must match kernel Workspace::kSlotStride");

// Arch22 (A2/A3) C64 Prepare: 2 double-buffered generations * 2 head lanes per workgroup,
// each lane = Payload (72 KiB) + Raw (32 KiB) + Lower (8 KiB) + Eye (8 KiB) + RhsK (16 KiB) + RhsV (16 KiB) = 152 KiB.
constexpr uint64_t ARCH22_GENERATIONS = 2;
constexpr uint64_t ARCH22_LANES_PER_SLOT = 2;
constexpr uint64_t ARCH22_RAW_SCORE_BYTES = 2 * PREPARE_C64_ROWS * PREPARE_C64_ROWS * PREPARE_FP32_BYTES;
constexpr uint64_t ARCH22_LOWER_BYTES = PREPARE_C64_ROWS * PREPARE_C64_ROWS * PREPARE_LOW_BYTES;
constexpr uint64_t ARCH22_EYE_BYTES = PREPARE_C64_ROWS * PREPARE_C64_ROWS * PREPARE_LOW_BYTES;
constexpr uint64_t ARCH22_RHS_K_BYTES = PREPARE_BF16_MATRIX_BYTES;
constexpr uint64_t ARCH22_RHS_V_BYTES = PREPARE_BF16_MATRIX_BYTES;
constexpr uint64_t ARCH22_LANE_BYTES = PREPARE_SCORE_PAYLOAD_BYTES + ARCH22_RAW_SCORE_BYTES + ARCH22_LOWER_BYTES +
                                       ARCH22_EYE_BYTES + ARCH22_RHS_K_BYTES + ARCH22_RHS_V_BYTES;
constexpr uint64_t ARCH22_PREPARE_GROUP_BYTES = ARCH22_GENERATIONS * ARCH22_LANES_PER_SLOT * ARCH22_LANE_BYTES;
static_assert(ARCH22_LANE_BYTES == 0x26000ULL, "Arch22 prepare lane size must match kernel LaneBytes");

// C128 Prepare: 2 AIVs per workgroup * 192 KiB FP32 scratch per AIV (R^K + R^V + inv) = 384 KiB (0x60000).
constexpr uint64_t PREPARE_C128_LANE_BYTES = 192 * 1024ULL;
constexpr uint64_t PREPARE_C128_GROUP_BYTES = AIV_PER_GROUP * PREPARE_C128_LANE_BYTES;
static_assert(PREPARE_C128_GROUP_BYTES == 0x60000ULL, "C128 prepare group size must match kPrepare128GroupScratch");

// Minimum on-chip memory requirements derived from kernel buffer layouts (not hardcoded to a specific SoC).
constexpr uint64_t ARCH35_C64_REQUIRED_UB_BYTES = 0x3E000ULL;
constexpr uint64_t ARCH35_C128_REQUIRED_UB_BYTES = 228ULL * 1024ULL;
constexpr uint64_t ARCH35_C64_REQUIRED_L1_BYTES = 0x7C000ULL;
constexpr uint64_t ARCH35_REQUIRED_L0A_BYTES = 64ULL * 1024ULL;
constexpr uint64_t ARCH35_REQUIRED_L0B_BYTES = 64ULL * 1024ULL;
constexpr uint64_t ARCH35_REQUIRED_L0C_BYTES = 256ULL * 1024ULL;
constexpr uint64_t ARCH22_REQUIRED_UB_BYTES = 0x2F800ULL;
constexpr uint64_t ARCH22_REQUIRED_L1_BYTES = 0x30000ULL;
constexpr uint64_t ARCH22_REQUIRED_L0A_BYTES = 64ULL * 1024ULL;
constexpr uint64_t ARCH22_REQUIRED_L0B_BYTES = 64ULL * 1024ULL;
constexpr uint64_t ARCH22_REQUIRED_L0C_BYTES = 128ULL * 1024ULL;

constexpr size_t INPUT_Q_IDX = 0;
constexpr size_t INPUT_K_IDX = 1;
constexpr size_t INPUT_V_IDX = 2;
constexpr size_t INPUT_A_LOG_IDX = 5;
constexpr size_t INPUT_DT_BIAS_IDX = 6;
constexpr size_t INPUT_INITIAL_STATE_IDX = 7;
constexpr size_t INPUT_CU_SEQLENS_IDX = 8;
constexpr size_t INPUT_CHUNK_INDICES_IDX = 9;

constexpr size_t OUTPUT_FINAL_STATE_IDX = 1;
constexpr size_t OUTPUT_GK_IDX = 2;
constexpr size_t OUTPUT_W_IDX = 5;
constexpr size_t OUTPUT_U_IDX = 6;
constexpr size_t OUTPUT_QG_IDX = 7;
constexpr size_t OUTPUT_KG_IDX = 8;
constexpr size_t OUTPUT_V_NEW_IDX = 9;
constexpr size_t OUTPUT_H_IDX = 10;

constexpr size_t ATTR_LAYOUT_IDX = 0;
constexpr size_t ATTR_SCALE_IDX = 1;
constexpr size_t ATTR_CHUNK_SIZE_IDX = 2;
constexpr size_t ATTR_SAFE_GATE_IDX = 3;
constexpr size_t ATTR_LOWER_BOUND_IDX = 4;
constexpr size_t ATTR_USE_GATE_IN_KERNEL_IDX = 5;

// Offsets stay 64-bit through serialization. Reject overflow before publishing
// any workspace size; no truncated allocation may reach the kernel.
class WorkspacePlan {
public:
    int64_t Allocate(std::initializer_list<uint64_t> factors)
    {
        uint64_t bytes = 1;
        for (uint64_t factor : factors) {
            if (factor != 0 && bytes > LIMIT / factor) {
                valid_ = false;
                return 0;
            }
            bytes *= factor;
        }
        if (size_ > LIMIT - (ALIGNMENT - 1)) {
            valid_ = false;
            return 0;
        }
        const uint64_t offset = (size_ + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
        if (bytes > LIMIT - offset) {
            valid_ = false;
            return 0;
        }
        size_ = offset + bytes;
        return static_cast<int64_t>(offset);
    }
    bool IsValid() const
    {
        return valid_;
    }
    uint64_t Size() const
    {
        return size_;
    }

private:
    static constexpr uint64_t LIMIT = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    uint64_t size_ = 0;
    bool valid_ = true;
};

bool HasOutput(gert::TilingContext* context, size_t index)
{
    const auto instance = context->GetIrOutputInstanceInfo(index);
    if (instance == nullptr || instance->GetInstanceNum() == 0) {
        return false;
    }
    const auto shape = context->GetOutputShape(instance->GetInstanceStart());
    return shape != nullptr && shape->GetStorageShape().GetShapeSize() != 1;
}

const char* GetOpName(const gert::TilingContext* context)
{
    if (context == nullptr || context->GetNodeName() == nullptr) {
        return "ChunkKdaFwd";
    }
    return context->GetNodeName();
}

struct ShapeInfo {
    int64_t rank = 0;
    int64_t batch = 0;
    int64_t length = 0;
    int64_t qHeads = 0;
    int64_t vHeads = 0;
    int64_t kDim = 0;
    int64_t vDim = 0;
    bool sequenceMajor = false;
};

bool ValidateQkvRanksAndMatch(const char* opName, const char* layout, const gert::Shape& qs, const gert::Shape& ks,
                              const gert::Shape& vs, int64_t expectedDimNum)
{
    const std::string expectedRank = std::to_string(expectedDimNum) + " (required by layout " + layout + ")";
    if (qs.GetDimNum() != expectedDimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "q", std::to_string(qs.GetDimNum()), expectedRank);
        return false;
    }
    if (ks.GetDimNum() != expectedDimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "k", std::to_string(ks.GetDimNum()), expectedRank);
        return false;
    }
    if (vs.GetDimNum() != expectedDimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "v", std::to_string(vs.GetDimNum()), expectedRank);
        return false;
    }
    for (int64_t i = 0; i < expectedDimNum; ++i) {
        if (qs.GetDim(i) != ks.GetDim(i)) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "q, k", Ops::Base::ToString({&qs, &ks}),
                                                   "q and k must have identical shapes.");
            return false;
        }
    }
    return true;
}

bool ValidateResolvedDims(const char* opName, const gert::Shape& qs, const gert::Shape& vs, int64_t tokenAxis,
                          int64_t headAxis, const ShapeInfo& info)
{
    const bool rank3 = info.rank == 3;
    if (!rank3 && vs.GetDim(0) != info.batch) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "q, v", Ops::Base::ToString({&qs, &vs}),
                                               "v.shape[0] (" + std::to_string(vs.GetDim(0)) +
                                                   ") does not match q.shape[0] (" + std::to_string(info.batch) + ").");
        return false;
    }
    if (vs.GetDim(tokenAxis) != info.length) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName, "q, v", Ops::Base::ToString({&qs, &vs}),
            "v.shape[" + std::to_string(tokenAxis) + "] (" + std::to_string(vs.GetDim(tokenAxis)) +
                ") does not match q.shape[" + std::to_string(tokenAxis) + "] (" + std::to_string(info.length) + ").");
        return false;
    }
    if (info.batch <= 0 || info.batch > UINT32_MAX) {
        OP_LOGE_FOR_INVALID_VALUE(opName, "q.shape[0]", std::to_string(info.batch),
                                  "in range [1, " + std::to_string(UINT32_MAX) + "]");
        return false;
    }
    if (info.length <= 0 || info.length > UINT32_MAX) {
        OP_LOGE_FOR_INVALID_VALUE(opName, "q.shape[" + std::to_string(tokenAxis) + "]", std::to_string(info.length),
                                  "in range [1, " + std::to_string(UINT32_MAX) + "]");
        return false;
    }
    if (info.qHeads <= 0 || info.vHeads < info.qHeads || info.vHeads > MAX_HEAD_NUM || info.vHeads % info.qHeads != 0) {
        const std::string qHeadAxis = "q.shape[" + std::to_string(headAxis) + "]";
        const std::string vHeadAxis = "v.shape[" + std::to_string(headAxis) + "]";
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            opName, qHeadAxis + ", " + vHeadAxis, std::to_string(info.qHeads) + ", " + std::to_string(info.vHeads),
            "must satisfy 0 < " + qHeadAxis + " <= " + vHeadAxis + " <= " + std::to_string(MAX_HEAD_NUM) + " and " +
                vHeadAxis + " % " + qHeadAxis + " == 0.");
        return false;
    }
    return true;
}

bool ResolveShape(gert::TilingContext* context, const char* layout, ShapeInfo& info)
{
    const char* opName = GetOpName(context);
    const auto q = context->GetInputShape(INPUT_Q_IDX);
    const auto k = context->GetInputShape(INPUT_K_IDX);
    const auto v = context->GetInputShape(INPUT_V_IDX);
    if (q == nullptr || k == nullptr || v == nullptr || layout == nullptr) {
        const char* missing = q == nullptr ? "q" : (k == nullptr ? "k" : (v == nullptr ? "v" : "layout"));
        OP_LOGE_WITH_INVALID_INPUT(opName, missing);
        return false;
    }
    const bool rank3 = std::strcmp(layout, "TND") == 0 || std::strcmp(layout, "NTD") == 0;
    if (!rank3 && std::strcmp(layout, "BSND") != 0 && std::strcmp(layout, "BNSD") != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "layout", layout, "one of BSND, BNSD, TND, NTD");
        return false;
    }
    const auto& qs = q->GetStorageShape();
    const auto& ks = k->GetStorageShape();
    const auto& vs = v->GetStorageShape();
    info.rank = rank3 ? 3 : 4;
    if (!ValidateQkvRanksAndMatch(opName, layout, qs, ks, vs, info.rank)) {
        return false;
    }
    info.sequenceMajor = std::strcmp(layout, "BSND") == 0 || std::strcmp(layout, "TND") == 0;
    const int64_t headAxis = (rank3 ? 0 : 1) + (info.sequenceMajor ? 1 : 0);
    const int64_t tokenAxis = (rank3 ? 0 : 1) + (info.sequenceMajor ? 0 : 1);
    info.batch = rank3 ? 1 : qs.GetDim(0);
    info.length = qs.GetDim(tokenAxis);
    info.qHeads = qs.GetDim(headAxis);
    info.vHeads = vs.GetDim(headAxis);
    info.kDim = qs.GetDim(info.rank - 1);
    info.vDim = vs.GetDim(info.rank - 1);
    return ValidateResolvedDims(opName, qs, vs, tokenAxis, headAxis, info);
}

bool ValidateChunkIndices(const char* opName, const gert::Tensor* indices, const int64_t* cu, uint32_t seqNum,
                          uint32_t chunkSize, uint64_t totalChunks)
{
    if (indices == nullptr) {
        return true;
    }
    if (indices->GetStorageShape().GetShapeSize() != static_cast<int64_t>(2 * totalChunks)) {
        OP_LOGE_FOR_INVALID_SHAPESIZE(opName, "chunk_indices",
                                      std::to_string(indices->GetStorageShape().GetShapeSize()),
                                      std::to_string(2 * totalChunks) + " (2 * total_chunks)");
        return false;
    }
    const int64_t* pairs = indices->GetData<int64_t>();
    if (pairs == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "chunk_indices");
        return false;
    }
    uint64_t index = 0;
    for (uint32_t seq = 0; seq < seqNum; ++seq) {
        const int64_t sequenceChunks = (cu[seq + 1] - cu[seq] + chunkSize - 1) / chunkSize;
        for (int64_t chunk = 0; chunk < sequenceChunks; ++chunk, ++index) {
            if (pairs[2 * index] != seq || pairs[2 * index + 1] != chunk) {
                OP_LOGE_FOR_INVALID_VALUE(
                    opName, "chunk_indices[" + std::to_string(index) + "]",
                    "(" + std::to_string(pairs[2 * index]) + ", " + std::to_string(pairs[2 * index + 1]) + ")",
                    "(" + std::to_string(seq) + ", " + std::to_string(chunk) + ") in canonical sequence-major order");
                return false;
            }
        }
    }
    return true;
}

bool ResolveSequences(gert::TilingContext* context, const ShapeInfo& shape, uint32_t chunkSize, bool& isVarLen,
                      uint32_t& seqNum, uint32_t& chunks)
{
    const char* opName = GetOpName(context);
    const auto cuTensor = context->GetOptionalInputTensor(INPUT_CU_SEQLENS_IDX);
    const auto indices = context->GetOptionalInputTensor(INPUT_CHUNK_INDICES_IDX);
    isVarLen = cuTensor != nullptr;
    seqNum = static_cast<uint32_t>(shape.batch);
    chunks = static_cast<uint32_t>((shape.length + chunkSize - 1) / chunkSize);
    if (!isVarLen) {
        if (indices != nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "chunk_indices",
                                                     "chunk_indices cannot be set when cu_seqlens is omitted.");
            return false;
        }
        return true;
    }
    if (shape.batch != 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "q.shape[0]", std::to_string(shape.batch),
                                              "variable-length input with cu_seqlens requires q.shape[0] == 1.");
        return false;
    }
    const auto& cuShape = cuTensor->GetStorageShape();
    if (cuShape.GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "cu_seqlens", std::to_string(cuShape.GetDimNum()), "1");
        return false;
    }
    if (cuShape.GetDim(0) < 2 || static_cast<uint64_t>(cuShape.GetDim(0) - 1) > UINT32_MAX) {
        OP_LOGE_FOR_INVALID_LISTSIZE(opName, "cu_seqlens", std::to_string(cuShape.GetDim(0)),
                                     "in range [2, " + std::to_string(static_cast<uint64_t>(UINT32_MAX) + 1) + "]");
        return false;
    }
    seqNum = static_cast<uint32_t>(cuShape.GetDim(0) - 1);
    const int64_t* cu = cuTensor->GetData<int64_t>();
    if (cu == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "cu_seqlens");
        return false;
    }
    if (cu[0] != 0) {
        OP_LOGE_FOR_INVALID_VALUE(opName, "cu_seqlens[0]", std::to_string(cu[0]), "0");
        return false;
    }
    if (cu[seqNum] != shape.length) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "cu_seqlens[" + std::to_string(seqNum) + "]", std::to_string(cu[seqNum]),
            "last element must equal input sequence length (" + std::to_string(shape.length) + ").");
        return false;
    }
    uint64_t count = 0;
    for (uint32_t seq = 0; seq < seqNum; ++seq) {
        if (cu[seq] < 0 || cu[seq + 1] < cu[seq]) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                opName, "cu_seqlens[" + std::to_string(seq) + ", " + std::to_string(seq + 1) + "]",
                "[" + std::to_string(cu[seq]) + ", " + std::to_string(cu[seq + 1]) + "]",
                "cu_seqlens must be non-negative and nondecreasing.");
            return false;
        }
        count += (cu[seq + 1] - cu[seq] + chunkSize - 1) / chunkSize;
    }
    if (count == 0 || count > UINT32_MAX) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "cu_seqlens", std::to_string(count),
            "derived total chunk count from cu_seqlens must be in range [1, " + std::to_string(UINT32_MAX) + "].");
        return false;
    }
    chunks = static_cast<uint32_t>(count);
    return ValidateChunkIndices(opName, indices, cu, seqNum, chunkSize, count);
}

void ReportInvalidChunkSize(const char* opName, int64_t chunkSize)
{
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "chunk_size", std::to_string(chunkSize), "64 or 128");
}
} // namespace

ge::graphStatus Tiling4ChunkKdaFwd(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const char* opName = GetOpName(context);
    const auto qDesc = context->GetInputDesc(INPUT_Q_IDX);
    if (qDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "q");
        return ge::GRAPH_FAILED;
    }
    const auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE_FOR_INVALID_GRAPH_NODE(opName, "Runtime attributes are missing (attrs is nullptr).");
        return ge::GRAPH_FAILED;
    }
    if (context->GetPlatformInfo() == nullptr) {
        OP_LOGE_FOR_INVALID_GRAPH_NODE(opName, "PlatformInfo is missing (nullptr).");
        return ge::GRAPH_FAILED;
    }
    const char* layout = attrs->GetStr(ATTR_LAYOUT_IDX);
    const auto scale = attrs->GetAttrPointer<double>(ATTR_SCALE_IDX);
    const auto chunk = attrs->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE_IDX);
    const auto safeGate = attrs->GetAttrPointer<bool>(ATTR_SAFE_GATE_IDX);
    const auto lowerBound = attrs->GetAttrPointer<float>(ATTR_LOWER_BOUND_IDX);
    const auto useGate = attrs->GetAttrPointer<bool>(ATTR_USE_GATE_IN_KERNEL_IDX);
    if (scale == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "scale");
        return ge::GRAPH_FAILED;
    }
    if (chunk == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "chunk_size");
        return ge::GRAPH_FAILED;
    }
    if (safeGate == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "safe_gate");
        return ge::GRAPH_FAILED;
    }
    if (lowerBound == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "lower_bound");
        return ge::GRAPH_FAILED;
    }
    if (useGate == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(opName, "use_gate_in_kernel");
        return ge::GRAPH_FAILED;
    }
    if (*chunk != CHUNK_SIZE_64 && *chunk != CHUNK_SIZE_128) {
        ReportInvalidChunkSize(opName, *chunk);
        return ge::GRAPH_FAILED;
    }
    ShapeInfo shape;
    if (!ResolveShape(context, layout, shape)) {
        return ge::GRAPH_FAILED;
    }
    const bool validKDim = shape.kDim >= MIN_HEAD_DIM && shape.kDim <= MAX_HEAD_DIM && shape.kDim % HEAD_DIM_ALIGN == 0;
    const bool validVDim = shape.vDim >= MIN_HEAD_DIM && shape.vDim <= MAX_HEAD_DIM && shape.vDim % HEAD_DIM_ALIGN == 0;
    if (!validKDim || !validVDim) {
        const std::string qDimAxis = "q.shape[" + std::to_string(shape.rank - 1) + "]";
        const std::string vDimAxis = "v.shape[" + std::to_string(shape.rank - 1) + "]";
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            opName, qDimAxis + ", " + vDimAxis, std::to_string(shape.kDim) + ", " + std::to_string(shape.vDim),
            qDimAxis + " and " + vDimAxis + " must each be multiples of 16 in [16, 128].");
        return ge::GRAPH_FAILED;
    }
    if (qDesc->GetDataType() != ge::DT_FLOAT16 && qDesc->GetDataType() != ge::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, "q", Ops::Base::ToString(qDesc->GetDataType()),
                                              "DT_FLOAT16 or DT_BF16");
        return ge::GRAPH_FAILED;
    }
    bool varlen = false;
    uint32_t sequences = 0;
    uint32_t chunks = 0;
    if (!ResolveSequences(context, shape, *chunk, varlen, sequences, chunks)) {
        return ge::GRAPH_FAILED;
    }
    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const bool isA5 = platform.GetCurNpuArch() == NpuArch::DAV_3510;
    const uint32_t aicCoreNum = platform.GetCoreNumAic();
    if (aicCoreNum == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "aicCoreNum", std::to_string(aicCoreNum),
                                              "ChunkKdaFwd requires at least 1 AIC core.");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    uint64_t l1Size = 0;
    uint64_t l0ASize = 0;
    uint64_t l0BSize = 0;
    uint64_t l0CSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0ASize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0BSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0CSize);
    const uint64_t reqUb =
        isA5 ? (*chunk == CHUNK_SIZE_128 ? ARCH35_C128_REQUIRED_UB_BYTES : ARCH35_C64_REQUIRED_UB_BYTES) :
               ARCH22_REQUIRED_UB_BYTES;
    const uint64_t reqL1 = isA5 ? ARCH35_C64_REQUIRED_L1_BYTES : ARCH22_REQUIRED_L1_BYTES;
    const uint64_t reqL0A = isA5 ? ARCH35_REQUIRED_L0A_BYTES : ARCH22_REQUIRED_L0A_BYTES;
    const uint64_t reqL0B = isA5 ? ARCH35_REQUIRED_L0B_BYTES : ARCH22_REQUIRED_L0B_BYTES;
    const uint64_t reqL0C = isA5 ? ARCH35_REQUIRED_L0C_BYTES : ARCH22_REQUIRED_L0C_BYTES;
    if (ubSize < reqUb || ubSize > UINT32_MAX) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "ubSize", std::to_string(ubSize),
            "platform UB size is smaller than required " + std::to_string(reqUb) + " bytes.");
        return ge::GRAPH_FAILED;
    }
    if (l1Size < reqL1 || l1Size > UINT32_MAX || l0ASize < reqL0A || l0ASize > UINT32_MAX || l0BSize < reqL0B ||
        l0BSize > UINT32_MAX || l0CSize < reqL0C || l0CSize > UINT32_MAX) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "l1/l0Size",
                                              std::to_string(l1Size) + "/" + std::to_string(l0ASize) + "/" +
                                                  std::to_string(l0BSize) + "/" + std::to_string(l0CSize),
                                              "platform L1/L0 memory size does not meet minimum kernel requirements.");
        return ge::GRAPH_FAILED;
    }
    const uint64_t globalChunks = static_cast<uint64_t>(varlen ? 1 : shape.batch) * chunks;
    const uint64_t tasks = std::max(globalChunks, static_cast<uint64_t>(sequences)) * shape.vHeads;
    if (tasks > UINT32_MAX) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "tasks", std::to_string(tasks),
            "chunk/head task count exceeds UINT32_MAX (" + std::to_string(UINT32_MAX) + ").");
        return ge::GRAPH_FAILED;
    }
    const uint32_t groups = static_cast<uint32_t>(std::min<uint64_t>(aicCoreNum, tasks));
    const uint64_t batch = shape.batch;
    const uint64_t heads = shape.vHeads;
    const uint64_t length = shape.length;
    constexpr uint64_t PAD = KdaForward::PAD_DIM;
    constexpr uint64_t LOW_BYTES = sizeof(uint16_t);
    WorkspacePlan workspace;
    ChunkKdaFwdTilingData tiling;
    tiling.set_gkStorageOffset(workspace.Allocate({batch, heads, length, PAD, sizeof(float)}));
    tiling.set_wStorageOffset(workspace.Allocate({batch, heads, length, PAD, LOW_BYTES}));
    tiling.set_uStorageOffset(workspace.Allocate({batch, heads, length, PAD, LOW_BYTES}));
    tiling.set_qgStorageOffset(workspace.Allocate({batch, heads, length, PAD, LOW_BYTES}));
    tiling.set_kgStorageOffset(workspace.Allocate({batch, heads, length, PAD, LOW_BYTES}));
    tiling.set_qgScaledOffset(workspace.Allocate({batch, heads, length, PAD, LOW_BYTES}));
    tiling.set_vNewStorageOffset(workspace.Allocate({batch, heads, length, PAD, LOW_BYTES}));
    tiling.set_hStorageOffset(workspace.Allocate({globalChunks, heads, PAD, PAD, LOW_BYTES}));
    // C128 uses one 128-KiB stream-solve scratch per AIV; C64 retains the
    // architecture's four-head Prepare slots. Neither allocation uses D.
    const uint64_t prepareGroupBytes = *chunk == CHUNK_SIZE_128 ?
                                           PREPARE_C128_GROUP_BYTES :
                                           (isA5 ? ARCH35_PREPARE_GROUP_BYTES : ARCH22_PREPARE_GROUP_BYTES);
    const uint64_t fwdHSlotsPerGroup = isA5 ? AIV_PER_GROUP : 1ULL;
    tiling.set_prepareScratchOffset(workspace.Allocate({groups, prepareGroupBytes}));
    tiling.set_fwdHProductOffset(
        workspace.Allocate({groups, fwdHSlotsPerGroup, static_cast<uint64_t>(*chunk), PAD, sizeof(float)}));
    tiling.set_fwdHUpdateOffset(workspace.Allocate({groups, fwdHSlotsPerGroup, PAD, PAD, sizeof(float)}));
    workspace.Allocate({0}); // Round the end to the same alignment as all regions.
    const uint64_t libBytes = platform.GetLibApiWorkSpaceSize();
    if (!workspace.IsValid() || workspace.Size() > UINT64_MAX - libBytes) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "workspace_size", std::to_string(workspace.Size()),
                                              "total workspace size (plus lib workspace " + std::to_string(libBytes) +
                                                  " bytes) exceeds the supported integer range.");
        return ge::GRAPH_FAILED;
    }
    tiling.set_batch(shape.batch);
    tiling.set_seqNum(sequences);
    tiling.set_qHeadNum(shape.qHeads);
    tiling.set_vHeadNum(shape.vHeads);
    tiling.set_seqlen(shape.length);
    tiling.set_validKDim(shape.kDim);
    tiling.set_validVDim(shape.vDim);
    tiling.set_chunkSize(*chunk);
    tiling.set_totalChunks(chunks);
    tiling.set_inputRank(shape.rank);
    tiling.set_usedCoreNum(groups);
    tiling.set_ubSize(static_cast<uint32_t>(ubSize));
    tiling.set_l1Size(static_cast<uint32_t>(l1Size));
    tiling.set_l0ASize(static_cast<uint32_t>(l0ASize));
    tiling.set_l0BSize(static_cast<uint32_t>(l0BSize));
    tiling.set_l0CSize(static_cast<uint32_t>(l0CSize));
    tiling.set_scale(static_cast<float>(*scale));
    tiling.set_lowerBound(*lowerBound);
    tiling.set_hasInitialState(context->GetOptionalInputDesc(INPUT_INITIAL_STATE_IDX) != nullptr);
    tiling.set_isVarLen(varlen);
    tiling.set_safeGate(*safeGate);
    tiling.set_inputSequenceMajor(shape.sequenceMajor);
    tiling.set_useGateInKernel(*useGate);
    tiling.set_hasALog(context->GetOptionalInputDesc(INPUT_A_LOG_IDX) != nullptr);
    tiling.set_hasDtBias(context->GetOptionalInputDesc(INPUT_DT_BIAS_IDX) != nullptr);
    tiling.set_storeFinalState(HasOutput(context, OUTPUT_FINAL_STATE_IDX));
    tiling.set_storeGk(HasOutput(context, OUTPUT_GK_IDX));
    tiling.set_storeW(HasOutput(context, OUTPUT_W_IDX));
    tiling.set_storeU(HasOutput(context, OUTPUT_U_IDX));
    tiling.set_storeQG(HasOutput(context, OUTPUT_QG_IDX));
    tiling.set_storeKg(HasOutput(context, OUTPUT_KG_IDX));
    tiling.set_storeVNew(HasOutput(context, OUTPUT_V_NEW_IDX));
    tiling.set_storeH(HasOutput(context, OUTPUT_H_IDX));
    const uint64_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint64_t>(*chunk));
    if (tilingKey == INVALID_TILING_KEY) {
        ReportInvalidChunkSize(opName, *chunk);
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(groups);
    context->SetTilingKey(tilingKey);
    context->SetScheduleMode(BATCH_MODE);
    context->GetWorkspaceSizes(1)[0] = workspace.Size() + libBytes;
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4ChunkKdaFwd(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkKdaFwd).Tiling(Tiling4ChunkKdaFwd).TilingParse<ChunkKdaFwdCompileInfo>(TilingPrepare4ChunkKdaFwd);
} // namespace optiling
