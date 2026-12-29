/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_chunk_kda_fwd.h"
#include "chunk_kda_fwd.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transpose.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "log/log.h"

using namespace op;

namespace {
constexpr const char* API_NAME = "aclnnChunkKdaFwd";
constexpr int64_t MAX_KDA_K_DIM = 128;
constexpr int64_t MAX_KDA_HEAD_NUM = 128;

enum class KdaFwdLayout {
    BSND,
    BNSD,
    TND,
    NTD,
};

struct ChunkKdaFwdParams {
    const aclTensor* q = nullptr;
    const aclTensor* k = nullptr;
    const aclTensor* v = nullptr;
    const aclTensor* g = nullptr;
    const aclTensor* beta = nullptr;
    const aclTensor* aLogOptional = nullptr;
    const aclTensor* dtBiasOptional = nullptr;
    const aclTensor* initialStateOptional = nullptr;
    const aclIntArray* cuSeqlensOptional = nullptr;
    const aclIntArray* chunkIndicesOptional = nullptr;
    const char* layout = "BSND";
    double scale = 1.0;
    int64_t chunkSize = 64;
    bool safeGate = false;
    double lowerBound = -5.0;
    bool useGateInKernel = false;
    bool stateVFirst = false;
    const aclTensor* attnOut = nullptr;
    const aclTensor* finalStateOut = nullptr;
    const aclTensor* gkOut = nullptr;
    const aclTensor* aqkOut = nullptr;
    const aclTensor* akkOut = nullptr;
    const aclTensor* wOut = nullptr;
    const aclTensor* uOut = nullptr;
    const aclTensor* qgOut = nullptr;
    const aclTensor* kgOut = nullptr;
    const aclTensor* vNewOut = nullptr;
    const aclTensor* hOut = nullptr;
};

struct KdaShapeInfo {
    bool isRank3 = false;
    int64_t batch = 0;
    int64_t seqlen = 0;
    int64_t hNum = 0;
    int64_t hvNum = 0;
    int64_t kDim = 0;
    int64_t vDim = 0;
    int64_t seqNum = 0;
    int64_t totalChunks = 0;
};

op::Shape MakeShape(std::initializer_list<int64_t> dims)
{
    op::Shape shape;
    for (int64_t dim : dims) {
        shape.AppendDim(dim);
    }
    return shape;
}

const aclTensor* TransposeView(const aclTensor* input, const std::vector<int64_t>& perm, aclOpExecutor* executor)
{
    const aclIntArray* permArray = executor->AllocIntArray(perm.data(), perm.size());
    if (permArray == nullptr) {
        return nullptr;
    }
    const aclTensor* transposed = l0op::Transpose(input, permArray, executor);
    if (transposed == nullptr) {
        return nullptr;
    }
    const aclTensor* materialized = l0op::Contiguous(transposed, executor);
    if (materialized == nullptr) {
        return nullptr;
    }
    const aclTensor* reshaped = l0op::Reshape(materialized, transposed->GetViewShape(), executor);
    if (reshaped == nullptr) {
        return nullptr;
    }
    reshaped->SetStorageShape(reshaped->GetViewShape());
    reshaped->SetOriginalShape(reshaped->GetViewShape());
    return reshaped;
}

const aclTensor* TransposeLastTwoView(const aclTensor* input, aclOpExecutor* executor)
{
    const size_t rank = input->GetViewShape().GetDimNum();
    std::vector<int64_t> perm(rank);
    for (size_t idx = 0; idx < rank; ++idx) {
        perm[idx] = static_cast<int64_t>(idx);
    }
    std::swap(perm[rank - 2], perm[rank - 1]);
    return TransposeView(input, perm, executor);
}

static int64_t Dim(const aclTensor* tensor, size_t idx)
{
    return tensor->GetViewShape().GetDim(idx);
}

static size_t Rank(const aclTensor* tensor)
{
    return tensor->GetViewShape().GetDimNum();
}

static bool SameShape(const aclTensor* lhs, const aclTensor* rhs)
{
    if (lhs == nullptr || rhs == nullptr || Rank(lhs) != Rank(rhs)) {
        return false;
    }
    for (size_t idx = 0; idx < Rank(lhs); ++idx) {
        if (Dim(lhs, idx) != Dim(rhs, idx)) {
            return false;
        }
    }
    return true;
}

bool HasShape(const aclTensor* tensor, std::initializer_list<int64_t> expected)
{
    if (tensor == nullptr || Rank(tensor) != expected.size()) {
        return false;
    }
    size_t idx = 0;
    for (int64_t dim : expected) {
        if (Dim(tensor, idx++) != dim) {
            return false;
        }
    }
    return true;
}

std::string FormatShape(const aclTensor* tensor)
{
    return op::ToString(tensor->GetViewShape()).GetString();
}

std::string FormatExpectedShape(std::initializer_list<int64_t> expected)
{
    std::string result = "[";
    bool first = true;
    for (int64_t dim : expected) {
        if (!first) {
            result += ", ";
        }
        result += std::to_string(dim);
        first = false;
    }
    result += "]";
    return result;
}

std::string FormatDtype(DataType dtype)
{
    return op::ToString(dtype).GetString();
}

aclnnStatus CheckTensorRank(const aclTensor* tensor, const char* name, size_t expectedRank, const char* layoutName)
{
    const size_t actualRank = Rank(tensor);
    OP_CHECK(actualRank == expectedRank,
             OP_LOGE_FOR_INVALID_SHAPEDIM(API_NAME, name, std::to_string(actualRank) + "D",
                                          std::to_string(expectedRank) + "D (for layout " + layoutName + ")"),
             return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckTensorShape(const aclTensor* tensor, const char* name, std::initializer_list<int64_t> expected)
{
    OP_CHECK(HasShape(tensor, expected),
             OP_LOGE_FOR_INVALID_SHAPE(API_NAME, name, FormatShape(tensor), FormatExpectedShape(expected)),
             return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckTensorDtype(const aclTensor* tensor, const char* name, DataType expectedDtype)
{
    const DataType actualDtype = tensor->GetDataType();
    OP_CHECK(actualDtype == expectedDtype,
             OP_LOGE_FOR_INVALID_DTYPE(API_NAME, name, FormatDtype(actualDtype), FormatDtype(expectedDtype)),
             return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus MakeContiguous(const aclTensor*& tensor, aclOpExecutor* executor)
{
    if (tensor == nullptr) {
        return ACLNN_SUCCESS;
    }
    tensor = l0op::Contiguous(tensor, executor);
    CHECK_RET(tensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

static aclnnStatus ParseLayout(const char* layout, KdaFwdLayout& parsed)
{
    OP_CHECK(layout != nullptr,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "layout", "nullptr", "uppercase BSND, BNSD, TND or NTD"),
             return ACLNN_ERR_PARAM_INVALID);
    if (std::strcmp(layout, "BSND") == 0) {
        parsed = KdaFwdLayout::BSND;
    } else if (std::strcmp(layout, "BNSD") == 0) {
        parsed = KdaFwdLayout::BNSD;
    } else if (std::strcmp(layout, "TND") == 0) {
        parsed = KdaFwdLayout::TND;
    } else if (std::strcmp(layout, "NTD") == 0) {
        parsed = KdaFwdLayout::NTD;
    } else {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "layout", layout, "uppercase BSND, BNSD, TND or NTD");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckCuSeqlens(const aclIntArray* cuSeqlens, int64_t seqlen, size_t tokenAxis)
{
    if (cuSeqlens == nullptr) {
        return ACLNN_SUCCESS;
    }
    OP_CHECK(cuSeqlens->Size() >= 2,
             OP_LOGE_FOR_INVALID_LISTSIZE_WITH_REASON(API_NAME, "cuSeqlensOptional", std::to_string(cuSeqlens->Size()),
                                                      "must have at least 2 elements ([0, ..., total_tokens])"),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK((*cuSeqlens)[0] == 0,
             OP_LOGE_FOR_INVALID_VALUE(API_NAME, "cuSeqlensOptional[0]", std::to_string((*cuSeqlens)[0]), "0"),
             return ACLNN_ERR_PARAM_INVALID);
    const size_t lastIdx = cuSeqlens->Size() - 1;
    OP_CHECK((*cuSeqlens)[lastIdx] == seqlen,
             OP_LOGE_FOR_INVALID_VALUE(API_NAME, "cuSeqlensOptional[" + std::to_string(lastIdx) + "]",
                                       std::to_string((*cuSeqlens)[lastIdx]),
                                       std::to_string(seqlen) + " (q.shape[" + std::to_string(tokenAxis) + "])"),
             return ACLNN_ERR_PARAM_INVALID);
    for (size_t idx = 0; idx + 1 < cuSeqlens->Size(); ++idx) {
        OP_CHECK(
            (*cuSeqlens)[idx] <= (*cuSeqlens)[idx + 1],
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                API_NAME,
                "cuSeqlensOptional[" + std::to_string(idx) + "], cuSeqlensOptional[" + std::to_string(idx + 1) + "]",
                std::to_string((*cuSeqlens)[idx]) + ", " + std::to_string((*cuSeqlens)[idx + 1]),
                "cuSeqlensOptional must be nondecreasing"),
            return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

int64_t CountChunks(const aclIntArray* cuSeqlens, int64_t seqlen, int64_t chunkSize)
{
    if (cuSeqlens == nullptr) {
        return (seqlen + chunkSize - 1) / chunkSize;
    }
    int64_t chunks = 0;
    for (size_t idx = 0; idx + 1 < cuSeqlens->Size(); ++idx) {
        chunks += ((*cuSeqlens)[idx + 1] - (*cuSeqlens)[idx] + chunkSize - 1) / chunkSize;
    }
    return chunks;
}

aclnnStatus CheckChunkIndices(const aclIntArray* chunkIndices, const aclIntArray* cuSeqlens, int64_t totalChunks,
                              int64_t chunkSize)
{
    if (chunkIndices == nullptr) {
        return ACLNN_SUCCESS;
    }
    OP_CHECK(cuSeqlens != nullptr,
             OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(API_NAME, "chunkIndicesOptional",
                                                      "chunkIndicesOptional requires cuSeqlensOptional"),
             return ACLNN_ERR_PARAM_INVALID);
    const size_t expectedSize = static_cast<size_t>(totalChunks) * 2;
    OP_CHECK(chunkIndices->Size() == expectedSize,
             OP_LOGE_FOR_INVALID_LISTSIZE(API_NAME, "chunkIndicesOptional", std::to_string(chunkIndices->Size()),
                                          std::to_string(expectedSize) + " (2 * totalChunks)"),
             return ACLNN_ERR_PARAM_INVALID);
    size_t offset = 0;
    for (size_t seq = 0; seq + 1 < cuSeqlens->Size(); ++seq) {
        const int64_t length = (*cuSeqlens)[seq + 1] - (*cuSeqlens)[seq];
        const int64_t chunks = (length + chunkSize - 1) / chunkSize;
        for (int64_t chunk = 0; chunk < chunks; ++chunk) {
            OP_CHECK((*chunkIndices)[offset] == static_cast<int64_t>(seq) && (*chunkIndices)[offset + 1] == chunk,
                     OP_LOGE_FOR_INVALID_VALUE(API_NAME, "chunkIndicesOptional[" + std::to_string(offset / 2) + "]",
                                               "(" + std::to_string((*chunkIndices)[offset]) + ", " +
                                                   std::to_string((*chunkIndices)[offset + 1]) + ")",
                                               "(" + std::to_string(seq) + ", " + std::to_string(chunk) +
                                                   ") in canonical sequence-major order"),
                     return ACLNN_ERR_PARAM_INVALID);
            offset += 2;
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckInputLayoutShapes(const ChunkKdaFwdParams& params, KdaFwdLayout layout, const KdaShapeInfo& info)
{
    const bool seqMajor = (layout == KdaFwdLayout::BSND || layout == KdaFwdLayout::TND);
    const int64_t axis0 = seqMajor ? info.seqlen : info.hvNum;
    const int64_t axis1 = seqMajor ? info.hvNum : info.seqlen;
    if (info.isRank3) {
        if (CheckTensorShape(params.v, "v", {axis0, axis1, info.vDim}) != ACLNN_SUCCESS ||
            CheckTensorShape(params.g, "g", {axis0, axis1, info.kDim}) != ACLNN_SUCCESS ||
            CheckTensorShape(params.beta, "beta", {axis0, axis1}) != ACLNN_SUCCESS) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        return ACLNN_SUCCESS;
    }
    if (CheckTensorShape(params.v, "v", {info.batch, axis0, axis1, info.vDim}) != ACLNN_SUCCESS ||
        CheckTensorShape(params.g, "g", {info.batch, axis0, axis1, info.kDim}) != ACLNN_SUCCESS ||
        CheckTensorShape(params.beta, "beta", {info.batch, axis0, axis1}) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus ResolveShapeInfo(const ChunkKdaFwdParams& params, KdaFwdLayout layout, KdaShapeInfo& info)
{
    info.isRank3 = layout == KdaFwdLayout::TND || layout == KdaFwdLayout::NTD;
    const size_t tensorRank = info.isRank3 ? 3 : 4;
    const size_t betaRank = info.isRank3 ? 2 : 3;
    if (CheckTensorRank(params.q, "q", tensorRank, params.layout) != ACLNN_SUCCESS ||
        CheckTensorRank(params.k, "k", tensorRank, params.layout) != ACLNN_SUCCESS ||
        CheckTensorRank(params.v, "v", tensorRank, params.layout) != ACLNN_SUCCESS ||
        CheckTensorRank(params.g, "g", tensorRank, params.layout) != ACLNN_SUCCESS ||
        CheckTensorRank(params.beta, "beta", betaRank, params.layout) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    OP_CHECK(SameShape(params.q, params.k),
             OP_LOGE_FOR_INVALID_SHAPE(API_NAME, "k", FormatShape(params.k),
                                       FormatShape(params.q) + " (must match q shape)"),
             return ACLNN_ERR_PARAM_INVALID);

    const bool seqMajor = (layout == KdaFwdLayout::BSND || layout == KdaFwdLayout::TND);
    const size_t baseAxis = info.isRank3 ? 0 : 1;
    const size_t tokenAxis = baseAxis + (seqMajor ? 0 : 1);
    const size_t headAxis = baseAxis + (seqMajor ? 1 : 0);
    const size_t dimAxis = tensorRank - 1;
    info.batch = info.isRank3 ? 1 : Dim(params.q, 0);
    info.seqlen = Dim(params.q, tokenAxis);
    info.hNum = Dim(params.q, headAxis);
    info.kDim = Dim(params.q, dimAxis);
    info.hvNum = Dim(params.v, headAxis);
    info.vDim = Dim(params.v, dimAxis);
    if (CheckInputLayoutShapes(params, layout, info) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    info.seqNum =
        params.cuSeqlensOptional == nullptr ? info.batch : static_cast<int64_t>(params.cuSeqlensOptional->Size()) - 1;
    info.totalChunks = CountChunks(params.cuSeqlensOptional, info.seqlen, params.chunkSize);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckDtypes(const ChunkKdaFwdParams& params)
{
    const DataType dataType = params.q->GetDataType();
    OP_CHECK(dataType == DataType::DT_FLOAT16 || dataType == DataType::DT_BF16,
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(API_NAME, "q", FormatDtype(dataType), "FLOAT16, BFLOAT16"),
             return ACLNN_ERR_PARAM_INVALID);
    if (CheckTensorDtype(params.k, "k", dataType) != ACLNN_SUCCESS ||
        CheckTensorDtype(params.v, "v", dataType) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const DataType gateType = params.g->GetDataType();
    OP_CHECK(gateType == DataType::DT_FLOAT || gateType == DataType::DT_BF16,
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(API_NAME, "g", FormatDtype(gateType), "FLOAT, BFLOAT16"),
             return ACLNN_ERR_PARAM_INVALID);
    const DataType betaType = params.beta->GetDataType();
    OP_CHECK(betaType == DataType::DT_FLOAT || betaType == DataType::DT_BF16,
             OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(API_NAME, "beta", FormatDtype(betaType), "FLOAT, BFLOAT16"),
             return ACLNN_ERR_PARAM_INVALID);
    if (params.aLogOptional != nullptr &&
        CheckTensorDtype(params.aLogOptional, "aLogOptional", DataType::DT_FLOAT) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.dtBiasOptional != nullptr &&
        CheckTensorDtype(params.dtBiasOptional, "dtBiasOptional", DataType::DT_FLOAT) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.initialStateOptional != nullptr &&
        CheckTensorDtype(params.initialStateOptional, "initialStateOptional", DataType::DT_FLOAT) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckStateShape(const aclTensor* state, const char* name, const KdaShapeInfo& info, bool stateVFirst)
{
    if (state == nullptr) {
        return ACLNN_SUCCESS;
    }
    return stateVFirst ? CheckTensorShape(state, name, {info.seqNum, info.hvNum, info.vDim, info.kDim}) :
                         CheckTensorShape(state, name, {info.seqNum, info.hvNum, info.kDim, info.vDim});
}

aclnnStatus CheckHeadMajorOutput(const aclTensor* tensor, const char* name, const KdaShapeInfo& info, int64_t lastDim,
                                 DataType expectedDtype, bool optional)
{
    if (tensor == nullptr) {
        return optional ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID;
    }
    const aclnnStatus shapeStatus = info.isRank3 ?
                                        CheckTensorShape(tensor, name, {info.hvNum, info.seqlen, lastDim}) :
                                        CheckTensorShape(tensor, name, {info.batch, info.hvNum, info.seqlen, lastDim});
    if (shapeStatus != ACLNN_SUCCESS || CheckTensorDtype(tensor, name, expectedDtype) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckStateAndHOutputs(const ChunkKdaFwdParams& params, const KdaShapeInfo& info, DataType dataType)
{
    if (params.hOut != nullptr) {
        const int64_t d0 = params.stateVFirst ? info.vDim : info.kDim;
        const int64_t d1 = params.stateVFirst ? info.kDim : info.vDim;
        const aclnnStatus hShapeStatus =
            info.isRank3 ? CheckTensorShape(params.hOut, "hOut", {info.totalChunks, info.hvNum, d0, d1}) :
                           CheckTensorShape(params.hOut, "hOut", {info.batch, info.totalChunks, info.hvNum, d0, d1});
        if (hShapeStatus != ACLNN_SUCCESS || CheckTensorDtype(params.hOut, "hOut", dataType) != ACLNN_SUCCESS) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    if (CheckStateShape(params.finalStateOut, "finalStateOut", info, params.stateVFirst) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.finalStateOut != nullptr &&
        CheckTensorDtype(params.finalStateOut, "finalStateOut", DataType::DT_FLOAT) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckOutputShapes(const ChunkKdaFwdParams& params, const KdaShapeInfo& info)
{
    struct OutputSpec {
        const aclTensor* tensor;
        const char* name;
        int64_t lastDim;
        DataType dtype;
        bool optional;
    };
    const DataType dataType = params.q->GetDataType();
    const aclnnStatus attnShapeStatus =
        info.isRank3 ? CheckTensorShape(params.attnOut, "attnOut", {info.seqlen, info.hvNum, info.vDim}) :
                       CheckTensorShape(params.attnOut, "attnOut", {info.batch, info.seqlen, info.hvNum, info.vDim});
    if (attnShapeStatus != ACLNN_SUCCESS || CheckTensorDtype(params.attnOut, "attnOut", dataType) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const OutputSpec headMajorOutputs[] = {
        {params.gkOut, "gkOut", info.kDim, DataType::DT_FLOAT, true},
        {params.aqkOut, "aqkOut", params.chunkSize, dataType, false},
        {params.akkOut, "akkOut", params.chunkSize, dataType, false},
        {params.wOut, "wOut", info.kDim, dataType, true},
        {params.qgOut, "qgOut", info.kDim, dataType, true},
        {params.kgOut, "kgOut", info.kDim, dataType, true},
        {params.uOut, "uOut", info.vDim, dataType, true},
        {params.vNewOut, "vNewOut", info.vDim, dataType, true},
    };
    for (const auto& output : headMajorOutputs) {
        if (CheckHeadMajorOutput(output.tensor, output.name, info, output.lastDim, output.dtype, output.optional) !=
            ACLNN_SUCCESS) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return CheckStateAndHOutputs(params, info, dataType);
}

aclnnStatus CheckParams(const ChunkKdaFwdParams& params, KdaFwdLayout& layout, KdaShapeInfo& info)
{
    OP_CHECK(params.q != nullptr, OP_LOGE_WITH_INVALID_INPUT(API_NAME, "q"), return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(params.k != nullptr, OP_LOGE_WITH_INVALID_INPUT(API_NAME, "k"), return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(params.v != nullptr, OP_LOGE_WITH_INVALID_INPUT(API_NAME, "v"), return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(params.g != nullptr, OP_LOGE_WITH_INVALID_INPUT(API_NAME, "g"), return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(params.beta != nullptr, OP_LOGE_WITH_INVALID_INPUT(API_NAME, "beta"), return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(params.attnOut != nullptr, OP_LOGE_WITH_INVALID_INPUT(API_NAME, "attnOut"),
             return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(params.aqkOut != nullptr, OP_LOGE_WITH_INVALID_INPUT(API_NAME, "aqkOut"), return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(params.akkOut != nullptr, OP_LOGE_WITH_INVALID_INPUT(API_NAME, "akkOut"), return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(
        params.chunkSize == 64 || params.chunkSize == 128,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "chunkSize", std::to_string(params.chunkSize), "64 or 128"),
        return ACLNN_ERR_PARAM_INVALID);
    if (ParseLayout(params.layout, layout) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (ResolveShapeInfo(params, layout, info) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    const size_t headAxis = layout == KdaFwdLayout::NTD ? 0 : (layout == KdaFwdLayout::BSND ? 2 : 1);
    const size_t tokenAxis = layout == KdaFwdLayout::TND ? 0 : (layout == KdaFwdLayout::BNSD ? 2 : 1);
    const size_t dimAxis = info.isRank3 ? 2 : 3;
    const std::string qHeadAxisName = "q.shape[" + std::to_string(headAxis) + "]";
    const std::string vHeadAxisName = "v.shape[" + std::to_string(headAxis) + "]";
    const std::string qDimAxisName = "q.shape[" + std::to_string(dimAxis) + "]";
    const std::string vDimAxisName = "v.shape[" + std::to_string(dimAxis) + "]";
    OP_CHECK(info.hNum > 0 && info.hvNum >= info.hNum && info.hvNum % info.hNum == 0,
             OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(API_NAME, qHeadAxisName + ", " + vHeadAxisName,
                                                    std::to_string(info.hNum) + ", " + std::to_string(info.hvNum),
                                                    "expected 0 < " + qHeadAxisName + " <= " + vHeadAxisName + " and " +
                                                        vHeadAxisName + " % " + qHeadAxisName + " == 0"),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(info.hNum <= MAX_KDA_HEAD_NUM && info.hvNum <= MAX_KDA_HEAD_NUM,
             OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                 API_NAME, qHeadAxisName + ", " + vHeadAxisName,
                 std::to_string(info.hNum) + ", " + std::to_string(info.hvNum),
                 "expected " + qHeadAxisName + " <= 128 and " + vHeadAxisName + " <= 128"),
             return ACLNN_ERR_PARAM_INVALID);
    const bool validKDim = info.kDim >= 16 && info.kDim <= MAX_KDA_K_DIM && info.kDim % 16 == 0;
    const bool validVDim = info.vDim >= 16 && info.vDim <= MAX_KDA_K_DIM && info.vDim % 16 == 0;
    OP_CHECK(
        validKDim && validVDim,
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            API_NAME, qDimAxisName + ", " + vDimAxisName, std::to_string(info.kDim) + ", " + std::to_string(info.vDim),
            qDimAxisName + " and " + vDimAxisName + " must each be multiples of 16 in [16, 128]"),
        return ACLNN_ERR_PARAM_INVALID);
    if (CheckDtypes(params) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (CheckCuSeqlens(params.cuSeqlensOptional, info.seqlen, tokenAxis) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    OP_CHECK(params.cuSeqlensOptional == nullptr || info.isRank3 || info.batch == 1,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                 API_NAME, "q.shape[0]", std::to_string(info.batch),
                 "q.shape[0] must be 1 for 4D varlen input when cuSeqlensOptional is provided"),
             return ACLNN_ERR_PARAM_INVALID);
    if (CheckChunkIndices(params.chunkIndicesOptional, params.cuSeqlensOptional, info.totalChunks, params.chunkSize) !=
        ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (CheckStateShape(params.initialStateOptional, "initialStateOptional", info, params.stateVFirst) !=
        ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.useGateInKernel) {
        OP_CHECK(params.aLogOptional != nullptr, OP_LOGE_WITH_INVALID_INPUT(API_NAME, "aLogOptional"),
                 return ACLNN_ERR_PARAM_NULLPTR);
        if (CheckTensorShape(params.aLogOptional, "aLogOptional", {info.hvNum}) != ACLNN_SUCCESS) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (params.dtBiasOptional != nullptr &&
            CheckTensorShape(params.dtBiasOptional, "dtBiasOptional", {info.hvNum * info.kDim}) != ACLNN_SUCCESS) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (params.safeGate) {
            OP_CHECK(
                params.lowerBound >= -5.0 && params.lowerBound < 0.0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(API_NAME, "lowerBound", std::to_string(params.lowerBound),
                                                      "expected [-5, 0) when safeGate and useGateInKernel are true"),
                return ACLNN_ERR_PARAM_INVALID);
        }
    }
    if (CheckOutputShapes(params, info) != ACLNN_SUCCESS) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus ContiguousInputs(ChunkKdaFwdParams& params, aclOpExecutor* executor)
{
    if (MakeContiguous(params.q, executor) != ACLNN_SUCCESS || MakeContiguous(params.k, executor) != ACLNN_SUCCESS ||
        MakeContiguous(params.v, executor) != ACLNN_SUCCESS || MakeContiguous(params.g, executor) != ACLNN_SUCCESS ||
        MakeContiguous(params.beta, executor) != ACLNN_SUCCESS ||
        MakeContiguous(params.aLogOptional, executor) != ACLNN_SUCCESS ||
        MakeContiguous(params.dtBiasOptional, executor) != ACLNN_SUCCESS ||
        MakeContiguous(params.initialStateOptional, executor) != ACLNN_SUCCESS) {
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

const aclTensor* AllocTensor(aclOpExecutor* executor, const op::Shape& shape, DataType dtype)
{
    return executor->AllocTensor(shape, dtype, Format::FORMAT_ND);
}

const aclTensor* AsRank4(const aclTensor* tensor, const op::Shape& shape, aclOpExecutor* executor)
{
    return l0op::Reshape(tensor, shape, executor);
}

struct OutputBinding {
    const aclTensor* userOut = nullptr;
    const aclTensor* computeOut = nullptr;
    bool needsViewCopy = false;
};

aclnnStatus PrepareDirectOutput(const aclTensor* userOut, const op::Shape& computeShape4,
                                const op::Shape& placeholderShape, DataType dtype, bool isRank3,
                                aclOpExecutor* executor, OutputBinding& binding)
{
    binding.userOut = userOut;
    binding.needsViewCopy = false;
    if (userOut == nullptr) {
        binding.computeOut = AllocTensor(executor, placeholderShape, dtype);
    } else if (!IsContiguous(userOut)) {
        binding.computeOut = AllocTensor(executor, computeShape4, dtype);
        binding.needsViewCopy = true;
    } else if (isRank3) {
        binding.computeOut = AsRank4(userOut, computeShape4, executor);
    } else {
        binding.computeOut = userOut;
    }
    CHECK_RET(binding.computeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus CommitDirectOutput(const OutputBinding& binding, const aclTensor* resultTensor, bool isRank3,
                               aclOpExecutor* executor)
{
    if (!binding.needsViewCopy) {
        return ACLNN_SUCCESS;
    }
    const aclTensor* source = resultTensor;
    if (isRank3) {
        source = l0op::Reshape(source, binding.userOut->GetViewShape(), executor);
        CHECK_RET(source != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    CHECK_RET(l0op::ViewCopy(source, binding.userOut, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnChunkKdaFwdGetWorkspaceSize(const aclTensor* q, const aclTensor* k, const aclTensor* v,
                                             const aclTensor* g, const aclTensor* beta, const aclTensor* aLogOptional,
                                             const aclTensor* dtBiasOptional, const aclTensor* initialStateOptional,
                                             const aclIntArray* cuSeqlensOptional,
                                             const aclIntArray* chunkIndicesOptional, const char* layout, double scale,
                                             int64_t chunkSize, bool safeGate, double lowerBound, bool useGateInKernel,
                                             bool stateVFirst, const aclTensor* attnOut, const aclTensor* finalStateOut,
                                             const aclTensor* gkOut, const aclTensor* aqkOut, const aclTensor* akkOut,
                                             const aclTensor* wOut, const aclTensor* uOut, const aclTensor* qgOut,
                                             const aclTensor* kgOut, const aclTensor* vNewOut, const aclTensor* hOut,
                                             uint64_t* workspaceSize, aclOpExecutor** executor)
{
    ChunkKdaFwdParams params{q,
                             k,
                             v,
                             g,
                             beta,
                             aLogOptional,
                             dtBiasOptional,
                             initialStateOptional,
                             cuSeqlensOptional,
                             chunkIndicesOptional,
                             layout,
                             scale,
                             chunkSize,
                             safeGate,
                             lowerBound,
                             useGateInKernel,
                             stateVFirst,
                             attnOut,
                             finalStateOut,
                             gkOut,
                             aqkOut,
                             akkOut,
                             wOut,
                             uOut,
                             qgOut,
                             kgOut,
                             vNewOut,
                             hOut};
    L2_DFX_PHASE_1(
        aclnnChunkKdaFwd,
        DFX_IN(q, k, v, g, beta, aLogOptional, dtBiasOptional, initialStateOptional, cuSeqlensOptional,
               chunkIndicesOptional, layout, scale, chunkSize, safeGate, lowerBound, useGateInKernel, stateVFirst),
        DFX_OUT(attnOut, finalStateOut, gkOut, aqkOut, akkOut, wOut, uOut, qgOut, kgOut, vNewOut, hOut));

    OP_CHECK(workspaceSize != nullptr, OP_LOGE_WITH_INVALID_INPUT(API_NAME, "workspaceSize"),
             return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(executor != nullptr, OP_LOGE_WITH_INVALID_INPUT(API_NAME, "executor"), return ACLNN_ERR_PARAM_NULLPTR);
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto executorPtr = uniqueExecutor.get();
    KdaFwdLayout parsedLayout = KdaFwdLayout::BSND;
    KdaShapeInfo info;
    const aclnnStatus ret = CheckParams(params, parsedLayout, info);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    const aclnnStatus contiguousRet = ContiguousInputs(params, executorPtr);
    if (contiguousRet != ACLNN_SUCCESS) {
        return contiguousRet;
    }

    const aclTensor* qHead = params.q;
    const aclTensor* kHead = params.k;
    const aclTensor* vHead = params.v;
    const aclTensor* gHead = params.g;
    const aclTensor* betaHead = params.beta;
    const bool inputSequenceMajor = parsedLayout == KdaFwdLayout::BSND || parsedLayout == KdaFwdLayout::TND;
    if (parsedLayout == KdaFwdLayout::BSND) {
        // beta is small and its scalar-per-token rows are not DMA friendly in
        // sequence-major form. Keep only this lightweight transpose.
        betaHead = TransposeView(params.beta, {0, 2, 1}, executorPtr);
    } else if (parsedLayout == KdaFwdLayout::TND) {
        // q/k/v/g are consumed directly in sequence-major form by the kernel
        // (equivalent to BSND with batch=1); only transpose lightweight beta.
        betaHead = TransposeView(params.beta, {1, 0}, executorPtr);
    }
    CHECK_RET(qHead != nullptr && kHead != nullptr && vHead != nullptr && gHead != nullptr && betaHead != nullptr,
              ACLNN_ERR_INNER_NULLPTR);

    if (info.isRank3) {
        if (parsedLayout == KdaFwdLayout::TND) {
            qHead = AsRank4(qHead, MakeShape({1, info.seqlen, info.hNum, info.kDim}), executorPtr);
            kHead = AsRank4(kHead, MakeShape({1, info.seqlen, info.hNum, info.kDim}), executorPtr);
            vHead = AsRank4(vHead, MakeShape({1, info.seqlen, info.hvNum, info.vDim}), executorPtr);
            gHead = AsRank4(gHead, MakeShape({1, info.seqlen, info.hvNum, info.kDim}), executorPtr);
        } else {
            qHead = AsRank4(qHead, MakeShape({1, info.hNum, info.seqlen, info.kDim}), executorPtr);
            kHead = AsRank4(kHead, MakeShape({1, info.hNum, info.seqlen, info.kDim}), executorPtr);
            vHead = AsRank4(vHead, MakeShape({1, info.hvNum, info.seqlen, info.vDim}), executorPtr);
            gHead = AsRank4(gHead, MakeShape({1, info.hvNum, info.seqlen, info.kDim}), executorPtr);
        }
        betaHead = AsRank4(betaHead, MakeShape({1, info.hvNum, info.seqlen}), executorPtr);
        CHECK_RET(qHead != nullptr && kHead != nullptr && vHead != nullptr && gHead != nullptr && betaHead != nullptr,
                  ACLNN_ERR_INNER_NULLPTR);
    }

    const op::Shape attnShape4 = MakeShape({info.batch, info.seqlen, info.hvNum, info.vDim});
    const op::Shape gkShape4 = MakeShape({info.batch, info.hvNum, info.seqlen, info.kDim});
    const op::Shape matrixShape4 = MakeShape({info.batch, info.hvNum, info.seqlen, params.chunkSize});
    const op::Shape kShape4 = MakeShape({info.batch, info.hvNum, info.seqlen, info.kDim});
    const op::Shape vShape4 = MakeShape({info.batch, info.hvNum, info.seqlen, info.vDim});
    const op::Shape hShape5 = MakeShape({info.batch, info.hvNum, info.totalChunks, info.kDim, info.vDim});
    const op::Shape stateShape4 = MakeShape({info.seqNum, info.hvNum, info.kDim, info.vDim});
    const op::Shape placeholderShape = MakeShape({1});
    const DataType qDtype = params.q->GetDataType();

    OutputBinding attnBinding;
    OutputBinding gkBinding;
    OutputBinding aqkBinding;
    OutputBinding akkBinding;
    OutputBinding wBinding;
    OutputBinding uBinding;
    OutputBinding qgBinding;
    OutputBinding kgBinding;
    OutputBinding vNewBinding;
    if (PrepareDirectOutput(params.attnOut, attnShape4, placeholderShape, qDtype, info.isRank3, executorPtr,
                            attnBinding) != ACLNN_SUCCESS ||
        PrepareDirectOutput(params.gkOut, gkShape4, placeholderShape, DataType::DT_FLOAT, info.isRank3, executorPtr,
                            gkBinding) != ACLNN_SUCCESS ||
        PrepareDirectOutput(params.aqkOut, matrixShape4, matrixShape4, qDtype, info.isRank3, executorPtr, aqkBinding) !=
            ACLNN_SUCCESS ||
        PrepareDirectOutput(params.akkOut, matrixShape4, matrixShape4, qDtype, info.isRank3, executorPtr, akkBinding) !=
            ACLNN_SUCCESS ||
        PrepareDirectOutput(params.wOut, kShape4, placeholderShape, qDtype, info.isRank3, executorPtr, wBinding) !=
            ACLNN_SUCCESS ||
        PrepareDirectOutput(params.uOut, vShape4, placeholderShape, qDtype, info.isRank3, executorPtr, uBinding) !=
            ACLNN_SUCCESS ||
        PrepareDirectOutput(params.qgOut, kShape4, placeholderShape, qDtype, info.isRank3, executorPtr, qgBinding) !=
            ACLNN_SUCCESS ||
        PrepareDirectOutput(params.kgOut, kShape4, placeholderShape, qDtype, info.isRank3, executorPtr, kgBinding) !=
            ACLNN_SUCCESS ||
        PrepareDirectOutput(params.vNewOut, vShape4, placeholderShape, qDtype, info.isRank3, executorPtr,
                            vNewBinding) != ACLNN_SUCCESS) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    const aclTensor* hCompute = AllocTensor(executorPtr, params.hOut == nullptr ? placeholderShape : hShape5, qDtype);
    CHECK_RET(hCompute != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* initialStateCompute = params.initialStateOptional;
    if (params.stateVFirst && initialStateCompute != nullptr) {
        initialStateCompute = TransposeLastTwoView(initialStateCompute, executorPtr);
        CHECK_RET(initialStateCompute != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    const bool outputFinalState = params.finalStateOut != nullptr;
    const aclTensor* finalStateCompute =
        AllocTensor(executorPtr, outputFinalState ? stateShape4 : placeholderShape, DataType::DT_FLOAT);
    CHECK_RET(finalStateCompute != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto result = l0op::KdaChunkForward(
        qHead, kHead, vHead, gHead, betaHead, params.aLogOptional, params.dtBiasOptional, initialStateCompute,
        params.cuSeqlensOptional, params.chunkIndicesOptional, params.scale, params.chunkSize, params.safeGate,
        inputSequenceMajor, params.useGateInKernel, params.lowerBound, attnBinding.computeOut, finalStateCompute,
        gkBinding.computeOut, aqkBinding.computeOut, akkBinding.computeOut, wBinding.computeOut, uBinding.computeOut,
        qgBinding.computeOut, kgBinding.computeOut, vNewBinding.computeOut, hCompute, executorPtr);
    for (const aclTensor* tensor : result) {
        CHECK_RET(tensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (CommitDirectOutput(attnBinding, result[0], info.isRank3, executorPtr) != ACLNN_SUCCESS ||
        CommitDirectOutput(gkBinding, result[2], info.isRank3, executorPtr) != ACLNN_SUCCESS ||
        CommitDirectOutput(aqkBinding, result[3], info.isRank3, executorPtr) != ACLNN_SUCCESS ||
        CommitDirectOutput(akkBinding, result[4], info.isRank3, executorPtr) != ACLNN_SUCCESS ||
        CommitDirectOutput(wBinding, result[5], info.isRank3, executorPtr) != ACLNN_SUCCESS ||
        CommitDirectOutput(uBinding, result[6], info.isRank3, executorPtr) != ACLNN_SUCCESS ||
        CommitDirectOutput(qgBinding, result[7], info.isRank3, executorPtr) != ACLNN_SUCCESS ||
        CommitDirectOutput(kgBinding, result[8], info.isRank3, executorPtr) != ACLNN_SUCCESS ||
        CommitDirectOutput(vNewBinding, result[9], info.isRank3, executorPtr) != ACLNN_SUCCESS) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    if (outputFinalState) {
        const aclTensor* finalStateResult = result[1];
        if (params.stateVFirst) {
            finalStateResult = TransposeLastTwoView(finalStateResult, executorPtr);
            CHECK_RET(finalStateResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
        CHECK_RET(l0op::ViewCopy(finalStateResult, params.finalStateOut, executorPtr) != nullptr,
                  ACLNN_ERR_INNER_NULLPTR);
    }
    if (params.hOut != nullptr) {
        const aclTensor* hResult = result[10];
        if (info.isRank3) {
            const op::Shape hShape4 = MakeShape({info.hvNum, info.totalChunks, info.kDim, info.vDim});
            hResult = l0op::Reshape(hResult, hShape4, executorPtr);
            CHECK_RET(hResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
            const std::vector<int64_t> hPerm4 =
                params.stateVFirst ? std::vector<int64_t>{1, 0, 3, 2} : std::vector<int64_t>{1, 0, 2, 3};
            hResult = TransposeView(hResult, hPerm4, executorPtr);
        } else {
            const std::vector<int64_t> hPerm5 =
                params.stateVFirst ? std::vector<int64_t>{0, 2, 1, 4, 3} : std::vector<int64_t>{0, 2, 1, 3, 4};
            hResult = TransposeView(hResult, hPerm5, executorPtr);
        }
        CHECK_RET(hResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        CHECK_RET(l0op::ViewCopy(hResult, params.hOut, executorPtr) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnChunkKdaFwd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnChunkKdaFwd);
    const auto ret = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(ret, "ChunkKdaFwd launch failed, ret=%d.", ret);
        return ACLNN_ERR_INNER;
    }
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
