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
 * \file sparse_lightning_indexer_grad_kl_loss_tiling_general_regbase.cpp
 * \brief
 */

#include "../../op_kernel/arch92/sparse_lightning_indexer_grad_kl_loss_batch_loss_arch92.h"
#include "sparse_lightning_indexer_grad_kl_loss_tiling_general_arch92_regbase.h"
#include "op_host/tiling_templates_registry.h"
#include <tiling/tiling_api.h>
#include <string>

using namespace ge;
using namespace AscendC;

namespace optiling {

static const int64_t PING_PONG_VALUE = 2L;
static const int64_t GM_ALIGN = 512;
static const int32_t FRACTAL_NUM = 16L;
static constexpr size_t WORK_SPACE_RESERVE_SIZE = 16 * 1024 * 1024;
static constexpr size_t SIZE_1 = 1;
static constexpr size_t SIZE_128 = 128;
static constexpr size_t SIZE_256 = 256;
static const uint64_t DIM_NUM_0 = 0;
static const uint64_t DIM_NUM_1 = 1;
static const uint64_t DIM_NUM_2 = 2;
static const uint64_t DIM_NUM_3 = 3;

static constexpr uint32_t BUFFER_SIZE_BYTE_1K = 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_2K = 2 * 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_8K = 8 * 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_32K = 32 * 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_33K = 33 * 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_128K = 128 * 1024;
static constexpr uint32_t BUFFER_SIZE_BYTE_512K = 512 * 1024;

static constexpr uint32_t NQUERY_SIZE_8 = 8;
static constexpr uint32_t NQUERY_SIZE_16 = 16;
static constexpr uint32_t NQUERY_SIZE_32 = 32;
static constexpr uint32_t NQUERY_SIZE_48 = 48;
static constexpr uint32_t NQUERY_SIZE_64 = 64;
static constexpr uint32_t NQUERY_SIZE_128 = 128;

static constexpr uint32_t NQUERYINDEX_SIZE_8 = 8;
static constexpr uint32_t NQUERYINDEX_SIZE_16 = 16;
static constexpr uint32_t NQUERYINDEX_SIZE_24 = 24;
static constexpr uint32_t NQUERYINDEX_SIZE_32 = 32;
static constexpr uint32_t NQUERYINDEX_SIZE_64 = 64;

static constexpr uint32_t N2_SIZE_1 = 1;
static constexpr uint32_t D_SIZE_512 = 512;
static constexpr uint32_t DINDEX_SIZE_128 = 128;
static constexpr uint32_t DROPE_SIZE_64 = 64;
static constexpr uint32_t TOPK_SIZE_2048 = 2048;
static constexpr int64_t MAX_HELPER_KV_LENGTH = 512;
static constexpr int64_t SPARSE_MODE_SIZE_3 = 3;

template <typename T>
static auto AlignUp(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    if (num1 < 0) {
        return -(-num1 / num2) * num2;
    }
    return (num1 + num2 - 1) / num2 * num2;
}

template <typename T>
static auto AlignDown(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    return num1 / num2 * num2;
}

template <typename T>
static auto CeilDivision(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    return (num1 + num2 - 1) / num2;
}

template <typename T>
static auto CeilDiv(const T n1, const T n2) -> T
{
    if (n1 == 0) {
        return 0;
    }
    return (n2 != 0) ? (((n1 - 1) / n2) + 1) : n1;
}

template <typename T>
static auto CalcTailSize(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    T mod = num1 % num2;
    return mod != 0 ? mod : num2;
}

// 比较维度数值与输入是否能够对应
ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::CheckOutPut()
{
    auto queryIndexShape = context_->GetInputShape(QUERY_INDEX_INPUT_INDEX)->GetStorageShape();
    auto keyIndexShape = context_->GetInputShape(KEY_INDEX_INPUT_INDEX)->GetStorageShape();
    auto weightsShape = context_->GetInputShape(WEIGHT_INPUT_INDEX)->GetStorageShape();
    auto dQueryIndexShape = context_->GetOutputShape(D_QUERY_INDEX_OUTPUT_INDEX)->GetStorageShape();
    auto dkeyIndexShape = context_->GetOutputShape(D_KEY_INDEX_OUTPUT_INDEX)->GetStorageShape();
    auto dWeightsShape = context_->GetOutputShape(D_WEIGHTS_OUTPUT_INDEX)->GetStorageShape();

    {
        auto qIdxDimNum = queryIndexShape.GetDimNum();
        if (qIdxDimNum != dQueryIndexShape.GetDimNum() ||
            queryIndexShape.GetDim(DIM_NUM_0) != dQueryIndexShape.GetDim(DIM_NUM_0) ||
            queryIndexShape.GetDim(DIM_NUM_1) != dQueryIndexShape.GetDim(DIM_NUM_1) ||
            (qIdxDimNum > DIM_NUM_2 && queryIndexShape.GetDim(DIM_NUM_2) != dQueryIndexShape.GetDim(DIM_NUM_2)) ||
            (qIdxDimNum > DIM_NUM_3 && queryIndexShape.GetDim(DIM_NUM_3) != dQueryIndexShape.GetDim(DIM_NUM_3))) {
            OP_LOGE_FOR_INVALID_SHAPE(opName, "d_query_index", Ops::Base::ToString(dQueryIndexShape).c_str(),
                                      Ops::Base::ToString(queryIndexShape).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    {
        auto kIdxDimNum = keyIndexShape.GetDimNum();
        if (kIdxDimNum != dkeyIndexShape.GetDimNum() ||
            keyIndexShape.GetDim(DIM_NUM_0) != dkeyIndexShape.GetDim(DIM_NUM_0) ||
            keyIndexShape.GetDim(DIM_NUM_1) != dkeyIndexShape.GetDim(DIM_NUM_1) ||
            (kIdxDimNum > DIM_NUM_2 && keyIndexShape.GetDim(DIM_NUM_2) != dkeyIndexShape.GetDim(DIM_NUM_2)) ||
            (kIdxDimNum > DIM_NUM_3 && keyIndexShape.GetDim(DIM_NUM_3) != dkeyIndexShape.GetDim(DIM_NUM_3))) {
            OP_LOGE_FOR_INVALID_SHAPE(opName, "d_key_index", Ops::Base::ToString(dkeyIndexShape).c_str(),
                                      Ops::Base::ToString(keyIndexShape).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    {
        auto wDimNum = weightsShape.GetDimNum();
        if (wDimNum != dWeightsShape.GetDimNum() || weightsShape.GetDim(DIM_NUM_0) != dWeightsShape.GetDim(DIM_NUM_0) ||
            weightsShape.GetDim(DIM_NUM_1) != dWeightsShape.GetDim(DIM_NUM_1) ||
            (wDimNum > DIM_NUM_2 && weightsShape.GetDim(DIM_NUM_2) != dWeightsShape.GetDim(DIM_NUM_2))) {
            OP_LOGE_FOR_INVALID_SHAPE(opName, "d_weights", Ops::Base::ToString(dWeightsShape).c_str(),
                                      Ops::Base::ToString(weightsShape).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::CheckContext()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "attributes"), return ge::GRAPH_FAILED);
    size_t idx = 0;
    // 输入属性参数验证
    auto scaleValuePtr = attrs->GetAttrPointer<float>(idx++);
    auto inputLayoutPtr = attrs->GetAttrPointer<char>(idx++);
    auto sparseModePtr = attrs->GetAttrPointer<int64_t>(idx++);
    // idx++跳过pretoken和nexttoken
    idx++;
    idx++;
    size_t* workspaces = context_->GetWorkspaceSizes(1);

    OP_CHECK_IF(scaleValuePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "scale_value"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputLayoutPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "layout"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(sparseModePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "sparse_mode"), return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);

    // 输入shape验证
    auto queryShape = context_->GetInputShape(QUERY_INPUT_INDEX);
    auto keyShape = context_->GetInputShape(KEY_INPUT_INDEX);
    auto queryIndexShape = context_->GetInputShape(QUERY_INDEX_INPUT_INDEX);
    auto keyIndexShape = context_->GetInputShape(KEY_INDEX_INPUT_INDEX);
    auto weightsShape = context_->GetInputShape(WEIGHT_INPUT_INDEX);
    auto sparseIndicesShape = context_->GetInputShape(SPARSE_INDICES_INPUT_INDEX);
    auto softmaxMaxShape = context_->GetInputShape(SOFTMAX_MAX_INPUT_INDEX);
    auto softmaxSumShape = context_->GetInputShape(SOFTMAX_SUM_INPUT_INDEX);
    // 输出shape验证
    auto dQueryIndexShape = context_->GetOutputShape(D_QUERY_INDEX_OUTPUT_INDEX);
    auto dkeyIndexShape = context_->GetOutputShape(D_KEY_INDEX_OUTPUT_INDEX);
    auto dWeightsShape = context_->GetOutputShape(D_WEIGHTS_OUTPUT_INDEX);
    auto lossShape = context_->GetOutputShape(LOSS_OUTPUT_INDEX);

    OP_CHECK_IF(queryShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "query"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(keyShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "key"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(queryIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "query_index"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(keyIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "key_index"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(weightsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "weights"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(sparseIndicesShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "sparse_indices"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(softmaxMaxShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "softmax_max"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(softmaxSumShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "softmax_sum"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dQueryIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "d_query_index"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dkeyIndexShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "d_key_index"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dWeightsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "d_weights"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(lossShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "loss"), return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData()->GetData());

    if (lossShape->GetStorageShape().GetShapeSize() != SIZE_1) {
        OP_LOGE_FOR_INVALID_SHAPE(opName, "loss", Ops::Base::ToString(lossShape->GetStorageShape()).c_str(), "[1]");
        return GRAPH_FAILED;
    } else if (lossShape->GetStorageShape().GetDim(DIM_NUM_0) != SIZE_1) {
        OP_LOGE_FOR_INVALID_SHAPE(opName, "loss", Ops::Base::ToString(lossShape->GetStorageShape()).c_str(), "[1]");
        return GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

bool SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::AnalyzeAttrs()
{
    auto attrs = context_->GetAttrs();
    size_t idx = 0;
    auto scaleValuePtr = attrs->GetAttrPointer<float>(idx++);
    auto inputLayoutPtr = attrs->GetAttrPointer<char>(idx++);
    auto sparseModePtr = attrs->GetAttrPointer<int64_t>(idx++);
    // idx++跳过pretoken和nexttoken
    idx++;
    idx++;
    scaleValue = *scaleValuePtr;
    inputLayout = inputLayoutPtr;
    sparseMode = *sparseModePtr;
    deterministic = (context_->GetDeterministic() == 1);

    OP_CHECK_IF(sparseMode != SPARSE_MODE_SIZE_3,
                OP_LOGE_FOR_INVALID_VALUE(opName, "sparse_mode", std::to_string(sparseMode).c_str(), "3"),
                return false);
    OP_CHECK_IF(strcmp(inputLayout, "TND") != 0 && strcmp(inputLayout, "BSND") != 0,
                OP_LOGE_FOR_INVALID_FORMAT(opName, "layout", inputLayout, "TND or BSND"), return false);
    OP_LOGD(context_, "attrs: scaleValue[%f] input_layout[%s] sparse_mode[%ld].", scaleValue, inputLayout, sparseMode);

    if (CheckOutPut() == ge::GRAPH_FAILED) {
        return false;
    }
    return true;
}

void SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::GetActualSeqLenData(int64_t inputIdx,
                                                                                  std::vector<int64_t>& res,
                                                                                  int64_t& actualLen) const
{
    auto actualSeqLenTensor = context_->GetOptionalInputTensor(inputIdx);
    if (actualSeqLenTensor == nullptr) {
        OP_LOGW(context_, "[%s]actualSeqLenTensor is null pointer", templateName);
        return;
    }
    auto& actualSeqLenShape = actualSeqLenTensor->GetShape().GetStorageShape();
    if (actualSeqLenShape.GetDimNum() != 1 || actualSeqLenShape.GetDim(0) <= 0) {
        OP_LOGW(context_, "[%s]actualSeqLenShape must be a non-empty one-dimensional tensor", templateName);
        return;
    }
    /* Get Data from tensor. */
    const int64_t* value = actualSeqLenTensor->GetData<int64_t>();
    if (value == nullptr) {
        OP_LOGW(context_, "[%s]actualSeqLenTensor data is null pointer", templateName);
        return;
    }
    int64_t seqLen = actualSeqLenShape.GetDim(0);
    try {
        res.reserve(seqLen);
    } catch (...) {
        OPS_REPORT_VECTOR_INNER_ERR(opName, "Init actual_seq_len failed, array is too long.");
        return;
    }
    res.emplace_back(value[0]);
    actualLen++;
    for (int64_t i = 1; i < seqLen; ++i) {
        auto qLen = value[i] - value[i - 1]; // value[i]代表偏移位置的索引
        qLen = qLen < 0 ? 0 : qLen;
        res.emplace_back(qLen);
        actualLen++;
    }
}

bool SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::AnalyzeDimLayout(
    const gert::Shape& queryShape, const gert::Shape& keyShape, const gert::Shape& queryIndexShape,
    const gert::Shape& topKShape, size_t layoutLen, const gert::Shape& queryRopeShape, const gert::Shape& keyRopeShape)
{
    // dRopeSize的确定，有queryRopeShape 和 keyRopeShape
    if (layoutLen == 3UL) {
        if (inputLayout[0] == 'T' && inputLayout[1] == 'N' && inputLayout[2] == 'D') {
            int64_t actualSeqQLen = 0;
            int64_t actualSeqKLen = 0;
            int64_t t1Size = queryShape.GetDim(0); // TND只有三个数值 T:0 N:1 D:2
            int64_t t2Size = keyShape.GetDim(0);
            this->t1Size = t1Size;
            this->t2Size = t2Size;
            actualSeqLenData.clear();
            actualSeqLenKData.clear();
            GetActualSeqLenData(ACTUAL_SEQ_LENGTHS_QUERY_INPUT_INDEX, actualSeqLenData, actualSeqQLen);
            GetActualSeqLenData(ACTUAL_SEQ_LENGTHS_KEY_INPUT_INDEX, actualSeqLenKData, actualSeqKLen);
            OP_CHECK_IF(actualSeqLenData.empty() || actualSeqLenKData.empty(),
                        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                            opName, "actual_seq_lengths_query, actual_seq_lengths_key",
                            "TND layout requires non-empty actual sequence length data for query and key"),
                        return false);
            OP_CHECK_IF(actualSeqQLen != actualSeqKLen,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            opName, "actual_seq_lengths_query, actual_seq_lengths_key",
                            (std::to_string(actualSeqQLen) + ", " + std::to_string(actualSeqKLen)).c_str(),
                            "Query and key actual sequence lengths must have the same number of elements"),
                        return false);
            // 校验actualQ 对应每一个元素是否大于 actualK ，大于则拦截
            for (int i = 0; i < actualSeqQLen; i++) {
                OP_CHECK_IF(
                    actualSeqLenData[i] > actualSeqLenKData[i],
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        opName, "actual_seq_lengths_query, actual_seq_lengths_key",
                        (std::to_string(actualSeqLenData[i]) + ", " + std::to_string(actualSeqLenKData[i])).c_str(),
                        "Each query actual sequence length must not exceed the corresponding key actual sequence "
                        "length"),
                    return false);
            }
            bSize = actualSeqQLen;
            accumS1 = std::accumulate(actualSeqLenData.begin(), actualSeqLenData.begin() + actualSeqQLen, 0LL);
            accumS2 = std::accumulate(actualSeqLenKData.begin(), actualSeqLenKData.begin() + actualSeqKLen, 0LL);
            OP_CHECK_IF(t1Size < accumS1 || t2Size < accumS2,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "query, key",
                            Ops::Base::ToString(std::vector<const gert::Shape*>{&queryShape, &keyShape}).c_str(),
                            "Query and key T dimensions must cover the sum of actual sequence lengths"),
                        return false);
            realT1Size = accumS1;
            maxS1Val = *std::max_element(actualSeqLenData.begin(), actualSeqLenData.end());
            maxS2Val = *std::max_element(actualSeqLenKData.begin(), actualSeqLenKData.end());
            s1Size = maxS1Val;
            s2Size = maxS2Val;
            OP_CHECK_IF(s1Size > s2Size || t1Size > t2Size || accumS1 > accumS2,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "query, key",
                            Ops::Base::ToString(std::vector<const gert::Shape*>{&queryShape, &keyShape}).c_str(),
                            "Query sequence lengths must not exceed key sequence lengths"),
                        return false);
            n2Size = keyShape.GetDim(1);
            OP_CHECK_IF(n2Size == 0,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key", Ops::Base::ToString(keyShape).c_str(),
                                                              "The key head count N2 must be positive"),
                        return false);
            gSizeQuery = queryShape.GetDim(1) / n2Size;
            gSizeQueryIndex = queryIndexShape.GetDim(1) / n2Size;
            dSizeQuery = queryShape.GetDim(2);
            dSizeQueryIndex = queryIndexShape.GetDim(2);
            kSize = topKShape.GetDim(2);
            OP_CHECK_IF(
                kSize > BUFFER_SIZE_BYTE_8K || kSize % BUFFER_SIZE_BYTE_1K > 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "sparse_indices", Ops::Base::ToString(topKShape).c_str(),
                                                      "topK must be <= 8192 and an integer multiple of 1024"),
                return false);
            topKRange = (kSize <= BUFFER_SIZE_BYTE_2K) ? TopKRangeRegbase::RANGE_0_2K : TopKRangeRegbase::RANGE_2K_8K;
            OP_CHECK_IF((gSizeQuery == NQUERY_SIZE_48 && gSizeQueryIndex != NQUERYINDEX_SIZE_24) ||
                            (gSizeQueryIndex == NQUERYINDEX_SIZE_24 && gSizeQuery != NQUERY_SIZE_48),
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "query, query_index",
                            Ops::Base::ToString(std::vector<const gert::Shape*>{&queryShape, &queryIndexShape}).c_str(),
                            "gSizeQuery=48 and gSizeQueryIndex=24 must appear together as pair (48, 24)"),
                        return false);
            if (hasRope) {
                dQueryRopeSize = queryRopeShape.GetDim(2);
                dKeyRopeSize = keyRopeShape.GetDim(2);
            }
            sliGradkllossBaseParams_->set_t1Size(t1Size);
            sliGradkllossBaseParams_->set_t2Size(t2Size);
            OP_LOGD(context_, "TND dim: T1[%ld] actual[%ld] pad[%ld], T2[%ld] actual[%ld] pad[%ld], aiv cores=%u",
                    t1Size, accumS1, t1Size - accumS1, t2Size, accumS2, t2Size - accumS2, aivNum);
            tilingData->baseParams.set_layoutType(static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_TND));
            tilingKeyLayout = LayoutTypeRegbase::LAYOUT_TND;
        }
    } else if (layoutLen == 4UL) {
        if (inputLayout[0] == 'B' && inputLayout[1] == 'S' && inputLayout[2] == 'N' && inputLayout[3] == 'D') {
            bSize = queryShape.GetDim(0);
            s1Size = queryShape.GetDim(1);
            s2Size = keyShape.GetDim(1);
            n2Size = keyShape.GetDim(2);
            OP_CHECK_IF(s1Size > s2Size,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "query, key",
                            Ops::Base::ToString(std::vector<const gert::Shape*>{&queryShape, &keyShape}).c_str(),
                            "Query sequence length S1 must not exceed key sequence length S2"),
                        return false);
            OP_CHECK_IF(n2Size == 0,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key", Ops::Base::ToString(keyShape).c_str(),
                                                              "The key head count N2 must be positive"),
                        return false);
            gSizeQuery = queryShape.GetDim(2) / n2Size;
            gSizeQueryIndex = queryIndexShape.GetDim(2) / n2Size;
            dSizeQuery = queryShape.GetDim(3);
            dSizeQueryIndex = queryIndexShape.GetDim(3);
            kSize = topKShape.GetDim(3);
            OP_CHECK_IF(
                kSize > BUFFER_SIZE_BYTE_8K || kSize % BUFFER_SIZE_BYTE_1K > 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "sparse_indices", Ops::Base::ToString(topKShape).c_str(),
                                                      "topK must be <= 8192 and an integer multiple of 1024"),
                return false);
            topKRange = (kSize <= BUFFER_SIZE_BYTE_2K) ? TopKRangeRegbase::RANGE_0_2K : TopKRangeRegbase::RANGE_2K_8K;
            OP_CHECK_IF((gSizeQuery == NQUERY_SIZE_48 && gSizeQueryIndex != NQUERYINDEX_SIZE_24) ||
                            (gSizeQueryIndex == NQUERYINDEX_SIZE_24 && gSizeQuery != NQUERY_SIZE_48),
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "query, query_index",
                            Ops::Base::ToString(std::vector<const gert::Shape*>{&queryShape, &queryIndexShape}).c_str(),
                            "gSizeQuery=48 and gSizeQueryIndex=24 must appear together as pair (48, 24)"),
                        return false);
            if (hasRope) {
                dQueryRopeSize = queryRopeShape.GetDim(3);
                dKeyRopeSize = keyRopeShape.GetDim(3);
            }
            tilingData->baseParams.set_layoutType(static_cast<uint8_t>(LayoutTypeRegbase::LAYOUT_BSND));
            tilingKeyLayout = LayoutTypeRegbase::LAYOUT_BSND;
        }
    } else {
        return false;
    }

    return true;
}

// 对每一个输入参数的变量类型进行对比校验
bool SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::AnalyzeDtype()
{
    // 对8个必须输入的参数进行参数类型判断
    // 输入空指针校验
    auto queryDesc = context_->GetInputDesc(QUERY_INPUT_INDEX);
    auto keyDesc = context_->GetInputDesc(KEY_INPUT_INDEX);
    auto queryIndexDesc = context_->GetInputDesc(QUERY_INDEX_INPUT_INDEX);
    auto keyIndexDesc = context_->GetInputDesc(KEY_INDEX_INPUT_INDEX);
    auto weightsDesc = context_->GetInputDesc(WEIGHT_INPUT_INDEX);
    auto sparseIndicesDesc = context_->GetInputDesc(SPARSE_INDICES_INPUT_INDEX);
    auto softmaxMaxDesc = context_->GetInputDesc(SOFTMAX_MAX_INPUT_INDEX);
    auto softmaxSumDesc = context_->GetInputDesc(SOFTMAX_SUM_INPUT_INDEX);
    OP_CHECK_IF(queryDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "query"), return false);
    OP_CHECK_IF(keyDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "key"), return false);
    OP_CHECK_IF(queryIndexDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "query_index"), return false);
    OP_CHECK_IF(keyIndexDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "key_index"), return false);
    OP_CHECK_IF(weightsDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "weights"), return false);
    OP_CHECK_IF(sparseIndicesDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "sparse_indices"), return false);
    OP_CHECK_IF(softmaxMaxDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "softmax_max"), return false);
    OP_CHECK_IF(softmaxSumDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "softmax_sum"), return false);

    // 以下5个为16类型保持一致
    auto queryDtype = queryDesc->GetDataType();
    auto keyDtype = keyDesc->GetDataType();
    auto queryIndexDtype = queryIndexDesc->GetDataType();
    auto keyIndexDtype = keyIndexDesc->GetDataType();
    auto weightsDtype = weightsDesc->GetDataType();

    // 以下3个为32类型
    auto sparseIndicesDtype = sparseIndicesDesc->GetDataType();
    auto softmaxMaxDtype = softmaxMaxDesc->GetDataType();
    auto softmaxSumDtype = softmaxSumDesc->GetDataType();

    bool same16 = false; // 判断输入为fp16或者部分16的是否一致
    bool same32 = false; // 判断输入为int32或者fp32的类型是否正确
    if (queryDtype == ge::DT_FLOAT16 && keyDtype == ge::DT_FLOAT16 && queryIndexDtype == ge::DT_FLOAT16 &&
        keyIndexDtype == ge::DT_FLOAT16 && (weightsDtype == ge::DT_FLOAT16 || weightsDtype == ge::DT_FLOAT)) {
        same16 = true;
    } else if (queryDtype == ge::DT_BF16 && keyDtype == ge::DT_BF16 && queryIndexDtype == ge::DT_BF16 &&
               keyIndexDtype == ge::DT_BF16 && (weightsDtype == ge::DT_BF16 || weightsDtype == ge::DT_FLOAT)) {
        same16 = true;
    } else {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            opName, "query, key, query_index, key_index, weights",
            (ge::TypeUtils::DataTypeToSerialString(queryDtype) + ", " +
             ge::TypeUtils::DataTypeToSerialString(keyDtype) + ", " +
             ge::TypeUtils::DataTypeToSerialString(queryIndexDtype) + ", " +
             ge::TypeUtils::DataTypeToSerialString(keyIndexDtype) + ", " +
             ge::TypeUtils::DataTypeToSerialString(weightsDtype))
                .c_str(),
            "query, key, query_index and key_index must all be FLOAT16 or BF16 and weights must match or be FLOAT32");
        same16 = false;
        return false;
    }
    if (sparseIndicesDtype == ge::DT_INT32 && softmaxMaxDtype == ge::DT_FLOAT && softmaxSumDtype == ge::DT_FLOAT) {
        same32 = true;
    } else {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            opName, "sparse_indices, softmax_max, softmax_sum",
            (ge::TypeUtils::DataTypeToSerialString(sparseIndicesDtype) + ", " +
             ge::TypeUtils::DataTypeToSerialString(softmaxMaxDtype) + ", " +
             ge::TypeUtils::DataTypeToSerialString(softmaxSumDtype))
                .c_str(),
            "sparse_indices must be INT32 and softmax_max/softmax_sum must be FLOAT32");
        same32 = false;
    }
    // 所有类型不满足返回false
    if (same16 == false || same32 == false) {
        return false;
    }
    OP_LOGW(context_, "InputDtype: queryDtype[%s], keyDtype[%s], queryIndexDtype[%s], keyIndexDtype[%s], \
            weightsDtype[%s].",
            ge::TypeUtils::DataTypeToSerialString(queryDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(keyDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(queryIndexDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(keyIndexDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(weightsDtype).c_str());
    OP_LOGW(context_, "sparseIndicesDtype[%s], softmaxMaxDtype[%s], softmaxSumDtype[%s].",
            ge::TypeUtils::DataTypeToSerialString(sparseIndicesDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(softmaxMaxDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(softmaxSumDtype).c_str());
    return true;
}

// 输入shape进行交叉验证，防止数据错误输入
bool SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::CrossShapeVerify(const gert::Shape& queryRopeShape,
                                                                               const gert::Shape& keyRopeShape)
{
    auto queryShape = context_->GetInputShape(QUERY_INPUT_INDEX)->GetStorageShape();
    auto keyShape = context_->GetInputShape(KEY_INPUT_INDEX)->GetStorageShape();
    auto queryIndexShape = context_->GetInputShape(QUERY_INDEX_INPUT_INDEX)->GetStorageShape();
    auto keyIndexShape = context_->GetInputShape(KEY_INDEX_INPUT_INDEX)->GetStorageShape();
    auto weightsShape = context_->GetInputShape(WEIGHT_INPUT_INDEX)->GetStorageShape();
    auto sparseIndicesShape = context_->GetInputShape(SPARSE_INDICES_INPUT_INDEX)->GetStorageShape();
    auto softmaxMaxShape = context_->GetInputShape(SOFTMAX_MAX_INPUT_INDEX)->GetStorageShape();
    auto softmaxSumShape = context_->GetInputShape(SOFTMAX_SUM_INPUT_INDEX)->GetStorageShape();
    // 校验sinks：若存在，须为1维且dim[0]=N1（query的N维度）
    auto sinksShape = context_->GetOptionalInputShape(SINKS_INPUT_INDEX);
    if (sinksShape != nullptr && sinksShape->GetStorageShape().GetDimNum() != 0) {
        auto& sinksStorageShape = sinksShape->GetStorageShape();
        int64_t n1Len = (inputLayout[0] == 'T' && inputLayout[1] == 'N' && inputLayout[2] == 'D') ?
                            queryShape.GetDim(DIM_NUM_1) :
                            queryShape.GetDim(DIM_NUM_2);
        OP_CHECK_IF(sinksStorageShape.GetDimNum() != DIM_NUM_1 || sinksStorageShape.GetDim(DIM_NUM_0) != n1Len,
                    OP_LOGE_FOR_INVALID_SHAPE(opName, "sinks", Ops::Base::ToString(sinksStorageShape).c_str(),
                                              ("[" + std::to_string(n1Len) + "]").c_str()),
                    return false);
    }
    // 下面数字对应shape输入位置
    if (inputLayout[0] == 'T' && inputLayout[1] == 'N' && inputLayout[2] == 'D') {
        int64_t t1Len = queryShape[0];
        int64_t n1Len = queryShape[1];
        int64_t n1indexLen = queryIndexShape[1];
        int64_t t2Len = keyShape[0];
        int64_t n2Len = keyShape[1];
        // 验证T1
        OP_CHECK_IF(
            queryIndexShape[0] != t1Len || weightsShape[0] != t1Len || softmaxMaxShape[1] != t1Len ||
                softmaxSumShape[1] != t1Len,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "query, query_index, weights, softmax_max, softmax_sum",
                Ops::Base::ToString(std::vector<const gert::Shape*>{&queryShape, &queryIndexShape, &weightsShape,
                                                                    &softmaxMaxShape, &softmaxSumShape})
                    .c_str(),
                "The T1 dimensions of query, query_index, weights, softmax_max and softmax_sum must match"),
            return false);
        // 验证N Query数字是否正确
        OP_CHECK_IF(queryShape[1] != NQUERY_SIZE_32 && queryShape[1] != NQUERY_SIZE_48 &&
                        queryShape[1] != NQUERY_SIZE_64 && queryShape[1] != NQUERY_SIZE_128,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "query", Ops::Base::ToString(queryShape).c_str(),
                                                          "The query head count N1 must be one of {32, 48, 64, 128}"),
                    return false);
        // 验证N Index数字是否正确
        OP_CHECK_IF(
            queryIndexShape[1] != NQUERYINDEX_SIZE_8 && queryIndexShape[1] != NQUERYINDEX_SIZE_16 &&
                queryIndexShape[1] != NQUERYINDEX_SIZE_24 && queryIndexShape[1] != NQUERYINDEX_SIZE_32 &&
                queryIndexShape[1] != NQUERYINDEX_SIZE_64,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "query_index", Ops::Base::ToString(queryIndexShape).c_str(),
                                                  "The query_index head count must be one of {8, 16, 24, 32, 64}"),
            return false);
        OP_CHECK_IF(weightsShape[1] != NQUERYINDEX_SIZE_8 && weightsShape[1] != NQUERYINDEX_SIZE_16 &&
                        weightsShape[1] != NQUERYINDEX_SIZE_24 && weightsShape[1] != NQUERYINDEX_SIZE_32 &&
                        weightsShape[1] != NQUERYINDEX_SIZE_64,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "weights", Ops::Base::ToString(weightsShape).c_str(),
                                                          "The weights head count must be one of {8, 16, 24, 32, 64}"),
                    return false);
        // 验证N Index
        OP_CHECK_IF(queryIndexShape[1] != weightsShape[1],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "query_index, weights",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &weightsShape}).c_str(),
                        "The head counts of query_index and weights must match"),
                    return false);
        // 验证T2
        OP_CHECK_IF(keyIndexShape[0] != keyShape[0],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "key, key_index",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&keyShape, &keyIndexShape}).c_str(),
                        "The T2 dimensions of key and key_index must match"),
                    return false);
        // 验证N2 数字是否正确
        OP_CHECK_IF(keyShape[1] != N2_SIZE_1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key", Ops::Base::ToString(keyShape).c_str(),
                                                          "The key head count N2 must be 1"),
                    return false);
        OP_CHECK_IF(
            keyIndexShape[1] != N2_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key_index", Ops::Base::ToString(keyIndexShape).c_str(),
                                                  "The key head count N2 must be 1"),
            return false);
        OP_CHECK_IF(
            softmaxMaxShape[0] != N2_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "softmax_max", Ops::Base::ToString(softmaxMaxShape).c_str(),
                                                  "The key head count N2 must be 1"),
            return false);
        OP_CHECK_IF(
            softmaxSumShape[0] != N2_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "softmax_sum", Ops::Base::ToString(softmaxSumShape).c_str(),
                                                  "The key head count N2 must be 1"),
            return false);
        // 验证N2
        OP_CHECK_IF(
            keyIndexShape[1] != keyShape[1] || softmaxMaxShape[0] != keyShape[1] || softmaxSumShape[0] != keyShape[1],
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "key, key_index, softmax_max, softmax_sum",
                Ops::Base::ToString(
                    std::vector<const gert::Shape*>{&keyShape, &keyIndexShape, &softmaxMaxShape, &softmaxSumShape})
                    .c_str(),
                "The key head count N2 of key, key_index, softmax_max and softmax_sum must match"),
            return false);
        // 验证D 数字是否正确
        OP_CHECK_IF(queryShape[2] != D_SIZE_512,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "query", Ops::Base::ToString(queryShape).c_str(),
                                                          "The head dimension D of query must be 512"),
                    return false);
        OP_CHECK_IF(keyShape[2] != D_SIZE_512,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key", Ops::Base::ToString(keyShape).c_str(),
                                                          "The head dimension D of key must be 512"),
                    return false);
        OP_CHECK_IF(
            queryIndexShape[2] != DINDEX_SIZE_128,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "query_index", Ops::Base::ToString(queryIndexShape).c_str(),
                                                  "The head dimension D of query_index must be 128"),
            return false);
        OP_CHECK_IF(
            keyIndexShape[2] != DINDEX_SIZE_128,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key_index", Ops::Base::ToString(keyIndexShape).c_str(),
                                                  "The head dimension D of key_index must be 128"),
            return false);
        // 验证D
        OP_CHECK_IF(keyShape[2] != queryShape[2],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "query, key",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryShape, &keyShape}).c_str(),
                        "The head dimension D of query and key must match"),
                    return false);
        OP_CHECK_IF(queryIndexShape[2] != keyIndexShape[2],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "query_index, key_index",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &keyIndexShape}).c_str(),
                        "The head dimension D of query_index and key_index must match"),
                    return false);
        // 验证ROPE是否使能
        OP_CHECK_IF(hasRope == 0,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "query_rope, key_rope",
                                                             "query_rope and key_rope must be provided"),
                    return false);
        if (hasRope) {
            // 验证queryrope
            OP_CHECK_IF(queryRopeShape[0] != t1Len || queryRopeShape[1] != n1Len,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "query, query_rope",
                            Ops::Base::ToString(std::vector<const gert::Shape*>{&queryShape, &queryRopeShape}).c_str(),
                            "query_rope T1 and N1 dimensions must match query"),
                        return false);
            // 验证keyrope
            OP_CHECK_IF(keyRopeShape[0] != t2Len || keyRopeShape[1] != n2Len,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "key, key_rope",
                            Ops::Base::ToString(std::vector<const gert::Shape*>{&keyShape, &keyRopeShape}).c_str(),
                            "key_rope T2 and N2 dimensions must match key"),
                        return false);
            // 验证rope D 数字是否正确
            OP_CHECK_IF(
                queryRopeShape[2] != DROPE_SIZE_64,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "query_rope", Ops::Base::ToString(queryRopeShape).c_str(),
                                                      "The RoPE head dimension D must be 64"),
                return false);
            OP_CHECK_IF(
                keyRopeShape[2] != DROPE_SIZE_64,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key_rope", Ops::Base::ToString(keyRopeShape).c_str(),
                                                      "The RoPE head dimension D must be 64"),
                return false);
            // 验证rope D
            OP_CHECK_IF(
                queryRopeShape[2] != keyRopeShape[2],
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    opName, "query_rope, key_rope",
                    Ops::Base::ToString(std::vector<const gert::Shape*>{&queryRopeShape, &keyRopeShape}).c_str(),
                    "The RoPE head dimension D of query_rope and key_rope must match"),
                return false);
        }
    } else if (inputLayout[0] == 'B' && inputLayout[1] == 'S' && inputLayout[2] == 'N' && inputLayout[3] == 'D') {
        int64_t bLen = queryShape[0];
        int64_t s1Len = queryShape[1];
        int64_t n1Len = queryShape[2];
        int64_t n1indexLen = queryIndexShape[2];
        int64_t s2Len = keyShape[1];
        int64_t n2Len = keyShape[2];

        // 验证B
        OP_CHECK_IF(queryIndexShape[0] != bLen || weightsShape[0] != bLen || softmaxMaxShape[0] != bLen ||
                        softmaxSumShape[0] != bLen || keyShape[0] != bLen || keyIndexShape[0] != bLen ||
                        sparseIndicesShape[0] != bLen,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "query, key, query_index, key_index, weights, softmax_max, softmax_sum, sparse_indices",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{
                                                &queryShape, &keyShape, &queryIndexShape, &keyIndexShape, &weightsShape,
                                                &softmaxMaxShape, &softmaxSumShape, &sparseIndicesShape})
                            .c_str(),
                        "The batch size B must match across all inputs"),
                    return false);
        // 验证s1
        OP_CHECK_IF(
            queryIndexShape[1] != s1Len || weightsShape[1] != s1Len || softmaxMaxShape[2] != s1Len ||
                softmaxSumShape[2] != s1Len,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "query, query_index, weights, softmax_max, softmax_sum",
                Ops::Base::ToString(std::vector<const gert::Shape*>{&queryShape, &queryIndexShape, &weightsShape,
                                                                    &softmaxMaxShape, &softmaxSumShape})
                    .c_str(),
                "The S1 dimensions of query, query_index, weights, softmax_max and softmax_sum must match"),
            return false);
        // 验证s2
        OP_CHECK_IF(keyIndexShape[1] != s2Len,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "key, key_index",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&keyShape, &keyIndexShape}).c_str(),
                        "The S2 dimensions of key and key_index must match"),
                    return false);
        // 验证N Query数字是否正确
        OP_CHECK_IF(queryShape[2] != NQUERY_SIZE_32 && queryShape[2] != NQUERY_SIZE_48 &&
                        queryShape[2] != NQUERY_SIZE_64 && queryShape[2] != NQUERY_SIZE_128,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "query", Ops::Base::ToString(queryShape).c_str(),
                                                          "The query head count N1 must be one of {32, 48, 64, 128}"),
                    return false);
        // 验证N Index数字是否正确
        OP_CHECK_IF(
            queryIndexShape[2] != NQUERYINDEX_SIZE_8 && queryIndexShape[2] != NQUERYINDEX_SIZE_16 &&
                queryIndexShape[2] != NQUERYINDEX_SIZE_24 && queryIndexShape[2] != NQUERYINDEX_SIZE_32 &&
                queryIndexShape[2] != NQUERYINDEX_SIZE_64,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "query_index", Ops::Base::ToString(queryIndexShape).c_str(),
                                                  "The query_index head count must be one of {8, 16, 24, 32, 64}"),
            return false);
        OP_CHECK_IF(weightsShape[2] != NQUERYINDEX_SIZE_8 && weightsShape[2] != NQUERYINDEX_SIZE_16 &&
                        weightsShape[2] != NQUERYINDEX_SIZE_24 && weightsShape[2] != NQUERYINDEX_SIZE_32 &&
                        weightsShape[2] != NQUERYINDEX_SIZE_64,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "weights", Ops::Base::ToString(weightsShape).c_str(),
                                                          "The weights head count must be one of {8, 16, 24, 32, 64}"),
                    return false);
        // 验证N Index
        OP_CHECK_IF(queryIndexShape[2] != weightsShape[2],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "query_index, weights",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &weightsShape}).c_str(),
                        "The head counts of query_index and weights must match"),
                    return false);
        // 验证N2 数字是否正确
        OP_CHECK_IF(keyShape[2] != N2_SIZE_1,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key", Ops::Base::ToString(keyShape).c_str(),
                                                          "The key head count N2 must be 1"),
                    return false);
        OP_CHECK_IF(
            keyIndexShape[2] != N2_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key_index", Ops::Base::ToString(keyIndexShape).c_str(),
                                                  "The key head count N2 must be 1"),
            return false);
        OP_CHECK_IF(
            softmaxMaxShape[1] != N2_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "softmax_max", Ops::Base::ToString(softmaxMaxShape).c_str(),
                                                  "The key head count N2 must be 1"),
            return false);
        OP_CHECK_IF(
            softmaxSumShape[1] != N2_SIZE_1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "softmax_sum", Ops::Base::ToString(softmaxSumShape).c_str(),
                                                  "The key head count N2 must be 1"),
            return false);
        // 验证N2
        OP_CHECK_IF(keyIndexShape[2] != n2Len || softmaxMaxShape[1] != n2Len || softmaxSumShape[1] != n2Len,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "key, key_index, softmax_max, softmax_sum",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&keyShape, &keyIndexShape, &softmaxMaxShape,
                                                                            &softmaxSumShape})
                            .c_str(),
                        "The key head count N2 of key, key_index, softmax_max and softmax_sum must match"),
                    return false);
        // 验证D 数字是否正确
        OP_CHECK_IF(queryShape[3] != D_SIZE_512,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "query", Ops::Base::ToString(queryShape).c_str(),
                                                          "The head dimension D of query must be 512"),
                    return false);
        OP_CHECK_IF(keyShape[3] != D_SIZE_512,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key", Ops::Base::ToString(keyShape).c_str(),
                                                          "The head dimension D of key must be 512"),
                    return false);
        OP_CHECK_IF(
            queryIndexShape[3] != DINDEX_SIZE_128,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "query_index", Ops::Base::ToString(queryIndexShape).c_str(),
                                                  "The head dimension D of query_index must be 128"),
            return false);
        OP_CHECK_IF(
            keyIndexShape[3] != DINDEX_SIZE_128,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key_index", Ops::Base::ToString(keyIndexShape).c_str(),
                                                  "The head dimension D of key_index must be 128"),
            return false);
        // 验证D
        OP_CHECK_IF(keyShape[3] != queryShape[3],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "query, key",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryShape, &keyShape}).c_str(),
                        "The head dimension D of query and key must match"),
                    return false);
        OP_CHECK_IF(queryIndexShape[3] != keyIndexShape[3],
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "query_index, key_index",
                        Ops::Base::ToString(std::vector<const gert::Shape*>{&queryIndexShape, &keyIndexShape}).c_str(),
                        "The head dimension D of query_index and key_index must match"),
                    return false);
        // 验证ROPE是否使能
        OP_CHECK_IF(hasRope == 0,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "query_rope, key_rope",
                                                             "query_rope and key_rope must be provided"),
                    return false);
        if (hasRope) {
            // 验证queryrope
            OP_CHECK_IF(queryRopeShape[0] != bLen || queryRopeShape[1] != s1Len || queryRopeShape[2] != n1Len,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "query, query_rope",
                            Ops::Base::ToString(std::vector<const gert::Shape*>{&queryShape, &queryRopeShape}).c_str(),
                            "query_rope B, S1 and N1 dimensions must match query"),
                        return false);
            // 验证keyrope
            OP_CHECK_IF(keyRopeShape[0] != bLen || keyRopeShape[1] != s2Len || keyRopeShape[2] != n2Len,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            opName, "key, key_rope",
                            Ops::Base::ToString(std::vector<const gert::Shape*>{&keyShape, &keyRopeShape}).c_str(),
                            "key_rope B, S2 and N2 dimensions must match key"),
                        return false);
            // 验证rope D 数字是否正确
            OP_CHECK_IF(
                queryRopeShape[3] != DROPE_SIZE_64,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "query_rope", Ops::Base::ToString(queryRopeShape).c_str(),
                                                      "The RoPE head dimension D must be 64"),
                return false);
            OP_CHECK_IF(
                keyRopeShape[3] != DROPE_SIZE_64,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key_rope", Ops::Base::ToString(keyRopeShape).c_str(),
                                                      "The RoPE head dimension D must be 64"),
                return false);
            // 验证rope D
            OP_CHECK_IF(
                queryRopeShape[3] != keyRopeShape[3],
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    opName, "query_rope, key_rope",
                    Ops::Base::ToString(std::vector<const gert::Shape*>{&queryRopeShape, &keyRopeShape}).c_str(),
                    "The RoPE head dimension D of query_rope and key_rope must match"),
                return false);
        }
    }
    return true;
}

bool SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::AnalyzeLayout()
{
    auto& queryShape = context_->GetInputShape(QUERY_INPUT_INDEX)->GetStorageShape();
    auto& keyShape = context_->GetInputShape(KEY_INPUT_INDEX)->GetStorageShape();
    auto& queryIndexShape = context_->GetInputShape(QUERY_INDEX_INPUT_INDEX)->GetStorageShape();
    auto& keyIndexShape = context_->GetInputShape(KEY_INDEX_INPUT_INDEX)->GetStorageShape();
    auto& topKShape = context_->GetInputShape(SPARSE_INDICES_INPUT_INDEX)->GetStorageShape();

    auto queryRope = context_->GetOptionalInputShape(QUERY_ROPE_INPUT_INDEX);
    bool hasQueryRope = queryRope != nullptr && queryRope->GetStorageShape().GetDimNum() != 0;
    auto keyRope = context_->GetOptionalInputShape(KEY_ROPE_INPUT_INDEX);
    bool hasKeyRope = keyRope != nullptr && keyRope->GetStorageShape().GetDimNum() != 0;
    if (hasQueryRope ^ hasKeyRope) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, "query_rope, key_rope",
                                                 "query_rope and key_rope must be present or absent together");
        return false;
    }
    // TND和BSND的dim位置不同来赋值
    hasRope = hasQueryRope && hasKeyRope;
    auto& queryRopeShape = queryRope->GetStorageShape();
    auto& keyRopeShape = keyRope->GetStorageShape();

    size_t layoutLen = strlen(inputLayout);
    OP_CHECK_IF(queryShape.GetDimNum() != layoutLen || keyShape.GetDimNum() != layoutLen ||
                    queryIndexShape.GetDimNum() != layoutLen || keyIndexShape.GetDimNum() != layoutLen,
                OP_LOGE_FOR_INVALID_SHAPEDIM(
                    opName, "query, key, query_index, key_index",
                    (std::to_string(queryShape.GetDimNum()) + ", " + std::to_string(keyShape.GetDimNum()) + ", " +
                     std::to_string(queryIndexShape.GetDimNum()) + ", " + std::to_string(keyIndexShape.GetDimNum()))
                        .c_str(),
                    std::to_string(layoutLen).c_str()),
                return false);
    OP_CHECK_IF(!CrossShapeVerify(queryRopeShape, keyRopeShape),
                OP_LOGE_WITHOUT_REPORT(opName, "CrossShapeVerify Failed"), return false);
    OP_CHECK_IF(
        !AnalyzeDimLayout(queryShape, keyShape, queryIndexShape, topKShape, layoutLen, queryRopeShape, keyRopeShape),
        OP_LOGE_WITHOUT_REPORT(opName, "Layout %s data analyze failed.", inputLayout), return false);
    OP_CHECK_IF(gSizeQuery == 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "query", Ops::Base::ToString(queryShape).c_str(),
                                                      "The query head count must be positive"),
                return false);
    OP_CHECK_IF(n2Size == 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "key", Ops::Base::ToString(keyShape).c_str(),
                                                      "The key head count must be positive"),
                return false);
    OP_CHECK_IF(dSizeQuery <= 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "query", Ops::Base::ToString(queryShape).c_str(),
                                                      "The query head dimension must be positive"),
                return false);

    auto sinksShape = context_->GetOptionalInputShape(SINKS_INPUT_INDEX);
    hasSink = (sinksShape != nullptr && sinksShape->GetStorageShape().GetDimNum() != 0);
    return true;
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        auto compileInfoPtr =
            reinterpret_cast<const SparseLightningIndexerGradKLLossCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(opName, "compileInfoPtr is null."), return ge::GRAPH_FAILED);
        aivNum = compileInfoPtr->aivNum;
        aicNum = compileInfoPtr->aicNum;
        aicoreParams_.ubSize = compileInfoPtr->ubSize;
        aicoreParams_.l1Size = compileInfoPtr->l1Size;
        aicoreParams_.l0cSize = compileInfoPtr->l0cSize;
        l2CacheSize = compileInfoPtr->l2CacheSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        aivNum = ascendcPlatform.GetCoreNumAiv();
        aicNum = ascendcPlatform.GetCoreNumAic();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, aicoreParams_.ubSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, aicoreParams_.l1Size);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, aicoreParams_.l0cSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2CacheSize);
    }
    OP_LOGI(context_, "get platform from compileInfo.aivNum(%u) aicNum(%u) ubSize(%lu) l1Size(%lu) l0cSize(%lu).",
            aivNum, aicNum, aicoreParams_.ubSize, aicoreParams_.l1Size, aicoreParams_.l0cSize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::GetShapeAttrsInfo()
{
    opName = context_->GetNodeName();
    OP_LOGD(opName, "TilingContext: %s.", GetTilingContextDebugStr().c_str());

    OP_CHECK_IF(CheckContext() != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(opName, "invalid context."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(!AnalyzeAttrs() || !AnalyzeDtype() || !AnalyzeLayout(),
                OP_LOGE_WITHOUT_REPORT(opName, "fail to analyze context info."), return ge::GRAPH_FAILED);
    // 将基本输入参数传给tilingdata
    sliGradkllossBaseParams_->set_bSize(bSize);
    sliGradkllossBaseParams_->set_n2Size(n2Size);
    sliGradkllossBaseParams_->set_gSizeQuery(gSizeQuery);
    sliGradkllossBaseParams_->set_gSizeQueryIndex(gSizeQueryIndex);
    sliGradkllossBaseParams_->set_s1Size(s1Size);
    sliGradkllossBaseParams_->set_s2Size(s2Size);
    sliGradkllossBaseParams_->set_dSizeQuery(dSizeQuery);
    sliGradkllossBaseParams_->set_dSizeQueryIndex(dSizeQueryIndex);
    sliGradkllossBaseParams_->set_kSize(kSize);
    sliGradkllossBaseParams_->set_sparseMode(sparseMode);
    sliGradkllossBaseParams_->set_scaleValue(scaleValue);

    OP_LOGW(context_,
            "INPUTPARAM bsize:[%d], n2Size:[%d], gSizeQuery:[%d], dSizeQueryIndex:[%d], s1Size:[%d], s2Size:[%d], "
            "dSizeQuery:[%d], dSizeQueryIndex:[%d], kSize:[%d], sparseMode:[%d], scaleValue:[%f] .",
            bSize, n2Size, gSizeQuery, gSizeQueryIndex, s1Size, s2Size, dSizeQuery, dSizeQueryIndex, kSize, sparseMode,
            scaleValue);
    return ge::GRAPH_SUCCESS;
}

int64_t SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::GetS2RealSize(int32_t sparseMode, int32_t s1Size,
                                                                               int32_t s2Size, int32_t s1Idx)
{
    int64_t s2RealSize = 0;
    // sparsemode = 3 的情形
    if (sparseMode == static_cast<int32_t>(slig::SparseMode::RIGHT_DOWN_CAUSAL)) {
        s2RealSize = static_cast<int64_t>((s2Size - s1Size) + s1Idx + 1);
        if (s2RealSize <= 0) {
            s2RealSize = static_cast<int64_t>(s2Size);
        }
    }
    s2RealSize = AlignUp(s2RealSize, 128L);
    return std::min(s2RealSize, (int64_t)sliGradkllossBaseParams_->get_kSize());
}

bool SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::InitSparseValidArray(
    std::vector<int64_t>& sparseValidArray)
{
    OP_CHECK_IF(sparseValidArray.size() == 0,
                OPS_REPORT_VECTOR_INNER_ERR(opName, "Sparse valid array size should be larger than 0."), return false);

    uint32_t sparseMode = sliGradkllossBaseParams_->get_sparseMode();
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        int64_t totalSize = 0;
        int64_t accumS1 = 0;
        for (int32_t i = 0; i < bSize; i++) {
            int64_t s1Size = actualSeqLenData[i];
            int64_t s2Size = actualSeqLenKData[i];
            for (int64_t j = 0; j < s1Size; j++) {
                int64_t s2RealSize = GetS2RealSize(sparseMode, s1Size, s2Size, j);
                sparseValidArray[accumS1] = s2RealSize;
                accumS1++;
            }
        }
    } else if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_BSND) {
        int64_t accum = 0;
        for (int32_t i = 0; i < bSize; i++) {
            for (int64_t j = 0; j < s1Size; j++) {
                int64_t s2RealSize = GetS2RealSize(sparseMode, s1Size, s2Size, j);
                sparseValidArray[accum] = s2RealSize;
                accum++;
            }
        }
    }

    return true;
}

inline bool SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::InitLoadValue(
    const std::vector<int64_t>& sparseValidArray, int64_t validAicNum, int64_t totalSize,
    const std::vector<int64_t>& sparseStartIdx, std::vector<int64_t>& localValue)
{
    for (int64_t idx = 0; idx < validAicNum; ++idx) {
        int64_t start = sparseStartIdx[idx];
        int64_t end = ((idx + 1) < validAicNum) ? sparseStartIdx[idx + 1] : totalSize;
        if (start < totalSize) {
            localValue[idx] = std::accumulate(sparseValidArray.begin() + start, sparseValidArray.begin() + end, 0LL);
        } else {
            break;
        }
    }
    return true;
}

bool SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::BalanceLoad(const std::vector<int64_t>& sparseValidArray,
                                                                          std::vector<int64_t>& localValue,
                                                                          std::vector<int64_t>& sparseStartIdx)
{
    // to avoid buffer overflow, or maybe sometimes we want to only verify single core
    int64_t validAicNum =
        std::min(static_cast<int64_t>(sliGradkllossMultiCoreParams_->get_coreNum()), static_cast<int64_t>(aicNum));
    int64_t totalSize = sliGradkllossMultiCoreParams_->get_totalSize();
    int64_t maxVal = *std::max_element(localValue.begin(), localValue.end());
    int64_t tmpMaxVal = maxVal;

    // 从前往后遍历
    for (int64_t idx = 1; idx < validAicNum; ++idx) {
        int64_t start = sparseStartIdx[idx];
        if (start < totalSize && start > 0 && ((localValue[idx - 1] + sparseValidArray[start]) < maxVal)) {
            localValue[idx - 1] += sparseValidArray[start];
            localValue[idx] -= sparseValidArray[start];
            sparseStartIdx[idx] += 1;
        } else if (start == totalSize) {
            break;
        }
    }
    tmpMaxVal = *std::max_element(localValue.begin(), localValue.end());

    // 从后往前遍历
    for (int64_t idx = validAicNum - 1; idx > 0; --idx) {
        int64_t start = sparseStartIdx[idx];
        if (start == totalSize) {
            if (sparseStartIdx[idx - 1] == totalSize) {
                continue;
            }
            localValue[idx - 1] -= sparseValidArray[start - 1];
            localValue[idx] = sparseValidArray[start - 1];
            sparseStartIdx[idx] -= 1;
        } else if (start > 0) {
            if ((localValue[idx] + sparseValidArray[start - 1]) >= tmpMaxVal) {
                continue;
            }
            localValue[idx - 1] -= sparseValidArray[start - 1];
            localValue[idx] += sparseValidArray[start - 1];
            sparseStartIdx[idx] -= 1;
        } else {
            break;
        }
    }
    tmpMaxVal = *std::max_element(localValue.begin(), localValue.end());

    return (tmpMaxVal >= maxVal) ? false : true;
}

bool SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::Balance4DLoad(std::vector<int64_t>& tmpSparseValue,
                                                                            const std::vector<int64_t> sparseValidArray,
                                                                            const int64_t balanceNum)
{
    int64_t tmpIndex = 0;
    tmpSparseValue[tmpIndex] = 0;
    int64_t sumTmpArray = 0;
    int64_t sumTmpArrayLast = 0; // 记录上次的总和值
    for (int64_t idx = 0; idx < sparseValidArray.size(); ++idx) {
        // 第一次分到最后一块后就没必须计算，剩余的直接分给最后一个核即可
        if (tmpIndex == static_cast<int64_t>(tmpSparseValue.size()) - 1) {
            break;
        }

        sumTmpArrayLast = sumTmpArray;
        sumTmpArray += sparseValidArray[idx];
        if (sumTmpArray == balanceNum) {
            tmpIndex = (tmpIndex + 1 < tmpSparseValue.size()) ? tmpIndex + 1 : tmpSparseValue.size() - 1;
            tmpSparseValue[tmpIndex] = idx + 1; // 刚好等于均值时核的末尾为idx
            sumTmpArray = 0;                    // 重新计算总和
        } else if (sumTmpArray > balanceNum) {
            tmpIndex = (tmpIndex + 1 < tmpSparseValue.size()) ? tmpIndex + 1 : tmpSparseValue.size() - 1;
            // 第一次总和大于均值，判断前面一次和当前哪个更接近均值
            if (balanceNum - sumTmpArrayLast >= sumTmpArray - balanceNum) {
                // 当前更接近，取当前值
                tmpSparseValue[tmpIndex] = idx + 1; // 刚好等于均值时核的末尾为idx
            } else {
                // 上一次更接近， 取上一次值
                tmpSparseValue[tmpIndex] = idx; // 刚好等于均值时核的末尾为idx
                idx--; // 记录的上一个值，重新计算时也需要从上一个值开始计算
            }
            sumTmpArray = 0; // 重新计算总和
        }
    }
    return true;
}

// 负载均衡
bool SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::SetSparseStartIdx(
    const std::vector<int64_t>& sparseValidArray, int64_t maxCoreNum)
{
    // to avoid buffer overflow, or maybe sometimes we want to only verify single core
    int64_t validAicNum = static_cast<int64_t>(sliGradkllossMultiCoreParams_->get_coreNum());
    int64_t totalSize = sliGradkllossMultiCoreParams_->get_totalSize();
    int64_t* sparseStartIdx = sliGradkllossMultiCoreParams_->get_bS1Ptr();
    int64_t splitFactorSize = sliGradkllossMultiCoreParams_->get_splitFactorSize();

    OP_CHECK_IF(totalSize <= 0, OPS_REPORT_VECTOR_INNER_ERR(opName, "totalSize should be larger than 0."),
                return false);
    // initLoad: 使用均分策略, 保证后续不会比均分差
    std::vector<int64_t> localSparseStartIdx(aicNum, totalSize);
    for (int64_t idx = 0; idx < static_cast<int64_t>(aicNum); ++idx) {
        localSparseStartIdx[idx] = std::min((idx * splitFactorSize), totalSize);
    }
    std::vector<int64_t> localValue(validAicNum, 0);
    // 得到了每个核需要计算的S2数量，在T方向平均分配，但是有于有Sparse的存在，localValue中的数值，每个核之间应该差距很大
    InitLoadValue(sparseValidArray, validAicNum, totalSize, localSparseStartIdx, localValue);

    // 负载均衡粗调
    std::vector<int64_t> tmpLocalValue(validAicNum, 0);
    std::vector<int64_t> tmpsparseStartIdx(aicNum, totalSize);
    int64_t sparseArraySum =
        std::accumulate(sparseValidArray.begin(), sparseValidArray.end(), 0LL); // 得到所有T上的S2的总数量
    int64_t avgVal = CeilDivision(sparseArraySum, validAicNum); // 平均每个核需要处理的S2的总数量

    tmpsparseStartIdx[0] = 0;
    for (int64_t idx = 1; idx < static_cast<int64_t>(aicNum); ++idx) {
        int64_t start = tmpsparseStartIdx[idx - 1];
        int64_t singleLoadValue = 0;
        tmpsparseStartIdx[idx] = start;
        while (singleLoadValue < avgVal && tmpsparseStartIdx[idx] < totalSize) {
            singleLoadValue += sparseValidArray[tmpsparseStartIdx[idx]];
            tmpsparseStartIdx[idx] += 1;
        }

        if ((start + 1) < tmpsparseStartIdx[idx]) {
            int64_t redoSingleLoadValue = singleLoadValue - sparseValidArray[tmpsparseStartIdx[idx] - 1];
            tmpsparseStartIdx[idx] = ((singleLoadValue - avgVal) > (avgVal - redoSingleLoadValue)) ?
                                         (tmpsparseStartIdx[idx] - 1) :
                                         (tmpsparseStartIdx[idx]);
            singleLoadValue =
                ((singleLoadValue - avgVal) > (avgVal - redoSingleLoadValue)) ? redoSingleLoadValue : singleLoadValue;
            sparseArraySum -= singleLoadValue;
            avgVal = CeilDivision(sparseArraySum, (validAicNum - idx));
        }
    }

    InitLoadValue(sparseValidArray, validAicNum, totalSize, tmpsparseStartIdx, tmpLocalValue);

    // 负载均衡精调
    while (BalanceLoad(sparseValidArray, tmpLocalValue, tmpsparseStartIdx)) {
        // 根据负载均衡是否能得到更好预测结果决定是否结束循环
    }

    // exchange initLoad and 负载均衡
    if ((*std::max_element(localValue.begin(), localValue.end())) >
        (*std::max_element(tmpLocalValue.begin(), tmpLocalValue.end()))) {
        localSparseStartIdx.swap(tmpsparseStartIdx);
        localValue.swap(tmpLocalValue);
    }
    for (int64_t idx = 0; idx < static_cast<int64_t>(aicNum); ++idx) {
        sparseStartIdx[idx] = localSparseStartIdx[idx];
    }

    for (int64_t idx = 1; idx < static_cast<int64_t>(MAX_CORE_NUM_REGBASE); ++idx) {
        if (sparseStartIdx[idx] == 0) {
            sparseStartIdx[idx] = static_cast<int64_t>(sparseValidArray.size()); // 赋值为s1最大值
        }
    }
    return true;
}

void SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::SetSparseParamsRegbase(int64_t maxCoreNum)
{
    std::vector<int64_t> sparseValidArray(sliGradkllossMultiCoreParams_->get_totalSize(), 0);
    InitSparseValidArray(sparseValidArray);
    SetSparseStartIdx(sparseValidArray, maxCoreNum);
}

// 计算S1的总个数
int64_t SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::CalcTotalSize()
{
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        return realT1Size;
    } else if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_BSND) {
        return bSize * s1Size;
    }
    return 0; // 什么也不走就返回0
}

void SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::SetMultiCoreParamsRegbase(int64_t totalSize,
                                                                                        int64_t coreNum,
                                                                                        uint32_t syKTotalSize,
                                                                                        uint32_t pKTotalSize)
{
    int64_t actualUsedCoreNum = deterministic ? coreNum : std::min(totalSize, static_cast<int64_t>(coreNum));
    sliGradkllossMultiCoreParams_->set_coreNum(static_cast<int32_t>(actualUsedCoreNum));
    sliGradkllossMultiCoreParams_->set_totalSize(totalSize);
    sliGradkllossMultiCoreParams_->set_splitFactorSize(CeilDivision(totalSize, actualUsedCoreNum));
    sliGradkllossMultiCoreParams_->set_syKTotalSize(syKTotalSize);
    sliGradkllossMultiCoreParams_->set_pKTotalSize(pKTotalSize);
}

void SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::InitOutputSplit(uint32_t launchGroups)
{
    SLIGradKLLossInitOutputParamsRegbase* initoutput = &tilingData->initOutputParams;
    auto& dKeyIndexShape = context_->GetOutputShape(1)->GetStorageShape();
    int64_t totalsize = 0;
    uint32_t singlecoresize = 0;
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        int64_t dsizeDkeyindex = dKeyIndexShape.GetDim(2); // TND场景下D为第二个维度
        int64_t totalT2Size = dKeyIndexShape.GetDim(0);    // T为第一个维度
        totalsize = totalT2Size * static_cast<int64_t>(dsizeDkeyindex);
    } else if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_BSND) {
        int64_t dsizeDkeyindex = dKeyIndexShape.GetDim(3); // BSND场景下D为第三个维度
        int64_t totals2Size = dKeyIndexShape.GetDim(1);    // s为第二个维度
        totalsize = static_cast<int64_t>(bSize) * totals2Size * dsizeDkeyindex;
    }
    // 单个核均分元素数量
    singlecoresize = static_cast<uint32_t>(
        CeilDivision(totalsize, static_cast<int64_t>(aivNum))); // 输出k-index总大小TD或者BSD 除以 总的aiv核数 向上取整
    // 实际使用的AIV核数 = 实际使用的AIC核数 * 单个AIC配对的AIV核数（由平台核数比推导，适配950/950PR等不同型号）
    int32_t perAicAivNum = aicNum > 0 ? static_cast<int32_t>(aivNum / aicNum) : 1;
    int32_t actualAivNum = static_cast<int32_t>(launchGroups) * perAicAivNum;
    sliGradkllossBaseParams_->set_totalAivNum(actualAivNum);
    OP_LOGD(context_, "init output split: aiv[%u] outputSize[%ld] perCore[%u]", aivNum, totalsize, singlecoresize);
    initoutput->set_singleCoreSize(singlecoresize);
    initoutput->set_totalOutputSize(totalsize);
}

int32_t SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::GetPairedDKeyMinRows(int64_t queryCount) const
{
    if (sparseMode != SPARSE_MODE_SIZE_3 || s2Size < SLIG_DKEY_MIN_SPLIT_ROWS || queryCount <= 0) {
        return 0;
    }
    int64_t sum = 0;
    int64_t peak = 0;
    for (int32_t batch = 0; batch < bSize; ++batch) {
        const int64_t q = actualSeqLenData[batch];
        const int64_t kv = actualSeqLenKData[batch];
        for (int64_t slot = 0; slot < q; ++slot) {
            const int64_t rows = std::min<int64_t>(kSize, kv - q + slot + 1);
            sum += rows;
            peak = std::max(peak, rows);
        }
    }
    // The selected query must have at least twice the mean work of the remaining queries.
    const int64_t threshold = queryCount == 1 ?
                                  SLIG_DKEY_MIN_SPLIT_ROWS :
                                  std::max<int64_t>(SLIG_DKEY_MIN_SPLIT_ROWS, CeilDivision(2 * sum, queryCount + 1));
    return peak >= threshold ? static_cast<int32_t>(threshold) : 0;
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::DoOpTiling()
{
    OP_LOGD(context_, "try template[%s]", templateName);
    // 无多余操作，分核，目前只实现TND场景分核
    int64_t totalSize = CalcTotalSize();
    uint32_t syKTotalSize = gSizeQueryIndex == NQUERYINDEX_SIZE_24 ? 12288 : 16384;
    uint32_t pKTotalSize = gSizeQuery == NQUERY_SIZE_48 ? 12288 : 16384;
    SetMultiCoreParamsRegbase(totalSize, static_cast<int64_t>(aicNum), syKTotalSize, pKTotalSize);
    batchLossSlots = deterministic ? 0 :
                                     SligBatchLoss::SlotCount(totalSize, s1Size, bSize,
                                                              sliGradkllossMultiCoreParams_->get_coreNum());
    // Only query owners need private workspace. PRE and POST use all launched groups.
    const bool spareGroups = !deterministic && !hasSink && tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND &&
                             aicNum == aivNum && totalSize > 0 && totalSize <= aicNum / 2 &&
                             totalSize <= MAX_CORE_NUM_REGBASE / 2;
    const int32_t minRows = spareGroups ? GetPairedDKeyMinRows(totalSize) : 0;
    sliGradkllossBaseParams_->pairedDKeyMinRows = minRows;
    const bool useHelpers = spareGroups && (s2Size <= MAX_HELPER_KV_LENGTH || minRows > 0);
    const uint32_t launchGroups =
        useHelpers ? static_cast<uint32_t>(2 * totalSize) : sliGradkllossMultiCoreParams_->get_coreNum();
    context_->SetBlockDim(launchGroups);
    context_->SetScheduleMode(1);

    std::vector<int64_t> shapeVec = {1, kSize};
    ge::Shape srcShape(shapeVec);
    int64_t softmaxTmpBufferSize = BUFFER_SIZE_BYTE_32K; // 需要32KB
    if (kSize > BUFFER_SIZE_BYTE_2K) {
        softmaxTmpBufferSize = BUFFER_SIZE_BYTE_33K; // kSize >2048 需要33kB
    }
    SoftMaxTilingFunc(srcShape, 4, softmaxTmpBufferSize, tilingData->vectorParams.softmaxYTilingData);

    if (useHelpers) {
        auto* starts = sliGradkllossMultiCoreParams_->get_bS1Ptr();
        for (int64_t rank = 0; rank < MAX_CORE_NUM_REGBASE; ++rank) {
            starts[rank] = std::min(rank, totalSize);
        }
    } else {
        SetSparseParamsRegbase(static_cast<int64_t>(aicNum));
    }
    InitOutputSplit(launchGroups);
    OP_LOGD(context_, "ending template[%s]", templateName);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::PostTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(static_cast<uint8_t>(hasRope), static_cast<uint8_t>(topKRange),
                              static_cast<uint8_t>(tilingKeyLayout), static_cast<uint8_t>(tilingKeyLayout),
                              static_cast<uint8_t>(sparseMode), static_cast<uint8_t>(deterministic),
                              static_cast<uint8_t>(hasSink), static_cast<uint8_t>(batchLossSlots != 0));
}

ge::graphStatus SparseLightningIndexerGradKLLossTilingBaseArch92Regbase::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    int64_t reduceSumOffset = sliGradkllossBaseParams_->get_pairedPWorkspaceElements() * sizeof(float);
    int64_t reluOffset = gSizeQueryIndex * kSize * sizeof(float);
    int64_t gatherSYOffset = kSize * dSizeQueryIndex * 2; // 2代表输入D类型大小
    int64_t scatterAddOutSize;
    if (tilingKeyLayout == LayoutTypeRegbase::LAYOUT_TND) {
        scatterAddOutSize = accumS2 * dSizeQueryIndex * sizeof(float); // batch
    } else {
        scatterAddOutSize = bSize * s2Size * dSizeQueryIndex * sizeof(float); // batch
    }
    int64_t lossSize = sizeof(float) * SIZE_128;                                  // 为了512Byte对齐
    int64_t bmm3Size = kSize * dSizeQueryIndex * sizeof(float) * PING_PONG_VALUE; // 确定性计算场景开pingpong

    int64_t usedCoreNum = static_cast<int64_t>(sliGradkllossMultiCoreParams_->get_coreNum());
    int64_t singlecoreTotalSize = reduceSumOffset + reluOffset + gatherSYOffset;
    if (hasSink) {
        singlecoreTotalSize += sizeof(float); // psinkSync
    }
    int64_t multicoreTotalsize = 0;
    if (deterministic) {
        multicoreTotalsize =
            singlecoreTotalSize * usedCoreNum + scatterAddOutSize * 2 + lossSize + bmm3Size * usedCoreNum;
    } else {
        multicoreTotalsize = singlecoreTotalSize * usedCoreNum + scatterAddOutSize;
        if (batchLossSlots != 0) {
            multicoreTotalsize =
                SligBatchLoss::AlignedOffset(multicoreTotalsize) + batchLossSlots * SligBatchLoss::SLOT_BYTES;
        }
    }
    workspaces[0] = static_cast<size_t>(multicoreTotalsize) + WORK_SPACE_RESERVE_SIZE; // 预留16M空间必须加;
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(SparseLightningIndexerGradKLLoss,
                                   SparseLightningIndexerGradKLLossTilingBaseArch92Regbase,
                                   std::vector<int32_t>({(int32_t)Ops::Base::DAV_9201, (int32_t)Ops::Base::DAV_9202}),
                                   1);
} // namespace optiling
