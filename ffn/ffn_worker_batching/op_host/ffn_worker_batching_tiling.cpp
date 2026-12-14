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
 * \file ffn_worker_batching_tiling.cpp
 * \brief
 */
#include "ffn_worker_batching_tiling.h"
#include "op_host/tiling_util.h"
#include "context_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../../common/include/op_kernel/attention_ffn_schedule.h"
#include <string>

namespace optiling {
constexpr uint32_t EXPERT_NUM_ATTR = 0;
constexpr uint32_t MAX_OUT_SHAPE_ATTR = 1;
constexpr uint32_t TOKEN_DTYPE_ATTR = 2;
constexpr uint32_t NEED_SCHEDULE_ATTR = 3;
constexpr uint32_t LAY_NUM_ATTR = 4;
constexpr int64_t X_SHAPE_VALUE = 1024;
constexpr int64_t CONTEXT_BYTES = sizeof(aicpu::ScheduleContext);

constexpr uint32_t INDEX_ZERO = 0;
constexpr uint32_t INDEX_ONE = 1;
constexpr uint32_t INDEX_TWO = 2;
constexpr uint32_t INDEX_THREE = 3;
constexpr uint32_t BATCH_MODE = 1;
constexpr int64_t ONE_REPEAT_SORT_NUM = 32;
constexpr int64_t MAX_RESERVE_WK_NUM = 128;

constexpr int64_t TILING_KEY_NORM = 100;
constexpr int64_t TILING_KEY_RECV = 101;

constexpr int64_t NUM_TWO = 2;
constexpr int64_t NUM_FOUR = 4;
// 非 BsK 多核排序区：sorted_ids(1T) + sorted_row_ids(1T) + ws0(2T) + ws1(2T)。
constexpr int64_t NON_BSK_WS_SEGMENTS = 6;
constexpr int64_t EXPERT_IDX_MAX = 8192;
constexpr int64_t MAX_SESSION_NUM = 1024;
constexpr int64_t MAX_K_NUM = 64;
constexpr int64_t TH_RECV_CORE_NUM = 32;
constexpr int64_t TH_RECV_Y_NUM = 200000;

ge::graphStatus FfnWorkerBatchingTiling::SetBatchingWorkspaceSize(int64_t expertNum)
{
    auto platformInfo = context_->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);

    // 前128个int32: 总的有效专家数以及recv功能遍历的micro_batch_id
    // Y: 记录每个核、每次loop排序后的有效专家个数
    // 剩下的是排序需要占用的空间，并且需要记录排序后的 expert_ids以及专家序号expert_idx
    int64_t sortAreaBytes = Y_ * sizeof(int32_t) * NUM_TWO * NUM_FOUR;
    const int64_t sortLoop = tilingData_.get_sortLoopMaxElement();
    const int64_t bsK = BS_ * K_;
    if (needSchedule_ == 1 && sortLoop > 0 && tilingData_.get_coreNum() > 0) {
        // 与kernel侧Align(elementNum, sizeof(int32_t))保持一致：按数据块大小对齐。
        const int64_t blockBytes = static_cast<int64_t>(ubBlockSize_);
        const int64_t bsKLenWithPad = (bsK * static_cast<int64_t>(sizeof(int32_t)) + blockBytes - 1) / blockBytes *
                                      blockBytes / static_cast<int64_t>(sizeof(int32_t));
        const int64_t totalLength = A_ * bsKLenWithPad;
        if (bsKLenWithPad > sortLoop) {
            // BsK路径下bsKLenWithPad>sortLoop；每块乒乓buffer按完整per-core布局预留。
            const int64_t coreNum = tilingData_.get_coreNum();
            // 以下(x + y - 1) / y均为向上取整，与kernel侧TilingScanMultiCoreSort保持一致。
            const int64_t perCoreLeftSessionNum = (A_ + coreNum - 1) / coreNum;
            const int64_t needCoreNum =
                std::min<int64_t>((A_ + perCoreLeftSessionNum - 1) / perCoreLeftSessionNum, coreNum);
            const int64_t perCoreSessionNum = (A_ + needCoreNum - 1) / needCoreNum;
            const int64_t splitNum = (bsK + sortLoop - 1) / sortLoop;
            const int64_t perCoreSortNum = perCoreSessionNum * splitNum * sortLoop;
            // NUM_TWO: Sort<float,true>每个元素占value/index两个float，与GetSortLen一致。
            const int64_t perBufferWords = NUM_TWO * needCoreNum * perCoreSortNum;
            sortAreaBytes =
                std::max<int64_t>(sortAreaBytes, (NUM_TWO * totalLength + NUM_TWO * perBufferWords) * sizeof(int32_t));
        } else if (totalLength > sortLoop) {
            // 非 BsK 多核：除 sorted_ids/row_ids 外还有两块 totalLength*2 的乒乓 buffer。
            sortAreaBytes = std::max<int64_t>(sortAreaBytes, NON_BSK_WS_SEGMENTS * totalLength * sizeof(int32_t));
        } else {
            // 单核：仅 sorted_ids + sorted_row_ids 两块 totalLength。
            sortAreaBytes = std::max<int64_t>(sortAreaBytes, NUM_TWO * totalLength * sizeof(int32_t));
        }
    }
    currentWorkspace[0] = MAX_RESERVE_WK_NUM * sizeof(int32_t) + Y_ * sizeof(int32_t) + sortAreaBytes +
                          expertNum * sizeof(int32_t) + sysWorkspaceSize;
    OP_LOGI(context_->GetNodeName(), "total workspace size:%lu", currentWorkspace[0]);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FfnWorkerBatchingTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context_->GetNodeName(), "platformInfo is null"),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aivNum == 0, OP_LOGE(context_->GetNodeName(), "Get aivNum:%u failed.", aivNum),
                return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context_->GetNodeName(), "Get ubSize:%lu failed.", ubSize),
                return ge::GRAPH_FAILED);

    ubBlockSize_ = Ops::Base::GetUbBlockSize(context_);
    OP_CHECK_IF(ubBlockSize_ == 0, OP_LOGE(context_->GetNodeName(), "Get ubBlockSize:%u failed.", ubBlockSize_),
                return ge::GRAPH_FAILED);

    context_->SetBlockDim(aivNum);
    tilingData_.set_coreNum(aivNum);
    tilingData_.set_ubSize(ubSize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FfnWorkerBatchingTiling::CheckInputParam()
{
    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    ge::DataType xdtype = inputDesc->GetDataType();
    OP_CHECK_IF(xdtype != ge::DT_INT8,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "input",
                                                      std::string(Ops::Base::ToString(xdtype).c_str()).c_str(),
                                                      "Input dtype not int8"),
                return ge::GRAPH_FAILED);

    auto inputX = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    auto xShape = Ops::Transformer::OpTiling::EnsureNotScalar(inputX->GetStorageShape());
    OP_CHECK_IF(xShape.GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x",
                                                         std::string(Ops::Base::ToString(xShape).c_str()).c_str(),
                                                         "x shape dim num not 1"),
                return ge::GRAPH_FAILED);
    // 所有公共入口均需保护固定 1024B context 读取；Torch wrapper 的检查不能
    // 覆盖直接 ACLNN/GE 调用。空输入也必须在下发 kernel 前拒绝。
    OP_CHECK_IF(
        xShape.GetDim(0) < CONTEXT_BYTES,
        OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "schedule_context dim[0]", std::to_string(xShape.GetDim(0)),
                                  "at least " + std::to_string(CONTEXT_BYTES)),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FfnWorkerBatchingTiling::GetAttrsInfo()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const int64_t* expertNumPtr = attrs->GetAttrPointer<int64_t>(EXPERT_NUM_ATTR);
    OP_CHECK_NULL_WITH_CONTEXT(context_, expertNumPtr);
    OP_CHECK_IF(*expertNumPtr > EXPERT_IDX_MAX || *expertNumPtr <= 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "expert_num",
                    (std::to_string(*expertNumPtr) + ", " + std::to_string(EXPERT_IDX_MAX)).c_str(),
                    "expert_num should be in range"),
                return ge::GRAPH_FAILED);
    tilingData_.set_expertNum(*expertNumPtr);

    const gert::ContinuousVector* maxOutShapePtr = attrs->GetAttrPointer<gert::ContinuousVector>(MAX_OUT_SHAPE_ATTR);
    OP_CHECK_NULL_WITH_CONTEXT(context_, maxOutShapePtr);
    OP_CHECK_IF(maxOutShapePtr->GetSize() != NUM_FOUR,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "max_out_shape",
                                                       std::to_string(maxOutShapePtr->GetSize()),
                                                       "The max_out_shape size not equal 4"),
                return ge::GRAPH_FAILED);
    const int64_t* maxOutShapeArray = reinterpret_cast<const int64_t*>(maxOutShapePtr->GetData());
    A_ = maxOutShapeArray[INDEX_ZERO];
    BS_ = maxOutShapeArray[INDEX_ONE];
    K_ = maxOutShapeArray[INDEX_TWO];
    OP_CHECK_IF(
        (A_ > MAX_SESSION_NUM || A_ <= 0),
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "max_out_shape",
                                               (std::to_string(A_) + ", " + std::to_string(MAX_SESSION_NUM)).c_str(),
                                               "max_out_shape[0]: should be in range of"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(BS_ <= 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "max_out_shape", std::to_string(BS_),
                                                         "max_out_shape[1]: should be greater than 0"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((K_ > MAX_K_NUM || K_ <= 0),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "max_out_shape",
                                                       (std::to_string(K_) + ", " + std::to_string(MAX_K_NUM)).c_str(),
                                                       "max_out_shape[2]: should be in range of"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(maxOutShapeArray[INDEX_THREE] <= 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "max_out_shape",
                                                         std::to_string(maxOutShapeArray[INDEX_THREE]),
                                                         "max_out_shape[3]: should be greater than 0"),
                return ge::GRAPH_FAILED);

    Y_ = A_ * BS_ * K_;
    tilingData_.set_Y(Y_);
    tilingData_.set_H(maxOutShapeArray[INDEX_THREE]);

    const int64_t* tokenDtype = attrs->GetAttrPointer<int64_t>(TOKEN_DTYPE_ATTR);
    if (tokenDtype != nullptr) {
        OP_CHECK_IF(
            (*tokenDtype < 0 || *tokenDtype > NUM_TWO),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "token_dtype", std::to_string(*tokenDtype),
                                                  "token_dtype must be one of [0, 1, 2, 3, 4, 5]"),
            return ge::GRAPH_FAILED);
        tilingData_.set_tokenDtype(*tokenDtype);
    } else {
        tilingData_.set_tokenDtype(0);
    }

    const int64_t* needSchedulePtr = attrs->GetAttrPointer<int64_t>(NEED_SCHEDULE_ATTR);
    if (needSchedulePtr != nullptr) {
        OP_CHECK_IF((*needSchedulePtr < 0 || *needSchedulePtr > 1),
                    OP_LOGE(context_->GetNodeName(), "need_schedule:%ld must be one of [0, 1]", *needSchedulePtr),
                    return ge::GRAPH_FAILED);
        needSchedule_ = *needSchedulePtr;
    }

    const int64_t* layNumPtr = attrs->GetAttrPointer<int64_t>(LAY_NUM_ATTR);
    if (layNumPtr != nullptr) {
        OP_CHECK_IF(
            (*layNumPtr < 0 || *layNumPtr > *expertNumPtr),
            OP_LOGE(context_->GetNodeName(), "layer_num:%ld must be in range of [0, %ld]", *layNumPtr, *expertNumPtr),
            return ge::GRAPH_FAILED);
        layerNum_ = *layNumPtr;
    }

    return ge::GRAPH_SUCCESS;
}

void FfnWorkerBatchingTiling::SetBatchingTilingKey(int64_t sortLoopMaxElement)
{
    if (needSchedule_ == 0) {
        context_->SetTilingKey(TILING_KEY_NORM);
        return;
    }

    // needSchedule_ 为 1
    context_->SetTilingKey(TILING_KEY_RECV);
}

ge::graphStatus FfnWorkerBatchingTiling::RunFfnWorkerBatchingTiling()
{
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (CheckInputParam() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (GetAttrsInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    int64_t sortLoopMaxElement = static_cast<int64_t>(tilingData_.get_ubSize()) /
                                 (sizeof(int32_t) * NUM_TWO * NUM_FOUR) / ONE_REPEAT_SORT_NUM * ONE_REPEAT_SORT_NUM;
    tilingData_.set_sortLoopMaxElement(sortLoopMaxElement);
    tilingData_.set_sortNumWorkSpace(Y_);

    SetBatchingTilingKey(sortLoopMaxElement);
    context_->SetScheduleMode(BATCH_MODE);
    if (needSchedule_ == 1 && Y_ <= TH_RECV_Y_NUM) {
        int64_t useCoreNum = std::min(tilingData_.get_coreNum(), TH_RECV_CORE_NUM);
        context_->SetBlockDim(useCoreNum);
        tilingData_.set_coreNum(useCoreNum);
    }

    OP_LOGI(context_->GetNodeName(),
            "coreNum:%ld ubSize:%ld Y:%ld H:%ld tokenDtype:%ld expertNum:%ld "
            "sortLoopMaxElement:%ld sortNumWorkSpace:%ld tilingKey:%ld",
            tilingData_.get_coreNum(), tilingData_.get_ubSize(), tilingData_.get_Y(), tilingData_.get_H(),
            tilingData_.get_tokenDtype(), tilingData_.get_expertNum(), tilingData_.get_sortLoopMaxElement(),
            tilingData_.get_sortNumWorkSpace(), context_->GetTilingKey());

    gert::TilingData* batchingTilingD = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, batchingTilingD);
    tilingData_.SaveToBuffer(batchingTilingD->GetData(), batchingTilingD->GetCapacity());
    batchingTilingD->SetDataSize(tilingData_.GetDataSize());

    int64_t expertNum = tilingData_.get_expertNum();
    return SetBatchingWorkspaceSize(expertNum);
}

static ge::graphStatus Tiling4FfnWorkerBatching(gert::TilingContext* context)
{
    // ascend950(arch35 / DAV_3510) → 走模板注册表（1000 档 Regbase tiling，见 _tiling_arch35.cpp）；
    // A2/A3 走原 monolithic 路径，逐字不动，零回归。
    if (Ops::Transformer::OpTiling::IsRegbaseSocVersion(context)) {
        return Ops::Transformer::OpTiling::TilingRegistry::GetInstance().DoTilingImpl(context);
    }
    FfnWorkerBatchingTiling tilingObject(context);
    return tilingObject.RunFfnWorkerBatchingTiling();
}

static ge::graphStatus TilingPrepare4FfnWorkerBatching(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<FfnWorkerBatchingCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FfnWorkerBatching)
    .Tiling(Tiling4FfnWorkerBatching)
    .TilingParse<FfnWorkerBatchingCompileInfo>(TilingPrepare4FfnWorkerBatching);
} // namespace optiling
