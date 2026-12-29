/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// The op_api UT builds a second copy of this file with renamed ACLNN entry points.
// Keep helpers and variables used only in this file at internal linkage.

#include <string>
#include "common/utils/mc2_op.h"
#include "common/utils/mc2_op_def.h"
#include "opdev/op_log.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "op_host/util/op_const_def.h"
#include "aclnn/aclnn_base.h"
#include "common/op_host/op_api/mc2_3rd_matmul_util.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnnInner_mega_moe.h"
#include "common/include/op_host/op_const_def_transformer.h"

using namespace Ops::Transformer;
using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

// 为原型匹配创建的空张量列表：创建后登记到本结构，函数返回时统一释放。不交给 executor 托管，
// 因为 aclnnInnerMegaMoeGetWorkspaceSize 会覆盖 *executor，托管在旧 executor 上的对象将失去唯一
// 的释放路径。成功、inner 报错、占位列表创建失败三种情况都由析构这一条路径释放，不依赖函数末尾
// 手写清理。
// 独占所有权写进类型：拷贝构造与拷贝赋值被删除，避免两份 holder 持有同一批裸指针而重复析构。
// 容量固定为可选列表个数（10 个），登记不产生动态分配，列表创建成功后立刻进入析构路径，
// 不会因容器扩容抛异常而漏掉已经创建的对象。
struct EmptyTensorListHolder {
    static constexpr size_t MAX_LISTS = 10;

    EmptyTensorListHolder() = default;
    EmptyTensorListHolder(const EmptyTensorListHolder&) = delete;
    EmptyTensorListHolder& operator=(const EmptyTensorListHolder&) = delete;

    ~EmptyTensorListHolder()
    {
        // aclDestroyTensorList 会一并销毁列表内的 aclTensor，因此每个列表只销毁一次。
        for (size_t i = 0; i < count; ++i) {
            aclDestroyTensorList(lists[i]);
        }
    }

    aclTensorList* lists[MAX_LISTS] = {};
    size_t count = 0;
};

static aclnnStatus CreateEmptyTensor(aclDataType dataType, const aclTensorList*& ioList, EmptyTensorListHolder& holder)
{
    if (ioList != nullptr) {
        return ACLNN_SUCCESS;
    }
    const int64_t emptyDims[1] = {0};
    aclTensor* emptyTensor =
        aclCreateTensor(emptyDims, 1, dataType, nullptr, 0, aclFormat::ACL_FORMAT_ND, emptyDims, 1, nullptr);
    if (emptyTensor == nullptr) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "aclCreateTensor returned nullptr for empty tensor list.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    // 占位列表固定只有一个元素，用栈数组传给 aclCreateTensorList，避免 vector 分配异常时
    // 已创建的 emptyTensor 无释放入口。
    aclTensor* emptyTensors[1] = {emptyTensor};
    aclTensorList* outList = aclCreateTensorList(emptyTensors, 1);
    if (outList == nullptr) {
        aclDestroyTensor(emptyTensor);
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "aclCreateTensorList returned nullptr for empty tensor list.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (holder.count >= EmptyTensorListHolder::MAX_LISTS) {
        aclDestroyTensorList(outList);
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "Empty tensor list holder is full.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    holder.lists[holder.count++] = outList;
    ioList = outList;
    return ACLNN_SUCCESS;
}

static aclnnStatus CreateEmptyTensorWithFormat(aclDataType dataType, ge::Format format, const aclTensorList*& ioList,
                                               EmptyTensorListHolder& holder)
{
    if (ioList != nullptr) {
        return ACLNN_SUCCESS;
    }
    const int64_t emptyDims[1] = {0};
    aclTensor* emptyTensor =
        aclCreateTensor(emptyDims, 1, dataType, nullptr, 0, aclFormat::ACL_FORMAT_ND, emptyDims, 1, nullptr);
    if (emptyTensor == nullptr) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "aclCreateTensor returned nullptr for empty tensor list.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    emptyTensor->SetStorageFormat(format);
    emptyTensor->SetViewFormat(format);
    // 占位列表固定只有一个元素，用栈数组传给 aclCreateTensorList，避免 vector 分配异常时
    // 已创建的 emptyTensor 无释放入口。
    aclTensor* emptyTensors[1] = {emptyTensor};
    aclTensorList* outList = aclCreateTensorList(emptyTensors, 1);
    if (outList == nullptr) {
        aclDestroyTensor(emptyTensor);
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "aclCreateTensorList returned nullptr for empty tensor list.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (holder.count >= EmptyTensorListHolder::MAX_LISTS) {
        aclDestroyTensorList(outList);
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "Empty tensor list holder is full.");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    holder.lists[holder.count++] = outList;
    ioList = outList;
    return ACLNN_SUCCESS;
}

static aclnnStatus PrepareOptionalBiasAndScales(const aclTensorList*& bias1, const aclTensorList*& bias2,
                                                const aclTensorList*& sharedBias1, const aclTensorList*& sharedBias2,
                                                const aclTensorList*& weightScales1,
                                                const aclTensorList*& weightScales2,
                                                const aclTensorList*& sharedWeightScales1,
                                                const aclTensorList*& sharedWeightScales2, aclDataType moeScaleDtype,
                                                aclDataType sharedScaleDtype, EmptyTensorListHolder& holder)
{
    // 任一占位列表创建失败就返回；已入 holder 的列表由调用方统一销毁。
    CHECK_COND(CreateEmptyTensor(ACL_FLOAT, bias1, holder) == ACLNN_SUCCESS, ACLNN_ERR_INNER_NULLPTR,
               "Failed to create empty tensor list for bias1.");
    CHECK_COND(CreateEmptyTensor(ACL_FLOAT, bias2, holder) == ACLNN_SUCCESS, ACLNN_ERR_INNER_NULLPTR,
               "Failed to create empty tensor list for bias2.");
    CHECK_COND(CreateEmptyTensor(ACL_FLOAT, sharedBias1, holder) == ACLNN_SUCCESS, ACLNN_ERR_INNER_NULLPTR,
               "Failed to create empty tensor list for sharedBias1.");
    CHECK_COND(CreateEmptyTensor(ACL_FLOAT, sharedBias2, holder) == ACLNN_SUCCESS, ACLNN_ERR_INNER_NULLPTR,
               "Failed to create empty tensor list for sharedBias2.");

    CHECK_COND(CreateEmptyTensor(moeScaleDtype, weightScales1, holder) == ACLNN_SUCCESS, ACLNN_ERR_INNER_NULLPTR,
               "Failed to create empty tensor list for weightScales1.");
    CHECK_COND(CreateEmptyTensor(moeScaleDtype, weightScales2, holder) == ACLNN_SUCCESS, ACLNN_ERR_INNER_NULLPTR,
               "Failed to create empty tensor list for weightScales2.");
    CHECK_COND(CreateEmptyTensor(sharedScaleDtype, sharedWeightScales1, holder) == ACLNN_SUCCESS,
               ACLNN_ERR_INNER_NULLPTR, "Failed to create empty tensor list for sharedWeightScales1.");
    CHECK_COND(CreateEmptyTensor(sharedScaleDtype, sharedWeightScales2, holder) == ACLNN_SUCCESS,
               ACLNN_ERR_INNER_NULLPTR, "Failed to create empty tensor list for sharedWeightScales2.");
    return ACLNN_SUCCESS;
}

static aclnnStatus PrepareOptionalSharedWeights(const aclTensorList* weight1, const aclTensorList* weight2,
                                                const aclTensorList*& sharedWeight1,
                                                const aclTensorList*& sharedWeight2, EmptyTensorListHolder& holder)
{
    // Placeholder shared weights match the corresponding MoE weight dtype and format.
    const bool hasWeight1 = weight1 != nullptr && weight1->Size() > 0;
    const bool hasWeight2 = weight2 != nullptr && weight2->Size() > 0;
    const aclDataType weight1Dtype =
        hasWeight1 ? static_cast<aclDataType>((*weight1)[0]->GetDataType()) : ACL_FLOAT8_E4M3FN;
    const aclDataType weight2Dtype =
        hasWeight2 ? static_cast<aclDataType>((*weight2)[0]->GetDataType()) : ACL_FLOAT8_E4M3FN;
    const ge::Format weight1Format =
        hasWeight1 ? static_cast<ge::Format>((*weight1)[0]->GetViewFormat()) : ge::FORMAT_ND;
    const ge::Format weight2Format =
        hasWeight2 ? static_cast<ge::Format>((*weight2)[0]->GetViewFormat()) : ge::FORMAT_ND;
    CHECK_COND(CreateEmptyTensorWithFormat(weight1Dtype, weight1Format, sharedWeight1, holder) == ACLNN_SUCCESS,
               ACLNN_ERR_INNER_NULLPTR, "Failed to create empty tensor list for sharedWeight1.");
    CHECK_COND(CreateEmptyTensorWithFormat(weight2Dtype, weight2Format, sharedWeight2, holder) == ACLNN_SUCCESS,
               ACLNN_ERR_INNER_NULLPTR, "Failed to create empty tensor list for sharedWeight2.");
    return ACLNN_SUCCESS;
}

// Activation parameter validation (count, finiteness, non-zero scale, etc.) is performed on the
// host/tiling side (see mega_moe_tiling_arch22.cpp::CheckActivationParamsAttr and the arch35 tiling
// checks), which every aclnn path goes through. It is intentionally not duplicated here.

aclnnStatus aclnnMegaMoeGetWorkspaceSize(
    const aclTensor* context, const aclTensor* x, const aclTensor* topkIds, const aclTensor* topkWeights,
    const aclTensorList* weight1, const aclTensorList* weight2, const aclTensorList* weightScales1Optional,
    const aclTensorList* weightScales2Optional, const aclTensorList* bias1Optional, const aclTensorList* bias2Optional,
    const aclTensor* xActiveMaskOptional, const aclTensor* scalesOptional, const aclTensorList* sharedWeight1Optional,
    const aclTensorList* sharedWeight2Optional, const aclTensorList* sharedWeightScales1Optional,
    const aclTensorList* sharedWeightScales2Optional, const aclTensorList* sharedBias1Optional,
    const aclTensorList* sharedBias2Optional, const aclTensor* maskBufferOptional, int64_t moeExpertNum,
    int64_t epWorldSize, int64_t cclBufferSize, int64_t maxRecvTokenNum, int64_t dispatchQuantMode,
    int64_t dispatchQuantOutDtype, int64_t sharedExpertQuantOutDtype, int64_t combineQuantMode, const char* commAlg,
    int64_t numMaxTokensPerRank, const char* activation, const aclFloatArray* activationParams, int64_t topoType,
    int64_t rankNumPerServer, int64_t topkWeightsType, int64_t combineCommMode, int64_t activationQuantType,
    int64_t sharedActivationQuantType, aclTensor* yOut, aclTensor* expertTokenNumsOut, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    OP_LOGD("aclnn_mega_moe WorkspaceSize start");

    OP_CHECK_NULL(context, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(topkIds, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(topkWeights, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(weight1, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(weight2, return ACLNN_ERR_PARAM_NULLPTR);
    CHECK_COND(activation != nullptr, ACLNN_ERR_PARAM_NULLPTR, "activation must not be nullptr.");
    OP_CHECK_NULL(activationParams, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(yOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(expertTokenNumsOut, return ACLNN_ERR_PARAM_NULLPTR);

    CHECK_COND(moeExpertNum > 0, ACLNN_ERR_PARAM_INVALID, "moeExpertNum must be > 0, got %ld.", moeExpertNum);
    CHECK_COND(epWorldSize > 0, ACLNN_ERR_PARAM_INVALID, "epWorldSize must be > 0, got %ld.", epWorldSize);
    CHECK_COND(maxRecvTokenNum >= 0, ACLNN_ERR_PARAM_INVALID, "maxRecvTokenNum must be >= 0, got %ld.",
               maxRecvTokenNum);

    const auto arch = GetCurrentPlatformInfo().GetCurNpuArch();
    const bool isArch92Mte = (arch == Ops::Base::DAV_9201 || arch == Ops::Base::DAV_9202) && topoType == 0;
    CHECK_COND(isArch92Mte || (activationQuantType == 0 && sharedActivationQuantType == 0), ACLNN_ERR_PARAM_INVALID,
               "Nonzero activation quantization types require A6 UBMEM.");

    const aclDataType defaultScaleDtype = arch == Ops::Base::DAV_2201 ? ACL_UINT64 : ACL_FLOAT8_E8M0;
    aclDataType moeScaleDtype = defaultScaleDtype;
    aclDataType sharedScaleDtype = defaultScaleDtype;
    if (isArch92Mte && (weightScales1Optional == nullptr || weightScales2Optional == nullptr ||
                        sharedWeightScales1Optional == nullptr || sharedWeightScales2Optional == nullptr)) {
        // 同组两层权重类型一致，只看 W1 即可确定占位 scale 类型。共享权重缺省时沿用路由类型。
        const auto scaleFor = [defaultScaleDtype](const aclTensorList* weights, aclDataType absentDtype) {
            if (weights == nullptr || weights->Size() == 0) {
                return absentDtype;
            }
            return static_cast<aclDataType>((*weights)[0]->GetDataType()) ==
                           static_cast<aclDataType>(Ops::Transformer::DT_HIFLOAT4) ?
                       static_cast<aclDataType>(Ops::Transformer::DT_HIFLOAT4_SCALE) :
                       defaultScaleDtype;
        };
        moeScaleDtype = scaleFor(weight1, defaultScaleDtype);
        sharedScaleDtype = scaleFor(sharedWeight1Optional, moeScaleDtype);
    }

    // 可选动态参数为 nullptr 时创建带指定数据类型的空张量列表，以满足原型匹配。这些列表由
    // emptyTensorLists 持有，本函数返回时统一释放。
    EmptyTensorListHolder emptyTensorLists;
    aclnnStatus ret =
        PrepareOptionalBiasAndScales(bias1Optional, bias2Optional, sharedBias1Optional, sharedBias2Optional,
                                     weightScales1Optional, weightScales2Optional, sharedWeightScales1Optional,
                                     sharedWeightScales2Optional, moeScaleDtype, sharedScaleDtype, emptyTensorLists);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    ret =
        PrepareOptionalSharedWeights(weight1, weight2, sharedWeight1Optional, sharedWeight2Optional, emptyTensorLists);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }

    std::string commAlgValue = commAlg == nullptr ? std::string() : std::string(commAlg);
    std::string activationValue(activation);
    char* commAlgData = commAlg == nullptr ? nullptr : commAlgValue.data();
    // inner 已拷贝所需的张量信息，占位列表在本函数返回时才由 emptyTensorLists 析构释放。
    return aclnnInnerMegaMoeGetWorkspaceSize(
        context, x, topkIds, topkWeights, weight1, weight2, weightScales1Optional, weightScales2Optional, bias1Optional,
        bias2Optional, xActiveMaskOptional, scalesOptional, sharedWeight1Optional, sharedWeight2Optional,
        sharedWeightScales1Optional, sharedWeightScales2Optional, sharedBias1Optional, sharedBias2Optional,
        maskBufferOptional, moeExpertNum, epWorldSize, cclBufferSize, maxRecvTokenNum, dispatchQuantMode,
        dispatchQuantOutDtype, sharedExpertQuantOutDtype, combineQuantMode, commAlgData, numMaxTokensPerRank,
        activationValue.data(), activationParams, activationQuantType, false, false, 0, topoType, rankNumPerServer,
        topkWeightsType, combineCommMode, sharedActivationQuantType, yOut, expertTokenNumsOut, workspaceSize, executor);
}

aclnnStatus aclnnMegaMoe(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    OP_LOGD("aclnn_mega_moe start");
    return aclnnInnerMegaMoe(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
