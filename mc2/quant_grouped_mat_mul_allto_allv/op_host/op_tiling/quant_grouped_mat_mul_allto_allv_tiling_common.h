/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/

/*!
 * \file quant_grouped_mat_mul_allto_allv_tiling_common.h
 * \brief
 */

#ifndef QUANT_GROUPED_MAT_MUL_ALLTO_ALLV_TILING_H
#define QUANT_GROUPED_MAT_MUL_ALLTO_ALLV_TILING_H

#pragma once
#include "securec.h"
#include "tiling/tiling_api.h"
#include "op_host/op_tiling/mc2_tiling_utils.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "matmul/op_host/op_tiling/matmul_op_tiling_cfg.h"
#include "matmul/op_host/op_tiling/matmul_new_tiling_utils.h"
#include "quant_grouped_mat_mul_allto_allv_tiling_base.h"
#include "../../op_kernel/quant_grouped_mat_mul_allto_allv_tiling.h"
#include "../../op_kernel/quant_grouped_mat_mul_allto_allv_tiling_key.h"
#include "register/tilingdata_base.h"

namespace Mc2Tiling {
namespace Mc2GroupedMatmul {

struct QuantGmmAlltoAllvParamsInfo {
    uint64_t A = 0;
    uint64_t H1 = 0;
    uint64_t ep = 0;
    uint64_t BsK = 0;
    uint64_t N1 = 0;
    uint64_t Bs = 0;
    uint64_t H2 = 0;
    uint64_t N2 = 0;
    uint64_t epWorldSize = 0;
    uint64_t aivCoreNum = 0;
    uint64_t aicCoreNum = 0;
    uint64_t gmmWeightDim1 = 0;
    uint64_t gmmWeightDim2 = 0;
    uint64_t mmWeightDim0 = 0;
    uint64_t mmWeightDim1 = 0;
    int64_t gmmXQuantMode = 0;
    int64_t gmmWeightQuantMode = 0;
    int64_t mmXQuantMode = 0;
    int64_t mmWeightQuantMode = 0;
    uint8_t gmmQuantSuit = 0;
    uint8_t mmQuantSuit = 0;
    int64_t commQuantMode = 0;
    int64_t commQuantDtype = 0;
    int64_t attrGmmYDtype = 0;
    int64_t attrMmYDtype = 0;
    int64_t groupSize = 0;
    bool hasSharedMm = 0;
    bool isGmmWeightTrans = 0;
    bool isMmWeightTrans = 0;
    ge::DataType gmmXDtype = ge::DT_UNDEFINED;
    ge::DataType gmmWeightDtype = ge::DT_UNDEFINED;
    ge::DataType gmmXScaleDtype = ge::DT_UNDEFINED;
    ge::DataType gmmWeightScaleDtype = ge::DT_UNDEFINED;
    ge::DataType mmXDtype = ge::DT_UNDEFINED;
    ge::DataType mmWeightDtype = ge::DT_UNDEFINED;
    ge::DataType mmXScaleDtype = ge::DT_UNDEFINED;
    ge::DataType mmWeightScaleDtype = ge::DT_UNDEFINED;
    ge::DataType gmmYDtype = ge::DT_UNDEFINED;
    ge::DataType mmYDtype = ge::DT_UNDEFINED;
    ge::DataType yDtype = ge::DT_UNDEFINED;
    const char* opName = "GMMALLTOALLV";
};

struct TilingInferredInfo {
    uint64_t gmmResultLen = 0UL; // 存储计算GMM的地址大小
    uint64_t commLen = 0UL;      // 存储通信结果的临时空间，recvCounts
    uint64_t permuteLen = 0UL;   // 重排空间大小, 应该与result一致
    uint32_t biasLen = 0UL;      // 暂不支持bias
};

class QuantGroupedMatmulAllToAllvTilingCommon : public QuantGroupedMatmulAllToAllvTilingBase {
public:
    explicit QuantGroupedMatmulAllToAllvTilingCommon(gert::TilingContext* context)
        : QuantGroupedMatmulAllToAllvTilingBase(context) {};
    void Reset(gert::TilingContext* context) override
    {
        TilingBaseClass::Reset(context);
        commModeResolved_ = false; // 复位入口通信模式缓存，防实例复用残留
    }
    ~QuantGroupedMatmulAllToAllvTilingCommon() override = default;

protected:
    void Reset();
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override = 0;
    virtual bool IsContains(const std::vector<uint32_t>& list, uint32_t value);
    ge::graphStatus CheckShapeDimensions(const gert::StorageShape* shape, uint64_t dims, const char* shapeName);
    // 校验单个tensor的存储格式为ND
    ge::graphStatus CheckOneFormatNd(const gert::CompileTimeTensorDesc* desc, const char* name);
    // 校验pertensor量化的单个scale参数：dtype在支持列表内、shape非空且一维且dim0为1、quantMode为PERTENSOR
    ge::graphStatus CheckPertensorScaleParam(const std::vector<uint32_t>& dtypeList, ge::DataType scaleDtype,
                                             const gert::StorageShape* scaleShape, int64_t quantMode,
                                             const char* scaleName, const char* quantModeName);
    // 逐元素校验sendCounts/recvCounts取值范围并写入tiling数据
    ge::graphStatus CheckAndFillA2avCounts(const int64_t* sendCounts, const int64_t* recvCounts, uint64_t countsSize,
                                           int32_t* send, int32_t* recv);
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    virtual ge::graphStatus CheckAndSetInputOutputInfo();
    ge::graphStatus InitTilingContextParameters(); // set默认值，当前不支持功能参数
    ge::graphStatus SetTilingCommonInfo();
    virtual ge::graphStatus SetGmmA2avWorkspaceInfo();
    ge::graphStatus CalculateGmmWorkspace(bool includeMxOffsets);
    ge::graphStatus DoQuantGMMTiling(); // 按专家为粒度执行
    ge::graphStatus SetHcclTiling();
    // 共用的通信引擎解析：仅A5／A6架构解析comm_mode，其余架构（含AIV MTE通路）回落AI CPU；
    // DoOpTiling入口解析一次并缓存（resolvedCommMode_），分批／限额校验／HCCL初始化统一复用，
    // 未经过入口缓存的路径（如MTE的SetTilingCommonInfo）由IsCcuCommEngine容忍解析
    ge::graphStatus ResolveCommMode(uint8_t& commMode) const;
    bool IsCcuCommEngine() const; // 是否CCU引擎：优先用入口缓存，否则容忍解析（失败视为非CCU）
    uint8_t GetCommModeOrDefault() const; // GetTilingKey 取值入口：缓存优先，容忍解析，失败兜底
    // CCU引擎下逐轮逐peer校验本卡与对端卡AlltoAllv发送量与接收量均不超过256MB，超限报错拦截；
    // 切分为rank无关的固定均分（见SetTilingCommonInfo），非CCU引擎直接放行
    ge::graphStatus CheckCcuCommSizeLimit();
    virtual uint32_t GetCommModeIndex() const;
    ge::graphStatus QuantGetAndConvertCommMode(gert::TilingContext* context, uint8_t& commMode) const;
    void PrintQuantGmmA2avTilingData(QuantGmmA2avTilingData& outTilingData);
    uint32_t libApiWorkSpaceSize_{0};
    uint64_t workSpaceSize_{0};
    uint64_t expertNum_{1};
    uint8_t resolvedCommMode_ = 0;  // DoOpTiling入口解析并校验过的通信模式
    bool commModeResolved_ = false; // 是否已入口缓存通信模式
    QuantGmmA2avTilingData localTilingData_;
    TilingInferredInfo inferredInfo_;
    QuantGmmAlltoAllvParamsInfo localParams_;

    virtual ge::graphStatus CheckOpInputSingleParamsTensorNotSupport();
    virtual ge::graphStatus CheckOpInputSingleParamsTensorSupport();
    virtual ge::graphStatus CheckFormat();
    virtual ge::graphStatus CheckOpInputSingleParamsTensorMM();
    virtual ge::graphStatus CheckOpInputSingleParamsTensor();
    virtual ge::graphStatus CheckAndSetLocalParamsGmm();
    virtual ge::graphStatus CheckAndSetLocalParamsMm();
    virtual ge::graphStatus CheckAndSetLocalParamsAttr();
    virtual ge::graphStatus CheckAndSetLocalParams();
    virtual ge::graphStatus CheckParamsRelationGmmTransShape();
    virtual ge::graphStatus CheckParamsRelationGmm();
    virtual ge::graphStatus CheckParamsRelationMmTransShape();
    virtual ge::graphStatus CheckParamsRelationMm();
    virtual ge::graphStatus CheckParamsAttrEpAndSetLocalParams();
    virtual ge::graphStatus CheckAndSetSendRecvCountsAttr();
    ge::graphStatus CopySendRecvCountsAttr(int32_t* send, int32_t* recv, uint64_t capacity);
    virtual const int32_t* GetGmmSendCounts() const
    {
        return localTilingData_.taskTilingInfo.sendCnt;
    }
    virtual ge::graphStatus CheckLocalParams();
    virtual ge::graphStatus CheckTopK(uint64_t topK);
    virtual ge::graphStatus CheckParamsRelationAndSetLocalParams();
};

} // namespace Mc2GroupedMatmul
} // namespace Mc2Tiling
#endif
