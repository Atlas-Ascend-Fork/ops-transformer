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
 * \file all_reduce_fit_balance_tiling.h
 * \brief
 */
#ifndef __ALL_REDUCE_FIT_BALANCE_TILING_H__
#define __ALL_REDUCE_FIT_BALANCE_TILING_H__

#pragma once
#include "mc2_log.h"
#include "matmul/op_host/op_tiling/matmul_fit_based_balance_tiling.h"
#include "matmul/op_host/op_tiling/matmul_performance_arch35.h"
#include "../../../../common/matmul/utils/matmul_comm_utils.h"

// 9201 cube核频率1.8GHz（1.8×1024=1843.2）；4bit一拍读4倍k数据，MAC数=4×4096
constexpr double CYCLE_PER_MICRO_SEC_9201 = 1.8 * ONE_KBYTE;
constexpr double MXFP4_COMPUTES_PER_CYCLE_9201 = 16384;
// 8P组网（POD/Server）卡数，对应TopoType::EIGHT_P
constexpr uint32_t EIGHT_P_RANK_DIM = 8;

template <typename MatmulPerf, typename CommPerf>
class MMAllReduceFitBalanceTilingBase : public Mc2FitBasedBalanceTilingBase<MatmulPerf, CommPerf> {
public:
    using Base = Mc2FitBasedBalanceTilingBase<MatmulPerf, CommPerf>;
    using Base::matmulPerf_;
    using Base::commPerf_;
    using Base::tilingM_;
    using Base::mmInfo_;
    using Base::rankDim_;
    using Base::rankTileNum_;
    using Base::coreNum_;
    using Base::ratioCalcComm_;

    explicit MMAllReduceFitBalanceTilingBase(const mc2tiling::TilingArgs& args, KernelType kernelType,
                                             TopoType topoType = TopoType::STANDARD_CARD,
                                             uint8_t commMode = Mc2Comm::COMM_MODE_AICPU, bool isPertileFp8 = false)
        : Base(args, kernelType, topoType)
    {
        commPerf_.SetCommShapeLen(args.nValue);
        commPerf_.SetCommDTypeSize(mmInfo_.outMatrixCDtypeSize);

        tilingM_.SetMinLenByMax(matmulPerf_.GetBaseM());
        tilingM_.SetAlignLength(matmulPerf_.GetBaseM());
        isAicpuMode_ = (commMode == Mc2Comm::COMM_MODE_AICPU);
        isPertileFp8_ = isPertileFp8;
        if (isAicpuMode_ && isPertileFp8_ && rankDim_ >= AICPU_PERTILE_MIN_RANK_DIM) {
            tilingM_.SetMaxTileCnt(AICPU_PERTILE_MAX_TILE_CNT);
        }
    }

    void EstimateMMCommTime() override;
    void SetShortTileLen() override;
    void AdjustLongShortTileLen() override;
    void SetLongTileLen() override;
    void SetCommBoundTile();
    void AlignLongTileLen();
    void SetIsAlign(bool isAlign)
    {
        isAlign_ = isAlign;
    }
    uint64_t Align256(uint64_t value) const;

private:
    static constexpr uint64_t AICPU_PERTILE_MAX_TILE_CNT = 2U;
    static constexpr uint64_t AICPU_PERTILE_ALIGN_BASE = 256U;
    static constexpr uint64_t AICPU_PERTILE_MIN_RANK_DIM = 8U;

    void AdjustAicpuPertileEqualSplit();

    bool isAlign_ = false;
    bool isAicpuMode_ = false;
    bool isPertileFp8_ = false;
};

// A5（DAV_3510）默认组合，保持既有符号名不变
using MMAllReduceFitBalanceTiling = MMAllReduceFitBalanceTilingBase<MatmulPerformanceArch35, HCCLPerformanceArch35>;
// A6（9201）组合：commPerf_为960dt薄标签，构造后直接GetComm960dtParameters查表
using MMAllReduceFitBalanceTilingA6 = MMAllReduceFitBalanceTilingBase<MatmulPerformance960dt, HCCLPerformance960dt>;

// 按npuArch选择A5/A6性能模型组合：A6组合构造后覆盖频率/4bit算力并查960dt曲线（命中→factor=1，缺项→回退A5同拓扑曲线）
template <typename... FitBalanceArgs>
CutResult MMAllReduceFitBalanceTilingByArch(const mc2tiling::TilingArgs& args, NpuArch npuArch, KernelType kernelType,
                                            TopoType topoType, const std::string& opName, bool isAlign = false,
                                            ge::DataType aType = ge::DataType::DT_UNDEFINED,
                                            FitBalanceArgs... fitBalanceArgs)
{
    if (npuArch == Ops::Base::DAV_9201 || npuArch == Ops::Base::DAV_9202) {
        MMAllReduceFitBalanceTilingA6 tiling(args, kernelType, topoType, fitBalanceArgs...);
        tiling.SetIsAlign(isAlign);
        tiling.matmulPerf_.mmShapeInfo_.cyclePerMicroSec = CYCLE_PER_MICRO_SEC_9201;
        if (aType == ge::DT_FLOAT4_E2M1 || aType == ge::DT_FLOAT4_E1M2) {
            tiling.matmulPerf_.mmShapeInfo_.computesPerCycle = MXFP4_COMPUTES_PER_CYCLE_9201;
        }
        if (!tiling.commPerf_.GetComm960dtParameters()) {
            // 8P等缺项回退A5同拓扑曲线（4_5_1_8/4_0_1_8），保留A6算力参数；线性截距以下负值由逆函数出口std::max兜底
            HCCLPerformanceArch35 a5Fallback(args.rankDim, kernelType, topoType);
            tiling.commPerf_.commEstimatePar_ = a5Fallback.commEstimatePar_;
            tiling.commPerf_.keyToFittingMap_ = a5Fallback.keyToFittingMap_;
            tiling.commPerf_.commTimeFactor_ = a5Fallback.commTimeFactor_;
            OP_LOGI(opName.c_str(), "A6 comm curve key %s missing, fallback to A5 fitting %s.",
                    tiling.commPerf_.GetCommInfoString().c_str(), a5Fallback.GetCommInfoString().c_str());
        }
        return tiling.GetTiling();
    }
    MMAllReduceFitBalanceTiling tiling(args, kernelType, topoType, fitBalanceArgs...);
    tiling.SetIsAlign(isAlign);
    return tiling.GetTiling();
}

#endif // __ALL_REDUCE_FIT_BALANCE_TILING_H__
