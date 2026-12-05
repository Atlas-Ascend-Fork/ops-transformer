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
 * \file allto_all_formulaic_tiling.h
 * \brief
 */
#ifndef ALLTO_ALL_FORMULAIC_TILING_H
#define ALLTO_ALL_FORMULAIC_TILING_H

#include "../../../../common/matmul/op_host/op_tiling/hccl_formulaic_tiling.h"

constexpr uint64_t LARGE_K_BOUNDARY = 8192;
constexpr double COMPUTE_TIME_SCALE_FACTOR = 1.5;
static constexpr double COMM_TIME_SCALE_FACTOR = 1.35; // A3设置通信膨胀系数
static constexpr uint64_t MAX_TILE_CNT_A3 = 8;         // A3设置最大切分8轮
constexpr double TIME_LOWER_RATIO = 2.0;
constexpr double TIME_UPPER_RATIO = 3.0;
constexpr uint64_t EXPANSION_RATIO = 2;

class AlltoAllMM : public OneCalcOneCommBase {
public:
    // Constructor
    explicit AlltoAllMM(const mc2tiling::TilingArgs& args, uint32_t inputRankDim, KernelType inputKernelType,
                        NpuArch npuArch = Ops::Base::DAV_2201, bool isCommunicationBefore = false,
                        SocVersion_2201 socVersion_2201 = SocVersion_2201::SOC910_B, bool isKcQuant = false)
        : OneCalcOneCommBase(args, inputRankDim, inputKernelType, npuArch, socVersion_2201),
          socVersion_2201(socVersion_2201),
          isCommunicationBefore_(isCommunicationBefore),
          // KC 的动态量化耗时尚未单独建模，沿用原估时倍率以保持现有切分。
          useFullKMatmul_(!isKcQuant && isCommunicationBefore && npuArch == Ops::Base::DAV_3510)
    {
        if (isCommunicationBefore) {
            // 如果是AllToAllMatmul，设置CommShapeLen为k轴的长度
            if (args.geAType == ge::DT_FLOAT4_E2M1) {
                commPerf_.SetCommDtypeSizeExpansionFraction(EXPANSION_RATIO);
            }
            commPerf_.SetCommShapeLen(clusterInfo_.kValue);
            commPerf_.SetCommDTypeSize(clusterInfo_.inMatrixADtypeSize);
            if (npuArch == Ops::Base::DAV_3510) {
                // The A5 middle segment is linear; invert it with its forward slope and intercept.
                auto& commParams = commPerf_.commEstimatePar_;
                commParams.timeToSizeParabolicPar2 = commParams.sizeToTimeParabolicPar2;
                commParams.timeToSizeParabolicPar3 = commParams.sizeToTimeParabolicPar3;
            }
        } else {
            // 设置CommShapeLen为N轴的长度(FOR MMAlltoAll)
            commPerf_.SetCommShapeLen(clusterInfo_.nValue);
            commPerf_.SetCommDTypeSize(clusterInfo_.outMatrixCDtypeSize);
        }
        rankTileNum_ = commPerf_.GetRankTileNum();
        // 分别根据通信和计算的最小值设置minTileLen, 各自进行拟合计算出minTileLen
        tilingM_.SetMinLenByMax(commPerf_.GetLinearThresholdLen());
        tilingM_.SetMinLenByMax(matmulPerf_.GetLinearThresholdLen(GetMatmulEstimationMultiplier()));
    }
    void EstimateKernelTime() override;
    void SelectTilingMethod() override;

private:
    SocVersion_2201 socVersion_2201;
    bool isCommunicationBefore_ = false;
    bool isCalcBound_ = false;
    bool useFullKMatmul_ = false;
    void SetCommTimeFactor();
    uint64_t GetMatmulEstimationMultiplier() const override;
    void PrintEstimateKernelTimeResult(double totalMatmulTime, double totalTpTime);
};

#endif
