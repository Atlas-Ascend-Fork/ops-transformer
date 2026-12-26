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

#include "../../../../common/matmul/op_host/op_tiling/matmul_hccl_formulaic_tiling.h"
#include "../../../../common/matmul/op_host/op_tiling/matmul_hccl_performance_arch35.h"
#include "common/include/op_host/op_const_def_transformer.h"
#include "mc2_log_compat.h"

constexpr uint64_t LARGE_K_BOUNDARY = 8192;
constexpr double COMPUTE_TIME_SCALE_FACTOR = 1.5;
static constexpr double COMM_TIME_SCALE_FACTOR = 1.35; // A3设置通信膨胀系数
static constexpr uint64_t MAX_TILE_CNT_A3 = 8;         // A3设置最大切分8轮
constexpr double TIME_LOWER_RATIO = 2.0;
constexpr double TIME_UPPER_RATIO = 3.0;
constexpr uint64_t EXPANSION_RATIO = 2;

class AlltoAllMM : public OneCalcOneCommBase {
public:
    static bool IsMxFp4OrHiF4(ge::DataType dtype)
    {
        return dtype == ge::DT_FLOAT4_E2M1 || dtype == Ops::Transformer::DT_HIFLOAT4;
    }

    // Constructor
    explicit AlltoAllMM(const mc2tiling::TilingArgs& args, uint32_t inputRankDim, KernelType inputKernelType,
                        NpuArch npuArch = Ops::Base::DAV_2201, bool isCommunicationBefore = false,
                        SocVersion_2201 socVersion_2201 = SocVersion_2201::SOC910_B, bool isKcQuant = false,
                        uint8_t commMode = 0)
        : OneCalcOneCommBase(args, inputRankDim, inputKernelType, npuArch, socVersion_2201),
          socVersion_2201(socVersion_2201),
          isCommunicationBefore_(isCommunicationBefore),
          // AllToAll 后的 K 已包含各卡分片，A6 所有量化模式的 Matmul 估时均不再乘卡数。
          // A5 仅 KC 的动态量化耗时尚未单独建模，沿用原有的卡数倍率以保持现有切分。
          useFullKMatmul_(isCommunicationBefore &&
                          (npuArch == Ops::Base::DAV_9201 || (npuArch == Ops::Base::DAV_3510 && !isKcQuant)))
    {
        if (isCommunicationBefore) {
            if (npuArch == Ops::Base::DAV_9201) {
                // A6 KC 在总耗时估算和逐块配平时都计入动态量化开销。
                constexpr double KC_COMPUTE_TIME_FACTOR = 1.5;
                tileComputeFactor_ = isKcQuant ? KC_COMPUTE_TIME_FACTOR : 1.0;
                HCCLPerformance960dt calibratedComm(inputRankDim, inputKernelType);
                hasCalibratedComm_ = calibratedComm.GetComm960dtParameters(commMode);
                if (hasCalibratedComm_) {
                    commPerf_ = calibratedComm;
                } else {
                    OP_LOGD("AlltoAllMatmul",
                            "No A6 calibration for rankDim=%u, commMode=%u. Using the A5 communication model.",
                            inputRankDim, static_cast<uint32_t>(commMode));
                    commPerf_ =
                        HCCLPerformanceModel(inputRankDim, inputKernelType, Ops::Base::DAV_3510, socVersion_2201);
                }
            }
            if (IsMxFp4OrHiF4(args.geAType)) {
                commPerf_.SetCommDtypeSizeExpansionFraction(EXPANSION_RATIO);
            }
            commPerf_.SetCommShapeLen(clusterInfo_.kValue);
            commPerf_.SetCommDTypeSize(clusterInfo_.inMatrixADtypeSize);
            if (commPerf_.npuArch_ == Ops::Base::DAV_3510) {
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

    double EstimateTileComputeTime(uint64_t mSize)
    {
        return matmulPerf_.MatmulTime(mSize, GetMatmulEstimationMultiplier()) * tileComputeFactor_;
    }

    void SetMxScaleBytesPerRow(uint64_t scaleBytesPerRow)
    {
        scaleBytesPerRow_ = scaleBytesPerRow;
    }

    void EstimateKernelTime() override;
    void SelectTilingMethod() override;

private:
    SocVersion_2201 socVersion_2201;
    bool isCommunicationBefore_ = false;
    double tileComputeFactor_ = 1.0;
    bool isCalcBound_ = false;
    uint64_t scaleBytesPerRow_ = 0;
    bool hasCalibratedComm_ = false;
    bool useFullKMatmul_ = false;
    double EstimateMxScaleCommTime() const;
    void SetCommTimeFactor();
    uint64_t GetMatmulEstimationMultiplier() const override;
    void PrintEstimateKernelTimeResult(double totalMatmulTime, double totalTpTime);
};

#endif
