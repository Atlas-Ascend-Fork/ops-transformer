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
 * \file allto_all_formulaic_tiling.cpp
 * \brief
 */
#include "allto_all_formulaic_tiling.h"
#include "mc2_log.h"

constexpr uint64_t FULL_K_MATMUL_MULTIPLIER = 1U;

double AlltoAllMM::EstimateMxScaleCommTime() const
{
    if (scaleBytesPerRow_ == 0) {
        return 0.0;
    }
    // scale 单独传输，不能沿用 FP4 数据的半字节打包比例。
    auto scaleComm = commPerf_;
    scaleComm.SetCommShapeLen(scaleBytesPerRow_);
    scaleComm.SetCommDTypeSize(1);
    scaleComm.SetCommDtypeSizeExpansionFraction(1);
    return scaleComm.CommTime(clusterInfo_.mValue);
}

/**
 * @brief 时间估算
 *
 */
void AlltoAllMM::EstimateKernelTime()
{
    // A6 AllToAll 查表命中时直接使用标定曲线估时，未命中时沿用 A5 的 2 倍时间因子。
    if (!hasCalibratedComm_) {
        SetCommTimeFactor(); // 设置通信的时间因子
    }
    double totalMatmulTime = useFullKMatmul_ ? matmulPerf_.MatmulTime(clusterInfo_.mValue, FULL_K_MATMUL_MULTIPLIER) :
                                               EstimateTotalMatmulTime();
    if (isCommunicationBefore_ && npuArch_ == Ops::Base::DAV_9201) {
        totalMatmulTime *= tileComputeFactor_;
    } else if (socVersion_2201 != SocVersion_2201::SOC910_93) {
        // 计算侧耗时计入重排开销。
        totalMatmulTime *= COMPUTE_TIME_SCALE_FACTOR;
    }
    // x1Scale 整体提交一次，逐块配平仍只估算 x1。
    const double totalTpTime = EstimateTotalCommTime() + EstimateMxScaleCommTime();
    ratioCalcComm_ =
        (std::max(totalTpTime, totalMatmulTime) /
         std::min(totalTpTime, totalMatmulTime)); // ratio=1时，通算平衡，完美掩盖；越大，计算或者通信的瓶颈越严重
    isCalcBound_ = totalMatmulTime >= totalTpTime;
    // AllToAll 在前时，计算受限就把短块放在开头，让 Matmul 更早启动。
    // 通信受限就把短块放在末尾，缩短最后一批通信后的计算。
    // Matmul 在前时，沿用计算受限短块后置、通信受限短块前置的规则。
    tilingM_.cutRes.shortTileAtBack = isCommunicationBefore_ ? !isCalcBound_ : isCalcBound_;

    // 根据通信、计算耗时比例，调整切分约束
    // 2x compute time 中、大shape通过减少初始值的方式鼓励多切
    bool decreaseMinLenFlag = (totalTpTime > totalMatmulTime * TWO) && (clusterInfo_.kValue >= LARGE_K_BOUNDARY);
    if (decreaseMinLenFlag) {
        tilingM_.SetMinLenByMin(tilingM_.GetAlignLength());
    }
    bool increaseMinLenFlag =
        (totalMatmulTime >= totalTpTime * TIME_LOWER_RATIO) && (totalMatmulTime < totalTpTime * TIME_UPPER_RATIO);
    if (increaseMinLenFlag) { // 通过增加初始值的方式鼓励少切
        tilingM_.SetMinLenByMax(FOUR_MBYTE / clusterInfo_.nValue);
    }
    PrintEstimateKernelTimeResult(totalMatmulTime, totalTpTime);
}

uint64_t AlltoAllMM::GetMatmulEstimationMultiplier() const
{
    // 通信后的 K 已包含 rank 扩展，计算量、利用率和最小块长均按单个本地 Matmul 估算。
    return useFullKMatmul_ ? FULL_K_MATMUL_MULTIPLIER : OneCalcOneCommBase::GetMatmulEstimationMultiplier();
}

/**
 * @brief 设置时间因子
 *
 */
void AlltoAllMM::SetCommTimeFactor()
{
    if (socVersion_2201 == SocVersion_2201::SOC910_93) {
        OP_LOGD("AlltoAllMatmul, Current socVersion is SOC910_93.");
        tilingM_.SetMaxTileCnt(MAX_TILE_CNT_A3);                                        // 最多切8轮
        uint64_t rankDim = std::max(static_cast<uint64_t>(rankDim_), MIN_COMM_RANKDIM); // 并行维度最小为2
        // 采用 8 die拟合，通信查表使用总数据量，实际时间 = 总数据量 * 2 * (rankDim - 1) / rankDim
        double fittingRatio = (static_cast<double>(FITTING_RANK) - 1.0) / static_cast<double>(FITTING_RANK);
        double currentRatio = (static_cast<double>(rankDim) - 1.0) / static_cast<double>(rankDim);
        double CommTimeFactor = FULL_MESH_TIME_FACTOR * (fittingRatio / currentRatio) * COMM_TIME_SCALE_FACTOR;
        OP_LOGD("AlltoAllMatmul", "Current commTimeFactor is %f", CommTimeFactor);
        commPerf_.ChangeCommTimeFactorByDivision(CommTimeFactor);
    } else {
        OP_LOGD("AlltoAllMatmul", "Using the A5 AllToAll communication time factor.");
        // A5上的时间因子AlltoAll暂时定义为2
        commPerf_.ChangeCommTimeFactorByDivision(TWO); // 2x time of factor
    }
}

/**
 * @brief 打印时间估计后的结果
 *
 * @param totalMatmulTime 计算时间
 * @param totalTpTime 通信时间
 */
void AlltoAllMM::PrintEstimateKernelTimeResult(double totalMatmulTime, double totalTpTime)
{
    OP_LOGD("AlltoAllMatmul",
            "Input shape {M, N, K} = {%lu, %lu, %lu}, cubeUtil_ %f, "
            "totalMatmulTime %f, totalCommTime %f, minTileSize %lu, mAlignLen %lu, commTimeFactor_ %f, "
            "rankDim_ %lu, rankTile %lu",
            clusterInfo_.mValue, clusterInfo_.nValue, clusterInfo_.kValue, matmulPerf_.cubeUtil_, totalMatmulTime,
            totalTpTime, tilingM_.GetMinLen(), tilingM_.GetAlignLength(), commPerf_.commTimeFactor_, rankDim_,
            rankTileNum_);
}

/**
 * @brief 选择tiling切分策略，产生最终切分
 *
 */
void AlltoAllMM::SelectTilingMethod()
{
    if (tilingM_.SetShortTileLen()) { // 如果shape太小就不切
        return;
    }
    // 流水配平，找到理论切分长度。配平公式由 bound 类型决定，头尾位置由流水顺序决定。
    const uint64_t shortLen = tilingM_.cutRes.shortTileLen;
    // A6 KC 逐块计入动态量化耗时，反推 M 时先还原纯 Matmul 的时间预算。
    if (isCalcBound_) {
        tilingM_.cutRes.longTileLen = commPerf_.InverseCommTime(EstimateTileComputeTime(shortLen));
    } else {
        const double targetTime = commPerf_.CommTime(shortLen) / tileComputeFactor_;
        tilingM_.cutRes.longTileLen = matmulPerf_.InverseMatmulTime(targetTime, GetMatmulEstimationMultiplier());
    }

    // 生成切分
    bool smallDimAlignUp = (rankDim_ <= MIN_COMM_RANKDIM) && isCalcBound_ &&
                           (clusterInfo_.nValue < SMALL_SHAPE_BAR ||
                            clusterInfo_.kValue < SMALL_SHAPE_BAR); // 2p，计算Bound，且N轴或者K轴很小
    bool goodLinearityShape = (clusterInfo_.kValue * clusterInfo_.nValue >= LARGE_NK_BAR_BASE * ONE_MBYTE);
    const double alignRatio = isCalcBound_ ? ALIGN_RATIO_CALC_BOUND : ALIGN_RATIO_COMM_BOUND;
    tilingM_.FitTileLengthDiscrete(smallDimAlignUp, goodLinearityShape, false, alignRatio);
    OP_LOGD("AlltoAll with Matmul",
            "Final cut: shortTileAtBack %d, longTileLen %lu"
            ", numLongTile %lu, shortTileLen %lu, numShortTile %lu",
            tilingM_.cutRes.shortTileAtBack, tilingM_.cutRes.longTileLen, tilingM_.cutRes.numLongTile,
            tilingM_.cutRes.shortTileLen, tilingM_.cutRes.numShortTile);
}
