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
 * \file hccl_performance_arch35.cpp
 * \brief
 */
#include "../../matmul/op_host/op_tiling/hccl_performance_arch35.h"
#include <algorithm>
const static string DEFAULT_KEY_FOR_ARCH35 = "0_0_0_0";

const static map<string, HCCLFittingParameters> ARCH35_FITTING_PARAMETER_MAP = {
    {DEFAULT_KEY_FOR_ARCH35,
     HCCLFittingParameters{0.032, 1.371, 2.59568, 5.8887, 0, 2.86702, 5.608, 5.6997, 9.448, 0, 0, 0}},
    {"4_1_0_4", HCCLFittingParameters{0, 0, 5.841842, 8.590666, 0, 0, // A5 allGather standard_card 4p
                                      0, 0, 0, 0, 0, 0}},
    {"4_4_0_4", HCCLFittingParameters{0, 0, 5.8087, 5.6810, 0, 0, // A5 reduceScatter(alltoAll) standard_card 4p
                                      0, 0, 0, 0, 0, 0}},
    {"4_5_0_4", HCCLFittingParameters{0, 0, 13.3265, 36.1964, 0, 0, // A5 allreduce(two shot) standard_card 4p
                                      0, 0, 0, 0, 0, 0}},
    {"4_4_1_8", HCCLFittingParameters{0, 0, 2.642023, 7.700559, 0, 0, // A5 RS(A2A) POD/Server 8p
                                      0, 0, 0, 0, 0, 0}},
    {"4_3_0_4", HCCLFittingParameters{0, 0, 5.8416, 5.8148, 0, 0, // A5 alltoall standard_card 4p
                                      0, 0, 0, 0, 0, 0}},
    {"4_3_1_8", HCCLFittingParameters{0, 0, 2.5386, 7.6265, 0, 0, // A5 alltoall pod 8p
                                      0, 0, 0, 0, 0, 0}},
    {"4_5_1_8", HCCLFittingParameters{0, 0, 6.1588, 34.8712, 0, 0, // A5 allreduce(two shot) pod 8p
                                      0, 0, 0, 0, 0, 0}},
    {"4_0_1_8", HCCLFittingParameters{0, 0, 9.2419, 22, 0, 0, 0, 0, 0, 0, 0, 0}}, // A5 allreduce 8p
};

string HCCLPerformanceArch35::GetCommInfoString() const
{
    return to_string(GetFittingSeriesCode()) + "_" + to_string(static_cast<int>(commTypeInfo_.kernelType)) + "_" +
           to_string(static_cast<int>(commTypeInfo_.topoType)) + "_" +
           to_string(static_cast<int>(commTypeInfo_.rankDim));
};

void HCCLPerformanceArch35::GetCommArch35Parameters()
{
    keyToFittingMap_ = GetCommInfoString();
    if (ARCH35_FITTING_PARAMETER_MAP.find(keyToFittingMap_) != ARCH35_FITTING_PARAMETER_MAP.end()) {
        commEstimatePar_ = ARCH35_FITTING_PARAMETER_MAP.at(keyToFittingMap_);
    } else {
        commEstimatePar_ = ARCH35_FITTING_PARAMETER_MAP.at(DEFAULT_KEY_FOR_ARCH35);
        ChangeCommTimeFactorByDivision(static_cast<double>(FITTING_RANK) / static_cast<double>(commTypeInfo_.rankDim));
    }
}

void HCCLPerformanceArch35::InitArch35Parameters()
{
    if ((commTypeInfo_.kernelType == KernelType::ALL_GATHER) ||
        (commTypeInfo_.kernelType == KernelType::REDUCE_SCATTER_VIA_ALL_TO_ALL)) {
        lookUpTileNum_ = commTypeInfo_.rankDim;
        commTimeFactor_ = 1;
    }
}

uint64_t HCCLPerformanceArch35::InverseCommTime(double targetTime) const
{
    double tmpSize = commEstimatePar_.sizeToTimeBoundary1;
    if (targetTime > commEstimatePar_.timeToSizeBoundary2) {
        tmpSize = (targetTime - commEstimatePar_.sizeToTimeLinearOffset) / commEstimatePar_.sizeToTimeLinearGradient;
    } else if (targetTime > commEstimatePar_.timeToSizeBoundary1) {
        if (commTypeInfo_.kernelType == KernelType::ALL_REDUCE && commEstimatePar_.timeToSizeParabolicPar2 != 0.0f) {
            tmpSize =
                (targetTime - commEstimatePar_.timeToSizeParabolicPar3) / commEstimatePar_.timeToSizeParabolicPar2;
        } else {
            tmpSize = (-sqrt(commEstimatePar_.timeToSizeParabolicPar1 *
                             (targetTime + commEstimatePar_.timeToSizeParabolicPar2)) +
                       commEstimatePar_.timeToSizeParabolicPar3);
            if (commEstimatePar_.timeToSizeParabolicPar3 < 0) {
                tmpSize = sqrt(commEstimatePar_.timeToSizeParabolicPar1 *
                               (targetTime + commEstimatePar_.timeToSizeParabolicPar2)) +
                          commEstimatePar_.timeToSizeParabolicPar3;
            }
        }
    }
    tmpSize = std::max(tmpSize, 0.0); // 逆函数窄带内sqrt可返回负值，防负double转uint64越界
    return static_cast<uint64_t>(tmpSize * ONE_MBYTE /
                                 (commTypeInfo_.commMatrixLen * lookUpTileNum_ * GetRealDtypeSizes()));
}
namespace {
constexpr uint64_t NPUARCH_9201_FITTING_CODE = 5;
// 键为平台_通信原语_拓扑_卡数，表项用于 AICPU FullMesh、非确定性 ReduceScatter。
// 参数由 FP16 实测拟合；BF16 按相同的 2 字节通信量复用；其余 rankDim 走 GetComm960dtParameters 的缺项保留原配置。
// X 为各 rank 接收量之和（MiB），T 为单次通信耗时（μs）。
const std::map<std::string, HCCLFittingParameters> HCCL_960DT_FITTING_PARAMETER_MAP = {
    // AllToAll 的键在卡数后追加通信引擎（2 为 AICPU，6 为 CCU），X 为单卡输入总量（MiB）。
    {"5_3_0_2_2",
     HCCLFittingParameters{2.0, 8.0, 10.822332, 7.407874, 0.31485541666666667, 6.7058675, 20.188843333333335, 34.86,
                           93.98653, 3.176060969784, 15.516957287499, -10.649122017646}},
    {"5_3_0_2_6", HCCLFittingParameters{0.5, 2.0, 10.567657, 5.445747, 1.067374, 1.088939, 20.133687, 20.945, 26.581061,
                                        0.936878732291, -19.855952076318, -0.510101894931}},
    {"5_3_0_4_2",
     HCCLFittingParameters{0.0625, 4.0, 5.795289, 12.987908, -0.62074155, 7.922413721478174, 14.411273914087301, 14.904,
                           36.169064, -1.610976420057591, -39.689362344878525, 6.381410847621022}},
    {"5_3_0_4_6", HCCLFittingParameters{1.0, 4.0, 5.578356, 4.667083, 0.2550845, 3.7247465, 8.000169, 11.98, 26.980507,
                                        3.920269557735, 5.597027702722, -7.301005157115}},
    {"5_1_0_2", HCCLFittingParameters{0.0078125, 32, 5.49045011445352, 11.4003457546524, 0.00050722240215114,
                                      5.55673747054181, 8.75975462002455, 8.80316666247156, 187.094749417165,
                                      1971.52175408456, 15210.0728450306, -5477.614402455}},
    {"5_1_0_4", HCCLFittingParameters{0.0625, 32, 1.5471712160617, 28.2841478772818, 0.0057304930492253,
                                      1.92633328083789, 10.2829369220371, 10.4033551368279, 77.7936267912563,
                                      174.505054174211, 151.603652808899, -168.077446765101}},
    // ReduceScatter 的 X 等于每卡输入总量；标定数据量不再额外乘 rankSize。
    {"5_2_0_2", HCCLFittingParameters{0.001953125, 16, 10.97613824210946, 12.2764507360356, 0.01421748184899276,
                                      10.8568397893618, 10.5455506266561, 10.5667554461051, 187.894662609787,
                                      70.3359434969735, 2062.09592456222, -381.813034990122}},
    {"5_2_0_4", HCCLFittingParameters{0.0001220703125, 16, 5.81892497230316, 23.0171326875506, 0.05118237232421424,
                                      5.55353570418484, 14.1606736624445, 14.161351585046, 116.119932244401,
                                      19.537976740615125, 136.485717942312, -54.25242570826975}},
    // 9201 AllReduce 2P（api kernel耗时口径）
    {"5_0_0_2", HCCLFittingParameters{0.0625, 8.0, 21.918979, 32.312874, 0.0981625732, 20.975232, 83.560308, 81.276900,
                                      207.664700, 10.187182, 1036.9288, -106.839256}},
    // 9201 two-shot 4P（AllToAll+AG合成）
    {"5_5_0_4", HCCLFittingParameters{0.03125, 16.0, 12.233323, 9.709655, 0.2492505340, 12.473840, 23.226140, 22.896667,
                                      205.442824, 4.012028, 132.838405, -25.022695}},
};
} // namespace

std::string HCCLPerformance960dt::GetCommInfoString() const
{
    return std::to_string(NPUARCH_9201_FITTING_CODE) + "_" +
           std::to_string(static_cast<int>(commTypeInfo_.kernelType)) + "_" +
           std::to_string(static_cast<int>(commTypeInfo_.topoType)) + "_" + std::to_string(commTypeInfo_.rankDim);
}

bool HCCLPerformance960dt::GetComm960dtParameters()
{
    return LoadCommParameters(GetCommInfoString());
}

bool HCCLPerformance960dt::GetComm960dtParameters(uint8_t commMode)
{
    return LoadCommParameters(GetCommInfoString() + "_" + std::to_string(commMode));
}

bool HCCLPerformance960dt::LoadCommParameters(const std::string& key)
{
    const auto row = HCCL_960DT_FITTING_PARAMETER_MAP.find(key);
    if (row == HCCL_960DT_FITTING_PARAMETER_MAP.end()) {
        return false;
    }
    keyToFittingMap_ = key;
    commEstimatePar_ = row->second;
    SetCommTimeFactor(1.0);
    return true;
}
