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
 * \file matmul_performance_arch92.h
 * \brief Matmul cost model for ReduceScatter pipeline tiling.
 */
#ifndef MMRS_MATMUL_PERFORMANCE_ARCH92_H
#define MMRS_MATMUL_PERFORMANCE_ARCH92_H

#include "op_host/op_tiling/mc2_tiling_utils.h"

class MatmulPerformanceArch92 {
public:
    explicit MatmulPerformanceArch92(const mc2tiling::TilingArgs& args);
    ge::graphStatus SetBaseTiling(uint64_t baseM, uint64_t baseN, uint64_t usedCoreNum,
                                  mc2tiling::Mc2QuantMode quantMode = mc2tiling::Mc2QuantMode::DEFAULT);
    void Configure(fe::PlatFormInfos* platformInfo);

    // tileSize 为每 rank 行数。单片耗时与整次启动开销分开计算，单位为 μs。
    double MatmulTime(uint64_t tileSize) const;
    double StartupTime() const;

private:
    // 仅在模型初始化时使用，保留平台读取值，0 表示未获取到有效参数。
    struct PlatformParams {
        double cubeFreq;
        double l0ARate;
        double l0BRate;
        uint64_t l2Bytes;
        uint64_t ddrRate;
        uint64_t l2Rate;

        // PerBlock 后处理
        uint32_t vectorBytes;
        uint32_t aivNum;
        double vecFreq;
        double l0CToUbRate;
        double ubToDdrRate;
    };

    bool IsPerBlock() const
    {
        return quantMode_ == mc2tiling::Mc2QuantMode::PERBLOCK_MODE;
    }
    double CalcWaveFill(uint64_t tileSize) const;
    void DumpPlatformParams(const PlatformParams& params) const;
    double CalcCoreTime(double bRowBytes, const PlatformParams& params) const;
    void ConfigurePipelineCosts(double bRowBytes, const PlatformParams& params);
    void ConfigurePerBlockCosts(double computeUsPerRow, double mte2UsPerRow, double ddrBw,
                                const PlatformParams& params);
    double PerBlockTimePerRow(double fill) const;

    // 基本块来自整矩阵预计算，与通信分片的行对齐要求无关。
    MatmulParameters shape_{};
    ge::DataType aType_;
    ge::DataType bType_;
    double matmulGradient_ = 0.0;
    uint64_t usedCoreNum_ = 0;
    mc2tiling::Mc2QuantMode quantMode_ = mc2tiling::Mc2QuantMode::DEFAULT;
    uint64_t rankDim_ = 0;
    double fullWaveFill_ = 1.0;
    double aRowBytes_ = 0.0;
    double bBytes_ = 0.0;
    double bReloadTime_ = 0.0;
    double residentBytes_ = 0.0;

    // PerBlock 每行耗时（μs）。核内部分按满核预计算，GM 读写按整芯片带宽估算。
    double perBlockAicUsPerRow_ = 0.0;
    double perBlockVecUsPerRow_ = 0.0;
    double perBlockMte2UsPerRow_ = 0.0;
    double perBlockMte3UsPerRow_ = 0.0;
};

#endif // MMRS_MATMUL_PERFORMANCE_ARCH92_H
