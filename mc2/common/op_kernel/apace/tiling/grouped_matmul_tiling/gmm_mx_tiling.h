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
 * \file gmm_mx_tiling.h
 * \brief MX 量化 GroupedMatmul tiling
 *
 */
#pragma once

#include <algorithm>
#include <cstdint>

#include "../../utils/apace_common_utils.h"
#include "../../utils/apace_constant.h"
#include "gmm_tiling_data.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"

inline constexpr uint64_t GMM_MTE2_MIN_LOAD_SIZE = 64UL * 1024UL;

// Original grouped problem shape provided by the caller.
struct QuantGroupedMatmulTilingArgs {
    uint32_t groupNum{0U};
    uint64_t m{0UL};
    uint64_t n{0UL};
    uint64_t k{0UL};
    bool transB{true};
    bool weightNz{false};
    bool hasBias{false};
};

// Static hardware information queried from the Ascend platform runtime.
struct QuantGroupedMatmulPlatformInfo {
    uint64_t aicNum{0UL};
    uint64_t aivNum{0UL};
    uint64_t ubSize{0UL};
    uint64_t l1Size{512 * 1024UL};
    uint64_t l2Size{0UL};
    uint64_t l0cSize{256 * 1024UL};
    uint64_t l0aSize{0UL};
    uint64_t l0bSize{0UL};
    uint64_t btSize{0UL};
    platform_ascendc::SocVersion socVersion{};
};

struct QuantGroupedMatmulRunInfo {
    uint64_t baseM{0UL};
    uint64_t baseN{0UL};
    uint64_t baseK{0UL};
    uint64_t kAL1{0UL};
    uint64_t kBL1{0UL};
    uint64_t scaleKL1{0UL};
    uint8_t dbL0C{1U};
    uint64_t depthA1{1UL};
    uint64_t depthB1{1UL};
    uint64_t stepKa{1UL};
    uint64_t stepKb{1UL};
    uint32_t scaleFactorA{1U};
    uint32_t scaleFactorB{1U};
};

template <mm::DataType dataType>
class QuantGroupedMatmulMxTiling {
public:
    void GetTilingData(const char* opName, uint32_t numOfGroups, uint32_t m, uint32_t n, uint32_t k, bool transB,
                       bool weightNz, bool hasBias, GroupedTilingData& tilingData)
    {
        args_ = {};
        platformInfo_ = {};
        runInfo_ = {};

        InitCompileInfo();
        InitShapeArgs(numOfGroups, m, n, k, transB, weightNz, hasBias);
        DoOpTiling(tilingData);
        PrintTilingData(opName, tilingData);
    }

private:
    QuantGroupedMatmulTilingArgs args_{};
    QuantGroupedMatmulPlatformInfo platformInfo_{};
    QuantGroupedMatmulRunInfo runInfo_{};

    void InitCompileInfo()
    {
        auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
        platformInfo_.aicNum = ascendcPlatform->GetCoreNumAic();
        platformInfo_.aivNum = ascendcPlatform->GetCoreNumAiv();
        platformInfo_.socVersion = ascendcPlatform->GetSocVersion();
        ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, platformInfo_.ubSize);
        ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L1, platformInfo_.l1Size);
        ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, platformInfo_.l0aSize);
        ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, platformInfo_.l0bSize);
        ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, platformInfo_.l0cSize);
        ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::L2, platformInfo_.l2Size);
        ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::BT, platformInfo_.btSize);
    }

    void InitShapeArgs(uint32_t numOfGroups, uint32_t m, uint32_t n, uint32_t k, bool transB, bool weightNz,
                       bool hasBias)
    {
        CHECK_COND(numOfGroups > 0U && m > 0U && n > 0U && k > 0U,
                   "numOfGroups, m, n and k must be greater than zero.");
        CHECK_COND(!weightNz, "NZ weight is not supported yet for MX quant grouped matmul tiling "
                              "(tiling NZ branches unverified, see design decision #5).");
        args_.groupNum = numOfGroups;
        args_.m = m;
        args_.n = n;
        args_.k = k;
        args_.transB = transB;
        args_.weightNz = weightNz;
        args_.hasBias = hasBias;
    }

    uint64_t GetTensorStorageBytes(uint64_t elemCount) const
    {
        return GetSizeWithDataType<dataType>(elemCount);
    }

    void CalcBasicBlock()
    {
        runInfo_.baseM = Align(std::min<uint64_t>(args_.m, 256UL), CUBE_BLOCK);
        runInfo_.baseN = std::min<uint64_t>(args_.n, 256UL);
        runInfo_.baseN = args_.transB ? Align(runInfo_.baseN, CUBE_BLOCK) :
                                        Align(runInfo_.baseN, (dataType == mm::DataType::DT_FLOAT4_E2M1) ? 32UL : 64UL);
        // transA is fixed false, so K is always the reduction inner axis.
        // When transB=false, N is also B's packed inner axis and must be 64-aligned.
        if (!args_.transB && dataType == mm::DataType::DT_FLOAT4_E2M1) {
            runInfo_.baseN = Align(runInfo_.baseN, 64UL);
        }
        runInfo_.baseK = Align(std::min<uint64_t>(args_.k, (dataType == mm::DataType::DT_FLOAT4_E2M1) ? 256UL : 128UL),
                               TILING_MXFP_DIVISOR_SIZE);
        runInfo_.dbL0C = (runInfo_.baseM * runInfo_.baseN * DATA_SIZE_L0C * DB_SIZE <= platformInfo_.l0cSize) ?
                             static_cast<uint8_t>(DB_SIZE) :
                             1U;
    }

    uint64_t GetDepthA1B1(uint64_t leftSize, uint64_t perDepthSize, uint64_t depthInit)
    {
        if (depthInit > 1UL && perDepthSize > DB_SIZE * GMM_MTE2_MIN_LOAD_SIZE) {
            return depthInit;
        }
        if (perDepthSize == 0UL) {
            return depthInit;
        }
        uint64_t depthScale = leftSize / perDepthSize;
        if (depthInit > 1UL) {
            uint64_t baseKSize = GetTensorStorageBytes(runInfo_.baseK);
            while ((depthScale * baseKSize) % BASIC_BLOCK_SIZE_512 != 0UL &&
                   (depthScale * baseKSize) > BASIC_BLOCK_SIZE_512) {
                depthScale -= 1UL;
            }
            if ((depthScale * baseKSize) % BASIC_BLOCK_SIZE_512 != 0UL &&
                (depthScale * baseKSize) >= BASIC_BLOCK_SIZE_256) {
                depthScale = BASIC_BLOCK_SIZE_256 / std::max<uint64_t>(1UL, baseKSize);
            }
            depthScale = std::max<uint64_t>(depthScale, 1UL);
        } else {
            depthScale = 1UL;
            while (depthScale * perDepthSize < leftSize) {
                depthScale *= NUM_TWO;
            }
            depthScale = (depthScale == 1UL) ? depthScale : (depthScale / NUM_TWO);
        }
        return depthInit * depthScale;
    }

    uint64_t GetDepthWithHighBW(uint64_t mnL1) const
    {
        uint64_t baseKSize = GetTensorStorageBytes(runInfo_.baseK);
        uint64_t depth =
            Align(CeilDiv<uint64_t>(GMM_MTE2_MIN_LOAD_SIZE, std::max<uint64_t>(1UL, mnL1)), BASIC_BLOCK_SIZE_256) /
            std::max<uint64_t>(1UL, baseKSize) * DB_SIZE;
        uint64_t pow2Depth = NUM_TWO;
        while (pow2Depth < depth) {
            pow2Depth *= NUM_TWO;
        }
        return std::min<uint64_t>(pow2Depth, CeilDiv<uint64_t>(args_.k, runInfo_.baseK) * DB_SIZE);
    }

    void ModifyDepthForUnalign(uint64_t leftL1Size, uint64_t baseASize, uint64_t baseBSize, uint64_t baseScaleABSize)
    {
        if (args_.k % BASIC_BLOCK_SIZE_128 == 0UL) {
            return;
        }
        if (runInfo_.depthA1 <= runInfo_.depthB1) {
            uint64_t leftASize = leftL1Size - runInfo_.depthB1 * baseBSize - runInfo_.depthB1 * baseScaleABSize;
            while (runInfo_.depthA1 * NUM_TWO * baseASize <= leftASize) {
                runInfo_.depthA1 *= NUM_TWO;
            }
            if (runInfo_.depthA1 * baseASize + runInfo_.depthB1 * baseBSize +
                    std::max(runInfo_.depthA1, runInfo_.depthB1) * baseScaleABSize >
                leftL1Size) {
                runInfo_.depthA1 = runInfo_.depthB1;
            }
        } else if (args_.transB && !args_.weightNz) {
            uint64_t leftBSize = leftL1Size - runInfo_.depthA1 * baseASize - runInfo_.depthA1 * baseScaleABSize;
            while (runInfo_.depthB1 * NUM_TWO * baseBSize <= leftBSize) {
                runInfo_.depthB1 *= NUM_TWO;
            }
            if (runInfo_.depthA1 * baseASize + runInfo_.depthB1 * baseBSize +
                    std::max(runInfo_.depthA1, runInfo_.depthB1) * baseScaleABSize >
                leftL1Size) {
                runInfo_.depthB1 = runInfo_.depthA1;
            }
        }
    }

    void CalStepKs()
    {
        runInfo_.stepKa = runInfo_.depthA1 == 1UL ? 1UL : runInfo_.depthA1 / DB_SIZE;
        runInfo_.stepKb = runInfo_.depthB1 == 1UL ? 1UL : runInfo_.depthB1 / DB_SIZE;

        if (runInfo_.stepKa * runInfo_.baseK > args_.k) {
            runInfo_.stepKa = CeilDiv<uint64_t>(args_.k, runInfo_.baseK);
        }
        if (runInfo_.stepKb * runInfo_.baseK >= args_.k) {
            runInfo_.stepKb = CeilDiv<uint64_t>(args_.k, runInfo_.baseK);
        }
        if (runInfo_.stepKa >= runInfo_.stepKb && runInfo_.stepKa * runInfo_.baseK < args_.k) {
            runInfo_.stepKa = runInfo_.stepKa / runInfo_.stepKb * runInfo_.stepKb;
        }
        if (runInfo_.stepKb > runInfo_.stepKa && runInfo_.stepKb * runInfo_.baseK < args_.k) {
            runInfo_.stepKb = runInfo_.stepKb / runInfo_.stepKa * runInfo_.stepKa;
        }

        runInfo_.depthA1 = runInfo_.stepKa * DB_SIZE;
        runInfo_.depthB1 = runInfo_.stepKb * DB_SIZE;
    }

    bool CalScaleFactors()
    {
        uint64_t baseASize = GetTensorStorageBytes(runInfo_.baseM * runInfo_.baseK);
        uint64_t baseBSize = GetTensorStorageBytes(runInfo_.baseN * runInfo_.baseK);
        uint64_t baseScaleASize = CeilDiv<uint64_t>(runInfo_.baseK, MX_GROUP_SIZE) * runInfo_.baseM;
        uint64_t baseScaleBSize = CeilDiv<uint64_t>(runInfo_.baseK, MX_GROUP_SIZE) * runInfo_.baseN;
        uint64_t leftL1Size =
            platformInfo_.l1Size - CalcBiasL1Size() - (runInfo_.depthA1 * baseASize + runInfo_.depthB1 * baseBSize);
        uint32_t scaleInit = static_cast<uint32_t>(
            leftL1Size / (std::max(runInfo_.depthA1, runInfo_.depthB1) * (baseScaleASize + baseScaleBSize)));
        CHECK_COND(scaleInit > 0U, "MX per-group: scaleFactor init is 0 (check m/n/k and L1 tiling).");

        uint32_t scaleFactorAMax = std::min<uint32_t>(
            static_cast<uint32_t>(GMM_MTE2_MIN_LOAD_SIZE / std::max<uint64_t>(1UL, baseScaleASize)), SCALER_FACTOR_MAX);
        uint32_t scaleFactorBMax = std::min<uint32_t>(
            static_cast<uint32_t>(GMM_MTE2_MIN_LOAD_SIZE / std::max<uint64_t>(1UL, baseScaleBSize)), SCALER_FACTOR_MAX);
        uint32_t scaleFactorA = static_cast<uint32_t>(CeilDiv<uint64_t>(args_.k, runInfo_.stepKa * runInfo_.baseK));
        uint32_t scaleFactorB = static_cast<uint32_t>(CeilDiv<uint64_t>(args_.k, runInfo_.stepKb * runInfo_.baseK));
        runInfo_.scaleFactorA = std::max<uint32_t>(SCALER_FACTOR_MIN, scaleFactorA);
        runInfo_.scaleFactorB = std::max<uint32_t>(SCALER_FACTOR_MIN, scaleFactorB);
        runInfo_.scaleFactorA = std::min<uint32_t>(scaleFactorAMax, runInfo_.scaleFactorA);
        runInfo_.scaleFactorB = std::min<uint32_t>(scaleFactorBMax, runInfo_.scaleFactorB);

        if (runInfo_.scaleFactorA > scaleInit && runInfo_.scaleFactorB > scaleInit) {
            if (runInfo_.depthA1 >= runInfo_.depthB1) {
                runInfo_.scaleFactorB =
                    static_cast<uint32_t>(scaleInit * runInfo_.depthA1 / std::max<uint64_t>(1UL, runInfo_.depthB1));
                runInfo_.scaleFactorA = scaleInit;
            } else {
                runInfo_.scaleFactorA =
                    static_cast<uint32_t>(scaleInit * runInfo_.depthB1 / std::max<uint64_t>(1UL, runInfo_.depthA1));
                runInfo_.scaleFactorB = scaleInit;
            }
        }
        return true;
    }

    uint64_t CalcBiasL1Size() const
    {
        return args_.hasBias ? DB_SIZE * Align(runInfo_.baseN, CUBE_BLOCK) * DATA_SIZE_FP32 : 0UL;
    }

    bool CalcL1Tiling()
    {
        uint64_t leftL1Size = platformInfo_.l1Size - CalcBiasL1Size();
        uint64_t baseASize = GetTensorStorageBytes(runInfo_.baseM * runInfo_.baseK);
        uint64_t baseBSize = GetTensorStorageBytes(runInfo_.baseN * runInfo_.baseK);
        uint64_t alignedGroups = Align(CeilDiv<uint64_t>(runInfo_.baseK, MX_GROUP_SIZE), TILING_MXFP_MULTI_BASE_SIZE);
        uint64_t baseScaleASize = alignedGroups * runInfo_.baseM;
        uint64_t baseScaleBSize = alignedGroups * runInfo_.baseN;
        uint64_t baseL1Size = baseASize + baseBSize + baseScaleASize + baseScaleBSize;
        CHECK_COND(leftL1Size >= baseL1Size, "L1 space overflow. Free L1 smaller than base tile.");

        uint64_t depthInit = GetDepthA1B1(leftL1Size, baseL1Size, 1UL);
        runInfo_.depthA1 = GetDepthWithHighBW(std::min<uint64_t>(args_.m, runInfo_.baseM));
        runInfo_.depthB1 = GetDepthWithHighBW(std::min<uint64_t>(args_.n, runInfo_.baseN));
        if (runInfo_.depthA1 * baseASize + runInfo_.depthB1 * baseBSize +
                std::max(runInfo_.depthA1, runInfo_.depthB1) * (baseScaleASize + baseScaleBSize) >
            leftL1Size) {
            runInfo_.depthA1 = depthInit;
            runInfo_.depthB1 = depthInit;
        }
        ModifyDepthForUnalign(leftL1Size, baseASize, baseBSize, baseScaleASize + baseScaleBSize);
        CalStepKs();
        return CalScaleFactors();
    }

    void DoOpTiling(GroupedTilingData& tilingData)
    {
        CalcBasicBlock();
        CHECK_COND(CalcL1Tiling(), "CalL1Tiling failed.");

        runInfo_.kAL1 = std::min<uint64_t>(runInfo_.stepKa * runInfo_.baseK, args_.k);
        runInfo_.kBL1 = std::min<uint64_t>(runInfo_.stepKb * runInfo_.baseK, args_.k);
        runInfo_.kAL1 = Align(runInfo_.kAL1, TILING_MXFP_DIVISOR_SIZE);
        runInfo_.kBL1 = Align(runInfo_.kBL1, TILING_MXFP_DIVISOR_SIZE);

        uint64_t scaleK =
            std::min<uint64_t>(std::max<uint64_t>(static_cast<uint64_t>(runInfo_.scaleFactorA) * runInfo_.stepKa,
                                                  static_cast<uint64_t>(runInfo_.scaleFactorB) * runInfo_.stepKb) *
                                   runInfo_.baseK,
                               args_.k);
        scaleK = Align(scaleK, TILING_MXFP_DIVISOR_SIZE);
        runInfo_.scaleKL1 = scaleK;

        tilingData = {};
        tilingData.groupNum = static_cast<uint32_t>(args_.groupNum);
        tilingData.m = static_cast<uint32_t>(args_.m);
        tilingData.n = static_cast<uint32_t>(args_.n);
        tilingData.k = static_cast<uint32_t>(args_.k);
        tilingData.baseM = static_cast<uint32_t>(runInfo_.baseM);
        tilingData.baseN = static_cast<uint32_t>(runInfo_.baseN);
        tilingData.baseK = static_cast<uint32_t>(runInfo_.baseK);
        tilingData.kAL1 = static_cast<uint32_t>(runInfo_.kAL1);
        tilingData.kBL1 = static_cast<uint32_t>(runInfo_.kBL1);
        tilingData.scaleKL1 = static_cast<uint32_t>(runInfo_.scaleKL1);
        tilingData.usedCoreNum = static_cast<uint32_t>(std::max<uint64_t>(1UL, platformInfo_.aicNum));
        tilingData.isBias = static_cast<uint8_t>(args_.hasBias);
        tilingData.dbL0C = runInfo_.dbL0C;
    }

    void PrintTilingData(const char* opName, const GroupedTilingData& tilingData) const
    {
        OP_LOGD(opName, "[QuantGroupedMatmul Tiling Data]");
        OP_LOGD(opName, "  transB             : %s", args_.transB ? "true" : "false");
        OP_LOGD(opName, "  groupNum           : %u", tilingData.groupNum);
        OP_LOGD(opName, "  m                  : %u", tilingData.m);
        OP_LOGD(opName, "  n                  : %u", tilingData.n);
        OP_LOGD(opName, "  k                  : %u", tilingData.k);
        OP_LOGD(opName, "  baseM              : %u", tilingData.baseM);
        OP_LOGD(opName, "  baseN              : %u", tilingData.baseN);
        OP_LOGD(opName, "  baseK              : %u", tilingData.baseK);
        OP_LOGD(opName, "  kAL1               : %u", tilingData.kAL1);
        OP_LOGD(opName, "  kBL1               : %u", tilingData.kBL1);
        OP_LOGD(opName, "  scaleKL1           : %u", tilingData.scaleKL1);
        OP_LOGD(opName, "  usedCoreNum        : %u", tilingData.usedCoreNum);
        OP_LOGD(opName, "  isBias             : %u", tilingData.isBias);
        OP_LOGD(opName, "  dbL0C              : %u", tilingData.dbL0C);
    }
};
