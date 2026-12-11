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
 * \file gmm_no_quant_tiling.h
 * \brief 非量化 GroupedMatmul tiling
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

#include "../../utils/apace_common_utils.h"
#include "../../utils/apace_constant.h"
#include "gmm_tiling_data.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"

constexpr uint64_t PARTA_L1_SIZE = 256UL * 1024UL;

// Original grouped problem shape provided by the caller.
struct GmmNoQuantTilingArgs {
    uint32_t groupNum{0U};
    uint64_t m{0UL};
    uint64_t n{0UL};
    uint64_t k{0UL};
    bool hasBias{false};
};

// Static hardware information queried from the Ascend platform runtime.
struct GmmNoQuantPlatformInfo {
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

struct GroupedNoQuantRunInfo {
    uint64_t baseM{0UL};
    uint64_t baseN{0UL};
    uint64_t baseK{0UL};
    uint64_t stepKa{0UL};
    uint64_t stepKb{0UL};
    uint64_t depthA1{0UL};
    uint64_t depthB1{0UL};
};

template <GmmNoQuantDType aDType, GmmNoQuantDType bDType>
class GroupedNoQuantMatmulTiling {
public:
    void GetTilingData(const char* opName, uint32_t groupNum, uint64_t maxM, uint64_t n, uint64_t k, bool hasBias,
                       GroupedTilingData& tilingData)
    {
        args_ = {};
        platformInfo_ = {};
        runInfo_ = {};

        InitCompileInfo();
        InitShapeArgs(groupNum, maxM, n, k, hasBias);
        DoOpTiling(tilingData);
        PrintTilingData(opName, tilingData);
    }

    // Prefer the context-injected platform info when called from op tiling or UT.
    void SetPlatformInfoPtr(fe::PlatFormInfos* ptr)
    {
        platformInfoPtr_ = ptr;
    }

private:
    GmmNoQuantTilingArgs args_{};
    GmmNoQuantPlatformInfo platformInfo_{};
    GroupedNoQuantRunInfo runInfo_{};
    fe::PlatFormInfos* platformInfoPtr_{nullptr};
    static constexpr uint64_t aDataTypeSize_ = GetNoQuantDataSize<aDType>();
    static constexpr uint64_t bDataTypeSize_ = GetNoQuantDataSize<bDType>();

    void InitCompileInfo()
    {
        std::optional<platform_ascendc::PlatformAscendC> ctxPlatform;
        platform_ascendc::PlatformAscendC* ascendcPlatform = nullptr;
        if (platformInfoPtr_ != nullptr) {
            ctxPlatform.emplace(platformInfoPtr_);
            ascendcPlatform = &(*ctxPlatform);
        } else {
            ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
        }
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

    void InitShapeArgs(uint32_t groupNum, uint64_t maxM, uint64_t n, uint64_t k, bool hasBias)
    {
        CHECK_COND(groupNum >= 1U && maxM > 0UL && n > 0UL && k > 0UL,
                   "groupNum, m, n and k must be greater than zero.");
        args_.groupNum = groupNum;
        args_.m = maxM;
        args_.n = n;
        args_.k = k;
        args_.hasBias = hasBias;
    }

    void CalcBasicBlock()
    {
        runInfo_.baseN = Align(std::min<uint64_t>(args_.n, BASIC_BLOCK_SIZE_256), BASIC_BLOCK_SIZE_16);
        runInfo_.baseK = (platformInfo_.l0bSize / DB_SIZE) / (runInfo_.baseN * bDataTypeSize_);
        runInfo_.baseK = FloorAlign(runInfo_.baseK, BASIC_BLOCK_SIZE_16);
        runInfo_.baseM = (platformInfo_.l0aSize / DB_SIZE) / (runInfo_.baseK * aDataTypeSize_);
        runInfo_.baseM = FloorAlign(runInfo_.baseM, BASIC_BLOCK_SIZE_16);
        runInfo_.baseM = std::min<uint64_t>(runInfo_.baseM, BASIC_BLOCK_SIZE_256);
    }

    void CalcL1Tiling()
    {
        uint64_t reserveBTSize = args_.hasBias ? BIAS_TABLE_NUM * DATA_SIZE_FP32 : 0UL;
        CHECK_COND(platformInfo_.l1Size > reserveBTSize + PARTA_L1_SIZE,
                   "L1 size insufficient for A/B partition after bias reserve.");
        uint64_t totalL1Size = args_.hasBias ? platformInfo_.l1Size - reserveBTSize : platformInfo_.l1Size;
        uint64_t l1ASize = runInfo_.baseM > runInfo_.baseN ? PARTA_L1_SIZE : totalL1Size - PARTA_L1_SIZE;
        uint64_t l1BSize = totalL1Size - l1ASize;
        runInfo_.stepKa = l1ASize / DB_SIZE / (runInfo_.baseM * runInfo_.baseK * aDataTypeSize_);
        runInfo_.stepKb = l1BSize / DB_SIZE / (runInfo_.baseN * runInfo_.baseK * bDataTypeSize_);
        CHECK_COND(runInfo_.stepKa > 0UL && runInfo_.stepKb > 0UL, "stepka or stepkb cannot be 0");
        if (runInfo_.stepKa >= runInfo_.stepKb) {
            runInfo_.stepKa = runInfo_.stepKa / runInfo_.stepKb * runInfo_.stepKb;
        } else {
            runInfo_.stepKb = runInfo_.stepKb / runInfo_.stepKa * runInfo_.stepKa;
        }
        runInfo_.depthA1 = runInfo_.stepKa * DB_SIZE;
        runInfo_.depthB1 = runInfo_.stepKb * DB_SIZE;
    }

    uint32_t FormulateBasicBlock(uint64_t remainCoreNum)
    {
        uint64_t mCnt = CeilDiv(args_.m, runInfo_.baseM);
        uint64_t nCnt = CeilDiv(args_.n, runInfo_.baseN);
        if (mCnt * nCnt >= remainCoreNum) {
            return static_cast<uint32_t>(remainCoreNum);
        }
        if (mCnt <= nCnt) {
            runInfo_.baseM = Align(CeilDiv(args_.m, mCnt), BASIC_BLOCK_SIZE_16);
            mCnt = CeilDiv(args_.m, runInfo_.baseM);
            nCnt = remainCoreNum / mCnt;
            runInfo_.baseN = Align(CeilDiv(args_.n, nCnt), BASIC_BLOCK_SIZE_16);
        } else {
            runInfo_.baseN = Align(CeilDiv(args_.n, nCnt), BASIC_BLOCK_SIZE_16);
            nCnt = CeilDiv(args_.n, runInfo_.baseN);
            mCnt = remainCoreNum / nCnt;
            runInfo_.baseM = Align(CeilDiv(args_.m, mCnt), BASIC_BLOCK_SIZE_16);
        }
        while (runInfo_.baseN >= runInfo_.baseM * NUM_TWO && nCnt < remainCoreNum / NUM_TWO) {
            nCnt = nCnt * NUM_TWO;
            mCnt = remainCoreNum / nCnt;
            runInfo_.baseM = Align(CeilDiv(args_.m, mCnt), BASIC_BLOCK_SIZE_16);
            runInfo_.baseN = Align(CeilDiv(args_.n, nCnt), BASIC_BLOCK_SIZE_16);
            mCnt = CeilDiv(args_.m, runInfo_.baseM);
            nCnt = CeilDiv(args_.n, runInfo_.baseN);
        }
        while (runInfo_.baseM >= runInfo_.baseN * NUM_TWO && mCnt < remainCoreNum / NUM_TWO) {
            mCnt = mCnt * NUM_TWO;
            nCnt = remainCoreNum / mCnt;
            runInfo_.baseM = Align(CeilDiv(args_.m, mCnt), BASIC_BLOCK_SIZE_16);
            runInfo_.baseN = Align(CeilDiv(args_.n, nCnt), BASIC_BLOCK_SIZE_16);
            mCnt = CeilDiv(args_.m, runInfo_.baseM);
            nCnt = CeilDiv(args_.n, runInfo_.baseN);
        }
        mCnt = CeilDiv(args_.m, runInfo_.baseM);
        nCnt = CeilDiv(args_.n, runInfo_.baseN);
        uint64_t kValueAlign = Align(args_.k, BASIC_BLOCK_SIZE_16);
        uint64_t kValueMax = FloorAlign(
            platformInfo_.l0aSize / DB_SIZE / aDataTypeSize_ / std::max<uint64_t>(runInfo_.baseM, runInfo_.baseN),
            BASIC_BLOCK_SIZE_16);
        runInfo_.baseK = std::min<uint64_t>(kValueAlign, kValueMax);
        return static_cast<uint32_t>(std::min<uint64_t>(mCnt * nCnt * args_.groupNum, platformInfo_.aicNum));
    }

    void SetDisableL2Cache(GroupedTilingData& tilingData)
    {
        const uint64_t totalSize = args_.m * args_.k * aDataTypeSize_ +
                                   args_.groupNum * args_.k * args_.n * bDataTypeSize_ +
                                   args_.m * args_.n * aDataTypeSize_;
        tilingData.weightNoL2Cache = (totalSize >= platformInfo_.l2Size) ? 1U : 0U;
    }

    void DoOpTiling(GroupedTilingData& tilingData)
    {
        uint32_t usedCoreNum = static_cast<uint32_t>(platformInfo_.aicNum);
        CalcBasicBlock();
        if (args_.groupNum == 1U) {
            usedCoreNum = FormulateBasicBlock(usedCoreNum);
        }
        CalcL1Tiling();
        SetDisableL2Cache(tilingData);

        tilingData.kAL1 = static_cast<uint32_t>(std::min<uint64_t>(runInfo_.stepKa * runInfo_.baseK, args_.k));
        tilingData.kBL1 = static_cast<uint32_t>(std::min<uint64_t>(runInfo_.stepKb * runInfo_.baseK, args_.k));
        tilingData.groupNum = args_.groupNum;
        tilingData.m = static_cast<uint32_t>(args_.m);
        tilingData.n = static_cast<uint32_t>(args_.n);
        tilingData.k = static_cast<uint32_t>(args_.k);
        tilingData.baseM = static_cast<uint32_t>(runInfo_.baseM);
        tilingData.baseN = static_cast<uint32_t>(runInfo_.baseN);
        tilingData.baseK = static_cast<uint32_t>(runInfo_.baseK);
        tilingData.usedCoreNum = std::max<uint32_t>(usedCoreNum, 1U);
        tilingData.isBias = args_.hasBias ? 1U : 0U;
        tilingData.dbL0C = (runInfo_.baseM * runInfo_.baseN * DATA_SIZE_FP32 * DB_SIZE <= platformInfo_.l0cSize) ?
                               static_cast<uint8_t>(DB_SIZE) :
                               1U;
    }

    void PrintTilingData(const char* opName, const GroupedTilingData& tilingData) const
    {
        OP_LOGD(opName, "[GroupedNoQuantMatmul Tiling Data]");
        OP_LOGD(opName, "  groupNum           : %u", tilingData.groupNum);
        OP_LOGD(opName, "  m (maxM)           : %u", tilingData.m);
        OP_LOGD(opName, "  n                  : %u", tilingData.n);
        OP_LOGD(opName, "  k                  : %u", tilingData.k);
        OP_LOGD(opName, "  baseM              : %u", tilingData.baseM);
        OP_LOGD(opName, "  baseN              : %u", tilingData.baseN);
        OP_LOGD(opName, "  baseK              : %u", tilingData.baseK);
        OP_LOGD(opName, "  kAL1               : %u", tilingData.kAL1);
        OP_LOGD(opName, "  kBL1               : %u", tilingData.kBL1);
        OP_LOGD(opName, "  usedCoreNum        : %u", tilingData.usedCoreNum);
        OP_LOGD(opName, "  isBias             : %u", tilingData.isBias);
        OP_LOGD(opName, "  dbL0C              : %u", tilingData.dbL0C);
        OP_LOGD(opName, "  weightNoL2Cache    : %u", tilingData.weightNoL2Cache);
    }
};
