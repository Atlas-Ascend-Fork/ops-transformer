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
 * \file matmul_performance_arch92.cpp
 * \brief Matmul cost model for ReduceScatter pipeline tiling.
 */
#include "matmul_performance_arch92.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include "common/include/op_host/op_const_def_transformer.h"
#include "mc2_log.h"
#include "op_host/op_tiling/matmul_performance.h"
#include "util/math_util.h"

namespace {
constexpr double PIPELINE_CUBE_UTIL = 0.9655;
constexpr double MM_FIXED_OVERHEAD_US = 6.650118;
constexpr double PERBLOCK_SLICE_OVERHEAD_US = 3.2;
constexpr double UNALIGNED_N_SERIAL_FRACTION = 0.38;
constexpr double TAIL_RECOVERY_FRACTION = 0.5;
constexpr double L2_RESIDENT_FRACTION = 0.75;
constexpr double UNALIGNED_WRITE_EFFICIENCY = 0.1; // 非对齐写回相对连续写回的经验效率
constexpr uint64_t DEFAULT_L2_BYTES = 32UL * 1024 * 1024;
constexpr uint64_t CUBE_ALIGN = 16;
constexpr uint64_t MIN_WAVES = 2;
constexpr uint64_t BASE_M_SPLIT_FACTOR = 2;
constexpr double FP4_ELEMENT_BYTES = 0.5;

double InputElementBytes(ge::DataType dtype)
{
    if (dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_FLOAT4_E1M2 || dtype == Ops::Transformer::DT_HIFLOAT4) {
        return FP4_ELEMENT_BYTES;
    }
    return static_cast<double>(ge::GetSizeByDataType(dtype));
}

double GetPlatformRate(fe::PlatFormInfos& platformInfo, const std::string& section, const std::string& key)
{
    std::string value;
    if (!platformInfo.GetPlatformRes(section, key, value)) {
        return 0.0;
    }
    std::istringstream input(value);
    double rate = 0.0;
    return (input >> rate) && input.eof() && std::isnormal(rate) && rate > 0.0 ? rate : 0.0;
}

// 平台缺少速率时，仅对有配置的流水估时。
double TransferTime(double bytes, double bytesPerUs)
{
    return bytesPerUs > 0.0 ? bytes / bytesPerUs : 0.0;
}
} // namespace

MatmulPerformanceArch92::MatmulPerformanceArch92(const mc2tiling::TilingArgs& args)
    : aType_(args.geAType),
      bType_(args.geBType),
      rankDim_(args.rankDim)
{
    shape_.mValue = args.mValue;
    shape_.nValue = args.nValue;
    shape_.kValue = args.kValue;
    shape_.coreNum = args.aicCoreNum;
    shape_.outMatrixCDtypeSize = args.outputDtypeSize;
}

ge::graphStatus MatmulPerformanceArch92::SetBaseTiling(uint64_t baseM, uint64_t baseN, uint64_t usedCoreNum,
                                                       mc2tiling::Mc2QuantMode quantMode)
{
    OP_TILING_CHECK(baseM == 0 || baseN == 0 || usedCoreNum == 0 || usedCoreNum > shape_.coreNum,
                    OP_LOGE("MatmulReduceScatter", "invalid Matmul probe: baseM=%lu, baseN=%lu, usedCoreNum=%lu", baseM,
                            baseN, usedCoreNum),
                    return ge::GRAPH_FAILED);
    OP_LOGD("MatmulReduceScatter", "formulaic Matmul probe: M=%lu, baseM=%lu, baseN=%lu, usedCoreNum=%lu",
            shape_.mValue * rankDim_, baseM, baseN, usedCoreNum);
    shape_.baseM = baseM;
    shape_.baseN = baseN;
    usedCoreNum_ = usedCoreNum;
    quantMode_ = quantMode;
    return ge::GRAPH_SUCCESS;
}

double MatmulPerformanceArch92::CalcWaveFill(uint64_t tileSize) const
{
    const auto& shape = shape_;
    // PerTensor 按 rank 独立取整后合并分核；PerBlock 逐 batch 分核，按单个 batch 估算利用率。
    const bool isPerTensor = quantMode_ == mc2tiling::Mc2QuantMode::PERTENSOR_MODE;
    const bool isPerBlock = IsPerBlock();
    const uint64_t rows = (isPerTensor || isPerBlock) ? tileSize : tileSize * rankDim_;
    uint64_t baseM = mc2tiling::AlignUp(std::min(rows, shape.baseM), CUBE_ALIGN);
    const uint64_t baseN = mc2tiling::AlignUp(std::min(shape.nValue, shape.baseN), CUBE_ALIGN);
    const uint64_t nBlocks = Ops::Base::CeilDiv(shape.nValue, baseN);
    const uint64_t blocksPerRow = isPerTensor ? nBlocks * rankDim_ : nBlocks;
    uint64_t blocks = Ops::Base::CeilDiv(rows, baseM) * blocksPerRow;
    // PerBlock 每片独立分核，尾轮即使重切仍有逐组同步开销，按完整轮次估时。
    const uint64_t cores = isPerBlock ? shape.coreNum : usedCoreNum_;
    if (!isPerTensor && !isPerBlock && blocks < MIN_WAVES * cores && baseM % (BASE_M_SPLIT_FACTOR * CUBE_ALIGN) == 0 &&
        baseM < rows) {
        baseM /= BASE_M_SPLIT_FACTOR;
        blocks = Ops::Base::CeilDiv(rows, baseM) * blocksPerRow;
    }
    return static_cast<double>(blocks) / (Ops::Base::CeilDiv(blocks, cores) * cores);
}

void MatmulPerformanceArch92::ConfigurePerBlockCosts(double computeUsPerRow, double mte2UsPerRow, double ddrBw,
                                                     const PlatformParams& params)
{
    const auto& shape = shape_;
    constexpr uint64_t GROUP_K = 128;
    constexpr uint32_t DEFAULT_VECTOR_FP32_ELEMENTS = 64;
    uint32_t vectorBytes = params.vectorBytes;
    OP_TILING_CHECK(vectorBytes == 0 || vectorBytes % sizeof(float) != 0,
                    OP_LOGW("MatmulReduceScatter", "Matmul platform: vector width fallback to %u FP32 elements.",
                            DEFAULT_VECTOR_FP32_ELEMENTS),
                    vectorBytes = DEFAULT_VECTOR_FP32_ELEMENTS * sizeof(float));
    const uint64_t vectorElements = vectorBytes / sizeof(float);
    const double vecFreq = params.vecFreq > 0 ? params.vecFreq : shape.cyclePerMicroSec;
    const uint64_t aivNum = params.aivNum > 0 ? params.aivNum : shape.coreNum;
    const double aicCyclesPerUs = shape.cyclePerMicroSec * shape.coreNum;
    const double aivCyclesPerUs = vecFreq * aivNum;
    const double groups = Ops::Base::CeilDiv(shape.kValue, GROUP_K);
    const double fixN = mc2tiling::AlignUp(shape.nValue, CUBE_ALIGN);

    // Fixpipe 逐组搬运 FP32 部分和，缺少专用速率时沿用每拍一个向量的估算。
    const double fixBytesPerCycle = params.l0CToUbRate > 0 ? params.l0CToUbRate : vectorBytes;
    const double fixWork = fixN * groups * sizeof(float) / fixBytesPerCycle;
    // 向量侧每组按两读一写计算，最后一组结束后只转换一次。
    const double vecWork = Ops::Base::CeilDiv(shape.nValue, vectorElements) * THREE * groups;
    const double castWork = shape.outMatrixCDtypeSize == sizeof(float) ?
                                0.0 :
                                fixN * (sizeof(float) + shape.outMatrixCDtypeSize) / vectorBytes;
    // MTE3 写回同时受 UB 搬出和外存带宽限制，只有一级可用时取该级带宽。
    const double ubBw = params.ubToDdrRate * aivCyclesPerUs;
    const double writeBw = ubBw > 0 && ddrBw > 0 ? std::min(ubBw, ddrBw) : std::max(ubBw, ddrBw);
    perBlockAicUsPerRow_ = std::max(computeUsPerRow, fixWork / aicCyclesPerUs);
    perBlockVecUsPerRow_ = (vecWork + castWork) / aivCyclesPerUs;
    perBlockMte2UsPerRow_ = mte2UsPerRow;
    perBlockMte3UsPerRow_ = TransferTime(static_cast<double>(shape.nValue) * shape.outMatrixCDtypeSize, writeBw);
}

double MatmulPerformanceArch92::PerBlockTimePerRow(double fill) const
{
    constexpr double HALF_MTE3_CONTENTION_FACTOR = 0.25;
    // 每片独立分核。仅核内工作量受尾轮影响，带宽耗时不随空核比例放大。
    const double aicTime = std::max(perBlockAicUsPerRow_ / fill, perBlockMte2UsPerRow_);
    const double vecTime = perBlockVecUsPerRow_ / fill;
    const double writeTime = perBlockMte3UsPerRow_;
    // FP32 写回后等待 MTE3；半精度分两段转换和写回，估计较短流水有 25% 无法重叠。
    const double aivTime =
        shape_.outMatrixCDtypeSize == sizeof(float) ?
            vecTime + writeTime :
            std::max(vecTime, writeTime) + HALF_MTE3_CONTENTION_FACTOR * std::min(vecTime, writeTime);
    return std::max(aicTime, aivTime);
}

double MatmulPerformanceArch92::StartupTime() const
{
    // 每片估时已包含步进开销，首片从原固定开销中扣回，保证单片总开销不变。
    return IsPerBlock() ? MM_FIXED_OVERHEAD_US - PERBLOCK_SLICE_OVERHEAD_US : MM_FIXED_OVERHEAD_US;
}

double MatmulPerformanceArch92::MatmulTime(uint64_t tileSize) const
{
    if (tileSize == 0) {
        return 0.0;
    }
    // ReduceScatter 的每片计算覆盖全部 rank。整片复用已算出的分核利用率。
    const bool isFullMatrix = tileSize == shape_.mValue;
    const double fill = isFullMatrix ? fullWaveFill_ : CalcWaveFill(tileSize);
    const double rows = tileSize * static_cast<double>(rankDim_);
    double time = 0.0;
    if (IsPerBlock()) {
        time = rows * PerBlockTimePerRow(fill) + PERBLOCK_SLICE_OVERHEAD_US;
    } else {
        const double fillFactor = 1.0 + TAIL_RECOVERY_FRACTION * std::max(0.0, fullWaveFill_ / fill - 1.0);
        time = rows * matmulGradient_ * fillFactor;
    }
    // 整矩阵首搬已计入梯度；仅在切片挤出原本可驻留的 B 时计入额外重读。
    const double aBytes = rows * aRowBytes_;
    if (!isFullMatrix && rankDim_ > 1 && bBytes_ <= residentBytes_ && bBytes_ + aBytes > residentBytes_) {
        time += bReloadTime_;
    }
    return time;
}

void MatmulPerformanceArch92::Configure(fe::PlatFormInfos* platformInfo)
{
    auto& shape = shape_;
    PlatformParams params{};
    if (platformInfo != nullptr) {
        platform_ascendc::PlatformAscendC platform(platformInfo);
        params.cubeFreq = GetPlatformRate(*platformInfo, "AICoreSpec", "cube_freq");
        params.l0ARate = GetPlatformRate(*platformInfo, "AICoreMemoryRates", "l1_to_l0_a_rate");
        params.l0BRate = GetPlatformRate(*platformInfo, "AICoreMemoryRates", "l1_to_l0_b_rate");
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, params.l2Bytes);
        platform.GetCoreMemBw(platform_ascendc::CoreMemType::HBM, params.ddrRate);
        platform.GetCoreMemBw(platform_ascendc::CoreMemType::L2, params.l2Rate);
        if (IsPerBlock()) {
            params.vectorBytes = platform.GetVecRegLen();
            params.aivNum = platform.GetCoreNumAiv();
            params.vecFreq = GetPlatformRate(*platformInfo, "VectorCoreSpec", "vec_freq");
            params.l0CToUbRate = GetPlatformRate(*platformInfo, "AICoreMemoryRates", "l0_c_to_ub_rate");
            params.ubToDdrRate = GetPlatformRate(*platformInfo, "VectorCoreMemoryRates", "ub_to_ddr_rate");
        }
    }
    shape.cyclePerMicroSec =
        params.cubeFreq > 0 ? params.cubeFreq : MatmulPerformance::CYCLE_PER_MICRO_SEC_NPUARCH_3510;
    DumpPlatformParams(params);

    const double aElementBytes = InputElementBytes(aType_);
    const double bElementBytes = InputElementBytes(bType_);

    // Cube 每拍计算 16 × C0 × 16 次乘加，scale 只计入搬运量。
    constexpr double CUBE_INPUT_BYTES = 32.0;
    const double c0 = CUBE_INPUT_BYTES / aElementBytes;
    shape.computesPerCycle = CUBE_ALIGN * c0 * CUBE_ALIGN;

    double rowScaleBytes = 0.0;
    if (quantMode_ == mc2tiling::Mc2QuantMode::MXFP_MODE) {
        // MX 的两个 32 元素 scale 成对补齐。HiFP4 每 64 个元素使用一个 32 位 scale。
        constexpr uint64_t SCALE_K_COVERAGE = 64;
        constexpr uint64_t MX_SCALE_BYTES = 2;
        constexpr uint64_t HIF4_SCALE_BYTES = 4;
        const uint64_t scaleBytes = aType_ == Ops::Transformer::DT_HIFLOAT4 ? HIF4_SCALE_BYTES : MX_SCALE_BYTES;
        rowScaleBytes = Ops::Base::CeilDiv(shape.kValue, SCALE_K_COVERAGE) * scaleBytes;
    }
    aRowBytes_ = shape.kValue * aElementBytes + rowScaleBytes;
    const double bRowBytes = shape.kValue * bElementBytes + rowScaleBytes;
    bBytes_ = static_cast<double>(shape.nValue) * bRowBytes;
    ConfigurePipelineCosts(bRowBytes, params);
}

void MatmulPerformanceArch92::DumpPlatformParams(const PlatformParams& params) const
{
    OP_LOGD("MatmulReduceScatter", "Matmul platform: cores=%lu, cube_freq=%.12g MHz (%s), l2_size=%lu B (%s)",
            shape_.coreNum, shape_.cyclePerMicroSec, params.cubeFreq > 0 ? "platform" : "fallback",
            params.l2Bytes > 0 ? params.l2Bytes : DEFAULT_L2_BYTES, params.l2Bytes > 0 ? "platform" : "fallback");
    OP_LOGD("MatmulReduceScatter",
            "Matmul platform: rates (B/cycle, 0=unavailable): ddr_rate=%lu, l2_rate=%lu, l1_to_l0_a_rate=%.12g, "
            "l1_to_l0_b_rate=%.12g",
            params.ddrRate, params.l2Rate, params.l0ARate, params.l0BRate);
    if (IsPerBlock()) {
        OP_LOGD("MatmulReduceScatter",
                "Matmul platform: PerBlock (0=unavailable): vector_reg_width=%u B, aiv_cores=%u, vec_freq=%.12g MHz, "
                "l0_c_to_ub_rate=%.12g B/cycle, ub_to_ddr_rate=%.12g B/cycle",
                params.vectorBytes, params.aivNum, params.vecFreq, params.l0CToUbRate, params.ubToDdrRate);
    }
}

double MatmulPerformanceArch92::CalcCoreTime(double bRowBytes, const PlatformParams& params) const
{
    // Cube 按整矩阵的分核利用率估时，PerBlock 单独处理每个 batch 的尾轮。
    const auto& shape = shape_;
    const double computeRate = shape.computesPerCycle * shape.cyclePerMicroSec * PIPELINE_CUBE_UTIL;
    const double capacity = IsPerBlock() ? computeRate * shape.coreNum : computeRate * usedCoreNum_ * fullWaveFill_;
    const double cubeTime = static_cast<double>(shape.mValue) * rankDim_ * shape.nValue * shape.kValue / capacity;

    // MTE1 按单核从 L1 分别搬至 L0A、L0B 的耗时求和。
    const double blockComputeTime = static_cast<double>(shape.baseM) * shape.baseN * shape.kValue / computeRate;
    const double l0ABw = params.l0ARate * shape.cyclePerMicroSec;
    const double l0BBw = params.l0BRate * shape.cyclePerMicroSec;
    const double blockLoadTime =
        TransferTime(shape.baseM * aRowBytes_, l0ABw) + TransferTime(shape.baseN * bRowBytes, l0BBw);
    return cubeTime * std::max(1.0, blockLoadTime / blockComputeTime);
}

void MatmulPerformanceArch92::ConfigurePipelineCosts(double bRowBytes, const PlatformParams& params)
{
    const double l2Capacity = params.l2Bytes > 0 ? params.l2Bytes : DEFAULT_L2_BYTES;
    residentBytes_ = l2Capacity * L2_RESIDENT_FRACTION;

    const auto& shape = shape_;
    const double totalM = static_cast<double>(shape.mValue) * rankDim_;
    const double n = shape.nValue;
    fullWaveFill_ = CalcWaveFill(shape.mValue);
    const double coreTime = CalcCoreTime(bRowBytes, params);

    // 单核每拍字节数换算为整卡每微秒字节数。只有一级可用时不计缓存收益。
    const double cyclesPerUs = shape.cyclePerMicroSec * shape.coreNum;
    const double ddrBw = (params.ddrRate > 0 ? params.ddrRate : params.l2Rate) * cyclesPerUs;
    const double l2Bw = std::max(params.ddrRate, params.l2Rate) * cyclesPerUs;
    const double missUsPerByte = TransferTime(1.0, ddrBw) - TransferTime(1.0, l2Bw);
    bReloadTime_ = bBytes_ * missUsPerByte;

    // MTE2 首次读取走 HBM，重复读取按 L2 命中率估算带宽。
    const double firstBytes = totalM * aRowBytes_ + bBytes_;
    const double totalReadBytes = totalM * n / shape.baseN * aRowBytes_ + totalM * n / shape.baseM * bRowBytes;
    const double workingSet = shape.baseM * rankDim_ * aRowBytes_ + shape.baseN * bRowBytes;
    const double hitRatio = std::min(1.0, l2Capacity / workingSet);
    const double repeatBandwidth = hitRatio * l2Bw + (1.0 - hitRatio) * ddrBw;
    const double mte2Time =
        TransferTime(firstBytes, ddrBw) + TransferTime(std::max(0.0, totalReadBytes - firstBytes), repeatBandwidth);

    if (IsPerBlock()) {
        ConfigurePerBlockCosts(coreTime / totalM, mte2Time / totalM, ddrBw, params);
        return;
    }

    // Fixpipe 在 N 未按 16 对齐时有部分写回无法与其他流水重叠。
    const bool nUnaligned = shape.nValue % CUBE_ALIGN != 0;
    const double outputBytes = totalM * n * shape.outMatrixCDtypeSize;
    const double fixpipeTime = TransferTime(outputBytes, nUnaligned ? ddrBw * UNALIGNED_WRITE_EFFICIENCY : l2Bw);
    const double nonFixTime = std::max(coreTime, mte2Time);
    double steadyTime =
        std::max(nonFixTime + (nUnaligned ? UNALIGNED_N_SERIAL_FRACTION * fixpipeTime : 0.0), fixpipeTime);
    if (quantMode_ == mc2tiling::Mc2QuantMode::PERTENSOR_MODE && !nUnaligned) {
        // 对齐输出与 MTE2 共享 L2 带宽，超过可驻留容量的部分按 HBM 写回补差。
        const double spillBytes = std::max(0.0, outputBytes - residentBytes_);
        const double memTime = mte2Time + fixpipeTime + spillBytes * missUsPerByte;
        steadyTime = std::max(steadyTime, memTime);
    }
    matmulGradient_ = steadyTime / totalM;
}
