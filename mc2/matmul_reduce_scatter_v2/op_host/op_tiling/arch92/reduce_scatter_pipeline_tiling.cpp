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
 * \file reduce_scatter_pipeline_tiling.cpp
 * \brief Pipeline tiling for MatmulReduceScatterV2.
 */
#include <algorithm>
#include <limits>
#include "matmul_performance_arch92.h"
#include "../arch35/matmul_reduce_scatter_v2_tiling.h"
#include "../arch35/quant_bmm_reduce_scatter_tiling.h"
#include "mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.h"
#include "mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_strategy.h"
#include "matmul/op_host/op_tiling/matmul_new_tiling_utils.h"
#include "op_host/tiling_templates_registry.h"
#include "../../../op_kernel/matmul_reduce_scatter_v2_apt_tiling_key.h"
#include "../../../../common/matmul/op_host/op_tiling/matmul_hccl_performance_arch35.h"
#include "mc2_log.h"
#include "util/math_util.h"

namespace {
constexpr uint64_t APACE_PER_RANK_M_ALIGN = 256;

// 同一候选的两种片序复用长片和余片的估时。耗时相同时保留余片后置。
double EvaluateTileOrders(const MatmulPerformanceArch92& matmul, const HCCLPerformance960dt& comm, double fixedOverhead,
                          bool allowShortFirst, CutResult& cut)
{
    const double longCompute = matmul.MatmulTime(cut.longTileLen);
    const double longComm = comm.CommTime(cut.longTileLen);
    const double shortCompute = matmul.MatmulTime(cut.shortTileLen);
    const double shortComm = cut.numShortTile > 0 ? comm.CommTime(cut.shortTileLen) : 0.0;
    const auto estimateTime = [&](bool shortAtBack) {
        double computeEnd = fixedOverhead;
        double commEnd = 0.0;
        // 等长段一次推进，既考虑前段通信积压，也考虑后续通信等计算的空档。
        const auto advance = [&](double computeTime, double commTime, uint64_t tiles) {
            const double firstEnd = computeEnd + computeTime + commTime;
            const double followingTime = (tiles - 1) * std::max(computeTime, commTime);
            commEnd = std::max(commEnd + tiles * commTime, firstEnd + followingTime);
            computeEnd += tiles * computeTime;
        };
        if (!shortAtBack) {
            advance(shortCompute, shortComm, ONE);
        }
        advance(longCompute, longComm, cut.numLongTile);
        if (shortAtBack && cut.numShortTile > 0) {
            advance(shortCompute, shortComm, ONE);
        }
        return commEnd;
    };
    const double shortLastTime = estimateTime(true);
    if (cut.numShortTile > 0 && allowShortFirst) {
        const double shortFirstTime = estimateTime(false);
        if (shortFirstTime < shortLastTime) {
            cut.shortTileAtBack = false;
            return shortFirstTime;
        }
    }
    return shortLastTime;
}
} // namespace

namespace optiling {
// 非量化和量化分别预计算 Matmul 基本块，共用流水搜索和原配平回退逻辑。
template <typename Base>
class ReduceScatterTilingArch92 final : public Base {
public:
    using Base::Base;

protected:
    CutResult GetTilingResult() override
    {
        if (this->commMode_ == TPL_AICPU_COMM_MODE && this->args_.rankDim == TWO) {
            MatmulPerformanceArch92 matmul(this->args_);
            if (ProbeMatmulTiling(matmul) == ge::GRAPH_SUCCESS) {
                matmul.Configure(this->context_->GetPlatformInfo());
                CutResult result{};
                if (GetPipelineTilingResult(matmul, result)) {
                    return result;
                }
            }
        }
        // 整矩阵预计算失败、无合法候选或其他场景沿用原配平。
        return Base::GetTilingResult();
    }

private:
    ge::graphStatus ProbeMatmulTiling(MatmulPerformanceArch92& matmul);
    bool GetPipelineTilingResult(const MatmulPerformanceArch92& matmul, CutResult& result) const;
};

// 非量化场景（FP16/BF16）使用 MatmulV3 预计算基本块。
template <>
ge::graphStatus ReduceScatterTilingArch92<MatmulReduceScatterV2Tiling>::ProbeMatmulTiling(
    MatmulPerformanceArch92& matmul)
{
    Mc2MMRegisterCfg registerCfg{"Mc2MatMulV3", npuArch_, {}};
    auto& priorities = registerCfg.priorities;
    MC2_CHECK_LOG_RET(opName_, mc2tiling::NewGetMatmulV3PriorityPolicy(npuArch_, priorities, opName_));
    // 预计算使用完整 M，正式切分后再更新主片和尾片的 M。
    mmV3Args_.mValue = args_.orgMValue;

    // 仅使用 ASW BASE 时，若 M、N 分别是 baseM、baseN 的整数倍，且各核分到的块数相同，
    // ASW 会保留默认基本块，可跳过完整的 Matmul 预计算。
    if (usingApaceImpl_ && compileInfo_.aicNum != 0 && priorities.size() == 1 && priorities.front() == strategy::BASE) {
        Mc2MatMulV3RunInfo base{};
        Mc2MatMulV3TilingHelper::ResetBase(context_, compileInfo_, mmV3Args_, base);
        const uint64_t blocks = (args_.orgMValue / base.baseM) * (args_.orgNValue / base.baseN);
        const bool aligned = args_.orgMValue % base.baseM == 0 && args_.orgNValue % base.baseN == 0;
        if (aligned && blocks % base.usedCoreNum == 0) {
            return matmul.SetBaseTiling(base.baseM, base.baseN, base.usedCoreNum);
        }
    }

    Mc2MatMulV3TilingData probe{};
    Mc2MatmulHelper::Mc2MatmulTilingCfg tilingCfg(&compileInfo_, &mmV3Args_, usingApaceImpl_ ? 0UL : args_.mValue);
    MC2_CHECK_LOG_RET(opName_, DoMatmulV3Tiling(tilingCfg, registerCfg, probe, false));
    const auto& block = probe.tCubeTiling;
    return matmul.SetBaseTiling(block.baseM, block.baseN, block.usedCoreNum);
}

// 量化场景中仅 MX 支持 APACE，走 APACE 时使用 SWAT 预计算基本块，其余情况使用 QuantBatchMatmulV3。
template <>
ge::graphStatus ReduceScatterTilingArch92<QuantBmmReduceScatterTiling>::ProbeMatmulTiling(
    MatmulPerformanceArch92& matmul)
{
    const auto quantMode = GetQuantMode();
    if (usingApaceImpl_) {
        QuantMatmulTilingData probe{};
        FillMxSwatTiling(args_.orgMValue, probe);
        return matmul.SetBaseTiling(probe.baseM, probe.baseN, probe.usedCoreNum, quantMode);
    }

    // PerBlock 用 rankDim 个 batch 表示完整工作量，其余量化直接使用完整 M。
    // Helper 会更新 workspace 和 TilingKey，预计算结束后恢复，结果仅保存在本地。
    const uint64_t savedM = args_.mValue;
    const uint64_t savedWorkspace = GetMyWorkSpaceSize();
    const uint64_t savedTilingKey = context_->GetTilingKey();
    args_.mValue =
        quantMode == mc2tiling::Mc2QuantMode::PERBLOCK_MODE ? args_.orgMValue / args_.rankDim : args_.orgMValue;
    DequantBmm::Mc2QuantBatchMatmulV3TilingDataParams probe{};
    QuantBmmReduceScatterHelper mmProbe(*this, probe);
    const auto status = mmProbe.DoTiling();
    args_.mValue = savedM;
    SetMyWorkSpaceSize(savedWorkspace);
    context_->SetTilingKey(savedTilingKey);
    MC2_CHECK_LOG_RET(opName_, status);
    const auto& block = probe.matmulTiling;
    return matmul.SetBaseTiling(block.baseM, block.baseN, block.usedCoreNum, quantMode);
}

template <typename Base>
bool ReduceScatterTilingArch92<Base>::GetPipelineTilingResult(const MatmulPerformanceArch92& matmul,
                                                              CutResult& result) const
{
    const auto& args = this->args_;
    HCCLPerformance960dt comm(args.rankDim, KernelType::REDUCE_SCATTER);
    comm.SetCommShapeLen(args.nValue);
    comm.SetCommDTypeSize(args.outputDtypeSize);
    comm.ChangeCommTimeFactorByDivision(REDUCESCATTER_COMMTIME_FACTOR);
    const bool supportedOutput =
        args.geCType == ge::DT_FLOAT16 || args.geCType == ge::DT_BF16 || args.geCType == ge::DT_FLOAT;
    if (supportedOutput && this->commAlgoName_ == "ReduceScatter=level0:fullmesh") {
        comm.GetComm960dtParameters();
    }
    OP_LOGI(this->opName_, "960dt pipeline comm estimate: lookup_key=%s, rank=%u, algo=%s",
            comm.keyToFittingMap_.c_str(), args.rankDim, this->commAlgoName_.c_str());

    // 通信容量按每 rank 接收量限制。CommTime 内部再将行数换算为整卡输入量。
    const uint64_t totalLen = args.mValue;
    const uint64_t alignLen = this->usingApaceImpl_ ? APACE_PER_RANK_M_ALIGN : mc2tiling::BASE_BLOCK_M;
    const uint64_t commMinLen = comm.GetLinearThresholdLen();
    const uint64_t maxCommLen = mc2tiling::ALL_GATHER_HCCL_MEM_LIMIT / (args.nValue * args.outputDtypeSize);
    const uint64_t minLongLen = mc2tiling::AlignUp(
        std::max({alignLen, commMinLen, Ops::Base::CeilDiv(totalLen, REDUCE_SCATTER_V2_HCCL_NUM_LIMIT)}), alignLen);
    const uint64_t maxLongLen = std::min(maxCommLen, totalLen - 1);

    // 单片独立参与比较。保留原先加后减的顺序，避免浮点舍入改变接近的候选排序。
    const double fullCompute = matmul.MatmulTime(totalLen);
    const double fixedOverhead = (fullCompute + matmul.StartupTime()) - fullCompute;
    CutResult bestCut{true, ONE, ONE, 0U, totalLen, 0U};
    double bestTime = totalLen <= maxCommLen ? fixedOverhead + fullCompute + comm.CommTime(totalLen) :
                                               std::numeric_limits<double>::infinity();
    // 未对齐的余片只能后置，保证后续主片起点和 PerBlock 分组对齐。
    const bool allowShortFirst = totalLen % alignLen == 0;
    for (uint64_t longLen = minLongLen; longLen <= maxLongLen; longLen += alignLen) {
        const uint64_t count = totalLen / longLen;
        const uint64_t tail = totalLen % longLen;
        const uint64_t numShort = tail > 0 ? ONE : 0U;
        CutResult cut{true, count + numShort, count, numShort, longLen, tail};
        const double time = EvaluateTileOrders(matmul, comm, fixedOverhead, allowShortFirst, cut);
        if (time < bestTime || (time == bestTime && cut.totalTileCnt < bestCut.totalTileCnt)) {
            bestTime = time;
            bestCut = cut;
        }
    }
    if (bestTime == std::numeric_limits<double>::infinity()) {
        return false;
    }
    result = bestCut;
    OP_LOGD("MatmulReduceScatter",
            "Final cut: shortTileAtBack %d, longTileLen %lu, numLongTile %lu, "
            "shortTileLen %lu, numShortTile %lu, totalTileCnt %lu, predictedTime %f",
            bestCut.shortTileAtBack, bestCut.longTileLen, bestCut.numLongTile, bestCut.shortTileLen,
            bestCut.numShortTile, bestCut.totalTileCnt, bestTime);
    return true;
}

using MatmulReduceScatterV2TilingArch92 = ReduceScatterTilingArch92<MatmulReduceScatterV2Tiling>;
using QuantBmmReduceScatterTilingArch92 = ReduceScatterTilingArch92<QuantBmmReduceScatterTiling>;

REGISTER_TILING_TEMPLATE_WITH_ARCH(MatmulReduceScatterV2, MatmulReduceScatterV2TilingArch92,
                                   static_cast<int32_t>(Ops::Base::DAV_9201), 0);
REGISTER_TILING_TEMPLATE_WITH_ARCH(MatmulReduceScatterV2, QuantBmmReduceScatterTilingArch92,
                                   static_cast<int32_t>(Ops::Base::DAV_9201), 1);
} // namespace optiling
