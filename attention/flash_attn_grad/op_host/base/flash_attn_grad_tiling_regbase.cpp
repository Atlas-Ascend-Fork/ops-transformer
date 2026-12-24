/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "flash_attn_grad_tiling_regbase.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "../info/flash_attn_grad_tiling_info_parser.h" // IsEmptyShape：只用于日志
#include "../plan/flash_attn_grad_tiling_plan.h"
#include "../plan/flash_attn_grad_tiling_key.h"
#include "op_host/tiling_util.h"

namespace optiling {
namespace {

// TilingData 有两份互不相干的声明，谁都不引用谁：
//   1. op_kernel/arch35/fag_tiling.py 的 FlashAttnGradTilingData dataclass 是权威，
//      codegen 按它的声明顺序生成 FlashAttnGradTilingData_tiling.h（本文件强制包含），
//      也就是下面真正写入的那份内存布局；
//   2. op_host/flash_attn_grad_tiling.h（入口旁）的 FlashAttnGradTilingDataTmp 是手写的，
//      只为 REGISTER_TILING_DATA_CLASS 让框架知道该分配多大。
// 两份漂移不会有任何编译或运行报错，只会让 kernel 读到整体错位的字段。下面把
// 布局钉死：改了 py 侧字段就会在这里断编译，逼着同步改 Tmp 和这些数字。
// 注意 scaleValue 和 keepProb 各占 4 字节，都需要 4 字节填充；框架的
// CheckAlignAndGenPlaceHolder 也会插同样的填充，两边才对得上。
static_assert(sizeof(FlashAttnGradTilingData) == 1096,
              "TilingData layout changed; update FlashAttnGradTilingDataTmp in flash_attn_grad_tiling.h too.");
static_assert(offsetof(FlashAttnGradTilingData, deterCausalGroups) == 952, "Causal group count must be appended");
static_assert(offsetof(FlashAttnGradTilingData, scaleValue) == 56, "scaleValue moved; re-check the 4-byte padding.");
static_assert(offsetof(FlashAttnGradTilingData, gSize) == 64, "gSize moved; re-check the padding after scaleValue.");
static_assert(offsetof(FlashAttnGradTilingData, coefN2) == 128,
              "layout-view tail moved; a field was added or removed.");
static_assert(offsetof(FlashAttnGradTilingData, totalPerBatchNum) == 184,
              "trailing mask field moved; a field was added or removed.");
static_assert(offsetof(FlashAttnGradTilingData, deterMaxRound) == 192, "deter fields must follow totalPerBatchNum.");
static_assert(offsetof(FlashAttnGradTilingData, sequsedQOptional) == 200,
              "sequsedQOptional moved; earlier field offsets must stay unchanged.");
static_assert(offsetof(FlashAttnGradTilingData, sequsedKvOptional) == 208,
              "sequsedKvOptional must follow sequsedQOptional.");
static_assert(offsetof(FlashAttnGradTilingData, enablePreSfmg) == 216, "enablePreSfmg must follow sequsedKvOptional.");
static_assert(offsetof(FlashAttnGradTilingData, deterSparseKind) == 224,
              "deterministic payload must follow the mainline sfmg flag.");
static_assert(offsetof(FlashAttnGradTilingData, metadataWordCount) == 936,
              "metadata capacity must follow deterministic band phases.");
static_assert(offsetof(FlashAttnGradTilingData, deterL2Bytes) == 944, "L2 capacity must follow metadataWordCount.");
static_assert(offsetof(FlashAttnGradTilingData, planBytes) == 960, "Plan identity must be appended.");
static_assert(offsetof(FlashAttnGradTilingData, planMaskShapeType) == 1056, "Plan identity ABI changed.");

void LogPlan(gert::TilingContext* context, const FagParsedInfo& info, const FagTilingPlan& plan,
             const FagRouteTrace& trace)
{
    OP_LOGI(
        context->GetNodeName(),
        "FlashAttnGrad tiling: usedCube=%u, usedBlockDim=%u, useActualCores=%d, s1Outer=%ld, s2Outer=%ld, "
        "layoutStr=%s, layout=%ld, maskMode=%ld, win=(%ld,%ld), sparseType=%ld, totalPerBatch=%ld, "
        "hasAttenMask=%d, hasSeqused=%d, hasSinks=%d, isEmptyShape=%d, "
        "template=%ld, isBn2MultiBlk=%ld, bn2NeedZero=%ld, swizzle=%ld, deter=%d, dAlign=%ld, dvAlign=%ld, "
        "enablePreSfmg=%ld, nzOut=%ld, "
        "B=%ld, S1=%ld, S2=%ld, N1=%ld, N2=%ld, G=%ld, D=%ld, Dv=%ld, "
        "viewQ=[%ld,S,%ld,D] b0=%ld, viewKV=[%ld,S,%ld,D] b0=%ld, coefN=(%ld,%ld), "
        "tilingKey=%llu, workspaceSize=%zu.",
        plan.schedule.usedCube, plan.schedule.blockDim, static_cast<int>(plan.schedule.useActualCores),
        plan.schedule.s1Outer, plan.schedule.s2Outer, info.layoutQ.c_str(), info.layout, info.maskMode, info.winLeft,
        info.winRight, info.sparseType, info.totalPerBatchNum, static_cast<int>(info.hasAttenMask),
        static_cast<int>(info.hasSeqused), static_cast<int>(info.hasSinks), static_cast<int>(IsEmptyShape(info)),
        plan.kernel.tmpl, plan.kernel.isBn2MultiBlk, plan.kernel.bn2NeedZero, plan.schedule.swizzle,
        static_cast<int>(info.isDeterministic && (plan.kernel.tmpl == TMPL_BN2GS1S2 || plan.kernel.tmpl == TMPL_BN2S2)),
        plan.kernel.dAlign, plan.kernel.dvAlign, plan.kernel.enablePreSfmg, plan.kernel.nzOut, info.b, info.s1, info.s2,
        info.n1, info.n2, info.g, info.d, info.dv, info.viewD0Q, info.viewD2Q, info.coefB0Q, info.viewD0KV,
        info.viewD2KV, info.coefB0KV, info.coefN0, info.coefN2, plan.tilingKey, plan.workspace.totalSize);

    // 决策追溯：上板发现别的模板更快时，先看这行就知道今天为什么选了它。
    OP_LOGI(context->GetNodeName(), "FlashAttnGrad deter plan: family=%ld, rounds=%ld.", plan.schedule.deter.family,
            plan.schedule.deterMaxRound);
    if (!info.isDeterministic) {
        OP_LOGI(context->GetNodeName(),
                "FlashAttnGrad normal swizzle plan: kind=%ld, continuousBlocks=%ld, validPerHead=%ld, "
                "maxValidBlocks=%ld, effectiveBlockOuter=%ld, workingSetBytes=%lu, tndUniformCandidate=%d.",
                plan.schedule.normalSwizzleKind, plan.schedule.normalContinuousBlocks, plan.schedule.normalValidPerHead,
                plan.schedule.normalMaxValidBlocks, plan.schedule.normalBlockOuter, plan.schedule.normalWorkingSetBytes,
                static_cast<int>(info.tndAllSame));
    }

    // l2CacheSize 一起打出来：swizzle 的阈值以它为分母，各 ascend950 变体
    // 16MB~128MB 不等，判据对不上时第一件事就是核对这个数。
    if (plan.schedule.deter.family == DeterFamily::FIXED_GQA_CAUSAL_GROUPED ||
        plan.schedule.deter.family == DeterFamily::FIXED_MHA_BAND_GROUPED) {
        OP_LOGI(context->GetNodeName(),
                "FlashAttnGrad grouped plan: causalGroups=%ld, causalRoundsPerGroup=%ld, bandGroups=%ld, "
                "bandFullRounds=%ld, bandTailRounds=%ld.",
                plan.schedule.deter.causalGroups, plan.schedule.deter.causalRoundsPerGroup,
                plan.schedule.deter.band.groupsPerChunk, plan.schedule.deter.band.fullRounds,
                plan.schedule.deter.band.tailRounds);
    }
    OP_LOGI(context->GetNodeName(), "FlashAttnGrad route: chosen=%s, swizzle=%s, nzOut=%s, aicNum=%u, l2CacheSize=%lu.",
            trace.chosen, trace.swizzleReject, trace.nzOutReject, info.aicNum, info.l2CacheSize);
    for (size_t i = 0; i < trace.rejectedNum; ++i) {
        OP_LOGI(context->GetNodeName(), "FlashAttnGrad route: rejected %s by %s.", trace.rejectedName[i],
                trace.rejectedReason[i]);
    }
}

} // namespace

void FlashAttnGradTilingRegbase::InitTilingInfo(const FagParsedInfo& info)
{
    info_ = &info;
}

bool FlashAttnGradTilingRegbase::IsCapable()
{
    // 唯一的能力边界。返回 false 让 DoTiling 交出 GRAPH_PARAM_INVALID，语义是
    // "本类不接，去试下一个模板类"；今天没有下一个，框架会据此报不支持。
    if (!Ops::Transformer::OpTiling::IsRegbaseSocVersion(context_)) {
        OP_LOGE(context_->GetNodeName(), "SOC Version is not support.");
        return false;
    }
    return true;
}

ge::graphStatus FlashAttnGradTilingRegbase::DoOpTiling()
{
    const FagParsedInfo& info = *info_;

    FagTilingPlan plan;
    FagRouteTrace trace;
    ge::graphStatus ret = BuildTilingPlan(context_, info, plan, trace);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    const bool emptyGs = (plan.tilingKey & FAG_EMPTY_GS_MASK) != 0;
    const bool emptyNative = emptyGs && plan.kernel.tmpl == TMPL_BN2GS1S2;
    if (emptyNative) {
        const int64_t rows = info.t2 == 0 ? info.t1 * info.n1 : info.t2 * info.n2;
        const int64_t elements = rows * info.d;
        // For outputs up to 2 MiB, budget 64 KiB for each of the two AIVs per Cube.
        constexpr int64_t smallOutputLimit = 1024 * 1024;
        constexpr int64_t elementsPerCube = 2 * 32768;
        if (elements > 0 && elements <= smallOutputLimit) {
            const uint32_t usefulCores = static_cast<uint32_t>((elements + elementsPerCube - 1) / elementsPerCube);
            plan.schedule.blockDim = std::min(plan.schedule.blockDim, usefulCores);
        }
    }
    ret = SetNumBlocks(plan.schedule.blockDim);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    // BN2GS1S2 与 BN2S2 的 pre/post 用 sync_all；BN2 仅 bn2NeedZero 那份二进制有
    // sync_all，sink 二进制（tilingkey sink=1）BN2 也有 sync_all。batch mode 在
    // 未满核启动时必须开，否则可能卡死。BN2S2 的 dq 跨核累加依赖 pre 清零 +
    // post/直出收尾的全核同步，必须开。
    // The ordinary BN2S2 fallback clears disjoint output spans without a cross-core barrier.
    // arch92的kernel无条件使用sync_all（pre / 主循环 / post 三处）
    // 因此BN2单块也必须开batch_mode
    const bool arch92Bn2Sync = info.isArch92 && plan.kernel.tmpl == TMPL_BN2;
    if (((!emptyGs || emptyNative) && (plan.kernel.tmpl == TMPL_BN2GS1S2 || plan.kernel.tmpl == TMPL_BN2S2 ||
                                       plan.kernel.bn2NeedZero == 1 || info.hasSinks)) ||
        arch92Bn2Sync) {
        ret = SetScheduleMode(FagScheduleMode::BATCH_MODE);
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
    }

    ret = WriteTilingData(info, plan);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = SetTilingKey(plan.tilingKey);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = SetWorkspaceSize(plan.workspace.totalSize);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    LogPlan(context_, info, plan, trace);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttnGradTilingRegbase::WriteTilingData(const FagParsedInfo& info, const FagTilingPlan& plan)
{
    FlashAttnGradTilingData* tilingData = context_->GetTilingData<FlashAttnGradTilingData>();
    // GetTilingData 在 capacity < sizeof(T) 时返回 nullptr，而 capacity 来自上面
    // 说的 Tmp。所以这里判空等价于「两份声明已经漂移」，不判就是段错误。
    OP_CHECK_IF(tilingData == nullptr,
                OP_LOGE(context_->GetNodeName(),
                        "tiling data buffer is smaller than %zu bytes; FlashAttnGradTilingDataTmp in "
                        "flash_attn_grad_tiling.h is out of sync with the pypto kernel's tiling data.",
                        sizeof(FlashAttnGradTilingData)),
                return ge::GRAPH_FAILED);

    tilingData->b = info.b;
    tilingData->s1 = info.s1;
    tilingData->s2 = info.s2;
    tilingData->n1 = info.n1;
    tilingData->n2 = info.n2;
    tilingData->d = info.d;
    tilingData->dv = info.dv;
    tilingData->scaleValue = info.scaleValue == 0.0f ? 1.0f / sqrt(static_cast<float>(info.d)) : info.scaleValue;
    tilingData->gSize = info.g;
    tilingData->viewD0Q = info.viewD0Q;
    tilingData->viewD2Q = info.viewD2Q;
    tilingData->coefB0Q = info.coefB0Q;
    tilingData->viewD0KV = info.viewD0KV;
    tilingData->viewD2KV = info.viewD2KV;
    tilingData->coefB0KV = info.coefB0KV;
    tilingData->coefN0 = info.coefN0;
    tilingData->coefN2 = info.coefN2;
    tilingData->maskMode = info.maskMode;
    tilingData->winLeft = info.winLeft;
    tilingData->winRight = info.winRight;
    tilingData->sparseType = info.sparseType;
    tilingData->s1Token = info.s1Token;
    tilingData->s2Token = info.s2Token;
    tilingData->totalPerBatchNum = info.totalPerBatchNum;
    tilingData->deterMaxRound = plan.schedule.deterMaxRound;
    tilingData->sequsedQOptional = info.hasSequsedQ ? 1 : 0;
    tilingData->sequsedKvOptional = info.hasSequsedKv ? 1 : 0;
    tilingData->enablePreSfmg = plan.kernel.enablePreSfmg;
    tilingData->deterSparseKind = plan.schedule.deter.sparseKind;
    tilingData->deterDenseRound = plan.schedule.deter.denseRound;
    tilingData->deterCausalRoundsPerGroup = plan.schedule.deter.causalRoundsPerGroup;
    tilingData->deterCausalGroups = plan.schedule.deter.causalGroups;
    tilingData->deterBandMode = plan.schedule.deter.bandMode;
    tilingData->deterM = plan.schedule.deter.m;
    tilingData->deterN = plan.schedule.deter.n;
    tilingData->deterP = plan.schedule.deter.p;
    tilingData->deterQ = plan.schedule.deter.q;
    tilingData->deterRowOffset = plan.schedule.deter.rowOffset;
    tilingData->deterColOffset = plan.schedule.deter.colOffset;
    tilingData->deterBandPhaseCount = plan.schedule.deter.band.phaseCount;
    tilingData->deterBandTailPhaseCount = plan.schedule.deter.band.tailPhaseCount;
    tilingData->deterBandK = plan.schedule.deter.band.k;
    tilingData->deterBandB = plan.schedule.deter.band.b;
    tilingData->deterBandG = plan.schedule.deter.band.g;
    tilingData->deterBandGroupsPerChunk = plan.schedule.deter.band.groupsPerChunk;
    tilingData->deterBandFullRounds = plan.schedule.deter.band.fullRounds;
    tilingData->deterBandTailRounds = plan.schedule.deter.band.tailRounds;
    tilingData->deterBandTotalRounds = plan.schedule.deter.band.totalRounds;
    tilingData->deterBandPhase0Kind = plan.schedule.deter.band.phases[0].kind;
    tilingData->deterBandPhase0M = plan.schedule.deter.band.phases[0].m;
    tilingData->deterBandPhase0N = plan.schedule.deter.band.phases[0].n;
    tilingData->deterBandPhase0RowOffset = plan.schedule.deter.band.phases[0].rowOffset;
    tilingData->deterBandPhase0ColOffset = plan.schedule.deter.band.phases[0].colOffset;
    tilingData->deterBandPhase0FullRounds = plan.schedule.deter.band.phases[0].fullRounds;
    tilingData->deterBandPhase0TailRounds = plan.schedule.deter.band.phases[0].tailRounds;
    tilingData->deterBandPhase1Kind = plan.schedule.deter.band.phases[1].kind;
    tilingData->deterBandPhase1M = plan.schedule.deter.band.phases[1].m;
    tilingData->deterBandPhase1N = plan.schedule.deter.band.phases[1].n;
    tilingData->deterBandPhase1RowOffset = plan.schedule.deter.band.phases[1].rowOffset;
    tilingData->deterBandPhase1ColOffset = plan.schedule.deter.band.phases[1].colOffset;
    tilingData->deterBandPhase1FullRounds = plan.schedule.deter.band.phases[1].fullRounds;
    tilingData->deterBandPhase1TailRounds = plan.schedule.deter.band.phases[1].tailRounds;
    tilingData->deterBandPhase2Kind = plan.schedule.deter.band.phases[2].kind;
    tilingData->deterBandPhase2M = plan.schedule.deter.band.phases[2].m;
    tilingData->deterBandPhase2N = plan.schedule.deter.band.phases[2].n;
    tilingData->deterBandPhase2RowOffset = plan.schedule.deter.band.phases[2].rowOffset;
    tilingData->deterBandPhase2ColOffset = plan.schedule.deter.band.phases[2].colOffset;
    tilingData->deterBandPhase2FullRounds = plan.schedule.deter.band.phases[2].fullRounds;
    tilingData->deterBandPhase2TailRounds = plan.schedule.deter.band.phases[2].tailRounds;
    tilingData->deterBandPhase3Kind = plan.schedule.deter.band.phases[3].kind;
    tilingData->deterBandPhase3M = plan.schedule.deter.band.phases[3].m;
    tilingData->deterBandPhase3N = plan.schedule.deter.band.phases[3].n;
    tilingData->deterBandPhase3RowOffset = plan.schedule.deter.band.phases[3].rowOffset;
    tilingData->deterBandPhase3ColOffset = plan.schedule.deter.band.phases[3].colOffset;
    tilingData->deterBandPhase3FullRounds = plan.schedule.deter.band.phases[3].fullRounds;
    tilingData->deterBandPhase3TailRounds = plan.schedule.deter.band.phases[3].tailRounds;
    tilingData->deterBandPhase4Kind = plan.schedule.deter.band.phases[4].kind;
    tilingData->deterBandPhase4M = plan.schedule.deter.band.phases[4].m;
    tilingData->deterBandPhase4N = plan.schedule.deter.band.phases[4].n;
    tilingData->deterBandPhase4RowOffset = plan.schedule.deter.band.phases[4].rowOffset;
    tilingData->deterBandPhase4ColOffset = plan.schedule.deter.band.phases[4].colOffset;
    tilingData->deterBandPhase4FullRounds = plan.schedule.deter.band.phases[4].fullRounds;
    tilingData->deterBandPhase4TailRounds = plan.schedule.deter.band.phases[4].tailRounds;
    tilingData->deterBandTailPhase0Kind = plan.schedule.deter.band.tailPhases[0].kind;
    tilingData->deterBandTailPhase0M = plan.schedule.deter.band.tailPhases[0].m;
    tilingData->deterBandTailPhase0N = plan.schedule.deter.band.tailPhases[0].n;
    tilingData->deterBandTailPhase0RowOffset = plan.schedule.deter.band.tailPhases[0].rowOffset;
    tilingData->deterBandTailPhase0ColOffset = plan.schedule.deter.band.tailPhases[0].colOffset;
    tilingData->deterBandTailPhase0FullRounds = plan.schedule.deter.band.tailPhases[0].fullRounds;
    tilingData->deterBandTailPhase0TailRounds = plan.schedule.deter.band.tailPhases[0].tailRounds;
    tilingData->deterBandTailPhase1Kind = plan.schedule.deter.band.tailPhases[1].kind;
    tilingData->deterBandTailPhase1M = plan.schedule.deter.band.tailPhases[1].m;
    tilingData->deterBandTailPhase1N = plan.schedule.deter.band.tailPhases[1].n;
    tilingData->deterBandTailPhase1RowOffset = plan.schedule.deter.band.tailPhases[1].rowOffset;
    tilingData->deterBandTailPhase1ColOffset = plan.schedule.deter.band.tailPhases[1].colOffset;
    tilingData->deterBandTailPhase1FullRounds = plan.schedule.deter.band.tailPhases[1].fullRounds;
    tilingData->deterBandTailPhase1TailRounds = plan.schedule.deter.band.tailPhases[1].tailRounds;
    tilingData->deterBandTailPhase2Kind = plan.schedule.deter.band.tailPhases[2].kind;
    tilingData->deterBandTailPhase2M = plan.schedule.deter.band.tailPhases[2].m;
    tilingData->deterBandTailPhase2N = plan.schedule.deter.band.tailPhases[2].n;
    tilingData->deterBandTailPhase2RowOffset = plan.schedule.deter.band.tailPhases[2].rowOffset;
    tilingData->deterBandTailPhase2ColOffset = plan.schedule.deter.band.tailPhases[2].colOffset;
    tilingData->deterBandTailPhase2FullRounds = plan.schedule.deter.band.tailPhases[2].fullRounds;
    tilingData->deterBandTailPhase2TailRounds = plan.schedule.deter.band.tailPhases[2].tailRounds;
    tilingData->deterBandTailPhase3Kind = plan.schedule.deter.band.tailPhases[3].kind;
    tilingData->deterBandTailPhase3M = plan.schedule.deter.band.tailPhases[3].m;
    tilingData->deterBandTailPhase3N = plan.schedule.deter.band.tailPhases[3].n;
    tilingData->deterBandTailPhase3RowOffset = plan.schedule.deter.band.tailPhases[3].rowOffset;
    tilingData->deterBandTailPhase3ColOffset = plan.schedule.deter.band.tailPhases[3].colOffset;
    tilingData->deterBandTailPhase3FullRounds = plan.schedule.deter.band.tailPhases[3].fullRounds;
    tilingData->deterBandTailPhase3TailRounds = plan.schedule.deter.band.tailPhases[3].tailRounds;
    tilingData->deterBandTailPhase4Kind = plan.schedule.deter.band.tailPhases[4].kind;
    tilingData->deterBandTailPhase4M = plan.schedule.deter.band.tailPhases[4].m;
    tilingData->deterBandTailPhase4N = plan.schedule.deter.band.tailPhases[4].n;
    tilingData->deterBandTailPhase4RowOffset = plan.schedule.deter.band.tailPhases[4].rowOffset;
    tilingData->deterBandTailPhase4ColOffset = plan.schedule.deter.band.tailPhases[4].colOffset;
    tilingData->deterBandTailPhase4FullRounds = plan.schedule.deter.band.tailPhases[4].fullRounds;
    tilingData->deterBandTailPhase4TailRounds = plan.schedule.deter.band.tailPhases[4].tailRounds;
    const auto* metadataShape = context_->GetOptionalInputShape(METADATA_INDEX);
    tilingData->metadataWordCount = metadataShape == nullptr ? 0 : metadataShape->GetStorageShape().GetShapeSize();
    tilingData->deterL2Bytes = static_cast<int64_t>(info.l2CacheSize);
    const auto& cfg = info.deterConfig;
    tilingData->planBytes = info.deterMetadataBytes;
    tilingData->planWorkspaceBytes = info.deterWorkspaceBytes;
    tilingData->planT1 = info.t1;
    tilingData->planT2 = info.t2;
    tilingData->planDtype = static_cast<int64_t>(cfg.schedule.route.dtype);
    tilingData->planAicNum = cfg.schedule.aicNum;
    tilingData->planAivNum = cfg.schedule.aivNum;
    tilingData->planL2Bytes = static_cast<int64_t>(info.useDeterPlan ? cfg.schedule.l2Bytes : info.l2CacheSize);
    tilingData->planUbBytes = cfg.ubBytes;
    tilingData->planLibapiBytes = 0;        // Reserved ABI word; runtime workspace is host-only.
    tilingData->planDeterministicLevel = 0; // Reserved ABI word: mode-independent plan.
    tilingData->planMaskPresent = cfg.schedule.hasMask;
    tilingData->planMaskShapeType = cfg.schedule.maskShapeType;
    if ((plan.tilingKey & FAG_EMPTY_GS_MASK) != 0) {
        const int64_t rows = info.t2 == 0 ? info.t1 * info.n1 : info.t2 * info.n2;
        const int64_t workers = static_cast<int64_t>(plan.schedule.blockDim) * 2;
        // Ordinary empty GS and the v3 deterministic plan cannot select the same key.
        // Keep every existing field offset and the size of all ordinary tiling payloads.
        constexpr int64_t elementsPerLine = 16;
        const int64_t elements = rows * info.d;
        tilingData->planLibapiBytes = elements;
        tilingData->planDeterministicLevel =
            (elements + workers * elementsPerLine - 1) / (workers * elementsPerLine) * elementsPerLine;
    }
    tilingData->keepProbUint8 = static_cast<int64_t>(info.keepProb * UINT8_MAX);
    tilingData->seedTensorOptional = info.hasSeedTensor;
    tilingData->offsetTensorOptional = info.hasOffsetTensor;
    tilingData->keepProb = info.keepProb;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
