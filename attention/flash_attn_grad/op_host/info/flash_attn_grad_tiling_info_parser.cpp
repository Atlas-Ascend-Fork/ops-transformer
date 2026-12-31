/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "flash_attn_grad_tiling_info_parser.h"

#include <cmath>
#include <string>

#include "../flash_attn_grad_tiling.h" // FlashAttnGradCompileInfo：platform 缺失时的回退来源
#include "../plan/flash_attn_grad_sparse.h"
#include "log/log.h"
#include "op_host/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

bool OptionalInputExists(gert::TilingContext* context, size_t index)
{
    const auto shape = context->GetOptionalInputShape(index);
    return (shape != nullptr) && (shape->GetStorageShape().GetDimNum() > 0);
}

// 用户 mask=4 且 win=(-1,-1) 时窗口几何等价 dense，这里归一成 maskMode=0；
void FillAttenMaskInfo(gert::TilingContext* context, FagParsedInfo& info)
{
    if (info.maskMode == MASK_MODE_WINDOW && info.winLeft == -1 && info.winRight == -1) {
        info.maskMode = MASK_MODE_NO_MASK;
    }
    if (info.maskMode == MASK_MODE_CAUSAL || info.maskMode == MASK_MODE_WINDOW) {
        info.hasAttenMask = OptionalInputExists(context, ATTN_MASK_INDEX);
    } else {
        info.hasAttenMask = false;
    }
}

// 把两种非 TND 布局折叠成同一种四维紧凑视图 [viewD0, S, viewD2, D]：
//   BSND [B,S,N,D] -> 视图 [B,   S, N, D]，索引 [b,     s, n, 0]
//   BNSD [B,N,S,D] -> 视图 [B*N, S, 1, D]，索引 [b*N+n, s, 0, 0]
//   index0 = b * coefB0 + head * coefN0 ; index2 = head * coefN2
// 于是 kernel 只需一份 pl.load，布局差异退化成运行期算术，不占 tilingkey 位。
// Q 侧有 N1 = N2*G 个 head、KV 侧只有 N2 个，故 view/coefB0 分两套；
// coefN0/coefN2 只取决于布局，两套共用。
void FillLayoutView(FagParsedInfo& info)
{
    if (info.isBnsd) {
        info.viewD0Q = info.b * info.n1;
        info.viewD2Q = 1;
        info.coefB0Q = info.n1;
        info.viewD0KV = info.b * info.n2;
        info.viewD2KV = 1;
        info.coefB0KV = info.n2;
        info.coefN0 = 1;
        info.coefN2 = 0;
    } else {
        info.viewD0Q = info.b;
        info.viewD2Q = info.n1;
        info.coefB0Q = 1;
        info.viewD0KV = info.b;
        info.viewD2KV = info.n2;
        info.coefB0KV = 1;
        info.coefN0 = 0;
        info.coefN2 = 1;
    }
}

ge::graphStatus ParseAttrs(gert::TilingContext* context, FagParsedInfo& info)
{
    const auto attrs = context->GetAttrs();
    const float* dropoutAttr = (attrs != nullptr && attrs->GetAttrNum() > ATTR_DROPOUT_P_INDEX) ?
                                   attrs->GetAttrPointer<float>(ATTR_DROPOUT_P_INDEX) :
                                   nullptr;
    const float dropoutP = dropoutAttr != nullptr ? *dropoutAttr : 0.0F;
    OP_CHECK_IF(!std::isfinite(dropoutP) || dropoutP < 0.0F || dropoutP >= 1.0F,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "dropout_p", std::to_string(dropoutP),
                                          "finite and in [0, 1)"),
                return ge::GRAPH_PARAM_INVALID);
    info.keepProb = 1.0F - dropoutP;
    info.hasSeedTensor = OptionalInputExists(context, SEED_TENSOR_INDEX);
    info.hasOffsetTensor = OptionalInputExists(context, OFFSET_TENSOR_INDEX);
    OP_CHECK_IF(dropoutP == 0.0F && (info.hasSeedTensor || info.hasOffsetTensor),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "seed, offset",
                                                         "Omit both tensors when dropout_p is 0."),
                return ge::GRAPH_PARAM_INVALID);
    if (attrs != nullptr) {
        const auto scalePtr = attrs->GetAttrPointer<float>(ATTR_SOFTMAX_SCALE_INDEX);
        if (scalePtr != nullptr) {
            info.scaleValue = *scalePtr;
        }
        const auto maskModePtr = attrs->GetAttrPointer<int64_t>(ATTR_MASK_MODE_INDEX);
        if (maskModePtr != nullptr) {
            info.maskMode = *maskModePtr;
        }
        const auto winLeftPtr = attrs->GetAttrPointer<int64_t>(ATTR_WIN_LEFT_INDEX);
        if (winLeftPtr != nullptr) {
            info.winLeft = *winLeftPtr;
        }
        const auto winRightPtr = attrs->GetAttrPointer<int64_t>(ATTR_WIN_RIGHT_INDEX);
        if (winRightPtr != nullptr) {
            info.winRight = *winRightPtr;
        }
        const auto maxSeqlenQPtr = attrs->GetAttrPointer<int64_t>(ATTR_MAX_SEQLEN_Q_INDEX);
        if (maxSeqlenQPtr != nullptr) {
            info.maxSeqlenQ = *maxSeqlenQPtr;
        }
        const auto maxSeqlenKvPtr = attrs->GetAttrPointer<int64_t>(ATTR_MAX_SEQLEN_KV_INDEX);
        if (maxSeqlenKvPtr != nullptr) {
            info.maxSeqlenKv = *maxSeqlenKvPtr;
        }
        const auto layoutQPtr = attrs->GetAttrPointer<char>(ATTR_LAYOUT_Q_INDEX);
        if (layoutQPtr != nullptr) {
            info.layoutQ = std::string(layoutQPtr);
        }
    }

    info.layout = (info.layoutQ == "TND") ? LAYOUT_TND : LAYOUT_NOT_TND;
    info.isTnd = (info.layout == LAYOUT_TND);
    info.isBnsd = (info.layoutQ == "BNSD");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ParseShapes(gert::TilingContext* context, FagParsedInfo& info)
{
    const auto qShape = context->GetInputShape(Q_INDEX);
    const auto kShape = context->GetInputShape(K_INDEX);
    const auto vShape = context->GetInputShape(V_INDEX);
    const auto qDesc = context->GetInputDesc(Q_INDEX);
    info.isBf16 = qDesc != nullptr && qDesc->GetDataType() == ge::DT_BF16;

    if (info.isTnd) {
        info.s1 = info.maxSeqlenQ > 0 ? info.maxSeqlenQ : qShape->GetStorageShape().GetDim(0);
        info.s2 = info.maxSeqlenKv > 0 ? info.maxSeqlenKv : kShape->GetStorageShape().GetDim(0);
        info.n1 = qShape->GetStorageShape().GetDim(1);
        info.n2 = kShape->GetStorageShape().GetDim(1);
        info.d = qShape->GetStorageShape().GetDim(2);
        info.dv = vShape->GetStorageShape().GetDim(2);
        const auto cuSeqShape = context->GetOptionalInputShape(CU_SEQLENS_Q_INDEX);
        if (cuSeqShape != nullptr && cuSeqShape->GetStorageShape().GetDimNum() > 0) {
            info.b = cuSeqShape->GetStorageShape().GetDim(0) - 1;
        } else {
            info.b = 1;
        }
        // 两侧都填满各自的 maxSeqlen 时，TND 的 GM 排布才与 BSND 重合。
        // 只检查 Q 会把 KV 变长的输入误派到 BN2 的非 atomic 写回路径。
        info.tndAllSame = (qShape->GetStorageShape().GetDim(0) == info.b * info.s1) &&
                          (kShape->GetStorageShape().GetDim(0) == info.b * info.s2);
    } else if (info.isBnsd) {
        // BNSD [B,N,S,D]
        info.b = qShape->GetStorageShape().GetDim(0);
        info.n1 = qShape->GetStorageShape().GetDim(1);
        info.s1 = qShape->GetStorageShape().GetDim(2);
        info.d = qShape->GetStorageShape().GetDim(3);
        info.dv = vShape->GetStorageShape().GetDim(3);
        info.n2 = kShape->GetStorageShape().GetDim(1);
        info.s2 = kShape->GetStorageShape().GetDim(2);
    } else {
        // BSND [B,S,N,D]
        info.b = qShape->GetStorageShape().GetDim(0);
        info.s1 = qShape->GetStorageShape().GetDim(1);
        info.n1 = qShape->GetStorageShape().GetDim(2);
        info.d = qShape->GetStorageShape().GetDim(3);
        info.dv = vShape->GetStorageShape().GetDim(3);
        info.s2 = kShape->GetStorageShape().GetDim(1);
        info.n2 = kShape->GetStorageShape().GetDim(2);
    }

    // TND 按实际 packed 存储分配，不按 B*maxSeqlen 预留；seqused 不改变物理跨度。
    // kernel 的 constInfo.t1Size/t2Size 在合法 TND 输入下等于对应 cu_seqlens[B]。
    info.t1 = info.isTnd ? qShape->GetStorageShape().GetDim(0) : info.b * info.s1;
    info.t2 = info.isTnd ? kShape->GetStorageShape().GetDim(0) : info.b * info.s2;

    // GQA：Q/dout/attn_out/dq 带 N1 = N2*G 个 head，K/V/dk/dv 带 N2 个。
    // G 由整除得到，G == 1 即普通 MHA。
    OP_CHECK_IF(info.n2 <= 0 || info.n1 <= 0,
                OP_LOGE(context->GetNodeName(), "head num must be positive, got N1=%ld, N2=%ld.", info.n1, info.n2),
                return ge::GRAPH_PARAM_INVALID);
    OP_CHECK_IF(info.n1 % info.n2 != 0,
                OP_LOGE(context->GetNodeName(),
                        "head num of q (%ld) must be divisible by head num of k/v (%ld) for GQA.", info.n1, info.n2),
                return ge::GRAPH_PARAM_INVALID);
    info.g = info.n1 / info.n2;
    return ge::GRAPH_SUCCESS;
}

} // namespace

ge::graphStatus ParsePlatform(gert::TilingContext* context, FagParsedInfo& info)
{
    const auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        // 图模式下 Tiling 阶段可能拿不到 platform，回退到 TilingParse 缓存的那份。
        // 两路都空才是真失败。
        auto compileInfo = reinterpret_cast<const FlashAttnGradCompileInfo*>(context->GetCompileInfo());
        OP_CHECK_IF(compileInfo == nullptr,
                    OP_LOGE(context->GetNodeName(), "both platform info and compile info are nullptr."),
                    return ge::GRAPH_PARAM_INVALID);
        info.aivNum = compileInfo->aivNum;
        info.aicNum = compileInfo->aicNum;
        info.isArch92 = compileInfo->isArch92;
        info.libapiWorkspaceSize = static_cast<size_t>(compileInfo->libapiWorkspaceSize);
        info.l2CacheSize = compileInfo->l2CacheSize;
        info.ubSize = compileInfo->ubSize;
        OP_CHECK_IF(info.aicNum == 0 || info.aivNum == 0,
                    OP_LOGE(context->GetNodeName(), "num of core from compile info is 0, aicNum=%u, aivNum=%u.",
                            info.aicNum, info.aivNum),
                    return ge::GRAPH_PARAM_INVALID);
        OP_CHECK_IF(context->GetWorkspaceSizes(1) == nullptr,
                    OP_LOGE(context->GetNodeName(), "workSpaceSize got from ge is nullptr."),
                    return ge::GRAPH_PARAM_INVALID);
        return ge::GRAPH_SUCCESS;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    info.aivNum = ascendcPlatform.GetCoreNumAiv();
    info.aicNum = ascendcPlatform.GetCoreNumAic();
    info.isArch92 = (ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, info.l2CacheSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, info.ubSize);
    OP_CHECK_IF(
        info.aicNum == 0 || info.aivNum == 0,
        OP_LOGE(context->GetNodeName(), "num of core obtained is 0, aicNum=%u, aivNum=%u.", info.aicNum, info.aivNum),
        return ge::GRAPH_PARAM_INVALID);
    info.libapiWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    // SOC 是否支持不在这里判：那是"哪个模板类能接"的问题，已下沉到
    // FlashAttnGradTilingRegbase::IsCapable()（D1）。
    OP_CHECK_IF(context->GetWorkspaceSizes(1) == nullptr,
                OP_LOGE(context->GetNodeName(), "workSpaceSize got from ge is nullptr."),
                return ge::GRAPH_PARAM_INVALID);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ParseFlashAttnGradInfo(gert::TilingContext* context, FagParsedInfo& info)
{
    ge::graphStatus ret = ParseAttrs(context, info);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = ParseShapes(context, info);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    info.hasSequsedQ = OptionalInputExists(context, SEQUSED_Q_INDEX);
    info.hasSequsedKv = OptionalInputExists(context, SEQUSED_KV_INDEX);
    info.hasSeqused = info.hasSequsedQ || info.hasSequsedKv;
    FillAttenMaskInfo(context, info);
    info.hasSinks = OptionalInputExists(context, SINKS_INDEX);

    FillLayoutView(info);
    FagFillSparseInfo(info);
    info.isDeterministic = (context->GetDeterministic() == 1);
    return ConfigureDeterMetadata(context, info);
}

bool IsEmptyShape(const FagParsedInfo& info)
{
    return info.b <= 0 || info.s1 <= 0 || info.s2 <= 0 || info.d <= 0 || info.dv <= 0;
}

} // namespace optiling

namespace optiling {
ge::graphStatus ConfigureDeterMetadata(gert::TilingContext* context, FagParsedInfo& info)
{
    namespace fd = fag_deter;
    // arch92 determinism reads the FlashAttnMetadata scalar payload on device;
    // host only owns the descriptor. Validate that the tensor exists and has
    // room for the arch92 FAG suffix (586 int32, ELEMENTS2) plus the plan
    // payload. The exact suffix offset depends on the runtime section count,
    // so this is a conservative lower bound; the metadata producer still
    // self-checks the real offset and falls back to 0 rounds if the buffer is
    // short.
    if (info.isArch92) {
        if (!info.isDeterministic) {
            return ge::GRAPH_SUCCESS;
        }
        constexpr int64_t ARCH92_FAG_ELEMENTS = 586;
        constexpr int64_t ARCH92_DETER_MIN_ELEMENTS = 16 + ARCH92_FAG_ELEMENTS + fd::METADATA_I32_WORDS;
        const auto* shape = context->GetOptionalInputShape(METADATA_INDEX);
        const auto* desc = context->GetOptionalInputDesc(METADATA_INDEX);
        OP_CHECK_IF(shape == nullptr || desc == nullptr || desc->GetDataType() != ge::DT_INT32 ||
                        shape->GetStorageShape().GetDimNum() != 1 ||
                        shape->GetStorageShape().GetDim(0) < ARCH92_DETER_MIN_ELEMENTS,
                    OP_LOGE(context->GetNodeName(),
                            "arch92 det=1 requires a FlashAttnMetadata int32 output with at least %ld elements.",
                            ARCH92_DETER_MIN_ELEMENTS),
                    return ge::GRAPH_PARAM_INVALID);
        return ge::GRAPH_SUCCESS;
    }
    if (info.isTnd) {
        // Base416, fixed WJF extension and independent TND v3 payload. Actual
        // section offsets are validated by AICPU and the device descriptors.
        constexpr int64_t TND_FIXED_WORDS = 16 + 416 + 5904 + 808;
        const auto* shape = context->GetOptionalInputShape(METADATA_INDEX);
        OP_CHECK_IF(info.b <= 0 || info.b > 65536 || shape == nullptr ||
                        shape->GetStorageShape().GetShapeSize() < TND_FIXED_WORDS + 32 * info.b,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        context->GetNodeName(), "TND metadata",
                        "Provide both schedule extensions for a batch count in [1, 65536]."),
                    return ge::GRAPH_PARAM_INVALID);
    }
    auto& config = info.deterConfig;
    auto& schedule = config.schedule;
    auto& route = schedule.route;
    // CheckParams has already required Q/KV/output layouts to match.
    route.allLayoutsTnd = info.isTnd;
    route.deterministic = info.isDeterministic;
    route.hasDrop = info.keepProb < 1.0F;
    route.batch = info.b;
    route.totalQ = info.t1;
    route.totalKv = info.t2;
    route.maxQ = info.maxSeqlenQ;
    route.maxKv = info.maxSeqlenKv;
    route.headsQ = info.n1;
    route.headsKv = info.n2;
    route.dimQ = info.d;
    route.dimV = info.dv;
    route.maskMode = info.maskMode;
    route.hasSequsedQ = info.hasSequsedQ;
    route.hasSequsedKv = info.hasSequsedKv;
    const auto dtype = context->GetInputDesc(Q_INDEX)->GetDataType();
    route.dtype = dtype == ge::DT_FLOAT16 ? fd::DType::FP16 :
                  dtype == ge::DT_BF16    ? fd::DType::BF16 :
                                            static_cast<fd::DType>(-1);
    if (fd::Admit(route) != fd::Admission::ELIGIBLE) {
        return ge::GRAPH_SUCCESS;
    }

    // Only descriptors and this invocation's resources are available on host.
    // Actual sequence-dependent split and prefixes come from FlashAttnMetadata.
    schedule.aicNum = info.aicNum;
    schedule.aivNum = info.aivNum;
    // Match the metadata planning estimate; actual L2 capacity is not an admission constraint.
    schedule.l2Bytes = fd::PLAN_L2_ESTIMATE_BYTES;
    schedule.windowLeft = info.winLeft;
    schedule.windowRight = info.winRight;
    schedule.hasMask = info.hasAttenMask;
    schedule.maskShapeType = info.hasAttenMask ? 2 : 99;
    config.sink = info.hasSinks;
    config.ubBytes = fd::ASCEND950_UB_BYTES;
    const auto deterministicLevel = context->GetDeterministicLevel();
    OP_CHECK_IF(route.batch > 2048 || route.totalQ > INT32_MAX || route.totalKv > INT32_MAX || schedule.aicNum <= 0 ||
                    schedule.aicNum > fd::MAX_CORES || schedule.aivNum != schedule.aicNum * 2 ||
                    deterministicLevel < 0 || deterministicLevel > 255 ||
                    !fd::WorkspaceCapacity(config, info.deterWorkspaceBytes),
                OP_LOGE(context->GetNodeName(), "Unsupported deterministic metadata resources or workspace."),
                return ge::GRAPH_PARAM_INVALID);

    const auto* metadata = context->GetOptionalInputShape(METADATA_INDEX);
    const auto* desc = context->GetOptionalInputDesc(METADATA_INDEX);
    OP_CHECK_IF(metadata == nullptr || desc == nullptr || desc->GetDataType() != ge::DT_INT32 ||
                    metadata->GetStorageShape().GetDimNum() != 1,
                OP_LOGE(context->GetNodeName(), "TND deterministic BN2S2 requires FlashAttnMetadata."),
                return ge::GRAPH_PARAM_INVALID);
    const auto elements = metadata->GetStorageShape().GetDim(0);
    OP_CHECK_IF(elements < static_cast<int64_t>(16 + 416 + fd::METADATA_I32_WORDS) ||
                    elements > INT64_MAX / static_cast<int64_t>(sizeof(int32_t)),
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                    context->GetNodeName(), "metadata", std::to_string(elements),
                    "Provide the complete deterministic FAG extension with a byte size representable in int64."),
                return ge::GRAPH_PARAM_INVALID);
    info.deterMetadataBytes = elements * static_cast<int64_t>(sizeof(int32_t));
    info.useDeterPlan = true;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
