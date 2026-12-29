/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../op_kernel/arch92/common/mega_moe_layout_arch92.h"
#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#define MEGA_MOE_ARCH92_TPL
#include "../arch35_92/mega_moe_tiling_check.h"
#include "../arch35_92/mega_moe_tiling_print.h"

namespace optiling {
namespace {

using LayoutArch92::Hif4Mode;
using LayoutArch92::GMM_MODE_HIF4;
constexpr QuantizedDtypeList ARCH92_MTE_QUANTIZED_DTYPES{
    {ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT4_E2M1, Ops::Transformer::DT_HIFLOAT4},
    "DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1 or DT_HIFLOAT4"};

struct ExpertHif4Modes {
    Hif4Mode moe{Hif4Mode::DISABLED};
    Hif4Mode shared{Hif4Mode::DISABLED};

    bool Enabled() const
    {
        return moe != Hif4Mode::DISABLED || shared != Hif4Mode::DISABLED;
    }
};

enum class ActivationQuantType : int64_t {
    DEFAULT = 0,
    HIF4 = 1,
};

// 仅用于 HiF4 权重。默认模式保持激活后量化为 E4M3，与 Dispatch 是否预量化无关。
static constexpr Hif4Mode ResolveHif4Mode(ge::DataType inputDtype, ActivationQuantType activationQuantType)
{
    if (activationQuantType == ActivationQuantType::HIF4) {
        return inputDtype == Ops::Transformer::DT_HIFLOAT4 ? Hif4Mode::HIF4_TO_HIF4 : Hif4Mode::DISABLED;
    }
    if (activationQuantType != ActivationQuantType::DEFAULT) {
        return Hif4Mode::DISABLED;
    }
    if (inputDtype == Ops::Transformer::DT_HIFLOAT4) {
        return Hif4Mode::HIF4_TO_MXFP8;
    }
    return inputDtype == ge::DT_FLOAT8_E4M3FN ? Hif4Mode::MXFP8_TO_MXFP8 : Hif4Mode::DISABLED;
}

static ge::graphStatus CheckAndSetArch92GmmModes(const gert::TilingContext* context, const MegaMoeConfig& config,
                                                 MegaMoeExpertParams& experts, MegaMoeTilingData* tilingData,
                                                 ExpertHif4Modes& hif4Modes, const char* nodeName)
{
    const auto* attrs = context->GetAttrs();
    const auto getActivationQuantType = [attrs](uint32_t index) {
        const auto* value = attrs->GetAttrPointer<int64_t>(index);
        return value == nullptr ? ActivationQuantType::DEFAULT : static_cast<ActivationQuantType>(*value);
    };
    const auto moeActQuantType = getActivationQuantType(config.attrActivationQuantTypeIndex);
    const auto sharedActQuantType = getActivationQuantType(config.attrSharedActivationQuantTypeIndex);
    const auto topo = tilingData->compute.topoType;
    if (topo != TOPO_TYPE_MTE) {
        OP_TILING_CHECK(
            moeActQuantType != ActivationQuantType::DEFAULT || sharedActQuantType != ActivationQuantType::DEFAULT,
            OP_LOGE_WITHOUT_REPORT(nodeName, "Nonzero activation quantization types require A6 UBMEM."),
            return ge::GRAPH_FAILED);
        return CheckAndSetExpertGmmModes(context, experts, topo, tilingData, nodeName, true);
    }
    const bool moeHif4 = experts.moe.weightScaleDtype == Ops::Transformer::DT_HIFLOAT4_SCALE;
    const bool sharedHif4 = experts.shared.weightScaleDtype == Ops::Transformer::DT_HIFLOAT4_SCALE;
    OP_TILING_CHECK(experts.shared.expertCount == 0 && sharedActQuantType != ActivationQuantType::DEFAULT,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "shared_activation_quant_type must be 0 without shared experts."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        (!moeHif4 && moeActQuantType != ActivationQuantType::DEFAULT) ||
            (!sharedHif4 && sharedActQuantType != ActivationQuantType::DEFAULT),
        OP_LOGE_WITHOUT_REPORT(nodeName, "Experts without HiF4 weights require activation quantization type 0."),
        return ge::GRAPH_FAILED);
    if (!moeHif4 && !sharedHif4) {
        return CheckAndSetExpertGmmModes(context, experts, topo, tilingData, nodeName, true);
    }

    auto resolve = [&](ExpertParams& expert, ActivationQuantType activationQuantType,
                       Hif4Mode& mode) -> ge::graphStatus {
        if (expert.weightScaleDtype != Ops::Transformer::DT_HIFLOAT4_SCALE) {
            return CheckAndSetExpertGmmMode(context, expert, nodeName, true);
        }
        mode = ResolveHif4Mode(expert.quantOutDtype, activationQuantType);
        OP_TILING_CHECK(
            mode == Hif4Mode::DISABLED,
            OP_LOGE_WITHOUT_REPORT(nodeName,
                                   "%s HiF4 weights require type 0 for E4M3 input or type 0/1 for HiF4 input, "
                                   "got input dtype %d, activation quantization type %ld.",
                                   expert.expertTypeName, static_cast<int>(expert.quantOutDtype),
                                   static_cast<int64_t>(activationQuantType)),
            return ge::GRAPH_FAILED);
        // 两段 GMM 分别按左矩阵类型校验权重格式，只有 HiF4 乘 HiF4 时允许 ND 权重。
        const auto validWeightFormat = [](ge::Format format, bool hif4Input) {
            return format == ge::FORMAT_FRACTAL_NZ || (hif4Input && format == ge::FORMAT_ND);
        };
        const auto w1Format = context->GetDynamicInputDesc(expert.inputs.weightOne, 0)->GetStorageFormat();
        const auto w2Format = context->GetDynamicInputDesc(expert.inputs.weightTwo, 0)->GetStorageFormat();
        OP_TILING_CHECK(
            !validWeightFormat(w1Format, mode != Hif4Mode::MXFP8_TO_MXFP8) ||
                !validWeightFormat(w2Format, mode == Hif4Mode::HIF4_TO_HIF4),
            OP_LOGE_WITHOUT_REPORT(nodeName,
                                   "%s HiF4 weights require ND or NZ for HiF4 input and NZ for MXFP8 input, "
                                   "got W1 format %d, W2 format %d.",
                                   expert.expertTypeName, static_cast<int>(w1Format), static_cast<int>(w2Format)),
            return ge::GRAPH_FAILED);
        expert.gmmMode = GMM_MODE_HIF4;
        return ge::GRAPH_SUCCESS;
    };

    if (resolve(experts.moe, moeActQuantType, hif4Modes.moe) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    experts.shared.gmmMode = experts.moe.gmmMode;
    if (experts.shared.expertCount > 0 &&
        resolve(experts.shared, sharedActQuantType, hif4Modes.shared) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_TILING_CHECK(
        (moeHif4 && IsW4GmmMode(experts.shared.gmmMode)) || (sharedHif4 && IsW4GmmMode(experts.moe.gmmMode)),
        OP_LOGE_WITHOUT_REPORT(nodeName, "MoE and shared experts cannot mix HiF4 and MXFP4 weights."),
        return ge::GRAPH_FAILED);
    tilingData->moeGmmMode = experts.moe.gmmMode;
    tilingData->sharedGmmMode = experts.shared.gmmMode;
    tilingData->compute.sharedInputIndependent =
        experts.shared.expertCount > 0 && experts.shared.quantOutDtype != experts.moe.quantOutDtype;
    return ge::GRAPH_SUCCESS;
}

/*
 * 校验并记录不依赖权重元数据或问题规模的算子属性；dispatch_quant_mode 区分内部 MX 量化与预量化直通。
 * 直接属性：topo_type、ep_world_size、comm_alg、dispatch_quant_mode、combine_quant_mode、
 * activation、activation_params 和 topk_weights_type。
 * 具体属性的拦截项由各子函数保留，本函数只表达该阶段的执行顺序。
 */
static ge::graphStatus CheckAndSetIndependentAttrs(const gert::TilingContext* context, const MegaMoeConfig& config,
                                                   MegaMoeTilingData* tilingData, const char* nodeName)
{
    OP_TILING_CHECK(CheckAndSetTopoType(context, config, tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "topology type is invalid."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckAndSetEpWorldSizeAttr(context, config, tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "EP world size is invalid."), return ge::GRAPH_FAILED);
    if (tilingData->compute.topoType == TOPO_TYPE_MTE) {
        OP_TILING_CHECK(CheckDedupRequestAttrs(context, config, tilingData, nodeName) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "communication algorithm is invalid."),
                        return ge::GRAPH_FAILED);
    }
    OP_TILING_CHECK(CheckAndSetQuantModeAttrs(context, config, tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "quantization mode attributes are invalid."),
                    return ge::GRAPH_FAILED);
    if (tilingData->compute.topoType == TOPO_TYPE_URMA) {
        const auto* mode = context->GetAttrs()->GetAttrPointer<int64_t>(config.attrCombineCommModeIndex);
        OP_TILING_CHECK(CheckAndSetUrmaDedupMode(mode == nullptr ? COMBINE_COMM_MODE_NO_DEDUP : *mode, tilingData,
                                                 nodeName) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "communication dedup mode request is invalid."),
                        return ge::GRAPH_FAILED);
    }
    OP_TILING_CHECK(CheckActivationParams(context, config, tilingData->compute.topoType, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "activation parameters are invalid."), return ge::GRAPH_FAILED);
    SetActivationAttrParams(context, config, tilingData);
    OP_TILING_CHECK(CheckAndSetTopkWeightsTypeAttr(context, config, tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "topK weights type is invalid."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/*
 * 基于已校验的属性和 tensor 元数据，解析专家 GMM 模式、问题维度和专家数量。
 * 直接属性：dispatch_quant_out_dtype、shared_expert_quant_out_dtype 和 moe_expert_num；前两个属性在
 * mode 4 下表示内部量化输出类型，在 mode 0 下表示预量化输入逻辑类型。
 * GMM 模式、token 维度、hiddenDim 及 shared expert 数量由已校验的 tensor 元数据派生。
 */
static ge::graphStatus CheckAndSetExpertExecutionParams(const gert::TilingContext* context, const MegaMoeConfig& config,
                                                        MegaMoeExpertParams& expertParams,
                                                        MegaMoeTilingData* tilingData, ExpertHif4Modes& hif4Modes,
                                                        const char* nodeName, const QuantizedDtypeList& supportedDtypes)
{
    const auto topo = tilingData->compute.topoType;
    OP_TILING_CHECK(
        CheckAndSetQuantOutDtypes(context, config, expertParams, topo, nodeName, supportedDtypes) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "expert quantization settings are invalid."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        CheckAndSetArch92GmmModes(context, config, expertParams, tilingData, hif4Modes, nodeName) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "expert GMM modes are invalid."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckAndSetTokenDimensions(context, tilingData, config, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "token dimensions are invalid."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckAndSetHiddenDim(context, tilingData, expertParams, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "hiddenDim is invalid."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        CheckAndSetExpertCountAttrs(context, config, expertParams, tilingData, nodeName) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "One or more expert count attributes are invalid."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        CheckExpertTokenNumsShape(context, config, tilingData->compute.moeExpertPerRank, nodeName) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(nodeName, "The shape of expert_token_nums is invalid."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/*
 * 校验并设置 token 容量属性，CCL 容量在完成布局计算后统一检查。
 */
static ge::graphStatus CheckAndSetCapacityAttrs(const gert::TilingContext* context, const MegaMoeConfig& config,
                                                MegaMoeTilingData* tilingData, const char* nodeName)
{
    OP_TILING_CHECK(CheckAndSetMaxTokensPerRankAttr(context, config, tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "maximum tokens per rank is invalid."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckAndSetMaxRecvTokenNumAttr(context, config, tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "maximum received token count is invalid."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/*
 * 去重 per-shape 门集合（请求位已由 CheckDedupRequestAttrs 落库）：prepass 可行性护栏 →
 * dispatch 收益门 → combine 容量护栏。combine 位由 combine_comm_mode 显式决定（开即强制走，撞硬约束报错）；
 * dispatch 位保持内部自动裁决。必须在 bs/h/topK/epWorldSize/numMaxTokensPerRank 全部写入
 * tilingData 之后、workspace 与自适应 buffer 规划之前调用（两者按 dedupMode 定布局）。
 */
static ge::graphStatus SetMteDedupModeParams(MegaMoeTilingData* tilingData, const char* nodeName,
                                             ge::DataType moeQuantOutDtype)
{
    OP_TILING_CHECK(ApplyDedupPrepassChunkGuard(tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "dedup prepass capacity check failed."), return ge::GRAPH_FAILED);
    const auto dispatchStorage = moeQuantOutDtype == Ops::Transformer::DT_HIFLOAT4 ?
                                     TensorStorageSpec{StorageFormat::HIF4} :
                                     GetLegacyTokenStorage(tilingData, IsA4W4GmmMode(tilingData->moeGmmMode) ? 2U : 1U);
    ApplyDedupBenefitGate(tilingData, nodeName, dispatchStorage);
    OP_TILING_CHECK(ApplyDedupCombineCapacityGate(tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "combine dedup capacity check failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckArchitectureCapability(gert::TilingContext* context, const MegaMoeConfig& config,
                                                   const MegaMoeTilingData* tilingData, const char* nodeName)
{
    if (tilingData->compute.topoType == TOPO_TYPE_URMA) {
        const auto& compute = tilingData->compute;
        constexpr int64_t MAX_URMA_AIC_NUM = 64;
        OP_TILING_CHECK(
            compute.aicNum > MAX_URMA_AIC_NUM || compute.aicNum != tilingData->blockAivNum,
            OP_LOGE_FOR_INVALID_VALUE(
                nodeName, "aicNum/aivNum",
                (std::to_string(compute.aicNum) + "/" + std::to_string(tilingData->blockAivNum)).c_str(),
                ("equal (1C1V), with at most " + std::to_string(MAX_URMA_AIC_NUM) + " AICs for Arch92 URMA").c_str()),
            return ge::GRAPH_FAILED);
        OP_TILING_CHECK(compute.topK > compute.moeExpertPerRank * compute.epWorldSize,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                            nodeName, "topk_ids", ("dim1=" + std::to_string(compute.topK)).c_str(),
                            ("topK (dim 1 of topk_ids) must not exceed total MoE experts (" +
                             std::to_string(compute.moeExpertPerRank * compute.epWorldSize) + ")")
                                .c_str()),
                        return ge::GRAPH_FAILED);
        const auto xDesc = context->GetInputDesc(config.xIndex);
        OP_TILING_CHECK(
            xDesc == nullptr || xDesc->GetDataType() != ge::DT_BF16 ||
                tilingData->dispatchQuantMode != DISPATCH_QUANT_MODE_MXFP ||
                (tilingData->moeGmmMode != GMM_MODE_A8W8_ND && tilingData->moeGmmMode != GMM_MODE_A8W8_NZ &&
                 tilingData->moeGmmMode != GMM_MODE_A8W4_NZ && tilingData->moeGmmMode != GMM_MODE_A4W4_ND &&
                 tilingData->moeGmmMode != GMM_MODE_A4W4_NZ),
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                nodeName, "x dtype, dispatch_quant_mode, weight1/weight2 dtype and format",
                "[x dtype=" + (xDesc == nullptr ? std::string("absent") : Ops::Base::ToString(xDesc->GetDataType())) +
                    ", dispatch_quant_mode=" + std::to_string(tilingData->dispatchQuantMode) +
                    ", moeGmmMode=" + std::to_string(tilingData->moeGmmMode) + "]",
                "Arch92 URMA requires BF16 input, internal MX quantization (dispatch_quant_mode=4) "
                "and A8W8/A8W4/A4W4 expert modes"),
            return ge::GRAPH_FAILED);
    } else {
        auto supportedGmmMode = [](uint8_t mode) {
            return mode == GMM_MODE_A8W8_ND || mode == GMM_MODE_A8W8_NZ || mode == GMM_MODE_A8W4_NZ ||
                   mode == GMM_MODE_A4W4_ND || mode == GMM_MODE_A4W4_NZ || mode == GMM_MODE_HIF4;
        };
        bool moeSupported = supportedGmmMode(tilingData->moeGmmMode);
        bool sharedSupported = tilingData->compute.sharedExpertNum == 0U || supportedGmmMode(tilingData->sharedGmmMode);
        OP_TILING_CHECK(
            tilingData->compute.topoType != TOPO_TYPE_MTE || !moeSupported || !sharedSupported,
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                nodeName, "topo_type, weight1/weight2 dtype and format",
                "[topo_type=" + std::to_string(tilingData->compute.topoType) +
                    ", moeGmmMode=" + std::to_string(tilingData->moeGmmMode) + ", sharedGmmMode=" +
                    (tilingData->compute.sharedExpertNum == 0U ? std::string("absent") :
                                                                 std::to_string(tilingData->sharedGmmMode)) +
                    "]",
                "arch92 supports A8W8/A8W4/A4W4 and HiF4 GMM modes with topo_type=MTE(0)"),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

/*
 * 根据路由规模和可用 UB 计算 dispatch 阶段的分批大小、ring 深度及拷贝缓冲区大小。
 */
static MegaMoeDispatchBufferConfig CalcDispatchBufferConfig(const MegaMoeTilingData* tilingData,
                                                            TensorStorageSpec storage, uint32_t availableUbBytes,
                                                            uint32_t fixedBufferBytes = 0U)
{
    MegaMoeDispatchBufferConfig bufferConfig{};
    // 调用方传入的预算已扣除 UB 尾部常驻表。
    // 去重模式：批内 desc/扇出 meta/活跃表暂存紧跟 dispatch 固定区尾动态落位，
    // 此处先从自适应预算里扣掉预留，保证暂存区在任意合法规格下不越 UB。
    if (tilingData->compute.dedupMode != 0 && tilingData->compute.topoType == TOPO_TYPE_MTE) {
        availableUbBytes = availableUbBytes > MegaMoeImpl::DEDUP_DISPATCH_UB_RESERVE_BYTES ?
                               availableUbBytes - MegaMoeImpl::DEDUP_DISPATCH_UB_RESERVE_BYTES :
                               0U;
    }
    uint64_t sendTotalNum = static_cast<uint64_t>(tilingData->compute.numMaxTokensPerRank);
    uint64_t alignedTotalRouteItems = ops::CeilAlign(sendTotalNum, static_cast<uint64_t>(ALIGN_256));
    uint32_t copyBufferBytes = CalcDispatchCopyBufferBytes(tilingData, storage);
    bufferConfig.copyBufferBytes = copyBufferBytes;

    // 一个 dispatch ring slot 包含 token/scale copy buffer 和一条 32B triple。
    uint32_t dispatchSlotBytes = copyBufferBytes + static_cast<uint32_t>(ALIGN_32);
    uint32_t topkIndexTypeBytes = static_cast<uint32_t>(
        CalcTopkIndexTypeBytes(tilingData->compute.numMaxTokensPerRank, tilingData->compute.topK));

    SelectDispatchRingAndRouteBatch(bufferConfig, sendTotalNum, alignedTotalRouteItems, fixedBufferBytes,
                                    dispatchSlotBytes, topkIndexTypeBytes, availableUbBytes);
    return bufferConfig;
}

static uint64_t CalcCombineSyncSlotCountPerExpert(const MegaMoeTilingData* tilingData)
{
    if (tilingData->compute.topoType != TOPO_TYPE_URMA || tilingData->compute.moeExpertPerRank == 0U) {
        return 0U;
    }

    // Arch92 为 1C1V，每个 Cube 对应的唯一 AIV 都是 Combine 消费核。
    uint64_t combineCoreCount = tilingData->compute.aicNum;
    uint64_t maxTokenCountForOneExpert =
        static_cast<uint64_t>(tilingData->compute.numMaxTokensPerRank) * tilingData->compute.epWorldSize;
    uint64_t maxTokenGroupCountForOneExpert =
        ops::CeilDiv(maxTokenCountForOneExpert, static_cast<uint64_t>(COMBINE_TOKEN_GROUP_SIZE));
    return std::max(maxTokenGroupCountForOneExpert, combineCoreCount);
}

/*
 * URMA 保持原有的 SendMask 固定区预算；MTE 直接使用实际的 workspace 清零范围。
 */
static uint64_t CalcUrmaHostFlagElementCount(const MegaMoeTilingData* tilingData)
{
    uint64_t maxWavesPerExpert = ops::CeilDiv<uint64_t>(tilingData->compute.maxOutputSize, L1_TILE_M_256);
    uint64_t waveFlagSlotsPerExpert = maxWavesPerExpert * INT_CACHELINE;
    uint64_t moeExpertCount = tilingData->compute.moeExpertPerRank;
    return moeExpertCount * (2 * waveFlagSlotsPerExpert +
                             static_cast<uint64_t>(INT_CACHELINE) *
                                 (tilingData->compute.aicNum + tilingData->compute.combineSyncSlotCountPerExpert));
}

/*
 * 计算 topK 有效下标发送阶段与路由 ring 深度无关的固定 UB 占用。
 */
static uint32_t CalcTopkValidIndexFixedBufferBytes(const MegaMoeTilingData* tilingData, uint32_t topkValidIndexCoreNum,
                                                   uint64_t totalFlagElementCount, bool bf16TopkWeights)
{
    uint32_t resetElementCountPerCore =
        static_cast<uint32_t>(ops::CeilDiv(totalFlagElementCount, static_cast<uint64_t>(tilingData->blockAivNum)));
    uint32_t resetBatchElementCount = std::min(resetElementCountPerCore, static_cast<uint32_t>(DISPATCH_RESET_BATCH));
    uint32_t resetTensorBytes =
        ops::CeilAlign(resetBatchElementCount, static_cast<uint32_t>(INT32_PER_256B)) * sizeof(int32_t);

    // sendCntAccTensor_ 按每个 topK 有效下标计算发送核负责的最大专家数分配，与 kernel 地址布局一致。
    uint32_t maxExpertCountPerCore = ops::CeilDiv(static_cast<uint32_t>(tilingData->compute.epWorldSize) *
                                                      static_cast<uint32_t>(tilingData->compute.moeExpertPerRank),
                                                  topkValidIndexCoreNum);
    uint32_t sendCountAccumulatorBytes = static_cast<uint32_t>(ops::CeilAlign(
        static_cast<uint64_t>(maxExpertCountPerCore) * sizeof(int32_t), static_cast<uint64_t>(ALIGN_32)));
    if (tilingData->preQuantTileTokens != 0U) {
        // 预量化不申请动态量化的 mxTemp/xOut/xIn；两个 stage 按阶段复用。
        return resetTensorBytes + DOUBLE_BUFFER * tilingData->preQuantStageBytes + sendCountAccumulatorBytes;
    }

    const auto& compute = tilingData->compute;
    if (compute.topoType == TOPO_TYPE_MTE) {
        return resetTensorBytes + sendCountAccumulatorBytes +
               static_cast<uint32_t>(LayoutArch92::CalcMteDispatchQuantUbBytes(compute, bf16TopkWeights));
    }

    // URMA 沿用单路 MXFP8 容量上界，保留服务端 Combine 所需的权重段。
    const uint32_t outputBytes = CalcDispatchCopyBufferBytes(tilingData, 1U);
    const uint32_t inputBytes =
        ops::CeilAlign(static_cast<uint32_t>(compute.h), static_cast<uint32_t>(ALIGN_128)) * sizeof(uint16_t);
    return resetTensorBytes + sendCountAccumulatorBytes + LayoutArch92::MX_DISPATCH_SCRATCH_BYTES +
           DOUBLE_BUFFER * (outputBytes + inputBytes);
}

/*
 * 设置 topK 有效下标发送的两套 UB 配置：先算固定占用，再按 expert 分核的两类 core 各算一套。
 * MTE 的清零范围与 Kernel 使用同一份 WorkspaceLayout。
 */
static void SetTopkValidIndexBufferConfigs(MegaMoeTilingData* tilingData, uint32_t availableUbBytes,
                                           const WorkspaceLayout& workspace, bool bf16TopkWeights)
{
    const bool mte = tilingData->compute.topoType == TOPO_TYPE_MTE;
    const bool sharedMte = tilingData->compute.sharedExpertNum > 0U && mte;
    const uint32_t topkValidIndexCoreNum = sharedMte ? tilingData->compute.aicNum : tilingData->blockAivNum;
    const uint64_t flagElements = mte ? static_cast<uint64_t>(workspace.reset.flags.sizeBytes) / SIZE_INT_32 :
                                        CalcUrmaHostFlagElementCount(tilingData);
    uint32_t sendMaskFixedBufferBytes =
        CalcTopkValidIndexFixedBufferBytes(tilingData, topkValidIndexCoreNum, flagElements, bf16TopkWeights);

    /*
     * 按发送核数均衡分配专家，前 remainder 个发送核多处理一个专家。
     * 分别计算这两类发送核的 UB 配置。
     */
    uint32_t totalExpertCount = tilingData->compute.epWorldSize * tilingData->compute.moeExpertPerRank;
    uint32_t expertCountPerCoreWithoutExtraExpert = totalExpertCount / topkValidIndexCoreNum;
    tilingData->sendMaskCoreCountWithExtraExpert = totalExpertCount % topkValidIndexCoreNum;
    uint32_t expertCountPerCoreWithExtraExpert = expertCountPerCoreWithoutExtraExpert + 1U;
    tilingData->sendMaskConfigForCoreWithExtraExpert = CalcTopkValidIndexBufferConfig(
        tilingData, sendMaskFixedBufferBytes, expertCountPerCoreWithExtraExpert, availableUbBytes);
    tilingData->sendMaskConfigForCoreWithoutExtraExpert = CalcTopkValidIndexBufferConfig(
        tilingData, sendMaskFixedBufferBytes, expertCountPerCoreWithoutExtraExpert, availableUbBytes);
}

static void SetCclLayoutParams(MegaMoeTilingData* tilingData,
                               LayoutArch92::Hif4Mode moeHif4 = LayoutArch92::Hif4Mode::DISABLED,
                               LayoutArch92::Hif4Mode sharedHif4 = LayoutArch92::Hif4Mode::DISABLED)
{
    auto& compute = tilingData->compute;
    const bool isUrma = compute.topoType == TOPO_TYPE_URMA;
    const uint32_t rankNumPerServer =
        tilingData->rankNumPerServer == 0U || tilingData->rankNumPerServer > compute.epWorldSize ?
            static_cast<uint32_t>(compute.epWorldSize) :
            tilingData->rankNumPerServer;
    compute.serverNum = ops::CeilDiv(compute.epWorldSize, static_cast<int64_t>(rankNumPerServer));
    compute.reserveGmm1Output = true;
    compute.reserveCumsum = isUrma;
    LayoutArch92::SetTensorStorage(compute, tilingData->moeGmmMode, tilingData->sharedGmmMode, moeHif4, sharedHif4);
    compute.dispatchFp4 = compute.dispatchInputStorage.format == StorageFormat::MXFP4;
    compute.sharedInputElementsPerByte = compute.sharedInputStorage.format == StorageFormat::MXFP4 ? 2U : 1U;
    compute.ring = LayoutArch92::GetStageRingConfig(compute);

    tilingData->comm = LayoutArch92::MakeCclCommLayoutParams(compute);
}

/*
 * 平台资源不足导致的 Tiling 失败属「合法输入下 Tiling 执行失败」，按 EZ1008 首报正式码。
 * 裸 OP_LOGE 的宏体写死 EZ9999 内部码，不可用于对外首报。
 */
static void ReportPlatformTilingFailure(const char* nodeName, const std::string& reason)
{
    OP_LOGE_WITHOUT_REPORT(nodeName, "%s", reason.c_str());
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {nodeName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

/*
 * 按依赖顺序生成 dispatch、SendMask 和 unpermute 的自适应 UB 配置。
 */
static ge::graphStatus SetAdaptiveBufferConfigs(const gert::TilingContext* context, const MegaMoeConfig& config,
                                                MegaMoeTilingData* tilingData, uint32_t availableUbBytes,
                                                const char* nodeName, const ExpertHif4Modes& hif4Modes,
                                                WorkspaceLayout& workspace)
{
    // 两种拓扑都需要先解析属性，再计算 CCL 布局。
    auto& compute = tilingData->compute;
    compute.activationOutputDivisor = GetActivationOutputDivisor(tilingData->actMode);
    compute.combineQuant = tilingData->combineQuantMode != COMBINE_NO_QUANT;
    compute.topkWeightsPrefetch = tilingData->isTopkWeightsPrefetch;
    compute.combineSyncSlotCountPerExpert = CalcCombineSyncSlotCountPerExpert(tilingData);
    SetCclLayoutParams(tilingData, hif4Modes.moe, hif4Modes.shared);
    workspace = LayoutArch92::MakeWorkspaceLayout(compute, tilingData->moeGmmMode, tilingData->sharedGmmMode,
                                                  tilingData->comm.combineRowAlignmentBytes != 0U);

    auto topKWeightsDesc = context->GetInputDesc(config.topkWeightsIndex);
    const auto topKWeightsDataType = topKWeightsDesc->GetDataType();
    auto xDesc = context->GetInputDesc(config.xIndex);
    if (compute.topoType == TOPO_TYPE_URMA) {
        const auto& comm = tilingData->comm;
        tilingData->dispatchTableUbBaseAddr = 0U;
        OP_TILING_CHECK(availableUbBytes < ARCH92_LAYERED_UB_BYTES,
                        ReportPlatformTilingFailure(
                            nodeName, "Arch92 URMA UB is insufficient: available=" + std::to_string(availableUbBytes) +
                                          " bytes, required=" + std::to_string(ARCH92_LAYERED_UB_BYTES) + " bytes."),
                        return ge::GRAPH_FAILED);
        constexpr uint32_t workUbBytes = ARCH92_LAYERED_WORK_UB_BYTES;
        const uint64_t fixedBytes =
            ops::CeilAlign(static_cast<uint64_t>(compute.epWorldSize * compute.moeExpertPerRank) * sizeof(int32_t),
                           static_cast<uint64_t>(ALIGN_32)) +
            ops::CeilAlign(static_cast<uint64_t>(compute.moeExpertPerRank) * sizeof(int32_t),
                           static_cast<uint64_t>(ALIGN_32)) +
            ALIGN_512;
        const uint64_t minimumDispatchBytes =
            fixedBytes +
            static_cast<uint64_t>(5U) *
                CalcQuantTokenScaleBytes(compute.h, comm.elemsPerByte, compute.topK, comm.topkWeightsPrefetch) +
            L1_TILE_M_256 * ALIGN_32 + ALIGN_256 * 2U * sizeof(int32_t) + ALIGN_32;
        OP_TILING_CHECK(minimumDispatchBytes > workUbBytes,
                        ReportPlatformTilingFailure(
                            nodeName, "Arch92 URMA UB is insufficient for Dispatch routing tables: available=" +
                                          std::to_string(workUbBytes) +
                                          " bytes, required=" + std::to_string(minimumDispatchBytes) + " bytes."),
                        return ge::GRAPH_FAILED);
        tilingData->dispatchBufferConfig =
            CalcDispatchBufferConfig(tilingData, comm.dispatchStorage, workUbBytes, static_cast<uint32_t>(fixedBytes));
        SetPreQuantTileConfig(tilingData, false, 1U, topKWeightsDataType);
        SetTopkValidIndexBufferConfigs(tilingData, workUbBytes, workspace, false);
        SetUrmaUnpermuteBufferConfigs(tilingData, topKWeightsDataType, ARCH92_LAYERED_UB_BYTES,
                                      ARCH92_LAYERED_UB_BYTES);
    } else {
        OP_TILING_CHECK(
            availableUbBytes < ARCH92_FIXED_WORK_UB_BYTES + ARCH92_DISPATCH_TABLE_BYTES,
            ReportPlatformTilingFailure(
                nodeName, "Arch92 UB is insufficient: available=" + std::to_string(availableUbBytes) +
                              " bytes, fixed working area=" + std::to_string(ARCH92_FIXED_WORK_UB_BYTES) +
                              " bytes, dispatch tables=" + std::to_string(ARCH92_DISPATCH_TABLE_BYTES) + " bytes."),
            return ge::GRAPH_FAILED);
        const uint32_t dispatchUbBytes = (availableUbBytes - ARCH92_DISPATCH_TABLE_BYTES) /
                                         static_cast<uint32_t>(ALIGN_512) * static_cast<uint32_t>(ALIGN_512);
        tilingData->dispatchTableUbBaseAddr = dispatchUbBytes;

        tilingData->dispatchBufferConfig =
            CalcDispatchBufferConfig(tilingData, compute.dispatchInputStorage, dispatchUbBytes);

        const bool isPreQuantizedX = xDesc != nullptr && IsPreQuantizedXType(xDesc->GetDataType());
        SetPreQuantTileConfig(tilingData, isPreQuantizedX, compute.dispatchInputStorage, topKWeightsDataType);
        SetTopkValidIndexBufferConfigs(tilingData, availableUbBytes, workspace, topKWeightsDataType == ge::DT_BF16);

        SetUnpermuteBufferConfigs(tilingData, topKWeightsDataType, availableUbBytes,
                                  UnpermuteBufferPolicy::SEPARATE_DEQUANTIZATION);
        const uint32_t rowAlignment = tilingData->comm.combineRowAlignmentBytes;
        OP_LOGI(nodeName, "Arch92 Combine row alignment=%u bytes, packet mode=%u, RSW=off; local writes=NORMAL",
                rowAlignment, rowAlignment != 0U ? CommPacketArch92::ROW_MODE : 0U);
    }
    return ge::GRAPH_SUCCESS;
}

/*
 * A8W4 的 L1 布局由 Host 根据平台报告的 L1 容量统一计算，
 * 供全部 AIC/AIV 消费核使用。
 * M=N=KTile=256：每个 A/W8-B 槽占 64 KiB，每 32 个 K 元素共享一个 scale 字节；
 * A/B scale 覆盖相同的 K 窗口，各自使用双 buffer。
 * 容量按完整 tile 规划，M/N/K 尾块仍复用同一槽位，只缩小搬运范围。
 *
 * 物理布局按地址递增排列：
 * [ A0 ... A(a-1) ][ B physical slots 0 ... b-1 ][ scA0 ][ scB0 ][ scA1 ][ scB1 ]
 * | a * 64 KiB   | b * 64 KiB                  | 2 * (scaleABytes+scaleBBytes) |
 * A 按顺序轮转；B 在两半区间交替，b=4 时物理槽次序为 0、2、1、3。
 *
 * 以 L1 为 512 KiB、max(GMM1 K, GMM2 K)=7168 为例，以下偏移单位均为 KiB：
 * [0] A0 [64] A1 [128] A2 [192] B0 [256] B2 [320] B1 [384] B3
 * [448] scA0 [464] scB0 [480] scA1 [496] scB1 [512]
 * a=3、b=4，每个 scale 槽占 16 KiB，公共 scale K 窗口为 2048。
 *
 * 1. 先预留一组覆盖完整 K 的 A/B scale，估算相等的 A/B 槽数，保留其中的 A 槽数。
 * 2. 改为只预留两组最小 scale（每组覆盖一个 KTile），剩余整槽分配给 B。
 * 3. 将剩余空间分给两组 scale，覆盖范围向下按 KTile 对齐。
 *    第 1 步的完整 K 预算并不表示全部 K scale 都常驻。
 * 4. 在此写出全部偏移，Device 只读取计算好的布局。
 */
static ge::graphStatus CalcMegaMoeL1Layout(uint64_t maxGmmK, uint64_t l1Bytes, MegaMoeL1Layout& layout,
                                           const char* nodeName)
{
    constexpr uint64_t TILE_M = 256;
    constexpr uint64_t TILE_N = 256;
    constexpr uint64_t TILE_K = 256;
    constexpr uint64_t SCALE_BUFFER_NUM = 2;
    constexpr uint64_t K_PER_SCALE_BYTE = 32;
    constexpr uint64_t A_BYTES = TILE_M * TILE_K;
    constexpr uint64_t B_BYTES = TILE_N * TILE_K;
    constexpr uint64_t MIN_SCALE_A_BYTES = TILE_M * (TILE_K / K_PER_SCALE_BYTE);
    constexpr uint64_t MIN_SCALE_B_BYTES = TILE_N * (TILE_K / K_PER_SCALE_BYTE);
    constexpr uint64_t MIN_SCALE_TOTAL_BYTES = SCALE_BUFFER_NUM * (MIN_SCALE_A_BYTES + MIN_SCALE_B_BYTES);
    constexpr uint64_t MIN_L1_BYTES = A_BYTES + B_BYTES + MIN_SCALE_TOTAL_BYTES;

    OP_TILING_CHECK(l1Bytes < MIN_L1_BYTES,
                    ReportPlatformTilingFailure(nodeName, "platform L1 size " + std::to_string(l1Bytes) +
                                                              " bytes is smaller than the minimum required size " +
                                                              std::to_string(MIN_L1_BYTES) + " bytes"),
                    return ge::GRAPH_FAILED);

    // 第 1 步：scale 硬件按 K64 成对存储，每行对应两个 scale 字节。
    // M/N 和 tile 字节数已对齐，不需要额外计算 padding。
    const uint64_t fullKScaleBytesPerRow = (maxGmmK + 63) / 64 * 2;
    const uint64_t fullKScalePairBytes = (TILE_M + TILE_N) * fullKScaleBytesPerRow;
    layout = {};
    layout.aBufferNum = fullKScalePairBytes < l1Bytes ? (l1Bytes - fullKScalePairBytes) / (A_BYTES + B_BYTES) : 1;
    layout.aBufferNum = std::max(uint64_t{1}, std::min(layout.aBufferNum, MegaMoeL1Layout::MAX_A_BUFFER_NUM));

    // 第 2 步：固定 A 槽数，先预留两组最小 scale，再分配 B 槽。
    layout.bBufferNum = (l1Bytes - layout.aBufferNum * A_BYTES - MIN_SCALE_TOTAL_BYTES) / B_BYTES;
    layout.bBufferNum = std::min(layout.bBufferNum, MegaMoeL1Layout::MAX_B_BUFFER_NUM);

    // 第 3 步：A/B scale 覆盖相同数量的 K tile，各自使用两个槽位。
    const uint64_t scaleBudgetBytes = l1Bytes - layout.aBufferNum * A_BYTES - layout.bBufferNum * B_BYTES;
    const uint64_t requiredKTiles = std::max(uint64_t{1}, (maxGmmK + TILE_K - 1) / TILE_K);
    const uint64_t scaleKTiles = std::min(scaleBudgetBytes / MIN_SCALE_TOTAL_BYTES, requiredKTiles);
    layout.tileK = TILE_K;
    layout.scaleK = scaleKTiles * TILE_K;
    layout.aSlotBytes = A_BYTES;
    layout.bSlotBytes = B_BYTES;
    layout.scaleASlotBytes = scaleKTiles * MIN_SCALE_A_BYTES;
    layout.scaleBSlotBytes = scaleKTiles * MIN_SCALE_B_BYTES;

    // 第 4 步：顺序排布 A、交错排布 B，再放两组 scale，保证各区域不重叠。
    for (uint64_t slot = 0; slot < layout.aBufferNum; ++slot) {
        layout.aOffsets[slot] = slot * A_BYTES;
    }
    const uint64_t bBase = layout.aBufferNum * A_BYTES;
    for (uint64_t slot = 0; slot < layout.bBufferNum; ++slot) {
        const uint64_t physicalSlot = (slot & 1) * ((layout.bBufferNum + 1) / 2) + slot / 2;
        layout.bOffsets[slot] = bBase + physicalSlot * B_BYTES;
    }
    const uint64_t scaleBase = bBase + layout.bBufferNum * B_BYTES;
    for (uint64_t slot = 0; slot < SCALE_BUFFER_NUM; ++slot) {
        layout.scaleAOffsets[slot] = scaleBase + slot * (layout.scaleASlotBytes + layout.scaleBSlotBytes);
        layout.scaleBOffsets[slot] = layout.scaleAOffsets[slot] + layout.scaleASlotBytes;
    }
    return ge::GRAPH_SUCCESS;
}

// HiF4 按实际存储格式检查 L1 容量下限。
static ge::graphStatus CheckHif4L1Capacity(const MegaMoeTilingData* tilingData, const ExpertHif4Modes& hif4Modes,
                                           uint64_t l1Size, const char* nodeName)
{
    const auto& compute = tilingData->compute;
    int64_t minimumL1 = 0;
    if (hif4Modes.moe != Hif4Mode::DISABLED) {
        minimumL1 =
            std::max(LayoutArch92::CalcHif4GmmL1Bytes(compute.dispatchInputStorage, L1_TILE_M_256, L1_TILE_N),
                     LayoutArch92::CalcHif4GmmL1Bytes(compute.activationOutputStorage, L1_TILE_M_256, L1_TILE_N));
    }
    if (hif4Modes.shared != Hif4Mode::DISABLED) {
        minimumL1 =
            std::max({minimumL1, LayoutArch92::CalcHif4GmmL1Bytes(compute.sharedInputStorage, L1_TILE_M_256, L1_TILE_N),
                      LayoutArch92::CalcHif4GmmL1Bytes(compute.sharedActivationStorage, L1_TILE_M_256, L1_TILE_N)});
    }
    OP_TILING_CHECK(l1Size < static_cast<uint64_t>(minimumL1),
                    ReportPlatformTilingFailure(
                        nodeName, "Insufficient L1 for a HiF4 GMM tile: available=" + std::to_string(l1Size) +
                                      " bytes, required=" + std::to_string(minimumL1) + " bytes."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

#ifdef MEGA_MOE_HAS_HIF4_KEYS
static uint64_t CalcHif4TilingKey(const gert::TilingContext* context, const MegaMoeExpertParams& experts,
                                  const ExpertHif4Modes& modes)
{
    const auto encodeQuant = [](const ExpertParams& expert, Hif4Mode mode) -> int64_t {
        switch (mode) {
            case Hif4Mode::HIF4_TO_HIF4:
            case Hif4Mode::HIF4_TO_MXFP8:
                return TILINGKEY_HIF4_INPUT;
            case Hif4Mode::MXFP8_TO_MXFP8:
                return TILINGKEY_MXFP8_INPUT_HIF4;
            default:
                return EXPERT_QUANT_MODE_MAP.at(expert.quantOutDtype);
        }
    };
    const auto moeWeight = context->GetDynamicInputDesc(experts.moe.inputs.weightOne, 0)->GetDataType();
    const bool hasShared = experts.shared.expertCount > 0;
    const auto sharedWeight =
        hasShared ? context->GetDynamicInputDesc(experts.shared.inputs.weightOne, 0)->GetDataType() : moeWeight;
    const auto moeQuant = encodeQuant(experts.moe, modes.moe);
    const auto sharedQuant = hasShared ? encodeQuant(experts.shared, modes.shared) : moeQuant;
    return GET_TPL_TILING_KEY(static_cast<int64_t>(moeWeight), static_cast<int64_t>(sharedWeight), moeQuant,
                              sharedQuant, TILINGKEY_TPL_MTE);
}
#endif

/*
 * 完成提交前的资源检查，再统一提交 workspace、block dim、tiling key 及诊断信息。
 */
static ge::graphStatus CommitTilingResult(gert::TilingContext* context, const MegaMoeConfig& config,
                                          const MegaMoeExpertParams& expertParams, MegaMoeTilingData* tilingData,
                                          const ExpertHif4Modes& hif4Modes, const WorkspaceLayout& workspaceLayout,
                                          const char* nodeName)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t l1Size = 0U;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    if (hif4Modes.Enabled()) {
        if (CheckHif4L1Capacity(tilingData, hif4Modes, l1Size, nodeName) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
#ifndef MEGA_MOE_HAS_HIF4_KEYS
        OP_LOGE_WITHOUT_REPORT(nodeName, "HiF4 MegaMoe requires Ascend DevKit 9.3 or newer.");
        return ge::GRAPH_FAILED;
#endif
    } else {
        // 共享专家与路由专家使用相同且已校验的 H/hiddenDim 维度。
        const auto maxK = std::max(
            static_cast<uint64_t>(tilingData->compute.h),
            static_cast<uint64_t>(GetActivationOutputWidth(tilingData->compute.hiddenDim, tilingData->actMode)));
        OP_TILING_CHECK(CalcMegaMoeL1Layout(maxK, l1Size, tilingData->a8w4L1Layout, nodeName) != ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(nodeName, "calculate A8W4 L1 layout failed"), return ge::GRAPH_FAILED);
    }
    OP_LOGD(nodeName, "platform L1 size is %lu bytes", l1Size);

    auto capacityComm = tilingData->comm;
    if (!hif4Modes.Enabled()) {
        // MXFP4 保留 Arch92 既有的 FP8 容量上界；HiF4 已按实际格式检查。
        capacityComm.elemsPerByte = 1U;
        capacityComm.dispatchStorage = {StorageFormat::MXFP8};
    }
    OP_TILING_CHECK(CheckCclBufferCapacity(context, config, tilingData, workspaceLayout, nodeName, &capacityComm) !=
                        ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "CCL buffer capacity is insufficient."), return ge::GRAPH_FAILED);
    if (tilingData->compute.topoType == TOPO_TYPE_URMA) {
        const auto requiredWindowBytes = MemoryLayoutDetail::CeilAlign(
            CalcCclComputeOffset(tilingData->comm) + workspaceLayout.workspaceSize, MemoryLayoutDetail::ALIGN_512);
        OP_LOGI(nodeName,
                "Arch92 URMA Wave/ACK: AIC=%ld AIV=%u servers=%ld workspace=%ld bytes requiredWindow=%ld bytes",
                tilingData->compute.aicNum, tilingData->blockAivNum, tilingData->compute.serverNum,
                workspaceLayout.workspaceSize, requiredWindowBytes);
    }
    OP_TILING_CHECK(SetWorkspace(context, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "Tiling set workspace failed."), return ge::GRAPH_FAILED);

    context->SetBlockDim(
        ascendcPlatform.CalcTschBlockDim(tilingData->blockAivNum, tilingData->compute.aicNum, tilingData->blockAivNum));
    context->SetScheduleMode(1);
#ifdef MEGA_MOE_HAS_HIF4_KEYS
    const uint64_t tilingKey = hif4Modes.Enabled() ? CalcHif4TilingKey(context, expertParams, hif4Modes) :
                                                     CalcTilingKey(context, expertParams, tilingData);
#else
    const uint64_t tilingKey = CalcTilingKey(context, expertParams, tilingData);
#endif
    OP_LOGI(nodeName, "OP TilingKey is %lu", tilingKey);
    context->SetTilingKey(tilingKey);

    PrintMegaMoeTilingData(tilingData, nodeName);
    PrintWorkspaceLayout(&workspaceLayout, nodeName);
    PrintPeermemInfo(tilingData, nodeName);
    return ge::GRAPH_SUCCESS;
}

} // namespace

ge::graphStatus MegaMoeTilingFuncImplArch92(gert::TilingContext* context, MegaMoeConfig& config)
{
    const char* nodeName = context->GetNodeName();
    OP_LOGI(nodeName, "Enter MegaMoe tiling check func.");

    MegaMoeTilingData* tilingData = context->GetTilingData<MegaMoeTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);

    OP_TILING_CHECK(CheckRequiredTensorPtrNullptr(context, config) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "tensor pointer check failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckUnsupportedOptionalInputs(context, config, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "unsupported optional input is present."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckRequiredAttrPtrNullptr(context, config) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "attribute pointer check failed."), return ge::GRAPH_FAILED);

    // 独立属性：topo_type、ep_world_size、comm_alg、dispatch_quant_mode、combine_quant_mode、
    // activation、activation_params 和 topk_weights_type。
    OP_TILING_CHECK(CheckAndSetIndependentAttrs(context, config, tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "independent attributes are invalid."), return ge::GRAPH_FAILED);
    // scales 的 descriptor/shape 判空必须先于后续 dtype、format 和 shape 校验。
    OP_TILING_CHECK(CheckScalesInput(context, config, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "scales input requirements are not satisfied."),
                    return ge::GRAPH_FAILED);

    // Tensor 契约：不读取 attr；先确定 weight/scale 组织形式，再校验 dtype、format 和 shape。
    const auto& supportedDtypes =
        tilingData->compute.topoType == TOPO_TYPE_MTE ? ARCH92_MTE_QUANTIZED_DTYPES : MX_QUANTIZED_DTYPES;
    MegaMoeExpertParams expertParams = MakeExpertParams(config);
    OP_TILING_CHECK(CheckAndSetTensorMetadata(context, config, expertParams, tilingData, nodeName, supportedDtypes) !=
                        ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "tensor metadata is invalid."), return ge::GRAPH_FAILED);

    // 专家执行属性：dispatch_quant_out_dtype、shared_expert_quant_out_dtype 和 expert_num。
    ExpertHif4Modes hif4Modes{};
    OP_TILING_CHECK(CheckAndSetExpertExecutionParams(context, config, expertParams, tilingData, hif4Modes, nodeName,
                                                     supportedDtypes) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "expert execution parameters are invalid."),
                    return ge::GRAPH_FAILED);

    // 容量属性：num_max_tokens_per_rank、max_recv_token_num 和 ccl_buffer_size。
    OP_TILING_CHECK(CheckAndSetCapacityAttrs(context, config, tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "capacity attributes are invalid."), return ge::GRAPH_FAILED);

    // 通信去重：请求位落库 + per-shape 收益/容量门。prepass 容量护栏要读 numMaxTokensPerRank，
    // 故必须排在容量属性落库之后；CCL 窗口下界在收益门确定最终布局后于 CommitTilingResult 中检查。
    if (tilingData->compute.topoType == TOPO_TYPE_MTE) {
        OP_TILING_CHECK(
            SetMteDedupModeParams(tilingData, nodeName, expertParams.moe.quantOutDtype) != ge::GRAPH_SUCCESS,
            OP_LOGE_WITHOUT_REPORT(nodeName, "dedup mode params are invalid."), return ge::GRAPH_FAILED);
    }

    // 平台与资源规划。
    uint32_t aicNum = 0U;
    uint64_t ubSize = 0U;
    OP_TILING_CHECK(CheckAndSetPlatformParams(context, tilingData, aicNum, ubSize, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "platform parameters are invalid."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckArchitectureCapability(context, config, tilingData, nodeName) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "architecture capability is invalid."), return ge::GRAPH_FAILED);

    tilingData->dispatchRowOrder = SelectDispatchRowOrder(*tilingData);
    SetWaveParams(tilingData, aicNum);
    WorkspaceLayout workspace{};
    OP_TILING_CHECK(SetAdaptiveBufferConfigs(context, config, tilingData, static_cast<uint32_t>(ubSize), nodeName,
                                             hif4Modes, workspace) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(nodeName, "adaptive UB buffer configuration failed."),
                    return ge::GRAPH_FAILED);

    return CommitTilingResult(context, config, expertParams, tilingData, hif4Modes, workspace, nodeName);
}

static ge::graphStatus MegaMoeTilingFuncArch92(gert::TilingContext* context)
{
    MegaMoeConfig config;
    return MegaMoeTilingFuncImplArch92(context, config);
}

struct MegaMoeCompileInfoArch92 {};

static ge::graphStatus TilingParseForMegaMoeArch92(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

namespace MegaMoeArch92Tiling {
IMPL_OP_OPTILING(MegaMoe)
    .Tiling(MegaMoeTilingFuncArch92)
    .TilingParse<MegaMoeCompileInfoArch92>(TilingParseForMegaMoeArch92);
} // namespace MegaMoeArch92Tiling

#if RUNTIME_VERSION_NUM >= EXCEPTION_DUMP_SUPPORT_VERSION && METADEF_VERSION_NUM >= EXCEPTION_DUMP_SUPPORT_VERSION
__attribute__((constructor)) static void RegisterMegaMoeArch92ExceptionFunc()
{
    RegisterMegaMoeException();
}
#endif

} // namespace optiling
