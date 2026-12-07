/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
  */

/*!
 * \file fia_tiling_nonquant_arch31.cpp
 * \brief arch31 (KirinX90 / Kirin9030) non-quant Tiling 实现
 */

#include "fia_tiling_nonquant_arch31.h"
#include "../fused_infer_attention_score_tiling.h"
#include "../fia_tiling_info.h"
#include "fused_infer_attention_score_tiling_check_arch31.h"
#include "../fused_infer_attention_score_tiling_index.h"
#include "err/ops_err.h"
#include "log/log.h"

#include <cstdlib>
#include <string>

using namespace ge;
using namespace AscendC;
namespace optiling {

namespace {
constexpr uint32_t ARCH31_CUBE_M = 16;
constexpr uint32_t ARCH31_CUBE_K = 16;
constexpr uint32_t ARCH31_M_BASE_D256 = 32;
constexpr uint32_t ARCH31_M_BASE_DEFAULT = ARCH31_M_BASE_D256;
constexpr uint32_t ARCH31_N_BASE_UB = 128;
constexpr uint32_t ARCH31_D_INNER_DEFAULT = 256;
constexpr uint64_t ARCH31_FP16_BYTES = 2;
constexpr uint64_t ARCH31_FP32_BYTES = 4;
// mask 每个 slot 的行跨度固定 128 元素（与 kernel 的 kMaskRowStride 一致）：
// 向量 mask load/store 以 128 lane 为粒度，Bc<128 时行跨度也必须覆盖整行。
constexpr uint32_t ARCH31_MASK_ROW_STRIDE = ARCH31_N_BASE_UB;

constexpr uint32_t ARCH31_LAYOUT_BNSD = static_cast<uint32_t>(FIA_LAYOUT_ARCH31::BNSD);
constexpr uint32_t ARCH31_LAYOUT_BSND = static_cast<uint32_t>(FIA_LAYOUT_ARCH31::BSND);
constexpr uint32_t ARCH31_LAYOUT_BSH = static_cast<uint32_t>(FIA_LAYOUT_ARCH31::BSH);

constexpr uint32_t ARCH31_HP_ALIGN = 16;
constexpr uint32_t ARCH31_HP_S1_PREFILL_MAX = 64;
constexpr uint32_t ARCH31_HP_S1_DECODE = 1;
constexpr uint32_t ARCH31_HP_DIM_MIN = 16;
constexpr uint32_t ARCH31_HP_DIM_MAX = 512;
constexpr uint32_t ARCH31_HP_KV_MAX = 2048;
constexpr uint32_t ARCH31_HP_DECODE_GROUP_MAX = 16;

// UB 每行（mBaseSize=Br 行）字节数，与实际 kernel Init 的 T*Buf 分配一致：
//   s2Scratch + pOut(fp16，HP 双 slot / legacy 单 slot) + 3 个 row 累加器 + O_acc
//   + mask（HP 双 slot / legacy 单 slot，行跨度 ARCH31_MASK_ROW_STRIDE）
inline uint64_t Arch31UbPerRow(uint32_t nDeal, uint32_t scratchCols, uint32_t dInner, bool isHp, bool splitSpPv,
                               bool hasMask, bool maskIsFp16, bool accDouble)
{
    const uint64_t computeBytes = isHp ? ARCH31_FP16_BYTES : ARCH31_FP32_BYTES;
    // 中间 fp16 buffer：prefill 拆成 spUb(2*nDeal) + pvUb(2*dInner)；其余路径仍是 pOut(slots*scratchCols)。
    uint64_t intermBytes;
    if (splitSpPv) {
        intermBytes = 2ULL * static_cast<uint64_t>(nDeal) * ARCH31_FP16_BYTES +
                      2ULL * static_cast<uint64_t>(dInner) * ARCH31_FP16_BYTES;
    } else {
        const uint64_t pOutSlots = isHp ? 2ULL : 1ULL;
        intermBytes = pOutSlots * static_cast<uint64_t>(scratchCols) * ARCH31_FP16_BYTES;
    }
    const uint64_t maskSlots = isHp ? 2ULL : 1ULL;
    // rowMax/rowMaxPrev 在 HP_PREFILL 流水下按 pp 双份，rowSum 仍单份。
    const uint64_t accRows = accDouble ? 5ULL : 3ULL;
    uint64_t perRow = static_cast<uint64_t>(scratchCols) * computeBytes + intermBytes + accRows * computeBytes +
                      static_cast<uint64_t>(dInner) * computeBytes;
    if (hasMask) {
        // fp16 mask 只有 attenMaskUb；其他 dtype 额外有一份 u8 暂存。
        const uint64_t maskElemBytes = maskIsFp16 ? ARCH31_FP16_BYTES : (ARCH31_FP16_BYTES + 1ULL);
        perRow += maskSlots * static_cast<uint64_t>(ARCH31_MASK_ROW_STRIDE) * maskElemBytes;
    }
    return perRow;
}

// 用 platform 返回的真实 UB 容量求最大 Br（16 行对齐）；nDealMax 为单 tile KV 列数（Bc）。
// 除按行分配的 buffer 外，legacy 还有一块与 Br 无关的 KV 尾块补齐区（16 * D 元素）。
inline uint32_t Arch31UbMUpper(uint64_t ubBytes, uint32_t dInner, uint32_t nDealMax, bool isHp, bool hasMask,
                               bool maskIsFp16, bool accDouble)
{
    const uint32_t nDeal = std::min<uint32_t>(nDealMax, ARCH31_N_BASE_UB);
    const uint64_t scratchCols = std::max<uint64_t>(nDeal, dInner);
    // HP_PREFILL 使用 S/P 与 PV 拆分的 UB；decode/legacy 仍是 pOut。
    const bool splitSpPv = isHp && accDouble;
    const uint64_t perRow = Arch31UbPerRow(nDeal, static_cast<uint32_t>(scratchCols), dInner, isHp, splitSpPv, hasMask,
                                           maskIsFp16, accDouble);
    const uint64_t fixedBytes =
        isHp ? 0ULL : 16ULL * ((static_cast<uint64_t>(dInner) + 15ULL) & ~15ULL) * ARCH31_FP16_BYTES;
    if (perRow == 0 || ubBytes <= fixedBytes) {
        return ARCH31_M_BASE_D256;
    }
    uint32_t m = static_cast<uint32_t>((ubBytes - fixedBytes) / perRow);
    return (m / ARCH31_CUBE_M) * ARCH31_CUBE_M;
}

struct Arch31Dims {
    uint32_t b = 0;
    uint32_t heads = 0;
    uint32_t kvHeads = 0;
    uint32_t s1 = 0;
    uint32_t s2 = 0;
    uint32_t dQ = 0;
    uint32_t dK = 0;
    uint32_t dV = 0;
};

bool ParseLayoutDimsArch31(const gert::Shape& queryShape, const gert::Shape& keyShape, const gert::Shape& valueShape,
                           const std::string& layout, uint32_t headsAttr, uint32_t kvHeadsAttr, Arch31Dims& dims)
{
    if (layout == "BNSD") {
        if (queryShape.GetDimNum() != 4 || keyShape.GetDimNum() != 4 || valueShape.GetDimNum() != 4) {
            return false;
        }
        dims.b = static_cast<uint32_t>(queryShape.GetDim(0));
        dims.heads = static_cast<uint32_t>(queryShape.GetDim(1));
        dims.s1 = static_cast<uint32_t>(queryShape.GetDim(2));
        dims.dQ = static_cast<uint32_t>(queryShape.GetDim(3));
        dims.kvHeads = static_cast<uint32_t>(keyShape.GetDim(1));
        dims.s2 = static_cast<uint32_t>(keyShape.GetDim(2));
        dims.dK = static_cast<uint32_t>(keyShape.GetDim(3));
        dims.dV = static_cast<uint32_t>(valueShape.GetDim(3));
        return true;
    } else if (layout == "BSND") {
        if (queryShape.GetDimNum() != 4 || keyShape.GetDimNum() != 4 || valueShape.GetDimNum() != 4) {
            return false;
        }
        dims.b = static_cast<uint32_t>(queryShape.GetDim(0));
        dims.s1 = static_cast<uint32_t>(queryShape.GetDim(1));
        dims.heads = static_cast<uint32_t>(queryShape.GetDim(2));
        dims.dQ = static_cast<uint32_t>(queryShape.GetDim(3));
        dims.s2 = static_cast<uint32_t>(keyShape.GetDim(1));
        dims.kvHeads = static_cast<uint32_t>(keyShape.GetDim(2));
        dims.dK = static_cast<uint32_t>(keyShape.GetDim(3));
        dims.dV = static_cast<uint32_t>(valueShape.GetDim(3));
        return true;
    } else if (layout == "BSH") {
        if (queryShape.GetDimNum() != 3 || keyShape.GetDimNum() != 3 || valueShape.GetDimNum() != 3) {
            return false;
        }
        if (headsAttr == 0 || kvHeadsAttr == 0) {
            return false;
        }
        int64_t qFused = queryShape.GetDim(2);
        int64_t kFused = keyShape.GetDim(2);
        int64_t vFused = valueShape.GetDim(2);
        if (qFused % static_cast<int64_t>(headsAttr) != 0 || kFused % static_cast<int64_t>(kvHeadsAttr) != 0 ||
            vFused % static_cast<int64_t>(kvHeadsAttr) != 0) {
            return false;
        }
        dims.b = static_cast<uint32_t>(queryShape.GetDim(0));
        dims.s1 = static_cast<uint32_t>(queryShape.GetDim(1));
        dims.heads = headsAttr;
        dims.dQ = static_cast<uint32_t>(qFused / static_cast<int64_t>(headsAttr));
        dims.s2 = static_cast<uint32_t>(keyShape.GetDim(1));
        dims.kvHeads = kvHeadsAttr;
        dims.dK = static_cast<uint32_t>(kFused / static_cast<int64_t>(kvHeadsAttr));
        dims.dV = static_cast<uint32_t>(vFused / static_cast<int64_t>(kvHeadsAttr));
        return true;
    } else {
        return false;
    }
}

inline uint64_t Arch31Align16(uint64_t v)
{
    return (v + 15ULL) & ~15ULL;
}

// HP 路径 L1 实际占用（与 FiaBlockCubeNonQuantArch31::Init 的分配公式保持一致）。
inline uint64_t Arch31HpL1Bytes(uint64_t br, uint64_t bc, uint64_t dInner, uint32_t qSlots)
{
    constexpr uint64_t kHalfBytes = ARCH31_FP16_BYTES;
    constexpr uint64_t kFracHalfElems = 256ULL; // 16 x 16
    uint64_t mFragRows = Arch31Align16(br);
    uint64_t dFragCols = Arch31Align16(dInner);
    uint64_t pFragCols = Arch31Align16(bc);
    uint64_t qpFragCols = std::max(dFragCols, pFragCols);
    uint64_t qp = static_cast<uint64_t>(qSlots) * mFragRows * qpFragCols * kHalfBytes;
    uint64_t kv = 4ULL * Arch31Align16(bc) * dFragCols * kHalfBytes; // HP: K0/K1/V0/V1
    uint64_t pOnchip = 2ULL * ((br + 15ULL) / 16ULL) * ((bc + 15ULL) / 16ULL) * kFracHalfElems * kHalfBytes;
    uint64_t qkRes = 2ULL * mFragRows * pFragCols * kHalfBytes;
    uint64_t pvRes = 2ULL * mFragRows * dFragCols * kHalfBytes;
    return qp + kv + pOnchip + qkRes + pvRes;
}
} // namespace

ge::graphStatus FiaTilingNonQuantArch31::DoTiling()
{
    // 1. 平台信息获取
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "platformInfoPtr is null");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    // 2. 获取输入 shape
    auto queryShape = context_->GetInputShape(0)->GetStorageShape();
    auto keyShape = context_->GetInputShape(1)->GetStorageShape();
    auto valueShape = context_->GetInputShape(2)->GetStorageShape();

    // 3 获取属性
    auto attrs = context_->GetAttrs();
    float scaleValue = 1.0f;
    std::string inputLayout = "BNSD";
    int64_t softmaxLseFlag = 0;
    uint32_t kvHeadNumsAttr = 0;
    int32_t numHeadsAttr = 0;
    if (attrs != nullptr) {
        auto numHeadsAttrPtr = attrs->GetAttrPointer<int32_t>(ATTR_N_INDEX);
        if (numHeadsAttrPtr != nullptr) {
            numHeadsAttr = static_cast<uint32_t>(*numHeadsAttrPtr);
        }
        auto scaleAttr = attrs->GetAttrPointer<float>(ATTR_SCALE_INDEX);
        if (scaleAttr != nullptr) {
            scaleValue = *scaleAttr;
        }
        auto layoutStr = attrs->GetStr(ATTR_INPUT_LAYOUT_INDEX);
        if (layoutStr != nullptr) {
            inputLayout = std::string(layoutStr);
        }
        auto kvHeadNumsAttrPtr = attrs->GetAttrPointer<int32_t>(ATTR_NUM_KV_HEADS_INDEX);
        if (kvHeadNumsAttrPtr != nullptr) {
            kvHeadNumsAttr = static_cast<uint32_t>(*kvHeadNumsAttrPtr);
        }
        auto lseFlagAttr = attrs->GetAttrPointer<bool>(ATTR_SOFTMAX_LSE_FLAG_INDEX);
        if (lseFlagAttr != nullptr) {
            softmaxLseFlag = (*lseFlagAttr) ? 1 : 0;
        }
    }

    Arch31Dims dims;
    if (!ParseLayoutDimsArch31(queryShape, keyShape, valueShape, inputLayout, static_cast<uint32_t>(numHeadsAttr),
                               kvHeadNumsAttr, dims)) {
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),
                                    "arch31 layout=%s shape parse failed (expect BNSD/BSND 4D, or BSH 3D with "
                                    "num_heads/kv_head_nums attrs and dim2==H*D==KvH*D)",
                                    inputLayout.c_str());
        return ge::GRAPH_FAILED;
    }
    uint32_t B = dims.b;
    uint32_t H = dims.heads;
    uint32_t S1 = dims.s1;
    uint32_t D = dims.dQ;
    uint32_t KvH = dims.kvHeads;
    uint32_t S2 = dims.s2;

    // GQA: group = H / KvH
    uint32_t group = 1;
    if (KvH > 0) {
        group = H / KvH;
    }

    // 4. 计算切D 分档 + M_BASE / N_BASE / D_inner （按 Get Core MemSize + UB 反压联合分档）
    // 带宽微基准开关（仅调试）：置 1 时 legacy kernel 只做 GM->L1->GM 搬移。
    const char* bwBenchEnv = std::getenv("FIA_ARCH31_BW_BENCH");
    bwBench_ = (bwBenchEnv != nullptr) && (std::string(bwBenchEnv) == "1");
    if (bwBench_) {
        const char* repeatEnv = std::getenv("FIA_ARCH31_BW_BENCH_REPEAT");
        int repeat = (repeatEnv != nullptr) ? std::atoi(repeatEnv) : 1;
        bwBenchRepeat_ = (repeat > 0) ? static_cast<uint32_t>(repeat) : 1U;
    }
    auto attenMaskShapeOpt = context_->GetOptionalInputShape(ATTEN_MASK_INDEX);
    const bool attenMaskTensorFlag = (attenMaskShapeOpt != nullptr);
    bool attenMaskIsFp16 = false;
    if (attenMaskTensorFlag) {
        auto maskDesc = context_->GetOptionalInputDesc(ATTEN_MASK_INDEX);
        attenMaskIsFp16 = (maskDesc != nullptr) && (maskDesc->GetDataType() == ge::DT_FLOAT16);
    }
    uint32_t mBase = 0;
    uint32_t nBase = 0;
    uint32_t dInner = 0;
    bool needSplitD = false;
    uint32_t dTile = 0;
    uint32_t kTileQK = 0;
    uint32_t nTileV = 0;
    uint32_t mBaseDeal = 0;
    uint32_t kTileV = 0;
    if (CalcTilingParams(mBase, nBase, dInner, needSplitD, dTile, kTileQK, nTileV, mBaseDeal, kTileV,
                         attenMaskTensorFlag, attenMaskIsFp16) != ge::GRAPH_SUCCESS) {
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "CalcTilingParams failed");
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context_->GetNodeName(),
            "[arch31][input] layout=%s B=%u H=%u KvH=%u group=%u S1=%u S2=%u D=%u mask=%u scale=%f",
            inputLayout.c_str(), B, H, KvH, group, S1, S2, D, attenMaskTensorFlag ? 1U : 0U, scaleValue);
    OP_LOGD(context_->GetNodeName(), "[arch31][base] needSplitD=%d dTile=%u Br0=%u Bc0=%u kQK=%u nTileV=%u kTileV=%u",
            static_cast<int32_t>(needSplitD), dTile, mBaseDeal, nBase, kTileQK, nTileV, kTileV);

    // HP 形状约束：D in [16,512] 且 16 对齐；KV_SIZE in [16,2048] 且 16 对齐。
    // prefill: S1 <= 64；decode: S1 == 1 且 group ∈ [1,16]（head-pack 的 G 由 H/KvH 动态推导）。
    const bool hpDimOk = (D >= ARCH31_HP_DIM_MIN) && (D <= ARCH31_HP_DIM_MAX) && (D % ARCH31_HP_ALIGN == 0);
    const bool hpKvLenOk = (S2 >= ARCH31_HP_ALIGN) && (S2 <= ARCH31_HP_KV_MAX) && (S2 % ARCH31_HP_ALIGN == 0);
    const bool hpCommonOk = hpDimOk && hpKvLenOk && (inputLayout == "BNSD") && (softmaxLseFlag == 0) && !needSplitD;
    const uint32_t hpGroup = (KvH > 0U) ? (H / KvH) : 0U;
    const bool hpDecodeHit = hpCommonOk && (S1 == ARCH31_HP_S1_DECODE) && (KvH > 0U) && (H % KvH == 0U) &&
                             (hpGroup >= 2U) && (hpGroup <= ARCH31_HP_DECODE_GROUP_MAX);
    const bool hpPrefillHit = hpCommonOk && (S1 >= 1U) && (S1 <= ARCH31_HP_S1_PREFILL_MAX) && !hpDecodeHit;
    // 带宽微基准固定在 legacy 模板上执行（该模板内置纯搬运分支）。
    const uint32_t kernelPath =
        bwBench_ ? ARCH31_PATH_LEGACY :
                   (hpDecodeHit ? ARCH31_PATH_HP_DECODE : (hpPrefillHit ? ARCH31_PATH_HP_PREFILL : ARCH31_PATH_LEGACY));
    const uint32_t hpCode = kernelPath;
    const bool isHp = (kernelPath != ARCH31_PATH_LEGACY);
    const bool hpPrefill = (kernelPath == ARCH31_PATH_HP_PREFILL);
    OP_LOGD(
        context_->GetNodeName(),
        "[arch31][gate] dimOk=%d kvLenOk=%d commonOk=%d decode=%d prefill=%d group=%u -> path=%u(0=legacy,1=prefill,"
        "2=decode)",
        static_cast<int32_t>(hpDimOk), static_cast<int32_t>(hpKvLenOk), static_cast<int32_t>(hpCommonOk),
        static_cast<int32_t>(hpDecodeHit), static_cast<int32_t>(hpPrefillHit), hpGroup, kernelPath);

    // 5. 计算 TilingKey
    uint32_t layoutCode = ARCH31_LAYOUT_BNSD;
    if (inputLayout == "BSND") {
        layoutCode = ARCH31_LAYOUT_BSND;
    } else if (inputLayout == "BSH") {
        layoutCode = ARCH31_LAYOUT_BSH;
    }
    // HP_PREFILL / HP_DECODE 模板只支持 BNSD 输入（gate 已保证），这里再显式固定一次。
    const uint32_t keyLayout = isHp ? ARCH31_LAYOUT_BNSD : layoutCode;
    uint64_t tilingKey = CalcTilingKey(keyLayout, kernelPath);
    context_->SetTilingKey(tilingKey);
    OP_LOGD(context_->GetNodeName(), "arch31 tilingKey=%llu path=%u (S1=%u D=%u S2=%u)",
            static_cast<unsigned long long>(tilingKey), kernelPath, S1, D, S2);

    // 6. 计算workspace 大小
    uint64_t workspaceSize = 0;
    if (CalcWorkspaceSize(workspaceSize, mBase, nBase, dInner, isHp) != ge::GRAPH_SUCCESS) {
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "CalcWorkspaceSize failed");
        return ge::GRAPH_FAILED;
    }
    size_t* workSpaces = context_->GetWorkspaceSizes(1);
    if (workSpaces != nullptr) {
        workSpaces[0] = static_cast<size_t>(workspaceSize);
        OP_LOGD(context_->GetNodeName(), "[arch31][ws] %llu bytes", static_cast<unsigned long long>(workspaceSize));
    } else {
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }

    // 7. 写入 TilingData（复用既有 FusedInferAttentionScoreTilingData 子集）
    auto* tilingDataPtr = &tilingData_;
    tilingDataPtr->baseParams.set_bSize(B);
    tilingDataPtr->baseParams.set_n2Size(KvH);
    tilingDataPtr->baseParams.set_gSize(group);
    tilingDataPtr->baseParams.set_s1Size(S1);
    tilingDataPtr->baseParams.set_s2Size(S2);
    tilingDataPtr->baseParams.set_headDim(D);
    tilingDataPtr->baseParams.set_headDimRope(D);
    tilingDataPtr->baseParams.set_actualSeqS1Dims(0);
    tilingDataPtr->baseParams.set_actualSeqS2Dims(0);
    tilingDataPtr->baseParams.set_accumQSeqFlag(0);
    tilingDataPtr->baseParams.set_accumKVSeqFlag(0);
    tilingDataPtr->baseParams.set_scaleValue(scaleValue);
    tilingDataPtr->baseParams.set_usedCoreNum(1);
    tilingDataPtr->baseParams.set_outputLayout(layoutCode);
    tilingDataPtr->baseParams.set_batchContinuous(1);
    tilingDataPtr->baseParams.set_softmaxLseFlag(static_cast<uint32_t>(softmaxLseFlag));
    tilingDataPtr->baseParams.set_needInit(bwBench_ ? bwBenchRepeat_ : 0);
    tilingDataPtr->baseParams.set_slidingFlag(0);
    tilingDataPtr->baseParams.set_l2CacheOffFlag(1);
    tilingDataPtr->baseParams.set_isLegacyIfa(0);
    tilingDataPtr->baseParams.set_isEmptyBatchOverHalf(false);
    tilingDataPtr->pageAttenParams.set_blockSize(0);
    tilingDataPtr->pageAttenParams.set_maxBlockNumPerBatch(0);
    tilingDataPtr->maskParams.set_attenMaskFlag(attenMaskTensorFlag ? 1U : 0U);
    uint32_t attenMaskBatchStride = 0;
    uint32_t attenMaskStride = 0;
    if (attenMaskTensorFlag && attenMaskShapeOpt != nullptr) {
        auto maskShape = attenMaskShapeOpt->GetStorageShape();
        bool batched = B > 1 && maskShape.GetDim(0) == static_cast<int64_t>(B);
        attenMaskBatchStride = batched ? (S1 * S2) : 0;
        attenMaskStride = S2;
    }
    tilingDataPtr->maskParams.set_attenMaskBatchStride(attenMaskBatchStride);
    tilingDataPtr->maskParams.set_attenMaskStride(attenMaskStride);
    tilingDataPtr->maskParams.set_isRowInvalid(0);
    tilingDataPtr->maskParams.set_isExistRowInvalid(0);
    tilingDataPtr->maskParams.set_sparseMode(0);

    uint32_t nTileVOut = nTileV;
    uint32_t kTileVOut = kTileV;
    uint32_t kTileQKOut = kTileQK;
    uint32_t mBaseDealOut = mBaseDeal;
    uint32_t nBaseOut = nBase;
    if (isHp) {
        nTileVOut = dTile;
        kTileVOut = dTile;
        kTileQKOut = dTile;
        if (kTileQKOut < ARCH31_CUBE_K) {
            kTileQKOut = ARCH31_CUBE_K;
        }
        uint64_t l0aSizeB = 0;
        uint64_t l0bSizeB = 0;
        uint64_t l0cSizeB = 0;
        uint64_t ubSizeB = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0aSizeB);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSizeB);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSizeB);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizeB);
        OP_CHECK_IF(l0aSizeB == 0 || l0bSizeB == 0 || l0cSizeB == 0 || ubSizeB == 0,
                    OPS_REPORT_VECTOR_INNER_ERR(
                        context_->GetNodeName(),
                        "Hp: GetCoreMemSize returned 0 (l0a=%llu l0b=%llu l0c=%llu ub=%llu); "
                        "platform ini missing, refusing to derive tiling",
                        static_cast<unsigned long long>(l0aSizeB), static_cast<unsigned long long>(l0bSizeB),
                        static_cast<unsigned long long>(l0cSizeB), static_cast<unsigned long long>(ubSizeB)),
                    return ge::GRAPH_FAILED);
        // L0B 双 slot（K + V），每 slot 为 Bc*D*2
        uint32_t nDealMaxB =
            static_cast<uint32_t>(l0bSizeB / (2ULL * static_cast<uint64_t>(dTile) * ARCH31_FP16_BYTES));
        nDealMaxB = (nDealMaxB / ARCH31_CUBE_M) * ARCH31_CUBE_M;
        if (nDealMaxB > ARCH31_N_BASE_UB) {
            nDealMaxB = ARCH31_N_BASE_UB;
        }
        if (nDealMaxB < ARCH31_CUBE_M) {
            nDealMaxB = ARCH31_CUBE_M;
        }
        OP_LOGD(context_->GetNodeName(), "[arch31][hp] Bc: L0B=%llu dTile=%u -> Bc=%u",
                static_cast<unsigned long long>(l0bSizeB), dTile, nDealMaxB);
        nBaseOut = nDealMaxB;
        kTileVOut = nDealMaxB;

        // L0C 分两份：Mm1(S, nDeal) + Mm2(O_tile, D)，按每行 (nDeal + D) 个 fp16 估算
        uint32_t mDealL0C =
            static_cast<uint32_t>(l0cSizeB / ((static_cast<uint64_t>(dTile) + nDealMaxB) * ARCH31_FP16_BYTES));
        mDealL0C = (mDealL0C / ARCH31_CUBE_M) * ARCH31_CUBE_M;
        uint32_t mDealUB = Arch31UbMUpper(ubSizeB, D, nDealMaxB, true, attenMaskTensorFlag, attenMaskIsFp16, hpPrefill);
        // L0A 双 slot（Q + P），每 slot 为 Br*max(D,Bc)*2
        uint32_t mDealL0A = static_cast<uint32_t>(
            l0aSizeB / (2ULL * static_cast<uint64_t>(std::max<uint32_t>(dTile, nDealMaxB)) * ARCH31_FP16_BYTES));
        mDealL0A = (mDealL0A / ARCH31_CUBE_M) * ARCH31_CUBE_M;
        uint32_t mDealB = std::min(std::min(mDealL0C, mDealUB), mDealL0A);
        if (mDealB < ARCH31_CUBE_M) {
            mDealB = ARCH31_CUBE_M;
        }
        uint32_t mNeedB = (S1 < mBaseDeal) ? S1 : mBaseDeal;
        mNeedB = ((mNeedB + ARCH31_CUBE_M - 1) / ARCH31_CUBE_M) * ARCH31_CUBE_M;
        if (mDealB > mNeedB) {
            mDealB = mNeedB;
        }
        OP_LOGD(context_->GetNodeName(), "[arch31][hp] Br cand: L0C=%u UB=%u L0A=%u needB=%u -> Br=%u", mDealL0C,
                mDealUB, mDealL0A, mNeedB, mDealB);

        // L1 容量校验：按实际 buffer 分配公式回退 Bc / Br，避免片外搬运越界。
        uint64_t l1SizeB = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1SizeB);
        OP_CHECK_IF(l1SizeB == 0,
                    OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),
                                                "Hp: GetCoreMemSize(L1) returned 0; platform ini missing"),
                    return ge::GRAPH_FAILED);
        auto deriveMDeal = [&](uint32_t bc) -> uint32_t {
            uint32_t mLC = static_cast<uint32_t>(l0cSizeB / ((static_cast<uint64_t>(dTile) + bc) * ARCH31_FP16_BYTES));
            mLC = (mLC / ARCH31_CUBE_M) * ARCH31_CUBE_M;
            uint32_t mUB = Arch31UbMUpper(ubSizeB, D, bc, true, attenMaskTensorFlag, attenMaskIsFp16, hpPrefill);
            uint32_t mLA = static_cast<uint32_t>(
                l0aSizeB / (2ULL * static_cast<uint64_t>(std::max<uint32_t>(dTile, bc)) * ARCH31_FP16_BYTES));
            mLA = (mLA / ARCH31_CUBE_M) * ARCH31_CUBE_M;
            uint32_t m = std::min(std::min(mLC, mUB), mLA);
            if (m < ARCH31_CUBE_M) {
                m = ARCH31_CUBE_M;
            }
            if (m > mNeedB) {
                m = mNeedB;
            }
            return m;
        };
        uint64_t l1Need = Arch31HpL1Bytes(mDealB, nDealMaxB, dTile, 2U);
        while (l1Need > l1SizeB && nDealMaxB > ARCH31_CUBE_M) {
            nDealMaxB -= ARCH31_CUBE_M;
            mDealB = deriveMDeal(nDealMaxB);
            l1Need = Arch31HpL1Bytes(mDealB, nDealMaxB, dTile, 2U);
        }
        while (l1Need > l1SizeB && mDealB > ARCH31_CUBE_M) {
            mDealB -= ARCH31_CUBE_M;
            l1Need = Arch31HpL1Bytes(mDealB, nDealMaxB, dTile, 2U);
        }
        OP_CHECK_IF(
            l1Need > l1SizeB,
            OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "HP: L1 overflow br=%u bc=%u D=%u need=%llu > l1=%llu",
                                        mDealB, nDealMaxB, dTile, static_cast<unsigned long long>(l1Need),
                                        static_cast<unsigned long long>(l1SizeB)),
            return ge::GRAPH_FAILED);
        nBaseOut = nDealMaxB;
        kTileVOut = nDealMaxB;
        mBaseDealOut = mDealB;
        mBase = mDealB;
        nBase = nDealMaxB;

        OP_CHECK_IF(
            2ULL * static_cast<uint64_t>(nDealMaxB) * dTile * ARCH31_FP16_BYTES > l0bSizeB,
            OPS_REPORT_VECTOR_INNER_ERR(
                context_->GetNodeName(), "HP: L0B overflow(2 slot) nDeal=%u D=%u need=%llu > l0b=%llu", nDealMaxB,
                dTile,
                static_cast<unsigned long long>(2ULL * static_cast<uint64_t>(nDealMaxB) * dTile * ARCH31_FP16_BYTES),
                static_cast<unsigned long long>(l0bSizeB)),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            2ULL * static_cast<uint64_t>(mDealB) * std::max<uint32_t>(dTile, nDealMaxB) * ARCH31_FP16_BYTES > l0aSizeB,
            OPS_REPORT_VECTOR_INNER_ERR(
                context_->GetNodeName(), "HP: L0A overflow(2 slot) mDeal=%u D=%u nDeal=%u need=%llu > l0a=%llu", mDealB,
                dTile, nDealMaxB,
                static_cast<unsigned long long>(2ULL * static_cast<uint64_t>(mDealB) *
                                                std::max<uint32_t>(dTile, nDealMaxB) * ARCH31_FP16_BYTES),
                static_cast<unsigned long long>(l0aSizeB)),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(static_cast<uint64_t>(mDealB) * (nDealMaxB + dTile) * ARCH31_FP16_BYTES > l0cSizeB,
                    OPS_REPORT_VECTOR_INNER_ERR(
                        context_->GetNodeName(), "HP: L0C overflow(S+O) mDeal=%u nDeal=%u D=%u need=%llu > l0c=%llu",
                        mDealB, nDealMaxB, dTile,
                        static_cast<unsigned long long>(static_cast<uint64_t>(mDealB) * (nDealMaxB + dTile) *
                                                        ARCH31_FP16_BYTES),
                        static_cast<unsigned long long>(l0cSizeB)),
                    return ge::GRAPH_FAILED);
        OP_LOGD(context_->GetNodeName(), "[arch31][hp] L1: need=%llu cap=%llu qSlots=2",
                static_cast<unsigned long long>(l1Need), static_cast<unsigned long long>(l1SizeB));
        OP_LOGD(context_->GetNodeName(),
                "[arch31][hp][final] path=%u prefill=%d D=%u Br=%u Bc=%u kQK=%u kV=%u "
                "L0A=%llu L0B=%llu L0C=%llu UB=%llu",
                hpCode, static_cast<int32_t>(hpPrefill), dTile, mBaseDealOut, nBaseOut, kTileQKOut, kTileVOut,
                static_cast<unsigned long long>(l0aSizeB), static_cast<unsigned long long>(l0bSizeB),
                static_cast<unsigned long long>(l0cSizeB), static_cast<unsigned long long>(ubSizeB));
    } else {
        OP_LOGD(context_->GetNodeName(),
                "[arch31][legacy][final] D=%u needSplitD=%d dTile=%u Br=%u Bc=%u kQK=%u nTileV=%u kTileV=%u", D,
                static_cast<int32_t>(needSplitD), dTile, mBaseDealOut, nBaseOut, kTileQKOut, nTileVOut, kTileVOut);
    }
    tilingDataPtr->innerSplitParams.set_mBaseSize(mBase);
    tilingDataPtr->innerSplitParams.set_s2BaseSize(nBaseOut);
    tilingDataPtr->innerSplitParams.set_dTile(dTile);
    tilingDataPtr->innerSplitParams.set_kTileQK(kTileQKOut);
    tilingDataPtr->innerSplitParams.set_nTileV(nTileVOut);
    tilingDataPtr->innerSplitParams.set_mBaseDeal(mBaseDealOut);
    tilingDataPtr->innerSplitParams.set_needSplitD(needSplitD ? 1 : 0);
    tilingDataPtr->innerSplitParams.set_kTileV(kTileVOut);

    // arch31 全路径（HP prefill/decode、legacy）的 S/P/PV 均在 L1/UB，GM 中间 workspace 恒为 0。
    uint64_t mm1ResSize = 0;
    uint64_t mm2ResSize = 0;
    tilingDataPtr->workspaceParams.set_mm1ResSize(static_cast<uint32_t>(mm1ResSize));
    tilingDataPtr->workspaceParams.set_mm2ResSize(static_cast<uint32_t>(mm2ResSize));
    tilingDataPtr->workspaceParams.set_fdAccumOutSize(0);
    tilingDataPtr->workspaceParams.set_fdLogSumExpSize(0);

    uint32_t* outerBN2EndPtr = tilingDataPtr->outerSplitParams.get_bN2End();
    uint32_t* outerGS1EndPtr = tilingDataPtr->outerSplitParams.get_gS1End();
    uint32_t* outerS2EndPtr = tilingDataPtr->outerSplitParams.get_s2End();
    for (uint32_t i = 0; i < FIA_MAX_AIC_CORE_NUM; i++) {
        outerBN2EndPtr[i] = 0;
        outerGS1EndPtr[i] = 0;
        outerS2EndPtr[i] = 0;
    }

    tilingDataPtr->fdParams.set_numOfFdHead(0);
    // GQA head-pack 仅在 decode（S1==1、D 不切）启用；prefill 始终按 head 展开。
    tilingDataPtr->fdParams.set_reserved(bwBench_ ? FIA_ARCH31_BW_BENCH_MAGIC : hpCode);
    tilingDataPtr->fdParams.set_gS1BaseSizeOfFd(0);
    tilingDataPtr->fdParams.set_usedVecNumOfFd(0);
    uint32_t* fdBN2IdxOfFdHead = tilingDataPtr->fdParams.get_bN2IdxOfFdHead();
    uint32_t* fdGS1IdxOfFdHead = tilingDataPtr->fdParams.get_gS1IdxOfFdHead();
    uint32_t* fdS2SplitNumOfFdHead = tilingDataPtr->fdParams.get_s2SplitNumOfFdHead();
    uint32_t* fdS2SplitStartIdxOfCore = tilingDataPtr->fdParams.get_s2SplitStartIdxOfCore();
    uint32_t* fdGS1SplitNumOfFdHead = tilingDataPtr->fdParams.get_gS1SplitNumOfFdHead();
    uint32_t* fdGS1LastPartSizeOfFdHead = tilingDataPtr->fdParams.get_gS1LastPartSizeOfFdHead();
    uint32_t* fdGS1IdxEndOfFdHead = tilingDataPtr->fdParams.get_gS1IdxEndOfFdHead();
    uint32_t* fdGS1IdxEndOfFdHeadSplit = tilingDataPtr->fdParams.get_gS1IdxEndOfFdHeadSplit();
    for (uint32_t i = 0; i < FIA_MAX_AIC_CORE_NUM; i++) {
        fdBN2IdxOfFdHead[i] = 0;
        fdGS1IdxOfFdHead[i] = 0;
        fdS2SplitNumOfFdHead[i] = 0;
        fdS2SplitStartIdxOfCore[i] = 0;
        fdGS1SplitNumOfFdHead[i] = 0;
        fdGS1LastPartSizeOfFdHead[i] = 0;
    }
    for (uint32_t i = 0; i < FIA_MAX_AIC_CORE_NUM * 2; i++) {
        fdGS1IdxEndOfFdHead[i] = 0;
        fdGS1IdxEndOfFdHeadSplit[i] = 0;
    }
    tilingDataPtr->prefixParams.set_prefixMaxLen(0);
    tilingDataPtr->prefixParams.set_prefixLen(0);
    tilingDataPtr->prefixParams.set_prefixFlag(false);
    tilingDataPtr->pseParams.set_pseShiftFlag(0);
    tilingDataPtr->pseParams.set_pseShiftByBatch(0);
    tilingDataPtr->pseParams.set_pseShiftS1(0);
    tilingDataPtr->pseParams.set_pseShiftS2(0);
    tilingDataPtr->leftPaddingParams.set_qPaddingFlag(0);
    tilingDataPtr->leftPaddingParams.set_kvPaddingFlag(0);
    tilingDataPtr->postquantParams.set_isPerChnOut(0);
    tilingDataPtr->postquantParams.set_isOutQuantTypeBf16(0);
    tilingDataPtr->kvStrideParams.set_keyBnStride(0);
    tilingDataPtr->kvStrideParams.set_valueBnStride(0);
    tilingDataPtr->kvStrideParams.set_keyRopeBnStride(0);

    // 8. 成员对象序列化回写 context
    auto rawTilingData = context_->GetRawTilingData();
    OP_CHECK_IF(rawTilingData == nullptr,
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "RawTilingData got from GE context is nullptr."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        rawTilingData->GetCapacity() < tilingData_.GetDataSize(),
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "RawTilingData capacity %zu < tiling data size %zu",
                                    static_cast<size_t>(rawTilingData->GetCapacity()), tilingData_.GetDataSize()),
        return ge::GRAPH_FAILED);
    tilingData_.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData_.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FiaTilingNonQuantArch31::CalcTilingParams(uint32_t& mBase, uint32_t& nBase, uint32_t& dInner,
                                                          bool& needSplitD, uint32_t& dTile, uint32_t& kTileQK,
                                                          uint32_t& nTileV, uint32_t& mBaseDeal, uint32_t& kTileV,
                                                          bool hasMask, bool maskIsFp16)
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    uint64_t l0bSize = 0;
    uint64_t l0cSize = 0;
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0,
                OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),
                                            "CalcTilingParams: GetCoreMemSize(UB) returned 0; platform ini missing"),
                return ge::GRAPH_FAILED);

    auto queryShape = context_->GetInputShape(0)->GetStorageShape();
    auto keyShape = context_->GetInputShape(1)->GetStorageShape();
    auto valueShape = context_->GetInputShape(2)->GetStorageShape();
    std::string layoutStr2 = "BNSD";
    uint32_t headsAttr2 = 0;
    uint32_t kvHeadsAttr2 = 0;
    auto attrs2 = context_->GetAttrs();
    if (attrs2 != nullptr) {
        auto layoutPtr = attrs2->GetStr(ATTR_INPUT_LAYOUT_INDEX);
        if (layoutPtr != nullptr) {
            layoutStr2 = std::string(layoutPtr);
        }
        auto headsPtr = attrs2->GetAttrPointer<int32_t>(ATTR_N_INDEX);
        if (headsPtr != nullptr) {
            headsAttr2 = static_cast<uint32_t>(*headsPtr);
        }
        auto kvHeadsPtr = attrs2->GetAttrPointer<int32_t>(ATTR_NUM_KV_HEADS_INDEX);
        if (kvHeadsPtr != nullptr) {
            kvHeadsAttr2 = static_cast<uint32_t>(*kvHeadsPtr);
        }
    }
    Arch31Dims dims2;
    if (!ParseLayoutDimsArch31(queryShape, keyShape, valueShape, layoutStr2, headsAttr2, kvHeadsAttr2, dims2)) {
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "CalcTilingParams: layout=%s shape parse failed",
                                    layoutStr2.c_str());
        return ge::GRAPH_FAILED;
    }
    uint32_t D = dims2.dQ;
    if (D == 0) {
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "D is 0");
        return ge::GRAPH_FAILED;
    }
    // L0C 为 fp16（2B/元素）单区域，不做 pingpong：每行 dTile 个元素。
    uint64_t l0cPerRowUnsplit = static_cast<uint64_t>(D) * ARCH31_FP16_BYTES;
    uint32_t mUnsplitL0CSafe = static_cast<uint32_t>(l0cSize / l0cPerRowUnsplit);
    if (mUnsplitL0CSafe == 0) {
        mUnsplitL0CSafe = 1;
    }

    uint32_t dTileHalf = D / 2;
    uint32_t mSplitL0CSafe = 0;
    if (dTileHalf > 0) {
        uint64_t l0cPerRowSplit = static_cast<uint64_t>(dTileHalf) * ARCH31_FP16_BYTES;
        mSplitL0CSafe = static_cast<uint32_t>(l0cSize / l0cPerRowSplit);
        if (mSplitL0CSafe == 0) {
            mSplitL0CSafe = 1;
        }
    }

    uint32_t nDealMaxUnsplit = static_cast<uint32_t>(l0bSize / (static_cast<uint64_t>(D) * ARCH31_FP16_BYTES));
    uint32_t nDealMaxSplit = 0;
    if (dTileHalf > 0) {
        nDealMaxSplit = static_cast<uint32_t>(l0bSize / (static_cast<uint64_t>(dTileHalf) * ARCH31_FP16_BYTES * 2)) * 2;
    }

    auto ubMUpper = [&](uint32_t nDealMax) -> uint32_t {
        return Arch31UbMUpper(ubSize, D, nDealMax, false, hasMask, maskIsFp16, false);
    };
    uint32_t mUBcapUnsplit = ubMUpper(nDealMaxUnsplit);
    uint32_t mUBcapSplit = ubMUpper(nDealMaxSplit);
    if (mUBcapUnsplit == 0) {
        mUBcapUnsplit = 1;
    }
    if (mUBcapSplit == 0) {
        mUBcapSplit = 1;
    }

    uint32_t mBaseUnsplit = std::min(mUnsplitL0CSafe, mUBcapUnsplit);
    uint32_t mBaseSplit = std::min(mSplitL0CSafe, mUBcapSplit);

    needSplitD = (D >= 512) && (mBaseSplit > mBaseUnsplit);

    mBaseDeal = needSplitD ? mBaseSplit : mBaseUnsplit;
    dTile = needSplitD ? dTileHalf : D;
    kTileQK = dTile / 2;
    if (kTileQK < ARCH31_CUBE_K) {
        kTileQK = ARCH31_CUBE_K;
    }
    nTileV = dTile;
    uint32_t nDealMax = needSplitD ? nDealMaxSplit : nDealMaxUnsplit;
    if (nTileV == 0) {
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "nTileV is 0, cannot derive kTileV");
        return ge::GRAPH_FAILED;
    }
    uint64_t kTileVRaw = l0bSize / (static_cast<uint64_t>(nTileV) * ARCH31_FP16_BYTES * 2);
    kTileV = static_cast<uint32_t>(kTileVRaw / ARCH31_CUBE_K) * ARCH31_CUBE_K;
    if (kTileV == 0) {
        kTileV = ARCH31_CUBE_K;
    }

    uint32_t cubeN = (ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_3003) ? 16U : 8U;
    nDealMax = (nDealMax / cubeN) * cubeN;
    if (nDealMax == 0) {
        nDealMax = cubeN;
    }
    if (nDealMax > ARCH31_N_BASE_UB) {
        nDealMax = ARCH31_N_BASE_UB;
    }
    nBase = nDealMax;
    mBase = mBaseDeal;
    dInner = D;

    OP_LOGD(context_->GetNodeName(),
            "[arch31][calc] D=%u L0B=%llu L0C=%llu -> needSplitD=%d dTile=%u Br0=%u Bc0=%u kQK=%u nTileV=%u kTileV=%u",
            D, static_cast<unsigned long long>(l0bSize), static_cast<unsigned long long>(l0cSize),
            static_cast<int32_t>(needSplitD), dTile, mBaseDeal, nBase, kTileQK, nTileV, kTileV);
    return ge::GRAPH_SUCCESS;
}

uint64_t FiaTilingNonQuantArch31::CalcTilingKey(uint32_t layout, uint32_t path) const
{
    // 编码定义见 op_kernel/arch31/fia_tiling_key_arch31.h，host/kernel 共用同一套规则。
    // 是否有 tensor mask / headDim 等运行期信息不进 key，统一写入 tilingData。
    return FiaArch31Key(layout, path, ARCH31_DTIER_DYNAMIC);
}

ge::graphStatus FiaTilingNonQuantArch31::CalcWorkspaceSize(uint64_t& workspaceSize, uint32_t mBase, uint32_t nBase,
                                                           uint32_t dInner, bool isHp)
{
    (void)mBase;
    (void)nBase;
    (void)dInner;
    (void)isHp;
    // arch31 各路径的 S/P/PV 均在 L1/UB，GM workspace 恒为 0（legacy 已由 GM 中间缓存改为 L0C->UB）。
    workspaceSize = 0;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
