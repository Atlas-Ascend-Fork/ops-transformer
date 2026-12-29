/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file moe_finalize_routing_v2_tiling_arch35.cpp
 * \brief
 */
#include "op_host/tiling_util.h"
#include "moe_finalize_routing_v2_tiling.h"
#include <limits>
#include "../op_kernel/arch35/moe_finalize_routing_v2_tiling_struct.h"
#include "common/include/op_host/op_const_def_transformer.h"

namespace optiling {
static constexpr int64_t TWO = 2;
static constexpr int64_t EXPANDED_X_IDX = 0;
static constexpr int64_t EXPANDED_ROW_IDX_IDX = 1;
static constexpr int64_t X1_IDX = 2;
static constexpr int64_t X2_IDX = 3;
static constexpr int64_t BIAS_IDX = 4;
static constexpr int64_t SCALES_IDX = 5;
static constexpr int64_t EXPERTIDX_IDX = 6;
static constexpr int64_t X_IDX = 7;
static constexpr int64_t CONST_EXPERT_ALPHA1_IDX = 8;
static constexpr int64_t CONST_EXPERT_ALPHA2_IDX = 9;
static constexpr int64_t CONST_EXPERT_V_IDX = 10;
static constexpr size_t EXPANDED_X_SCALE_IDX = 11;
static constexpr int64_t BIAS_DIM_NUM = 2;
static constexpr int64_t SCALES_DIM_NUM = 2;
static constexpr int64_t DROPLESS_EXPANDED_X_DIM_NUM = 2;
static constexpr int64_t DROPPAD_EXPANDED_X_DIM_NUM = 3;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t DROP_LESS_COL = 0;
static constexpr int64_t DROP_PAD_COL = 1;
static constexpr int64_t DROP_LESS_ROW = 2;
static constexpr int64_t DROP_PAD_ROW = 3;
static constexpr int64_t INPUT_BUFFER_NUM = 8;        // expaned_x bias x1 x2 x alpha1 alpha2 v
static constexpr int64_t CONST_EXPERT_BUFFER_NUM = 3; // alpha1 alpha2 v
static constexpr int64_t CONST_EXPERT_ATTR_LIST_SIZE = 2;
static constexpr int64_t OUTPUT_BUFFER_NUM = 1; // y
static constexpr uint64_t FULL_LOAD_H_BASE_TILING_KEY = 10000;
static constexpr uint64_t SPLIT_H_BASE_TILING_KEY = 20000;
static constexpr uint64_t FULL_LOAD_ROW_K_H_BASE_TILING_KEY = 30000;
static constexpr uint64_t FULL_LOAD_K_H_BASE_TILING_KEY = 40000;
static constexpr uint64_t DROPLESS_COL_TILING_LEY = 0;
static constexpr uint64_t DROPPAD_COL_TILING_KEY = 10;
static constexpr uint64_t DROPLESS_ROW_TILING_LEY = 20;
static constexpr uint64_t DROPPAD_ROW_TILING_KEY = 30;
static constexpr uint64_t FLOAT16_TILING_KEY = 1;
static constexpr uint64_t BFLOAT16_TILING_KEY = 2;
static constexpr size_t WORKSPACE_RESERVED = 0;
static constexpr size_t SIZEOF_B16 = 2;
static constexpr uint64_t NUM_FP4_IN_BYTE = 2;
static constexpr uint64_t HIF4_BLOCK_SIZE = 64;

static constexpr uint64_t MX4_K_BATCH_BASE_TILING_KEY = 130000;
static constexpr uint64_t MX4_SPLIT_H_BASE_TILING_KEY = 140000;
static constexpr uint64_t MX4_FULL_LOAD_K_H_BASE_TILING_KEY = 150000;
static constexpr uint64_t MX4_FULL_LOAD_ROW_K_H_BASE_TILING_KEY = 160000;

// MXFP8（E4M3FN/E5M2 + E8M0 per-32 block scale）反量化
static constexpr uint64_t MX8_FULL_LOAD_H_BASE_TILING_KEY = 90000;
static constexpr uint64_t MX8_FULL_LOAD_SPLIT_H_BASE_TILING_KEY = 100000;
static constexpr uint64_t MX8_FULL_LOAD_K_H_BASE_TILING_KEY = 110000;
static constexpr uint64_t MX8_FULL_LOAD_ROW_K_H_BASE_TILING_KEY = 120000;
static constexpr int64_t MX8_SCALE_BLOCK_SIZE = 32;
static constexpr int64_t MX8_SCALE_ALIGN = 2;
static constexpr int64_t MX8_SCALE_INDEX_ALIGN = 8;
static constexpr int64_t MX8_SCRATCH_FP32_ROWS = 3;
static constexpr int64_t MX8_X_BYTES_PER_ELEM = 1; // expandedX 为 FP8，每元素 1 字节

static inline int64_t GetMx8ScaleStride(int64_t h)
{
    // 每行scale块数= CeilDiv(h,32)，尾块占1个scale，对齐到2避免跨bank
    return Ops::Base::CeilAlign<int64_t>((h + MX8_SCALE_BLOCK_SIZE - 1) / MX8_SCALE_BLOCK_SIZE, MX8_SCALE_ALIGN);
}

static inline int64_t GetMx8ScaleNumAligned(int64_t h)
{
    return Ops::Base::CeilAlign<int64_t>(GetMx8ScaleStride(h), MX8_SCALE_INDEX_ALIGN);
}

// UB scratch: values(h) + biasValues(h) + scaleExpanded(h) + scaleF32(mAligned) + scaleIndex(h)
static inline int64_t GetMx8ScratchBytes(int64_t h)
{
    int64_t mAligned = GetMx8ScaleNumAligned(h);
    return (MX8_SCRATCH_FP32_ROWS * h + mAligned) * static_cast<int64_t>(sizeof(float)) +
           h * static_cast<int64_t>(sizeof(uint32_t));
}

static constexpr uint64_t DROP_PAD_MODE_KEY_BASE = 10;
static constexpr int64_t MX4_GROUP_SIZE = 32;
static constexpr int64_t MX4_BLOCK_SIZE = 64;
static constexpr int64_t MX4_SCALE_PAIR_SIZE = 2;
static constexpr int64_t MX4_FP32_BUFFER_NUM = 2; // accumulator and decoded values
static constexpr int64_t MX4_BF16_BUFFER_NUM = 2; // auxiliary input and output
static constexpr int64_t MX4_UB_BYTES_PER_COLUMN = 16;

static constexpr uint64_t HIF4_FULL_LOAD_K_H_BASE_TILING_KEY = 50000;
static constexpr uint64_t HIF4_FULL_LOAD_H_BASE_TILING_KEY = 60000;
static constexpr uint64_t HIF4_FULL_LOAD_SPLIT_H_BASE_TILING_KEY = 70000;
static constexpr uint64_t HIF4_FULL_LOAD_ROW_K_H_BASE_TILING_KEY = 80000;

const static int64_t ATTR_DROP_PAD_MODE_IDX = 0LL;
const static int64_t ATTR_ZERO_EXPERT_RANGE_IDX = 1LL;
const static int64_t ATTR_COPY_EXPERT_RANGE_IDX = 2LL;
const static int64_t ATTR_CONSTANT_EXPERT_RANGE_IDX = 3LL;
const static int64_t ATTR_K_IDX = 4LL;

const static int64_t BATCH_COPY_EXPERT_NUM = 4;

class MoeFinalizeRoutingV2Regbase : public MoeFinalizeRoutingTilingV2 {
public:
    explicit MoeFinalizeRoutingV2Regbase(gert::TilingContext* context)
        : MoeFinalizeRoutingTilingV2(context)
    {}
    ~MoeFinalizeRoutingV2Regbase() override = default;

    void Reset(gert::TilingContext* context) override
    {
        MoeFinalizeRoutingTilingV2::Reset(context);
    }

protected:
    ge::graphStatus DoGetPlatformInfo() override;
    ge::graphStatus DoGetShapeAttrsInfo() override;
    ge::graphStatus CalcOpTiling() override;
    ge::graphStatus CalcTilingKey() override;
    ge::graphStatus GetWorkspaceSize() override;
    void DoPostTiling() override;
    void PrintTilingData() override;
    bool IsCapable() override;

    bool IsRowKHFullLoad();
    bool IsKHFullLoad();
    bool IsHFullLoad();
    bool IsHif4RowKHFullLoad();
    bool IsHif4KHFullLoad();
    bool IsHif4HFullLoad();
    bool IsMx8RowKHFullLoad();
    bool IsMx8KHFullLoad();
    bool IsMx8HFullLoad();
    ge::graphStatus CheckOptionalInputDtype(int64_t idx, const char* name, ge::DataType expectedDtype);
    ge::graphStatus CheckOptionalInputShape(int64_t idx, const char* name, const gert::Shape& expected,
                                            const char* reason);
    ge::graphStatus CheckShapeAndDtypeIsValid();
    ge::graphStatus CheckPartShapeAndDtypeIsValid();
    ge::graphStatus CheckScalesDtypeIsValid();
    ge::graphStatus CheckConstExpertPartShapeAndDtypeIsValid(int64_t idx);
    ge::graphStatus DoGetZeroShapeAttrsInfo(int64_t idx, int64_t& start, int64_t& end);
    ge::graphStatus GetDropPadModeAndExpertRangeAttrs();
    ge::graphStatus GetRequiredInputInfo();
    ge::graphStatus GetOptionalInputFlags();
    ge::graphStatus FinalCheckShapeAndDtypeIsValid();
    ge::graphStatus GetRow(const gert::StorageShape* expandedRowIdxShape);
    ge::graphStatus CheckBiasShape(const gert::StorageShape* biasShape);
    ge::graphStatus GetECH(const gert::StorageShape* expandedXShape);
    ge::graphStatus GetK(const gert::StorageShape* dequantScaleShape, const gert::StorageShape* routingScalesShape);
    int64_t RowsHSize(int64_t rowFactor, bool scalesInUb);
    int64_t RowsHSizeForKHFullLoad(int64_t rowFactor, bool scalesInUb);
    int64_t CalcRowFactor(int64_t ubSizeRemained, bool scalesInUb);
    int64_t CalcRowFactorForKHFullLoad(int64_t ubSizeRemained, bool scalesInUb);
    void SetFullLoadTilingData(int64_t rowOfFormerBlock, int64_t rowOfTailBlock, int64_t rowFactor);
    ge::graphStatus DoOpTilingRowKHFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock);
    ge::graphStatus DoOpTilingKHFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock);
    ge::graphStatus DoOpTilingHFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock);
    ge::graphStatus DoOpTilingSplitH(int64_t rowOfFormerBlock, int64_t rowOfTailBlock);
    ge::graphStatus CheckRange(int64_t start, int64_t end, const char* rangeName);
    ge::graphStatus CheckRangeOverlap(int64_t start1, int64_t end1, int64_t start2, int64_t end2, const char* name1,
                                      const char* name2);
    ge::graphStatus CheckExpertRangeValidity();

    // 量化输入（MXFP4 / MXFP8 / HIFLOAT4）：反量化 scale 经 expanded_x_scale 传入
    bool IsQuantizedDequant() const
    {
        return isMx4Dequant_ || isMx8Dequant_ || isHif4Dequant_;
    }
    // 量化输入的公共校验：不支持 zero / copy / constant 专家，特殊专家的输入须未传入
    ge::graphStatus CheckQuantizedSupport();
    // HIFLOAT4 路由权重（BF16）的 UB 占用：slots 个槽位，对齐到 blockSize
    int64_t GetHif4RouteWeightBytes(int64_t slots) const;
    // HIFLOAT4 路由元信息（物理行号、专家号、路由权重）的 UB 占用：kernel 按固定容量申请，不在运行时变化
    int64_t GetHif4RouteMetaBytes() const;
    ge::graphStatus DoOpTilingHif4KHFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock);
    ge::graphStatus DoOpTilingHif4HFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock);
    ge::graphStatus DoOpTilingHif4SplitH(int64_t rowOfFormerBlock, int64_t rowOfTailBlock);
    ge::graphStatus DoOpTilingHif4RowKHFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock);

    // MXFP8 反量化
    ge::graphStatus DoOpTilingMx8KHFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock);
    ge::graphStatus DoOpTilingMx8HFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock);
    ge::graphStatus DoOpTilingMx8SplitH(int64_t rowOfFormerBlock, int64_t rowOfTailBlock);
    ge::graphStatus DoOpTilingMx8RowKHFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock);
    // expandedX 可 gather 的物理行数：drop/pad 3D 为 E*C，其余为 dim0；数据与 scale 搬运、
    // activeNum 及 scale shape 校验统一使用该值，避免 R < NUM_ROWS*K 时读过输入末尾。
    int64_t GetMx8ActiveNum() const;
    // MXFP8 的 UB 对齐行宽：expandedX 为 1B/元素，按 32 元素块向上补齐（满足 32B 对齐）。
    // 参考 IsHFullLoad 的补齐范式：GM 搬运/写出按真实 H，UB 内路由槽位与 scratch 分段按该宽度步进。
    int64_t GetMx8HAligned() const;
    // 路由权重 UB 槽位缓存字节数（对齐到 blockSize），按策略实际最大槽数分配。
    int64_t GetMx8RouteWeightBytes(int64_t slots) const;

    bool hasX1_{false};
    bool hasX2_{false};
    bool hasScales_{false};
    // 非量化模式下表示路由权重 scales 是否传入；Mx4/Mx8/Hif4 反量化模式下表示反量化 scale 是否存在，见 GetK。
    // Mx4/Mx8/Hif4 下路由权重（SCALES_IDX）是否传入另由 hasRoutingWeights_ 表示，
    // 路由权重在 kernel 中常驻 UB 槽位缓存，参与各策略的 UB 预算。
    bool hasRoutingWeights_{false};
    bool hasBias_{false};
    bool hasX_{false}; // 有x输入，且constantEnd - constantStart >= 0
    bool hasConstantExpert_{false};
    bool rowKHFullLoad_{false};
    bool kHFullLoad_{false};
    bool hFullLoad_{false};
    bool isHif4Dequant_{false};
    bool isMx4Dequant_{false};
    bool isMx8Dequant_{false};
    bool isMx8KHFullLoad_{false};
    bool isMx8HFullLoad_{false};
    bool isMx8RowKHFullLoad_{false};
    uint64_t mx4Key_{0};
    int64_t mx4Rows_{0};
    int64_t mx4BiasRows_{0};
    // expanded_row_idx 的长度，在 GetRow 中解析一次
    int64_t indexCount_{0};
    // 反量化 scale 的物理行数：dropless 2D 为 expanded_x 的 dim0，drop/pad 3D 为 E*C。
    // 带溢出检查地计算一次，MXFP8 与 HIFLOAT4 共用。
    int64_t activeNum_{0};
    // HIFLOAT4 整块常驻 UB 的张量的字节数，按“每行占用 × 物理行数”的顺序计算并检查溢出，只计算一次
    int64_t hif4ExpandedXBytes_{0};
    int64_t hif4ScaleBytes_{0};
    int64_t hif4BiasBytes_{0};
    int64_t Mx4AlignedSize(int64_t size);
    int64_t Mx4CommonUbSize(int64_t hFactor);
    int64_t RowHSizeForMx4(int64_t hFactor);
    ge::graphStatus CalcMx4Factors(int64_t& hFactor, int64_t& kFactor);
    ge::graphStatus TileMx4();
    bool isHif4KHFullLoad_{false};
    bool isHif4HFullLoad_{false};
    bool isHif4RowKHFullLoad_{false};
    uint32_t coreNum_{0};
    uint64_t blockSize_{0};
    uint64_t vlFp32_{0};
    uint64_t scaleDtypeKey{0};

    ge::DataType dtype{ge::DataType::DT_FLOAT};
    int64_t dtypeSize{0};
    int64_t scaleDtypeSize{0};
    int64_t dropPadMode{0};
    int64_t row{0};
    int64_t e{0};
    int64_t c{0};
    int64_t k{0};
    int64_t h{0};
    int64_t hAligned{0};
    int64_t dim0OfExpandedX{0};
    // 新增判断零专家、拷贝专家以及常量专家的范围
    int64_t zeroExpertStart{-1};
    int64_t zeroExpertEnd{-1};
    int64_t copyExpertStart{-1};
    int64_t copyExpertEnd{-1};
    int64_t constantExpertStart{-1};
    int64_t constantExpertEnd{-1};
    int64_t constExpertRangeNum{-1};
    MoeFinalizeRoutingV2RegbaseTilingData* tilingData{nullptr};
};

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoGetPlatformInfo()
{
    auto compileInfoPtr = reinterpret_cast<const MoeFinalizeRoutingCompileInfoV2*>(context_->GetCompileInfo());
    OP_CHECK_IF(compileInfoPtr == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "compile_info", "nullptr",
                                                      "compile info is null"),
                return ge::GRAPH_FAILED);

    blockSize_ = Ops::Base::GetUbBlockSize(context_);
    OP_CHECK_IF(blockSize_ == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "block_size",
                                                      std::to_string(blockSize_).c_str(), "Get blockSize failed."),
                return ge::GRAPH_FAILED);
    vlFp32_ = Ops::Base::GetVRegSize(context_) / sizeof(float);
    OP_CHECK_IF(vlFp32_ == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "VL32", std::to_string(vlFp32_).c_str(),
                                                      "Get VL32 failed."),
                return ge::GRAPH_FAILED);

    coreNum_ = static_cast<uint32_t>(compileInfoPtr->aivNum);
    OP_CHECK_IF(coreNum_ == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "core_num",
                                                      std::to_string(coreNum_).c_str(), "Get core num failed."),
                return ge::GRAPH_FAILED);
    uint64_t ubSize = compileInfoPtr->ubSize;
    OP_CHECK_IF(ubSize == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "ub_size",
                                                      std::to_string(ubSize).c_str(), "Get ubSize failed."),
                return ge::GRAPH_FAILED);
    ubSize_ = static_cast<int64_t>(ubSize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::GetK(const gert::StorageShape* dequantScaleShape,
                                                  const gert::StorageShape* routingScalesShape)
{
    auto attrsPtr = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrsPtr);
    const int64_t* attrKPtr = attrsPtr->GetAttrPointer<int64_t>(ATTR_K_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrKPtr);
    const int64_t attrK = *attrKPtr;

    if (IsQuantizedDequant()) {
        // 量化输入（MXFP4 / MXFP8 / HIFLOAT4）的反量化 scale 经 expanded_x_scale 传入，必须存在。
        // 量化模式下 hasScales_ 表示反量化 scale 存在；路由权重（可选输入 SCALES_IDX）是否传入见 hasRoutingWeights_。
        OP_CHECK_IF(dequantScaleShape == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "expanded_x_scale"), return ge::GRAPH_FAILED);
        hasScales_ = true;
    } else {
        hasScales_ = routingScalesShape != nullptr;
    }

    // K 的解析规则量化输入与非量化输入一致：scales 不存在时取属性 k；scales 存在时取其第 1 维，
    // 显式传入的 k（大于 1）必须与之一致。
    if (routingScalesShape == nullptr) {
        k = attrK;
    } else {
        OP_CHECK_IF(routingScalesShape->GetStorageShape().GetDimNum() != SCALES_DIM_NUM,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(
                        context_->GetNodeName(), "scales",
                        std::to_string(routingScalesShape->GetStorageShape().GetDimNum()).c_str(), "2D"),
                    return ge::GRAPH_FAILED);
        const int64_t scalesDim1 = routingScalesShape->GetStorageShape().GetDim(1);
        // k > 1 means user explicitly specified k, need to verify consistency with scales dim1
        OP_CHECK_IF(attrK > 1 && attrK != scalesDim1,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "k", std::to_string(attrK).c_str(),
                                                          "k must equal scales dim1"),
                    return ge::GRAPH_FAILED);
        k = scalesDim1;
    }
    OP_CHECK_IF(k <= 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "k", std::to_string(k).c_str(),
                                                      "k must be greater than 0."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::GetECH(const gert::StorageShape* expandedXShape)
{
    if (dropPadMode == DROP_LESS_ROW || dropPadMode == DROP_LESS_COL) {
        OP_CHECK_IF(expandedXShape->GetStorageShape().GetDimNum() != DROPLESS_EXPANDED_X_DIM_NUM,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context_->GetNodeName(), "expanded_x",
                        std::to_string(expandedXShape->GetStorageShape().GetDimNum()).c_str(),
                        "dim num of expanded_x should be 2 in dropless mode."),
                    return ge::GRAPH_FAILED);
        dim0OfExpandedX = expandedXShape->GetStorageShape().GetDim(0);
        h = expandedXShape->GetStorageShape().GetDim(1);
        OP_CHECK_IF(h <= 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "h", std::to_string(h).c_str(),
                                                          "h must be greater than 0."),
                    return ge::GRAPH_FAILED);
        // 适配hif4（MXFP8 不做 32 对齐硬校验，kernel 按补齐范式处理任意 H，见 IsHFullLoad）
        if (isHif4Dequant_) {
            OP_CHECK_IF(h % 64 != 0,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "h", std::to_string(h).c_str(),
                                                              "h must be a multiple of 64 under hif4 dequantize mode."),
                        return ge::GRAPH_FAILED);
        }
        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(
        expandedXShape->GetStorageShape().GetDimNum() != DROPPAD_EXPANDED_X_DIM_NUM,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "expanded_x",
                                                 std::to_string(expandedXShape->GetStorageShape().GetDimNum()).c_str(),
                                                 "dim num of expanded_x should be 3 in drop pad mode."),
        return ge::GRAPH_FAILED);
    e = expandedXShape->GetStorageShape().GetDim(0);
    c = expandedXShape->GetStorageShape().GetDim(1);
    h = expandedXShape->GetStorageShape().GetDim(TWO);
    OP_CHECK_IF(e <= 0 || c <= 0 || h <= 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "e,c,h",
                    (std::to_string(e) + "," + std::to_string(c) + "," + std::to_string(h)).c_str(),
                    "e, c and h must be greater than 0."),
                return ge::GRAPH_FAILED);
    dim0OfExpandedX = e;

    // 适配hif4（MXFP8 不做 32 对齐硬校验，kernel 按补齐范式处理任意 H，见 IsHFullLoad）
    if (isHif4Dequant_) {
        OP_CHECK_IF(h % 64 != 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "h", std::to_string(h).c_str(),
                                                          "h must be a multiple of 64 under hif4 dequantize mode."),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::GetRow(const gert::StorageShape* expandedRowIdxShape)
{
    OP_CHECK_IF(
        expandedRowIdxShape->GetStorageShape().GetDimNum() != 1,
        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "expanded_row_idx",
                                     std::to_string(expandedRowIdxShape->GetStorageShape().GetDimNum()).c_str(), "1D"),
        return ge::GRAPH_FAILED);
    // 索引长度、能否被 K 整除、行数都在这里解析一次，后续直接使用 indexCount_ 和 row
    indexCount_ = expandedRowIdxShape->GetStorageShape().GetDim(0);
    OP_CHECK_IF(k <= 0 || indexCount_ % k != 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "expanded_row_idx, k",
                                                      std::to_string(indexCount_).c_str(),
                                                      "The index count of expanded_row_idx must be divisible by k."),
                return ge::GRAPH_FAILED);
    row = indexCount_ / k;
    OP_CHECK_IF(row <= 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "row", std::to_string(row).c_str(),
                                                      "row must be greater than 0."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CheckBiasShape(const gert::StorageShape* biasShape)
{
    OP_CHECK_IF(biasShape->GetStorageShape().GetDimNum() != BIAS_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "bias",
                                             std::to_string(biasShape->GetStorageShape().GetDimNum()).c_str(), "2D"),
                return ge::GRAPH_FAILED);
    if (isMx4Dequant_) {
        mx4BiasRows_ = biasShape->GetStorageShape().GetDim(0);
        OP_CHECK_IF(mx4BiasRows_ <= 0,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "bias", "invalid",
                                                           "MXFP4 bias row count must be positive."),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }
    e = biasShape->GetStorageShape().GetDim(0);
    if (dropPadMode == DROP_PAD_ROW || dropPadMode == DROP_PAD_COL) {
        OP_CHECK_IF(dim0OfExpandedX != e,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context_->GetNodeName(), "expanded_x and bias", "invalid",
                        "dim 0 of expanded_x should be equal to dim 0 of bias in droppad mode."),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(e < k,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "e", std::to_string(e).c_str(),
                                                      "e must be greater than or equal to k."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CheckOptionalInputDtype(int64_t idx, const char* name,
                                                                     ge::DataType expectedDtype)
{
    auto desc = context_->GetOptionalInputDesc(idx);
    if (desc) {
        OP_CHECK_IF(
            desc->GetDataType() != expectedDtype,
            OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), name, Ops::Base::ToString(desc->GetDataType()).c_str(),
                                      Ops::Base::ToString(expectedDtype).c_str()),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CheckOptionalInputShape(int64_t idx, const char* name,
                                                                     const gert::Shape& expected, const char* reason)
{
    auto shape = context_->GetOptionalInputShape(idx);
    if (shape) {
        OP_CHECK_IF(shape->GetStorageShape() != expected,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), name, "invalid", reason),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CheckShapeAndDtypeIsValid()
{
    gert::Shape bsh = {row, h};

    auto expandedRowIdxDesc = context_->GetInputDesc(EXPANDED_ROW_IDX_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, expandedRowIdxDesc);
    auto expandedRowIdxShape = context_->GetInputShape(EXPANDED_ROW_IDX_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, expandedRowIdxShape);
    OP_CHECK_IF(expandedRowIdxDesc->GetDataType() != ge::DataType::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "expanded_row_idx",
                                          Ops::Base::ToString(expandedRowIdxDesc->GetDataType()).c_str(), "INT32"),
                return ge::GRAPH_FAILED);

    if (CheckOptionalInputDtype(X1_IDX, "x1", dtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckOptionalInputShape(X1_IDX, "x1", bsh, "shape of x1 must be (bs,h).") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckOptionalInputDtype(X2_IDX, "x2", dtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 根因已在被调用函数中上报，这里只记日志并把失败传出去，不重复上报
    if (CheckPartShapeAndDtypeIsValid() != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "CheckPartShapeAndDtypeIsValid failed.");
        return ge::GRAPH_FAILED;
    }

    if (FinalCheckShapeAndDtypeIsValid() != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "FinalCheckShapeAndDtypeIsValid failed.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CheckConstExpertPartShapeAndDtypeIsValid(int64_t idx)
{
    // const_expert_alpha等的shape信息要与const_expert_range_num一致
    auto desc = context_->GetOptionalInputDesc(idx);
    if (desc) {
        OP_CHECK_IF(desc->GetDataType() != dtype,
                    OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "const_expert",
                                              Ops::Base::ToString(desc->GetDataType()).c_str(),
                                              Ops::Base::ToString(dtype).c_str()),
                    return ge::GRAPH_FAILED);
    }
    auto shape = context_->GetOptionalInputShape(idx);
    if (shape) {
        OP_CHECK_IF(shape->GetStorageShape().GetDim(1) != h,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "const_expert", "invalid",
                                                          "dim 1 of const expert should be h."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(shape->GetStorageShape().GetDim(0) != constExpertRangeNum,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "const_expert", "invalid",
                                                          "dim 0 of expert should be constExpertRangeNum."),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CheckScalesDtypeIsValid()
{
    auto scalesDesc = context_->GetOptionalInputDesc(SCALES_IDX);
    scaleDtypeSize = dtypeSize;
    if (isMx4Dequant_ || isMx8Dequant_) {
        const auto dequantScalesDesc = context_->GetOptionalInputDesc(EXPANDED_X_SCALE_IDX);
        OP_CHECK_NULL_WITH_CONTEXT(context_, dequantScalesDesc);
        // MXFP8 的路由权重在 kernel 中常驻 UB 槽位缓存，记录其存在性用于 UB 预算。
        hasRoutingWeights_ = (scalesDesc != nullptr);
        OP_CHECK_IF(
            dequantScalesDesc->GetDataType() != ge::DT_FLOAT8_E8M0,
            OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "expanded_x_scale",
                                      Ops::Base::ToString(dequantScalesDesc->GetDataType()).c_str(), "FLOAT8_E8M0"),
            return ge::GRAPH_FAILED);
        scaleDtypeSize = sizeof(float);
        scaleDtypeKey = 0;
        return CheckOptionalInputDtype(SCALES_IDX, "scales", ge::DT_FLOAT);
    }
    // HIFLOAT4：反量化 scale 经 expanded_x_scale 传入（FLOAT），scales 为可选的 BF16 路由权重
    else if (isHif4Dequant_) {
        const auto dequantScalesDesc = context_->GetOptionalInputDesc(EXPANDED_X_SCALE_IDX);
        OP_CHECK_NULL_WITH_CONTEXT(context_, dequantScalesDesc);
        hasRoutingWeights_ = (scalesDesc != nullptr);
        OP_CHECK_IF(dequantScalesDesc->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "expanded_x_scale",
                                              Ops::Base::ToString(dequantScalesDesc->GetDataType()).c_str(), "FLOAT"),
                    return ge::GRAPH_FAILED);
        scaleDtypeSize = sizeof(float);
        scaleDtypeKey = 0;
        return CheckOptionalInputDtype(SCALES_IDX, "scales", ge::DT_BF16);
    }
    if (scalesDesc) {
        auto scaleDtype = scalesDesc->GetDataType();
        OP_CHECK_IF(scaleDtype != ge::DataType::DT_FLOAT && scaleDtype != ge::DataType::DT_FLOAT16 &&
                        scaleDtype != ge::DataType::DT_BF16,
                    OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "scales",
                                              Ops::Base::ToString(scaleDtype).c_str(), "FLOAT, FLOAT16 or BF16"),
                    return ge::GRAPH_FAILED);
        scaleDtypeSize = (scaleDtype == ge::DataType::DT_FLOAT) ? sizeof(float) : sizeof(short);
        if (scaleDtype == ge::DataType::DT_FLOAT16) {
            scaleDtypeKey = FLOAT16_TILING_KEY;
        } else if (scaleDtype == ge::DataType::DT_BF16) {
            scaleDtypeKey = BFLOAT16_TILING_KEY;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CheckPartShapeAndDtypeIsValid()
{
    gert::Shape bsh = {row, h};

    if (CheckOptionalInputShape(X2_IDX, "x2", bsh, "shape of x2 must be (bs,h).") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckOptionalInputDtype(BIAS_IDX, "bias", dtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto biasShape = context_->GetOptionalInputShape(BIAS_IDX);
    if (biasShape) {
        if (CheckBiasShape(biasShape) != ge::GRAPH_SUCCESS) {
            OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "CheckBiasShape failed.");
            return ge::GRAPH_FAILED;
        }
        OP_CHECK_IF(biasShape->GetStorageShape().GetDim(1) != h,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "bias", "invalid",
                                                          "dim 1 of bias should be h."),
                    return ge::GRAPH_FAILED);
    }

    if (CheckScalesDtypeIsValid() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const bool invalidRange = __builtin_sub_overflow(constantExpertEnd, constantExpertStart, &constExpertRangeNum);
    OP_CHECK_IF(invalidRange,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "constant_expert_range",
                                                         "Invalid constant expert range."),
                return ge::GRAPH_FAILED);
    if (CheckConstExpertPartShapeAndDtypeIsValid(CONST_EXPERT_ALPHA1_IDX) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckConstExpertPartShapeAndDtypeIsValid(CONST_EXPERT_ALPHA2_IDX) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckConstExpertPartShapeAndDtypeIsValid(CONST_EXPERT_V_IDX) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::FinalCheckShapeAndDtypeIsValid()
{
    gert::Shape bsk = {row, k};
    gert::Shape bsh = {row, h};

    if (isMx4Dequant_) {
        gert::Shape mx4ScaleShape = {mx4Rows_, h / MX4_BLOCK_SIZE + (h % MX4_BLOCK_SIZE != 0), MX4_SCALE_PAIR_SIZE};
        if (CheckOptionalInputShape(EXPANDED_X_SCALE_IDX, "expanded_x_scale", mx4ScaleShape,
                                    "shape of expanded_x_scale must be (R, ceil(H/64), 2) for MXFP4 inputs.") !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    } else if (isMx8Dequant_) {
        // scale 与 expandedX 物理行对应：dropless 2D 时 R=dim0，drop/pad 3D 时 R=E*C，
        // 与 moe_init_routing_v3 的 MXFP8 scale 输出布局一致（数据与 scale 同物理行）。
        gert::Shape mx8ScaleShape = {GetMx8ActiveNum(), GetMx8ScaleStride(h)};
        if (CheckOptionalInputShape(EXPANDED_X_SCALE_IDX, "expanded_x_scale", mx8ScaleShape,
                                    "shape of expanded_x_scale must be (R, CeilAlign(CeilDiv(H, 32), 2)) for MXFP8 "
                                    "inputs, where R is the physical row count of expanded_x (E*C in drop/pad "
                                    "mode), consistent with the scale output of moe_init_routing_v3.") !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    } else if (isHif4Dequant_) {
        // 与 MXFP8 相同，scale 与 expandedX 物理行对应：dropless 2D 时 R=dim0，drop/pad 3D 时 R=E*C。
        const gert::Shape hif4ScaleShape = {GetMx8ActiveNum(), h / static_cast<int64_t>(HIF4_BLOCK_SIZE)};
        if (CheckOptionalInputShape(EXPANDED_X_SCALE_IDX, "expanded_x_scale", hif4ScaleShape,
                                    "shape of expanded_x_scale must be (R, H/64) under hif4 dequantize mode, where "
                                    "R is the physical row count of expanded_x (E*C in drop/pad mode).") !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    if (CheckOptionalInputShape(SCALES_IDX, "scales", bsk, "shape of scales must be (bs,k).") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckOptionalInputDtype(EXPERTIDX_IDX, "expert_idx", ge::DataType::DT_INT32) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckOptionalInputShape(EXPERTIDX_IDX, "expert_idx", bsk, "shape of expert_idx must be (bs,k).") !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckOptionalInputDtype(X_IDX, "x", dtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckOptionalInputShape(X_IDX, "x", bsh, "shape of x must be (bs,h).") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto yDesc = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    auto yShape = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShape);
    OP_CHECK_IF(
        yDesc->GetDataType() != dtype,
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "y", Ops::Base::ToString(yDesc->GetDataType()).c_str(),
                                  Ops::Base::ToString(dtype).c_str()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        yShape->GetStorageShape() != bsh,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y", "invalid", "shape of y must be (bs,h)."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoGetZeroShapeAttrsInfo(int64_t idx, int64_t& start, int64_t& end)
{
    auto attrsPtr = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrsPtr);
    const auto* attrPtr = attrsPtr->GetAttrPointer<gert::ContinuousVector>(idx);
    if (attrPtr != nullptr && attrPtr->GetSize() == CONST_EXPERT_ATTR_LIST_SIZE) {
        const int64_t* attrList = static_cast<const int64_t*>(attrPtr->GetData());
        start = attrList[0];
        end = attrList[1];
        OP_LOGD(context_, "Extracted input attrs start = %ld, end = %ld.", start, end);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CheckRange(int64_t start, int64_t end, const char* rangeName)
{
    if (start == -1 && end == -1) {
        return ge::GRAPH_SUCCESS;
    }

    if (e == 0) {
        return ge::GRAPH_SUCCESS;
    }

    if (!(0 <= start && start < end && (e == 0 || end <= e))) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), (std::string(rangeName) + " range").c_str(),
            ("[" + std::to_string(start) + ", " + std::to_string(end) + "), E=" + std::to_string(e)).c_str(),
            "Range must satisfy 0 <= start < end and end <= E when E is known.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CheckRangeOverlap(int64_t start1, int64_t end1, int64_t start2,
                                                               int64_t end2, const char* name1, const char* name2)
{
    if (start1 == -1 || start2 == -1) {
        return ge::GRAPH_SUCCESS;
    }
    if (!(end1 <= start2 || end2 <= start1)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context_->GetNodeName(),
                                               (std::string(name1) + " range and " + name2 + " range").c_str(),
                                               ("[" + std::to_string(start1) + ", " + std::to_string(end1) + ") and [" +
                                                std::to_string(start2) + ", " + std::to_string(end2) + ")")
                                                   .c_str(),
                                               "Ranges should not overlap.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CheckExpertRangeValidity()
{
    if (IsQuantizedDequant()) {
        const auto* attrs = context_->GetAttrs();
        OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
        for (const auto index :
             {ATTR_ZERO_EXPERT_RANGE_IDX, ATTR_COPY_EXPERT_RANGE_IDX, ATTR_CONSTANT_EXPERT_RANGE_IDX}) {
            const auto* range = attrs->GetAttrPointer<gert::ContinuousVector>(index);
            if (range == nullptr || range->GetSize() == 0) {
                continue;
            }
            const auto* values = static_cast<const int64_t*>(range->GetData());
            // The operator definition uses [-1, -1] for an omitted range.
            OP_CHECK_IF(
                range->GetSize() != CONST_EXPERT_ATTR_LIST_SIZE || values[0] != -1 || values[1] != -1,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "special expert ranges",
                                                         "MXFP4, MXFP8 and HIFLOAT4 require empty special expert "
                                                         "ranges."),
                return ge::GRAPH_FAILED);
        }
        return ge::GRAPH_SUCCESS;
    }

    // 检查是否合法区间
    if (CheckRange(zeroExpertStart, zeroExpertEnd, "zero expert") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckRange(copyExpertStart, copyExpertEnd, "copy expert") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckRange(constantExpertStart, constantExpertEnd, "constant expert") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 检查区间是否重叠
    if (CheckRangeOverlap(zeroExpertStart, zeroExpertEnd, copyExpertStart, copyExpertEnd, "zero expert",
                          "copy expert") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckRangeOverlap(zeroExpertStart, zeroExpertEnd, constantExpertStart, constantExpertEnd, "zero expert",
                          "constant expert") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckRangeOverlap(copyExpertStart, copyExpertEnd, constantExpertStart, constantExpertEnd, "copy expert",
                          "constant expert") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::GetDropPadModeAndExpertRangeAttrs()
{
    auto attrsPtr = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrsPtr);
    auto dropPadModePtr = attrsPtr->GetAttrPointer<int64_t>(ATTR_DROP_PAD_MODE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dropPadModePtr);
    dropPadMode = *dropPadModePtr;
    OP_CHECK_IF(dropPadMode != DROP_LESS_ROW && dropPadMode != DROP_LESS_COL && dropPadMode != DROP_PAD_COL &&
                    dropPadMode != DROP_PAD_ROW,
                OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "drop_pad_mode", std::to_string(dropPadMode).c_str(),
                                          "0, 1, 2 or 3"),
                return ge::GRAPH_FAILED);

    DoGetZeroShapeAttrsInfo(ATTR_ZERO_EXPERT_RANGE_IDX, zeroExpertStart, zeroExpertEnd);
    DoGetZeroShapeAttrsInfo(ATTR_COPY_EXPERT_RANGE_IDX, copyExpertStart, copyExpertEnd);
    DoGetZeroShapeAttrsInfo(ATTR_CONSTANT_EXPERT_RANGE_IDX, constantExpertStart, constantExpertEnd);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::GetRequiredInputInfo()
{
    auto expandedXDesc = context_->GetInputDesc(EXPANDED_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, expandedXDesc);
    dtype = expandedXDesc->GetDataType();
    isMx4Dequant_ = dtype == ge::DT_FLOAT4_E2M1;
    if (isMx4Dequant_) {
        dtype = ge::DT_BF16;
        dtypeSize = SIZEOF_B16;
    } else if (dtype == ge::DT_FLOAT8_E4M3FN || dtype == ge::DT_FLOAT8_E5M2) {
        // 适配MXFP8：expandedX为量化输入，x1/x2/bias固定BF16
        isMx8Dequant_ = true;
        dtypeSize = 0;                 // mx8不使用这个变量
        dtype = ge::DataType::DT_BF16; // 用于x1/x2/bias的校验
    } else if (dtype == Ops::Transformer::DT_HIFLOAT4) {
        isHif4Dequant_ = true;
        dtypeSize = 0;                 // hif4不使用这个变量
        dtype = ge::DataType::DT_BF16; // 用于x1/x2/bias的校验
    } else {
        OP_CHECK_IF(
            dtype != ge::DataType::DT_FLOAT && dtype != ge::DataType::DT_FLOAT16 && dtype != ge::DataType::DT_BF16,
            OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "expanded_x", Ops::Base::ToString(dtype).c_str(),
                                      "FLOAT, FLOAT16 or BF16"),
            return ge::GRAPH_FAILED);
        dtypeSize = (dtype == ge::DataType::DT_FLOAT) ? sizeof(float) : sizeof(short);
    }
    auto expandedXShape = context_->GetInputShape(EXPANDED_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, expandedXShape);
    if (GetECH(expandedXShape) != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "GetECH failed.");
        return ge::GRAPH_FAILED;
    }

    if (isMx4Dequant_) {
        OP_CHECK_IF(h % NUM_FP4_IN_BYTE != 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "h", std::to_string(h).c_str(),
                                                          "h must be even for MXFP4 inputs."),
                    return ge::GRAPH_FAILED);
        mx4Rows_ = dim0OfExpandedX;
        if (dropPadMode == DROP_PAD_ROW || dropPadMode == DROP_PAD_COL) {
            OP_CHECK_IF(__builtin_mul_overflow(e, c, &mx4Rows_),
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "expanded_x", "invalid",
                                                               "MXFP4 expanded row count overflows."),
                        return ge::GRAPH_FAILED);
        }
        OP_CHECK_IF(mx4Rows_ <= 0,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "expanded_x", "invalid",
                                                           "MXFP4 expanded row count must be positive."),
                    return ge::GRAPH_FAILED);
    }
    // MXFP8 / HIFLOAT4：反量化 scale 与 expanded_x 按物理行对齐，物理行数在 dropless 2D 时为 dim0，
    // drop/pad 3D 时为 E*C。E*C 用溢出检查计算一次，后续直接使用 activeNum_；
    // 物理行数须为正：推导和 aclnn 都拒绝“物理输入为空、索引非空”的组合。
    else if (isMx8Dequant_ || isHif4Dequant_) {
        const char* typeName = isMx8Dequant_ ? "MXFP8" : "HIFLOAT4";
        activeNum_ = dim0OfExpandedX;
        if (dropPadMode == DROP_PAD_ROW || dropPadMode == DROP_PAD_COL) {
            OP_CHECK_IF(
                __builtin_mul_overflow(e, c, &activeNum_),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "expanded_x", "invalid",
                                                       (std::string(typeName) + " expanded_x E*C overflows.").c_str()),
                return ge::GRAPH_FAILED);
        }
        OP_CHECK_IF(activeNum_ <= 0,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context_->GetNodeName(), "expanded_x", "invalid",
                        (std::string(typeName) + " expanded row count must be positive.").c_str()),
                    return ge::GRAPH_FAILED);
    }

    const auto dequantScaleShape = context_->GetOptionalInputShape(EXPANDED_X_SCALE_IDX);
    const auto routingScalesShape = context_->GetOptionalInputShape(SCALES_IDX);
    if (GetK(dequantScaleShape, routingScalesShape) != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "GetK failed.");
        return ge::GRAPH_FAILED;
    }

    auto expandedRowIdxShape = context_->GetInputShape(EXPANDED_ROW_IDX_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, expandedRowIdxShape);
    if (GetRow(expandedRowIdxShape) != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "GetRow failed.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::GetOptionalInputFlags()
{
    auto x1Desc = context_->GetOptionalInputDesc(X1_IDX);
    hasX1_ = x1Desc != nullptr;
    auto x2Desc = context_->GetOptionalInputDesc(X2_IDX);
    hasX2_ = x2Desc != nullptr;
    auto biasDesc = context_->GetOptionalInputDesc(BIAS_IDX);
    hasBias_ = biasDesc != nullptr;
    OP_CHECK_IF(hasX2_ && !hasX1_,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x1", "nullptr",
                                                      "x1 must exist when x2 exists."),
                return ge::GRAPH_FAILED);

    auto xDesc = context_->GetOptionalInputDesc(X_IDX);
    hasX_ = xDesc != nullptr;
    auto constExpertAlpha1Desc = context_->GetOptionalInputDesc(CONST_EXPERT_ALPHA1_IDX);
    auto constExpertAlpha2Desc = context_->GetOptionalInputDesc(CONST_EXPERT_ALPHA2_IDX);
    auto constExpertVDesc = context_->GetOptionalInputDesc(CONST_EXPERT_V_IDX);
    hasConstantExpert_ =
        constExpertVDesc != nullptr && constExpertAlpha1Desc != nullptr && constExpertAlpha2Desc != nullptr;
    return ge::GRAPH_SUCCESS;
}

// MXFP4 / MXFP8 / HIFLOAT4 的公共校验：只支持 Regbase 平台；不支持 zero / copy / constant 专家，特殊专家的输入
// 须未传入；输入须为 ND 格式；传入 bias 时必须传入 expert_idx；输出与索引等张量的字节占用不能溢出。
ge::graphStatus MoeFinalizeRoutingV2Regbase::CheckQuantizedSupport()
{
    const char* typeName = isMx4Dequant_ ? "MXFP4" : (isMx8Dequant_ ? "MXFP8" : "HIFLOAT4");
    const auto platform = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platform);
    OP_CHECK_IF(!Ops::Transformer::OpTiling::IsRegbaseSocVersion(context_),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context_->GetNodeName(), "platform",
                    (std::string(typeName) + " requires a supported Regbase platform.").c_str()),
                return ge::GRAPH_FAILED);
    for (size_t i = 0; i <= EXPANDED_X_SCALE_IDX; ++i) {
        const auto desc = i <= EXPANDED_ROW_IDX_IDX ? context_->GetInputDesc(i) : context_->GetOptionalInputDesc(i);
        OP_CHECK_IF(desc != nullptr && i >= X_IDX && i <= CONST_EXPERT_V_IDX,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        context_->GetNodeName(), "x, alpha1, alpha2, v",
                        (std::string(typeName) + " requires empty special expert inputs.").c_str()),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            desc && desc->GetFormat().GetStorageFormat() != ge::FORMAT_ND,
            OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(context_->GetNodeName(), std::to_string(i).c_str(),
                                                   Ops::Base::ToString(desc->GetFormat().GetStorageFormat()).c_str(),
                                                   (std::string(typeName) + " inputs must use ND format.").c_str()),
            return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(hasBias_ && context_->GetOptionalInputDesc(EXPERTIDX_IDX) == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "expert_idx",
                                                         "expert_idx is required when bias is provided."),
                return ge::GRAPH_FAILED);
    // 各张量的字节占用分别检查，避免前一项的乘积被后一项覆盖：输出 y 为 row * H 个 BF16，
    // 索引为 indexCount_ 个 INT32
    int64_t outBytes;
    int64_t indexBytes;
    OP_CHECK_IF(__builtin_mul_overflow(row, h, &outBytes) || __builtin_mul_overflow(outBytes, SIZEOF_B16, &outBytes) ||
                    __builtin_mul_overflow(indexCount_, sizeof(int32_t), &indexBytes),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context_->GetNodeName(), "out and expanded_row_idx", "invalid",
                    (std::string(typeName) + " output or index byte size overflows.").c_str()),
                return ge::GRAPH_FAILED);
    if (!isHif4Dequant_) {
        return ge::GRAPH_SUCCESS;
    }
    // HIFLOAT4 整块常驻 UB 的张量：先算每行的占用，再乘物理行数，并用溢出检查判断。
    // 结果保存在成员变量中，IsHif4RowKHFullLoad 与 DoOpTilingHif4RowKHFullLoad 直接使用，之后只做对齐。
    int64_t scaleRowBytes = 0;
    int64_t biasRowBytes = 0;
    // bias 的行数直接取 bias 的第 0 维，不使用成员 e：dropless 模式下 e 要到后面的 CheckBiasShape 才由 bias 赋值，
    // 此时还是 0；drop/pad 模式下 e 已由 GetECH 取得，两者相同。
    int64_t biasRows = 0;
    if (hasBias_) {
        const auto biasShape = context_->GetOptionalInputShape(BIAS_IDX);
        OP_CHECK_IF(biasShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "bias"),
                    return ge::GRAPH_FAILED);
        biasRows = biasShape->GetStorageShape().GetDim(0);
    }
    OP_CHECK_IF(
        __builtin_mul_overflow(h / static_cast<int64_t>(HIF4_BLOCK_SIZE), static_cast<int64_t>(sizeof(uint32_t)),
                               &scaleRowBytes) ||
            __builtin_mul_overflow(h, static_cast<int64_t>(SIZEOF_B16), &biasRowBytes) ||
            __builtin_mul_overflow(activeNum_, h / static_cast<int64_t>(NUM_FP4_IN_BYTE), &hif4ExpandedXBytes_) ||
            __builtin_mul_overflow(activeNum_, scaleRowBytes, &hif4ScaleBytes_) ||
            (hasBias_ && __builtin_mul_overflow(biasRows, biasRowBytes, &hif4BiasBytes_)),
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "expanded_x, expanded_x_scale and bias",
                                               "invalid", "HIFLOAT4 input, scale or bias byte size overflows."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

int64_t MoeFinalizeRoutingV2Regbase::Mx4AlignedSize(int64_t size)
{
    return Ops::Base::CeilAlign(size, static_cast<int64_t>(blockSize_));
}

int64_t MoeFinalizeRoutingV2Regbase::Mx4CommonUbSize(int64_t hFactor)
{
    return MX4_FP32_BUFFER_NUM * Mx4AlignedSize(sizeof(float) * hFactor) +
           MX4_BF16_BUFFER_NUM * Mx4AlignedSize(SIZEOF_B16 * hFactor);
}

int64_t MoeFinalizeRoutingV2Regbase::RowHSizeForMx4(int64_t hFactor)
{
    return Mx4CommonUbSize(hFactor) + Mx4AlignedSize(hFactor / NUM_FP4_IN_BYTE) +
           Mx4AlignedSize(Ops::Base::CeilDiv(hFactor, MX4_GROUP_SIZE)) +
           (hasBias_ ? Mx4AlignedSize(SIZEOF_B16 * hFactor) : 0);
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CalcMx4Factors(int64_t& hFactor, int64_t& kFactor)
{
    // DMA lengths and per-queue sizes are uint32. Reserve space for alignment and avoid narrowing overflow.
    const int64_t limit = std::min<int64_t>(ubSize_, std::numeric_limits<uint32_t>::max() / DOUBLE_BUFFER);
    hFactor = std::min<int64_t>(h, limit / MX4_UB_BYTES_PER_COLUMN / MX4_BLOCK_SIZE * MX4_BLOCK_SIZE);
    if (hFactor <= 0) {
        return ge::GRAPH_FAILED;
    }
    if (RowHSizeForMx4(hFactor) > limit) {
        constexpr auto blockSize = MX4_BLOCK_SIZE;
        hFactor = (hFactor - 1) / blockSize * blockSize;
        while (hFactor > 0 && RowHSizeForMx4(hFactor) > limit) {
            hFactor -= blockSize;
        }
    }
    if (hFactor <= 0) {
        return ge::GRAPH_FAILED;
    }
    kFactor = 1;
    mx4Key_ = MX4_SPLIT_H_BASE_TILING_KEY;
    const int64_t scaleStride = MX4_SCALE_PAIR_SIZE * (h / MX4_BLOCK_SIZE + (h % MX4_BLOCK_SIZE != 0));
    int64_t packedTotal = 0;
    int64_t scaleTotal = 0;
    int64_t biasTotal = 0;
    if (__builtin_mul_overflow(mx4Rows_, h / NUM_FP4_IN_BYTE, &packedTotal) ||
        __builtin_mul_overflow(mx4Rows_, scaleStride, &scaleTotal) ||
        __builtin_mul_overflow(mx4BiasRows_, h, &biasTotal) ||
        __builtin_mul_overflow(biasTotal, SIZEOF_B16, &biasTotal)) {
        return ge::GRAPH_FAILED;
    }
    // Full-row residency is considered only when all row-local buffers fit.
    if (h <= hFactor && RowHSizeForMx4(h) <= limit) {
        hFactor = h;
        const int64_t commonBytes = Mx4CommonUbSize(h);
        if (packedTotal <= limit && scaleTotal <= limit && biasTotal <= limit &&
            Mx4AlignedSize(packedTotal) + Mx4AlignedSize(scaleTotal) + Mx4AlignedSize(biasTotal) + commonBytes <=
                limit) {
            mx4Key_ = MX4_FULL_LOAD_ROW_K_H_BASE_TILING_KEY;
        } else {
            const int64_t perRoute = Mx4AlignedSize(h / NUM_FP4_IN_BYTE) +
                                     Mx4AlignedSize(Ops::Base::CeilDiv(h, MX4_GROUP_SIZE)) +
                                     (hasBias_ ? Mx4AlignedSize(SIZEOF_B16 * h) : 0);
            kFactor = std::min<int64_t>(k, (limit - commonBytes) / perRoute);
            mx4Key_ = kFactor == k ? MX4_FULL_LOAD_K_H_BASE_TILING_KEY : MX4_K_BATCH_BASE_TILING_KEY;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::TileMx4()
{
    int64_t hFactor = 0;
    int64_t kFactor = 1;
    if (CalcMx4Factors(hFactor, kFactor) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tilingData = context_->GetTilingData<MoeFinalizeRoutingV2RegbaseTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);
    *tilingData = MoeFinalizeRoutingV2RegbaseTilingData{};
    usedCoreNum_ = std::min<int64_t>(row, coreNum_);
    const int64_t rowOfFormerBlock = Ops::Base::CeilDiv(row, static_cast<int64_t>(usedCoreNum_));
    usedCoreNum_ = Ops::Base::CeilDiv(row, rowOfFormerBlock);
    tilingData->row = row;
    tilingData->h = h;
    tilingData->k = k;
    tilingData->activeNum = mx4Rows_;
    tilingData->rowOfFormerBlock = rowOfFormerBlock;
    tilingData->rowOfTailBlock = row - (usedCoreNum_ - 1) * rowOfFormerBlock;
    tilingData->rowFactor = 1;
    // Spread a long row over idle cores. Keep packed data and scale pairs aligned.
    if (mx4Key_ == MX4_SPLIT_H_BASE_TILING_KEY && row < coreNum_) {
        const int64_t parts = coreNum_ / row;
        const int64_t blocks = Ops::Base::CeilDiv(h, MX4_BLOCK_SIZE);
        hFactor = std::min(hFactor, Ops::Base::CeilDiv(blocks, parts) * MX4_BLOCK_SIZE);
        usedCoreNum_ = std::min<int64_t>(coreNum_, row * Ops::Base::CeilDiv(h, hFactor));
    }
    tilingData->hFactor = hFactor;
    tilingData->hLoop = Ops::Base::CeilDiv(h, hFactor);
    tilingData->tailHFactor = h - (tilingData->hLoop - 1) * hFactor;
    tilingData->kFactor = kFactor;
    tilingData->mx4ScaleRowBytes = MX4_SCALE_PAIR_SIZE * (h / MX4_BLOCK_SIZE + (h % MX4_BLOCK_SIZE != 0));
    tilingData->mx4BiasRows = mx4BiasRows_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoOpTilingMx8KHFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock)
{
    // 补齐范式：路由槽位按 hAligned，行批量与 GM 搬运按真实 H
    hAligned = GetMx8HAligned();
    int64_t scaleRowAligned = Ops::Base::CeilAlign(GetMx8ScaleStride(h), static_cast<int64_t>(blockSize_));
    // expandedX（1B/元素）、scales（E8M0）、bias 每次小循环搬运一次k行（槽位按对齐宽度）
    int64_t expandedXLen = k * hAligned;
    int64_t scalesLenAligned = k * scaleRowAligned;
    int64_t biasLen = hasBias_ ? k * hAligned * SIZEOF_B16 : 0;
    // 路由权重 K 个槽位为常驻缓存，从总 UB 中扣除后再做双 buffer 切分
    int64_t ubSizeRemained =
        (ubSize_ - GetMx8RouteWeightBytes(k)) / DOUBLE_BUFFER - expandedXLen - scalesLenAligned - biasLen;
    int64_t rowFactor = CalcRowFactor(ubSizeRemained, false);

    SetFullLoadTilingData(rowOfFormerBlock, rowOfTailBlock, rowFactor);
    // Drop/pad 3D expanded_x carries E*C gatherable rows; activeNum must cover
    // the whole physical range, not only the first E rows.
    tilingData->activeNum = GetMx8ActiveNum();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoOpTilingMx8HFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock)
{
    // 补齐范式：每路由槽位（expandedX/bias/scale 行）按 hAligned 计入 kFactor 二分预算
    hAligned = GetMx8HAligned();
    int64_t scaleRowAligned = Ops::Base::CeilAlign(GetMx8ScaleStride(h), static_cast<int64_t>(blockSize_));
    int64_t expandedXAndBiasSize = hAligned + static_cast<int64_t>(hasBias_) * hAligned * SIZEOF_B16 + scaleRowAligned;
    int64_t kFactor = ubSize_ / DOUBLE_BUFFER / expandedXAndBiasSize;
    int64_t upper = kFactor;
    int64_t lower = 1;
    while (upper - lower > 1) {
        int64_t mid = (lower + upper) / TWO;
        // mid 个路由槽位对应 mid 个权重缓存槽位（单 buffer 常驻），与 kFactor 一起从总 UB 扣除
        int64_t useUbSize = mid * expandedXAndBiasSize + GetMx8RouteWeightBytes(mid) + RowsHSize(1, false);
        if (useUbSize > ubSize_ / DOUBLE_BUFFER) {
            upper = mid;
        } else {
            lower = mid;
        }
    }
    kFactor = lower;

    int64_t kLoop = Ops::Base::CeilDiv(k, kFactor);
    kFactor = Ops::Base::CeilDiv(k, kLoop);
    int64_t tailKFactor = k - (kLoop - 1) * kFactor;

    int64_t ubSizeRemained =
        (ubSize_ - GetMx8RouteWeightBytes(kFactor)) / DOUBLE_BUFFER - kFactor * expandedXAndBiasSize;
    int64_t rowFactor = CalcRowFactor(ubSizeRemained, false);
    SetFullLoadTilingData(rowOfFormerBlock, rowOfTailBlock, rowFactor);
    tilingData->activeNum = GetMx8ActiveNum();
    tilingData->kLoop = kLoop;
    tilingData->kFactor = kFactor;
    tilingData->tailKFactor = tailKFactor;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoOpTilingMx8SplitH(int64_t rowOfFormerBlock, int64_t rowOfTailBlock)
{
    hAligned = GetMx8HAligned();
    // Split-H uses single-buffered input queues and one FP32 accumulator. Each 32-column
    // group has one E8M0 byte. Reserve a UB block for the scale queue's alignment.
    const int64_t bytesPerColumn =
        MX8_X_BYTES_PER_ELEM + sizeof(float) + (static_cast<int64_t>(hasX1_) + hasX2_ + hasBias_) * SIZEOF_B16;
    const int64_t available = ubSize_ - GetMx8RouteWeightBytes(1) - static_cast<int64_t>(blockSize_);
    // LoadAlign reads a whole vector even on the masked tail. Budget complete vectors
    // (including their E8M0 bytes) before clipping to the UB and uint16_t length limits.
    const int64_t lanes = static_cast<int64_t>(vlFp32_);
    if (lanes % MX8_SCALE_BLOCK_SIZE != 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t bytesPerVector = lanes * bytesPerColumn + lanes / MX8_SCALE_BLOCK_SIZE;
    const int64_t maxVectors = std::min(available / bytesPerVector, std::numeric_limits<uint16_t>::max() / lanes);
    if (maxVectors <= 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t parts = std::max<int64_t>(1, coreNum_ / row);
    const int64_t vectors = Ops::Base::CeilDiv(h, lanes);
    const int64_t hFactor = std::min(maxVectors, Ops::Base::CeilDiv(vectors, parts)) * lanes;
    const int64_t hLoop = Ops::Base::CeilDiv(h, hFactor);
    const int64_t tailHFactor = h - (hLoop - 1) * hFactor;
    usedCoreNum_ = std::min<int64_t>(coreNum_, row * hLoop);
    tilingData->rowLoopOfFormerBlock = rowOfFormerBlock;
    tilingData->rowLoopOfTailBlock = rowOfTailBlock;
    tilingData->rowFactor = 1;
    tilingData->tailRowFactorOfFormerBlock = rowOfFormerBlock;
    tilingData->tailRowFactorOfTailBlock = rowOfTailBlock;
    tilingData->hLoop = hLoop;
    tilingData->hFactor = hFactor;
    tilingData->tailHFactor = tailHFactor;
    tilingData->activeNum = GetMx8ActiveNum();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoOpTilingMx8RowKHFullLoad(int64_t rowOfFormerBlock,
                                                                        int64_t rowOfTailBlock)
{
    // 整块策略仅接受 H%32==0 时选择（见 IsMx8RowKHFullLoad），hAligned 恒等于 h
    hAligned = h;
    // 搬运按实际物理行数 activeNum 计算：dropless 2D 时 dim0 可小于 NUM_ROWS*K，
    // 按 NUM_ROWS*K 申请会读过输入末尾。
    const int64_t activeNum = GetMx8ActiveNum();
    int64_t expandedXAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(activeNum * h), blockSize_) * blockSize_;
    int64_t eHAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(e * h * SIZEOF_B16), blockSize_) * blockSize_;
    int64_t scaleRowAligned = Ops::Base::CeilAlign(GetMx8ScaleStride(h), static_cast<int64_t>(blockSize_));
    // scale 与 expandedX 物理行对应，整块常驻 UB（单 buffer），与 expandedX 一起按固定开销扣除
    int64_t scalesAlignedByte =
        Ops::Base::CeilDiv(static_cast<uint64_t>(activeNum * scaleRowAligned), blockSize_) * blockSize_;
    int64_t hasBiasvalue = hasBias_ ? eHAlignedByte : 0;
    int64_t routeWeightBytes = GetMx8RouteWeightBytes(1);
    int64_t scratchLen = Ops::Base::CeilAlign(GetMx8ScratchBytes(hAligned), static_cast<int64_t>(blockSize_));
    int64_t ubSizeRemained =
        (ubSize_ - expandedXAlignedByte - scalesAlignedByte - hasBiasvalue - scratchLen - routeWeightBytes) /
        DOUBLE_BUFFER;
    int64_t rowFactor = CalcRowFactor(ubSizeRemained, false);
    SetFullLoadTilingData(rowOfFormerBlock, rowOfTailBlock, rowFactor);
    tilingData->activeNum = activeNum;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoGetShapeAttrsInfo()
{
    if (GetDropPadModeAndExpertRangeAttrs() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (GetRequiredInputInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (GetOptionalInputFlags() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (IsQuantizedDequant() && CheckQuantizedSupport() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckShapeAndDtypeIsValid() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckExpertRangeValidity() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

int64_t MoeFinalizeRoutingV2Regbase::RowsHSize(int64_t rowFactor, bool scalesInUb)
{
    if (isMx8Dequant_) {
        // 反量化 scale 与 expandedX 整块常驻 UB，已在 DoOpTilingMx8RowKHFullLoad 中按固定开销扣除；
        // 逐批预算只含 x1/x2、y 与 scratch（scalesInUb 对 Mx8 无意义）。
        // x1/x2/y 为真实 H 的批量缓冲；scratch 按 hAligned 对齐分段。
        int64_t rowsBf16Len = rowFactor * h * SIZEOF_B16;
        int64_t yLen = rowFactor * h * static_cast<int64_t>(sizeof(float));
        // 反量化中间值（fp32）与bias中转（fp32）各一行
        int64_t scratchLen = Ops::Base::CeilAlign(GetMx8ScratchBytes(hAligned), static_cast<int64_t>(blockSize_));
        return (static_cast<int64_t>(hasX1_) + static_cast<int64_t>(hasX2_)) * rowsBf16Len + yLen + scratchLen;
    } else if (isHif4Dequant_) {
        // HIFLOAT4 下这里只计随 rowFactor 变化的部分：x1、x2、y 各 rowFactor 行（BF16）。
        // 反量化 scale、bias、expandedX 与路由权重不随 rowFactor 变化，由各加载策略的 tiling 函数
        // 按 kernel 的实际分配单独扣除。
        int64_t rowsLen = rowFactor * h * SIZEOF_B16; // 天然对齐到UB了
        return (static_cast<int64_t>(hasX1_) + static_cast<int64_t>(hasX2_) + 1) * rowsLen;
    }
    return (static_cast<int64_t>(hasX1_) + static_cast<int64_t>(hasX2_) + static_cast<int64_t>(hasX_)) *
               Ops::Base::CeilDiv(static_cast<uint64_t>(rowFactor * h * dtypeSize), blockSize_) * blockSize_ +
           (hasConstantExpert_ ? 1 : 0) * CONST_EXPERT_BUFFER_NUM *
               Ops::Base::CeilDiv(static_cast<uint64_t>(h * dtypeSize), blockSize_) * blockSize_ +
           (scalesInUb && hasScales_ ? 1 : 0) *
               Ops::Base::CeilDiv(static_cast<uint64_t>(rowFactor * k * scaleDtypeSize), blockSize_) * blockSize_ +
           /* y */ Ops::Base::CeilDiv(static_cast<uint64_t>(rowFactor * h * sizeof(float)), blockSize_) * blockSize_;
}

int64_t MoeFinalizeRoutingV2Regbase::RowsHSizeForKHFullLoad(int64_t rowFactor, bool scalesInUb)
{
    return (static_cast<int64_t>(hasX1_) + static_cast<int64_t>(hasX2_) + static_cast<int64_t>(hasX_)) *
               Ops::Base::CeilDiv(static_cast<uint64_t>(rowFactor * h * dtypeSize), blockSize_) * blockSize_ +
           (scalesInUb && hasScales_ ? 1 : 0) *
               Ops::Base::CeilDiv(static_cast<uint64_t>(rowFactor * k * scaleDtypeSize), blockSize_) * blockSize_ +
           (hasBias_ ? 1 : 0) * rowFactor * k * hAligned * dtypeSize +
           (hasConstantExpert_ ? 1 : 0) * constExpertRangeNum * hAligned * dtypeSize * CONST_EXPERT_BUFFER_NUM +
           rowFactor * k * hAligned * dtypeSize +
           Ops::Base::CeilDiv(static_cast<uint64_t>(rowFactor * k * sizeof(int32_t)), blockSize_) * blockSize_ +
           Ops::Base::CeilDiv(static_cast<uint64_t>(rowFactor * k * sizeof(int32_t)), blockSize_) * blockSize_ +
           Ops::Base::CeilDiv(static_cast<uint64_t>(rowFactor * h * sizeof(float)), blockSize_) * blockSize_;
}

int64_t MoeFinalizeRoutingV2Regbase::CalcRowFactorForKHFullLoad(int64_t ubSizeRemained, bool scalesInUb)
{
    int64_t rowFactor = 1;
    int64_t factor = 1;
    while (RowsHSizeForKHFullLoad(rowFactor, scalesInUb) <= ubSizeRemained) {
        factor *= TWO;
        rowFactor *= factor;
    }
    int64_t upper = rowFactor;
    int64_t lower = rowFactor / factor;
    while (upper - lower > 1) {
        int64_t mid = (lower + upper) / TWO;
        int64_t size = RowsHSizeForKHFullLoad(mid, scalesInUb);
        if (size <= ubSizeRemained) {
            lower = mid;
        } else {
            upper = mid;
        }
    }
    rowFactor = lower;
    return rowFactor;
}

int64_t MoeFinalizeRoutingV2Regbase::CalcRowFactor(int64_t ubSizeRemained, bool scalesInUb)
{
    int64_t rowFactor = 1;
    int64_t factor = 1;
    while (RowsHSize(rowFactor, scalesInUb) <= ubSizeRemained) {
        factor *= TWO;
        rowFactor *= factor;
    }
    int64_t upper = rowFactor;
    int64_t lower = rowFactor / factor;
    while (upper - lower > 1) {
        int64_t mid = (lower + upper) / TWO;
        int64_t size = RowsHSize(mid, scalesInUb);
        if (size <= ubSizeRemained) {
            lower = mid;
        } else {
            upper = mid;
        }
    }
    rowFactor = lower;
    return rowFactor;
}

void MoeFinalizeRoutingV2Regbase::SetFullLoadTilingData(int64_t rowOfFormerBlock, int64_t rowOfTailBlock,
                                                        int64_t rowFactor)
{
    int64_t rowLoopOfFormerBlock = Ops::Base::CeilDiv(rowOfFormerBlock, rowFactor);
    rowFactor = Ops::Base::CeilDiv(rowOfFormerBlock, rowLoopOfFormerBlock);
    int64_t rowLoopOfTailBlock = Ops::Base::CeilDiv(rowOfTailBlock, rowFactor);
    int64_t tailRowFactorOfFormerBlock = rowOfFormerBlock - (rowLoopOfFormerBlock - 1) * rowFactor;
    int64_t tailRowFactorOfTailBlock = rowOfTailBlock - (rowLoopOfTailBlock - 1) * rowFactor;
    tilingData->rowLoopOfFormerBlock = rowLoopOfFormerBlock;
    tilingData->rowLoopOfTailBlock = rowLoopOfTailBlock;
    tilingData->rowFactor = rowFactor;
    tilingData->constExpertRangeFactor = std::min(constExpertRangeNum, rowFactor);
    tilingData->tailRowFactorOfFormerBlock = tailRowFactorOfFormerBlock;
    tilingData->tailRowFactorOfTailBlock = tailRowFactorOfTailBlock;
    tilingData->hLoop = 1;
    tilingData->hFactor = h;
    tilingData->tailHFactor = h;
    tilingData->kLoop = k;
    tilingData->kFactor = 1;
    tilingData->tailKFactor = 1;
    tilingData->activeNum = dim0OfExpandedX;

    tilingData->zeroExpertStart = zeroExpertStart;
    tilingData->zeroExpertEnd = zeroExpertEnd;
    tilingData->copyExpertStart = copyExpertStart;
    tilingData->copyExpertEnd = copyExpertEnd;
    tilingData->constantExpertStart = constantExpertStart;
    tilingData->constantExpertEnd = constantExpertEnd;
    tilingData->constExpertRangeNum = constExpertRangeNum;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoOpTilingHif4RowKHFullLoad(int64_t rowOfFormerBlock,
                                                                         int64_t rowOfTailBlock)
{
    // expandedX 与反量化 scale 按实际物理行数整块常驻 UB（单 buffer），见 IsHif4RowKHFullLoad
    // 字节数已在 CheckQuantizedSupport 中带溢出检查地算好，这里只做对齐
    const int64_t expandedXAlignedByte =
        Ops::Base::CeilDiv(hif4ExpandedXBytes_, static_cast<int64_t>(blockSize_)) * blockSize_;
    const int64_t eHAlignedByte = Ops::Base::CeilDiv(hif4BiasBytes_, static_cast<int64_t>(blockSize_)) * blockSize_;
    int64_t hasBiasvalue = hasBias_ ? eHAlignedByte : 0;
    const int64_t scalesAlignedByte =
        Ops::Base::CeilDiv(hif4ScaleBytes_, static_cast<int64_t>(blockSize_)) * blockSize_;
    // RowKHFullLoad 逐路处理，路由权重只缓存 1 个槽位（单缓冲）；路由元信息的缓冲区同样不随行批次翻倍
    int64_t ubSizeRemained = (ubSize_ - expandedXAlignedByte - hasBiasvalue - scalesAlignedByte -
                              GetHif4RouteWeightBytes(1) - GetHif4RouteMetaBytes()) /
                             DOUBLE_BUFFER;
    int64_t rowFactor = CalcRowFactor(ubSizeRemained, false);
    SetFullLoadTilingData(rowOfFormerBlock, rowOfTailBlock, rowFactor);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoOpTilingRowKHFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock)
{
    int64_t expandedXAlignedByte;
    if (dropPadMode == DROP_LESS_COL || dropPadMode == DROP_LESS_ROW) {
        expandedXAlignedByte =
            Ops::Base::CeilDiv(static_cast<uint64_t>(row * k * h * dtypeSize), blockSize_) * blockSize_;
    } else {
        expandedXAlignedByte =
            Ops::Base::CeilDiv(static_cast<uint64_t>(e * c * h * dtypeSize), blockSize_) * blockSize_;
    }
    int64_t eHAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(e * h * dtypeSize), blockSize_) * blockSize_;
    int64_t hasBiasvalue = hasBias_ ? eHAlignedByte : 0;
    int64_t ubSizeRemained = (ubSize_ - expandedXAlignedByte - hasBiasvalue) / DOUBLE_BUFFER;
    int64_t rowFactor = CalcRowFactor(ubSizeRemained, true);
    SetFullLoadTilingData(rowOfFormerBlock, rowOfTailBlock, rowFactor);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoOpTilingKHFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock)
{
    int64_t rowFactor = 1;
    if (k <= BATCH_COPY_EXPERT_NUM) {
        int64_t ubSizeRemained = ubSize_ / DOUBLE_BUFFER;
        rowFactor = CalcRowFactorForKHFullLoad(ubSizeRemained, true);
    } else {
        int64_t kHAlignedByte = k * hAligned * dtypeSize;
        int64_t hasBiasvalue = hasBias_ ? kHAlignedByte : 0;
        int64_t ubSizeRemained = ubSize_ / DOUBLE_BUFFER - kHAlignedByte - hasBiasvalue;
        rowFactor = CalcRowFactor(ubSizeRemained, true);
    }
    SetFullLoadTilingData(rowOfFormerBlock, rowOfTailBlock, rowFactor);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoOpTilingHif4HFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock)
{
    int64_t expandedXAndBiasSize = h / NUM_FP4_IN_BYTE + static_cast<int64_t>(hasBias_) * h * SIZEOF_B16 +
                                   Ops::Base::CeilAlign(static_cast<int64_t>(h / HIF4_BLOCK_SIZE * sizeof(uint32_t)),
                                                        static_cast<int64_t>(blockSize_));
    int64_t kFactor = ubSize_ / DOUBLE_BUFFER / expandedXAndBiasSize;
    int64_t upper = kFactor;
    int64_t lower = 1;
    // 路由元信息的缓冲区为单缓冲，不随行批次翻倍，先从 UB 总量中扣除
    const int64_t ubSizeForRoutes = ubSize_ - GetHif4RouteMetaBytes();
    // HFullLoad 一批处理 kFactor 路，路由权重缓存 kFactor 个槽位（单缓冲，不随行批次翻倍）
    while (upper - lower > 1) {
        int64_t mid = (lower + upper) / TWO;
        int64_t useUbSize = mid * expandedXAndBiasSize + GetHif4RouteWeightBytes(mid) + RowsHSize(1, false);
        if (useUbSize > ubSizeForRoutes / DOUBLE_BUFFER) {
            upper = mid;
        } else {
            lower = mid;
        }
    }
    kFactor = lower;

    int64_t kLoop = Ops::Base::CeilDiv(k, kFactor);
    kFactor = Ops::Base::CeilDiv(k, kLoop);
    int64_t tailKFactor = k - (kLoop - 1) * kFactor;

    int64_t ubSizeRemained =
        (ubSizeForRoutes - GetHif4RouteWeightBytes(kFactor)) / DOUBLE_BUFFER - kFactor * expandedXAndBiasSize;
    int64_t rowFactor = CalcRowFactor(ubSizeRemained, false);
    SetFullLoadTilingData(rowOfFormerBlock, rowOfTailBlock, rowFactor);
    tilingData->kLoop = kLoop;
    tilingData->kFactor = kFactor;
    tilingData->tailKFactor = tailKFactor;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoOpTilingHFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock)
{
    int64_t expandedXAndBiasSize = (1 /* expanded_x */ + static_cast<int64_t>(hasBias_)) * hAligned * dtypeSize;
    int64_t kFactor = ubSize_ / DOUBLE_BUFFER / expandedXAndBiasSize;
    int64_t upper = kFactor;
    int64_t lower = 1;
    int64_t blockSize = static_cast<int64_t>(blockSize_);
    while (upper - lower > 1) {
        int64_t mid = (lower + upper) / TWO;
        int64_t useUbSize = mid * expandedXAndBiasSize + Ops::Base::CeilDiv(mid * dtypeSize, blockSize) * blockSize +
                            RowsHSize(1, false);
        if (useUbSize > ubSize_ / DOUBLE_BUFFER) {
            upper = mid;
        } else {
            lower = mid;
        }
    }
    kFactor = lower;
    int64_t kLoop = Ops::Base::CeilDiv(k, kFactor);
    kFactor = Ops::Base::CeilDiv(k, kLoop);
    int64_t tailKFactor = k - (kLoop - 1) * kFactor;

    int64_t ubSizeRemained = ubSize_ / DOUBLE_BUFFER - kFactor * expandedXAndBiasSize -
                             Ops::Base::CeilDiv(kFactor * dtypeSize, blockSize) * blockSize;
    int64_t rowFactor = CalcRowFactor(ubSizeRemained, false);
    SetFullLoadTilingData(rowOfFormerBlock, rowOfTailBlock, rowFactor);
    tilingData->kLoop = kLoop;
    tilingData->kFactor = kFactor;
    tilingData->tailKFactor = tailKFactor;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoOpTilingHif4SplitH(int64_t rowOfFormerBlock, int64_t rowOfTailBlock)
{
    // 缓冲区与 hif4_h_partial_load.h 的分配一一对应，均为单缓冲。片宽内每个 64 元素组占用：
    //   x1、x2、y、bias（传入时各有一个）：HIF4_BLOCK_SIZE 个 BF16；
    //   expandedX：HIF4_BLOCK_SIZE / NUM_FP4_IN_BYTE 字节；
    //   scale：sizeof(uint32_t) 字节，整片按 blockSize_ 对齐，因此下面预留一个对齐单位。
    // 路由权重逐路处理，只缓存 1 个槽位，作为固定开销先扣除。
    // 末尾的 1 对应 y 的缓冲区
    const int64_t bf16Buffers =
        static_cast<int64_t>(hasX1_) + static_cast<int64_t>(hasX2_) + static_cast<int64_t>(hasBias_) + 1;
    const int64_t bytesPerGroup = bf16Buffers * static_cast<int64_t>(HIF4_BLOCK_SIZE) * SIZEOF_B16 +
                                  static_cast<int64_t>(HIF4_BLOCK_SIZE / NUM_FP4_IN_BYTE) +
                                  static_cast<int64_t>(sizeof(uint32_t));
    const int64_t available =
        ubSize_ - GetHif4RouteWeightBytes(1) - GetHif4RouteMetaBytes() - static_cast<int64_t>(blockSize_);
    // HIFLOAT4 每 HIF4_BLOCK_SIZE 个元素共用一个 scale，切片的起点和长度都必须落在 64 元素组的边界上，
    // 否则从第二片起会落在某个组的中间，scale 与数据错位。因此按 UB 容量确定一片能放下的完整组数，以组为单位切分。
    const int64_t hGroups = h / HIF4_BLOCK_SIZE;
    const int64_t groupsPerSlice = available / bytesPerGroup;
    OP_CHECK_IF(groupsPerSlice <= 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "h", std::to_string(h).c_str(),
                    "HIFLOAT4 SplitH cannot hold one 64-element group in UB under hif4 dequantize mode."),
                return ge::GRAPH_FAILED);

    int64_t hLoop = Ops::Base::CeilDiv(hGroups, groupsPerSlice);
    const int64_t hFactor = Ops::Base::CeilDiv(hGroups, hLoop) * static_cast<int64_t>(HIF4_BLOCK_SIZE);
    int64_t tailHFactor = h - (hLoop - 1) * hFactor;
    tilingData->rowLoopOfFormerBlock = rowOfFormerBlock;
    tilingData->rowLoopOfTailBlock = rowOfTailBlock;
    tilingData->rowFactor = 1;
    tilingData->tailRowFactorOfFormerBlock = rowOfFormerBlock;
    tilingData->tailRowFactorOfTailBlock = rowOfTailBlock;
    tilingData->hLoop = hLoop;
    tilingData->hFactor = hFactor;
    tilingData->tailHFactor = tailHFactor;
    tilingData->activeNum = dim0OfExpandedX;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoOpTilingSplitH(int64_t rowOfFormerBlock, int64_t rowOfTailBlock)
{
    int64_t actualInputNum = INPUT_BUFFER_NUM - static_cast<int64_t>(!hasX1_) - static_cast<int64_t>(!hasX2_) -
                             static_cast<int64_t>(!hasBias_) - static_cast<int64_t>(!hasX_) -
                             static_cast<int64_t>(!hasConstantExpert_) * CONST_EXPERT_BUFFER_NUM;
    int64_t totalBufferNum = actualInputNum + OUTPUT_BUFFER_NUM + (dtype != ge::DataType::DT_FLOAT ? 1 : 0);
    int64_t hFactor = ubSize_ / DOUBLE_BUFFER / dtypeSize / totalBufferNum;
    int64_t hLoop = Ops::Base::CeilDiv(h, hFactor);
    hFactor = Ops::Base::CeilDiv(h, hLoop);
    int64_t tailHFactor = h - (hLoop - 1) * hFactor;
    tilingData->rowLoopOfFormerBlock = rowOfFormerBlock;
    tilingData->rowLoopOfTailBlock = rowOfTailBlock;
    tilingData->rowFactor = 1;
    tilingData->tailRowFactorOfFormerBlock = rowOfFormerBlock;
    tilingData->tailRowFactorOfTailBlock = rowOfTailBlock;
    tilingData->hLoop = hLoop;
    tilingData->hFactor = hFactor;
    tilingData->tailHFactor = tailHFactor;
    tilingData->activeNum = dim0OfExpandedX;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::DoOpTilingHif4KHFullLoad(int64_t rowOfFormerBlock, int64_t rowOfTailBlock)
{
    // expandedX、scales、bias 每次小循环都搬运一次k行
    int64_t expandedXLen = k * h / 2; // fp4的字节数是元素个数除以2，且这里h是64的整数倍可以直接整除
    int64_t scalesLenAligned =
        k * Ops::Base::CeilAlign(static_cast<int64_t>(h / 64 * sizeof(uint32_t)), static_cast<int64_t>(blockSize_));
    int64_t biasLen = hasBias_ ? k * h * SIZEOF_B16 : 0;
    // x1、x2、y 每次ub大循环搬运一次rowFactor行
    // KHFullLoad 一次装入全部 K 路，路由权重缓存 K 个槽位（单缓冲，不随行批次翻倍）
    int64_t ubSizeRemained = (ubSize_ - GetHif4RouteWeightBytes(k) - GetHif4RouteMetaBytes()) / DOUBLE_BUFFER -
                             expandedXLen - scalesLenAligned - biasLen;
    int64_t rowFactor = CalcRowFactor(ubSizeRemained, false);

    SetFullLoadTilingData(rowOfFormerBlock, rowOfTailBlock, rowFactor);
    return ge::GRAPH_SUCCESS;
}

void MoeFinalizeRoutingV2Regbase::PrintTilingData()
{
    OP_LOGI(context_->GetNodeName(),
            "MoeFinalizeRoutingV2 tiling data: numBlocks[%ld] row[%ld] e[%ld] c[%ld] h[%ld] hAligned[%ld] k[%ld]"
            "rowOfFormerBlock[%ld] rowOfTailBlock[%ld] rowLoopOfFormerBlock[%ld] rowLoopOfTailBlock[%ld] "
            "rowFactor[%ld] tailRowFactorOfFormerBlock[%ld] tailRowFactorOfTailBlock[%ld] "
            "hLoop[%ld] hFactor[%ld] tailHFactor[%ld] zeroExpertStart[%ld] zeroExpertEnd[%ld] copyExpertStart[%ld] "
            "copyExpertEnd[%ld] constantExpertStart[%ld] constantExpertEnd[%ld] constExpertRangeNum[%ld]",
            usedCoreNum_, tilingData->row, tilingData->e, tilingData->c, tilingData->h, tilingData->hAligned,
            tilingData->k, tilingData->rowOfFormerBlock, tilingData->rowOfTailBlock, tilingData->rowLoopOfFormerBlock,
            tilingData->rowLoopOfTailBlock, tilingData->rowFactor, tilingData->tailRowFactorOfFormerBlock,
            tilingData->tailRowFactorOfTailBlock, tilingData->hLoop, tilingData->hFactor, tilingData->tailHFactor,
            tilingData->zeroExpertStart, tilingData->zeroExpertEnd, tilingData->copyExpertStart,
            tilingData->copyExpertEnd, tilingData->constantExpertStart, tilingData->constantExpertEnd,
            tilingData->constExpertRangeNum);
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CalcOpTiling()
{
    if (isMx4Dequant_) {
        return TileMx4();
    }

    int64_t rowPerCore = Ops::Base::CeilDiv(row, static_cast<int64_t>(coreNum_));
    usedCoreNum_ = std::min(Ops::Base::CeilDiv(row, rowPerCore), static_cast<int64_t>(coreNum_));
    int64_t rowOfTailBlock = row - (usedCoreNum_ - 1) * rowPerCore;

    tilingData = context_->GetTilingData<MoeFinalizeRoutingV2RegbaseTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);

    tilingData->row = row;
    tilingData->e = e;
    tilingData->c = c;
    tilingData->h = h;
    tilingData->hAligned = hAligned;
    tilingData->k = k;
    tilingData->rowOfFormerBlock = rowPerCore;
    tilingData->rowOfTailBlock = rowOfTailBlock;

    tilingData->zeroExpertStart = zeroExpertStart;
    tilingData->zeroExpertEnd = zeroExpertEnd;
    tilingData->copyExpertStart = copyExpertStart;
    tilingData->copyExpertEnd = copyExpertEnd;
    tilingData->constantExpertStart = constantExpertStart;
    tilingData->constantExpertEnd = constantExpertEnd;

    // 切分
    ge::graphStatus ret;
    // 适配hif4
    if (isHif4Dequant_) {
        if (isHif4RowKHFullLoad_) {
            ret = DoOpTilingHif4RowKHFullLoad(rowPerCore, rowOfTailBlock);
        } else if (isHif4KHFullLoad_) {
            ret = DoOpTilingHif4KHFullLoad(rowPerCore, rowOfTailBlock);
        } else if (isHif4HFullLoad_) {
            ret = DoOpTilingHif4HFullLoad(rowPerCore, rowOfTailBlock);
        } else {
            ret = DoOpTilingHif4SplitH(rowPerCore, rowOfTailBlock);
        }
    } else if (isMx8Dequant_) {
        // 适配MXFP8：与hif4相同的策略选择顺序
        if (isMx8RowKHFullLoad_) {
            ret = DoOpTilingMx8RowKHFullLoad(rowPerCore, rowOfTailBlock);
        } else if (isMx8KHFullLoad_) {
            ret = DoOpTilingMx8KHFullLoad(rowPerCore, rowOfTailBlock);
        } else if (isMx8HFullLoad_) {
            ret = DoOpTilingMx8HFullLoad(rowPerCore, rowOfTailBlock);
        } else {
            ret = DoOpTilingMx8SplitH(rowPerCore, rowOfTailBlock);
        }
    } else {
        if (rowKHFullLoad_) {
            ret = DoOpTilingRowKHFullLoad(rowPerCore, rowOfTailBlock);
        } else if (kHFullLoad_) {
            ret = DoOpTilingKHFullLoad(rowPerCore, rowOfTailBlock);
        } else if (hFullLoad_) {
            ret = DoOpTilingHFullLoad(rowPerCore, rowOfTailBlock);
        } else {
            ret = DoOpTilingSplitH(rowPerCore, rowOfTailBlock);
        }
    }

    OP_CHECK_IF(
        ret != ge::GRAPH_SUCCESS,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "tiling", "GRAPH_FAILED", "failed to do tiling"),
        return ge::GRAPH_FAILED);
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

bool MoeFinalizeRoutingV2Regbase::IsHif4KHFullLoad()
{
    hAligned = h;                     // hif4模式要求h是64的倍数，因此hAligned天然等于h
    int64_t expandedXLen = k * h / 2; // fp4的字节数是元素个数除以2，且这里h是64的整数倍可以直接整除
    // scales在kernel里翻译成uint32_t来按字节提取，且需要手动对齐到UB
    int64_t scalesLenAligned =
        k * Ops::Base::CeilAlign(static_cast<int64_t>(h / 64 * sizeof(uint32_t)), static_cast<int64_t>(blockSize_));
    int64_t oneRowLen = h * SIZEOF_B16;
    int64_t biasLen = hasBias_ ? k * oneRowLen : 0;
    int64_t x1Len = hasX1_ ? oneRowLen : 0;
    int64_t x2Len = hasX2_ ? oneRowLen : 0;
    int64_t yLen = oneRowLen;
    // 路由权重缓存 K 个槽位，单缓冲，不计入双缓冲；路由元信息的缓冲区同样是单缓冲
    int64_t totalLenBytes = DOUBLE_BUFFER * (expandedXLen + scalesLenAligned + biasLen + x1Len + x2Len + yLen) +
                            GetHif4RouteWeightBytes(k) + GetHif4RouteMetaBytes();
    return totalLenBytes <= ubSize_;
}

bool MoeFinalizeRoutingV2Regbase::IsHif4RowKHFullLoad()
{
    // expandedX 与反量化 scale 均按实际物理行数整块常驻 UB：dropless 2D 时为 dim0（可小于 NUM_ROWS*K），
    // drop/pad 3D 时为 E*C，与 kernel 的寻址一致。
    // 字节数已在 CheckQuantizedSupport 中带溢出检查地算好，这里只做对齐
    const int64_t expandedXAlignedByte =
        Ops::Base::CeilDiv(hif4ExpandedXBytes_, static_cast<int64_t>(blockSize_)) * blockSize_;
    const int64_t eHAlignedByte = Ops::Base::CeilDiv(hif4BiasBytes_, static_cast<int64_t>(blockSize_)) * blockSize_;
    // scale 与 expandedX 按物理行对齐，形状为 (R, H/64)，整块常驻 UB（单 buffer）
    const int64_t scalesAlignedByte =
        Ops::Base::CeilDiv(hif4ScaleBytes_, static_cast<int64_t>(blockSize_)) * blockSize_;
    int64_t hAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(h * SIZEOF_B16), blockSize_) * blockSize_;
    hAligned = hAlignedByte / SIZEOF_B16;
    int64_t hAligned32Byte = Ops::Base::CeilDiv(static_cast<uint64_t>(h * sizeof(float)), blockSize_) * blockSize_;
    int64_t hasBiasvalue = hasBias_ ? eHAlignedByte : 0;
    int64_t totalSize = expandedXAlignedByte + hasBiasvalue + scalesAlignedByte +
                        DOUBLE_BUFFER * ((static_cast<int64_t>(hasX1_) + static_cast<int64_t>(hasX2_)) * hAlignedByte +
                                         hAligned32Byte * OUTPUT_BUFFER_NUM) +
                        GetHif4RouteWeightBytes(1) + // 逐路处理，路由权重缓存 1 个槽位（单缓冲）
                        GetHif4RouteMetaBytes();     // 路由元信息的缓冲区，单缓冲
    return totalSize <= ubSize_;
}

bool MoeFinalizeRoutingV2Regbase::IsRowKHFullLoad()
{
    int64_t expandedXAlignedByte;
    if (dropPadMode == DROP_LESS_COL || dropPadMode == DROP_LESS_ROW) {
        expandedXAlignedByte =
            Ops::Base::CeilDiv(static_cast<uint64_t>(row * k * h * dtypeSize), blockSize_) * blockSize_;
    } else {
        expandedXAlignedByte =
            Ops::Base::CeilDiv(static_cast<uint64_t>(e * c * h * dtypeSize), blockSize_) * blockSize_;
    }
    int64_t eHAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(e * h * dtypeSize), blockSize_) * blockSize_;
    int64_t scalesAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(k * scaleDtypeSize), blockSize_) * blockSize_;
    int64_t hAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(h * dtypeSize), blockSize_) * blockSize_;
    hAligned = hAlignedByte / dtypeSize;
    int64_t hAligned32Byte = Ops::Base::CeilDiv(static_cast<uint64_t>(h * sizeof(float)), blockSize_) * blockSize_;
    int64_t hasBiasvalue = hasBias_ ? eHAlignedByte : 0;
    int64_t hasScalevalue = hasScales_ ? scalesAlignedByte : 0;
    int64_t totalSize =
        expandedXAlignedByte + hasBiasvalue +
        DOUBLE_BUFFER * (hasScalevalue +
                         (static_cast<int64_t>(hasX1_) + static_cast<int64_t>(hasX2_) + static_cast<int64_t>(hasX_) +
                          static_cast<int64_t>(hasConstantExpert_) * CONST_EXPERT_BUFFER_NUM) *
                             hAlignedByte +
                         hAligned32Byte * OUTPUT_BUFFER_NUM);

    return totalSize <= ubSize_;
}

bool MoeFinalizeRoutingV2Regbase::IsKHFullLoad()
{
    int64_t scalesAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(k * scaleDtypeSize), blockSize_) * blockSize_;
    int64_t hAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(h * dtypeSize), blockSize_) * blockSize_;
    hAligned = hAlignedByte / dtypeSize;
    int64_t kHAlignedByte = k * hAligned * dtypeSize;
    int64_t hAligned32Byte = Ops::Base::CeilDiv(static_cast<uint64_t>(h * sizeof(float)), blockSize_) * blockSize_;
    int64_t hasBiasvalue = hasBias_ ? kHAlignedByte : 0;
    int64_t hasScalevalue = hasScales_ ? scalesAlignedByte : 0;
    int64_t expandedRowIdxAlignedByte =
        Ops::Base::CeilDiv(static_cast<uint64_t>(k * sizeof(int32_t)), blockSize_) * blockSize_;
    int64_t hasExpandedRowIdxValue = k == 1 ? expandedRowIdxAlignedByte : 0;
    int64_t expertIdxAlignedByte =
        Ops::Base::CeilDiv(static_cast<uint64_t>(k * sizeof(int32_t)), blockSize_) * blockSize_;
    bool hasExpertIdx = context_->GetOptionalInputDesc(EXPERTIDX_IDX) != nullptr;
    int64_t hasExpertIdxValue = (hasExpertIdx && k == 1) ? expertIdxAlignedByte : 0;
    int64_t totalSize =
        DOUBLE_BUFFER * (kHAlignedByte + hasBiasvalue + hasScalevalue + hasExpandedRowIdxValue + hasExpertIdxValue +
                         (static_cast<int64_t>(hasX1_) + static_cast<int64_t>(hasX2_) + static_cast<int64_t>(hasX_) +
                          static_cast<int64_t>(hasConstantExpert_) * CONST_EXPERT_BUFFER_NUM) *
                             hAlignedByte +
                         hAligned32Byte * OUTPUT_BUFFER_NUM);

    return totalSize <= ubSize_;
}

bool MoeFinalizeRoutingV2Regbase::IsHif4HFullLoad()
{
    hAligned = h;                               // hif4模式要求h是64的倍数，因此hAligned天然等于h
    int64_t expandedXLen = h / NUM_FP4_IN_BYTE; // fp4的字节数是元素个数除以2，且这里h是64的整数倍可以直接整除
    // scales在kernel里翻译成uint32_t来按字节提取，且需要手动对齐到UB
    int64_t scalesLenAligned = Ops::Base::CeilAlign(static_cast<int64_t>(h / HIF4_BLOCK_SIZE * sizeof(uint32_t)),
                                                    static_cast<int64_t>(blockSize_));
    int64_t oneRowLen = h * SIZEOF_B16;
    int64_t biasLen = hasBias_ ? oneRowLen : 0;
    int64_t x1Len = hasX1_ ? oneRowLen : 0;
    int64_t x2Len = hasX2_ ? oneRowLen : 0;
    int64_t yLen = oneRowLen;
    // 可行性按最小的 kFactor=1 评估，此时路由权重缓存 1 个槽位（单缓冲）；kFactor>1 时
    // 由 DoOpTilingHif4HFullLoad 的预算覆盖。路由权重缓存 1 个槽位，路由元信息缓冲区为单缓冲，都不随行批次翻倍
    int64_t totalLenBytes = DOUBLE_BUFFER * (expandedXLen + scalesLenAligned + biasLen + x1Len + x2Len + yLen) +
                            GetHif4RouteWeightBytes(1) + GetHif4RouteMetaBytes();
    return totalLenBytes <= ubSize_;
}

// MXFP8 / HIFLOAT4 反量化 scale 的物理行数，由 GetRequiredInputInfo 解析（带溢出检查）
int64_t MoeFinalizeRoutingV2Regbase::GetMx8ActiveNum() const
{
    return activeNum_;
}

int64_t MoeFinalizeRoutingV2Regbase::GetMx8HAligned() const
{
    return Ops::Base::CeilDiv(h, static_cast<int64_t>(MX8_SCALE_BLOCK_SIZE)) * MX8_SCALE_BLOCK_SIZE;
}

int64_t MoeFinalizeRoutingV2Regbase::GetMx8RouteWeightBytes(int64_t slots) const
{
    if (!hasRoutingWeights_ || slots <= 0) {
        return 0;
    }
    return Ops::Base::CeilAlign(slots * static_cast<int64_t>(sizeof(float)), static_cast<int64_t>(blockSize_));
}

// HIFLOAT4 的 BF16 路由权重在 kernel 中按槽位常驻 UB：单缓冲，不随行批次翻倍，也不随 rowFactor 变化。
// slots 为该加载策略同时缓存的权重个数，各策略不同：
//   SplitH（hif4_h_partial_load.h）与 RowKHFullLoad（hif4_row_k_h_full_load.h）：逐路处理，1 个槽位；
//   HFullLoad（hif4_h_full_load.h）：一批处理 kFactor 路，kFactor 个槽位；
//   KHFullLoad（hif4_k_h_full_load.h）：一次装入全部 K 路，K 个槽位。
int64_t MoeFinalizeRoutingV2Regbase::GetHif4RouteWeightBytes(int64_t slots) const
{
    if (!hasRoutingWeights_ || slots <= 0) {
        return 0;
    }
    return Ops::Base::CeilAlign(slots * static_cast<int64_t>(sizeof(uint16_t)), static_cast<int64_t>(blockSize_));
}

// HIFLOAT4 的路由元信息（物理行号、专家号、路由权重）由 kernel 按窗口用 DataCopyPad 批量搬入 UB，不再逐条路由
// 读取 GM。缓冲区在 Init 中按固定容量 HIF4_ROUTE_META_CAP_ELEMS 申请：物理行号一个数组；传入 bias 时有专家号
// 数组；传入路由权重时有路由权重数组。各策略的 UB 预算都需要扣除这部分，与 kernel 的实际分配一致。
int64_t MoeFinalizeRoutingV2Regbase::GetHif4RouteMetaBytes() const
{
    const int64_t block = static_cast<int64_t>(blockSize_);
    int64_t bytes = Ops::Base::CeilAlign(HIF4_ROUTE_META_CAP_ELEMS * static_cast<int64_t>(sizeof(int32_t)), block);
    if (hasBias_) {
        // 传入 bias 时必须同时传入 expert_idx，见 CheckQuantizedSupport
        bytes += Ops::Base::CeilAlign(HIF4_ROUTE_META_CAP_ELEMS * static_cast<int64_t>(sizeof(int32_t)), block);
    }
    if (hasRoutingWeights_) {
        bytes += Ops::Base::CeilAlign(HIF4_ROUTE_META_CAP_ELEMS * static_cast<int64_t>(sizeof(uint16_t)), block);
    }
    return bytes;
}

bool MoeFinalizeRoutingV2Regbase::IsMx8RowKHFullLoad()
{
    // 整块驻留策略按连续布局寻址每行（行基址 = r*H 字节），H 非 32 倍数时行基址不满足
    // 32B 对齐，该策略不可用；非对齐 H 回退到按路由对齐槽位的 KH/HFull/SplitH 策略。
    if (h % MX8_SCALE_BLOCK_SIZE != 0) {
        return false;
    }
    hAligned = h;
    // 搬运按实际物理行数 activeNum 计算：dropless 2D 时 dim0 可小于 NUM_ROWS*K，
    // 按 NUM_ROWS*K 申请会读过输入末尾。
    const int64_t activeNum = GetMx8ActiveNum();
    int64_t expandedXAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(activeNum * h), blockSize_) * blockSize_;
    int64_t eHAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(e * h * SIZEOF_B16), blockSize_) * blockSize_;
    int64_t scaleRowAligned = Ops::Base::CeilAlign(GetMx8ScaleStride(h), static_cast<int64_t>(blockSize_));
    // scale 与 expandedX 物理行对应，整块常驻 UB（单 buffer，见 DoOpTilingMx8RowKHFullLoad）。
    int64_t scalesAlignedByte =
        Ops::Base::CeilDiv(static_cast<uint64_t>(activeNum * scaleRowAligned), blockSize_) * blockSize_;
    int64_t hAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(h * SIZEOF_B16), blockSize_) * blockSize_;
    int64_t hAligned32Byte = Ops::Base::CeilDiv(static_cast<uint64_t>(h * sizeof(float)), blockSize_) * blockSize_;
    int64_t hasBiasvalue = hasBias_ ? eHAlignedByte : 0;
    // 逐路处理，路由权重只需 1 个槽位，且为常驻缓存（不随行批次翻倍）。
    int64_t routeWeightBytes = GetMx8RouteWeightBytes(1);
    int64_t scratchLen = Ops::Base::CeilAlign(GetMx8ScratchBytes(h), static_cast<int64_t>(blockSize_));
    int64_t totalSize = expandedXAlignedByte + scalesAlignedByte + hasBiasvalue + scratchLen + routeWeightBytes +
                        DOUBLE_BUFFER * ((static_cast<int64_t>(hasX1_) + static_cast<int64_t>(hasX2_)) * hAlignedByte +
                                         hAligned32Byte * OUTPUT_BUFFER_NUM);
    return totalSize <= ubSize_;
}

bool MoeFinalizeRoutingV2Regbase::IsMx8KHFullLoad()
{
    // 补齐范式（参考 IsHFullLoad）：路由槽位（expandedX/bias/scratch）按 hAligned，
    // 行批量（x1/x2/y）按真实 H；GM 搬运始终按真实 H。
    hAligned = GetMx8HAligned();
    int64_t scaleRowAligned = Ops::Base::CeilAlign(GetMx8ScaleStride(h), static_cast<int64_t>(blockSize_));
    int64_t expandedXLen = k * hAligned; // expandedX为1B/元素，槽位按对齐宽度
    int64_t scalesLenAligned = k * scaleRowAligned;
    int64_t oneRowLenBf16 = h * SIZEOF_B16;
    int64_t oneRowLenF32 = h * static_cast<int64_t>(sizeof(float));
    int64_t biasLen = hasBias_ ? k * hAligned * SIZEOF_B16 : 0;
    int64_t x1Len = hasX1_ ? oneRowLenBf16 : 0;
    int64_t x2Len = hasX2_ ? oneRowLenBf16 : 0;
    int64_t scratchLen = Ops::Base::CeilAlign(GetMx8ScratchBytes(hAligned), static_cast<int64_t>(blockSize_));
    // 逐行处理全部 K 路，路由权重需要 K 个槽位，常驻缓存不翻倍。
    int64_t routeWeightBytes = GetMx8RouteWeightBytes(k);
    int64_t totalLenBytes = DOUBLE_BUFFER * (expandedXLen + scalesLenAligned + biasLen + x1Len + x2Len + oneRowLenF32) +
                            scratchLen + routeWeightBytes;
    return totalLenBytes <= ubSize_;
}

bool MoeFinalizeRoutingV2Regbase::IsMx8HFullLoad()
{
    // 补齐范式（参考 IsHFullLoad）：路由槽位（expandedX/bias/scratch）按 hAligned，
    // 行批量（x1/x2/y）按真实 H；GM 搬运始终按真实 H。
    hAligned = GetMx8HAligned();
    int64_t scaleRowAligned = Ops::Base::CeilAlign(GetMx8ScaleStride(h), static_cast<int64_t>(blockSize_));
    int64_t expandedXLen = hAligned;
    int64_t oneRowLenBf16 = h * SIZEOF_B16;
    int64_t oneRowLenF32 = h * static_cast<int64_t>(sizeof(float));
    int64_t biasLen = hasBias_ ? hAligned * SIZEOF_B16 : 0;
    int64_t x1Len = hasX1_ ? oneRowLenBf16 : 0;
    int64_t x2Len = hasX2_ ? oneRowLenBf16 : 0;
    int64_t scratchLen = Ops::Base::CeilAlign(GetMx8ScratchBytes(hAligned), static_cast<int64_t>(blockSize_));
    // 可行性按最小 kFactor=1 评估；kFactor>1 时由 DoOpTilingMx8HFullLoad 的二分预算覆盖。
    int64_t routeWeightBytes = GetMx8RouteWeightBytes(1);
    int64_t totalLenBytes = DOUBLE_BUFFER * (expandedXLen + scaleRowAligned + biasLen + x1Len + x2Len + oneRowLenF32) +
                            scratchLen + routeWeightBytes;
    return totalLenBytes <= ubSize_;
}

bool MoeFinalizeRoutingV2Regbase::IsHFullLoad()
{
    int64_t oneKAlignedByte = static_cast<int64_t>(blockSize_);
    int64_t hAlignedByte = Ops::Base::CeilDiv(static_cast<uint64_t>(h * dtypeSize), blockSize_) * blockSize_;
    hAligned = hAlignedByte / dtypeSize;
    int64_t hAligned32Byte = Ops::Base::CeilDiv(static_cast<uint64_t>(h * sizeof(float)), blockSize_) * blockSize_;
    int64_t actualInputNum = INPUT_BUFFER_NUM - static_cast<int64_t>(!hasX1_) - static_cast<int64_t>(!hasX2_) -
                             static_cast<int64_t>(!hasBias_) - static_cast<int64_t>(!hasX_) -
                             static_cast<int64_t>(!hasConstantExpert_) * CONST_EXPERT_BUFFER_NUM;
    int64_t hasScalevalue = hasScales_ ? oneKAlignedByte : 0;
    int64_t totalSize =
        DOUBLE_BUFFER * (hAlignedByte * actualInputNum + hasScalevalue + hAligned32Byte * OUTPUT_BUFFER_NUM);

    return totalSize <= ubSize_;
}

bool MoeFinalizeRoutingV2Regbase::IsCapable()
{
    if (!Ops::Transformer::OpTiling::IsRegbaseSocVersion(context_)) {
        return false;
    }
    if (isMx4Dequant_) {
        return true;
    }
    // 适配hif4
    else if (isHif4Dequant_) {
        isHif4RowKHFullLoad_ = IsHif4RowKHFullLoad();
        if (isHif4RowKHFullLoad_) {
            return true;
        }
        isHif4KHFullLoad_ = IsHif4KHFullLoad();
        if (isHif4KHFullLoad_) {
            return true;
        }
        isHif4HFullLoad_ = IsHif4HFullLoad();
        if (isHif4HFullLoad_) {
            return true;
        }
        return true;
    }
    // 适配MXFP8：与hif4相同的策略选择顺序
    else if (isMx8Dequant_) {
        isMx8RowKHFullLoad_ = IsMx8RowKHFullLoad();
        isMx8KHFullLoad_ = IsMx8KHFullLoad();
        isMx8HFullLoad_ = IsMx8HFullLoad();
        return true;
    }

    // IsRowKHFullLoad（全维度）→ IsKHFullLoad（K-H 维度）→ IsHFullLoad（仅 H 维度），粒度由粗到细，适配不同 MoE
    // 子任务；
    rowKHFullLoad_ = IsRowKHFullLoad();
    if (rowKHFullLoad_) {
        return true;
    }

    kHFullLoad_ = IsKHFullLoad();
    if (kHFullLoad_) {
        return true;
    }
    hFullLoad_ = IsHFullLoad();

    return true;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::CalcTilingKey()
{
    if (isMx4Dequant_) {
        tilingKey_ = mx4Key_ + dropPadMode * DROP_PAD_MODE_KEY_BASE;
        return ge::GRAPH_SUCCESS;
    }
    // 适配hif4
    else if (isHif4Dequant_) {
        // isHif4KHFullLoad_必须为True
        if (isHif4RowKHFullLoad_) {
            tilingKey_ = HIF4_FULL_LOAD_ROW_K_H_BASE_TILING_KEY;
        } else if (isHif4KHFullLoad_) {
            tilingKey_ = HIF4_FULL_LOAD_K_H_BASE_TILING_KEY;
        } else if (isHif4HFullLoad_) {
            tilingKey_ = HIF4_FULL_LOAD_H_BASE_TILING_KEY;
        } else {
            tilingKey_ = HIF4_FULL_LOAD_SPLIT_H_BASE_TILING_KEY;
        }
    } else if (isMx8Dequant_) {
        if (isMx8RowKHFullLoad_) {
            tilingKey_ = MX8_FULL_LOAD_ROW_K_H_BASE_TILING_KEY;
        } else if (isMx8KHFullLoad_) {
            tilingKey_ = MX8_FULL_LOAD_K_H_BASE_TILING_KEY;
        } else if (isMx8HFullLoad_) {
            tilingKey_ = MX8_FULL_LOAD_H_BASE_TILING_KEY;
        } else {
            tilingKey_ = MX8_FULL_LOAD_SPLIT_H_BASE_TILING_KEY;
        }
    } else {
        if (rowKHFullLoad_) {
            tilingKey_ = FULL_LOAD_ROW_K_H_BASE_TILING_KEY;
        } else if (kHFullLoad_) {
            tilingKey_ = FULL_LOAD_K_H_BASE_TILING_KEY;
        } else if (hFullLoad_) {
            tilingKey_ = FULL_LOAD_H_BASE_TILING_KEY;
        } else {
            tilingKey_ = SPLIT_H_BASE_TILING_KEY;
        }
    }

    if (dropPadMode == DROP_LESS_COL) {
        tilingKey_ += DROPLESS_COL_TILING_LEY;
    } else if (dropPadMode == DROP_LESS_ROW) {
        tilingKey_ += DROPLESS_ROW_TILING_LEY;
    } else if (dropPadMode == DROP_PAD_COL) {
        tilingKey_ += DROPPAD_COL_TILING_KEY;
    } else {
        tilingKey_ += DROPPAD_ROW_TILING_KEY;
    }

    tilingKey_ += scaleDtypeKey;
    OP_LOGI(context_->GetNodeName(), "MoeFinalizeRoutingV2 get tiling key: %lx", tilingKey_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MoeFinalizeRoutingV2Regbase::GetWorkspaceSize()
{
    workspaceSize_ = WORKSPACE_RESERVED;
    return ge::GRAPH_SUCCESS;
}

void MoeFinalizeRoutingV2Regbase::DoPostTiling()
{
    return;
}

REGISTER_OPS_TILING_TEMPLATE(MoeFinalizeRoutingV2, MoeFinalizeRoutingV2Regbase, 30000);

} // namespace optiling
