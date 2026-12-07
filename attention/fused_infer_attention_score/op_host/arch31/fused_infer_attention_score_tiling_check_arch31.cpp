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
 * \file fused_infer_attention_score_tiling_check_arch31.cpp
 * \brief arch31 (KirinX90 / Kirin9030) 专属 Tiling 检查实现
 */

#include "fused_infer_attention_score_tiling_check_arch31.h"
#include "../fused_infer_attention_score_tiling_index.h"
#include "err/ops_err.h"
#include "log/log.h"

using namespace ge;
namespace optiling {

namespace {
constexpr uint32_t ARCH31_D_LIMIT = 512;
constexpr uint32_t ARCH31_D_MIN = 16;
constexpr uint32_t ARCH31_D_FRAC = 16;
constexpr uint32_t ARCH31_SPARSE_MODE_NOMASK = 0;
constexpr uint32_t ARCH31_MASK_S2_ALIGN = 32;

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
} // namespace

ge::graphStatus CheckArch31Inputs(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 1. 检查 query 数据类型（仅FP16）
    auto queryDataType = context->GetInputDesc(0)->GetDataType();
    if (queryDataType != ge::DT_FLOAT16) {
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "arch31 only supports FP16 query, got dtype=%d",
                                    static_cast<int>(queryDataType));
        return ge::GRAPH_FAILED;
    }

    // 2. 属性读取
    auto attrs = context->GetAttrs();
    int64_t sparseMode = 0;
    std::string layout = "BNSD";
    uint32_t headsAttr = 0;
    uint32_t kvHeadsAttr = 0;
    if (attrs != nullptr) {
        auto sparseAttr = attrs->GetAttrPointer<int64_t>(ATTR_SPARSE_MODE_INDEX);
        if (sparseAttr != nullptr) {
            sparseMode = *sparseAttr;
        }
        auto layoutAttr = attrs->GetAttrPointer<char>(ATTR_INPUT_LAYOUT_INDEX);
        if (layoutAttr != nullptr) {
            layout = std::string(layoutAttr);
        }
        auto headsAttrPtr = attrs->GetAttrPointer<int32_t>(ATTR_N_INDEX);
        if (headsAttrPtr != nullptr) {
            headsAttr = static_cast<uint32_t>(*headsAttrPtr);
        }
        auto kvHeadsAttrPtr = attrs->GetAttrPointer<int32_t>(ATTR_NUM_KV_HEADS_INDEX);
        if (kvHeadsAttrPtr != nullptr) {
            kvHeadsAttr = static_cast<uint32_t>(*kvHeadsAttrPtr);
        }
    }

    // 3. 检查 layout 白名单 {BNSD, BSND, BSH}
    if (layout != "BNSD" && layout != "BSND" && layout != "BSH") {
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                    "arch31 layout=%s not supported (whitelist {BNSD, BSND, BSH})", layout.c_str());
        return ge::GRAPH_FAILED;
    }

    // 4. layout shape 解析
    auto queryShape = context->GetInputShape(0)->GetStorageShape();
    auto keyShape = context->GetInputShape(1)->GetStorageShape();
    auto valueShape = context->GetInputShape(2)->GetStorageShape();

    Arch31Dims dims;
    if (!ParseLayoutDimsArch31(queryShape, keyShape, valueShape, layout, headsAttr, kvHeadsAttr, dims)) {
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                    "arch31 layout=%s shape parse failed (expect BNSD/BSND 4D or BSH 3D; BSH requires "
                                    "num_heads/kv_head_nums attrs and dim2 divisible by heads, i.e. dim2==H*D==KvH*D)",
                                    layout.c_str());
        return ge::GRAPH_FAILED;
    }

    // 5. 检查 D 值域：16 ≤ D ≤ 512 且为16的倍数
    if (dims.dQ < ARCH31_D_MIN) {
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "arch31 D=%u below minimum %u", dims.dQ, ARCH31_D_MIN);
        return ge::GRAPH_FAILED;
    }
    if (dims.dQ % ARCH31_D_FRAC != 0) {
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "arch31 D=%u is not a multiple of %u", dims.dQ,
                                    ARCH31_D_FRAC);
        return ge::GRAPH_FAILED;
    }
    if (dims.dQ > ARCH31_D_LIMIT) {
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "arch31 D=%u exceeds limit %u", dims.dQ, ARCH31_D_LIMIT);
        return ge::GRAPH_FAILED;
    }

    // 5.1 Dq == Dk == Dv（kernel 全程用 headDim 计算 K/V stride）
    if (dims.dQ != dims.dK || dims.dQ != dims.dV) {
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "arch31 requires Dq==Dk==Dv, got Dq=%u Dk=%u Dv=%u",
                                    dims.dQ, dims.dK, dims.dV);
        return ge::GRAPH_FAILED;
    }

    // 5.2 H % KvH == 0 且 KvH >= 1（kernel 用 hIdx/(H/KvH) 映射 kv head）
    if (dims.kvHeads == 0 || dims.heads == 0 || dims.heads % dims.kvHeads != 0) {
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "arch31 requires H %% KvH == 0, got H=%u KvH=%u",
                                    dims.heads, dims.kvHeads);
        return ge::GRAPH_FAILED;
    }

    // 5.3 仅支持 GQA（H > KvH），不支持 MHA（H == KvH）
    if (dims.heads <= dims.kvHeads) {
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                    "arch31 supports GQA only (H > KvH), MHA is not supported: H=%u KvH=%u", dims.heads,
                                    dims.kvHeads);
        return ge::GRAPH_FAILED;
    }

    // 5.4 S1 > 0 且 S2 > 0
    if (dims.s1 == 0 || dims.s2 == 0) {
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "arch31 requires S1>0 and S2>0, got S1=%u S2=%u", dims.s1,
                                    dims.s2);
        return ge::GRAPH_FAILED;
    }

    // 6. arch31 只支持 sparseMode=0（无 mask 或完整 S1*S2 tensor mask）
    if (sparseMode != ARCH31_SPARSE_MODE_NOMASK) {
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "arch31 supports only sparseMode=0, got %ld", sparseMode);
        return ge::GRAPH_FAILED;
    }

    // 7. mask 校验：完整 S1*S2 tensor mask
    auto attenMaskShape = context->GetOptionalInputShape(ATTEN_MASK_INDEX);
    if (attenMaskShape != nullptr) {
        auto maskDesc = context->GetOptionalInputDesc(ATTEN_MASK_INDEX);
        ge::DataType maskDtype = (maskDesc != nullptr) ? maskDesc->GetDataType() : ge::DT_UNDEFINED;
        if (maskDtype != ge::DT_BOOL && maskDtype != ge::DT_INT8 && maskDtype != ge::DT_UINT8 &&
            maskDtype != ge::DT_FLOAT16) {
            OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                        "arch31 attenMask dtype=%d not in {BOOL, INT8, UINT8, FLOAT16}",
                                        static_cast<int>(maskDtype));
            return ge::GRAPH_FAILED;
        }
        auto maskShape = attenMaskShape->GetStorageShape();
        bool shapeOk = false;
        if (maskShape.GetDimNum() == 3) {
            shapeOk = maskShape.GetDim(1) == static_cast<int64_t>(dims.s1) &&
                      maskShape.GetDim(2) == static_cast<int64_t>(dims.s2) &&
                      (maskShape.GetDim(0) == static_cast<int64_t>(dims.b) || maskShape.GetDim(0) == 1);
        } else if (maskShape.GetDimNum() == 4) {
            shapeOk = maskShape.GetDim(1) == 1 && maskShape.GetDim(2) == static_cast<int64_t>(dims.s1) &&
                      maskShape.GetDim(3) == static_cast<int64_t>(dims.s2) &&
                      (maskShape.GetDim(0) == static_cast<int64_t>(dims.b) || maskShape.GetDim(0) == 1);
        }
        if (!shapeOk) {
            OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                        "arch31 attenMask shape not in {(B,S1,S2),(1,S1,S2),(B,1,S1,S2),(1,1,S1,S2)} "
                                        "with S1=%u S2=%u B=%u",
                                        dims.s1, dims.s2, dims.b);
            return ge::GRAPH_FAILED;
        }
        if (dims.s2 % ARCH31_MASK_S2_ALIGN != 0) {
            OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                        "arch31 KV_S=%u is not a multiple of %u (attenMask GM row base 32B alignment)",
                                        dims.s2, ARCH31_MASK_S2_ALIGN);
            return ge::GRAPH_FAILED;
        }
    }

    // 8. 非PagedAttention
    auto blockTableInput = context->GetOptionalInputShape(BLOCK_TABLE_INDEX);
    auto queryPaddingSizeInput = context->GetOptionalInputShape(QUERY_PADDING_SIZE_INDEX);
    auto kvPaddingSizeInput = context->GetOptionalInputShape(KV_PADDING_SIZE_INDEX);
    if (blockTableInput != nullptr || queryPaddingSizeInput != nullptr || kvPaddingSizeInput != nullptr) {
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                    "arch31 does not support PagedAttention (blockTable[%u]/queryPaddingSize[%u]/"
                                    "kvPaddingSize[%u] input present)",
                                    BLOCK_TABLE_INDEX, QUERY_PADDING_SIZE_INDEX, KV_PADDING_SIZE_INDEX);
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
