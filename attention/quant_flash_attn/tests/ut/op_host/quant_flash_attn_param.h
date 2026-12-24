/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUANT_FLASH_ATTN_PARAM_H
#define QUANT_FLASH_ATTN_PARAM_H

#include <memory>
#include <sstream>
#include "op_host_csv_case_loader.h"
#include "common/include/op_host/op_const_def_transformer.h"

namespace QuantFlashAttnUT {

inline gert::Stride MakeContiguousStride(const gert::StorageShape& shape)
{
    gert::Stride stride;
    const auto& storageShape = shape.GetStorageShape();
    const auto dimNum = storageShape.GetDimNum();
    if (dimNum == 0) {
        return stride;
    }
    int64_t acc = 1;
    for (int32_t i = static_cast<int32_t>(dimNum) - 1; i >= 0; i--) {
        stride.SetStride(static_cast<size_t>(i), acc);
        acc *= storageShape.GetDim(static_cast<size_t>(i));
    }
    return stride;
}

struct QuantFlashAttnHostUtParamBase : public HostUtParamBase {
    int64_t quant_compute_mode;
    float softmax_scale;
    int64_t mask_mode;
    int64_t win_left;
    int64_t win_right;
    int64_t max_seqlen_q;
    int64_t max_seqlen_kv;
    std::string layout_q;
    std::string layout_q_descale;
    std::string layout_kv;
    std::string layout_out;
    bool return_softmax_lse;
    float dropout_p;
    // dropout_p 在 CSV 中留空时不注册该 attr，用于覆盖 parser 的 GetAttrPointer 返回 nullptr 分支
    bool dropout_attr_present;

    static float ReadFloatOrDefault(const csv_map& csvMap, const std::string& key, float defaultVal)
    {
        const std::string value = ReadMap(csvMap, key);
        return value.empty() ? defaultVal : std::stof(value);
    }

    static int64_t ReadInt64OrDefault(const csv_map& csvMap, const std::string& key, int64_t defaultVal)
    {
        const std::string value = ReadMap(csvMap, key);
        return value.empty() ? defaultVal : std::stoll(value);
    }

    QuantFlashAttnHostUtParamBase(const csv_map& csvMap)
        : HostUtParamBase(csvMap)
    {
        this->quant_compute_mode = std::stoll(ReadMap(csvMap, "quant_compute_mode"));
        this->softmax_scale = std::stof(ReadMap(csvMap, "softmax_scale"));
        this->mask_mode = std::stoll(ReadMap(csvMap, "mask_mode"));
        this->win_left = std::stoll(ReadMap(csvMap, "win_left"));
        this->win_right = std::stoll(ReadMap(csvMap, "win_right"));
        this->max_seqlen_q = std::stoll(ReadMap(csvMap, "max_seqlen_q"));
        this->max_seqlen_kv = std::stoll(ReadMap(csvMap, "max_seqlen_kv"));
        this->layout_q = ReadMap(csvMap, "layout_q");
        this->layout_q_descale = ReadMap(csvMap, "layout_q_descale");
        this->layout_kv = ReadMap(csvMap, "layout_kv");
        this->layout_out = ReadMap(csvMap, "layout_out");
        this->return_softmax_lse = std::stoi(ReadMap(csvMap, "return_softmax_lse"));
        this->dropout_attr_present = !ReadMap(csvMap, "dropout_p").empty();
        this->dropout_p = ReadFloatOrDefault(csvMap, "dropout_p", 0.0f);
    }
};

struct QuantFlashAttnTilingUtParam : public QuantFlashAttnHostUtParamBase {
    gert::TilingContextPara::TensorDescription q = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription k = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription v = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription q_descale = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription k_descale = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription v_descale = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription block_table = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription p_scale = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription cu_seqlens_q = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription cu_seqlens_kv = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription seqused_q = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription seqused_kv = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription sinks = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription attn_mask = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription metadata = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription v_tail = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription block_table_tail = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription seqused_v_tail = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription seed = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription offset = TD_DEFAULT;

    gert::TilingContextPara::TensorDescription attn_out = TD_DEFAULT;
    gert::TilingContextPara::TensorDescription softmax_lse = TD_DEFAULT;

    std::shared_ptr<std::vector<int32_t>> cu_seqlens_q_data;
    std::shared_ptr<std::vector<int32_t>> cu_seqlens_kv_data;
    std::shared_ptr<std::vector<int32_t>> seqused_q_data;
    std::shared_ptr<std::vector<int32_t>> seqused_kv_data;

    uint64_t expectTilingKey;
    std::string expectTilingDataHash;

    // QFA const data inputs use int32 (DT_INT32), unlike FIA which uses int64.
    static void ApplyConstData(const csv_map& csvMap, const std::string& name,
                               gert::TilingContextPara::TensorDescription& desc,
                               std::shared_ptr<std::vector<int32_t>>& buf)
    {
        std::string dataStr = ReadMap(csvMap, name + "_data");
        if (!dataStr.empty()) {
            buf = std::make_shared<std::vector<int32_t>>();
            std::istringstream iss(dataStr);
            int32_t val;
            while (iss >> val) {
                buf->push_back(val);
            }
            desc.isConst_ = true;
            desc.constValue_ = buf->data();
        }
    }

    QuantFlashAttnTilingUtParam(const csv_map& csvMap)
        : QuantFlashAttnHostUtParamBase(csvMap)
    {
        // 输入顺序与 quant_flash_attn_def.cpp 中 Input() 注册顺序保持一致
        this->inputInstance.emplace_back(GetTensorGE(csvMap, "q_shape", "q_dtype", "q_format", this->q));
        this->inputInstance.emplace_back(GetTensorGE(csvMap, "k_shape", "k_dtype", "k_format", this->k));
        ApplyStrideFromCsv(csvMap, "key_stride", this->k);
        this->inputInstance.emplace_back(GetTensorGE(csvMap, "v_shape", "v_dtype", "v_format", this->v));
        ApplyStrideFromCsv(csvMap, "value_stride", this->v);
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "q_descale_shape", "q_descale_dtype", "q_descale_format", this->q_descale));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "k_descale_shape", "k_descale_dtype", "k_descale_format", this->k_descale));
        ApplyStrideFromCsv(csvMap, "k_descale_stride", this->k_descale);
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "v_descale_shape", "v_descale_dtype", "v_descale_format", this->v_descale));
        ApplyStrideFromCsv(csvMap, "v_descale_stride", this->v_descale);
        // parser checks InputIsView() for each of key/value/k_descale/v_descale separately and
        // only reads the stride of view inputs. If any stride is set, fill contiguous strides for
        // the rest so all four are TensorV2 (hasStride_=true) and GetInputStride returns
        // non-null for each. For tensors without explicit stride in CSV,
        // compute contiguous stride from shape to avoid tiling failures from empty stride.
        if (this->k.hasStride_ || this->v.hasStride_ || this->k_descale.hasStride_ || this->v_descale.hasStride_) {
            if (!this->k.hasStride_) {
                this->k.stride_ = MakeContiguousStride(this->k.shape_);
            }
            if (!this->v.hasStride_) {
                this->v.stride_ = MakeContiguousStride(this->v.shape_);
            }
            if (!this->k_descale.hasStride_) {
                this->k_descale.stride_ = MakeContiguousStride(this->k_descale.shape_);
            }
            if (!this->v_descale.hasStride_) {
                this->v_descale.stride_ = MakeContiguousStride(this->v_descale.shape_);
            }
            this->k.hasStride_ = true;
            this->v.hasStride_ = true;
            this->k_descale.hasStride_ = true;
            this->v_descale.hasStride_ = true;
        }
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "block_table_shape", "block_table_dtype", "block_table_format", this->block_table));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "p_scale_shape", "p_scale_dtype", "p_scale_format", this->p_scale));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "cu_seqlens_q_shape", "cu_seqlens_q_dtype", "cu_seqlens_q_format", this->cu_seqlens_q));
        ApplyConstData(csvMap, "cu_seqlens_q", this->cu_seqlens_q, this->cu_seqlens_q_data);
        this->inputInstance.emplace_back(GetTensorGE(csvMap, "cu_seqlens_kv_shape", "cu_seqlens_kv_dtype",
                                                     "cu_seqlens_kv_format", this->cu_seqlens_kv));
        ApplyConstData(csvMap, "cu_seqlens_kv", this->cu_seqlens_kv, this->cu_seqlens_kv_data);
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "seqused_q_shape", "seqused_q_dtype", "seqused_q_format", this->seqused_q));
        ApplyConstData(csvMap, "seqused_q", this->seqused_q, this->seqused_q_data);
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "seqused_kv_shape", "seqused_kv_dtype", "seqused_kv_format", this->seqused_kv));
        ApplyConstData(csvMap, "seqused_kv", this->seqused_kv, this->seqused_kv_data);
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "sinks_shape", "sinks_dtype", "sinks_format", this->sinks));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "attn_mask_shape", "attn_mask_dtype", "attn_mask_format", this->attn_mask));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "metadata_shape", "metadata_dtype", "metadata_format", this->metadata));
        // dropout RNG 输入（可选）：顺序与 op def 的 v_tail/block_table_tail/seqused_v_tail/seed/offset 一致。
        // CSV 中对应 shape/dtype/format 留空时该输入缺席。
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "v_tail_shape", "v_tail_dtype", "v_tail_format", this->v_tail));
        this->inputInstance.emplace_back(GetTensorGE(csvMap, "block_table_tail_shape", "block_table_tail_dtype",
                                                     "block_table_tail_format", this->block_table_tail));
        this->inputInstance.emplace_back(GetTensorGE(csvMap, "seqused_v_tail_shape", "seqused_v_tail_dtype",
                                                     "seqused_v_tail_format", this->seqused_v_tail));
        this->inputInstance.emplace_back(GetTensorGE(csvMap, "seed_shape", "seed_dtype", "seed_format", this->seed));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "offset_shape", "offset_dtype", "offset_format", this->offset));

        // 输出
        this->outputInstance.emplace_back(
            GetTensorGE(csvMap, "attn_out_shape", "attn_out_dtype", "attn_out_format", this->attn_out));
        this->outputInstance.emplace_back(
            GetTensorGE(csvMap, "softmax_lse_shape", "softmax_lse_dtype", "softmax_lse_format", this->softmax_lse));

        if (this->expectResult == ge::GRAPH_SUCCESS) {
            const std::string& tilingKeyStr = ReadMap(csvMap, "expectTilingKey");
            // 留空时使用 SKIP_TILING_KEY_VALIDATION(UINT64_MAX) 跳过 tiling key 校验
            this->expectTilingKey = tilingKeyStr.empty() ? UINT64_MAX : stoull(tilingKeyStr);
            this->expectTilingDataHash = ReadMap(csvMap, "expectTilingDataHash");
        }
    }
};

struct QuantFlashAttnInferShapeUtParam : public QuantFlashAttnHostUtParamBase {
    gert::InfershapeContextPara::TensorDescription q = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription k = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription v = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription q_descale = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription k_descale = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription v_descale = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription block_table = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription p_scale = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription cu_seqlens_q = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription cu_seqlens_kv = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription seqused_q = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription seqused_kv = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription sinks = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription attn_mask = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription metadata = ID_DEFAULT;

    gert::InfershapeContextPara::TensorDescription attn_out = ID_DEFAULT;
    gert::InfershapeContextPara::TensorDescription softmax_lse = ID_DEFAULT;

    std::vector<std::vector<int64_t>> expectOutputShape;

    QuantFlashAttnInferShapeUtParam(const csv_map& csvMap)
        : QuantFlashAttnHostUtParamBase(csvMap)
    {
        this->inputInstance.emplace_back(GetTensorGE(csvMap, "q_shape", "q_dtype", "q_format", this->q));
        this->inputInstance.emplace_back(GetTensorGE(csvMap, "k_shape", "k_dtype", "k_format", this->k));
        this->inputInstance.emplace_back(GetTensorGE(csvMap, "v_shape", "v_dtype", "v_format", this->v));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "q_descale_shape", "q_descale_dtype", "q_descale_format", this->q_descale));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "k_descale_shape", "k_descale_dtype", "k_descale_format", this->k_descale));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "v_descale_shape", "v_descale_dtype", "v_descale_format", this->v_descale));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "block_table_shape", "block_table_dtype", "block_table_format", this->block_table));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "p_scale_shape", "p_scale_dtype", "p_scale_format", this->p_scale));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "cu_seqlens_q_shape", "cu_seqlens_q_dtype", "cu_seqlens_q_format", this->cu_seqlens_q));
        this->inputInstance.emplace_back(GetTensorGE(csvMap, "cu_seqlens_kv_shape", "cu_seqlens_kv_dtype",
                                                     "cu_seqlens_kv_format", this->cu_seqlens_kv));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "seqused_q_shape", "seqused_q_dtype", "seqused_q_format", this->seqused_q));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "seqused_kv_shape", "seqused_kv_dtype", "seqused_kv_format", this->seqused_kv));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "sinks_shape", "sinks_dtype", "sinks_format", this->sinks));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "attn_mask_shape", "attn_mask_dtype", "attn_mask_format", this->attn_mask));
        this->inputInstance.emplace_back(
            GetTensorGE(csvMap, "metadata_shape", "metadata_dtype", "metadata_format", this->metadata));

        this->outputInstance.emplace_back(
            GetTensorGE(csvMap, "attn_out_shape", "attn_out_dtype", "attn_out_format", this->attn_out));
        this->outputInstance.emplace_back(
            GetTensorGE(csvMap, "softmax_lse_shape", "softmax_lse_dtype", "softmax_lse_format", this->softmax_lse));

        if (this->expectResult == ge::GRAPH_SUCCESS) {
            this->expectOutputShape = {GetShapeArr(ReadMap(csvMap, "attn_out_shape")),
                                       GetShapeArr(ReadMap(csvMap, "softmax_lse_shape"))};
        }
    }
};

struct QuantFlashAttnInferDTypeUtParam : public QuantFlashAttnHostUtParamBase {
    ge::DataType q = Ops::Transformer::DT_UNDEFINED;
    ge::DataType k = Ops::Transformer::DT_UNDEFINED;
    ge::DataType v = Ops::Transformer::DT_UNDEFINED;
    ge::DataType q_descale = Ops::Transformer::DT_UNDEFINED;
    ge::DataType k_descale = Ops::Transformer::DT_UNDEFINED;
    ge::DataType v_descale = Ops::Transformer::DT_UNDEFINED;
    ge::DataType block_table = Ops::Transformer::DT_UNDEFINED;
    ge::DataType p_scale = Ops::Transformer::DT_UNDEFINED;
    ge::DataType cu_seqlens_q = Ops::Transformer::DT_UNDEFINED;
    ge::DataType cu_seqlens_kv = Ops::Transformer::DT_UNDEFINED;
    ge::DataType seqused_q = Ops::Transformer::DT_UNDEFINED;
    ge::DataType seqused_kv = Ops::Transformer::DT_UNDEFINED;
    ge::DataType sinks = Ops::Transformer::DT_UNDEFINED;
    ge::DataType attn_mask = Ops::Transformer::DT_UNDEFINED;
    ge::DataType metadata = Ops::Transformer::DT_UNDEFINED;

    ge::DataType attn_out = Ops::Transformer::DT_UNDEFINED;
    ge::DataType softmax_lse = Ops::Transformer::DT_UNDEFINED;

    QuantFlashAttnInferDTypeUtParam(const csv_map& csvMap)
        : QuantFlashAttnHostUtParamBase(csvMap)
    {
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "q_dtype", this->q));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "k_dtype", this->k));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "v_dtype", this->v));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "q_descale_dtype", this->q_descale));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "k_descale_dtype", this->k_descale));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "v_descale_dtype", this->v_descale));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "block_table_dtype", this->block_table));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "p_scale_dtype", this->p_scale));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "cu_seqlens_q_dtype", this->cu_seqlens_q));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "cu_seqlens_kv_dtype", this->cu_seqlens_kv));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "seqused_q_dtype", this->seqused_q));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "seqused_kv_dtype", this->seqused_kv));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "sinks_dtype", this->sinks));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "attn_mask_dtype", this->attn_mask));
        this->inputInstance.emplace_back(GetDataTypeGE(csvMap, "metadata_dtype", this->metadata));

        this->outputInstance.emplace_back(GetDataTypeGE(csvMap, "attn_out_dtype", this->attn_out));
        this->outputInstance.emplace_back(GetDataTypeGE(csvMap, "softmax_lse_dtype", this->softmax_lse));
    }
};

} // namespace QuantFlashAttnUT

#endif // QUANT_FLASH_ATTN_PARAM_H
