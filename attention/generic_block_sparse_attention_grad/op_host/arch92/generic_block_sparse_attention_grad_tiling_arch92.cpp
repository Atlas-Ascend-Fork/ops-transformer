/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>
#include "../generic_block_sparse_attention_grad_tiling.h"
#include "../../op_kernel/arch92/gsag_metadata_layout.h"
#include "err/ops_err.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_type.h"

namespace optiling {
namespace {
using Shape = std::vector<int64_t>;

// A rank-zero optional descriptor is the L0 representation of an omitted tensor.
Shape Dimensions(const gert::StorageShape* shape)
{
    Shape dims;
    if (shape != nullptr) {
        const auto& storage = shape->GetStorageShape();
        for (size_t i = 0; i < storage.GetDimNum(); ++i) {
            dims.push_back(storage.GetDim(i));
        }
    }
    return dims;
}

bool CheckedMultiply(uint64_t a, uint64_t b, uint64_t& value)
{
    if (b != 0 && a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    value = a * b;
    return true;
}

// Advance offsets in bytes, after validating the complete allocation fits size_t.
bool AppendFloats(uint64_t elements, uint64_t& end)
{
    if (elements > (std::numeric_limits<size_t>::max() - end) / sizeof(float)) {
        return false;
    }
    end += elements * sizeof(float);
    return true;
}

class GenericBlockSparseAttentionGradArch92Tiling : public Ops::Transformer::OpTiling::TilingBaseClass {
public:
    explicit GenericBlockSparseAttentionGradArch92Tiling(gert::TilingContext* context)
        : TilingBaseClass(context)
    {}

protected:
    bool IsCapable() override
    {
        return true;
    }

    ge::graphStatus GetPlatformInfo() override
    {
        if (!context_->GetPlatformInfo()) {
            return Fail("platform", "AIC/AIV resource information is required");
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus GetShapeAttrsInfo() override
    {
        const auto* attrs = context_->GetAttrs();
        if (!attrs) {
            return Fail("attributes", "missing operator attributes");
        }
        const auto* layout = attrs->GetAttrPointer<char>(1);
        const auto* kvLayout = attrs->GetAttrPointer<char>(2);
        const auto* block = attrs->GetListInt(0);
        const auto* pattern = attrs->GetAttrPointer<int64_t>(3);
        const auto* scale = attrs->GetAttrPointer<float>(4);
        const auto* mask = attrs->GetAttrPointer<int64_t>(5);
        const auto* precision = attrs->GetAttrPointer<int64_t>(6);
        const auto* left = attrs->GetAttrPointer<int64_t>(7);
        const auto* right = attrs->GetAttrPointer<int64_t>(8);
        const auto* residual = attrs->GetAttrPointer<int64_t>(9);
        if (!layout || !kvLayout || !block || !pattern || !scale || !mask || !precision || !left || !right ||
            !residual) {
            return Fail("attributes", "missing layout, block shape, mask or gradient attributes");
        }
        if (*pattern != 1 || *mask != 1 || *precision != 0 || *left != -1 || *right != -1 || *residual != 0 ||
            !std::isfinite(*scale)) {
            return Fail("attributes", "MSA requires causal mask, precision 0, windows -1, residual 0 and finite scale");
        }
        if (context_->GetDeterministic() == 1) {
            return Fail("deterministic", "arch92 MSA accumulates dQ with floating-point atomics");
        }
        if (block->GetSize() != 2 || block->GetData()[0] != 1 || block->GetData()[1] < 128 ||
            block->GetData()[1] > INT32_MAX || block->GetData()[1] % 64 != 0) {
            return Fail("block_shape", "expected [1, By] with By >= 128 and divisible by 64");
        }
        layout_ = layout;
        if (layout_ != kvLayout || (layout_ != "BSND" && layout_ != "BNSD" && layout_ != "TND")) {
            return Fail("layout_q, layout_kv", "expected matching BSND, BNSD or TND");
        }
        data_.set_BlockX(1);
        data_.set_BlockY(block->GetData()[1]);
        data_.set_softmaxScale(*scale);
        return ReadTensors();
    }

    ge::graphStatus DoOpTiling() override
    {
        platform_ascendc::PlatformAscendC platform(context_->GetPlatformInfo());
        const uint32_t pairs = ::gsag::arch92::LogicalCoreCount(platform.GetCoreNumAic(), platform.GetCoreNumAiv());
        if (pairs == 0) {
            return Fail("platform", "at least one AIC/AIV pair is required");
        }
        data_.set_cubeCoreNum(pairs);
        data_.set_baseM(::gsag::arch92::BASE_M);
        data_.set_baseN(::gsag::arch92::BASE_N);
        context_->SetBlockDim(pairs);
        context_->SetScheduleMode(1); // Global vector pre/post barriers require a batch launch.
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus DoLibApiTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus GetWorkspaceSize() override
    {
        const uint64_t batches = layout_ == "TND" ? 1 : data_.get_batchNum();
        const uint64_t paddedD = (data_.get_headDim() + 15) / 16 * 16;
        uint64_t qRows, kRows, dqElems, dkElems;
        if (!CheckedMultiply(batches, data_.get_qSeqLen(), qRows) ||
            !CheckedMultiply(qRows, data_.get_qHeadNum(), qRows) ||
            !CheckedMultiply(batches, data_.get_kvSeqLen(), kRows) ||
            !CheckedMultiply(kRows, data_.get_kvHeadNum(), kRows) || !CheckedMultiply(qRows, paddedD, dqElems) ||
            !CheckedMultiply(kRows, paddedD, dkElems)) {
            return Fail("workspace", "padded gradient size overflow");
        }
        data_.set_dqSize(dqElems);
        data_.set_dkSize(dkElems);
        uint64_t end = 0;
        data_.set_sftgWorkspaceOffset(end);
        if (!AppendFloats((qRows + 7) / 8 * 8, end)) {
            return Fail("workspace", "delta size overflow");
        }
        data_.set_dqWorkspaceOffset(end);
        if (!AppendFloats(dqElems, end)) {
            return Fail("workspace", "dQ size overflow");
        }
        data_.set_dkWorkspaceOffset(end);
        if (!AppendFloats(dkElems, end)) {
            return Fail("workspace", "dK size overflow");
        }
        data_.set_dvWorkspaceOffset(end);
        if (!AppendFloats(dkElems, end)) {
            return Fail("workspace", "dV size overflow");
        }
        platform_ascendc::PlatformAscendC platform(context_->GetPlatformInfo());
        const uint64_t sys = platform.GetLibApiWorkSpaceSize();
        auto* workspace = context_->GetWorkspaceSizes(1);
        if (!workspace || sys > std::numeric_limits<size_t>::max() - end) {
            return Fail("workspace", "user and library workspace exceed addressable memory");
        }
        workspace[0] = sys + end;
        return ge::GRAPH_SUCCESS;
    }

    uint64_t GetTilingKey() const override
    {
        const uint64_t layoutOffset = layout_ == "TND" ? 4 : (layout_ == "BNSD" ? 2 : 0);
        return 9200 + layoutOffset + (dtype_ == ge::DT_FLOAT16 ? 1 : 0);
    }

    ge::graphStatus PostTiling() override
    {
        auto* raw = context_->GetRawTilingData();
        if (!raw || !raw->GetData() || raw->GetCapacity() < data_.GetDataSize()) {
            return Fail("tiling", "tiling buffer is too small");
        }
        data_.SaveToBuffer(raw->GetData(), raw->GetCapacity());
        raw->SetDataSize(data_.GetDataSize());
        return ge::GRAPH_SUCCESS;
    }

private:
    ge::graphStatus Fail(const char* name, const char* reason) const
    {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), name, reason);
        return ge::GRAPH_FAILED;
    }

    ge::graphStatus ReadTensors()
    {
        const Shape q = Dimensions(context_->GetInputShape(0)), k = Dimensions(context_->GetInputShape(1));
        const Shape idx = Dimensions(context_->GetInputShape(6)), count = Dimensions(context_->GetInputShape(7));
        const bool packed = layout_ == "TND";
        const size_t rank = packed ? 3 : 4;
        if (q.size() != rank || k.size() != rank || idx.size() != 4 || count != Shape(idx.begin(), idx.begin() + 3)) {
            return Fail("query, key, indices, count", "invalid tensor ranks or mismatched sparse table dimensions");
        }
        const size_t seq = packed ? 0 : (layout_ == "BNSD" ? 2 : 1);
        const size_t heads = layout_ == "BSND" ? 2 : 1;
        const int64_t b = idx[0], hq = q[heads], hk = k[heads], d = q.back();
        if (b <= 0 || b > INT32_MAX || hq <= 0 || hk <= 0 || hq > 128 || hk > 128 || hq % hk != 0 || d <= 0 ||
            d > 128 || k.back() != d || idx[1] != hk || q[seq] <= 0 || k[seq] <= 0 || idx[2] <= 0 || idx[3] <= 0 ||
            idx[3] > INT32_MAX || (!packed && (b != q[0] || b != k[0]))) {
            return Fail("query, key, indices", "invalid batch, sequence, head dimension, GQA ratio or sparse table");
        }
        const auto by = data_.get_BlockY();
        const int64_t maxBlocks = 1 + (k[seq] - 1) / by;
        if (idx[2] > maxBlocks || (!packed && (idx[2] != maxBlocks || idx[3] < q[seq]))) {
            return Fail("sparse_block_idx", "sparse table does not cover the requested query/KV sequence extents");
        }
        const auto* desc = context_->GetInputDesc(0);
        if (!desc || (desc->GetDataType() != ge::DT_BF16 && desc->GetDataType() != ge::DT_FLOAT16)) {
            return Fail("query", "expected BF16 or FP16");
        }
        dtype_ = desc->GetDataType();
        for (size_t i = 1; i < 5; ++i) {
            const auto* input = context_->GetInputDesc(i);
            if (!input || input->GetDataType() != dtype_ ||
                Dimensions(context_->GetInputShape(i)) != (i <= 2 ? k : q)) {
                return Fail("key, value, dout, out", "incompatible shape or dtype");
            }
        }
        for (size_t i = 0; i < 3; ++i) {
            const auto* out = context_->GetOutputDesc(i);
            if (!out || out->GetDataType() != dtype_ || Dimensions(context_->GetOutputShape(i)) != (i == 0 ? q : k)) {
                return Fail("dQuery, dKey, dValue", "output must match the corresponding input");
            }
        }
        Shape expectedLse = packed ? Shape{q[seq], hq} : Shape{b, hq, q[seq]};
        const auto lse = Dimensions(context_->GetInputShape(5));
        if (lse != expectedLse) {
            expectedLse.push_back(1);
        }
        if (lse != expectedLse || !context_->GetInputDesc(5) ||
            context_->GetInputDesc(5)->GetDataType() != ge::DT_FLOAT) {
            return Fail("lse", "expected FP32 TN or BNS with an optional trailing singleton");
        }
        const auto* meta = context_->GetOptionalInputShape(8);
        const auto* metaDesc = context_->GetOptionalInputDesc(8);
        const int64_t words = meta && meta->GetStorageShape().GetDimNum() == 1 ? meta->GetStorageShape().GetDim(0) : -1;
        const int64_t minimum = ::gsag::arch92::RequiredWords(b, hk, idx[2], by, 1);
        if (!metaDesc || metaDesc->GetDataType() != ge::DT_INT32 || minimum <= 0 || words < minimum ||
            !context_->GetInputDesc(6) || context_->GetInputDesc(6)->GetDataType() != ge::DT_INT32 ||
            !context_->GetInputDesc(7) || context_->GetInputDesc(7)->GetDataType() != ge::DT_INT32) {
            return Fail("indices, count, metadata", "expected INT32 sparse tensors and sufficient metadata capacity");
        }
        if (!Dimensions(context_->GetOptionalInputShape(9)).empty()) {
            return Fail("atten_mask", "the causal mask is generated from token positions");
        }
        for (size_t i = 10; i <= 13; ++i) {
            const auto* shape = context_->GetOptionalInputShape(i);
            const bool prefix = i <= 11;
            if (Dimensions(shape).empty() && (!prefix || !packed)) {
                continue;
            }
            const auto* type = context_->GetOptionalInputDesc(i);
            if (!shape || !type || shape->GetStorageShape().GetShapeSize() != b + (prefix ? 1 : 0) ||
                type->GetDataType() != (prefix ? ge::DT_INT64 : ge::DT_INT32)) {
                return Fail("cu_seq_lengths, seqused", "expected B+1 INT64 prefix offsets or B INT32 used lengths");
            }
        }
        data_.set_metadataWords(words);
        data_.set_batchNum(b);
        data_.set_qHeadNum(hq);
        data_.set_kvHeadNum(hk);
        data_.set_qGroup(hq / hk);
        data_.set_headDim(d);
        data_.set_qSeqLen(q[seq]);
        data_.set_kvSeqLen(k[seq]);
        data_.set_numJ(idx[2]);
        data_.set_maxS1(idx[3]);
        return ge::GRAPH_SUCCESS;
    }

    GenericBlockSparseAttentionGradTilingDataArch92 data_;
    std::string layout_;
    ge::DataType dtype_{ge::DT_UNDEFINED};
};

REGISTER_TILING_TEMPLATE_WITH_ARCH(GenericBlockSparseAttentionGrad, GenericBlockSparseAttentionGradArch92Tiling,
                                   std::vector<int32_t>({static_cast<int32_t>(Ops::Base::DAV_9201),
                                                         static_cast<int32_t>(Ops::Base::DAV_9202)}),
                                   1);
} // namespace
} // namespace optiling
