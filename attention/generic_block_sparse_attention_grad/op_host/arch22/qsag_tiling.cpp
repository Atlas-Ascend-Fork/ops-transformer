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
 * \file qsag_tiling.cpp
 * \brief Arch22 tiling for GenericBlockSparseAttentionGrad (QSAG, layoutSparsePattern=0 / residualBlockMode=1).
 */

#include "../generic_block_sparse_attention_grad_tiling.h"
#include "../../op_kernel/arc22/gbsag_template_tiling_key.h"
#include "qsag_workspace.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "log/log.h"
#include <algorithm>
#include <string>
#include <vector>
#include "base/err_msg.h"

namespace optiling {
namespace {
class QsagTilingArch22 : public Ops::Transformer::OpTiling::TilingBaseClass {
public:
    explicit QsagTilingArch22(gert::TilingContext* ctx)
        : TilingBaseClass(ctx)
    {}

protected:
    bool IsCapable() override
    {
        return true;
    }

    ge::graphStatus GetPlatformInfo() override
    {
        return ge::GRAPH_SUCCESS;
    }

    bool HasMlaStride(size_t index, const std::vector<int64_t>& keyShape) const
    {
        const auto* stride = context_->GetRequiredInputStride(index);
        if (stride == nullptr || stride->GetDimNum() == 0)
            return index == 1; // A packed key can arrive without an explicit stride.
        if (stride->GetDimNum() != keyShape.size())
            return false;
        std::vector<int64_t> axes;
        for (size_t axis = 0; axis < stride->GetDimNum(); ++axis)
            axes.push_back(stride->GetStride(axis));
        return qsag::HasMlaKvStrides(keyShape, axes);
    }

    ge::graphStatus GetShapeAttrsInfo() override
    {
        const auto* attrs = context_->GetAttrs();
        if (!attrs)
            return Fail("QSAG attributes are missing");
        const auto* layout = attrs->GetAttrPointer<int64_t>(3);
        if (!layout)
            return Fail("QSAG layout_sparse_pattern is missing; provide the operator attribute.",
                        "layout_sparse_pattern");
        if (*layout != 0)
            return ge::GRAPH_PARAM_INVALID;
        const auto* queryShape = context_->GetInputShape(0);
        const size_t rank = queryShape == nullptr ? 0 : queryShape->GetOriginShape().GetDimNum();
        const auto* outShape = context_->GetInputShape(4);
        isMla_ =
            rank > 0 && outShape && outShape->GetOriginShape().GetDimNum() == rank &&
            qsag::IsMla(queryShape->GetOriginShape().GetDim(rank - 1), outShape->GetOriginShape().GetDim(rank - 1));
        std::array<qsag::TensorInfo, 17> tensors;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto* shape = i < 8 ?
                                    context_->GetInputShape(i) :
                                    (i < 14 ? context_->GetOptionalInputShape(i) : context_->GetOutputShape(i - 14));
            const auto* desc = i < 8 ? context_->GetInputDesc(i) :
                                       (i < 14 ? context_->GetOptionalInputDesc(i) : context_->GetOutputDesc(i - 14));
            auto& t = tensors[i];
            if (i >= 8 && i < 14 && ((shape == nullptr) != (desc == nullptr)))
                return Fail("optional input shape/descriptor presence mismatch");
            t.present = shape != nullptr && desc != nullptr;
            if (!t.present)
                continue;
            t.dtype = desc->GetDataType();
            // K/V can share a single storage descriptor while V exposes a smaller view.
            const auto& dims = isMla_ && (i == 1 || i == 2) ? shape->GetOriginShape() : shape->GetStorageShape();
            for (size_t j = 0; j < dims.GetDimNum(); ++j)
                t.shape.push_back(dims.GetDim(j));
        }
        qsag::Config cfg;
        const auto *q = attrs->GetAttrPointer<char>(1), *kv = attrs->GetAttrPointer<char>(2);
        if (!q || !kv)
            return Fail("Q/KV layouts are missing; supply matching TND, BNSD or BSND layouts.", "layout_q,layout_kv");
        cfg.layoutQ = q;
        cfg.layoutKv = kv;
        const auto* block = attrs->GetListInt(0);
        if (block)
            cfg.block.assign(block->GetData(), block->GetData() + block->GetSize());
        const auto* scale = attrs->GetAttrPointer<float>(4);
        const auto *mask = attrs->GetAttrPointer<int64_t>(5), *precision = attrs->GetAttrPointer<int64_t>(6);
        const auto *left = attrs->GetAttrPointer<int64_t>(7), *right = attrs->GetAttrPointer<int64_t>(8);
        const auto* res = attrs->GetAttrPointer<int64_t>(9);
        const auto* topk = attrs->GetAttrPointer<bool>(10);
        if (!scale || !mask || !precision || !left || !right || !res || !topk)
            return Fail("Required QSAG attributes are missing; check scale_value, mask_type, softmax_precision, "
                        "win_left, win_right, residual_block_mode and is_consistent_topk.",
                        "QSAG attributes");
        cfg.scale = *scale;
        cfg.mask = *mask;
        cfg.precision = *precision;
        cfg.left = *left;
        cfg.right = *right;
        cfg.residual = *res;
        cfg.consistent = *topk;
        cfg.allowMla = isMla_;
        auto error =
            qsag::Validate(tensors, cfg, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64, s_);
        if (!error.empty())
            return Fail(error.c_str(), "QSAG inputs and attributes");
        // Architecture-specific kernel limits stay outside the shared descriptor validator.
        for (const auto& tensor : tensors) {
            if (tensor.present &&
                std::any_of(tensor.shape.begin(), tensor.shape.end(), [](int64_t dimension) { return dimension == 0; }))
                return Fail("QSAG arch22 does not support zero-length tensor dimensions.", "QSAG tensors");
        }
        if (s_.group > 256)
            return Fail((std::string("QSAG arch22 requires G<=256; actual G=") + std::to_string(s_.group)).c_str(),
                        "query,key");
        if (s_.layout == 0 && s_.qcap < s_.sq / s_.batch + (s_.sq % s_.batch != 0))
            return Fail((std::string("TND requires Qcap>=ceil(T1/B); actual Qcap=") + std::to_string(s_.qcap) +
                         ", T1=" + std::to_string(s_.sq) + ", B=" + std::to_string(s_.batch) +
                         "; enlarge the sparse query capacity.")
                            .c_str(),
                        "query,sparse_block_idx,sparse_block_count");
        const uint64_t baseKtile = qsag::BaseKTile(s_.group);
        // For short KV sequences and small groups, 256-token tiles amortize per-tile control cost.
        // Bs is already limited to BaseKTile by the shared validator.
        const uint64_t kvTokensPerBatch = s_.layout == 0 ? s_.sk / s_.batch : s_.sk;
        s_.ktile = s_.group <= 16 && kvTokensPerBatch <= 32768 ? 256 : baseKtile;
        s_.dtile = baseKtile;
        s_.dp = (s_.d + 15) / 16 * 16;
        // gcap 只需容纳 2*ceil(G/2) 个有效行并按 16 行 NZ 分形对齐；无需每 AIV 各自 16 行。
        s_.gcap = ((s_.group + 15) / 16) * 16;
        s_.slots = s_.group <= 64 ? 2 : 1;
        if (isMla_) {
            if (!HasMlaStride(1, tensors[1].shape) || !HasMlaStride(2, tensors[1].shape))
                return Fail("QSAG MLA requires K and V to use the packed K row pitch", "key,value");
            s_.ktile = 64;
            s_.dtile = 64;
            s_.slots = 1;
            mlaData_.set_valueDim(s_.dv);
            mlaData_.set_valueDimAlign((s_.dv + 15) / 16 * 16);
            mlaData_.set_valueInputRowPitch(tensors[1].shape.back());
            mlaData_.set_transferElements(4096);
        }
        dtype_ = tensors[0].dtype;
        WithTilingData([&](auto& data) {
            data.set_batchNum(s_.batch);
            data.set_qSeqLen(s_.sq);
            data.set_kvSeqLen(s_.sk);
            data.set_qHeadNum(s_.nq);
            data.set_kvHeadNum(s_.nk);
            data.set_headDim(s_.d);
            data.set_headDimAlign(s_.dp);
            data.set_qGroup(s_.group);
            data.set_qCapacity(s_.qcap);
            data.set_topK(s_.topk);
            data.set_blockSize(s_.bs);
            data.set_kTile(s_.ktile);
            data.set_dTile(s_.dtile);
            data.set_gCapacity(s_.gcap);
            data.set_qDoSlots(s_.slots);
            data.set_inputLayout(s_.layout);
            data.set_maskType(cfg.mask);
            data.set_softmaxScale(cfg.scale);
            data.set_hasUsedQ(tensors[12].present);
            data.set_hasUsedKv(tensors[13].present);
        });
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus DoOpTiling() override
    {
        platform_ascendc::PlatformAscendC platform(context_->GetPlatformInfo());
        uint64_t cores = platform.GetCoreNumAic();
        if (!cores)
            return Fail("QSAG requires AIC cores");
        deterministic_ = context_->GetDeterministic() != 0;
        if (isMla_ && deterministic_)
            return Fail("QSAG MLA does not support deterministic execution", "deterministic");
        if (isMla_) {
            uint64_t l1Bytes = 0, ubBytes = 0, l0aBytes = 0, l0bBytes = 0, l0cBytes = 0;
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Bytes);
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0aBytes);
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bBytes);
            platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cBytes);
            const uint64_t valueAligned = mlaData_.get_valueDimAlign();
            const uint64_t probabilityElements = s_.gcap * s_.ktile;
            constexpr uint64_t SLOTS = 2;
            constexpr uint64_t HALF_BYTES = 2;
            constexpr uint64_t BLOCK_BYTES = 32;
            constexpr uint64_t ROW_CHUNK = 4;
            const uint64_t requiredL1 = HALF_BYTES * (s_.slots * s_.gcap * (s_.dp + valueAligned) +
                                                      SLOTS * s_.ktile * (s_.dp + s_.dtile) + 4 * probabilityElements);
            const uint64_t vectorRows = s_.gcap / 2;
            const uint64_t indexBytes =
                (s_.ktile / s_.bs * sizeof(int32_t) + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;
            const uint64_t indexSlots = s_.group <= 32 ? 3 : 1;
            const uint64_t rowBytes = ROW_CHUNK * s_.dp * (2 * HALF_BYTES + 2 * sizeof(float));
            const uint64_t requiredUb = 2 * vectorRows * s_.ktile * (sizeof(float) + HALF_BYTES) +
                                        SLOTS * vectorRows * BLOCK_BYTES + indexSlots * indexBytes + rowBytes +
                                        ROW_CHUNK * BLOCK_BYTES + 2 * mlaData_.get_transferElements() * sizeof(float) +
                                        2 * 64 * sizeof(float);
            const uint64_t operandBytes =
                std::max(probabilityElements, std::max(s_.gcap, s_.ktile) * s_.dtile) * HALF_BYTES;
            const uint64_t resultBytes = std::max(probabilityElements, s_.ktile * s_.dtile) * sizeof(float);
            if (requiredL1 > l1Bytes || requiredUb > ubBytes || operandBytes > l0aBytes || operandBytes > l0bBytes ||
                resultBytes > l0cBytes)
                return Fail("QSAG MLA tiles exceed on-chip capacity", "query,key");
        }
        cubeCores_ = cores;
        WithTilingData([&](auto& data) { data.set_cubeCoreNum(cores); });
        context_->SetBlockDim(cores);
        context_->SetScheduleMode(1);
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus DoLibApiTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus GetWorkspaceSize() override
    {
        uint64_t totalQueryTokens = s_.sq, totalKeyValueTokens = s_.sk;
        if (s_.layout != 0 && (!qsag::Product(totalQueryTokens, s_.batch, totalQueryTokens) ||
                               !qsag::Product(totalKeyValueTokens, s_.batch, totalKeyValueTokens)))
            return Fail("token count overflow");
        const uint64_t cubeCoreCount = cubeCores_;
        // Match InitParams: keep the same maximum query count per writer in the largest
        // group, but allocate only the writers needed to cover all queries.
        uint64_t kvWriters = 1;
        if (deterministic_) {
            const uint64_t limit = (cubeCoreCount - 1) / s_.nk + 1;
            const uint64_t queriesPerWriter = (totalQueryTokens - 1) / limit + 1;
            kvWriters = (totalQueryTokens - 1) / queriesPerWriter + 1;
        }
        qsag::Arch22Workspace workspace;
        if (!qsag::PlanArch22Workspace(s_, totalQueryTokens, totalKeyValueTokens, cubeCores_, s_.ktile, s_.gcap,
                                       workspace, kvWriters))
            return Fail("QSAG workspace overflow");
        WithTilingData([&](auto& data) {
            data.set_selectedKOffset(workspace.selectedKOffset);
            data.set_selectedVOffset(workspace.selectedVOffset);
            data.set_diOffset(workspace.diOffset);
            data.set_dqOffset(workspace.dqOffset);
            data.set_dkOffset(workspace.dkOffset);
            data.set_dvOffset(workspace.dvOffset);
            data.set_mm4Offset(workspace.mm4Offset);
            data.set_mm5Offset(workspace.mm5Offset);
            data.set_filteredIndicesOffset(workspace.filteredIndicesOffset);
            data.set_filteredCountsOffset(workspace.filteredCountsOffset);
            data.set_qPadOffset(workspace.qPadOffset);
            data.set_dOPadOffset(workspace.dOPadOffset);
            data.set_scoreGmOffset(workspace.scoreGmOffset);
            data.set_gradGmOffset(workspace.gradGmOffset);
            data.set_probabilityGmOffset(workspace.probabilityGmOffset);
            data.set_dsProbabilityGmOffset(workspace.dsProbabilityGmOffset);
        });
        platform_ascendc::PlatformAscendC platform(context_->GetPlatformInfo());
        uint64_t systemWorkspaceBytes = platform.GetLibApiWorkSpaceSize();
        if (systemWorkspaceBytes > static_cast<uint64_t>(INT64_MAX) - workspace.bytes)
            return Fail("total workspace overflow");
        auto* workspaceSizes = context_->GetWorkspaceSizes(1);
        if (!workspaceSizes)
            return Fail("GetWorkspaceSizes(1) returned null; check the Tiling workspace output slot.");
        workspaceSizes[0] = systemWorkspaceBytes + workspace.bytes;
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus PostTiling() override
    {
        return isMla_ ? SaveTilingData(mlaData_) : SaveTilingData(legacyData_);
    }

    uint64_t GetTilingKey() const override
    {
        return GET_TPL_TILING_KEY(deterministic_, false, dtype_ == ge::DT_BF16, isMla_ ? 1 : 0);
    }

private:
    template <typename Write>
    void WithTilingData(Write write)
    {
        if (isMla_)
            write(mlaData_);
        else
            write(legacyData_);
    }

    template <typename Tiling>
    ge::graphStatus SaveTilingData(Tiling& data)
    {
        auto* raw = context_->GetRawTilingData();
        if (!raw || raw->GetCapacity() < data.GetDataSize())
            return Fail((std::string("Tiling buffer is unavailable or too small; capacity=") +
                         std::to_string(raw == nullptr ? 0U : raw->GetCapacity()) +
                         ", required=" + std::to_string(data.GetDataSize()) + "; check Tiling output buffers.")
                            .c_str());
        data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
        raw->SetDataSize(data.GetDataSize());
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus Fail(const char* message, const char* paramName = nullptr)
    {
        const char* opName =
            context_->GetNodeName() == nullptr ? "GenericBlockSparseAttentionGrad" : context_->GetNodeName();
        if (paramName != nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(opName, paramName, message);
        } else {
            REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                      (std::vector<const char*>{opName, message}));
        }
        return ge::GRAPH_FAILED;
    }
    struct Arch22ShapeInfo : qsag::ShapeInfo {
        uint64_t dp = 0, ktile = 0, dtile = 0, gcap = 0, slots = 0;
    };
    Arch22ShapeInfo s_{};
    QsagTilingDataArch22 legacyData_;
    QsagMlaTilingDataArch22 mlaData_;
    uint64_t cubeCores_ = 0;
    bool isMla_ = false;
    bool deterministic_ = false;
    int dtype_ = ge::DT_UNDEFINED;
};
REGISTER_TILING_TEMPLATE_WITH_ARCH(GenericBlockSparseAttentionGrad, QsagTilingArch22,
                                   std::vector<int32_t>({static_cast<int32_t>(NpuArch::DAV_2201)}), 0);
} // namespace
} // namespace optiling
