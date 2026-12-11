/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rope_regbase_tiling_ab.cc
 * \brief
 */

#include "op_host/tiling_templates_registry.h"
#include "rotary_position_embedding_tiling.h"
#include "log/log.h"

namespace optiling {

constexpr int64_t MAX_COPY_BLOCK_COUNT = 4095;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_FOUR = 4;
constexpr int64_t DB_FLAG = 2;
constexpr int64_t TILING_KEY_AB = 20030;
constexpr int64_t X_INDEX = 0;

class RopeRegBaseTilingClassAB : public RopeRegBaseTilingClass {
public:
    explicit RopeRegBaseTilingClassAB(gert::TilingContext* context)
        : RopeRegBaseTilingClass(context)
    {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;

private:
    int64_t blockNumBS_ = 0;
    int64_t blockFactorBS_ = 0;
    int64_t blockTailBS_ = 0;
    int64_t blockNumN_ = 0;
    int64_t blockFactorN_ = 0;
    int64_t blockTailN_ = 0;
    int64_t ubFactorBS_ = 0;
    int64_t ubFactorN_ = 0;
    int64_t dAlign_ = 0;
    RopeRegbaseABTilingData tilingData_;
};

ge::graphStatus RopeRegBaseTilingClassAB::DoOpTiling()
{
    int64_t bs = b_ * s_;
    if (cosb_ == 1) {
        bs = s_;
        n_ = b_ * n_;
    }
    int64_t typeSize = ge::GetSizeByDataType(dtype_);
    if (typeSize == 0) {
        OP_LOGE(context_->GetNodeName(), "The size of dtype %s of input x is 0 bytes, which should be greater than 0.",
                Ops::Base::ToString(dtype_).c_str());
        return ge::GRAPH_FAILED;
    }
    dAlign_ = Ops::Base::CeilAlign(d_ / dSplitCoef_, blockSize_ / typeSize) * dSplitCoef_;

    blockFactorBS_ = Ops::Base::CeilDiv(bs, int64_t(aicoreParams_.numBlocks));
    blockNumBS_ = Ops::Base::CeilDiv(bs, blockFactorBS_);
    blockTailBS_ = bs - (blockNumBS_ - 1) * blockFactorBS_;

    if (bs <= int64_t(aicoreParams_.numBlocks) / CONST_TWO) {
        if (blockNumBS_ == 0) {
            OP_LOGE(context_->GetNodeName(),
                    "The block num %ld of the BS axis is invalid, which should be greater than 0. BS is %ld, core num "
                    "is %ld.",
                    blockNumBS_, bs, static_cast<int64_t>(aicoreParams_.numBlocks));
            return ge::GRAPH_FAILED;
        }
        blockNumN_ = aicoreParams_.numBlocks / blockNumBS_;
        blockFactorN_ = Ops::Base::CeilDiv(n_, blockNumN_);
        blockNumN_ = Ops::Base::CeilDiv(n_, blockFactorN_);
        blockTailN_ = n_ - (blockNumN_ - 1) * blockFactorN_;
    } else {
        blockNumN_ = 1;
        blockFactorN_ = n_;
        blockTailN_ = n_;
    }

    int64_t baseBufferSize = dAlign_ * typeSize;
    const int64_t availableUbSize =
        Ops::Base::FloorAlign(static_cast<int64_t>(aicoreParams_.ubSize / CONST_TWO / DB_FLAG), blockSize_);
    int64_t baseBlockInUb = availableUbSize / baseBufferSize;
    if (baseBlockInUb < 1) {
        std::string reasonMsg = "The D axis of input x is too large to load in UB: one line of D occupies " +
                                std::to_string(baseBufferSize) + " bytes, but the available UB size is only " +
                                std::to_string(availableUbSize) + " bytes, so at least one line of D should fit in it";
        std::string xShapeStr = Ops::Base::ToString(context_->GetInputShape(X_INDEX)->GetStorageShape());
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", xShapeStr.c_str(), reasonMsg.c_str());
        return ge::GRAPH_FAILED;
    }

    ubFactorN_ = std::min(blockFactorN_, baseBlockInUb - 1);
    ubFactorN_ = std::min(ubFactorN_, MAX_COPY_BLOCK_COUNT / dSplitCoef_);

    ubFactorBS_ = std::min(Ops::Base::FloorDiv(baseBlockInUb, ubFactorN_ + 1), blockFactorBS_);
    ubFactorBS_ = (ubFactorBS_ == 0) ? 1 : ubFactorBS_;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RopeRegBaseTilingClassAB::PostTiling()
{
    tilingData_.set_B(b_);
    tilingData_.set_CosB(cosb_);
    tilingData_.set_S(s_);
    tilingData_.set_D(d_);
    tilingData_.set_N(n_);
    tilingData_.set_dAlign(dAlign_);
    tilingData_.set_dSplitCoef(dSplitCoef_);
    tilingData_.set_blockNumBS(blockNumBS_);
    tilingData_.set_blockFactorBS(blockFactorBS_);
    tilingData_.set_blockTailBS(blockTailBS_);
    tilingData_.set_blockNumN(blockNumN_);
    tilingData_.set_blockFactorN(blockFactorN_);
    tilingData_.set_blockTailN(blockTailN_);
    tilingData_.set_ubFactorBS(ubFactorBS_);
    tilingData_.set_ubFactorN(ubFactorN_);
    tilingData_.set_rotaryMode(static_cast<int64_t>(rotaryMode_));

    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(blockNumBS_ * blockNumN_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    workspaces[0] = DEFAULT_WORKSPACE_SIZE;
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    OP_LOGD(context_->GetNodeName(),
            "RopeRegBaseTilingClassAB tilingData is B: %ld, CosB: %ld, S: %ld, D: %ld, N: %ld, dAlign: %ld, "
            "dSplitCoef: %ld, BlockNumBS: %ld, BlockFactorBS: %ld, BlockTailBS: %ld, BlockNumN: %ld, "
            "BlockFactorN: %ld, BlockTailN: %ld, UBFactorBS: %ld, UBFactorN: %ld, RotaryMode: %ld, TilingKey: %lu.",
            tilingData_.get_B(), tilingData_.get_CosB(), tilingData_.get_S(), tilingData_.get_D(), tilingData_.get_N(),
            tilingData_.get_dAlign(), tilingData_.get_dSplitCoef(), tilingData_.get_blockNumBS(),
            tilingData_.get_blockFactorBS(), tilingData_.get_blockTailBS(), tilingData_.get_blockNumN(),
            tilingData_.get_blockFactorN(), tilingData_.get_blockTailN(), tilingData_.get_ubFactorBS(),
            tilingData_.get_ubFactorN(), tilingData_.get_rotaryMode(), GetTilingKey());

    return ge::GRAPH_SUCCESS;
}

uint64_t RopeRegBaseTilingClassAB::GetTilingKey() const
{
    return TILING_KEY_AB;
}

bool RopeRegBaseTilingClassAB::IsCapable()
{
    if (!Ops::Transformer::OpTiling::IsRegbaseSocVersion(context_)) {
        return false;
    }

    OP_LOGD(context_->GetNodeName(), "layout: %ld", static_cast<int64_t>(layout_));
    // 1. qk:bsnd, cos:bs1d 2. qk:sbnd, cos:sb1d 3. qk:sbnd, cos:s11d
    return layout_ == RopeLayout::SBND;
}

REGISTER_OPS_TILING_TEMPLATE(RotaryPositionEmbedding, RopeRegBaseTilingClassAB, 25000);

} // namespace optiling
