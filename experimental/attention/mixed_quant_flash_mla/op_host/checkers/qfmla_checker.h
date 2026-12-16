/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MIXED_QUANT_FLASH_MLA_CHECKER_H
#define MIXED_QUANT_FLASH_MLA_CHECKER_H

#include "../qfmla_tiling_info.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace optiling {
namespace mixed_quant_flash_mla {

class QfmlaBaseChecker {
public:
    QfmlaBaseChecker() = default;
    virtual ~QfmlaBaseChecker() = default;

    virtual ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo)
    {
        (void)qfmlaInfo;
        return ge::GRAPH_SUCCESS;
    }
    virtual ge::graphStatus CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo)
    {
        (void)qfmlaInfo;
        return ge::GRAPH_SUCCESS;
    }
    virtual ge::graphStatus CheckFeature(const QfmlaTilingInfo& qfmlaInfo)
    {
        (void)qfmlaInfo;
        return ge::GRAPH_SUCCESS;
    }
    virtual ge::graphStatus CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo)
    {
        (void)qfmlaInfo;
        return ge::GRAPH_SUCCESS;
    }

    // 校验 tensor 是否连续：根据 shape 从最后一维向前累乘推算期望 stride，与实际 stride 比对。
    // 返回 GRAPH_SUCCESS 表示连续；GRAPH_FAILED 表示不连续，index 输出第一个不连续维度的下标。
    ge::graphStatus CheckTensorContiguous(const gert::Shape& inputShape, const gert::Stride* strides,
                                          int32_t& index) const;

    ge::graphStatus CheckFormatSupport(const gert::CompileTimeTensorDesc* desc, const char* name) const;

    template <typename T>
    ge::graphStatus CheckValueSupport(const T value, const std::vector<T>& expectValList) const
    {
        if (std::find(expectValList.begin(), expectValList.end(), value) == expectValList.end()) {
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }
};

class CommonChecker : public QfmlaBaseChecker {
public:
    CommonChecker() = default;
    ~CommonChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckFeature(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo) override;

private:
    // --- SinglePara: layout 校验 ---
    ge::graphStatus CheckSingleParaLayout(const QfmlaTilingInfo& qfmlaInfo);
    // --- SinglePara: dtype 校验 ---
    ge::graphStatus CheckSingleParaDtype(const QfmlaTilingInfo& qfmlaInfo);
    // --- SinglePara: shape dim 校验 ---
    ge::graphStatus CheckSingleParaShapeDim(const QfmlaTilingInfo& qfmlaInfo);
    // --- SinglePara: softmax_scale 校验 ---
    ge::graphStatus CheckSingleParaSoftmaxScale(const QfmlaTilingInfo& qfmlaInfo);

    // --- Feature: 轴校验 (head_dim_qk, head_dim_v, KV_N, Q_N, S, B, Q_T) ---
    ge::graphStatus CheckAxis(const QfmlaTilingInfo& qfmlaInfo);
    // --- Feature: q shape 维度值校验 ---
    ge::graphStatus CheckQueryShape(const QfmlaTilingInfo& qfmlaInfo);
    // --- Feature: attn_out shape 维度值校验 ---
    ge::graphStatus CheckAttnOutShape(const QfmlaTilingInfo& qfmlaInfo);

    // --- MultiPara: layout_q/layout_out 配对一致性 (A16C4 仅支持 TND->TND) ---
    ge::graphStatus CheckLayoutPairConsistency(const QfmlaTilingInfo& qfmlaInfo);
};

class QuantChecker : public QfmlaBaseChecker {
public:
    QuantChecker() = default;
    ~QuantChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckFeature(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo) override;

private:
    ge::graphStatus CheckRope(const QfmlaTilingInfo& qfmlaInfo);

    // --- SinglePara ---
    ge::graphStatus CheckSingleParaQDescale(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckSingleParaKDescale(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckSingleParaRope(const QfmlaTilingInfo& qfmlaInfo);

    // --- MultiPara: q_descale shape 校验（A16C4 仅允许缺省或空 [0]） ---
    ge::graphStatus CheckQDescaleShape(const QfmlaTilingInfo& qfmlaInfo);
    // --- MultiPara: k_descale shape 校验 ---
    ge::graphStatus CheckKDescaleShape(const QfmlaTilingInfo& qfmlaInfo);
};

class MaskChecker : public QfmlaBaseChecker {
public:
    MaskChecker() = default;
    ~MaskChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo) override;

private:
    ge::graphStatus CheckSingleParaMaskMode(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckSingleParaAttnMask(const QfmlaTilingInfo& qfmlaInfo);

    // --- MultiPara: mask_mode 与 attn_mask 存在性关系 ---
    ge::graphStatus CheckMaskModeAttnMaskConsistency(const QfmlaTilingInfo& qfmlaInfo);
};

class SeqLenChecker : public QfmlaBaseChecker {
public:
    SeqLenChecker() = default;
    ~SeqLenChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckFeature(const QfmlaTilingInfo& qfmlaInfo) override;

private:
    ge::graphStatus CheckSingleParaSequsedQ(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckSingleParaCuSeqlensQ(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckSingleParaMaxSeqlenQ(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckSingleParaMaxSeqlenKv(const QfmlaTilingInfo& qfmlaInfo);

    // --- Feature: cu_seqlens_q 与 layout 关系 ---
    ge::graphStatus CheckCuSeqlensLayoutConsistency(const QfmlaTilingInfo& qfmlaInfo);
};

class PagedAttentionChecker : public QfmlaBaseChecker {
public:
    PagedAttentionChecker() = default;
    ~PagedAttentionChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckFeature(const QfmlaTilingInfo& qfmlaInfo) override;

private:
    ge::graphStatus CheckSingleParaBlockTable(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckSingleParaCacheSeqlens(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus CheckBlockSize(const QfmlaTilingInfo& qfmlaInfo);
    // --- Feature: k_cache 非连续 Tensor 支持校验 ---
    ge::graphStatus CheckNonContiguousSupport(const QfmlaTilingInfo& qfmlaInfo);
};

class SoftmaxLSEChecker : public QfmlaBaseChecker {
public:
    SoftmaxLSEChecker() = default;
    ~SoftmaxLSEChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckMultiPara(const QfmlaTilingInfo& qfmlaInfo) override;
};

class MetadataChecker : public QfmlaBaseChecker {
public:
    MetadataChecker() = default;
    ~MetadataChecker() = default;

    ge::graphStatus CheckSinglePara(const QfmlaTilingInfo& qfmlaInfo) override;
    ge::graphStatus CheckParaExistence(const QfmlaTilingInfo& qfmlaInfo) override;
};

class QfmlaChecker {
public:
    QfmlaChecker() = default;
    ~QfmlaChecker() = default;

    ge::graphStatus Init(const QfmlaTilingInfo& qfmlaInfo);
    ge::graphStatus Process(const QfmlaTilingInfo& qfmlaInfo);

private:
    using CheckMethod = std::function<ge::graphStatus(QfmlaBaseChecker*, const QfmlaTilingInfo&)>;

    ge::graphStatus RunCheck(const CheckMethod& method, const QfmlaTilingInfo& qfmlaInfo);
    void RegisterCheckers();

    std::vector<std::unique_ptr<QfmlaBaseChecker>> checkers_;
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // MIXED_QUANT_FLASH_MLA_CHECKER_H
