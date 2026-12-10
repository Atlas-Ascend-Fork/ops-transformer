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
 * \file common_checker.h
 * \brief Common checker for layout, shape, dtype parameters (文档约束: 公共参数组)
 */

#ifndef QFA_DIRECT_P_SOFTMAX_OP_HOST_CHECKERS_COMMON_CHECKER_H_
#define QFA_DIRECT_P_SOFTMAX_OP_HOST_CHECKERS_COMMON_CHECKER_H_

#include <map>
#include <numeric>
#include "tiling/tiling_api.h"
#include "base_checker.h"

namespace optiling {
namespace quant_flash_attn_direct_p_softmax {

class CommonChecker : public QfaBaseChecker {
public:
    CommonChecker() = default;
    ~CommonChecker() override = default;

    ge::graphStatus CheckSinglePara(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo) override;
    ge::graphStatus CheckParaExistence(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo) override;
    ge::graphStatus CheckFeature(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo) override;
    ge::graphStatus CheckMultiPara(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo) override;

private:
    // --- Layout checks ---
    ge::graphStatus CheckSingleParaLayout(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);

    // --- Dtype/shapeDim checks (SinglePara) ---
    ge::graphStatus CheckSingleParaDtype(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);
    ge::graphStatus CheckSingleParaShapeDim(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);

    // --- Attr checks (SinglePara) ---
    ge::graphStatus CheckSingleParaSoftmaxScale(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);

    // --- ParaExistence: metadata (公共参数组) ---
    ge::graphStatus CheckMetadataExistence(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);

    // --- MultiPara: dtype consistency ---
    ge::graphStatus CheckDtypeConsistency(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);

    // --- Feature: axis & headNum cross-check ---
    ge::graphStatus CheckAxis(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);
    ge::graphStatus CheckHeadNum(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);
};

} // namespace quant_flash_attn_direct_p_softmax
} // namespace optiling
#endif // QFA_DIRECT_P_SOFTMAX_OP_HOST_CHECKERS_COMMON_CHECKER_H_
