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
 * \file mask_checker.h
 * \brief Checker for mask_mode, attn_mask, win_left, win_right (文档约束: Mask参数组)
 */

#ifndef QFA_DIRECT_P_SOFTMAX_OP_HOST_CHECKERS_MASK_CHECKER_H_
#define QFA_DIRECT_P_SOFTMAX_OP_HOST_CHECKERS_MASK_CHECKER_H_

#include <map>
#include <numeric>
#include "tiling/tiling_api.h"
#include "base_checker.h"

namespace optiling {
namespace quant_flash_attn_direct_p_softmax {

class MaskChecker : public QfaBaseChecker {
public:
    MaskChecker() = default;
    ~MaskChecker() override = default;

    ge::graphStatus CheckSinglePara(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo) override;
    ge::graphStatus CheckParaExistence(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo) override;
    ge::graphStatus CheckFeature(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo) override;
    ge::graphStatus CheckMultiPara(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo) override;

private:
    // --- SinglePara ---
    ge::graphStatus CheckSingleParaMaskMode(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);
    ge::graphStatus CheckSingleParaAttnMask(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);
    ge::graphStatus CheckSingleParaWindowParams(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);

    // --- MultiPara: mask_mode 与 attn_mask 的存在性关系校验 ---
    ge::graphStatus CheckMaskModeAttnMaskConsistency(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);

    // --- Feature: quant_mode 与 mask_mode 取值约束 ---
    ge::graphStatus CheckMaskModeQuantMode(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);
};

} // namespace quant_flash_attn_direct_p_softmax
} // namespace optiling
#endif // QFA_DIRECT_P_SOFTMAX_OP_HOST_CHECKERS_MASK_CHECKER_H_
