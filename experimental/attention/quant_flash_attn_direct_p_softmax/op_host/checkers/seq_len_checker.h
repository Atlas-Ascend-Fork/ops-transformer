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
 * \file seq_len_checker.h
 * \brief Checker for cu_seqlens_q/kv, seqused_q/kv, max_seqlen_q/kv (文档约束: SeqLengths参数组)
 */

#ifndef QFA_DIRECT_P_SOFTMAX_OP_HOST_CHECKERS_SEQ_LEN_CHECKER_H_
#define QFA_DIRECT_P_SOFTMAX_OP_HOST_CHECKERS_SEQ_LEN_CHECKER_H_

#include <map>
#include <numeric>
#include "tiling/tiling_api.h"
#include "base_checker.h"

namespace optiling {
namespace quant_flash_attn_direct_p_softmax {

class SeqLenChecker : public QfaBaseChecker {
public:
    SeqLenChecker() = default;
    ~SeqLenChecker() override = default;

    ge::graphStatus CheckSinglePara(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo) override;
    ge::graphStatus CheckParaExistence(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo) override;
    ge::graphStatus CheckFeature(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo) override;
    ge::graphStatus CheckMultiPara(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo) override;

private:
    // --- SinglePara ---
    ge::graphStatus CheckSingleParaSequsedQ(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);
    ge::graphStatus CheckSingleParaSequsedKv(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);
    ge::graphStatus CheckSingleParaCuSeqlensQ(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);
    ge::graphStatus CheckSingleParaCuSeqlensKv(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);
    ge::graphStatus CheckSingleParaMaxSeqlenQ(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);
    ge::graphStatus CheckSingleParaMaxSeqlenKv(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);

    // --- Feature: 非TND时 seqused 与 max_seqlen 至少传1组 ---
    // 文档约束:
    //   layout_q 不为 TND 时, seqused_q 与 max_seqlen_q 至少传入其中一个
    //   layout_kv 不为 TND 且不为 PA 场景时, seqused_kv 与 max_seqlen_kv 至少传入其中一个
    ge::graphStatus CheckSequsedMaxSeqlenAtLeastOne(const QuantFlashAttnDirectPSoftmaxTilingInfo& qfaInfo);
};

} // namespace quant_flash_attn_direct_p_softmax
} // namespace optiling
#endif // QFA_DIRECT_P_SOFTMAX_OP_HOST_CHECKERS_SEQ_LEN_CHECKER_H_
