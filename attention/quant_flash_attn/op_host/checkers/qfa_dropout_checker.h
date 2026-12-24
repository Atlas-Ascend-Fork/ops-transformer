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
 * \file qfa_dropout_checker.h
 * \brief Checker for dropout parameter group (dropout_p/seed/offset)
 */

#ifndef QUANT_FLASH_ATTN_DROPOUT_CHECKER_QUANT_FLASH_ATTN_H
#define QUANT_FLASH_ATTN_DROPOUT_CHECKER_QUANT_FLASH_ATTN_H

#include <string>
#include "base_checker_quant_flash_attn.h"

namespace optiling {
namespace quant_flash_attn {

class DropoutChecker : public QfaBaseChecker {
public:
    DropoutChecker() = default;
    ~DropoutChecker() override = default;

    ge::graphStatus CheckSinglePara(const QfaTilingInfo& qfaInfo) override;
    ge::graphStatus CheckParaExistence(const QfaTilingInfo& qfaInfo) override;
    ge::graphStatus CheckFeature(const QfaTilingInfo& qfaInfo) override;

private:
    static bool IsRngTensorPresent(const QfaOptionalParaInfo& param);
    ge::graphStatus CheckRngTensor(const QfaTilingInfo& qfaInfo, const QfaOptionalParaInfo& param,
                                   const std::string& name) const;
};

} // namespace quant_flash_attn
} // namespace optiling
#endif // QUANT_FLASH_ATTN_DROPOUT_CHECKER_QUANT_FLASH_ATTN_H
