/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mixed_quant_flash_mla_tiling_arch35.h
 * \brief MixedQuantFlashMla arch35 tiling implementation
 */
#ifndef MIXED_QUANT_FLASH_MLA_TILING_IMPL_FP8_H_
#define MIXED_QUANT_FLASH_MLA_TILING_IMPL_FP8_H_

#include "register/tilingdata_base.h"
#include "exe_graph/runtime/tiling_context.h"
#include "../qfmla_tiling_info.h"
#include "tiling/tiling_api.h"
#include "../../op_kernel/arch35/mixed_quant_flash_mla_tiling_data.h"
#include "../../op_kernel/arch35/mixed_quant_flash_mla_template_tiling_key.h"

namespace optiling {
namespace mixed_quant_flash_mla {

class MixedQuantFlashMlaTilingA16C4Impl : public FiaTilingBase {
public:
    explicit MixedQuantFlashMlaTilingA16C4Impl(gert::TilingContext* context)
        : FiaTilingBase(context)
    {}
    ~MixedQuantFlashMlaTilingA16C4Impl() override = default;

    void InitTilingInfo(TilingInfo* tilingInfo) override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;

private:
    ge::graphStatus SetPlatMemoryInfo();
    void ComputeTilingData();
    void GenTilingKey();
    void CalcWorkspaceSize();
    void UpdateTilingKeyLayout();
    void UpdateTilingKeyConfig();
    void UpdateTilingKeyKvLayout();
    void UpdateTilingKeyQuantMode();
    void UpdateTilingKeyInfo();
    void SetQfmlaTilingData();
    void InitImplParam();
    void PrintAllTilingData();
    void CalcScheduleMode();
    void CalcNumBlocks(uint32_t aicNum);
    uint32_t CalcA16C4WorkCoreNum(uint32_t aicNum) const;
    bool UseA16C4SplitM32(uint32_t aicNum) const;
    void FillTiling();
    ge::graphStatus SetTilingData(MixedQuantFlashMlaTilingData& tilingData);
    bool CheckNeedInitOutput() const;

    MixedQuantFlashMlaTilingData tilingData_;
    QfmlaTilingKeyInfo tilingKeyInfo_;
    QfmlaPlatFormInfo platformInfo_;
    bool cuSeqLenQFlag_ = false;
    bool seqUsedQFlag_ = false;
    uint64_t tilingKey_ = 0;
    uint64_t workspaceSize_ = 0;
    ScheduleMode scheduleMode_ = ScheduleMode::BATCH_MODE;
    uint32_t numBlocks_ = 0;

    QfmlaTilingInfo* qfmlaInfo_ = nullptr;
};

} // namespace mixed_quant_flash_mla
} // namespace optiling
#endif // MIXED_QUANT_FLASH_MLA_TILING_IMPL_FP8_H_
