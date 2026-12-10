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
 * \file grouped_matmul_swiglu_quant_v2_kgroup_tiling.h
 * \brief K-group tiling for DAV_3510 A8W4 WeightNZ grouped matmul SwiGLU quant v2.
 */
#ifndef GROUPED_MATMUL_SWIGLU_QUANT_V2_KGROUP_TILING_H
#define GROUPED_MATMUL_SWIGLU_QUANT_V2_KGROUP_TILING_H

#include <cstdint>
#include "op_host/tiling_base.h"
#include "../../../op_kernel/arch35/grouped_matmul_swiglu_quant_v2_tensor_api_tiling_data.h"

namespace optiling {

class __attribute__((visibility("default"))) GroupedMatmulSwigluQuantV2KGroupTiling
    : public Ops::Transformer::OpTiling::TilingBaseClass {
public:
    explicit GroupedMatmulSwigluQuantV2KGroupTiling(gert::TilingContext* context)
        : Ops::Transformer::OpTiling::TilingBaseClass(context)
    {
        Reset();
    }
    ~GroupedMatmulSwigluQuantV2KGroupTiling() override = default;

    void Reset(gert::TilingContext* context) override
    {
        Ops::Transformer::OpTiling::TilingBaseClass::Reset(context);
        Reset();
    }

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    [[nodiscard]] uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

private:
    void Reset();
    static uint64_t SelectL1KByGroup(uint32_t quantGroupNum, uint64_t groupK, uint64_t l1Size);
    [[nodiscard]] bool CheckOnChipMemoryBudget(uint64_t kl) const;
    bool ComputeQuantRowsPerPass(uint64_t h, uint32_t& quantRowsPerPass) const;

    GroupedMatmulSwigluQuantV2KGroup::GroupedMatmulSwigluQuantV2KGroupTilingData data_{};
    uint32_t aivNum_ = 0U;
    NpuArch npuArch_ = NpuArch::DAV_3510;
};

} // namespace optiling

#endif // GROUPED_MATMUL_SWIGLU_QUANT_V2_KGROUP_TILING_H
