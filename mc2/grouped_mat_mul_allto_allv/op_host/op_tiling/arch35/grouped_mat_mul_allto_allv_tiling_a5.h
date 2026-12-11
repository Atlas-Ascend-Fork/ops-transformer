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
 * \file grouped_mat_mul_allto_allv_tiling_a5.h
 */
#ifndef MC2_GROUPED_MATMUL_ALLTO_ALLV_TILING_A5_H
#define MC2_GROUPED_MATMUL_ALLTO_ALLV_TILING_A5_H

#include "../grouped_mat_mul_allto_allv_tiling.h"
#include "../../../op_kernel/grouped_mat_mul_allto_allv_tiling.h"

namespace optiling {
// A5/A6 implementation. The common class retains its legacy tiling lifecycle.
class GroupedMatmulAllToAllvApaceTiling : public GroupedMatmulAllToAllvTiling {
public:
    explicit GroupedMatmulAllToAllvApaceTiling(gert::TilingContext* context)
        : GroupedMatmulAllToAllvTiling(context)
    {}

protected:
    bool IsCapable() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetWorkspaceSize() override;

private:
    bool CheckApaceImplCapable() const;
    bool usingApaceImpl_{false};
    ge::graphStatus SetGmmA2avWorkspaceInfo() override;
    ge::graphStatus DoApaceGmmTiling(uint32_t groups, uint64_t m, uint64_t n, uint64_t k, ge::DataType dtype,
                                     GroupedTilingData& out);
    Apace::GroupedMatmulAlltoAllvTilingData apaceTilingData_{};
};
} // namespace optiling

#endif
