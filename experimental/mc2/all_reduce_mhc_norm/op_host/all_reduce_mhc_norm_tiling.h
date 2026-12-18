/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file all_reduce_mhc_norm_tiling.h
 * \brief
 */

#ifndef ALL_REDUCE_MHC_NORM_ACLNN_TILING_H
#define ALL_REDUCE_MHC_NORM_ACLNN_TILING_H

#include <cstdint>

#include "exe_graph/runtime/tiling_context.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"

namespace optiling {

// CommContext is passed directly as the first input tensor. The framework
// tiling blob carries only the compute parameter image.
BEGIN_TILING_DATA_DEF(AllReduceMhcNormTilingData)
TILING_DATA_FIELD_DEF(uint32_t, worldSize);
TILING_DATA_FIELD_DEF(float, normEps);
TILING_DATA_FIELD_DEF(float, hcEps);
TILING_DATA_FIELD_DEF(uint32_t, hcMult);
TILING_DATA_FIELD_DEF(uint32_t, sinkhornIters);
TILING_DATA_FIELD_DEF(uint32_t, tokenCount);
TILING_DATA_FIELD_DEF(uint32_t, aivNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AllReduceMhcNorm, AllReduceMhcNormTilingData)

ge::graphStatus Tiling(gert::TilingContext* context);
ge::graphStatus TilingParse(gert::TilingParseContext* context);

} // namespace optiling

#endif // ALL_REDUCE_MHC_NORM_ACLNN_TILING_H
