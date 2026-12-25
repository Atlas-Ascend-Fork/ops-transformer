/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
using namespace AscendC;
using namespace matmul;
#include "../../grouped_matmul/op_kernel/arch35/grouped_matmul_tiling_data_apt.h"
#include "../../grouped_matmul_swiglu_quant_v2/op_kernel/arch35/grouped_matmul_swiglu_quant_v2_tensor_api_tiling_data.h"
#include "arch35/grouped_matmul_activation_tiling_key.h"
#if GMM_ACTIVATION_ND_INPUT
#include "../../grouped_matmul/op_kernel/arch35/non_quant/grouped_matmul_swiglu_kernel_arch35.h"
#else
#include "../../grouped_matmul_swiglu_quant_v2/op_kernel/arch35/grouped_matmul_tensor_api_swiglu_quant_v2_mxfp8_kernel.h"
#endif

template <uint64_t LAYOUT_KEY>
__global__ __aicore__ void grouped_matmul_activation(GM_ADDR x, GM_ADDR xScale, GM_ADDR groupList, GM_ADDR weight,
                                                     GM_ADDR weightScale, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
                                                     GM_ADDR tiling)
{
#if GMM_ACTIVATION_ND_INPUT && GMMA_ND_SINGLE_AIV
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
    // Both ND and MXFP4 require SoC initialization. Save CTRL[60] first because InitSocState can overwrite it.
    constexpr uint32_t OVERFLOW_CTRL_BIT = 60;
    const int64_t overflowMode = AscendC::GetCtrlSpr<OVERFLOW_CTRL_BIT, OVERFLOW_CTRL_BIT>();
    AscendC::InitSocState();
    AscendC::SetCtrlSpr<OVERFLOW_CTRL_BIT, OVERFLOW_CTRL_BIT>(0);
    (void)bias;
#if GMM_ACTIVATION_ND_INPUT
    (void)xScale;
    (void)weightScale;
    (void)workspace;
    REGISTER_TILING_DEFAULT(GroupedMatmulTilingData::GMMNoQuantSwigluTilingData);
#else
    REGISTER_TILING_DEFAULT(GroupedMatmulSwigluQuantV2TensorApi::GMMSwigluQuantV2TensorApiTilingData);
#endif
    constexpr bool transposeWeight = (LAYOUT_KEY & 1U) != 0;
#if GMM_ACTIVATION_ND_INPUT
    if constexpr (LAYOUT_KEY == 4 || LAYOUT_KEY == 5) {
        GET_TILING_DATA_WITH_STRUCT(GroupedMatmulTilingData::GMMNoQuantSwigluTilingData, tilingData, tiling);
        using LayoutB =
            AscendC::Std::conditional_t<transposeWeight, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
        constexpr uint64_t outModel =
            GMMA_ND_SINGLE_AIV ? Blaze::Gemm::ND_ALIG_1V1_FIXPIPE : Blaze::Gemm::ND_ALIG_1V2_FIXPIPE;
        GROUPED_MATMUL::GroupedMatMulSwigluKernel<asc::te::nd_ext_layout_ptn, LayoutB, outModel>(x, weight, groupList,
                                                                                                 y, tilingData);
    }
#else
    if constexpr (LAYOUT_KEY == 0 || LAYOUT_KEY == 1) {
        using LayoutB = AscendC::Std::conditional_t<transposeWeight, asc::te::zn_layout_ptn, asc::te::nz_layout_ptn>;
        GmmTensorApiSwigluQuantMxFp8Kernel<asc::te::nd_ext_layout_ptn, LayoutB, true>(
            x, weight, weightScale, xScale, nullptr, nullptr, groupList, y, nullptr, workspace, tiling);
    }
#endif
    AscendC::SetCtrlSpr<OVERFLOW_CTRL_BIT, OVERFLOW_CTRL_BIT>(overflowMode);
}
