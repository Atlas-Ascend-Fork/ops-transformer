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
 * \file quant_flash_attn_direct_p_softmax_tiling.cpp
 * \brief QuantFlashAttnDirectPSoftmax Tiling主入口
 */

#include <cmath>
#include "quant_flash_attn_direct_p_softmax_tiling.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "quant_flash_attn_direct_p_softmax_tiling_info.h"
#include "quant_flash_attn_direct_p_softmax_tiling_info_parser.h"
#include "checkers/qfa_checker.h"
#include "../common/op_host/fia_tiling_templates_registry.h"

using namespace ge;
using namespace optiling::quant_flash_attn_direct_p_softmax;

namespace optiling {

struct QuantFlashAttnDirectPSoftmaxCompileInfo {
    uint32_t aivNum;
    uint32_t aicNum;
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0cSize;
    uint64_t l2CacheSize;
    platform_ascendc::SocVersion socVersion;
    NpuArch npuArch;
};

DIRECT_P_SOFTMAX_EXTERN_C ge::graphStatus TilingQuantFlashAttnDirectPSoftmax(gert::TilingContext* context)
{
    OP_LOGW(context, "QuantFlashAttnDirectPSoftmax TilingQuantFlashAttnDirectPSoftmax start.");

    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(context, "platformInfoPtr is null"), return ge::GRAPH_FAILED);

    QuantFlashAttnDirectPSoftmaxTilingInfo faInfo;
    QuantFlashAttnDirectPSoftmaxTilingInfoParser faInfoParser(context, faInfo);
    if (faInfoParser.Parse() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    QfaChecker faChecker;
    faChecker.Init(faInfo);
    // Check函数只做校验，不能修改faInfo中的信息
    if (faChecker.Process(faInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGI(context, "QuantFlashAttnDirectPSoftmax Tiling bSize:%ld.", faInfo.bSize);
    return DirectPSoftmaxTilingRegistry::GetInstance().DoTilingImpl(context, &faInfo);
}

DIRECT_P_SOFTMAX_EXTERN_C ge::graphStatus TilingPrepareForQuantFlashAttnDirectPSoftmax(
    gert::TilingParseContext* context)
{
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(context, "platformInfoPtr is null"), return ge::GRAPH_FAILED);
    auto compileInfoPtr = context->GetCompiledInfo<QuantFlashAttnDirectPSoftmaxCompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context, "compileInfoPtr is null"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->socVersion = ascendcPlatform.GetSocVersion();
    compileInfoPtr->npuArch = ascendcPlatform.GetCurNpuArch();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2CacheSize);

    return ge::GRAPH_SUCCESS;
}

// 注册tiling函数：
IMPL_OP_OPTILING(QuantFlashAttnDirectPSoftmax)
    .Tiling(TilingQuantFlashAttnDirectPSoftmax)
    .TilingParse<QuantFlashAttnDirectPSoftmaxCompileInfo>(TilingPrepareForQuantFlashAttnDirectPSoftmax);

} // namespace optiling
