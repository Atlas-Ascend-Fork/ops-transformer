/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GBSAG_ARCH22_TEMPLATE_TILING_KEY_H
#define GBSAG_ARCH22_TEMPLATE_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

// Keep ordinary kernels ahead of deterministic ones. QSA uses Q_LAYOUT=1 for MLA and reads the tensor layout from
// tiling data.
ASCENDC_TPL_ARGS_DECL(GenericBlockSparseAttentionGrad, ASCENDC_TPL_BOOL_DECL(DETERMINISTIC, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(KV_TO_Q, 0, 1), ASCENDC_TPL_BOOL_DECL(IS_BF16, 0, 1),
                      ASCENDC_TPL_UINT_DECL(Q_LAYOUT, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2));

#define GBSAG_QSA_SEL(det, mla) \
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, det), ASCENDC_TPL_BOOL_SEL(KV_TO_Q, 0), \
                         ASCENDC_TPL_BOOL_SEL(IS_BF16, 1, 0), \
                         ASCENDC_TPL_UINT_SEL(Q_LAYOUT, ASCENDC_TPL_UI_LIST, mla))
#define GBSAG_MSA_SEL(det) \
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, det), ASCENDC_TPL_BOOL_SEL(KV_TO_Q, 1), \
                         ASCENDC_TPL_BOOL_SEL(IS_BF16, 0, 1), \
                         ASCENDC_TPL_UINT_SEL(Q_LAYOUT, ASCENDC_TPL_UI_LIST, 0, 1, 2))

ASCENDC_TPL_SEL(GBSAG_QSA_SEL(0, 0), GBSAG_QSA_SEL(0, 1), GBSAG_MSA_SEL(0), GBSAG_QSA_SEL(1, 0), GBSAG_QSA_SEL(1, 1),
                GBSAG_MSA_SEL(1));

#undef GBSAG_MSA_SEL
#undef GBSAG_QSA_SEL
#endif // GBSAG_ARCH22_TEMPLATE_TILING_KEY_H
