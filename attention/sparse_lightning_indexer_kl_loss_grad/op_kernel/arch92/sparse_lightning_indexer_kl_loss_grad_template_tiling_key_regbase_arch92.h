/* *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file sparse_lightning_indexer_kl_loss_grad_template_tiling_key_regbase_arch92.h
 * \brief
 */

#ifndef SPARSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_TEMPLATE_TILING_KEY_REGBASE_ARCH92_H
#define SPARSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_TEMPLATE_TILING_KEY_REGBASE_ARCH92_H

#include "ascendc/host_api/tiling/template_argument.h"

enum class LayoutTypeRegbase : uint8_t {
    LAYOUT_BSND = 0,
    LAYOUT_TND = 1,
    LAYOUT_NONE
};

namespace optiling::slikg::arch92 {
enum class TopKRangeRegbase : uint8_t {
    RANGE_0_2K = 0,
    RANGE_2K_8K = 1,
    RANGE_TND_SMALL_BATCH_512 = 2,
    RANGE_TND_LONG_DEFAULT = 3,
    RANGE_LONG_CAUSAL_PREFIX = 4,
    RANGE_TND_NARROW_RELU = 5,
    RANGE_TND_VERIFIED_REUSE = 6,
    RANGE_TND_RESIDENT_512 = 7,
    RANGE_TND_PREFETCH_512 = 8,
    RANGE_TND_SHORT_512 = 9,
    RANGE_TND_REUSED_RESIDENT = 10,
    RANGE_BSND_VERIFIED_RESIDENT = 11,
    RANGE_TND_MIXED_SHORT = 12,
    RANGE_TND_SHORT_CAUSAL_WINDOW = 13,
    RANGE_TND_SHORT_SHARED_KEYS = 14,
    RANGE_BSND_SINGLE_HEAD_PANEL = 15,
    RANGE_NONE
};
} // namespace optiling::slikg::arch92
using optiling::slikg::arch92::TopKRangeRegbase;

#define MQA_SPARSE 3 // 当前仅支持MQAsparseMode3
#define ASCENDC_TPL_4_BW 4

// 模板参数支持的范围定义
ASCENDC_TPL_ARGS_DECL(SparseLightningIndexerKLLossGrad, // 算子OpType
                      ASCENDC_TPL_UINT_DECL(TOPK_RANGE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3, 4, 5, 6, 7,
                                            8, 9, 10, 11, 12, 13, 14, 15),
                      ASCENDC_TPL_UINT_DECL(LAYOUT_Q, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, 0, 1), // 0为BSND 1为TND
                      ASCENDC_TPL_UINT_DECL(LAYOUT_KT, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, 0, 1),
                      ASCENDC_TPL_UINT_DECL(SPARSE_MODE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, 0, 3),
                      ASCENDC_TPL_BOOL_DECL(HAS_CU_SEQLENS_Q, 0, 1), ASCENDC_TPL_BOOL_DECL(HAS_CU_SEQLENS_K, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(HAS_SEQUSED_Q, 0, 1), ASCENDC_TPL_BOOL_DECL(HAS_SEQUSED_K, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(HAS_CMP_RESIDUAL_K, 0, 1), ASCENDC_TPL_BOOL_DECL(DETERMINISTIC, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(COMPENSATE_GRAD, 0, 1), );

// 支持的模板参数组合
// 用于调用GET_TPL_TILING_KEY获取TilingKey时，接口内部校验TilingKey是否合法
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 0),
                         ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 0),
                         ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 0),
                         ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 0, 3),
                         ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 0), ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 0),
                         ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0, 1), ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 0, 1), ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(optiling::SparseLightningIndexerGradRegBaseTilingData))

        ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 0),
                             ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 0),
                             ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 0),
                             ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 0),
                             ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 1), ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 0, 1),
                             ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0), ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0),
                             ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 0), ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0),
                             ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                             ASCENDC_TPL_TILING_STRUCT_SEL(optiling::SparseLightningIndexerGradRegBaseTilingData))

            ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 0),
                                 ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 0),
                                 ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 0),
                                 ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 0),
                                 ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 0), ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 1),
                                 ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0), ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0),
                                 ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 0), ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0),
                                 ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                                 ASCENDC_TPL_TILING_STRUCT_SEL(optiling::SparseLightningIndexerGradRegBaseTilingData))

                ASCENDC_TPL_ARGS_SEL(
                    ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 0),
                    ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 1),
                    ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 1),
                    ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 0, 3),
                    ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 1), ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 1),
                    ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0, 1), ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0, 1),
                    ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 0, 1), ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0, 1),
                    ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                    ASCENDC_TPL_TILING_STRUCT_SEL(optiling::SparseLightningIndexerGradRegBaseTilingData))

                    ASCENDC_TPL_ARGS_SEL(
                        ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 2, 7, 8, 9),
                        ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 1),
                        ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 1),
                        ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 3),
                        ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 1), ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 1),
                        ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0), ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0),
                        ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 1), ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0),
                        ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                        ASCENDC_TPL_TILING_STRUCT_SEL(optiling::SparseLightningIndexerGradRegBaseTilingData))

                        ASCENDC_TPL_ARGS_SEL(
                            ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 3, 5, 6),
                            ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 1),
                            ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 1),
                            ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 0),
                            ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 1), ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 1),
                            ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0), ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0),
                            ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 0), ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0),
                            ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                            ASCENDC_TPL_TILING_STRUCT_SEL(optiling::SparseLightningIndexerGradRegBaseTilingData))

                            ASCENDC_TPL_ARGS_SEL(
                                ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 3, 5, 6),
                                ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 1),
                                ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 1),
                                ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 0),
                                ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 1), ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 1),
                                ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 1), ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 1),
                                ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 0), ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0),
                                ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                                ASCENDC_TPL_TILING_STRUCT_SEL(optiling::SparseLightningIndexerGradRegBaseTilingData))

                                ASCENDC_TPL_ARGS_SEL(
                                    ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 4),
                                    ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 1),
                                    ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 1),
                                    ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 3),
                                    ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 1),
                                    ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 1), ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 1),
                                    ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0), ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 1),
                                    ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0), ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                                    ASCENDC_TPL_TILING_STRUCT_SEL(
                                        optiling::SparseLightningIndexerGradRegBaseTilingData))

                                    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 4),
                                                         ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 0),
                                                         ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 0),
                                                         ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 3),
                                                         ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 0),
                                                         ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 0),
                                                         ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0),
                                                         ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 1),
                                                         ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 1),
                                                         ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0),
                                                         ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                                                         ASCENDC_TPL_TILING_STRUCT_SEL(
                                                             optiling::SparseLightningIndexerGradRegBaseTilingData))

                                        ASCENDC_TPL_ARGS_SEL(
                                            ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 10, 12),
                                            ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 1),
                                            ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 1),
                                            ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 0, 3),
                                            ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 1),
                                            ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 1),
                                            ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0, 1),
                                            ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0, 1),
                                            ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 0, 1),
                                            ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0),
                                            ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                                            ASCENDC_TPL_TILING_STRUCT_SEL(
                                                optiling::SparseLightningIndexerGradRegBaseTilingData))

                                            ASCENDC_TPL_ARGS_SEL(
                                                ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 11, 15),
                                                ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 0),
                                                ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 0),
                                                ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 3),
                                                ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 0),
                                                ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 0),
                                                ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 1),
                                                ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0),
                                                ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 1),
                                                ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0),
                                                ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                                                ASCENDC_TPL_TILING_STRUCT_SEL(
                                                    optiling::SparseLightningIndexerGradRegBaseTilingData))

                                                ASCENDC_TPL_ARGS_SEL(
                                                    ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 11),
                                                    ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 0),
                                                    ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 0),
                                                    ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 0),
                                                    ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 0),
                                                    ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 0),
                                                    ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0),
                                                    ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0),
                                                    ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 0),
                                                    ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0),
                                                    ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                                                    ASCENDC_TPL_TILING_STRUCT_SEL(
                                                        optiling::SparseLightningIndexerGradRegBaseTilingData))

                                                    ASCENDC_TPL_ARGS_SEL(
                                                        ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 13),
                                                        ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 1),
                                                        ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 1),
                                                        ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 3),
                                                        ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 1),
                                                        ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 1),
                                                        ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0),
                                                        ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 1),
                                                        ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 1),
                                                        ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0),
                                                        ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                                                        ASCENDC_TPL_TILING_STRUCT_SEL(
                                                            optiling::SparseLightningIndexerGradRegBaseTilingData))

                                                        ASCENDC_TPL_ARGS_SEL(
                                                            ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST, 14),
                                                            ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 1),
                                                            ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 1),
                                                            ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST, 0,
                                                                                 3),
                                                            ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 1),
                                                            ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 1),
                                                            ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0),
                                                            ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 1),
                                                            ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 0, 1),
                                                            ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0),
                                                            ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                                                            ASCENDC_TPL_TILING_STRUCT_SEL(
                                                                optiling::SparseLightningIndexerGradRegBaseTilingData))

                                                            ASCENDC_TPL_ARGS_SEL(
                                                                ASCENDC_TPL_UINT_SEL(TOPK_RANGE, ASCENDC_TPL_UI_LIST,
                                                                                     10),
                                                                ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST, 0),
                                                                ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST, 0),
                                                                ASCENDC_TPL_UINT_SEL(SPARSE_MODE, ASCENDC_TPL_UI_LIST,
                                                                                     0, 3),
                                                                ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 0),
                                                                ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 0),
                                                                ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0, 1),
                                                                ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0, 1),
                                                                ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 0, 1),
                                                                ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 0),
                                                                ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 0),
                                                                ASCENDC_TPL_TILING_STRUCT_SEL(
                                                                    optiling::
                                                                        SparseLightningIndexerGradRegBaseTilingData))

                                                                ASCENDC_TPL_ARGS_SEL(
                                                                    ASCENDC_TPL_UINT_SEL(TOPK_RANGE,
                                                                                         ASCENDC_TPL_UI_LIST, 0),
                                                                    ASCENDC_TPL_UINT_SEL(LAYOUT_Q, ASCENDC_TPL_UI_LIST,
                                                                                         1),
                                                                    ASCENDC_TPL_UINT_SEL(LAYOUT_KT, ASCENDC_TPL_UI_LIST,
                                                                                         1),
                                                                    ASCENDC_TPL_UINT_SEL(SPARSE_MODE,
                                                                                         ASCENDC_TPL_UI_LIST, 0, 3),
                                                                    ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 1),
                                                                    ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 1),
                                                                    ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0, 1),
                                                                    ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0, 1),
                                                                    ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 0, 1),
                                                                    ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 1),
                                                                    ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 1),
                                                                    ASCENDC_TPL_TILING_STRUCT_SEL(
                                                                        optiling::
                                                                            SparseLightningIndexerGradRegBaseTilingData))

                                                                    ASCENDC_TPL_ARGS_SEL(
                                                                        ASCENDC_TPL_UINT_SEL(TOPK_RANGE,
                                                                                             ASCENDC_TPL_UI_LIST, 0),
                                                                        ASCENDC_TPL_UINT_SEL(LAYOUT_Q,
                                                                                             ASCENDC_TPL_UI_LIST, 0),
                                                                        ASCENDC_TPL_UINT_SEL(LAYOUT_KT,
                                                                                             ASCENDC_TPL_UI_LIST, 0),
                                                                        ASCENDC_TPL_UINT_SEL(SPARSE_MODE,
                                                                                             ASCENDC_TPL_UI_LIST, 0, 3),
                                                                        ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_Q, 0),
                                                                        ASCENDC_TPL_BOOL_SEL(HAS_CU_SEQLENS_K, 0),
                                                                        ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_Q, 0, 1),
                                                                        ASCENDC_TPL_BOOL_SEL(HAS_SEQUSED_K, 0, 1),
                                                                        ASCENDC_TPL_BOOL_SEL(HAS_CMP_RESIDUAL_K, 0, 1),
                                                                        ASCENDC_TPL_BOOL_SEL(DETERMINISTIC, 1),
                                                                        ASCENDC_TPL_BOOL_SEL(COMPENSATE_GRAD, 1),
                                                                        ASCENDC_TPL_TILING_STRUCT_SEL(
                                                                            optiling::
                                                                                SparseLightningIndexerGradRegBaseTilingData)));
#endif // SPARSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_TEMPLATE_TILING_KEY_REGBASE_ARCH92_H
