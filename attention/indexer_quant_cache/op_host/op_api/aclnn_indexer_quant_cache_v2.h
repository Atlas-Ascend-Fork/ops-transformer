/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_INDEXER_QUANT_CACHE_V2_H_
#define OP_API_INC_LEVEL2_ACLNN_INDEXER_QUANT_CACHE_V2_H_

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnIndexerQuantCacheV2的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_train
 *
 * @param [in,out] cacheRef: 待原地更新的分页KV Cache，四维ND张量[blockNum, blockSize, 1, headDim]（dim2固定为1，
 *        仅在blockNum维支持非连续）。数据类型支持FLOAT8_E4M3FN、FLOAT8_E5M2、UINT8、FLOAT4_E2M1、FLOAT4_E1M2、HIFLOAT4，
 *        需与quantMode、scaleAlg匹配。
 * @param [in,out] cacheScaleRef: 待原地更新的量化scale，四维ND张量[blockNum, blockSize, 1, scaleHeadDim]
 *        （HiFloat8模式下保持原值不变）。数据类型支持FLOAT、FLOAT8_E8M0、HIFLOAT4_SCALE，需与quantMode匹配。
 * @param [in] x: 待量化的激活输入张量，支持ND格式，shape为[..., d]（d须为32的倍数，HiFloat4须为64的倍数，d<=8192）。
 *        数据类型支持FLOAT16、BFLOAT16。
 * @param [in] slotMapping: token到cache slot的索引映射，ND格式INT32张量，shape与x去掉最后一维一致，
 *        取值范围[-1, num_slots-1]，-1表示跳过该token。
 * @param [in] quantMode: 量化模式，支持0（MX-FP8）、1（Normal）、2（HiFloat8）、3（MX-FP4）、4（HiFloat4），
 *        scaleAlg=1时支持3（E2M1）和4。
 * @param [in] roundScale: Normal模式下是否将scale向上取到2的幂，仅在scaleAlg=0且quantMode=1时生效。
 * @param [in] xScale: HiFloat8模式下的全局scale乘数，仅在scaleAlg=0且quantMode=2时生效。
 * @param [in] scaleAlg: 量化scale算法选择，支持0（保持原量化算法）、
 *        1（MX-FP4 E2M1采用FP32向上取2的幂，HiFloat4采用无偏量化）。
 * @param [out] workspaceSize: 返回需要在Device侧申请的workspace大小。
 * @param [out] executor: 返回算子执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回状态码，成功返回ACLNN_SUCCESS。
 */
aclnnStatus aclnnIndexerQuantCacheV2GetWorkspaceSize(aclTensor* cacheRef, aclTensor* cacheScaleRef, const aclTensor* x,
                                                     const aclTensor* slotMapping, int64_t quantMode, bool roundScale,
                                                     float xScale, int64_t scaleAlg, uint64_t* workspaceSize,
                                                     aclOpExecutor** executor);

/**
 * @brief aclnnIndexerQuantCacheV2的第二段接口，用于执行计算。
 *
 * @param [in] workspace: 在Device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在Device侧申请的workspace大小，由aclnnIndexerQuantCacheV2GetWorkspaceSize获取。
 * @param [in] executor: 算子执行器，包含了算子计算流程。
 * @param [in] stream: 指定执行任务的Stream。
 * @return aclnnStatus: 返回状态码，成功返回ACLNN_SUCCESS。
 */
aclnnStatus aclnnIndexerQuantCacheV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_INDEXER_QUANT_CACHE_V2_H_
