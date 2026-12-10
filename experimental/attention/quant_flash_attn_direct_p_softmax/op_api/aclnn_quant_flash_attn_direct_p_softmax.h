/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QFA_DIRECT_P_SOFTMAX_OP_API_ACLNN_QUANT_FLASH_ATTN_DIRECT_P_SOFTMAX_H_
#define QFA_DIRECT_P_SOFTMAX_OP_API_ACLNN_QUANT_FLASH_ATTN_DIRECT_P_SOFTMAX_H_

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnQuantFlashAttnDirectPSoftmax的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_train_infer
 *
 * @param q                   [IN]  query tensor，FLOAT4_E2M1类型，BNSD布局，head dimension为128。
 * @param k                   [IN]  key tensor，FLOAT4_E2M1类型，BNSD布局，头数和head dimension与q一致。
 * @param v                   [IN]  value tensor，FLOAT4_E2M1类型，BNSD布局，shape与k一致。
 * @param qDescale            [IN]  query反量化scale，FLOAT8_E8M0类型，必须提供。
 * @param kDescale            [IN]  key反量化scale，FLOAT8_E8M0类型，必须提供。
 * @param vDescale            [IN]  value反量化scale，FLOAT8_E8M0类型，必须提供。
 * @param blockTableOptional  [IN]  当前不支持分页KV缓存，传nullptr。
 * @param pScaleOptional      [IN]  当前实现不使用外部P scale，传nullptr。
 * @param cuSeqlensQOptional  [IN]  可选。query的累积序列长度（前缀和），数据类型INT32。
 * @param cuSeqlensKvOptional [IN]  可选。kv的累积序列长度（前缀和），数据类型INT32。
 * @param sequsedQOptional    [IN]  可选。各batch中query的实际序列长度，数据类型INT32。
 * @param sequsedKvOptional   [IN]  可选。各batch中kv的实际序列长度，数据类型INT32。
 * @param sinksOptional       [IN]  当前不支持非空sink，传nullptr。
 * @param attnMaskOptional    [IN]  当前不支持attention mask，传nullptr。
 * @param metadataOptional    [IN]  实际必选。配套metadata算子生成的INT32任务切分数据。
 * @param quantMode           [IN]  量化模式，当前仅支持5，即MXFP4。
 * @param softmaxScale        [IN]  正的attention缩放系数；使用1/sqrt(D)时由调用方显式计算并传入。
 * @param maskMode            [IN]  当前仅支持0，即不使用掩码。
 * @param winLeft             [IN]  保留的窗口参数；当前maskMode=0不使用滑动窗口。
 * @param winRight            [IN]  保留的窗口参数；当前maskMode=0不使用滑动窗口。
 * @param maxSeqlenQ          [IN]  query最大序列长度；未提供sequsedQOptional时必须提供有效值。
 * @param maxSeqlenKV         [IN]  kv最大序列长度；未提供sequsedKvOptional时必须提供有效值。
 * @param layoutQ             [IN]  query布局，传"BNSD"。
 * @param layoutQDescale      [IN]  query descale布局，传"BNSD"。
 * @param layoutKv            [IN]  key/value布局，传"BNSD"。
 * @param layoutOut           [IN]  输出布局，传"BNSD"。
 * @param returnSoftmaxLse    [IN]  当前不支持LSE输出，传false。
 * @param attnOut             [OUT] 必选attention输出，BFLOAT16类型，BNSD布局。
 * @param softmaxLseOptional  [OUT] 当前不使用，传nullptr。
 * @param workspaceSize       [OUT] workspace大小（字节数）。
 * @param executor            [OUT] op执行器句柄，供第二段接口使用。
 * @return aclnnStatus 执行状态。ACLNN_SUCCESS表示成功。
 */
aclnnStatus aclnnQuantFlashAttnDirectPSoftmaxGetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* v, const aclTensor* qDescale, const aclTensor* kDescale,
    const aclTensor* vDescale, const aclTensor* blockTableOptional, const aclTensor* pScaleOptional,
    const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional,
    const aclTensor* sequsedKvOptional, const aclTensor* sinksOptional, const aclTensor* attnMaskOptional,
    const aclTensor* metadataOptional, int64_t quantMode, double softmaxScale, int64_t maskMode, int64_t winLeft,
    int64_t winRight, int64_t maxSeqlenQ, int64_t maxSeqlenKV, const char* layoutQ, const char* layoutQDescale,
    const char* layoutKv, const char* layoutOut, bool returnSoftmaxLse, const aclTensor* attnOut,
    const aclTensor* softmaxLseOptional, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnQuantFlashAttnDirectPSoftmax的第二段接口，用于执行计算。
 * @param workspace       [IN] 由第一段接口计算得到的workspace设备内存指针。
 * @param workspaceSize   [IN] workspace大小（字节数）。
 * @param executor        [IN] 第一段接口输出的op执行器句柄。
 * @param stream          [IN] 用于执行计算的acl stream。
 * @return aclnnStatus 执行状态。
 */
aclnnStatus aclnnQuantFlashAttnDirectPSoftmax(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                              const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // QFA_DIRECT_P_SOFTMAX_OP_API_ACLNN_QUANT_FLASH_ATTN_DIRECT_P_SOFTMAX_H_
