/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_SPARSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_H
#define ACLNN_SPARSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_H

#include "aclnn/acl_meta.h"
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief The first interface of aclnnSparseLightningIndexerKLLossGrad
 * calculates the workspace size based on the specific calculation process.
 * @domain aclnn_ops_infer
 * @param [in] q: Query tensor of the Lightning Indexer.
 * @param [in] k: Key tensor of the Lightning Indexer.
 * @param [in] w: Per-head weights for the indexer logits.
 * @param [in] sparseIndices: Top-k key indices for each query.
 * @param [in] attnSoftmaxL1Norm: Main attention scores averaged over heads, before L1 normalization over keys.
 * @param [in] cuSeqLensQOptional: Cumulative query lengths, required for TND queries. Starts at 0 and has B+1 entries.
 * @param [in] cuSeqLensKOptional: Cumulative key lengths, required for TND keys. Starts at 0 and has B+1 entries.
 * @param [in] seqUsedQOptional: Optional number of query tokens used in each batch element.
 * @param [in] seqUsedKOptional: Optional number of key tokens used in each batch element.
 * @param [in] cmpResidualKOptional: Per-batch key compression residual, required when maskMode is 3 and cmpRatio != 1.
 * @param [in] metadataOptional: Core partitioning metadata from aclnnSparseLightningIndexerKLLossGradMetadata.
 * Required on Atlas A2/A3 when either seqUsedQOptional or seqUsedKOptional is supplied.
 * @param [in] layoutQ: Layout of the query-side tensors and outputs.
 * @param [in] layoutK: Layout of the key tensor and its gradient.
 * @param [in] maskMode: Attention mask mode.
 * @param [in] cmpRatio: Compression ratio in the range [1, 128].
 * @param [out] dq: Gradient of q. Must be contiguous.
 * @param [out] dk: Gradient of k. Must be contiguous.
 * @param [out] dw: Gradient of w. Must be contiguous.
 * @param [out] softmaxOut: Indexer softmax probabilities for subsequent loss computation. Must be contiguous.
 * @param [out] workspaceSize: Required workspace size in bytes.
 * @param [out] executor: Executor to pass to the second interface.
 * @return ACLNN_SUCCESS on success, or an error status. A non-contiguous output returns ACLNN_ERR_PARAM_INVALID
 * (161002).
 */
__attribute__((visibility("default"))) aclnnStatus aclnnSparseLightningIndexerKLLossGradGetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* w, const aclTensor* sparseIndices,
    const aclTensor* attnSoftmaxL1Norm, const aclTensor* cuSeqLensQOptional, const aclTensor* cuSeqLensKOptional,
    const aclTensor* seqUsedQOptional, const aclTensor* seqUsedKOptional, const aclTensor* cmpResidualKOptional,
    const aclTensor* metadataOptional, char* layoutQ, char* layoutK, int64_t maskMode, int64_t cmpRatio,
    const aclTensor* dq, const aclTensor* dk, const aclTensor* dw, const aclTensor* softmaxOut, uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief The second interface of aclnnSparseLightningIndexerKLLossGrad is used to perform calculations.
 * @param [in] workspace: Device workspace allocated for this execution.
 * @param [in] workspaceSize: Workspace size in bytes obtained from the first interface.
 * @param [in] executor: Executor returned by the first interface.
 * @param [in] stream: ACL stream on which to execute the operator.
 * @return ACLNN_SUCCESS on success, or an error status.
 */
__attribute__((visibility("default"))) aclnnStatus aclnnSparseLightningIndexerKLLossGrad(void* workspace,
                                                                                         uint64_t workspaceSize,
                                                                                         aclOpExecutor* executor,
                                                                                         const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_SPARSE_LIGHTNING_INDEXER_KL_LOSS_GRAD_H
