# aclnnLightningIndexerV3

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:54:46.978Z pushedAt=2026-11-25T07:56:01.819Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Operator function: aclnnLightningIndexerV3 is the candidate (two-level TopK candidate source) extension API of [aclnnLightningIndexerV2](./aclnnLightningIndexerV2.md). It adds two attributes, `candidateTopkBlocks` and `candidateBlockSize`, and two outputs, `candidateBlockIndices` and `candidateBlockLength`, on top of the V2 prototype. The basic computation process is consistent with V2: the top-k position indices corresponding to each token are obtained through a series of operations.

- Two-level TopK candidate source mode:

  When the attribute `candidateTopkBlocks` is passed a value other than -1 (-1 means disabled), the operator executes block-level candidate selection in parallel with position-level Top-k: the correlation scores of each token on the compressed K position space are partitioned into blocks of `candidateBlockSize` positions (the maximum score is taken within a block, the tail block is padded with -inf, and the block containing the latest reachable token is forcibly selected). The top `candidateTopkBlocks` block numbers are selected by score and written to the `candidateBlockIndices` output for downstream aclnnSparseLightningIndexer (consumer mode) two-level TopK consumption. The candidate block number is the relative block number within the batch (block j covers the compressed position range [j×candidateBlockSize, (j+1)×candidateBlockSize)). Invalid slots are filled with -1, `outputIdxOffset` is not accumulated, and the slot order is not a consumption constraint (consumed as a set). This mode does not affect the computation results of `sparseIndices`/`sparseValues`. `candidateBlockLength` is a reserved API and always outputs an empty tensor with shape (0,).

- Compatibility with V2: when `candidateTopkBlocks` is passed -1 (disabled), the behavior of this API is exactly consistent with aclnnLightningIndexerV2 (the two candidate outputs are empty tensors with shape (0,), and nullptr can be passed to be filled by the API internally). Callers that do not need the candidate capability are recommended to use aclnnLightningIndexerV2 directly.

## Prototype

The operator execution API is a [two-phase API](../../../docs/en/context/two_phase_api.md). The "aclnnLightningIndexerV3GetWorkspaceSize" API must be called first to obtain the workspace size required for computation and the executor that includes the operator computation flow, and then the "aclnnLightningIndexerV3" API is called to execute the computation.

```Cpp
aclnnStatus aclnnLightningIndexerV3GetWorkspaceSize(
    const aclTensor     *q,
    const aclTensor     *k,
    const aclTensor     *w,
    const aclTensor     *cuSeqlensQOptional,
    const aclTensor     *cuSeqlensKOptional,
    const aclTensor     *sequsedQOptional,
    const aclTensor     *sequsedKOptional,
    const aclTensor     *cmpResidualKOptional,
    const aclTensor     *blockTableOptional,
    const aclTensor     *outputIdxOffsetOptional,
    const aclTensor     *metadataOptional,
    int64_t              topk,
    int64_t              maxSeqlenQ,
    char                *layoutQOptional,
    char                *layoutKOptional,
    int64_t              maskMode,
    int64_t              cmpRatio,
    int64_t              returnValue,
    int64_t              candidateTopkBlocks,
    int64_t              candidateBlockSize,
    const aclTensor     *sparseIndices,
    const aclTensor     *sparseValues,
    const aclTensor     *candidateBlockIndices,
    const aclTensor     *candidateBlockLength,
    uint64_t            *workspaceSize,
    aclOpExecutor       **executor)
```

```Cpp
aclnnStatus aclnnLightningIndexerV3(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    aclrtStream       stream)
```

## aclnnLightningIndexerV3GetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1601px"><colgroup>
  <col style="width: 240px">
  <col style="width: 132px">
  <col style="width: 232px">
  <col style="width: 330px">
  <col style="width: 233px">
  <col style="width: 119px">
  <col style="width: 215px">
  <col style="width: 100px">
  </colgroup>
    <thead>
    <tr>
    <th>Parameter</th>
    <th>Input/Output</th>
    <th>Description</th>
    <th>Instruction</th>
    <th>Data Type</th>
    <th>Data Format</th>
    <th>Dimension (shape)</th>
    <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
    <td>q (aclTensor*)</td>
    <td>Input</td>
    <td>Input Q in the formula. Supported shapes:
        <ul><li>When layoutQOptional is BSND, the shape is (B,S1,N1,D).</li><li>When layoutQOptional is TND, the shape is (T1,N1,D).</li></ul></td>
    <td>Null tensor is not supported.</td>
    <td>BFLOAT16, FLOAT16</td>
    <td>ND</td>
    <td>3-4</td>
    <td>x</td>
    </tr>
    <tr>
    <td>k (aclTensor*)</td>
    <td>Input</td>
    <td>Input K in the formula. Supported shapes:
        <ul><li>When layoutKOptional is PA_BBND, the shape is (block_num, block_size, N2, D).</li><li>When layoutKOptional is BSND, the shape is (B, S2, N2, D).</li><li>When layoutKOptional is TND, the shape is (T2, N2, D).</li></ul></td>
    <td><ul><li>Null tensor is not supported.</li><li>block_num is the total number of blocks in PageAttention, and block_size is the number of tokens in one block.</li></ul></td>
    <td>BFLOAT16, FLOAT16</td>
    <td>ND</td>
    <td>3-4</td>
    <td>✓</td>
    </tr>
    <tr>
    <td>w (aclTensor*)</td>
    <td>Input</td>
    <td>Input W in the formula. Supported shapes:
        <ul><li>When layoutQOptional is BSND, the shape is (B,S1,N1).</li><li>When layoutQOptional is TND, the shape is (T1,N1).</li></ul></td>
    <td>Null tensor is not supported.</td>
    <td>FLOAT</td>
    <td>ND</td>
    <td>2-3</td>
    <td>x</td>
    </tr>
    <tr>
    <td>cuSeqlensQOptional (aclTensor*)</td>
    <td>Input</td>
    <td>Cumulative sum of the valid token counts of q in the current batch and preceding batches.</td>
    <td><ul><li>The shape is constrained to a one-dimensional tensor of length B+1.</li><li>Must not contain negative values.</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>1</td>
    <td>x</td>
    </tr>
    <tr>
    <td>cuSeqlensKOptional (aclTensor*)</td>
    <td>Input</td>
    <td>Cumulative sum of the valid token counts of k in the current batch and preceding batches.</td>
    <td><ul><li>The shape is constrained to a one-dimensional tensor of length B+1.</li><li>Must not contain negative values.</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>1</td>
    <td>x</td>
    </tr>
    <tr>
    <td>sequsedQOptional (aclTensor*)</td>
    <td>Input</td>
    <td>Actual used length of q in different batches.</td>
    <td><ul><li>The shape is constrained to a one-dimensional tensor of length B.</li><li>Must not contain negative values.</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>1</td>
    <td>x</td>
    </tr>
    <tr>
    <td>sequsedKOptional (aclTensor*)</td>
    <td>Input</td>
    <td>Actual used length of k in different batches.</td>
    <td><ul><li>The shape is constrained to a one-dimensional tensor of length B.</li><li>Must not contain negative values.</li><li>When layoutKOptional is PA_BBND, this parameter must be passed in.</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>1</td>
    <td>x</td>
    </tr>
    <tr>
    <td>cmpResidualKOptional (aclTensor*)</td>
    <td>Input</td>
    <td>Indicates the remainder of the token count of k before compression divided by cmpRatio.</td>
    <td><ul><li>Null tensor is not supported.</li><li>Used in the scenario where maskMode is 3 and cmpRatio is not equal to 1.</li><li>The value of each element of this parameter must be less than the compression ratio cmpRatio.</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>1</td>
    <td>x</td>
    </tr>
    <tr>
    <td>blockTableOptional (aclTensor*)</td>
    <td>Input</td>
    <td>Indicates the block mapping table used for KV storage in PageAttention.</td>
    <td><ul><li>Null tensor is not supported.</li><li>In the PageAttention scenario, block_table must be two-dimensional. The first dimension length must be equal to B, and the second dimension length must not be less than maxBlockNumPerSeq (maxBlockNumPerSeq is the number of blocks corresponding to the maximum sequence length in each batch).</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>2</td>
    <td>x</td>
    </tr>
    <tr>
    <td>outputIdxOffsetOptional (aclTensor*)</td>
    <td>Input</td>
    <td>Indicates the offset to be added to the output indices of the topK result. Supported shapes:
        <ul><li>When layoutQ is "BSND", the shape is [B, S1, N2].</li><li>When layoutQ is "TND", the shape is [T1, N2].</li></ul></td>
    <td><ul><li>The value must be greater than or equal to 0.</li><li>After adding the offset, the topK index must not exceed the int32 maximum value.</li><li>In candidate mode, the offset is not accumulated to candidateBlockIndices.</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>2-3</td>
    <td>x</td>
    </tr>
    <tr>
    <td>metadataOptional (aclTensor*)</td>
    <td>Input</td>
    <td>The core partition information passed in by the LightningIndexerV2Metadata operator, including the number of cores used, the block size, and the start point of the data processed by each core. The shape is fixed to [2048].</td>
    <td><ul><li>Null tensor is not supported.</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>1</td>
    <td>x</td>
    </tr>
    <tr>
    <td>topk (int64_t)</td>
    <td>Input</td>
    <td>Number of Key token indices to be retained in the topK phase.</td>
    <td><ul><li>Currently supports [1, 8192].</li><li>When candidate mode is enabled (candidateTopkBlocks is not equal to -1), only [1, 2048] is supported.</li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>maxSeqlenQ (int64_t)</td>
    <td>Input</td>
    <td>Maximum sequence length of q.</td>
    <td><ul><li>Currently supports [-1] or greater than or equal to [0].</li><li>-1 indicates any possible length.</li><li>The recommended value is -1.</li></ul>
    </td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>layoutQOptional (char*)</td>
    <td>Input</td>
    <td>Used to identify the data layout format of input q.</td>
    <td><ul><li>Currently supports BSND and TND.</li><li>The recommended value is BSND.</li></ul></td>
    <td>STRING</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>layoutKOptional (char*)</td>
    <td>Input</td>
    <td>Used to identify the data layout format of input k.</td>
    <td><ul><li>Currently supports PA_BBND, BSND, and TND.</li><li>The recommended value is BSND.</li></ul></td>
    <td>STRING</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>maskMode (int64_t)</td>
    <td>Input</td>
    <td>Indicates the mask mode.</td>
    <td><ul><li>When maskMode is 0, it indicates the defaultMask mode.</li><li>When maskMode is 3, it indicates the rightDownCausal mode mask, corresponding to the lower-triangular scenario partitioned by the right vertex.</li><li>The recommended value is 0.</li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>cmpRatio (int64_t)</td>
    <td>Input</td>
    <td>Used for sparse computation. Indicates the compression multiple of k.</td>
    <td><ul><li>Supports [1, 128].</li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>returnValue (int64_t)</td>
    <td>Input</td>
    <td>Indicates whether the Values corresponding to Indices need to be returned.</td>
    <td><ul><li>0 indicates no return (the output is an empty tensor with shape (0,)), and 1 indicates return.</li><li>The value domain is {0,1}.</li><li>When returnValue=1, sparseValues outputs the position-level topk true score (the shape is the same as sparseIndices).</li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>candidateTopkBlocks (int64_t)</td>
    <td>Input</td>
    <td>Number of candidate blocks in the two-level TopK candidate source mode, that is, the number of candidate blocks to be retained in block-level Top-k.</td>
    <td><ul><li>-1 indicates that candidate mode is disabled, and the behavior is exactly consistent with aclnnLightningIndexerV2.</li><li>When enabled, supports (0, 2048] and must be a multiple of 64.</li><li>When enabled, topk must be less than or equal to 2048.</li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>candidateBlockSize (int64_t)</td>
    <td>Input</td>
    <td>Candidate block size, that is, the number of positions contained in each candidate block in the compressed K space.</td>
    <td><ul><li>Supports powers of 2 within [2, 64] (2, 4, 8, 16, 32, 64).</li><li>The same validation is performed when candidateTopkBlocks is disabled.</li><li>Must be consistent with the configuration of the downstream consuming operator aclnnSparseLightningIndexer.</li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>sparseIndices (aclTensor*)</td>
    <td>Output</td>
    <td>Indices output in the formula. Supported shapes:
        <ul><li>When layoutQ is "BSND", the output shape is [B, S1, N2, topk].</li><li>When layoutQ is "TND", the output shape is [T1, N2, topk].</li></ul></td>
    <td>Null tensor is not supported.</td>
    <td>INT32</td>
    <td>ND</td>
    <td>3-4</td>
    <td>x</td>
    </tr>
    <tr>
    <td>sparseValues (aclTensor*)</td>
    <td>Output</td>
    <td>Values output corresponding to Indices in the formula. Supported shapes:
        <ul><li>When returnValue is 1 and layoutQ is "BSND", the output shape is [B, S1, N2, topk].</li><li>When returnValue is 1 and layoutQ is "TND", the output shape is [T1, N2, topk].</li></ul></td>
    <td>When returnValue is 1, the corresponding values are output; when it is 0, an empty tensor with shape (0,) is output.</td>
    <td>FLOAT</td>
    <td>ND</td>
    <td>3-4</td>
    <td>x</td>
    </tr>
    <tr>
    <td>candidateBlockIndices (aclTensor*)</td>
    <td>Output</td>
    <td>Candidate block index output in the two-level TopK candidate source mode. Supported shapes:
        <ul><li>When enabled and layoutQ is "BSND", the output shape is [B, S1, N2, candidateTopkBlocks].</li><li>When enabled and layoutQ is "TND", the output shape is [T1, N2, candidateTopkBlocks].</li><li>When disabled, the output shape is (0,).</li></ul></td>
    <td><ul><li>When candidateTopkBlocks is enabled, the actual tensor must be passed in.</li><li>When candidateTopkBlocks is disabled, nullptr can be passed (the API internally uses an empty tensor as a placeholder).</li><li>The block number is the relative block number within the batch (compressed K space). Invalid slots are filled with -1, and outputIdxOffset is not accumulated. The consuming side consumes as a set and does not depend on the slot order.</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>3-4</td>
    <td>x</td>
    </tr>
    <tr>
    <td>candidateBlockLength (aclTensor*)</td>
    <td>Output</td>
    <td>Reserved API. The kernel does not consume it.</td>
    <td>Always outputs an empty tensor with shape (0,). nullptr can be passed (the API internally uses an empty tensor as a placeholder).</td>
    <td>INT32</td>
    <td>ND</td>
    <td>1</td>
    <td>x</td>
    </tr>
    <tr>
    <td>workspaceSize (uint64_t*)</td>
    <td>Output</td>
    <td>Returns the workspace size to be allocated on the Device side.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>executor (aclOpExecutor**)</td>
    <td>Output</td>
    <td>Returns the op executor, which includes the operator computation flow.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    </tbody>
    </table>

  - Dimension meanings of parameters q, k, and w: B (Batch Size) indicates the batch size of input samples, S (Sequence Length) indicates the sequence length of input samples, H (Head Size) indicates the size of the hidden layer, N (Head Num) indicates the number of heads, D (Head Dim) indicates the size of the smallest unit of the hidden layer, and D = H/N. T indicates the sum of the sequence lengths of input samples in all batches.
  - S1 and S2 respectively represent the sequence lengths of the input samples of q and k, N1 and N2 respectively represent the numbers of heads corresponding to q and k, and k indicates the number of indexes finally selected. The values of D in parameters q and k are both 128. T1 and T2 respectively represent the sums of the sequence lengths of the input samples of q and k.

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
  <col style="width: 319px">
  <col style="width: 144px">
  <col style="width: 671px">
  </colgroup>
    <thead>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </thead>
    <tbody>
      <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>If the passed parameter is a required input, output, or required attribute and is a null pointer, 161001 is returned. When candidateTopkBlocks is enabled (not -1), 161001 is also returned if candidateBlockIndices is a null pointer.</td>
      </tr>
      <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td><ul><li>The data type and data format of q, k, w, cuSeqlensQ, cuSeqlensK, sequsedQ, sequsedK, cmpResidualK, blockTable, outputIdxOffset, metadata, sparseIndices, sparseValues, candidateBlockIndices, and candidateBlockLength are not within the supported range.</li><li>The attribute value is invalid, for example: topk, cmpRatio, maskMode, returnValue, and maxSeqlenQ exceed the supported range (returnValue only supports 0 or 1); when candidateTopkBlocks is enabled, it is not within (0, 2048] or is not a multiple of 64; when candidateTopkBlocks is enabled, topk is greater than 2048; candidateBlockSize is not a power of 2 within [2, 64].</li></ul></td>
      </tr>
      </tbody>
    </table>

## aclnnLightningIndexerV3

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1151px"><colgroup>
    <col style="width: 184px">
    <col style="width: 134px">
    <col style="width: 833px">
    </colgroup>
    <thead>
      <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      </tr></thead>
    <tbody>
      <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address allocated on the Device side.</td>
      </tr>
      <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnLightningIndexerV3GetWorkspaceSize.</td>
      </tr>
      <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which includes the operator computation flow.</td>
      </tr>
      <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to be executed.</td>
      </tr>
    </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnLightningIndexerV3 defaults to a deterministic implementation.
- The N of q supports 1-64. The N of k supports 1.
- headdim supports 128.
- pa_kv_cache supports non-contiguity on axis 0; pa_block_size supports values in [16, 1024] and must be a multiple of 16.
- The data types of parameters q and k must be the same.
- The invalid part of sparseIndices is filled with -1; the invalid part of sparseValues is filled with -inf; the invalid slot of candidateBlockIndices is filled with -1.
- Each element in the passed cmpResidualKOptional must be smaller than the compression ratio cmpRatio.
- In candidate (two-level TopK candidate source) mode, candidateBlockSize must be a power of 2 within [2, 64] (the same validation is performed when candidateTopkBlocks is disabled), and must be consistent with the configuration of the downstream consuming operator aclnnSparseLightningIndexer (this consistency is a caller constraint and cannot be validated across operators at the framework layer). candidateBlockLength is a reserved API and always outputs an empty tensor.

<!-- npu="A3,910b" id7 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
  - This API is supported, and enabling the candidate (two-level TopK candidate source) mode is supported.
  - The value range of topk currently supports only [1, 2048], as well as 3072, 4096, 5120, 6144, 7168, and 8192.
  - The sequsedQOptional, outputIdxOffsetOptional, and maxSeqlenQ functions are currently not supported. Passing in these parameters is not recommended.
  - When layoutKOptional is PA_BBND, sequsedKOptional must be passed in; when layoutKOptional is BSND or TND, sequsedKOptional can be passed optionally.
  - The two-level TopK candidate source mode is supported only on this product series: candidateTopkBlocks is enabled when a value other than -1 is passed. When enabled, topk only supports [1, 2048], returnValue is released (value domain {0,1}; when rv=1, sparseValues outputs the position-level topk true score, and the shape is the same as sparseIndices), and the actual candidateBlockIndices output tensor must be passed in (the shape is [B, S1, N2, candidateTopkBlocks] or [T1, N2, candidateTopkBlocks]).
<!-- end id7 -->
<!-- npu="950" id8 -->
- <term>Ascend 950PR&950DT products</term>:
  - This API is supported. When candidate is disabled (candidateTopkBlocks is passed -1), the API behavior is consistent with aclnnLightningIndexerV2.
  - The two-level TopK candidate source mode is not supported yet on this product series: when candidateTopkBlocks is passed a value other than -1, it is rejected by Host-side Tiling validation and an error is returned.
<!-- end id8 -->

## Examples

Complete example (consistent with [examples/test_aclnn_lightning_indexer_v3.cpp](../examples/test_aclnn_lightning_indexer_v3.cpp), candidate source mode, supported only on Ascend 910B/910_93):

```Cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include "securec.h"
#include "acl/acl.h"
#include "aclnnop/aclnn_lightning_indexer_v3.h"
#include "aclnn/opdev/platform.h"

using namespace std;

namespace {

#define CHECK_RET(cond) ((cond) ? true : (false))

#define LOG_PRINT(message, ...) \
    do { \
        (void)printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclInit failed. ERROR: %d\n", ret);
        return ret;
    }
    ret = aclrtSetDevice(deviceId);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        return ret;
    }
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret);
        return ret;
    }

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        return ret;
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

struct TensorResources {
    void* queryDeviceAddr = nullptr;
    void* keyDeviceAddr = nullptr;
    void* weightsDeviceAddr = nullptr;
    void* cmpResidualKDeviceAddr = nullptr;
    void* sparseIndicesDeviceAddr = nullptr;
    void* sparseValuesDeviceAddr = nullptr;
    // candidate source mode output: when on, it is a real tensor of [B,S1,N2,candTopkBlocks] (block_length is always empty)
    void* candidateSrcIndicesDeviceAddr = nullptr;

    aclTensor* queryTensor = nullptr;
    aclTensor* keyTensor = nullptr;
    aclTensor* weightsTensor = nullptr;
    aclTensor* cmpResidualKTensor = nullptr;
    aclTensor* sparseIndicesTensor = nullptr;
    aclTensor* sparseValuesTensor = nullptr;
    aclTensor* candidateSrcIndicesTensor = nullptr;
};

int InitializeTensors(TensorResources& resources)
{
    int64_t B = 2;
    int64_t S1 = 64;
    int64_t N1 = 16;
    int64_t D = 128;
    int64_t N2 = 1;
    int64_t topk = 32;
    int64_t cmpRatio = 4;
    int64_t S2Orig = 130;
    int64_t S2Compressed = S2Orig / cmpRatio;
    int64_t resK = S2Orig % cmpRatio;
    constexpr int64_t CAND_TOPK_BLOCKS = 64; // (0, 2048] and a multiple of 64

    std::vector<int64_t> queryShape = {B, S1, N1, D};
    std::vector<int64_t> keyShape = {B, S2Compressed, N2, D};
    std::vector<int64_t> weightsShape = {B, S1, N1};
    std::vector<int64_t> cmpResidualKShape = {B};
    std::vector<int64_t> sparseIndicesShape = {B, S1, N2, topk};
    std::vector<int64_t> sparseValuesShape = {B, S1, N2, topk};
    std::vector<int64_t> candidateIndicesShape = {B, S1, N2, CAND_TOPK_BLOCKS};

    int64_t queryShapeSize = GetShapeSize(queryShape);
    int64_t keyShapeSize = GetShapeSize(keyShape);
    int64_t weightsShapeSize = GetShapeSize(weightsShape);
    int64_t sparseIndicesShapeSize = GetShapeSize(sparseIndicesShape);
    int64_t sparseValuesShapeSize = GetShapeSize(sparseValuesShape);
    int64_t candidateIndicesSize = GetShapeSize(candidateIndicesShape);

    std::vector<uint16_t> queryHostData(queryShapeSize, 0x3C00);
    std::vector<uint16_t> keyHostData(keyShapeSize, 0x3C00);
    std::vector<float> weightsHostData(weightsShapeSize, 1.0f);
    std::vector<int32_t> cmpResidualKHostData(B, static_cast<int32_t>(resK));
    std::vector<int32_t> sparseIndicesHostData(sparseIndicesShapeSize, 0);
    std::vector<float> sparseValuesHostData(sparseValuesShapeSize, 0.0f);
    std::vector<int32_t> candidateIndicesHostData(candidateIndicesSize, 0);

    int ret = CreateAclTensor(queryHostData, queryShape, &resources.queryDeviceAddr, aclDataType::ACL_FLOAT16,
                              &resources.queryTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        return ret;
    }

    ret = CreateAclTensor(keyHostData, keyShape, &resources.keyDeviceAddr, aclDataType::ACL_FLOAT16,
                          &resources.keyTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        return ret;
    }

    ret = CreateAclTensor(weightsHostData, weightsShape, &resources.weightsDeviceAddr, aclDataType::ACL_FLOAT,
                          &resources.weightsTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        return ret;
    }

    ret = CreateAclTensor(cmpResidualKHostData, cmpResidualKShape, &resources.cmpResidualKDeviceAddr,
                          aclDataType::ACL_INT32, &resources.cmpResidualKTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        return ret;
    }

    ret = CreateAclTensor(sparseIndicesHostData, sparseIndicesShape, &resources.sparseIndicesDeviceAddr,
                          aclDataType::ACL_INT32, &resources.sparseIndicesTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        return ret;
    }

    ret = CreateAclTensor(sparseValuesHostData, sparseValuesShape, &resources.sparseValuesDeviceAddr,
                          aclDataType::ACL_FLOAT, &resources.sparseValuesTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        return ret;
    }

    ret = CreateAclTensor(candidateIndicesHostData, candidateIndicesShape, &resources.candidateSrcIndicesDeviceAddr,
                          aclDataType::ACL_INT32, &resources.candidateSrcIndicesTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        return ret;
    }

    return ACL_SUCCESS;
}

// candidate (two-level topk) source mode call example: candidate_topk_blocks=64 ((0,2048] and a multiple of 64)
// when enabled, candidate_block_indices outputs candidate block indices (block number or -1, unordered, relative block number within the batch),
// candidate_block_length is a reserved API and is always empty (pass nullptr to be filled by the API internally with an empty tensor).
// candidate is supported only on ascend910b/ascend910_93 (DAV_2201). Enabling it on ascend950 (DAV_3510) is
// rejected by host validation. The caller must gate by arch.
int ExecuteLightningIndexerV3CandidateSource(TensorResources& resources, aclrtStream stream, void** workspaceAddr,
                                             uint64_t* workspaceSize)
{
    int64_t topk = 32;
    int64_t maxSeqlenQ = -1;
    int64_t maskMode = 3;
    int64_t cmpRatio = 4;
    int64_t returnValue = 0; // candidate mode has released rv: 0=always empty placeholder; 1=output position-level topk true score
    int64_t candidateTopkBlocks = 64; // source on: (0, 2048] and a multiple of 64
    int64_t candidateBlockSize = 8;   // [2, 64] and a power of 2 (default 8)
    constexpr const char layoutQueryStr[] = "BSND";
    constexpr const char layoutKeyStr[] = "BSND";
    constexpr size_t layoutQueryLen = sizeof(layoutQueryStr);
    constexpr size_t layoutKeyLen = sizeof(layoutKeyStr);
    char layoutQuery[layoutQueryLen];
    char layoutKey[layoutKeyLen];
    errno_t memcpyRet = memcpy_s(layoutQuery, sizeof(layoutQuery), layoutQueryStr, layoutQueryLen);
    if (!CHECK_RET(memcpyRet == 0)) {
        LOG_PRINT("memcpy_s layoutQuery failed. ERROR: %d\n", memcpyRet);
        return -1;
    }
    memcpyRet = memcpy_s(layoutKey, sizeof(layoutKey), layoutKeyStr, layoutKeyLen);
    if (!CHECK_RET(memcpyRet == 0)) {
        LOG_PRINT("memcpy_s layoutKey failed. ERROR: %d\n", memcpyRet);
        return -1;
    }
    aclOpExecutor* executor;

    int ret = aclnnLightningIndexerV3GetWorkspaceSize(
        resources.queryTensor, resources.keyTensor, resources.weightsTensor, nullptr, nullptr, nullptr, nullptr,
        resources.cmpResidualKTensor, nullptr, nullptr, nullptr /* metadata: not consumed by the arch22 kernel, pass nullptr */,
        topk, maxSeqlenQ, layoutQuery, layoutKey, maskMode, cmpRatio, returnValue, candidateTopkBlocks,
        candidateBlockSize, resources.sparseIndicesTensor, resources.sparseValuesTensor,
        resources.candidateSrcIndicesTensor, nullptr /* candidate_block_length: reserved, nullptr can be passed */, workspaceSize,
        &executor);

    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnLightningIndexerV3GetWorkspaceSize(candidate source) failed. ERROR: %d\n", ret);
        return ret;
    }

    if (*workspaceSize > 0ULL) {
        ret = aclrtMalloc(workspaceAddr, *workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (!CHECK_RET(ret == ACL_SUCCESS)) {
            LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
            return ret;
        }
    }

    ret = aclnnLightningIndexerV3(*workspaceAddr, *workspaceSize, executor, stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnLightningIndexerV3(candidate source) failed. ERROR: %d\n", ret);
        return ret;
    }

    return ACL_SUCCESS;
}

int PrintOutResult(const char* name, std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<int32_t> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
        return ret;
    }
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("%s result[%ld] is: %d\n", name, i, resultData[i]);
    }
    return ACL_SUCCESS;
}

void CleanupResources(TensorResources& resources, void* workspaceAddr, aclrtStream stream, int32_t deviceId)
{
    if (resources.queryTensor) {
        aclDestroyTensor(resources.queryTensor);
    }
    if (resources.keyTensor) {
        aclDestroyTensor(resources.keyTensor);
    }
    if (resources.weightsTensor) {
        aclDestroyTensor(resources.weightsTensor);
    }
    if (resources.cmpResidualKTensor) {
        aclDestroyTensor(resources.cmpResidualKTensor);
    }
    if (resources.sparseIndicesTensor) {
        aclDestroyTensor(resources.sparseIndicesTensor);
    }
    if (resources.sparseValuesTensor) {
        aclDestroyTensor(resources.sparseValuesTensor);
    }
    if (resources.candidateSrcIndicesTensor) {
        aclDestroyTensor(resources.candidateSrcIndicesTensor);
    }

    if (resources.queryDeviceAddr) {
        aclrtFree(resources.queryDeviceAddr);
    }
    if (resources.keyDeviceAddr) {
        aclrtFree(resources.keyDeviceAddr);
    }
    if (resources.weightsDeviceAddr) {
        aclrtFree(resources.weightsDeviceAddr);
    }
    if (resources.cmpResidualKDeviceAddr) {
        aclrtFree(resources.cmpResidualKDeviceAddr);
    }
    if (resources.sparseIndicesDeviceAddr) {
        aclrtFree(resources.sparseIndicesDeviceAddr);
    }
    if (resources.sparseValuesDeviceAddr) {
        aclrtFree(resources.sparseValuesDeviceAddr);
    }
    if (resources.candidateSrcIndicesDeviceAddr) {
        aclrtFree(resources.candidateSrcIndicesDeviceAddr);
    }

    if (workspaceAddr) {
        aclrtFree(workspaceAddr);
    }
    if (stream) {
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(deviceId);
    aclFinalize();
}

} // namespace

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    TensorResources resources = {};
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;
    int64_t B = 2;
    int64_t S1 = 64;
    int64_t N2 = 1;
    int64_t topk = 32;
    int64_t candidateTopkBlocks = 64; // source example: (0, 2048] and a multiple of 64
    std::vector<int64_t> sparseIndicesShape = {B, S1, N2, topk};
    std::vector<int64_t> candidateIndicesShape = {B, S1, N2, candidateTopkBlocks};
    int ret = ACL_SUCCESS;

    ret = Init(deviceId, &stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
        return ret;
    }

    // candidate (two-level TopK source mode) is supported only on ascend910b/ascend910_93 (arch22),
    // and is not supported yet on ascend950 (arch35). The platform information must be read after device initialization (before device initialization,
    // GetCurNpuArch() returns an invalid value, and the gating will always hit the early return, causing the example to run empty).
    const NpuArch npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    if (npuArch != NpuArch::DAV_2201) {
        LOG_PRINT("skip: candidate source mode requires DAV_2201 (ascend910b/ascend910_93), current arch = %u.\n",
                  static_cast<uint32_t>(npuArch));
        CleanupResources(resources, workspaceAddr, stream, deviceId);
        return 0;
    }

    ret = InitializeTensors(resources);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("InitializeTensors failed. ERROR: %d\n", ret);
        CleanupResources(resources, workspaceAddr, stream, deviceId);
        return ret;
    }

    ret = ExecuteLightningIndexerV3CandidateSource(resources, stream, &workspaceAddr, &workspaceSize);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("ExecuteLightningIndexerV3CandidateSource failed. ERROR: %d\n", ret);
        CleanupResources(resources, workspaceAddr, stream, deviceId);
        return ret;
    }

    ret = aclrtSynchronizeStream(stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        CleanupResources(resources, workspaceAddr, stream, deviceId);
        return ret;
    }

    PrintOutResult("sparse_indices", sparseIndicesShape, &resources.sparseIndicesDeviceAddr);
    PrintOutResult("candidate_block_indices", candidateIndicesShape, &resources.candidateSrcIndicesDeviceAddr);

    CleanupResources(resources, workspaceAddr, stream, deviceId);
    return 0;
}
```
