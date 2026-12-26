# aclnnMsaIndexScoreV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:02:32.698Z pushedAt=2026-11-25T07:56:01.863Z nl=2 -->

## Product Support Status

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

- **Operator function**: Calculates the KV block score of the MSA (MiniMax Sparse Attention) Index Branch. Use `returnChoice` to output the complete scores, the TopK block numbers with the valid block count per row, or those outputs with the corresponding scores. Prefill and Decode use the same API.

- **Formula**:

    $$
    S=\operatorname{MaxPool}_{\mathrm{block}}
    \left(\widehat Q_{idx}\widehat K_{idx}^{T}+\mathrm{atten\_mask}\right)
    $$

    $S$ is the maximum score within the block for each query head. When `sparseMode=0`, no causal mask is applied. When it is 3, invisible positions are set to $-\infty$ according to the bottom-right aligned causal mask. Same-type floating-point inputs are directly dot-multiplied. MXFP4 query and key are scaled per 32-element group using their respective E8M0 coefficients.

    - **Block length 128**: Outputs $S$ per head. Prefix blocks marked by `initBlocks` are written with $10^{30}$, and local blocks marked by `startLoc` and `localBlocks` are written with $10^{29}$. When the two overlap, the local block value is used.
    - **Block length 16**: After the intra-block max, the inter-head max is taken, $score=D^{-1/2}\log_2(e)\cdot\max_h S_h$, and the output head dimension is 1. No high scores are written before or after the reduction across heads. `initBlocks` and `localBlocks` only affect TopK selection after this reduction. The scores in `score` and `sparseValues` remain unchanged.
    - **Compressed key**: Each logical block still covers `poolBlockSize` original tokens, and takes the max over at most `poolBlockSize / compressFactor` key rows. For example, with block length 16 and compression multiple 4, each block reduces at most 4 rows. The valid KV length still follows the original token count. In causal mode, whether a row is visible is determined by the first token covered by that row.
    - **Fused TopK and output order**: `returnChoice=0` outputs the complete score. When it is 1, it outputs `sparseIndices` and `sparseCount`. When it is 2, it outputs `sparseValues` as well. TopK selects by the scores of visible blocks, and for equal scores the smaller block number is preferred.

      For block length 128, each head selects at most `topk` blocks, written in ascending block number order. For block length 16, at most `topk` blocks are selected after the inter-head reduction. When the number of visible blocks does not exceed `topk`, all are written in ascending block number order. Otherwise, visible prefix and local blocks are retained with priority, and the largest selected block number is moved to the last valid slot.

      Slots with insufficient TopK are filled with block number `-1`. The corresponding scores use the same padding value as the alignment padding of score: for block length 128 it is the minimum finite FLOAT value, and for block length 16 it is $-\infty$.

      `sparseCount` is written together with the TopK results. `sparseCount[h,t]` equals the number of elements greater than or equal to 0 in `sparseIndices` for that row, that is, the number of KV blocks actually selected for that row. The shape is `[N1, T1]` for block length 128 and `[1, T1]` for block length 16, with dtype INT32. When no block is selected, the value at that position is 0. When `returnChoice=0`, pass `nullptr`.

- **Parameters**:

    > - B (Batch Size) indicates the batch size of the input samples.
    > - S (Sequence Length) indicates the sequence length, where $S1$ is the query side and $S2$ is the key side.
    > - T indicates the accumulated sum of sequence lengths across all batches, where $T1$ is the query side and $T2$ is the key side.
    > - N (Head Num) indicates the number of heads, where $N1$ is the query side and $N2$ is the key side.
    > - D (Head Dim) indicates the dimension of a single attention head.
    > - In PageAttention, $block\_num$ is the number of physical pages, $block\_size$ is the number of key rows stored in each physical page, and $MB$ is the page table width of each request. When compressing, the $S2$, $T2$, and physical page length of the key are counted by stored rows, while the passed-in valid KV length is counted by original tokens.

## Function Prototype

Each operator uses a [two-phase API](https://atomgit.com/cann/ops-transformer/blob/master/docs/en/context/two_phase_api.md). You must first call the `aclnnMsaIndexScoreV2GetWorkspaceSize` API to obtain the input parameters and calculate the required workspace size, and then call the `aclnnMsaIndexScoreV2` API to execute the computation.

ACLNN is a C API. When calling it, you must provide an actual argument for each formal parameter in the prototype. Tensors that may be omitted below must be explicitly passed in as `nullptr`, and layout and value attributes must be explicitly passed in with supported values.

```cpp
aclnnStatus aclnnMsaIndexScoreV2GetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *key,
    const aclTensor *startLoc,
    const aclTensor *blockTableOptional,
    const aclTensor *queryScaleOptional,
    const aclTensor *keyScaleOptional,
    const aclTensor *attenMaskOptional,
    const aclTensor *actualSeqQlenOptional,
    const aclTensor *actualSeqKlenOptional,
    char            *layoutKeyOptional,
    int64_t          sparseMode,
    int64_t          initBlocks,
    int64_t          localBlocks,
    char            *layoutQueryOptional,
    int64_t          poolBlockSize,
    int64_t          returnChoice,
    int64_t          topk,
    int64_t          compressFactor,
    const aclTensor *score,
    const aclTensor *sparseIndices,
    const aclTensor *sparseValues,
    const aclTensor *sparseCount,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor);
aclnnStatus aclnnMsaIndexScoreV2(
    void           *workspace,
    uint64_t        workspaceSize,
    aclOpExecutor  *executor,
    aclrtStream     stream);
```

## aclnnMsaIndexScoreV2GetWorkspaceSize

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1700px"><colgroup>
  <col style="width: 200px">
  <col style="width: 100px">
  <col style="width: 280px">
  <col style="width: 420px">
  <col style="width: 280px">
  <col style="width: 100px">
  <col style="width: 220px">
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>query</td>
      <td>Input</td>
      <td>Q_idx in the formula.</td>
      <td>Read according to the query layout.</td>
      <td>FLOAT16, BFLOAT16, INT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1</td>
      <td>ND</td>
      <td>3 ([T1, N1, D]) or 4 ([B, S1, N1, D], [B, N1, S1, D])</td>
      <td>×</td>
    </tr>
    <tr>
      <td>key</td>
      <td>Input</td>
      <td>K_idx in the formula.</td>
      <td>Read according to the key layout.</td>
      <td>Same type as query.</td>
      <td>ND</td>
      <td>3 ([T2, N2, D]) or 4 ([B, S2, N2, D], [B, N2, S2, D], [block_num, block_size, N2, D], [block_num, N2, block_size, D])</td>
      <td>Only the first axis supports non-contiguous.</td>
    </tr>
    <tr>
      <td>startLoc</td>
      <td>Input</td>
      <td>The index of the logical scoring block where the current query resides. For example, when the token position is 129 and the block length is 128, pass in block index 1.</td>
      <td>Specify the local window position for each request.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1 ([B])</td>
      <td>-</td>
    </tr>
    <tr>
      <td>blockTableOptional</td>
      <td>Input</td>
      <td>Indicates the block mapping table of the currently passed-in storage using PageAttention.</td>
      <td>Used for paged addressing.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>2 ([B, MB])</td>
      <td>-</td>
    </tr>
    <tr>
      <td>queryScaleOptional</td>
      <td>Input</td>
      <td>The per-token, per-head dequantization coefficient of the A8C8 query, or the per-group scaling coefficient of the MXFP4 query.</td>
      <td>Used with query.</td>
      <td>FLOAT for A8C8, FLOAT8_E8M0 for MXFP4.</td>
      <td>ND</td>
      <td>[Tq,Hq] for A8C8; same layout as query with the last dimension D/32 for MXFP4.</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keyScaleOptional</td>
      <td>Input</td>
      <td>The per-token dequantization coefficient of the A8C8 key, or the per-group scaling coefficient of the MXFP4 key.</td>
      <td>Used with key.</td>
      <td>FLOAT for A8C8, FLOAT8_E8M0 for MXFP4.</td>
      <td>ND</td>
      <td>For A8C8, [NP,1,P] for paging, where P is the physical page length, and [Tk,1] or [Tk] for TND; same layout as key with the last dimension D/32 for MXFP4.</td>
      <td>Only the first axis in paged layouts.</td>
    </tr>
    <tr>
      <td>attenMaskOptional</td>
      <td>Input</td>
      <td>The placeholder tensor for causal mode.</td>
      <td>Used for bottom-right aligned causal mode.</td>
      <td>INT8</td>
      <td>ND</td>
      <td>2 ([2048, 2048])</td>
      <td>-</td>
    </tr>
    <tr>
      <td>actualSeqQlenOptional</td>
      <td>Input</td>
      <td>The number of valid query tokens in each batch.</td>
      <td>Partition query by request.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1 ([B+1])</td>
      <td>-</td>
    </tr>
    <tr>
      <td>actualSeqKlenOptional</td>
      <td>Input</td>
      <td>The number of valid KV tokens of each request before compression.</td>
      <td>Determine the valid KV range for each request.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1 ([B] or [B+1])</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutKeyOptional</td>
      <td>Input</td>
      <td>The data arrangement of key.</td>
      <td>Specify the key layout.</td>
      <td>CHAR*</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sparseMode</td>
      <td>Input</td>
      <td>Indicates the sparse mode.</td>
      <td>Select the mask mode.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>initBlocks</td>
      <td>Input</td>
      <td>Number of prefix blocks to prioritize.</td>
      <td>Set the prefix window size.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>localBlocks</td>
      <td>Input</td>
      <td>Number of local blocks to prioritize.</td>
      <td>Set the local window size.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutQueryOptional</td>
      <td>Input</td>
      <td>The data arrangement of query.</td>
      <td>Specify the query layout.</td>
      <td>CHAR*</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>poolBlockSize</td>
      <td>Input</td>
      <td>The scoring pooling block length.</td>
      <td>Each block covers 16 or 128 original tokens. For block length 16, N1 must divide 128. See <a href="#constraints">Constraints</a>.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>returnChoice</td>
      <td>Input</td>
      <td>The output mode.</td>
      <td>Select the output combination.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>topk</td>
      <td>Input</td>
      <td>The number of TopK output slots per row.</td>
      <td>Set the number of output slots per row.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>compressFactor</td>
      <td>Input</td>
      <td>The compression multiple of key.</td>
      <td>Specify the number of original tokens represented by each key row.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>score</td>
      <td>Output</td>
      <td>The score in the formula.</td>
      <td>Receive the complete scores.</td>
      <td>FLOAT, FLOAT16</td>
      <td>ND</td>
      <td>3 (for block length 16: [1, T1, RoundUp(maxBlockNumPerSeq, 16)]; for block length 128: [N1, T1, RoundUp(maxBlockNumPerSeq, 16)])</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sparseIndices</td>
      <td>Output</td>
      <td>The logical block numbers of TopK.</td>
      <td>Receive the selected block numbers.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>3 (for block length 128: [N1,T1,topk]; for block length 16: [1,T1,topk])</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sparseValues</td>
      <td>Output</td>
      <td>The block scores in the same order as sparseIndices.</td>
      <td>Receive the scores of selected blocks.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>Same as sparseIndices.</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sparseCount</td>
      <td>Output</td>
      <td>The number of valid blocks per row.</td>
      <td>Receive the number of valid blocks per row.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>2 (for block length 128: [N1, T1]; for block length 16: [1, T1])</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the workspace size to be requested on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  **Parameter Constraints**

  - `workspaceSize` and `executor`: Required. Must not be passed in as nullptr.

  - `query`: Required. Must not be passed in as nullptr. The layout is specified by layoutQueryOptional.
  - `key`: Required. Must not be passed in as nullptr. The layout is specified by layoutKeyOptional. Non-paged must be contiguous. Paged only allows the physical page axis to be non-contiguous.
  - `startLoc`: Required. Must not be passed in as nullptr. For block length 128, it is used to locate the local window. For block length 16, the local window is determined by the valid length of each token.
  - `blockTableOptional`: Required for BBND / BNBD. Must not be passed in as nullptr. The second dimension must cover the actual number of visible physical pages. Pass nullptr for TND / BSND / BNSD.
  - `queryScaleOptional`: Required for A8C8 and MXFP4×MXFP4. Must not be passed in as nullptr. Pass nullptr in other scenarios.
  - `keyScaleOptional`: Required for A8C8 and MXFP4 key. Must not be passed in as nullptr. Pass nullptr in other scenarios.
  - `attenMaskOptional`: Required when sparseMode=3. The fixed bottom-right causal rule determines visibility, independent of the tensor content, and custom masks are not supported. Pass nullptr when sparseMode=0.
  - `actualSeqQlenOptional`: Required. Must not be passed in as nullptr. Pass in a monotonically non-decreasing prefix sum starting from 0. For BSND / BNSD, the length of each request must not exceed S1.
  - `actualSeqKlenOptional`: Required. Must not be passed in as nullptr. For TND / BSND / BNSD, pass in a monotonically non-decreasing prefix sum starting from 0. For paging, pass in the valid length of each request.
  - `layoutKeyOptional`: Only supports "TND", "BSND", "BNSD", "BBND", "BNBD". Defaults to "BBND" when not passed or empty string. The value must be consistent with the actual arrangement of key. See Constraints for layout combinations.
  - `sparseMode`: Only supports 0 or 3. 0 indicates no causal truncation, and 3 indicates a bottom-right aligned causal mask.
  - `initBlocks`: Supports an integer from 0 to the logical block upper limit. 0 indicates that prefix block retention is not mandatory. For block length 128, it is used to write high scores. For block length 16, it is used for TopK retention.
  - `localBlocks`: Supports an integer from 0 to the logical block upper limit. 0 indicates that local block retention is not mandatory. For block length 128, the right end of the window is startLoc. For block length 16, it is the last visible block of the current token.
  - `layoutQueryOptional`: support `"TND"`, `"BSND"`, and `"BNSD"`. All three layouts can be used with paged keys (BBND or BNBD) on these products. Passing `nullptr` or an empty string selects `"TND"`. Match the actual query layout. See [Constraints](#constraints) for layout combinations and the head count requirement for block length 16.
  - `poolBlockSize`: Supports 16 or 128. Non-positive values are treated as 128. The unit is the original token. Block length 16 requires `128 % N1 == 0`. See [Constraints](#constraints) for product restrictions. When paging, the number of key rows per physical page must be a positive integer multiple of poolBlockSize / compressFactor.
  - `score`: For a block length of 128, the data type is FLOAT.
  - `returnChoice`: Supports 0, 1, and 2. 0 outputs the complete score, 1 outputs the TopK block numbers and the number of valid blocks per row, and 2 additionally outputs the corresponding scores.
  - `topk`: When returnChoice=1 or 2, supports integers from 1 to 128. For product-specific restrictions, see [Constraints](#constraints). When returnChoice=0, it does not participate in computation, but an actual argument must still be passed in.
  - `compressFactor`: Supports 1, 2, 4, 8, and 16. 1 indicates no compression. The valid KV length is counted in original tokens, and the physical page length is counted in key rows. For the supported range, see Constraints.
  - `score`: Required when returnChoice=0. Must not be passed in as nullptr. Pass nullptr when returnChoice=1 or 2. The last dimension is aligned to 16.
  - `sparseIndices`: Required when returnChoice=1 or 2. Must not be passed in as nullptr. Pass nullptr when returnChoice=0.
  - `sparseValues`: Required when returnChoice=2. Must not be passed in as nullptr. Pass nullptr when returnChoice=0 or 1.
  - `sparseCount`: Required when returnChoice=1 or 2. Must not be passed in as nullptr. Pass nullptr when returnChoice=0. The value is the number of elements greater than or equal to 0 in sparseIndices for that row, and can be directly used as the sparseBlockCount of generic_block_sparse_attention.

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
  <col style="width: 319px">
  <col style="width: 144px">
  <col style="width: 671px">
  </colgroup>
  <thead>
    <tr>
      <th>Error Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_SUCCESS</td>
      <td>0</td>
      <td>Execution succeeded.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>A required pointer input or output parameter is passed in as nullptr.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type, data format, dimension, or value does not satisfy the constraints.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>Host tiling failed. Returned when an input constraint is not met, and also when platform information is missing, the AI Core count is 0, on-chip memory is insufficient, or the workspace overflows. Input constraints are listed in the Constraints section below.</td>
    </tr>
  </tbody>
  </table>

## aclnnMsaIndexScoreV2

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>The workspace memory address requested on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size requested on the Device side, obtained by the first-phase API aclnnMsaIndexScoreV2GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor returned by the first-phase API.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The Stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>

  - `workspace` must not be nullptr when `workspaceSize` is greater than 0. `executor` and `stream` must be non-null pointers.

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
  <col style="width: 319px">
  <col style="width: 144px">
  <col style="width: 671px">
  </colgroup>
  <thead>
    <tr>
      <th>Error Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_SUCCESS</td>
      <td>0</td>
      <td>Execution succeeded.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>Invalid parameter.</td>
    </tr>
  </tbody>
  </table>

## Constraints

- `poolBlockSize` only supports 16 or 128. Block length 16 requires $N1$ to divide 128.
- TND key only supports TND query. BSND / BNSD key supports only TND query for block length 128, and only same-layout query for block length 16. BBND / BNBD keys support all query layouts available on the product.
- Under BSND / BNSD layout, the query length of each request and the number of key rows converted by $\lceil n_k/c\rceil$ must be within the capacity of the corresponding tensors.
- The query length encoded by `actualSeqQlenOptional` and the KV length encoded by `actualSeqKlenOptional` can each be zero for a single request or the entire batch. In a prefix sum, equal adjacent entries indicate a zero length for the corresponding request. When there is no visible KV, the score or TopK output is filled according to the formula.
- For same-type floating-point inputs, both scaling coefficients are passed in as `nullptr`. A8C8 is called through this V2 API. Qscale and Kscale are both FP32. FLOAT16 query with INT8 key is a reserved combination. MXFP4×MXFP4 only supports $N2=1$ and $D=64$ or 128. Both E8M0 scaling coefficients are required and must not be passed in as `nullptr`.
- For BBND and BNBD, `key` and `keyScaleOptional` may independently have gaps along the physical page axis (dimension 0, `numBlocks`). Each page stride must be at least the number of elements in one page of that tensor. All other axes of length greater than one must have compact strides. Both tensors must be contiguous for non-paged layouts.
- When paging, the second dimension $MB$ of `blockTableOptional` may be greater than the number of pages actually used. Each physical page contains $block\_size/(L/c)$ logical blocks. When allocated by page table capacity, the last dimension of score is $\mathrm{RoundUp}(MB\times block\_size/(L/c),16)$. Non-paged allocation is based on the maximum number of logical blocks across requests, aligned upward to 16. When the whole batch has no KV, at least 16 columns are still allocated.
- For a non-paged TND key, concatenate the compressed rows of each request. Let $n_i$ be the original KV length of request $i$, $c$ be `compressFactor`, and $L$ be `poolBlockSize`. Round up each request separately so that $T2$ is at least $\sum_i \lceil n_i/c\rceil$. Size score for $\max_i \lceil n_i/L\rceil$ logical blocks when the lengths are known. If shape inference cannot read the lengths, it estimates capacity as $\lceil T2/(L/c)\rceil$ logical blocks. Round the last dimension up to a multiple of 16 in both cases.
- `initBlocks` and `localBlocks` must be non-negative integers, and each must not exceed the logical block upper limit. In TopK mode with block length 16, if any token may see more than `topk` logical blocks, the sum of the two must not exceed `topk`.
- Host Tiling is expected to be able to read the values of `actualSeqKlenOptional`. If they are unreadable, the upper bound on visible blocks is estimated from logical block capacity.

<!-- npu="A3,910b" id8 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
    - query and key support BFLOAT16, FLOAT16, and A8C8 of same-type INT8. For A8C8, key only supports TND, BBND, and BNBD, and N2 must be 1.
    - `layoutQueryOptional`: only supports `"TND"`.
    - `score`: FLOAT for both block length 128 and A8C8 block length 16.
    - For block length 128, BBND / BNBD uses 128-row physical pages and `returnChoice` supports 0, 1, 2. `compressFactor` only supports 1.
    - A8C8 additionally supports `poolBlockSize=16` with `returnChoice` 0, 1, and 2. Dequantized values are reduced within each block and across heads. Mode 0 produces a single-head FLOAT32 score. Modes 1 and 2 select up to `topk` logical blocks directly from FLOAT32 scores and output `sparseCount`. Mode 2 also returns the selected FLOAT32 scores. Every integer topk from 1 to 128 is supported.
    - For block-length-16 A8C8 scores, each INT32 dot product is scaled by `2⁻¹⁰` and rounded to FLOAT16. Scoring restores the factor `2¹⁰` in FLOAT32 before applying the row-wise K scale and per-head Q scale. Indices-only calls can skip score computation when all visible blocks fit in the output.
    - A8C8 block length 16 supports `compressFactor=1/2/4/8/16` with `returnChoice` 0, 1, and 2. Each logical block reduces `16/compressFactor` compressed key rows. Physical pages may contain 16, 128, or `128/compressFactor` key rows. Kscale describes the compressed physical key rows, and `actualSeqKlenOptional` is expressed in original tokens.
<!-- end id8 -->
<!-- npu="950" id9 -->
- <term>Ascend 950PR&950DT products</term>:
    - Query and key must have the same dtype. Supported types are FLOAT16, BFLOAT16, FLOAT8_E5M2, FLOAT8_E4M3FN, and MXFP4×MXFP4 (FLOAT4_E2M1) with E8M0 scaling coefficients.
    - `layoutQueryOptional`: supports `"TND"`, `"BSND"`, `"BNSD"`.
    - For block length 16, `score` output by `returnChoice=0` is FLOAT16. When `returnChoice=1` or `2`, `topk` must be 128. `compressFactor` supports 1, 2, 4, 8, and 16. Other block lengths only support 1.
    - Block length 16 only supports FLOAT16, BFLOAT16, FLOAT8_E5M2, FLOAT8_E4M3FN, and MXFP4×MXFP4. BBND / BNBD supports 16-row or 128-row physical pages, and additionally supports $128/c$ rows when compressing.
    - The TopK mode with block length 128 supports FLOAT16, BFLOAT16, FLOAT8_E5M2, FLOAT8_E4M3FN, and MXFP4×MXFP4.
<!-- end id9 -->

## Example

The following example uses TND query, BBND key, and block length 128, and outputs the complete score. For the shapes of other layouts, see the end of the example. For verification code including TND and BNBD, see [test_aclnn_msa_index_score_v2.cpp](../examples/test_aclnn_msa_index_score_v2.cpp).

```cpp
#include <iostream>
#include <vector>
#include <cstdint>
#include "acl/acl.h"
#include "aclnnop/aclnn_msa_index_score_v2.h"

using namespace std;

namespace {

#define CHECK_RET(cond) ((cond) ? true : (false))

#define LOG_PRINT(message, ...)         \
  do {                                  \
    (void)printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int64_t RoundUp(int64_t value, int64_t align) {
  return (value + align - 1) / align * align;
}

int Init(int32_t deviceId, aclrtStream* stream) {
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
                    aclDataType dataType, aclTensor** tensor) {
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
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

struct TensorResources {
  void* queryDeviceAddr = nullptr;
  void* keyDeviceAddr = nullptr;
  void* blockTableDeviceAddr = nullptr;
  void* attenMaskDeviceAddr = nullptr;
  void* actualSeqQlenDeviceAddr = nullptr;
  void* actualSeqKlenDeviceAddr = nullptr;
  void* startLocDeviceAddr = nullptr;
  void* scoreDeviceAddr = nullptr;

  aclTensor* queryTensor = nullptr;
  aclTensor* keyTensor = nullptr;
  aclTensor* blockTableTensor = nullptr;
  aclTensor* attenMaskTensor = nullptr;
  aclTensor* actualSeqQlenTensor = nullptr;
  aclTensor* actualSeqKlenTensor = nullptr;
  aclTensor* startLocTensor = nullptr;
  aclTensor* scoreTensor = nullptr;
};

int InitializeTensors(TensorResources& resources) {
  // TND query + PA_BBND key, sparseMode=3
  constexpr int64_t B = 1;
  constexpr int64_t T1 = 2;
  constexpr int64_t N1 = 2;
  constexpr int64_t N2 = 1;
  constexpr int64_t D = 128;
  constexpr int64_t S2 = 256;
  constexpr int64_t blockSize = 128;
  constexpr int64_t poolBlockSize = 128;
  constexpr int64_t blockNum = 2;
  constexpr int64_t maxBlockNumPerSeq = S2 / poolBlockSize;  // 2
  const int64_t scoreStride = RoundUp(maxBlockNumPerSeq, 16);

  std::vector<int64_t> queryShape = {T1, N1, D};
  std::vector<int64_t> keyShape = {blockNum, blockSize, N2, D};            // BBND
  std::vector<int64_t> blockTableShape = {B, maxBlockNumPerSeq};
  std::vector<int64_t> attenMaskShape = {2048, 2048};
  std::vector<int64_t> actualSeqQlenShape = {B + 1};
  std::vector<int64_t> actualSeqKlenShape = {B};
  std::vector<int64_t> startLocShape = {B};
  std::vector<int64_t> scoreShape = {N1, T1, scoreStride};

  std::vector<uint16_t> queryHostData(GetShapeSize(queryShape), 0x3C00);  // fp16 1.0
  std::vector<uint16_t> keyHostData(GetShapeSize(keyShape), 0x3C00);
  std::vector<int32_t> blockTableHostData = {0, 1};
  std::vector<int8_t> attenMaskHostData(GetShapeSize(attenMaskShape), 0);  // 0: participate in computation
  std::vector<int32_t> actualSeqQlenHostData = {0, static_cast<int32_t>(T1)};
  std::vector<int32_t> actualSeqKlenHostData = {static_cast<int32_t>(S2)};
  std::vector<int32_t> startLocHostData = {1};  // logical block index where the current query resides
  std::vector<float> scoreHostData(GetShapeSize(scoreShape), 0.0f);

  int ret = CreateAclTensor(queryHostData, queryShape, &resources.queryDeviceAddr,
                            aclDataType::ACL_FLOAT16, &resources.queryTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(keyHostData, keyShape, &resources.keyDeviceAddr,
                        aclDataType::ACL_FLOAT16, &resources.keyTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(blockTableHostData, blockTableShape, &resources.blockTableDeviceAddr,
                        aclDataType::ACL_INT32, &resources.blockTableTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(attenMaskHostData, attenMaskShape, &resources.attenMaskDeviceAddr,
                        aclDataType::ACL_INT8, &resources.attenMaskTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(actualSeqQlenHostData, actualSeqQlenShape,
                        &resources.actualSeqQlenDeviceAddr, aclDataType::ACL_INT32,
                        &resources.actualSeqQlenTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(actualSeqKlenHostData, actualSeqKlenShape,
                        &resources.actualSeqKlenDeviceAddr, aclDataType::ACL_INT32,
                        &resources.actualSeqKlenTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(startLocHostData, startLocShape, &resources.startLocDeviceAddr,
                        aclDataType::ACL_INT32, &resources.startLocTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(scoreHostData, scoreShape, &resources.scoreDeviceAddr,
                        aclDataType::ACL_FLOAT, &resources.scoreTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  return ACL_SUCCESS;
}

int ExecuteMsaIndexScore(TensorResources& resources, aclrtStream stream,
                         void** workspaceAddr, uint64_t* workspaceSize) {
  int64_t sparseMode = 3;
  int64_t initBlocks = 0;
  int64_t localBlocks = 1;
  char layoutKey[] = "BBND";
  char layoutQuery[] = "TND";
  int64_t poolBlockSize = 128;  // scoring pooling block length
  aclOpExecutor* executor = nullptr;

  // Non-quantized: pass nullptr for keyScaleOptional and queryScaleOptional; pass 1 for compressFactor
  int ret = aclnnMsaIndexScoreV2GetWorkspaceSize(
      resources.queryTensor,
      resources.keyTensor,
      resources.startLocTensor,
      resources.blockTableTensor,
      nullptr,  // queryScaleOptional
      nullptr,  // keyScaleOptional
      resources.attenMaskTensor,
      resources.actualSeqQlenTensor,
      resources.actualSeqKlenTensor,
      layoutKey,
      sparseMode,
      initBlocks,
      localBlocks,
      layoutQuery,
      poolBlockSize,
      0,  // returnChoice: score
      16, // topk ignored in score mode
      1,  // compressFactor
      resources.scoreTensor,
      nullptr, // sparseIndices
      nullptr, // sparseValues
      nullptr, // sparseCount
      workspaceSize,
      &executor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("aclnnMsaIndexScoreV2GetWorkspaceSize failed. ERROR: %d\n", ret);
    return ret;
  }

  if (*workspaceSize > 0ULL) {
    ret = aclrtMalloc(workspaceAddr, *workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
      LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
      return ret;
    }
  }

  ret = aclnnMsaIndexScoreV2(*workspaceAddr, *workspaceSize, executor, stream);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("aclnnMsaIndexScoreV2 failed. ERROR: %d\n", ret);
    return ret;
  }
  return ACL_SUCCESS;
}

int PrintScoreOutResult(const std::vector<int64_t>& shape, void** deviceAddr) {
  auto size = GetShapeSize(shape);
  std::vector<float> resultData(size, 0.0f);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                         *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
    return ret;
  }
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("score result[%ld] is: %f\n", i, resultData[i]);
  }
  return ACL_SUCCESS;
}

void CleanupResources(TensorResources& resources, void* workspaceAddr,
                      aclrtStream stream, int32_t deviceId) {
  if (resources.queryTensor) {
    aclDestroyTensor(resources.queryTensor);
  }
  if (resources.keyTensor) {
    aclDestroyTensor(resources.keyTensor);
  }
  if (resources.blockTableTensor) {
    aclDestroyTensor(resources.blockTableTensor);
  }
  if (resources.attenMaskTensor) {
    aclDestroyTensor(resources.attenMaskTensor);
  }
  if (resources.actualSeqQlenTensor) {
    aclDestroyTensor(resources.actualSeqQlenTensor);
  }
  if (resources.actualSeqKlenTensor) {
    aclDestroyTensor(resources.actualSeqKlenTensor);
  }
  if (resources.startLocTensor) {
    aclDestroyTensor(resources.startLocTensor);
  }
  if (resources.scoreTensor) {
    aclDestroyTensor(resources.scoreTensor);
  }

  if (resources.queryDeviceAddr) {
    aclrtFree(resources.queryDeviceAddr);
  }
  if (resources.keyDeviceAddr) {
    aclrtFree(resources.keyDeviceAddr);
  }
  if (resources.blockTableDeviceAddr) {
    aclrtFree(resources.blockTableDeviceAddr);
  }
  if (resources.attenMaskDeviceAddr) {
    aclrtFree(resources.attenMaskDeviceAddr);
  }
  if (resources.actualSeqQlenDeviceAddr) {
    aclrtFree(resources.actualSeqQlenDeviceAddr);
  }
  if (resources.actualSeqKlenDeviceAddr) {
    aclrtFree(resources.actualSeqKlenDeviceAddr);
  }
  if (resources.startLocDeviceAddr) {
    aclrtFree(resources.startLocDeviceAddr);
  }
  if (resources.scoreDeviceAddr) {
    aclrtFree(resources.scoreDeviceAddr);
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

}  // namespace

int main() {
  int32_t deviceId = 0;
  aclrtStream stream = nullptr;
  TensorResources resources = {};
  void* workspaceAddr = nullptr;
  uint64_t workspaceSize = 0;
  constexpr int64_t T1 = 2;
  constexpr int64_t N1 = 2;
  constexpr int64_t maxBlockNumPerSeq = 2;
  std::vector<int64_t> scoreShape = {N1, T1, RoundUp(maxBlockNumPerSeq, 16)};
  int ret = ACL_SUCCESS;

  ret = Init(deviceId, &stream);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
    return ret;
  }

  ret = InitializeTensors(resources);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("InitializeTensors failed. ERROR: %d\n", ret);
    CleanupResources(resources, workspaceAddr, stream, deviceId);
    return ret;
  }

  ret = ExecuteMsaIndexScore(resources, stream, &workspaceAddr, &workspaceSize);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("ExecuteMsaIndexScore failed. ERROR: %d\n", ret);
    CleanupResources(resources, workspaceAddr, stream, deviceId);
    return ret;
  }

  ret = aclrtSynchronizeStream(stream);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
    CleanupResources(resources, workspaceAddr, stream, deviceId);
    return ret;
  }

  PrintScoreOutResult(scoreShape, &resources.scoreDeviceAddr);

  CleanupResources(resources, workspaceAddr, stream, deviceId);
  return 0;
}
```

The differences between TND/BNBD and the BBND example above are as follows:

```cpp
// BNBD PageAttention: layoutKey="BNBD", key is [block_num, N2, page_size, D]
char layoutKeyBnbd[] = "BNBD";
std::vector<int64_t> keyShapeBnbd = {blockNum, N2, blockSize, D};

// TND packed key: layoutKey="TND", pass nullptr for blockTableOptional, actualSeqKlenOptional is a [B+1] prefix sum
char layoutKeyTnd[] = "TND";
constexpr int64_t T2 = 256;
std::vector<int64_t> keyShapeTnd = {T2, N2, D};
std::vector<int64_t> actualSeqKlenShapeTnd = {B + 1};  // for example {0, T2}
aclTensor* blockTableTnd = nullptr;
```

<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT products</term>: The following examples show configurations for block length 16 and different query layouts.

```cpp
// BBND page length 16 example: key [block_num, 16, N2, D], blockTableOptional must not be passed in as nullptr.
// First intra-block max, then inter-head max. score is [1, T1, RoundUp(page table width × scoring blocks per page, 16)]. The query head count must divide 128.
char layoutKeyBlk16[] = "BBND";
std::vector<int64_t> keyShapeBlk16 = {blockNum, 16, N2, D};

// query BSND + key BBND: layoutQuery="BSND", query [B, S1, N1, D], key is still paged.
char layoutQueryBsnd[] = "BSND";
std::vector<int64_t> queryShapeBsnd = {B, S1, N1, D};

// query and key both BNSD (logical block length 16): pass nullptr for blockTableOptional.
char layoutQueryBnsd[] = "BNSD";
char layoutKeyBnsd[] = "BNSD";
std::vector<int64_t> queryShapeBnsd = {B, N1, S1, D};
std::vector<int64_t> keyShapeBnsd = {B, N2, S2, D};
```

**Compressed non-paged TND example** (see [L0-cf4-packed-tnd](../examples/test_aclnn_msa_index_score_v2.cpp))

- Both query and key use FLOAT16. Set `poolBlockSize=16`, `compressFactor=4`, `sparseMode=0`, and `returnChoice=0`. Each of the two requests has one query token. Set `actualSeqQlenOptional=[0,1,2]`, use query shape `[2,16,128]`, and pass `nullptr` for `blockTableOptional`.
- The original KV lengths are 257 and 65, so pass the prefix sum `actualSeqKlenOptional=[0,257,322]`. The requests need $\lceil257/4\rceil=65$ and $\lceil65/4\rceil=17$ rows, giving key shape `[82,1,128]`. Rounding up the total length divided by 4 would leave the key one row short.
- Each block reduces up to 4 key rows. The requests have 17 and 5 logical blocks. Rounding the maximum of 17 up to 32 gives score shape `[1,2,32]`.
- With `startLoc=[0,0]`, `initBlocks=1`, and `localBlocks=2`, prefix block 0 and local blocks 15 and 16 of the first request keep their scaled scores after the reduction across heads.
<!-- end id10 -->

When calling fused TopK, explicitly pass in `returnChoice=1` or 2 and the required `topk`, and set `score` to `nullptr`. Create `sparseIndices` and `sparseCount` according to the parameter table, and also create `sparseValues` when `returnChoice=2`. When compressing the key, also explicitly pass in the corresponding `compressFactor`, for example 4.
