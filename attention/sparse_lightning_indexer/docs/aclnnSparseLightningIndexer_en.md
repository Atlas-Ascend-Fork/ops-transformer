# aclnnSparseLightningIndexer

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:20:05.765Z pushedAt=2026-11-25T07:56:02.003Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Not supported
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

- Description: aclnnSparseLightningIndexer implements candidate consumer semantics. On the LightningIndexerV2 weighted ReLU scoring framework, it consumes the candidate block indices output by the upstream source operator (the candidateBlockIndices output by aclnnLightningIndexerV3 when candidateTopkBlocks is enabled), and performs leak-free TopK within the candidate for each query row. Positions that are reachable and hit a candidate block participate in ranking with their actual scores. All other positions (unreachable, or reachable but not within the candidate) are invalid and not selected. Non-candidate block indices never enter the topk output. When the number of valid entries within the candidate is less than topk, the remaining slots are filled with -1. The operator outputs the top-k indices of each query row and the TopK scores (when returnValue is 1). The operator only registers on the ascend910b / ascend910_93 platforms (arch22), and must be used together with the candidate source mode of the upstream aclnnLightningIndexerV3.

- Formula (for each batch b and query row i, N2=1):

  $$
  \begin{aligned}
  score(b,i,:) &= \mathrm{DoReduce}(W \odot ReLU(Q_{index} @ K_{index}^{T})) \in \R^{S_2} \\
  score'(b,i,p) &= \begin{cases}
      score(b,i,p) & p < vl(b,i) \text{ and } \lfloor p / blockSize \rfloor \in candSet(b,i) \\
      -\infty      & \text{ otherwise (} p \geq vl(b,i) \text{, or reachable but not within the candidate)}
  \end{cases} \\
  nvalid(b,i) &= \left|\{\, p : score'(b,i,p) > -\infty \,\}\right| \\
  sparseIndices(b,i,k) &= \begin{cases}
      \mathrm{topK}(score'(b,i,:))_k & k < \min(topk,\ nvalid(b,i)) \\
      -1 & \min(topk,\ nvalid(b,i)) \le k < topk
  \end{cases} \\
  sparseValues(b,i,k) &= \begin{cases}
      score(b,i,\ sparseIndices(b,i,k)) & k < \min(topk,\ nvalid(b,i)),\ returnValue=1 \\
      \text{ always empty tensor } (0,) & returnValue=0
  \end{cases}
  \end{aligned}
  $$

  The symbols are described as follows:

  - $vl(b,i)$: row-reachable prefix length, inferred from the causal mask, sequsedKOptional/cuSeqlensKOptional, and cmpRatio (including the cmpResidualKOptional remainder).
  - $blockSize$: the candidateBlockSize attribute.
  - $candSet(b,i)$: the set of candidate block numbers (from candidateBlockIndices; duplicates, out-of-range values, and -1 are treated as "non-candidate").
  - $nvalid(b,i)$: the number of valid positions within the candidate.
  - $\mathrm{DoReduce}$: the weighted sum along the g (multi-head) direction.
  - $W$: the multi-head weight projection matrix; $\odot$: element-wise multiplication; @: matrix multiplication.

- Candidate block semantics: candidate block j indicates the interval [j×candidateBlockSize, (j+1)×candidateBlockSize) of the row-reachable prefix in the compressed K position space. Block numbers are consumed by relative numbering within the batch. The total number of blocks per row is numBlocks = ceil(actS2 / candidateBlockSize), where actS2 is the compressed K valid length of the batch, inferred from sequsedKOptional/cuSeqlensKOptional/k shape and cmpRatio (including the cmpResidualKOptional remainder).

## Function Prototype

The operator execution API is a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnSparseLightningIndexerGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that includes the operator computation flow. Then call the "aclnnSparseLightningIndexer" API to execute the computation.

```cpp
aclnnStatus aclnnSparseLightningIndexerGetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *w,
    const aclTensor *cuSeqlensQOptional,
    const aclTensor *cuSeqlensKOptional,
    const aclTensor *sequsedQOptional,
    const aclTensor *sequsedKOptional,
    const aclTensor *cmpResidualKOptional,
    const aclTensor *blockTableOptional,
    const aclTensor *outputIdxOffsetOptional,
    const aclTensor *metadataOptional,
    const aclTensor *candidateBlockIndices,
    const aclTensor *candidateBlockLengthOptional,
    int64_t           topk,
    int64_t           maxSeqlenQ,
    char             *layoutQOptional,
    char             *layoutKOptional,
    int64_t           maskMode,
    int64_t           cmpRatio,
    int64_t           returnValue,
    int64_t           candidateBlockSize,
    const aclTensor  *sparseIndicesOut,
    const aclTensor  *sparseValuesOut,
    uint64_t         *workspaceSize,
    aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnSparseLightningIndexer(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    aclrtStream       stream)
```

## aclnnSparseLightningIndexerGetWorkspaceSize

- **Parameters:**

  > [!NOTE]
  >
  > - The dimension meanings of the q, k, and w parameters: B (Batch Size) indicates the batch size of the input samples, S (Sequence Length) indicates the sequence length of the input samples, N (Head Num) indicates the number of heads, D (Head Dim) indicates the dimension of each head, and T indicates the cumulative sum of the sequence lengths of all batch input samples.
  > - S1 indicates S in the q shape, S2 indicates S in the k shape, T indicates T in the q/k shape, N1 indicates N in the q shape, and N2 indicates N in the k shape. N2 only supports 1.
  > - block_num is the total number of blocks in PageAttention, and block_size is the number of tokens in one block, with a value in [16, 1024] and a multiple of 16.
  > - k is the Key sequence compressed by cmpRatio. The compressed K valid length of each batch is inferred from sequsedKOptional/cuSeqlensKOptional/k shape and cmpRatio (including the cmpResidualKOptional remainder).

  <table style="undefined;table-layout: fixed; width: 1601px"><colgroup>
  <col style="width: 240px">
  <col style="width: 110px">
  <col style="width: 250px">
  <col style="width: 380px">
  <col style="width: 180px">
  <col style="width: 110px">
  <col style="width: 160px">
  <col style="width: 110px">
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
    <td>q (const aclTensor*)</td>
    <td>Input</td>
    <td>The input Q in the formula (consistent with the upstream source operator).</td>
    <td><ul><li>Empty tensor is not supported.</li><li>The data type must remain consistent with k.</li><li>When layout_q is BSND, the shape is (B, S1, N1, D).</li><li>When layout_q is TND, the shape is (T, N1, D).</li></ul></td>
    <td>BFLOAT16, FLOAT16</td>
    <td>ND</td>
    <td>3-4</td>
    <td>x</td>
    </tr>
    <tr>
    <td>k (const aclTensor*)</td>
    <td>Input</td>
    <td>The input K in the formula (consistent with the upstream source operator).</td>
    <td><ul><li>Empty tensor is not supported.</li><li>N2 must be 1.</li><li>block_num is the total number of blocks in PageAttention, and block_size is the number of tokens in one block, with a value in [16, 1024] and a multiple of 16.</li><li>When layout_k is BSND, the shape is (B, S2, N2, D).</li><li>When layout_k is TND, the shape is (T, N2, D).</li><li>When layout_k is PA_BBND, the shape is (block_num, block_size, N2, D).</li></ul></td>
    <td>BFLOAT16, FLOAT16</td>
    <td>ND</td>
    <td>3-4</td>
    <td>√ (only the PA_BBND layout supports a non-contiguous axis 0)</td>
    </tr>
    <tr>
    <td>w (const aclTensor*)</td>
    <td>Input</td>
    <td>The input W in the formula (consistent with the upstream source operator).</td>
    <td><ul><li>Empty tensor is not supported.</li><li>When layout_q is BSND, the shape is (B, S1, N1).</li><li>When layout_q is TND, the shape is (T, N1).</li></ul></td>
    <td>FLOAT</td>
    <td>ND</td>
    <td>2-3</td>
    <td>x</td>
    </tr>
    <tr>
    <td>cuSeqlensQOptional (const aclTensor*)</td>
    <td>Input</td>
    <td>The cumulative sum (prefix sum) of the valid token counts of q in the current batch and preceding batches.</td>
    <td><ul><li>Mandatory when layout_q is TND. The first element is fixed to 0.</li><li>Not recommended when layout_q is BSND.</li><li>The shape is (B+1,).</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>1</td>
    <td>x</td>
    </tr>
    <tr>
    <td>cuSeqlensKOptional (const aclTensor*)</td>
    <td>Input</td>
    <td>The cumulative sum (prefix sum) of the valid token counts of k in the current batch and preceding batches.</td>
    <td><ul><li>Mandatory when layout_k is TND.</li><li>Passing in when layout_k is BSND causes an error.</li><li>Not passed when layout_k is PA_BBND.</li><li>The shape is (B+1,).</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>1</td>
    <td>x</td>
    </tr>
    <tr>
    <td>sequsedQOptional (const aclTensor*)</td>
    <td>Input</td>
    <td>The actual length of q per batch (reserved bit for API alignment).</td>
    <td><ul><li>This operator (arch22) does not support passing in. A non-empty value is rejected by host-side validation.</li><li>Pass nullptr. The q length is determined by shape S1 or cuSeqlensQOptional.</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>sequsedKOptional (const aclTensor*)</td>
    <td>Input</td>
    <td>The actual (compressed) length of k per batch.</td>
    <td><ul><li>Mandatory when PA_BBND.</li><li>Optional when BSND. If passed, it participates in the k valid length computation (actS2Orig = sequsedK×cmpRatio + cmpResidualK).</li><li>Not supported when TND. A non-empty value is rejected by host-side validation (TND scores by the cu_seqlens_k difference (physical segment length) and does not consume seqused_k).</li><li>The shape is (B,).</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>1</td>
    <td>x</td>
    </tr>
    <tr>
    <td>cmpResidualKOptional (const aclTensor*)</td>
    <td>Input</td>
    <td>The remainder of the number of tokens before k compression divided by cmpRatio.</td>
    <td><ul><li>The host side does not validate shape/dtype (cross-operator constraint).</li><li>Combined with sequsedKOptional/cuSeqlensKOptional, it participates in the compressed length computation.</li><li>It must remain consistent with the cmpResidualKOptional passed in by the upstream source operator.</li><li>The shape is (B,).</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>1</td>
    <td>x</td>
    </tr>
    <tr>
    <td>blockTableOptional (const aclTensor*)</td>
    <td>Input</td>
    <td>The block mapping table used for KV storage in PageAttention.</td>
    <td><ul><li>Mandatory when PA_BBND. dim0 must equal B.</li><li>Passing in when not PA causes an error.</li><li>The length of the second dimension must not be less than maxBlockNumPerSeq (the number of blocks corresponding to the maximum valid sequence length in each batch).</li><li>The shape is (B, maxBlockNumPerSeq).</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>2</td>
    <td>x</td>
    </tr>
    <tr>
    <td>outputIdxOffsetOptional (const aclTensor*)</td>
    <td>Input</td>
    <td>Output index offset (reserved bit for API alignment).</td>
    <td><ul><li>This operator (arch22) does not support passing in. A non-empty value is rejected by host-side validation.</li><li>Pass nullptr. The output index is not offset.</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>metadataOptional (const aclTensor*)</td>
    <td>Input</td>
    <td>Metadata (reserved bit for API alignment).</td>
    <td><ul><li>arch22 does not consume it, and a non-empty value is rejected by host-side validation (the input bit is reserved only for IR compatibility). Pass nullptr.</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>candidateBlockIndices (const aclTensor*)</td>
    <td>Input</td>
    <td>Candidate block indices (required, directly connected to the candidateBlockIndices output of the source operator).</td>
    <td><ul><li>Mandatory. Empty tensor is not supported.</li><li>candBlocks = the last dimension of the shape, with a value in (0, 2048] and a multiple of 64.</li><li>When layout_q is BSND, the shape is (B, S1, N2, candBlocks).</li><li>When layout_q is TND, the shape is (T, N2, candBlocks).</li><li>The value range is [0, numBlocks) or -1. Slots are unordered.</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>3-4</td>
    <td>x</td>
    </tr>
    <tr>
    <td>candidateBlockLengthOptional (const aclTensor*)</td>
    <td>Input</td>
    <td>Reserved API.</td>
    <td><ul><li>Only accept nullptr or an empty tensor with 0 elements (any shape, numel==0). A non-empty value causes an error.</li><li>The shape is (0,).</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>1</td>
    <td>-</td>
    </tr>
    <tr>
    <td>topk (int64_t)</td>
    <td>Input</td>
    <td>The number of Key token indices to reserve in the topK stage.</td>
    <td>Value in (0, 2048]. Always validated (this operator has no fallback path for values over 2048).</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>maxSeqlenQ (int64_t)</td>
    <td>Input</td>
    <td>The maximum sequence length of q (reserved bit for API alignment).</td>
    <td>Only accept -1. A value other than -1 is rejected by host-side validation (the arch22 Kernel does not consume it).</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>layoutQOptional (char*)</td>
    <td>Input</td>
    <td>Identifies the data layout format of the input q.</td>
    <td><ul><li>Supports BSND and TND.</li><li>When layout_k is not PA_BBND, layout_q and layout_k must be consistent.</li></ul></td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>layoutKOptional (char*)</td>
    <td>Input</td>
    <td>Identifies the data layout format of the input k.</td>
    <td><ul><li>Supports BSND, TND, and PA_BBND.</li><li>When layout_k is not PA_BBND, layout_q and layout_k must be consistent.</li></ul></td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>maskMode (int64_t)</td>
    <td>Input</td>
    <td>Indicates the mask mode.</td>
    <td><ul><li>0 indicates no mask, and 3 indicates the rightDownCausal (causal) mask.</li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>cmpRatio (int64_t)</td>
    <td>Input</td>
    <td>Used for sparse computation. Indicates the compression multiple of k.</td>
    <td><ul><li>Value in (0, 128] and must be a power of 2. Non-power values are rejected.</li><li>This operator strictly validates the power of 2 on the host (the upstream source operator host only validates (0, 128]). The configuration must remain consistent with the source side.</li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>returnValue (int64_t)</td>
    <td>Input</td>
    <td>Whether to output the TopK scores.</td>
    <td><ul><li>Value ∈ {0,1}. Other values are rejected with an error.</li><li>0: sparseValuesOut is always empty (0,), and the Kernel does not write to it.</li><li>1: sparseValuesOut outputs the actual TopK scores of the selected positions (same shape as sparseIndicesOut, dtype FLOAT32, invalid slot value=0).</li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>candidateBlockSize (int64_t)</td>
    <td>Input</td>
    <td>The candidate block granularity, that is, the number of positions contained in each candidate block in the compressed K space.</td>
    <td><ul><li>Supports powers of 2 within [2, 64] (2, 4, 8, 16, 32, 64).</li><li>Must remain consistent with the candidateBlockSize of the upstream source operator (caller constraint; the framework layer cannot validate across operators).</li></ul></td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>sparseIndicesOut (const aclTensor*)</td>
    <td>Output</td>
    <td>The Indices output in the formula (leak-free TopK indices).</td>
    <td><ul><li>Empty tensor is not supported.</li><li>Valid slots are the reachable positions within the candidate, sorted in descending order of score (the order of equal scores is not guaranteed).</li><li>When the number of valid entries within the candidate nvalid &lt; topk, all subsequent slots are filled with -1 (all invalid slots, including reachable positions outside the candidate, are -1, and no index outside the candidate is output). A fully invalid row outputs all -1.</li><li>When layout_q is BSND, the shape is (B, S1, N2, topk).</li><li>When layout_q is TND, the shape is (T, N2, topk).</li></ul></td>
    <td>INT32</td>
    <td>ND</td>
    <td>3-4</td>
    <td>x</td>
    </tr>
    <tr>
    <td>sparseValuesOut (const aclTensor*)</td>
    <td>Output</td>
    <td>The Values output (TopK scores, dual-branch).</td>
    <td><ul><li>The aclnn layer still performs non-empty validation. A non-empty tensor must be passed in.</li><li>When returnValue is 0: the actual output shape is (0,), and the Kernel does not write to it.</li><li>When returnValue is 1: the shape is exactly the same as sparseIndicesOut. Valid slots are the actual TopK scores of the selected positions (direct output from the fp32 scoring domain), and the bit corresponding to a -1 slot has value=0.</li><li>When layout_q is BSND, the shape is (B, S1, N2, topk). When layout_q is TND, the shape is (T, N2, topk).</li></ul></td>
    <td>FLOAT</td>
    <td>ND</td>
    <td>1, 3-4</td>
    <td>-</td>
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

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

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
      <td>If the passed-in parameter is a required input, output, or required attribute and is a null pointer, 161001 is returned.</td>
      </tr>
      <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data types and data formats of q, k, w, candidate_block_indices, sparse_indices, and sparse_values are not within the supported range.</td>
      </tr>
      <tr>
      <td rowspan="3">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="3">561002</td>
      <td>The shape is invalid, for example: the dimensions of q/k/candidate_block_indices/sparse_indices or the values of each dimension are not within the supported range (including an empty tensor); the last dimension of candidate_block_indices is not within (0, 2048] or is not a multiple of 64.</td>
      </tr>
      <tr>
      <td>The data type or shape constraints between the inputs and outputs are not satisfied, for example: the data types of q and k are inconsistent; the batch, S1, N2, and topk related dimensions of q, w, sparse_indices, and candidate_block_indices are inconsistent with k.</td>
      </tr>
      <tr>
      <td>The attribute value is invalid, for example: topk is not within (0, 2048]; cmp_ratio is not within (0, 128] or is not a power of 2; mask_mode is not 0 or 3; return_value is not 0 or 1; max_seqlen_q is not -1; candidate_block_size is not a power of 2 within [2, 64]; candidate_block_length is a non-empty tensor; seqused_q/output_idx_offset/metadata is non-empty; seqused_k is non-empty when layout_k is TND.</td>
      </tr>
      </tbody>
    </table>

## aclnnSparseLightningIndexer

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
      <td>The workspace memory address allocated on the Device side.</td>
      </tr>
      <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnSparseLightningIndexerGetWorkspaceSize.</td>
      </tr>
      <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which includes the operator computation flow.</td>
      </tr>
      <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The Stream that specifies the task to execute.</td>
      </tr>
    </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation: aclnnSparseLightningIndexer defaults to a deterministic implementation.
- Input shape constraints:
  - N1 of q supports [1, 64]. N2 of k only supports 1. headDim (D) only supports 128.
  - When layout_k is not PA_BBND, layout_q and layout_k must be consistent. When PA_BBND, block_table is mandatory and dim0 equals B, seqused_k is mandatory, and k only allows a non-contiguous axis 0.
  - When layout_k is TND, cuSeqlensKOptional is mandatory and sequsedKOptional is not supported (a non-empty value causes an error; TND scores by the cu_seqlens_k difference and does not consume seqused_k). When layout_k is BSND, passing in cuSeqlensKOptional causes an error.
- Candidate constraints:
  - candidateBlockIndices is mandatory (REQUIRED, INT32). candBlocks (the last dimension of the shape) ∈ (0, 2048] and is a multiple of 64. This operator has no candidate_topk_blocks attribute (the width is inferred from the input shape).
  - candidateBlockSize is a power of 2 within [2, 64]. It must remain consistent with the candidateBlockSize of the upstream source operator (caller constraint; the framework layer cannot validate across operators).
  - candidateBlockLength is reserved: only accept nullptr/empty tensor (numel==0). A non-empty value causes an error
    "candidate_block_length is reserved and only empty tensor is supported yet".
- Attribute restrictions:
  - topk ∈ (0, 2048], always validated (>2048 causes an error).
  - returnValue ∈ {0,1}. Other values are rejected with an error ("Return_value only supports 0 or 1").
  - maskMode only supports 0 or 3.
  - cmpRatio is strictly validated by this operator's host as (0, 128] and a power of 2. The upstream source operator (aclnnLightningIndexerV3) host only validates (0, 128]. The configurations on both sides must remain consistent.
  - maxSeqlenQ only supports -1. seqused_q / output_idx_offset / metadata are rejected by arch22 host-side validation (reserved bits for API alignment; pass nullptr). seqused_k with a non-empty value is also rejected by host-side validation when layout_k is TND.
- The remaining constraints (layout combinations, PA block_table, N2=1, head_dim=128, etc.) are consistent with the upstream operator aclnnLightningIndexerV3.

## Cross-operator Constraints

- candidateBlockIndices is directly connected to the candidateBlockIndices output of aclnnLightningIndexerV3 (when candidateTopkBlocks is enabled). The block numbers are batch-relative compressed block numbers within the same forward. Slots are unordered (the consumer side consumes them as a set).
- The candidate block numbers do not include the output_idx_offset offset.
- candidateBlockSize and cmpRatio must be consistent with the source-side configuration.

- The candidate width candBlocks is inferred from the last dimension of the input tensor shape.

## Example

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include "securec.h"
#include "acl/acl.h"
#include "aclnnop/aclnn_sparse_lightning_indexer.h"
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

// Empty tensor (the empty passing method of the reserved candidateBlockLengthOptional API)
int CreateEmptyAclTensor(aclTensor** tensor)
{
    std::vector<int64_t> shape = {0};
    std::vector<int64_t> strides = {1};
    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_INT32, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), nullptr);
    return 0;
}

struct TensorResources {
    void* queryDeviceAddr = nullptr;
    void* keyDeviceAddr = nullptr;
    void* weightsDeviceAddr = nullptr;
    void* candidateBlockIndicesDeviceAddr = nullptr;
    void* sparseIndicesDeviceAddr = nullptr;
    void* sparseValuesDeviceAddr = nullptr;

    aclTensor* queryTensor = nullptr;
    aclTensor* keyTensor = nullptr;
    aclTensor* weightsTensor = nullptr;
    aclTensor* candidateBlockIndicesTensor = nullptr;
    aclTensor* candidateBlockLengthTensor = nullptr; // Empty tensor placeholder
    aclTensor* sparseIndicesTensor = nullptr;
    aclTensor* sparseValuesTensor = nullptr;
};

int InitializeTensors(TensorResources& resources)
{
    // BSND/BSND, FP16: B=2, S1=8, N1=8, D=128, S2=64, topk=32, maskMode=0, cmpRatio=1
    // candidateBlockIndices: [B, S1, N2=1, candBlocks=64] (S2=64 / candidateBlockSize=8 → 8 blocks,
    // 0..7 are all candidates, and the remaining slots are -1)
    int64_t B = 2;
    int64_t S1 = 8;
    int64_t N1 = 8;
    int64_t D = 128;
    int64_t N2 = 1;
    int64_t S2 = 64;
    int64_t topk = 32;
    int64_t candBlocks = 64;
    int64_t blockSize = 8;
    int64_t numBlocks = S2 / blockSize;

    std::vector<int64_t> queryShape = {B, S1, N1, D};
    std::vector<int64_t> keyShape = {B, S2, N2, D};
    std::vector<int64_t> weightsShape = {B, S1, N1};
    std::vector<int64_t> candidateBlockIndicesShape = {B, S1, N2, candBlocks};
    std::vector<int64_t> sparseIndicesShape = {B, S1, N2, topk};
    std::vector<int64_t> sparseValuesShape = {B, S1, N2, topk};

    int64_t queryShapeSize = GetShapeSize(queryShape);
    int64_t keyShapeSize = GetShapeSize(keyShape);
    int64_t weightsShapeSize = GetShapeSize(weightsShape);
    int64_t candidateShapeSize = GetShapeSize(candidateBlockIndicesShape);
    int64_t sparseIndicesShapeSize = GetShapeSize(sparseIndicesShape);
    int64_t sparseValuesShapeSize = GetShapeSize(sparseValuesShape);

    std::vector<uint16_t> queryHostData(queryShapeSize, 0x3C00);
    std::vector<uint16_t> keyHostData(keyShapeSize, 0x3C00);
    std::vector<float> weightsHostData(weightsShapeSize, 1.0f);
    std::vector<int32_t> candidateHostData(candidateShapeSize, -1);
    for (int64_t i = 0; i < candidateShapeSize; i++) {
        int64_t slot = i % candBlocks;
        if (slot < numBlocks) {
            candidateHostData[i] = static_cast<int32_t>(slot); // All candidates (cover all block numbers)
        }
    }
    std::vector<int32_t> sparseIndicesHostData(sparseIndicesShapeSize, 0);
    std::vector<float> sparseValuesHostData(sparseValuesShapeSize, 0.0f);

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
    ret = CreateAclTensor(candidateHostData, candidateBlockIndicesShape, &resources.candidateBlockIndicesDeviceAddr,
                          aclDataType::ACL_INT32, &resources.candidateBlockIndicesTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        return ret;
    }
    // candidateBlockLengthOptional: reserved API empty passing method (shape (0,))
    ret = CreateEmptyAclTensor(&resources.candidateBlockLengthTensor);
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
    return ACL_SUCCESS;
}

// return_value=0: sparseValuesOut is always empty (0,), and the kernel does not write to it (the aclnn layer still requires a non-empty tensor to be passed in,
// this example allocates the full size (B, S1, N2, topk))
int ExecuteSparseLightningIndexer(TensorResources& resources, aclrtStream stream, void** workspaceAddr,
                                  uint64_t* workspaceSize)
{
    int64_t topk = 32;
    int64_t maxSeqlenQ = -1;
    int64_t maskMode = 0;
    int64_t cmpRatio = 1;
    int64_t returnValue = 0;
    int64_t candidateBlockSize = 8; // A power of 2 within [2, 64]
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

    // sequsedQ/outputIdxOffset/metadata are reserved bits for API alignment. Pass nullptr on arch22
    int ret = aclnnSparseLightningIndexerGetWorkspaceSize(
        resources.queryTensor, resources.keyTensor, resources.weightsTensor, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, resources.candidateBlockIndicesTensor, resources.candidateBlockLengthTensor,
        topk, maxSeqlenQ, layoutQuery, layoutKey, maskMode, cmpRatio, returnValue, candidateBlockSize,
        resources.sparseIndicesTensor, resources.sparseValuesTensor, workspaceSize, &executor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnSparseLightningIndexerGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret;
    }

    if (*workspaceSize > 0ULL) {
        ret = aclrtMalloc(workspaceAddr, *workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (!CHECK_RET(ret == ACL_SUCCESS)) {
            LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
            return ret;
        }
    }

    ret = aclnnSparseLightningIndexer(*workspaceAddr, *workspaceSize, executor, stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnSparseLightningIndexer failed. ERROR: %d\n", ret);
        return ret;
    }

    return ACL_SUCCESS;
}

// return_value=1 call example: sparseValuesOut outputs the actual TopK scores (same shape as sparseIndicesOut,
// valid slots are the actual fp32 scores of the selected positions, and the bit corresponding to a -1 slot has value=0; the indices output is consistent with return_value=0)
int ExecuteSparseLightningIndexerRv1(TensorResources& resources, aclrtStream stream)
{
    int64_t topk = 32;
    int64_t maxSeqlenQ = -1;
    int64_t maskMode = 0;
    int64_t cmpRatio = 1;
    int64_t returnValue = 1;
    int64_t candidateBlockSize = 8;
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

    uint64_t workspaceSize = 0;
    void* workspaceAddr = nullptr;
    aclOpExecutor* executor = nullptr;

    // sparseValuesTensor must be a non-empty tensor with the same shape as sparseIndicesOut ((B, S1, N2, topk))
    int ret = aclnnSparseLightningIndexerGetWorkspaceSize(
        resources.queryTensor, resources.keyTensor, resources.weightsTensor, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, resources.candidateBlockIndicesTensor, resources.candidateBlockLengthTensor,
        topk, maxSeqlenQ, layoutQuery, layoutKey, maskMode, cmpRatio, returnValue, candidateBlockSize,
        resources.sparseIndicesTensor, resources.sparseValuesTensor, &workspaceSize, &executor);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnSparseLightningIndexerGetWorkspaceSize(rv=1) failed. ERROR: %d\n", ret);
        return ret;
    }

    if (workspaceSize > 0ULL) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (!CHECK_RET(ret == ACL_SUCCESS)) {
            LOG_PRINT("allocate workspace(rv=1) failed. ERROR: %d\n", ret);
            return ret;
        }
    }

    ret = aclnnSparseLightningIndexer(workspaceAddr, workspaceSize, executor, stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnSparseLightningIndexer(rv=1) failed. ERROR: %d\n", ret);
        return ret;
    }
    ret = aclrtSynchronizeStream(stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtSynchronizeStream(rv=1) failed. ERROR: %d\n", ret);
        return ret;
    }
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }

    return ACL_SUCCESS;
}

int PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr)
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
        LOG_PRINT("sparse_indices result[%ld] is: %d\n", i, resultData[i]);
    }
    return ACL_SUCCESS;
}

// Values printing of the return_value=1 example: valid slots are the actual TopK scores, and the bit corresponding to a -1 slot is 0
int PrintValuesResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0.0f);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("copy values result from device to host failed. ERROR: %d\n", ret);
        return ret;
    }
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("sparse_values result[%ld] is: %f\n", i, resultData[i]);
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
    if (resources.candidateBlockIndicesTensor) {
        aclDestroyTensor(resources.candidateBlockIndicesTensor);
    }
    if (resources.candidateBlockLengthTensor) {
        aclDestroyTensor(resources.candidateBlockLengthTensor);
    }
    if (resources.sparseIndicesTensor) {
        aclDestroyTensor(resources.sparseIndicesTensor);
    }
    if (resources.sparseValuesTensor) {
        aclDestroyTensor(resources.sparseValuesTensor);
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
    if (resources.candidateBlockIndicesDeviceAddr) {
        aclrtFree(resources.candidateBlockIndicesDeviceAddr);
    }
    if (resources.sparseIndicesDeviceAddr) {
        aclrtFree(resources.sparseIndicesDeviceAddr);
    }
    if (resources.sparseValuesDeviceAddr) {
        aclrtFree(resources.sparseValuesDeviceAddr);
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
    int64_t S1 = 8;
    int64_t N2 = 1;
    int64_t topk = 32;
    std::vector<int64_t> sparseIndicesShape = {B, S1, N2, topk};
    int ret = ACL_SUCCESS;

    ret = Init(deviceId, &stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
        return ret;
    }

    // This operator only registers on ascend910b/ascend910_93 (other archs are not supported at the framework level).
    // The platform information must be read after device initialization (before device initialization, GetCurNpuArch()
    // returns an invalid value, and the gate always hits the early return, causing the example to run without doing anything).
    if (op::GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_2201) {
        LOG_PRINT("skip: requires ascend910b/ascend910_93 (arch22), current arch = %u.\n",
                  static_cast<uint32_t>(op::GetCurrentPlatformInfo().GetCurNpuArch()));
        CleanupResources(resources, workspaceAddr, stream, deviceId);
        return 0;
    }

    ret = InitializeTensors(resources);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("InitializeTensors failed. ERROR: %d\n", ret);
        CleanupResources(resources, workspaceAddr, stream, deviceId);
        return ret;
    }

    ret = ExecuteSparseLightningIndexer(resources, stream, &workspaceAddr, &workspaceSize);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("ExecuteSparseLightningIndexer failed. ERROR: %d\n", ret);
        CleanupResources(resources, workspaceAddr, stream, deviceId);
        return ret;
    }

    ret = aclrtSynchronizeStream(stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        CleanupResources(resources, workspaceAddr, stream, deviceId);
        return ret;
    }

    PrintOutResult(sparseIndicesShape, &resources.sparseIndicesDeviceAddr);

    // return_value=1 additional example: sparse_values outputs the actual TopK scores for the same input
    // (valid slots are actual fp32 scores, and the bit corresponding to a -1 slot is 0; the indices output is consistent with rv=0 and is overwritten by this call)
    ret = ExecuteSparseLightningIndexerRv1(resources, stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("ExecuteSparseLightningIndexerRv1 failed. ERROR: %d\n", ret);
        CleanupResources(resources, workspaceAddr, stream, deviceId);
        return ret;
    }

    ret = aclrtSynchronizeStream(stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtSynchronizeStream(rv=1) failed. ERROR: %d\n", ret);
        CleanupResources(resources, workspaceAddr, stream, deviceId);
        return ret;
    }

    PrintValuesResult(sparseIndicesShape, &resources.sparseValuesDeviceAddr);

    CleanupResources(resources, workspaceAddr, stream, deviceId);
    return 0;
}
```
