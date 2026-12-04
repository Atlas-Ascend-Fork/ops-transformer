# aclnnQuantSparseLightningIndexer

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:11:36.513Z pushedAt=2026-11-25T07:56:01.927Z nl=2 -->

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

- Operator function: `QuantSparseLightningIndexer` is the **second-level** operator of the two-level TopK (two-level TopK, which first performs coarse filtering by block and then fine filtering within the block) scheme. It selects key sparse tokens within the candidate block range and quantizes the input query and key to implement 8-bit storage and 8-bit computation.

- Operator positioning: this operator must be used together with the first-level operator `aclnnQuantLightningIndexerV2`. After the first-level operator enables source with `candidate_topk_blocks=2048`, it performs block-level scoring on each token row by treating `candidate_block_size` positions as one block, selects `candidate_topk_blocks` candidate blocks, and outputs the block-level index `candidate_block_indices`. This operator uses that index as the mandatory input `candidateBlockIndices` and performs token-level TopK only on the positions covered by the candidate blocks. **This operator is not recommended for standalone use.**

- Formula:

$$
out = \text{Top-}k\left\{[1]_{1\times g}@\left[(W@[1]_{1\times S_{k}})\odot\text{ReLU}\left(\left(Scale_Q@Scale_K^T\right)\odot\left(Q_{index}^{Quant}@{\left(K_{index}^{Quant}\right)}^T\right)\right)\right]\right\},\quad p \in \text{ candidate block}
$$

The main computation process is as follows:

1. Multiply the input parameter `query` of a token ($Q_{index}^{Quant}\in\R^{g\times d}$) by the given context `key` ($K_{index}^{Quant}\in\R^{S_{k}\times d}$) to obtain the relevance.
2. Multiply the relevance result by the dequantization coefficients `queryDequantScale` ($Scale_Q$) and `keyDequantScale` ($Scale_K^T$) corresponding to `query` and `key`, and filter invalid negative relevance signals through the activation function $ReLU$ to obtain the relevance score vector between the current token and all preceding tokens.
3. The score vector is set to $-\infty$ according to the candidate block mask (position $p$ belongs to block $\lfloor p / \text{candidate\_block\_size} \rfloor$; the score of a position whose block number is not in `candidateBlockIndices` is set to $-\infty$ and does not participate in selection; slots with fewer than $Top-k$ valid positions output `-1`), then multiplied by the weight coefficient `weights` ($W$), and the top $Top-k$ index values are selected along the g direction to obtain the output $out$.

- Typical call chain: `aclnnQuantSparseLightningIndexerMetadata` (the preceding operator of this operator, which generates the core partitioning information `metadata`) → `aclnnQuantLightningIndexerV2` (`candidate_topk_blocks=2048` enables source and outputs `candidate_block_indices`) → `aclnnQuantSparseLightningIndexer` (this operator) → sparse attention.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). The "aclnnQuantSparseLightningIndexerGetWorkspaceSize" API must be called first to obtain the workspace size required for computation and the executor that contains the operator computation flow, and then the "aclnnQuantSparseLightningIndexer" API is called to perform the computation.

```Cpp
aclnnStatus aclnnQuantSparseLightningIndexerGetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *w,
    const aclTensor *qDescale,
    const aclTensor *kDescale,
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
    int64_t          topk,
    int64_t          quantMode,
    int64_t          maxSeqlenQ,
    char            *layoutQOptional,
    char            *layoutKOptional,
    int64_t          maskMode,
    int64_t          cmpRatio,
    int64_t          returnValue,
    int64_t          candidateBlockSize,
    const aclTensor *sparseIndicesOut,
    const aclTensor *sparseValuesOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnQuantSparseLightningIndexer(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    const aclrtStream stream)
```

## aclnnQuantSparseLightningIndexerGetWorkspaceSize

- **Parameters:**

> [!NOTE]
>
> - Dimension meanings of the query, key, and weights parameters: B (Batch Size) indicates the input sample batch size, S (Sequence Length) indicates the input sample sequence length, H (Head Size) indicates the size of the hidden layer, N (Head Num) indicates the number of heads, D (Head Dim) indicates the smallest unit size of the hidden layer, and D=H/N is satisfied. T indicates the cumulative sum of the input sample sequence lengths of all batches.
> - S1 indicates S in the query shape, S2 indicates S in the key shape, T1 indicates T in the query shape, N1 indicates N in the query shape, and N2 indicates N in the key shape.
> - block_num is the total number of blocks in PageAttention, block_size is the number of tokens in one block, and candidateBlockSize is the candidate block size (the number of positions contained in each block).

  <table style="undefined;table-layout: fixed; width: 1601px"><colgroup>
  <col style="width: 264px">
  <col style="width: 132px">
  <col style="width: 232px">
  <col style="width: 330px">
  <col style="width: 164px">
  <col style="width: 119px">
  <col style="width: 215px">
  <col style="width: 145px">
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
      <td>q</td>
      <td>Input</td>
      <td>The quantized Query in the formula.</td>
      <td>Null tensor not supported. When layout_q is BSND, the shape is (B,S1,N1,D); when layout_q is TND, the shape is (T1,N1,D).</td>
      <td>INT8</td>
      <td>ND</td>
      <td>3-4</td>
      <td>x</td>
    </tr>
    <tr>
      <td>k</td>
      <td>Input</td>
      <td>The quantized Key in the formula.</td>
      <td>
          <ul>
                <li>Null tensor not supported.</li>
                <li>layout_k only supports PA_BBND (paged addressing by blockTable); supports padding-type non-contiguity on axis 0, with the stride carried by the input descriptor.</li>
                <li>When layout_k is PA_BBND, the shape is (block_num, block_size, N2, D).</li>
          </ul>
      </td>
      <td>INT8</td>
      <td>ND</td>
      <td>4</td>
      <td>Supports non-contiguity on axis 0</td>
    </tr>
    <tr>
      <td>w</td>
      <td>Input</td>
      <td>The weight coefficient W in the formula.</td>
      <td>Null tensor not supported. When layout_q is BSND, the shape is (B,S1,N1); when layout_q is TND, the shape is (T1,N1).</td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>2-3</td>
      <td>x</td>
    </tr>
    <tr>
      <td>qDescale</td>
      <td>Input</td>
      <td>The dequantization coefficient of Query in the formula.</td>
      <td>Null tensor not supported. The shape is the same as weights.</td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>2-3</td>
      <td>x</td>
    </tr>
    <tr>
      <td>kDescale</td>
      <td>Input</td>
      <td>The dequantization coefficient of Key in the formula.</td>
      <td>Null tensor not supported. The shape is the key shape with the D axis removed.</td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>Supports non-contiguity on axis 0</td>
    </tr>
    <tr>
      <td>cuSeqlensQOptional</td>
      <td>Optional input</td>
      <td>The prefix sum of the number of valid query tokens in each batch.</td>
      <td>Must be passed in when layout_q is TND; cannot be passed in when layout_q is BSND. The shape is (B+1,).</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>x</td>
    </tr>
    <tr>
      <td>cuSeqlensKOptional</td>
      <td>Optional input</td>
      <td>The prefix sum of the number of valid key tokens in each batch.</td>
      <td>Cannot be passed in when layout_k is PA_BBND. The shape is (B+1,).</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>x</td>
    </tr>
    <tr>
      <td>sequsedQOptional</td>
      <td>Optional input</td>
      <td>The number of valid query tokens in each batch.</td>
      <td>Optional when layout_q is BSND. The shape is (B,).</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>x</td>
    </tr>
    <tr>
      <td>sequsedKOptional</td>
      <td>Optional input</td>
      <td>The number of valid key tokens in each batch.</td>
      <td>Mandatory when layout_k is PA_BBND. The shape is (B,).</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>x</td>
    </tr>
    <tr>
      <td>cmpResidualKOptional</td>
      <td>Optional input</td>
      <td>The residual length of Key in the compression scenario.</td>
      <td>Must satisfy 0 &lt;= cmpResidualK[i] &lt; cmpRatio. The shape is (B,).</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>x</td>
    </tr>
    <tr>
      <td>blockTableOptional</td>
      <td>Optional input</td>
      <td>The block mapping table used for KV storage in PageAttention.</td>
      <td>Mandatory when layout_k is PA_BBND. The shape is (B, maxBlockNumPerSeq).</td>
      <td>INT32</td>
      <td>ND</td>
      <td>2</td>
      <td>x</td>
    </tr>
    <tr>
      <td>outputIdxOffsetOptional</td>
      <td>Optional input</td>
      <td>The offset of the output index, which is added only to the valid slots of sparseIndicesOut; the -1 padding slots remain -1 (do not participate in the offset).</td>
      <td>The number of dimensions must be one less than sparseIndicesOut. When layout_q is BSND, the shape is (B,S1,N2); when layout_q is TND, the shape is (T1,N2).</td>
      <td>INT32</td>
      <td>ND</td>
      <td>2-3</td>
      <td>x</td>
    </tr>
    <tr>
      <td>metadataOptional</td>
      <td>Optional input</td>
      <td>The core partitioning information passed in by the aclnnQuantSparseLightningIndexerMetadata operator. The shape is fixed to (1024,).</td>
      <td>Mandatory and cannot be null. The shape is determined by the metadata operator and is fixed to (1024,).</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>x</td>
    </tr>
    <tr>
      <td>candidateBlockIndices</td>
      <td>Input</td>
      <td>The block-level candidate index output by the first-level operator aclnnQuantLightningIndexerV2 when source is enabled (`candidate_topk_blocks=2048`).</td>
      <td>
          <ul>
                <li>Mandatory. Null tensor not supported.</li>
                <li>The value range is [0, numBlocks) or -1 (invalid slot).</li>
                <li>The last dimension is the number of candidate blocks (currently only 2048 is supported). The number of elements must be equal to B*S1*N2*last dimension (BSND) or T1*N2*last dimension (TND). When layout_q is BSND, the shape is (B,S1,N2,number of candidate blocks); when layout_q is TND, the shape is (T1,N2,number of candidate blocks).</li>
          </ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>3-4</td>
      <td>x</td>
    </tr>
    <tr>
      <td>candidateBlockLengthOptional</td>
      <td>Optional input</td>
      <td>Reserved API.</td>
      <td>-</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>x</td>
    </tr>
    <tr>
      <td>topk</td>
      <td>Attribute</td>
      <td>The number of indices to retain in the topK stage.</td>
      <td>Value range [1, 2048], default value 2048.</td>
      <td>INT32</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode</td>
      <td>Attribute</td>
      <td>Used to identify the quantization mode of the input.</td>
      <td>This operator only supports 2 (INT8 quantization).</td>
      <td>INT32</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maxSeqlenQ</td>
      <td>Optional attribute</td>
      <td>The maximum sequence length of Query.</td>
      <td>The default value -1 indicates any possible length.</td>
      <td>INT32</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutQOptional</td>
      <td>Optional attribute</td>
      <td>Used to identify the data layout format of the input query.</td>
      <td>Supports "BSND" and "TND", default value "BSND".</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutKOptional</td>
      <td>Optional attribute</td>
      <td>Used to identify the data layout format of the input key.</td>
      <td>Only supports "PA_BBND".</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maskMode</td>
      <td>Optional attribute</td>
      <td>Indicates the mask mode.</td>
      <td>Only supports 0 (no mask) or 3 (lower triangle), default value 0.</td>
      <td>INT32</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cmpRatio</td>
      <td>Optional attribute</td>
      <td>Used for sparse computation, indicating the compression multiple of the key.</td>
      <td>Default value 1.</td>
      <td>INT32</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>returnValue</td>
      <td>Optional attribute</td>
      <td>Indicates whether to output sparseValuesOut.</td>
      <td>Only supports 0 (value output not supported), default value 0.</td>
      <td>INT32</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>candidateBlockSize</td>
      <td>Optional attribute</td>
      <td>The candidate block size (the number of positions contained in each block).</td>
      <td>Must be > 0. Currently only 8 is supported, default value 8.</td>
      <td>INT32</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sparseIndicesOut</td>
      <td>Output</td>
      <td>The token index values that participate in the sparse attention computation.</td>
      <td>Null tensor not supported. When layout_q is BSND, the shape is (B,S1,N2,topk); when layout_q is TND, the shape is (T1,N2,topk).</td>
      <td>INT32</td>
      <td>ND</td>
      <td>3-4</td>
      <td>x</td>
    </tr>
    <tr>
      <td>sparseValuesOut</td>
      <td>Output</td>
      <td>The value corresponding to sparseIndicesOut.</td>
      <td>When returnValueOptional is 0, the shape is (0,).</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>x</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device side.</td>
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

- **Return value**

  <table style="undefined;table-layout: fixed; width: 688px"><colgroup>
    <col style="width: 160px">
    <col style="width: 100px">
    <col style="width: 428px">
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
                <td>If the input parameter is a mandatory input, output, or mandatory attribute, and is a null pointer, 161001 is returned.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_INVALID</td>
                <td>161002</td>
                <td>The data type, data format, or value of q, k, w, qDescale, kDescale, cuSeqlensQOptional, cuSeqlensKOptional, sequsedQOptional, sequsedKOptional, cmpResidualKOptional, blockTableOptional, outputIdxOffsetOptional, metadataOptional, candidateBlockIndices, layoutQOptional, layoutKOptional, topk, quantMode, maskMode, cmpRatio, returnValue, candidateBlockSize, sparseIndicesOut, or sparseValuesOut is out of the supported range.</td>
            </tr>
        </tbody>
    </table>

## aclnnQuantSparseLightningIndexer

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
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnQuantSparseLightningIndexerGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The stream that specifies the task to be executed.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  <table style="undefined;table-layout: fixed; width: 688px"><colgroup>
    <col style="width: 160px">
    <col style="width: 100px">
    <col style="width: 428px">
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
                <td>If the input parameter is a mandatory input, output, or mandatory attribute, and is a null pointer, 161001 is returned.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_INVALID</td>
                <td>161002</td>
                <td>The data type, data format, or value of the input parameter is out of the supported range.</td>
            </tr>
        </tbody>
    </table>

## Constraints

- `quantMode` only supports 2; `q` and `k` support INT8, and `qDescale`, `kDescale`, and `w` support FLOAT16.
- The N of `k` only supports 1; the ratio of the N of `q` to the N of `k` only supports 64 or 32 (that is, the N of `q` supports 64 or 32).
- `topk` supports [1, 2048].
- `layout_k` only supports `PA_BBND`, so `blockTableOptional` and `sequsedKOptional` are mandatory, and `cuSeqlensKOptional` cannot be passed in.
- `layout_q` supports `BSND` and `TND`; when it is `TND`, `cuSeqlensQOptional` must be passed in, and `layout_k` must be `PA_BBND`.
- `candidateBlockIndices` is a mandatory input with the data type INT32; the last dimension is the number of candidate blocks (currently only 2048 is supported), and the number of elements must be B*S1*N2*last dimension (BSND) or T1*N2*last dimension (TND); otherwise an error is reported.
- `candidateBlockSize` currently only supports 8.
- `candidateBlockLengthOptional` is a reserved API and only accepts a null tensor with the shape (0,); passing in a non-null tensor reports an error during tiling.
- `metadataOptional` is mandatory and cannot be null. It must be generated by `aclnnQuantSparseLightningIndexerMetadata` and match the query/key shapes of this call.
- `returnValue` of 1 is not supported, and `sparseValuesOut` always has the shape (0,).
- When the passed-in `layoutQOptional` is TND, if `sequsedQOptional` is also passed in, ensure that the query length of each batch passed in by `sequsedQOptional` does not exceed the q sequence length of each batch calculated from `cuSeqlensQOptional`; in this case, the TND Padding function is enabled, and the `sparseIndicesOut` and `sparseValuesOut` of the invalid part of that batch are set to invalid values. In some long-sequence scenarios, if too much invalid data needs to be padded, the aicore execution may time out due to hardware limitations. The amount of data to be padded can be calculated by (seqlen2 - seqlen1) * topk, and it is recommended to keep this amount within 400 million.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

- [test_aclnn_quant_sparse_lightning_indexer.cpp](../examples/test_aclnn_quant_sparse_lightning_indexer.cpp)
