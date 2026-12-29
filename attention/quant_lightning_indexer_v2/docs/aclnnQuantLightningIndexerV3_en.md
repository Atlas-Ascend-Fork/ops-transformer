# aclnnQuantLightningIndexerV3

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:08:30.768Z pushedAt=2026-11-25T07:56:01.903Z nl=2 -->

## Applicable Products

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

- Operator function: `aclnnQuantLightningIndexerV3` is the two-level TopK candidate source mode extension API of [aclnnQuantLightningIndexerV2](aclnnQuantLightningIndexerV2_en.md). In addition to the position-level TopK results, it adds two attributes, candidateTopkBlocks and candidateBlockSize, and two outputs, candidateBlockIndicesOut and candidateBlockLengthOut, to provide candidate logical blocks and the number of valid candidates per row to quant_sparse_lightning_indexer.

- Two-level TopK candidate source mode:

  When candidateTopkBlocks is 2048 and candidateBlockSize is 8, candidate selection is enabled. The operator partitions the relevance scores in the compressed K position space into blocks by candidateBlockSize, uses the maximum score of the visible tokens within a block as the block score, and selects candidate blocks. This process shares the relevance scores with the position-level TopK and does not change the computation definition of sparseIndicesOut and sparseValuesOut.

  candidateBlockIndicesOut stores the logical block numbers within the batch. Block j corresponds to the compressed Key position range [j × candidateBlockSize, (j + 1) × candidateBlockSize). Valid block numbers are written to the prefix of each row, and the remaining slots are filled with -1. candidateBlockLengthOut stores the actual number of valid candidates per row, and subsequent computation uses only the corresponding valid prefix.

- Formula:

  $$
  out = \text{Top-}k\left\{[1]_{1\times g}@\left[(W@[1]_{1\times S_{k}})\odot\text{ReLU}\left(\left(Scale_Q@Scale_K^T\right)\odot\left(Q_{index}^{Quant}@{\left(K_{index}^{Quant}\right)}^T\right)\right)\right]\right\}
  $$

- The main computation process is as follows:

  1. Multiply the input parameter `q` ($Q_{index}^{Quant}\in\R^{g\times d}$) of a token by the given context `k` ($K_{index}^{Quant}\in\R^{S_{k}\times d}$) to obtain the relevance.
  2. The relevance results are multiplied by the dequantization coefficients `qDescale` ($Scale_Q$) and `kDescale` ($Scale_K^T$) corresponding to `q` and `k`. After the invalid negative relevance signals are filtered out through the activation function $ReLU$, the relevance score vector between the current token and all preceding tokens is obtained.
  3. After multiplying it by the weight coefficient `w` ($W$), sum along the g direction, select the top $Top-k$ positions by score, and obtain the position indices and the optional corresponding scores as the input of Attention.

- DCP (Decode Context Parallel) mode:

  `cpWorld`, `cpRank`, and `cpKvCacheInterleaveSize` are combined into `dcpParams` in the fixed order `[cpWorld, cpRank, cpKvCacheInterleaveSize]`. It is enabled when `cpWorld > 1`. Each rank holds only 1/cpWorld of the global KV, and ranks rotate every `cpKvCacheInterleaveSize` tokens. `cpRank` is the current rank number (satisfying 0 <= cpRank < cpWorld). `causalSeqlensKvGlobalOptional` provides the global exclusive causal upper bound C of each request (the global position of the last query of this request + 1), with shape (B,). The operator computes the local KV prefix visible to each row using the following closed form:

  $$
  visible = \min\left(L,\ \left\lfloor \frac{u}{P \times S} \right\rfloor S + \mathrm{clamp}\left(u \bmod (P \times S) - rS,\ 0,\ S\right)\right)
  $$

  Here `u = C - Q_len + i + 1` (Q_len is the number of queries in this request, and i is the row number within the request). P/r/S correspond to cpWorld/cpRank/cpKvCacheInterleaveSize respectively, and L is the local valid key length. In the DCP scenario, `maskMode` is 3 (rightDownCausal mode). DCP and candidate are mutually exclusive: when DCP is enabled, candidateTopkBlocks and candidateBlockSize must both be -1, and the two candidate outputs are passed as nullptr or empty tensors. In the DCP scenario, returnValue must be 1, and sparseValuesOut is BF16 for cross-rank merging. Invalid slots have indices=-1 and values=-inf.

- Relationship with V2: When candidateTopkBlocks and candidateBlockSize are both -1, candidate selection is disabled. Within the supported specification range of this API, the position-level computation is consistent with V2, and the two candidate outputs are both empty tensors with shape (0,). nullptr can also be passed in, and the API creates empty tensors internally. After candidate selection is disabled, metadata must still be generated by the matching aclnnQuantLightningIndexerV3Metadata. When candidate outputs are not needed, the V2 API can be used directly. DCP parameters are provided only in V3: the V2 API has no causalSeqlensKvGlobalOptional and dcpParams, so the DCP scenario must use V3 (with candidate disabled).

## Function Prototype

The operator execution API is a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnQuantLightningIndexerV3GetWorkspaceSize" API to obtain the workspace size required for computation and the executor that includes the operator computation flow, and then call the "aclnnQuantLightningIndexerV3" API to execute the computation.

```Cpp
aclnnStatus aclnnQuantLightningIndexerV3GetWorkspaceSize(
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
    const aclTensor *causalSeqlensKvGlobalOptional,
    int64_t          topk,
    int64_t          quantMode,
    int64_t          maxSeqlenQ,
    char            *layoutQOptional,
    char            *layoutKOptional,
    int64_t          maskMode,
    int64_t          cmpRatio,
    int64_t          returnValue,
    int64_t          candidateTopkBlocks,
    int64_t          candidateBlockSize,
    const aclIntArray *dcpParams,
    const aclTensor *sparseIndicesOut,
    const aclTensor *sparseValuesOut,
    const aclTensor *candidateBlockIndicesOut,
    const aclTensor *candidateBlockLengthOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnQuantLightningIndexerV3(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnQuantLightningIndexerV3GetWorkspaceSize

- **Parameters:**
  > [!NOTE]
  >
  > - The dimension meanings of the q, k, and w parameters are as follows: B (Batch Size) indicates the batch size of input samples, S (Sequence Length) indicates the sequence length of input samples, H (Head Size) indicates the size of the hidden layer, N (Head Num) indicates the number of heads, and D (Head Dim) indicates the minimum unit size of the hidden layer, where D = H/N. T indicates the cumulative sum of the sequence lengths of all batch input samples.
  > - S1 indicates S in the q shape, S2 indicates S in the k shape, T1 indicates T in the q shape, T2 indicates T in the k shape, N1 indicates N in the q shape, and N2 indicates N in the k shape.
  > - maxBlockNumPerSeq indicates the number of blocks corresponding to the maximum sequsedKOptional in each batch, and S2_MAX indicates the maximum value in sequsedKOptional.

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
      <td>The tensor must be nonempty. N1 supports 32 and 64.</td>
      <td>INT8</td>
      <td>ND</td>
      <td>
          <ul>
                <li>When layoutQOptional is BSND, the shape is (B, S1, N1, D).</li>
                <li>When layoutQOptional is TND, the shape is (T1, N1, D).</li>
          </ul>
      </td>
      <td>x</td>
    </tr>
    <tr>
      <td>k</td>
      <td>Input</td>
      <td>The quantized Key in the formula.</td>
      <td>
          <ul>
                <li>The tensor must be nonempty.</li>
                <li>block_num is the total number of blocks in PageAttention, and block_size is the number of tokens in one block.</li>
          </ul>
      </td>
      <td>INT8</td>
      <td>ND</td>
      <td>
          <ul>
                <li>When layoutKOptional is PA_BBND, the shape is (block_num, block_size, N2, D), and N2 supports only 1.</li>
          </ul>
      </td>
      <td>Supports axis 0 non-contiguous.</td>
    </tr>
    <tr>
      <td>w</td>
      <td>Input</td>
      <td>The weight coefficient W in the formula.</td>
      <td>The tensor must be nonempty.</td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>
          <ul>
                <li>When layoutQOptional is BSND, the shape is (B, S1, N1).</li>
                <li>When layoutQOptional is TND, the shape is (T1, N1).</li>
          </ul>
      </td>
      <td>x</td>
    </tr>
    <tr>
      <td>qDescale</td>
      <td>Input</td>
      <td>The dequantization coefficient of Query in the formula.</td>
      <td>The tensor must be nonempty.</td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>The shape remains consistent with w.</td>
      <td>x</td>
    </tr>
    <tr>
      <td>kDescale</td>
      <td>Input</td>
      <td>The dequantization coefficient of Key in the formula.</td>
      <td>The tensor must be nonempty.</td>
      <td>FLOAT16</td>
      <td>ND</td>
      <td>When layoutKOptional is PA_BBND, the shape is (block_num, block_size, N2).</td>
      <td>Supports axis 0 non-contiguous.</td>
    </tr>
    <tr>
      <td>cuSeqlensQOptional</td>
      <td>Input</td>
      <td>The number of valid tokens of Query in each batch (the cu_seqlens format is used in the TND use case).</td>
      <td>
          <ul>
                <li>When layoutQOptional is TND, this input parameter must be passed in, the number of elements in this input parameter is B+1, and the value of each element in this input parameter indicates the total number of tokens of the current batch and all previous batches, that is, the prefix sum.</li>
                <li>When layoutQOptional is BSND, pass nullptr.</li>
          </ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B+1,)</td>
      <td>x</td>
    </tr>
    <tr>
      <td>cuSeqlensKOptional</td>
      <td>Input</td>
      <td>Number of valid tokens of Key in each batch (cu_seqlens format used in the TND scenario).</td>
      <td>When layoutKOptional is PA_BBND, pass nullptr.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B+1,)</td>
      <td>x</td>
    </tr>
    <tr>
      <td>sequsedQOptional</td>
      <td>Input</td>
      <td>Number of valid tokens of Query in each batch.</td>
      <td>The number of valid tokens of each batch in this input parameter does not exceed the size of dimension S in q and is not less than 0.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B,)</td>
      <td>x</td>
    </tr>
    <tr>
      <td>sequsedKOptional</td>
      <td>Input</td>
      <td>Number of valid tokens of Key in each batch.</td>
      <td>
          <ul>
                <li>The number of valid tokens of each batch in this input parameter does not exceed the size of dimension S in k and is not less than 0.</li>
                <li>This input parameter must be passed in when layoutKOptional is PA_BBND.</li>
          </ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B,)</td>
      <td>x</td>
    </tr>
    <tr>
      <td>cmpResidualKOptional</td>
      <td>Input</td>
      <td>Residual length of Key in the compression scenario.</td>
      <td>Must be passed in when maskMode is 3 and cmpRatio is not 1. It must satisfy 0 <= cmpResidualKOptional[i] < cmpRatio.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B,)</td>
      <td>x</td>
    </tr>
    <tr>
      <td>blockTableOptional</td>
      <td>Input</td>
      <td>Indicates the block mapping table used for KV storage in PageAttention.</td>
      <td>
          <ul>
                <li>The tensor must be nonempty.</li>
                <li>In the PageAttention scenario, blockTableOptional must be two-dimensional. The length of the first dimension must be equal to B, and the length of the second dimension must not be less than maxBlockNumPerSeq.</li>
          </ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B, S2_MAX/block_size)</td>
      <td>x</td>
    </tr>
    <tr>
      <td>outputIdxOffsetOptional</td>
      <td>Input</td>
      <td>Offset of the output index.</td>
      <td>Pass nullptr.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>Shape is (B,S1,N2) when layoutQOptional is BSND, and (T1,N2) when layoutQOptional is TND.</td>
      <td>x</td>
    </tr>
    <tr>
      <td>metadataOptional</td>
      <td>Input</td>
      <td>Core partition information passed in by the aclnnQuantLightningIndexerV3Metadata API.</td>
      <td>
          <ul>
                <li>Includes the number of cores used, the block size, and the start position of the data processed by each core.</li>
                <li>Pass a nonempty tensor.</li>
          </ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>(1024,)</td>
      <td>x</td>
    </tr>
    <tr>
      <td>causalSeqlensKvGlobalOptional</td>
      <td>Input</td>
      <td>Global exclusive causal upper bound C of each request in the DCP use case (the global position of the last query of this request + 1).</td>
      <td>
          <ul>
                <li>Pass a nonempty tensor when cpWorld > 1 and nullptr when cpWorld is 1.</li>
                <li>The value must include the token of the current Q segment (that is, write KV first and then pass C). Otherwise, the last row cannot see itself.</li>
                <li>Only INT32 is supported.</li>
          </ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>(B,)</td>
      <td>x</td>
    </tr>
    <tr>
      <td>topk</td>
      <td>Input</td>
      <td>Number of Key token indexes to be retained in the topK phase.</td>
      <td>Supports [1, 2048].</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode</td>
      <td>Input</td>
      <td>Quantization mode.</td>
      <td>Only 2 (Per-Token-Head quantization) is supported.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maxSeqlenQ</td>
      <td>Input</td>
      <td>Maximum sequence length of Query.</td>
      <td>The value range is ≥ -1. When explicitly given, it must not be less than the actual valid length.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutQOptional</td>
      <td>Input</td>
      <td>Data layout format used to identify the input Query.</td>
      <td>
          <ul>
                <li>Supports BSND and TND.</li>
          </ul>
      </td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutKOptional</td>
      <td>Input</td>
      <td>Data layout format used to identify the input Key.</td>
      <td>
          <ul>
                <li>Only PA_BBND is supported.</li>
          </ul>
      </td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maskMode</td>
      <td>Input</td>
      <td>Indicates the sparse mode.</td>
      <td>
          <ul>
                <li>0 indicates the defaultMask mode.</li>
                <li>3 indicates the mask of the rightDownCausal mode, corresponding to the lower-triangular scenario partitioned by the right vertex.</li>
          </ul>
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cmpRatio</td>
      <td>Input</td>
      <td>Compression multiple of k.</td>
      <td>
          <ul>
                <li>Only supports powers of 2 in the range [1, 128], that is, 1/2/4/8/16/32/64/128.</li>
          </ul>
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>returnValue</td>
      <td>Input</td>
      <td>Indicates whether to output sparseValuesOut.</td>
      <td>
          <ul>
                <li>1 indicates output, and 0 indicates no output.</li><li>In non-DCP scenarios, only 0 is supported. In DCP scenarios (cpWorld>1), it must be 1.</li>
          </ul>
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>candidateTopkBlocks</td>
      <td>Input</td>
      <td>Number of candidate blocks in the two-level TopK candidate source mode, that is, the number of candidate blocks to be retained by block-level Top-k.</td>
      <td><ul><li>-1 indicates that the candidate mode is disabled.</li><li>When enabled, only 2048 is supported.</li><li>When cpWorld>1 (DCP), it must be -1.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>candidateBlockSize</td>
      <td>Input</td>
      <td>Candidate block size, that is, the number of positions included in each candidate block in the K space after compression.</td>
      <td><ul><li>When candidateTopkBlocks is -1, it must be -1.</li><li>When candidateTopkBlocks is 2048, it must be 8.</li><li>When cpWorld>1 (DCP), it must be -1.</li><li>It must remain consistent with the configuration of the downstream consumer operator quant_sparse_lightning_indexer.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dcpParams</td>
      <td>Input</td>
      <td>DCP parameter list in fixed order [cpWorld, cpRank, cpKvCacheInterleaveSize]:
          <ul>
                <li>cpWorld: CP group size, that is, the number of partitions into which the global KV is split. DCP is enabled when it is greater than 1.</li>
                <li>cpRank: number of the current rank within the CP group. It must satisfy 0 &lt;= cpRank &lt; cpWorld.</li>
                <li>cpKvCacheInterleaveSize: interleaving granularity of the KV cache. The rank rotates once every S tokens. It must be greater than or equal to 1.</li>
          </ul>
      </td>
      <td><ul><li>Passing nullptr indicates non-DCP (equivalent to {1, 0, 1}).</li><li>When non-null, the length must be 3. cpWorld>1 enables DCP, with 0 <= cpRank < cpWorld and cpKvCacheInterleaveSize >= 1.</li></ul></td>
      <td>INT64 (list)</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sparseIndicesOut</td>
      <td>Output</td>
      <td>Indices output in the formula.</td>
      <td>The tensor must be nonempty.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>
          <ul>
                <li>When layoutQOptional is "BSND", the output shape is [B, S1, N2, topk].</li>
                <li>When layoutQOptional is "TND", the output shape is [T1, N2, topk].</li>
          </ul>
      </td>
      <td>x</td>
    </tr>
    <tr>
      <td>sparseValuesOut</td>
      <td>Output</td>
      <td>The value corresponding to the Indices output in the formula.</td>
      <td><ul><li>Non-DCP: when returnValue=0, the output shape is an empty tensor of (0,).</li><li>DCP: when returnValue=1, the shape is consistent with sparseIndicesOut.</li></ul></td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>When returnValue=1, consistent with sparseIndicesOut; when returnValue=0, (0,).</td>
      <td>x</td>
    </tr>
    <tr>
      <td>candidateBlockIndicesOut</td>
      <td>Output</td>
      <td>Candidate block index output of the two-level TopK candidate source mode.</td>
      <td><ul><li>When candidateTopkBlocks is enabled, the actual tensor must be passed in.</li><li>When disabled, nullptr can be passed (the API internally uses an empty tensor as a placeholder).</li><li>The block number is the relative block number within the batch (compressed K space). Block numbers within the valid prefix are not repeated, and invalid slots are filled with -1.</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td><ul><li>When enabled and layoutQOptional is "BSND", the output shape is [B, S1, N2, candidateTopkBlocks].</li><li>When enabled and layoutQOptional is "TND", the output shape is [T1, N2, candidateTopkBlocks].</li><li>When disabled, the output shape is (0,).</li></ul></td>
      <td>x</td>
    </tr>
    <tr>
      <td>candidateBlockLengthOut</td>
      <td>Output</td>
      <td>Actual valid candidate blocks per row.</td>
      <td><ul><li>When candidateTopkBlocks is enabled, the actual tensor must be passed in, and the value range is [0, candidateTopkBlocks].</li><li>When disabled, nullptr can be passed (the API internally uses an empty tensor as a placeholder).</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td><ul><li>When enabled and layoutQOptional is "BSND", the output shape is [B, S1, N2].</li><li>When enabled and layoutQOptional is "TND", the output shape is [T1, N2].</li><li>When disabled, the output shape is (0,).</li></ul></td>
      <td>x</td>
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
      <td>Returns the operator executor containing the computation workflow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

    <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
    <col style="width: 319px">
    <col style="width: 144px">
    <col style="width: 671px">
    </colgroup>
        <thead>
            <th>Error Code</th>
            <th>Value</th>
            <th>Description</th>
        </thead>
        <tbody>
            <tr>
                <td>ACLNN_ERR_PARAM_NULLPTR</td>
                <td>161001</td>
                <td>If the input parameter is a required input, output, or required attribute and is a null pointer, 161001 is returned.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_INVALID</td>
                <td>161002</td>
                <td>The data type, data format, shape, or attribute value of q, k, w, qDescale, kDescale, cuSeqlensQOptional, cuSeqlensKOptional, sequsedQOptional, sequsedKOptional, cmpResidualKOptional, blockTableOptional, metadataOptional, causalSeqlensKvGlobalOptional, layoutQOptional, layoutKOptional, topk, quantMode, maskMode, cmpRatio, returnValue, candidateTopkBlocks, candidateBlockSize, dcpParams, sparseIndicesOut, sparseValuesOut, candidateBlockIndicesOut, or candidateBlockLengthOut is not within the supported range.</td>
            </tr>
        </tbody>
    </table>

## aclnnQuantLightningIndexerV3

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
      <td>Workspace memory address requested by the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size requested by the Device side, obtained through the first-phase API aclnnQuantLightningIndexerV3GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Operator executor, which includes the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream on which the task is executed.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- headdim supports 128.
- block_size must be a multiple of 16, with a maximum supported value of 1024.
- When the passed-in parameter layoutQOptional is TND, cuSeqlensQOptional must be passed in. If sequsedQOptional is also passed in, ensure that the q length of each batch passed in through sequsedQOptional does not exceed the q sequence length of each batch computed from cuSeqlensQOptional. When the q sequence length seqlen1 of a certain batch passed in through sequsedQOptional is less than the q length seqlen2 computed from cuSeqlensQOptional, the TND Padding function is enabled, and sparseIndicesOut and sparseValuesOut of the q output for the difference between seqlen2 and seqlen1 of that batch are all set to invalid values. In some long sequence use cases, if too much invalid data needs to be padded, aicore execution may time out due to hardware limitations. The amount of data to be padded can be computed as (seqlen2 - seqlen1) * topk. It is recommended to keep this data amount within 400 million.
- Deterministic computation description: aclnnQuantLightningIndexerV3 defaults to a deterministic implementation.
<!-- npu="A3" id8 -->
- <term>Atlas A3 products</term>: Batch consistency is enabled by default.
<!-- end id8 -->

- DCP: enabled when cpWorld>1. cpRank range [0, cpWorld), cpKvCacheInterleaveSize>=1. causalSeqlensKvGlobalOptional must be passed (INT32, shape (B,)). returnValue must be 1. candidateTopkBlocks/candidateBlockSize must be (-1, -1). outputIdxOffsetOptional must be nullptr.
- DCP and candidate are mutually exclusive. When cpWorld<=1, causalSeqlensKvGlobalOptional=nullptr, cpRank=0, and cpKvCacheInterleaveSize=1 must be passed.
- In the DCP scenario, metadata must be generated by the matching aclnnQuantLightningIndexerV3Metadata, and its dcpParams/causalSeqlensKvGlobalOptional must be completely consistent with this API. aclnnQuantLightningIndexerV3Metadata adds the causalSeqlensKvGlobalOptional input and the dcpParams parameter.
- candidateTopkBlocks and candidateBlockSize support only (-1, -1) or (2048, 8), and must remain consistent with the configuration of the matching aclnnQuantLightningIndexerV3Metadata API.
- When candidate is enabled, g = N1/N2 supports [1, 64] (g=32 uses the block-level candidate slow path of 4-row basic blocks). When candidate is disabled, g supports [1, 64].
- metadataOptional must be generated by the matching aclnnQuantLightningIndexerV3Metadata API. The sequence information, head configuration, topk, quantMode, layout, maskMode, cmpRatio, and candidate parameters must be consistent with this API.
- candidateBlockLengthOut is the number of actual valid candidate blocks per row. The consumer side uses only the valid prefix corresponding to each row of candidateBlockIndicesOut.

- All input and output tensors must be on the same NPU device.

## Examples

For build and run instructions, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

<!-- npu="A3,910b" id30 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>

  ```cpp
  #include <algorithm>
  #include <cstdint>
  #include <cstdio>
  #include <numeric>
  #include <vector>
  #include "acl/acl.h"
  #include "aclnnop/aclnn_quant_lightning_indexer_v3_metadata.h"
  #include "aclnnop/aclnn_quant_lightning_indexer_v3.h"

  #define CHECK_RET(expr)                                      \
      do {                                                     \
          int ret = (expr);                                     \
          if (ret != ACL_SUCCESS) {                            \
              std::printf("%s failed: %d\n", #expr, ret);        \
              return ret;                                      \
          }                                                    \
      } while (0)

  void CheckCleanup(int cleanupRet, const char* operation, int& ret)
  {
      if (cleanupRet != ACL_SUCCESS) {
          std::printf("%s failed: %d\n", operation, cleanupRet);
          if (ret == ACL_SUCCESS) {
              ret = cleanupRet;
          }
      }
  }

  struct Resources {
      aclrtStream stream;
      int& cleanupRet;
      std::vector<aclTensor *> tensors;
      std::vector<void *> allocations;

      Resources(aclrtStream inputStream, int& cleanupStatus)
          : stream(inputStream),
            cleanupRet(cleanupStatus)
      {}
      ~Resources()
      {
          // On abnormal return, first wait for the submitted tasks, then release the tensor descriptions and Device memory.
          CheckCleanup(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream", cleanupRet);
          for (auto tensor : tensors) {
              CheckCleanup(aclDestroyTensor(tensor), "aclDestroyTensor", cleanupRet);
          }
          for (auto address : allocations) {
              CheckCleanup(aclrtFree(address), "aclrtFree", cleanupRet);
          }
      }

      int Allocate(uint64_t bytes, void **address)
      {
          CHECK_RET(aclrtMalloc(address, std::max<uint64_t>(bytes, 1), ACL_MEM_MALLOC_HUGE_FIRST));
          allocations.push_back(*address);
          return ACL_SUCCESS;
      }

      template <typename T>
      int CreateTensor(const std::vector<T> &host, const std::vector<int64_t> &shape,
                       aclDataType dtype, aclTensor **tensor, void **address)
      {
          uint64_t bytes = host.size() * sizeof(T);
          CHECK_RET(Allocate(bytes, address));
          if (bytes != 0) {
              CHECK_RET(aclrtMemcpy(*address, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
          }
          std::vector<int64_t> strides(shape.size(), 1);
          for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
              strides[i] = shape[i + 1] * strides[i + 1];
          }
          *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                                   ACL_FORMAT_ND, shape.data(), shape.size(), *address);
          if (*tensor == nullptr) {
              std::printf("aclCreateTensor failed\n");
              return 1;
          }
          tensors.push_back(*tensor);
          return ACL_SUCCESS;
      }
  };

  int RunExample(aclrtStream stream, int& cleanupRet)
  {
      Resources resources(stream, cleanupRet);
      constexpr int64_t batch = 2;
      constexpr int64_t queryHeads = 32;
      constexpr int64_t keyHeads = 1;
      constexpr int64_t headDim = 128;
      constexpr int64_t keyLength = 2048;
      constexpr int64_t topk = 2048;
      constexpr int64_t candidateCapacity = 2048;
      constexpr int64_t candidateBlockSize = 8;
      char layoutQ[] = "TND";
      char layoutK[] = "PA_BBND";

      aclTensor *cuQ = nullptr;
      aclTensor *usedK = nullptr;
      aclTensor *metadata = nullptr;
      void *cuQAddress = nullptr;
      void *usedKAddress = nullptr;
      void *metadataAddress = nullptr;
      CHECK_RET(resources.CreateTensor<int32_t>({0, 1, 2}, {batch + 1}, ACL_INT32, &cuQ, &cuQAddress));
      CHECK_RET(resources.CreateTensor<int32_t>({keyLength, keyLength}, {batch}, ACL_INT32,
                                              &usedK, &usedKAddress));
      CHECK_RET(resources.CreateTensor<int32_t>(std::vector<int32_t>(1024), {1024}, ACL_INT32,
                                              &metadata, &metadataAddress));

      // First generate metadata. Subsequent computation uses exactly the same sequence information and attributes.
      uint64_t metadataWorkspaceSize = 0;
      aclOpExecutor *metadataExecutor = nullptr;
      CHECK_RET(aclnnQuantLightningIndexerV3MetadataGetWorkspaceSize(
          cuQ, nullptr, nullptr, usedK, nullptr, nullptr, queryHeads, keyHeads, headDim,
          topk, 2, batch, 1, keyLength, layoutQ, layoutK, 0, 1,
          candidateCapacity, candidateBlockSize, nullptr, metadata, &metadataWorkspaceSize, &metadataExecutor));
      void *metadataWorkspace = nullptr;
      if (metadataWorkspaceSize != 0) {
          CHECK_RET(resources.Allocate(metadataWorkspaceSize, &metadataWorkspace));
      }
      CHECK_RET(aclnnQuantLightningIndexerV3Metadata(
          metadataWorkspace, metadataWorkspaceSize, metadataExecutor, stream));

      constexpr int64_t pageSize = 128;
      constexpr int64_t pagesPerBatch = keyLength / pageSize;
      constexpr int64_t pages = batch * pagesPerBatch;
      aclTensor *q = nullptr;
      aclTensor *k = nullptr;
      aclTensor *w = nullptr;
      aclTensor *qScale = nullptr;
      aclTensor *kScale = nullptr;
      aclTensor *blockTable = nullptr;
      aclTensor *sparseIndices = nullptr;
      aclTensor *sparseValues = nullptr;
      aclTensor *candidateIndices = nullptr;
      aclTensor *candidateLength = nullptr;
      void *address = nullptr;
      void *indicesAddress = nullptr;
      void *lengthAddress = nullptr;

      // This example uses INT8 Q/K and FP16 weights and dequantization coefficients. 0x3c00 is the FP16 value 1.
      CHECK_RET(resources.CreateTensor<int8_t>(std::vector<int8_t>(batch * queryHeads * headDim, 1),
          {batch, queryHeads, headDim}, ACL_INT8, &q, &address));
      CHECK_RET(resources.CreateTensor<int8_t>(std::vector<int8_t>(pages * pageSize * keyHeads * headDim, 1),
          {pages, pageSize, keyHeads, headDim}, ACL_INT8, &k, &address));
      CHECK_RET(resources.CreateTensor<uint16_t>(std::vector<uint16_t>(batch * queryHeads, 0x3c00),
          {batch, queryHeads}, ACL_FLOAT16, &w, &address));
      CHECK_RET(resources.CreateTensor<uint16_t>(std::vector<uint16_t>(batch * queryHeads, 0x3c00),
          {batch, queryHeads}, ACL_FLOAT16, &qScale, &address));
      CHECK_RET(resources.CreateTensor<uint16_t>(std::vector<uint16_t>(pages * pageSize * keyHeads, 0x3c00),
          {pages, pageSize, keyHeads}, ACL_FLOAT16, &kScale, &address));
      std::vector<int32_t> pageIds(pages);
      std::iota(pageIds.begin(), pageIds.end(), 0);
      CHECK_RET(resources.CreateTensor<int32_t>(pageIds, {batch, pagesPerBatch}, ACL_INT32,
          &blockTable, &address));

      // returnValue=0, and the sparse value output has shape (0,). The candidate capacity is not equal to the number of actual valid candidates.
      CHECK_RET(resources.CreateTensor<int32_t>(std::vector<int32_t>(batch * topk),
          {batch, keyHeads, topk}, ACL_INT32, &sparseIndices, &indicesAddress));
      CHECK_RET(resources.CreateTensor<uint16_t>({}, {0}, ACL_BF16, &sparseValues, &address));
      CHECK_RET(resources.CreateTensor<int32_t>(std::vector<int32_t>(batch * candidateCapacity),
          {batch, keyHeads, candidateCapacity}, ACL_INT32, &candidateIndices, &address));
      CHECK_RET(resources.CreateTensor<int32_t>(std::vector<int32_t>(batch),
          {batch, keyHeads}, ACL_INT32, &candidateLength, &lengthAddress));

      uint64_t workspaceSize = 0;
      aclOpExecutor *executor = nullptr;
      CHECK_RET(aclnnQuantLightningIndexerV3GetWorkspaceSize(
          q, k, w, qScale, kScale, cuQ, nullptr, nullptr, usedK, nullptr, blockTable,
          nullptr, metadata, nullptr, topk, 2, 1, layoutQ, layoutK, 0, 1, 0,
          candidateCapacity, candidateBlockSize, nullptr, sparseIndices, sparseValues,
          candidateIndices, candidateLength, &workspaceSize, &executor));
      void *workspace = nullptr;
      if (workspaceSize != 0) {
          CHECK_RET(resources.Allocate(workspaceSize, &workspace));
      }
      // Execute in the same Stream as metadata to guarantee that core partition information is first generated and then consumed.
      CHECK_RET(aclnnQuantLightningIndexerV3(workspace, workspaceSize, executor, stream));
      CHECK_RET(aclrtSynchronizeStream(stream));
      std::vector<int32_t> hostLengths(batch);
      CHECK_RET(aclrtMemcpy(hostLengths.data(), batch * sizeof(int32_t), lengthAddress,
                           batch * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST));
      for (int64_t i = 0; i < batch; ++i) {
          std::printf("row %ld candidate_block_length: %d\n", static_cast<long>(i), hostLengths[i]);
      }
      return ACL_SUCCESS;
  }

  int main()
  {
      constexpr int32_t deviceId = 0;
      int ret = aclInit(nullptr);
      if (ret != ACL_SUCCESS) {
          return ret;
      }
      ret = aclrtSetDevice(deviceId);
      if (ret != ACL_SUCCESS) {
          CheckCleanup(aclFinalize(), "aclFinalize", ret);
          return ret;
      }
      int cleanupRet = ACL_SUCCESS;
      aclrtStream stream = nullptr;
      ret = aclrtCreateStream(&stream);
      if (ret == ACL_SUCCESS) {
          ret = RunExample(stream, cleanupRet);
          CheckCleanup(aclrtDestroyStream(stream), "aclrtDestroyStream", cleanupRet);
      }
      CheckCleanup(aclrtResetDevice(deviceId), "aclrtResetDevice", cleanupRet);
      CheckCleanup(aclFinalize(), "aclFinalize", cleanupRet);
      return ret != ACL_SUCCESS ? ret : cleanupRet;
  }
  ```
<!-- end id30 -->
