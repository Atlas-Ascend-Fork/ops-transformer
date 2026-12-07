# aclnnMixedQuantSparseFlashMla

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T11:25:31.569Z -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported (CSA)
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported (CSA)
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

- Description:

  The `aclnnMixedQuantSparseFlashMla` operator performs MLA (Multi-head Latent Attention) attention computation in quantization and sparsity use cases. This API supports the following three computation modes:
  - **SWA (Sliding Window Attention)**: Pass in only `oriKvOptional` to perform sliding window attention on the original KV.
  - **CSA (Compressed Sparse Attention)**: Pass in `oriKvOptional`, `cmpKvOptional`, and `cmpSparseIndicesOptional` simultaneously to perform attention on the original KV window and the compressed KV selected by topK.
  - **HCA (Heavily Compressed Attention)**: Pass in `oriKvOptional` and `cmpKvOptional` to perform attention on both the original KV window and the contiguous compressed KV segments.

  <!-- npu="A3,910b" id10 -->
  <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: TurboQuant TQ4 is supported. It is enabled through the original quantization mode parameter `quantMode=3` and only supports the CSA path. The DeepSeek V4 framework currently enables this capability only for C4 compressed KV.

  <term>Atlas A2 products</term> and <term>Atlas A3 products</term> newly support the INT8 CSA scenario. For details, see [INT8 CSA Usage](#int8-csa-usage). The original FP8 record description for `quantMode=1/2` applies to <term>Ascend 950PR&950DT products</term>. The type combination and storage protocol of the new INT8 scenario are subject to that section.
  <!-- end id10 -->

  <!-- npu="950" id11 -->
  <term>Ascend 950PR&950DT products</term>: use the `quantMode=1` and `quantMode=2` quantization modes.
  <!-- end id11 -->

  <!-- npu="A3,910b" id12 -->
  For the KV data type, storage layout, and codebook convention of TurboQuant TQ4, see the quantMode parameter description. Compared with 1 KB of 512-dimensional BFLOAT16, the payload of a single quantized token is reduced by about 74.8% (about 3.97x compression). The benefit of the entire KV cache still needs to account for the unquantized part, physical page stride, and alignment overhead, and cannot be estimated directly at this ratio.
  <!-- end id12 -->

  `aclnnMixedQuantSparseFlashMlaMetadata` is the core split information of `aclnnMixedQuantSparseFlashMla` and is generated before the main operator is executed. In the current version, this metadata must be passed in for the main operator. The typical call procedure is as follows:

  **This API is not recommended for standalone use. Use it together with the aclnnMixedQuantSparseFlashMlaMetadata API to form a complete workflow.**

  1. Prepare the corresponding input based on the use case.
  2. Call `aclnnMixedQuantSparseFlashMlaMetadata` to generate `metadata` as an input parameter of `aclnnMixedQuantSparseFlashMla`.
  3. Call `aclnnMixedQuantSparseFlashMla` to generate the computation result.

- Formula:

  $$
  O = \text{softmax}(Q \cdot \tilde{K}^T \cdot \text{softmax\_scale}) \cdot \tilde{V}
  $$

  where $\tilde{K} = \tilde{V}$ (shared KV), $\tilde{K}$ is concatenated from the original KV within the sliding window and the compressed KV within the causal boundary, and the specific range of KV participating in the calculation is determined by the template mode and mask parameter:

  - Sliding window part (oriKv): For the $i_{S1}$-th Query token, its causal diagonal position is $\text{oriThreshold} = S2_{act} - S1_{act} + i_{S1} + 1$, and the window range is $[\max(\text{oriThreshold} - \text{oriWinLeft} - 1, 0), \text{oriThreshold} + \text{oriWinRight})$.

  - Compressed KV part (cmpKv): The causal boundary threshold is $\text{cmpThreshold} = \lfloor \frac{\text{oriThreshold}}{\text{cmpRatio}} \rfloor$. In HCA use cases, the contiguous compressed KV within $[0, \text{cmpThreshold})$ is used; in CSA use cases, the compressed KV is collected on demand using TopK indices, and only the blocks where $\text{beginIdx} < \text{cmpThreshold}$ are retained.

  The newly added INT8 CSA on Atlas A2/A3 reuses the existing 512-block computation flow in the S2 direction: the Vector dequantizes the INT8 records of the two KV inputs into floating-point blocks of the same type as Q and hands them to the Cube to complete the QK and PV matrix multiplications. Softmax and output updates follow the Online Softmax mathematical relations described below.

  The attention computation uses Online Softmax (Flash Attention V2). The S2 dimension is processed in a loop with a tile size of 512, and sinks is used as the initial maximum value of the softmax for each row:

  $$
  \text{rowMax}^{(0)} = \text{sinks}[g], \quad \text{rowSum}^{(0)} = 1.0, \quad O^{(0)} = 0
  $$

  $$
  S^{(t)} = Q \cdot K_{tile}^{(t)T} \cdot \text{softmaxScale}
  $$

  $$
  \text{rowMax}^{(t+1)} = \max(\text{rowMax}^{(t)}, \max(S^{(t)}, \text{dim}=-1))
  $$

  $$
  \text{rowSum}^{(t+1)} = \exp(\text{rowMax}^{(t)} - \text{rowMax}^{(t+1)}) \cdot \text{rowSum}^{(t)} + \sum \exp(S^{(t)} - \text{rowMax}^{(t+1)})
  $$

  $$
  O^{(t+1)} = \exp(\text{rowMax}^{(t)} - \text{rowMax}^{(t+1)}) \cdot O^{(t)} + \exp(S^{(t)} - \text{rowMax}^{(t+1)}) \cdot V_{tile}^{(t)}
  $$

  $$
  O_{final} = O^{(T_{s2})} / \text{rowSum}^{(T_{s2})}
  $$

- Symbol Description

  | Symbol              | Meaning                                               |
  | ------------------- | --------------------------------------------------------- |
  | $Q$                 | Query input, with shape [G, D] (single row).              |
  | $K_{tile}^{t}$      | KV data of the t-th S2 tile, where K=V (shared KV).       |
  | $S_t$               | Scaled QK attention score of the t-th tile.               |
  | $P_t$               | Softmax probability of the t-th tile.                     |
  | $O_t$               | Accumulated output after the t-th tile.                   |
  | $softmaxScale$      | Scaling factor, usually the reciprocal of the square root of each attention head dimension. |
  | $B$                 | Batch size.                                               |
  | $S1$/$S1_{act}$     | Query sequence length/actual valid length.                |
  | $S2$/$S2_{act}$     | Original KV sequence length/actual valid length.          |
  | $N1$                | Number of Query heads.                                    |
  | $N2$                | Number of KV heads.                                       |
  | $G$                 | GQA grouping ratio, $G=N1/N2$.                            |
  | $D$                 | Dimension of each attention head.                         |
  | $sinks$             | Attention sink, with shape [N1].                          |
  | $cmpRatio$          | Compression ratio of cmpKv, used to calculate the pre-compression KV length of the cmp-side mask. |

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First, call `aclnnMixedQuantSparseFlashMlaGetWorkspaceSize` to obtain the workspace size required for computation and the executor that includes the operator computation process. Then, call `aclnnMixedQuantSparseFlashMla` to perform the actual computation.

```Cpp
aclnnStatus aclnnMixedQuantSparseFlashMlaGetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *oriKvOptional,
    const aclTensor *cmpKvOptional,
    const aclTensor *oriSparseIndicesOptional,
    const aclTensor *cmpSparseIndicesOptional,
    const aclTensor *oriBlockTableOptional,
    const aclTensor *cmpBlockTableOptional,
    const aclTensor *cuSeqlensQOptional,
    const aclTensor *cuSeqlensOriKvOptional,
    const aclTensor *cuSeqlensCmpKvOptional,
    const aclTensor *sequsedQOptional,
    const aclTensor *sequsedOriKvOptional,
    const aclTensor *sequsedCmpKvOptional,
    const aclTensor *cmpResidualKvOptional,
    const aclTensor *oriTopkLengthOptional,
    const aclTensor *cmpTopkLengthOptional,
    const aclTensor *sinksOptional,
    const aclTensor *metadataOptional,
    int64_t          quantMode,
    int64_t          ropeHeadDim,
    double           softmaxScale,
    int64_t          cmpRatio,
    int64_t          oriMaskMode,
    int64_t          cmpMaskMode,
    int64_t          oriWinLeft,
    int64_t          oriWinRight,
    const char      *layoutQOptional,
    const char      *layoutKvOptional,
    int64_t          topkValueMode,
    bool             returnSoftmaxLse,
    const aclTensor *attnOut,
    const aclTensor *softmaxLseOptional,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnMixedQuantSparseFlashMla(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream)
```

## aclnnMixedQuantSparseFlashMlaGetWorkspaceSize

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1500px"><colgroup>
    <col style="width: 200px">
    <col style="width: 100px">
    <col style="width: 300px">
    <col style="width: 300px">
    <col style="width: 120px">
    <col style="width: 100px">
    <col style="width: 280px">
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
      <td>Query input tensor.</td>
      <td>Empty tensors are not supported. qN supports 1-128; D only supports 512.</td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>        <ul>
          <li>When layoutQ is BSND: (b, qS, qN, qD)</li>
          <li>When layoutQ is TND: (qT, qN, qD)</li>
        </ul>
      </td>
      <td>×</td>
    </tr>
    <tr>
      <td>oriKvOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Original KV input tensor. Key and Value share the same data.</td>
      <td>For A2/A3 INT8 CSA, mandatory INT8 packed records with kvD=608; see INT8 CSA Usage. For Ascend 950PR&950DT modes 1/2, the FP8 record packing is described under quantMode. For A2/A3 TurboQuant mode 3, use the same FLOAT16 or BFLOAT16 type as q, with kvD=512.</td>
      <td>FLOAT8_E4M3FN, FLOAT16, BFLOAT16, INT8</td>
      <td>ND</td>
      <td>        <ul>
          <li>If layoutKv is PA_BBND: (oriKvBlockNums, oriKvBlockSize, kvN, kvD), where oriKvBlockSize supports 1 to 1024</li>
          <li>If layoutKv is BSND: (b, oriKvS, kvN, kvD)</li>
          <li>If layoutKv is TND: (oriKvT, kvN, kvD)</li>
        </ul>
        kvN supports only 1. For A2/A3 INT8 CSA, kvD=608 for all supported quantMode values; other paths use the kvD specified for their quantMode.
      </td>
      <td>√</td>
    </tr>
    <tr>
      <td>cmpKvOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Compressed KV input tensor. Key and Value share the same data.</td>
      <td>Mandatory for CSA/HCA and omitted for SWA. A2/A3 INT8 CSA requires INT8 packed records with kvD=608. Ascend 950PR&950DT modes 1/2 use the FP8 packing described under quantMode. A2/A3 TurboQuant mode 3 uses UINT8 TQ4 records with kvD=258.</td>
      <td>FLOAT8_E4M3FN, UINT8, INT8</td>
      <td>ND</td>
      <td>        <ul>
          <li>When layoutKv is PA_BBND: (cmpKvBlockNums, cmpKvBlockSize, kvN, kvD), where cmpKvBlockSize supports values from 1 to 1024</li>
          <li>When layoutKv is BSND: (b, cmpKvS, kvN, kvD)</li>
          <li>When layoutKv is TND: (cmpKvT, kvN, kvD)</li>
        </ul>
        kvN supports only 1. For A2/A3 INT8 CSA, kvD=608 for all supported quantMode values; other paths use the kvD specified for their quantMode.
      </td>
      <td>√</td>
    </tr>
    <tr>
      <td>oriSparseIndicesOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Represents the index for discretely selecting from oriKvCache.</td>
      <td>Optional input. Invalid positions are filled with -1, and the rest are non-negative integers.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>        <ul>
          <li>When layoutQ is BSND: (b, qS, kvN, oriKvK)</li>
          <li>When layoutQ is TND: (qT, kvN, oriKvK)</li>
        </ul>
        oriKvK is the number of TopK sparse selections from oriKvOptional, and values greater than 0 are supported.
      </td>
      <td>×</td>
    </tr>
    <tr>
      <td>cmpSparseIndicesOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Represents the TopK indices for discretely selecting cmpKvCache.</td>
      <td>Must be passed in for the cmpKv sparse scenario and not passed in for other scenarios. Fill invalid positions with -1, and the rest are non-negative integers.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>        <ul>
          <li>When layoutQ is BSND: (b, qS, kvN, cmpKvK)</li>
          <li>When layoutQ is TND: (qT, kvN, cmpKvK)</li>
        </ul>
        cmpKvK indicates the TopK sparse selection count of cmpKvOptional, and the supported range is greater than 0.
      </td>
      <td>×</td>
    </tr>
    <tr>
      <td>oriBlockTableOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Block mapping table used for oriKvCache storage in PagedAttention.</td>
      <td>Must be passed in when layoutKv is PA_BBND. The length of the second dimension must be greater than or equal to the number of blocks corresponding to the maximum S2 among all batches.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(b, Ceil(oriKvSMax/oriKvBlockSize))</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cmpBlockTableOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Block mapping table used for cmpKvCache storage in PagedAttention.</td>
      <td>Must be passed in when cmpKv is passed and layoutKv is PA_BBND.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(b, Ceil(cmpKvSMax/cmpKvBlockSize))</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cuSeqlensQOptional(aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the number of valid q tokens in different batches (prefix sum form).</td>
      <td>Must be passed in when layoutQOptional is TND. Each element indicates the total number of tokens in the current batch and all previous batches.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(b+1,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cuSeqlensOriKvOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the number of valid tokens of oriKv in different batches (prefix sum form).</td>
      <td>Must be passed in when layoutKvOptional is TND.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(b+1,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cuSeqlensCmpKvOptional(aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the number of valid tokens of cmpKv in different batches (prefix sum form).</td>
      <td>Must be passed when layoutKvOptional is TND and cmpKvOptional exists.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(b+1,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sequsedQOptional(aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the number of tokens in q actually participating in the computation in different batches.</td>
      <td>Optional input, used to specify the valid length of q for each batch.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(b,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sequsedOriKvOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the number of tokens in oriKv actually participating in the computation in different batches.</td>
      <td>Must be passed in when layoutKvOptional is PA_BBND and oriTopkLengthOptional is not passed in; optional to pass in when layoutKvOptional is BSND, to specify the valid length of oriKv for each batch; when layoutKvOptional is TND, cuSeqlensOriKvOptional is used to express the sequence boundary.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(b,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sequsedCmpKvOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the number of tokens of cmpKv actually participating in the computation in different batches.</td>
      <td>Optional input. When passed in, the shape must be (B,). It serves as the logical valid length of cmp for each batch and takes precedence over the derivation from cmpKvOptional shape, cuSeqlensCmpKvOptional, or the PA block table.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(b,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cmpResidualKvOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Compressed KV remainder, used to restore the pre-compression KV length used by the cmp-side mask.</td>
      <td>Optional input. When passed in, the shape must be (B,). The pre-compression KV length of the b-th batch is restored as cmp_len * cmpRatio + cmpResidualKvOptional[b]. This input must be passed in when cmpMaskMode is 3 and cmpRatio is not 1, and must not be passed in when cmpMaskMode is 0 or cmpRatio is 1.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(b,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>oriTopkLengthOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Used to identify the length of oriSparseIndicesOptional that actually participates in the calculation.</td>
      <td>Must be passed in when oriMaskMode=0 and oriSparseIndicesOptional is passed in; not supported to pass in other scenarios.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>        <ul>
          <li>When layoutQ is BSND: (b, qS, kvN)</li>
          <li>When layoutQ is TND: (qT, kvN)</li>
        </ul>
      </td>
      <td>×</td>
    </tr>
    <tr>
      <td>cmpTopkLengthOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Used to identify the length of cmpSparseIndicesOptional actually participating in the calculation.</td>
      <td>Must be passed in when cmpMaskMode=0 and cmpSparseIndicesOptional is passed in; not supported to pass in other scenarios.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>        <ul>
          <li>When layoutQ is BSND: (b, qS, kvN)</li>
          <li>When layoutQ is TND: (qT, kvN)</li>
        </ul>
      </td>
      <td>×</td>
    </tr>
    <tr>
      <td>sinksOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates an independent learnable virtual offset item set for each attention head, used to maintain stability during long-text inference.</td>
      <td>Must be passed in.</td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>(qN,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>metadataOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Core-splitting information of the AICPU operator aclnnMixedQuantSparseFlashMlaMetadata.</td>
      <td>Must be passed in. Generated by the aclnnMixedQuantSparseFlashMlaMetadata operator.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>(ceil((9 × AIC + 8 × AIV) / 1024) × 1024,)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>quantMode (int64_t)</td>
      <td>Input</td>
      <td>Indicates the quantization mode. Supports 1, 2, and 3, and Q is not quantized.<ul><li>quantMode=1: q uses BFLOAT16, and the nope part of oriKvOptional and cmpKvOptional uses per-token-group quantization with groupSize=64. Each token is formed by concatenating rope (64 BFLOAT16 values), nope (448 FLOAT8_E4M3FN values), scale (7 BFLOAT16 values), and pad (18 bytes), with kvD=608.</li><li>quantMode=2: q uses BFLOAT16, and the nope part of oriKvOptional and cmpKvOptional uses per-token-group quantization with groupSize=64. Each token contains nope (448 FLOAT8_E4M3FN values), rope (64 BFLOAT16 values), scale (7 FLOAT8_E8M0 values), and pad (1 byte), with kvD=584. Only layoutKvOptional=PA_BBND is supported, and within a block the data is organized as blockSize*(nope+rope)+blockSize*(scale+pad).</li><li>For quantMode=1 or quantMode=2, oriKvOptional and cmpKvOptional support using UINT8 or FLOAT8_E4M3FN as a single-byte storage view, while the underlying byte content remains unchanged. The actual type of each field is as described above.</li><li>quantMode=3: indicates the TurboQuant path with fused TQ4 dequantization, which only supports the CSA scenario. q uses FLOAT16 or BFLOAT16; oriKvOptional remains unquantized with the same data type as q and kvD=512; cmpKvOptional uses UINT8 to store TQ4 data. The 512-dimensional data of each token is encoded as 256 bytes of 4-bit codebook indices, followed by a 2-byte FLOAT16 per-token scale, totaling 258 bytes with kvD=258. Both KV inputs use the PA_BBND layout with shapes (blockNum, blockSize, 1, 512) and (blockNum, blockSize, 1, 258), respectively. The codebook is consistent with the TurboQuant quantization side, and no external codebook or scale parameter is added.</li></ul></td>
      <td>A2/A3 INT8 CSA requires quantMode=1 and the 608-byte INT8 record; see INT8 CSA Usage. A2/A3 TurboQuant uses 3. Ascend 950PR&950DT supports 1/2: mode 1 packs rope (64 BFLOAT16), nope (448 FLOAT8_E4M3FN), scale (7 BFLOAT16), and pad (18 bytes), totaling 608 bytes; mode 2 packs nope (448 FLOAT8_E4M3FN), rope (64 BFLOAT16), scale (7 FLOAT8_E8M0), and pad (1 byte), totaling 584 bytes, with PA_BBND only. FP8 storage views preserve the underlying bytes and must not be used as INT8 numeric payloads.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ropeHeadDim (int64_t)</td>
      <td>Input</td>
      <td>Indicates the rope head dimension.</td>
      <td>Only 64 is supported.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>softmaxScale (double)</td>
      <td>Input</td>
      <td>Scaling factor, corresponding to softmaxScale in the formula.</td>
      <td>The recommended value is 1/√D, where D is the head dimension of each attention head.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cmpRatio (int64_t)</td>
      <td>Input</td>
      <td>Compression ratio of cmpKv relative to the KV length before compression, used to restore the pre-compression KV length used by the cmp-side mask.</td>
      <td>cmpRatio supports 1 to 128. When cmpKv is not passed, only the default value 1 is supported.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>oriMaskMode (int64_t)</td>
      <td>Input</td>
      <td>Mask mode for computing q and oriKv.</td>
      <td>Supported:<br>0: No mask.<br>3: rightDownCausal mode.<br>4: sliding window mode.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cmpMaskMode (int64_t)</td>
      <td>Input</td>
      <td>Mask mode for the calculation of q and cmpKv.</td>
      <td>Supported values:<br>0: No mask.<br>3: rightDownCausal mode. Only the default value 0 is supported when cmpKv is not passed.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>oriWinLeft (int64_t)</td>
      <td>Input</td>
      <td>Indicates the number of historical tokens that q attends to in the calculation with oriKvOptional.</td>
      <td>Supports -1 or a non-negative value. -1 indicates infinity, that is, all tokens participate in the computation.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>oriWinRight (int64_t)</td>
      <td>Input</td>
      <td>Indicates the number of future tokens that q computes in the calculation of q and oriKvOptional.</td>
      <td>Supports -1 or non-negative numbers. -1 indicates infinity, that is, all tokens participate in the computation.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutQOptional (char*)</td>
      <td>Input</td>
      <td>Specifies the data layout format of input q.</td>
      <td>Supports "BSND" and "TND".</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutKvOptional (char*)</td>
      <td>Input</td>
      <td>Identifies the data layout format of inputs oriKvOptional and cmpKvOptional.</td>
      <td>Supports "PA_BBND", "BSND", and "TND".</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>topkValueMode (int64_t)</td>
      <td>Input</td>
      <td>Mode of obtaining topk index values. When the value is 1, the sparse indices represent logical token indices. When the value is 2, the sparse indices in PA_BBND layout represent physical token offsets, that is, physical_block_id * block_size + offset_in_block.</td>
      <td>Supports 1 and 2.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>returnSoftmaxLse (bool)</td>
      <td>Input</td>
      <td>Whether to return softmaxLse.</td>
      <td>true or false</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>attnOut (aclTensor*)</td>
      <td>Output</td>
      <td>Attention computation output.</td>
      <td>-</td>
      <td>Consistent with the data type of q</td>
      <td>ND</td>
      <td>Same shape as q</td>
      <td>×</td>
    </tr>
    <tr>
      <td>softmaxLseOptional (aclTensor*)</td>
      <td>Output</td>
      <td>Log-sum-exp result of softmax.</td>
      <td>Returns an empty tensor with shape [0] (placeholder, carrying no valid data) when returnSoftmaxLse is false; returns the log-sum-exp result of softmax when returnSoftmaxLse is true.</td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>        <ul>
          <li>When layoutQ is BSND: (b, kvN, qS, qN/kvN)</li>
          <li>When layoutQ is TND: (kvN, qT, qN/kvN)</li>
          <li>When returnSoftmaxLse is false: empty tensor with shape [0] (placeholder)</li>
        </ul>
      </td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the size of the workspace to be side-applied on the Device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which includes the calculation process of the operator.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Common Field Descriptions**

|    Name    |                            Meaning                            |
| :---------: | :---------------------------------------------------------: |
|      b      |      Batch size of input samples.                |
|     qS     |      Sequence length of input q.      |
|    oriKvS    |  Sequence length of input oriKvOptional.  |
|    cmpKvS    |  Sequence length of input cmpKvOptional.  |
|     qN     |        Number of heads of input q.        |
|    kvN    |    Number of heads of input oriKvOptional/cmpKvOptional.    |
|      qD      |          Attention head dimension of input q.         |
|      kvD      |          Attention head dimension of input oriKvOptional/cmpKvOptional.         |
|     qT     |          Cumulative sum of sequence lengths of all batches of input q.          |
|     oriKvT    |          Cumulative sum of sequence lengths of all batches of input oriKvOptional.          |
|     cmpKvT    |          Cumulative sum of sequence lengths of all batches of input cmpKvOptional.          |
|      oriKvK      |           Number of tokens selected by topK in input oriSparseIndicesOptional.         |
|      cmpKvK      |           Number of tokens selected by topK in input cmpSparseIndicesOptional.         |
|      oriKvSMax      |           Maximum sequence length of input oriKvOptional.         |
|      cmpKvSMax      |           Maximum sequence length of input cmpKvOptional.         |
|      oriKvBlockSize      |           Block size of input oriKvOptional in the PagedAttention use case.         |
|      cmpKvBlockSize      |           Block size of input cmpKvOptional in the PagedAttention use case.         |
|      oriKvBlockNums      |           Number of blocks of input oriKvOptional in the PagedAttention use case.         |
|      cmpKvBlockNums      |           Number of blocks of input cmpKvOptional in the PagedAttention use case.         |

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1200px"><colgroup>
  <col style="width: 262px">
  <col style="width: 121px">
  <col style="width: 817px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed-in parameter is a required input, output, or required attribute, and is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="1">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="1">161002</td>
      <td>The data type, data format, or attribute value of the input variable is out of the supported range.</td>
    </tr>
  </tbody>
  </table>

## aclnnMixedQuantSparseFlashMla

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1154px"><colgroup>
  <col style="width: 153px">
  <col style="width: 121px">
  <col style="width: 880px">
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
      <td>Device-side applied workspace memory address.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Device-side applied workspace size, obtained by the first-phase API aclnnMixedQuantSparseFlashMlaGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which includes the operator calculation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for task execution.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

For A2/A3 INT8 CSA, use [INT8 CSA Usage](#int8-csa-usage) for data types, packing, required inputs, and supported combinations. The detailed FP8 validation tables below describe the Ascend 950PR&950DT path. For A2/A3 TurboQuant, see [TurboQuant Parameter Constraints](../README_en.md#turboquant-parameter-constraints).

- Deterministic computation

  - aclnnMixedQuantSparseFlashMla defaults to a deterministic implementation. The same input yields the same result across multiple calls.

- Usage constraints

  - Inputs such as cuSeqlensQOptional, cuSeqlensOriKvOptional, cuSeqlensCmpKvOptional, sequsedQOptional, sequsedOriKvOptional, sequsedCmpKvOptional, cmpResidualKvOptional, oriBlockTableOptional, and cmpBlockTableOptional are tensors. Since the operator cannot obtain the actual tensor values during the Tiling phase, the tiling side does not validate the values, and correctness must be ensured by users. If invalid values are passed in for the preceding parameters, undefined behavior is triggered (such as accuracy issues or program crashes caused by illegal memory access).
  - The input parameters of aclnnMixedQuantSparseFlashMlaMetadata and aclnnMixedQuantSparseFlashMla must be consistent when called. Since the operator is called in two phases through two APIs, the operator cannot perform this check itself, and correctness must be ensured by users. If the parameters passed to the APIs are inconsistent, undefined behavior occurs (such as accuracy issues or program crashes caused by illegal memory access).
  - In sparse computation scenarios where `quantMode=1/2` and the corresponding `oriMaskMode` or `cmpMaskMode` is 0, `oriTopkLengthOptional` and `cmpTopkLengthOptional` indicate the length of `oriSparseIndicesOptional` and `cmpSparseIndicesOptional` that actually participates in computation, respectively. The length value at valid q positions must be non-negative. The actual computation length is the smaller of this value and the size of the last dimension of the corresponding index Tensor, and the part exceeding the index width does not participate in computation. `quantMode=3` does not support these two length inputs.
  - When calling `aclnnMixedQuantSparseFlashMlaMetadata`, if the main operator passes in `oriSparseIndicesOptional` or `cmpSparseIndicesOptional`, the corresponding `oriTopk` or `cmpTopk` must equal the size of the last dimension of that index Tensor, ensuring that the core splitting and the main operator use the same index width.
  - cmpResidualKvOptional is used with cmpRatio to restore the KV length before compression. The value of each batch must be less than cmpRatio. This parameter can be passed in only when cmpMaskMode is 3 and cmpRatio is not 1; it cannot be passed in when cmpMaskMode is 0 or cmpRatio is 1.
  - attnOut: tensor type, the output in the formula. The supported data types are FLOAT16 and BFLOAT16 for A2/A3 CSA, and BFLOAT16 for Ascend 950PR&950DT. The supported data format is ND. Constraint: The shape of this output parameter must be the same as that of input parameter q, and the dtype must be the same as q.
  - When returnSoftmaxLse=False, an empty tensor with shape [0] is returned (as a placeholder, carrying no valid data); when returnSoftmaxLse=True, a FLOAT32 log-sum-exp result is returned.
  - cuSeqlensQOptional, cuSeqlensOriKvOptional, and cuSeqlensCmpKvOptional must satisfy that the first element is 0 and the sequence is non-decreasing overall, that is, each element is not less than its previous value.
  - When layoutKv is PA_BBND, oriKvOptional and cmpKvOptional support non-contiguous storage along axis 0. For a non-contiguous Tensor, the stride of each dimension must not be 0. Other forms of non-contiguity are not supported.
  - For dimensions denoted by the same symbol in the shapes of the parameters, the actual values of the corresponding axes must be consistent.

### Product Differentiation Constraints

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>:
  - Only `quantMode=1/2` is supported. The data types of q and attnOut are BFLOAT16, and the data types of oriKvOptional and cmpKvOptional are FLOAT8_E4M3FN.
  - The parameter group constraints below apply to the `quantMode=1/2` use case.
<!-- end id7 -->

<!-- npu="A3,910b" id8 -->
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term>:
  - INT8 CSA is newly supported. See "INT8 CSA Usage" below for the constraints; the following items are the constraints of the original TurboQuant path.
  - The `quantMode=3` TurboQuant path is supported.
  - q and attnOut: `layoutQOptional` is TND; the data type is FLOAT16 or BFLOAT16 and must be consistent; qN is a multiple of 4 from 4 to 128, qD is 512, and qT is allowed to be 0.
  - oriKvOptional and cmpKvOptional: both must be passed in, and `layoutKvOptional` is PA_BBND. The data type of oriKvOptional is consistent with q, and kvD is 512; the data type of cmpKvOptional is UINT8, and kvD is 258. The blockSize of both is a multiple of 16 from 16 to 1024.
  - Sparse and PA parameters: cmpSparseIndicesOptional, oriBlockTableOptional, and cmpBlockTableOptional must be passed in. The shape of cmpSparseIndicesOptional is (qT, 1, 512) or (qT, 1, 1024). oriSparseIndicesOptional, oriTopkLengthOptional, and cmpTopkLengthOptional must not be passed in.
  - Sequence parameters: cuSeqlensQOptional and sequsedOriKvOptional must be passed in. cuSeqlensOriKvOptional, cuSeqlensCmpKvOptional, sequsedQOptional, and sequsedCmpKvOptional must not be passed in.
  - Mask and compression parameters: `oriMaskMode=4`, `cmpMaskMode=3`, `oriWinLeft>=0`, `oriWinRight=0`, and `cmpRatio` supports only 4 and 128. cmpResidualKvOptional must not be passed in.
<!-- end id8 -->

### Feature Parameter Group

|      Feature Parameter Group      |     Parameter Field Name     |
| :-------------------: | :-------------------: |
|      Common Parameter Group      | q, quantMode, oriKvOptional, cmpKvOptional, metadataOptional, ropeHeadDim, softmaxScale, layoutQ, layoutKv, attnOut |
|      Mask Parameter Group      | oriMaskMode, cmpMaskMode, oriWinLeft, oriWinRight |
|   SeqLens Parameter Group   | cuSeqlensQOptional, cuSeqlensOriKvOptional, cuSeqlensCmpKvOptional, sequsedQOptional, sequsedOriKvOptional, sequsedCmpKvOptional |
|   Sparse Compression Parameter Group    | cmpRatio, cmpResidualKvOptional, oriSparseIndicesOptional, cmpSparseIndicesOptional, oriTopkLengthOptional, cmpTopkLengthOptional, topkValueMode |
| PagedAttention Parameter Group | oriBlockTableOptional, cmpBlockTableOptional |
|   Sinks Parameter Group   | sinksOptional |
|   SoftmaxLse Parameter Group   | returnSoftmaxLse, softmaxLseOptional |

### Computation Mode Description

|    Name    |    Parameters Required in Typical Use Cases    |    Parameters Required in Fully Sparse Use Cases    |
| :---------: | :--------------------------------: | :---------------------------: |
|      SWA      | oriKvOptional | oriKvOptional, oriSparseIndicesOptional |
|      HCA      | oriKvOptional, cmpKvOptional|-|
|      CSA      | oriKvOptional, cmpKvOptional, cmpSparseIndicesOptional| oriKvOptional, oriSparseIndicesOptional, cmpKvOptional, cmpSparseIndicesOptional|

### Parameter Group Constraints

#### Common Parameter Group

- Handling of empty input parameters:
    - An empty tensor means a required input, an input that must be passed in under a specific use case, or an output has a shape size of 0, that is, any axis is 0.
    - All use cases that trigger empty tensors are intercepted with errors.

- Verification of q, oriKvOptional, cmpKvOptional, and attnOut

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 232px">
<col style="width: 232px">
<col style="width: 293px">
<col style="width: 185px">
</colgroup>
<thead>
<tr>
    <th>Parameter</th>
    <th>Single-Parameter Check</th>
    <th>Existence Check</th>
    <th>Consistency Check</th>
    <th>Feature Cross-Check</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>q</td>
        <td>            <ul>
                <li>dtype supports FLOAT16 and BFLOAT16, where quantMode=1/2 only supports BFLOAT16.</li>
                <li>When layoutQ is BSND, the shape of q is (b, qS, qN, qD).</li>
                <li>When layoutQ is TND, the shape of q is (qT, qN, qD).</li>
            </ul>
        </td>
        <td>            Must be passed in
        </td>
        <td rowspan="4">            <ul>
                <li>The dtype and shape of q and attnOut must be the same.</li>
                <li>For quantMode=1/2, if cmpKvOptional is passed in, the dtype of oriKvOptional and cmpKvOptional must be consistent; for quantMode=3, the dtype of q, oriKvOptional, and attnOut must be consistent, and cmpKvOptional must be UINT8.</li>
                <li>If layoutKv is not PA_BBND, layoutQ and layoutKv must be the same.</li>
                <li>If layoutKv is PA_BBND, layoutQ can be BSND or TND.</li>
            </ul>
        </td>
        <td rowspan="4">            Axis check:
            <ul>
                <li>b > 0</li>
                <li>qS > 0</li>
                <li>0 < qN <= 128</li>
                <li>qD = 512</li>
                <li>For quantMode=1/2, qT > 0; for quantMode=3, qT >= 0</li>
                <li>oriKvS > 0</li>
                <li>cmpKvS > 0</li>
                <li>kvN = 1</li>
                <li>kvD=608 for quantMode=1 and kvD=584 for quantMode=2; for quantMode=3, kvD=512 for oriKvOptional and kvD=258 for cmpKvOptional</li>
                <li>oriKvT > 0</li>
                <li>cmpKvT > 0</li>
                <li>oriKvBlockNums > 0</li>
                <li>cmpKvBlockNums > 0</li>
                <li>1 <= oriKvBlockSize and cmpKvBlockSize <= 1024; for quantMode=3, blockSize must also be a multiple of 16</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>oriKvOptional</td>
        <td>            <ul>
                <li>dtype supports FLOAT8_E4M3FN, FLOAT16, and BFLOAT16. For quantMode=3, FLOAT16 and BFLOAT16 are supported and must be consistent with q.</li>
                <li>When layoutKv is BSND, the shape of oriKvOptional is (b, oriKvS, kvN, kvD).</li>
                <li>When layoutKv is TND, the shape of oriKvOptional is (oriKvT, kvN, kvD).</li>
                <li>When layoutKv is PA_BBND, the shape of oriKvOptional is (oriKvBlockNums, oriKvBlockSize, kvN, kvD).</li>
            </ul>
        </td>
        <td>            Must be passed in the current version
        </td>
    </tr>
    <tr>
        <td>attnOut</td>
        <td>            <ul>
                <li>dtype supports FLOAT16 and BFLOAT16. For quantMode=3, it must be consistent with q.</li>
                <li>When layoutQ is BSND, the shape of attnOut is (b, qS, qN, qD).</li>
                <li>When layoutQ is TND, the shape of attnOut is (qT, qN, qD).</li>
            </ul>
        </td>
        <td>            Must be passed in
        </td>
    </tr>
    <tr>
        <td>cmpKvOptional</td>
        <td>            <ul>
                <li>dtype supports FLOAT8_E4M3FN and UINT8. For quantMode=3, it is fixed to UINT8.</li>
                <li>When layoutKv is BSND, the shape of cmpKvOptional is (b, cmpKvS, kvN, kvD)</li>
                <li>When layoutKv is TND, the shape of cmpKvOptional is (cmpKvT, kvN, kvD)</li>
                <li>When layoutKv is PA_BBND, the shape of cmpKvOptional is (cmpKvBlockNums, cmpKvBlockSize, kvN, kvD)</li>
            </ul>
        </td>
        <td>            optional input
        </td>
    </tr>
</tbody>
</table>
layout matching relationship table:
<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 400px">
<col style="width: 400px">
<col style="width: 400px">
<col style="width: 400px">
</colgroup>
<thead>
<tr>
    <th>layoutQ</th>
    <th>layoutKv</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>BSND</td>
        <td>          <li>BSND</li>
          <li>PA_BBND</li>
        </td>
    </tr>
    <tr>
        <td>TND</td>
        <td>          <li>TND</li>
          <li>PA_BBND</li>
        </td>
    </tr>
</tbody>
</table>

metadataOptional Checks
<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>Parameter</th>
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>metadataOptional</td>
            <td>                <ul>
                    <li>dtype only supports INT32.</li>
                    <li>shape is dynamically calculated by aclnnMixedQuantSparseFlashMlaMetadata.</li>
                </ul>
            </td>
            <td>Required in the current version.</td>
            <td>None</td>
            <td>When passed in, must be consistent with the result generated by aclnnMixedQuantSparseFlashMlaMetadata.</td>
        </tr>
    </tbody>
</table>

#### Mask parameter group

<ul>
    <li>oriMaskMode/cmpMaskMode=0, full computation mode (default value)</li>
    <li>oriMaskMode/cmpMaskMode=3, Causal mode</li>
    <li>oriMaskMode=4, SlidingWindow mode</li>
</ul>

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 200px">
        <col style="width: 100px">
        <col style="width: 200px">
    </colgroup>
    <thead>
        <tr>
            <th>Parameter</th>
            <th>Single-parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>oriMaskMode</td>
            <td>                <ul>
                    <li>The dtype supports INT32.</li>
                    <li>The input range only supports 0, 3, and 4. The default value is 0.</li>
                </ul>
            </td>
            <td>                Optional. If not passed, the default value is 0.
            </td>
            <td>                <ul>
                    <li>None</li>
                </ul>
            </td>
            <td>                <ul>
                     <li>oriMaskMode supports 0, 3, and 4.</li>
                 </ul>
             </td>
         </tr>
         <tr>
             <td>cmpMaskMode</td>
             <td>                 <ul>
                     <li>dtype supports INT32.</li>
                     <li>The supported input range is only 0 and 3; the default value is 0.</li>
                 </ul>
             </td>
             <td>                 Optional. If not passed, the default value is 0.
             </td>
             <td>                 <ul>
                     <li>None</li>
                 </ul>
             </td>
             <td>                    <li>When cmpKvOptional is not passed, cmpMaskMode must be 0 </li>
            </td>
        </tr>
        <tr>
            <td>oriWinLeft/oriWinRight</td>
            <td>                <ul>
                    <li>dtype supports INT32.</li>
                    <li>The supported input range is only -1 or values greater than or equal to 0.</li>
                </ul>
            </td>
            <td>                Optional. If not passed, the default value is -1.
            </td>
            <td>                <ul>
                    None
                </ul>
            </td>
            <td>                    <li>oriWinLeft/oriWinRight can be >=0 only when oriMaskMode is 4.</li>
            </td>
        </tr>
    </tbody>
</table>

#### SeqLens Parameter Group

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>Parameter</th>
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>sequsedQOptional</td>
            <td>                <ul>
                    <li>dtype: INT32.</li>
                    <li>shape: (b,).</li>
                    <li>value only supports non-negative integers.</li>
                    <li>value in sequsedQOptional must be less than or equal to qS.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
            <td>None</td>
        </tr>
        <tr>
            <td>sequsedOriKvOptional</td>
            <td>                <ul>
                    <li>dtype supports INT32.</li>
                    <li>shape is (b,).</li>
                    <li>The value only supports non-negative integers.</li>
                    <li>The value in sequsedOriKvOptional must be less than or equal to oriKvS.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Optional when layoutKv is BSND.</li>
                    <li>Must be passed in when layoutKv is PA_BBND.</li>
                    <li>Can be omitted when oriTopkLengthOptional is passed.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
        <tr>
            <td>sequsedCmpKvOptional</td>
            <td>                <ul>
                    <li>dtype supports INT32.</li>
                    <li>shape is (b,).</li>
                    <li>The value only supports non-negative integers.</li>
                    <li>The value in sequsedCmpKvOptional must be less than or equal to cmpKvS.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Optional when layoutKv is BSND.</li>
                    <li>Must be passed in when layoutKv is PA_BBND and cmpKvOptional is passed.</li>
                    <li>Can be omitted when cmpTopkLengthOptional is passed.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
        <tr>
            <td>cuSeqlensQOptional</td>
            <td>                <ul>
                    <li>dtype supports INT32.</li>
                    <li>The shape is (b+1,).</li>
                    <li>The value only supports non-negative integers.</li>
                    <li>Its value should be non-decreasing (greater than or equal to the previous value), with the first element being 0 and the last element equal to qT.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Must be passed in when layoutQ is TND.</li>
                    <li>Not supported to pass when layoutQ is not TND.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
        <tr>
            <td>cuSeqlensOriKvOptional</td>
            <td>                <ul>
                    <li>dtype supports INT32.</li>
                    <li>The shape is (b+1,).</li>
                    <li>The value only supports non-negative integers.</li>
                    <li>Its value should be non-decreasing (greater than or equal to the previous value), with the first element being 0 and the last element equal to oriKvT.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Must be passed in when layoutKv is TND.</li>
                    <li>Not supported to pass when layoutKv is not TND.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
        <tr>
            <td>cuSeqlensCmpKvOptional</td>
            <td>                <ul>
                    <li>dtype supports INT32.</li>
                    <li>shape is (b+1,).</li>
                    <li>The value only supports non-negative integers.</li>
                    <li>Its value should be non-decreasing (greater than or equal to the previous value). The first element is 0, and the last element equals cmpKvT.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Must be passed in when layoutKv is TND.</li>
                    <li>Not supported to pass in when layoutKv is not TND.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
    </tbody>
</table>

#### Sparse Compression Parameter Group

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>Parameter</th>
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>cmpRatio</td>
            <td>                <ul>
                    <li>data_type supports INT32.</li>
                    <li>Indicates the compression ratio of cmpKvOptional relative to the KV length before compression. The value must be greater than 0.</li>
                    <li>The default value is 1.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Optional. The default value is 1.</li>
                </ul>
            </td>
            <td>None</td>
            <td>                <ul>
                    <li>When cmpKv is not passed, only the default value 1 is supported.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cmpResidualKvOptional</td>
            <td>                <ul>
                    <li>dtype supports INT32</li>
                    <li>shape is (b,)</li>
                    <li>The value only supports non-negative integers</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Checked only when cmpKvOptional is passed in</li>
                    <li>Optional</li>
                    <li>Must be passed in when cmpMaskMode=3 and cmpRatio!=1</li>
                </ul>
            </td>
            <td>                <ul>None</ul>
            </td>
            <td>None</td>
        </tr>
        <tr>
            <td>oriSparseIndicesOptional</td>
            <td>                <ul>
                    <li>dtype supports INT32</li>
                    <li>shape is (qT, kvN, oriKvK) or (b, qS, kvN, oriKvK)</li>
                    <li>Invalid positions are filled with -1, and the rest are non-negative integers</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Optional</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>When layoutQ is TND, the shape is (qT, kvN, oriKvK)</li>
                    <li>When layoutQ is BSND, the shape is (b, qS, kvN, oriKvK)</li>
                </ul>
            </td>
            <td>None</td>
        </tr>
        <tr>
            <td>cmpSparseIndicesOptional</td>
            <td>                <ul>
                    <li>dtype: INT32.</li>
                    <li>shape: (qT, kvN, cmpKvK) or (b, qS, kvN, cmpKvK).</li>
                    <li>Invalid positions are filled with -1, and the rest are non-negative integers.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Checked only when cmpKvOptional is passed in.</li>
                    <li>Optional.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>If layoutQ is TND, the shape is (qT, kvN, cmpKvK).</li>
                    <li>If layoutQ is BSND, the shape is (b, qS, kvN, cmpKvK).</li>
                </ul>
            </td>
            <td>None</td>
        </tr>
        <tr>
            <td>oriTopkLengthOptional</td>
            <td>                <ul>
                    <li>dtype: INT32.</li>
                    <li>shape: (b, qS, kvN) or (qT, kvN).</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Must be passed in when oriMaskMode=0 and oriSparseIndicesOptional is not empty.</li>
                    <li>Not supported to pass in other scenarios.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>If layoutQ is TND, the shape is (qT, kvN).</li>
                    <li>If layoutQ is BSND, the shape is (b, qS, kvN).</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Not supported to pass when oriMaskMode is not 0.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cmpTopkLengthOptional</td>
            <td>                <ul>
                    <li>dtype supports INT32.</li>
                    <li>The shape is (b, qS, kvN) or (qT, kvN).</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Validated only when cmpKvOptional is passed in.</li>
                    <li>Must be passed in when cmpMaskMode=0 and cmpSparseIndicesOptional is not empty.</li>
                    <li>Not supported to pass in other scenarios.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>When layoutQ is TND, the shape is (qT, kvN).</li>
                    <li>When layoutQ is BSND, the shape is (b, qS, kvN).</li>
                </ul>
            </td>
            <td>None</td>
        </tr>
        <tr>
            <td>topkValueMode</td>
            <td>                <ul>
                    <li>data_type supports INT32.</li>
                    <li>Supports 1 and 2.</li>
                </ul>
            </td>
            <td>Optional attribute. The default value is 1.</td>
            <td>None</td>
            <td>None</td>
        </tr>
    </tbody>
</table>

#### PagedAttention Parameter Group

PagedAttention is enabled when layoutKv is PA_BBND.

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>Parameter</th>
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>oriBlockTableOptional</td>
            <td>                <ul>
                    <li>dtype only supports INT32.</li>
                    <li>The shape is (b, Ceil(oriKvSMax/oriKvBlockSize)).</li>
                    <li>The value must be a positive integer.</li>
                </ul>
            </td>
            <td>Optional</td>
            <td>None</td>
            <td>                <ul>
                    <li>When oriBlockTableOptional exists, sequsedOriKvOptional must be passed in.</li>
                    <li>When PagedAttention is enabled, blockTable must not be empty.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cmpBlockTableOptional</td>
            <td>                <ul>
                    <li>dtype only supports INT32.</li>
                    <li>shape is (b, Ceil(cmpKvSMax/cmpKvBlockSize)).</li>
                    <li>The value can only be a positive integer.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Checked only when cmpKvOptional is passed in.</li>
                    <li>Optional.</li>
                </ul>
            </td>
            <td>None</td>
            <td>                <ul>
                    <li>When cmpBlockTableOptional exists, sequsedCmpKvOptional must be passed in.</li>
                    <li>When PagedAttention is enabled, blockTable must not be empty.</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

#### Sinks Parameter Group

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>Parameter</th>
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>sinksOptional</td>
            <td>                <ul>
                    <li>dtype supports FLOAT32.</li>
                    <li>shape is (qN, ).</li>
                </ul>
            </td>
            <td> Must be passed in the current version </td>
            <td> None </td>
            <td> None </td>
        </tr>
    </tbody>
</table>

#### SoftmaxLse Parameter Group

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>Parameter</th>
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>returnSoftmaxLse</td>
            <td>                <ul>
                    <li>data_type only supports bool.</li>
                    <li>true indicates that softmaxLse is enabled, and false indicates that softmaxLse is disabled.</li>
                </ul>
            </td>
            <td>Optional. The default value is false.</td>
            <td rowspan="2">                <ul>
                     <li>When returnSoftmaxLse is false, the output is an empty tensor with shape [0] (as a placeholder, carrying no valid data).</li>
                    <li>When returnSoftmaxLse is true, the relationship between the shape of softmaxLseOptional and layoutQ is as follows:<ul><li>When layoutQ is BSND, the shape of softmaxLseOptional is (b, kvN, qS, qN/kvN).</li><li>When layoutQ is TND, the shape of softmaxLseOptional is (kvN, qT, qN/kvN).</li></ul></li>
                </ul>
            </td>
            <td>None</td>
        </tr>
        <tr>
            <td>softmaxLseOptional</td>
            <td>                <ul>
                    <li>data_type only supports FLOAT32.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
    </tbody>
</table>

<!-- npu="A3,910b" id14 -->
#### INT8 CSA Usage

On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, enable INT8 CSA with `quantMode=1` and both KV inputs using INT8. The 608-byte packing below references A5 mode 1. INT8 inputs do not support `quantMode=2/3`. q and attnOut use FLOAT16 or BFLOAT16, with matching types and shapes. The Q head dimension is 512, the number of Q heads is 1 to 128, and the number of KV heads is 1. oriKvOptional and cmpKvOptional are both mandatory INT8 Tensors with a last dimension of 608; cmpSparseIndicesOptional is mandatory, oriSparseIndicesOptional must not be passed in, and `topkValueMode=1`.

- `layoutQOptional`/`layoutKvOptional` supports BSND/BSND, TND/TND, BSND/PA_BBND, and TND/PA_BBND.
- Each token stores 64 BFLOAT16 RoPE values, 448 signed INT8 nope values, seven BFLOAT16 scales, and 18 padding bytes, totaling 608 bytes. Every 64 nope dimensions share one scale. Scales are embedded in the KV record, with no separate scale Tensor. RoPE and scale remain BFLOAT16 when q is FLOAT16. The quantization producer must follow the same byte protocol.
- PA_BBND requires both KV block tables and effective lengths (seqused). Records must be internally contiguous; stride0 must cover a complete physical block and be aligned to 32 bytes. TND requires the corresponding cumulative sequence lengths (cu_seqlens). `metadataOptional` is mandatory INT32 with shape `(ceil((9 × AIC + 8 × AIV) / 1024) × 1024,)`, generated by the preceding Metadata API using the same mode, layouts, lengths, and attributes.
- `cmpResidualKvOptional` is mandatory when `cmpMaskMode=3` and `cmpRatio!=1`; it must not be passed in when `cmpMaskMode=0` or `cmpRatio=1`. `cmpTopkLengthOptional` is mandatory when `cmpMaskMode=0`.
- `sinksOptional` retains its optional parameter position, but the current Host implementation requires FLOAT with shape `(qN,)`; it cannot be omitted.
- Batch consistency is not supported. When the effective KV is empty, attnOut and valid Softmax LSE are both 0. Padding queries also output 0. Physical KV Tensors must still satisfy the non-empty shape constraints.

In the pure SWA scenario, only `oriKvOptional` is passed for sliding-window attention (pure SWA and INT8 CSA are distinguished by whether `cmpKvOptional` is passed: absent means pure SWA, present means INT8 CSA; the metadata must be generated with the same input set, i.e. hasCmpKv=false). The KV record protocol, data types, layout, and stride constraints are the same as those of INT8 CSA. The differences are as follows:

- `cmpKvOptional`, `cmpSparseIndicesOptional`, `cmpBlockSizeOptional`, `cuSeqlensCmpKvOptional`, `sequsedCmpKvOptional`, `cmpBlockTableOptional`, and `cmpResidualKvOptional` must not be passed in.
- `cmpRatio=1`, `cmpMaskMode=0`, and `layoutKvOptional` supports only PA_BBND.
- For INT8 input, the presence of `cmpKvOptional` alone determines the routing: omitting `cmpKvOptional` is handled as pure SWA, passing `cmpKvOptional` is handled as INT8 CSA, and mixing other cmp-side parameters across the two paths is not allowed.
- The constraints on `oriKvOptional`, `oriMaskMode`, and windows are the same as those of INT8 CSA.
- In the pure SWA scenario, the `cmpKvOptional` record protocol is identical to that of CSA (608 bytes), and the metadata computation for the compressed KV path is automatically skipped. The output semantics with an empty effective KV are the same as those of CSA.

See [INT8 CSA Parameter Constraints in the README](../README_en.md#int8-csa-parameter-constraints) for the complete parameter and byte protocol constraints.

<!-- end id14 -->

<!-- npu="A3,910b" id13 -->
#### Quantization Mode 3 Usage

<term>Atlas A2 products</term> and <term>Atlas A3 products</term>: The following constraints apply to the `quantMode=3` use case. All the following fields are existing parameters, and no new positional parameters are added. The newly added Tensor data types and layouts take effect only under `quantMode=3`.

| Parameter | `quantMode=3` Constraint |
| --- | --- |
| quantMode | 3 |
| `q`, `attnOut` | FLOAT16 or BFLOAT16, with matching type and shape. TND layout, shape `(qT, qN, 512)`. `qN` is a multiple of 4 from 4 to 128, and `qT` is allowed to be 0 |
| oriKvOptional | Mandatory. See the quantMode description for the data type, layout, and shape |
| cmpKvOptional | Mandatory. See the quantMode description for the data type, layout, and shape |
| `layoutQOptional`, `layoutKvOptional` | TND and PA_BBND, respectively. The blockSize of both KV inputs is a multiple of 16 from 16 to 1024, and the stride of axis 0 must cover a complete physical block |
| cmpSparseIndicesOptional | Mandatory INT32, shape `(qT, 1, 512)` or `(qT, 1, 1024)`. Invalid positions are filled with -1 |
| `oriBlockTableOptional`, `cmpBlockTableOptional`, `cuSeqlensQOptional`, `sequsedOriKvOptional` | All mandatory, using the original INT32 type and parameter semantics |
| `oriSparseIndicesOptional`, `oriTopkLengthOptional`, `cmpTopkLengthOptional`, `cuSeqlensOriKvOptional`, `cuSeqlensCmpKvOptional`, `sequsedQOptional`, `sequsedCmpKvOptional`, `cmpResidualKvOptional` | Must not be passed in, retaining the original optional parameter positions |
| `oriMaskMode`, `cmpMaskMode`, `oriWinLeft`, `oriWinRight` | 4, 3, a non-negative value, and 0, respectively |
| `cmpRatio`, `ropeHeadDim`, `topkValueMode` | Support 4 or 128, 64, and 1, respectively. The compression ratio range supported by the operator does not mean that the framework quantizes all the compressed KV |
| metadataOptional | Mandatory, generated by the preceding Metadata API using the same `quantMode=3` and the same input attributes. INT32, shape `(ceil((9 × AIC + 8 × AIV) / 1024) × 1024,)` |

`sinksOptional` and Softmax LSE continue to use the original parameters and return format.
<!-- end id13 -->

## Example

The existing FP8 example below applies to Ascend 950PR&950DT products. For A2/A3 INT8 CSA, prepare the packed INT8 records and inputs specified above.

The sample code is as follows, for reference only. For details about the compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_mixed_quant_sparse_flash_mla.cpp
 * \brief MixedQuantSparseFlashMla + MixedQuantSparseFlashMlaMetadata operator call example (CSA, TND + PA_BBND layouts)
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_mixed_quant_sparse_flash_mla.h"
#include "aclnnop/aclnn_mixed_quant_sparse_flash_mla_metadata.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

namespace {

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

uint16_t FloatToBf16(float f)
{
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  uint32_t lsb = (bits >> 16) & 1u;
  uint32_t roundingBias = 0x7fffu + lsb;
  bits += roundingBias;
  return static_cast<uint16_t>(bits >> 16);
}

float Bf16ToFloat(uint16_t h)
{
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

void PrintOutResult(const std::vector<int64_t>& shape, void** deviceAddr)
{
  auto size = GetShapeSize(shape);
  std::vector<uint16_t> resultData(size, 0);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                         *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
  for (int64_t i = 0; i < size && i < 10; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, Bf16ToFloat(resultData[i]));
  }
}

int Init(int32_t deviceId, aclrtContext* context, aclrtStream* stream)
{
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateContext(context, deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateContext failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetCurrentContext(*context);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetCurrentContext failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
  auto size = GetShapeSize(shape) * sizeof(T);
  if (size > 0) {
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
  } else {
    *deviceAddr = nullptr;
  }

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

std::vector<uint16_t> MakeBf16Data(int64_t size, float value)
{
  std::vector<uint16_t> data(static_cast<size_t>(size), FloatToBf16(value));
  return data;
}

std::vector<uint8_t> MakeFp8Data(int64_t size, uint8_t value)
{
  std::vector<uint8_t> data(static_cast<size_t>(size), value);
  return data;
}

}  // namespace

int main()
{
  int32_t deviceId = 0;
  aclrtContext context = nullptr;
  aclrtStream stream = nullptr;
  auto ret = Init(deviceId, &context, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  int64_t B = 1;
  int64_t S1 = 1;
  int64_t S2 = 1024;
  int64_t N1 = 64;
  int64_t N2 = 1;
  int64_t D = 512;
  int64_t K = 512;
  int64_t oriBlockSize = 128;
  int64_t cmpBlockSize = 128;
  int64_t s2Act = 1024;
  int64_t cmpRatio = 4;
  int64_t oriWinLeft = 127;
  int64_t oriWinRight = 0;
  int64_t oriMaskMode = 4;
  int64_t cmpMaskMode = 3;
  int64_t quantMode = 1;
  int64_t ropeHeadDim = 64;
  int64_t tileSize = 64;
  double softmaxScale = 1.0 / sqrt(static_cast<double>(D));

  int64_t nopeHeadDim = D - ropeHeadDim;
  int64_t quantScaleHeadDim = (nopeHeadDim + tileSize - 1) / tileSize;
  int64_t kvD = nopeHeadDim + ropeHeadDim * 2 + quantScaleHeadDim * 2 + 18;

  int64_t T1 = B * S1;
  int64_t cmpKvLen = s2Act / cmpRatio;
  int64_t oriBlockNum = ((s2Act + oriBlockSize - 1) / oriBlockSize) * B;
  int64_t cmpBlockNum = ((cmpKvLen + cmpBlockSize - 1) / cmpBlockSize) * B;

  std::vector<int64_t> qShape = {T1, N1, D};
  std::vector<int64_t> oriKvShape = {oriBlockNum, oriBlockSize, N2, kvD};
  std::vector<int64_t> cmpKvShape = {cmpBlockNum, cmpBlockSize, N2, kvD};
  std::vector<int64_t> cmpSparseIndicesShape = {T1, N2, K};
  std::vector<int64_t> oriBlockTableShape = {B, (s2Act + oriBlockSize - 1) / oriBlockSize};
  std::vector<int64_t> cmpBlockTableShape = {B, (cmpKvLen + cmpBlockSize - 1) / cmpBlockSize};
  std::vector<int64_t> cuSeqLensQShape = {B + 1};
  std::vector<int64_t> seqUsedOriKvShape = {B};
  std::vector<int64_t> seqUsedCmpKvShape = {B};
  std::vector<int64_t> cmpResidualKvShape = {B};
  std::vector<int64_t> sinksShape = {N1};
  uint32_t aicNum = 0;
  uint32_t aivNum = 0;
  if (aclrtGetResInCurrentThread(ACL_RT_DEV_RES_CUBE_CORE, &aicNum) != ACL_SUCCESS ||
      aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &aivNum) != ACL_SUCCESS) {
      return ACL_ERROR_INVALID_PARAM;
  }
  constexpr int64_t metadataAlignment = 1024;
  const int64_t elements = 9LL * aicNum + 8LL * aivNum;
  std::vector<int64_t> metadataShape = {(elements + metadataAlignment - 1) / metadataAlignment * metadataAlignment};
  std::vector<int64_t> attnOutShape = {T1, N1, D};
  std::vector<int64_t> softmaxLseShape = {N2, T1, N1 / N2};
  std::vector<int64_t> emptyShape = {0};

  void* qDeviceAddr = nullptr;
  void* oriKvDeviceAddr = nullptr;
  void* cmpKvDeviceAddr = nullptr;
  void* cmpSparseIndicesDeviceAddr = nullptr;
  void* oriBlockTableDeviceAddr = nullptr;
  void* cmpBlockTableDeviceAddr = nullptr;
  void* cuSeqLensQDeviceAddr = nullptr;
  void* cuSeqLensOriKvDeviceAddr = nullptr;
  void* cuSeqLensCmpKvDeviceAddr = nullptr;
  void* seqUsedQDeviceAddr = nullptr;
  void* seqUsedOriKvDeviceAddr = nullptr;
  void* seqUsedCmpKvDeviceAddr = nullptr;
  void* cmpResidualKvDeviceAddr = nullptr;
  void* sinksDeviceAddr = nullptr;
  void* metadataDeviceAddr = nullptr;
  void* attnOutDeviceAddr = nullptr;
  void* softmaxLseDeviceAddr = nullptr;

  aclTensor* q = nullptr;
  aclTensor* oriKv = nullptr;
  aclTensor* cmpKv = nullptr;
  aclTensor* cmpSparseIndices = nullptr;
  aclTensor* oriBlockTable = nullptr;
  aclTensor* cmpBlockTable = nullptr;
  aclTensor* cuSeqLensQ = nullptr;
  aclTensor* cuSeqLensOriKv = nullptr;
  aclTensor* cuSeqLensCmpKv = nullptr;
  aclTensor* seqUsedQ = nullptr;
  aclTensor* seqUsedOriKv = nullptr;
  aclTensor* seqUsedCmpKv = nullptr;
  aclTensor* cmpResidualKv = nullptr;
  aclTensor* sinks = nullptr;
  aclTensor* metadata = nullptr;
  aclTensor* attnOut = nullptr;
  aclTensor* softmaxLse = nullptr;

  int64_t qSize = GetShapeSize(qShape);
  int64_t oriKvSize = GetShapeSize(oriKvShape);
  int64_t cmpKvSize = GetShapeSize(cmpKvShape);
  int64_t cmpSparseIndicesSize = GetShapeSize(cmpSparseIndicesShape);
  int64_t oriBlockTableSize = GetShapeSize(oriBlockTableShape);
  int64_t cmpBlockTableSize = GetShapeSize(cmpBlockTableShape);
  int64_t attnOutSize = GetShapeSize(attnOutShape);
  int64_t softmaxLseSize = GetShapeSize(softmaxLseShape);

  std::vector<uint16_t> qHostData = MakeBf16Data(qSize, 1.0f);
  std::vector<uint8_t> oriKvHostData = MakeFp8Data(oriKvSize, 0x38);
  std::vector<uint8_t> cmpKvHostData = MakeFp8Data(cmpKvSize, 0x38);
  std::vector<int32_t> cmpSparseIndicesHostData(cmpSparseIndicesSize);
  std::vector<int32_t> oriBlockTableHostData(oriBlockTableSize);
  std::iota(oriBlockTableHostData.begin(), oriBlockTableHostData.end(), 0);
  std::vector<int32_t> cmpBlockTableHostData(cmpBlockTableSize);
  std::iota(cmpBlockTableHostData.begin(), cmpBlockTableHostData.end(), 0);
  std::vector<int32_t> cuSeqLensQHostData(B + 1);
  for (int64_t i = 0; i <= B; i++) {
    cuSeqLensQHostData[i] = static_cast<int32_t>(i * S1);
  }
  std::vector<int32_t> emptyHostData;
  std::vector<int32_t> seqUsedOriKvHostData(B, static_cast<int32_t>(s2Act));
  std::vector<int32_t> seqUsedCmpKvHostData(B, static_cast<int32_t>(cmpKvLen));
  std::vector<int32_t> cmpResidualKvHostData(B);
  for (int64_t i = 0; i < B; i++) {
    cmpResidualKvHostData[i] = seqUsedOriKvHostData[i] % static_cast<int32_t>(cmpRatio);
  }
  std::vector<float> sinksHostData(N1, 1.0f);
  std::vector<int32_t> metadataHostData(metadataShape[0], 0);
  std::vector<uint16_t> attnOutHostData = MakeBf16Data(attnOutSize, 0.0f);
  std::vector<float> softmaxLseHostData(softmaxLseSize, 0.0f);

  std::mt19937 gen(42);
  for (int64_t t = 0; t < T1; t++) {
    for (int64_t n = 0; n < N2; n++) {
      for (int64_t k = 0; k < K; k++) {
        cmpSparseIndicesHostData[t * N2 * K + n * K + k] = static_cast<int32_t>(gen() % cmpKvLen);
      }
    }
  }

  ret = CreateAclTensor(qHostData, qShape, &qDeviceAddr, aclDataType::ACL_BF16, &q);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(oriKvHostData, oriKvShape, &oriKvDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &oriKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cmpKvHostData, cmpKvShape, &cmpKvDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &cmpKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cmpSparseIndicesHostData, cmpSparseIndicesShape, &cmpSparseIndicesDeviceAddr,
                        aclDataType::ACL_INT32, &cmpSparseIndices);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(oriBlockTableHostData, oriBlockTableShape, &oriBlockTableDeviceAddr, aclDataType::ACL_INT32,
                        &oriBlockTable);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cmpBlockTableHostData, cmpBlockTableShape, &cmpBlockTableDeviceAddr, aclDataType::ACL_INT32,
                        &cmpBlockTable);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cuSeqLensQHostData, cuSeqLensQShape, &cuSeqLensQDeviceAddr, aclDataType::ACL_INT32, &cuSeqLensQ);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(emptyHostData, emptyShape, &cuSeqLensOriKvDeviceAddr, aclDataType::ACL_INT32, &cuSeqLensOriKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(emptyHostData, emptyShape, &cuSeqLensCmpKvDeviceAddr, aclDataType::ACL_INT32, &cuSeqLensCmpKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(emptyHostData, emptyShape, &seqUsedQDeviceAddr, aclDataType::ACL_INT32, &seqUsedQ);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(seqUsedOriKvHostData, seqUsedOriKvShape, &seqUsedOriKvDeviceAddr, aclDataType::ACL_INT32, &seqUsedOriKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(seqUsedCmpKvHostData, seqUsedCmpKvShape, &seqUsedCmpKvDeviceAddr, aclDataType::ACL_INT32, &seqUsedCmpKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cmpResidualKvHostData, cmpResidualKvShape, &cmpResidualKvDeviceAddr, aclDataType::ACL_INT32, &cmpResidualKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(sinksHostData, sinksShape, &sinksDeviceAddr, aclDataType::ACL_FLOAT, &sinks);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(metadataHostData, metadataShape, &metadataDeviceAddr, aclDataType::ACL_INT32, &metadata);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(attnOutHostData, attnOutShape, &attnOutDeviceAddr, aclDataType::ACL_BF16, &attnOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(softmaxLseHostData, softmaxLseShape, &softmaxLseDeviceAddr, aclDataType::ACL_FLOAT, &softmaxLse);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  char layoutQ[] = "TND";
  char layoutKv[] = "PA_BBND";

  uint64_t metadataWorkspaceSize = 0;
  aclOpExecutor* metadataExecutor = nullptr;

  ret = aclnnMixedQuantSparseFlashMlaMetadataGetWorkspaceSize(
      cuSeqLensQ, cuSeqLensOriKv, cuSeqLensCmpKv,
      seqUsedQ, seqUsedOriKv, seqUsedCmpKv,
      cmpResidualKv, nullptr, nullptr,
      N1, N2, D, quantMode, B,
      S1, S2, cmpKvLen,
      0, K, ropeHeadDim,
      cmpRatio, oriMaskMode, cmpMaskMode,
      oriWinLeft, oriWinRight,
      layoutQ, layoutKv,
      true, true,
      metadata,
      &metadataWorkspaceSize, &metadataExecutor);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnMixedQuantSparseFlashMlaMetadataGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* metadataWorkspaceAddr = nullptr;
  if (metadataWorkspaceSize > 0) {
    ret = aclrtMalloc(&metadataWorkspaceAddr, metadataWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate metadata workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnMixedQuantSparseFlashMlaMetadata(metadataWorkspaceAddr, metadataWorkspaceSize, metadataExecutor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMixedQuantSparseFlashMlaMetadata failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream after metadata failed. ERROR: %d\n", ret); return ret);

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;

  ret = aclnnMixedQuantSparseFlashMlaGetWorkspaceSize(
      q, oriKv, cmpKv,
      nullptr, cmpSparseIndices,
      oriBlockTable, cmpBlockTable,
      cuSeqLensQ, nullptr, nullptr,
      nullptr, seqUsedOriKv, seqUsedCmpKv,
      cmpResidualKv, nullptr, nullptr,
      sinks, metadata,
      quantMode, ropeHeadDim,
      softmaxScale, cmpRatio,
      oriMaskMode, cmpMaskMode,
      oriWinLeft, oriWinRight,
      layoutQ, layoutKv,
      1, false,
      attnOut, softmaxLse,
      &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMixedQuantSparseFlashMlaGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }

  ret = aclnnMixedQuantSparseFlashMla(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMixedQuantSparseFlashMla failed. ERROR: %d\n", ret); return ret);

  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  PrintOutResult(attnOutShape, &attnOutDeviceAddr);

  aclDestroyTensor(q);
  aclDestroyTensor(oriKv);
  aclDestroyTensor(cmpKv);
  aclDestroyTensor(cmpSparseIndices);
  aclDestroyTensor(oriBlockTable);
  aclDestroyTensor(cmpBlockTable);
  aclDestroyTensor(cuSeqLensQ);
  aclDestroyTensor(cuSeqLensOriKv);
  aclDestroyTensor(cuSeqLensCmpKv);
  aclDestroyTensor(seqUsedQ);
  aclDestroyTensor(seqUsedOriKv);
  aclDestroyTensor(seqUsedCmpKv);
  aclDestroyTensor(cmpResidualKv);
  aclDestroyTensor(sinks);
  aclDestroyTensor(metadata);
  aclDestroyTensor(attnOut);
  aclDestroyTensor(softmaxLse);

  aclrtFree(qDeviceAddr);
  aclrtFree(oriKvDeviceAddr);
  aclrtFree(cmpKvDeviceAddr);
  aclrtFree(cmpSparseIndicesDeviceAddr);
  aclrtFree(oriBlockTableDeviceAddr);
  aclrtFree(cmpBlockTableDeviceAddr);
  if (cuSeqLensQDeviceAddr != nullptr) {
    aclrtFree(cuSeqLensQDeviceAddr);
  }
  if (cuSeqLensOriKvDeviceAddr != nullptr) {
    aclrtFree(cuSeqLensOriKvDeviceAddr);
  }
  if (cuSeqLensCmpKvDeviceAddr != nullptr) {
    aclrtFree(cuSeqLensCmpKvDeviceAddr);
  }
  if (seqUsedQDeviceAddr != nullptr) {
    aclrtFree(seqUsedQDeviceAddr);
  }
  if (seqUsedOriKvDeviceAddr != nullptr) {
    aclrtFree(seqUsedOriKvDeviceAddr);
  }
  if (seqUsedCmpKvDeviceAddr != nullptr) {
    aclrtFree(seqUsedCmpKvDeviceAddr);
  }
  if (cmpResidualKvDeviceAddr != nullptr) {
    aclrtFree(cmpResidualKvDeviceAddr);
  }
  aclrtFree(sinksDeviceAddr);
  aclrtFree(metadataDeviceAddr);
  aclrtFree(attnOutDeviceAddr);
  aclrtFree(softmaxLseDeviceAddr);
  if (metadataWorkspaceSize > 0) {
    aclrtFree(metadataWorkspaceAddr);
  }
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtDestroyContext(context);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
```
