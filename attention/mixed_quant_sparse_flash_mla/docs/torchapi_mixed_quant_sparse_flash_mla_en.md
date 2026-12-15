# mixed_quant_sparse_flash_mla

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T11:29:18.862Z -->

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
  `mixed_quant_sparse_flash_mla` is an extended `torch` API of `cann_ops_transformer`, used to call the `MixedQuantSparseFlashMla` operator to perform MLA (Multi-head Latent Attention) computation in quantization and sparse use cases, unifying training and inference. The operator has three typical use cases.

  - **SWA (Sliding Window Attention)**: Passes in only `ori_kv` to perform sliding window attention on the original KV.
  - **CSA (Compressed Sparse Attention)**: Passes in `ori_kv`, `cmp_kv`, and `cmp_sparse_indices` to perform attention on both the original KV window and the compressed KV selected by topK.
  - **HCA (Heavily Compressed Attention)**: Both `ori_kv` and `cmp_kv` are passed in, and attention is computed on both the raw KV window and the continuously compressed KV segments.

  <!-- npu="A3,910b" id10 -->
  <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: TurboQuant TQ4 is supported. It is enabled through the existing quantization mode parameter `quant_mode=3`, and only the CSA path is supported. The DeepSeek V4 framework currently enables this capability only for C4 compressed KV.

  <term>Atlas A2 products</term> and <term>Atlas A3 products</term> newly support the INT8 CSA use case. For details, see [INT8 CSA Usage](#int8-csa-usage). The original `quant_mode=1/2` FP8 record descriptions apply to <term>Ascend 950PR&950DT products</term>. The type combinations and storage protocol of the newly added INT8 use case are defined in that section.
  <!-- end id10 -->

  <!-- npu="950" id11 -->
  <term>Ascend 950PR&950DT products</term> support quantization modes `quant_mode=1/2` and `quant_mode=4`.
  <!-- end id11 -->

  <!-- npu="A3,910b" id12 -->
  For the KV data types, storage layout, and codebook conventions of TurboQuant TQ4, see the `quant_mode` parameter description. Compared with 1 kilobyte (1 KB) of 512-dimensional BFLOAT16 data, the payload of a single quantized token is reduced by approximately 74.8% (approximately 3.97x compression). The benefit for the entire KV cache must also account for the unquantized parts, physical page stride, and alignment overhead, and cannot be estimated directly using this ratio.
  <!-- end id12 -->

  `mixed_quant_sparse_flash_mla_metadata` provides the core splitting information for `mixed_quant_sparse_flash_mla` and is generated before the main operator is executed. In the current version, this metadata must be passed in to the main operator. The typical call flow is as follows:

  1. Prepare the corresponding inputs based on the use case.
  2. Call `mixed_quant_sparse_flash_mla_metadata` to generate `metadata`, which is passed in as an input parameter of `mixed_quant_sparse_flash_mla`.
  3. Call `mixed_quant_sparse_flash_mla` to generate the computation result.

- Formula:

  mixed_quant_sparse_flash_mla uses MLA to compute sparse attention on KV-shared inputs. The input KV is selectively compressed and quantized. The attention weights are then obtained by applying Softmax to the Query and the concatenated KV computation result.

  The MLA formula is generally defined as follows, where $\tilde{K}=\tilde{V}$ is the KV actually participating in the computation, controlled by input parameters. It consists of the sliding window part of `ori_kv` and the compressed part of `cmp_kv`. The range of the KV actually participating in the computation is determined by `cmp_ratio`, `ori_mask_mode`, `cmp_mask_mode`, `ori_win_left`, `ori_win_right`, and `cmp_sparse_indices`.

  $$
  O = \text{softmax}(Q @ \tilde{K}^T \cdot \text{softmax\_scale}) @  \tilde{V}
  $$

## Function Prototype

Before calling the mixed_quant_sparse_flash_mla API, call the prerequisite API mixed_quant_sparse_flash_mla_metadata first.

```python
torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    quant_mode,
    *,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    batch_size=0,
    max_seqlen_q=0,
    max_seqlen_ori_kv=0,
    max_seqlen_cmp_kv=0,
    ori_topk=0,
    cmp_topk=0,
    rope_head_dim=64,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
    has_ori_kv=True,
    has_cmp_kv=True
) -> Tensor
```

```python
torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla(
    q,
    quant_mode,
    *,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_ori_kv=None,
    cu_seqlens_cmp_kv=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    cmp_residual_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    rope_head_dim=64,
    softmax_scale=1.0,
    cmp_ratio=1,
    ori_mask_mode=0,
    cmp_mask_mode=0,
    ori_win_left=-1,
    ori_win_right=-1,
    layout_q="BSND",
    layout_kv="BSND",
    topk_value_mode=1,
    return_softmax_lse=False,
    key_dtype=None,
    value_dtype=None
) -> (Tensor, Tensor)
```

## Parameters

For A2/A3 INT8 CSA, the Metadata API must receive `quant_mode=1` and the same layouts, lengths, and attributes as the main operator. The FP8 packing descriptions below refer to Ascend 950PR&950DT products.

### Common Field Definitions

|    Name    |                            Meaning                            |
| :---------: | :---------------------------------------------------------: |
|      b      |      Batch size of input samples.                |
|     q_s     |      Sequence length of the input q.      |
|    ori_kv_s    |  Sequence length of the input ori_kv.  |
|    cmp_kv_s    |  Sequence length of the input cmp_kv.  |
|     q_n     |        Number of heads of the input q.        |
|    kv_n    |    Number of heads of the input ori_kv/cmp_kv.    |
|      q_d      |          Attention head dimension of the input q.         |
|      kv_d      |          Attention head dimension of the input ori_kv/cmp_kv.         |
|     q_t     |          Sum of sequence lengths of all batches of the input q.          |
|     ori_kv_t    |          Sum of sequence lengths of all batches of the input ori_kv.          |
|     cmp_kv_t    |          Sum of sequence lengths of all batches of the input cmp_kv.          |
|      ori_kv_k      |           Number of tokens selected by topK in the input ori_sparse_indices.         |
|      cmp_kv_k      |           Number of tokens selected by topK in the input cmp_sparse_indices.         |
|      ori_kv_s_max      |           Maximum sequence length of the input ori_kv.         |
|      cmp_kv_s_max      |           Maximum sequence length of the input cmp_kv.         |
|      ori_kv_block_size      |           Block size of the input ori_kv in PagedAttention use cases.         |
|      cmp_kv_block_size      |           Block size of the input cmp_kv in PagedAttention use cases.         |
|      ori_kv_block_nums      |           Number of blocks of the input ori_kv in PagedAttention use cases.         |
|      cmp_kv_block_nums      |           Number of blocks of the input cmp_kv in PagedAttention use cases.         |

### mixed_quant_sparse_flash_mla_metadata

| Name | Type | Type | Description | data type | data format | Dimensions |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| num_heads_q | int | Required | Indicates the number of q heads. | int32 | - | -
| num_heads_kv | int | Required | Indicates the number of ori_kv/cmp_kv heads. | int32 | - | -
| head_dim | int | Required | Indicates the dimension of each attention head. | int32 | - | -
| quant_mode | int | Required | Quantization mode. Supported values are 1, 2, 3, and 4. Mode 3 is the TurboQuant path with fused TQ4 dequantization. See Constraints for product support. | int32 | - | - |
| cu_seqlens_q | tensor | Optional | Indicates the cumulative sequence lengths of variable-length sequences for input q. | int32 | ND | <ul><li>(b+1,)</li></ul>
| cu_seqlens_ori_kv | tensor | Optional | Indicates the cumulative sequence lengths of variable-length sequences for input ori_kv. | int32 | ND | <ul><li>(b+1,)</li></ul>
| cu_seqlens_cmp_kv | tensor | Optional | Indicates the cumulative sequence lengths of variable-length sequences for input cmp_kv. | int32 | ND | <ul><li>(b+1,)</li></ul>
| seqused_q | tensor | Optional | Indicates the sequence lengths actually participating in computation in each batch of input q. | int32 | ND | <ul><li>(b,)</li></ul>
| seqused_ori_kv | tensor | Optional | Indicates the sequence lengths actually participating in computation in each batch of input ori_kv. | int32 | ND | <ul><li>(b,)</li></ul>
| seqused_cmp_kv | tensor | Optional | Indicates the sequence lengths actually participating in computation in each batch of input cmp_kv. | int32 | ND | <ul><li>(b,)</li></ul>
| cmp_residual_kv | tensor | Optional | Indicates the remainder of the compressed sequence length of cmp_kv in each batch. | int32 | ND | <ul><li>(b,)</li></ul>
| ori_topk_length | tensor | Optional | Indicates the lengths of ori_sparse_indices actually participating in computation. | int32 | ND | <ul><li>(b, q_s, kv_n)</li><li>(q_t, kv_n)</li></ul>
| cmp_topk_length | tensor | Optional | Indicates the lengths of cmp_sparse_indices actually participating in computation. | int32 | ND | <ul><li>(b, q_s, kv_n)</li><li>(q_t, kv_n)</li></ul>
| batch_size | int | Optional | Indicates the batch size. | int32 | - | -
| max_seqlen_q | int | Optional | Indicates the maximum sequence length of query q. | int32 | - | -
| max_seqlen_ori_kv | int | Optional | Indicates the maximum sequence length of ori_kv. | int32 | - | -
| max_seqlen_cmp_kv | int | Optional | Indicates the maximum sequence length of cmp_kv. | int32 | - | -
| ori_topk | int | Optional | Indicates the number of key sparse tokens selected from ori_kv. 0 indicates a non-sparse use case. The default value is 0. | int32 | - | -
| cmp_topk | int | Optional | Indicates the number of key sparse tokens selected from cmp_kv. 0 indicates a non-sparse use case. The default value is 0. | int32 | - | -
| rope_head_dim | int | Optional | Indicates the dimension of the rope head. The default value is 64. | int32 | - | -
| cmp_ratio | int | Optional | Indicates the compression ratio of cmp_kv. The default value is 1. | int32 | - | -
| ori_mask_mode | int | Optional | Indicates the mask mode for the computation between q and ori_kv. 0: No mask. 3: rightDownCausal mode. 4: sliding window mode. The default value is 0. | int32 | - | -
| cmp_mask_mode | int | Optional | Indicates the mask mode for the computation between q and cmp_kv. 0: No mask. 3: rightDownCausal mode. The default value is 0. | int32 | - | -
| ori_win_left | int | Optional | Indicates the number of past tokens involved in the computation between q and ori_kv. -1 represents infinity, that is, all tokens participate in the computation. The default value is -1. | int32 | - | -
| ori_win_right | int | Optional | Indicates the number of future tokens involved in the computation between q and ori_kv. -1 represents infinity, that is, all tokens participate in the computation. The default value is -1. | int32 | - | -
| layout_q | string | Optional | Indicates the layout format of input q. Supports BSND and TND. The default value is BSND. | string | - | -
| layout_kv | string | Optional | Indicates the layout format of input ori_kv/cmp_kv. Supports BSND, TND, and PA_BBND. The default value is BSND. | string | - | -
| has_ori_kv | bool | Optional | Indicates whether ori_kv exists. The default value is True. | bool | - | -
| has_cmp_kv | bool | Optional | Indicates whether cmp_kv exists. The default value is True. | bool | - | -

### mixed_quant_sparse_flash_mla

| Name | Type | Type | Description | data type | data format | Dimension |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| q | tensor | Required | Represents q in the formula. | float16, bfloat16 | ND | <ul><li>(b, q_s, q_n, q_d)</li><li>(q_t, q_n, q_d)</li></ul>
| quant_mode | int | Required | Represents the quantization mode. For INT8 CSA on Atlas A2 and Atlas A3, use `quant_mode=1` and the 608-byte INT8 record described in [INT8 CSA Usage](#int8-csa-usage). A2/A3 TurboQuant uses mode 3. On Ascend 950PR&950DT, the main operator supports modes 1, 2, and 4. When quant_mode is 1, the quantized KV is concatenated in the following order: rope (64, bfloat16), nope (448, float8_e4m3fn), scale (7, bfloat16), and pad (18B). When quant_mode is 2, the quantized KV is concatenated in the following order: nope (448, float8_e4m3fn), rope (64, bfloat16), scale (7, float8_e8m0), and pad (1B). For modes 1 and 2 on Ascend 950PR&950DT, UINT8 and FLOAT8_E4M3FN storage views preserve the underlying byte content. A2/A3 INT8 CSA uses signed INT8 numeric payloads. Mode 4 uses BFLOAT16 q, FP8 E4M3FN ori_kv, and FP4 E2M1 cmp_kv. Both packed KV inputs are passed as UINT8. Each token stores nope (448 values), rope (64 values), and BFLOAT16 scales in that order. For ori_kv, nope and rope use FP8 E4M3FN in groups of 32 values, with 512 bytes of quantized data and 16 BFLOAT16 scales, so kv_d=544. For cmp_kv, nope and rope use FP4 E2M1 in groups of 16 values, with 256 bytes of quantized data and 32 BFLOAT16 scales, so kv_d=320. Each FP4 byte stores the even-indexed value in its low four bits and the odd-indexed value in its high four bits. | int32 | - | -
| ori_kv | tensor | Optional | Original KV shared by Key and Value. A2/A3 INT8 CSA requires torch.int8 records with kv_d=608. Mode 1 supports `int8` and `fp8_e4m3`. Mode 2 uses `fp8_e4m3`. Mode 3 requires ori_kv to have the same dtype as q and `kv_d=512`. For `quant_mode=4`, ori_kv stores `float8_e4m3` records in a `uint8` tensor with `kv_d=544`. | fp8_e4m3, float16, bfloat16, int8, uint8 | ND | <ul><li>(b, ori_kv_s, kv_n, kv_d)</li><li>(ori_kv_t, kv_n, kv_d)</li><li>(ori_kv_block_nums, ori_kv_block_size, kv_n, kv_d)</li></ul>
| cmp_kv | tensor | Optional | Compressed KV. Mode 1 supports `int8` and `fp8_e4m3`. Mode 2 uses `fp8_e4m3`. Mode 3 requires `uint8` TQ4 records with `kv_d=258`. For `quant_mode=4`, cmp_kv stores `fp4_e2m1` values in a `uint8` tensor with `kv_d=320`. | fp8_e4m3, uint8, int8 | ND | <ul><li>(b, cmp_kv_s, kv_n, kv_d)</li><li>(cmp_kv_t, kv_n, kv_d)</li><li>(cmp_kv_block_nums, cmp_kv_block_size, kv_n, kv_d)</li></ul>
| ori_sparse_indices | tensor | Optional | Represents the topK indices of the original KV. -1 is filled at invalid positions. | int32 | ND | <ul><li>(q_t, kv_n, ori_kv_k)</li><li>(b, q_s, kv_n, ori_kv_k)</li></ul>
| cmp_sparse_indices | tensor | Optional | Represents the topK indices of the compressed KV. -1 is filled at invalid positions. | int32 | ND | <ul><li>(q_t, kv_n, cmp_kv_k)</li><li>(b, q_s, kv_n, cmp_kv_k)</li></ul>
| ori_block_table | tensor | Optional | Represents the block mapping table used by ori_kv in the PagedAttention use case. | int32 | ND | <ul><li>(b, ceil(ori_kv_s_max/ori_kv_block_size))</li></ul>
| cmp_block_table | tensor | Optional | Represents the block mapping table used by cmp_kv in the PagedAttention use case. | int32 | ND | <ul><li>(b, ceil(cmp_kv_s_max/cmp_kv_block_size))</li></ul>
| cu_seqlens_q | tensor | Optional | Represents the cumulative sequence lengths for processing the variable-length sequences of input q. | int32 | ND | <ul><li>(b+1,)</li></ul>
| cu_seqlens_ori_kv | tensor | Optional | Represents the cumulative sequence lengths for processing the variable-length sequences of input ori_kv. | int32 | ND | <ul><li>(b+1,)</li></ul>
| cu_seqlens_cmp_kv | tensor | Optional | Represents the cumulative sequence lengths for processing the variable-length sequences of input cmp_kv. | int32 | ND | <ul><li>(b+1,)</li></ul>
| seqused_q | tensor | Optional | Represents the sequence length actually participating in computation for each batch of input q. | int32 | ND | <ul><li>(b,)</li></ul>
| seqused_ori_kv | tensor | Optional | Represents the sequence length actually participating in computation for each batch of input ori_kv. | int32 | ND | <ul><li>(b,)</li></ul>
| seqused_cmp_kv | tensor | Optional | Represents the sequence length actually participating in computation for each batch of input cmp_kv. | int32 | ND | <ul><li>(b,)</li></ul>
| cmp_residual_kv | tensor | Optional | Represents the remainder of the sequence length of cmp_kv after compression in each batch. For `quant_mode=1/2`, this parameter is required when `cmp_mask_mode=3` and `cmp_ratio!=1` and must be omitted when `cmp_mask_mode=0` or `cmp_ratio=1`. | int32 | ND | <ul><li>(b,)</li></ul>
| ori_topk_length | tensor | Optional | Represents the length of ori_sparse_indices actually participating in computation. | int32 | ND | <ul><li>(b, q_s, kv_n)</li><li>(q_t, kv_n)</li></ul>
| cmp_topk_length | tensor | Optional | Represents the length of cmp_sparse_indices actually participating in computation. | int32 | ND | <ul><li>(b, q_s, kv_n)</li><li>(q_t, kv_n)</li></ul>
| sinks | tensor | Optional | Learnable virtual offset for each attention head, used to stabilize long-text inference. Required for `quant_mode=1/2/3` and optional for `quant_mode=4`. | float32 | ND | <ul><li>(q_n,)</li></ul> |
| metadata | tensor | Optional | The default value is `None`. Before calling the main operator, generate the core partitioning information with `mixed_quant_sparse_flash_mla_metadata` using the same `quant_mode` and other input attributes. Pass the resulting tensor as `metadata`. | int32 | ND | <ul><li>(ceil((9 × AIC + 8 × AIV) / 1024) × 1024,)</li></ul> |
| rope_head_dim | int | Optional | Represents the dimension of the rope head. The default value is 64. | int32 | - | -
| softmax_scale | float | Optional | Represents the scaling factor that can be explicitly set. The default value is 1.0. | float32 | - | -
| cmp_ratio | int | Optional | Represents the compression ratio of cmp_kv relative to the KV length before compression. It can restore the KV length before compression used by the cmp-side mask. The default value is 1, and the value range is 1-128.| int32 | - | -
| ori_mask_mode | int | Optional | Represents the mask mode for computation between q and ori_kv. 0: No mask. 3: rightDownCausal mode. 4: sliding window mode. The default value is 0. | int32 | - | -
| cmp_mask_mode | int | Optional | Represents the mask mode for computation between q and cmp_kv. 0: No mask. 3: rightDownCausal mode. The default value is 0. | int32 | - | -
| ori_win_left | int | Optional | Represents the number of historical tokens that q computes against in the computation between q and ori_kv. -1 represents infinity, meaning all tokens participate in computation. The default value is -1. | int32 | - | -
| ori_win_right | int | Optional | Represents the number of future tokens that q computes against in the computation between q and ori_kv. -1 represents infinity, meaning all tokens participate in computation. The default value is -1. | int32 | - | -
| layout_q | string | Optional | Represents the layout format of input q. Supports BSND and TND. The default value is BSND. | string | - | -
| layout_kv | string | Optional | Represents the layout format of input ori_kv/cmp_kv. Supports BSND, TND, and PA_BBND. The default value is BSND. | string | - | -
| topk_value_mode | int | Optional | Represents the value mode of topK indices. The default value is 1. | int32 | - | -
| return_softmax_lse | bool | Optional | Represents whether to return the lse result of softmax. The default value is False. | bool | - | -
| key_dtype | int | Optional | Compatibility parameter. The default value is None. The current KV data type is determined by quant_mode. | int64 | - | -
| value_dtype | int | Optional | Compatibility parameter. The default value is None. The current KV data type is determined by quant_mode. | int64 | - | -

## Return Values

### mixed_quant_sparse_flash_mla_metadata

| Name | Type | Type | Description | data type | data format | Dimensions |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| metadata | tensor | Required | Core splitting information of mixed_quant_sparse_flash_mla. | int32 | ND | <ul><li>(ceil((9 × AIC + 8 × AIV) / 1024) × 1024,)</li></ul>

### mixed_quant_sparse_flash_mla

| Name | Type | Type | Description | Data Type | Data Format | Dimensions |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| attention_out | tensor | Required | Computation output of mixed_quant_sparse_flash_mla. | float16, bfloat16 | ND | <ul><li>(b, q_s, q_n, q_d)</li><li>(q_t, q_n, q_d)</li></ul>
| softmax_lse | tensor | Optional | First, softmax_max is obtained by taking the max of the query × key result. Then, softmax_sum is obtained by subtracting softmax_max from the query × key result, taking exp, and summing. Finally, the result is obtained by taking the log of softmax_sum and adding softmax_max. | float32 | ND | <ul><li>(b, kv_n, q_s, q_n/kv_n)</li><li>(kv_n, q_t, q_n/kv_n)</li></ul>

## Constraints

For A2/A3 INT8 CSA, use [INT8 CSA Usage](#int8-csa-usage) for data types, packing, required inputs, and supported combinations. For A2/A3 TurboQuant, see [TurboQuant Parameter Constraints](../README_en.md#turboquant-parameter-constraints).

- Declaration
  - Inputs such as cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv, cmp_residual_kv, ori_block_table, and cmp_block_table are tensors. Because the operator cannot obtain the specific values of the tensors in the Tiling phase, tiling does not validate the values. You must ensure their correctness. If invalid values are passed in for the preceding parameters, undefined behavior is triggered (accuracy issues, program crashes caused by illegal memory access, etc.).
  - The input parameters of mixed_quant_sparse_flash_mla_metadata and mixed_quant_sparse_flash_mla must be consistent during the call. The operator is called in two phases through two APIs and cannot perform the validation itself. You must ensure correctness. If the parameters passed to the APIs are inconsistent, undefined behavior occurs (accuracy issues, program crashes caused by illegal memory access, etc.).
  - ori_topk_length and cmp_topk_length indicate the length of ori/cmp sparse_indices that actually participates in the computation. The value cannot be greater than the size of the last dimension of sparse_indices. When seqused_q is passed in, the values of the valid part corresponding to topk_length must be greater than or equal to 0.
  - When ori_mask_mode/cmp_mask_mode is 0, ori_kv_k/cmp_kv_k must be greater than or equal to the maximum value of ori_topk_length/cmp_topk_length.
  - cmp_residual_kv is used with cmp_ratio to restore the KV length before compression. The value of each batch must be less than cmp_ratio, that is, cmp_residual_kv[i] < cmp_ratio. cmp_residual_kv can be passed in only when cmp_mask_mode=3 and cmp_ratio!=1. It cannot be passed in when cmp_mask_mode=0 or cmp_ratio=1.
  - attention_out: tensor type, the output in the formula. float16 and bfloat16 are supported for A2/A3 CSA; bfloat16 is supported for Ascend 950PR&950DT. ND is supported for the data format. Constraint: The shape of this output parameter must be the same as the shape of input parameter q, and the dtype must be the same as that of q.
  - When return_softmax_lse=False, an empty tensor with shape [0] is returned (as a placeholder, carrying no valid data). When return_softmax_lse=True, the float32 log-sum-exp result is returned.
  - For cu_seqlens_q, cu_seqlens_ori_kv, and cu_seqlens_cmp_kv, the first element must be 0, and the sequence must be non-decreasing as a whole, that is, each element is not less than its previous value.
  - When layout_kv is PA_BBND, ori_kv and cmp_kv support non-contiguity on axis 0.
  - For dimensions denoted by the same symbol in the shapes of parameters, the actual values on the corresponding axes must be consistent.

### Product-Differentiated Constraints

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>:
  - Supports only `quant_mode=1/2/4`.
  - For `quant_mode=1/2`, q and attention_out use bfloat16, and ori_kv and cmp_kv use fp8_e4m3.
  - For `quant_mode=1/2`, `topk_value_mode` defaults to 1 and supports 1 and 2.
  - For `quant_mode=4`, q and attention_out use bfloat16. Each supplied KV tensor must have dtype `uint8`. ori_kv stores FP8_E4M3FN data, and cmp_kv stores FP4_E2M1 data.
  - The parameter group constraints below apply to `quant_mode=1/2/4`.
<!-- end id7 -->

<!-- npu="A3,910b" id8 -->
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term>:
  - The INT8 CSA use case is newly supported. For the constraints, see "INT8 CSA Usage" below. The following items are the constraints of the original TurboQuant path.
  - The TurboQuant path with `quant_mode=3` is supported.
  - q and attention_out: `layout_q` is TND. The data type is float16 or bfloat16 and must be consistent. q_n is a multiple of 4 from 4 to 128, q_d is 512, and q_t is allowed to be 0.
  - ori_kv and cmp_kv: both must be passed in, and `layout_kv` is PA_BBND. The data type of ori_kv is consistent with q and kv_d is 512. The data type of cmp_kv is uint8 and kv_d is 258. The block_size of both is a multiple of 16 from 16 to 1024.
  - Sparse and PA parameters: cmp_sparse_indices, ori_block_table, and cmp_block_table must be passed in. The shape of cmp_sparse_indices is (q_t, 1, 512) or (q_t, 1, 1024). ori_sparse_indices, ori_topk_length, and cmp_topk_length are not supported.
  - Sequence parameters: cu_seqlens_q and seqused_ori_kv must be passed in. cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, and seqused_cmp_kv are not supported.
  - Mask and compression parameters: `ori_mask_mode=4`, `cmp_mask_mode=3`, `ori_win_left>=0`, `ori_win_right=0`. `cmp_ratio` supports only 4 or 128. cmp_residual_kv is not supported.
  - topk_value_mode supports only 1.
<!-- end id8 -->

### Feature Parameter Group

|      Feature Parameter Group      |     Parameter Field Name     |
| :-------------------: | :-------------------: |
|      Common Parameter Group      | q, quant_mode, ori_kv, cmp_kv, metadata, rope_head_dim, softmax_scale, layout_q, layout_kv, attention_out |
|      Mask Parameter Group      | ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right |
|   SeqLens Parameter Group   | cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_ori_kv, seqused_cmp_kv |
|   Sparse Compression Parameter Group    | cmp_ratio, cmp_residual_kv, ori_sparse_indices, cmp_sparse_indices, ori_topk_length, cmp_topk_length, topk_value_mode |
| PagedAttention Parameter Group | ori_block_table, cmp_block_table |
|   Sinks Parameter Group   | sinks |
|   SoftmaxLse Parameter Group   | return_softmax_lse, softmax_lse |

### Computation Mode Description

|    Name    |    Parameters Required for Typical Use Cases    |    Parameters Required for Fully Sparse Scenarios    |
| :---------: | :---------------------------------------------------------: | :---------------------------------------------------------: |
|      SWA      | ori_kv | ori_kv, ori_sparse_indices |
|      HCA      | ori_kv, cmp_kv|-|
|      CSA      | ori_kv, cmp_kv, cmp_sparse_indices| ori_kv, ori_sparse_indices, cmp_kv, cmp_sparse_indices|

For `quant_mode=4`, supply at least one of `ori_kv` and `cmp_kv`. Supply the corresponding sparse indices for each KV input.

### Parameter Group Constraints

#### Common Parameter Group

- Handling of empty input parameters:
  - An empty tensor indicates that the shape size of a required input, or an input or output that must be passed in a specific call use case, is 0, that is, any axis is 0.
  - All use cases that trigger an empty tensor are intercepted and an error is reported.

- Validation of q, ori_kv, cmp_kv, and attention_out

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
    <th>Single-Parameter Validation</th>
    <th>Existence Validation</th>
    <th>Consistency Validation</th>
    <th>Feature Cross-Validation</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>q</td>
        <td>            <ul>
                <li>dtype supports bfloat16.</li>
                <li>For <code>quant_mode=4</code>, the query dtype must be <code>bfloat16</code>.</li>
                <li>If layout_q is BSND, the shape of q is (b, q_s, q_n, q_d).</li>
                <li>If layout_q is TND, the shape of q is (q_t, q_n, q_d).</li>
            </ul>
        </td>
        <td>            Must Be Passed In
        </td>
        <td rowspan="4">            <ul>
                <li>q and attention_out must have the same dtype and shape.</li>
                <li>For <code>quant_mode=1/2</code>, ori_kv and cmp_kv must have the same dtype when cmp_kv is supplied. For <code>quant_mode=3</code>, q, ori_kv, and attention_out must have the same dtype, and cmp_kv must be uint8</li>
                <li>If layout_kv is not PA_BBND, layout_q must be the same as layout_kv.</li>
                <li>If layout_kv is PA_BBND, layout_q can be BSND or TND.</li>
            </ul>
        </td>
        <td rowspan="4">            Axis validation:
            <ul>
                <li>b > 0</li>
                <li>q_s > 0</li>
                <li>0 < q_n <= 128</li>
                <li>For <code>quant_mode=4</code>, the number of query heads <code>q_n</code> (N1) must be from 1 to 64</li>
                <li>q_d = 512</li>
                <li>q_t > 0</li>
                <li>ori_kv_s > 0</li>
                <li>cmp_kv_s > 0</li>
                <li>kv_n = 1</li>
                <li>If quant_mode=1, kv_d=608; if quant_mode=2, kv_d=584.</li>
                <li>ori_kv_t > 0</li>
                <li>cmp_kv_t > 0</li>
                <li>ori_kv_block_nums > 0</li>
                <li>cmp_kv_block_nums > 0</li>
                <li>1 <= ori_kv_block_size <= 1024</li>
                <li>1 <= cmp_kv_block_size <= 1024</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>ori_kv</td>
        <td>            <ul>
                <li>Modes 1 and 2 support float8_e4m3fn or uint8. For mode 3, the dtype must match q (float16 or bfloat16)</li>
                <li>For <code>quant_mode=4</code>, the dtype must be <code>uint8</code></li>
                <li>If layout_kv is BSND, the shape of ori_kv is (b, ori_kv_s, kv_n, kv_d).</li>
                <li>If layout_kv is TND, the shape of ori_kv is (ori_kv_t, kv_n, kv_d).</li>
                <li>If layout_kv is PA_BBND, the shape of ori_kv is (ori_kv_block_nums, ori_kv_block_size, kv_n, kv_d).</li>
            </ul>
        </td>
        <td>
            <ul>
                <li>Required in the current version for <code>quant_mode=1/2</code></li>
                <li>For <code>quant_mode=4</code>, supply at least one of <code>ori_kv</code> and <code>cmp_kv</code>. When supplying <code>ori_kv</code>, also supply <code>ori_sparse_indices</code></li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>attention_out</td>
        <td>            <ul>
                <li>dtype supports bfloat16.</li>
                <li>If layout_q is BSND, the shape of attention_out is (b, q_s, q_n, q_d).</li>
                <li>If layout_q is TND, the shape of attention_out is (q_t, q_n, q_d).</li>
            </ul>
        </td>
        <td>            Must Be Passed In
        </td>
    </tr>
    <tr>
        <td>cmp_kv</td>
        <td>            <ul>
                <li>Modes 1 and 2 support float8_e4m3fn or uint8. Mode 3 requires uint8.</li>
                <li>For <code>quant_mode=4</code>, the dtype must be <code>uint8</code>.</li>
                <li>If layout_kv is BSND, the shape of cmp_kv is (b, cmp_kv_s, kv_n, kv_d).</li>
                <li>If layout_kv is TND, the shape of cmp_kv is (cmp_kv_t, kv_n, kv_d).</li>
                <li>If layout_kv is PA_BBND, the shape of cmp_kv is (cmp_kv_block_nums, cmp_kv_block_size, kv_n, kv_d).</li>
            </ul>
        </td>
        <td>Optional. For <code>quant_mode=4</code>, supplying <code>cmp_kv</code> also requires <code>cmp_sparse_indices</code>.</td>
    </tr>
</tbody>
</table>

Layout matching relationship table:
<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 400px">
<col style="width: 400px">
</colgroup>
<thead>
<tr>
    <th>layout_q</th>
    <th>layout_kv</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>BSND</td>
        <td>              <ul>
                        <li>BSND</li>
                        <li>PA_BBND</li>
               </ul>
        </td>
    </tr>
    <tr>
        <td>TND</td>
        <td>              <ul>
                        <li>TND</li>
                        <li>PA_BBND</li>
               </ul>
        </td>
    </tr>
</tbody>
</table>

metadata validation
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
            <th>Single-Parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross-Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>metadata</td>
            <td>                <ul>
                    <li>dtype only supports int32.</li>
                    <li>The shape is dynamically computed by mixed_quant_sparse_flash_mla_metadata.</li>
                </ul>
            </td>
            <td>Must be passed in for the current version.</td>
            <td>None</td>
            <td>If supplied, metadata must match the result generated by mixed_quant_sparse_flash_mla_metadata.</td>
        </tr>
    </tbody>
</table>

#### Mask Parameter Group

<ul>
    <li>ori_mask_mode/cmp_mask_mode=0, full computation mode (default value)</li>
    <li>ori_mask_mode/cmp_mask_mode=3, Causal mode</li>
    <li>ori_mask_mode=4, SlidingWindow mode</li>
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
            <th>Single-Parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross-Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>ori_mask_mode</td>
            <td>                <ul>
                    <li>dtype supports int32.</li>
                    <li>Supports an input range of only 0, 3, and 4. The default value is 0.</li>
                    <li>For <code>quant_mode=4</code>, the value must be <code>0</code>.</li>
                </ul>
            </td>
            <td>                Optional. If not passed, the default value is 0.
            </td>
            <td>                <ul>
                    <li>None</li>
                </ul>
            </td>
            <td>                <ul>
                     <li>In SWA use cases, ori_mask_mode must be 0, 3, or 4.</li>
                 </ul>
             </td>
         </tr>
         <tr>
             <td>cmp_mask_mode</td>
             <td>                 <ul>
                     <li>dtype: int32</li>
                     <li>The supported input range is only 0 and 3. Default value is 0.</li>
                     <li>For <code>quant_mode=4</code>, the value must be <code>0</code>.</li>
                 </ul>
             </td>
             <td>                Optional. If not passed, the default value is 0.
            </td>
             <td>                 <ul>
                     <li>None</li>
                 </ul>
             </td>
             <td>                   <ul>
                              <li>If cmp_kv is not passed, cmp_mask_mode must be 0.</li>
                     </ul>
            </td>
        </tr>
        <tr>
            <td>ori_win_left/ori_win_right</td>
            <td>                <ul>
                    <li>dtype: int32</li>
                    <li>The supported input range is only -1 or a non-negative integer.</li>
                    <li>For <code>quant_mode=4</code>, both <code>ori_win_left</code> and <code>ori_win_right</code> must be <code>-1</code>.</li>
                </ul>
            </td>
            <td>                Optional. If not passed, the default value is -1.
            </td>
            <td>                <ul>
                    None
                </ul>
            </td>
            <td>                <ul>
                      <li>Only when ori_mask_mode is 4 can ori_win_left/ori_win_right be >=0.</li>
                    </ul>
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
            <th>Single-Parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross-Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>seqused_q</td>
            <td>                <ul>
                    <li>dtype supports int32.</li>
                    <li>shape is (b,).</li>
                    <li>Value only supports non-negative integers.</li>
                    <li>The value in seqused_q must be less than or equal to q_s.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
            <td>None</td>
        </tr>
        <tr>
            <td>seqused_ori_kv</td>
            <td>                <ul>
                    <li>Supports int32 dtype.</li>
                    <li>The shape is (b,).</li>
                    <li>Value only supports non-negative integers.</li>
                    <li>Values in seqused_ori_kv must be less than or equal to ori_kv_s.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Optional when layout_kv is BSND.</li>
                    <li>Must be passed in when layout_kv is PA_BBND.</li>
                    <li>Can be omitted when ori_topk_length is passed in.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
        <tr>
            <td>seqused_cmp_kv</td>
            <td>                <ul>
                    <li>Supports int32 dtype.</li>
                    <li>The shape is (b,).</li>
                    <li>Value only supports non-negative integers.</li>
                    <li>Values in seqused_cmp_kv must be less than or equal to cmp_kv_s.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Optional when layout_kv is BSND.</li>
                    <li>Must be passed in when layout_kv is PA_BBND and cmp_kv is passed in.</li>
                    <li>Can be omitted when cmp_topk_length is passed in.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
        <tr>
            <td>cu_seqlens_q</td>
            <td>                <ul>
                    <li>dtype supports int32.</li>
                    <li>shape is (b+1,).</li>
                    <li>Value only supports non-negative integers.</li>
                    <li>Value should be non-descending (greater than or equal to the previous value), the first element is 0 and the last element equals q_t.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Must be passed in when layout_q is TND.</li>
                    <li>Not supported when layout_q is not TND.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
        <tr>
            <td>cu_seqlens_ori_kv</td>
            <td>                <ul>
                    <li>dtype supports int32.</li>
                    <li>shape is (b+1,).</li>
                    <li>Value only supports non-negative integers.</li>
                    <li>Value should be non-descending (greater than or equal to the previous value), the first element is 0 and the last element equals ori_kv_t.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Must be passed in when layout_kv is TND.</li>
                    <li>Not supported when layout_kv is not TND.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
        <tr>
            <td>cu_seqlens_cmp_kv</td>
            <td>                <ul>
                    <li>Supports the int32 data type.</li>
                    <li>The shape is (b+1,).</li>
                    <li>Value only supports non-negative integers.</li>
                    <li>Values should be arranged in non-descending order (greater than or equal to the previous value). The first element is 0 and the last element equals cmp_kv_t.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Must be passed in when layout_kv is TND.</li>
                    <li>Passing in is not supported when layout_kv is not TND.</li>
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
            <th>Single-Parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross-Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>cmp_ratio</td>
            <td>                <ul>
                    <li>data_type supports int32.</li>
                    <li>Represents the compression ratio of cmp_kv relative to the KV length before compression. Value must be greater than 0.</li>
                    <li>Default value is 1.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Optional, default value is 1.</li>
                </ul>
            </td>
            <td>None</td>
            <td>                <ul>
                    <li>In the SWA typical use case, only the default value 1 is supported.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cmp_residual_kv</td>
            <td>                <ul>
                    <li>dtype supports int32.</li>
                    <li>The shape is (b,).</li>
                    <li>Value only supports non-negative integers.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Validated only when cmp_kv is passed in.</li>
                    <li>Optional</li>
                    <li>Must be passed in when cmp_mask_mode=3 and cmp_ratio!=1.</li>
                    <li>Cannot be passed in when cmp_mask_mode=0 or cmp_ratio=1.</li>
                    <li>For <code>quant_mode=4</code>, omit <code>cmp_residual_kv</code> or pass <code>None</code>.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
        <tr>
            <td>ori_sparse_indices</td>
            <td>                <ul>
                    <li>dtype supports int32.</li>
                    <li>The shape is (q_t, kv_n, ori_kv_k) or (b, q_s, kv_n, ori_kv_k).</li>
                    <li>Invalid positions are filled with -1, and the rest are non-negative integers.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Optional</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>When layout_q is TND, the shape is (q_t, kv_n, ori_kv_k).</li>
                    <li>When layout_q is BSND, the shape is (b, q_s, kv_n, ori_kv_k).</li>
                </ul>
            </td>
            <td>None</td>
        </tr>
        <tr>
            <td>cmp_sparse_indices</td>
            <td>                <ul>
                    <li>dtype supports int32.</li>
                    <li>shape is (q_t, kv_n, cmp_kv_k) or (b, q_s, kv_n, cmp_kv_k).</li>
                    <li>Invalid positions are filled with -1, and other values are non-negative integers.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Validation is performed only when cmp_kv is passed in.</li>
                    <li>Optional.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>When layout_q is TND, the shape is (q_t, kv_n, cmp_kv_k).</li>
                    <li>When layout_q is BSND, the shape is (b, q_s, kv_n, cmp_kv_k).</li>
                </ul>
            </td>
            <td>None</td>
        </tr>
        <tr>
            <td>ori_topk_length</td>
            <td>                <ul>
                    <li>dtype supports int32.</li>
                    <li>shape is (b, q_s, kv_n) or (q_t, kv_n).</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Must be passed in when ori_mask_mode=0 and ori_sparse_indices is not empty.</li>
                    <li>Not supported in other use cases.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>When layout_q is TND, the shape is (q_t, kv_n).</li>
                    <li>When layout_q is BSND, the shape is (b, q_s, kv_n).</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Not supported when ori_mask_mode is not 0.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cmp_topk_length</td>
            <td>                <ul>
                    <li>dtype: int32</li>
                    <li>shape: (b, q_s, kv_n) or (q_t, kv_n)</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Validation is performed only when cmp_kv is passed in.</li>
                    <li>Must be passed in when cmp_mask_mode=0 and cmp_sparse_indices is not empty.</li>
                    <li>Not supported in other use cases.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>If layout_q is TND, the shape is (q_t, kv_n).</li>
                    <li>If layout_q is BSND, the shape is (b, q_s, kv_n).</li>
                </ul>
            </td>
            <td>None</td>
        </tr>
        <tr>
            <td>topk_value_mode</td>
            <td>                <ul>
                    <li>data_type: int32</li>
                    <li>topK index value mode. Default value is 1.</li>
                    <li>For <code>quant_mode=4</code>, the value must be <code>1</code>.</li>
                </ul>
            </td>
            <td>Optional attribute. Default value is 1.</td>
            <td>None</td>
            <td>None</td>
        </tr>
    </tbody>
</table>

#### PagedAttention Parameter Group

PagedAttention is enabled when layout_kv is PA_BBND.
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
            <th>Single-Parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross-Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>ori_block_table</td>
            <td>                <ul>
                    <li>Supports only the int32 data type.</li>
                    <li>Shape is (b, ceil(ori_kv_s_max/ori_kv_block_size)).</li>
                    <li>Values must be positive integers.</li>
                </ul>
            </td>
            <td>Optional</td>
            <td>None</td>
            <td>                <ul>
                    <li>When ori_block_table exists, seqused_ori_kv must be passed in.</li>
                    <li>When PagedAttention is enabled, block_table must not be empty.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cmp_block_table</td>
            <td>                <ul>
                    <li>The data type must be int32.</li>
                    <li>The shape is (b, ceil(cmp_kv_s_max/cmp_kv_block_size)).</li>
                    <li>Values must be positive integers.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Validated only when cmp_kv is passed in.</li>
                    <li>Optional</li>
                </ul>
            </td>
            <td>None</td>
            <td>                <ul>
                    <li>When cmp_block_table exists, seqused_cmp_kv must be passed in.</li>
                    <li>When PagedAttention is enabled, block_table must not be empty.</li>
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
            <th>Single-Parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross-Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>sinks</td>
            <td>                <ul>
                    <li>dtype supports float32.</li>
                    <li>shape is (q_n, ).</li>
                </ul>
            </td>
            <td>
                <ul>
                    <li>Required in the current version for <code>quant_mode=1/2/3</code>.</li>
                    <li>Optional for <code>quant_mode=4</code>. The default is <code>None</code>.</li>
                </ul>
            </td>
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
            <th>Single-Parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross-Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>return_softmax_lse</td>
            <td>                <ul>
                    <li>data_type only supports bool.</li>
                    <li>true enables softmax_lse, and false disables softmax_lse.</li>
                </ul>
            </td>
            <td>Optional, default value is false</td>
            <td rowspan="2">                <ul>
                     <li>When return_softmax_lse is false, the output is an empty tensor with shape [0] (as a placeholder, carrying no valid data).</li>
                    <li>When return_softmax_lse is true, the shape of softmax_lse depends on layout_q as follows:<ul><li>When layout_q is BSND, the shape of softmax_lse is (b, kv_n, q_s, q_n/kv_n).</li><li>When layout_q is TND, the shape of softmax_lse is (kv_n, q_t, q_n/kv_n).</li></ul></li>
                </ul>
            </td>
            <td>None</td>
        </tr>
        <tr>
            <td>softmax_lse</td>
            <td>                <ul>
                    <li>data_type supports only float32.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
    </tbody>
</table>

<!-- npu="A3,910b" id14 -->
#### INT8 CSA Usage

On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, enable INT8 CSA with `quant_mode=1` and both KV inputs using INT8. Each token uses the 608-byte record described below. INT8 inputs do not support `quant_mode=2/3`. q and attention_out use float16 or bfloat16, with matching types and shapes. The Q head dimension is 512, the number of Q heads is 1 to 128, and the number of KV heads is 1. For INT8 CSA, ori_kv and cmp_kv are both mandatory torch.int8 Tensors with a last dimension of 608; cmp_sparse_indices is mandatory, ori_sparse_indices must not be passed in, and `topk_value_mode=1`. For INT8 pure SWA, use the PA_BBND KV layout and pass only ori_kv and its associated parameters. Omit cmp_kv, the compressed KV parameters, and ori_sparse_indices.

- `layout_q`/`layout_kv` supports BSND/BSND, TND/TND, BSND/PA_BBND, and TND/PA_BBND.
- Each token stores 64 BFLOAT16 RoPE values, 448 signed INT8 nope values, seven BFLOAT16 scales, and 18 padding bytes, totaling 608 bytes. Every 64 nope dimensions share one scale. Scales are embedded in the KV record, with no separate scale Tensor. RoPE and scale remain BFLOAT16 when q is FLOAT16. The quantization producer must follow the same byte protocol.
- PA_BBND requires both KV block tables and effective lengths (seqused). Records must be internally contiguous; stride0 must cover a complete physical block and be aligned to 32 bytes. TND requires the corresponding cumulative sequence lengths (cu_seqlens). `metadata` is mandatory INT32 with shape `(ceil((9 × AIC + 8 × AIV) / 1024) × 1024,)`, generated by the preceding Metadata API using the same mode, layouts, lengths, and attributes.
- `cmp_residual_kv` is mandatory when `cmp_mask_mode=3` and `cmp_ratio!=1`; it must not be passed in when `cmp_mask_mode=0` or `cmp_ratio=1`. `cmp_topk_length` is mandatory when `cmp_mask_mode=0`.
- `sinks` retains its optional parameter position, but the current Host implementation requires float32 with shape `(q_n,)`; it cannot be omitted.
- Batch consistency is not supported. When the effective KV is empty, attention_out and valid Softmax LSE are both 0. Padding queries also output 0. Physical KV Tensors must still satisfy the non-empty shape constraints.

See [INT8 CSA Parameter Constraints in the README](../README_en.md#int8-csa-parameter-constraints) for the complete parameter and byte protocol constraints.
<!-- end id14 -->

<!-- npu="A3,910b" id13 -->
#### Quantization Mode 3 Usage

<term>Atlas A2 products</term> and <term>Atlas A3 products</term>: the following constraints apply to the `quant_mode=3` use case. The following fields are all existing parameters, and no new positional parameters are added. The newly added Tensor data types and layouts take effect only under `quant_mode=3`.

| Parameter | Constraint for `quant_mode=3` |
| --- | --- |
| `quant_mode` | 3 |
| `q`, `attention_out` | FLOAT16 or BFLOAT16, with consistent type and shape. TND layout, with shape `(q_t, q_n, 512)`. `q_n` is a multiple of 4 from 4 to 128, and `q_t` is allowed to be 0. |
| `ori_kv` | Mandatory. For the data type, layout, and shape, see the `quant_mode` description. |
| `cmp_kv` | Mandatory. For the data type, layout, and shape, see the `quant_mode` description. |
| `layout_q`, `layout_kv` | TND and PA_BBND, respectively. The block_size of both KV inputs is a multiple of 16 from 16 to 1024, and the axis-0 stride must cover a complete physical block. |
| `cmp_sparse_indices` | Mandatory INT32, with shape `(q_t, 1, 512)` or `(q_t, 1, 1024)`. Invalid positions are filled with -1. |
| `ori_block_table`, `cmp_block_table`, `cu_seqlens_q`, `seqused_ori_kv` | All mandatory, using the original INT32 type and parameter meanings. |
| `ori_sparse_indices`, `ori_topk_length`, `cmp_topk_length`, `cu_seqlens_ori_kv`, `cu_seqlens_cmp_kv`, `seqused_q`, `seqused_cmp_kv`, `cmp_residual_kv` | Not supported. The original optional parameter positions are retained. |
| `ori_mask_mode`, `cmp_mask_mode`, `ori_win_left`, `ori_win_right` | 4, 3, a non-negative value, and 0, respectively. |
| `cmp_ratio`, `rope_head_dim`, `topk_value_mode` | 4 or 128, 64, and 1, respectively. The supported compression ratio range of the operator does not mean that the framework quantizes all compressed KV. |
| `metadata` | Mandatory, generated by the preceding Metadata API using the same `quant_mode=3` and the same input attributes. INT32, with shape `(ceil((9 × AIC + 8 × AIV) / 1024) × 1024,)`. |

`sinks` and Softmax LSE continue to use the original parameters and return forms. It is recommended to explicitly use `quant_mode=3` when calling. The original Torch implementation also retains the `key_dtype=None` and `value_dtype=None` parameters, which existed before the TurboQuant adaptation. The function prototype above follows the baseline document. The complete registration signature is subject to `torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla.default._schema`.
<!-- end id13 -->

## Example<a name="zh-cn_topic_0000002168254826_section14459801435"></a>

The existing FP8 examples below apply to Ascend 950PR&950DT products. For A2/A3 INT8 CSA, prepare the packed INT8 records and inputs specified above.

<!-- npu="950" id15 -->
The following three FP8 examples apply to Ascend 950PR and Ascend 950DT products.

### SWA, BSND Input

```python
import torch
import torch_npu
import math
import cann_ops_transformer

torch_npu.npu.set_device(0)

qDtype = torch.bfloat16
kvDtype = torch.float8_e4m3fn
B = 1
S1 = 16
S2 = 64
N1 = 64
N2 = 1
Dq = 512
Dkv = 608
quant_mode = 1
cmp_ratio = 1  # In the SWA example, only ori_kv is passed. cmp_ratio does not participate in compressed KV computation. Keep the default value 1.

seqused_q = torch.tensor([16], dtype=torch.int32, device="npu")
seqused_ori_kv = torch.tensor([64], dtype=torch.int32, device="npu")

q = torch.randn(B, S1, N1, Dq, dtype=qDtype, device="npu")
ori_kv = torch.randn(B, S2, N2, Dkv, dtype=qDtype, device="npu").to(kvDtype)
cmp_kv = None
sinks = torch.zeros(N1, dtype=torch.float32, device="npu")

layout_q = "BSND"
layout_kv = "BSND"

metadata = torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla_metadata(
    num_heads_q = N1,
    num_heads_kv = N2,
    head_dim = Dq,
    seqused_q=seqused_q,
    seqused_ori_kv=seqused_ori_kv,
    quant_mode=quant_mode,
    batch_size = B,
    max_seqlen_q = seqused_q.max().item(),
    max_seqlen_ori_kv = seqused_ori_kv.max().item(),
    ori_topk = 0,
    rope_head_dim=64,
    cmp_ratio = cmp_ratio,
    ori_mask_mode = 4,
    cmp_mask_mode = 0,
    ori_win_left = 127,
    ori_win_right = 0,
    layout_q = layout_q,
    layout_kv = layout_kv,
    has_ori_kv = ori_kv is not None,
    has_cmp_kv = cmp_kv is not None,
    )

npu_result, npu_lse = torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla(
    q=q,
    ori_kv=ori_kv,
    cmp_kv=cmp_kv,
    seqused_q=seqused_q,
    seqused_ori_kv=seqused_ori_kv,
    sinks=sinks,
    metadata=metadata,
    quant_mode=quant_mode,
    rope_head_dim=64,
    softmax_scale=1.0 / math.sqrt(Dq),
    cmp_ratio=cmp_ratio,
    ori_mask_mode=4,
    cmp_mask_mode=0,
    ori_win_left=127,
    ori_win_right=0,
    layout_q=layout_q,
    layout_kv=layout_kv,
    topk_value_mode=1,
    return_softmax_lse=False)

torch.npu.synchronize()
```

### HCA, LayoutQ BSND, LayoutKv PA_BBND Input

```python
import torch
import torch_npu
import math
import cann_ops_transformer

torch_npu.npu.set_device(0)

def scatter_to_pa(kv_bnsd, block_size, block_num, max_block_num_per_batch):
    """Converts a KV tensor in BSND layout to the PagedAttention (PA_BBND) layout.

    Args:
        kv_bnsd: KV tensor in BSND layout, with shape (B, N2, S, D).
        block_size: Number of tokens contained in each block.
        block_num: Total number of blocks across all batches.
        max_block_num_per_batch: Maximum number of blocks in a single batch.

    Returns:
        kv_pa: KV tensor in PA_BBND layout, with shape (block_num, block_size, N2, D).
        block_table: Block mapping table, with shape (B, max_block_num_per_batch), where each element is the physical block ID of each block in kv_pa.
    """
    B, N2, S, D = kv_bnsd.shape
    kv_expand = torch.zeros(B, N2, max_block_num_per_batch * block_size, D, dtype=kv_bnsd.dtype, device=kv_bnsd.device)
    kv_expand[:, :, :S, :] = kv_bnsd
    kv_pa = torch.zeros(block_num, block_size, N2, D, dtype=kv_bnsd.dtype, device=kv_bnsd.device)
    block_table = torch.zeros(B, max_block_num_per_batch, dtype=torch.int32, device=kv_bnsd.device)
    cur_block_id = 0
    for i_B in range(B):
        for i_block in range(max_block_num_per_batch):
            block_table[i_B, i_block] = cur_block_id
            block_start = i_block * block_size
            for i_N2 in range(N2):
                kv_pa[cur_block_id, :, i_N2, :] = kv_expand[i_B, i_N2, block_start:block_start + block_size, :]
            cur_block_id += 1
    return kv_pa, block_table

qDtype = torch.bfloat16
kvDtype = torch.float8_e4m3fn
B = 1
S1 = 16
S2 = 2050
N1 = 64
N2 = 1
Dq = 512
Dkv = 608
quant_mode = 1
cmp_ratio = 128

block_size1 = 128
block_size2 = 128
ori_max_block_num_per_batch = math.ceil(S2 / block_size1)
block_num1 = ori_max_block_num_per_batch * B

seqused_ori_kv = torch.tensor([S2], dtype=torch.int32, device="npu")
cmp_max_s2 = S2 // cmp_ratio
seqused_cmp_kv = torch.tensor([cmp_max_s2], dtype=torch.int32, device="npu")
cmp_residual_kv = torch.tensor([S2 % cmp_ratio], dtype=torch.int32, device="npu")
seqused_q = torch.tensor([16], dtype=torch.int32, device="npu")

q = torch.randn(B, S1, N1, Dq, dtype=qDtype, device="npu")

ori_kv_bnsd = torch.randn(B, N2, S2, Dkv, dtype=qDtype, device="npu").to(kvDtype)
ori_kv, ori_block_table = scatter_to_pa(ori_kv_bnsd, block_size1, block_num1, ori_max_block_num_per_batch)

if cmp_max_s2 > 0:
    cmp_max_block_num_per_batch = math.ceil(cmp_max_s2 / block_size2)
    block_num2 = cmp_max_block_num_per_batch * B
    cmp_kv_bnsd = torch.randn(B, N2, cmp_max_s2, Dkv, dtype=qDtype, device="npu").to(kvDtype)
    cmp_kv, cmp_block_table = scatter_to_pa(cmp_kv_bnsd, block_size2, block_num2, cmp_max_block_num_per_batch)
else:
    block_num2 = 0
    cmp_kv = None
    cmp_block_table = None

sinks = torch.zeros(N1, dtype=torch.float32, device="npu")

layout_q = "BSND"
layout_kv = "PA_BBND"

metadata = torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla_metadata(
    num_heads_q = N1,
    num_heads_kv = N2,
    head_dim = Dq,
    seqused_q=seqused_q,
    seqused_ori_kv=seqused_ori_kv,
    seqused_cmp_kv=seqused_cmp_kv,
    cmp_residual_kv=cmp_residual_kv,
    quant_mode=quant_mode,
    batch_size = B,
    max_seqlen_q = seqused_q.max().item(),
    max_seqlen_ori_kv = seqused_ori_kv.max().item(),
    max_seqlen_cmp_kv = seqused_cmp_kv.max().item(),
    ori_topk = 0,
    cmp_topk = 0,
    rope_head_dim=64,
    cmp_ratio = cmp_ratio,
    ori_mask_mode = 4,
    cmp_mask_mode = 3,
    ori_win_left = 127,
    ori_win_right = 0,
    layout_q = layout_q,
    layout_kv = layout_kv,
    has_ori_kv = ori_kv is not None,
    has_cmp_kv = cmp_kv is not None,
    )

npu_result, npu_lse = torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla(
    q=q,
    ori_kv=ori_kv,
    cmp_kv=cmp_kv,
    ori_block_table=ori_block_table,
    cmp_block_table=cmp_block_table,
    seqused_q=seqused_q,
    seqused_ori_kv=seqused_ori_kv,
    seqused_cmp_kv=seqused_cmp_kv,
    cmp_residual_kv=cmp_residual_kv,
    sinks=sinks,
    metadata=metadata,
    quant_mode=quant_mode,
    rope_head_dim=64,
    softmax_scale=1.0 / math.sqrt(Dq),
    cmp_ratio=cmp_ratio,
    ori_mask_mode=4,
    cmp_mask_mode=3,
    ori_win_left=127,
    ori_win_right=0,
    layout_q=layout_q,
    layout_kv=layout_kv,
    topk_value_mode=1,
    return_softmax_lse=False)

torch.npu.synchronize()
```

### CSA, TND Input

```python
import torch
import torch_npu
import math
import cann_ops_transformer
import torchair
from torchair.configs.compiler_config import CompilerConfig

torch_npu.npu.set_device(0)

class Network(torch.nn.Module):
    def __init__(self):
        super(Network, self).__init__()

    def forward(self, q, ori_kv, cmp_kv, cmp_sparse_indices,
                cu_seqlens_q, seqused_q, cu_seqlens_ori_kv, seqused_ori_kv,
                cu_seqlens_cmp_kv, seqused_cmp_kv, cmp_residual_kv,
                sinks, metadata, quant_mode, rope_head_dim, softmax_scale, cmp_ratio,
                ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right,
                layout_q, layout_kv, topk_value_mode, return_softmax_lse):
        npu_result, npu_lse = torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla(
            q=q,
            ori_kv=ori_kv,
            cmp_kv=cmp_kv,
            cmp_sparse_indices=cmp_sparse_indices,
            cu_seqlens_q=cu_seqlens_q,
            seqused_q=seqused_q,
            cu_seqlens_ori_kv=cu_seqlens_ori_kv,
            seqused_ori_kv=seqused_ori_kv,
            cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
            seqused_cmp_kv=seqused_cmp_kv,
            cmp_residual_kv=cmp_residual_kv,
            sinks=sinks,
            metadata=metadata,
            quant_mode=quant_mode,
            rope_head_dim=rope_head_dim,
            softmax_scale=softmax_scale,
            cmp_ratio=cmp_ratio,
            ori_mask_mode=ori_mask_mode,
            cmp_mask_mode=cmp_mask_mode,
            ori_win_left=ori_win_left,
            ori_win_right=ori_win_right,
            layout_q=layout_q,
            layout_kv=layout_kv,
            topk_value_mode=topk_value_mode,
            return_softmax_lse=return_softmax_lse)
        return npu_result, npu_lse

qDtype = torch.bfloat16
kvDtype = torch.float8_e4m3fn
B = 1
S1 = 16
S2 = 2050
N1 = 64
N2 = 1
Dq = 512
Dkv = 608
K = 512
quant_mode = 1
cmp_ratio = 128

q_seqlens = [S1] * B
ori_kv_seqlens = [S2] * B

cu_seqlens_q = torch.tensor([sum(q_seqlens[:i]) for i in range(B + 1)], dtype=torch.int32, device="npu")
cu_seqlens_ori_kv = torch.tensor([sum(ori_kv_seqlens[:i]) for i in range(B + 1)], dtype=torch.int32, device="npu")
cu_seqlens_cmp_kv = torch.tensor([sum(s // cmp_ratio for s in ori_kv_seqlens[:i]) for i in range(B + 1)], dtype=torch.int32, device="npu")

total_q = cu_seqlens_q[-1].item()
total_ori_kv = cu_seqlens_ori_kv[-1].item()
total_cmp_kv = cu_seqlens_cmp_kv[-1].item()

seqused_q = torch.tensor(q_seqlens, dtype=torch.int32, device="npu")
seqused_ori_kv = torch.tensor(ori_kv_seqlens, dtype=torch.int32, device="npu")
seqused_cmp_kv = torch.tensor([s // cmp_ratio for s in ori_kv_seqlens], dtype=torch.int32, device="npu")
cmp_residual_kv = torch.tensor([s % cmp_ratio for s in ori_kv_seqlens], dtype=torch.int32, device="npu")

q = torch.randn(total_q, N1, Dq, dtype=qDtype, device="npu")
ori_kv = torch.randn(total_ori_kv, N2, Dkv, dtype=qDtype, device="npu").to(kvDtype)
cmp_kv = torch.randn(total_cmp_kv, N2, Dkv, dtype=qDtype, device="npu").to(kvDtype)

cmp_sparse_indices = torch.full((total_q, N2, K), fill_value=-1, dtype=torch.int32, device="npu")
for i_B in range(B):
    cur_act_q = seqused_q[i_B].item()
    s1_prefix = cu_seqlens_q[i_B].item()
    cur_ori_kv = seqused_ori_kv[i_B].item()
    for i_N2 in range(N2):
        for i_S1 in range(cur_act_q):
            cur_valid_s2_max = math.floor((cur_ori_kv - cur_act_q + i_S1 + 1) / cmp_ratio)
            valid_blocks_max = max(0, cur_valid_s2_max)
            block_indices = torch.randperm(valid_blocks_max, device="npu").to(torch.int32)
            valid_blocks_topk = min(valid_blocks_max, K)
            cmp_sparse_indices[s1_prefix + i_S1, i_N2, :valid_blocks_topk] = block_indices[0:valid_blocks_topk]

sinks = torch.zeros(N1, dtype=torch.float32, device="npu")

layout_q = "TND"
layout_kv = "TND"

print("mixed_quant_sparse_flash_mla_metadata...")
metadata = torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla_metadata(
    num_heads_q = N1,
    num_heads_kv = N2,
    head_dim = Dq,
    cu_seqlens_q=cu_seqlens_q,
    cu_seqlens_ori_kv=cu_seqlens_ori_kv,
    cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
    seqused_q=seqused_q,
    seqused_ori_kv=seqused_ori_kv,
    seqused_cmp_kv=seqused_cmp_kv,
    cmp_residual_kv=cmp_residual_kv,
    quant_mode=quant_mode,
    batch_size = B,
    max_seqlen_q = max(q_seqlens),
    max_seqlen_ori_kv = max(ori_kv_seqlens),
    max_seqlen_cmp_kv = max(s // cmp_ratio for s in ori_kv_seqlens),
    ori_topk = 0,
    cmp_topk = K,
    rope_head_dim=64,
    cmp_ratio = cmp_ratio,
    ori_mask_mode = 4,
    cmp_mask_mode = 3,
    ori_win_left = 127,
    ori_win_right = 0,
    layout_q = layout_q,
    layout_kv = layout_kv,
    has_ori_kv = ori_kv is not None,
    has_cmp_kv = cmp_kv is not None,
    )
torch.npu.synchronize()
metadata.npu()

print("torch.compile...")
torch._dynamo.reset()
npu_mode = Network().npu()
config = CompilerConfig()
config.mode = "reduce-overhead"
config.experimental_config.aclgraph._aclnn_static_shape_kernel = True
config.experimental_config.frozen_parameter = True
npu_backend = torchair.get_npu_backend(compiler_config=config)
npu_mode = torch.compile(npu_mode, fullgraph=True, backend=npu_backend, dynamic=False)

print("mixed_quant_sparse_flash_mla ...")
npu_result, npu_lse = npu_mode(
    q=q,
    ori_kv=ori_kv,
    cmp_kv=cmp_kv,
    cmp_sparse_indices=cmp_sparse_indices,
    cu_seqlens_q=cu_seqlens_q,
    seqused_q=seqused_q,
    cu_seqlens_ori_kv=cu_seqlens_ori_kv,
    seqused_ori_kv=seqused_ori_kv,
    cu_seqlens_cmp_kv=cu_seqlens_cmp_kv,
    seqused_cmp_kv=seqused_cmp_kv,
    cmp_residual_kv=cmp_residual_kv,
    sinks=sinks,
    metadata=metadata,
    quant_mode=quant_mode,
    rope_head_dim=64,
    softmax_scale=1.0 / math.sqrt(Dq),
    cmp_ratio=cmp_ratio,
    ori_mask_mode=4,
    cmp_mask_mode=3,
    ori_win_left=127,
    ori_win_right=0,
    layout_q=layout_q,
    layout_kv=layout_kv,
    topk_value_mode=1,
    return_softmax_lse=False)

torch.npu.synchronize()
```
<!-- end id15 -->

<!-- npu="A3,910b" id16 -->
### INT8 CSA with TND query and PA_BBND KV

This example applies to Atlas A2 and Atlas A3 products. Each KV input uses one physical block. The example packs the quantized NoPE, RoPE, and scale fields on the CPU, then copies the complete records to the NPU.

```python
import torch
import torch_npu
import cann_ops_transformer

torch_npu.npu.set_device(0)

device = "npu"
q_len, ori_len, block_size = 4, 128, 128
num_heads_q, head_dim, cmp_ratio, cmp_topk = 16, 512, 4, 512
cmp_len = ori_len // cmp_ratio


def pack_kv_block():
    shape = (1, block_size, 1)
    rope = torch.randn((*shape, 64), dtype=torch.bfloat16)
    nope = torch.randint(-8, 8, (*shape, 448), dtype=torch.int8)
    scale = torch.full((*shape, 7), 0.125, dtype=torch.bfloat16)
    padding = torch.zeros((*shape, 18), dtype=torch.int8)
    record = torch.cat((rope.view(torch.int8), nope, scale.view(torch.int8), padding), dim=-1)
    return record.to(device)


def int32(values):
    return torch.tensor(values, dtype=torch.int32, device=device)


q = torch.randn(q_len, num_heads_q, head_dim, dtype=torch.bfloat16, device=device)
ori_kv, cmp_kv = pack_kv_block(), pack_kv_block()
# Select the first compressed token for each query and pad the remaining indices with -1.
cmp_sparse_indices = torch.full((q_len, 1, cmp_topk), -1, dtype=torch.int32, device=device)
cmp_sparse_indices[..., 0] = 0

common = dict(
    cu_seqlens_q=int32([0, q_len]),
    seqused_q=int32([q_len]),
    seqused_ori_kv=int32([ori_len]),
    seqused_cmp_kv=int32([cmp_len]),
    cmp_residual_kv=int32([ori_len % cmp_ratio]),
    quant_mode=1,
    rope_head_dim=64,
    cmp_ratio=cmp_ratio,
    ori_mask_mode=4,
    cmp_mask_mode=3,
    ori_win_left=127,
    ori_win_right=0,
    layout_q="TND",
    layout_kv="PA_BBND",
)
metadata = torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla_metadata(
    num_heads_q=num_heads_q,
    num_heads_kv=1,
    head_dim=head_dim,
    batch_size=1,
    max_seqlen_q=q_len,
    max_seqlen_ori_kv=ori_len,
    max_seqlen_cmp_kv=cmp_len,
    ori_topk=0,
    cmp_topk=cmp_topk,
    has_ori_kv=True,
    has_cmp_kv=True,
    **common,
)
attention_out, softmax_lse = torch.ops.cann_ops_transformer.mixed_quant_sparse_flash_mla(
    q=q,
    ori_kv=ori_kv,
    cmp_kv=cmp_kv,
    ori_block_table=int32([[0]]),
    cmp_block_table=int32([[0]]),
    cmp_sparse_indices=cmp_sparse_indices,
    sinks=torch.zeros(num_heads_q, dtype=torch.float32, device=device),
    metadata=metadata,
    softmax_scale=head_dim ** -0.5,
    topk_value_mode=1,
    return_softmax_lse=False,
    **common,
)
torch.npu.synchronize()
assert attention_out.shape == (q_len, num_heads_q, head_dim)
assert softmax_lse.shape == (0,)
```
<!-- end id16 -->
