# quant\_lightning\_indexer

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T12:41:59.113Z -->

## Applicable Products

<!-- npu="960" id10 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id10 -->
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
<!-- npu="310p" id8 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id8 -->
<!-- npu="910" id9 -->
- <term>Atlas training products</term>: Not supported
<!-- end id9 -->

## Function

- **Description**:

  The `quant_lightning_indexer_metadata` API generates a task list that contains the batch and head of the start and end points of the Attention computation task on each AI Core, as well as the tile indices of Q and K, for use by the subsequent `quant_lightning_indexer` operator.

  The `quant_lightning_indexer` API obtains the top-k positions corresponding to each token through a series of operations. The main computation procedure is as follows:

  1. Multiply the input parameter `query` ($Q_{index}^{Quant}\in\R^{g\times d}$) of a token by the given context `key` ($K_{index}^{Quant}\in\R^{S_{k}\times d}$) to obtain the relevance.
  2. The relevance results are multiplied by the dequantization scales `query_dequant_scale` ($Scale_Q$) and `key_dequant_scale` ($Scale_K^T$) corresponding to `query` and `key`. After the invalid negative relevance signals are filtered out through the activation function $ReLU$, the relevance score vector between the current token and all preceding tokens is obtained.
  3. After being multiplied by the weight coefficient `weights` ($W$), the top $Top-k$ index values are selected along the g dimension to obtain the output `sparse_indices`, and the corresponding `sparse_values` are output as the input to Attention.

  This API also provides a two-level TopK candidate source mode. In addition to position-level TopK, the two-level TopK candidate source mode divides the logical Key positions into blocks by `candidate_block_size`, and selects candidate blocks based on the maximum score of the visible tokens within each block. When the visible prefix ends with fewer tokens than a full block, the trailing block is preferentially retained. Candidate selection shares the relevance scores with position-level TopK and does not change the definition of position-level TopK.

  The candidate outputs include the logical block index `candidate_block_indices` and the number of actually valid candidates per row `candidate_block_length`, for use by `quant_sparse_lightning_indexer`.

  For Decode Context Parallel (DCP), see [Constraints](#constraints).

- **Formula**:

  $$
  out = Top\text{-}k\left\{[1]_{1\times g}@\left[\left(W@[1]_{1\times S_{k}}\right)\odot ReLU\left(\left(Scale_Q@Scale_K^T\right)\odot\left(Q_{index}^{Quant}@{\left(K_{index}^{Quant}\right)}^T\right)\right)\right]\right\}
  $$

## Function Prototype

Before calling the quant_lightning_indexer API, call the prerequisite API quant_lightning_indexer_metadata to complete the load balancing computation for quant_lightning_indexer.

```python
cann_ops_transformer.quant_lightning_indexer_metadata(
  num_heads_q,
  num_heads_k,
  head_dim,
  topk,
  quant_mode,
  cu_seqlens_q=None,
  cu_seqlens_k=None,
  seqused_q=None,
  seqused_k=None,
  cmp_residual_k=None,
  batch_size=None,
  max_seqlen_q=None,
  max_seqlen_k=None,
  layout_q=None,
  layout_k=None,
  mask_mode=None,
  cmp_ratio=None,
  *,
  candidate_topk_blocks=...,
  candidate_block_size=...,
  causal_seqlens_kv_global=None,
  cp_world=None,
  cp_rank=None,
  cp_kv_cache_interleave_size=None,
) -> Tensor
```

```python
cann_ops_transformer.quant_lightning_indexer(
  query,
  key,
  weights,
  query_dequant_scale,
  key_dequant_scale,
  topk,
  quant_mode,
  *,
  cu_seqlens_q=None,
  cu_seqlens_k=None,
  seqused_q=None,
  seqused_k=None,
  cmp_residual_k=None,
  block_table=None,
  output_idx_offset=None,
  metadata=None,
  max_seqlen_q=-1,
  layout_q="BSND",
  layout_k="BSND",
  mask_mode=0,
  cmp_ratio=1,
  return_value=0,
  candidate_topk_blocks=...,
  candidate_block_size=...,
  causal_seqlens_kv_global=None,
  cp_world=None,
  cp_rank=None,
  cp_kv_cache_interleave_size=None,
) -> (Tensor, Tensor) or (Tensor, Tensor, Tensor, Tensor)
```

>**NOTE:** `candidate_topk_blocks` and `candidate_block_size` configure the two-level TopK candidate source mode and must be passed together by keyword. When neither is passed, a 2-tuple `(sparse_indices, sparse_values)` is returned; when both are passed, a 4-tuple `(sparse_indices, sparse_values, candidate_block_indices, candidate_block_length)` is returned. `(2048, 8)` enables candidate selection and `(-1, -1)` disables it; in the latter case, the last two outputs are empty tensors. When `return_value` is 1, `sparse_values` returns the scores that correspond one-to-one to `sparse_indices` by slot; when it is 0, an empty tensor is returned. The metadata API always returns one Tensor, and the candidate parameters must be consistent with those of the computation API.
>
> In the signatures, `...` indicates an omitted argument. For the base API, omit both candidate arguments. Do not pass `None` or `...` explicitly.

## Parameters

>**NOTE:**
>
> The meanings of the dimensions of parameters query, key, weights, query_dequant_scale, and key_dequant_scale: b (batch size) denotes the batch size of input samples, q_s denotes the sequence length of input samples for q, k_s denotes the sequence length of input samples for k, q_n denotes the number of heads for q, k_n denotes the number of heads for k, d (head dim) denotes the dimension of the attention head, q_t denotes the cumulative sum of the sequence lengths of input samples for q, k_t denotes the cumulative sum of the sequence lengths of input samples for k, block_num denotes the total number of blocks in the PageAttention use case, block_size denotes the number of tokens in each block in the PageAttention use case, and g denotes the group size of GQA (g = q_n / k_n). The value of d in query is equal to that in key, and d currently only supports 128.

### quant_lightning_indexer_metadata

The base API and the two-level TopK candidate source mode share the following table. For the specification limits of the two-level TopK candidate source mode, see [Constraints](#constraints).

| Name | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| num_heads_q | int | Required | Number of heads for q. | int64 | - |
| num_heads_k | int | Required | Number of heads for k. Currently only supports 1. | int64 | - |
| head_dim | int | Required | Dimension of the attention head. Currently only supports 128. | int64 | - |
| topk | int | Required | Number of key indices retained per query token, in [1, 8192]. | int64 | - |
| quant_mode | int | Required | Quantization mode. 1 (FP8), 2 (INT8), 3 (MXFP8), 4 (HIFLOAT8), 5 (MXFP4), 6 (HIFLOAT4), or 7 (INT4). | int64 | - |
| cu_seqlens_q | Tensor | Optional | Cumulative prefix sum of the valid Sequence Length of q in each batch. Must be passed only when layout_q is TND. The first value is fixed to 0. The data format is ND. Non-contiguous tensors are supported. | int32 | (b+1, ) |
| cu_seqlens_k | Tensor | Optional | Cumulative prefix sum of the valid Sequence Length of k in each batch. Must be passed only when layout_k is TND. The first value is fixed to 0. The data format is ND. Non-contiguous tensors are supported. | int32 | (b+1, ) |
| seqused_q | Tensor | Optional | Sequence Length of q actually participating in the computation in each batch. The data format is ND. Non-contiguous tensors are supported. | int32 | (b, ) |
| seqused_k | Tensor | Optional | Sequence Length of k actually participating in the computation in each batch. Must be passed when layout_k is PA_BBND. The data format is ND. | int32 | (b, ) |
| cmp_residual_k | Tensor | Optional | Remainder of the Sequence Length of cmp_kv before compression divided by cmp_ratio in each batch. Used together with cmp_ratio to implement mask and load computation for the cmp_kv part. Must be passed when cmp_ratio is not 1 and mask_mode is 3. Must satisfy 0 \<= cmp_residual_k\[i\] \< cmp_ratio. The data format is ND. Non-contiguous tensors are supported. | int32 | (b, ) |
| batch_size | int | Optional | Number of batches. The default value is None. | int64 | - |
| max_seqlen_q | int | Optional | Maximum Sequence Length of q. -1 indicates any possible length. The default value is None. | int64 | - |
| max_seqlen_k | int | Optional | Maximum Sequence Length of k. -1 indicates any possible length. The default value is None. | int64 | - |
| layout_q | str | Optional | Layout of q. Supports BSND and TND. The default value is None. | string | - |
| layout_k | str | Optional | Key layout. The default is None. Supported layouts are BSND, TND, and PA_BBND. | string | - |
| mask_mode | int | Optional | Sparse mode. 0 indicates No mask, and 3 indicates rightDownCausal mode. The default value is None. | int64 | - |
| cmp_ratio | int | Optional | An integer in [1, 128]. A value of 1 disables compression. The default is None. | int64 | - |
| candidate_topk_blocks | int | Optional | Number of candidate blocks. Must be provided by keyword together with candidate_block_size; candidate selection is disabled when both are -1, and only 2048 is supported when enabled. | int64 | - |
| candidate_block_size | int | Optional | Number of logical Key positions in each candidate block. Must be -1 when candidate_topk_blocks is -1 and 8 when it is 2048; use the same configuration as the subsequent quant_sparse_lightning_indexer. | int64 | - |
| causal_seqlens_kv_global | Tensor | Optional | Exclusive global causal upper bound per request in ND format. Required for cp_world > 1. Otherwise, use None. | int32 | (b,) |
| cp_world | int | Optional | DCP group size. Values above 1 enable DCP. The default is None. | int64 | - |
| cp_rank | int | Optional | Rank in [0, cp_world). Required for DCP. | int64 | - |
| cp_kv_cache_interleave_size | int | Optional | KV cache interleaving granularity, at least 1. Required for DCP. | int64 | - |

<!-- npu="A3,910b" id20 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: In base mode, `quant_mode` supports 2 (INT8) and 7 (INT4). K supports TND and PA_BBND. topk ranges from 1 to 2048. The supported compression ratios are 1, 2, 4, 8, 16, 32, 64, and 128. When num_heads_q is 64, use PA_BBND for K. DCP uses quantization mode 2.
<!-- end id20 -->
<!-- npu="950" id21 -->
- <term>Ascend 950PR&950DT products</term>: `quant_mode` supports modes 1 through 5.For candidate selection, set quant_mode to 5 and num_heads_q to a value from 1 to 32. Use the default values for the DCP parameters.
<!-- end id21 -->
<!-- npu="960" id22 -->
- <term>Ascend 960DT products</term>: `quant_mode` supports modes 1 through 6.For candidate selection, set quant_mode to 5 and num_heads_q to a value from 1 to 32. Use the default values for the DCP parameters.
<!-- end id22 -->

### quant_lightning_indexer

The base API and the two-level TopK candidate source mode share the following table. For the specification limits of the two-level TopK candidate source mode, see [Constraints](#constraints).

The table lists the parameter values and data types supported across products. Product restrictions follow the table. The table uses the logical head dimension d. In modes 5, 6, and 7, query and key store two elements per byte, so the physical last dimension is d/2.

| Name | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| query | Tensor | Required | Quantized input $Q_{index}^{Quant}$ in the formula. The tensor must be nonempty. Data format: ND. | int8, float8_e4m3fn, hifloat8, float4_e2m1, hifloat4, int4 | shape is (b,q_s,q_n,d) when layout_q is BSND; shape is (q_t,q_n,d) when layout_q is TND |
| key | Tensor | Required | Quantized input $K_{index}^{Quant}$ in the formula. The tensor must be nonempty. Data format: ND. Only dimension 0 can be non-contiguous in PA_BBND use cases. In PA_BBND use cases, block_size must be a multiple of 16, with a maximum of 1024. | int8, float8_e4m3fn, hifloat8, float4_e2m1, hifloat4, int4 | BSND: (b,k_s,k_n,d). TND: (k_t,k_n,d). PA_BBND: (block_num,block_size,k_n,d). |
| weights | Tensor | Required | Weight coefficient $W$ in the formula. The tensor must be nonempty. Data format: ND. | float16, float32 | shape is (b,q_s,q_n) when layout_q is BSND; shape is (q_t,q_n) when layout_q is TND |
| query_dequant_scale | Tensor | Required | $Scale_Q$ in the formula, which is the dequantization scale of Index q. The tensor must be nonempty. Data format: ND. | float16, float32, float8_e8m0 | For modes 1, 2, and 7, remove the last dimension of query. For mode 4, use (1,). For modes 3 and 5, replace the last dimension with (d/64, 2). For mode 6, replace it with d/64. |
| key_dequant_scale | Tensor | Required | $Scale_K$ in the formula, which is the dequantization scale of Index k. The tensor must be nonempty. Data format: ND. Only dimension 0 can be non-contiguous in PA_BBND use cases. | float16, float32, float8_e8m0 | For modes 1, 2, and 7, remove the last dimension of key. For mode 4, use (1,). For modes 3 and 5, replace the last dimension with (d/64, 2). For mode 6, replace it with d/64. |
| topk | int | Required | Number of key indices retained per query token, in [1, 8192]. | int64 | - |
| quant_mode | int | Required | Quantization mode. 1 (FP8), 2 (INT8), 3 (MXFP8), 4 (HIFLOAT8), 5 (MXFP4), 6 (HIFLOAT4), or 7 (INT4). | int64 | - |
| cu_seqlens_q | Tensor | Optional | Cumulative sum of the number of valid q tokens in the current and preceding batches. The value of each element must be greater than or equal to that of the preceding element. Must be passed only when layout_q is TND. The first value is fixed to 0. Data format: ND. | int32 | (b+1,) |
| cu_seqlens_k | Tensor | Optional | Cumulative sum of the number of valid k tokens in the current and preceding batches. The value of each element must be greater than or equal to that of the preceding element. Must be passed only when layout_k is TND. The first value is fixed to 0. Data format: ND. | int32 | (b+1,) |
| seqused_q | Tensor | Optional | Actual used length of q in each batch. The number of valid tokens in each batch must not exceed dimension S of q and must not be less than 0. Data format: ND. | int32 | (b,) |
| seqused_k | Tensor | Optional | Actual used length of k in each batch. The number of valid tokens in each batch must not exceed dimension S of k and must not be less than 0. Data format: ND. Must be passed when layout_k is PA_BBND. | int32 | (b,) |
| cmp_residual_k | Tensor | Optional | Remainder of the number of k tokens before compression divided by cmp_ratio, which must satisfy 0 \<= cmp_residual_k\[i\] \< cmp_ratio. Used when mask_mode is 3 and cmp_ratio is not 1. Data format: ND. | int32 | (b,) |
| block_table | Tensor | Optional | Block mapping table used for KV storage in PageAttention. The tensor must be nonempty. Must be passed when layout_k is PA_BBND. Data format: ND. | int32 | (b, k_s_max/block_size) |
| output_idx_offset | Tensor | Optional | Offset added to the output indices in ND format. Offsets must be nonnegative. The resulting indices must not exceed the maximum INT32 value. | int32 | (b, q_s, k_n) for BSND or (q_t, k_n) for TND. |
| metadata | Tensor | Optional | The signature defaults to None. At runtime, pass the nonempty core allocation tensor generated by quant_lightning_indexer_metadata. The data format is ND. | int32 | `(ceil(8 * (aic_num + aiv_num) / 1024) * 1024,)` |
| max_seqlen_q | int | Optional | Maximum sequence length of q. -1 indicates any possible length. Default value is -1. | int64 | - |
| layout_q | str | Optional | Data layout format of input q. Supports BSND and TND. Default value is BSND. | string | - |
| layout_k | str | Optional | Key layout. The default is BSND. Supported layouts are BSND, TND, and PA_BBND. | string | - |
| mask_mode | int | Optional | Mask mode. 0 indicates the defaultMask mode, and 3 indicates the rightDownCausal mode. Default value is 0. | int64 | - |
| cmp_ratio | int | Optional | An integer in [1, 128]. A value of 1 disables compression. The default is 1. | int64 | - |
| return_value | int | Optional | Set to 0 to omit scores or 1 to return them. The default is 0. | int64 | - |
| candidate_topk_blocks | int | Optional | Number of candidate blocks. Must be provided by keyword together with candidate_block_size; candidate selection is disabled when both are -1, and only 2048 is supported when enabled. | int64 | - |
| candidate_block_size | int | Optional | Number of logical Key positions in each candidate block. Must be -1 when candidate_topk_blocks is -1 and 8 when it is 2048; use the same configuration as the subsequent quant_sparse_lightning_indexer. | int64 | - |
| causal_seqlens_kv_global | Tensor | Optional | Exclusive global causal upper bound per request in ND format. Required for cp_world > 1. Otherwise, use None. | int32 | (b,) |
| cp_world | int | Optional | DCP group size. Values above 1 enable DCP. The default is None. | int64 | - |
| cp_rank | int | Optional | Rank in [0, cp_world). Required for DCP. | int64 | - |
| cp_kv_cache_interleave_size | int | Optional | KV cache interleaving granularity, at least 1. Required for DCP. | int64 | - |

<!-- npu="A3,910b" id23 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: In base mode, `quant_mode` supports 2 (INT8) and 7 (INT4). K supports TND and PA_BBND. topk ranges from 1 to 2048. The supported compression ratios are 1, 2, 4, 8, 16, 32, 64, and 128. Set layout_k explicitly. Use PA_BBND when num_heads_q is 64 or candidate selection is enabled. Keep output_idx_offset at its default value of None. In base mode and candidate mode, set return_value to 0. For DCP, set quant_mode to 2 and return_value to 1.
<!-- end id23 -->
<!-- npu="950" id24 -->
- <term>Ascend 950PR&950DT products</term>: `quant_mode` supports modes 1 through 5.For candidate selection, set quant_mode to 5 and num_heads_q to a value from 1 to 32. Use the default values for the DCP parameters.
<!-- end id24 -->
<!-- npu="960" id25 -->
- <term>Ascend 960DT products</term>: `quant_mode` supports modes 1 through 6.For candidate selection, set quant_mode to 5 and num_heads_q to a value from 1 to 32. Use the default values for the DCP parameters.
<!-- end id25 -->

## Return Values

### quant_lightning_indexer_metadata

| Name | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| metadata | Tensor | Required | Index of batch, head, and Q and K chunking for the Attention computation task of each AIcore. The tensor must be contiguous and use the ND format. | int32 | `(ceil(8 * (aic_num + aiv_num) / 1024) * 1024,)` |

### quant_lightning_indexer

When no candidate parameters are provided, two tensors are returned: `(sparse_indices, sparse_values)`.

| Name | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| sparse_indices | Tensor | Required | Indices output in the formula. The tensor must be nonempty. Invalid parts are filled with -1. The data format is ND. | int32 | (b,q_s,k_n,topk) when layout_q is BSND; (q_t,k_n,topk) when layout_q is TND |
| sparse_values | Tensor | Optional | Scores corresponding to sparse_indices in ND format. Invalid entries contain -inf. | bfloat16 | Same as sparse_indices for return_value=1, or (0,) for return_value=0. |

<!-- npu="A3,910b" id26 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: In base mode, sparse_values is an empty tensor. In DCP mode, sparse_values contains scores and has the same shape as sparse_indices.
<!-- end id26 -->

When both candidate parameters are provided, four tensors are returned: `(sparse_indices, sparse_values, candidate_block_indices, candidate_block_length)`.

| Name | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| sparse_indices | Tensor | Required | Position-level TopK index output. Candidate selection does not change its definition. Invalid parts are filled with -1. | int32 | (b,q_s,k_n,topk) when layout_q is BSND; (q_t,k_n,topk) when layout_q is TND |
| sparse_values | Tensor | Optional | Scores corresponding to sparse_indices in ND format. Invalid entries contain -inf. | bfloat16 | Same as sparse_indices for return_value=1, or (0,) for return_value=0. |
| candidate_block_indices | Tensor | Required | Candidate logical block numbers. For each row, the first candidate_block_length slots are valid candidates and the remaining slots are filled with -1; an empty tensor is returned when candidate selection is disabled. | int32 | (b,q_s,k_n,candidate_topk_blocks) when enabled and layout_q is BSND, (q_t,k_n,candidate_topk_blocks) when layout_q is TND; (0,) when disabled |
| candidate_block_length | Tensor | Required | Number of actually valid candidate blocks per row, in the range [0, candidate_topk_blocks]; an empty tensor is returned when candidate selection is disabled. | int32 | (b,q_s,k_n) when enabled and layout_q is BSND, (q_t,k_n) when layout_q is TND; (0,) when disabled |

<!-- npu="A3,910b" id27 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: When four tensors are returned, set return_value to 0. sparse_values is an empty tensor.
<!-- end id27 -->

## Constraints

- This API supports use in inference scenarios.
- This API can be called in single-operator mode and TorchAir (aclgraph) graph mode.
- The optional label for `metadata` refers only to its default value of `None` in the Python signature. At runtime, pass the output of `quant_lightning_indexer_metadata` generated with the matching computation parameters.
- b (batch) indicates the batch size of input samples.
- The values of cu_seqlens_q and cu_seqlens_k must be the cumulative number of valid tokens in the current batch and all preceding batches. The first element must be 0, and each subsequent element must be greater than or equal to the previous element.
- The values of seqused_q and seqused_k indicate the number of valid tokens in each batch.
- cmp_residual_k must satisfy 0 <= cmp_residual_k\[i\] < cmp_ratio.
- For details about the mask mode indicated by mask_mode, see [sparse_mode Parameter Description](../../../docs/en/context/sparse_mode_introduction.md).
- For PA_BBND, key may be non-contiguous along axis 0. The block_size must be a multiple of 16 in [16, 1024].
- The data types of query and key must be the same.
- Sorting NaN values in the TopK sorting process of this API is undefined behavior.
- cu_seqlens_q and cu_seqlens_k apply only to queries and keys in TND layout, respectively.
- Pass cmp_residual_k if and only if cmp_ratio > 1 and mask_mode = 3.
- Invalid parts of sparse_indices are filled with -1; invalid parts of sparse_values are filled with -inf.
<!-- npu="A3,910b" id7 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
  - The value range of topk currently only supports [1, 2048].
  - num_heads_q supports [1, 64], and num_heads_k supports only 1.
  - Basic mode supports `quant_mode=2` (per-token-head INT8) and `quant_mode=7` (per-token-head INT4).
  - In mode 2, query and key use int8. In mode 7, the logical head dimension d is 128 and the stored last dimension is 64. Each `torch.uint8` packs two signed INT4 values in two's complement, with the even-indexed value in the low four bits. The scale shapes are the same as in mode 2.
  - Both query_dequant_scale and key_dequant_scale use float16.
  - weights uses float16.
  - layout_k supports PA_BBND and TND: when num_heads_q is 64, only PA_BBND is supported; for other values, both PA_BBND and TND are supported. PA_BBND requires block_table and seqused_k; TND requires cu_seqlens_k. Set layout_k explicitly.
  - cmp_ratio only supports powers of 2: 1/2/4/8/16/32/64/128.
  - Outside DCP, set `return_value` to 0. The shape of `sparse_values` is (0,).
  - Setting `cp_world > 1` enables DCP. Use TND for layout_q, PA_BBND for layout_k, mask_mode=3, cmp_ratio=1, and quant_mode=2. Disable candidate selection and leave output_idx_offset at None. Set return_value to 1. The shape of sparse_values matches sparse_indices, with invalid entries set to -inf.
  - DCP requires causal_seqlens_kv_global, cp_rank, and cp_kv_cache_interleave_size. Set cp_rank in [0, cp_world) and cp_kv_cache_interleave_size to at least 1. Outside DCP, leave these parameters at their defaults.
  - To enable two-level TopK candidate selection, set `candidate_topk_blocks` to 2048, `candidate_block_size` to 8, and `layout_k` to PA_BBND.
<!-- end id7 -->
<!-- npu="950,960" id5 -->
- <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>:
  - topk currently only supports a value range of [1, 8192].
  - num_heads_q = 1~64, q_n = 1~64 are supported.
  - layout_k supports BSND, TND, and PA_BBND. Unless layout_k is PA_BBND, layout_q and layout_k must match. The default layout_k is BSND, for which key has shape (b, k_s, k_n, d).
  - When `return_value` is 1, `sparse_values` has the same shape as `sparse_indices`. Invalid entries contain -inf. When it is 0, the shape is (0,).
  - Use the default values for all DCP parameters.
  - cmp_ratio supports [1, 128].
  - The shape of `output_idx_offset` is (b, q_s, k_n) for BSND and (q_t, k_n) for TND. Offsets must be nonnegative and the resulting indices must not exceed the maximum INT32 value.
  - When layout_q is TND, cu_seqlens_q must be passed. If seqused_q is also passed, ensure that the q length of each batch passed by seqused_q does not exceed the q sequence length of each batch calculated based on cu_seqlens_q. When the q sequence length seqlen1 of a batch passed by seqused_q is less than the q length seqlen2 calculated based on cu_seqlens_q, TND Padding is enabled, and the sparse_indices and sparse_values of the q output in the batch for the part corresponding to the difference between seqlen2 and seqlen1 are all set to invalid values. In some long-sequence use cases, if the invalid data to be padded is too large, the aicore execution may time out due to hardware limitations. The amount of data to be padded can be calculated as (seqlen2 - seqlen1) * topk. It is recommended to control this data amount within 400 million.
  - The metadata parameter is required. Its shape is `(ceil(8 * (aic_num + aiv_num) / 1024) * 1024,)`, where aic_num and aiv_num are the core counts of the current device.
  - `quant_mode` supports 1 (per-token-head FP8), 2 (per-token-head INT8), 3 (MXFP8), 4 (per-tensor HIFLOAT8), and 5 (MXFP4).
  - For query and key, float8_e4m3fn is supported when quant_mode is 1/3, HIfloat8 is supported when quant_mode is 4, float4_e2m1 is supported when quant_mode is 5, and int8 is supported when quant_mode is 2.
  - For query_dequant_scale and key_dequant_scale, float8_e8m0 is supported when quant_mode is 3/5, float32 is supported when quant_mode is 1/4, and float16 is supported when quant_mode is 2.
  - Mode 1 uses the same scale shapes as mode 2. For modes 3 and 5, replace the last dimension of query and key with (d/64, 2) to obtain the respective scale shapes. For mode 4, both scales have shape (1,).
  - For weights, float16 is supported when quant_mode is 2, and float32 is supported when quant_mode is 1/3/4/5.
  - The two-level TopK candidate source mode can be enabled on products in this series: passing both `candidate_topk_blocks=2048` and `candidate_block_size=8` to `quant_lightning_indexer` enables it (returning a 4-tuple); when enabled, quant_mode must be 5, num_heads_q only supports [1, 32], topk supports [1, 8192], and return_value is in {0, 1}; when return_value is 1, sparse_values outputs the actual position-level TopK scores; when no candidate parameters are passed, the behavior is exactly the same as the existing version (returning a 2-tuple).
<!-- end id5 -->
<!-- npu="960" id12 -->
- <term>Ascend 960DT products</term>:
  - `quant_mode` also supports 6 (qk: HIFLOAT4, scale: FLOAT32). Use FLOAT32 for weights.
  - In mode 6, the logical head dimension d of query and key is 128. Each `torch.uint8` stores two HIFLOAT4 elements, so the stored last dimension is d/2 (64). The shapes of query_dequant_scale and key_dequant_scale match query and key, respectively, except that the last dimension is d/64 (2).
  - Both scale tensors contain encoded 32-bit data. Use `view(torch.float32)` on the packed `torch.uint32` tensor to preserve the bit pattern. Numeric conversion with `to(torch.float32)` changes the encoding.
<!-- end id12 -->

### Feature Parameter Group

|      Feature Parameter Group      |      Parameter Field Name      |
| :-------------------: | :-------------------: |
|      Common parameter group      | query, key, weights, query_dequant_scale, key_dequant_scale, metadata, output_idx_offset, topk, quant_mode, layout_q, layout_k, sparse_indices, sparse_values |
|      Mask parameter group      | mask_mode |
|   SeqLens parameter group   | cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, max_seqlen_q |
|   Sparse compression parameter group    | cmp_ratio, cmp_residual_k |
| Paged Attention parameter group | block_table |
| Two-level TopK candidate source mode parameter group | candidate_topk_blocks, candidate_block_size, candidate_block_indices, candidate_block_length |
| DCP parameter group | causal_seqlens_kv_global, cp_world, cp_rank, cp_kv_cache_interleave_size |

### Baseline Information

#### Common Parameter Group

- Handling of empty input parameters:
    - An empty tensor refers to a required input or output with a shape size of 0, that is, any axis is 0.
    - All use cases that trigger an empty tensor are intercepted and an error is reported.

- Validation of query, key, sparse_indices, and sparse_values (d is the logical head dimension)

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
        <td>query</td>
        <td>            <ul>
                <li>tensor_type must match quant_mode</li>
                <li>BSND -> (b, q_s, q_n, d)</li>
                <li>TND -> (q_t, q_n, d)</li>
            </ul>
        </td>
        <td rowspan="4">            Must exist.
        </td>
        <td rowspan="4">            <ul>
                <li>query and key must have the same data type</li>
                <li>For layout validation rules, see the layout matching relationship table</li>
            </ul>
        </td>
        <td rowspan="4">            Axis validation:
            <ul>
                <li>65536 > b > 0</li>
                <li>q_t > 0</li>
                <li>k_t > 0</li>
                <li>q_n > 0</li>
                <li>k_n = 1</li>
                <li>q_s > 0</li>
                <li>k_s > 0</li>
                <li>d = 128</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>key</td>
        <td rowspan="1">            <ul>
                <li>tensor_type must match quant_mode</li>
                <li>BSND -> (b, k_s, k_n, d)</li>
                <li>TND -> (k_t, k_n, d)</li>
                <li>PA_BBND -> (num_blocks, block_size, k_n, d)</li>
                <li>1024 >= block_size >= 16, and block_size % 16 == 0</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>sparse_indices</td>
        <td rowspan="1">            <ul>
                <li>tensor_type supports INT32</li>
                <li>If layout_q is BSND, the shape of sparse_indices is (b, q_s, k_n, topk)</li>
                <li>If layout_q is TND, the shape of sparse_indices is (q_t, k_n, topk)</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>sparse_values</td>
        <td rowspan="1">BFLOAT16. The shape matches sparse_indices for return_value=1 and is (0,) for return_value=0.</td>
    </tr>
</tbody>
</table>

Layout matching relationships:
<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 247px">
<col style="width: 132px">
<col style="width: 232px">
<col style="width: 293px">
<col style="width: 185px">
<col style="width: 119px">
<col style="width: 272px">
<col style="width: 145px">
</colgroup>
<thead>
<tr>
    <th>layout_q</th>
    <th>layout_k</th>
    <th>layout_out</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>BSND</td>
        <td>
          <li>BSND</li>
          <li>PA_BBND</li>
        </td>
        <td>BSND</td>
    </tr>
    <tr>
        <td>TND</td>
        <td>          <li>TND</li>
          <li>PA_BBND</li>
        </td>
        <td>TND</td>
    </tr>
</tbody>
</table>

<!-- npu="A3,910b" id13 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: layout_k supports TND and PA_BBND. When num_heads_q is 64, set layout_k to PA_BBND.
<!-- end id13 -->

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
                    <li>tensor_type only supports INT32.</li>
                    <li>The shape is calculated by quant_lightning_indexer_metadata.</li>
                    <li>Pass the metadata generated for the current computation at runtime.</li>
                </ul>
            </td>
            <td>Optional parameter</td>
            <td>None</td>
            <td>If passed in, must be consistent with the result generated by quant_lightning_indexer_metadata.</td>
        </tr>
    </tbody>
</table>

mask_mode parameter description:
<ul>
    <li>mask_mode=0, full computation mode (default value)</li>
    <li>mask_mode=3, Causal mode</li>
</ul>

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
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>mask_mode</td>
            <td>                <ul>
                    <li>data_type supports INT.</li>
                    <li>Only 0 and 3 are supported; the default value is 0.</li>
                </ul>
            </td>
            <td>                Optional input. If this parameter is not passed, the default value is 0.
            </td>
        </tr>
    </tbody>
</table>

#### SeqLengths parameter group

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
            <td rowspan="2">                <ul>
                    <li>tensor_type supports INT32.</li>
                    <li>tensor_shape is (b,).</li>
                    <li>Only non-negative integers are supported.</li>
                    <li>Values in seqused_q must be less than or equal to q_s.</li>
                    <li>Values in seqused_k must be less than or equal to k_s.</li>
                </ul>
            </td>
            <td rowspan="2">Optional. For PA_BBND, seqused_k is required.</td>
            <td rowspan="5">None</td>
            <td rowspan="5">None</td>
        </tr>
        <tr>
            <td>seqused_k</td>
        </tr>
        <tr>
            <td>cu_seqlens_q</td>
            <td>                <ul>
                    <li>tensor_type supports INT32</li>
                    <li>tensor_shape is (b+1,)</li>
                    <li>Only non-negative integers are supported</li>
                    <li>Values must be arranged in non-decreasing order (greater than or equal to the previous value), with the first element being 0 and the last element equal to q_t</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Required and used only when layout_q is TND</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cu_seqlens_k</td>
            <td>                <ul>
                    <li>tensor_type supports INT32</li>
                    <li>tensor_shape is (b+1,)</li>
                    <li>Only non-negative integers are supported</li>
                    <li>Values must be arranged in non-decreasing order (greater than or equal to the previous value), with the first element being 0 and the last element equal to k_t</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Required and used only when layout_k is TND</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>max_seqlen_q</td>
            <td>                <ul>
                    <li>data_type supports INT</li>
                    <li>The value must be greater than or equal to -1</li>
                    <li>Default value is -1</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>None</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

<!-- npu="A3,910b" id15 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: For TND queries, use the full lengths specified by cu_seqlens_q and leave seqused_q at None. For TND keys, use the lengths specified by cu_seqlens_k and leave seqused_k at None.
<!-- end id15 -->
<!-- npu="950,960" id16 -->
- <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: The seqused_q parameter is optional. For K in TND or BSND, seqused_k is optional.
<!-- end id16 -->

#### Paged Attention Parameter Group

Paged Attention is enabled when block_table is not empty.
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
            <td>block_table</td>
            <td>                <ul>
                    <li>tensor_type only supports INT32</li>
                    <li>tensor_shape is (b, max_num_blocks_per_seq)</li>
                    <li>Valid block indices are non-negative and must be less than the number of physical key blocks.</li>
                </ul>
            </td>
            <td>Optional parameter</td>
            <td>None</td>
            <td>                <ul>
                    <li>When PagedAttention is enabled, seqused_k must be passed.</li>
                    <li>When PagedAttention is enabled, block_table must not be empty.</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

<!-- npu="A3,910b" id30 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: Use INT8 (`quant_mode=2`) with candidate selection disabled.

  Eager mode

  ```python
  import torch
  import torch_npu
  from cann_ops_transformer.ops import quant_lightning_indexer, quant_lightning_indexer_metadata

  B = 2
  S1 = 64
  N1 = 32
  N2 = 1
  D = 128
  blockNum = 128
  blockSize = 128
  topk = 32

  # Construct the inputs.
  query = torch.randint(-8, 8, (B * S1, N1, D), dtype=torch.int8).npu()
  key = torch.randint(-8, 8, (blockNum, blockSize, N2, D), dtype=torch.int8).npu()
  weights = torch.randn(B * S1, N1, dtype=torch.float16).npu()
  query_dequant_scale = torch.ones((B * S1, N1), dtype=torch.float16).npu()
  key_dequant_scale = torch.ones((blockNum, blockSize, N2), dtype=torch.float16).npu()
  block_table = torch.arange(blockNum, dtype=torch.int32).repeat(B, 1).npu()
  seqused_k = torch.full((B,), blockNum * blockSize, dtype=torch.int32).npu()
  cu_seqlens_q = torch.arange(0, (B + 1) * S1, S1, dtype=torch.int32).npu()

  # Generate metadata.
  metadata = quant_lightning_indexer_metadata(
      num_heads_q=N1,
      num_heads_k=N2,
      head_dim=D,
      topk=topk,
      quant_mode=2,
      cu_seqlens_q=cu_seqlens_q,
      seqused_k=seqused_k,
      batch_size=B,
      max_seqlen_q=S1,
      max_seqlen_k=blockNum * blockSize,
      layout_q="TND",
      layout_k="PA_BBND",
      mask_mode=0,
      cmp_ratio=1,
  )

  # Run quant_lightning_indexer.
  sparse_indices, sparse_values = quant_lightning_indexer(
      query, key, weights, query_dequant_scale, key_dequant_scale,
      topk=topk,
      quant_mode=2,
      block_table=block_table,
      metadata=metadata,
      cu_seqlens_q=cu_seqlens_q,
      seqused_k=seqused_k,
      max_seqlen_q=-1,
      layout_q="TND",
      layout_k="PA_BBND",
      mask_mode=0,
      cmp_ratio=1,
      return_value=0,
  )
  print(f"sparse_indices shape: {sparse_indices.shape}")
  print(f"sparse_values shape: {sparse_values.shape}")
  ```

  TorchAir graph mode

  ```python
  import torch
  import torch_npu
  import torchair
  from cann_ops_transformer.ops import quant_lightning_indexer, quant_lightning_indexer_metadata

  B = 2
  S1 = 64
  S2 = 128
  N1 = 32
  N2 = 1
  D = 128
  topk = 32

  query = torch.randint(-8, 8, (B * S1, N1, D), dtype=torch.int8).npu()
  key = torch.randint(-8, 8, (B * S2, N2, D), dtype=torch.int8).npu()
  weights = torch.randn(B * S1, N1, dtype=torch.float16).npu()
  query_dequant_scale = torch.ones((B * S1, N1), dtype=torch.float16).npu()
  key_dequant_scale = torch.ones((B * S2, N2), dtype=torch.float16).npu()
  cu_seqlens_q = torch.arange(0, (B + 1) * S1, S1, dtype=torch.int32).npu()
  cu_seqlens_k = torch.arange(0, (B + 1) * S2, S2, dtype=torch.int32).npu()

  class QuantLightningIndexerNetwork(torch.nn.Module):
      def __init__(self):
          super(QuantLightningIndexerNetwork, self).__init__()

      def forward(self, query, key, weights, query_dequant_scale, key_dequant_scale, cu_seqlens_q, cu_seqlens_k):
          metadata = torch.ops.cann_ops_transformer.quant_lightning_indexer_metadata(
              num_heads_q=N1,
              num_heads_k=N2,
              head_dim=D,
              topk=topk,
              quant_mode=2,
              cu_seqlens_q=cu_seqlens_q,
              cu_seqlens_k=cu_seqlens_k,
              batch_size=B,
              max_seqlen_q=S1,
              max_seqlen_k=S2,
              layout_q="TND",
              layout_k="TND",
              mask_mode=0,
              cmp_ratio=1,
          )

          return torch.ops.cann_ops_transformer.quant_lightning_indexer(
              query, key, weights, query_dequant_scale, key_dequant_scale,
              topk=topk,
              quant_mode=2,
              cu_seqlens_q=cu_seqlens_q,
              cu_seqlens_k=cu_seqlens_k,
              metadata=metadata,
              max_seqlen_q=-1,
              layout_q="TND",
              layout_k="TND",
              mask_mode=0,
              cmp_ratio=1,
              return_value=0,
          )

  from torchair.configs.compiler_config import CompilerConfig
  config = CompilerConfig()
  config.mode = "reduce-overhead"
  npu_backend = torchair.get_npu_backend(compiler_config=config)
  torch._dynamo.reset()
  npu_mode = torch.compile(QuantLightningIndexerNetwork(), fullgraph=True, backend=npu_backend, dynamic=False)
  sparse_indices, sparse_values = npu_mode(query, key, weights, query_dequant_scale, key_dequant_scale, cu_seqlens_q, cu_seqlens_k)
  print(f"sparse_indices shape: {sparse_indices.shape}")
  print(f"sparse_values shape: {sparse_values.shape}")
  ```
<!-- end id30 -->

<!-- npu="950,960" id31 -->
- <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: Use MXFP4 (`quant_mode=5`) with candidate selection enabled.

  Eager mode

  ```python
  import torch
  import torch_npu
  from cann_ops_transformer.ops import quant_lightning_indexer, quant_lightning_indexer_metadata

  B = 2
  S1 = 64
  N1 = 32
  N2 = 1
  D = 128
  blockNum = 128
  blockSize = 128
  topk = 32

  # Construct the inputs.
  query = torch.randint(0, 256, (B * S1, N1, D // 2), dtype=torch.uint8).npu()
  key = torch.randint(0, 256, (blockNum, blockSize, N2, D // 2), dtype=torch.uint8).npu()
  weights = torch.randn(B * S1, N1).npu()
  query_dequant_scale = torch.full((B * S1, N1, 2, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
  key_dequant_scale = torch.full((blockNum, blockSize, N2, 2, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
  block_table = torch.arange(blockNum, dtype=torch.int32).repeat(B, 1).npu()
  seqused_k = torch.full((B,), blockNum * blockSize, dtype=torch.int32).npu()
  cu_seqlens_q = torch.arange(0, (B + 1) * S1, S1, dtype=torch.int32).npu()

  # Generate metadata.
  metadata = quant_lightning_indexer_metadata(
      num_heads_q=N1,
      num_heads_k=N2,
      head_dim=D,
      topk=topk,
      quant_mode=5,
      cu_seqlens_q=cu_seqlens_q,
      seqused_k=seqused_k,
      batch_size=B,
      max_seqlen_q=S1,
      max_seqlen_k=blockNum * blockSize,
      layout_q="TND",
      layout_k="PA_BBND",
      mask_mode=0,
      cmp_ratio=1,
      candidate_topk_blocks=2048,
      candidate_block_size=8
  )

  # Run quant_lightning_indexer.
  sparse_indices, sparse_values, candidate_block_indices, candidate_block_length = quant_lightning_indexer(
      query, key, weights, query_dequant_scale, key_dequant_scale,
      topk=topk,
      quant_mode=5,
      block_table=block_table,
      metadata=metadata,
      cu_seqlens_q=cu_seqlens_q,
      seqused_k=seqused_k,
      max_seqlen_q=-1,
      layout_q="TND",
      layout_k="PA_BBND",
      mask_mode=0,
      cmp_ratio=1,
      return_value=1,
      candidate_topk_blocks=2048,
      candidate_block_size=8
  )
  print(f"sparse_indices shape: {sparse_indices.shape}")
  print(f"sparse_values shape: {sparse_values.shape}")
  print(f"candidate_block_indices shape: {candidate_block_indices.shape}")
  print(f"candidate_block_length shape: {candidate_block_length.shape}")
  ```

  TorchAir graph mode

  ```python
  import torch
  import torch_npu
  import torchair
  from cann_ops_transformer.ops import quant_lightning_indexer, quant_lightning_indexer_metadata

  B = 2
  S1 = 64
  S2 = 128
  N1 = 32
  N2 = 1
  D = 128
  topk = 32

  query = torch.randint(0, 256, (B * S1, N1, D // 2), dtype=torch.uint8).npu()
  key = torch.randint(0, 256, (B * S2, N2, D // 2), dtype=torch.uint8).npu()
  weights = torch.randn(B * S1, N1).npu()
  query_dequant_scale = torch.full((B * S1, N1, 2, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
  key_dequant_scale = torch.full((B * S2, N2, 2, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
  cu_seqlens_q = torch.arange(0, (B + 1) * S1, S1, dtype=torch.int32).npu()
  cu_seqlens_k = torch.arange(0, (B + 1) * S2, S2, dtype=torch.int32).npu()

  class QuantLightningIndexerNetwork(torch.nn.Module):
      def __init__(self):
          super(QuantLightningIndexerNetwork, self).__init__()

      def forward(self, query, key, weights, query_dequant_scale, key_dequant_scale, cu_seqlens_q, cu_seqlens_k):
          metadata = torch.ops.cann_ops_transformer.quant_lightning_indexer_metadata(
              num_heads_q=N1,
              num_heads_k=N2,
              head_dim=D,
              topk=topk,
              quant_mode=5,
              cu_seqlens_q=cu_seqlens_q,
              cu_seqlens_k=cu_seqlens_k,
              batch_size=None,
              max_seqlen_q=S1,
              max_seqlen_k=S2,
              layout_q="TND",
              layout_k="TND",
              mask_mode=0,
              cmp_ratio=1,
              candidate_topk_blocks=2048,
              candidate_block_size=8
          )

          return torch.ops.cann_ops_transformer.quant_lightning_indexer(
              query, key, weights, query_dequant_scale, key_dequant_scale,
              topk=topk,
              quant_mode=5,
              cu_seqlens_q=cu_seqlens_q,
              cu_seqlens_k=cu_seqlens_k,
              metadata=metadata,
              max_seqlen_q=-1,
              layout_q="TND",
              layout_k="TND",
              mask_mode=0,
              cmp_ratio=1,
              return_value=1,
              candidate_topk_blocks=2048,
              candidate_block_size=8
          )

  from torchair.configs.compiler_config import CompilerConfig
  config = CompilerConfig()
  config.mode = "reduce-overhead"
  npu_backend = torchair.get_npu_backend(compiler_config=config)
  torch._dynamo.reset()
  npu_mode = torch.compile(QuantLightningIndexerNetwork(), fullgraph=True, backend=npu_backend, dynamic=False)
  sparse_indices, sparse_values, candidate_block_indices, candidate_block_length = npu_mode(query, key, weights, query_dequant_scale, key_dequant_scale, cu_seqlens_q, cu_seqlens_k)
  print(f"sparse_indices shape: {sparse_indices.shape}")
  print(f"sparse_values shape: {sparse_values.shape}")
  print(f"candidate_block_indices shape: {candidate_block_indices.shape}")
  print(f"candidate_block_length shape: {candidate_block_length.shape}")
  ```
<!-- end id31 -->
