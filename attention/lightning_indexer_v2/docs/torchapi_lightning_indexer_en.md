# lightning\_indexer

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T11:08:41.265Z -->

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

- **Description**:

  The `lightning_indexer_metadata` API generates a task list, which contains the indexes of the batch, head, and Q and K chunks at the start and end points of the Attention computation task on each AI Core. The list is used by the subsequent `lightning_indexer` operator.

  The `lightning_indexer` API obtains the top-k positions for each token through a series of operations. The main computation process is as follows:

  1. Multiply the input parameter `q` ($Q_{index}\in\R^{g\times d}$) corresponding to a token by the given context `k` ($K_{index}\in\R^{S_{k}\times d}$) to obtain the correlation.
  2. Filter invalid negative correlation signals through the activation function $ReLU$ to obtain the correlation score vector between the current token and all preceding tokens.
  3. Multiply it by the weight coefficient `w` ($W$), then along the Key sequence direction, select the top $Top-k$ index values to obtain the output $sparseIndices$, and output the corresponding $sparseValues$ as the input of Attention.

  The `lightning_indexer` API also carries the two-level TopK candidate source mode: when the optional parameter `candidate_topk_blocks` is passed a non-None value (including an explicit -1 to disable the mode), the API additionally returns the candidate block indices `candidate_block_indices` (relative block numbers within a batch in the compressed K position space, with invalid slots filled with -1, for consumption by `sparse_lightning_indexer`) and a reserved output `candidate_block_length` (always empty), that is, it returns a 4-tuple; when `candidate_topk_blocks` is not passed, it returns a 2-tuple. In the candidate path, `return_value` is relaxed (value domain {0,1}): when rv=1, `sparse_values` outputs position-level topk real scores (with the same shape as `sparse_indices`); when rv=0, it is always an empty tensor (0,). The candidate mode can be enabled only on Atlas A2 products and Atlas A3 products; enabling it on Ascend 950PR&950DT products is rejected by host-side validation.

- **Formula**:

  $$
  Top-k \left\{ \left[ 1 \right] \mathop{{}}\nolimits_{{1 \times \text{ }g}}\text{@} \left[ \left( W\text{@} \left[ 1 \right] \mathop{{}}\nolimits_{{1\text{ } \times \text{ }S\mathop{{}}\nolimits_{{k}}}} \right) \text{ } \odot \text{ }ReLU \left( Q\mathop{{}}\nolimits_{{index}}\text{@}K\mathop{{}}\nolimits_{{T}}^{{index}} \right) \right] \right\}
  $$

## Function Prototype

Before calling the lightning_indexer API, call the prerequisite API lightning_indexer_metadata to complete the load balancing computation of lightning_indexer.

```python
cann_ops_transformer.lightning_indexer_metadata(
  num_heads_q,
  num_heads_k,
  head_dim,
  topk,
  *,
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
  cmp_ratio=None
) -> Tensor
```

```python
cann_ops_transformer.lightning_indexer(
  q,
  k,
  w,
  topk,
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
  candidate_topk_blocks=None,
  candidate_block_size=8
) -> (Tensor, Tensor) or (Tensor, Tensor, Tensor, Tensor)
```

> **NOTE:** `candidate_topk_blocks` is the switch for the two-level TopK candidate source mode: when it is not passed (None), a 2-tuple `(sparse_indices, sparse_values)` is returned, which remains the same as in previous versions; when it is passed (including an explicit -1 to disable the mode), a 4-tuple `(sparse_indices, sparse_values, candidate_block_indices, candidate_block_length)` is returned. When `candidate_topk_blocks` is enabled, the value must be valid ((0, 2048] and a multiple of 64), and the value is validated on the host side. The value domain of `return_value` is {0,1}: when rv=1, `sparse_values` outputs position-level topk real scores (with the same shape as `sparse_indices`); when rv=0, it is always an empty tensor (0,). `candidate_block_size` takes effect only in the candidate path. It must be a power of 2 within [2, 64], and its default value is 8.

## Parameters

>**NOTE:**<br>
>
>- Dimension meanings of parameters q, k, and w: b (batch size) indicates the batch size of input samples, q_s indicates the sequence length of q input samples, k_s indicates the sequence length of k input samples, q_n indicates the number of heads of q, k_n indicates the number of heads of k, d (head dim) indicates the dimension of an attention head, q_t indicates the cumulative sum of the sequence lengths of q input samples, and k_t indicates the cumulative sum of the sequence lengths of k input samples. The value of d in parameter q is equal to that of d in parameter k, and currently only 128 is supported.

### lightning_indexer_metadata

| Name | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| num_heads_q | int | Required | Number of q heads. | int64 | - |
| num_heads_k | int | Required | Number of k heads. Currently, only 1 is supported. | int64 | - |
| head_dim | int | Required | Dimension of the attention head. Currently, only 128 is supported. | int64 | - |
| topk | int | Required | Number of Key token indexes retained for each q token. Currently, values in [1, 8192] are supported. | int64 | - |
| cu_seqlens_q | Tensor | Optional | Cumulative prefix sum of valid Sequence Lengths of q in different batches. Required only when layout_q is TND. The first value is fixed to 0. Data format: ND. Non-contiguous tensors are supported. | int32 | (b+1, ) |
| cu_seqlens_k | Tensor | Optional | Cumulative prefix sum of valid Sequence Lengths of k in different batches. Required only when layout_k is TND. The first value is fixed to 0. Data format: ND. Non-contiguous tensors are supported. | int32 | (b+1, ) |
| seqused_q | Tensor | Optional | Actual Sequence Lengths of q that participate in the computation in different batches. Data format: ND. Non-contiguous tensors are supported. | int32 | (b, ) |
| seqused_k | Tensor | Optional | Actual Sequence Lengths of k that participate in the computation in different batches. Data format: ND. Non-contiguous tensors are supported. | int32 | (b, ) |
| cmp_residual_k | Tensor | Optional | Remainder of the pre-compression Sequence Length of cmp_kv divided by cmp_ratio in each batch. Used together with cmp_ratio to compute the mask and load of the cmp_kv part. Required when cmp_ratio is not 1 and mask_mode is 3. Data format: ND. Non-contiguous tensors are supported. | int32 | (b, ) |
| batch_size | int | Optional | Number of batches. The default value is None. | int64 | - |
| max_seqlen_q | int | Optional | Maximum Sequence Length of q. When layout_q is BSND, the value must be positive and equal to S1, and -1 is not allowed; when layout_q is TND, -1 is recommended to indicate any possible length, in which case the sequence length is derived from cu_seqlens_q and this value is not used. The default value is None. | int64 | - |
| max_seqlen_k | int | Optional | Maximum Sequence Length of k. When layout_k is BSND, the value must be positive and equal to S2, and -1 is not allowed; when layout_k is TND, -1 is recommended and the sequence length is derived from cu_seqlens_k; when layout_k is PA_BBND, -1 can be passed and the sequence length is given by the elements of seqused_k. The default value is None. | int64 | - |
| layout_q | str | Optional | Layout format of q. Supported values: BSND and TND. The default value is None. | string | - |
| layout_k | str | Optional | Layout format of k. Supported values: BSND, TND, and PA_BBND. The default value is None. | string | - |
| mask_mode | int | Optional | Mask mode. 0 indicates the defaultMask mode, and 3 indicates the rightDownCausal mode. The default value is None. | int64 | - |
| cmp_ratio | int | Optional | Compression ratio of k. Value range: [1, 128]. 1 indicates no compression. The default value is None. | int64 | - |

### lightning_indexer

| Name | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| q | Tensor | Required | Input Q in the formula. Empty tensors are not supported. Data format: ND. | bfloat16, float16 | (b,q_s,q_n,d) when layout_q is BSND; (q_t,q_n,d) when layout_q is TND |
| k | Tensor | Required | Input K in the formula. Empty tensors are not supported. Data format: ND. Non-contiguous tensors are supported (only axis 0 supports non-contiguity in the PA_BBND use case). | bfloat16, float16 | (b,k_s,k_n,d) when layout_k is BSND; (k_t,k_n,d) when layout_k is TND; (block_num,block_size,k_n,d) when layout_k is PA_BBND |
| w | Tensor | Required | Input W in the formula. Empty tensors are not supported. Data format: ND. | float | (b,q_s,q_n) when layout_q is BSND; (q_t,q_n) when layout_q is TND |
| topk | int | Required | Number of Key token indices to retain in the topK phase. Value range: [1, 8192]. | int64 | - |
| cu_seqlens_q | Tensor | Optional | When layout_q is TND, it is the cumulative sum of the number of valid tokens in each batch (the first element is 0, non-decreasing); when layout_q is BSND, it is [0, the valid Q length of each sample], with each length not exceeding q_s. Required only when layout_q is TND. Data format: ND. | int32 | (b+1,) |
| cu_seqlens_k | Tensor | Optional | When layout_k is TND, it is the cumulative sum of the number of valid tokens in each batch (the first element is 0, non-decreasing); when layout_k is BSND, it is not supported to pass it in. Required only when layout_k is TND. Data format: ND. | int32 | (b+1,) |
| seqused_q | Tensor | Optional | Actual used length of q in different batches. Data format: ND. | int32 | (b,) |
| seqused_k | Tensor | Optional | Actual used length of k in different batches. Data format: ND. | int32 | (b,) |
| cmp_residual_k | Tensor | Optional | Remainder of dividing the number of k tokens before compression by cmp_ratio. Required when mask_mode is 3 and cmp_ratio is not 1. Data format: ND. | int32 | (b,) |
| block_table | Tensor | Optional | Block mapping table used for KV storage in PagedAttention. Empty tensors are not supported. Data format: ND. | int32 | (b, k_s_max/block_size) |
| output_idx_offset | Tensor | Optional | Offset to add to the output indices of the topK result. The value must be greater than or equal to 0, and the topK index plus the offset must not exceed the maximum value of int32. Data format: ND. | int32 | (b,q_s,k_n) when layout_q is BSND; (q_t,k_n) when layout_q is TND |
| metadata | Tensor | Optional | Core splitting information obtained from lightning_indexer_metadata, including the number of used cores, block size, and the start point of the data processed by each core. Empty tensors are not supported. Data format: ND. Its shape is computed by lightning_indexer_metadata based on the device core count. | int32 | (length,) |
| max_seqlen_q | int | Optional | Maximum sequence length of q. -1 indicates any possible length. Default value: -1. | int64 | - |
| layout_q | str | Optional | Data layout format of input q. Supports BSND and TND. Default value: BSND. | string | - |
| layout_k | str | Optional | Data layout format of input k. Supports BSND, TND, and PA_BBND. Default value: BSND. | string | - |
| mask_mode | int | Optional | Mask mode. 0 indicates the defaultMask mode, and 3 indicates the rightDownCausal mode. Default value: 0. | int64 | - |
| cmp_ratio | int | Optional | Used for sparse computation, indicating the compression ratio of k. Value range: 1-128. Default value: 1. | int64 | - |
| return_value | int | Optional | Whether to return the Values corresponding to Indices. 0 indicates no return, and 1 indicates return (when rv is 1, position-level topk real scores are output). Value domain: {0,1}. Default value: 0. | int64 | - |
| candidate_topk_blocks | int | Optional | Number of candidate blocks in the two-level TopK candidate source mode. When not passed (None), the compatibility path is used and a 2-tuple is returned; when -1 (disabled) is passed, a 4-tuple is returned with the last two outputs as empty placeholders; when enabled, the value must be within (0, 2048] and a multiple of 64, and topk must be less than or equal to 2048. | int64 | - |
| candidate_block_size | int | Optional | Candidate block size, that is, the number of positions contained in each candidate block in the compressed K space. A power of 2 within [2, 64] is supported, and the default value is 8. It takes effect only in the candidate path and must be consistent with the configuration of the downstream consumer operator sparse_lightning_indexer. | int64 | - |

## Return Values

### lightning_indexer_metadata

| Name | Type | Required/Optional | Description | Data type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| metadata | Tensor | Required | Indices of batch, head, and chunks of Q and K in the Attention computing task on each AI Core. The data format is ND. Non-contiguous tensors are not supported. | int32 | (length,) |

### lightning_indexer

When `candidate_topk_blocks` is not passed, a 2-tuple `(sparse_indices, sparse_values)` is returned:

| Name | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| sparse_indices | Tensor | Required | Indices output in the formula. Empty tensors are not supported. Invalid parts are filled with -1. Data format: ND. Supported shapes: (b,q_s,k_n,topk) when layout_q is BSND; (q_t,k_n,topk) when layout_q is TND. | int32 | 3/4 |
| sparse_values | Tensor | Conditional output | Values output corresponding to the Indices in the formula. When return_value is 1, position-level topk real scores are output (paired one-to-one with sparse_indices by slot); when return_value is 0, an empty tensor with a shape of (0,) is output. Invalid parts are filled with -inf. Data format: ND. Supported shapes: (b,q_s,k_n,topk) when layout_q is BSND and return_value is 1; (q_t,k_n,topk) when layout_q is TND and return_value is 1; (0,) when return_value is 0. | float | 3-4 |

When `candidate_topk_blocks` is passed (including an explicit -1 to disable the mode), a 4-tuple `(sparse_indices, sparse_values, candidate_block_indices, candidate_block_length)` is returned:

| Name | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| sparse_indices | Tensor | Required | Same as in the 2-tuple return; the candidate mode does not affect its result. | int32 | 3-4 |
| sparse_values | Tensor | Conditional output | return_value is relaxed (value domain {0,1}): when rv is 1, position-level topk real scores are output (paired one-to-one with sparse_indices by slot, FLOAT32); when rv is 0, it is always an empty tensor with a shape of (0,). Invalid parts are filled with -inf. Supported shapes: (b,q_s,k_n,topk) when rv is 1 and layout_q is BSND; (q_t,k_n,topk) when rv is 1 and layout_q is TND; (0,) when rv is 0. | float | 3-4 |
| candidate_block_indices | Tensor | Conditional output | When candidate_topk_blocks is enabled, outputs the candidate block indices: relative block numbers in the compressed K position space within a batch (block j covers [j×candidate_block_size, (j+1)×candidate_block_size)), with invalid slots filled with -1, without adding output_idx_offset, and the slot order is not a consumption constraint. This output is not affected by return_value. Supported shapes: (b,q_s,k_n,candidate_topk_blocks) when enabled and layout_q is BSND; (q_t,k_n,candidate_topk_blocks) when enabled and layout_q is TND; (0,) when disabled. | int32 | 3-4 |
| candidate_block_length | Tensor | Required | Reserved output. It is always an empty tensor and is not consumed by the kernel. | int32 | 1 |

## Constraints

- Deterministic computation and batch consistency:
  - Deterministic implementation is used by default, and multiple calls with the same input produce consistent results.
  <!-- npu="A3,910b" id9 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: batch consistency: call `torch_npu.npu.set_deterministic_level(3)` to enable batch consistency. After it is enabled, the computation result is independent of the batch size and position.
  <!-- end id9 -->
- This API supports use in inference scenarios.
- This API supports calls in single-operator mode and TorchAir (aclgraph) graph mode.
- The lightning_indexer_metadata API must be used together with the lightning_indexer operator.
- b (batch) indicates the batch size of input samples.
- When layout_q is TND, cu_seqlens_q must be a cumulative array (the first element is 0, non-decreasing); when layout_q is BSND, it must be [0, the valid Q length of each sample], with each length not exceeding q_s. When layout_k is TND, cu_seqlens_k must be a cumulative array (the first element is 0, non-decreasing); when layout_k is BSND, it is not supported to pass it in.
- The values of seqused_q and seqused_k indicate the number of valid tokens in each batch.
- cmp_residual_k must satisfy cmp_residual_k\[i\] < cmp_ratio.
- For details about the mask mode indicated by mask_mode, see [sparseMode Introduction](../../../docs/en/context/sparse_mode_introduction.md).
- k (in the PA_BBND scenario) supports non-contiguous data on axis 0; block_size supports [16, 1024] and must be a multiple of 16.
- The data types of q and k must be consistent.
- The TopK sorting process of this API exhibits undefined behavior when sorting NaN values.
- When layout_q is BSND, passing cu_seqlens_q is not supported on <term>Ascend 950PR&950DT products</term>; when layout_k is BSND or PA_BBND, passing cu_seqlens_k is not supported on <term>Ascend 950PR&950DT products</term>.
- When the input cmp_ratio > 1 and mask_mode = 3, cmp_residual_k must be passed in; otherwise, do not pass it in.
- The invalid parts of sparse_indices are filled with -1; the invalid parts of sparse_values are filled with -inf; the invalid slots of candidate_block_indices are filled with -1.
<!-- npu="A3,910b" id7 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
  - The value range of topk currently supports only [1, 2048], as well as 3072, 4096, 5120, 6144, 7168, and 8192.
  - The lightning_indexer API currently does not support seqused_q, output_idx_offset, or max_seqlen_q. Passing in these parameters is not recommended.
  - num_heads_q = 1~64 and q_n = 1~64 are supported.
  - layout_k supports BSND, TND, and PA_BBND; when layout_k is not PA_BBND, layout_q must be the same as layout_k.
  - When layout_k is PA_BBND, seqused_k must be passed in; when layout_k is BSND, it is optional, and if not passed, S2 is used, and if passed, the valid K length of each sample is used.
  - When Q is BSND, cu_seqlens_q is optional; if not passed, S1 is used, and if passed, the format is [0, the valid Q length of each sample, ...], with each length not exceeding S1.
  - When Q is TND, cu_seqlens_q is required, and the cumulative length is used, where the difference between adjacent values is the sample length.
  - When K is BSND, cu_seqlens_k is not passed.
  - When K is TND, cu_seqlens_k is required, and the cumulative length is used, where the difference between adjacent values is the sample length.
  - cmp_ratio supports [1, 128].
  - The return_value function is supported. 0 indicates that the corresponding value is not returned, and 1 indicates that sparse_values of the FLOAT32 type is returned.
  - The two-level TopK candidate source mode can be enabled only on this series of products: passing a non-None `candidate_topk_blocks` to `lightning_indexer` returns a 4-tuple (when -1 is passed, the last two outputs are empty placeholders; when a value other than -1 is passed, the candidate source mode is enabled); when enabled, topk supports only [1, 2048]; return_value is relaxed (value domain {0,1}; when rv is 1, sparse_values outputs position-level topk real scores); when `candidate_topk_blocks` is not passed, the behavior is exactly the same as in the existing version (a 2-tuple is returned).
<!-- end id7 -->
<!-- npu="950" id8 -->
- <term>Ascend 950PR&950DT products</term>:
  - The value range of topk is currently only [1, 8192].
  - num_heads_q = 1~64 and q_n = 1~64 are supported.
  - cmp_ratio supports [1, 128].
  - When output_idx_offset is passed in, index offset values greater than or equal to 0 are supported; in addition, the following constraint must be met: after the passed index offset value is added, the obtained sparseIndice value must not exceed the maximum value of INT32.
  - When layout_q is TND, cu_seqlens_q must be passed in. If seqused_q is also passed in, ensure that the q length of each batch passed in through seqused_q does not exceed the q sequence length of each batch calculated based on cu_seqlens_q. When the q sequence length seqlen1 of a batch passed in through seqused_q is less than the q length seqlen2 calculated based on cu_seqlens_q, the TND Padding function is enabled, and the sparse_indices and sparse_values of the q output for the difference between seqlen2 and seqlen1 of the batch are all set to invalid values. In some long-sequence use cases, if too much invalid data needs to be padded, aicore execution may time out due to hardware limitations. Calculate the amount of data to be padded by (seqlen2 - seqlen1) * topk. It is recommended that this amount be less than 400 million.
  - The metadata parameter must be passed in. Its shape is (length,), where length is 8 * (aic_num + aiv_num) rounded up to a multiple of 1024. aic_num and aiv_num are the current device's AIC and AIV core counts.
  - The two-level TopK candidate source mode cannot be enabled on this series of products: passing a `candidate_topk_blocks` value other than -1 to `lightning_indexer` is rejected with an error by host-side validation.
<!-- end id8 -->

### Feature Parameter Group

|      Feature Parameter Group      |     Parameter Field Name     |
| :-------------------: | :-------------------: |
|      Common parameter group      | q, k, w, metadata, output_idx_offset, topk, layout_q, layout_k, sparse_indices, sparse_values |
|      Mask parameter group      | mask_mode |
|   SeqLens parameter group   | cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, max_seqlen_q |
|   Sparse compression parameter group    | cmp_ratio, cmp_residual_k |
| Paged Attention parameter group | block_table |
| Candidate parameter group | candidate_topk_blocks, candidate_block_size, candidate_block_indices, candidate_block_length |

### Baseline Information

#### Common Parameter Group

- Handling of empty input parameters:
    - An empty tensor refers to a required input or output whose shape size is 0, that is, any axis is 0.
    - Use cases that trigger an empty tensor will all be intercepted with errors.

- q, k, sparse_indices, and sparse_values validation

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
                <li>tensor_type supports BFLOAT16 and FLOAT16.</li>
                <li>BSND -> (b, q_s, q_n, d)</li>
                <li>TND -> (q_t, q_n, d)</li>
            </ul>
        </td>
        <td rowspan="4">            Must exist.
        </td>
        <td rowspan="4">            <ul>
                <li>The data types of q and k must be the same.</li>
                <li>For layout validation rules, see the layout matching relationship table.</li>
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
        <td>k</td>
        <td rowspan="1">            <ul>
                <li>tensor_type supports BFLOAT16 and FLOAT16.</li>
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
                <li>tensor_type supports INT32.</li>
                <li>If layout_q is BSND, the shape of sparse_indices is (b, q_s, k_n, topk).</li>
                <li>If layout_q is TND, the shape of sparse_indices is (q_t, k_n, topk).</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>sparse_values</td>
        <td rowspan="1">            <ul>
                <li>tensor_type supports FLOAT32.</li>
                <li>If layout_q is BSND, the shape of sparse_values is (b, q_s, k_n, topk).</li>
                <li>If layout_q is TND, the shape of sparse_values is (q_t, k_n, topk).</li>
            </ul>
        </td>
    </tr>
</tbody>
</table>

layout matching relationship table:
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
        <td>          <li>BSND</li>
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
            <th>Cross-Feature Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>metadata</td>
            <td>                <ul>
                    <li>tensor_type supports only INT32.</li>
                    <li>shape is dynamically computed by lightning_indexer_metadata.</li>
                    <li><term>Ascend 950PR&950DT products</term>: must be passed in; otherwise, it is intercepted by host-side validation.</li>
                    <li><term>Atlas A3 products</term>, <term>Atlas A2 products</term>: optionally passed in, the kernel does not consume it, and None can be passed (if passed in, it must be consistent with the result generated by lightning_indexer_metadata).</li>
                </ul>
            </td>
            <td>Optional parameter</td>
            <td>None</td>
            <td>Must be consistent with the result generated by lightning_indexer_metadata when passed in.</td>
        </tr>
    </tbody>
</table>

mask_mode parameter description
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
                    <li>The supported input value range is only 0 and 3, and the default value is 0.</li>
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
            <td rowspan="6">Optional parameter</td>
            <td rowspan="6">None</td>
            <td rowspan="2">None</td>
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
                    <li>Values must be non-decreasing (greater than or equal to the previous value), with the first element being 0 and the last element equal to q_t</li>
                </ul>
            </td>
             <td>                <ul>
                    <li>Required when layout_q is TND</li>
                    <li>When layout_q is BSND, passing it in is optional on Atlas A2 series products and Atlas A3 series products, and is not supported on Ascend 950PR&950DT series products</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cu_seqlens_k</td>
            <td>                <ul>
                    <li>tensor_type supports INT32</li>
                    <li>tensor_shape is (b+1,)</li>
                    <li>Only non-negative integers are supported</li>
                    <li>Values must be non-decreasing (greater than or equal to the previous value), with the first element being 0 and the last element equal to k_t</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Required when layout_k is TND</li>
                    <li>Not supported when layout_k is not TND</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>max_seqlen_q</td>
            <td rowspan="2">                <ul>
                    <li>data_type supports INT</li>
                    <li>Not yet effective; only -1 is supported</li>
                    <li>Default value: -1</li>
                </ul>
            </td>
            <td rowspan="2">                <ul>
                    <li>Currently not effective; only -1 is supported.</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

#### Paged Attention parameter group

When block_table is not empty, Paged Attention is enabled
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
            <th>Single Parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross-Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>block_table</td>
            <td>                <ul>
                    <li>tensor_type supports only INT32</li>
                    <li>tensor_shape is (b, max_num_blocks_per_seq)</li>
                    <li>The value can only be a positive integer</li>
                </ul>
            </td>
            <td>Optional parameter</td>
            <td>None</td>
            <td>                <ul>
                    <li>When PagedAttention is enabled, seqused_k must be passed in.</li>
                    <li>When PagedAttention is enabled, block_table must not be empty.</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

## Deterministic Computation

Deterministic computation is supported by default.

## Example

- Call in single-operator mode:

  ```python
  import torch
  import torch_npu
  import numpy as np
  from cann_ops_transformer.ops import lightning_indexer, lightning_indexer_metadata

  B = 2
  S1 = 64
  S2 = 130
  N1 = 16
  N2 = 1
  D = 128
  topk = 32
  cmp_ratio = 4

  # Calculate the compressed S2 length and remainder.
  S2_compressed = S2 // cmp_ratio
  res_k = S2 % cmp_ratio

  # Construct the inputs.
  q = torch.randn(B, S1, N1, D, dtype=torch.float16).npu()
  k = torch.randn(B, S2_compressed, N2, D, dtype=torch.float16).npu()
  w = torch.randn(B, S1, N1, dtype=torch.float32).npu()
  cmp_residual_k = torch.tensor([res_k] * B, dtype=torch.int32).npu()

  # Generate metadata.
  metadata = lightning_indexer_metadata(
      num_heads_q=N1,
      num_heads_k=N2,
      head_dim=D,
      topk=topk,
      cmp_residual_k=cmp_residual_k,
      batch_size=B,
      max_seqlen_q=S1,
      max_seqlen_k=S2_compressed,
      layout_q="BSND",
      layout_k="BSND",
      mask_mode=3,
      cmp_ratio=cmp_ratio
  )

  # Execute lightning_indexer.
  sparse_indices, sparse_values = lightning_indexer(
      q, k, w, topk,
      cmp_residual_k=cmp_residual_k,
      metadata=metadata,
      max_seqlen_q=-1,
      layout_q="BSND",
      layout_k="BSND",
      mask_mode=3,
      cmp_ratio=cmp_ratio,
      return_value=0
  )
  print(f"sparse_indices shape: {sparse_indices.shape}")
  ```

- Call in the two-level TopK candidate source mode (enabling is supported only on Atlas A2 products and Atlas A3 products; passing `candidate_topk_blocks` enables the mode on the same `lightning_indexer` API):

  ```python
  import torch
  import torch_npu
  from cann_ops_transformer.ops import lightning_indexer

  B = 2
  S1 = 64
  S2 = 130
  N1 = 16
  N2 = 1
  D = 128
  topk = 128
  cmp_ratio = 4
  candidate_topk_blocks = 2048  # Within (0, 2048] and a multiple of 64. If this parameter is not passed, a 2-tuple is returned (compatible); pass -1 to disable candidate.
  candidate_block_size = 8      # A power of 2 within [2, 64].

  S2_compressed = S2 // cmp_ratio
  res_k = S2 % cmp_ratio

  q = torch.randn(B, S1, N1, D, dtype=torch.float16).npu()
  k = torch.randn(B, S2_compressed, N2, D, dtype=torch.float16).npu()
  w = torch.randn(B, S1, N1, dtype=torch.float32).npu()
  cmp_residual_k = torch.tensor([res_k] * B, dtype=torch.int32).npu()

  # Pass candidate_topk_blocks to return a 4-tuple: sparse_indices, sparse_values (always empty (0,) when rv=0;
  # position-level topk real scores when rv=1), candidate_block_indices, and candidate_block_length (always empty).
  sparse_indices, sparse_values, candidate_block_indices, candidate_block_length = \
      lightning_indexer(
          q, k, w, topk,
          cmp_residual_k=cmp_residual_k,
          layout_q="BSND",
          layout_k="BSND",
          mask_mode=3,
          cmp_ratio=cmp_ratio,
          return_value=0,
          candidate_topk_blocks=candidate_topk_blocks,
          candidate_block_size=candidate_block_size
      )
  print(f"candidate_block_indices shape: {candidate_block_indices.shape}")  # (B, S1, N2, candidate_topk_blocks)
  ```

- Call in TorchAir (aclgraph) graph mode:

  ```python
  import torch
  import torch_npu
  import numpy as np
  import torchair
  from cann_ops_transformer.ops import lightning_indexer, lightning_indexer_metadata

  B = 2
  S1 = 64
  S2 = 130
  N1 = 16
  N2 = 1
  D = 128
  topk = 32
  cmp_ratio = 4

  S2_compressed = S2 // cmp_ratio
  res_k = S2 % cmp_ratio

  q = torch.randn(B, S1, N1, D, dtype=torch.float16).npu()
  k = torch.randn(B, S2_compressed, N2, D, dtype=torch.float16).npu()
  w = torch.randn(B, S1, N1, dtype=torch.float32).npu()
  cmp_residual_k = torch.tensor([res_k] * B, dtype=torch.int32).npu()

  class LightningIndexerNetwork(torch.nn.Module):
      def __init__(self):
          super(LightningIndexerNetwork, self).__init__()

      def forward(self, q, k, w, cmp_residual_k):
          metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
              num_heads_q=N1,
              num_heads_k=N2,
              head_dim=D,
              topk=topk,
              cmp_residual_k=cmp_residual_k,
              batch_size=B,
              max_seqlen_q=S1,
              max_seqlen_k=S2_compressed,
              layout_q="BSND",
              layout_k="BSND",
              mask_mode=3,
              cmp_ratio=cmp_ratio
          )

          return torch.ops.cann_ops_transformer.lightning_indexer(
              q, k, w, topk,
              cmp_residual_k=cmp_residual_k,
              metadata=metadata,
              max_seqlen_q=-1,
              layout_q="BSND",
              layout_k="BSND",
              mask_mode=3,
              cmp_ratio=cmp_ratio,
              return_value=1
          )

  from torchair.configs.compiler_config import CompilerConfig
  config = CompilerConfig()
  config.mode = "reduce-overhead"
  npu_backend = torchair.get_npu_backend(compiler_config=config)
  torch._dynamo.reset()
  # Compile the entire network with the TorchAir graph-mode backend: fullgraph=True requires full-graph conversion,
  # and dynamic=False fixes the input shape to reduce recompilation.
  npu_mode = torch.compile(LightningIndexerNetwork(), fullgraph=True, backend=npu_backend, dynamic=False)
  sparse_indices, sparse_values = npu_mode(q, k, w, cmp_residual_k)
  print(f"sparse_indices shape: {sparse_indices.shape}")
  ```
