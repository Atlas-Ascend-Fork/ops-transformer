# quant_sparse_lightning_indexer

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:11:50.980Z pushedAt=2026-11-25T07:56:01.933Z nl=2 -->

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

- Description: This API is used in the second level of a two-level TopK scheme (first filter by block, then filter within the block). It computes the weighted correlation between the quantized Query and Key within the candidate blocks given by the first level, and selects token-level indices for sparse attention.
- Call flow: After obtaining the candidate block indices and their valid lengths, call [quant_sparse_lightning_indexer_metadata](../../quant_sparse_lightning_indexer_metadata/docs/torchapi_quant_sparse_lightning_indexer_metadata_en.md) to generate the current-level core division information, and then pass the candidate input and metadata into this API.
- Formula (for each batch b and query row i):

  $$
  \begin{aligned}
  score(b,i,:) &= \mathrm{DoReduce}(W \odot \mathrm{ReLU}(Scale_Q \odot Scale_K^T \odot (Q_{index}^{Quant} @ (K_{index}^{Quant})^{T}))) \\
  score'(b,i,p) &=
  \begin{cases}
      score(b,i,p) & \lfloor p / candidateBlockSize \rfloor \in candSet(b,i) \\
      -\infty      & \text{ others (not participate in selection)}
  \end{cases} \\
  nvalid(b,i) &= \left|\{\, p : score'(b,i,p) > -\infty \,\}\right| \\
  sparseIndices(b,i,k) &=
  \begin{cases}
      \mathrm{topK}(score'(b,i,:))_k & k < \min(topk,\ nvalid(b,i)) \\
      -1 & \min(topk,\ nvalid(b,i)) \le k < topk
  \end{cases}
  \end{aligned}
  $$

  Here `candidateBlockSize` = attribute `candidate_block_size`, and `candSet` is the set of candidate block numbers.

  `DoReduce` indicates summation along the head dimension of Query, and `topK` returns the Key position indices. Positions that do not satisfy the valid sequence length and mask constraints do not participate in selection. For candidate input rules and output order, see [Constraints](#constraints).

## Prototype

```python
cann_ops_transformer.quant_sparse_lightning_indexer(
    query,
    key,
    weights,
    query_dequant_scale,
    key_dequant_scale,
    topk,
    quant_mode,
    *,
    candidate_block_indices=None,
    candidate_block_length=None,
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
    candidate_block_size=8,
    return_value=0
) -> Tuple[Tensor, Tensor]
```

## Parameters

b indicates the batch quantity, q_s and k_s indicate the sequence lengths of Query and Key respectively, q_t and k_t indicate the total number of tokens under the TND layout, and q_n and k_n indicate the number of heads. d indicates the logical dimension of the attention head, which currently only supports 128. d_q and d_k indicate the physical last dimension size after storage, block_num indicates the total number of physical pages, and block_size indicates the number of tokens per page.

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| query | Tensor | Required | Quantized input $Q_{index}^{Quant}$ in the formula. Empty tensor not supported. Data format: ND. | int8, float4_e2m1 | When layout_q is BSND, the shape is (b,q_s,q_n,d_q); when layout_q is TND, the shape is (q_t,q_n,d_q) |
| key | Tensor | Required | The quantized input $K_{index}^{Quant}$ in the formula. Empty tensors are not supported. The data format is ND. For non-contiguous and paged storage specifications, see Constraints. | int8, float4_e2m1 | When layout_k is BSND, the shape is (b,k_s,k_n,d_k); when layout_k is TND, the shape is (k_t,k_n,d_k); for the storage shape of the PA_BBND layout, see Constraints |
| weights | Tensor | Required | Weight coefficient $W$ in the formula. Empty tensor not supported. Data format: ND. | float16, float32 | shape is (b,q_s,q_n) when layout_q is BSND; shape is (q_t,q_n) when layout_q is TND |
| query_dequant_scale | Tensor | Required | $Scale_Q$ in the formula, indicating the dequantization coefficient of the Index query. Empty tensors are not supported. The data format is ND. | float16, float8_e8m0 | When quant_mode is 5, if layout_q is BSND, the shape is (b,q_s,q_n,d/64,2); if layout_q is TND, the shape is (q_t,q_n,d/64,2). When quant_mode is 2, the shape is the same as weights |
| key_dequant_scale | Tensor | Required | $Scale_K$ in the formula, indicating the dequantization coefficient of the Index key. When quant_mode is 5 and layout_k is PA_BBND, pass in an empty Tensor; in other scenarios, empty tensors are not supported. The data format is ND. For non-contiguous specifications, see Constraints. | float16, float8_e8m0 | When quant_mode is 5, if layout_k is BSND, the shape is (b,k_s,k_n,d/64,2); if layout_k is TND, the shape is (k_t,k_n,d/64,2); if layout_k is PA_BBND, the shape is (0,). When quant_mode is 2, the shape is (block_num,block_size,k_n) |
| topk | int | Required | Indicates the number of key token indices to retain in the topK phase. Currently supports [1, 8192]. | int64 | - |
| quant_mode | int | Required | Indicates the quantization mode. Currently supports 2/5. 2 indicates qk: int8 per-token-head, scale: fp16, weights: fp16; 5 indicates qk: mxfp4(e2m1), scale: fp8(e8m0). | int64 | - |
| candidate_block_indices | Tensor | Optional | The candidate logical block indices output by the first-level operator. The default value is None, and it must be passed in during actual calls, corresponding to candidate_block_size. The data format is ND. For validity requirements, see Constraints. | int32 | BSND: (b,q_s,k_n,2048), TND: (q_t,k_n,2048) |
| candidate_block_length | Tensor | Optional | The actual valid candidate block count of each row, with a value range of [0,2048]. The default value is None. The data format is ND. For input rules, see Constraints. | int32 | BSND: (b,q_s,k_n), TND: (q_t,k_n), or an empty Tensor |
| cu_seqlens_q | Tensor | Optional | The cumulative sum of the valid token counts of query in the current batch and preceding batches. The value of each subsequent element must be greater than or equal to the value of the preceding element. Required only when layout_q is TND, and the first value is fixed to 0. The data format is ND. Not passed in when layout_q is BSND. | int32 | (b+1,) |
| cu_seqlens_k | Tensor | Optional | The cumulative sum of the valid token counts of key in the current batch and preceding batches. The value of each subsequent element must be greater than or equal to the value of the preceding element. Required only when layout_k is TND, and the first value is fixed to 0. The data format is ND. Not passed in for other layouts. | int32 | (b+1,) |
| seqused_q | Tensor | Optional | The actual used length of query in different batches. The valid token count of each batch does not exceed the S dimension size in query and is not less than 0. The data format is ND. | int32 | (b,) |
| seqused_k | Tensor | Optional | The actual used length of key in different batches. The valid token count of each batch does not exceed the S dimension size in key and is not less than 0. The data format is ND. For input rules when layout_k is PA_BBND, see Constraints. | int32 | (b,) |
| cmp_residual_k | Tensor | Optional | Indicates the remainder of the number of key tokens before compression divided by cmp_ratio, which must satisfy 0 \<= cmp_residual_k\[i\] \< cmp_ratio. Used when mask_mode is 3 and cmp_ratio is not 1. The data format is ND. | int32 | (b,) |
| block_table | Tensor | Optional | Indicates the block mapping table used for KV storage in PageAttention. The default value is None. The data format is ND. For input rules, see Constraints. | int32 | (b,max_block_num_per_seq) |
| output_idx_offset | Tensor | Optional | Indicates the offset to be added to the output indices of the topK result. It is applied only to valid indices, and invalid indices remain -1. The default value is None, indicating no offset is applied. The data format is ND. | int32 | BSND: (b,q_s,k_n), TND: (q_t,k_n) |
| metadata | Tensor | Optional | The core division information generated by quant_sparse_lightning_indexer_metadata, including the number of cores used, the block size, and the task start and end positions of each core. Empty tensors are not supported. The data format is ND. | int32 | (1024,) |
| max_seqlen_q | int | Optional | The maximum sequence length of query. -1 indicates any possible length, and the default value is -1. | int64 | - |
| layout_q | str | Optional | Identifies the data layout of the input query. Supports BSND and TND. The default value is BSND. | string | - |
| layout_k | str | Optional | Identifies the data layout of the input key. Supports BSND, TND, and PA_BBND. The default value is BSND. In non-paged scenarios, it must be the same as layout_q. | string | - |
| mask_mode | int | Optional | Mask mode. 0 indicates the defaultMask mode, and 3 indicates the rightDownCausal mode. Default value is 0. | int64 | - |
| cmp_ratio | int | Optional | Used for sparse computation, indicating the compression multiple of key. The default value is 1, indicating no compression. The value range is [1, 128]. | int64 | - |
| candidate_block_size | int | Optional | The number of logical Key positions contained in each candidate block. It must use the same configuration as the first-level operator. The default value is 8, and currently only 8 is supported. | int64 | - |
| return_value | int | Optional | Indicates whether to return the sparse_values corresponding to sparse_indices. 0 indicates not returning, and 1 indicates returning the value. The default value is 0. | int64 | - |

## Return Values

Returns (sparse_indices, sparse_values).

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| sparse_indices | Tensor | Required | The token index output within the candidate range. Invalid parts are filled with -1. The data format is ND. | int32 | When layout_q is BSND: (b,q_s,k_n,topk); when layout_q is TND: (q_t,k_n,topk) |
| sparse_values | Tensor | Optional | The scores corresponding to sparse_indices. When return_value is 1, the corresponding scores are output, and invalid parts are filled with -inf; when return_value is 0, an empty Tensor is returned. The data format is ND. | bfloat16 | When return_value is 1, the same as sparse_indices; when return_value is 0, (0,) |

## Constraints

- This API supports single-operator mode calls in inference scenarios.
- All input tensors must be on the same NPU device.
- `query`, `weights`, `query_dequant_scale`, and `candidate_block_indices` must be contiguous.
- `candidate_block_indices` must be passed in, and `metadata` must be generated by [quant_sparse_lightning_indexer_metadata](../../quant_sparse_lightning_indexer_metadata/docs/torchapi_quant_sparse_lightning_indexer_metadata_en.md). It cannot be mixed with the metadata of the first-level operator.
- The head count of `key` is 1, and the logical head dimension of both Query and Key is 128.
- When `mask_mode` is 3 and `cmp_ratio` is not 1, `cmp_residual_k` must be passed in.

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>:
  - `quant_mode` only supports 5. `query` and non-paged `key` support float4_e2m1, and the physical last dimension size is 64.
  - `weights` only supports float32. `query_dequant_scale` and non-paged `key_dequant_scale` support float8_e8m0.
  - The head count of Query only supports [1,32].
  - When `layout_k` is PA_BBND, `key` is stored as uint8 with the shape (block_num,block_size/8,544). `block_size` is a multiple of 16 within [16,1024]. The 512-byte Key data and 32-byte dequantization coefficient of every 8 tokens are stored together, and `key_dequant_scale` must be passed in as an empty uint8 Tensor.
  - When `layout_k` is PA_BBND, `seqused_k` and a non-empty `block_table` must be passed in, and `cu_seqlens_k` is not supported.
  - Non-paged layouts do not support passing in `block_table`.
  - When `layout_k` is TND or BSND, `key` and `key_dequant_scale` must be contiguous. When `layout_k` is PA_BBND, `key` only supports non-contiguity on axis 0, and the stride of axis 0 must not be less than the capacity of a single page.
  - `candidate_block_length` must be passed in and contiguous, and each element indicates the actual valid candidate count of the corresponding row. The first `candidate_block_length` candidate block indices of the corresponding row must be valid and non-repeating, and the candidate capacity cannot be used in place of the actual valid candidate count.
  - `return_value` supports 0 and 1. The output indices are not guaranteed to be sorted by score, and the returned scores correspond to the indices item by item.
  - `cmp_residual_k` is passed in only when `mask_mode` is 3 and `cmp_ratio` is not 1, and is not passed in in other cases.
  - After obtaining the first-level candidate indices and the actual valid candidate count, generate the current-level metadata, and then call the computation API. After the candidate valid length or sequence information changes, the metadata must be regenerated.
  - Supports aclgraph graph mode calls.
<!-- end id7 -->

<!-- npu="A3,910b" id8 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
  - `quant_mode` only supports 2. `query` and `key` only support int8, and the physical last dimension size is 128. `weights`, `query_dequant_scale`, and `key_dequant_scale` only support float16.
  - The head count of Query only supports 32 and 64. `topk` only supports [1,2048].
  - `layout_k` only supports PA_BBND. The shape of `key` is (block_num,block_size,1,128), and `block_size` is an integer multiple of 16. `block_table` and `seqused_k` must be passed in.
  - `key` and `key_dequant_scale` support non-contiguous tensors with padding on axis 0, and the remaining axes must be contiguous.
  - `candidate_block_length` is a reserved parameter. Keep the default value None or pass in an empty Tensor. A non-empty Tensor is not supported.
  - `cmp_ratio` only supports 1, 2, 4, 8, 16, 32, 64, and 128.
  - Candidate block indices use -1 to identify invalid items. Invalid or out-of-range candidates do not participate in computation.
  - `return_value` only supports 0. The output valid indices are sorted in descending order by the corresponding score.
  - Graph mode is not supported.
<!-- end id8 -->

## Deterministic Computation

- Deterministic computation: Deterministic computation is supported by default.

## Examples

<!-- npu="A3,910b" id9 -->
### Atlas A2/A3 products

  ```python
  import torch
  import torch_npu
  import cann_ops_transformer

  b, s1, n1, d = 2, 8, 64, 128
  pages_per_batch, block_size, n2 = 4, 64, 1
  block_num = b * pages_per_batch
  key_length = pages_per_batch * block_size
  topk = 2048

  q = torch.randint(-128, 127, (b, s1, n1, d), dtype=torch.int8).npu()
  k = torch.randint(-128, 127, (block_num, block_size, n2, d), dtype=torch.int8).npu()
  w = torch.rand(b, s1, n1, dtype=torch.float16).npu()
  q_scale = torch.rand(b, s1, n1, dtype=torch.float16).npu()
  k_scale = torch.rand(block_num, block_size, n2, dtype=torch.float16).npu()
  seqused_k = torch.full((b,), key_length, dtype=torch.int32).npu()
  block_table = torch.arange(block_num, dtype=torch.int32).npu().reshape(b, pages_per_batch)

  # Construct candidate blocks covering all valid Key positions. In actual use, use the first-level candidate output.
  candidate_count = key_length // 8
  cand = torch.full((b, s1, n2, 2048), -1, dtype=torch.int32).npu()
  cand[..., :candidate_count] = torch.arange(candidate_count, dtype=torch.int32).npu()

  # First generate the second-level core division information, then perform TopK computation within the candidate range.
  metadata = cann_ops_transformer.quant_sparse_lightning_indexer_metadata(
      num_heads_q=n1, num_heads_k=n2, head_dim=d, topk=topk, quant_mode=2,
      seqused_k=seqused_k, batch_size=b, max_seqlen_q=s1,
      max_seqlen_k=key_length, layout_q="BSND", layout_k="PA_BBND",
      mask_mode=0, cmp_ratio=1, candidate_block_size=8)
  out_idx, out_val = cann_ops_transformer.quant_sparse_lightning_indexer(
      q, k, w, q_scale, k_scale, topk, 2,
      candidate_block_indices=cand,
      seqused_k=seqused_k, block_table=block_table, metadata=metadata,
      layout_q="BSND", layout_k="PA_BBND", candidate_block_size=8)
  torch.npu.synchronize()
  print(out_idx.shape)  # torch.Size([2, 8, 1, 2048])
  print(out_val.shape)  # torch.Size([0])
  ```
<!-- end id9 -->

<!-- npu="950" id10 -->
### Ascend 950PR&950DT products

This sample uses MXFP4 (quant_mode=5), with Q in TND layout and K in PA_BBND layout. When `return_value=1`, the BF16 scores corresponding to the indices item by item are returned. In actual use, use the candidate indices and the actual valid candidate count output by the first-level operator to generate the current-level metadata, and then call the computation API.

```python
import torch
import torch_npu
from cann_ops_transformer import ops as cot

torch.npu.set_device(0)
device = "npu:0"
batch, heads, head_dim = 2, 32, 128
key_length, page_size, candidate_size = 2048, 128, 8
pages_per_batch = key_length // page_size
num_pages = batch * pages_per_batch

# Construct the quantized input and an independent physical page mapping.
q = torch.randint(0, 256, (batch, heads, head_dim // 2), dtype=torch.uint8).to(device)
key_data = torch.randint(
    0, 256, (num_pages, page_size, 1, head_dim // 2), dtype=torch.uint8
).to(device)
key_scale = torch.full(
    (num_pages, page_size, 1, 2, 2), 127, dtype=torch.uint8, device=device
)
# In PA_BBND, every 8 tokens store the 512-byte Key data and the 32-byte scale together.
k = torch.cat(
    (
        key_data.reshape(num_pages, page_size // 8, 512),
        key_scale.reshape(num_pages, page_size // 8, 32),
    ),
    dim=-1,
)
w = torch.ones((batch, heads), dtype=torch.float32, device=device)
scale_q = torch.full((batch, heads, 2, 2), 127, dtype=torch.uint8, device=device).view(
    torch.float8_e8m0fnu
)
scale_k = torch.empty((0,), dtype=torch.uint8, device=device)
cu_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
used_k = torch.full((batch,), key_length, dtype=torch.int32, device=device)
block_table = torch.arange(num_pages, dtype=torch.int32, device=device).reshape(
    batch, pages_per_batch
)

# The candidate capacity is fixed to 2048, and only the first 256 logical blocks are valid; the rest are filled with -1.
valid_candidates = key_length // candidate_size
candidates = torch.full((batch, 1, 2048), -1, dtype=torch.int32, device=device)
candidates[:, 0, :valid_candidates] = torch.arange(
    valid_candidates, dtype=torch.int32, device=device
)
lengths = torch.full((batch, 1), valid_candidates, dtype=torch.int32, device=device)
attrs = dict(
    topk=512,
    quant_mode=5,
    candidate_block_size=candidate_size,
    layout_q="TND",
    layout_k="PA_BBND",
    mask_mode=0,
    cmp_ratio=1,
    max_seqlen_q=1,
)

# Generate metadata using the current candidate length and sequence information, and then perform the computation.
metadata = cot.quant_sparse_lightning_indexer_metadata(
    num_heads_q=heads,
    num_heads_k=1,
    head_dim=head_dim,
    cu_seqlens_q=cu_q,
    seqused_k=used_k,
    batch_size=batch,
    max_seqlen_k=key_length,
    candidate_block_length=lengths,
    **attrs,
)
sparse_indices, sparse_values = cot.quant_sparse_lightning_indexer(
    q,
    k,
    w,
    scale_q,
    scale_k,
    candidate_block_indices=candidates,
    candidate_block_length=lengths,
    cu_seqlens_q=cu_q,
    seqused_k=used_k,
    block_table=block_table,
    metadata=metadata,
    return_value=1,
    **attrs,
)
torch.npu.synchronize()
print(sparse_indices.shape)  # (2, 1, 512)
print(sparse_values.shape)  # (2, 1, 512)
```
<!-- end id10 -->
