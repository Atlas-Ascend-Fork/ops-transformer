# quant_sparse_lightning_indexer_metadata

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:12:55.111Z pushedAt=2026-11-25T07:56:01.936Z nl=2 -->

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

- Description: This API generates the core-splitting information required for load balancing for [quant_sparse_lightning_indexer](../../quant_sparse_lightning_indexer/docs/torchapi_quant_sparse_lightning_indexer_en.md). It does not perform scoring or TopK computation within the candidate range.
- Call flow: Generates metadata based on the sequence information, candidate valid length, and computation attributes, and then passes it into quant_sparse_lightning_indexer. For the passing rules of the candidate valid length, see [Constraints](#constraints).

## Prototype

```python
cann_ops_transformer.quant_sparse_lightning_indexer_metadata(
    num_heads_q,
    num_heads_k,
    head_dim,
    topk,
    quant_mode,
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
    cmp_ratio=None,
    candidate_block_length=None,
    candidate_block_size=8,
) -> Tensor
```

## Parameters

b represents the batch quantity, q_s represents the physical sequence length of Query under the BSND layout, and q_t represents the total number of Query tokens under the TND layout. The parameters must be consistent with the subsequent compute API.

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| num_heads_q | int | Required | Represents the number of query heads. | int64 | - |
| num_heads_k | int | Required | Represents the number of key heads. Currently supports only 1. | int64 | - |
| head_dim | int | Required | Dimension of the attention head. Currently only supports 128. | int64 | - |
| topk | int | Required | Number of key token indices to be retained in the topK stage. Currently supports only [1, 8192]. | int64 | - |
| quant_mode | int | Required | Represents the quantization mode. Currently supports 2/5. 2 represents qk: int8 per-token-head, scale: fp16, weights: fp16; 5 represents qk: mxfp4(e2m1), scale: fp8(e8m0). | int64 | - |
| cu_seqlens_q | Tensor | Optional | Represents the cumulative prefix sum of the valid Sequence Length of query in different batches. It must be passed in only when layout_q is TND, and the first value is fixed to 0. It is not passed in when layout_q is BSND. The default value is None. The data format is ND. | int32 | (b+1,) |
| cu_seqlens_k | Tensor | Optional | Represents the cumulative prefix sum of the valid Sequence Length of key in different batches. It must be passed in only when layout_k is TND, and the first value is fixed to 0. It is not passed in under the remaining layouts. The default value is None. The data format is ND. | int32 | (b+1,) |
| seqused_q | Tensor | Optional | Represents the Sequence Length of query that actually participates in computation in different batches. The default value is None. When not passed in, the valid length is determined according to the query layout and sequence information. The data format is ND. | int32 | (b,) |
| seqused_k | Tensor | Optional | Represents the Sequence Length of key that actually participates in computation in different batches. The default value is None. The data format is ND. For the passing rules in the paging scenario, see Constraints. | int32 | (b,) |
| cmp_residual_k | Tensor | Optional | Represents the remainder of the Sequence Length of key before compression divided by cmp_ratio in different batches. It works with cmp_ratio to implement the mask and load computation of the key part. It must be passed in when cmp_ratio is not 1 and mask_mode is 3. It must satisfy 0 \<= cmp_residual_k\[i\] \< cmp_ratio. The data format is ND, and the default value is None. | int32 | (b,) |
| batch_size | int | Optional | Represents the batch quantity. The default value is None. For the derivation rules, see Constraints. | int64 | - |
| max_seqlen_q | int | Optional | Represents the maximum Sequence Length of query. -1 represents any possible length. The default value is None. When not passed in, it is handled as -1. | int64 | - |
| max_seqlen_k | int | Optional | Represents the maximum Sequence Length of key. -1 represents any possible length. The default value is None. When not passed in, it is handled as -1. | int64 | - |
| layout_q | str | Optional | Represents the arrangement format of query. Supports BSND and TND. The default value is None. When not passed in, it is handled as BSND. | string | - |
| layout_k | str | Optional | Represents the arrangement format of key. Supports BSND, TND, and PA_BBND. The default value is None. When not passed in, it is handled as BSND. In the non-paging scenario, it must be consistent with layout_q. | string | - |
| mask_mode | int | Optional | Represents the sparse mode. 0 represents No mask, and 3 represents rightDownCausal mode. The default value is None. When not passed in, it is handled as 0. | int64 | - |
| cmp_ratio | int | Optional | Represents the compression ratio of key. The value range is [1, 128], where 1 represents no compression. The default value is None. When not passed in, it is handled as 1. | int64 | - |
| candidate_block_length | Tensor | Optional | The number of actual valid candidate blocks in each row. The value range is [0, 2048]. It must correspond row by row to the candidate indices used in subsequent computation. The default value is None. The data format is ND. For the passing rules, see Constraints. | int32 | (q_t,1) for TND, (b,q_s,1) for BSND, or an empty Tensor |
| candidate_block_size | int | Optional | The number of logical Key positions included in each candidate block. It must use the same configuration as the first-level operator and subsequent computation. The default value is 8. Currently supports only 8. | int64 | - |

## Return Values

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
|--------|----------|-----------|------|----------|-------------|
| metadata | Tensor | Required | The core-splitting information of each AI Core computation task, used by the subsequent quant_sparse_lightning_indexer. The data format is ND, and contiguous storage is used. | int32 | (1024,) |

## Constraints

- This API supports single-operator mode call in the inference scenario.
- This API must be used together with [quant_sparse_lightning_indexer](../../quant_sparse_lightning_indexer/docs/torchapi_quant_sparse_lightning_indexer_en.md). The generated metadata cannot be mixed with the metadata of the first-level operator.
- `num_heads_q`, `num_heads_k`, `head_dim`, `topk`, `quant_mode`, layout, `mask_mode`, `cmp_ratio`, `candidate_block_size`, and the sequence information must be consistent with the compute API. After the related information changes, the metadata must be regenerated.
- When `mask_mode` is 3 and `cmp_ratio` is not 1, `cmp_residual_k` must be passed in.

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>:
  - `quant_mode` supports only 5, and `num_heads_q` supports only [1, 32].
  - `candidate_block_length` must be passed in. The candidate capacity cannot be used to replace the actual valid candidate quantity. After the candidate valid length changes, the metadata must be regenerated.
  - All input Tensors must be located on the same NPU device and be contiguous. The output metadata is located on the same device as the inputs.
  - Under the TND/TND layout, `batch_size` must remain None, and the batch quantity is derived from the prefix sum of Query and Key. Under the BSND layout, it is derived from the shape of `candidate_block_length`, and when explicitly passed in, it must be consistent with it. Under the TND/PA_BBND layout, it is derived from the prefix sum of Query.
  - When `layout_k` is BSND, `max_seqlen_k` must be consistent with the physical sequence length of Key.
  - When `layout_k` is PA_BBND, `seqused_k` must be passed in, and `cu_seqlens_k` is not supported.
  - `cmp_residual_k` is passed in only when `mask_mode` is 3 and `cmp_ratio` is not 1. In the remaining cases, it is not passed in.
  - Supports aclgraph graph mode call and output shape and data type derivation in Meta/Fake mode.
<!-- end id7 -->

<!-- npu="A3,910b" id8 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
  - `quant_mode` supports only 2, `num_heads_q` supports only 32 and 64, and `topk` supports only [1, 2048].
  - `layout_k` supports only PA_BBND, and `seqused_k` must be passed in.
  - `candidate_block_length` is a reserved parameter. Keep the default value None or pass in an empty Tensor. A non-empty Tensor is not supported.
  - `cmp_ratio` supports only 1, 2, 4, 8, 16, 32, 64, and 128.
  - When `batch_size` is None, it is handled as 0. When `layout_q` is BSND, the batch quantity is derived preferentially from the shape of `seqused_q`, and when not passed in, `batch_size` is used. When `layout_q` is TND, it is derived preferentially from the shape of `seqused_q`, and when not passed in, the shape of `cu_seqlens_q` is used.
  - When `layout_q` is BSND, `max_seqlen_q` must be consistent with the physical sequence length of Query.
  - Graph mode is not supported.
<!-- end id8 -->

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

```python
import torch
import torch_npu
import cann_ops_transformer as cot

torch.npu.set_device(0)
device = "npu:0"
batch, key_length = 2, 2048
# Each batch contains one Query, each row has 256 valid candidate logical blocks, and the block size is 8.
lengths = torch.full((batch, 1), 256, dtype=torch.int32, device=device)
cu_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
used_k = torch.full((batch,), key_length, dtype=torch.int32, device=device)
metadata = cot.quant_sparse_lightning_indexer_metadata(
    32, 1, 128, 512, 5,
    cu_seqlens_q=cu_q, seqused_k=used_k,
    batch_size=batch, max_seqlen_q=1, max_seqlen_k=key_length,
    candidate_block_length=lengths, candidate_block_size=8,
    layout_q="TND", layout_k="PA_BBND", mask_mode=0, cmp_ratio=1,
)
torch.npu.synchronize()
print(metadata.shape)  # (1024,)
```

For the complete supporting call of metadata and computation, see [QSLI call example](../../quant_sparse_lightning_indexer/docs/torchapi_quant_sparse_lightning_indexer_en.md#examples).
