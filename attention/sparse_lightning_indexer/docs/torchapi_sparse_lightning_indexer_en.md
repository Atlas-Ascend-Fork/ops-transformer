# sparse_lightning_indexer

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:20:43.252Z pushedAt=2026-11-25T07:56:02.006Z nl=2 -->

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

- **Description**:

  `sparse_lightning_indexer` (candidate consumer) consumes the candidate block indices output by the
  source operator (`lightning_indexer`, that is, aclnnLightningIndexerV3 candidate mode)
  on the LightningIndexerV2 weighted ReLU scoring framework. It performs leak-free in-candidate TopK
  (reachable positions that hit candidate blocks participate in sorting with true scores;
  **non-candidate block indices never enter the topk output**; when the valid count in candidate is
  insufficient for topk, the remaining slots are filled with -1),
  and outputs the top-k indices of each query row and the TopK scores (when `return_value=1`).

- **Formula** (for each batch b and query row i, N2=1):

  $$
  \begin{aligned}
  score(b,i,:) &= \mathrm{DoReduce}(W \odot ReLU(Q_{index} @ K_{index}^{T})) \in \R^{S_2} \\
  score'(b,i,p) &= \begin{cases}
      score(b,i,p) & p < vl(b,i) \text{ and } \lfloor p / blockSize \rfloor \in candSet(b,i) \\
      -\infty      & \text{ otherwise (} p \geq vl(b,i) \text{, or reachable but not in candidate)}
  \end{cases} \\
  nvalid(b,i) &= \left|\{\, p : score'(b,i,p) > -\infty \,\}\right| \\
  sparseIndices(b,i,k) &= \begin{cases}
      \mathrm{topK}(score'(b,i,:))_k & k < \min(topk,\ nvalid(b,i)) \\
      -1 & \min(topk,\ nvalid(b,i)) \le k < topk
  \end{cases} \\
  sparseValues(b,i,k) &= \begin{cases}
      score(b,i,\ sparseIndices(b,i,k)) & k < \min(topk,\ nvalid(b,i)),\ return\_value=1 \\
      \text{ always empty tensor } (0,) & return\_value=0
  \end{cases}
  \end{aligned}
  $$

  Here `vl(b,i)` is the reachable prefix length of the row (derived from causal mask, seqused_k/cu_seqlens_k, and cmp_ratio),
  `blockSize` = `candidate_block_size`, and `candSet` is the set of candidate block numbers (duplicates/out-of-bounds/-1 are treated as "non-candidate").

- **Call flow**: first call `lightning_indexer` (source, candidate_topk_blocks not -1) to generate candidate block indices,
  then use its third output `candidate_block_indices` as the input of this API to complete the consumer computation. Both sides must be paired within the same forward.

## Prototype

```python
cann_ops_transformer.sparse_lightning_indexer(
    q,
    k,
    w,
    topk,
    candidate_block_indices,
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
    candidate_block_length=None,
    candidate_block_size=8
) -> (Tensor, Tensor)
```

Returns `(sparse_indices, sparse_values)`:

- `sparse_indices`: INT32, BSND `[B,S1,N2,topk]` / TND `[T,N2,topk]` (leak-free TopK indices, all invalid slots uniformly -1);
- `sparse_values`: when `return_value=0` (or default), always an empty tensor `(0,)`; when `return_value=1`,
  same shape as `sparse_indices`, FLOAT32, valid slots are the true TopK scores of selected positions, and -1 slots have their corresponding bits filled with 0.

## Parameters

>**Description:**<br>
>
>- The dimension meanings of the q, k, and w parameters are consistent with `lightning_indexer`: b (batch size), q_s/q_t (sequence length/cumulative sum of q), k_s/k_t (sequence length/cumulative sum of k), q_n/k_n (number of heads of q/k), d (head dim, currently only 128 is supported).
>- In the PageAttention use case, the shape of k is (block_num, block_size, k_n, d), where block_num is the total number of blocks and block_size is the number of tokens in one block (value in [16, 1024] and a multiple of 16).

|  Parameter   | Type|  Required/Optional |    Description    |     Data Type    |   Dimension (Shape)   |
|---------|------------|----------|---------------|---------------|------------|
|  q  |  Tensor |  Required  |  Input Q in the formula (same as `lightning_indexer`). Empty tensors are not supported. When layout_q is BSND, the shape is (b,q_s,q_n,d); when layout_q is TND, the shape is (q_t,q_n,d).  |   bfloat16, float16 (consistent with k)   |  3-4  |
|  k  |  Tensor |  Required  |  Input K in the formula (same as `lightning_indexer`). Empty tensors are not supported. When layout_k is BSND, the shape is (b,k_s,k_n,d); when layout_k is TND, the shape is (k_t,k_n,d); when layout_k is PA_BBND, the shape is (block_num,block_size,k_n,d), and only under PA_BBND does axis 0 support non-contiguity.  |   bfloat16, float16   |  3-4  |
|  w  |  Tensor |  Required  |  Input W in the formula (same as `lightning_indexer`). Empty tensors are not supported. When layout_q is BSND, the shape is (b,q_s,q_n); when layout_q is TND, the shape is (q_t,q_n).  |   float   |  2-3  |
|  topk  |  int  |  Required  |  The k value of TopK, value in (0, 2048].  |   int64   |  -  |
|  candidate_block_indices  |  Tensor  |  Required  |  Candidate block indices, directly connected from the third output of the source operator `lightning_indexer`. Empty tensors are not supported. When layout_q is BSND, the shape is (b,q_s,k_n,candBlocks); when layout_q is TND, the shape is (q_t,k_n,candBlocks).  |   int32   |  3-4  |
|  cu_seqlens_q  |  Tensor  |  Optional  |  Prefix sum of q valid lengths, the first element is fixed to 0. Mandatory when layout_q is TND. Shape is (b+1,).  |   int32   |  1  |
|  cu_seqlens_k  |  Tensor  |  Optional  |  Prefix sum of k valid lengths, the first element is fixed to 0. Mandatory when layout_k is TND, reports an error when passed under BSND, and is not passed under PA_BBND. Shape is (b+1,).  |   int32   |  1  |
|  seqused_q  |  Tensor  |  Optional  |  Reserved bit for API alignment. This operator (arch22) does not support passing it; any non-None value is rejected by host-side validation. Keep it None.  |   int32   |  -  |
|  seqused_k  |  Tensor  |  Optional  |  Actual (compressed) length of k per batch. Mandatory when layout_k is PA_BBND; optional under BSND, and when passed it participates in the k valid length computation (actS2Orig = seqused_k×cmp_ratio + cmp_residual_k). Not supported when layout_k is TND; any non-None value is rejected by host-side validation (TND scores by the cu_seqlens_k difference and does not consume seqused_k). Shape is (b,).  |   int32   |  1  |
|  cmp_residual_k  |  Tensor  |  Optional  |  Remainder of the pre-compression token count of k divided by cmp_ratio. The host side does not validate shape/dtype (cross-operator constraint). Shape is (b,).  |   int32   |  1  |
|  block_table  |  Tensor  |  Optional  |  Block mapping table used for KV storage in PageAttention. Mandatory when layout_k is PA_BBND (dim0 must equal b), reports an error when passed in non-PA mode. Shape is (b, max_block_num_per_seq).  |   int32   |  2  |
|  output_idx_offset  |  Tensor  |  Optional  |  Reserved bit for API alignment. This operator (arch22) does not support passing it; any non-None value is rejected by host-side validation (output indices are not offset). Keep it None.  |   int32   |  -  |
|  metadata  |  Tensor  |  Optional  |  Reserved bit for API alignment. This operator (arch22) does not consume metadata (arch22 uses runtime cores). Passing a non-empty tensor is rejected by host-side validation. Keep it None.  |   int32   |  -  |
|  max_seqlen_q  |  int  |  Optional  |  Maximum sequence length of q. Only -1 (default) is supported; any value other than -1 is rejected by host-side validation (the arch22 kernel does not consume it).  |   int64   |  -  |
|  layout_q  |  str  |  Optional  |  Data layout of q. Supports BSND and TND, default is BSND.  |   string   |  -  |
|  layout_k  |  str  |  Optional  |  Data layout of k. Supports BSND, TND, and PA_BBND, default is BSND; when not PA_BBND, it must be consistent with layout_q.  |   string   |  -  |
|  mask_mode  |  int  |  Optional  |  Mask mode. 0 means no mask, 3 means rightDownCausal (causal) mask, default is 0.  |   int64   |  -  |
|  cmp_ratio  |  int  |  Optional  |  Compression multiple of k, value in (0, 128] and must be a power of 2, default is 1; must remain consistent with the source-side configuration.  |   int64   |  -  |
|  return_value  |  int  |  Optional  |  Whether to output TopK scores, value ∈ {0,1}, default is 0; 1 = sparse_values outputs the true TopK scores of selected positions (same shape as sparse_indices, -1 slots have their corresponding bits as 0), other values are rejected with an error.  |   int64   |  -  |
|  candidate_block_length  |  Tensor  |  Optional  |  Reserved API, only None or an empty tensor with numel==0 (non-empty reports an error). Shape is (0,).  |   int32   |  1  |
|  candidate_block_size  |  int  |  Optional  |  Candidate block granularity, that is, the number of positions contained in each candidate block in the compressed K space. A power of 2 in [2,64] (2/4/8/16/32/64), default is 8; must be consistent with the source side.  |   int64   |  -  |

## Return Values

|  Parameter   | Type|  Required/Optional |    Description    |     Data Type    |   Dimension (Shape)   |
|---------|------------|----------|---------------|---------------|------------|
|  sparse_indices  |  Tensor  |  Required  |  Topk index output (leak-free TopK). Valid slots are reachable in-candidate positions sorted by score in descending order; all invalid slots (unreachable/reachable but non-candidate) are uniformly filled with -1, when the valid count in candidate is insufficient for topk the remaining slots are all -1 (no out-of-candidate index is output), and fully invalid rows output all -1. When layout_q is BSND, the shape is (b,q_s,k_n,topk); when layout_q is TND, the shape is (q_t,k_n,topk).  |   int32   |  3-4  |
|  sparse_values  |  Tensor  |  Required  |  <li>When return_value=0 (or default), always an empty tensor (0,); when return_value=1, same shape as sparse_indices, valid slots are the true TopK scores of selected positions (directly output from the fp32 scoring domain), and -1 slots have their corresponding bits filled with 0.</li><li>Shape is 1 (return_value=0) or 3-4 (return_value=1)</li>  |   float   |  1 or 3-4  |

## Constraints

- This API supports use in inference scenarios.
- This API can be called in single-operator mode.
- `candidate_block_indices` is mandatory and INT32; candBlocks (last dimension of the shape) ∈ (0, 2048] and a multiple of 64
  (derived from the input shape, no attribute); value range [0,numBlocks) or -1, slots are unordered, and duplicate/out-of-bounds/-1 dirty data is a cross-operator constraint
  (host/device does not validate, out-of-bounds candidates are naturally degraded as non-candidate).
- `candidate_block_size` ∈ {2,4,8,16,32,64}, default 8; must be consistent with the source side.
- `topk` ∈ (0, 2048]; `return_value` ∈ {0,1} (default 0), other values are rejected with an error
  ("Return_value only supports 0 or 1").
- `candidate_block_length` is reserved, only None or an empty tensor with numel==0 (non-empty reports an error).
- `cmp_ratio` is strictly validated by this operator's host as (0, 128] and a power of 2; the upstream source operator's host only validates (0, 128], and the configurations on both sides must remain consistent.
- seqused_q / output_idx_offset / metadata / max_seqlen_q≠-1 are rejected by arch22 host-side validation (keep the default). seqused_k with a non-None value is also rejected by host-side validation when layout_k is TND.
- Other constraints (layout combinations, PA block_table, N2=1, head_dim=128, etc.) are the same as the upstream operator `lightning_indexer`,
  see the aclnn document [aclnnSparseLightningIndexer.md](aclnnSparseLightningIndexer_en.md).

## Deterministic Computation

- Deterministic computation: Deterministic computation is supported by default.

## Examples

- Single-operator mode call (source + consumer pairing, only Atlas A2/A3 products support enabling candidate):

  ```python
  import torch
  import torch_npu
  import cann_ops_transformer

  q = torch.randn(2, 8, 8, 128, dtype=torch.float16).npu()
  k = torch.randn(2, 2048, 1, 128, dtype=torch.float16).npu()
  w = torch.rand(2, 8, 8, dtype=torch.float32).npu()

  # source (lightning_indexer candidate mode, only Atlas A2/A3 support enabling): generate candidate block indices (paired with
  # consumer within the same forward; returns a 4-tuple, the third output candidate_block_indices is the candidate input of consumer)
  sparse_idx, _, cand, _ = torch.ops.cann_ops_transformer.lightning_indexer(
      q, k, w, 128, candidate_topk_blocks=2048, candidate_block_size=8,
      mask_mode=3, cmp_ratio=1)

  # consumer: consume candidates, output leak-free topk (metadata defaults to None for pure passthrough, the arch22 kernel does not consume it)
  out_idx, out_val = cann_ops_transformer.sparse_lightning_indexer(
      q, k, w, 128, cand,
      candidate_block_size=8, mask_mode=3, cmp_ratio=1)

  # return_value=1: sparse_values outputs true TopK scores (same shape as sparse_indices, fp32;
  # valid slots are the true scores of selected positions, -1 slots have their corresponding bits as 0)
  out_idx, out_val = cann_ops_transformer.sparse_lightning_indexer(
      q, k, w, 128, cand,
      candidate_block_size=8, mask_mode=3, cmp_ratio=1, return_value=1)
  ```
