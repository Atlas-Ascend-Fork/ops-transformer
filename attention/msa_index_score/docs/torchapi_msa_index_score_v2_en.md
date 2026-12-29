# msa\_index\_score\_v2

## Product Support Status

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

- **Description**: Encapsulates `aclnnMsaIndexScoreV2` to compute the KV block scores of the MSA Index Branch. Prefill and Decode use the same API. The API can return full scores, TopK block numbers, or TopK block numbers and their corresponding scores.
- **Formula**:

$$
S_h = \operatorname{MaxPool}_{\mathrm{block}}\left(
\widehat Q_{idx,h}\widehat K_{idx}^{T}+\mathrm{atten\_mask}
\right)
$$

$S_h$ is the maximum score within a block of the $h$-th query head. For regular floating-point inputs, the dot product is computed directly. For MXFP4, the query and key are scaled by E8M0 coefficients per each 32 elements before computation. $D$ is the logical head dim.

- **Main computation process**:

  1. Determine the visible range according to `sparse_mode`. When it is 0, no causal truncation is performed. When it is 3, invisible positions are masked by a bottom-right-aligned causal mask.
  2. Take the maximum value over the visible key rows within each logical block. The key is compressed by the caller. Each logical block covers `pool_block_size` original tokens, corresponding to `pool_block_size / compress_factor` key rows. For example, when the block length is 16 and the compression factor is 4, each block reduces at most 4 rows. In causal mode, whether a row is visible is determined by the first token covered by that row.
  3. For block length 128, output scores per head, and write high scores for the prefix block and local block. For block length 16, continue the cross-head maximum reduction, output $D^{-1/2}\log_2(e)\cdot\max_h S_h$, and keep the real scores for the prefix block and local block.
  4. When `return_choice` is 1 or 2, perform TopK over the visible blocks. For equal scores, prefer the block with the smaller block number. For block length 128, select per head and write out in ascending block number order. For block length 16, select after the cross-head reduction. When the visible blocks do not exceed `topk`, write out all of them in ascending block number order. Otherwise, keep the visible prefix and local blocks first, and move the maximum selected block number to the last valid slot.

## Prototype

```python
cann_ops_transformer.msa_index_score_v2(
    query,
    key,
    start_loc,
    *,
    block_table=None,
    query_scale=None,
    key_scale=None,
    atten_mask=None,
    actual_seq_qlen=None,
    actual_seq_klen=None,
    layout_key="BBND",
    sparse_mode=3,
    init_blocks=0,
    local_blocks=1,
    layout_query="TND",
    pool_block_size=128,
    return_choice=0,
    topk=16,
    compress_factor=1,
)
```

## Parameters

Required tensors and tensors that meet the required conditions must not be passed as `None`. The default values in the table are the Python API defaults. The data format is ND for all.

| Parameter | Type | Description | dtype | shape |
| --- | --- | --- | --- | --- |
| query | Required | $Q_{idx}$. The layout is specified by `layout_query`. | float16 / bfloat16 / int8 / float8_e4m3fn / float8_e5m2 / float4_e2m1fn_x2 / uint8 | TND `[T1, N1, D]`; BSND `[B, S1, N1, D]`; BNSD `[B, N1, S1, D]` |
| key | Required | $K_{idx}$. The layout is specified by `layout_key`. | Same dtype as query | TND `[T2, N2, D]`; BSND `[B, S2, N2, D]`; BNSD `[B, N2, S2, D]`; BBND `[NP, P, N2, D]`; BNBD `[NP, N2, P, D]` |
| start_loc | Required | The logical scoring block number where the current query of each request is located. When the token position is 129 and the block length is 128, pass 1. For block length 128, it is used to locate the local window. | int32 | `[B]` |
| block_table | Optional | The mapping from logical pages to physical pages. The value is the index of the 0-th dimension of key. | int32 | `[B, MB]` |
| query_scale | Optional | For A8C8, the per-token, per-head dequantization coefficient of Q. For MXFP4, the scaling coefficient for each group of 32 elements. | For A8C8, float32. For MXFP4, `torch.float8_e8m0fnu` or `torch.uint8` (E8M0 encoding). | For A8C8, `[Tq,Hq]`. For MXFP4, same layout as query, with the last dimension being `D/32`. |
| key_scale | Optional | For A8C8, the per-K-token dequantization coefficient. For MXFP4, the scaling coefficient for each group of 32 elements. | For A8C8, float32. For MXFP4, `torch.float8_e8m0fnu` or `torch.uint8` (E8M0 encoding). | For A8C8, paged mode `[NP,1,P]`, where `P` is the physical page length, TND `[Tk,1]` or `[Tk]`. For MXFP4, same layout as key, with the last dimension being `D/32`. |
| atten_mask | Optional | A placeholder tensor specifying a bottom-right-aligned causal mask. | int8 | `[2048, 2048]` |
| actual_seq_qlen | Required | The prefix sum of the valid query length. | int32 tensor or a Python integer list or tuple | `[B+1]` |
| actual_seq_klen | Required | Counted by the number of KV tokens before compression. For paged mode, pass the visible length of each request. For non-paged mode, pass the prefix sum. | int32 tensor or a Python integer list or tuple | Paged `[B]`; non-paged `[B+1]` |
| layout_key | Optional | Key layout. Defaults to `BBND`. | str | - |
| sparse_mode | Optional | Sparse mode. Defaults to 3. | int | - |
| init_blocks | Optional | The number of prefix blocks to force-keep. Defaults to 0. | int | - |
| local_blocks | Optional | The number of blocks in the local window. Defaults to 1. For block length 128, the right end of the window is `start_loc`. For block length 16, it is the last visible block of the current token. | int | - |
| layout_query | Optional | Query layout. Defaults to `TND`. | str | - |
| pool_block_size | Optional | The logical scoring block length, in original tokens. Defaults to 128. | int | - |
| return_choice | Optional | Output mode. Defaults to 0. | int | - |
| topk | Optional | The number of logical blocks to select. Defaults to 16. | int | - |
| compress_factor | Optional | The number of original tokens covered by each key row. Defaults to 1. | int | - |

`B` is the number of requests. `N1` / `N2` are the numbers of query / key heads. `T1` is the total number of valid query tokens. `T2` is the total number of stored rows of the TND key. `S1` / `S2` are the sequence capacities of query / key, respectively. `NP` is the number of physical pages. `P` is the number of stored rows per page. `MB` is the page table width of each request.

<!-- npu="A3,910b" id8 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
    - query and key support float16 / bfloat16, and same-dtype int8 A8C8. A8C8 key supports only TND, BBND, and BNBD, with N2 equal to 1. query supports only TND. For block length 128, the physical page length is 128 and `return_choice` supports 0, 1, and 2. A8C8 TopK executes after the scoring phase ends and synchronizes, selecting logical blocks per head.
    - `compress_factor` supports 1, 2, 4, 8, and 16 for A8C8 block length 16. Other cases support only 1.
    - A8C8 additionally supports `pool_block_size=16` and `return_choice=0/1/2`. After dequantization, max reductions are performed within blocks and across heads. Mode 0 produces a single-head float32 score. Modes 1 and 2 select up to `topk` logical blocks directly from float32 scores and return `sparse_count`. Mode 2 also returns the selected float32 scores. `topk` supports every integer from 1 to 128.
    - A8C8 block length 16 supports `compress_factor=1/2/4/8/16` and `return_choice` 0, 1, and 2. Each logical block reduces `16/compress_factor` compressed key rows. Physical pages may contain 16, 128, or `128/compress_factor` key rows. `key_scale` describes the compressed physical key rows, and `actual_seq_klen` is expressed in original tokens.
<!-- end id8 -->
<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>:
    - query and key also support the same dtype `torch.float8_e4m3fn`, `torch.float8_e5m2`, or `torch.float4_e2m1fn_x2` (MXFP4). Both block lengths 16 and 128 support TopK for these types.
    - For block length 16, score has dtype float16, and TopK requires `topk` to be explicitly set to 128. `compress_factor` supports 1, 2, 4, 8, and 16 for block length 16. Other cases support only 1.
    - Block length 16 supports 16-row or 128-row physical pages. With compression, it also supports `128 / compress_factor` rows. Block length 128 supports only 128-row physical pages.
<!-- end id7 -->

## Return Values

| Return Value | dtype | shape |
| --- | --- | --- |
| score (`return_choice=0`) | float32 / float16 | `[H, T1, RoundUp(M, 16)]` |
| sparse_indices (`return_choice=1` or 2) | int32 | `[H, T1, topk]` |
| sparse_values (`return_choice=2`) | float32 | `[H, T1, topk]` |
| sparse_count (`return_choice=1` or 2) | int32 | `[N1, T1]` for block length 128, `[1, T1]` for block length 16 |

For block length 128, `H=N1` and `score` has dtype float32. For block length 16, `H=1`. The output `T1` equals `actual_seq_qlen[-1]`. `return_choice=1` returns `(sparse_indices, sparse_count)`. `return_choice=2` returns `(sparse_indices, sparse_values, sparse_count)`. `sparse_count` is the number of block numbers greater than or equal to 0 in that row. Indices and scores correspond one-to-one by slot. Unfilled TopK slots are padded with block number `-1`. The padding value of the corresponding scores and score is the minimum finite float32 value for block length 128, and `-inf` for block length 16.

`M` is the number of score columns before alignment. The last dimension of score is at least 16:

- For paged mode, it is allocated by page table capacity: `M = MB * (P / (pool_block_size / compress_factor))`.
- For non-paged mode, it is usually the maximum number of logical blocks among the requests in the batch, that is, the number of KV tokens of each request divided by the logical block length and rounded up. For block length 128 with BSND / BNSD key, when `actual_seq_klen` is on the NPU or the input is MXFP4, the number of logical blocks is computed by the sequence capacity `S2`.

## Constraints

- Paged layouts require `block_table`. Pass `None` for non-paged layouts.
- A8C8 and MXFP4 require `query_scale` and `key_scale`. Pass `None` for other input types.
- `sparse_mode=3` requires `atten_mask`. Pass `None` when it is 0. The operator uses a fixed bottom-right-aligned causal rule to determine visibility, does not read the mask content, and does not support custom masks.
- The prefix sums in `actual_seq_qlen` and non-paged `actual_seq_klen` must start from 0 and be monotonically non-decreasing.

- `layout_key` supports TND, BSND, BNSD, BBND, and BNBD. `layout_query` supports TND, BSND, and BNSD. See the layout combinations below.
- `sparse_mode` supports 0 or 3. `pool_block_size` supports 16 or 128.
- `return_choice` supports 0, 1, and 2. Mode 0 returns score. Mode 1 returns block numbers and valid counts. Mode 2 returns block numbers, scores, and valid counts.

- `query` must be contiguous. For BBND and BNBD, `key` and `key_scale` may independently have gaps along the physical page axis (dimension 0, `numBlocks`). Each page stride must be at least the number of elements in one page of that tensor. All other axes of length greater than one must have compact strides. Both tensors must be contiguous for non-paged layouts.
- `topk` takes effect when `return_choice=1` or 2 and supports 1 to 128. See the product-specific descriptions below the parameter table.

- `actual_seq_qlen` and `actual_seq_klen` can be on the CPU or on the NPU where query is located. CPU lengths are copied to the device, and the call waits for the current NPU stream to complete before returning. NPU graph capture must use device-side lengths. The other input tensors must be on the NPU where query is located.
- When constructing a graph with TorchAir, if the output shape depends on the length values, pass the corresponding lengths as a Python integer list or tuple. The graph may be recompiled when the length values change.
- TND key only supports TND query. For block length 128, BSND / BNSD key is used with TND query. For block length 16, it is used with query of the same layout. Paged key can be used with any query layout supported by the platform.
- The query length encoded by `actual_seq_qlen` and the KV length encoded by `actual_seq_klen` can each be zero for a single request or the entire batch. In a prefix sum, equal adjacent entries indicate a zero length for the corresponding request.
- The valid query length of BSND / BNSD must not exceed `S1`. The number of compressed key rows of each request must not exceed `S2`. For paged mode, the physical page length must be a positive integer multiple of `pool_block_size / compress_factor`.
- `N2` only supports 1. The logical `D` of query and key must be identical, supporting multiples of 16 between 16 and 128. MXFP4 only supports `D=64` or 128. Block length 16 requires `N1` to divide 128.
- `init_blocks` and `local_blocks` must be non-negative integers, and each must not exceed the logical block limit. In TopK with block length 16, if a token can see more than `topk` logical blocks, the sum of the two must not exceed `topk`.
- Host Tiling is expected to be able to read the values of `actual_seq_klen`. If they are unreadable, the upper bound on visible blocks is estimated from logical block capacity.
- TorchAir graph construction supports `return_choice=0` and 1. Mode 2 is used for single-operator calls.

## Deterministic Computation

Defaults to a deterministic implementation.

## Examples

Before running, load the CANN environment and install [torch_extension](../../../torch_extension/README_en.md). When only the operator subpackage is installed, change the import name to `cann_ops_transformer_<vendor>`. The following examples can be run sequentially in the same process.

- PageAttention BBND, block length 128. For BNBD, replace key with `key_bbnd.permute(0, 2, 1, 3).contiguous()` and change `layout_key` to `"BNBD"`.

```python
import torch
import torch_npu
import cann_ops_transformer

torch.npu.set_device(0)

T1, N1, N2, D, P = 32, 8, 1, 128, 128
query = torch.randn(T1, N1, D, dtype=torch.float16).npu()
key_bbnd = torch.randn(2, P, N2, D, dtype=torch.float16).npu()
block_table = torch.tensor([[0, 1]], dtype=torch.int32).npu()
actual_seq_qlen = torch.tensor([0, T1], dtype=torch.int32).npu()
actual_seq_klen = torch.tensor([256], dtype=torch.int32).npu()
start_loc = torch.tensor([1], dtype=torch.int32).npu()
atten_mask = torch.zeros(2048, 2048, dtype=torch.int8).npu()
score = cann_ops_transformer.msa_index_score_v2(
    query, key_bbnd, start_loc,
    block_table=block_table,
    atten_mask=atten_mask,
    actual_seq_qlen=actual_seq_qlen,
    actual_seq_klen=actual_seq_klen,
    layout_key="BBND",
)
# score: [8, 32, 16], float32
```

- Non-paged TND / BSND / BNSD. For block length 128, reuse the TND query, pass the prefix sum for `actual_seq_klen`, and omit `block_table`.

```python
T2 = 256
key_tnd = torch.randn(T2, N2, D, dtype=torch.float16).npu()
key_bsnd = torch.randn(1, T2, N2, D, dtype=torch.float16).npu()
key_bnsd = torch.randn(1, N2, T2, D, dtype=torch.float16).npu()
klen_prefix = torch.tensor([0, T2], dtype=torch.int32).npu()
for layout_key, key in (("TND", key_tnd), ("BSND", key_bsnd), ("BNSD", key_bnsd)):
    score = cann_ops_transformer.msa_index_score_v2(
        query, key, start_loc,
        atten_mask=atten_mask,
        actual_seq_qlen=actual_seq_qlen,
        actual_seq_klen=klen_prefix,
        layout_key=layout_key,
    )
```

<!-- npu="950" id9 -->
- <term>Ascend 950PR&950DT products</term>: Block length 16, key already compressed by 4x, returning TopK block numbers and scores. 64 original KV tokens correspond to 16 key rows, and the first 4 block numbers are valid.

```python
query16 = torch.randn(4, 16, D, dtype=torch.float16).npu()
key16 = torch.randn(16, N2, D, dtype=torch.float16).npu()
start16 = torch.zeros(1, dtype=torch.int32).npu()
qlen16 = torch.tensor([0, 4], dtype=torch.int32).npu()
klen16 = torch.tensor([0, 64], dtype=torch.int32).npu()

indices, values, count = cann_ops_transformer.msa_index_score_v2(
    query16, key16, start16,
    actual_seq_qlen=qlen16,
    actual_seq_klen=klen16,
    layout_key="TND",
    sparse_mode=0,
    init_blocks=0,
    local_blocks=0,
    pool_block_size=16,
    compress_factor=4,
    return_choice=2,
    topk=128,
)
# indices: [1, 4, 128], int32
# values:  [1, 4, 128], float32
# count:   [1, 4], int32
```

<!-- end id9 -->

<!-- npu="950" id10 -->
### MXFP4 (A4C4)

Supported on <term>Ascend 950PR&950DT products</term>. Both query and key are `torch.float4_e2m1fn_x2`. Each element packs two FP4 values, and the last dimension of the tensor is the logical `D/2`. Pass `query_scale` and `key_scale` respectively. The dtype of both is `torch.float8_e8m0fnu`. The shape prefix is the same as the corresponding input, and the last dimension is `D/32`.

It is also supported to pass Q, K, `query_scale`, and `key_scale` all as `torch.uint8`, with each tensor following the shapes above. Q/K store two E2M1 values per byte, and scale stores one E8M0 code per byte.
<!-- end id10 -->
