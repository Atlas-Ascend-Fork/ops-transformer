# msa\_index\_score

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T11:54:15.798Z -->

## Applicable Products

<!-- npu="910b" id1 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="950" id3 -->
- <term>Ascend 950PR&950DT products</term>: Supported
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

- **Description**: Wraps `aclnnMsaIndexScore`. The query layout is TND. The block size is fixed at 128 tokens. This interface does not accept `pool_block_size`. Set `return_choice` to 1 or 2 to enable TopK output. For TopK output, Ascend 950PR&950DT products support fp16, bf16, fp8 and MXFP4. Atlas A2/A3 products support only fp16 and bf16. Prefix column indices come first, in ascending order; tail-segment indices follow.
- **Formula**:

$$
score = Maxpool[(scale\cdot)Q_{idx}@K_{idx}^{T}+atten\_mask]+local\_mask
$$

`return_choice=0` returns `score` only. When `return_choice` is 1 or 2, TopK continues on the valid columns of each $(h,t)$.

For each request, $kv$ and $q$ are the effective KV and query lengths, respectively. $t_{off}$ is the zero-based position of the current query token within that request. The number of visible KV tokens is $visibleEnd$. For `sparse_mode=3`, $visibleEnd=\mathrm{clamp}(kv-q+t_{off}+1,0,kv)$. For `sparse_mode=0`, $visibleEnd=kv$. Under PageAttention, $BlockCap$ is the smaller of the `block_table` width and the logical-block limit; otherwise it is the logical-block limit.

$$
validBlocks=\min(\lceil visibleEnd/128\rceil,BlockCap),\quad m=\min(topk,validBlocks),\quad tailStart=\lfloor validBlocks/1024\rfloor\times 1024
$$

Select $m$ indices from $[0,validBlocks)$. A higher score wins. Equal scores keep the smaller column index. This chooses the set only. The output is not ordered by score: selected columns with index $<tailStart$ are written in ascending index order, then selected columns with index $\ge tailStart$ are written in ascending index order. Let $I_j$ be the $j$-th index in that order.

$$
sparse\_indices[h,t,j]=\begin{cases}I_j&j<m\\-1&j\ge m\end{cases},\quad sparse\_values[h,t,j]=\begin{cases}score[h,t,I_j]&j<m\\-\infty&j\ge m\end{cases}
$$

`return_choice=1` does not return `sparse_values`. When `validBlocks=0`, every slot is $-1$ and $-\infty$.

- Computation: load visible $K$ by `layout_key`, compute $QK^{T}$, apply rightDownCausal when `sparse_mode=3`, Maxpool over 128-token blocks, then build `local_mask` from `start_loc`, `init_blocks` and `local_blocks` and write a high score to the forced blocks to produce `score`. When `return_choice` is 1 or 2, select the TopK set above and place tail-segment indices after the prefix indices; the tail segment is the valid column count modulo 1024.
- `layout_key` is `TND`, `BSND`, `BNSD`, `BBND`, or `BNBD`. BSND / BNSD omit `block_table` and pass the `[B+1]` key prefix sum.

## Function Prototype

```python
cann_ops_transformer.msa_index_score(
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
    return_choice=0,
    topk=16,
    compress_factor=1,
)
```

## Parameters

<table style="undefined;table-layout: fixed; width: 1180px"><colgroup>
<col style="width: 160px">
<col style="width: 120px">
<col style="width: 360px">
<col style="width: 280px">
<col style="width: 260px">
</colgroup>
<thead>
  <tr>
    <th>Parameter</th>
    <th>Optional/Required</th>
    <th>Description</th>
    <th>dtype</th>
    <th>shape</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>query</td>
    <td>Required</td>
    <td>Q_idx TND</td>
    <td>fp16/bf16; Ascend 950 also supports float8_e5m2, float8_e4m3fn and float4_e2m1fn_x2</td>
    <td>[T1,N1,D]</td>
  </tr>
  <tr>
    <td>key</td>
    <td>Required</td>
    <td>K_idx. TND, BSND, BNSD, BBND, or BNBD. Query stays TND. BSND / BNSD do not pass block_table. PA may be non-contiguous on dim0.</td>
    <td>Same dtype as query</td>
    <td>[T2,N2,D] / [B,S2,N2,D] / [B,N2,S2,D] / [NP,P,N2,D] / [NP,N2,P,D]</td>
  </tr>
  <tr>
    <td>start_loc</td>
    <td>Required</td>
    <td>Logical block where the query is located.</td>
    <td>int32</td>
    <td>[B]</td>
  </tr>
  <tr>
    <td>block_table</td>
    <td>Required for PA</td>
    <td>Logical to physical page. Not passed for TND / BSND / BNSD.</td>
    <td>int32</td>
    <td>[B,MB]</td>
  </tr>
  <tr>
    <td>query_scale</td>
    <td>Optional</td>
    <td>Independent MXFP4 Q group32 scales; None for other dtypes</td>
    <td>float8_e8m0fnu / uint8 (E8M0 encoded)</td>
    <td>Same prefix as Q, last dim D/32</td>
  </tr>
  <tr>
    <td>key_scale</td>
    <td>Optional</td>
    <td>Independent MXFP4 K group32 scales; not passed for native float</td>
    <td>float32 / float8_e8m0fnu / uint8 (E8M0 encoded)</td>
    <td>MXFP4: same prefix as K, last dim D/32</td>
  </tr>
  <tr>
    <td>atten_mask</td>
    <td>Required when sparse_mode=3</td>
    <td>Placeholder tensor. Fixed right-down causal rules determine visibility independently of its contents; custom masks are unsupported. Pass None when sparse_mode=0.</td>
    <td>int8</td>
    <td>[2048,2048]</td>
  </tr>
  <tr>
    <td>actual_seq_qlen</td>
    <td>Required for TND query</td>
    <td>Query prefix sum.</td>
    <td>int32</td>
    <td>[B+1]</td>
  </tr>
  <tr>
    <td>actual_seq_klen</td>
    <td>Required</td>
    <td>Visible length [B] for PA. Prefix sum [B+1] for TND / BSND / BNSD.</td>
    <td>int32</td>
    <td>[B] / [B+1]</td>
  </tr>
  <tr>
    <td>layout_key</td>
    <td>optional</td>
    <td>Key layout: TND / BSND / BNSD / BBND / BNBD, default BBND.</td>
    <td>str</td>
    <td>-</td>
  </tr>
  <tr>
    <td>sparse_mode</td>
    <td>optional</td>
    <td>0 / 3, default 3.</td>
    <td>int</td>
    <td>-</td>
  </tr>
  <tr>
    <td>init_blocks</td>
    <td>optional</td>
    <td>Number of forced head blocks of local_mask. Defaults to 0</td>
    <td>int</td>
    <td>-</td>
  </tr>
  <tr>
    <td>local_blocks</td>
    <td>optional</td>
    <td>Local window of local_mask. Defaults to 1</td>
    <td>int</td>
    <td>-</td>
  </tr>
  <tr>
    <td>return_choice</td>
    <td>optional</td>
    <td>Output mode. 0 (default) returns all scores. 1 returns TopK block indices and valid counts. 2 also returns the corresponding scores.</td>
    <td>int</td>
    <td>-</td>
  </tr>
  <tr>
    <td>topk</td>
    <td>optional</td>
    <td>Number of blocks to select per query token and head. Applies when return_choice is 1 or 2. Range [1, 128], default 16.</td>
    <td>int</td>
    <td>-</td>
  </tr>
  <tr>
    <td>compress_factor</td>
    <td>optional</td>
    <td>Key compression factor, default 1. Currently only 1 is supported</td>
    <td>int</td>
    <td>-</td>
  </tr>
</tbody>
</table>

<!-- npu="A3,910b" id8 -->
- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:
    - query and key: BFLOAT16 and FLOAT16 are supported.
<!-- end id8 -->
<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>:
    - query and key: In addition to fp16/bf16, fp8_e4m3fn / fp8_e5m2 are supported.
- Prototype reserved but currently rejected: float16 score/values on A2/A3, int8 query + int8 key, float16 output for bf16/fp16, and float8_e4m3fn query paired with float4_e2m1 key.
<!-- end id7 -->

## Constraints

- For FLOAT16 or BFLOAT16 inputs, query and key must have the same D, which must be a multiple of 16 in [16, 128]. N2 must be 1.

- `actual_seq_qlen` and `actual_seq_klen` may be on the CPU or on the query NPU. CPU lengths are copied to the device, and the current NPU stream is synchronized before returning. This path does not support external streams or NPU graph capture. Other supplied tensors must be on the query NPU.

- `query` is fixed to TND with a logical block length of 128. For BSND / BNSD, $S2$ is a fixed-size slot, `actual_seq_klen[b+1] - actual_seq_klen[b]` must not exceed $S2$, and `block_table` is not passed.
- The query length encoded by `actual_seq_qlen` and the KV length encoded by `actual_seq_klen` can each be zero for any request. In a prefix sum, equal adjacent entries indicate a zero length for the corresponding request. If the KV length is zero, the operator fills `score` for that request with `-inf`.
- `return_choice` defaults to 0 and returns `score`. When it is 1, `(sparse_indices, sparse_count)` is returned; when it is 2, `(sparse_indices, sparse_values, sparse_count)` is returned. `sparse_count` is the number of block indices greater than or equal to 0 in that row. `topk` defaults to 16 and ranges from 1 to 128. For TopK output, Ascend 950PR&950DT products support fp16, bf16, fp8 and MXFP4. Atlas A2/A3 products support only fp16 and bf16.

## Deterministic Computation

Deterministic computation is supported by default.

## Output

| Return Value | dtype | shape |
| --- | --- | --- |
| score (`return_choice=0`) | float32 | `[N1, T1, RoundUp(maxBlockNumPerSeq, 16)]` |
| sparse_indices (`return_choice=1` or `2`) | int32 | `[N1, T1, topk]` |
| sparse_values (`return_choice=2`) | float32 | `[N1, T1, topk]` |
| sparse_count (`return_choice=1` or `2`) | int32 | `[N1, T1]` |

For `score`, `maxBlockNumPerSeq` is the number of block columns allocated per sequence before alignment. `RoundUp(x, 16)` rounds up to the nearest multiple of 16.

- **BBND / BNBD**: `maxBlockNumPerSeq = block_table.size(1)`.
- **TND / BSND / BNSD**: `maxBlockNumPerSeq = max(1, ceil(L / 128))`. By default, `L` is the largest difference between consecutive entries in `actual_seq_klen` across the batch. For BSND / BNSD, use the sequence dimension `S2` of `key` instead if `actual_seq_klen` is on the NPU or the input is MXFP4.

## Example

- PageAttention BBND / BNBD:

```python
import torch
import torch_npu
import cann_ops_transformer

T1, N1, N2, D, P = 32, 8, 1, 128, 128
B, NP, MB = 1, 8, 2
query = torch.randn(T1, N1, D, dtype=torch.float16).npu()
key_bbnd = torch.randn(NP, P, N2, D, dtype=torch.float16).npu()
# BNBD and BBND differ only in the N/P axis swap: key_bnbd = key_bbnd.permute(0, 2, 1, 3).contiguous()
block_table = torch.arange(B * MB, dtype=torch.int32).view(B, MB).npu()
actual_seq_qlen = torch.tensor([0, T1], dtype=torch.int32).npu()
actual_seq_klen = torch.tensor([256], dtype=torch.int32).npu()
start_loc = torch.tensor([1], dtype=torch.int32).npu()
atten_mask = torch.zeros(2048, 2048, dtype=torch.int8).npu()
score = cann_ops_transformer.msa_index_score(
    query, key_bbnd, start_loc,
    block_table=block_table, atten_mask=atten_mask,
    actual_seq_qlen=actual_seq_qlen, actual_seq_klen=actual_seq_klen,
    layout_key="BBND")
```

- TND packed key (`layout_key="TND"`, `block_table` not passed, `actual_seq_klen` is the `[B+1]` prefix sum):

```python
T2 = 256
key_tnd = torch.randn(T2, N2, D, dtype=torch.float16).npu()
actual_seq_klen_tnd = torch.tensor([0, T2], dtype=torch.int32).npu()
score_tnd = cann_ops_transformer.msa_index_score(
    query, key_tnd, start_loc,
    atten_mask=atten_mask,
    actual_seq_qlen=actual_seq_qlen, actual_seq_klen=actual_seq_klen_tnd,
    layout_key="TND")
```

- BSND (`actual_seq_klen` is the `[B+1]` prefix sum, `block_table` not passed. For BNSD, use `[B, N2, S2, D]` as key):

```python
S2 = 256
key_bsnd = torch.randn(B, S2, N2, D, dtype=torch.float16).npu()
actual_seq_klen_bsnd = torch.tensor([0, S2], dtype=torch.int32).npu()
score_bsnd = cann_ops_transformer.msa_index_score(
    query, key_bsnd, start_loc,
    atten_mask=atten_mask,
    actual_seq_qlen=actual_seq_qlen, actual_seq_klen=actual_seq_klen_bsnd,
    layout_key="BSND")
```

### MXFP4 (A4C4)

Ascend 950 supports matching `float4_e2m1fn_x2` Q/K, logical D=64 or 128, and N2=1. Torch stores two FP4 values per element, so the tensor last dimension is D/2. Independent `float8_e8m0fnu` Q/K scales use the same outer dimensions and last dimension D/32; scale each group before the dot product.

Q, K, `query_scale` and `key_scale` may also be passed as `torch.uint8`; each tensor uses the shapes above. Each Q/K byte stores two E2M1 values; each scale byte stores one E8M0 encoding.
