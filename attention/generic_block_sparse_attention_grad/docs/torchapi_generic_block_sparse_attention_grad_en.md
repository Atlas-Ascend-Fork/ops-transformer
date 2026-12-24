# generic_block_sparse_attention_grad

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T10:14:23.191Z -->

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

  `generic_block_sparse_attention_grad` is a `cann_ops_transformer` extension API based on `TorchNPU`. It calls the `GenericBlockSparseAttentionGrad` operator to perform backward gradient computation for block sparse attention. When `layout_sparse_pattern=1`, `sparse_block_idx` specifies the Q block/token selected by each KV block; when `layout_sparse_pattern=0`, this parameter specifies the complete KV block selected by each Q token. The operator returns `dq`/`dk`/`dv`.

  When `layout_sparse_pattern=1`, use `generic_block_sparse_attention_grad_metadata` to generate the AI Core task splitting and load balancing information, and then pass it to the main operator. When `layout_sparse_pattern=0`, this API is not called, and the `metadata` of the main operator must be set to `None`. The typical call flow for `layout_sparse_pattern=1` is as follows:

  1. Prepare inputs such as `q`, `k`, `v`, `dout`, `attn_out`, `softmax_lse`, `sparse_block_idx`, `sparse_block_count`, `cu_seqlens_q`, and `cu_seqlens_kv`.
  2. Call `generic_block_sparse_attention_grad_metadata` to generate `metadata`.
  3. Call `generic_block_sparse_attention_grad` and pass the `metadata` obtained in the previous step to the main operator.
- **Formula**:

  The sparse block size is $blockShapeX \times blockShapeY$. After selecting Q–KV block pairs for computation based on `sparse_block_idx`/`sparse_block_count`:

  $$
  P = SimpleSoftmax(Mask(Q @ selectedK^{T} \cdot scale), lse)
  $$

  $$
  dP = dO @ selectedV^{T}
  $$

  $$
  dS = P \odot (dP - SoftmaxGrad(dO, O))
  $$

  $$
  dQ = dS @ selectedK \cdot scale
  $$

  $$
  dK = dS^{T} @ Q \cdot scale
  $$

  $$
  dV = P^{T} @ dO
  $$

  where $scale$ is specified by `softmax_scale`, and the recommended value is $D^{-0.5}$.

> [!NOTE]
> The q, k, and v data layout formats can be interpreted from multiple dimensions, where B (Batch) indicates the input sample batch size, S (Seq-Length) indicates the input sample sequence length, N (Head-Num) indicates the number of heads, and D (Head-Dim) indicates headdim, the smallest unit size of the hidden layer.
> In TND, when N is the headNum of q, it is denoted as N1 (Q_N); the headNum of k/v is denoted as N2 (KV_N). T1 indicates the cumulative sum of sequence lengths of all q Batch input samples; T2 indicates the cumulative sum of sequence lengths of all kv Batch input samples.
> $J = \lceil max\_seqlen\_kv / blockShapeY \rceil$. When `layout_sparse_pattern=1`, the `sparse_block_idx`/`sparse_block_count` is in the **KV→Q** direction; when `layout_sparse_pattern=0`, it is in the **Q→KV** direction.

## Function Prototype

When `layout_sparse_pattern=1`, `generic_block_sparse_attention_grad_metadata` must be called before calling `generic_block_sparse_attention_grad`; when `layout_sparse_pattern=0`, do not call the `generic_block_sparse_attention_grad_metadata` API.

```python
cann_ops_transformer.generic_block_sparse_attention_grad_metadata(
    sparse_block_idx,
    sparse_block_count,
    num_heads_q,
    num_heads_kv,
    head_dim,
    block_shape,
    *,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    max_seqlen_q=None,
    max_seqlen_kv=None,
    layout_q="TND",
    layout_kv="TND",
    layout_sparse_pattern=1,
    mask_mode=MaskMode.CAUSAL,
    softmax_precision=0,
    win_left=-1,
    win_right=-1,
    residual_block_mode=ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX,
    is_consistent_topk=False,
) -> Tensor
```

```python
cann_ops_transformer.generic_block_sparse_attention_grad(
    q,
    k,
    v,
    dout,
    attn_out,
    softmax_lse,
    sparse_block_idx,
    sparse_block_count,
    block_shape,
    *,
    metadata=None,
    attn_mask=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    layout_q="TND",
    layout_kv="TND",
    layout_sparse_pattern=1,
    softmax_scale=1.0,
    mask_mode=MaskMode.CAUSAL,
    softmax_precision=0,
    win_left=-1,
    win_right=-1,
    residual_block_mode=ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX,
    is_consistent_topk=False,
) -> (Tensor, Tensor, Tensor)
```

## Enumerations

Both `MaskMode` and `ResidualBlockMode` are `IntEnum` defined in `cann_ops_transformer.ops.generic_block_sparse_attention_grad`. The Python wrapper API supports passing an enumeration, the corresponding int value, or the enumeration name string.

### mask_mode Enumeration

| Enumeration Name | Value | Meaning |
| :--------- | :-: | :-------------------------------- |
| `CAUSAL` | 1 | Causal mode; default value; supported in both modes. |
| `NO_MASK` | 0 | No mask; supported only when `layout_sparse_pattern=0`. |

> [!NOTE]
> The enumeration is of type `IntEnum` and can be directly passed to the underlying operator as an int. The API accepts an enumeration, the corresponding int value, or the enumeration name string. For specific value restrictions, see "Constraints".

### residual_block_mode Enumeration

| Enumeration Name | Value | Meaning |
| :--- | :-: | :--- |
| `ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX` | 0 | Whether the trailing incomplete KV block participates in computation is determined by `sparse_block_idx`; used when `layout_sparse_pattern=1`; default value. |
| `ResidualBlockMode.INCOMPLETE_BLK_KEPT_BUT_NOT_IN_SPARSE_BLK_IDX` | 1 | The trailing incomplete KV block always participates in computation, but is not included in `sparse_block_idx`; used when `layout_sparse_pattern=0`. |

Both the `generic_block_sparse_attention_grad` and `generic_block_sparse_attention_grad_metadata` APIs default to `ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX`. The main operator uses 0 or 1 depending on the mode; the corresponding integer or the enumeration name string can be passed. String parsing is the same as `mask_mode`: case and leading/trailing spaces are ignored.

## Parameters

### generic_block_sparse_attention_grad_metadata

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Data Format | Dimension (shape) |
| :----------------- | :----------- | :-------- | :-------------------------------------------------------------------------------------------------- | :------- | :------- | :-------------------------------------------------------- |
| sparse_block_idx   | Tensor       | Required      | Sparse block index array, specifying the Q block/token indices selected for each KV block. | int32    | ND       | TND: `(B,N2,J,maxS1)`; BNSD/BSND: `(B,N2,J,S1)` |
| sparse_block_count | Tensor       | Required      | Specifies the actual quantity of Q selected for each KV block. | int32    | ND       | `(B,N2,J)` |
| num_heads_q        | int          | Required      | Number of query heads (N1). | int32    | -        | - |
| num_heads_kv       | int          | Required      | Number of Key/Value heads (N2). | int32    | -        | - |
| head_dim           | int          | Required      | Dimension of each attention head, currently fixed to 128. | int32    | -        | - |
| block_shape        | list[int]    | Required      | Sparse block shape [block_x,block_y], the number of tokens in the Q and KV directions respectively; block_x only supports 1; block_y must be ≥128 and a multiple of 64. | int64    | -        | Length 2 |
| cu_seqlens_q       | Tensor       | Optional      | Cumulative sequence length of q; the first element must be 0. | int64    | ND       | `(B+1,)` |
| cu_seqlens_kv      | Tensor       | Optional      | Cumulative sequence length of k/value; the first element must be 0. | int64    | ND       | `(B+1,)` |
| seqused_q          | Tensor       | Optional      | Actual sequence length of q used in each batch. | int32    | ND       | `(B,)` |
| seqused_kv         | Tensor       | Optional      | Actual sequence length of kv used in each batch. | int32    | ND       | `(B,)` |
| max_seqlen_q       | int          | Optional      | Maximum sequence length of q across all batches; inferred by the extension if omitted (preferring `seqused_q`/`cu_seqlens_q`, otherwise taking the last dimension of `sparse_block_idx`); must be ≥0 if explicitly passed. | int32    | -        | - |
| max_seqlen_kv      | int          | Optional      | Maximum sequence length of kv across all batches, used to calculate $J$; inferred by the extension if omitted (preferring `seqused_kv`/`cu_seqlens_kv`, otherwise `J * block_y`); must be ≥0 if explicitly passed. | int32    | -        | - |
| layout_q           | string       | Optional      | Layout of q; supports `"TND"`/`"BNSD"`/`"BSND"`, defaults to `"TND"`. | string   | -        | - |
| layout_kv          | string       | Optional      | Layout of k/value; must be consistent with `layout_q`, defaults to `"TND"`. | string   | -        | - |
| layout_sparse_pattern | int        | Optional      | Data layout of sparse_block_idx and sparse_block_count; only supports 1 (KV→Q), defaults to 1. | int64    | -        | - |
| mask_mode          | int/MaskMode | Optional      | Mask mode; 1 (CAUSAL) indicates causal mask, defaults to 1; currently only 1 is supported. | int32    | -        | - |
| softmax_precision  | int          | Optional      | Softmax precision level; currently only supports 0, defaults to 0. | int32    | -        | - |
| win_left           | int          | Optional      | Number of tokens included forward in the sliding window; must be -1 when disabled, defaults to -1. | int32    | -        | - |
| win_right          | int          | Optional      | Number of tokens included backward in the sliding window; must be -1 when disabled, defaults to -1. | int32    | -        | - |
| residual_block_mode | int/ResidualBlockMode/str | Optional | Processing mode of the trailing incomplete KV block; defaults to 0, determined by the sparse index as to whether it participates; currently only supports 0; an enumeration, the corresponding integer, or the enumeration name string can be passed. | int64 | - | - |
| is_consistent_topk | bool | Optional | Whether the maximum number of KV blocks selected by each Q block within the same batch and the same head in the preceding sparse selection is consistent; defaults to False; False means inconsistent and True means consistent; both values use the general computation path. | bool | - | - |

### generic_block_sparse_attention_grad

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Data Format | Dimension (shape) |
| :----------------- | :----------- | :-------- | :------------------------------------------------------------------------------------ | :--------------- | :------- | :----------------------------------------------------------------------- |
| q | Tensor | Required | $Q$ in the formula. | bfloat16/float16 | ND | TND: `(T1, N1, D)`; BNSD: `(B, N1, S1, D)`; BSND: `(B, S1, N1, D)` |
| k | Tensor | Required | $K$ in the formula. | bfloat16/float16 | ND | TND: `(T2, N2, D)`; BNSD: `(B, N2, S2, D)`; BSND: `(B, S2, N2, D)` |
| v | Tensor | Required | $V$ in the formula, with the same shape as k. | bfloat16/float16 | ND | consistent with k |
| dout | Tensor | Required | Gradient of the attention output $dO$. | bfloat16/float16 | ND | consistent with q |
| attn_out | Tensor | Required | Forward attention output $O$. | bfloat16/float16 | ND | consistent with q |
| softmax_lse | Tensor | Required | Softmax LSE saved in the forward pass. | float32 | ND | TND: `(T1,N1,1)`; BNSD: `(B,N1,S1,1)`; BSND: `(B,S1,N1,1)` or `(B,N1,S1,1)`. See Constraints for details. |
| sparse_block_idx | Tensor | Required | Sparse block index array: when `layout_sparse_pattern=1`, specifies the Q block/token index selected for each KV block; when =0, specifies the complete KV block index selected for each Q token. | int32 | ND | =1: TND is `(B,N2,J,maxS1)`, BNSD/BSND is `(B,N2,J,S1)`; =0: `(B,N2,maxQBlockCount,maxKvBlockCount)` |
| sparse_block_count | Tensor | Required | When `layout_sparse_pattern=1`, specifies the actual quantity of Q selected for each KV block; when =0, specifies the number of complete visible KV blocks selected for each Q token, excluding the automatically computed trailing incomplete block. | int32 | ND | =1: `(B,N2,J)`; =0: `(B,N2,maxQBlockCount)` |
| metadata | Tensor | Optional | Task splitting result generated by `generic_block_sparse_attention_grad_metadata`; must be passed as a keyword argument; required when layout_sparse_pattern=1, must be None when =0. | int32 | ND | `(metaSize,)`; see Return Values |
| block_shape | list[int] | Required | Sparse block shape [block_x,block_y], the number of tokens in the Q and KV directions respectively; block_x only supports 1; when =1, block_y must be ≥128 and a multiple of 64; when =0, 1≤block_y≤baseKtile, where baseKtile=128 when G=N1/N2≤128, otherwise 64. | int64 | - | Length 2 |
| attn_mask | Tensor | Optional | Mask matrix; currently not supported, pass `None`. | bool | ND | - |
| cu_seqlens_q | Tensor | Optional | Cumulative sequence length of q; must be passed when `layout_q="TND"`. | int64 | ND | `(B+1,)` |
| cu_seqlens_kv | Tensor | Optional | Cumulative sequence length of kv; must be passed when `layout_kv="TND"`. | int64 | ND | `(B+1,)` |
| seqused_q | Tensor | Optional | Actual sequence length of q used in each batch. | int32 | ND | `(B,)` |
| seqused_kv | Tensor | Optional | Actual sequence length of kv used in each batch. | int32 | ND | `(B,)` |
| layout_q | string | Optional | Layout of q; supports `"TND"`/`"BNSD"`/`"BSND"`, defaults to `"TND"`. | string | - | - |
| layout_kv | string | Optional | Layout of k/value; must be consistent with `layout_q`, defaults to `"TND"`. | string | - | - |
| layout_sparse_pattern | int | Optional | Data layout of sparse_block_idx and sparse_block_count; 1 means KV→Q and 0 means Q→KV; the Q heads corresponding to the same KV head share the sparse index; defaults to 1. | int64 | - | - |
| softmax_scale | float | Optional | Scaling factor; recommended value $1/\sqrt{D}$, defaults to 1.0. | float32 | - | - |
| mask_mode | int/MaskMode | Optional | Mask mode; 1 (CAUSAL) indicates causal mask, defaults to 1; 0 (NO_MASK) indicates no mask, supported only when layout_sparse_pattern=0; supports an enumeration, the corresponding integer, or the enumeration name string. | int32 | - | - |
| softmax_precision | int | Optional | Softmax precision level; currently only supports 0, defaults to 0. | int32 | - | - |
| win_left | int | Optional | Number of tokens included forward in the sliding window; must be -1 when disabled, defaults to -1. | int32 | - | - |
| win_right | int | Optional | Number of tokens included backward in the sliding window; must be -1 when disabled, defaults to -1. | int32 | - | - |
| residual_block_mode | int/ResidualBlockMode/str | Optional | Processing mode of the trailing incomplete KV block; defaults to 0, determined by the sparse index as to whether it participates; use 0 when layout_sparse_pattern=1; must use 1 when layout_sparse_pattern=0, in which case the trailing incomplete block automatically participates in computation and is not included in sparse_block_idx; an enumeration, the corresponding integer, or the enumeration name string can be passed. | int64 | - | - |
| is_consistent_topk | bool | Optional | Whether the maximum number of KV blocks selected by each Q block within the same batch and the same head in the preceding sparse selection is consistent; defaults to False; False means inconsistent and True means consistent; when =0, both False and True are computed per row according to the actual indices and quantity; when =1, it must be consistent with the configuration of the generic_block_sparse_attention_grad_metadata API. | bool | - | - |

## Return Values

### generic_block_sparse_attention_grad_metadata (only when `layout_sparse_pattern=1`)

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Data Format | Dimension (shape) |
| :------- | :------- | :-------- | :----------------------- | :------- | :------- | :-------------- |
| metadata | Tensor | Required | Core partitioning and load balancing data of the main operator | int32 | ND | `(metaSize,)` |

The length of `metadata` depends on the product.

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>: Calculate `metaSize` using the following formula.

    $$
    metaSize = 80 + B \times N1 \times J \times 4,\quad J = \lceil max\_seqlen\_kv / blockShapeY \rceil
    $$

<!-- end id7 -->

<!-- npu="A3,910b" id8 -->
- <term>Atlas A3 products</term> and <term>Atlas A2 products</term>: `metaSize` is fixed.

    $$
    metaSize = 198
    $$

<!-- end id8 -->

### generic_block_sparse_attention_grad

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Data Format | Dimension (shape) |
| :----- | :------- | :-------- | :------ | :--------------- | :------- | :------ |
| dq | Tensor | Required | Gradient of q. | bfloat16/float16 | ND | consistent with q |
| dk | Tensor | Required | Gradient of k. | bfloat16/float16 | ND | consistent with k |
| dv | Tensor | Required | Gradient of v. | bfloat16/float16 | ND | consistent with v |

**NOTE**

- The dtype of `dq`/`dk`/`dv` must be consistent with the corresponding inputs `q`/`k`/`v`.

## Constraints

**`layout_sparse_pattern=1`:**

- Requires `residual_block_mode=0` and `mask_mode=1`; `is_consistent_topk` supports False and True. You must first call `generic_block_sparse_attention_grad_metadata` to generate `metadata`; the `layout_sparse_pattern`, `residual_block_mode`, and `is_consistent_topk` of the two calls must be consistent.
- The Softmax LSE shape is `(T1,N1,1)` for `TND` and `(B,N1,S1,1)` for `BNSD`.

<!-- npu="950" id13 -->
- <term>Ascend 950PR&950DT products</term>: The Softmax LSE shape for `BSND` is `(B,N1,S1,1)`.
<!-- end id13 -->

<!-- npu="A3,910b" id14 -->
- <term>Atlas A3 products</term> and <term>Atlas A2 products</term>: The Softmax LSE shape for `BSND` is `(B,S1,N1,1)`.
<!-- end id14 -->

- `softmax_scale` must be a finite value representable in float32 (not NaN/Inf, and still finite after casting to float).
- `max_seqlen_q`/`max_seqlen_kv` can be omitted and are inferred by the Torch extension; when explicitly passed, they must be ≥0, and must satisfy `J=ceilDiv(max_seqlen_kv, block_y)` and `maxS1≥max_seqlen_q`.

**`layout_sparse_pattern=0`:**

- Softmax LSE is consistent with the forward output: TND is `(T1,N1)` or `(T1,N1,1)`; BNSD and BSND are both `(B,N1,S1)` or `(B,N1,S1,1)`, independent of the head/seq axis order of query.
- Requires `residual_block_mode=1`, and `mask_mode=0` (NO_MASK) or `1` (CAUSAL); `is_consistent_topk` supports False and True, both of which use the general computation path. This layout does not call the `generic_block_sparse_attention_grad_metadata` API; `metadata` and `attn_mask` must be `None`; the trailing incomplete KV block automatically participates in computation.
- `q`, `k`, `v`, `dout`, `attn_out`, and `dq`, `dk`, `dv` are all float16 or bfloat16 with consistent types; `v` has the same shape as `k`, `dout`, `attn_out`, and `dq` have the same shape as `q`, and `dk` and `dv` have the same shape as `k`; required tensors do not support zero-length dimensions or negative dimensions.
- Requires B, N1, N2 to be positive numbers, N1%N2=0, G=N1/N2≤256, the D of Q/K to be the same and within [1,256]; `block_shape=[1,block_y]`, `1≤block_y≤baseKtile` (128 when G≤128, otherwise 64). `softmax_scale` must be a finite value, `softmax_precision=0`, `win_left=win_right=-1`.
- In the TND layout, `sparse_block_idx` is `(B,N2,maxQBlockCount,maxKvBlockCount)`; in the BNSD/BSND layout, it is `(B,N2,S1,maxKvBlockCount)`; `sparse_block_count` is `(B,N2,maxQBlockCount)` and `(B,N2,S1)` respectively. `maxQBlockCount` is the index capacity in the Q direction; `maxKvBlockCount` is the capacity of complete KV blocks that each Q token can store, with a value in [1,INT32_MAX].
- Q head groups under the same `(B,N2)` share the index. `sparse_block_count` only counts the selected complete visible KV blocks and must not exceed `maxKvBlockCount`; the visible length in NONE mode is `limit=klen`, and in CAUSAL mode it is `max(0,min(klen,klen-qlen+q_index+1))`, where `q_index` starts from 0. Valid block indices must be within `[0,floor(limit/block_y))`; the trailing incomplete block is not written to the index and is automatically added to the computation by the operator.
- The TND layout requires `maxQBlockCount≥ceil(T1/B)` and not less than the actual Q length of each batch; INT64 `(B+1,)` `cu_seqlens_q` and `cu_seqlens_kv` must be passed; `seqused_q`/`seqused_kv` are optional and must be INT32 `(B,)` when passed. Under the BNSD/BSND layout, these four parameters must be `None`.
- The actual values of `cu_seqlens_q`, `cu_seqlens_kv`, `seqused_q`, `seqused_kv`, `sparse_block_idx`, and `sparse_block_count` are not validated in the tiling phase; the caller must ensure their semantics and ranges are valid.

### Feature Parameter Group

|   Feature Parameter Group   |    Parameter Field Name    |    Field Grouping    |   Field Type   |
| :------------: | :----------------: | :-------------: | :----------: |
|   Common parameter group   |         q         |      INPUT      |    Tensor    |
|                |         k         |      INPUT      |    Tensor    |
|                |         v         |      INPUT      |    Tensor    |
|                |        dout        |      INPUT      |    Tensor    |
|                |      attn_out      |      INPUT      |    Tensor    |
|                |    softmax_lse    |      INPUT      |    Tensor    |
|                |  sparse_block_idx  |      INPUT      |    Tensor    |
|                | sparse_block_count |      INPUT      |    Tensor    |
|                |      metadata      |      INPUT      |    Tensor    |
|                |    block_shape    | ATTR(REQUIRED) |    int[]    |
|                |   softmax_scale   | ATTR(OPTIONAL) |    float    |
|                |      layout_q      | ATTR(OPTIONAL) |    string    |
|                |     layout_kv     | ATTR(OPTIONAL) |    string    |
|                | layout_sparse_pattern | ATTR(OPTIONAL) | int |
|                | residual_block_mode | ATTR(OPTIONAL) | int/ResidualBlockMode/str |
|                | is_consistent_topk | ATTR(OPTIONAL) | bool |
|                |         dq         |     OUTPUT     |    Tensor    |
|                |         dk         |     OUTPUT     |    Tensor    |
|                |         dv         |     OUTPUT     |    Tensor    |
| Metadata parameter group |    max_seqlen_q    | ATTR(OPTIONAL) |     int     |
|                |   max_seqlen_kv   | ATTR(OPTIONAL) |     int     |
|                |    num_heads_q    | ATTR(REQUIRED) |     int     |
|                |    num_heads_kv    | ATTR(REQUIRED) |     int     |
|                |      head_dim      | ATTR(REQUIRED) |     int     |
|                |      metadata      |     OUTPUT     |    Tensor    |
|   Mask parameter group   |     mask_mode     | ATTR(OPTIONAL) | int/MaskMode |
|                |      win_left      | ATTR(OPTIONAL) |     int     |
|                |     win_right     | ATTR(OPTIONAL) |     int     |
|                |     attn_mask     | INPUT(OPTIONAL) |    Tensor    |
| SeqLens parameter group |    cu_seqlens_q    | INPUT(OPTIONAL) |    Tensor    |
|                |   cu_seqlens_kv   | INPUT(OPTIONAL) |    Tensor    |
|                |     seqused_q     | INPUT(OPTIONAL) |    Tensor    |
|                |     seqused_kv     | INPUT(OPTIONAL) |    Tensor    |
| Softmax parameter group | softmax_precision | ATTR(OPTIONAL) |     int     |

### Baseline Information

In data constraints, common fields are defined as follows:

|   Naming   |                          Meaning                          |
| :-------: | :-----------------------------------------------------: |
|     B     |               Batch, indicating the batch size of input samples.               |
| N1 / Q_N |                   Number of heads of the input q tensor.                   |
| N2 / KV_N |                 Number of heads of the input key/v tensor.                 |
| S1 / Q_S |                      Sequence length of input q.                      |
| S2 / KV_S |                  Sequence length of input key/value.                  |
|    T1    |             Cumulative sum of sequence lengths of all batches in input q.             |
|    T2    |             Cumulative sum of sequence lengths of all batches in input kv.             |
|     D     |          Fixed to 128 when `layout_sparse_pattern=1`; `1<=D<=256` when `layout_sparse_pattern=0`.          |
|     J     | $\lceil max\_seqlen\_kv / blockShapeY \rceil$, number of KV blocks. |
|   maxS1   | When `layout_sparse_pattern=1`, the capacity of the last dimension of `sparse_block_idx`, must be ≥ `max_seqlen_q`. |

### Parameter Group Constraints

#### Common Parameter Group

- Handling of empty input parameters:

  - An empty tensor refers to a required input or output whose shape size is 0, that is, any axis is 0.
  - All use cases that trigger an empty tensor are intercepted and an error is reported.
- q, k, v, dout, attn_out, dq, dk, dv validation:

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
        <td>
            <ul>
                <li>tensor_type supports bfloat16 and float16.</li>
                <li>TND → (T1, N1, D); BNSD → (B, N1, S1, D); BSND → (B, S1, N1, D)</li>
            </ul>
        </td>
        <td rowspan="5">Must exist.</td>
        <td rowspan="5">
            <ul>
                <li>The data types of q, k, v, dout, attn_out, dq, dk, and dv must be the same.</li>
                <li>The shapes of dout, attn_out, and dq are consistent with q.</li>
                <li>The shapes of k, v, dk, and dv must be the same.</li>
                <li>layout_q must be consistent with layout_kv. TND/BNSD/BSND are supported.</li>
            </ul>
        </td>
        <td rowspan="5">
            Axis validation:
            <ul>
                <li>`layout_sparse_pattern=1`: D=128; the value range of N1 and N2 is [1,128]; N1 % N2 == 0</li>
                <li>`layout_sparse_pattern=0`: 1≤D≤256; N1 and N2 are positive numbers; N1 % N2 == 0; N1/N2≤256</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>k / v</td>
        <td>
            <ul>
                <li>tensor_type supports bfloat16 and float16.</li>
                <li>TND → (T2, N2, D); BNSD → (B, N2, S2, D); BSND → (B, S2, N2, D)</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>dout / attn_out</td>
        <td>
            <ul>
                <li>dtype consistent with q.</li>
                <li>shape consistent with q.</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>dq</td>
        <td>shape/dtype consistent with q.</td>
    </tr>
    <tr>
        <td>dk / dv</td>
        <td>shape/dtype consistent with k.</td>
    </tr>
    </tbody>
    </table>
- lse validation:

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
        <td>softmax_lse</td>
        <td>
            <ul>
                <li>tensor_type only supports float32</li>
                <li>TND: (T1,N1,1); BNSD: (B,N1,S1,1); BSND: (B,S1,N1,1) or (B,N1,S1,1). See Constraints for details.</li>
            </ul>
        </td>
        <td>Must exist.</td>
        <td>For BSND axis order, see Constraints.</td>
        <td>None.</td>
    </tr>
    </tbody>
    </table>
- Validation of sparse_block_idx, sparse_block_count, and block_shape:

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
        <td>sparse_block_idx</td>
        <td>
            <ul>
                <li>tensor_type only supports int32</li>
                <li>`layout_sparse_pattern=1`: TND is (B, N2, J, maxS1), BNSD/BSND is (B, N2, J, S1)</li>
                <li>`layout_sparse_pattern=0`: TND is (B, N2, maxQBlockCount, maxKvBlockCount), BNSD/BSND is (B, N2, S1, maxKvBlockCount)</li>
            </ul>
        </td>
        <td rowspan="3">Must exist.</td>
        <td rowspan="3">
            <ul>
                <li>`layout_sparse_pattern=1`: The `generic_block_sparse_attention_grad_metadata` API and the main operator must be passed the same sparse_block_idx, sparse_block_count, and block_shape.</li>
                <li>`layout_sparse_pattern=1`: J=ceilDiv(max_seqlen_kv, block_y); maxS1 / S1 must be ≥ max_seqlen_q and ≥ the maximum value in sparse_block_count.</li>
                <li>`layout_sparse_pattern=0`: sparse_block_count must not exceed maxKvBlockCount.</li>
            </ul>
        </td>
        <td rowspan="3">
            <ul>
                <li>`layout_sparse_pattern=1`: block_x=1; block_y>=128 and a multiple of 64</li>
                <li>`layout_sparse_pattern=1`: residual_block_mode=0</li>
                <li>`layout_sparse_pattern=0`: block_x=1; 1≤block_y≤baseKtile; layout_sparse_pattern=0, residual_block_mode=1</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>sparse_block_count</td>
        <td>
            <ul>
                <li>tensor_type only supports int32</li>
                <li>`layout_sparse_pattern=1`: shape is (B, N2, J)</li>
                <li>`layout_sparse_pattern=0`: TND is (B, N2, maxQBlockCount), BNSD/BSND is (B, N2, S1)</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>block_shape</td>
        <td>
            <ul>
                <li>An int list of length 2</li>
            </ul>
        </td>
    </tr>
    </tbody>
    </table>
- metadata validation:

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
                <td>
                    <ul>
                        <li>`layout_sparse_pattern=1`: tensor_type only supports int32; supported lengths differ by product, see notes below</li>
                    </ul>
                </td>
                <td>`layout_sparse_pattern=1` must exist; `layout_sparse_pattern=0` must be None</td>
                <td>`layout_sparse_pattern=1` must be the output of generic_block_sparse_attention_grad_metadata</td>
                <td>`layout_sparse_pattern=1` upper bound of task quantity: B×N1×J ≤ 1048576</td>
            </tr>
        </tbody>
    </table>

  <!-- npu="A3,910b" id9 -->
    - <term>Atlas A3 products</term> and <term>Atlas A2 products</term>: `metadata` must contain at least 198 INT32 elements.
  <!-- end id9 -->

  <!-- npu="950" id10 -->
    - <term>Ascend 950PR&950DT products</term>: `metadata` must contain at least `80 + B * N1 * J * 4` INT32 elements.
  <!-- end id10 -->

#### Mask Parameter Group

mask_mode parameter description:

- `MaskMode.CAUSAL` (1): Supported in both modes; default value.
- `MaskMode.NO_MASK` (0): Supported only when `layout_sparse_pattern=0`.
- win_left / win_right: must be -1 when disabled; attn_mask should currently be set to `None`

#### SeqLens Parameter Group

- `cu_seqlens_q` is required when `layout_q="TND"`; `cu_seqlens_kv` is required when `layout_kv="TND"`.
- For BNSD/BSND layouts, pass `None` for the cumulative sequence lengths described above.
- The first element of `cu_seqlens_q`/`cu_seqlens_kv` must be 0, and the last elements equal T1/T2 respectively.

#### Softmax Parameter Group

- `softmax_precision` currently only supports 0.

## Deterministic Computation

- Computation is non-deterministic by default. Call `torch.use_deterministic_algorithms(True)` before invoking the operator to enable deterministic computation. Call `torch.use_deterministic_algorithms(False)` to disable it.
- For MSA (kv2q), set `layout_sparse_pattern=1`, `residual_block_mode=0`, and `mask_mode=1`. Generate `metadata` with `generic_block_sparse_attention_grad_metadata` before calling the gradient operator.
- For QSA (q2kv), set `layout_sparse_pattern=0` and `residual_block_mode=1`. Set `mask_mode` to 0 or 1. Pass `None` for both `metadata` and `attn_mask`.

<!-- npu="950" id11 -->
- <term>Ascend 950PR&950DT products</term>: Deterministic computation requires unique Q indices within each KV block when `layout_sparse_pattern=1`.
<!-- end id11 -->

<!-- npu="A3,910b" id12 -->
- <term>Atlas A3 products</term> and <term>Atlas A2 products</term>: In deterministic MSA (kv2q), each occurrence of a repeated Q index contributes to the gradient.
<!-- end id12 -->

## Example

The example runs in non-deterministic mode by default. Pass `--deterministic` to enable deterministic computation.

- The following example demonstrates the joint call of the `generic_block_sparse_attention_grad_metadata` API and the main operator when `layout_sparse_pattern=1` (BNSD). When `layout_sparse_pattern=0`, the `generic_block_sparse_attention_grad_metadata` API is not called; see "Constraints" for parameter restrictions.

  ```python
  import argparse
  import math
  import torch
  import torch_npu
  import cann_ops_transformer
  from cann_ops_transformer.ops.generic_block_sparse_attention_grad import MaskMode, ResidualBlockMode

  parser = argparse.ArgumentParser()
  parser.add_argument("--deterministic", action="store_true")
  args = parser.parse_args()
  torch_npu.npu.set_device(0)
  torch.use_deterministic_algorithms(args.deterministic)

  B, N1, N2, S1, S2, D = 1, 1, 1, 128, 128, 128
  block_x, block_y = 1, 128
  J = math.ceil(S2 / block_y)
  scale = 1.0 / math.sqrt(D)
  block_shape = [block_x, block_y]

  q = torch.randn(B, N1, S1, D, dtype=torch.float16, device="npu")
  k = torch.randn(B, N2, S2, D, dtype=torch.float16, device="npu")
  v = torch.randn(B, N2, S2, D, dtype=torch.float16, device="npu")
  dout = torch.randn(B, N1, S1, D, dtype=torch.float16, device="npu")
  attn_out = torch.randn(B, N1, S1, D, dtype=torch.float16, device="npu")
  softmax_lse = torch.randn(B, N1, S1, 1, dtype=torch.float32, device="npu")

  sparse_block_idx = torch.full((B, N2, J, S1), -1, dtype=torch.int32, device="npu")
  sparse_block_count = torch.zeros((B, N2, J), dtype=torch.int32, device="npu")
  for qi in range(S1):
      sparse_block_idx[0, 0, 0, qi] = qi
  sparse_block_count[0, 0, 0] = S1

  metadata = cann_ops_transformer.generic_block_sparse_attention_grad_metadata(
      sparse_block_idx,
      sparse_block_count,
      N1,
      N2,
      D,
      block_shape,
      layout_q="BNSD",
      layout_kv="BNSD",
      layout_sparse_pattern=1,
      mask_mode=MaskMode.CAUSAL,
      softmax_precision=0,
      win_left=-1,
      win_right=-1,
      residual_block_mode=ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX,
      is_consistent_topk=False,
  )

  dq, dk, dv = cann_ops_transformer.generic_block_sparse_attention_grad(
      q,
      k,
      v,
      dout,
      attn_out,
      softmax_lse,
      sparse_block_idx,
      sparse_block_count,
      block_shape,
      metadata=metadata,
      attn_mask=None,
      layout_q="BNSD",
      layout_kv="BNSD",
      layout_sparse_pattern=1,
      softmax_scale=scale,
      mask_mode=MaskMode.CAUSAL,
      softmax_precision=0,
      win_left=-1,
      win_right=-1,
      residual_block_mode=ResidualBlockMode.MARKED_BY_SPARSE_BLK_IDX,
      is_consistent_topk=False,
  )
  torch_npu.npu.synchronize()
  assert dq.shape == q.shape
  assert dk.shape == k.shape
  assert dv.shape == v.shape
  assert dq.dtype == q.dtype
  ```
