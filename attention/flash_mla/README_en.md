# FlashMla

## Supported products

| Product | Supported |
| --- | :---: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

`FlashMla` computes non-quantized Multi-head Latent Attention (MLA) using a paged KV cache. The query and each cached key contain 512 non-rotary features followed by 64 rotary features. The operator uses all 576 features to compute attention scores and reads the first 512 features of the same cache entry as the value. No separate value tensor is required.

- **Formula**:

  For each batch, retrieve the valid KV cache based on `block_table` and compute:

  $$
  K = K_{cache},\qquad V = K_{cache}[..., :DV]
  $$

  $$
  S = softmax\_scale \cdot QK^T + Mask
  $$

  $$
  Attention(Q,K,V) = Softmax(S)V
  $$

  When `return_softmax_lse` is enabled, the operator also returns the log-sum-exp (LSE) of each row of attention scores.

  $$
  softmax\_lse = \log\sum_j e^{S_j}
  $$

  `Mask` is 0 at positions where access is allowed, and negative infinity at masked positions.

> [!NOTE]
>
> B indicates the batch size, Q_T indicates the sum of physical Query sequence lengths across all batches, Q_N indicates the number of Query heads, KV_N indicates the number of KV heads, D indicates the Query/Key logical head dimension, and DV indicates the Value head dimension.

### Row batches for cross-core reduction

When multiple cores process different KV splits, the FlashDecode (FD) stage combines their results row by row. The kernel reads the number of KV splits for the current task (`fdS2SplitNum`, denoted by `N`) from the scheduling tensor `metadata` and sets the batch size automatically.

The kernel stores the local maxima and sums of exponentials used to compute LSE in separate temporary buffers. Each buffer holds 6KB (6144 bytes) and uses 32B per row per split. The vector operation loads a full 256B from the start of the last split, even for a partial batch. The number of rows `r` in a batch must therefore satisfy `(N - 1) × r × 32 + 256 ≤ 6144`.

Each batch processes up to 8 rows for `1 ≤ N ≤ 24` and up to `⌊184 / (N - 1)⌋` rows for `25 ≤ N ≤ 185`. For example, 25 splits allow 7 rows per batch and 32 splits allow 5. Each batch combines all splits. The final batch processes only the remaining rows. The FD task returns early if N is zero or the buffer cannot hold a single row.

## Parameters

Defaults below are from the public PyTorch schemas.

### `flash_mla`

| Name | Role | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `q` | Required input | Tensor (FP16/BF16) | — | Query with 1–128 heads of dimension 576. `layout_q` specifies the axis order. |
| `k_cache` | Required input | Tensor (FP16/BF16) | — | Paged KV cache with the same dtype as `q`, one KV head, and a logical head dimension of 576. |
| `block_table` | Required input | Tensor (INT32) | `None` | Required for paged attention. Each row of the `(B, max_num_blocks_per_seq)` tensor maps a sequence’s logical pages to physical cache blocks. |
| `cache_seqlens` | Required input | Tensor (INT32) | `None` | Required for paged attention. Each element of the `(B,)` tensor gives one sequence’s valid KV length. |
| `cu_seqlens_q` | Conditional input | Tensor (INT32) | `None` | Cumulative query lengths of shape `(B+1,)`, starting at 0 and ending at `Q_T`. Required for `TND` and omitted for other layouts. Empty tensors are not supported. |
| `seqused_q` | Optional input | Tensor (INT32) | `None` | Number of query tokens actually used in each sequence, of shape `(B,)`. Empty tensors are not supported. |
| `sinks` | Optional input | Tensor (FP32) | `None` | One sink logit per query head, of shape `(Q_N,)`. `None` disables sinks; empty tensors are not supported and are intercepted. |
| `attn_mask` | Conditional input | Tensor (INT8) | `None` | Mask template of shape `(2048, 2048)`. Required for modes 3 and 4 and omitted for mode 0. |
| `metadata` | Input | Tensor (INT32) | `None` | Pass the one-dimensional scheduling tensor returned by `flash_mla_metadata`. The sequence lengths, head counts and dimensions, query layout, and mask settings used to generate it must match this call. |
| `head_dim_v` | Optional attribute | int | `512` | Head dimension of the value and output, fixed at 512. |
| `softmax_scale` | Optional attribute | float | `1.0` | Scale factor applied to the dot product. The default applies no head-dimension scaling. |
| `mask_mode` | Optional attribute | int | `0` | 0 for no mask, 3 for right-aligned causal attention, or 4 for a right-aligned sliding window. |
| `win_left` | Optional attribute | int | `-1` | Left window size for mode 4. Use `-1` for no left bound. Other modes require `-1`. |
| `win_right` | Optional attribute | int | `-1` | Right window size for mode 4. Use `-1` for no right bound. Other modes require `-1`. |
| `max_seqlen_q` | Optional attribute | int | `-1` | Maximum query length. If neither `cu_seqlens_q` nor `seqused_q` supplies lengths, set this to the query’s S dimension. |
| `max_seqlen_kv` | Optional attribute | int | `-1` | Maximum KV length. Use `-1` for unspecified or a nonnegative value. `cache_seqlens` is still required. |
| `layout_q` | Optional attribute | str | `"BSND"` | Query layout. Supports `BSND`, `BNSD`, and `TND`. |
| `layout_kv` | Optional attribute | str | `"PA_BBND"` | Paged cache layout. Supports `PA_BBND`, `PA_BNBD`, and `PA_NZ`. |
| `layout_out` | Optional attribute | str | `"BSND"` | Output layout. `BSND` and `BNSD` queries require matching output layouts. `TND` queries allow `TND` or `NTD`. |
| `return_softmax_lse` | Optional attribute | bool | `False` | Whether to return log-sum-exp values in `softmax_lse`. |
| `attn_out` | Output | Tensor (FP16/BF16) | — | Attention output in `layout_out`, with the same dtype as `q` and a head dimension of 512. |
| `softmax_lse` | Output | Tensor (FP32) | — | Second tensor of the returned pair. When enabled, its shape is `(Q_N, Q_T)` for `TND` queries and `(B, Q_N, Q_S)` otherwise. When disabled, it is empty with shape `(0,)`. |

### `flash_mla_metadata`

| Name | Role | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `cache_seqlens` | Required input | Tensor (INT32) | — | Valid KV length for each sequence, of shape `(B,)`. Use the same lengths as the main operator. |
| `num_heads_q` | Required attribute | int | — | Number of query heads, from 1 through 128. |
| `num_heads_kv` | Required attribute | int | — | Number of KV heads. Use 1 with `flash_mla`. |
| `cu_seqlens_q` | Conditional input | Tensor (INT32) | `None` | Cumulative query lengths of shape `(B+1,)`, starting at 0 and ending at `Q_T`. Required for `TND` and omitted for other layouts. Empty tensors are not supported. |
| `seqused_q` | Optional input | Tensor (INT32) | `None` | Number of query tokens actually used in each sequence, of shape `(B,)`. Empty tensors are not supported. |
| `max_seqlen_q` | Optional attribute | int | `None` | Maximum query length. `None` maps to `-1`. Supply a nonnegative value if neither query length tensor is provided. |
| `max_seqlen_kv` | Optional attribute | int | `None` | Maximum KV length. `None` maps to `-1` (unspecified). Nonnegative values are also accepted. |
| `head_dim_qk` | Optional attribute | int | `576` | Logical head dimension of queries and keys, fixed at 576 including the rotary features. |
| `head_dim_v` | Optional attribute | int | `512` | Head dimension of the value and output, fixed at 512. |
| `mask_mode` | Optional attribute | int | `None` | Mask mode matching the main operator. `None` maps to 0. Supported values are 0, 3, and 4. |
| `win_left` | Optional attribute | int | `-1` | Left window size for mode 4. Use `-1` for no left bound. Other modes require `-1`. |
| `win_right` | Optional attribute | int | `-1` | Right window size for mode 4. Use `-1` for no right bound. Other modes require `-1`. |
| `layout_q` | Optional attribute | str | `"BSND"` | Query layout. Supports `BSND`, `BNSD`, and `TND`. |
| `metadata` | Output | Tensor (INT32) | — | The shape of metadata is dynamically calculated based on the number of batches and the number of device cores. |

## Constraints

- `flash_mla_metadata` and `flash_mla` must be used together. Generate `metadata` with `flash_mla_metadata`, then pass the returned tensor to `flash_mla`. Both calls must use matching sequence lengths, head counts, head dimensions, query layout, and mask settings.
- With `BSND` or `BNSD` queries, the output layout must match the query layout. If `seqused_q` is omitted, set `max_seqlen_q` to the length of the query's S dimension.
- With `TND` queries, pass cumulative lengths in `cu_seqlens_q` starting at 0, and set the output layout to `TND` or `NTD`.
- Optional tensor inputs such as `sinks`, `cu_seqlens_q`, and `seqused_q` do not support empty tensors: omit them (`None`; use `nullptr` in ACLNN/GE). Passing an empty tensor is intercepted with an error.
- Omit `attn_mask` for `mask_mode=0`. Right-aligned causal attention (mode 3) and right-aligned sliding-window attention (mode 4) both use a `2048 × 2048` INT8 mask template with ones above the diagonal and zeros elsewhere.

## Usage

| Invocation method | Example | Description |
| --- | --- | --- |
| PyTorch API | [PyTorch example (Chinese)](./docs/torchapi_flash_mla_en.md#example) | First call `cann_ops_transformer.ops.flash_mla_metadata` to generate `metadata`. Then call `cann_ops_transformer.ops.flash_mla`, passing the returned tensor as `metadata=metadata`. |
