# quant_flash_attn

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T12:42:00.425Z -->

## Applicable Products

<!-- npu="960" id25 -->

- <term>Ascend 960DT products</term>: Supported

<!-- end id25 -->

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

  `quant_flash_attn` is an extension API of `cann_ops_transformer` based on `torch_npu`, used to call the `QuantFlashAttn` operator to perform full-quantization attention computation in quantization use cases, unifying training and inference.

  <!-- npu="960" id26 -->
  <term>Ascend 960DT products</term>:

  - MXFP8 use case: Q, K, and V use MXFP8 quantization (`quant_mode=1`). During Paged Attention decode and prefill, you can keep the V values for the remaining tokens (fewer than 64) in BFLOAT16. Pass the tail block using `v_tail`, `block_table_tail`, and `seqused_v_tail`.
  - HiF4 use case: Q, K, and V use HiF4 quantization, and P uses FP8_E4M3 quantization (`quant_mode=10`). Both prefill and decode are supported and are distinguished by `layout_q_descale`: `BNSD` indicates prefill, and `N2TGD` indicates decode.

  <!-- end id26 -->

  <!-- npu="950" id7 -->
  <term>Ascend 950PR&950DT products</term> support three quantization use cases.

  - HIF8 use case: Q/K/V all use HIFLOAT8 per-tensor quantization, and dropout is supported (see Formula for the dropout computation and dropmask generation semantics).
  - MXFP8 use case: Q, K, and V use MXFP8 quantization (`quant_mode=1`). Both prefill and decode support sliding window attention (`mask_mode=4`). For Paged Attention, you can keep the last partial block of V (fewer than 64 tokens) in BFLOAT16. Pass the tail block using `v_tail`, `block_table_tail`, and `seqused_v_tail`.
  - FP8 use case: Q/K use FP8_E4M3 per-token-head quantization, and V uses FP8_E4M3 per-head quantization.
  <!-- end id7 -->

  <!-- npu="A3,910b" id8 -->
  <term>Atlas A2 products</term> and <term>Atlas A3 products</term> support fully quantized INT8 MHA/GQA with INT8 Q, K, and V inputs, BF16 output, and KV layouts including BNSD, BSND, TND, and paged layouts.
  <!-- end id8 -->

  `quant_flash_attn_metadata` is the metadata generation API of `quant_flash_attn`, used to generate metadata before the main operator executes. The metadata records the AICore/AIVCore task split data. When using metadata, the typical call flow is as follows:

  1. Prepare inputs such as `q`, `k`, and `v`.
  2. Call `quant_flash_attn_metadata` to generate `metadata`.
  3. Call `quant_flash_attn` and pass the `metadata` obtained in the previous step to the main operator.

- **Formula**:

  self-attention builds an attention model using the relationships within the input samples. The principle is: assume an input sample sequence $x$ of length $n$, where each element of $x$ is a $d$-dimensional vector. Each $d$-dimensional vector can be regarded as a token embedding. The sequence is transformed through 3 weight matrices to obtain 3 matrices of dimension $n \times d$.

  The computation formula of self-attention is generally defined as follows, where $Q$, $K$, and $V$ are important attribute elements of the input samples, that is, matrices obtained by transforming the input samples in space, and they can be unified into one feature space. $Q$, $K$, and $V$ are input in low-precision format and carry the corresponding dequantization scale. "Attention" in the formula and the operator name is short for "self-attention".

  $$
  Attention(Q,K,V)=Score(Q,\ K) V
  $$

  In this operator, the Score function adopts the Softmax function. The self-attention computation formula is:

  $$
  Attention(Q,K,V)=Softmax(\frac{QK^T}{\sqrt{d}})V
  $$

  The product of $Q$ and $K^T$ represents the attention of the input $x$. To prevent this value from becoming excessively large, it is usually divided by $\sqrt{d}$ for scaling, and each row is normalized by softmax. The result is then multiplied by $V$ to obtain an $n \times d$ matrix.

  After **return_softmax_lse** is enabled, the return value softmax_lse is calculated as follows:

  $$
  S = \frac{QK^T}{\sqrt{d}}
  $$

  $$
  softmax\_max = max(S)
  $$

  $$
  softmax\_lse = log{\sum e^{S-softmax\_max}} + softmax\_max
  $$

  <!-- npu="950" id41 -->
  <term>Ascend 950PR&950DT products</term>: Dropout is available only for the HIF8 (`quant_mode=0`) forward pass with non-paged KV. When `dropout_p > 0`, inverted dropout is applied to the element at logical coordinate $(b, h, s_1, s_2)$ in the softmax probability matrix $P$.

  $$
  P'_{ij} = \frac{M_{ij}}{1-dropout\_p} \cdot P_{ij},\quad M_{ij}\in\{0,1\}
  $$

  $$
  Attention(Q,K,V)_i = \sum_j P'_{ij}V_j
  $$

  Here $M_{ij}$ is the keep mask and $keep\_prob = 1 - dropout\_p$. Dropout does not change the softmax denominator or `softmax_lse`, which are still computed from the un-dropped $P$. Only the numerator passed to $PV$ is multiplied by $M_{ij}/keep\_prob$.

  **dropmask generation semantics**:

  - Random values are generated by Philox4x32-7. The key consists of the low 32 bits and high 32 bits of `seed`. If `seed` or `offset` is not passed, it is treated as 0.
  - `offset` is aligned up to 16 bytes (one counter), that is, $aligned\_counter = \lceil offset / 16 \rceil$.
  - Let $N_q$ be the total number of query heads (after GQA expansion), $Q_b$ and $K_b$ be the actual Q/KV sequence lengths of batch $b$, and $S_b = \lceil K_b / 16 \rceil$. The random counter coordinate of logical coordinate $(b, h, s_1, s_2)$ is:

    $$
    counter(b,h,s_1,s_2) = aligned\_counter + N_q\sum_{i<b}(Q_i \cdot \lceil K_i/16 \rceil) + h \cdot Q_b \cdot S_b + s_1 \cdot S_b + \lfloor s_2/16 \rfloor
    $$

    It is independent of tile partitioning and core scheduling, so the same logical coordinate always maps to the same counter.

  - Each counter is processed by Philox4x32-7 to produce four uint32 values, which are split into 16 random bytes $r_j \in [0,255]$ in little-endian order. The $j$-th byte corresponds to $s_2 \bmod 16 = j$.
  - Keep rule: $M_{ij}=1$ if and only if $r_j \le \lfloor 255 \cdot (1-dropout\_p) \rfloor$; otherwise $M_{ij}=0$ (dropped).

  <!-- end id41 -->

  <!-- npu="960" id51 -->
  <term>Ascend 960DT products</term>: Dropout is currently not supported. Keep `dropout_p` at its default value of 0.0 and do not pass `seed` or `offset` (`None`).
  <!-- end id51 -->

> [!NOTE]
>
> The Q, K, V data layout can be interpreted in multiple dimensions. B (Batch) indicates the batch size batch_size of input samples, S (Seq-Length) indicates the sequence length of input samples, H (Hidden-Size) indicates the hidden size, N (Head-Num) indicates the number of heads, D (Head-Dim) indicates the size of the smallest unit headdim in the hidden layer, and D=H/N. Q_T indicates the cumulative sum of the sequence lengths of all query Batch input samples, and KV_T indicates the cumulative sum of the sequence lengths of all K and V Batch input samples. Q_S indicates the sequence length of the input q tensor, Q_N indicates the number of heads of the input q tensor, KV_S indicates the sequence length of the input k/v tensor, and KV_N indicates the number of heads of the input k/v tensor.

## Function Prototype

<!-- npu="960,950,A3,910b" id9 -->
Before calling the quant_flash_attn API, call the prerequisite API quant_flash_attn_metadata to complete the load balancing computation for quant_flash_attn.

```python
cann_ops_transformer.ops.quant_flash_attn_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    quant_mode,
    *,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    head_dim_v=None,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    layout_q="BSND",
    layout_q_descale="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    is_grad_enabled=False
) -> Tensor
```
<!-- end id9 -->

```python
cann_ops_transformer.ops.quant_flash_attn(
    q,
    k,
    v,
    q_descale,
    k_descale,
    v_descale,
    quant_mode,
    *,
    block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    p_scale=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    v_tail=None,
    block_table_tail=None,
    seqused_v_tail=None,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_q_descale="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    return_softmax_lse=False,
    dropout_p=0.0,
    seed=None,
    offset=None
) -> (Tensor, Tensor)
```

## Enumerations

The Python API supports passing the `IntEnum` enumeration or the corresponding int value for `quant_mode` and `mask_mode`. The enumerations are defined in `cann_ops_transformer.ops.quant_flash_attn`:

### quant_mode Enum

| Enumeration Name                                                 |  Value  | Meaning |
| :------------------------------------------------------------ | :-: | :------ |
| `A8C8_QKV_HIF8_PER_TENSOR_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32` |  0  | HIF8 use case. |
| `A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32`           |  1  | MxFP8 use case. |
| `A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32` |  6  | FP8 use case. |
| `A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16`                       |  10  | HiF4 use case. |
| `A8C8_QK_INT8_PER_TOKEN_HEAD_V_INT8_PER_HEAD_P_INT8_PER_TENSOR_SOFTMAX_FP16` | 12 | Fully quantized INT8 with non-paged or paged KV. |

### mask_mode Enumeration

| Enumeration Name | Value | Meaning                             |
| :--------------- | :-: | :-------------------------------------- |
| `NO_MASK`        |  0  | Full computation mode (default value)   |
| `CAUSAL`         |  3  | Causal mode                             |
| `SLIDING_WINDOW` |  4  | Sliding window aligned to the bottom right |

<!-- npu="950" id42 -->
- <term>Ascend 950PR&950DT products</term>: Only the MXFP8 (`quant_mode=1`) forward pass supports `mask_mode=4`, for both prefill and decode. For the window calculation, see [Mask parameter group](#mask-parameter-group).
<!-- end id42 -->

<!-- npu="960" id43 -->
- <term>Ascend 960DT products</term>: `mask_mode=4` is unsupported.
<!-- end id43 -->

<!-- npu="A3,910b" id44 -->
- <term>Atlas A3 products</term> and <term>Atlas A2 products</term>: Only `mask_mode=0` and `mask_mode=3` are supported. Omit `attn_mask` in both modes.
<!-- end id44 -->

## Baseline Information Description

In the document constraints, common fields are defined as follows:

|   Name  |                                                                             Meaning                                                                             |
| :---: | :--------------------------------------------------------------------------------------------------------------------------------------------------------: |
|   B   |                                                                      Batch, indicating the input sample batch size.                                                                       |
|  Q_N |                                                                 Number of heads of the input q tensor, corresponding to N in the q shape.                                                                 |
| KV_N |                                                               Number of heads of the input k/v tensor, corresponding to N in the k/v shape.                                                               |
|  Q_S |                                                                Sequence length of the input q tensor, corresponding to S in the q shape.                                                                |
| KV_S |                                                              Sequence length of the input k/v tensor, corresponding to S in the k/v shape.                                                              |
|  Q_T |                                                                  Cumulative sum of sequence lengths of all batches in the input q tensor.                                                                  |
| KV_T |                                                                 Cumulative sum of sequence lengths of all batches in the input k/v tensor.                                                                 |
|   D   |                                                        Minimum hidden layer unit size (headdim) of the input q/k.                                        |
|   D_v   | Head dimension of the input `v` and output `attn_out`. Defaults to `D`. |
|   Bs  |                                                               Block size of the KV cache in the Paged Attention use case.                                                              |
|   Bn  | Number of blocks of the KV cache in the Paged Attention use case. In the shape of k/v, Bn is the total number of physically stored blocks in the KV cache, Bn = Σ ⌈KV sequence length of each batch / Bs⌉; in the shape of block_table, Bn is the maximum number of blocks for a single batch, Bn = max ⌈KV sequence length of each batch / Bs⌉. |

## Parameters

The tables list the combined support across products. Use values that satisfy the constraints for the selected product and quantization mode.

<!-- npu="960,950" id27 -->
For supported combinations of `D` and `D_v` (`head_dim` and `head_dim_v`) and the allowed values of `sinks` and `mask_mode` in MXFP8 mode (`quant_mode=1`), see [MXFP8 Specification Differences](#mxfp8-specification-differences).
<!-- end id27 -->

### quant_flash_attn_metadata

| Name | Type | Required/Optional | Description | Data Type | Data Format | Dimension | Non-contiguous Tensor |
| :----------------- | :------------ | :---- | :-------------------------------------------------------------------------------- | :----- | :--- | :----- | :-------- |
| num_heads_q      | int           | Required    | Number of Query heads.                                                                       | int32  | -    | -      | -         |
| num_heads_kv     | int           | Required    | Number of Key/Value heads.                                                                   | int32  | -    | -      | -         |
| head_dim          | int           | Required    | Dimension of each attention head.                                                                         | int32  | -    | -      | -         |
| quant_mode        | int/QuantMode | Required    | Quantization mode. Pass a QuantMode member or the corresponding integer 0, 1, 6, or 12. | int32  | -    | -      | -         |
| cu_seqlens_q     | Tensor        | Optional    | Cumulative sequence length of Q, used to handle variable-length sequences. The first element must be 0.                                                       | int32  | ND   | (B+1,) | ×         |
| cu_seqlens_kv    | Tensor        | Optional    | Cumulative sequence length of KV, used to handle variable-length sequences. The first element must be 0.                                                      | int32  | ND   | (B+1,) | ×         |
| seqused_q         | Tensor        | Optional    | Specifies the actual sequence length used in each batch of q, to truncate redundancy.                                                          | int32  | ND   | (B,)   | ×         |
| seqused_kv        | Tensor        | Optional    | Specifies the actual sequence length used in each batch of kv, to truncate redundancy.                                                         | int32  | ND   | (B,)   | ×         |
| batch_size        | int           | Optional    | Batch size. If not passed, it is derived from cu_seqlens_q or seqused_q. The default value is None.                               | int32  | -    | -      | -         |
| max_seqlen_q     | int           | Optional    | Specifies the upper limit of the query q sequence length.                                                                      | int32  | -    | -      | -         |
| max_seqlen_kv    | int           | Optional    | Specifies the upper limit of the sequence lengths of key k and value v.                                                                    | int32  | -    | -      | -         |
| head_dim_v       | int           | Optional    | Head dimension `D_v` of V. The default value `None` means that the dimension is the same as `head_dim`. | int32  | -    | -      | -         |
| mask_mode         | int/MaskMode  | Optional    | Mask mode. Pass a `MaskMode` member or its integer value (`0`, `3`, or `4`). The default is `0`. See [mask_mode Enumeration](#mask_mode-enumeration) for restrictions. | int32  | -    | -      | -         |
| win_left          | int           | Optional    | Left window distance in tokens. The default `-1` leaves this side unbounded. | int32  | -    | -      | -         |
| win_right         | int           | Optional    | Right window distance in tokens. The default `-1` leaves this side unbounded. | int32  | -    | -      | -         |
| layout_q          | string        | Optional    | Defines the layout format of the input q tensor.                                                                      | string | -    | -      | -         |
| layout_q_descale | string        | Optional    | Defines the layout format of the input q_descale tensor.                                                             | string | -    | -      | -         |
| layout_kv         | string        | Optional    | Defines the layout format of the input k and v tensors.                                                                    | string | -    | -      | -         |
| layout_out        | string        | Optional    | Defines the layout format of the output tensor.                                                                       | string | -    | -      | -         |
| is_grad_enabled  | bool          | Optional    | Whether to enable metadata generation for the backward gradient use case. The default value is False. Only the HIF8 use case (`quant_mode=0`) supports setting it to `True`; the metadata is then used by the companion backward operator quant_flash_attn_grad. Other quantization modes support only `False`. | BOOL   | -    | -      | -         |

### quant_flash_attn

| Name             | Type | Required/Optional | Description | Data Type                | Data Format | Dimensions                                                                                                         | Non-contiguous Tensor |
| :------------------- | :------------ | :---- | :--------------------------------------------------- | :---------------------- | :--- | :----------------------------------------------------------------------------------------------------------------- | :-------- |
| q                    | Tensor        | Required | Q in the formula. | int8/float8_e4m3fn/hifloat8/hifloat4 | ND   | <ul><li>(Q_T, Q_N, D)</li><li>(B, Q_N, Q_S, D)</li><li>(B, Q_S, Q_N, D)</li><li>(Q_N, Q_T, D)</li></ul> | ×         |
| k                    | Tensor        | Required | K in the formula. | int8/float8_e4m3fn/hifloat8/hifloat4 | ND   | <ul><li>(KV_T, KV_N, D)</li><li>(B, KV_N, KV_S, D)</li><li>(B, KV_S, KV_N, D)</li><li>(Bn, KV_N, Bs, D)</li><li>(Bn, KV_N, D/32, Bs, 32)</li><li>(Bn, Bs, KV_N, D)</li><li>(Bn, KV_N, D/64, Bs, 64)</li></ul> | √         |
| v                    | Tensor        | Required | V in the formula. | int8/float8_e4m3fn/hifloat8/hifloat4 | ND   | <ul><li>(KV_T, KV_N, D_v)</li><li>(B, KV_N, KV_S, D_v)</li><li>(B, KV_S, KV_N, D_v)</li><li>(Bn, KV_N, Bs, D_v)</li><li>(Bn, KV_N, D_v/32, Bs, 32)</li><li>(Bn, Bs, KV_N, D_v)</li><li>(Bn, KV_N, D_v/64, Bs, 64)</li></ul> | √         |
| q_descale           | Tensor        | Required | Dequantization scale of q. | float8_e8m0/float32/hifloat4_scale | ND   | <ul><li>(Q_T, Q_N, ⌈D/64⌉, 2)</li><li>(KV_N, Q_T, G, ⌈D/64⌉, 2)</li><li>(B, Q_N, Q_S, ⌈D/64⌉, 2)</li><li>(B, Q_S, Q_N, ⌈D/64⌉, 2)</li><li>(B, KV_N, Q_S, G, ⌈D/64⌉, 2)</li><li>(Q_N, Q_T)</li><li>(1,)</li><li>(Q_T, Q_N)</li><li>(B, Q_N, Q_S)</li><li>(B, Q_S, Q_N)</li><li>(B, Q_N, Q_S, ⌈D/64⌉)</li><li>(KV_N, Q_T, G, ⌈D/64⌉)</li></ul> | ×         |
| k_descale           | Tensor        | Required | Dequantization scale of k. | float8_e8m0/float32/hifloat4_scale | ND   | <ul><li>(KV_T, KV_N, ⌈D/64⌉, 2)</li><li>(B, KV_N, KV_S, ⌈D/64⌉, 2)</li><li>(B, KV_S, KV_N, ⌈D/64⌉, 2)</li><li>(Bn, KV_N, Bs, ⌈D/64⌉, 2)</li><li>(Bn, KV_N, Bs/16, ⌈D/64⌉, 16, 2)</li><li>(Bn, KV_N, Bs)</li><li>(1,)</li><li>(KV_T, KV_N)</li><li>(B, KV_N, KV_S)</li><li>(B, KV_S, KV_N)</li><li>(Bn, Bs, KV_N, ⌈D/64⌉, 2)</li><li>(B, KV_N, KV_S, ⌈D/64⌉)</li><li>(Bn, KV_N, Bs, ⌈D/64⌉)</li><li>(Bn, Bs, KV_N, ⌈D/64⌉)</li><li>(Bn, KV_N, Bs/16, ⌈D/64⌉, 16)</li></ul> | √         |
| v_descale           | Tensor        | Required | Dequantization scale of v. | float8_e8m0/float32/hifloat4_scale | ND   | <ul><li>(KV_T/64, KV_N, D_v, 2)</li><li>(B, KV_N, KV_S/64, D_v, 2)</li><li>(B, KV_S/64, KV_N, D_v, 2)</li><li>(Bn, KV_N, Bs/64, D_v, 2)</li><li>(Bn, KV_N, D_v/16, Bs/64, 16, 2)</li><li>(KV_N,)</li><li>(1,)</li><li>(Bn, Bs/64, KV_N, D_v, 2)</li><li>(B, KV_N, D_v, ⌈KV_S/64⌉)</li><li>(Bn, KV_N, D_v/16, Bs/64, 16)</li><li>(Bn, KV_N, Bs/64, D_v)</li><li>(Bn, Bs/64, KV_N, D_v)</li></ul> | √         |
| quant_mode          | int/QuantMode | Required | Quantization mode. Supports passing the enumeration or the corresponding int value. See "quant_mode Enum" for the enumeration definition. | int32                   | -    | -                                                                                                                  | -         |
| block_table         | Tensor        | Optional | Block index mapping in block-wise attention computation. | int32                   | ND   | (B, Bn)                                                                                                            | ×         |
| cu_seqlens_q       | Tensor        | Optional | Cumulative sequence length of Q, used to handle variable-length sequences. The first element must be 0. | int32                   | ND   | (B+1,)                                                                                                             | ×         |
| cu_seqlens_kv      | Tensor        | Optional | Cumulative sequence length of KV, used to handle variable-length sequences. The first element must be 0. | int32                   | ND   | (B+1,)                                                                                                             | ×         |
| seqused_q           | Tensor        | Optional | Specifies the actual sequence length used in each batch to truncate redundant computation. | int32                   | ND   | (B,)                                                                                                               | ×         |
| seqused_kv          | Tensor        | Optional | Specifies the actual sequence length used in each batch to truncate redundant computation. | int32                   | ND   | (B,)                                                                                                               | ×         |
| p_scale             | Tensor        | Optional | Quantization parameter of P. | float32                 | ND   | (1,)                                                                                                               | ×         |
| sinks                | Tensor        | Optional | Learnable input tensor for Attention Sink. Omit `sinks` or pass `None` to disable Attention Sink. For product-specific support, see [Constraints](#constraints). | float32                 | ND   | (Q_N,)                                                                                                            | ×         |
| attn_mask           | Tensor        | Optional | Omit for mode 0 or INT8 quantization. For all other supported combinations, modes 3 and 4 require an INT8 template. | int8                    | ND   | (2048, 2048)                                                                                                       | ×         |
| metadata             | Tensor        | Optional    | Task split data generated by `quant_flash_attn_metadata`. Passing it optimizes scheduling. | int32                   | ND   | (2, max_schedule_size) | ×         |
| v_tail               | Tensor        | Optional    | BF16 high-precision V tail block. Defaults to None. When enabled, it is passed in together with the other two tail-block parameters. | bfloat16                | ND   | See "V high-precision tail block parameter group". | See below. |
| block_table_tail     | Tensor        | Optional    | Independent block table of the high-precision tail block, indexing dimension 0 of v_tail. Defaults to None. | int32                   | ND   | (B, Bt)                                                                                                            | ×         |
| seqused_v_tail       | Tensor        | Optional    | Effective V tail block length of each batch. Defaults to None. | int32                   | ND   | (B,)                                                                                                               | ×         |
| softmax_scale       | float         | Optional    | Scaling factor that can be explicitly set to override the default computation. | float32                 | -    | -                                                                                                                  | -         |
| mask_mode           | int/MaskMode  | Optional | Mask mode. Pass a `MaskMode` member or its integer value (`0`, `3`, or `4`). The default is `0`. See [mask_mode Enumeration](#mask_mode-enumeration) for restrictions. | int32                   | -    | -                                                                                                                  | -         |
| win_left            | int           | Optional | Left window distance in tokens. The default `-1` leaves this side unbounded. | int32                   | -    | -                                                                                                                  | -         |
| win_right           | int           | Optional | Right window distance in tokens. The default `-1` leaves this side unbounded. | int32                   | -    | -                                                                                                                  | -         |
| max_seqlen_q       | int           | Optional | Specifies the maximum length of the query q sequence. The value must be greater than or equal to 0 when passed. -1 indicates that the parameter is not passed. | int32                   | -    | -                                                                                                                  | -         |
| max_seqlen_kv      | int           | Optional | Specifies the maximum length of the key k and value v sequences. The value must be greater than or equal to 0 when passed. -1 indicates that the parameter is not passed. | int32                   | -    | -                                                                                                                  | -         |
| layout_q            | string        | Optional | Defines the layout format of input tensor q. | string                  | -    | -                                                                                                                  | -         |
| layout_q_descale   | string        | Optional | Defines the layout format of input tensor q_descale. | string                  | -    | -                                                                                                                  | -         |
| layout_kv           | string        | Optional | Defines the layout format of input tensors k and v. | string                  | -    | -                                                                                                                  | -         |
| layout_out          | string        | Optional | Defines the layout format of the output tensor. | string                  | -    | -                                                                                                                  | -         |
| return_softmax_lse | bool          | Optional | Whether to obtain the LSE result of softmax. | BOOL                    | -    | -                                                                                                                  | -         |
| dropout_p          | float         | Optional | Dropout probability in the range `[0.0, 1.0)`. The default value `0.0` disables dropout. Dropout can be enabled only in the HIF8 non-paged KV forward path on Ascend 950PR&950DT products; it cannot be enabled in other scenarios. | float32                 | -    | -                                                                                                                  | -         |
| seed                | Tensor        | Optional | Dropout random seed. Pass only when dropout_p > 0. The dtype must be uint64 and the shape must be (1,). | uint64                  | ND   | (1,)                                                                                                               | ×         |
| offset              | Tensor        | Optional | Dropout random offset. Pass only when dropout_p > 0. The dtype must be uint64 and the shape must be (1,). | uint64                  | ND   | (1,)                                                                                                               | ×         |

## Returns

### quant_flash_attn_metadata

| Name | Type | Required/Optional | Description                        | Data type | Data format | Dim                      | Non-contiguous Tensor |
| :------- | :----- | :---- | :------------------------ | :---- | :--- | :----------------------- | :-------- |
| metadata | Tensor | Required    | Task split data of quant_flash_attn. | int32 | ND   | (2, max_schedule_size) | ×         |

### quant_flash_attn

| Name      | Type   | Required/Optional | Description | Data Type     | Data Format | Dimension              | Non-contiguous Tensor |
| :----------- | :----- | :---- | :--- | :------- | :--- | :--- | :-------- |
| attn_out    | Tensor | Required    | Computation output of quant_flash_attn. | bfloat16 | ND   | <ul><li>(Q_T, Q_N, D_v) (TND)</li><li>(B, Q_S, Q_N, D_v) (BSND)</li><li>(B, Q_N, Q_S, D_v) (BNSD)</li></ul> | ×         |
| softmax_lse | Tensor | Optional    | LSE result of softmax. When `return_softmax_lse` is True, a Tensor is output with a shape that depends on the layout_q; when `return_softmax_lse` is False, an empty Tensor is output. | float32  | ND   | <ul><li>(Q_N, Q_T) (TND/NTD)</li><li>(B, Q_N, Q_S) (BSND)</li><li>(B, Q_N, Q_S) (BNSD)</li></ul> | ×         |

## Constraints

<!-- npu="960" id36 -->
- <term>Ascend 960DT products</term>: The following general constraints apply.
<!-- end id36 -->

<!-- npu="950" id37 -->
- <term>Ascend 950PR&950DT products</term>: The following general constraints apply.
<!-- end id37 -->

<!-- npu="960,950" id17 -->

- During tiling, `quant_flash_attn` does not check individual element values in `cu_seqlens_q`, `cu_seqlens_kv`, `seqused_q`, `seqused_kv`, `block_table`, `block_table_tail`, `seqused_v_tail`, or `attn_mask`. The caller must ensure that these values are valid. Invalid element values cause undefined behavior, such as incorrect results or a program crash due to invalid memory access.
- The caller must use the same values for parameters shared by `quant_flash_attn_metadata` and `quant_flash_attn`. The operator does not check consistency between the two calls. Inconsistent values for shared parameters cause undefined behavior, such as incorrect results or a program crash due to invalid memory access.

> [!NOTE]
>
> Only Paged Attention supports non-contiguous `k`, `v`, `k_descale`, and `v_descale` tensors. Each dimension of these four tensors must have a nonzero `stride`. For the axes that can be non-contiguous, see <a href="#paged-attention-parameter-group">Paged Attention Parameter Group</a>.

<!-- end id17 -->

<!-- npu="950" id31 -->
- <term>Ascend 950PR&950DT products</term>: In Paged Attention, when `quant_mode=6`, `v_descale` must be contiguous.
<!-- end id31 -->

<!-- npu="960" id38 -->
- <term>Ascend 960DT products</term>: In the HiF4 (`quant_mode=10`) decode use case, `k`, `v`, `k_descale`, and `v_descale` must be contiguous.
<!-- end id38 -->

<!-- npu="960,950" id28 -->
### MXFP8 Specification Differences

The following differences apply to MXFP8 (`quant_mode=1`) during prefill and decode, including when a high-precision V tail block is used. `D` and `D_v` correspond to `head_dim` and `head_dim_v` in `quant_flash_attn_metadata`, respectively.
<!-- end id28 -->

<!-- npu="960" id29 -->
- <term>Ascend 960DT products</term>: `D` and `D_v` must be equal and set to 64, 72, 128, or 256. The combination `D=192` and `D_v=128` is unsupported. Set `head_dim_v` to `None` or the same value as `head_dim`. Attention Sink is unsupported. Omit `sinks` or pass `None` to `quant_flash_attn`. Mode 4 is unsupported.
<!-- end id29 -->

<!-- npu="950" id30 -->
- <term>Ascend 950PR&950DT products</term>: `D` and `D_v` can both be 64, 72, 128, 256, or 512. The asymmetric combination `D=192` and `D_v=128` is also supported. `sinks` is optional. Sliding window attention (`mask_mode=4`) is supported.
<!-- end id30 -->

### Version Matching Requirements

The underlying layer reuses the `aclnnQuantFlashAttnGetWorkspaceSize` and `aclnnQuantFlashAttn` interface names. The workspace query interface adds three tail-block parameters (`v_tail`, `block_table_tail`, and `seqused_v_tail`) after `metadata`, adds two dropout RNG parameters (`seed` and `offset`) after `seqused_v_tail` and before `quant_mode`, and adds `dropout_p` after `return_softmax_lse` and before `attn_out`. This signature is not binary compatible with the interface before the high-precision tail block and dropout were introduced. The comparison before and after the change is as follows:

```cpp
// Before the change
aclnnQuantFlashAttnGetWorkspaceSize(..., attn_mask, metadata, quant_mode, ..., return_softmax_lse, attn_out, softmax_lse, workspaceSize, executor);
// After the change (v_tail, block_table_tail, and seqused_v_tail are added in sequence after metadata; seed and offset are added after seqused_v_tail; dropout_p is added after return_softmax_lse)
aclnnQuantFlashAttnGetWorkspaceSize(..., attn_mask, metadata, v_tail, block_table_tail, seqused_v_tail, seed, offset, quant_mode, ..., return_softmax_lse, dropout_p, attn_out, softmax_lse, workspaceSize, executor);
```

When upgrading, you must rebuild and install the custom package and the `cann_ops_transformer` Torch extension, and load them in a new Python process. Confirm that the actual loaded artifacts corresponding to `ASCEND_CUSTOM_OPP_PATH`, `LD_LIBRARY_PATH`, and the extension build cache are all the target version.

> [!NOTE]
>
> Updating only the custom package or the Torch extension causes parameter misalignment in the underlying calls, which may lead to a segmentation fault. Passing `None` or `0` for all three tail-block parameters and for `seed`, `offset`, and `dropout_p` still occupies the parameter positions and cannot replace the version-matching update.

<!-- npu="960,950,A3,910b" id21 -->
### Feature Parameter Group

|       Feature Parameter Group       | Parameter Field Name |  Field Grouping  | Field Type |
| :----------------: | :------------------: | :--------------: | :----: |
|       Common parameter group        |           q          |       INPUT      | Tensor |
|               <br />                |           k          |       INPUT      | Tensor |
|               <br />                |           v          |       INPUT      | Tensor |
|               <br />                |       metadata       |  INPUT(OPTIONAL) | Tensor |
|               <br />                |    softmax_scale    |  ATTR(OPTIONAL)  | double |
|               <br />                |       layout_q      |  ATTR(OPTIONAL)  | string |
|               <br />                |  layout_q_descale  |  ATTR(OPTIONAL)  | string |
|               <br />                |      layout_kv      |  ATTR(OPTIONAL)  | string |
|               <br />                |      layout_out     |  ATTR(OPTIONAL)  | string |
|               <br />                |       attn_out      |      OUTPUT      | Tensor |
|  Full quantization parameter group  |      quant_mode     |       ATTR       |   int  |
|               <br />                |      q_descale      |       INPUT      | Tensor |
|               <br />                |      k_descale      |       INPUT      | Tensor |
|               <br />                |      v_descale      |       INPUT      | Tensor |
|               <br />                |       p_scale       |  INPUT(OPTIONAL) | Tensor |
|        Mask parameter group         |      mask_mode      |  ATTR(OPTIONAL)  |   int  |
|               <br />                |       win_left      |  ATTR(OPTIONAL)  |   int  |
|               <br />                |      win_right      |  ATTR(OPTIONAL)  |   int  |
|               <br />                |      attn_mask      |  INPUT(OPTIONAL) | Tensor |
|     SeqLengths parameter group      |    cu_seqlens_q    |  INPUT(OPTIONAL) | Tensor |
|               <br />                |    cu_seqlens_kv   |  INPUT(OPTIONAL) | Tensor |
|               <br />                |      seqused_q      |  INPUT(OPTIONAL) | Tensor |
|               <br />                |      seqused_kv     |  INPUT(OPTIONAL) | Tensor |
|               <br />                |    max_seqlen_q    |  ATTR(OPTIONAL)  |   int  |
|               <br />                |    max_seqlen_kv   |  ATTR(OPTIONAL)  |   int  |
|   Paged Attention parameter group   |     block_table     |  INPUT(OPTIONAL) | Tensor |
|  V high-precision tail block parameter group  |       v_tail        |  INPUT(OPTIONAL) | Tensor |
|               <br />                |   block_table_tail   |  INPUT(OPTIONAL) | Tensor |
|               <br />                |   seqused_v_tail    |  INPUT(OPTIONAL) | Tensor |
|        Sinks parameter group        |         sinks        |  INPUT(OPTIONAL) | Tensor |
|       Dropout parameter group       |      dropout_p      |  ATTR(OPTIONAL)  | double |
|               <br />                |         seed         |  INPUT(OPTIONAL) | Tensor |
|               <br />                |        offset        |  INPUT(OPTIONAL) | Tensor |
|     SoftmaxLSE parameter group      | return_softmax_lse |  ATTR(OPTIONAL)  |  bool  |
|               <br />                |     softmax_lse     | OUTPUT(OPTIONAL) | Tensor |

<!-- end id21 -->

### Parameter Group Constraints

<!-- npu="960" id34 -->
- <term>Ascend 960DT products</term>: When using MXFP8 (`quant_mode=1`) or HiF4 (`quant_mode=10`), only the general constraints and the entries marked MXFP8/HiF4 in the tables below apply.
<!-- end id34 -->

<!-- npu="950" id35 -->
- <term>Ascend 950PR&950DT products</term>: Follow the general constraints and those for the selected quantization mode.
<!-- end id35 -->

<!-- npu="960,950" id50 -->
For the quantization modes supported by each product, see [Function](#function). For supported head dimension combinations and `sinks` values in MXFP8 mode, see [MXFP8 Specification Differences](#mxfp8-specification-differences).

<!-- end id50 -->

<!-- npu="960,950" id23 -->
#### Common Parameter Group

- Only the HIF8 use case (`quant_mode=0`) supports setting `is_grad_enabled=True`; the resulting `metadata` is used by the companion backward operator `quant_flash_attn_grad`. Other quantization modes do not support setting it to `True` and accept only `False` (the default).

- For MXFP8, call `quant_flash_attn_metadata` on the target device to generate `metadata`; `is_grad_enabled` accepts only `False` (the default). Do not reuse `metadata` across products because their core scheduling policies can differ.

- For FP8, `is_grad_enabled` accepts only `False` (the default).

- For HiF4, `is_grad_enabled` accepts only `False` (the default).

- Handling of empty input parameters:
  - An empty Tensor refers to a required input or output whose shape size is 0, i.e., any axis is 0.
  - All use cases that trigger an empty Tensor are intercepted with an error reported.

- q, k, v, and attn_out validation:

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
    <th>Single-Parameter Check</th>
    <th>Existence Check</th>
    <th>Consistency Check</th>
    <th>Feature Cross-Check</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>q</td>
        <td>            <ul>
                <li>tensor_type supports float8_e4m3fn/hifloat8/hifloat4.</li>
                <li>shape dim supports 3, 4.</li>
            </ul>
        </td>
        <td rowspan="4">            Must exist.
        </td>
        <td rowspan="4">            <ul>
                <li>The data types of q, k, and v must be the same.</li>
            </ul>
        </td>
        <td rowspan="4">            <ul>
                <li>q/k/v dtype must exactly match quant_mode: float8_e4m3fn for the MxFP8 use case, hifloat8 for the HIF8 use case, float8_e4m3fn for the FP8 use case, and hifloat4 for the HiF4 use case.</li>
                <li>q/attn_out shape dim must exactly match quant_mode: the MxFP8/HIF8 use cases support 3D/4D (TND is 3D; BNSD/BSND is 4D), the FP8 use case only supports 3D, and the HiF4 use case supports only 4D (BNSD) for prefill and 3D (TND) for decode.</li>
                <li>Axis validation:
                    <ul>
                        <li>65536 > B > 0</li>
                        <li>Q_S > 0; KV_S > 0</li>
                        <li>Q_T > 0, KV_T > 0</li>
                        <li>D only supports 64, 72, 128, 192, 256, or 512 (for head dimension combinations supported by each product in MXFP8 mode, see <a href="#mxfp8-specification-differences">MXFP8 Specification Differences</a>); the HIF8 use case only supports D=128; the FP8 use case only supports D=128; the HiF4 use case only supports D=128.</li>
                        <li>Q_N % KV_N == 0 and Q_N / KV_N > 0</li>
                        <li>Q_N ≤ 256; KV_N ≤ 256; Q_N / KV_N ≤ 64</li>
                    </ul>
                </li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>k</td>
        <td rowspan="2">            <ul>
                <li>tensor_type supports float8_e4m3fn/hifloat8/hifloat4.</li>
                <li>shape dim supports 3, 4, 5.</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>v</td>
    </tr>
    <tr>
        <td>attn_out</td>
        <td>            <ul>
                <li>data_type only supports bfloat16.</li>
                <li>shape dim supports 3, 4.</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>layout_q</td>
        <td>            <ul>
                <li>MxFP8 use case supports TND/BNSD/BSND.</li>
                <li>HIF8 use case supports TND/BSND/BNSD.</li>
                <li>FP8 use case supports NTD.</li>
                <li>HiF4 use case supports BNSD for prefill and TND for decode.</li>
            </ul>
        </td>
        <td rowspan="4">Optional attribute. If it is not passed, the default value BSND is used.</td>
        <td rowspan="4">None</td>
        <td rowspan="4">None</td>
    </tr>
    <tr>
        <td>layout_q_descale</td>
        <td>            <ul>
                <li>MxFP8 use case supports TND/N2TGD/BNSD/BSND/BN2SGD. When D=512, only TND and N2TGD are supported.</li>
                <li>HIF8 use case supports BSND.</li>
                <li>FP8 use case supports NT.</li>
                <li>HiF4 use case supports BNSD for prefill and N2TGD for decode.</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>layout_kv</td>
        <td>            <ul>
                <li>MxFP8 use case supports TND/BNSD/BSND/PA_BBND/PA_BNBD/PA_NZ. PA_NZ is not supported when D=72. BNSD and BSND are not supported when D=512.</li>
                <li>HIF8 use case supports TND/BSND/BNSD.</li>
                <li>FP8 use case supports PA_BNBD.</li>
                <li>HiF4 use case supports BNSD (non-PA) for prefill and only PA_NZ for decode.</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>layout_out</td>
        <td>            <ul>
                <li>MxFP8 use case supports TND/BNSD/BSND.</li>
                <li>HIF8 use case supports TND/BSND/BNSD.</li>
                <li>FP8 use case supports TND.</li>
                <li>HiF4 use case supports BNSD for prefill and TND for decode.</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>metadata</td>
        <td>            <ul>
                <li>tensor_type supports only int32.</li>
                <li>shape is dynamically calculated by quant_flash_attn_metadata.</li>
                <li>Omitting this parameter is not supported currently. If it is not passed, an interception alarm is reported.</li>
            </ul>
        </td>
        <td>Optional parameter</td>
        <td>None</td>
        <td>Must be consistent with the result generated by quant_flash_attn_metadata when passed.</td>
    </tr>
</tbody>
</table>

<!-- end id23 -->

<!-- npu="960,950" id47 -->
#### Full Quantization Parameter Group

Explanation of the quant_mode parameter:

<ul>
    <li>quant_mode=0, A8C8_QKV_HIF8_PER_TENSOR_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32 (HIF8 use case)</li>
    <li>quant_mode=1, A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32 (MxFP8 use case)</li>
    <li>quant_mode=6, A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32 (FP8 use case)</li>
    <li>quant_mode=10, A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16 (HiF4 use case)</li>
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
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>quant_mode</td>
            <td>                <ul>
                    <li>The data_type supports int32.</li>
                    <li>The supported input range is 0, 1, 6, and 10.</li>
                </ul>
            </td>
            <td>Required attribute</td>
            <td>None</td>
            <td rowspan="5">                <ul>
                    <li>For the layout validation rules, see the <a href="#layout-matching-relationship-table">layout matching relationship table</a>.</li>
                    <li>For the q, k, v, and attn_out shape validation rules, see the <a href="#qkv_attn_out_shape-matching-relationship-table">q/k/v/attn_out shape matching relationship table</a>.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>q_descale</td>
            <td>                <ul>
                    <li>tensor_type supports float8_e8m0, float32, and hifloat4_scale.</li>
                    <li>shape dim: 4, 5, or 6 for the MxFP8 use case; 2 for the FP8 use case; 1 for the HIF8 use case; 4 for the HiF4 use case.</li>
                </ul>
            </td>
            <td rowspan="3">Must exist</td>
            <td rowspan="3">                <ul>
                    <li>For the descale shape validation rules, see the <a href="#descale_shape-matching-relationship-table">descale_shape matching relationship table</a>.</li>
                    <li>For the descale dtype validation rules, see the <a href="#descale_dtype-matching-relationship-table">descale_dtype matching relationship table</a>.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>k_descale</td>
            <td>                <ul>
                    <li>tensor_type supports float8_e8m0, float32, and hifloat4_scale.</li>
                    <li>shape dim: 4, 5, or 6 for the MxFP8 use case; 3 for the FP8 use case; 1 for the HIF8 use case; 4 and 5 for the HiF4 use case.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>                <ul>
                    <li>tensor_type supports float8_e8m0, float32, and hifloat4_scale.</li>
                    <li>shape dim: the MxFP8 use case supports 4, 5, and 6; the FP8 use case supports 1; the HIF8 use case supports 1; the HiF4 use case supports 4 and 5.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>p_scale</td>
            <td>                <ul>
                    <li>tensor_type supports only float32.</li>
                    <li>shape supports only (1,).</li>
                    <li>The value must be a finite positive number.</li>
                </ul>
            </td>
            <td>optional parameter</td>
            <td>None</td>
        </tr>
    </tbody>
</table>

layout matching relationship table:<a name="layout-matching-relationship-table"></a>

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 110px">
<col style="width: 130px">
<col style="width: 130px">
<col style="width: 180px">
<col style="width: 110px">
<col style="width: 160px">
</colgroup>
<thead>
<tr>
    <th>quant_mode</th>
    <th>layout_q</th>
    <th>layout_q_descale</th>
    <th>layout_kv</th>
    <th>layout_out</th>
    <th>layout_softmax_lse</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>quant_mode=0 (HIF8)</td>
        <td>TND/BSND/BNSD</td>
        <td>BSND</td>
        <td>TND/BSND/BNSD</td>
        <td>TND/BSND/BNSD</td>
        <td>
            <ul>
                <li>(Q_N, Q_T) (layout_q=TND)</li>
                <li>(B, Q_N, Q_S) (layout_q=BSND/BNSD)</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>quant_mode=1 (MxFP8)</td>
        <td>TND/BNSD/BSND</td>
        <td>            <ul>
                <li>TND (prefill)</li>
                <li>N2TGD (decode, layout_q=TND)</li>
                <li>BNSD (prefill, layout_q=BNSD)</li>
                <li>BSND (prefill, layout_q=BSND)</li>
                <li>BN2SGD (decode, layout_q=BSND)</li>
            </ul>
        </td>
        <td>            <ul>
                <li>TND/BNSD/BSND (non-PA use case, must match layout_q)</li>
                <li>PA_BBND</li>
                <li>PA_BNBD</li>
                <li>PA_NZ (not supported when D=72)</li>
            </ul>
        </td>
        <td>TND/BNSD/BSND (must match layout_q)</td>
        <td>            <ul>
                <li>(Q_N, Q_T) (layout_q=TND)</li>
                <li>(B, Q_N, Q_S) (layout_q=BNSD/BSND)</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>quant_mode=6 (FP8)</td>
        <td>NTD</td>
        <td>NT</td>
        <td>PA_BNBD</td>
        <td>TND</td>
        <td>(Q_N, Q_T)</td>
    </tr>
    <tr>
        <td>quant_mode=10 (HiF4)</td>
        <td>
            <ul>
                <li>BNSD (prefill)</li>
                <li>TND (decode)</li>
            </ul>
        </td>
        <td>
            <ul>
                <li>BNSD (prefill)</li>
                <li>N2TGD (decode, layout_q=TND)</li>
            </ul>
        </td>
        <td>
            <ul>
                <li>BNSD (prefill, non-PA use case)</li>
                <li>PA_NZ (decode, PA use case is mandatory)</li>
            </ul>
        </td>
        <td>Must match layout_q</td>
        <td>(Q_N, Q_T)</td>
    </tr>
</tbody>
</table>

> [!NOTE]
>
> In the HIF8 use case (`quant_mode=0`), layout_q, layout_kv, and layout_out must be the same.
>
> In the MxFP8 use case (`quant_mode=1`), layout_out must be the same as layout_q; when layout_kv is a non-PA layout, it must be the same as layout_q. When layout_q=BNSD, layout_q_descale only supports BNSD (which has better performance in the prefill use case; other layout_q values are recommended for the decode use case). When layout_q=BSND, layout_q_descale is BSND (recommended for the prefill use case) or BN2SGD (recommended for the decode use case). When layout_q=TND, layout_q_descale is TND (recommended for the prefill use case) or N2TGD (recommended for the decode use case).
>
> In the MxFP8 use case (`quant_mode=1`), for performance priority, it is recommended to use `TND` for `layout_q` and `layout_out`.
>
> In the HiF4 use case (`quant_mode=10`), as in the MxFP8 use case, `layout_q_descale` distinguishes prefill from decode, and layout_out must be the same as layout_q. When layout_q=BNSD, layout_q_descale supports only BNSD (layout_kv is BNSD, non-Paged Attention, prefill use case), and mask_mode supports only 0. When layout_q=TND, layout_q_descale is N2TGD (layout_kv is PA_NZ, decode use case). In this case, Paged Attention is mandatory (block_table and seqused_kv are required), mask_mode supports 0 and 3, and layout_q_descale applies to decode use cases with a small G*Q_S (such as autoregressive decoding).

q/k/v descale dtype matching relationship table:<a name="descale_dtype-matching-relationship-table"></a>

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 120px">
        <col style="width: 147px">
        <col style="width: 293px">
    </colgroup>
    <thead>
        <tr>
            <th>quant_mode</th>
            <th>Parameter</th>
            <th>dtype</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td rowspan="3">0</td>
            <td>q_descale</td>
            <td>float32</td>
        </tr>
        <tr>
            <td>k_descale</td>
            <td>float32</td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>float32</td>
        </tr>
        <tr>
            <td rowspan="3">1</td>
            <td>q_descale</td>
            <td>float8_e8m0</td>
        </tr>
        <tr>
            <td>k_descale</td>
            <td>float8_e8m0</td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>float8_e8m0</td>
        </tr>
        <tr>
            <td rowspan="3">6</td>
            <td>q_descale</td>
            <td>float32</td>
        </tr>
        <tr>
            <td>k_descale</td>
            <td>float32</td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>float32</td>
        </tr>
        <tr>
            <td rowspan="3">10</td>
            <td>q_descale</td>
            <td>hifloat4_scale</td>
        </tr>
        <tr>
            <td>k_descale</td>
            <td>hifloat4_scale</td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>hifloat4_scale</td>
        </tr>
    </tbody>
</table>

q_descale shape matching relationship table: <a name="descale_shape-matching-relationship-table"></a>

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 120px">
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 293px">
    </colgroup>
    <thead>
        <tr>
            <th>quant_mode</th>
            <th>Parameter</th>
            <th>layout_q_descale</th>
            <th>shape</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>0</td>
            <td>q_descale</td>
            <td>BSND</td>
            <td>(1,)<br>per-tensor quantization, 1D</td>
        </tr>
        <tr>
            <td rowspan="5">1</td>
            <td rowspan="5">q_descale</td>
            <td>TND</td>
            <td>(Q_T, Q_N, ⌈D/64⌉, 2)<br>Used in the Prefill use case. It is recommended to pass in when G*Q_S > 80.</td>
        </tr>
        <tr>
            <td>N2TGD</td>
            <td>(KV_N, Q_T, G, ⌈D/64⌉, 2)<br>Used in the Decode use case. It is recommended to pass in when G*Q_S <= 80.</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, ⌈D/64⌉, 2)<br>Used when layout_q=BNSD, for the Prefill use case. It is recommended to pass in when G*Q_S > 80.</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, Q_S, Q_N, ⌈D/64⌉, 2)<br>Used when layout_q=BSND, for the Prefill use case. It is recommended to pass in when G*Q_S > 80.</td>
        </tr>
        <tr>
            <td>BN2SGD</td>
            <td>(B, KV_N, Q_S, G, ⌈D/64⌉, 2)<br>Used when layout_q=BSND, for the Decode use case. It is recommended to pass in when G*Q_S <= 80.</td>
        </tr>
        <tr>
            <td>6</td>
            <td>q_descale</td>
            <td>NT</td>
            <td>(Q_N, Q_T)<br>per-token-head quantization, layout_q is NTD.</td>
        </tr>
        <tr>
            <td rowspan="2">10</td>
            <td rowspan="2">q_descale</td>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, ⌈D/64⌉)<br>Used when layout_q=BNSD, for the Prefill use case.</td>
        </tr>
        <tr>
            <td>N2TGD</td>
            <td>(KV_N, Q_T, G, ⌈D/64⌉)<br>Used when layout_q=TND, for the Decode use case. G = Q_N / KV_N</td>
        </tr>
    </tbody>
</table>

k_descale/v_descale shape matching relationship table:

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 120px">
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 293px">
    </colgroup>
    <thead>
        <tr>
            <th>quant_mode</th>
            <th>Parameter</th>
            <th>layout_kv</th>
            <th>shape</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td rowspan="2">0</td>
            <td>k_descale</td>
            <td>-</td>
            <td>(1,)<br>per-tensor quantization, 1D</td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>-</td>
            <td>(1,)<br>per-tensor quantization, 1D</td>
        </tr>
        <tr>
            <td rowspan="12">1</td>
            <td rowspan="6">k_descale</td>
            <td>TND</td>
            <td>(KV_T, KV_N, ⌈D/64⌉, 2)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, KV_N, KV_S, ⌈D/64⌉, 2)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, KV_S, KV_N, ⌈D/64⌉, 2)</td>
        </tr>
        <tr>
            <td>PA_BBND</td>
            <td>(Bn, Bs, KV_N, ⌈D/64⌉, 2)</td>
        </tr>
        <tr>
            <td>PA_BNBD</td>
            <td>(Bn, KV_N, Bs, ⌈D/64⌉, 2)</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn, KV_N, Bs/16, ⌈D/64⌉, 16, 2)</td>
        </tr>
        <tr>
            <td rowspan="6">v_descale</td>
            <td>TND</td>
            <td>(KV_T/64, KV_N, D_v, 2)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, KV_N, KV_S/64, D_v, 2)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, KV_S/64, KV_N, D_v, 2)</td>
        </tr>
        <tr>
            <td>PA_BBND</td>
            <td>(Bn, Bs/64, KV_N, D_v, 2)</td>
        </tr>
        <tr>
            <td>PA_BNBD</td>
            <td>(Bn, KV_N, Bs/64, D_v, 2)</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn, KV_N, D_v/16, Bs/64, 16, 2)</td>
        </tr>
        <tr>
            <td rowspan="2">6</td>
            <td>k_descale</td>
            <td>PA_BNBD</td>
            <td>(Bn, KV_N, Bs)<br>per-token-head quantization, forced to PA_BNBD.</td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>-</td>
            <td>(KV_N,)<br>per-head quantization, 1D</td>
        </tr>
        <tr>
            <td rowspan="4">10</td>
            <td rowspan="2">k_descale</td>
            <td>BNSD</td>
            <td>(B, KV_N, KV_S, ⌈D/64⌉)<br>Prefill use case.</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn, KV_N, Bs/16, ⌈D/64⌉, 16)<br>Decode use case. The last dimension 16 is the number of tokens: the D axis is the quantization axis, one 4B scale for each (token, D group). Data is moved in units of 2B, and 16 tokens × 2B form the minimum 32B fractal.</td>
        </tr>
        <tr>
            <td rowspan="2">v_descale</td>
            <td>BNSD</td>
            <td>(B, KV_N, D, ⌈KV_S/64⌉)<br>Prefill use case. V is grouped along the S axis in units of 64 tokens, with one scale for each D.</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn, KV_N, D/16, Bs/64, 16)<br>Decode use case. The last dimension 16 is the number of D-axis elements: the split logic is the same as that of k_descale PA_NZ. S2 is the quantization axis (in groups of 64 tokens). V is grouped along S2 in units of 64 tokens with one 4B scale for each D. Data is moved in units of 2B, and 16 D elements × 2B form the minimum 32B fractal.</td>
        </tr>
    </tbody>
</table>

> [!NOTE]
>
> In the MxFP8 use case, for v_descale in TND (non-Paged Attention) use cases, the first dimension KV_T/64 in the shape is not a simple integer division but the cumulative sum of the actual KV sequence lengths of all batches, each rounded up to a multiple of 64, that is, `Σ ceil((cu_seqlens_kv[b+1] - cu_seqlens_kv[b]) / 64)`, where cu_seqlens_kv is the cumulative sequence length. Therefore, the KV sequence lengths of batches do not need to be strictly aligned to 64.

q/k/v/attn_out shape matching relationship table:<a name="qkv_attn_out_shape-matching-relationship-table"></a>

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 120px">
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 293px">
    </colgroup>
    <thead>
        <tr>
            <th>quant_mode</th>
            <th>Parameter</th>
            <th>layout_kv</th>
            <th>shape</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td rowspan="9">0</td>
            <td rowspan="3">q</td>
            <td>TND</td>
            <td>(Q_T, Q_N, D)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, Q_S, Q_N, D)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, D)</td>
        </tr>
        <tr>
            <td rowspan="3">k/v</td>
            <td>TND</td>
            <td>(KV_T, KV_N, D)/(KV_T, KV_N, D_v)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, KV_S, KV_N, D)/(B, KV_S, KV_N, D_v)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, KV_N, KV_S, D)/(B, KV_N, KV_S, D_v)</td>
        </tr>
        <tr>
            <td rowspan="3">attn_out</td>
            <td>TND</td>
            <td>(Q_T, Q_N, D_v)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, Q_S, Q_N, D_v)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, D_v)</td>
        </tr>
        <tr>
            <td rowspan="12">1</td>
            <td rowspan="3">q</td>
            <td>TND</td>
            <td>(Q_T, Q_N, D)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, D)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, Q_S, Q_N, D)</td>
        </tr>
        <tr>
            <td rowspan="6">k/v</td>
            <td>TND</td>
            <td>(KV_T, KV_N, D)/(KV_T, KV_N, D_v)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, KV_N, KV_S, D)/(B, KV_N, KV_S, D_v)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, KV_S, KV_N, D)/(B, KV_S, KV_N, D_v)</td>
        </tr>
        <tr>
            <td>PA_BBND</td>
            <td>(Bn, Bs, KV_N, D)/(Bn, Bs, KV_N, D_v)</td>
        </tr>
        <tr>
            <td>PA_BNBD</td>
            <td>(Bn, KV_N, Bs, D)/(Bn, KV_N, Bs, D_v)</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn, KV_N, D/32, Bs, 32)/(Bn, KV_N, D_v/32, Bs, 32)</td>
        </tr>
        <tr>
            <td rowspan="3">attn_out</td>
            <td>TND</td>
            <td>(Q_T, Q_N, D_v)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, D_v)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, Q_S, Q_N, D_v)</td>
        </tr>
        <tr>
            <td rowspan="3">6</td>
            <td>q</td>
            <td>NTD</td>
            <td>(Q_N, Q_T, D)</td>
        </tr>
        <tr>
            <td>k/v</td>
            <td>PA_BNBD</td>
            <td>(Bn, KV_N, Bs, D)/(Bn, KV_N, Bs, D_v)</td>
        </tr>
        <tr>
            <td>attn_out</td>
            <td>TND</td>
            <td>(Q_T, Q_N, D_v)</td>
        </tr>
        <tr>
            <td rowspan="6">10</td>
            <td rowspan="2">q</td>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, D)<br>Prefill use case.</td>
        </tr>
        <tr>
            <td>TND</td>
            <td>(Q_T, Q_N, D)<br>Decode use case.</td>
        </tr>
        <tr>
            <td rowspan="2">k/v</td>
            <td>BNSD</td>
            <td>(B, KV_N, KV_S, D)<br>Prefill use case.</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn, KV_N, D/64, Bs, 64)<br>Decode use case. The inner dimension 64 is the number of hifloat4 elements in a 32B fractal.</td>
        </tr>
        <tr>
            <td rowspan="2">attn_out</td>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, D)<br>Prefill use case.</td>
        </tr>
        <tr>
            <td>TND</td>
            <td>(Q_T, Q_N, D)<br>Decode use case.</td>
        </tr>
    </tbody>
</table>

<!-- end id47 -->

<!-- npu="960,950" id48 -->
#### Mask parameter group

Use the same `mask_mode`, `win_left`, and `win_right` for `quant_flash_attn_metadata` and `quant_flash_attn`. Regenerate `metadata` whenever any of these values changes. Only `quant_flash_attn` takes `attn_mask`.

When the selected mode requires `attn_mask`, use a `(2048, 2048)` INT8 mask template. Entries strictly above the main diagonal are 1. All other entries are 0.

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
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>mask_mode</td>
            <td>                <ul>
                    <li>data_type supports int32.</li>
                    <li>Supported values are 0, 3 and 4, subject to the product and quantization mode.</li>
                </ul>
            </td>
            <td>                Optional attribute, default value is 0.
            </td>
            <td rowspan="3">                <ul>
                    <li>Does not support passing attn_mask when mask_mode is 0.</li>
                    <li>Modes 3 and 4 require attn_mask.</li>
                    <li>Modes 0 and 3 require win_left and win_right to be -1.</li>
                </ul>
            </td>
            <td rowspan="3">For <code>mask_mode=4</code>, set <code>quant_mode=1</code> (MXFP8). See <a href="#mxfp8-specification-differences">MXFP8 Specification Differences</a> for availability.</td>
        </tr>
        <tr>
            <td>attn_mask</td>
            <td>                <ul>
                    <li>tensor_type only supports int8</li>
                    <li>tensor_shape is (2048, 2048)</li>
                </ul>
            </td>
            <td>                Optional input.
            </td>
        </tr>
        <tr>
            <td>win_left<br>win_right</td>
            <td>                <ul>
                    <li>data_type supports int32</li>
                    <li>Each distance must be in [-1, INT32_MAX].</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>Optional. The default -1 leaves that side unbounded.</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

<!-- end id48 -->

<!-- npu="950" id45 -->
**Sliding window (`mask_mode=4`)**

<term>Ascend 950PR&950DT products</term>: Only MXFP8 (`quant_mode=1`) supports sliding windows. Modes 3 and 4 use the same mask template.

For each batch, `Lq` and `Lkv` are the effective lengths of Q and KV, excluding padding. With zero-based indices, query row `i` aligns with KV position `c = i + Lkv - Lq`. A key at index `j` in the range `0 <= j < Lkv` is visible to that row only when both conditions hold.

- Left boundary: `win_left == -1` or `j >= c - win_left`.
- Right boundary: `win_right == -1` or `j <= c + win_right`.

Both endpoints are inclusive. A distance of `0` places that boundary at `c`. Setting `(win_left, win_right)` to `(-1, 0)` gives a bottom-right aligned causal mask. With `(-1, -1)`, all valid keys are visible. If the window contains no valid keys, the attention output for that row is zero.
<!-- end id45 -->

<!-- npu="960,950" id46 -->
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
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>seqused_q</td>
            <td rowspan="2">                <ul>
                    <li>tensor_type supports int32.</li>
                    <li>tensor_shape is (B,).</li>
                    <li>Value only supports non-negative integers.</li>
                    <li>Values in seqused_q must be less than or equal to Q_S.</li>
                    <li>Values in seqused_kv must be less than or equal to KV_S.</li>
                </ul>
            </td>
            <td rowspan="6">Optional parameter</td>
            <td rowspan="6">None</td>
            <td>                <ul>
                    <li>When layout_q is neither TND nor NTD, at least one of seqused_q and max_seqlen_q must be passed.</li>
                    <li>When layout_q is neither TND nor NTD and seqused_q is not passed, max_seqlen_q must equal the S dimension of the q tensor shape.</li>
                    <li>When layout_q is TND/NTD or layout_kv is TND, passing batch_size is not supported.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>seqused_kv</td>
            <td>                <ul>
                    <li>When layout_kv is the PA use case, it must be passed.</li>
                    <li>When layout_kv is neither TND nor the PA use case, at least one of seqused_kv and max_seqlen_kv must be passed.</li>
                    <li>When layout_kv is neither TND nor the PA use case and seqused_kv is not passed, max_seqlen_kv must equal the S dimension of the k tensor shape.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cu_seqlens_q</td>
            <td>                <ul>
                    <li>tensor_type supports int32.</li>
                    <li>tensor_shape is (B+1,).</li>
                    <li>Values only support non-negative integers.</li>
                    <li>Values must be arranged in non-decreasing order (greater than or equal to the previous value), with the first element being 0 and the last element equal to Q_T.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>When layout_q is TND or NTD, it must be passed (in this case, both seqused_q and max_seqlen_q are optional).</li>
                    <li>When layout_q is neither TND nor NTD, passing it is not supported.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cu_seqlens_kv</td>
            <td>                <ul>
                    <li>tensor_type supports int32.</li>
                    <li>tensor_shape is (B+1,).</li>
                    <li>Values only support non-negative integers.</li>
                    <li>Values must be arranged in non-decreasing order (greater than or equal to the previous value), with the first element being 0 and the last element equal to KV_T.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>When layout_kv is TND, it must be passed (in this case, both seqused_kv and max_seqlen_kv are optional).</li>
                    <li>When layout_kv is not TND, passing it is not supported.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>max_seqlen_q</td>
            <td>                <ul>
                    <li>data_type supports int32.</li>
                    <li>The default value is -1.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>When layout_q is neither TND nor NTD, at least one of seqused_q and max_seqlen_q must be passed.</li>
                    <li>When layout_q is neither TND nor NTD and seqused_q is not passed, max_seqlen_q must equal the S dimension of the q tensor shape.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>max_seqlen_kv</td>
            <td>                <ul>
                    <li>data_type supports int32.</li>
                    <li>The default value is -1.</li>
                </ul>
            </td>
            <td>                <ul>
                    <li>When layout_kv is not TND and the use case is not PA, at least one of seqused_kv and max_seqlen_kv must be passed.</li>
                    <li>When layout_kv is not TND and the use case is not PA and seqused_kv is not passed, max_seqlen_kv must equal the S dimension of the k tensor shape.</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

> [!NOTE]
>
> The operator does not check whether the maximum values in `seqused_q`/`seqused_kv` are consistent with `max_seqlen_q`/`max_seqlen_kv`. If both are passed, ensure that `max(seqused_q) <= max_seqlen_q` and `max(seqused_kv) <= max_seqlen_kv`.
>
> The operator does not check the correspondence between `seqused_q`/`seqused_kv` and `cu_seqlens_q`/`cu_seqlens_kv`. When `layout_q` is `TND`/`NTD`, if `seqused_q` and `cu_seqlens_q` are passed at the same time, ensure that the `seqused_q` of each batch does not exceed the length of its corresponding interval in `cu_seqlens_q`, i.e., `seqused_q[i] <= cu_seqlens_q[i + 1] - cu_seqlens_q[i]`. When `layout_kv` is `TND`, if `seqused_kv` and `cu_seqlens_kv` are passed at the same time, similarly ensure that `seqused_kv[i] <= cu_seqlens_kv[i + 1] - cu_seqlens_kv[i]`.
>
> The default value rules for `seqused_q` are as follows:
>
> 1. When `layout_q` is `TND`/`NTD`, if `seqused_q` is not passed, the difference between adjacent elements of `cu_seqlens_q` is equivalent to the `seqused_q` of each batch, i.e., `seqused_q[i] = cu_seqlens_q[i + 1] - cu_seqlens_q[i]`. Ensure that `max(seqused_q) <= max_seqlen_q`.
> 2. When `layout_q` is neither `TND` nor `NTD`, if `seqused_q` is not passed, the physical sequence length `Q_S` of q is used as the `seqused_q` of each batch, i.e., `seqused_q[i] = Q_S`. Ensure that `max(seqused_q) <= max_seqlen_q`.
>
> The default value rules for `seqused_kv` are as follows:
>
> 1. When `layout_kv` is `TND`, if `seqused_kv` is not passed, the difference between adjacent elements of `cu_seqlens_kv` is equivalent to the `seqused_kv` of each batch, i.e., `seqused_kv[i] = cu_seqlens_kv[i + 1] - cu_seqlens_kv[i]`. Ensure that `max(seqused_kv) <= max_seqlen_kv`.
> 2. When `layout_kv` is neither `TND` nor the PA use case, if `seqused_kv` is not passed, the physical sequence length `KV_S` of k/v is used as the `seqused_kv` of each batch, i.e., `seqused_kv[i] = KV_S`. Ensure that `max(seqused_kv) <= max_seqlen_kv`.
> 3. In the PA use case, `seqused_kv` must be passed (see <a href="#paged-attention-parameter-group">Paged Attention Parameter Group</a>), and there is no default value. Ensure that `max(seqused_kv) <= max_seqlen_kv`.

<!-- end id46 -->

<!-- npu="960,950" id49 -->
#### Paged Attention parameter group <a name="paged-attention-parameter-group"></a>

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
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>block_table</td>
            <td>                <ul>
                    <li>tensor_type supports only int32.</li>
                    <li>tensor_shape is (B, Bn).</li>
                    <li>Values only support non-negative integers.</li>
                </ul>
            </td>
            <td>Optional parameter</td>
            <td>None</td>
            <td>                <ul>
                    <li>If layout_kv is PA, seqused_kv must be passed.</li>
                    <li>If layout_kv is PA, block_table must not be empty.</li>
                    <li>In the Paged Attention use case, k/v/k_descale/v_descale support non-contiguous tensors. The supported non-contiguous axes depend on layout_kv: when layout_kv is PA_BNBD/PA_NZ, axis 0 or axes 0 and 1 can be non-contiguous; when layout_kv is PA_BBND, only axis 0 can be non-contiguous. For product- and mode-specific exceptions, see <a href="#constraints">Constraints</a>.</li>
                    <li>Block size is supported only in the MxFP8 and HiF4 decode use cases. The value can be 64, 128, 256, 512, or 1024.</li>
                    <li>FP8 (quant_mode=6) enforces the PA use case. block_table is required, and Bs is fixed to 128.</li>
                    <li>HiF4 decode (quant_mode=10) enforces the PA use case (layout_kv is PA_NZ), and block_table is required. k, v, k_descale, and v_descale must be contiguous. k_descale requires Bs to be an integer multiple of 16, and v_descale requires Bs to be an integer multiple of 64.</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

<!-- end id49 -->

<!-- npu="960,950" id32 -->
#### V high-precision tail block parameter group

The table lists head dimensions across products. For the combinations supported on each product, see [MXFP8 Specification Differences](#mxfp8-specification-differences).

The high-precision tail block is supported only in the Paged Attention use case with `quant_mode=1`. `layout_kv` supports `PA_BNBD`, `PA_BBND`, and `PA_NZ`, and can be used for both decode and prefill. `layout_q` and `layout_out` support `TND`, `BNSD`, or `BSND` as in the MxFP8 use case (`layout_out` must be the same as `layout_q`); other parameters continue to follow the constraints of the main API.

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
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>v_tail</td>
            <td>
                <ul>
                    <li>tensor_type supports only bfloat16.</li>
                    <li>The tensor_shape is described in the layout matching table below.</li>
                    <li>PA_BNBD/PA_NZ support a non-contiguous axis 0 or axes 0 and 1; PA_BBND supports only a non-contiguous axis 0. The stride of each dimension must be greater than 0. A non-contiguous Tensor requires opbase support for TensorV2.</li>
                </ul>
            </td>
            <td rowspan="3">
                <ul>
                    <li>When enabled, <code>v_tail</code>, <code>block_table_tail</code>, and <code>seqused_v_tail</code> must be provided as a group. When disabled, pass <code>None</code> for all three parameters.</li>
                </ul>
            </td>
            <td rowspan="3">
                <ul>
                    <li><code>seqused_kv</code>, the KV length used by metadata generation, and the causal mask or sliding window position all use the total length <code>L</code> that includes the tail block, and must not be changed to a length that excludes the tail block. The metadata API has not added tail block parameters.</li>
                    <li>Q, K, and their descale still use the original quantization path; the K cache must cover all valid tokens. The main part of V is read from the original quantized cache. The V of the last <code>T</code> tokens is read from <code>v_tail</code> and is not dequantized with <code>v_descale</code>. <code>v</code> and <code>v_descale</code> remain required inputs and retain the shape requirements of the main cache.</li>
                    <li><code>v_tail</code> uses an independent physical block pool and <code>block_table_tail</code>. The tail block of each batch is stored from its tail-block logical position 0. Do not use the absolute position of the tail block in the entire KV sequence as the offset within the tail block pool; the main <code>block_table</code> is still used for the original KV cache.</li>
                    <li>The three tensors should be on the same NPU device as Q/K/V.</li>
                </ul>
            </td>
            <td rowspan="3">
                <ul>
                    <li>Only the Paged Attention use case with quant_mode=1 is supported.</li>
                    <li>The Q/K head dimensions must each belong to <code>{64, 72, 128, 192, 256, 512}</code>, and the V head dimension must belong to <code>{64, 72, 128, 256, 512}</code>, satisfying the dimension matching constraints of the main API. <code>PA_NZ</code> additionally requires that D be divisible by 16, so D=72 is not supported.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>block_table_tail</td>
            <td>
                <ul>
                    <li>tensor_type supports only int32.</li>
                    <li>The tensor_shape is (B, Bt), where Bt &gt;= ceil(64 / Bs).</li>
                    <li>Valid block IDs satisfy 0 &lt;= block_id &lt; Bn_tail.</li>
                    <li>Must be a contiguous Tensor.</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>seqused_v_tail</td>
            <td>
                <ul>
                    <li>tensor_type supports only int32.</li>
                    <li>The tensor_shape is (B,).</li>
                    <li>The value of each batch equals seqused_kv[b] % 64, in the range [0, 64).</li>
                    <li>Must be a contiguous Tensor.</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

Let the total KV length of the b-th batch be `L = seqused_kv[b]`. The tail block length must be `T = seqused_v_tail[b] = L % 64`, satisfying `0 <= T < 64`. The main `block_table`, `v`, and `v_descale` are still prepared for the main KV cache covering the full length `L` (K needs to use the tokens of the tail segment). The V of the first `L - T` tokens follows the quantized path of the main cache and is dequantized by `v_descale`; the V of the last `T` tokens is provided by `v_tail` in BF16 without using `v_descale`, and the V of the tail segment of the main cache does not participate in computation. For example, when `L=1555`, `L - T` is 1536 and the tail block is 19; when `L` is a multiple of 64, the tail block length is 0. A high-precision window of arbitrary length or arbitrary position is not currently supported.

The block size `Bs`, KV head count `KV_N`, and head dimension `D` of `v_tail` are the same as those of the main V cache. Let the number of physical blocks in the tail block pool be `Bn_tail`. Its shape is as follows: the NZ inner dimension of BF16 is 16, and the D/32, 32 layout of the quantized V cannot be used directly.

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 232px">
        <col style="width: 293px">
    </colgroup>
    <thead>
        <tr>
            <th>layout_kv</th>
            <th>v_tail shape</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>PA_BNBD</td>
            <td>(Bn_tail, KV_N, Bs, D_v)</td>
        </tr>
        <tr>
            <td>PA_BBND</td>
            <td>(Bn_tail, Bs, KV_N, D_v)</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn_tail, KV_N, D_v/16, Bs, 16)</td>
        </tr>
    </tbody>
</table>

The tail block pool must be able to contain at least one 64-token window and provide actual storage for all referenced tail blocks; data of different batches should not accidentally share the same physical block. Currently `Bs >= 64` is supported, and one tail block table column per batch is sufficient.

> [!NOTE]
>
> The values in the tail length and the block table must be guaranteed to be valid by the caller; the Host-side shape/dtype checks cannot be relied on to validate all device-side values.

<!-- end id32 -->

<!-- npu="950" id33 -->
#### Sinks parameter group

<term>Ascend 950PR&950DT products</term>: `sinks` is supported only in MXFP8, GQA FP8, and HIF8 modes.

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
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>sinks</td>
            <td>                <ul>
                    <li>dtype: only float32</li>
                    <li>format: only ND</li>
                    <li>shape: 1D only, and the length must be Q_N</li>
                </ul>
            </td>
            <td>Optional parameter</td>
            <td>None</td>
            <td>
                <ul>
                    <li>If <code>sinks</code> is provided, <code>quant_mode</code> must be 0, 1, or 6.</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

#### Dropout parameter group

<term>Ascend 950PR&950DT products</term>: Only the HIF8 (`quant_mode=0`) forward pass with non-paged KV supports dropout. In all other cases, keep `dropout_p` at `0` and omit `seed` and `offset`.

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
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>dropout_p</td>
            <td>
                <ul>
                    <li>Must be finite and satisfy 0 &lt;= dropout_p &lt; 1</li>
                    <li>The default value 0 disables dropout</li>
                </ul>
            </td>
            <td>Optional parameter</td>
            <td>None</td>
            <td rowspan="3">Only HIF8 (<code>quant_mode=0</code>) is supported. Paged KV (PA_BBND, PA_BNBD, PA_NZ) is unsupported.</td>
        </tr>
        <tr>
            <td>seed</td>
            <td>
                <ul>
                    <li>dtype: only uint64</li>
                    <li>format: only ND</li>
                    <li>shape: 1D only, and the length must be 1</li>
                </ul>
            </td>
            <td>Optional parameter; it must not be passed when dropout_p is 0</td>
            <td>None</td>
        </tr>
        <tr>
            <td>offset</td>
            <td>
                <ul>
                    <li>dtype: only uint64</li>
                    <li>format: only ND</li>
                    <li>shape: 1D only, and the length must be 1</li>
                </ul>
            </td>
            <td>Optional parameter; it must not be passed when dropout_p is 0</td>
            <td>None</td>
        </tr>
    </tbody>
</table>

<!-- end id33 -->

<!-- npu="960,950,A3,910b" id24 -->
#### SoftmaxLSE Parameter Group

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
            <th>Single-Parameter Check</th>
            <th>Existence Check</th>
            <th>Consistency Check</th>
            <th>Feature Cross-Check</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>return_softmax_lse</td>
            <td>                <ul>
                    <li>data_type only supports BOOL.</li>
                    <li>The value only supports True and False. True indicates that softmax_lse is enabled, and False indicates that softmax_lse is disabled.</li>
                </ul>
            </td>
            <td>Optional attribute. The default value is False.</td>
            <td rowspan="2">                <ul>
                    <li>If return_softmax_lse is False, an empty Tensor is output.</li>
                    <li>If return_softmax_lse is True, softmax_lse must not be empty, and the output shape is described in the <a href="#layout-matching-relationship-table">layout matching relationship table</a>.</li>
                </ul>
            </td>
            <td>None</td>
        </tr>
        <tr>
            <td>softmax_lse</td>
            <td>                <ul>
                    <li>data_type only supports float32.</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
    </tbody>
</table>

<!-- end id24 -->

<!-- npu="960" id39 -->
- <term>Ascend 960DT products</term>: In the HiF4 (`quant_mode=10`) decode use case, `return_softmax_lse` is not supported.
<!-- end id39 -->

<!-- npu="A3,910b" id18 -->
### Atlas A2/A3 INT8 Constraints

**<term>Atlas A2 products</term> and <term>Atlas A3 products</term>**

| Parameter | Constraint |
| :--- | :--- |
| quant_mode | Only `12` or `QuantMode.A8C8_QK_INT8_PER_TOKEN_HEAD_V_INT8_PER_HEAD_P_INT8_PER_TENSOR_SOFTMAX_FP16` is supported. |
| q, k, v | All have the INT8 data type and reside on the same NPU. K and V have the same shape. |
| D, head_dim, head_dim_v | Q, K, and V share the same logical D in the range 1 to 256. Omit `head_dim_v` or set it equal to `head_dim`. |
| Q_N, KV_N | Both are positive integers. `Q_N` must be divisible by `KV_N`. |
| q_descale, k_descale, v_descale, p_scale | All are required FP32 tensors on the same NPU as Q. Descale values must be finite. `p_scale` must be finite and positive. |
| v_descale | Shape `(KV_N,)`, with one scale per KV head shared across batches. |
| p_scale | Shape `(1,)`. |
| softmax_scale | Must be finite and positive. |
| mask_mode | Only `0` (`NO_MASK`) and `3` (`CAUSAL`) are supported. Pass `None` for `attn_mask` in both cases. |
| metadata | Required: a contiguous INT32 ND task split data tensor on the same device, generated by `quant_flash_attn_metadata(..., quant_mode=12)`. Head counts, D, layouts, length bounds, mask/window, and device core configuration must match between generation and use. Regenerate metadata when actual effective lengths change. |
| sinks, attn_mask, v_tail, block_table_tail, seqused_v_tail | Pass `None` for all of these parameters. |
| is_grad_enabled | Only `False` is supported. |

**Layouts and shapes**

| layout_q | layout_kv | layout_out | q shape | k and v shape | q_descale shape | k_descale shape |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| BNSD | BNSD | BNSD | `(B, Q_N, Q_S, D)` | `(B, KV_N, KV_S, D)` | `(B, Q_N, Q_S)` | `(B, KV_N, KV_S)` |
| BSND | BSND | BSND | `(B, Q_S, Q_N, D)` | `(B, KV_S, KV_N, D)` | `(B, Q_S, Q_N)` | `(B, KV_S, KV_N)` |
| TND | TND | TND | `(Q_T, Q_N, D)` | `(KV_T, KV_N, D)` | `(Q_T, Q_N)` | `(KV_T, KV_N)` |
| TND | PA_BNBD | TND | `(Q_T, Q_N, D)` | `(Bn, KV_N, Bs, D)` | `(Q_N, Q_T)` | `(Bn, KV_N, Bs)` |
| TND | PA_BBND | TND | `(Q_T, Q_N, D)` | `(Bn, Bs, KV_N, D)` | `(Q_N, Q_T)` | `(Bn, KV_N, Bs)` |
| TND | PA_NZ | TND | `(Q_T, Q_N, D)` | `(Bn, KV_N, ⌈D/32⌉, Bs, 32)` | `(Q_N, Q_T)` | `(Bn, KV_N, Bs)` |

When `layout_kv` is BNSD/BSND/TND, BNSD and BSND may be mixed across Q, KV, and the output, with matching batch, head, and sequence axes. When using TND, Q, KV, and the output must all use TND. The output shape follows `layout_out`, with D equal to the logical D of Q.

**Parameter combinations**

| Parameter | layout_kv is BNSD, BSND, or TND | layout_kv is PA_BNBD, PA_BBND, or PA_NZ |
| :--- | :--- | :--- |
| layout_q_descale | Scales are read using the Q layout, so this parameter may be omitted. The shape of `q_descale` is the Q shape with the D axis removed. | Explicitly pass `"NT"`. |
| metadata shape | `(2, max_schedule_size)`: row 0 stores task split data; row 1 is reserved. | `(2, max_schedule_size)`, with at least 4096 elements per row; row 1 is reserved. |
| block_table | Pass `None`. | Required: a contiguous INT32 tensor of shape `(B, Bn)`. Indices must refer to valid KV blocks. |
| cu_seqlens_q | Required when `layout_q="TND"`; otherwise pass `None`. | Required. |
| cu_seqlens_kv | Required when `layout_kv="TND"`; otherwise pass `None`. | Pass `None`. |
| seqused_q | Optional, with values in `[0, physical Q length]`. If omitted, the full physical length is used. | Optional, with each value no greater than the corresponding segment length in `cu_seqlens_q`. |
| seqused_kv | Optional, with values in `[0, physical KV length]`. If omitted, the full physical length is used. | Required, with values no greater than the valid KV storage capacity described by `block_table`. |
| max_seqlen_q, max_seqlen_kv | Static block-selection hints. Positive values must cover effective lengths; the caller guarantees correctness. | Positive length bounds must cover the actual effective Q/KV lengths. The caller is responsible for correctness; the main call does not compare device-side `seqused` values. |
| batch_size, max_seqlen_q, max_seqlen_kv (metadata API) | For BNSD/BSND, pass a positive batch size and either `seqused` or positive `max_seqlen` per side; the attention Host reads physical S from input shapes. Omit `batch_size` for TND. | The batch size is inferred from `cu_seqlens_q`; omit `batch_size`. Positive `max_seqlen_q` and `max_seqlen_kv` bounds must cover the actual effective Q/KV lengths. |
| win_left, win_right | Use `-1` for an unbounded side, or a nonnegative window distance up to `INT32_MAX`. The visible range is the intersection of the window and the mask. | Pass `-1` for both. |
| Contiguity | Q, K, V, and the FP32 parameters listed above must be contiguous. | Q, `q_descale`, and `p_scale` must be contiguous. For K/V, PA_BBND supports a non-contiguous axis 0; PA_BNBD/PA_NZ support a non-contiguous axis 0 or axes 0 and 1. The innermost axis of `k_descale` must be contiguous; `v_descale` supports non-contiguous tensors. Tensor strides must be nonzero on every axis. |
| Other ranges | Q and KV must have the same batch size. | `0 < B <= 256`; block size `Bs` must be a positive integer. |

`cu_seqlens_q` and `cu_seqlens_kv` are contiguous INT32 tensors of shape `(B+1,)` on the same device. They start at 0, are nondecreasing, and end at the corresponding total token count. Adjacent differences in TND describe physical storage lengths. `seqused_q` and `seqused_kv` are contiguous INT32 tensors of shape `(B,)` on the same device and specify the prefixes used in computation.

When `layout_kv` is BNSD/BSND/TND, individual sequences may have an effective Q length of 0. Without `seqused`, each nonempty Q sequence requires a nonempty KV sequence. Unused Q rows yield zero output and `+inf` LSE; an effective KV length of 0 fills the corresponding Q output in the same way. `p_scale` must remain finite and positive before and after conversion to FP16.
<!-- end id18 -->

## Example

<!-- npu="960,950" id19 -->
### MXFP8 Examples

The following examples use `quant_mode=1` and `D=D_v=128` and omit `sinks`.

- quant_flash_attn_metadata + quant_flash_attn joint call example (TND, non-PA use case)

  ```python
  import torch
  import torch_npu
  import cann_ops_transformer

  torch_npu.npu.set_device(0)

  dtype = torch.float8_e4m3fn
  out_dtype = torch.bfloat16
  B = 2
  Q_S = 16
  KV_S = 16
  Q_N = 8
  KV_N = 2
  D = 128
  G = Q_N // KV_N

  # TND layout, where Q_T and KV_T are the cumulative sum of sequence lengths for each batch
  Q_T = B * Q_S
  KV_T = B * KV_S

  q = torch.randn(Q_T, Q_N, D, dtype=torch.bfloat16, device="npu").to(dtype)
  k = torch.randn(KV_T, KV_N, D, dtype=torch.bfloat16, device="npu").to(dtype)
  v = torch.randn(KV_T, KV_N, D, dtype=torch.bfloat16, device="npu").to(dtype)

  # descale (4D, prefill use case)
  q_descale = torch.full((Q_T, Q_N, D // 64, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()
  k_descale = torch.full((KV_T, KV_N, D // 64, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()
  # The first dimension of v_descale is the sum of sequence lengths of each batch rounded up to a multiple of 64
  v_descale = torch.full((B * ((KV_S + 63) // 64), KV_N, D, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()

  # Cumulative sequence length (with leading 0)
  cu_seqlens_q = torch.tensor([0, Q_S, Q_S * 2], dtype=torch.int32, device="npu")
  cu_seqlens_kv = torch.tensor([0, KV_S, KV_S * 2], dtype=torch.int32, device="npu")

  metadata = cann_ops_transformer.ops.quant_flash_attn_metadata(
      Q_N,
      KV_N,
      D,
      quant_mode=1,
      cu_seqlens_q=cu_seqlens_q,
      cu_seqlens_kv=cu_seqlens_kv,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      mask_mode=0,
      win_left=-1,
      win_right=-1,
      layout_q="TND",
      layout_q_descale="TND",
      layout_kv="TND",
      layout_out="TND",
      is_grad_enabled=False,
  )

  attn_out, softmax_lse = cann_ops_transformer.ops.quant_flash_attn(
      q, k, v,
      q_descale, k_descale, v_descale,
      quant_mode=1,
      cu_seqlens_q=cu_seqlens_q,
      cu_seqlens_kv=cu_seqlens_kv,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      metadata=metadata,
      softmax_scale=1.0 / (D ** 0.5),
      mask_mode=0,
      win_left=-1,
      win_right=-1,
      layout_q="TND",
      layout_q_descale="TND",
      layout_kv="TND",
      layout_out="TND",
      return_softmax_lse=False,
  )
  torch_npu.npu.synchronize()
  assert attn_out.shape == (Q_T, Q_N, D)
  assert attn_out.dtype == out_dtype
  assert torch.isfinite(attn_out.float()).all().item()
  ```

- Example of calling quant_flash_attn_metadata and quant_flash_attn together (TND + PA use case, causal mask)

  ```python
  import torch
  import torch_npu
  import cann_ops_transformer

  torch_npu.npu.set_device(0)

  dtype = torch.float8_e4m3fn
  out_dtype = torch.bfloat16
  B = 2
  Q_S = 16
  KV_S = 16
  Q_N = 8
  KV_N = 2
  D = 128
  G = Q_N // KV_N
  pa_block_size = 512

  # In the PA use case, the KV cache layout is BnNBsD.
  num_blocks_per_seq = (KV_S + pa_block_size - 1) // pa_block_size
  total_blocks = num_blocks_per_seq * B

  q = torch.randn(B * Q_S, Q_N, D, dtype=torch.bfloat16, device="npu").to(dtype)
  k = torch.randn(total_blocks, KV_N, pa_block_size, D, dtype=torch.bfloat16, device="npu").to(dtype)
  v = torch.randn(total_blocks, KV_N, pa_block_size, D, dtype=torch.bfloat16, device="npu").to(dtype)

  # descale (PA-BnNBsD)
  q_descale = torch.full((B * Q_S, Q_N, D // 64, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()
  k_descale = torch.full((total_blocks, KV_N, pa_block_size, D // 64, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()
  v_descale = torch.full((total_blocks, KV_N, pa_block_size // 64, D, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()

  # block_table
  block_table = torch.arange(total_blocks, dtype=torch.int32, device="npu").reshape(B, num_blocks_per_seq)

  # Cumulative sequence lengths (with a leading 0)
  cu_seqlens_q = torch.tensor([0, Q_S, Q_S * 2], dtype=torch.int32, device="npu")

  # In the PA use case, seqused_kv is required.
  seqused_kv = torch.tensor([KV_S, KV_S], dtype=torch.int32, device="npu")

  # attn_mask (causal, 2048*2048)
  attn_mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1).npu()

  metadata = cann_ops_transformer.ops.quant_flash_attn_metadata(
      Q_N,
      KV_N,
      D,
      quant_mode=1,
      cu_seqlens_q=cu_seqlens_q,
      seqused_kv=seqused_kv,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      mask_mode=3,
      win_left=-1,
      win_right=-1,
      layout_q="TND",
      layout_q_descale="TND",
      layout_kv="PA_BNBD",
      layout_out="TND",
      is_grad_enabled=False,
  )

  attn_out, softmax_lse = cann_ops_transformer.ops.quant_flash_attn(
      q, k, v,
      q_descale, k_descale, v_descale,
      quant_mode=1,
      block_table=block_table,
      cu_seqlens_q=cu_seqlens_q,
      seqused_kv=seqused_kv,
      attn_mask=attn_mask,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      metadata=metadata,
      softmax_scale=1.0 / (D ** 0.5),
      mask_mode=3,
      win_left=-1,
      win_right=-1,
      layout_q="TND",
      layout_q_descale="TND",
      layout_kv="PA_BNBD",
      layout_out="TND",
      return_softmax_lse=False,
  )
  torch_npu.npu.synchronize()
  assert attn_out.shape == (B * Q_S, Q_N, D)
  assert attn_out.dtype == out_dtype
  assert torch.isfinite(attn_out.float()).all().item()
  ```

- MxFP8 high-precision V tail block call example (continuing from the `PA_BNBD` example above)

  Keep the Q/K/V, descale, main block table, total KV length, and metadata from the previous example. One BF16 tail block is allocated per batch, and the example uses random high-precision V data. In business calls, fill in the original BF16 V values of the last `tail_len` tokens accordingly.

  ```python
  tail_len = KV_S % 64
  v_tail = torch.zeros(
      B, KV_N, pa_block_size, D, dtype=torch.bfloat16, device="npu"
  )
  v_tail[:, :, :tail_len, :] = torch.randn(
      B, KV_N, tail_len, D, dtype=torch.bfloat16, device="npu"
  )
  block_table_tail = torch.arange(B, dtype=torch.int32, device="npu").reshape(B, 1)
  seqused_v_tail = torch.full((B,), tail_len, dtype=torch.int32, device="npu")

  attn_out, softmax_lse = cann_ops_transformer.ops.quant_flash_attn(
      q, k, v, q_descale, k_descale, v_descale,
      quant_mode=1,
      block_table=block_table,
      cu_seqlens_q=cu_seqlens_q,
      seqused_kv=seqused_kv,
      attn_mask=attn_mask,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      metadata=metadata,
      v_tail=v_tail,
      block_table_tail=block_table_tail,
      seqused_v_tail=seqused_v_tail,
      softmax_scale=1.0 / (D ** 0.5),
      mask_mode=3,
      layout_q="TND",
      layout_q_descale="TND",
      layout_kv="PA_BNBD",
      layout_out="TND",
      return_softmax_lse=False,
  )
  torch_npu.npu.synchronize()
  assert attn_out.shape == (B * Q_S, Q_N, D)
  assert attn_out.dtype == torch.bfloat16
  assert torch.isfinite(attn_out.float()).all().item()
  ```

- MxFP8 BSND layout call example (non-PA use case)

  ```python
  import torch
  import torch_npu
  import cann_ops_transformer

  torch_npu.npu.set_device(0)

  dtype = torch.float8_e4m3fn
  out_dtype = torch.bfloat16
  B = 2
  Q_S = 256
  KV_S = 128
  Q_N = 32
  KV_N = 8
  D = 128

  # BSND layout: q is (B, Q_S, Q_N, D), k/v is (B, KV_S, KV_N, D)
  q = torch.randn(B, Q_S, Q_N, D, dtype=dtype, device="npu")
  k = torch.randn(B, KV_S, KV_N, D, dtype=dtype, device="npu")
  v = torch.randn(B, KV_S, KV_N, D, dtype=dtype, device="npu")

  # descale (BSND)
  q_descale = torch.randn(B, Q_S, Q_N, D // 64, 2, dtype=torch.float8_e8m0, device="npu")
  k_descale = torch.randn(B, KV_S, KV_N, D // 64, 2, dtype=torch.float8_e8m0, device="npu")
  v_descale = torch.randn(B, KV_S // 64, KV_N, D, 2, dtype=torch.float8_e8m0, device="npu")

  # BSND layout does not support cu_seqlens, so seqused_q/seqused_kv must be passed.
  seqused_q = torch.full((B,), Q_S, dtype=torch.int32, device="npu")
  seqused_kv = torch.full((B,), KV_S, dtype=torch.int32, device="npu")

  metadata = cann_ops_transformer.ops.quant_flash_attn_metadata(
      Q_N,
      KV_N,
      D,
      quant_mode=1,
      seqused_q=seqused_q,
      seqused_kv=seqused_kv,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      mask_mode=0,
      win_left=-1,
      win_right=-1,
      layout_q="BSND",
      layout_q_descale="BSND",
      layout_kv="BSND",
      layout_out="BSND",
      is_grad_enabled=False,
  )

  attn_out, softmax_lse = cann_ops_transformer.ops.quant_flash_attn(
      q, k, v,
      q_descale, k_descale, v_descale,
      quant_mode=1,
      seqused_q=seqused_q,
      seqused_kv=seqused_kv,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      metadata=metadata,
      softmax_scale=1.0 / (D ** 0.5),
      mask_mode=0,
      win_left=-1,
      win_right=-1,
      layout_q="BSND",
      layout_q_descale="BSND",
      layout_kv="BSND",
      layout_out="BSND",
      return_softmax_lse=False,
  )
  torch_npu.npu.synchronize()
  assert attn_out.shape == (B, Q_S, Q_N, D)
  assert attn_out.dtype == out_dtype
  assert torch.isfinite(attn_out.float()).all().item()
  ```
<!-- end id19 -->

<!-- npu="950" id40 -->
### MXFP8 sliding window example

<term>Ascend 950PR&950DT products</term>: This example uses `quant_mode=1` and `mask_mode=4`.

For `Lq=3`, `Lkv=5` and `win_left=win_right=1`, the three query rows see keys `[1, 2, 3]`, `[2, 3, 4]` and `[3, 4]`. Q and K are zero, so the visible keys have equal weights. With `V[j] = j`, the expected outputs are `2.0`, `3.0` and `3.5`.

```python
import torch
import torch_npu
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

torch_npu.npu.set_device(0)
sq, skv, d = 3, 5, 128
q = torch.zeros(sq, 1, d).to(torch.float8_e4m3fn).npu()
k = torch.zeros(skv, 1, d).to(torch.float8_e4m3fn).npu()
v = torch.arange(skv, dtype=torch.float32).view(skv, 1, 1).repeat(1, 1, d).to(torch.float8_e4m3fn).npu()
q_descale = torch.ones(sq, 1, d // 64, 2).to(torch.float8_e8m0fnu).npu()
k_descale = torch.ones(skv, 1, d // 64, 2).to(torch.float8_e8m0fnu).npu()
v_descale = torch.ones((skv + 63) // 64, 1, d, 2).to(torch.float8_e8m0fnu).npu()
attn_mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1).npu()

params = dict(
    quant_mode=1, mask_mode=4, win_left=1, win_right=1,
    cu_seqlens_q=torch.tensor([0, sq], dtype=torch.int32, device="npu"),
    cu_seqlens_kv=torch.tensor([0, skv], dtype=torch.int32, device="npu"),
    max_seqlen_q=sq, max_seqlen_kv=skv,
    layout_q="TND", layout_q_descale="TND", layout_kv="TND", layout_out="TND",
)
metadata = quant_flash_attn_metadata(1, 1, d, **params)
out, _ = quant_flash_attn(
    q, k, v, q_descale, k_descale, v_descale,
    metadata=metadata, attn_mask=attn_mask, **params,
)
torch.testing.assert_close(out[:, 0, 0].float().cpu(), torch.tensor([2.0, 3.0, 3.5]))
```
<!-- end id40 -->

<!-- npu="A3,910b" id20 -->
### Atlas A2/A3 INT8 TND Example

```python
import torch
import torch_npu
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

torch.npu.set_device(0)
q_heads, kv_heads, head_dim = 4, 2, 64
length = 128
cu = torch.tensor([0, length], device="npu", dtype=torch.int32)
q = torch.randint(-127, 128, (length, q_heads, head_dim), device="npu", dtype=torch.int8)
k = torch.randint(-127, 128, (length, kv_heads, head_dim), device="npu", dtype=torch.int8)
v = torch.randint(-127, 128, (length, kv_heads, head_dim), device="npu", dtype=torch.int8)
q_descale = torch.full((length, q_heads), 0.01, device="npu", dtype=torch.float32)
k_descale = torch.full((length, kv_heads), 0.01, device="npu", dtype=torch.float32)
v_descale = torch.full((kv_heads,), 0.01, device="npu", dtype=torch.float32)
p_scale = torch.tensor([127.0], device="npu", dtype=torch.float32)
options = dict(
    quant_mode=quant_flash_attn.QuantMode.A8C8_QK_INT8_PER_TOKEN_HEAD_V_INT8_PER_HEAD_P_INT8_PER_TENSOR_SOFTMAX_FP16,
    mask_mode=3,
    layout_q="TND", layout_kv="TND", layout_out="TND", layout_q_descale="TND",
    cu_seqlens_q=cu, cu_seqlens_kv=cu,
    max_seqlen_q=length, max_seqlen_kv=length,
)
metadata = quant_flash_attn_metadata(q_heads, kv_heads, head_dim, **options)
attn_out, softmax_lse = quant_flash_attn(
    q, k, v, q_descale, k_descale, v_descale,
    p_scale=p_scale, metadata=metadata, softmax_scale=head_dim ** -0.5, **options,
)
```
<!-- end id20 -->

<!-- npu="A3,910b" id22 -->
### Atlas A2/A3 INT8 Paged KV Example

```python
import torch
import torch_npu
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

q_heads, kv_heads, head_dim, page_size = 8, 1, 128, 128
q = torch.randint(-127, 128, (1, q_heads, head_dim), device="npu", dtype=torch.int8)
k = torch.randint(-127, 128, (2, kv_heads, page_size, head_dim), device="npu", dtype=torch.int8)
v = torch.randint(-127, 128, (2, kv_heads, page_size, head_dim), device="npu", dtype=torch.int8)
q_descale = torch.full((q_heads, 1), 0.01, device="npu", dtype=torch.float32)  # NT
k_descale = torch.full((2, kv_heads, page_size), 0.01, device="npu", dtype=torch.float32)
v_descale = torch.full((kv_heads,), 0.01, device="npu", dtype=torch.float32)
p_scale = torch.tensor([127.0], device="npu", dtype=torch.float32)
block_table = torch.tensor([[0, 1]], device="npu", dtype=torch.int32)
cu_seqlens_q = torch.tensor([0, 1], device="npu", dtype=torch.int32)
seqused_kv = torch.tensor([2 * page_size], device="npu", dtype=torch.int32)

options = dict(
    quant_mode=12, mask_mode=0,
    cu_seqlens_q=cu_seqlens_q, seqused_kv=seqused_kv,
    max_seqlen_q=1, max_seqlen_kv=2 * page_size,
    layout_q="TND", layout_q_descale="NT", layout_kv="PA_BNBD", layout_out="TND",
)
metadata = quant_flash_attn_metadata(q_heads, kv_heads, head_dim, **options)
attn_out, softmax_lse = quant_flash_attn(
    q, k, v, q_descale, k_descale, v_descale,
    block_table=block_table, metadata=metadata,
    p_scale=p_scale, softmax_scale=head_dim ** -0.5,
    return_softmax_lse=True, **options,
)
```
<!-- end id22 -->
