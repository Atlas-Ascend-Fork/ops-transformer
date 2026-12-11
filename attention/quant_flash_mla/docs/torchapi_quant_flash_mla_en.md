# quant_flash_mla

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:09:24.959Z pushedAt=2026-11-25T07:56:01.914Z nl=2 -->

## Applicable Products

<!-- npu="960" id7 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id7 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not support
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Support (int8 full quantization scenario only, quant_mode=2)
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not support
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not support
<!-- end id6 -->

## Function

- **Description**:

  `quant_flash_mla` is a `cann_ops_transformer` extension API based on `torch_npu`. It calls the `QuantFlashMla` operator to perform MLA (Multi-head Latent Attention) attention computation in quantization scenarios, with training and inference normalization. This API supports both single-operator direct call and aclgraph call modes.

  This API targets the MLA full-quantization KV-cache (Paged Attention) scenario. The quantization forms are as follows:

  - **Q**: per-token-head dynamic quantization. The data type supports fp8_e4m3/hifloat8.
  - **K (KV cache)**: per-tensor static quantization. The data type supports fp8_e4m3/hifloat8.
  - **Q_rope / K_rope**: the data type supports fp8_e4m3/hifloat8.
  - **Output attn_out**: the data type is bfloat16.

  The quantization parameter `q_descale` of Q has the data type FP32, and its shape depends on `layout_q`. The quantization parameter `k_descale` of K uses per-tensor static quantization, with shape (1,) and data type FP32.

  <!-- npu="A3,910b" id8 -->
  <term>Atlas A2 products</term> and <term>Atlas A3 products</term> support only **INT8 full quantization**. The quantization form differs from <term>Ascend 960DT products</term> and <term>Ascend 950PR&950DT products</term>:

  - **Q**: per-token-head dynamic quantization, with data type int8 (nope dimension D=512).
  - **K (KV cache)/V**: per-tensor static quantization, with data type int8 (nope dimension D=512). K/V share the cache.
  - **Q_rope / K_rope**: rope and nope are passed in separately (`q_rope`/`k_rope` are mandatory), with data type bfloat16 and D=64.
  - **KV descale**: carried by `k_descale` (the K/V dequantization scale is unified), per-tensor static quantization, with shape (1,) and data type FP32.
  - **Output attn_out**: the data type is bfloat16.
  <!-- end id8 -->

  In the arch22 scenario, the `head_dim_qk` attribute means the nope dimension 512 (576 is no longer passed after rope separation).

  `quant_flash_mla_metadata` is the metadata generation API of `quant_flash_mla`. It generates metadata before the primary operator runs. The metadata records the task splitting results of AICore/AIVCore. The primary operator passes in this metadata to optimize scheduling. The typical call flow is as follows:

  1. Prepare the inputs `q`, `k_cache`, `q_descale`, `k_descale`, `block_table`, `cache_seqlens`, and so on.
  2. Call `quant_flash_mla_metadata` to generate `metadata`.
  3. Call `quant_flash_mla` and pass the `metadata` obtained in the previous step into the primary operator.

**Formula**:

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

> [!NOTE]
>
> The layout format of Q, K, and V data can be interpreted from multiple dimensions. B (Batch) indicates the batch size of input samples, S (Seq-Length) indicates the sequence length of input samples, H (Hidden-Size) indicates the size of the hidden layer, N (Head-Num) indicates the number of heads, and D (Head-Dim) indicates the minimum unit size of the hidden layer headdim, where D=H/N. Q_T indicates the cumulative sum of the sequence lengths of all query Batch input samples, and KV_T indicates the cumulative sum of the sequence lengths of all K and V Batch input samples. Q_S indicates the sequence length of the input q tensor, Q_N indicates the number of heads of the input q tensor, KV_S indicates the sequence length of the input k/v tensor, and KV_N indicates the number of heads of the input k/v tensor.
> [!NOTE]
 >
 > In MLA, K and V reuse the same data (KV reuse/KV sharing). Therefore, the input of the primary operator `quant_flash_mla` contains only `k_cache` and does not receive `v_cache` separately. The operator computes both Key and Value based on this shared KV cache, and no additional V is required (or supported). The corresponding quantization parameter only needs to provide `k_descale` of K (per-tensor static quantization, shape (1,)).
> This API supports only the Paged Attention (PA) KV-cache scenario, that is, `block_table` and `cache_seqlens` must be passed in.

## Prototype

Before calling the quant_flash_mla API, call the preceding API quant_flash_mla_metadata first to complete the load balancing computation of quant_flash_mla.

```python
cann_ops_transformer.quant_flash_mla_metadata(
    cache_seqlens,
    num_heads_q,
    num_heads_kv,
    quant_mode,
    *,
    cu_seqlens_q=None,
    seqused_q=None,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    head_dim_qk=576,
    head_dim_v=512,
    mask_mode=0,
    layout_q="BSND"
) -> Tensor
```

```python
cann_ops_transformer.quant_flash_mla(
    q,
    k_cache,
    q_descale,
    k_descale,
    block_table,
    cache_seqlens,
    quant_mode,
    *,
    cu_seqlens_q=None,
    seqused_q=None,
    attn_mask=None,
    metadata=None,
    head_dim_v=512,
    softmax_scale=None,
    mask_mode=0,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="PA_BNBD",
    layout_out="BSND",
    return_softmax_lse=False
) -> (Tensor, Tensor)
```

## Enumerations

The Python API supports passing the `IntEnum` enumeration or the corresponding int value for `quant_mode` and `mask_mode`. The enumerations are defined in `cann_ops_transformer.ops.quant_flash_mla`:

### quant_mode Enumeration

| Enumeration Name | Value | Meaning |
| :--- | :---: | :--- |
| `A8C8_Q_HIF8_PER_TOKEN_HEAD_KV_HIF8_PER_TENSOR` | 0 | A8C8 Q HIFLOAT8 per-token-head, KV HIFLOAT8 per-tensor |
| `A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR` | 1 | A8C8 Q FP8_E4M3 per-token-head, KV FP8_E4M3 per-tensor |
| `Q_INT8_PER_TOKEN_HEAD_KV_INT8_PER_TENSOR` | 2 | Q INT8 per-token-head, KV INT8 per-tensor, rope separation (Atlas A2 products only) |

> [!NOTE]
>
> `quant_mode=0` is the HIF8 scenario, and `quant_mode=1` is the FP8_E4M3 scenario. The corresponding data types of q/k_cache are hifloat8 and float8_e4m3fn respectively.
> `quant_mode=2` is the INT8 full quantization scenario (Atlas A2 products only). The data type of q/k_cache is int8, rope is passed in separately through `q_rope`/`k_rope` (bfloat16), and the dequantization scale of K/V is passed in uniformly through `k_descale` (FP32, shape (1,)).

### mask_mode Enumeration

| Enumeration Name | Value | Meaning |
| :--- | :---: | :--- |
| `NO_MASK` | 0 | Full computation mode (default value) |
| `CAUSAL` | 3 | Causal mode |

> [!NOTE]
>
> The enumeration is `IntEnum` and can be passed directly as an int to the underlying operator. The API supports only passing in the enumeration or the corresponding int value. Currently only mask_mode = 0/3 is supported, and other values are not supported.

## Baseline Information

Common fields in the documentation constraints are defined as follows:

|    Name    |                            Meaning                            |
| :---------: | :---------------------------------------------------------: |
|      B      |               Batch, indicates the batch size of input samples                |
|     Q_N     |       Number of heads of the input q tensor, corresponding to N in the q shape, that is, nheads_q        |
|    KV_N    |    Number of heads of the input k_cache tensor, corresponding to N in the k_cache shape, that is, nheads_kv    |
|     Q_S     |      Sequence length of the input q tensor, corresponding to S in the q shape.      |
|     D     |          Minimum unit size of the hidden layer headdim. head_dim_qk of q/k is 576, and head_dim_v of v is 512         |
|     Bs     |          Block size of the KV cache in the Paged Attention scenario, block_size          |
|     Bn     |          Number of blocks of the KV cache in the Paged Attention scenario, that is, num_blocks. In the shape of k_cache, Bn is the total number of blocks of the physical KV cache storage, Bn = Σ ⌈KV sequence length of each batch / Bs⌉. In the shape of block_table, Bn is the maximum number of blocks of a single batch, Bn = max ⌈KV sequence length of each batch / Bs⌉           |

## Parameters

### quant_flash_mla_metadata

| Parameter | Type | Required/Optional | Description | Data type | Data Format | Dimension | Non-contiguous Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| cache_seqlens | Tensor | Required | KV sequence length of each batch | int32 (int64 supported in int8 mode) | ND | (batch_size,) | × |
| num_heads_q | int | Required | Number of Query heads. | int32 | - | - | - |
| num_heads_kv | int | Required | Number of Key/Value heads. | int32 | - | - | - |
| quant_mode | int | Required | Quantization mode. Supports passing in an enumeration or the corresponding int value | int32 | - | - | - |
| cu_seqlens_q | Tensor | Optional | Cumulative sequence length of Q, used to handle variable-length sequences. The first element must be 0. | int32 (int64 supported in int8 mode) | ND | (batch_size+1,) | × |
| seqused_q | Tensor | Optional | Specifies the actual sequence length used in each batch to truncate redundant computation. | int32 (int64 supported in int8 mode) | ND | (batch_size,) | × |
| max_seqlen_q | int | Optional | Upper limit of the sequence length of query q. | int32 | - | - | - |
| max_seqlen_kv | int | Optional | Upper limit of the sequence length of key k and value v. | int32 | - | - | - |
| head_dim_qk | int | Optional | Attention head dimension of each q/k. The default value is 576, and currently only 576 is supported. In int8 mode (quant_mode=2), it is 512 (nope, rope separation) | int32 | - | - | - |
| head_dim_v | int | Optional | Attention head dimension of each v. The default value is 512, and currently only 512 is supported | int32 | - | - | - |
| mask_mode | int/MaskMode | Optional | Mask mode. Supports passing an enumeration or the corresponding int value. For the enumeration definition, see "mask_mode enumeration". | int32 | - | - | - |
| layout_q | string | Optional | Defines the layout format of the input q tensor. | string | - | - | - |

### quant_flash_mla

| Parameter | Type | Required/Optional | Description | Data type | Data Format | Dimension | Non-contiguous Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| q | Tensor | Required | Q in the formula. | float8_e4m3fn/hifloat8/int8 | ND | <ul><li>(B, Q_S, Q_N, D)</li><li>(B, Q_N, Q_S, D)</li><li>(Q_T, Q_N, D)</li><li>int8 mode (D=512): (B, Q_S, Q_N*512), (Q_T, Q_N*512)</li></ul> | × |
| k_cache | Tensor | Required | K (KV cache) in the formula. Non-contiguous tensor is supported only in the PA scenario. For detailed constraints, see the feature cross-validation in <a href="#Paged Attention parameter group">Paged Attention parameter group</a> | float8_e4m3fn/hifloat8/int8 | ND | <ul><li>(Bn, Bs, KV_N, D)</li><li>(Bn, KV_N, Bs, D)</li><li>(Bn, KV_N, D/32, Bs, 32)</li><li>int8 mode (D=512): (Bn, 1, D/32, Bs, 32)</li></ul> | √ |
| q_descale | Tensor | Required | Dequantization scale of q, per-token-head dynamic quantization | float32 | ND | <ul><li>(B, Q_S, Q_N)</li><li>(B, Q_N, Q_S)</li><li>(Q_T, Q_N)</li></ul> | × |
| k_descale | Tensor | Required | Dequantization scale of k/v (K/V unified), per-tensor static quantization | float32 | ND | (1,) | × |
| block_table | Tensor | Required | Block index mapping in block-wise attention computation. | int32 | ND | (B, Bn) | × |
| cache_seqlens | Tensor | Required | KV sequence length of each batch | int32 (int64 supported in int8 mode) | ND | (batch_size,) | × |
| cu_seqlens_q | Tensor | Optional | Cumulative sequence length of Q, used to handle variable-length sequences. The first element must be 0. | int32 (int64 supported in int8 mode) | ND | (batch_size+1,) | × |
| seqused_q | Tensor | Optional | Specifies the actual sequence length used in each batch to truncate redundant computation. | int32 (int64 supported in int8 mode) | ND | (batch_size,) | × |
| attn_mask | Tensor | Optional | Mask matrix, required only when mask_mode is 3 (CAUSAL). bool/int8/uint8 supported in int8 mode | int8/bool/uint8 | ND | <ul><li>(2048, 2048)</li><li>int8 mode: (S1, S2)</li></ul> | × |
| metadata | Tensor | Optional | Task splitting result generated by `quant_flash_mla_metadata`. Passing it in optimizes scheduling | int32 | ND | (2, max_schedule_size) | × |
| q_rope | Tensor | Optional | rope input of q (rope/nope separation scenario). Mandatory in int8 mode (quant_mode=2) | bfloat16 | ND | <ul><li>BSH: (B, Q_S, Q_N, 64)</li><li>TND: (Q_T, Q_N, 64)</li></ul> | × |
| k_rope | Tensor | Optional | rope input of k_cache (rope/nope separation scenario). Mandatory in int8 mode (quant_mode=2) | bfloat16 | ND | <ul><li>PA_NZ: (Bn, 1, 4, Bs, 16)</li></ul> | √ |
| quant_mode | int | Required | Quantization mode. Supports passing in an enumeration or the corresponding int value | int32 | - | - | - |
| head_dim_v | int | Optional | Attention head dimension of each v. The default value is 512, and currently only 512 is supported | int32 | - | - | - |
| softmax_scale | float | Optional | Explicitly sets the scaling factor. When not passed in, the default is 1/sqrt(head_dim_qk) | float32 | - | - | - |
| mask_mode | int/MaskMode | Optional | Mask mode. Supports passing an enumeration or the corresponding int value. For the enumeration definition, see "mask_mode enumeration". | int32 | - | - | - |
| max_seqlen_q | int | Optional | Upper limit of the sequence length of query q. | int32 | - | - | - |
| max_seqlen_kv | int | Optional | Upper limit of the sequence length of key k and value v. | int32 | - | - | - |
| layout_q | string | Optional | Defines the layout format of the input q tensor. | string | - | - | - |
| layout_kv | string | Optional | Defines the layout format of the input k_cache tensor | string | - | - | - |
| layout_out | string | Optional | Defines the layout format of the output attn_out tensor. For BSND/BNSD input, the output must use the same layout. For TND input, the output can be TND or NTD | string | - | - | - |
| return_softmax_lse | bool | Optional | Whether to obtain the LSE result of softmax. | BOOL | - | - | - |

## Return Values

### quant_flash_mla_metadata

| Parameter | Type | Required/Optional | Description | Data type | Data Format | Dimension | Non-contiguous Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| metadata | Tensor | Required | Task splitting data of quant_flash_mla | int32 | ND | Shape is dynamically calculated based on batch_size and num_heads_kv. | × |

### quant_flash_mla

| Parameter | Type | Required/Optional | Description | Data type | Data Format | Dimension | Non-contiguous Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| attn_out | Tensor | Required | Computation output of quant_flash_mla | bfloat16 | ND | <ul><li>(B, Q_S, Q_N, D)</li><li>(B, Q_N, Q_S, D)</li><li>(Q_T, Q_N, D)</li><li>(Q_N, Q_T, D)</li></ul> | × |
| softmax_lse | Tensor | Optional | LSE result of softmax. Output when `return_softmax_lse` is True. Output an empty Tensor when `return_softmax_lse` is False | float32 | ND | <ul><li>(B, Q_N, Q_S)</li><li>(Q_N, Q_T)</li></ul> | × |

## Constraints

- The parameters cu_seqlens_q, seqused_q, block_table, cache_seqlens, and attn_mask are tensors. Because the operator cannot obtain the specific values of tensors during the Tiling phase, the tiling side does not validate the values, and correctness requires the user to ensure it by themselves. If illegal values are passed in for the above parameters, undefined behavior is triggered (precision issues, program crashes caused by illegal memory access, etc.).
- The input parameters of quant_flash_mla_metadata and quant_flash_mla should be consistent when called. Because the operator is called in two phases through two APIs, the operator cannot validate by itself, and correctness requires the customer to ensure it by themselves. If inconsistent parameters are passed in, undefined behavior occurs (precision issues, program crashes caused by illegal memory access, etc.).
- This API supports only the Paged Attention (PA) scenario. Not passing in block_table will be intercepted.
<!-- npu="960" id9 -->
- <term>Ascend 960DT products</term>: Quantization forms, data types, layout values, sequence lengths, and block_size constraints are the same as those for <term>Ascend 950PR&950DT products</term>.
<!-- end id9 -->
<!-- npu="A3,910b" id10 -->
- Constraints for <term>Atlas A2 products</term> and <term>Atlas A3 products</term>:
  - The data type of q/k_cache must be int8. q_rope/k_rope are mandatory and must be bfloat16. q_descale/k_descale are float32 (the KV descale is carried uniformly by k_descale).
  - layout_q supports only BSH/TND, layout_kv supports only PA_NZ, and layout_out supports only BSH/TND.
  - The head_dim of q/k_cache is 512 (nope), and the rope dimension is 64, passed in separately through q_rope/k_rope.
  - The Q_S sequence length range is [1, 32].
  - block_size is derived from the k_cache shape and is fixed to 128 (PA_NZ).
  - return_softmax_lse is not supported (must be False).
  - cache_seqlens/cu_seqlens_q/seqused_q support both int32 and int64 types.
<!-- end id10 -->

### Feature Parameter Group

|      Feature Parameter Group      |     Parameter Field Names     |    Field Grouping    |  Field Type  |
| :-------------------: | :-------------------: | :-------------: | :--------: |
|      Common Parameter Group      |         q         |      INPUT      |   Tensor   |
|                      |       k_cache       |      INPUT      |   Tensor   |
|                      |         metadata        |      INPUT(OPTIONAL)      | Tensor |
|                      |      softmax_scale      | ATTR(OPTIONAL) |   double   |
|                      |      head_dim_v      | ATTR(OPTIONAL) |   int   |
|                      |      layout_q      | ATTR(OPTIONAL) |   string   |
|                      |      layout_kv      | ATTR(OPTIONAL) |   string   |
|                      |      layout_out      | ATTR(OPTIONAL) |   string   |
|                      |     attn_out     |     OUTPUT     |   Tensor   |
|      Full Quantization Parameter Group      |       quant_mode       | ATTR |   int   |
|                      |       q_descale       | INPUT |   Tensor   |
|                      |       k_descale       | INPUT |   Tensor   |
|      Mask Parameter Group      |       mask_mode       | ATTR(OPTIONAL) |   int   |
|                      |      attn_mask      | INPUT(OPTIONAL) |   Tensor   |
| SeqLens Parameter Group  |   cu_seqlens_q   | INPUT(OPTIONAL) |  Tensor  |
|                      |  seqused_q  | INPUT(OPTIONAL) |  Tensor  |
|                      |  max_seqlen_q  | ATTR(OPTIONAL) |  int  |
|                      |  max_seqlen_kv  | ATTR(OPTIONAL) |  int  |
| Paged Attention Parameter Group |      block_table      | INPUT |   Tensor   |
|                      |      cache_seqlens      | INPUT |   Tensor   |
|   SoftmaxLSE Parameter Group   |    return_softmax_lse    | ATTR(OPTIONAL) |    bool    |
|                      |      softmax_lse      |     OUTPUT(OPTIONAL)     |   Tensor   |

### Parameter Group Constraints

#### Common Parameter Group

- Handling of empty input parameters:
  - An empty tensor refers to a required input or output with a shape size of 0, that is, any axis is 0.
  - All use cases that trigger an empty Tensor will be intercepted and report errors.

- Validation of q, k_cache, and attn_out:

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
        <th>Single-parameter validation</th>
        <th>Existence validation</th>
        <th>Consistency validation</th>
        <th>Feature cross-validation</th>
    </tr>
    </thead>
    <tbody>
        <tr>
            <td>q</td>
            <td>
                <ul>
                    <li>tensor_type supports float8_e4m3fn/hifloat8</li>
                    <li>shape dim supports 3 and 4</li>
                </ul>
            </td>
            <td rowspan="3">
                Must exist
            </td>
            <td rowspan="3">
                <ul>
                    <li>The data types of q and k_cache must be the same</li>
                </ul>
            </td>
            <td rowspan="3">
                <ul>
                    <li>Axis validation:
                        <ul>
                            <li>S ∈ [1, 16]</li>
                            <li>Q_N ∈ {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128}</li>
                            <li>KV_N = 1</li>
                            <li>head_dim_qk of q/k supports only 576 (nope+rope)</li>
                            <li>head_dim_v of v supports only 512</li>
                            <li>Q_T > 0</li>
                        </ul>
                    </li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>k_cache</td>
            <td>
                <ul>
                    <li>tensor_type supports float8_e4m3fn/hifloat8</li>
                    <li>shape dim supports 4 and 5</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>attn_out</td>
            <td>
                <ul>
                    <li>data_type supports only bfloat16</li>
                    <li>shape dim supports 3 and 4</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>layout_q</td>
            <td>Supports BSND/BNSD/TND</td>
            <td rowspan="3">Currently not passing in is not supported. An interception alarm will be raised if not passed in</td>
            <td rowspan="3">The pairing relationship between layout_q and layout_out supports only: BSND-&gt;BSND, BNSD-&gt;BNSD, TND-&gt;TND, TND-&gt;NTD</td>
            <td rowspan="3">None</td>
        </tr>
        <tr>
            <td>layout_kv</td>
            <td>Supports PA_BBND/PA_BNBD/PA_NZ</td>
        </tr>
        <tr>
            <td>layout_out</td>
            <td>Supports BSND/BNSD/TND/NTD</td>
        </tr>
        <tr>
            <td>metadata</td>
            <td>
                <ul>
                    <li>tensor_type supports only int32</li>
                    <li>The shape is dynamically computed by quant_flash_mla_metadata</li>
                    <li>Currently not passing in is not supported. An interception alarm will be raised if not passed in</li>
                </ul>
            </td>
            <td>Optional parameter</td>
            <td>None</td>
            <td>When passed in, it must be consistent with the result generated by quant_flash_mla_metadata</td>
        </tr>
    </tbody>
    </table>

- Layout matching relationship table:

    | layout_q | layout_kv | layout_out | layout_softmax_lse |
    | :--- | :--- | :--- | :--- |
    | BSND | PA_BBND, PA_BNBD, PA_NZ | BSND | (B, Q_N, Q_S) |
    | BNSD | PA_BBND, PA_BNBD, PA_NZ | BNSD | (B, Q_N, Q_S) |
    | TND | PA_BBND, PA_BNBD, PA_NZ | TND, NTD | (Q_N, Q_T) |

#### Full Quantization Parameter Group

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
            <th>Single-parameter validation</th>
            <th>Existence validation</th>
            <th>Consistency validation</th>
            <th>Feature cross-validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>quant_mode</td>
            <td>
                <ul>
                    <li>data_type supports int32</li>
                </ul>
            </td>
            <td>Mandatory attribute</td>
            <td rowspan="3">
                <ul>
                    <li>The data types of q and k_cache match the quant_mode quantization mode: q/k is fp8_e4m3 or hifloat8</li>
                    <li>See the following table for the dtype and shape matching relationship of q_descale and k_descale</li>
                </ul>
            </td>
            <td rowspan="3">
                <ul>
                    <li>Non-contiguous Tensor is not supported</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>q_descale</td>
            <td>
                <ul>
                    <li>tensor_type supports only float32</li>
                    <li>per-token-head dynamic quantization, shape matches layout_q</li>
                </ul>
            </td>
            <td>Must exist</td>
        </tr>
        <tr>
            <td>k_descale</td>
            <td>
                <ul>
                    <li>tensor_type supports only float32</li>
                    <li>per-tensor static quantization, shape is (1,)</li>
                </ul>
            </td>
            <td>Must exist</td>
        </tr>
    </tbody>
</table>

- q_descale shape matching relationship table:

    <table style="undefined;table-layout: fixed; width:1625px">
        <colgroup>
            <col style="width: 147px">
            <col style="width: 232px">
            <col style="width: 293px">
        </colgroup>
        <thead>
            <tr>
                <th>layout_q</th>
                <th>Parameter</th>
                <th>shape</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td>BSND</td>
                <td>q_descale</td>
                <td>(B, Q_S, Q_N)</td>
            </tr>
            <tr>
                <td>BNSD</td>
                <td>q_descale</td>
                <td>(B, Q_N, Q_S)</td>
            </tr>
            <tr>
                <td>TND</td>
                <td>q_descale</td>
                <td>(Q_T, Q_N)</td>
            </tr>
        </tbody>
    </table>

- k_descale shape matching relationship table:

    <table style="undefined;table-layout: fixed; width:1625px">
        <colgroup>
            <col style="width: 147px">
            <col style="width: 232px">
            <col style="width: 293px">
        </colgroup>
        <thead>
            <tr>
                <th>Parameter</th>
                <th>layout_kv</th>
                <th>shape</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td>k_descale</td>
                <td>-</td>
                <td>(1,)<br>per-tensor quantization, 1D</td>
            </tr>
        </tbody>
    </table>

#### Mask Parameter Group

mask_mode parameter explanation
<ul>
    <li>mask_mode=0, NO_MASK, full computation mode (default value)</li>
    <li>mask_mode=3, CAUSAL, Causal mode</li>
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
            <th>Single-parameter validation</th>
            <th>Existence validation</th>
            <th>Consistency validation</th>
            <th>Feature cross-validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>mask_mode</td>
            <td>
                <ul>
                    <li>data_type supports int32</li>
                    <li>Supports input 0/3</li>
                </ul>
            </td>
            <td>
                Optional attribute, the default value is 0
            </td>
            <td rowspan="2">
                <ul>
                    <li>When mask_mode is 0, passing in attn_mask is not supported</li>
                    <li>When mask_mode is 3, the attn_mask matrix must be passed in</li>
                </ul>
            </td>
            <td rowspan="2">
                <ul>
                    <li>Currently only mask_mode=0/3 is supported, and other values are not supported</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>attn_mask</td>
            <td>
                <ul>
                    <li>tensor_type supports int8</li>
                    <li>tensor_shape is (2048, 2048)</li>
                </ul>
            </td>
            <td>
                Optional input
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
            <th>Single-parameter validation</th>
            <th>Existence validation</th>
            <th>Consistency validation</th>
            <th>Feature cross-validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>seqused_q</td>
            <td>
                <ul>
                    <li>tensor_type supports int32</li>
                    <li>tensor_shape is (B,)</li>
                    <li>The value supports only non-negative integers</li>
                    <li>The values in seqused_q must be less than or equal to Q_S</li>
                </ul>
            </td>
            <td rowspan="4">Optional parameter</td>
            <td rowspan="4">None</td>
            <td>
                <ul>
                    <li>When layout_q is not TND, pass in at least one of seqused_q and max_seqlen_q</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cu_seqlens_q</td>
            <td>
                <ul>
                    <li>tensor_type supports int32</li>
                    <li>tensor_shape is (B+1,)</li>
                    <li>The value supports only non-negative integers</li>
                    <li>The values should be arranged in non-decreasing order (greater than or equal to the previous value). The first element is 0 and the last element equals Q_T</li>
                </ul>
            </td>
            <td>
                <ul>
                    <li>When layout_q is TND, it must be passed in</li>
                    <li>When layout_q is not TND, passing in is not supported</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>max_seqlen_q</td>
            <td>
                <ul>
                    <li>data_type supports int32</li>
                    <li>The value must be -1, or an integer in the range [0,16] (when passed in, the upper limit 16 applies to all layouts)</li>
                    <li>The default value is -1</li>
                </ul>
            </td>
            <td>
                <ul>
                    <li>When layout_q is not TND, pass in at least one of it and seqused_q</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>max_seqlen_kv</td>
            <td>
                <ul>
                    <li>data_type supports int32</li>
                    <li>The value must be ≥ -1</li>
                    <li>The default value is -1</li>
                </ul>
            </td>
            <td>None</td>
        </tr>
    </tbody>
</table>

> [!NOTE]
>
> The operator does not validate whether the maximum value in `seqused_q` is consistent with `max_seqlen_q`. If both parameters are passed in, the user must ensure `max(seqused_q) <= max_seqlen_q`.
>
> 1. In the TND scenario, if `seqused_q` is not passed in, the difference between adjacent elements of `cu_seqlens_q` is equivalent to the `seqused_q` of each batch, that is, `seqused_q[i] = cu_seqlens_q[i + 1] - cu_seqlens_q[i]`. The user must ensure `max(seqused_q) <= max_seqlen_q`.
> 2. In the non-TND scenario, if `seqused_q` is not passed in, the physical sequence length `Q_S` of q is used as the `seqused_q` of each batch, that is, `seqused_q[i] = Q_S`. The user must ensure `max(seqused_q) <= max_seqlen_q`.
>
> The operator does not validate whether the maximum value in `cache_seqlens` is consistent with `max_seqlen_kv`. The user must ensure `max(cache_seqlens) <= max_seqlen_kv`.

#### Paged Attention parameter group <a name="Paged Attention parameter group"></a>

This API is dedicated to the PA (Paged Attention) scenario. block_table and cache_seqlens must be passed in.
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
            <th>Single-parameter validation</th>
            <th>Existence validation</th>
            <th>Consistency validation</th>
            <th>Feature cross-validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>block_table</td>
            <td>
                <ul>
                    <li>tensor_type supports only int32</li>
                    <li>tensor_shape is (B, Bn)</li>
                    <li>The value can only be a positive integer</li>
                </ul>
            </td>
            <td>Mandatory parameter</td>
            <td>None</td>
            <td>
                <ul>
                    <li>When PA is enabled, block_table must not be empty</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cache_seqlens</td>
            <td>
                <ul>
                    <li>tensor_type supports only int32</li>
                    <li>tensor_shape is (batch_size,)</li>
                    <li>The value supports only non-negative integers</li>
                </ul>
            </td>
            <td>Mandatory parameter</td>
            <td>None</td>
            <td>
                <ul>
                    <li>-</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>k_cache</td>
            <td>
                <ul>
                    <li>tensor_type supports float8_e4m3fn/hifloat8</li>
                    <li>The b and d counts must satisfy head_dim_qk=576 and KV_N=1</li>
                </ul>
            </td>
            <td>Mandatory parameter</td>
            <td>None</td>
            <td>
                <ul>
                    <li>layout_kv supports only PA_BBND/PA_BNBD/PA_NZ</li>
                    <li>When layout_kv=PA_BBND, k_cache is in the (Bn, Bs, N, D) layout</li>
                    <li>When layout_kv=PA_BNBD, k_cache is in the (Bn, N, Bs, D) layout</li>
                    <li>When layout_kv=PA_NZ, k_cache is in the (Bn, N, D/32, Bs, 32) layout</li>
                    <li>When layout_kv=PA_BNBD/PA_NZ, k_cache supports only non-contiguous axis 0 or axes 0 and 1. When layout_kv=PA_BBND, k_cache supports only non-contiguous axis 0</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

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
            <th>Single-parameter validation</th>
            <th>Existence validation</th>
            <th>Consistency validation</th>
            <th>Feature cross-validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>return_softmax_lse</td>
            <td>
                <ul>
                    <li>data_type supports only BOOL</li>
                    <li>The value supports only True and False. True means enabling softmax_lse, and False means disabling softmax_lse</li>
                </ul>
            </td>
            <td>Optional attribute, the default value is False</td>
            <td rowspan="2">
                <ul>
                    <li>When return_softmax_lse is False, an empty Tensor is output</li>
                    <li>When return_softmax_lse is True, softmax_lse must be non-empty</li>
                </ul>
            </td>
            <td>None</td>
        </tr>
        <tr>
            <td>softmax_lse</td>
            <td>
                <ul>
                    <li>data_type supports only float32</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
    </tbody>
</table>

## Examples

- quant_flash_mla_metadata + quant_flash_mla joint call example (TND + PA scenario, causal mask)

    ```python
    import torch
    import torch_npu
    import cann_ops_transformer

    torch_npu.npu.set_device(0)

    dtype = torch.float8_e4m3fn
    out_dtype = torch.bfloat16
    B = 2
    Q_S = 16
    Q_N = 8
    KV_N = 1
    head_dim_qk = 576
    head_dim_v = 512
    pa_block_size = 128

    # TND layout, Q_T is the cumulative sum of the sequence lengths of each batch
    Q_T = B * Q_S
    num_blocks_per_seq = 1
    total_blocks = num_blocks_per_seq * B

    # NPU does not support directly random-initializing fp8 tensors. Generate in bf16 first, then convert to the target dtype
    q = torch.randn(Q_T, Q_N, head_dim_qk, dtype=torch.bfloat16, device="npu").to(dtype)
    k_cache = torch.randn(total_blocks, KV_N, pa_block_size, head_dim_qk, dtype=torch.bfloat16, device="npu").to(dtype)

    # descale: q uses per-token-head dynamic quantization, k uses per-tensor static quantization
    q_descale = torch.rand(Q_T, Q_N, dtype=torch.float32, device="npu")
    k_descale = torch.rand(1, dtype=torch.float32, device="npu")

    # block_table
    block_table = torch.arange(total_blocks, dtype=torch.int32, device="npu").reshape(B, num_blocks_per_seq)

    # cache_seqlens: KV sequence length of each batch
    cache_seqlens = torch.tensor([pa_block_size, pa_block_size], dtype=torch.int32, device="npu")

    # Cumulative sequence length (with leading 0)
    cu_seqlens_q = torch.tensor([0, Q_S, Q_S * 2], dtype=torch.int32, device="npu")

    # attn_mask (causal, 2048 * 2048)
    attn_mask = torch.tril(torch.ones(2048, 2048, dtype=torch.int8, device="npu"))

    metadata = cann_ops_transformer.ops.quant_flash_mla_metadata(
        cache_seqlens,
        Q_N,
        KV_N,
        quant_mode=1,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=Q_S,
        max_seqlen_kv=pa_block_size,
        mask_mode=3,
        layout_q="TND",
    )

    attn_out, softmax_lse = cann_ops_transformer.ops.quant_flash_mla(
        q, k_cache,
        q_descale, k_descale,
        block_table, cache_seqlens,
        quant_mode=1,
        cu_seqlens_q=cu_seqlens_q,
        attn_mask=attn_mask,
        metadata=metadata,
        softmax_scale=1.0 / (head_dim_qk ** 0.5),
        mask_mode=3,
        max_seqlen_q=Q_S,
        max_seqlen_kv=pa_block_size,
        layout_q="TND",
        layout_kv="PA_BNBD",
        layout_out="TND",
        return_softmax_lse=False,
    )
    torch_npu.npu.synchronize()
    assert attn_out.shape == (Q_T, Q_N, head_dim_v)
    assert attn_out.dtype == out_dtype
    assert torch.isfinite(attn_out.float()).all().item()
    ```
