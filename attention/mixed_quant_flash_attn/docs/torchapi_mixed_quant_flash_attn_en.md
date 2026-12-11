# mixed_quant_flash_attn

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-02T10:29:44.357Z -->

## Applicable Products

<!-- npu="960" id1 -->

- <term>Ascend 960DT products</term>: Supported

<!-- end id1 -->

<!-- npu="950" id2 -->

- <term>Ascend 950PR&950DT products</term>: Not supported

<!-- end id2 -->

<!-- npu="A3" id3 -->

- <term>Atlas A3 training products/Atlas A3 inference products</term>: Not supported

<!-- end id3 -->

<!-- npu="910b" id4 -->

- <term>Atlas A2 training products/Atlas A2 inference products</term>: Not supported

<!-- end id4 -->

<!-- npu="310b" id5 -->

- <term>Atlas 200I/500 A2 inference products</term>: Not supported

<!-- end id5 -->

<!-- npu="310p" id6 -->

- <term>Atlas inference products</term>: Not supported

<!-- end id6 -->

<!-- npu="910" id7 -->

- <term>Atlas training products</term>: Not supported

<!-- end id7 -->

## Description

- API function

  `mixed_quant_flash_attn` is a `cann_ops_transformer` extension API based on `torch_npu`. It calls the `MixedQuantFlashAttn` operator to compute attention with pseudo-quantized keys and values. Q retains its bfloat16 or float16 precision and remains unquantized. The operator stores keys and values in MXFP4 or HIF4, as selected by `quant_mode`. During computation, the operator dequantizes them using `k_descale` and `v_descale`.

  `mixed_quant_flash_attn_metadata` is the metadata generation API of `mixed_quant_flash_attn`, used to generate metadata before the main operator executes. The metadata records the AICore/AIVCore task partitioning result. The typical call flow is as follows:

  1. Prepare inputs such as `q`, `k`, and `v`.
  2. Call `mixed_quant_flash_attn_metadata` to generate `metadata`.
  3. Call `mixed_quant_flash_attn` and pass the `metadata` obtained in the previous step to the main operator.

- Formula

  self-attention builds an attention model using the relationships within the input samples. The principle is: assume an input sample sequence $x$ of length $n$, where each element of $x$ is a $d$-dimensional vector. Each $d$-dimensional vector can be regarded as a token embedding. The sequence is transformed through 3 weight matrices to obtain 3 matrices of dimension $n \times d$.

  The following formula defines self-attention. The model transforms the input samples into $Q$, $K$, and $V$. These matrices can be represented in the same feature space. "Attention" in the formula and operator name is short for "self-attention".

  $$
  Attention(Q,K,V)=Score(Q,K)V
  $$

  In this operator, the Score function adopts the Softmax function. The self-attention computation formula is:

  $$
  Attention(Q,K,V)=Softmax(\frac{QK^T}{\sqrt{d}})V
  $$

  The product of $Q$ and $K^T$ represents the attention of the input $x$. To prevent this value from becoming excessively large, it is usually divided by $\sqrt{d}$ for scaling, and each row is normalized by softmax. The result is then multiplied by $V$ to obtain an $n \times d$ matrix.

  After **sink** is added, the computation logic is as follows. The main modifications are in the related softmax_max and softmax_sum logic:

  $$
  S = \frac{QK^T}{\sqrt{d}}
  $$

  $$
  m = max(sink, max(S))
  $$

  $$
  Attention = \frac{e^{S - m} \times V}{\sum e^{S-m} + e^{sink - m}}
  $$

When you enable **return_softmax_lse**, the operator computes the returned softmax_lse using the following formulas.

  $$
  S = \frac{QK^T}{\sqrt{d}}
  $$

  $$
  softmax\_max = max(S)
  $$

  $$
  softmax\_lse = log{\sum e^{S-softmax\_max}} + softmax\_max
  $$

  The operator uses **pseudo-quantization** (mixed quantization). The query retains its original precision and remains unquantized. Keys and values use low-precision quantized storage. During computation, the operator dequantizes them using their scaling factors. The following formulas describe the process.

  $$
  K_{dequant} = K_{quant} \times k\_descale
  $$

  $$
  V_{dequant} = V_{quant} \times v\_descale
  $$

  $$
  Attention(Q,K_{dequant},V_{dequant})=Softmax(\frac{Q \cdot K_{dequant}^T}{\sqrt{d}}) \cdot V_{dequant}
  $$

## Prototype

Before calling the mixed_quant_flash_attn API, call the prerequisite API mixed_quant_flash_attn_metadata first to complete the load balancing computation of mixed_quant_flash_attn.

```python
cann_ops_transformer.ops.mixed_quant_flash_attn_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    quant_mode,
    *,
    cu_seqlens_q=None,
    seqused_q=None,
    seqused_kv=None,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    mask_mode=None,
    win_left=-1,
    win_right=-1,
    layout_q="BSND",
    layout_kv="PA_BBND",
    layout_attn_out="BSND"
) -> Tensor
```

```python
cann_ops_transformer.ops.mixed_quant_flash_attn(
    q,
    k,
    v,
    k_descale,
    v_descale,
    block_table=None,
    cu_seqlens_q=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    quant_mode=1,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="PA_BBND",
    layout_attn_out="BSND",
    return_softmax_lse=False
) -> (Tensor, Tensor)
```

## Enumerations

`quant_mode` and `mask_mode` accept integers or the enum members exposed by `cann_ops_transformer.ops.mixed_quant_flash_attn.QuantMode` and `cann_ops_transformer.ops.mixed_quant_flash_attn.MaskMode`.

### quant_mode Enum

| Enumeration Name | Value | Meaning |
| :--- | :---: | :--- |
| `A16C4_KV_MXFP4_SOFTMAX_FP32` | 1 | Q remains unquantized. KV uses MXFP4 storage. The operator computes softmax in FP32. |
| `A16C4_KV_HIF4_SOFTMAX_FP32` | 2 | Q remains unquantized. KV uses HiFP4 storage. The operator computes softmax in FP32. |

### mask_mode Enumeration

| Enumeration Name | Value | Meaning |
| :--- | :---: | :--- |
| `NO_MASK` | 0 | Full computation mode (default) |
| `CAUSAL` | 3 | Causal mode |
| `SLIDING_WINDOW` | 4 | Window mode |

> [!NOTE]
>
> The current version supports mask_mode = 0 (`NO_MASK`), 3 (`CAUSAL`), and 4 (`SLIDING_WINDOW`).

## Baseline Information Description

In the documentation constraints, common fields are defined as follows:

|    Name    |                            Meaning                            |
| :---------: | :---------------------------------------------------------: |
|      B      |                Batch, indicating the batch size of input samples                |
|     Q_N     |        Number of heads of the input query tensor, corresponding to N in the query shape        |
|    KV_N    |    Number of heads of the input key/value tensor, corresponding to N in the key/value shape    |
|     Q_S     |      Sequence length of the input query tensor, corresponding to S in the q shape      |
|     Q_T     |          Cumulative sum of the sequence lengths of all batches of the input query tensor          |
|     D     |          Size of the smallest unit in the hidden layer (headdim) of the input query/key/value tensors and the output attn_out         |
|     block_size     |          Maximum number of tokens stored for key and value in each block in PageAttention         |
|     block_num     |          Number of blocks in PageAttention         |
|     max_block_num_per_seq     |          Number of blocks corresponding to the maximum seqused_kv among all batches         |

## Parameters

### mixed_quant_flash_attn_metadata

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Data Format | Dimension | Non-contiguous Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| num_heads_q | int | Required | Number of Query heads | int32 | - | - | - |
| num_heads_kv | int | Required | Number of Key/Value heads | int32 | - | - | - |
| head_dim | int | Required | Dimension of each attention head | int32 | - | - | - |
| quant_mode | int | Required | Quantization mode | int32 | - | - | - |
| cu_seqlens_q | Tensor | Optional | Cumulative sequence length, used to handle variable-length sequences. The first element must be 0. Configurable only when layout_q is TND. | int32 | ND | (B+1,) | x |
| seqused_q | Tensor | Optional | Specifies the actual sequence length used in each batch, truncating redundant computation | int32 | ND | (B,) | x |
| seqused_kv | Tensor | Optional | Specifies the actual sequence length used in each batch, truncating redundant computation | int32 | ND | (B,) | x |
| batch_size | int | Optional | Batch size. If not passed, it is derived from cu_seqlens_q or seqused_q. The default value is None. | int32 | - | - | - |
| max_seqlen_q | int | Optional | Specifies the upper limit of the query q sequence length. The default value is -1. With BSND or BNSD, provide a non-negative value if seqused_q is omitted. | int32 | - | - | - |
| max_seqlen_kv | int | Optional | Specifies the upper limit of the key k and value v sequence lengths. The default value is -1, indicating that the parameter is omitted. In PA layouts, seqused_kv provides the effective KV lengths. | int32 | - | - | - |
| mask_mode | int | Optional | Mask mode | int32 | - | - | - |
| win_left | int | Optional | Left window size. Defaults to -1, meaning unbounded on this side in Window mode. Must be -1 in modes 0 and 3. | int32 | - | - | - |
| win_right | int | Optional | Right window size. Defaults to -1, meaning unbounded on this side in Window mode. Must be -1 in modes 0 and 3. | int32 | - | - | - |
| layout_q | string | Optional | Layout of the input Q tensor. The default is BSND. See the [layout matching table](#layout-matching-table). | string | - | - | - |
| layout_kv | string | Optional | Layout of the input K and V tensors. The default is PA_BBND. See the [layout matching table](#layout-matching-table). | string | - | - | - |
| layout_attn_out | string | Optional | Layout of the attention output. The default is BSND. This layout must match layout_q. See the [layout matching table](#layout-matching-table). | string | - | - | - |

### mixed_quant_flash_attn

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Data Format | Dimension | Non-contiguous Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| q | Tensor | Required | q in the formula | bfloat16/float16 | ND | <ul><li>(B, Q_S, Q_N, D)</li><li>(B, Q_N, Q_S, D)</li><li>(Q_T, Q_N, D)</li></ul> | x |
| k | Tensor | Required | k in the formula | float4_e2m1/hifloat4 | ND | <ul><li>PA_BBND: (block_num, block_size, KV_N, D)</li><li>PA_BNBD: (block_num, KV_N, block_size, D)</li><li>PA_NZ: (block_num, KV_N, D/64, block_size, 64)</li></ul> | √ |
| v | Tensor | Required | v in the formula | float4_e2m1/hifloat4 | ND | <ul><li>PA_BBND: (block_num, block_size, KV_N, D)</li><li>PA_BNBD:(block_num, KV_N, block_size, D)</li><li>PA_NZ: (block_num, KV_N, D/64, block_size, 64)</li></ul> | √ |
| k_descale | Tensor | Required | Dequantization scaling factor of k | float8_e8m0/hifloat4_scale | ND | <ul><li>quant_mode=1(MXFP4, group_size=32): <ul><li>PA_BBND: (block_num, block_size, KV_N, D/32)</li><li>PA_BNBD: (block_num, KV_N, block_size, D/32)</li><li>PA_NZ: (block_num, KV_N, block_size/16, ceil(D/64), 16, 2)</li></ul></li><li>quant_mode=2(HIF4, group_size=64): <ul><li>PA_BBND: (block_num, block_size, KV_N, D/64)</li><li>PA_BNBD: (block_num, KV_N, block_size, D/64)</li><li>PA_NZ: (block_num, KV_N, block_size/16, ceil(D/64), 16)</li></ul></li></ul> | √ |
| v_descale | Tensor | Required | Dequantization scaling factor of v | float8_e8m0/hifloat4_scale | ND | <ul><li>quant_mode=1(MXFP4, group_size=32): <ul><li>PA_BBND: (block_num, KV_N, D, block_size/32)</li><li>PA_BNBD: (block_num, KV_N, D, block_size/32)</li><li>PA_NZ: (block_num, KV_N, D/16, ceil(block_size/64), 16, 2)</li></ul></li><li>quant_mode=2(HIF4, group_size=64): <ul><li>PA_BBND: (block_num, KV_N, D, block_size/64)</li><li>PA_BNBD: (block_num, KV_N, D, block_size/64)</li><li>PA_NZ: (block_num, KV_N, D/16, ceil(block_size/64), 16)</li></ul></li></ul> | √ |
| block_table | Tensor | Optional | Block index mapping used in blocked attention computation. Currently only the PA scenario is supported, and it is required. | int32 | ND | (B, max_block_num_per_seq) | x |
| cu_seqlens_q | Tensor | Optional | Cumulative sequence length, used to handle variable-length sequences. The first element must be 0. Configurable only when layout_q is TND. | int32 | ND | (B+1,) | x |
| seqused_q | Tensor | Optional | Specifies the actual sequence length used in each batch, truncating redundant computation | int32 | ND | (B,) | x |
| seqused_kv | Tensor | Optional | Specifies the actual sequence length used in each batch, truncating redundant computation | int32 | ND | (B,) | x |
| sinks | Tensor | Optional | Indicates that learnable "Sink Tokens" absorb the Attention Score | float32 | ND | (Q_N,) | x |
| attn_mask | Tensor | Optional | Attention mask matrix | int8 | ND | (2048, 2048) | x |
| metadata | Tensor | Optional | Task splitting result generated by `mixed_quant_flash_attn_metadata`. Passing it optimizes scheduling. | int32 | ND | (max_schedule_size,) | x |
| quant_mode | int | Required | Quantization mode | int32 | - | - | - |
| softmax_scale | float | Optional | Explicitly sets the scaling factor to override the default computation. The default value is 1.0. | float32 | - | - | - |
| mask_mode | int | Optional | Mask mode. 0 is full attention, 3 is causal attention, and 4 is Window mode. | int32 | - | - | - |
| win_left | int | Optional | Left boundary of the window | int32 | - | - | - |
| win_right | int | Optional | Right boundary of the window | int32 | - | - | - |
| max_seqlen_q | int | Optional | Specifies the upper limit of the query q sequence length. Pass it to pursue optimal performance. | int32 | - | - | - |
| max_seqlen_kv | int | Optional | Specifies the upper limit of the key k and value v sequence lengths. Pass it to pursue optimal performance. | int32 | - | - | - |
| layout_q | string | Optional | Layout of the input Q tensor. The default is BSND. See the [layout matching table](#layout-matching-table). | string | - | - | - |
| layout_kv | string | Optional | Layout of the input K and V tensors. The default is PA_BBND. See the [layout matching table](#layout-matching-table). | string | - | - | - |
| layout_attn_out | string | Optional | Layout of the attention output. The default is BSND. This layout must match layout_q. See the [layout matching table](#layout-matching-table). | string | - | - | - |
| return_softmax_lse | bool | Optional | Whether to obtain the LSE result of softmax | bool | - | - | - |

## Return Value

### mixed_quant_flash_attn_metadata

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Data Format | Dimension | Non-contiguous Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| metadata | Tensor | Required | Task split data of mixed_quant_flash_attn | int32 | ND | The shape is computed dynamically based on batch_size and num_heads_kv | x |

### mixed_quant_flash_attn

| Parameter | Parameter Type | Optional/Required | Description | Data Type | Data Format | Dimension | Non-contiguous Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| attn_out | Tensor | Required | Computation output of mixed_quant_flash_attn | bfloat16/float16 | ND | <ul><li>(B, Q_S, Q_N, D)</li><li>(B, Q_N, Q_S, D)</li><li>(Q_T, Q_N, D) </li></ul> | x |
| softmax_lse | Tensor | Optional | LSE result of softmax | float32 | ND | <ul><li>(B, Q_N, Q_S)</li><li>(Q_T, Q_N)</li></ul> | x |

**Description**
-   The attn_out tensor contains the output defined by the formula. It supports float16 and bfloat16 in ND format. Its D dimension must match the D dimension of value. The remaining dimensions must match the input query shape.
-   The softmax_lse tensor contains the float32 LSE result defined by the formula. When return_softmax_lse is True, the shape is (B, Q_N, Q_S) for non-TND layouts and (Q_T, Q_N) for TND. When return_softmax_lse is False, the API returns an empty tensor of shape [0].

## Constraints


- The parameters cu_seqlens_q, seqused_q, seqused_kv, block_table, and attn_mask are tensors. Tiling cannot read their values, so ensure the values are valid. Invalid values cause undefined behavior. Possible outcomes include inaccurate results and crashes due to invalid memory access.
- **Optimal performance constraint**: To ensure optimal performance, both max_seqlen_q and max_seqlen_kv must be passed when calling mixed_quant_flash_attn_metadata and mixed_quant_flash_attn. If these two parameters are not passed together, optimal performance cannot be guaranteed.

### Constraint Type Description
The mixed_quant_flash_attn operator defines 4 constraint levels in increasing order of complexity. They are single-parameter constraints, existence constraints, consistency constraints, and feature cross constraints. The following list gives descriptions and samples for each level.
- Single-parameter constraints: constraints on a single API parameter, including Tensor, TensorList, Array, and Attributes in the mixed_quant_flash_attn operator API
  - For Tensor, TensorList, and Array, single-parameter constraints include the following validations
    - Validate shape, including shape dimension dim and the value of each dimension dim value
    - Validate dtype
    - Validate format
  - For the Attribute attribute
    - Validate the attribute value
- Existence constraints: constraints that, in a specific scenario within a feature parameter group, a certain parameter must be passed or must not be passed
- Consistency constraints: constraints among the parameters within a feature parameter group.
- Feature cross constraints apply to parameters in different feature groups.

### Feature Parameter Group

|      Feature Parameter Group      |     Parameter Field Name     |    Field Group    |  Field Type  |
| :-------------------: | :-------------------: | :-------------: | :--------: |
|      Common Parameter Group      |         q         |      INPUT      |   Tensor   |
|                      |          k          |      INPUT      | Tensor |
|                      |         v         |      INPUT      | Tensor |
|                      |         metadata        |      INPUT(OPTIONAL)      | Tensor |
|                      |      softmax_scale      | ATTR(OPTIONAL) |   float   |
|                      |      layout_q      | ATTR(OPTIONAL) |   string   |
|                      |      layout_kv      | ATTR(OPTIONAL) |   string   |
|                      |      layout_attn_out      | ATTR(OPTIONAL) |   string   |
|                      |     attn_out     |     OUTPUT     |   Tensor   |
|                      |    quant_mode    | ATTR(REQUIRED) |    int    |
|                      |    k_descale    |      INPUT      |   Tensor   |
|                      |    v_descale    |      INPUT      |   Tensor   |
|      Mask Parameter Group      |       mask_mode       | ATTR(OPTIONAL) |   int   |
|                      |       win_left       | ATTR(OPTIONAL) |   int   |
|                      |      win_right      | ATTR(OPTIONAL) |   int   |
|                      |      attn_mask      | INPUT(OPTIONAL) |   Tensor   |
| SeqLens Parameter Group  |   cu_seqlens_q   | INPUT(OPTIONAL) |  Tensor  |
|                      |  seqused_q  | INPUT(OPTIONAL) |  Tensor  |
|                      |  seqused_kv  | INPUT(OPTIONAL) |  Tensor  |
|                      |  max_seqlen_q  | ATTR(OPTIONAL) |  int  |
|                      |  max_seqlen_kv  | ATTR(OPTIONAL) |  int  |
| Paged Attention Parameter Group |      block_table      | INPUT(OPTIONAL) |   Tensor   |
|  Sinks Parameter Group  |     sinks     | INPUT(OPTIONAL) |   Tensor   |
|   SoftmaxLSE Parameter Group   |    return_softmax_lse    | ATTR(OPTIONAL) |    bool    |
|                      |      softmax_lse      |     OUTPUT     |   Tensor   |

### Parameter Group Constraints

#### Common Parameter Group
- Empty Tensor scenario handling:
    - When the B axis/S axis (T axis in the TND scenario) of q is 0, the output is empty
    - When the B axis/S axis of k and v is 0, the output attn_out is all 0 and softmax_lse (if present) is all +inf
    - Except for the above two cases, if any other Tensor has an axis of 0, it is treated as an exception
    - Other validations are performed after the above empty Tensor scenarios; if an empty Tensor scenario exists, it is handled as an empty Tensor first

- Validate q, k, v, and attn_out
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
    <th>Single-parameter Validation</th>
    <th>Existence Validation</th>
    <th>Consistency Validation</th>
    <th>Feature Cross Validation</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>q</td>
        <td>
            <ul>
                <li>tensor_type supports bfloat16 and float16</li>
                <li>The number of shape dimensions supports 3 (TND) and 4 (BSND, BNSD)</li>
            </ul>
        </td>
        <td rowspan="7">Required parameter</td>
        <td rowspan="4">
            <ul>
                <li>The data types of q and attn_out must be the same</li>
                <li>The shapes of k and v must be the same</li>
                <li>For layout validation rules, see the layout matching table</li>
            </ul>
        </td>
        <td rowspan="6">
                Axis validation:
            <ul>
                <li>65536 > B >= 0</li>
                <li>Q_N > 0</li>
                <li>KV_N > 0</li>
                <li>Q_S >= 0</li>
                <li>D = 128 or 256</li>
                <li>Q_N % KV_N == 0 and Q_N / KV_N > 0</li>
                <li>block_size must be within [64, 2048] and a multiple of 64</li>
                <li>block_num>=0</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>k</td>
        <td rowspan="2">
            <ul>
                <li>tensor_type supports float4_e2m1 and hifloat4</li>
                <li>The number of shape dimensions supports 4 and 5 (PA_BBND, PA_BNBD, PA_NZ)</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>v</td>
    </tr>
    <tr>
        <td>attn_out</td>
        <td>
            <ul>
                <li>tensor_type supports bfloat16 and float16</li>
                <li>The number of shape dimensions supports 3 (TND) and 4 (BSND, BNSD)</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>k_descale</td>
        <td rowspan="2">
            <ul>
                <li>tensor_type supports float8_e8m0 and hifloat4_scale</li>
                <li>The number of shape dimensions supports 4, 5, and 6 (PA_BBND, PA_BNBD, PA_NZ)</li>
            </ul>
        </td>
        <td rowspan="3">
            <ul>
                <li>When quant_mode=1 (A16C4_KV_MXFP4_SOFTMAX_FP32):</li>
                <li>
                    <ul>
                        <li>The data type of key and value is float4_e2m1</li>
                        <li>The data type of k_descale and v_descale must be float8_e8m0</li>
                        <li>k_descale shape:</li>
                        <ul>
                            <li>PA_BBND: (block_num, block_size, KV_N, D/32)</li>
                            <li>PA_BNBD: (block_num, KV_N, block_size, D/32)</li>
                            <li>PA_NZ: (block_num, KV_N, block_size/16, ceil(D/64), 16, 2)</li>
                        </ul>
                        <li>v_descale shape:</li>
                        <ul>
                            <li>PA_BBND: (block_num, KV_N, D, block_size/32)</li>
                            <li>PA_BNBD: (block_num, KV_N, D, block_size/32)</li>
                            <li>PA_NZ: (block_num, KV_N, D/16, ceil(block_size/64), 16, 2)</li>
                        </ul>
                    </ul>
                </li>
                <li>When quant_mode=2 (A16C4_KV_HIF4_SOFTMAX_FP32):</li>
                <li>
                    <ul>
                        <li>The data type of key and value is hifloat4</li>
                        <li>The data type of k_descale and v_descale must be hifloat4_scale</li>
                        <li>k_descale shape:</li>
                        <ul>
                            <li>PA_BBND: (block_num, block_size, KV_N, D/64)</li>
                            <li>PA_BNBD: (block_num, KV_N, block_size, D/64)</li>
                            <li>PA_NZ: (block_num, KV_N, block_size/16, ceil(D/64), 16)</li>
                        </ul>
                        <li>v_descale shape:</li>
                        <ul>
                            <li>PA_BBND: (block_num, KV_N, D, block_size/64)</li>
                            <li>PA_BNBD: (block_num, KV_N, D, block_size/64)</li>
                            <li>PA_NZ: (block_num, KV_N, D/16, ceil(block_size/64), 16)</li>
                        </ul>
                    </ul>
                </li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>v_descale</td>
    </tr>
    <tr>
        <td>quant_mode</td>
        <td>
            <ul>
                <li>data_type only supports int (Enum)</li>
                <li>Values 1 (A16C4_KV_MXFP4_SOFTMAX_FP32) and 2 (A16C4_KV_HIF4_SOFTMAX_FP32) are supported</li>
            </ul>
        </td>
        <td>None</td>
    </tr>
</tbody>
</table>




#### Layout Matching Table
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
    <th>layout_kv</th>
    <th>layout_attn_out</th>
    <th>layout_softmax_lse</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>BNSD</td>
        <td>
          PA_BBND
          PA_BNBD
          PA_NZ
        </td>
        <td>
          BNSD
        </td>
        <td>(B, Q_N, Q_S)</td>
    </tr>
    <tr>
        <td>BSND</td>
        <td>
          PA_BBND
          PA_BNBD
          PA_NZ
        </td>
        <td>BSND</td>
        <td>(B, Q_N, Q_S)</td>
    </tr>
    <tr>
        <td>TND</td>
        <td>
          PA_BBND
          PA_BNBD
          PA_NZ
        </td>
        <td>TND</td>
        <td>(Q_T, Q_N)</td>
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
            <th>Single-parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>metadata</td>
            <td>
                <ul>
                    <li>tensor_type only supports int32</li>
                    <li>This input is currently required. The operator reports an error if you omit it.</li>
                </ul>
            </td>
            <td>Optional parameter</td>
            <td>None</td>
            <td>When passed, it must be consistent with the result generated by mixed_quant_flash_attn_metadata</td>
        </tr>
    </tbody>
</table>

#### Mask Parameter Group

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
            <th>Single-parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>mask_mode</td>
            <td>
                <ul>
                    <li>data_type supports int (Enum)</li>
                    <li>The supported input range is only 0 (ALL), 3 (CAUSAL), and 4 (WINDOW), and the default value is 0 (ALL)</li>
                </ul>
            </td>
            <td>
                Optional input. The default value is 0.
            </td>
            <td rowspan="4">
                <ul>
                    <li>When mask_mode is 0 (ALL), win_left and win_right are not passed, and attn_mask is not supported</li>
                    <li>When mask_mode is 3 (CAUSAL), win_left and win_right are not passed, and the attn_mask matrix must be passed</li>
                    <li>When mask_mode is 4 (WINDOW), the attn_mask matrix must be passed</li>
                </ul>
            </td>
            <td rowspan="4">
                <ul>
                    <li>None</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>attn_mask</td>
            <td>
                <ul>
                    <li>tensor_type supports int8</li>
                    <li>The input is empty when omitted. If you pass it, the tensor shape must be (2048, 2048). Use a 2048*2048 lower triangular matrix with all diagonal elements set to 0.</li>
                </ul>
            </td>
            <td >Optional parameter</td>
        </tr>
        <tr>
            <td>win_left</td>
            <td rowspan="2">
                <ul>
                    <li>data_type supports int</li>
                    <li>When passed, the value must be >= -1</li>
                </ul>
            </td>
            <td rowspan="2">Optional parameter. The default value is -1, and -1 indicates positive infinity.</td>
        </tr>
        <tr>
            <td>win_right</td>
        </tr>
    </tbody>
</table>

#### SeqLens Parameter Group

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
            <th>Single-parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>seqused_q</td>
            <td rowspan="2">
                <ul>
                    <li>tensor_type supports int32</li>
                    <li>tensor_shape is (B,)</li>
                    <li>Only non-negative integers are supported</li>
                    <li>The value in seqused_q must be less than or equal to Q_S</li>
                </ul>
            </td>
            <td rowspan="1">Optional parameter</td>
            <td rowspan="6">
The sequence-length-related parameters are divided into 2 groups:
<ul>
<li>Q-side parameter group: seqused_q, max_seqlen_q, cu_seqlens_q</li>
<li>KV-side parameter group: seqused_kv, max_seqlen_kv</li>
</ul>

Constraints for non-TND scenarios:
<ul>
<li>In the Q-side parameter group, at least one of seqused_q and max_seqlen_q must be passed (both can also be passed)</li>
<li>cu_seqlens_q must not be passed</li>
</ul>
When max_seqlen_q and max_seqlen_kv are passed, they must equal the actual maximum sequence length; otherwise, the behavior is undefined.
</td>
            <td rowspan="2">None</td>
        </tr>
        <tr>
            <td>seqused_kv</td>
            <td rowspan="1">Required parameter*</td>
        </tr>
        <tr>
            <td>cu_seqlens_q</td>
            <td>
                <ul>
                    <li>tensor_type supports int32</li>
                    <li>tensor_shape is (B+1,)</li>
                    <li>The value only supports non-negative integers</li>
                    <li>The values must be in non-decreasing order. Each value must be greater than or equal to the preceding value. The first element is 0 and the last element equals Q_T.</li>
                </ul>
            </td>
            <td rowspan="4">Optional parameter</td>
            <td>
                <ul>
                    <li>When layout_q is TND, cu_seqlens_q must be passed</li>
                    <li>When layout_q is not TND, cu_seqlens_q is not supported</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>max_seqlen_q</td>
            <td rowspan="2">
                <ul>
                    <li>data_type supports int</li>
                    <li>The default value is -1.</li>
                </ul>
            </td>
            <td rowspan="1">
                <ul>
                    <li>In non-TND scenarios, at least one of seqused_q and max_seqlen_q must be passed</li>
                    <li>In non-TND scenarios, if seqused_q is not passed, max_seqlen_q must equal Q_S</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>max_seqlen_kv</td>
            <td>None</td>
        </tr>
    </tbody>
</table>

#### Paged Attention Parameter Group
For mixed_quant_flash_attn, the key and value inputs support only the PA_BBND/PA_BNBD/PA_NZ paged attention layouts. The required block_table parameter maps block indices for paged attention computation.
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
            <th>Single-parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>block_table</td>
            <td>
                <ul>
                    <li>tensor_type supports int32</li>
                    <li>When passed, tensor_shape is (B, max_block_num_per_seq)</li>
                    <li>The value can only be a positive integer</li>
                </ul>
            </td>
            <td>Optional parameter</td>
            <td>None</td>
            <td>
                <ul>
                    <li>Currently only the PA scenario is supported, and block_table must be passed in the PA scenario</li>
                    <li>In the PA scenario, seqused_kv must also be passed</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

#### Sinks Parameter Group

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
            <th>Single-parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>sinks</td>
            <td>
                <ul>
                    <li>tensor_type supports float32</li>
                    <li>tensor_shape is (Q_N,)</li>
                </ul>
            </td>
            <td> Optional parameter </td>
            <td> None </td>
            <td> None </td>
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
            <th>Single-parameter Validation</th>
            <th>Existence Validation</th>
            <th>Consistency Validation</th>
            <th>Feature Cross Validation</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>return_softmax_lse</td>
            <td>
                <ul>
                    <li>data_type only supports bool</li>
                </ul>
            </td>
            <td>Optional attribute. The default value is False.</td>
            <td rowspan="2">
                <ul>
                    <li>When return_softmax_lse is False, the output softmax_lse is empty</li>
                    <li>When return_softmax_lse is True, the output shape is shown in the layout matching table</li>
                </ul>
            </td>
            <td>None</td>
        </tr>
        <tr>
            <td>softmax_lse</td>
            <td>
                <ul>
                    <li>data_type only supports float32</li>
                </ul>
            </td>
            <td>None</td>
            <td>None</td>
        </tr>
    </tbody>
</table>

> Note: Parameters marked with * are required in the current scenario and do not imply that they are required in the operator definition.

## Examples

-   Sample call to mixed_quant_flash_attn_metadata followed by mixed_quant_flash_attn (BSND + PA_BBND)

    ```python
    import torch
    import torch_npu
    import cann_ops_transformer

    torch_npu.npu.set_device(0)

    q_dtype = torch.bfloat16
    B = 2
    Q_S = 16
    KV_S = 16
    Q_N = 8
    KV_N = 2
    D = 128
    block_size = 64
    num_blocks_per_seq = (KV_S + block_size - 1) // block_size
    block_num = B * num_blocks_per_seq

    q = torch.randn(B, Q_S, Q_N, D, dtype=q_dtype, device="npu")
    k = torch.randint(0, 256, (block_num, block_size, KV_N, D // 2), dtype=torch.uint8).npu()
    v = torch.randint(0, 256, (block_num, block_size, KV_N, D // 2), dtype=torch.uint8).npu()
    group_size = 32
    k_descale = torch.ones(block_num, block_size, KV_N, D // group_size, dtype=torch.float8_e8m0fnu).npu()
    v_descale = torch.ones(block_num, KV_N, D, block_size // group_size, dtype=torch.float8_e8m0fnu).npu()
    block_table = torch.arange(block_num, dtype=torch.int32).reshape(B, num_blocks_per_seq).npu()
    seqused_kv = torch.full((B,), KV_S, dtype=torch.int32).npu()

    metadata = torch.ops.cann_ops_transformer.mixed_quant_flash_attn_metadata(
        Q_N,
        KV_N,
        D,
        1,
        batch_size=B,
        seqused_kv=seqused_kv,
        max_seqlen_q=Q_S,
        max_seqlen_kv=KV_S,
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        layout_q="BSND",
        layout_kv="PA_BBND",
        layout_attn_out="BSND",
    )

    attn_out, softmax_lse = torch.ops.cann_ops_transformer.mixed_quant_flash_attn(
        q, k, v, k_descale, v_descale,
        block_table=block_table,
        seqused_kv=seqused_kv,
        metadata=metadata,
        quant_mode=1,
        softmax_scale=1.0 / (D ** 0.5),
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        max_seqlen_q=Q_S,
        max_seqlen_kv=KV_S,
        layout_q="BSND",
        layout_kv="PA_BBND",
        layout_attn_out="BSND",
        return_softmax_lse=False,
    )
    torch_npu.npu.synchronize()
    assert attn_out.shape == q.shape
    assert attn_out.dtype == q.dtype
    assert softmax_lse.shape == (0,)
    assert torch.isfinite(attn_out.float()).all().item()
    ```

-   Sample aclgraph call to mixed_quant_flash_attn_metadata followed by mixed_quant_flash_attn (BSND + PA_BBND)

    ```python
    import torch
    import torch_npu
    import cann_ops_transformer
    import torchair
    from torchair.configs.compiler_config import CompilerConfig

    torch_npu.npu.set_device(0)

    class MixedFlashAttnGraphNetwork(torch.nn.Module):
        def __init__(self):
            super(MixedFlashAttnGraphNetwork, self).__init__()

        def forward(
            self,
            q,
            k,
            v,
            k_descale,
            v_descale,
            block_table,
            cu_seqlens_q,
            seqused_q,
            seqused_kv,
            sinks,
            attn_mask,
            metadata,
            quant_compute_mode,
            softmax_scale,
            mask_mode,
            win_left,
            win_right,
            max_seqlen_q,
            max_seqlen_kv,
            layout_q,
            layout_kv,
            layout_attn_out,
            return_softmax_lse,
        ):
            attn_out, softmax_lse = torch.ops.cann_ops_transformer.mixed_quant_flash_attn(
                q,
                k,
                v,
                k_descale,
                v_descale,
                block_table=block_table,
                cu_seqlens_q=cu_seqlens_q,
                seqused_q=seqused_q,
                seqused_kv=seqused_kv,
                sinks=sinks,
                attn_mask=attn_mask,
                metadata=metadata,
                quant_mode=quant_compute_mode,
                softmax_scale=softmax_scale,
                mask_mode=mask_mode,
                win_left=win_left,
                win_right=win_right,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=max_seqlen_kv,
                layout_q=layout_q,
                layout_kv=layout_kv,
                layout_attn_out=layout_attn_out,
                return_softmax_lse=return_softmax_lse,
            )
            return attn_out, softmax_lse

    q_dtype = torch.bfloat16
    B = 2
    Q_S = 16
    KV_S = 16
    Q_N = 8
    KV_N = 2
    D = 128
    block_size = 64
    num_blocks_per_seq = (KV_S + block_size - 1) // block_size
    block_num = B * num_blocks_per_seq

    q = torch.randn(B, Q_S, Q_N, D, dtype=q_dtype, device="npu")
    k = torch.randint(0, 256, (block_num, block_size, KV_N, D // 2), dtype=torch.uint8).npu()
    v = torch.randint(0, 256, (block_num, block_size, KV_N, D // 2), dtype=torch.uint8).npu()
    group_size = 32
    k_descale = torch.ones(block_num, block_size, KV_N, D // group_size, dtype=torch.float8_e8m0fnu).npu()
    v_descale = torch.ones(block_num, KV_N, D, block_size // group_size, dtype=torch.float8_e8m0fnu).npu()
    block_table = torch.arange(block_num, dtype=torch.int32).reshape(B, num_blocks_per_seq).npu()

    cu_seqlens_q = None
    seqused_q = None
    seqused_kv = torch.full((B,), KV_S, dtype=torch.int32).npu()
    sinks = None
    attn_mask = None
    quant_mode = 1
    softmax_scale = 1.0 / (D ** 0.5)
    mask_mode = 0
    win_left = -1
    win_right = -1
    max_seqlen_q = Q_S
    max_seqlen_kv = KV_S
    layout_q = "BSND"
    layout_kv = "PA_BBND"
    layout_attn_out = "BSND"
    return_softmax_lse = False

    metadata = torch.ops.cann_ops_transformer.mixed_quant_flash_attn_metadata(
        Q_N,
        KV_N,
        D,
        quant_mode,
        batch_size=B,
        seqused_kv=seqused_kv,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        mask_mode=mask_mode,
        win_left=win_left,
        win_right=win_right,
        layout_q=layout_q,
        layout_kv=layout_kv,
        layout_attn_out=layout_attn_out,
    )

    torch._dynamo.reset()
    net = MixedFlashAttnGraphNetwork().npu()
    config = CompilerConfig()
    config.mode = "reduce-overhead"
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    graph_net = torch.compile(
        net, fullgraph=False, backend=npu_backend, dynamic=False
    )
    attn_out, softmax_lse = graph_net(
        q=q,
        k=k,
        v=v,
        k_descale=k_descale,
        v_descale=v_descale,
        block_table=block_table,
        cu_seqlens_q=cu_seqlens_q,
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
        sinks=sinks,
        attn_mask=attn_mask,
        metadata=metadata,
        quant_compute_mode=quant_mode,
        softmax_scale=softmax_scale,
        mask_mode=mask_mode,
        win_left=win_left,
        win_right=win_right,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_kv,
        layout_q=layout_q,
        layout_kv=layout_kv,
        layout_attn_out=layout_attn_out,
        return_softmax_lse=return_softmax_lse,
    )
    torch_npu.npu.synchronize()
    assert attn_out.shape == q.shape
    assert attn_out.dtype == q.dtype
    assert softmax_lse.shape == (0,)
    assert softmax_lse.dtype == torch.float32
    assert torch.isfinite(attn_out.float()).all().item()
    ```
