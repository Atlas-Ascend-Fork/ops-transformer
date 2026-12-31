# MixedQuantFlashAttn

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
|:-----|:--------:|
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | × |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

For the quantization modes supported by each product, see [Function Description](#function-description). For parameters and constraints, see the [API document](./docs/torchapi_mixed_quant_flash_attn_en.md).

## Function Description

- Operator function: Implements mixed-quantization self-attention computation based on the FlashAttention algorithm. The operator does not work standalone and must be used with mixed_quant_flash_attn_metadata. The metadata performs core scheduling and encodes the task range of each core. The main operator executes computation according to the metadata. The input parameters of the two operators must be consistent; otherwise, the behavior is undefined.

- Quantization modes by product:
  - <term>Ascend 960DT products</term>: MXFP4 (A16C4_KV_MXFP4_SOFTMAX_FP32) and HiFP4 (A16C4_KV_HIF4_SOFTMAX_FP32). Q remains unquantized in FLOAT16 or BFLOAT16, K/V use 4-bit quantized storage, and the softmax intermediate uses FLOAT32.

- Computation formula:

  In the dequantization stage, Q keeps its original precision and K/V are converted to the compute domain:

  $$
  K_{fp} = K_{quant} \times k\_descale,\quad V_{fp} = V_{quant} \times v\_descale
  $$

  In the attention computation stage:

  $$
  Attention(Q, K_{fp}, V_{fp}) = Softmax(softmax\_scale \cdot Q K_{fp}^{T} + mask) V_{fp}
  $$

  When $softmax\_scale$ is omitted in the Torch API, it defaults to $1.0$. $Q \in (Q_S, Q_N, D)$, $K, V \in (KV_S, KV_N, D)$, and $D$ is the head dim. The FlashAttention algorithm computes the $Q_S \times KV_S$ attention matrix in blocks (tiles). This avoids materializing the full attention matrix and reduces the memory complexity from $O(Q_S \cdot KV_S)$ to $O(tile_M \cdot tile_N)$. Here $tile_M$ and $tile_N$ are the block sizes along the Q and KV directions, respectively.

Symbol description:

| Symbol | Description |
|:-----|:-----|
| B | batch size |
| Q_S, Q_N, Q_T | Sequence length and number of heads of Q, and the total number of tokens after variable-length concatenation (TND) |
| KV_S, KV_N | Sequence length and number of heads of KV |
| D | Head dimension of Q/K/V, currently 128 or 256 |
| g | Q_N / KV_N, that is, the number of Q heads shared by each KV head |
| Q direction, KV direction | Row and column directions of the attention matrix, which correspond to the splitting directions of tile_M and tile_N |
| mask | Attention mask term determined by mask_mode, win_left, win_right, and attn_mask |

- Quantization modes:

| quant_mode | K/V quantization granularity and scales |
|:-----------|:------------------|
| A16C4_KV_MXFP4_SOFTMAX_FP32 | MXFP4 (FLOAT4_E2M1), block quantization; FLOAT8_E8M0 scales, one group per 32 elements |
| A16C4_KV_HIF4_SOFTMAX_FP32 | HiFP4 (HIFLOAT4), block quantization; HIFLOAT4_SCALE scales, one group per 64 elements |

- Supported scope:

| Capability | Value | Description |
|:-----|:-----|:-----|
| layout_q / layout_attn_out | BSND, BNSD, and TND | Arrangement of the input and output; layout_attn_out must match layout_q |
| layout_kv | PA_BBND, PA_BNBD, and PA_NZ | Paged KV only; see [Constraints](#constraints) for details |
| mask_mode | 0 (NO_MASK), 3 (CAUSAL), and 4 (SLIDING_WINDOW) | See [Parameter Description](#parameter-description) and [Constraints](#constraints) for mask and window parameters |
| sinks | Optional | When provided, sinks contributes to the maximum and sum used to compute the softmax denominator |
| return_softmax_lse | Optional | Outputs the log-sum-exp of each row |
| Quantized data types | MXFP4 and HiFP4 | Determined by quant_mode |

- Prerequisite: Before you call this operator, you must call mixed_quant_flash_attn_metadata to generate metadata and pass it in. The metadata records the task partitioning result of AICore/AIVCore. In variable-length scenarios with the TND layout or with seqused_q/seqused_kv passed in, the metadata also carries per-batch scheduling information.

## Parameter Description

<table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 180px">
  <col style="width: 140px">
  <col style="width: 530px">
  <col style="width: 220px">
  <col style="width: 80px">
</colgroup>
<thead>
  <tr>
    <th>Parameter Name</th>
    <th>Input/Output/Attribute</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Data Format</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>q</td>
    <td>Input</td>
    <td><em>Q</em> in the formula.</td>
    <td>BFLOAT16, FLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>k</td>
    <td>Input</td>
    <td><em>K</em> in the formula.</td>
    <td>FLOAT4_E2M1, HIFLOAT4</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>v</td>
    <td>Input</td>
    <td><em>V</em> in the formula.</td>
    <td>FLOAT4_E2M1, HIFLOAT4</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>k_descale</td>
    <td>Input</td>
    <td>Dequantization scaling factor of <em>K</em>.</td>
    <td>FLOAT8_E8M0, HIFLOAT4_SCALE</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>v_descale</td>
    <td>Input</td>
    <td>Dequantization scaling factor of <em>V</em>.</td>
    <td>FLOAT8_E8M0, HIFLOAT4_SCALE</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>block_table</td>
    <td>Optional input</td>
    <td>Block index mapping used in blocked attention computation. Currently only the PA scenario is supported, and it is required.</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>cu_seqlens_q</td>
    <td>Optional input</td>
    <td>Cumulative sequence length of <em>Q</em>, used to handle variable-length sequences. The first element must be 0. Configurable only when layout_q is TND. Defaults to None.</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>seqused_q</td>
    <td>Optional input</td>
    <td>Specifies the actual sequence length of <em>Q</em> used in each batch, truncating redundant computation. Defaults to None.</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>seqused_kv</td>
    <td>Optional input</td>
    <td>Specifies the actual sequence length of <em>K</em> and <em>V</em> used in each batch, truncating redundant computation. Mandatory in the PA scenario.</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>sinks</td>
    <td>Optional input</td>
    <td>Indicates that learnable "Sink Tokens" absorb the Attention Score. Defaults to None.</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>attn_mask</td>
    <td>Optional input</td>
    <td>Attention mask matrix. Defaults to None.</td>
    <td>INT8</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>metadata</td>
    <td>Optional input</td>
    <td>Task splitting result generated by mixed_quant_flash_attn_metadata. Mandatory in the current version.</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>quant_mode</td>
    <td>Attribute</td>
    <td>Quantization mode. Supports A16C4_KV_MXFP4_SOFTMAX_FP32 (MXFP4) and A16C4_KV_HIF4_SOFTMAX_FP32 (HiFP4).</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>softmax_scale</td>
    <td>Optional attribute</td>
    <td>Explicitly sets the scaling factor to override the default computation. The default value is 1.0.</td>
    <td>FLOAT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>mask_mode</td>
    <td>Optional attribute</td>
    <td>Mask mode. 0 (NO_MASK) is full attention, 3 (CAUSAL) is causal attention, and 4 (SLIDING_WINDOW) is Window mode. Defaults to 0.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>win_left</td>
    <td>Optional attribute</td>
    <td>Left boundary of the window, with valid range [-1, INT32_MAX]. Defaults to -1, meaning unbounded on this side in Window mode. Must be -1 in modes 0 and 3.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>win_right</td>
    <td>Optional attribute</td>
    <td>Right boundary of the window, with valid range [-1, INT32_MAX]. Defaults to -1, meaning unbounded on this side in Window mode. Must be -1 in modes 0 and 3.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>max_seqlen_q</td>
    <td>Optional attribute</td>
    <td>Specifies the upper limit of the <em>Q</em> sequence length, with valid range [-1, INT32_MAX]. Defaults to -1. Pass it to pursue optimal performance.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>max_seqlen_kv</td>
    <td>Optional attribute</td>
    <td>Specifies the upper limit of the <em>K</em> and <em>V</em> sequence lengths, with valid range [-1, INT32_MAX]. Defaults to -1. Pass it to pursue optimal performance.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>layout_q</td>
    <td>Optional attribute</td>
    <td>Layout of the input <em>Q</em> tensor. Supports BSND, BNSD, and TND. The default is BSND.</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>layout_kv</td>
    <td>Optional attribute</td>
    <td>Layout of the input <em>K</em> and <em>V</em> tensors. Supports PA_BBND, PA_BNBD, and PA_NZ. The default is PA_BBND.</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>layout_attn_out</td>
    <td>Optional attribute</td>
    <td>Layout of the attention output. Supports BSND, BNSD, and TND. The default is BSND, and it must match layout_q.</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>return_softmax_lse</td>
    <td>Optional attribute</td>
    <td>Whether to obtain the LSE result of softmax. Defaults to False.</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>attn_out</td>
    <td>Output</td>
    <td>Computation output of mixed_quant_flash_attn.</td>
    <td>BFLOAT16, FLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>softmax_lse</td>
    <td>Optional output</td>
    <td>LSE result of softmax.</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
</tbody>
</table>

## Constraints

For single-parameter constraints, existence constraints, consistency constraints, and feature cross constraints of this operator, see [Constraints](./docs/torchapi_mixed_quant_flash_attn_en.md#constraints) in the PyTorch API document.

## Invocation Description

- <term>Ascend 960DT products</term>:

  | Invocation Mode | Sample Code | Description |
  | ---------- | -------- | --------------------------------------------- |
  | PyTorch API | [Examples](./docs/torchapi_mixed_quant_flash_attn_en.md#examples) | Calls the MixedQuantFlashAttn operator through the [mixed_quant_flash_attn](./docs/torchapi_mixed_quant_flash_attn_en.md) API. |

## References

- [torchapi API document](./docs/torchapi_mixed_quant_flash_attn_en.md)
- Paired operator: [MixedQuantFlashAttnMetadata](../mixed_quant_flash_attn_metadata/README_en.md) (core scheduling and metadata encoding)
- Load balancing common component: [section_stream_k](../common/op_kernel/load_balance/section_stream_k/)
