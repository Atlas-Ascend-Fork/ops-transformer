# MixedQuantFlashAttnMetadata

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| :--- | :---: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | × |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function Description

- Operator function: MixedQuantFlashAttnMetadata is the preceding operator of MixedQuantFlashAttn and generates a load-balanced task partitioning scheme for subsequent Attention computation. This operator does not perform the actual Attention computation. Instead, it computes on the AI CPU the start and end ranges of the Attention computation that each AI Core should process based on the input parameters, maximizing the utilization of computing resources and avoiding load imbalance between Cores.

## Parameter Description

<table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 180px">
  <col style="width: 140px">
  <col style="width: 630px">
  <col style="width: 110px">
  <col style="width: 90px">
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
    <td>cu_seqlens_q</td>
    <td>Optional input</td>
    <td>Represents the valid Sequence Length of <em>Q</em> in different batches, with shape (B+1, ). The default value is None.</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>seqused_q</td>
    <td>Optional input</td>
    <td>Represents the Sequence Length of <em>Q</em> that actually participates in the computation in each batch, with shape (B, ). The default value is None.</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>seqused_kv</td>
    <td>Optional input</td>
    <td>Represents the Sequence Length of <em>K</em> and <em>V</em> that actually participates in the computation in each batch, with shape (B, ). Currently only PA scenarios are supported, so this input is mandatory.</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>num_heads_q</td>
    <td>Attribute</td>
    <td>Represents the number of heads of <em>Q</em>.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>num_heads_kv</td>
    <td>Attribute</td>
    <td>Represents the number of heads of <em>K</em> and <em>V</em>.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>head_dim</td>
    <td>Attribute</td>
    <td>Represents the dimension of the attention head. Currently only 128 or 256 is supported.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>quant_mode</td>
    <td>Attribute</td>
    <td>Represents the quantization mode. Supports A16C4_KV_MXFP4_SOFTMAX_FP32 (MXFP4) and A16C4_KV_HIF4_SOFTMAX_FP32 (HiFP4).</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>batch_size</td>
    <td>Optional attribute</td>
    <td>Represents the number of batches, with valid range [0, 65536). The default value is None.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>max_seqlen_q</td>
    <td>Optional attribute</td>
    <td>Represents the maximum Sequence Length of <em>Q</em>, with valid range [-1, INT32_MAX]. The default value is -1.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>max_seqlen_kv</td>
    <td>Optional attribute</td>
    <td>Represents the maximum Sequence Length of <em>K</em> and <em>V</em>, with valid range [-1, INT32_MAX]. The default value is -1.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>mask_mode</td>
    <td>Optional attribute</td>
    <td>Represents the mask mode for computation between <em>Q</em> and <em>K</em>/<em>V</em>. Currently supports 0 (NO_MASK), 3 (CAUSAL), and 4 (SLIDING_WINDOW). The default value is 0.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>win_left</td>
    <td>Optional attribute</td>
    <td>Represents the number of past tokens computed for <em>Q</em>, with valid range [-1, INT32_MAX]. -1 indicates infinity. The default value is -1.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>win_right</td>
    <td>Optional attribute</td>
    <td>Represents the number of future tokens computed for <em>Q</em>, with valid range [-1, INT32_MAX]. -1 indicates infinity. The default value is -1.</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>layout_q</td>
    <td>Optional attribute</td>
    <td>Represents the layout format of <em>Q</em>. Supports BSND, BNSD, and TND. The default value is BSND.</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>layout_kv</td>
    <td>Optional attribute</td>
    <td>Represents the layout format of <em>K</em> and <em>V</em>. Supports PA_BBND, PA_BNBD, and PA_NZ. The default value is PA_BBND.</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>layout_attn_out</td>
    <td>Optional attribute</td>
    <td>Represents the layout format of output attn_out. Supports BSND, BNSD, and TND. The default value is BSND.</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>metadata</td>
    <td>Output</td>
    <td>Represents the load-balancing result output, with shape (ceil(((AIC + AIV) × B × KV_N + 1) × 16 / 4096) × 4096, ).</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
</tbody>
</table>

Note: In the table above, B denotes the batch size (corresponding to batch_size), KV_N denotes the number of K/V heads (corresponding to num_heads_kv), AIC and AIV denote the available AI Core and AI Vector core counts on the current stream, respectively, and ceil denotes ceiling.

## Constraints

MixedQuantFlashAttnMetadata must be used together with MixedQuantFlashAttn, and their input parameters must be consistent; otherwise, the behavior is undefined. For detailed constraints, see [Constraints](../mixed_quant_flash_attn/docs/torchapi_mixed_quant_flash_attn_en.md#constraints) in the PyTorch API document.

## Invocation Description

- <term>Ascend 960DT products</term>:

  | Invocation Mode | Sample Code | Description |
  | ---------- | -------- | --------------------------------------------- |
  | PyTorch API | [Examples](../mixed_quant_flash_attn/docs/torchapi_mixed_quant_flash_attn_en.md#examples) | Calls the MixedQuantFlashAttnMetadata operator through the [mixed_quant_flash_attn_metadata](../mixed_quant_flash_attn/docs/torchapi_mixed_quant_flash_attn_en.md) API. |

## References

- Paired main operator: [MixedQuantFlashAttn](../mixed_quant_flash_attn/README_en.md)
- [torchapi API document](../mixed_quant_flash_attn/docs/torchapi_mixed_quant_flash_attn_en.md)
- Load balancing common component: [section_stream_k](../common/op_kernel/load_balance/section_stream_k/)
