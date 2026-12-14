# engram_fused_weight

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:22:18.880Z pushedAt=2026-11-25T07:56:02.021Z nl=2 -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Not support
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Not support
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Not support
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Not support
<!-- end id7 -->

## Function

- **Description**:

  Engram gated weight fusion API. Multiplies two BF16/FP16 weights element-wise and outputs FP32 with precision promotion: `weight_fused = fp32(weight_hidden) * fp32(weight_embed)`.

- **Formula**: For each flattened element $i$ ($i = 0, 1, \dots, hcMult \times hiddenSize - 1$):

  $$
  y_i = \mathrm{float}(x1_i) \times \mathrm{float}(x2_i)
  $$

  The API first performs BF16/FP16 → FP32 precision promotion and then multiplies, ensuring FP32 precision.

## Prototype

```python
cann_ops_transformer.engram_fused_weight(weight_hidden, weight_embed) -> Tensor
```

## Parameters

<table style="undefined;table-layout: fixed; width:1200px"><colgroup>
<col style="width: 140px">
<col style="width: 100px">
<col style="width: 100px">
<col style="width: 480px">
<col style="width: 140px">
<col style="width: 240px">
</colgroup>
<thead>
<tr>
    <th>Parameter</th>
    <th>parameter type</th>
    <th>Optional/Mandatory</th>
    <th>Description</th>
    <th>data type</th>
    <th>Dimension (shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>weight_hidden</td>
        <td>Tensor</td>
        <td>Mandatory</td>
        <td>The first weight (q_weight) of the Engram gate. Corresponds to $x1_i$ in the corresponding formula.</td>
        <td>bfloat16, float16</td>
        <td>(hcMult, hiddenSize)</td>
    </tr>
    <tr>
        <td>weight_embed</td>
        <td>Tensor</td>
        <td>Mandatory</td>
        <td>The second weight (k_weight) of the Engram gate. Its shape and data type must be the same as weight_hidden. Corresponds to $x2_i$ in the corresponding formula.</td>
        <td>bfloat16, float16</td>
        <td>(hcMult, hiddenSize)</td>
    </tr>
    </tbody>
</table>

## Outputs

<table style="undefined;table-layout: fixed; width:1200px"><colgroup>
<col style="width: 140px">
<col style="width: 100px">
<col style="width: 100px">
<col style="width: 480px">
<col style="width: 140px">
<col style="width: 240px">
</colgroup>
<thead>
<tr>
    <th>Parameter</th>
    <th>parameter type</th>
    <th>Optional/Mandatory</th>
    <th>Description</th>
    <th>data type</th>
    <th>Dimension (shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>weight_fused</td>
        <td>Tensor</td>
        <td>Mandatory</td>
        <td>Fused weight, a newly allocated tensor. Its shape must be the same as the input. Corresponds to $y_i$ in the corresponding formula.</td>
        <td>float32</td>
        <td>(hcMult, hiddenSize)</td>
    </tr>
    </tbody>
</table>

> Description: hcMult indicates the number of residual streams (HC dimension size), and hiddenSize indicates the hidden layer dimension size.

## Constraints

- This API supports use in inference use cases (weights are static and usually precomputed offline once).
- This API supports calls in single-operator mode and graph mode.
- Parameter constraints: The shape and data type of the two inputs must be the same. Empty tensors are supported for inputs and outputs.
- Specification constraints:
  <!-- npu="950" id8 -->
  - <term>Ascend 950PR&950DT products</term>:
    - The input supports only 2D format, with shape (hcMult, hiddenSize).
    - The total number of elements (hcMult × hiddenSize) must satisfy 256-byte alignment.
  <!-- end id8 -->

## Deterministic Computation

Defaults to a deterministic implementation.

## Examples

- Single-operator mode call:

  ```python
  import torch
  import torch_npu
  from cann_ops_transformer.ops import engram_fused_weight

  torch_npu.npu.set_device(0)

  hcMult = 4
  hiddenSize = 5120

  weight_hidden = torch.randn(hcMult, hiddenSize, dtype=torch.bfloat16, device="npu")
  weight_embed = torch.randn(hcMult, hiddenSize, dtype=torch.bfloat16, device="npu")

  weight_fused = engram_fused_weight(weight_hidden, weight_embed)

  print(f"Output shape: {weight_fused.shape}")
  ```

- Graph mode call:

  ```python
  import torch
  import torch_npu
  import torchair
  from cann_ops_transformer.ops import engram_fused_weight

  torch_npu.npu.set_device(0)

  hcMult = 4
  hiddenSize = 5120

  class EngramFusedWeightModel(torch.nn.Module):
      def forward(self, weight_hidden, weight_embed):
          return engram_fused_weight(weight_hidden, weight_embed)

  model = EngramFusedWeightModel().npu()
  npu_backend = torchair.get_npu_backend()
  model = torch.compile(model, backend=npu_backend, dynamic=False)

  weight_hidden = torch.randn(hcMult, hiddenSize, dtype=torch.bfloat16, device="npu")
  weight_embed = torch.randn(hcMult, hiddenSize, dtype=torch.bfloat16, device="npu")

  weight_fused = model(weight_hidden, weight_embed)
  ```
