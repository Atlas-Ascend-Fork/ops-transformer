# engram_gate

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-03T09:43:18.405Z -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Not supported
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

## Function

Performs the Engram residual gating forward computation. It computes the gate value based on the residual features, Key, and the fused weight, and writes the shared Value into the residual stream. For the formula, see [EngramGate](../README_en.md#description).

## Prototype

```python
cann_ops_transformer.engram_gate(
    hidden_states,
    kv,
    weight_fused,
    eps=1e-6,
    clamp_value=1e-6,
    save_for_backward=True
) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]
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
    <th>Parameter Type</th>
    <th>Optional/Required</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Dimension (shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>hidden_states</td>
        <td>Tensor</td>
        <td>required</td>
        <td>Residual features. Both Eager and TorchAir graph modes support non-contiguous Tensors, which the framework converts to contiguous Tensors before execution.</td>
        <td>float16, bfloat16</td>
        <td>(T, 4, D)</td>
    </tr>
    <tr>
        <td>kv</td>
        <td>Tensor</td>
        <td>required</td>
        <td>Stores four groups of Key and one group of shared Value in sequence. The data type must be consistent with that of hidden_states. Both Eager and TorchAir graph modes support non-contiguous Tensors, which the framework converts to contiguous Tensors before execution.</td>
        <td>float16, bfloat16</td>
        <td>(T, 5×D)</td>
    </tr>
    <tr>
        <td>weight_fused</td>
        <td>Tensor</td>
        <td>required</td>
        <td>Fused weight. Both Eager and TorchAir graph modes support non-contiguous Tensors, which the framework converts to contiguous Tensors before execution.</td>
        <td>float32</td>
        <td>(4, D)</td>
    </tr>
    <tr>
        <td>eps</td>
        <td>float</td>
        <td>optional</td>
        <td>Parameter for preventing division by zero in the RMS computation. It must be a finite positive number. The default value is 1e-6.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>clamp_value</td>
        <td>float</td>
        <td>optional</td>
        <td>Lower bound of the magnitude before the signed square root. It must be a finite positive number. The default value is 1e-6.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>save_for_backward</td>
        <td>bool</td>
        <td>optional</td>
        <td>Whether to return the four intermediate results required for the backward computation. The default value is True.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    </tbody>
</table>

## Outputs

Returns a tuple that contains five items:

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
    <th>Parameter Type</th>
    <th>Optional/Required</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Dimension (shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>output</td>
        <td>Tensor</td>
        <td>required</td>
        <td>Gated residual output. The data type is the same as that of hidden_states.</td>
        <td>float16, bfloat16</td>
        <td>(T, 4, D)</td>
    </tr>
    <tr>
        <td>dot</td>
        <td>Optional[Tensor]</td>
        <td>optional</td>
        <td>Unnormalized weighted dot product. None is returned when save_for_backward is False.</td>
        <td>float32</td>
        <td>(T, 4)</td>
    </tr>
    <tr>
        <td>gate_score</td>
        <td>Optional[Tensor]</td>
        <td>optional</td>
        <td>Gate value. None is returned when save_for_backward is False.</td>
        <td>float32</td>
        <td>(T, 4)</td>
    </tr>
    <tr>
        <td>rstd_x</td>
        <td>Optional[Tensor]</td>
        <td>optional</td>
        <td>Reciprocal of RMS computed from hidden_states along the D axis. None is returned when save_for_backward is False.</td>
        <td>float32</td>
        <td>(T, 4)</td>
    </tr>
    <tr>
        <td>rstd_k</td>
        <td>Optional[Tensor]</td>
        <td>optional</td>
        <td>Reciprocal of RMS computed from Key along the D axis. None is returned when save_for_backward is False.</td>
        <td>float32</td>
        <td>(T, 4)</td>
    </tr>
    </tbody>
</table>

## Constraints

- This API supports single-operator mode and graph mode invocation.
- Parameter constraints: hidden_states and kv can be empty Tensors only when T=0. All inputs must always meet the corresponding dimension specifications, and weight_fused must be a non-empty Tensor.
- Specification constraints:
  <!-- npu="950" id8 -->
  - <term>Ascend 950PR&950DT products</term>:
    - T is greater than or equal to 0. hidden_states supports only the 3-dimensional format with the shape (T, 4, D).
    - kv supports only the 2-dimensional format with the shape (T, 5×D).
    - weight_fused supports only the 2-dimensional format with the shape (4, D).
    - D must be a positive integer multiple of 64.
  <!-- end id8 -->
- hidden_states, kv, and weight_fused must be on the same NPU device.
- Both Eager and TorchAir graph modes support non-contiguous inputs, which the framework converts to contiguous Tensors before execution.
- The same block of device memory used by both the input and the output is not supported, and in-place update is not supported.

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

```python
import torch
import torch_npu
from cann_ops_transformer.ops import engram_gate

torch_npu.npu.set_device(0)

t, h, d = 2, 4, 64
hidden_states = torch.randn((t, h, d), dtype=torch.float16, device="npu")
kv = torch.randn((t, (h + 1) * d), dtype=torch.float16, device="npu")
weight_fused = torch.randn((h, d), dtype=torch.float32, device="npu")

output, dot, gate_score, rstd_x, rstd_k = engram_gate(
    hidden_states,
    kv,
    weight_fused,
)
```
