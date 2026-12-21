# MoeInitRoutingV2Grad

English | [简体中文](./README.md)

## Product Support

|Product          |  Supported  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT products</term>   |     √    |
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Functional Description

- **Operator function**: Backpropagation of [aclnnMoeInitRoutingV2](../moe_init_routing_v2/docs/aclnnMoeInitRoutingV2_en.md), which performs the weighted summation of tokens.
- **Computation formula**: Each token has `topK` routing indices. Output row `i` is the sum of the gradients for these routes.

  $$
  gradX_i = \sum_{t=0}^{topK-1} G(expandedRowIdx[i * topK + t])
  $$

  Let `r` be a routing index and `G(r)` the gradient vector contributed by that route.

  - Dropless (`dropPadMode=0`, `activeNum=0`): Use `gradExpandedX[r]`.
  - Active (`dropPadMode=0`, `activeNum>0`): Use `gradExpandedX[r]` only if `0 <= r < activeNum`. If `r >= activeNum`, the route contributes a zero vector.
  - DropPad (`dropPadMode=1`): Reshape `gradExpandedX` from `[E, C, H]` to `[E*C, H]`. If `r = -1`, the route is dropped and contributes a zero vector. Otherwise, use row `r` of the reshaped tensor.

In DropPad mode, if `topK=2` and a token has routing indices `[0, -1]`, the second route is dropped. The gradient for that token equals row 0 of the flattened `gradExpandedX`.

## Parameter Description

  <table style="table-layout: auto; width: 100%">
  <thead>
    <tr>
      <th style="white-space: nowrap">Parameter</th>
      <th style="white-space: nowrap">Input/Output/Attribute</th>
      <th style="white-space: nowrap">Description</th>
      <th style="white-space: nowrap">Data Type</th>
      <th style="white-space: nowrap">Data Format</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>gradExpandedX</td>
      <td>Input</td>
      <td>Target tensor after routing, corresponding to `gradExpandedX` in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>expandedRowIdx</td>
      <td>Input</td>
      <td>Index of tokens sorted in expert order, corresponding to `expandedRowIdx` in the formula.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>topK</td>
      <td>Attribute</td>
      <td>Value of topk, corresponding to `topK` in the formula.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dropPadMode</td>
      <td>Attribute</td>
      <td>Set to 0 for Dropless or 1 for DropPad.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activeNum</td>
      <td>Attribute</td>
      <td>Applies only when dropPadMode is 0. A value of 0 disables truncation. A positive value specifies the number of active rows.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>Output</td>
      <td>Output of the routing backward calculation, corresponding to `gradX` in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## Constraints

  None.

## Calling Instructions

| Calling Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn interface  | [test_aclnn_moe_init_routing_v2_grad](examples/test_aclnn_moe_init_routing_v2_grad.cpp) | Calls the MoeInitRoutingV2Grad operator through the [aclnnMoeInitRoutingV2Grad](docs/aclnnMoeInitRoutingV2Grad_en.md) interface. |
| PyTorch API | - | Calls the moe_init_routing_grad operator through the [moe_init_routing_grad](docs/torchapi_moe_init_routing_grad_en.md) interface. |
