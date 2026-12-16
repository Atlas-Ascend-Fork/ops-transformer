# MoeTokenPermuteGrad

English | [简体中文](./README.md)

## Product Support

| Product                                                        | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                             |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×     |

<term>Ascend 960DT products</term> are currently supported through the [aclnnMoeTokenPermuteGrad](docs/aclnnMoeTokenPermuteGrad_en.md) API: when this API is called, the framework internally calls the [aclnnMoeInitRoutingV2Grad](../moe_init_routing_v2_grad/docs/aclnnMoeInitRoutingV2Grad_en.md) API instead, and the parameter mapping is described in the constraints below. The MoeTokenPermuteGrad operator itself is not registered for Ascend 960DT, so invocation in graph mode is not supported.

## Function Description

Operator function: Backward propagation computation of aclnnMoeTokenPermute.

Computation formula:
  $$
  inputGrad = permutedOutputGrad.indexSelect(0, sortedIndices)
  $$

  $$
  inputGrad = inputGrad.reshape(-1, numTopk, hiddenSize)
  $$

  $$
  inputGrad = inputGrad.sum(dim = 1)
  $$

## Parameter Description

  <table style="table-layout: auto; width: 100%">
  <thead>
    <tr>
      <th style="white-space: nowrap">Parameter Name</th>
      <th style="white-space: nowrap">Input/Output/Attribute</th>
      <th style="white-space: nowrap">Description</th>
      <th style="white-space: nowrap">Data Type</th>
      <th style="white-space: nowrap">Data Format</th>
    </tr>
  </thead>
 <tbody>
  <tr>
   <td>permuted_output_grad</td>
   <td>Input</td>
   <td>Gradient of the forward output permutedTokens, corresponding to `permutedOutputGrad` in the formula.</td>
   <td>BFLOAT16, FLOAT16, FLOAT32</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>sorted_indices</td>
   <td>Input</td>
   <td>Sorted index values, corresponding to `sortedIndices` in the formula.</td>
   <td>INT32</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>num_topk</td>
   <td>Attribute</td>
   <td>Number of selected experts, corresponding to `numTopk` in the formula.</td>
   <td>INT</td>
   <td>-</td>
  </tr>
  <tr>
   <td>padded_mode</td>
   <td>Optional attribute</td>
   <td>Switch of the pad mode. The default value is `false`.</td>
   <td>BOOL</td>
   <td>-</td>
  </tr>
  <tr>
   <td>input_grad</td>
   <td>Output</td>
   <td>Gradient of the output tokens, corresponding to `inputGrad` in the formula.</td>
   <td>BFLOAT16, FLOAT16, FLOAT32</td>
   <td>ND</td>
  </tr>
 </tbody></table>

## Constraints

- The data types of permuted_output_grad and input_grad must be the same.
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: num_topk <= 512.
- <term>Ascend 960DT products</term> and <term>Ascend 950PR&950DT products</term>:
  When this API is called, the framework internally calls the [aclnnMoeInitRoutingV2Grad](../moe_init_routing_v2_grad/docs/aclnnMoeInitRoutingV2Grad_en.md) API instead. If a parameter error message is displayed, refer to the following parameter mapping (the names in parentheses are the parameter names of the aclnnMoeTokenPermuteGrad API):
  - The `permuted_output_grad` (permutedOutputGrad) input is equivalent to the gradExpandedX input of the aclnnMoeInitRoutingV2Grad API.
  - The `sorted_indices` (sortedIndices) input is equivalent to the expandedRowIdx input of the aclnnMoeInitRoutingV2Grad API.
  - The `num_topk` (numTopk) input is equivalent to the topK input of the aclnnMoeInitRoutingV2Grad API.
  - `padded_mode` (paddedMode) supports only false, which maps to dropPadMode = 0 of the aclnnMoeInitRoutingV2Grad API.
  - The `input_grad` (out) output is equivalent to the out output of the aclnnMoeInitRoutingV2Grad API.

## Calling Instructions

| Invocation Method  | Sample Code                                  | Description                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| aclnn API | [test_aclnn_moe_token_permute_grad.cpp](examples/test_aclnn_moe_token_permute_grad.cpp) | Invoke the MoeTokenPermuteGrad operator through the [aclnnMoeTokenPermuteGrad](docs/aclnnMoeTokenPermuteGrad_en.md) API. |
