# MoeTokenPermute

English | [简体中文](./README.md)

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT products</term>   |     √    |
|  <term>Atlas A3 products</term>   |     √    |
|  <term>Atlas A2 products</term>     |     √    |
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |

## Function Description

- **Operator function**: Performs the permute computation of MoE. This operator broadcasts and sorts tokens by the index indices.
- **Computation formula**:
  - When paddedMode is `false`

    $$
    sortedIndicesFirst=argSort(indices)
    $$

    $$
    sortedIndicesOut=argSort(sortedIndicesFirst)
    $$

    $$
    permuteTokensOut[sortedIndicesOut[i]]=tokens[i//topK]
    $$

  - When paddedMode is `true`

    $$
    permuteTokensOut[i]=tokens[Indices[i]]
    $$

    $$
    sortedIndicesOut=indices
    $$

## Parameters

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
      <td>tokens</td>
      <td>Input</td>
      <td>Input tokens, corresponding to `tokens` in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32, INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>Input</td>
      <td>Input indices, corresponding to `Indices` in the formula. When the data type of tokens is INT8, the value range is `[0, 10240)`.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>numOutTokens</td>
      <td>Attribute</td>
      <td>Number of valid output tokens. When set to 0, no token is deleted. When not 0, tokens sorted by indices are sliced by numOutTokens, and the part exceeding numOutTokens is discarded. When it is a negative number, it is processed as a negative slice index.</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>paddedMode</td>
      <td>Attribute</td>
      <td>When paddedMode is true, indices has been padded to represent the token indices selected by each expert, and indices is not sorted in this case. Currently, only paddedMode=false is supported.</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>permuteTokensOut</td>
      <td>Output</td>
      <td>Tokens expanded and sorted by indices, corresponding to `permuteTokensOut` in the formula.</td>
      <td>FLOAT16, BFLOAT16, FLOAT32, INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>sortedIndicesOut</td>
      <td>Output</td>
      <td>Mapping between permuteTokensOut and tokens, corresponding to `sortedIndicesOut` in the formula.</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>

  </tbody></table>

## Constraints

- indices requires that the number of elements be less than `16777215` and the values be greater than or equal to `0` and less than `16777215`. When `aclnnMoeTokenPermute` is called on Ascend 950 and the data type of tokens is INT8, indices indicates the expert ID, and the value range is `[0, 10240)`.
- When `aclnnMoeTokenPermute` is called, tokens must have at least 2 dimensions, and indices must be 1D or 2D.
- When `aclnnMoeTokenPermuteV2` is called, tokens must be 2D, and indices must be 1D or 2D.
- paddedMode `true` is not supported.
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: topK must be less than or equal to 512.
- <term>Ascend 950PR&950DT products</term>:
  - **Non-INT8 path**: When this API is called, the framework internally calls the [aclnnMoeInitRoutingV2](../moe_init_routing_v2/docs/aclnnMoeInitRoutingV2_en.md) API instead. If a parameter error message is displayed, refer to the following parameter mapping:
    - The tokens input is equivalent to the x input of the aclnnMoeInitRoutingV2 API.
    - The indices input is equivalent to the expertIdx input of the aclnnMoeInitRoutingV2 API.
    - numOutTokens is converted into the effective row count as defined in the API document and then passed as the activeNum input of the aclnnMoeInitRoutingV2 API. When the converted row count is 0, aclnnMoeInitRoutingV2 is called with all rows and permuteTokensOut is not written back.
    - The paddedMode input is equivalent to the dropPadMode input of the aclnnMoeInitRoutingV2 API.
    - The permuteTokensOut output is equivalent to the expandedXOut output of the aclnnMoeInitRoutingV2 API.
    - The sortedIndicesOut output is equivalent to the expandedRowIdxOut output of the aclnnMoeInitRoutingV2 API.
  - **INT8 path**: When the data type of tokens is INT8, the framework internally calls the [aclnnMoeInitRoutingV3](../moe_init_routing_v3/docs/aclnnMoeInitRoutingV3_en.md) API instead (non-quantized mode). The parameter mapping is as follows:
    - The tokens input is equivalent to the x input of the aclnnMoeInitRoutingV3 API.
    - The indices input is equivalent to the expertIdx input of the aclnnMoeInitRoutingV3 API (internally cast to INT32).
    - The activeNum input of the aclnnMoeInitRoutingV3 API is the number of elements in indices; numOutTokens is not passed to aclnnMoeInitRoutingV3.
    - The permuteTokensOut output is taken from the expandedXOut output of the aclnnMoeInitRoutingV3 API and sliced to the row count converted from numOutTokens before being written back.
    - The sortedIndicesOut output is taken from the expandedRowIdxOut output of the aclnnMoeInitRoutingV3 API (full length: number of rows of tokens * topK).
    - The expandedScale and expertTokensCount produced internally by aclnnMoeInitRoutingV3 are intermediate results and are not exposed to the caller.
  - **V2 quantization path**: When the [aclnnMoeTokenPermuteV2](docs/aclnnMoeTokenPermuteV2_en.md) API is called, the framework also internally calls the aclnnMoeInitRoutingV3 API. The parameter mapping is as follows:
    - The quantMode input is equivalent to the quantMode input of the aclnnMoeInitRoutingV3 API.
    - The permuteTokensOut and sortedIndicesOut outputs are taken from the expandedX and expandedRowIdx outputs of the aclnnMoeInitRoutingV3 API and sliced to the user-declared shapes before being written back.
    - The expandedScaleOut output is taken from the expandedScale output of the aclnnMoeInitRoutingV3 API, and its shape is determined by quantMode: [M, AlignUp(CeilDiv(H, 32), 2)] when quantMode is 2 or 3 (MXFP8), and [M, CeilDiv(H, 64), 2] when quantMode is 9 (MXFP4), where M is the number of rows of permuteTokensOut and H is the hidden size. In non-quantized mode (quantMode is -1), expandedScaleOut is not written back; pass an empty Tensor with shape [0].

## Invocation

| Invocation Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_moe_token_permute](examples/test_aclnn_moe_token_permute.cpp) | Invoke the MoeTokenPermute operator through the [aclnnMoeTokenPermute](docs/aclnnMoeTokenPermute_en.md) API. |
| PyTorch API | - | Invoke the moe_token_permute operator through the [moe_token_permute](docs/torchapi_moe_token_permute_en.md) API. |
