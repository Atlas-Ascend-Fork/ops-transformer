# aclnnMoeFinalizeRoutingV5

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-03T09:43:18.405Z -->

## Applicable Products

<!-- npu="960" id11 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id11 -->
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
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- **API function**: In MoE computation, it finally processes and merges the output of the MoE FFN. Compared with [aclnnMoeFinalizeRoutingV4](aclnnMoeFinalizeRoutingV4_en.md), this API adds expandedXScaleOptional for passing the dequantization coefficients of expandedX.

- **Formula**:

When the input is FLOAT16, BFLOAT16, or FLOAT32:

$$
\begin{aligned} &\mathrm{expertId} = \mathrm{expertIdx}[i,k] \\ &\text{if } \mathrm{expertId} \in \mathrm{zero\_expert\_range}:\\&\quad \text{skip}; \\&\text{elif } \mathrm{expertId} \in \mathrm{copy\_expert\_range}: \\ &\quad x = x[i] \\ &\quad \mathrm{out}(i, j) = x1_{i, j} + x2_{i, j} + \sum_{k=1}^{K}\mathrm{scales}_{i,k} \cdot \left(x + \mathrm{bias}_{\mathrm{expertId},j}\right) \\ &\text{elif } \mathrm{expertId} \in \mathrm{constant\_expert\_range}: \\&\quad x = \alpha_1 \cdot x[i] + \alpha_2 \cdot v \\ &\quad \mathrm{out}(i, j) = x1_{i, j} + x2_{i, j} + \sum_{k=1}^{K}\mathrm{scales}_{i,k} \cdot \left(x + \mathrm{bias}_\mathrm{expertId},j\right) \\ &\text{else}: \\ &\quad \mathrm{out}(i, j) = x1_{i, j} + x2_{i, j} + \sum_{k=0}^{K}\mathrm{scales}_{i,k} \cdot\big(\mathrm{expandedX}_{\mathrm{expandedRowIdx}_{i\cdot K+k},j} + \mathrm{bias}_{\mathrm{expertid}_{i\cdot K+k},j}\big) \end{aligned}
$$

The dequantization formula for FLOAT4_E2M1, FLOAT8_E4M3FN, and FLOAT8_E5M2 inputs is given below. i is the token index, u is the route index within the token (in the range `[0, K)`), and j is the logical column. r is the physical row number: the index is taken from `expandedRowIdx[i+u*NUM_ROWS]` when dropPadMode is 0/1 and from `expandedRowIdx[i*K+u]` when dropPadMode is 2/3. X indicates decoding by input format (FLOAT4_E2M1 by E2M1, and FLOAT8_E4M3FN/FLOAT8_E5M2 by the corresponding FP8 format), and S(r,q) is the E8M0 coefficient of the q-th 32-element block in the r-th row of expandedXScaleOptional.

$$
\mathrm{dequant}(i,u,j)=\mathrm{X}(\mathrm{expandedX}[r,j])\cdot \mathrm{E8M0}(S(r,\lfloor j/32\rfloor))
$$

The routing weights scalesOptional and expertIdxOptional are always indexed by `[i,u]`, regardless of how expandedRowIdx is indexed.

When the input is FLOAT4_E2M1, expandedXScaleOptional is used to dequantize expandedX. When scalesOptional is passed, each route is multiplied by the corresponding routing weight after dequantization and optional bias superposition. The routing contributions and shared expert outputs are accumulated in FLOAT32 and finally converted to BFLOAT16.

When the input is FLOAT8_E4M3FN or FLOAT8_E5M2, expandedXScaleOptional is used to dequantize expandedX by 32-element blocks. Each block corresponds to a FLOAT8_E8M0 coefficient, and the coefficient is on the same physical row as expandedX (consistent with the MXFP8 scale output layout of moe_init_routing_v3). When scalesOptional is passed, each route is multiplied by the corresponding routing weight after dequantization and optional bias superposition. The routing contributions are accumulated in FLOAT32 and finally converted to BFLOAT16. The zero-computation expert, copy expert, and constant expert are not supported for FLOAT8_E4M3FN or FLOAT8_E5M2 inputs.

When the input is HIFLOAT4, expandedXScaleOptional is used to dequantize expandedX with the formula below, where r, i, u, and j have the same meanings as above and HIF4 decodes the HIFLOAT4 format. a, E_b, and E_c are decoded from the FLOAT32 bit pattern of expandedXScaleOptional: a is the low 8 bits decoded as E6M2; E_b is one exponent bit taken per element from bits 8-15 (shared by every 8 elements); E_c is one exponent bit taken per element from bits 16-31 (shared by every 4 elements).

$$
\mathrm{dequant}(i,u,j)=\mathrm{HIF4}(\mathrm{expandedX}[r,j])\cdot 2^{E_b+E_c}\cdot a
$$

expandedXScaleOptional has the shape `(R, H/64)`, where R is the number of physical rows of expandedX, and each scale corresponds to 64 HIFLOAT4 elements in the same physical row. When scalesOptional is passed, scalesOptional is the BFLOAT16 routing weight, and each route is multiplied by the corresponding routing weight after dequantization and optional bias superposition. HIFLOAT4 dequantization and accumulation use BFLOAT16, and the output is BFLOAT16. The zero-computation expert, copy expert, and constant expert are not supported for HIFLOAT4 inputs.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnMoeFinalizeRoutingV5GetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation flow, and then call the "aclnnMoeFinalizeRoutingV5" API to execute the computation.

```c++
aclnnStatus aclnnMoeFinalizeRoutingV5GetWorkspaceSize(
    const aclTensor *expandedX,
    const aclTensor *expandedRowIdx,
    const aclTensor *x1Optional,
    const aclTensor *x2Optional,
    const aclTensor *biasOptional,
    const aclTensor *scalesOptional,
    const aclTensor *expertIdxOptional,
    const aclTensor *xOptional,
    const aclTensor *alpha1Optional,
    const aclTensor *alpha2Optional,
    const aclTensor *vOptional,
    const aclTensor *expandedXScaleOptional,
    int64_t           dropPadMode,
    const aclIntArray *zeroExpertRange,
    const aclIntArray *copyExpertRange,
    const aclIntArray *constantExpertRange,
    int64_t           k,
    const aclTensor *out,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```c++
aclnnStatus aclnnMoeFinalizeRoutingV5(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnMoeFinalizeRoutingV5GetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1522px"><colgroup>
  <col style="width: 170px">
  <col style="width: 120px">
  <col style="width: 315px">
  <col style="width: 231px">
  <col style="width: 210px">
  <col style="width: 121px">
  <col style="width: 210px">
  <col style="width: 145px">
  </colgroup>
  <thead>
  <tr>
    <th>Parameter</th>
    <th>Input/Output</th>
    <th>Description</th>
    <th>Instruction</th>
    <th>Data Type</th>
    <th>Data Format</th>
    <th>Dimension (shape)</th>
    <th>Non-contiguous Tensor</th>
  </tr></thead>
  <tbody>
  <tr>
    <td>expandedX (aclTensor*)</td>
    <td>Input</td>
    <td>expandedX in the formula, which is the FFN output of MoE.</td>
    <td>-</td>
    <td>FLOAT16, BFLOAT16, FLOAT32, HIFLOAT4, FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2</td>
    <td>ND</td>
    <td>drop less scenario: (NUM_ROWS * K, H),<br>drop pad scenario: (E, C, H).<br>When the input is HIFLOAT4: (R, H) when dropPadMode is 0/2, (E, C, H) when it is 1/3, R=E*C, and H must be a multiple of 64. When the input is FLOAT4_E2M1: (R, H) when dropPadMode is 0/2, (E, C, H) when it is 1/3, and R=E*C. When the input is FLOAT8_E4M3FN/FLOAT8_E5M2: (R, H) when dropPadMode is 0/2 (R is the number of physical rows and can be less than NUM_ROWS*K), (E, C, H) when it is 1/3 (R=E*C).</td>
    <td>√; HIFLOAT4, FLOAT4_E2M1, and FLOAT8_E4M3FN/FLOAT8_E5M2 inputs must be contiguous</td>
  </tr>
  <tr>
    <td>expandedRowIdx (aclTensor*)</td>
    <td>Input</td>
    <td>expandedRowIdx in the formula.</td>
    <td>-</td>
    <td>INT32</td>
    <td>ND</td>
    <td>(NUM_ROWS * K)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>x1Optional (aclTensor*)</td>
    <td>Input</td>
    <td>x1 in the formula, indicating the first shared expert.</td>
    <td>-</td>
    <td>Consistent with expandedX. BFLOAT16 when the input is HIFLOAT4, FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2.</td>
    <td>ND</td>
    <td>Consistent with out.</td>
    <td>√</td>
  </tr>
  <tr>
    <td>x2Optional (aclTensor*)</td>
    <td>Input</td>
    <td>x2 in the formula, indicating the second shared expert.</td>
    <td>-</td>
    <td>Consistent with expandedX. BFLOAT16 when the input is HIFLOAT4, FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2.</td>
    <td>ND</td>
    <td>Consistent with out.</td>
    <td>√</td>
  </tr>
  <tr>
    <td>biasOptional (aclTensor*)</td>
    <td>Input</td>
    <td>bias in the formula, indicating the bias.</td>
    <td>-</td>
    <td>Consistent with expandedX. BFLOAT16 when the input is HIFLOAT4, FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2.</td>
    <td>ND</td>
    <td>(E, H)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>scalesOptional (aclTensor*)</td>
    <td>Input</td>
    <td>Routing weight in the formula.</td>
    <td>Optional parameter.</td>
    <td>FLOAT16, BFLOAT16, FLOAT32. When the expandedX input is FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2, the routing weight supports FLOAT32 only; when the input is HIFLOAT4, the routing weight supports BFLOAT16 only.</td>
    <td>ND</td>
    <td>(NUM_ROWS, K)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>expertIdxOptional (aclTensor*)</td>
    <td>Input</td>
    <td>expertIdx in the formula.</td>
    <td>The value range in the Tensor is [0, E-1].</td>
    <td>INT32</td>
    <td>ND</td>
    <td>(NUM_ROWS, K)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>xOptional (aclTensor*)</td>
    <td>Input</td>
    <td>Raw token input used by the copy expert and constant expert.</td>
    <td>Must pass <code>nullptr</code> for HIFLOAT4, MXFP4 (FLOAT4_E2M1), and FLOAT8_E4M3FN/FLOAT8_E5M2 inputs.</td>
    <td>Consistent with expandedX for non-quantized inputs.</td>
    <td>ND</td>
    <td>(NUM_ROWS, H)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>alpha1Optional (aclTensor*)</td>
    <td>Input</td>
    <td>Scale coefficient of the constant expert on the raw token input.</td>
    <td>Must pass <code>nullptr</code> for HIFLOAT4, MXFP4 (FLOAT4_E2M1), and FLOAT8_E4M3FN/FLOAT8_E5M2 inputs.</td>
    <td>Consistent with expandedX for non-quantized inputs.</td>
    <td>ND</td>
    <td>(constantExpertEnd - constantExpertStart, H)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>alpha2Optional (aclTensor*)</td>
    <td>Input</td>
    <td>Scale coefficient of the constant expert on the offset vector.</td>
    <td>Must pass <code>nullptr</code> for HIFLOAT4, MXFP4 (FLOAT4_E2M1), and FLOAT8_E4M3FN/FLOAT8_E5M2 inputs.</td>
    <td>Consistent with expandedX for non-quantized inputs.</td>
    <td>ND</td>
    <td>(constantExpertEnd - constantExpertStart, H)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>vOptional (aclTensor*)</td>
    <td>Input</td>
    <td>Offset vector of the constant expert.</td>
    <td>Must pass <code>nullptr</code> for HIFLOAT4, MXFP4 (FLOAT4_E2M1), and FLOAT8_E4M3FN/FLOAT8_E5M2 inputs.</td>
    <td>Consistent with expandedX for non-quantized inputs.</td>
    <td>ND</td>
    <td>(constantExpertEnd - constantExpertStart, H)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>expandedXScaleOptional (aclTensor*)</td>
    <td>Input</td>
    <td>Dequantization coefficient of expandedX. Mandatory when the input is HIFLOAT4, FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2. This parameter is ignored for other supported input types.</td>
    <td>-</td>
    <td>FLOAT8_E8M0, FLOAT32</td>
    <td>ND</td>
    <td>HIFLOAT4: (R, H/64), FLOAT32.<br>FLOAT4_E2M1: (R, ceil(H/64), 2), FLOAT8_E8M0.<br>FLOAT8_E4M3FN/FLOAT8_E5M2: (R, CeilAlign(CeilDiv(H, 32), 2)), FLOAT8_E8M0.<br>R is the number of physical rows of expandedX. The data is on the same physical row as the scale: for HIFLOAT4, each scale row corresponds to 64 contiguous elements in a row; for other types, each scale row corresponds to 32 contiguous elements in a row.</td>
    <td>×</td>
  </tr>
  <tr>
    <td>dropPadMode (int64_t)</td>
    <td>Input</td>
    <td>Indicates whether the drop mode is supported, and the arrangement of expandedRowIdx.</td>
    <td>The value range is [0, 3].</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>zeroExpertRange (aclIntArray*)</td>
    <td>Input</td>
    <td>Optional parameter. Indicates the range of the zero expert. The values in the array are [zeroExpertStart, zeroExpertEnd], left-closed and right-open. The value must be greater than 0, zeroExpertEnd must be greater than zeroExpertStart, and zeroExpertEnd must not be greater than the maximum value of expertIdxOptional.</td>
    <td>Must pass <code>nullptr</code>, an empty array, or a two-element array <code>[-1, -1]</code> (unset) for HIFLOAT4, MXFP4 (FLOAT4_E2M1), and FLOAT8_E4M3FN/FLOAT8_E5M2 inputs. For non-quantized inputs, the value range is consistent with that of expertIdxOptional.</td>
    <td>-</td>
    <td>2</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>copyExpertRange (aclIntArray*)</td>
    <td>Input</td>
    <td>Optional parameter. Indicates the range of the copy expert. The values in the array are [copyExpertStart, copyExpertEnd], left-closed and right-open. The value must be greater than 0, copyExpertEnd must be greater than copyExpertStart, and copyExpertEnd must not be greater than the maximum value of expertIdxOptional.</td>
    <td>Must pass <code>nullptr</code>, an empty array, or a two-element array <code>[-1, -1]</code> (unset) for HIFLOAT4, MXFP4 (FLOAT4_E2M1), and FLOAT8_E4M3FN/FLOAT8_E5M2 inputs. For non-quantized inputs, the value range is consistent with that of expertIdxOptional.</td>
    <td>-</td>
    <td>2</td>
    <td>-</td>
    <td>-</td>
  </tr>
    <tr>
    <td>constantExpertRange (aclIntArray*)</td>
    <td>Input</td>
    <td>Optional parameter. Indicates the range of the constant expert. The values in the array are [constantExpertStart, constantExpertEnd], left-closed and right-open. The value must be greater than 0, constantExpertEnd must be greater than constantExpertStart, and constantExpertEnd must not be greater than the maximum value of expertIdxOptional.</td>
    <td>Must pass <code>nullptr</code>, an empty array, or a two-element array <code>[-1, -1]</code> (unset) for HIFLOAT4, MXFP4 (FLOAT4_E2M1), and FLOAT8_E4M3FN/FLOAT8_E5M2 inputs. For non-quantized inputs, the value range is consistent with that of expertIdxOptional.</td>
    <td>-</td>
    <td>2</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>k (int64_t)</td>
    <td>Input</td>
    <td>Indicates the number of top-K experts selected for each token.</td>
    <td>When scalesOptional is not empty, K is dim 1 of the scalesOptional shape, and if k is greater than 1 it must be consistent with K. When scalesOptional is empty, k is used directly to derive the output shape. k is a required parameter of this interface: pass 1 for k when scalesOptional is provided and K need not be specified explicitly; when scalesOptional is empty, k must be positive. The rule is the same for non-quantized inputs and for HIFLOAT4, FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2 inputs. For quantized inputs, the index length must also be divisible by K and NUM_ROWS is obtained by dividing the index length by K; when scalesOptional is provided, its shape must be (NUM_ROWS, K).</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>out (aclTensor*)</td>
    <td>Output</td>
    <td>Output in the formula.</td>
    <td>-</td>
    <td>Consistent with expandedX. BFLOAT16 when the input is HIFLOAT4, FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2.</td>
    <td>ND</td>
    <td>(NUM_ROWS, H)</td>
    <td>×</td>
  </tr>
  <tr>
    <td>workspaceSize (uint64_t)</td>
    <td>Output</td>
    <td>Returns the workspace size to be allocated on the Device.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>executor (aclOpExecutor**)</td>
    <td>Output</td>
    <td>Returns the op executor, which contains the operator computation flow.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  </tbody></table>

  <!-- npu="A3,910b" id7 -->
  - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:
    - expandedX must be a 2D/3D Tensor, supports the data types FLOAT16, BFLOAT16, and FLOAT32, and supports the drop less and drop pad scenarios.
    - scalesOptional: In mixed-precision mode, FLOAT32 scalesOptional is supported when expandedX is BFLOAT16. In non-mixed-precision mode, the data type must be consistent with that of expandedX.
    - xOptional, alpha1Optional, alpha2Optional, vOptional, zeroExpertRange, copyExpertRange, and constantExpertRange support nullptr only.
  <!-- end id7 -->
  <!-- npu="950,960" id8 -->
  - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>:
    - expandedX must be a 2D/3D Tensor, supports the data types FLOAT16, BFLOAT16, FLOAT32, FLOAT4_E2M1, FLOAT8_E4M3FN, and FLOAT8_E5M2, and supports the drop less and drop pad scenarios.
    - The data type of scalesOptional can be different from that of expandedX.
  <!-- end id8 -->
  <!-- npu="960" id12 -->
  - <term>Ascend 960DT products</term>: In addition to the types above, expandedX also supports HIFLOAT4, in which case scalesOptional holds optional BFLOAT16 routing weights. HIFLOAT4 input is supported on this product only.
  <!-- end id12 -->
  <!-- npu="310p" id9 -->
  - <term>Atlas inference products</term>:
    - expandedX must be a 2D Tensor, supports the data types FLOAT16 and FLOAT32, and the last axis H of the shape must be 32-aligned.
    - x1Optional, x2Optional, biasOptional, and expertIdxOptional support nullptr only.
    - xOptional, alpha1Optional, alpha2Optional, vOptional, zeroExpertRange, copyExpertRange, and constantExpertRange support nullptr only.
    - Only dropPadMode 2 is supported.
    - The data type of scalesOptional supports FLOAT16 and FLOAT32, and must be consistent with that of expandedX.
  <!-- end id9 -->

- **Return value:**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 253px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
    <th>Return value</th>
    <th>Error code</th>
    <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
    <td>ACLNN_ERR_PARAM_NULLPTR</td>
    <td>161001</td>
    <td>The passed mandatory input, mandatory output, or mandatory attribute is a null pointer.</td>
    </tr>
    <tr>
    <td>ACLNN_ERR_PARAM_INVALID</td>
    <td>161002</td>
    <td>The data type, data format, or dimension of the input or output is not within the supported range.</td>
    </tr>
    <tr>
    <td rowspan="2">ACLNN_ERR_INNER_TILING_ERROR</td>
    <td rowspan="2">561002</td>
    <td>The shape information of multiple input tensors does not match.</td>
    </tr>
    <tr>
    <td>The shape information of the input attribute and the input tensor does not match.</td>
    </tr>
  </tbody></table>

## aclnnMoeFinalizeRoutingV5

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1179px"> <colgroup>
  <col style="width: 169px">
  <col style="width: 130px">
  <col style="width: 880px">
  </colgroup>
  <thead>
  <tr>
    <th>Parameter</th>
    <th>Input/Output</th>
    <th>Description</th>
  </tr></thead>
  <tbody>
  <tr>
    <td>workspace</td>
    <td>Input</td>
    <td>Address of the workspace memory allocated on the Device.</td>
  </tr>
  <tr>
    <td>workspaceSize</td>
    <td>Input</td>
    <td>Size of the workspace allocated on the Device, obtained by the first-phase API <code>aclnnMoeFinalizeRoutingV5GetWorkspaceSize</code>.</td>
  </tr>
  <tr>
    <td>executor</td>
    <td>Input</td>
    <td>Op executor, which contains the operator computation flow.</td>
  </tr>
  <tr>
    <td>stream</td>
    <td>Input</td>
    <td>Specifies the Stream for executing tasks.</td>
  </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

1. Deterministic computation:
    - aclnnMoeFinalizeRoutingV5 uses a deterministic implementation by default.

2. NUM\_ROWS: indicates the number of rows.
    - K: indicates that K experts are selected from the total E experts.
    - H: indicates the hidden size, that is, the sequence length of each token, and is the number of columns.
    - E: indicates the number of experts, and E must be greater than or equal to K.
    - C: indicates the expert capacity, that is, the capability threshold of the number of tokens processed by an expert.

3. expandedRowIdx: For non-quantized inputs, when the dropPadMode parameter is 0 or 2, the value range in the Tensor is [0, NUM_ROWS * K-1]. When the dropPadMode parameter is 1 or 3, the value range in the Tensor is [-1, E \* C - 1].

4. When the x1Optional parameter is not passed, the x2Optional parameter cannot be passed either.

5. The rule for determining K is the same for all input types. When scalesOptional does not exist, K is determined by the attribute k (k must then be positive; pass 1 for k when only scalesOptional is provided and K is not specified explicitly). When scalesOptional exists, K is dim 1 of the scalesOptional shape, and if k is greater than 1, k must be consistent with it.

6. When biasOptional exists, expertIdxOptional must exist at the same time.

7. The values and meanings of dropPadMode are as follows:
    - 0: drop less scenario, expandedRowIdx is arranged by **column** (corresponding to the output format of [aclnnMoeInitRouting](../../moe_init_routing/docs/aclnnMoeInitRouting_en.md)).
    - 1: drop pad scenario, expandedRowIdx is arranged by **column** (corresponding to the output format of [aclnnMoeInitRouting](../../moe_init_routing/docs/aclnnMoeInitRouting_en.md)).
    - 2: drop less scenario, expandedRowIdx is arranged by **row** (corresponding to the output format of [aclnnMoeInitRoutingV2](../../moe_init_routing_v2/docs/aclnnMoeInitRoutingV2_en.md)).
    - 3: drop pad scenario, expandedRowIdx is arranged by **row** (corresponding to the output format of [aclnnMoeInitRoutingV2](../../moe_init_routing_v2/docs/aclnnMoeInitRoutingV2_en.md)).

    <!-- npu="950,960" id10 -->
8. <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: Non-quantized inputs support the zero-computation expert, copy expert, and constant expert features. xOptional, alpha1Optional, alpha2Optional, vOptional, zeroExpertRange, copyExpertRange, and constantExpertRange support non-null values. The ranges of zeroExpertRange, copyExpertRange, and constantExpertRange cannot overlap.
    <!-- end id10 -->

9. When the input is of a quantized type (`FLOAT4_E2M1`, `FLOAT8_E4M3FN`, `FLOAT8_E5M2`, or `HIFLOAT4`), the constraints below apply to all four types. The constraints specific to each type are given in items 10, 11, and 12.
    - The zero-computation expert, copy expert, and constant expert are not supported. xOptional, alpha1Optional, alpha2Optional, and vOptional must pass nullptr, and zeroExpertRange, copyExpertRange, and constantExpertRange mean unset and must pass nullptr, an empty array, or a two-element array `[-1, -1]`.
    - The rule of k is the same as for non-quantized inputs: when scalesOptional is provided, K is dim 1 of its shape (scalesOptional must be 2D) and an explicit k>1 must equal K; when scalesOptional is absent, K is k (k must be positive). K must be positive, the index length must be divisible by K, and NUM_ROWS is the index length divided by K.
    - k is a required parameter of this interface. When scalesOptional is provided and K is not specified explicitly, pass 1 for k (1 is also the default value of the torch interface), and K is dim 1 of the scalesOptional shape. Do not read "k is optional" as "k can be omitted".
    - expandedXScaleOptional is required and shares physical rows with expandedX. R is the number of physical rows of expandedX (dim0 for dropless 2D and E*C for drop/pad 3D) and may be smaller than NUM_ROWS*K; a route pointing outside `[0,R)` is skipped as a whole, including its bias. expandedX and expandedXScaleOptional must be contiguous ND Tensors.
    - Route indexing: the index is taken from `expandedRowIdx[i+u*NUM_ROWS]` when dropPadMode is 0/1 and from `expandedRowIdx[i*K+u]` when dropPadMode is 2/3, where i is the token index and u is the route index within the token.
    - x1Optional/x2Optional is `(NUM_ROWS,H)`, biasOptional is `(E,H)`, and both use BFLOAT16. biasOptional depends on the INT32 expertIdxOptional `(NUM_ROWS,K)`, and the valid expert index is within `[0,E)`. out is a contiguous ND Tensor of shape `(NUM_ROWS,H)` and is always BFLOAT16.

10. When the input is `FLOAT4_E2M1`, in addition to the common constraints in item 9:
    - H is the number of logical elements and must be a positive even number. The lower 4 bits of each byte correspond to the even columns, and the upper 4 bits correspond to the odd columns.
    - expandedXScaleOptional is `(R,ceil(H/64),2)` and of the FLOAT8_E8M0 type. The reserved scale without corresponding data at the end of a row does not participate in computation. Each scale corresponds to 32 elements in the same physical row.
    - scalesOptional holds FLOAT32 routing weights. The routing contributions and shared expert outputs are accumulated in FLOAT32 and finally converted to BFLOAT16.

11. When the input is `FLOAT8_E4M3FN` or `FLOAT8_E5M2`, in addition to the common constraints in item 9:
    - H is a positive integer and need not be a multiple of 32.
    - expandedXScaleOptional is `(R, CeilAlign(CeilDiv(H, 32), 2))` and of the FLOAT8_E8M0 type (consistent with the MXFP8 scale output layout of moe_init_routing_v3). Each scale corresponds to 32 consecutive elements in a row, and a tail block with fewer than 32 elements owns a single scale.
    - scalesOptional holds FLOAT32 routing weights. The routing contributions are accumulated in FLOAT32 and finally converted to BFLOAT16.

    <!-- npu="960" id13 -->
12. When the input is `HIFLOAT4`, in addition to the common constraints in item 9:
    - Supported only on <term>Ascend 960DT products</term>.
    - H is the number of logical elements and must be a positive integer multiple of 64; the low 4 bits of each byte correspond to even columns, and the high 4 bits correspond to odd columns.
    - expandedXScaleOptional is `(R, H/64)` and of the FLOAT32 type. Each scale corresponds to 64 HIFLOAT4 elements in the same physical row.
    - scalesOptional holds the optional `(NUM_ROWS,K)` BFLOAT16 routing weights. Dequantization and accumulation use BFLOAT16, and the output is BFLOAT16.
    <!-- end id13 -->

## Examples

The following example uses FLOAT4_E2M1 input and FLOAT8_E8M0 dequantization coefficients. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include "acl/acl.h"
#include "aclnnop/aclnn_moe_finalize_routing_v5.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}
int Init(int32_t deviceId, aclrtStream* stream) {
    // Boilerplate. Initialize resources.
    auto  ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
    auto size = hostData.size() * sizeof(T);
    // Call aclrtMalloc to allocate device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host-side data to device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    // Compute the strides of a contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    // Call the aclCreateTensor API to create an aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return *tensor == nullptr ? ACL_ERROR_INVALID_PARAM : ACL_SUCCESS;
}

int main() {
  // 1. (Boilerplate) Initialize device/stream. For details, see the acl API manual.
  // Fill in deviceId based on the actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  // Handle the check result as needed.
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the FP4 inputs of two routes. The descriptor records the logical shape, and each byte stores two E2M1 elements.
  std::vector<int64_t> expandedXShape = {2, 4};
  std::vector<uint8_t> expandedXHostData = {0x22, 0x22, 0x44, 0x44};  // Fill 1 and 2 into the two rows respectively.
  std::vector<int64_t> expandedXScaleShape = {2, 1, 2};  // (R, ceil(H/64), 2)
  std::vector<uint8_t> expandedXScaleHostData = {127, 127, 128, 127};  // The scales actually used by the two rows are 1 and 2 respectively.
  std::vector<int64_t> expandedRowIdxShape = {2};
  std::vector<int32_t> expandedRowIdxHostData = {0, 1};
  std::vector<int64_t> outShape = {1, 4};
  std::vector<uint16_t> outHostData(GetShapeSize(outShape));  // Raw bit pattern of BFLOAT16.
  void *expandedXAddr = nullptr, *expandedXScaleAddr = nullptr, *expandedRowIdxAddr = nullptr, *outDeviceAddr = nullptr;
  aclTensor *expandedX = nullptr, *expandedXScale = nullptr, *expandedRowIdx = nullptr, *out = nullptr;

  ret = CreateAclTensor(expandedXHostData, expandedXShape, &expandedXAddr, ACL_FLOAT4_E2M1, &expandedX);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(expandedXScaleHostData, expandedXScaleShape, &expandedXScaleAddr,
                        ACL_FLOAT8_E8M0, &expandedXScale);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(expandedRowIdxHostData, expandedRowIdxShape, &expandedRowIdxAddr,
                        ACL_INT32, &expandedRowIdx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, ACL_BF16, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. Call the operator API. Pass nullptr for the special expert inputs and the three ranges.
  int64_t dropPadMode = 2;
  int64_t k = 2;
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnMoeFinalizeRoutingV5GetWorkspaceSize(expandedX, expandedRowIdx, nullptr, nullptr, nullptr, nullptr,
                                                 nullptr, nullptr, nullptr, nullptr, nullptr, expandedXScale,
                                                 dropPadMode, nullptr, nullptr, nullptr, k, out, &workspaceSize,
                                                 &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeFinalizeRoutingV5GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Request device memory based on the workspaceSize calculated by the first-phase API.
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnMoeFinalizeRoutingV5.
  ret = aclnnMoeFinalizeRoutingV5(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeFinalizeRoutingV5 failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronize and wait for the task execution to complete.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Read the BFLOAT16 output. The expected value of each element is 1 * 1 + 2 * 2 = 5.
  const size_t outBytes = outHostData.size() * sizeof(outHostData[0]);
  ret = aclrtMemcpy(outHostData.data(), outBytes, outDeviceAddr, outBytes, ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (size_t i = 0; i < outHostData.size(); ++i) {
      uint32_t bits = static_cast<uint32_t>(outHostData[i]) << 16;
      float value;
      std::memcpy(&value, &bits, sizeof(value));
      LOG_PRINT("result[%zu] is: %f\n", i, value);
  }

  // 6. Release resources.
  aclDestroyTensor(expandedX);
  aclDestroyTensor(expandedXScale);
  aclDestroyTensor(expandedRowIdx);
  aclDestroyTensor(out);
  aclrtFree(expandedXAddr);
  aclrtFree(expandedXScaleAddr);
  aclrtFree(expandedRowIdxAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```

The following example uses FLOAT8_E4M3FN input and FLOAT8_E8M0 dequantization coefficients, with H=32, K=2, NUM_ROWS=1, and the dequantization coefficient shape `(R, CeilAlign(CeilDiv(H, 32), 2)) = (2, 2)`, where R is the number of physical rows of expandedX.

```cpp
int main() {
  // 1. (Boilerplate) Initialize device/stream. For details, see the acl API manual.
  // Fill in deviceId based on the actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the FLOAT8_E4M3FN inputs of two routes. E4M3FN encodes 1.0 and 2.0, and the scale is 127 (that is, 2^0=1).
  std::vector<int64_t> expandedXShape = {2, 32};
  std::vector<uint8_t> expandedXHostData(2 * 32, 0x38);  // 0x38 is 1.0 in E4M3FN.
  expandedXHostData[0] = 0x40;                           // Change the first element of the first row to 2.0 in E4M3FN.
  std::vector<int64_t> expandedXScaleShape = {2, 2};     // (R, CeilAlign(CeilDiv(H, 32), 2))
  std::vector<uint8_t> expandedXScaleHostData = {127, 127, 127, 127};
  std::vector<int64_t> expandedRowIdxShape = {2};
  std::vector<int32_t> expandedRowIdxHostData = {0, 1};
  std::vector<int64_t> outShape = {1, 32};
  std::vector<uint16_t> outHostData(GetShapeSize(outShape));  // Raw bit pattern of BFLOAT16.
  void *expandedXAddr = nullptr, *expandedXScaleAddr = nullptr, *expandedRowIdxAddr = nullptr, *outDeviceAddr = nullptr;
  aclTensor *expandedX = nullptr, *expandedXScale = nullptr, *expandedRowIdx = nullptr, *out = nullptr;

  ret = CreateAclTensor(expandedXHostData, expandedXShape, &expandedXAddr, ACL_FLOAT8_E4M3FN, &expandedX);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(expandedXScaleHostData, expandedXScaleShape, &expandedXScaleAddr,
                        ACL_FLOAT8_E8M0, &expandedXScale);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(expandedRowIdxHostData, expandedRowIdxShape, &expandedRowIdxAddr,
                        ACL_INT32, &expandedRowIdx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, ACL_BF16, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. Call the operator API. Pass nullptr for the special expert inputs and the three ranges.
  int64_t dropPadMode = 2;
  int64_t k = 2;
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnMoeFinalizeRoutingV5GetWorkspaceSize(expandedX, expandedRowIdx, nullptr, nullptr, nullptr, nullptr,
                                                 nullptr, nullptr, nullptr, nullptr, nullptr, expandedXScale,
                                                 dropPadMode, nullptr, nullptr, nullptr, k, out, &workspaceSize,
                                                 &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeFinalizeRoutingV5GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnMoeFinalizeRoutingV5(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeFinalizeRoutingV5 failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronize and wait for the task execution to complete.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Read the BFLOAT16 output. The expected value of the first element is 2.0 + 1.0 = 3.0, and the rest are 1.0 + 1.0 = 2.0.
  const size_t outBytes = outHostData.size() * sizeof(outHostData[0]);
  ret = aclrtMemcpy(outHostData.data(), outBytes, outDeviceAddr, outBytes, ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (size_t i = 0; i < outHostData.size(); ++i) {
      uint32_t bits = static_cast<uint32_t>(outHostData[i]) << 16;
      float value;
      std::memcpy(&value, &bits, sizeof(value));
      LOG_PRINT("result[%zu] is: %f\n", i, value);
  }

  // 6. Release resources.
  aclDestroyTensor(expandedX);
  aclDestroyTensor(expandedXScale);
  aclDestroyTensor(expandedRowIdx);
  aclDestroyTensor(out);
  aclrtFree(expandedXAddr);
  aclrtFree(expandedXScaleAddr);
  aclrtFree(expandedRowIdxAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
