# MoeFinalizeRoutingV2

English | [简体中文](./README.md)

## Product Support Status

| Product                                                      | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                      |     √    |
| <term>Ascend 950PR&950DT products</term>                      |     √    |
| <term>Atlas A3 products</term>      |    √    |
| <term>Atlas A2 products</term>      |    √    |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    √     |
| <term>Atlas training products</term>                              |    ×     |
| <term>Kirin X90 processor products</term> | √ |
| <term>Kirin 9030 processor products</term> | √ |

## Function Description

- **Operator function**: In MoE (Mixture of Experts) computation, the output of the MoE (Mixture of Experts) FFN (Feed-Forward Network) is finally processed and merged.
- **Calculation Formula**:

  For FLOAT16, BFLOAT16, and FLOAT32 inputs:

  $$
  \begin{aligned}
  t_{ik} &=
  \begin{cases}
  i+k\cdot\mathrm{NUM\_ROWS} & \text{dropPadMode }0,1,\\
  i\cdot K+k & \text{dropPadMode }2,3,
  \end{cases}\\
  r_{ik} &= \mathrm{expandedRowIdx}[t_{ik}],\qquad
  e_{ik}=\mathrm{expertIdx}[i,k],\qquad
  q=e_{ik}-\mathrm{constantExpertStart},\\
  c_{ikj} &=
  \begin{cases}
  0 & \text{dropped route or zero expert},\\
  \mathrm{scales}_{i,k}(x_{i,j}+\mathrm{bias}_{e_{ik},j}) & \text{copy expert},\\
  \mathrm{scales}_{i,k}(\alpha_{1,q,j}x_{i,j}+\alpha_{2,q,j}v_{q,j}+\mathrm{bias}_{e_{ik},j})
    & \text{constant expert},\\
  \mathrm{scales}_{i,k}(\mathrm{expandedX}_{r_{ik},j}+\mathrm{bias}_{e_{ik},j})
    & \text{ordinary expert},
  \end{cases}\\
  \mathrm{out}_{i,j} &= x1_{i,j}+x2_{i,j}+\sum_{k=0}^{K-1} c_{ikj}.
  \end{aligned}
  $$

  For drop-pad inputs, index the physical row after flattening the expert and capacity dimensions. Omitted shared expert outputs and bias contribute zero, and omitted routing weights default to one.

For `FLOAT4_E2M1` inputs, the following formula dequantizes regular expert inputs. Here r is the physical row, j is the logical column, and E2M1 and E8M0 decode the corresponding formats.

  $$
  \mathrm{dequant}(r,j)=\mathrm{E2M1}(\mathrm{expandedX}[r,j])\cdot
  \mathrm{E8M0}(\mathrm{expandedXScaleOptional}[r,\lfloor j/64\rfloor,\lfloor(j\bmod 64)/32\rfloor])
  $$

For `FLOAT4_E2M1` inputs, ACLNN V5 uses `expandedXScaleOptional` to dequantize `expandedX`. When `scalesOptional` is supplied, each route is multiplied by its routing weight after adding any bias. The operator accumulates in FLOAT32 and returns BFLOAT16.

For `FLOAT8_E4M3FN` or `FLOAT8_E5M2` inputs, the following formula dequantizes regular expert inputs. Here t is the logical route index (t = i*K+k), r is the physical row obtained using the indexing rule above, j is the logical column, and E4M3FN/E5M2 and E8M0 decode the corresponding formats. Data and dequantization scales share the same physical row.

  $$
  \mathrm{dequant}(t,j)=\mathrm{E4M3orE5M2}(\mathrm{expandedX}[r,j])\cdot
  \mathrm{E8M0}(\mathrm{expandedXScaleOptional}[r,\lfloor j/32\rfloor])
  $$

For `FLOAT8_E4M3FN` or `FLOAT8_E5M2` inputs, ACLNN V5 uses `expandedXScaleOptional` to dequantize `expandedX` in 32-element blocks, with scale factors sharing physical rows with expandedX (same layout as the MXFP8 scale output of `moe_init_routing_v3`). When `scalesOptional` is supplied, each route is multiplied by its routing weight after adding any bias. The operator accumulates in FLOAT32 and returns BFLOAT16.

For `HIFLOAT4` inputs, the following formula dequantizes regular expert inputs. Here r is the physical row of expandedX, j is the logical column, HIF4 decodes the HIFLOAT4 format, and a, E_b, E_c are decoded from the FLOAT32 bit pattern of `expandedXScaleOptional`: a is the low 8 bits decoded as E6M2; E_b is one exponent bit taken per element from bits 8-15 (shared by every 8 elements); E_c is one exponent bit taken per element from bits 16-31 (shared by every 4 elements).

  $$
  \mathrm{dequant}(r,j)=\mathrm{HIF4}(\mathrm{expandedX}[r,j])\cdot 2^{E_b+E_c}\cdot a, \quad a, E_b, E_c \leftarrow \mathrm{Decode}(\mathrm{expandedXScaleOptional}[r,\lfloor j/64\rfloor])
  $$

For `HIFLOAT4` inputs, ACLNN V5 uses `expandedXScaleOptional` to dequantize `expandedX` in 64-element blocks. `expandedXScaleOptional` is a FLOAT32 tensor with shape `[R,H/64]` (R is the physical row count of expandedX) and shares physical rows with expandedX. When `scalesOptional` is supplied, it holds BFLOAT16 routing weights and each route is multiplied by its routing weight after adding any bias. HIFLOAT4 dequantization and accumulation remain in BFLOAT16, and the output is BFLOAT16. HIFLOAT4 inputs do not support zero, copy, or constant experts.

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
        <td>expandedX</td>
        <td>Input</td>
        <td>`expandedX` in the formula, that is, the FFN (Feed-Forward Network) output of MoE (Mixture of Experts).</td>
        <td>FLOAT16, BFLOAT16, FLOAT32, HIFLOAT4, FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>expandedRowIdx</td>
        <td>Input</td>
        <td>`expandedRowIdx` in the formula. For non-quantized inputs, the value range is <code>[0, NUM_ROWS * K - 1]</code> in modes 0 and 2 and <code>[-1, E * C - 1]</code> in modes 1 and 3. A value of <code>-1</code> marks a dropped route.</td>
        <td>INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>x1Optional</td>
        <td>Input</td>
        <td>`x1` in the formula.</td>
        <td>FLOAT16, BFLOAT16, FLOAT32; BFLOAT16 only when the input expandedX is of a quantized type (FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT4)</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>x2Optional</td>
        <td>Input</td>
        <td>`x2` in the formula.</td>
        <td>FLOAT16, BFLOAT16, FLOAT32; BFLOAT16 only when the input expandedX is of a quantized type (FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT4)</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>biasOptional</td>
        <td>Input</td>
        <td>`bias` in the formula.</td>
        <td>FLOAT16, BFLOAT16, FLOAT32; BFLOAT16 only when the input expandedX is of a quantized type (FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT4)</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>scalesOptional</td>
        <td>Input</td>
        <td>Optional routing weights, denoted by <code>scales</code> in the formula. When the input expandedX is of a quantized type, the weights must be FLOAT32 (FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2) or BFLOAT16 (HIFLOAT4).</td>
        <td>FLOAT16, BFLOAT16, FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>expertIdxOptional</td>
        <td>Input</td>
        <td>`expertIdx` in the formula.</td>
        <td>INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>x</td>
        <td>Input</td>
        <td>Optional token input used by copy and constant experts. Shape <code>(NUM_ROWS, H)</code>.</td>
        <td>Same as expandedX</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>alpha1</td>
        <td>Input</td>
        <td>Optional scale for the token input in the constant expert formula. Shape <code>(end - start, H)</code> for constant expert range <code>[start, end)</code>.</td>
        <td>Same as expandedX</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>alpha2</td>
        <td>Input</td>
        <td>Optional scale for the offset vector in the constant expert formula. Shape <code>(end - start, H)</code> for constant expert range <code>[start, end)</code>.</td>
        <td>Same as expandedX</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>v</td>
        <td>Input</td>
        <td>Optional offset vector for constant experts. Shape <code>(end - start, H)</code> for constant expert range <code>[start, end)</code>.</td>
        <td>Same as expandedX</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>expandedXScaleOptional</td>
        <td>Input</td>
        <td>Dequantization scales for expandedX. Required when the input expandedX is HIFLOAT4, FLOAT4_E2M1, FLOAT8_E4M3FN or FLOAT8_E5M2. When the input expandedX is HIFLOAT4, the tensor is FLOAT32 with shape <code>[R,H/64]</code>, one scale per 64 elements. When the input expandedX is FLOAT4_E2M1, the shape is <code>[R,ceil(H/64),2]</code>; when it is FLOAT8_E4M3FN/FLOAT8_E5M2, the shape is <code>[R,CeilAlign(CeilDiv(H,32),2)]</code> (R is the physical row count of expandedX), sharing physical rows with expandedX.</td>
        <td>FLOAT8_E8M0; FLOAT32 when the input expandedX is HIFLOAT4</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>dropPadMode</td>
        <td>Attribute</td>
        <td>Indicates whether the drop mode is supported and describes the arrangement of expandedRowIdx.</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>zero_expert_range</td>
        <td>Attribute</td>
        <td>Optional half-open interval <code>[start, end)</code> for zero experts.</td>
        <td>List[INT64]</td>
        <td>-</td>
      </tr>
      <tr>
        <td>copy_expert_range</td>
        <td>Attribute</td>
        <td>Optional half-open interval <code>[start, end)</code> for copy experts.</td>
        <td>List[INT64]</td>
        <td>-</td>
      </tr>
      <tr>
        <td>constant_expert_range</td>
        <td>Attribute</td>
        <td>Optional half-open interval <code>[start, end)</code> for constant experts.</td>
        <td>List[INT64]</td>
        <td>-</td>
      </tr>
      <tr>
        <td>k</td>
        <td>Attribute</td>
        <td>Number of top-K experts selected for each token. The attribute k (lower case) is optional and defaults to 1; K (upper case) denotes the number of routes determined by the rules below. When scalesOptional is not empty, K is the second dimension of the scalesOptional shape, and an explicit k>1 must equal K. When scalesOptional is empty, K is k and k must be positive. The rule is the same for quantized inputs (FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT4) and non-quantized inputs. For quantized inputs, K must be positive and the index length must be divisible by K; NUM_ROWS is the index length divided by K. For non-quantized inputs, the output shape is derived with the same rule.</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>Output</td>
        <td>`out` in the formula.</td>
        <td>FLOAT16, BFLOAT16, FLOAT32; BFLOAT16 only when the input expandedX is of a quantized type (FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT4)</td>
        <td>ND</td>
      </tr>
    </tbody>
  </table>

- <term>Kirin X90 processor products</term>, <term>Kirin 9030 processor products</term>: BFLOAT16 is not supported.

## Constraints

- On <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>, non-quantized inputs support zero, copy, and constant experts.
- Each special expert range is a non-overlapping half-open interval `[start, end)` with `0 <= start < end`. When E can be determined, `end <= E`. If bias is supplied, E is its first dimension. In drop-pad mode, E is the first dimension of expandedX, which must match the first dimension of bias if supplied.
- To enable constant expert computation, supply `constant_expert_range`, `expert_idx`, `x`, `alpha1`, `alpha2`, and `v`. The first dimension of each of the last three tensors is the interval length `end - start`. When the range is absent, omit those three tensors or pass empty tensors of shape `(0, H)` for non-quantized inputs.
- Among ACLNN versions, only V5 supports <code>HIFLOAT4</code>, <code>FLOAT4_E2M1</code>, <code>FLOAT8_E4M3FN</code>, and <code>FLOAT8_E5M2</code> inputs.
- For quantized inputs (<code>FLOAT4_E2M1</code>, <code>FLOAT8_E4M3FN</code>, <code>FLOAT8_E5M2</code>, <code>HIFLOAT4</code>): expandedRowIdx has shape <code>[NUM_ROWS*K]</code>. K is resolved in the same way as for non-quantized inputs: when scalesOptional is provided, K is its second dimension (an explicit k>1 must match it); when scalesOptional is absent, K is k (k must then be positive). K must be positive and the index length must be divisible by K; NUM_ROWS is the index length divided by K, independent of the dequantization scale shape. x1/x2/bias must be BFLOAT16; x2 requires x1, and bias requires expertIdx. Invalid routes are skipped entirely, including bias. Output requantization is unsupported.
- Quantized inputs do not support zero, copy, or constant experts. x, alpha1, alpha2, and v must be None; the three special expert ranges must be unset: pass None, an empty list, or [-1, -1].
- For `FLOAT4_E2M1` inputs, H is the logical width and must be positive and even. R is the physical row count of expandedX (dim0 for 2D, E*C for 3D) and can be smaller than NUM_ROWS*K after dropping. expandedX has shape `[R,H]` for dropPadMode 0/2 or `[E,C,H]` for dropPadMode 1/3. expandedXScaleOptional has shape `[R,ceil(H/64),2]` and uses the same physical rows as expandedX. Each scale dequantizes 32 elements.
- For <code>FLOAT8_E4M3FN</code> or <code>FLOAT8_E5M2</code> inputs, H is a positive integer and need not be a multiple of 32. expandedX has shape <code>[R,H]</code> for dropPadMode 0/2 (R is the physical row count of expandedX and can be smaller than NUM_ROWS*K) or <code>[E,C,H]</code> for dropPadMode 1/3 (R=E*C). expandedXScaleOptional has shape <code>[R,CeilAlign(CeilDiv(H,32),2)]</code>, sharing physical rows with expandedX (same layout as the MXFP8 scale output of <code>moe_init_routing_v3</code>); each scale dequantizes 32 consecutive elements of one row, and a tail block with fewer than 32 elements owns a single scale. Routes pointing beyond R are skipped entirely. expandedX and expandedXScaleOptional must be contiguous ND tensors.
- For <code>HIFLOAT4</code> inputs, H is the logical width and must be a positive multiple of 64; R is the physical row count of expandedX (dim0 for 2D, E*C for 3D) and may be smaller than NUM_ROWS*K. Routes outside <code>[0,R)</code> are skipped. expandedXScaleOptional is a FLOAT32 tensor of shape <code>[R,H/64]</code>; scalesOptional holds optional BFLOAT16 routing weights of shape <code>[NUM_ROWS,K]</code>. x1/x2 are <code>[NUM_ROWS,H]</code>, bias is <code>[E,H]</code>, all in BFLOAT16, and the output is BFLOAT16. HIFLOAT4 is supported only on <term>Ascend 960DT products</term>.
- See the [ACLNN V5 documentation](docs/aclnnMoeFinalizeRoutingV5.md) for detailed type, layout, and API constraints.

## Calling Instructions

| Calling Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_moe_finalize_routing_v2.cpp](examples/test_aclnn_moe_finalize_routing_v2.cpp) | Calls the MoeFinalizeRoutingV2 operator through the [aclnnMoeFinalizeRoutingV2](docs/aclnnMoeFinalizeRoutingV2_en.md) API. |
| aclnn V4 API | - | Calls the operator through [aclnnMoeFinalizeRoutingV4](docs/aclnnMoeFinalizeRoutingV4_en.md) API. |
| aclnn V5 API | - | Calls the operator through the [aclnnMoeFinalizeRoutingV5](docs/aclnnMoeFinalizeRoutingV5_en.md) API. |
| PyTorch API | - | Calls the moe_finalize_routing operator through the [moe_finalize_routing](docs/torchapi_moe_finalize_routing_en.md) API. |
