# aclnnGroupedMatmulSwigluQuantWeightNzV3

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:30:40.660Z pushedAt=2026-11-25T07:56:02.093Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not support
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not support
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not support
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not support
<!-- end id6 -->

## Function

- Description: fuse GroupedMatmul, dequant, SwiGLU, and quant. This API is a weight NZ specialized version. It supports the single-tensor MX A8W8, MX A8W4, and A4W4 BF16 output scenarios of Ascend 950PR&950DT products. `weight` must be a 3D FRACTAL_NZ format. A8W8 and A4W4 support transpose and non-transpose weightNZ. MX A8W4 supports only transposed weightNZ. `x` supports only non-transposed input.

- Compared with V2, V3 adds the SwiGLU computation parameters `swigluMode`, `clampLimit`, `gluAlpha`, and `gluBias`, and the MX quantization parameters `roundMode`, `scaleAlg`, and `dstTypeMax`. The quantized output path supports only `swigluMode` 2. The A4W4 BF16 output path supports 0 or 2, and `outputScale` must be nullptr.

- Formula:

  1. Divide `x` into different groups based on `groupList` and `groupListType`, and select the corresponding weight slice for each group.
  2. Execute grouped matmul, and complete MX block dequantization with `xScale` and `weightScale` to obtain the matrix `x_i` for SwiGLU computation:

     $$x_i[m,n] = \sum_{k=0}^{K-1} \left(X_i[m,k] \cdot s_i^X[m,\lfloor k/32\rfloor]\right) \left(W_i[k,n] \cdot s_i^W[\lfloor k/32\rfloor,n]\right)$$

     Here `W_i` indicates the logical `[K,N]` weight. $s_i^X$ and $s_i^W$ are the decoded logical scaling factors. They are broadcast every 32 elements along the K direction according to the MX block rule, and every 64 elements store two E8M0 scales. The scaling occurs before the summation along K. The scale that varies with K cannot be moved after the matrix multiplication result for multiplication.

  3. Split in half along the last dimension. Apply SiLU with clamp and alpha to the first half, and apply the linear branch with clamp and bias to the second half. Then multiply element by element to obtain `swigluOut_i`.
  4. When `smoothScale` is passed in for MX A8W4, first multiply `swigluOut_i[m,j]` by `smoothScale[i,j]` in FP32 precision. Skip this multiplication when it is not passed in. Then output `output` and the E8M0-format `outputScale` according to the existing BF16 round-to-nearest-even and MXFP8 dynamic quantization rules:

     $$V_i = \operatorname{BF16}_{\mathrm{rint}}(swigluOut_i \cdot smoothScale[i,:]),\qquad output, outputScale = DynamicMxQuant(V_i)$$

     `smoothScale[i,:]` is broadcast on the token rows of this expert. It is treated as all ones when absent. The multiplication must occur before BF16 rounding. Do not round the SwiGLU result to BF16 first and then multiply by smooth.

  - `swigluMode` values and formulas:

  - `swigluMode=2`: split in half along the last dimension. The first half is `x_glu`, and the second half is `x_linear`. This API always uses the first half as the activation branch.

    $$x\_glu = x\_glu.clamp(min=None, max=clampLimit)$$

    $$x\_linear = x\_linear.clamp(min=-clampLimit, max=clampLimit)$$

    $$out\_glu = x\_glu * sigmoid(gluAlpha * x\_glu)$$

    $$swigluOut_i = out\_glu * (x\_linear + gluBias)$$

  This API currently always splits along the last dimension. See "Constraints" for specific constraints.

  - In the MXFP8 output scenario, first convert the SwiGLU result after `smoothScale` processing (`swigluOut_i` when not passed in) to BF16 with round-to-nearest-even. Then form a quantization group every 32 elements along the output N axis. Every 64 elements store two E8M0 scales in `outputScale`. Let the BF16 elements of this group be $V_j$, and the maximum absolute value be $a=\max_j |V_j|$. The output type is fixed to FLOAT8_E4M3FN, whose maximum finite value is 448. For a non-zero finite $a$ in the normal representable range, the formulas of the two `scaleAlg` algorithms are:

    - `scaleAlg=0` (OCP): the shared exponent does not carry upward.

      $$e_{\mathrm{OCP}}=\lfloor\log_2 a\rfloor-8,\qquad YScale=2^{e_{\mathrm{OCP}}}$$

      In the normal range, let the BF16 exponent bits of $a$ be $b$ (with bias 127). The corresponding E8M0 encoding is $s=\max(b-8,0)$.

    - `scaleAlg=1` (cuBLAS): first compute the block scaling ratio with the maximum finite value of the target type, then round its exponent up to avoid overflow of the intra-group maximum during quantization.

      $$r=\frac{a}{448},\qquad e_{\mathrm{cuBLAS}}=\lceil\log_2 r\rceil,\qquad YScale=2^{e_{\mathrm{cuBLAS}}}$$

      This API implements this rule on BF16: let the exponent bits of $a$ be $b$ and the 7-bit mantissa be $t$. The E8M0 encoding is $s=\max(b+\mathbf{1}_{t>96}-8,0)$. The threshold $t=96$ corresponds to $448=1.75\times 2^8$. No carry occurs when equal to the threshold.

    - For each element in the group, both algorithms use the corresponding shared scale for quantization:

      $$P_j=\operatorname{cast}_{\mathrm{FLOAT8\_E4M3FN},\mathrm{rint}}\!\left(V_j\times\operatorname{BF16}\!\left(\frac{1}{YScale}\right)\right)$$

      $P_j$ forms `output` in the original positions. The E8M0 encoding $s$ of a finite scale is decoded as $YScale=2^{s-127}$. `dstTypeMax=0.0` indicates the default maximum value 448 of E4M3FN, not division by 0. Non-zero custom values are currently not supported.

  Both non-transposed and transposed `weight` use the `ACL_FORMAT_FRACTAL_NZ` format, distinguished by view stride and physical storage layout. The transpose attribute of `weightScale` must be consistent with `weight`.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call `aclnnGroupedMatmulSwigluQuantWeightNzV3GetWorkspaceSize` to obtain the workspace size required for computation and the executor that contains the operator computation flow. Then call `aclnnGroupedMatmulSwigluQuantWeightNzV3` to execute the computation.

```cpp
aclnnStatus aclnnGroupedMatmulSwigluQuantWeightNzV3GetWorkspaceSize(
    const aclTensor     *x,
    const aclTensorList *weight,
    const aclTensorList *weightScale,
    const aclTensorList *weightAssistMatrix,
    const aclTensor     *bias,
    const aclTensor     *xScale,
    const aclTensor     *smoothScale,
    const aclTensor     *groupList,
    int64_t              dequantMode,
    int64_t              dequantDtype,
    int64_t              quantMode,
    int64_t              groupListType,
    const aclIntArray   *tuningConfigOptional,
    int64_t              swigluMode,
    double               clampLimit,
    double               gluAlpha,
    double               gluBias,
    const char          *roundMode,
    int64_t              scaleAlg,
    double               dstTypeMax,
    aclTensor           *output,
    aclTensor           *outputScale,
    uint64_t            *workspaceSize,
    aclOpExecutor      **executor)
```

```cpp
aclnnStatus aclnnGroupedMatmulSwigluQuantWeightNzV3(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnGroupedMatmulSwigluQuantWeightNzV3GetWorkspaceSize

This API completes input parameter verification, output shape verification, and operator execution flow construction, and returns the workspace size and executor required for execution.

- **Parameters:**

  | Parameter | Input/Output | Description | Instructions | Data Type | Data Format | Dimension | Non-contiguous Tensor |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | x (const aclTensor *) | Input | Activation matrix. | FP8 for A8W8/A8W4; FP4 for A4W4. | FLOAT8_E4M3FN, FLOAT4_E2M1 | ND | 2D, (M, K) | √ |
  | weight (const aclTensorList *) | Input | Grouped weight matrix. | Supports transposed and non-transposed weightNZ. See Constraints for the specific view and storage shape. | FLOAT8_E4M3FN, FLOAT4_E2M1 | FRACTAL_NZ | 3D, (E, K, N) | Supports only the transposed weight view in Constraints |
  | weightScale (const aclTensorList *) | Input | Weight quantization factor. | Corresponds to weight. See Constraints for the specific view and storage shape. | FLOAT8_E8M0 | ND | 4D, (E, ceil(K / 64), N, 2) | √ |
  | weightAssistMatrix (const aclTensorList *) | Input | Weight assist matrix. | Valid data is currently not supported. Pass nullptr, a TensorList of length 0, or a TensorList of length 1 whose unique element is nullptr or a Tensor of shape (0). | - | - | - | - |
  | bias (const aclTensor *) | Input | Matrix multiplication bias. | Currently not supported. Must pass nullptr. | - | - | - | - |
  | xScale (const aclTensor *) | Input | Activation quantization factor. | Every 64 elements along the K direction correspond to two E8M0 scales. | FLOAT8_E8M0 | ND | 3D, (M, ceil(K / 64), 2) | √ |
  | smoothScale (const aclTensor *) | Input | Per-expert smooth quantization factor. | Optional only for MX A8W4. Must pass nullptr in other scenarios. The FP32 SwiGLU result is multiplied by smooth before BF16 rounding and MX quantization. | FLOAT | ND | 2D, (E, N / 2) | √, contiguous conversion at entry |
  | groupList (const aclTensor *) | Input | Grouping information. | Length must be E. Its semantics are determined by groupListType. | INT64 | ND | 1D, (E) | √ |
  | dequantMode (int64_t) | Input | Dequantization mode. | Currently supports only 2, indicating MX dequantization. | - | - | - | - |
  | dequantDtype (int64_t) | Input | GroupedMatmul intermediate result type. | Currently supports only ACL_FLOAT (enum value 0). | - | - | - | - |
  | quantMode (int64_t) | Input | Output quantization mode. | Currently supports only 2, indicating MX quantization. | - | - | - | - |
  | groupListType (int64_t) | Input | Group list interpretation. | 0 indicates cumsum, 1 indicates count. | - | - | - | - |
  | tuningConfigOptional (const aclIntArray *) | Input | Tiling tuning configuration. | Currently not supported. Must pass nullptr or an empty array. | INT64 | - | - | - |
  | swigluMode (int64_t) | Input | SwiGLU computation mode. | Quantized output supports only 2: split in half along the last dimension, with the first half as the activation branch and the second half as the linear branch. A4W4 BF16 output also supports 0. | - | - | - | - |
  | clampLimit (double) | Input | Indicates the clamp upper limit of the SwiGLU intermediate result. | The activation branch clamp upper limit is clampLimit, and the linear branch clamp range is [-clampLimit, clampLimit]. When swigluMode=2, it must be finite, representable by FLOAT, and still greater than 0 after conversion to FLOAT. A4W4 with swigluMode=0 does not use this parameter. | - | - | - | - |
  | gluAlpha (double) | Input | Indicates the scaling factor of the Sigmoid input. | When swigluMode=2, it must be finite and representable by FLOAT. A4W4 with swigluMode=0 does not use this parameter. | - | - | - | - |
  | gluBias (double) | Input | Indicates the bias of the linear branch. | When swigluMode=2, it must be finite and representable by FLOAT. A4W4 with swigluMode=0 does not use this parameter. | - | - | - | - |
  | roundMode (const char *) | Input | MX quantization rounding mode. | Treated as `"rint"` when nullptr or an empty string is passed in. Currently supports only `"rint"`. | - | - | - | - |
  | scaleAlg (int64_t) | Input | MX quantization scale algorithm. | This API currently supports 0 (OCP) and 1 (cuBLAS). Other values cause an error. | - | - | - | - |
  | dstTypeMax (double) | Input | Maximum value of the MX quantization target type. | Currently supports only 0.0 for MXFP8 output. | - | - | - | - |
  | output (aclTensor *) | Output | Computation result. | FP8 quantized result for A8W8/A8W4; BF16 for A4W4. | FLOAT8_E4M3FN, BFLOAT16 | ND | 2D, (M, N / 2) | √ |
  | outputScale (aclTensor *) | Optional Outputs | MXFP8 output scale. | Must be passed in for A8W8/A8W4. Must pass nullptr for A4W4 BF16 output. | FLOAT8_E8M0 | ND | 3D, (M, ceil((N / 2) / 64), 2) | √ |
  | workspaceSize (uint64_t *) | Output | Workspace size on the device side. | Return value. | - | - | - | - |
  | executor (aclOpExecutor **) | Output | Operator executor. | Return value, passed to the second-phase API. | - | - | - | - |

- **Return value**

  `aclnnStatus`: return status code. See [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1150px"><colgroup>
  <col style="width: 220px">
  <col style="width: 120px">
  <col style="width: 810px">
  </colgroup>
  <thead>
    <tr>
      <th>Error Code</th>
      <th>Error code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>x, weight, weightScale, xScale, groupList, output, workspaceSize, or executor is a null pointer. outputScale of A8W8/A8W4 is a null pointer, or the TensorList of weight or weightScale contains a null Tensor.</td>
    </tr>
    <tr>
      <td rowspan="7">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="7">161002</td>
      <td>The data type of the input or output is not within the supported range. A8W8 requires x, weight, and output to be FLOAT8_E4M3FN. For A8W4, weight is FLOAT4_E2M1 and output is still FLOAT8_E4M3FN. For both, xScale, weightScale, and outputScale are FLOAT8_E8M0, and groupList is INT64.</td>
    </tr>
    <tr>
      <td>The dimension, shape, or format of the input or output parameter does not satisfy the constraints. For example, weight is not 3D FRACTAL_NZ format, or the output shape does not match.</td>
    </tr>
    <tr>
      <td>The current device is not a supported product type, or the TensorList length of weight or weightScale is not 1.</td>
    </tr>
    <tr>
      <td>dequantMode, quantMode, and dequantDtype do not satisfy the constraints of 2, 2, and ACL_FLOAT.</td>
    </tr>
    <tr>
      <td>weightAssistMatrix, bias, smoothScale, or tuningConfigOptional passes in content not supported in the current scenario.</td>
    </tr>
    <tr>
      <td>swigluMode of A8W8/A8W4 is not 2, or swigluMode of A4W4 is not 0 or 2. When swigluMode=2, clampLimit, gluAlpha, and gluBias do not satisfy the finiteness and float32 representability constraints, and clampLimit must still be greater than 0 after conversion to float32.</td>
    </tr>
    <tr>
      <td>roundMode, scaleAlg, or dstTypeMax does not satisfy the MXFP8 scenario constraints.</td>
    </tr>
  </tbody>
  </table>

## aclnnGroupedMatmulSwigluQuantWeightNzV3

This API uses the executor returned by the first-phase API to execute the operator computation on the specified stream.

- **Parameters:**

  | Parameter | Input/Output | Description |
  |--------|:---:|------|
  | workspace | Input | Address of the workspace memory allocated on the device |
  | workspaceSize | Input | Workspace size allocated on the device side, obtained by the first-phase API `aclnnGroupedMatmulSwigluQuantWeightNzV3GetWorkspaceSize` |
  | executor | Input | OP executor, including the operator computation process |
  | stream | Input | Stream for executing a task. |

- **Return value**

  `aclnnStatus`: return status code. See [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

### Deterministic Computation

aclnnGroupedMatmulSwigluQuantWeightNzV3 defaults to a deterministic implementation.

### General Constraints

The following constraints apply to MX A8W8 and MX A8W4. The stricter dimension and layout requirements of each scenario are described in the corresponding tables.

- groupList constraint: the shape is `(E)`, the data type is INT64, the format is ND, and the length is E. `groupListType` supports only 0 or 1.
  - `groupListType=0`: groupList must be a non-negative monotonic non-decreasing sequence (cumulative sum), and the last value is not greater than the first dimension M of x.
  - `groupListType=1`: groupList must be a non-negative sequence (size of each group), and the total sum is not greater than M.
  - The output region not specified by groupList does not participate in computation, and its content is not guaranteed. See each scenario constraint table for the handling of the corresponding outputScale.
- `E` indicates the number of experts, which is an integer within the range `[1, 1024]`.
- weight constraint: the TensorList length must be 1, and the first dimension of the unique Tensor is E, carrying all experts. Splitting into multiple Tensors by expert is not supported. Only the layouts listed in each scenario table are supported. Arbitrary non-contiguous weight views are not supported.
- weightScale constraint: the TensorList length must be 1, corresponding to the unique Tensor of weight. The last dimension is fixed to 2, and the transpose attribute must be consistent with weight.
- The transpose attributes of weight and weightScale are distinguished by the view stride. The supported view shape, view stride, and storage layout are described in each scenario table.

### MX A8W4

  <!-- npu="950" id9 -->
  - <term>The following constraints must be met in the MX A8W4 quantization scenario</term>:
    - The data types must meet the requirements in the following table:
          <table style="undefined;table-layout: fixed; width: 1134px"><colgroup>
          <col style="width: 130px">
          <col style="width: 130px">
          <col style="width: 300px">
          <col style="width: 300px">
          <col style="width: 130px">
          <col style="width: 130px">
          <col style="width: 130px">
          </colgroup>
          <thead>
            <tr>
              <th>Quantization scenario</th>
              <th>x</th>
              <th>weight</th>
              <th>weightScale</th>
              <th>xScale</th>
              <th>output</th>
              <th>outputScale</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>MX A8W4</td>
              <td>FLOAT8_E4M3FN</td>
              <td>FLOAT4_E2M1</td>
              <td>FLOAT8_E8M0</td>
              <td>FLOAT8_E8M0</td>
              <td>FLOAT8_E4M3FN</td>
              <td>FLOAT8_E8M0</td>
            </tr>
          </tbody>
          </table>

    - The shape constraints must meet the following table:
          <table style="undefined;table-layout: fixed; width: 1134px"><colgroup>
          <col style="width: 130px">
          <col style="width: 130px">
          <col style="width: 250px">
          <col style="width: 320px">
          <col style="width: 180px">
          <col style="width: 250px">
          <col style="width: 160px">
          </colgroup>
          <thead>
            <tr>
              <th>Quantization scenario</th>
              <th>x</th>
              <th>weight</th>
              <th>weightScale</th>
              <th>xScale</th>
              <th>output</th>
              <th>outputScale</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>MX A8W4</td>
              <td>(M, K)</td>
              <td>When transposing, view: (E, K, N), stride: (K \* N, 1, K), storage: (E, ceil(K / 64), ceil(N / 16), 16, 64)</td>
              <td>When transposing, view: (E, ceil(K / 64), N, 2), stride: (N \* ceil(K / 64) \* 2, 2, ceil(K / 64) * 2, 1), storage: (E, N, ceil(K / 64), 2)</td>
              <td>(M, ceil(K / 64), 2)</td>
              <td>(M, N / 2)</td>
              <td>(M, ceil((N / 2) / 64), 2)</td>
            </tr>
          </tbody>
          </table>

    - The scenario-specific constraints must meet the following table:

      | Constraint | MX A8W4 requirement |
      | --- | --- |
      | M | Must be a positive integer. M=0 is not supported. |
      | K, N | Both must be positive integer multiples of 128. |
      | weight and weightScale layout | Only the transposed weightNZ and the matching transposed weightScale in the table above are supported. Non-transposed weight is not supported. |
      | FP4 storage | C0 is 64. The storage dimension counts logical FP4 elements, and each byte packs two FP4 elements. The C0=32 layout of FP8 cannot be used as a substitute. |
      | smoothScale | Can be nullptr. When non-null, it must be FLOAT, ND, `(E,N/2)`. `(E)`, `(N/2)`, or other broadcast shapes are not accepted. Non-contiguous input is supported. |
  <!-- end id9 -->

- `x` is fixed to FLOAT8_E4M3FN, and `weight` is fixed to FLOAT4_E2M1 FRACTAL_NZ. FLOAT8_E5M2, FLOAT4_E1M2, or ND weight is not accepted. `xScale`, `weightScale`, and `outputScale` are all FLOAT8_E8M0, and `output` is fixed to FLOAT8_E4M3FN.
- Currently supports only a single tensor carrying all experts, and only `transposeWeight=true`, identified by the view stride of weight and weightScale. No transpose parameter is exposed separately.
- The weight view at the API entry is `(E, K, N)`. The transposed stride is `(K*N, 1, K)`, and the physical storage is `(E, ceil(K/64), ceil(N/16), 16, 64)`. The C0 of FP4 is 64, and the 32 of FP8 cannot be reused. The storage dimension counts FP4 elements, and each byte packs two FP4 elements.
- The entry view of weightScale is `(E, ceil(K/64), N, 2)`. The transposed stride is `(N*ceil(K/64)*2, 2, ceil(K/64)*2, 1)`, corresponding to storage `(E, N, ceil(K/64), 2)`. The transpose attribute of weight and weightScale must be consistent. The entry reuses the existing transpose normalization and scale contiguous conversion functions.
- `E` ranges from `[1,1024]`. `M` is a positive integer. `K` and `N` are positive integer multiples of 128. The shapes and grouping semantics of `xScale`, output, and groupList are consistent with the A8W8 rules below.
- `smoothScale` can be nullptr. When non-null, it must be strictly FLOAT, ND, `(E,N/2)`. `(E)`, `(N/2)`, or other broadcast shapes are not accepted. Non-contiguous input is supported. The entry checks the storage boundary, performs contiguous conversion, and passes it to the existing execution function.
- Supports only `swigluMode=2`, `dequantMode=2`, `dequantDtype=ACL_FLOAT`, `quantMode=2`, `roundMode="rint"` (nullptr or an empty string takes the default value), `scaleAlg=0/1`, and `dstTypeMax=0.0`.

### Existing MX A8W8

  <!-- npu="950" id7 -->
  - <term>Ascend 950PR&950DT products</term>:
    - The following constraints must be met in the MX quantization scenario:
        - The data types must meet the requirements in the following table:
          <table style="undefined;table-layout: fixed; width: 1134px"><colgroup>
          <col style="width: 130px">
          <col style="width: 130px">
          <col style="width: 300px">
          <col style="width: 300px">
          <col style="width: 130px">
          <col style="width: 130px">
          <col style="width: 130px">
          </colgroup>
          <thead>
            <tr>
              <th>MX quantization scenario</th>
              <th>x</th>
              <th>weight</th>
              <th>weightScale</th>
              <th>xScale</th>
              <th>output</th>
              <th>outputScale</th>
            </tr></thead>
          <tbody>
            <tr>
              <td>MXFP8</td>
              <td>FLOAT8_E4M3FN</td>
              <td>FLOAT8_E4M3FN</td>
              <td>FLOAT8_E8M0</td>
              <td>FLOAT8_E8M0</td>
              <td>FLOAT8_E4M3FN</td>
              <td>FLOAT8_E8M0</td>
            </tr>
          </tbody>
          </table>

        - The shape constraints must meet the following table:
          <table style="undefined;table-layout: fixed; width: 1134px"><colgroup>
          <col style="width: 130px">
          <col style="width: 130px">
          <col style="width: 250px">
          <col style="width: 320px">
          <col style="width: 180px">
          <col style="width: 250px">
          <col style="width: 160px">
          </colgroup>
          <thead>
            <tr>
              <th>MX quantization scenario</th>
              <th>x</th>
              <th>weight</th>
              <th>weightScale</th>
              <th>xScale</th>
              <th>output</th>
              <th>outputScale</th>
            </tr></thead>
          <tbody>
            <tr>
              <td>MXFP8</td>
              <td>(M, K)</td>
              <td>When transposing, view: (E, K, N), stride: (K * N, 1, K), storage: (E, ceil(K / 32), ceil(N / 16), 16, 32)<br>
              When non-transposing, view: (E, K, N), stride: (K * N, N, 1), storage: (E, ceil(N / 32), ceil(K / 16), 16, 32)</td>
              <td>When transposing, view: (E, ceil(K / 64), N, 2), stride: (N * ceil(K / 64) * 2, 2, ceil(K / 64) * 2, 1), storage: (E, N, ceil(K / 64), 2)<br>
              When non-transposing, view: (E, ceil(K / 64), N, 2), stride: (ceil(K / 64) * N * 2, N * 2, 2, 1), storage: (E, ceil(K / 64), N, 2)</td>
              <td>(M, ceil(K / 64), 2)</td>
              <td>(M, N / 2)</td>
              <td>(M, ceil((N / 2) / 64), 2)</td>
            </tr>
          </tbody>
          </table>

        - The scenario-specific constraints must meet the following table:

          | Constraint | MX A8W8 requirement |
          | --- | --- |
          | M | M=0 is supported. An empty output is returned when the other parameters are valid, and the workspace size is 0. |
          | K | Must be a positive integer, with no additional alignment requirement. |
          | N | Must be a positive integer multiple of 64. |
          | smoothScale | Must be nullptr. |

        - Transposed and non-transposed weight and weightScale have the same view shape, but different view stride and storage layout. The transpose attribute is distinguished by the view stride.
        - `E` indicates the number of experts, an integer within the range `[1, 1024]`.
        - `M` indicates the number of rows of x, and must be a non-negative integer.
        - `K` indicates the matrix multiplication reduction dimension, and must be a positive integer.
        - `N` indicates the number of columns of the GroupedMatmul result, and must be a positive integer and an integer multiple of 64.
        - When `M=0` and other parameters are valid, an empty output is returned and the workspace size is 0.

        - weight constraint: the TensorList length must be 1, and the first dimension of the unique Tensor is E, carrying all experts. Splitting into multiple Tensors by expert is not supported. Only the non-transposed or transposed layouts listed in the table above are supported. Arbitrary non-contiguous weight views are not supported.
        - weightScale constraint: the TensorList length must be 1, corresponding to the unique Tensor of weight. The last dimension is fixed to 2, and the transpose attribute must be consistent with weight.
        - groupList constraint: the length is E, and `groupListType` supports only 0 or 1.
            - `groupListType=0`: groupList must be a non-negative monotonic non-decreasing sequence (cumulative sum), and the last value is not greater than the first dimension of the tensor in x.
            - `groupListType=1`: groupList must be a non-negative sequence (size of each group), and the total sum is not greater than the first dimension of the tensor in x.
            - The output region not specified by groupList does not participate in computation, and its content is not guaranteed. In the MXFP8 scenario, the corresponding outputScale is filled with encoding 0. In the MX A8W4 scenario, the content of the corresponding outputScale is not guaranteed.
  <!-- end id7 -->

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

<!-- npu="950" id8 -->
- <term>Ascend 950PR&950DT products</term>:

  ```cpp
  #include <algorithm>
  #include <cstdint>
  #include <cstdio>
  #include <exception>
  #include <fstream>
  #include <memory>
  #include <string>
  #include <vector>

  #include "acl/acl.h"
  #include "aclnnop/aclnn_grouped_matmul_swiglu_quant_weight_nz_v3.h"

  namespace {
  constexpr int64_t SHAPE_PRODUCT_IDENTITY = 1;
  constexpr int64_t ELEMENT_STRIDE = 1;
  constexpr int64_t LAST_DIM_OFFSET = 1;
  constexpr int64_t PENULTIMATE_DIM_OFFSET = 2;
  constexpr int64_t DEFAULT_PRINT_ELEMENTS = 32;
  constexpr int64_t OUTPUT_PRINT_ELEMENTS = 64;
  constexpr int64_t NZ_K0 = 16;
  constexpr int64_t NZ_C0 = 32;
  constexpr int64_t MX_GROUP_SIZE = 64;
  constexpr int64_t SCALE_PAIR_SIZE = 2;
  constexpr int64_t SWIGLU_SPLIT_FACTOR = 2;
  constexpr size_t SINGLE_TENSOR_COUNT = 1;
  constexpr uint8_t E8M0_ONE = 127;
  constexpr size_t X_PATTERN_MULTIPLIER = 7;
  constexpr size_t X_PATTERN_OFFSET = 3;
  constexpr size_t WEIGHT_PATTERN_MULTIPLIER = 5;
  constexpr size_t WEIGHT_PATTERN_OFFSET = 1;
  constexpr int ARG_TRANSPOSE = 1;
  constexpr int ARG_DUMP_PREFIX = 2;
  constexpr int ARG_SCALE_ALG = 3;
  constexpr int MAX_ARGUMENT_COUNT = 4;
  constexpr int INVALID_ARGUMENT_EXIT = 2;
  constexpr int64_t SCALE_ALG_CUBLAS = 1;
  } // namespace

  #define CHECK_RET(cond, return_expr) \
      do { \
          if (!(cond)) { \
              return_expr; \
          } \
      } while (0)

  #define LOG_PRINT(message, ...) \
      do { \
          printf(message, ##__VA_ARGS__); \
      } while (0)

  int64_t GetShapeSize(const std::vector<int64_t> &shape)
  {
      int64_t shapeSize = SHAPE_PRODUCT_IDENTITY;
      for (auto v : shape) {
          shapeSize *= v;
      }
      return shapeSize;
  }

  template <typename T1, typename T2>
  auto Ceil(T1 a, T2 b) -> T1
  {
      if (b == 0) {
          return a;
      }
      return (a + b - LAST_DIM_OFFSET) / b;
  }

  int Init(int32_t deviceId, aclrtStream *stream)
  {
      auto ret = aclInit(nullptr);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ret=%d\n", ret); return ret);
      ret = aclrtSetDevice(deviceId);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ret=%d\n", ret); aclFinalize(); return ret);
      ret = aclrtCreateStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ret=%d\n", ret); aclrtResetDevice(deviceId);
                aclFinalize(); return ret);
      return ACL_SUCCESS;
  }

  template <typename T>
  int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &logicalShape,
                      const std::vector<int64_t> &storageShape, void **deviceAddr, aclDataType dataType,
                      aclFormat formatType, aclTensor **tensor, const std::vector<int64_t> *customStrides = nullptr)
  {
      uint64_t size = GetShapeSize(storageShape) * sizeof(T);
      auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ret=%d\n", ret); return ret);
      ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ret=%d\n", ret); return ret);
      std::vector<int64_t> strides(logicalShape.size(), ELEMENT_STRIDE);
      for (int64_t i = logicalShape.size() - PENULTIMATE_DIM_OFFSET; i >= 0; --i) {
          strides[i] = logicalShape[i + LAST_DIM_OFFSET] * strides[i + LAST_DIM_OFFSET];
      }
      if (customStrides != nullptr) {
          strides = *customStrides;
      }
      *tensor = aclCreateTensor(logicalShape.data(), logicalShape.size(), dataType, strides.data(), 0, formatType,
                                storageShape.data(), storageShape.size(), *deviceAddr);
      CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return ACL_ERROR_FAILURE);
      return ACL_SUCCESS;
  }

  template <typename T>
  int CreateAclTensorND(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                        aclDataType dataType, aclTensor **tensor)
  {
      return CreateAclTensor(hostData, shape, shape, deviceAddr, dataType, ACL_FORMAT_ND, tensor);
  }

  template <typename T>
  void PrintVector(const std::vector<T> &data, const std::string &name, int64_t printNum = DEFAULT_PRINT_ELEMENTS)
  {
      LOG_PRINT("======== %s ========\n", name.c_str());
      int64_t size = static_cast<int64_t>(data.size());
      int64_t limit = std::min(size, printNum);
      for (int64_t i = 0; i < limit; ++i) {
          LOG_PRINT("%s[%ld] = %d\n", name.c_str(), i, static_cast<int32_t>(data[i]));
      }
      LOG_PRINT("\n");
  }

  bool DumpFile(const std::string &path, const std::vector<uint8_t> &data)
  {
      std::ofstream outputFile(path, std::ios::binary);
      if (!outputFile.is_open()) {
          LOG_PRINT("failed to open dump file: %s\n", path.c_str());
          return false;
      }
      outputFile.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
      outputFile.flush();
      if (!outputFile.good()) {
          LOG_PRINT("failed to write or flush dump file: %s\n", path.c_str());
          return false;
      }
      return true;
  }

  int RunExample(bool transposeWeight, const std::string &dumpPrefix, int64_t scaleAlg, aclrtStream stream)
  {
      // 2. Construct the input and output Tensors. Adjust the weightScale view when the weight is transposed.
      constexpr int64_t dequantMode = 2;
      const int64_t dequantDtype = ACL_FLOAT;
      constexpr int64_t quantMode = 2;
      const int64_t groupListType = 0;
      constexpr int64_t swigluMode = 2;
      constexpr double clampLimit = 7.0;
      constexpr double gluAlpha = 1.702;
      constexpr double gluBias = 1.0;
      const char *roundMode = "rint";
      const double dstTypeMax = 0.0;
      const aclTensorList *weightAssistMatrix = nullptr;
      const aclTensor *bias = nullptr;
      const aclTensor *smoothScale = nullptr;
      const aclIntArray *tuningConfigOptional = nullptr;
      constexpr int64_t E = 1;
      constexpr int64_t M = 2048;
      constexpr int64_t K = 64;
      constexpr int64_t N = 128;

      std::vector<int64_t> xShape = {M, K};
      // The API entry view is always [E, K, N]. A transposed (ZN) weight is
      // distinguished by its view stride and physical FRACTAL_NZ storage.
      std::vector<int64_t> weightLogicalShape = {E, K, N};
      std::vector<int64_t> weightStorageShape =
          transposeWeight ? std::vector<int64_t>{E, Ceil(K, NZ_C0), Ceil(N, NZ_K0), NZ_K0, NZ_C0} :
                            std::vector<int64_t>{E, Ceil(N, NZ_C0), Ceil(K, NZ_K0), NZ_K0, NZ_C0};
      const int64_t scaleK = Ceil(K, MX_GROUP_SIZE);
      std::vector<int64_t> weightScaleShape = {E, scaleK, N, SCALE_PAIR_SIZE};
      std::vector<int64_t> weightScaleStorageShape =
          transposeWeight ? std::vector<int64_t>{E, N, scaleK, SCALE_PAIR_SIZE} : weightScaleShape;
      std::vector<int64_t> xScaleShape = {M, Ceil(K, MX_GROUP_SIZE), SCALE_PAIR_SIZE};
      std::vector<int64_t> groupListShape = {E};
      std::vector<int64_t> outputShape = {M, N / SWIGLU_SPLIT_FACTOR};
      std::vector<int64_t> outputScaleShape = {M, Ceil(N / SWIGLU_SPLIT_FACTOR, MX_GROUP_SIZE), SCALE_PAIR_SIZE};

      constexpr uint8_t fp8Pattern[] = {0x38, 0xb8, 0x40, 0x30, 0xc0, 0x28, 0x3c, 0xbc, 0x48, 0xc8, 0x50, 0x20};
      std::vector<uint8_t> xHostData(GetShapeSize(xShape));
      std::vector<uint8_t> weightHostData(GetShapeSize(weightStorageShape));
      for (size_t i = 0; i < xHostData.size(); ++i) {
          xHostData[i] =
              fp8Pattern[(i * X_PATTERN_MULTIPLIER + X_PATTERN_OFFSET) % (sizeof(fp8Pattern) / sizeof(fp8Pattern[0]))];
      }
      for (size_t i = 0; i < weightHostData.size(); ++i) {
          weightHostData[i] = fp8Pattern[(i * WEIGHT_PATTERN_MULTIPLIER + WEIGHT_PATTERN_OFFSET) %
                                         (sizeof(fp8Pattern) / sizeof(fp8Pattern[0]))];
      }
      std::vector<uint8_t> weightScaleHostData(GetShapeSize(weightScaleShape), E8M0_ONE);
      std::vector<uint8_t> xScaleHostData(GetShapeSize(xScaleShape), E8M0_ONE);
      std::vector<int64_t> groupListHostData = {M};
      std::vector<uint8_t> outputHostData(GetShapeSize(outputShape), 0);
      std::vector<uint8_t> outputScaleHostData(GetShapeSize(outputScaleShape), 0);

      void *xDeviceAddr = nullptr;
      void *weightDeviceAddr = nullptr;
      void *weightScaleDeviceAddr = nullptr;
      void *xScaleDeviceAddr = nullptr;
      void *groupListDeviceAddr = nullptr;
      void *outputDeviceAddr = nullptr;
      void *outputScaleDeviceAddr = nullptr;

      aclTensor *x = nullptr;
      aclTensor *weightTensor = nullptr;
      aclTensor *weightScaleTensor = nullptr;
      aclTensor *xScale = nullptr;
      aclTensor *groupList = nullptr;
      aclTensor *output = nullptr;
      aclTensor *outputScale = nullptr;

      aclTensorList *weight = nullptr;
      aclTensorList *weightScale = nullptr;

      auto ret = CreateAclTensorND<uint8_t>(xHostData, xShape, &xDeviceAddr, ACL_FLOAT8_E4M3FN, &x);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> xTensorPtr(x, aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void *)> xDeviceAddrPtr(xDeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      std::vector<int64_t> weightViewStrides = transposeWeight ? std::vector<int64_t>{K * N, ELEMENT_STRIDE, K} :
                                                                 std::vector<int64_t>{K * N, N, ELEMENT_STRIDE};
      ret = CreateAclTensor<uint8_t>(weightHostData, weightLogicalShape, weightStorageShape, &weightDeviceAddr,
                                     ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, &weightTensor, &weightViewStrides);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> weightTensorPtr(weightTensor, aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void *)> weightDeviceAddrPtr(weightDeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      aclTensor *weightArray[] = {weightTensor};
      weight = aclCreateTensorList(weightArray, SINGLE_TENSOR_COUNT);
      CHECK_RET(weight != nullptr, LOG_PRINT("aclCreateTensorList(weight) failed\n"); return ACL_ERROR_FAILURE);
      std::unique_ptr<aclTensorList, aclnnStatus (*)(const aclTensorList *)> weightTensorListPtr(weight,
                                                                                                 aclDestroyTensorList);
      // aclDestroyTensorList also destroys its member tensors.
      weightTensorPtr.release();
      // The ZN scale view is obtained by transposing an [E, N, scaleK, 2]
      // source. Its API entry view remains [E, scaleK, N, 2].
      std::vector<int64_t> weightScaleViewStrides =
          transposeWeight ?
              std::vector<int64_t>{N * scaleK * SCALE_PAIR_SIZE, SCALE_PAIR_SIZE, scaleK * SCALE_PAIR_SIZE,
                                   ELEMENT_STRIDE} :
              std::vector<int64_t>{scaleK * N * SCALE_PAIR_SIZE, N * SCALE_PAIR_SIZE, SCALE_PAIR_SIZE, ELEMENT_STRIDE};
      ret =
          CreateAclTensor<uint8_t>(weightScaleHostData, weightScaleShape, weightScaleStorageShape, &weightScaleDeviceAddr,
                                   ACL_FLOAT8_E8M0, ACL_FORMAT_ND, &weightScaleTensor, &weightScaleViewStrides);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> weightScaleTensorPtr(weightScaleTensor,
                                                                                          aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void *)> weightScaleDeviceAddrPtr(weightScaleDeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      aclTensor *weightScaleArray[] = {weightScaleTensor};
      weightScale = aclCreateTensorList(weightScaleArray, SINGLE_TENSOR_COUNT);
      CHECK_RET(weightScale != nullptr, LOG_PRINT("aclCreateTensorList(weightScale) failed\n"); return ACL_ERROR_FAILURE);
      std::unique_ptr<aclTensorList, aclnnStatus (*)(const aclTensorList *)> weightScaleTensorListPtr(
          weightScale, aclDestroyTensorList);
      weightScaleTensorPtr.release();

      ret = CreateAclTensorND<uint8_t>(xScaleHostData, xScaleShape, &xScaleDeviceAddr, ACL_FLOAT8_E8M0, &xScale);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> xScaleTensorPtr(xScale, aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void *)> xScaleDeviceAddrPtr(xScaleDeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      ret = CreateAclTensorND<int64_t>(groupListHostData, groupListShape, &groupListDeviceAddr, ACL_INT64, &groupList);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> groupListTensorPtr(groupList, aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void *)> groupListDeviceAddrPtr(groupListDeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      ret = CreateAclTensorND<uint8_t>(outputHostData, outputShape, &outputDeviceAddr, ACL_FLOAT8_E4M3FN, &output);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> outputTensorPtr(output, aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void *)> outputDeviceAddrPtr(outputDeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      ret = CreateAclTensorND<uint8_t>(outputScaleHostData, outputScaleShape, &outputScaleDeviceAddr, ACL_FLOAT8_E8M0,
                                       &outputScale);
      std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> outputScaleTensorPtr(outputScale, aclDestroyTensor);
      std::unique_ptr<void, aclError (*)(void *)> outputScaleDeviceAddrPtr(outputScaleDeviceAddr, aclrtFree);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      // 3. The first-phase API completes verification and obtains the workspace size and executor.
      uint64_t workspaceSize = 0;
      aclOpExecutor *executor = nullptr;
      ret = aclnnGroupedMatmulSwigluQuantWeightNzV3GetWorkspaceSize(
          x, weight, weightScale, weightAssistMatrix, bias, xScale, smoothScale, groupList, dequantMode, dequantDtype,
          quantMode, groupListType, tuningConfigOptional, swigluMode, clampLimit, gluAlpha, gluBias, roundMode, scaleAlg,
          dstTypeMax, output, outputScale, &workspaceSize, &executor);

      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ret=%d\n", ret); return ret);
      LOG_PRINT("workspaceSize = %lu\n", workspaceSize);
      void *workspaceAddr = nullptr;
      if (workspaceSize > 0) {
          ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("workspace malloc failed\n"); return ret);
      }
      std::unique_ptr<void, aclError (*)(void *)> workspacePtr(workspaceAddr, aclrtFree);

      // 4. The second-phase API executes the operator, then synchronizes and reads the output.
      ret = aclnnGroupedMatmulSwigluQuantWeightNzV3(workspaceAddr, workspaceSize, executor, stream);
      // Synchronize even if launch reports an error, before releasing device buffers.
      const auto syncRet = aclrtSynchronizeStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("run op failed. ret=%d\n", ret); return ret);
      CHECK_RET(syncRet == ACL_SUCCESS, LOG_PRINT("sync stream failed. ret=%d\n", syncRet); return syncRet);

      LOG_PRINT("run success\n");

      ret = aclrtMemcpy(outputHostData.data(), outputHostData.size() * sizeof(uint8_t), outputDeviceAddr,
                        outputHostData.size() * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);

      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy output failed. ret=%d\n", ret); return ret);

      ret = aclrtMemcpy(outputScaleHostData.data(), outputScaleHostData.size() * sizeof(uint8_t), outputScaleDeviceAddr,
                        outputScaleHostData.size() * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy outputScale failed. ret=%d\n", ret); return ret);

      PrintVector<uint8_t>(outputHostData, "output", MX_GROUP_SIZE);

      PrintVector<uint8_t>(outputScaleHostData, "outputScale", MX_GROUP_SIZE);

      if (!dumpPrefix.empty()) {
          CHECK_RET(DumpFile(dumpPrefix + "_output.bin", outputHostData), return ACL_ERROR_FAILURE);
          CHECK_RET(DumpFile(dumpPrefix + "_output_scale.bin", outputScaleHostData), return ACL_ERROR_FAILURE);
          LOG_PRINT("dumpPrefix=%s\n", dumpPrefix.c_str());
      }

      // Tensor lists, tensors, workspace and device buffers are released by RAII
      // before main destroys the stream and resets the device.
      return ACL_SUCCESS;
  }

  int main(int argc, char **argv)
  {
      bool transposeWeight = false;
      int64_t scaleAlg = 0;
      const std::string dumpPrefix = argc > ARG_DUMP_PREFIX ? argv[ARG_DUMP_PREFIX] : "";
      try {
          const std::string transposeArg = argc > ARG_TRANSPOSE ? argv[ARG_TRANSPOSE] : "0";
          const std::string scaleAlgArg = argc > ARG_SCALE_ALG ? argv[ARG_SCALE_ALG] : "0";
          if (argc > MAX_ARGUMENT_COUNT || (transposeArg != "0" && transposeArg != "1") ||
              (scaleAlgArg != "0" && scaleAlgArg != "1")) {
              LOG_PRINT("usage: %s [transposeWeight: 0|1] [dumpPrefix] [scaleAlg: 0|1]\n", argv[0]);
              return INVALID_ARGUMENT_EXIT;
          }
          transposeWeight = transposeArg == "1";
          scaleAlg = scaleAlgArg == "1" ? SCALE_ALG_CUBLAS : 0;
      } catch (const std::exception &error) {
          LOG_PRINT("invalid arguments: %s\n", error.what());
          return INVALID_ARGUMENT_EXIT;
      }

      // 1. Initialize the Device and Stream.
      const int32_t deviceId = 0;
      aclrtStream stream = nullptr;
      auto ret = Init(deviceId, &stream);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      try {
          ret = RunExample(transposeWeight, dumpPrefix, scaleAlg, stream);
      } catch (const std::exception &error) {
          LOG_PRINT("example failed: %s\n", error.what());
          ret = ACL_ERROR_FAILURE;
      }

      // 5. Release the Device and Stream. Tensor, TensorList, and workspace are released in RunExample.
      const auto destroyRet = aclrtDestroyStream(stream);
      const auto resetRet = aclrtResetDevice(deviceId);
      const auto finalizeRet = aclFinalize();
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      CHECK_RET(destroyRet == ACL_SUCCESS, LOG_PRINT("aclrtDestroyStream failed. ret=%d\n", destroyRet);
                return destroyRet);
      CHECK_RET(resetRet == ACL_SUCCESS, LOG_PRINT("aclrtResetDevice failed. ret=%d\n", resetRet); return resetRet);
      CHECK_RET(finalizeRet == ACL_SUCCESS, LOG_PRINT("aclFinalize failed. ret=%d\n", finalizeRet); return finalizeRet);
      LOG_PRINT("resource cleanup success\n");
      return ACL_SUCCESS;
  }
  ```
<!-- end id8 -->
