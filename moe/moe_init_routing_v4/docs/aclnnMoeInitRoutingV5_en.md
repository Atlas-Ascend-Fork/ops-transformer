# aclnnMoeInitRoutingV5

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:47:44.671Z pushedAt=2026-11-25T07:56:02.241Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- API function: performs MoE routing computation. It performs routing based on the computation result of [aclnnMoeGatingTopKSoftmaxV2](../../moe_gating_top_k_softmax_v2/docs/aclnnMoeGatingTopKSoftmaxV2_en.md), and supports non-quantization, static quantization, and dynamic quantization modes. Compared with the V4 API [aclnnMoeInitRoutingV4](./aclnnMoeInitRoutingV4_en.md), this API introduces the following function changes. The semantics of the remaining input parameters, the output meanings, and the constraints are consistent with V4. Select an appropriate API according to the actual case:<br>
  <ol><li>Adds the input parameter scaleAlg to select the scale algorithm during quantization. The value 0 indicates the default algorithm, and the calculation result is consistent with aclnnMoeInitRoutingV4. The value 1 indicates another group of scale thresholds, which is effective only in supported quantization scenarios. Other scenarios must pass 0.</li></ol>

  Note: This API and V4 share the same GEIR operator MoeInitRoutingV4. V5 only appends scale_alg to its attributes. The two can be selected as needed in the same graph. When scaleAlg is 0, the behavior is completely consistent with V4.

- Formula:

  1.Sort the input expertIdx to obtain the sorted result sortedExpertIdx and the corresponding index sortedRowIdx:

    $$
    sortedExpertIdx, sortedRowIdx=keyValueSort(expertIdx,rowIdx)
    $$

  2.Perform position mapping based on sortedRowIdx to obtain expandedRowIdxOut:
    - When rowIdxType equals 1, output the scatter index

      $$
      expandedRowIdxOut[i]=sortedRowIdx[i]
      $$

    - When rowIdxType equals 0, the gather index is output

      $$
      expandedRowIdxOut[sortedRowIdx[i]]=i
      $$

  3.Compute the histogram result for each expert in sortedExpertIdx to obtain expertTokensCountOrCumsumOutOptional:

    $$
    expertTokensCountOrCumsumOutOptional[i]=Histogram(sortedExpertIdx)
    $$

  4.If quantMode is not -1, compute the quantization result:
     - Static quantization

     $$
     quantResult=round((x∗scaleOptional)+offsetOptional)
     $$

    - Dynamic quant:
        - If scale is not passed in:

            $$
            dynamicQuantScaleOutOptional = row\_max(abs(x)) / 127
            $$

            $$
            quantResult = round(x / dynamicQuantScaleOutOptional)
            $$

        - If scale is input:

            $$
            dynamicQuantScaleOutOptional = row\_max(abs(x * scaleOptional)) / 127
            $$

            $$
            quantResult = round(x / dynamicQuantScaleOutOptional)
            $$

        - When quantMode is 13, dynamic quantization uses a symmetric quantization range of [-8, 7]. The denominator in the scale calculation is 7. Every two INT4 values in the quantization result are packed into 1 byte along the H dimension.

  5.If the active expert range is the full expert range, token index movement follows the Scatter index; otherwise, token index movement follows the Gather index. When dropPadMode is 1, the number of tokens to be processed by each expert is aligned to expertCapacity. Tokens exceeding expertCapacity are dropped, and the insufficient ones are padded with 0. expandedXOut is obtained:
    - Non-quantized scenario
      - Index movement by Scatter index

      $$
      expandedXOut[i]=x[scatterRowIdx[i] // K]
      $$

      - Index movement by Gather index

      $$
      expandedXOut[gatherRowIdx[i]]=x[i // K]
      $$

    - Quantization scenario
      - Index movement by Scatter index

      $$
      expandedXOut[i]=quantResult[scatterRowIdx[i] // K]
      $$

      - Index movement by Gather index

      $$
      expandedXOut[gatherRowIdx[i]]=quantResult[i // K]
      $$

  6.If the input topkWeight is passed in, rearrange topkWeight according to the sorted indices, so that expandedTopkWeightOut and expandedXOut are in one-to-one correspondence:
    - Dropless scenario (dropPadMode=0)

      $$
      expandedTopkWeightOut[i] = topkWeight[sortedRowIdx[i]], \quad 0 \le i < effectiveNum
      $$

      where effectiveNum is:

      $$
      effectiveNum = availableIdxNum
      $$

    - DropPad scenario (dropPadMode=1)

      $$
      expandedTopkWeightOut[dstIdx] = topkWeight[globalSortIdx], \quad dstIdx \ne -1
      $$

      where globalSortIdx is the position of expertIdx in the flatten layout (that is, globalSortIdx = rowIdx * K + colIdx, corresponding to topkWeight[rowIdx, colIdx]), dstIdx is the destination index at the corresponding position in expandedRowIdxOut, and the unallocated expert capacity positions in expandedTopkWeightOut are filled with 0.

  7.expandedRowIdxOut has availableIdxNum valid elements, which is calculated as the number of elements in expertIdx within the range of activeExpertRangeOptional

    $$
    availableIdxNum = |\{x\in expertIdx| expert\_start \le x<expert\_end \ \}|
    $$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnMoeInitRoutingV5GetWorkspaceSize" API to obtain the input parameters, calculate the required workspace size, and obtain the executor that contains the operator computation process. Then call the "aclnnMoeInitRoutingV5" API to execute the computation.

```Cpp
aclnnStatus aclnnMoeInitRoutingV5GetWorkspaceSize(
  const aclTensor   *x,
  const aclTensor   *expertIdx,
  const aclTensor   *scaleOptional,
  const aclTensor   *offsetOptional,
  const aclTensor   *activeNumOptional,
  const aclTensor   *topkWeightOptional,
  int64_t            expertCapacity,
  int64_t            expertNum,
  int64_t            dropPadMode,
  int64_t            expertTokensNumType,
  bool               expertTokensNumFlag,
  int64_t            quantMode,
  const aclIntArray *activeExpertRangeOptional,
  int64_t            rowIdxType,
  int64_t            scaleAlg,
  const aclTensor   *expandedXOut,
  const aclTensor   *expandedRowIdxOut,
  const aclTensor   *expertTokensCountOrCumsumOut,
  const aclTensor   *expandedScaleOut,
  const aclTensor   *expandedTopkWeightOut,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```Cpp
aclnnStatus aclnnMoeInitRoutingV5(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnMoeInitRoutingV5GetWorkspaceSize

- **Parameters**:

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 158px">
  <col style="width: 120px">
  <col style="width: 333px">
  <col style="width: 400px">
  <col style="width: 212px">
  <col style="width: 100px">
  <col style="width: 107px">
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
      <th>Shape</th>
      <th>Non-contiguous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x (aclTensor)</td>
      <td>Input</td>
      <td>MoE input, that is, the token feature input.</td>
      <td>The shape is (NUM_ROWS, H).</td>
      <td><ul>
        <li>quantMode=-1: supports FLOAT16, BFLOAT16, FLOAT32, INT8, HIFLOAT8, FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2;</li>
        <li>quantMode=0, 1: supports FLOAT16, BFLOAT16, FLOAT32;</li>
        <li>quantMode=2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 14, 15, 16, 17: supports FLOAT16, BFLOAT16;</li>
        <li>quantMode=13: supports FLOAT32, BFLOAT16;</li>
        </ul></td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>expertIdx (aclTensor)</td>
      <td>Input</td>
      <td>The K experts that process each row of features. The expert ID of each element must not exceed the number of experts.</td>
      <td>The shape is (NUM_ROWS, K).</td>
      <td>INT32</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scaleOptional (aclTensor)</td>
      <td>Input</td>
      <td>Indicates the parameter used to calculate the quantization result.</td>
      <td><ul>
        <li>If not input, scale is not used in the computation.</li>
        <li>In non-quantization scenarios, it is an optional input. If input, it must be a 1D tensor with the shape (NUM_ROWS,) and the type FLOAT32. When the input x data type is FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2, if input, it must be a 3D tensor with the shape (NUM_ROWS, CeilDiv(H, 64), 2) and the type FLOAT8_E8M0.</li>
        <li>In static quantization scenarios, it must be input. The input requirement is a 1D tensor with the shape [1, ].</li>
        <li>In the INT8 dynamic quantization scenario where quantMode is 1, it is an optional input. If input, it must be a 2D tensor with the shape (expertEnd-expertStart, H). In the INT4 dynamic quantization scenario where quantMode is 13, it is an optional input. If input, the shape must be (1, H), indicating a smooth scale broadcast along the H dimension.</li>
        <li>In MXFP8 quantization scenarios (quantMode is 2 or 3), it is not input.</li>
        <li>In HIF8 direct conversion and HIF8 PERTOKEN quantization scenarios (quantMode is 6 or 8), it is not input.</li>
        <li>In the HIF8 PERTENSOR quantization scenario (quantMode is 7), it must be input. The input requirement is a 1D tensor with the shape [1, ].</li>
        <li>In the MXFP4 quantization scenario (quantMode is 9), it is not input.</li>
        <li>In FP8 PerGroup quantization scenarios (quantMode is 4, 5, 14, or 15), it is not input.</li>
        <li>In FP8 PerBlock quantization scenarios (quantMode is 11 or 12), it is not input.</li>
        <li>In MXFP8 RoundScale+Amax quantization scenarios (quantMode is 16 or 17), it is not input.</li>
      </ul></td>
      <td>FLOAT32, FLOAT8_E8M0</td>
      <td>ND</td>
      <td>1-3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>offsetOptional (aclTensor)</td>
      <td>Input</td>
      <td>Indicates the offset value used to calculate the quant result.</td>
      <td><ul>
        <li>In non-quantization scenarios, it is not input.</li><li>In static quantization scenarios, it must be input. The input requirement is a 1D tensor with the shape [1, ].</li>
        <li>In dynamic quantization (quantMode is 1), MXFP8 quantization (quantMode is 2 or 3), HIF8 quantization (quantMode is 6, 7, or 8), MXFP4 quantization (quantMode is 9), FP8 PerGroup quantization (quantMode is 4, 5, 14, or 15), FP8 PerBlock quantization (quantMode is 11 or 12), INT4 dynamic quantization (quantMode is 13), and MXFP8 RoundScale+Amax quantization scenarios (quantMode is 16 or 17), it is not input.</li>
      </ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>-</td>
      <td>√</td>
    </tr>
    <tr>
      <td>activeNumOptional (aclTensor)</td>
      <td>Input</td>
      <td>Indicates the total maximum number of rows to process. It is currently fixed to NUM_ROWS*K. The actual number of valid rows is determined by routing rules such as expert range filtering.</td>
      <td><ul>
        <li>Optional input. When not input, activeNum defaults to NUM_ROWS*K.</li>
        <li>When input, it is a scalar tensor (shape () or (1,)) with the data type INT64. The value only supports NUM_ROWS*K. Currently, limiting the actual number of processed routes through this parameter is not supported.</li>
      </ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>0-1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>topkWeightOptional (aclTensor)</td>
      <td>Input</td>
      <td>The routing weight of the topk experts, used to rearrange by sorted index to correspond one-to-one with expandedXOut.</td>
      <td><ul>
        <li>Optional input. If not input, expandedTopkWeightOut is not output.</li>
        <li>The input shape is (NUM_ROWS, K), and the data type only supports FLOAT32.</li>
      </ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>expertCapacity (int64_t)</td>
      <td>Input</td>
      <td>Indicates the number of tokens that each expert can process.</td>
      <td>In the Dropless scenario, only its value is validated and this parameter is not used. In the DropPad scenario, the value range is (0, NUM_ROWS], and `expertNum * expertCapacity ≤ 2147483647` must be satisfied.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertNum (int64_t)</td>
      <td>Input</td>
      <td>Indicates the number of experts.</td>
      <td>When expertTokensNumType is the key_value mode, the value range is [1, 5120]. In other modes, the value range is [1, 10240].</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dropPadMode (int64_t)</td>
      <td>Input</td>
      <td>Indicates whether it is a DropPad scenario.</td>
      <td>The value is 0 or 1.
        <br>0: indicates the Dropless scenario. In this scenario, expertCapacity is not validated.
        <br>1: indicates the DropPad scenario.
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertTokensNumType (int64_t)</td>
      <td>Input</td>
      <td>Indicates the different modes of the histogram.</td>
      <td>The value is 0, 1, or 2.
        <br>0: indicates the cumsum mode.
        <br>1: indicates the count mode.
        <br>2: indicates the key_value mode.
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertTokensNumFlag (bool)</td>
      <td>Input</td>
      <td>Indicates whether to output expertTokensCountOrCumsumOut. </td>
      <td>The value is false or true.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode (int64_t)</td>
      <td>Input</td>
      <td>Indicates different quantization scenarios.</td>
      <td>The value is 0, 1, -1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, or 17.
        <br>0: indicates the static quantization scenario.
        <br>1: indicates the dynamic quantization scenario, where expandedXOut is quantized to INT8.
        <br>-1: indicates the non-quantization scenario.
        <br>2: indicates the MXFP8 quantization scenario, where expandedXOut is quantized to FLOAT8_E5M2.
        <br>3: indicates the MXFP8 quantization scenario, where expandedXOut is quantized to FLOAT8_E4M3FN.
        <br>4: indicates the FP8 PerGroup quantization scenario (GroupSize=128, RoundScale), where expandedXOut is quantized to FLOAT8_E5M2.
        <br>5: indicates the FP8 PerGroup quantization scenario (GroupSize=128, RoundScale), where expandedXOut is quantized to FLOAT8_E4M3FN.
        <br>6: indicates the HIF8 direct quantization scenario, where expandedXOut is quantized to HIFLOAT8.
        <br>7: indicates the HIF8 PERTENSOR quantization scenario, where expandedXOut is quantized to HIFLOAT8 in the pertensor mode.
        <br>8: indicates the HIF8 PERTOKEN quantization scenario, where expandedXOut is quantized to HIFLOAT8 in the pertoken mode.
        <br>9: indicates the MXFP4 quantization scenario, where expandedXOut is quantized to FLOAT4_E2M1.
        <br>11: indicates the FP8 PerBlock quantization scenario (BlockSize=128), where expandedXOut is quantized to FLOAT8_E5M2 and expandedScaleOut uses a FLOAT32 three-dimensional layout.
        <br>12: indicates the FP8 PerBlock quantization scenario (BlockSize=128), where expandedXOut is quantized to FLOAT8_E4M3FN and expandedScaleOut uses a FLOAT32 three-dimensional layout.
        <br>13: indicates the INT4 dynamic quantization scenario, where expandedXOut is quantized to INT4.
        <br>14: indicates the FP8 PerGroup quantization scenario (GroupSize=128, RoundScale+Amax), where expandedXOut is quantized to FLOAT8_E5M2.
        <br>15: indicates the FP8 PerGroup quantization scenario (GroupSize=128, RoundScale+Amax), where expandedXOut is quantized to FLOAT8_E4M3FN.
        <br>16: indicates the MXFP8 RoundScale+Amax quantization scenario, where expandedXOut is quantized to FLOAT8_E5M2.
        <br>17: indicates the MXFP8 RoundScale+Amax quantization scenario, where expandedXOut is quantized to FLOAT8_E4M3FN.
      </td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activeExpertRangeOptional (aclIntArray)</td>
      <td>Input</td>
      <td>Indicates the active expert range.</td>
      <td>Optional parameter. When not passed or nullptr (None) is passed, it defaults to [0, expertNum). The length is 2, and the values in the array are [expertStart, expertEnd], left-closed and right-open. The values must be greater than or equal to 0, and expertEnd must not be greater than expertNum. In the Drop/Pad scenario, expertStart is 0 and expertEnd is expertNum.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>rowIdxType (int64_t)</td>
      <td>Input</td>
      <td>Indicates the index type used by expandedRowIdxOut.</td>
      <td>The value is 0 or 1.
        <br>0: indicates a gather-type index.
        <br>1: indicates a scatter-type index.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg (int64_t)</td>
      <td>Input</td>
      <td>Indicates the selection of the scale algorithm during quantization.</td>
      <td>The value is 0 or 1.
        <br>0: indicates the default algorithm, and the result is consistent with aclnnMoeInitRoutingV4.
        <br>1: indicates another group of scale thresholds, which is effective only in supported quantization scenarios.
        <br>Unsupported scenarios must pass 0. Otherwise, the first-phase API returns ACLNN_ERR_PARAM_INVALID.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expandedXOut (aclTensor)</td>
      <td>Output</td>
      <td>The features expanded according to expertIdx.</td>
      <td><ul>
        <li>In the Dropless scenario, the shape is [NUM_ROWS * K, H].</li>
        <li>In the Drop/Pad scenario, it must be a 3D tensor with the shape [expertNum, expertCapacity, H].</li>
        <li>In non-quantization scenarios, the data type is the same as x. In quantization scenarios, when quantMode is 0 or 1, the data type supports INT8. When quantMode is 13 and the x data type is FLOAT32 or BFLOAT16, the data type supports INT4. When quantMode is 2, 4, 14, or 16, the data type supports FLOAT8_E5M2. When quantMode is 3, 5, 15, or 17, the data type supports FLOAT8_E4M3FN. When quantMode is 6, 7, or 8, the data type supports HIFLOAT8. When quantMode is 9, the data type supports FLOAT4_E2M1. When quantMode is 11 or 12, the data type supports FLOAT8_E5M2 and FLOAT8_E4M3FN respectively.</li>
      </ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32, INT8, INT4, FLOAT8_E5M2, FLOAT8_E4M3FN, HIFLOAT8, FLOAT4_E2M1</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>expandedRowIdxOut (aclTensor)</td>
      <td>Output</td>
      <td>The index mapping relationship between expandedXOut and x.</td>
      <td>The output shape is (NUM_ROWS*K, ). The first availableIdxNum elements are valid data, and the remaining invalid data is determined by rowIdxType:
        <ul><li>When rowIdxType is 0, the invalid data is filled with -1.</li>
        <li>When rowIdxType is 1, the invalid data is uninitialized.</li></ul>
      </td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>expertTokensCountOrCumsumOut (aclTensor)</td>
      <td>Output</td>
      <td>Outputs the statistics result or the cumulative value of the number of tokens processed by each expert.</td>
      <td><ul>
        <li>When expertTokensNumFlag is false, the output is an empty tensor.</li>
        <li>When expertTokensNumType is 0, it indicates the prefix sum of the total number of tokens processed by the experts within the activeExpertRangeOptional range after sorting. The output shape is [expertEnd-expertStart].</li>
        <li>When expertTokensNumType is 1, it indicates the total number of tokens processed by the experts within the activeExpertRangeOptional range. The output shape is [expertEnd-expertStart].</li>
        <li>When expertTokensNumType is 2, it indicates the experts whose total number of tokens is non-zero within the activeExpertRangeOptional range, and the total number of tokens processed by the corresponding experts. The output shape is [expertNum, 2].</li>
      </ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1-2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>expandedScaleOut (aclTensor)</td>
      <td>Output</td>
      <td>Outputs the intermediate value of scaleOptional in different quantization processes.</td>
      <td> The output shape requirements for each scenario are as follows.
        <ul style="list-style-type: circle;">
        <li>In non-quantization scenarios, when scaleOptional is input, the shape is [NUM_ROWS*K]. The first availableIdxNum elements are valid data, and the output type is FLOAT32. When the input x data type is FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2, if scaleOptional is input, the shape of expandedScaleOut is [NUM_ROWS*K, CeilDiv(H, 64), 2], and the output type is FLOAT8_E8M0. In the Drop/Pad scenario, the output is a 1D tensor with the shape [expertNum * expertCapacity] and the output type FLOAT32.</li>
        <li>In dynamic quantization scenarios, the output is a 1D tensor with the shape [NUM_ROWS*K]. When scaleOptional is input, the first availableIdxNum elements are valid data.</li>
        <li>In static quantization scenarios (quantMode is 0), HIF8 direct quantization scenarios (quantMode is 6), and HIF8 PERTENSOR quantization scenarios (quantMode is 7), no scale data is generated. expandedScaleOut can be an empty tensor with the shape [0], the data type FLOAT32, and the format ND.</li>
        <li>In MXFP8 quantization scenarios (quantMode is 2, 3, 16, or 17), the output type is FLOAT8_E8M0 and the shape is [NUM_ROWS*K, M], where M=CeilAlign(CeilDiv(H,32),2). The first availableIdxNum rows of NUM_ROWS*K are valid data.</li>
        <li>In the scenario of quantizing to HIFLOAT8 in the PERTOKEN mode, the output type is FLOAT32 and the shape is [NUM_ROWS*K].</li>
        <li>In the MXFP4 quantization scenario, the output type is FLOAT8_E8M0 and the shape is [NUM_ROWS*K, M, 2], where M=CeilDiv(H, 64). The first availableIdxNum rows of NUM_ROWS*K are valid data.</li>
        <li>In FP8 PerGroup quantization scenarios (quantMode is 4, 5, 14, or 15), the output type is FLOAT32 and the shape is [NUM_ROWS*K, CeilDiv(H, 128)]. The first availableIdxNum rows of NUM_ROWS*K are valid data.</li>
        <li>In FP8 PerBlock quantization scenarios (quantMode is 11 or 12), the output type is FLOAT32 and the shape is [NUM_ROWS*K, CeilDiv(H,256), 2]. The first availableIdxNum rows of NUM_ROWS*K are valid data.</li></ul>
      </td>
      <td>FLOAT32, FLOAT8_E8M0</td>
      <td>ND</td>
      <td>1-3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>expandedTopkWeightOut (aclTensor)</td>
      <td>Output</td>
      <td>The routing weight rearranged by sorted index, corresponding one-to-one with expandedXOut.</td>
      <td><ul>
        <li>Optional output. When topkWeight is input, it must be output at the same time.</li>
        <li>In the Dropless scenario, the shape is [NUM_ROWS*K, 1]. The first effectiveNum elements are valid data, and the rest are uninitialized. effectiveNum=availableIdxNum.</li>
        <li>In the DropPad scenario, the shape is [expertNum*expertCapacity, 1]. The positions with allocated capacity are valid data, and the positions without allocated capacity are filled with 0.</li>
        <li>The data type only supports FLOAT32.</li>
      </ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t)</td>
      <td>Output</td>
      <td>Returns the workspace size that the user needs to allocate on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
  <col style="width: 319px">
  <col style="width: 144px">
  <col style="width: 671px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The computation input and computation output are null pointers.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data types of the input and output are not within the supported range.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>
      The shapes of the input and output tensors are not within the supported range.<br>
      The input attributes are not within the supported range.<br>
      </td>
    </tr>
  </tbody></table>

## aclnnMoeInitRoutingV5

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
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
      <td>The workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnMoeInitRoutingV5GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- When `activeNumOptional` is explicitly passed, only the value equal to `NUM_ROWS*K` is supported. The Active truncation scenario is currently not supported.

- Deterministic computation:
  - aclnnMoeInitRoutingV5 defaults to a deterministic implementation.

- The performance template is supported on the following products. Additional admission conditions must be met; otherwise, the generic template is used:
  - Products that support the performance template:
    <!-- npu="950" id7 -->
    - <term>Ascend 950PR&950DT products</term>: Supported
    <!-- end id7 -->
  - Admission conditions of the performance template:
    <table>
      <tr align="center">
        <th style="text-align: center;">Performance Template Type</th>
        <th style="text-align: center;">Admission Condition</th>
      </tr>
      <tr>
        <td align="center">Full-load performance template</td>
        <td>In scenarios where the operator input shape is small, the multi-core synchronization time between operations accounts for a high proportion and becomes the performance bottleneck. Therefore, a performance template is added for this specialized scenario. In this template, the load-in, sorting, and computation are all completed in the same kernel. The following conditions must be satisfied:<ul style="list-style-type: circle;"><li>Attribute requirement: dropPadMode=0. In non-quantization scenarios, dropPadMode=1 is also supported, in which case quantMode=-1, rowIdxType=0, and activeExpertRange=[0, expertNum].</li></ul></td>
      </tr>
    </table>

- Special constraints for DropPad mode (when dropPadMode=1):
  - quantMode supports only -1 (non-quantization).
  - The data type of x supports only FLOAT16, BFLOAT16, FLOAT32, INT8, and HIFLOAT8.
  - expertTokensNumType supports only 1 (count mode).
  - rowIdxType supports only 0 (gather index).
  - activeExpertRangeOptional must be [0, expertNum].

- For the MXFP4/INT4 dynamic quantization scenario where quantMode is 9 or 13, and the non-quantized passthrough scenario where quantMode is -1 and the data type of x is FLOAT4_E2M1, H must be an even number. The INT4 dynamic quantization scenario where quantMode is 13 must also meet the following requirements: the data type of x is FLOAT32 or BFLOAT16, dropPadMode is 0, and offsetOptional is not input.

- scaleAlg is 0 or 1. scaleAlg=1 is effective only in supported quantization scenarios. In other scenarios, it must be 0. Otherwise, the first-phase API returns ACLNN_ERR_PARAM_INVALID.

- Empty tensor processing:
  - <term>Ascend 950PR&950DT products</term>: When NUM_ROWS=0 or K=0, there are no routing elements. The empty tensor processing path is used, and the expert count is 0. The output shape must still meet the constraints of the corresponding mode.
  - <term>Ascend 950PR&950DT products</term>: When NUM_ROWS*K&gt;0 and H=0, the normal routing flow is still followed, generating expandedRowIdxOut and expertTokensCountOrCumsumOut.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_moe_init_routing_v5.h"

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
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}
int Init(int32_t deviceId, aclrtStream *stream)
{
    // Boilerplate: resource initialization.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}
template <typename T>
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host-side data to device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    // Calculate the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    // Call the aclCreateTensor API to create an aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}
int main()
{
    // 1. Boilerplate: initialize device/stream. See the acl external API list.
    // Fill in deviceId according to the actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // Process check according to your needs.
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. Construct the input and output according to the API definition.
    std::vector<int64_t> xShape = {3, 2};
    std::vector<int64_t> expertIdxShape = {3, 4};
    std::vector<int64_t> scaleShape = {3};
    std::vector<int64_t> offsetShape = {1};
    std::vector<int64_t> activeNumShape = {};
    std::vector<int64_t> topkWeightShape = {3, 4};

    std::vector<int64_t> expandedXOutShape = {12, 2};
    std::vector<int64_t> expandedRowIdxOutShape = {12};
    std::vector<int64_t> expertTokensCountOrCumsumOutOptionalShape = {4};
    std::vector<int64_t> expandedScaleOutOptionalShape = {12};
    std::vector<int64_t> expandedTopkWeightOutShape = {12, 1};

    std::vector<int64_t> activeExpertRangeArray = {0, 4};

    void *xDeviceAddr = nullptr;
    void *expertIdxDeviceAddr = nullptr;
    void *scaleDeviceAddr = nullptr;
    void *offsetDeviceAddr = nullptr;
    void *activeNumDeviceAddr = nullptr;
    void *topkWeightDeviceAddr = nullptr;

    void *expandedXOutDeviceAddr = nullptr;
    void *expandedRowIdxOutDeviceAddr = nullptr;
    void *expertTokensCountOrCumsumOutOptionalDeviceAddr = nullptr;
    void *expandedScaleOutOptionalDeviceAddr = nullptr;
    void *expandedTopkWeightOutDeviceAddr = nullptr;

    aclTensor *x = nullptr;
    aclTensor *expertIdx = nullptr;
    aclTensor *scale = nullptr;
    aclTensor *offset = nullptr;
    aclTensor *activeNumOptional = nullptr;
    aclTensor *topkWeightOptional = nullptr;

    int64_t expertCapacity = 4;
    int64_t expertNum = 256;
    int64_t dropPadMode = 0;
    int64_t expertTokensNumType = 1;
    bool expertTokensNumFlag = true;
    int64_t quantMode = -1;
    aclIntArray *activeExpertRange = aclCreateIntArray(activeExpertRangeArray.data(), activeExpertRangeArray.size());
    int64_t rowIdxType = 1;
    int64_t scaleAlg = 0;

    aclTensor *expandedXOut = nullptr;
    aclTensor *expandedRowIdxOut = nullptr;
    aclTensor *expertTokensCountOrCumsumOutOptional = nullptr;
    aclTensor *expandedScaleOutOptional = nullptr;
    aclTensor *expandedTopkWeightOut = nullptr;

    std::vector<float> xHostData = {0.1, 0.1, 0.2, 0.2, 0.3, 0.3};
    std::vector<int> expertIdxHostData = {1, 2, 0, 3, 0, 2, 1, 3, 0, 1, 3, 2};
    std::vector<float> scaleHostData = {0.3423, 0.1652, 0.2652};
    std::vector<float> offsetHostData = {1.8369};
    std::vector<int64_t> activeNumHostData = {12};
    std::vector<float> topkWeightHostData = {0.5, 0.3, 0.2, 0.1, 0.4, 0.6, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65};

    std::vector<float> expandedXOutHostData = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int> expandedRowIdxOutHostData = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int64_t> expertTokensCountOrCumsumOutOptionalHostData = {0, 0, 0, 0};
    std::vector<float> expandedScaleOutOptionalHostData = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<float> expandedTopkWeightOutHostData(expandedTopkWeightOutShape[0] * expandedTopkWeightOutShape[1],
                                                     0.0f);

    // Create the self aclTensor.
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expertIdxHostData, expertIdxShape, &expertIdxDeviceAddr, aclDataType::ACL_INT32, &expertIdx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(scaleHostData, scaleShape, &scaleDeviceAddr, aclDataType::ACL_FLOAT, &scale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(offsetHostData, offsetShape, &offsetDeviceAddr, aclDataType::ACL_FLOAT, &offset);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(activeNumHostData, activeNumShape, &activeNumDeviceAddr, aclDataType::ACL_INT64,
                          &activeNumOptional);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(topkWeightHostData, topkWeightShape, &topkWeightDeviceAddr, aclDataType::ACL_FLOAT,
                          &topkWeightOptional);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the out aclTensor.
    ret = CreateAclTensor(expandedXOutHostData, expandedXOutShape, &expandedXOutDeviceAddr, aclDataType::ACL_FLOAT,
                          &expandedXOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expandedRowIdxOutHostData, expandedRowIdxOutShape, &expandedRowIdxOutDeviceAddr,
                          aclDataType::ACL_INT32, &expandedRowIdxOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expertTokensCountOrCumsumOutOptionalHostData, expertTokensCountOrCumsumOutOptionalShape,
                          &expertTokensCountOrCumsumOutOptionalDeviceAddr, aclDataType::ACL_INT64,
                          &expertTokensCountOrCumsumOutOptional);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expandedScaleOutOptionalHostData, expandedScaleOutOptionalShape,
                          &expandedScaleOutOptionalDeviceAddr, aclDataType::ACL_FLOAT, &expandedScaleOutOptional);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expandedTopkWeightOutHostData, expandedTopkWeightOutShape, &expandedTopkWeightOutDeviceAddr,
                          aclDataType::ACL_FLOAT, &expandedTopkWeightOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 3. Call the CANN operator library API. Modify it to the specific API.
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor;
    // Call the first-phase API of aclnnMoeInitRoutingV5.
    ret = aclnnMoeInitRoutingV5GetWorkspaceSize(
        x, expertIdx, scale, offset, activeNumOptional, topkWeightOptional, expertCapacity, expertNum, dropPadMode,
        expertTokensNumType, expertTokensNumFlag, quantMode, activeExpertRange, rowIdxType, scaleAlg, expandedXOut,
        expandedRowIdxOut, expertTokensCountOrCumsumOutOptional, expandedScaleOutOptional, expandedTopkWeightOut,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeInitRoutingV5GetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // Allocate device memory according to the workspaceSize calculated by the first-phase API.
    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
    }
    // Call the second-phase API of aclnnMoeInitRoutingV5.
    ret = aclnnMoeInitRoutingV5(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeInitRoutingV5 failed. ERROR: %d\n", ret); return ret);
    // 4. Boilerplate: synchronously wait for the task to complete.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. Obtain the output value and copy the result from device-side memory to the host side. Modify it according to the specific API definition.
    auto expandedXSize = GetShapeSize(expandedXOutShape);
    std::vector<float> expandedXData(expandedXSize, 0);
    ret = aclrtMemcpy(expandedXData.data(), expandedXData.size() * sizeof(expandedXData[0]), expandedXOutDeviceAddr,
                      expandedXSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < expandedXSize; i++) {
        LOG_PRINT("expandedXData[%ld] is: %f\n", i, expandedXData[i]);
    }
    auto expandedRowIdxSize = GetShapeSize(expandedRowIdxOutShape);
    std::vector<int> expandedRowIdxData(expandedRowIdxSize, 0);
    ret = aclrtMemcpy(expandedRowIdxData.data(), expandedRowIdxData.size() * sizeof(expandedRowIdxData[0]),
                      expandedRowIdxOutDeviceAddr, expandedRowIdxSize * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < expandedRowIdxSize; i++) {
        LOG_PRINT("expandedRowIdxData[%ld] is: %d\n", i, expandedRowIdxData[i]);
    }
    auto expertTokensCountSize = GetShapeSize(expertTokensCountOrCumsumOutOptionalShape);
    std::vector<int64_t> expertTokensCountData(expertTokensCountSize, 0);
    ret = aclrtMemcpy(expertTokensCountData.data(), expertTokensCountData.size() * sizeof(expertTokensCountData[0]),
                      expertTokensCountOrCumsumOutOptionalDeviceAddr, expertTokensCountSize * sizeof(int64_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < expertTokensCountSize; i++) {
        LOG_PRINT("expertTokensCountData[%ld] is: %ld\n", i, expertTokensCountData[i]);
    }

    auto expandedScaleSize = GetShapeSize(expandedScaleOutOptionalShape);
    std::vector<float> expandedScaleData(expandedScaleSize, 0);
    ret = aclrtMemcpy(expandedScaleData.data(), expandedScaleData.size() * sizeof(expandedScaleData[0]),
                      expandedScaleOutOptionalDeviceAddr, expandedScaleSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < expandedScaleSize; i++) {
        LOG_PRINT("expandedScaleData[%ld] is: %f\n", i, expandedScaleData[i]);
    }

    auto expandedTopkWeightSize = GetShapeSize(expandedTopkWeightOutShape);
    std::vector<float> expandedTopkWeightData(expandedTopkWeightSize, 0);
    ret =
        aclrtMemcpy(expandedTopkWeightData.data(), expandedTopkWeightData.size() * sizeof(expandedTopkWeightData[0]),
                    expandedTopkWeightOutDeviceAddr, expandedTopkWeightSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < expandedTopkWeightSize; i++) {
        LOG_PRINT("expandedTopkWeightData[%ld] is: %f\n", i, expandedTopkWeightData[i]);
    }
    // 6. Release aclTensor and aclScalar. Modify it according to the specific API definition.
    aclDestroyTensor(x);
    aclDestroyTensor(expertIdx);
    aclDestroyTensor(scale);
    aclDestroyTensor(offset);
    aclDestroyTensor(activeNumOptional);
    aclDestroyTensor(topkWeightOptional);
    aclDestroyTensor(expandedXOut);
    aclDestroyTensor(expandedRowIdxOut);
    aclDestroyTensor(expertTokensCountOrCumsumOutOptional);
    aclDestroyTensor(expandedScaleOutOptional);
    aclDestroyTensor(expandedTopkWeightOut);
    aclDestroyIntArray(activeExpertRange);

    // 7. Release device resources. Modify it according to the specific API definition.
    aclrtFree(xDeviceAddr);
    aclrtFree(expertIdxDeviceAddr);
    aclrtFree(scaleDeviceAddr);
    aclrtFree(offsetDeviceAddr);
    aclrtFree(activeNumDeviceAddr);
    aclrtFree(topkWeightDeviceAddr);
    aclrtFree(expandedXOutDeviceAddr);
    aclrtFree(expandedRowIdxOutDeviceAddr);
    aclrtFree(expertTokensCountOrCumsumOutOptionalDeviceAddr);
    aclrtFree(expandedScaleOutOptionalDeviceAddr);
    aclrtFree(expandedTopkWeightOutDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
