# AllGatherMatmulV2

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| ---- | :----: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term>   | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Functional Description

- **Operator function**:
  Fuses AllGather communication with MatMul computation. In addition to supporting FLOAT16/BFLOAT16 input types for x1 and x2, low-precision data types are also supported. In this case, the operator performs the corresponding dequantization computation after Matmul computation. The supported low-precision data types and quantization methods are as follows:

  - <term>Ascend 960DT products</term>:

    Supports HIFLOAT4 (HiF4 quantization); in the HiF4 scenario, the output supports only FLOAT16/BFLOAT16, and bias supports only a null pointer.

  - <term>Ascend 960DT products</term> and <term>Ascend 950PR&950DT products</term>:

    Supports FLOAT16/BFLOAT16, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8, and FLOAT4_E2M1, as well as the pertensor, perblock, and mx [quantization methods](../../docs/en/context/quant_mode_introduction.md).

  - <term>Atlas A3 products</term> and <term>Atlas A2 products</term>:

    Adds support for the low-precision data types INT8/INT4. The pertoken/perchannel [quantization methods](../../docs/en/context/quant_mode_introduction.md) are supported.

- **Computation formula**:
    - Case 1: When the data types of x1 and x2 are FLOAT16/BFLOAT16, after the input x1 undergoes AllGather, MatMul is performed on x1 and x2.

    $$
    output=AllGather(x1)@x2 + bias
    $$

    $$
    gatherOut=AllGather(x1)
    $$

    - Case 2: In the pertensor scenario where the data types of x1 and x2 are FLOAT8_E4M3FN/FLOAT8_E5M2/HIFLOAT8, or in the perchannel and pertoken scenarios where the data types of x1 and x2 are INT8/INT4, if amaxOut is not output, after the input x1 undergoes AllGather, MatMul is performed on x1 and x2, and then the dequant operation is performed.

    $$
    output=(x1Scale*x2Scale)*(AllGather(x1)@x2 + bias)
    $$

    $$
    gatherOut=AllGather(x1)
    $$

    - Case 3: In the perblock scenario where the data types of x1 and x2 are FLOAT8_E4M3FN/FLOAT8_E5M2/HIFLOAT8, if amaxOut is not output, when x1 is (m, k) and x2 is (k, n), with x1Scale being (ceildiv(m, 128), ceildiv(k, 128)) and x2Scale being (ceildiv(k, 128), ceildiv(n, 128)), after the inputs x1 and x1Scale undergo AllGather, perblock quantized MatMul is performed on x1 and x2, and then the dequant operation is performed.

        $$
        output=\sum_{0}^{\left \lfloor \frac{k}{blockSize=128} \right \rfloor} (AllGather(x1)_{pr}@x2_{rq}*(AllGather(x1Scale)_{pr}*x2Scale_{rq}))
        $$

        $$
        gatherOut=AllGather(x1)
        $$

    - Case 4: In the mx quantization scenario where the data types of x1 and x2 are FLOAT8_E4M3FN/FLOAT8_E5M2/FLOAT4_E2M1, with x1 being (m, k) and x2 being (k, n). In the transposed scenario, x2 is expressed as a non-contiguous tensor with both axes transposed, whose storage is (n, k) contiguous and whose view shape is still (k, n). x1Scale is (m, ceilDiv(k, 64), 2), and x2Scale is (ceilDiv(k, 64), n, 2) in the non-transposed scenario and (n, ceilDiv(k, 64), 2) in the transposed scenario. After the inputs x1 and x1Scale undergo AllGather, MatMul is performed on x1 and x2, and then the dequant operation is performed;

        $$
        output=\sum_{0}^{\left \lfloor \frac{k}{blockSize=32} \right \rfloor} (AllGather(x1)_{pr}@x2_{rq}*(AllGather(x1Scale)_{pr}*x2Scale_{rq}))
        $$

        $$
        gatherOut=AllGather(x1)
        $$

    <!-- npu="960" id1 -->
    - Case 5: In the HiF4 quantization scenario where x1 and x2 are HIFLOAT4 (<term>Ascend 960DT products</term> only), x1 is (m, k), x2 is (k, n), x1Scale is (m, ceilDiv(k, 64), 1), x2Scale is (ceilDiv(k, 64), n, 1) in the non-transposed scenario and (n, ceilDiv(k, 64), 1) in the transposed scenario, and both x1Scale and x2Scale are HIFLOAT4_SCALE and must not be null. After AllGather is performed on x1 and x1Scale, HiF4 dequantized MatMul is performed on x1 and x2 in 64-element groups. bias supports only a null pointer, and the output supports only FLOAT16/BFLOAT16.

        $$
        output=\sum_{0}^{\left \lfloor \frac{k}{blockSize=64} \right \rfloor} (AllGather(x1)_{pr}@x2_{rq}*(AllGather(x1Scale)_{pr}*x2Scale_{rq}))
        $$

        $$
        gatherOut=AllGather(x1)
        $$
    <!-- end id1 -->

## Parameter Description

<table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
    <col style="width: 170px">
    <col style="width: 170px">
    <col style="width: 200px">
    <col style="width: 200px">
    <col style="width: 170px">
    </colgroup>
    <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output/Attribute</th>
        <th>Description</th>
        <th>Data Type</th>
        <th>Data Format</th>
    </tr></thead>
    <tbody>
    <tr>
        <td>x1 </td>
        <td>Input</td>
        <td>Left matrix of MM, that is, x1 in the computation formula.</td>
        <td>FLOAT16, BFLOAT16, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8, FLOAT4_E2M1, HIFLOAT4, INT8, INT4</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>x2 </td>
        <td>Input</td>
        <td>Right matrix of MM, that is, x2 in the computation formula.</td>
        <td>FLOAT16, BFLOAT16, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8, FLOAT4_E2M1, HIFLOAT4, INT8, INT4</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>bias </td>
        <td>Optional input</td>
        <td>bias in the computation formula.</td>
        <td>FLOAT16, BFLOAT16, FLOAT</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>x1Scale </td>
        <td>Optional input</td>
        <td>Dequantization parameter of the mm left matrix.</td>
        <td>FLOAT, FLOAT8_E8M0, HIFLOAT4_SCALE</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>x2Scale </td>
        <td>Optional input</td>
        <td>Dequantization parameter of the mm right matrix.</td>
        <td>FLOAT, INT64, FLOAT8_E8M0, HIFLOAT4_SCALE</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>quantScale </td>
        <td>Optional input</td>
        <td>bias in the computation formula.</td>
        <td>FLOAT</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>output </td>
        <td>Output</td>
        <td>Result of AllGather communication and MatMul computation, that is, output in the computation formula.</td>
        <td>FLOAT16, BFLOAT16, FLOAT</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>gatherOut </td>
        <td>Output</td>
        <td>Outputs only the result after all_gather communication, that is, gatherOut in the formula.</td>
        <td>FLOAT16, BFLOAT16, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT8, FLOAT4_E2M1, HIFLOAT4, INT8, INT4</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>amaxOut </td>
        <td>Optional output</td>
        <td>Maximum value result of the MM computation, that is, amaxOut in the formula. In the current version, no actual amax value is returned. When x1 is FLOAT16/BFLOAT16, only nullptr is supported; for other input dtypes (FP8/HIFLOAT8/FLOAT4 quantization scenarios), nullptr or an empty tensor is supported.</td>
        <td>FLOAT</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>blockSize</td>
        <td>Attribute</td>
        <td>Indicates the number of values that the mm output matrix can quantify in the corresponding direction along the M axis and the N axis.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>group</td>
        <td>Attribute</td>
        <td>Communicator name.</td>
        <td>STRING</td>
        <td>-</td>
    </tr>
    <tr>
        <td>gatherIndex</td>
        <td>Attribute</td>
        <td>Identifies the gather target.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>commTurn</td>
        <td>Attribute</td>
        <td>Number of communication data splits, that is, the total data volume divided by the volume of each communication.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>streamMode</td>
        <td>Attribute</td>
        <td>Enum of the stream mode.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>groupSize</td>
        <td>Optional attribute</td>
        <td>Indicates, in dequantization, the number of x1/x2 input values along the corresponding dimension direction that a single value of the x1Scale/x2Scale input can dequantize along that direction.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>commMode</td>
        <td>Attribute</td>
        <td>Communication mode.</td>
        <td>STRING</td>
        <td>-</td>
    </tr>
    </tbody></table>

- HIFLOAT4 and HIFLOAT4_SCALE are supported only by <term>Ascend 960DT products</term>; in the HiF4 scenario, only FLOAT16/BFLOAT16 is supported for output.

## Constraints

- Deterministic computation:
  - This operator is deterministic by default.
- <term>Ascend 960DT products</term>:
    - When x1 and x2 are HIFLOAT4, output supports only FLOAT16 and BFLOAT16.
    - When x1 and x2 are HIFLOAT4, the data types of x1 and x2 must be consistent, the x2 matrix supports both the transposed and non-transposed scenarios, and the x1 matrix supports only the non-transposed scenario.
    - When the CCU communication engine is used, in the HiF4 quantization scenario, the x1Scale collective communication volume cannot exceed 256MB (x1Scale is transferred in one shot; reduce m if exceeded). When the AICPU communication engine is used, there is no per-round communication data volume limit.
    - HiF4 scenario: x1, x2, and gatherOut must all be HIFLOAT4, x1Scale and x2Scale must both be non-null 3D HIFLOAT4_SCALE, and mixing data and scale types is not allowed. x1 supports only the non-transposed scenario, while x2 supports both the transposed and non-transposed scenarios. When x2 is transposed, the k axis must be even; when x2 is non-transposed, both the k axis and the n axis must be even. k does not need to be a multiple of 64. x1Scale shape is (m, ceilDiv(k, 64), 1); x2Scale shape is (n, ceilDiv(k, 64), 1) in the transposed scenario and (ceilDiv(k, 64), n, 1) in the non-transposed scenario. x2 must be contiguous in the non-transposed scenario. bias supports only a null pointer. After groupSize is split into fields, only M/N values of 0 or 1 and K values of 0 or 64 are supported (after padding, the value is [1, 1, 64], with the full value 4295032896; all zeros are also accepted). Supports 2, 4, 8, and 16 cards.

- <term>Ascend 960DT products</term> and <term>Ascend 950PR&950DT products</term>:
    - Input x1 is 2D with dimension (m, k). x2 must be 2D with dimension (k, n). The axes must satisfy the input requirements of the mm operator, the k axes must be equal, and the value range of the k axis is [256, 65535).
    - When bias is not empty, bias is 1D with shape (n,).
    - The output is 2D with dimension (m × rank_size, n), and gatherOut is 2D with dimension (m × rank_size, k), where rank_size is the number of cards.
    - When x1 and x2 are FLOAT16/BFLOAT16, output has the same data type as x1 and x2. When x1 and x2 are FLOAT8_E4M3FN/FLOAT8_E5M2/HIFLOAT8, output supports FLOAT16, BFLOAT16, and FLOAT. When x1 and x2 are FLOAT4_E2M1, output supports FLOAT16, BFLOAT16, and FLOAT.
    - When x1 and x2 are FLOAT16/BFLOAT16/HIFLOAT8/FLOAT4_E2M1, the data types of x1 and x2 must be consistent. When x1 and x2 are FLOAT8_E4M3FN/FLOAT8_E5M2, the data types of x1 and x2 can be either of the two.
    - When x1 and x2 are FLOAT16/BFLOAT16/HIFLOAT8/FLOAT8_E4M3FN/FLOAT8_E5M2, the x2 matrix supports both the transposed and non-transposed scenarios, and the x1 matrix supports only the non-transposed scenario. When x1 and x2 are FLOAT4_E2M1, the x2 matrix supports both the transposed and non-transposed scenarios, the x1 matrix supports only the non-transposed scenario, the k axis must be even, and when the x2 matrix is non-transposed, the n axis must also be even.
    - When groupSize is 549764202624, bias must be empty.
    - Supports 2, 4, 8, 16, 32, and 64 cards.
    - The MX quantization scenario supports only 2, 4, 8, and 16 cards.
    - Supports the CCU communication engine and the AICPU communication engine. CCU supports interconnection only within the UB domain of a single machine, and AICPU supports interconnection across machines within the UB domain.
    - When the CCU communication engine is used, the transfer volume between any two cards in a single AllGather(x1) round cannot exceed 256MB. The per-round transfer volume is tileM \* k \* sizeof(x1_dtype), where tileM is the block size automatically split by the operator according to this constraint. Equivalently, the per-card x1 data volume m \* k \* sizeof(x1_dtype) cannot exceed 62 \* 256MB, and the total number of communication rounds is limited to 62 (63 communication task slots, 1 reserved for x1Scale in MX quantization scenarios). When the AICPU communication engine is used, there is no per-round communication data volume limit. In MX quantization and PerBlock quantization scenarios, the x1Scale collective communication volume likewise cannot exceed 256MB (x1Scale is transferred in one shot; reduce m if exceeded). Because shapes differ, the internal implementation of the operator may vary, and the actual constraint boundary may differ slightly from the values above.

- <term>Atlas A3 products</term> and <term>Atlas A2 products</term>:
    - Only the transposed and non-transposed x2 matrix is supported, and the x1 matrix supports only the non-transposed scenario.
    - Input x1 must be 2D with shape (m, k).
    - Input x2 must be 2D with shape (k, n). The axes must satisfy the input requirements of the mm operator, the k axes must be equal, and the value range of the k axis is [256, 65535).
    - bias supports only nullptr input.
    - The output is 2D with shape (m × rank_size, n), where rank\_size is the number of cards.
    - Empty tensors are not supported.
    - The data types of x1 and x2 must be consistent.
    - When the data types of x1 and x2 are INT4 (A4W4), k and n must be even; x2 supports only the ND format and does not support the FRACTAL_NZ (NZ) format.
    - Supports 2, 4, and 8 cards.

## Invocation Description

| Invocation Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_all_gather_matmul_v2](./examples/test_aclnn_all_gather_matmul_v2.cpp) | Calls the AllGatherMatmulV2 operator through the [aclnnAllGatherMatmulV2](docs/aclnnAllGatherMatmulV2_en.md) API. |
