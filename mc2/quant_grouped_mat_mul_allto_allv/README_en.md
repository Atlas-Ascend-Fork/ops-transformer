# QuantGroupedMatMulAlltoAllv

English | [简体中文](./README.md)

## Product Support Status

| Product                                                       | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                             |    √     |
| <term>Ascend 950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    ×     |
| <term>Atlas A2 products</term> |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                               |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function Description

- **Operator function**: Fuses GroupedMatMul, Unpermute, and AlltoAllv for routed experts, and enables parallel fusion with the shared-expert MatMul. **Computation comes before communication**.

- **Computation formula**:
    - Routed experts:
        $$
        gmmY = (gmmX @ gmmWeight) * gmmXScale * gmmWeightScale \\
        unpermuteOut = Unpermute(gmmY) \\
        y = AlltoAllv(unpermuteOut)
        $$

    - Shared expert:

        $$
        mmY = (mmX @  mmWeight) * mmXScaleOptional * mmWeightScaleOptional
        $$

## Parameter Description

  <table style="undefined;table-layout: fixed; width: 1200px">
      <colgroup>
          <col style="width: 188px">
          <col style="width: 120px">
          <col style="width: 640px">
          <col style="width: 200px">
          <col style="width: 80px">
      </colgroup>
      <thead>
          <tr>
              <th>Parameter Name</th>
              <th>Input/Output/Attribute</th>
              <th>Description</th>
              <th>Data Type</th>
              <th>Data Format</th>
          </tr>
      </thead>
      <tbody>
          <tr>
              <td>gmm_x</td>
              <td>Input</td>
              <td>Input gmm_x in the formula. Shape (A, H1).</td>
              <td>HIFLOAT8, FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>gmm_weight</td>
              <td>Input</td>
              <td>Input gmm_weight in the formula. Shape (e, H1, N1). e is the number of experts deployed on each card, H1 is the hidden size, and N1 is the intermediate dimension of the routed-expert FFN.</td>
              <td>HIFLOAT8, FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>gmm_x_scale</td>
              <td>Input</td>
              <td>Quantization factor of gmm_x. pertensor quantization: shape (1); mx quantization: shape (A, ceil(H1/64), 2).</td>
              <td>FLOAT32, FLOAT8_E8M0</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>gmm_weight_scale</td>
              <td>Input</td>
              <td>Quantization factor of gmm_weight. pertensor quantization: shape (1); mx quantization: shape (e, N1, ceil(H1/64), 2), or (e, ceil(H1/64), N1, 2) when the weight is transposed.</td>
              <td>FLOAT32, FLOAT8_E8M0</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>send_counts_tensor</td>
              <td>Optional Input</td>
              <td>send count used by AlltoAllv. Only empty is supported currently (by default, nullptr is passed). Shape (e * ep, ). e is the number of experts deployed on each card, and ep is the size of the EP domain.</td>
              <td>INT64</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>recv_counts_tensor</td>
              <td>Optional Input</td>
              <td>recv count used by AlltoAllv. An empty tensor is passed by default. Shape (e * ep, ). e is the number of experts deployed on each card, and ep is the size of the EP domain.</td>
              <td>INT64</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>mm_x</td>
              <td>Optional Input</td>
              <td>Input mm_x in the formula. Shape (bs, H2). bs is the number of experts deployed on each card, and H2 is the hidden size.</td>
              <td>HIFLOAT8, FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>mm_weight</td>
              <td>Optional Input</td>
              <td>Input mm_weight in the formula. Shape (H2, N2). H2 is the hidden size, and N2 is the intermediate dimension of the shared-expert FFN.</td>
              <td>HIFLOAT8, FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>mm_x_scale</td>
              <td>Optional Input</td>
              <td>Quantization factor of mm_x. pertensor quantization: shape (1); mx quantization: shape (BS, ceil(H2/64), 2).</td>
              <td>FLOAT32, FLOAT8_E8M0</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>mm_weight_scale</td>
              <td>Optional Input</td>
              <td>Quantization factor of mm_weight. pertensor quantization: shape (1); mx quantization: shape (N2, ceil(H2/64), 2), or (ceil(H2/64), N2, 2) when the weight is transposed.</td>
              <td>FLOAT32, FLOAT8_E8M0</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>comm_quant_scale</td>
              <td>Optional Input</td>
              <td>Quantization factor for low-bit communication. Reserved parameter. Only empty is supported currently (by default, nullptr is passed).</td>
              <td>FLOAT32</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>y</td>
              <td>Output</td>
              <td>Output of the grouped matmul computation. Empty tensors are not supported. Shape (BSK, N1).</td>
              <td>FLOAT16, BFLOAT16</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>mm_y</td>
              <td>Optional Output</td>
              <td>Output of the matmul computation. Shape (bs, N2).</td>
              <td>FLOAT16, BFLOAT16</td>
              <td>ND</td>
          </tr>
          <tr>
              <td>group</td>
              <td>Attribute</td>
              <td>Communicator identifier. The string length must be greater than 0 and less than 128.</td>
              <td>STRING</td>
              <td>-</td>
          </tr>
          <tr>
              <td>ep_world_size</td>
              <td>Attribute</td>
              <td>Size of the communicator. 2/4/8/16/32/64/128/256 are supported.</td>
              <td>INT64</td>
              <td>-</td>
          </tr>
          <tr>
              <td>send_counts</td>
              <td>Attribute</td>
              <td>send count used by AlltoAllv. Indicates the number of tokens sent by other ranks to each expert on the current rank. The supported dimension is e * ep, flattened into one dimension as sendCounts[fromRank][expertId]. For example, when e=3, the order is e0,e1,e2,e0,e1,e2, ....</td>
              <td>aclIntArray* (element type INT64)</td>
              <td>-</td>
          </tr>
          <tr>
              <td>recv_counts</td>
              <td>Attribute</td>
              <td>recv count used by AlltoAllv. Indicates the number of tokens that the current card needs to receive after AlltoAllv. The supported dimension is e * ep, flattened into one dimension as recvCounts[fromRank][expertId]. For example, when e=3, the order is e0,e1,e2,e0,e1,e2, ....</td>
              <td>aclIntArray* (element type INT64)</td>
              <td>-</td>
          </tr>
          <tr>
              <td>gmm_x_quant_mode</td>
              <td>Attribute</td>
              <td>Quantization mode of gmm_x. The quantization mode must be passed. Currently, 1 (pertensor quantization) and 6 (mx quantization) are supported.</td>
              <td>INT64</td>
              <td>-</td>
          </tr>
          <tr>
              <td>gmm_weight_quant_mode</td>
              <td>Attribute</td>
              <td>Quantization mode of gmm_weight. The quantization mode must be passed. Currently, 1 (pertensor quantization) and 6 (mx quantization) are supported.</td>
              <td>INT64</td>
              <td>-</td>
          </tr>
          <tr>
              <td>trans_gmm_weight</td>
              <td>Optional Attribute</td>
              <td>Whether the right matrix of GroupedMatMul is transposed. Must be passed. The default value is false (not transposed).</td>
              <td>BOOL</td>
              <td>-</td>
          </tr>
          <tr>
              <td>trans_mm_weight</td>
              <td>Optional Attribute</td>
              <td>Whether the right matrix of MatMul is transposed. Must be passed. The default value is false (not transposed).</td>
              <td>BOOL</td>
              <td>-</td>
          </tr>
          <tr>
              <td>mm_x_quant_mode</td>
              <td>Optional Attribute</td>
              <td>Quantization mode of mm_x. If mm_x is not empty, the quantization mode must be passed. Currently, 1 (pertensor quantization) and 6 (mx quantization) are supported. The default value is 0.</td>
              <td>INT64</td>
              <td>-</td>
          </tr>
          <tr>
              <td>mm_weight_quant_mode</td>
              <td>Optional Attribute</td>
              <td>Quantization mode of mm_weight. If mm_weight is not empty, the quantization mode must be passed. Currently, 1 (pertensor quantization) and 6 (mx quantization) are supported. The default value is 0.</td>
              <td>INT64</td>
              <td>-</td>
          </tr>
          <tr>
              <td>comm_quant_mode</td>
              <td>Optional Attribute</td>
              <td>Quantization mode for low-bit communication. The low-bit feature is reserved currently. 0 must be passed, indicating no quantization. The default value is 0.</td>
              <td>INT64</td>
              <td>-</td>
          </tr>
          <tr>
              <td>group_size</td>
              <td>Optional Attribute</td>
              <td>PerGroup quantization group size. Group sizes along the three dimensions used for the Matmul computation. This is a reserved parameter, and only 0 can be configured. The value does not take effect. The default value is 0. The group_size input is composed of the three values groupSizeM, groupSizeN, and groupSizeK concatenated. Each value occupies 16 bits, occupying the lower 48 bits of the int64_t type group_size (the upper 16 bits are invalid). The computation formula is: group_size = groupSizeK | groupSizeN &lt;&lt; 16 | groupSizeM &lt;&lt; 32.</td>
              <td>INT64</td>
              <td>-</td>
          </tr>
          <tr>
              <td>y_dtype</td>
              <td>Optional Attribute</td>
              <td>Output data type of y. The default value is DT_UNDEFINED (derived by the API based on the inputs).</td>
              <td>INT64</td>
              <td>-</td>
          </tr>
          <tr>
              <td>mm_dtype</td>
              <td>Optional Attribute</td>
              <td>Output data type of mm_y. The default value is DT_UNDEFINED (derived by the API based on the inputs).</td>
              <td>INT64</td>
              <td>-</td>
          </tr>
          <tr>
              <td>comm_quant_dtype</td>
              <td>Optional Attribute</td>
              <td>Data type for low-bit communication. The low-bit feature is reserved currently. -1 must be passed. The default value is 0.</td>
              <td>INT64</td>
              <td>-</td>
          </tr>
          <tr>
              <td>comm_mode</td>
              <td>Optional Attribute</td>
              <td>Communication engine type. "ai_cpu" and "ccu" are supported. The default value is an empty string.</td>
              <td>STRING</td>
              <td>-</td>
          </tr>
      </tbody>
  </table>

  The relationship between the enumerated values of gmm_x_quant_mode, gmm_weight_quant_mode, mm_x_quant_mode, mm_weight_quant_mode, and comm_quant_mode and the [quantization modes](../../docs/en/context/quant_mode_introduction.md) is as follows:

  * 0: no quantization -- not supported currently
  * 1: pertensor
  * 2: perchannel
  * 3: pertoken
  * 4: pergroup
  * 5: perblock
  * 6: mx quantization
  * 7: pertoken dynamic quantization

## Constraints

- Deterministic computation:
  - aclnnQuantGroupedMatMulAlltoAllv is deterministic by default.
- Communication engine constraints:
  - Ascend 950DT products: CCU communication and AI_CPU communication are supported. CCU supports only intra-node interconnection within the UB domain, and AI_CPU supports inter-node interconnection within the UB domain.
  - Ascend 960DT products: CCU communication and AI_CPU communication are supported. CCU supports only intra-node interconnection within the UB domain, and AI_CPU supports inter-node interconnection within the UB domain.
- CCU communication volume constraints (Ascend 950DT products, Ascend 960DT products):
  - When the CCU communication engine is used, the operator splits experts as evenly as possible into at most 8 fixed rounds of communication (each batch holds an even share of CeilDiv(e, 8) experts, with the tail batch absorbing the remainder). In each AlltoAllv round, the send and recv volumes between the current card and each peer card must not exceed 256MB; otherwise an error is reported. The total per-rank AllToAllv(y) volume is calculated as max(A, BSK) \* N1 \* sizeof(y_dtype) and must not exceed the number of communication rounds \* epWorldSize \* 256MB, where the number of communication rounds is at most 8. Due to uneven token distribution across experts, the actually supported total volume may be less than this limit.
- e * epWorldSize supports a maximum of 256. e indicates the number of experts on a single card and supports a maximum of 32. epWorldSize supports 2/4/8/16/32/64/128/256;
- The shape of gmmX is (A, H1). A is the sum of sendCounts, and the value range of H1 is (0, 65536);
- The shape of gmmWeight is (e, H1, N1), and the value range of N1 is (0, 65536);
- The shape of y is (BSK, N1). In the first dimension, K is in the range [2, 8], and BSK is the sum of recvCounts;
- mmX is the left matrix of the shared expert, with the shape of (BS, H2). The value range of H2 is (0, 12288];
- mmWeight is the right matrix of the shared expert, with the shape of (H2, N2). The value range of N2 is (0, 65536);
- sendCounts is the number of tokens sent to other cards, and the array size is e * epWorldSize;
- recvCounts is the number of tokens received from other cards, and the array size is e * epWorldSize;
- The quantization Scale, Mode, and other parameters of the routed expert and the shared expert are all required;
- The low-bit communication Mode is a required parameter, while DType and Scale are optional. When Mode is non-0, DType and Scale must be provided;
- Variables used in shapes in the parameter description:
  - BSK: number of tokens received by the current card. It is the sum of the recvCounts parameter. Value range: (0, 52428800).
  - H1: hidden size of the routed expert. Value range: (0, 65536).
  - H2: hidden size of the shared expert. Value range: (0, 12288].
  - e: number of experts on a single card. 0<e<=32. e * epWorldSize supports a maximum of 256.
  - N1: intermediate dimension of the routed-expert FFN. Value range: (0, 65536).
  - N2: intermediate dimension of the shared-expert FFN. Value range: (0, 65536).
  - BS: batch sequence size.
  - K: number of TopK experts selected. Range of K: [2, 8].
  - A: number of tokens sent by the current card. It is the sum of the sendCounts parameter.
  - The sum of A over all cards in the EP communicator equals the sum of BSK over all cards.
  - For mx quantization when gmmX and gmmWeight are FLOAT4_E2M1, H1 and H2 must be even numbers and cannot be 2. When transGmmWeight and transMmWeight are false, N1 and N2 must be even numbers.
  - The transpose states of gmmWeight and gmmWeightScale must be consistent: both transposed or both not transposed. The transpose states of mmWeight and mmWeightScale must also be consistent.
  - groupSize:
    - groupSize is valid only when the gmmXScale/gmmWeightScale/mmXScale/mmWeightScale inputs are 2D or higher; in other scenarios, 0 must be passed.
    - The groupSize value supports formula-based derivation: the passed groupSize is internally decomposed into groupSizeM, groupSizeN, and groupSizeK according to the following formula. When one or more of them are 0, groupSizeM, groupSizeN, and groupSizeK used for computation are reset based on the shapes of the gmmX/gmmWeight/mmX/mmWeight/gmmXScale/gmmWeightScale/mmXScale/mmWeightScale inputs. The setting principle: if groupSizeM=0, the quantization grouping value along the m dimension is derived by the API, and the derivation formula is groupSizeM = m / scaleM (m must be divisible by scaleM), where m is the same as m in the gmmX/mmX shape, and scaleM is the same as m in the gmmXScale/mmXScale shape; if groupSizeK=0, the quantization grouping value along the k dimension is derived by the API, and the derivation formula is groupSizeK = k / scaleK (k must be divisible by scaleK), where k is the same as k in the gmmX/mmX shape, and scaleK is the same as k in the gmmXScale/mmXScale shape; if groupSizeN=0, the quantization grouping value along the n dimension is derived by the API, and the derivation formula is groupSizeN = n / scaleN (n must be divisible by scaleN), where n is the same as n in the gmmWeight/mmWeight shape, and scaleN is the same as n in the gmmWeightScale/mmWeightScale shape.
    $$
    groupSize = groupSizeK | groupSizeN << 16 | groupSizeM << 32
    $$
    - If the reset condition is met, when the gmmXScale/gmmWeightScale/mmXScale/mmWeightScale inputs are 2D or higher and their data types are all FLOAT8_E8M0, the value combination [groupSizeM, groupSizeN, groupSizeK] is derived as [1, 1, 32], and the corresponding groupSize value is 4295032864.

- Quantization parameter constraints:
  - The current version supports pertensor quantization and mx quantization.
- Type Constraints
  - pertensor quantization

    | gmmX | gmmWeight | gmmXScale | gmmWeightScale | mmXScale | mmWeightScale | y |
    | :------: | :------: | :------: | :------: | :------: | :------: | :------: |
    | HIFLOAT8 | HIFLOAT8 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT16/BFLOAT16 |

  - mx quantization

    | gmmX | gmmWeight | gmmXScale | gmmWeightScale | mmXScale | mmWeightScale | y |
    | :------: | :------: | :------: | :------: | :------: | :------: | :------: |
    | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT16/BFLOAT16 |
    | FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT16/BFLOAT16 |
    | FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT16/BFLOAT16 |
    | FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT16/BFLOAT16 |
    | FLOAT4_E2M1 | FLOAT4_E2M1 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT16/BFLOAT16 |

  - The type of mmX is the same as that of gmmX, the type of mmWeight is the same as that of gmmWeight, and the type of mmY is the same as that of y.

## Calling Instructions

| Calling Method   | Sample Code                                  | Description                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| aclnn API | [test_aclnn_quant_grouped_mat_mul_allto_allv.cpp](./examples/test_aclnn_quant_grouped_mat_mul_allto_allv.cpp) | Calls the QuantGroupedMatMulAlltoAllv operator in the quantization scenario through the [aclnnQuantGroupedMatMulAlltoAllv](docs/aclnnQuantGroupedMatMulAlltoAllv_en.md) API. |
