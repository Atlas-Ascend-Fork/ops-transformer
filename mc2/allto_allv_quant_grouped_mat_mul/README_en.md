# AlltoAllvQuantGroupedMatMul

English | [简体中文](./README.md)

## Product Support Status

| Product                                        | Supported |
| :------------------------------------------ | :------: |
| <term>Ascend 960DT products</term>               |    √     |
| <term>Ascend 950DT products</term>               |    √     |
| <term>Atlas A3 products</term>  |    ×     |
| <term>Atlas A2 products</term>  |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                   |    ×     |
| <term>Atlas inference products</term>                           |    ×     |
| <term>Atlas training products</term>                           |    ×     |

## Function Description

- **Operator function**: Fuses AlltoAllv and quantized GroupedMatMul for routed experts, and enables parallel fusion with the quantized shared-expert MatMul. **Communication comes before computation**.

- **Computation formula**:
Assume that the total number of cards in the communicator is epWorldSize, the number of routed experts on each card after communication is e, and the grouped matrix multiplication on each card computes only the experts of that card. The computation formula for each card is as follows:
  - Grouped matrix multiplication computation of the shared expert on the current card

    $$
    mm\_y=(mm\_x × mm\_x\_scale) @ (mm\_weight × mm\_weight\_scale)
    $$

  - Alltoallv communication and permute

    $$
    permute\_out=Alltoallv(gmm\_x)
    $$

  - Grouped matrix multiplication computation of routed experts along the expert dimension on the current card

    $$
    gmm\_y=(permute\_out × gmm\_x\_scale) @ (gmm\_weight × gmm\_weight\_scale)
    $$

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
        <th>Parameter Name</th>
        <th>Input/Output/Attribute</th>
        <th>Description</th>
        <th>Data Type</th>
        <th>Data Format</th>
    </tr></thead>
    <tbody>
    <tr>
        <td>gmm_x</td>
        <td>Input</td>
        <td>After AlltoAllv communication, the result of this input serves as the left matrix of the GroupedMatMul computation.</td>
        <td>HIFLOAT8, FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>gmm_weight</td>
        <td>Input</td>
        <td>Right matrix of the GroupedMatMul computation.</td>
        <td>HIFLOAT8, FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>gmm_x_scale</td>
        <td>Input</td>
        <td>Quantization factor of gmm_x.</td>
        <td>FLOAT32, FLOAT8_E8M0</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>gmm_weight_scale</td>
        <td>Input</td>
        <td>Quantization factor of gmm_weight.</td>
        <td>FLOAT32, FLOAT8_E8M0</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>send_counts_tensor</td>
        <td>Optional Input</td>
        <td>Reserved parameter. In the current version, only nullptr can be passed.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>recv_counts_tensor</td>
        <td>Optional Input</td>
        <td>Reserved parameter. In the current version, only nullptr can be passed.</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>mm_x</td>
        <td>Optional Input</td>
        <td>Optional input. Left matrix in the shared-expert MatMul computation.</td>
        <td>Same as gmm_x</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>mm_weight</td>
        <td>Optional Input</td>
        <td>Optional input. Right matrix in the shared-expert MatMul computation.</td>
        <td>Same as gmm_weight</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>mm_x_scale</td>
        <td>Optional Input</td>
        <td>Optional input. Quantization factor of mm_x.</td>
        <td>FLOAT32, FLOAT8_E8M0</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>mm_weight_scale</td>
        <td>Optional Input</td>
        <td>Optional input. Quantization factor of mm_weight.</td>
        <td>FLOAT32, FLOAT8_E8M0</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>gmm_y</td>
        <td>Output</td>
        <td>Output of the routed-expert computation.</td>
        <td>FLOAT16, BFLOAT16</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>mm_y</td>
        <td>Optional Output</td>
        <td>Output of the shared-expert computation.</td>
        <td>Same as gmm_y</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>permute_out</td>
        <td>Optional Output</td>
        <td>Output after the permute operation.</td>
        <td>Same as gmm_x</td>
        <td>ND</td>
    </tr>
    <tr>
        <td>group</td>
        <td>Attribute</td>
        <td>Communicator name for expert parallelism. The string length must be in the range (0, 128).</td>
        <td>STRING</td>
        <td>-</td>
    </tr>
    <tr>
        <td>ep_world_size</td>
        <td>Attribute</td>
        <td>Size of the EP communicator.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>send_counts</td>
        <td>Attribute</td>
        <td>Number of tokens sent to other cards.</td>
        <td>aclIntArray* (element type INT64)</td>
        <td>-</td>
    </tr>
    <tr>
        <td>recv_counts</td>
        <td>Attribute</td>
        <td>Number of tokens received from other cards.</td>
        <td>aclIntArray* (element type INT64)</td>
        <td>-</td>
    </tr>
    <tr>
        <td>gmm_x_quant_mode</td>
        <td>Attribute</td>
        <td>Quantization mode of gmm_x.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>gmm_weight_quant_mode</td>
        <td>Attribute</td>
        <td>Quantization mode of gmm_weight.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>trans_gmm_weight</td>
        <td>Optional Attribute</td>
        <td>Whether the right matrix of GroupedMatMul needs to be transposed.</td>
        <td>BOOL</td>
        <td>-</td>
    </tr>
    <tr>
        <td>trans_mm_weight</td>
        <td>Optional Attribute</td>
        <td>Whether the right matrix of the shared-expert MatMul needs to be transposed.</td>
        <td>BOOL</td>
        <td>-</td>
    </tr>
    <tr>
        <td>permute_out_flag</td>
        <td>Optional Attribute</td>
        <td>Whether permute_out needs to be output.</td>
        <td>BOOL</td>
        <td>-</td>
    </tr>
    <tr>
        <td>mm_x_quant_mode</td>
        <td>Attribute</td>
        <td>Quantization mode of mm_x.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>mm_weight_quant_mode</td>
        <td>Attribute</td>
        <td>Quantization mode of mm_weight.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>group_size</td>
        <td>Optional Attribute</td>
        <td>Indicates, in quantization, how many elements of the gmm_x/gmm_weight/mm_x/mm_weight input along the corresponding dimension can be quantized using one element of the gmm_x_scale/gmm_weight_scale/mm_x_scale/mm_weight_scale input along that dimension.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>y_dtype</td>
        <td>Optional Attribute</td>
        <td>Data type of the gmm_y output. The default value is DT_UNDEFINED(28), in which case the output type follows gmm_x. FLOAT16(1) and BFLOAT16(27) are supported.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>mm_dtype</td>
        <td>Optional Attribute</td>
        <td>Data type of the mm_y output. The default value is DT_UNDEFINED(28), in which case the output type follows gmm_x. FLOAT16(1) and BFLOAT16(27) are supported.</td>
        <td>INT64</td>
        <td>-</td>
    </tr>
    <tr>
        <td>comm_mode</td>
        <td>Optional Attribute</td>
        <td>Communication mode. The default value is ai_cpu. For details about the optional values and product support, see Constraints.</td>
        <td>STRING</td>
        <td>-</td>
    </tr>
    </tbody></table>

## Constraints

- Communication engine constraints:
  - `aclnnAlltoAllvQuantGroupedMatMul` (V1): Only AI CPU communication is supported.
  - `aclnnAlltoAllvQuantGroupedMatMulV2` (V2):
    - <term>Ascend 950DT products</term>: Supports CCU communication and AI_CPU communication. CCU supports only intra-node interconnection within the UB domain, and AI_CPU supports inter-node interconnection within the UB domain.
    - <term>Ascend 960DT products</term>: Supports CCU communication and AI_CPU communication, and both support intra-node and inter-node interconnection within the UB domain.

- CCU communication volume constraints (only for <term>Ascend 950DT products</term> and <term>Ascend 960DT products</term> of the `aclnnAlltoAllvQuantGroupedMatMulV2` API):
  - When the CCU communication engine is used, the operator splits experts as evenly as possible into at most 8 fixed rounds of communication. In each AlltoAllv round, the send and recv volumes between the current card and each peer card must not exceed 256MB; otherwise an error is reported. The total per-rank AlltoAllv(gmmX) volume is calculated as max(A, BSK) \* H1 \* sizeof(gmmX_dtype) and must not exceed 8 \* 256MB. Due to uneven token distribution across experts, the actually supported total volume may be less than 8 \* 256MB.

- Deterministic computation:
  - `aclnnAlltoAllvQuantGroupedMatMul` is deterministic by default.

- Variables used in shapes in the parameter description:
  - BSK: number of tokens sent by the current card. It is the sum of the sendCounts parameter. Value range: (0, 52428800).
  - H1: hidden size of the routed expert. Value range: (0, 65536).
  - H2: hidden size of the shared expert. Value range: (0, 12288].
  - e: number of experts on a single card. Value range: (0, 32]. e * epWorldSize supports a maximum of 256.
  - N1: head_num of the routed expert. Value range: (0, 65536).
  - N2: head_num of the shared expert. Value range: (0, 65536).
  - BS: batch sequence size.
  - K: number of TopK experts selected. Range of K: [2, 8].
  - A: number of tokens received by the current card. It is the sum of the recvCounts parameter.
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

    | gmmX | gmmWeight | gmmXScale | gmmWeightScale | mmXScale | mmWeightScale | gmmY |
    | :------: | :------: | :------: | :------: | :------: | :------: | :------: |
    | HIFLOAT8 | HIFLOAT8 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT16/BFLOAT16 |

  - mx quantization

    | gmmX | gmmWeight | gmmXScale | gmmWeightScale | mmXScale | mmWeightScale | gmmY |
    | :------: | :------: | :------: | :------: | :------: | :------: | :------: |
    | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT16/BFLOAT16 |
    | FLOAT8_E4M3FN | FLOAT8_E5M2 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT16/BFLOAT16 |
    | FLOAT8_E5M2 | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT16/BFLOAT16 |
    | FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT16/BFLOAT16 |
    | FLOAT4_E2M1 | FLOAT4_E2M1 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT16/BFLOAT16 |

  - The type of mmX is the same as that of gmmX, the type of mmWeight is the same as that of gmmWeight, the type of mmY is the same as that of gmmY, and the type of permuteOut is the same as that of gmmX.

## Calling Instructions

| Calling Method   | Sample Code           | Description                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn API  | [test_aclnn_allto_allv_quant_grouped_mat_mul.cpp](./examples/test_aclnn_allto_allv_quant_grouped_mat_mul.cpp) | Calls the AlltoAllvQuantGroupedMatMul operator through the [aclnnAlltoAllvQuantGroupedMatMul](docs/aclnnAlltoAllvQuantGroupedMatMul_en.md) API. |
