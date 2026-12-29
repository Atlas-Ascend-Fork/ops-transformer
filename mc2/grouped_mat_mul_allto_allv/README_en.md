# GroupedMatMulAlltoAllv

English | [简体中文](./README.md)

## Product Support

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                             |    √     |
| <term>Ascend 950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                               |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Description

- Operator function: Fuses routed expert GroupedMatMul, Unpermute, and AlltoAllv, and fuses them in parallel with the shared expert MatMul. **Compute first, then communicate.**

- Calculation formula:
  - Routed experts:

    $$
    gmmY = gmmX \times gmmWeight \\
    unpermuteOut = Unpermute(gmmY) \\
    y = AlltoAllv(unpermuteOut)
    $$

  - Shared expert:

    $$
    mmY = mmX \times mmWeight
    $$

## Parameter Description

<table style="undefined;table-layout: fixed; width: 1392px"> <colgroup>
 <col style="width: 120px">
 <col style="width: 120px">
 <col style="width: 160px">
 <col style="width: 150px">
 <col style="width: 80px">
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
   <td>This input undergoes AlltoAllv communication, and the result after communication serves as the left matrix of the GroupedMatMul calculation. 2 dimensions are supported, with shape (A, H1).</td>
   <td>FLOAT16, BFLOAT16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>gmm_weight</td>
   <td>Input</td>
   <td>Right matrix of the GroupedMatMul calculation. The data type is the same as that of gmm_x. 3 dimensions are supported, with shape (e, H1, N1).</td>
   <td>FLOAT16, BFLOAT16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>send_counts_tensor</td>
   <td>Optional Input</td>
   <td>Optional input with shape (e * ep_world_size,). Not yet supported in the current version. By default, nullptr is passed.</td>
   <td>INT32, INT64</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>recv_counts_tensor</td>
   <td>Optional Input</td>
   <td>Optional input with shape (e * ep_world_size,). Not yet supported in the current version. By default, nullptr is passed.</td>
   <td>INT32, INT64</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>mm_x</td>
   <td>Optional Input</td>
   <td>Optional input, the left matrix in the shared expert MatMul calculation. It must be passed together with mm_weight, or both must be nullptr (not passed by default). The data type is the same as that of gmm_x. 2 dimensions are supported, with shape (BS, H2).</td>
   <td>FLOAT16, BFLOAT16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>mm_weight</td>
   <td>Optional Input</td>
   <td>Optional input, the right matrix in the shared expert MatMul calculation. It must be passed together with mm_x, or both must be nullptr (not passed by default). The data type is the same as that of gmm_x. 2 dimensions are supported, with shape (H2, N2).</td>
   <td>FLOAT16, BFLOAT16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>y</td>
   <td>Output</td>
   <td>Final calculation result. The data type is the same as that of the input gmm_x. 2 dimensions are supported, with shape (BSK, N1).</td>
   <td>FLOAT16, BFLOAT16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>mm_y</td>
   <td>Optional Output</td>
   <td>Output of the shared expert MatMul. The data type is the same as that of mm_x. 2 dimensions are supported, with shape (BS, N2). It is output only when both mm_x and mm_weight are passed.</td>
   <td>FLOAT16, BFLOAT16</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>group</td>
   <td>Attribute</td>
   <td>Communicator for expert parallelism. The string length must be in (0, 128).</td>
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
   <td>Number of tokens sent to other cards. The data type is INT64, the value size is e * ep_world_size, the maximum is 1024 for AIV communication, and the maximum is 256 for other communication engines.</td>
   <td>aclIntArray* (element type INT64)</td>
   <td>-</td>
  </tr>
  <tr>
   <td>recv_counts</td>
   <td>Attribute</td>
   <td>Number of tokens received from other cards. The data type is INT64, the value size is e * ep_world_size, the maximum is 1024 for AIV communication, and the maximum is 256 for other communication engines.</td>
   <td>aclIntArray* (element type INT64)</td>
   <td>-</td>
  </tr>
  <tr>
   <td>trans_gmm_weight</td>
   <td>Optional Attribute</td>
   <td>Whether gmm_weight needs to be transposed. true indicates that transposition is required, and false indicates that no transposition is performed. The default value is false (not transposed).</td>
   <td>BOOL</td>
   <td>-</td>
  </tr>
  <tr>
   <td>trans_mm_weight</td>
   <td>Optional Attribute</td>
   <td>Whether the shared expert mm_weight needs to be transposed. true indicates that transposition is required, and false indicates that no transposition is performed. The default value is false (not transposed).</td>
   <td>BOOL</td>
   <td>-</td>
  </tr>
  <tr>
   <td>comm_mode</td>
   <td>Optional Attribute</td>
   <td>Communication engine type. The default value is "ai_cpu".</td>
   <td>STRING</td>
   <td>-</td>
  </tr>
 </tbody></table>

## Constraints

- Communication engine constraints:
  - <term>Atlas A2 products</term>: Only AIV communication is supported
  - <term>Atlas A3 products</term>: AI CPU communication and AIV communication are supported.
  - <term>Ascend 950DT products</term>: CCU communication and AI_CPU communication are supported. CCU supports interconnection only within the UB domain of a single machine, and AI_CPU supports UB domain interconnection across machines.
  - <term>Ascend 960DT products</term>: CCU communication and AI_CPU communication are supported. CCU supports interconnection only within the UB domain of a single machine, and AI_CPU supports UB domain interconnection across machines.

- CCU communication volume constraints (<term>Ascend 950DT products</term>, <term>Ascend 960DT products</term>):
  - When the CCU communication engine is used, the operator splits experts as evenly as possible into at most 8 fixed rounds of communication (each batch holds an even share of CeilDiv(e, 8) experts, with the tail batch absorbing the remainder). In each AlltoAllv round, the send and recv volumes between the current card and each peer card must not exceed 256MB; otherwise an error is reported. The total per-rank AllToAllv(y) volume is calculated as max(A, BSK) * N1 * sizeof(y_dtype) and must not exceed the number of communication rounds * epWorldSize * 256MB, where the number of communication rounds is at most 8. Due to uneven token distribution across experts, the actually supported total volume may be less than this limit.

- ep_world_size product-specific constraints:
  - <term>Atlas A2 products</term>: Supports 2, 4, and 8.
  - <term>Atlas A3 products</term>: Supports 8, 16, 32, 64, and 128.
  - <term>Ascend 950DT products</term>: Supports 2, 4, 8, 16, 32, 64, 128, and 256.
  - <term>Ascend 960DT products</term>: Supports 2, 4, 8, 16, 32, 64, 128, and 256.

- Variables used in shapes in the parameter description:
  - BSK: Number of tokens received by the current card, which is the sum of the recvCounts parameter. The value range is (0, 52428800).
  - H1: Indicates the hidden size of the routed experts. The value range is (0, 65536).
  - H2: Indicates the hidden size of the shared expert. The value range is (0, 12288].
  - e: Indicates the number of experts on a single card. AIV communication requires e > 0 and e * epWorldSize supports a maximum of 1024; other communication engines require e<=32 and e * epWorldSize supports a maximum of 256.
  - N1: Indicates head_num of the routed experts. The value range is (0, 65536).
  - N2: Indicates head_num of the shared expert. The value range is (0, 65536).
  - BS: batch sequence size.
  - K: Indicates that TopK experts are selected. AIV communication of Atlas A3 products supports [2, 16], and other scenarios support [2, 8].
  - A: Number of tokens sent by the current card, which is the sum of the sendCounts parameter.
  - The sum of the A parameters of all cards in the EP communicator equals the sum of the BSK parameters of all cards.

- <term>Atlas A3 products</term>  : Performance degradation may occur when the communication volume of a single card is below 2MB.

- <term>Atlas A2 products</term>: Both A and BSK must be in the range [1, 5000000], and N1 must not exceed 32768. The `HCCL_BUFFSIZE` of each card in the communicator must be set based on the maximum sending volume and satisfy `HCCL_BUFFSIZE >= max(200, ceil(A * N1 * 2 / 1048576) + 21)`, in MiB. Each FLOAT16 and BFLOAT16 element occupies 2 bytes.

## Calling Instructions

| Calling Method  | Sample Code                                  | Description                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| aclnn API | [test_aclnn_grouped_mat_mul_allto_allv.cpp](./examples/test_aclnn_grouped_mat_mul_allto_allv.cpp) | Calls the GroupedMatMulAlltoAllv operator through the [aclnnGroupedMatMulAlltoAllv](docs/aclnnGroupedMatMulAlltoAllv_en.md) API. |
