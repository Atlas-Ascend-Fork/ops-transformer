# MoeDistributeCombineAddRmsNorm

English | [简体中文](./README.md)

## Product Support Status

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>     |    √     |
| <term>Ascend 950DT products</term>     |    √     |
| <term>Atlas A3 products</term>       |    √     |
| <term>Atlas A2 products</term> |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                               |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Function Description

**Operator function: performs AllToAllV communication, then aggregates the received data (multiplied by weights and then added), and then completes the fused Add + RmsNorm. TP (Tensor Parallelism) domain communication is no longer supported in the current version, and TP-related parameters are reserved parameters.

**Computation formulas**:

$$
ataOut = AllToAllV(expandX)\\
combineOut = Sum(expertScales * ataOut) + sharedExpertX\\
x = combineOut + residualX\\
y = \frac{x}{RMS(x)} * gamma,\quad\text{where}RMS(x) = \sqrt{\frac{1}{H}\sum_{i=1}^{H}x_{i}^{2}+normEps}
$$

Note that this interface must be used together with aclnnMoeDistributeDispatchV2, which is equivalent to returning the data along the same path over which the MoeDistributeDispatchV2 operator collected it.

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
 </tr>
</thead>
<tbody>
 <tr>
  <td>expandX</td>
  <td>Input</td>
  <td>Token features expanded according to expertIds. It must be a 2D tensor with shape (A, H).</td>
  <td>BFLOAT16</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>expertIds</td>
  <td>Input</td>
  <td>TopK expert indices of each token. It must be a 2D tensor with shape (Bs, K).</td>
  <td>INT32</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>assistInfoForCombine</td>
  <td>Input</td>
  <td>Corresponds to the assistInfoForCombineOut output in aclnnMoeDistributeDispatchV2. It must be a 1D tensor with shape (A * 128,).</td>
  <td>INT32</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>epSendCounts</td>
  <td>Input</td>
  <td>Corresponds to the epRecvCounts output in aclnnMoeDistributeDispatchV2. It must be a 1D tensor with shape (epWorldSize * localExpertNum,).</td>
  <td>INT32</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>expertScales</td>
  <td>Input</td>
  <td>Weights of the topK experts of each token. It must be a 2D tensor with shape (Bs, K).</td>
  <td>FLOAT32</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>residualX</td>
  <td>Input</td>
  <td>Right matrix of the Add in AddRmsNorm. It must be a 3D tensor with shape (Bs, 1, H).</td>
  <td>BFLOAT16</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>gamma</td>
  <td>Input</td>
  <td>gamma input in RmsNorm. It must be a 1D tensor with shape (H,).</td>
  <td>BFLOAT16</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>tpSendCountsOptional</td>
  <td>Optional input</td>
  <td>Reserved parameter; TP-domain communication is no longer supported. Pass a null pointer.</td>
  <td>INT32</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>xActiveMaskOptional</td>
  <td>Optional input</td>
  <td>Indicates whether a token participates in communication. Valid data or a null pointer can be passed; by default, all tokens participate in communication. When 1D, the shape is (BS, ); when 2D, the shape is (BS, K).</td>
  <td>BOOL</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>activationScaleOptional</td>
  <td>Optional input</td>
  <td>Reserved parameter. Not supported in the current version; pass a null pointer.</td>
  <td>-</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>weightScaleOptional</td>
  <td>Optional input</td>
  <td>Reserved parameter. Not supported in the current version; pass a null pointer.</td>
  <td>-</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>groupListOptional</td>
  <td>Optional input</td>
  <td>Reserved parameter. Not supported in the current version; pass a null pointer.</td>
  <td>-</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>expandScalesOptional</td>
  <td>Optional input</td>
  <td>Corresponds to the expandScales output in aclnnMoeDistributeDispatchV2; reserved parameter. Not supported in the current version; pass a null pointer.</td>
  <td>-</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>sharedExpertXOptional</td>
  <td>Optional input</td>
  <td>Indicates the tokens computed by the shared experts. Valid data or a null pointer can be passed; when 2D, the shape is (Bs, H); when 3D, the shape is (Bs, 1, H).</td>
  <td>BFLOAT16</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>groupEp</td>
  <td>Attribute</td>
  <td>EP communicator name (expert parallel communicator). The string length range is [1, 128).</td>
  <td>STRING</td>
  <td>-</td>
 </tr>
 <tr>
  <td>epWorldSize</td>
  <td>Attribute</td>
  <td>EP communicator size. The value range must be consistent with aclnnMoeDistributeDispatchV2.</td>
  <td>INT64</td>
  <td>-</td>
 </tr>
 <tr>
  <td>epRankId</td>
  <td>Attribute</td>
  <td>ID of the local card in the EP domain. The value range is [0, epWorldSize), and the epRankId values of the cards in the same EP communicator must be unique.</td>
  <td>INT64</td>
  <td>-</td>
 </tr>
 <tr>
  <td>moeExpertNum</td>
  <td>Attribute</td>
  <td>Number of MoE experts. moeExpertNum % (epWorldSize - sharedExpertRankNum) = 0 must be satisfied.</td>
  <td>INT64</td>
  <td>-</td>
 </tr>
 <tr>
  <td>groupTp</td>
  <td>Optional attribute</td>
  <td>TP communicator name (reserved parameter; not supported in the current version). The default value is &quot;&quot;.</td>
  <td>STRING</td>
  <td>-</td>
 </tr>
 <tr>
  <td>tpWorldSize</td>
  <td>Optional attribute</td>
  <td>TP communicator size (reserved parameter; not supported in the current version). Only 0 or 1 is allowed; the default value is 0.</td>
  <td>INT64</td>
  <td>-</td>
 </tr>
 <tr>
  <td>tpRankId</td>
  <td>Optional attribute</td>
  <td>ID of the local card in the TP domain (reserved parameter; not supported in the current version). Pass 0; the default value is 0.</td>
  <td>INT64</td>
  <td>-</td>
 </tr>
 <tr>
  <td>expertShardType</td>
  <td>Optional attribute</td>
  <td>Indicates the distribution type of shared expert cards. Currently only 0 can be passed, indicating that shared expert cards are placed before MoE expert cards. The default value is 0.</td>
  <td>INT64</td>
  <td>-</td>
 </tr>
 <tr>
  <td>sharedExpertNum</td>
  <td>Optional attribute</td>
  <td>Indicates the number of shared experts. Not supported in the current version; pass 0. The default value is 0.</td>
  <td>INT64</td>
  <td>-</td>
 </tr>
 <tr>
  <td>sharedExpertRankNum</td>
  <td>Optional attribute</td>
  <td>Indicates the number of shared expert cards. Not supported in the current version; pass 0. The default value is 0.</td>
  <td>INT64</td>
  <td>-</td>
 </tr>
 <tr>
  <td>globalBs</td>
  <td>Optional attribute</td>
  <td>Global batch size in the EP domain. When the Bs values of all ranks are the same, globalBs = Bs * epWorldSize or 0. When the Bs values of ranks differ, globalBs = maxBs * epWorldSize (maxBs is the maximum single-card Bs value). The default value is 0.</td>
  <td>INT64</td>
  <td>-</td>
 </tr>
 <tr>
  <td>outDtype</td>
  <td>Optional attribute</td>
  <td>Specifies the data type of the output x; reserved parameter. Not supported in the current version; pass 0. The default value is 0.</td>
  <td>INT64</td>
  <td>-</td>
 </tr>
 <tr>
  <td>commQuantMode</td>
  <td>Optional attribute</td>
  <td>Communication quantization type. Not supported in the current version; pass 0. The default value is 0.</td>
  <td>INT64</td>
  <td>-</td>
 </tr>
 <tr>
  <td>groupListType</td>
  <td>Optional attribute</td>
  <td>Format of groupList; reserved parameter. Not supported in the current version; pass 1. The default value is 1.</td>
  <td>INT64</td>
  <td>-</td>
 </tr>
 <tr>
  <td>commAlg</td>
  <td>Optional attribute</td>
  <td>Indicates the communication-affinity memory layout algorithm. Reserved field; not supported in the current version. The default value is &quot;&quot;.</td>
  <td>STRING</td>
  <td>-</td>
 </tr>
 <tr>
  <td>normEps</td>
  <td>Optional attribute</td>
  <td>Used to prevent a divide-by-zero error in AddRmsNorm. The default value is 1e-6.</td>
  <td>FLOAT</td>
  <td>-</td>
 </tr>
 <tr>
  <td>yOut</td>
  <td>Output</td>
  <td>Output result after RmsNorm. It must be a 3D tensor.</td>
  <td>BFLOAT16</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>rstdOut</td>
  <td>Output</td>
  <td>Inverse standard deviation in RmsNorm (1/RMS(x)). It must be a 3D tensor with shape (Bs, 1, 1).</td>
  <td>FLOAT32</td>
  <td>ND</td>
 </tr>
 <tr>
  <td>xOut</td>
  <td>Output</td>
  <td>Output result after Add. It must be a 3D tensor with shape (Bs, 1, H).</td>
  <td>BFLOAT16</td>
  <td>ND</td>
 </tr>
</tbody>
</table>

## Constraints

- The aclnnMoeDistributeDispatchV2 interface and the aclnnMoeDistributeCombineAddRmsNorm interface must be used together. For details, refer to the invocation example.

- The values of the groupEp, epWorldSize, moeExpertNum, groupTp, tpWorldSize, expertShardType, sharedExpertNum, sharedExpertRankNum, and globalBs parameters used during interface invocation must be consistent across all cards, must be consistent across different layers in the network, and must also be consistent with the corresponding parameters of aclnnMoeDistributeDispatchV2.

- `epWorldSize` value range:
    - <term>Atlas A3 products</term>: [2, 768].
    - <term>Ascend 950DT products</term>, <term>Ascend 960DT products</term>: [2, 1024].

- <term>Atlas A3 products</term>: in this scenario, a single card contains dual dies (also known as bare dies), so "the local card" in the parameter description refers to a single die.

- Shape format description in the parameter description:
    - A: indicates the maximum number of tokens that the local card needs to distribute; the value range is as follows:
        - For shared experts, A = Bs *epWorldSize* sharedExpertNum / sharedExpertRankNum must be satisfied.
        - For MoE experts, when globalBs is 0, A >= Bs *epWorldSize* min(localExpertNum, K) must be satisfied; when globalBs is not 0, A >= globalBs * min(localExpertNum, K) must be satisfied.
    - H: indicates the hidden size (hidden layer size); the value range is [1024, 8192].
    - Bs: indicates the batch sequence size, that is, the number of tokens finally output by the local card; the value range is 0 < Bs ≤ 512 for <term>Atlas A3 products</term> and <term>Ascend 950DT products</term>, and 0 < Bs ≤ 1024 for <term>Ascend 960DT products</term>.
    - K: indicates selecting topK experts; the value range is 0 < K ≤ 16, and 0 < K ≤ moeExpertNum must also be satisfied.
    - localExpertNum: indicates the number of experts on the local card.
        - For shared expert cards, localExpertNum = 1
        - For MoE expert cards, localExpertNum = moeExpertNum / (epWorldSize - sharedExpertRankNum). TP-domain communication is not supported in the current version.

- HCCL_BUFFSIZE:
    Before invoking this interface, check whether the value of the HCCL_BUFFSIZE environment variable is reasonable. This environment variable indicates the memory size occupied by a single communicator, in MB; the default value is 200 MB when it is not configured. It must satisfy >= 2 and 1024 ^ 2 *(HCCL_BUFFSIZE - 2) / 2 >= (BS* 2 *(H + 128)* (epWorldSize * localExpertNum + K + 1)), where localExpertNum must use the number of local experts on MoE expert cards (the formula above applies to <term>Atlas A3 products</term> and <term>Ascend 950DT products</term>).
    - <term>Ascend 960DT products</term>: The physical window is 2 \* `HCCL_BUFFSIZE` \* 1024 ^ 2 bytes, the first 1 MB is the state area, and the data window is 2 \* `HCCL_BUFFSIZE` \* 1024 ^ 2 - 1024 ^ 2; tiling checks the following conditions (`maxBS` = `globalBS` / `epWorldSize`; when `globalBS` is 0, use `BS` \* `epWorldSize`):
        - RSW protocol (tried first): `CombinePage` = `SelectRswBufferTier(2 * H)`, `DispatchPage` = `SelectRswBufferTier(Align32(2 * H) + 32)`, where `SelectRswBufferTier(x)` returns the smallest of 16KB, 32KB, 64KB, 128KB, 256KB, 512KB, 1MB, and 2MB that satisfies `x + 128 <= page size`; let `halfWin` = data window / 2, and both conditions below must be satisfied:
            - `halfWin >= 1024 ^ 2 + maxBS * (K + sharedExpertNum) * CombinePage`;
            - `ceil(maxBS / batch) * DispatchPage * epWorldSize * localExpertNum + DispatchPage - 1 <= halfWin - 1024 ^ 2 - maxBS * (K + sharedExpertNum) * CombinePage`, where `batch = min(ubBatch, 1 + (DispatchPage - 128 - DispatchTokenBytes) / AlignUp(DispatchTokenBytes, 4KB))`, `DispatchTokenBytes` defaults to `Align32(2 * H) + 32` (when communication quantization/scales are enabled on the Dispatch side, use the actual token length on the Dispatch side), and `ubBatch` is the number of tokens that the UB capacity can hold.
          If satisfied, tiling enables RSW; otherwise, it falls back to the 480-byte packed block layout below.
        - Fallback layout: `2 * (maxBS * epWorldSize * localExpertNum * 480Align512(Align32(2 * H) + 32) + maxBS * (K + sharedExpertNum) * 480Align512(2 * H)) <= 2 * HCCL_BUFFSIZE * 1024 ^ 2 - 1024 ^ 2`.
        - Where `Align32(x) = ((x + 32 - 1) / 32) * 32`, `AlignUp(x, y) = ((x + y - 1) / y) * y`, and `480Align512(x) = ((x + 480 - 1) / 480) * 512`.

- Communicator usage constraints:
    - In one model, aclnnMoeDistributeCombineAddRmsNorm and aclnnMoeDistributeDispatchV2 support only the same EP communicator, and no other operators are allowed in that communicator.
    - TP-domain communication is currently not supported.

- Communication mode constraints:
    - <term>Ascend 950DT products</term> and <term>Ascend 960DT products</term>: only UB Memory communication is supported.

## Invocation Description

| Invocation Method  | Sample Code                                  | Description                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| aclnn interface | [test_aclnn_moe_distribute_combine_add_rms_norm.cpp](./examples/test_aclnn_moe_distribute_combine_add_rms_norm.cpp) | Invoke the moe_distribute_combine_add_rms_norm operator through the [aclnnMoeDistributeCombineAddRmsNorm](docs/aclnnMoeDistributeCombineAddRmsNorm_en.md) interface. |
