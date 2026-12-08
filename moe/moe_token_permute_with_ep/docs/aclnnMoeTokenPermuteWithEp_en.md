# aclnnMoeTokenPermuteWithEp

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-22T15:31:07.927Z -->

## Applicable Products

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
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- **Description**: The MoE permute operation. It broadcasts tokens and optional probs based on indices, sorts them, and slices them according to the range specified in rangeOptional.
- **Formula**:
  - When paddedMode is `false`, the formula is as follows. topK indicates the number of experts selected for each token. If Indices is 2-dimensional, topK equals the size of the last dimension of Indices. If Indices is 1-dimensional, topK is 1. In the parameter table and constraints below, topK_num refers to topK.

    $$
    sortedIndicesFirst=argSort(\text{flatten}(Indices))
    $$

    $$
    sortedIndicesOut=argSort(sortedIndicesFirst)
    $$

    When rangeOptional[0] < rangeOptional[1] and rangeOptional[0] <= sortedIndicesOut[i] < rangeOptional[1]:

    $$
    permuteTokensOut[sortedIndicesOut[i] - rangeOptional[0]]=tokens[i//topK]
    $$

    $$
    permuteProbsOut[sortedIndicesOut[i] - rangeOptional[0]]=probsOptional[i]
    $$

    When rangeOptional[0] == rangeOptional[1] (including the default [0, 0]), no slicing is performed and the full range [0, num_tokens*topK) is output: permuteTokensOut[sortedIndicesOut[i]] = tokens[i//topK] and permuteProbsOut[sortedIndicesOut[i]] = probsOptional[i].

  - When paddedMode is `true` (not supported yet):

    $$
    permuteTokensOut[i]=tokens[Indices[i]]
    $$

    $$
    sortedIndicesOut=Indices
    $$

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnMoeTokenPermuteWithEpGetWorkspaceSize" API to obtain the workspace size required for the computation and the executor containing the operator computation flow, and then call the "aclnnMoeTokenPermuteWithEp" API to execute the computation.

```cpp
aclnnStatus aclnnMoeTokenPermuteWithEpGetWorkspaceSize(
    const aclTensor    *tokens,
    const aclTensor    *indices,
    const aclTensor    *probsOptional,
    const aclIntArray  *rangeOptional,
    int64_t             numOutTokens,
    bool                paddedMode,
    const aclTensor    *permuteTokensOut,
    const aclTensor    *sortedIndicesOut,
    const aclTensor    *permuteProbsOut,
    uint64_t           *workspaceSize,
    aclOpExecutor     **executor)
```

```cpp
aclnnStatus aclnnMoeTokenPermuteWithEp(
    void            *workspace,
    uint64_t         workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream      stream)
```

## aclnnMoeTokenPermuteWithEpGetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
    <col style="width: 170px">
    <col style="width: 120px">
    <col style="width: 300px">
    <col style="width: 550px">
    <col style="width: 212px">
    <col style="width: 100px">
    <col style="width: 190px">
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
      <td>tokens</td>
      <td>Input</td>
      <td>Represents the input tokens in permute.</td>
      <td><ul><li>Empty tensors are not supported.</li><li>Must be a 2D tensor with shape (num_tokens, hidden_size).</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>Input</td>
      <td>Represents the expert indices of the input tokens.</td>
      <td><ul><li>Empty tensors are not supported.</li><li>Requires a 1D or 2D shape.</li><li>When paddedMode is false, indicates the topK expert indices for processing each input token, with a shape of (num_tokens, topK_num) or (num_tokens).</li><li>When paddedMode is true, indicates the token indices selected by each expert (not supported yet).</li><li>The range of topK_num (the size of the last dimension when 2D, and 1 when 1D) is [1, 512].</li><li>The number of elements (num_tokens * topK_num) must be less than 16777215, that is, no more than 16777214.</li><li>The element value range is [0, 16777214] (greater than or equal to 0 and less than 16777215). Outside this range, only a single value is supported as the maximum or minimum value of this data type (INT32 or INT64) for use as an invalid-position marker; the sorting results of other out-of-range values are incorrect.</li></ul></td>
      <td>INT32, INT64</td>
      <td>ND</td>
      <td>1 or 2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>probsOptional</td>
      <td>Optional input</td>
      <td>Indicates the expert probabilities corresponding to the input tokens.</td>
      <td><ul><li>Optional input. When not passed in, permuteProbsOut is not output; in this case permuteProbsOut does not participate in computation and result comparison, but a valid aclTensor must still be passed in (a null pointer is not allowed).</li><li>When passed in, the shape must be the same as that of indices, the data type must be the same as that of tokens, and it must not be an empty tensor.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>1 or 2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rangeOptional</td>
      <td>Optional input</td>
      <td>Valid range of EP split.</td>
      <td><ul><li>Empty is supported.</li><li>The size is 2, and the element type is INT64.</li><li>When not empty, both elements start and end must be within [0, num_tokens*topK]; otherwise an error is reported.</li><li>When start equals end (including the default [0, 0]), the full num_tokens*topK rows are output.</li><li>When empty, probsOptional and permuteProbsOut are ignored, and the execution logic falls back to aclnnMoeTokenPermute.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>numOutTokens</td>
      <td>Input</td>
      <td>Parameter related to the number of output tokens.</td>
      <td><ul><li>Takes effect only when rangeOptional is empty, in which case the slice start is 0 and the slice end is this parameter value.</li><li>A value of 0 indicates that no token is deleted, and num_tokens*topK rows are output; a positive integer retains the first numOutTokens rows of the sorting result.</li><li>The value range is [0, num_tokens*topK]; negative values and values greater than num_tokens*topK are not supported, and an out-of-range value returns a failure.</li><li>When rangeOptional is not empty, this parameter is ignored, and the number of output tokens is determined by rangeOptional.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>paddedMode</td>
      <td>Input</td>
      <td>Indicates whether padded mode is used.</td>
      <td>The value can be false or true.<ul><li>false: non-padded mode, where indices are sorted.</li><li>true: padded mode, where indices have been padded to represent the token indexes selected by each expert. In this case, indices are not sorted (not supported yet).</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>permuteTokensOut</td>
      <td>Output</td>
      <td>Tokens that are expanded and sorted according to indices.</td>
      <td><ul><li>Must be a 2D tensor: when rangeOptional is not empty and start &lt; end, the shape is (rangeOptional[1] - rangeOptional[0], hidden_size), and when start == end, the shape is (num_tokens*topK_num, hidden_size); when rangeOptional is empty, the shape is (numOutTokens, hidden_size), and when numOutTokens is 0, the first dimension is num_tokens*topK_num.</li><li>The data type is the same as that of tokens.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>sortedIndicesOut</td>
      <td>Output</td>
      <td>The mapping between permuteTokensOut and tokens.</td>
      <td><ul><li>Must be a 1D tensor with shape (num_tokens * topK_num).</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>permuteProbsOut</td>
      <td>Output</td>
      <td>Probs expanded and sorted based on indices.</td>
      <td><ul><li>Must be a 1D tensor: when rangeOptional is not empty and start &lt; end, the shape is (rangeOptional[1] - rangeOptional[0]), and when start == end, the shape is (num_tokens*topK_num,); when rangeOptional is empty, the shape is (numOutTokens,), and when numOutTokens is 0, it is (num_tokens*topK_num,).</li><li>The data type is the same as that of tokens; when probsOptional is not passed in, this output does not participate in computation and result comparison.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the size of the workspace to be requested on the Device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:
  <table style="undefined;table-layout: fixed; width: 1180px">
    <colgroup>
      <col style="width: 250px">
      <col style="width: 130px">
      <col style="width: 800px">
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
        <td>A required input or required output tensor is a null pointer.</td>
      </tr>
      <tr>
        <td>ACLNN_ERR_PARAM_INVALID</td>
        <td>161002</td>
        <td>The data type or data format of a required input or required output is out of the supported range.</td>
      </tr>
      <tr>
        <td rowspan="13">ACLNN_ERR_INNER_TILING_ERROR</td>
        <td rowspan="13">561002</td>
        <td>The shape dimension of tokens is not 2.</td>
      </tr>
      <tr>
        <td>The first dimension of tokens or indices is 0 (empty tensors are not supported).</td>
      </tr>
      <tr>
        <td>The hidden_size (the second dimension) of tokens is not greater than 0, or hidden_size is so large that integer overflow occurs.</td>
      </tr>
      <tr>
        <td>The shape of indices is not 1D or 2D, or the first dimension of indices is not equal to the first dimension of tokens when paddedMode is false.</td>
      </tr>
      <tr>
        <td>The topK (the size of the last dimension of indices) is out of the range [1, 512].</td>
      </tr>
      <tr>
        <td>The number of elements of indices (num_tokens * topK) is greater than or equal to 16777215.</td>
      </tr>
      <tr>
        <td>The size of rangeOptional is not 2 when rangeOptional is not empty.</td>
      </tr>
      <tr>
        <td>When rangeOptional is supplied, start or end is outside [0, num_tokens * topK]. When rangeOptional is omitted, numOutTokens is outside the same range.</td>
      </tr>
      <tr>
        <td>When probsOptional is passed in, its shape dimension is inconsistent with that of indices, or its first dimension is inconsistent with the first dimension of tokens.</td>
      </tr>
      <tr>
        <td>When probsOptional is passed in, its shape contains a zero dimension.</td>
      </tr>
      <tr>
        <td>When probsOptional is passed in, its data type is not within the supported range (BFLOAT16, FLOAT16, FLOAT32).</td>
      </tr>
      <tr>
        <td>The shapes of the outputs permuteTokensOut, sortedIndicesOut, and permuteProbsOut are inconsistent with the inferred results.</td>
      </tr>
      <tr>
        <td>paddedMode is true (not supported yet).</td>
      </tr>
    </tbody>
  </table>

- **Notes:**
  - 161001 applies only to null pointers of required inputs/outputs. probsOptional and rangeOptional are optional parameters; passing nullptr is a valid usage and is handled by the default logic.
  - 161002 applies only to the data type or data format of required inputs/outputs. The data type of the optional input probsOptional is validated during tiling; if it is invalid, 561002 is returned.

## aclnnMoeTokenPermuteWithEp

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1148px"><colgroup>
  <col style="width: 170px">
  <col style="width: 134px">
  <col style="width: 844px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address allocated on the device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the device, obtained by calling the first-phase API aclnnMoeTokenPermuteWithEpGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor that contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream for executing tasks.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- tokens must be 2D with shape (num_tokens, hidden_size), and its first dimension num_tokens must be the same as the first dimension of indices; indices must be 1D or 2D.
- Supported boundaries:
  - The number of elements of indices (num_tokens * topK_num) is less than 16777215 (no more than 16777214), and the element values are within [0, 16777214]. A single int32/int64 maximum or minimum value can be used as an invalid-position marker.
  - The range of topK_num is [1, 512].
  - When rangeOptional is not empty, its size is 2, and both elements start and end are within [0, num_tokens*topK_num]; when rangeOptional is empty, the value range of numOutTokens is [0, num_tokens*topK_num], where 0 indicates that no token is deleted.
  - The input tokens and indices do not support empty tensors: both num_tokens and hidden_size must be greater than 0, and a call with num_tokens being 0 is not supported; probsOptional is an optional input and may not be passed in. When it is passed in, its shape must be the same as that of indices and it must not be an empty tensor.
  - When probsOptional is not passed in, permuteProbsOut does not participate in computation and result comparison, but a valid aclTensor must still be passed in (a null pointer is not allowed); its shape is recommended to be consistent with the inferred shape of permuteProbsOut in the parameter table.
  - paddedMode supports only false.
- Deterministic computation:
  - aclnnMoeTokenPermuteWithEp defaults to a deterministic implementation.

## Example

The following sample code is for reference only. For details, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
// Reorder tokens and their routing probabilities according to indices.
#include "acl/acl.h"
#include "aclnnop/aclnn_moe_token_permute_with_ep.h"
#include <iostream>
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
    // Boilerplate code for resource initialization.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}
template <typename T>
int CreateAclIntArray(const std::vector<T>& hostData, void** deviceAddr, aclIntArray** intArray) {
  auto size = GetShapeSize(hostData) * sizeof(T);
  // Call aclrtMalloc to allocate memory on the device.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  // Call aclrtMemcpy to copy the data on the host to the memory on the device.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Call aclCreateIntArray to create an aclIntArray.
  *intArray = aclCreateIntArray(hostData.data(), hostData.size());
  return 0;
}
template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy data from the host to the device memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    // Call the aclCreateTensor API to create an aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}
int main() {
    // 1. Boilerplate for device/stream initialization. For details, see the list of ACL APIs.
    // Set deviceId based on the actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // Handle the check as needed.
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. Prepare three tokens with two expert choices per token.
    std::vector<int64_t> xShape = {3, 4};
    std::vector<int64_t> idxShape = {3, 2};
    std::vector<int64_t> probsShape = {3, 2};
    std::vector<int64_t> expandedXOutShape = {4, 4};
    std::vector<int64_t> idxOutShape = {6};
    std::vector<int64_t> expandedProbsOutShape = {4};

    void* xDeviceAddr = nullptr;
    void* indicesDeviceAddr = nullptr;
    void* probsDeviceAddr = nullptr;
    void* expandedXOutDeviceAddr = nullptr;
    void* sortedIndicesOutDeviceAddr = nullptr;
    void* expandedProbsOutDeviceAddr = nullptr;
    void* rangeDeviceAddr = nullptr;
    aclTensor* tokens = nullptr;
    aclTensor* indices = nullptr;
    aclTensor* probs = nullptr;
    aclIntArray* rangeOptional = nullptr;
    int64_t numOutTokens = 6;
    bool paddedMode = false;

    aclTensor* permuteTokensOut = nullptr;
    aclTensor* sortedIndicesOut = nullptr;
    aclTensor* expandedProbsOut = nullptr;
    std::vector<float> xHostData = {0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2, 0.3, 0.3, 0.3, 0.3};
    std::vector<int> indicesHostData = {1, 2, 3, 1, 2, 3};
    std::vector<float> probsHostData = {0.5, 0.3, 0.4, 0.2, 0.5, 0.4};
    std::vector<float> expandedXOutHostData = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int> sortedIndicesOutHostData = {0, 0, 0, 0, 0, 0};
    std::vector<float> expandedProbsOutHostData = {0, 0, 0, 0};
    // Select sorted positions [1, 5), which gives four output rows.
    std::vector<int64_t> rangeHostData = {1, 5};
    // Create tokens and indices. The probs tensor supplies probsOptional.
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &tokens);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indicesHostData, idxShape, &indicesDeviceAddr, aclDataType::ACL_INT32, &indices);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(probsHostData, probsShape, &probsDeviceAddr, aclDataType::ACL_BF16, &probs);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the three outputs. The expandedProbsOut tensor receives permuteProbsOut.
    ret = CreateAclTensor(expandedXOutHostData, expandedXOutShape, &expandedXOutDeviceAddr, aclDataType::ACL_BF16, &permuteTokensOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sortedIndicesOutHostData, idxOutShape, &sortedIndicesOutDeviceAddr, aclDataType::ACL_INT32, &sortedIndicesOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expandedProbsOutHostData, expandedProbsOutShape, &expandedProbsOutDeviceAddr, aclDataType::ACL_BF16, &expandedProbsOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the EP range.
    ret = CreateAclIntArray(rangeHostData, &rangeDeviceAddr, &rangeOptional);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 3. Run aclnnMoeTokenPermuteWithEp.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // Call the first-phase API of aclnnMoeTokenPermuteWithEp.
    ret = aclnnMoeTokenPermuteWithEpGetWorkspaceSize(tokens, indices, probs, rangeOptional, numOutTokens, paddedMode, permuteTokensOut, sortedIndicesOut, expandedProbsOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeTokenPermuteWithEpGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    // Allocate device memory based on the workspaceSize calculated by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // Call the second-phase API of aclnnMoeTokenPermuteWithEp.
    ret = aclnnMoeTokenPermuteWithEp(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeTokenPermuteWithEp failed. ERROR: %d\n", ret); return ret);
    // 4. Boilerplate: synchronously wait for the task execution to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. Read and print the three outputs.
    auto expandedXSize = GetShapeSize(expandedXOutShape);
    std::vector<float> expandedXData(expandedXSize, 0);
    ret = aclrtMemcpy(expandedXData.data(), expandedXData.size() * sizeof(expandedXData[0]), expandedXOutDeviceAddr, expandedXSize * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < expandedXSize; i++) {
        LOG_PRINT("expandedXData[%ld] is: %f\n", i, expandedXData[i]);
    }
    auto sortedIndicesSize = GetShapeSize(idxOutShape);
    std::vector<int> sortedIndicesData(sortedIndicesSize, 0);
    ret = aclrtMemcpy(sortedIndicesData.data(), sortedIndicesData.size() * sizeof(sortedIndicesData[0]), sortedIndicesOutDeviceAddr, sortedIndicesSize * sizeof(int32_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < sortedIndicesSize; i++) {
        LOG_PRINT("sortedIndicesData[%ld] is: %d\n", i, sortedIndicesData[i]);
    }
    auto expandedProbsSize = GetShapeSize(expandedProbsOutShape);
    std::vector<float> expandedProbsData(expandedProbsSize, 0);
    ret = aclrtMemcpy(expandedProbsData.data(), expandedProbsData.size() * sizeof(expandedProbsData[0]), expandedProbsOutDeviceAddr, expandedProbsSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < expandedProbsSize; i++) {
        LOG_PRINT("expandedProbsData[%ld] is: %f\n", i, expandedProbsData[i]);
    }
    // 6. Release the tensors and the range array.
    aclDestroyTensor(tokens);
    aclDestroyTensor(indices);
    aclDestroyTensor(probs);
    aclDestroyTensor(permuteTokensOut);
    aclDestroyTensor(sortedIndicesOut);
    aclDestroyTensor(expandedProbsOut);

    // 7. Release device resources.
    aclrtFree(xDeviceAddr);
    aclrtFree(indicesDeviceAddr);
    aclrtFree(probsDeviceAddr);
    aclrtFree(expandedXOutDeviceAddr);
    aclrtFree(sortedIndicesOutDeviceAddr);
    aclrtFree(expandedProbsOutDeviceAddr);
    aclrtFree(rangeDeviceAddr);
    if (workspaceSize > 0) {
      aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```

Expected output:

- `permuteTokensOut` has shape `[4, 4]` and contains rows 1, 0, 2, and 1 of `tokens`, using zero-based row numbers.
- `sortedIndicesOut` is `[0, 2, 4, 1, 3, 5]`. Each entry gives the position of the corresponding route in the full sorted sequence.
- `permuteProbsOut` contains the probability tensor entries at flattened indices `[3, 1, 4, 2]`, in that order.
