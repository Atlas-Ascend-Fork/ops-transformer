# aclnnCausalConv1dFn

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:32:24.067Z pushedAt=2026-11-25T07:56:02.114Z nl=2 -->

## Applicable Products

<!-- npu="960" id7 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id7 -->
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

- Description: Performs the forward computation of causal 1D convolution (Causal Conv1d) (prefill / chunk-prefill). The operator internally supports features such as SiLU activation, cache index (cacheIndices), and initial state mode (initialStateMode).

- The following use cases are supported:
  - Use case 1 (prefill scenario - fixed batch):

    ```Cpp
    x: [batch, seqLen, dim]
    weight: [K,dim], where K∈{2,3,4}
    convStatesRef: [numCacheLines, stateLen, dim]
    biasOptional: [dim] or nullptr
    queryStartLocOptional: [batch+1] or nullptr
    cacheIndicesOptional: [batch] or nullptr
    initialStateModeOptional: [batch] or nullptr
    blockIdxFirstScheduledTokenOptional: [batch] or nullptr
    blockIdxLastScheduledTokenOptional: [batch] or nullptr
    initialStateIdxOptional: [batch] or nullptr
    numComputedTokensOptional: [batch] or nullptr
    activation: "silu" or "none"
    nullBlockId: int64_t
    blockSizeToAlign: int64_t
    y: [batch, seqLen, dim]
    ```

  - Use case 2 (prefill scenario — variable-length sequence):

    ```Cpp
    x: [cuSeqLen, dim]
    weight: [K, dim], where K∈{2,3,4}
    convStatesRef: [numCacheLines, stateLen, dim]
    biasOptional: [dim] or nullptr
    queryStartLocOptional: [batch+1] (must be provided)
    cacheIndicesOptional: [batch] or nullptr
    initialStateModeOptional: [batch] or nullptr
    blockIdxFirstScheduledTokenOptional: [batch] or nullptr
    blockIdxLastScheduledTokenOptional: [batch] or nullptr
    initialStateIdxOptional: [batch] or nullptr
    numComputedTokensOptional: [batch] or nullptr
    activation: "silu" or "none"
    nullBlockId: int64_t
    blockSizeToAlign: int64_t
    y: [cuSeqLen, dim]
    ```

    where cuSeqLen is the total length of all variable-length sequences concatenated in a batch.

- Formula:

  Causal Conv1d is a causal 1D convolution operator, commonly used in sequence modeling. At each time step $t$, it computes the convolution output $y_t$ based on the current input $x_t$, the convolution weight $w$, and the historical state.

  $$
  y_t = \text{Activation}\left(\sum_{j=0}^{W-1} w_j \cdot x_{t-j} + b\right)
  $$

  where $W$ is the convolution kernel width (2, 3, or 4 supported), $w_j$ is the convolution weight, $b$ is the bias (optional), and $\text{Activation}$ is the activation function (optional, SiLU). When `activation="none"`, no activation function is used. When `activation="silu"`, the SiLU activation function is used.

   When $t < W-1$ and there is no historical state, the output is zero (causal constraint).

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the `aclnnCausalConv1dFnGetWorkspaceSize` API to obtain the workspace size required for computation and the executor that includes the operator computation flow, and then call the `aclnnCausalConv1dFn` API to execute the computation.

```cpp
aclnnStatus aclnnCausalConv1dFnGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *weight,
    aclTensor       *convStatesRef,
    const aclTensor *biasOptional,
    const aclTensor *queryStartLocOptional,
    const aclTensor *cacheIndicesOptional,
    const aclTensor *initialStateModeOptional,
    const aclTensor *blockIdxFirstScheduledTokenOptional,
    const aclTensor *blockIdxLastScheduledTokenOptional,
    const aclTensor *initialStateIdxOptional,
    const aclTensor *numComputedTokensOptional,
    const char      *activation,
    int64_t         nullBlockId,
    int64_t         blockSizeToAlign,
    aclTensor       *y,
    uint64_t        *workspaceSize,
    aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnCausalConv1dFn(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnCausalConv1dFnGetWorkspaceSize

- **Parameters**:

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 230px">
  <col style="width: 100px">
  <col style="width: 320px">
  <col style="width: 400px">
  <col style="width: 180px">
  <col style="width: 80px">
  <col style="width: 130px">
  <col style="width: 110px">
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
      <td>x (aclTensor*)</td>
      <td>Input</td>
      <td>x in the Formula, representing the input sequence.</td>
      <td><ul><li>Empty tensor is not supported.</li><li>Fixed-batch prefill scenario: shape is [batch, seqLen, dim].</li><li>Variable-length prefill scenario: shape is [cuSeqLen, dim].</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2-3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weight (aclTensor*)</td>
      <td>Input</td>
      <td>w in the Formula, representing the causal 1D convolution kernel.</td>
      <td><ul><li>Empty tensor is not supported.</li><li>Shape is [K, dim], K∈{2,3,4}.</li></ul></td>
      <td>Data type consistent with x</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>convStatesRef (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Cache state tensor that stores the historical token data of each sequence. After each sequence completes computation, it is updated in place to the latest state.</td>
      <td><ul><li>Empty tensor is not supported.</li><li>Shape is [numCacheLines, stateLen, dim].</li><li>stateLen ≥ K-1.</li><li>numCacheLines ≥ batch (when cacheIndices is not provided).</li><li>After each call, the operator writes the latest state back to this tensor.</li></ul></td>
      <td>Data type consistent with x</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>biasOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Bias of the convolution.</td>
      <td>Shape is [dim].</td>
      <td>Data type consistent with x</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>queryStartLocOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Sequence start position index, recording the start position of each sequence in the concatenated tensor x. Must be provided in the variable-length sequence scenario.</td>
      <td>Shape is [batch+1]. queryStartLoc[0] must be 0, queryStartLoc[-1] must be equal to cuSeqLen, and values must be non-decreasing.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>cacheIndicesOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Cache index, specifying the index of the cache state corresponding to each sequence in convStates. When not passed, the identity mapping is used.</td>
      <td>Shape is [batch]. Values ∈ [0, numCacheLines), or equal to nullBlockId to indicate skipping the sequence. nullBlockId can be reused by multiple sequences (padding scenario); values other than nullBlockId must not be duplicated, otherwise, multiple sequences reading and writing the same cache slot will cause historical state errors and write conflicts.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>initialStateModeOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Initial state mode, indicating whether each sequence uses the cached initial state. When not passed, all are initialized from zero.</td>
      <td>Shape is [batch]. Values: 0 = zero initialization, 1 = use cache state. When enabled, additional workspace is required for snapshot.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>blockIdxFirstScheduledTokenOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>First scheduled token block index, pointing to the position of the first cache block to be filled in cacheIndices.</td>
      <td>Shape is [batch].</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>blockIdxLastScheduledTokenOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Last scheduled token block index, pointing to the position of the last cache block to be filled in cacheIndices.</td>
      <td>Shape is [batch].</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>initialStateIdxOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Initial state index, pointing to the position of the initial state in cacheIndices.</td>
      <td>Shape is [batch].</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>numComputedTokensOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Number of tokens completed for each sequence.</td>
      <td>Shape is [batch].</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>activation (const char*)</td>
      <td>Input</td>
      <td>Activation function type.</td>
      <td>"silu": SiLU; "none": no activation.</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>nullBlockId (int64_t)</td>
      <td>Input</td>
      <td>Used to skip batches that do not need to participate in computation.</td>
      <td>When cacheIndices[i]==nullBlockId, the batch is skipped and the corresponding output is filled with zeros. The user should set it to a value that does not appear in cacheIndices (such as -1) to avoid accidentally skipping valid batches.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>blockSizeToAlign (int64_t)</td>
      <td>Input</td>
      <td>Block size for cache state alignment.</td>
      <td>-</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y (aclTensor*)</td>
      <td>Output</td>
      <td>y in the Formula, representing the convolution output sequence.</td>
      <td><ul><li>Fixed-batch prefill: shape is [batch, seqLen, dim].</li><li>Variable-length sequence: shape is [cuSeqLen, dim].</li></ul></td>
      <td>Data type consistent with x</td>
      <td>ND</td>
      <td>2-3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size that the user needs to allocate on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which includes the operator computation flow.</td>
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
      <td>The passed x, weight, convStatesRef, and y are null pointers.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>
      The data types of the input and output are not within the supported range.<br>
      The data types of x, weight, convStatesRef, biasOptional, and y are inconsistent.<br>
      The data types of queryStartLocOptional, cacheIndicesOptional, initialStateModeOptional, and others are not INT32.<br>
      The shapes of the input and output tensors are not within the supported range.<br>
      The input attributes are not within the supported range.<br>
      dim does not satisfy the alignment requirement ((dim * dtypeSize) % 32 == 0 must be satisfied).<br>
      K is not within the range [2,4].<br>
      queryStartLocOptional is not provided in the variable-length scenario.<br>
      </td>
    </tr>
  </tbody></table>

## aclnnCausalConv1dFn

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
      <td>Workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnCausalConv1dFnGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which includes the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnCausalConv1dFn defaults to a deterministic implementation.

- Input shape constraints:
  - prefill scenario (fixed batch):
    - x is a 3D tensor of shape [batch, seqLen, dim], with seqLen > 0.
    - weight is 2D [K, dim], where K∈{2,3,4}.
    - convStatesRef is 3D [numCacheLines, stateLen, dim], where stateLen ≥ K-1 and numCacheLines ≥ batch.
    - dim range [64, 16384] and (dim * dtypeSize) % 32 == 0; batch range [1, 1024].
  - prefill scenario (variable-length sequence):
    - x is a 2D tensor of shape [cuSeqLen, dim].
    - queryStartLocOptional is 1D [batch+1] and must be provided.
    - convStatesRef is 3D [numCacheLines, stateLen, dim], where numCacheLines ≥ batch.
    - cuSeqLen is in the range [batch, 1024×1024].

- Input value range restrictions:
  - queryStartLocOptional[0] must be 0, queryStartLocOptional[-1] must equal cuSeqLen, and the values must be non-decreasing.
  - Values in cacheIndicesOptional range [0, numCacheLines) or equal nullBlockId to indicate skipping. nullBlockId can be repeated; values other than nullBlockId must not be repeated. Otherwise, multiple sequences reading and writing the same cache slot cause incorrect historical states and write conflicts.
  - Values of initialStateModeOptional must be in {0,1}.

- The convolution kernel width K supports only 2, 3, and 4.
- K is a compile-time constant and supports the FnRolling fast-path optimization.
- When the initialStateModeOptional input is present, the operator requires additional workspace for initial state snapshots.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_causal_conv1d_fn.h"

#define CHECK_RET(cond, return_expr)                                                                                   \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            return_expr;                                                                                               \
        }                                                                                                              \
    } while (0)

#define LOG_PRINT(message, ...)                                                                                        \
    do {                                                                                                               \
        printf(message, ##__VA_ARGS__);                                                                                \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

void PrintOutResult(const char *name, std::vector<int64_t> &shape, void **deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<aclFloat16> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    LOG_PRINT("%s (first 5 elements):\n", name);
    for (int64_t i = 0; i < 5 && i < size; i++) {
        LOG_PRINT("  [%ld] = %f\n", i, (double)aclFloat16ToFloat(resultData[i]));
    }
}

int Init(int32_t deviceId, aclrtContext *context, aclrtStream *stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateContext(context, deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateContext failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetCurrentContext(*context);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetCurrentContext failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, nullptr, 0, aclFormat::ACL_FORMAT_ND, shape.data(),
                              shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

int main()
{
    int32_t deviceId = 0;
    aclrtContext context;
    aclrtStream stream;
    auto ret = Init(deviceId, &context, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    void *xDeviceAddr = nullptr;
    void *weightDeviceAddr = nullptr;
    void *biasDeviceAddr = nullptr;
    void *convStatesDeviceAddr = nullptr;
    void *queryStartLocDeviceAddr = nullptr;
    void *yDeviceAddr = nullptr;

    aclTensor *x = nullptr;
    aclTensor *weight = nullptr;
    aclTensor *bias = nullptr;
    aclTensor *convStates = nullptr;
    aclTensor *queryStartLoc = nullptr;
    aclTensor *y = nullptr;

    int32_t batchSize = 2;
    int32_t seqLen = 4;
    int32_t dim = 64;
    int32_t width = 3;
    int32_t stateLen = width;

    std::vector<int64_t> xShape = {batchSize * seqLen, dim};
    std::vector<int64_t> weightShape = {width, dim};
    std::vector<int64_t> biasShape = {dim};
    std::vector<int64_t> convStatesShape = {batchSize, stateLen, dim};
    std::vector<int64_t> queryStartLocShape = {batchSize + 1};
    std::vector<int64_t> yShape = {batchSize * seqLen, dim};

    std::vector<int16_t> xHostData(GetShapeSize(xShape), 1);
    std::vector<int16_t> weightHostData(GetShapeSize(weightShape), 1);
    std::vector<int16_t> biasHostData(GetShapeSize(biasShape), 0);
    std::vector<int16_t> convStatesHostData(GetShapeSize(convStatesShape), 0);
    std::vector<int32_t> queryStartLocHostData = {0, seqLen, batchSize * seqLen};
    std::vector<int16_t> yHostData(GetShapeSize(yShape), 0);

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_BF16, &weight);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(biasHostData, biasShape, &biasDeviceAddr, aclDataType::ACL_BF16, &bias);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(convStatesHostData, convStatesShape, &convStatesDeviceAddr, aclDataType::ACL_BF16, &convStates);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(queryStartLocHostData, queryStartLocShape, &queryStartLocDeviceAddr, aclDataType::ACL_INT32, &queryStartLoc);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_BF16, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor;
    const char *activation = "silu";
    int64_t nullBlockId = 0;
    int64_t blockSizeToAlign = 0;

    ret = aclnnCausalConv1dFnGetWorkspaceSize(x, weight, convStates, bias, queryStartLoc, nullptr, nullptr,
                                              nullptr, nullptr, nullptr, nullptr,
                                              activation, nullBlockId, blockSizeToAlign,
                                              y, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCausalConv1dFnGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnCausalConv1dFn(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCausalConv1dFn failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    PrintOutResult("convStates (in-place updated)", convStatesShape, &convStatesDeviceAddr);
    PrintOutResult("y", yShape, &yDeviceAddr);

    aclDestroyTensor(x);
    aclDestroyTensor(weight);
    aclDestroyTensor(bias);
    aclDestroyTensor(convStates);
    aclDestroyTensor(queryStartLoc);
    aclDestroyTensor(y);

    aclrtFree(xDeviceAddr);
    aclrtFree(weightDeviceAddr);
    aclrtFree(biasDeviceAddr);
    aclrtFree(convStatesDeviceAddr);
    aclrtFree(queryStartLocDeviceAddr);
    aclrtFree(yDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
