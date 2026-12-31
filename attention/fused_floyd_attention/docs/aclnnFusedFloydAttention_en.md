# aclnnFusedFloydAttention

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T09:26:06.776Z -->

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

- Description: In training scenarios, the FloydAttention algorithm is used to compute multi-dimensional self-attention.

- Formula:

    The forward calculation formula of attention is as follows:

    $$
    weights = Softmax(attenMask + scale*(einsum(query, key1^T) + einsum(query, key2^T)))
    $$

    $$
    attention\_out = einsum(weights, value1) + einsum(weights, value2)
    $$

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnFusedFloydAttentionGetWorkspaceSize" API to obtain the workspace size required for the computation and the executor containing the operator computation flow, and then call the "aclnnFusedFloydAttention" API to perform the computation.

```Cpp
aclnnStatus aclnnFusedFloydAttentionGetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *key1,
    const aclTensor *value1,
    const aclTensor *key2,
    const aclTensor *value2,
    const aclTensor *attenMaskOptional,
    double           scaleValueOptional,
    const aclTensor *softmaxMaxOut,
    const aclTensor *softmaxSumOut,
    const aclTensor *attentionOutOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnFusedFloydAttention(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    aclrtStream       stream)
```

## aclnnFusedFloydAttentionGetWorkspaceSize

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1565px"><colgroup>
      <col style="width: 146px">
      <col style="width: 135px">
      <col style="width: 326px">
      <col style="width: 246px">
      <col style="width: 275px">
      <col style="width: 101px">
      <col style="width: 190px">
      <col style="width: 146px">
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
          <td>query</td>
          <td>Input</td>
          <td>The query in the formula.</td>
          <td>Data type must be the same as the data types of key1/value1/key2/value2.</td>
          <td>FLOAT16, BFLOAT16</td>
          <td>ND</td>
          <td>[B,H,N,M,D]</td>
          <td>√</td>
        </tr>
        <tr>
          <td>key1</td>
          <td>Input</td>
          <td>The key1 in the formula.</td>
          <td>The data type must be the same as that of query/value1/key2/value2.</td>
          <td>FLOAT16, BFLOAT16</td>
          <td>ND</td>
          <td>[B,H,N,K,D]</td>
          <td>√</td>
        </tr>
        <tr>
          <td>value1</td>
          <td>Input</td>
          <td>value1 in the formula.</td>
          <td>The data type must be the same as that of query/key1/key2/value2.</td>
          <td>FLOAT16, BFLOAT16</td>
          <td>ND</td>
          <td>[B,H,N,K,D]</td>
          <td>√</td>
        </tr>
        <tr>
          <td>key2</td>
          <td>Input</td>
          <td>key2 in the formula.</td>
          <td>The data type must be the same as that of query/key1/value1/value2.</td>
          <td>FLOAT16,BFLOAT16</td>
          <td>ND</td>
          <td>[B,H,K,M,D]</td>
          <td>√</td>
        </tr>
        <tr>
          <td>value2</td>
          <td>Input</td>
          <td>value2 in the formula.</td>
          <td>Data type is the same as that of query/key1/value1/key2.</td>
          <td>FLOAT16, BFLOAT16</td>
          <td>ND</td>
          <td>[B,H,K,M,D]</td>
          <td>√</td>
        </tr>
        <tr>
          <td>attenMaskOptional</td>
          <td>Optional input</td>
          <td>attenMask in the formula. In the current version, this parameter must be passed in, and null pointers are not supported. If a null pointer is passed, the first-phase API returns 561002.</td>
          <td>A value of 1 indicates that the bit does not participate in the computation, and 0 indicates that it does.</td>
          <td>BOOL, UINT8</td>
          <td>ND</td>
          <td>[B,1,N,1,K]</td>
          <td>√</td>
        </tr>
        <tr>
          <td>scaleValueOptional</td>
          <td>Input</td>
          <td>A double on the host. It is scale in the formula and represents the scaling factor.</td>
          <td>It is passed by value. The recommended value is 1.0; the source code does not restrict the value range. A common value is 1/sqrt(D), where D is the last dimension of query.</td>
          <td>DOUBLE</td>
          <td>-</td>
          <td>-</td>
          <td>-</td>
        </tr>
        <tr>
          <td>softmaxMaxOut</td>
          <td>Output</td>
          <td>Intermediate output of the forward attention computation.</td>
          <td>The output shape is [B,H,N,M,8].</td>
          <td>FLOAT</td>
          <td>ND</td>
          <td>[B,H,N,M,8]</td>
          <td>√</td>
        </tr>
        <tr>
          <td>softmaxSumOut</td>
          <td>Output</td>
          <td>Intermediate output of the attention forward computation.</td>
          <td>The output shape is [B,H,N,M,8].</td>
          <td>FLOAT</td>
          <td>ND</td>
          <td>[B,H,N,M,8]</td>
          <td>√</td>
        </tr>
        <tr>
          <td>attentionOutOut</td>
          <td>Output</td>
          <td>Final output of the formula.</td>
          <td>The data type is the same as that of query.</td>
          <td>FLOAT16, BFLOAT16</td>
          <td>ND</td>
          <td>[B,H,N,M,D]</td>
          <td>√</td>
        </tr>
        <tr>
          <td>workspaceSize</td>
          <td>Output</td>
          <td>Returns the workspace size to be allocated on the Device side.</td>
          <td>-</td>
          <td>-</td>
          <td>-</td>
          <td>-</td>
          <td>-</td>
        </tr>
        <tr>
          <td>executor</td>
          <td>Output</td>
          <td>Returns the op executor, which contains the operator computation flow.</td>
          <td>-</td>
          <td>-</td>
          <td>-</td>
          <td>-</td>
          <td>-</td>
        </tr>
      </tbody>
    </table>

- **Return Value**

  Returns an aclnnStatus status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API validates input parameters. If the following error codes occur, the corresponding causes are:

    <table style="undefined;table-layout: fixed; width: 1146px"><colgroup>
    <col style="width: 283px">
    <col style="width: 120px">
    <col style="width: 743px">
    </colgroup>
    <thead>
    <tr>
        <th>Return Value</th>
        <th>Error Code</th>
        <th>Description</th>
    </tr></thead>
    <tbody>
    <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>If a required input, output, or attribute is passed as a null pointer, 161001 is returned.</td>
    </tr>
    <tr>
        <td>ACLNN_ERR_PARAM_INVALID</td>
        <td>161002</td>
        <td>The data types and data formats of query, key1, value1, key2, value2, attenMaskOptional, softmaxMaxOut, softmaxSumOut, or attentionOutOut are not in the supported range.</td>
    </tr>
     <tr>
      <td rowspan="1">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="1">561002</td>
      <td>An exception occurs during tiling. query, key1, value1, key2, value2, or attenMaskOptional does not comply with the constraints.</td>
    </tr>
    </tbody>
    </table>

## aclnnFusedFloydAttention

- **Parameters**

    <table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
    <col style="width: 168px">
    <col style="width: 128px">
    <col style="width: 854px">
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
        <td>Workspace memory address allocated on the device.</td>
    </tr>
    <tr>
        <td>workspaceSize</td>
        <td>Input</td>
        <td>Workspace size allocated on the device, obtained by the first-phase API aclnnFusedFloydAttentionGetWorkspaceSize.</td>
    </tr>
    <tr>
        <td>executor</td>
        <td>Input</td>
        <td>Operator executor that contains the operator computation flow.</td>
    </tr>
    <tr>
        <td>stream</td>
        <td>Input</td>
        <td>Specifies the stream for executing tasks.</td>
    </tr>
    </tbody>
    </table>

- **Return Value**

    aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints<a name="1"></a>

- When this API is used with PyTorch, ensure that the versions of CANN-related packages and PyTorch-related packages match.
- aclnnFusedFloydAttention defaults to a non-deterministic implementation and does not support enabling determinism through aclrtSetSysParamOpt.
- This API does not support non-contiguous output.
- Constraints on data shape:
  - B: value range is 1 to 2k.
  - H: value range is 1 to 256.
  - N: value range is 16 to 1M, and N%16==0.
  - M: value range is 128 to 1M, and M%128==0.
  - K: value range is 128 to 1M, and K%128==0.
  - D: value range is 32/64/128.

- Axes 0/1/2/4 (B/H/N/D) of query and key1 must be the same; only axis 3 differs (M for query and K for key1).
- Axes 0/1/4 (B/H/D) of key2 and query must be the same; axis 2 (K) of key2 must match axis 3 of key1; axis 3 (M) of key2 must match axis 3 of query.
- key1 and value1 must have the same shape.
- key2 and value2 must have the same shape.
- softmaxMax and softmaxSum must have the same shape.
- D only supports 32, 64, or 128.
- K and D must also satisfy `2 * K * (D + 32) <= 524288`.
- query/key1/value1/key2/value2/attentionOutOut support only FLOAT16 and BFLOAT16. FLOAT32 is not supported; passing FLOAT32 returns 161002 from the first-phase API.
- Due to the underlying instruction limitations, the performance degrades significantly when M\*D>=65536 or K\*D>=65536. In addition, the operator execution may time out when K is large. In either case, it is recommended to use concatenated small operators instead.

## Example

The following sample code is for reference only. For details about the compilation and execution procedure, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```c++
#include <iostream>
#include <memory>
#include <vector>
#include <cstdint>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_fused_floyd_attention.h"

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
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

void PrintOutResultFp16(std::vector<int64_t> &shape, void** deviceAddr) {
  auto size = GetShapeSize(shape);
  std::vector<aclFloat16> resultData(size, 0);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                         *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
  size = size > 1000 ? 1000 : size; // Print no more than 1000 elements.
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("mean result[%ld] is: %f\n", i, aclFloat16ToFloat(resultData[i]));
  }
}

void PrintOutResult(std::vector<int64_t> &shape, void** deviceAddr) {
  auto size = GetShapeSize(shape);
  std::vector<float> resultData(size, 0);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                         *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
  size = size > 1000 ? 1000 : size; // The number of printed data elements is less than or equal to 1000.
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("mean result[%ld] is: %f\n", i, resultData[i]);
  }
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // Boilerplate: AscendCL initialization.
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  if (ret != ACL_SUCCESS) {
    LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
    aclFinalize();
    return ret;
  }
  ret = aclrtCreateStream(stream);
  if (ret != ACL_SUCCESS) {
    LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ret;
  }
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate device-side memory.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy host-side data to device-side memory.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_SUCCESS) {
    LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
    aclrtFree(*deviceAddr);
    *deviceAddr = nullptr;
    return ret;
  }

  // Compute the strides of the contiguous tensor.
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call aclCreateTensor to create an aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  if (*tensor == nullptr) {
    LOG_PRINT("aclCreateTensor failed.\n");
    aclrtFree(*deviceAddr);
    *deviceAddr = nullptr;
    return -1;
  }
  return 0;
}

struct AclRuntimeGuard {
  int32_t deviceId;
  aclrtStream stream;

  AclRuntimeGuard(int32_t id, aclrtStream s) : deviceId(id), stream(s) {}
  AclRuntimeGuard(const AclRuntimeGuard&) = delete;
  AclRuntimeGuard& operator=(const AclRuntimeGuard&) = delete;

  ~AclRuntimeGuard()
  {
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
  }
};

struct TensorResource {
  void* deviceAddr = nullptr;
  aclTensor* tensor = nullptr;

  TensorResource() = default;
  TensorResource(const TensorResource&) = delete;
  TensorResource& operator=(const TensorResource&) = delete;

  ~TensorResource()
  {
    if (tensor != nullptr) {
      aclDestroyTensor(tensor);
    }
    if (deviceAddr != nullptr) {
      aclrtFree(deviceAddr);
    }
  }
};

int main() {
  // 1. (Boilerplate) Initialize device/stream. For details, see the AscendCL external API list.
  // Set deviceId based on the actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
  AclRuntimeGuard runtime(deviceId, stream);

  // 2. Construct the input and output. Custom construction is required based on the API.
  int64_t B = 1;
  int64_t H = 32;
  int64_t N = 128;
  int64_t M = 128;
  int64_t K = 128;
  int64_t D = 32;
  double scaleValue = 1.0; // Recommended value: 1.0, and 1/sqrt(D) is also common.

  int64_t q_size = B * H * N * M * D;
  int64_t key1_size = B * H * N * K * D;
  int64_t key2_size = B * H * K * M * D;
  int64_t atten_mask_size = B * 1 * N * 1 * K;

  std::vector<int64_t> qShape = {B, H, N, M, D};
  std::vector<int64_t> key1Shape = {B, H, N, K, D};
  std::vector<int64_t> key2Shape = {B, H, K, M, D};
  std::vector<int64_t> value1Shape = {B, H, N, K, D};
  std::vector<int64_t> value2Shape = {B, H, K, M, D};
  std::vector<int64_t> attenmaskShape = {B, 1, N, 1, K};
  std::vector<int64_t> attentionOutShape = {B, H, N, M, D};
  std::vector<int64_t> softmaxMaxShape = {B, H, N, M, 8};
  std::vector<int64_t> softmaxSumShape = {B, H, N, M, 8};

  std::vector<aclFloat16> qHostData(q_size, aclFloatToFloat16(1.0f));
  std::vector<aclFloat16> key1HostData(key1_size, aclFloatToFloat16(1.0f));
  std::vector<aclFloat16> value1HostData(key1_size, aclFloatToFloat16(1.0f));
  std::vector<aclFloat16> key2HostData(key2_size, aclFloatToFloat16(1.0f));
  std::vector<aclFloat16> value2HostData(key2_size, aclFloatToFloat16(1.0f));
  std::vector<uint8_t> attenmaskHostData(atten_mask_size, 0);
  std::vector<aclFloat16> attentionOutHostData(B*H*N*M*D, aclFloatToFloat16(0.0f));
  std::vector<float> softmaxMaxHostData(B*H*N*M*8, 0.0);
  std::vector<float> softmaxSumHostData(B*H*N*M*8, 0.0);

  TensorResource q;
  ret = CreateAclTensor(qHostData, qShape, &q.deviceAddr, aclDataType::ACL_FLOAT16, &q.tensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  TensorResource key1;
  ret = CreateAclTensor(key1HostData, key1Shape, &key1.deviceAddr, aclDataType::ACL_FLOAT16, &key1.tensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  TensorResource value1;
  ret = CreateAclTensor(value1HostData, value1Shape, &value1.deviceAddr, aclDataType::ACL_FLOAT16, &value1.tensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  TensorResource key2;
  ret = CreateAclTensor(key2HostData, key2Shape, &key2.deviceAddr, aclDataType::ACL_FLOAT16, &key2.tensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  TensorResource value2;
  ret = CreateAclTensor(value2HostData, value2Shape, &value2.deviceAddr, aclDataType::ACL_FLOAT16, &value2.tensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  TensorResource attenMask;
  ret = CreateAclTensor(attenmaskHostData, attenmaskShape, &attenMask.deviceAddr, aclDataType::ACL_UINT8, &attenMask.tensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  TensorResource attentionOut;
  ret = CreateAclTensor(attentionOutHostData, attentionOutShape , &attentionOut.deviceAddr, aclDataType::ACL_FLOAT16, &attentionOut.tensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  TensorResource softmaxMax;
  ret = CreateAclTensor(softmaxMaxHostData, softmaxMaxShape, &softmaxMax.deviceAddr, aclDataType::ACL_FLOAT, &softmaxMax.tensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  TensorResource softmaxSum;
  ret = CreateAclTensor(softmaxSumHostData, softmaxSumShape, &softmaxSum.deviceAddr, aclDataType::ACL_FLOAT, &softmaxSum.tensor);
  CHECK_RET(ret == ACL_SUCCESS, return ret);


  // 3. Call the CANN operator library API.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  // Call the first-phase API of aclnnFusedFloydAttention
  ret = aclnnFusedFloydAttentionGetWorkspaceSize(
      q.tensor, key1.tensor, value1.tensor, key2.tensor, value2.tensor, attenMask.tensor, scaleValue, softmaxMax.tensor, softmaxSum.tensor,
      attentionOut.tensor, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedFloydAttentionGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);


  // Allocate device memory based on the workspaceSize computed by the first-phase API
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  std::unique_ptr<void, decltype(&aclrtFree)> workspace(workspaceAddr, aclrtFree);

  // Call the second-phase API of aclnnFusedFloydAttention
  ret = aclnnFusedFloydAttention(workspace.get(), workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedFloydAttention failed. ERROR: %d\n", ret); return ret);

  // 4. (boilerplate) Synchronize and wait for the task execution to complete.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value and copy the result from device memory to host memory.
  PrintOutResultFp16(attentionOutShape, &attentionOut.deviceAddr);
  PrintOutResult(softmaxMaxShape, &softmaxMax.deviceAddr);
  PrintOutResult(softmaxSumShape, &softmaxSum.deviceAddr);

  return 0;
}
```
