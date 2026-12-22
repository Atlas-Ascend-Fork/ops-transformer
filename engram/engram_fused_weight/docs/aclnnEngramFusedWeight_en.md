# aclnnEngramFusedWeight

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:21:25.962Z pushedAt=2026-11-25T07:56:02.010Z nl=2 -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Not supported
<!-- end id7 -->

## Function

- Description: Engram gated weight fusion. Multiply two BF16/FP16 weights element-wise and upcast to FP32: `weight_fused = fp32(weight_hidden) * fp32(weight_embed)`.

- Formula (for each element i after flattening):

  $$
  y_i = \mathrm{float}(x1_i) \times \mathrm{float}(x2_i)
  $$

- Example:

  ```python
  weight_hidden shape: [4, 5120]   # hcMult=4, hiddenSize=5120
  weight_embed shape:  [4, 5120]
  weight_fused shape:  [4, 5120]   # FP32 output, same shape as input
  ```

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnEngramFusedWeightGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator compute flow, then call the "aclnnEngramFusedWeight" API to execute the computation.

```cpp
aclnnStatus aclnnEngramFusedWeightGetWorkspaceSize(
  const aclTensor *weightHidden,
  const aclTensor *weightEmbed,
  aclTensor       *weightFused,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnEngramFusedWeight(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnEngramFusedWeightGetWorkspaceSize

- **Parameters**

  | Parameter | Input/Output | Description | Instructions | Data Type | Data Format | Dimension (Shape) | Non-contiguous Tensor |
  |---|---|---|---|---|---|---|---|
  | weightHidden (const aclTensor*) | Input | The first weight of the Engram gate (`q_weight`). | <li>Supports empty tensor.</li><li>Must be two-dimensional.</li> | BFLOAT16, FLOAT16 | ND | [hcMult, hiddenSize] | √ |
  | weightEmbed (const aclTensor*) | Input | The second weight of the Engram gate (`k_weight`). | <li>The shape and data type must be the same as weightHidden.</li> | BFLOAT16, FLOAT16 | ND | [hcMult, hiddenSize] | √ |
  | weightFused (aclTensor*) | Output | The fused weight. | <li>The shape is the same as the input, and the dtype is FLOAT32.</li> | FLOAT32 | ND | [hcMult, hiddenSize] | × |
  | workspaceSize (uint64_t*) | Output | Returns the workspace size to be applied on the Device side. | - | - | - | - | - |
  | executor (aclOpExecutor**) | Output | Returns the op executor, which contains the operator computation flow. | - | - | - | - | - |

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 979px"><colgroup>
  <col style="width: 272px">
  <col style="width: 103px">
  <col style="width: 604px">
  </colgroup>
  <thead>
    <tr>
      <th>Error Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed weightHidden, weightEmbed, or weightFused is a null pointer.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type of the input or output is not within the supported scope.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>The shape of the input or output is not within the supported scope.</td>
    </tr>
  </tbody>
  </table>

## aclnnEngramFusedWeight

- **Parameters**

  | Parameter | Input/Output | Description |
  |---|---|---|
  | workspace | Input | Device-side allocated workspace memory address. |
  | workspaceSize | Input | The workspace size allocated on the Device side, obtained by the first-phase API aclnnEngramFusedWeightGetWorkspaceSize. |
  | executor | Input | Op executor that contains the operator computation flow. |
  | stream | Input | The execution stream where the dump occurs. |

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation: aclnnEngramFusedWeight defaults to a deterministic implementation.
- Both inputs must be two-dimensional `[hcMult, hiddenSize]`, and their shape and data type must be the same.
- The input dtype supports only BF16 and FP16, and the output is fixed to FP32.
- The total number of elements (hcMult × hiddenSize) must be divisible by 256.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md). For the complete code, see [test_aclnn_engram_fused_weight.cpp](../examples/test_aclnn_engram_fused_weight.cpp).

```cpp
#include <cmath>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_engram_fused_weight.h"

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

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // Boilerplate: initialize resources.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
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

int main()
{
    // 1. (Boilerplate) Initialize device/stream. See the ACL API manual.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct input and output: two BF16 weights [hcMult, hiddenSize] = [4, 5120], output FP32 with the same shape.
    std::vector<int64_t> weightShape = {4, 5120};
    void* weightHiddenDeviceAddr = nullptr;
    void* weightEmbedDeviceAddr = nullptr;
    void* weightFusedDeviceAddr = nullptr;
    aclTensor* weightHidden = nullptr;
    aclTensor* weightEmbed = nullptr;
    aclTensor* weightFused = nullptr;
    int64_t weightElemNum = GetShapeSize(weightShape);
    std::vector<uint16_t> weightHiddenHostData(weightElemNum, 0x3F80); // bf16 1.0
    std::vector<uint16_t> weightEmbedHostData(weightElemNum, 0xBF00);  // bf16 -0.5
    std::vector<float> weightFusedHostData(weightElemNum, 0.0f);
    ret = CreateAclTensor(weightHiddenHostData, weightShape, &weightHiddenDeviceAddr, aclDataType::ACL_BF16,
                          &weightHidden);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret =
        CreateAclTensor(weightEmbedHostData, weightShape, &weightEmbedDeviceAddr, aclDataType::ACL_BF16, &weightEmbed);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret =
        CreateAclTensor(weightFusedHostData, weightShape, &weightFusedDeviceAddr, aclDataType::ACL_FLOAT, &weightFused);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the CANN operator library API: aclnn two-phase API (no attributes).
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // Call the first-phase API of aclnnEngramFusedWeight.
    ret = aclnnEngramFusedWeightGetWorkspaceSize(weightHidden, weightEmbed, weightFused, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnEngramFusedWeightGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // Call the second-phase API of aclnnEngramFusedWeight.
    ret = aclnnEngramFusedWeight(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnEngramFusedWeight failed. ERROR: %d\n", ret); return ret);

    // 4. (Boilerplate) Synchronously wait for the task to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Copy back to host and validate: expect 1.0 * -0.5 = -0.5.
    std::vector<float> result(weightElemNum, 0.0f);
    ret = aclrtMemcpy(result.data(), result.size() * sizeof(float), weightFusedDeviceAddr,
                      weightElemNum * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);
    float maxErr = 0.0f;
    for (int64_t i = 0; i < weightElemNum; i++) {
        maxErr = std::max(maxErr, std::fabs(result[i] - (-0.5f)));
    }
    LOG_PRINT("aclnnEngramFusedWeight done, max error = %f\n", maxErr);

    // 6. Release aclTensor.
    aclDestroyTensor(weightHidden);
    aclDestroyTensor(weightEmbed);
    aclDestroyTensor(weightFused);

    // 7. Release device resources.
    aclrtFree(weightHiddenDeviceAddr);
    aclrtFree(weightEmbedDeviceAddr);
    aclrtFree(weightFusedDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
