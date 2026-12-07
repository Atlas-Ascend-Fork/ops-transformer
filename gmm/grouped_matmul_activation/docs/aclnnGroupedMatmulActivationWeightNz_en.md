# aclnnGroupedMatmulActivationWeightNz

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:27:18.752Z pushedAt=2026-11-25T07:56:02.072Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not support
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not support
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not support
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not support
<!-- end id6 -->

## Function

Fuses Grouped Matrix Multiplication (GMM), MX dequantization, and Swish-Gated Linear Unit (SwiGLU) activation for expert forward computation in mixture-of-experts networks. It directly outputs BF16 results without producing an output scale factor.

The formula is as follows. MX grouped matrix multiplication is performed for each expert specified by `groupList`:

$$
C_i[m,n] = \sum_{k=0}^{K-1}
\left(X_i[m,k] \times S^X_i[m,\lfloor k/64\rfloor,\lfloor (k\bmod 64)/32\rfloor]\right)
\left(W_i[k,n] \times S^W_i[\lfloor k/64\rfloor,n,\lfloor (k\bmod 64)/32\rfloor]\right)
$$

Here `S^X` and `S^W` are the decoded values of the E8M0 scale factors, which must participate in the computation before the summation along the K direction. `M` is the total number of input tokens, `K` is the input feature dimension, `N` is the matrix multiplication output dimension, `E` is the number of experts, and `i` is the expert index.

The logical shape of the GMM result `C` is `(M,N)`. `swigluMode=2` indicates the front-and-back-half SwiGLU variant: along the N axis, the front half is used as the activation branch `C_glu`, and the back half as the linear branch `C_gate`. The activation branch is first clipped by the upper limit, then a sigmoid activation with `gluAlpha` is computed. The linear branch is symmetrically clipped and then `gluBias` is added. Finally, the two branches are multiplied:

$$
u = \min(C_{glu}, clampLimit)
$$

$$
v = \operatorname{clip}(C_{gate},-clampLimit,clampLimit)+gluBias
$$

$$
y = \operatorname{Cast}_{BF16}\left(\frac{u}{1+\exp(-gluAlpha\times u)}\times v\right)
$$

## Prototype

First call `aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize` to obtain the workspace size and executor required for computation. Then call `aclnnGroupedMatmulActivationWeightNz` to execute the computation.

```cpp
aclnnStatus aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize(
    const aclTensor*     x,
    const aclTensor*     xScale,
    const aclTensor*     groupList,
    const aclTensorList* weight,
    const aclTensorList* weightScale,
    const aclTensorList* bias,
    int64_t              dequantMode,
    int64_t              dequantDtype,
    const char*          actType,
    int64_t              groupListType,
    const aclIntArray*   tuningConfig,
    int64_t              swigluMode,
    double               clampLimit,
    double               gluAlpha,
    double               gluBias,
    aclTensor*           y,
    uint64_t*            workspaceSize,
    aclOpExecutor**      executor)
```

```cpp
aclnnStatus aclnnGroupedMatmulActivationWeightNz(
    void*          workspace,
    uint64_t       workspaceSize,
    aclOpExecutor* executor,
    aclrtStream    stream)
```

## aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize

- **Parameters**

  | Parameter | Input/Output | Description | Instructions | Data Type | Data Format | Dimension (Shape) | Non-contiguous Tensor |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | x (const aclTensor*) | Input | Activation matrix, corresponding to X in the formula. | Empty tensors are not supported. | FLOAT4_E2M1 | ND | `(M,K)` | √ |
  | xScale (const aclTensor*) | Input | Scale factor of the activation, corresponding to S^X in the formula. | Empty tensor is not supported. Every 64 K elements correspond to 2 scale factors. | FLOAT8_E8M0 | ND | `(M,K/64,2)` | √ |
  | groupList (const aclTensor*) | Input | Expert grouping information. | Empty tensor is not supported. The meaning is specified by groupListType. | INT64 | ND | `(E)` | √ |
  | weight (const aclTensorList*) | Input | Weight list, corresponding to W in the formula. | The length must be 1, containing all E experts. Empty tensor is not supported. The transpose state is identified by stride. See Constraints for the layout. | FLOAT4_E2M1 | FRACTAL_NZ | `(E,K,N)` | √ |
  | weightScale (const aclTensorList*) | Input | Weight scale factor list, corresponding to S^W in the formula. | The length must be 1, containing all E experts. Empty tensor is not supported. The transpose state must be consistent with weight. | FLOAT8_E8M0 | ND | `(E,K/64,N,2)` | √ |
  | bias (const aclTensorList*) | Input | Reserved matrix multiplication bias. | Only nullptr or an empty list is supported. | - | - | - | - |
  | dequantMode (int64_t) | Input | Dequantization mode. | Only 2 is supported, indicating MX dequantization. | - | - | - | - |
  | dequantDtype (int64_t) | Input | Data type of the GMM intermediate result. | Only 0 is supported, indicating FLOAT32. | - | - | - | - |
  | actType (const char*) | Input | Activation type. | Only the string `"swiglu"` is supported. | - | - | - | - |
  | groupListType (int64_t) | Input | Interpretation of the group list. | 0 indicates cumulative end positions, and 1 indicates the number of tokens in each group. | - | - | - | - |
  | tuningConfig (const aclIntArray*) | Input | Reserved tuning configuration. | Only nullptr or an empty array is supported. | - | - | - | - |
  | swigluMode (int64_t) | Input | SwiGLU computation mode. | Only 2 is supported, indicating front-and-back halves, clipping before activation, and applying alpha/bias. See Function for the computation process. | - | - | - | - |
  | clampLimit (double) | Input | Clipping upper limit of the activation and linear branches. | Must be a positive finite number not exceeding the maximum finite value of FLOAT32, and must be greater than 0 after conversion to FLOAT32. | - | - | - | - |
  | gluAlpha (double) | Input | Sigmoid input scaling coefficient. | Must be a finite number whose absolute value does not exceed the maximum finite value of FLOAT32. | - | - | - | - |
  | gluBias (double) | Input | Linear branch bias. | Must be a finite number whose absolute value does not exceed the maximum finite value of FLOAT32. | - | - | - | - |
  | y (aclTensor*) | Output | SwiGLU computation result. | Empty tensors are not supported. | BFLOAT16 | ND | `(M,N/2)` | √ |
  | workspaceSize (uint64_t*) | Output | Workspace size required for computation, in bytes. | Null pointer is not supported. | - | - | - | - |
  | executor (aclOpExecutor**) | Output | Executor that contains the operator computation process. | Null pointer is not supported. Pass it to the second-phase API. | - | - | - | - |

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  | Return Value | Error Code | Description |
  | --- | --- | --- |
  | `ACLNN_ERR_PARAM_NULLPTR` | `161001` | x, xScale, groupList, weight, weightScale, y, workspaceSize, or executor is a null pointer. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | The data type, data format, or shape of the input and output does not meet the requirements, K or N does not satisfy the alignment requirement, or E exceeds the supported range. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | The TensorList length of weight or weightScale is not 1, or it contains a null tensor pointer. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | The transpose states of weight and weightScale are inconsistent, or the storage/stride does not meet the requirements. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | groupList is not in Device memory. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | dequantMode is not 2, dequantDtype is not 0, actType is empty or not `"swiglu"`, groupListType is not 0 or 1, or swigluMode is not 2. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | clampLimit, gluAlpha, or gluBias contains a non-finite value or its absolute value exceeds the maximum finite value of FLOAT32, or clampLimit is not greater than 0 after conversion to FLOAT32. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | bias is a non-empty TensorList, or tuningConfig is a non-empty array. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | The current device architecture is not supported. |

## aclnnGroupedMatmulActivationWeightNz

- **Parameters**

  | Parameter | Input/Output | Description |
  | --- | --- | --- |
  | workspace | Input | Workspace memory address allocated on the Device side. nullptr can be passed when workspaceSize is 0. |
  | workspaceSize | Input | Workspace size obtained from the first-phase API, in bytes. |
  | executor | Input | Executor returned by the first-phase API, which contains the operator computation process. |
  | stream | Input | ACL stream that specifies the task to execute. |

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Determinism: aclnnGroupedMatmulActivationWeightNz defaults to a deterministic implementation.
- M must be greater than 0.
- K and N must be positive numbers and satisfy 128 alignment.
- The data type, data format, and shape of the input and output tensors are as follows. The view shapes passed in for weight and weightScale are the same in transposed and non-transposed layouts. The transpose state is identified by stride.

| Tensor | Data Type (dtype) | Data Format | View Shape Passed by the Caller |
| --- | --- | --- | --- |
| x | FLOAT4_E2M1 | ND | `(M,K)` |
| xScale (x_scale) | FLOAT8_E8M0 | ND | `(M,K/64,2)` |
| weight | FLOAT4_E2M1 | FRACTAL_NZ | `(E,K,N)` |
| weightScale | FLOAT8_E8M0 | ND | `(E,K/64,N,2)` |
| groupList | INT64 | ND | `(E,)` |
| y | BFLOAT16 | ND | `(M,N/2)` |

- The descriptors of common layouts are as follows. The stride is in units of elements of each tensor's data type. Two elements are stored per byte for the weight.

| Layout | weight stride | weight storage shape | weightScale stride |
| --- | --- | --- | --- |
| Non-transposed | `(K*N,N,1)` | `(E,N/64,K/16,16,64)` | `((K/64)*N*2,N*2,2,1)` |
| Transposed | `(K*N,1,K)` | `(E,K/64,N/16,16,64)` | `((K/64)*N*2,2,(K/64)*2,1)` |

- The API identifies the transpose states of weight and weightScale by stride. The two must be consistent. The stride of the transposed weight and the last three dimensions of the weightScale stride must be consistent with the table above.
- The value range of E is `[1,1024]`. When `groupListType=0`, groupList must be non-negative and monotonically non-decreasing, and the last value must not be greater than M. When `groupListType=1`, the number of tokens in each group must be non-negative and the sum must not exceed M. An expert is allowed to have 0 tokens. The caller must ensure that the grouping values are valid.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>:

  The following example demonstrates a two-phase API call with A4W4 WeightNZ input and BF16 output, using non-transposed weights.

  ```cpp
  #include <acl/acl.h>
  #include <aclnnop/aclnn_grouped_matmul_activation_weight_nz.h>

  #include <cstdint>
  #include <iostream>
  #include <random>
  #include <vector>

  namespace {
  constexpr int64_t kE = 1;
  constexpr int64_t kM = 32;
  constexpr int64_t kK = 128;
  constexpr int64_t kN = 128;
  constexpr int64_t kScaleK = (kK + 63) / 64;
  constexpr int64_t kNzN0 = 64;
  constexpr int64_t kNzK0 = 16;

  template <typename T>
  uint64_t Numel(const std::vector<int64_t>& shape)
  {
      uint64_t n = 1;
      for (int64_t dim : shape) {
          n *= static_cast<uint64_t>(dim);
      }
      return n;
  }

  template <typename T>
  bool CreateAclTensor(const std::vector<T>& host, const std::vector<int64_t>& logicalShape,
                       const std::vector<int64_t>& storageShape, aclDataType dtype, aclFormat format,
                       aclTensor** tensor, void** device)
  {
      // The storageShape of FLOAT4 is counted in logical elements. Two elements are stored per byte.
      const uint64_t elements = Numel<T>(storageShape);
      const uint64_t bytes = dtype == ACL_FLOAT4_E2M1 ? (elements + 1) / 2 : elements * sizeof(T);
      if (aclrtMalloc(device, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
          aclrtMemcpy(*device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
          return false;
      }
      std::vector<int64_t> strides(logicalShape.size(), 1);
      for (int64_t i = static_cast<int64_t>(logicalShape.size()) - 2; i >= 0; --i) {
          strides[i] = logicalShape[i + 1] * strides[i + 1];
      }
      *tensor = aclCreateTensor(logicalShape.data(), logicalShape.size(), dtype, strides.data(), 0, format,
                                storageShape.data(), storageShape.size(), *device);
      return *tensor != nullptr;
  }
  }  // namespace

  int main()
  {
      constexpr int32_t deviceId = 0;
      if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(deviceId) != ACL_SUCCESS) {
          return 1;
      }
      aclrtStream stream = nullptr;
      if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
          aclFinalize();
          return 1;
      }

      std::mt19937 rng(0);
      std::uniform_int_distribution<int> byteDist(0, 255);
      std::vector<uint8_t> xData(kM * kK / 2);
      std::vector<uint8_t> weightData(kE * (kN / kNzN0) * (kK / kNzK0) * kNzK0 * kNzN0 / 2);
      for (auto& value : xData) value = static_cast<uint8_t>(byteDist(rng));
      for (auto& value : weightData) value = static_cast<uint8_t>(byteDist(rng));
      std::vector<uint8_t> scaleData(kM * kScaleK * 2, 0x7f);
      std::vector<uint8_t> weightScaleData(kE * kScaleK * kN * 2, 0x7f);
      std::vector<int64_t> groupData = {kM};
      std::vector<uint16_t> yData(kM * (kN / 2), 0);

      aclTensor *x = nullptr, *xScale = nullptr, *groupList = nullptr, *weightTensor = nullptr;
      aclTensor *weightScaleTensor = nullptr, *y = nullptr;
      void *xDev = nullptr, *xScaleDev = nullptr, *groupDev = nullptr, *weightDev = nullptr;
      void *weightScaleDev = nullptr, *yDev = nullptr, *workspace = nullptr;
      aclTensorList *weight = nullptr, *weightScale = nullptr;
      aclOpExecutor* executor = nullptr;
      bool ok = CreateAclTensor(xData, {kM, kK}, {kM, kK}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, &x, &xDev) &&
                CreateAclTensor(scaleData, {kM, kScaleK, 2}, {kM, kScaleK, 2}, ACL_FLOAT8_E8M0,
                                ACL_FORMAT_ND, &xScale, &xScaleDev) &&
                CreateAclTensor(groupData, {kE}, {kE}, ACL_INT64, ACL_FORMAT_ND, &groupList, &groupDev) &&
                CreateAclTensor(weightData, {kE, kK, kN},
                                {kE, kN / kNzN0, kK / kNzK0, kNzK0, kNzN0}, ACL_FLOAT4_E2M1,
                                ACL_FORMAT_FRACTAL_NZ, &weightTensor, &weightDev) &&
                CreateAclTensor(weightScaleData, {kE, kScaleK, kN, 2}, {kE, kScaleK, kN, 2},
                                ACL_FLOAT8_E8M0, ACL_FORMAT_ND, &weightScaleTensor, &weightScaleDev) &&
                CreateAclTensor(yData, {kM, kN / 2}, {kM, kN / 2}, ACL_BF16, ACL_FORMAT_ND, &y, &yDev);
      if (ok) {
          aclTensor* weightItems[] = {weightTensor};
          aclTensor* weightScaleItems[] = {weightScaleTensor};
          weight = aclCreateTensorList(weightItems, 1);
          weightScale = aclCreateTensorList(weightScaleItems, 1);
          ok = weight != nullptr && weightScale != nullptr;
      }

      constexpr int64_t dequantMode = 2;
      constexpr int64_t dequantDtype = 0;
      constexpr char actType[] = "swiglu";
      constexpr int64_t groupListType = 0;
      constexpr int64_t swigluMode = 2;
      // Set the clipping upper limit, activation coefficient, and linear branch bias of SwiGLU.
      constexpr double clampLimit = 7.0;
      constexpr double gluAlpha = 1.702;
      constexpr double gluBias = 1.0;
      uint64_t workspaceSize = 0;
      aclnnStatus ret = ACL_SUCCESS;
      if (ok) {
          ret = aclnnGroupedMatmulActivationWeightNzGetWorkspaceSize(
              x, xScale, groupList, weight, weightScale, nullptr, dequantMode, dequantDtype, actType,
              groupListType, nullptr, swigluMode, clampLimit, gluAlpha, gluBias, y, &workspaceSize, &executor);
          if (ret == ACL_SUCCESS && workspaceSize != 0) {
              if (aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                  ok = false;
              }
          }
          if (ok && ret == ACL_SUCCESS) {
              ret = aclnnGroupedMatmulActivationWeightNz(workspace, workspaceSize, executor, stream);
          }
          if (ok && ret == ACL_SUCCESS && aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
              ok = false;
          }
      }
      std::cout << "aclnnGroupedMatmulActivationWeightNz: " << ret << std::endl;

      // executor is released by the ACLNN runtime after execution.
      if (weight != nullptr) aclDestroyTensorList(weight);
      if (weightScale != nullptr) aclDestroyTensorList(weightScale);
      if (x != nullptr) aclDestroyTensor(x);
      if (xScale != nullptr) aclDestroyTensor(xScale);
      if (groupList != nullptr) aclDestroyTensor(groupList);
      if (y != nullptr) aclDestroyTensor(y);
      if (xDev != nullptr) aclrtFree(xDev);
      if (xScaleDev != nullptr) aclrtFree(xScaleDev);
      if (groupDev != nullptr) aclrtFree(groupDev);
      if (weightDev != nullptr) aclrtFree(weightDev);
      if (weightScaleDev != nullptr) aclrtFree(weightScaleDev);
      if (yDev != nullptr) aclrtFree(yDev);
      if (workspace != nullptr) aclrtFree(workspace);
      aclrtDestroyStream(stream);
      aclrtResetDevice(deviceId);
      aclFinalize();
      return ok && ret == ACL_SUCCESS ? 0 : 1;
  }
  ```
<!-- end id7 -->
