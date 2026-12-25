# aclnnGroupedMatmulActivation

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term> are supported.
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term> are not supported.
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term> are not supported.
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term> are not supported.
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term> are not supported.
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term> are not supported.
<!-- end id6 -->

## Function

This API fuses grouped matrix multiplication (GMM) with Swish-Gated Linear Unit (SwiGLU) activation for the expert forward pass in a mixture-of-experts (MoE) network. The input `x`, the weight tensor in `weight`, and the output `y` all use ND format and share the same data type, either FLOAT16 or BFLOAT16.

Let `M` be the total number of input tokens, `K` the input feature dimension, `N` the number of columns in the matrix multiplication result, and `E` the number of experts. The operator uses `groupList` to partition the rows of $X$ along the M axis. For expert $i$, it multiplies the assigned rows $X_i$ by the expert's weight matrix $W_i$ and accumulates the products in FLOAT32. Here, $m$ indexes rows within the group and $n$ indexes output columns.

$$
C_i[m,n] = \sum_{k=0}^{K-1} X_i[m,k] \times W_i[k,n]
$$

The logical shape of the GMM result is `(M,N)`. With `swigluMode=2`, the first $N/2$ columns of $C_i$ form the activation branch $C_{glu}$ and the remaining $N/2$ columns form the linear branch $C_{gate}$. The operator clips the activation branch from above and applies Swish with scale `gluAlpha`. It clips the linear branch symmetrically and adds `gluBias`. Multiplying the two branches element by element produces $N/2$ output values per token.

$$
\begin{aligned}
u &= \min(C_{glu}, clampLimit), \\
v &= \operatorname{clip}(C_{gate},-clampLimit,clampLimit)+gluBias, \\
y_i &= \operatorname{Cast}_{T}\left(\frac{u}{1+\exp(-gluAlpha\times u)}\times v\right).
\end{aligned}
$$

SwiGLU uses FLOAT32 arithmetic. The operator converts `clampLimit`, `gluAlpha`, and `gluBias` from `double` to FLOAT32 before computing the activation. It casts the final result to the data type $T$ of `x`.

## Prototype

First call `aclnnGroupedMatmulActivationGetWorkspaceSize` to obtain the workspace size and executor required for computation. Then call `aclnnGroupedMatmulActivation` to execute the computation.

```cpp
aclnnStatus aclnnGroupedMatmulActivationGetWorkspaceSize(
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
aclnnStatus aclnnGroupedMatmulActivation(
    void*          workspace,
    uint64_t       workspaceSize,
    aclOpExecutor* executor,
    aclrtStream    stream)
```

## aclnnGroupedMatmulActivationGetWorkspaceSize

- **Parameters**

  | Parameter | Input/Output | Description | Instructions | Data Type | Data Format | Dimension (Shape) | [Non-contiguous Tensor](../../../docs/en/context/non_contiguous_tensor.md) |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | x (const aclTensor*) | Input | Activation matrix $X$. | Pass a non-empty tensor with one row per token. Grouping is along the M axis. | FLOAT16, BFLOAT16 | ND | `(M,K)` | √ |
  | xScale (const aclTensor*) | Input | Reserved activation scale. | Pass `nullptr`. An empty tensor is invalid. | - | - | - | - |
  | groupList (const aclTensor*) | Input | Expert grouping information. | Pass a non-empty tensor in device memory with one entry per expert. `groupListType` determines how to interpret the entries. | INT64 | ND | `(E,)` | √ |
  | weight (const aclTensorList*) | Input | List containing the weight tensor $W$. | Pass exactly one non-empty tensor containing the weights of all `E` experts. Its data type must match `x`. The API infers the transpose state from the strides. See [Constraints](#constraints). | FLOAT16, BFLOAT16 | ND | `(E,K,N)` | √ |
  | weightScale (const aclTensorList*) | Input | Reserved list of weight scales. | Pass `nullptr` or a list of length zero. | - | - | - | - |
  | bias (const aclTensorList*) | Input | Reserved matrix multiplication bias. | Pass `nullptr` or a list of length zero. | - | - | - | - |
  | dequantMode (int64_t) | Input | Dequantization mode. | Set to `2` for API compatibility. This path performs no dequantization. | - | - | - | - |
  | dequantDtype (int64_t) | Input | Data type of the intermediate GMM result. | Set to `0` for FLOAT32. | - | - | - | - |
  | actType (const char*) | Input | Activation type. | Pass the string `"swiglu"`. | - | - | - | - |
  | groupListType (int64_t) | Input | Interpretation of `groupList`. | Use `0` for cumulative end positions or `1` for token counts per group. | - | - | - | - |
  | tuningConfig (const aclIntArray*) | Input | Reserved tuning configuration. | Pass `nullptr` or an array of length zero. | - | - | - | - |
  | swigluMode (int64_t) | Input | SwiGLU computation mode. | Set to `2` to split the GMM result into halves along the N axis and apply clipping before activation. See [Function](#function). | - | - | - | - |
  | clampLimit (double) | Input | Upper bound for the activation branch and symmetric clipping threshold for the linear branch. | Pass a finite positive value no greater than the largest finite FLOAT32 value. It must remain positive after conversion to FLOAT32. | - | - | - | - |
  | gluAlpha (double) | Input | Scale factor for the sigmoid input. | Pass a finite value whose magnitude does not exceed the largest finite FLOAT32 value. | - | - | - | - |
  | gluBias (double) | Input | Scalar bias added to the linear branch after clipping. | Pass a finite value whose magnitude does not exceed the largest finite FLOAT32 value. | - | - | - | - |
  | y (aclTensor*) | Output | SwiGLU result. | Provide a non-empty tensor with the same data type as `x`. | FLOAT16, BFLOAT16 | ND | `(M,N/2)` | × |
  | workspaceSize (uint64_t*) | Output | Returns the size of the workspace to allocate in device memory. | - | - | - | - | - |
  | executor (aclOpExecutor**) | Output | Returns the executor containing the sequence of operations to perform. | - | - | - | - | - |

  <!-- npu="950" id8 -->
  - On <term>Ascend 950PR&950DT products</term>, provide a contiguous tensor for `y`.
  <!-- end id8 -->

- **Return Value**

  The API returns an `aclnnStatus` value. See [aclnn return codes](../../../docs/en/context/aclnn_return_code.md).

  The first phase validates the parameters and creates the executor. The table lists common return codes.

  | Return Code | Value | Description |
  | --- | --- | --- |
  | `ACLNN_SUCCESS` | `0` | The API created the executor and returned the workspace size. |
  | `ACLNN_ERR_PARAM_NULLPTR` | `161001` | At least one of `x`, `groupList`, `weight`, `y`, `workspaceSize`, or `executor` is a null pointer. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | The length of `weight` differs from one, or its only element is a null pointer. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | The data types of `x`, `weight[0]`, and `y` differ, a tensor has an unsupported data type or format, or an input shape is invalid. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | A dimension (`M`, `K`, `N`, or `E`) is out of range, `K` or `N` is not a multiple of 128, or `E × K × N` exceeds the maximum INT64 value. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | `groupList` resides outside device memory. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | A tensor has invalid strides or an invalid offset, or its view extends beyond the declared storage. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | `xScale` is non-null, `weightScale` or `bias` is a non-empty list, or `tuningConfig` is a non-empty array. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | `dequantMode` differs from `2`, `dequantDtype` differs from `0`, `actType` is null or differs from `"swiglu"`, `groupListType` is outside `{0, 1}`, or `swigluMode` differs from `2`. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | `clampLimit`, `gluAlpha`, or `gluBias` is non-finite or exceeds the finite FLOAT32 range, or `clampLimit` is zero or negative after conversion to FLOAT32. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | The device architecture is unsupported. |
  | `ACLNN_ERR_PARAM_INVALID` | `161002` | The output shape of `y` differs from `(M,N/2)`. |
  | `ACLNN_ERR_INNER_CREATE_EXECUTOR` | `561101` | The API failed to create the executor. |
  | `ACLNN_ERR_INNER_NULLPTR` | `561103` | The API failed to obtain an internal object while preparing inputs, creating internal tensors, building the computation, or preparing the output copy. |

## aclnnGroupedMatmulActivation

- **Parameters**

  | Parameter | Input/Output | Description |
  | --- | --- | --- |
  | workspace | Input | Address of the workspace allocated in device memory. You can pass `nullptr` if `workspaceSize` is zero. |
  | workspaceSize | Input | Size of the workspace to allocate in device memory, in bytes, as returned by `aclnnGroupedMatmulActivationGetWorkspaceSize` in the first phase. |
  | executor | Input | Executor returned by the first phase. It contains the operations to execute. |
  | stream | Input | ACL stream on which to run the computation. |

- **Return Value**

  The API returns an `aclnnStatus` value. See [aclnn return codes](../../../docs/en/context/aclnn_return_code.md). It returns `ACLNN_ERR_PARAM_NULLPTR` (`161001`) if `executor` is null or if `workspaceSize` is nonzero and `workspace` is null.

## Constraints

- `aclnnGroupedMatmulActivation` is deterministic by default.
- `M`, `K`, and `N` must each be in the range `[1, 2147483647]`. Both `K` and `N` must be multiples of 128. GMM produces `N` columns and SwiGLU produces `N/2` columns.
- `E` must be in the range `[1, 1024]`. The logical number of weight elements, `E × K × N`, must fit in a signed 64-bit integer.
- Use FLOAT16 for all of `x`, `weight[0]`, and `y`, or BFLOAT16 for all three. The table shows the required formats and logical view shapes.

| Tensor | Data Type (dtype) | Data Format | View Shape Passed by the Caller |
| --- | --- | --- | --- |
| x | FLOAT16, BFLOAT16 | ND | `(M,K)` |
| weight[0] | FLOAT16, BFLOAT16 | ND | `(E,K,N)` |
| groupList | INT64 | ND | `(E,)` |
| y | FLOAT16, BFLOAT16 | ND | `(M,N/2)` |

- The `weight` list contains one three-dimensional tensor. Pass `(E,K,N)` as the view shape to `aclCreateTensor` for both weight layouts. The table gives the strides in elements and the underlying storage shapes for the two common ND layouts.

| Layout | Strides of `weight[0]` | Storage Shape of `weight[0]` |
| --- | --- | --- |
| Non-transposed | `(K*N,N,1)` | `(E,K,N)` |
| Transposed | `(K*N,1,K)` | `(E,N,K)` |

- The API recognizes a transposed weight by its strides `(K*N,1,K)`. No transpose flag is required. For a non-contiguous tensor, the offset and strides must be non-negative, and every element accessed through the view must lie within the declared storage.
- The caller must provide valid group values. Empty groups are allowed. With `groupListType=0`, the entries must be non-negative, non-decreasing cumulative end positions. With `groupListType=1`, the entries must be non-negative token counts.
- Let `S` be the last cumulative end position for type `0` or the sum of the token counts for type `1`. The groups may cover any number of rows satisfying `0 ≤ S ≤ M`. Allocate `M` rows for `y` and read only `y[:S]`. The remaining rows are undefined.

## Examples

For compilation and execution instructions, see [Compiling and running a sample](../../../docs/en/context/compile_and_run_sample.md).

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>

    The example uses the two-phase API twice with non-transposed ND weights. The first call uses BF16 inputs and output, and the second uses FP16 inputs and output.

    With `M=4` and `groupListType=0`, the cumulative end positions `{1, 1, 3}` assign one token to expert 0, none to expert 1, and two to expert 2. The equivalent token counts for `groupListType=1` are `{1, 0, 2}`. The example checks only the first three output rows. After rounding to the output data type, the first row contains `56` and the next two rows contain `7`.

    ```cpp
    #include <acl/acl.h>
    #include <aclnn/acl_meta.h>
    #include <aclnnop/aclnn_grouped_matmul_activation.h>

    #include <algorithm>
    #include <cstdint>
    #include <cstdio>
    #include <cstring>
    #include <numeric>
    #include <vector>

    namespace {
    constexpr int64_t kE = 3;
    constexpr int64_t kM = 4;
    constexpr int64_t kK = 128;
    constexpr int64_t kN = 256;

    struct Tensor {
        void* data = nullptr;
        aclTensor* desc = nullptr;
        aclTensorList* list = nullptr;

        ~Tensor()
        {
            if (list != nullptr) {
                aclDestroyTensorList(list);  // Destroying the list also destroys its tensor descriptors.
            } else if (desc != nullptr) {
                aclDestroyTensor(desc);
            }
            if (data != nullptr) {
                aclrtFree(data);
            }
        }
    };

    // All tensors in this example use contiguous ND storage, so their view and storage shapes match.
    template <typename T>
    bool CreateAclTensor(Tensor& t, const std::vector<int64_t>& shape, aclDataType dtype,
                        const std::vector<T>& values)
    {
        const size_t bytes = values.size() * sizeof(T);
        if (aclrtMalloc(&t.data, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            aclrtMemcpy(t.data, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            return false;
        }
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size() - 1; i > 0; --i) {
            strides[i - 1] = strides[i] * shape[i];
        }
        t.desc = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                shape.data(), shape.size(), t.data);
        return t.desc != nullptr;
    }

    float ToFloat(uint16_t value, aclDataType dtype)
    {
        if (dtype == ACL_FLOAT16) {
            return aclFloat16ToFloat(value);
        }
        // The BF16 bits occupy the upper 16 bits of the FLOAT32 representation.
        const uint32_t bits = static_cast<uint32_t>(value) << 16;
        float result;
        std::memcpy(&result, &bits, sizeof(result));
        return result;
    }

    bool Run(aclrtStream stream, aclDataType dtype)
    {
        // Store the raw BF16 or FP16 bit pattern for 1.0 in a uint16_t.
        const uint16_t one = (dtype == ACL_BF16) ? 0x3f80 : 0x3c00;
        std::vector<uint16_t> xData(kM * kK, one);
        std::vector<uint16_t> weightData(kE * kK * kN, one);
        std::vector<uint16_t> yData(kM * (kN / 2), 0);
        for (int64_t k = 0; k < kK; ++k) {
            auto row = weightData.begin() + (2 * kK + k) * kN;
            std::fill_n(row + kN / 2, kN / 2, 0);  // Zero the linear branch weights for expert 2.
        }

        constexpr int64_t groupListType = 0;
        const std::vector<int64_t> groupData = {1, 1, 3};
        Tensor x, weight, groupList, y;
        if (!CreateAclTensor(x, {kM, kK}, dtype, xData) ||
            !CreateAclTensor(weight, {kE, kK, kN}, dtype, weightData) ||
            !CreateAclTensor(groupList, {kE}, ACL_INT64, groupData) ||
            !CreateAclTensor(y, {kM, kN / 2}, dtype, yData)) {
            return false;
        }
        // One 3D tensor holds the weights of all experts. The list has one element.
        weight.list = aclCreateTensorList(&weight.desc, 1);
        if (weight.list == nullptr) {
            return false;
        }

        constexpr int64_t dequantMode = 2;
        constexpr int64_t dequantDtype = 0;
        constexpr char actType[] = "swiglu";
        constexpr int64_t swigluMode = 2;
        constexpr double clampLimit = 7.0;
        constexpr double gluAlpha = 1.702;
        constexpr double gluBias = 1.0;

        // Phase 1 obtains the workspace size and executor. Omit scales, matrix multiplication bias, and tuning settings.
        const aclTensor* xScale = nullptr;
        const aclTensorList* weightScale = nullptr;
        const aclTensorList* bias = nullptr;
        const aclIntArray* tuningConfig = nullptr;
        aclOpExecutor* executor = nullptr;
        uint64_t workspaceSize = 0;
        aclnnStatus ret = aclnnGroupedMatmulActivationGetWorkspaceSize(
            x.desc, xScale, groupList.desc, weight.list, weightScale, bias, dequantMode, dequantDtype, actType,
            groupListType, tuningConfig, swigluMode, clampLimit, gluAlpha, gluBias, y.desc, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            std::fprintf(stderr, "aclnnGroupedMatmulActivationGetWorkspaceSize failed: %d\n", static_cast<int>(ret));
            return false;
        }
        void* workspace = nullptr;
        if (workspaceSize > 0 && aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            aclDestroyAclOpExecutor(executor);
            return false;
        }

        // Phase 2 submits the computation. ACLNN manages the executor. Synchronize before freeing workspace or reading y.
        ret = aclnnGroupedMatmulActivation(workspace, workspaceSize, executor, stream);
        const auto syncRet = aclrtSynchronizeStream(stream);
        if (workspace != nullptr) {
            aclrtFree(workspace);
        }
        if (ret != ACL_SUCCESS || syncRet != ACL_SUCCESS) {
            std::fprintf(stderr, "execute: %d, synchronize: %d\n", static_cast<int>(ret), static_cast<int>(syncRet));
            return false;
        }

        // Compute the number of valid rows for either encoding and copy only those rows.
        const int64_t validRows = groupListType == 0 ? groupData.back() :
            std::accumulate(groupData.begin(), groupData.end(), int64_t{0});
        const size_t validBytes = validRows * (kN / 2) * sizeof(uint16_t);
        if (aclrtMemcpy(yData.data(), validBytes, y.data, validBytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            return false;
        }
        for (int64_t row = 0; row < validRows; ++row) {
            const float expected = row == 0 ? 56.0f : 7.0f;
            for (int64_t col = 0; col < kN / 2; ++col) {
                const float actual = ToFloat(yData[row * (kN / 2) + col], dtype);
                if (actual != expected) {
                    std::fprintf(stderr, "expected %f, got %f\n", expected, actual);
                    return false;
                }
            }
        }
        return true;
    }
    }  // namespace

    int main()
    {
        constexpr int32_t deviceId = 0;
        if (aclInit(nullptr) != ACL_SUCCESS) {
            return 1;
        }
        if (aclrtSetDevice(deviceId) != ACL_SUCCESS) {
            aclFinalize();
            return 1;
        }
        aclrtStream stream = nullptr;
        bool ok = false;
        if (aclrtCreateStream(&stream) == ACL_SUCCESS) {
            const bool bf16Ok = Run(stream, ACL_BF16);
            const bool fp16Ok = Run(stream, ACL_FLOAT16);
            std::printf("BF16 %s, FP16 %s\n", bf16Ok ? "PASS" : "FAIL", fp16Ok ? "PASS" : "FAIL");
            ok = bf16Ok && fp16Ok;
            aclrtDestroyStream(stream);
        }
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ok ? 0 : 1;
    }
    ```

<!-- end id7 -->
