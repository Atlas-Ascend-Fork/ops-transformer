# aclnnPartialRotaryMulQuant

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:50:27.236Z pushedAt=2026-11-25T07:56:02.273Z nl=2 -->

## Applicable Products

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR/Ascend 950DT</term>                             |    √     |
| <term>Atlas A3 training products/Atlas A3 inference products</term>     |    x    |
| <term>Atlas A2 training products/Atlas A2 inference products</term> |    x    |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    x    |
| <term>Atlas training products</term>                              |    x     |

## Function

`aclnnPartialRotaryMulQuant` performs partial rotary position encoding (Partial RoPE) on the `[start, end)` interval of the last dimension of input `x`, then multiplies the complete result by the optional scalar `scale` and quantizes it to HiFloat8 output.

The computation uses FLOAT32 intermediate results. The non-rotation prefix `[0, start)` does not participate in RoPE, but still participates in scaling and quantization. The shape of output `yOut` is exactly consistent with `x`, and each element occupies 1 byte. `yScaleOut` is an empty FLOAT32 tensor with shape `[0]`, and no grouped scaling factors are generated.

When `partialSliceOptional` is not passed, it is handled as `[0, 0]`. `start == end` indicates an empty rotation interval. In this case, RoPE is skipped, and the output is the scaling and quantization result of the complete input `Cast_HiFloat8(scale * float32(x))`. cos/sin do not participate in the computation and do not need to satisfy the broadcast relationship or the last dimension length constraint, but a four-dimensional Tensor with the same shape and the same input type must still be provided.

### Formula

Let `D = x.shape[3]`, `partialSliceOptional = [start, end]`, and `L = end - start`. A non-empty rotation interval requires `end = D`. The following formula applies to `L > 0`. The computation first converts `x`, `cos`, and `sin` to FLOAT32, and denotes:

$$
v = x[..., start:end],\quad c = cos,\quad s = sin
$$

`cos` and `sin` are expanded to the shape of `v` according to the broadcast rules below. `concat` denotes concatenation along the last dimension, and `*` denotes element-wise multiplication.

**(1) `rotaryMode = 0`: half.** Divide the rotation interval into two contiguous halves:

$$
a = v[..., :L/2],\quad b = v[..., L/2:]
$$

$$
r = concat(-b, a),\quad z = v * c + r * s
$$

**(2) `rotaryMode = 1`: interleave.** Perform rotation on element pairs formed by adjacent even and odd positions:

$$
r[..., 2j] = -v[..., 2j+1],\quad r[..., 2j+1] = v[..., 2j]
$$

$$
z = v * c + r * s,\quad 0 \le j < L/2
$$

**(3) `rotaryMode = 2`: quarter.** Divide the rotation interval into four contiguous segments `a`, `b`, `c_0`, and `d`, each of length `L/4`, and perform half rotation on the first two segments and the last two segments respectively:

$$
v = concat(a, b, c_0, d)
$$

$$
r = concat(-b, a, -d, c_0),\quad z = v * c + r * s
$$

**(4) `rotaryMode = 3`: deepseek_interleave (interleave-half).** Form two halves from the even and odd positions of the input respectively. `cos` and `sin` are still used as two contiguous halves, and the output is concatenated by two halves:

$$
a = v[..., 0::2],\quad b = v[..., 1::2]
$$

$$
u = concat(a, b),\quad r = concat(-b, a),\quad z = u * c + r * s
$$

Finally, concatenate the non-rotation prefix with the rotation result, then perform row-wise scaling and HiFloat8 conversion:

$$
t = concat(x[..., :start], z)
$$

$$
\alpha = \begin{cases}
1, & scaleOptional = nullptr \\
scaleOptional[0], & \text{ pass in a single-element scaleOptional}
\end{cases}
$$

$$
yOut = Cast_{HiFloat8}(\alpha * t, roundModeOptional)
$$

- `roundModeOptional = "round"`: use `CAST_ROUND` conversion.
- `roundModeOptional = "hybrid"`: use `CAST_HYBRID` hybrid rounding. It contains random rounding behavior, so the results of multiple executions with the same input may differ.
- `yScaleOut` is always an empty FLOAT32 tensor.

## Prototype

The operator uses the [two-phase API](../../../docs/en/context/two_phase_api.md): first call `aclnnPartialRotaryMulQuantGetWorkspaceSize` to query the workspace size and obtain the executor, then call `aclnnPartialRotaryMulQuant` to execute the computation.

The following parameter names are consistent with the generated `aclnnop/aclnn_partial_rotary_mul_quant.h`. `scaleOptional`, `roundModeOptional`, and `partialSliceOptional` correspond to `scale`, `round_mode`, and `partial_slice` in the operator definition respectively.

```cpp
aclnnStatus aclnnPartialRotaryMulQuantGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* cos,
    const aclTensor* sin,
    const aclTensor* scaleOptional,
    int64_t yDtype,
    int64_t quantMode,
    char* roundModeOptional,
    int64_t axis,
    int64_t rotaryMode,
    const aclIntArray* partialSliceOptional,
    const aclTensor* yOut,
    const aclTensor* yScaleOut,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);
```

```cpp
aclnnStatus aclnnPartialRotaryMulQuant(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);
```

## aclnnPartialRotaryMulQuantGetWorkspaceSize

### Parameters

| Parameter | Input/Output | Description and Instruction | Data Type | Data Format | Dimension or Shape | Non-contiguous Tensor |
| --- | --- | --- | --- | --- | --- | --- |
| x | Input | Tensor on which partial RoPE and quantization are to be performed. All dimensions must be greater than 0. | FLOAT16, BFLOAT16, FLOAT32 | ND | 4 dimensions | Supported |
| cos | Input | Cosine coefficients of the rotation interval. The data type must be consistent with `x`, the shape must satisfy the broadcast constraint, and the last dimension length is `L`. | FLOAT16, BFLOAT16, FLOAT32 | ND | 4 dimensions | Supported |
| sin | Input | Sine coefficients of the rotation interval. The data type must be consistent with `x`, and the shape must be exactly consistent with `cos`. | FLOAT16, BFLOAT16, FLOAT32 | ND | 4 dimensions | Supported |
| scaleOptional | Input | Optional single-element scaling tensor. When `nullptr` is passed, the scaling coefficient is 1. Multiplies the complete result that contains the non-rotation prefix. | FLOAT32 | ND | Total number of elements must be 1, `[1]` recommended | Supported |
| yDtype | Input | Output type identifier. On ascend950, only `0` (HiFloat8) is supported. | INT64 | - | - | - |
| quantMode | Input | Reserved parameter. The HiFloat8 path ignores this parameter. `0` is recommended. | INT64 | - | - | - |
| roundModeOptional | Input | Supports `"round"` and `"hybrid"`. When `nullptr` is passed, the default value `"round"` is used. | char* | - | - | - |
| axis | Input | Reserved parameter. The HiFloat8 path ignores this parameter. Rotation and quantization always act on the last dimension. `-1` is recommended. | INT64 | - | - | - |
| rotaryMode | Input | Supports `0` (half), `1` (interleave), `2` (quarter), and `3` (deepseek_interleave). | INT64 | - | - | - |
| partialSliceOptional | Input | Specifies the rotation interval `[start, end)` of the last dimension. When `nullptr` is passed, the default is `[0, 0]`, and only overall scaling and quantization are performed. | aclIntArray, elements of INT64 | - | Length 2 when the pointer is non-null | - |
| yOut | Output | HiFloat8 quantization result. The shape is exactly consistent with `x`. An output description of type `ACL_HIFLOAT8` must be created, and Device memory must be allocated at 1 byte per element. | HIFLOAT8 | ND | 4 dimensions | Not supported |
| yScaleOut | Output | Empty output. A non-empty `aclTensor` description must be provided. Its shape is `[0]`, and no data memory needs to be allocated. | FLOAT32 | ND | 1 dimension, `[0]` | Not applicable |
| workspaceSize | Output | Returns the number of bytes of workspace to be allocated on the Device side. | uint64_t* | - | - | - |
| executor | Output | Returns the operator executor for the second-phase API call. | aclOpExecutor** | - | - | - |

Non-contiguous input Tensors are made contiguous by the API. The data memory of `x`, `cos`, `sin`, the optional `scaleOptional`, and the output should be located on the same Device.

### Return Values

Returns `aclnnStatus`. See [aclnn return code](../../../docs/en/context/aclnn_return_code.md). Common errors are as follows. The specific error is subject to the API return value and the run log.

| Return Value | Error Code | Common Cause |
| --- | --- | --- |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | A required input or output Tensor description or a return parameter pointer is null. `scaleOptional` is allowed to be null. |
| ACLNN_ERR_PARAM_INVALID | 161002 | The input or output data type or the parameter combination does not satisfy the API requirement. |
| ACLNN_ERR_INNER_TILING_ERROR | 561002 | Tiling check failed, for example, the shape, broadcast relationship, rotation mode, slice, rounding mode, or scale does not satisfy the constraint. |

## aclnnPartialRotaryMulQuant

### Parameters

| Parameter | Input/Output | Description |
| --- | --- | --- |
| workspace | Input | Device-side workspace address. Its size is `workspaceSize`. When `workspaceSize` is 0, `nullptr` can be passed. |
| workspaceSize | Input | Number of workspace bytes returned by the first-phase API. |
| executor | Input | Executor returned by the first-phase API. |
| stream | Input | ACL stream used to asynchronously schedule operator execution. Synchronize the stream before reading the output or releasing the related Device memory. |

### Return Values

Returns `aclnnStatus`. See [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

### Dimension and Data Type Constraints

- `x`, `cos`, `sin`, and `yOut` are all 4-dimensional tensors. All dimensions of `x` and `yOut` are greater than 0. When the rotation interval is non-empty, all dimensions of cos/sin must also be greater than 0.
- The data types of `x`, `cos`, and `sin` are exactly consistent. FLOAT16, BFLOAT16, and FLOAT32 are supported. No implicit type promotion is performed.
- `x.shape` is exactly consistent with `yOut.shape`, and `cos.shape` is exactly consistent with `sin.shape`.
- The data type of `yOut` must be HIFLOAT8. The last dimension of the ACLNN description is still `D`, and the storage size is the total number of elements of `x` multiplied by 1 byte.
- The data type of `yScaleOut` must be FLOAT32, and its shape must be `[0]`. Its Tensor description cannot be replaced with `nullptr`.
- When `scaleOptional` is non-null, it must be a single-element FLOAT32 tensor. Per-channel or per-group scale is not supported.

### D Dimension and Slice Constraints

Let `D = x.shape[3]` and `L = end - start`:

- `0 < D <= 1024`.
- If `partialSliceOptional` contains elements, its length must be 2, and its values must satisfy `0 <= start <= end <= D`.
- When `start == end`, RoPE is skipped, and scaling and quantization are performed on the complete `x`. `D` is not required to satisfy the divisibility constraint of the rotation mode.
- A non-empty rotation interval requires `end == D`. When `rotaryMode` is `0`, `1`, or `3`, both `D` and `L` must be divisible by 2. When it is `2`, both must be divisible by 4.
- A non-empty rotation interval requires `cos.shape[3] = sin.shape[3] = L`.

When no slice information is provided, it is handled as `[0, 0]`, consistent with the attribute default value. The ACLNN call should pass `nullptr` or an `aclIntArray` containing two elements. The Python wrapper converts `None` or an empty list to `[0, 0]`. To perform RoPE on the complete last dimension, explicitly pass `[0, D]`.

For example, when `D = 80`, `[0, 80]`, `[16, 80]`, and `[2, 80]` are all valid in half, interleave, and deepseek_interleave modes. In quarter mode, `[0, 80]` and `[16, 80]` are valid, while `[2, 80]` is invalid because the rotation interval length is not divisible by 4. `[0, 64]` is invalid because `end != D`.

### Broadcast and Layout Constraints

The following broadcast constraints apply only to a non-empty rotation interval. To avoid confusion about the axis meanings of BSND, BNSD, and SBND, denote the first three dimensions of `x.shape` uniformly as `(A, B, C)`, that is, `x.shape = (A, B, C, D)`. `cos` and `sin` can use any of the following shapes:

| cos/sin shape | Broadcast Method |
| --- | --- |
| `(A, B, C, L)` | No broadcast |
| `(1, 1, 1, L)` | Broadcast to the first three dimensions |
| `(A, 1, 1, L)` | Broadcast to dimensions 1 and 2 |
| `(A, B, 1, L)` | Broadcast to dimension 2 |
| `(1, B, 1, L)` | Broadcast to dimensions 0 and 2 |
| `(1, 1, C, L)` | Broadcast to dimensions 0 and 1 |
| `(A, 1, C, L)` | Broadcast to dimension 1 |
| `(1, B, C, L)` | Broadcast to dimension 0 |

The dimension indices above start from 0. Equivalently, in the first three dimensions of `cos` and `sin`, each dimension can only be equal to the corresponding dimension of `x` or 1. The last dimension must be equal to `L`, and broadcast on the last dimension is not allowed.

### Attribute Constraints

| Attribute | Value Constraint on ascend950 |
| --- | --- |
| yDtype | Must be `0` (HiFloat8). |
| rotaryMode | Supports `0`, `1`, `2`, and `3`. See Function for the specific formulas. |
| roundModeOptional | Supports `"round"` and `"hybrid"`. Other non-empty strings are not supported. |
| quantMode | The HiFloat8 path ignores this value. `0` is recommended. |
| axis | The HiFloat8 path ignores this value. `-1` is recommended. It is not used to select another rotation axis. |

## Examples

The following uses FLOAT32 input, `x.shape = (1, 2, 2, 80)`, `cos/sin.shape = (1, 1, 1, 64)`, and `partialSliceOptional = [16, 80]` to demonstrate a `D` and slice start that do not require 64 alignment. `cos = 1`, `sin = 0`, and `scale = 0.5`, so the complete result before quantization is `0.5 * x`.

For the compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md). Use the header files and operator API library provided by the installed operator package, and load the CANN and custom operator environment before running.

```cpp
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_partial_rotary_mul_quant.h"

void Check(int32_t status, const char* operation)
{
    if (status != 0) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

struct Resources {
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    aclIntArray* slice = nullptr;
    std::vector<aclTensor*> tensors;
    std::vector<void*> buffers;

    ~Resources()
    {
        if (stream != nullptr) {
            aclrtSynchronizeStream(stream);
        }
        for (auto tensor : tensors) {
            aclDestroyTensor(tensor);
        }
        if (slice != nullptr) {
            aclDestroyIntArray(slice);
        }
        for (auto buffer : buffers) {
            aclrtFree(buffer);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceSet) {
            aclrtResetDevice(0);
        }
        if (initialized) {
            aclFinalize();
        }
    }

    void* Allocate(size_t bytes)
    {
        if (bytes == 0) {
            return nullptr;
        }
        void* buffer = nullptr;
        Check(aclrtMalloc(&buffer, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
        buffers.push_back(buffer);
        return buffer;
    }

    aclTensor* CreateTensor(const std::vector<int64_t>& shape, aclDataType dtype,
                            size_t bytes, const void* host = nullptr)
    {
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size(); i > 1; --i) {
            strides[i - 2] = strides[i - 1] * shape[i - 1];
        }
        void* data = Allocate(bytes);
        if (host != nullptr && bytes != 0) {
            Check(aclrtMemcpy(data, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D");
        }
        auto tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                                      ACL_FORMAT_ND, shape.data(), shape.size(), data);
        if (tensor == nullptr) {
            throw std::runtime_error("aclCreateTensor failed");
        }
        tensors.push_back(tensor);
        return tensor;
    }
};

int main()
{
    try {
        Resources resources;
        Check(aclInit(nullptr), "aclInit");
        resources.initialized = true;
        Check(aclrtSetDevice(0), "aclrtSetDevice");
        resources.deviceSet = true;
        Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream");

        const int64_t d = 80;
        const int64_t start = 16;
        const int64_t length = d - start;
        const size_t elements = 1 * 2 * 2 * d;
        std::vector<float> xHost(elements, 2.0f);
        std::vector<float> cosHost(length, 1.0f);
        std::vector<float> sinHost(length, 0.0f);
        float scaleHost = 0.5f;

        auto x = resources.CreateTensor({1, 2, 2, d}, ACL_FLOAT, elements * sizeof(float), xHost.data());
        auto cos = resources.CreateTensor({1, 1, 1, length}, ACL_FLOAT, length * sizeof(float), cosHost.data());
        auto sin = resources.CreateTensor({1, 1, 1, length}, ACL_FLOAT, length * sizeof(float), sinHost.data());
        auto scale = resources.CreateTensor({1}, ACL_FLOAT, sizeof(float), &scaleHost);
        auto y = resources.CreateTensor({1, 2, 2, d}, ACL_HIFLOAT8, elements);
        void* yDevice = resources.buffers.back();
        // Must create an empty FLOAT32 Tensor description. The data address is allowed to be nullptr.
        auto yScale = resources.CreateTensor({0}, ACL_FLOAT, 0);

        int64_t sliceValues[] = {start, d};
        resources.slice = aclCreateIntArray(sliceValues, 2);
        if (resources.slice == nullptr) {
            throw std::runtime_error("aclCreateIntArray failed");
        }
        char roundMode[] = "round";
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        Check(aclnnPartialRotaryMulQuantGetWorkspaceSize(
                  x, cos, sin, scale, 0, 0, roundMode, -1, 0, resources.slice,
                  y, yScale, &workspaceSize, &executor),
              "aclnnPartialRotaryMulQuantGetWorkspaceSize");

        void* workspace = resources.Allocate(workspaceSize);
        Check(aclnnPartialRotaryMulQuant(workspace, workspaceSize, executor, resources.stream),
              "aclnnPartialRotaryMulQuant");
        Check(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream");

        std::vector<uint8_t> yBytes(elements);
        Check(aclrtMemcpy(yBytes.data(), elements, yDevice, elements, ACL_MEMCPY_DEVICE_TO_HOST),
              "aclrtMemcpy D2H");
        // The output is HiFloat8 encoding. Print it byte by byte. Do not treat uint8_t values as dequantized floating-point numbers.
        for (size_t i = 0; i < 8; ++i) {
            std::printf("y[%zu] HiFloat8 bits = 0x%02x\n", i, static_cast<unsigned int>(yBytes[i]));
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
```
