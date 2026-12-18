# aclnnPartialRotaryMulQuant

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:50:27.236Z pushedAt=2026-11-25T07:56:02.273Z nl=2 -->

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

`aclnnPartialRotaryMulQuant` performs partial rotary position encoding (Partial RoPE) on the `[start, end)` interval of the last dimension of input `x`, and quantizes the complete result including the non-rotation prefix `[0, start)`.

On the HiFloat8 path (`yDtype = 0`), computation uses FLOAT32 intermediate results, multiplies the complete result by the optional scalar `scaleOptional`, and quantizes it to HiFloat8 output. The non-rotation prefix `[0, start)` does not participate in RoPE, but still participates in scaling and quantization. The shape of output `yOut` is identical to `x`, its data type is HIFLOAT8, and each element occupies 1 byte. `yScaleOut` is an empty FLOAT32 tensor with shape `[0]`, and no grouped scaling factors are generated. When `partialSliceOptional` is not passed, it is handled as `[0, 0]`. `start == end` indicates an empty rotation interval, in which case RoPE is skipped and the output is `Cast_HiFloat8(scale * float32(x))`; `cos` and `sin` do not participate in the computation and do not need to satisfy the broadcast relationship or last-dimension length constraint, but 4D tensors with the same shape and input data type must still be provided.

<!-- npu="950" id8 -->
- <term>Ascend 950PR&950DT products</term>: Supports only the HiFloat8 path (`yDtype = 0`). The HiFloat4 path (`yDtype = 1`) is not supported.
<!-- end id8 -->
<!-- npu="960" id9 -->
- <term>Ascend 960DT products</term>: Supports both the HiFloat8 path (`yDtype = 0`) and the HiFloat4 path (`yDtype = 1`). The HiFloat4 path performs group-wise HiFloat4 quantization along the last dimension with a group size of 64 on the concatenated result, producing packed 4-bit `yOut` (data type HIFLOAT4, logical shape identical to `x`, storage size equal to the total number of elements of `x` divided by 2 bytes) and 5D group scale `yScaleOut` (data type HIFLOAT4_SCALE, shape `[A, B, C, D/64, 1]`, where `(A, B, C, D)` is `x.shape`, with one 32-bit group scale per 64 elements). When `partialSliceOptional` is not passed, it is handled as `[0, D]`. Only non-empty rotation intervals are supported, and `scaleOptional`, `roundModeOptional`, `quantMode`, and `axis` are ignored.
<!-- end id9 -->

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

Finally, concatenate the non-rotation prefix with the rotation result:

$$
t = concat(x[..., :start], z)
$$

**HiFloat8 path (`yDtype = 0`)** performs overall scaling and HiFloat8 conversion:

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
- `yScaleOut` is always an empty FLOAT32 tensor with shape `[0]`.

<!-- npu="960" id10 -->
- <term>Ascend 960DT products</term>: **HiFloat4 path (`yDtype = 1`)** does not multiply by `scaleOptional`; it computes a 32-bit per-group scaling factor (HIFLOAT4_SCALE) for every 64 elements along the last dimension and quantizes to HiFloat4:

  $$
  (yOut, yScaleOut) = Quant_{HiFloat4}(t)
  $$

  where `yOut` is a packed 4-bit HIFLOAT4 tensor (logical shape identical to `x`, storage size equal to half the total number of elements of `x`), and `yScaleOut` is a HIFLOAT4_SCALE tensor with shape `[A, B, C, D/64, 1]`.
<!-- end id10 -->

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
| scaleOptional | Input | Optional single-element scaling tensor. Effective only on the HiFloat8 path: when `nullptr` is passed, the scaling coefficient is 1; multiplies the complete result that contains the non-rotation prefix. Ignored on the HiFloat4 path. | FLOAT32 | ND | Total number of elements must be 1, `[1]` recommended | Supported |
| yDtype | Input | Output type identifier. Supports `0` (HiFloat8) and `1` (HiFloat4). | INT64 | - | - | - |
| quantMode | Input | Reserved parameter. Ignored on all current paths. `0` is recommended. | INT64 | - | - | - |
| roundModeOptional | Input | On the HiFloat8 path, supports `"round"` and `"hybrid"`, and passing `nullptr` is treated as `"round"`. Ignored on the HiFloat4 path. | char* | - | - | - |
| axis | Input | Reserved parameter. Ignored on all current paths. Rotation and quantization always act on the last dimension. `-1` is recommended. | INT64 | - | - | - |
| rotaryMode | Input | Supports `0` (half), `1` (interleave), `2` (quarter), and `3` (deepseek_interleave). | INT64 | - | - | - |
| partialSliceOptional | Input | Specifies the rotation interval `[start, end)` of the last dimension. When `nullptr` is passed, treated as `[0, 0]` on the HiFloat8 path (skipping RoPE and performing overall scaling and quantization only) and as `[0, D]` on the HiFloat4 path. | aclIntArray, elements of INT64 | - | Length 2 when the pointer is non-null | - |
| yOut | Output | Quantization result. The logical shape is identical to `x`. When `yDtype` is `0`, create an `ACL_HIFLOAT8` descriptor and allocate Device memory at 1 byte per element; when `yDtype` is `1`, create an `ACL_HIFLOAT4` descriptor and allocate Device memory at 1 byte per 2 elements. | HIFLOAT8, HIFLOAT4 | ND | 4 dimensions | Not supported |
| yScaleOut | Output | Group scaling factor output. When `yDtype` is `0`, empty output: a non-null `aclTensor` descriptor with shape `[0]` must be provided and no data memory needs to be allocated. When `yDtype` is `1`, group scaling factor tensor with shape `[A, B, C, D/64, 1]` (4 bytes per element). | FLOAT32, HIFLOAT4_SCALE | ND | 1 dimension (`[0]`) or 5 dimensions (`[A, B, C, D/64, 1]`) | Not supported |
| workspaceSize | Output | Returns the number of bytes of workspace to be allocated on the Device side. | uint64_t* | - | - | - |
| executor | Output | Returns the operator executor for the second-phase API call. | aclOpExecutor** | - | - | - |

<!-- npu="950" id11 -->
- <term>Ascend 950PR&950DT products</term>: `yDtype` does not support `1` (HiFloat4) and supports only `0` (HiFloat8). `yOut` does not support HIFLOAT4 and supports only HIFLOAT8. `yScaleOut` does not support HIFLOAT4_SCALE or 5D shape and supports only an empty FLOAT32 tensor with shape `[0]`.
<!-- end id11 -->
<!-- npu="960" id12 -->
- <term>Ascend 960DT products</term>: `yDtype` supports both `0` (HiFloat8) and `1` (HiFloat4). When `yDtype` is `0`, `yOut` is HIFLOAT8 and `yScaleOut` is an empty FLOAT32 tensor with shape `[0]`. When `yDtype` is `1`, `yOut` is HIFLOAT4 and `yScaleOut` is a HIFLOAT4_SCALE tensor with shape `[A, B, C, D/64, 1]`.
<!-- end id12 -->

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
- HiFloat8 path (`yDtype = 0`): The data type of `yOut` must be HIFLOAT8, the last dimension of the ACLNN description is still `D`, and the storage size is the total number of elements of `x` multiplied by 1 byte. The data type of `yScaleOut` must be FLOAT32, its shape must be `[0]`, and its Tensor description cannot be replaced with `nullptr`. When `scaleOptional` is non-null, it must be a single-element FLOAT32 tensor; per-channel or per-group scale is not supported.
<!-- npu="960" id13 -->
- <term>Ascend 960DT products</term>: On the HiFloat4 path (`yDtype = 1`), the data type of `yOut` must be HIFLOAT4, its logical shape is identical to `x`, and the storage size is the total number of elements of `x` divided by 2 bytes; the data type of `yScaleOut` must be HIFLOAT4_SCALE and its shape must be `[A, B, C, D/64, 1]` (where `(A, B, C, D)` is `x.shape`); `scaleOptional` is ignored.
<!-- end id13 -->

### D Dimension and Slice Constraints

Let `D = x.shape[3]` and `L = end - start`:

- `0 < D <= 1024`.
- If `partialSliceOptional` contains elements, its length must be 2, and its values must satisfy `0 <= start <= end <= D`.
- `start == end` applies only to the HiFloat8 path (`yDtype = 0`), where RoPE is skipped, scaling and quantization are performed on the complete `x`, and `D` is not required to satisfy the divisibility constraint of the rotation mode.
- A non-empty rotation interval requires `end == D` and `cos.shape[3] = sin.shape[3] = L`.
- On the HiFloat8 path (`yDtype = 0`), for a non-empty rotation interval, when `rotaryMode` is `0`, `1`, or `3`, both `D` and `L` must be divisible by 2; when it is `2`, both must be divisible by 4.
<!-- npu="960" id14 -->
- <term>Ascend 960DT products</term>: On the HiFloat4 path (`yDtype = 1`), when `partialSliceOptional` is not provided (`nullptr`), it is handled as `[0, D]`; empty rotation intervals are not supported (`0 <= start < end == D` is required); both `D` and `start` must be divisible by 64.
<!-- end id14 -->

On the HiFloat8 path (`yDtype = 0`), when no slice information is provided, it is handled as `[0, 0]`, and the ACLNN call should pass `nullptr` or an `aclIntArray` containing two elements; to perform RoPE on the complete last dimension, explicitly pass `[0, D]`.

For example, on the HiFloat8 path when `D = 80`, `[0, 80]`, `[16, 80]`, and `[2, 80]` are all valid in half, interleave, and deepseek_interleave modes. In quarter mode, `[0, 80]` and `[16, 80]` are valid, while `[2, 80]` is invalid because the rotation interval length is not divisible by 4. `[0, 64]` is invalid because `end != D`.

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

The dimension indices above start from 0. On the HiFloat8 path (`yDtype = 0`), in the first three dimensions of `cos` and `sin`, each dimension can only be equal to the corresponding dimension of `x` or 1; the last dimension must be equal to `L`, and broadcast on the last dimension is not allowed.

<!-- npu="960" id15 -->
- <term>Ascend 960DT products</term>: On the HiFloat4 path (`yDtype = 1`), `cos` and `sin` support only `(A, B, C, L)`, `(1, 1, 1, L)`, `(A, 1, 1, L)`, and `(A, B, 1, L)`. Other broadcast combinations are not supported.
<!-- end id15 -->

### Attribute Constraints

| Attribute | Value Constraint for HiFloat8 Path (`yDtype = 0`) | Value Constraint for HiFloat4 Path (`yDtype = 1`) |
| --- | --- | --- |
| yDtype | `0` (HiFloat8). | `1` (HiFloat4). |
| rotaryMode | Supports `0`, `1`, `2`, and `3`. See Function for the specific formulas. | Supports only `0` (half) and `1` (interleave). |
| roundModeOptional | Supports `"round"` and `"hybrid"`. Other non-empty strings are not supported. | Ignored on the HiFloat4 path. |
| quantMode | Ignored on the HiFloat8 path. `0` is recommended. | Ignored on the HiFloat4 path. `0` is recommended. |
| axis | Ignored on the HiFloat8 path. `-1` is recommended. It is not used to select another rotation axis. | Ignored on the HiFloat4 path. `-1` is recommended. It is not used to select another rotation axis. |

<!-- npu="950" id16 -->
- <term>Ascend 950PR&950DT products</term>: Supports only the HiFloat8 path (`yDtype` must be `0`). The HiFloat4 path is not supported.
<!-- end id16 -->
<!-- npu="960" id17 -->
- <term>Ascend 960DT products</term>: Supports both the HiFloat8 path (`yDtype = 0`) and the HiFloat4 path (`yDtype = 1`).
<!-- end id17 -->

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
