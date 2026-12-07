# aclnnTextGatedResidualGrad

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:45:40.849Z pushedAt=2026-11-25T07:56:02.222Z nl=2 -->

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

`TextGatedResidualGrad` is the backward operator of `TextGatedResidual`. It computes the gradients of input `x` and weights `wDown`, `wUp`, `wGate`, and `gamma` from the upstream gradients of the mixed output and injection output, together with the tensors saved during forward.

Let $B$ be the batch size, $S$ the sequence length, $C$ the number of channels, $H$ the number of features per channel, $R$ the down projection dimension, and $D=C\times H$. $\odot$ denotes element-wise multiplication, $@$ denotes matrix multiplication, and $\sigma$ denotes the Sigmoid function.

The corresponding forward computation is:

$$
\begin{aligned}
\mathrm{invRms}_{b,s,c} &= \left(\frac{1}{H}\sum_{j=0}^{H-1}x_{b,s,c,j}^{2}+\epsilon\right)^{-1/2} \\
\mathrm{xNorm} &= x\odot\mathrm{invRms}\odot(1+\gamma) \\
\mathrm{downPreAct} &= \mathrm{xNorm}@\mathrm{wDown}^{T} \\
\mathrm{act} &= \mathrm{SiLU}(\mathrm{downPreAct}/C) \\
\mathrm{up} &= \mathrm{act}@\mathrm{wUp}^{T} \\
\mathrm{mixed}_{b,s,j} &= \frac{1}{C}\sum_{c=0}^{C-1}\mathrm{xNorm}_{b,s,c,j}\,\sigma(\mathrm{up}_{b,s,c,j}) \\
\mathrm{inject} &= 2\sigma\!\left((\mathrm{xNorm}@\mathrm{wGate}^{T})/C\right)
\end{aligned}
$$

Here, during normalization and channel summation, the last dimension $D$ is treated as $[C,H]$, while matrix multiplication still uses the last dimension $D$. `invRms` is broadcast over the $H$ features of each channel, and `gamma` is broadcast over the $B$ and $S$ dimensions. $\epsilon$ is the parameter used in forward normalization, and this API receives the corresponding forward result through `invRms`.

Given `gradMixed` and `gradInject`, define

$$
L=\sum_{b,s,j}\mathrm{gradMixed}_{b,s,j}\,\mathrm{mixed}_{b,s,j}
 +\sum_{b,s,c}\mathrm{gradInject}_{b,s,c}\,\mathrm{inject}_{b,s,c}.
$$

The outputs of this operator are:

$$
dx=\frac{\partial L}{\partial x},\quad
dwDown=\frac{\partial L}{\partial wDown},\quad
dwUp=\frac{\partial L}{\partial wUp},\quad
dwGate=\frac{\partial L}{\partial wGate},\quad
dgamma=\frac{\partial L}{\partial\gamma}.
$$

Fix a group of $(b,s,c)$; denote $r=\mathrm{invRms}_{b,s,c}$, $\hat{x}_j=r x_{b,s,c,j}$, and let
$g_j=(1+\gamma_{c,j})\,\frac{\partial L}{\partial \mathrm{xNorm}_{b,s,c,j}}$.
The input gradient is computed as follows.

$$
dx_{b,s,c,j}=r\left(g_j-\hat{x}_j\frac{1}{H}\sum_{k=0}^{H-1}\hat{x}_k g_k\right).
$$

This API receives the forward-saved `invRms`. The complete input gradient incorporates $\frac{\partial r}{\partial x_{b,s,c,j}}=-r^3x_{b,s,c,j}/H$.
The summation is performed only along the $H$ features of the same $(b,s,c)$.

When `wGate` is default, the injection branch and its gradient are not included. When `gamma` is default, the normalization scaling factor is 1 and `dgamma` is not output. `invRms`, `inject`, `downPreAct`, and `up` must come from the same forward computation and correspond to the input and weights passed in this time.

## Prototype

This API uses the [two-phase call](../../../docs/en/context/two_phase_api.md): first call `aclnnTextGatedResidualGradGetWorkspaceSize` to obtain the workspace size and executor, then call `aclnnTextGatedResidualGrad` to perform the computation.

```cpp
aclnnStatus aclnnTextGatedResidualGradGetWorkspaceSize(
    const aclTensor* gradMixed, const aclTensor* x, const aclTensor* wDown, const aclTensor* wUp,
    const aclTensor* invRms, const aclTensor* downPreAct, const aclTensor* up, const aclTensor* gradInject,
    const aclTensor* wGate, const aclTensor* gamma, const aclTensor* inject, int64_t channels, aclTensor* dx,
    aclTensor* dwDown, aclTensor* dwUp, aclTensor* dwGate, aclTensor* dgamma, uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnTextGatedResidualGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                       aclrtStream stream);
```

## aclnnTextGatedResidualGradGetWorkspaceSize

- **Parameters**

| Parameter | Input/Output | Description | Instructions | Data Type | Data Format | Shape | Non-contiguous Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| gradMixed (const aclTensor*) | Input | Upstream gradient of the mixed output `mixed`. | Consistent with the data type of x. | FLOAT16, BFLOAT16 | ND | [B,S,H] | √ |
| x (const aclTensor*) | Input | Forward input. | D=C*H. | FLOAT16, BFLOAT16 | ND | [B,S,D] | √ |
| wDown (const aclTensor*) | Input | Down projection weight. | Consistent with the data type of x. | FLOAT16, BFLOAT16 | ND | [R,D] | √ |
| wUp (const aclTensor*) | Input | Up projection weight. | Consistent with the data type of x. | FLOAT16, BFLOAT16 | ND | [D,R] | √ |
| invRms (const aclTensor*) | Input | Reciprocal of the root mean square of each channel saved during forward. | Corresponds to the forward normalization result, including the effect of the forward epsilon. | FLOAT32 | ND | [B,S,C] | √ |
| downPreAct (const aclTensor*) | Input | Down projection result xNorm@wDownᵀ saved during forward. | Saves the result before division by C and before SiLU; consistent with the data type of x. | FLOAT16, BFLOAT16 | ND | [B,S,R] | √ |
| up (const aclTensor*) | Input | Up projection result act@wUpᵀ saved during forward. | Saves the value before Sigmoid; consistent with the data type of x. | FLOAT16, BFLOAT16 | ND | [B,S,D] | √ |
| gradInject (const aclTensor*) | Optional input | Upstream gradient of the injection output `inject`. | Consistent with the data type of x; provided or defaulted simultaneously with wGate, inject, and dwGate. | FLOAT16, BFLOAT16 | ND | [B,S,C] | √ |
| wGate (const aclTensor*) | Optional input | Injection branch weight. | Consistent with the data type of x; provided or defaulted simultaneously with gradInject, inject, and dwGate. | FLOAT16, BFLOAT16 | ND | [C,D] | √ |
| gamma (const aclTensor*) | Optional input | Normalization scaling weight; the actual scaling factor is 1+gamma. | Pass in the original gamma; provided or defaulted simultaneously with dgamma. | FLOAT32 | ND | [D] | √ |
| inject (const aclTensor*) | Optional input | Injection output 2*sigmoid((xNorm@wGateᵀ)/C) saved during forward. | Consistent with the data type of x; provided or defaulted simultaneously with wGate, gradInject, and dwGate. | FLOAT16, BFLOAT16 | ND | [B,S,C] | √ |
| channels (int64_t) | Input | Number of channels C. | C is a positive integer, C ≤ 20. | INT64 | - | Scalar | - |
| dx (aclTensor*) | Output | Gradient of x. | Shape and data type consistent with x. | Same as x | ND | [B,S,D] | √ |
| dwDown (aclTensor*) | Output | Gradient of wDown. | Shape and data type consistent with wDown. | FLOAT16, BFLOAT16 | ND | [R,D] | √ |
| dwUp (aclTensor*) | Output | Gradient of wUp. | Shape and data type consistent with wUp. | FLOAT16, BFLOAT16 | ND | [D,R] | √ |
| dwGate (aclTensor*) | Optional Outputs | Gradient of wGate. | Shape and data type consistent with wGate; provided or defaulted simultaneously with wGate, gradInject, and inject. | FLOAT16, BFLOAT16 | ND | [C,D] | √ |
| dgamma (aclTensor*) | Optional Outputs | Gradient of gamma. | Shape consistent with gamma; provided or defaulted simultaneously with gamma. | FLOAT32 | ND | [D] | √ |
| workspaceSize (uint64_t*) | Output | Number of bytes of the required workspace. | Cannot be a null pointer; allocate Device memory according to the return value. | - | - | - | - |
| executor (aclOpExecutor**) | Output | Executor of this call. | Cannot be a null pointer; used for the second-phase API. | - | - | - | - |

- **Return Value**

Returns `aclnnStatus`. See [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

| Return Value | Error Code | Description |
| :--- | ---: | :--- |
| ACLNN_SUCCESS | 0 | Parameter validation and execution preparation succeed. |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | A required Tensor, workspaceSize, or executor is a null pointer, or optional parameters are not provided as a group as required. |
| ACLNN_ERR_PARAM_INVALID | 161002 | The data type, dimension, or shape of a Tensor does not conform to the parameter table; channels is not in the range [1,20] or cannot divide D; R is not in the range [1,640]; B or S is negative, or B*S exceeds the INT64 representation range. |
| ACLNN_ERR_INNER_CREATE_EXECUTOR | 561101 | Executor creation fails. |
| ACLNN_ERR_INNER_NULLPTR | 561103 | The requested shape combination does not satisfy the specification constraints, or Tensor creation required for computation fails. |

## aclnnTextGatedResidualGrad

- **Parameters**

| Parameter | Input/Output | Description |
| :--- | :--- | :--- |
| workspace (void*) | Input | Device-side workspace address; nullptr can be passed in when workspaceSize is 0. |
| workspaceSize (uint64_t) | Input | Number of workspace bytes returned by the first-phase API. |
| executor (aclOpExecutor*) | Input | Executor returned by the first-phase API. |
| stream (aclrtStream) | Input | Stream on which the computation is executed. |

- **Return Value**

Returns `aclnnStatus`. See [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

| Return Value | Error Code | Description |
| :--- | ---: | :--- |
| ACLNN_SUCCESS | 0 | The computation task is submitted successfully. |
| ACLNN_ERR_INNER | 561000 | The computation task submission fails. |

The second-phase API submits the computation asynchronously. Before reading the output, call `aclrtSynchronizeStream` to wait for the task to complete and check its return value.

## Constraints

- `C`, `H`, and `R` are positive integers; `H` and `R` must both be integer multiples of 16.

The number of channels must satisfy `C ≤ 20`.

The value range of `H` is determined by the product. Let

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT products</term>:

  $$
  K = 62448-16\left\lceil C/8\right\rceil
  $$

<!-- end id7 -->
<!-- npu="A3,910b" id8 -->
- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:

  $$
  K = 39664-16\left\lceil C/8\right\rceil
  $$

<!-- end id8 -->

`H` and `R` must simultaneously satisfy:

$$
\boxed{
\begin{aligned}
13H &\le K,\\
3H+8R &\le K,\\
7H+6R &\le K.
\end{aligned}
}
$$

Therefore, given `C`, the upper limit of `H` is

$$
H_{\max}=16\left\lfloor\frac{K}{208}\right\rfloor.
$$

`R` must simultaneously satisfy the above relationship and `R ≤ 640`.

Here, $\lceil\cdot\rceil$ denotes ceiling, and $\lfloor\cdot\rfloor$ denotes floor. The above relationship applies to FLOAT16, BFLOAT16, and all valid optional parameter combinations.

For example, `C=4, H=2560, R=320` applies to the above three product categories. Other `C/H/R` combinations must satisfy the above constraints. When calling, still complete parameter validation through the first-phase API `aclnnTextGatedResidualGradGetWorkspaceSize`, and allocate memory according to the returned `workspaceSize`.

- The data types of all FLOAT16/BFLOAT16 inputs and `dx`, `dwDown`, `dwUp`, and `dwGate` must be consistent; each weight gradient has the same data type as its corresponding weight. `invRms`, `gamma`, and `dgamma` are FLOAT32.
- Non-contiguous input Tensors are supported. The shapes of the input/output must conform to the parameter table, and the sizes of dimensions with the same name must be consistent.
- `B=0` or `S=0` is supported: `dx` is empty, all provided non-empty weight gradients and `dgamma` are set to zero, and the remaining parameters must still satisfy the above constraints.
- Output gradients are overwritten. No initialization is required before the call, and they are not accumulated into the original data of the output Tensor.
- Defaults to a deterministic implementation.

The usage of optional parameters is as follows:

| Function | When provided | When default |
| :--- | :--- | :--- |
| Injection branch | `wGate`, `gradInject`, `inject`, and `dwGate` must be provided simultaneously | All four must be passed in as `nullptr` |
| Normalization scaling | `gamma` and `dgamma` must be provided simultaneously | Both must be passed in as `nullptr`, and the scaling factor is 1 |

The two groups of optional parameters are independent of each other. `nullptr` means the function is omitted and cannot be replaced by a placeholder Tensor with shape `[0]`.

## Examples

The following example uses BFLOAT16 with `B=1, S=2, C=4, H=16, R=16`, and computes both the injection branch and gamma gradients.
Input `x`, all weights, and `gamma` are 0, and the forward uses `epsilon=1e-6`, so `invRms=1000`, `downPreAct=0`, `up=0`, and `inject=1`; both upstream gradients are 1.
The expected result is that all elements of `dx` are 125, and all elements of `dwDown`, `dwUp`, `dwGate`, and `dgamma` are 0.

For compilation and running, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md). Set the header file and library search paths of this operator according to the installation method.

```cpp
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_text_gated_residual_grad.h"

namespace {
constexpr int32_t DEVICE_ID = 0;
constexpr int64_t B = 1;
constexpr int64_t S = 2;
constexpr int64_t C = 4;
constexpr int64_t H = 16;
constexpr int64_t R = 16;
constexpr int64_t D = C * H;
constexpr uint16_t BF16_ZERO = 0x0000;
constexpr uint16_t BF16_ONE = 0x3F80;
constexpr uint32_t BF16_SHIFT = 16;
constexpr float SAVED_INV_RMS = 1000.0F;

bool Check(int status, const char* action)
{
    if (status != ACL_SUCCESS) {
        std::printf("%s failed: %d\n", action, status);
        return false;
    }
    return true;
}

struct Resources {
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    std::vector<aclTensor*> tensors;
    std::vector<void*> buffers;

    ~Resources()
    {
        if (stream != nullptr) {
            aclrtSynchronizeStream(stream);
        }
        for (auto* tensor : tensors) {
            aclDestroyTensor(tensor);
        }
        for (auto* buffer : buffers) {
            aclrtFree(buffer);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceSet) {
            aclrtResetDevice(DEVICE_ID);
        }
        if (initialized) {
            aclFinalize();
        }
    }
};

template <typename T>
aclTensor* CreateTensor(Resources& resources, const std::vector<int64_t>& shape, aclDataType dtype, T value,
                        bool isInput, void** outputAddress = nullptr)
{
    int64_t count = 1;
    std::vector<int64_t> strides(shape.size());
    for (size_t axis = shape.size(); axis > 0; --axis) {
        strides[axis - 1] = count;
        count *= shape[axis - 1];
    }
    const size_t bytes = static_cast<size_t>(count) * sizeof(T);
    void* address = nullptr;
    if (!Check(aclrtMalloc(&address, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc")) {
        return nullptr;
    }
    resources.buffers.push_back(address);
    if (isInput) {
        std::vector<T> host(static_cast<size_t>(count), value);
        if (!Check(aclrtMemcpy(address, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy")) {
            return nullptr;
        }
    }
    auto* tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                   shape.size(), address);
    if (tensor == nullptr) {
        std::printf("aclCreateTensor failed\n");
        return nullptr;
    }
    resources.tensors.push_back(tensor);
    if (outputAddress != nullptr) {
        *outputAddress = address;
    }
    return tensor;
}
} // namespace

int main()
{
    Resources resources;
    if (!Check(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    resources.initialized = true;
    if (!Check(aclrtSetDevice(DEVICE_ID), "aclrtSetDevice")) {
        return 1;
    }
    resources.deviceSet = true;
    if (!Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream")) {
        return 1;
    }

    auto* gradMixed = CreateTensor(resources, {B, S, H}, ACL_BF16, BF16_ONE, true);
    auto* gradInject = CreateTensor(resources, {B, S, C}, ACL_BF16, BF16_ONE, true);
    auto* x = CreateTensor(resources, {B, S, D}, ACL_BF16, BF16_ZERO, true);
    auto* wDown = CreateTensor(resources, {R, D}, ACL_BF16, BF16_ZERO, true);
    auto* wUp = CreateTensor(resources, {D, R}, ACL_BF16, BF16_ZERO, true);
    auto* wGate = CreateTensor(resources, {C, D}, ACL_BF16, BF16_ZERO, true);
    auto* gamma = CreateTensor(resources, {D}, ACL_FLOAT, 0.0F, true);
    auto* invRms = CreateTensor(resources, {B, S, C}, ACL_FLOAT, SAVED_INV_RMS, true);
    auto* inject = CreateTensor(resources, {B, S, C}, ACL_BF16, BF16_ONE, true);
    auto* downPreAct = CreateTensor(resources, {B, S, R}, ACL_BF16, BF16_ZERO, true);
    auto* up = CreateTensor(resources, {B, S, D}, ACL_BF16, BF16_ZERO, true);

    void* dxAddress = nullptr;
    auto* dx = CreateTensor(resources, {B, S, D}, ACL_BF16, BF16_ZERO, false, &dxAddress);
    auto* dwDown = CreateTensor(resources, {R, D}, ACL_BF16, BF16_ZERO, false);
    auto* dwUp = CreateTensor(resources, {D, R}, ACL_BF16, BF16_ZERO, false);
    auto* dwGate = CreateTensor(resources, {C, D}, ACL_BF16, BF16_ZERO, false);
    auto* dgamma = CreateTensor(resources, {D}, ACL_FLOAT, 0.0F, false);
    for (auto* tensor : {gradMixed, gradInject, x, wDown, wUp, wGate, gamma, invRms, inject, downPreAct, up, dx, dwDown,
                         dwUp, dwGate, dgamma}) {
        if (tensor == nullptr) {
            return 1;
        }
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto status = aclnnTextGatedResidualGradGetWorkspaceSize(gradMixed, x, wDown, wUp, invRms, downPreAct, up,
                                                             gradInject, wGate, gamma, inject, C, dx, dwDown, dwUp,
                                                             dwGate, dgamma, &workspaceSize, &executor);
    if (!Check(status, "aclnnTextGatedResidualGradGetWorkspaceSize")) {
        return 1;
    }
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        if (!Check(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace")) {
            return 1;
        }
        resources.buffers.push_back(workspace);
    }
    if (!Check(aclnnTextGatedResidualGrad(workspace, workspaceSize, executor, resources.stream),
               "aclnnTextGatedResidualGrad") ||
        !Check(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream")) {
        return 1;
    }

    uint16_t first = 0;
    if (!Check(aclrtMemcpy(&first, sizeof(first), dxAddress, sizeof(first), ACL_MEMCPY_DEVICE_TO_HOST),
               "copy dx to host")) {
        return 1;
    }
    const uint32_t bits = static_cast<uint32_t>(first) << BF16_SHIFT;
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    std::printf("dx[0] = %.1f (expected 125.0)\n", value);
    return 0;
}
```
