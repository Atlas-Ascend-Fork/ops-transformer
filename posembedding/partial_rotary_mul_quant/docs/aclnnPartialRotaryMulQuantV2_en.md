# aclnnPartialRotaryMulQuantV2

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

- Description: Apply rotary position embedding (RoPE) to the selected suffix of each row, concatenate the unchanged prefix and the rotated suffix, and quantize the entire row.
- Version history: V2 adds `scaleAlg` after `partialSliceOptional`. Calling the [original API](./aclnnPartialRotaryMulQuant_en.md) is equivalent to using `scaleAlg=0`.
- Formula:

  - **Rotation and quantization**

    For a BSND layout, `x` has shape `[B, S, N, D]`, where B is the batch size, S is the sequence length, N is the number of attention heads and D is the feature dimension per head. Let `L = end - start`. For a nonempty slice, rotate the suffix using FLOAT32 arithmetic. Write $C_{\cos}$ and $C_{\sin}$ for the broadcast cosine and sine tensors. The symbols $\odot$ and $\Vert$ denote elementwise multiplication and concatenation, respectively.

    $$
    v=x_{start:end},\qquad z=u\odot C_{\cos}+r\odot C_{\sin},\qquad t=x_{0:start}\Vert z.
    $$

    - In half mode, split $v=a\Vert b$ into equal halves. Use $u=v$ and $r=(-b)\Vert a$.
    - In interleave mode, set $u=v$ and replace each adjacent pair $(a,b)$ with $(-b,a)$ to form $r$.
    - In quarter mode, split $v=a\Vert b\Vert c\Vert d$ into quarters. Use $u=v$ and $r=(-b)\Vert a\Vert(-d)\Vert c$.
    - In deepseek_interleave mode, let $a$ and $b$ contain the even and odd positions of $v$. Use $u=a\Vert b$ and $r=(-b)\Vert a$.

    HiFloat8 computes $y=\operatorname{Cast}_{\mathrm{HiFloat8}}(\alpha t)$ with the selected rounding mode. The scalar $\alpha$ is 1 if `scaleOptional` is null. An empty interval skips rotation and uses $t=x$. HiFloat4 quantizes $t$ directly and stores the scale codes in `yScaleOut`.

  - **HiFloat4 group scaling**

    Convert each group of 64 values to BF16. Let $M_{64}$, $M_{8,h}$ and $M_{4,k}$ be the maximum absolute values of the group, its eight-element subgroups and its four-element subgroups. The operator $Q_F$ converts a value to format $F$. For finite inputs and a valid first-level scale, compute the following values.

    $$
    E_a=Q_{\mathrm{E6M2}}\left(\operatorname{BF16}\left(M_{64}\frac{146}{1024}\right)\right),
    \qquad r_a=\operatorname{BF16}\left(\frac{1}{E_a}\right).
    $$

    <table style="table-layout: fixed; width: 880px">
      <colgroup>
        <col style="width: 160px">
        <col style="width: 280px">
        <col style="width: 220px">
        <col style="width: 220px">
      </colgroup>
      <thead>
        <tr>
          <th>scaleAlg</th>
          <th>Algorithm</th>
          <th>Threshold Tb</th>
          <th>Threshold Tc</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>0</td>
          <td>mse_first</td>
          <td>4</td>
          <td>2</td>
        </tr>
        <tr>
          <td>1</td>
          <td>unbiased</td>
          <td>3.75</td>
          <td>1.875</td>
        </tr>
      </tbody>
    </table>

    The thresholds $T_b$ and $T_c$ apply to groups of eight and four values, respectively. The indicator $\mathbf{1}[P]$ equals 1 when $P$ is true and 0 otherwise. Both comparisons include equality. The second comparison uses the updated reciprocal.

    $$
    \begin{aligned}
    E_{b,h}&=\mathbf{1}\!\left[\operatorname{BF16}(M_{8,h}r_a)\ge T_b\right],\\
    r_{8,h}&=\operatorname{BF16}\left(r_a\,2^{-E_{b,h}}\right),\\
    E_{c,k}&=\mathbf{1}\!\left[\operatorname{BF16}(M_{4,k}r_{8,\lfloor k/2\rfloor})\ge T_c\right],\\
    r_{4,k}&=\operatorname{BF16}\left(r_{8,\lfloor k/2\rfloor}\,2^{-E_{c,k}}\right).
    \end{aligned}
    $$

    $$
    q_i=Q_{\mathrm{E1M2}}^{\mathrm{RNE}}
    \left(\operatorname{BF16}\left(w_i\,r_{4,\lfloor i/4\rfloor}\right)\right),
    \qquad 0\le i<64.
    $$

    RNE means rounding to the nearest representable value, with ties to even. Each group produces 32 bytes of quantized values. Its four scale bytes contain one byte for $E_a$, eight bits for $E_b$ and sixteen bits for $E_c$, with the first subgroup in the least significant bit.

## Function Prototype

Include `aclnnop/aclnn_partial_rotary_mul_quant_v2.h`. With this [two-phase API](../../../docs/en/context/two_phase_api.md), first call `aclnnPartialRotaryMulQuantV2GetWorkspaceSize` to obtain the workspace size and executor. Allocate the requested memory on the device, then call `aclnnPartialRotaryMulQuantV2`. If `workspaceSize` is zero, pass `nullptr` for `workspace`.

```cpp
aclnnStatus aclnnPartialRotaryMulQuantV2GetWorkspaceSize(
  const aclTensor   *x,
  const aclTensor   *cos,
  const aclTensor   *sin,
  const aclTensor   *scaleOptional,
  int64_t            yDtype,
  int64_t            quantMode,
  char              *roundModeOptional,
  int64_t            axis,
  int64_t            rotaryMode,
  const aclIntArray *partialSliceOptional,
  int64_t            scaleAlg,
  const aclTensor   *yOut,
  const aclTensor   *yScaleOut,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnPartialRotaryMulQuantV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnPartialRotaryMulQuantV2GetWorkspaceSize

- **Parameters**

  <table style="table-layout: fixed; width: 1500px">
    <colgroup>
      <col style="width: 180px">
      <col style="width: 120px">
      <col style="width: 300px">
      <col style="width: 350px">
      <col style="width: 250px">
      <col style="width: 100px">
      <col style="width: 100px">
      <col style="width: 100px">
    </colgroup>
    <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
        <th>Usage</th>
        <th>Data Type</th>
        <th>Format</th>
        <th>Dimensions (Shape)</th>
        <th>Noncontiguous Tensor</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>x (const aclTensor*)</td>
        <td>Input</td>
        <td>Input to partial RoPE and quantization.</td>
        <td>Must be nonempty. Each dimension is positive and D is at most 1024.</td>
        <td>FLOAT16, BFLOAT16, FLOAT32</td>
        <td>ND</td>
        <td>[B, S, N, D]</td>
        <td>√</td>
      </tr>
      <tr>
        <td>cos (const aclTensor*)</td>
        <td>Input</td>
        <td>Cosine coefficients for RoPE, denoted by C<sub>cos</sub>.</td>
        <td>Rotation requires a nonempty tensor of last dimension L with broadcastable leading dimensions. A descriptor is required even if rotation is skipped.</td>
        <td>Same as x</td>
        <td>ND</td>
        <td>4-D</td>
        <td>√</td>
      </tr>
      <tr>
        <td>sin (const aclTensor*)</td>
        <td>Input</td>
        <td>Sine coefficients for RoPE, denoted by C<sub>sin</sub>.</td>
        <td>Match the shape of cos. Rotation requires a nonempty tensor. A descriptor is required even if rotation is skipped.</td>
        <td>Same as x</td>
        <td>ND</td>
        <td>4-D</td>
        <td>√</td>
      </tr>
      <tr>
        <td>scaleOptional (const aclTensor*)</td>
        <td>Optional input</td>
        <td>Global multiplier for HiFloat8.</td>
        <td>For HiFloat8, pass nullptr for a multiplier of 1. Empty tensors are invalid. HiFloat4 ignores this input.</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>One element, preferably [1]</td>
        <td>√</td>
      </tr>
      <tr>
        <td>yDtype (int64_t)</td>
        <td>Input</td>
        <td>Output type.</td>
        <td>Use 0 for HiFloat8 or 1 for HiFloat4.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>quantMode (int64_t)</td>
        <td>Input</td>
        <td>Reserved quantization mode.</td>
        <td>Pass 0.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>roundModeOptional (char*)</td>
        <td>Optional input</td>
        <td>HiFloat8 rounding mode.</td>
        <td>HiFloat8 supports "round" and "hybrid". Passing nullptr or an empty string selects "round". HiFloat4 ignores this input.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>axis (int64_t)</td>
        <td>Input</td>
        <td>Reserved axis.</td>
        <td>Pass -1. Both operations use the last dimension.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>rotaryMode (int64_t)</td>
        <td>Input</td>
        <td>Rotation mode.</td>
        <td>Use 0 for half, 1 for interleave, 2 for quarter, or 3 for deepseek_interleave. HiFloat4 accepts only 0 and 1.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>partialSliceOptional (const aclIntArray*)</td>
        <td>Optional input</td>
        <td>Interval [start, end) in the last dimension.</td>
        <td>A nonempty array must contain two INT64 values. For HiFloat8, nullptr or a zero-length array means [0, 0] and skips rotation. HiFloat4 requires an explicit nonempty interval.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>scaleAlg (int64_t)</td>
        <td>Input</td>
        <td>HiFloat4 scaling algorithm.</td>
        <td>For yDtype = 0, only 0 is valid. For yDtype = 1, use 0 for mse_first or 1 for unbiased.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>yOut (const aclTensor*)</td>
        <td>Output</td>
        <td>Quantized values.</td>
        <td>Must be nonempty. Each byte stores one HiFloat8 value or two HiFloat4 values.</td>
        <td>HIFLOAT8, HIFLOAT4</td>
        <td>ND</td>
        <td>[B, S, N, D]</td>
        <td>×</td>
      </tr>
      <tr>
        <td>yScaleOut (const aclTensor*)</td>
        <td>Output</td>
        <td>Encoded scales.</td>
        <td>A descriptor is required. Use an empty FLOAT32 tensor for HiFloat8 or a nonempty HIFLOAT4_SCALE tensor for HiFloat4. Each HiFloat4 group stores four bytes.</td>
        <td>FLOAT32, HIFLOAT4_SCALE</td>
        <td>ND</td>
        <td>[0] or [B, S, N, D/64, 1]</td>
        <td>×</td>
      </tr>
      <tr>
        <td>workspaceSize (uint64_t*)</td>
        <td>Output</td>
        <td>Returns the size in bytes of the workspace to allocate on the device.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor (aclOpExecutor**)</td>
        <td>Output</td>
        <td>Returns the executor that contains the computation steps for the operator.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody>
  </table>

- **Return Value**

  The return type is aclnnStatus. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first call validates the arguments. The following table lists common errors.

  <table style="table-layout: fixed; width: 1000px">
    <colgroup>
      <col style="width: 330px">
      <col style="width: 120px">
      <col style="width: 550px">
    </colgroup>
    <thead>
      <tr>
        <th>Return Code</th>
        <th>Value</th>
        <th>Description</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>A required input, output descriptor, or result pointer is null. This includes yScaleOut.</td>
      </tr>
      <tr>
        <td>ACLNN_ERR_PARAM_INVALID</td>
        <td>161002</td>
        <td>An input or output type or a parameter combination is invalid.</td>
      </tr>
      <tr>
        <td>ACLNN_ERR_INNER_TILING_ERROR</td>
        <td>561002</td>
        <td>Tiling validation failed. Check shapes, broadcasting, alignment, slice, rotation, rounding and scale values. One example is setting scaleAlg to 1 when yDtype is 0.</td>
      </tr>
    </tbody>
  </table>

## aclnnPartialRotaryMulQuantV2

- **Parameters**

  <table style="table-layout: fixed; width: 1000px">
    <colgroup>
      <col style="width: 240px">
      <col style="width: 160px">
      <col style="width: 600px">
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
        <td>Address of the workspace allocated on the device.</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>Input</td>
        <td>Size of the device workspace returned by aclnnPartialRotaryMulQuantV2GetWorkspaceSize.</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>Input</td>
        <td>Operator executor that contains the computation steps.</td>
      </tr>
      <tr>
        <td>stream</td>
        <td>Input</td>
        <td>Stream on which to execute the task.</td>
      </tr>
    </tbody>
  </table>

- **Return Value**

  The return type is aclnnStatus. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md). `ACLNN_SUCCESS` (0) indicates successful submission. Synchronize the stream and check the status before reading results or freeing device memory.

## Constraints

- `aclnnPartialRotaryMulQuantV2` is deterministic by default. HiFloat8 with `"hybrid"` uses stochastic rounding and results may vary. Use `"round"` for deterministic HiFloat8 output. Both HiFloat4 algorithms are deterministic.
- All tensors use ND format on the same device. The inputs may be noncontiguous. Both outputs must be contiguous. Pass valid output addresses for `workspaceSize` and `executor`. The stream must be on the same device as the tensors.
- For a nonempty slice, require `0 ≤ start < end = D`. The last dimension of both coefficient tensors is `L = D - start`. Pass `[0,D]` to rotate the whole row.

<!-- npu="960" id8 -->
- <term>Ascend 960DT products</term>: Both HiFloat8 and HiFloat4 are supported.
  - For `yDtype=0` (HiFloat8), set `scaleAlg=0`. You can use any of the four rotation modes or skip rotation.
  - For `yDtype=1` (HiFloat4), set `scaleAlg` to 0 or 1. Specify a nonempty slice. Both start and D must be multiples of 64. Use half or interleave mode. The valid shapes of `cos` and `sin` are `[B,S,N,L]`, `[1,1,1,L]`, `[B,1,1,L]` and `[B,S,1,L]`.
<!-- end id8 -->
<!-- npu="950" id9 -->
- <term>Ascend 950PR&950DT products</term>: Only `yDtype=0` (HiFloat8) with `scaleAlg=0` is supported. All four rotation modes are available.
<!-- end id9 -->

For nonempty HiFloat8 slices, each leading coefficient dimension must equal the corresponding input dimension or 1. Modes 0, 1 and 3 require even D and L. Mode 2 requires multiples of four. If `0 ≤ start = end ≤ D`, the coefficients are unused and the broadcasting and divisibility checks are skipped. Both descriptors are still required and must have the same four-dimensional shape and the same type as x.

## Example

See [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md). Use an operator package containing the V2 API and the corresponding kernel. See the [example source](../examples/test_aclnn_partial_rotary_mul_quant_v2.cpp).

<!-- npu="960" id10 -->
- <term>Ascend 960DT products</term>: Run without arguments for HiFloat8 with `scaleAlg=0`. For HiFloat4, run with argument `0` and then `1`. The example sets the first value in each group to 7 to obtain a first-level scale of 1. Compare the scale bits at 3.75 and 1.875.
<!-- end id10 -->
<!-- npu="950" id11 -->
- <term>Ascend 950PR&950DT products</term>: Run without arguments for HiFloat8 with `scaleAlg=0`.
<!-- end id11 -->

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_partial_rotary_mul_quant_v2.h"

constexpr int32_t DEVICE_ID = 0;
constexpr int HIF4_ARGC = 2;
constexpr int64_t BATCH_SIZE = 1;
constexpr int64_t SEQ_LENGTH = 2;
constexpr int64_t NUM_HEADS = 2;
constexpr int64_t HIF8_HEAD_DIM = 80;
constexpr int64_t HIF8_SLICE_START = 16;
constexpr int64_t HIF4_HEAD_DIM = 512;
constexpr int64_t HIF4_QUANT_GROUP = 64;
constexpr size_t HIF4_VALUES_PER_BYTE = 2;
constexpr size_t HIF4_EB_GROUP_SIZE = 8;
constexpr size_t EB_TEST_OFFSET = HIF4_EB_GROUP_SIZE;
constexpr size_t EC_TEST_OFFSET = 2 * HIF4_EB_GROUP_SIZE;
constexpr float HIF4_GROUP_MAX = 7.0f;
constexpr float UNBIASED_EB_THRESHOLD = 3.75f;
constexpr float UNBIASED_EC_THRESHOLD = 1.875f;
constexpr size_t Y_PREVIEW_BYTES = 10;

void Check(int32_t status, const char* operation)
{
    if (status != 0) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

struct Resources {
    bool initialized_ = false;
    bool deviceSet_ = false;
    bool streamSynced_ = false;
    aclrtStream stream_ = nullptr;
    aclIntArray* slice_ = nullptr;
    std::vector<aclTensor*> tensors_;
    std::vector<void*> buffers_;

    static bool CheckCleanup(int32_t status, const char* operation) noexcept
    {
        if (status != ACL_SUCCESS) {
            std::fprintf(stderr, "%s failed during cleanup: %d\n", operation, status);
            return false;
        }
        return true;
    }

    ~Resources()
    {
        if (stream_ != nullptr && !streamSynced_) {
            if (!CheckCleanup(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream") &&
                !CheckCleanup(aclrtSynchronizeDevice(), "aclrtSynchronizeDevice")) {
                std::fprintf(stderr, "Cannot confirm task completion. Skipping cleanup until process exit.\n");
                return;
            }
        }
        for (auto tensor : tensors_) {
            CheckCleanup(aclDestroyTensor(tensor), "aclDestroyTensor");
        }
        if (slice_ != nullptr) {
            CheckCleanup(aclDestroyIntArray(slice_), "aclDestroyIntArray");
        }
        for (auto buffer : buffers_) {
            CheckCleanup(aclrtFree(buffer), "aclrtFree");
        }
        if (stream_ != nullptr) {
            CheckCleanup(aclrtDestroyStream(stream_), "aclrtDestroyStream");
        }
        if (deviceSet_) {
            CheckCleanup(aclrtResetDevice(DEVICE_ID), "aclrtResetDevice");
        }
        if (initialized_) {
            CheckCleanup(aclFinalize(), "aclFinalize");
        }
    }

    void* Allocate(size_t bytes)
    {
        if (bytes == 0) {
            return nullptr;
        }
        void* buffer = nullptr;
        Check(aclrtMalloc(&buffer, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
        buffers_.push_back(buffer);
        return buffer;
    }

    aclTensor* CreateTensor(const std::vector<int64_t>& shape, aclDataType dtype, size_t bytes,
                            const void* host = nullptr)
    {
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size(); i > 1; --i) {
            strides[i - 2] = strides[i - 1] * shape[i - 1];
        }
        void* data = Allocate(bytes);
        if (host != nullptr && bytes != 0) {
            Check(aclrtMemcpy(data, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D");
        }
        auto tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                      shape.size(), data);
        if (tensor == nullptr) {
            throw std::runtime_error("aclCreateTensor failed");
        }
        tensors_.push_back(tensor);
        return tensor;
    }
};

int main(int argc, char** argv)
{
    try {
        // Without arguments, run the HiFloat8 example.
        // On Ascend 960, pass 0 (mse_first) or 1 (unbiased) for HiFloat4.
        const bool hif4 = argc == HIF4_ARGC;
        if (argc > HIF4_ARGC || (hif4 && std::string(argv[1]) != "0" && std::string(argv[1]) != "1")) {
            throw std::invalid_argument("Usage: test_aclnn_partial_rotary_mul_quant_v2 [0|1]");
        }
        const int64_t scaleAlg = hif4 ? std::stoi(argv[1]) : 0;
        Resources resources;
        Check(aclInit(nullptr), "aclInit");
        resources.initialized_ = true;
        Check(aclrtSetDevice(DEVICE_ID), "aclrtSetDevice");
        resources.deviceSet_ = true;
        Check(aclrtCreateStream(&resources.stream_), "aclrtCreateStream");

        const int64_t d = hif4 ? HIF4_HEAD_DIM : HIF8_HEAD_DIM;
        const int64_t start = hif4 ? 0 : HIF8_SLICE_START;
        const int64_t length = d - start;
        const std::vector<int64_t> shape{BATCH_SIZE, SEQ_LENGTH, NUM_HEADS, d};
        const size_t elements = BATCH_SIZE * SEQ_LENGTH * NUM_HEADS * d;
        std::vector<float> xHost(elements, 2.0f);
        std::vector<float> cosHost(length, 1.0f);
        std::vector<float> sinHost(length, 0.0f);
        if (hif4) {
            // Pin Ea to 1 and exercise both comparison boundaries in other subgroups.
            for (size_t i = 0; i < elements; i += HIF4_QUANT_GROUP) {
                xHost[i] = HIF4_GROUP_MAX;
                xHost[i + EB_TEST_OFFSET] = UNBIASED_EB_THRESHOLD;
                xHost[i + EC_TEST_OFFSET] = UNBIASED_EC_THRESHOLD;
                // Keep the Ec probe as the maximum of its subgroup.
                for (size_t k = 1; k < HIF4_EB_GROUP_SIZE; ++k) {
                    xHost[i + EC_TEST_OFFSET + k] = 0.0f;
                }
            }
        }
        float scaleHost = 0.5f;

        auto x = resources.CreateTensor(shape, ACL_FLOAT, elements * sizeof(float), xHost.data());
        auto cos = resources.CreateTensor({1, 1, 1, length}, ACL_FLOAT, length * sizeof(float), cosHost.data());
        auto sin = resources.CreateTensor({1, 1, 1, length}, ACL_FLOAT, length * sizeof(float), sinHost.data());
        auto scale = hif4 ? nullptr : resources.CreateTensor({1}, ACL_FLOAT, sizeof(float), &scaleHost);
        // Match the dtype IDs in the PRMQ Torch wrapper on SDKs without named constants.
        constexpr auto hif4Type = static_cast<aclDataType>(42);
        constexpr auto hif4ScaleType = static_cast<aclDataType>(43);
        const size_t yBytes = hif4 ? elements / HIF4_VALUES_PER_BYTE : elements;
        const size_t scaleBytes = hif4 ? elements / HIF4_QUANT_GROUP * sizeof(uint32_t) : 0;
        auto y = resources.CreateTensor(shape, hif4 ? hif4Type : ACL_HIFLOAT8, yBytes);
        void* yDevice = resources.buffers_.back();
        auto yScale = hif4 ? resources.CreateTensor({BATCH_SIZE, SEQ_LENGTH, NUM_HEADS, d / HIF4_QUANT_GROUP, 1},
                                                    hif4ScaleType, scaleBytes) :
                             resources.CreateTensor({0}, ACL_FLOAT, 0);
        void* scaleDevice = hif4 ? resources.buffers_.back() : nullptr;

        int64_t sliceValues[] = {start, d};
        resources.slice_ = aclCreateIntArray(sliceValues, sizeof(sliceValues) / sizeof(sliceValues[0]));
        if (resources.slice_ == nullptr) {
            throw std::runtime_error("aclCreateIntArray failed");
        }
        char roundMode[] = "round";
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        Check(aclnnPartialRotaryMulQuantV2GetWorkspaceSize(x, cos, sin, scale, hif4 ? 1 : 0, 0, roundMode, -1, 0,
                                                           resources.slice_, scaleAlg, y, yScale, &workspaceSize,
                                                           &executor),
              "aclnnPartialRotaryMulQuantV2GetWorkspaceSize");

        void* workspace = resources.Allocate(workspaceSize);
        Check(aclnnPartialRotaryMulQuantV2(workspace, workspaceSize, executor, resources.stream_),
              "aclnnPartialRotaryMulQuantV2");
        Check(aclrtSynchronizeStream(resources.stream_), "aclrtSynchronizeStream");
        resources.streamSynced_ = true;

        std::vector<uint8_t> output(yBytes);
        Check(aclrtMemcpy(output.data(), yBytes, yDevice, yBytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy y");
        for (size_t i = 0; i < std::min(Y_PREVIEW_BYTES, output.size()); ++i) {
            std::printf("y byte %zu = 0x%02x\n", i, static_cast<unsigned int>(output[i]));
        }
        if (hif4) {
            std::vector<uint8_t> scales(scaleBytes);
            Check(aclrtMemcpy(scales.data(), scaleBytes, scaleDevice, scaleBytes, ACL_MEMCPY_DEVICE_TO_HOST),
                  "copy yScale");
            std::printf("scaleAlg=%d, first scale bytes:", static_cast<int>(scaleAlg));
            for (size_t i = 0; i < sizeof(uint32_t); ++i) {
                std::printf(" %02x", static_cast<unsigned int>(scales[i]));
            }
            std::printf("\n");
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
```
