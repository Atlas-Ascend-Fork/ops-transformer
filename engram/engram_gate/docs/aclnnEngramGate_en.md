# aclnnEngramGate

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-03T09:43:18.405Z -->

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

- Description: Performs the Engram residual gating forward computation. It computes the gate value based on the residual features, Key, and the fused weight, and writes the shared Value into the residual stream.

- Formula: See [EngramGate](../README_en.md#description). `dotOutOptional` stores the unnormalized weighted dot product `raw_dot`.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnEngramGateGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation flow, and then call the "aclnnEngramGate" API to execute the computation.

```cpp
aclnnStatus aclnnEngramGateGetWorkspaceSize(
  const aclTensor *hiddenStates,
  const aclTensor *kv,
  const aclTensor *weightFused,
  double          eps,
  double          clampValue,
  bool            saveForBackward,
  const aclTensor *outputOut,
  const aclTensor *dotOutOptional,
  const aclTensor *gateScoreOutOptional,
  const aclTensor *rstdXOutOptional,
  const aclTensor *rstdKOutOptional,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnEngramGate(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnEngramGateGetWorkspaceSize

- **Parameters**

  <table style="table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 320px">
  <col style="width: 250px">
  <col style="width: 120px">
  <col style="width: 140px">
  <col style="width: 140px">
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
      <td>hiddenStates (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the residual features.</td>
      <td><ul><li>Must not be a null pointer. An empty Tensor is supported.</li><li>T is greater than or equal to 0, H is fixed at 4, and D must be a positive integer multiple of 64.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>(T, H, D)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>kv (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the fused input of Key and shared Value.</td>
      <td><ul><li>Must not be a null pointer. An empty Tensor is supported.</li><li>Each token stores H groups of Key and one group of shared Value in sequence.</li><li>The data type must be consistent with that of hiddenStates.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>(T, (H+1)×D)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weightFused (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the fused weight.</td>
      <td><ul><li>Must not be a null pointer.</li><li>The shape must be (H, D).</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>(H, D)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>eps (double)</td>
      <td>Input</td>
      <td>Indicates the parameter for preventing division by zero in the RMS computation.</td>
      <td><ul><li>Must be passed explicitly as a finite positive number (0 is not accepted).</li><li>The default value of the GE IR and PyTorch APIs is 1e-6.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clampValue (double)</td>
      <td>Input</td>
      <td>Indicates the lower bound of the magnitude before the signed square root.</td>
      <td><ul><li>Must be passed explicitly as a finite positive number.</li><li>The default value of the GE IR and PyTorch APIs is 1e-6.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>saveForBackward (bool)</td>
      <td>Input</td>
      <td>Indicates whether to output the four intermediate results required for the backward computation.</td>
      <td><ul><li>Must be passed explicitly.</li><li>The default value of the GE IR and PyTorch APIs is true.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputOut (const aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the gated residual output.</td>
      <td><ul><li>Must not be a null pointer.</li><li>The shape and data type must be consistent with those of hiddenStates.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>(T, H, D)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dotOutOptional (const aclTensor*)</td>
      <td>Optional output</td>
      <td>Indicates the unnormalized weighted dot product raw_dot.</td>
      <td><ul><li>Must be provided when saveForBackward is true.</li><li>When saveForBackward is false, nullptr or an empty Tensor with the shape (0) can be passed.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>(T, H) or (0)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>gateScoreOutOptional (const aclTensor*)</td>
      <td>Optional output</td>
      <td>Indicates the gate value.</td>
      <td><ul><li>The passing rule is the same as that of dotOutOptional.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>(T, H) or (0)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>rstdXOutOptional (const aclTensor*)</td>
      <td>Optional output</td>
      <td>Indicates the reciprocal of RMS computed from hiddenStates along the D axis.</td>
      <td><ul><li>The passing rule is the same as that of dotOutOptional.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>(T, H) or (0)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>rstdKOutOptional (const aclTensor*)</td>
      <td>Optional output</td>
      <td>Indicates the reciprocal of RMS computed from Key along the D axis.</td>
      <td><ul><li>The passing rule is the same as that of dotOutOptional.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>(T, H) or (0)</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation flow.</td>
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

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>Return value</th>
      <th>Error code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed hiddenStates, kv, weightFused, outputOut, or executor is a null pointer.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type or data format of a mandatory input or output is not within the supported range. The data type of an optional output is validated in the tiling phase; if the validation fails, 561002 is returned.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>The tiling-phase validation fails, including: the shape of the input or output is not within the supported range; an optional output (dotOutOptional, gateScoreOutOptional, rstdXOutOptional, or rstdKOutOptional) is passed in but its data type is not FLOAT32, or these optional outputs are not passed in when saveForBackward is true; eps or clampValue is not a finite positive number.</td>
    </tr>
  </tbody>
  </table>

## aclnnEngramGate

- **Parameters**

  <table style="table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>Parameter</th><th>Input/Output</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>Input</td><td>Address of the workspace memory allocated on the Device.</td></tr>
    <tr><td>workspaceSize</td><td>Input</td><td>Size of the workspace allocated on the Device, obtained by the first-phase API aclnnEngramGateGetWorkspaceSize.</td></tr>
    <tr><td>executor</td><td>Input</td><td>Op executor, which contains the operator computation flow.</td></tr>
    <tr><td>stream</td><td>Input</td><td>Specifies the Stream for executing tasks.</td></tr>
  </tbody></table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- hiddenStates must be a 3-dimensional Tensor, and kv and weightFused must be 2-dimensional Tensors.
- T is greater than or equal to 0, H is fixed at 4, and D must be a positive integer multiple of 64. An empty Tensor is supported when T is 0. An error is returned when H is not 4 or D does not meet the constraint.
- The data types of hiddenStates, kv, and outputOut must be consistent, and only FLOAT16 and BFLOAT16 are supported. The data type of weightFused and the four intermediate result outputs must be FLOAT32.
- The three inputs all support non-contiguous Tensors, and the aclnn framework automatically converts them to contiguous Tensors before execution.
- outputOut and the four optional outputs do not support non-contiguous Tensors. The caller must pass contiguous Tensors.
- The same block of device memory used by both the input and the output is not supported, and in-place update is not supported.
- Deterministic computation: aclnnEngramGate uses a deterministic implementation by default.
- NaN and Inf propagate according to the floating-point computation rules. When an overflow occurs in the input multiplication or reduction, the output is not guaranteed to be a finite value.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md). For the complete code, see [test_aclnn_engram_gate.cpp](../examples/test_aclnn_engram_gate.cpp).

```cpp
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_engram_gate.h"

namespace {
void Check(int32_t status)
{
    if (status != 0) {
        throw std::runtime_error("ACL/ACLNN failure: " + std::to_string(status));
    }
}

struct Resources {
    aclrtStream stream = nullptr;
    std::vector<void*> buffers;
    std::vector<aclTensor*> tensors;

    ~Resources()
    {
        if (stream != nullptr) {
            aclrtSynchronizeStream(stream);
        }
        for (auto tensor : tensors) {
            aclDestroyTensor(tensor);
        }
        for (auto buffer : buffers) {
            aclrtFree(buffer);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        aclrtResetDevice(0);
        aclFinalize();
    }

    void* Allocate(size_t bytes)
    {
        void* ptr = nullptr;
        Check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        buffers.push_back(ptr);
        return ptr;
    }

    aclTensor* Tensor(std::vector<int64_t> shape, aclDataType dtype, void* ptr)
    {
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size() - 1; i > 0; --i) {
            strides[i - 1] = strides[i] * shape[i];
        }
        auto tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                      shape.data(), shape.size(), ptr);
        if (tensor == nullptr) {
            throw std::runtime_error("aclCreateTensor failed");
        }
        tensors.push_back(tensor);
        return tensor;
    }
};
} // namespace

int main()
{
    try {
        constexpr int64_t t = 2;
        constexpr int64_t h = 4;
        constexpr int64_t d = 64;
        Check(aclInit(nullptr));
        Resources resources;
        Check(aclrtSetDevice(0));
        Check(aclrtCreateStream(&resources.stream));

        std::vector<uint16_t> x(t * h * d, 0x3c00);
        std::vector<uint16_t> kv(t * (h + 1) * d, 0x3c00);
        std::vector<float> weight(h * d, 1.0F);
        auto xDevice = resources.Allocate(x.size() * sizeof(uint16_t));
        auto kvDevice = resources.Allocate(kv.size() * sizeof(uint16_t));
        auto weightDevice = resources.Allocate(weight.size() * sizeof(float));
        Check(aclrtMemcpy(xDevice, x.size() * sizeof(uint16_t), x.data(), x.size() * sizeof(uint16_t),
                          ACL_MEMCPY_HOST_TO_DEVICE));
        Check(aclrtMemcpy(kvDevice, kv.size() * sizeof(uint16_t), kv.data(), kv.size() * sizeof(uint16_t),
                          ACL_MEMCPY_HOST_TO_DEVICE));
        Check(aclrtMemcpy(weightDevice, weight.size() * sizeof(float), weight.data(), weight.size() * sizeof(float),
                          ACL_MEMCPY_HOST_TO_DEVICE));

        auto hiddenStates = resources.Tensor({t, h, d}, ACL_FLOAT16, xDevice);
        auto kvTensor = resources.Tensor({t, (h + 1) * d}, ACL_FLOAT16, kvDevice);
        auto weightFused = resources.Tensor({h, d}, ACL_FLOAT, weightDevice);
        auto outputOut = resources.Tensor({t, h, d}, ACL_FLOAT16, resources.Allocate(t * h * d * sizeof(uint16_t)));

        std::vector<aclTensor*> stats;
        std::vector<void*> statBuffers;
        for (int i = 0; i < 4; ++i) {
            statBuffers.push_back(resources.Allocate(t * h * sizeof(float)));
            stats.push_back(resources.Tensor({t, h}, ACL_FLOAT, statBuffers.back()));
        }

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        Check(aclnnEngramGateGetWorkspaceSize(hiddenStates, kvTensor, weightFused, 1e-6, 1e-6, true, outputOut,
                                              stats[0], stats[1], stats[2], stats[3], &workspaceSize, &executor));
        void* workspace = workspaceSize == 0 ? nullptr : resources.Allocate(workspaceSize);
        Check(aclnnEngramGate(workspace, workspaceSize, executor, resources.stream));
        Check(aclrtSynchronizeStream(resources.stream));

        std::vector<float> dot(t * h);
        Check(aclrtMemcpy(dot.data(), dot.size() * sizeof(float), statBuffers[0], dot.size() * sizeof(float),
                          ACL_MEMCPY_DEVICE_TO_HOST));
        for (auto value : dot) {
            if (!std::isfinite(value) || std::fabs(value - static_cast<float>(d)) > 1e-5F) {
                throw std::runtime_error("dot result mismatch");
            }
        }
        std::cout << "EngramGate PASS" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
```
