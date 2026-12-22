# aclnnIndexerQuantCacheV2

## Applicable Products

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

- Description: Performs in-place compressed updates on the KV Cache in the Epilog phase of the Indexer attention mechanism. Compresses `float16`/`bfloat16` activations into FP8 (E4M3/E5M2), HiFloat8 (floating-point codes stored in UINT8), MX-FP4, or HiFloat4 format through per-block dynamic quantization, and scatters the quantization results and the corresponding `cacheScale` values to the cache based on `slotMapping`. Tokens with a value of -1 are skipped. Supports five quantization modes (MX-FP8, Normal, HiFloat8, MX-FP4, and HiFloat4) and allows selecting the scale computation algorithm via `scaleAlg`.

- Version Evolution: Compatible with [aclnnIndexerQuantCache](aclnnIndexerQuantCache_en.md), and adds the `scaleAlg` parameter to support FP32 amax and scale computation for MX-FP4 (`quantMode=3`) E2M1. It also supports unbiased HiFloat4 quantization on Ascend 960DT.

- Formula:

  Calculates the amax of each group along the last dimension (d axis) of `x` based on the quantization granularity and quantizes each group into the target dtype. Let $x_g$ denote group g (one group per 32 elements in MX-FP8/MX-FP4 mode; 64 elements in HiFloat4 mode, the entire row as one group in Normal/HiFloat8 mode):

  - Use case 1 (`scaleAlg=0`): Same formula as [aclnnIndexerQuantCache](aclnnIndexerQuantCache_en.md), supporting `quantMode=0/1/2/3/4`:

    $$
    scale_g = \frac{\max(|x_g|)}{Q\_MAX}, \quad q_i = \mathrm{round}\left(\frac{x_i}{scale_g}\right)
    $$

    where $Q\_MAX$ is the maximum representable value of the target quantization format (448 for `FLOAT8_E4M3FN`, 57344 for `FLOAT8_E5M2`, 32768 for HiFloat8, 6 for `FLOAT4_E2M1`, and 1.75 for `FLOAT4_E1M2`).

    - `quantMode=0` (MX-FP8): `scale` is stored as `float8_e8m0`, always rounded up to a power of 2 independently of `roundScale`.
    - `quantMode=1` (Normal): dynamic per-row quantization; `scale` is stored as `float32`. When `roundScale=true`, positive `scale` is rounded up to $2^{\lceil\log_2(scale)\rceil}$ for quantization and writeback.
    - `quantMode=2` (HiFloat8): outputs HiFloat8 after $x \times xScale$ without updating `cacheScaleRef`.
    - `quantMode=3` (MX-FP4): quantizes every 32 elements to FP4 (2 FP4 values packed per byte), and stores `scale` as `float8_e8m0`.
    - `quantMode=4` (HiFloat4) uses mse_first. The Eb and Ec thresholds are 4 and 2.

  - Use case 2 (`scaleAlg=1`): For `quantMode=3` and `FLOAT4_E2M1`, the operator computes amax, scale and quantized values in FP32 for each finite group of 32 elements $x_g$.

    $$
    amax_g = \max\left(\max(|x_g|),\ 6 \times 2^{-126}\right), \quad t_g = \mathrm{FP32}\left(amax_g \times \mathrm{FP32}\left(\frac{1}{6}\right)\right)
    $$

    $$
    scale_g = 2^{\lceil\log_2(t_g)\rceil}, \quad q_i = \mathrm{E2M1\_RNE}\left(\mathrm{clamp}\left(\frac{x_i}{scale_g},\ -6,\ 6\right)\right)
    $$

    The scale is stored in `float8_e8m0` (all-zero groups produce scale code 1), and two FP4 values are packed per byte. If a group contains Inf or NaN, its scale is written as E8M0 NaN code `0xFF` and its FP4 values are written as positive zeros without affecting other groups. `roundScale` and `xScale` have no effect in this mode.

    For `quantMode=4`, unbiased HiFloat4 quantization uses thresholds of 3.75 for Eb and 1.875 for Ec. Each group of 64 values shares one E6M2 scale Ea. An eight-value subgroup sets its Eb bit when its maximum absolute value scaled by 1/Ea reaches 3.75. Each four-value subgroup applies an additional factor of 1/2 when Eb is set, then sets Ec if the scaled maximum reaches 1.875. The four scale bytes encode Ea, eight Eb bits and sixteen Ec bits. `roundScale` and `xScale` have no effect.

- Example:

  ```text
  # cache/cache_scale are both 4D [blockNum, blockSize, 1, headDim]; num_slots = blockNum * blockSize = 32
  cache shape:        [4, 8, 1, 32]   # FLOAT4_E2M1, headDim=32 >= d(32)
  cache_scale shape:  [4, 8, 1, 1]    # FLOAT8_E8M0, mode3 scaleCol=1
  x shape:            [2, 32]         # FLOAT16
  slot_mapping shape: [2]             # INT32, e.g., [1, -1]
  quantMode = 3
  roundScale = true
  xScale = 1.0
  scaleAlg = 1
  cache out shape:        [4, 8, 1, 32]   (in-place update)
  cache_scale out shape:  [4, 8, 1, 1]    (in-place update)
  ```

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnIndexerQuantCacheV2GetWorkspaceSize" API to obtain the workspace size required for the computation and the executor that contains the operator computation process, and then call the "aclnnIndexerQuantCacheV2" API to perform the computation.

```cpp
aclnnStatus aclnnIndexerQuantCacheV2GetWorkspaceSize(
  aclTensor       *cacheRef,
  aclTensor       *cacheScaleRef,
  const aclTensor *x,
  const aclTensor *slotMapping,
  int64_t          quantMode,
  bool             roundScale,
  float            xScale,
  int64_t          scaleAlg,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnIndexerQuantCacheV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnIndexerQuantCacheV2GetWorkspaceSize

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 220px">
  <col style="width: 110px">
  <col style="width: 300px">
  <col style="width: 300px">
  <col style="width: 240px">
  <col style="width: 100px">
  <col style="width: 160px">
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
      <th>Dimension (shape)</th>
      <th>Non-Contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>cacheRef (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Paged KV Cache of the current layer, updated in place, corresponding to the quantization target in the formula. In MX-FP4 and HiFloat4 modes, two FP4 values are packed per byte.</td>
      <td><ul><li>Empty tensors are not supported.</li><li>Serves as both input and output (in-place operation).</li><li>The data type must match quantMode and scaleAlg.</li><li>Only 4D shape [blockNum, blockSize, 1, headDim] is supported, with dim2 fixed to 1; non-contiguity is supported only along blockNum (paging).</li></ul></td>
      <td>FLOAT8_E4M3FN, FLOAT8_E5M2, UINT8, FLOAT4_E2M1, FLOAT4_E1M2, HIFLOAT4</td>
      <td>ND</td>
      <td>[blockNum, blockSize, 1, headDim] (num_slots = blockNum × blockSize)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>cacheScaleRef (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Per-block quantization scale factor, updated in place, corresponding to scale in the formula.</td>
      <td><ul><li>Empty tensors are not supported.</li><li>Serves as both input and output (in-place operation); unchanged in HiFloat8 mode.</li><li>The data type must match quantMode.</li><li>Only 4D shape [blockNum, blockSize, 1, scaleHeadDim] is supported, with dim2 fixed to 1 and scaleHeadDim ≥ scaleCol; non-contiguity is supported only along blockNum (paging).</li></ul></td>
      <td>FLOAT, FLOAT8_E8M0, HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>[blockNum, blockSize, 1, scaleHeadDim] (scaleHeadDim ≥ scaleCol)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x (const aclTensor*)</td>
      <td>Input</td>
      <td>Activation input to be quantized, corresponding to x in the formula.</td>
      <td><ul><li>Empty tensors are not supported.</li><li>The last dimension d must be divisible by 32 and d ≤ 8192. HiFloat4 requires a multiple of 64.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>[..., d] (product of leading dimensions is bs)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>slotMapping (const aclTensor*)</td>
      <td>Input</td>
      <td>Token-to-cache-slot index mapping; -1 skips the corresponding token.</td>
      <td><ul><li>Empty tensors are not supported.</li><li>Rank must equal rank(x) - 1.</li><li>Element values must be in [-1, num_slots - 1].</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td>Same as x without the last dimension</td>
      <td>√</td>
    </tr>
    <tr>
      <td>quantMode (int64_t)</td>
      <td>Input</td>
      <td>Quantization mode.</td>
      <td>Supported values are 0 (MX-FP8), 1 (Normal), 2 (HiFloat8), 3 (MX-FP4) and 4 (HiFloat4). With scaleAlg=1, use 3 (E2M1) or 4.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundScale (bool)</td>
      <td>Input</td>
      <td>Whether to round the scale up to a power of 2 in Normal mode.</td>
      <td>Takes effect only when scaleAlg=0 and quantMode=1. Recommended value: true.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>xScale (float)</td>
      <td>Input</td>
      <td>Global scale multiplier in HiFloat8 mode.</td>
      <td>Takes effect only when scaleAlg=0 and quantMode=2. Recommended value: 1.0.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg (int64_t)</td>
      <td>Input</td>
      <td>Scale computation algorithm selector.</td>
      <td>0 preserves the original algorithm. 1 selects FP32 scale computation for MX-FP4 E2M1 or unbiased quantization for HiFloat4.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size required on the device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the operator executor containing the computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Returns**

  aclnnStatus: Return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs parameter validation and reports errors in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>Any of cacheRef, cacheScaleRef, x, slotMapping, workspaceSize, or executor is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>scaleAlg is outside {0, 1}, or scaleAlg=1 is used with a format other than MX-FP4 E2M1 or HiFloat4.</td>
    </tr>
    <tr>
      <td>Any of cacheRef, cacheScaleRef, x, or slotMapping is an empty tensor.</td>
    </tr>
    <tr>
      <td>When scaleAlg=1, cacheRef or cacheScaleRef is not 4D, or their blockNum or blockSize values do not match.</td>
    </tr>
    <tr>
      <td>The layout of cacheRef or cacheScaleRef violates constraints (must be contiguous or non-contiguous only along blockNum).</td>
    </tr>
  </tbody></table>

## aclnnIndexerQuantCacheV2

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>Parameter</th><th>Input/Output</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>Input</td><td>Device memory address allocated for the workspace.</td></tr>
    <tr><td>workspaceSize</td><td>Input</td><td>Workspace size allocated on the device, obtained from the first-phase API aclnnIndexerQuantCacheV2GetWorkspaceSize.</td></tr>
    <tr><td>executor</td><td>Input</td><td>Operator executor containing the computation process.</td></tr>
    <tr><td>stream</td><td>Input</td><td>Stream for executing the task.</td></tr>
  </tbody>
  </table>

- **Returns**

  aclnnStatus: Return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation: aclnnIndexerQuantCacheV2 defaults to a deterministic implementation.
- Batch consistency: aclnnIndexerQuantCacheV2 defaults to a batch-consistent implementation.
- Data type combinations must match `quantMode` and `scaleAlg`:
  - `scaleAlg=0`: for `quantMode=0` (MX-FP8), `cacheRef` is `FLOAT8_E4M3FN`/`FLOAT8_E5M2` and `cacheScaleRef` is `FLOAT8_E8M0`; for `quantMode=1/2` (Normal/HiFloat8), `cacheRef` is `FLOAT8_E4M3FN`/`FLOAT8_E5M2`/`UINT8` and `cacheScaleRef` is `FLOAT`; for `quantMode=3` (MX-FP4), `cacheRef` is `FLOAT4_E2M1`/`FLOAT4_E1M2` and `cacheScaleRef` is `FLOAT8_E8M0`.
  - For `quantMode=3` and `scaleAlg=1`, use `FLOAT4_E2M1` for `cacheRef` and `FLOAT8_E8M0` for `cacheScaleRef`.
  - For `quantMode=4` on Ascend 960DT, both algorithms require `HIFLOAT4` for `cacheRef` and `HIFLOAT4_SCALE` for `cacheScaleRef`.
- Both `cacheRef` and `cacheScaleRef` support only 4D shapes `[blockNum, blockSize, 1, headDim]` with dim2 fixed to 1, contiguous within each block, and non-contiguous only along `blockNum` (paging). When `scaleAlg=1` or `quantMode=4`, `cacheRef` and `cacheScaleRef` must have equal `blockNum` and equal `blockSize`.
- `headDim` length constraints:
  - `cacheRef.headDim` must be at least `d` (counted in logical FP4 elements in MX-FP4 and HiFloat4 modes, and must be even).
  - `cacheScaleRef.scaleHeadDim` must be at least `scaleCol` (`scaleCol = d / 32` for `quantMode=0/3`; `scaleCol = d / 64` for `quantMode=4`, `scaleCol = 1` for `quantMode=1/2`).
- The last dimension `d` of `x` must be divisible by 32 and `d <= 8192`. For HiFloat4, `d` must be divisible by 64.
- The rank of `slotMapping` must equal `rank(x) - 1`. Tokens with value -1 are skipped; valid elements must be in `[0, blockNum × blockSize - 1]` and must be unique (duplicate slots yield undefined results).

## Sample Code

The following sample code is for reference only. For details about compilation and execution, see [Compiling and Running Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <cstdint>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_indexer_quant_cache_v2.h"

namespace {
bool Check(aclError status, const char* operation)
{
    if (status == ACL_SUCCESS) {
        return true;
    }
    std::cerr << operation << " failed: " << status << std::endl;
    return false;
}

struct Resources {
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    void* workspace = nullptr;
    std::vector<void*> buffers;
    std::vector<aclTensor*> tensors;

    ~Resources()
    {
        if (stream != nullptr) {
            Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream (cleanup)");
        }
        for (auto tensor : tensors) {
            aclDestroyTensor(tensor);
        }
        for (auto buffer : buffers) {
            Check(aclrtFree(buffer), "aclrtFree");
        }
        if (workspace != nullptr) {
            Check(aclrtFree(workspace), "aclrtFree workspace");
        }
        if (stream != nullptr) {
            Check(aclrtDestroyStream(stream), "aclrtDestroyStream");
        }
        if (deviceSet) {
            Check(aclrtResetDevice(0), "aclrtResetDevice");
        }
        if (initialized) {
            Check(aclFinalize(), "aclFinalize");
        }
    }

    aclTensor* CreateTensor(const std::vector<int64_t>& shape, aclDataType dtype, const void* data, size_t bytes)
    {
        void* deviceData = nullptr;
        // Allocate device memory and copy host input data.
        if (!Check(aclrtMalloc(&deviceData, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc tensor")) {
            return nullptr;
        }
        buffers.push_back(deviceData);
        if (!Check(aclrtMemcpy(deviceData, bytes, data, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D")) {
            return nullptr;
        }
        // Compute contiguous tensor strides.
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size() - 1; i > 0; --i) {
            strides[i - 1] = strides[i] * shape[i];
        }
        // Create aclTensor.
        auto tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                      shape.size(), deviceData);
        if (tensor == nullptr) {
            std::cerr << "aclCreateTensor failed" << std::endl;
            return nullptr;
        }
        tensors.push_back(tensor);
        return tensor;
    }
};
} // namespace

int main()
{
    // 1. Initialize device and stream.
    Resources resources;
    if (!Check(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    resources.initialized = true;
    if (!Check(aclrtSetDevice(0), "aclrtSetDevice")) {
        return 1;
    }
    resources.deviceSet = true;
    if (!Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream")) {
        return 1;
    }

    // 2. Construct inputs and in-place outputs (MX-FP4 E2M1 with quantMode=3, scaleAlg=1).
    constexpr int64_t slots = 32;
    constexpr int64_t d = 32;
    constexpr int64_t tokens = 2;
    std::vector<uint8_t> cacheData(slots * d / 2, 0x5A);
    std::vector<uint8_t> scaleData(slots, 0xA5);
    // 0x3f00 is FP16 1.75; slotData={1, -1} updates slot 1 and skips token 1.
    std::vector<uint16_t> xData(tokens * d, 0x3f00);
    std::vector<int32_t> slotData = {1, -1};
    auto cache = resources.CreateTensor({4, 8, 1, d}, ACL_FLOAT4_E2M1, cacheData.data(), cacheData.size());
    auto scale = resources.CreateTensor({4, 8, 1, 1}, ACL_FLOAT8_E8M0, scaleData.data(), scaleData.size());
    auto x = resources.CreateTensor({tokens, d}, ACL_FLOAT16, xData.data(), xData.size() * sizeof(uint16_t));
    auto mapping = resources.CreateTensor({tokens}, ACL_INT32, slotData.data(), slotData.size() * sizeof(int32_t));
    if (cache == nullptr || scale == nullptr || x == nullptr || mapping == nullptr) {
        return 1;
    }

    // 3. Call the two-phase aclnnIndexerQuantCacheV2 API.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    if (!Check(aclnnIndexerQuantCacheV2GetWorkspaceSize(cache, scale, x, mapping, 3, true, 1.0f, 1, &workspaceSize,
                                                        &executor),
               "GetWorkspaceSize")) {
        return 1;
    }
    if (workspaceSize != 0 &&
        !Check(aclrtMalloc(&resources.workspace, workspaceSize, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc workspace")) {
        return 1;
    }
    if (!Check(aclnnIndexerQuantCacheV2(resources.workspace, workspaceSize, executor, resources.stream),
               "aclnnIndexerQuantCacheV2") ||
        !Check(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream")) {
        return 1;
    }

    // 4. Copy in-place outputs back to host and verify.
    if (!Check(aclrtMemcpy(cacheData.data(), cacheData.size(), resources.buffers[0], cacheData.size(),
                           ACL_MEMCPY_DEVICE_TO_HOST),
               "aclrtMemcpy cache D2H") ||
        !Check(aclrtMemcpy(scaleData.data(), scaleData.size(), resources.buffers[1], scaleData.size(),
                           ACL_MEMCPY_DEVICE_TO_HOST),
               "aclrtMemcpy scale D2H")) {
        return 1;
    }

    // E2M1: ceil_pow2(1.75 / 6) = 1/2 (E8M0 code 126); scaled 3.5 rounds to 4 (code 6).
    for (int64_t slot = 0; slot < slots; ++slot) {
        const uint8_t expectedScale = slot == 1 ? 126 : 0xA5;
        if (scaleData[slot] != expectedScale) {
            std::cerr << "scale mismatch at slot " << slot << std::endl;
            return 1;
        }
        for (int64_t col = 0; col < d / 2; ++col) {
            const uint8_t expected = slot == 1 ? 0x66 : 0x5A;
            if (cacheData[slot * d / 2 + col] != expected) {
                std::cerr << "cache mismatch at slot " << slot << ", column " << col << std::endl;
                return 1;
            }
        }
    }
    std::cout << "IndexerQuantCacheV2 PASS: cache, scale and untouched slots verified." << std::endl;
    return 0;
}
```
