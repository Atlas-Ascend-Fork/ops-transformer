# aclnnEngramHash

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:22:44.504Z pushedAt=2026-11-25T07:56:02.024Z nl=2 -->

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

- Description: Computes Engram n-gram hash indices. For each layer `l`, each token `t`, and each output column `c`, it computes an int64 polynomial hash level by level according to the n-gram length, takes the modulo of vocab, adds the embedding table offset, and outputs an INT32 index.

- Formula (for each output element `[l, t, c]`, `last = c / tables + 1`, `tb = c % tables`):

  $$
  \begin{aligned}
  hash &= \mathrm{int64}(ids[t, 0]) \times mult[l, 0] \\
  hash &\mathrel{\oplus}= \mathrm{int64}(ids[t, k]) \times mult[l, k], \quad k = 1 \dots last \\
  r &= hash \bmod \mathrm{int64}(vocab[l, last-1, tb]) \\
  out[l, t, c] &= \mathrm{int32}(r) + offs[l, c]
  \end{aligned}
  $$

  The hash intermediate value is int64 (the product can reach 2^62). `%` is truncated modulo (truncmod). When the remainder is negative, add `V` for correction.

- Example:

  ```python
  ngram_token_ids shape: [4096, 3]           # num_tokens=4096, max_ngram_size=3
  multipliers shape:      [2, 3]             # num_ngram_layers=2
  vocab_sizes shape:     [2, 2, 8]           # tables=8
  offsets shape:          [2, 16]            # num_out_cols=(3-1)*8=16
  hash_indices shape: [2, 4096, 16]          # INT32 output
  ```

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnEngramHashGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation flow, and then call the "aclnnEngramHash" API to execute the computation.

```cpp
aclnnStatus aclnnEngramHashGetWorkspaceSize(
  const aclTensor *ngramTokenIds,
  const aclTensor *multipliers,
  const aclTensor *vocabSizes,
  const aclTensor *offsets,
  aclTensor       *hashIndices,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnEngramHash(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnEngramHashGetWorkspaceSize

- **Parameters**

  | Parameter | Input/Output | Description | Instructions | Data Type | Data Format | Dimension (Shape) | Non-contiguous Tensor |
  |---|---|---|---|---|---|---|---|
  | ngramTokenIds (const aclTensor*) | Input | N-gram token IDs. | <li>Supports an empty tensor.</li><li>When not empty, it must be two-dimensional and max_ngram_size ≥ 2.</li> | INT32 | ND | [num_tokens, max_ngram_size] | √ |
  | multipliers (const aclTensor*) | Input | Hash multiplier of each layer. | <li>Supports an empty tensor.</li><li>When not empty, the shape must be [num_ngram_layers, max_ngram_size] and num_ngram_layers ≥ 1.</li> | INT64 | ND | [num_ngram_layers, max_ngram_size] | √ |
  | vocabSizes (const aclTensor*) | Input | Size of each embedding table for each n-gram length. | <li>Supports an empty tensor.</li><li>When not empty, it must be three-dimensional and dim1 == max_ngram_size - 1, num_embed_table_per_ngram ≥ 1.</li> | INT32 | ND | [num_ngram_layers, max_ngram_size - 1, num_embed_table_per_ngram] | √ |
  | offsets (const aclTensor*) | Input | Embedding table offset of each layer (vocabulary prefix sum). | <li>Supports an empty tensor.</li><li>When not empty, the shape must be [num_ngram_layers, num_out_cols] and num_out_cols == (max_ngram_size - 1) * num_embed_table_per_ngram.</li> | INT32 | ND | [num_ngram_layers, num_out_cols] | √ |
  | hashIndices (aclTensor*) | Output | Embedding indices after hashing. | <li>Supports an empty tensor.</li><li>When not empty, the shape is [num_ngram_layers, num_tokens, num_out_cols].</li> | INT32 | ND | [num_ngram_layers, num_tokens, num_out_cols] | × |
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
      <td>The passed ngramTokenIds, multipliers, vocabSizes, offsets, or hashIndices is a null pointer.</td>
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

## aclnnEngramHash

- **Parameters**

  | Parameter | Input/Output | Description |
  |---|---|---|
  | workspace | Input | Device-side allocated workspace memory address. |
  | workspaceSize | Input | Workspace size allocated on the Device side, obtained by the first-phase API aclnnEngramHashGetWorkspaceSize. |
  | executor | Input | Op executor that contains the operator computation flow. |
  | stream | Input | The execution stream where the dump occurs. |

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation: defaults to a deterministic implementation.
- Fixed dtype: ngram_token_ids INT32, multipliers INT64, vocab_sizes INT32, offsets INT32, output INT32.
- ngram_token_ids must be two-dimensional `[num_tokens, max_ngram_size]` and max_ngram_size ≥ 2. vocab_sizes must be three-dimensional `[num_ngram_layers, max_ngram_size - 1, num_embed_table_per_ngram]` and num_ngram_layers ≥ 1, num_embed_table_per_ngram ≥ 1. The multipliers shape must be `[num_ngram_layers, max_ngram_size]`. The offsets shape must be `[num_ngram_layers, (max_ngram_size - 1) * num_embed_table_per_ngram]`.
- No upper limit on num_tokens scale: tileTokens adapts to the scale.
- max_ngram_size has an upper limit. It must satisfy the UB window that fully loads SIMT.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md). For the complete code, see [test_aclnn_engram_hash.cpp](../examples/test_aclnn_engram_hash.cpp).

```cpp
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_engram_hash.h"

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

// Test configuration: num_tokens / max_ngram_size / num_ngram_layers / num_embed_table_per_ngram
struct HashCase {
    int64_t numTokens;
    int64_t maxNgramSize;
    int64_t numNgramLayers;
    int64_t numTables;
    const char* desc;
};

// CPU reference implementation, bit-level consistent with the tilelang engram_hash_kernel semantics.
static void EngramHashRef(const std::vector<int32_t>& ids, const std::vector<int64_t>& mult,
                          const std::vector<int32_t>& vocab, const std::vector<int32_t>& offs, const HashCase& c,
                          std::vector<int32_t>& out)
{
    const int64_t T = c.numTokens;
    const int64_t N = c.maxNgramSize;
    const int64_t L = c.numNgramLayers;
    const int64_t tables = c.numTables;
    const int64_t C = (N - 1) * tables;
    out.assign(static_cast<size_t>(L * T * C), 0);
    for (int64_t l = 0; l < L; ++l) {
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t col = 0; col < C; ++col) {
                const int64_t last = col / tables + 1;
                const int64_t tb = col % tables;
                // The hash intermediate value is int64 (the product can reach 2^62), XOR level by level.
                int64_t hashValue = static_cast<int64_t>(ids[t * N]) * mult[l * N];
                for (int64_t k = 1; k <= last; ++k) {
                    hashValue ^= static_cast<int64_t>(ids[t * N + k]) * mult[l * N + k];
                }
                const int64_t vocabSize = static_cast<int64_t>(vocab[(l * (N - 1) + (last - 1)) * tables + tb]);
                int64_t remainder = hashValue % vocabSize; // truncmod
                if (remainder < 0) {
                    remainder += vocabSize;
                }
                out[(l * T + t) * C + col] = static_cast<int32_t>(remainder) + offs[l * C + col];
            }
        }
    }
}

static int RunCase(const HashCase& c, aclrtStream stream)
{
    const int64_t T = c.numTokens;
    const int64_t N = c.maxNgramSize;
    const int64_t L = c.numNgramLayers;
    const int64_t tables = c.numTables;
    const int64_t C = (N - 1) * tables;

    // 1. Generate random data on the host side: ids/mult ∈ [0, 100000), vocab ∈ [100000, 1000000), offsets is the vocab prefix sum.
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int32_t> idDist(0, 99999);
    std::uniform_int_distribution<int32_t> vocabDist(100000, 999999);
    std::vector<int32_t> idsHost(static_cast<size_t>(T * N));
    for (auto& v : idsHost) {
        v = idDist(rng);
    }
    std::vector<int64_t> multHost(static_cast<size_t>(L * N));
    for (auto& v : multHost) {
        v = idDist(rng);
    }
    std::vector<int32_t> vocabHost(static_cast<size_t>(L * (N - 1) * tables));
    for (auto& v : vocabHost) {
        v = vocabDist(rng);
    }
    std::vector<int32_t> offsHost(static_cast<size_t>(L * C), 0);
    for (int64_t l = 0; l < L; ++l) {
        int32_t prefix = 0;
        for (int64_t col = 0; col < C; ++col) {
            offsHost[l * C + col] = prefix;
            prefix += vocabHost[l * C + col];
        }
    }
    std::vector<int32_t> outHost(static_cast<size_t>(L * T * C), 0);

    // 2. Construct the input and output aclTensor.
    void* idsAddr = nullptr;
    void* multAddr = nullptr;
    void* vocabAddr = nullptr;
    void* offsAddr = nullptr;
    void* outAddr = nullptr;
    aclTensor* idsTensor = nullptr;
    aclTensor* multTensor = nullptr;
    aclTensor* vocabTensor = nullptr;
    aclTensor* offsTensor = nullptr;
    aclTensor* outTensor = nullptr;
    auto ret = CreateAclTensor(idsHost, {T, N}, &idsAddr, aclDataType::ACL_INT32, &idsTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(multHost, {L, N}, &multAddr, aclDataType::ACL_INT64, &multTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(vocabHost, {L, N - 1, tables}, &vocabAddr, aclDataType::ACL_INT32, &vocabTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(offsHost, {L, C}, &offsAddr, aclDataType::ACL_INT32, &offsTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outHost, {L, T, C}, &outAddr, aclDataType::ACL_INT32, &outTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the CANN operator library API: aclnn two-phase API (no attributes).
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnEngramHashGetWorkspaceSize(idsTensor, multTensor, vocabTensor, offsTensor, outTensor, &workspaceSize,
                                          &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnEngramHashGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnEngramHash(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnEngramHash failed. ERROR: %d\n", ret); return ret);

    // 4. Synchronously wait for the task execution to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Copy back to the host and compare bit-level with the CPU reference implementation.
    ret = aclrtMemcpy(outHost.data(), outHost.size() * sizeof(int32_t), outAddr, outHost.size() * sizeof(int32_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);
    std::vector<int32_t> expected;
    EngramHashRef(idsHost, multHost, vocabHost, offsHost, c, expected);
    int64_t mismatch = 0;
    int64_t maxErr = 0;
    int64_t firstBad = -1;
    for (size_t i = 0; i < expected.size(); ++i) {
        int64_t err = static_cast<int64_t>(outHost[i]) - static_cast<int64_t>(expected[i]);
        if (err < 0) {
            err = -err;
        }
        if (err != 0) {
            ++mismatch;
            if (firstBad < 0) {
                firstBad = static_cast<int64_t>(i);
            }
        }
        if (err > maxErr) {
            maxErr = err;
        }
    }
    LOG_PRINT("case %-16s T=%-5ld N=%ld L=%ld tables=%-2ld C=%-3ld | mismatch=%ld / %zu, maxErr=%ld, firstBad=%ld, "
              "%s\n",
              c.desc, T, N, L, tables, C, mismatch, expected.size(), maxErr, firstBad, mismatch == 0 ? "PASS" : "FAIL");

    // 6. Release the aclTensor and device resources.
    aclDestroyTensor(idsTensor);
    aclDestroyTensor(multTensor);
    aclDestroyTensor(vocabTensor);
    aclDestroyTensor(offsTensor);
    aclDestroyTensor(outTensor);
    aclrtFree(idsAddr);
    aclrtFree(multAddr);
    aclrtFree(vocabAddr);
    aclrtFree(offsAddr);
    aclrtFree(outAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    return mismatch == 0 ? 0 : 1;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Verify multiple configurations (including the model default shape N=3/L=2/tables=8 and the N=4 configuration with C=24).
    const std::vector<HashCase> cases = {
        {4096, 3, 2, 8, "model_default"}, {42, 3, 2, 8, "small_tokens"}, {1, 3, 2, 8, "single_token"},
        {2048, 4, 2, 8, "ngram4_c24"},    {128, 2, 1, 16, "ngram2_l1"},  {100, 7, 5, 3, "ngram7_l5"},
    };
    int failed = 0;
    for (const auto& c : cases) {
        if (RunCase(c, stream) != 0) {
            ++failed;
        }
    }
    LOG_PRINT("%s: %zu cases, %d failed\n", failed == 0 ? "ALL PASS" : "FAILED", cases.size(), failed);

    // 3. Release device resources.
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return failed == 0 ? 0 : 1;
}
```
