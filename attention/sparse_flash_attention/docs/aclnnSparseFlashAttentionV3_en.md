# aclnnSparseFlashAttentionV3

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-03T09:43:18.405Z -->

[View Source](https://gitcode.com/cann/ops-transformer/tree/master/attention/sparse_flash_attention)

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Not supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Not supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Supported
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

- Description: sparse_flash_attention (SFA) is an efficient attention computation module designed for large sequence length inference scenarios. This module significantly reduces the computation workload by "computing only the critical parts." However, it introduces a large amount of discrete memory access, which increases the data transfer time and thereby affects overall performance. V3 adds the TND Query/KV cumulative length parameters on top of V2, and selects the output type through the Tensor type of attentionOut. The V1/V2 APIs remain unchanged.

- Length parameter convention: Query and KV are verified separately according to their own layouts. For example, when Query is TND and KV is PA_BSND, pass `cuSeqLengthsQueryOptional` for Query, and pass `actualSeqLengthsKvOptional` and `blockTableOptional` for KV.

  In TND, `cuSeqLengths*` indicates the cumulative storage boundary of each batch. `actualSeqLengths*` can also be passed to indicate the length that actually participates in computation for each batch. When `actualSeqLengths*` is not passed, the difference between adjacent `cuSeqLengths*` elements is used. For example, `cuSeqLengths*=[0, 5, 10]` and `actualSeqLengths*=[3, 4]` indicate that each batch occupies five positions and uses the first three and the first four respectively. This does not change the semantics of the `[B]` cumulative end position of V1/V2 in the TND layout.

- Formula:

$$
\text{softmax}(\frac{Q@\tilde{K}^T}{\sqrt{d_k}})@\tilde{V}
$$

Where $\tilde{K},\tilde{V}$ are the Key and Value of higher importance obtained based on a certain selection algorithm (such as `lightning_indexer`), generally having sparse or block-sparse characteristics, and $d_k$ is the dimension per head of $Q,\tilde{K}$.

## Function Prototype

Each operator uses a [two-phase API](https://gitcode.com/cann/ops-transformer/blob/master/docs/en/context/two_phase_api.md). Call "aclnnSparseFlashAttentionV3GetWorkspaceSize" first to obtain the workspace size required for the computation and the executor that contains the computation flow of the operator, and then call "aclnnSparseFlashAttentionV3" to perform the computation.

```cpp
aclnnStatus aclnnSparseFlashAttentionV3GetWorkspaceSize(
    const aclTensor     *query,
    const aclTensor     *key,
    const aclTensor     *value,
    const aclTensor     *sparseIndices,
    const aclTensor     *blockTableOptional,
    const aclTensor     *actualSeqLengthsQueryOptional,
    const aclTensor     *actualSeqLengthsKvOptional,
    const aclTensor     *cuSeqLengthsQueryOptional,
    const aclTensor     *cuSeqLengthsKvOptional,
    const aclTensor     *queryRopeOptional,
    const aclTensor     *keyRopeOptional,
    const aclTensor     *sinksOptional,
    double              scaleValue,
    int64_t             sparseBlockSizeOptional,
    char                *layoutQueryOptional,
    char                *layoutKvOptional,
    int64_t             sparseMode,
    int64_t             preTokens,
    int64_t             nextTokens,
    int64_t             attentionMode,
    bool                returnSoftmaxLse,
    const aclTensor     *attentionOut,
    const aclTensor     *softmaxMax,
    const aclTensor     *softmaxSum,
    uint64_t            *workspaceSize,
    aclOpExecutor       **executor)
```

```cpp
aclnnStatus aclnnSparseFlashAttentionV3(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    const aclrtStream stream)
```

## aclnnSparseFlashAttentionV3GetWorkspaceSize

  > [!NOTE]
  >
  >- Dimensions of query, key, and value: B (Batch Size) indicates the batch size of input samples, S (Sequence Length) indicates the sequence length of input samples, H (Head Size) indicates the hidden layer size, N (Head Num) indicates the number of heads, D (Head Dim) indicates the size of the smallest unit of the hidden layer, where D = H/N, and T indicates the sum of the sequence lengths of input samples across all batches.
  >- Q\_S and S1 indicate S in the query shape, KV\_S and S2 indicate S in the key shape, Q\_N and N1 indicate num\_query\_heads, KV\_N and N2 indicate num\_key\_value\_heads, T1 indicates T in the query shape, and T2 indicates the sum of the sequence lengths of input samples in the key shape.
  >- sparse_size indicates the number of blocks selected in one discrete selection.

### Parameters

| Parameter | Input/Output | Description | Instruction | Data Type | Data Format | Dimension (shape) | Non-contiguous Tensor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| query (aclTensor) | Input | Query input of the attention structure. | Does not support null tensor. | FLOAT16, BFLOAT16 | ND | When layoutQueryOptional is BSND, the shape is (B,S1,N1,D).<br>When layoutQueryOptional is TND, the shape is (T1,N1,D). | x |
| key (aclTensor) | Input | Key input of the attention structure. | Does not support null tensor.<br>block_num is the total number of blocks when PageAttention is used. | FLOAT16, BFLOAT16 | ND | When layoutKvOptional is PA_BSND, the shape is (block_num, block_size, KV_N, D).<br>When layoutKvOptional is BSND, the shape is (B, S2, KV_N, D).<br>When layoutKvOptional is TND, the shape is (T2, KV_N, D). | ✓ |
| value (aclTensor) | Input | Value input of the attention structure. | Supports passing a null pointer. When a null pointer is passed, key is used as value. Does not support null tensor.<br>When sparseBlockSizeOptional is 1, 2, or 4, the data of a non-null value must be consistent with that of key, which is guaranteed by the caller. The two can be different Tensor objects. | FLOAT16, BFLOAT16 | ND | The shape is the same as that of key. | ✓ |
| sparseIndices (aclTensor) | Input | Index for discretely selecting kvCache. | Does not support null tensor.<br>Valid values in each row must be in the first half, invalid values in the second half, and sparse_size must be greater than 0. | INT32 | ND | When layoutQueryOptional is BSND, the shape is (B, S1, N2, sparse_size).<br>When layoutQueryOptional is TND, the shape is (T1, N2, sparse_size). | x |
| blockTableOptional (aclTensor) | Input | Block mapping table for the kvCache storage in PageAttention. | Does not support null tensor.<br>The length of the second dimension must be no less than the number of blocks corresponding to the maximum S2 across all batches, that is, S2_max / block_size rounded up. | INT32 | ND | The shape is (B,block_table_size), where block_table_size is no less than ceilDiv(S2_max,block_size). | x |
| actualSeqLengthsQueryOptional (aclTensor) | Input | Number of valid Query tokens of each batch. | Optional. In TND, it can be passed together with cuSeqLengthsQueryOptional to specify the number of tokens that participate in computation in each prefix. When not passed, the difference between adjacent cu elements is used. In BSND, the S length of Query is used when not passed. The value must be non-negative and does not exceed the length of the corresponding storage segment, which is guaranteed by the caller. Does not support null tensor. | INT32 | ND | (B,) | x |
| actualSeqLengthsKvOptional (aclTensor) | Input | Number of valid Key and Value tokens of each batch. | In TND, it can be passed together with cuSeqLengthsKvOptional to specify the number of tokens that participate in computation in each prefix. When not passed, the difference between adjacent cu elements is used. In BSND, it is optional, and the S length of Key is used when not passed. In PA_BSND, it is mandatory. The value must be non-negative and does not exceed the length of the corresponding storage segment, which is guaranteed by the caller. Does not support null tensor. | INT32 | ND | (B,) | x |
| cuSeqLengthsQueryOptional (aclTensor) | Input | Cumulative storage boundary of Query of each batch in the TND layout. | Mandatory when layoutQueryOptional is TND, and not passed in BSND. The first element is 0, subsequent values are non-decreasing, and the last element is T1 of Query. The difference between adjacent elements indicates the length of the storage segment of each batch. The data content is guaranteed by the caller. Does not support null tensor. | INT32 | ND | (B+1,) | x |
| cuSeqLengthsKvOptional (aclTensor) | Input | Cumulative storage boundary of KV of each batch in the TND layout. | Mandatory when layoutKvOptional is TND, and not passed in BSND or PA_BSND. The first element is 0, subsequent values are non-decreasing, and the last element is T2 of KV. The difference between adjacent elements indicates the length of the storage segment of each batch. The data content is guaranteed by the caller. Does not support null tensor. | INT32 | ND | (B+1,) | x |
| queryRopeOptional (aclTensor) | Input | RoPE information of query in the MLA structure. | Optional. Must be paired with keyRopeOptional as null pointers (rope not used), or non-null tensors (rope used, Dr is 64).<br>Does not support null tensor. | FLOAT16, BFLOAT16 | ND | When layoutQueryOptional is TND, the shape is (T1,N1,Dr).<br>When layoutQueryOptional is BSND, the shape is (B,S1,N1,Dr). | x |
| keyRopeOptional (aclTensor) | Input | RoPE information of key in the MLA structure. | Optional. Must be paired with queryRopeOptional as null pointers (rope not used), or non-null tensors (rope used, Dr is 64).<br>Does not support null tensor. | FLOAT16, BFLOAT16 | ND | When layoutKvOptional is TND, the shape is (T2,N2,Dr).<br>When layoutKvOptional is BSND, the shape is (B,S2,N2,Dr).<br>When layoutKvOptional is PA_BSND, the shape is (block_num,block_size,N2,Dr). | ✓ |
| sinksOptional (aclTensor) | Input | Learnable sinks information in the attention structure. | A null pointer must be passed on the currently supported platforms. | FLOAT | ND | The shape supports (N1). | x |
| scaleValue (double) | Input | Indicates the scale factor. | - | - | - | - | - |
| sparseBlockSizeOptional (int64_t) | Input | Indicates the block size of the sparse stage. | When sparseBlockSizeOptional is 1, the Token-wise sparsification scenario applies. Each token is treated as an independent unit. When computing importance scores, the independent correlation between each query token and each key-value token is evaluated.<br>When sparseBlockSizeOptional is greater than 1 and less than or equal to 128, the Block-wise sparsification scenario applies. The token sequence is divided into fixed-size contiguous blocks, importance is evaluated on a per-block basis, and tokens within a block share the same sparsification decision. | INT64 | - | - | - |
| layoutQueryOptional (char) | Input | Identifies the data layout format of the input query. | BSND and TND are supported. | STRING | - | - | - |
| layoutKvOptional (char) | Input | Identifies the data layout format of the input key. | TND, BSND, and PA_BSND are supported. PA_BSND is used when PageAttention is enabled. | STRING | - | - | - |
| sparseMode (int64_t) | Input | Indicates the sparse mode. | When sparseMode is 0, all computations are performed.<br>When sparseMode is 3, the mask is in rightDownCausal mode, corresponding to the lower triangle with the dividing line extending from the bottom-right vertex to the top-left. | INT64 | - | - | - |
| preTokens (int64_t) | Input | Used for sparse computation. Indicates that attention needs to be computed in association with the preceding tokens. | Only 2^63-1 is supported. | INT64 | - | - | - |
| nextTokens (int64_t) | Input | Used for sparse computation. Indicates that attention computation needs to be associated with the next several tokens. | Only 2^63-1 is supported. | INT64 | - | - | - |
| attentionMode (int64_t) | Input | Indicates the attention computation mode. | Only 2 is supported, indicating the MLA-absorb mode. | INT64 | - | - | - |
| returnSoftmaxLse (bool) | Input | Indicates whether to return softmaxMax and softmaxSum. | True indicates return, and False indicates no return. | BOOL | - | - | - |
| attentionOut (aclTensor) | Output | Output in the formula. | Does not support null tensor. The output data type is determined by the attentionOut Tensor created by the caller. FLOAT16 or BFLOAT16 must be consistent with the data type of query. | FLOAT16, BFLOAT16, FLOAT32 | ND | When layoutQueryOptional is BSND, the shape is (B,S1,N1,D).<br>When layoutQueryOptional is TND, the shape is (T1,N1,D). | x |
| softmaxMax (aclTensor) | Output | softmaxMax is obtained by taking the max of the result of multiplying query by key in the Attention algorithm. | Does not support null tensor. The result is valid when returnSoftmaxLse is True, and unavailable when it is False. | FLOAT | ND | When layoutQueryOptional is BSND, the shape is (B,N2,S1,N1/N2).<br>When layoutQueryOptional is TND, the shape is (N2,T1,N1/N2). | x |
| softmaxSum (aclTensor) | Output | In the Attention algorithm, softmaxSum is obtained by subtracting softmaxMax from the result of query multiplied by key, applying exp, and then computing the sum. | Does not support null tensor. The result is valid when returnSoftmaxLse is True, and unavailable when it is False. | FLOAT | ND | When layoutQueryOptional is BSND, the shape is (B,N2,S1,N1/N2).<br>When layoutQueryOptional is TND, the shape is (N2,T1,N1/N2). | x |
| workspaceSize (uint64_t*) | Output | Returns the workspace size to be allocated on the Device. | - | - | - | - | - |
| executor (aclOpExecutor) | Output | Returns the op executor, which contains the operator computation flow. | - | - | - | - | - |

- **Return value:**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](https://gitcode.com/cann/ops-transformer/blob/master/docs/en/context/aclnn_return_code.md).

  The first-phase API verifies the layout, type, and shape of the inputs. Device data content such as the prefix sum whose first element is 0, non-decreasing and with the last element matching the input T axis, and the actual value being non-negative and not exceeding the length of the corresponding cu interval is guaranteed by the caller. The valid tokens of a TND storage segment are located in the prefix, and the output at the tail padding position is not treated as a valid result.

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

    <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
    <col style="width: 319px">
    <col style="width: 144px">
    <col style="width: 671px">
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
                <td>If a mandatory input, output, or mandatory attribute is a null pointer, 161001 is returned. When value is a null pointer, key is used as value, and this error code is not returned due to a null value.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_PARAM_INVALID</td>
                <td>161002</td>
                <td>The data types and data formats of query, key, value, sparseIndices, blockTableOptional, actualSeqLengthsQueryOptional, actualSeqLengthsKvOptional, cuSeqLengthsQueryOptional, cuSeqLengthsKvOptional, queryRopeOptional, keyRopeOptional, sinksOptional, scaleValue, sparseBlockSizeOptional, layoutQueryOptional, layoutKvOptional, sparseMode, attentionMode, returnSoftmaxLse, attentionOut, softmaxMax, and softmaxSum are out of the supported range.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_RUNTIME_ERROR</td>
                <td>361001</td>
                <td>A non-null pointer is passed for sinksOptional on Atlas A2/A3.</td>
            </tr>
            <tr>
                <td>ACLNN_ERR_INNER_TILING_ERROR</td>
                <td>561002</td>
                <td>The value of a parameter such as sparseMode, sparseBlockSizeOptional, preTokens, or nextTokens is out of the supported range, and validation fails during the Tiling phase.</td>
            </tr>
        </tbody>
    </table>

## aclnnSparseFlashAttentionV3

### Parameters

| Parameter | Input/Output | Description | Instruction | Data Type | Data Format | Dimension (shape) | Non-contiguous Tensor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| workspace | Input | Address of the workspace memory allocated on the Device. | - | - | - | - | - |
| workspaceSize | Input | Size of the workspace allocated on the Device, obtained by the first-phase API aclnnSparseFlashAttentionV3GetWorkspaceSize. | - | - | - | - | - |
| executor | Input | Op executor, which contains the operator computation flow. | - | - | - | - | - |
| stream | Input | Specifies the Stream for executing tasks. | - | - | - | - | - |

- **Return value:**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](https://gitcode.com/cann/ops-transformer/blob/master/docs/en/context/aclnn_return_code.md).

## Constraints

- This API supports use in inference scenarios.
- N1 support:

  <!-- npu="A3,910b" id8 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
    - N1 supports 1 to 128.
  <!-- end id8 -->

- N2 supports only 1.
- block_size indicates the number of tokens in a block. The value of block_size is a multiple of 16, and the maximum supported value is 1024.
- The D of query is equal to the D of key and value, which is 512.
- queryRopeOptional and keyRopeOptional must be both null pointers or both non-null tensors: if both are null pointers, it indicates that RoPE is not used and the attention computation is performed only on the 512-dimensional nope part; if both are non-null tensors, Dr is 64. Does not support null tensor.
- The data types of query, key, and value must be consistent.
- When sparseBlockSizeOptional is 1, 2, or 4, the second matrix multiplication actually reuses key data as value. If value is non-null, the caller must ensure that its data is consistent with that of key, and the two are not required to be the same Tensor object.
- When `layoutKvOptional` is `BSND` or `TND`, it must be consistent with `layoutQueryOptional`. When it is `PA_BSND`, Query supports `BSND` or `TND`.
- attentionOut must be consistent with the type of query when it is FLOAT16 or BFLOAT16.

  <!-- npu="A3,910b" id9 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: FLOAT32 output of attentionOut is supported.
  <!-- end id9 -->

- sparseBlockSizeOptional divisible by block_size is supported.

  <!-- npu="A3,910b" id10 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
    - [1,128] is supported and must be a power of 2. In the PageAttention scenario, sparseBlockSizeOptional must be divisible by block_size.
  <!-- end id10 -->

- When returnSoftmaxLse is True, the constraints of layoutKvOptional are as follows:

  <!-- npu="A3,910b" id11 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
    - layoutKvOptional must be PA_BSND.
  <!-- end id11 -->

- key, value, and keyRopeOptional support axis-0 non-contiguity only when layoutKvOptional is PA_BSND. All other axes must be contiguous.

  <!-- npu="A3,910b" id12 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: In the PA_BSND scenario, the axis-0 stride of key, value, and the passed keyRopeOptional must be an integer multiple of the number of elements per token of each. The physical page pitches after conversion to token rows must be at least the logical page size. The pitches of key and value must match. The RoPE cache can use a different pitch.
  <!-- end id12 -->

<!-- npu="A3,910b" id13 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: A null pointer must be passed for sinksOptional.
<!-- end id13 -->

## Example

The following sample code is for reference only. For details about the compilation and execution procedure, see [Compile and Run Samples](https://gitcode.com/cann/ops-transformer/blob/master/docs/en/context/compile_and_run_sample.md).

```cpp
/*!
 * \file test_aclnn_sparse_flash_attention_v3.cpp
 * \brief Sample for invoking the aclnnSparseFlashAttentionV3 API.
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include "acl/acl.h"
#include "aclnn/opdev/fp16_t.h"
#include "aclnnop/aclnn_sparse_flash_attention_v3.h"

#define CHECK_RET(cond, return_expr) \
    do {                               \
        if (!(cond)) {                   \
            return_expr;                   \
        }                                \
    } while (0)

#define LOG_PRINT(message, ...)     \
    do {                              \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtContext* context, aclrtStream* stream) {
    // Boilerplate. Initialize AscendCL.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateContext(context, deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateContext failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetCurrentContext(*context);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetCurrentContext failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * aclDataTypeSize(dataType);
    // Call aclrtMalloc to allocate device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host-side data to device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of a contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call the aclCreateTensor API to create an aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main() {
    // 1. (Boilerplate) Initialize device/context/stream. For details, see the external API list of AscendCL.
    // Fill in deviceId based on the actual device.
    int32_t deviceId = 0;
    aclrtContext context;
    aclrtStream stream;
    auto ret = Init(deviceId, &context, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct inputs and outputs, which need to be custom-constructed according to the API definition.
    std::vector<int64_t> qShape = {1, 16, 512};                // T1, N1, D
    std::vector<int64_t> kShape = {2048, 1, 512};              // T2, N2, D
    std::vector<int64_t> vShape = {2048, 1, 512};              // T2, N2, D
    std::vector<int64_t> sparseIndicesShape = {1, 1, 2048};    // T1, N2, K
    std::vector<int64_t> outShape = {1, 16, 512};             // T1, N1, D
    std::vector<int64_t> softmaxMaxShape = {1, 1, 16};        // N2, T1, G
    std::vector<int64_t> softmaxSumShape = {1, 1, 16};        // N2, T1, G
    std::vector<int64_t> actSeqQLenshape = {2};               // B+1
    std::vector<int64_t> actSeqKvLenshape = {2};           // B+1
    std::vector<int64_t> qRopeShape = {1, 16, 64};            // T1, N1, Drope
    std::vector<int64_t> kRopeShape = {2048, 1, 64};          // T2, N2, Drope

    void* qDeviceAddr = nullptr;
    void* kDeviceAddr = nullptr;
    void* vDeviceAddr = nullptr;
    void* sparseIndicesDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    void* softmaxMaxDeviceAddr = nullptr;
    void* softmaxSumDeviceAddr = nullptr;
    void* actSeqQLenDeviceAddr = nullptr;
    void* actSeqKvLenDeviceAddr = nullptr;
    void* qRopeDeviceAddr = nullptr;
    void* kRopeDeviceAddr = nullptr;

    aclTensor* q = nullptr;
    aclTensor* k = nullptr;
    aclTensor* v = nullptr;
    aclTensor* sparseIndices = nullptr;
    aclTensor* out = nullptr;
    aclTensor* softmaxMax = nullptr;
    aclTensor* softmaxSum = nullptr;
    aclTensor* actSeqQLen = nullptr;
    aclTensor* actSeqKvLen = nullptr;
    aclTensor* qRope = nullptr;
    aclTensor* kRope = nullptr;

    std::vector<op::fp16_t> qHostData(1 * 16 * 512, 1.0);
    std::vector<op::fp16_t> kHostData(2048 * 1 * 512, 1.0);
    std::vector<op::fp16_t> vHostData(2048 * 1 * 512, 1.0);
    std::vector<int32_t> sparseIndicesHostData(2048);
    std::iota(sparseIndicesHostData.begin(), sparseIndicesHostData.end(), 0);
    std::vector<op::fp16_t> outHostData(1 * 16 * 512, 1.0);
    std::vector<float> softmaxMaxHostData(16, 3.0);
    std::vector<float> softmaxSumHostData(16, 3.0);
    std::vector<int32_t> actSeqQLenHostData = {0, 1};
    std::vector<int32_t> actSeqKvLenHostData = {0, 2048};
    std::vector<op::fp16_t> qRopeHostData(1 * 16 * 64, 1.0);
    std::vector<op::fp16_t> kRopeHostData(2048 * 1 * 64, 1.0);

    ret = CreateAclTensor(qHostData, qShape, &qDeviceAddr, aclDataType::ACL_FLOAT16, &q);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(kHostData, kShape, &kDeviceAddr, aclDataType::ACL_FLOAT16, &k);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(vHostData, vShape, &vDeviceAddr, aclDataType::ACL_FLOAT16, &v);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sparseIndicesHostData, sparseIndicesShape,
                          &sparseIndicesDeviceAddr, aclDataType::ACL_INT32, &sparseIndices);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT16, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(softmaxMaxHostData, softmaxMaxShape,
                          &softmaxMaxDeviceAddr, aclDataType::ACL_FLOAT, &softmaxMax);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(softmaxSumHostData, softmaxSumShape,
                          &softmaxSumDeviceAddr, aclDataType::ACL_FLOAT, &softmaxSum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(actSeqQLenHostData, actSeqQLenshape,
                          &actSeqQLenDeviceAddr, aclDataType::ACL_INT32, &actSeqQLen);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(actSeqKvLenHostData, actSeqKvLenshape,
                          &actSeqKvLenDeviceAddr, aclDataType::ACL_INT32, &actSeqKvLen);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(qRopeHostData, qRopeShape, &qRopeDeviceAddr, aclDataType::ACL_FLOAT16, &qRope);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(kRopeHostData, kRopeShape, &kRopeDeviceAddr, aclDataType::ACL_FLOAT16, &kRope);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    double scaleValue = 0.0416666666666667;
    int64_t sparseBlockSize = 1;
    int64_t sparseMode = 0;
    int64_t attentionMode = 2;
    int64_t preTokens = 9223372036854775807;
    int64_t nextTokens = 9223372036854775807;
    // bool deterministic = false;
    char layoutQuery[5] = {'T', 'N', 'D', 0};
    char layoutKey[5] = {'T', 'N', 'D', 0};

    // 3. Call the CANN operator library API. Replace Api with the actual API name.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    bool returnSoftmaxLse = false;

    // Call the first-phase API of aclnnSparseFlashAttentionV3.
    ret = aclnnSparseFlashAttentionV3GetWorkspaceSize(q, k, v, sparseIndices, nullptr, nullptr, nullptr,
                                                      actSeqQLen, actSeqKvLen, qRope, kRope, nullptr, scaleValue, sparseBlockSize, layoutQuery,
                                                      layoutKey, sparseMode, preTokens, nextTokens, attentionMode,
                                                      returnSoftmaxLse, out, softmaxMax, softmaxSum, &workspaceSize,
                                                      &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnSparseFlashAttentionV3GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // Request device memory based on the workspaceSize calculated by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // Call the second-phase API of aclnnSparseFlashAttentionV3.
    ret = aclnnSparseFlashAttentionV3(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSparseFlashAttentionV3 failed. ERROR: %d\n", ret); return ret);

    // 4. (Boilerplate) Synchronize and wait for the task execution to complete.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Release aclTensor and aclScalar, which need to be modified according to the API definition.
    aclDestroyTensor(q);
    aclDestroyTensor(k);
    aclDestroyTensor(v);
    aclDestroyTensor(sparseIndices);
    aclDestroyTensor(out);
    aclDestroyTensor(softmaxMax);
    aclDestroyTensor(softmaxSum);
    aclDestroyTensor(actSeqQLen);
    aclDestroyTensor(actSeqKvLen);
    aclDestroyTensor(qRope);
    aclDestroyTensor(kRope);

    // 6. Release device resources.
    aclrtFree(qDeviceAddr);
    aclrtFree(kDeviceAddr);
    aclrtFree(vDeviceAddr);
    aclrtFree(sparseIndicesDeviceAddr);
    aclrtFree(softmaxMaxDeviceAddr);
    aclrtFree(softmaxSumDeviceAddr);
    aclrtFree(outDeviceAddr);
    aclrtFree(actSeqQLenDeviceAddr);
    aclrtFree(actSeqKvLenDeviceAddr);
    aclrtFree(qRopeDeviceAddr);
    aclrtFree(kRopeDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}

```
