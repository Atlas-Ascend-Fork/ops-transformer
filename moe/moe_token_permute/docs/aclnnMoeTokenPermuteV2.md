# aclnnMoeTokenPermuteV2

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- **接口功能**：MoE的permute计算，根据索引indices将tokens广播并排序。
- **扩展能力**：相比`aclnnMoeTokenPermute`，本接口新增`quantMode`和`expandedScaleOut`；在Ascend 950平台上支持MXFP8和MXFP4量化输出。
- **平台行为**：
  - Ascend 950：`aclnnMoeTokenPermuteV2`支持`quantMode=-1/2/3/9`。
  - 非Ascend 950：量化参数静默忽略，按非量化兼容路径处理。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnMoeTokenPermuteV2GetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnMoeTokenPermuteV2”接口执行计算。

```cpp
aclnnStatus aclnnMoeTokenPermuteV2GetWorkspaceSize(
    const aclTensor  *tokens,
    const aclTensor  *indices,
    int64_t           numOutTokens,
    bool              paddedMode,
    int64_t           quantMode,
    const aclTensor  *permuteTokensOut,
    const aclTensor  *sortedIndicesOut,
    const aclTensor  *expandedScaleOut,
    uint64_t         *workspaceSize,
    aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnMoeTokenPermuteV2(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    aclrtStream       stream)
```

## aclnnMoeTokenPermuteV2GetWorkspaceSize

| 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度 |
| --- | --- | --- | --- | --- | --- | --- |
| tokens | 输入 | 输入token特征。 | 支持空Tensor；要求维度等于2，第一维为`num_tokens`。Ascend 950量化模式仅支持FLOAT16、BFLOAT16。 | 非量化：FLOAT16、BFLOAT16、FLOAT32、INT8；量化：FLOAT16、BFLOAT16 | ND | 2 |
| indices | 输入 | 输入indices索引。 | 支持空Tensor；shape为1D或2D。`paddedMode=false`时表示每个输入token对应的topK个专家索引。在Ascend 950上调用`aclnnMoeTokenPermuteV2`时，元素表示expert ID，取值范围为`[0, 10240)`。 | INT32、INT64 | ND | 1或2 |
| numOutTokens | 输入 | 有效输出token数。 | `0`表示不删除token；大于0时保留排序后的前`numOutTokens`个token；小于0时按负切片索引处理。 | - | - | - |
| paddedMode | 输入 | 是否为填充模式。 | 当前不支持`true`，建议固定为`false`。 | - | - | - |
| quantMode | 输入 | 量化模式。 | `-1`为非量化；`2`为MXFP8 E5M2；`3`为MXFP8 E4M3FN；`9`为MXFP4 E2M1。非Ascend 950平台静默忽略量化参数。 | - | - | - |
| permuteTokensOut | 输出 | 根据indices扩展并排序后的tokens。 | 非量化时数据类型同`tokens`；`quantMode=2/3/9`时分别为FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1。 | FLOAT16、BFLOAT16、FLOAT32、INT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1 | ND | 2 |
| sortedIndicesOut | 输出 | `permuteTokensOut`和`tokens`的映射关系。 | 1D Tensor，shape为`[indices.numel()]`。 | INT32 | ND | 1 |
| expandedScaleOut | 输出 | 量化后的per-token分块scale。 | 量化场景必须提供有效输出；非量化场景可传shape为`[0]`、dtype为FLOAT32的空Tensor。 | FLOAT8_E8M0、FLOAT32 | ND | 1、2或3 |
| workspaceSize | 输出 | 返回需要在Device侧申请的workspace大小。 | - | - | - | - |
| executor | 输出 | 返回OP执行器，包含算子计算流程。 | - | - | - | - |

## 输出Shape

先计算：

```text
flatten_size = indices.numel()

if numOutTokens > 0:
    M = min(numOutTokens, flatten_size)
else:
    M = max(numOutTokens + flatten_size, 0)

H = tokens.shape[1]
```

各模式输出shape如下：

| quantMode | permuteTokensOut shape | sortedIndicesOut shape | expandedScaleOut shape |
| --- | --- | --- | --- |
| `-1` | `[M, H]` | `[flatten_size]` | `[0]` |
| `2` | `[M, H]` | `[flatten_size]` | `[M, AlignUp(CeilDiv(H, 32), 2)]` |
| `3` | `[M, H]` | `[flatten_size]` | `[M, AlignUp(CeilDiv(H, 32), 2)]` |
| `9` | `[M, H]` | `[flatten_size]` | `[M, CeilDiv(H, 64), 2]` |

其中：

`FLOAT4_E2M1` 的两个逻辑元素打包存储于一个字节，输出shape的隐藏维仍为 `H`。

```text
CeilDiv(a, b) = (a + b - 1) // b
AlignUp(a, b) = ((a + b - 1) // b) * b
```

## 返回值

aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

常见错误场景：

| 返回值 | 错误码 | 描述 |
| --- | --- | --- |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | 输入或输出Tensor为空指针。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | 输入、输出的数据类型不在支持范围内，或输入、输出shape未通过接口校验；Ascend 950平台下`quantMode`不在`-1/2/3/9`范围内，或`paddedMode=true`。 |
| ACLNN_ERR_INNER_TILING_ERROR | 561002 | 算子内部tiling失败，例如非Ascend 950平台下`paddedMode=true`时兼容路径的tiling校验失败。 |

## aclnnMoeTokenPermuteV2

| 参数名 | 输入/输出 | 描述 |
| --- | --- | --- |
| workspace | 输入 | 在Device侧申请的workspace内存地址。 |
| workspaceSize | 输入 | 在Device侧申请的workspace大小，由第一段接口`aclnnMoeTokenPermuteV2GetWorkspaceSize`获取。 |
| executor | 输入 | OP执行器，包含算子计算流程。 |
| stream | 输入 | 指定执行任务的Stream。 |

## 约束说明

- `indices`要求元素个数小于`16777215`，值大于等于`0`且小于`16777215`。
- 在Ascend 950上调用`aclnnMoeTokenPermuteV2`时，`indices`表示expert ID，取值范围为`[0, 10240)`，最大值为`10239`，不支持`10240`。
- 不支持`paddedMode=true`。
- Ascend 950量化模式下，`tokens`当前支持FLOAT16、BFLOAT16。
- `quantMode=9`时，`tokens`隐藏维`H`需要为偶数，输出`permuteTokensOut`的逻辑隐藏维为`H`。两个FLOAT4元素打包存储，打包不改变逻辑shape。
- 非Ascend 950平台下，`quantMode`不参与校验与计算，`2/3/9`按非量化兼容路径处理。

## 调用示例

下面示例展示非量化调用，量化调用时需要按
`quantMode`调整`permuteTokensOut`和`expandedScaleOut`的数据类型及shape。

```cpp
#include "acl/acl.h"
#include "aclnnop/aclnn_moe_token_permute_v2.h"
#include <iostream>
#include <vector>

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
    for (auto dim : shape) {
        shapeSize *= dim;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    *deviceAddr = nullptr;
    if (size > 0) {
        auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
        ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

int main() {
    // 示例用途：演示通过两段式接口aclnnMoeTokenPermuteV2GetWorkspaceSize与aclnnMoeTokenPermuteV2
    // 完成MoE的token permute计算。输入tokens（3行token，每行4个元素）与indices（每个token
    // 对应2个专家索引，即topK=2）；quantMode=-1为非量化场景，输出permuteTokensOut（shape为
    // [6, 4]）与sortedIndicesOut（shape为[6]），expandedScaleOut传shape为[0]的空Tensor。
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 构造输入与输出的shape，需与接口参数定义保持一致
    std::vector<int64_t> tokensShape = {3, 4};
    std::vector<int64_t> indicesShape = {3, 2};
    std::vector<int64_t> permuteTokensOutShape = {6, 4};
    std::vector<int64_t> sortedIndicesOutShape = {6};
    std::vector<int64_t> expandedScaleOutShape = {0};

    void* tokensDeviceAddr = nullptr;
    void* indicesDeviceAddr = nullptr;
    void* permuteTokensOutDeviceAddr = nullptr;
    void* sortedIndicesOutDeviceAddr = nullptr;
    void* expandedScaleOutDeviceAddr = nullptr;
    aclTensor* tokens = nullptr;
    aclTensor* indices = nullptr;
    aclTensor* permuteTokensOut = nullptr;
    aclTensor* sortedIndicesOut = nullptr;
    aclTensor* expandedScaleOut = nullptr;

    // 构造输入tokens与indices的数据
    std::vector<float> tokensHostData = {
        0.1, 0.1, 0.1, 0.1,
        0.2, 0.2, 0.2, 0.2,
        0.3, 0.3, 0.3, 0.3
    };
    std::vector<int32_t> indicesHostData = {1, 2, 0, 1, 0, 2};
    // 输出Tensor的数据缓冲区，长度由输出shape计算得到
    std::vector<float> permuteTokensOutHostData(GetShapeSize(permuteTokensOutShape), 0);
    std::vector<int32_t> sortedIndicesOutHostData(GetShapeSize(sortedIndicesOutShape), 0);
    std::vector<float> expandedScaleOutHostData;

    // 创建输入tokens与indices对应的aclTensor
    ret = CreateAclTensor(tokensHostData, tokensShape, &tokensDeviceAddr, ACL_FLOAT, &tokens);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indicesHostData, indicesShape, &indicesDeviceAddr, ACL_INT32, &indices);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建输出permuteTokensOut与sortedIndicesOut对应的aclTensor；
    // 非量化场景下expandedScaleOut传shape为[0]的空Tensor
    ret = CreateAclTensor(permuteTokensOutHostData, permuteTokensOutShape, &permuteTokensOutDeviceAddr,
                          ACL_FLOAT, &permuteTokensOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sortedIndicesOutHostData, sortedIndicesOutShape, &sortedIndicesOutDeviceAddr,
                          ACL_INT32, &sortedIndicesOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expandedScaleOutHostData, expandedScaleOutShape, &expandedScaleOutDeviceAddr,
                          ACL_FLOAT, &expandedScaleOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // numOutTokens=0表示不删除token；paddedMode当前不支持true，固定为false；quantMode=-1为非量化
    int64_t numOutTokens = 0;
    bool paddedMode = false;
    int64_t quantMode = -1;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // 调用第一段接口获取workspace大小与执行器
    ret = aclnnMoeTokenPermuteV2GetWorkspaceSize(
        tokens, indices, numOutTokens, paddedMode, quantMode, permuteTokensOut, sortedIndicesOut, expandedScaleOut,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnMoeTokenPermuteV2GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnMoeTokenPermuteV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeTokenPermuteV2 failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 将device侧的计算结果拷贝至host侧用于验证，permuteTokensOut的shape为[6, 4]，sortedIndicesOut的shape为[6]
    std::vector<float> permuteTokensData(GetShapeSize(permuteTokensOutShape), 0);
    ret = aclrtMemcpy(permuteTokensData.data(), permuteTokensData.size() * sizeof(float), permuteTokensOutDeviceAddr,
                      permuteTokensData.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy permuteTokensOut failed. ERROR: %d\n", ret); return ret);
    std::vector<int32_t> sortedIndicesData(GetShapeSize(sortedIndicesOutShape), 0);
    ret = aclrtMemcpy(sortedIndicesData.data(), sortedIndicesData.size() * sizeof(int32_t),
                      sortedIndicesOutDeviceAddr, sortedIndicesData.size() * sizeof(int32_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy sortedIndicesOut failed. ERROR: %d\n", ret); return ret);

    // 释放资源
    aclDestroyTensor(tokens);
    aclDestroyTensor(indices);
    aclDestroyTensor(permuteTokensOut);
    aclDestroyTensor(sortedIndicesOut);
    aclDestroyTensor(expandedScaleOut);
    aclrtFree(tokensDeviceAddr);
    aclrtFree(indicesDeviceAddr);
    aclrtFree(permuteTokensOutDeviceAddr);
    aclrtFree(sortedIndicesOutDeviceAddr);
    if (expandedScaleOutDeviceAddr != nullptr) {
        aclrtFree(expandedScaleOutDeviceAddr);
    }
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ACL_SUCCESS;
}
```
