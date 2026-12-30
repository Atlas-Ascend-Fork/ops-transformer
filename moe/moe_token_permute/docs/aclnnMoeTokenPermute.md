# aclnnMoeTokenPermute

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

- **计算公式**：
    - paddedMode为`false`时，公式如下，其中topK指一个token选择的专家个数，indices维度为2时topK等于indices最后一维大小，indices维度为1时topK等于1：

      $$
      sortedIndicesFirst=argSort(\text{flatten}(Indices))
      $$

      $$
      sortedIndicesOut=argSort(sortedIndicesFirst)
      $$

      $$
      permuteTokensOut[sortedIndicesOut[i]]=tokens[i//topK]
      $$

    - paddedMode为`true`时（暂不支持）：

      $$
      permuteTokensOut[i]=tokens[indices[i]]
      $$

      $$
      sortedIndicesOut=indices
      $$

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnMoeTokenPermuteGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnMoeTokenPermute”接口执行计算。

```cpp
aclnnStatus aclnnMoeTokenPermuteGetWorkspaceSize(
    const aclTensor  *tokens,
    const aclTensor  *indices,
    int64_t           numOutTokens,
    bool              paddedMode,
    const aclTensor  *permuteTokensOut,
    const aclTensor  *sortedIndicesOut,
    uint64_t         *workspaceSize,
    aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnMoeTokenPermute(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    aclrtStream       stream)
```

## aclnnMoeTokenPermuteGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
    <col style="width: 265px">
    <col style="width: 120px">
    <col style="width: 223px">
    <col style="width: 391px">
    <col style="width: 181px">
    <col style="width: 111px">
    <col style="width: 126px">
    <col style="width: 145px">
    </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>数据格式</th>
      <th>维度(shape)</th>
      <th>非连续Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>tokens</td>
      <td>输入</td>
      <td>输入token特征。</td>
      <td><ul><li>支持空Tensor。</li><li>要求为一个维度大于等于2的Tensor，第一维的大小为num_tokens。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32、INT8</td>
      <td>ND</td>
      <td>≥2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>输入indices索引。</td>
      <td><ul><li>支持空Tensor。</li><li>要求shape为2D或1D。</li><li>paddedMode为false时表示每一个输入token对应的topK个专家索引，shape为(num_tokens, topK)或(num_tokens)。</li><li>paddedMode为true时表示每个专家选中的token索引（暂不支持）。</li><li>元素个数小于16777215，值大于等于0且小于16777215。</li></ul></td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>1或2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>numOutTokens</td>
      <td>输入</td>
      <td>有效输出token数。</td>
      <td>值范围为任意整数；0表示不会删除任何token，大于0时会按照numOutTokens对按照专家排序好的token进行切片，保留前numOutTokens个token，小于0时按负的切片索引进行处理。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>paddedMode</td>
      <td>输入</td>
      <td>表示是否为填充模式。</td>
      <td>取值为false和true。<ul><li>false：表示非填充模式，对indices进行排序。</li><li>true：表示填充模式，indices已被填充为代表每个专家选中的token索引，此时不对indices进行排序（暂不支持）。</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>permuteTokensOut</td>
      <td>输出</td>
      <td>根据indices进行扩展并排序过的tokens。</td>
      <td><ul><li>支持空Tensor。</li><li>要求是一个维度大于等于2的Tensor，第一维的大小根据numOutTokens确定：numOutTokens为0时为num_tokens * topK；numOutTokens大于0时为min(num_tokens * topK, numOutTokens)；numOutTokens小于0时为max(num_tokens * topK + numOutTokens, 0)。</li><li>除第一维外其余维度大小乘积与tokens除第一维外其余维度大小乘积相同。</li><li>数据类型同tokens。</li></ul></td>
      <td>FLOAT16、BFLOAT16、FLOAT32、INT8</td>
      <td>ND</td>
      <td>≥2</td>
      <td>不同设备型号支持情况不同，参见<a href="#约束说明">约束说明</a>。</td>
    </tr>
    <tr>
      <td>sortedIndicesOut</td>
      <td>输出</td>
      <td>permuteTokensOut和tokens的映射关系。</td>
      <td><ul><li>支持空Tensor。</li><li>要求是一个1D的Tensor，shape为(num_tokens*topK)。</li></ul></td>
      <td>INT32</td>
      <td>ND</td>
      <td>1</td>
      <td>不同设备型号支持情况不同，参见<a href="#约束说明">约束说明</a>。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：
  <table style="undefined;table-layout: fixed; width: 1180px">
    <colgroup>
      <col style="width: 250px">
      <col style="width: 130px">
      <col style="width: 800px">
    </colgroup>
    <thead>
      <tr>
        <th>返回值</th>
        <th>错误码</th>
        <th>描述</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>输入和输出的Tensor是空指针。</td>
      </tr>
      <tr>
        <td>ACLNN_ERR_PARAM_INVALID</td>
        <td>161002</td>
        <td>输入和输出的数据类型不在支持的范围内；在Ascend 950PR和Ascend 950DT系列产品上，tokens维度小于2、indices维度不是1D或2D、paddedMode为true，或indices与tokens首维不匹配时，也返回该错误码。</td>
      </tr>
      <tr>
        <td rowspan="3">ACLNN_ERR_INNER_TILING_ERROR</td>
        <td rowspan="3">561002</td>
        <td>tokens的shape维度小于2。</td>
      </tr>
      <tr>
        <td>indices的shape不为1D或2D，或者paddedMode为false时indices的shape第一维与tokens的第一维不相等。</td>
      </tr>
      <tr>
        <td>paddedMode为true。</td>
      </tr>
    </tbody>
  </table>

## aclnnMoeTokenPermute

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1180px">
    <colgroup>
      <col style="width: 250px">
      <col style="width: 130px">
      <col style="width: 800px">
    </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>workspace</td>
        <td>输入</td>
        <td>在Device侧申请的workspace内存地址。</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输入</td>
        <td>在Device侧申请的workspace大小，由第一段接口<code>aclnnMoeTokenPermuteGetWorkspaceSize</code>获取。</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>输入</td>
        <td>op执行器，包含了算子计算流程。</td>
      </tr>
      <tr>
        <td>stream</td>
        <td>输入</td>
        <td>指定执行任务的Stream。</td>
      </tr>
    </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 调用本接口时，`indices`必须为1D或2D；不满足时接口直接返回参数错误。
<!-- npu="950" id11 -->
- <term>Ascend 950PR&950DT系列产品</term>：`tokens`的shape维度小于2、`indices`的shape不为1D或2D或首维与`tokens`不匹配、`paddedMode`为true时，接口返回ACLNN_ERR_PARAM_INVALID（161002）。
<!-- end id11 -->
- 确定性计算：
  - aclnnMoeTokenPermute默认确定性实现。
<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT系列产品</term>：仅该产品支持INT8类型的`tokens`和`permuteTokensOut`，按非量化方式处理，且二者数据类型必须一致；INT8时`tokens`维度必须为2，不支持3维及以上。
<!-- end id7 -->
<!-- npu="950" id8 -->
- <term>Ascend 950PR&950DT系列产品</term>：当`tokens`数据类型为INT8时，`indices`表示expert ID，取值范围为`[0, 10240)`，最大值为`10239`，不支持`10240`。
<!-- end id8 -->
- 非连续Tensor的支持度根据不同设备型号有不同的限制：
<!-- npu="A3,910b" id9 -->
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：输入支持非连续Tensor，输出permuteTokensOut和sortedIndicesOut不支持非连续Tensor。
<!-- end id9 -->
<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT系列产品</term>：输入和输出均支持非连续Tensor。
<!-- end id10 -->

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```c++
#include "acl/acl.h"
#include "aclnnop/aclnn_moe_token_permute.h"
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
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}
int Init(int32_t deviceId, aclrtStream* stream) {
    // 固定写法，资源初始化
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
                    aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}
int main() {
    // 示例用途：演示通过两段式接口aclnnMoeTokenPermuteGetWorkspaceSize与aclnnMoeTokenPermute完成MoE的
    // token permute计算：根据indices将tokens广播并按专家索引排序。输入tokens（3行token，每行4个元素）与
    // indices（每个token对应2个专家索引，即topK=2），numOutTokens=0表示不删除token，paddedMode固定为
    // false；输出permuteTokensOut（shape为[6, 4]）与sortedIndicesOut（shape为[6]），运行后将打印
    // 两个输出的全部元素。
    // 1. 固定写法，device/stream初始化，参考acl对外接口列表
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. 构造输入与输出，需要根据API的接口定义构造
    std::vector<int64_t> tokensShape = {3, 4};
    std::vector<int64_t> indicesShape = {3, 2};
    std::vector<int64_t> permuteTokensOutShape = {6, 4};
    std::vector<int64_t> sortedIndicesOutShape = {6};
    void* tokensDeviceAddr = nullptr;
    void* indicesDeviceAddr = nullptr;
    void* permuteTokensOutDeviceAddr = nullptr;
    void* sortedIndicesOutDeviceAddr = nullptr;
    aclTensor* tokens = nullptr;
    aclTensor* indices = nullptr;
    // numOutTokens=0表示不删除token；paddedMode当前不支持true，固定为false
    int64_t numOutTokens = 0;
    bool paddedMode = false;

    aclTensor* permuteTokensOut = nullptr;
    aclTensor* sortedIndicesOut = nullptr;
    std::vector<float> tokensHostData = {0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2, 0.3, 0.3, 0.3, 0.3};
    std::vector<int> indicesHostData = {1, 2, 0, 1, 0, 2};
    // 输出Tensor的数据缓冲区，长度由输出shape计算得到
    std::vector<float> permuteTokensOutHostData(GetShapeSize(permuteTokensOutShape), 0);
    std::vector<int> sortedIndicesOutHostData(GetShapeSize(sortedIndicesOutShape), 0);
    // 创建输入tokens对应的aclTensor
    ret = CreateAclTensor(tokensHostData, tokensShape, &tokensDeviceAddr, aclDataType::ACL_FLOAT, &tokens);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indicesHostData, indicesShape, &indicesDeviceAddr, aclDataType::ACL_INT32, &indices);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建输出permuteTokensOut与sortedIndicesOut对应的aclTensor
    ret = CreateAclTensor(permuteTokensOutHostData, permuteTokensOutShape, &permuteTokensOutDeviceAddr, aclDataType::ACL_FLOAT, &permuteTokensOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sortedIndicesOutHostData, sortedIndicesOutShape, &sortedIndicesOutDeviceAddr, aclDataType::ACL_INT32, &sortedIndicesOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 3. 调用CANN算子库API，需要修改为具体的API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnMoeTokenPermute第一段接口
    ret = aclnnMoeTokenPermuteGetWorkspaceSize(tokens, indices, numOutTokens, paddedMode, permuteTokensOut,
                                               sortedIndicesOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeTokenPermuteGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // 调用aclnnMoeTokenPermute第二段接口
    ret = aclnnMoeTokenPermute(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeTokenPermute failed. ERROR: %d\n", ret); return ret);
    // 4. 固定写法，同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    auto permuteTokensSize = GetShapeSize(permuteTokensOutShape);
    std::vector<float> permuteTokensData(permuteTokensSize, 0);
    ret = aclrtMemcpy(permuteTokensData.data(), permuteTokensData.size() * sizeof(permuteTokensData[0]), permuteTokensOutDeviceAddr, permuteTokensSize * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < permuteTokensSize; i++) {
        LOG_PRINT("permuteTokensData[%ld] is: %f\n", i, permuteTokensData[i]);
    }
    auto sortedIndicesSize = GetShapeSize(sortedIndicesOutShape);
    std::vector<int> sortedIndicesData(sortedIndicesSize, 0);
    ret = aclrtMemcpy(sortedIndicesData.data(), sortedIndicesData.size() * sizeof(sortedIndicesData[0]), sortedIndicesOutDeviceAddr, sortedIndicesSize * sizeof(int32_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < sortedIndicesSize; i++) {
        LOG_PRINT("sortedIndicesData[%ld] is: %d\n", i, sortedIndicesData[i]);
    }
    // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
    aclDestroyTensor(tokens);
    aclDestroyTensor(indices);
    aclDestroyTensor(permuteTokensOut);
    aclDestroyTensor(sortedIndicesOut);

    // 7. 释放device资源，需要根据具体API的接口定义修改
    aclrtFree(tokensDeviceAddr);
    aclrtFree(indicesDeviceAddr);
    aclrtFree(permuteTokensOutDeviceAddr);
    aclrtFree(sortedIndicesOutDeviceAddr);
    if (workspaceSize > 0) {
      aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
