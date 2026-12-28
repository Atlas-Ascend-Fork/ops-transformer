# aclnnMoeGatingTopKV3

## 产品支持情况

<!-- npu="960" id8 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id8 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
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

- 接口功能：MoE计算中，对输入x做Sigmoid、SoftMax或者SqrtSoftplus计算，对计算结果分组进行排序，最后根据分组排序的结果选取前k个专家。支持两种模式：
  - **topK模式**：对normValue进行topK排序选择专家
  - **Hash模式**：根据inputIds从tid2eid映射表中获取预计算的专家索引，跳过排序步骤直接输出

- 相比[aclnnMoeGatingTopKV2](aclnnMoeGatingTopKV2.md)，本接口新增可选入参additionalBias和tokenMask，用于在topK模式下按token选择专家排序偏置。

- 计算公式：

    **topK模式：**

    **Step 1: 归一化**

    根据normType对输入x做归一化：

    $$
    normOut =
    \begin{cases}
        \text{SoftMax}(x),      & normType = 0 \\
        \text{Sigmoid}(x),      & normType = 1,3 \\
        \sqrt{\text{Softplus}(x)},     & normType = 2
    \end{cases}
    $$

    **Step 2: 按token选择排序偏置**

    设输入x的形状为 [T, E]，t为token索引，e为专家索引。同时传入 `additionalBias` 和 `tokenMask` 时，按下式计算专家排序分数。

    $$
    \mathrm{normValue}[t,e] =
    \begin{cases}
        \mathrm{normOut}[t,e] + \mathrm{additionalBias}[e], & \mathrm{tokenMask}[t] = \mathrm{true} \\
        \mathrm{normOut}[t,e] + \mathrm{biasOptional}[e], & \mathrm{tokenMask}[t] = \mathrm{false}
    \end{cases}
    $$

    掩码为true时，`additionalBias` 替代默认偏置 `biasOptional`。若两个新增输入中任意一个未传入，所有token均按false分支计算。若未传入 `biasOptional`，偏置按零处理。Hash模式跳过排序，直接从 `tid2eid` 获取专家索引。

    **Step 3: 分组筛选**（仅groupCount > 1时执行）

    将normValue按groupCount分组，根据groupSelectMode计算每组得分：

    $$
    groupedValue = Reshape(normValue,\ [T,\ groupCount,\ -1])
    $$

    $$
    groupScore = \begin{cases}
      ReduceMax(groupedValue,\ dim=-1), & groupSelectMode = 0 \\
      ReduceSum(topK(groupedValue,\ k=2,\ dim=-1),\ dim=-1), & groupSelectMode = 1
    \end{cases}
    $$

    选取得分最高的kGroup个组，将未选中组的对应位置置为 $-\infty$：

    $$
    groupIdx = topK(groupScore,\ k=kGroup).indices
    $$

    $$
    normValue = Reshape(Mask(groupedValue,\ groupIdx,\ fillValue=-\infty),\ [T,E])
    $$

    **Step 4: topK专家选择**

    对normValue取topK得到专家索引，这里只需要expertIdxOut：

    $$
    \mathrm{expertIdxOut}[t,:] = \mathrm{topK}(\mathrm{normValue}[t,:],\ k=k).\mathrm{indices}
    $$

    **Step 5: Renorm与缩放**

    对第t个token的第j个入选专家，从加偏置前的normOut中取出得分：

    $$
    \mathrm{gathered}[t,j] = \mathrm{normOut}[t,\mathrm{expertIdxOut}[t,j]]
    $$

    normType=1或2时始终做归一化；normType=0或3时由renorm控制是否归一化：

    $$
    if\ (normType = 1\ or\ normType = 2)\ or\ ((normType = 0\ or\ normType = 3)\ and\ renorm = 1):
    $$

    $$
    \quad yOut = \frac{gathered}{ReduceSum(gathered,\ dim=-1) + eps}
    $$

    否则 $yOut = gathered$

    最终输出：

    $$
    yOut = yOut \times routedScalingFactor
    $$

    例如，设 `groupCount=1`、`k=1`、`normType=0`、`renorm=0`、`routedScalingFactor=1`，且 `normOut[t]=[0.6, 0.4]`、`biasOptional=[0.1, 0]`、`additionalBias=[0, 0.3]`。掩码为true时，排序分数为 `[0.6, 0.7]`，选中专家1，输出权重为0.4。掩码为false时，排序分数为 `[0.7, 0.4]`，选中专家0，输出权重为0.6。

    **Step 6: 可选输出**

    若outFlag为True，第三个输出为normOut；当outFlag为False时，第三个输出为与x同形的占位张量，内容无效。

    **Hash模式：**

    当提供inputIds和tid2eid时，启用Hash模式：

    **Step 1: 归一化**

    根据normType对输入x做归一化（与topK模式相同）：

    $$
    normOut =
    \begin{cases}
        SoftMax(x),      & normType = 0 \\
        Sigmoid(x),      & normType = 1,3 \\
        \sqrt{Softplus(x)},     & normType = 2
    \end{cases}
    $$

    **Step 2: Hash索引查找**

    根据inputIds从tid2eid映射表获取专家索引：

    $$
    expertIdxOut = tid2eid[inputIds, :]
    $$

    其中tid2eid的shape为[numKeys, k]，inputIds的shape为[T]，每个inputIds值对应一行k个专家索引。

    **Step 3: Gather与缩放**

    根据expertIdxOut从normOut中取出对应的k个专家得分：

    $$
    gathered = normOut[expertIdxOut]
    $$

    normType=1或2时始终做归一化；normType=0或3时由renorm控制是否归一化：

    $$
    if\ (normType = 1\ or\ normType = 2)\ or\ ((normType = 0\ or\ normType = 3)\ and\ renorm = 1):
    $$

    $$
    \quad yOut = \frac{gathered}{ReduceSum(gathered,\ dim=-1) + eps}
    $$

    否则 $yOut = gathered$

    最终输出：

    $$
    yOut = yOut \times routedScalingFactor
    $$

## 函数原型

每个算子分为两段式接口，必须先调用“aclnnMoeGatingTopKV3GetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnMoeGatingTopKV3”接口执行计算。

```Cpp
aclnnStatus aclnnMoeGatingTopKV3GetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *biasOptional,
  const aclTensor *inputIdsOptional,
  const aclTensor *tid2eidOptional,
  const aclTensor *additionalBias,
  const aclTensor *tokenMask,
  int64_t          k,
  int64_t          kGroup,
  int64_t          groupCount,
  int64_t          groupSelectMode,
  int64_t          renorm,
  int64_t          normType,
  bool             outFlag,
  double           routedScalingFactor,
  double           eps,
  const aclTensor *yOut,
  const aclTensor *expertIdxOut,
  const aclTensor *outOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnMoeGatingTopKV3(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnMoeGatingTopKV3GetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1494px"><colgroup>
  <col style="width: 146px">
  <col style="width: 110px">
  <col style="width: 301px">
  <col style="width: 219px">
  <col style="width: 328px">
  <col style="width: 101px">
  <col style="width: 143px">
  <col style="width: 146px">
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
      <td>x</td>
      <td>输入</td>
      <td>待计算入参，对应公式中的x。</td>
      <td>无</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>biasOptional</td>
      <td>输入</td>
      <td>可选专家排序偏置，对应公式中的biasOptional。未传入时偏置按零处理。</td>
      <td>数据类型与x需要保持一致，shape值与x最后一维相等。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>inputIdsOptional</td>
      <td>输入</td>
      <td>Hash模式的输入索引，用于从tid2eid中查找专家索引。对应公式中的inputIds。</td>
      <td>shape为[T]，与x的第一维相等。仅在Hash模式时需要。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>tid2eidOptional</td>
      <td>输入</td>
      <td>Hash映射表，存储预计算的专家索引。对应公式中的tid2eid。</td>
      <td>shape为[numKeys, k]，其中numKeys为映射表行数，k与参数k相等。仅在Hash模式时需要。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>additionalBias</td>
      <td>可选输入</td>
      <td>可选专家偏置。掩码为true的行使用该偏置进行专家排序。</td>
      <td>shape为[E]，与x的最后一维相等；数据类型与x相同。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>tokenMask</td>
      <td>可选输入</td>
      <td>可选token掩码。每个元素对应x的一行。</td>
      <td>shape为[T]，与x的第一维相等。</td>
      <td>BOOL</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>k</td>
      <td>输入</td>
      <td>topK的k值，对应公式中的k。</td>
      <td>无</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>kGroup</td>
      <td>输入</td>
      <td>分组排序后取的group个数，对应公式中的kGroup。</td>
      <td>无</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>groupCount</td>
      <td>输入</td>
      <td>分组的总个数，对应公式中的groupCount。</td>
      <td>无</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>groupSelectMode</td>
      <td>输入</td>
      <td>分组排序方式。</td>
      <td>无</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>renorm</td>
      <td>输入</td>
      <td>renorm标记。</td>
      <td>无</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>normType</td>
      <td>输入</td>
      <td>norm函数类型。</td>
      <td>无</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outFlag</td>
      <td>输入</td>
      <td>表示是否输出norm操作结果。</td>
      <td>无</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>routedScalingFactor</td>
      <td>输入</td>
      <td>计算yOut使用的routedScalingFactor系数，对应公式中的routedScalingFactor。</td>
      <td>无</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>eps</td>
      <td>输入</td>
      <td>用于计算yOut使用的eps系数，对应公式中的eps。</td>
      <td>无</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut</td>
      <td>输出</td>
      <td>对x做norm、分组排序topK后计算的结果，对应公式中的yOut。</td>
      <td>数据类型与x需要保持一致。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertIdxOut</td>
      <td>输出</td>
      <td>对x做norm、分组排序topK后的索引，对应公式中的expertIdxOut。</td>
      <td>shape要求与yOut一致。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outOut</td>
      <td>输出</td>
      <td>norm计算的输出结果，对应公式中的normOut。</td>
      <td>shape要求与x保持一致。</td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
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
  </tbody>
  </table>

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
  <col style="width: 319px">
  <col style="width: 144px">
  <col style="width: 671px">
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
      <td>计算输入和计算输出是空指针。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>输入或输出的数据类型不在支持的范围内。<br />additionalBias或tokenMask的shape不符合要求。<br />当前平台不支持本接口。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>
      x的shape不满足要求。<br />
      x和biasOptional的shape不匹配。<br />
      k的大小不在1到x_shape[-1] / groupCount * kGroup之间。<br />
      kGroup的大小不在1到groupCount之间。<br />
      每个group的专家数按32对齐之后的总数超过2048。<br />
      计算输入参数的值不满足要求。<br />
      Hash模式下k超过64。<br />
      Hash模式下tid2eid的shape不匹配。<br />
      Hash模式下inputIds的shape不匹配。<br />
      Hash模式下不支持非简化路径。<br />
      </td>
    </tr>
  </tbody></table>

## aclnnMoeGatingTopKV3

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnMoeGatingTopKV3GetWorkspaceSize获取。</td>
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

  返回aclnnStatus状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

* 确定性计算：
  - aclnnMoeGatingTopKV3默认确定性实现。

* 输入shape限制：
    * x最后一维（即专家数）要求不大于2048。
* 输入值域限制：
    * 要求1 <= k <= x_shape[-1] / groupCount * kGroup。
    * 要求1 <= kGroup <= groupCount，并且kGroup * x_shape[-1] / groupCount的值要大于等于k。
    * 要求groupCount > 0，x_shape[-1]能够被groupCount整除且整除后的结果大于groupSelectMode，并且整除的结果按照32个数对齐后乘groupCount的结果不大于2048。
* 其他限制：
    * groupSelectMode取值0和1，0表示使用最大值对group进行排序，1表示使用topK2的sum值对group进行排序。
    * normType取值范围和含义：0表示使用Softmax函数，1表示使用Sigmoid函数并做renorm，2表示使用SqrtSoftplus函数并做renorm，3表示使用Sigmoid函数，且由renorm控制是否对选中专家的得分归一化（renorm=0表示不做renorm，renorm=1表示做renorm）。
    * renorm参数与normType取值的关系：当normType为0或3时renorm参数生效，0表示不做renorm，1表示做renorm；normType取值为1或2时renorm参数无效，并始终做renorm。
    * outFlag取值true和false。true表示输出有效结果，false表示不输出有效结果，第三个输出为与x同形的占位张量，内容无效。
    * 两个新增入参均可传nullptr。只传入其中一个时，全部token使用biasOptional；biasOptional为空时偏置按零处理。选中的偏置仅参与专家排序，输出权重和激活结果取自加偏置前的分数。
* Batch一致性：aclnnMoeGatingTopKV3默认非Batch一致性实现，不支持通过aclrtSetSysParamOpt开启Batch一致性。
* **Hash模式限制**：
    * 专家索引由映射表决定，两个新增入参不改变Hash模式的输出。
    * Hash模式需同时提供inputIdsOptional和tid2eidOptional，否则为topK模式。
    * Hash模式仅支持简化路径（kGroup == groupCount或groupCount == E），其中E为x最后一维的专家数。
    * Hash模式下k要求不大于64。
    * tid2eid的shape必须为[numKeys, k]，其中numKeys为映射表总行数，k与参数k相等。
    * inputIds的shape必须为[T]，与x的第一维相等。
    * inputIds中的每个值应在[0, numKeys-1]范围内。
    * tid2eid中的每个值应在[0, x_shape[-1]-1]范围内，即合法的专家索引。
    * inputIdsOptional和tid2eidOptional的数据类型支持INT32和INT64的组合。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```Cpp
#include "acl/acl.h"
#include "aclnnop/aclnn_moe_gating_top_k_v3.h"
#include <iostream>
#include <vector>
#include <random>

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

std::vector<float> GenerateRandomFloats(int64_t count) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(0.0f, 10.0f);

    std::vector<float> result(count);
    for (auto& num : result) {
        num = dist(gen);
    }
    return result;
}
int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法，资源初始化
  auto  ret = aclInit(nullptr);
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
  // 1.（固定写法）device/stream初始化,参考AscendCL对外接口列表
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  // check根据自己的需要处理
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  std::vector<int64_t> inputShape = {3, 256};
  std::vector<int64_t> biasShape = {256};
  std::vector<int64_t> tokenMaskShape = {3};
  std::vector<int64_t> additionalBiasShape = {256};
  std::vector<int64_t> outShape = {3, 2};
  std::vector<int64_t> expertIdOutShape = {3, 2};
  std::vector<int64_t> normOutShape = {3, 256};

  void* inputAddr = nullptr;
  void* biasAddr = nullptr;
  void* tokenMaskAddr = nullptr;
  void* additionalBiasAddr = nullptr;
  void* outAddr = nullptr;
  void* expertIdOutAddr = nullptr;
  void* normOutAddr = nullptr;

  aclTensor* input = nullptr;
  aclTensor* bias = nullptr;
  aclTensor* tokenMask = nullptr;
  aclTensor* additionalBias = nullptr;
  aclTensor* out = nullptr;
  aclTensor* expertIdOut = nullptr;
  aclTensor* normOut = nullptr;

  std::vector<float> inputHostData = GenerateRandomFloats(GetShapeSize(inputShape));
  std::vector<float> biasHostData = GenerateRandomFloats(GetShapeSize(biasShape));
  std::vector<uint8_t> tokenMaskHostData = {0, 1, 0};
  std::vector<float> additionalBiasHostData = GenerateRandomFloats(GetShapeSize(additionalBiasShape));
  std::vector<float> outHostData(GetShapeSize(outShape));
  std::vector<int32_t> expertIdOutHostData(GetShapeSize(expertIdOutShape));
  std::vector<float> normOutHostData(GetShapeSize(normOutShape));

  // 创建input aclTensor
  ret = CreateAclTensor(inputHostData, inputShape, &inputAddr, aclDataType::ACL_FLOAT, &input);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建bias aclTensor
  ret = CreateAclTensor(biasHostData, biasShape, &biasAddr, aclDataType::ACL_FLOAT, &bias);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建tokenMask aclTensor
  ret = CreateAclTensor(tokenMaskHostData, tokenMaskShape, &tokenMaskAddr, aclDataType::ACL_BOOL, &tokenMask);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建additionalBias aclTensor
  ret = CreateAclTensor(additionalBiasHostData, additionalBiasShape, &additionalBiasAddr, aclDataType::ACL_FLOAT, &additionalBias);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建out aclTensor
  ret = CreateAclTensor(outHostData, outShape, &outAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建expertIdOut aclTensor
  ret = CreateAclTensor(expertIdOutHostData, expertIdOutShape, &expertIdOutAddr, aclDataType::ACL_INT32, &expertIdOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 创建normOut aclTensor
  ret = CreateAclTensor(normOutHostData, normOutShape, &normOutAddr, aclDataType::ACL_FLOAT, &normOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3.调用CANN算子库API，需要修改为具体的算子接口
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  // 调用aclnnMoeGatingTopKV3第一段接口
  ret = aclnnMoeGatingTopKV3GetWorkspaceSize(input, bias, nullptr, nullptr, additionalBias, tokenMask, 2, 1, 1, 1, 0, 1, false, 1.0, 1e-20, out, expertIdOut, normOut, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeGatingTopKV3GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
  }
  // 调用aclnnMoeGatingTopKV3第二段接口
  ret = aclnnMoeGatingTopKV3(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeGatingTopKV3 failed. ERROR: %d\n", ret); return ret);

  // 4.（固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 获取输出的值，将device侧内存上的结果拷贝至Host侧，需要根据具体API的接口定义修改
  auto size = GetShapeSize(outShape);
  std::vector<float> resultData(size, 0.0f);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                    outAddr, size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
  aclDestroyTensor(input);
  aclDestroyTensor(bias);
  aclDestroyTensor(tokenMask);
  aclDestroyTensor(additionalBias);
  aclDestroyTensor(out);
  aclDestroyTensor(expertIdOut);
  aclDestroyTensor(normOut);

  // 7. 释放device资源，需要根据具体API的接口定义修改
  aclrtFree(inputAddr);
  aclrtFree(biasAddr);
  aclrtFree(tokenMaskAddr);
  aclrtFree(additionalBiasAddr);
  aclrtFree(outAddr);
  aclrtFree(normOutAddr);
  aclrtFree(expertIdOutAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
