# aclnnGenPositionIdsFromMask

## 产品支持情况

- <term>Ascend 950PR&950DT系列产品</term>：不支持
- <term>Atlas A3系列产品</term>：√
- <term>Atlas A2系列产品</term>：√
- <term>Atlas 200I/500 A2推理产品</term>：×
- <term>Atlas推理系列产品</term>：×
- <term>Atlas训练系列产品</term>：×

## 功能说明

- 接口功能：根据注意力掩码 `attentionMask` 生成位置索引 `positionIds`。用于变长序列打包（packing）等场景下，为每个有效token恢复其在序列中从0开始的位置编号，padding位置填充 `paddingFillValue` 指定的值。语义对齐HuggingFace的 `prepare_inputs_for_generation`。

- 计算逻辑：对 `attentionMask` 的每一行（每个Batch），沿序列维计算前缀和后减1得到有效token的递增位置编号，padding位置替换为填充值。等价表达：

  ```python
  c = cumsum(mask, axis=-1)
  p = c - 1
  p[mask == 0] = paddingFillValue
  ```

  即掩码值为1的位置输出该token的位置索引（从0开始递增）；掩码值为0的位置输出 `paddingFillValue`。

- 示例：输入 `attentionMask = [0, 0, 1, 1, 1, 1]`，`paddingFillValue = 1`，输出 `positionIds = [1, 1, 0, 1, 2, 3]`。

## 函数原型

每个算子分为两段式接口，必须先调用 `aclnnGenPositionIdsFromMaskGetWorkspaceSize` 接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用 `aclnnGenPositionIdsFromMask` 接口执行计算。

```cpp
aclnnStatus aclnnGenPositionIdsFromMaskGetWorkspaceSize(
    const aclTensor  *attentionMask,
    int64_t           paddingFillValue,
    aclTensor        *positionIds,
    uint64_t         *workspaceSize,
    aclOpExecutor   **executor)

aclnnStatus aclnnGenPositionIdsFromMask(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    aclrtStream       stream)
```

## aclnnGenPositionIdsFromMaskGetWorkspaceSize

### 参数说明

| 参数名           | 输入/输出 | 描述                                        | 使用说明                                                     | 数据类型           | 数据格式 | 维度(shape) | 非连续Tensor |
| ---------------- | --------- | ------------------------------------------- | ------------------------------------------------------------ | ------------------ | -------- | ----------- | ------------ |
| attentionMask    | 输入      | 注意力掩码，对应计算逻辑中的输入mask。      | 不支持空Tensor。取值为0或1（BOOL对应False/True）。      | INT32、INT64、BOOL | ND       | [B, S]      | √            |
| paddingFillValue | 输入      | padding位置（掩码值为0）在输出中的填充值。 | 默认值为1。                                                 | INT64              | -        | -           | -            |
| positionIds      | 输出      | 生成的位置索引，对应计算逻辑中的输出。       | 不支持空Tensor。shape与attentionMask一致，数据类型固定为INT64。 | INT64              | ND       | [B, S]      | ×            |
| workspaceSize    | 输出      | 返回需要在Device侧申请的workspace大小。  | -                                                            | -                  | -        | -           | -            |
| executor         | 输出      | 返回op执行器，包含了算子计算流程。         | -                                                            | -                  | -        | -           | -            |

### 返回值

aclnnStatus：返回状态码，具体参见aclnn返回码。

第一段接口完成入参校验，出现以下场景时报错：

| 返回值                  | 错误码 | 描述                                                                                     |
| ----------------------- | ------ | ---------------------------------------------------------------------------------------- |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | attentionMask、positionIds存在空指针。                                                  |
| ACLNN_ERR_PARAM_INVALID | 161002 | attentionMask的数据类型不在支持范围内；或attentionMask的shape维度不为2；或B、S不大于0。 |

## aclnnGenPositionIdsFromMask

### 参数说明

| 参数名        | 输入/输出 | 描述                                                    |
| ------------- | --------- | ------------------------------------------------------- |
| workspace     | 输入      | 在Device侧申请的workspace内存地址。                 |
| workspaceSize | 输入      | 在Device侧申请的workspace大小，由第一段接口获取。   |
| executor      | 输入      | op执行器，包含了算子计算流程。                          |
| stream        | 输入      | 指定执行任务的Stream。                                  |

### 返回值

aclnnStatus：返回状态码，具体参见aclnn返回码。

## 约束说明

- aclnnGenPositionIdsFromMask默认确定性实现。
- 输入 `attentionMask` 仅支持二维 [B, S]，且B、S均需大于0。
- 输出 `positionIds` 数据类型固定为INT64，不随输入数据类型变化，shape与输入一致。
- 输入 `attentionMask` 取值应为0或1（BOOL类型对应False/True）；非0/1 的其他取值行为未定义。

## 调用示例

编译与运行方法请参考编译与运行样例。完整示例见 [test_aclnn_gen_position_ids_from_mask.cpp](../examples/test_aclnn_gen_position_ids_from_mask.cpp)，该示例覆盖int32/int64/bool三种输入类型与左/右/中间padding、全0、全1、单元素、多行等多种掩码模式，并内置host golden逐位比对。
