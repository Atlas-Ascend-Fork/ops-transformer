# aclnnSlidingTileAttention

## 产品支持情况

| 产品 | 是否支持 |
| :-- | :--: |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | 未验证 |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> | √ |

## 功能说明

该接口实现FastVideo Sliding Tile Attention。图像query访问本head三维滑动窗口
内的图像KV和全部有效文本KV；文本区query访问全部图像KV和有效文本KV。
输入输出布局为BNSD，内部使用FLOAT32完成score、online softmax和输出累加。

$$
O_i=\operatorname{Softmax}\left(\frac{Q_iK_{\mathcal{V}(i)}^T}{\sqrt D}\right)
V_{\mathcal{V}(i)}
$$

## 函数原型

接口采用两段式调用。先调用 `aclnnSlidingTileAttentionGetWorkspaceSize` 获取
workspace大小和执行器，再调用 `aclnnSlidingTileAttention` 执行。

```cpp
aclnnStatus aclnnSlidingTileAttentionGetWorkspaceSize(
    const aclTensor          *query,
    const aclTensor          *key,
    const aclTensor          *value,
    aclTensor                *output,
    const aclIntArray *const *windowSize,
    uint64_t                  windowSizeLen,
    int64_t                   textLength,
    bool                      hasText,
    const char               *seqShape,
    uint64_t                 *workspaceSize,
    aclOpExecutor           **executor);

aclnnStatus aclnnSlidingTileAttention(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

## aclnnSlidingTileAttentionGetWorkspaceSize

### 参数说明

| 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度（shape） | 非连续Tensor |
| -- | -- | -- | -- | -- | -- | -- | -- |
| query（const aclTensor*） | 输入 | Query，对应公式中的Q。 | 与key/value/output的shape、dtype一致；`1 <= D <= 128`。 | FLOAT16、BFLOAT16 | ND（BNSD） | 4D `[B,N,S,D]` | √ |
| key（const aclTensor*） | 输入 | Key，对应公式中的K。 | 约束同query。 | 与query一致 | ND（BNSD） | 与query一致 | √ |
| value（const aclTensor*） | 输入 | Value，对应公式中的V。 | 约束同query。 | 与query一致 | ND（BNSD） | 与query一致 | √ |
| output（aclTensor*） | 输出 | Attention输出。 | shape、dtype与query一致。 | 与query一致 | ND（BNSD） | 与query一致 | - |
| windowSize（const aclIntArray* const*） | 输入 | 三维窗口数组。 | 每项恰含3个正整数（tile数），顺序为 `(Kt,Kh,Kw)`；与FastVideo一致，偶数值实际覆盖 `k+1` 个tile。 | INT64 | - | `windowSizeLen × 3` | - |
| windowSizeLen（uint64_t） | 输入 | `windowSize` 的项数。 | 取1时广播到所有head；否则必须等于N。 | UINT64 | - | - | - |
| textLength（int64_t） | 输入 | 有效文本KV数。 | `hasText=true` 时范围 `[0,384]`；false时按0处理。 | INT64 | - | - | - |
| hasText（bool） | 输入 | 是否存在文本区。 | true时S可包含最多384个文本预留槽。 | BOOL | - | - | - |
| seqShape（const char*） | 输入 | 图像三维画布。 | `"TxHxW"`，`T/H/W` 在 `[1,200]` 内且分别能被6、8、8 整除；ATK用例的 `"1"/"2"/"3"` 表示 `"30x48x80"/"36x48x48"/"18x48x80"`。 | STRING | - | - | - |
| workspaceSize（uint64_t*） | 输出 | Device workspace字节数。 | 由接口写入。 | UINT64 | - | - | - |
| executor（aclOpExecutor**） | 输出 | 算子执行器。 | 由接口创建，传给第二段接口。 | - | - | - | - |

### 返回值

返回 `aclnnStatus`。

| 返回值 | 错误码 | 描述 |
| -- | -- | -- |
| ACLNN_SUCCESS | 0 | 成功。 |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | query/key/value/output/windowSize/seqShape/workspaceSize/executor中存在空指针，或窗口项为空。 |
| ACLNN_ERR_PARAM_INVALID | 161002 | dtype、format、shape、窗口、文本长度或seqShape不满足约束（包括seqShape格式错误、T/H/W超出 `[1,200]` 或不能被6、8、8 整除，以及 `D > 128`）。 |

## aclnnSlidingTileAttention

### 参数说明

| 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度（shape） | 非连续Tensor |
| -- | -- | -- | -- | -- | -- | -- | -- |
| workspace（void*） | 输入 | Device workspace地址。 | 当workspaceSize大于0时不能为空。 | - | - | - | - |
| workspaceSize（uint64_t） | 输入 | workspace字节数。 | 使用第一段接口返回值。 | UINT64 | - | - | - |
| executor（aclOpExecutor*） | 输入 | 算子执行器。 | 使用第一段接口返回值。 | - | - | - | - |
| stream（aclrtStream） | 输入 | 执行流。 | 算子在该流上异步执行。 | - | - | - | - |

### 返回值

返回 `aclnnStatus`；`ACLNN_SUCCESS` 表示成功，其余返回值表示执行失败。

## 约束说明

- query/key/value/output的 `B/N/S/D` 均大于0，shape和dtype完全一致；`D <= 128`，`B`、`N` 仅受
  device内存限制。
- 图像tile固定为 `(6,8,8)`，每个tile含384个token。`seqShape` 为 `"TxHxW"`（分隔符 `x`、`X` 或 `×`），
  `T/H/W` 为 `[1,200]` 内的十进制整数，`T` 能被6整除、`H/W` 能被8整除；图像token数为 `T*H*W`。
- `hasText=false` 时，S等于 `seqShape` 对应图像token数。
- `hasText=true` 时：
  `imageSeqLen + textLength <= S <= imageSeqLen + 384`。图像区后的前
  `textLength` 个位置参与KV attention，剩余位置仅作为query输出。
- window的每个维度必须为正整数（tile数）；窗口以query tile为中心、每侧 `k/2` 个tile（偶数值覆盖 `k+1` 个tile），大于tile grid的部分按grid截断。
- 接口默认使用确定性实现，不提供关闭或切换确定性计算的选项。
- 当前真机验收环境为Atlas A2、CANN 9.0.0。

## 调用示例

完整可运行示例见
[`examples/test_aclnn_sliding_tile_attention.cpp`](../examples/test_aclnn_sliding_tile_attention.cpp)。
核心调用顺序如下：

```cpp
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;

aclnnStatus ret = aclnnSlidingTileAttentionGetWorkspaceSize(
    query, key, value, output, windows, windowSizeLen,
    textLength, hasText, seqShape, &workspaceSize, &executor);
if (ret != ACLNN_SUCCESS) {
    return ret;
}

void *workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
ret = aclnnSlidingTileAttention(workspace, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);
aclrtFree(workspace);
```
