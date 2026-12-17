# aclnnNa3dVarlen

## 产品支持情况

| 产品 | 是否支持 |
| :-- | :--: |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | 未验证（仅编译通过） |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> | √ |

## 功能说明

该接口实现 packed 变长 3D 邻域注意力（Neighborhood Attention）的前向计算。
每个 packed 样本是各自独立的 `(T_i, H_i, W_i)` 网格，样本沿 dim0 首尾相接打包成
`[N_total, Heads, Dim]`，样本之间互不影响。

对每个样本、每个 head、每个 query 位置，邻域是三个轴窗口的笛卡尔积：

$$
s_{q,j}=\text{scale}\cdot Q_qK_j^{T},\qquad
O_q=\sum_{j\in\mathcal{N}(q)}\operatorname{Softmax}(s_q)_jV_j
$$

其中 $\mathcal{N}(q)$ 由每轴窗口决定，有效窗口 `k_eff = min(k_axis, L_axis)`：
causal 轴取左锚定前缀 `[max(q-(k_eff-1), 0), q]`（左边界不足的邻居被排除，等价于以
-inf 掩掉）；非 causal 轴的窗口在边界处内移，保证每个网格内 query 恰好 `k_eff`
个邻居，`k_axis >= L_axis` 时退化为整轴。

接口语义与视频 VAE 中的 3D 邻域注意力一致，典型 `heads × dim` 为
4×64 / 8×128 / 16×128（对应视频 VAE 的三个 stage）。

## 函数原型

接口采用两段式调用。先调用 `aclnnNa3dVarlenGetWorkspaceSize` 获取 workspace 大小和
执行器，再调用 `aclnnNa3dVarlen` 执行。

```cpp
aclnnStatus aclnnNa3dVarlenGetWorkspaceSize(
    const aclTensor   *query,
    const aclTensor   *key,
    const aclTensor   *value,
    const aclIntArray *sampleShapesOptional,
    const aclIntArray *kernelSizeOptional,
    const aclBoolArray *isCausalOptional,
    double             scale,
    const aclTensor   *out,
    uint64_t          *workspaceSize,
    aclOpExecutor    **executor);

aclnnStatus aclnnNa3dVarlen(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

## aclnnNa3dVarlenGetWorkspaceSize

### 参数说明

| 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度（shape） | 非连续 Tensor |
| -- | -- | -- | -- | -- | -- | -- | -- |
| query（const aclTensor*） | 输入 | Query，对应公式中的 Q。 | 与 key/value/out 的 shape、dtype 一致。 | FLOAT16、BFLOAT16 | ND | 3D `[N_total, Heads, Dim]` | √ |
| key（const aclTensor*） | 输入 | Key，对应公式中的 K。 | 约束同 query。 | 与 query 一致 | ND | 与 query 一致 | √ |
| value（const aclTensor*） | 输入 | Value，对应公式中的 V。 | 约束同 query。 | 与 query 一致 | ND | 与 query 一致 | √ |
| sampleShapesOptional（const aclIntArray*） | 输入 | 每个样本的网格 `(T_i, H_i, W_i)`。 | 长度必须是 `3*S`，`1 <= S <= 64`；各样本 `T_i*H_i*W_i` 之和必须等于 `N_total`。 | INT64 | - | `3*S` | - |
| kernelSizeOptional（const aclIntArray*） | 输入 | 共享窗口 `(kt, kh, kw)`。 | 长度必须为 3，各分量 ≥ 1，且 `kt*kh*kw <= 1024`。 | INT64 | - | 3 | - |
| isCausalOptional（const aclBoolArray*） | 输入 | 按轴的 causal 标记 `(causal_t, causal_h, causal_w)`。 | 长度必须为 3。 | BOOL | - | 3 | - |
| scale（double） | 输入 | 注意力缩放系数。 | `<= 0` 时按 `1/sqrt(Dim)` 处理。 | DOUBLE | - | - | - |
| out（const aclTensor*） | 输出 | Attention 结果。 | shape、dtype 与 query 一致。 | 与 query 一致 | ND | 与 query 一致 | - |
| workspaceSize（uint64_t*） | 输出 | Device workspace 字节数。 | 由接口写入。 | UINT64 | - | - | - |
| executor（aclOpExecutor**） | 输出 | 算子执行器。 | 由接口创建，传给第二段接口。 | - | - | - | - |

### 返回值

返回 `aclnnStatus`。

| 返回值 | 错误码 | 描述 |
| -- | -- | -- |
| ACLNN_SUCCESS | 0 | 成功。 |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | 必选参数为空的指针，或执行器创建失败（例如算子包与当前 SoC 不匹配）。 |
| ACLNN_ERR_INNER_NOT_SUPPORTED | 561002 | host tiling 判定该配置不支持：dtype 不是 FLOAT16/BFLOAT16、`Heads × Dim` 不在 4×64 / 8×128 / 16×128 之内、样本数或窗口超限、`N_total × Heads × Dim` 超过 2^31-1 等。 |

## aclnnNa3dVarlen

### 参数说明

| 参数名 | 输入/输出 | 描述 | 使用说明 | 数据类型 | 数据格式 | 维度（shape） | 非连续 Tensor |
| -- | -- | -- | -- | -- | -- | -- | -- |
| workspace（void*） | 输入 | Device workspace 地址。 | workspaceSize 大于 0 时不能为空。 | - | - | - | - |
| workspaceSize（uint64_t） | 输入 | workspace 字节数。 | 使用第一段接口返回值。 | UINT64 | - | - | - |
| executor（aclOpExecutor*） | 输入 | 算子执行器。 | 使用第一段接口返回值。 | - | - | - | - |
| stream（aclrtStream） | 输入 | 执行流。 | 算子在该流上异步执行。 | - | - | - | - |

### 返回值

返回 `aclnnStatus`；`ACLNN_SUCCESS` 表示成功，其余返回值表示执行失败。

## 约束说明

- `query/key/value/out` 均为三维 ND Tensor，shape 和 dtype 完全一致，`N_total`、`Heads`、
  `Dim` 均大于 0。
- dtype 仅支持 FLOAT16 / BFLOAT16。**不支持 FLOAT32**：融合 CV 路径的 copy-out 以 512B
  line 为单位、按 `Heads/rowBytes` 成批写出，要求 `Dim × sizeof(dtype)` ∈ {128, 256}，
  只有两字节 dtype 满足该不变量。
- `Heads × Dim` 仅支持 4×64、8×128、16×128 三档（与 kernel 的 512B line 假设绑定）。
- 每次调用的样本数 `S` 取 1 ~ 64；`T_i*H_i*W_i` 之和必须等于 `N_total`；
  `N_total × Heads × Dim <= 2^31-1`（kernel 内部使用 int32 GM 偏移）。
- 窗口各分量 ≥ 1 且 `kt*kh*kw <= 1024`；窗口大于某轴长度时该轴退化为整轴（`k_eff` 语义），
  不视为参数错误。
- **两段式契约**：executor 状态会被本次 launch 消费，每次 launch 前都必须重新调用
  `GetWorkspaceSize`。
- **workspace** 按调用形状动态计算，主要项是 K/V 的转置 scratch
  （`2 × N_total × Heads × Dim × sizeof(dtype)`）加按档位分配的缓冲；stage0 单发
  `(40,208,120)`（bf16、998,400 token）约 1032 MiB。长序列建议按 slab 切分调用
  （可按时间帧切 slab 分次调用）。
- 当前真机验收环境为 Atlas A2（910B2C）、CANN 9.2.0。

## 调用示例

完整可运行示例见
[`examples/test_aclnn_na3d_varlen.cpp`](../examples/test_aclnn_na3d_varlen.cpp)
（内置 CPU 参考实现自检）。核心调用顺序如下：

```cpp
const int64_t sampleShapesData[3] = {gridT, gridH, gridW};   // 单样本 (T,H,W)
const int64_t kernelData[3]       = {kt, kh, kw};
const bool    causalData[3]       = {causalT, causalH, causalW};

aclIntArray  *sampleShapes = aclCreateIntArray(sampleShapesData, 3);
aclIntArray  *kernelSize   = aclCreateIntArray(kernelData, 3);
aclBoolArray *isCausal     = aclCreateBoolArray(causalData, 3);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnStatus ret = aclnnNa3dVarlenGetWorkspaceSize(
    query, key, value, sampleShapes, kernelSize, isCausal,
    scale, out, &workspaceSize, &executor);
aclDestroyIntArray(sampleShapes);
aclDestroyIntArray(kernelSize);
aclDestroyBoolArray(isCausal);
if (ret != ACLNN_SUCCESS) {
    return ret;
}

void *workspace = nullptr;
if (workspaceSize > 0) {
    const aclError allocRet = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (allocRet != ACL_SUCCESS) {
        return allocRet;
    }
}
ret = aclnnNa3dVarlen(workspace, workspaceSize, executor, stream);
if (ret != ACLNN_SUCCESS) {
    return ret;
}
const aclError syncRet = aclrtSynchronizeStream(stream);
aclrtFree(workspace);
if (syncRet != ACL_SUCCESS) {
    return syncRet;
}
```
