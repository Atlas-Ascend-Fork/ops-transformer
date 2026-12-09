# aclnnMatmulSwiglu

## 产品支持情况

（对应op_def注册的 `ascend910b` / `ascend910_93`。）

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
<!-- end id1 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910b" id6 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id6 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id2 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910" id3 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id3 -->

## 功能说明

- **算子功能**：融合 `gate_proj + up_proj + SiLU + Mul`（SwiGLU门控MLP前向）。
- **计算公式**：

  令 `[gate | up] = x @ weight (+ bias)`，沿最后一维对半切分，则

  ```
  y = SiLU(gate) * up,   SiLU(g) = g * sigmoid(g) = g / (1 + e^{-g})
  ```

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|--------|----------------|------|----------|----------|
| x | 输入 | 激活，形状 `[M, K]` | FLOAT16、BFLOAT16、FLOAT32 | ND |
| weight | 输入 | 打包权重 `[K, 2N]`（前N列gate，后N列up）。`transposeWeight=true` 时为 `[2N, K]` | 同x | ND |
| bias | 输入（可选） | 偏置 `[2N]`。原型可选，但自动生成的aclnn接口会非空校验，无偏置时传全0张量 | FLOAT32（固定，在cube内以fp32累加，不随x变化） | ND |
| transposeWeight | 属性 | weight是否转置，默认false | BOOL | - |
| y | 输出 | 结果 `[M, N]` | 同x | ND |

## 接口原型

两段式接口：先调用 `aclnnMatmulSwigluGetWorkspaceSize` 获取workspace大小与执行器，再调用 `aclnnMatmulSwiglu` 执行。

> **bias不能传nullptr**：本算子无手写 `op_api` L2实现，`aclnn` 接口由opbuild自动生成，
> 其 `GetWorkspaceSize` 会对 `bias` 做非空校验，传 `nullptr` 会返回 `161001 (ACLNN_ERR_PARAM_NULLPTR)`。
> 不需要偏置时请传入一个形状为 `[2N]`、值全0的bias张量。参数顺序为：输入 → 属性 → 输出。

```cpp
aclnnStatus aclnnMatmulSwigluGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* weight,
    const aclTensor* bias,        // 不能为 nullptr; 无偏置时传全 0 的 [2N] 张量
    bool             transposeWeight,
    const aclTensor* out,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor);

aclnnStatus aclnnMatmulSwiglu(
    void*           workspace,
    uint64_t        workspaceSize,
    aclOpExecutor*  executor,
    aclrtStream     stream);
```

## 约束说明

- `weight` 的 `2N` 维必须能被2整除。
- `x` 的最后一维 `K` 必须与 `weight` 的 `K` 维一致。
- 中间结果以FLOAT32累加；FLOAT32输入下matmul精度模式由tiling决定，必要时调整 `cubeMathType`/`SetBufferSpace`。

## 调用样例

参见 [examples/test_aclnn_matmul_swiglu.cpp](../examples/test_aclnn_matmul_swiglu.cpp)。
