# Na3dVarlen（Experimental）

## 产品支持情况

| 产品 | 是否支持 |
| :-- | :--: |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | 未验证（仅编译通过） |
| <term>Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件</term> | √ |

## 功能说明

Na3dVarlen 计算 packed 变长 3D 邻域注意力（Neighborhood Attention）的前向。
每个 packed 样本是各自独立的 `(T_i, H_i, W_i)` 网格，样本沿 dim0 首尾相接打包成
`[N_total, Heads, Dim]`，样本之间互不影响。

对每个样本、每个 head、每个 query 位置，邻域是三个轴窗口的笛卡尔积：

$$
s_{q,j}=\text{scale}\cdot Q_qK_j^{T},\qquad
O_q=\sum_{j\in\mathcal{N}(q)}\operatorname{Softmax}(s_q)_jV_j
$$

其中 $\mathcal{N}(q)$ 由每轴窗口决定，有效窗口 `k_eff = min(k_axis, L_axis)`：

- **causal 轴**：左锚定前缀 `[max(q-(k_eff-1), 0), q]`，左边界不足的邻居被排除
  （等价于以 -inf 掩掉）；
- **非 causal 轴**：窗口在边界处内移，保证每个网格内 query 恰好 `k_eff` 个邻居；
  `k_axis >= L_axis` 时退化为整轴，不产生重复邻居。

典型用途是视频 VAE 中的 3D 邻域注意力（ViViT 类时空结构），三个 stage 的
`heads × dim` 分别为 4×64 / 8×128 / 16×128。

## 参数说明

以下为 aclnn 接口 `aclnnNa3dVarlenGetWorkspaceSize` 的参数，逐参数说明、返回值与
完整调用示例见 [docs/aclnnNa3dVarlen.md](docs/aclnnNa3dVarlen.md)。

| 参数名 | 输入/输出 | 描述 | 数据类型 | 数据格式 |
| -- | -- | -- | -- | -- |
| query | 输入 | Query，shape 为 `[N_total, Heads, Dim]`。 | FLOAT16、BFLOAT16 | ND |
| key | 输入 | Key，shape、dtype 与 query 一致。 | FLOAT16、BFLOAT16 | ND |
| value | 输入 | Value，shape、dtype 与 query 一致。 | FLOAT16、BFLOAT16 | ND |
| sampleShapesOptional | 输入 | 长度 `3*S` 的整型数组，按样本依次给出 `(T_i, H_i, W_i)`；各样本 token 数之和必须等于 `N_total`。 | INT64 | - |
| kernelSizeOptional | 输入 | 长度 3，共享窗口 `(kt, kh, kw)`，各分量 ≥ 1。 | INT64 | - |
| isCausalOptional | 输入 | 长度 3，按轴指定是否 causal。 | BOOL | - |
| scale | 输入 | 注意力缩放系数；`<= 0` 时按 `1/sqrt(Dim)` 处理。 | DOUBLE | - |
| output | 输出 | 注意力结果，shape、dtype 与 query 一致。 | FLOAT16、BFLOAT16 | ND |
| workspaceSize | 输出 | workspace 字节数。 | UINT64 | - |

实现上采用融合 CV（cube + vector）路径：gather 邻居 K/V → `Q@K^T` → softmax →
`P@V`；score 以 FLOAT16 存储、softmax 内部保持 FLOAT32，不生成完整
`N_total × N_total` 的注意力矩阵。

## 约束说明

| 项 | 取值 | 违反时 |
| -- | -- | -- |
| dtype | `FLOAT16` / `BFLOAT16`，输入输出一致 | `561002` |
| `Heads × Dim` | 仅支持 `4×64`、`8×128`、`16×128` | `561002` |
| 每次调用样本数 `S` | 1 ~ 64 | `561002` |
| `N_total × Heads × Dim` | `<= 2^31 - 1`（int32 GM 偏移上限） | `561002` |
| 每样本 `(T, H, W)` | 均大于 0，且 `T*H*W <= 2^31 - 1` | `561002` |
| 窗口 | 各分量 ≥ 1，且 `kt*kh*kw <= 1024` | `561002` |
| `Dim × sizeof(dtype)` | 需为 32B 的整数倍 | `561002` |

补充说明：

- **不支持 FLOAT32**：CV 路径的 copy-out 以 512B line 为单位、按 `Heads/rowBytes`
  成批写出，要求 `Dim × sizeof(dtype)` ∈ {128, 256}，只有两字节 dtype 满足该不变量。
- **workspace** 按调用形状动态计算，主要项是 K/V 的转置 scratch
  （`2 × N_total × Heads × Dim × sizeof(dtype)`）加按档位分配的 S/P/O/tile 缓冲：
  stage0 单发 `(40,208,120)`（bf16，998,400 token）约 1032 MiB；
  stage2 单发 `(70,52,30)` 约 1049 MiB。调用方需按返回的 `workspaceSize` 预留显存；
  长序列建议按 slab 切分调用（可按时间帧切 slab 分次调用）。
- **两阶段契约**：executor 状态会被本次 launch 消费，**每次 launch 前都必须重新调用**
  `GetWorkspaceSize`。

## 精度说明

判据采用生态算子开源精度标准（混合容差）：

- 逐元素：`|actual - golden| <= atol + rtol * |golden|`
- 用例通过：`matched_ratio >= 0.99` 且 `max_abs_error <= max(1e-1, 32·ULP)`
- BFLOAT16：`rtol = atol = 2^-7`；FLOAT16：`rtol = atol = 2^-10`

实测（golden 为 CPU fp32 计算，生产规模形状集）：

| dtype | 用例数 | matched_ratio | max\|Δ\| | rel_rms |
| :-- | :--: | :--: | :--: | :--: |
| BFLOAT16 | 56 | 全部 1.000000 | ≤ 1.6e-2 | ≈ 2.4e-3 |
| FLOAT16 | 5 | 全部 1.000000 | ≤ 2.1e-3 | ≈ 5.0e-4 |

## 调用说明

aclnn 两阶段调用（C）：

```cpp
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclIntArray *sampleShapes = aclCreateIntArray(sampleShapesData, 3);   // T,H,W
aclIntArray *kernelSize   = aclCreateIntArray(kernelData, 3);         // kt,kh,kw
aclBoolArray *isCausal    = aclCreateBoolArray(causalData, 3);        // causal_t,h,w

// 首段返回失败（dtype / Heads×Dim / sample_shapes 等不受支持）时必须原地退出：
// 此时 executor 为空，不能继续分配 workspace，更不能交给二阶段。
aclError ret = aclnnNa3dVarlenGetWorkspaceSize(query, key, value, sampleShapes, kernelSize,
                                               isCausal, scale, output,
                                               &workspaceSize, &executor);
aclDestroyIntArray(sampleShapes);
aclDestroyIntArray(kernelSize);
aclDestroyBoolArray(isCausal);
if (ret != ACL_SUCCESS) {
    return ret;
}

// workspaceSize 可能为 0，此时不需要分配。
void *workspace = nullptr;
if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
}
ret = aclnnNa3dVarlen(workspace, workspaceSize, executor, stream);
if (ret != ACL_SUCCESS) {
    return ret;
}
```

可运行的端到端示例（内置 CPU 参考实现自检）：

```bash
# 需先安装自定义算子包并 source 其 set_env.bash
# 注意：自定义算子包必须显式带 cust 参数，否则会去链内置算子库
bash build.sh --experimental --run_example na3d_varlen eager cust --soc=ascend910b
```

## 参考资源

- 算子示例：[examples/test_aclnn_na3d_varlen.cpp](examples/test_aclnn_na3d_varlen.cpp)
- 测试框架与判据：[tests/pytest/README.md](tests/pytest/README.md)
- 实验性算子清单：[Attention融合算子Experimental使用说明.md](../Attention融合算子Experimental使用说明.md)
