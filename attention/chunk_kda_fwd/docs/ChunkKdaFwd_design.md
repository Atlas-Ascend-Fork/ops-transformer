# ChunkKdaFwd 算子设计介绍

## 1 设计目标

接口和支持范围以 [README](../README.md)、[ACLNN 接口](aclnnChunkKdaFwd.md)及 [Python 接口](torchapi_chunk_kda_fwd.md)为准。
保留既有 ACLNN 两段式签名、Python 关键字参数、元数据兼容处理和 12 项返回约定。

## 2 计算过程

### 2.1 调用与分阶段执行

```text
cann_ops_transformer.ops.chunk_kda_fwd
  -> aclnnChunkKdaFwdGetWorkspaceSize / aclnnChunkKdaFwd
  -> ChunkKdaFwd（单次调用）或 ChunkKdaFwdStage（A5 分阶段调用）
  -> Gate/Prepare -> Post-WU -> FwdH -> Finalize
```

Host 完成布局连续化、packed 输入视图转换、参数检查和可选输出分配。
A2/A3 使用一次物理 L0 调用。A5 的 BF16、无变长元数据、序列长度对齐的 128 维场景保持单次调用；
A5 其他多 chunk 场景按私有 `stage` 属性连续调用内部算子 `ChunkKdaFwdStage` 四次，通过物理 launch 边界重置事件状态。
`stage`、`qg_scaled` 和 `u_seed` 只属于内部算子。原 `ChunkKdaFwd` 定义保留 11 个输出和 7 个属性。

### 2.2 Gate / Prepare

Gate 将 raw gate 激活为自然对数衰减，再转换为 FP32 chunk-local log2 累计值。
Prepare 计算 `Aqk`、`Akk`、`qg`、`qg_scaled`、`w_seed` 和 `u_seed`。
score 与三角求逆使用 FP32 累积，公开中间量按 q dtype 写回。
`qg_scaled` 保存已乘 scale 的 Query，用于 Finalize；公开 `qg` 保持未乘 scale 的约定。
GVA 的每组连续 value heads 共享对应的 q/k head，所有独立中间量按 value head 存储。

### 2.3 Post-WU

```text
w = Akk @ w_seed
u = Akk @ u_seed
kg[i] = k[i] * exp2(gk[last] - gk[i])
```

A5 对齐快路径可以在 Prepare 内融合完成 Post-WU，其余场景在独立内部阶段计算。
分阶段调用中，`w/u/kg/v_new` 和私有 `u_seed` 使用 executor 内部张量承接，不能引用前一调用的临时 kernel workspace。

### 2.4 FwdH

```text
v_new = u - w @ h_prev
h_next = exp2(gk_last) * h_prev + kg^T @ v_new
h[chunk] = h_prev
```

FwdH 使用本算子的私有辅助代码。
状态递推采用 FP32。内部及公开 h 均按 chunk-major 排列；`state_v_first` 仅交换状态末两维。
可选 initial state 和 final state 继续按原接口处理。

### 2.5 Finalize

```text
attn_out = qg_scaled @ h + Aqk @ v_new
```

Final attention output 固定为 sequence-major，公开反向中间量保持 head-major。
四段路径的 stage 间依赖全部落地 GM。单调用路径由内部流水管理 workspace、event 和 buffer 生命周期。

## 3 输出与资源生命周期

`Aqk/Akk` 始终导出；`gk`、反向中间量、chunk 状态和最终状态的可选条件沿用 Python 接口。
第 12 项原对象透传 initial state。未公开的计算必需中间量仍由内部存储承接。
四段路径为跨 launch 数据分配完整 executor 张量，公开输出存在时优先复用其存储。
单调用路径按 tiling offset 将隐藏输出映射到 kernel workspace。
新增的私有输出不改变 ACLNN 的 11 个 tensor 输出槽或 Python 的 12 项返回顺序。

## 4 Tiling 模板

`ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL` 声明布尔参数 `FAST_K128`，host 使用 `GET_TPL_TILING_KEY` 生成 key。
kernel 按模板参数实例化 64 维通用路径和 128 维特化路径，不使用手写 key 编码或 `TILING_KEY_IS` 分发表。
`stage` 是算子内部的运行时调度属性，所有阶段共享同一套 shape、dtype 与 workspace 契约。

## 5 验证

保留仓内 50 条 ST 的输入、CPU 双标杆与精度阈值，并从当前仓构建产物调用 DUT。
验证 A2/A5 精度、四种布局、可选输出、原 Python 元数据调用方式，以及 #8394 的 96-token 尾块完成性。
验证不支持的 K/V 组合和 chunk size 是否返回参数错误。
