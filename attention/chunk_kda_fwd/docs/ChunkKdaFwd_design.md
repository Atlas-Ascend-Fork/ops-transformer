# ChunkKdaFwd 算子设计

## 1 目标与接口

`ChunkKdaFwd` 在一次 device kernel 调用内完成 Prepare、FwdH、Finalize 三个计算阶段，通过 `aclnnChunkKdaFwd` 和 Python API 提供调用入口。三个阶段由同一 L0 算子调度，使用统一的输入、输出和属性定义。

`use_gate_in_kernel` 控制 gate 的内部计算，`safe_gate` 选择 gate 激活方式，`a_log`、`dt_bias` 和 `lower_bound` 提供相应参数，`state_v_first` 指定公开状态张量末两维的顺序。

支持范围：

| 项目 | 约束 |
| --- | --- |
| q/k/v | 相同的 FP16 或 BF16 类型 |
| g、beta | 各自独立为 FP32 或 BF16 |
| head dim | K、V 各自为 16、32、48、64、80、96、112、128（允许 K≠V） |
| chunk size C | 64 或 128 |
| layout | BSND、BNSD、TND、NTD |
| state | initial/final 为 FP32；公开 h 与 q 同类型 |
| head 映射 | HV 为 H 的正整数倍，value head $h_v$ 对应 q/k head $\lfloor h_v/(H_V/H)\rfloor$ |
| 平台 | arch22 对应 A2/A3，arch35 对应 A5 |

K≠V、D 超出范围或不是 16 的倍数在启动 kernel 前拒绝。实际 D 不改变本地资源策略。

## 2 单次 launch 的三阶段执行

```text
Python / ACLNN
  → ChunkKdaFwd（L0）
  → chunk_kda_fwd（MIX_AIC_1_2）
      Prepare（全部 chunk）
      SyncAll<false>()
      FwdH（各序列内部按 chunk 顺序递推）
      SyncAll<false>()
      Finalize（全部 chunk）
```

三阶段可以使用不同的任务分配方式，跨阶段结果全部通过共享 GM 交接。Prepare/Finalize 以 chunk/head 分配任务；FwdH 以 sequence/head 分配任务，保证同一状态的递推顺序。

两处全核同步位于整个阶段结束处，不放在各核迭代次数可能不同的循环内。所有 AIC 和两个 AIV 子核均参加；无计算任务的核也不能提前退出外层 kernel。blockDim 不超过同时驻留的物理混核工作组数，并保留 batch 调度模式。

三个计算阶段分别使用不重叠的 TPipe 作用域。阶段内部先排空异步读写和 ready/free 协议，再析构当前 TPipe、执行 SyncAll，最后构造下一阶段的 TPipe；Finalize 析构后执行 `PIPE_ALL`。这样由 SDK 构造和析构完整管理预留事件，避免跨阶段 Reset 清空事件占用记录后复用尚未消费的预置信号。第一处同步后的公开输出导出与 FwdH 共用阶段作用域；导出完成后的 Reset 仅在 AIV 执行，不重置 AIC 的事件池。Reset 不能替代未消费跨核 flag 的配对等待。

## 3 数学语义和计算实现

以下公式针对同一逻辑序列、同一 value head 的一个有效 chunk。令 $1\le n\le C$ 为当前 chunk 的有效 token 数，$i,j\in\{0,\ldots,n-1\}$ 为块内 token 下标，$d\in\{0,\ldots,D-1\}$ 为有效通道下标，$\ell=n-1$ 为最后一个有效 token。$H$ 和 $H_V$ 分别为 q/k 与 value 的 head 数；$q$、$k$ 取 head $\lfloor h_v/(H_V/H)\rfloor$，其余输入取当前 value head $h_v$。公式省略序列、head 和当前 chunk 下标。

$\odot$ 表示逐元素乘法，$\cdot$ 表示矩阵乘法，$2^X$ 对 $X$ 逐元素求幂。$\boldsymbol{\beta}$ 按 token 广播到全部有效通道。$s$ 表示调用方的 `scale`，$T$ 为 $q$ 的 FP16/BF16 类型，$\operatorname{cast}_T$ 和 $\operatorname{fp32}$ 分别表示转换为 $T$ 和 FP32。公式描述有效区的数学关系，padding 和中间量转换按后文实现规则处理。

### 3.1 Prepare

先根据 gate 参数计算激活值，再在每个公开 chunk 内累计为 log2 值 $G$。令 $b_g$、$b_s$ 分别表示 `use_gate_in_kernel`、`safe_gate` 的布尔值，$a$ 为当前 head 的 `a_log`，$\delta_d$ 为当前 head、通道的 `dt_bias`，$\lambda$ 为 `lower_bound`，$\sigma$ 为 sigmoid 函数：

$$
\begin{aligned}
\gamma_{i,d}
&=\begin{cases}
g_{i,d}, & b_g=0,\\
-e^a\operatorname{softplus}(g_{i,d}+\delta_d), & b_g=1,\ b_s=0,\\
\lambda\,\sigma\!\left(e^a(g_{i,d}+\delta_d)\right), & b_g=1,\ b_s=1,
\end{cases}\\
G_{i,d}&=\frac{1}{\ln 2}\sum_{r=0}^{i}\gamma_{r,d}.
\end{aligned}
$$

`use_gate_in_kernel=true` 时必须传入 `a_log`；`dt_bias` 缺省时使用零偏置。公开 `gk` 为 G，不导出自然对数累计量。

$$
\begin{aligned}
\mathrm{qg}_{i,d}&=q_{i,d}\,2^{G_{i,d}},\\
\mathrm{kg}_{i,d}&=k_{i,d}\,2^{G_{\ell,d}-G_{i,d}},\\
\mathrm{Aqk}_{i,j}&=\mathbf{1}_{j\le i}\,s\sum_{d=0}^{D-1}
q_{i,d}k_{j,d}\,2^{G_{i,d}-G_{j,d}},\\
L_{i,j}&=\mathbf{1}_{j<i}\,\beta_i\sum_{d=0}^{D-1}
k_{i,d}k_{j,d}\,2^{G_{i,d}-G_{j,d}},\\
\mathrm{Akk}&=(I_n+L)^{-1},\\
w&=\mathrm{Akk}\cdot\left(\boldsymbol{\beta}\odot k\odot 2^G\right),\\
u&=\mathrm{Akk}\cdot\left(\boldsymbol{\beta}\odot v\right).
\end{aligned}
$$

其中 $\mathbf{1}_{\mathcal P}$ 在条件 $\mathcal P$ 成立时为 1，否则为 0；$I_n$ 为 $n\times n$ 单位矩阵。$\mathrm{Aqk}$、$L$ 和 $\mathrm{Akk}$ 在上述公式中表示有效 token 对应的 $n\times n$ 子矩阵。

BF16、C=64 使用 Cube/Vector 协同的四 head 分组 Prepare 流水，按有效 D 处理输入。C=128 使用 Vector 路径计算完整 128-token 三角系统。FP16 的 C=64/128 均使用该 Vector 路径，在 FP32 中先形成 $G_{i,d}-G_{j,d}$ 再计算指数与点积，避免把互相抵消的大指数因子分别转换成 FP16 而溢出。C=128 包含所有跨 64-token 子块的项，不能视为两个独立 C=64 chunk。Aqk/Akk 的公开末维始终为 C。

BF16、C=128 的 score 因子保留 FP32 后进行点积，避免在计算三角矩阵之前重复量化。BF16、C=64 的 $\boldsymbol{\beta}\odot v$ 保留 FP32 乘积，并拆成 BF16 高位与残差：

$$
\begin{aligned}
X&=\operatorname{fp32}(\boldsymbol{\beta})\odot\operatorname{fp32}(v),\\
\mathrm{hi}&=\operatorname{cast}_{\mathrm{BF16}}(X),\\
\mathrm{lo}_{i,d}
&=\begin{cases}
\operatorname{cast}_{\mathrm{BF16}}\!\left(X_{i,d}-\operatorname{fp32}(\mathrm{hi}_{i,d})\right),
& \mathrm{hi}_{i,d}\text{ is finite},\\
0, & \text{otherwise}.
\end{cases}
\end{aligned}
$$

$\mathrm{Akk}\cdot\mathrm{hi}$ 和 $\mathrm{Akk}\cdot\mathrm{lo}$ 在同一 FP32 L0C 中累加，最后一次转换为公开 `u` 的类型；高位非有限时使用零残差，以保持高位的非有限值传播行为。高位和残差分别进行 RHS 搬运与矩阵乘，复用已结束生命周期的 UB/L1/GM 缓冲。

公开 `qg` 不含 scale；Finalize 使用另外的私有 `qgScaled`。scale 使用调用方值，不因内部对齐维度为 128 而重新推导。gate 和所需累加使用 FP32，低精度中间量在约定的保存位置转换。

### 3.2 FwdH

工作组按 sequence/head 分配任务，依次处理每个 head 的公开 chunk。arch22 每组处理一个 head；arch35 每组配对同一序列的两个 head。状态递推分解为以下矩阵乘法和向量计算：

$$
\begin{aligned}
\mathrm{hCompute}^{(c)}&=\operatorname{cast}_T(h_c),\\
P&=w\cdot\mathrm{hCompute}^{(c)},\\
\mathrm{v\_new}&=\operatorname{cast}_T\!\left(\operatorname{fp32}(u)-P\right),\\
\Delta h_c&=\mathrm{kg}^{\mathsf T}\cdot\mathrm{v\_new},\\
h_{c+1}&=2^{G_{\ell,:}}\odot h_c+\Delta h_c.
\end{aligned}
$$

其中 $c$ 为序列内 chunk 下标，$h_c\in\mathbb R^{D\times D}$ 为当前 chunk 更新前的 KV 顺序状态，$\Delta h_c$ 对应实现中的 `update`。$2^{G_{\ell,:}}$ 沿状态的 K 维逐行缩放，并在 V 维广播；上标 $\mathsf T$ 表示矩阵转置。

Cube 使用 Catlass 的 GM/L1/L0 搬运、MMAD 和 Fixpipe，P 和 update 输出为 FP32。arch22 由 AIV0 持有 128×128 FP32 递推状态，AIV1 参加握手；arch35 的两个 AIV 各持有一个 head 的完整状态，Cube 按 P0、P1、update0、update1 顺序交错计算。低精度 hCompute 只用于矩阵乘及保存，FP32 递推状态不会被低精度快照覆盖。

arch35 为每个 AIV 保留独立的 P/update GM 槽。在生成该 head 下一块 P 前消费上一块的 UPDATE_DONE，保护该槽复用；最后一块在退出序列任务前消费两个完成信号。奇数 HV 的空配对仍执行完整握手，但不访问张量。空子序列不产生这些信号，也不执行等待。

arch35 将 `v_new` 和状态更新各合并为一次 Vector Function 调用，使用固定 128 列的寄存器分块处理；状态乘法与加法保留两次 FP32 舍入，不合并为 FMA。arch22 使用对应的高阶 Vector API。两种架构维持相同的搬运边界、输出转换和工作组握手。

C=128 的 P 覆盖完整 chunk，update 沿完整有效 token 范围归约，只更新一次公开 chunk 的状态。每块 h 保存的是更新前状态。空子序列没有 chunk；请求 final_state 时，输出 initial_state 或全零。

内部 initial/final 均为 KV 顺序。ACLNN 包装层根据 `state_v_first` 完成公开状态布局与内部 KV 顺序之间的转换。

### 3.3 Finalize

$$
\begin{aligned}
\mathrm{qgScaled}&=s\,\mathrm{qg},\\
\mathrm{attn\_out}
&=\operatorname{cast}_T\!\left(
\mathrm{qgScaled}\cdot\mathrm{hCompute}^{(c)}
+\mathrm{Aqk}\cdot\mathrm{v\_new}\right).
\end{aligned}
$$

两项在同一个 FP32 L0C 累加，最后转换为 q 的类型。沿输出 token 维以 64 行分块；C=128 时每个输出分块的第二项仍归约整个公开 chunk。输出直接写成 BSND/TND，仅写实际 D 列。此阶段由 Cube 通过 GM→L1 路径直接读取输入；AIV 参与外层混核同步。

## 4 固定 128 维资源与 padding

PAD_DIM 固定为 128，`validKDim` 与 `validVDim` 分别为调用方实际 K 与 V。同一架构、类型及 C 配置下，任意受支持 (K, V) 组合的 UB/L1 容量、地址布局、buffer 数量及复用规则与 K=V=128 一致。不按 K/V 选择 tiling key 或小维度资源档位。

| 数据 | 私有布局 | 有效区处理 |
| --- | --- | --- |
| q/k/v、w/u/kg/qgScaled/v_new | 每 token 128 列 | 公开 GM 只搬运实际 D；乘法冗余项补零 |
| gk | 每 token 128 个 FP32 | gate 激活后冗余通道置 0；累计值为 0，指数为 1 |
| hCompute | 每 chunk/head 128×128，T 类型 | 行列同时屏蔽；公开 h 仅写 K×V |
| 递推状态 | 128×128 FP32 | 初始冗余行列清零，final 只写 K×V |
| Aqk/Akk | 每 token C 列 | 保持完整公开三角矩阵语义 |

padding 在每次 buffer 复用时定义，不能依赖首次运行清零。只把 raw gate 补零不足以保证激活后中性；无效通道必须在激活后保持零。token 尾块 mask 与 head dim mask 分别处理。

FwdH 的 Cube 资源按 128×128 上限分配：L1 的 A/B 各 32 KiB，L0A/L0B 各 32 KiB，L0C 为 64 KiB。持有状态的每个 AIV 使用固定 162 KiB UB，包含 FP32 状态、低精度状态/输入复用区、FP32 P/update 复用区及临时行；arch22 为 AIV0，arch35 为两个 AIV。Finalize 复用同一矩阵乘组件。上述分配不随 D 变化。

arch35 的 Cube 在 M/N/K 均按 16 对齐、搬运完整覆盖所用 fractal 时省去 L1 清零；尾 token 形成不完整 fractal 时仍先清零。该判断不改变本地容量、槽位或 public D 的 128 维对齐策略，输入的 D 维 padding 仍由生产阶段置零。

## 5 workspace 与同步生命周期

| 缓冲 | 生产者 | 最后消费者 |
| --- | --- | --- |
| gk、w、u、kg | Prepare | FwdH，以及可选公开导出 |
| qgScaled、Aqk | Prepare | Finalize |
| qg、Akk | Prepare | 公开保存输出 |
| hCompute、v_new | FwdH | Finalize，以及可选公开导出 |
| P/update scratch | FwdH Cube | arch22 每组一个槽，arch35 每个配对 AIV 各一个槽；完成握手后复用 |

私有 token 张量是 BNSD/NTD 的 128 宽布局，hCompute 为 `[batch,chunks,HV,128,128]`。L0 的公开 h 写为 head-first；ACLNN 再变换为对外的 chunk-first，并根据 state_v_first 调整末两维。

C=64 的 BF16 残差在 arch35 中复用已消费的 gate UB、Q-context GM 和 score L1；RHS ready/free 协议覆盖三个 RHS 平面。arch22 暂借私有 `u` 保存残差，在最终 `u` 写出前完成读取；逆矩阵计算结束后才复用临时 L1，且最后一次 L1 读取后才归还 lane-free 信号。小矩阵对同一 L0C 连续累加时，按 MMAD 的尺寸约束执行 `PIPE_M` 同步。

可选公开输出为 null 时不写该输出，内部计算仍获得完整私有 workspace。Prepare 公开导出在第一处同步之后读取私有缓冲，不覆盖后续阶段的输入。

FwdH 的 H_READY/P_READY/V_READY/D_READY/UPDATE_DONE 使用配对协议。A2/A3 使用 mode 2，A5 使用 mode 4 及配对 AIV 的 16-ID 偏移。ID 0、2、4、6、8 避开 SyncAll 及搬运保留 ID。核内硬事件按实际生产/消费 pipe 分配、成对等待并释放。不同阶段结束时不遗留未消费计数。

## 6 文件与验证

```text
op_kernel/
  chunk_kda_fwd.cpp
  chunk_kda_fwd_tiling_key.h
  chunk_kda_fwd_struct.h
  arch22/、arch35/
    chunk_kda_pipeline.h
    prepare/
    fwdh/
    finalize/
```

根目录集中存放 kernel 入口、tiling key 和参数结构定义，两个架构目录各自实现三阶段流水，独立组织 include 关系。tiling key 由公开 C 选择，dtype 由算子注册选择；实际 D 仅为有效区参数。

验证需覆盖 A2/A5 编译、全部 10000 条冻结 ATK 主用例、FP16/小维度/C128 补充用例、每类公开约束的反向用例、全 tiling key 的内存与确定性检查，以及重点形状的 msopprof 性能。每个请求的中间输出都参与精度比较。测试结果以实际执行记录为准，本设计文档不构成已通过测试的结论。
