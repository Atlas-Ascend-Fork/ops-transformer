# FlashGDNGrad

[English](README_en.md)

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| <term>Ascend 960DT系列产品</term> | × |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

运行需要匹配的CANN（Compute Architecture for Neural Networks，异构计算架构）、CANNBot DSL、PyTorch和 `torch_npu` 环境。

## 功能说明

FlashGDNGrad根据前向输入、缓存和上游梯度，计算门控Delta网络（Gated DeltaNet，GDN）的反向梯度。

以一条序列中的一个Value头为例，$t$ 表示有效token的位置。$q_t$、$k_t$、$v_t$ 是前向实际使用的向量，$g_t^{eff}$ 是单步对数衰减，$b_t$ 是有效更新系数。状态矩阵 $H_t$ 的行对应Value维，列对应Key维。

每一步先将上一状态衰减为 $\widetilde H_t$，再用加权残差 $e_t$ 更新状态，得到前向输出 $o_t$。

$$
\begin{aligned}
\widetilde H_t &= \exp(g_t^{eff}) H_{t-1}, & e_t &= b_t(v_t - \widetilde H_t k_t),\\
H_t &= \widetilde H_t + e_t k_t^T, & o_t &= \mathrm{scale}\cdot H_t q_t.
\end{aligned}
$$

令 $do_t$ 和 $dht$ 分别为输出和终态 $H_{\rm last}$ 的上游梯度。反向计算时，将这两个梯度视为常量，对下式中的标量 $L$ 求导。

$$
L = \sum_t \langle do_t, o_t \rangle + \langle dht, H_{\rm last} \rangle
$$

接口固定返回 `(dq, dk, dv, dh0, dg, dbeta, dA, dBias)`。多个V头共享同一组Q/K时，算子将这些头产生的Q/K梯度相加。

反向按每个chunk 64个token分块，从最后一个chunk向前传递状态梯度。保存和重算模式下，NPU均根据 `metadata` 中的负载均衡标志选择 `persistent` 或 `staged` 模板。

## 参数说明

参数名区分大小写。前八项输入必传，其余参数只能按关键字传入。可选张量默认均为 `None`，部分参数在指定模式下必传。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `q` | 输入 | 前向使用的 $q_t$。开启归一化时传归一化后的Q。 | BFLOAT16 | ND |
| `k` | 输入 | 前向使用的 $k_t$，形状与 `q` 相同。开启归一化时传归一化后的K。 | BFLOAT16 | ND |
| `v` | 输入 | 前向的原始Value向量 $v_t$。 | BFLOAT16 | ND |
| `g` | 输入 | 融合gate时传原始值，关闭融合时只接受float32单步对数衰减 $g_t^{eff}$。 | BFLOAT16、FLOAT32 | ND |
| `beta` | 输入 | 融合sigmoid时传原始值，关闭融合时只接受float32有效更新系数 $b_t$。 | BFLOAT16、FLOAT32 | ND |
| `do` | 输入 | 前向输出 $o_t$ 的上游梯度 $do_t$。损失仅依赖终态时传全零张量。 | BFLOAT16 | ND |
| `Akk` | 输入 | 前向保存的分块下三角逆矩阵，重算和保存模式均必传。 | BFLOAT16 | ND |
| `metadata` | 输入 | `flash_gdn_grad_metadata` 返回的连续一维反向调度表，形状固定为 `(1760,)`。 | INT32 | ND |
| `dht` | 可选输入 | 终态 $H_{\rm last}$ 的上游梯度。省略时按零处理。 | BFLOAT16、FLOAT32 | ND |
| `Aqk` | 可选输入 | 包含缩放和衰减的因果QK矩阵，保留对角线。 | BFLOAT16 | ND |
| `initial_state` | 可选输入 | 初态 $H_0$。省略时按零处理。与 `dht` 同时传入时，两者类型须一致。 | BFLOAT16、FLOAT32 | ND |
| `chunk_states` | 可选输入 | 各chunk更新前的入口状态。 | BFLOAT16 | ND |
| `w` | 可选输入 | WY变换后的加权Key。 | BFLOAT16 | ND |
| `u` | 可选输入 | WY变换后的加权Value。 | BFLOAT16 | ND |
| `v_new` | 可选输入 | 经入口状态修正的Value。 | BFLOAT16 | ND |
| `g_cumsum` | 可选输入 | 各chunk内 $g_t^{eff}$ 的前缀和。 | FLOAT32 | ND |
| `q_rstd` | 可选输入 | Q的逆范数。开启Q/K归一化时必传，关闭时禁传。 | FLOAT32 | ND |
| `k_rstd` | 可选输入 | K的逆范数。开启Q/K归一化时必传，关闭时禁传。 | FLOAT32 | ND |
| `beta_sigmoid` | 可选输入 | 前向使用的 $b_t$，包含可选的两倍系数。融合sigmoid时必传。 | FLOAT32 | ND |
| `A_log` | 可选输入 | 逐头gate参数。融合gate时必传，关闭时禁传。 | FLOAT32 | ND |
| `dt_bias` | 可选输入 | 融合gate时的可选偏置，省略时按零处理。关闭融合时禁传。 | FLOAT32 | ND |
| `cu_seqlens` | 可选输入 | TND序列边界，默认 `None`。多序列时，生成调度表和调用反向接口均须传入相同的边界。 | INT32 | ND |
| `cu_seqlens_cpu` | 可选属性 | 预留参数，默认且仅支持 `None`。 | INT列表 | - |
| `seqused` | 可选输入 | BNSD/BSND有效长度，默认 `None`，表示各序列均使用存储长度S。生成调度表时若已提供，反向也须传入相同的有效长度。 | INT32 | ND |
| `scale` | 可选属性 | 与前向一致的缩放因子。默认 `None`，取 $1/\sqrt{128}$。显式值须为有限数。 | FLOAT | - |
| `use_qk_l2norm_in_kernel` | 可选属性 | `True` 时计算Q/K的L2归一化反向，默认 `False`。 | BOOL | - |
| `use_gate_in_kernel` | 可选属性 | `True` 时对gate激活及其参数求导，默认 `False`。 | BOOL | - |
| `use_beta_sigmoid_in_kernel` | 可选属性 | `True` 时对beta的sigmoid求导，默认 `False`。 | BOOL | - |
| `allow_neg_eigval` | 可选属性 | `True` 时将sigmoid结果乘2，要求开启beta融合。默认 `False`。 | BOOL | - |
| `disable_recompute` | 可选属性 | `False`（默认）在反向重算缓存，`True` 读取前向保存的缓存。 | BOOL | - |
| `layout` | 可选属性 | `q`、`k`、`v` 的布局。可选 `TND`（默认）、`BNSD`、`BSND`。 | STRING | - |
| `dq` | 输出 | Q的梯度。开启归一化时对应归一化前的Q。 | BFLOAT16 | ND |
| `dk` | 输出 | K的梯度。开启归一化时对应归一化前的K。 | BFLOAT16 | ND |
| `dv` | 输出 | V的梯度，布局与 `v` 一致。 | BFLOAT16 | ND |
| `dh0` | 可选输出 | 初态 $H_0$ 的梯度。未传 `initial_state` 时为 `None`。 | FLOAT32 | ND |
| `dg` | 输出 | 融合时对原始 `g` 求导，关闭时对有效对数衰减求导。类型与 `g` 一致。 | BFLOAT16、FLOAT32 | ND |
| `dbeta` | 输出 | 融合时对原始 `beta` 求导，关闭时对有效更新系数求导。类型与 `beta` 一致。 | BFLOAT16、FLOAT32 | ND |
| `dA` | 可选输出 | `A_log` 的梯度。未融合gate时为 `None`。 | FLOAT32 | ND |
| `dBias` | 可选输出 | `dt_bias` 的梯度。未融合gate或未传偏置时为 `None`。 | FLOAT32 | ND |

## 约束说明

- `B` 为逻辑序列数，`T` 为TND的总token数，`S` 为BNSD/BSND每条序列的存储长度。要求 `B >= 1`、`T >= 0`、`S >= 0`。
- Q/K和V的head维度固定为 `Dk = Dv = 128`。Q/K和V的head数分别为 `Nqk` 和 `Nv`，满足 `1 <= Nqk <= Nv` 且 `Nv % Nqk == 0`。
- TND下，`do` 为TND，`g` 和 `beta` 为TN。BNSD/BSND下，`do` 固定为BSND，`g` 和 `beta` 固定为BSN。三者的N均为 `Nv`。
- `disable_recompute` 控制六项缓存的传入方式。默认重算时，`Aqk`、`chunk_states`、`w`、`u`、`v_new`、`g_cumsum` 必须全部省略或设为 `None`。设置 `disable_recompute=True` 时，六项均必传。
- 所有张量须位于同一NPU。长度张量和 `metadata` 须连续。布局、维度、序列边界或有效长度变化时，须重新生成反向 `metadata`。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| PyTorch API | [调用示例](tests/ut/test_torch_extension.py) | 先调用 `flash_gdn_grad_metadata` 生成调度表，再将其传给 `flash_gdn_grad`。详见 [PyTorch接口实现](torch_extension/flash_gdn_grad.py)。 |

## 参考资源

- 《[PyTorch扩展构建与安装](../../torch_extension/README.md)》
- 《[TTK精度与性能测试指南](tests/assets/README.md)》
- [Host单元测试](tests/ut/test_flash_gdn_grad_ut.py) · [PyTorch与图模式测试](tests/ut/test_torch_extension.py)
