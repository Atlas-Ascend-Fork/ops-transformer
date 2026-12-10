# quant_flash_attn_direct_p_softmax（MxFP4 注意力权重直接编码）

## 产品支持情况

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

- **接口功能**：

  `QuantFlashAttnDirectPSoftmax` 用于完成 MXFP4 量化注意力前向计算，通过 `aclnnQuantFlashAttnDirectPSoftmaxGetWorkspaceSize` 和 `aclnnQuantFlashAttnDirectPSoftmax` 两段 ACLNN 接口调用。

  CRA 主路径从 QK 矩阵乘结果直接生成注意力权重 P 的 4 bit 编码：通过分组共享指数组织数值尺度，通过编码域的乘加、舍入与打包完成 P 的生成，将逐元素指数和量化的处理链转换为直接编码计算。量化后的权重结合对应的 scale 参与与 V 的矩阵乘及行和计算，最终按行归一化得到注意力输出。

  当前支持 MXFP4 场景（`quant_mode=5`）：Q/K/V 采用 MXFP4，P 采用 FP4 E2M1 编码及配套 scale，编码计算使用 FP16 中间表示，输出为 BF16。优化位于 P 的生成环节，输入 Q/K/V 的量化格式和反量化 scale 含义保持不变。

  `quant_flash_attn_metadata` 用于在主算子执行前生成任务切分元数据。当前实现要求传入与主算子参数匹配的 metadata，典型调用流程如下：

  1. 准备 MXFP4 量化后的 `q`、`k`、`v` 以及对应的反量化 scale。
  2. 调用配套的 `quant_flash_attn_metadata` 生成 metadata。
  3. 调用 `quant_flash_attn_direct_p_softmax`，传入相同的形状、布局、量化模式、长度参数及上述 metadata。

- **计算公式**：

  记输入的反量化结果为 $Q_{\mathrm{dq}}$、$K_{\mathrm{dq}}$ 和 $V_{\mathrm{dq}}$，注意力分数为：

  $$
  S=\mathrm{softmax\_scale}\cdot Q_{\mathrm{dq}}K_{\mathrm{dq}}^T
  $$

  标准注意力的计算目标为：

  $$
  O_{\mathrm{ref}}=\mathrm{Softmax}(S)V_{\mathrm{dq}}
  $$

  CRA 主路径按组计算共享指数，并从分数直接生成 4 bit 编码 $C$ 及配套 scale $\Sigma$。以统一行参考下的有效权重表示该过程：

  $$
  (C,\Sigma)=\mathrm{DirectPEncode}(S)
  $$

  $$
  \widetilde{P}=\mathrm{Dequantize}_{\mathrm{E2M1}}(C,\Sigma)
  $$

  $$
  O_{i,:}\approx
  \frac{\sum_j\widetilde{P}_{ij}V_{\mathrm{dq},j,:}}
       {\sum_j\widetilde{P}_{ij}}
  $$

  其中，`DirectPEncode` 表示包含分组尺度选择、编码索引估计和位模式转换的整体过程，具体设计见下文；$\widetilde{P}$ 表示配套 scale 还原后的内部权重，不是最终归一化概率。输出按行归一化并转换为 BF16。编码索引采用参数化估计，其结果与原版 `quant_flash_attn` 的逐元素指数、量化路径存在数值差异。

> [!NOTE]
>
> - 当前仅支持 `quant_mode=5`、BNSD 排布、D=128，且 Q 与 K/V 的头数相同。
> - 当前仅支持无 mask 的前向计算，不支持 GQA、TND、Paged Attention 或 MXFP8。
> - `direct_p_softmax` 表示从分数直接生成量化 P 编码，再结合配套 scale 和行归一化完成注意力计算。
> - 编码计算系数由内核内部确定，不是公开接口参数；`softmax_scale` 仍是 QK 分数的缩放系数。

## 运行路径与数值配置

主算子保留 CRA 直接编码路径，并内嵌独立的 `latest_fd` FlashDecode 后端。入口先根据 metadata 和 tiling 选择计算路径；后端源码与来源提交见 [LATEST_FD_SOURCE.json](LATEST_FD_SOURCE.json)。公共 `quant_flash_attn_metadata` 仍由原生成链提供，不修改输入 metadata。

| 条件 | 计算路径 |
| --- | --- |
| 满足下述小任务条件 | CRA，默认将任务调度到一个 Cube 及其两个 Vector 子核 |
| 当前 metadata 格式、FD=1，且未命中小任务条件 | 内嵌 `latest_fd` 后端 |
| 当前 metadata 格式、FD=0、coreNum>1，且多核回退开启 | 内嵌 `latest_fd` 后端 |
| 其他情况 | 原 CRA 路径 |

小任务策略要求 metadata 头部为 `[1, 1, 128, 256]`，B、N2、G、gRealSize 均为 1，0<Q≤128，0<KV≤2048，KV 为 256 的倍数，D=Dv=128，且 coreNum>0。布局须为 BNSD，无 mask、分页、sink 或 LSE；Q/KV 的累积长度数组为空，实际长度数组各至多一个元素，sparseMode=0。完整条件见 [cra_small_fd_policy.h](op_kernel/arch35/cra_small_fd_policy.h)。所有物理 AIV 仍参与输出清零及其 `SyncAll`，仅计算任务范围被局部重排。

当前 metadata 格式由 `header[1]≤1`、`header[2]=128`、`header[3]=256` 识别。`CRA_LATEST_FD_ENABLE`、`CRA_LATEST_MULTICORE_FALLBACK_ENABLE` 和 `CRA_SMALL_FD_RESCHEDULE_ENABLE` 默认开启；`RunCraLatestFd` 保留独立的 `noinline` 编译边界。私有后端的 [vf_softmax_dn_cast_nz_mxfp4_qs128_kvs256.h](op_kernel/latest_fd/arch35/vf/vf_softmax_dn_cast_nz_mxfp4_qs128_kvs256.h) 仍执行 `Exp`，因此下文的 Direct-P 公式和设计说明适用于 CRA 路径。长序列自注意力不满足上述小任务条件，并可能进入私有后端，不能仅凭 16K–128K 的总耗时将收益归因于 Direct-P。

本版本的 `CRA_EXP_PRE_SHIFT_BITS` 和 `CRA_RHO0_LOG2_SHIFT` 默认均为 0，`CRA_UNIFORM_SHIFT` 由二者之和导出。构建时不应使用旧的非零 `-D` 覆盖。调试抓取默认关闭（`CRA_STAGE_DEBUG_ENABLE=0`），发布构建不生成 stage 抓取指令。

交付包中已有结果仅覆盖 CANN 9.2 beta2 / Ascend950 的有限仿真用例，不能视为迁移后独立 ACLNN 调用链的验收结果或实卡时延。性能一致性需要在相同环境、输入、启动核数和测量方法下，对原 perf4 与本独立入口重新比较。

## 方案设计

### 指数与量化的联合映射

P 的量化结果只包含有限种 FP4 编码，生成 P 的关键是确定分数对应的最终编码。将逐元素指数计算与量化合并考察，可以把这一过程转换为分数区间与编码之间的对应关系。对一组注意力分数，先由组内最大值 `localmax` 确定局部参考，将分数平移到统一的量化坐标下；此时，归一化后的 S16 输入区间与 P4 编码之间形成固定对应关系。不同组的绝对数值尺度由配套的 Pscale 表示，组内采用统一的编码规则。

这里 S16 表示半精度分数，P4 表示指数结果量化后的 4 bit 编码。记缩放后的分数为 $S_{ij}$、组内最大值为 $m_{ig}=\max_{j\in g}S_{ij}$。在 MXFP4 中，局部参考还需要与共享 scale 的二次幂表示配套，原版指数路径采用的参考按实数形式可写为：

$$
R_{ig}=\left(\left\lfloor\frac{m_{ig}}{\ln 2}\right\rfloor-2\right)\ln 2,\qquad
x_{ij}=S_{ij}-R_{ig}
$$

因此，“减去 localmax”在该实现中具体表现为减去由 localmax 导出的尺度参考 $R$，共享尺度的归一化也包含在这一参考中。完成平移并按 FP16 舍入后的 S16 值 $x$ 是逐元素映射的输入。原版 `Exp -> BF16 -> FP4` 的组合过程可以记为：

$$
C_{ij}=F(x_{ij})=
\mathrm{Encode}_{\mathrm{E2M1}}\!\left(
\mathrm{Cast}_{\mathrm{BF16}}\!\left(\mathrm{Exp}_{\mathrm{FP16}}(x_{ij})\right)
\right)
$$

E2M1 的非负数值为 $0,0.5,1,1.5,2,3,4,6$。指数函数单调递增，量化将连续数值映射到这些离散值，因此每个输出编码对应一段固定的输入区间。以实数指数和最近值量化说明区间的来源，相邻表示值 $v_k$、$v_{k+1}$ 的量化分界是 $(v_k+v_{k+1})/2$，对应到指数输入域的分界为：

$$
\theta_k=\ln\!\left(\frac{v_k+v_{k+1}}{2}\right)
$$

上述区间由指数函数、目标编码格式及转换规则共同决定，组尺度归一化后即可复用。实际 FP16 指数、BF16 转换和 FP4 舍入共同确定各输入对应的编码及区间边界。由此，P 的生成可以围绕最终编码组织计算，将原来逐元素求指数、再转换为低位宽表示的过程合并处理。

面向 Ascend 950，本算子将组间尺度交给共享指数与 Pscale 表示，将组内的编码选择组织为乘加和整数舍入。将 P4 的正幅值编码按数值大小编号为 $c\in\{0,\ldots,7\}$，在本方案的局部参考与配套尺度下，以参数 $a,b$ 估计编码索引：

$$
c_{ij}\approx\mathrm{Clip}_{[0,7]}\!\left(
\mathrm{RINT}\!\left(a(S_{ij}-\widehat R_{ig})+b\right)
\right)
$$

当前方案将局部参考改为向上取整的共享指数所对应的 $\widehat R_{ig}=e_{ig}\ln 2$，具体指数计算见下文；编码范围和幅值尺度由 $a,b$ 与 Pscale 配套确定。上式以乘加和舍入近似选择 `Exp + 量化` 后的编码，逐元素阶段直接输出位模式，无需显式生成指数中间值。实现将索引偏移到 INT4 负半区，通过减 8、舍入与打包得到可按 E2M1 解释的 P4 位模式，具体过程见下文。

| 实现形式 | 局部分数到 P4 的处理方式 |
| --- | --- |
| 原版指数路径 | S16 减局部参考 -> 逐元素 Exp -> BF16 转换 -> FP4 量化 |
| 本算子的直接编码路径 | S16 与局部参考作乘加变换 -> INT4 舍入与编码打包 -> P4 |

`direct_p_softmax` 中的 direct 即指从分数直接生成量化 P 编码。Pscale 保留组间尺度，P4 与 Pscale 共同进入 PV 和行和计算，最终完成行归一化。整个过程面向后续矩阵乘所需的编码与尺度组织数据。

### 计算流程与优化位置

原版 `quant_flash_attn` 的 MXFP4 路径在确定组尺度后，对注意力分数逐元素求指数，再将指数结果依次转换为 BF16 和 FP4 E2M1 编码，并生成配套的共享 scale。本算子把指数计算与编码转换组织为直接编码过程：根据每组分数的共享指数，以乘加变换和整数舍入估计目标 4 bit 编码，再交给矩阵乘与行归一化完成注意力计算。

| 环节 | 原版 MXFP4 路径 | 本算子 |
| --- | --- | --- |
| QK 矩阵乘 | 根据 Q/K 及其 scale 计算注意力分数 | 保留 MXFP4 QK 计算 |
| P 编码生成 | 分组确定尺度，对分数逐元素求指数，再转换为 FP4 | 分组确定共享指数，对分数作乘加变换，再以 INT4 舍入生成 FP4 位模式 |
| P 的数值尺度 | P 编码与共享 scale 配套使用 | 根据组指数和行参考生成 E8M0 Pscale，与 P4 配套使用 |
| PV 与行和 | 由量化 P 同时计算输出分子和行和 | 同样使用本方案生成的 P4/Pscale 计算二者 |
| 输出 | 输出分子除以行和 | 输出分子除以行和，写出 BF16 |

因此，P4 是内部权重的编码，必须结合 Pscale 才能表示参与 PV 的数值；完整的行归一化在 PV 累加后完成。

### 分组参考与编码计算

对一条 Query，沿 Key 方向每 32 个分数组成一个量化组。以下用 $i$ 表示 Query 行，$j$ 表示 Key 位置，$g$ 表示其所属量化组。各符号含义如下。

| 符号 | 含义 |
| --- | --- |
| $A_{ij}$ | Cube 计算得到的 QK 累加结果 |
| $\tau$ | 接口参数 `softmax_scale`，理想分数为 $S_{ij}=\tau A_{ij}$ |
| $H(x)$ | 转换为 FP16 后的值，用于标明中间舍入位置 |
| $T_{ij}$ | 融合注意力缩放和编码系数后，写入 UB 的 FP16 分数 |
| $e_{ig}$ | 该行、该组的共享整数指数 |
| $q_{ij}$ | 直接生成的有符号 INT4 中间编码，其位模式随后按 FP4 E2M1 使用 |
| $B_i$ | 生成 Pscale 使用的行参考，包含编码偏置；不是组内最大分数 |
| $\Sigma_{ig}$ | 该组 Pscale 按 E8M0 解码后的数值 |

当前编码计算的常量定义于 [vf_common_def.h](op_kernel/arch35/vf/vf_common_def.h)，不是调用者可传入的参数。

| 常量 | 当前值 | 用途 |
| --- | --- | --- |
| $a$ | `2.362` | 分数到编码域的斜率 |
| $b$ | `7.29931640625` | 编码域的截距 |
| $h$ | `1.6376953125` | FP16 组步长，对应 $a\ln 2$ 的半精度表示 |
| $r$ | `H(0.6106141805648804)` | 组步长倒数的 FP16 表示，用于选取共享指数 |
| $d$ | `0.70068359375` | 编码偏移 $8-b$ |

在当前默认配置下，`CraFixpipeAffineEll` 将注意力缩放和 $a$ 合成为系数 $\ell$。Cube 的 QK 结果经 Fixpipe 转换为 FP16 时应用该系数，Vector 接收的已经是缩放后的 $T$。按源码的舍入顺序，可表示为：

$$
\ell=H\bigl(H(\tau)\,a\bigr),\qquad T_{ij}=H\bigl(\ell A_{ij}\bigr)
$$

Vector 先求每组 32 个分数的最大值，再乘组步长倒数并向上取整，得到共享指数。随后构造该组的编码参考，并从每个分数中减去此参考：

$$
e_{ig}=\left\lceil H\left(r\max_{j\in g}T_{ij}\right)\right\rceil
$$

$$
L_{ig}=H\bigl(H(e_{ig}h)+d\bigr),\qquad z_{ij}=H(T_{ij}-L_{ig})
$$

最后执行带饱和的有符号 INT4 转换：

$$
q_{ij}=\mathrm{SAT}_{[-8,7]}\bigl(\mathrm{RINT}(z_{ij})\bigr)
$$

其中，`RINT` 对应 `CAST_RINT`，采用最近偶数舍入；`SAT` 对应 `SatMode::SAT`，将结果限制在有符号 INT4 的表示范围。组指数采用的 `CAST_CEIL` 与编码转换的 `CAST_RINT` 含义不同，不能互换。

忽略有限精度舍入时，上述过程可以理解为：

$$
e_{ig}\approx\left\lceil\frac{\max_{j\in g}S_{ij}}{\ln 2}\right\rceil,\qquad
z_{ij}\approx a\bigl(S_{ij}-e_{ig}\ln 2\bigr)+b-8
$$

分组参考把分数平移到非正的局部区间，$a$ 和 $b$ 将该区间映射到少量离散编码。共享指数承担组间数值尺度的变化，乘加与舍入负责组内编码的选择。这一实数形式用于解释设计；实现中的乘法、加法和减法分别以 FP16 舍入，不能将其任意重排为一个实数表达式后视为逐位等价。

### 减 8 编码与 FP4 位模式

FP4 E2M1 的非负数值集合为 $\{0,0.5,1,1.5,2,3,4,6\}$。这些数值不是等间距的，因而 INT4 编码值本身不能直接作为权重使用。

本方案在转换为 INT4 前减去 8，将编码落在有符号 INT4 的负半区。相同的 4 bit 位模式按 E2M1 解释时，最高位成为符号位，低三位选择相应幅值。下表中的 $c=q+8$ 仅用于说明幅值索引，设备上不需要再执行一次加 8。

| 幅值索引 $c$ | INT4 编码 $q$ | 4 bit 位模式 | 按 E2M1 解释的值 $D(q)$ | 幅值 $\nu(c)$ |
| --- | --- | --- | --- | --- |
| 0 | -8 | `1000` | -0 | 0 |
| 1 | -7 | `1001` | -0.5 | 0.5 |
| 2 | -6 | `1010` | -1 | 1 |
| 3 | -5 | `1011` | -1.5 | 1.5 |
| 4 | -4 | `1100` | -2 | 2 |
| 5 | -3 | `1101` | -3 | 3 |
| 6 | -2 | `1110` | -4 | 4 |
| 7 | -1 | `1111` | -6 | 6 |

在理想实数形式下，组参考保证 $S_{ij}-e_{ig}\ln 2\leq 0$，乘加结果的上界为 $b-8\approx-0.70068$，最近偶数舍入后位于负编码区间。较小的分数在下端饱和到 `1000`，按 E2M1 表示零权重。这使低分数截断与编码转换结合在同一步中。

这里的“减 8”是编码域的偏移，不是从指数值或最终概率中减去 8，也不是把 INT4 数值直接作为 P。编码表用于说明位模式的数值含义，实现不需要逐元素执行软件查表。实际实现使用前述 FP16 运算顺序；输入和中间结果仍须满足有限值及表示范围要求。

当前实现保留 E2M1 符号位，不执行逐元素清符号。设正幅值权重为 $w_{ij}=\nu(c_{ij})\Sigma_{ig}$，则内部有符号权重为 $\widetilde P_{ij}=-w_{ij}$。由于 PV 分子和行和均使用同一份权重，在分母非零时有：

$$
\frac{\sum_j(-w_{ij})V_{\mathrm{dq},j,:}}{\sum_j(-w_{ij})}
=\frac{\sum_jw_{ij}V_{\mathrm{dq},j,:}}{\sum_jw_{ij}}
$$

统一负号在归一化中抵消，分子与分母必须同时采用该编码和对应的 scale。权重的数值差异仍由前述编码计算决定。

### Pscale、行参考与归一化

Pscale 由共享指数和行参考共同确定。每组根据共享指数 $e_{ig}$ 和当前行参考 $B_i$ 生成 E8M0 指数字节：

$$
E_{ig}=\mathrm{Cast}_{\mathrm{uint8}}\bigl(H(e_{ig}-B_i)\bigr),\qquad
\Sigma_{ig}=2^{E_{ig}-127}
$$

以上 E8M0 解码式适用于有效的有限 scale 编码。源码在初始化行参考时使用 $B_i=R_i-125+u$，其中 $R_i$ 是二进制指数域中的行参考，$u$ 对应 `CRA_UNIFORM_SHIFT`，当前值为 0。因此，在指数差可表示时：

$$
\Sigma_{ig}=2^{e_{ig}-R_i-2-u},\qquad
\widetilde P_{ij}=D(q_{ij})\,\Sigma_{ig}
$$

式中的 $2^{e_{ig}}$ 恢复组间尺度；其余因子对同一行在同一参考下的分子和分母共同生效。常量 125 与 E8M0 偏置 127 的差对应公共的 $2^{-2}$，无需单独乘回后再归一化。$B_i$ 已包含编码偏置，不能把它直接替换为自然指数域的分数最大值。

在负半区编码有效、scale 未饱和且各分块已转换到同一行参考的条件下，消去共同符号和尺度，可将最终近似概率理解为：

$$
\widehat P_{ij}=
\frac{\nu(c_{ij})\,2^{e_{i,g(j)}}}
{\sum_k\nu(c_{ik})\,2^{e_{i,g(k)}}}
$$

其中 $g(j)$ 表示 Key 位置 $j$ 所属的组。该式说明组内编码和组间指数如何共同决定最终概率；设备实现按 P4/Pscale、PV 累加和行归一化的顺序执行，不显式构造整个概率矩阵。

当前参考调整路径将组内编码与行参考分开维护：P4 的生成依赖 $T$ 和 $e$，Pscale 的生成还依赖 $B$。当参考范围需要调整时，保持 P4 位模式不变，依据新参考重新生成 Pscale。当前参考下已完成的累加分块先与已保存历史合并，再对合并后的 PV 分子与行和施加相同缩放，统一转换到新参考。若参考从 $B_{\mathrm{old}}$ 变为 $B_{\mathrm{new}}$，合并后历史值的变换因子为：

$$
\rho=2^{B_{\mathrm{old}}-B_{\mathrm{new}}},\qquad
N_{\mathrm{hist}}\leftarrow\rho N_{\mathrm{hist}},\quad
l_{\mathrm{hist}}\leftarrow\rho l_{\mathrm{hist}}
$$

其中 $N$ 表示输出分子，$l$ 表示行和。这个过程维护的是不同分块之间的数值参考一致性，仍然使用本方案的近似权重，不会切换为精确指数或 BF16 Attention。合并到同一参考后，最终计算：

$$
N_{i,:}=\sum_j\widetilde P_{ij}V_{\mathrm{dq},j,:},\qquad
l_i=\sum_j\widetilde P_{ij},\qquad
O_{i,:}=N_{i,:}/l_i
$$

实现沿用增广 V 常数通道的方式，在 Cube 的同一次 PV 计算中得到加权分子和行和。128 维输出分子与 1 维行和共同累加，最后由 Vector 执行除法及 BF16 转换。这里的行和来自实际 P4/Pscale；它不是另外用精确指数计算的 Softmax 分母。

### 设备执行流程

当前默认启用 Fixpipe 系数融合及 Q64 优化路径；具体分派仍取决于形状、有效长度和 metadata 任务划分。满足该路径条件时，以 128 条 Query 为一个物理 tile，两个 Vector 子块各处理 64 条 Query；每个 KV tile 包含 256 个 Key，划分为 8 个 32 元素量化组。64 和 128 是内部执行粒度，不限制输入只能包含这些数量的 Query。

```text
Q / K / V 与各自共享 scale（GM）
    |
    v
Cube：MXFP4 QK 矩阵乘，FP32 累加
    |
    v
Fixpipe：融合 attention scale 与 a，QK 结果转换为 FP16
    |
    v
Vector / UB：组内最大值 -> 共享指数 e -> 编码参考 L
    |                                  |
    |                                  v
    |                           分数减 L -> INT4 舍入
    |                                  |
    v                                  v
组指数 e 与行参考 B -> E8M0 Pscale      P4 位模式与布局转换
    |                                  |
    +----------------+-----------------+
                     |
                     v
L1：配套存放 P4 / Pscale，供 Cube 加载
                     |
                     v
Cube / L0C：P4/Pscale × 增广 V，FP32 累加输出分子与行和
                     |
                     v
Vector：合并必要的历史参考 -> 分子 / 行和 -> BF16 输出（GM）
```

Vector 中的四路寄存器处理对应分块数据的加载、最大值归约和编码打包。`castTraitInt4Zero/One/Two/Three` 选择四种打包位置，随后通过 `Or` 合并位模式，并经 `Gather` 转换为后续矩阵乘所需布局；四路使用同一组编码公式和参数。组间处理将下一组最大值归约与当前组编码过程衔接，复用预先得到的组最大值和共享指数。

尾块通过有效 Query/Key 数量控制：无效 Key 不参与有效组最大值，并在编码阶段对应零权重；输出只写回有效 Query。该处理属于物理分块的边界控制，不增加接口层对 attention mask 的支持。

### 设计与源码对应

| 实现部分 | 主要位置与入口 | 对应职责 |
| --- | --- | --- |
| 系数与转换规则 | [vf_common_def.h](op_kernel/arch35/vf/vf_common_def.h)：`CraFixpipeAffineEll`、`castTraitInt4Zero/One/Two/Three` | 定义 $a,b,h,d$，组合缩放系数，确定 INT4 舍入与饱和方式 |
| QK 与 Fixpipe 输出 | [cra_qrow64_v20_cube_methods.h](op_kernel/arch35/cra_qrow64_v20_cube_methods.h)：`Q64V20IssueQK` | QK 矩阵乘，按预量化系数将 FP32 结果写为 UB 中的 FP16 分数 |
| 完整分块的 P4 生成 | [vf_v20_full_tile.h](op_kernel/arch35/vf/vf_v20_full_tile.h)：`DirectPQuery64V20VF` | 组最大值、共享指数、编码计算、INT4 打包及 Pscale 生成 |
| 尾块的 P4 生成 | [vf_softmax_qrow64_v20.h](op_kernel/arch35/vf/vf_softmax_qrow64_v20.h)：带有效长度参数的 `DirectPQuery64V20VF` | 对有效元素执行相同计算，屏蔽物理尾块中的无效位置 |
| 普通分块路径 | [vf_softmax_dn_cast_nz_mxfp4_qs128_kvs256.h](op_kernel/arch35/vf/vf_softmax_dn_cast_nz_mxfp4_qs128_kvs256.h) | 通过相同的组步长、编码偏移及 INT4 转换构造近似 P |
| 参考与历史合并 | [vf_ub_history.h](op_kernel/arch35/vf/vf_ub_history.h)：`RebaseHybridHistoryReferenceVF`、`MergeHybridHistoryVF`、`FinalizeHybridHistoryVF` | 调整行参考、重生成 Pscale，同步处理分子与行和的历史尺度 |
| PV 与行和 | [cra_qrow64_v20_cube_methods.h](op_kernel/arch35/cra_qrow64_v20_cube_methods.h)：`Q64HybridPreparePV`、`Q64HybridCommitPV` | 加载 P4/Pscale，使用增广 V 完成分子和行和的 FP32 累加 |
| 最终归一化 | [cra_qrow64_v20_vector_methods.h](op_kernel/arch35/cra_qrow64_v20_vector_methods.h)：`Q64V20ComputeOutput`；[vf_attenOut_dn_mxfp4.h](op_kernel/arch35/vf/vf_attenOut_dn_mxfp4.h)：`processOut` | 合并历史，以同一行和归一化 128 维分子，转换输出类型 |

## 函数原型

### ACLNN 接口

本目录提供的公开接口声明见 [aclnn_quant_flash_attn_direct_p_softmax.h](op_api/aclnn_quant_flash_attn_direct_p_softmax.h)。第一段接口获取 workspace 大小和执行器，第二段接口在指定 stream 上执行算子。输入 Tensor、输出 Tensor 和配套 metadata 由调用方准备。

```cpp
aclnnStatus aclnnQuantFlashAttnDirectPSoftmaxGetWorkspaceSize(
    const aclTensor* q, const aclTensor* k, const aclTensor* v, const aclTensor* qDescale, const aclTensor* kDescale,
    const aclTensor* vDescale, const aclTensor* blockTableOptional, const aclTensor* pScaleOptional,
    const aclTensor* cuSeqlensQOptional, const aclTensor* cuSeqlensKvOptional, const aclTensor* sequsedQOptional,
    const aclTensor* sequsedKvOptional, const aclTensor* sinksOptional, const aclTensor* attnMaskOptional,
    const aclTensor* metadataOptional, int64_t quantMode, double softmaxScale, int64_t maskMode, int64_t winLeft,
    int64_t winRight, int64_t maxSeqlenQ, int64_t maxSeqlenKV, const char* layoutQ, const char* layoutQDescale,
    const char* layoutKv, const char* layoutOut, bool returnSoftmaxLse, const aclTensor* attnOut,
    const aclTensor* softmaxLseOptional, uint64_t* workspaceSize, aclOpExecutor** executor);

aclnnStatus aclnnQuantFlashAttnDirectPSoftmax(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                              const aclrtStream stream);
```

### Python 封装参考

下列原型和参数表沿用 `quant_flash_attn` 的 Python 封装形式，供上层接入参考。使用这些 Python 接口前，需要上层封装已将新函数关联到上述新 ACLNN 接口；本目录不提供 Python 绑定。配套的 `quant_flash_attn_metadata` 接口继续使用原名称。

调用 `quant_flash_attn_direct_p_softmax` 之前，请先调用配套的 `quant_flash_attn_metadata`，完成任务切分计算。

```python
cann_ops_transformer.quant_flash_attn_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    quant_mode,
    *,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    v_descale=None,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    layout_q="BSND",
    layout_q_descale="BSND",
    layout_kv="BSND",
    layout_out="BSND",
) -> Tensor
```

```python
cann_ops_transformer.quant_flash_attn_direct_p_softmax(
    q,
    k,
    v,
    q_descale,
    k_descale,
    v_descale,
    quant_mode,
    *,
    block_table=None,
    p_scale=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_q_descale="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    return_softmax_lse=False,
) -> (Tensor, Tensor)
```

> [!NOTE]
>
> 调用时必须显式将 `layout_q`、`layout_q_descale`、`layout_kv`、`layout_out` 全部设为 `"BNSD"`，设置 `quant_mode=5`，并传入有效的 metadata。

## 枚举说明

### quant_mode 枚举

本算子仅支持下表所示的量化模式。

| 枚举名 | 值 | 含义 |
| :--- | :---: | :--- |
| `A4C4_QKV_MXFP4_P_MXFP4_SOFTMAX_FP16` | 5 | Q/K/V 使用 MXFP4，P 使用 FP4 编码及配套 scale，P 编码计算采用 FP16 |

### mask_mode 枚举

| 枚举名 | 值 | 含义 |
| :--- | :---: | :--- |
| `NO_MASK` | 0 | 全计算模式 |

当前不支持 CAUSAL、Sliding Window 或自定义 `attn_mask`。

## 基准信息说明

参数约束中，常见字段释义如下：

| 命名 | 含义 |
| :---: | :--- |
| B | Batch，输入样本的批量大小 |
| Q_N | Query 头数 |
| KV_N | Key/Value 头数 |
| N | 当前实现要求 Q_N=KV_N，使用 N 表示相同的头数 |
| Q_S | Q 的物理序列长度 |
| KV_S | K/V 的物理序列长度 |
| D | 每个注意力头的维度，当前固定为 128 |
| G | GQA 分组数，G=Q_N/KV_N，当前固定为 1 |

## 参数说明

### quant_flash_attn_metadata

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 数据格式 | 维度 | 非连续Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| num_heads_q | int | 必选 | Query 头数，须大于 0 | int32 | - | - | - |
| num_heads_kv | int | 必选 | Key/Value 头数，须与 num_heads_q 相等 | int32 | - | - | - |
| head_dim | int | 必选 | 每个注意力头的维度，固定为 128 | int32 | - | - | - |
| quant_mode | int | 必选 | 量化模式，固定为 5 | int32 | - | - | - |
| cu_seqlens_q | Tensor | 可选 | 累积 Q 长度参数；BNSD 常规调用无需传入 | int32 | ND | (B+1,) | × |
| cu_seqlens_kv | Tensor | 可选 | 累积 KV 长度参数；BNSD 常规调用无需传入 | int32 | ND | (B+1,) | × |
| seqused_q | Tensor | 可选 | 每个 batch 的实际 Q 长度 | int32 | ND | (B,) | × |
| seqused_kv | Tensor | 可选 | 每个 batch 的实际 KV 长度 | int32 | ND | (B,) | × |
| v_descale | Tensor | 可选 | V 的反量化 scale；建议与主算子传入同一 Tensor | float8_e8m0 | ND | 见反量化 scale 排布说明 | × |
| batch_size | int | 可选 | Batch 大小；建议显式传入 | int32 | - | - | - |
| max_seqlen_q | int | 可选 | 指定 Q 序列长度；未传 seqused_q 时必须提供有效值 | int32 | - | - | - |
| max_seqlen_kv | int | 可选 | 指定 KV 序列长度；未传 seqused_kv 时必须提供有效值 | int32 | - | - | - |
| mask_mode | int | 可选 | 固定为 0 | int32 | - | - | - |
| win_left | int | 可选 | 当前无 mask 场景使用 -1 | int32 | - | - | - |
| win_right | int | 可选 | 当前无 mask 场景使用 -1 | int32 | - | - | - |
| layout_q | string | 可选 | 显式设置为 BNSD | string | - | - | - |
| layout_q_descale | string | 可选 | 显式设置为 BNSD | string | - | - | - |
| layout_kv | string | 可选 | 显式设置为 BNSD | string | - | - | - |
| layout_out | string | 可选 | 显式设置为 BNSD | string | - | - | - |

### quant_flash_attn_direct_p_softmax

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 数据格式 | 维度 | 非连续Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| q | Tensor | 必选 | MXFP4 量化后的 Q | float4_e2m1 | ND | (B, N, Q_S, D) | × |
| k | Tensor | 必选 | MXFP4 量化后的 K | float4_e2m1 | ND | (B, N, KV_S, D) | × |
| v | Tensor | 必选 | MXFP4 量化后的 V | float4_e2m1 | ND | (B, N, KV_S, D) | × |
| q_descale | Tensor | 必选 | Q 的反量化 scale | float8_e8m0 | ND | (B, N, Q_S, D/64, 2) | × |
| k_descale | Tensor | 必选 | K 的反量化 scale | float8_e8m0 | ND | (B, N, KV_S, D/64, 2) | × |
| v_descale | Tensor | 必选 | V 的反量化 scale | float8_e8m0 | ND | (B, N, ceil(KV_S/64), D, 2)，见下文说明 | × |
| quant_mode | int | 必选 | 固定为 5 | int32 | - | - | - |
| block_table | Tensor | 可选 | 当前不支持 Paged Attention，设为 None | int32 | ND | - | × |
| p_scale | Tensor | 可选 | 当前 MXFP4 路径不使用该输入，设为 None | float32 | ND | (1,) | × |
| cu_seqlens_q | Tensor | 可选 | 累积 Q 长度参数；BNSD 常规调用无需传入 | int32 | ND | (B+1,) | × |
| cu_seqlens_kv | Tensor | 可选 | 累积 KV 长度参数；BNSD 常规调用无需传入 | int32 | ND | (B+1,) | × |
| seqused_q | Tensor | 可选 | 每个 batch 的实际 Q 长度；与 max_seqlen_q 至少提供一个 | int32 | ND | (B,) | × |
| seqused_kv | Tensor | 可选 | 每个 batch 的实际 KV 长度；与 max_seqlen_kv 至少提供一个 | int32 | ND | (B,) | × |
| sinks | Tensor | 可选 | 当前不支持，设为 None | float32 | ND | - | × |
| attn_mask | Tensor | 可选 | 当前无 mask 模式不得提供，设为 None | int8 | ND | - | × |
| metadata | Tensor | 接口可选、当前必传 | 配套 metadata 接口生成的任务切分结果 | int32 | ND | 由配套接口确定，主算子接受一维或二维表示 | × |
| softmax_scale | float | 可选 | QK 分数的缩放系数，必须大于 0；通常设置为 1/sqrt(D) | float32 | - | - | - |
| mask_mode | int | 可选 | 固定为 0 | int32 | - | - | - |
| win_left | int | 可选 | 使用 -1 | int32 | - | - | - |
| win_right | int | 可选 | 使用 -1 | int32 | - | - | - |
| max_seqlen_q | int | 可选 | 指定 Q 长度；使用完整序列时取 Q_S | int32 | - | - | - |
| max_seqlen_kv | int | 可选 | 指定 KV 长度；使用完整序列时取 KV_S | int32 | - | - | - |
| layout_q | string | 可选 | 显式设置为 BNSD | string | - | - | - |
| layout_q_descale | string | 可选 | 显式设置为 BNSD | string | - | - | - |
| layout_kv | string | 可选 | 显式设置为 BNSD | string | - | - | - |
| layout_out | string | 可选 | 显式设置为 BNSD | string | - | - | - |
| return_softmax_lse | bool | 可选 | 当前设为 False，不提供有效的 LSE 输出 | bool | - | - | - |

> [!NOTE]
>
> 上表 q/k/v 的 shape 按 FP4 逻辑元素数描述。下述 Python 封装参考采用 `uint8` 打包存储，每个 byte 存放两个 FP4 元素，Tensor 的末维为 `D/2=64`，对应 `FLOAT4_E2M1` 的逻辑末维 `D=128`。`descale` 每个元素为一个 E8M0 编码字节，不压缩维度。`attn_out` 为 BF16，末维仍为 `D=128`。普通 `uint8` 数值不能当作未经量化的实数输入。

## 返回值说明

以下表格描述 Python 封装的返回约定。ACLNN 接口返回执行状态，`attnOut` 由调用方预先分配并作为输出参数传入；当前不获取 LSE 输出。

### quant_flash_attn_metadata

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 数据格式 | 维度 | 非连续Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| metadata | Tensor | 必选 | 主算子的任务切分元数据 | int32 | ND | 根据配套实现和输入规模确定 | × |

### quant_flash_attn_direct_p_softmax

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 数据格式 | 维度 | 非连续Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| attn_out | Tensor | 必选 | 量化注意力的计算输出 | bfloat16 | ND | (B, N, Q_S, D) | × |
| softmax_lse | Tensor | 保留返回项 | 当前 return_softmax_lse=False，返回空 Tensor | float32 | ND | 空 Tensor | × |

## 约束说明

- 输入和输出必须位于同一 NPU 设备，使用连续的 ND Tensor。
- 当前只支持 `quant_mode=5`、`mask_mode=0`，Q/K/V 及输出采用 BNSD 排布。
- Q、K、V 的 batch 和 head 数必须一致，0<B<65536，Q_N=KV_N>0，D=128；K 与 V 的序列长度必须一致。
- 不支持空 Tensor。必选输入和输出的 shape 不得包含大小为 0 的维度。
- `q_descale`、`k_descale`、`v_descale` 必须提供，数据按 E8M0 编码；不得使用 NaN scale 编码。
- `metadata` 必须提供，主算子与元数据接口须使用配套的兼容版本。禁止将其他输入形状、布局、量化模式或实际序列长度生成的 metadata 直接复用到本次调用。
- `softmax_scale` 必须为正数。需要标准 attention 缩放时，显式传入 `1/sqrt(D)`；默认值 1.0 不会自动转换为 `1/sqrt(D)`。
- `block_table`、`p_scale`、`sinks`、`attn_mask` 均设为 None；`win_left`、`win_right` 设为 -1。
- 当前仅支持前向计算，不提供反向接口。`return_softmax_lse` 固定为 False，LSE 返回项为空。

### 特性参数组

| 特性参数组 | 参数字段 | 当前使用方式 |
| :--- | :--- | :--- |
| 公共参数组 | q、k、v、metadata、softmax_scale、各 layout、attn_out | BNSD，D=128，G=1，metadata 必传 |
| 全量化参数组 | quant_mode、q_descale、k_descale、v_descale、p_scale | quant_mode=5，三份 descale 必传，p_scale=None |
| Mask 参数组 | mask_mode、win_left、win_right、attn_mask | 0、-1、-1、None |
| SeqLens 参数组 | seqused_q、seqused_kv、max_seqlen_q、max_seqlen_kv、cu_seqlens_q、cu_seqlens_kv | BNSD 排布，Q/KV 两侧均须提供有效长度信息 |
| Paged Attention 参数组 | block_table | 不支持，设为 None |
| Sinks 参数组 | sinks | 不支持，设为 None |
| SoftmaxLSE 参数组 | return_softmax_lse、softmax_lse | False，返回空 Tensor |

### 参数组约束

#### 公共参数组

| 参数 | 逻辑 shape | 类型 | 一致性要求 |
| :--- | :--- | :--- | :--- |
| q | (B, N, Q_S, 128) | FLOAT4_E2M1 | B、N 须与 k/v 相同 |
| k | (B, N, KV_S, 128) | FLOAT4_E2M1 | 须与 v 形状相同 |
| v | (B, N, KV_S, 128) | FLOAT4_E2M1 | 须与 k 形状相同 |
| attn_out | (B, N, Q_S, 128) | BFLOAT16 | B、N、Q_S 对应 q |
| metadata | 配套接口生成的一维或二维 Tensor | INT32 | 不为空，内容与当前调用一致 |

#### 全量化参数组

MXFP4 每组 32 个元素共享一个 E8M0 scale。Q/K 沿 D 维分组，V 沿 KV 序列维分组。下表给出完整物理长度参与计算时的排布：

| 参数 | 分组方向 | BNSD 下的 shape |
| :--- | :--- | :--- |
| q_descale | D 维，每 32 个元素一组 | (B, N, Q_S, D/64, 2) |
| k_descale | D 维，每 32 个元素一组 | (B, N, KV_S, D/64, 2) |
| v_descale | KV 序列维，每 32 个元素一组 | (B, N, ceil(KV_S/64), D, 2) |

其中，最后的 2 表示每 64 个元素包含两个 32 元素 scale 组，D=128 时 `D/64=2`。未占满完整分组的尾部需按配套量化工具的要求准备。若使用长度截断，V scale 的分组数及地址排布必须与配套 metadata 和内核采用的 KV 长度一致，不应只改变长度参数而沿用不匹配的 scale 排布。

`p_scale` 不是编码计算系数或内部 P scale 的配置入口，当前场景使用 None。

#### SeqLens 参数组

| 参数 | 类型与 shape | 使用要求 |
| :--- | :--- | :--- |
| seqused_q | INT32，(B,) | 每个 batch 的实际 Q 长度，不得超过 Q 的物理序列长度 |
| seqused_kv | INT32，(B,) | 每个 batch 的实际 KV 长度，不得超过 K/V 的物理序列长度 |
| max_seqlen_q | int | 未传 seqused_q 时必须提供有效 Q 长度；使用完整序列时取 Q_S |
| max_seqlen_kv | int | 未传 seqused_kv 时必须提供有效 KV 长度；使用完整序列时取 KV_S |
| cu_seqlens_q | INT32，(B+1,) | 可选累积长度参数，BNSD 常规调用无需传入 |
| cu_seqlens_kv | INT32，(B+1,) | 可选累积长度参数，BNSD 常规调用无需传入 |

元数据接口与主算子的长度参数应完全一致。算子不能在所有阶段检查长度 Tensor 的实际内容，调用方需保证数值与输入 Tensor 的物理存储一致。初次调用建议不使用截断，令 `max_seqlen_q=Q_S`、`max_seqlen_kv=KV_S`。

## 调用示例

以下为上层 Python 封装已经接入本算子时的调用参考，展示 BNSD、MXFP4、无 mask 的联合调用，使用常量 FP4 编码及 E8M0 scale 编码构造输入。仅编译安装本目录的 ACLNN 算子，不会自动生成示例中的 Python 函数。

```python
import torch
import torch_npu
from cann_ops_transformer.ops import (
    quant_flash_attn_direct_p_softmax,
    quant_flash_attn_metadata,
)

torch_npu.npu.set_device(0)

B = 1
N = 1
D = 128
Q_S = 512
KV_S = 512
device = "npu:0"

# FP4 E2M1 编码 0x2 表示 1.0；每个 byte 打包两个 FP4 元素。
q = torch.full((B, N, Q_S, D // 2), 0x22, dtype=torch.uint8, device=device)
k = torch.full((B, N, KV_S, D // 2), 0x22, dtype=torch.uint8, device=device)
v = torch.full((B, N, KV_S, D // 2), 0x22, dtype=torch.uint8, device=device)

# E8M0 编码 124 表示 2**(124 - 127) = 1/8。
# 下列 uint8 Tensor 存放 scale 的编码字节，由配套扩展解释为 E8M0。
q_descale = torch.full(
    (B, N, Q_S, D // 64, 2), 124, dtype=torch.uint8, device=device
)
k_descale = torch.full(
    (B, N, KV_S, D // 64, 2), 124, dtype=torch.uint8, device=device
)
v_descale = torch.full(
    (B, N, (KV_S + 63) // 64, D, 2), 124, dtype=torch.uint8, device=device
)

metadata = quant_flash_attn_metadata(
    num_heads_q=N,
    num_heads_kv=N,
    head_dim=D,
    quant_mode=5,
    v_descale=v_descale,
    batch_size=B,
    max_seqlen_q=Q_S,
    max_seqlen_kv=KV_S,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    layout_q="BNSD",
    layout_q_descale="BNSD",
    layout_kv="BNSD",
    layout_out="BNSD",
)

attn_out, softmax_lse = quant_flash_attn_direct_p_softmax(
    q,
    k,
    v,
    q_descale,
    k_descale,
    v_descale,
    quant_mode=5,
    metadata=metadata,
    softmax_scale=1.0 / (D ** 0.5),
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=Q_S,
    max_seqlen_kv=KV_S,
    layout_q="BNSD",
    layout_q_descale="BNSD",
    layout_kv="BNSD",
    layout_out="BNSD",
    return_softmax_lse=False,
)

torch_npu.npu.synchronize()
assert attn_out.shape == (B, N, Q_S, D)
assert attn_out.dtype == torch.bfloat16
assert softmax_lse.numel() == 0
assert torch.isfinite(attn_out).all().item()
print("attn_out:", attn_out.shape, attn_out.dtype)
```
