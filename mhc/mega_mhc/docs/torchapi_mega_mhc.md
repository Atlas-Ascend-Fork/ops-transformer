# mega_mhc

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

- 接口功能：MegaMhc默认依次执行MhcPost、MhcPre和RmsNorm，更新残差和混合系数，生成下一子层的输入。默认返回原精度结果（`output_mode = 0`），设置`output_mode = 1`时返回MXFP8量化结果和量化尺度，设置`output_mode = 2`时同时返回原精度结果以及MXFP8量化结果和量化尺度。

  输入归一化（`rms_norm_0`）和中间归一化（`rms_norm_mid`）默认不开启。`rms_norm_0_weight`和`rms_norm_mid_weight`默认为`None`。传入对应权重可开启相应阶段。`num_sinkhorn_iters`默认取`0`（跳过Sinkhorn迭代），设为`20`时对Res分支执行20轮Sinkhorn归一化。

- 计算公式：

  $B$为批大小，$S$为序列长度，$T=B\times S$为展平后的token数，$N$为残差head数，$D$为每个head的隐藏维度。使用BS布局时按下式计算；T布局等价于将$B$、$S$折叠为$T$。$\operatorname{FP32}$表示转换为float32，$\operatorname{Cast}_{dtype(x)}$表示转换为输入x的数据类型。以下`Cast`操作均按`CAST_RINT`舍入，后续计算使用舍入后的值。

  系数下标`[b,s,n,0]`中的最后一维对应单个混合系数，公式中的None表示未传入对应可选Tensor。

  1. **`rms_norm_0`（可选）**

     传入`rms_norm_0_weight`时，沿`x`的最后一维对每个token执行均方根归一化。权重为空时跳过此阶段，令$x\_1=x$。

     $$
     \begin{aligned}
     x\_fp32_{b,s,d} &= \operatorname{FP32}(x_{b,s,d}), \\
     inv\_rms\_0_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{D}\sum_{i=0}^{D-1}x\_fp32_{b,s,i}^{2}+rms\_norm\_eps\right), \\
     x\_1_{b,s,d} &= \operatorname{Cast}_{dtype(x)}\left(x\_fp32_{b,s,d}\cdot inv\_rms\_0_{b,s}\cdot \operatorname{FP32}(rms\_norm\_0\_weight_d)\right).
     \end{aligned}
     $$

  2. **MhcPost**

     将`x_1`与映射后的残差融合，得到`x_fused`。

     $$
     \begin{aligned}
     term1_{b,s,n,d} &= \operatorname{FP32}(post\_mix_{b,s,n,0})\cdot \operatorname{FP32}(x\_1_{b,s,d}), \\
     term2_{b,s,n,d} &= \sum_{j=0}^{N-1}\operatorname{FP32}(comb\_res\_mix_{b,s,j,n})\cdot \operatorname{FP32}(residual_{b,s,j,d}), \\
     x\_fused_{b,s,n,d} &= \operatorname{Cast}_{dtype(x)}\left(term1_{b,s,n,d}+term2_{b,s,n,d}\right).
     \end{aligned}
     $$

     $j$为归约head，$n$为输出head。当前版本要求`comb_res_mix`非空。

  3. **`rms_norm_mid`（可选）**

     传入`rms_norm_mid_weight`时，将每个token的融合残差按head顺序展平为长度$ND$的向量，对整行执行均方根归一化。权重为空时跳过此阶段，令$x\_2=x\_fused$。

     $$
     \begin{aligned}
     x\_flat &= \operatorname{reshape}(\operatorname{FP32}(x\_fused),[B,S,N\cdot D]), \\
     inv\_rms\_mid_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{ND}\sum_{k=0}^{ND-1}x\_flat_{b,s,k}^{2}+rms\_norm\_eps\right), \\
     v_{b,s,k} &= x\_flat_{b,s,k}\cdot inv\_rms\_mid_{b,s}\cdot \operatorname{FP32}(rms\_norm\_mid\_weight_k), \\
     x\_2 &= \operatorname{Cast}_{dtype(x)}\left(\operatorname{reshape}(v,[B,S,N,D])\right).
     \end{aligned}
     $$

     将`x_2`作为`new_residual`输出，并送入MhcPre。

     $$
     new\_residual=x\_2.
     $$

  4. **MhcPre**

     将每个token的残差展平为长度为$N\cdot D$的向量，计算投影结果和混合系数。

     $$
     \begin{aligned}
     x\_2\_rs &= \operatorname{reshape}(\operatorname{FP32}(x\_2),[B,S,N\cdot D]), \\
     inv\_rms\_pre_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{N D}\sum_{k=0}^{ND-1}x\_2\_rs_{b,s,k}^{2}+hc\_norm\_eps\right), \\
     proj\_w &= fn^{T}, \\
     x\_hat &= (x\_2\_rs\cdot proj\_w)\cdot inv\_rms\_pre.
     \end{aligned}
     $$

     矩阵乘$x\_2\_rs\cdot proj\_w$在`inner_precise = 0`时采用FLOAT32计算，在`inner_precise = 1`时采用HF32/2BF16计算，在`inner_precise = 2`时采用3BF16计算（支持在线拆分的2D float32 `fn`，以及bfloat16激活+float32 RMS权重场景下的3D bfloat16离线预打包`fn`）。再将投影结果乘以$inv\_rms\_pre$。该缩放不改变后续加权合并使用的`x_2`。将投影结果和偏置分别按`[N,N,N*N]`切分。

     $$
     (x\_pre,x\_post,x\_comb)=\operatorname{split}(x\_hat,[N,N,N^2]),
     $$

     $$
     (bias\_pre,bias\_post,bias\_res)=\operatorname{split}(mix\_bases,[N,N,N^2]).
     $$

     计算Pre、Post和Res三个分支的混合系数。`num_sinkhorn_iters = 0`时Res分支直接输出`comb_logits`；`num_sinkhorn_iters = 20`时对`comb_logits`执行20轮Sinkhorn迭代并输出归一化后的系数。

     $$
     \begin{aligned}
     pre\_mix_{b,s,n,0} &= \operatorname{sigmoid}(mix\_scales_0\cdot x\_pre_{b,s,n}+bias\_pre_n)+hc\_pre\_eps, \\
     new\_post\_mix_{b,s,n,0} &= hc\_post\_scale\cdot\operatorname{sigmoid}(mix\_scales_1\cdot x\_post_{b,s,n}+bias\_post_n), \\
     x\_comb &= \operatorname{reshape}(x\_comb,[B,S,N,N]), \\
     bias\_res &= \operatorname{reshape}(bias\_res,[N,N]), \\
     comb\_logits_{b,s,i,j} &= mix\_scales_2\cdot x\_comb_{b,s,i,j}+bias\_res_{i,j}, \\
     new\_comb\_res\_mix &= \begin{cases}comb\_logits, & num\_sinkhorn\_iters = 0,\\ \operatorname{Sinkhorn}_{20}(comb\_logits, sinkhorn\_eps), & num\_sinkhorn\_iters = 20.\end{cases}
     \end{aligned}
     $$

     默认使用本次计算的`pre_mix`对各路残差加权求和。传入`shifted_prev_mix`时，直接使用该值作为权重，不再执行Sigmoid或加上`hc_pre_eps`，并通过`new_prev_mix`返回本次计算的`pre_mix`。权重的选择不影响`new_post_mix`和`new_comb_res_mix`。

     $$
     \begin{aligned}
     w &= \begin{cases}pre\_mix, & shifted\_prev\_mix=\mathrm{None},\\shifted\_prev\_mix, & shifted\_prev\_mix\neq\mathrm{None},\end{cases} \\
     h\_in_{b,s,d} &= \operatorname{Cast}_{dtype(x)}\left(\sum_{n=0}^{N-1}w_{b,s,n,0}\cdot\operatorname{FP32}(x\_2_{b,s,n,d})\right).
     \end{aligned}
     $$

  5. **RmsNorm**

     使用`rms_norm_1_weight`对加权合并结果`h_in`进行均方根归一化，并将结果转换为`x`的数据类型。

     $$
     \begin{aligned}
     h\_in\_rms_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{D}\sum_{i=0}^{D-1}\operatorname{FP32}(h\_in_{b,s,i})^{2}+rms\_norm\_eps\right), \\
     h\_in\_f32_{b,s,d} &= \operatorname{FP32}(h\_in_{b,s,d})\cdot h\_in\_rms_{b,s}\cdot \operatorname{FP32}(rms\_norm\_1\_weight_d)\cdot rms\_norm\_scale, \\
     y\_rms &= \operatorname{Cast}_{dtype(x)}(h\_in\_f32).
     \end{aligned}
     $$

     当`output_mode = 0`（默认值）或`output_mode = 2`时，返回原精度结果。

     $$
     y = y\_rms.
     $$

  6. **MXFP8量化（可选）**

     当`output_mode = 1`或`output_mode = 2`时，对$y\_rms$沿D轴进行动态MX量化，返回量化结果`y_quant`和量化尺度`y_scale`（`output_mode = 2`时同时返回原精度`y`）。量化方式固定为OCP，目标类型为FLOAT8_E4M3FN，舍入方式为`rint`。

     将每个token的$y\_rms$沿尾轴按$k=32$个连续元素分组，一组输入$\{V_i\}_{i=1}^{k}$量化为$\{mxscale,\{P_i\}_{i=1}^{k}\}$。对于最大绝对值非零、有限且未触及尺度编码边界的分组，共享指数与量化尺度计算如下：

     $$
     shared\_exp=\left\lfloor\log_2\left(\max_{1\leq i\leq k}|V_i|\right)\right\rfloor-emax,
     $$

     $$
     mxscale=2^{shared\_exp}.
     $$

     $emax$为目标类型最大正规数的指数，FLOAT8_E4M3FN对应$emax=8$。组内每个元素除以共享的$mxscale$，再按`rint`舍入并饱和转换为目标类型：

     $$
     P_i=\operatorname{cast\_to\_dst\_type}\left(\frac{V_i}{mxscale},\mathrm{rint}\right),\qquad i=1,\ldots,k.
     $$

     各组的$P_i$按原顺序组成`y_quant`，每组的$mxscale$以FLOAT8_E8M0编码存入`y_scale`。特殊分组和尾组按以下规则处理。

     - 分组全为0，或有限非零分组的共享指数$shared\_exp\leq -127$时，该组的`y_scale`编码为`0x00`，`y_quant`元素均为0。
     - 分组含NaN、+Inf或-Inf时，该组的`y_scale`编码为`0xff`，默认浮点转换模式下该组的`y_quant`元素均为0。
     - 尾组不足32个元素时补0，量化结果仅保留有效的D个元素。相邻两组的scale成对存储，未使用的scale槽位填入编码`0x00`。

## 函数原型

```python
cann_ops_transformer.mega_mhc(
    x,
    residual,
    post_mix,
    fn,
    mix_scales,
    mix_bases,
    rms_norm_1_weight,
    *,
    comb_res_mix=None,
    shifted_prev_mix=None,
    rms_norm_0_weight=None,
    rms_norm_mid_weight=None,
    rms_norm_eps=1e-6,
    hc_norm_eps=1e-6,
    hc_pre_eps=1e-6,
    inner_precise=0,
    hc_mult=4,
    hc_post_scale=2.0,
    sinkhorn_eps=1e-6,
    num_sinkhorn_iters=0,
    rms_norm_scale=1.0,
    output_mode=0,
) -> tuple[Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]
```

## 参数说明

$N=4$，$Q=N(N+2)=24$，$K=N\cdot D$。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | 必选 | Attention/MLP输出，对应公式中的x。 | FLOAT16、BFLOAT16 | `[B,S,D]`或`[T,D]` |
| residual | Tensor | 必选 | MhcPost算子的残差映射阶段的输入，对应公式中的residual。 | 与x相同 | `[B,S,N,D]`或`[T,N,D]` |
| post_mix | Tensor | 必选 | MhcPost算子的输出融合阶段的输入系数，对应公式中的post_mix。 | float32 | `[B,S,N,1]`或`[T,N,1]` |
| fn | Tensor | 必选 | MhcPre算子的投影阶段权重，对应公式中的fn；转置后参与矩阵乘，分量顺序为Pre、Post、Res。当`x`为bfloat16、RMS权重为float32且`inner_precise`为1或2时，也支持3D离线预打包bfloat16输入。 | float32、bfloat16（仅离线预打包） | `[Q,K]`（在线），或`[2,Q,K]`/`[3,Q,K]`（离线预打包） |
| mix_scales | Tensor | 必选 | MhcPre算子的系数生成阶段的三路缩放系数，对应公式中的mix_scales_0、mix_scales_1、mix_scales_2。 | float32 | `[3]` |
| mix_bases | Tensor | 必选 | MhcPre算子的Pre、Post和Res分支的系数生成阶段的偏置，对应公式中的mix_bases，按[N,N,N²]切分为bias_pre、bias_post、bias_res。 | float32 | `[Q]` |
| rms_norm_1_weight | Tensor | 必选 | RmsNorm的逐通道权重。 | 与x相同或float32 | `[D]` |
| comb_res_mix | Optional[Tensor] | 可选 | MhcPost算子的残差映射阶段的变换矩阵，对应公式中的comb_res_mix；接口默认值为None，本版必须非None。 | float32 | `[B,S,N,N]`或`[T,N,N]` |
| shifted_prev_mix | Optional[Tensor] | 可选 | 外部混合系数，形状与`post_mix`相同。默认为空，使用本次计算的`pre_mix`。非空时直接使用传入值对各路残差加权求和。 | float32 | `[B,S,N,1]`或`[T,N,1]` |
| rms_norm_0_weight | Optional[Tensor] | 可选 | 默认值为`None`。传入权重时开启`rms_norm_0`。 | 与rms_norm_1_weight相同 | `[D]` |
| rms_norm_mid_weight | Optional[Tensor] | 可选 | 默认值为`None`。传入权重时开启`rms_norm_mid`。 | 与rms_norm_1_weight相同 | `[K]` |
| rms_norm_eps | float | 可选 | 各均方根归一化阶段使用的epsilon，默认值为1e-6，转换为float32后须有限且大于0。 | - | - |
| hc_norm_eps | float | 可选 | 默认1e-6，用于计算`x_2`完整N*D行的均方根并缩放投影结果，对应公式中的hc_norm_eps。转为float32后须有限且大于0。 | - | - |
| hc_pre_eps | float | 可选 | 默认1e-6，对应公式中MhcPre算子的Pre分支Sigmoid阶段的输出附加项hc_pre_eps。转为float32后须有限且大于0。 | - | - |
| inner_precise | int | 可选 | 指定MhcPre算子的矩阵乘阶段的计算模式，作用于公式中的x_2_rs与proj_w相乘。默认值为0。0：使用float32计算；1：使用HF32/2BF16计算；2：使用3BF16计算（仅支持bfloat16激活）。 | - | - |
| hc_mult | int | 可选 | 默认值为4。接口分别校验`hc_mult`和`residual`的head维N，两者均须为4，不做联动校验。 | - | - |
| hc_post_scale | float | 可选 | MhcPre算子的Post分支Sigmoid阶段的输出倍率，对应公式中的hc_post_scale；默认值为2.0，转换为float32后须有限。 | - | - |
| sinkhorn_eps | float | 可选 | Sinkhorn迭代数值稳定项，默认值为1e-6。转换为float32后须有限且大于0。 | - | - |
| num_sinkhorn_iters | int | 可选 | Sinkhorn迭代次数，默认值为0。支持0（直接输出`comb_logits`）和20（执行20轮Sinkhorn归一化）。 | - | - |
| rms_norm_scale | float | 可选 | 预留参数，默认值为1.0，本版仅支持1.0。 | - | - |
| output_mode | int | 可选 | 指定输出模式，默认值为0。0：仅输出原精度y；1：仅输出MXFP8的y_quant和y_scale；2：同时输出原精度y以及MXFP8的y_quant和y_scale；其他取值不支持。 | - | - |

## 返回值说明

返回七元组`(new_residual, new_post_mix, new_comb_res_mix, new_prev_mix, y, y_quant, y_scale)`。未启用的可选输出以`None`占位，返回值的数量和顺序保持固定。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| new_residual | Tensor | 必选 | 默认返回MhcPost融合结果。开启`rms_norm_mid`时，返回归一化后的残差。两种情况下均对应`x_2`。 | 与x相同 | `[B,S,N,D]`或`[T,N,D]` |
| new_post_mix | Tensor | 必选 | MhcPre算子的Post分支系数生成阶段的新系数，对应公式中的new_post_mix。 | float32 | `[B,S,N,1]`或`[T,N,1]` |
| new_comb_res_mix | Tensor | 必选 | MhcPre的Res分支输出：`num_sinkhorn_iters = 0`时返回`comb_logits`，`num_sinkhorn_iters = 20`时返回20轮Sinkhorn归一化结果。 | float32 | `[B,S,N,N]`或`[T,N,N]` |
| new_prev_mix | Optional[Tensor] | 可选 | 传入`shifted_prev_mix`时返回本次计算的`pre_mix`，否则为`None`。 | float32 | `[B,S,N,1]`或`[T,N,1]` |
| y | Optional[Tensor] | 可选 | `output_mode = 0`或`2`时返回RmsNorm的原精度结果，否则为`None`。 | 与x相同 | `[B,S,D]`或`[T,D]` |
| y_quant | Optional[Tensor] | 可选 | MXFP8 E4M3FN量化结果，对应公式中的y_quant，由各组P_i按原顺序组成；`output_mode = 1`或`2`时返回Tensor，`output_mode = 0`时返回`None`。 | float8_e4m3fn | `[B,S,D]`或`[T,D]` |
| y_scale | Optional[Tensor] | 可选 | 各32元素分组量化尺度mxscale的E8M0编码，对应公式中的y_scale；相邻两组的scale成对存储。`output_mode = 1`或`2`时返回Tensor，`output_mode = 0`时返回`None`。 | float8_e8m0fnu | `[B,S,ceil(D/64),2]`或`[T,ceil(D/64),2]` |

## 约束说明

- 当前版本仅支持单算子模式下的前向计算，不支持TorchAir图模式或反向梯度。
- `x`的shape须为`[T,D]`或`[B,S,D]`。T、B、S须为正整数，T或B×S不得超过`UINT32_MAX`。D须为[16,16384]内16的倍数。N=4，Q=24，K=4D。
- 所有输入须位于同一NPU，格式为ND。支持非连续输入。带前导维的Tensor须与`x`采用相同的前导维，不支持广播、私有格式或零元素Tensor。
- `x`与`residual`须同为FLOAT16或同为BFLOAT16。`rms_norm_1_weight`的数据类型须与`x`相同或为float32。
- 从`comb_res_mix`起的参数均须按关键字传入。`comb_res_mix`必须传入。
- `rms_norm_0_weight`和`rms_norm_mid_weight`默认为`None`，跳过对应阶段。传入时，shape分别为`[D]`和`[K]`，且数据类型须与`rms_norm_1_weight`一致。
- `hc_mult`和`residual`的head维分别校验，均须为4。`inner_precise`支持0（FLOAT32）、1（HF32/2BF16）和2（3BF16，需`x`为bfloat16）。当`x`为bfloat16、RMS权重为float32且`inner_precise`为1或2时，`fn`支持3D离线预打包bfloat16输入（shape为`[2,Q,K]`或`[3,Q,K]`，其中离线2BF16需满足编译宽度`D∈{2560,3584,5120,6144,7168}`）。`rms_norm_scale`仅支持1.0。
- `num_sinkhorn_iters`支持0和20。`sinkhorn_eps`须与`rms_norm_eps`、`hc_norm_eps`、`hc_pre_eps`一样，在转换为float32后有限且大于0。`hc_post_scale`转换为float32后须有限。
- 三种输出模式均返回`new_residual`、`new_post_mix`和`new_comb_res_mix`。传入`shifted_prev_mix`时，`new_prev_mix`返回本次计算的`pre_mix`，否则为`None`。
- `output_mode`支持0、1和2。默认取0，返回原精度`y`，`y_quant`和`y_scale`为`None`。取1时，`y`为`None`，返回`y_quant`（`torch.float8_e4m3fn`）和`y_scale`（`torch.float8_e8m0fnu`）。取2时同时返回`y`、`y_quant`和`y_scale`。

## 确定性/Batch一致性

- 默认支持确定性计算。默认不支持Batch一致性。

## 调用示例

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  from cann_ops_transformer import mega_mhc

  # 设置设备。
  torch_npu.npu.set_device(0)
  device = "npu:0"
  t, n, d = 1024, 4, 4096
  # 创建输入Tensor。
  x = torch.randn(t, d, device=device, dtype=torch.bfloat16)
  residual = torch.randn(t, n, d, device=device, dtype=x.dtype)
  post_mix = torch.randn(t, n, 1, device=device, dtype=torch.float32)
  comb_res_mix = torch.randn(t, n, n, device=device, dtype=torch.float32)
  fn = torch.randn(n * (n + 2), n * d, device=device, dtype=torch.float32)
  mix_scales = torch.ones(3, device=device, dtype=torch.float32)
  mix_bases = torch.zeros(n * (n + 2), device=device, dtype=torch.float32)
  rms_norm_1_weight = torch.ones(d, device=device, dtype=torch.float32)

  # 调用MegaMhc算子。
  new_residual, new_post_mix, new_comb_res_mix, new_prev_mix, y, y_quant, y_scale = mega_mhc(
      x, residual, post_mix, fn, mix_scales, mix_bases, rms_norm_1_weight,
      comb_res_mix=comb_res_mix, shifted_prev_mix=None,
      rms_norm_0_weight=None, rms_norm_mid_weight=None, hc_mult=n,
      rms_norm_eps=1e-6, hc_norm_eps=1e-6, hc_pre_eps=1e-6,
      inner_precise=0, num_sinkhorn_iters=0, output_mode=0,
  )
  # 检查输出shape及可选输出的组合约束。
  assert new_prev_mix is None
  assert new_post_mix.shape == (t, n, 1)
  assert new_residual.shape == residual.shape
  assert new_comb_res_mix.shape == comb_res_mix.shape
  assert y is not None and y.shape == x.shape and y.dtype == x.dtype
  assert y_quant is None and y_scale is None
  torch_npu.npu.synchronize()
  ```
