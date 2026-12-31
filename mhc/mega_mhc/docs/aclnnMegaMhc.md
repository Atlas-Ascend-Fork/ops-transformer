# aclnnMegaMhc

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

- 接口功能：MegaMhc默认依次执行MhcPost、MhcPre和RmsNorm，更新残差和混合系数，生成下一子层的输入。`outputMode = 0`时返回原精度结果，`outputMode = 1`时返回MXFP8量化结果和量化尺度，`outputMode = 2`时同时返回原精度结果以及MXFP8量化结果和量化尺度。

  输入归一化（`rms_norm_0`）和中间归一化（`rms_norm_mid`）默认不开启。默认路径将`rmsNorm0WeightOptional`和`rmsNormMidWeightOptional`设为`nullptr`。传入对应权重可开启相应阶段。`numSinkhornIters = 0`时跳过Sinkhorn迭代，`numSinkhornIters = 20`时对Res分支执行20轮Sinkhorn归一化。

- 计算公式：

  $B$为批大小，$S$为序列长度，$T=B\times S$为展平后的token数，$N$为残差head数，$D$为每个head的隐藏维度。使用BS布局时按下式计算；T布局等价于将$B$、$S$折叠为$T$。$\operatorname{FP32}$表示转换为float32，$\operatorname{Cast}_{dtype(x)}$表示转换为输入x的数据类型。以下`Cast`操作均按`CAST_RINT`舍入，后续计算使用舍入后的值。

  系数下标`[b,s,n,0]`中的最后一维对应单个混合系数，公式中的nullptr表示未传入对应可选Tensor。

  1. **`rms_norm_0`（可选）**

     传入`rmsNorm0WeightOptional`时，沿`x`的最后一维对每个token执行均方根归一化。权重为空时跳过此阶段，令$x\_1=x$。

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

     $j$为归约head，$n$为输出head。当前版本要求`combResMixOptional`非空。

  3. **`rms_norm_mid`（可选）**

     传入`rmsNormMidWeightOptional`时，将每个token的融合残差按head顺序展平为长度$ND$的向量，对整行执行均方根归一化。权重为空时跳过此阶段，令$x\_2=x\_fused$。

     $$
     \begin{aligned}
     x\_flat &= \operatorname{reshape}(\operatorname{FP32}(x\_fused),[B,S,N\cdot D]), \\
     inv\_rms\_mid_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{ND}\sum_{k=0}^{ND-1}x\_flat_{b,s,k}^{2}+rms\_norm\_eps\right), \\
     v_{b,s,k} &= x\_flat_{b,s,k}\cdot inv\_rms\_mid_{b,s}\cdot \operatorname{FP32}(rms\_norm\_mid\_weight_k), \\
     x\_2 &= \operatorname{Cast}_{dtype(x)}\left(\operatorname{reshape}(v,[B,S,N,D])\right).
     \end{aligned}
     $$

     将`x_2`作为`newResidualOut`输出，并送入MhcPre。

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

     矩阵乘$x\_2\_rs\cdot proj\_w$在`opImplMode = 0`时采用FLOAT32计算，在`opImplMode = 1`时采用HF32/2BF16计算，在`opImplMode = 2`时采用3BF16计算（支持在线拆分的2D FLOAT32 `fn`，以及BFLOAT16激活+FLOAT32 RMS权重场景下的3D BFLOAT16离线预打包`fn`）。再将投影结果乘以$inv\_rms\_pre$。该缩放不改变后续加权合并使用的`x_2`。将投影结果和偏置分别按`[N,N,N*N]`切分。

     $$
     (x\_pre,x\_post,x\_comb)=\operatorname{split}(x\_hat,[N,N,N^2]),
     $$

     $$
     (bias\_pre,bias\_post,bias\_res)=\operatorname{split}(mix\_bases,[N,N,N^2]).
     $$

     计算Pre、Post和Res三个分支的混合系数。`numSinkhornIters = 0`时Res分支直接输出`comb_logits`；`numSinkhornIters = 20`时对`comb_logits`执行20轮Sinkhorn迭代并输出归一化后的系数。

     $$
     \begin{aligned}
     pre\_mix_{b,s,n,0} &= \operatorname{sigmoid}(mix\_scales_0\cdot x\_pre_{b,s,n}+bias\_pre_n)+hc\_pre\_eps, \\
     new\_post\_mix_{b,s,n,0} &= hc\_post\_scale\cdot\operatorname{sigmoid}(mix\_scales_1\cdot x\_post_{b,s,n}+bias\_post_n), \\
     x\_comb &= \operatorname{reshape}(x\_comb,[B,S,N,N]), \\
     bias\_res &= \operatorname{reshape}(bias\_res,[N,N]), \\
     comb\_logits_{b,s,i,j} &= mix\_scales_2\cdot x\_comb_{b,s,i,j}+bias\_res_{i,j}, \\
     new\_comb\_res\_mix &= \begin{cases}comb\_logits, & numSinkhornIters = 0,\\ \operatorname{Sinkhorn}_{20}(comb\_logits, sinkhornEps), & numSinkhornIters = 20.\end{cases}
     \end{aligned}
     $$

     默认使用本次计算的`pre_mix`对各路残差加权求和。传入`shiftedPrevMixOptional`时，直接使用该值作为权重，不再执行Sigmoid或加上`hcPreEps`，并通过`newPrevMixOut`返回本次计算的`pre_mix`。权重的选择不影响`newPostMixOut`和`newCombResMixOut`。

     $$
     \begin{aligned}
     w &= \begin{cases}pre\_mix, & shifted\_prev\_mix=\mathrm{nullptr},\\shifted\_prev\_mix, & shifted\_prev\_mix\neq\mathrm{nullptr},\end{cases} \\
     h\_in_{b,s,d} &= \operatorname{Cast}_{dtype(x)}\left(\sum_{n=0}^{N-1}w_{b,s,n,0}\cdot\operatorname{FP32}(x\_2_{b,s,n,d})\right).
     \end{aligned}
     $$

  5. **RmsNorm**

     使用`rmsNorm1Weight`对加权合并结果`h_in`进行均方根归一化，并将结果转换为`x`的数据类型。

     $$
     \begin{aligned}
     h\_in\_rms_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{D}\sum_{i=0}^{D-1}\operatorname{FP32}(h\_in_{b,s,i})^{2}+rms\_norm\_eps\right), \\
     h\_in\_f32_{b,s,d} &= \operatorname{FP32}(h\_in_{b,s,d})\cdot h\_in\_rms_{b,s}\cdot \operatorname{FP32}(rms\_norm\_1\_weight_d)\cdot rms\_norm\_scale, \\
     y\_rms &= \operatorname{Cast}_{dtype(x)}(h\_in\_f32).
     \end{aligned}
     $$

     当`outputMode = 0`或`outputMode = 2`时，返回原精度结果。

     $$
     y = y\_rms.
     $$

  6. **MXFP8量化（可选）**

     当`outputMode = 1`或`outputMode = 2`时，对$y\_rms$沿D轴进行动态MX量化，返回量化结果`yQuantOut`和量化尺度`yScaleOut`（`outputMode = 2`时同时返回原精度`yOut`）。量化方式固定为OCP，目标类型为FLOAT8_E4M3FN，舍入方式为`rint`。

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

     各组的$P_i$按原顺序组成`yQuantOut`，每组的$mxscale$以FLOAT8_E8M0编码存入`yScaleOut`。特殊分组和尾组按以下规则处理。

     - 分组全为0，或有限非零分组的共享指数$shared\_exp\leq -127$时，该组的`yScaleOut`编码为`0x00`，`yQuantOut`元素均为0。
     - 分组含NaN、+Inf或-Inf时，该组的`yScaleOut`编码为`0xff`，默认浮点转换模式下该组的`yQuantOut`元素均为0。
     - 尾组不足32个元素时补0，量化结果仅保留有效的D个元素。相邻两组的scale成对存储，未使用的scale槽位填入编码`0x00`。

## 函数原型

每个算子分为两段式接口，必须先调用“aclnnMegaMhcGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnMegaMhc”接口执行计算。

```cpp
aclnnStatus aclnnMegaMhcGetWorkspaceSize(
  const aclTensor  *x,
  const aclTensor  *residual,
  const aclTensor  *postMix,
  const aclTensor  *fn,
  const aclTensor  *mixScales,
  const aclTensor  *mixBases,
  const aclTensor  *rmsNorm1Weight,
  const aclTensor  *combResMixOptional,
  const aclTensor  *shiftedPrevMixOptional,
  const aclTensor  *rmsNorm0WeightOptional,
  const aclTensor  *rmsNormMidWeightOptional,
  double           rmsNormEps,
  double           hcNormEps,
  double           hcPreEps,
  int64_t          opImplMode,
  int64_t          hcMult,
  double           hcPostScale,
  double           sinkhornEps,
  int64_t          numSinkhornIters,
  double           rmsNormScale,
  int64_t          outputMode,
  aclTensor        *newResidualOut,
  aclTensor        *newPostMixOut,
  aclTensor        *newCombResMixOut,
  aclTensor        *newPrevMixOut,
  aclTensor        *yOut,
  aclTensor        *yQuantOut,
  aclTensor        *yScaleOut,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnMegaMhc(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnMegaMhcGetWorkspaceSize

- **参数说明**

  N=4，Q=N×(N+2)=24，K=N×D。表中变量均对应功能说明中的公式。

  <table style="table-layout: fixed; width: 1500px">
  <colgroup>
  <col style="width: 220px">
  <col style="width: 100px">
  <col style="width: 300px">
  <col style="width: 360px">
  <col style="width: 170px">
  <col style="width: 80px">
  <col style="width: 180px">
  <col style="width: 90px">
  </colgroup>
  <thead><tr><th>参数名</th><th>输入/输出</th><th>描述</th><th>使用说明</th><th>数据类型</th><th>数据格式</th><th>维度(shape)</th><th>非连续Tensor</th></tr></thead>
  <tbody>
  <tr>
    <td>x（const aclTensor*）</td>
    <td>输入</td>
    <td>Attention/MLP输出，对应公式中的x。</td>
    <td>不支持空Tensor。</td>
    <td>FLOAT16、BFLOAT16</td>
    <td>ND</td>
    <td>[B,S,D]或[T,D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>residual（const aclTensor*）</td>
    <td>输入</td>
    <td>多head残差状态，对应公式中的residual。</td>
    <td>不支持空Tensor。</td>
    <td>与x相同</td>
    <td>ND</td>
    <td>[B,S,N,D]或[T,N,D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>postMix（const aclTensor*）</td>
    <td>输入</td>
    <td>MhcPost算子的输出融合阶段的输入系数，对应公式中的post_mix。</td>
    <td>不支持空Tensor。</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[B,S,N,1]或[T,N,1]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>fn（const aclTensor*）</td>
    <td>输入</td>
    <td>MhcPre算子的投影阶段权重，对应公式中的fn，分量顺序为Pre、Post、Res。</td>
    <td>不支持空Tensor。当x为BFLOAT16、rmsNorm1Weight为FLOAT32且opImplMode为1或2时，也支持3D离线预打包BFLOAT16输入（离线2BF16需满足编译宽度D ∈ {2560, 3584, 5120, 6144, 7168}）。</td>
    <td>FLOAT32、BFLOAT16（仅离线预打包）</td>
    <td>ND</td>
    <td>[Q,K]、[2,Q,K]或[3,Q,K]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>mixScales（const aclTensor*）</td>
    <td>输入</td>
    <td>MhcPre生成Pre、Post、Res三路系数时使用的缩放系数，对应公式中的mix_scales。</td>
    <td>不支持空Tensor。</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[3]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>mixBases（const aclTensor*）</td>
    <td>输入</td>
    <td>MhcPre算子的系数生成阶段的三路偏置，对应公式中的mix_bases，按[N,N,N²]切分。</td>
    <td>不支持空Tensor。</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[Q]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>rmsNorm1Weight（const aclTensor*）</td>
    <td>输入</td>
    <td>RmsNorm的逐通道权重，对应公式中的rms_norm_1_weight。</td>
    <td>不支持空Tensor。</td>
    <td>与x相同或FLOAT32</td>
    <td>ND</td>
    <td>[D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>combResMixOptional（const aclTensor*）</td>
    <td>可选输入</td>
    <td>MhcPost算子的残差映射阶段的变换矩阵，对应公式中的comb_res_mix。</td>
    <td>本版不支持nullptr。</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[B,S,N,N]或[T,N,N]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>shiftedPrevMixOptional（const aclTensor*）</td>
    <td>可选输入</td>
    <td>MhcPre加权合并阶段的外部混合系数，对应公式中的shifted_prev_mix；用于与x_2相乘并沿head维求和，后续rms_norm_1保持执行。</td>
    <td>nullptr时使用本次计算的pre_mix；非空时使用传入值替代pre_mix，形状须与postMix相同，不支持空Tensor。</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[B,S,N,1]或[T,N,1]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>rmsNorm0WeightOptional（const aclTensor*）</td>
    <td>可选输入</td>
    <td>输入RmsNorm的逐通道权重。</td>
    <td>默认路径传入nullptr。传入权重时开启rms_norm_0。</td>
    <td>与rmsNorm1Weight相同</td>
    <td>ND</td>
    <td>[D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>rmsNormMidWeightOptional（const aclTensor*）</td>
    <td>可选输入</td>
    <td>中间RmsNorm的逐通道权重。</td>
    <td>默认路径传入nullptr。传入权重时开启rms_norm_mid。</td>
    <td>与rmsNorm1Weight相同</td>
    <td>ND</td>
    <td>[K]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>rmsNormEps（double）</td>
    <td>输入</td>
    <td>各均方根归一化阶段使用的epsilon，对应公式中的rms_norm_eps。</td>
    <td>建议值为1e-6；转换为FLOAT32后须有限且大于0。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>hcNormEps（double）</td>
    <td>输入</td>
    <td>用于计算x_2完整N*D行的均方根并缩放投影结果，对应公式中的hc_norm_eps。</td>
    <td>建议值为1e-6；转换为FLOAT32后须有限且大于0。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>hcPreEps（double）</td>
    <td>输入</td>
    <td>MhcPre算子的Pre分支Sigmoid阶段的输出附加项，对应公式中的hc_pre_eps。</td>
    <td>建议值为1e-6；转换为FLOAT32后须有限且大于0。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>opImplMode（int64_t）</td>
    <td>输入</td>
    <td>MhcPre算子的矩阵乘阶段的计算模式，作用于公式中的x_2_rs与proj_w相乘。</td>
    <td>0：FLOAT32计算；1：HF32/2BF16计算；2：3BF16计算（仅支持BFLOAT16激活）。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>hcMult（int64_t）</td>
    <td>输入</td>
    <td>残差head数，对应公式中的N。</td>
    <td>仅支持4。接口分别校验hcMult和residual的head维，两者均须为4。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>hcPostScale（double）</td>
    <td>输入</td>
    <td>MhcPre算子的Post分支Sigmoid阶段的输出倍率，对应公式中的hc_post_scale。</td>
    <td>建议值为2.0；转换为FLOAT32后须有限。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>sinkhornEps（double）</td>
    <td>输入</td>
    <td>Sinkhorn迭代数值稳定项。</td>
    <td>建议传入1e-6。转换为FLOAT32后须有限且大于0。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>numSinkhornIters（int64_t）</td>
    <td>输入</td>
    <td>Sinkhorn迭代次数。</td>
    <td>支持0（跳过迭代，直接输出comb_logits）和20（执行20轮Sinkhorn归一化）。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>rmsNormScale（double）</td>
    <td>输入</td>
    <td>预留参数。</td>
    <td>本版仅支持1.0。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>outputMode（int64_t）</td>
    <td>输入</td>
    <td>指定输出模式。0：仅输出原精度结果yOut；1：仅输出MXFP8量化结果yQuantOut及量化尺度yScaleOut；2：同时输出yOut以及yQuantOut、yScaleOut。</td>
    <td>支持0、1和2，其他取值不支持。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>newResidualOut（aclTensor*）</td>
    <td>输出</td>
    <td>默认返回MhcPost融合结果。开启rms_norm_mid时，返回归一化后的残差。两种情况下均对应x_2。</td>
    <td>不支持空Tensor。</td>
    <td>与x相同</td>
    <td>ND</td>
    <td>[B,S,N,D]或[T,N,D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>newPostMixOut（aclTensor*）</td>
    <td>输出</td>
    <td>MhcPre算子的Post分支系数生成阶段的新系数，对应公式中的new_post_mix。</td>
    <td>不支持空Tensor。</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[B,S,N,1]或[T,N,1]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>newCombResMixOut（aclTensor*）</td>
    <td>输出</td>
    <td>MhcPre的Res分支输出，对应公式中的new_comb_res_mix；numSinkhornIters = 0时为comb_logits，numSinkhornIters = 20时为Sinkhorn归一化结果。</td>
    <td>不支持空Tensor。</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[B,S,N,N]或[T,N,N]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>newPrevMixOut（aclTensor*）</td>
    <td>可选输出</td>
    <td>本次MhcPre计算的pre_mix；该输出不回传外部输入shifted_prev_mix。</td>
    <td>shiftedPrevMixOptional非空时必须非空且形状与postMix相同；shiftedPrevMixOptional为nullptr时必须传入nullptr。不支持空Tensor。</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[B,S,N,1]或[T,N,1]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>yOut（aclTensor*）</td>
    <td>可选输出</td>
    <td>RmsNorm算子的rms_norm_1阶段计算并应用倍率后的原精度结果，对应公式中的y。</td>
    <td>outputMode = 0或2时必须提供非空Tensor；outputMode = 1时必须为nullptr。</td>
    <td>与x相同</td>
    <td>ND</td>
    <td>[B,S,D]或[T,D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>yQuantOut（aclTensor*）</td>
    <td>可选输出</td>
    <td>MXFP8 E4M3FN量化结果，对应公式中的y_quant，由各组P_i按原顺序组成。</td>
    <td>outputMode = 1或2时必须提供非空Tensor；outputMode = 0时必须为nullptr。</td>
    <td>FLOAT8_E4M3FN</td>
    <td>ND</td>
    <td>[B,S,D]或[T,D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>yScaleOut（aclTensor*）</td>
    <td>可选输出</td>
    <td>各32元素分组量化尺度mxscale的E8M0编码，对应公式中的y_scale；相邻两组的scale成对存储。</td>
    <td>outputMode = 1或2时必须提供非空Tensor；outputMode = 0时必须为nullptr。</td>
    <td>FLOAT8_E8M0</td>
    <td>ND</td>
    <td>[B,S,ceil(D/64),2]或[T,ceil(D/64),2]</td>
    <td>√</td>
  </tr>
  <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead><tr><th>返回值</th><th>错误码</th><th>描述</th></tr></thead>
  <tbody>
  <tr>
    <td>ACLNN_ERR_PARAM_NULLPTR</td>
    <td>161001</td>
    <td>七个必选输入、combResMixOptional、三个必选输出、workspaceSize或executor存在空指针；outputMode = 0或2时yOut为空指针，或outputMode = 1或2时yQuantOut或yScaleOut为空指针；shiftedPrevMixOptional非空时newPrevMixOut为空指针。</td>
  </tr>
  <tr>
    <td>ACLNN_ERR_PARAM_INVALID</td>
    <td>161002</td>
    <td>输入输出的形状、数据类型、格式或输出指针组合不符合要求。hcMult不为4，opImplMode或outputMode不为0、1或2，rmsNormScale不为1.0，或numSinkhornIters不为0且不为20。任一epsilon转换为FLOAT32后非有限或不大于0，或hcPostScale转换为FLOAT32后非有限。</td>
  </tr>
  </tbody>
  </table>

## aclnnMegaMhc

- **参数说明**

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead><tr><th>参数名</th><th>输入/输出</th><th>描述</th></tr></thead>
  <tbody>
  <tr><td>workspace</td><td>输入</td><td>在Device侧申请的workspace内存地址。</td></tr>
  <tr><td>workspaceSize </td><td>输入</td><td>在Device侧申请的workspace大小，由第一段接口aclnnMegaMhcGetWorkspaceSize获取。</td></tr>
  <tr><td>executor</td><td>输入</td><td> op执行器，包含了算子计算流程。</td></tr>
  <tr><td>stream </td><td>输入</td><td> 指定执行任务的Stream。</td></tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 当前版本仅支持前向计算，不支持反向梯度。
- `x`的shape须为`[T,D]`或`[B,S,D]`。T、B、S须为正整数，T或B×S不得超过`UINT32_MAX`。D须为[16,16384]内16的倍数。N=4，Q=24，K=4D。
- 所有输入须位于同一NPU。输入输出均使用ND格式，支持非连续Tensor。带前导维的Tensor须与`x`采用相同的前导维，不支持广播、私有格式或零元素Tensor。
- `x`与`residual`须同为FLOAT16或同为BFLOAT16。`rmsNorm1Weight`的数据类型须与`x`相同或为FLOAT32。
- `combResMixOptional`必须传入。
- 默认路径中，`rmsNorm0WeightOptional`和`rmsNormMidWeightOptional`均传`nullptr`，跳过对应阶段。传入时，shape分别为`[D]`和`[K]`，且数据类型须与`rmsNorm1Weight`一致。
- `hcMult`和`residual`的head维分别校验，均须为4。`opImplMode`支持0（FLOAT32）、1（HF32/2BF16）和2（3BF16，需`x`为BFLOAT16）。当`x`为BFLOAT16、`rmsNorm1Weight`为FLOAT32且`opImplMode`为1或2时，`fn`支持3D离线预打包BFLOAT16输入（shape为`[2,Q,K]`或`[3,Q,K]`，其中离线2BF16需满足编译宽度`D∈{2560,3584,5120,6144,7168}`）。`rmsNormScale`仅支持1.0。
- `numSinkhornIters`支持0和20。`sinkhornEps`须与`rmsNormEps`、`hcNormEps`、`hcPreEps`一样，在转换为FLOAT32后有限且大于0。`hcPostScale`转换为FLOAT32后须有限。
- `newResidualOut`、`newPostMixOut`和`newCombResMixOut`必须传入。传入`shiftedPrevMixOptional`时，须提供`newPrevMixOut`以接收本次计算的`pre_mix`。否则两者均传`nullptr`。
- `outputMode`支持0、1和2。取0时须提供`yOut`，`yQuantOut`和`yScaleOut`传`nullptr`；取1时须提供`yQuantOut`和`yScaleOut`，`yOut`传`nullptr`；取2时须同时提供`yOut`、`yQuantOut`和`yScaleOut`。
- 算子默认采用确定性实现。默认不保证Batch一致性，且不支持通过`aclrtSetSysParamOpt`开启Batch一致性。

## 调用示例

具体编译与执行过程参见[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

本示例传入`rmsNorm0WeightOptional`以开启输入归一化。将`withMid`设为`true`可开启中间归一化。

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_mega_mhc.h"

bool Check(int status, const char* step)
{
    if (status == 0) {
        return true;
    }
    std::cerr << step << " failed: " << status << std::endl;
    return false;
}

struct Resources {
    bool initialized = false;
    bool deviceSet = false;
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    std::vector<aclTensor*> tensors;
    std::vector<void*> buffers;

    ~Resources()
    {
        // 等待异步任务完成，再释放其引用的资源。
        if (stream != nullptr) {
            Check(aclrtSynchronizeStream(stream), "cleanup aclrtSynchronizeStream");
        }
        for (auto* tensor : tensors) {
            Check(aclDestroyTensor(tensor), "aclDestroyTensor");
        }
        for (auto* buffer : buffers) {
            Check(aclrtFree(buffer), "aclrtFree");
        }
        if (stream != nullptr) {
            Check(aclrtDestroyStream(stream), "aclrtDestroyStream");
        }
        if (deviceSet) {
            Check(aclrtResetDevice(deviceId), "aclrtResetDevice");
        }
        if (initialized) {
            Check(aclFinalize(), "aclFinalize");
        }
    }
};

// 使用0和1初始化输入，FLOAT16的1编码为0x3c00。
aclTensor* CreateTensor(Resources& resources, const std::vector<int64_t>& shape, aclDataType dtype, bool ones = false,
                        bool identity = false)
{
    int64_t count = 1;
    for (auto dim : shape) {
        count *= dim;
    }
    const uint64_t bytes = count * (dtype == ACL_FLOAT16 ? sizeof(uint16_t) : sizeof(float));
    void* deviceData = nullptr;
    if (!Check(aclrtMalloc(&deviceData, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc")) {
        return nullptr;
    }
    resources.buffers.push_back(deviceData);
    std::vector<float> fp32(count, ones ? 1.0f : 0.0f);
    std::vector<uint16_t> fp16(count, ones ? 0x3c00 : 0);
    if (identity) {
        const int64_t n = shape.back();
        for (int64_t offset = 0; offset < count; offset += n * n) {
            for (int64_t head = 0; head < n; ++head) {
                fp32[offset + head * n + head] = 1.0f;
            }
        }
    }
    const void* hostData =
        dtype == ACL_FLOAT16 ? static_cast<const void*>(fp16.data()) : static_cast<const void*>(fp32.data());
    if (!Check(aclrtMemcpy(deviceData, bytes, hostData, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy")) {
        return nullptr;
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t axis = static_cast<int64_t>(shape.size()) - 2; axis >= 0; --axis) {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    aclTensor* tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                        shape.data(), shape.size(), deviceData);
    if (tensor != nullptr) {
        resources.tensors.push_back(tensor);
    }
    return tensor;
}

int Run()
{
    // 初始化运行环境、设备及Stream。
    Resources resources;
    if (!Check(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    resources.initialized = true;
    if (!Check(aclrtSetDevice(resources.deviceId), "aclrtSetDevice")) {
        return 1;
    }
    resources.deviceSet = true;
    if (!Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream")) {
        return 1;
    }

    const int64_t t = 16;
    const int64_t n = 4;
    const int64_t d = 4096;
    const int64_t q = n * n + 2 * n;
    const bool withMid = false;
    const int64_t opImplMode = 0;
    const double rmsNormEps = 1e-6;
    const double hcNormEps = 1e-6;
    const double hcPreEps = 1e-6;
    const int64_t hcMult = n;
    const double hcPostScale = 2.0;
    const double sinkhornEps = 1e-6;
    const int64_t numSinkhornIters = 0;
    const double rmsNormScale = 1.0;
    const int64_t outputMode = 0;

    // 创建输入和输出Tensor。
    auto* x = CreateTensor(resources, {t, d}, ACL_FLOAT16, true);
    auto* residual = CreateTensor(resources, {t, n, d}, ACL_FLOAT16);
    auto* postMix = CreateTensor(resources, {t, n, 1}, ACL_FLOAT, true);
    auto* fn = CreateTensor(resources, {q, n * d}, ACL_FLOAT);
    auto* mixScales = CreateTensor(resources, {3}, ACL_FLOAT, true);
    auto* mixBases = CreateTensor(resources, {q}, ACL_FLOAT);
    auto* rmsNorm1Weight = CreateTensor(resources, {d}, ACL_FLOAT, true);
    auto* combResMixOptional = CreateTensor(resources, {t, n, n}, ACL_FLOAT, false, true);
    const aclTensor* shiftedPrevMixOptional = nullptr;
    auto* rmsNorm0WeightOptional = CreateTensor(resources, {d}, ACL_FLOAT, true);
    aclTensor* rmsNormMidWeightOptional = withMid ? CreateTensor(resources, {n * d}, ACL_FLOAT, true) : nullptr;
    auto* yOut = CreateTensor(resources, {t, d}, ACL_FLOAT16);
    auto* newPostMixOut = CreateTensor(resources, {t, n, 1}, ACL_FLOAT);
    auto* newCombResMixOut = CreateTensor(resources, {t, n, n}, ACL_FLOAT);
    auto* newResidualOut = CreateTensor(resources, {t, n, d}, ACL_FLOAT16);
    aclTensor* newPrevMixOut = nullptr;
    // outputMode=0时输出原精度结果，量化输出传入nullptr。
    aclTensor* yQuantOut = nullptr;
    aclTensor* yScaleOut = nullptr;
    if (x == nullptr || residual == nullptr || postMix == nullptr || fn == nullptr || mixScales == nullptr ||
        mixBases == nullptr || rmsNorm1Weight == nullptr || combResMixOptional == nullptr ||
        rmsNorm0WeightOptional == nullptr || (withMid && rmsNormMidWeightOptional == nullptr) || yOut == nullptr ||
        newPostMixOut == nullptr || newCombResMixOut == nullptr || newResidualOut == nullptr) {
        std::cerr << "CreateTensor failed" << std::endl;
        return 1;
    }

    // 第一段接口获取workspace大小及执行器。
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    if (!Check(aclnnMegaMhcGetWorkspaceSize(x, residual, postMix, fn, mixScales, mixBases, rmsNorm1Weight,
                                            combResMixOptional, shiftedPrevMixOptional, rmsNorm0WeightOptional,
                                            rmsNormMidWeightOptional, rmsNormEps, hcNormEps, hcPreEps, opImplMode,
                                            hcMult, hcPostScale, sinkhornEps, numSinkhornIters, rmsNormScale,
                                            outputMode, newResidualOut, newPostMixOut, newCombResMixOut, newPrevMixOut,
                                            yOut, yQuantOut, yScaleOut, &workspaceSize, &executor),
               "aclnnMegaMhcGetWorkspaceSize")) {
        return 1;
    }
    void* workspace = nullptr;
    if (workspaceSize != 0) {
        if (!Check(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "workspace allocation")) {
            return 1;
        }
        resources.buffers.push_back(workspace);
    }
    // 第二段接口执行计算，等待任务完成。
    if (!Check(aclnnMegaMhc(workspace, workspaceSize, executor, resources.stream), "aclnnMegaMhc") ||
        !Check(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream")) {
        return 1;
    }
    std::cout << "MegaMhc completed: " << (withMid ? "with_mid" : "no_mid") << ", T=" << t << ", N=" << n << ", D=" << d
              << ", outputMode=" << outputMode << std::endl;
    return 0;
}

int main()
{
    return Run();
}
```
