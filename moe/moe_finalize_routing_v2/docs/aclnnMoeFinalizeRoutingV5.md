# aclnnMoeFinalizeRoutingV5

## 产品支持情况

<!-- npu="960" id11 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id11 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- **接口功能**：MoE计算中，最后处理合并MoE FFN的输出结果。相比[aclnnMoeFinalizeRoutingV4](aclnnMoeFinalizeRoutingV4.md)，本接口新增expandedXScaleOptional，用于传入expandedX的反量化系数。
- **计算公式**：

输入为FLOAT16、BFLOAT16、FLOAT32时：

$$
\begin{aligned}
t_{ik} &=
\begin{cases}
i+k\cdot\mathrm{NUM\_ROWS} & \text{dropPadMode }0,1,\\
i\cdot K+k & \text{dropPadMode }2,3,
\end{cases}\\
r_{ik} &= \mathrm{expandedRowIdx}[t_{ik}],\qquad
e_{ik}=\mathrm{expertIdx}[i,k],\qquad
q=e_{ik}-\mathrm{constantExpertStart},\\
c_{ikj} &=
\begin{cases}
0 & \text{丢弃的路由或零计算专家},\\
\mathrm{scales}_{i,k}(x_{i,j}+\mathrm{bias}_{e_{ik},j}) & \text{拷贝专家},\\
\mathrm{scales}_{i,k}(\alpha_{1,q,j}x_{i,j}+\alpha_{2,q,j}v_{q,j}+\mathrm{bias}_{e_{ik},j})
  & \text{常量专家},\\
\mathrm{scales}_{i,k}(\mathrm{expandedX}_{r_{ik},j}+\mathrm{bias}_{e_{ik},j})
  & \text{普通专家},
\end{cases}\\
\mathrm{out}_{i,j} &= x1_{i,j}+x2_{i,j}+\sum_{k=0}^{K-1} c_{ikj}.
\end{aligned}
$$

drop pad模式下，将专家维和容量维展平后按物理行号取值。未传入的共享专家输出和bias按0计算，未传入的路由权重按1计算。

FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2输入的反量化计算公式如下。i为token序号，u为token内的路由序号（取值范围为 `[0, K)`），j为逻辑列。r为物理行号：dropPadMode为0/1时按 `expandedRowIdx[i+u*NUM_ROWS]` 取索引，为2/3时按 `expandedRowIdx[i*K+u]` 取索引。X表示按输入格式解码（FLOAT4_E2M1按E2M1，FLOAT8_E4M3FN、FLOAT8_E5M2按对应的FP8格式），S(r,q)为expandedXScaleOptional中第r行第q个32元素块的E8M0系数。

$$
\mathrm{dequant}(i,u,j)=\mathrm{X}(\mathrm{expandedX}[r,j])\cdot
\mathrm{E8M0}(S(r,\lfloor j/32\rfloor))
$$

路由权重scalesOptional和expertIdxOptional始终按 `[i,u]` 取值，与expandedRowIdx的索引方式无关。

输入为FLOAT4_E2M1时，使用expandedXScaleOptional对expandedX反量化。传入scalesOptional时，每路在反量化并叠加可选bias后乘以对应的路由权重。路由贡献及共享专家输出使用FLOAT32累加，最后转换为BFLOAT16。

输入为FLOAT8_E4M3FN或FLOAT8_E5M2时，使用expandedXScaleOptional对expandedX按32元素块反量化，每块对应一个FLOAT8_E8M0系数，系数与expandedX同物理行（与moe_init_routing_v3的MXFP8 scale输出布局一致）。传入scalesOptional时，每路在反量化并叠加可选bias后乘以对应的路由权重。路由贡献使用FLOAT32累加，最后转换为BFLOAT16。FLOAT8_E4M3FN、FLOAT8_E5M2输入不支持零计算专家、拷贝专家和常量专家。

输入为HIFLOAT4时，使用expandedXScaleOptional对expandedX反量化，反量化公式如下。r、i、u、j的含义同上，HIF4表示按HIFLOAT4格式解码。a、E_b、E_c由expandedXScaleOptional的FLOAT32位模式解出：a为低8位按E6M2解码出的值；E_b为第8–15位中按元素取出的1位，每8个元素共用同一位；E_c为第16–31位中按元素取出的1位，每4个元素共用同一位。

$$
\mathrm{dequant}(i,u,j)=\mathrm{HIF4}(\mathrm{expandedX}[r,j])\cdot 2^{E_b+E_c}\cdot a
$$

expandedXScaleOptional的形状为 `(R, H/64)`，R为expandedX的物理行数，每个scale对应同一物理行中的64个HIFLOAT4元素。传入scalesOptional时，scalesOptional为BFLOAT16类型的路由权重，每路在反量化并叠加可选bias后乘以对应的路由权重。HIFLOAT4反量化及累加沿用BFLOAT16，输出为BFLOAT16。HIFLOAT4输入不支持零计算专家、拷贝专家和常量专家。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnMoeFinalizeRoutingV5GetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnMoeFinalizeRoutingV5”接口执行计算。

```c++
aclnnStatus aclnnMoeFinalizeRoutingV5GetWorkspaceSize(
    const aclTensor *expandedX,
    const aclTensor *expandedRowIdx,
    const aclTensor *x1Optional,
    const aclTensor *x2Optional,
    const aclTensor *biasOptional,
    const aclTensor *scalesOptional,
    const aclTensor *expertIdxOptional,
    const aclTensor *xOptional,
    const aclTensor *alpha1Optional,
    const aclTensor *alpha2Optional,
    const aclTensor *vOptional,
    const aclTensor *expandedXScaleOptional,
    int64_t           dropPadMode,
    const aclIntArray *zeroExpertRange,
    const aclIntArray *copyExpertRange,
    const aclIntArray *constantExpertRange,
    int64_t           k,
    const aclTensor *out,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```c++
aclnnStatus aclnnMoeFinalizeRoutingV5(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnMoeFinalizeRoutingV5GetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1522px"><colgroup>
  <col style="width: 170px">
  <col style="width: 120px">
  <col style="width: 315px">
  <col style="width: 231px">
  <col style="width: 210px">
  <col style="width: 121px">
  <col style="width: 210px">
  <col style="width: 145px">
  </colgroup>
  <thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
    <th>使用说明</th>
    <th>数据类型</th>
    <th>数据格式</th>
    <th>维度(shape)</th>
    <th>非连续Tensor</th>
  </tr></thead>
  <tbody>
  <tr>
    <td>expandedX(aclTensor*)</td>
    <td>输入</td>
    <td>公式中的expandedX，MoE的FFN输出。</td>
    <td>-</td>
    <td>FLOAT16、BFLOAT16、FLOAT32、HIFLOAT4、FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2</td>
    <td>ND</td>
    <td>drop less场景：(NUM_ROWS * K, H)，<br>drop pad场景：(E, C, H)。<br>输入为HIFLOAT4时，dropPadMode为0/2时为 (R, H)，为1/3时为 (E, C, H)，R=E*C，H必须为64的倍数。输入为FLOAT4_E2M1时，dropPadMode为0/2时为 (R, H)，为1/3时为 (E, C, H)，R=E*C。输入为FLOAT8_E4M3FN/FLOAT8_E5M2时，dropPadMode为0/2时为 (R, H)（R为物理行数，可小于NUM_ROWS*K），为1/3时为 (E, C, H)（R=E*C）。</td>
    <td>√；HIFLOAT4、FLOAT4_E2M1和FLOAT8_E4M3FN/FLOAT8_E5M2输入必须连续</td>
  </tr>
  <tr>
    <td>expandedRowIdx(aclTensor*)</td>
    <td>输入</td>
    <td>公式中的expandedRowIdx。</td>
    <td>非量化输入时，模式0、2的取值范围为<code>[0, NUM_ROWS * K - 1]</code>，模式1、3的取值范围为<code>[-1, E * C - 1]</code>，其中<code>-1</code>表示丢弃该路由。</td>
    <td>INT32</td>
    <td>ND</td>
    <td>(NUM_ROWS * K)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>x1Optional(aclTensor*)</td>
    <td>输入</td>
    <td>公式中的x1，表示第一个共享专家。</td>
    <td>-</td>
    <td>与expandedX一致。输入为HIFLOAT4、FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时为BFLOAT16。</td>
    <td>ND</td>
    <td>与out一致。</td>
    <td>√</td>
  </tr>
  <tr>
    <td>x2Optional(aclTensor*)</td>
    <td>输入</td>
    <td>公式中的x2，表示第二个共享专家。</td>
    <td>-</td>
    <td>与expandedX一致。输入为HIFLOAT4、FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时为BFLOAT16。</td>
    <td>ND</td>
    <td>与out一致。</td>
    <td>√</td>
  </tr>
  <tr>
    <td>biasOptional(aclTensor*)</td>
    <td>输入</td>
    <td>公式中的bias，表示偏置量。</td>
    <td>-</td>
    <td>与expandedX一致。输入为HIFLOAT4、FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时为BFLOAT16。</td>
    <td>ND</td>
    <td>(E, H)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>scalesOptional(aclTensor*)</td>
    <td>输入</td>
    <td>公式中的路由权重。</td>
    <td>可选参数。</td>
    <td>FLOAT16、BFLOAT16、FLOAT32。当expandedX输入为FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时，路由权重仅支持FLOAT32；输入为HIFLOAT4时，路由权重仅支持BFLOAT16。</td>
    <td>ND</td>
    <td>(NUM_ROWS, K)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>expertIdxOptional(aclTensor*)</td>
    <td>输入</td>
    <td>公式中的expertIdx。</td>
    <td>Tensor中的值取值范围是[0, E-1]。</td>
    <td>INT32</td>
    <td>ND</td>
    <td>(NUM_ROWS, K)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>xOptional(aclTensor*)</td>
    <td>输入</td>
    <td>拷贝专家和常量专家使用的原始token输入。</td>
    <td>HIFLOAT4、MXFP4（FLOAT4_E2M1）和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须传入 <code>nullptr</code>。</td>
    <td>非量化输入时与expandedX一致。</td>
    <td>ND</td>
    <td>(NUM_ROWS, H)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>alpha1Optional(aclTensor*)</td>
    <td>输入</td>
    <td>常量专家对原始token输入的缩放系数。</td>
    <td>HIFLOAT4、MXFP4（FLOAT4_E2M1）和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须传入<code>nullptr</code>。与constantExpertRange的配合要求见<a href="#约束说明">约束说明</a>。</td>
    <td>非量化输入时与expandedX一致。</td>
    <td>ND</td>
    <td>(constantExpertEnd - constantExpertStart, H)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>alpha2Optional(aclTensor*)</td>
    <td>输入</td>
    <td>常量专家对偏移向量的缩放系数。</td>
    <td>HIFLOAT4、MXFP4（FLOAT4_E2M1）和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须传入<code>nullptr</code>。与constantExpertRange的配合要求见<a href="#约束说明">约束说明</a>。</td>
    <td>非量化输入时与expandedX一致。</td>
    <td>ND</td>
    <td>(constantExpertEnd - constantExpertStart, H)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>vOptional(aclTensor*)</td>
    <td>输入</td>
    <td>常量专家的偏移向量。</td>
    <td>HIFLOAT4、MXFP4（FLOAT4_E2M1）和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须传入<code>nullptr</code>。与constantExpertRange的配合要求见<a href="#约束说明">约束说明</a>。</td>
    <td>非量化输入时与expandedX一致。</td>
    <td>ND</td>
    <td>(constantExpertEnd - constantExpertStart, H)</td>
    <td>√</td>
  </tr>
  <tr>
    <td>expandedXScaleOptional(aclTensor*)</td>
    <td>输入</td>
    <td>expandedX的反量化系数。输入为HIFLOAT4、FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时必传，其他支持的输入类型会忽略此参数。</td>
    <td>-</td>
    <td>FLOAT8_E8M0、FLOAT32</td>
    <td>ND</td>
    <td>HIFLOAT4：(R, H/64)，类型为FLOAT32。<br>FLOAT4_E2M1：(R, ceil(H/64), 2)，类型为FLOAT8_E8M0。<br>FLOAT8_E4M3FN/FLOAT8_E5M2：(R, CeilAlign(CeilDiv(H, 32), 2))，类型为FLOAT8_E8M0。<br>R为expandedX物理行数，数据与scale同物理行：输入为HIFLOAT4时每行scale对应一行中64个连续元素，其他类型对应32个连续元素。</td>
    <td>×</td>
  </tr>
  <tr>
    <td>dropPadMode(int64_t)</td>
    <td>输入</td>
    <td>表示是否支持丢弃模式，以及expandedRowIdx的排列方式。</td>
    <td>取值范围为[0, 3]。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>zeroExpertRange(aclIntArray*)</td>
    <td>输入</td>
    <td>可选参数。零计算专家的左闭右开区间<code>[zeroExpertStart, zeroExpertEnd)</code>。</td>
    <td>HIFLOAT4、MXFP4（FLOAT4_E2M1）和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须传入<code>nullptr</code>、空数组或长度为2且值为<code>[-1, -1]</code>的数组（未设置）。非量化输入的区间值域见<a href="#约束说明">约束说明</a>。</td>
    <td>-</td>
    <td>2</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>copyExpertRange(aclIntArray*)</td>
    <td>输入</td>
    <td>可选参数。拷贝专家的左闭右开区间<code>[copyExpertStart, copyExpertEnd)</code>。</td>
    <td>HIFLOAT4、MXFP4（FLOAT4_E2M1）和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须传入<code>nullptr</code>、空数组或长度为2且值为<code>[-1, -1]</code>的数组（未设置）。非量化输入的区间值域见<a href="#约束说明">约束说明</a>。</td>
    <td>-</td>
    <td>2</td>
    <td>-</td>
    <td>-</td>
  </tr>
    <tr>
    <td>constantExpertRange(aclIntArray*)</td>
    <td>输入</td>
    <td>可选参数。常量专家的左闭右开区间<code>[constantExpertStart, constantExpertEnd)</code>。</td>
    <td>HIFLOAT4、MXFP4（FLOAT4_E2M1）和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须传入<code>nullptr</code>、空数组或长度为2且值为<code>[-1, -1]</code>的数组（未设置）。非量化输入的区间值域见<a href="#约束说明">约束说明</a>。</td>
    <td>-</td>
    <td>2</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>k(int64_t)</td>
    <td>输入</td>
    <td>表示每个token选出的top-K专家个数。</td>
    <td>scalesOptional不为空时，K取scalesOptional的shape第二维，若k>1则校验k必须与之一致；scalesOptional为空时，直接使用k推导输出shape。调用本接口时k为必填参数；传入scalesOptional而不需要显式指定K时，k传1即可；scalesOptional为空时k必须大于0。该规则对非量化输入与HIFLOAT4、FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2输入相同；量化输入另要求索引长度能被K整除，NUM_ROWS由索引长度除以K得到，scalesOptional若传入，其shape必须为(NUM_ROWS, K)。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>out(aclTensor*)</td>
    <td>输出</td>
    <td>公式中的输出。</td>
    <td>-</td>
    <td>与expandedX一致。输入为HIFLOAT4、FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时为BFLOAT16。</td>
    <td>ND</td>
    <td>(NUM_ROWS, H)</td>
    <td>×</td>
  </tr>
  <tr>
    <td>workspaceSize(uint64_t)</td>
    <td>输出</td>
    <td>返回需要在Device侧申请的workspace大小。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>executor(aclOpExecutor**)</td>
    <td>输出</td>
    <td>返回op执行器，包含了算子计算流程。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  </tbody></table>

  <!-- npu="A3,910b" id7 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
    - expandedX要求是一个2D/3D的Tensor，支持的数据类型为FLOAT16、BFLOAT16、FLOAT32，支持drop less和drop pad场景。
    - scalesOptional：混合精度模式下，支持expandedX为BFLOAT16时scalesOptional为FLOAT32；非混合精度模式下，数据类型要求与expandedX一致。
    - xOptional、alpha1Optional、alpha2Optional、vOptional、zeroExpertRange、copyExpertRange、constantExpertRange仅支持传入nullptr。
  <!-- end id7 -->
  <!-- npu="950,960" id8 -->
  - <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：
    - expandedX要求是一个2D/3D的Tensor，支持的数据类型为FLOAT16、BFLOAT16、FLOAT32、FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2，支持drop less和drop pad场景。
    - scalesOptional数据类型可以与expandedX不一致。
  <!-- end id8 -->
  <!-- npu="960" id12 -->
  - <term>Ascend 960DT系列产品</term>：在上述类型之外，expandedX还支持HIFLOAT4，此时scalesOptional为可选的BFLOAT16路由权重。HIFLOAT4输入仅在该产品上支持。
  <!-- end id12 -->
  <!-- npu="310p" id9 -->
  - <term>Atlas推理系列产品</term>：
    - expandedX要求是一个2D的Tensor，数据类型支持FLOAT16、FLOAT32，shape要求尾轴H为32对齐。
    - x1Optional、x2Optional、biasOptional、expertIdxOptional仅支持传入nullptr
    - xOptional、alpha1Optional、alpha2Optional、vOptional、zeroExpertRange、copyExpertRange、constantExpertRange仅支持传入nullptr
    - 仅支持dropPadMode传入2。
    - scalesOptional数据类型支持FLOAT16、FLOAT32，且需要与expandedX一致。
  <!-- end id9 -->

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 253px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
    <th>返回值</th>
    <th>错误码</th>
    <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
    <td>ACLNN_ERR_PARAM_NULLPTR</td>
    <td>161001</td>
    <td>传入的必选输入、必选输出或者必选属性，是空指针。</td>
    </tr>
    <tr>
    <td>ACLNN_ERR_PARAM_INVALID</td>
    <td>161002</td>
    <td>输入和输出的数据类型、数据格式或维度不在支持的范围之内。</td>
    </tr>
    <tr>
    <td rowspan="2">ACLNN_ERR_INNER_TILING_ERROR</td>
    <td rowspan="2">561002</td>
    <td>多个输入Tensor之间的shape信息不匹配。</td>
    </tr>
    <tr>
    <td>输入属性和输入Tensor之间的shape信息不匹配。</td>
    </tr>
  </tbody></table>

## aclnnMoeFinalizeRoutingV5

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1179px"> <colgroup>
  <col style="width: 169px">
  <col style="width: 130px">
  <col style="width: 880px">
  </colgroup>
  <thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
  </tr></thead>
  <tbody>
  <tr>
    <td>workspace</td>
    <td>输入</td>
    <td>在Device侧申请的workspace内存地址。</td>
  </tr>
  <tr>
    <td>workspaceSize</td>
    <td>输入</td>
    <td>在Device侧申请的workspace大小，由第一段接口<code>aclnnMoeFinalizeRoutingV5GetWorkspaceSize</code>获取。</td>
  </tr>
  <tr>
    <td>executor</td>
    <td>输入</td>
    <td>op执行器，包含了算子计算流程。</td>
  </tr>
  <tr>
    <td>stream</td>
    <td>输入</td>
    <td>指定执行任务的Stream。</td>
  </tr>
  </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

1. 确定性计算：
    - aclnnMoeFinalizeRoutingV5默认确定性实现。

2. NUM\_ROWS：表示行数；
    - K：表示从总的专家E中选出K个专家。
    - H：表示hidden size，即每个token序列长度，为列数。
    - E：表示expert num，即专家数，E需要大于等于K。
    - C：表示expert capacity，即专家处理token数量的能力阈值。

3. 非量化输入时，如果`NUM_ROWS`或`H`为0，请传入形状为`(NUM_ROWS, H)`的空`out`。参数校验通过后，ACLNN跳过算子内核执行。

4. 在x1Optional参数未输入的情况下，x2Optional参数也不能输入。

5. K的确定规则对所有输入类型相同：scalesOptional不存在时，K由属性k决定（此时k须大于0；只传入scalesOptional而不指定K时，k传1即可）。scalesOptional存在时，K取scalesOptional的shape第二维，若k大于1，则校验k必须与之一致。

6. biasOptional存在时，expertIdxOptional必须同时存在。

7. dropPadMode的取值与含义对应如下：
    - 0：drop less场景，expandedRowIdx按**列**排列（与[aclnnMoeInitRouting](../../moe_init_routing/docs/aclnnMoeInitRouting.md)输出格式对应）。
    - 1：drop pad场景，expandedRowIdx按**列**排列（与[aclnnMoeInitRouting](../../moe_init_routing/docs/aclnnMoeInitRouting.md)输出格式对应）。
    - 2：drop less场景，expandedRowIdx按**行**排列（与[aclnnMoeInitRoutingV2](../../moe_init_routing_v2/docs/aclnnMoeInitRoutingV2.md)输出格式对应）。
    - 3：drop pad场景，expandedRowIdx按**行**排列（与[aclnnMoeInitRoutingV2](../../moe_init_routing_v2/docs/aclnnMoeInitRoutingV2.md)输出格式对应）。

    <!-- npu="950,960" id10 -->
8. <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：非量化输入支持零计算专家、拷贝专家、常量专家特性，xOptional、alpha1Optional、alpha2Optional、vOptional、zeroExpertRange、copyExpertRange、constantExpertRange支持传入非空值，zeroExpertRange、copyExpertRange、constantExpertRange专家范围不能重叠。
    - 三个专家区间均为左闭右开的`[start, end)`，要求`0 <= start < end`。当E可确定时，还要求`end <= E`。传入bias时，E取其第0维。drop pad模式下，E取expandedX的第0维，与bias的第0维一致（若传入bias）。
    - 启用常量专家计算时，传入`constantExpertRange`、`expertIdxOptional`、`xOptional`、`alpha1Optional`、`alpha2Optional`和`vOptional`。后三项的第0维均为区间长度`end - start`。未设置该区间时，省略这三个张量，或在非量化输入场景下传入形状为`(0, H)`的空张量。
    <!-- end id10 -->

9. 输入为量化类型（`FLOAT4_E2M1`、`FLOAT8_E4M3FN`、`FLOAT8_E5M2`、`HIFLOAT4`）时，下面的约束对四种类型都适用；各类型特有的约束见第10、11、12条。
    - 不支持零计算专家、拷贝专家和常量专家。xOptional、alpha1Optional、alpha2Optional、vOptional必须传入nullptr，zeroExpertRange、copyExpertRange、constantExpertRange表示未设置，必须传入nullptr、空数组或长度为2且值为[-1,-1]的数组。
    - K的规则与非量化输入相同：scalesOptional传入时K取其shape第二维（要求为2D），若显式传入k>1则k必须等于K；scalesOptional未传入时K取k（此时k必须大于0）。K须大于0且索引长度能被K整除，NUM_ROWS由索引长度除以K得到。
    - 调用本接口时k为必填参数。传入scalesOptional而未显式指定K时，k传1即可（1也是torch接口的默认值），此时K取scalesOptional的shape第二维；不要理解为可以不传k。
    - expandedXScaleOptional必传，与expandedX同物理行。R为expandedX的物理行数（dropless 2D为dim0，drop/pad 3D为E*C），可以小于NUM_ROWS*K；指向 `[0,R)` 之外的路由整路跳过，包括bias。expandedX和expandedXScaleOptional必须为连续ND Tensor。
    - 路由索引：dropPadMode为0/1时按 `expandedRowIdx[i+u*NUM_ROWS]` 取索引，为2/3时按 `expandedRowIdx[i*K+u]` 取索引，其中i为token序号，u为token内的路由序号。
    - x1Optional/x2Optional为 `(NUM_ROWS,H)`，biasOptional为 `(E,H)`，均使用BFLOAT16。biasOptional依赖INT32的expertIdxOptional `(NUM_ROWS,K)`，有效专家索引在 `[0,E)`。out为连续ND Tensor，shape为 `(NUM_ROWS,H)`，固定输出BFLOAT16。

10. 输入为 `FLOAT4_E2M1` 时，除第9条的公共约束外：
    - H为逻辑元素数，必须为正偶数；每字节低4 bit对应偶数列，高4 bit对应奇数列。
    - expandedXScaleOptional为 `(R,ceil(H/64),2)`，类型为FLOAT8_E8M0。行尾无对应数据的预留scale不参与计算；每个scale对应同一物理行中的32个元素。
    - scalesOptional为FLOAT32的路由权重。路由贡献及共享专家输出使用FLOAT32累加，最后转换为BFLOAT16。

11. 输入为 `FLOAT8_E4M3FN` 或 `FLOAT8_E5M2` 时，除第9条的公共约束外：
    - H为正整数，不要求为32的整数倍。
    - expandedXScaleOptional为 `(R, CeilAlign(CeilDiv(H, 32), 2))`，类型为FLOAT8_E8M0（与moe_init_routing_v3的MXFP8 scale输出布局一致），每行scale对应一行中32个连续元素，末尾不足32的块单独占一个scale。
    - scalesOptional为FLOAT32的路由权重。路由贡献使用FLOAT32累加，最后转换为BFLOAT16。

    <!-- npu="960" id13 -->
12. 输入为 `HIFLOAT4` 时，除第9条的公共约束外：
    - 仅在<term>Ascend 960DT系列产品</term>上支持。
    - H为逻辑元素数，必须为64的正整数倍；每字节低4 bit对应偶数列，高4 bit对应奇数列。
    - expandedXScaleOptional为 `(R, H/64)`，类型为FLOAT32，每个scale对应同一物理行中的64个HIFLOAT4元素。
    - scalesOptional为可选的 `(NUM_ROWS,K)` BFLOAT16路由权重。反量化和累加使用BFLOAT16，输出为BFLOAT16。
    <!-- end id13 -->

## 调用示例

以下示例使用FLOAT4_E2M1输入和FLOAT8_E8M0反量化系数。具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include "acl/acl.h"
#include "aclnnop/aclnn_moe_finalize_routing_v5.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}
int Init(int32_t deviceId, aclrtStream* stream) {
    // 固定写法，资源初始化
    auto  ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
    auto size = hostData.size() * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return *tensor == nullptr ? ACL_ERROR_INVALID_PARAM : ACL_SUCCESS;
}

int main() {
  // 1.（固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  // check根据自己的需要处理
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造两条路由的 FP4 输入，描述符记录逻辑形状，每个字节存两个 E2M1 元素。
  std::vector<int64_t> expandedXShape = {2, 4};
  std::vector<uint8_t> expandedXHostData = {0x22, 0x22, 0x44, 0x44};  // 两行分别填入 1 和 2
  std::vector<int64_t> expandedXScaleShape = {2, 1, 2};  // (R, ceil(H/64), 2)
  std::vector<uint8_t> expandedXScaleHostData = {127, 127, 128, 127};  // 两行实际使用的 scale 分别为 1 和 2
  std::vector<int64_t> expandedRowIdxShape = {2};
  std::vector<int32_t> expandedRowIdxHostData = {0, 1};
  std::vector<int64_t> outShape = {1, 4};
  std::vector<uint16_t> outHostData(GetShapeSize(outShape));  // BFLOAT16 的原始位模式
  void *expandedXAddr = nullptr, *expandedXScaleAddr = nullptr, *expandedRowIdxAddr = nullptr, *outDeviceAddr = nullptr;
  aclTensor *expandedX = nullptr, *expandedXScale = nullptr, *expandedRowIdx = nullptr, *out = nullptr;

  ret = CreateAclTensor(expandedXHostData, expandedXShape, &expandedXAddr, ACL_FLOAT4_E2M1, &expandedX);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(expandedXScaleHostData, expandedXScaleShape, &expandedXScaleAddr,
                        ACL_FLOAT8_E8M0, &expandedXScale);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(expandedRowIdxHostData, expandedRowIdxShape, &expandedRowIdxAddr,
                        ACL_INT32, &expandedRowIdx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, ACL_BF16, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用算子接口。特殊专家输入和三个区间均传 nullptr。
  int64_t dropPadMode = 2;
  int64_t k = 2;
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnMoeFinalizeRoutingV5GetWorkspaceSize(expandedX, expandedRowIdx, nullptr, nullptr, nullptr, nullptr,
                                                 nullptr, nullptr, nullptr, nullptr, nullptr, expandedXScale,
                                                 dropPadMode, nullptr, nullptr, nullptr, k, out, &workspaceSize,
                                                 &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeFinalizeRoutingV5GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // 调用aclnnMoeFinalizeRoutingV5第二段接口
  ret = aclnnMoeFinalizeRoutingV5(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeFinalizeRoutingV5 failed. ERROR: %d\n", ret); return ret);

  // 4.（固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 读取 BFLOAT16 输出。每个元素的预期值为 1 * 1 + 2 * 2 = 5。
  const size_t outBytes = outHostData.size() * sizeof(outHostData[0]);
  ret = aclrtMemcpy(outHostData.data(), outBytes, outDeviceAddr, outBytes, ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (size_t i = 0; i < outHostData.size(); ++i) {
      uint32_t bits = static_cast<uint32_t>(outHostData[i]) << 16;
      float value;
      std::memcpy(&value, &bits, sizeof(value));
      LOG_PRINT("result[%zu] is: %f\n", i, value);
  }

  // 6. 释放资源。
  aclDestroyTensor(expandedX);
  aclDestroyTensor(expandedXScale);
  aclDestroyTensor(expandedRowIdx);
  aclDestroyTensor(out);
  aclrtFree(expandedXAddr);
  aclrtFree(expandedXScaleAddr);
  aclrtFree(expandedRowIdxAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```

以下示例使用FLOAT8_E4M3FN输入和FLOAT8_E8M0反量化系数，H=32，K=2，NUM_ROWS=1，反量化系数shape为 `(R, CeilAlign(CeilDiv(H, 32), 2)) = (2, 2)`，其中R为expandedX的物理行数。

```cpp
int main() {
  // 1.（固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. 构造两条路由的 FLOAT8_E4M3FN 输入。E4M3FN 编码 1.0 和 2.0，scale 为 127（即 2^0=1）。
  std::vector<int64_t> expandedXShape = {2, 32};
  std::vector<uint8_t> expandedXHostData(2 * 32, 0x38);  // 0x38 为 E4M3FN 的 1.0
  expandedXHostData[0] = 0x40;                           // 第一行首元素改为 E4M3FN 的 2.0
  std::vector<int64_t> expandedXScaleShape = {2, 2};     // (R, CeilAlign(CeilDiv(H, 32), 2))
  std::vector<uint8_t> expandedXScaleHostData = {127, 127, 127, 127};
  std::vector<int64_t> expandedRowIdxShape = {2};
  std::vector<int32_t> expandedRowIdxHostData = {0, 1};
  std::vector<int64_t> outShape = {1, 32};
  std::vector<uint16_t> outHostData(GetShapeSize(outShape));  // BFLOAT16 的原始位模式
  void *expandedXAddr = nullptr, *expandedXScaleAddr = nullptr, *expandedRowIdxAddr = nullptr, *outDeviceAddr = nullptr;
  aclTensor *expandedX = nullptr, *expandedXScale = nullptr, *expandedRowIdx = nullptr, *out = nullptr;

  ret = CreateAclTensor(expandedXHostData, expandedXShape, &expandedXAddr, ACL_FLOAT8_E4M3FN, &expandedX);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(expandedXScaleHostData, expandedXScaleShape, &expandedXScaleAddr,
                        ACL_FLOAT8_E8M0, &expandedXScale);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(expandedRowIdxHostData, expandedRowIdxShape, &expandedRowIdxAddr,
                        ACL_INT32, &expandedRowIdx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, ACL_BF16, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. 调用算子接口。特殊专家输入和三个区间均传 nullptr。
  int64_t dropPadMode = 2;
  int64_t k = 2;
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnMoeFinalizeRoutingV5GetWorkspaceSize(expandedX, expandedRowIdx, nullptr, nullptr, nullptr, nullptr,
                                                 nullptr, nullptr, nullptr, nullptr, nullptr, expandedXScale,
                                                 dropPadMode, nullptr, nullptr, nullptr, k, out, &workspaceSize,
                                                 &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeFinalizeRoutingV5GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnMoeFinalizeRoutingV5(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMoeFinalizeRoutingV5 failed. ERROR: %d\n", ret); return ret);

  // 4.（固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. 读取 BFLOAT16 输出。首元素预期值为 2.0 + 1.0 = 3.0，其余为 1.0 + 1.0 = 2.0。
  const size_t outBytes = outHostData.size() * sizeof(outHostData[0]);
  ret = aclrtMemcpy(outHostData.data(), outBytes, outDeviceAddr, outBytes, ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (size_t i = 0; i < outHostData.size(); ++i) {
      uint32_t bits = static_cast<uint32_t>(outHostData[i]) << 16;
      float value;
      std::memcpy(&value, &bits, sizeof(value));
      LOG_PRINT("result[%zu] is: %f\n", i, value);
  }

  // 6. 释放资源。
  aclDestroyTensor(expandedX);
  aclDestroyTensor(expandedXScale);
  aclDestroyTensor(expandedRowIdx);
  aclDestroyTensor(out);
  aclrtFree(expandedXAddr);
  aclrtFree(expandedXScaleAddr);
  aclrtFree(expandedRowIdxAddr);
  aclrtFree(outDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
