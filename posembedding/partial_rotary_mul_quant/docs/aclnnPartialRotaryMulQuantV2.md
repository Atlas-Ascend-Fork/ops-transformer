# aclnnPartialRotaryMulQuantV2

## 产品支持情况

<!-- npu="960" id1 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id7 -->

## 功能说明

- 接口功能：对输入`x`末维的指定区间执行旋转位置编码（RoPE），将未旋转的前缀与旋转结果拼接，再对整行量化。输出为`yOut`和`yScaleOut`，后者在HiFloat4模式下保存各组的缩放信息。
- 版本演进：与`aclnnPartialRotaryMulQuant`相比，V2在第一段接口的`partialSliceOptional`后、`yOut`前新增`int64_t scaleAlg`。仅当`yDtype=1`时可选择无偏量化。原接口签名保持不变，调用原接口等价于在V2中显式传入`scaleAlg=0`。
- 计算公式：

  - **部分旋转位置编码**

    以BSND布局为例，`x`的形状为`[B, S, N, D]`，`B`为批大小，`S`为序列长度，`N`为注意力头数，`D`为每个头的特征维度。以下按末维上的一行计算，索引从0开始。

    `partialSliceOptional`中的`start`和`end`分别记为$s$和$e$。旋转区间为$[s,e)$，长度为$L=e-s$。非空区间须满足$0\le s<e=D$。$C_{\cos}$和$C_{\sin}$分别表示广播后的`cos`和`sin`。旋转使用FP32计算，$\odot$表示逐元素乘法，$\Vert$表示沿末维拼接。

    $$
    v=\operatorname{FP32}(x_{s:e}),\qquad
    z=u\odot C_{\cos}+r\odot C_{\sin}.
    $$

    `rotaryMode`决定$u$和$r$的构造方式。

    **模式0**（half）将旋转段平分为连续的两段。

    $$
    v=a\Vert b,\qquad u=v,\qquad r=(-b)\Vert a.
    $$

    **模式1**（interleave）每对相邻元素执行一次旋转。

    $$
    u=v,\qquad (r_{2j},r_{2j+1})=(-v_{2j+1},v_{2j}),
    \qquad 0\le j<L/2.
    $$

    **模式2**（quarter）将旋转段平分为连续的四段，分别旋转前两段和后两段。

    $$
    v=a\Vert b\Vert c\Vert d,\qquad
    u=v,\qquad r=(-b)\Vert a\Vert(-d)\Vert c.
    $$

    **模式3**（deepseek_interleave）先将偶数位置和奇数位置的元素分别收集，再按两段拼接。$C_{\cos}$和$C_{\sin}$仍按连续两半使用。

    $$
    \begin{aligned}
    a_j&=v_{2j},\qquad b_j=v_{2j+1},\qquad 0\le j<L/2,\\
    u&=a\Vert b,\qquad r=(-b)\Vert a.
    \end{aligned}
    $$

    得到待量化的完整行$t$。未旋转的前缀仍参加量化。

    $$
    t=
    \begin{cases}
    \operatorname{FP32}(x), & L=0\quad(\mathrm{HiFloat8}),\\
    \operatorname{FP32}(x_{0:s})\Vert z, & L>0.
    \end{cases}
    $$

  - **HiFloat8输出（yDtype = 0）**

    以$\alpha$表示可选的全局乘数，以$m$表示舍入模式。默认使用`"round"`，也可选择`"hybrid"`。

    $$
    \alpha=
    \begin{cases}
    1, & \mathrm{scaleOptional}=\mathrm{nullptr},\\
    \mathrm{scaleOptional}[0], & \mathrm{otherwise}.
    \end{cases}
    $$

    $$
    y_i=\operatorname{Cast}_{\mathrm{HiFloat8},m}
    \bigl(\operatorname{FP32}(\alpha t_i)\bigr),
    \qquad 0\le i<D.
    $$

    `yOut`保存$y$。`yScaleOut`为空FLOAT32张量，形状为`[0]`，没有缩放数据写入。

  - **HiFloat4输出（yDtype = 1）**

    令$0\le s<e=D$，$s$和$D$都是64的倍数。仅支持`rotaryMode=0`或`1`。以$t$为输入，按下文的HiFloat4分组缩放公式逐组计算。此路径不使用`scaleOptional`和`roundModeOptional`。

    $$
    \begin{aligned}
    (y_{64g:64g+64},\,\sigma_g)
    &=\mathcal Q_{\mathrm{HiFloat4}}\bigl(t_{64g:64g+64},\,\mathrm{scaleAlg}\bigr),\\
    0&\le g<D/64.
    \end{aligned}
    $$

    `yOut`每两个元素占1字节，`yScaleOut`每组存放一个4字节的缩放编码$\sigma_g$。

  - **HiFloat4分组缩放**

    每组输入记为$v=(v_0,\ldots,v_{63})$。每组取自旋转并拼接后的结果$t$。以下公式适用于有限输入且一级缩放值有效的情形。$Q_F$表示将数值转换为格式$F$，$\operatorname{BF16}$表示舍入到BF16，$\mathbf{1}[\cdot]$表示条件成立时取1，否则取0。

    **一级缩放值**

    先将输入转换为BF16。计算每4个、每8个和每64个元素的最大绝对值。

    $$
    \begin{aligned}
    w_i&=\operatorname{BF16}(v_i),\\
    M_{4,k}&=\max_{0\le j<4}|w_{4k+j}|,\qquad 0\le k<16,\\
    M_{8,h}&=\max(M_{4,2h},M_{4,2h+1}),\qquad 0\le h<8,\\
    M_{64}&=\max_{0\le h<8}M_{8,h}.
    \end{aligned}
    $$

    内核使用BF16常量`0x3e12`，其精确值为$146/1024$。将乘积转换为E6M2，记该格式所表示的数值为$E_a$。

    $$
    E_a=Q_{\mathrm{E6M2}}\left(\operatorname{BF16}\left(M_{64}\frac{146}{1024}\right)\right),
    \qquad r_a=\operatorname{BF16}\left(\frac{1}{E_a}\right).
    $$

    **二级和三级缩放位**

    `scaleAlg`选择二级阈值$T_b$和三级阈值$T_c$。两次比较都包含等号。切换算法不会改变分组大小、数据类型或输出形状。

    <table style="table-layout: fixed; width: 1060px">
      <colgroup>
        <col style="width: 140px">
        <col style="width: 210px">
        <col style="width: 180px">
        <col style="width: 180px">
        <col style="width: 350px">
      </colgroup>
      <thead>
        <tr>
          <th>scaleAlg</th>
          <th>算法</th>
          <th>二级阈值Tb</th>
          <th>三级阈值Tc</th>
          <th>建议场景</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>0</td>
          <td><code>mse_first</code></td>
          <td>4</td>
          <td>2</td>
          <td>训练后量化（PTQ）推理</td>
        </tr>
        <tr>
          <td>1</td>
          <td><code>unbiased</code></td>
          <td>3.75</td>
          <td>1.875</td>
          <td>无偏量化，适用于训练</td>
        </tr>
      </tbody>
    </table>

    每8个元素生成1位$E_{b,h}$，每4个元素生成1位$E_{c,k}$。三级比较使用二级调整后的倒数。

    $$
    \begin{aligned}
    E_{b,h}&=\mathbf{1}\!\left[\operatorname{BF16}(M_{8,h}r_a)\ge T_b\right],\\
    r_{8,h}&=\operatorname{BF16}\left(r_a\,2^{-E_{b,h}}\right),\\
    E_{c,k}&=\mathbf{1}\!\left[\operatorname{BF16}(M_{4,k}r_{8,\lfloor k/2\rfloor})\ge T_c\right],\\
    r_{4,k}&=\operatorname{BF16}\left(r_{8,\lfloor k/2\rfloor}\,2^{-E_{c,k}}\right).
    \end{aligned}
    $$

    **四位数据和缩放编码**

    每个元素乘以所在4元素子组的缩放倒数，再转换成四位E1M2数据。上标RNE（Round to Nearest, Ties to Even）表示舍入到最近的可表示值，恰好位于中点时取尾数最低位为0的值。HiFloat4的完整含义由这部分数据和配套的HIFLOAT4_SCALE共同确定。

    $$
    q_i=Q_{\mathrm{E1M2}}^{\mathrm{RNE}}
    \left(\operatorname{BF16}\left(w_i\,r_{4,\lfloor i/4\rfloor}\right)\right),
    \qquad 0\le i<64.
    $$

    每组产生32字节量化数据和4字节缩放信息。缩放编码按顺序保存1字节的$E_a$、8位$E_b$和16位$E_c$，序号较小的子组位于低位。

    $$
    \begin{aligned}
    B&=\sum_{h=0}^{7}2^h E_{b,h},\qquad
    C=\sum_{k=0}^{15}2^k E_{c,k},\\
    \sigma&=\left(\operatorname{code}_{\mathrm{E6M2}}(E_a),\
     B,\ C\bmod 256,\ \left\lfloor C/256\right\rfloor\right).
    \end{aligned}
    $$

## 函数原型

头文件为`aclnnop/aclnn_partial_rotary_mul_quant_v2.h`。本算子使用[两段式接口](../../../docs/zh/context/two_phase_api.md)。先调用`aclnnPartialRotaryMulQuantV2GetWorkspaceSize`获取工作区大小和执行器，按需申请工作区，再调用`aclnnPartialRotaryMulQuantV2`执行计算。`workspaceSize`为0时，第二段接口的`workspace`可传`nullptr`。

```cpp
aclnnStatus aclnnPartialRotaryMulQuantV2GetWorkspaceSize(
  const aclTensor   *x,
  const aclTensor   *cos,
  const aclTensor   *sin,
  const aclTensor   *scaleOptional,
  int64_t            yDtype,
  int64_t            quantMode,
  char              *roundModeOptional,
  int64_t            axis,
  int64_t            rotaryMode,
  const aclIntArray *partialSliceOptional,
  int64_t            scaleAlg,
  const aclTensor   *yOut,
  const aclTensor   *yScaleOut,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnPartialRotaryMulQuantV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnPartialRotaryMulQuantV2GetWorkspaceSize

- **参数说明**

  <table style="table-layout: fixed; width: 1500px">
    <colgroup>
      <col style="width: 180px">
      <col style="width: 120px">
      <col style="width: 300px">
      <col style="width: 350px">
      <col style="width: 250px">
      <col style="width: 100px">
      <col style="width: 100px">
      <col style="width: 100px">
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
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>x（const aclTensor*）</td>
        <td>输入</td>
        <td>待执行旋转位置编码和量化的输入张量。</td>
        <td>不支持空Tensor。各维均为正，D不超过1024。</td>
        <td>FLOAT16、BFLOAT16、FLOAT32</td>
        <td>ND</td>
        <td>[B, S, N, D]</td>
        <td>√</td>
      </tr>
      <tr>
        <td>cos（const aclTensor*）</td>
        <td>输入</td>
        <td>旋转区间的余弦系数，对应公式中的C<sub>cos</sub>。</td>
        <td>执行旋转时不支持空Tensor，末维为L，前三维满足广播约束。跳过旋转时仍须提供张量描述。</td>
        <td>与x相同</td>
        <td>ND</td>
        <td>4维</td>
        <td>√</td>
      </tr>
      <tr>
        <td>sin（const aclTensor*）</td>
        <td>输入</td>
        <td>旋转区间的正弦系数，对应公式中的C<sub>sin</sub>。</td>
        <td>形状与cos相同。执行旋转时不支持空Tensor，跳过旋转时仍须提供张量描述。</td>
        <td>与x相同</td>
        <td>ND</td>
        <td>4维</td>
        <td>√</td>
      </tr>
      <tr>
        <td>scaleOptional（const aclTensor*）</td>
        <td>可选输入</td>
        <td>HiFloat8量化前的全局乘数。</td>
        <td>HiFloat8传nullptr时乘数为1，不支持空Tensor。HiFloat4不使用该参数。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1个元素，建议[1]</td>
        <td>√</td>
      </tr>
      <tr>
        <td>yDtype（int64_t）</td>
        <td>输入</td>
        <td>指定yOut的数据类型。</td>
        <td>0表示HiFloat8，1表示HiFloat4。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>quantMode（int64_t）</td>
        <td>输入</td>
        <td>保留的量化模式参数。</td>
        <td>建议传0。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>roundModeOptional（char*）</td>
        <td>可选输入</td>
        <td>指定HiFloat8的舍入模式。</td>
        <td>HiFloat8支持"round"和"hybrid"。传nullptr或空字符串时使用"round"。HiFloat4不使用该参数，建议传nullptr。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>axis（int64_t）</td>
        <td>输入</td>
        <td>保留的量化轴参数。</td>
        <td>建议传-1。旋转和量化均沿末维执行。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>rotaryMode（int64_t）</td>
        <td>输入</td>
        <td>指定旋转方式。</td>
        <td>0为half，1为interleave，2为quarter，3为deepseek_interleave。HiFloat4仅支持0和1。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>partialSliceOptional（const aclIntArray*）</td>
        <td>可选输入</td>
        <td>指定末维上的旋转区间[start, end)。</td>
        <td>非空数组须包含两个INT64元素。HiFloat8传nullptr或长度为0的数组时按[0, 0]处理，跳过旋转。HiFloat4必须显式指定非空旋转区间。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>scaleAlg（int64_t）</td>
        <td>输入</td>
        <td>指定HiFloat4分组缩放算法。</td>
        <td>yDtype为0时仅支持0，传1报错。yDtype为1时支持0（mse_first，有偏量化）和1（unbiased，无偏量化）。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>yOut（const aclTensor*）</td>
        <td>输出</td>
        <td>整行量化结果，对应公式中的y。</td>
        <td>不支持空Tensor。HiFloat8每字节存1个元素，HiFloat4每字节存2个元素。</td>
        <td>HIFLOAT8、HIFLOAT4</td>
        <td>ND</td>
        <td>[B, S, N, D]</td>
        <td>×</td>
      </tr>
      <tr>
        <td>yScaleOut（const aclTensor*）</td>
        <td>输出</td>
        <td>各组的缩放编码。</td>
        <td>必须提供张量描述。HiFloat8使用形状为[0]的空FLOAT32张量。HiFloat4使用非空HIFLOAT4_SCALE张量，每组占4字节。</td>
        <td>FLOAT32、HIFLOAT4_SCALE</td>
        <td>ND</td>
        <td>[0]或[B, S, N, D/64, 1]</td>
        <td>×</td>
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
        <td>返回算子执行器，包含了算子计算流程。</td>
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

  第一段接口校验输入参数。以下列出常见错误，具体原因以返回码和运行日志为准。

  <table style="table-layout: fixed; width: 1000px">
    <colgroup>
      <col style="width: 330px">
      <col style="width: 120px">
      <col style="width: 550px">
    </colgroup>
    <thead>
      <tr>
        <th>返回码</th>
        <th>码值</th>
        <th>描述</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>必需的输入、输出张量描述或返回参数指针为空。例如yScaleOut为nullptr。</td>
      </tr>
      <tr>
        <td>ACLNN_ERR_PARAM_INVALID</td>
        <td>161002</td>
        <td>输入、输出的数据类型或参数组合不符合要求。</td>
      </tr>
      <tr>
        <td>ACLNN_ERR_INNER_TILING_ERROR</td>
        <td>561002</td>
        <td>分块校验失败。请检查形状、广播、对齐、切片、旋转模式、舍入模式和缩放参数。例如yDtype为0时将scaleAlg设为1。</td>
      </tr>
    </tbody>
  </table>

## aclnnPartialRotaryMulQuantV2

- **参数说明**

  <table style="table-layout: fixed; width: 1000px">
    <colgroup>
      <col style="width: 240px">
      <col style="width: 160px">
      <col style="width: 600px">
    </colgroup>
    <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>workspace</td>
        <td>输入</td>
        <td>在Device侧申请的workspace内存地址。</td>
      </tr>
      <tr>
        <td>workspaceSize</td>
        <td>输入</td>
        <td>在Device侧申请的workspace大小，由第一段接口aclnnPartialRotaryMulQuantV2GetWorkspaceSize获取。</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>输入</td>
        <td>算子执行器，包含了算子计算流程。</td>
      </tr>
      <tr>
        <td>stream</td>
        <td>输入</td>
        <td>指定执行任务的Stream。</td>
      </tr>
    </tbody>
  </table>

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。`ACLNN_SUCCESS`（0）表示任务提交成功。读取结果或释放Device内存前，须调用`aclrtSynchronizeStream`等待执行完成并检查返回值。

## 约束说明

- 确定性说明：aclnnPartialRotaryMulQuantV2默认确定性实现。HiFloat8选择`"hybrid"`时包含随机舍入，相同输入多次执行的结果可能不同。需要确定性时请使用`"round"`。HiFloat4的两种缩放算法均采用确定性舍入。
- 所有张量均采用ND格式，数据位于同一Device。输入张量可以非连续，输出张量必须连续。`x`、`cos`、`sin`的数据类型相同，不进行隐式类型提升。
- 旋转区间非空时须满足`0 ≤ start < end = D`。`cos`和`sin`的末维长度为`L = D - start`，且各维均为正。若要旋转整个末维，请显式传入`[0, D]`。
- 调用V2时必须显式传入`scaleAlg`。`workspaceSize`和`executor`须传入有效的输出地址，`stream`须与张量位于同一Device。

<!-- npu="960" id8 -->
- <term>Ascend 960DT系列产品</term>：支持HiFloat8和HiFloat4。
  - `yDtype=0`（HiFloat8）时，`scaleAlg`只能传0。支持四种旋转方式及跳过旋转。
  - `yDtype=1`（HiFloat4）时，`scaleAlg`可传0或1。`start`和`D`均为64的倍数。仅支持half和interleave。`cos`和`sin`的形状可为`[B,S,N,L]`、`[1,1,1,L]`、`[B,1,1,L]`或`[B,S,1,L]`。`partialSliceOptional`不可传`nullptr`或`[0,0]`。
<!-- end id8 -->
<!-- npu="950" id9 -->
- <term>Ascend 950PR&950DT系列产品</term>：仅支持`yDtype=0`（HiFloat8），`scaleAlg`只能传0。支持四种旋转方式及跳过旋转。
<!-- end id9 -->

### HiFloat8旋转区间与广播

- `0 ≤ start = end ≤ D`时跳过RoPE，直接缩放并量化完整的`x`。此时不要求`D`满足旋转模式的整除条件。`cos`和`sin`不参与计算，Host不校验其各维是否为正、广播关系或末维长度，仍校验秩、形状一致性和数据类型。
- 旋转区间非空时，模式0、1、3要求`D`和`L`均为偶数，模式2要求两者均为4的倍数。前三维分别等于`x`对应维度或1，末维不允许广播。
- `scaleOptional`仅支持全局单元素缩放，不支持按通道或按组缩放。HiFloat8忽略`quantMode`和`axis`。

例如，`D=80`时，half、interleave和deepseek_interleave均可使用`[2,80]`。quarter不能使用这一切片，因为78不能被4整除，可改为`[16,80]`。`[0,64]`的结束位置不等于`D`，四种模式均不支持。

为避免混淆不同布局的轴名，将`x`的逻辑形状记作`[A,B,C,D]`。下表列出执行旋转时`cos`和`sin`的广播方式，维度索引从0开始。

<table style="table-layout: fixed; width: 910px">
  <colgroup>
    <col style="width: 400px">
    <col style="width: 510px">
  </colgroup>
  <thead>
    <tr>
      <th>cos/sin shape</th>
      <th>广播方式</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>(A, B, C, L)</code></td>
      <td>不广播</td>
    </tr>
    <tr>
      <td><code>(1, 1, 1, L)</code></td>
      <td>向前三维广播</td>
    </tr>
    <tr>
      <td><code>(A, 1, 1, L)</code></td>
      <td>向第1、2维广播</td>
    </tr>
    <tr>
      <td><code>(A, B, 1, L)</code></td>
      <td>向第2维广播</td>
    </tr>
    <tr>
      <td><code>(1, B, 1, L)</code></td>
      <td>向第0、2维广播</td>
    </tr>
    <tr>
      <td><code>(1, 1, C, L)</code></td>
      <td>向第0、1维广播</td>
    </tr>
    <tr>
      <td><code>(A, 1, C, L)</code></td>
      <td>向第1维广播</td>
    </tr>
    <tr>
      <td><code>(1, B, C, L)</code></td>
      <td>向第0维广播</td>
    </tr>
  </tbody>
</table>

## 调用示例

编译和运行步骤见[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。请使用包含V2接口和相应内核的算子包。仓库中的[示例源文件](../examples/test_aclnn_partial_rotary_mul_quant_v2.cpp)可供参考。

<!-- npu="960" id10 -->
- <term>Ascend 960DT系列产品</term>：不传命令行参数时运行HiFloat8量化，`scaleAlg=0`。分别传入命令行参数`0`和`1`，比较HiFloat4的两种缩放算法。`cos=1`、`sin=0`，每组第1个元素为7，将一级缩放值固定为1。第9、17个元素分别为3.75和1.875，用于检查两级阈值处的缩放位。
<!-- end id10 -->
<!-- npu="950" id11 -->
- <term>Ascend 950PR&950DT系列产品</term>：不传命令行参数，运行HiFloat8量化，`scaleAlg=0`。
<!-- end id11 -->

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

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_partial_rotary_mul_quant_v2.h"

constexpr int32_t DEVICE_ID = 0;
constexpr int HIF4_ARGC = 2;
constexpr int64_t BATCH_SIZE = 1;
constexpr int64_t SEQ_LENGTH = 2;
constexpr int64_t NUM_HEADS = 2;
constexpr int64_t HIF8_HEAD_DIM = 80;
constexpr int64_t HIF8_SLICE_START = 16;
constexpr int64_t HIF4_HEAD_DIM = 512;
constexpr int64_t HIF4_QUANT_GROUP = 64;
constexpr size_t HIF4_VALUES_PER_BYTE = 2;
constexpr size_t HIF4_EB_GROUP_SIZE = 8;
constexpr size_t EB_TEST_OFFSET = HIF4_EB_GROUP_SIZE;
constexpr size_t EC_TEST_OFFSET = 2 * HIF4_EB_GROUP_SIZE;
constexpr float HIF4_GROUP_MAX = 7.0f;
constexpr float UNBIASED_EB_THRESHOLD = 3.75f;
constexpr float UNBIASED_EC_THRESHOLD = 1.875f;
constexpr size_t Y_PREVIEW_BYTES = 10;

void Check(int32_t status, const char* operation)
{
    if (status != 0) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

struct Resources {
    bool initialized_ = false;
    bool deviceSet_ = false;
    bool streamSynced_ = false;
    aclrtStream stream_ = nullptr;
    aclIntArray* slice_ = nullptr;
    std::vector<aclTensor*> tensors_;
    std::vector<void*> buffers_;

    static bool CheckCleanup(int32_t status, const char* operation) noexcept
    {
        if (status != ACL_SUCCESS) {
            std::fprintf(stderr, "%s failed during cleanup: %d\n", operation, status);
            return false;
        }
        return true;
    }

    ~Resources()
    {
        if (stream_ != nullptr && !streamSynced_) {
            if (!CheckCleanup(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream") &&
                !CheckCleanup(aclrtSynchronizeDevice(), "aclrtSynchronizeDevice")) {
                std::fprintf(stderr, "Cannot confirm task completion. Skipping cleanup until process exit.\n");
                return;
            }
        }
        for (auto tensor : tensors_) {
            CheckCleanup(aclDestroyTensor(tensor), "aclDestroyTensor");
        }
        if (slice_ != nullptr) {
            CheckCleanup(aclDestroyIntArray(slice_), "aclDestroyIntArray");
        }
        for (auto buffer : buffers_) {
            CheckCleanup(aclrtFree(buffer), "aclrtFree");
        }
        if (stream_ != nullptr) {
            CheckCleanup(aclrtDestroyStream(stream_), "aclrtDestroyStream");
        }
        if (deviceSet_) {
            CheckCleanup(aclrtResetDevice(DEVICE_ID), "aclrtResetDevice");
        }
        if (initialized_) {
            CheckCleanup(aclFinalize(), "aclFinalize");
        }
    }

    void* Allocate(size_t bytes)
    {
        if (bytes == 0) {
            return nullptr;
        }
        void* buffer = nullptr;
        Check(aclrtMalloc(&buffer, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
        buffers_.push_back(buffer);
        return buffer;
    }

    aclTensor* CreateTensor(const std::vector<int64_t>& shape, aclDataType dtype, size_t bytes,
                            const void* host = nullptr)
    {
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size(); i > 1; --i) {
            strides[i - 2] = strides[i - 1] * shape[i - 1];
        }
        void* data = Allocate(bytes);
        if (host != nullptr && bytes != 0) {
            Check(aclrtMemcpy(data, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D");
        }
        auto tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                      shape.size(), data);
        if (tensor == nullptr) {
            throw std::runtime_error("aclCreateTensor failed");
        }
        tensors_.push_back(tensor);
        return tensor;
    }
};

int main(int argc, char** argv)
{
    try {
        // Without arguments, run the HiFloat8 example.
        // On Ascend 960, pass 0 (mse_first) or 1 (unbiased) for HiFloat4.
        const bool hif4 = argc == HIF4_ARGC;
        if (argc > HIF4_ARGC || (hif4 && std::string(argv[1]) != "0" && std::string(argv[1]) != "1")) {
            throw std::invalid_argument("Usage: test_aclnn_partial_rotary_mul_quant_v2 [0|1]");
        }
        const int64_t scaleAlg = hif4 ? std::stoi(argv[1]) : 0;
        Resources resources;
        Check(aclInit(nullptr), "aclInit");
        resources.initialized_ = true;
        Check(aclrtSetDevice(DEVICE_ID), "aclrtSetDevice");
        resources.deviceSet_ = true;
        Check(aclrtCreateStream(&resources.stream_), "aclrtCreateStream");

        const int64_t d = hif4 ? HIF4_HEAD_DIM : HIF8_HEAD_DIM;
        const int64_t start = hif4 ? 0 : HIF8_SLICE_START;
        const int64_t length = d - start;
        const std::vector<int64_t> shape{BATCH_SIZE, SEQ_LENGTH, NUM_HEADS, d};
        const size_t elements = BATCH_SIZE * SEQ_LENGTH * NUM_HEADS * d;
        std::vector<float> xHost(elements, 2.0f);
        std::vector<float> cosHost(length, 1.0f);
        std::vector<float> sinHost(length, 0.0f);
        if (hif4) {
            // Pin Ea to 1 and exercise both comparison boundaries in other subgroups.
            for (size_t i = 0; i < elements; i += HIF4_QUANT_GROUP) {
                xHost[i] = HIF4_GROUP_MAX;
                xHost[i + EB_TEST_OFFSET] = UNBIASED_EB_THRESHOLD;
                xHost[i + EC_TEST_OFFSET] = UNBIASED_EC_THRESHOLD;
                // Keep the Ec probe as the maximum of its subgroup.
                for (size_t k = 1; k < HIF4_EB_GROUP_SIZE; ++k) {
                    xHost[i + EC_TEST_OFFSET + k] = 0.0f;
                }
            }
        }
        float scaleHost = 0.5f;

        auto x = resources.CreateTensor(shape, ACL_FLOAT, elements * sizeof(float), xHost.data());
        auto cos = resources.CreateTensor({1, 1, 1, length}, ACL_FLOAT, length * sizeof(float), cosHost.data());
        auto sin = resources.CreateTensor({1, 1, 1, length}, ACL_FLOAT, length * sizeof(float), sinHost.data());
        auto scale = hif4 ? nullptr : resources.CreateTensor({1}, ACL_FLOAT, sizeof(float), &scaleHost);
        // Match the dtype IDs in the PRMQ Torch wrapper on SDKs without named constants.
        constexpr auto hif4Type = static_cast<aclDataType>(42);
        constexpr auto hif4ScaleType = static_cast<aclDataType>(43);
        const size_t yBytes = hif4 ? elements / HIF4_VALUES_PER_BYTE : elements;
        const size_t scaleBytes = hif4 ? elements / HIF4_QUANT_GROUP * sizeof(uint32_t) : 0;
        auto y = resources.CreateTensor(shape, hif4 ? hif4Type : ACL_HIFLOAT8, yBytes);
        void* yDevice = resources.buffers_.back();
        auto yScale = hif4 ? resources.CreateTensor({BATCH_SIZE, SEQ_LENGTH, NUM_HEADS, d / HIF4_QUANT_GROUP, 1},
                                                    hif4ScaleType, scaleBytes) :
                             resources.CreateTensor({0}, ACL_FLOAT, 0);
        void* scaleDevice = hif4 ? resources.buffers_.back() : nullptr;

        int64_t sliceValues[] = {start, d};
        resources.slice_ = aclCreateIntArray(sliceValues, sizeof(sliceValues) / sizeof(sliceValues[0]));
        if (resources.slice_ == nullptr) {
            throw std::runtime_error("aclCreateIntArray failed");
        }
        char roundMode[] = "round";
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        Check(aclnnPartialRotaryMulQuantV2GetWorkspaceSize(x, cos, sin, scale, hif4 ? 1 : 0, 0, roundMode, -1, 0,
                                                           resources.slice_, scaleAlg, y, yScale, &workspaceSize,
                                                           &executor),
              "aclnnPartialRotaryMulQuantV2GetWorkspaceSize");

        void* workspace = resources.Allocate(workspaceSize);
        Check(aclnnPartialRotaryMulQuantV2(workspace, workspaceSize, executor, resources.stream_),
              "aclnnPartialRotaryMulQuantV2");
        Check(aclrtSynchronizeStream(resources.stream_), "aclrtSynchronizeStream");
        resources.streamSynced_ = true;

        std::vector<uint8_t> output(yBytes);
        Check(aclrtMemcpy(output.data(), yBytes, yDevice, yBytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy y");
        for (size_t i = 0; i < std::min(Y_PREVIEW_BYTES, output.size()); ++i) {
            std::printf("y byte %zu = 0x%02x\n", i, static_cast<unsigned int>(output[i]));
        }
        if (hif4) {
            std::vector<uint8_t> scales(scaleBytes);
            Check(aclrtMemcpy(scales.data(), scaleBytes, scaleDevice, scaleBytes, ACL_MEMCPY_DEVICE_TO_HOST),
                  "copy yScale");
            std::printf("scaleAlg=%d, first scale bytes:", static_cast<int>(scaleAlg));
            for (size_t i = 0; i < sizeof(uint32_t); ++i) {
                std::printf(" %02x", static_cast<unsigned int>(scales[i]));
            }
            std::printf("\n");
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
```
