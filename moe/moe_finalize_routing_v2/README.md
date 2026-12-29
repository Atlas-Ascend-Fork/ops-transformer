# MoeFinalizeRoutingV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                      |     √    |
| <term>Ascend 950PR&950DT系列产品</term>                      |     √    |
| <term>Atlas A3系列产品</term>      |    √    |
| <term>Atlas A2系列产品</term>      |    √    |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    √     |
| <term>Atlas训练系列产品</term>                              |    ×     |
| <term>Kirin X90处理器系列产品</term> | √ |
| <term>Kirin 9030处理器系列产品</term> | √ |

## 功能说明

- **算子功能**：MoE(Mixture of Experts)计算中，最后处理合并MoE(Mixture of Experts)FFN(Feed-Forward Network)的输出结果。
- **计算公式**：

  输入为 FLOAT16、BFLOAT16、FLOAT32 时：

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

输入为 `FLOAT4_E2M1` 时，普通专家使用以下公式反量化，其中 r 为 expandedX 的物理行，j 为逻辑列，E2M1 和 E8M0 表示按对应格式解码。

  $$
  \mathrm{dequant}(r,j)=\mathrm{E2M1}(\mathrm{expandedX}[r,j])\cdot
  \mathrm{E8M0}(\mathrm{expandedXScaleOptional}[r,\lfloor j/64\rfloor,\lfloor(j\bmod 64)/32\rfloor])
  $$

输入为 `FLOAT4_E2M1` 时，ACLNN V5 使用 `expandedXScaleOptional` 对 `expandedX` 反量化。传入 `scalesOptional` 时，每路在叠加可选 bias 后乘以对应的路由权重。路由贡献和共享专家输出使用 FLOAT32 累加，结果转换为 BFLOAT16。

输入为`FLOAT8_E4M3FN`或`FLOAT8_E5M2`时，普通专家使用以下公式反量化，其中t为逻辑路由序号（t = i*K+k），r为按上述索引规则取得的物理行号，j为逻辑列，E4M3FN/E5M2和E8M0表示按对应格式解码。数据与反量化系数同物理行。

  $$
  \mathrm{dequant}(t,j)=\mathrm{E4M3orE5M2}(\mathrm{expandedX}[r,j])\cdot
  \mathrm{E8M0}(\mathrm{expandedXScaleOptional}[r,\lfloor j/32\rfloor])
  $$

输入为 `FLOAT8_E4M3FN` 或 `FLOAT8_E5M2` 时，ACLNN V5 使用 `expandedXScaleOptional` 对 `expandedX` 按 32 元素块反量化，反量化系数与 expandedX 同物理行（与 `moe_init_routing_v3` 的 MXFP8 scale 输出布局一致）。传入 `scalesOptional` 时，每路在叠加可选 bias 后乘以对应的路由权重。路由贡献使用 FLOAT32 累加，结果转换为 BFLOAT16。

输入为 `HIFLOAT4` 时，普通专家使用以下公式反量化，其中r为expandedX的物理行，j为逻辑列，HIF4表示按HIFLOAT4格式解码。a、E_b、E_c由 `expandedXScaleOptional` 的FLOAT32位模式解出：a为低8位按E6M2解码出的值；E_b为第8–15位中按元素取出的1位，每8个元素共用同一位；E_c为第16–31位中按元素取出的1位，每4个元素共用同一位。

  $$
  \mathrm{dequant}(r,j)=\mathrm{HIF4}(\mathrm{expandedX}[r,j])\cdot 2^{E_b+E_c}\cdot a, \quad a, E_b, E_c \leftarrow \mathrm{Decode}(\mathrm{expandedXScaleOptional}[r,\lfloor j/64\rfloor])
  $$

输入为 `HIFLOAT4` 时，ACLNN V5 使用 `expandedXScaleOptional` 对 `expandedX` 按64元素块反量化，`expandedXScaleOptional` 为FLOAT32类型，shape为 `[R,H/64]`（R为expandedX物理行数），与expandedX同物理行。传入 `scalesOptional` 时，`scalesOptional` 为BFLOAT16类型的路由权重，每路在叠加可选bias后乘以对应的路由权重。HIFLOAT4反量化及累加沿用BFLOAT16，输出为BFLOAT16。HIFLOAT4不支持零计算专家、拷贝专家和常量专家。

## 参数说明

  <table style="table-layout: auto; width: 100%">
    <thead>
      <tr>
        <th style="white-space: nowrap">参数名</th>
        <th style="white-space: nowrap">输入/输出/属性</th>
        <th style="white-space: nowrap">描述</th>
        <th style="white-space: nowrap">数据类型</th>
        <th style="white-space: nowrap">数据格式</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>expandedX</td>
        <td>输入</td>
        <td>公式中的`expandedX`，MoE(Mixture of Experts)的FFN(Feed-Forward Network)输出。</td>
        <td>FLOAT16、BFLOAT16、FLOAT32、HIFLOAT4、FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>expandedRowIdx</td>
        <td>输入</td>
        <td>公式中的`expandedRowIdx`。非量化输入时，模式0、2的取值范围为<code>[0, NUM_ROWS * K - 1]</code>，模式1、3的取值范围为<code>[-1, E * C - 1]</code>，其中<code>-1</code>表示丢弃该路由。</td>
        <td>INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>x1Optional</td>
        <td>输入</td>
        <td>公式中的`x1`。</td>
        <td>FLOAT16、BFLOAT16、FLOAT32；输入expandedX为量化类型（FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2、HIFLOAT4）时仅支持BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>x2Optional</td>
        <td>输入</td>
        <td>公式中的`x2`。</td>
        <td>FLOAT16、BFLOAT16、FLOAT32；输入expandedX为量化类型（FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2、HIFLOAT4）时仅支持BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>biasOptional</td>
        <td>输入</td>
        <td>公式中的`bias`。</td>
        <td>FLOAT16、BFLOAT16、FLOAT32；输入expandedX为量化类型（FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2、HIFLOAT4）时仅支持BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>scalesOptional</td>
        <td>输入</td>
        <td>公式中的<code>scales</code>，表示可选的路由权重。当输入expandedX为量化类型时，仅支持FLOAT32（FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2）或BFLOAT16（HIFLOAT4）。</td>
        <td>FLOAT16、BFLOAT16、FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>expertIdxOptional</td>
        <td>输入</td>
        <td>公式中的`expertIdx`。</td>
        <td>INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>x</td>
        <td>输入</td>
        <td>拷贝专家和常量专家使用的可选token输入，形状为<code>(NUM_ROWS, H)</code>。</td>
        <td>与expandedX一致</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>alpha1</td>
        <td>输入</td>
        <td>常量专家对token输入的可选缩放系数。常量专家区间为<code>[start, end)</code>时，形状为<code>(end - start, H)</code>。</td>
        <td>与expandedX一致</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>alpha2</td>
        <td>输入</td>
        <td>常量专家对偏移向量的可选缩放系数。常量专家区间为<code>[start, end)</code>时，形状为<code>(end - start, H)</code>。</td>
        <td>与expandedX一致</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>v</td>
        <td>输入</td>
        <td>常量专家的可选偏移向量。常量专家区间为<code>[start, end)</code>时，形状为<code>(end - start, H)</code>。</td>
        <td>与expandedX一致</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>expandedXScaleOptional</td>
        <td>输入</td>
        <td>expandedX的反量化系数。输入expandedX为HIFLOAT4、FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时必传。输入expandedX为HIFLOAT4时为FLOAT32类型，shape为 <code>[R,H/64]</code>，每64个元素共用一个系数。输入expandedX为FLOAT4_E2M1时shape为 <code>[R,ceil(H/64),2]</code>；输入expandedX为FLOAT8_E4M3FN/FLOAT8_E5M2时shape为 <code>[R,CeilAlign(CeilDiv(H,32),2)]</code>（R为expandedX物理行数），数据与scale同物理行。</td>
        <td>FLOAT8_E8M0；输入expandedX为HIFLOAT4时为FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>dropPadMode</td>
        <td>属性</td>
        <td>表示是否支持丢弃模式，并说明expandedRowIdx的排列方式。</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>zero_expert_range</td>
        <td>属性</td>
        <td>零计算专家的可选左闭右开区间<code>[start, end)</code>。</td>
        <td>List[INT64]</td>
        <td>-</td>
      </tr>
      <tr>
        <td>copy_expert_range</td>
        <td>属性</td>
        <td>拷贝专家的可选左闭右开区间<code>[start, end)</code>。</td>
        <td>List[INT64]</td>
        <td>-</td>
      </tr>
      <tr>
        <td>constant_expert_range</td>
        <td>属性</td>
        <td>常量专家的可选左闭右开区间<code>[start, end)</code>。</td>
        <td>List[INT64]</td>
        <td>-</td>
      </tr>
      <tr>
        <td>k</td>
        <td>属性</td>
        <td>表示每个token选出的top-K专家个数。属性k（小写）可选，默认1；K（大写）表示按下面的规则确定的路由数。scalesOptional不为空时，K取scalesOptional的shape第二维，若显式传入k>1则k必须与K一致；scalesOptional为空时，K取k，此时k必须大于0。该规则对量化输入（FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2、HIFLOAT4）和非量化输入相同：量化输入要求K大于0且索引长度能被K整除，NUM_ROWS由索引长度除以K得到；非量化输入按上述规则推导输出shape。</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>输出</td>
        <td>公式中的`out`。</td>
        <td>FLOAT16、BFLOAT16、FLOAT32；输入expandedX为量化类型（FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2、HIFLOAT4）时仅支持BFLOAT16</td>
        <td>ND</td>
      </tr>
    </tbody>
  </table>

- <term>Kirin X90处理器系列产品</term>、<term>Kirin 9030处理器系列产品</term>: 不支持BFLOAT16。

## 约束说明

- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>的非量化输入支持零计算专家、拷贝专家和常量专家。
- 三个专家区间均为左闭右开的`[start, end)`，要求`0 <= start < end`，且彼此不能重叠。当E可确定时，还要求`end <= E`。传入bias时，E取其第0维。drop pad模式下，E取expandedX的第0维，与bias的第0维一致（若传入bias）。
- 启用常量专家计算时，传入`constant_expert_range`、`expert_idx`、`x`、`alpha1`、`alpha2`和`v`。后三项的第0维均为区间长度`end - start`。未设置该区间时，省略这三个张量，或在非量化输入场景下传入形状为`(0, H)`的空张量。
- 非量化输入时，若`NUM_ROWS`或`H`为0，直接执行时返回形状为`(NUM_ROWS, H)`的空张量。
- ACLNN接口中，<code>HIFLOAT4</code>、<code>FLOAT4_E2M1</code>、<code>FLOAT8_E4M3FN</code> 和 <code>FLOAT8_E5M2</code> 输入仅支持V5。
- 输入为 `FLOAT4_E2M1` 时，H 为逻辑宽度，必须为正偶数；R 为 expandedX 的物理行数（2D 即 dim0，3D 为 E*C），裁剪后可小于 NUM_ROWS*K。dropPadMode 为 0/2 时 expandedX 为 `[R,H]`，为 1/3 时为 `[E,C,H]`。expandedXScaleOptional 的 shape 为 `[R,ceil(H/64),2]`，与 expandedX 的物理行对齐，每个反量化系数对应 32 个元素。
- 量化输入（<code>FLOAT4_E2M1</code>、<code>FLOAT8_E4M3FN</code>、<code>FLOAT8_E5M2</code>、<code>HIFLOAT4</code>）时：expandedRowIdx为<code>[NUM_ROWS*K]</code>。K的取法与非量化输入相同：scalesOptional传入时K取其shape第二维（显式传入k>1时必须一致），未传入时K取k（此时k必须大于0）；K必须大于0且索引长度必须能被K整除，NUM_ROWS由索引长度除以K得到，不从反量化scale的形状推导K。x1/x2/bias仅支持BFLOAT16；x2依赖x1，bias依赖expertIdx。无效路由整路跳过，包括bias。不支持输出再量化。
- 量化输入不支持零计算专家、拷贝专家和常量专家。x、alpha1、alpha2、v必须为None；三个特殊专家区间仅支持未设置，可传None、空列表或 [-1, -1]。
- 输入为 <code>FLOAT8_E4M3FN</code> 或 <code>FLOAT8_E5M2</code> 时，H为正整数，不要求为32的整数倍。dropPadMode为0/2时expandedX为 <code>[R,H]</code>（R为expandedX物理行数，可小于NUM_ROWS*K），为1/3时为 <code>[E,C,H]</code>（R=E*C）。expandedXScaleOptional的shape为 <code>[R,CeilAlign(CeilDiv(H,32),2)]</code>，数据与scale同物理行（与 <code>moe_init_routing_v3</code> 的MXFP8 scale输出布局一致），每个反量化系数对应一行中32个连续元素，行尾不足32个元素的块单独占一个系数；指向超出R的路由整路跳过。expandedX与expandedXScaleOptional必须为连续ND Tensor。
- 输入为 <code>HIFLOAT4</code> 时，H为逻辑宽度，必须为64的正整数倍；R为expandedX的物理行数（2D即dim0，3D为E*C），可小于NUM_ROWS*K，超出 <code>[0,R)</code> 的路由整路跳过。expandedXScaleOptional为 <code>[R,H/64]</code> 的FLOAT32 Tensor，scalesOptional为可选的 <code>[NUM_ROWS,K]</code> BFLOAT16路由权重。x1/x2为 <code>[NUM_ROWS,H]</code>，bias为 <code>[E,H]</code>，均使用BFLOAT16，输出为BFLOAT16。仅在 <term>Ascend 960DT系列产品</term> 上支持。
- 详细类型、布局及接口限制见 [ACLNN V5 文档](docs/aclnnMoeFinalizeRoutingV5.md)。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_moe_finalize_routing_v2.cpp](examples/test_aclnn_moe_finalize_routing_v2.cpp) | 通过[aclnnMoeFinalizeRoutingV2](docs/aclnnMoeFinalizeRoutingV2.md)接口调用MoeFinalizeRoutingV2算子。 |
| aclnn V4 接口 | - | 通过 [aclnnMoeFinalizeRoutingV4](docs/aclnnMoeFinalizeRoutingV4.md) 接口调用。 |
| aclnn V5 接口 | - | 通过 [aclnnMoeFinalizeRoutingV5](docs/aclnnMoeFinalizeRoutingV5.md) 接口调用。 |
| PyTorch API | - | 通过[moe_finalize_routing](../../moe/moe_finalize_routing_v2/docs/torchapi_moe_finalize_routing.md)接口调用moe_finalize_routing算子。 |
