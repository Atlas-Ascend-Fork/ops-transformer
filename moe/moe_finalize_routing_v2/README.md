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
        <td>FLOAT16、BFLOAT16、FLOAT32、FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2</td>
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
        <td>FLOAT16、BFLOAT16、FLOAT32；输入为量化类型（FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2）时仅支持 BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>x2Optional</td>
        <td>输入</td>
        <td>公式中的`x2`。</td>
        <td>FLOAT16、BFLOAT16、FLOAT32；输入为量化类型（FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2）时仅支持 BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>biasOptional</td>
        <td>输入</td>
        <td>公式中的`bias`。</td>
        <td>FLOAT16、BFLOAT16、FLOAT32；输入为量化类型（FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2）时仅支持 BFLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>scalesOptional</td>
        <td>输入</td>
        <td>公式中的`scales`，表示可选的路由权重。当 expandedX 输入为量化类型（FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2）时，仅支持 FLOAT32。</td>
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
        <td>expandedX 的块反量化系数。输入为 FLOAT4_E2M1、FLOAT8_E4M3FN 或 FLOAT8_E5M2 时必传。FLOAT4_E2M1 时 shape 为 `[R,ceil(H/64),2]`；FLOAT8_E4M3FN/FLOAT8_E5M2 时 shape 为 `[R,CeilAlign(CeilDiv(H,32),2)]`（R 为 expandedX 物理行数），数据与 scale 同物理行。</td>
        <td>FLOAT8_E8M0</td>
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
        <td>表示每个token选出的top-K专家个数。expandedX为非量化类型且scalesOptional不为空时，若k>1则校验k必须与scalesOptional的shape第二维一致；scalesOptional为空时，直接使用k推导输出shape。默认值为1。 输入为 FLOAT4_E2M1、FLOAT8_E4M3FN 或 FLOAT8_E5M2 时，k 为必填项：使用 k 和索引长度推导 NUM_ROWS，不从反量化系数的 shape 推导 K。</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>输出</td>
        <td>公式中的`out`。</td>
        <td>FLOAT16、BFLOAT16、FLOAT32；输入为量化类型（FLOAT4_E2M1、FLOAT8_E4M3FN、FLOAT8_E5M2）时仅支持 BFLOAT16</td>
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
- ACLNN 接口中，`FLOAT4_E2M1`、`FLOAT8_E4M3FN` 和 `FLOAT8_E5M2` 输入仅支持 V5。
- 输入为 `FLOAT4_E2M1` 时，H 为逻辑宽度，必须为正偶数；R 为 expandedX 的物理行数（2D 即 dim0，3D 为 E*C），裁剪后可小于 NUM_ROWS*K。dropPadMode 为 0/2 时 expandedX 为 `[R,H]`，为 1/3 时为 `[E,C,H]`。expandedXScaleOptional 的 shape 为 `[R,ceil(H/64),2]`，与 expandedX 的物理行对齐，每个反量化系数对应 32 个元素。
- 量化输入（`FLOAT4_E2M1`、`FLOAT8_E4M3FN`、`FLOAT8_E5M2`）时：expandedRowIdx 为 `[NUM_ROWS*K]`，k 为必填项且必须大于 0，索引长度必须能被 k 整除；NUM_ROWS 由索引长度除以 k 得到，k 不从 scale 形状推导。x1/x2/bias 仅支持 BFLOAT16；x2 依赖 x1，bias 依赖 expertIdx。无效路由整路跳过，包括 bias。不支持输出再量化。
- 量化输入不支持零计算专家、拷贝专家和常量专家。x、alpha1、alpha2、v 和三个特殊专家区间必须传空。
- 输入为 `FLOAT8_E4M3FN` 或 `FLOAT8_E5M2` 时，H 必须为 32 的正整数倍。dropPadMode 为 0/2 时 expandedX 为 `[R,H]`（R 为 expandedX 物理行数，可小于 NUM_ROWS*K），为 1/3 时为 `[E,C,H]`（R=E*C）。expandedXScaleOptional 的 shape 为 `[R,CeilAlign(CeilDiv(H,32),2)]`，数据与 scale 同物理行（与 `moe_init_routing_v3` 的 MXFP8 scale 输出布局一致），每个反量化系数对应一行中 32 个连续元素；指向超出 R 的路由整路跳过。expandedX 与 expandedXScaleOptional 必须为连续 ND Tensor。
- 详细类型、布局及接口限制见 [ACLNN V5 文档](docs/aclnnMoeFinalizeRoutingV5.md)。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_moe_finalize_routing_v2.cpp](examples/test_aclnn_moe_finalize_routing_v2.cpp) | 通过[aclnnMoeFinalizeRoutingV2](docs/aclnnMoeFinalizeRoutingV2.md)接口调用MoeFinalizeRoutingV2算子。 |
| aclnn V4 接口 | - | 通过 [aclnnMoeFinalizeRoutingV4](docs/aclnnMoeFinalizeRoutingV4.md) 接口调用。 |
| aclnn V5 接口 | - | 通过 [aclnnMoeFinalizeRoutingV5](docs/aclnnMoeFinalizeRoutingV5.md) 接口调用。 |
| PyTorch API | - | 通过[moe_finalize_routing](../../moe/moe_finalize_routing_v2/docs/torchapi_moe_finalize_routing.md)接口调用moe_finalize_routing算子。 |
