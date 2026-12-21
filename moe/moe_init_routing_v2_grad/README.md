# MoeInitRoutingV2Grad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- **算子功能**：[aclnnMoeInitRoutingV2](../moe_init_routing_v2/docs/aclnnMoeInitRoutingV2.md)的反向传播，完成tokens的加权求和。
- **计算公式**：每个 token 对应 `topK` 个路由索引。输出的第 `i` 行是这些路由的梯度之和。

  $$
  gradX_i = \sum_{t=0}^{topK-1} G(expandedRowIdx[i * topK + t])
  $$

  设 `r` 为路由索引，`G(r)` 为该路由贡献的梯度向量。

  - Dropless（`dropPadMode=0`，`activeNum=0`）：取 `gradExpandedX[r]`。
  - Active（`dropPadMode=0`，`activeNum>0`）：仅当 `0 <= r < activeNum` 时取 `gradExpandedX[r]`。若 `r >= activeNum`，该路由贡献零向量。
  - DropPad（`dropPadMode=1`）：将 `gradExpandedX` 从 `[E, C, H]` 展平为 `[E*C, H]`。若 `r = -1`，该路由已丢弃，贡献零向量。否则取展平后的第 `r` 行。

在 DropPad 模式下，若 `topK=2`，某个 token 的路由索引为 `[0, -1]`，则第二条路由被丢弃，该 token 的梯度等于 `gradExpandedX` 展平后的第 0 行。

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
      <td>gradExpandedX</td>
      <td>输入</td>
      <td>表示Routing过后的目标张量，对应公式中的`gradExpandedX`。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>expandedRowIdx</td>
      <td>输入</td>
      <td>表示token按照专家序排序索引，对应公式中的`expandedRowIdx`。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>topK</td>
      <td>属性</td>
      <td>topk值，对应公式中的`topk值`。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dropPadMode</td>
      <td>属性</td>
      <td>0 表示 Dropless，1 表示 DropPad。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activeNum</td>
      <td>属性</td>
      <td>仅在 dropPadMode 为 0 时生效。0 表示不截断，大于 0 时指定参与累加的有效行数。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out</td>
      <td>输出</td>
      <td>表示Routing反向输出，对应公式中的`gradX`。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

  无。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_moe_init_routing_v2_grad](examples/test_aclnn_moe_init_routing_v2_grad.cpp) | 通过[aclnnMoeInitRoutingV2Grad](docs/aclnnMoeInitRoutingV2Grad.md)接口方式调用MoeInitRoutingV2Grad算子。 |
| PyTorch API | - | 通过[moe_init_routing_grad](../../moe/moe_init_routing_v2_grad/docs/torchapi_moe_init_routing_grad.md)接口调用moe_init_routing_grad算子。 |
