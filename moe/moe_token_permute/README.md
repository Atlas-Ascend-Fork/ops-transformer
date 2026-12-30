# MoeTokenPermute

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- **算子功能**：MoE的permute计算，根据索引indices将tokens广播并排序。
- **计算公式**：
  - paddedMode为`false`时

    $$
    sortedIndicesFirst=argSort(indices)
    $$

    $$
    sortedIndicesOut=argSort(sortedIndicesFirst)
    $$

    $$
    permuteTokensOut[sortedIndicesOut[i]]=tokens[i//topK]
    $$

  - paddedMode为`true`时

    $$
    permuteTokensOut[i]=tokens[Indices[i]]
    $$

    $$
    sortedIndicesOut=indices
    $$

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
      <td>tokens</td>
      <td>输入</td>
      <td>输入token，对应公式中的`tokens`。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32、INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>indices</td>
      <td>输入</td>
      <td>输入indices，对应公式中的`Indices`。tokens数据类型为INT8时，取值范围为`[0, 10240)`。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>numOutTokens</td>
      <td>属性</td>
      <td>有效输出token数，设置为0时，表示不会删除任何token。不为0时，会按照numOutTokens进行切片丢弃按照indices排序好的token中超过numOutTokens的部分，为负数时按照切片索引为负数时处理。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>paddedMode</td>
      <td>属性</td>
      <td>paddedMode为true时表示indices已被填充为代表每个专家选中的token索引，此时不对indices进行排序。目前仅支持paddedMode为false。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>permuteTokensOut</td>
      <td>输出</td>
      <td>根据indices进行扩展并排序过的tokens，对应公式中的`permuteTokensOut`。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32、INT8</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>sortedIndicesOut</td>
      <td>输出</td>
      <td>permuteTokensOut和tokens的映射关系，对应公式中的`sortedIndicesOut`。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>

  </tbody></table>

## 约束说明

- indices要求元素个数小于`16777215`，值大于等于`0`且小于`16777215`。在Ascend 950上调用`aclnnMoeTokenPermute`且tokens数据类型为INT8时，indices表示expert ID，取值范围为`[0, 10240)`。
- 调用`aclnnMoeTokenPermute`时，tokens维度不小于2，indices必须为1D或2D。
- 调用`aclnnMoeTokenPermuteV2`时，tokens必须为2D，indices必须为1D或2D。
- 不支持paddedMode为`true`。
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：topK小于等于512。
- <term>Ascend 950PR&950DT系列产品</term>：
  - **非INT8路径**：在调用本接口时，框架内部会转调用[aclnnMoeInitRoutingV2](../moe_init_routing_v2/docs/aclnnMoeInitRoutingV2.md)接口，如果出现参数错误提示，请参考以下参数映射关系：
    - tokens输入等同于aclnnMoeInitRoutingV2接口的x输入。
    - indices输入等同于aclnnMoeInitRoutingV2接口的expertIdx输入。
    - numOutTokens按文档语义折算为有效行数后，作为aclnnMoeInitRoutingV2接口的activeNum输入；折算后行数为0时按全部行数调用，且不回写permuteTokensOut。
    - paddedMode输入等同于aclnnMoeInitRoutingV2接口的dropPadMode输入。
    - permuteTokensOut输出等同于aclnnMoeInitRoutingV2接口的expandedXOut输出。
    - sortedIndicesOut输出等同于aclnnMoeInitRoutingV2接口的expandedRowIdxOut输出。
  - **INT8路径**：当tokens数据类型为INT8时，框架内部会转调用[aclnnMoeInitRoutingV3](../moe_init_routing_v3/docs/aclnnMoeInitRoutingV3.md)接口（非量化模式），参数映射关系：
    - tokens输入等同于aclnnMoeInitRoutingV3接口的x输入。
    - indices输入等同于aclnnMoeInitRoutingV3接口的expertIdx输入（内部会转换为INT32）。
    - aclnnMoeInitRoutingV3接口的activeNum输入为indices的元素个数，numOutTokens不直接传递给aclnnMoeInitRoutingV3。
    - permuteTokensOut输出取自aclnnMoeInitRoutingV3接口的expandedXOut输出，按numOutTokens折算出的行数切片后回写。
    - sortedIndicesOut输出取自aclnnMoeInitRoutingV3接口的expandedRowIdxOut输出（完整长度为tokens的行数 * topK）。
    - aclnnMoeInitRoutingV3内部产生的expandedScale和expertTokensCount为中间结果，不暴露给调用方。
  - **V2量化路径**：调用[aclnnMoeTokenPermuteV2](docs/aclnnMoeTokenPermuteV2.md)接口时，框架内部同样转调用aclnnMoeInitRoutingV3接口，参数映射关系：
    - quantMode输入等同于aclnnMoeInitRoutingV3接口的quantMode输入。
    - permuteTokensOut、sortedIndicesOut分别取自aclnnMoeInitRoutingV3接口的expandedX、expandedRowIdx输出，按用户声明的shape切片后回写。
    - expandedScaleOut输出取自aclnnMoeInitRoutingV3接口的expandedScale输出，shape由quantMode决定：quantMode为2或3（MXFP8）时为[M, AlignUp(CeilDiv(H, 32), 2)]，quantMode为9（MXFP4）时为[M, CeilDiv(H, 64), 2]，其中M为permuteTokensOut的行数，H为隐藏维大小。非量化模式（quantMode为-1）下不回写expandedScaleOut，传入shape为[0]的空Tensor即可。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_moe_token_permute](examples/test_aclnn_moe_token_permute.cpp) | 通过[aclnnMoeTokenPermute](docs/aclnnMoeTokenPermute.md)接口方式调用MoeTokenPermute算子。 |
| PyTorch API | - | 通过[moe_token_permute](../../moe/moe_token_permute/docs/torchapi_moe_token_permute.md)接口调用moe_token_permute算子。 |
