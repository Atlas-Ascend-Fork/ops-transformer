# MoeInitRoutingV2

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 960DT系列产品</term>   |     √    |
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     √    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：该算子对应MoE（Mixture of Experts，混合专家模型）中的**Routing计算**，以token特征x和专家索引expertIdx作为输入，其中expertIdx可由MoeGatingTopKSoftmax算子生成，并输出Routing矩阵expanded_x等结果供后续计算使用。本接口针对V1接口（MoeInitRouting，源码未开放）做了如下功能变更，请根据实际情况选择合适的接口：

  - 新增Drop模式，在该模式下输出内容会将每个专家需要处理的Token个数对齐为expertCapacity个，超过expertCapacity个的Token会被Drop，不足的会用0填充。
  - 新增Dropless模式下expertTokensCountOrCumsumOut可选输出，输出每个专家需要处理的累积Token个数（Cumsum），或每个专家需要处理的Token数（Count）。
  - 新增Drop模式下expertTokensBeforeCapacityOut可选输出，输出每个专家在Drop前应处理的Token个数。
  - 删除rowIdx输入。

  **说明：**
  Routing计算是MoE模型中的一个环节。MoE模型主要由一组专家模型和一个门控模型组成，在计算时，输入的数据会先根据门控网络（Gating Network，包含MoeGatingTopKSoftmax算子）计算出每个数据元素对应权重最高的k个专家，然后该结果会输入MoeInitRouting算子，生成Routing矩阵。在后续，模型中的每个专家会根据Routing矩阵处理其应处理的数据，产生相应的输出。各专家的输出最后与权重加权求和，形成最终的预测结果。

- 计算公式：

  1.对输入expertIdx做排序，得出排序后的结果sortedExpertIdx和对应的序号sortedRowIdx：

  $$
  sortedExpertIdx, sortedRowIdx=keyValueSort(expertIdx)
  $$

  2.以sortedRowIdx做位置映射得出expandedRowIdxOut：

  $$
  expandedRowIdxOut[sortedRowIdx[i]]=i
  $$

  3.在Dropless/Active场景下，按sortedRowIdx的顺序从x读取对应token特征，得出expandedXOut。每个token对应k个路由索引，因此输入行号为路由索引整除k。输出行数在activeNum为0时为numRows*k，在activeNum大于0时为min(activeNum, numRows*k)：

  $$
  expandedXOut[i]=x[\lfloor sortedRowIdx[i]/k \rfloor]
  $$

  在Drop/Pad场景下，仍按路由索引整除k确定输入行，每个专家保留至多expertCapacity个token，超过容量的丢弃，不足的补0，输出shape为[expertNum, expertCapacity, h]，其中h为每个token的特征长度，与输入x的最后一维一致。

  4.对sortedExpertIdx的每个专家统计直方图结果，再进行Cumsum，得出expertTokensCountOrCumsumOut：

  $$
  expertTokensCountOrCumsumOut[i]=Cumsum(Histogram(sortedExpertIdx))
  $$

  5.对sortedExpertIdx的每个专家统计直方图结果，得出expertTokensBeforeCapacityOut：

  $$
  expertTokensBeforeCapacityOut[i]=Histogram(sortedExpertIdx)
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
      <td>x</td>
      <td>输入</td>
      <td>为MOE的输入，即token特征输入。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>expertIdx</td>
      <td>输入</td>
      <td>为每个Token对应的k个处理专家的序号。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>activeNum</td>
      <td>属性</td>
      <td>表示是否为Active场景。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertCapacity</td>
      <td>属性</td>
      <td>表示每个专家能够处理的tokens数。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertNum</td>
      <td>属性</td>
      <td>表示专家数，值范围大于等于0。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dropPadMode</td>
      <td>属性</td>
      <td>表示是否为Drop/Pad场景。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertTokensCountOrCumsumFlag</td>
      <td>属性</td>
      <td>取值为0、1和2。
        0：表示不输出expertTokensCountOrCumsumOut。
        1：表示输出的值为各个专家处理的token数量的累计值。
        2：表示输出的值为各个专家处理的token数量。</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expertTokensBeforeCapacityFlag</td>
      <td>属性</td>
      <td>取值为false和true。
        false：表示不输出expertTokensBeforeCapacityOut。
        true：表示输出的值为在drop之前各个专家处理的token数量。</td>
      <td>BOOL</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expandedXOut</td>
      <td>输出</td>
      <td>根据expertIdx进行扩展过的特征，在Dropless/Active场景下要求是一个2D的Tensor。</td>
      <td>FLOAT16、BFLOAT16、FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>expandedRowIdxOut</td>
      <td>输出</td>
      <td>expandedXOut和x的索引映射关系，要求是一个1D的Tensor。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>expertTokensCountOrCumsumOut</td>
      <td>输出</td>
      <td>输出每个专家处理的token数量的统计结果及累加值，通过expertTokensCountOrCumsumFlag参数控制是否输出。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>expertTokensBeforeCapacityOut</td>
      <td>输出</td>
      <td>输出drop之前每个专家处理的token数量的统计结果。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：expertIdx数据类型支持INT32、INT64，要求是2D的shape [numRows, k]或1D的shape [numRows]（1D时等价于k=1）。
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas推理系列产品</term>：expertIdx数据类型支持INT32，要求是2D的shape [numRows, k]。
- 输入x都必须为2维，且x的numRows等于expertIdx的numRows。
- 在Drop/Pad场景下或者非Drop/Pad场景下且需要输出统计结果时，expertIdx的值域范围为[0, expertNum - 1]；其他场景要求expertIdx大于等于0且小于2^24（16777216）。排序时expertIdx以FP32参与比较，INT32和INT64均受此限制，超出该范围的不同整数会合并为同一个值，导致排序结果错误。
- dropPadMode为1时，expertNum必须大于0，expertCapacity的取值范围为(0, numRows]，允许expertCapacity等于numRows。
- dropPadMode为0时，expertCapacity需大于等于0，其值不参与输出计算，不受numRows的上限约束。
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：expertIdx的元素个数须满足`numRows * k ≤ 2147483647`；Drop/Pad场景下还须满足`expertNum * expertCapacity ≤ 2147483647`。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_moe_init_routing_v2](examples/test_aclnn_moe_init_routing_v2.cpp) | 通过[aclnnMoeInitRoutingV2](docs/aclnnMoeInitRoutingV2.md)接口方式调用MoeInitRoutingV2算子。 |
