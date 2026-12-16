# MoeTokenPermuteGrad

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

<term>Ascend 960DT系列产品</term>目前通过[aclnnMoeTokenPermuteGrad](docs/aclnnMoeTokenPermuteGrad.md)接口支持：调用该接口时，框架内部会转调用[aclnnMoeInitRoutingV2Grad](../moe_init_routing_v2_grad/docs/aclnnMoeInitRoutingV2Grad.md)接口，参数映射关系见下文约束说明。MoeTokenPermuteGrad算子本体的配置尚未注册Ascend 960DT，暂不支持图模式调用。

## 功能说明

算子功能：aclnnMoeTokenPermute的反向传播计算。

计算公式：
  $$
  inputGrad = permutedOutputGrad.indexSelect(0, sortedIndices)
  $$

  $$
  inputGrad = inputGrad.reshape(-1, numTopk, hiddenSize)
  $$

  $$
  inputGrad = inputGrad.sum(dim = 1)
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
   <td>permuted_output_grad</td>
   <td>输入</td>
   <td>正向输出permutedTokens的梯度，对应公式中的`permutedOutputGrad`。</td>
   <td>BFLOAT16、FLOAT16、FLOAT32</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>sorted_indices</td>
   <td>输入</td>
   <td>排序的索引值，对应公式中的`sortedIndices`。</td>
   <td>INT32</td>
   <td>ND</td>
  </tr>
  <tr>
   <td>num_topk</td>
   <td>属性</td>
   <td>被选中的专家个数，对应公式中的`numTopk`。</td>
   <td>INT</td>
   <td>-</td>
  </tr>
  <tr>
   <td>padded_mode</td>
   <td>可选属性</td>
   <td>pad模式的开关，默认值为`false`。</td>
   <td>BOOL</td>
   <td>-</td>
  </tr>
  <tr>
   <td>input_grad</td>
   <td>输出</td>
   <td>输出token的梯度，对应公式中的`inputGrad`。</td>
   <td>BFLOAT16、FLOAT16、FLOAT32</td>
   <td>ND</td>
  </tr>
 </tbody></table>

## 约束说明

- permuted_output_grad和input_grad的数据类型需相同。
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：num_topk <= 512。
- <term>Ascend 960DT系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：
  在调用本接口时，框架内部会转调用[aclnnMoeInitRoutingV2Grad](../moe_init_routing_v2_grad/docs/aclnnMoeInitRoutingV2Grad.md)接口，如果出现参数错误提示，请参考以下参数映射关系（括号里是aclnnMoeTokenPermuteGrad接口的参数名）：
  - `permuted_output_grad`（permutedOutputGrad）输入等同于aclnnMoeInitRoutingV2Grad接口的gradExpandedX输入。
  - `sorted_indices`（sortedIndices）输入等同于aclnnMoeInitRoutingV2Grad接口的expandedRowIdx输入。
  - `num_topk`（numTopk）输入等同于aclnnMoeInitRoutingV2Grad接口的topK输入。
  - `padded_mode`（paddedMode）仅支持false，对应aclnnMoeInitRoutingV2Grad接口的dropPadMode取值为0。
  - `input_grad`（out）输出等同于aclnnMoeInitRoutingV2Grad接口的out输出。

## 调用说明

| 调用方式  | 样例代码                                  | 说明                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| aclnn接口 | [test_aclnn_moe_token_permute_grad.cpp](examples/test_aclnn_moe_token_permute_grad.cpp) | 通过[aclnnMoeTokenPermuteGrad](docs/aclnnMoeTokenPermuteGrad.md)接口方式调用MoeTokenPermuteGrad算子。 |
