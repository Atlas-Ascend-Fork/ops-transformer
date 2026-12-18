# MoeGatingTopKSoftmaxV2

## 产品支持情况

|产品      | 是否支持 |
|:-------------------------|:----------:|
|<term>Ascend 960DT系列产品</term>|      √     |
|<term>Ascend 950PR&950DT系列产品</term>|      √     |
|<term>Atlas A3系列产品</term>|      √     |
|<term>Atlas A2系列产品</term>|      √     |
|<term>Atlas 200I/500 A2推理产品</term>|      ×     |
|<term>Atlas推理系列产品</term>|      ×     |
|<term>Atlas训练系列产品</term>|      ×     |

## 功能说明

- 算子功能：MoE（Mixture of Experts）计算中，如果renorm=0，先对x的输出做Softmax计算，再取topK操作；如果renorm=1，先对x的输出做topK操作，再进行Softmax操作。其中yOut为softmax的topK结果；expertIdxOut为topK的indices结果即对应的专家序号；如果对应的行finished为True，则expert序号直接填num\_expert值（即x的最后一个轴大小）。

- 与V1算子的区别：本接口相比[MoeGatingTopKSoftmax](../moe_gating_top_k_softmax/README.md)做了如下功能变更，请根据实际情况选择合适的接口：
  - 新增属性`renorm`，用于控制Softmax和topK的计算顺序：`renorm=0`时，先对x做Softmax计算再取topK，计算流程与MoeGatingTopKSoftmax相同；`renorm=1`时，先对x取topK，再对取到的topK值做Softmax计算。
  - 新增属性`outputSoftmaxResultFlag`和可选输出`softmaxResultOutOptional`：`renorm=0`且`outputSoftmaxResultFlag=true`时，输出对x做Softmax计算的结果；`renorm=1`时该属性不生效，不输出Softmax的结果。
  - 删除输出`rowIdxOut`。

- 计算公式：

1. renorm = 0,

  $$
  softmaxResultOutOptional=softmax(x,axis=-1)
  $$

  $$
  yOut,expertIdxOut=topK(softmaxResultOutOptional,k=k)
  $$

2. renorm = 1

  $$
  topKOut,expertIdxOut=topK(x, k=k)
  $$

  $$
  yOut = softmax(topKOut,axis=-1)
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
        <td>公式中的`x`。</td>
        <td>FLOAT16、BFLOAT16、FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>finishedOptional</td>
        <td>可选输入</td>
        <td>不使用finished行掩码时可传nullptr；否则，finished为True时该行的expert序号填为num_expert（即x最后一维大小）。</td>
        <td>BOOL</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>k</td>
        <td>属性</td>
        <td>公式中的`k`，表示topK的k值。</td>
        <td>INT32</td>
        <td>-</td>
      </tr>
      <tr>
        <td>renorm</td>
        <td>属性</td>
        <td>公式中的`renorm`，表示renorm标记，取值0和1。</td>
        <td>INT32</td>
        <td>-</td>
      </tr>
      <tr>
        <td>outputSoftmaxResultFlag</td>
        <td>属性</td>
        <td>表示是否输出softmax的结果。</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
      <tr>
        <td>yOut</td>
        <td>输出</td>
        <td>公式中的`yOut`，表示对x做softmax后取的topK值。</td>
        <td>FLOAT16、BFLOAT16、FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>expertIdxOut</td>
        <td>输出</td>
        <td>公式中的`expertIdxOut`，在renorm=0时表示对x做softmax后取topK值的索引；在renorm=1时表示对x直接进行topK操作得到的索引，即专家的序号。</td>
        <td>INT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>softmaxResultOutOptional</td>
        <td>输出</td>
        <td>公式中的`softmaxResultOutOptional`，表示计算过程中Softmax的结果。</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
    </tbody>
  </table>

## 约束说明

- k的取值范围为 `1 <= k <= min(1024, x最后一维大小)`。
- renorm的值只支持0和1。
- x和finishedOptional的每一维大小应不大于int32的最大值2147483647。
- <term>Ascend 950PR&950DT系列产品</term>：
  - x除最后一维外各维乘积应不大于int32的最大值2147483647。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_moe_gating_top_k_softmax_v2.cpp](examples/test_aclnn_moe_gating_top_k_softmax_v2.cpp) | 通过[aclnnMoeGatingTopKSoftmaxV2](docs/aclnnMoeGatingTopKSoftmaxV2.md)接口方式调用MoeGatingTopKSoftmaxV2算子。 |
