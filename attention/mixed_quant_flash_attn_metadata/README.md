# MixedQuantFlashAttnMetadata

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | × |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：MixedQuantFlashAttnMetadata是MixedQuantFlashAttn算子的前置算子，用于为后续Attention计算生成负载均衡的任务划分方案。本算子不执行实际的Attention计算，而是根据输入参数在AI CPU计算出每个AI Core应处理的Attention计算起止范围，从而最大化计算资源的利用率，避免各Core间负载不均衡的问题。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 650px">
  <col style="width: 110px">
  <col style="width: 90px">
</colgroup>
<thead>
  <tr>
    <th>参数名</th>
    <th>输入/输出/属性</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>数据格式</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td>cu_seqlens_q</td>
    <td>可选输入</td>
    <td>表示不同Batch中<em>Q</em>的有效Sequence Length，shape为(B+1, )。默认值为None。</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>seqused_q</td>
    <td>可选输入</td>
    <td>表示不同Batch中<em>Q</em>实际参与运算的Sequence Length，shape为(B, )。默认值为None。</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>seqused_kv</td>
    <td>可选输入</td>
    <td>表示不同Batch中<em>K</em>、<em>V</em>实际参与运算的Sequence Length，shape为(B, )。当前仅支持PA场景，必须传入。</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>num_heads_q</td>
    <td>属性</td>
    <td>表示<em>Q</em>的head个数。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>num_heads_kv</td>
    <td>属性</td>
    <td>表示<em>K</em>、<em>V</em>的head个数。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>head_dim</td>
    <td>属性</td>
    <td>表示注意力头的维度，当前仅支持128或256。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>quant_mode</td>
    <td>属性</td>
    <td>表示量化模式，支持A16C4_KV_MXFP4_SOFTMAX_FP32（MXFP4）和A16C4_KV_HIF4_SOFTMAX_FP32（HiFP4）。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>batch_size</td>
    <td>可选属性</td>
    <td>表示Batch数量，取值范围为[0, 65536)，默认值为None。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>max_seqlen_q</td>
    <td>可选属性</td>
    <td>表示<em>Q</em>的最长Sequence Length，取值范围为[-1, INT32_MAX]，默认值为-1。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>max_seqlen_kv</td>
    <td>可选属性</td>
    <td>表示<em>K</em>、<em>V</em>的最长Sequence Length，取值范围为[-1, INT32_MAX]，默认值为-1。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>mask_mode</td>
    <td>可选属性</td>
    <td>表示<em>Q</em>和<em>K</em>、<em>V</em>计算的mask模式，当前支持0（NO_MASK）、3（CAUSAL）、4（SLIDING_WINDOW），默认值为0。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>win_left</td>
    <td>可选属性</td>
    <td>表示<em>Q</em>对过去token计算的数量，取值范围为[-1, INT32_MAX]，-1表示无穷大，默认值为-1。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>win_right</td>
    <td>可选属性</td>
    <td>表示<em>Q</em>对未来token计算的数量，取值范围为[-1, INT32_MAX]，-1表示无穷大，默认值为-1。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>layout_q</td>
    <td>可选属性</td>
    <td>表示<em>Q</em>的排列格式，支持BSND、BNSD、TND，默认值为BSND。</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>layout_kv</td>
    <td>可选属性</td>
    <td>表示<em>K</em>、<em>V</em>的排列格式，支持PA_BBND、PA_BNBD、PA_NZ，默认值为PA_BBND。</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>layout_attn_out</td>
    <td>可选属性</td>
    <td>表示输出attn_out的排列格式，支持BSND、BNSD、TND，默认值为BSND。</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>metadata</td>
    <td>输出</td>
    <td>表示负载均衡结果输出，shape为(ceil(((AIC + AIV) × B × KV_N + 1) × 16 / 4096) × 4096, )。</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
</tbody>
</table>

说明：上表中B表示Batch数量（对应batch_size），KV_N表示K、V的head个数（对应num_heads_kv），AIC、AIV分别表示当前流可用的AI Core与AI Vector核数，ceil表示向上取整。

## 约束说明

MixedQuantFlashAttnMetadata算子须与MixedQuantFlashAttn主算子配套使用，两者入参必须保持一致，否则行为未定义。详细约束见PyTorch接口文档的[约束说明](../mixed_quant_flash_attn/docs/torchapi_mixed_quant_flash_attn.md#约束说明)。

## 调用说明

- <term>Ascend 960DT系列产品</term>：

  | 调用方式 | 样例代码 | 说明 |
  | ---------- | -------- | --------------------------------------------- |
  | PyTorch API | [调用示例](../mixed_quant_flash_attn/docs/torchapi_mixed_quant_flash_attn.md#调用示例) | 通过[mixed_quant_flash_attn_metadata](../mixed_quant_flash_attn/docs/torchapi_mixed_quant_flash_attn.md)接口调用MixedQuantFlashAttnMetadata算子。 |

## 参考资源

- 配套主算子：[MixedQuantFlashAttn](../mixed_quant_flash_attn/README.md)
- [torchapi接口文档](../mixed_quant_flash_attn/docs/torchapi_mixed_quant_flash_attn.md)
- 负载均衡公共组件：[section_stream_k](../common/op_kernel/load_balance/section_stream_k/)
