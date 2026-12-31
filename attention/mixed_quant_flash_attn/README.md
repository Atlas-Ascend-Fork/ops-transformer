# MixedQuantFlashAttn

## 产品支持情况

| 产品 | 是否支持 |
|:-----|:--------:|
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | × |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

各产品支持的量化模式见[功能说明](#功能说明)，完整参数与约束见[接口文档](./docs/torchapi_mixed_quant_flash_attn.md)。

## 功能说明

- 算子功能：基于FlashAttention算法实现混合量化self-attention（自注意力）计算。算子不单独使用，须与mixed_quant_flash_attn_metadata配套：metadata完成分核调度与逐核任务区间编码，主算子按metadata执行计算。两者入参必须保持一致，否则行为未定义。

- 各产品支持的量化模式：
  - <term>Ascend 960DT系列产品</term>：支持MXFP4（A16C4_KV_MXFP4_SOFTMAX_FP32）和HiFP4（A16C4_KV_HIF4_SOFTMAX_FP32）。Q保持FLOAT16或BFLOAT16不量化，K/V采用4-bit量化存储，softmax中间结果使用FLOAT32。

- 计算公式：

  反量化阶段，Q保持原精度，K/V转换到计算域：

  $$
  K_{fp} = K_{quant} \times k\_descale,\quad V_{fp} = V_{quant} \times v\_descale
  $$

  注意力计算阶段：

  $$
  Attention(Q, K_{fp}, V_{fp}) = Softmax(softmax\_scale \cdot Q K_{fp}^{T} + mask) V_{fp}
  $$

  其中$softmax\_scale$在Torch接口省略时默认取$1.0$，$Q \in (Q_S, Q_N, D)$，$K, V \in (KV_S, KV_N, D)$，$D$为head dim。FlashAttention算法将$Q_S \times KV_S$的注意力矩阵按块（tile）分块计算，避免实例化完整注意力矩阵，显存复杂度由$O(Q_S \cdot KV_S)$降至$O(tile_M \cdot tile_N)$，其中$tile_M$、$tile_N$分别为Q方向与KV方向的分块大小。

符号说明：

| 符号 | 含义 |
|:-----|:-----|
| B | batch size |
| Q_S、Q_N、Q_T | Q的序列长度、head数，以及变长拼接后（TND）的总token数 |
| KV_S、KV_N | KV的序列长度和head数 |
| D | Q/K/V的head dim，当前支持128或256 |
| g | Q_N / KV_N，即每个KV head共享的Q head数 |
| Q方向、KV方向 | 注意力矩阵的行、列方向，对应tile_M与tile_N的切分方向 |
| mask | 注意力掩码项，由mask_mode、win_left、win_right及attn_mask共同决定 |

- 量化模式：

| quant_mode | K/V量化粒度与系数 |
|:-----------|:------------------|
| A16C4_KV_MXFP4_SOFTMAX_FP32 | MXFP4（FLOAT4_E2M1），分块量化；系数FLOAT8_E8M0，每32元素一组 |
| A16C4_KV_HIF4_SOFTMAX_FP32 | HiFP4（HIFLOAT4），分块量化；系数HIFLOAT4_SCALE，每64元素一组 |

- 支持范围：

| 能力 | 取值 | 说明 |
|:-----|:-----|:-----|
| layout_q / layout_attn_out | BSND、BNSD、TND | 输入与输出的排布，layout_attn_out须与layout_q匹配 |
| layout_kv | PA_BBND、PA_BNBD、PA_NZ | 仅支持分页KV，具体约束见[约束说明](#约束说明) |
| mask_mode | 0（NO_MASK）、3（CAUSAL）、4（SLIDING_WINDOW） | 掩码和窗口参数的取值见[参数说明](#参数说明)和[约束说明](#约束说明) |
| sinks | 可选 | 传入时参与softmax分母的max与sum计算 |
| return_softmax_lse | 可选 | 输出每行的log-sum-exp |
| 量化数据类型 | MXFP4、HiFP4 | 由quant_mode决定 |

- 前置依赖：调用本算子前必须先调用mixed_quant_flash_attn_metadata生成metadata并传入。metadata记录AICore/AIVCore的任务切分结果；在TND排布或传入seqused_q/seqused_kv的变长场景下，metadata还携带逐batch的调度信息。

## 参数说明

<table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 550px">
  <col style="width: 220px">
  <col style="width: 80px">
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
    <td>q</td>
    <td>输入</td>
    <td>公式中的<em>Q</em>。</td>
    <td>BFLOAT16、FLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>k</td>
    <td>输入</td>
    <td>公式中的<em>K</em>。</td>
    <td>FLOAT4_E2M1、HIFLOAT4</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>v</td>
    <td>输入</td>
    <td>公式中的<em>V</em>。</td>
    <td>FLOAT4_E2M1、HIFLOAT4</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>k_descale</td>
    <td>输入</td>
    <td><em>K</em>的反量化缩放因子。</td>
    <td>FLOAT8_E8M0、HIFLOAT4_SCALE</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>v_descale</td>
    <td>输入</td>
    <td><em>V</em>的反量化缩放因子。</td>
    <td>FLOAT8_E8M0、HIFLOAT4_SCALE</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>block_table</td>
    <td>可选输入</td>
    <td>用于分块注意力计算中的块索引映射，当前仅支持PA场景，必须传入。</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>cu_seqlens_q</td>
    <td>可选输入</td>
    <td><em>Q</em>的累积序列长度，用于处理变长序列，第一个元素必须为0。仅在layout_q为TND时支持配置。默认值为None。</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>seqused_q</td>
    <td>可选输入</td>
    <td>指定每个Batch中<em>Q</em>实际使用的序列长度，截断冗余运算。默认值为None。</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>seqused_kv</td>
    <td>可选输入</td>
    <td>指定每个Batch中<em>K</em>、<em>V</em>实际使用的序列长度，截断冗余运算。当前仅支持PA场景，必须传入。</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>sinks</td>
    <td>可选输入</td>
    <td>表示通过可学习的“Sink Token”起到吸收Attention Score的作用。默认值为None。</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>attn_mask</td>
    <td>可选输入</td>
    <td>注意力掩码矩阵。默认值为None。</td>
    <td>INT8</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>metadata</td>
    <td>可选输入</td>
    <td>mixed_quant_flash_attn_metadata生成的任务切分结果，当前版本必须传入。</td>
    <td>INT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>quant_mode</td>
    <td>属性</td>
    <td>量化模式，支持A16C4_KV_MXFP4_SOFTMAX_FP32（MXFP4）和A16C4_KV_HIF4_SOFTMAX_FP32（HiFP4）。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>softmax_scale</td>
    <td>可选属性</td>
    <td>可显式设置缩放因子，覆盖默认计算，默认值为1.0。</td>
    <td>FLOAT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>mask_mode</td>
    <td>可选属性</td>
    <td>掩码模式。0（NO_MASK）为全计算，3（CAUSAL）为Causal模式，4（SLIDING_WINDOW）为Window模式，默认值为0。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>win_left</td>
    <td>可选属性</td>
    <td>window左界限，取值范围为[-1, INT32_MAX]。默认值为-1，在Window模式下表示左侧无界；mask_mode为0和3时须为-1。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>win_right</td>
    <td>可选属性</td>
    <td>window右界限，取值范围为[-1, INT32_MAX]。默认值为-1，在Window模式下表示右侧无界；mask_mode为0和3时须为-1。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>max_seqlen_q</td>
    <td>可选属性</td>
    <td>指定<em>Q</em>序列的长度上限，取值范围为[-1, INT32_MAX]，默认值为-1，追求最优性能时需传入。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>max_seqlen_kv</td>
    <td>可选属性</td>
    <td>指定<em>K</em>、<em>V</em>序列的长度上限，取值范围为[-1, INT32_MAX]，默认值为-1，追求最优性能时需传入。</td>
    <td>INT32</td>
    <td>-</td>
  </tr>
  <tr>
    <td>layout_q</td>
    <td>可选属性</td>
    <td>输入<em>Q</em>的布局，支持BSND、BNSD、TND，默认值为BSND。</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>layout_kv</td>
    <td>可选属性</td>
    <td>输入<em>K</em>、<em>V</em>的布局，支持PA_BBND、PA_BNBD、PA_NZ，默认值为PA_BBND。</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>layout_attn_out</td>
    <td>可选属性</td>
    <td>注意力输出的布局，支持BSND、BNSD、TND，默认值为BSND，须与layout_q一致。</td>
    <td>STRING</td>
    <td>-</td>
  </tr>
  <tr>
    <td>return_softmax_lse</td>
    <td>可选属性</td>
    <td>是否需要获取softmax的LSE结果，默认值为False。</td>
    <td>BOOL</td>
    <td>-</td>
  </tr>
  <tr>
    <td>attn_out</td>
    <td>输出</td>
    <td>mixed_quant_flash_attn的计算输出。</td>
    <td>BFLOAT16、FLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>softmax_lse</td>
    <td>可选输出</td>
    <td>softmax的LSE结果。</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
</tbody>
</table>

## 约束说明

本算子的单参数约束、存在性约束、一致性约束及特性交叉约束详见PyTorch接口文档的[约束说明](./docs/torchapi_mixed_quant_flash_attn.md#约束说明)。

## 调用说明

- <term>Ascend 960DT系列产品</term>：

  | 调用方式 | 样例代码 | 说明 |
  | ---------- | -------- | --------------------------------------------- |
  | PyTorch API | [调用示例](./docs/torchapi_mixed_quant_flash_attn.md#调用示例) | 通过[mixed_quant_flash_attn](./docs/torchapi_mixed_quant_flash_attn.md)接口调用MixedQuantFlashAttn算子。 |

## 参考资源

- [torchapi接口文档](./docs/torchapi_mixed_quant_flash_attn.md)
- 配套算子：[MixedQuantFlashAttnMetadata](../mixed_quant_flash_attn_metadata/README.md)（分核调度与metadata编码）
- 负载均衡公共组件：[section_stream_k](../common/op_kernel/load_balance/section_stream_k/)
