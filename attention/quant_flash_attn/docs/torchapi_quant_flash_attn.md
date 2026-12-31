# quant_flash_attn

## 产品支持情况

<!-- npu="960" id25 -->

- <term>Ascend 960DT系列产品</term>：支持

<!-- end id25 -->

<!-- npu="950" id1 -->

- <term>Ascend 950PR&950DT系列产品</term>：支持

<!-- end id1 -->

<!-- npu="A3" id2 -->

- <term>Atlas A3系列产品</term>：支持

<!-- end id2 -->

<!-- npu="910b" id3 -->

- <term>Atlas A2系列产品</term>：支持

<!-- end id3 -->

<!-- npu="310b" id4 -->

- <term>Atlas 200I/500 A2推理产品</term>：不支持

<!-- end id4 -->

<!-- npu="310p" id5 -->

- <term>Atlas推理系列产品</term>：不支持

<!-- end id5 -->

<!-- npu="910" id6 -->

- <term>Atlas训练系列产品</term>：不支持

<!-- end id6 -->

## 功能说明

- **接口功能**：

  `quant_flash_attn`是基于`torch_npu`的`cann_ops_transformer`扩展接口，用于调用`QuantFlashAttn`算子完成量化场景下的全量化注意力计算，训练推理归一化。

  <!-- npu="960" id26 -->
  <term>Ascend 960DT系列产品</term>：

  - MXFP8场景：Q/K/V均采用MXFP8量化（`quant_mode=1`）。在Paged Attention的decode/prefill场景下，可将最后不足64个token的V保留为BFLOAT16高精尾块，通过`v_tail`、`block_table_tail`和`seqused_v_tail`三个参数传入。
  - HiF4场景：Q/K/V均采用HiF4量化，P采用FP8_E4M3量化（`quant_mode=10`），支持prefill和decode场景，通过`layout_q_descale`区分：`layout_q_descale`为`BNSD`时是prefill场景，为`N2TGD`时是decode场景。

  <!-- end id26 -->

  <!-- npu="950" id7 -->
  <term>Ascend 950PR&950DT系列产品</term>当前支持三类量化场景：

  - HIF8场景：Q/K/V 均采用 HIFLOAT8 per-tensor 量化，支持 dropout（计算公式与 dropmask 生成语义见下文“计算公式”）。
  - MXFP8场景：Q、K、V均采用MXFP8量化（`quant_mode=1`）。prefill和decode均支持滑动窗口注意力（`mask_mode=4`）。在Paged Attention场景下，V末尾不足64个token的部分可保留为BFLOAT16高精尾块，通过`v_tail`、`block_table_tail`和`seqused_v_tail`传入。
  - FP8场景：Q/K 采用 FP8_E4M3 per-token-head 量化，V 采用 FP8_E4M3 per-head 量化。

  <!-- end id7 -->

  <!-- npu="A3,910b" id8 -->
  <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>支持 INT8 全量化 MHA/GQA，输入 Q/K/V 为 INT8，输出为 BFLOAT16，KV 支持 BNSD、BSND、TND 和分页布局。
  <!-- end id8 -->

  `quant_flash_attn_metadata`是`quant_flash_attn`的元数据生成接口，用于在主算子执行前生成metadata。metadata记录AI Core/AIV Core的任务切分数据，使用metadata时的典型调用流程如下：

  1. 准备`q`、`k`、`v`等输入。
  2. 调用`quant_flash_attn_metadata`生成`metadata`。
  3. 调用`quant_flash_attn`，将上一步得到的`metadata`传入主算子。

- **计算公式**：

  self-attention（自注意力）利用输入样本自身的关系构建了一种注意力模型。其原理是假设有一个长度为$n$的输入样本序列$x$，$x$的每个元素都是一个$d$维向量，可以将每个$d$维向量看作一个token embedding，将这样一条序列经过3个权重矩阵变换得到3个维度为$n \times d$的矩阵。

  self-attention的计算公式一般定义如下，其中$Q、K、V$为输入样本的重要属性元素，是输入样本经过空间变换得到的矩阵，且可以统一到一个特征空间中。$Q$、$K$、$V$以低精度格式输入，并携带对应的反量化scale。公式及算子名称中的"Attention"为"self-attention"的简写。

  $$
  Attention(Q,K,V)=Score(Q,\ K) V
  $$

  本算子中Score函数采用Softmax函数，self-attention计算公式为：

  $$
  Attention(Q,K,V)=Softmax(\frac{QK^T}{\sqrt{d}})V
  $$

  其中$Q$和$K^T$的乘积代表输入$x$的注意力，为避免该值变得过大，通常除以$\sqrt{d}$进行缩放，并对每行进行softmax归一化，与$V$相乘后得到一个$n \times d$的矩阵。

  开启**return_softmax_lse**之后，返回值softmax_lse计算逻辑如下所示：

  $$
  S = \frac{QK^T}{\sqrt{d}}
  $$

  $$
  softmax\_max = max(S)
  $$

  $$
  softmax\_lse = log{\sum e^{S-softmax\_max}} + softmax\_max
  $$

  <!-- npu="950" id41 -->
  <term>Ascend 950PR&950DT系列产品</term>：仅HIF8（`quant_mode=0`）的非分页KV前向计算支持Dropout。当`dropout_p > 0`时，对Softmax概率矩阵$P$中逻辑坐标为$(b, h, s_1, s_2)$的元素应用Inverted Dropout。

  $$
  P'_{ij} = \frac{M_{ij}}{1-dropout\_p} \cdot P_{ij},\quad M_{ij}\in\{0,1\}
  $$

  $$
  Attention(Q,K,V)_i = \sum_j P'_{ij}V_j
  $$

  其中 $M_{ij}$ 为保留掩码，$keep\_prob = 1 - dropout\_p$。dropout 不改变 Softmax 分母与 `softmax_lse`，二者仍按未 dropout 的 $P$ 计算；仅送入 $PV$ 的分子乘以 $M_{ij}/keep\_prob$。

  **dropmask 生成语义**：

  - 随机数由 Philox4x32-7 生成，key 取 `seed` 的低 32 位与高 32 位；`seed`、`offset` 未传入时均按 0 处理。
  - `offset` 按 16 字节（一个 counter）向上对齐，即 $aligned\_counter = \lceil offset / 16 \rceil$。
  - 记 $N_q$ 为 query 总头数（GQA 展开后），$Q_b$、$K_b$ 为 batch $b$ 的实际 Q/KV 序列长度，$S_b = \lceil K_b / 16 \rceil$。逻辑坐标 $(b, h, s_1, s_2)$ 的随机数 counter 坐标为：

    $$
    counter(b,h,s_1,s_2) = aligned\_counter + N_q\sum_{i<b}(Q_i \cdot \lceil K_i/16 \rceil) + h \cdot Q_b \cdot S_b + s_1 \cdot S_b + \lfloor s_2/16 \rfloor
    $$

    即与 tile 切分和核调度无关，同一逻辑坐标始终映射到同一 counter。

  - 每个 counter 经 Philox4x32-7 生成 4 个 uint32，按小端字节序拆为 16 个随机字节 $r_j \in [0,255]$，第 $j$ 个字节对应 $s_2 \bmod 16 = j$ 的位置。
  - 保留判定：$M_{ij}=1$ 当且仅当 $r_j \le \lfloor 255 \cdot (1-dropout\_p) \rfloor$，否则 $M_{ij}=0$（丢弃）。

  <!-- end id41 -->

  <!-- npu="960" id51 -->
  <term>Ascend 960DT系列产品</term>：暂不支持Dropout功能，请保持`dropout_p`为默认值0.0，且不传入`seed`、`offset`（None）。
  <!-- end id51 -->

> [!NOTE]
>
> Q、K、V数据排布格式支持从多种维度解读，其中B（Batch）表示输入样本批量大小batch_size、S（Seq-Length）表示输入样本序列长度、H（Hidden-Size）表示隐藏层的大小、N（Head-Num）表示多头数、D（Head-Dim）表示隐藏层最小的单元尺寸headdim，且满足D=H/N，Q_T表示所有query Batch输入样本序列长度的累加和，KV_T表示所有K、V Batch输入样本序列长度的累加和。Q_S表示输入q tensor的序列长度，Q_N表示输入q tensor的头数，KV_S表示输入k/v tensor的序列长度，KV_N表示输入k/v tensor的头数。

## 函数原型

<!-- npu="960,950,A3,910b" id9 -->
调用quant_flash_attn接口之前，请先调用前置接口quant_flash_attn_metadata，完成quant_flash_attn负载均衡的计算。

```python

cann_ops_transformer.ops.quant_flash_attn_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    quant_mode,
    *,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    batch_size=None,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    head_dim_v=None,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    layout_q="BSND",
    layout_q_descale="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    is_grad_enabled=False
) -> Tensor
```

<!-- end id9 -->

```python
cann_ops_transformer.ops.quant_flash_attn(
    q,
    k,
    v,
    q_descale,
    k_descale,
    v_descale,
    quant_mode,
    *,
    block_table=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    p_scale=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    v_tail=None,
    block_table_tail=None,
    seqused_v_tail=None,
    softmax_scale=1.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_q_descale="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    return_softmax_lse=False,
    dropout_p=0.0,
    seed=None,
    offset=None
) -> (Tensor, Tensor)
```

## 枚举说明

`quant_mode` 与 `mask_mode` 在 Python 接口中支持传入 `IntEnum` 枚举或对应 int 值，枚举定义于 `cann_ops_transformer.ops.quant_flash_attn`：

### quant_mode 枚举

| 枚举名 | 值 | 含义 |
| :--- | :---: | :--- |
| `A8C8_QKV_HIF8_PER_TENSOR_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32` |  0  | HIF8场景  |
| `A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32`           |  1  | MxFP8场景 |
| `A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32` |  6  | FP8场景  |
| `A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16`                       |  10  | HiF4场景  |
| `A8C8_QK_INT8_PER_TOKEN_HEAD_V_INT8_PER_HEAD_P_INT8_PER_TENSOR_SOFTMAX_FP16` | 12 | INT8场景 |

### mask_mode 枚举

| 枚举名              |  值  | 含义                |
| :--------------- | :-: | :---------------- |
| `NO_MASK`        |  0  | 全计算模式（默认值）        |
| `CAUSAL`         |  3  | Causal 模式         |
| `SLIDING_WINDOW` |  4  | 右下对齐的滑动窗口 |

<!-- npu="950" id42 -->
- <term>Ascend 950PR&950DT系列产品</term>：仅MXFP8（`quant_mode=1`）前向计算支持`mask_mode=4`，适用于prefill和decode。窗口范围的计算方法见[Mask参数组](#mask参数组)。
<!-- end id42 -->

<!-- npu="960" id43 -->
- <term>Ascend 960DT系列产品</term>：不支持`mask_mode=4`。
<!-- end id43 -->

<!-- npu="A3,910b" id44 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：仅支持`mask_mode=0`和`mask_mode=3`，两种模式均不传入`attn_mask`。
<!-- end id44 -->

## 基准信息说明

资料约束中，常见字段释义如下：

|   命名  |                                                                             含义                                                                             |
| :---: | :--------------------------------------------------------------------------------------------------------------------------------------------------------: |
|   B   |                                                                      Batch，表示输入样本批量大小                                                                      |
|  Q_N |                                                                 输入q tensor的头数，对应q shape中的N                                                                 |
| KV_N |                                                               输入k/v tensor的头数，对应k/v shape中的N                                                               |
|  Q_S |                                                                输入q tensor的序列长度，对应q shape中的S                                                                |
| KV_S |                                                              输入k/v tensor的序列长度，对应k/v shape中的S                                                              |
|  Q_T |                                                                  输入q tensor所有Batch序列长度的累加和                                                                 |
| KV_T |                                                                 输入k/v tensor所有Batch序列长度的累加和                                                                |
|   D   |                                                        输入q/k tensor最小的单元尺寸headdim                                                        |
|   D_v   | 输入`v`和输出`attn_out`的头维度，默认与`D`相同 |
|   Bs  |                                                               Paged Attention场景下的KV cache的块大小                                                              |
|   Bn  | Paged Attention场景下KV cache的块数。在k/v的shape中Bn为KV cache物理存储的总块数，Bn = Σ ⌈各Batch KV序列长度 / Bs⌉；在block_table的shape中Bn为单个batch的最大块数，Bn = max ⌈各Batch KV序列长度 / Bs⌉ |

## 参数说明

下表列出各产品支持范围的并集，取值须满足对应产品和量化模式的约束。

<!-- npu="960,950" id27 -->
MXFP8（`quant_mode=1`）支持的头维度组合`(D, D_v)`（对应`head_dim`和`head_dim_v`）及`sinks`、`mask_mode`的取值见[MXFP8规格差异](#mxfp8规格差异)。
<!-- end id27 -->

### quant_flash_attn_metadata

| 参数名                | 参数类型          | 可选/必选 | 描述                                                                                | 数据类型   | 数据格式 | 维度     | 非连续Tensor |
| :----------------- | :------------ | :---- | :-------------------------------------------------------------------------------- | :----- | :--- | :----- | :-------- |
| num_heads_q      | int           | 必选    | Query head数                                                                       | INT32  | -    | -      | -         |
| num_heads_kv     | int           | 必选    | Key/Value head数                                                                   | INT32  | -    | -      | -         |
| head_dim          | int           | 必选    | 每个注意力头的维度                                                                         | INT32  | -    | -      | -         |
| quant_mode        | int/QuantMode | 必选    | 量化模式，支持传入枚举或对应 int 值，枚举定义见「quant_mode 枚举」                                        | INT32  | -    | -      | -         |
| cu_seqlens_q     | Tensor        | 可选    | Q的累积序列长度，用于处理变长序列，第一个元素必须为0                                                       | INT32  | ND   | (B+1,) | ×         |
| cu_seqlens_kv    | Tensor        | 可选    | KV的累积序列长度，用于处理变长序列，第一个元素必须为0                                                      | INT32  | ND   | (B+1,) | ×         |
| seqused_q         | Tensor        | 可选    | 指定q中每Batch实际使用的序列长度，截断冗余运算                                                          | INT32  | ND   | (B,)   | ×         |
| seqused_kv        | Tensor        | 可选    | 指定kv中每Batch实际使用的序列长度，截断冗余运算                                                         | INT32  | ND   | (B,)   | ×         |
| batch_size        | int           | 可选    | Batch大小。若未传入，则从cu_seqlens_q或seqused_q推导。默认值为None                               | INT32  | -    | -      | -         |
| max_seqlen_q     | int           | 可选    | 指定查询q序列的长度上限                                                                      | INT32  | -    | -      | -         |
| max_seqlen_kv    | int           | 可选    | 指定键k和值v序列的长度上限                                                                    | INT32  | -    | -      | -         |
| head_dim_v       | int           | 可选    | V的头维度`D_v`。默认值为`None`，表示与`head_dim`相同 | INT32  | -    | -      | -         |
| mask_mode         | int/MaskMode  | 可选    | 掩码模式。可传入`MaskMode`枚举或对应的整数值`0`（默认）、`3`或`4`。取值限制见[mask_mode枚举](#mask_mode-枚举)。 | INT32  | -    | -      | -         |
| win_left          | int           | 可选    | 左侧窗口距离，单位为token。默认值`-1`表示该侧无界。 | INT32  | -    | -      | -         |
| win_right         | int           | 可选    | 右侧窗口距离，单位为token。默认值`-1`表示该侧无界。 | INT32  | -    | -      | -         |
| layout_q          | string        | 可选    | 定义输入q张量的布局格式                                                                      | string | -    | -      | -         |
| layout_q_descale | string        | 可选    | 定义输入q_descale张量的布局格式                                                             | string | -    | -      | -         |
| layout_kv         | string        | 可选    | 定义输入k和v张量的布局格式                                                                    | string | -    | -      | -         |
| layout_out        | string        | 可选    | 定义输出张量的布局格式                                                                       | string | -    | -      | -         |
| is_grad_enabled  | bool          | 可选    | 是否启用反向梯度场景的metadata生成。默认值为False。仅HIF8场景（`quant_mode=0`）支持设置为`True`，此时metadata用于配套的反向算子quant_flash_attn_grad；其他量化模式仅支持`False` | BOOL   | -    | -      | -         |

### quant_flash_attn

| 参数名                  | 参数类型          | 可选/必选 | 描述                                                   | 数据类型                    | 数据格式 | 维度                                                                                                                 | 非连续Tensor |
| :------------------- | :------------ | :---- | :--------------------------------------------------- | :---------------------- | :--- | :----------------------------------------------------------------------------------------------------------------- | :-------- |
| q                    | Tensor        | 必选    | 公式中的Q                                                | int8/float8_e4m3fn/hifloat8/hifloat4 | ND   | <ul><li>(Q_T, Q_N, D)</li><li>(B, Q_N, Q_S, D)</li><li>(B, Q_S, Q_N, D)</li><li>(Q_N, Q_T, D)</li></ul> | ×         |
| k                    | Tensor        | 必选    | 公式中的K                                                | int8/float8_e4m3fn/hifloat8/hifloat4 | ND   | <ul><li>(KV_T, KV_N, D)</li><li>(B, KV_N, KV_S, D)</li><li>(B, KV_S, KV_N, D)</li><li>(Bn, KV_N, Bs, D)</li><li>(Bn, KV_N, D/32, Bs, 32)</li><li>(Bn, Bs, KV_N, D)</li><li>(Bn, KV_N, D/64, Bs, 64)</li></ul> | √         |
| v                    | Tensor        | 必选    | 公式中的V                                                | int8/float8_e4m3fn/hifloat8/hifloat4 | ND   | <ul><li>(KV_T, KV_N, D_v)</li><li>(B, KV_N, KV_S, D_v)</li><li>(B, KV_S, KV_N, D_v)</li><li>(Bn, KV_N, Bs, D_v)</li><li>(Bn, KV_N, D_v/32, Bs, 32)</li><li>(Bn, Bs, KV_N, D_v)</li><li>(Bn, KV_N, D_v/64, Bs, 64)</li></ul> | √         |
| q_descale           | Tensor        | 必选    | q的反量化scale                                           | float8_e8m0/float32/hifloat4_scale    | ND   | <ul><li>(Q_T, Q_N, ⌈D/64⌉, 2)</li><li>(KV_N, Q_T, G, ⌈D/64⌉, 2)</li><li>(B, Q_N, Q_S, ⌈D/64⌉, 2)</li><li>(B, Q_S, Q_N, ⌈D/64⌉, 2)</li><li>(B, KV_N, Q_S, G, ⌈D/64⌉, 2)</li><li>(Q_N, Q_T)</li><li>(1,)</li><li>(Q_T, Q_N)</li><li>(B, Q_N, Q_S)</li><li>(B, Q_S, Q_N)</li><li>(B, Q_N, Q_S, ⌈D/64⌉)</li><li>(KV_N, Q_T, G, ⌈D/64⌉)</li></ul> | ×         |
| k_descale           | Tensor        | 必选    | k的反量化scale                                           | float8_e8m0/float32/hifloat4_scale    | ND   | <ul><li>(KV_T, KV_N, ⌈D/64⌉, 2)</li><li>(B, KV_N, KV_S, ⌈D/64⌉, 2)</li><li>(B, KV_S, KV_N, ⌈D/64⌉, 2)</li><li>(Bn, KV_N, Bs, ⌈D/64⌉, 2)</li><li>(Bn, KV_N, Bs/16, ⌈D/64⌉, 16, 2)</li><li>(Bn, KV_N, Bs)</li><li>(1,)</li><li>(KV_T, KV_N)</li><li>(B, KV_N, KV_S)</li><li>(B, KV_S, KV_N)</li><li>(Bn, Bs, KV_N, ⌈D/64⌉, 2)</li><li>(B, KV_N, KV_S, ⌈D/64⌉)</li><li>(Bn, KV_N, Bs, ⌈D/64⌉)</li><li>(Bn, Bs, KV_N, ⌈D/64⌉)</li><li>(Bn, KV_N, Bs/16, ⌈D/64⌉, 16)</li></ul> | √         |
| v_descale           | Tensor        | 必选    | v的反量化scale                                           | float8_e8m0/float32/hifloat4_scale    | ND   | <ul><li>(KV_T/64, KV_N, D_v, 2)</li><li>(B, KV_N, KV_S/64, D_v, 2)</li><li>(B, KV_S/64, KV_N, D_v, 2)</li><li>(Bn, KV_N, Bs/64, D_v, 2)</li><li>(Bn, KV_N, D_v/16, Bs/64, 16, 2)</li><li>(KV_N,)</li><li>(1,)</li><li>(Bn, Bs/64, KV_N, D_v, 2)</li><li>(B, KV_N, D_v, ⌈KV_S/64⌉)</li><li>(Bn, KV_N, D_v/16, Bs/64, 16)</li><li>(Bn, KV_N, Bs/64, D_v)</li><li>(Bn, Bs/64, KV_N, D_v)</li></ul> | √         |
| quant_mode          | int/QuantMode | 必选    | 量化模式，支持传入枚举或对应 int 值，枚举定义见「quant_mode 枚举」           | int32                   | -    | -                                                                                                                  | -         |
| block_table         | Tensor        | 可选    | 用于分块注意力计算中的块索引映射                                     | int32                   | ND   | (B, Bn)                                                                                                            | ×         |
| cu_seqlens_q       | Tensor        | 可选    | Q的累积序列长度，用于处理变长序列，第一个元素必须为0                          | int32                   | ND   | (B+1,)                                                                                                             | ×         |
| cu_seqlens_kv      | Tensor        | 可选    | KV的累积序列长度，用于处理变长序列，第一个元素必须为0                         | int32                   | ND   | (B+1,)                                                                                                             | ×         |
| seqused_q           | Tensor        | 可选    | 指定每Batch中实际使用的序列长度，截断冗余运算                            | int32                   | ND   | (B,)                                                                                                               | ×         |
| seqused_kv          | Tensor        | 可选    | 指定每Batch中实际使用的序列长度，截断冗余运算                            | int32                   | ND   | (B,)                                                                                                               | ×         |
| p_scale             | Tensor        | 可选    | P的量化参数                                               | float32                 | ND   | (1,)                                                                                                               | ×         |
| sinks                | Tensor        | 可选    | Attention Sink的可学习输入张量。省略或传入`None`表示不启用Attention Sink。各产品的支持情况见[约束说明](#约束说明) | float32                 | ND   | (Q_N,)                                                                                                            | ×         |
| attn_mask           | Tensor        | 可选    | 模式0或INT8量化场景不传。其他量化场景使用所支持的模式3或4时，必须传入INT8模板。 | int8                    | ND   | (2048, 2048)                                                                                                       | ×         |
| metadata             | Tensor        | 可选    | `quant_flash_attn_metadata`生成的任务切分数据，传入后可优化调度        | int32                   | ND   | (2, max_schedule_size)                                                                                             | ×         |
| v_tail               | Tensor        | 可选    | BFLOAT16高精V尾块；默认None，启用时与另外两个尾块参数一起传入                    | bfloat16                | ND   | 见「V高精尾块参数组」                                                                                                        | 见下文       |
| block_table_tail     | Tensor        | 可选    | 高精尾块独立块表，索引v_tail的第0维；默认None                         | int32                   | ND   | (B, Bt)                                                                                                            | ×         |
| seqused_v_tail       | Tensor        | 可选    | 每个batch的有效V尾块长度；默认None                               | int32                   | ND   | (B,)                                                                                                               | ×         |
| softmax_scale       | float         | 可选    | 可显式设置缩放因子，覆盖默认计算                                     | float32                 | -    | -                                                                                                                  | -         |
| mask_mode           | int/MaskMode  | 可选    | 掩码模式。可传入`MaskMode`枚举或对应的整数值`0`（默认）、`3`或`4`。取值限制见[mask_mode枚举](#mask_mode-枚举)。 | int32                   | -    | -                                                                                                                  | -         |
| win_left            | int           | 可选    | 左侧窗口距离，单位为token。默认值`-1`表示该侧无界。 | int32                   | -    | -                                                                                                                  | -         |
| win_right           | int           | 可选    | 右侧窗口距离，单位为token。默认值`-1`表示该侧无界。 | int32                   | -    | -                                                                                                                  | -         |
| max_seqlen_q       | int           | 可选    | 指定查询q序列的长度上限，传入时必须大于等于0，-1表示未传入                  | int32                   | -    | -                                                                                                                  | -         |
| max_seqlen_kv      | int           | 可选    | 指定键k和值v序列的长度上限，传入时必须大于等于0，-1表示未传入                  | int32                   | -    | -                                                                                                                  | -         |
| layout_q            | string        | 可选    | 定义输入q张量的布局格式                                         | string                  | -    | -                                                                                                                  | -         |
| layout_q_descale   | string        | 可选    | 定义输入q_descale张量的布局格式                                | string                  | -    | -                                                                                                                  | -         |
| layout_kv           | string        | 可选    | 定义输入k和v张量的布局格式                                       | string                  | -    | -                                                                                                                  | -         |
| layout_out          | string        | 可选    | 定义输出张量的布局格式                                          | string                  | -    | -                                                                                                                  | -         |
| return_softmax_lse | bool          | 可选    | 是否需要获取softmax的LSE结果                                  | BOOL                    | -    | -                                                                                                                  | -         |
| dropout_p          | float         | 可选    | Dropout概率，取值范围为`[0.0, 1.0)`。默认值`0.0`表示不启用Dropout。仅Ascend 950PR&950DT系列产品的HIF8非分页KV前向场景支持开启，其他场景不支持开启。 | float32                 | -    | -                                                                                                                  | -         |
| seed                | Tensor        | 可选    | dropout随机种子。仅dropout_p>0时传入，dtype须为uint64，shape为(1,) | uint64                  | ND   | (1,)                                                                                                               | ×         |
| offset              | Tensor        | 可选    | dropout随机偏移。仅dropout_p>0时传入，dtype须为uint64，shape为(1,) | uint64                  | ND   | (1,)                                                                                                               | ×         |

## 返回值说明

### quant_flash_attn_metadata

| 参数名      | 参数类型   | 可选/必选 | 描述                        | 数据类型  | 数据格式 | 维度                       | 非连续Tensor |
| :------- | :----- | :---- | :------------------------ | :---- | :--- | :----------------------- | :-------- |
| metadata | Tensor | 必选    | quant_flash_attn的任务切分数据 | INT32 | ND   | (2, max_schedule_size) | ×         |

### quant_flash_attn

| 参数名          | 参数类型   | 可选/必选 | 描述                                                                                                           | 数据类型     | 数据格式 | 维度              | 非连续Tensor |
| :----------- | :----- | :---- | :----------------------------------------------------------------------------------------------------------- | :------- | :--- | :-------------- | :-------- |
| attn_out    | Tensor | 必选    | quant_flash_attn的计算输出                                                                                     | BFLOAT16 | ND   | <ul><li>(Q_T, Q_N, D_v)（TND）</li><li>(B, Q_S, Q_N, D_v)（BSND）</li><li>(B, Q_N, Q_S, D_v)（BNSD）</li></ul> | ×         |
| softmax_lse | Tensor | 可选    | softmax的LSE结果。`return_softmax_lse`为True时，输出shape随layout_q变化的Tensor；`return_softmax_lse`为False时，则输出空Tensor | FLOAT32  | ND   | <ul><li>(Q_N, Q_T)（TND/NTD）</li><li>(B, Q_N, Q_S)（BSND）</li><li>(B, Q_N, Q_S)（BNSD）</li></ul> | ×         |

## 约束说明

<!-- npu="960" id36 -->
- <term>Ascend 960DT系列产品</term>：适用以下通用约束。
<!-- end id36 -->

<!-- npu="950" id37 -->
- <term>Ascend 950PR&950DT系列产品</term>：适用以下通用约束。
<!-- end id37 -->

<!-- npu="960,950" id17 -->

- 在Tiling阶段，`quant_flash_attn`不逐项校验`cu_seqlens_q`、`cu_seqlens_kv`、`seqused_q`、`seqused_kv`、`block_table`、`block_table_tail`、`seqused_v_tail`和`attn_mask`的元素值。调用方须保证这些值合法。若元素值无效，算子行为未定义，可能导致计算结果错误或程序因访问无效内存而崩溃。
- 调用方须保证`quant_flash_attn_metadata`和`quant_flash_attn`的公共参数取值一致。算子不会自动校验两次调用的参数是否一致。若公共参数取值不一致，算子行为未定义，可能导致计算结果错误或程序因访问无效内存而崩溃。

> [!NOTE]
>
> 仅在Paged Attention场景下，`k`、`v`、`k_descale`和`v_descale`支持非连续张量。这四个张量各维的`stride`均不能为0。允许非连续的轴见<a href="#Paged Attention参数组">Paged Attention参数组</a>。

<!-- end id17 -->

<!-- npu="950" id31 -->
- <term>Ascend 950PR&950DT系列产品</term>：Paged Attention场景下，`quant_mode=6`时，`v_descale`必须连续。
<!-- end id31 -->

<!-- npu="960" id38 -->
- <term>Ascend 960DT系列产品</term>：HiF4（`quant_mode=10`）decode场景下，`k`、`v`、`k_descale`和`v_descale`必须连续。
<!-- end id38 -->

<!-- npu="960,950" id28 -->
### MXFP8规格差异

以下差异适用于MXFP8（`quant_mode=1`）的prefill和decode场景（含V高精尾块）；`D`和`D_v`分别对应`quant_flash_attn_metadata`的`head_dim`和`head_dim_v`。
<!-- end id28 -->

<!-- npu="960" id29 -->
- <term>Ascend 960DT系列产品</term>：仅支持`D=D_v`，取值为64、72、128或256，不支持`D=192`、`D_v=128`的组合。`head_dim_v`须为`None`或与`head_dim`相同。不支持Attention Sink，调用`quant_flash_attn`时须省略`sinks`或传入`None`。不支持`mask_mode=4`。
<!-- end id29 -->

<!-- npu="950" id30 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持`D=D_v`且取值为64、72、128、256或512，也支持`D=192`、`D_v=128`的非对称组合。`sinks`为可选参数。支持`mask_mode=4`。
<!-- end id30 -->

### 版本配套要求

底层沿用`aclnnQuantFlashAttnGetWorkspaceSize`和`aclnnQuantFlashAttn`接口名称。其中工作空间查询接口在`metadata`后新增`v_tail`、`block_table_tail`、`seqused_v_tail`三个尾块参数，在`seqused_v_tail`后、`quant_mode`前新增`seed`、`offset`两个dropout随机数参数，并在`return_softmax_lse`后、`attn_out`前新增`dropout_p`参数。该签名与引入高精尾块及dropout前的接口均不具备二进制兼容性，变更前后对比如下：

```cpp
// 变更前
aclnnQuantFlashAttnGetWorkspaceSize(..., attn_mask, metadata, quant_mode, ..., return_softmax_lse, attn_out, softmax_lse, workspaceSize, executor);
// 变更后（metadata后依次新增v_tail、block_table_tail、seqused_v_tail；seqused_v_tail后新增seed、offset；return_softmax_lse后新增dropout_p）
aclnnQuantFlashAttnGetWorkspaceSize(..., attn_mask, metadata, v_tail, block_table_tail, seqused_v_tail, seed, offset, quant_mode, ..., return_softmax_lse, dropout_p, attn_out, softmax_lse, workspaceSize, executor);
```

升级时须配套编译、安装custom包和`cann_ops_transformer` Torch扩展，并在新Python进程中加载。确认`ASCEND_CUSTOM_OPP_PATH`、`LD_LIBRARY_PATH`和扩展构建缓存对应的实际加载产物均为目标版本。

> [!NOTE]
>
> 仅更新custom包或Torch扩展会造成底层调用参数错位，可能导致段错误。三个尾块参数以及`seed`、`offset`、`dropout_p`均传`None`或`0`仍会占用参数位置，不能替代版本配套更新。

<!-- npu="960,950,A3,910b" id21 -->
### 特性参数组

|        特性参数组       |        参数字段名称        |       字段分组       |  字段类型  |
| :----------------: | :------------------: | :--------------: | :----: |
|        公共参数组       |           q          |       INPUT      | Tensor |
|       <br />       |           k          |       INPUT      | Tensor |
|       <br />       |           v          |       INPUT      | Tensor |
|       <br />       |       metadata       |  INPUT(OPTIONAL) | Tensor |
|       <br />       |    softmax_scale    |  ATTR(OPTIONAL)  | double |
|       <br />       |       layout_q      |  ATTR(OPTIONAL)  | string |
|       <br />       |  layout_q_descale  |  ATTR(OPTIONAL)  | string |
|       <br />       |      layout_kv      |  ATTR(OPTIONAL)  | string |
|       <br />       |      layout_out     |  ATTR(OPTIONAL)  | string |
|       <br />       |       attn_out      |      OUTPUT      | Tensor |
|       全量化参数组       |      quant_mode     |       ATTR       |   int  |
|       <br />       |      q_descale      |       INPUT      | Tensor |
|       <br />       |      k_descale      |       INPUT      | Tensor |
|       <br />       |      v_descale      |       INPUT      | Tensor |
|       <br />       |       p_scale       |  INPUT(OPTIONAL) | Tensor |
|       Mask参数组      |      mask_mode      |  ATTR(OPTIONAL)  |   int  |
|       <br />       |       win_left      |  ATTR(OPTIONAL)  |   int  |
|       <br />       |      win_right      |  ATTR(OPTIONAL)  |   int  |
|       <br />       |      attn_mask      |  INPUT(OPTIONAL) | Tensor |
|     SeqLengths参数组     |    cu_seqlens_q    |  INPUT(OPTIONAL) | Tensor |
|       <br />       |    cu_seqlens_kv   |  INPUT(OPTIONAL) | Tensor |
|       <br />       |      seqused_q      |  INPUT(OPTIONAL) | Tensor |
|       <br />       |      seqused_kv     |  INPUT(OPTIONAL) | Tensor |
|       <br />       |    max_seqlen_q    |  ATTR(OPTIONAL)  |   int  |
|       <br />       |    max_seqlen_kv   |  ATTR(OPTIONAL)  |   int  |
| Paged Attention参数组 |     block_table     |  INPUT(OPTIONAL) | Tensor |
|    V高精尾块参数组    |       v_tail        |  INPUT(OPTIONAL) | Tensor |
|       <br />       |   block_table_tail   |  INPUT(OPTIONAL) | Tensor |
|       <br />       |   seqused_v_tail    |  INPUT(OPTIONAL) | Tensor |
|      Sinks参数组      |         sinks        |  INPUT(OPTIONAL) | Tensor |
|      Dropout参数组      |      dropout_p      |  ATTR(OPTIONAL)  | double |
|       <br />       |         seed         |  INPUT(OPTIONAL) | Tensor |
|       <br />       |        offset        |  INPUT(OPTIONAL) | Tensor |
|    SoftmaxLSE参数组   | return_softmax_lse |  ATTR(OPTIONAL)  |  bool  |
|       <br />       |     softmax_lse     | OUTPUT(OPTIONAL) | Tensor |

<!-- end id21 -->

### 参数组约束

<!-- npu="960" id34 -->
- <term>Ascend 960DT系列产品</term>：使用MXFP8（`quant_mode=1`）或HiF4（`quant_mode=10`）时，以下各表中仅通用约束和标注为MXFP8/HiF4的条目适用。
<!-- end id34 -->

<!-- npu="950" id35 -->
- <term>Ascend 950PR&950DT系列产品</term>：请遵循通用约束和所用量化模式对应的约束。
<!-- end id35 -->

<!-- npu="960,950" id50 -->
各产品支持的量化模式见[功能说明](#功能说明)。MXFP8场景下的头维度组合和`sinks`的取值见[MXFP8规格差异](#mxfp8规格差异)。

<!-- end id50 -->

<!-- npu="960,950" id23 -->
#### 公共参数组

- 仅HIF8场景（`quant_mode=0`）支持设置`is_grad_enabled=True`，此时`metadata`用于配套的反向算子`quant_flash_attn_grad`；其他量化模式均不支持设置为`True`，仅支持`False`（默认值）。

- MXFP8场景下，须在目标设备上调用`quant_flash_attn_metadata`生成`metadata`，且`is_grad_enabled`仅支持`False`（默认值）。不同产品的分核策略可能不同，不得跨产品复用`metadata`。

- FP8场景下，`is_grad_enabled`仅支持`False`（默认值）。

- HiF4场景下，`is_grad_enabled`仅支持`False`（默认值）。

- 入参为空的场景处理：
  - 空Tensor指必选输入和输出的shape size为0，即有任意轴为0。
  - 触发空Tensor的用例将全部拦截报错。

- q、k、v、attn_out校验：

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 232px">
<col style="width: 232px">
<col style="width: 293px">
<col style="width: 185px">
</colgroup>
<thead>
<tr>
    <th>参数</th>
    <th>单参数校验</th>
    <th>存在性校验</th>
    <th>一致性校验</th>
    <th>特性交叉校验</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>q</td>
        <td>
            <ul>
                <li>tensor_type支持float8_e4m3fn/hifloat8/hifloat4</li>
                <li>shape dim支持3、4</li>
            </ul>
        </td>
        <td rowspan="4">
            必须存在
        </td>
        <td rowspan="4">
            <ul>
                <li>q、k、v的数据类型必须相同</li>
            </ul>
        </td>
        <td rowspan="4">
            <ul>
                <li>q/k/v dtype与quant_mode精确匹配：MxFP8场景为float8_e4m3fn，HIF8场景为hifloat8，FP8场景为float8_e4m3fn，HiF4场景为hifloat4</li>
                <li>q/attn_out shape dim与quant_mode精确匹配：MxFP8/HIF8场景支持3D/4D（TND为3D，BNSD/BSND为4D），FP8场景仅支持3D，HiF4场景prefill仅支持4D（BNSD）、decode仅支持3D（TND）</li>
                <li>轴校验：
                    <ul>
                        <li>65536 > B > 0</li>
                        <li>Q_S > 0；KV_S > 0</li>
                        <li>Q_T > 0、KV_T > 0</li>
                        <li>D仅支持64、72、128、192、256或512（MXFP8场景各产品支持的头维度组合见<a href="#mxfp8规格差异">MXFP8规格差异</a>）；HIF8场景仅支持D=128；FP8场景仅支持D=128；HiF4场景仅支持D=128</li>
                        <li>Q_N % KV_N == 0且Q_N / KV_N > 0</li>
                        <li>Q_N ≤ 256；KV_N ≤ 256；Q_N / KV_N ≤ 64</li>
                    </ul>
                </li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>k</td>
        <td rowspan="2">
            <ul>
                <li>tensor_type支持float8_e4m3fn/hifloat8/hifloat4</li>
                <li>shape dim支持3、4、5</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>v</td>
    </tr>
    <tr>
        <td>attn_out</td>
        <td>
            <ul>
                <li>data_type仅支持BFLOAT16</li>
                <li>shape dim支持3、4</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>layout_q</td>
        <td>
            <ul>
                <li>MxFP8场景支持TND/BNSD/BSND</li>
                <li>HIF8场景支持TND/BSND/BNSD</li>
                <li>FP8场景支持NTD</li>
                <li>HiF4场景prefill支持BNSD，decode支持TND</li>
            </ul>
        </td>
        <td rowspan="4">可选属性，不传入时使用默认值BSND</td>
        <td rowspan="4">无</td>
        <td rowspan="4">无</td>
    </tr>
    <tr>
        <td>layout_q_descale</td>
        <td>
            <ul>
                <li>MxFP8场景支持TND/N2TGD/BNSD/BSND/BN2SGD（D=512时仅支持TND/N2TGD）</li>
                <li>HIF8场景支持BSND</li>
                <li>FP8场景支持NT</li>
                <li>HiF4场景prefill支持BNSD，decode支持N2TGD</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>layout_kv</td>
        <td>
            <ul>
                <li>MxFP8场景支持TND/BNSD/BSND/PA_BBND/PA_BNBD/PA_NZ（D=72时不支持PA_NZ，D=512时不支持BNSD/BSND）</li>
                <li>HIF8场景支持TND/BSND/BNSD</li>
                <li>FP8场景支持PA_BNBD</li>
                <li>HiF4场景prefill支持BNSD（非PA），decode仅支持PA_NZ</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>layout_out</td>
        <td>
            <ul>
                <li>MxFP8场景支持TND/BNSD/BSND</li>
                <li>HIF8场景支持TND/BSND/BNSD</li>
                <li>FP8场景支持TND</li>
                <li>HiF4场景prefill支持BNSD，decode支持TND</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>metadata</td>
        <td>
            <ul>
                <li>tensor_type仅支持INT32</li>
                <li>shape由quant_flash_attn_metadata动态计算</li>
                <li>当前不支持不传入，未传入将发出拦截报警</li>
            </ul>
        </td>
        <td>可选参数</td>
        <td>无</td>
        <td>传入时需与quant_flash_attn_metadata生成的结果一致</td>
    </tr>
</tbody>
</table>

<!-- end id23 -->

<!-- npu="960,950" id47 -->
#### 全量化参数组

quant_mode参数解释：

<ul>
    <li>quant_mode=0，A8C8_QKV_HIF8_PER_TENSOR_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32（HIF8场景）</li>
    <li>quant_mode=1，A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32（MxFP8场景）</li>
    <li>quant_mode=6，A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32（FP8场景）</li>
    <li>quant_mode=10，A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16（HiF4场景）</li>
</ul>

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>参数</th>
            <th>单参数校验</th>
            <th>存在性校验</th>
            <th>一致性校验</th>
            <th>特性交叉校验</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>quant_mode</td>
            <td>
                <ul>
                    <li>data_type支持int32</li>
                    <li>支持输入范围为0、1、6、10</li>
                </ul>
            </td>
            <td>必选属性</td>
            <td>无</td>
            <td rowspan="5">
                <ul>
                    <li>Layout校验规则见<a href="#layout匹配关系表">layout匹配关系表</a></li>
                    <li>q、k、v、attn_out shape校验规则见<a href="#qkv_attn_out_shape匹配关系表">q/k/v/attn_out shape匹配关系表</a></li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>q_descale</td>
            <td>
                <ul>
                    <li>tensor_type支持float8_e8m0、float32、hifloat4_scale</li>
                    <li>shape dim：MxFP8场景支持4、5、6；FP8场景支持2；HIF8场景支持1；HiF4场景支持4</li>
                </ul>
            </td>
            <td rowspan="3">必须存在</td>
            <td rowspan="3">
                <ul>
                    <li>descale shape校验规则见<a href="#descale_shape匹配关系表">descale_shape匹配关系表</a></li>
                    <li>descale dtype校验规则见<a href="#descale_dtype匹配关系表">descale_dtype匹配关系表</a></li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>k_descale</td>
            <td>
                <ul>
                    <li>tensor_type支持float8_e8m0、float32、hifloat4_scale</li>
                    <li>shape dim：MxFP8场景支持4、5、6；FP8场景支持3；HIF8场景支持1；HiF4场景支持4、5</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>
                <ul>
                    <li>tensor_type支持float8_e8m0、float32、hifloat4_scale</li>
                    <li>shape dim：MxFP8场景支持4、5、6；FP8场景支持1；HIF8场景支持1；HiF4场景支持4、5</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>p_scale</td>
            <td>
                <ul>
                    <li>tensor_type仅支持FLOAT32</li>
                    <li>shape仅支持(1,)</li>
                    <li>须为有限正数</li>
                </ul>
            </td>
            <td>可选参数</td>
            <td>无</td>
        </tr>
    </tbody>
</table>

layout匹配关系表：<a name="layout匹配关系表"></a>

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 110px">
<col style="width: 130px">
<col style="width: 130px">
<col style="width: 180px">
<col style="width: 110px">
<col style="width: 160px">
</colgroup>
<thead>
<tr>
    <th>quant_mode</th>
    <th>layout_q</th>
    <th>layout_q_descale</th>
    <th>layout_kv</th>
    <th>layout_out</th>
    <th>layout_softmax_lse</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>quant_mode=0（HIF8）</td>
        <td>TND/BSND/BNSD</td>
        <td>BSND</td>
        <td>TND/BSND/BNSD</td>
        <td>TND/BSND/BNSD</td>
        <td>
            <ul>
                <li>(Q_N, Q_T)（layout_q=TND）</li>
                <li>(B, Q_N, Q_S)（layout_q=BSND/BNSD）</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>quant_mode=1（MxFP8）</td>
        <td>TND/BNSD/BSND</td>
        <td>
            <ul>
                <li>TND（prefill）</li>
                <li>N2TGD（decode，layout_q=TND）</li>
                <li>BNSD（prefill，layout_q=BNSD）</li>
                <li>BSND（prefill，layout_q=BSND）</li>
                <li>BN2SGD（decode，layout_q=BSND）</li>
            </ul>
        </td>
        <td>
            <ul>
                <li>TND/BNSD/BSND（非PA场景，须与layout_q一致）</li>
                <li>PA_BBND</li>
                <li>PA_BNBD</li>
                <li>PA_NZ（D=72时不支持）</li>
            </ul>
        </td>
        <td>TND/BNSD/BSND（须与layout_q一致）</td>
        <td>
            <ul>
                <li>(Q_N, Q_T)（layout_q=TND）</li>
                <li>(B, Q_N, Q_S)（layout_q=BNSD/BSND）</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>quant_mode=6（FP8）</td>
        <td>NTD</td>
        <td>NT</td>
        <td>PA_BNBD</td>
        <td>TND</td>
        <td>(Q_N, Q_T)</td>
    </tr>
    <tr>
        <td>quant_mode=10（HiF4）</td>
        <td>
            <ul>
                <li>BNSD（prefill）</li>
                <li>TND（decode）</li>
            </ul>
        </td>
        <td>
            <ul>
                <li>BNSD（prefill）</li>
                <li>N2TGD（decode，layout_q=TND）</li>
            </ul>
        </td>
        <td>
            <ul>
                <li>BNSD（prefill，非PA场景）</li>
                <li>PA_NZ（decode，强制PA场景）</li>
            </ul>
        </td>
        <td>须与layout_q一致</td>
        <td>(Q_N, Q_T)</td>
    </tr>
</tbody>
</table>

> [!NOTE]
>
> HIF8场景（`quant_mode=0`）下，layout_q、layout_kv、layout_out三者必须相同。
>
> MxFP8场景（`quant_mode=1`）下：layout_out必须与layout_q相同；layout_kv为非PA布局时必须与layout_q相同；layout_q=BNSD时，layout_q_descale仅支持BNSD（prefill场景下性能更优，decode场景推荐其他layout_q）；layout_q=BSND时，layout_q_descale为BSND（prefill场景推荐）或BN2SGD（decode场景推荐）；layout_q=TND时，layout_q_descale为TND（prefill场景推荐）或N2TGD（decode场景推荐）。
>
> MxFP8场景（`quant_mode=1`）下：出于性能优先考虑，推荐`layout_q`和`layout_out`使用`TND`。
>
> HiF4场景（`quant_mode=10`）下：与MxFP8场景一致，通过`layout_q_descale`区分prefill和decode场景，layout_out必须与layout_q相同。layout_q=BNSD时，layout_q_descale仅支持BNSD（layout_kv为BNSD，非Paged Attention场景，prefill场景），mask_mode仅支持0；layout_q=TND时，layout_q_descale为N2TGD（layout_kv为PA_NZ，decode场景），此时强制Paged Attention（block_table与seqused_kv必选），mask_mode支持0和3，layout_q_descale用于G*Q_S较小的decode场景（如自回归解码）。

q/k/v descale dtype匹配关系表：<a name="descale_dtype匹配关系表"></a>

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 120px">
        <col style="width: 147px">
        <col style="width: 293px">
    </colgroup>
    <thead>
        <tr>
            <th>quant_mode</th>
            <th>参数</th>
            <th>dtype</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td rowspan="3">0</td>
            <td>q_descale</td>
            <td>FLOAT32</td>
        </tr>
        <tr>
            <td>k_descale</td>
            <td>FLOAT32</td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>FLOAT32</td>
        </tr>
        <tr>
            <td rowspan="3">1</td>
            <td>q_descale</td>
            <td>float8_e8m0</td>
        </tr>
        <tr>
            <td>k_descale</td>
            <td>float8_e8m0</td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>float8_e8m0</td>
        </tr>
        <tr>
            <td rowspan="3">6</td>
            <td>q_descale</td>
            <td>FLOAT32</td>
        </tr>
        <tr>
            <td>k_descale</td>
            <td>FLOAT32</td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>FLOAT32</td>
        </tr>
        <tr>
            <td rowspan="3">10</td>
            <td>q_descale</td>
            <td>hifloat4_scale</td>
        </tr>
        <tr>
            <td>k_descale</td>
            <td>hifloat4_scale</td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>hifloat4_scale</td>
        </tr>
    </tbody>
</table>

q_descale shape匹配关系表：<a name="descale_shape匹配关系表"></a>

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 120px">
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 293px">
    </colgroup>
    <thead>
        <tr>
            <th>quant_mode</th>
            <th>参数</th>
            <th>layout_q_descale</th>
            <th>shape</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>0</td>
            <td>q_descale</td>
            <td>BSND</td>
            <td>(1,)<br>per-tensor 量化，1D</td>
        </tr>
        <tr>
            <td rowspan="5">1</td>
            <td rowspan="5">q_descale</td>
            <td>TND</td>
            <td>(Q_T, Q_N, ⌈D/64⌉, 2)<br>layout_q=TND时使用，用于prefill场景，推荐G*Q_S > 80时传入</td>
        </tr>
        <tr>
            <td>N2TGD</td>
            <td>(KV_N, Q_T, G, ⌈D/64⌉, 2)<br>layout_q=TND时使用，用于decode场景，推荐G*Q_S <= 80时传入</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, ⌈D/64⌉, 2)<br>layout_q=BNSD时使用，用于Prefill场景，推荐G*Q_S > 80时传入</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, Q_S, Q_N, ⌈D/64⌉, 2)<br>layout_q=BSND时使用，用于Prefill场景，推荐G*Q_S > 80时传入</td>
        </tr>
        <tr>
            <td>BN2SGD</td>
            <td>(B, KV_N, Q_S, G, ⌈D/64⌉, 2)<br>layout_q=BSND时使用，用于Decode场景，推荐G*Q_S <= 80时传入</td>
        </tr>
        <tr>
            <td>6</td>
            <td>q_descale</td>
            <td>NT</td>
            <td>(Q_N, Q_T)<br>per-token-head 量化，layout_q 为 NTD</td>
        </tr>
        <tr>
            <td rowspan="2">10</td>
            <td rowspan="2">q_descale</td>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, ⌈D/64⌉)<br>prefill场景，layout_q=BNSD时使用</td>
        </tr>
        <tr>
            <td>N2TGD</td>
            <td>(KV_N, Q_T, G, ⌈D/64⌉)<br>decode场景，layout_q=TND时使用，G = Q_N / KV_N</td>
        </tr>
    </tbody>
</table>

k_descale/v_descale shape匹配关系表：

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 120px">
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 293px">
    </colgroup>
    <thead>
        <tr>
            <th>quant_mode</th>
            <th>参数</th>
            <th>layout_kv</th>
            <th>shape</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td rowspan="2">0</td>
            <td>k_descale</td>
            <td>-</td>
            <td>(1,)<br>per-tensor 量化，1D</td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>-</td>
            <td>(1,)<br>per-tensor 量化，1D</td>
        </tr>
        <tr>
            <td rowspan="12">1</td>
            <td rowspan="6">k_descale</td>
            <td>TND</td>
            <td>(KV_T, KV_N, ⌈D/64⌉, 2)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, KV_N, KV_S, ⌈D/64⌉, 2)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, KV_S, KV_N, ⌈D/64⌉, 2)</td>
        </tr>
        <tr>
            <td>PA_BBND</td>
            <td>(Bn, Bs, KV_N, ⌈D/64⌉, 2)</td>
        </tr>
        <tr>
            <td>PA_BNBD</td>
            <td>(Bn, KV_N, Bs, ⌈D/64⌉, 2)</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn, KV_N, Bs/16, ⌈D/64⌉, 16, 2)</td>
        </tr>
        <tr>
            <td rowspan="6">v_descale</td>
            <td>TND</td>
            <td>(KV_T/64, KV_N, D_v, 2)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, KV_N, KV_S/64, D_v, 2)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, KV_S/64, KV_N, D_v, 2)</td>
        </tr>
        <tr>
            <td>PA_BBND</td>
            <td>(Bn, Bs/64, KV_N, D_v, 2)</td>
        </tr>
        <tr>
            <td>PA_BNBD</td>
            <td>(Bn, KV_N, Bs/64, D_v, 2)</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn, KV_N, D_v/16, Bs/64, 16, 2)</td>
        </tr>
        <tr>
            <td rowspan="2">6</td>
            <td>k_descale</td>
            <td>PA_BNBD</td>
            <td>(Bn, KV_N, Bs)<br>per-token-head 量化，强制 PA_BNBD</td>
        </tr>
        <tr>
            <td>v_descale</td>
            <td>-</td>
            <td>(KV_N,)<br>per-head 量化，1D</td>
        </tr>
        <tr>
            <td rowspan="4">10</td>
            <td rowspan="2">k_descale</td>
            <td>BNSD</td>
            <td>(B, KV_N, KV_S, ⌈D/64⌉)<br>prefill场景</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn, KV_N, Bs/16, ⌈D/64⌉, 16)<br>decode场景；末维16为token数：D轴为量化轴，每个(token, D组)一个4B scale，搬运以2B为单位，16个token×2B构成32B最小分形</td>
        </tr>
        <tr>
            <td rowspan="2">v_descale</td>
            <td>BNSD</td>
            <td>(B, KV_N, D, ⌈KV_S/64⌉)<br>prefill场景，V沿S维按64 token分组、每个D一个scale</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn, KV_N, D/16, Bs/64, 16)<br>decode场景；末维16为D维元素数：与k_descale PA_NZ同一拆分逻辑——S2为量化轴（64 token一组），V沿S2按64 token分组、每个D一个4B scale，搬运以2B为单位，16个D元素×2B构成32B最小分形</td>
        </tr>
    </tbody>
</table>

> [!NOTE]
>
> MxFP8场景下，v_descale在TND（非Paged Attention）场景下，shape中第一维KV_T/64并非简单整数除法，而是各batch实际KV序列长度按64向上取整后的累加和，即 `Σ ceil((cu_seqlens_kv[b+1] - cu_seqlens_kv[b]) / 64)`，其中cu_seqlens_kv为累积序列长度。因此各batch的KV序列长度无需严格64对齐。

q/k/v/attn_out shape匹配关系表：<a name="qkv_attn_out_shape匹配关系表"></a>

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 120px">
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 293px">
    </colgroup>
    <thead>
        <tr>
            <th>quant_mode</th>
            <th>参数</th>
            <th>layout_kv</th>
            <th>shape</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td rowspan="9">0</td>
            <td rowspan="3">q</td>
            <td>TND</td>
            <td>(Q_T, Q_N, D)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, Q_S, Q_N, D)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, D)</td>
        </tr>
        <tr>
            <td rowspan="3">k/v</td>
            <td>TND</td>
            <td>(KV_T, KV_N, D)/(KV_T, KV_N, D_v)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, KV_S, KV_N, D)/(B, KV_S, KV_N, D_v)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, KV_N, KV_S, D)/(B, KV_N, KV_S, D_v)</td>
        </tr>
        <tr>
            <td rowspan="3">attn_out</td>
            <td>TND</td>
            <td>(Q_T, Q_N, D_v)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, Q_S, Q_N, D_v)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, D_v)</td>
        </tr>
        <tr>
            <td rowspan="12">1</td>
            <td rowspan="3">q</td>
            <td>TND</td>
            <td>(Q_T, Q_N, D)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, D)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, Q_S, Q_N, D)</td>
        </tr>
        <tr>
            <td rowspan="6">k/v</td>
            <td>TND</td>
            <td>(KV_T, KV_N, D)/(KV_T, KV_N, D_v)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, KV_N, KV_S, D)/(B, KV_N, KV_S, D_v)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, KV_S, KV_N, D)/(B, KV_S, KV_N, D_v)</td>
        </tr>
        <tr>
            <td>PA_BBND</td>
            <td>(Bn, Bs, KV_N, D)/(Bn, Bs, KV_N, D_v)</td>
        </tr>
        <tr>
            <td>PA_BNBD</td>
            <td>(Bn, KV_N, Bs, D)/(Bn, KV_N, Bs, D_v)</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn, KV_N, D/32, Bs, 32)/(Bn, KV_N, D_v/32, Bs, 32)</td>
        </tr>
        <tr>
            <td rowspan="3">attn_out</td>
            <td>TND</td>
            <td>(Q_T, Q_N, D_v)</td>
        </tr>
        <tr>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, D_v)</td>
        </tr>
        <tr>
            <td>BSND</td>
            <td>(B, Q_S, Q_N, D_v)</td>
        </tr>
        <tr>
            <td rowspan="3">6</td>
            <td>q</td>
            <td>NTD</td>
            <td>(Q_N, Q_T, D)</td>
        </tr>
        <tr>
            <td>k/v</td>
            <td>PA_BNBD</td>
            <td>(Bn, KV_N, Bs, D)/(Bn, KV_N, Bs, D_v)</td>
        </tr>
        <tr>
            <td>attn_out</td>
            <td>TND</td>
            <td>(Q_T, Q_N, D_v)</td>
        </tr>
        <tr>
            <td rowspan="6">10</td>
            <td rowspan="2">q</td>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, D)<br>prefill场景</td>
        </tr>
        <tr>
            <td>TND</td>
            <td>(Q_T, Q_N, D)<br>decode场景</td>
        </tr>
        <tr>
            <td rowspan="2">k/v</td>
            <td>BNSD</td>
            <td>(B, KV_N, KV_S, D)<br>prefill场景</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn, KV_N, D/64, Bs, 64)<br>decode场景，内维64为32B分形内的hifloat4元素个数</td>
        </tr>
        <tr>
            <td rowspan="2">attn_out</td>
            <td>BNSD</td>
            <td>(B, Q_N, Q_S, D)<br>prefill场景</td>
        </tr>
        <tr>
            <td>TND</td>
            <td>(Q_T, Q_N, D)<br>decode场景</td>
        </tr>
    </tbody>
</table>

<!-- end id47 -->

<!-- npu="960,950" id48 -->
#### Mask参数组

`quant_flash_attn_metadata`和`quant_flash_attn`的`mask_mode`、`win_left`、`win_right`必须一致。修改任一参数后，须重新生成`metadata`。仅`quant_flash_attn`接收`attn_mask`。

需要传入`attn_mask`时，请使用形状为`(2048, 2048)`的INT8掩码模板。严格上三角元素为1，主对角线及下三角元素为0。

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>参数</th>
            <th>单参数校验</th>
            <th>存在性校验</th>
            <th>一致性校验</th>
            <th>特性交叉校验</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>mask_mode</td>
            <td>
                <ul>
                    <li>data_type支持INT32</li>
                    <li>取值为0、3或4，具体支持范围取决于产品和量化模式。</li>
                </ul>
            </td>
            <td>
                可选属性，默认值为0
            </td>
            <td rowspan="3">
                <ul>
                    <li>当mask_mode为0时，不支持传入attn_mask</li>
                    <li>当mask_mode为3或4时，必须传入attn_mask矩阵。</li>
                    <li>当mask_mode为0或3时，win_left与win_right必须均为-1。</li>
                </ul>
            </td>
            <td rowspan="3">当<code>mask_mode=4</code>时，须设置<code>quant_mode=1</code>（MXFP8）。支持范围见<a href="#mxfp8规格差异">MXFP8规格差异</a>。</td>
        </tr>
        <tr>
            <td>attn_mask</td>
            <td>
                <ul>
                    <li>tensor_type仅支持INT8</li>
                    <li>tensor_shape为(2048, 2048)</li>
                </ul>
            </td>
            <td>
                可选输入
            </td>
        </tr>
        <tr>
            <td>win_left<br>win_right</td>
            <td>
                <ul>
                    <li>data_type支持INT32</li>
                    <li>两侧独立取值，范围均为[-1, INT32_MAX]。</li>
                </ul>
            </td>
            <td>
                <ul>
                    <li>可选属性，默认值为-1，表示该侧无界。</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

<!-- end id48 -->

<!-- npu="950" id45 -->
**滑动窗口（`mask_mode=4`）**

<term>Ascend 950PR&950DT系列产品</term>：仅MXFP8（`quant_mode=1`）支持滑动窗口。模式3和模式4共用同一掩码模板。

对每个batch，`Lq`和`Lkv`分别表示去除padding后Q和KV的有效序列长度。下标从0开始，Q的第`i`行对应的窗口中心为`c = i + Lkv - Lq`。对于满足`0 <= j < Lkv`的KV下标`j`，仅当以下两个条件同时成立时，Q的第`i`行才能关注该位置。

- 左边界：`win_left == -1`或`j >= c - win_left`。
- 右边界：`win_right == -1`或`j <= c + win_right`。

窗口包含左右端点。某侧距离为`0`时，该侧边界为`c`。`(win_left, win_right)`取`(-1, 0)`时，窗口等价于右下对齐的因果掩码。取`(-1, -1)`时，所有有效KV均可见。窗口内没有有效KV时，该行注意力输出为0。
<!-- end id45 -->

<!-- npu="960,950" id46 -->
#### SeqLengths参数组

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>参数</th>
            <th>单参数校验</th>
            <th>存在性校验</th>
            <th>一致性校验</th>
            <th>特性交叉校验</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>seqused_q</td>
            <td rowspan="2">
                <ul>
                    <li>tensor_type支持INT32</li>
                    <li>tensor_shape为(B,)</li>
                    <li>值仅支持非负整数</li>
                    <li>seqused_q中的值需小于等于Q_S</li>
                    <li>seqused_kv中的值需小于等于KV_S</li>
                </ul>
            </td>
            <td rowspan="6">可选参数</td>
            <td rowspan="6">无</td>
            <td>
                <ul>
                    <li>当layout_q不为TND且不为NTD时，seqused_q与max_seqlen_q至少传入其中一个</li>
                    <li>当layout_q不为TND且不为NTD且未传入seqused_q时，max_seqlen_q必须等于q张量shape中S维的长度。</li>
                    <li>当layout_q为TND/NTD或layout_kv为TND时，不支持传入batch_size</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>seqused_kv</td>
            <td>
                <ul>
                    <li>当layout_kv为PA场景时，必须传入</li>
                    <li>当layout_kv不为TND且不为PA场景时，seqused_kv与max_seqlen_kv至少传入其中一个</li>
                    <li>当layout_kv不为TND且不为PA场景且未传入seqused_kv时，max_seqlen_kv必须等于k张量shape中S维的长度。</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cu_seqlens_q</td>
            <td>
                <ul>
                    <li>tensor_type支持INT32</li>
                    <li>tensor_shape为(B+1,)</li>
                    <li>值仅支持非负整数</li>
                    <li>其值应非递减（大于等于前一个值）排列，第一个元素为0且最后一个元素等于Q_T</li>
                </ul>
            </td>
            <td>
                <ul>
                    <li>当layout_q为TND或NTD时，必须传入（此时seqused_q与max_seqlen_q均为可选）</li>
                    <li>当layout_q不为TND且不为NTD时，不支持传入</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cu_seqlens_kv</td>
            <td>
                <ul>
                    <li>tensor_type支持INT32</li>
                    <li>tensor_shape为(B+1,)</li>
                    <li>值仅支持非负整数</li>
                    <li>其值应非递减（大于等于前一个值）排列，第一个元素为0且最后一个元素等于KV_T</li>
                </ul>
            </td>
            <td>
                <ul>
                    <li>当layout_kv为TND时，必须传入（此时seqused_kv与max_seqlen_kv均为可选）</li>
                    <li>当layout_kv不为TND时，不支持传入</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>max_seqlen_q</td>
            <td>
                <ul>
                    <li>data_type支持INT32</li>
                    <li>默认值为-1</li>
                </ul>
            </td>
            <td>
                <ul>
                    <li>当layout_q不为TND且不为NTD时，seqused_q与max_seqlen_q至少传入其中一个</li>
                    <li>当layout_q不为TND且不为NTD且未传入seqused_q时，max_seqlen_q必须等于q张量shape中S维的长度。</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>max_seqlen_kv</td>
            <td>
                <ul>
                    <li>data_type支持INT32</li>
                    <li>默认值为-1</li>
                </ul>
            </td>
            <td>
                <ul>
                    <li>当layout_kv不为TND且不为PA场景时，seqused_kv与max_seqlen_kv至少传入其中一个</li>
                    <li>当layout_kv不为TND且不为PA场景且未传入seqused_kv时，max_seqlen_kv必须等于k张量shape中S维的长度。</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

> [!NOTE]
>
> 算子不校验 `seqused_q`/`seqused_kv` 中的最大值是否与 `max_seqlen_q`/`max_seqlen_kv` 一致。若同时传入，用户需自行保证 `max(seqused_q) <= max_seqlen_q`、`max(seqused_kv) <= max_seqlen_kv`。
>
> 算子不校验 `seqused_q`/`seqused_kv` 与 `cu_seqlens_q`/`cu_seqlens_kv` 之间的对应关系。`layout_q` 为 `TND`/`NTD` 时，若同时传入 `seqused_q` 与 `cu_seqlens_q`，用户需自行保证每个 batch 的 `seqused_q` 不超过其在 `cu_seqlens_q` 上对应区间的长度，即 `seqused_q[i] <= cu_seqlens_q[i + 1] - cu_seqlens_q[i]`；`layout_kv` 为 `TND` 时，若同时传入 `seqused_kv` 与 `cu_seqlens_kv`，同理需保证 `seqused_kv[i] <= cu_seqlens_kv[i + 1] - cu_seqlens_kv[i]`。
>
> `seqused_q` 的缺省取值规则如下：
>
> 1. `layout_q` 为 `TND`/`NTD` 时，若未传入 `seqused_q`，`cu_seqlens_q` 的相邻元素差值等价于每个 batch 的 `seqused_q`，即 `seqused_q[i] = cu_seqlens_q[i + 1] - cu_seqlens_q[i]`，用户需自行保证 `max(seqused_q) <= max_seqlen_q`。
> 2. `layout_q` 不为 `TND` 且不为 `NTD` 时，若未传入 `seqused_q`，使用 q 的物理序列长度 `Q_S` 作为每个 batch 的 `seqused_q`，即 `seqused_q[i] = Q_S`，用户需自行保证 `max(seqused_q) <= max_seqlen_q`。
>
> `seqused_kv` 的缺省取值规则如下：
>
> 1. `layout_kv` 为 `TND` 时，若未传入 `seqused_kv`，`cu_seqlens_kv` 的相邻元素差值等价于每个 batch 的 `seqused_kv`，即 `seqused_kv[i] = cu_seqlens_kv[i + 1] - cu_seqlens_kv[i]`，用户需自行保证 `max(seqused_kv) <= max_seqlen_kv`。
> 2. `layout_kv` 不为 `TND` 且不为 PA 场景时，若未传入 `seqused_kv`，使用 k/v 的物理序列长度 `KV_S` 作为每个 batch 的 `seqused_kv`，即 `seqused_kv[i] = KV_S`，用户需自行保证 `max(seqused_kv) <= max_seqlen_kv`。
> 3. PA 场景下 `seqused_kv` 必须传入（见 <a href="#Paged Attention参数组">Paged Attention参数组</a>），不存在缺省取值，用户需自行保证 `max(seqused_kv) <= max_seqlen_kv`。

<!-- end id46 -->

<!-- npu="960,950" id49 -->
#### Paged Attention参数组 <a name="Paged Attention参数组"></a>

当block_table不为空时，开启Paged Attention。

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>参数</th>
            <th>单参数校验</th>
            <th>存在性校验</th>
            <th>一致性校验</th>
            <th>特性交叉校验</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>block_table</td>
            <td>
                <ul>
                    <li>tensor_type仅支持INT32</li>
                    <li>tensor_shape为(B, Bn)</li>
                    <li>值仅支持非负整数</li>
                </ul>
            </td>
            <td>可选参数</td>
            <td>无</td>
            <td>
                <ul>
                    <li>当layout_kv为PA场景时，必须传入seqused_kv</li>
                    <li>当layout_kv为PA场景时，block_table必须不为空</li>
                    <li>Paged Attention场景下k/v/k_descale/v_descale支持非连续Tensor，支持的轴非连续与layout_kv相关：layout_kv为PA_BNBD/PA_NZ时，支持0轴或0轴1轴非连续；layout_kv为PA_BBND时，仅支持0轴非连续；具体产品和模式的例外约束见<a href="#约束说明">约束说明</a></li>
                    <li>块大小仅MxFP8和HiF4 decode场景支持，取值为64、128、256、512或1024</li>
                    <li>FP8（quant_mode=6）强制PA场景，block_table必选，且Bs固定为128</li>
                    <li>HiF4 decode（quant_mode=10）强制PA场景（layout_kv为PA_NZ），block_table必选；k、v、k_descale和v_descale必须连续</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

<!-- end id49 -->

<!-- npu="960,950" id32 -->
#### V高精尾块参数组

下表列出各产品支持的头维度取值的并集，实际取值须满足[MXFP8规格差异](#mxfp8规格差异)中的约束。

高精尾块仅支持`quant_mode=1`的Paged Attention场景，`layout_kv`支持`PA_BNBD`、`PA_BBND`和`PA_NZ`，可用于decode和prefill。`layout_q`、`layout_out`按MxFP8场景支持`TND`、`BNSD`或`BSND`（`layout_out`须与`layout_q`一致）；其他参数继续遵循主接口约束。

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>参数</th>
            <th>单参数校验</th>
            <th>存在性校验</th>
            <th>一致性校验</th>
            <th>特性交叉校验</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>v_tail</td>
            <td>
                <ul>
                    <li>tensor_type仅支持BFLOAT16</li>
                    <li>tensor_shape见下方布局匹配表</li>
                    <li>PA_BNBD/PA_NZ支持0轴或0轴1轴非连续；PA_BBND仅支持0轴非连续。每一维stride必须大于0。非连续Tensor需要支持TensorV2的opbase。</li>
                </ul>
            </td>
            <td rowspan="3">
                <ul>
                    <li>启用时，<code>v_tail</code>、<code>block_table_tail</code>、<code>seqused_v_tail</code>必须成组提供；不启用时三个参数均传<code>None</code>。</li>
                </ul>
            </td>
            <td rowspan="3">
                <ul>
                    <li><code>seqused_kv</code>、metadata生成所用的KV长度以及因果掩码或滑动窗口的位置均使用包含尾块在内的总长度<code>L</code>，不能改成不含尾块的长度。metadata接口没有新增尾块参数。</li>
                    <li>Q、K及其descale仍使用原量化路径；K cache必须覆盖全部有效token。V主体从原量化cache读取，最后<code>T</code>个token的V从<code>v_tail</code>读取，不使用<code>v_descale</code>反量化。<code>v</code>、<code>v_descale</code>仍为必选输入，保持主cache的形状要求。</li>
                    <li><code>v_tail</code>使用独立物理块池和<code>block_table_tail</code>，每个batch的尾块从其尾块逻辑位置0开始存放。不要把尾块在整条KV序列中的绝对位置作为尾块池内偏移；主<code>block_table</code>仍用于原KV cache。</li>
                    <li>三个Tensor应与Q/K/V位于同一NPU设备。</li>
                </ul>
            </td>
            <td rowspan="3">
                <ul>
                    <li>仅支持quant_mode=1的Paged Attention场景。</li>
                    <li>Q/K head dimension需分别属于<code>{64, 72, 128, 192, 256, 512}</code>，V head dimension需分别属于<code>{64, 72, 128, 256, 512}</code>，并满足主接口的维度匹配约束；<code>PA_NZ</code>另外要求D能被16整除，因此不支持D=72。</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>block_table_tail</td>
            <td>
                <ul>
                    <li>tensor_type仅支持INT32</li>
                    <li>tensor_shape为(B, Bt)，Bt &gt;= ceil(64 / Bs)</li>
                    <li>有效块号满足0 &lt;= block_id &lt; Bn_tail</li>
                    <li>须为连续Tensor</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>seqused_v_tail</td>
            <td>
                <ul>
                    <li>tensor_type仅支持INT32</li>
                    <li>tensor_shape为(B,)</li>
                    <li>每个batch的值等于seqused_kv[b] % 64，范围为[0, 64)</li>
                    <li>须为连续Tensor</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

设第b个batch的总KV长度为`L = seqused_kv[b]`，尾块长度必须为`T = seqused_v_tail[b] = L % 64`，满足`0 <= T < 64`。主`block_table`、`v`、`v_descale`仍按覆盖全长`L`的主KV cache准备（K需要使用尾段的token）；其中前`L - T`个token的V走主cache的量化路径并按`v_descale`反量化，最后`T`个token的V改由`v_tail`以BFLOAT16提供、不使用`v_descale`，主cache尾段的V不参与计算。例如`L=1555`时，`L - T`为1536，尾块为19；`L`为64的倍数时尾块长度为0。当前不支持任意长度或任意位置的高精窗口。

`v_tail`的块大小`Bs`、KV头数`KV_N`、head dimension `D`与主V cache一致。设尾块池物理块数为`Bn_tail`，其shape如下：BFLOAT16的NZ内维为16，不能直接使用量化V的D/32、32布局。

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 232px">
        <col style="width: 293px">
    </colgroup>
    <thead>
        <tr>
            <th>layout_kv</th>
            <th>v_tail shape</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>PA_BNBD</td>
            <td>(Bn_tail, KV_N, Bs, D_v)</td>
        </tr>
        <tr>
            <td>PA_BBND</td>
            <td>(Bn_tail, Bs, KV_N, D_v)</td>
        </tr>
        <tr>
            <td>PA_NZ</td>
            <td>(Bn_tail, KV_N, D_v/16, Bs, 16)</td>
        </tr>
    </tbody>
</table>

尾块池至少能容纳一个64-token窗口，并为所有被引用的尾块提供实际存储；不同batch的数据不应意外共用同一个物理块。当前支持`Bs >= 64`，每个batch一列尾块表即可。

> [!NOTE]
>
> 尾长和块表中的数值由调用方保证有效，不能依赖Host侧shape/dtype检查验证device上的全部数值。

<!-- end id32 -->

<!-- npu="950" id33 -->
#### Sinks参数组

<term>Ascend 950PR&950DT系列产品</term>：仅在MXFP8、GQA FP8和HIF8场景下支持`sinks`。

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>参数</th>
            <th>单参数校验</th>
            <th>存在性校验</th>
            <th>一致性校验</th>
            <th>特性交叉校验</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>sinks</td>
            <td>
                <ul>
                    <li>dtype仅支持FLOAT32</li>
                    <li>格式仅支持ND</li>
                    <li>shape仅支持1D，且长度须等于Q_N</li>
                </ul>
            </td>
            <td>可选参数</td>
            <td>无</td>
            <td>
                <ul>
                    <li>传入<code>sinks</code>时，<code>quant_mode</code>须为0、1或6</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

#### Dropout参数组

<term>Ascend 950PR&950DT系列产品</term>：仅HIF8（`quant_mode=0`）的非分页KV前向计算支持Dropout。其他场景须将`dropout_p`设为`0`，且不传入`seed`和`offset`。

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>参数</th>
            <th>单参数校验</th>
            <th>存在性校验</th>
            <th>一致性校验</th>
            <th>特性交叉校验</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>dropout_p</td>
            <td>
                <ul>
                    <li>须为有限值，且0 ≤ dropout_p &lt; 1</li>
                    <li>默认值为0，表示不启用dropout</li>
                </ul>
            </td>
            <td>可选参数</td>
            <td>无</td>
            <td rowspan="3">仅支持HIF8（<code>quant_mode=0</code>），不支持分页KV（PA_BBND、PA_BNBD、PA_NZ）。</td>
        </tr>
        <tr>
            <td>seed</td>
            <td>
                <ul>
                    <li>dtype仅支持UINT64</li>
                    <li>格式仅支持ND</li>
                    <li>shape仅支持1D，且长度为1</li>
                </ul>
            </td>
            <td>可选参数；dropout_p为0时不允许传入</td>
            <td>无</td>
        </tr>
        <tr>
            <td>offset</td>
            <td>
                <ul>
                    <li>dtype仅支持UINT64</li>
                    <li>格式仅支持ND</li>
                    <li>shape仅支持1D，且长度为1</li>
                </ul>
            </td>
            <td>可选参数；dropout_p为0时不允许传入</td>
            <td>无</td>
        </tr>
    </tbody>
</table>

<!-- end id33 -->

<!-- npu="960,950,A3,910b" id24 -->
#### SoftmaxLSE参数组

<table style="undefined;table-layout: fixed; width:1625px">
    <colgroup>
        <col style="width: 147px">
        <col style="width: 232px">
        <col style="width: 232px">
        <col style="width: 293px">
        <col style="width: 185px">
    </colgroup>
    <thead>
        <tr>
            <th>参数</th>
            <th>单参数校验</th>
            <th>存在性校验</th>
            <th>一致性校验</th>
            <th>特性交叉校验</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>return_softmax_lse</td>
            <td>
                <ul>
                    <li>data_type仅支持BOOL</li>
                    <li>值仅支持True和False，True代表开启softmax_lse，False代表关闭softmax_lse</li>
                </ul>
            </td>
            <td>可选属性，默认值为False</td>
            <td rowspan="2">
                <ul>
                    <li>当return_softmax_lse为False时，输出空Tensor</li>
                    <li>当return_softmax_lse为True时，softmax_lse必须非空，输出shape见<a href="#layout匹配关系表">layout匹配关系表</a></li>
                </ul>
            </td>
            <td>无</td>
        </tr>
        <tr>
            <td>softmax_lse</td>
            <td>
                <ul>
                    <li>data_type仅支持FLOAT32</li>
                </ul>
            </td>
            <td>无</td>
            <td>无</td>
        </tr>
    </tbody>
</table>
<!-- end id24 -->

<!-- npu="960" id39 -->
- <term>Ascend 960DT系列产品</term>：HiF4（`quant_mode=10`）decode场景不支持`return_softmax_lse`。
<!-- end id39 -->

<!-- npu="A3,910b" id18 -->
### Atlas A2/A3 INT8 约束

**<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>**

| 参数 | 约束 |
| :--- | :--- |
| quant_mode | 仅支持 `12` 或 `QuantMode.A8C8_QK_INT8_PER_TOKEN_HEAD_V_INT8_PER_HEAD_P_INT8_PER_TENSOR_SOFTMAX_FP16`。 |
| q、k、v | 数据类型均为 INT8；Q、K、V 位于同一 NPU，K、V 形状相同。 |
| D、head_dim、head_dim_v | Q、K、V 的逻辑 D 相同，取值为 1～256；`head_dim_v` 省略或与 `head_dim` 相同。 |
| Q_N、KV_N | 均为正整数，`Q_N` 必须能被 `KV_N` 整除。 |
| q_descale、k_descale、v_descale、p_scale | 均必传，为与 Q 位于同一 NPU 的 FLOAT32 Tensor。反量化系数须为有限值；`p_scale` 须为有限正数。 |
| v_descale | 形状为 `(KV_N,)`，按 KV head 提供，各 batch 共用。 |
| p_scale | 形状为 `(1,)`。 |
| softmax_scale | 须为有限正数。 |
| mask_mode | 仅支持 `0`（`NO_MASK`）和 `3`（`CAUSAL`），均不传 `attn_mask`。 |
| sinks、attn_mask、v_tail、block_table_tail、seqused_v_tail | 均传 `None`。 |
| is_grad_enabled | 仅支持 `False`。 |
| metadata | 必传由 `quant_flash_attn_metadata(..., quant_mode=12)` 生成的同设备、连续 INT32 ND 任务切分数据。生成和使用时的 head 数、D、layout、长度上界、mask/window 和设备核数配置须一致；实际有效长度改变后须重新生成。 |

**布局与形状**

| layout_q | layout_kv | layout_out | q 的形状 | k、v 的形状 | q_descale 的形状 | k_descale 的形状 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| BNSD | BNSD | BNSD | `(B, Q_N, Q_S, D)` | `(B, KV_N, KV_S, D)` | `(B, Q_N, Q_S)` | `(B, KV_N, KV_S)` |
| BSND | BSND | BSND | `(B, Q_S, Q_N, D)` | `(B, KV_S, KV_N, D)` | `(B, Q_S, Q_N)` | `(B, KV_S, KV_N)` |
| TND | TND | TND | `(Q_T, Q_N, D)` | `(KV_T, KV_N, D)` | `(Q_T, Q_N)` | `(KV_T, KV_N)` |
| TND | PA_BNBD | TND | `(Q_T, Q_N, D)` | `(Bn, KV_N, Bs, D)` | `(Q_N, Q_T)` | `(Bn, KV_N, Bs)` |
| TND | PA_BBND | TND | `(Q_T, Q_N, D)` | `(Bn, Bs, KV_N, D)` | `(Q_N, Q_T)` | `(Bn, KV_N, Bs)` |
| TND | PA_NZ | TND | `(Q_T, Q_N, D)` | `(Bn, KV_N, ⌈D/32⌉, Bs, 32)` | `(Q_N, Q_T)` | `(Bn, KV_N, Bs)` |

`layout_kv` 为 BNSD/BSND/TND 时，BNSD 与 BSND 可在 Q、KV 和输出之间混用，batch、head 和序列轴须对应一致；使用 TND 时，Q、KV 和输出均为 TND。输出形状与所选 `layout_out` 对应，D 为 Q 的逻辑 D。

**参数组合**

| 参数 | layout_kv 为 BNSD、BSND 或 TND | layout_kv 为 PA_BNBD、PA_BBND 或 PA_NZ |
| :--- | :--- | :--- |
| layout_q_descale | 按 Q 的布局读取，可省略；`q_descale` 的形状为 Q 去掉 D 轴。 | 必须显式传 `"NT"`。 |
| metadata 形状 | `(2, max_schedule_size)`，第 0 行为任务切分数据，第 1 行预留。 | `(2, max_schedule_size)`，每行至少 4096 个元素，第 1 行预留。 |
| block_table | 传 `None`。 | 必传连续 INT32 `(B, Bn)` Tensor；索引须指向有效 KV 块。 |
| cu_seqlens_q | `layout_q="TND"` 时必传，否则传 `None`。 | 必传。 |
| cu_seqlens_kv | `layout_kv="TND"` 时必传，否则传 `None`。 | 传 `None`。 |
| seqused_q | 可选，值在 `[0, 物理 Q 长度]` 内；省略时使用完整物理长度。 | 可选，值不超过对应 `cu_seqlens_q` 分段长度。 |
| seqused_kv | 可选，值在 `[0, 物理 KV 长度]` 内；省略时使用完整物理长度。 | 必传，值不超过 `block_table` 所描述的有效 KV 存储容量。 |
| max_seqlen_q、max_seqlen_kv | 用于静态选块，正值须覆盖有效长度，正确性由调用方保证。 | 正的长度上界须覆盖实际有效 Q/KV 长度，正确性由用户保证；主调用不比较设备端 `seqused` 的值。 |
| batch_size、max_seqlen_q、max_seqlen_kv（metadata 接口） | BNSD/BSND 传正的 batch，每侧提供 `seqused` 或正 `max_seqlen`；物理 S 由主算子读取 shape。TND 省略 `batch_size`。 | 从 `cu_seqlens_q` 推导 batch，`batch_size` 省略；正的长度上界须覆盖实际有效 Q/KV 长度。 |
| win_left、win_right | `-1` 表示无界，或传不超过 `INT32_MAX` 的非负窗口距离；窗口与 mask 的可见范围取交集。 | 均传 `-1`。 |
| 连续性 | Q、K、V 及上述 FLOAT32 参数均连续。 | Q、`q_descale` 和 `p_scale` 连续；K/V 在 PA_BBND 时仅支持第 0 轴非连续，在 PA_BNBD/PA_NZ 时支持第 0 轴或第 0、1 轴非连续；`k_descale` 最内侧连续，`v_descale` 支持非连续 Tensor。Tensor 各轴 stride 不为 0。 |
| 其他范围 | Q、KV 的 batch 相同。 | `0 < B <= 256`，块大小 `Bs` 为正整数。 |

`cu_seqlens_q`、`cu_seqlens_kv` 为同设备、连续 INT32 `(B+1,)` Tensor，从 0 开始、非递减，末值等于对应总 token 数；TND 的相邻差描述物理存储长度。`seqused_q`、`seqused_kv` 为同设备、连续 INT32 `(B,)` Tensor，指定实际参与计算的前缀。

`layout_kv` 为 BNSD/BSND/TND 时，允许部分序列的有效 Q 长度为 0；未传 `seqused` 时，非空 Q 序列须有非空 KV 序列。未使用的 Q 行输出 0、LSE 为 `+inf`；有效 KV 长度为 0 时，对应 Q 输出按此规则填充。`p_scale` 转为 FP16 前后均须为有限正数。
<!-- end id18 -->

## 调用示例

<!-- npu="960,950" id19 -->
### MXFP8示例

以下示例均使用`quant_mode=1`，`D=D_v=128`，不传入`sinks`。

- quant_flash_attn_metadata + quant_flash_attn联合调用示例（TND，非PA场景）

  ```python
  import torch
  import torch_npu
  import cann_ops_transformer

  torch_npu.npu.set_device(0)

  dtype = torch.float8_e4m3fn
  out_dtype = torch.bfloat16
  B = 2
  Q_S = 16
  KV_S = 16
  Q_N = 8
  KV_N = 2
  D = 128
  G = Q_N // KV_N

  # TND排布，Q_T和KV_T为各batch序列长度累加和
  Q_T = B * Q_S
  KV_T = B * KV_S

  q = torch.randn(Q_T, Q_N, D, dtype=torch.bfloat16, device="npu").to(dtype)
  k = torch.randn(KV_T, KV_N, D, dtype=torch.bfloat16, device="npu").to(dtype)
  v = torch.randn(KV_T, KV_N, D, dtype=torch.bfloat16, device="npu").to(dtype)

  # descale (4D, prefill场景)
  q_descale = torch.full((Q_T, Q_N, D // 64, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()
  k_descale = torch.full((KV_T, KV_N, D // 64, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()
  # v_descale第一维为各batch序列长度按64向上取整后求和
  v_descale = torch.full((B * ((KV_S + 63) // 64), KV_N, D, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()

  # 累积序列长度（带前导0）
  cu_seqlens_q = torch.tensor([0, Q_S, Q_S * 2], dtype=torch.int32, device="npu")
  cu_seqlens_kv = torch.tensor([0, KV_S, KV_S * 2], dtype=torch.int32, device="npu")

  metadata = cann_ops_transformer.ops.quant_flash_attn_metadata(
      Q_N,
      KV_N,
      D,
      quant_mode=1,
      cu_seqlens_q=cu_seqlens_q,
      cu_seqlens_kv=cu_seqlens_kv,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      mask_mode=0,
      win_left=-1,
      win_right=-1,
      layout_q="TND",
      layout_q_descale="TND",
      layout_kv="TND",
      layout_out="TND",
      is_grad_enabled=False,
  )

  attn_out, softmax_lse = cann_ops_transformer.ops.quant_flash_attn(
      q, k, v,
      q_descale, k_descale, v_descale,
      quant_mode=1,
      cu_seqlens_q=cu_seqlens_q,
      cu_seqlens_kv=cu_seqlens_kv,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      metadata=metadata,
      softmax_scale=1.0 / (D ** 0.5),
      mask_mode=0,
      win_left=-1,
      win_right=-1,
      layout_q="TND",
      layout_q_descale="TND",
      layout_kv="TND",
      layout_out="TND",
      return_softmax_lse=False,
  )
  torch_npu.npu.synchronize()
  assert attn_out.shape == (Q_T, Q_N, D)
  assert attn_out.dtype == out_dtype
  assert torch.isfinite(attn_out.float()).all().item()
  ```

- quant_flash_attn_metadata + quant_flash_attn联合调用示例（TND + PA场景，causal mask）

  ```python
  import torch
  import torch_npu
  import cann_ops_transformer

  torch_npu.npu.set_device(0)

  dtype = torch.float8_e4m3fn
  out_dtype = torch.bfloat16
  B = 2
  Q_S = 16
  KV_S = 16
  Q_N = 8
  KV_N = 2
  D = 128
  G = Q_N // KV_N
  pa_block_size = 512

  # PA场景下KV cache排布为BnNBsD
  num_blocks_per_seq = (KV_S + pa_block_size - 1) // pa_block_size
  total_blocks = num_blocks_per_seq * B

  q = torch.randn(B * Q_S, Q_N, D, dtype=torch.bfloat16, device="npu").to(dtype)
  k = torch.randn(total_blocks, KV_N, pa_block_size, D, dtype=torch.bfloat16, device="npu").to(dtype)
  v = torch.randn(total_blocks, KV_N, pa_block_size, D, dtype=torch.bfloat16, device="npu").to(dtype)

  # descale (PA-BnNBsD)
  q_descale = torch.full((B * Q_S, Q_N, D // 64, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()
  k_descale = torch.full((total_blocks, KV_N, pa_block_size, D // 64, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()
  v_descale = torch.full((total_blocks, KV_N, pa_block_size // 64, D, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()

  # block_table
  block_table = torch.arange(total_blocks, dtype=torch.int32, device="npu").reshape(B, num_blocks_per_seq)

  # 累积序列长度（带前导0）
  cu_seqlens_q = torch.tensor([0, Q_S, Q_S * 2], dtype=torch.int32, device="npu")

  # PA场景下seqused_kv必选
  seqused_kv = torch.tensor([KV_S, KV_S], dtype=torch.int32, device="npu")

  # attn_mask (causal, 2048*2048)
  attn_mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1).npu()

  metadata = cann_ops_transformer.ops.quant_flash_attn_metadata(
      Q_N,
      KV_N,
      D,
      quant_mode=1,
      cu_seqlens_q=cu_seqlens_q,
      seqused_kv=seqused_kv,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      mask_mode=3,
      win_left=-1,
      win_right=-1,
      layout_q="TND",
      layout_q_descale="TND",
      layout_kv="PA_BNBD",
      layout_out="TND",
      is_grad_enabled=False,
  )

  attn_out, softmax_lse = cann_ops_transformer.ops.quant_flash_attn(
      q, k, v,
      q_descale, k_descale, v_descale,
      quant_mode=1,
      block_table=block_table,
      cu_seqlens_q=cu_seqlens_q,
      seqused_kv=seqused_kv,
      attn_mask=attn_mask,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      metadata=metadata,
      softmax_scale=1.0 / (D ** 0.5),
      mask_mode=3,
      win_left=-1,
      win_right=-1,
      layout_q="TND",
      layout_q_descale="TND",
      layout_kv="PA_BNBD",
      layout_out="TND",
      return_softmax_lse=False,
  )
  torch_npu.npu.synchronize()
  assert attn_out.shape == (B * Q_S, Q_N, D)
  assert attn_out.dtype == out_dtype
  assert torch.isfinite(attn_out.float()).all().item()
  ```

- MxFP8高精V尾块调用示例（接续上面的`PA_BNBD`示例）

  保持上例的Q/K/V、descale、主块表、总KV长度和metadata。这里为每个batch分配一个BFLOAT16尾块，示例使用随机高精V数据；业务调用应填入对应最后`tail_len`个token的原始BFLOAT16 V值。

  ```python
  tail_len = KV_S % 64
  v_tail = torch.zeros(
      B, KV_N, pa_block_size, D, dtype=torch.bfloat16, device="npu"
  )
  v_tail[:, :, :tail_len, :] = torch.randn(
      B, KV_N, tail_len, D, dtype=torch.bfloat16, device="npu"
  )
  block_table_tail = torch.arange(B, dtype=torch.int32, device="npu").reshape(B, 1)
  seqused_v_tail = torch.full((B,), tail_len, dtype=torch.int32, device="npu")

  attn_out, softmax_lse = cann_ops_transformer.ops.quant_flash_attn(
      q, k, v, q_descale, k_descale, v_descale,
      quant_mode=1,
      block_table=block_table,
      cu_seqlens_q=cu_seqlens_q,
      seqused_kv=seqused_kv,
      attn_mask=attn_mask,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      metadata=metadata,
      v_tail=v_tail,
      block_table_tail=block_table_tail,
      seqused_v_tail=seqused_v_tail,
      softmax_scale=1.0 / (D ** 0.5),
      mask_mode=3,
      layout_q="TND",
      layout_q_descale="TND",
      layout_kv="PA_BNBD",
      layout_out="TND",
      return_softmax_lse=False,
  )
  torch_npu.npu.synchronize()
  assert attn_out.shape == (B * Q_S, Q_N, D)
  assert attn_out.dtype == torch.bfloat16
  assert torch.isfinite(attn_out.float()).all().item()
  ```

- MxFP8 BSND排布调用示例（非PA场景）

  ```python
  import torch
  import torch_npu
  import cann_ops_transformer

  torch_npu.npu.set_device(0)

  dtype = torch.float8_e4m3fn
  out_dtype = torch.bfloat16
  B = 2
  Q_S = 256
  KV_S = 128
  Q_N = 32
  KV_N = 8
  D = 128

  # BSND排布：q为(B, Q_S, Q_N, D), k/v为(B, KV_S, KV_N, D)
  q = torch.randn(B, Q_S, Q_N, D, dtype=torch.bfloat16, device="npu").to(dtype)
  k = torch.randn(B, KV_S, KV_N, D, dtype=torch.bfloat16, device="npu").to(dtype)
  v = torch.randn(B, KV_S, KV_N, D, dtype=torch.bfloat16, device="npu").to(dtype)

  # descale (BSND)
  q_descale = torch.full((B, Q_S, Q_N, D // 64, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()
  k_descale = torch.full((B, KV_S, KV_N, D // 64, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()
  v_descale = torch.full((B, KV_S // 64, KV_N, D, 2), 1.0, dtype=torch.float32).to(torch.float8_e8m0fnu).npu()

  # BSND排布不支持cu_seqlens，需传入seqused_q/seqused_kv
  seqused_q = torch.full((B,), Q_S, dtype=torch.int32, device="npu")
  seqused_kv = torch.full((B,), KV_S, dtype=torch.int32, device="npu")

  metadata = cann_ops_transformer.ops.quant_flash_attn_metadata(
      Q_N,
      KV_N,
      D,
      quant_mode=1,
      seqused_q=seqused_q,
      seqused_kv=seqused_kv,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      mask_mode=0,
      win_left=-1,
      win_right=-1,
      layout_q="BSND",
      layout_q_descale="BSND",
      layout_kv="BSND",
      layout_out="BSND",
      is_grad_enabled=False,
  )

  attn_out, softmax_lse = cann_ops_transformer.ops.quant_flash_attn(
      q, k, v,
      q_descale, k_descale, v_descale,
      quant_mode=1,
      seqused_q=seqused_q,
      seqused_kv=seqused_kv,
      max_seqlen_q=Q_S,
      max_seqlen_kv=KV_S,
      metadata=metadata,
      softmax_scale=1.0 / (D ** 0.5),
      mask_mode=0,
      win_left=-1,
      win_right=-1,
      layout_q="BSND",
      layout_q_descale="BSND",
      layout_kv="BSND",
      layout_out="BSND",
      return_softmax_lse=False,
  )
  torch_npu.npu.synchronize()
  assert attn_out.shape == (B, Q_S, Q_N, D)
  assert attn_out.dtype == out_dtype
  assert torch.isfinite(attn_out.float()).all().item()
  ```

<!-- end id19 -->

<!-- npu="950" id40 -->
### MXFP8滑动窗口示例

<term>Ascend 950PR&950DT系列产品</term>：本示例使用`quant_mode=1`和`mask_mode=4`。

取`Lq=3`、`Lkv=5`、`win_left=win_right=1`，三行Q分别能看到下标为`[1, 2, 3]`、`[2, 3, 4]`和`[3, 4]`的KV。Q和K均为0，每行内可见的KV权重相等。令`V[j] = j`，三行输出的期望值分别为`2.0`、`3.0`和`3.5`。

```python
import torch
import torch_npu
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

torch_npu.npu.set_device(0)
sq, skv, d = 3, 5, 128
q = torch.zeros(sq, 1, d).to(torch.float8_e4m3fn).npu()
k = torch.zeros(skv, 1, d).to(torch.float8_e4m3fn).npu()
v = torch.arange(skv, dtype=torch.float32).view(skv, 1, 1).repeat(1, 1, d).to(torch.float8_e4m3fn).npu()
q_descale = torch.ones(sq, 1, d // 64, 2).to(torch.float8_e8m0fnu).npu()
k_descale = torch.ones(skv, 1, d // 64, 2).to(torch.float8_e8m0fnu).npu()
v_descale = torch.ones((skv + 63) // 64, 1, d, 2).to(torch.float8_e8m0fnu).npu()
attn_mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), diagonal=1).npu()

params = dict(
    quant_mode=1, mask_mode=4, win_left=1, win_right=1,
    cu_seqlens_q=torch.tensor([0, sq], dtype=torch.int32, device="npu"),
    cu_seqlens_kv=torch.tensor([0, skv], dtype=torch.int32, device="npu"),
    max_seqlen_q=sq, max_seqlen_kv=skv,
    layout_q="TND", layout_q_descale="TND", layout_kv="TND", layout_out="TND",
)
metadata = quant_flash_attn_metadata(1, 1, d, **params)
out, _ = quant_flash_attn(
    q, k, v, q_descale, k_descale, v_descale,
    metadata=metadata, attn_mask=attn_mask, **params,
)
torch.testing.assert_close(out[:, 0, 0].float().cpu(), torch.tensor([2.0, 3.0, 3.5]))
```
<!-- end id40 -->

<!-- npu="A3,910b" id20 -->
### Atlas A2/A3 INT8 TND 示例

```python
import torch
import torch_npu
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

torch.npu.set_device(0)
q_heads, kv_heads, head_dim = 4, 2, 64
length = 128
cu = torch.tensor([0, length], device="npu", dtype=torch.int32)
q = torch.randint(-127, 128, (length, q_heads, head_dim), device="npu", dtype=torch.int8)
k = torch.randint(-127, 128, (length, kv_heads, head_dim), device="npu", dtype=torch.int8)
v = torch.randint(-127, 128, (length, kv_heads, head_dim), device="npu", dtype=torch.int8)
q_descale = torch.full((length, q_heads), 0.01, device="npu", dtype=torch.float32)
k_descale = torch.full((length, kv_heads), 0.01, device="npu", dtype=torch.float32)
v_descale = torch.full((kv_heads,), 0.01, device="npu", dtype=torch.float32)
p_scale = torch.tensor([127.0], device="npu", dtype=torch.float32)
options = dict(
    quant_mode=quant_flash_attn.QuantMode.A8C8_QK_INT8_PER_TOKEN_HEAD_V_INT8_PER_HEAD_P_INT8_PER_TENSOR_SOFTMAX_FP16,
    mask_mode=3,
    layout_q="TND", layout_kv="TND", layout_out="TND", layout_q_descale="TND",
    cu_seqlens_q=cu, cu_seqlens_kv=cu,
    max_seqlen_q=length, max_seqlen_kv=length,
)
metadata = quant_flash_attn_metadata(q_heads, kv_heads, head_dim, **options)
attn_out, softmax_lse = quant_flash_attn(
    q, k, v, q_descale, k_descale, v_descale,
    p_scale=p_scale, metadata=metadata, softmax_scale=head_dim ** -0.5, **options,
)
```

<!-- end id20 -->

<!-- npu="A3,910b" id22 -->
### Atlas A2/A3 INT8 分页 KV 示例

```python
import torch
import torch_npu
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

q_heads, kv_heads, head_dim, page_size = 8, 1, 128, 128
q = torch.randint(-127, 128, (1, q_heads, head_dim), device="npu", dtype=torch.int8)
k = torch.randint(-127, 128, (2, kv_heads, page_size, head_dim), device="npu", dtype=torch.int8)
v = torch.randint(-127, 128, (2, kv_heads, page_size, head_dim), device="npu", dtype=torch.int8)
q_descale = torch.full((q_heads, 1), 0.01, device="npu", dtype=torch.float32)  # NT
k_descale = torch.full((2, kv_heads, page_size), 0.01, device="npu", dtype=torch.float32)
v_descale = torch.full((kv_heads,), 0.01, device="npu", dtype=torch.float32)
p_scale = torch.tensor([127.0], device="npu", dtype=torch.float32)
block_table = torch.tensor([[0, 1]], device="npu", dtype=torch.int32)
cu_seqlens_q = torch.tensor([0, 1], device="npu", dtype=torch.int32)
seqused_kv = torch.tensor([2 * page_size], device="npu", dtype=torch.int32)

options = dict(
    quant_mode=12, mask_mode=0,
    cu_seqlens_q=cu_seqlens_q, seqused_kv=seqused_kv,
    max_seqlen_q=1, max_seqlen_kv=2 * page_size,
    layout_q="TND", layout_q_descale="NT", layout_kv="PA_BNBD", layout_out="TND",
)
metadata = quant_flash_attn_metadata(q_heads, kv_heads, head_dim, **options)
attn_out, softmax_lse = quant_flash_attn(
    q, k, v, q_descale, k_descale, v_descale,
    block_table=block_table, metadata=metadata,
    p_scale=p_scale, softmax_scale=head_dim ** -0.5,
    return_softmax_lse=True, **options,
)
```

<!-- end id22 -->
