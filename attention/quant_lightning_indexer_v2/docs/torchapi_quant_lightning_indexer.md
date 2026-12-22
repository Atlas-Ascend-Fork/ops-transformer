# quant\_lightning\_indexer

## 产品支持情况

<!-- npu="960" id10 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id10 -->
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
<!-- npu="310p" id8 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id8 -->
<!-- npu="910" id9 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id9 -->

## 功能说明

- **接口功能**：

  `quant_lightning_indexer_metadata`接口用于生成一个任务列表，包含每个AI Core的Attention计算任务的起止点的Batch、head、以及Q和K的分块的索引，供后续`quant_lightning_indexer`算子使用。

  `quant_lightning_indexer`接口基于一系列操作得到每一个token对应的top-k个位置。主要计算过程为：

  1. 将某个token对应的输入参数`query`（$Q_{index}^{Quant}\in\R^{g\times d}$）乘以给定上下文`key`（$K_{index}^{Quant}\in\R^{S_{k}\times d}$），得到相关性。
  2. 相关性结果与`query`和`key`对应的反量化系数`query_dequant_scale`（$Scale_Q$）和`key_dequant_scale`（$Scale_K^T$）相乘，通过激活函数$ReLU$过滤无效负相关信号后，得到当前Token与所有前序Token的相关性分数向量。
  3. 将其与权重系数`weights`（$W$）相乘后，沿g的方向，选取前$Top-k$个索引值得到输出$sparse\_indices$，并输出对应的$sparse\_values$，作为Attention的输入。

  本接口同时提供两级TopK候选源(source)模式。两级TopK候选源(source)模式在位置级TopK之外，按`candidate_block_size`将逻辑Key位置划分为块，根据块内可见token的最大分数选择候选块。可见前缀末尾不足整块时，优先保留该尾块。候选选择与位置级TopK共用相关性分数，不改变位置级TopK的定义。

  候选输出包括逻辑块索引`candidate_block_indices`和每行实际有效候选块数`candidate_block_length`，供`quant_sparse_lightning_indexer`使用。

  解码上下文并行（Decode Context Parallel，DCP）的使用要求见[约束说明](#约束说明)。

- **计算公式**：

  $$
  out = Top\text{-}k\left\{[1]_{1\times g}@\left[\left(W@[1]_{1\times S_{k}}\right)\odot ReLU\left(\left(Scale_Q@Scale_K^T\right)\odot\left(Q_{index}^{Quant}@{\left(K_{index}^{Quant}\right)}^T\right)\right)\right]\right\}
  $$

## 函数原型

调用quant_lightning_indexer接口之前，先调用前置接口quant_lightning_indexer_metadata，完成quant_lightning_indexer负载均衡的计算。

```python
cann_ops_transformer.quant_lightning_indexer_metadata(
  num_heads_q,
  num_heads_k,
  head_dim,
  topk,
  quant_mode,
  cu_seqlens_q=None,
  cu_seqlens_k=None,
  seqused_q=None,
  seqused_k=None,
  cmp_residual_k=None,
  batch_size=None,
  max_seqlen_q=None,
  max_seqlen_k=None,
  layout_q=None,
  layout_k=None,
  mask_mode=None,
  cmp_ratio=None,
  *,
  candidate_topk_blocks=...,
  candidate_block_size=...,
  causal_seqlens_kv_global=None,
  cp_world=None,
  cp_rank=None,
  cp_kv_cache_interleave_size=None,
) -> Tensor
```

```python
cann_ops_transformer.quant_lightning_indexer(
  query,
  key,
  weights,
  query_dequant_scale,
  key_dequant_scale,
  topk,
  quant_mode,
  *,
  cu_seqlens_q=None,
  cu_seqlens_k=None,
  seqused_q=None,
  seqused_k=None,
  cmp_residual_k=None,
  block_table=None,
  output_idx_offset=None,
  metadata=None,
  max_seqlen_q=-1,
  layout_q="BSND",
  layout_k="BSND",
  mask_mode=0,
  cmp_ratio=1,
  return_value=0,
  candidate_topk_blocks=...,
  candidate_block_size=...,
  causal_seqlens_kv_global=None,
  cp_world=None,
  cp_rank=None,
  cp_kv_cache_interleave_size=None,
) -> (Tensor, Tensor) 或 (Tensor, Tensor, Tensor, Tensor)
```

> **说明：** `candidate_topk_blocks`和`candidate_block_size`用于配置两级TopK候选源(source)模式，必须同时按关键字传入。未传入时返回2元组`(sparse_indices, sparse_values)`；同时传入时返回4元组`(sparse_indices, sparse_values, candidate_block_indices, candidate_block_length)`。两项为(2048,8)时开启候选选择，为(-1,-1)时关闭候选选择，后两个输出为空Tensor。`sparse_values`在`return_value`为1时返回与`sparse_indices`按槽位一一对应的分数，为0时返回空Tensor。metadata接口始终返回一个Tensor，候选参数须与计算接口一致。
>
> 原型中的`...`表示默认省略该参数。使用基础接口时，请同时省略两个候选参数，不要显式传入`None`或`...`。

## 参数说明

>**说明：**
>
> query、key、weights、query_dequant_scale、key_dequant_scale参数维度含义：b（batch）表示输入样本批量大小、q_s表示query的输入样本序列长度、k_s表示key的输入样本序列长度、q_n表示query的多头数、k_n表示key的多头数、d（head dim）表示注意力头的维度、q_t表示query的输入样本序列长度的累加和、k_t表示key的输入样本序列长度的累加和、block_num表示PagedAttention场景下的block总数、block_size表示PageAttention场景下每个block的token数、g表示GQA的group size（g = q_n / k_n）。参数query中的d和参数key中的d值相等，当前仅支持128。

### quant_lightning_indexer_metadata

基础接口与两级TopK候选源(source)模式共用下表。两级TopK候选源(source)模式的规格限制见[约束说明](#约束说明)。

| 参数名 | 参数类型 | <span style="display: inline-block; min-width: 80px; white-space: nowrap;">可选/必选</span> | 描述 | 数据类型 | 维度(shape) |
|--------|----------|-----------|------|----------|-------------|
| num_heads_q | int | 必选 | 表示query的head个数。 | int64 | - |
| num_heads_k | int | 必选 | 表示key的head个数，当前仅支持1。 | int64 | - |
| head_dim | int | 必选 | 表示注意力头的维度，当前仅支持128。 | int64 | - |
| topk | int | 必选 | 每个query token保留的Key索引数量，取值范围为[1, 8192]。 | int64 | - |
| quant_mode | int | 必选 | 量化模式。1（FP8）、2（INT8）、3（MXFP8）、4（HIFLOAT8）、5（MXFP4）、6（HIFLOAT4）、7（INT4）。 | int64 | - |
| cu_seqlens_q | Tensor | 可选 | 表示不同batch中query的有效Sequence Length的累加前缀和，仅layout_q为TND场景下必传，第一个值固定为0。数据格式为ND，支持非连续的Tensor。 | int32 | (b+1, ) |
| cu_seqlens_k | Tensor | 可选 | 表示不同batch中key的有效Sequence Length的累加前缀和，仅layout_k为TND场景下必传，第一个值固定为0。数据格式为ND，支持非连续的Tensor。 | int32 | (b+1, ) |
| seqused_q | Tensor | 可选 | 表示不同batch中query实际参与运算的Sequence Length。数据格式为ND，支持非连续的Tensor。 | int32 | (b, ) |
| seqused_k | Tensor | 可选 | 表示不同batch中key实际参与运算的Sequence Length。当layout_k为PA_BBND时，必须传入。数据格式为ND。 | int32 | (b, ) |
| cmp_residual_k | Tensor | 可选 | 表示不同batch中key压缩前Sequence Length除以cmp_ratio的余数，配合cmp_ratio实现key部分的mask和负载计算。cmp_ratio不为1且mask_mode为3场景下必传。需满足0 \<= cmp_residual_k\[i\] \< cmp_ratio。数据格式为ND，支持非连续的Tensor。 | int32 | (b, ) |
| batch_size | int | 可选 | 表示batch数量，默认值为None。 | int64 | - |
| max_seqlen_q | int | 可选 | 表示query的最长Sequence Length，-1表示任意可能长度，默认值为None。 | int64 | - |
| max_seqlen_k | int | 可选 | 表示key的最长Sequence Length，-1表示任意可能长度，默认值为None。 | int64 | - |
| layout_q | str | 可选 | 表示query的排列格式，支持BSND、TND，默认值为None。 | string | - |
| layout_k | str | 可选 | key的排布格式，默认值为None。支持BSND、TND和PA_BBND。 | string | - |
| mask_mode | int | 可选 | 表示sparse模式，0表示No mask，3表示rightDownCausal模式，默认值为None。 | int64 | - |
| cmp_ratio | int | 可选 | 取值为[1, 128]内的整数，1表示不压缩。默认值为None。 | int64 | - |
| candidate_topk_blocks | int | 可选 | 候选块数量。与candidate_block_size同时按关键字提供；两项均为-1时关闭候选选择，开启时仅支持2048。 | int64 | - |
| candidate_block_size | int | 可选 | 每个候选块包含的逻辑Key位置数。candidate_topk_blocks为-1时必须为-1，为2048时必须为8；与后续quant_sparse_lightning_indexer使用相同配置。 | int64 | - |
| causal_seqlens_kv_global | Tensor | 可选 | 每个请求的全局因果上界（不含上界），数据格式为ND。cp_world>1时必传，否则传None。 | int32 | (b,) |
| cp_world | int | 可选 | DCP通信组大小，大于1时启用DCP，默认值为None。 | int64 | - |
| cp_rank | int | 可选 | DCP组内编号，取值范围为[0, cp_world)，启用DCP时必传。 | int64 | - |
| cp_kv_cache_interleave_size | int | 可选 | KV缓存交错粒度，至少为1，启用DCP时必传。 | int64 | - |

<!-- npu="A3,910b" id20 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：基础模式下，`quant_mode`支持2（INT8）和7（INT4）。K支持TND和PA_BBND布局。topk支持[1, 2048]，压缩率支持1、2、4、8、16、32、64、128。num_heads_q为64时，K采用PA_BBND布局。DCP场景使用量化模式2。
<!-- end id20 -->
<!-- npu="950" id21 -->
- <term>Ascend 950PR&950DT系列产品</term>：`quant_mode`支持1至5。开启候选选择时，quant_mode取5，num_heads_q支持[1, 32]。DCP相关参数保持默认值。
<!-- end id21 -->
<!-- npu="960" id22 -->
- <term>Ascend 960DT系列产品</term>：`quant_mode`支持1至6。开启候选选择时，quant_mode取5，num_heads_q支持[1, 32]。DCP相关参数保持默认值。
<!-- end id22 -->

### quant_lightning_indexer

基础接口与两级TopK候选源(source)模式共用下表。两级TopK候选源(source)模式的规格限制见[约束说明](#约束说明)。

下表列出所有产品支持的参数取值和数据类型的并集。各产品的限制见表后说明。表中d为逻辑头维度。模式5、6、7的query和key每字节存储两个元素，实际末维为d/2。

| 参数名 | 参数类型 | <span style="display: inline-block; min-width: 80px; white-space: nowrap;">可选/必选</span> | 描述 | 数据类型 | 维度(shape) |
|--------|----------|-----------|------|----------|-------------|
| query | Tensor | 必选 | 公式中的量化输入$Q_{index}^{Quant}$。须为非空Tensor。数据格式为ND。 | int8、float8_e4m3fn、hifloat8、float4_e2m1、hifloat4、int4 | layout_q为BSND时shape为(b,q_s,q_n,d)；layout_q为TND时shape为(q_t,q_n,d) |
| key | Tensor | 必选 | 公式中的量化输入$K_{index}^{Quant}$。须为非空Tensor。数据格式为ND，仅PA_BBND场景下0轴支持非连续。PA_BBND场景下block_size取值为16的倍数，最大支持1024。 | int8、float8_e4m3fn、hifloat8、float4_e2m1、hifloat4、int4 | BSND为(b,k_s,k_n,d)，TND为(k_t,k_n,d)，PA_BBND为(block_num,block_size,k_n,d)。 |
| weights | Tensor | 必选 | 公式中的权重系数$W$。须为非空Tensor。数据格式为ND。 | float16、float32 | layout_q为BSND时shape为(b,q_s,q_n)；layout_q为TND时shape为(q_t,q_n) |
| query_dequant_scale | Tensor | 必选 | 公式中的$Scale_Q$，表示Index query的反量化系数。须为非空Tensor。数据格式为ND。 | float16、float32、float8_e8m0 | 模式1、2、7与query的shape去掉末维后相同。模式4为(1,)。模式3、5将末维替换为(d/64, 2)，模式6替换为d/64。 |
| key_dequant_scale | Tensor | 必选 | 公式中的$Scale_K$，表示Index key的反量化系数。须为非空Tensor。数据格式为ND，仅PA_BBND场景下0轴支持非连续。 | float16、float32、float8_e8m0 | 模式1、2、7与key的shape去掉末维后相同。模式4为(1,)。模式3、5将末维替换为(d/64, 2)，模式6替换为d/64。 |
| topk | int | 必选 | 每个query token保留的Key索引数量，取值范围为[1, 8192]。 | int64 | - |
| quant_mode | int | 必选 | 量化模式。1（FP8）、2（INT8）、3（MXFP8）、4（HIFLOAT8）、5（MXFP4）、6（HIFLOAT4）、7（INT4）。 | int64 | - |
| cu_seqlens_q | Tensor | 可选 | 当前batch及前序batch中query的有效token数的累加和，后一个元素的值必须大于等于前一个元素的值。仅layout_q为TND场景下必传，第一个值固定为0。数据格式为ND。 | int32 | (b+1,) |
| cu_seqlens_k | Tensor | 可选 | 当前batch及前序batch中key的有效token数的累加和，后一个元素的值必须大于等于前一个元素的值。仅layout_k为TND场景下必传，第一个值固定为0。数据格式为ND。 | int32 | (b+1,) |
| seqused_q | Tensor | 可选 | 不同batch中query的真实使用长度，每个batch的有效token数不超过query中的维度S大小且不小于0。数据格式为ND。 | int32 | (b,) |
| seqused_k | Tensor | 可选 | 不同batch中key的真实使用长度，每个batch的有效token数不超过key中的维度S大小且不小于0。数据格式为ND。layout_k为PA_BBND时必须传入。 | int32 | (b,) |
| cmp_residual_k | Tensor | 可选 | 表示key压缩前token数量除以cmp_ratio的余数，需满足0 \<= cmp_residual_k\[i\] \< cmp_ratio。需要在mask_mode等于3、cmp_ratio不等于1的场景下使用。数据格式为ND。 | int32 | (b,) |
| block_table | Tensor | 可选 | 表示PagedAttention中KV存储使用的block映射表。须为非空Tensor。layout_k为PA_BBND时必须传入。数据格式为ND。 | int32 | (b, k_s_max/block_size) |
| output_idx_offset | Tensor | 可选 | 输出索引的偏移量，数据格式为ND。偏移量必须非负，偏移后的索引不能超过INT32的最大值。 | int32 | BSND为(b, q_s, k_n)，TND为(q_t, k_n)。 |
| metadata | Tensor | 可选 | 接口默认值为None，执行时必须传入quant_lightning_indexer_metadata生成的非空分核信息。数据格式为ND。 | int32 | `(ceil(8 * (aic_num + aiv_num) / 1024) * 1024,)` |
| max_seqlen_q | int | 可选 | query的最大序列长度。-1表示任意可能长度，默认值为-1。 | int64 | - |
| layout_q | str | 可选 | 用于标识输入query的数据排布格式，支持BSND、TND，默认值为BSND。 | string | - |
| layout_k | str | 可选 | key的排布格式，默认值为BSND。支持BSND、TND和PA_BBND。 | string | - |
| mask_mode | int | 可选 | 表示mask的模式，0代表defaultMask模式，3代表rightDownCausal模式，默认值为0。 | int64 | - |
| cmp_ratio | int | 可选 | 取值为[1, 128]内的整数，1表示不压缩。默认值为1。 | int64 | - |
| return_value | int | 可选 | 0表示不返回分数，1表示返回分数。默认值为0。 | int64 | - |
| candidate_topk_blocks | int | 可选 | 候选块数量。与candidate_block_size同时按关键字提供；两项均为-1时关闭候选选择，开启时仅支持2048。 | int64 | - |
| candidate_block_size | int | 可选 | 每个候选块包含的逻辑Key位置数。candidate_topk_blocks为-1时必须为-1，为2048时必须为8；与后续quant_sparse_lightning_indexer使用相同配置。 | int64 | - |
| causal_seqlens_kv_global | Tensor | 可选 | 每个请求的全局因果上界（不含上界），数据格式为ND。cp_world>1时必传，否则传None。 | int32 | (b,) |
| cp_world | int | 可选 | DCP通信组大小，大于1时启用DCP，默认值为None。 | int64 | - |
| cp_rank | int | 可选 | DCP组内编号，取值范围为[0, cp_world)，启用DCP时必传。 | int64 | - |
| cp_kv_cache_interleave_size | int | 可选 | KV缓存交错粒度，至少为1，启用DCP时必传。 | int64 | - |

<!-- npu="A3,910b" id23 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：基础模式下，`quant_mode`支持2（INT8）和7（INT4）。K支持TND和PA_BBND布局。topk支持[1, 2048]，压缩率支持1、2、4、8、16、32、64、128。请显式指定layout_k。num_heads_q为64或开启候选选择时，layout_k取PA_BBND。output_idx_offset保持默认值None。基础模式和候选模式下，return_value取0。DCP模式下，quant_mode取2、return_value取1。
<!-- end id23 -->
<!-- npu="950" id24 -->
- <term>Ascend 950PR&950DT系列产品</term>：`quant_mode`支持1至5。开启候选选择时，quant_mode取5，num_heads_q支持[1, 32]。DCP相关参数保持默认值。
<!-- end id24 -->
<!-- npu="960" id25 -->
- <term>Ascend 960DT系列产品</term>：`quant_mode`支持1至6。开启候选选择时，quant_mode取5，num_heads_q支持[1, 32]。DCP相关参数保持默认值。
<!-- end id25 -->

## 返回值说明

### quant_lightning_indexer_metadata

| 参数名 | 参数类型 | <span style="display: inline-block; min-width: 80px; white-space: nowrap;">可选/必选</span> | 描述 | 数据类型 | 维度(shape) |
|--------|----------|-----------|------|----------|-------------|
| metadata | Tensor | 必选 | 每个AI Core计算任务的分核信息。数据格式为ND，使用连续存储。 | int32 | `(ceil(8 * (aic_num + aiv_num) / 1024) * 1024,)` |

### quant_lightning_indexer

未提供候选参数时，返回两个Tensor：`(sparse_indices, sparse_values)`。

| 参数名 | 参数类型 | <span style="display: inline-block; min-width: 80px; white-space: nowrap;">可选/必选</span> | 描述 | 数据类型 | 维度(shape) |
|--------|----------|-----------|------|----------|-------------|
| sparse_indices | Tensor | 必选 | 位置级TopK的索引输出，无效部分填-1。数据格式为ND。 | int32 | layout_q为BSND时为(b,q_s,k_n,topk)；layout_q为TND时为(q_t,k_n,topk) |
| sparse_values | Tensor | 可选 | 与sparse_indices对应的分数，无效部分填-inf。数据格式为ND。 | bfloat16 | return_value为1时与sparse_indices相同，为0时为(0,)。 |

<!-- npu="A3,910b" id26 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：基础模式下，sparse_values为空Tensor。DCP模式下，sparse_values返回分数，shape与sparse_indices相同。
<!-- end id26 -->

同时提供两个候选参数时，返回四个Tensor：`(sparse_indices, sparse_values, candidate_block_indices, candidate_block_length)`。

| 参数名 | 参数类型 | <span style="display: inline-block; min-width: 80px; white-space: nowrap;">可选/必选</span> | 描述 | 数据类型 | 维度(shape) |
|--------|----------|-----------|------|----------|-------------|
| sparse_indices | Tensor | 必选 | 位置级TopK的索引输出，候选选择不改变其定义，无效部分填-1。 | int32 | layout_q为BSND时为(b,q_s,k_n,topk)；layout_q为TND时为(q_t,k_n,topk) |
| sparse_values | Tensor | 可选 | 与sparse_indices对应的分数，无效部分填-inf。数据格式为ND。 | bfloat16 | return_value为1时与sparse_indices相同，为0时为(0,)。 |
| candidate_block_indices | Tensor | 必选 | 候选逻辑块号。每行前candidate_block_length个槽位为有效候选，其余槽位填-1；关闭候选选择时返回空Tensor。 | int32 | 开启且layout_q为BSND时为(b,q_s,k_n,candidate_topk_blocks)，layout_q为TND时为(q_t,k_n,candidate_topk_blocks)；关闭时为(0,) |
| candidate_block_length | Tensor | 必选 | 每行实际有效候选块数，范围为[0,candidate_topk_blocks]；关闭候选选择时返回空Tensor。 | int32 | 开启且layout_q为BSND时为(b,q_s,k_n)，layout_q为TND时为(q_t,k_n)；关闭时为(0,) |

<!-- npu="A3,910b" id27 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：返回四个Tensor时，return_value取0，sparse_values为空Tensor。
<!-- end id27 -->

## 约束说明

- 该接口支持推理场景下使用。
- 该接口支持单算子模式和TorchAir（aclgraph）图模式调用。
- `metadata`标为可选仅表示Python函数签名提供了默认值`None`。调用时必须使用与本次计算参数匹配的`quant_lightning_indexer_metadata`输出。
- mask_mode所表示的mask模式的详细介绍见[sparse_mode参数说明](../../../docs/zh/context/sparse_mode_introduction.md)。
- 该接口的TopK排序过程对NaN排序是未定义行为。
- cmp_residual_k仅在cmp_ratio > 1且mask_mode = 3时使用，此时必须传入。

<!-- npu="A3,910b" id7 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：
  - topk取值范围当前仅支持[1, 2048]。
  - num_heads_q支持[1, 64]，num_heads_k仅支持1。
  - 基础模式支持`quant_mode=2`（INT8逐token逐头量化）和`quant_mode=7`（INT4逐token逐头量化）。
  - 模式2下，query和key使用int8。模式7下，query和key的逻辑头维度d为128，实际末维为64。每个`torch.uint8`以补码存储两个有符号INT4元素，低4位对应偶数下标。反量化系数的shape与模式2一致。
  - query_dequant_scale和key_dequant_scale的数据类型均为float16。
  - weights的数据类型为float16。
  - layout_k支持PA_BBND、TND：num_heads_q为64时仅支持PA_BBND；其余值PA_BBND与TND均可。PA_BBND需传入block_table与seqused_k；TND需传入cu_seqlens_k。请显式指定layout_k。
  - cmp_ratio仅支持2的幂次方值：1/2/4/8/16/32/64/128。
  - 非DCP场景下，`return_value`仅支持0，`sparse_values`的shape为(0,)。
  - `cp_world > 1`时启用DCP。此时layout_q为TND，layout_k为PA_BBND，mask_mode为3，cmp_ratio为1，quant_mode为2，关闭候选选择，output_idx_offset保持默认值None。必须设置return_value为1，sparse_values与sparse_indices的shape相同，无效部分填-inf。
  - 启用DCP时必须传入causal_seqlens_kv_global、cp_rank和cp_kv_cache_interleave_size。cp_rank须在[0, cp_world)内，cp_kv_cache_interleave_size至少为1。未启用DCP时，相关参数保持默认值。
  - 开启两级TopK候选源模式时，`candidate_topk_blocks`设为2048，`candidate_block_size`设为8，`layout_k`仅支持PA_BBND。
<!-- end id7 -->
<!-- npu="950,960" id5 -->
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：
  - topk取值范围当前仅支持[1, 8192]。
  - 支持num_heads_q = 1~64、q_n = 1~64。
  - layout_k支持BSND、TND和PA_BBND。非PA_BBND场景下，layout_q和layout_k必须一致。layout_k默认值为BSND，此时key的shape为(b, k_s, k_n, d)。
  - `return_value`为1时，`sparse_values`与`sparse_indices`的shape相同，无效部分填-inf。为0时，`sparse_values`的shape为(0,)。
  - DCP相关参数保持默认值。
  - cmp_ratio支持[1, 128]。
  - `output_idx_offset`的shape在layout_q为BSND时为(b, q_s, k_n)，在TND时为(q_t, k_n)。偏移量必须非负，偏移后的索引不能超过INT32的最大值。
  - 当layout_q为TND时，必须传入cu_seqlens_q，如果也传入seqused_q，应保证由seqused_q传入的各个batch的query长度不超过根据cu_seqlens_q计算出的各个batch的query序列长度。当某个batch由seqused_q传入的query序列长度seqlen1小于由cu_seqlens_q计算出的query长度seqlen2时，会启用TND Padding功能，将该batch的seqlen2与seqlen1的差值部分的query输出的sparse_indices和sparse_values全部置为无效值。部分长序列场景下，如果需要填充的无效数据过多，由于硬件限制可能会导致AI Core执行超时，可以通过(seqlen2 - seqlen1) * topk来计算需要填充的数据量，建议将这个数据量控制在4亿以内。
  - 参数metadata必须传入，shape为`(ceil(8 * (aic_num + aiv_num) / 1024) * 1024,)`，其中aic_num和aiv_num从当前设备获取。
  - `quant_mode`支持1（FP8逐token逐头量化）、2（INT8逐token逐头量化）、3（MXFP8）、4（HIFLOAT8逐张量量化）和5（MXFP4）。
  - query、key在quant_mode为1/3时支持float8_e4m3fn，quant_mode为4时支持HIFLOAT8，quant_mode为5时支持float4_e2m1，quant_mode为2时支持INT8。
  - query_dequant_scale和key_dequant_scale在quant_mode为3/5时支持float8_e8m0，quant_mode为1/4时支持FLOAT32，quant_mode为2时支持FLOAT16。
  - 模式1的反量化系数shape与模式2一致。模式3和5分别保留query和key的前缀维度，将末维替换为(d/64, 2)。模式4的两个反量化系数shape均为(1,)。
  - weights在quant_mode为2时支持FLOAT16，quant_mode为1/3/4/5时支持FLOAT32。
  - 两级TopK候选源(source)模式在本系列产品上支持开启：`quant_lightning_indexer`同时传入`candidate_topk_blocks=2048`和`candidate_block_size=8`即开启（返回4元组）；开启时quant_mode必须为5，num_heads_q仅支持[1, 32]，topk支持[1, 8192]，return_value值域为{0,1}，为1时sparse_values输出位置级TopK真实分数；未传入候选参数时行为与既有版本完全一致（返回2元组）。
<!-- end id5 -->
<!-- npu="960" id12 -->
- <term>Ascend 960DT系列产品</term>：
  - `quant_mode`额外支持6（qk: HIFLOAT4, scale: FLOAT32）。weights为FLOAT32。
  - 模式6下，query和key的逻辑头维度d为128，每个`torch.uint8`存储两个HIFLOAT4元素，实际末维为d/2，即64。query_dequant_scale和key_dequant_scale分别保留query和key的前缀维度，末维为d/64，即2。
  - query_dequant_scale和key_dequant_scale均使用已编码的32位数据。对打包后的`torch.uint32`张量使用`view(torch.float32)`保留原始位模式。使用`to(torch.float32)`进行数值转换会改变编码。
<!-- end id12 -->

### 特性参数组

|      特性参数组      |     参数字段名称     |
| :-------------------: | :-------------------: |
|      公共参数组      | query、key、weights、query_dequant_scale、key_dequant_scale、metadata、output_idx_offset、topk、quant_mode、layout_q、layout_k、sparse_indices、sparse_values |
|      Mask参数组      | mask_mode |
|   SeqLens参数组   | cu_seqlens_q、cu_seqlens_k、seqused_q、seqused_k、max_seqlen_q |
|   稀疏压缩参数组    | cmp_ratio、cmp_residual_k |
| Paged Attention参数组 | block_table |
| 两级TopK候选源(source)模式参数组 | candidate_topk_blocks、candidate_block_size、candidate_block_indices、candidate_block_length |
| DCP参数组 | causal_seqlens_kv_global、cp_world、cp_rank、cp_kv_cache_interleave_size |

### 基准信息说明

#### 公共参数组

- 入参为空的场景处理：

  - 空Tensor指必选输入和输出的shape size为0，即有任意轴为0。
  - 触发空tensor的用例将全部拦截报错。

- query、key、sparse_indices、sparse_values校验（d为逻辑头维度）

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
        <td>query</td>
        <td>
            <ul>
                <li>tensor_type与quant_mode匹配</li>
                <li>BSND -> (b, q_s, q_n, d)</li>
                <li>TND -> (q_t, q_n, d)</li>
            </ul>
        </td>
        <td rowspan="4">
            必须存在
        </td>
        <td rowspan="4">
            <ul>
                <li>query、key的数据类型需相同</li>
                <li>Layout校验规则见layout匹配关系表</li>
            </ul>
        </td>
        <td rowspan="4">
            轴校验：
            <ul>
                <li>65536 > b > 0</li>
                <li>q_t > 0</li>
                <li>k_t > 0</li>
                <li>q_n > 0</li>
                <li>k_n = 1</li>
                <li>q_s > 0</li>
                <li>k_s > 0</li>
                <li>d = 128</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>key</td>
        <td rowspan="1">
            <ul>
                <li>tensor_type与quant_mode匹配</li>
                <li>BSND -> (b, k_s, k_n, d)</li>
                <li>TND -> (k_t, k_n, d)</li>
                <li>PA_BBND -> (num_blocks, block_size, k_n, d)</li>
                <li>1024 >= block_size >= 16, block_size % 16 == 0</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>sparse_indices</td>
        <td rowspan="1">
            <ul>
                <li>tensor_type支持INT32</li>
                <li>layout_q为BSND时，sparse_indices的shape为(b, q_s, k_n, topk)</li>
                <li>layout_q为TND时，sparse_indices的shape为(q_t, k_n, topk)</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>sparse_values</td>
        <td rowspan="1">BFLOAT16。return_value为1时shape与sparse_indices相同，为0时为(0,)。</td>
    </tr>
</tbody>
</table>

layout匹配关系表：
<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 247px">
<col style="width: 132px">
<col style="width: 232px">
<col style="width: 293px">
<col style="width: 185px">
<col style="width: 119px">
<col style="width: 272px">
<col style="width: 145px">
</colgroup>
<thead>
<tr>
    <th>layout_q</th>
    <th>layout_k</th>
    <th>layout_out</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>BSND</td>
        <td>
          <li>BSND</li>
          <li>PA_BBND</li>
        </td>
        <td>BSND</td>
    </tr>
    <tr>
        <td>TND</td>
        <td>
          <li>TND</li>
          <li>PA_BBND</li>
        </td>
        <td>TND</td>
    </tr>
</tbody>
</table>

<!-- npu="A3,910b" id13 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：layout_k支持TND和PA_BBND。num_heads_q为64时，layout_k取PA_BBND。
<!-- end id13 -->

metadata校验：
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
            <td>metadata</td>
            <td>
                <ul>
                    <li>tensor_type仅支持INT32</li>
                    <li>shape由quant_lightning_indexer_metadata动态计算</li>
                    <li>执行时必须传入与本次计算参数匹配的metadata</li>
                </ul>
            </td>
            <td>可选参数</td>
            <td>无</td>
            <td>传入时需与quant_lightning_indexer_metadata生成的结果一致</td>
        </tr>
    </tbody>
</table>

mask_mode参数解释：
<ul>
    <li>mask_mode=0，defaultMask模式（默认值）</li>
    <li>mask_mode=3，Causal模式</li>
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
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>mask_mode</td>
            <td>
                <ul>
                    <li>data_type支持INT</li>
                    <li>支持输入范围仅为0、3，默认值为0</li>
                </ul>
            </td>
            <td>
                可选输入，如果不传该参数，默认值为0
            </td>
        </tr>
    </tbody>
</table>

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
                    <li>tensor_shape为(b,)</li>
                    <li>仅支持非负整数</li>
                    <li>seqused_q中的值需小于等于q_s</li>
                    <li>seqused_k中的值需小于等于k_s</li>
                </ul>
            </td>
            <td rowspan="2">可选参数。layout_k为PA_BBND时必须传入seqused_k。</td>
            <td rowspan="5">无</td>
            <td rowspan="5">无</td>
        </tr>
        <tr>
            <td>seqused_k</td>
        </tr>
        <tr>
            <td>cu_seqlens_q</td>
            <td>
                <ul>
                    <li>tensor_type支持INT32</li>
                    <li>tensor_shape为(b+1,)</li>
                    <li>值仅支持非负整数</li>
                    <li>其值应非递减（大于等于前一个值）排列，第一个元素为0且最后一个元素等于q_t</li>
                </ul>
            </td>
            <td>
                <ul>
                    <li>仅适用于layout_q为TND的场景，此时必须传入</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>cu_seqlens_k</td>
            <td>
                <ul>
                    <li>tensor_type支持INT32</li>
                    <li>tensor_shape为(b+1,)</li>
                    <li>值仅支持非负整数</li>
                    <li>其值应非递减（大于等于前一个值）排列，第一个元素为0且最后一个元素等于k_t</li>
                </ul>
            </td>
            <td>
                <ul>
                    <li>仅适用于layout_k为TND的场景，此时必须传入</li>
                </ul>
            </td>
        </tr>
        <tr>
            <td>max_seqlen_q</td>
            <td>
                <ul>
                    <li>data_type支持INT</li>
                    <li>取值应大于等于-1</li>
                    <li>默认值为-1</li>
                </ul>
            </td>
            <td>
                <ul>
                    <li>无</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

<!-- npu="A3,910b" id15 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：layout_q为TND时，按cu_seqlens_q指定的全长计算，seqused_q保持默认值None。layout_k为TND时，按cu_seqlens_k指定的长度计算，seqused_k保持默认值None。
<!-- end id15 -->
<!-- npu="950,960" id16 -->
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：seqused_q可选。layout_k为TND或BSND时，seqused_k可选。
<!-- end id16 -->

#### Paged Attention参数组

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
                    <li>tensor_shape为(b, max_num_blocks_per_seq)</li>
                    <li>有效块索引为非负整数，且小于key的物理块数。</li>
                </ul>
            </td>
            <td>可选参数</td>
            <td>无</td>
            <td>
                <ul>
                    <li>PagedAttention开启情况下，必须传入seqused_k</li>
                    <li>PagedAttention开启情况下，block_table必须不为空</li>
                </ul>
            </td>
        </tr>
    </tbody>
</table>

## 确定性计算

默认支持确定性计算。

## 调用示例

<!-- npu="A3,910b" id30 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：使用INT8量化（`quant_mode=2`），关闭候选选择。

  单算子模式

  ```python
  import torch
  import torch_npu
  from cann_ops_transformer.ops import quant_lightning_indexer, quant_lightning_indexer_metadata

  B = 2
  S1 = 64
  N1 = 32
  N2 = 1
  D = 128
  blockNum = 128
  blockSize = 128
  topk = 32

  # 构造输入
  query = torch.randint(-8, 8, (B * S1, N1, D), dtype=torch.int8).npu()
  key = torch.randint(-8, 8, (blockNum, blockSize, N2, D), dtype=torch.int8).npu()
  weights = torch.randn(B * S1, N1, dtype=torch.float16).npu()
  query_dequant_scale = torch.ones((B * S1, N1), dtype=torch.float16).npu()
  key_dequant_scale = torch.ones((blockNum, blockSize, N2), dtype=torch.float16).npu()
  block_table = torch.arange(blockNum, dtype=torch.int32).repeat(B, 1).npu()
  seqused_k = torch.full((B,), blockNum * blockSize, dtype=torch.int32).npu()
  cu_seqlens_q = torch.arange(0, (B + 1) * S1, S1, dtype=torch.int32).npu()

  # 生成metadata
  metadata = quant_lightning_indexer_metadata(
      num_heads_q=N1,
      num_heads_k=N2,
      head_dim=D,
      topk=topk,
      quant_mode=2,
      cu_seqlens_q=cu_seqlens_q,
      seqused_k=seqused_k,
      batch_size=B,
      max_seqlen_q=S1,
      max_seqlen_k=blockNum * blockSize,
      layout_q="TND",
      layout_k="PA_BBND",
      mask_mode=0,
      cmp_ratio=1,
  )

  # 执行quant_lightning_indexer
  sparse_indices, sparse_values = quant_lightning_indexer(
      query, key, weights, query_dequant_scale, key_dequant_scale,
      topk=topk,
      quant_mode=2,
      block_table=block_table,
      metadata=metadata,
      cu_seqlens_q=cu_seqlens_q,
      seqused_k=seqused_k,
      max_seqlen_q=-1,
      layout_q="TND",
      layout_k="PA_BBND",
      mask_mode=0,
      cmp_ratio=1,
      return_value=0,
  )
  print(f"sparse_indices shape: {sparse_indices.shape}")
  print(f"sparse_values shape: {sparse_values.shape}")
  ```

  TorchAir图模式

  ```python
  import torch
  import torch_npu
  import torchair
  from cann_ops_transformer.ops import quant_lightning_indexer, quant_lightning_indexer_metadata

  B = 2
  S1 = 64
  S2 = 128
  N1 = 32
  N2 = 1
  D = 128
  topk = 32

  query = torch.randint(-8, 8, (B * S1, N1, D), dtype=torch.int8).npu()
  key = torch.randint(-8, 8, (B * S2, N2, D), dtype=torch.int8).npu()
  weights = torch.randn(B * S1, N1, dtype=torch.float16).npu()
  query_dequant_scale = torch.ones((B * S1, N1), dtype=torch.float16).npu()
  key_dequant_scale = torch.ones((B * S2, N2), dtype=torch.float16).npu()
  cu_seqlens_q = torch.arange(0, (B + 1) * S1, S1, dtype=torch.int32).npu()
  cu_seqlens_k = torch.arange(0, (B + 1) * S2, S2, dtype=torch.int32).npu()

  class QuantLightningIndexerNetwork(torch.nn.Module):
      def __init__(self):
          super(QuantLightningIndexerNetwork, self).__init__()

      def forward(self, query, key, weights, query_dequant_scale, key_dequant_scale, cu_seqlens_q, cu_seqlens_k):
          metadata = torch.ops.cann_ops_transformer.quant_lightning_indexer_metadata(
              num_heads_q=N1,
              num_heads_k=N2,
              head_dim=D,
              topk=topk,
              quant_mode=2,
              cu_seqlens_q=cu_seqlens_q,
              cu_seqlens_k=cu_seqlens_k,
              batch_size=B,
              max_seqlen_q=S1,
              max_seqlen_k=S2,
              layout_q="TND",
              layout_k="TND",
              mask_mode=0,
              cmp_ratio=1,
          )

          return torch.ops.cann_ops_transformer.quant_lightning_indexer(
              query, key, weights, query_dequant_scale, key_dequant_scale,
              topk=topk,
              quant_mode=2,
              cu_seqlens_q=cu_seqlens_q,
              cu_seqlens_k=cu_seqlens_k,
              metadata=metadata,
              max_seqlen_q=-1,
              layout_q="TND",
              layout_k="TND",
              mask_mode=0,
              cmp_ratio=1,
              return_value=0,
          )

  from torchair.configs.compiler_config import CompilerConfig
  config = CompilerConfig()
  config.mode = "reduce-overhead"
  npu_backend = torchair.get_npu_backend(compiler_config=config)
  torch._dynamo.reset()
  npu_mode = torch.compile(QuantLightningIndexerNetwork(), fullgraph=True, backend=npu_backend, dynamic=False)
  sparse_indices, sparse_values = npu_mode(query, key, weights, query_dequant_scale, key_dequant_scale, cu_seqlens_q, cu_seqlens_k)
  print(f"sparse_indices shape: {sparse_indices.shape}")
  print(f"sparse_values shape: {sparse_values.shape}")
  ```
<!-- end id30 -->

<!-- npu="950,960" id31 -->
- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：使用MXFP4量化（`quant_mode=5`），开启候选选择。

  单算子模式

  ```python
  import torch
  import torch_npu
  from cann_ops_transformer.ops import quant_lightning_indexer, quant_lightning_indexer_metadata

  B = 2
  S1 = 64
  N1 = 32
  N2 = 1
  D = 128
  blockNum = 128
  blockSize = 128
  topk = 32

  # 构造输入
  query = torch.randint(0, 256, (B * S1, N1, D // 2), dtype=torch.uint8).npu()
  key = torch.randint(0, 256, (blockNum, blockSize, N2, D // 2), dtype=torch.uint8).npu()
  weights = torch.randn(B * S1, N1).npu()
  query_dequant_scale = torch.full((B * S1, N1, 2, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
  key_dequant_scale = torch.full((blockNum, blockSize, N2, 2, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
  block_table = torch.arange(blockNum, dtype=torch.int32).repeat(B, 1).npu()
  seqused_k = torch.full((B,), blockNum * blockSize, dtype=torch.int32).npu()
  cu_seqlens_q = torch.arange(0, (B + 1) * S1, S1, dtype=torch.int32).npu()

  # 生成metadata
  metadata = quant_lightning_indexer_metadata(
      num_heads_q=N1,
      num_heads_k=N2,
      head_dim=D,
      topk=topk,
      quant_mode=5,
      cu_seqlens_q=cu_seqlens_q,
      seqused_k=seqused_k,
      batch_size=B,
      max_seqlen_q=S1,
      max_seqlen_k=blockNum * blockSize,
      layout_q="TND",
      layout_k="PA_BBND",
      mask_mode=0,
      cmp_ratio=1,
      candidate_topk_blocks=2048,
      candidate_block_size=8
  )

  # 执行quant_lightning_indexer
  sparse_indices, sparse_values, candidate_block_indices, candidate_block_length = quant_lightning_indexer(
      query, key, weights, query_dequant_scale, key_dequant_scale,
      topk=topk,
      quant_mode=5,
      block_table=block_table,
      metadata=metadata,
      cu_seqlens_q=cu_seqlens_q,
      seqused_k=seqused_k,
      max_seqlen_q=-1,
      layout_q="TND",
      layout_k="PA_BBND",
      mask_mode=0,
      cmp_ratio=1,
      return_value=1,
      candidate_topk_blocks=2048,
      candidate_block_size=8
  )
  print(f"sparse_indices shape: {sparse_indices.shape}")
  print(f"sparse_values shape: {sparse_values.shape}")
  print(f"candidate_block_indices shape: {candidate_block_indices.shape}")
  print(f"candidate_block_length shape: {candidate_block_length.shape}")
  ```

  TorchAir图模式

  ```python
  import torch
  import torch_npu
  import torchair
  from cann_ops_transformer.ops import quant_lightning_indexer, quant_lightning_indexer_metadata

  B = 2
  S1 = 64
  S2 = 128
  N1 = 32
  N2 = 1
  D = 128
  topk = 32

  query = torch.randint(0, 256, (B * S1, N1, D // 2), dtype=torch.uint8).npu()
  key = torch.randint(0, 256, (B * S2, N2, D // 2), dtype=torch.uint8).npu()
  weights = torch.randn(B * S1, N1).npu()
  query_dequant_scale = torch.full((B * S1, N1, 2, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
  key_dequant_scale = torch.full((B * S2, N2, 2, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
  cu_seqlens_q = torch.arange(0, (B + 1) * S1, S1, dtype=torch.int32).npu()
  cu_seqlens_k = torch.arange(0, (B + 1) * S2, S2, dtype=torch.int32).npu()

  class QuantLightningIndexerNetwork(torch.nn.Module):
      def __init__(self):
          super(QuantLightningIndexerNetwork, self).__init__()

      def forward(self, query, key, weights, query_dequant_scale, key_dequant_scale, cu_seqlens_q, cu_seqlens_k):
          metadata = torch.ops.cann_ops_transformer.quant_lightning_indexer_metadata(
              num_heads_q=N1,
              num_heads_k=N2,
              head_dim=D,
              topk=topk,
              quant_mode=5,
              cu_seqlens_q=cu_seqlens_q,
              cu_seqlens_k=cu_seqlens_k,
              batch_size=None,
              max_seqlen_q=S1,
              max_seqlen_k=S2,
              layout_q="TND",
              layout_k="TND",
              mask_mode=0,
              cmp_ratio=1,
              candidate_topk_blocks=2048,
              candidate_block_size=8
          )

          return torch.ops.cann_ops_transformer.quant_lightning_indexer(
              query, key, weights, query_dequant_scale, key_dequant_scale,
              topk=topk,
              quant_mode=5,
              cu_seqlens_q=cu_seqlens_q,
              cu_seqlens_k=cu_seqlens_k,
              metadata=metadata,
              max_seqlen_q=-1,
              layout_q="TND",
              layout_k="TND",
              mask_mode=0,
              cmp_ratio=1,
              return_value=1,
              candidate_topk_blocks=2048,
              candidate_block_size=8
          )

  from torchair.configs.compiler_config import CompilerConfig
  config = CompilerConfig()
  config.mode = "reduce-overhead"
  npu_backend = torchair.get_npu_backend(compiler_config=config)
  torch._dynamo.reset()
  npu_mode = torch.compile(QuantLightningIndexerNetwork(), fullgraph=True, backend=npu_backend, dynamic=False)
  sparse_indices, sparse_values, candidate_block_indices, candidate_block_length = npu_mode(query, key, weights, query_dequant_scale, key_dequant_scale, cu_seqlens_q, cu_seqlens_k)
  print(f"sparse_indices shape: {sparse_indices.shape}")
  print(f"sparse_values shape: {sparse_values.shape}")
  print(f"candidate_block_indices shape: {candidate_block_indices.shape}")
  print(f"candidate_block_length shape: {candidate_block_length.shape}")
  ```
<!-- end id31 -->
