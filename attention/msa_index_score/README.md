# MsaIndexScore

## 产品支持情况

| 产品 | 是否支持 |
| :-- | :--: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- **算子功能**：计算MSA（MiniMax Sparse Attention）Index Branch的block score。对每个query token与每个KV sparse block，取该block内因果可见token的$Q_{idx}$与$K_{idx}$做matmul，再按block做Maxpool，得到逐block的重要性分数。`return_choice`为0时只输出score。为1或2时，在max之后做TopK：入选按分数从高到低，分数相同则列号更小者优先；块长 128 时按列号升序写出。块长 16 时先跨 head 归约，再选择可见块，最大入选块号放在最后一个有效槽。Prefill与Decode共用本接口。

- **计算公式**：

    $$
    score = Maxpool[(scale \cdot) Q_{idx}@K_{idx}^{T} + atten\_mask] + local\_mask
    $$

    非量化时没有$scale$。`sparse_mode=3`时$atten\_mask$为右下因果；`sparse_mode=0`时不叠加。$local\_mask$由`start_loc`、`init_blocks`、`local_blocks`生成，对强制保留的block写入高分。

    `return_choice=0`时只输出上面的`score`。`return_choice`为1或2且块长为128时，对每个$(h,t)$在有效列上继续取TopK。`sparse_mode=3`时$visibleEnd=\mathrm{clamp}(kv-q+t_{off}+1,0,kv)$，`sparse_mode=0`时$visibleEnd=kv$。$BlockCap$在PageAttention下取`block_table`宽度与逻辑块上限的较小值，否则为逻辑块上限。

    $$
    validBlocks=\min(\lceil visibleEnd/128\rceil,BlockCap),\quad m=\min(topk,validBlocks),\quad tailStart=\lfloor validBlocks/1024\rfloor\times 1024
    $$

    在列号$[0,validBlocks)$中取$m$个下标。分数更高者优先，分数相同则列号更小者优先。这只决定入选集合。写出时不按分数排序：列号小于$tailStart$的入选列按列号从小到大，列号不小于$tailStart$的入选列接在后面并按列号从小到大。记排好的第$j$个列号为$I_j$。

    $$
    sparse\_indices[h,t,j]=\begin{cases}I_j&j<m\\-1&j\ge m\end{cases},\quad sparse\_values[h,t,j]=\begin{cases}score[h,t,I_j]&j<m\\-\infty&j\ge m\end{cases}
    $$

    `return_choice`为1或2时同时写出`sparse_count[h,t]`，等于该行大于等于0的索引个数，也就是$m$。`return_choice=1`时不写`sparse_values`。`validBlocks=0`时各槽为$-1$和$-\infty$，`sparse_count`为0。

- **主要计算过程**：

    1. 将每个query token的$Q_{idx}$与KV sparse block内因果可见的$K_{idx}$做矩阵乘，得到token级相关性；
    2. 按`sparse_mode`叠加$atten\_mask$：`sparse_mode=0`不做因果截断，`sparse_mode=3`按rightDownCausal屏蔽不可见位置。
    3. 在每个长度为$block\_size$的sparse block上做Maxpool，得到逐block的重要性分数。
    4. 用`start_loc`、`init_blocks`、`local_blocks`生成$local\_mask$，对强制保留的block写入高分，得到`score`。
    5. 块长为 128 且 `return_choice` 为 1 或 2 时，对每个$(head,token)$的有效block做TopK。尾块是有效列数按1024对齐后的余数，选中的尾块列号放在该行有效结果的最后。不足`topk`的位置索引为-1，值为`-inf`。

## 参数说明

> **说明：**
>
> - B为batch，S为序列长度（$S1$ query，$S2$ key），T为各batch长度累加（$T1$ / $T2$）。
> - N为头数（$N1$ query，$N2$ key），D为head dim。
> - PageAttention下$block\_num$为物理page数，$block\_size$为每页token数。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| query | 输入 | $Q_{idx}$。TND $[T1, N1, D]$、BSND $[B, S1, N1, D]$ 或 BNSD $[B, N1, S1, D]$。 | BFLOAT16、FLOAT16、INT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1 | ND |
| key | 输入 | $K_{idx}$。TND $[T2, N2, D]$；BSND $[B, S2, N2, D]$；BNSD $[B, N2, S2, D]$；BBND $[block\_num, block\_size, N2, D]$；BNBD $[block\_num, N2, block\_size, D]$。 | 与query同型。 | ND |
| start_loc | 输入 | 当前query所在逻辑block索引，shape $[B]$，用于$local\_mask$。 | INT32 | ND |
| block_table | 可选输入 | PA的逻辑block到物理page映射，shape $[B, maxBlockNumPerSeq]$。 | INT32 | ND |
| query_scale | 可选输入 | Query 的反量化系数或分组缩放系数。 | FLOAT、FLOAT8_E8M0 | ND |
| key_scale | 可选输入 | Key 的反量化系数或分组缩放系数。 | FLOAT、FLOAT8_E8M0 | ND |
| atten_mask | 可选输入 | 右下因果掩码的占位张量。 | INT8 | ND |
| actual_seq_qlen | 可选输入 | query前缀和，shape $[B+1]$。 | INT32 | ND |
| actual_seq_klen | 可选输入 | TND / BSND / BNSD为key前缀和$[B+1]$。PA为各请求可见长度$[B]$。 | INT32 | ND |
| layout_key | 属性 | `TND` / `BSND` / `BNSD` / `BBND` / `BNBD`。默认`BBND`。 | STRING | - |
| sparse_mode | 属性 | 0：defaultMask；3：rightDownCausal。 | INT64 | - |
| init_blocks | 属性 | 头部强制保留的block数，默认0。 | INT64 | - |
| local_blocks | 属性 | 当前query附近强制保留的窗口长度，默认1。与raw score对齐时置0。 | INT64 | - |
| layout_query | 属性 | Query 的布局，默认为`TND`。 | STRING | - |
| pool_block_size | 属性 | 每个分数对应的原始 token 数，默认为128。 | INT64 | - |
| return_choice | 属性 | 默认0，只输出`score`。1输出`sparse_indices`和`sparse_count`。2再输出`sparse_values`。 | INT64 | - |
| topk | 属性 | 每行 TopK 输出槽数。 | INT64 | - |
| compress_factor | 属性 | Key 的压缩倍数。默认1，表示不压缩。 | INT64 | - |
| score | 输出 | 逐block重要性分数。仅`return_choice=0`时输出。块长128的shape为$[N1, T1, RoundUp(maxBlockNumPerSeq, 16)]$；块长16做完head间max后head维为1，shape为$[1, T1, RoundUp(maxBlockNumPerSeq, 16)]$。 | FLOAT、FLOAT16 | ND |
| sparse_indices | 输出 | TopK选中的逻辑block列号。`return_choice`为1或2时输出。块长128的shape为$[N1, T1, topk]$，块长16的shape为$[1, T1, topk]$。未用槽位填`-1`。 | INT32 | ND |
| sparse_values | 输出 | 与`sparse_indices`对应的分数。仅`return_choice=2`。shape与indices相同。不足k为`-inf`。 | FLOAT | ND |
| sparse_count | 输出 | 每行有效块个数，等于该行`sparse_indices`中大于等于0的个数。`return_choice`为1或2时输出。块长128的shape为$[N1, T1]$，块长16的shape为$[1, T1]$。 | INT32 | ND |

## 约束说明

- [aclnnMsaIndexScore](./docs/aclnnMsaIndexScore.md) 固定使用 TND 布局的 query 和 128 的逻辑块长。key 支持 BBND、BNBD、TND、BSND 和 BNSD。
- [aclnnMsaIndexScoreV2](./docs/aclnnMsaIndexScoreV2.md) 可通过 `layout_query` 和 `pool_block_size` 设置 query 布局和逻辑块长。块长 16 在块内归约后再沿 head 轴取最大值。
- `topk` 仅在 `return_choice` 为 1 或 2 时生效。块长 128 时默认值为 16，取值范围为 1～128，`score` 为 FLOAT。FLOAT16 的 `sparse_values` 和块长 128 的 FLOAT16 `score` 仅在原型中预留。
- 块长 16 时，`compress_factor` 支持 1、2、4、8、16，调用方需提前压缩 key。块长 128 时仅支持 1。
- 分页布局允许 key 首轴非连续，必须传入 `block_table`，`actual_seq_klen` 为各请求的可见长度。TND、BSND、BNSD 不传 `block_table`，`actual_seq_klen` 为前缀和。BSND 和 BNSD 下相邻前缀之差不能超过 $S2$。
- 非量化输入的 query 和 key 数据类型相同，`query_scale` 和 `key_scale` 为空。

<!-- npu="950" id7 -->
- <term>Ascend 950PR&950DT系列产品</term>：
    - 块长 128 的 TopK 支持 FLOAT16、BFLOAT16、FLOAT8_E5M2、FLOAT8_E4M3FN 和 MXFP4。
    - V2 接口的 query 支持 TND、BSND、BNSD。BSND 或 BNSD 的 key 与相同布局的 query 搭配时块长为 16，与 TND 的 query 搭配时块长为 128。块长 16 时 `score` 为 FLOAT16，TopK 模式下 `topk` 必须为 128。
    - MXFP4（A4C4）要求 query 和 key 均为 FLOAT4_E2M1，逻辑 D 为 64 或 128，N2 为 1。必须同时传入 `query_scale` 和 `key_scale`，分别作为 query 和 key 独立的 FLOAT8_E8M0 缩放系数，沿 D 轴每 32 个元素一组（group32），形状前缀与对应输入相同，末维为 D/32。先分别缩放 query 和 key，再计算点积。
    - FLOAT8_E4M3FN 的 query 与 FLOAT4_E2M1 的 key 组合仅在原型中预留，此时 `key_scale` 为 FLOAT8_E4M3FN。
<!-- end id7 -->

<!-- npu="A3,910b" id8 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：
    - query 仅支持 TND。块长 128 的 TopK 支持 FLOAT16、BFLOAT16，V2 接口还支持 A8C8。中间分数通过 GM workspace 传递。
    - V2 接口的 A8C8 要求 query 和 key 均为 INT8，并传入 FLOAT 类型的 `query_scale` 和 `key_scale`。A8C8 的 key 仅支持 TND、BBND 和 BNBD，且 N2 为 1。块长 16 仅支持 A8C8，`score` 为 FLOAT，TopK 模式下 `topk` 取值范围为 1～128。
<!-- end id8 -->
- `sparse_mode`仅0或3。为3时`atten_mask`必须是$[2048, 2048]$的占位张量；为0时传`nullptr`/`None`。 掩码内容不参与计算，不支持自定义掩码。
- `init_blocks`、`local_blocks`必须$\ge 0$，且不超过逻辑block数。两者都为0时不写$local\_mask$。
- `q_len` / `kv_len`允许为0。空KV的score填`-inf`。
- 确定性计算：相同输入与属性下，输出与参考实现一致。

## 调用说明

| 调用方式 | 样例 | 说明 |
| --- | --- | --- |
| aclnn接口 | [test_aclnn_msa_index_score](./examples/test_aclnn_msa_index_score.cpp) | 通过[aclnnMsaIndexScore](./docs/aclnnMsaIndexScore.md)接口方式调用算子 |
| PyTorch API | - | 通过[msa_index_score](./docs/torchapi_msa_index_score.md)接口调用msa_index_score算子 |
