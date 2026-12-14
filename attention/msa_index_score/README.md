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

- **算子功能**：计算MSA（MiniMax Sparse Attention）Index Branch的block score。对每个query token与每个KV sparse block，取该block内因果可见token的$Q_{idx}$与$K_{idx}$做matmul，再按block做Maxpool，得到逐block的重要性分数。`return_choice`为0时只输出score。为1或2时，在max之后做TopK：入选按分数从高到低，分数相同则列号更小者优先；写出时前缀列号从小到大，尾块列号接在后面。`pool_block_size=128`时支持输出TopK后的结果：<term>Ascend 950PR&950DT系列产品</term>支持fp16、bf16、fp8与MXFP4；<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>只支持fp16和bf16。Prefill与Decode共用本接口。

- **计算公式**：

    $$
    score = Maxpool[(scale \cdot) Q_{idx}@K_{idx}^{T} + atten\_mask] + local\_mask
    $$

    非量化时没有$scale$。`sparse_mode=3`时$atten\_mask$为右下因果；`sparse_mode=0`时不叠加。$local\_mask$由`start_loc`、`init_blocks`、`local_blocks`生成，对强制保留的block写入高分。

    `return_choice=0`时只输出上面的`score`。`return_choice`为1或2时，对每个$(h,t)$在有效列上继续取TopK。`sparse_mode=3`时$visibleEnd=\mathrm{clamp}(kv-q+t_{off}+1,0,kv)$，`sparse_mode=0`时$visibleEnd=kv$。$BlockCap$在PageAttention下取`block_table`宽度与逻辑块上限的较小值，否则为逻辑块上限。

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
    5. `return_choice`为1或2时，对每个$(head,token)$的有效block做TopK。尾块是有效列数按1024对齐后的余数，选中的尾块列号放在该行有效结果的最后。不足`topk`的位置索引为-1，值为`-inf`。

## 参数说明

> **说明：**
>
> - B为batch，S为序列长度（$S1$ query，$S2$ key），T为各batch长度累加（$T1$ / $T2$）。
> - N为头数（$N1$ query，$N2$ key），D为head dim。
> - PageAttention下$block\_num$为物理page数，$block\_size$为每页token数。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| query | 输入 | $Q_{idx}$。非V2固定TND $[T1, N1, D]$。V2还可为BSND $[B, S1, N1, D]$、BNSD $[B, N1, S1, D]$，这两种仅<term>Ascend 950PR&950DT系列产品</term>。 | BFLOAT16、FLOAT16；<term>Ascend 950PR&950DT系列产品</term>另支持FLOAT8_E5M2、FLOAT8_E4M3FN及配套双侧E8M0的FLOAT4_E2M1。 | ND |
| key | 输入 | $K_{idx}$。TND $[T2, N2, D]$；BSND $[B, S2, N2, D]$；BNSD $[B, N2, S2, D]$；BBND $[block\_num, block\_size, N2, D]$；BNBD $[block\_num, N2, block\_size, D]$。V2的BSND/BNSD顺序K配同布局Q时使用block16，配TND Q时使用block128。PA允许首轴非连续。 | 与query同型。 | ND |
| start_loc | 输入 | 当前query所在逻辑block索引，shape $[B]$，用于$local\_mask$。 | INT32 | ND |
| block_table | 可选输入 | PA的逻辑block到物理page映射，shape $[B, maxBlockNumPerSeq]$。TND / BSND / BNSD不传。 | INT32 | ND |
| query_scale | 可选输入 | MXFP4必填的独立Q E8M0 group32系数；其他类型为空。 | FLOAT8_E8M0 | ND |
| key_scale | 可选输入 | MXFP4必填的独立K E8M0 group32系数；原生浮点为空，原有FLOAT预留不变。 | FLOAT、FLOAT8_E8M0 | ND |
| atten_mask | 可选输入 | `sparse_mode=3`时必传shape为$[2048, 2048]$的占位张量；固定右下因果规则决定可见性，与张量内容无关，不支持自定义掩码。`sparse_mode=0`时传`nullptr`/`None`。 | INT8 | ND |
| actual_seq_qlen | 可选输入 | query前缀和，shape $[B+1]$。 | INT32 | ND |
| actual_seq_klen | 可选输入 | TND / BSND / BNSD为key前缀和$[B+1]$。PA为各请求可见长度$[B]$。BSND/BNSD每个请求的长度差不超过$S2$。 | INT32 | ND |
| layout_key | 属性 | `TND` / `BSND` / `BNSD` / `BBND` / `BNBD`。默认`BBND`。 | STRING | - |
| sparse_mode | 属性 | 0：defaultMask；3：rightDownCausal。 | INT64 | - |
| init_blocks | 属性 | 头部强制保留的block数，默认0。 | INT64 | - |
| local_blocks | 属性 | 当前query附近强制保留的窗口长度，默认1。与raw score对齐时置0。 | INT64 | - |
| layout_query | 属性 | `TND` / `BSND` / `BNSD`。默认`TND`。（aclnnMsaIndexScore接口不支持设置，固定为`TND`；aclnnMsaIndexScoreV2接口支持设置） | STRING | - |
| pool_block_size | 属性 | 每个score归约的token数，只允许16 / 128，默认128。（aclnnMsaIndexScore接口不支持设置，固定为128；aclnnMsaIndexScoreV2接口支持设置） | INT64 | - |
| return_choice | 属性 | 默认0，只输出`score`。1输出`sparse_indices`和`sparse_count`。2再输出`sparse_values`。 | INT64 | - |
| topk | 属性 | 每行TopK输出槽数。仅`return_choice`为1或2时生效。块长128时默认16，范围1到128。A2/A3 A8C8的块长16同样支持1到128，Ascend 950的块长16仍必须为128。 | INT64 | - |
| compress_factor | 属性 | key的压缩倍数。默认1，表示不压缩。A2/A3 A8C8和Ascend 950的块长16支持1、2、4、8、16，key由调用方提前压缩。其余场景只支持1。 | INT64 | - |
| score | 输出 | 逐block重要性分数。仅`return_choice=0`时输出。块长128的shape为$[N1, T1, RoundUp(maxBlockNumPerSeq, 16)]$；块长16做完head间max后head维为1，shape为$[1, T1, RoundUp(maxBlockNumPerSeq, 16)]$。 | FLOAT（块长128及A2/A3 A8C8块长16）、FLOAT16（Ascend 950块长16） | ND |
| sparse_indices | 输出 | TopK选中的逻辑block列号。`return_choice`为1或2时输出。块长128的shape为$[N1, T1, topk]$，块长16的shape为$[1, T1, topk]$，其中Ascend 950要求topk为128。未用槽位填`-1`。 | INT32 | ND |
| sparse_values | 输出 | 与`sparse_indices`对应的分数。仅`return_choice=2`。shape与indices相同。不足k为`-inf`。 | FLOAT | ND |
| sparse_count | 输出 | 每行有效块个数，等于该行`sparse_indices`中大于等于0的个数。`return_choice`为1或2时输出。块长128的shape为$[N1, T1]$，块长16的shape为$[1, T1]$。 | INT32 | ND |

`layout_query`与`pool_block_size`由本接口固定为`TND`与128，不在`aclnnMsaIndexScore`参数表中。可配置这两项的是[aclnnMsaIndexScoreV2](./docs/aclnnMsaIndexScoreV2.md)。

## 约束说明

- MXFP4（A4C4）仅支持<term>Ascend 950PR&950DT系列产品</term>：Q/K均为FLOAT4_E2M1，逻辑D为64或128，N2=1；两份E8M0 scale每32个元素一组，形状前缀与对应Q/K相同、末维D/32。先分别缩放Q/K再点积，不能改成点积后乘一个标量。

- 非V2 aclnn接口（`aclnnMsaIndexScore`）：query固定TND，逻辑块长128。key可为`BBND` / `BNBD` / `TND` / `BSND` / `BNSD`，<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>与<term>Ascend 950PR&950DT系列产品</term>都支持。BSND / BNSD不传`block_table`，`actual_seq_klen`为$[B+1]$前缀和，每个请求的长度差不超过key的$S2$。
- V2 aclnn接口（`aclnnMsaIndexScoreV2`）：query可为TND / BSND / BNSD。BSND/BNSD顺序K配同布局Q时`pool_block_size`为16，配TND Q时为128，仅支持<term>Ascend 950PR&950DT系列产品</term>，`actual_seq_klen`为$[B+1]$前缀和。
- PageAttention必须传`block_table`，`actual_seq_klen`为$[B]$可见长度。TND / BSND / BNSD不得传`block_table`，`actual_seq_klen`为$[B+1]$前缀和。
- 非量化时key与query同dtype，`key_scale`为空（MXFP4除外）。<term>Ascend 950PR&950DT系列产品</term>支持FLOAT8_E5M2与FLOAT8_E4M3FN。
- FLOAT16 `sparse_values` 和块长128的FLOAT16 `score` 仅在原型中预留。<term>Ascend 950PR&950DT系列产品</term>还预留了FLOAT8_E4M3FN query与FLOAT4_E2M1 key的组合（`key_scale`为FLOAT8_E4M3FN）。
- `sparse_mode`仅0或3。为3时`atten_mask`必须是$[2048, 2048]$的占位张量；为0时传`nullptr`/`None`。
- `init_blocks`、`local_blocks`必须$\ge 0$，且不超过逻辑block数。两者都为0时不写$local\_mask$。
- `q_len` / `kv_len`允许为0。空KV的score填`-inf`。
- 块长128的TopK在<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>上支持fp16和bf16，在<term>Ascend 950PR&950DT系列产品</term>上支持fp16、bf16、fp8和MXFP4。Atlas A2/A3的A8C8及Ascend 950PR/950DT的块长16 TopK约束见[aclnnMsaIndexScoreV2](./docs/aclnnMsaIndexScoreV2.md)。Atlas A2/A3的中间分数经GM workspace。
- 确定性计算：相同输入与属性下，输出与参考实现一致。

## 调用说明

| 调用方式 | 样例 | 说明 |
| --- | --- | --- |
| aclnn接口 | [test_aclnn_msa_index_score](./examples/test_aclnn_msa_index_score.cpp) | 通过[aclnnMsaIndexScore](./docs/aclnnMsaIndexScore.md)接口方式调用算子 |
| PyTorch API | - | 通过[msa_index_score](./docs/torchapi_msa_index_score.md)接口调用msa_index_score算子 |
