# MlaPrologV4

## 产品支持情况

| 产品 | 是否支持 |
| --- | --- |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

多头潜在注意力（Multi-Head Latent Attention，MLA）前处理使用均方根归一化（Root Mean Square Normalization，RMSNorm）和旋转位置编码（Rotary Positional Embedding，RoPE）。Q表示Query，KV表示共享Key/Value低秩向量，KR表示Key的旋转子段；QA/QB/KVA对应三路投影，Wkb将Q的非位置编码（NoPE）部分吸收到512维。ND为线性密排存储，NZ为FRACTAL_NZ分块格式；BF16/FP32分别表示bfloat16/float32，HiF8使用uint8原始编码。

完成多头潜在注意力（Multi-Head Latent Attention，MLA）推理前处理，包含投影、均方根归一化（Root Mean Square Normalization，RMSNorm）、旋转位置编码（Rotary Positional Embedding，RoPE）、可选Q/Cache量化及Cache原地更新。

以下公式描述数学依赖，实际计算保留下述类型转换点。`T`为token数，`N`为head数，`Dn`为Wkb归约宽度，`Dr`为旋转维度，KV低秩维度固定为512，`block_num`为Cache块数，`block_size`为每块容纳的token数。

公式中的`wqa`、`wqb`、`wkva`按ND的`(输出维度,输入维度)`方向表示，NZ存储对应相同的数学权重。

$$
\operatorname{RMSNorm}(v,\gamma)_j=\frac{v_j\gamma_j}{\sqrt{\frac{1}{d}\sum_{i=0}^{d-1}v_i^2+\epsilon}}.
$$

$$
R=\operatorname{RMSNorm}(x wqa^{T},\gamma_{qa})\cdot\texttt{qr\_scale}.
$$

$$
U=\operatorname{reshape}_{T,N,Dn+Dr}(R wqb^{T}),\quad
Q^N_{t,n}=U_{t,n,:Dn} wkb_n,\quad Q^R=\operatorname{RoPE}(U_{:,:,Dn:}).
$$

$$
V=x wkva^{T},\quad KV=\operatorname{RMSNorm}(V_{:,:512},\gamma_{kva})\cdot\texttt{kvr\_scale},\quad KR=\operatorname{RoPE}(V_{:,512:}).
$$

输出编码前的Q为Q-NoPE与Q-RoPE拼接。两路归一化共用epsilon；KR不参与归一化或kvr_scale缩放；Wkb只作用于Q-NoPE。

矩阵投影使用FP32累加。QA投影按BF16舍入后进入RMSNorm，归一化结果乘以`qr_scale`并转为BF16，供QB投影使用。`return_qr=True`时返回这份BF16结果。实现保留投影与归一化各阶段的类型转换。

Ascend 960DT的RMSNorm在均方项过大时使用缩放后的平方和计算分母，并在开方后恢复量级，以规避大幅值有限输入在平方和计算中溢出。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | 输入隐状态。Shape为`(T,dim)`。 | BFLOAT16 | ND |
| `wqa` | 输入 | Query低秩投影权重，将dim维输入投影到q_lora维。逻辑Shape为`ND:(q_lora,dim); NZ:(dim,q_lora)`。 | BFLOAT16 | ND/FRACTAL_NZ |
| `wqb` | 输入 | Q上投影权重。逻辑Shape为`ND:(N*(Dn+Dr),q_lora); NZ:(q_lora,N*(Dn+Dr))`。 | BFLOAT16 | ND/FRACTAL_NZ |
| `wkva` | 输入 | KVA投影权重。逻辑Shape为`ND:(512+Dr,dim); NZ:(dim,512+Dr)`。 | BFLOAT16 | ND/FRACTAL_NZ |
| `wkb` | 输入 | 每头Q-NoPE吸收权重，不参与Cache生成。Shape为`(N,Dn,512)`。 | BFLOAT16 | ND |
| `norm_weight_qa` | 输入 | QA均方根归一化的gamma。Shape为`(q_lora,)`。 | FLOAT | ND |
| `norm_weight_kva` | 输入 | KV均方根归一化的gamma。Shape为`(512,)`。 | FLOAT | ND |
| `kv_cache` | 输入/输出 | 原地更新的KV/KR合并Cache；仅写入有效索引对应的槽位。Shape为`(block_num,block_size,1,Dcache)`。`block_num`是Cache的总页数。第`p`页的起点相对于`kv_cache`的首元素偏移`p * kv_cache.stride(0)`个元素，包含页间间隙。 | qkv_quant_mode=0:BFLOAT16; qkv_quant_mode=1/2:FLOAT8_E4M3FN; qkv_quant_mode=3:UINT8 | ND carrier |
| `cache_index` | 输入 | 每个token对应的线性Cache索引。当`cache_index[t]`非负时，页号为`cache_index[t] // block_size`，页内位置为`cache_index[t] % block_size`。负值跳过Cache写入。Shape为`(T,)`。 | INT64 | ND |
| `qkv_quant_mode` | 必选属性 | Q/Cache输出模式，支持整数0/1/2/3或对应QkvQuantMode枚举，见模式表。必填，无默认值。 | 整数或枚举 | - |
| `quant_scale_kv` | 可选输入 | 默认None；qkv_quant_mode=2/3必填，须为有限值，允许0和负数；qkv_quant_mode=0/1必须为None。Cache按value*quant_scale_kv量化。Shape为`(1,)`。 | FLOAT | ND |
| `rope_sin` | 可选输入 | 默认None；启用RoPE时必填，与rope_cos成对传入。Shape为`(T,Dr)`。 | BFLOAT16 | ND |
| `rope_cos` | 可选输入 | 默认None；RoPE余弦参数，与rope_sin成对传入。Shape为`(T,Dr)`。 | BFLOAT16 | ND |
| `norm_eps` | 可选属性 | 默认1e-5；两路RMSNorm共用，转FP32后有限且大于0，拒绝bool。 | FLOAT | - |
| `cache_mode` | 可选属性 | Cache页内布局与权重格式独立。`PA_BSND`（0）按token连续存放载荷。`PA_NZ`（1）在页内按`(32字节分片, token, 分片内字节)`排列，读取一个token时按分片顺序拼接其字节。默认为`PA_BSND`（0）。`qkv_quant_mode=1`仅支持`PA_BSND`。 | 枚举 | - |
| `qr_scale` | 可选属性 | 默认1.0；QA归一化后的乘子，FP32有限，允许0和负数，拒绝bool。 | FLOAT | - |
| `kvr_scale` | 可选属性 | 默认1.0；KV归一化后的乘子，不缩放KR；数值要求与qr_scale一致。 | FLOAT | - |
| `rope_mode` | 可选属性 | 默认RopeMode.ROPE_INTERLEAVE_HALF（1）；支持NO_ROPE（0）、ROPE_INTERLEAVE_HALF（1）和ROPE_HALF（2）。 | 整数或枚举 | - |
| `return_qr` | 可选属性 | 默认False；为True时填充qr输出槽位。 | BOOL | - |
| `q` | 输出 | Q-NoPE与Q-RoPE拼接，每头512+Dr个值。Shape为`(T,N,512+Dr)`。 | qkv_quant_mode=0/1:BFLOAT16; qkv_quant_mode=2:FLOAT8_E4M3FN; qkv_quant_mode=3:UINT8 | ND |
| `descale_q` | 输出 | Q反量化乘子；qkv_quant_mode=2且T=0时返回形状为`(0,N,1)`的空Tensor。qkv_quant_mode=0/1，或qkv_quant_mode=3且T=0时，返回形状为`(0,)`的空Tensor。Shape为`qkv_quant_mode=2:(T,N,1); qkv_quant_mode=3,T>0:(1,); otherwise:(0,)`。 | FLOAT | ND |
| `qr` | 输出 | 仅return_qr=True时填充，否则Shape为(0,)。Shape为`return_qr=True:(T,q_lora); otherwise:(0,)`。 | BFLOAT16 | ND |

表中`wqa`、`wqb`、`wkva`的Shape均指Python可见的逻辑形状（`Tensor.shape`），三者须全部使用ND或全部使用FRACTAL_NZ。ND按`(输出维度,输入维度)`传入；NZ按`(输入维度,输出维度)`传入转置后的同一组权重，并采用实际的FRACTAL_NZ存储。仅转置或reshape不能完成NZ格式转换。Ascend 960DT要求直接传入原始FRACTAL_NZ张量，禁止传入视图，且`storage_offset()`必须为0。

Cache为单一合并Buffer，Q-NoPE和Q-RoPE拼为一个q输出。

## 模式表

| 参数 | 枚举成员 | 实际值 |
| --- | --- | --- |
| `cache_mode` | `CacheMode.PA_BSND` | 0 |
| `cache_mode` | `CacheMode.PA_NZ` | 1 |
| `qkv_quant_mode` | `QkvQuantMode.A16C16` | 0 |
| `qkv_quant_mode` | `QkvQuantMode.A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE` | 1 |
| `qkv_quant_mode` | `QkvQuantMode.A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR` | 2 |
| `qkv_quant_mode` | `QkvQuantMode.A8C8_QKV_HIFLOAT8_PER_TENSOR` | 3 |
| `rope_mode` | `RopeMode.NO_ROPE` | 0 |
| `rope_mode` | `RopeMode.ROPE_INTERLEAVE_HALF` | 1 |
| `rope_mode` | `RopeMode.ROPE_HALF` | 2 |

## 约束说明

- `T >= 0`；`dim`为1024～8192内的256倍数；`q_lora`为640、1024、1536或2048；`N`为1～128；`(Dn,Dr)`为`(128,64)`、`(192,64)`或`(256,0)`；KV低秩维度固定为512。
- `kv_cache`的Shape为`(block_num,block_size,1,Dcache)`：`block_num`为Cache块数，须为正整数；`block_size`为每个Cache块容纳的token数，合法取值为16、32、48、…、1024（含两端）。qkv_quant_mode=1仅支持PA_BSND（0），qkv_quant_mode=0/2/3支持PA_BSND/PA_NZ。输入只接受合轴的`(T,dim)`。
- 所有输入位于同一NPU。除Cache外均须连续；Cache内侧stride为`(Dcache,Dcache,1)`，且`stride(0) >= block_size*Dcache`，支持首轴间隙及非零storage offset。未命中槽位和页间空隙的字节保持不变。
- `qkv_quant_mode=1`时，Cache Tensor的FP8 dtype用作字节载体。每个槽位依次存放512字节E4M3FN NoPE、`2 * Dr`字节BF16 RoPE和16字节FP32 descale。NoPE每128个元素为一组，读取时把解码后的FP8值乘以对应的组descale。
- 调用方须保证所有非负`cache_index`互不重复且小于`block_num * block_size`。负索引只跳过Cache写入，对应token仍参与Q和QR计算，以及模式3的Q全局量化统计。主机端不回读索引值。对超出容量的索引，Ascend 960DT的内核会跳过写入，Ascend 950PR/950DT可能触发AICore错误。两种平台均要求索引合法。
- `Dr=0`必须指定`NO_ROPE`；执行RoPE时sin/cos必须成对传入。禁用时可同时为None，若传入仍检查Shape及类型。
- `ROPE_INTERLEAVE_HALF (1)`按索引`(2i, 2i+1)`配对，旋转后的两个分量分别写入输出的前半区和后半区。`ROPE_HALF (2)`按索引`(i, i+Dr/2)`配对，旋转结果仍按前后半区存放。两种模式的`rope_sin`和`rope_cos`均为`(T, Dr)`，系数的列与输出的列对应。
- `norm_eps`转FP32后须有限且大于0；`qr_scale/kvr_scale`须为有限FP32，允许0和负数，均拒绝bool。qkv_quant_mode=2/3时，调用方须保证`quant_scale_kv`为有限值，允许0和负数。qkv_quant_mode=0/1时必须为None。算子只检查Tensor元数据。
- `T=0`仍校验元信息，按接口返回空输出，不启动计算Kernel，Cache不变。qkv_quant_mode=0、2、3的Cache宽度为`512+Dr`，qkv_quant_mode=1为`512+2*Dr+16`。
- 支持Decode和Prefill推理。Eager、ACLGraph和NPUGraph-EX均原地更新调用方传入的`kv_cache`。不提供自动求导。输出和按阶段复用的临时空间由内部申请，无外部out/workspace参数；非空调用要求当前Stream具有有效MIX核资源。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| PyTorch API | [Eager/ACLGraph/NPUGraph-EX](docs/torchapi_mla_prolog_v2.md#调用示例) | [mla_prolog_v2](docs/torchapi_mla_prolog_v2.md) |

通过`cann_ops_transformer.ops.mla_prolog_v2`调用Python接口，显式指定`qkv_quant_mode`。`cann_ops_transformer.mla_prolog_v2`指向已注册的Torch算子`torch.ops.cann_ops_transformer.mla_prolog_v2`。两种入口均要求输入与Cache位于同一NPU，并原地更新`kv_cache`。

## 参考资源

- [PyTorch API](docs/torchapi_mla_prolog_v2.md)
