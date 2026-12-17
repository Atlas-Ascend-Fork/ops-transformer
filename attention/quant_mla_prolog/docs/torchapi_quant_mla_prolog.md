# quant_mla_prolog

## 产品支持情况

<!-- npu="960" id7 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id7 -->

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->

<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->

<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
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

多头潜在注意力（Multi-Head Latent Attention，MLA）前处理使用均方根归一化（Root Mean Square Normalization，RMSNorm）和旋转位置编码（Rotary Positional Embedding，RoPE）。Q表示Query，KV表示共享Key/Value低秩向量，KR表示Key的旋转子段；QA/QB/KVA对应三路投影，Wkb将Q的非位置编码（NoPE）部分吸收到512维。ND为线性密排存储，NZ为FRACTAL_NZ分块格式；BFLOAT16/FLOAT32分别表示BFLOAT16/FLOAT32，HiF8使用UINT8原始编码，HiF4每个字节打包两个4位E1M2值。

完成多头潜在注意力（Multi-Head Latent Attention，MLA）推理前处理，融合投影、均方根归一化（Root Mean Square Normalization，RMSNorm）、旋转位置编码（Rotary Positional Embedding，RoPE）、可选量化和Cache原地更新。

<!-- npu="960" id8 -->
- <term>Ascend 960DT系列产品</term>：输入/投影权重使用MXFP8、HiF8或HiF4。
<!-- end id8 -->

<!-- npu="950" id9 -->
- <term>Ascend 950PR&950DT系列产品</term>：输入/投影权重使用MXFP8或HiF8，不支持HiF4。
<!-- end id9 -->

## 函数原型

`quant_mla_prolog`原地更新调用方传入的`kv_cache`，返回`q`、`descale_q`、`qr`、`descale_qr`。

```python
cann_ops_transformer.quant_mla_prolog(
    x,
    wqa,
    wqb,
    wkva,
    wkb,
    descale_x,
    descale_wqa,
    descale_wqb,
    descale_wkva,
    norm_weight_qa,
    norm_weight_kva,
    kv_cache,
    cache_index,
    w_qr_quant_mode,
    qkv_quant_mode,
    *,
    quant_scale_kv=None,
    rope_sin=None,
    rope_cos=None,
    norm_eps=1e-05,
    cache_mode=CacheMode.PA_BSND,
    qr_scale=1.0,
    kvr_scale=1.0,
    rope_mode=RopeMode.ROPE_INTERLEAVE_HALF,
    return_qr=False
) -> (Tensor, Tensor, Tensor, Tensor)
```

## 参数说明

`*`之前的参数为必选，可按位置或关键字传入；`*`之后的参数为可选，仅接受关键字传入。`quant_scale_kv`及RoPE参数在特定模式下的必填条件见下表。

下方输入和返回值表中的类型与形状适用于MXFP8、HiF8和HiF4。

<!-- npu="960" id10 -->
- <term>Ascend 960DT系列产品</term>：HiF4使用以下打包形状。
  - `x`、`wqa`、`wqb`、`wkva`使用UINT8或INT8，每字节打包两个E1M2值，第一个值占低4位。`x`和`descale_x`的形状分别为`(T,dim/2)`和`(T,dim/64)`。
  - 设投影的输入、输出维度分别为K、O。权重与对应的descale格式一致。ND权重沿K轴打包，两者形状分别为`(O,K/2)`和`(O,K/128,2)`。NZ权重沿O轴打包，两者形状分别为`(K,O/2)`和`(K/128,O,2)`。
  - `return_qr=True`时，`qr`为UINT8，形状为`(T,q_lora/2)`，`descale_qr`形状为`(T,q_lora/64)`。`return_qr=False`时两者形状均为`(0,)`。`x`和`qr`均沿末轴打包。HiF4的descale沿归约轴每64个值共用一个32位scale字，须保留FLOAT32载体的原始位模式。
<!-- end id10 -->

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | 输入隐状态。格式为ND。 | MXFP8:float8_e4m3fn; HiF8:UINT8; HiF4:UINT8/INT8 | `MXFP8/HiF8:(T,dim); HiF4:(T,dim/2)` |
| `wqa` | Tensor | 必选 | Query低秩投影权重，将dim维输入投影到q_lora维。格式为ND/FRACTAL_NZ。 | MXFP8:float8_e4m3fn; HiF8:UINT8; HiF4:UINT8/INT8 | `MXFP8/HiF8 ND:(q_lora,dim) NZ:(dim,q_lora); HiF4 ND:(q_lora,dim/2) NZ:(dim,q_lora/2)` |
| `wqb` | Tensor | 必选 | Q上投影权重。格式为ND/FRACTAL_NZ。 | MXFP8:float8_e4m3fn; HiF8:UINT8; HiF4:UINT8/INT8 | `MXFP8/HiF8 ND:(N*(Dn+Dr),q_lora) NZ:(q_lora,N*(Dn+Dr)); HiF4 ND:(N*(Dn+Dr),q_lora/2) NZ:(q_lora,N*(Dn+Dr)/2)` |
| `wkva` | Tensor | 必选 | KVA投影权重。格式为ND/FRACTAL_NZ。 | MXFP8:float8_e4m3fn; HiF8:UINT8; HiF4:UINT8/INT8 | `MXFP8/HiF8 ND:(512+Dr,dim) NZ:(dim,512+Dr); HiF4 ND:(512+Dr,dim/2) NZ:(dim,(512+Dr)/2)` |
| `wkb` | Tensor | 必选 | 每头Q-NoPE吸收权重，不参与Cache生成。格式为ND。 | BFLOAT16 | `(N,Dn,512)` |
| `descale_x` | Tensor | 必选 | 激活反量化乘子。格式为ND。 | MXFP8:float8_e8m0fnu; HiF8:FLOAT32; HiF4:FLOAT32 | `MXFP8:(T,dim/32); HiF8:(1,); HiF4:(T,dim/64)` |
| `descale_wqa` | Tensor | 必选 | Wqa反量化乘子。MXFP8和HiF4格式须与对应权重一致。HiF8使用ND。 | MXFP8:float8_e8m0fnu; HiF8:FLOAT32; HiF4:FLOAT32 | `MXFP8 ND:(q_lora,dim/64,2) NZ:(dim/64,q_lora,2); HiF8:(1,q_lora); HiF4 ND:(q_lora,dim/128,2) NZ:(dim/128,q_lora,2)` |
| `descale_wqb` | Tensor | 必选 | Wqb反量化乘子。MXFP8和HiF4格式须与对应权重一致。HiF8使用ND。 | MXFP8:float8_e8m0fnu; HiF8:FLOAT32; HiF4:FLOAT32 | `MXFP8 ND:(N*(Dn+Dr),q_lora/64,2) NZ:(q_lora/64,N*(Dn+Dr),2); HiF8:(1,N*(Dn+Dr)); HiF4 ND:(N*(Dn+Dr),q_lora/128,2) NZ:(q_lora/128,N*(Dn+Dr),2)` |
| `descale_wkva` | Tensor | 必选 | Wkva反量化乘子。MXFP8和HiF4格式须与对应权重一致。HiF8使用ND。 | MXFP8:float8_e8m0fnu; HiF8:FLOAT32; HiF4:FLOAT32 | `MXFP8 ND:(512+Dr,dim/64,2) NZ:(dim/64,512+Dr,2); HiF8:(1,512+Dr); HiF4 ND:(512+Dr,dim/128,2) NZ:(dim/128,512+Dr,2)` |
| `norm_weight_qa` | Tensor | 必选 | QA均方根归一化的gamma。格式为ND。 | FLOAT32 | `(q_lora,)` |
| `norm_weight_kva` | Tensor | 必选 | KV均方根归一化的gamma。格式为ND。 | FLOAT32 | `(512,)` |
| `kv_cache` | Tensor | 必选 | 原地更新的KV/KR合并Cache；仅写入有效索引对应的槽位。格式为ND载体。`block_num`是Cache的总页数。第`p`页的起点相对于`kv_cache`的首元素偏移`p * kv_cache.stride(0)`个元素，包含页间间隙。 | qkv_quant_mode=0:BFLOAT16; qkv_quant_mode=1/2:float8_e4m3fn; qkv_quant_mode=3:UINT8 | `(block_num,block_size,1,Dcache)` |
| `cache_index` | Tensor | 必选 | 每个token对应的线性Cache索引。当`cache_index[t]`非负时，页号为`cache_index[t] // block_size`，页内位置为`cache_index[t] % block_size`。负值跳过Cache写入。格式为ND。 | int64 | `(T,)` |
| `w_qr_quant_mode` | int或WQrQuantMode | 必选 | 输入/权重/QR量化模式，支持整数1（MXFP8）、2（HiFloat8）、3（HiF4）或对应WQrQuantMode枚举；必填。 | - | - |
| `qkv_quant_mode` | int或QkvQuantMode | 必选 | Q/Cache输出模式，支持整数0/1/2/3或对应QkvQuantMode枚举，见模式表。 | - | - |
| `quant_scale_kv` | Tensor 或 None | 可选 | 默认None；qkv_quant_mode=2/3必填，须为有限值，允许0和负数；qkv_quant_mode=0/1必须为None。Cache按value*quant_scale_kv量化。格式为ND。 | FLOAT32 | `(1,)` |
| `rope_sin` | Tensor 或 None | 可选 | 默认None；启用RoPE时必填，与rope_cos成对传入。格式为ND。 | BFLOAT16 | `(T,Dr)` |
| `rope_cos` | Tensor 或 None | 可选 | 默认None；RoPE余弦参数，与rope_sin成对传入。格式为ND。 | BFLOAT16 | `(T,Dr)` |
| `norm_eps` | float | 可选 | 默认1e-5；两路RMSNorm共用，转FLOAT32后有限且大于0，拒绝bool。 | - | - |
| `cache_mode` | int或CacheMode | 可选 | Cache页内布局与权重格式独立。`PA_BSND`（0）按token连续存放载荷。`PA_NZ`（1）在页内按`(32字节分片, token, 分片内字节)`排列，读取一个token时按分片顺序拼接其字节。默认为`PA_BSND`（0）。`qkv_quant_mode=1`仅支持`PA_BSND`。 | - | - |
| `qr_scale` | float | 可选 | 默认1.0；QA归一化后的乘子，FLOAT32有限，允许0和负数，拒绝bool。 | - | - |
| `kvr_scale` | float | 可选 | 默认1.0；KV归一化后的乘子，不缩放KR；数值要求与qr_scale一致。 | - | - |
| `rope_mode` | int或RopeMode | 可选 | 默认RopeMode.ROPE_INTERLEAVE_HALF（1）；支持NO_ROPE（0）、ROPE_INTERLEAVE_HALF（1）和ROPE_HALF（2）。 | - | - |
| `return_qr` | bool | 可选 | 默认False；为True时填充qr输出槽位。 | - | - |

表中`wqa`、`wqb`、`wkva`的Shape均指Python可见的逻辑形状（`Tensor.shape`），三者须全部使用ND或全部使用FRACTAL_NZ。ND按`(输出维度,输入维度)`传入；NZ按`(输入维度,输出维度)`传入转置后的同一组权重，并采用实际的FRACTAL_NZ存储。仅转置或reshape不能完成NZ格式转换。

T为token数，N为head数，block_num为Cache块数，block_size为每块容纳的token数。Dcache在qkv_quant_mode=1为512+2*Dr+16，其余为512+Dr。HiF8使用UINT8原始编码载体。

HiF4的激活、权重和`qr`形状均为打包后的字节载体形状。ND权重沿K轴打包，NZ权重在同一K位置沿输出通道打包，激活及`qr`沿最后一维打包。每对值中的第一个值位于低4位。HiF4的`descale_x`、`descale_wqa`、`descale_wqb`、`descale_wkva`和`descale_qr`以FLOAT32按位存放32位scale字，读取时须保留原始位模式。

## 返回值说明

| 返回项 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| q | Tensor | 必选 | Q-NoPE与Q-RoPE拼接，每头512+Dr个值。 | qkv_quant_mode=0/1:BFLOAT16; qkv_quant_mode=2:float8_e4m3fn; qkv_quant_mode=3:UINT8 | `(T,N,512+Dr)` |
| descale_q | Tensor | 必选 | Q反量化乘子；qkv_quant_mode=2且T=0时返回形状为`(0,N,1)`的空Tensor。qkv_quant_mode=0/1，或qkv_quant_mode=3且T=0时，返回形状为`(0,)`的空Tensor。 | FLOAT32 | qkv_quant_mode=2:(T,N,1); qkv_quant_mode=3,T>0:(1,); otherwise:(0,) |
| qr | Tensor | 必选 | 仅return_qr=True时填充，否则Shape为(0,)。 | MXFP8:float8_e4m3fn; HiF8:UINT8; HiF4:UINT8 | `return_qr=True:MXFP8/HiF8:(T,q_lora); HiF4:(T,q_lora/2); otherwise:(0,)` |
| descale_qr | Tensor | 必选 | QR反量化乘子；未输出QR或HiF8空输入时为空。 | MXFP8:float8_e8m0fnu; HiF8:FLOAT32; HiF4:FLOAT32 | `QR+MXFP8:(T,q_lora/32); QR+HiF8,T>0:(1,); QR+HiF4:(T,q_lora/64); otherwise:(0,)` |

## 模式表

| 参数 | 枚举成员 | 实际值 |
| --- | --- | --- |
| `w_qr_quant_mode` | `WQrQuantMode.A8W8_MXFP8` | 1 |
| `w_qr_quant_mode` | `WQrQuantMode.A8W8_HIFLOAT8_PER_TENSOR` | 2 |
| `w_qr_quant_mode` | `WQrQuantMode.A4W4_HIFLOAT4` | 3 |
| `qkv_quant_mode` | `QkvQuantMode.A16C16` | 0 |
| `qkv_quant_mode` | `QkvQuantMode.A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE` | 1 |
| `qkv_quant_mode` | `QkvQuantMode.A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR` | 2 |
| `qkv_quant_mode` | `QkvQuantMode.A8C8_QKV_HIFLOAT8_PER_TENSOR` | 3 |
| `cache_mode` | `CacheMode.PA_BSND` | 0 |
| `cache_mode` | `CacheMode.PA_NZ` | 1 |
| `rope_mode` | `RopeMode.NO_ROPE` | 0 |
| `rope_mode` | `RopeMode.ROPE_INTERLEAVE_HALF` | 1 |
| `rope_mode` | `RopeMode.ROPE_HALF` | 2 |

| `w_qr_quant_mode` | 支持的`qkv_quant_mode`值 |
| --- | --- |
| MXFP8（1） | 0、1、2 |
| HiF8（2） | 0、3 |
| HiF4（3） | 0、2 |

## 约束说明

- `T >= 0`；`dim`为1024～8192内的256倍数；`q_lora`为640、1024、1536或2048；`N`为1～128；`(Dn,Dr)`为`(128,64)`、`(192,64)`或`(256,0)`；KV低秩维度固定为512。
- `kv_cache`的Shape为`(block_num,block_size,1,Dcache)`：`block_num`为Cache块数，须为正整数；`block_size`为每个Cache块容纳的token数，合法取值为16、32、48、…、1024（含两端）。qkv_quant_mode=1仅支持PA_BSND（0），qkv_quant_mode=0/2/3支持PA_BSND/PA_NZ。MXFP8和HiF8输入形状为`(T,dim)`，HiF4为`(T,dim/2)`。
- 所有输入位于同一NPU。除Cache外均须连续；Cache内侧stride为`(Dcache,Dcache,1)`，且`stride(0) >= block_size*Dcache`，支持首轴间隙及非零storage offset。未命中槽位和页间空隙的字节保持不变。
- `qkv_quant_mode=1`时，Cache Tensor的FP8 dtype用作字节载体。每个槽位依次存放512字节E4M3FN NoPE、`2 * Dr`字节BFLOAT16 RoPE和16字节FLOAT32 descale。NoPE每128个元素为一组，读取时把解码后的FP8值乘以对应的组descale。
- 调用方需自行保证非负Cache索引小于`block_num*block_size`且唯一，算子不回读或检查索引值，越界可能会触发AICore error。负索引仅跳过Cache写入，对应token仍参与Q/QR及全局量化统计。
- `Dr=0`必须指定`NO_ROPE`；执行RoPE时sin/cos必须成对传入。禁用时可同时为None，若传入仍检查Shape及类型。
- `ROPE_INTERLEAVE_HALF (1)`按索引`(2i, 2i+1)`配对，旋转后的两个分量分别写入输出的前半区和后半区。`ROPE_HALF (2)`按索引`(i, i+Dr/2)`配对，旋转结果仍按前后半区存放。两种模式的`rope_sin`和`rope_cos`均为`(T, Dr)`，系数的列与输出的列对应。
- `norm_eps`转FLOAT32后须有限且大于0；`qr_scale/kvr_scale`须为有限FLOAT32，允许0和负数，均拒绝bool。qkv_quant_mode=2/3时，调用方须保证`quant_scale_kv`为有限值，允许0和负数。qkv_quant_mode=0/1时必须为None。算子只检查Tensor元数据。
- `T=0`仍校验元信息，按接口返回空输出，不启动计算Kernel，Cache不变。qkv_quant_mode=0、2、3的Cache宽度为`512+Dr`，qkv_quant_mode=1为`512+2*Dr+16`。
- 支持Decode/Prefill推理，原地更新`kv_cache`，不提供自动求导。输出和按阶段复用的临时空间由内部申请，无外部out/workspace参数；非空调用要求当前Stream具有有效MIX核资源。
- MXFP8激活和权重的descale必须为E8M0，不支持UINT8。MXFP8和HiF4权重descale的格式须与对应权重一致。NZ descale须为独立分配的FRACTAL_NZ Tensor，storage offset为0，底层存储大小须与descale数据量一致。HiF8权重无论使用ND还是NZ，权重descale均为ND FLOAT32；HiF4权重descale均为FLOAT32，按位存放32位scale字，须保留原始位模式。

## 确定性计算

默认支持确定性计算。

## 调用示例

以下三个示例均使用ND布局的MXFP8输入，各自包含导入、输入准备和调用，可分别复制运行。

### Eager

```python
import torch
import torch_npu
import cann_ops_transformer
from cann_ops_transformer.ops import quant_mla_prolog as prolog

torch.npu.set_device(0)
device = "npu:0"
T, dim, q_lora, N, Dn, Dr = 3, 1024, 1024, 4, 128, 64
bf16 = torch.bfloat16

# 准备ND输入；E8M0 scale的编码127表示缩放值1。
inputs = dict(
    x=torch.full((T, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wqa=torch.full((q_lora, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wqb=torch.full((N * (Dn + Dr), q_lora), 0.125).to(torch.float8_e4m3fn).to(device),
    wkva=torch.full((512 + Dr, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wkb=torch.full((N, Dn, 512), 0.125, dtype=bf16, device=device),
    descale_x=torch.full((T, dim // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wqa=torch.full((q_lora, dim // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wqb=torch.full((N * (Dn + Dr), q_lora // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wkva=torch.full((512 + Dr, dim // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    norm_weight_qa=torch.ones(q_lora, dtype=torch.float32, device=device),
    norm_weight_kva=torch.ones(512, dtype=torch.float32, device=device),
    kv_cache=torch.zeros((2, 128, 1, 512 + Dr), dtype=bf16, device=device),
    cache_index=torch.arange(T, dtype=torch.int64, device=device),
    rope_sin=torch.zeros((T, Dr), dtype=bf16, device=device),
    rope_cos=torch.ones((T, Dr), dtype=bf16, device=device),
)
attrs = {
    "w_qr_quant_mode": prolog.WQrQuantMode.A8W8_MXFP8,
    "qkv_quant_mode": prolog.QkvQuantMode.A16C16,
}
q, descale_q, qr, descale_qr = cann_ops_transformer.quant_mla_prolog(**inputs, **attrs)
torch.npu.synchronize()
print(q.shape, q.dtype)
```

### 图模式（ACLGraph）

```python
import torch
import torch_npu
import cann_ops_transformer
from cann_ops_transformer.ops import quant_mla_prolog as prolog

torch.npu.set_device(0)
device = "npu:0"
T, dim, q_lora, N, Dn, Dr = 3, 1024, 1024, 4, 128, 64
bf16 = torch.bfloat16

# 准备ND输入；E8M0 scale的编码127表示缩放值1。
inputs = dict(
    x=torch.full((T, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wqa=torch.full((q_lora, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wqb=torch.full((N * (Dn + Dr), q_lora), 0.125).to(torch.float8_e4m3fn).to(device),
    wkva=torch.full((512 + Dr, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wkb=torch.full((N, Dn, 512), 0.125, dtype=bf16, device=device),
    descale_x=torch.full((T, dim // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wqa=torch.full((q_lora, dim // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wqb=torch.full((N * (Dn + Dr), q_lora // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wkva=torch.full((512 + Dr, dim // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    norm_weight_qa=torch.ones(q_lora, dtype=torch.float32, device=device),
    norm_weight_kva=torch.ones(512, dtype=torch.float32, device=device),
    kv_cache=torch.zeros((2, 128, 1, 512 + Dr), dtype=bf16, device=device),
    cache_index=torch.arange(T, dtype=torch.int64, device=device),
    rope_sin=torch.zeros((T, Dr), dtype=bf16, device=device),
    rope_cos=torch.ones((T, Dr), dtype=bf16, device=device),
)
attrs = {
    "w_qr_quant_mode": prolog.WQrQuantMode.A8W8_MXFP8,
    "qkv_quant_mode": prolog.QkvQuantMode.A16C16,
}

# 在图捕获前完成首次调用。
prepared_outputs = cann_ops_transformer.quant_mla_prolog(**inputs, **attrs)
torch.npu.synchronize()

graph = torch.npu.NPUGraph()
with torch.npu.graph(graph):
    q, descale_q, qr, descale_qr = cann_ops_transformer.quant_mla_prolog(**inputs, **attrs)
graph.replay()
torch.npu.synchronize()
print(q.shape, q.dtype)
```

### 图模式（NPUGraph-EX）

将`cann_ops_transformer.quant_mla_prolog`或`cann_ops_transformer.ops.quant_mla_prolog`传给`torch.compile`。两种入口均支持MXFP8图编译和原地更新`kv_cache`。

```python
import torch
import torch_npu
import cann_ops_transformer
from cann_ops_transformer.ops import quant_mla_prolog as prolog

torch.npu.set_device(0)
device = "npu:0"
T, dim, q_lora, N, Dn, Dr = 3, 1024, 1024, 4, 128, 64
bf16 = torch.bfloat16

# 准备ND输入；E8M0 scale的编码127表示缩放值1。
inputs = dict(
    x=torch.full((T, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wqa=torch.full((q_lora, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wqb=torch.full((N * (Dn + Dr), q_lora), 0.125).to(torch.float8_e4m3fn).to(device),
    wkva=torch.full((512 + Dr, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wkb=torch.full((N, Dn, 512), 0.125, dtype=bf16, device=device),
    descale_x=torch.full((T, dim // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wqa=torch.full((q_lora, dim // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wqb=torch.full((N * (Dn + Dr), q_lora // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wkva=torch.full((512 + Dr, dim // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    norm_weight_qa=torch.ones(q_lora, dtype=torch.float32, device=device),
    norm_weight_kva=torch.ones(512, dtype=torch.float32, device=device),
    kv_cache=torch.zeros((2, 128, 1, 512 + Dr), dtype=bf16, device=device),
    cache_index=torch.arange(T, dtype=torch.int64, device=device),
    rope_sin=torch.zeros((T, Dr), dtype=bf16, device=device),
    rope_cos=torch.ones((T, Dr), dtype=bf16, device=device),
)
attrs = {
    "w_qr_quant_mode": prolog.WQrQuantMode.A8W8_MXFP8,
    "qkv_quant_mode": prolog.QkvQuantMode.A16C16,
}

# 在图捕获前完成首次调用。
prepared_outputs = cann_ops_transformer.quant_mla_prolog(**inputs, **attrs)
torch.npu.synchronize()

compiled = torch.compile(
    cann_ops_transformer.quant_mla_prolog,
    backend="npugraph_ex",
    fullgraph=True,
    dynamic=False,
    options={"force_eager": False, "clone_input": False},
)
compiled(**inputs, **attrs)  # 首次调用完成图捕获
q, descale_q, qr, descale_qr = compiled(**inputs, **attrs)  # 图回放
torch.npu.synchronize()
print(q.shape, q.dtype)
```
