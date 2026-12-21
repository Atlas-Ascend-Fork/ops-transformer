# KvCompressEpilog

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                       |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |
| <term>Atlas A3系列产品</term>     |    √     |
| <term>Atlas A2系列产品</term>     |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                              |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：在KV Cache的Epilog阶段对缓存进行原地压缩更新。算子将`bfloat16`激活值`x`量化压缩后，按`slot_mapping`将结果散写（scatter）到`cache`，`slot_mapping`中值为-1的token跳过不处理；`quant_mode=3/4/5/6/7/8`下取值越界的token静默跳过。支持九种量化模式：
  - `quant_mode=0/1`：对`x`逐组动态量化（Group-wise Dynamic Quantization）压缩为FP8（以`uint8`打包），`x`尾轴`d`的后64列为rope段、前`d-64`列为nope段，rope段保留为`bfloat16`；
  - `quant_mode=2`：rope段做HiF8**静态**量化（乘`x_scale`后取hifloat8），nope段做per-group **FLOAT4_E2M1动态**量化（`scale=组内amax/6`以`bfloat16`写出）；
  - `quant_mode=1`（<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>上承载INT8）：nope段（前448列，每64元素一组共7组）做INT8**对称动态**量化（`scale=组内amax/127`以`bfloat16`写出），rope段保留`bfloat16`原始位型，按`slot_mapping`散写；每token定长608B（rope 128B | nope 448B | scale 14B | pad 18B）。
  - `quant_mode=3`（MXFP8_BF16）：对`x`**整行**按`quant_group_size`（仅支持32）分组做MXFP8动态量化（E4M3FN/E5M2，`scale=组内amax/FP8_MAX`以`bfloat16`写出，`round_scale=true`时`scale`向上取到2的幂），无rope/nope拆分；
  - `quant_mode=4`（MXFP4_BF16）：对`x`**整行**做MXFP4动态量化（每两元素打包一字节E2M1，共享指数scale按位编码为`bfloat16`），`quant_group_size`支持16/32；
  - `quant_mode=5`（HiF4，仅<term>Ascend 960DT系列产品</term>支持）：对`x`**整行**按`quant_group_size`（固定64）分组做HiF4量化（HiF4两元素打包一字节），每组一个4字节共享指数scale（由组内amax与HiF4共享指数规则生成），`round_scale`不生效、`x_scale`须为1.0；
  - `quant_mode=6`（HiF8）：对`x`**整行**做HiF8**静态**量化（乘`x_scale`后取hifloat8），无per-group scale段，`quant_group_size`/`round_scale`不生效。
  - `quant_mode=7`（MXFP4_E8M0）：对整行输入做E2M1量化，每组存储1字节E8M0缩放因子。
  - `quant_mode=8`（MXFP8_E8M0）：对整行输入做E4M3FN或E5M2量化，每组存储1字节E8M0缩放因子。

- 计算公式：

  对`x`的最后一维（d轴）进行量化，记第g组为$x_g$：

  - `quant_mode=0/1`（group量化，FP8）：

    $$
    scale_g = \frac{\max(|x_g|)}{FP8\_MAX}, \quad q_i = \mathrm{round}\left(\frac{x_i}{scale_g}\right)
    $$

    `scale`分别以`bfloat16` / `float8_e8m0`存储（`round_scale=true`时`scale`向上取到2的幂）。

  - `quant_mode=2`（rope HiF8静态 + nope FLOAT4_E2M1动态，`FP4\_MAX=6.0`）：

    $$
    rope_i = \mathrm{hifloat8}(x_i \cdot x\_scale), \qquad
    scale_g = \frac{\max(|x_g|)}{FP4\_MAX}, \quad nope_i = \mathrm{FLOAT4\_E2M1}\left(\frac{x_i}{scale_g}\right)
    $$

    `scale`以`bfloat16`写出；该模式下`round_scale`不生效。

  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>上`quant_mode=1`承载INT8对称动态量化（量化值域[-128, 127]）：

    $$
    scale_g = \frac{\max(|x_g|)}{127}, \quad q_i = \mathrm{RNE}\left(\frac{x_i}{scale_g}\right)
    $$

    `d` 固定为 512；`amax_g=0` 时 `scale_g=1.0`；`scale`以`bfloat16`写出（单次 RNE 舍入）；rope段64列按`bfloat16`原始位型写出；行内pad 18B写0。

  - `quant_mode=3`（MXFP8_BF16全行，`group=32`，`FP8\_MAX`按cache dtype取448/57344）：

    $$
    scale_g = \frac{\max(|x_g|, 10^{-4})}{FP8\_MAX}, \quad q_i = \mathrm{round}\left(\frac{x_i}{scale_g}\right)
    $$

    `round_scale=true`时`scale`向上取到2的幂；行布局为`[dataCol 数据][scaleCol 个 bf16 scale]`（无pad，行尾不补齐）。

  - `quant_mode=4`（MXFP4_BF16全行）：以组内最大指数构造共享指数scale（`bfloat16`按位编码，含Inf/NaN/0位级修正），数据段两元素一字节E2M1（RNE）。

  - `quant_mode=5`（HiF4全行，`group=64`）：数据段两HiF4元素一字节，每组写出4字节共享指数scale（由组内amax与HiF4共享指数规则生成）；行布局为`[dataCol=d/2数据][scaleCol=d/64个fp32 scale槽位]`（无pad）。`round_scale`不生效，`x_scale`须为1.0。

  - `quant_mode=6`（HiF8全行静态）：整行共用属性`x_scale`，乘后取hifloat8，无per-group scale段；`quant_group_size`/`round_scale`不生效。

  - `quant_mode=7`（MXFP4_E8M0全行）：整行按$Q=32$个元素分组，量化为$F=\mathrm{E2M1}$。每两个元素打包成1字节，偶数下标元素占低4位。对于有限输入，取$M=6$、$L=6\times 2^{-126}$，计算公式如下：

    $$
    a_g = \max_{0 \le j < Q} |x_{g,j}|, \qquad
    k_g = \left\lceil \log_2\left(\frac{\max(a_g,L)}{M}\right) \right\rceil
    $$

    $$
    s_g = 2^{k_g}, \qquad b_g = k_g + 127, \qquad
    q_{g,j} = \mathrm{RNE}_{F}\left(\frac{x_{g,j}}{s_g}\right)
    $$

    其中，$x_{g,j}$为第$g$组中下标为$j$的元素，$M$为目标格式$F$的最大有限值，$L$为组最大绝对值的下限。每组将缩放因子$s_g$编码为1字节E8M0值$b_g$。$\mathrm{RNE}_{F}$表示舍入到格式$F$中最近的可表示值，恰好位于中点时取偶数编码。

  - `quant_mode=8`（MXFP8_E8M0全行）：计算公式同`quant_mode=7`，组长$Q$为32或128。E4M3FN取$M=448$，E5M2取$M=57344$。两种格式均取$L=10^{-4}$，每个量化元素占1字节。

<!-- list separator -->

- cache布局：

  - `quant_mode=3/4/5/6`：支持平铺二维`[N, concatCol]`（slot即行号，行只写`[data|scale]`、无pad）与分页四维`[blockNum, blockSize, 1, cacheCol]`（每token交错`[data|scale]`bundle，块尾/步长间隙不写）。

  - `quant_mode=7/8`：每个token占$R=V+d/Q$字节。`quant_mode=7`时数据占$V=d/2$字节，`quant_mode=8`时数据占$V=d$字节。组长$Q$由`quant_group_size`指定，每个token有$d/Q$组，每组存储1字节无符号E8M0编码$b_g$，对应缩放因子为$s_g=2^{b_g-127}$。未写入的槽位和行间隙保留原值。

    - 二维平铺`[N, R]`：共$N$个槽位，每行依次存放一个token的数据和缩放因子。
    - 四维分页`[B, H, 1, 8R]`：共$8BH$个槽位，每行先存放8份数据，再存放8份缩放因子。槽位`s`对应展平后的第`s // 8`行，在两个区域内的索引均为`s % 8`。

## 参数说明

| 参数名           | 输入/输出/属性 | 描述                                                             | 数据类型      | 数据格式 |
| ---------------- | -------------- |----------------------------------------------------------------| ------------- | -------- |
| cache            | 输入/输出      | 当前层的KV Cache，原地更新，即公式中的量化目标。`quant_mode=3/8`时为FLOAT8_E4M3FN/FLOAT8_E5M2，其余模式为UINT8。 | UINT8、FLOAT8_E4M3FN、FLOAT8_E5M2 | ND       |
| x                | 输入           | 待量化的激活输入，即公式中`x`。shape为[bs, d]。                                | BFLOAT16      | ND       |
| slot_mapping     | 输入           | token到cache slot的索引映射，值为 -1表示跳过该token。shape为[bs]。              | INT32、INT64  | ND       |
| cache            | 输出           | 原地更新后的KV Cache，与输入`cache`为同一tensor。                            | 同输入cache   | ND       |
| quant_group_size | 可选属性       | 量化分组大小。建议值为64。`quant_mode=2`时仅支持16/32/64，且要求`(d-64) % quant_group_size == 0`；`quant_mode=3`时仅支持32；`quant_mode=4`时支持16/32，且要求`d % quant_group_size == 0`；`quant_mode=5`时必须为64；`quant_mode=6`时忽略；`quant_mode=7`时仅支持32；`quant_mode=8`时支持32或128；<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>上`quant_mode=1`时必须为64。 | INT           | -        |
| quant_mode       | 可选属性       | 量化模式：0=group(bf16 scale)，1=group(e8m0 scale)，2=rope HiF8静态 + nope FLOAT4_E2M1动态，3=MXFP8_BF16全行，4=MXFP4_BF16全行，5=HiF4全尾轴（仅<term>Ascend 960DT系列产品</term>支持），6=HiF8全尾轴静态，7=MXFP4_E8M0全行，8=MXFP8_E8M0全行；1在<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>上承载nope INT8对称动态量化 + rope bf16。建议值为1。 | INT           | -        |
| round_scale      | 可选属性       | group模式下是否对每组scale向上取到2的幂。建议值为true。`quant_mode=2/4/5/6`下不生效。                  | BOOL          | -        |
| x_scale          | 可选属性       | `quant_mode=2`时为rope段HiF8静态量化的缩放系数；`quant_mode=6`时为整行HiF8静态量化的缩放系数；其余模式预留且必须为1.0。建议值为1.0。     | FLOAT         | -        |

## 约束说明

- <term>Ascend 960DT系列产品</term>支持`quant_mode=0/1/2/3/4/5/6/7/8`，<term>Ascend 950PR&950DT系列产品</term>支持`quant_mode=0/1/2/3/4/6/7/8`。
- `quant_mode=0/1/2`：`cache`仅支持四维`[blockNum, blockSize, 1, headDim]`（num_slots = blockNum × blockSize），倒数第二维固定为1；仅在blockNum维支持非连续。headDim须 ≥ 每行写出字节数kvCacheCol。`x`的最后一维（d轴）需满足`d % 64 == 0`且`64 < d ≤ 8192`。
- `quant_mode=3/4`：`cache`支持二维`[N, concatCol]`（平铺，slot即行号，尾轴须 ≥ `concatCol`，无 32B 取整要求）或四维`[blockNum, blockSize, 1, cacheCol]`（分页，尾轴须 ≥ `concatCol`，块步长由cache描述符view stride派生，连续时为`blockSize × cacheCol`）；`x`的最后一维需满足`0 < d ≤ 8192`、`d % quant_group_size == 0`且`d % 128 == 0`；`quant_mode=3`要求cache为float8_e4m3fn/float8_e5m2且group=32，`quant_mode=4`要求cache为uint8且group取16/32。
- `quant_mode=5/6`：`cache`为uint8，支持二维平铺或四维分页（布局规则同`quant_mode=3/4`）；行布局为`[data|scale]`，`quant_mode=5`的data=d/2字节、scale=(d/64)×4字节，`quant_mode=6`仅data=d字节。`x`的最后一维：`quant_mode=5`需满足`0 < d ≤ 8192`且`d % 64 == 0`，`quant_mode=6`仅需`0 < d ≤ 8192`。`quant_mode=5`还需`quant_group_size=64`、`x_scale=1.0`；`quant_mode=6`的`x_scale`为整行静态量化系数，可取任意值。
- `quant_mode=3/4/5/6`的四维分页cache**支持块间非连续**：块步长取view stride(0)，须不小于`blockSize × cacheCol`；32B对齐为建议值，不再强制；块内token按`[data|scale]`bundle紧凑排列，块间间隙保持原值。
- `quant_mode=2`时，`quant_group_size`仅支持16/32/64，且nope段长度`(d-64)`需能被`quant_group_size`整除；`x`需为`bfloat16`。
- `quant_mode=1`在<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>上承载INT8量化，其他`quant_mode`取值报错：`d`必须等于512、`quant_group_size`必须为64、`headDim`须 ≥ 608（kvCacheCol=608）；`round_scale`/`x_scale`不生效；<term>Ascend 950PR&950DT系列产品</term>上`quant_mode=1`为FP8(e8m0)量化。
- `slot_mapping`的维度应等于`x`的维度减1，即`slot_mapping`为`x`除最后一维外的所有维度展平。
- `slot_mapping`的有效索引范围为`[0, num_slots - 1]`，有效索引须唯一，重复时不保证结果正确性。索引为`-1`的token会被跳过。`quant_mode=3/4/5/6/7/8`时，所有越界索引均会被跳过。
- `quant_mode=7/8`时，须显式指定`quant_group_size`。`round_scale`仅支持`true`，`x_scale`仅支持默认值`1.0`。
  - `bs > 0`，`0 < d ≤ 8192`。`quant_group_size=32`时，`d`须为64的倍数。`quant_group_size=128`时，`d`须为128的倍数。
  - 二维cache`[N, R]`的步长为`(s, 1)`。当`N > 1`时，`s ≥ R`。四维cache的步长须为`(H*k, k, 8R, 1)`，且`k ≥ 8R`。

## 调用说明

| 调用方式  | 样例代码                                                                       | 说明                                                                        |
| --------- | ------------------------------------------------------------------------------ | --------------------------------------------------------------------------- |
| aclnn接口 | [test_aclnn_kv_compress_epilog](./examples/test_aclnn_kv_compress_epilog.cpp)   | 通过[aclnnKvCompressEpilog](./docs/aclnnKvCompressEpilog.md)调用KvCompressEpilog算子。 |
| 图模式    | -                                                                              | 通过[算子IR](./op_graph/kv_compress_epilog_proto.h)接入GE图模式调用KvCompressEpilog算子。 |
| PyTorch API | - | 通过[kv_compress_epilog](../../attention/kv_compress_epilog/docs/torchapi_kv_compress_epilog.md)接口调用kv_compress_epilog算子。 |
