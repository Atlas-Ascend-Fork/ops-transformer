# kv_compress_epilog

## 产品支持情况

<!-- npu="960" id1 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id7 -->

## 功能说明

- **接口功能**：

    在KV Cache的Epilog阶段对cache进行原地量化压缩更新，封装aclnnKvCompressEpilog，将BFLOAT16激活值x量化压缩后，按slot_mapping散写到cache，slot_mapping中值为-1的token跳过不处理，取值越界的token静默跳过。quant_mode=0/1/2下x尾轴d的后64列为rope段、前d-64列为nope段；quant_mode=3/4/5/6/7/8对整行量化（无rope/nope拆分）。支持九种量化模式：
  - `"fp8_bf16"`/`"fp8_e8m0"`（内部0/1）：逐组动态量化压缩为FP8（uint8打包），rope段保留BFLOAT16；两者区别仅为每组scale的表示（BFLOAT16 / e8m0）。
  - `"hifloat8_fp4"`（内部2）：rope段HiFloat8**静态**量化（乘x_scale后取HiFloat8），nope段per-group **float4_E2M1 动态**量化（scale=组内amax/6以BFLOAT16写出）。
  <!-- npu="A3,910b" id8 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：`"int8_bf16"`（内部1）的nope段（前448列，每64元素一组共7组）做INT8**对称动态**量化（scale=组内amax/127以BFLOAT16写出），rope段保留BFLOAT16；要求d=512。
  <!-- end id8 -->
  - `"nope_rope_fp8_bf16"`（内部3，枚举NOPE_ROPE_FP8_BF16）：对整行x按quant_group_size（仅支持32）做**MXFP8_BF16全行**动态量化（cache为float8_e4m3fn/float8_e5m2，scale=组内amax/FP8_MAX以BFLOAT16写出，round_scale=True时scale向上取到2的幂），无rope/nope拆分。
  - `"nope_rope_fp4_bf16"`（内部4，枚举NOPE_ROPE_FP4_BF16）：对整行x做**MXFP4_BF16全行**量化（每两元素一字节E2M1，共享指数scale按位编码为BFLOAT16，quant_group_size支持16/32，主场景为16）。
  <!-- npu="960" id16 -->
  - `"hifloat4"`（内部5，枚举HIFLOAT4）：对整行x做**HiF4全尾轴**量化（HiF4两元素打包一字节，quant_group_size固定64，每组一个4字节共享指数scale；cache为uint8），仅<term>Ascend 960DT系列产品</term>支持此量化模式；
  <!-- end id16 -->
  - `"hifloat8"`（内部6，枚举HIFLOAT8）：对整行x做**HiF8全尾轴静态**量化（乘x_scale后取HiF8，无per-group scale段；cache为uint8；quant_group_size与round_scale不生效）。
  - `"nope_rope_fp4_e8m0"`（内部7，枚举NOPE_ROPE_FP4_E8M0）：对整行x做**MXFP4_E8M0**量化，每组保存1字节E8M0缩放因子。
  - `"nope_rope_fp8_e8m0"`（内部8，枚举NOPE_ROPE_FP8_E8M0）：对整行x做**MXFP8_E8M0**量化，每组保存1字节E8M0缩放因子。

- 语义说明：

    底层aclnn接口对cacheRef为原地实现；本Python接口同为原地语义：直接在输入cache上更新，未被slot_mapping命中的行保留原值。schema中cache标注为`Tensor(a!)`，**本接口无返回值**，调用后直接使用入参cache。

## 函数原型

```python
cann_ops_transformer.kv_compress_epilog(cache, x, slot_mapping, *, quant_group_size=64, quant_mode="fp8_e8m0", round_scale=True, x_scale=1.0) -> None
```

## 参数说明

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>cache</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>当前层的KV Cache，原地更新。<code>quant_mode=0/1/2</code>仅支持四维分页<code>[blockNum, blockSize, 1, headDim]</code>（num_slots = blockNum × blockSize）；<code>quant_mode=3/4/5/6</code>支持二维平铺<code>[N, concatCol]</code>或四维分页<code>[blockNum, blockSize, 1, cacheCol]</code>。<b>尾轴须 ≥ 每行写出字节数</b>（见约束说明）；分页布局仅在blockNum维支持非连续，2D平铺支持行stride非连续。<br><code>quant_mode=7/8</code>：二维<code>[N, R]</code>步长为<code>(s, 1)</code>，N &gt; 1时s ≥ R；四维<code>[B, H, 1, 8R]</code>步长为<code>(H*k, k, 8R, 1)</code>，k ≥ 8R。R为每个token含缩放因子的总字节数。数据格式为$ND$。</td>
        <td>uint8、float8_e4m3fn、float8_e5m2</td>
        <td>2D(N, concatCol)或4D(blockNum, blockSize, 1, cacheCol)<br>quant_mode=7/8：(N, R)或(B, H, 1, 8R)</td>
    </tr>
    <tr>
        <td>x</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>待量化的激活输入，quant_mode=0/1/2时d需满足d % 64 == 0且64 < d ≤ 8192；quant_mode=3/4时d需满足0 < d ≤ 8192、d % quant_group_size == 0且d % 128 == 0；quant_mode=5时d需满足0 < d ≤ 8192且d % 64 == 0；quant_mode=6时d仅需0 < d ≤ 8192。quant_mode=7/8时，0 &lt; d ≤ 8192。quant_group_size=32时，d须为64的倍数；quant_group_size=128时，d须为128的倍数。数据格式为$ND$。</td>
        <td>BFLOAT16</td>
        <td>(bs, d)</td>
    </tr>
    <tr>
        <td>slot_mapping</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>token到cache slot的索引映射，元素取值范围[-1, num_slots - 1]（num_slots为cache可容纳的token数），-1表示跳过该token；维度需等于x的维度减1。数据格式为$ND$。</td>
        <td>int32、int64</td>
        <td>(bs)</td>
    </tr>
    <tr>
        <td>quant_group_size</td>
        <td>int</td>
        <td>可选</td>
        <td>量化分组大小，默认值64，quant_mode=0/1时内核固定按64处理；quant_mode=2时仅支持16/32/64，且要求(d-64) % quant_group_size == 0；quant_mode=3时仅支持32；quant_mode=4时支持16/32；quant_mode=5时必须为64；quant_mode=6时忽略该属性；quant_mode=7时仅支持32；quant_mode=8时支持32或128。</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>quant_mode</td>
        <td>str</td>
        <td>可选</td>
        <td>量化模式（字符串，大小写不敏感；TorchNPU内部经枚举映射为算子侧int）。默认值<code>"fp8_e8m0"</code>。各模式中 <code>"fp8_bf16"</code> 与 <code>"fp8_e8m0"</code> 为同一种per-group FP8 量化方法（nope段逐组动态量化为FP8（e4m3）并打包进uint8，rope段保留bfloat16），仅scale表示不同。可选值与含义：
            <ul>
                <li><code>"fp8_bf16"</code>（内部0）：per-group FP8量化，组大小由quant_group_size决定（内核固定按64），每组一个<b>BFLOAT16</b> scale。</li>
                <li><code>"fp8_e8m0"</code>（内部1）：per-group FP8量化，每组一个<b>e8m0</b>（2的幂指数）scale，即MX-FP8微缩放。</li>
                <li><code>"hifloat8_fp4"</code>（内部2）：rope段（尾轴后64列）HiF8<b>静态</b>量化（乘x_scale后取HiFloat8）；nope段（前d-64列）per-group <b>FLOAT4_E2M1动态</b>量化（scale=组内amax/6，以BFLOAT16写出）。</li>
                <li><code>"int8_bf16"</code>（内部1）：nope段（前448列，每64元素一组共7组）<b>INT8对称动态</b>量化（scale=组内amax/127，以BFLOAT16写出），rope段保留BFLOAT16原始位型；要求d=512、headDim≥608，每token行定长608B。</li>
                <li><code>"nope_rope_fp8_bf16"</code>（内部3）：整行MXFP8_BF16量化（枚举NOPE_ROPE_FP8_BF16=3，覆盖nope+rope全行，x为BFLOAT16），cache须为float8_e4m3fn/float8_e5m2，quant_group_size仅支持32，cache支持2D平铺/4D分页布局。</li>
                <li><code>"nope_rope_fp4_bf16"</code>（内部4）：整行MXFP4_BF16量化（枚举NOPE_ROPE_FP4_BF16=4），cache须为uint8，quant_group_size支持16/32，cache支持2D平铺/4D分页布局（主场景group=16）。</li>
                <li><code>"hifloat4"</code>(内部5)：整行HiF4量化（枚举HIFLOAT4=5），cache须为uint8，quant_group_size固定64，每组一个4字节共享指数scale，cache支持2D平铺/4D分页布局。</li>
                <li><code>"hifloat8"</code>(内部6)：整行HiF8静态量化（枚举HIFLOAT8=6），cache须为uint8，整行共用x_scale，无per-group scale段，quant_group_size/round_scale不生效，cache支持2D平铺/4D分页布局。</li>
                <li><code>"nope_rope_fp4_e8m0"</code>（7）整行MXFP4_E8M0量化，cache支持二维平铺或四维分页布局。</li>
                <li><code>"nope_rope_fp8_e8m0"</code>（8）整行MXFP8_E8M0量化，cache支持二维平铺或四维分页布局。</li>
            </ul>
            下文约束说明中出现的quant_mode=0/1/2/3/4/5/6/7/8指上表对应的内部int取值（int8_bf16与fp8_e8m0同为1，按平台分流）。</td>
        <td>STR</td>
        <td>-</td>
    </tr>
    <tr>
        <td>round_scale</td>
        <td>bool</td>
        <td>可选</td>
        <td>group模式下是否对每组scale向上取到2的幂。默认值True，quant_mode=2/4/5/6及A2/A3的int8_bf16下不生效。</td>
        <td>bool</td>
        <td>-</td>
    </tr>
    <tr>
        <td>x_scale</td>
        <td>float</td>
        <td>可选</td>
        <td>quant_mode=2时为rope段HiF8静态量化的缩放系数；quant_mode=6时为整行HiF8静态量化的缩放系数；quant_mode=0/1下预留未使用（A2/A3的int8_bf16亦不生效）；quant_mode=3/4/5下为保留参数，须为1.0。默认值1.0。</td>
        <td>float</td>
        <td>-</td>
    </tr>
</tbody>
</table>

<!-- npu="960" id9 -->
- <term>Ascend 960DT系列产品</term>：
  - cache数据类型：quant_mode=0/1/2/4/5/6/7时为uint8，quant_mode=3/8时为float8_e4m3fn或float8_e5m2。
  - quant_mode支持0/1/2/3/4/5/6/7/8。
<!-- end id9 -->
<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT系列产品</term>：
  - cache数据类型：quant_mode=0/1/2/4/6/7时为uint8，quant_mode=3/8时为float8_e4m3fn或float8_e5m2。
  - quant_mode支持0/1/2/3/4/6/7/8。
<!-- end id10 -->
<!-- npu="A3,910b" id11 -->
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
  - cache数据类型仅支持uint8。
  - quant_mode=1时，x的最后一维d必须等于512。
<!-- end id11 -->
<!-- npu="A3,910b" id15 -->
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
  - quant_group_size：quant_mode=1（int8_bf16）时必须为64。
  - quant_mode：int8_bf16（内部1）仅本系列产品承载。
<!-- end id15 -->

## 返回值说明

该接口无返回值。计算结果直接原地写回输入张量`cache`，`cache`在计算后shape和dtype保持不变；未被`slot_mapping`命中的行保留原值。

## 约束说明

- 该接口支持推理场景下使用。
- 该接口支持单算子模式和TorchAir图模式调用（经graph_convert注册的GE converter下沉为KvCompressEpilog算子，eager与图模式结果一致）。
- `quant_mode=0/1/2`：cache仅支持四维shape `[blockNum, blockSize, 1, headDim]`，倒数第二维固定为1（每token一个压缩向量）。`quant_mode=3/4/5/6`：cache支持2D平铺或4D分页，详见上方参数表与约束说明。
- cache非连续：quant_mode=0/1/2仅blockNum维支持非连续，block内（blockSize、headDim维）须连续；quant_mode=3/4/5/6的2D平铺支持行stride非连续，4D分页支持blockNum维非连续（块内须连续）。
- headDim约束：cache末维headDim必须 ≥ 每行写出字节数kvCacheCol = 对齐(concatCol)，concatCol按量化模式计算：
  - quant_mode=0/1：concatCol = (d−64) + 128 + ⌈(d−64)/64⌉ × scaleBytes，scaleBytes为mode0=2、mode1=1。
  - quant_mode=2：concatCol = 64 + (d−64)/2 + (d−64)/quant_group_size × 2。
  - quant_mode=1（A2/A3）：kvCacheCol 恒为 608（rope 128B | nope 448B | scale 14B | pad 18B）。
  - quant_mode=3/4/5/6：kvCacheCol = concatCol = dataCol + (d/quant_group_size)×scaleElemBytes（无pad；dataCol：quant_mode=3/6取d、quant_mode=4/5取d/2；scaleElemBytes：quant_mode=3/4为2、quant_mode=5为4、quant_mode=6无scale段即为d）；
  - 对齐规则：quant_mode=1不补齐，kvCacheCol = concatCol；quant_mode=0/2按32字节对齐，kvCacheCol = ⌈concatCol / 32⌉ × 32字节。
  - 示例：d=512、quant_mode=1 → kvCacheCol=583 → headDim ≥ 583（示例中取640）；quant_mode=1（A2/A3）→ kvCacheCol=608 → headDim ≥ 608。
- slot_mapping的维度应等于x的维度减1，即slot_mapping为x除最后一维外的所有维度展平。
- x的最后一维（d轴）：quant_mode=0/1/2需满足d % 64 == 0且64 < d ≤ 8192，按每64个元素一组进行逐组量化。
- quant_mode=3/4时，x的最后一维（d轴）需满足0 < d ≤ 8192、d % quant_group_size == 0且d % 128 == 0（整行量化，无rope/nope拆分）。
- quant_mode=2时，quant_group_size仅支持16/32/64，且nope段长度(d-64)需能被quant_group_size整除。
- quant_mode=6时，x的最后一维（d轴）需满足0 < d ≤ 8192（无需64对齐）、quant_mode=6时quant_group_size与round_scale不生效、x_scale为整行静态量化系数。
<!-- npu="960" id12 -->
- <term>Ascend 960DT系列产品</term>上quant_mode支持0/1/2/3/4/5/6/7/8，quant_mode=5时，x的最后一维（d轴）需满足0 < d ≤ 8192且d % 64 == 0、quant_group_size必须为64、x_scale必须为1.0、round_scale不生效。
<!-- end id12 -->
<!-- npu="950" id13 -->
- <term>Ascend 950PR&950DT系列产品</term>上quant_mode=1为group（e8m0）量化，quant_mode支持0/1/2/3/4/6/7/8。
<!-- end id13 -->
<!-- npu="A3,910b" id14 -->
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>上，quant_mode仅支持1（INT8量化）：d必须等于512、quant_group_size必须为64、headDim须 ≥ 608；round_scale/x_scale不生效，其他取值报错。
<!-- end id14 -->
- `slot_mapping`的有效索引范围为`[0, num_slots - 1]`，有效索引须唯一，重复时不保证结果正确性。索引为`-1`的token会被跳过。`quant_mode=3/4/5/6/7/8`时，所有越界索引均会被跳过。
- quant_mode=7/8时，须显式指定`quant_group_size`（组长Q）。
  - `x[bs, d]`和`slot_mapping[bs]`均支持非连续Tensor。`bs > 0`，`0 < d ≤ 8192`。`quant_group_size=32`时，`d`须为64的倍数。`quant_group_size=128`时，`d`须为128的倍数。
  - `round_scale`仅支持`True`，`x_scale`仅支持默认值`1.0`。
  - 每个token占`R = V + d/Q`字节。`d`为输入`x`的最后一维大小，即每个token的元素个数。`V`为每个token的量化数据字节数，不含缩放因子。`quant_mode=7`时`V = d/2`，`quant_mode=8`时`V = d`。缩放因子共占`d/Q`字节。
  - 二维缓存`[N, R]`的步长为`(s, 1)`。当`N > 1`时，`s ≥ R`，行间隙保持原值。四维缓存`[B, H, 1, 8R]`的步长为`(H*k, k, 8R, 1)`，`k ≥ 8R`。每行先存放8份数据，再存放8份缩放因子。二维和四维缓存分别可容纳`N`和`8 × B × H`个token。

## 确定性计算

默认支持确定性计算。

## 调用说明

- 单算子模式调用

    ```python
    import torch
    import torch_npu
    from cann_ops_transformer.ops import kv_compress_epilog

    # cache为四维 [blockNum, blockSize, 1, headDim]，num_slots = blockNum*blockSize
    # headDim须 >= kvCacheCol（d=256/quant_mode=1 时kvCacheCol=323，取head_dim=384 满足）
    block_num, block_size, head_dim = 128, 16, 384
    bs, d = 1024, 256

    cache = torch.zeros(block_num, block_size, 1, head_dim, dtype=torch.uint8).npu()
    x = torch.randn(bs, d, dtype=torch.bfloat16).npu()
    slot_mapping = torch.arange(bs, dtype=torch.int32).npu()

    kv_compress_epilog(
        cache, x, slot_mapping, quant_group_size=64, quant_mode="fp8_e8m0", round_scale=True, x_scale=1.0)
    print(cache.shape, cache.dtype)
    ```

- 图模式（TorchAir）调用

    复用上面单算子示例构造的cache/x/slot_mapping，用torchair后端编译后调用即可：

    ```python
    import torchair

    class KvCompressEpilogModel(torch.nn.Module):
        def forward(self, cache, x, slot_mapping):
            kv_compress_epilog(
                cache, x, slot_mapping,
                quant_group_size=64, quant_mode="fp8_e8m0", round_scale=True, x_scale=1.0)
            return cache

    model = KvCompressEpilogModel().npu()
    npu_backend = torchair.get_npu_backend()
    model = torch.compile(model, backend=npu_backend, dynamic=False)
    model(cache, x, slot_mapping)
    print(cache.shape, cache.dtype)
    ```
