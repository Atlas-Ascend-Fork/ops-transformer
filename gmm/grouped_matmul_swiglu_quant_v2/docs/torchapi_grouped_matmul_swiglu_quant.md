# grouped_matmul_swiglu_quant

## 产品支持情况

<!-- npu="960" id12 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id12 -->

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

- **接口功能**：`cann_ops_transformer.grouped_matmul_swiglu_quant`融合GroupedMatmul、dequant、SwiGLU和quant，支持FRACTAL_NZ权重的MX A8W8、MX A8W4、MX A4W4、A8HIF4和HIF4HIF4量化场景；MX A8W8/A4W4支持单个批量Tensor或E个逐expert Tensor，且`swiglu_mode`必须显式设置为2。

  <!-- npu="950" id16 -->
  - <term>Ascend 950PR&950DT系列产品</term>：不支持A8HIF4和HIF4HIF4这两个场景。
  <!-- end id16 -->

- **计算公式**：

  对`group_list`指定的每个expert，先执行GroupedMatmul并完成MX分块反量化：

  $$
  C_i[m,n]=\sum_{k=0}^{K-1}\left(X_i[m,k]\cdot s_i^X[m,\lfloor k/32\rfloor]\right)\left(W_i[k,n]\cdot s_i^W[\lfloor k/32\rfloor,n]\right)
  $$

  其中$W_i$为逻辑上的`[K,N]`权重，$s_i^X$和$s_i^W$为解码后的逻辑scale，MX量化场景每32个K元素共用一个scale；HIFLOAT4侧每64个K元素使用一个专用scale。MX缩放发生在K方向求和之前，不能将随K变化的scale移到matmul结果之后相乘。

  再将$C_i$沿最后一维前后均分为$x_{glu}$和$x_{linear}$，按`swiglu_mode=2`计算：

  $$
  x_{glu}=\min(x_{glu}, clampLimit)
  $$

  $$
  x_{linear}=\operatorname{clip}(x_{linear}, -clampLimit, clampLimit)
  $$

  $$
  S_i=x_{glu}\cdot \operatorname{sigmoid}(gluAlpha\cdot x_{glu})\cdot(x_{linear}+gluBias)
  $$

  MX A8W4可选传入FP32平滑量化因子`(E,N/2)`，此时令$T_i[m,j]=S_i[m,j]\times smooth\_scale[i,j]$；未传入时令$T_i=S_i$。MX A8W8/A4W4分支不支持smooth。

  A4W4将$S_i$按最近偶数舍入为BF16中间值，再按下文目标类型对应规则执行FP4/FP8量化。A8W8/A8W4将$T_i$按最近偶数舍入转为BF16，沿输出N轴每32个元素构成一组并执行MXFP8动态量化，输出`y`和`y_scale`；每64个元素存储两个E8M0 scale。设组内BF16值为$V_j$，最大绝对值为$a=\max_j|V_j|$。MXFP8输出为`torch.float8_e4m3fn`，最大有限值448；FP4 E2M1和E1M2输出的最大有限值分别为6和1.75，通用公式见“MX A4W4场景”。对处于正常可表示范围的非零有限$a$，`scale_alg`决定共享scale的计算方式：

  - `scale_alg=0`（OCP）：使用最大值的指数，不向上进位。

    $$
    e_{\mathrm{OCP}}=\lfloor\log_2 a\rfloor-8,\qquad y\_scale=2^{e_{\mathrm{OCP}}}
    $$

  - `scale_alg=1`（cuBLAS）：先除以目标类型最大有限值，再对缩放比的指数向上取整。

    $$
    r=\frac{a}{448},\qquad e_{\mathrm{cuBLAS}}=\lceil\log_2 r\rceil,\qquad y\_scale=2^{e_{\mathrm{cuBLAS}}}
    $$

  两种算法均使用各组的共享scale量化每个元素：

  $$
  y_j=\operatorname{cast}_{\mathrm{FLOAT8\_E4M3FN},\mathrm{rint}}\!\left(V_j\times\operatorname{BF16}\!\left(\frac{1}{y\_scale}\right)\right)
  $$

  scale以`torch_npu.float8_e8m0fnu`存储。`dst_type_max=0.0`表示使用FLOAT8_E4M3FN默认最大值448，并非以0为除数。

## 函数原型

```python
cann_ops_transformer.grouped_matmul_swiglu_quant(
    x,
    weight,
    weight_scale,
    x_scale,
    group_list,
    *,
    smooth_scale=None,
    weight_assist_matrix=None,
    bias=None,
    dequant_mode=2,
    dequant_dtype=6,
    quant_mode=2,
    quant_dtype=None,
    group_list_type=0,
    tuning_config=None,
    x_dtype=None,
    weight_dtype=None,
    weight_scale_dtype=None,
    x_scale_dtype=None,
    swiglu_mode=None,
    clamp_limit=None,
    glu_alpha=None,
    glu_bias=None,
    round_mode="rint",
    scale_alg=0,
    dst_type_max=0.0,
) -> (Tensor, Optional[Tensor])
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | 左矩阵，仅支持非转置输入。A4W4和HIF4HIF4使用每字节两个值的packed格式。 | `torch.float8_e4m3fn`、`torch.float4_e2m1fn_x2`，或显式指定FP4逻辑类型的`torch.int8`/`torch.uint8`，或承载HIFLOAT4<sup>1</sup>的`torch.uint8` | A8W8/A8W4/A8HIF4为`(M,K)`；A4W4/HIF4HIF4载体为`(M,K/2)` |
| `weight` | List[Tensor] | 必选 | 右矩阵TensorList，所有Tensor须为FRACTAL_NZ格式。MX A8W8/A4W4支持一个三维批量Tensor，或E个二维expert Tensor；MX A8W4及A8HIF4/HIF4HIF4场景仅支持一个批量Tensor。MX A8W8/A4W4支持非转置和转置布局；MX A8W4及A8HIF4/HIF4HIF4场景仅支持转置WeightNZ及配套转置weight_scale view，不支持其他任意非连续view。 | `torch.float8_e4m3fn`、`torch.float4_e2m1fn_x2`（MX A8W4/A4W4），或承载FP4的`torch.int8`/`torch.uint8`、承载HIFLOAT4<sup>1</sup>的`torch.uint8` | 批量为3维，逐expert为2维，具体见约束说明 |
| `weight_scale` | List[Tensor] | 必选 | `weight`的MX量化scale，TensorList长度和组织形式须与weight一致。E8M0支持`torch_npu.float8_e8m0fnu`，或使用`torch.int8`/`torch.uint8`承载并通过`weight_scale_dtype`指定`torch_npu.float8_e8m0fnu`；HIFLOAT4_SCALE使用`torch.int32`承载，通过`weight_scale_dtype`指定逻辑类型；转置属性需与`weight`一致。 | `torch_npu.float8_e8m0fnu`、`torch.int8`、`torch.uint8`（逻辑类型为`torch_npu.float8_e8m0fnu`），`torch.int32`<sup>1</sup>（逻辑类型为HIFLOAT4_SCALE<sup>1</sup>） | 批量为4维，逐expert为3维，具体见约束说明 |
| `x_scale` | Tensor | 必选 | `x`的MX量化scale。E8M0支持`torch_npu.float8_e8m0fnu`，或使用`torch.int8`/`torch.uint8`承载并通过`x_scale_dtype`指定`torch_npu.float8_e8m0fnu`；HIFLOAT4_SCALE使用`torch.int32`承载，通过`x_scale_dtype`指定逻辑类型。 | `torch_npu.float8_e8m0fnu`、`torch.int8`、`torch.uint8`（逻辑类型为`torch_npu.float8_e8m0fnu`），`torch.int32`<sup>1</sup>（逻辑类型为HIFLOAT4_SCALE<sup>1</sup>） | E8M0为`(M,ceil(K/64),2)`，HIFLOAT4_SCALE为`(M,ceil(K/64),1)` |
| `group_list` | Tensor | 必选 | 分组信息，长度为expert数E，其语义由`group_list_type`决定。 | `torch.int64` | `(E,)` |
| `smooth_scale` | Tensor | 可选 | 平滑量化因子，默认值为`None`。仅MX A8W4支持，必须是与x同NPU的ND Tensor，按expert逐元素乘；不支持`(E,)`广播。旧MXFP8仍须为`None`。 | `torch.float32` | `(E,N/2)` |
| `weight_assist_matrix` | List[Tensor] | 可选 | 权重辅助矩阵，默认值为`None`。当前场景不支持，仅支持`None`或空List。 | - | - |
| `bias` | List[Tensor] | 可选 | 矩阵乘偏置列表，默认值为`None`。接口与GroupedMatmul保持一致；当前场景不支持有效bias，仅支持`None`或空List。 | - | - |
| `dequant_mode` | int | 可选 | 反量化模式，默认值为2；MX量化场景及A8HIF4使用2，HIF4HIF4须传3。 | - | - |
| `dequant_dtype` | torch.dtype/int | 可选 | GroupedMatmul中间结果类型，默认值为`6`（表示`torch.float32`）。 | - | - |
| `quant_mode` | int | 可选 | 输出量化模式，默认值为2；MX量化场景及A8HIF4使用2，HIF4HIF4须传3。 | - | - |
| `quant_dtype` | torch.dtype/int | 可选 | 输出`y`的数据类型，默认值为`None`，根据输入推导：A8W8/A8W4使用`torch.float8_e4m3fn`，A4W4默认使用`torch.float8_e4m3fn`，也可显式选择FLOAT4_E2M1、FLOAT4_E1M2或FLOAT8_E4M3FN输出；FLOAT4_E2M1可传`torch_npu.float4_e2m1fn_x2`或296，FLOAT4_E1M2可传`torch_npu.float4_e1m2fn_x2`或297；HIF4HIF4默认输出HIFLOAT4，也可显式传298。 | - | - |
| `group_list_type` | int | 可选 | `group_list`的解释方式，默认值为0，0表示cumsum，1表示count。 | - | - |
| `tuning_config` | List[int] | 可选 | 调优参数，默认值为`None`。当前场景不支持，仅支持`None`或空List。 | - | - |
| `x_dtype` | torch.dtype/int | 可选 | `x`的逻辑数据类型，默认值为`None`。MXFP8场景无需传入；A4W4字节载体须显式指定对应FP4类型，E2M1可传`torch_npu.float4_e2m1fn_x2`或296，原生`torch.float4_e2m1fn_x2`可省略；E1M2可传`torch_npu.float4_e1m2fn_x2`或297，HIFLOAT4传298。 | - | - |
| `weight_dtype` | torch.dtype/int | 可选 | `weight`的逻辑数据类型，默认值为`None`。MXFP8场景无需传入；MX A8W4/A4W4可用原生`torch.float4_e2m1fn_x2`，或`torch.int8`/`torch.uint8`打包存储并显式指定相应FP4逻辑类型，E2M1可传`torch_npu.float4_e2m1fn_x2`或296。每字节承载两个FP4，E1M2可传`torch_npu.float4_e1m2fn_x2`或297，HIFLOAT4传298。桥接层不做数值转换或重排。 | - | - |
| `weight_scale_dtype` | torch.dtype/int | 可选 | `weight_scale`的逻辑数据类型，默认值为`None`，根据对应输入类型推导为E8M0或HIFLOAT4_SCALE；HIFLOAT4_SCALE可显式传299。 | - | - |
| `x_scale_dtype` | torch.dtype/int | 可选 | `x_scale`的逻辑数据类型，默认值为`None`，根据对应输入类型推导为E8M0或HIFLOAT4_SCALE；HIFLOAT4_SCALE可显式传299。 | - | - |
| `swiglu_mode` | int | 可选 | SwiGLU计算模式，默认值为`None`。当前Torch Extension要求显式传入2：沿最后一维前后分半，前半为激活分支，后半为线性分支。 | - | - |
| `clamp_limit` | float | 可选 | SwiGLU裁剪上限，默认值为`None`，此时按7.0处理。必须为有限、可由`torch.float32`表示且转换后仍大于0的值；激活分支上限为`clamp_limit`，线性分支范围为`[-clamp_limit, clamp_limit]`。 | - | - |
| `glu_alpha` | float | 可选 | Sigmoid输入的缩放系数，默认值为`None`，此时按1.702处理。必须为有限且可由`torch.float32`表示的值。 | - | - |
| `glu_bias` | float | 可选 | 线性分支的偏置，默认值为`None`，此时按1.0处理。必须为有限且可由`torch.float32`表示的值。 | - | - |
| `round_mode` | str | 可选 | MX量化舍入模式，默认值为`"rint"`，支持`"rint"`或空字符串（按`"rint"`处理）；不接受内嵌NUL字符或`None`。 | - | - |
| `scale_alg` | int | 可选 | MX量化scale算法，默认值为0，0表示OCP实现，1表示cuBLAS实现；当前仅支持0或1；A4W4按目标类型执行量化；两种HIFLOAT4相关组合仅支持scale_alg=0。 | - | - |
| `dst_type_max` | float | 可选 | 表示目标数据类型的最大值，默认值为0.0。当前仅支持0.0，按目标类型执行量化。 | - | - |

<!-- npu="950" id18 -->
- <term>Ascend 950PR&950DT系列产品</term>：
  - 上表数据类型列中的角标“1”代表该系列不支持的数据类型。
  - 不支持A8HIF4和HIF4HIF4这两个场景，不支持`dequant_mode=3`和`quant_mode=3`。
<!-- end id18 -->

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `y` | Tensor | 必选 | SwiGLU结果；A8W8/A8W4/A8HIF4输出MXFP8，A4W4支持FP4或FP8量化输出；HIF4HIF4输出HIFLOAT4。 | `torch.float8_e4m3fn`、承载FP4的`torch.uint8`、承载HIFLOAT4<sup>1</sup>的`torch.uint8` | 2 |
| `y_scale` | Optional[Tensor] | 可选 | A8W8/A8W4/A4W4及A8HIF4返回MX量化scale；HIF4HIF4返回HIFLOAT4_SCALE。 | `torch_npu.float8_e8m0fnu`、承载HIFLOAT4_SCALE<sup>1</sup>的`torch.int32`<sup>1</sup> | 3 |

<!-- npu="950" id19 -->
- <term>Ascend 950PR&950DT系列产品</term>：
  - 上表数据类型列中的角标“1”代表该系列不支持的数据类型。
  - 不支持A8HIF4和HIF4HIF4这两个场景。
<!-- end id19 -->

## 约束说明

### 公共约束

- 适用场景：支持训练和推理场景。
- 调用方式：支持单算子模式调用。
- `group_list`约束：shape为`(E,)`，数据类型为`torch.int64`，`E`为expert数量，取值范围为`[1, 1024]`。
  - `group_list_type=0`时，`group_list`表示每个group在M轴上的累计结束位置，数值必须非负、单调不递减且不大于M。
  - `group_list_type=1`时，`group_list`表示每个group的M轴长度，数值必须非负且总和不大于M。
  - `group_list`未指定的`y`区域不参与计算；对应的`y_scale`尾行按契约填充0。
- 空Tensor规则（适用于MX A8W8、MX A8W4和MX A4W4）：`M=0`或`N=0`时，返回的`y`和`y_scale`均为空Tensor，不执行计算kernel，此时允许`K=0`；仅`K=0`且`M`、`N`均非0时报错。正数`K`须满足对应场景的对齐约束，必填输入、dtype、format、shape和属性仍须合法。
- 布局术语说明：下述各场景表中，`source shape`指构造转置view之前的源Tensor形状，`view shape`指实际传入的Tensor形状，`view stride`指各维度索引增加1时对应的元素偏移量，`storage shape`指底层存储形状（按ACL逻辑元素计数）。转置场景先对源`weight`执行`npu_format_cast(..., 29)`再执行`transpose(-1, -2)`，对源`weight_scale`执行`transpose(-3, -2)`。

### MX A8W8场景

- **数据类型**：

  | 场景 | x | weight | x_scale | weight_scale | y | y_scale | dequant_mode | quant_mode |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | MX A8W8 | `torch.float8_e4m3fn` | `torch.float8_e4m3fn` | `torch_npu.float8_e8m0fnu`或`torch.int8`/`torch.uint8`（`x_scale_dtype`指定`torch_npu.float8_e8m0fnu`） | `torch_npu.float8_e8m0fnu`或`torch.int8`/`torch.uint8`（`weight_scale_dtype`指定`torch_npu.float8_e8m0fnu`） | `torch.float8_e4m3fn` | `torch_npu.float8_e8m0fnu` | 2 | 2 |

- **Shape与布局**：

  | 参数名 | weight组织形式 | 方向 | source shape | view shape | view stride | storage shape |
  | --- | --- | --- | --- | --- | --- | --- |
  | `x` | - | 非转置 | `(M, K)` | `(M, K)` | `(K, 1)` | `(M, K)` |
  | `x_scale` | - | 非转置 | `(M, ceil(K / 64), 2)` | `(M, ceil(K / 64), 2)` | `(ceil(K / 64) * 2, 2, 1)` | `(M, ceil(K / 64), 2)` |
  | `weight` | 单Tensor | 非转置 | `(E, K, N)` | `(E, K, N)` | `(K * N, N, 1)` | `(E, ceil(N / 32), ceil(K / 16), 16, 32)` |
  | `weight` | 单Tensor | 转置 | `(E, N, K)` | `(E, K, N)` | `(K * N, 1, K)` | `(E, ceil(K / 32), ceil(N / 16), 16, 32)` |
  | `weight` | 多Tensor（每个） | 非转置 | `(K, N)` | `(K, N)` | `(N, 1)` | `(ceil(N / 32), ceil(K / 16), 16, 32)` |
  | `weight` | 多Tensor（每个） | 转置 | `(N, K)` | `(K, N)` | `(1, K)` | `(ceil(K / 32), ceil(N / 16), 16, 32)` |
  | `weight_scale` | 单Tensor | 非转置 | `(E, ceil(K / 64), N, 2)` | `(E, ceil(K / 64), N, 2)` | `(ceil(K / 64) * N * 2, N * 2, 2, 1)` | `(E, ceil(K / 64), N, 2)` |
  | `weight_scale` | 单Tensor | 转置 | `(E, N, ceil(K / 64), 2)` | `(E, ceil(K / 64), N, 2)` | `(N * ceil(K / 64) * 2, 2, ceil(K / 64) * 2, 1)` | `(E, N, ceil(K / 64), 2)` |
  | `weight_scale` | 多Tensor（每个） | 非转置 | `(ceil(K / 64), N, 2)` | `(ceil(K / 64), N, 2)` | `(N * 2, 2, 1)` | `(ceil(K / 64), N, 2)` |
  | `weight_scale` | 多Tensor（每个） | 转置 | `(N, ceil(K / 64), 2)` | `(ceil(K / 64), N, 2)` | `(2, ceil(K / 64) * 2, 1)` | `(N, ceil(K / 64), 2)` |
  | `y` | - | - | `(M, N / 2)` | `(M, N / 2)` | `(N / 2, 1)` | `(M, N / 2)` |
  | `y_scale` | - | - | `(M, ceil(N / 128), 2)` | `(M, ceil(N / 128), 2)` | `(ceil(N / 128) * 2, 2, 1)` | `(M, ceil(N / 128), 2)` |

- **维度与属性约束**：
  - `M`为非负整数。
  - 非空输出时`K`为正整数（无额外对齐要求）。
  - `N`为64的正整数倍。
  - `weight`和`weight_scale`转置情况保持一致。

### MX A8W4场景

- **数据类型**：

  | 场景 | x | weight | x_scale | weight_scale | y | y_scale | dequant_mode | quant_mode |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | MX A8W4 | `torch.float8_e4m3fn` | `torch.float4_e2m1fn_x2`或`torch.int8`/`torch.uint8`（`weight_dtype`指定`torch_npu.float4_e2m1fn_x2`） | `torch_npu.float8_e8m0fnu`或`torch.int8`/`torch.uint8`（`x_scale_dtype`指定`torch_npu.float8_e8m0fnu`） | `torch_npu.float8_e8m0fnu`或`torch.int8`/`torch.uint8`（`weight_scale_dtype`指定`torch_npu.float8_e8m0fnu`） | `torch.float8_e4m3fn` | `torch_npu.float8_e8m0fnu` | 2 | 2 |

- **Shape与布局**：

  | 参数名 | weight组织形式 | 方向 | source shape | view shape | view stride | storage shape |
  | --- | --- | --- | --- | --- | --- | --- |
  | `x` | - | 非转置 | `(M, K)` | `(M, K)` | `(K, 1)` | `(M, K)` |
  | `x_scale` | - | 非转置 | `(M, K / 64, 2)` | `(M, K / 64, 2)` | `(K / 64 * 2, 2, 1)` | `(M, K / 64, 2)` |
  | `weight` | 单Tensor | 转置 | `(E, N, K / 2)` | `(E, K / 2, N)` | `(N * K / 2, 1, K / 2)` | `(E, K / 64, N / 16, 16, 64)` |
  | `weight_scale` | 单Tensor | 转置 | `(E, N, K / 64, 2)` | `(E, K / 64, N, 2)` | `(N * K / 64 * 2, 2, K / 64 * 2, 1)` | `(E, N, K / 64, 2)` |
  | `y` | - | - | `(M, N / 2)` | `(M, N / 2)` | `(N / 2, 1)` | `(M, N / 2)` |
  | `y_scale` | - | - | `(M, ceil(N / 128), 2)` | `(M, ceil(N / 128), 2)` | `(ceil(N / 128) * 2, 2, 1)` | `(M, ceil(N / 128), 2)` |

- **维度与属性约束**：
  - `M`为非负整数。
  - 非空输出时`K`为128的整数倍。
  - `N`为128的整数倍。
  - 仅支持单个批量转置`weight`及配套转置`weight_scale`，不支持非转置或逐expert多Tensor。

### MX A4W4场景

- **数据类型**：

  | 场景 | x | weight | x_scale | weight_scale | y | y_scale | dequant_mode | quant_mode |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | MX A4W4 | `torch.float4_e2m1fn_x2`或`torch.int8`/`torch.uint8`（`x_dtype`指定`torch_npu.float4_e2m1fn_x2`或`torch_npu.float4_e1m2fn_x2`） | `torch.float4_e2m1fn_x2`或`torch.int8`/`torch.uint8`（`weight_dtype`指定`torch_npu.float4_e2m1fn_x2`或`torch_npu.float4_e1m2fn_x2`） | `torch_npu.float8_e8m0fnu`或`torch.int8`/`torch.uint8`（`x_scale_dtype`指定`torch_npu.float8_e8m0fnu`） | `torch_npu.float8_e8m0fnu`或`torch.int8`/`torch.uint8`（`weight_scale_dtype`指定`torch_npu.float8_e8m0fnu`） | `torch.float8_e4m3fn`（默认），或`torch.uint8`（`quant_dtype`指定`torch_npu.float4_e2m1fn_x2`或`torch_npu.float4_e1m2fn_x2`） | `torch_npu.float8_e8m0fnu` | 2 | 2 |

  备注：`x`和`weight`支持交叉组合（共4种组合）。

- **Shape与布局**：

  | 参数名 | weight组织形式 | 方向 | source shape | view shape | view stride | storage shape |
  | --- | --- | --- | --- | --- | --- | --- |
  | `x` | - | 非转置 | `(M, K / 2)` | `(M, K / 2)` | `(K / 2, 1)` | `(M, K / 2)` |
  | `x_scale` | - | 非转置 | `(M, ceil(K / 64), 2)` | `(M, ceil(K / 64), 2)` | `(ceil(K / 64) * 2, 2, 1)` | `(M, ceil(K / 64), 2)` |
  | `weight` | 单Tensor | 非转置 | `(E, K, N / 2)` | `(E, K, N / 2)` | `(K * N / 2, N / 2, 1)` | `(E, ceil(N / 64), ceil(K / 16), 16, 64)` |
  | `weight` | 单Tensor | 转置 | `(E, N, K / 2)` | `(E, K / 2, N)` | `(N * K / 2, 1, K / 2)` | `(E, ceil(K / 64), ceil(N / 16), 16, 64)` |
  | `weight` | 多Tensor（每个） | 非转置 | `(K, N / 2)` | `(K, N / 2)` | `(N / 2, 1)` | `(ceil(N / 64), ceil(K / 16), 16, 64)` |
  | `weight` | 多Tensor（每个） | 转置 | `(N, K / 2)` | `(K / 2, N)` | `(1, K / 2)` | `(ceil(K / 64), ceil(N / 16), 16, 64)` |
  | `weight_scale` | 单Tensor | 非转置 | `(E, ceil(K / 64), N, 2)` | `(E, ceil(K / 64), N, 2)` | `(ceil(K / 64) * N * 2, N * 2, 2, 1)` | `(E, ceil(K / 64), N, 2)` |
  | `weight_scale` | 单Tensor | 转置 | `(E, N, ceil(K / 64), 2)` | `(E, ceil(K / 64), N, 2)` | `(N * ceil(K / 64) * 2, 2, ceil(K / 64) * 2, 1)` | `(E, N, ceil(K / 64), 2)` |
  | `weight_scale` | 多Tensor（每个） | 非转置 | `(ceil(K / 64), N, 2)` | `(ceil(K / 64), N, 2)` | `(N * 2, 2, 1)` | `(ceil(K / 64), N, 2)` |
  | `weight_scale` | 多Tensor（每个） | 转置 | `(N, ceil(K / 64), 2)` | `(ceil(K / 64), N, 2)` | `(2, ceil(K / 64) * 2, 1)` | `(N, ceil(K / 64), 2)` |
  | `y` | - | - | FP8：`(M, N / 2)`；FP4：`(M, N / 4)` | 同左 | FP8：`(N / 2, 1)`；FP4：`(N / 4, 1)` | 同左 |
  | `y_scale` | - | - | `(M, ceil(N / 128), 2)` | `(M, ceil(N / 128), 2)` | `(ceil(N / 128) * 2, 2, 1)` | `(M, ceil(N / 128), 2)` |

- **维度与属性约束**：
  - `M`为非负整数。
  - 非空输出时`K`为大于2的偶数。
  - `N`为128的整数倍。
  - `weight`和`weight_scale`转置情况保持一致。

### A8HIF4与HIF4HIF4场景

<!-- npu="950" id13 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持A8HIF4和HIF4HIF4这两个场景。
<!-- end id13 -->

- **数据类型**：

  | 场景 | x逻辑类型 | weight逻辑类型 | x_scale逻辑类型 | weight_scale逻辑类型 | y逻辑类型 | y_scale逻辑类型 | dequant_mode | quant_mode |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | A8HIF4 | FLOAT8_E4M3FN | HIFLOAT4（298） | FLOAT8_E8M0 | HIFLOAT4_SCALE（299） | FLOAT8_E4M3FN | FLOAT8_E8M0 | 2 | 2 |
  | HIF4HIF4 | HIFLOAT4（298） | HIFLOAT4（298） | HIFLOAT4_SCALE（299） | HIFLOAT4_SCALE（299） | HIFLOAT4（298） | HIFLOAT4_SCALE（299） | 3 | 3 |

- **Shape与布局**（HIFLOAT4使用`torch.uint8`承载每字节两个值，HIFLOAT4_SCALE使用`torch.int32`承载专用32位预打包scale，Torch不执行数值转换或scale重排）：

  | 参数名 | A8HIF4 | HIF4HIF4 |
  | --- | --- | --- |
  | `x`载体shape | `(M, K)` | `(M, K / 2)` |
  | `x_scale` | `(M, ceil(K / 64), 2)`，`torch_npu.float8_e8m0fnu`或`torch.int8`/`torch.uint8`承载FLOAT8_E8M0 | `(M, ceil(K / 64), 1)`，`torch.int32`承载HIFLOAT4_SCALE |
  | `weight`转置source / view载体shape | `(E, N, K / 2)` / `(E, K / 2, N)`（format_cast后`transpose(-1, -2)`） | 同左 |
  | `weight_scale`转置source / view | `(E, N, ceil(K / 64), 1)` / `(E, ceil(K / 64), N, 1)`（`transpose(-3, -2)`，`torch.int32`） | 同左 |
  | `y`载体shape | `(M, N / 2)`，`torch.float8_e4m3fn` | `(M, N / 4)`，`torch.uint8` |
  | `y_scale` | `(M, ceil(N / 128), 2)`，FLOAT8_E8M0 | `(M, ceil(N / 128), 1)`，`torch.int32` |

- **维度与属性约束**：
  - `M`为正整数。
  - A8HIF4场景中`K`为32的正整数倍，HIF4HIF4场景中`K`为大于2的偶数。
  - `N`为128的正整数倍。
  - 仅支持单个批量转置`weight`及配套转置`weight_scale`。
  - 仅支持`scale_alg=0`、`round_mode="rint"`、`dst_type_max=0.0`、`smooth_scale=None`；HIF4HIF4默认推导HIFLOAT4输出，A8HIF4默认输出FLOAT8_E4M3FN。

## 确定性计算

- 确定性说明：默认支持确定性计算。

## 调用示例

- MX A8W8 weight FRACTAL_NZ单算子模式调用：

  ```python
  import math
  import torch
  import torch_npu
  import cann_ops_transformer

  E = 1
  M = 64
  K = 128
  N = 128

  # 构造输入张量并将weight转换为FRACTAL_NZ格式
  x = torch.randint(-4, 5, (M, K), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
  weight = torch.randint(-4, 5, (E, K, N), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
  weight = torch_npu.npu_format_cast(weight, 29, customize_dtype=torch.float8_e4m3fn)
  weight_scale = torch.randint(
      120, 127, (E, math.ceil(K / 64), N, 2), dtype=torch.int8
  ).npu()
  x_scale = torch.randint(
      120, 127, (M, math.ceil(K / 64), 2), dtype=torch.int8
  ).npu()
  group_list = torch.tensor([M], dtype=torch.int64).npu()

  # 调用grouped_matmul_swiglu_quant执行计算
  y, y_scale = cann_ops_transformer.grouped_matmul_swiglu_quant(
      x,
      [weight],
      [weight_scale],
      x_scale,
      group_list,
      swiglu_mode=2,
      weight_scale_dtype=None,
      x_scale_dtype=None,
      scale_alg=0,
  )
  torch.npu.synchronize()
  print(y.shape, y.dtype, y_scale.shape, y_scale.dtype)
  ```

- weight转置输入时，先以`(E, N, K)`创建源Tensor，再执行
  `npu_format_cast(..., 29).transpose(-1, -2)`；`weight_scale`先以
  `(E, N, ceil(K / 64), 2)`创建源Tensor，再执行`transpose(-3, -2)`。例如：

  ```python
  weight_source = torch.randint(
      -4, 5, (E, N, K), dtype=torch.int8
  ).to(torch.float8_e4m3fn).npu()
  weight = torch_npu.npu_format_cast(
      weight_source, 29, customize_dtype=torch.float8_e4m3fn
  ).transpose(-1, -2)
  weight_scale_source = torch.randint(
      120, 127, (E, N, math.ceil(K / 64), 2), dtype=torch.int8
  ).npu()
  weight_scale = weight_scale_source.transpose(-3, -2)
  ```

- MX A8W4 weight FRACTAL_NZ单算子模式调用：

  以下示例使用INT8承载packed FP4权重，并通过`weight_dtype=torch_npu.float4_e2m1fn_x2`指定逻辑类型。

  ```python
  import math
  import torch
  import torch_npu
  import cann_ops_transformer

  # 构造MX A8W4输入与可选的平滑缩放因子
  E, M, K, N = 4, 17, 128, 384
  x = torch.randint(-4, 5, (M, K), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
  x_scale = torch.full((M, math.ceil(K / 64), 2), 127, dtype=torch.uint8).npu()
  group_list = torch.tensor([0, 8, 0, 9], dtype=torch.int64).npu()
  smooth_scale = torch.ones((E, N // 2), dtype=torch.float32).npu()

  for transpose_weight in (True,):
      # 先构造packed源权重并转换为FRACTAL_NZ，再转置为逻辑view
      packed_shape = (E, N, K // 2) if transpose_weight else (E, K, N // 2)
      source = torch.randint(-128, 128, packed_shape, dtype=torch.int8).npu()
      weight = torch_npu.npu_format_cast(source, 29)
      scale_shape = (E, N, math.ceil(K / 64), 2) if transpose_weight else (E, math.ceil(K / 64), N, 2)
      weight_scale = torch.full(scale_shape, 127, dtype=torch.uint8).npu()
      if transpose_weight:
          weight = weight.transpose(-1, -2)
          weight_scale = weight_scale.transpose(-3, -2)
      y, y_scale = cann_ops_transformer.grouped_matmul_swiglu_quant(
          x, [weight], [weight_scale], x_scale, group_list,
          swiglu_mode=2, group_list_type=1, smooth_scale=smooth_scale,
          weight_dtype=torch_npu.float4_e2m1fn_x2,
      )
      torch.npu.synchronize()
      print(y.shape, y_scale.shape)
  ```

  不需要smooth时传`None`。

- MX A4W4 weight FRACTAL_NZ单算子模式调用：

  ```python
  import torch
  import torch_npu
  import cann_ops_transformer

  # 构造MX A4W4 packed输入张量
  E, M, K, N = 2, 17, 128, 384
  x = torch.randint(0, 256, (M, K // 2), dtype=torch.uint8).npu()
  x_scale = torch.full((M, K // 64, 2), 127, dtype=torch.int8).npu()
  group_list = torch.tensor([8, 9], dtype=torch.int64).npu()
  for transpose_weight in (False, True):
      # 分别测试非转置与转置FRACTAL_NZ权重
      weight_shape = (E, N, K // 2) if transpose_weight else (E, K, N // 2)
      weight = torch_npu.npu_format_cast(
          torch.randint(0, 256, weight_shape, dtype=torch.uint8).npu(), 29)
      scale_shape = (E, N, K // 64, 2) if transpose_weight else (E, K // 64, N, 2)
      weight_scale = torch.full(scale_shape, 127, dtype=torch.int8).npu()
      if transpose_weight:
          weight = weight.transpose(-1, -2)
          weight_scale = weight_scale.transpose(-3, -2)
      # 依次验证FLOAT4_E2M1、FLOAT4_E1M2和FLOAT8_E4M3FN三种量化输出类型
      for quant_dtype in (296, 297, torch.float8_e4m3fn):
          y, y_scale = cann_ops_transformer.grouped_matmul_swiglu_quant(
              x, [weight], [weight_scale], x_scale, group_list,
              group_list_type=1, swiglu_mode=2, x_dtype=296, weight_dtype=296,
              quant_dtype=quant_dtype, clamp_limit=7.0, glu_alpha=1.5, glu_bias=1.0)
          torch.npu.synchronize()
          assert tuple(y.shape) == (M, N // (4 if quant_dtype in (296, 297) else 2))
          assert tuple(y_scale.shape) == (M, N // 128, 2)
          print(transpose_weight, quant_dtype, y.shape, y_scale.shape)
  ```

<!-- npu="960" id14 -->
- A8HIF4 weight FRACTAL_NZ单算子模式调用（仅支持<term>Ascend 960DT系列产品</term>）：

  ```python
  import torch
  import torch_npu
  import cann_ops_transformer

  torch.npu.set_device(0)
  assert "960" in torch.npu.get_device_name(0), "Requires Ascend 960DT"
  E, M, K, N = 2, 8, 64, 128
  group_list = torch.tensor([4, 4], dtype=torch.int64).npu()

  # HIF4: packed uint8, two E1M2 codes per byte. 0x44 encodes two +1 values.
  weight_source = torch.full((E, N, K // 2), 0x44, dtype=torch.uint8).npu()
  weight = torch_npu.npu_format_cast(weight_source, 29).transpose(-1, -2)

  # HIF4_SCALE: low byte 0xC0 encodes base scale 1; sub-exponent bits are 0.
  # K=64 has one K64 group, so no paired-group scale prepacking is needed.
  weight_scale_source = torch.full((E, N, 1, 1), 0xC0, dtype=torch.int32).npu()
  weight_scale = weight_scale_source.transpose(-3, -2)

  x = torch.full((M, K), 0.125, dtype=torch.float32).to(torch.float8_e4m3fn).npu()
  # E8M0 code 127 represents scale 1 for each K32 group.
  x_scale = torch.full((M, 1, 2), 127, dtype=torch.uint8).npu()

  y, y_scale = cann_ops_transformer.grouped_matmul_swiglu_quant(
      x, [weight], [weight_scale], x_scale, group_list,
      group_list_type=1,
      dequant_mode=2,
      quant_mode=2,
      quant_dtype=292,       # FLOAT8_E4M3FN (256 + 36)
      x_dtype=292,
      weight_dtype=298,      # HIFLOAT4 (256 + 42)
      x_scale_dtype=293,     # FLOAT8_E8M0 (256 + 37)
      weight_scale_dtype=299,  # HIFLOAT4_SCALE (256 + 43)
      swiglu_mode=2,
      clamp_limit=7.0,
      glu_alpha=1.5,
      glu_bias=1.0,
      round_mode="rint",
      scale_alg=0,
      dst_type_max=0.0,
  )
  torch.npu.synchronize()
  print("y:", tuple(y.shape), y.dtype)              # (8, 64), float8_e4m3fn
  print("y_scale:", tuple(y_scale.shape), y_scale.dtype)  # (8, 1, 2)
  assert tuple(y.shape) == (M, N // 2)
  assert tuple(y_scale.shape) == (M, 1, 2)
  print("A8HIF4 call completed")
  ```

- HIF4HIF4 weight FRACTAL_NZ单算子模式调用（仅支持<term>Ascend 960DT系列产品</term>）：

  ```python
  import torch
  import torch_npu
  import cann_ops_transformer

  torch.npu.set_device(0)
  assert "960" in torch.npu.get_device_name(0), "Requires Ascend 960DT"
  E, M, K, N = 2, 8, 64, 128
  group_list = torch.tensor([4, 4], dtype=torch.int64).npu()

  # HIF4: packed uint8, two E1M2 codes per byte. 0x44 encodes two +1 values.
  weight_source = torch.full((E, N, K // 2), 0x44, dtype=torch.uint8).npu()
  weight = torch_npu.npu_format_cast(weight_source, 29).transpose(-1, -2)

  # HIF4_SCALE: low byte 0xC0 encodes base scale 1; sub-exponent bits are 0.
  # K=64 has one K64 group, so no paired-group scale prepacking is needed.
  weight_scale_source = torch.full((E, N, 1, 1), 0xC0, dtype=torch.int32).npu()
  weight_scale = weight_scale_source.transpose(-3, -2)

  x = torch.full((M, K // 2), 0x44, dtype=torch.uint8).npu()
  x_scale = torch.full((M, 1, 1), 0xC0, dtype=torch.int32).npu()

  y, y_scale = cann_ops_transformer.grouped_matmul_swiglu_quant(
      x, [weight], [weight_scale], x_scale, group_list,
      group_list_type=1,
      dequant_mode=3,
      quant_mode=3,
      quant_dtype=298,       # HIFLOAT4
      x_dtype=298,
      weight_dtype=298,
      x_scale_dtype=299,     # HIFLOAT4_SCALE
      weight_scale_dtype=299,
      swiglu_mode=2,
      clamp_limit=7.0,
      glu_alpha=1.5,
      glu_bias=1.0,
      round_mode="rint",
      scale_alg=0,
      dst_type_max=0.0,
  )
  torch.npu.synchronize()
  # Logical y is (M, N/2); packed uint8 storage has half as many columns.
  print("y packed:", tuple(y.shape), y.dtype)        # (8, 32), uint8
  print("y_scale:", tuple(y_scale.shape), y_scale.dtype)  # (8, 1, 1), int32
  assert tuple(y.shape) == (M, N // 4)
  assert tuple(y_scale.shape) == (M, 1, 1)
  print("HIF4HIF4 call completed")
  ```
<!-- end id14 -->
