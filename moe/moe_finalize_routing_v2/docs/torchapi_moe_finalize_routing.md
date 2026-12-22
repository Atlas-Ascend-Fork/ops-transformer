# moe_finalize_routing

## 产品支持情况

<!-- npu="960" id8 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id8 -->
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
- <term>Atlas推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

`moe_finalize_routing`是基于`torch_npu`的`cann_ops_transformer`扩展接口。该接口用于MoE（Mixture of Experts）计算的最后阶段，将各专家FFN的输出结果按路由权重加权合并，还原为原始token序列。

输入为 `FLOAT4_E2M1` 时，融合E2M1/E8M0反量化与路由合并，固定输出BFLOAT16，无需指定输出类型参数。

输入为 `FLOAT8_E4M3FN` 或 `FLOAT8_E5M2` 时，融合E4M3FN/E5M2与E8M0块反量化及路由合并，固定输出BFLOAT16，无需指定输出类型参数。

计算公式：

输入为FLOAT16、BFLOAT16、FLOAT32时：

$$
\begin{aligned}
t_{ik} &=
\begin{cases}
i+k\cdot\mathrm{NUM\_ROWS} & \text{drop\_pad\_mode }0,1,\\
i\cdot K+k & \text{drop\_pad\_mode }2,3,
\end{cases}\\
r_{ik} &= \mathrm{expanded\_row\_idx}[t_{ik}],\qquad
e_{ik}=\mathrm{expert\_idx}[i,k],\qquad
q=e_{ik}-\mathrm{constant\_expert\_start},\\
c_{ikj} &=
\begin{cases}
0 & \text{丢弃的路由或零计算专家},\\
\mathrm{scales}_{i,k}(x_{i,j}+\mathrm{bias}_{e_{ik},j}) & \text{拷贝专家},\\
\mathrm{scales}_{i,k}(\alpha_{1,q,j}x_{i,j}+\alpha_{2,q,j}v_{q,j}+\mathrm{bias}_{e_{ik},j})
  & \text{常量专家},\\
\mathrm{scales}_{i,k}(\mathrm{expanded\_x}_{r_{ik},j}+\mathrm{bias}_{e_{ik},j})
  & \text{普通专家},
\end{cases}\\
\mathrm{out}_{i,j} &= x1_{i,j}+x2_{i,j}+\sum_{k=0}^{K-1} c_{ikj}.
\end{aligned}
$$

drop pad模式下，将专家维和容量维展平后按物理行号取值。未传入的共享专家输出和bias按0计算，未传入的路由权重按1计算。

## 函数原型

```python
cann_ops_transformer.ops.moe_finalize_routing(
    expanded_x,
    expanded_row_idx,
    x1=None,
    x2=None,
    bias=None,
    scales=None,
    expert_idx=None,
    x=None,
    alpha1=None,
    alpha2=None,
    v=None,
    drop_pad_mode=0,
    zero_expert_range=None,
    copy_expert_range=None,
    constant_expert_range=None,
    k=1,
    *,
    expanded_x_scale=None,
) -> Tensor
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度（shape） |
| --- | --- | --- | --- | --- | --- |
| `expanded_x` | Tensor | 必选 | MoE FFN输出。shape为 `(NUM_ROWS*K,H)` 或 `(E,C,H)`；输入为FLOAT4_E2M1时，drop_pad_mode为0/2时为 `(R,H/2)`，drop_pad_mode为1/3时为 `(E,C,H/2)` 且R=E*C；输入为FLOAT8_E4M3FN/FLOAT8_E5M2时同非量化输入，drop_pad_mode为0/2时为 `(R,H)`（R可小于NUM_ROWS*K），为1/3时为 `(E,C,H)`。 | FLOAT16、BFLOAT16、FLOAT32、FLOAT4_E2M1、UINT8（E2M1编码）、FLOAT8_E4M3FN、FLOAT8_E5M2 | 默认：`(NUM_ROWS*K,H)` / `(E,C,H)`；FLOAT4_E2M1：`(R,H/2)` / `(E,C,H/2)` |
| `expanded_row_idx` | Tensor | 必选 | token索引映射，即公式中的expandedRowIdx，输入为非量化类型时，drop_pad_mode为0或2时，值域为`[0, NUM_ROWS * K - 1]`；为1或3时，值域为`[-1, E * C - 1]`，其中-1表示该token被丢弃。 | INT32 | `(NUM_ROWS * K,)` |
| `x1` | Tensor | 可选 | 第一个共享专家输出，即公式中的x1，shape与输出一致。 | 与expanded_x一致；输入为FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时为BFLOAT16 | `(NUM_ROWS, H)` |
| `x2` | Tensor | 可选 | 第二个共享专家输出，即公式中的x2，shape与输出一致。x1未传入时，x2也不能传入。 | 与expanded_x一致；输入为FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时为BFLOAT16 | `(NUM_ROWS, H)` |
| `bias` | Tensor | 可选 | 偏置量。bias存在时，expert_idx必须同时存在。 | 与expanded_x一致；输入为FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时为BFLOAT16 | `(E, H)` |
| `scales` | Tensor | 可选 | 路由权重。当 `expanded_x` 为MXFP4或FLOAT8_E4M3FN/FLOAT8_E5M2时，仅支持FLOAT32。 | FLOAT16、BFLOAT16、FLOAT32 | `(NUM_ROWS,K)` |
| `expert_idx` | Tensor | 可选 | 专家索引，即公式中的`expert_idx`，bias存在时必须同时传入。值域为`[0, E-1]`。 | INT32 | `(NUM_ROWS, K)` |
| `x` | Tensor | 可选 | copy expert和constant expert场景的输入。MXFP4和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须为 `None`。 | 非量化输入时与 `expanded_x` 一致 | `(NUM_ROWS, H)` |
| `alpha1` | Tensor | 可选 | constant expert的第一缩放系数。MXFP4和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须为`None`。与`constant_expert_range`的配合要求见下方约束说明。 | 非量化输入时与`expanded_x`一致 | `(constant_expert_range_num, H)` |
| `alpha2` | Tensor | 可选 | constant expert的第二缩放系数。MXFP4和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须为`None`。与`constant_expert_range`的配合要求见下方约束说明。 | 非量化输入时与`expanded_x`一致 | `(constant_expert_range_num, H)` |
| `v` | Tensor | 可选 | constant expert的偏移向量。MXFP4和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须为`None`。与`constant_expert_range`的配合要求见下方约束说明。 | 非量化输入时与`expanded_x`一致 | `(constant_expert_range_num, H)` |
| `drop_pad_mode` | int | 可选 | 丢弃/填充模式及expandedRowIdx的排列方式。`0`：drop less，按列排列；`1`：drop pad，按列排列；`2`：drop less，按行排列；`3`：drop pad，按行排列。默认值为0。 | int64 | - |
| `zero_expert_range` | list[int] | 可选 | zero expert的范围`[start, end)`，左闭右开。该范围内的专家输出被跳过。MXFP4和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须为 `None` 或空列表。 | list[int64] | 非量化输入传入区间时长度为2 |
| `copy_expert_range` | list[int] | 可选 | copy expert的范围`[start, end)`，左闭右开。该范围内使用`x[i]`替代expandedX。MXFP4和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须为 `None` 或空列表。 | list[int64] | 非量化输入传入区间时长度为2 |
| `constant_expert_range` | list[int] | 可选 | constant expert的范围`[start, end)`，左闭右开。该范围内使用`alpha1 * x[i] + alpha2 * v`替代expandedX。MXFP4和FLOAT8_E4M3FN/FLOAT8_E5M2输入时必须为 `None` 或空列表。 | list[int64] | 非量化输入传入区间时长度为2 |
| `k` | int | 可选 | Top-K。expanded_x为非量化类型且scales非空时显式传入的k应与scales第二维一致；输入为FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时k为必填项，直接使用属性k，NUM_ROWS=expanded_row_idx.numel()/K，不从scale形状推导K。默认值为1。 | int64 | - |
| `expanded_x_scale` | Tensor | 输入为FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时必选 | 块反量化系数，每32个元素共用一个。FLOAT4_E2M1与FLOAT8_E4M3FN/FLOAT8_E5M2的scale均与expanded_x物理行对应（数据与scale同行）。非量化输入会忽略此参数。 | FLOAT8_E8M0或UINT8（E8M0编码） | FLOAT4_E2M1：`(R,ceil(H/64),2)`；FLOAT8_E4M3FN/FLOAT8_E5M2：`(R,CeilAlign(CeilDiv(H,32),2))`（R为expanded_x物理行数） |

## 返回值说明

返回Tensor，shape为 `(NUM_ROWS,H)`。数据类型与expanded_x一致；输入为FLOAT4_E2M1、FLOAT8_E4M3FN或FLOAT8_E5M2时固定为 `torch.bfloat16`，NUM_ROWS由索引长度除以k得到。直接执行和Meta/FakeTensor推导使用相同的输出形状与类型规则。输入为FLOAT4_E2M1时，TorchAir转换器使用E2M1/E8M0类型声明，图执行支持原生量化类型或UINT8编码输入；输入为FLOAT8_E4M3FN/FLOAT8_E5M2时，图执行支持原生FLOAT8_E4M3FN/FLOAT8_E5M2类型。

## 约束说明

- 非量化输入时，直接执行遇到`NUM_ROWS`或`H`为0，会返回形状为`(NUM_ROWS, H)`的空张量。图模式可处理静态推导得到的空输出。若图执行进入算子Tiling，则两维均须大于0。

- `expanded_x`必须是2D或3D Tensor。
- `expanded_row_idx`必须是1D Tensor，若显式传入`k`，则元素个数必须能被`k`整除。
- `drop_pad_mode`取值范围为`[0, 3]`。
- `x1`未传入时，`x2`也不能传入。
- `bias`存在时，`expert_idx`必须同时存在。
- `expanded_x` 为非量化类型且 `scales`不为空时，若显式传入`k`，则`k`必须与`scales`的第二维一致。
- `scales`为空时，则必须传入`k`。
- `zero_expert_range`、`copy_expert_range`和`constant_expert_range`均为左闭右开的`[start, end)`，要求`0 <= start < end`，且彼此不能重叠。当E可确定时，还要求`end <= E`。传入bias时，E取其第0维。drop pad模式下，E取`expanded_x`的第0维，与bias的第0维一致（若传入bias）。
- 启用常量专家计算时，传入`constant_expert_range`、`expert_idx`、`x`、`alpha1`、`alpha2`和`v`。后三项的第0维均为区间长度`end - start`。未设置该区间时，省略这三个张量，或在非量化输入场景下传入形状为`(0, H)`的空张量。
- **自动反向（autograd）**：输入为FLOAT16、BFLOAT16、FLOAT32时，当`expanded_x`、`scales`等可微输入的`requires_grad`为True时支持自动反向，反向算子为[moe\_finalize\_routing\_grad](../../moe_finalize_routing_v2_grad/docs/torchapi_moe_finalize_routing_grad.md)（封装`aclnnMoeFinalizeRoutingV2Grad`）。自动反向约束如下：
  - 仅在正向退化为aclnnMoeFinalizeRoutingV2场景时支持，即不传入特殊专家相关输入`x`、`alpha1`、`alpha2`、`v`，且`zero_expert_range`、`copy_expert_range`、`constant_expert_range`均为None或无效（如`[-1, -1]`）。当使用了上述特殊专家相关特性时，调用自动反向会抛出`NotImplementedError`。
  - `drop_pad_mode`仅支持0或1（列排列模式），不支持2或3（行排列模式）。
  - 仅计算`grad_expanded_x`和`grad_scales`；`x1`、`x2`、`bias`的梯度不会被计算（返回`None`）。如需对`x1`/`x2`求梯度，建议使用外部残差加法替代，而非将其作为正向输入。
  - 正向`expanded_row_idx`采用一维布局，元素个数为`NUM_ROWS * K`，反向算子采用`(R, K)`布局，自动反向时框架会自动转置。
  <!-- npu="310p" id7 -->
  - **产品支持差异**：`aclnnMoeFinalizeRoutingV2Grad`在<term>Atlas推理系列产品</term>上不支持，尽管正向`moe_finalize_routing`在该产品上支持。因此在<term>Atlas推理系列产品</term>上，`moe_finalize_routing`不支持自动反向。
  <!-- end id7 -->

- 普通浮点输入调用 `aclnnMoeFinalizeRoutingV4`，FLOAT4_E2M1和FLOAT8_E4M3FN/FLOAT8_E5M2输入调用 `aclnnMoeFinalizeRoutingV5`。
- 输入为 `FLOAT4_E2M1` 时，expanded_x使用 `torch.float4_e2m1fn_x2` 或存储E2M1编码的 `torch.uint8`，每个Torch元素存两个E2M1值，最后一维为打包宽度H/2；H为逻辑输出宽度，必须为正偶数。expanded_x_scale使用 `torch.float8_e8m0fnu` 或存储E8M0编码的 `torch.uint8`。UINT8输入沿用FLOAT4_E2M1的形状、输出及可选输入约束；已有量化张量可使用 `.view(torch.uint8)` 保留编码，不能使用 `.to(torch.uint8)` 进行数值转换。所有张量使用ND；expanded_x和expanded_x_scale必须连续。
- 输入为 `FLOAT4_E2M1` 时，R为实际物理行数，裁剪后可小于NUM_ROWS*K；每字节低4 bit对应偶数列。expanded_x_scale为 `(R,ceil(H/64),2)`，每个系数对应32个元素，行尾无对应数据的预留scale不参与计算。该布局与moe_init_routing_v3的MXFP4输出一致，该算子当前的FLOAT4_E2M1路径不提供Drop/Pad输入。
- 量化输入（`FLOAT4_E2M1` 及其UINT8编码、`torch.float8_e4m3fn`、`torch.float8_e5m2`）时，k为必填项且必须大于0，索引长度必须能被k整除，NUM_ROWS由索引长度除以k得到，k不从expanded_x_scale形状推导。drop_pad_mode为0/1时按 `expanded_row_idx[i+t*NUM_ROWS]` 取索引，为2/3时按 `expanded_row_idx[i*K+t]` 取索引；数据和scale使用同一个物理行r，超出物理行范围的路由整路跳过，包括bias。x1/x2为 `(NUM_ROWS,H)`，bias为 `(E,H)`，均使用BFLOAT16。bias依赖INT32的expert_idx `(NUM_ROWS,K)`，有效专家索引在 `[0,E)`。
- 量化输入不支持零计算专家、拷贝专家和常量专家。`x`、`alpha1`、`alpha2`、`v` 必须为 `None`，三个专家区间 `zero_expert_range`、`copy_expert_range`、`constant_expert_range` 必须为 `None` 或空列表。传入scales时在加bias后进行路由加权，已融合的bias不应再次传入。反量化数据、可选bias及x1/x2使用FLOAT32累加，最后一次转换为BFLOAT16。不提供out_dtype参数，不支持自动反向，包括辅助输入的梯度计算。
- 输入为 `torch.float8_e4m3fn` 或 `torch.float8_e5m2` 时，H必须为32的正整数倍。expanded_x为 `(R,H)`（R为expanded_x物理行数，可小于NUM_ROWS*K）或 `(E,C,H)`（R=E*C），与普通浮点布局一致。expanded_x_scale为 `(R,CeilAlign(CeilDiv(H,32),2))`，数据与scale同物理行，每个系数对应一行中32个连续元素，与 `moe_init_routing_v3` 的FLOAT8_E4M3FN/FLOAT8_E5M2 scale输出布局一致。expanded_x和expanded_x_scale必须为连续ND Tensor。

底层约束见 [ACLNN V5文档](aclnnMoeFinalizeRoutingV5.md)。

## 调用示例

```python
import torch
import torch_npu
from cann_ops_transformer.ops import moe_finalize_routing

NUM_ROWS = 4
K = 2
H = 8
E = 8
CE_NUM = 2  # constant_expert_range_num = end - start

expanded_x = torch.randn(NUM_ROWS * K, H, dtype=torch.float32, device="npu")
row_idx = torch.arange(NUM_ROWS * K, dtype=torch.int32, device="npu")
scales = torch.randn(NUM_ROWS, K, dtype=torch.float32, device="npu")
x1 = torch.randn(NUM_ROWS, H, dtype=torch.float32, device="npu")
x2 = torch.randn(NUM_ROWS, H, dtype=torch.float32, device="npu")
bias = torch.randn(E, H, dtype=torch.float32, device="npu")
expert_idx = torch.tensor(
    [[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int32, device="npu"
)
x = torch.randn(NUM_ROWS, H, dtype=torch.float32, device="npu")
alpha1 = torch.randn(CE_NUM, H, dtype=torch.float32, device="npu")
alpha2 = torch.randn(CE_NUM, H, dtype=torch.float32, device="npu")
v = torch.randn(CE_NUM, H, dtype=torch.float32, device="npu")

out = moe_finalize_routing(
    expanded_x,
    row_idx,
    x1=x1,
    x2=x2,
    bias=bias,
    scales=scales,
    expert_idx=expert_idx,
    x=x,
    alpha1=alpha1,
    alpha2=alpha2,
    v=v,
    drop_pad_mode=0,
    zero_expert_range=[0, 2],
    copy_expert_range=[2, 4],
    constant_expert_range=[6, 8],
    k=K,
)
print(out.shape)  # torch.Size([4, 8])
```

- 自动反向调用（训练场景）：

  ```python
  import torch
  import torch_npu
  from cann_ops_transformer.ops import moe_finalize_routing

  torch_npu.npu.set_device(0)

  NUM_ROWS = 4
  K = 2
  H = 8

  # expanded_x.requires_grad=True 时自动启用autograd
  expanded_x = torch.randn(NUM_ROWS * K, H, dtype=torch.float32, device="npu",
                           requires_grad=True)
  row_idx = torch.arange(NUM_ROWS * K, dtype=torch.int32, device="npu")
  scales = torch.randn(NUM_ROWS, K, dtype=torch.float32, device="npu",
                       requires_grad=True)

  # 正向：不传入特殊专家相关输入（x/alpha1/alpha2/v），不设置zero_expert_range
  y = moe_finalize_routing(expanded_x, row_idx, scales=scales, k=K)

  # 反向自动触发 moe_finalize_routing_grad
  loss = y.sum()
  loss.backward()
  print(expanded_x.grad.shape)  # torch.Size([8, 8])
  print(scales.grad.shape)      # torch.Size([4, 2])
  ```

## 确定性计算

默认支持确定性计算。
