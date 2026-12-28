# flash_gdn

## 产品支持情况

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

- 接口功能：计算门控增量网络（Gated Delta Network，GDN）的前向输出。每个value head用一个标量门控值衰减整个状态，再应用增量更新。支持训练和推理、变长序列、分组查询注意力（Grouped Query Attention，GQA）及融合激活。
  - 调用前先通过`cann_ops_transformer.flash_gdn_metadata()`按存储规格、有效序列长度和反向调度需求生成调度信息，再将结果传入`cann_ops_transformer.flash_gdn()`。
  - `flash_gdn`：返回前向输出、可选的最终状态和分块入口状态；训练时使用PyTorch自动求导需安装并注册兼容的`flash_gdn_grad`和`flash_gdn_grad_metadata`。
- 计算公式：以一条序列的一个value head为例，$q_t$、$k_t$、$v_t$分别为查询、键和值。启用`use_qk_l2norm_in_kernel`时，$\bar q_t$、$\bar k_t$为沿最后一维进行L2归一化后的Q/K；否则使用原始Q/K。令$x_t=g_t+dt\_bias$，未提供偏置时取零，单步log gate为：

  $$
  \ell_t=\begin{cases}
   g_t, & \text{未融合gate} \\
   -\exp(A_{log})\operatorname{softplus}(x_t), & \text{融合gate}
  \end{cases}
  $$

  其中，$\sigma$为sigmoid函数。令$\beta_t$为`beta`在当前位置的值。未融合beta sigmoid时，更新系数$b_t=\beta_t$；融合时，$b_t=\sigma(\beta_t)$；同时启用`allow_neg_eigval`时，$b_t=2\sigma(\beta_t)$。状态$H_t$按$[D_v,D_k]$存储：

  $$
  \widetilde H_t=H_{t-1}\exp(\ell_t),\qquad
  \Delta v_t=b_t(v_t-\widetilde H_t\bar k_t)
  $$

  $$
  H_t=\widetilde H_t+\Delta v_t\bar k_t^T,\qquad
  o_t=scale\cdot H_t\bar q_t
  $$

  `initial_state`提供$H_0$，未提供时取零。$\exp(\ell_t)$为标量，对当前value head的整个状态矩阵施加相同的衰减。GQA将连续的`Nv/Nqk`个value head映射到一个Q/K head。实现按64个token分块计算，Q/K/V输入使用bfloat16，状态递推使用float32。

## 函数原型

以下原型和示例通过`import cann_ops_transformer`导入模块。调用`cann_ops_transformer.flash_gdn`前先生成调度信息，并将其原样作为`metadata`传入；`A_log`保留软件定义中的大小写。

先调用`flash_gdn_metadata`。从`batch_size`开始的参数必须通过关键字传入；`batch_size`、`nheads_qk`、`nheads_v`和`seqlens`没有默认值，必须显式提供。以下同名变量表示调用方提供的值。

```python
cann_ops_transformer.flash_gdn_metadata(
    cu_seqlens=None,
    seqused=None,
    batch_size=batch_size,
    nheads_qk=nheads_qk,
    nheads_v=nheads_v,
    seqlens=seqlens,
    headdim_qk=128,
    headdim_v=128,
    enable_grad=False,
    layout="TND"
)
```

`q`、`k`、`v`、`g`、`beta`和`metadata`为必传参数；`scale`及其后的参数必须通过关键字传入。

```python
cann_ops_transformer.flash_gdn(
    q,
    k,
    v,
    g,
    beta,
    metadata,
    initial_state=None,
    A_log=None,
    dt_bias=None,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    seqused=None,
    scale=0.08838834764831845,
    output_final_state=False,
    return_intermediate_states=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    disable_recompute=True,
    layout="TND"
)
```

## 参数说明

`B`为序列数，`S`为定长存储长度，`T`为紧凑存储总长度，`Nqk`和`Nv`分别为Q/K与V的head数，`Dk`和`Dv`分别为Q/K与V的head维度，当前仅支持`Dk=Dv=128`。张量物理格式为ND。

### flash_gdn_metadata

生成调度信息时，以下参数须与后续`flash_gdn`调用一致。`batch_size`、`nheads_qk`、`nheads_v`和`seqlens`均须显式传入，不会从长度张量推导。整数参数须为int32范围内的正整数。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| cu_seqlens | Tensor | 可选 | 序列长度累积和，默认`None`。TND布局必传，首项为0、严格递增且末项等于总token数`T`；BNSD/BSND布局必须为`None`。 | int32 | `(B+1,)` |
| seqused | Tensor | 可选 | 每条序列的有效长度。BNSD/BSND布局下，默认值`None`表示使用完整存储长度`S`（`seqlens`）；提供时须满足`0 < seqused[i] <= S`。TND布局必须为`None`，不能与`cu_seqlens`同时传入。 | int32 | `(B,)` |
| batch_size | int | 必选 | 序列数`B`，无默认值。定长布局取Q/K/V的batch维大小。TND布局下，`cu_seqlens`包含起始偏移0和每条序列的结束偏移，因此`B`等于`cu_seqlens`的元素个数减1。 | - | - |
| nheads_qk | int | 必选 | Q/K的head数`Nqk`，无默认值，须满足`1 <= Nqk <= Nv`。 | - | - |
| nheads_v | int | 必选 | V的head数`Nv`，无默认值，须满足`Nv <= 96`且`Nv % Nqk == 0`。 | - | - |
| seqlens | int | 必选 | 存储长度，无默认值。BNSD、BSND布局传定长存储长度`S`，TND布局传紧凑存储总长度`T`；不能用最大有效序列长度替代存储长度。 | - | - |
| headdim_qk | int | 可选 | Q/K的head维度`Dk`，默认且唯一支持的值为128。 | - | - |
| headdim_v | int | 可选 | V的head维度`Dv`，默认且唯一支持的值为128。 | - | - |
| enable_grad | bool | 可选 | 是否请求反向调度，默认`False`。仅在`torch.inference_mode()`之外设为`True`时生成前反向调度信息。该参数不会切换PyTorch的梯度或推理模式。 | - | - |
| layout | str | 可选 | Q/K/V的逻辑布局，默认`"TND"`，支持`"BNSD"`、`"BSND"`和`"TND"`，须与主接口一致。 | - | - |

### flash_gdn

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| q | Tensor | 必选 | 查询张量，对应$q_t$。 | bfloat16 | 见输入布局表。 |
| k | Tensor | 必选 | 键张量，对应$k_t$，形状与`q`相同。 | bfloat16 | 与`q`相同。 |
| v | Tensor | 必选 | 值张量，对应$v_t$。 | bfloat16 | 见输入布局表。 |
| g | Tensor | 必选 | `use_gate_in_kernel=True`时为激活前输入$g_t$，支持bfloat16、float32；`use_gate_in_kernel=False`时为单步log gate $\ell_t$，仅支持float32。每个token的每个value head对应一个标量。 | bfloat16、float32 | 见输入布局表。 |
| beta | Tensor | 必选 | `use_beta_sigmoid_in_kernel=True`时为激活前输入$\beta_t$，支持bfloat16、float32；`use_beta_sigmoid_in_kernel=False`时为更新系数$b_t$，仅支持float32。 | bfloat16、float32 | 见输入布局表。 |
| metadata | Tensor | 必选 | `flash_gdn_metadata`为本次调用生成的调度信息，不得为`None`。 | int32 | 一维，长度由接口生成。 |
| initial_state | Tensor | 可选 | 初始状态$H_0$，默认`None`，按零状态计算。 | float32、bfloat16 | `(B,Nv,Dv,Dk)` |
| A_log | Tensor | 可选 | 每个value head的gate参数，默认`None`；`use_gate_in_kernel=True`时必传，`use_gate_in_kernel=False`时必须为`None`。 | float32 | `(Nv,)` |
| dt_bias | Tensor | 可选 | 每个value head的gate偏置，默认`None`。`use_gate_in_kernel=True`时未传按零偏置处理，`use_gate_in_kernel=False`时必须为`None`。 | float32 | `(Nv,)` |
| cu_seqlens | Tensor | 可选 | 序列长度的累积和，默认`None`。TND布局下必传，须与生成`metadata`时使用的偏移量一致；BNSD/BSND布局下必须为`None`。 | int32 | `(B+1,)` |
| cu_seqlens_cpu | List[int] | 可选 | 保留参数，当前仅支持默认值`None`。 | - | - |
| seqused | Tensor | 可选 | 每条序列的有效长度，默认`None`。BNSD/BSND布局下须与生成`metadata`时的有效长度一致，省略时使用完整存储长度`S`。TND布局下必须为`None`。 | int32 | `(B,)` |
| scale | float | 可选 | 输出缩放系数，默认`0.08838834764831845`，即`128**(-0.5)`。支持有限数值或`None`。传入`None`时使用默认值，传入`0.0`时按零缩放。 | - | - |
| output_final_state | bool | 可选 | 是否返回最终状态，默认`False`。 | - | - |
| return_intermediate_states | bool | 可选 | 无需反向时是否返回分块入口状态，默认`False`。需要反向时由`disable_recompute`决定。 | - | - |
| use_qk_l2norm_in_kernel | bool | 可选 | 是否在算子内沿最后一维对Q/K执行L2归一化，默认`False`。 | - | - |
| use_gate_in_kernel | bool | 可选 | 是否在算子内对`g`执行gate激活，默认`False`。设为`True`时必须提供`A_log`。 | - | - |
| use_beta_sigmoid_in_kernel | bool | 可选 | 是否在算子内对`beta`执行sigmoid激活，默认`False`。 | - | - |
| allow_neg_eigval | bool | 可选 | 是否将融合后的sigmoid结果乘2，默认`False`；取`True`时要求`use_beta_sigmoid_in_kernel=True`。 | - | - |
| disable_recompute | bool | 可选 | 默认`True`。仅在需要反向时控制`chunk_states`：`True`时返回分块入口状态，`False`时返回`None`。两种取值下自动求导内部均使用重算路径。 | - | - |
| layout | str | 可选 | Q/K/V的逻辑布局，默认`"TND"`，支持`"BNSD"`、`"BSND"`和`"TND"`，须与生成`metadata`时的布局一致。 | - | - |

输入布局表如下。`g`和`beta`在定长场景始终按序列维在head维之前的顺序存储。

| layout | q、k | v | g | beta |
| --- | --- | --- | --- | --- |
| BNSD | `(B,Nqk,S,Dk)` | `(B,Nv,S,Dv)` | `(B,S,Nv)` | `(B,S,Nv)` |
| BSND | `(B,S,Nqk,Dk)` | `(B,S,Nv,Dv)` | `(B,S,Nv)` | `(B,S,Nv)` |
| TND | `(T,Nqk,Dk)` | `(T,Nv,Dv)` | `(T,Nv)` | `(T,Nv)` |

## 返回值说明

### flash_gdn_metadata

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| metadata | Tensor | 必选 | 连续的一维调度张量。默认仅包含前向调度；在推理模式外设置`enable_grad=True`时还包含反向调度。将返回值原样传给`flash_gdn`。 | int32 | 一维，长度取决于输入规格和调度模式。 |

### flash_gdn

固定返回`(out, final_state, chunk_states)`。可选输出未请求时返回`None`，元组长度始终为3。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| out | Tensor | 必选 | 前向结果$o_t$；BNSD输入也返回BSND布局。 | bfloat16 | 定长：`(B,S,Nv,Dv)`；TND：`(T,Nv,Dv)`。 |
| final_state | Tensor | 可选 | `output_final_state=True`时返回最终状态；数据类型与显式初态相同，未提供初态时为float32。 | float32、bfloat16 | `(B,Nv,Dv,Dk)` |
| chunk_states | Tensor | 可选 | 每个分块处理首个token之前的状态。无需反向且`return_intermediate_states=True`，或需要反向且`disable_recompute=True`时返回，不参与自动求导。 | bfloat16 | 定长：`(B,C,Nv,Dv,Dk)`；TND：`(Ctotal,Nv,Dv,Dk)`。 |

`C=ceil(S/64)`；`Ctotal=ceil(T/64)+B`，包含TND分块对齐空间。序列`b`的有效状态从`floor(cu_seqlens[b]/64)+b`开始，占用`ceil(length_b/64)`个位置，其中`length_b`为该序列有效长度；仅消费这些有效位置。

## 约束说明

- 该接口支持训练、推理场景下的单算子模式调用。
- `B`和对应布局的`S`或`T`必须为正数；`1 <= Nqk <= Nv <= 96`且`Nv % Nqk == 0`，Q/K和V的head维度均为128。调度接口的整数维度、有效序列长度之和及前向调度张量容量均不得超过int32范围。
- 非连续张量支持情况：`flash_gdn_metadata`和`flash_gdn`均不支持非连续输入张量，传入时会校验报错。
- 空张量支持情况：两个接口均不支持空张量（任意维度为0或元素数为0）。未提供可选张量参数时应传入`None`。
- 调用前设置当前设备，在同一NPU上准备输入和`metadata`。Meta张量仅用于推导输出规格。
- 长度参数按布局互斥。TND布局必须提供`cu_seqlens`，首项为0、严格递增且末项等于`T`，`seqused`必须为`None`。BNSD/BSND布局的`cu_seqlens`必须为`None`；`seqused=None`表示各序列使用完整存储长度`S`，提供时须满足`0 < seqused[i] <= S`。
- `metadata`必须与本次调用的布局、存储长度、head数、有效长度、调度模式、设备和可用核数一致。上述条件或算子版本变化后须重新生成。定长布局的`seqlens`传`S`，TND布局传`T`。
- 仅当未开启`torch.inference_mode()`、梯度记录已开启且`q`、`k`、`v`、`g`、`beta`、`initial_state`、`A_log`、`dt_bias`中至少一项需要梯度时，`chunk_states`由`disable_recompute`控制。其他情况（包括`torch.no_grad()`）由`return_intermediate_states`控制。
- 除`chunk_states`外，其他前向缓存按`torch.is_inference_mode_enabled()`区分推理和非推理模式。推理时使用`torch.inference_mode()`并设置`enable_grad=False`。`torch.no_grad()`仅关闭梯度记录，不会开启推理模式。
- 自动求导使用`flash_gdn`：在推理模式外调用`flash_gdn_metadata`并设置`enable_grad=True`，生成前反向调度信息。需要反向时，`flash_gdn`保存必要的前向缓存，并在反向传播时调用配套的`flash_gdn_grad`。无论`disable_recompute`取`True`还是`False`，反向均使用重算路径。仅`out`和`final_state`可参与求导，不支持二阶梯度。
- 未融合gate（`use_gate_in_kernel=False`）时，`g`必须为`float32`且直接表示单步log gate，`A_log`和`dt_bias`必须为`None`。融合gate时必须提供`A_log`。
- 未融合beta sigmoid（`use_beta_sigmoid_in_kernel=False`）时，`beta`必须为`float32`且直接表示更新系数，`allow_neg_eigval`必须为`False`。
- 输出存储可能包含分块对齐空间；不保证返回张量连续，后续接口如要求连续输入，应显式调用`.contiguous()`。仅消费有效token及有效分块对应的结果，未使用的存储区域无有效值保证。

## 确定性/Batch一致性

- 确定性说明：默认支持确定性计算。
- Batch一致性说明：默认不支持Batch一致性。修改批量或序列分组可能改变调度方式，不保证同一序列在不同批量组合下逐比特一致。

## 调用示例

以下示例可分别运行。前两个示例只需前向算子，训练示例还需要兼容的反向算子。

### 定长推理

```python
import torch
import torch_npu
import cann_ops_transformer

torch.npu.set_device(0)
batch, length, n_qk, n_v, dim = 1, 65, 2, 4, 128
q = torch.randn(batch, length, n_qk, dim, device="npu", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn(batch, length, n_v, dim, device="npu", dtype=torch.bfloat16)
g = torch.randn(batch, length, n_v, device="npu", dtype=torch.bfloat16)
beta = torch.randn_like(g)
A_log = torch.zeros(n_v, device="npu", dtype=torch.float32)

with torch.inference_mode():
    # 定长省略seqused，表示每条序列使用完整length。
    metadata = cann_ops_transformer.flash_gdn_metadata(
        batch_size=batch, nheads_qk=n_qk, nheads_v=n_v,
        seqlens=length, enable_grad=False, layout="BSND",
    )
    out, final_state, chunk_states = cann_ops_transformer.flash_gdn(
        q, k, v, g, beta, metadata, A_log=A_log, layout="BSND",
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, output_final_state=True,
        return_intermediate_states=True,
    )

torch.npu.synchronize()
assert out.shape == (batch, length, n_v, dim)
assert final_state.shape == (batch, n_v, dim, dim)
assert final_state.dtype == torch.float32
assert chunk_states.shape == (batch, 2, n_v, dim, dim)
assert chunk_states.dtype == torch.bfloat16
```

### TND变长推理

```python
import torch
import torch_npu
import cann_ops_transformer

torch.npu.set_device(0)
batch, total, n_qk, n_v, dim = 2, 98, 2, 4, 128
cu_seqlens = torch.tensor([0, 65, 98], device="npu", dtype=torch.int32)
q = torch.randn(total, n_qk, dim, device="npu", dtype=torch.bfloat16)
k = torch.randn_like(q)
v = torch.randn(total, n_v, dim, device="npu", dtype=torch.bfloat16)
g = torch.randn(total, n_v, device="npu", dtype=torch.float32)
beta = torch.randn_like(g)
A_log = torch.zeros(n_v, device="npu", dtype=torch.float32)
initial_state = torch.zeros(batch, n_v, dim, dim, device="npu", dtype=torch.bfloat16)

with torch.inference_mode():
    # 两条序列的长度分别为65和33。传入总长度98，并在两次调用中复用同一份偏移量。
    metadata = cann_ops_transformer.flash_gdn_metadata(
        cu_seqlens, batch_size=batch, nheads_qk=n_qk, nheads_v=n_v,
        seqlens=total, enable_grad=False, layout="TND",
    )
    out, final_state, chunk_states = cann_ops_transformer.flash_gdn(
        q, k, v, g, beta, metadata, initial_state=initial_state, A_log=A_log,
        cu_seqlens=cu_seqlens, layout="TND", output_final_state=True,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )

torch.npu.synchronize()
assert out.shape == (total, n_v, dim)
assert final_state.shape == (batch, n_v, dim, dim)
assert final_state.dtype == initial_state.dtype
assert chunk_states is None
```

### 自动求导训练

本例在梯度记录开启时运行。请先确认已注册与前向版本兼容的`flash_gdn_grad`和`flash_gdn_grad_metadata`。

```python
import torch
import torch_npu
import cann_ops_transformer

torch.npu.set_device(0)
batch, length, n_qk, n_v, dim = 1, 64, 1, 1, 128

# 不进入推理模式，让PyTorch记录前向计算。
q = torch.randn(batch, length, n_qk, dim, device="npu", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn_like(q, requires_grad=True)
v = torch.randn(batch, length, n_v, dim, device="npu", dtype=torch.bfloat16, requires_grad=True)
g = torch.randn(batch, length, n_v, device="npu", dtype=torch.bfloat16)
beta = torch.randn_like(g)
A_log = torch.zeros(n_v, device="npu", dtype=torch.float32)

# 生成前反向调度信息。本例不请求分块入口状态。
metadata = cann_ops_transformer.flash_gdn_metadata(
    batch_size=batch, nheads_qk=n_qk, nheads_v=n_v,
    seqlens=length, enable_grad=True, layout="BSND",
)
out, final_state, chunk_states = cann_ops_transformer.flash_gdn(
    q, k, v, g, beta, metadata, A_log=A_log, layout="BSND",
    use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True, output_final_state=True,
    disable_recompute=False,
)
out.float().sum().backward()
torch.npu.synchronize()
assert q.grad is not None and q.grad.shape == q.shape
assert v.grad is not None and v.grad.shape == v.shape
assert final_state.shape == (batch, n_v, dim, dim)
assert chunk_states is None
```
