# MoonEP

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950DT系列产品</term>：支持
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

MoonEP是面向EP（Expert Parallelism）的算子库，通过动态冗余专家让各rank的token负载完全均衡。

MoonEP一次MoE层的前向和反向由四个接口组成：

- `dispatch`：前向完成规划并分发token；反向复用规划结果分发梯度。
- `prefetch_weight`：将本rank中被请求的home专家副本推送到对应消费rank的槽位。
- `combine`：按dispatch记录的路由回收并聚合专家输出。
- `reduce_grad`：将副本梯度归并回home专家。

`plan`在`dispatch`内部生成，调用方无需单独调用`plan`步骤。

`dispatch`、`combine`由`cann_ops_transformer`的ElasticBuffer承载。

`prefetch_weight`、`reduce_grad`使用MoonEP私有workspace。

## 函数原型

```python
class Buffer:
    def __init__(
        self,
        S: int,
        H: int,
        Hp: int,
        K: int,
        E: int,
        num_ep_ranks: int,
        group: torch.distributed.ProcessGroup,
        num_sms: Optional[int] = None,
        token_padding: int = 128,
        *,
        weight_dtype: Union[str, torch.dtype] = "bf16",
        grad_dtype: Union[str, torch.dtype] = "bf16",
        comm_alg: str = "auto",
    ) -> None

    def dispatch(
        self,
        hidden_sh: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        route_weights_sk: Optional[torch.Tensor] = None,
        topk_experts_sk: Optional[torch.Tensor] = None,
        tokens_per_expert: Optional[torch.Tensor] = None,
        *,
        plan: Optional[MoonepPlan] = None,
        do_cpu_sync: bool = True,
    ) -> Tuple[
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        Optional[torch.Tensor],
        torch.Tensor,
        MoonepPlan,
    ]

    def prefetch_weight(
        self,
        *,
        plan: MoonepPlan,
        local_gate_weight: Optional[torch.Tensor] = None,
        local_up_weight: Optional[torch.Tensor] = None,
        local_down_weight: Optional[torch.Tensor] = None,
        local_gate_up_weight: Optional[torch.Tensor] = None,
        local_gate_scales: Optional[torch.Tensor] = None,
        local_up_scales: Optional[torch.Tensor] = None,
        local_down_scales: Optional[torch.Tensor] = None,
        local_gate_up_scales: Optional[torch.Tensor] = None,
        async_finish: bool = False,
    )

    def combine(
        self,
        *,
        plan: MoonepPlan,
        hidden_nvsh: torch.Tensor,
        route_weights_nvs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], object]

    def reduce_grad(
        self,
        *,
        plan: MoonepPlan,
        local_gate_grad: Optional[torch.Tensor] = None,
        local_up_grad: Optional[torch.Tensor] = None,
        local_down_grad: Optional[torch.Tensor] = None,
        local_gate_up_grad: Optional[torch.Tensor] = None,
        async_finish: bool = False,
    )

    def barrier(self) -> None

    def destroy(
        self,
        *,
        release_group: bool = False,
        release_eb: bool = False,
    ) -> None
```

## 参数说明

### Buffer

**功能**：构造MoonEP的`Buffer`实例，完成workspace容量计算、通信上下文创建、权重与梯度dtype定型。

**函数原型**：

```python
Buffer(
    S, H, Hp, K, E, num_ep_ranks, group,
    num_sms=None, token_padding=128,
    *, weight_dtype="bf16", grad_dtype="bf16", comm_alg="auto",
)
```

**参数说明**：

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:-----------|:------|:----------|:----------|:----------|
| `S` | `int` | 必选 | 每rank token数，须满足`S >= 1`。 | `int` | - |
| `H` | `int` | 必选 | hidden size，同时是专家FFN输入维，须满足`1 <= H <= 8192`。 | `int` | - |
| `Hp` | `int` | 必选 | 专家FFN中间维，须满足`Hp >= 1`；与`H`共同决定权重行宽`W = H × Hp`，`W`须为512的倍数。 | `int` | - |
| `K` | `int` | 必选 | 每token top-k，须满足`1 <= K <= 32`且`K <= E`。 | `int` | - |
| `E` | `int` | 必选 | EP组专家总数，须满足`E <= 1024`且`E % num_ep_ranks == 0`。 | `int` | - |
| `num_ep_ranks` | `int` | 必选 | EP组rank数，取值`[2, 128]`，且须等于`group`的world size。 | `int` | - |
| `group` | `torch.distributed.ProcessGroup` | 必选 | MoonEP上下文与ElasticBuffer共用的通信组。 | `ProcessGroup` | - |
| `num_sms` | `Optional[int]` | 可选 | 预留参数，当前仅支持`None`，其他值报错。 | `int` | - |
| `token_padding` | `int` | 可选 | 预留参数，当前不生效；须为正整数，默认`128`。 | `int` | - |
| `weight_dtype` | `Union[str, torch.dtype]` | 可选 | 权重数据类型，决定权重dtype及是否需要FP8 scales；支持`bf16`、`fp16`、`e4m3fn`（对应`FLOAT8_E4M3FN`）、`e5m2`，默认`bf16`。权重scale固定为`torch.float8_e8m0fnu`。 | `str`或`torch.dtype` | - |
| `grad_dtype` | `Union[str, torch.dtype]` | 可选 | 梯度数据类型，决定`reduce_grad`输入及归并结果的数据类型；支持`bf16`、`fp16`、`fp32`，默认`bf16`。输入梯度dtype须与此处一致。 | `str`或`torch.dtype` | - |
| `comm_alg` | `str` | 可选 | 通信端口策略，仅支持`"auto"` / `"clos_only"`，默认值为`"auto"`。`"auto"`表示组网中的FullMesh端口和Clos端口都会使用（共享Clos主平面 + per-pair mesh第二平面，双平面形态）；`"clos_only"`表示只使用Clos端口、不使用FullMesh端口。全EP rank须取相同值。 | `str` | - |

**输出说明**：无返回值，构造`Buffer`实例。构造内含workspace注册，并按`comm_alg`端口策略建立URMA连接。ElasticBuffer在首次`dispatch`/`combine`时懒构造。

后续接口中，`Wg`表示对应权重或梯度组的展平行宽，`Sg`表示对应mxfp8 scale组的展平行宽；等宽3组形态下`Wg=W`，W13的gate_up组宽为`2W`。

**查询属性**：

`Buffer`提供以下只读属性：

| 属性 | 类型 | 说明 |
|:------|:------|:------|
| `rank` | `int` | 当前rank编号 |
| `rank_size` | `int` | EP通信域rank数 |
| `epn` | `int` | 每rank专家数`E / R` |
| `H` | `int` | hidden size |
| `Hp` | `int` | 专家FFN中间维 |
| `weight_dtype` | `torch.dtype` | 权重dtype |
| `grad_dtype` | `torch.dtype` | 梯度dtype |
| `layout_groups` | `Optional[int]` | 权重分组形态 |
| `heap_required_bytes` | `int` | workspace理论需求字节数 |
| `heap_bytes` | `int` | workspace实际分配字节数 |
| `destroyed` | `bool` | 实例是否已销毁 |
| `num_sms` | `Optional[int]` | 预留参数当前值 |
| `token_padding` | `int` | 预留参数当前值 |

### dispatch

**功能**：执行前向token分发，或反向梯度重分发。

- 首次前向：传`topk_experts_sk`与`tokens_per_expert`，内部完成规划并分发token。
- cached前向：传`plan`与`route_weights_sk`，复用同一路由重分发，不再传`topk_experts_sk`/`tokens_per_expert`。
- 反向：传入输出梯度作为`hidden_sh`，并传`plan=plan`复用规划结果；不传`topk_experts_sk`、`tokens_per_expert`或`route_weights_sk`。
- FP8透传时，`hidden_sh`传入`(x_fp8, scales)`。

| 模式 | `topk_experts_sk` | `tokens_per_expert` | `plan` | `route_weights_sk` |
|:-----|:------------------|:--------------------|:-------|:-------------------|
| 首次前向 | 必传 | 必传 | 不传 | 可选 |
| cached前向 | 禁传 | 禁传 | 必传 | 必传 |
| 反向 | 禁传 | 禁传 | 必传 | 禁传 |

`plan`只与重新规划所需的`topk_experts_sk`/`tokens_per_expert`互斥，cached前向仍需传`route_weights_sk`。

**计算公式**：

精确分配接收区：

$$cap = S \times K$$

按最坏容量分配：

$$cap = R \times S \times \min(K, 2 \times epn)$$

其中`R = num_ep_ranks`、`epn = E / R`。有效接收行数始终为`S × K`，由`cu_seqlens`给出。

FP8 `scales`列宽：

$$H1 = \begin{cases}
\lceil H / 128 \rceil, & \text{scales dtype = float32} \\
\operatorname{Align2}(\lceil H / 32 \rceil), & \text{scales dtype = float8\_e8m0fnu}
\end{cases}$$

**函数原型**：

```python
Buffer.dispatch(
    hidden_sh,
    route_weights_sk=None,
    topk_experts_sk=None,
    tokens_per_expert=None,
    *,
    plan=None,
    do_cpu_sync=True,
) -> (hidden_nvsh, route_weights_nvs, cu_seqlens, plan)
```

**参数说明**：

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:-----------|:------|:----------|:----------|:----------|
| `hidden_sh` | `Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]` | 必选 | 待分发的token数据或反向输出梯度；支持`bfloat16`/`float16`，FP8透传时传`(x_fp8, scales)`，`x_fp8`支持`e4m3fn`/`e5m2`。张量须连续。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(S, H)`；FP8时为`(S, H)`与`(S, H1)` |
| `route_weights_sk` | `Optional[torch.Tensor]` | 可选 | 前向路由权重；首次前向可选，cached前向必传，反向禁传。 | `float32` | `(S, K)` |
| `topk_experts_sk` | `Optional[torch.Tensor]` | 可选 | 前向top-k专家索引，取值须在`[0, E)`内；首次前向必传，cached前向/反向禁传。 | `int32` | `(S, K)` |
| `tokens_per_expert` | `Optional[torch.Tensor]` | 可选 | 前向各专家token计数，须为`topk_experts_sk`对应的专家直方图；首次前向必传，cached前向/反向禁传。 | `int32` | `(E,)` |
| `plan` | `Optional[MoonepPlan]` | 可选 | 首次前向不传；cached前向/反向必传。传入后仅禁传`topk_experts_sk`/`tokens_per_expert`，cached前向仍需传`route_weights_sk`。 | `MoonepPlan` | - |
| `do_cpu_sync` | `bool` | 可选 | `True`（默认）精确分配`cap = S × K`；`False`按最坏容量分配，避免host同步。 | `bool` | - |

**输出说明**：

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:-----------|:------|:----------|:----------|:----------|
| `hidden_nvsh` | `Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]` | 必选 | 前向接收区，dtype与输入一致；FP8时返回`(hidden_nvsh, scales)`。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(cap, H)`；FP8时`scales`为`(cap, H1)` |
| `route_weights_nvs` | `Optional[torch.Tensor]` | 必选 | 前向接收行路由权重；未传`route_weights_sk`时为`None`。 | `float32` | `(cap,)` |
| `cu_seqlens` | `torch.Tensor` | 必选 | 前向plan的分段偏移；反向返回`plan.cu_seqlens`。 | `int32` | `(2*epn,)` |
| `plan` | `MoonepPlan` | 必选 | 首次前向返回新建规划结果；cached前向和反向原样返回入参`plan`。 | `MoonepPlan` | - |
| `grad_expert_output_nvsh` | `Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]` | 必选 | 反向梯度接收区；FP8时返回`(grad_expert_output_nvsh, scales)`。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(cap, H)` |

**规划结果字段说明**：

`dispatch`返回的`plan`为内部规划结果`MoonepPlan`，字段如下。

| 字段 | 类型 | shape | 说明 |
|:------|:------|:-------|:------|
| `dst_n` | `INT32` | `(N,)` | 零占位 |
| `cu_seqlens` | `INT32` | `(2*epn,)` | 当前rank接收区中2*epn个home/副本槽位的累计分段结束偏移 |
| `experts_to_copy` | `INT32` | `(R, epn)` | 副本清单，`-1`表示无远程副本 |
| `src_n` | `INT32` | `(N,)` | 零占位 |
| `vtopk` | `INT32` | `(S, K)` | 虚拟专家id，扩展空间为`2E` |

### prefetch_weight

**功能**：将本rank中被请求的home专家副本推送到对应消费rank的预取槽位，供专家计算和后续`reduce_grad`使用。支持3组形态（gate/up/down）和W13交织形态（gate_up/down）。

**函数原型**：

```python
Buffer.prefetch_weight(
    *,
    plan,
    local_gate_weight=None,
    local_up_weight=None,
    local_down_weight=None,
    local_gate_up_weight=None,
    local_gate_scales=None,
    local_up_scales=None,
    local_down_scales=None,
    local_gate_up_scales=None,
    async_finish=False,
)
```

**参数说明**：

所有参数均为关键字参数。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:-----------|:------|:----------|:----------|:----------|
| `plan` | `MoonepPlan` | 必选 | `dispatch`前向返回的规划结果，提供`experts_to_copy`用于确定权重推送目标槽位。 | `MoonepPlan` | - |
| `local_gate_weight` | `Optional[torch.Tensor]` | 可选 | 仅3组形态使用。gate home权重。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(epn, Wg)`或`(epn, Hp, H)` |
| `local_up_weight` | `Optional[torch.Tensor]` | 可选 | 仅3组形态使用。up home权重。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(epn, Wg)`或`(epn, Hp, H)` |
| `local_down_weight` | `Optional[torch.Tensor]` | 可选 | down home权重；3组和W13形态都使用。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(epn, Wg)`或`(epn, Hp, H)` |
| `local_gate_up_weight` | `Optional[torch.Tensor]` | 可选 | 仅W13形态使用。W13交织权重；与gate/up独立参数二选一。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(epn, 2W)`或等价形态 |
| `local_gate_scales` | `Optional[torch.Tensor]` | 可选 | gate的mxfp8 scale；3组形态使用。 | `float8_e8m0fnu` | `(epn, Sg)`或不少于2维的等价形态 |
| `local_up_scales` | `Optional[torch.Tensor]` | 可选 | up的mxfp8 scale；shape与`local_gate_scales`同规则，3组形态使用。 | `float8_e8m0fnu` | `(epn, Sg)`或等价形态 |
| `local_down_scales` | `Optional[torch.Tensor]` | 可选 | down的mxfp8 scale；shape与`local_gate_scales`同规则，3组和W13形态都使用。 | `float8_e8m0fnu` | `(epn, Sg)`或等价形态 |
| `local_gate_up_scales` | `Optional[torch.Tensor]` | 可选 | W13交织scale；仅W13形态使用。 | `float8_e8m0fnu` | `(epn, 2Sg)`或不少于2维的等价形态 |
| `async_finish` | `bool` | 可选 | `False`（默认）返回`(views, scales)`且不返回event；`True`返回`((views, scales), event)`。`False`不保证host阻塞到设备完成。 | `bool` | - |

**输出说明**：

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:-----------|:------|:----------|:----------|:----------|
| `views` | `Tuple[torch.Tensor, ...]` | 必选 | 权重预取视图元组：3组为`(gate_pb, up_pb, down_pb)`，W13为`(gate_up_pb, down_pb)`；前`epn`行为home行，后`epn`行为副本行。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | 每个视图`(2*epn, 对应权重行宽)` |
| `scales` | `Tuple[torch.Tensor, ...]` | 必选 | scale预取视图元组：3组为`(gate_sb, up_sb, down_sb)`，W13为`(gate_up_sb, down_sb)`；行序与权重视图一致；未量化时为`()`。 | `float8_e8m0fnu` | 每个视图`(2*epn, 对应scale行宽)` |
| `event` | `Optional[torch.npu.Event]` | 可选 | 仅`async_finish=True`时返回，为记录当前流上操作完成状态的`torch.npu.Event`；跨流消费或复用输入前须通过`wait_event`等方式建立依赖。 | `torch.npu.Event` | - |

### combine

**功能**：将专家输出按`dispatch`记录的路由信息回收并聚合为原始token顺序。

**计算公式**：

$$Y[i,:] = \sum_{k=0}^{K-1} w_{i,k} \cdot x_{\mathrm{slot}(i,k),:}$$

其中`w_{i,k}`为`route_weights_nvs[slot(i,k)]`；未传`route_weights_nvs`时取`w_{i,k}=1`。

**函数原型**：

```python
Buffer.combine(
    *,
    plan,
    hidden_nvsh,
    route_weights_nvs=None,
) -> (output_sh, gathered_route_weights_sk, None)
```

**参数说明**：

所有参数均为关键字参数。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:-----------|:------|:----------|:----------|:----------|
| `plan` | `MoonepPlan` | 必选 | 所选方向`dispatch`绑定的规划结果，提供路由和分段信息；须与该dispatch的plan为同一对象。 | `MoonepPlan` | - |
| `hidden_nvsh` | `torch.Tensor` | 必选 | 专家输出，决定待回收的数据；支持`bfloat16`/`float16`，尾行须零填充到`cap`。张量须连续。 | `bfloat16`、`float16` | `(cap, H)` |
| `route_weights_nvs` | `Optional[torch.Tensor]` | 可选 | 前向`dispatch`返回的接收行权重；传入该参数即选择前向加权聚合，反向不传。 | `float32` | `(cap,)` |

**输出说明**：

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:-----------|:------|:----------|:----------|:----------|
| `output_sh` | `torch.Tensor` | 必选 | 前向返回token主序回收结果，dtype与输入一致。 | `bfloat16`、`float16` | `(S, H)` |
| `gathered_route_weights_sk` | `Optional[torch.Tensor]` | 必选 | 前向返回回收权重；反向或未传`route_weights_nvs`时为`None`。 | `float32` | `(S, K)` |

### reduce_grad

**功能**：将各rank副本上的full-dW梯度按`experts_to_copy`关系累加回home专家，产出home梯度用于优化器更新。归并结果写回各输入梯度的前`epn`行，返回视图与输入共享存储，原始home种子会被覆盖。

**函数原型**：

```python
Buffer.reduce_grad(
    *,
    plan,
    local_gate_grad=None,
    local_up_grad=None,
    local_down_grad=None,
    local_gate_up_grad=None,
    async_finish=False,
)
```

**参数说明**：

所有参数均为关键字参数。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:-----------|:------|:----------|:----------|:----------|
| `plan` | `MoonepPlan` | 必选 | `dispatch`返回的规划结果，提供`experts_to_copy`用于确定副本梯度归并目标。 | `MoonepPlan` | - |
| `local_gate_grad` | `Optional[torch.Tensor]` | 可选 | 仅3组形态使用。gate的full-dW；前`epn`行为home种子，后`epn`行为副本梯度。 | `bfloat16`、`float16`、`float32` | `(2*epn, Wg)`或`(2*epn, Hp, H)` |
| `local_up_grad` | `Optional[torch.Tensor]` | 可选 | 仅3组形态使用。up的full-dW，行序与gate一致。 | `bfloat16`、`float16`、`float32` | `(2*epn, Wg)`或`(2*epn, Hp, H)` |
| `local_down_grad` | `Optional[torch.Tensor]` | 可选 | down的full-dW；3组和W13形态都使用。 | `bfloat16`、`float16`、`float32` | `(2*epn, Wg)`或`(2*epn, Hp, H)` |
| `local_gate_up_grad` | `Optional[torch.Tensor]` | 可选 | 仅W13形态使用。W13交织full-dW；与独立的gate/up梯度二选一。 | `bfloat16`、`float16`、`float32` | `(2*epn, 2W)` |
| `async_finish` | `bool` | 可选 | `False`（默认）返回home梯度视图且不返回event；`True`返回`(home_views, event)`。`False`不保证host阻塞到设备完成。 | `bool` | - |

**输出说明**：

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:-----------|:------|:----------|:----------|:----------|
| `gate_rb`/`up_rb`/`down_rb` | `Tuple[torch.Tensor, ...]` | 必选 | 3组形态的归并结果；返回视图与对应输入共享存储。 | `bfloat16`、`float16`、`float32` | `(epn, Wg)` |
| `gate_up_rb`/`down_rb` | `Tuple[torch.Tensor, ...]` | 必选 | W13形态的归并结果；返回视图与对应输入共享存储。 | `bfloat16`、`float16`、`float32` | `gate_up_rb`为`(epn, 2W)`，`down_rb`为`(epn, Wg)` |
| `event` | `Optional[torch.npu.Event]` | 可选 | 仅`async_finish=True`时返回，为记录当前流上操作完成状态的`torch.npu.Event`；跨流消费或复用输入前须通过`wait_event`等方式建立依赖。 | `torch.npu.Event` | - |

### barrier

**功能**：执行组内对称堆自旋屏障，返回时全组各rank在此前流上发起的工作都已完成。该接口不经HCCL集合通信，适用于阶段切换、调试以及复用对端可读写MoonEP缓冲前的跨rank顺序保证。

**函数原型**：

```python
Buffer.barrier() -> None
```

**参数说明**：无参数。

**输出说明**：无返回值。返回后全组此前流上的工作均已完成。

### destroy

**功能**：幂等释放`Buffer`实例持有的资源。通信组由调用方创建和销毁；ElasticBuffer默认不销毁，传`release_eb=True`时显式回收。

**函数原型**：

```python
Buffer.destroy(*, release_group=False, release_eb=False) -> None
```

**参数说明**：

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:-----------|:------|:----------|:----------|:----------|
| `release_group` | `bool` | 可选 | 仅为兼容保留，默认为`False`；通信组仍由调用方销毁。 | `bool` | - |
| `release_eb` | `bool` | 可选 | 是否显式回收ElasticBuffer，默认为`False`。 | `bool` | - |

**输出说明**：无返回值。

## 返回值说明

| 接口 | 返回值 |
|:------|:--------|
| `Buffer` | 无返回值，构造`Buffer`实例。 |
| `dispatch` | 前向：`(hidden_nvsh, route_weights_nvs, cu_seqlens, plan)`；反向：`(grad_expert_output_nvsh, None, plan.cu_seqlens, plan)`。 |
| `prefetch_weight` | 不返回event：`(views, scales)`；返回event：`((views, scales), event)`。 |
| `combine` | `(output_sh, gathered_route_weights_sk, None)`。 |
| `reduce_grad` | 3组：`(gate_rb, up_rb, down_rb)`；W13：`(gate_up_rb, down_rb)`；返回event时：`((gate_rb, up_rb, down_rb), event)`或`((gate_up_rb, down_rb), event)`。 |
| `barrier` | 无返回值。 |
| `destroy` | 无返回值。 |

## 约束说明

- **环境与通信域**：
  - 构造前完成`dist.init_process_group(backend="hccl")`；一进程一卡并绑定`torch.npu.set_device(local_rank)`。
  - `group`仅接受单个`ProcessGroup`，同时用于MoonEP上下文与ElasticBuffer；同一模型中的dispatch/combine仅支持同一EP通信域，域内不能有其他算子。

- **形状与分组**：
  - `E % R == 0`、各rank的`S`一致；其余范围见参数表。
  - plan内部贪心均衡使用的`dem`、`order`两张`R × E` int32矩阵（常驻UB）须满足`2 × R × E × 4 <= 192 KiB`，即`R × E <= 24576`。
  - 权重行宽`W = H × Hp`须为512的倍数；`reduce_grad`的`Wg`同样须为512的倍数。
  - 权重/梯度支持3组形态或W13交织形态，总宽不超过`3W`；两种形态二选一，W13不接受gate/up独立参数。
  - 3组形态须完整提供gate/up/down，W13须提供gate_up/down；`prefetch_weight`的scales须按所选布局整组提供或全部省略。
  - 权重、scale和梯度输入均须连续；各权重组dtype一致，各梯度组dtype一致且等于构造时`grad_dtype`。
  - `prefetch_weight`与`reduce_grad`共用组数和行宽布局；prefetch或reduce首次定型后，后续调用禁止使用不兼容布局。

- **FP8与scale**：
  - `prefetch_weight`的FP8权重必须传scales；传scales时权重必须为FP8。
  - `prefetch_weight`的权重scale类型固定为`float8_e8m0fnu`，首维为`epn`，尾部展平后行宽为32字节倍数。
  - `dispatch`的输入FP8 scales支持`float32`、`float8_e8m0fnu`，shape为`(S, H1)`，`H1`规则见`dispatch`。
  - `dispatch`接收侧scales须保持与输入一致的dtype和`H1`映射；`combine`的`hidden_nvsh`只接收专家计算后的bf16/fp16。
  - `views`元素的数据类型与对应输入权重一致，并等于构造时`weight_dtype`。

- **生命周期与调用顺序**：
  - 视图和`plan`须在`destroy()`前用完；`destroy`可重复调用。
  - `prefetch_weight`/`combine`/`reduce_grad`须在`dispatch`之后；同方向dispatch→combine之间不能再插入同方向dispatch。
  - 规划结果可跨调用/前反向复用；combine须消费所选方向的dispatch handle。前向和反向handle同时未消费且未传`route_weights_nvs`时，会因方向歧义报错。

## 确定性计算

MoonEP的规划、dispatch、prefetch_weight、combine、reduce_grad均为确定性实现；在固定输入、固定路由和固定通信域下，输出逐位一致。

## 调用示例

以下示例为流程示意，展示通信域初始化、Buffer构造、前向、反向和清理的调用顺序；输入、权重和中间结果需由实际模型提供。

```python
import os

import torch
import torch.distributed as dist
import torch_npu
from cann_ops_transformer.ops.mc2.moonep import Buffer

# ==================== 通信域初始化 ====================
local_rank = int(os.environ.get("LOCAL_RANK", 0))
torch.npu.set_device(local_rank)
dist.init_process_group(backend="hccl")

group = dist.new_group(
    ranks=list(range(dist.get_world_size())),
    backend="hccl",
    use_local_synchronization=True,
)

# ==================== Buffer构造 ====================
S, H, Hp, K, E = 4096, 7168, 2048, 8, 64
buf = Buffer(
    S, H, Hp, K, E,
    num_ep_ranks=dist.get_world_size(),
    group=group,
)

# ==================== 前向 ====================
hidden_nvsh, route_weights_nvs, cu_seqlens, plan = buf.dispatch(
    hidden_sh,
    route_weights_sk,
    topk_experts_sk,
    tokens_per_expert,
)

(gate_pb, up_pb, down_pb), _ = buf.prefetch_weight(
    plan=plan,
    local_gate_weight=w1,
    local_up_weight=w3,
    local_down_weight=w2,
)

output_sh, gathered_route_weights_sk, _ = buf.combine(
    plan=plan,
    hidden_nvsh=expert_output_nvsh,
    route_weights_nvs=route_weights_nvs,
)

# ==================== 反向 ====================
grad_expert_output_nvsh, _, _, _ = buf.dispatch(
    grad_output_sh,
    plan=plan,
)
grad_hidden_sh, _, _ = buf.combine(
    plan=plan,
    hidden_nvsh=grad_hidden_nvsh,
)

gate_rb, up_rb, down_rb = buf.reduce_grad(
    plan=plan,
    local_gate_grad=dw1,
    local_up_grad=dw3,
    local_down_grad=dw2,
)

# ==================== 清理 ====================
buf.destroy()
dist.destroy_process_group()
```
