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
        release_comm: bool = False,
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
    workspace_bytes=None,
)
```

**参数说明**：

| 参数名 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:------|:----------|:----------|:----------|
| `S` | 必选 | 每rank token数，须满足`S >= 1`。 | `int` | - |
| `H` | 必选 | hidden size，同时是专家FFN输入维，须满足`1 <= H <= 8192`。 | `int` | - |
| `Hp` | 必选 | 专家FFN中间维，须满足`Hp >= 1`；与`H`共同决定权重行宽`W = H × Hp`，`W`须为512的倍数。 | `int` | - |
| `K` | 必选 | 每token top-k，须满足`1 <= K <= 32`且`K <= E`。 | `int` | - |
| `E` | 必选 | EP组专家总数，须满足`E <= 1024`且`E % num_ep_ranks == 0`。 | `int` | - |
| `num_ep_ranks` | 必选 | EP组rank数，取值`[2, 128]`，且须等于`group`的world size。 | `int` | - |
| `group` | 必选 | MoonEP上下文与ElasticBuffer共用的通信组。 | `ProcessGroup` | - |
| `num_sms` | 可选 | 预留参数，当前仅支持`None`，其他值报错。 | `int` | - |
| `token_padding` | 可选 | 预留参数，当前不生效；须为正整数，默认`128`。 | `int` | - |
| `weight_dtype` | 可选 | 权重数据类型，决定权重dtype及是否需要FP8 scales；支持`bf16`、`fp16`、`e4m3fn`（对应`FLOAT8_E4M3FN`）、`e5m2`，默认`bf16`。权重scale固定为`torch.float8_e8m0fnu`。 | `str`或`torch.dtype` | - |
| `grad_dtype` | 可选 | 梯度数据类型，决定`reduce_grad`输入及归并结果的数据类型；支持`bf16`、`fp16`、`fp32`，默认`bf16`。输入梯度dtype须与此处一致。 | `str`或`torch.dtype` | - |
| `comm_alg` | 可选 | 通信端口策略，仅支持`auto`/`clos_only`，默认`auto`。`auto` 同时使用 FullMesh 和 Clos 端口；`clos_only` 仅使用 Clos 端口。全 EP rank 须取相同值。 | `str` | - |
| `workspace_bytes` | 可选 | 显式指定申请的 workspace 字节数；缺省按当前 shape 的 `Buffer.workspace_requirement(...)` 计算。须不小于当前shape需求；批量场景可传入全用例需求最大值，使不同shape复用同一大容量上下文，避免后续更大shape触发重建。 | `int` | - |

**静态方法 `Buffer.workspace_requirement(S, H, Hp, K, E, num_ep_ranks, *, weight_dtype="bf16", grad_dtype="bf16") -> int`**：返回该shape构造Buffer所需的最小workspace字节数；批量场景可先对全部用例取最大值，作为`workspace_bytes`传入。

**输出说明**：无返回值，构造`Buffer`实例。构造内含workspace注册，并按`comm_alg`建立URMA连接。ElasticBuffer在首次`dispatch`/`combine`时懒构造。

构造前会尝试从进程级上下文池复用同`group`/`comm_alg`下已`destroy()`归还的空闲通信上下文（要求 workspace 容量不小于当前shape请求值）；命中时跳过URMA建链与workspace分配，仅重置与shape绑定的plan/权重视图等状态；无可用空闲上下文时新建。多个Buffer同时存活时不会共享同一上下文。同 EP 组各 rank 须以相同顺序构造/销毁 Buffer；workspace 请求按组内最大值协商，若任一 rank 无法复用空闲上下文则全组一起重建，避免各 rank 复用/重建路径不一致导致建链失配。

后续接口中，`Wg`表示对应权重或梯度组的展平行宽，`Sg`表示对应mxfp8 scale组的展平行宽；等宽3组形态下`Wg=W`，W13的gate_up组宽为`2W`。

### dispatch

**功能**：执行前向token分发，或反向梯度重分发。

- 首次前向：传`topk_experts_sk`与`tokens_per_expert`，内部完成规划并分发token。
- 反向：将 MoE 层输出梯度 `grad_output_sh`（形状 `(S, H)`）作为 `hidden_sh` 传入，并传 `plan=plan` 复用规划结果；不传 `topk_experts_sk`、`tokens_per_expert` 或 `route_weights_sk`。
- FP8 透传时，`hidden_sh` 参数传入 `(x_fp8, scales)` 元组；`hidden_sh` 仍是同一个参数，不是额外新增参数。

| 模式 | `topk_experts_sk` | `tokens_per_expert` | `plan` | `route_weights_sk` |
|:-----|:------------------|:--------------------|:-------|:-------------------|
| 首次前向 | 必传 | 必传 | 不传 | 可选 |
| 反向 | 禁传 | 禁传 | 必传 | 禁传 |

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

| 参数名 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:------|:----------|:----------|:----------|
| `hidden_sh` | 必选 | 前向 token 数据，或反向输出梯度 `grad_output_sh`。<br>普通模式传 `(S,H)` 张量；FP8 透传时传入 `(x_fp8, scales)` 元组。张量须连续。 | 普通：`bfloat16`/`float16`<br>FP8：`float8_e4m3fn`/`float8_e5m2` + scales `float32`/`float8_e8m0fnu` | 普通：`(S,H)`<br>FP8：`((S,H),(S,H1))` |
| `route_weights_sk` | 可选 | 前向路由权重；首次前向可选，反向禁传。 | `float32` | `(S, K)` |
| `topk_experts_sk` | 可选 | 前向top-k专家索引，取值须在`[0, E)`内；首次前向必传，反向禁传。 | `int32` | `(S, K)` |
| `tokens_per_expert` | 可选 | 前向各专家token计数，须为`topk_experts_sk`对应的专家直方图；首次前向必传，反向禁传。 | `int32` | `(E,)` |
| `plan` | 可选 | 首次前向不传；反向必传。传入后禁传`topk_experts_sk`/`tokens_per_expert`。 | `MoonepPlan` | - |
| `do_cpu_sync` | 可选 | `True`（默认）精确分配`cap = S × K`；`False`按最坏容量分配，避免host同步。 | `bool` | - |

**输出说明**：

| 参数名 | 描述 | 数据类型 | 维度(shape) |
|:--------|:----------|:----------|:----------|
| `hidden_nvsh` | 前向接收区，dtype与输入一致；FP8时返回`(hidden_nvsh, scales)`。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(cap, H)`<br>FP8时`scales`为`(cap, H1)` |
| `route_weights_nvs` | 前向接收行路由权重；未传`route_weights_sk`时为`None`。 | `float32` | `(cap,)` |
| `cu_seqlens` | 前向plan的分段偏移；反向返回`plan.cu_seqlens`。 | `int32` | `(2*epn,)` |
| `plan` | 首次前向返回新建规划结果；反向原样返回入参`plan`。 | `MoonepPlan` | - |
| `grad_expert_output_nvsh` | 反向梯度接收区；FP8时返回`(grad_expert_output_nvsh, scales)`。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(cap, H)` |

**规划结果字段说明**：

`dispatch`返回的`plan`为内部规划结果`MoonepPlan`，其中`N = S × K`，字段如下：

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

| 参数名 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:------|:----------|:----------|:----------|
| `plan` | 必选 | `dispatch`前向返回的规划结果，提供`experts_to_copy`用于确定权重推送目标槽位。 | `MoonepPlan` | - |
| `local_gate_weight` | 3组形态必选 | 仅3组形态使用。gate home权重。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(epn, Wg)`或`(epn, Hp, H)` |
| `local_up_weight` | 3组形态必选 | 仅3组形态使用。up home权重。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(epn, Wg)`或`(epn, Hp, H)` |
| `local_down_weight` | 必选 | down home权重；3组和W13形态都使用。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(epn, Wg)`或`(epn, Hp, H)` |
| `local_gate_up_weight` | W13形态必选 | 仅W13形态使用。W13交织权重。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | `(epn, 2W)`或等价形态 |
| `local_gate_scales` | FP8 3组形态必选 | gate的mxfp8 scale；3组形态使用。 | `float8_e8m0fnu` | `(epn, Sg)`或不少于2维的等价形态 |
| `local_up_scales` | FP8 3组形态必选 | up的mxfp8 scale；shape与`local_gate_scales`同规则，3组形态使用。 | `float8_e8m0fnu` | `(epn, Sg)`或等价形态 |
| `local_down_scales` | FP8 必选 | down的mxfp8 scale；shape与`local_gate_scales`同规则，3组和W13形态都使用。 | `float8_e8m0fnu` | `(epn, Sg)`或等价形态 |
| `local_gate_up_scales` | FP8 W13形态必选 | W13交织scale；仅W13形态使用。 | `float8_e8m0fnu` | `(epn, 2Sg)`或不少于2维的等价形态 |
| `async_finish` | 可选 | 是否异步完成，默认`False`。开启后调用方需自行保证后续消费与输入复用的依赖。 | `bool` | - |

**输出说明**：

| 参数名 | 描述 | 数据类型 | 维度(shape) |
|:--------|:----------|:----------|:----------|
| `views` | 权重预取视图元组：3组为`(gate_pb, up_pb, down_pb)`，W13为`(gate_up_pb, down_pb)`；前`epn`行为home行，后`epn`行为副本行。 | `bfloat16`、`float16`、`float8_e4m3fn`、`float8_e5m2` | 每个视图`(2*epn, 对应权重行宽)` |
| `scales` | scale预取视图元组：3组为`(gate_sb, up_sb, down_sb)`，W13为`(gate_up_sb, down_sb)`；行序与权重视图一致；未量化时为`()`。 | `float8_e8m0fnu` | 每个视图`(2*epn, 对应scale行宽)` |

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

| 参数名 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:------|:----------|:----------|:----------|
| `plan` | 必选 | 所选方向`dispatch`绑定的规划结果，提供路由和分段信息；须与该dispatch的plan为同一对象。 | `MoonepPlan` | - |
| `hidden_nvsh` | 必选 | 专家输出，决定待回收的数据；支持`bfloat16`/`float16`，尾行须零填充到`cap`。张量须连续。 | `bfloat16`、`float16` | `(cap, H)` |
| `route_weights_nvs` | 可选 | 前向`dispatch`返回的接收行权重；传入该参数即选择前向加权聚合，反向不传。 | `float32` | `(cap,)` |

**输出说明**：

| 参数名 | 描述 | 数据类型 | 维度(shape) |
|:--------|:----------|:----------|:----------|
| `output_sh` | 前向返回token主序回收结果，dtype与输入一致。 | `bfloat16`、`float16` | `(S, H)` |
| `gathered_route_weights_sk` | 前向返回回收权重；反向或未传`route_weights_nvs`时为`None`。 | `float32` | `(S, K)` |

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

| 参数名 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:------|:----------|:----------|:----------|
| `plan` | 必选 | `dispatch`返回的规划结果，提供`experts_to_copy`用于确定副本梯度归并目标。 | `MoonepPlan` | - |
| `local_gate_grad` | 3组形态必选 | 仅3组形态使用。gate的full-dW；前`epn`行为home种子，后`epn`行为副本梯度。 | `bfloat16`、`float16`、`float32` | `(2*epn, Wg)`或`(2*epn, Hp, H)` |
| `local_up_grad` | 3组形态必选 | 仅3组形态使用。up的full-dW，行序与gate一致。 | `bfloat16`、`float16`、`float32` | `(2*epn, Wg)`或`(2*epn, Hp, H)` |
| `local_down_grad` | 必选 | down的full-dW；3组和W13形态都使用。 | `bfloat16`、`float16`、`float32` | `(2*epn, Wg)`或`(2*epn, Hp, H)` |
| `local_gate_up_grad` | W13形态必选 | 仅W13形态使用。W13交织full-dW。 | `bfloat16`、`float16`、`float32` | `(2*epn, 2W)` |
| `async_finish` | 可选 | 是否异步完成，默认`False`。开启后调用方需自行保证后续消费与输入复用的依赖。 | `bool` | - |

**输出说明**：

| 参数名 | 描述 | 数据类型 | 维度(shape) |
|:--------|:----------|:----------|:----------|
| `gate_rb`/`up_rb`/`down_rb` | 3组形态的归并结果；返回视图与对应输入共享存储。 | `bfloat16`、`float16`、`float32` | `(epn, Wg)` |
| `gate_up_rb`/`down_rb` | W13形态的归并结果；返回视图与对应输入共享存储。 | `bfloat16`、`float16`、`float32` | `gate_up_rb`为`(epn, 2W)`，`down_rb`为`(epn, Wg)` |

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
Buffer.destroy(*, release_group=False, release_eb=False, release_comm=False) -> None
```

**参数说明**：

| 参数名 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|:--------|:------|:----------|:----------|:----------|
| `release_group` | 可选 | 仅为兼容保留，默认为`False`；通信组仍由调用方销毁。 | `bool` | - |
| `release_eb` | 可选 | 是否显式回收ElasticBuffer，默认为`False`。 | `bool` | - |
| `release_comm` | 可选 | 是否关闭并移除可复用的共享通信上下文缓存，默认为`False`（仅归还到进程级上下文池，保留连接/workspace供后续同`group`/`comm_alg`的Buffer复用；进程退出或`clear_moonep_context_cache()`时回收）。 | `bool` | - |

**输出说明**：无返回值。

## 约束说明

- **环境与通信域**：
  - 构造前完成`dist.init_process_group(backend="hccl")`；一进程一卡并绑定`torch.npu.set_device(local_rank)`。
  - `group`仅接受单个`ProcessGroup`，同时用于MoonEP上下文与ElasticBuffer；同一模型中的dispatch/combine仅支持同一EP通信域，域内不能有其他算子。

- **形状与分组**：
  - `E % R == 0`、各rank的`S`一致；其余范围见参数表。
  - plan内部贪心均衡使用的`dem`、`order`两张`R × E` int32矩阵（常驻UB）须满足`2 × R × E × 4 <= 192 KiB`，即`R × E <= 24576`。
  - 权重行宽`W = H × Hp`须为512的倍数；`reduce_grad`的`Wg`同样须为512的倍数。
  - 权重/梯度支持3组形态或W13交织形态，总宽不超过`3W`。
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

## 调用示例

以下示例可在单机 2 卡上运行，展示 MoonEP 前向、反向和资源清理的完整调用流程。

将代码保存为 `moonep_example.py`，然后执行：

```bash
torchrun --nproc_per_node=2 moonep_example.py
```

```python
import os

import torch
import torch.distributed as dist
import torch_npu
from cann_ops_transformer.ops.mc2.moonep import Buffer


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 2

    S, H, Hp, K, E = 1, 512, 1, 1, 2
    W = H * Hp
    epn = E // world_size
    buf = Buffer(S, H, Hp, K, E, world_size, dist.group.WORLD)

    hidden_sh = torch.full((S, H), float(rank + 1), dtype=torch.bfloat16, device="npu")
    route_weights_sk = torch.ones((S, K), dtype=torch.float32, device="npu")
    topk_experts_sk = torch.tensor([[1 - rank]], dtype=torch.int32, device="npu")
    tokens_per_expert = torch.bincount(topk_experts_sk.flatten().cpu(), minlength=E).to(
        dtype=torch.int32, device="npu"
    )

    hidden_nvsh, route_weights_nvs, _, plan = buf.dispatch(
        hidden_sh,
        route_weights_sk,
        topk_experts_sk,
        tokens_per_expert,
    )

    local_gate_weight = torch.ones((epn, W), dtype=torch.bfloat16, device="npu")
    local_up_weight = torch.ones_like(local_gate_weight)
    local_down_weight = torch.ones_like(local_gate_weight)
    (gate_view, up_view, down_view), _ = buf.prefetch_weight(
        plan=plan,
        local_gate_weight=local_gate_weight,
        local_up_weight=local_up_weight,
        local_down_weight=local_down_weight,
    )

    # Use the identity expert to keep the example focused on MoonEP calls.
    expert_output_nvsh = hidden_nvsh.clone()
    output_sh, _, _ = buf.combine(
        plan=plan,
        hidden_nvsh=expert_output_nvsh,
        route_weights_nvs=route_weights_nvs,
    )

    grad_expert_output_nvsh, _, _, _ = buf.dispatch(
        torch.ones_like(output_sh),
        plan=plan,
    )
    buf.combine(plan=plan, hidden_nvsh=grad_expert_output_nvsh)
    buf.reduce_grad(
        plan=plan,
        local_gate_grad=torch.ones_like(gate_view),
        local_up_grad=torch.ones_like(up_view),
        local_down_grad=torch.ones_like(down_view),
    )

    torch.npu.synchronize()
    print(f"MoonEP 2-card example passed on rank {rank}", flush=True)
    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```
