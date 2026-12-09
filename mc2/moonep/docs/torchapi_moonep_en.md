# MoonEP

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-04T00:00:00.000Z -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

MoonEP is an operator library for EP (Expert Parallelism). It uses dynamic redundant experts to keep the token load on every rank perfectly balanced.

One MoE layer forward and backward pass consists of four interfaces:

- `dispatch`: performs planning and dispatches tokens in the forward pass; reuses the planning result to redistribute gradients in the backward pass.
- `prefetch_weight`: pushes the requested home-expert replicas from this rank to the matching consumer-rank slots.
- `combine`: gathers and reduces expert outputs according to the routing recorded by dispatch.
- `reduce_grad`: merges replica gradients back to the home experts.

`plan` is generated inside `dispatch`; callers do not need to invoke a separate `plan` step.

`dispatch` and `combine` are carried by the `cann_ops_transformer` ElasticBuffer.

`prefetch_weight` and `reduce_grad` use the MoonEP private workspace.

## Function Prototype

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

## Parameters

### Buffer

**Description**: Constructs a MoonEP `Buffer` instance. Computes the workspace capacity, creates the communication context, and finalizes the weight and gradient dtypes.

**Function Prototype**:

```python
Buffer(
    S, H, Hp, K, E, num_ep_ranks, group,
    num_sms=None, token_padding=128,
    *, weight_dtype="bf16", grad_dtype="bf16", comm_alg="auto",
)
```

**Parameters**:

| Parameter Name | Parameter Type | Required/Optional | Description | Data Type | Shape |
|:-----------|:--------------|:-------------|:-----------|:-----------|:-------------|
| `S` | `int` | Required | Number of tokens per rank; `S >= 1`. | `int` | - |
| `H` | `int` | Required | Hidden size and expert FFN input dimension; `1 <= H <= 8192`. | `int` | - |
| `Hp` | `int` | Required | Expert FFN intermediate dimension; `Hp >= 1`. Together with `H`, determines `W = H × Hp`, which must be a multiple of 512. | `int` | - |
| `K` | `int` | Required | Top-k per token; `1 <= K <= 32` and `K <= E`. | `int` | - |
| `E` | `int` | Required | Total number of experts in the EP group; `E <= 1024` and `E % num_ep_ranks == 0`. | `int` | - |
| `num_ep_ranks` | `int` | Required | Number of EP ranks, in `[2, 128]`; must equal the `group` world size. | `int` | - |
| `group` | `torch.distributed.ProcessGroup` | Required | Communication group shared by the MoonEP context and ElasticBuffer. | `ProcessGroup` | - |
| `num_sms` | `Optional[int]` | Optional | Reserved; only `None` is supported, and other values raise an error. | `int` | - |
| `token_padding` | `int` | Optional | Reserved and currently has no effect. Must be a positive integer; default `128`. | `int` | - |
| `weight_dtype` | `Union[str, torch.dtype]` | Optional | Weight data type. Determines the weight dtype and whether FP8 scales are required; supports `bf16`, `fp16`, `e4m3fn` (corresponding to `FLOAT8_E4M3FN`), and `e5m2`. Default `bf16`. Weight scales are always `torch.float8_e8m0fnu`. | `str` or `torch.dtype` | - |
| `grad_dtype` | `Union[str, torch.dtype]` | Optional | Gradient data type for the inputs and merged result of `reduce_grad`; supports `bf16`, `fp16`, and `fp32`. Default `bf16`. Input gradients must use this dtype. | `str` or `torch.dtype` | - |
| `comm_alg` | `str` | Optional | Communication port strategy. Only `"auto"` / `"clos_only"` are supported, defaulting to `"auto"`. `"auto"` uses both the FullMesh and Clos ports (shared Clos main plane plus per-pair mesh second plane, dual-plane form); `"clos_only"` uses only the Clos port and never the FullMesh port. All EP ranks must use the same value. | `str` | - |

**Return Values**: None. The `Buffer` instance is constructed. Construction registers the workspace and creates the URMA connection according to the `comm_alg` port strategy. The ElasticBuffer is created lazily on the first `dispatch` or `combine`.

In the following interfaces, `Wg` is the flattened row width of the corresponding weight or gradient group, and `Sg` is the flattened row width of the corresponding mxfp8 scale group. For equal-width three-group layouts, `Wg=W`; the W13 gate_up group has width `2W`.

**Query Properties**:

`Buffer` provides the following read-only properties:

| Property | Type | Description |
|:----------|:------|:-------------|
| `rank` | `int` | Current rank ID |
| `rank_size` | `int` | Number of ranks in the EP communication domain |
| `epn` | `int` | Number of experts per rank, `E / R` |
| `H` | `int` | Hidden size |
| `Hp` | `int` | Expert FFN intermediate dimension |
| `weight_dtype` | `torch.dtype` | Weight dtype |
| `grad_dtype` | `torch.dtype` | Gradient dtype |
| `layout_groups` | `Optional[int]` | Weight group form |
| `heap_required_bytes` | `int` | Theoretical workspace requirement in bytes |
| `heap_bytes` | `int` | Actual workspace allocation in bytes |
| `destroyed` | `bool` | Whether the instance has been destroyed |
| `num_sms` | `Optional[int]` | Current value of the reserved parameter |
| `token_padding` | `int` | Current value of the reserved parameter |

### dispatch

**Description**: Performs forward token dispatch or backward gradient redistribution.

- First forward: pass `topk_experts_sk` and `tokens_per_expert`; planning is performed internally.
- Cached forward: pass `plan` and `route_weights_sk` to redispatch with the same routing; do not pass `topk_experts_sk`/`tokens_per_expert`.
- Backward: pass the output gradient as `hidden_sh` and pass `plan=plan` to reuse the planning result. Do not pass `topk_experts_sk`, `tokens_per_expert`, or `route_weights_sk`.
- For FP8 passthrough, pass `hidden_sh` as `(x_fp8, scales)`.

| Mode | `topk_experts_sk` | `tokens_per_expert` | `plan` | `route_weights_sk` |
|:-----|:------------------|:--------------------|:-------|:-------------------|
| First forward | Required | Required | Not passed | Optional |
| Cached forward | Forbidden | Forbidden | Required | Required |
| Backward | Forbidden | Forbidden | Required | Forbidden |

`plan` is mutually exclusive only with the re-planning inputs `topk_experts_sk`/`tokens_per_expert`; cached forward still requires `route_weights_sk`.

**Formula**:

Exact receive-area allocation:

$$cap = S \times K$$

Worst-case capacity allocation:

$$cap = R \times S \times \min(K, 2 \times epn)$$

Here `R = num_ep_ranks` and `epn = E / R`. The number of valid receive rows is always `S × K`, given by `cu_seqlens`.

FP8 `scales` column width:

$$H1 = \begin{cases}
\lceil H / 128 \rceil, & \text{scales dtype = float32} \\
\operatorname{Align2}(\lceil H / 32 \rceil), & \text{scales dtype = float8\_e8m0fnu}
\end{cases}$$

**Function Prototype**:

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

**Parameters**:

| Parameter Name | Parameter Type | Required/Optional | Description | Data Type | Shape |
|:-----------|:--------------|:-------------|:-----------|:-----------|:-------------|
| `hidden_sh` | `Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]` | Required | Token data to dispatch or backward output gradients. Supports `bfloat16`/`float16`; for FP8 passthrough, pass `(x_fp8, scales)`, where `x_fp8` supports `e4m3fn`/`e5m2`. The tensor must be contiguous. | `bfloat16`/`float16`/`float8_e4m3fn`/`float8_e5m2` | `(S, H)`; for FP8, `(S, H)` and `(S, H1)` |
| `route_weights_sk` | `Optional[torch.Tensor]` | Optional | Forward routing weights. Optional for first forward, required for cached forward, and forbidden for backward. | `float32` | `(S, K)` |
| `topk_experts_sk` | `Optional[torch.Tensor]` | Optional | Forward top-k expert indices with values in `[0, E)`. Required for first forward; forbidden for cached forward and backward. | `int32` | `(S, K)` |
| `tokens_per_expert` | `Optional[torch.Tensor]` | Optional | Forward per-expert token counts, consistent with the histogram of `topk_experts_sk`. Required for first forward; forbidden for cached forward and backward. | `int32` | `(E,)` |
| `plan` | `Optional[MoonepPlan]` | Optional | Not passed for first forward; required for cached forward and backward. When set, only `topk_experts_sk`/`tokens_per_expert` are forbidden; cached forward still requires `route_weights_sk`. | `MoonepPlan` | - |
| `do_cpu_sync` | `bool` | Optional | `True` (default) allocates exactly with `cap = S × K`; `False` allocates the worst-case capacity to avoid host synchronization. | `bool` | - |

**Return Values**:

| Parameter Name | Parameter Type | Required/Optional | Description | Data Type | Shape |
|:-----------|:--------------|:-------------|:-----------|:-----------|:-------------|
| `hidden_nvsh` | `Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]` | Required | Forward receive area with the same dtype as the input. For FP8, returns `(hidden_nvsh, scales)`. | `bfloat16`/`float16`/`float8_e4m3fn`/`float8_e5m2` | `(cap, H)`; for FP8, `scales` is `(cap, H1)` |
| `route_weights_nvs` | `Optional[torch.Tensor]` | Required | Forward receive-row routing weights. It is `None` when `route_weights_sk` is not passed. | `float32` | `(cap,)` |
| `cu_seqlens` | `torch.Tensor` | Required | Segment offsets of the forward plan. Backward returns `plan.cu_seqlens`. | `int32` | `(2*epn,)` |
| `plan` | `MoonepPlan` | Required | Newly created only for the first forward. Cached forward and backward return the input `plan` unchanged. | `MoonepPlan` | - |
| `grad_expert_output_nvsh` | `Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]` | Required | Backward gradient receive area. For FP8, returns `(grad_expert_output_nvsh, scales)`. | `bfloat16`/`float16`/`float8_e4m3fn`/`float8_e5m2` | `(cap, H)` |

**Planning result fields**:

The `plan` returned by `dispatch` is the internal planning result `MoonepPlan`, with the following fields:

| Field | Type | Shape | Description |
|:-------|:------|:-------|:-------------|
| `dst_n` | `INT32` | `(N,)` | Zero placeholder |
| `cu_seqlens` | `INT32` | `(2*epn,)` | Cumulative segment-end offsets for the current rank's 2*epn home/replica slots |
| `experts_to_copy` | `INT32` | `(R, epn)` | Replica list; `-1` means no remote replica |
| `src_n` | `INT32` | `(N,)` | Zero placeholder |
| `vtopk` | `INT32` | `(S, K)` | Virtual expert IDs in the extended `2E` space |

### prefetch_weight

**Description**: Pushes the requested home-expert replicas from this rank to the matching consumer-rank prefetch slots for expert computation and subsequent `reduce_grad`. Supports the three-group form (gate/up/down) and the W13-interleaved form (gate_up/down).

**Function Prototype**:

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

**Parameters**:

All parameters are keyword arguments.

| Parameter Name | Parameter Type | Required/Optional | Description | Data Type | Shape |
|:-----------|:--------------|:-------------|:-----------|:-----------|:-------------|
| `plan` | `MoonepPlan` | Required | Planning result returned by forward `dispatch`. Provides `experts_to_copy` to determine the target prefetch slots. | `MoonepPlan` | - |
| `local_gate_weight` | `Optional[torch.Tensor]` | Optional | Three-group only. Gate home weight. | `bfloat16`/`float16`/`float8_e4m3fn`/`float8_e5m2` | `(epn, Wg)` or `(epn, Hp, H)` |
| `local_up_weight` | `Optional[torch.Tensor]` | Optional | Three-group only. Up home weight. | `bfloat16`/`float16`/`float8_e4m3fn`/`float8_e5m2` | `(epn, Wg)` or `(epn, Hp, H)` |
| `local_down_weight` | `Optional[torch.Tensor]` | Optional | Down home weight. Used by both the three-group and W13 forms. | `bfloat16`/`float16`/`float8_e4m3fn`/`float8_e5m2` | `(epn, Wg)` or `(epn, Hp, H)` |
| `local_gate_up_weight` | `Optional[torch.Tensor]` | Optional | W13 only. W13-interleaved weight. Mutually exclusive with separate gate/up parameters. | `bfloat16`/`float16`/`float8_e4m3fn`/`float8_e5m2` | `(epn, 2W)` or an equivalent form |
| `local_gate_scales` | `Optional[torch.Tensor]` | Optional | Gate mxfp8 scale. Used by the three-group form. | `float8_e8m0fnu` | `(epn, Sg)` or an equivalent form with at least 2 dimensions |
| `local_up_scales` | `Optional[torch.Tensor]` | Optional | Up mxfp8 scale with the same shape rules as `local_gate_scales`. Used by the three-group form. | `float8_e8m0fnu` | `(epn, Sg)` or an equivalent form |
| `local_down_scales` | `Optional[torch.Tensor]` | Optional | Down mxfp8 scale with the same shape rules as `local_gate_scales`. Used by both the three-group and W13 forms. | `float8_e8m0fnu` | `(epn, Sg)` or an equivalent form |
| `local_gate_up_scales` | `Optional[torch.Tensor]` | Optional | W13-interleaved scale. Used only by the W13 form. | `float8_e8m0fnu` | `(epn, 2Sg)` or an equivalent form with at least 2 dimensions |
| `async_finish` | `bool` | Optional | `False` (default) returns `(views, scales)` without an event; `True` returns `((views, scales), event)`. `False` does not guarantee host-side completion. | `bool` | - |

**Return Values**:

| Parameter Name | Parameter Type | Required/Optional | Description | Data Type | Shape |
|:-----------|:--------------|:-------------|:-----------|:-----------|:-------------|
| `views` | `Tuple[torch.Tensor, ...]` | Required | Tuple of weight prefetch views: `(gate_pb, up_pb, down_pb)` for the three-group form, or `(gate_up_pb, down_pb)` for W13. The first `epn` rows are home rows and the last `epn` rows are replica rows. | `bfloat16`/`float16`/`float8_e4m3fn`/`float8_e5m2` | Each view is `(2*epn, corresponding weight row width)` |
| `scales` | `Tuple[torch.Tensor, ...]` | Required | Tuple of scale prefetch views: `(gate_sb, up_sb, down_sb)` for the three-group form, or `(gate_up_sb, down_sb)` for W13. The row order follows the weight views; `()` when unquantized. | `float8_e8m0fnu` | Each view is `(2*epn, corresponding scale row width)` |
| `event` | `Optional[torch.npu.Event]` | Optional | Returned only when `async_finish=True`. The returned `torch.npu.Event` records completion on the current stream; use `wait_event` or an equivalent dependency before cross-stream consumption or input reuse. | `torch.npu.Event` | - |

### combine

**Description**: Gathers expert outputs according to the routing recorded by `dispatch` and reduces them back to the original token order.

**Formula**:

$$Y[i,:] = \sum_{k=0}^{K-1} w_{i,k} \cdot x_{\mathrm{slot}(i,k),:}$$

Here `w_{i,k}` is `route_weights_nvs[slot(i,k)]`; when `route_weights_nvs` is not passed, use `w_{i,k}=1`.

**Function Prototype**:

```python
Buffer.combine(
    *,
    plan,
    hidden_nvsh,
    route_weights_nvs=None,
) -> (output_sh, gathered_route_weights_sk, None)
```

**Parameters**:

All parameters are keyword arguments.

| Parameter Name | Parameter Type | Required/Optional | Description | Data Type | Shape |
|:-----------|:--------------|:-------------|:-----------|:-----------|:-------------|
| `plan` | `MoonepPlan` | Required | Planning result bound to the selected dispatch. Provides routing and segment information and must be the same object as that dispatch's plan. | `MoonepPlan` | - |
| `hidden_nvsh` | `torch.Tensor` | Required | Expert output. Determines the data to gather; supports `bfloat16`/`float16`, and tail rows must be zero-padded to `cap`. The tensor must be contiguous. | `bfloat16`/`float16` | `(cap, H)` |
| `route_weights_nvs` | `Optional[torch.Tensor]` | Optional | Receive-row weights returned by forward `dispatch`. Passing this parameter selects forward weighted reduction; do not pass it for backward. | `float32` | `(cap,)` |

**Return Values**:

| Parameter Name | Parameter Type | Required/Optional | Description | Data Type | Shape |
|:-----------|:--------------|:-------------|:-----------|:-----------|:-------------|
| `output_sh` | `torch.Tensor` | Required | Forward token-major gathered result with the same dtype as the input. | `bfloat16`/`float16` | `(S, H)` |
| `gathered_route_weights_sk` | `Optional[torch.Tensor]` | Required | Forward gathered weights. It is `None` in the backward pass or when `route_weights_nvs` is not passed. | `float32` | `(S, K)` |

### reduce_grad

**Description**: Accumulates full-dW gradients from replicas on all ranks back to the home experts according to `experts_to_copy`, producing home gradients for optimizer updates. The merged result overwrites the first `epn` rows of each input gradient, and the returned views share storage with those inputs; the original home seeds are overwritten.

**Function Prototype**:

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

**Parameters**:

All parameters are keyword arguments.

| Parameter Name | Parameter Type | Required/Optional | Description | Data Type | Shape |
|:-----------|:--------------|:-------------|:-----------|:-----------|:-------------|
| `plan` | `MoonepPlan` | Required | Planning result returned by `dispatch`. Provides `experts_to_copy` to determine replica-gradient merge targets. | `MoonepPlan` | - |
| `local_gate_grad` | `Optional[torch.Tensor]` | Optional | Three-group only. Gate full-dW. The first `epn` rows are home seeds and the last `epn` rows are replica gradients. | `bfloat16`/`float16`/`float32` | `(2*epn, Wg)` or `(2*epn, Hp, H)` |
| `local_up_grad` | `Optional[torch.Tensor]` | Optional | Three-group only. Up full-dW. Row order matches gate. | `bfloat16`/`float16`/`float32` | `(2*epn, Wg)` or `(2*epn, Hp, H)` |
| `local_down_grad` | `Optional[torch.Tensor]` | Optional | Down full-dW. Used by both the three-group and W13 forms. | `bfloat16`/`float16`/`float32` | `(2*epn, Wg)` or `(2*epn, Hp, H)` |
| `local_gate_up_grad` | `Optional[torch.Tensor]` | Optional | W13 only. W13-interleaved full-dW. Mutually exclusive with separate gate/up gradients. | `bfloat16`/`float16`/`float32` | `(2*epn, 2W)` |
| `async_finish` | `bool` | Optional | `False` (default) returns home-gradient views without an event; `True` returns `(home_views, event)`. `False` does not guarantee host-side completion. | `bool` | - |

**Return Values**:

| Parameter Name | Parameter Type | Required/Optional | Description | Data Type | Shape |
|:-----------|:--------------|:-------------|:-----------|:-----------|:-------------|
| `gate_rb`/`up_rb`/`down_rb` | `Tuple[torch.Tensor, ...]` | Required | Three-group merged results. The returned views share storage with the corresponding inputs. | `bfloat16`/`float16`/`float32` | `(epn, Wg)` |
| `gate_up_rb`/`down_rb` | `Tuple[torch.Tensor, ...]` | Required | W13 merged results. The returned views share storage with the corresponding inputs. | `bfloat16`/`float16`/`float32` | `gate_up_rb` is `(epn, 2W)`, `down_rb` is `(epn, Wg)` |
| `event` | `Optional[torch.npu.Event]` | Optional | Returned only when `async_finish=True`. The returned `torch.npu.Event` records completion on the current stream; use `wait_event` or an equivalent dependency before cross-stream consumption or input reuse. | `torch.npu.Event` | - |

### barrier

**Description**: Executes an intra-group symmetric-heap spin barrier. When it returns, all work previously launched on the streams of all ranks in the group has completed. This API does not use HCCL collective communication. It is suitable for phase switching, debugging, and cross-rank ordering before reusing MoonEP buffers that peers can read and write.

**Function Prototype**:

```python
Buffer.barrier() -> None
```

**Parameters**: None.

**Return Values**: None. When it returns, all previous stream work in the group has completed.

### destroy

**Description**: Idempotently releases the resources held by the `Buffer` instance. The communication group is created and destroyed by the caller; the ElasticBuffer is not destroyed by default and is released explicitly with `release_eb=True`.

**Function Prototype**:

```python
Buffer.destroy(*, release_group=False, release_eb=False) -> None
```

**Parameters**:

| Parameter Name | Parameter Type | Required/Optional | Description | Data Type | Shape |
|:-----------|:--------------|:-------------|:-----------|:-----------|:-------------|
| `release_group` | `bool` | Optional | Retained only for compatibility; default `False`. The communication group is still destroyed by the caller. | `bool` | - |
| `release_eb` | `bool` | Optional | Whether to release the ElasticBuffer explicitly; default `False`. | `bool` | - |

**Return Values**: None.

## Return Values

| API | Return values |
|:-----|:---------------|
| `Buffer` | None; constructs a `Buffer` instance. |
| `dispatch` | Forward: `(hidden_nvsh, route_weights_nvs, cu_seqlens, plan)`; backward: `(grad_expert_output_nvsh, None, plan.cu_seqlens, plan)`. |
| `prefetch_weight` | Without event: `(views, scales)`; with event: `((views, scales), event)`. |
| `combine` | `(output_sh, gathered_route_weights_sk, None)`. |
| `reduce_grad` | Three-group: `(gate_rb, up_rb, down_rb)`; W13: `(gate_up_rb, down_rb)`; with event: `((gate_rb, up_rb, down_rb), event)` or `((gate_up_rb, down_rb), event)`. |
| `barrier` | None. |
| `destroy` | None. |

## Constraints

- **Environment and communication domain**:
  - Call `dist.init_process_group(backend="hccl")` before construction. Use one process per card and bind the device with `torch.npu.set_device(local_rank)`.
  - `group` accepts a single `ProcessGroup`, used by both the MoonEP context and the ElasticBuffer. In one model, dispatch/combine support only the same EP communication domain, and no other operator is allowed in that domain.

- **Shape and grouping**:
  - `E % R == 0`; all ranks must use the same `S`. All other ranges are listed in the parameter table.
  - The two `R × E` int32 matrices `dem` and `order` used by the greedy balancing inside plan (resident in UB) must satisfy `2 × R × E × 4 <= 192 KiB` (that is, `R × E <= 24576`).
  - The weight row width `W = H × Hp` must be a multiple of 512; the `Wg` of `reduce_grad` must also be a multiple of 512.
  - Weights and gradients support the three-group form or the W13-interleaved form, with total width at most `3W`. The two forms are mutually exclusive; W13 does not accept separate gate/up parameters.
  - The three-group form requires all gate/up/down inputs, while W13 requires gate_up/down. `prefetch_weight` scales must be supplied for the whole selected layout or omitted as a whole.
  - Weight, scale, and gradient inputs must be contiguous. All weight groups must use the same dtype; all gradient groups must use the same dtype as each other and the constructor `grad_dtype`.
  - `prefetch_weight` and `reduce_grad` share the group-count and row-width layout. Once fixed by the first prefetch or reduce call, later calls are prohibited from using an incompatible layout.

- **FP8 and scales**:
  - `prefetch_weight` FP8 weights must be accompanied by scales; when scales are passed, the weights must be FP8.
  - Weight scales for `prefetch_weight` have a fixed dtype of `float8_e8m0fnu`; the first dimension is `epn`, and the flattened row width must be a multiple of 32 bytes.
  - `dispatch` input FP8 scales support `float32` and `float8_e8m0fnu`, with shape `(S, H1)`; see `dispatch` for the `H1` rule.
  - `dispatch` receive-side scales must keep the same dtype and `H1` mapping as the input. `combine` `hidden_nvsh` accepts only expert-computed bf16/fp16 results.
  - Each element of `views` has the same data type as its input weight and equals the constructor `weight_dtype`.

- **Lifetime and call order**:
  - Views and `plan` must be consumed before `destroy()`; `destroy` can be called repeatedly.
  - `prefetch_weight`/`combine`/`reduce_grad` must be called after `dispatch`; another dispatch in the same direction cannot be inserted between a dispatch and its combine.
  - The planning result can be reused across calls and between forward and backward passes. `combine` must consume the handle for the selected direction. If both forward and backward handles are pending and `route_weights_nvs` is omitted, the call fails because the direction is ambiguous.

## Deterministic Computation

MoonEP planning, dispatch, prefetch_weight, combine, and reduce_grad are deterministic. For fixed inputs, fixed routing, and a fixed communication domain, the outputs are bit-exact.

## Example

The following example is a schematic flow showing the call order for communication setup, Buffer construction, forward, backward, and cleanup. Inputs, weights, and intermediate results must be provided by the model.

```python
import os

import torch
import torch.distributed as dist
import torch_npu
from cann_ops_transformer.ops.mc2.moonep import Buffer

# ==================== Communication domain initialization ====================
local_rank = int(os.environ.get("LOCAL_RANK", 0))
torch.npu.set_device(local_rank)
dist.init_process_group(backend="hccl")

group = dist.new_group(
    ranks=list(range(dist.get_world_size())),
    backend="hccl",
    use_local_synchronization=True,
)

# ==================== Buffer construction ====================
S, H, Hp, K, E = 4096, 7168, 2048, 8, 64
buf = Buffer(
    S, H, Hp, K, E,
    num_ep_ranks=dist.get_world_size(),
    group=group,
)

# ==================== Forward ====================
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

# ==================== Backward ====================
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

# ==================== Cleanup ====================
buf.destroy()
dist.destroy_process_group()
```
