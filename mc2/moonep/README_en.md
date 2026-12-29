# MoonEP

## Applicable Products

| Product | Supported |
|:---------|:-----------|
| <term>Ascend 950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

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

## Core Concepts

| Name | Description |
|:------|:-------------|
| `S` | Number of tokens per rank |
| `H` | Hidden size, which is also the expert FFN input dimension |
| `Hp` | Expert FFN intermediate dimension |
| `K` | Top-k per token |
| `E` | Total number of experts in the EP group |
| `R` | Number of EP ranks, that is, `num_ep_ranks` |
| `epn` | Number of experts per rank, `epn = E / R` |
| `W` | Row width of one weight group, `W = H × Hp`; must be a multiple of 512 |
| `cap` | Number of rows in the dispatch receive area; exact allocation is `S × K`, and worst-case capacity is `R × S × min(K, 2·epn)` |
| `H1` | `dispatch` FP8 scales column width; `ceil(H / 128)` for `float32` and `Align2(ceil(H / 32))` for `float8_e8m0fnu` |
| `Sg` | Row width of one group's mxfp8 scale view |
| `plan` | Planning result generated inside `dispatch`, containing `cu_seqlens`, `experts_to_copy`, and `vtopk` |

## Formulas

The following formulas describe the key planning, dispatch, and gradient-merge relationships. Complete parameter definitions are in the [API reference](docs/torchapi_moonep_en.md).

### Planning and Receive Size

The total number of top-k routing entries on this rank is:

$$N = S \times K$$

The original demand for expert `e` is:

$$N_e = \sum_{i=0}^{S-1}\sum_{k=0}^{K-1}\mathbf{1}\left[e_{i,k}=e\right]$$

Exact receive-area allocation:

$$cap = S \times K$$

Worst-case capacity allocation:

$$cap = R \times S \times \min(K, 2 \times epn)$$

### reduce_grad Merge

The home gradient is the sum of the home seed gradient and all replica gradients:

$$G_{\mathrm{home}}[e,:] = G_{\mathrm{seed}}[e,:] + \sum_{\substack{(r,s)\\ experts\_to\_copy[r,s]=e}} G_{\mathrm{replica}}[r,s,:]$$

The merged result is written back in the original dtype:

$$G_{\mathrm{out}}[e,:] = \operatorname{Cast}_{dtype}\left(G_{\mathrm{home}}[e,:]\right)$$

## Parameters

The `Buffer` constructor defines the input size, communication domain, and weight/gradient types. For the complete parameter list and per-interface details, see the [API reference](docs/torchapi_moonep_en.md).

| Parameter Name | Input/Output/Attribute | Description | Data Type | Data Format |
|:------|:------|:------|:------|:------|
| `S` | Input | Number of tokens per rank | `int` | - |
| `H` | Input | Hidden size and expert FFN input dimension | `int` | - |
| `Hp` | Input | Expert FFN intermediate dimension; determines `W = H × Hp` | `int` | - |
| `K` | Input | Top-k per token | `int` | - |
| `E` | Input | Total number of experts in the EP group | `int` | - |
| `num_ep_ranks` | Input | Number of EP ranks; must equal the `group` world size | `int` | - |
| `group` | Input | Communication group shared by the MoonEP context and ElasticBuffer | `torch.distributed.ProcessGroup` | - |
| `num_sms` | Input | Reserved; currently only `None` is supported | `int` | - |
| `token_padding` | Input | Reserved and currently has no effect | `int` | - |
| `weight_dtype` | Input | Weight data type: `bf16`, `fp16`, `e4m3fn`, or `e5m2` | `str` or `torch.dtype` | - |
| `grad_dtype` | Input | Gradient data type: `bf16`, `fp16`, or `fp32` | `str` or `torch.dtype` | - |
| `comm_alg` | Input | Communication port strategy. Only `"auto"` / `"clos_only"` are supported, defaulting to `"auto"`. `"auto"` uses both the FullMesh and Clos ports in the network; `"clos_only"` uses only the Clos port and never the FullMesh port | `str` | - |

## Execution Flow

### Forward

1. `dispatch` reads `topk_experts_sk` and `tokens_per_expert`, generates the planning result, and dispatches tokens.
2. `prefetch_weight` pushes weights according to `plan.experts_to_copy` and returns weight views for expert computation.
3. The expert network uses `hidden_nvsh` and the weight views to compute outputs.
4. `combine` gathers expert outputs and reduces them into `(S, H)` according to the routing.

### Backward

1. The caller passes the output gradient and the forward `plan=plan` to `dispatch`, reusing the planning result to redistribute gradients.
2. `combine` gathers expert input gradients into `(S, H)`.
3. `reduce_grad` merges replica gradients into home gradients according to `plan.experts_to_copy`.

## Communication Port Strategy

`Buffer` selects the communication port strategy through `comm_alg` at construction time (bound at construction, registered memory is immutable, and all EP ranks must use the same value):

- `auto` (default): both the FullMesh and Clos ports in the network are used — a shared (Clos) main plane plus a per-pair mesh (FullMesh) second plane; the dispatch side splits part of the traffic onto the mesh plane according to an equal-completion-time budget (dual-plane form). Internally this is the URMA network-semantic batch path: a single jetty serves multiple peers for batched reads/writes to remote ranks, and remote `reduce_grad` gradients are read directly without copies. If shared connection setup fails (fullmesh-only topologies), it automatically falls back to the per-pair mesh form, transparent to the caller.
- `clos_only`: only the Clos port is used and the FullMesh port is never used — no per-pair mesh second plane is built; if shared connection setup fails, no per-pair fallback happens and an error is raised directly.

## API Overview

| API | Description |
|:-----|:-------------|
| `Buffer` | Sets up the workspace, communication context, and dtypes at construction time |
| `dispatch` | Forward token dispatch or backward gradient redistribution |
| `prefetch_weight` | Prefetches requested home-expert replicas to matching consumer-rank slots |
| `combine` | Gathers and reduces expert outputs |
| `reduce_grad` | Merges replica gradients back to home experts |
| `barrier` | Intra-group symmetric-heap spin barrier |
| `destroy` | Returns the communication context to the process-level cache |

## Constraints

- Call `dist.init_process_group(backend="hccl")` before construction. Use one process per card and bind the device with `torch.npu.set_device(local_rank)`.
- `comm_alg` only supports `"auto"` / `"clos_only"` (default `"auto"`) and is bound at construction. All ranks in the same EP communication group must use the same value, and the same instance's `dispatch`, `prefetch_weight`, `combine`, and `reduce_grad` use one port strategy.
- `2 <= num_ep_ranks <= 128`, and it must equal the communication group world size; `E <= 1024`, `E % R == 0`, and all ranks must use the same `S`.
- `S >= 1`, `Hp >= 1`, `1 <= K <= 32`, `K <= E`, and `1 <= H <= 8192`; `W = H × Hp` must be a multiple of 512.
- Weights and gradients support the three-group form or the W13-interleaved form, with total width at most `3W`.
- `prefetch_weight` FP8 weights must be accompanied by scales. Weight scale dtype is `float8_e8m0fnu`; the first dimension is `epn`, and the flattened row width must be a multiple of 32 bytes.
- The planning result can be reused across calls and between forward and backward passes. Another dispatch in the same direction cannot be inserted between a dispatch and its combine.

For complete parameters, return values, and examples, see the [API reference](docs/torchapi_moonep_en.md).

## Quick Start
The following example runs on two cards in a single node. Save the code as `moonep_example.py`, and then run:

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
## Calling Instructions

| Calling Method | Example | Description |
|:----------------|:---------|-------------|
| PyTorch API | [Quick Start](#quick-start) | Call MoonEP APIs through `cann_ops_transformer.ops.mc2.moonep.Buffer` |
| Complete API Reference | [English API Reference](docs/torchapi_moonep_en.md) | Prototypes, parameters, return values, constraints, and examples |
