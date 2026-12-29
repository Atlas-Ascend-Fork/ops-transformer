# chunk_kda_fwd

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:35:01.503Z pushedAt=2026-11-25T07:56:01.720Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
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

`cann_ops_transformer.ops.chunk_kda_fwd` performs KDA chunked forward computation based on `aclnnChunkKdaFwd`, and returns the attention output, the final state, and optional reverse computation intermediate quantities. For the formula, layout definitions, and complete parameter constraints, see [ChunkKdaFwd](../README_en.md).

## Prototype

```python
from cann_ops_transformer.ops import chunk_kda_fwd

chunk_kda_fwd(
    q,
    k,
    v,
    g,
    beta,
    scale,
    *,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    chunk_indices=None,
    safe_gate=False,
    lower_bound=None,
    use_gate_in_kernel=False,
    A_log=None,
    dt_bias=None,
    chunk_size=64,
    disable_recompute=False,
    return_intermediate_states=False,
    state_v_first=False,
    layout="BSND",
) -> Tuple[Optional[Tensor], ...]
```

## Parameters

| Parameter | Type | Required/Optional | Description | Data Type | Dimensions (Shape) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `q` | Tensor | Required | Query input. | bfloat16, float16 | BSND: [B, S, H, K]<br>BNSD: [B, H, S, K]<br>TND: [T, H, K]<br>NTD: [H, T, K] |
| `k` | Tensor | Required | Key input. Its shape and data type must be the same as `q`. | bfloat16, float16 | Same as `q` |
| `v` | Tensor | Required | Value input. Its data type must be the same as `q`. | bfloat16, float16 | BSND: [B, S, HV, V]<br>BNSD: [B, HV, S, V]<br>TND: [T, HV, V]<br>NTD: [HV, T, V] |
| `g` | Tensor | Required | Raw gate when `use_gate_in_kernel=true`; otherwise, the activated natural-log gate. | float32, bfloat16 | BSND: [B, S, HV, K]<br>BNSD: [B, HV, S, K]<br>TND: [T, HV, K]<br>NTD: [HV, T, K] |
| `beta` | Tensor | Required | Delta update coefficient. | float32, bfloat16 | BSND: [B, S, HV]<br>BNSD: [B, HV, S]<br>TND: [T, HV]<br>NTD: [HV, T] |
| `scale` | float | Required | Query scaling coefficient, typically `K ** -0.5`. | - | - |
| `initial_state` | Tensor | Optional | Initial state of each logical sequence. | float32 | `state_v_first=false`: [N, HV, K, V]<br>`state_v_first=true`: [N, HV, V, K] |
| `output_final_state` | bool | Optional | Whether to return the final state. Defaults to `False`. | - | - |
| `cu_seqlens` | Sequence[int], Tensor | Optional | Cumulative lengths of variable-length sequences. The first element is 0, the last element is T or S, and the elements are monotonically non-decreasing. | int64 | [N+1] |
| `cu_seqlens_cpu` | Sequence[int] | Optional | Host-side representation of `cu_seqlens`. When passed in, it overrides the device-side data. | - | [N+1] |
| `chunk_indices` | Sequence[int] | Optional | Chunk indices flattened by `(seq_id, chunk_id)`. Must use the sequence-major canonical order. When passed in, `cu_seqlens` must also be passed in. | int64 | [2×NC] |
| `safe_gate` | bool | Optional | Whether to use a bounded gate. Defaults to `False`. | - | - |
| `lower_bound` | float | Optional | Lower bound of the bounded gate. Defaults to `-5.0`. | - | - |
| `use_gate_in_kernel` | bool | Optional | Whether to compute the activated gate from the raw gate inside the kernel. Defaults to `False`. | - | - |
| `A_log` | Tensor | Optional | Gate decay parameter. Required when `use_gate_in_kernel=true`. | float32 | [HV] |
| `dt_bias` | Tensor | Optional | Gate bias. | float32 | [HV×K] |
| `chunk_size` | int | Optional | Chunk size. Supports 64 and 128. Defaults to `64`. | - | - |
| `disable_recompute` | bool | Optional | Whether to disable reverse recomputation and export all reverse intermediate quantities. Defaults to `False`. | - | - |
| `return_intermediate_states` | bool | Optional | Whether to return the input state of each chunk. Defaults to `False`. | - | - |
| `state_v_first` | bool | Optional | Whether the last two dimensions of the state use the `(V, K)` order. Defaults to `False`. | - | - |
| `layout` | str | Optional | Input layout. Supports `BSND`, `BNSD`, `TND`, and `NTD`. Defaults to `BSND`. | - | - |

## Return Values

The API always returns 12 items.

| No. | Return Item | Return Condition | Data Type | Dimensions (Shape) |
| :---: | :--- | :--- | :--- | :--- |
| 0 | `attn_out` | Always returned | Same as `q` | BSND: [B, S, HV, V]<br>TND: [T, HV, V] |
| 1 | `final_state` | `output_final_state=true` | float32 | `state_v_first=false`: [N, HV, K, V]<br>`state_v_first=true`: [N, HV, V, K] |
| 2 | `gk` | `use_gate_in_kernel=false` or `disable_recompute=true` | float32 | BSND: [B, HV, S, K]<br>TND: [HV, T, K] |
| 3 | `Aqk` | Always returned | Same as `q` | BSND: [B, HV, S, C]<br>TND: [HV, T, C] |
| 4 | `Akk` | Always returned | Same as `q` | BSND: [B, HV, S, C]<br>TND: [HV, T, C] |
| 5 | `w` | `disable_recompute=true` | Same as `q` | BSND: [B, HV, S, K]<br>TND: [HV, T, K] |
| 6 | `u` | `disable_recompute=true` | Same as `q` | BSND: [B, HV, S, V]<br>TND: [HV, T, V] |
| 7 | `qg` | `disable_recompute=true` | Same as `q` | BSND: [B, HV, S, K]<br>TND: [HV, T, K] |
| 8 | `kg` | `disable_recompute=true` | Same as `q` | BSND: [B, HV, S, K]<br>TND: [HV, T, K] |
| 9 | `v_new` | `disable_recompute=true` | Same as `q` | BSND: [B, HV, S, V]<br>TND: [HV, T, V] |
| 10 | `h` | `disable_recompute=true` or `return_intermediate_states=true` | Same as `q` | BSND: [B, NC, HV, K, V]<br>TND: [NC, HV, K, V]<br>The last two dimensions are swapped when `state_v_first=true` |
| 11 | `initial_state` | Always returns the input object; `None` when not passed in | Same as input | Same as input |

When the return condition is not satisfied, the corresponding item is `None`. Optional outputs only affect the return values and do not change the algorithm semantics.

## Constraints

- `H` and `HV` must be positive integers, satisfying `HV >= H`, `HV <= 128`, and `HV % H == 0`.
- `K` and `V` must each be multiples of 16 in [16, 128] (`K != V` is supported). Invalid dimensions are rejected before launching the kernel.
- The data types of `q`, `k`, and `v` must be the same.
- When `use_gate_in_kernel=true`, `A_log` must be passed in, and `dt_bias` is optional.
- When `safe_gate=true` and `use_gate_in_kernel=true`, `lower_bound` must be within the range [-5, 0).
- Rank-4 variable-length input requires `B=1`.
- `layout` only describes the input layout. `attn_out` is fixed to sequence-major, and reverse intermediate quantities are fixed to head-major.
- Deterministic computation is supported by default.

## Calling Instructions

```python
import math

import torch
import torch_npu

from cann_ops_transformer.ops import chunk_kda_fwd

torch_npu.npu.set_device(0)

B, S, H, HV, K, V = 1, 64, 2, 2, 128, 128
q = torch.randn(B, S, H, K, device="npu", dtype=torch.bfloat16)
k = torch.randn(B, S, H, K, device="npu", dtype=torch.bfloat16)
v = torch.randn(B, S, HV, V, device="npu", dtype=torch.bfloat16)
g = torch.randn(B, S, HV, K, device="npu", dtype=torch.float32)
beta = torch.rand(B, S, HV, device="npu", dtype=torch.float32)
a_log = torch.zeros(HV, device="npu", dtype=torch.float32)

outputs = chunk_kda_fwd(
    q,
    k,
    v,
    g,
    beta,
    1.0 / math.sqrt(K),
    output_final_state=True,
    safe_gate=True,
    lower_bound=-5.0,
    use_gate_in_kernel=True,
    A_log=a_log,
    chunk_size=64,
    layout="BSND",
)

attn_out, final_state, _, aqk, akk, *_ = outputs
```
