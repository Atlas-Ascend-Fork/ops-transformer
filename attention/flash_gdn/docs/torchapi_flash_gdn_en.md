# flash_gdn

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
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

## Function Description

- FlashGDN computes the forward pass of a Gated Delta Network (GDN). Each value head applies a scalar decay to its entire state before the delta update. The API supports training, inference, variable-length sequences, grouped-query attention (GQA), and fused activations.
  - First call `cann_ops_transformer.flash_gdn_metadata()` to generate scheduling data based on storage dimensions, valid sequence lengths, and whether a backward schedule is required. Then pass the result to `cann_ops_transformer.flash_gdn()`.
  - `flash_gdn` returns the forward output, optional final state, and optional chunk entry states. To use PyTorch autograd during training, install and register compatible `flash_gdn_grad` and `flash_gdn_grad_metadata` operators.
- For one sequence and one value head, let $q_t$, $k_t$, and $v_t$ denote query, key, and value. With `use_qk_l2norm_in_kernel` enabled, $\bar q_t$ and $\bar k_t$ are Q/K after L2 normalization along the last dimension. Otherwise, they are the original Q/K. Let $x_t=g_t+dt\_bias$, using zero bias when omitted. The per-step log gate is:

  $$
  \ell_t=\begin{cases}
   g_t, & \text{gate fusion disabled} \\
   -\exp(A_{log})\operatorname{softplus}(x_t), & \text{gate fusion enabled}
  \end{cases}
  $$

  Here, $\sigma$ is the sigmoid function and $\beta_t$ is the value of `beta` at the current position. Without sigmoid fusion, the update coefficient is $b_t=\beta_t$. With fusion, $b_t=\sigma(\beta_t)$. Enabling `allow_neg_eigval` as well gives $b_t=2\sigma(\beta_t)$. The state $H_t$ is stored in $[D_v,D_k]$ order:

  $$
  \widetilde H_t=H_{t-1}\exp(\ell_t),\qquad
  \Delta v_t=b_t(v_t-\widetilde H_t\bar k_t)
  $$

  $$
  H_t=\widetilde H_t+\Delta v_t\bar k_t^T,\qquad
  o_t=scale\cdot H_t\bar q_t
  $$

  The `initial_state` tensor supplies $H_0$, which defaults to zero. The scalar $\exp(\ell_t)$ applies the same decay to every element of the current value head's state matrix. GQA maps each group of `Nv/Nqk` consecutive value heads to one Q/K head. The operator processes 64-token chunks. Q/K/V inputs use bfloat16, and state updates use float32.

## Prototype

Use `import cann_ops_transformer` to load the module. Before calling `cann_ops_transformer.flash_gdn`, generate a schedule and pass it unchanged as `metadata`. The parameter name `A_log` is case-sensitive.

Call `flash_gdn_metadata` first. Pass all arguments from `batch_size` onward by keyword. The required arguments `batch_size`, `nheads_qk`, `nheads_v`, and `seqlens` have no defaults. The variables with matching names below represent caller-supplied values.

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

The arguments `q`, `k`, `v`, `g`, `beta`, and `metadata` are required. Pass all arguments from `scale` onward by keyword.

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

## Parameters

`B` is the number of sequences, `S` is the fixed storage length, and `T` is the total packed storage length. `Nqk` and `Nv` are the Q/K and V head counts, respectively. `Dk` and `Dv` denote the corresponding head dimensions. The operator currently supports only `Dk=Dv=128`. All tensors use ND format.

### flash_gdn_metadata

Match the schedule parameters to the subsequent `flash_gdn` call. Supply `batch_size`, `nheads_qk`, `nheads_v`, and `seqlens` explicitly. The API does not infer them from length tensors. Integer arguments must be positive and fit in int32.

| Name | Parameter type | Required/Optional | Description | Data type | Shape |
| --- | --- | --- | --- | --- | --- |
| cu_seqlens | Tensor | Optional | Cumulative sequence lengths. Defaults to `None`. TND requires strictly increasing offsets from 0 to `T`. For BNSD and BSND, pass `None`. | int32 | `(B+1,)` |
| seqused | Tensor | Optional | Valid lengths. For BNSD and BSND, the default `None` uses the full storage length `S` (`seqlens`). Each supplied length must satisfy `0 < seqused[i] <= S`. For TND, pass `None`. Do not combine with `cu_seqlens`. | int32 | `(B,)` |
| batch_size | int | Required | Number of sequences `B`, with no default. Use the Q/K/V batch size for fixed-length layouts. For TND, `cu_seqlens` contains the initial offset 0 and one end offset per sequence. Therefore, `B` is the number of elements in `cu_seqlens` minus 1. | - | - |
| nheads_qk | int | Required | Number of Q/K heads `Nqk`. No default. Must satisfy `1 <= Nqk <= Nv`. | - | - |
| nheads_v | int | Required | Number of value heads `Nv`. No default. Must satisfy `Nv <= 96` and `Nv % Nqk == 0`. | - | - |
| seqlens | int | Required | Storage length. No default. Use `S` for BNSD or BSND and the total token count `T` for TND. Do not substitute the longest valid sequence length. | - | - |
| headdim_qk | int | Optional | Q/K head dimension `Dk`. The default and only supported value is 128. | - | - |
| headdim_v | int | Optional | Value head dimension `Dv`. The default and only supported value is 128. | - | - |
| enable_grad | bool | Optional | Whether to request a backward schedule. Defaults to `False`. The API generates both forward and backward schedules only when you set this option to `True` outside `torch.inference_mode()`. This option does not change PyTorch gradient or inference mode. | - | - |
| layout | str | Optional | Logical Q/K/V layout. Defaults to `"TND"`. Supports `"BNSD"`, `"BSND"`, and `"TND"`. Use the same layout for both calls. | - | - |

### flash_gdn

| Name | Parameter type | Required/Optional | Description | Data type | Shape |
| --- | --- | --- | --- | --- | --- |
| q | Tensor | Required | Query tensor $q_t$. | bfloat16 | See the input layout table. |
| k | Tensor | Required | Key tensor $k_t$ with the same shape as `q`. | bfloat16 | Same as `q`. |
| v | Tensor | Required | Value tensor $v_t$. | bfloat16 | See the input layout table. |
| g | Tensor | Required | Pre-activation gate input $g_t$ when `use_gate_in_kernel=True` (bfloat16 or float32), or the per-step log gate $\ell_t$ when `use_gate_in_kernel=False` (float32 only). Supply one scalar per token and value head. | bfloat16, float32 | See the input layout table. |
| beta | Tensor | Required | Pre-activation input $\beta_t$ when `use_beta_sigmoid_in_kernel=True` (bfloat16 or float32), or the update coefficient $b_t$ when `use_beta_sigmoid_in_kernel=False` (float32 only). | bfloat16, float32 | See the input layout table. |
| metadata | Tensor | Required | Schedule generated by `flash_gdn_metadata` for this call. It must not be `None`. | int32 | One-dimensional. The API determines its length. |
| initial_state | Tensor | Optional | Initial state $H_0$. The default `None` initializes the state to zero. | float32, bfloat16 | `(B,Nv,Dv,Dk)` |
| A_log | Tensor | Optional | Gate parameter per value head. Defaults to `None`. Required when `use_gate_in_kernel=True`. When `use_gate_in_kernel=False`, it must be `None`. | float32 | `(Nv,)` |
| dt_bias | Tensor | Optional | Gate bias per value head. Defaults to `None`, which means zero bias when `use_gate_in_kernel=True`. When `use_gate_in_kernel=False`, it must be `None`. | float32 | `(Nv,)` |
| cu_seqlens | Tensor | Optional | Cumulative sequence lengths. Defaults to `None`. TND requires the same offsets used to generate `metadata`. For BNSD and BSND, pass `None`. | int32 | `(B+1,)` |
| cu_seqlens_cpu | List[int] | Optional | Reserved. Only the default `None` is supported. | - | - |
| seqused | Tensor | Optional | Valid sequence lengths. Defaults to `None`. For BNSD and BSND, match the lengths used to generate `metadata`. Omitting this argument uses the full storage length `S`. For TND, pass `None`. | int32 | `(B,)` |
| scale | float | Optional | Output scale. Defaults to `0.08838834764831845`, which equals `128**(-0.5)`. Accepts finite numbers or `None`. Passing `None` selects the default, while `0.0` scales the output by zero. | - | - |
| output_final_state | bool | Optional | Whether to return the final state. Defaults to `False`. | - | - |
| return_intermediate_states | bool | Optional | Whether to return chunk entry states when no backward pass is needed. Defaults to `False`. When a backward pass is needed, `disable_recompute` controls this output. | - | - |
| use_qk_l2norm_in_kernel | bool | Optional | Whether to apply L2 normalization to Q/K along the last dimension in the operator. Defaults to `False`. | - | - |
| use_gate_in_kernel | bool | Optional | Whether to apply gate activation to `g` in the operator. Defaults to `False`. Setting it to `True` requires `A_log`. | - | - |
| use_beta_sigmoid_in_kernel | bool | Optional | Whether to apply sigmoid to `beta` in the operator. Defaults to `False`. | - | - |
| allow_neg_eigval | bool | Optional | Whether to multiply the fused sigmoid result by 2. Defaults to `False`. Setting it to `True` requires `use_beta_sigmoid_in_kernel=True`. | - | - |
| disable_recompute | bool | Optional | Defaults to `True`. This option controls `chunk_states` only when a backward pass is needed. The API returns chunk entry states for `True` and `None` for `False`. Autograd uses recomputation internally for either setting. | - | - |
| layout | str | Optional | Logical Q/K/V layout. Defaults to `"TND"`. Supports `"BNSD"`, `"BSND"`, and `"TND"`. Match the layout used to generate `metadata`. | - | - |

The table below shows the input layouts. In both fixed-length layouts, the sequence dimension precedes the head dimension for `g` and `beta`.

| layout | q, k | v | g | beta |
| --- | --- | --- | --- | --- |
| BNSD | `(B,Nqk,S,Dk)` | `(B,Nv,S,Dv)` | `(B,S,Nv)` | `(B,S,Nv)` |
| BSND | `(B,S,Nqk,Dk)` | `(B,S,Nv,Dv)` | `(B,S,Nv)` | `(B,S,Nv)` |
| TND | `(T,Nqk,Dk)` | `(T,Nv,Dv)` | `(T,Nv)` | `(T,Nv)` |

## Return Values

### flash_gdn_metadata

| Name | Parameter type | Required/Optional | Description | Data type | Shape |
| --- | --- | --- | --- | --- | --- |
| metadata | Tensor | Required | Contiguous one-dimensional schedule tensor. By default, it contains only the forward schedule. Outside inference mode, `enable_grad=True` adds the backward schedule. Pass the returned tensor unchanged to `flash_gdn`. | int32 | One-dimensional. Its length depends on the input specifications and scheduling mode. |

### flash_gdn

Returns `(out, final_state, chunk_states)`. The tuple always has 3 entries. Optional outputs are `None` unless requested.

| Name | Parameter type | Required/Optional | Description | Data type | Shape |
| --- | --- | --- | --- | --- | --- |
| out | Tensor | Required | Forward output $o_t$. BNSD input also produces BSND output. | bfloat16 | Fixed-length: `(B,S,Nv,Dv)`. TND: `(T,Nv,Dv)`. |
| final_state | Tensor | Optional | Final state when `output_final_state=True`. It uses the initial state data type or float32 if you omit the initial state. | float32, bfloat16 | `(B,Nv,Dv,Dk)` |
| chunk_states | Tensor | Optional | State before processing the first token of each chunk. If no backward pass is needed, the API returns it when `return_intermediate_states=True`. Otherwise, the API returns it when `disable_recompute=True`. This output is not differentiable. | bfloat16 | Fixed-length: `(B,C,Nv,Dv,Dk)`. TND: `(Ctotal,Nv,Dv,Dk)`. |

`C=ceil(S/64)` and `Ctotal=ceil(T/64)+B`. TND reserves space for chunk alignment. For sequence `b`, valid states start at `floor(cu_seqlens[b]/64)+b` and occupy `ceil(length_b/64)` slots. Here, `length_b` is the valid sequence length. Use only these slots.

## Constraints

- The API supports eager execution for training and inference.
- `B` and the applicable length `S` or `T` must be positive. Head counts must satisfy `1 <= Nqk <= Nv <= 96` and `Nv % Nqk == 0`. The Q/K and V head dimensions must both be 128. Integer dimensions, the sum of valid lengths, and the forward schedule capacity must each fit in int32.
- Non-contiguous tensors: Both `flash_gdn_metadata` and `flash_gdn` reject non-contiguous input tensors during validation.
- Empty tensors: Both APIs reject tensors with a dimension of size 0 or an element count of 0. Pass `None` for omitted optional tensors.
- Set the current device first. Prepare inputs and `metadata` on the same NPU. Meta tensors support only output shape inference.
- The length parameters are mutually exclusive. TND requires `cu_seqlens` with strictly increasing offsets from 0 to `T`, and `seqused` must be `None`. For BNSD and BSND, `cu_seqlens` must be `None`. The default `seqused=None` uses the full storage length `S`. Each supplied length must satisfy `0 < seqused[i] <= S`.
- The `metadata` tensor must match the layout, storage length, head counts, valid lengths, scheduling mode, device, and available core count. Regenerate it when any of these conditions or the operator version changes. Set `seqlens` to `S` for fixed-length layouts or `T` for TND.
- At forward time, a backward pass is needed only when gradient recording is enabled outside `torch.inference_mode()` and at least one input requires gradients. The relevant inputs are `q`, `k`, `v`, `g`, `beta`, `initial_state`, `A_log`, and `dt_bias`. In this case, `disable_recompute` controls `chunk_states`. Otherwise, including under `torch.no_grad()`, `return_intermediate_states` controls this output.
- For forward caches other than `chunk_states`, the operator checks `torch.is_inference_mode_enabled()` to determine whether inference mode is active. For inference, use `torch.inference_mode()` with `enable_grad=False`. Using `torch.no_grad()` disables gradient recording without enabling inference mode.
- Use `flash_gdn` for autograd. Outside inference mode, call `flash_gdn_metadata` with `enable_grad=True` to generate the forward and backward schedules. When a backward pass is needed, `flash_gdn` saves the necessary forward tensors and invokes the companion `flash_gdn_grad` operator during backpropagation. The backward pass uses recomputation whether `disable_recompute` is `True` or `False`. Only `out` and `final_state` are differentiable. Second-order gradients are unsupported.
- With gate fusion disabled (`use_gate_in_kernel=False`), `g` must supply the per-step log gate in `float32`. Both `A_log` and `dt_bias` must be `None`. Gate fusion requires `A_log`.
- With beta sigmoid fusion disabled (`use_beta_sigmoid_in_kernel=False`), `beta` must supply the update coefficient in `float32`. `allow_neg_eigval` must be `False`.
- Output storage may include padding for chunk alignment. Output tensors may be non-contiguous. Call `.contiguous()` explicitly if the next API requires contiguous inputs. Use only results for valid tokens and chunks. Values in unused storage regions are unspecified.

## Determinism and Batch Consistency

- Deterministic computation is supported by default.
- Batch consistency is not supported by default. Changing the batch size or sequence grouping can change scheduling. Bitwise equality for the same sequence across batch compositions is not guaranteed.

## Examples

Run each sample independently. The first two require only the forward operator. The training sample also requires compatible backward operators.

### Dense Inference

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
    # Omit seqused to use the full storage length for every sequence.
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

### Packed TND Inference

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
    # The sequences contain 65 and 33 tokens. Pass the total length 98 and reuse the offsets.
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

### Autograd Training

Run this sample with gradient recording enabled. First, verify that the registered `flash_gdn_grad` and `flash_gdn_grad_metadata` operators are compatible with the forward operator.

```python
import torch
import torch_npu
import cann_ops_transformer

torch.npu.set_device(0)
batch, length, n_qk, n_v, dim = 1, 64, 1, 1, 128

# Keep inference mode off so PyTorch records the forward pass.
q = torch.randn(batch, length, n_qk, dim, device="npu", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn_like(q, requires_grad=True)
v = torch.randn(batch, length, n_v, dim, device="npu", dtype=torch.bfloat16, requires_grad=True)
g = torch.randn(batch, length, n_v, device="npu", dtype=torch.bfloat16)
beta = torch.randn_like(g)
A_log = torch.zeros(n_v, device="npu", dtype=torch.float32)

# Generate both schedules. This sample does not request chunk entry states.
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
