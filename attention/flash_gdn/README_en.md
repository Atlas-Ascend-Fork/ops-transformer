# FlashGDN

## Supported Products

| Product | Supported |
| --- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function

- FlashGDN computes the forward pass of a Gated Delta Network (GDN). It maintains the attention state through scalar gated decay per value head and delta updates. It supports variable-length sequences, grouped-query attention (GQA), fused Q/K L2 normalization, fused gate activation, and fused beta sigmoid.
- For a single value head in one sequence, let $\bar q_t$ and $\bar k_t$ denote the query and key used at token $t$. The value vector is $v_t$, the per-step log gate is $\ell_t$, and the update coefficient is $b_t$. The state $H_t$ is stored in $[D_v,D_k]$ order:

  $$
  \widetilde H_t=H_{t-1}\exp(\ell_t)
  $$

  $$
  \Delta v_t=b_t(v_t-\widetilde H_t\bar k_t),\qquad
  H_t=\widetilde H_t+\Delta v_t\bar k_t^T
  $$

  $$
  o_t=scale\cdot H_t\bar q_t
  $$

  If you omit `initial_state`, $H_0$ is zero. The scalar $\exp(\ell_t)$ applies the same decay to every element of the current value head's state matrix. When enabled, L2 normalization applies to the last dimension of Q and K. In GQA, each group of `Nv/Nqk` consecutive value heads shares one Q/K head. Each value head maintains its own state.

- The operator processes chunks of 64 tokens. The host selects a staged or persistent schedule based on valid sequence lengths, head counts, and available cores. Q/K/V inputs use BFLOAT16, and state updates use FLOAT32. `flash_gdn` returns the output, optional final state, and optional chunk entry states.

## Parameters

The table lists the parameters of the public `flash_gdn` PyTorch API in the order defined in [torch_extension/flash_gdn.py](torch_extension/flash_gdn.py). The parameter name `A_log` is case-sensitive, as defined by the API. `B` is the number of sequences, `S` is the fixed storage length, and `T` is the total packed storage length. `Nqk` and `Nv` are the Q/K and V head counts, respectively. `Dk=Dv=128`. All tensors use ND format. The `layout` parameter specifies the logical layout.

| Parameter | Role | Description | Data type | Format |
| --- | --- | --- | --- | --- |
| q | Input | Query tensor. Without normalization, it corresponds to $\bar q_t$. With normalization enabled, pass the original Q. See the layout table below. | BFLOAT16 | ND |
| k | Input | Key tensor with the same shape as q. Without normalization, it corresponds to $\bar k_t$. With normalization enabled, pass the original K. | BFLOAT16 | ND |
| v | Input | Value tensor corresponding to $v_t$. | BFLOAT16 | ND |
| g | Input | With gate fusion enabled, pass the pre-activation input. Otherwise, pass the per-step log gate $\ell_t$. Supply one scalar per token and value head. | BFLOAT16, FLOAT32 | ND |
| beta | Input | With sigmoid fusion enabled, pass the pre-activation input. Otherwise, pass the update coefficient $b_t$. | BFLOAT16, FLOAT32 | ND |
| metadata | Input | Required one-dimensional schedule tensor from `flash_gdn_metadata`. | INT32 | ND |
| initial_state | Optional input | Initial state $H_0$ of shape `(B,Nv,128,128)`. The default `None` initializes the state to zero. | FLOAT32, BFLOAT16 | ND |
| A_log | Optional input | Gate parameter per value head of shape `(Nv,)`. Defaults to `None`. Required when `use_gate_in_kernel=True`. When `use_gate_in_kernel=False`, it must be `None`. Any non-`None` value fails validation. | FLOAT32 | ND |
| dt_bias | Optional input | Gate bias of shape `(Nv,)`. The default `None` means zero bias when `use_gate_in_kernel=True`. When `use_gate_in_kernel=False`, it must be `None`. Any non-`None` value fails validation. | FLOAT32 | ND |
| cu_seqlens | Optional input | Cumulative sequence lengths of shape `(B+1,)`. Defaults to `None`. Required for TND. For BNSD and BSND, it must be `None`. | INT32 | ND |
| cu_seqlens_cpu | Optional input | Reserved parameter. Only the default value `None` is supported. | INT list | - |
| seqused | Optional input | Valid length of each sequence, of shape `(B,)`. The default `None` uses the full storage length `S` for BNSD and BSND. For TND, it must be `None`. | INT32 | ND |
| scale | Optional attribute | Output scale. Defaults to `128**(-0.5)`. Accepts finite numbers or `None`. Passing `None` selects the default. Scaling does not affect state updates. | FLOAT | - |
| output_final_state | Optional attribute | Whether to return the final state. Accepts `True` or `False` and defaults to `False`. | BOOL | - |
| return_intermediate_states | Optional attribute | Whether to return chunk entry states when no backward pass is needed. Accepts `True` or `False` and defaults to `False`. When a backward pass is needed, `disable_recompute` controls this output. | BOOL | - |
| use_qk_l2norm_in_kernel | Optional attribute | Whether to fuse Q/K L2 normalization. Accepts `True` or `False` and defaults to `False`. | BOOL | - |
| use_gate_in_kernel | Optional attribute | Whether to fuse gate activation. Accepts `True` or `False` and defaults to `False`. | BOOL | - |
| use_beta_sigmoid_in_kernel | Optional attribute | Whether to fuse beta sigmoid. Accepts `True` or `False` and defaults to `False`. | BOOL | - |
| allow_neg_eigval | Optional attribute | Whether to multiply the fused sigmoid result by 2. Accepts `True` or `False` and defaults to `False`. Setting it to `True` requires fused beta sigmoid. | BOOL | - |
| disable_recompute | Optional attribute | Whether to return chunk entry states when gradients are required. Accepts `True` or `False` and defaults to `True`. Autograd always uses recomputation internally. | BOOL | - |
| layout | Optional attribute | Logical layout of Q/K/V. Accepts `BNSD`, `BSND`, or `TND` and defaults to `TND`. | STRING | - |
| out | Output | Forward result $o_t$ of shape `(B,S,Nv,128)` for both fixed-length layouts or `(T,Nv,128)` for TND. | BFLOAT16 | ND |
| final_state | Optional output | Final state of shape `(B,Nv,128,128)`. It uses the initial state data type or FLOAT32 if you omit the initial state. Returns `None` unless requested. | FLOAT32, BFLOAT16 | ND |
| chunk_states | Optional output | State at each chunk entry, of shape `(B,C,Nv,128,128)` for fixed-length layouts or `(Ctotal,Nv,128,128)` for TND. See [Return Values](docs/torchapi_flash_gdn_en.md#return-values) for the definitions of `C` and `Ctotal` and the return conditions. | BFLOAT16 | ND |

The table below maps input shapes to logical layouts. For fixed-length layouts, the sequence dimension precedes the head dimension for both `g` and `beta`.

| Layout | q, k | v | g | beta |
| --- | --- | --- | --- | --- |
| BNSD | `(B,Nqk,S,128)` | `(B,Nv,S,128)` | `(B,S,Nv)` | `(B,S,Nv)` |
| BSND | `(B,S,Nqk,128)` | `(B,S,Nv,128)` | `(B,S,Nv)` | `(B,S,Nv)` |
| TND | `(T,Nqk,128)` | `(T,Nv,128)` | `(T,Nv)` | `(T,Nv)` |

## Constraints

- `B` and the applicable length `S` or `T` must be positive. Head counts must satisfy `1 <= Nqk <= Nv <= 96` and `Nv % Nqk == 0`. The Q/K and V head dimensions must both be 128 (`Dk=Dv=128`). The sum of valid lengths must fit in INT32.
- Use contiguous, nonempty input tensors on the same NPU. Meta tensors support only output shape inference.
- The length parameters are mutually exclusive. TND requires `cu_seqlens`, and `seqused` must be `None`. The offsets in `cu_seqlens` must start at 0, increase strictly, and end at `T`.
- For BNSD and BSND, `cu_seqlens` must be `None`. Omitting `seqused` or passing `None` selects the full storage length `S` for every sequence. Each supplied length must satisfy `0 < seqused[i] <= S`.
- With gate fusion disabled (`use_gate_in_kernel=False`), `g` must be `float32` and supply the per-step log gate directly. Both `A_log` and `dt_bias` must be `None`.
- With beta sigmoid fusion disabled (`use_beta_sigmoid_in_kernel=False`), `beta` must be `float32` and supply the update coefficient directly. `allow_neg_eigval` must be `False`.
- Autograd requires compatible `flash_gdn_grad` and `flash_gdn_grad_metadata` operators. Outside `torch.inference_mode()`, set `enable_grad=True` to generate the forward and backward schedules. Only `out` and `final_state` are differentiable.
- Under `torch.inference_mode()` or `torch.no_grad()`, or when no input requires gradients, `return_intermediate_states` controls `chunk_states`. Calling `model.eval()` alone does not disable gradient recording.

## Invocation

| Method | Sample code | Description |
| --- | --- | --- |
| PyTorch API | [Dense inference](docs/torchapi_flash_gdn_en.md#dense-inference), [packed TND inference](docs/torchapi_flash_gdn_en.md#packed-tnd-inference), and [autograd training](docs/torchapi_flash_gdn_en.md#autograd-training) | Call [flash_gdn_metadata](docs/torchapi_flash_gdn_en.md#flash_gdn_metadata) first. Pass the original schedule tensor to [flash_gdn](docs/torchapi_flash_gdn_en.md). |

## References

- [Performance measurement guide](tests/perf/PERFORMANCE_en.md)
- [Test cases](tests/assets/impl/gdn_cases.py)
