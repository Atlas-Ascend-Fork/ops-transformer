# FlashGDNGrad

[中文](README.md)

## Product Support

| Product | Supported |
| --- | --- |
| <term>Ascend 960DT products</term> | × |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

Use compatible versions of CANN (Compute Architecture for Neural Networks), CANNBot DSL, PyTorch and `torch_npu`.

## Function Description

FlashGDNGrad computes the backward gradients of Gated DeltaNet (GDN) from the forward inputs, caches and upstream gradients.

For one value head of one sequence, $t$ indexes valid tokens. The forward pass uses vectors $q_t$, $k_t$ and $v_t$, scalar log decay $g_t^{eff}$ and effective update weight $b_t$. The rows of state $H_t$ index values and the columns index keys.

Each step decays the previous state to $\widetilde H_t$, updates it with the weighted residual $e_t$ and produces the forward output $o_t$.

$$
\begin{aligned}
\widetilde H_t &= \exp(g_t^{eff}) H_{t-1}, & e_t &= b_t(v_t - \widetilde H_t k_t),\\
H_t &= \widetilde H_t + e_t k_t^T, & o_t &= \mathrm{scale}\cdot H_t q_t.
\end{aligned}
$$

Let $do_t$ and $dht$ denote the upstream gradients of the output and final state $H_{\rm last}$. Backward treats these gradients as constants when differentiating the following scalar $L$.

$$
L = \sum_t \langle do_t, o_t \rangle + \langle dht, H_{\rm last} \rangle
$$

The operator returns `(dq, dk, dv, dh0, dg, dbeta, dA, dBias)`. Gradients from value heads sharing the same Q/K head are summed.

The backward pass propagates state gradients in reverse order through chunks of 64 tokens. In both modes, the NPU selects the `persistent` or `staged` template using the load balance flag in `metadata`.

## Parameters

Argument names are case-sensitive. The first eight inputs are required. All remaining arguments are keyword-only. Optional tensors default to `None` and may be required in specific modes.

| Name | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `q` | Input | Forward query $q_t$. Pass normalized Q when normalization is enabled. | BFLOAT16 | ND |
| `k` | Input | Forward key $k_t$ with the same shape as `q`. Pass normalized K when normalization is enabled. | BFLOAT16 | ND |
| `v` | Input | Original forward value vector $v_t$. | BFLOAT16 | ND |
| `g` | Input | Pass raw gate values with gate fusion. Otherwise pass the float32 log decay $g_t^{eff}$ for each step. | BFLOAT16, FLOAT32 | ND |
| `beta` | Input | Pass raw logits with sigmoid fusion. Otherwise pass the float32 effective update weight $b_t$. | BFLOAT16, FLOAT32 | ND |
| `do` | Input | Upstream gradient $do_t$ of the forward output $o_t$. Pass zeros if the loss depends only on the final state. | BFLOAT16 | ND |
| `Akk` | Input | Blockwise lower triangular inverse from the forward pass. Required in both modes. | BFLOAT16 | ND |
| `metadata` | Input | Contiguous backward schedule returned by `flash_gdn_grad_metadata`. Its shape is always `(1760,)`. | INT32 | ND |
| `dht` | Optional input | Upstream gradient of the final state $H_{\rm last}$. Treated as zero if omitted. | BFLOAT16, FLOAT32 | ND |
| `Aqk` | Optional input | Causal QK matrix including scale, decay and the diagonal. | BFLOAT16 | ND |
| `initial_state` | Optional input | Initial state $H_0$. Treated as zero if omitted. Must match the dtype of `dht` when both are supplied. | BFLOAT16, FLOAT32 | ND |
| `chunk_states` | Optional input | State at the start of each chunk, before its update. | BFLOAT16 | ND |
| `w` | Optional input | Weighted keys after the WY transform. | BFLOAT16 | ND |
| `u` | Optional input | Weighted values after the WY transform. | BFLOAT16 | ND |
| `v_new` | Optional input | Values corrected by the incoming state. | BFLOAT16 | ND |
| `g_cumsum` | Optional input | Prefix sum of $g_t^{eff}$ within each chunk. | FLOAT32 | ND |
| `q_rstd` | Optional input | Inverse Q norm. Required with Q/K normalization and forbidden otherwise. | FLOAT32 | ND |
| `k_rstd` | Optional input | Inverse K norm. Required with Q/K normalization and forbidden otherwise. | FLOAT32 | ND |
| `beta_sigmoid` | Optional input | Forward weight $b_t$ including any doubling. Required with sigmoid fusion. | FLOAT32 | ND |
| `A_log` | Optional input | Per-head gate parameter. Required with gate fusion and forbidden otherwise. | FLOAT32 | ND |
| `dt_bias` | Optional input | Optional bias for fused gates. Treated as zero if omitted. Forbidden when gate fusion is disabled. | FLOAT32 | ND |
| `cu_seqlens` | Optional input | TND sequence offsets, default `None`. For multiple sequences, pass the same offsets to both calls. | INT32 | ND |
| `cu_seqlens_cpu` | Optional attribute | Reserved. The only supported value is the default `None`. | INT list | - |
| `seqused` | Optional input | Valid lengths for BNSD/BSND. The default `None` uses the stored length S for each sequence. If supplied when building the schedule, pass the same lengths to backward. | INT32 | ND |
| `scale` | Optional attribute | Use the forward scale. The default `None` gives $1/\sqrt{128}$. Explicit values must be finite. | FLOAT | - |
| `use_qk_l2norm_in_kernel` | Optional attribute | Set to `True` to backpropagate through Q/K L2 normalization. Default `False`. | BOOL | - |
| `use_gate_in_kernel` | Optional attribute | Set to `True` to differentiate the gate activation and its parameters. Default `False`. | BOOL | - |
| `use_beta_sigmoid_in_kernel` | Optional attribute | Set to `True` to differentiate the beta sigmoid. Default `False`. | BOOL | - |
| `allow_neg_eigval` | Optional attribute | Set to `True` to double the sigmoid result. Requires beta fusion. Default `False`. | BOOL | - |
| `disable_recompute` | Optional attribute | `False` (default) rebuilds caches during backward. `True` uses saved forward caches. | BOOL | - |
| `layout` | Optional attribute | Layout of `q`, `k` and `v`. Accepts `TND` (default), `BNSD` or `BSND`. | STRING | - |
| `dq` | Output | Query gradient with respect to the original Q before any normalization. | BFLOAT16 | ND |
| `dk` | Output | Key gradient with respect to the original K before any normalization. | BFLOAT16 | ND |
| `dv` | Output | Value gradient in the layout of `v`. | BFLOAT16 | ND |
| `dh0` | Optional output | Gradient of $H_0$. Returns `None` if `initial_state` is omitted. | FLOAT32 | ND |
| `dg` | Output | Gradient of raw `g` when fused, or of the effective log decay otherwise. Matches the dtype of `g`. | BFLOAT16, FLOAT32 | ND |
| `dbeta` | Output | Gradient of raw `beta` when fused, or of the effective update weight otherwise. Matches the dtype of `beta`. | BFLOAT16, FLOAT32 | ND |
| `dA` | Optional output | Gradient of `A_log`. Returns `None` when gate fusion is disabled. | FLOAT32 | ND |
| `dBias` | Optional output | Gradient of `dt_bias`. Returns `None` when gate fusion is disabled or the bias is omitted. | FLOAT32 | ND |

## Constraints

- `B` is the number of sequences, `T` is the total token count for TND, and `S` is the stored length per sequence for BNSD/BSND. Require `B >= 1`, `T >= 0` and `S >= 0`.
- The Q/K and V head dimensions are fixed at `Dk = Dv = 128`. The Q/K and V head counts `Nqk` and `Nv` must satisfy `1 <= Nqk <= Nv` and `Nv % Nqk == 0`.
- For TND, `do` uses TND and `g` and `beta` use TN. For BNSD/BSND, `do` uses BSND and `g` and `beta` use BSN. N denotes `Nv` in all three tensors.
- In the default recompute mode, omit `Aqk`, `chunk_states`, `w`, `u`, `v_new` and `g_cumsum` or set them to `None`. With `disable_recompute=True`, supply all six.
- Place all tensors on the same NPU. Length tensors and `metadata` must be contiguous. Regenerate backward `metadata` if the layout, dimensions, offsets or valid lengths change.

## Invocation

| Method | Example | Description |
| --- | --- | --- |
| PyTorch API | [Usage examples](tests/ut/test_torch_extension.py) | Call `flash_gdn_grad_metadata` to build the schedule, then pass it to `flash_gdn_grad`. See the [PyTorch implementation](torch_extension/flash_gdn_grad.py). |

## References

- [Build and install the PyTorch extension](../../torch_extension/README_en.md)
- [TTK accuracy and performance tests](tests/assets/README_en.md)
- [Host unit tests](tests/ut/test_flash_gdn_grad_ut.py) · [PyTorch and graph tests](tests/ut/test_torch_extension.py)
