# MegaMhc

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| --- | --- |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function Description

- Operator function:
  By default, MegaMhc runs MhcPost, MhcPre, and RmsNorm in sequence to update the residuals and mixing coefficients and produce the input to the next sublayer. It returns the result at its original precision by default (`output_mode=0`). With `output_mode=1`, it returns the MXFP8 quantized result and its scales. With `output_mode=2`, it returns both the original-precision result and the MXFP8 quantized result and scales simultaneously.

  Input normalization (`rms_norm_0`) and intermediate normalization (`rms_norm_mid`) are disabled by default. `rms_norm_0_weight` and `rms_norm_mid_weight` are unset (`nullptr` in aclnn, `None` in PyTorch). Supplying either weight enables the corresponding stage. `num_sinkhorn_iters` defaults to `0` (skipping Sinkhorn iterations); setting it to `20` runs 20 Sinkhorn normalization iterations on the Res branch.

- Computation formula:

  $B$ is the batch size, $S$ is the sequence length, $T=B\times S$ is the number of tokens after flattening, $N$ is the number of residual heads, and $D$ is the hidden dimension of each head. The BS layout is calculated using the following formulas. The T layout is equivalent to folding $B$ and $S$ into $T$. $\operatorname{FP32}$ indicates conversion to float32, and $\operatorname{Cast}_{dtype(x)}$ indicates conversion to the data type of input x. The `Cast` operations below use `CAST_RINT`. Subsequent computations use the rounded values.

  The last dimension in the coefficient subscript `[b,s,n,0]` corresponds to a single mixing coefficient. None in the formula indicates that the corresponding optional tensor is not passed in.

  1. **`rms_norm_0` (optional)**

     When `rms_norm_0_weight` is supplied, apply RMS normalization along the last dimension of `x` for each token. If the weight is omitted, skip this stage and set $x\_1=x$.

     $$
     \begin{aligned}
     x\_fp32_{b,s,d} &= \operatorname{FP32}(x_{b,s,d}), \\
     inv\_rms\_0_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{D}\sum_{i=0}^{D-1}x\_fp32_{b,s,i}^{2}+rms\_norm\_eps\right), \\
     x\_1_{b,s,d} &= \operatorname{Cast}_{dtype(x)}\left(x\_fp32_{b,s,d}\cdot inv\_rms\_0_{b,s}\cdot \operatorname{FP32}(rms\_norm\_0\_weight_d)\right).
     \end{aligned}
     $$

  2. **MhcPost**

     Combine `x_1` with the mapped residuals to produce `x_fused`.

     $$
     \begin{aligned}
     term1_{b,s,n,d} &= \operatorname{FP32}(post\_mix_{b,s,n,0})\cdot \operatorname{FP32}(x\_1_{b,s,d}), \\
     term2_{b,s,n,d} &= \sum_{j=0}^{N-1}\operatorname{FP32}(comb\_res\_mix_{b,s,j,n})\cdot \operatorname{FP32}(residual_{b,s,j,d}), \\
     x\_fused_{b,s,n,d} &= \operatorname{Cast}_{dtype(x)}\left(term1_{b,s,n,d}+term2_{b,s,n,d}\right).
     \end{aligned}
     $$

     $j$ is the reduction head, and $n$ is the output head. This version requires `comb_res_mix` to be non-empty.

  3. **`rms_norm_mid` (optional)**

     When `rms_norm_mid_weight` is supplied, flatten the head and hidden dimensions of each token's fused residual in head order and normalize the full row of length $ND$. If the weight is omitted, skip this stage and set $x\_2=x\_fused$.

     $$
     \begin{aligned}
     x\_flat &= \operatorname{reshape}(\operatorname{FP32}(x\_fused),[B,S,N\cdot D]), \\
     inv\_rms\_mid_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{ND}\sum_{k=0}^{ND-1}x\_flat_{b,s,k}^{2}+rms\_norm\_eps\right), \\
     v_{b,s,k} &= x\_flat_{b,s,k}\cdot inv\_rms\_mid_{b,s}\cdot \operatorname{FP32}(rms\_norm\_mid\_weight_k), \\
     x\_2 &= \operatorname{Cast}_{dtype(x)}\left(\operatorname{reshape}(v,[B,S,N,D])\right).
     \end{aligned}
     $$

     Return `x_2` as `new_residual` and use it as the input to MhcPre.

     $$
     new\_residual=x\_2.
     $$

  4. **MhcPre**

     Flatten each token's residuals into a vector of length $N\cdot D$ to compute the projection and mixing coefficients.

     $$
     \begin{aligned}
     x\_2\_rs &= \operatorname{reshape}(\operatorname{FP32}(x\_2),[B,S,N\cdot D]), \\
     inv\_rms\_pre_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{N D}\sum_{k=0}^{ND-1}x\_2\_rs_{b,s,k}^{2}+hc\_norm\_eps\right), \\
     proj\_w &= fn^{T}, \\
     x\_hat &= (x\_2\_rs\cdot proj\_w)\cdot inv\_rms\_pre.
     \end{aligned}
     $$

     The matrix multiplication $x\_2\_rs\cdot proj\_w$ uses FLOAT32 for `op_impl_mode=0`, HF32/2BF16 for `op_impl_mode=1`, and 3BF16 for `op_impl_mode=2` (supporting online 2D FLOAT32 `fn`, as well as offline 3D BFLOAT16 pre-packed `fn` when `x` is BFLOAT16 and RMS weights are FLOAT32). Multiply the result by $inv\_rms\_pre$. This scaling leaves `x_2` intact for the weighted sum. Split the scaled projection and bias into sections of length `[N,N,N*N]`.

     $$
     (x\_pre,x\_post,x\_comb)=\operatorname{split}(x\_hat,[N,N,N^2]),
     $$

     $$
     (bias\_pre,bias\_post,bias\_res)=\operatorname{split}(mix\_bases,[N,N,N^2]).
     $$

     Compute the Pre, Post, and Res mixing coefficients. When `num_sinkhorn_iters=0`, the Res branch returns `comb_logits` directly; when `num_sinkhorn_iters=20`, it performs 20 Sinkhorn iterations (max-shifted exponential followed by alternating row and column normalization with `sinkhorn_eps`) and returns the normalized coefficients.

     $$
     \begin{aligned}
     pre\_mix_{b,s,n,0} &= \operatorname{sigmoid}(mix\_scales_0\cdot x\_pre_{b,s,n}+bias\_pre_n)+hc\_pre\_eps, \\
     new\_post\_mix_{b,s,n,0} &= hc\_post\_scale\cdot\operatorname{sigmoid}(mix\_scales_1\cdot x\_post_{b,s,n}+bias\_post_n), \\
     x\_comb &= \operatorname{reshape}(x\_comb,[B,S,N,N]), \\
     bias\_res &= \operatorname{reshape}(bias\_res,[N,N]), \\
     comb\_logits_{b,s,i,j} &= mix\_scales_2\cdot x\_comb_{b,s,i,j}+bias\_res_{i,j}, \\
     new\_comb\_res\_mix &= \begin{cases}comb\_logits, & num\_sinkhorn\_iters=0,\\ \operatorname{Sinkhorn}_{20}(comb\_logits, sinkhorn\_eps), & num\_sinkhorn\_iters=20.\end{cases}
     \end{aligned}
     $$

     By default, use the computed `pre_mix` to weight and sum the residuals across heads. If `shifted_prev_mix` is supplied, use it directly as the weights without applying sigmoid or adding `hc_pre_eps`, and return the computed `pre_mix` in `new_prev_mix`. The choice of weights does not affect `new_post_mix` or `new_comb_res_mix`.

     $$
     \begin{aligned}
     w &= \begin{cases}pre\_mix, & shifted\_prev\_mix=\mathrm{None},\\shifted\_prev\_mix, & shifted\_prev\_mix\neq\mathrm{None},\end{cases} \\
     h\_in_{b,s,d} &= \operatorname{Cast}_{dtype(x)}\left(\sum_{n=0}^{N-1}w_{b,s,n,0}\cdot\operatorname{FP32}(x\_2_{b,s,n,d})\right).
     \end{aligned}
     $$

  5. **RmsNorm**

     Apply RMS normalization to the weighted sum `h_in` using `rms_norm_1_weight`, then cast the result to the data type of `x`.

     $$
     \begin{aligned}
     h\_in\_rms_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{D}\sum_{i=0}^{D-1}\operatorname{FP32}(h\_in_{b,s,i})^{2}+rms\_norm\_eps\right), \\
     h\_in\_f32_{b,s,d} &= \operatorname{FP32}(h\_in_{b,s,d})\cdot h\_in\_rms_{b,s}\cdot \operatorname{FP32}(rms\_norm\_1\_weight_d)\cdot rms\_norm\_scale, \\
     y\_rms &= \operatorname{Cast}_{dtype(x)}(h\_in\_f32).
     \end{aligned}
     $$

     With `output_mode=0` (default) or `output_mode=2`, return the result at its original precision.

     $$
     y=y\_rms.
     $$

  6. **MXFP8 quantization (optional)**

     When `output_mode=1` or `output_mode=2`, apply dynamic MX quantization to $y\_rms$ along D and return the quantized values `y_quant` and scales `y_scale` (`output_mode=2` also returns `y`). The quantization algorithm is OCP, the destination type is FLOAT8_E4M3FN, and the rounding mode is `rint`.

     For each token, divide $y\_rms$ along the last axis into groups of $k=32$ consecutive elements. Each input group $\{V_i\}_{i=1}^{k}$ is quantized to $\{mxscale,\{P_i\}_{i=1}^{k}\}$. For nonzero finite groups away from the scale encoding limits, compute the shared exponent and quantization scale as follows:

     $$
     shared\_exp=\left\lfloor\log_2\left(\max_{1\leq i\leq k}|V_i|\right)\right\rfloor-emax,
     $$

     $$
     mxscale=2^{shared\_exp}.
     $$

     $emax$ is the exponent of the largest normal value in the destination type; FLOAT8_E4M3FN uses $emax=8$. Divide each group element by the shared $mxscale$, then convert to the destination type using `rint` rounding and saturation:

     $$
     P_i=\operatorname{cast\_to\_dst\_type}\left(\frac{V_i}{mxscale},\mathrm{rint}\right),\qquad i=1,\ldots,k.
     $$

     The values $P_i$ form `y_quant` in their original order. Each group stores its $mxscale$ in `y_scale` using FLOAT8_E8M0 encoding. The following rules apply to special values and partial groups.

     - If all values are zero, or if a finite group with a nonzero maximum absolute value has $shared\_exp\leq -127$, the `y_scale` code is `0x00` and all `y_quant` values in the group are zero.
     - If a group contains NaN, +Inf, or -Inf, its `y_scale` code is `0xff`. In the default floating-point conversion mode, all `y_quant` values in that group are zero.
     - Pad a final group of fewer than 32 elements with zeros and retain only the D valid quantized elements. Store adjacent scales in pairs and fill an unused scale slot with `0x00`.

## Parameter Description

| Parameter | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| x | Input | Attention/MLP output, corresponding to x in the formula. The shape is [B,S,D] or [T,D]. | FLOAT16, BFLOAT16 | ND |
| residual | Input | Multi-head residual input, corresponding to residual in the formula. The shape is [B,S,N,D] or [T,N,D]. | Same as x | ND |
| post_mix | Input | Input coefficient of the output fusion stage of the MhcPost operator, corresponding to post_mix in the formula. The shape is [B,S,N,1] or [T,N,1]. | FLOAT32 | ND |
| fn | Input | Weight of the projection stage of the MhcPre operator, corresponding to fn in the formula. The component order is Pre, Post, and Res. Standard online input has shape [Q,K] (FLOAT32), where Q=N*(N+2) and K=N*D. When `x` is BFLOAT16, RMS weights are FLOAT32, and `op_impl_mode` is 1 or 2, offline 3D pre-packed BFLOAT16 input of shape [2,Q,K] or [3,Q,K] is also supported. | FLOAT32, BFLOAT16 (offline pre-packed only) | ND |
| mix_scales | Input | Three-path scaling coefficients of the coefficient generation stage of the MhcPre operator, corresponding to mix_scales_0, mix_scales_1, and mix_scales_2 in the formula in sequence. The shape is [3]. | FLOAT32 | ND |
| mix_bases | Input | Three-path biases of the coefficient generation stage of the MhcPre operator, corresponding to mix_bases in the formula, split into bias_pre, bias_post, and bias_res according to [N,N,N²]. The shape is [Q]. | FLOAT32 | ND |
| rms_norm_1_weight | Input | Per-channel RmsNorm weight of shape [D]. | Same as x or FLOAT32 | ND |
| comb_res_mix | Optional input | Residual mapping matrix for MhcPost with shape [B,S,N,N] or [T,N,N]. The API default is null. This version requires the matrix to be supplied. | FLOAT32 | ND |
| shifted_prev_mix | Optional input | External mixing coefficients with the same shape as `post_mix`. If omitted (the default), the weighted sum uses the computed `pre_mix`. Otherwise, it uses the supplied coefficients directly. | FLOAT32 | ND |
| rms_norm_0_weight | Optional input | Unset by default. Supplying a weight enables `rms_norm_0`. The shape is [D]. | Same as rms_norm_1_weight | ND |
| rms_norm_mid_weight | Optional input | Unset by default. Supplying a weight enables `rms_norm_mid`. The shape is [K]. | Same as rms_norm_1_weight | ND |
| new_residual | Output | Defaults to the fused MhcPost result. When `rms_norm_mid` is enabled, returns the normalized residual. Both correspond to `x_2`. The shape is [B,S,N,D] or [T,N,D]. | Same as x | ND |
| new_post_mix | Output | New coefficient of the coefficient generation stage of the Post branch of the MhcPre operator, corresponding to new_post_mix in the formula. The shape is [B,S,N,1] or [T,N,1]. | FLOAT32 | ND |
| new_comb_res_mix | Output | Res branch output of MhcPre. Returns `comb_logits` when `num_sinkhorn_iters=0` or 20-iteration Sinkhorn normalized coefficients when `num_sinkhorn_iters=20`, with shape [B,S,N,N] or [T,N,N]. | FLOAT32 | ND |
| new_prev_mix | Optional output | Required only when `shifted_prev_mix` is supplied. Returns the computed `pre_mix` with the same shape as `post_mix`. Otherwise, this output is absent. | FLOAT32 | ND |
| y | Optional output | Original-precision result of the weighted merging stage of MhcPre followed by the rms_norm_1 stage of RmsNorm, corresponding to y in the formula. The shape is [B,S,D] or [T,D]. Required when `output_mode` is 0 or 2, and absent when `output_mode=1`. | Same as x | ND |
| y_quant | Optional output | MXFP8 E4M3FN quantized result formed by each group's P_i in the original order, with the same shape as x. Required when `output_mode` is 1 or 2, and absent when `output_mode=0`. | FLOAT8_E4M3FN | ND |
| y_scale | Optional output | E8M0 encodings of the per-group mxscale, with shape [B,S,ceil(D/64),2] or [T,ceil(D/64),2]. Required when `output_mode` is 1 or 2, and absent when `output_mode=0`. | FLOAT8_E8M0 | ND |
| rms_norm_eps | Optional attribute | Epsilon for all RMS normalization stages. It defaults to 1e-6 and must be finite and positive after conversion to FLOAT32. | FLOAT | - |
| hc_norm_eps | Optional attribute | Default value: 1e-6. Used to calculate the RMS of the complete N*D row of `x_2` and scale the projection result, corresponding to hc_norm_eps in the formula. After conversion to FLOAT32, the value must be finite and greater than 0. | FLOAT | - |
| hc_pre_eps | Optional attribute | Default value: 1e-6. It is the additional output term of the Sigmoid stage of the Pre branch of the MhcPre operator, corresponding to hc_pre_eps in the formula. After conversion to FLOAT32, the value must be finite and greater than 0. | FLOAT | - |
| op_impl_mode | Optional attribute | Default value: 0. Selects the computation mode of the MhcPre matrix multiplication stage: 0 indicates FLOAT32, 1 indicates HF32/2BF16, and 2 indicates 3BF16 (BFLOAT16 activations only). | INT | - |
| hc_mult | Optional attribute | Defaults to 4. The API checks `hc_mult` and the head dimension N of `residual` independently against the fixed value 4. Both must equal 4. | INT | - |
| hc_post_scale | Optional attribute | Output scale factor of the Sigmoid stage of the Post branch of the MhcPre operator, corresponding to hc_post_scale in the formula. Default value: 2.0. After conversion to FLOAT32, the value must be finite. | FLOAT | - |
| sinkhorn_eps | Optional attribute | Numerical stability epsilon for Sinkhorn normalization. Defaults to 1e-6 and must be finite and positive after conversion to FLOAT32. | FLOAT | - |
| num_sinkhorn_iters | Optional attribute | Number of Sinkhorn iterations. Defaults to 0. Supports 0 (skip Sinkhorn, return `comb_logits` directly) and 20 (perform 20 Sinkhorn normalization iterations). | INT | - |
| rms_norm_scale | Optional attribute | Reserved parameter. Default value: 1.0. Only 1.0 is supported in this version. | FLOAT | - |
| output_mode | Optional attribute | Specifies the output mode. Default value: 0. 0: outputs only the original-precision y. 1: outputs only the MXFP8 y_quant and y_scale. 2: outputs both original-precision y and MXFP8 y_quant and y_scale simultaneously. Other values are invalid. | INT | - |

## Constraints

### Input Tensors

- `x` must have rank 2 (`[T,D]`) or 3 (`[B,S,D]`). D must be the last dimension and a multiple of 16 in [16,16384]. The number of residual heads N is fixed at 4, Q=24, and K=4D.
- Each leading dimension of `x` (T or both B and S) must be a positive integer. The total token count (T or B × S) must not exceed `UINT32_MAX`. Zero-element tensors are unsupported. The aclnn API returns `ACLNN_ERR_PARAM_INVALID` if any leading dimension is zero (including `T=0`) or the token count exceeds this limit.
- In the table below, `...` represents the exact leading dimensions of `x`. All tensors use ND format. Private formats and broadcasting are unsupported. Non-contiguous inputs are automatically made contiguous via `AutoContiguous`. In PyTorch, all input tensors must be on the same NPU device as `x`.

| Input | Requirement | Shape | Data type |
| --- | --- | --- | --- |
| `x` | Required | `[...,D]` | FLOAT16 or BFLOAT16 |
| `residual` | Required | `[...,4,D]` | Same as `x` |
| `post_mix` | Required | `[...,4,1]` | FLOAT32 |
| `fn` | Required; offline pre-packed mode requires BFLOAT16 `x`, FLOAT32 RMS weights, and `op_impl_mode` in {1, 2} (offline 2BF16 requires compiled widths `D ∈ {2560, 3584, 5120, 6144, 7168}`) | `[24,4D]` (online), or `[2,24,4D]` / `[3,24,4D]` (offline pre-packed) | FLOAT32 (online) or BFLOAT16 (offline pre-packed) |
| `mix_scales` | Required | `[3]` | FLOAT32 |
| `mix_bases` | Required | `[24]` | FLOAT32 |
| `rms_norm_1_weight` | Required | `[D]` | Same as `x` or FLOAT32 |
| `comb_res_mix` | Required in this version even though the API default is null | `[...,4,4]` | FLOAT32 |
| `shifted_prev_mix` | Optional. Defaults to null. If supplied, replaces the computed `pre_mix` in the weighted sum | Same as `post_mix` | FLOAT32 |
| `rms_norm_0_weight` | Optional. Unset by default. Supply to enable `rms_norm_0` | `[D]` | Same as `rms_norm_1_weight` |
| `rms_norm_mid_weight` | Optional. Unset by default. Supply to enable `rms_norm_mid` | `[K]` | Same as `rms_norm_1_weight` |

### Attribute Values

| Attribute | Default | Supported values |
| --- | --- | --- |
| `rms_norm_eps`, `hc_norm_eps`, `hc_pre_eps` | `1e-6` | Must be finite and positive after conversion to FLOAT32 |
| `op_impl_mode` (`inner_precise` in PyTorch) | `0` | Supports `0` (FLOAT32), `1` (HF32/2BF16), and `2` (3BF16, requires BFLOAT16 `x`). Offline pre-packed 3D `fn` stores `plane0=BF16(fn)`, `plane1=BF16((fn-FP32(plane0))*2^8)`, and `plane2=BF16((fn-FP32(plane0)-FP32(plane1)*2^-8)*2^16)` |
| `hc_mult` | `4` | Only `4` is supported. The API checks this attribute and the head dimension of `residual` independently. Both must equal 4 |
| `hc_post_scale` | `2.0` | Must be finite after conversion to FLOAT32 |
| `num_sinkhorn_iters` | `0` | Supports `0` (skip Sinkhorn, return `comb_logits` directly) and `20` (perform 20 Sinkhorn normalization iterations) |
| `sinkhorn_eps` | `1e-6` | Must be finite and positive after conversion to FLOAT32 |
| `rms_norm_scale` | `1.0` | Only `1.0` is supported |
| `output_mode` | `0` | Supports `0` (original precision `y` only), `1` (MXFP8 `y_quant` and `y_scale` only), and `2` (both original precision `y` and MXFP8 `y_quant` and `y_scale`) |

### Output and Execution Constraints

- `new_residual`, `new_post_mix`, and `new_comb_res_mix` are always returned. Their shapes and data types match `residual`, `post_mix`, and `comb_res_mix`, respectively.
- `new_prev_mix` is returned only when `shifted_prev_mix` is supplied. It contains the computed `pre_mix` and has the same shape and data type as `post_mix`.
- With `output_mode=0`, the operator returns `y` only (same shape and data type as `x`). With `output_mode=1`, it returns `y_quant` (same shape as `x`, FLOAT8_E4M3FN) and `y_scale` (`[...,ceil(D/64),2]`, FLOAT8_E8M0) only. With `output_mode=2`, it returns `y`, `y_quant`, and `y_scale` simultaneously.
- The aclnn API supports non-contiguous output tensors. Supply all active output tensors and pass `nullptr` for each unused output.
- In PyTorch, pass `comb_res_mix` and all subsequent arguments by keyword. The API always returns `(new_residual, new_post_mix, new_comb_res_mix, new_prev_mix, y, y_quant, y_scale)` with `None` in each unused position. The data types of `y_quant` and `y_scale` are `torch.float8_e4m3fn` and `torch.float8_e8m0fnu`, respectively.
- Computation is deterministic by default. Batch consistency is not guaranteed by default and cannot be enabled via `aclrtSetSysParamOpt`.
- Only forward computation is supported. Backward gradients are unsupported.

## Invocation Description

This version supports single-operator mode. GEIR graph mode is unsupported.

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| aclnn API | [test_aclnn_mega_mhc](examples/arch35/test_aclnn_mega_mhc.cpp) | Invokes the MegaMhc operator through the [aclnnMegaMhc](docs/aclnnMegaMhc_en.md) API. |
| PyTorch API | - | Invokes the MegaMhc operator through the [cann_ops_transformer.mega_mhc](docs/torchapi_mega_mhc_en.md) API. |
