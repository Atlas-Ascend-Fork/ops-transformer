# mega_mhc

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:43:43.287Z pushedAt=2026-11-25T07:56:02.205Z nl=2 -->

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

## Function

- Description: By default, MegaMhc runs MhcPost, MhcPre, and RmsNorm in sequence to update the residuals and mixing coefficients and produce the input to the next sublayer. It returns the result at its original precision by default (`output_mode=0`). With `output_mode=1`, it returns the MXFP8 quantized result and its scales. With `output_mode=2`, it returns both the original-precision result and the MXFP8 quantized result and scales simultaneously.

  Input normalization (`rms_norm_0`) and intermediate normalization (`rms_norm_mid`) are disabled by default. `rms_norm_0_weight` and `rms_norm_mid_weight` are `None` by default. Supplying either weight enables the corresponding stage. `num_sinkhorn_iters` defaults to `0` (skipping Sinkhorn iterations); setting it to `20` runs 20 Sinkhorn normalization iterations on the Res branch.

- Formula:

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

     The matrix multiplication $x\_2\_rs\cdot proj\_w$ uses FLOAT32 for `inner_precise=0`, HF32/2BF16 for `inner_precise=1`, and 3BF16 for `inner_precise=2` (supporting online 2D float32 `fn`, as well as offline 3D bfloat16 pre-packed `fn` when `x` is bfloat16 and RMS weights are float32). Multiply the result by $inv\_rms\_pre$. This scaling leaves `x_2` intact for the weighted sum. Split the scaled projection and bias into sections of length `[N,N,N*N]`.

     $$
     (x\_pre,x\_post,x\_comb)=\operatorname{split}(x\_hat,[N,N,N^2]),
     $$

     $$
     (bias\_pre,bias\_post,bias\_res)=\operatorname{split}(mix\_bases,[N,N,N^2]).
     $$

     Compute the Pre, Post, and Res mixing coefficients. When `num_sinkhorn_iters=0`, the Res branch returns `comb_logits` directly; when `num_sinkhorn_iters=20`, it performs 20 Sinkhorn normalization iterations and returns the normalized coefficients.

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

## Prototype

```python
cann_ops_transformer.mega_mhc(
    x,
    residual,
    post_mix,
    fn,
    mix_scales,
    mix_bases,
    rms_norm_1_weight,
    *,
    comb_res_mix=None,
    shifted_prev_mix=None,
    rms_norm_0_weight=None,
    rms_norm_mid_weight=None,
    rms_norm_eps=1e-6,
    hc_norm_eps=1e-6,
    hc_pre_eps=1e-6,
    inner_precise=0,
    hc_mult=4,
    hc_post_scale=2.0,
    sinkhorn_eps=1e-6,
    num_sinkhorn_iters=0,
    rms_norm_scale=1.0,
    output_mode=0,
) -> tuple[Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]
```

## Parameters

$N=4$, $Q=N(N+2)=24$, and $K=N\cdot D$.

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | Required | Attention/MLP output, corresponding to x in the formula. | float16, bfloat16 | `[B,S,D]` or `[T,D]` |
| residual | Tensor | Required | Input of the residual mapping stage of the MhcPost operator, corresponding to residual in the formula. | Same as x | `[B,S,N,D]` or `[T,N,D]` |
| post_mix | Tensor | Required | Input coefficient of the output fusion stage of the MhcPost operator, corresponding to post_mix in the formula. | float32 | `[B,S,N,1]` or `[T,N,1]` |
| fn | Tensor | Required | Weight of the projection stage of the MhcPre operator, corresponding to fn in the formula; participates in matrix multiplication after transposition, with component order Pre, Post, Res. When `x` is bfloat16, RMS weights are float32, and `inner_precise` is 1 or 2, offline 3D pre-packed bfloat16 input is also supported. | float32, bfloat16 (offline pre-packed only) | `[Q,K]` (online), or `[2,Q,K]` / `[3,Q,K]` (offline pre-packed) |
| mix_scales | Tensor | Required | Three-path scaling coefficients of the coefficient generation stage of the MhcPre operator, corresponding to mix_scales_0, mix_scales_1, and mix_scales_2 in the formula. | float32 | `[3]` |
| mix_bases | Tensor | Required | Bias of the coefficient generation stage of the Pre, Post, and Res branches of the MhcPre operator, corresponding to mix_bases in the formula, split into bias_pre, bias_post, and bias_res according to [N,N,N²]. | float32 | `[Q]` |
| rms_norm_1_weight | Tensor | Required | Per-channel RmsNorm weight. | Same as x or float32 | `[D]` |
| comb_res_mix | Optional[Tensor] | Optional | Transformation matrix of the residual mapping stage of the MhcPost operator, corresponding to comb_res_mix in the formula; the API default value is None, and it must be non-None in this version. | float32 | `[B,S,N,N]` or `[T,N,N]` |
| shifted_prev_mix | Optional[Tensor] | Optional | External mixing coefficients with the same shape as `post_mix`. If omitted (the default), the weighted sum uses the computed `pre_mix`. Otherwise, it uses the supplied coefficients directly. | float32 | `[B,S,N,1]` or `[T,N,1]` |
| rms_norm_0_weight | Optional[Tensor] | Optional | Defaults to `None`. Supplying a weight enables `rms_norm_0`. | Same as rms_norm_1_weight | `[D]` |
| rms_norm_mid_weight | Optional[Tensor] | Optional | Defaults to `None`. Supplying a weight enables `rms_norm_mid`. | Same as rms_norm_1_weight | `[K]` |
| rms_norm_eps | float | Optional | Epsilon for all RMS normalization stages. It defaults to 1e-6 and must be finite and positive after conversion to float32. | - | - |
| hc_norm_eps | float | Optional | Default 1e-6, used to compute the root mean square of the complete N*D row of `x_2` and scale the projection result, corresponding to hc_norm_eps in the formula. After conversion to float32, it must be finite and greater than 0. | - | - |
| hc_pre_eps | float | Optional | Default 1e-6, corresponding to the output additive term hc_pre_eps of the Pre branch Sigmoid stage of the MhcPre operator in the formula. After conversion to float32, it must be finite and greater than 0. | - | - |
| inner_precise | int | Optional | Specifies the computation mode of the matrix multiplication stage of the MhcPre operator, applied to the multiplication of x_2_rs and proj_w in the formula. Default value is 0. 0: float32; 1: HF32/2BF16; 2: 3BF16 (bfloat16 activations only). | - | - |
| hc_mult | int | Optional | Defaults to 4. The API checks `hc_mult` and the head dimension N of `residual` independently against the fixed value 4. Both must equal 4. | - | - |
| hc_post_scale | float | Optional | Output magnification of the Post branch Sigmoid stage of the MhcPre operator, corresponding to hc_post_scale in the formula; default value is 2.0, and it must be finite after conversion to float32. | - | - |
| sinkhorn_eps | float | Optional | Numerical stability epsilon for Sinkhorn normalization. Defaults to 1e-6 and must be finite and positive after conversion to float32. | - | - |
| num_sinkhorn_iters | int | Optional | Number of Sinkhorn iterations. Defaults to 0. Supports 0 (returns `comb_logits` directly) and 20 (performs 20 Sinkhorn normalization iterations). | - | - |
| rms_norm_scale | float | Optional | Reserved parameter, default value is 1.0, and this version only supports 1.0. | - | - |
| output_mode | int | Optional | Specifies the output mode, default value is 0. 0: output only the original precision y; 1: output only the MXFP8 y_quant and y_scale; 2: output both original precision y and MXFP8 y_quant and y_scale simultaneously; other values are invalid. | - | - |

## Return Values

Returns a seven-tuple `(new_residual, new_post_mix, new_comb_res_mix, new_prev_mix, y, y_quant, y_scale)`. Unused optional outputs are filled with `None`, and the number and order of return values remain fixed.

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- | --- |
| new_residual | Tensor | Required | Defaults to the fused MhcPost result. When `rms_norm_mid` is enabled, returns the normalized residual. Both correspond to `x_2`. | Same as x | `[B,S,N,D]` or `[T,N,D]` |
| new_post_mix | Tensor | Required | New coefficient of the Post branch coefficient generation stage of the MhcPre operator, corresponding to new_post_mix in the formula. | float32 | `[B,S,N,1]` or `[T,N,1]` |
| new_comb_res_mix | Tensor | Required | Res branch output of MhcPre: `comb_logits` when `num_sinkhorn_iters=0`, or 20-iteration Sinkhorn normalized coefficients when `num_sinkhorn_iters=20`. | float32 | `[B,S,N,N]` or `[T,N,N]` |
| new_prev_mix | Optional[Tensor] | Optional | The computed `pre_mix` when `shifted_prev_mix` is supplied, otherwise `None`. | float32 | `[B,S,N,1]` or `[T,N,1]` |
| y | Optional[Tensor] | Optional | RmsNorm output at its original precision for `output_mode=0` or `2`, otherwise `None`. | Same as x | `[B,S,D]` or `[T,D]` |
| y_quant | Optional[Tensor] | Optional | MXFP8 E4M3FN quantization result, corresponding to y_quant in the formula, composed of the P_i of each group in the original order; returns a Tensor when `output_mode=1` or `2`, and returns `None` when `output_mode=0`. | float8_e4m3fn | `[B,S,D]` or `[T,D]` |
| y_scale | Optional[Tensor] | Optional | E8M0 encoding of the quantization scale mxscale of each 32-element group, corresponding to y_scale in the formula; the scales of two adjacent groups are stored in pairs. Returns a Tensor when `output_mode=1` or `2`, and returns `None` when `output_mode=0`. | float8_e8m0fnu | `[B,S,ceil(D/64),2]` or `[T,ceil(D/64),2]` |

## Constraints

- This version supports forward computation in single-operator mode only. TorchAir graph mode and backward gradients are unsupported.
- The shape of `x` must be `[T,D]` or `[B,S,D]`. T, B, and S must be positive integers. T or B × S must not exceed `UINT32_MAX`. D must be a multiple of 16 in [16,16384]. N=4, Q=24, and K=4D.
- All inputs must be on the same NPU. Non-contiguous inputs are supported. Use ND format and match the leading dimensions of `x` exactly. Broadcasting, private formats, and zero-element tensors are unsupported.
- `x` and `residual` must both be FLOAT16 or both be BFLOAT16. The data type of `rms_norm_1_weight` must match `x` or be FLOAT32.
- Pass `comb_res_mix` and all subsequent arguments by keyword. Always supply `comb_res_mix`.
- `rms_norm_0_weight` and `rms_norm_mid_weight` default to `None`, which skips the corresponding stages. If supplied, their shapes must be `[D]` and `[K]`, respectively, and their data types must match `rms_norm_1_weight`.
- The API checks `hc_mult` and the head dimension of `residual` independently. Both must equal 4. `inner_precise` supports 0 (FLOAT32), 1 (HF32/2BF16), and 2 (3BF16, requires bfloat16 `x`). When `x` is bfloat16, RMS weights are float32, and `inner_precise` is 1 or 2, `fn` also accepts 3D offline pre-packed bfloat16 tensors of shape `[2,Q,K]` or `[3,Q,K]` (offline 2BF16 requires compiled widths `D ∈ {2560, 3584, 5120, 6144, 7168}`). Set `rms_norm_scale` to 1.0.
- `num_sinkhorn_iters` supports 0 and 20. `sinkhorn_eps` must be finite and positive after conversion to float32, as must `rms_norm_eps`, `hc_norm_eps`, and `hc_pre_eps`. The converted `hc_post_scale` must be finite.
- All three output modes return `new_residual`, `new_post_mix`, and `new_comb_res_mix`. When `shifted_prev_mix` is supplied, `new_prev_mix` contains the computed `pre_mix`. Otherwise, `new_prev_mix` is `None`.
- `output_mode` supports 0, 1, and 2. With `output_mode=0` (default), `y` contains the original-precision output and both `y_quant` and `y_scale` are `None`. With `output_mode=1`, `y` is `None` and the operator returns `y_quant` (`torch.float8_e4m3fn`) and `y_scale` (`torch.float8_e8m0fnu`). With `output_mode=2`, all three of `y`, `y_quant`, and `y_scale` are returned. Other modes are unsupported.

## Deterministic/Batch Consistency

- Computation is deterministic by default. Batch consistency is unsupported by default.

## Examples

- Single-operator mode call:

  ```python
  import torch
  import torch_npu
  from cann_ops_transformer import mega_mhc

  # Set the device.
  torch_npu.npu.set_device(0)
  device = "npu:0"
  t, n, d = 1024, 4, 4096
  # Create the input tensors.
  x = torch.randn(t, d, device=device, dtype=torch.bfloat16)
  residual = torch.randn(t, n, d, device=device, dtype=x.dtype)
  post_mix = torch.randn(t, n, 1, device=device, dtype=torch.float32)
  comb_res_mix = torch.randn(t, n, n, device=device, dtype=torch.float32)
  fn = torch.randn(n * (n + 2), n * d, device=device, dtype=torch.float32)
  mix_scales = torch.ones(3, device=device, dtype=torch.float32)
  mix_bases = torch.zeros(n * (n + 2), device=device, dtype=torch.float32)
  rms_norm_1_weight = torch.ones(d, device=device, dtype=torch.float32)

  # Call the MegaMhc operator.
  new_residual, new_post_mix, new_comb_res_mix, new_prev_mix, y, y_quant, y_scale = mega_mhc(
      x, residual, post_mix, fn, mix_scales, mix_bases, rms_norm_1_weight,
      comb_res_mix=comb_res_mix, shifted_prev_mix=None,
      rms_norm_0_weight=None, rms_norm_mid_weight=None, hc_mult=n,
      rms_norm_eps=1e-6, hc_norm_eps=1e-6, hc_pre_eps=1e-6,
      inner_precise=0, num_sinkhorn_iters=0, output_mode=0,
  )
  # Check the output shapes and the combination constraints of optional outputs.
  assert new_prev_mix is None
  assert new_post_mix.shape == (t, n, 1)
  assert new_residual.shape == residual.shape
  assert new_comb_res_mix.shape == comb_res_mix.shape
  assert y is not None and y.shape == x.shape and y.dtype == x.dtype
  assert y_quant is None and y_scale is None
  torch_npu.npu.synchronize()
  ```
