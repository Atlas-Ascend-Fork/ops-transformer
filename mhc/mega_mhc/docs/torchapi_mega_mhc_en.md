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

- Description: MegaMhc fuses multi-stage RmsNorm, MhcPost, and MhcPre computation. It supports optional input RmsNorm and intermediate RmsNorm, updates multi-path residual states and Post/Res mixing coefficients, and performs weighted merge and normalization of each residual path into the input of the next sublayer. The final result can return the original precision result or perform MXFP8 quantization according to the output mode. When an external Pre mixing coefficient is passed in, it also outputs the Pre coefficient of the current computation.

- Formula:

  The following formulas describe the operator function stage by stage, in the computation order of RmsNorm, MhcPost, MhcPre, and optional MXFP8 quantization. $B$ is the batch size, $S$ is the sequence length, $T=B\times S$ is the number of tokens after flattening, $N$ is the number of residual heads, and $D$ is the hidden dimension of each head. When the BS layout is used, the computation follows the formula below; the T layout is equivalent to folding $B$ and $S$ into $T$. $\operatorname{FP32}$ represents conversion to float32, and $\operatorname{Cast}_{dtype(x)}$ represents conversion to the data type of input x.

  The last dimension in the coefficient subscript `[b,s,n,0]` corresponds to a single mixing coefficient. None in the formula indicates that the corresponding optional Tensor is not passed in.

  <!-- markdownlint-disable MD029 -->

  1. Optionally execute the RmsNorm operator function to perform root mean square normalization on input x, abbreviated as the rms_norm_0 stage. The following formula is executed only when `rms_norm_0_weight` is non-empty; when empty, skip this stage and directly set $x\_1=x$.

     $$
     \begin{aligned}
     x\_fp32_{b,s,d} &= \operatorname{FP32}(x_{b,s,d}), \\
     inv\_rms\_0_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{D}\sum_{i=0}^{D-1}x\_fp32_{b,s,i}^{2}+rms\_norm\_eps\right), \\
     x\_1_{b,s,d} &= \operatorname{Cast}_{dtype(x)}\left(x\_fp32_{b,s,d}\cdot inv\_rms\_0_{b,s}\cdot rms\_norm\_0\_weight_d\right).
     \end{aligned}
     $$

  2. Execute the MhcPost operator function to fuse `x_1` from the previous
     stage with the mapped residual, abbreviated as the mhc_post stage.

     $$
     \begin{aligned}
     term1_{b,s,n,d} &= \operatorname{FP32}(post\_mix_{b,s,n,0})\cdot \operatorname{FP32}(x\_1_{b,s,d}), \\
     term2_{b,s,n,d} &= \sum_{j=0}^{N-1}\operatorname{FP32}(comb\_res\_mix_{b,s,j,n})\cdot \operatorname{FP32}(residual_{b,s,j,d}), \\
     x\_2_{b,s,n,d} &= \operatorname{Cast}_{dtype(x)}\left(term1_{b,s,n,d}+term2_{b,s,n,d}\right).
     \end{aligned}
     $$

     $j$ is the reduction head, and $n$ is the output head. The current version requires `comb_res_mix` to be non-empty.

  3. Optionally execute the RmsNorm operator function to perform root mean square normalization on the complete fused residual row, abbreviated as the rms_norm_mid stage.

     When `rms_norm_mid_weight` is non-empty:

     $$
     \begin{aligned}
     x\_2\_flat &= \operatorname{reshape}(\operatorname{FP32}(x\_2),[B,S,N\cdot D]), \\
     inv\_rms\_mid_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{N D}\sum_{k=0}^{ND-1}x\_2\_flat_{b,s,k}^{2}+rms\_norm\_eps\right), \\
     x\_2_{b,s,n,d} &= \operatorname{Cast}_{dtype(x)}\left(\operatorname{reshape}\left(x\_2\_flat\cdot inv\_rms\_mid\cdot rms\_norm\_mid\_weight,[B,S,N,D]\right)_{b,s,n,d}\right).
     \end{aligned}
     $$

     When `rms_norm_mid_weight` is empty, skip this stage, and `x_2` maintains the output of the output fusion stage of the MhcPost operator. Regardless of whether this stage is executed, the following is saved:

     $$
     new\_residual=x\_2.
     $$

  4. Execute the MhcPre operator function to compute the mixing coefficients and perform weighted merge of each residual path, abbreviated as the mhc_pre stage.

     $$
     \begin{aligned}
     x\_2\_rs &= \operatorname{reshape}(\operatorname{FP32}(x\_2),[B,S,N\cdot D]), \\
     inv\_rms\_pre_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{N D}\sum_{k=0}^{ND-1}x\_2\_rs_{b,s,k}^{2}+hc\_norm\_eps\right), \\
     proj\_w &= fn^{T}, \\
     x\_hat &= (x\_2\_rs\cdot proj\_w)\cdot inv\_rms\_pre.
     \end{aligned}
     $$

     First execute matrix multiplication $x\_2\_rs\cdot proj\_w$, then multiply by $inv\_rms\_pre$, to generate the current mixing coefficient; this RMS scaling does not change `x_2` used by the subsequent weighted merge. Split according to `[N,N,N*N]`:

     $$
     (x\_pre,x\_post,x\_comb)=\operatorname{split}(x\_hat,[N,N,N^2]),
     $$

     $$
     (bias\_pre,bias\_post,bias\_res)=\operatorname{split}(mix\_bases,[N,N,N^2]).
     $$

     The coefficient generation stage of the Pre, Post, and Res branches of the MhcPre operator is computed as follows:

     $$
     \begin{aligned}
     pre\_mix_{b,s,n,0} &= \operatorname{sigmoid}(mix\_scales_0\cdot x\_pre_{b,s,n}+bias\_pre_n)+hc\_pre\_eps, \\
     new\_post\_mix_{b,s,n,0} &= hc\_post\_scale\cdot\operatorname{sigmoid}(mix\_scales_1\cdot x\_post_{b,s,n}+bias\_post_n), \\
     x\_comb &= \operatorname{reshape}(x\_comb,[B,S,N,N]), \\
     bias\_res &= \operatorname{reshape}(bias\_res,[N,N]), \\
     comb\_logits_{b,s,i,j} &= mix\_scales_2\cdot x\_comb_{b,s,i,j}+bias\_res_{i,j}.
     \end{aligned}
     $$

     `pre_mix` is the mixing coefficient of the current MhcPre computation. When `shifted_prev_mix` is non-empty, `pre_mix` of the current computation is returned through `new_prev_mix`; when empty, `new_prev_mix` is not output. This output does not pass back the externally passed-in `shifted_prev_mix`. In the formula, new_post_mix is the new coefficient of the Post branch coefficient generation stage of the MhcPre operator, and comb_logits is the new logits of the Res branch coefficient generation stage of the MhcPre operator; neither overwrites the inputs post_mix and comb_res_mix. bias_res is restored from a one-dimensional bias of length N² to [N,N] in row-major order, then added element-wise to the result of the Res branch projection stage of the MhcPre operator.

     When `shifted_prev_mix` is empty, use the `pre_mix` of the current computation; when non-empty, use the passed-in value instead of `pre_mix`. Multiply the selected coefficient by `x_2` and sum along the head dimension:

     $$
     \begin{aligned}
     w &= \begin{cases}pre\_mix, & shifted\_prev\_mix=\mathrm{None},\\shifted\_prev\_mix, & shifted\_prev\_mix\neq\mathrm{None},\end{cases} \\
     h\_in_{b,s,d} &= \operatorname{Cast}_{dtype(x)}\left(\sum_{n=0}^{N-1}w_{b,s,n,0}\cdot\operatorname{FP32}(x\_2_{b,s,n,d})\right).
     \end{aligned}
     $$

     The passed-in `shifted_prev_mix` no longer goes through the Sigmoid and `hc_pre_eps` processing of the Pre branch described above; it only replaces the `pre_mix` used for weighted merge and does not change the generation of the Post and Res branch coefficients. The merged result `h_in` still executes `rms_norm_1` in stage 5. The current `pre_mix` and the external `shifted_prev_mix` use independent UB regions; the external coefficient can be loaded in advance, and only after the current coefficient is written back can its UB region generate a new value again.

     Sinkhorn normalization stage of the Res branch of the MhcPre operator

     Let $L=num\_sinkhorn\_iters$. The current version supports $L=0$ or $L=20$. When $L=0$, directly return the logits of the Res branch coefficient generation stage of the MhcPre operator, without performing exponential transformation or Sinkhorn normalization:

     $$
     new\_comb\_res\_mix=comb\_logits.
     $$

     When $L=20$, execute 20 Sinkhorn iterations without dynamic convergence determination or early exit. For each token, the $N\times N$ matrix is computed independently. In the first iteration, softmax is first executed along the last dimension, then column normalization is executed:

     $$
     \begin{aligned}
     A^{(0)}_{b,s,i,j} &= \operatorname{softmax}_{j}(comb\_logits_{b,s,i,j})+sinkhorn\_eps, \\
     H^{(0)}_{b,s,i,j} &= \frac{A^{(0)}_{b,s,i,j}}{\displaystyle\sum_{p=0}^{N-1}A^{(0)}_{b,s,p,j}+sinkhorn\_eps}.
     \end{aligned}
     $$

     Then execute 19 more iterations ($r=1,\ldots,L-1$), each performing row normalization and column normalization in sequence:

     $$
     \begin{aligned}
     R^{(r)}_{b,s,i,j} &= \frac{H^{(r-1)}_{b,s,i,j}}{\displaystyle\sum_{q=0}^{N-1}H^{(r-1)}_{b,s,i,q}+sinkhorn\_eps}, \\
     H^{(r)}_{b,s,i,j} &= \frac{R^{(r)}_{b,s,i,j}}{\displaystyle\sum_{p=0}^{N-1}R^{(r)}_{b,s,p,j}+sinkhorn\_eps}, \\
     new\_comb\_res\_mix_{b,s,i,j} &= H^{(L-1)}_{b,s,i,j}.
     \end{aligned}
     $$

     Here $i$ is the row index and $j$ is the column index; the currently supported non-zero iteration count is 20. `sinkhorn_eps` is used only for the Sinkhorn computation above, and is independent of `hc_pre_eps` of the Pre branch Sigmoid stage of the MhcPre operator and `hc_norm_eps` of the root mean square normalization stage.

  5. Execute the RmsNorm operator function to perform root mean square normalization on the weighted merge result, obtaining a result consistent with the type of x, abbreviated as the rms_norm_1 stage.

     $$
     \begin{aligned}
     h\_in\_rms_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{D}\sum_{i=0}^{D-1}\operatorname{FP32}(h\_in_{b,s,i})^{2}+rms\_norm\_eps\right), \\
     h\_in\_f32_{b,s,d} &= \operatorname{FP32}(h\_in_{b,s,d})\cdot h\_in\_rms_{b,s}\cdot \operatorname{FP32}(rms\_norm\_1\_weight_d)\cdot rms\_norm\_scale, \\
     y\_rms &= \operatorname{Cast}_{dtype(x)}(h\_in\_f32).
     \end{aligned}
     $$

     $y\_rms$ is the original precision normalization result, used as the input of stage 6.

  6. Select the output form according to `output_mode`, abbreviated as the output stage. This mode does not change the residual update and mixing coefficient computation described above.

     When `output_mode=0`, return the original precision result:

     $$
     y=y\_rms.
     $$

     When `output_mode=1`, perform dynamic MX quantization on $y\_rms$, which has been converted to `dtype(x)` in stage 5, along the D axis, and return the quantization result `y_quant` and the quantization scale `y_scale`. The quantization method is fixed to OCP, the target type is FLOAT8_E4M3FN, and the rounding method is `rint`.

     Group the $y\_rms$ of each token along the last axis by $k=32$ consecutive elements, and quantize one group of input $\{V_i\}_{i=1}^{k}$ to $\{mxscale,\{P_i\}_{i=1}^{k}\}$. For groups whose maximum absolute value is non-zero, finite, and does not touch the scale encoding boundary, the shared exponent and quantization scale are computed as follows:

     $$
     shared\_exp=\left\lfloor\log_2\left(\max_{1\leq i\leq k}|V_i|\right)\right\rfloor-emax,
     $$

     $$
     mxscale=2^{shared\_exp}.
     $$

     $emax$ is the exponent of the maximum normal number of the target type; FLOAT8_E4M3FN corresponds to $emax=8$. Each element in the group is divided by the shared $mxscale$, then rounded by `rint` and saturated-converted to the target type:

     $$
     P_i=\operatorname{cast\_to\_dst\_type}\left(\frac{V_i}{mxscale},\mathrm{rint}\right),\qquad i=1,\ldots,k.
     $$

     The $P_i$ of each group are composed in the original order into `y_quant`, and the $mxscale$ of each group is encoded as FLOAT8_E8M0 and stored in `y_scale`. All-zero groups and scale exponent boundaries are processed according to the OCP quantization rule. When a quantization input group contains NaN, +Inf, or -Inf, the `y_scale` of that group is encoded as `0xff`; in the default floating-point conversion mode, the `y_quant` elements of that group are all 0. When the tail group has fewer than 32 elements, pad with 0, and the quantization result retains only the valid D elements; the scales of two adjacent groups are stored in pairs, and the extra scale slots are filled with encoding 0. See Parameters for the shape of each output.

  <!-- markdownlint-enable MD029 -->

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

$N=hc\_mult$, currently 4; $Q=N(N+2)=24$, $K=N\cdot D$.

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | Required | Attention/MLP output, corresponding to x in the formula. | float16, bfloat16 | `[B,S,D]` or `[T,D]` |
| residual | Tensor | Required | Input of the residual mapping stage of the MhcPost operator, corresponding to residual in the formula. | float16, bfloat16 | `[B,S,N,D]` or `[T,N,D]` |
| post_mix | Tensor | Required | Input coefficient of the output fusion stage of the MhcPost operator, corresponding to post_mix in the formula. | float32 | `[B,S,N,1]` or `[T,N,1]` |
| fn | Tensor | Required | Weight of the projection stage of the MhcPre operator, corresponding to fn in the formula; participates in matrix multiplication after transposition, with component order Pre, Post, Res. | float32 | `[Q,K]` |
| mix_scales | Tensor | Required | Three-path scaling coefficients of the coefficient generation stage of the MhcPre operator, corresponding to mix_scales_0, mix_scales_1, and mix_scales_2 in the formula. | float32 | `[3]` |
| mix_bases | Tensor | Required | Bias of the coefficient generation stage of the Pre, Post, and Res branches of the MhcPre operator, corresponding to mix_bases in the formula, split into bias_pre, bias_post, and bias_res according to [N,N,N²]. | float32 | `[Q]` |
| rms_norm_1_weight | Tensor | Required | Per-channel weight of the rms_norm_1 stage of the RmsNorm operator, corresponding to rms_norm_1_weight in the formula. | float32 | `[D]` |
| comb_res_mix | Optional[Tensor] | Optional | Transformation matrix of the residual mapping stage of the MhcPost operator, corresponding to comb_res_mix in the formula; the API default value is None, and it must be non-None in this version. | float32 | `[B,S,N,N]` or `[T,N,N]` |
| shifted_prev_mix | Optional[Tensor] | Optional | External mixing coefficient of the weighted merge stage of MhcPre, with the same shape as `post_mix`; when `None`, use the `pre_mix` of the current computation; when non-empty, use the passed-in value instead of `pre_mix`, multiply by `x_2`, and sum along the head dimension. The subsequent `rms_norm_1` remains executed. | float32 | `[B,S,N,1]` or `[T,N,1]` |
| rms_norm_0_weight | Optional[Tensor] | Optional | Per-channel weight of the rms_norm_0 stage of the RmsNorm operator, corresponding to rms_norm_0_weight in the formula; the API default value is None, in which case the rms_norm_0 stage is skipped and x is directly sent to MhcPost. | float32 | `[D]` |
| rms_norm_mid_weight | Optional[Tensor] | Optional | Default value is None. Per-channel weight of the rms_norm_mid stage of the RmsNorm operator, corresponding to rms_norm_mid_weight in the formula; when None, skip this stage. | float32 | `[K]` |
| rms_norm_eps | float | Optional | Default 1e-6, corresponding to rms_norm_eps in the formula, used in the rms_norm_0, rms_norm_mid, and rms_norm_1 stages of the RmsNorm operator. After conversion to float32, it must be finite and greater than 0. | - | - |
| hc_norm_eps | float | Optional | Default 1e-6, used to compute the root mean square of the complete N*D row of `x_2` and scale the projection result, corresponding to hc_norm_eps in the formula. After conversion to float32, it must be finite and greater than 0. | - | - |
| hc_pre_eps | float | Optional | Default 1e-6, corresponding to the output additive term hc_pre_eps of the Pre branch Sigmoid stage of the MhcPre operator in the formula. After conversion to float32, it must be finite and greater than 0. | - | - |
| inner_precise | int | Optional | Specifies the computation mode of the matrix multiplication stage of the MhcPre operator, applied to the multiplication of x_2_rs and proj_w in the formula. Default value is 0. 0: use float32 computation; 1: use HF32 computation. 2 (3BF16) is a reserved value and is not supported in this version. | - | - |
| hc_mult | int | Optional | Default value is 4, corresponding to N in the formula, and must be consistent with the head dimension of residual; this version only supports 4, and other values are reserved values. | - | - |
| hc_post_scale | float | Optional | Output magnification of the Post branch Sigmoid stage of the MhcPre operator, corresponding to hc_post_scale in the formula; default value is 2.0, and it must be finite after conversion to float32. | - | - |
| sinkhorn_eps | float | Optional | Epsilon of Sinkhorn normalization, default value is 1e-6, and it must be finite and greater than 0 after conversion to FLOAT32. | - | - |
| num_sinkhorn_iters | int | Optional | Sinkhorn iteration count, default value is 0, and currently only 0 or 20 is supported. When 0, Sinkhorn iteration is not executed and logits are directly output; when 20, 20 Sinkhorn iterations are executed and the normalization result is output. | - | - |
| rms_norm_scale | float | Optional | Reserved parameter, default value is 1.0, and this version only supports 1.0. | - | - |
| output_mode | int | Optional | Specifies the output mode, default value is 0. 0: output only the original precision y; 1: output only the MXFP8 y_quant and y_scale. 2 (output both quantized and non-quantized results) is a reserved value and is not supported in this version; other values are invalid. | - | - |

## Return Values

Returns a seven-tuple `(new_residual, new_post_mix, new_comb_res_mix, new_prev_mix, y, y_quant, y_scale)`. Unused optional outputs are filled with `None`, and the number and order of return values remain fixed.

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- | --- |
| new_residual | Tensor | Required | Residual state of the output fusion stage of the MhcPost operator; when rms_norm_mid_weight is non-empty, it is the output of the rms_norm_mid stage of the RmsNorm operator, corresponding to new_residual in the formula, that is, x_2. | Same as x | `[B,S,N,D]` or `[T,N,D]` |
| new_post_mix | Tensor | Required | New coefficient of the Post branch coefficient generation stage of the MhcPre operator, corresponding to new_post_mix in the formula. | float32 | `[B,S,N,1]` or `[T,N,1]` |
| new_comb_res_mix | Tensor | Required | New coefficient of the Res branch coefficient generation stage of the MhcPre operator, corresponding to new_comb_res_mix in the formula; when the iteration count is 0, output comb_logits; when 20, output the normalization result after 20 Sinkhorn iterations. | float32 | `[B,S,N,N]` or `[T,N,N]` |
| new_prev_mix | Optional[Tensor] | Optional | When `shifted_prev_mix` is non-empty, return the `pre_mix` of the current computation; when empty, return `None`; the current coefficient and the external coefficient use independent UB regions, and the output shape is the same as `post_mix`. | float32 | `[B,S,N,1]` or `[T,N,1]` |
| y | Optional[Tensor] | Optional | Original precision result after the weighted merge stage of the MhcPre operator and the rms_norm_1 stage of the RmsNorm operator compute and apply the magnification, corresponding to y in the formula; returns a Tensor when `output_mode=0`, and returns `None` when `output_mode=1`. | Same as x | `[B,S,D]` or `[T,D]` |
| y_quant | Optional[Tensor] | Optional | MXFP8 E4M3FN quantization result, corresponding to y_quant in the formula, composed of the P_i of each group in the original order; returns a Tensor when `output_mode=1`, and returns `None` when `output_mode=0`. | float8_e4m3fn | `[B,S,D]` or `[T,D]` |
| y_scale | Optional[Tensor] | Optional | E8M0 encoding of the quantization scale mxscale of each 32-element group, corresponding to y_scale in the formula; the scales of two adjacent groups are stored in pairs. Returns a Tensor when `output_mode=1`, and returns `None` when `output_mode=0`. | float8_e8m0fnu | `[B,S,ceil(D/64),2]` or `[T,ceil(D/64),2]` |

## Constraints

- `output_mode` only supports 0 and 1. Mode 0 returns the original precision `y`, with `y_quant` and `y_scale` as `None`; mode 1 returns `y_quant` and `y_scale`, with `y` as `None`. Mode 2 is a reserved value.
- When `shifted_prev_mix` is not `None`, return the `new_prev_mix` of the current computation; when it is `None`, this output returns `None`; this rule applies to both output modes.
- Supports MHC forward computation in inference use cases; backward gradients are not supported yet.
- Supports single-operator mode call; TorchAir graph mode call is not supported yet.
- All inputs are on the same NPU device, in ND format, with the leading dimensions using a consistent BS or T layout; broadcasting is not supported.
- T, B, and S must be positive integers, and T or B*S must not exceed UINT32_MAX; zero-element tensors are not supported in this version.
- N=4, and D ranges from [16,16384] and is a multiple of 16.

## Deterministic/Batch Consistency

- Deterministic computation: Deterministic computation is supported by default.
- Batch consistency description: Batch consistency is not supported by default.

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
  rms_norm_0_weight = torch.ones(d, device=device, dtype=torch.float32)

  # Call the MegaMhc operator.
  new_residual, new_post_mix, new_comb_res_mix, new_prev_mix, y, y_quant, y_scale = mega_mhc(
      x, residual, post_mix, fn, mix_scales, mix_bases, rms_norm_1_weight,
      comb_res_mix=comb_res_mix, shifted_prev_mix=None,
      rms_norm_0_weight=rms_norm_0_weight, rms_norm_mid_weight=None, hc_mult=n,
      rms_norm_eps=1e-6, hc_norm_eps=1e-6, hc_pre_eps=1e-6,
      inner_precise=0, num_sinkhorn_iters=0,
  )
  # Check the output shapes and the combination constraints of optional outputs.
  assert new_prev_mix is None
  assert new_post_mix.shape == (t, n, 1)
  assert new_residual.shape == residual.shape
  assert y is not None
  assert y_quant is None and y_scale is None
  torch_npu.npu.synchronize()
  ```
