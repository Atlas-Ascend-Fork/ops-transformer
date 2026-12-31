# aclnnMegaMhc

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:43:32.950Z pushedAt=2026-11-25T07:56:02.202Z nl=2 -->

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

- Description: By default, MegaMhc runs MhcPost, MhcPre, and RmsNorm in sequence to update the residuals and mixing coefficients and produce the input to the next sublayer. With `outputMode=0`, it returns the result at its original precision. With `outputMode=1`, it returns the MXFP8 quantized result and its scales. With `outputMode=2`, it returns both the original-precision result and the MXFP8 quantized result and scales simultaneously.

  Input normalization (`rms_norm_0`) and intermediate normalization (`rms_norm_mid`) are disabled by default. `rmsNorm0WeightOptional` and `rmsNormMidWeightOptional` are `nullptr` for the default path. Supplying either weight enables the corresponding stage. `numSinkhornIters=0` skips Sinkhorn iterations, and `numSinkhornIters=20` runs 20 Sinkhorn normalization iterations on the Res branch.

- Formula:

  $B$ is the batch size, $S$ is the sequence length, $T=B\times S$ is the number of tokens after flattening, $N$ is the number of residual heads, and $D$ is the hidden dimension of each head. The BS layout is calculated using the following formulas. The T layout is equivalent to folding $B$ and $S$ into $T$. $\operatorname{FP32}$ indicates conversion to float32, and $\operatorname{Cast}_{dtype(x)}$ indicates conversion to the data type of input x. The `Cast` operations below use `CAST_RINT`. Subsequent computations use the rounded values.

  The last dimension in the coefficient subscript `[b,s,n,0]` corresponds to a single mixing coefficient. nullptr in the formula indicates that the corresponding optional tensor is not passed in.

  1. **`rms_norm_0` (optional)**

     When `rmsNorm0WeightOptional` is supplied, apply RMS normalization along the last dimension of `x` for each token. If the weight is omitted, skip this stage and set $x\_1=x$.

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

     $j$ is the reduction head, and $n$ is the output head. This version requires `combResMixOptional` to be non-empty.

  3. **`rms_norm_mid` (optional)**

     When `rmsNormMidWeightOptional` is supplied, flatten the head and hidden dimensions of each token's fused residual in head order and normalize the full row of length $ND$. If the weight is omitted, skip this stage and set $x\_2=x\_fused$.

     $$
     \begin{aligned}
     x\_flat &= \operatorname{reshape}(\operatorname{FP32}(x\_fused),[B,S,N\cdot D]), \\
     inv\_rms\_mid_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{ND}\sum_{k=0}^{ND-1}x\_flat_{b,s,k}^{2}+rms\_norm\_eps\right), \\
     v_{b,s,k} &= x\_flat_{b,s,k}\cdot inv\_rms\_mid_{b,s}\cdot \operatorname{FP32}(rms\_norm\_mid\_weight_k), \\
     x\_2 &= \operatorname{Cast}_{dtype(x)}\left(\operatorname{reshape}(v,[B,S,N,D])\right).
     \end{aligned}
     $$

     Return `x_2` as `newResidualOut` and use it as the input to MhcPre.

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

     The matrix multiplication $x\_2\_rs\cdot proj\_w$ uses FLOAT32 for `opImplMode=0`, HF32/2BF16 for `opImplMode=1`, and 3BF16 for `opImplMode=2` (supporting online 2D FLOAT32 `fn`, as well as offline 3D BFLOAT16 pre-packed `fn` when `x` is BFLOAT16 and RMS weights are FLOAT32). Multiply the result by $inv\_rms\_pre$. This scaling leaves `x_2` intact for the weighted sum. Split the scaled projection and bias into sections of length `[N,N,N*N]`.

     $$
     (x\_pre,x\_post,x\_comb)=\operatorname{split}(x\_hat,[N,N,N^2]),
     $$

     $$
     (bias\_pre,bias\_post,bias\_res)=\operatorname{split}(mix\_bases,[N,N,N^2]).
     $$

     Compute the Pre, Post, and Res mixing coefficients. When `numSinkhornIters=0`, the Res branch returns `comb_logits` directly; when `numSinkhornIters=20`, it performs 20 Sinkhorn normalization iterations and returns the normalized coefficients.

     $$
     \begin{aligned}
     pre\_mix_{b,s,n,0} &= \operatorname{sigmoid}(mix\_scales_0\cdot x\_pre_{b,s,n}+bias\_pre_n)+hc\_pre\_eps, \\
     new\_post\_mix_{b,s,n,0} &= hc\_post\_scale\cdot\operatorname{sigmoid}(mix\_scales_1\cdot x\_post_{b,s,n}+bias\_post_n), \\
     x\_comb &= \operatorname{reshape}(x\_comb,[B,S,N,N]), \\
     bias\_res &= \operatorname{reshape}(bias\_res,[N,N]), \\
     comb\_logits_{b,s,i,j} &= mix\_scales_2\cdot x\_comb_{b,s,i,j}+bias\_res_{i,j}, \\
     new\_comb\_res\_mix &= \begin{cases}comb\_logits, & numSinkhornIters=0,\\ \operatorname{Sinkhorn}_{20}(comb\_logits, sinkhornEps), & numSinkhornIters=20.\end{cases}
     \end{aligned}
     $$

     By default, use the computed `pre_mix` to weight and sum the residuals across heads. If `shiftedPrevMixOptional` is supplied, use it directly as the weights without applying sigmoid or adding `hcPreEps`, and return the computed `pre_mix` in `newPrevMixOut`. The choice of weights does not affect `newPostMixOut` or `newCombResMixOut`.

     $$
     \begin{aligned}
     w &= \begin{cases}pre\_mix, & shifted\_prev\_mix=\mathrm{nullptr},\\shifted\_prev\_mix, & shifted\_prev\_mix\neq\mathrm{nullptr},\end{cases} \\
     h\_in_{b,s,d} &= \operatorname{Cast}_{dtype(x)}\left(\sum_{n=0}^{N-1}w_{b,s,n,0}\cdot\operatorname{FP32}(x\_2_{b,s,n,d})\right).
     \end{aligned}
     $$

  5. **RmsNorm**

     Apply RMS normalization to the weighted sum `h_in` using `rmsNorm1Weight`, then cast the result to the data type of `x`.

     $$
     \begin{aligned}
     h\_in\_rms_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{D}\sum_{i=0}^{D-1}\operatorname{FP32}(h\_in_{b,s,i})^{2}+rms\_norm\_eps\right), \\
     h\_in\_f32_{b,s,d} &= \operatorname{FP32}(h\_in_{b,s,d})\cdot h\_in\_rms_{b,s}\cdot \operatorname{FP32}(rms\_norm\_1\_weight_d)\cdot rms\_norm\_scale, \\
     y\_rms &= \operatorname{Cast}_{dtype(x)}(h\_in\_f32).
     \end{aligned}
     $$

     With `outputMode=0` or `outputMode=2`, return the result at its original precision.

     $$
     y=y\_rms.
     $$

  6. **MXFP8 quantization (optional)**

     When `outputMode=1` or `outputMode=2`, apply dynamic MX quantization to $y\_rms$ along D and return the quantized values `yQuantOut` and scales `yScaleOut` (`outputMode=2` also returns `yOut`). The quantization algorithm is OCP, the destination type is FLOAT8_E4M3FN, and the rounding mode is `rint`.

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

     The values $P_i$ form `yQuantOut` in their original order. Each group stores its $mxscale$ in `yScaleOut` using FLOAT8_E8M0 encoding. The following rules apply to special values and partial groups.

     - If all values are zero, or if a finite group with a nonzero maximum absolute value has $shared\_exp\leq -127$, the `yScaleOut` code is `0x00` and all `yQuantOut` values in the group are zero.
     - If a group contains NaN, +Inf, or -Inf, its `yScaleOut` code is `0xff`. In the default floating-point conversion mode, all `yQuantOut` values in that group are zero.
     - Pad a final group of fewer than 32 elements with zeros and retain only the D valid quantized elements. Store adjacent scales in pairs and fill an unused scale slot with `0x00`.

## Prototype

Each operator is divided into a two-phase API. First call the "aclnnMegaMhcGetWorkspaceSize" API to obtain the workspace size required for the calculation and the executor that includes the operator calculation process. Then call the "aclnnMegaMhc" API to execute the calculation.

```cpp
aclnnStatus aclnnMegaMhcGetWorkspaceSize(
  const aclTensor  *x,
  const aclTensor  *residual,
  const aclTensor  *postMix,
  const aclTensor  *fn,
  const aclTensor  *mixScales,
  const aclTensor  *mixBases,
  const aclTensor  *rmsNorm1Weight,
  const aclTensor  *combResMixOptional,
  const aclTensor  *shiftedPrevMixOptional,
  const aclTensor  *rmsNorm0WeightOptional,
  const aclTensor  *rmsNormMidWeightOptional,
  double           rmsNormEps,
  double           hcNormEps,
  double           hcPreEps,
  int64_t          opImplMode,
  int64_t          hcMult,
  double           hcPostScale,
  double           sinkhornEps,
  int64_t          numSinkhornIters,
  double           rmsNormScale,
  int64_t          outputMode,
  aclTensor        *newResidualOut,
  aclTensor        *newPostMixOut,
  aclTensor        *newCombResMixOut,
  aclTensor        *newPrevMixOut,
  aclTensor        *yOut,
  aclTensor        *yQuantOut,
  aclTensor        *yScaleOut,
  uint64_t         *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnMegaMhc(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnMegaMhcGetWorkspaceSize

- **Parameters**

  N=4, Q=N×(N+2)=24, and K=N×D. The variables correspond to the formulas above.

  <table style="table-layout: fixed; width: 1500px">
  <colgroup>
  <col style="width: 220px">
  <col style="width: 100px">
  <col style="width: 300px">
  <col style="width: 360px">
  <col style="width: 170px">
  <col style="width: 80px">
  <col style="width: 180px">
  <col style="width: 90px">
  </colgroup>
  <thead><tr><th>Parameter</th><th>Input/Output</th><th>Description</th><th>Instruction</th><th>data type</th><th>data format</th><th>dimension (shape)</th><th>non-contiguous tensor</th></tr></thead>
  <tbody>
  <tr>
    <td>x (const aclTensor*)</td>
    <td>Input</td>
    <td>Attention/MLP output, corresponding to x in the formula.</td>
    <td>Does not support empty tensor.</td>
    <td>FLOAT16, BFLOAT16</td>
    <td>ND</td>
    <td>[B,S,D] or [T,D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>residual (const aclTensor*)</td>
    <td>Input</td>
    <td>Multi-head residual state, corresponding to residual in the formula.</td>
    <td>Does not support empty tensor.</td>
    <td>Same as x</td>
    <td>ND</td>
    <td>[B,S,N,D] or [T,N,D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>postMix (const aclTensor*)</td>
    <td>Input</td>
    <td>Input coefficient of the output fusion phase of the MhcPost operator, corresponding to post_mix in the formula.</td>
    <td>Does not support empty tensor.</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[B,S,N,1] or [T,N,1]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>fn (const aclTensor*)</td>
    <td>Input</td>
    <td>Projection phase weight of the MhcPre operator, corresponding to fn in the formula. The component order is Pre, Post, Res.</td>
    <td>Does not support empty tensor. When x is BFLOAT16, rmsNorm1Weight is FLOAT32, and opImplMode is 1 or 2, offline 3D pre-packed BFLOAT16 input is also supported (offline 2BF16 requires compiled widths D∈{2560,3584,5120,6144,7168}).</td>
    <td>FLOAT32, BFLOAT16 (offline pre-packed only)</td>
    <td>ND</td>
    <td>[Q,K] or [2,Q,K]/[3,Q,K]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>mixScales (const aclTensor*)</td>
    <td>Input</td>
    <td>Scale factors for the Pre, Post, and Res branches of MhcPre, corresponding to mix_scales in the formula.</td>
    <td>Does not support empty tensor.</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[3]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>mixBases (const aclTensor*)</td>
    <td>Input</td>
    <td>Three-path bias of the coefficient generation phase of the MhcPre operator, corresponding to mix_bases in the formula, split as [N,N,N²].</td>
    <td>Does not support empty tensor.</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[Q]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>rmsNorm1Weight (const aclTensor*)</td>
    <td>Input</td>
    <td>Per-channel RmsNorm weight, corresponding to rms_norm_1_weight in the formula.</td>
    <td>Does not support empty tensor.</td>
    <td>Same as x or FLOAT32</td>
    <td>ND</td>
    <td>[D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>combResMixOptional (const aclTensor*)</td>
    <td>Optional input</td>
    <td>Transform matrix of the residual mapping phase of the MhcPost operator, corresponding to comb_res_mix in the formula.</td>
    <td>nullptr is not supported in this version.</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[B,S,N,N] or [T,N,N]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>shiftedPrevMixOptional (const aclTensor*)</td>
    <td>Optional input</td>
    <td>External mixed coefficient of the weighted merge phase of MhcPre, corresponding to shifted_prev_mix in the formula. It is used to multiply with x_2 and sum along the head dimension, and rms_norm_1 continues to execute subsequently.</td>
    <td>When nullptr, use the pre_mix of this calculation. When non-empty, use the passed-in value instead of pre_mix, the shape must be consistent with postMix, and empty tensor is not supported.</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[B,S,N,1] or [T,N,1]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>rmsNorm0WeightOptional (const aclTensor*)</td>
    <td>Optional input</td>
    <td>Per-channel weight for input RmsNorm.</td>
    <td>Pass nullptr for the default path. Supplying a weight enables rms_norm_0.</td>
    <td>Same as rmsNorm1Weight</td>
    <td>ND</td>
    <td>[D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>rmsNormMidWeightOptional (const aclTensor*)</td>
    <td>Optional input</td>
    <td>Per-channel weight for intermediate RmsNorm.</td>
    <td>Pass nullptr for the default path. Supplying a weight enables rms_norm_mid.</td>
    <td>Same as rmsNorm1Weight</td>
    <td>ND</td>
    <td>[K]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>rmsNormEps (double)</td>
    <td>Input</td>
    <td>Epsilon for all RMS normalization stages, corresponding to rms_norm_eps in the formula.</td>
    <td>Recommended value is 1e-6. After conversion to FLOAT32, it must be finite and greater than 0.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>hcNormEps (double)</td>
    <td>Input</td>
    <td>Used to calculate the root mean square of the complete N*D rows of x_2 and scale the projection result, corresponding to hc_norm_eps in the formula.</td>
    <td>The recommended value is 1e-6. After conversion to FLOAT32, it must be finite and greater than 0.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>hcPreEps (double)</td>
    <td>Input</td>
    <td>The output additional term of the Pre branch Sigmoid phase of the MhcPre operator, corresponding to hc_pre_eps in the formula.</td>
    <td>The recommended value is 1e-6. After conversion to FLOAT32, it must be finite and greater than 0.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>opImplMode (int64_t)</td>
    <td>Input</td>
    <td>The calculation mode of the matrix multiplication phase of the MhcPre operator, applied to the multiplication of x_2_rs and proj_w in the formula.</td>
    <td>0: FLOAT32 calculation. 1: HF32/2BF16 calculation. 2: 3BF16 calculation (BFLOAT16 activations only).</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>hcMult (int64_t)</td>
    <td>Input</td>
    <td>Number of residual heads N.</td>
    <td>The API checks hcMult and the head dimension of residual independently. Both must be 4.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>hcPostScale (double)</td>
    <td>Input</td>
    <td>The output magnification of the Post branch Sigmoid phase of the MhcPre operator, corresponding to hc_post_scale in the formula.</td>
    <td>The recommended value is 2.0. After conversion to FLOAT32, it must be finite.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>sinkhornEps (double)</td>
    <td>Input</td>
    <td>Numerical stability epsilon for Sinkhorn normalization.</td>
    <td>Use 1e-6 by default. The value must be finite and positive after conversion to FLOAT32.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>numSinkhornIters (int64_t)</td>
    <td>Input</td>
    <td>Sinkhorn iteration count.</td>
    <td>Supports 0 (skip Sinkhorn, return comb_logits directly) and 20 (perform 20 Sinkhorn normalization iterations).</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>rmsNormScale (double)</td>
    <td>Input</td>
    <td>Reserved parameter.</td>
    <td>This version only supports 1.0.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>outputMode (int64_t)</td>
    <td>Input</td>
    <td>Specifies the output mode. 0: outputs only the original-precision result yOut. 1: outputs only the MXFP8 quantization result yQuantOut and the quantization scale yScaleOut. 2: outputs both yOut and MXFP8 yQuantOut/yScaleOut simultaneously.</td>
    <td>Supports 0, 1, and 2. Other values are invalid.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>newResidualOut (aclTensor*)</td>
    <td>Output</td>
    <td>Defaults to the fused MhcPost result. When rms_norm_mid is enabled, returns the normalized residual. Both correspond to x_2.</td>
    <td>Does not support empty Tensor.</td>
    <td>Same as x</td>
    <td>ND</td>
    <td>[B,S,N,D] or [T,N,D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>newPostMixOut (aclTensor*)</td>
    <td>Output</td>
    <td>New coefficient of the Post branch coefficient generation phase of the MhcPre operator, corresponding to new_post_mix in the formula.</td>
    <td>Does not support empty Tensor.</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[B,S,N,1] or [T,N,1]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>newCombResMixOut (aclTensor*)</td>
    <td>Output</td>
    <td>Res branch output of MhcPre, corresponding to new_comb_res_mix. Returns comb_logits when numSinkhornIters=0, or 20-iteration Sinkhorn normalized coefficients when numSinkhornIters=20.</td>
    <td>Does not support empty Tensor.</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[B,S,N,N] or [T,N,N]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>newPrevMixOut (aclTensor*)</td>
    <td>Optional output</td>
    <td>pre_mix calculated by MhcPre this time. This output is not passed back to the external input shifted_prev_mix.</td>
    <td>When shiftedPrevMixOptional is non-empty, it must be non-empty and have the same shape as postMix. When shiftedPrevMixOptional is nullptr, nullptr must be passed in. Does not support empty Tensor.</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[B,S,N,1] or [T,N,1]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>yOut (aclTensor*)</td>
    <td>Optional output</td>
    <td>The original precision result after the rms_norm_1 phase of the RmsNorm operator computes and applies the magnification, corresponding to y in the formula.</td>
    <td>When outputMode=0 or 2, must provide a non-empty Tensor; when outputMode=1, must be nullptr.</td>
    <td>Same as x</td>
    <td>ND</td>
    <td>[B,S,D] or [T,D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>yQuantOut (aclTensor*)</td>
    <td>Optional output</td>
    <td>The MXFP8 E4M3FN quantization result, corresponding to y_quant in the formula, composed of each group P_i in the original order.</td>
    <td>When outputMode=1 or 2, must provide a non-empty Tensor; when outputMode=0, must be nullptr.</td>
    <td>FLOAT8_E4M3FN</td>
    <td>ND</td>
    <td>[B,S,D] or [T,D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>yScaleOut (aclTensor*)</td>
    <td>Optional output</td>
    <td>The E8M0 encoding of the quantization scale mxscale for each 32-element group, corresponding to y_scale in the formula; the scales of two adjacent groups are stored pairwise.</td>
    <td>When outputMode=1 or 2, must provide a non-empty Tensor; when outputMode=0, must be nullptr.</td>
    <td>FLOAT8_E8M0</td>
    <td>ND</td>
    <td>[B,S,ceil(D/64),2] or [T,ceil(D/64),2]</td>
    <td>√</td>
  </tr>
  <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which includes the operator calculation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead><tr><th>Return value</th><th>Error code</th><th>Description</th></tr></thead>
  <tbody>
  <tr>
    <td>ACLNN_ERR_PARAM_NULLPTR</td>
    <td>161001</td>
    <td>A null pointer exists in the seven required inputs, combResMixOptional, the three required outputs, workspaceSize, or executor; when outputMode is 0 or 2, yOut is a null pointer, or when outputMode is 1 or 2, yQuantOut or yScaleOut is a null pointer; when shiftedPrevMixOptional is non-empty, newPrevMixOut is a null pointer.</td>
  </tr>
  <tr>
    <td>ACLNN_ERR_PARAM_INVALID</td>
    <td>161002</td>
    <td>Invalid tensor shape, data type, format, or combination of output pointers. Invalid hcMult, opImplMode (not in {0, 1, 2}), outputMode (not in {0, 1, 2}), rmsNormScale, or numSinkhornIters (not in {0, 20}). After conversion to FLOAT32, an epsilon is non-finite or non-positive, or hcPostScale is non-finite.</td>
  </tr>
  </tbody>
  </table>

## aclnnMegaMhc

- **Parameters**

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead><tr><th>Parameter</th><th>Input/Output</th><th>Description</th></tr></thead>
  <tbody>
  <tr><td>workspace</td><td>Input</td><td>Workspace memory address allocated on the Device side.</td></tr>
  <tr><td>workspaceSize </td><td>Input</td><td>Workspace size allocated on the Device side. Obtain it through the first-phase API aclnnMegaMhcGetWorkspaceSize.</td></tr>
  <tr><td>executor</td><td>Input</td><td> Operator executor, which includes the operator calculation process. </td></tr>
  <tr><td>stream </td><td>Input</td><td> Stream that specifies the task to execute. </td></tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- This version supports forward computation only. Backward gradients are unsupported.
- The shape of `x` must be `[T,D]` or `[B,S,D]`. T, B, and S must be positive integers. T or B × S must not exceed `UINT32_MAX`. D must be a multiple of 16 in [16,16384]. N=4, Q=24, and K=4D.
- All inputs must be on the same NPU. Inputs and outputs use ND format and may be non-contiguous. Leading dimensions must match those of `x` exactly. Broadcasting, private formats, and zero-element tensors are unsupported.
- `x` and `residual` must both be FLOAT16 or both be BFLOAT16. The data type of `rmsNorm1Weight` must match `x` or be FLOAT32.
- Supply `combResMixOptional`.
- For the default path, pass `nullptr` for both `rmsNorm0WeightOptional` and `rmsNormMidWeightOptional` to skip the corresponding stages. If supplied, their shapes must be `[D]` and `[K]`, respectively, and their data types must match `rmsNorm1Weight`.
- The API checks `hcMult` and the head dimension of `residual` independently. Both must equal 4. `opImplMode` supports 0 (FLOAT32), 1 (HF32/2BF16), and 2 (3BF16, requires BFLOAT16 `x`). When `x` is BFLOAT16, `rmsNorm1Weight` is FLOAT32, and `opImplMode` is 1 or 2, `fn` also accepts 3D offline pre-packed BFLOAT16 tensors of shape `[2,Q,K]` or `[3,Q,K]` (offline 2BF16 requires compiled widths `D ∈ {2560, 3584, 5120, 6144, 7168}`). Set `rmsNormScale` to 1.0.
- `numSinkhornIters` supports 0 and 20. `sinkhornEps` must be finite and positive after conversion to FLOAT32, as must `rmsNormEps`, `hcNormEps`, and `hcPreEps`. The converted `hcPostScale` must be finite.
- Always supply `newResidualOut`, `newPostMixOut`, and `newCombResMixOut`. When supplying `shiftedPrevMixOptional`, also supply `newPrevMixOut` to receive the computed `pre_mix`. Otherwise, pass `nullptr` for both.
- `outputMode` supports 0, 1, and 2. For mode 0, supply `yOut` and pass `nullptr` for `yQuantOut` and `yScaleOut`. For mode 1, supply `yQuantOut` and `yScaleOut` and pass `nullptr` for `yOut`. For mode 2, supply all three of `yOut`, `yQuantOut`, and `yScaleOut`.
- Computation is deterministic by default. Batch consistency is not guaranteed by default and cannot be enabled via `aclrtSetSysParamOpt`.

## Examples

For the compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

This example supplies `rmsNorm0WeightOptional` to enable input normalization. Set `withMid` to `true` to enable intermediate normalization.

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_mega_mhc.h"

bool Check(int status, const char* step)
{
    if (status == 0) {
        return true;
    }
    std::cerr << step << " failed: " << status << std::endl;
    return false;
}

struct Resources {
    bool initialized = false;
    bool deviceSet = false;
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    std::vector<aclTensor*> tensors;
    std::vector<void*> buffers;

    ~Resources()
    {
        // Wait for the asynchronous task to complete before releasing the resources it references.
        if (stream != nullptr) {
            Check(aclrtSynchronizeStream(stream), "cleanup aclrtSynchronizeStream");
        }
        for (auto* tensor : tensors) {
            Check(aclDestroyTensor(tensor), "aclDestroyTensor");
        }
        for (auto* buffer : buffers) {
            Check(aclrtFree(buffer), "aclrtFree");
        }
        if (stream != nullptr) {
            Check(aclrtDestroyStream(stream), "aclrtDestroyStream");
        }
        if (deviceSet) {
            Check(aclrtResetDevice(deviceId), "aclrtResetDevice");
        }
        if (initialized) {
            Check(aclFinalize(), "aclFinalize");
        }
    }
};

// Initialize the inputs with 0 and 1. The FLOAT16 value 1 is encoded as 0x3c00.
aclTensor* CreateTensor(Resources& resources, const std::vector<int64_t>& shape, aclDataType dtype, bool ones = false,
                        bool identity = false)
{
    int64_t count = 1;
    for (auto dim : shape) {
        count *= dim;
    }
    const uint64_t bytes = count * (dtype == ACL_FLOAT16 ? sizeof(uint16_t) : sizeof(float));
    void* deviceData = nullptr;
    if (!Check(aclrtMalloc(&deviceData, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc")) {
        return nullptr;
    }
    resources.buffers.push_back(deviceData);
    std::vector<float> fp32(count, ones ? 1.0f : 0.0f);
    std::vector<uint16_t> fp16(count, ones ? 0x3c00 : 0);
    if (identity) {
        const int64_t n = shape.back();
        for (int64_t offset = 0; offset < count; offset += n * n) {
            for (int64_t head = 0; head < n; ++head) {
                fp32[offset + head * n + head] = 1.0f;
            }
        }
    }
    const void* hostData =
        dtype == ACL_FLOAT16 ? static_cast<const void*>(fp16.data()) : static_cast<const void*>(fp32.data());
    if (!Check(aclrtMemcpy(deviceData, bytes, hostData, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy")) {
        return nullptr;
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t axis = static_cast<int64_t>(shape.size()) - 2; axis >= 0; --axis) {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    aclTensor* tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                        shape.data(), shape.size(), deviceData);
    if (tensor != nullptr) {
        resources.tensors.push_back(tensor);
    }
    return tensor;
}

int Run()
{
    // Initialize the runtime environment, device, and Stream.
    Resources resources;
    if (!Check(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    resources.initialized = true;
    if (!Check(aclrtSetDevice(resources.deviceId), "aclrtSetDevice")) {
        return 1;
    }
    resources.deviceSet = true;
    if (!Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream")) {
        return 1;
    }

    const int64_t t = 16;
    const int64_t n = 4;
    const int64_t d = 4096;
    const int64_t q = n * n + 2 * n;
    const bool withMid = false;
    const int64_t opImplMode = 0;
    const double rmsNormEps = 1e-6;
    const double hcNormEps = 1e-6;
    const double hcPreEps = 1e-6;
    const int64_t hcMult = n;
    const double hcPostScale = 2.0;
    const double sinkhornEps = 1e-6;
    const int64_t numSinkhornIters = 0;
    const double rmsNormScale = 1.0;
    const int64_t outputMode = 0;

    // Create the input and output tensors.
    auto* x = CreateTensor(resources, {t, d}, ACL_FLOAT16, true);
    auto* residual = CreateTensor(resources, {t, n, d}, ACL_FLOAT16);
    auto* postMix = CreateTensor(resources, {t, n, 1}, ACL_FLOAT, true);
    auto* fn = CreateTensor(resources, {q, n * d}, ACL_FLOAT);
    auto* mixScales = CreateTensor(resources, {3}, ACL_FLOAT, true);
    auto* mixBases = CreateTensor(resources, {q}, ACL_FLOAT);
    auto* rmsNorm1Weight = CreateTensor(resources, {d}, ACL_FLOAT, true);
    auto* combResMixOptional = CreateTensor(resources, {t, n, n}, ACL_FLOAT, false, true);
    const aclTensor* shiftedPrevMixOptional = nullptr;
    auto* rmsNorm0WeightOptional = CreateTensor(resources, {d}, ACL_FLOAT, true);
    aclTensor* rmsNormMidWeightOptional = withMid ? CreateTensor(resources, {n * d}, ACL_FLOAT, true) : nullptr;
    auto* yOut = CreateTensor(resources, {t, d}, ACL_FLOAT16);
    auto* newPostMixOut = CreateTensor(resources, {t, n, 1}, ACL_FLOAT);
    auto* newCombResMixOut = CreateTensor(resources, {t, n, n}, ACL_FLOAT);
    auto* newResidualOut = CreateTensor(resources, {t, n, d}, ACL_FLOAT16);
    aclTensor* newPrevMixOut = nullptr;
    // outputMode=0 outputs the original-precision result. Pass in nullptr for the quantization output.
    aclTensor* yQuantOut = nullptr;
    aclTensor* yScaleOut = nullptr;
    if (x == nullptr || residual == nullptr || postMix == nullptr || fn == nullptr || mixScales == nullptr ||
        mixBases == nullptr || rmsNorm1Weight == nullptr || combResMixOptional == nullptr ||
        rmsNorm0WeightOptional == nullptr || (withMid && rmsNormMidWeightOptional == nullptr) || yOut == nullptr ||
        newPostMixOut == nullptr || newCombResMixOut == nullptr || newResidualOut == nullptr) {
        std::cerr << "CreateTensor failed" << std::endl;
        return 1;
    }

    // Obtain the workspace size and executor through the first-phase API.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    if (!Check(aclnnMegaMhcGetWorkspaceSize(x, residual, postMix, fn, mixScales, mixBases, rmsNorm1Weight,
                                            combResMixOptional, shiftedPrevMixOptional, rmsNorm0WeightOptional,
                                            rmsNormMidWeightOptional, rmsNormEps, hcNormEps, hcPreEps, opImplMode,
                                            hcMult, hcPostScale, sinkhornEps, numSinkhornIters, rmsNormScale,
                                            outputMode, newResidualOut, newPostMixOut, newCombResMixOut, newPrevMixOut,
                                            yOut, yQuantOut, yScaleOut, &workspaceSize, &executor),
               "aclnnMegaMhcGetWorkspaceSize")) {
        return 1;
    }
    void* workspace = nullptr;
    if (workspaceSize != 0) {
        if (!Check(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "workspace allocation")) {
            return 1;
        }
        resources.buffers.push_back(workspace);
    }
    // Execute the calculation through the second-phase API and wait for task completion.
    if (!Check(aclnnMegaMhc(workspace, workspaceSize, executor, resources.stream), "aclnnMegaMhc") ||
        !Check(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream")) {
        return 1;
    }
    std::cout << "MegaMhc completed: " << (withMid ? "with_mid" : "no_mid") << ", T=" << t << ", N=" << n << ", D=" << d
              << ", outputMode=" << outputMode << std::endl;
    return 0;
}

int main()
{
    return Run();
}
```
