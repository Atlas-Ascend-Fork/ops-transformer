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

- Description: MegaMhc fuses multi-phase RmsNorm, MhcPost, and MhcPre calculations. It supports optional input RmsNorm and intermediate RmsNorm, updates multi-branch residual states and Post/Res mixed coefficients, and performs weighted merge and normalization of each residual branch into the input of the next sublayer. The final result can return the original precision result or perform MXFP8 quantization according to the output mode. When an external Pre mixed coefficient is passed in, it also outputs the Pre coefficient of this calculation.

- Formula:

  The following formulas describe the operator function phase by phase in the calculation order of RmsNorm, MhcPost, MhcPre, and optional MXFP8 quantization. $B$ is the batch size, $S$ is the sequence length, $T=B\times S$ is the number of tokens after flattening, $N$ is the number of residual heads, and $D$ is the hidden dimension of each head. When the BS layout is used, the calculation follows the following formula. The T layout is equivalent to folding $B$ and $S$ into $T$. $\operatorname{FP32}$ indicates conversion to float32, and $\operatorname{Cast}_{dtype(x)}$ indicates conversion to the data type of input x.

  The last dimension in the coefficient subscript `[b,s,n,0]` corresponds to a single mixed coefficient. nullptr in the formula indicates that the corresponding optional Tensor is not passed in.

 <!-- markdownlint-disable MD029 -->
  1. Optionally execute the RmsNorm operator function to perform root mean square normalization on input x, abbreviated as the rms_norm_0 phase. Execute the following formula only when `rms_norm_0_weight` is non-empty. When empty, skip this phase and directly set $x\_1=x$.

     $$
     \begin{aligned}
     x\_fp32_{b,s,d} &= \operatorname{FP32}(x_{b,s,d}), \\
     inv\_rms\_0_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{D}\sum_{i=0}^{D-1}x\_fp32_{b,s,i}^{2}+rms\_norm\_eps\right), \\
     x\_1_{b,s,d} &= \operatorname{Cast}_{dtype(x)}\left(x\_fp32_{b,s,d}\cdot inv\_rms\_0_{b,s}\cdot rms\_norm\_0\_weight_d\right).
     \end{aligned}
     $$

  2. Execute the MhcPost operator function to fuse `x_1` of the previous phase with the mapped residual, abbreviated as the mhc_post phase.

     $$
     \begin{aligned}
     term1_{b,s,n,d} &= \operatorname{FP32}(post\_mix_{b,s,n,0})\cdot \operatorname{FP32}(x\_1_{b,s,d}), \\
     term2_{b,s,n,d} &= \sum_{j=0}^{N-1}\operatorname{FP32}(comb\_res\_mix_{b,s,j,n})\cdot \operatorname{FP32}(residual_{b,s,j,d}), \\
     x\_2_{b,s,n,d} &= \operatorname{Cast}_{dtype(x)}\left(term1_{b,s,n,d}+term2_{b,s,n,d}\right).
     \end{aligned}
     $$

     $j$ is the reduction head, and $n$ is the output head. The current version requires `comb_res_mix` to be non-empty.

  3. Optionally execute the RmsNorm operator function to perform root mean square normalization on the fused complete residual row, abbreviated as the rms_norm_mid phase.

     When `rms_norm_mid_weight` is non-empty:

     $$
     \begin{aligned}
     x\_2\_flat &= \operatorname{reshape}(\operatorname{FP32}(x\_2),[B,S,N\cdot D]), \\
     inv\_rms\_mid_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{N D}\sum_{k=0}^{ND-1}x\_2\_flat_{b,s,k}^{2}+rms\_norm\_eps\right), \\
     x\_2_{b,s,n,d} &= \operatorname{Cast}_{dtype(x)}\left(\operatorname{reshape}\left(x\_2\_flat\cdot inv\_rms\_mid\cdot rms\_norm\_mid\_weight,[B,S,N,D]\right)_{b,s,n,d}\right).
     \end{aligned}
     $$

     When `rms_norm_mid_weight` is empty, skip this phase, and `x_2` maintains the output of the output fusion phase of the MhcPost operator. Regardless of whether this phase is executed, save:

     $$
     new\_residual=x\_2.
     $$

  4. Execute the MhcPre operator function to calculate mixed coefficients and perform weighted merge of each residual branch, abbreviated as the mhc_pre phase.

     $$
     \begin{aligned}
     x\_2\_rs &= \operatorname{reshape}(\operatorname{FP32}(x\_2),[B,S,N\cdot D]), \\
     inv\_rms\_pre_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{N D}\sum_{k=0}^{ND-1}x\_2\_rs_{b,s,k}^{2}+hc\_norm\_eps\right), \\
     proj\_w &= fn^{T}, \\
     x\_hat &= (x\_2\_rs\cdot proj\_w)\cdot inv\_rms\_pre.
     \end{aligned}
     $$

     First execute matrix multiplication $x\_2\_rs\cdot proj\_w$, then multiply by $inv\_rms\_pre$ to generate the mixed coefficient of this calculation. This RMS scaling does not change `x_2` used by the subsequent weighted merge. Split according to `[N,N,N*N]`:

     $$
     (x\_pre,x\_post,x\_comb)=\operatorname{split}(x\_hat,[N,N,N^2]),
     $$

     $$
     (bias\_pre,bias\_post,bias\_res)=\operatorname{split}(mix\_bases,[N,N,N^2]).
     $$

     The coefficient generation phase of the Pre, Post, and Res branches of the MhcPre operator is calculated as follows:

     $$
     \begin{aligned}
     pre\_mix_{b,s,n,0} &= \operatorname{sigmoid}(mix\_scales_0\cdot x\_pre_{b,s,n}+bias\_pre_n)+hc\_pre\_eps, \\
     new\_post\_mix_{b,s,n,0} &= hc\_post\_scale\cdot\operatorname{sigmoid}(mix\_scales_1\cdot x\_post_{b,s,n}+bias\_post_n), \\
     x\_comb &= \operatorname{reshape}(x\_comb,[B,S,N,N]), \\
     bias\_res &= \operatorname{reshape}(bias\_res,[N,N]), \\
     comb\_logits_{b,s,i,j} &= mix\_scales_2\cdot x\_comb_{b,s,i,j}+bias\_res_{i,j}.
     \end{aligned}
     $$

     `pre_mix` is the mixed coefficient of this MhcPre calculation. When `shifted_prev_mix` is non-empty, return the `pre_mix` of this calculation through `new_prev_mix`. When empty, do not output `new_prev_mix`. This output is not passed back to the external `shifted_prev_mix`. In the formula, new_post_mix is the new coefficient of the Post branch coefficient generation phase of the MhcPre operator, and comb_logits is the new logits of the Res branch coefficient generation phase of the MhcPre operator. Neither overwrites the inputs post_mix and comb_res_mix. bias_res is restored from a one-dimensional bias of length N² to [N,N] in row-major order, then added element-wise to the result of the Res branch projection phase of the MhcPre operator.

     When `shifted_prev_mix` is empty, use the `pre_mix` of this calculation. When non-empty, use the passed-in value instead of `pre_mix`. Multiply the selected coefficient by `x_2` and sum along the head dimension:

     $$
     \begin{aligned}
     w &= \begin{cases}pre\_mix, & shifted\_prev\_mix=\mathrm{nullptr},\\shifted\_prev\_mix, & shifted\_prev\_mix\neq\mathrm{nullptr},\end{cases} \\
     h\_in_{b,s,d} &= \operatorname{Cast}_{dtype(x)}\left(\sum_{n=0}^{N-1}w_{b,s,n,0}\cdot\operatorname{FP32}(x\_2_{b,s,n,d})\right).
     \end{aligned}
     $$

     The passed-in `shifted_prev_mix` no longer goes through the Sigmoid and `hc_pre_eps` processing of the above Pre branch. It only replaces the `pre_mix` used for weighted merge and does not change the generation of the Post and Res branch coefficients. The merged result `h_in` still executes `rms_norm_1` in phase 5.

     Sinkhorn normalization stage of the Res branch of the MhcPre operator

     Let $L=num\_sinkhorn\_iters$. The current version supports $L=0$ or $L=20$. When $L=0$, directly return the logits of the Res branch coefficient generation phase of the MhcPre operator, without performing exponential transform or Sinkhorn normalization:

     $$
     new\_comb\_res\_mix=comb\_logits.
     $$

     When $L=20$, execute 20 Sinkhorn iterations without dynamic convergence determination or early exit. For each token, the $N\times N$ matrix is calculated independently. In the first iteration, first execute softmax along the last dimension, then execute column normalization:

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

     Here $i$ is the row index and $j$ is the column index. The currently supported non-zero iteration count is 20. `sinkhorn_eps` is used only for the above Sinkhorn calculation and is independent of `hc_pre_eps` of the Pre branch Sigmoid stage and `hc_norm_eps` of the root mean square normalization stage of the MhcPre operator.

  5. Execute the RmsNorm operator function to perform root mean square normalization on the weighted merge result, obtaining a result consistent with the type of x, abbreviated as the rms_norm_1 phase.

     $$
     \begin{aligned}
     h\_in\_rms_{b,s} &= \operatorname{rsqrt}\left(\frac{1}{D}\sum_{i=0}^{D-1}\operatorname{FP32}(h\_in_{b,s,i})^{2}+rms\_norm\_eps\right), \\
     h\_in\_f32_{b,s,d} &= \operatorname{FP32}(h\_in_{b,s,d})\cdot h\_in\_rms_{b,s}\cdot \operatorname{FP32}(rms\_norm\_1\_weight_d)\cdot rms\_norm\_scale, \\
     y\_rms &= \operatorname{Cast}_{dtype(x)}(h\_in\_f32).
     \end{aligned}
     $$

     $y\_rms$ is the original precision normalization result, used as the input of phase 6.

  6. Select the output form according to `outputMode`, abbreviated as the output phase. This mode does not change the preceding residual update and mixed coefficient calculation.

     When `outputMode=0`, return the original precision result:

     $$
     y=y\_rms.
     $$

     When `outputMode=1`, perform dynamic MX quantization along the D axis on $y\_rms$ that has been converted to `dtype(x)` in phase 5, and return the quantization result `y_quant` and the quantization scale `y_scale`. The quantization method is fixed to OCP, the target type is FLOAT8_E4M3FN, and the rounding method is `rint`.

     Group the $y\_rms$ of each token along the last axis by $k=32$ continuous elements. One group of input $\{V_i\}_{i=1}^{k}$ is quantized to $\{mxscale,\{P_i\}_{i=1}^{k}\}$. For a group whose maximum absolute value is non-zero, finite, and does not touch the scale encoding boundary, the shared exponent and quantization scale are calculated as follows:

     $$
     shared\_exp=\left\lfloor\log_2\left(\max_{1\leq i\leq k}|V_i|\right)\right\rfloor-emax,
     $$

     $$
     mxscale=2^{shared\_exp}.
     $$

     $emax$ is the exponent of the maximum normal number of the target type. FLOAT8_E4M3FN corresponds to $emax=8$. Each element in the group is divided by the shared $mxscale$, then rounded by `rint` and saturated-converted to the target type:

     $$
     P_i=\operatorname{cast\_to\_dst\_type}\left(\frac{V_i}{mxscale},\mathrm{rint}\right),\qquad i=1,\ldots,k.
     $$

     The $P_i$ of each group is composed in the original order into `y_quant`, and the $mxscale$ of each group is encoded as FLOAT8_E8M0 and stored in `y_scale`. All-zero groups and scale exponent boundaries are processed according to the OCP quantization rules. When the quantization input group contains NaN, +Inf, or -Inf, the `y_scale` of that group is encoded as `0xff`. In the default floating-point conversion mode, the `y_quant` elements of that group are all 0. When the last group has fewer than 32 elements, pad with 0, and the quantization result retains only the valid D elements. The scales of two adjacent groups are stored pairwise, and the extra scale slots are filled with encoding 0. See Parameters for the shape of each output.
 <!-- markdownlint-enable MD029 -->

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

  N=`hcMult`, Q=N*(N+2), K=N*D. All variables in the table correspond to the formulas in Function.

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
    <td>Does not support empty tensor.</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[Q,K]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>mixScales (const aclTensor*)</td>
    <td>Input</td>
    <td>Scaling coefficients of the three paths of the projection phase of the MhcPre operator, corresponding to mix_scales in the formula. They correspond to Pre, Post, and Res in sequence.</td>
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
    <td>Per-channel weight of the rms_norm_1 phase of the RmsNorm operator, corresponding to rms_norm_1_weight in the formula.</td>
    <td>Does not support empty tensor.</td>
    <td>FLOAT32</td>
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
    <td>-</td>
  </tr>
  <tr>
    <td>rmsNorm0WeightOptional (const aclTensor*)</td>
    <td>Optional input</td>
    <td>Per-channel weight of the rms_norm_0 phase of the RmsNorm operator, corresponding to rms_norm_0_weight in the formula.</td>
    <td>When nullptr, skip the rms_norm_0 phase and pass x directly to MhcPost. When non-empty, empty tensor is not supported.</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>rmsNormMidWeightOptional (const aclTensor*)</td>
    <td>Optional input</td>
    <td>Per-channel weight of the rms_norm_mid phase of the RmsNorm operator, corresponding to rms_norm_mid_weight in the formula.</td>
    <td>When nullptr, skip the rms_norm_mid phase of the RmsNorm operator. When non-empty, empty tensor is not supported.</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>[K]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>rmsNormEps (double)</td>
    <td>Input</td>
    <td>Stability term of the rms_norm_0, rms_norm_mid, and rms_norm_1 phases of the RmsNorm operator, corresponding to rms_norm_eps in the formula.</td>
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
    <td>0: FLOAT32 calculation. 1: HF32 calculation. 2 (3BF16) is a reserved value and is not supported in this version.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>hcMult (int64_t)</td>
    <td>Input</td>
    <td>Corresponds to N in the formula. It must be consistent with the head dimension of residual.</td>
    <td>This version only supports 4.</td>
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
    <td>The epsilon of Sinkhorn normalization.</td>
    <td>After conversion to FLOAT32, it must be finite and greater than 0. The default value is 1e-6.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>numSinkhornIters (int64_t)</td>
    <td>Input</td>
    <td>Sinkhorn iteration count.</td>
    <td>The default value is 0. This version only supports 0 or 20. When the value is 0, Sinkhorn iteration is not executed and logits are output directly. When the value is 20, 20 Sinkhorn iterations are executed and the normalization result is output.</td>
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
    <td>Specifies the output mode. 0: outputs only the original-precision result yOut. 1: outputs only the MXFP8 quantization result yQuantOut and the quantization scale yScaleOut.</td>
    <td>This version only supports 0 and 1. 2 (outputs both quantized and non-quantized results) is a reserved value. Other values are invalid.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>newResidualOut (aclTensor*)</td>
    <td>Output</td>
    <td>Updated multi-head residual, corresponding to new_residual in the formula.</td>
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
    <td>New coefficient of the Res branch coefficient generation phase of the MhcPre operator, corresponding to new_comb_res_mix in the formula. When numSinkhornIters is 0, comb_logits is output. When it is 20, the normalization result after 20 Sinkhorn iterations is output.</td>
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
    <td>-</td>
  </tr>
  <tr>
    <td>yOut (aclTensor*)</td>
    <td>Optional output</td>
    <td>The original precision result after the rms_norm_1 phase of the RmsNorm operator computes and applies the magnification, corresponding to y in the formula.</td>
    <td>When outputMode=0, must provide a non-empty Tensor; when outputMode=1, must be nullptr.</td>
    <td>Same as x</td>
    <td>ND</td>
    <td>[B,S,D] or [T,D]</td>
    <td>√</td>
  </tr>
  <tr>
    <td>yQuantOut (aclTensor*)</td>
    <td>Optional output</td>
    <td>The MXFP8 E4M3FN quantization result, corresponding to y_quant in the formula, composed of each group P_i in the original order.</td>
    <td>When outputMode=1, must provide a non-empty Tensor; when outputMode=0, must be nullptr.</td>
    <td>FLOAT8_E4M3FN</td>
    <td>ND</td>
    <td>[B,S,D] or [T,D]</td>
    <td>-</td>
  </tr>
  <tr>
    <td>yScaleOut (aclTensor*)</td>
    <td>Optional output</td>
    <td>The E8M0 encoding of the quantization scale mxscale for each 32-element group, corresponding to y_scale in the formula; the scales of two adjacent groups are stored pairwise.</td>
    <td>When outputMode=1, must provide a non-empty Tensor; when outputMode=0, must be nullptr.</td>
    <td>FLOAT8_E8M0</td>
    <td>ND</td>
    <td>[B,S,ceil(D/64),2] or [T,ceil(D/64),2]</td>
    <td>-</td>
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
    <td>A null pointer exists in the seven required inputs, combResMixOptional, the three required outputs, workspaceSize, or executor; when outputMode=0, yOut is a null pointer, or when outputMode=1, yQuantOut or yScaleOut is a null pointer; when shiftedPrevMixOptional is non-empty, newPrevMixOut is a null pointer.</td>
  </tr>
  <tr>
    <td>ACLNN_ERR_PARAM_INVALID</td>
    <td>161002</td>
    <td>The data type, format, shape, or output layout does not meet the parameter specification; the last dimension of the coefficient is not 1; hcMult is not 4; opImplMode is not 0 or 1; numSinkhornIters is not 0 or 20; sinkhornEps is non-finite or not greater than 0 after conversion to FLOAT32; the epsilon involved in the calculation is non-finite or not greater than 0 after conversion to FLOAT32; hcPostScale is non-finite after conversion to FLOAT32; the reserved parameter rmsNormScale is not 1.0; outputMode is not 0 or 1 (2 is a reserved value); the output pointer combination does not match outputMode; when shiftedPrevMixOptional is empty, newPrevMixOut is non-empty.</td>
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

- Deterministic computation: aclnnMegaMhc defaults to a deterministic implementation.
- Batch consistency: it defaults to a non-Batch-consistency implementation and does not support enabling Batch consistency through aclrtSetSysParamOpt.
- It supports forward computation in inference use cases and does not support backward gradient for now.
- All inputs are on the same device. Tensors with a leading dimension use the same BS or T layout. Broadcasting is not supported.
- T, B, and S must be positive integers. T or B*S must not exceed UINT32_MAX.
- N=4, Q=24, K=4D. D ranges from 16 to 16384 and is a multiple of 16.
- outputMode supports only 0 and 1. In mode 0, yOut must be non-empty, and yQuantOut and yScaleOut must be nullptr. In mode 1, yOut must be nullptr, and yQuantOut and yScaleOut must be non-empty. Mode 2 is a reserved value.

## Examples

For the compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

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
    auto* x = CreateTensor(resources, {t, d}, ACL_FLOAT16);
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
              << std::endl;
    return 0;
}

int main()
{
    return Run();
}
```
