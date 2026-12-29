# aclnnMhcPreSinkhornBackwardV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:46:57.562Z pushedAt=2026-11-25T07:56:02.234Z nl=2 -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Not supported
<!-- end id7 -->

## Function

- **Description**: aclnnMhcPreSinkhornBackwardV2 is the backward API of [aclnnMhcPreSinkhornV2](../../mhc_pre_sinkhorn/docs/aclnnMhcPreSinkhornV2_en.md). It computes the corresponding gradient backward propagation.

  - **Cube computation mode**: This API uses the HF32 computation mode in Cube by default (consistent with the behavior before the premix capability was merged).
    <!-- npu="A3,910b" id8 -->
    - <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: Controlled via the optional attribute `enableHf32` (passed in through the V2 API, default true). When false is passed in, it switches to the FP32 computation mode.
    <!-- end id8 -->
    <!-- npu="950" id9 -->
    - <term>Ascend 950PR&950DT products</term>: Supports switching the Cube computation mode via the optional attribute `enableHf32`. The default value is `true`, which uses HF32 computation. When `false` is passed in, the FP32 computation mode is used.
    <!-- end id9 -->

- **Formula**:

  - **Part 1 computes H_res_grad**: Let the current gradient be $\mathbf{{grad}_{\text{curr}} = {gradHRes}}$ (`gradHRes` is an input parameter, i.e., the gradient of the forward output `hRes`). A total of $numIters$ (the number of Sinkhorn iterations, corresponding to `sk_iter_count`, currently only 20 is supported) iterations are performed.

    - **First ${numIters} - 1$ iterations**: For iteration index $i = {numIters} - 1, {numIters} - 2, \dots, 1$, execute in sequence, where $sumOut$ (corresponding input parameter `sumOut`) is the intermediate sum result saved in the forward computation of the Sinkhorn transform, $normOut$ (corresponding input parameter `normOut`) is the intermediate norm result saved in the forward computation of the Sinkhorn transform, and ${dotProd}_k$ is the dot product computation result of the $k$-th iteration (intermediate variable):

     $$
      \begin{aligned}
        {dotProd}_{2i+1} &= \sum_{\dim=-2,\text{keepdim}=\text{True}} \left( {grad}_{\text{curr}} \cdot {normOut}_{2i+1} \right) \\
              \\
        {grad}_{\text{curr}} &\gets \frac{{grad}_{\text{curr}} - {dotProd}_{2i+1}}{{sumOut}_{2i+1}}, \\
        \\
        {dotProd}_{2i} &= \sum_{\dim=-1,\text{keepdim}=\text{True}} \left( {grad}_{\text{curr}} \cdot {normOut}_{2i} \right), \\
        \\
        {grad}_{\text{curr}} &\gets \frac{{grad}_{\text{curr}} - {dotProd}_{2i}}{{sumOut}_{2i}}, \\
      \end{aligned}
      $$

    - **Last iteration**:

      $$
      \begin{aligned}
        {dotProd}_{1} &= \sum_{\dim=-2,\text{keepdim}=\text{True}} \left( {grad}_{\text{curr}} \cdot {normOut}_{1} \right), \\
        \\
        {grad}_{\text{curr}} &\gets \frac{{grad}_{\text{curr}} - {dotProd}_{1}}{{sumOut}_{1}}, \\
        \\
        {dotProd}_{0} &= \sum_{\dim=-1,\text{keepdim}=\text{True}} \left( {grad}_{\text{curr}} \cdot {normOut}_{0} \right), \\
        \\
        {HResGrad} &\gets \left( {grad}_{\text{curr}} - {dotProd}_{0} \right) \cdot {normOut}_{0}, \\
      \end{aligned}
      $$

  - **Input**: ${gradHin} \in [B, S, C]$ (`gradHin` is an input parameter, i.e., the gradient of the forward output `hIn`)

  - **Combined output gradient computation**:

    - **Forward formula**: Here $x$ is the input parameter (forward input x), and $N$ is the size of the N dimension in the input Tensor. It is divided into two sets depending on whether the optional input preMix is passed in:

      - **preMix not passed in**: The weighting coefficient uses the intermediate result h_pre saved in the forward pass ($hPre$ is an input parameter):

        $$
        {HIn} = \sum_{i=1}^{N} {x}[B, S, i, :] \cdot {hPre}[B, S, i]
        $$

      - **preMix passed in**: The weighting coefficient uses the optional input preMix ($preMix$ is an input parameter, usually filled with the previous round's output hPre). Intermediate variables such as $hPre$ are still computed normally according to the forward formula:

        $$
        {HIn} = \sum_{i=1}^{N} {x}[B, S, i, :] \cdot {preMix}[B, S, i]
        $$

    - **Backward formula**: Divided into two sets depending on whether preMix is passed in:

      - **preMix not passed in**: $HPreGrad$ is the pre branch gradient $dPre$:

        $$
        \begin{aligned}
        {HPreGrad} &= \text{Reduce}\left({gradHin}.\text{unsqueeze}(-2) \odot {x}, \text{dim}=-1\right) \quad ([B,S,N]) \\
        {dPre} &= {HPreGrad} \\
        {xGradVec3} &= {gradHin} \times {hPre} \quad ([B,S,N,C])
        \end{aligned}
        $$

      - **preMix passed in**: $dPre$ is instead provided by the optional input $gradPre$, and the computation result of $HPreGrad$ serves as the optional output $gradPreMix$ (the gradient of preMix):

        $$
        \begin{aligned}
        {gradPreMix} &= \text{Reduce}\left({gradHin}.\text{unsqueeze}(-2) \odot {x}, \text{dim}=-1\right) \quad ([B,S,N]) \\
        {dPre} &= {gradPre} \\
        {xGradVec3} &= {gradHin} \times {preMix} \quad ([B,S,N,C])
        \end{aligned}
        $$

      Here $dPre$ enters the subsequent sigmoid backward propagation chain.

  - **Gated activation layer gradient computation**:

    - **Sigmoid gated backward (H_pre)**:

      - Forward formula:

        $$
        {hPre} = \text{Sigmoid}({alphaPre} \cdot {hPre1} + {biasPre}) + {hcEps}
        $$

        Here $alphaPre$ is the first element of the input parameter `alpha` (corresponding to the scaling coefficient of H_pre), $biasPre$ is the first N elements of the input parameter `bias`, and $hcEps$ is the input parameter `hcEps` (numerical stability parameter).

      - Backward computation:

        $$
        \begin{aligned}
        {s} &= {hPre} - {hcEps} \\
        {HPre2Grad} &= {dPre} \odot {s} \odot (1 - {s}) \\
        {HPre1Grad} &= {HPre2Grad} \cdot {alphaPre} \\
        {alphaPreGrad} &= \sum_{b,s,n}^{B,S,N} \left({HPre2Grad} \cdot {hPre1}\right) \\
        {biasPreGrad} &= \sum_{b,s}^{B,S} {HPre2Grad} \quad ([N])
        \end{aligned}
        $$

    - **Sigmoid gated backward (H_post)**:

      - Forward formula:

        $$
        {hPost} = \text{Sigmoid}({alphaPost} \cdot {hPost1} + {biasPost}) \times 2
        $$

        Here $alphaPost$ is the second element of the input parameter `alpha`, and $biasPost$ is the middle N elements of the input parameter `bias`.

      - Backward computation:

        $$
        \begin{aligned}
        {HPost2Grad} &= {gradHPost} \odot \left({hPost} \cdot \left(1 - \frac{{hPost}}{2}\right)\right) \\
        {HPost1Grad} &= {HPost2Grad} \cdot {alphaPost} \\
        {alphaPostGrad} &= \sum_{b,s,n}^{B,S,N} \left({HPost2Grad} \cdot {hPost1}\right) \\
        {biasPostGrad} &= \sum_{b,s}^{B,S} {HPost2Grad} \quad ([N])
        \end{aligned}
        $$

        Here $gradHPost$ is an input parameter (the gradient of the output `h_post`).

    - **Residual Connection Backward (H_res)**:

      - Forward formula:

        $$
        {hRes} = {alphaRes} \cdot {hRes1} + {biasRes}
        $$

        Here $alphaRes$ is the third element of the input parameter `alpha`, and $biasRes$ is the last $N^2$ elements of the input parameter `bias`.

      - Backward computation:

        $$
        \begin{aligned}
        {HRes2Grad} &= {HResGrad} \cdot {alphaRes} \quad ([B,S,N,N]) \\
        {alphaResGrad} &= \sum_{b,s,i,j}^{B,S,N,N} \left({HResGrad} \cdot {hRes2}\right) \\
        {biasResGrad} &= \sum_{b,s}^{B,S} {HResGrad} \quad ([N,N]) \\
        {HRes1Grad} &= \text{Reshape}({HRes2Grad}) \quad ([B,S,N^2])
        \end{aligned}
        $$

  - **RMS Normalization Fusion Backward**:

    - **RMSNorm Fusion Backward**:

      - Forward formula:

        $$
        {hMixTmp} = {hMix} \cdot {invRms}
        $$

        Here $hMix$ is the linear projection layer output, and $invRms$ is an input parameter (the intermediate result inv_rms saved in the forward pass).

      - Backward computation:

        $$
        \begin{aligned}
        {hMixTmpGrad} &= \text{Concat}({HPre1Grad}, {HPost1Grad}, {HRes1Grad}) \quad ([B,S,2N+N^2]) \\
        {hMixGrad} &= {hMixTmpGrad} \cdot {invRms} \\
        {invRmsGrad} &= \sum_{\text{last\_dim}} \left({hMixTmpGrad} \cdot {hMix}\right) \quad ([B,S,1])
        \end{aligned}
        $$

  - **Linear projection layer gradient computation**:

    - **Matrix multiplication backward**:

      - Forward formula:

        $$
        {hMix} = {xRs} @ {phi}^T
        $$

        $$
        {xRs} = {x} \cdot {gamma}
        $$

        Here $phi$ is an input parameter (forward parameter phi), and $gamma$ is the scaling parameter of RMS normalization (computed from the input $x$).

      - Backward computation:

        $$
        \begin{aligned}
        {xRsGrad} &= {hMixGrad} @ {phi} \quad ([B,S,N \cdot C]) \\
        {X} &= \text{Reshape}({xRs}, [B \cdot S, N \cdot C]) \\
        {G} &= \text{Reshape}({hMixGrad}, [B \cdot S, 2N+N^2]) \\
        {phiGrad} &= {G}^T @ {X} \quad ([2N+N^2, N \cdot C])
        \end{aligned}
        $$

    - **Feature scaling backward**:

      - Forward formula:

        $$
        {xRs} = {x} \cdot {gamma}
        $$

      - Backward computation:

        $$
        \begin{aligned}
        {xGradMm} &= {xRsGrad} \cdot {gamma} \\
        {gammaGrad} &= \sum_{b=1}^{B}\sum_{s=1}^{S} ({x} \cdot {xRsGrad}) \quad ([N,C])
        \end{aligned}
        $$

  - **RMS normalization gradient computation**:

    - Forward formula:

      $$
      {invRms} = \frac{1}{\sqrt{\frac{1}{n}\sum_{i=1}^{n}{x}_i^2 + {eps}}}, \quad where \ n = N \times C
      $$

      Here $eps$ is the numerical stability parameter of RMS normalization.

    - Backward computation:

      $$
      \begin{aligned}
      {xRsGradInv} &= - \left(\frac{{invRmsGrad} \cdot {invRms}^3}{N \times C}\right) \cdot {xRs} \\
      {xRsGrad} &= {xGradMm} + {xRsGradInv} \\
      {xGradVec1} &= \text{Reshape}({xRsGrad}, [B,S,N,C]) \\
      {xGrad} &= {xGradVec3} + {xGradVec1}
      \end{aligned}
      $$

  - **Symbol Description**:

    | Symbol | Meaning |
    |------|------|
    | $\mathbf{{grad}_{\text{curr}}}$ | Current gradient (intermediate variable in iterations). |
    | ${sumOut}_k$ | Sum result of the $k$-th iteration (corresponding input parameter `sumOut`) |
    | ${normOut}_k$ | Norm result of the $k$-th iteration (corresponding input parameter `normOut`) |
    | ${dotProd}_k$ | Dot product computation result of the $k$-th iteration (intermediate variable) |
    | $gradHin$ | Gradient of output `h_in` (input parameter). |
    | $gradHPost$ | Gradient of output `h_post` (input parameter). |
    | $gradHRes$ | Gradient of output `h_res` (input parameter). |
    | $x$ | Forward input x (input parameter). |
    | $hPre$ | Forward saved intermediate result h_pre (input parameter). |
    | $hMix$ | Output of the linear projection layer (intermediate variable). |
    | $hMixTmp$ | Output after RMS normalization (intermediate variable). |
    | $invRms$ | Forward saved intermediate result inv_rms (input parameter). |
    | $phi$ | Forward parameter phi (input parameter). |
    | $alpha$ | Forward parameter alpha (input parameter, containing 3 elements corresponding to the scaling coefficients of H_pre, H_post, and H_res, respectively). |
    | $bias$ | Forward parameter bias (input parameter, containing 2N+N^2 elements). |
    | $hcEps$ | Numerical stability parameter (input parameter). |
    | $B, S, N, C$ | Batch size, sequence length, number of experts, and feature dimension, respectively. In TND (3D) format, B×S is merged into a single dimension T |
    | $\cdot$ | Dot product (inner product) or element-wise multiplication. |
    | $\odot$ | Element-wise multiplication. |
    | $\sum_{\dim=d,\text{keepdim}=\text{True}}$ | Sums along the specified dimension and keeps the dimension. |
    | $preMix$ | Optional input, premix weighting coefficient (usually filled with the previous round's output hPre) |
    | $gradPre$ | Optional input, gradient of pre on the backward chain |
    | $gradPreMix$ | Optional output, gradient of preMix |
    | $dPre$ | Gradient of the pre branch (intermediate variable). Under v1 it is $HPreGrad$, and under v2 it is $gradPre$ |

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnMhcPreSinkhornBackwardV2GetWorkspaceSize" API to obtain the workspace size required for computation and the executor that includes the operator computation flow, and then call the "aclnnMhcPreSinkhornBackwardV2" API to execute the computation.

```cpp
aclnnStatus aclnnMhcPreSinkhornBackwardV2GetWorkspaceSize(
    const aclTensor  *gradHin,
    const aclTensor  *gradHPost,
    const aclTensor  *gradHRes,
    const aclTensor  *x,
    const aclTensor  *phi,
    const aclTensor  *alpha,
    const aclTensor  *bias,
    const aclTensor  *hPre,
    const aclTensor  *hcBeforeNorm,
    const aclTensor  *invRms,
    const aclTensor  *sumOut,
    const aclTensor  *normOut,
    const aclTensor  *preMix,
    const aclTensor  *gradPre,
    double            hcEps,
    bool              enableHf32,
    const aclTensor  *gradX,
    const aclTensor  *gradPhi,
    const aclTensor  *gradAlpha,
    const aclTensor  *gradBias,
    const aclTensor  *gradPreMix,
    uint64_t         *workspaceSize,
    aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnMhcPreSinkhornBackwardV2(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    aclrtStream       stream)
```

## aclnnMhcPreSinkhornBackwardV2GetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1550px">
  <colgroup>
  <col style="width: 265px">
  <col style="width: 120px">
  <col style="width: 223px">
  <col style="width: 391px">
  <col style="width: 181px">
  <col style="width: 111px">
  <col style="width: 126px">
  <col style="width: 145px">
  </colgroup>
  <thead>
  <tr>
    <th>Parameter</th>
    <th>Input/Output</th>
    <th>Description</th>
    <th>Instruction</th>
    <th>Data Type</th>
    <th>Data Format</th>
    <th>Dimension (shape)</th>
    <th>Non-contiguous Tensor</th>
  </tr></thead>
  <tbody>
  <tr>
    <td>gradHin (const aclTensor *)</td>
    <td>Input</td>
    <td>Gradient of the forward output hin.</td>
    <td><ul><li>Supports null Tensor.</li><li>shape supports (B,S,C) and (T,C).</li></ul></td>
    <td>FLOAT16, BFLOAT16</td>
    <td>ND</td>
    <td>2-3</td>
    <td>√</td>
  </tr>
  <tr>
    <td>gradHPost (const aclTensor *)</td>
    <td>Input</td>
    <td>Gradient of the forward output hPost.</td>
    <td><ul><li>Supports null Tensor.</li><li>shape supports (B,S,N) and (T,N).</li></ul></td>
    <td>FLOAT32 </td>
    <td>ND</td>
    <td>2-3</td>
    <td>√</td>
  </tr>
  <tr>
    <td>gradHRes (const aclTensor *)</td>
    <td>Input</td>
    <td>Gradient of the forward output hRes.</td>
    <td><ul><li>Supports null Tensor.</li><li>shape supports (B,S,N*N), (B,S,N,N), (T,N*N), and (T,N,N).</li></ul></td>
    <td>FLOAT32 </td>
    <td>ND</td>
    <td>2-4</td>
    <td>√</td>
  </tr>
  <tr>
    <td>x (const aclTensor *)</td>
    <td>Input</td>
    <td>Forward input x.</td>
    <td><ul><li>Supports null Tensor.</li><li>shape supports (B,S,N,C) and (T,N,C).</li></ul></td>
    <td>FLOAT16, BFLOAT16</td>
    <td>ND</td>
    <td>3-4</td>
    <td>√</td>
  </tr>
  <tr>
    <td>phi (const aclTensor *)</td>
    <td>Input</td>
    <td>Forward parameter phi.</td>
    <td><ul><li>Null not supported.</li><li>shape supports (2N+N^2, N*C).</li></ul></td>
    <td>FLOAT32 </td>
    <td>ND</td>
    <td>2</td>
    <td>√</td>
  </tr>
  <tr>
    <td>alpha (const aclTensor *)</td>
    <td>Input</td>
    <td>Forward parameter alpha.</td>
    <td><ul><li>Null not supported.</li><li>shape supports (3).</li></ul></td>
    <td>FLOAT32 </td>
    <td>ND</td>
    <td>1</td>
    <td>√</td>
  </tr>
  <tr>
    <td>bias (const aclTensor *)</td>
    <td>Input</td>
    <td>Forward parameter bias.</td>
    <td><ul><li>Null not supported.</li><li>shape supports (2N+N^2).</li></ul></td>
    <td>FLOAT32 </td>
    <td>ND</td>
    <td>1</td>
    <td>√</td>
  </tr>
  <tr>
    <td>hPre (const aclTensor *)</td>
    <td>Input</td>
    <td>Intermediate result hPre saved in the forward pass.</td>
    <td><ul><li>Supports null Tensor.</li><li>shape supports (B,S,N) and (T,N).</li></ul></td>
    <td>FLOAT32 </td>
    <td>ND</td>
    <td>2-3</td>
    <td>√</td>
  </tr>
  <tr>
    <td>hcBeforeNorm (const aclTensor *)</td>
    <td>Input</td>
    <td>Intermediate result hcBeforeNorm saved in the forward pass.</td>
    <td><ul><li>Supports null Tensor.</li><li>shape supports (B,S,N*N+2*N) and (T,N*N+2*N).</li></ul></td>
    <td>FLOAT32 </td>
    <td>ND</td>
    <td>2-3</td>
    <td>√</td>
  </tr>
  <tr>
    <td>invRms (const aclTensor *)</td>
    <td>Input</td>
    <td>Intermediate result invRms saved in the forward pass.</td>
    <td><ul><li>Supports null Tensor.</li><li>shape supports (B,S,1) and (T,1).</li></ul></td>
    <td>FLOAT32 </td>
    <td>ND</td>
    <td>2-3</td>
    <td>√</td>
  </tr>
  <tr>
    <td>sumOut (const aclTensor *)</td>
    <td>Input</td>
    <td>Intermediate sum result saved in the forward computation of the Sinkhorn transform.</td>
    <td><ul><li>Supports null Tensor.</li><li>shape supports (2*sk_iter_count,B,S,N) and (2*sk_iter_count,T,N).</li></ul></td>
    <td>FLOAT32 </td>
    <td>ND</td>
    <td>3-4</td>
    <td>√</td>
  </tr>
  <tr>
    <td>normOut (const aclTensor *)</td>
    <td>Input</td>
    <td>Intermediate norm result saved in the forward computation of the Sinkhorn transform.</td>
    <td><ul><li>Supports null Tensor.</li><li>shape supports (2*sk_iter_count,B,S,N,N) and (2*sk_iter_count,T,N,N).</li></ul></td>
    <td>FLOAT32 </td>
    <td>ND</td>
    <td>4-5</td>
    <td>√</td>
  </tr>
  <tr>
    <td>preMix (const aclTensor *)</td>
    <td>Input</td>
    <td>Optional input, premix weighting coefficient (usually filled with the previous round's output hPre). When passed in, the backward computation merges the premix gradient branch.</td>
    <td><ul><li>Can be nullptr (not passed). Must be passed in or omitted together with gradPre.</li><li>shape supports (B,S,N) and (T,N).</li></ul></td>
    <td>FLOAT32 </td>
    <td>ND</td>
    <td>2-3</td>
    <td>√</td>
  </tr>
  <tr>
    <td>gradPre (const aclTensor *)</td>
    <td>Input</td>
    <td>Optional input, gradient of pre on the backward chain gradPre.</td>
    <td><ul><li>Can be nullptr (not passed). Must be passed in or omitted together with preMix.</li><li>shape supports (B,S,N) and (T,N).</li></ul></td>
    <td>FLOAT32 </td>
    <td>ND</td>
    <td>2-3</td>
    <td>√</td>
  </tr>
  <tr>
    <td>hcEps (double)</td>
    <td>Input</td>
    <td>Numerical stability parameter.</td>
    <td>Recommended value 1e-6.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>enableHf32 (bool)</td>
    <td>Input</td>
    <td>Optional attribute (V2 API only), indicating whether Cube enables the HF32 computation mode.</td>
    <td>Can be true (default, consistent with the V1 API). Pass in false to switch to FP32.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>gradX (aclTensor *)</td>
    <td>Output</td>
    <td>Gradient of the input x.</td>
    <td><ul><li>Null not supported.</li><li>shape supports (B,S,N,C) and (T,N,C).</li></ul></td>
    <td>FLOAT16, BFLOAT16</td>
    <td>ND</td>
    <td>3-4</td>
    <td>√</td>
  </tr>
  <tr>
    <td>gradPhi (aclTensor *)</td>
    <td>Output</td>
    <td>Gradient of the parameter phi.</td>
    <td><ul><li>Null not supported.</li><li>shape supports (2N+N^2, N*C).</li></ul></td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>2</td>
    <td>√</td>
  </tr>
  <tr>
    <td>gradAlpha (aclTensor *)</td>
    <td>Output</td>
    <td>Gradient of the parameter alpha.</td>
    <td><ul><li>Null not supported.</li><li>shape supports (3).</li></ul></td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>1</td>
    <td>√</td>
  </tr>
  <tr>
    <td>gradBias (aclTensor *)</td>
    <td>Output</td>
    <td>Gradient of the parameter bias.</td>
    <td><ul><li>Null not supported.</li><li>shape supports (2N+N^2).</li></ul></td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>1</td>
    <td>√</td>
  </tr>
  <tr>
    <td>gradPreMix (aclTensor *)</td>
    <td>Output</td>
    <td>Optional output, gradient of preMix, which is ∑<sub>c</sub>(gradHin · x).</td>
    <td><ul><li>Null not supported.</li><li>Only valid when preMix and gradPre are passed in together; otherwise invalid.</li><li>shape supports (B,S,N) and (T,N).</li></ul></td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>2-3</td>
    <td>√</td>
  </tr>
  <tr>
    <td>workspaceSize (uint64_t *)</td>
    <td>Output</td>
    <td>Returns the workspace size to be allocated on the Device side.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  <tr>
    <td>executor (aclOpExecutor **)</td>
    <td>Output</td>
    <td>Returns the op executor, which includes the operator computation flow.</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
  </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: Returns the status code. For details, see [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1180px"><colgroup>
    <col style="width: 250px">
    <col style="width: 130px">
    <col style="width: 800px">
  </colgroup>
  <thead>
    <th>Return Value</th>
    <th>Error Code</th>
    <th>Description</th>
  </thead>
  <tbody>
  <tr>
    <td>ACLNN_ERR_PARAM_NULLPTR</td>
    <td>161001</td>
    <td>A required parameter or output is a null pointer.</td>
  </tr>
  <tr>
    <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
    <td rowspan="5">161002</td>
    <td>The number of dimensions (dim) of the input or output tensor does not match Parameters.</td>
  </tr>
  <tr>
    <td>The dimension (shape) of the input or output tensor does not match Parameters.</td>
  </tr>
  <tr>
    <td>The data type of the input variable is not within the supported range.</td>
  </tr>
  <tr>
    <td>The value of N does not meet the constraint requirement.</td>
  </tr>
  <tr>
    <td>C does not meet the requirement of being greater than 0, less than 100000, and divisible by 128.</td>
  </tr>
  <tr>
    <td rowspan="2">ACLNN_ERR_INNER_NULLPTR</td>
    <td rowspan="2">561103</td>
    <td>sk_iter_count is not equal to 20.</td>
  </tr>
  <tr>
    <td>hcEps does not meet the requirement of being finite and greater than 0.</td>
  </tr>
  </tbody>
  </table>

## aclnnMhcPreSinkhornBackwardV2

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1180px"><colgroup>
    <col style="width: 250px">
    <col style="width: 130px">
    <col style="width: 800px">
  </colgroup>
  <thead>
  <tr>
    <th>Parameter</th>
    <th>Input/Output</th>
    <th>Description</th>
  </tr></thead>
  <tbody>
  <tr>
    <td>workspace</td>
    <td>Input</td>
    <td>Workspace memory address allocated on the Device side.</td>
  </tr>
  <tr>
    <td>workspaceSize</td>
    <td>Input</td>
    <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnMhcPreSinkhornBackwardV2GetWorkspaceSize.</td>
  </tr>
  <tr>
    <td>executor</td>
    <td>Input</td>
    <td>Op executor, which includes the operator computation flow.</td>
  </tr>
  <tr>
    <td>stream</td>
    <td>Input</td>
    <td>Stream that specifies the task to execute.</td>
  </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Dimension format constraints:

  The input supports two dimension formats: BSND (4D) and TND (3D). Here T = B × S, which indicates the cumulative sum of all batch sequence lengths. All inputs with B/S dimensions must keep the dimension format consistent (all 4D BSND or all 3D TND).

- Specification constraints:

  - C: Greater than 0, less than 100000, and divisible by 128.
  - sk_iter_count: Currently, only 20 Sinkhorn iterations are supported.

  <!-- npu="950" id10 -->
  - <term>Ascend 950PR&950DT products</term>:
    - The N dimension supports values greater than 0 and not exceeding 8.
    - hcEps must be finite and greater than 0.
  <!-- end id10 -->

  <!-- npu="A3,910b" id11 -->
  - <term>Atlas A2 products</term> and <term>Atlas A3 products</term>:
    - The N dimension only supports 4.
  <!-- end id11 -->

- Deterministic computation:

  <!-- npu="950,960" id12 -->
  - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: aclnnMhcPreSinkhornBackwardV2 defaults to a deterministic implementation.
  <!-- end id12 -->

  <!-- npu="A3,910b" id13 -->
  - <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: aclnnMhcPreSinkhornBackwardV2 defaults to a non-deterministic implementation. Determinism is supported via `aclrtSetSysParamOpt`.
  <!-- end id13 -->

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_mhc_pre_sinkhorn_backward.h"
// V2 API declaration shares the same header file as V1

#define CHECK_RET(cond, return_expr) \
    do { \
        if (!(cond)) { \
            return_expr; \
        } \
    } while (0)

#define LOG_PRINT(message, ...) \
    do { \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

void PrintTensorDataFloat(const std::vector<int64_t>& shape, void* device_addr)
{
    int64_t size = GetShapeSize(shape);
    std::vector<float> host_data(size, 0.0f);

    aclError ret = aclrtMemcpy(host_data.data(), size * sizeof(float), device_addr, size * sizeof(float),
                               ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Memcpy device to host failed, error: %d\n", ret); return);

    LOG_PRINT("Tensor data (first 10 elements): ");
    for (int64_t i = 0; i < std::min((int64_t)10, size); ++i) {
        LOG_PRINT("%f ", host_data[i]);
    }
    LOG_PRINT("\n");
}

void PrintTensorDataBfloat16(const std::vector<int64_t>& shape, void* device_addr)
{
    int64_t size = GetShapeSize(shape);
    std::vector<uint16_t> host_bf16(size);

    aclError ret = aclrtMemcpy(host_bf16.data(), size * sizeof(uint16_t), device_addr, size * sizeof(uint16_t),
                               ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Memcpy device to host failed, error: %d\n", ret); return);

    LOG_PRINT("Tensor data (first 10 elements, BF16 hex): ");
    for (int64_t i = 0; i < std::min((int64_t)10, size); ++i) {
        LOG_PRINT("0x%04x ", host_bf16[i]);
    }
    LOG_PRINT("\n");
}

int InitAcl(int32_t device_id, aclrtContext& context, aclrtStream& stream)
{
    aclError ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed, error: %d\n", ret); return -1);

    ret = aclrtSetDevice(device_id);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed, error: %d\n", ret); return -1);

    ret = aclrtCreateContext(&context, device_id);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateContext failed, error: %d\n", ret); return -1);

    ret = aclrtSetCurrentContext(context);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetCurrentContext failed, error: %d\n", ret); return -1);

    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed, error: %d\n", ret); return -1);

    return 0;
}

int CreateAclTensorBfloat16(const std::vector<float>& host_data, const std::vector<int64_t>& shape, void*& device_addr,
                            aclTensor*& tensor)
{
    int64_t size = GetShapeSize(shape);
    std::vector<uint16_t> host_data_bf16(size);
    for (int64_t i = 0; i < size; ++i) {
        host_data_bf16[i] = static_cast<uint16_t>(static_cast<int16_t>(host_data[i] * 32767));
    }

    int64_t byte_size = size * sizeof(uint16_t);

    aclError ret = aclrtMalloc(&device_addr, byte_size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed, error: %d\n", ret); return -1);

    ret = aclrtMemcpy(device_addr, byte_size, host_data_bf16.data(), byte_size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed, error: %d\n", ret); return -1);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }

    tensor = aclCreateTensor(shape.data(), shape.size(), ACL_BF16, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                             shape.size(), device_addr);
    CHECK_RET(tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return -1);

    return 0;
}

int CreateAclTensorFloat32(const std::vector<float>& host_data, const std::vector<int64_t>& shape, void*& device_addr,
                           aclTensor*& tensor)
{
    int64_t size = GetShapeSize(shape) * sizeof(float);

    aclError ret = aclrtMalloc(&device_addr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed, error: %d\n", ret); return -1);

    ret = aclrtMemcpy(device_addr, size, host_data.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed, error: %d\n", ret); return -1);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }

    tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                             shape.size(), device_addr);
    CHECK_RET(tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return -1);

    return 0;
}

int CreateAclTensorBfloat16Output(const std::vector<int64_t>& shape, void*& device_addr, aclTensor*& tensor)
{
    int64_t size = GetShapeSize(shape);
    int64_t byte_size = size * sizeof(uint16_t);

    aclError ret = aclrtMalloc(&device_addr, byte_size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed, error: %d\n", ret); return -1);

    tensor = aclCreateTensor(shape.data(), shape.size(), ACL_BF16, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                             shape.size(), device_addr);
    CHECK_RET(tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return -1);

    return 0;
}

int CreateAclTensorFloat32Output(const std::vector<int64_t>& shape, void*& device_addr, aclTensor*& tensor)
{
    int64_t size = GetShapeSize(shape);
    int64_t byte_size = size * sizeof(float);

    aclError ret = aclrtMalloc(&device_addr, byte_size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed, error: %d\n", ret); return -1);

    tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                             shape.size(), device_addr);
    CHECK_RET(tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return -1);

    return 0;
}

struct Tensors {
    void *grad_hin_addr = nullptr, *grad_h_post_addr = nullptr, *grad_h_res_addr = nullptr;
    void *x_addr = nullptr, *phi_addr = nullptr, *alpha_addr = nullptr, *bias_addr = nullptr;
    void *h_pre_addr = nullptr, *hc_before_norm_addr = nullptr, *inv_rms_addr = nullptr;
    void *sum_out_addr = nullptr, *norm_out_addr = nullptr;
    void *pre_mix_addr = nullptr, *grad_pre_addr = nullptr;
    void *grad_x_addr = nullptr, *grad_phi_addr = nullptr, *grad_alpha_addr = nullptr, *grad_bias_addr = nullptr;
    void* grad_pre_mix_addr = nullptr;
    aclTensor *grad_hin = nullptr, *grad_h_post = nullptr, *grad_h_res = nullptr;
    aclTensor *x = nullptr, *phi = nullptr, *alpha = nullptr, *bias = nullptr;
    aclTensor *h_pre = nullptr, *hc_before_norm = nullptr, *inv_rms = nullptr;
    aclTensor *sum_out = nullptr, *norm_out = nullptr;
    aclTensor *pre_mix = nullptr, *grad_pre = nullptr;
    aclTensor *grad_x = nullptr, *grad_phi = nullptr, *grad_alpha = nullptr, *grad_bias = nullptr;
    aclTensor* grad_pre_mix = nullptr;
};

int CreateInputTensors(const std::vector<int64_t>& grad_hin_shape, const std::vector<int64_t>& grad_h_post_shape,
                       const std::vector<int64_t>& grad_h_res_shape, const std::vector<int64_t>& x_shape,
                       const std::vector<int64_t>& phi_shape, const std::vector<int64_t>& alpha_shape,
                       const std::vector<int64_t>& bias_shape, const std::vector<int64_t>& h_pre_shape,
                       const std::vector<int64_t>& hc_before_norm_shape, const std::vector<int64_t>& inv_rms_shape,
                       const std::vector<int64_t>& sum_out_shape, const std::vector<int64_t>& norm_out_shape,
                       const std::vector<int64_t>& pre_mix_shape, const std::vector<int64_t>& grad_pre_shape,
                       Tensors& tensors)
{
    std::vector<float> grad_hin_host_data(GetShapeSize(grad_hin_shape), 1.0f);
    std::vector<float> grad_h_post_host_data(GetShapeSize(grad_h_post_shape), 1.0f);
    std::vector<float> grad_h_res_host_data(GetShapeSize(grad_h_res_shape), 1.0f);
    std::vector<float> x_host_data(GetShapeSize(x_shape), 1.0f);
    std::vector<float> phi_host_data(GetShapeSize(phi_shape), 1.0f);
    std::vector<float> alpha_host_data(GetShapeSize(alpha_shape), 1.0f);
    std::vector<float> bias_host_data(GetShapeSize(bias_shape), 1.0f);
    std::vector<float> h_pre_host_data(GetShapeSize(h_pre_shape), 1.0f);
    std::vector<float> hc_before_norm_host_data(GetShapeSize(hc_before_norm_shape), 1.0f);
    std::vector<float> inv_rms_host_data(GetShapeSize(inv_rms_shape), 1.0f);
    std::vector<float> sum_out_host_data(GetShapeSize(sum_out_shape), 1.0f);
    std::vector<float> norm_out_host_data(GetShapeSize(norm_out_shape), 1.0f);
    std::vector<float> pre_mix_host_data(GetShapeSize(pre_mix_shape), 1.0f);
    std::vector<float> grad_pre_host_data(GetShapeSize(grad_pre_shape), 0.0f);

    int ret = CreateAclTensorBfloat16(grad_hin_host_data, grad_hin_shape, tensors.grad_hin_addr, tensors.grad_hin);
    CHECK_RET(ret == 0, LOG_PRINT("Create grad_hin_tensor failed\n"); return -1);
    ret =
        CreateAclTensorFloat32(grad_h_post_host_data, grad_h_post_shape, tensors.grad_h_post_addr, tensors.grad_h_post);
    CHECK_RET(ret == 0, LOG_PRINT("Create grad_h_post_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32(grad_h_res_host_data, grad_h_res_shape, tensors.grad_h_res_addr, tensors.grad_h_res);
    CHECK_RET(ret == 0, LOG_PRINT("Create grad_h_res_tensor failed\n"); return -1);
    ret = CreateAclTensorBfloat16(x_host_data, x_shape, tensors.x_addr, tensors.x);
    CHECK_RET(ret == 0, LOG_PRINT("Create x_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32(phi_host_data, phi_shape, tensors.phi_addr, tensors.phi);
    CHECK_RET(ret == 0, LOG_PRINT("Create phi_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32(alpha_host_data, alpha_shape, tensors.alpha_addr, tensors.alpha);
    CHECK_RET(ret == 0, LOG_PRINT("Create alpha_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32(bias_host_data, bias_shape, tensors.bias_addr, tensors.bias);
    CHECK_RET(ret == 0, LOG_PRINT("Create bias_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32(h_pre_host_data, h_pre_shape, tensors.h_pre_addr, tensors.h_pre);
    CHECK_RET(ret == 0, LOG_PRINT("Create h_pre_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32(hc_before_norm_host_data, hc_before_norm_shape, tensors.hc_before_norm_addr,
                                 tensors.hc_before_norm);
    CHECK_RET(ret == 0, LOG_PRINT("Create hc_before_norm_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32(inv_rms_host_data, inv_rms_shape, tensors.inv_rms_addr, tensors.inv_rms);
    CHECK_RET(ret == 0, LOG_PRINT("Create inv_rms_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32(sum_out_host_data, sum_out_shape, tensors.sum_out_addr, tensors.sum_out);
    CHECK_RET(ret == 0, LOG_PRINT("Create sum_out_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32(norm_out_host_data, norm_out_shape, tensors.norm_out_addr, tensors.norm_out);
    CHECK_RET(ret == 0, LOG_PRINT("Create norm_out_tensor failed\n"); return -1);
    // V2 optional inputs: pre_mix and grad_pre must be in pairs (gradient of hPre on the external chain, set to zero when not consumed)
    ret = CreateAclTensorFloat32(pre_mix_host_data, pre_mix_shape, tensors.pre_mix_addr, tensors.pre_mix);
    CHECK_RET(ret == 0, LOG_PRINT("Create pre_mix_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32(grad_pre_host_data, grad_pre_shape, tensors.grad_pre_addr, tensors.grad_pre);
    CHECK_RET(ret == 0, LOG_PRINT("Create grad_pre_tensor failed\n"); return -1);

    return 0;
}

int CreateOutputTensors(const std::vector<int64_t>& grad_x_shape, const std::vector<int64_t>& grad_phi_shape,
                        const std::vector<int64_t>& grad_alpha_shape, const std::vector<int64_t>& grad_bias_shape,
                        const std::vector<int64_t>& grad_pre_mix_shape, Tensors& tensors)
{
    int ret = CreateAclTensorBfloat16Output(grad_x_shape, tensors.grad_x_addr, tensors.grad_x);
    CHECK_RET(ret == 0, LOG_PRINT("Create grad_x_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32Output(grad_phi_shape, tensors.grad_phi_addr, tensors.grad_phi);
    CHECK_RET(ret == 0, LOG_PRINT("Create grad_phi_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32Output(grad_alpha_shape, tensors.grad_alpha_addr, tensors.grad_alpha);
    CHECK_RET(ret == 0, LOG_PRINT("Create grad_alpha_tensor failed\n"); return -1);
    ret = CreateAclTensorFloat32Output(grad_bias_shape, tensors.grad_bias_addr, tensors.grad_bias);
    CHECK_RET(ret == 0, LOG_PRINT("Create grad_bias_tensor failed\n"); return -1);
    // V2 5th output: grad_pre_mix (gradient of premix), same shape as pre_mix; all-zero placeholder when pre_mix is not passed
    ret = CreateAclTensorFloat32Output(grad_pre_mix_shape, tensors.grad_pre_mix_addr, tensors.grad_pre_mix);
    CHECK_RET(ret == 0, LOG_PRINT("Create grad_pre_mix_tensor failed\n"); return -1);

    return 0;
}

void DestroyTensors(Tensors& tensors)
{
    aclDestroyTensor(tensors.grad_hin);
    aclDestroyTensor(tensors.grad_h_post);
    aclDestroyTensor(tensors.grad_h_res);
    aclDestroyTensor(tensors.x);
    aclDestroyTensor(tensors.phi);
    aclDestroyTensor(tensors.alpha);
    aclDestroyTensor(tensors.bias);
    aclDestroyTensor(tensors.h_pre);
    aclDestroyTensor(tensors.hc_before_norm);
    aclDestroyTensor(tensors.inv_rms);
    aclDestroyTensor(tensors.sum_out);
    aclDestroyTensor(tensors.norm_out);
    aclDestroyTensor(tensors.pre_mix);
    aclDestroyTensor(tensors.grad_pre);
    aclDestroyTensor(tensors.grad_x);
    aclDestroyTensor(tensors.grad_phi);
    aclDestroyTensor(tensors.grad_alpha);
    aclDestroyTensor(tensors.grad_bias);
    aclDestroyTensor(tensors.grad_pre_mix);
}

void FreeDeviceMemory(Tensors& tensors)
{
    aclrtFree(tensors.grad_hin_addr);
    aclrtFree(tensors.grad_h_post_addr);
    aclrtFree(tensors.grad_h_res_addr);
    aclrtFree(tensors.x_addr);
    aclrtFree(tensors.phi_addr);
    aclrtFree(tensors.alpha_addr);
    aclrtFree(tensors.bias_addr);
    aclrtFree(tensors.h_pre_addr);
    aclrtFree(tensors.hc_before_norm_addr);
    aclrtFree(tensors.inv_rms_addr);
    aclrtFree(tensors.sum_out_addr);
    aclrtFree(tensors.norm_out_addr);
    aclrtFree(tensors.grad_x_addr);
    aclrtFree(tensors.grad_phi_addr);
    aclrtFree(tensors.grad_alpha_addr);
    aclrtFree(tensors.grad_bias_addr);
    aclrtFree(tensors.pre_mix_addr);
    aclrtFree(tensors.grad_pre_addr);
    aclrtFree(tensors.grad_pre_mix_addr);
}

int main()
{
    int32_t device_id = 0;
    aclrtContext context = nullptr;
    aclrtStream stream = nullptr;
    Tensors tensors;

    int64_t bs = 2, seq_len = 128, n = 4, c = 256;
    int64_t hc_mult = n;
    int64_t hc_mix = n * n + 2 * n;
    int64_t num_iters = 20;
    double hc_eps = 1e-6;

    std::vector<int64_t> grad_hin_shape = {bs, seq_len, c};
    std::vector<int64_t> grad_h_post_shape = {bs, seq_len, n};
    std::vector<int64_t> grad_h_res_shape = {bs, seq_len, n, n};
    std::vector<int64_t> x_shape = {bs, seq_len, n, c};
    std::vector<int64_t> phi_shape = {hc_mix, n * c};
    std::vector<int64_t> alpha_shape = {3};
    std::vector<int64_t> bias_shape = {hc_mix};
    std::vector<int64_t> h_pre_shape = {bs, seq_len, n};
    std::vector<int64_t> hc_before_norm_shape = {bs, seq_len, hc_mix};
    std::vector<int64_t> inv_rms_shape = {bs, seq_len, 1};
    std::vector<int64_t> sum_out_shape = {num_iters * 2, bs, seq_len, n};
    std::vector<int64_t> norm_out_shape = {num_iters * 2, bs, seq_len, n, n};

    std::vector<int64_t> grad_x_shape = {bs, seq_len, n, c};
    std::vector<int64_t> grad_phi_shape = {hc_mix, n * c};
    std::vector<int64_t> grad_alpha_shape = {3};
    std::vector<int64_t> grad_bias_shape = {hc_mix};
    std::vector<int64_t> pre_mix_shape = {bs, seq_len, n};
    std::vector<int64_t> grad_pre_shape = {bs, seq_len, n};
    std::vector<int64_t> grad_pre_mix_shape = {bs, seq_len, n};
    bool enable_hf32 = true;

    int ret = InitAcl(device_id, context, stream);
    CHECK_RET(ret == 0, LOG_PRINT("InitAcl failed, error: %d\n", ret); return -1);

    ret = CreateInputTensors(grad_hin_shape, grad_h_post_shape, grad_h_res_shape, x_shape, phi_shape, alpha_shape,
                             bias_shape, h_pre_shape, hc_before_norm_shape, inv_rms_shape, sum_out_shape,
                             norm_out_shape, pre_mix_shape, grad_pre_shape, tensors);
    CHECK_RET(ret == 0, return -1);

    ret = CreateOutputTensors(grad_x_shape, grad_phi_shape, grad_alpha_shape, grad_bias_shape, grad_pre_mix_shape,
                              tensors);
    CHECK_RET(ret == 0, return -1);

    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;

    // V2 API: 14 tensors (including optional pre_mix/grad_pre, must be in pairs) + hc_eps + enable_hf32, 5 outputs.
    // The 5th output grad_pre_mix is the gradient of premix (the hin chain term sum(grad_hin*x) is accounted for inside the kernel);
    // Passing nullptr for pre_mix/grad_pre is equivalent to V1 behavior. This example shows the premix use case.
    aclnnStatus aclnn_ret = aclnnMhcPreSinkhornBackwardV2GetWorkspaceSize(
        tensors.grad_hin, tensors.grad_h_post, tensors.grad_h_res, tensors.x, tensors.phi, tensors.alpha, tensors.bias,
        tensors.h_pre, tensors.hc_before_norm, tensors.inv_rms, tensors.sum_out, tensors.norm_out, tensors.pre_mix,
        tensors.grad_pre, hc_eps, enable_hf32, tensors.grad_x, tensors.grad_phi, tensors.grad_alpha, tensors.grad_bias,
        tensors.grad_pre_mix, &workspace_size, &executor);
    CHECK_RET(aclnn_ret == ACL_SUCCESS,
              LOG_PRINT("aclnnMhcPreSinkhornBackwardV2GetWorkspaceSize failed, error: %d\n", aclnn_ret);
              return -1);

    void* workspace_addr = nullptr;
    if (workspace_size > 0) {
        ret = aclrtMalloc(&workspace_addr, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc workspace failed, error: %d\n", ret); return -1);
    }

    aclnn_ret = aclnnMhcPreSinkhornBackwardV2(workspace_addr, workspace_size, executor, stream);
    CHECK_RET(aclnn_ret == ACL_SUCCESS, LOG_PRINT("aclnnMhcPreSinkhornBackwardV2 failed, error: %d\n", aclnn_ret);
              return -1);

    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed\n"); return -1);

    LOG_PRINT("MhcPreSinkhornBackwardV2 compute success!\n");
    LOG_PRINT("Output tensor grad_x (first 10 elements):\n");
    PrintTensorDataBfloat16(grad_x_shape, tensors.grad_x_addr);

    DestroyTensors(tensors);
    FreeDeviceMemory(tensors);
    if (workspace_size > 0)
        aclrtFree(workspace_addr);
    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclrtResetDevice(device_id);
    aclFinalize();
    LOG_PRINT("All resources released successfully!\n");
    return 0;
}
```
