# MhcPreSinkhorn

## Applicable Products

| Product                                                     | Supported |
| :------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term>                   |    √    |
| <term>Atlas A3 products</term> |    √    |
| <term>Atlas A2 products</term> |    √    |
| <term>Atlas 200I/500 A2 inference products</term>                  |    ×    |
| <term>Atlas inference products</term>                          |    ×    |
| <term>Atlas training products</term>                          |    ×    |

## Description

- **Operator function**: The operator computes the projection matrices $\mathbf{H}'_{\text{res}}$ and $\mathbf{H}_{\text{post}}$ for the hidden layer in the MHC architecture. It also computes the input matrix $\mathbf{h}_{\text{in}}$ for the Attention or MLP layer. It applies Sinkhorn iterative normalization to $\mathbf{H}'_{\text{res}}$ to obtain the doubly stochastic matrix $\mathbf{H}_{\text{res}}$. The operator supports intermediate outputs for backward gradient computation. These include the post-sigmoid matrix $\mathbf{H^{pre}_l}$, the RmsNorm-normalized vector $\hat{z}$ of input x and its matrix product with $\mathbf{\varphi}$. They also include the intermediate normalization result $\mathbf{normOut}$ and the summation result $\mathbf{sumOut}$ from the iterations. The optional input `premix` replaces $\mathbf{H^{pre}_l}$ as the weighting coefficients for $\mathbf{h}_{\text{in}}$ and usually contains the previous layer's h_pre output. When `premix` is provided, even if `need_backward` is false, the operator outputs valid `h_pre` values. The Cube uses HF32 computation by default. The optional attribute `enable_hf32` controls this mode only on <term>Atlas A2 products</term> and <term>Atlas A3 products</term> (false selects FP32). This attribute has no effect on <term>Ascend 950PR&950DT products</term>.

- **Computation formula**:

  In the formulas below, $\varphi^{pre}_{l}$, $\varphi^{post}_{l}$, and $\varphi^{res}_{l}$ are consecutive slices of $\varphi$ along dimension 0 (output rows), containing $n$, $n$, and $n^2$ rows, with shapes $(n,nc)$, $(n,nc)$, and $(n^2,nc)$, respectively. Each projection multiplies $\hat{z}$, whose last dimension has length $nc$, by the transpose of the corresponding slice. The $n^2$ residual projection results are reshaped in row-major order to $(n,n)$ before Sinkhorn normalization.

  $$
  \begin{aligned}
  D &= n \cdot c,\quad z = \mathrm{flatten}(x,\ \text{last two dims})\\
  \mathbf{invRms} &= \left(\frac{1}{D}\sum_{j=0}^{D-1} z_j^2 + \epsilon_{norm}\right)^{-\frac{1}{2}}\\
  \hat{z} &= z \cdot \mathbf{invRms}\\
  \mathbf{hcBeforeNorm} &= z\varphi^{\mathsf{T}},\quad \mathbf{normalized} = \mathbf{hcBeforeNorm}\cdot\mathbf{invRms} = \hat{z}\varphi^{\mathsf{T}}\\
  p^{pre}_l &= \alpha^{pre}_{l} ·(\hat{z}(\varphi^{pre}_{l})^{\mathsf{T}}) + b^{pre}_{l}\\
  H^{post}_l &= \alpha^{post}_{l} ·(\hat{z}(\varphi^{post}_{l})^{\mathsf{T}}) + b^{post}_{l}\\
  H^{res}_l &= \alpha^{res}_{l} ·(\hat{z}(\varphi^{res}_{l})^{\mathsf{T}}) + b^{res}_{l}\\
  H^{pre}_l &= \sigma (p^{pre}_{l}) + \epsilon_{hc}\\
  H^{post}_l &= 2\sigma (H^{post}_{l})\\
  h_{in} &=\vec{x_{l}}H^{pre}_l
  \end{aligned}
  $$

  When the optional input `premix` is provided, `premix` replaces the weighting coefficients for $\mathbf{h}_{\text{in}}$ (the remaining formulas are unchanged):

  $$
  h_{in} =\vec{x_{l}}{premix}_{l}
  $$

  - With $\mathbf{H^{res}_l}$ as the input, the Sinkhorn transformation performs $\mathbf{num\_iters}$ iterations in total. During the iterations, the intermediate normalization result $\mathbf{normOut}[k]$ and the summation result $\mathbf{sumOut}[k]$ are generated. Finally, the $\mathbf{normOut}$ of the last iteration is output as the transformation result.

    The first iteration (initialization):

    $$
    \begin{aligned}
        \mathbf{normOut}[0] &= \text{softmax}(\mathbf{H^{res}_l},  \dim=-1) + \epsilon_{hc}, \\
        \mathbf{sumOut}[1] &= \sum_{\dim=-2,\text{keepdim}=\text{True}} \mathbf{normOut}[0] + \epsilon_{hc}, \\
        \mathbf{normOut}[1] &= \frac{\mathbf{normOut}[0]}{\mathbf{sum\_out}[1]}, \\
    \end{aligned}
    $$

    The $i$-th iteration ($i = 1, 2, \dots, \mathbf({num\_iters}-1)$):

    $$
    \begin{aligned}
        \mathbf{sumOut}[2i] &= \sum_{\dim=-1,\text{keepdim}=\text{True}} \mathbf{normOut}[2i-1] + \epsilon_{hc}, \\
        \mathbf{normOut}[2i] &= \frac{\mathbf{normOut}[2i-1]}{\mathbf{sum\_out}[2i]}, \\
        \mathbf{sumOut}[2i+1] &= \sum_{\dim=-2,\text{keepdim}=\text{True}} \mathbf{normOut}[2i] + \epsilon_{hc}, \\
        \mathbf{normOut}[2i+1] &= \frac{\mathbf{normOut}[2i]}{\mathbf{sum\_out}[2i+1]}, \\
    \end{aligned}
    $$

  - Final output

  $$
  \mathbf{normOut}[2 \times \mathbf{num\_iters} - 1]
  $$

  $$
  \mathbf{sumOut}[2 \times \mathbf{num\_iters} - 1]
  $$

## Parameters

  <table style="table-layout: auto; width: 100%">
    <thead>
      <tr>
        <th style="white-space: nowrap">Parameter</th>
        <th style="white-space: nowrap">Input/Output/Attribute</th>
        <th style="white-space: nowrap">Description</th>
        <th style="white-space: nowrap">Data Type</th>
        <th style="white-space: nowrap">Data Format</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>x</td>
        <td>Input</td>
        <td>Data to be computed, representing the input data of the mHC layer in the network.</td>
        <td>BFLOAT16, FLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>phi</td>
        <td>Input</td>
        <td>Parameter matrix of mHC. Split along dimension 0 as follows: phi[0:n] for the pre projection, phi[n:2n] for the post projection, and phi[2n:n²+2n] for the res projection.</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>alpha</td>
        <td>Input</td>
        <td>Scaling parameter of mHC. alpha[0], alpha[1], and alpha[2] correspond to the pre, post, and res projections, respectively.</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>bias</td>
        <td>Input</td>
        <td>bias parameter of mHC. bias[0:n], bias[n:2n], and bias[2n:n²+2n] correspond to the pre, post, and res projections, respectively.</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>premix</td>
        <td>Optional input</td>
        <td>premix weighting coefficients, usually the previous layer's h_pre output. When provided, premix replaces the internally computed h_pre for the weighted reduction that produces h_in. Otherwise, the behavior matches the API without premix. Its shape must match x.shape[:-1].</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>hc_mult</td>
        <td>Optional attribute</td>
        <td>Number of residual streams, that is, the size of the HC dimension. Currently, only 4 is supported. The default value is 4.</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>num_iters</td>
        <td>Optional attribute</td>
        <td>Number of iterations of the Sinkhorn algorithm. Currently, only 20 is supported. The default value is 20.</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>hc_eps</td>
        <td>Optional attribute</td>
        <td>Offset added to the sigmoid result of H<sup>pre</sup>, also used as the stabilization term for the softmax result and the row/column normalization denominators in Sinkhorn. Corresponds to $\epsilon_{hc}$ in the formulas. The default value is 1e-6.</td>
        <td>FLOAT32</td>
        <td>-</td>
      </tr>
      <tr>
        <td>norm_eps</td>
        <td>Optional attribute</td>
        <td>Parameter that prevents division by zero in RmsNorm. Corresponds to $\epsilon_{norm}$ in the formulas. The default value is 1e-6.</td>
        <td>FLOAT32</td>
        <td>-</td>
      </tr>
      <tr>
        <td>need_backward</td>
        <td>Optional attribute</td>
        <td>Whether to output intermediate results required for backward computation. The default value is true.</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
      <tr>
        <td>enable_hf32</td>
        <td>Optional attribute</td>
        <td>Cube computation precision mode. True selects HF32 mode (the default), and false selects FP32 mode.</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
      <tr>
        <td>hin</td>
        <td>Output</td>
        <td>The output h_in is used as the input of the Attention/MLP layer. The data type is the same as that of input x.</td>
        <td>BFLOAT16, FLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>h_post</td>
        <td>Output</td>
        <td>Output h_post transformation matrix of mHC.</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>h_res</td>
        <td>Output</td>
        <td>Output h_res transformation matrix of mHC.</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>h_pre</td>
        <td>Output</td>
        <td>The h_pre matrix after the sigmoid computation. The output contains valid values when need_backward is true or premix is provided. When need_backward is false and premix is absent, the output is empty and its contents are invalid.</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>hc_before_norm</td>
        <td>Output</td>
        <td>The result of the matrix multiplication between x and phi. The output contains valid values when need_backward is true. When need_backward is false, the output is empty and its contents are invalid.</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>inv_rms</td>
        <td>Output</td>
        <td>The value 1/r computed by RmsNorm. The output contains valid values when need_backward is true. When need_backward is false, the output is empty and its contents are invalid.</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>sum_out</td>
        <td>Output</td>
        <td>The colSum/rowSum result of each iteration. The output contains valid values when need_backward is true. When need_backward is false, the output is empty and its contents are invalid.</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>norm_out</td>
        <td>Output</td>
        <td>The comb result after each colSum/rowSum iteration. The output contains valid values when need_backward is true. When need_backward is false, the output is empty and its contents are invalid.</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
    </tbody>
  </table>

## Constraints

- Currently, hc_mult (n) supports 4.
- Currently, num_iters supports only 20.

- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:
  - Input x supports only the 4D BSND format, with the shape (bs, seq_len, n, c).
  - The last dimension c of input x must be aligned to 128, and its value range is [1, 100000].
- <term>Ascend 950PR&950DT products</term>:
  - Input x supports the 4D BSND format and the 3D TND format, with the shapes (bs, seq_len, n, c) and (t, n, c), respectively.
  - In the TND format, t indicates the cumulative sum of the sequence lengths of all batches.
  - The last dimension c of input x must be aligned to 128, and its value range is [1, 100000].
  - The data range of input phi is limited to $\pm \frac{1}{\sqrt{nc}}$. When both hc_eps and norm_eps are 1e-6, this range provides good numerical stability.
  - The enable_hf32 attribute has no effect. The Cube uses HF32 computation by default.

## Calling Instructions

| Invocation Method      | Sample Code                 | Description                                                         |
|--------------|-------------------------|--------------------------------------------------------------|
| aclnn API | [test_aclnn_mhc_pre_sinkhorn](examples/test_aclnn_mhc_pre_sinkhorn.cpp) | Calls the MhcPreSinkhorn operator through the [aclnnMhcPreSinkhorn](docs/aclnnMhcPreSinkhorn_en.md) API. |
| aclnn API | [test_aclnn_mhc_pre_sinkhorn_v2](examples/test_aclnn_mhc_pre_sinkhorn_v2.cpp) | Calls the MhcPreSinkhorn operator through the [aclnnMhcPreSinkhornV2](docs/aclnnMhcPreSinkhornV2_en.md) API. |
| GE graph mode | [test_geir_mhc_pre_sinkhorn](examples/test_geir_mhc_pre_sinkhorn.cpp) | Calls the MhcPreSinkhorn operator by building a graph using the [operator IR](op_graph/mhc_pre_sinkhorn_proto.h). |
| PyTorch API | - | Calls the MhcPreSinkhorn operator through the [cann_ops_transformer.mhc_pre_sinkhorn](docs/torchapi_mhc_pre_sinkhorn_en.md) API. |
