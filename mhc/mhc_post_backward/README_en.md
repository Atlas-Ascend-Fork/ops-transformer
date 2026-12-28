# MhcPostBackward

English | [简体中文](./README.md)

## Product Support

|Product      | Supported |
|:----------------------------|:-----------:|
|<term>Ascend 960DT products</term>|      √     |
|<term>Ascend 950PR&950DT products</term>|      √     |
|<term>Atlas A3 products</term>|      √     |
|<term>Atlas A2 products</term>|      √     |
|<term>Atlas 200I/500 A2 inference products</term>|      ×     |
|<term>Atlas inference products</term>|      ×     |
|<term>Atlas training products</term>|      ×     |

## Function Description

- Operator function: mhc_post performs Post Mapping on the previous layer output $h_{l}^{out}$ in the MHC (Manifold-Constrained Hyper-Connection) architecture through a series of computations, performs Res Mapping on the previous layer input $x_l$, and then applies a residual connection to the two results to obtain the input $x_{l+1}$ of the next layer. This operator implements the backward function of the preceding process.

- Computation formula:
  $$
  grad\_x = H_{l}^{res} \times grad\_y\\
  grad\_h\_res = x_{l} \times {grad\_y}^{T}
  $$
  $$
  grad\_h\_out=({grad\_y} * (H_{l}^{post}.unsqueeze(-1))).sum(dim=-2)\\
  grad\_h\_post=({grad\_y} * (h_{l}^{out}.unsqueeze(-2))).sum(dim=-1)
  $$

  When h_res is set to nullptr (supported only on <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>), $grad\_x = grad\_y$, and the other formulas remain unchanged.

  Here, $grad\_y$ corresponds to the parameter grad_y, $x_{l}$ to x, $H_{l}^{res}$ to h_res, $h_{l}^{out}$ to h_out and $H_{l}^{post}$ to h_post; $grad\_x$, $grad\_h\_res$, $grad\_h\_out$ and $grad\_h\_post$ correspond to the outputs grad_x, grad_h_res, grad_h_out and grad_h_post respectively.

## Parameter Description

<table style="undefined;table-layout: fixed; width: 952px"><colgroup>
<col style="width: 106px">
<col style="width: 87px">
<col style="width: 445px">
<col style="width: 209px">
<col style="width: 105px">
</colgroup>
<thead>
  <tr>
    <th>Parameter</th>
    <th>Input/Output</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Data Format</th>
  </tr></thead>
<tbody>
   <tr>
    <td>grad_y</td>
    <td>Input</td>
    <td>Data to be computed, representing the gradient of the previous layer's output (i.e. the MHC layer's output) in back-propagation</td>
    <td>FLOAT16, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>x</td>
    <td>Input</td>
    <td>Data to be computed, representing the input data of the MHC layer in the network</td>
    <td>FLOAT16, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>h_res</td>
    <td>Input</td>
    <td>h_res transformation matrix of MHC</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>h_out</td>
    <td>Input</td>
    <td>Output of the Atten/MLP layer</td>
    <td>FLOAT16, BFLOAT16</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>h_post</td>
    <td>Input</td>
    <td>h_post transformation matrix of MHC</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
  <tr>
    <td>grad_x</td>
    <td>Output</td>
    <td>Gradient of x, the input data of the MHC layer in the network</td>
    <td>FLOAT16, BFLOAT16</td>
    <td>ND</td>
  </tr>
   <tr>
    <td>grad_h_res</td>
    <td>Output</td>
    <td>Gradient of h_res, the input data of the MHC layer in the network</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
   <tr>
    <td>grad_h_out</td>
    <td>Output</td>
    <td>Gradient of h_out, the input data of the MHC layer in the network</td>
    <td>FLOAT16, BFLOAT16</td>
    <td>ND</td>
  </tr>
   <tr>
    <td>grad_h_post</td>
    <td>Output</td>
    <td>Gradient of h_post, the input data of the MHC layer in the network</td>
    <td>FLOAT32</td>
    <td>ND</td>
  </tr>
</tbody>
</table>

## Constraints

- <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: The value of dimension N only supports 4. The value of dimension D must be aligned to 128 and must be in the range [1,100000]. h_res is a required parameter and does not accept nullptr (a null pointer returns error code 161001).
- <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>: when inputs are in TND (T,N,D) or BSND (B,S,N,D) layout, the value of dimension N only supports 4, 6, and 8. h_res can be set to nullptr. In this case, grad_x equals grad_y, and grad_h_res must be FLOAT32.
- The input task count must be greater than 0 (T for the TND layout and B*S for the BSND layout). Empty tensors are not supported.

## Calling Instructions

| Calling Method      | Calling Sample                 | Description                                                         |
|--------------|-------------------------|--------------------------------------------------------------|
| aclnn invocation | [test_aclnn_mhc_post_backward](examples/test_aclnn_mhc_post_backward.cpp) | Calls the operator through the [aclnnMhcPostBackward](docs/aclnnMhcPostBackward_en.md) API.|
| GEIR invocation | [test_geir_mhc_post_backward](examples/test_geir_mhc_post_backward.cpp) | Calls the MhcPostBackward operator by building a graph through the [operator IR](op_graph/mhc_post_backward_proto.h). |
