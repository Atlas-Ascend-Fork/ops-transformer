# GroupedMatmulActivation

English | [简体中文](./README.md)

## Product Support Status

| Product | Supported |
| :--- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Function Description

- This operator fuses grouped matrix multiplication (GMM) along the M axis with Swish-Gated Linear Unit (SwiGLU) activation for the expert forward pass in a Mixture of Experts (MoE) network. The non-quantized ND path supports FP16 and BF16 and returns the same data type as the input. The MXFP4 E2M1 WeightNZ path returns BF16.
- For non-quantized ND inputs, each expert computes $C_i=X_i W_i$ directly. For MXFP4 inputs, the operator applies E8M0 scale factors to the input and weight before matrix multiplication.

  $$
  C_i = \operatorname{DequantMX}(X_i,S_i^X) \times \operatorname{DequantMX}(W_i,S_i^W)
  $$

  Each E8M0 scale factor applies to 32 consecutive elements along the K axis. With `swiglu_mode=2`, both paths split the matrix multiplication result into two halves along the N axis. The first half feeds the activation branch and the second half feeds the linear branch.

  $$
  u_i = \min(C_i[..., :N/2], clamp\_limit)
  $$

  $$
  v_i = \operatorname{clip}(C_i[..., N/2:],-clamp\_limit,clamp\_limit)+glu\_bias
  $$

  $$
  y_i = \operatorname{Cast}_{T}\left(\frac{u_i}{1+\exp(-glu\_alpha\times u_i)}\times v_i\right)
  $$

  `M` is the total number of input tokens, `K` is the input feature dimension, `N` is the matmul output dimension, `E` is the number of experts, and `i` is the expert index. Matrix multiplication and SwiGLU use FP32 intermediate results. The output type $T$ matches the data type of `x` for non-quantized ND inputs and is BF16 for MXFP4 inputs.

## Parameter Description

The non-quantized ND path takes `x[M,K]` and a single-element `weight` list containing a tensor with logical shape `[E,K,N]`. It returns `y[M,N/2]`. All three tensors must use ND format and share the same data type, either FP16 or BF16. This path uses no scale factors or matrix multiplication bias. It accepts both a contiguous weight and a view obtained by transposing the last two axes of a contiguous `[E,N,K]` tensor. See [Non-quantized ND constraints](docs/aclnnGroupedMatmulActivation_en.md#constraints).

The following table describes the MXFP4 WeightNZ path using the parameter names and order defined by the operator. For ACLNN and PyTorch parameter mappings, see the respective API documents.
The transposed shapes of `weight` and `weight_scale` in the table describe the tensors passed to the operator IR after normalization. For details on how they differ from the views supplied by ACLNN callers, see [ACLNN constraints](docs/aclnnGroupedMatmulActivationWeightNz_en.md#constraints).

| Parameter | Input/Output/Attribute | Description | Data Type | Data Format |
| :--- | :---: | :--- | :--- | :---: |
| x | Input | Activation matrix with logical shape `(M,K)`. | FLOAT4_E2M1 | ND |
| x_scale | Input | Scale factor of the activation, with shape `(M,K/64,2)`. | FLOAT8_E8M0 | ND |
| group_list | Input | Expert grouping information, with shape `(E)`. | INT64 | ND |
| weight | Input | Dynamic TensorList with a length of 1, containing the weights of all experts. The logical shape is `(E,K,N)` when not transposed and `(E,N,K)` when transposed. | FLOAT4_E2M1 | FRACTAL_NZ |
| weight_scale | Input | Dynamic TensorList with a length of 1. The shape is `(E,K/64,N,2)` when not transposed and `(E,N,K/64,2)` when transposed. | FLOAT8_E8M0 | ND |
| bias | Input | Dynamic TensorList. Reserved matmul bias, which must currently be empty. | BFLOAT16 | ND |
| y | Output | SwiGLU result, with shape `(M,N/2)`. | BFLOAT16 | ND |
| dequant_mode | Optional attribute | Dequantization mode. The value 2 indicates MX dequantization. Default value: 2. | INT | - |
| dequant_dtype | Optional attribute | Data type of the intermediate matmul result. The value 0 indicates FLOAT32. Default value: 0. | INT | - |
| act_type | Optional attribute | Activation type. The value is `"swiglu"`. Default value: `"swiglu"`. | STRING | - |
| group_list_type | Optional attribute | The value is 0 or 1. The value 0 indicates cumulative end positions, and 1 indicates the number of tokens in each group. Default value: 0. | INT | - |
| tuning_config | Optional attribute | Reserved tuning parameter, which must currently be an empty list. Default value: `[]`. | LIST_INT | - |
| swiglu_mode | Optional attribute | Default value: 2, indicating SwiGLU that splits the input into front and back halves, applies clipping before activation, and applies alpha/bias. The value 0 is reserved for internal compatibility calls of the earlier WeightNzV3. Public APIs support only 2. | INT | - |
| clamp_limit | Optional attribute | Clipping upper limit, which must be a finite positive number. Default value: 7.0. | FLOAT | - |
| glu_alpha | Optional attribute | Scaling coefficient of the sigmoid input, which must be a finite number. Default value: 1.702. | FLOAT | - |
| glu_bias | Optional attribute | Bias of the linear branch, which must be a finite number. Default value: 1.0. | FLOAT | - |
| transpose_weight | Optional attribute | Default value: false. false indicates the `(E,K,N)` view of the weight, and true indicates the `(E,N,K)` view. weight_scale must use the corresponding layout. ACLNN infers this attribute from the view. | BOOL | - |

## Constraints

- Grouping is supported only along the M axis. `M` must be positive. `K` and `N` must be positive multiples of 128. The number of experts `E` must be in the range `[1,1024]`.
- For non-quantized ND inputs, `M`, `K`, and `N` must each be at most `2147483647`. The weight element count `E × K × N` must fit in a signed 64-bit integer.
- For MXFP4 inputs, each of the `weight` and `weight_scale` lists must contain a single tensor holding the data for all `E` experts.
- When `group_list_type=0`, the cumulative end positions must be non-negative and non-decreasing, and the last position must not exceed `M`. When `group_list_type=1`, the token counts must be non-negative and their sum must not exceed `M`. Empty groups are allowed.
- For non-quantized ND inputs, let `S` be the number of rows covered by the groups. The operator accepts `0 ≤ S ≤ M` and allocates all `M` output rows. Only `y[:S]` is valid. For MXFP4 inputs, a CPU `group_list` passed through the PyTorch API must cover all `M` rows.
- The PyTorch API uses `activation_type` and does not expose `dequant_mode`, `dequant_dtype`, or `transpose_weight`. For constraints on the CPU grouping list and input storage, see the [PyTorch API documentation](docs/torchapi_grouped_matmul_activation_en.md).

## Invocation

| Invocation Method | Invocation Sample | Description |
| :--- | :--- | :--- |
| aclnn API (FP16/BF16 ND) | [Invocation Example](docs/aclnnGroupedMatmulActivation_en.md#examples) | [aclnnGroupedMatmulActivation](docs/aclnnGroupedMatmulActivation_en.md) |
| aclnn API (MXFP4) | [Runnable Example](examples/arch35/test_aclnn_grouped_matmul_activation_weight_nz.cpp) | Use the two-stage [aclnnGroupedMatmulActivationWeightNz](docs/aclnnGroupedMatmulActivationWeightNz_en.md) API. See [Build and Run](examples/README_en.md). |
| PyTorch API | [Invocation Example](docs/torchapi_grouped_matmul_activation_en.md#examples) | Use the [grouped_matmul_activation](docs/torchapi_grouped_matmul_activation_en.md) API. |

To build the operator package, see [Build from Source](../../docs/en/install/quick_install.md).
