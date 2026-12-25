# grouped_matmul_activation

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:27:35.004Z pushedAt=2026-11-25T07:56:02.074Z nl=2 -->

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

Fuses grouped matrix multiplication (GMM) and Swish-gated linear unit (SwiGLU) activation for expert forward computation in mixture-of-experts networks.

The operator multiplies the matrices for each expert specified by `group_list`. FP16 and BF16 ND inputs enter the matrix multiplication directly. For MXFP4 inputs each float8_e8m0 scale applies to 32 consecutive elements along K. Both paths produce a matrix product `C` of shape `(M,N)`.

`swiglu_mode=2` indicates splitting in half (front and back) along the N axis: the front half serves as the activation branch, which is clipped at the upper limit first and then activated; the back half serves as the linear branch, which is symmetrically clipped and then has bias added. The formula is:

$$
u = \min(C[..., :N/2], clamp\_limit)
$$

$$
v = \operatorname{clip}(C[..., N/2:],-clamp\_limit,clamp\_limit)+glu\_bias
$$

$$
y = \operatorname{Cast}_{T}\left(\frac{u}{1+\exp(-glu\_alpha\times u)}\times v\right)
$$

`M` is the total number of input tokens, `K` is the input feature dimension, `N` is the matrix multiplication output dimension, and `E` is the number of experts. Matrix multiplication and SwiGLU use FP32 intermediate results. The output type $T$ matches `x` for non-quantized ND inputs and is BF16 for MXFP4 inputs. Neither path produces an output scale.

## Prototype

```python
cann_ops_transformer.grouped_matmul_activation(
    x,
    x_scale,
    group_list,
    weight,
    weight_scale,
    *,
    bias=None,
    activation_type="swiglu",
    group_list_type=0,
    tuning_config=None,
    swiglu_mode=2,
    clamp_limit=7.0,
    glu_alpha=1.702,
    glu_bias=1.0,
    x_dtype=None,
    weight_dtype=None,
    x_scale_dtype=None,
    weight_scale_dtype=None,
) -> Tensor
```

## Parameters

For **FP16 or BF16 ND inputs**, call `grouped_matmul_activation(x, None, group_list, [w], None)`. The ND tensors `x[M,K]`, `w[E,K,N]` and `y[M,N/2]` must all have the same dtype, either `torch.float16` or `torch.bfloat16`. To use a transposed weight, apply `transpose(1, 2)` to contiguous `[E,N,K]` storage so that the logical shape passed to the operator is still `[E,K,N]`. A tensor of shape `(0,)` also represents an absent `x_scale`, and an empty list is accepted for `weight_scale`. Leave all four dtype overrides at their default value of `None`.

The input storage types, shapes and scales in the following table apply to **MXFP4 WeightNZ**. The grouping and SwiGLU parameters apply to both paths.

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | Required | Activation matrix. View shape is `(M,K)`, ND format. Empty tensors are not supported. | torch_npu.float4_e2m1fn_x2 (can be carried by torch.int8 or torch.uint8) | `(M,K/2)` |
| x_scale | Tensor | Required | Scaling factor of the activation. ND format. Empty tensors are not supported. | torch_npu.float8_e8m0fnu (can be carried by torch.int8 or torch.uint8) | `(M,K/64,2)` |
| group_list | Tensor | Required | Expert grouping information. ND format. Can be on the CPU or on the same NPU as x. Empty tensors are not supported. | torch.int64 | `(E)` |
| weight | List[Tensor] | Required | Weight list of length 1. The tensor is in FRACTAL_NZ format and contains all experts. Empty tensors are not supported. | torch_npu.float4_e2m1fn_x2 (can be carried by torch.int8 or torch.uint8) | Non-transpose `(E,K,N/2)`; transpose view `(E,K/2,N)` |
| weight_scale | List[Tensor] | Required | Weight scaling factor list of length 1. ND format. The stride must be adjusted accordingly when transposed. Empty tensors are not supported. | torch_npu.float8_e8m0fnu (can be carried by torch.int8 or torch.uint8) | `(E,K/64,N,2)` |
| bias | List[Tensor] | Optional | Reserved matrix multiplication bias. Only None or an empty list is supported. Defaults to None. | - | - |
| activation_type | str | Optional | Activation type. Only `"swiglu"` is supported. Defaults to `"swiglu"`. | - | - |
| group_list_type | int | Optional | 0 indicates cumulative end positions, 1 indicates the token count of each group. Defaults to 0. | - | - |
| tuning_config | List[int] | Optional | Reserved tuning configuration. Only None or an empty list is supported. Defaults to None. | - | - |
| swiglu_mode | int | Optional | Only 2 is supported. Indicates SwiGLU with front-back split, clip-then-activate, and applied alpha/bias. Defaults to 2. | - | - |
| clamp_limit | float | Optional | Clipping upper limit. Must be a positive finite number not exceeding the maximum finite value of FLOAT32. Must be greater than 0 after conversion to FLOAT32. Defaults to 7.0. | - | - |
| glu_alpha | float | Optional | Sigmoid input scaling factor. Must be a finite number whose absolute value does not exceed the maximum finite value of FLOAT32. Defaults to 1.702. | - | - |
| glu_bias | float | Optional | Linear branch bias. Must be a finite number whose absolute value does not exceed the maximum finite value of FLOAT32. Defaults to 1.0. | - | - |
| x_dtype | dtype or int | Optional | Actual data type of x. Supports `torch_npu.float4_e2m1fn_x2` or integer `296`. Defaults to None, which uses the float4_e2m1 interpretation. | - | - |
| weight_dtype | dtype or int | Optional | Actual data type of weight. Supports `torch_npu.float4_e2m1fn_x2` or integer `296`. Defaults to None, which uses the float4_e2m1 interpretation. | - | - |
| x_scale_dtype | dtype or int | Optional | Actual data type of x_scale. Supports `torch_npu.float8_e8m0fnu` or integer `293`. Defaults to None, which uses the float8_e8m0 interpretation. | - | - |
| weight_scale_dtype | dtype or int | Optional | Actual data type of weight_scale. Supports `torch_npu.float8_e8m0fnu` or integer `293`. Defaults to None, which uses the float8_e8m0 interpretation. | - | - |

### Tensor Data Type, Shape, and Format

The following table lists the view and storage shapes for MXFP4 WeightNZ. Each byte carries two float4_e2m1 elements or one float8_e8m0 element.

| Parameter | Logical Data Type | View Shape | Storage Shape | Data Format |
| --- | --- | --- | --- | --- |
| x | `torch_npu.float4_e2m1fn_x2` | `(M,K)` | `(M,K/2)` | ND |
| x_scale | `torch_npu.float8_e8m0fnu` | `(M,K/64,2)` | `(M,K/64,2)` | ND |
| weight | `torch_npu.float4_e2m1fn_x2` | `(E,K,N)` | Non-transpose: `(E,K,N/2)`; transpose view: `(E,K/2,N)` | FRACTAL_NZ |
| weight_scale | `torch_npu.float8_e8m0fnu` | `(E,K/64,N,2)` | `(E,K/64,N,2)` | ND |
| group_list | `torch.int64` | `(E,)` | `(E,)` | ND |
| y | `torch.bfloat16` | `(M,N/2)` | `(M,N/2)` | ND |

## Return Values

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (Shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | Required | SwiGLU result in ND format. | Same as `x` for ND inputs (`torch.float16` or `torch.bfloat16`). MXFP4 returns `torch.bfloat16`. | `(M,N/2)` |

## Constraints

- Currently only the single operator mode is supported.
- M must be greater than 0. K and N must be positive numbers and 128-aligned.
- For non-quantized ND inputs, `M`, `K` and `N` must each be at most `2147483647`. The weight element count `E × K × N` must fit in a signed 64-bit integer.
- The logical K of x and weight must be consistent.
- The number of experts E ranges from `[1,1024]`. When `group_list_type=0`, the group list must be non-negative and monotonically non-decreasing, and the last value must not exceed M. When `group_list_type=1`, the token count of each group must be non-negative and the sum must not exceed M. An expert may have zero tokens.
- For non-quantized ND inputs, let `S` be the final cumulative end position (type 0) or the sum of token counts (type 1). The operator accepts `0 ≤ S ≤ M` and allocates all `M` rows. Only `y[:S]` is valid. Do not use the remaining rows.
- For MXFP4 inputs, a CPU `group_list` must cover all `M` rows.
- For MXFP4, transpose both `weight` and `weight_scale` together or leave both untransposed. The table shows how to construct each layout.

| Use Case | Weight Construction Method | weight_scale Construction Method |
| --- | --- | --- |
| Non-transpose | First construct the packed weight tensor as `(E,K,N/2)`, then convert it to FRACTAL_NZ. | Construct as `(E,K/64,N,2)`. |
| Transpose | First construct the packed weight tensor as `(E,N,K/2)` and convert it to FRACTAL_NZ, then use `transpose(1,2)` to obtain the passed view. | First construct as `(E,N,K/64,2)`, then use `permute(0,2,1,3)` to obtain the matching view. |

## Deterministic Computation

Defaults to a deterministic implementation.

## Examples

### Non-quantized ND

This example uses FP16 and covers three of the four rows. Set `dtype = torch.bfloat16` to run the BF16 path.

```python
import torch
import torch_npu
import cann_ops_transformer

dtype = torch.float16
x = torch.ones((4, 128), dtype=dtype, device="npu")
w = torch.ones((3, 128, 384), dtype=dtype, device="npu")
group_list = torch.tensor([1, 0, 2], dtype=torch.int64)
y = cann_ops_transformer.grouped_matmul_activation(
    x, None, group_list, [w], None, group_list_type=1
)
assert y.shape == (4, 192) and y.dtype == dtype
print(y[:3])
```

### MXFP4 WeightNZ

The following is a single operator call example with non-transpose weights. The input is random float4_e2m1 encoding.

```python
import torch
import torch_npu
import cann_ops_transformer

M, K, N, E = 32, 128, 128, 1
torch.manual_seed(0)

# Each byte carries two FP4 elements. float8_e8m0 encoding 127 indicates scale=1.
x = torch.randint(-128, 128, (M, K // 2), dtype=torch.int8, device="npu")
x_scale = torch.full((M, K // 64, 2), 127, dtype=torch.uint8, device="npu")
weight = torch.randint(-128, 128, (E, K, N // 2), dtype=torch.int8, device="npu")
weight = torch_npu.npu_format_cast(weight, 29)
weight_scale = torch.full((E, K // 64, N, 2), 127, dtype=torch.uint8, device="npu")
group_list = torch.tensor([M], dtype=torch.int64, device="npu")

# Fused front-back split, clipping, and SwiGLU computation. Directly returns one BF16 output.
y = cann_ops_transformer.grouped_matmul_activation(
    x,
    x_scale,
    group_list,
    [weight],
    [weight_scale],
    activation_type="swiglu",
    group_list_type=0,
    swiglu_mode=2,
    clamp_limit=7.0,
    glu_alpha=1.702,
    glu_bias=1.0,
    x_dtype=torch_npu.float4_e2m1fn_x2,
    weight_dtype=torch_npu.float4_e2m1fn_x2,
    x_scale_dtype=torch_npu.float8_e8m0fnu,
    weight_scale_dtype=torch_npu.float8_e8m0fnu,
)

assert y.dtype == torch.bfloat16
assert tuple(y.shape) == (M, N // 2)
```
