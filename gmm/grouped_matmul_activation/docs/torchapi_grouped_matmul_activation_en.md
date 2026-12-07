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

Fuses grouped matrix multiplication (GMM) and Swish-gated linear unit (SwiGLU) activation for expert forward computation in mixture-of-experts networks, and directly outputs BF16 results.

Performs matrix multiplication for each expert specified by `group_list`. Each float8_e8m0 scaling factor in `x_scale` and `weight_scale` applies to 32 consecutive elements on the K axis. The view shape of the matrix multiplication result `C` is `(M,N)`.

`swiglu_mode=2` indicates splitting in half (front and back) along the N axis: the front half serves as the activation branch, which is clipped at the upper limit first and then activated; the back half serves as the linear branch, which is symmetrically clipped and then has bias added. The formula is:

$$
u = \min(C[..., :N/2], clamp\_limit)
$$

$$
v = \operatorname{clip}(C[..., N/2:],-clamp\_limit,clamp\_limit)+glu\_bias
$$

$$
y = \operatorname{Cast}_{BF16}\left(\frac{u}{1+\exp(-glu\_alpha\times u)}\times v\right)
$$

`M` is the total number of input tokens, `K` is the input feature dimension, `N` is the matrix multiplication output dimension, and `E` is the number of experts. Matrix multiplication and SwiGLU use FP32 intermediate results, which are finally converted to BF16 without producing an output scale.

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

The following table lists both the view shape and the storage shape. Each byte carries two float4_e2m1 elements or one float8_e8m0 element.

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
| y | Tensor | Required | SwiGLU computation result. ND format. | torch.bfloat16 | `(M,N/2)` |

## Constraints

- Currently only the single operator mode is supported.
- M must be greater than 0. K and N must be positive numbers and 128-aligned.
- The logical K of x and weight must be consistent.
- The number of experts E ranges from `[1,1024]`. When `group_list_type=0`, the group list must be non-negative and monotonically non-decreasing, and the last value must not exceed M. When `group_list_type=1`, the token count of each group must be non-negative and the sum must not exceed M. A token count of 0 is allowed for an expert.
- The construction methods of weight and weightScale are as follows:

| Use Case | Weight Construction Method | weight_scale Construction Method |
| --- | --- | --- |
| Non-transpose | First construct the packed weight tensor as `(E,K,N/2)`, then convert it to FRACTAL_NZ. | Construct as `(E,K/64,N,2)`. |
| Transpose | First construct the packed weight tensor as `(E,N,K/2)` and convert it to FRACTAL_NZ, then use `transpose(1,2)` to obtain the passed view. | First construct as `(E,N,K/64,2)`, then use `permute(0,2,1,3)` to obtain the matching view. |

- Inputs with inconsistent transpose states of weight and weightScale are not supported.

## Deterministic Computation

Defaults to a deterministic implementation.

## Examples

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
