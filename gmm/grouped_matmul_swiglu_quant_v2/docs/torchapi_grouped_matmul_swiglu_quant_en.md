# grouped_matmul_swiglu_quant

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:31:57.316Z pushedAt=2026-11-25T07:56:02.110Z nl=2 -->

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

- **Description**:

  `cann_ops_transformer.grouped_matmul_swiglu_quant` fuses GroupedMatmul, dequant, SwiGLU, and quant. It supports the single-Tensor, MXFP8, or MX A8W4, weight FRACTAL_NZ use cases on Ascend 950PR&950DT products, and `swiglu_mode` must be explicitly set to 2.

- **Formula**:

  For each expert specified by `group_list`, GroupedMatmul is executed first and MX block dequantization is completed:

  $$C_i[m,n]=\sum_{k=0}^{K-1}\left(X_i[m,k]\cdot s_i^X[m,\lfloor k/32\rfloor]\right)\left(W_i[k,n]\cdot s_i^W[\lfloor k/32\rfloor,n]\right)$$

  Here $W_i$ is the logical `[K,N]` weight, and $s_i^X$ and $s_i^W$ are the decoded logical scales, with one scale shared by every 32 K elements. MX scaling occurs before the summation along the K direction, so the scale that varies with K cannot be moved after the matmul result for multiplication.

  Then $C_i$ is split equally along the last dimension into $x_{glu}$ and $x_{linear}$, and computed with `swiglu_mode=2`:

  $$x_{glu}=min(x_{glu}, clampLimit)$$

  $$x_{linear}=clip(x_{linear}, -clampLimit, clampLimit)$$

  $$S_i=x_{glu}\cdot sigmoid(gluAlpha\cdot x_{glu})\cdot(x_{linear}+gluBias)$$

  MX A8W4 optionally passes in an FP32 smooth factor `(E,N/2)`, in which case $T_i[m,j]=S_i[m,j]\times smooth\_scale[i,j]$; when not passed in, $T_i=S_i$. The MX A8W8 branch does not support smooth.

  Finally, $T_i$ is converted to BF16 with round-to-nearest-even, and every 32 elements along the output N axis form a group on which MXFP8 dynamic quantization is executed, outputting `y` and `y_scale`; every 64 elements store two E8M0 scales. Let the BF16 value in the group be $V_j$ and the maximum absolute value be $a=\max_j|V_j|$. The output type is fixed to `torch.float8_e4m3fn`, whose maximum finite value is 448. For a non-zero finite $a$ in the normal representable range, `scale_alg` determines the computation method of the shared scale:

  - `scale_alg=0` (OCP): uses the exponent of the maximum value, without upward carry.

    $$e_{\mathrm{OCP}}=\lfloor\log_2 a\rfloor-8,\qquad y\_scale=2^{e_{\mathrm{OCP}}}$$

  - `scale_alg=1` (cuBLAS): first divides by the maximum finite value of the target type, then rounds the exponent of the scale ratio upward.

    $$r=\frac{a}{448},\qquad e_{\mathrm{cuBLAS}}=\lceil\log_2 r\rceil,\qquad y\_scale=2^{e_{\mathrm{cuBLAS}}}$$

  Both algorithms use the shared scale of each group to quantize each element:

  $$y_j=\operatorname{cast}_{\mathrm{E4M3FN},\mathrm{rint}}\!\left(V_j\times\operatorname{BF16}\!\left(\frac{1}{y\_scale}\right)\right)$$

  The scale is stored as `torch_npu.float8_e8m0fnu`. `dst_type_max=0.0` indicates using the E4M3FN default maximum value 448, not dividing by 0.

## Prototype

```python
cann_ops_transformer.grouped_matmul_swiglu_quant(
    x,
    weight,
    weight_scale,
    x_scale,
    group_list,
    *,
    smooth_scale=None,
    weight_assist_matrix=None,
    bias=None,
    dequant_mode=2,
    dequant_dtype=6,
    quant_mode=2,
    quant_dtype=torch.float8_e4m3fn,
    group_list_type=0,
    tuning_config=None,
    x_dtype=None,
    weight_dtype=None,
    weight_scale_dtype=torch_npu.float8_e8m0fnu,
    x_scale_dtype=torch_npu.float8_e8m0fnu,
    swiglu_mode=None,
    clamp_limit=None,
    glu_alpha=None,
    glu_bias=None,
    round_mode="rint",
    scale_alg=0,
    dst_type_max=0.0,
) -> (Tensor, Tensor)
```

## Parameters

| Parameter | Type | Required/Optional | Description | Data Type | Dimension |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | Required | Left matrix. Only non-transpose input is supported. | `torch.float8_e4m3fn` | `(M, K)` |
| `weight` | List[Tensor] | Required | Right matrix TensorList. The length must be 1, and the only Tensor must be in FRACTAL_NZ format, with its first dimension containing all E experts. MX A8W8 supports non-transpose and transpose layouts; MX A8W4 only supports the transpose WeightNZ and the supporting transpose weight_scale view, and does not support any other non-contiguous view. | `torch.float8_e4m3fn`, or `torch.float4_e2m1fn_x2` (MX A8W4) | 3 dimensions. See the following table for the specific shape. |
| `weight_scale` | List[Tensor] | Required | MX quantization scale of `weight`. The TensorList length must be 1. The Tensor is carried by `torch.int8` or `torch.uint8` and parsed as E8M0 through `weight_scale_dtype`; the transpose attribute must be consistent with `weight`. | `torch.int8` or `torch.uint8` (logical type is `torch_npu.float8_e8m0fnu`) | 4 dimensions. See the following table for the specific shape. |
| `x_scale` | Tensor | Required | MX quantization scale of `x`. The Tensor is carried by `torch.int8` or `torch.uint8` and parsed as E8M0 through `x_scale_dtype`. | `torch.int8` or `torch.uint8` (logical type is `torch_npu.float8_e8m0fnu`) | `(M, ceil(K / 64), 2)` |
| `group_list` | Tensor | Required | Group information. The length is the number of experts E, and its semantics are determined by `group_list_type`. | `torch.int64` | `(E,)` |
| `smooth_scale` | Tensor | Optional | Smooth quantization factor. The default value is `None`. Only MX A8W4 supports it. It must be an ND Tensor on the same NPU as x, multiplied element-wise per expert; `(E,)` broadcast is not supported. For legacy MXFP8 it must still be `None`. | `torch.float32` | `(E,N/2)` |
| `weight_assist_matrix` | List[Tensor] | Optional | Weight assist matrix. The default value is `None`. Not supported in the current use case; only `None` or an empty List is supported. | - | - |
| `bias` | List[Tensor] | Optional | Matrix multiplication bias list. The default value is `None`. The API is consistent with GroupedMatmul; a valid bias is not supported in the current use case, and only `None` or an empty List is supported. | - | - |
| `dequant_mode` | int | Optional | Dequantization mode. The default value is 2. Currently only 2 is supported, indicating MX dequantization. | - | - |
| `dequant_dtype` | torch.dtype/int | Optional | Intermediate result type of GroupedMatmul. The default value is `6` (indicating `torch.float32`). | - | - |
| `quant_mode` | int | Optional | Output quantization mode. The default value is 2. Currently only 2 is supported, indicating MX quantization. | - | - |
| `quant_dtype` | torch.dtype/int | Optional | Data type of the output `y`. The default value is `torch.float8_e4m3fn`; when `None` is explicitly passed in, this default type is used. Currently only `torch.float8_e4m3fn` is supported; `torch.int8`, `torch.float8_e5m2`, and their corresponding numeric enums are not supported. | - | - |
| `group_list_type` | int | Optional | Interpretation method of `group_list`. The default value is 0, where 0 indicates cumsum and 1 indicates count. | - | - |
| `tuning_config` | List[int] | Optional | Tuning parameter. The default value is `None`. Not supported in the current use case; only `None` or an empty List is supported. | - | - |
| `x_dtype` | torch.dtype/int | Optional | Logical data type of `x`. The default value is `None`. Not required in the MXFP8 use case; when explicitly passed in, only `torch.float8_e4m3fn` is supported. | - | - |
| `weight_dtype` | torch.dtype/int | Optional | Logical data type of `weight`. The default value is `None`. Not required in the MXFP8 use case; MX A8W4 can use the native `torch.float4_e2m1fn_x2`, or int8/uint8 packed storage with `torch_npu.float4_e2m1fn_x2` explicitly specified. Each byte carries two FP4 values, and the bridge layer performs no numeric conversion or reordering. | - | - |
| `weight_scale_dtype` | torch.dtype/int | Optional | Logical data type of `weight_scale`. The default value is `torch_npu.float8_e8m0fnu`, and currently only this type is supported. | - | - |
| `x_scale_dtype` | torch.dtype/int | Optional | Logical data type of `x_scale`. The default value is `torch_npu.float8_e8m0fnu`, and currently only this type is supported. | - | - |
| `swiglu_mode` | int | Optional | SwiGLU computation mode. The default value is `None`. The current Torch Extension requires explicitly passing in 2: split equally along the last dimension, with the first half as the activation branch and the second half as the linear branch. | - | - |
| `clamp_limit` | float | Optional | SwiGLU clipping upper limit. The default value is `None`, in which case 7.0 is used. It must be a finite value representable by `torch.float32` and still greater than 0 after conversion; the activation branch upper limit is `clamp_limit`, and the linear branch range is `[-clamp_limit, clamp_limit]`. | - | - |
| `glu_alpha` | float | Optional | Scaling factor of the Sigmoid input. The default value is `None`, in which case 1.702 is used. It must be a finite value representable by `torch.float32`. | - | - |
| `glu_bias` | float | Optional | Bias of the linear branch. The default value is `None`, in which case 1.0 is used. It must be a finite value representable by `torch.float32`. | - | - |
| `round_mode` | str | Optional | MX quantization rounding mode. The default value is `"rint"`. `"rint"` or an empty string (treated as `"rint"`) is supported; embedded NUL characters or `None` are not accepted. | - | - |
| `scale_alg` | int | Optional | MX quantization scale algorithm. The default value is 0, where 0 indicates the OCP implementation and 1 indicates the cuBLAS implementation; currently the MXFP8 output only supports 0 or 1. | - | - |
| `dst_type_max` | float | Optional | Indicates the maximum value of the target data type. The default value is 0.0. Currently the MXFP8 output only supports 0.0. | - | - |

The shape and layout requirements of the tensors are as follows:

| Parameter | shape |
| --- | --- |
| `x` | `(M, K)` |
| `x_scale` | `(M, ceil(K / 64), 2)` |
| `group_list` | `(E,)` |
| `y` | `(M, N / 2)` |
| `y_scale` | `(M, ceil((N / 2) / 64), 2)` |

### MXFP8 weight layout

`source shape` refers to the source Tensor shape before constructing the transpose view, `view shape` refers to the actual Tensor shape passed in, `view stride` refers to the element offset when the index of each dimension increases by 1, and `storage shape` refers to the underlying storage shape. The view stride in the table is used to distinguish transpose and non-transpose layouts.

| Parameter | Use Case | source shape | view shape | view stride | storage shape |
| --- | --- | --- | --- | --- | --- |
| `weight` | Non-transpose | `(E, K, N)` | `(E, K, N)` | `(K * N, N, 1)` | `(E, ceil(N / 32), ceil(K / 16), 16, 32)` |
| `weight` | Transpose | `(E, N, K)` | `(E, K, N)` | `(K * N, 1, K)` | `(E, ceil(K / 32), ceil(N / 16), 16, 32)` |
| `weight_scale` | Non-transpose | `(E, ceil(K / 64), N, 2)` | `(E, ceil(K / 64), N, 2)` | `(ceil(K / 64) * N * 2, N * 2, 2, 1)` | `(E, ceil(K / 64), N, 2)` |
| `weight_scale` | Transpose | `(E, N, ceil(K / 64), 2)` | `(E, ceil(K / 64), N, 2)` | `(N * ceil(K / 64) * 2, 2, ceil(K / 64) * 2, 1)` | `(E, N, ceil(K / 64), 2)` |

In the transpose use case, first execute `npu_format_cast(..., 29)` on the source `weight` of shape `(E, N, K)`, then execute `transpose(-1, -2)`; execute `transpose(-3, -2)` on the source `weight_scale` of shape `(E, N, ceil(K / 64), 2)`. Therefore, the transpose and non-transpose Tensors passed in have the same view shape, but different view strides and storage layouts.

### MX A8W4 weight layout

`x` is E4M3FN, `weight` is E2M1, and the output is E4M3FN/E8M0. Both K and the full N must be multiples of 128.

MX A8W4 only supports the transpose weight and the supporting transpose weight_scale. In the following table, the source shape, view shape, and view stride of weight are counted by Torch packed elements (two FP4 per byte), and the storage shape is counted by ACL logical FP4 elements.

| Parameter | Use Case | source shape | view shape | view stride | storage shape |
| --- | --- | --- | --- | --- | --- |
| `weight` | Transpose | `(E, N, K / 2)` | `(E, K / 2, N)` | `(N * K / 2, 1, K / 2)` | `(E, K / 64, N / 16, 16, 64)` |
| `weight_scale` | Transpose | `(E, N, K / 64, 2)` | `(E, K / 64, N, 2)` | `(N * K / 64 * 2, 2, K / 64 * 2, 1)` | `(E, N, K / 64, 2)` |

In the transpose use case, first execute `npu_format_cast(..., 29)` on the packed source `weight` of shape `(E, N, K / 2)`, then execute `transpose(-1, -2)`; execute `transpose(-3, -2)` on the source `weight_scale` of shape `(E, N, K / 64, 2)`. The ACL logical view shape of weight is `(E, K, N)`.

The following example uses INT8 to carry the packed FP4 weight and specifies the logical type through `weight_dtype=torch_npu.float4_e2m1fn_x2`.

```python
import math
import torch
import torch_npu
import cann_ops_transformer

E, M, K, N = 4, 17, 128, 384
x = torch.randint(-4, 5, (M, K), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
x_scale = torch.full((M, math.ceil(K / 64), 2), 127, dtype=torch.uint8).npu()
group_list = torch.tensor([0, 8, 0, 9], dtype=torch.int64).npu()
smooth_scale = torch.ones((E, N // 2), dtype=torch.float32).npu()

for transpose_weight in (True,):
    packed_shape = (E, N, K // 2) if transpose_weight else (E, K, N // 2)
    source = torch.randint(-128, 128, packed_shape, dtype=torch.int8).npu()
    weight = torch_npu.npu_format_cast(source, 29)
    scale_shape = (E, N, math.ceil(K / 64), 2) if transpose_weight else (E, math.ceil(K / 64), N, 2)
    weight_scale = torch.full(scale_shape, 127, dtype=torch.uint8).npu()
    if transpose_weight:
        weight = weight.transpose(-1, -2)
        weight_scale = weight_scale.transpose(-3, -2)
    y, y_scale = cann_ops_transformer.grouped_matmul_swiglu_quant(
        x, [weight], [weight_scale], x_scale, group_list,
        swiglu_mode=2, group_list_type=1, smooth_scale=smooth_scale,
        weight_dtype=torch_npu.float4_e2m1fn_x2,
    )
    torch.npu.synchronize()
    print(y.shape, y_scale.shape)
```

Pass `None` when smooth is not required.

## Return Values

| Return Value | Return Value Type | Required/Optional | Description | Data Type | Dimension |
| --- | --- | --- | --- | --- | --- |
| `y` | Tensor | Required | MXFP8 quantization result after SwiGLU computation. | `torch.float8_e4m3fn` | 2 |
| `y_scale` | Tensor | Required | MX quantization scale corresponding to `y`. | `torch_npu.float8_e8m0fnu` | 3 |

## Constraints

- Applicable use cases: both training and inference use cases are supported.
- Call method: single-operator mode call is supported.
- When `group_list_type=0`, `group_list` indicates the cumulative end position of each group on the M axis, and the values must be non-negative, monotonically non-decreasing, and not greater than M; when `group_list_type=1`, `group_list` indicates the M-axis length of each group, and the values must be non-negative with the sum not greater than M. The `y` region not specified by `group_list` does not participate in the computation. The corresponding `y_scale` is filled with 0 in odd use cases.

The value constraints of each dimension are as follows, consistent with the ACLNN API:

| Dimension | Meaning | Value Constraint |
| --- | --- | --- |
| `E` | Number of experts. | Integer, with a range of `[1, 1024]`. |
| `M` | Number of rows of `x`, that is, the total number of tokens. | For MXFP8, a non-negative integer, supporting the empty Tensor with `M=0`; for MX A8W4, a positive integer. |
| `K` | Matrix multiplication reduction dimension of `x` and the logical weight, that is, the number of input features. | For MXFP8, a positive integer with no additional alignment requirement; for MX A8W4, it must be a multiple of 128. |
| `N` | Number of columns of the GroupedMatmul result, that is, the width before SwiGLU splitting. | For MXFP8, a positive multiple of 64; for MX A8W4, a positive multiple of 128. The SwiGLU output width is `N / 2`. |

## Deterministic Computation

Deterministic computation is supported by default.

## Calling Instructions

- MXFP8 weight FRACTAL_NZ single-operator mode call:

  ```python
  import math
  import torch
  import torch_npu
  import cann_ops_transformer

  E = 1
  M = 64
  K = 128
  N = 128

  x = torch.randint(-4, 5, (M, K), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
  weight = torch.randint(-4, 5, (E, K, N), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
  weight = torch_npu.npu_format_cast(weight, 29, customize_dtype=torch.float8_e4m3fn)
  weight_scale = torch.randint(
      120, 127, (E, math.ceil(K / 64), N, 2), dtype=torch.int8
  ).npu()
  x_scale = torch.randint(
      120, 127, (M, math.ceil(K / 64), 2), dtype=torch.int8
  ).npu()
  group_list = torch.tensor([M], dtype=torch.int64).npu()

  y, y_scale = cann_ops_transformer.grouped_matmul_swiglu_quant(
      x,
      [weight],
      [weight_scale],
      x_scale,
      group_list,
      swiglu_mode=2,
      weight_scale_dtype=torch_npu.float8_e8m0fnu,
      x_scale_dtype=torch_npu.float8_e8m0fnu,
      scale_alg=0,
  )
  torch.npu.synchronize()
  print(y.shape, y.dtype, y_scale.shape, y_scale.dtype)
  ```

- For transpose weight input, first create the source Tensor with `(E, N, K)`, then execute
  `npu_format_cast(..., 29).transpose(-1, -2)`; for `weight_scale`, first create the source Tensor with
  `(E, N, ceil(K / 64), 2)`, then execute `transpose(-3, -2)`. For example:

  ```python
  weight_source = torch.randint(
      -4, 5, (E, N, K), dtype=torch.int8
  ).to(torch.float8_e4m3fn).npu()
  weight = torch_npu.npu_format_cast(
      weight_source, 29, customize_dtype=torch.float8_e4m3fn
  ).transpose(-1, -2)
  weight_scale_source = torch.randint(
      120, 127, (E, N, math.ceil(K / 64), 2), dtype=torch.int8
  ).npu()
  weight_scale = weight_scale_source.transpose(-3, -2)
  ```
