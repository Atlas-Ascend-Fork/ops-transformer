# flash\_attn\_grad

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T09:18:46.944Z -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Not supported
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

- **Description**:

  `flash_attn_grad` is a `cann_ops_transformer` extension API based on `TorchNPU`. It computes the backward result of Flash Attention. Based on the forward computation results `softmax_lse` and `attn_out` and the upstream gradient `dout`, the API computes the gradients `dq`, `dk`, and `dv` of Query, Key, and Value.

  Before calling this API, call `flash_attn_metadata` to generate the `metadata` required for backward computation. When generating the metadata, set `is_grad_enabled=True`, and the shape, layout, mask, and sequence length related parameters of the two APIs must be consistent.

  Pass the same `dropout_p` to metadata, forward and standalone backward. Autograd reuses the forward probability and device RNG tensors. Pass the same optional `seed` and `offset` tensors to forward and standalone backward. Each has dtype `uint64` and shape `[1]` on the query device. Omitting either tensor sets its value to zero. Omit both when `dropout_p=0`. `attn_out` must include dropout, and `softmax_lse` describes the original softmax.

- **Formula**:

  The forward computation is:

  $$
  S=scale\cdot QK^T
  $$

  $$
  P_{ij}=\exp(S_{ij}-softmax\_lse_i)
  $$

  When dropout is enabled, the backward operator regenerates the binary keep mask `dropout_mask` internally by replaying the forward Philox sequence with the same `seed` and `offset` and applying the same `dropout_p`. Within each KV head, BSND/TND order query positions before group heads, while BNSD orders group heads before query positions. The retention probability in the formula is the FP32 value $1-\mathrm{dropout\_p}$. With dropout disabled, the formulas use `dropout_p=0` and an all-ones mask.

  $$
  Y = \left(P \odot dropout\_mask / (1 - dropout\_p)\right)V
  $$

  The backward computation is:

  $$
  dV = \left(P \odot dropout\_mask / (1 - dropout\_p)\right)^T dY
  $$

  $$
  dP = (dY V^T) \odot dropout\_mask / (1 - dropout\_p)
  $$

  $$
  sfmg=rowsum(dY\odot Y)
  $$

  $$
  dS=P\odot(dP-sfmg)
  $$

  $$
  dQ=scale\cdot(dS\cdot K)
  $$

  $$
  dK=scale\cdot(dS^T\cdot Q)
  $$

  Here, $Q$, $K$, and $V$ correspond to inputs `q`, `k`, and `v` respectively, $Y$ corresponds to `attn_out`, and $dY$ corresponds to `dout`. When `softmax_scale` is not 0, $scale$ is set to `softmax_scale`; when it is 0, $scale=1/\sqrt{D}$.

> [!NOTE]
>
> B indicates the batch size. S1 indicates the sequence length of Query. S2 indicates the sequence length of Key/Value. N1 indicates the number of Query heads. N2 indicates the number of Key/Value heads. D indicates the head dim of Query/Key. Dv indicates the head dim of Value/output. T1 indicates the cumulative sum of Query sequence lengths across batches. T2 indicates the cumulative sum of Key/Value sequence lengths across batches. In GQA use cases, N1 is an integer multiple of N2.

## Function Prototype

```python
cann_ops_transformer.flash_attn_grad(
    q,
    k,
    v,
    dout,
    attn_out,
    softmax_lse,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    sinks=None,
    attn_mask=None,
    metadata=None,
    softmax_scale=0.0,
    mask_mode=0,
    win_left=-1,
    win_right=-1,
    max_seqlen_q=-1,
    max_seqlen_kv=-1,
    layout_q="BSND",
    layout_kv="BSND",
    layout_out="BSND",
    dropout_p=0.0,
    seed=None,
    offset=None,
) -> (Tensor, Tensor, Tensor, Tensor)
```

The currently registered PyTorch schema does not use the `*` separator. Therefore, parameters from `cu_seqlens_q` onward can be passed in either by position or by keyword. It is recommended to pass in optional parameters by keyword.

## Mask Mode

`mask_mode` is an integer. Strings such as `"CAUSAL"` are not supported. This API does not provide a `MaskMode` enum. The following values are supported:

| Value | Meaning | `win_left` / `win_right` | `attn_mask` requirement |
| :---: | :--- | :--- | :--- |
| 0 | Dense, full computation mode (default value) | Both are -1 | Must be None |
| 3 | Causal, right-bottom aligned causal mask | Both are -1 | Must provide the following compressed mask template |
| 4 | Sliding Window, right-bottom aligned sliding window | Each side is -1 or a non-negative integer; -1 indicates that the side is unlimited | When either side is a finite window, the following template must be provided; when both sides are -1, it is equivalent to Dense and may be omitted, and when passed in, it does not participate in mask computation |

### Compressed Mask Input

When `attn_mask` is required, pass in a strictly upper-triangular int8 template with shape (2048, 2048) located on the same NPU device as the other inputs, where 1 indicates masking and 0 indicates keeping:

```python
attn_mask = torch.triu(
    torch.ones((2048, 2048), dtype=torch.int8, device=q.device),
    diagonal=1,
)
```

This template applies to `mask_mode=3` and to `mask_mode=4` when a mask is required. It is not an arbitrary business mask constructed from the actual S1/S2. The window range is specified by `win_left` and `win_right`.

### Valid Positions and Alignment Rules

Let the valid Q/KV length of a batch be `Lq`/`Lkv`, and let the position indices within the valid sequence be `i`/`j`, both starting from 0. The side for which `seqused` is not provided uses the full sequence length of that side. The full length of TND is the difference between adjacent `cu_seqlens` elements.

- `mask_mode=0`: Keep all valid Q/KV paired positions.
- `mask_mode=3`: Keep positions where `j <= i + Lkv - Lq`.
- `mask_mode=4`: Use `i + Lkv - Lq` as the window center. A finite left side requires `j >= i + Lkv - Lq - win_left`, and a finite right side requires `j <= i + Lkv - Lq + win_right`, with both boundaries inclusive. A side with value -1 imposes no window restriction.

The above conditions are all intersected with `0 <= i < Lq` and `0 <= j < Lkv`. When `seqused` is used, the mask is aligned by the valid length, not by the physical length that includes the unused tail.

## Parameters

| Name | Type | Required/Optional | Description | Data Type | Data Format | Dimension |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| q | Tensor | Required | Q in the formula. | bfloat16/float16 | ND | <ul><li>BSND: (B, S1, N1, D)</li><li>BNSD: (B, N1, S1, D)</li><li>TND: (T1, N1, D)</li></ul> |
| k | Tensor | Required | K in the formula. | bfloat16/float16 | ND | <ul><li>BSND: (B, S2, N2, D)</li><li>BNSD: (B, N2, S2, D)</li><li>TND: (T2, N2, D)</li></ul> |
| v | Tensor | Required | V in the formula. | bfloat16/float16 | ND | <ul><li>BSND: (B, S2, N2, Dv)</li><li>BNSD: (B, N2, S2, Dv)</li><li>TND: (T2, N2, Dv)</li></ul> |
| dout | Tensor | Required | dY in the formula, the upstream gradient of the forward output. | bfloat16/float16 | ND | <ul><li>BSND: (B, S1, N1, Dv)</li><li>BNSD: (B, N1, S1, Dv)</li><li>TND: (T1, N1, Dv)</li></ul> |
| attn_out | Tensor | Required | Y in the formula, i.e., the attention output returned by the forward API. | bfloat16/float16 | ND | Same shape as `dout` |
| softmax_lse | Tensor | Required | Log-sum-exp result returned by the forward API when `return_softmax_lse=True`. | float32 | ND | <ul><li>BSND/BNSD: (B, N1, S1)</li><li>TND: (N1, T1)</li></ul> |
| cu_seqlens_q | Tensor | Optional | Cumulative sequence lengths of Q under the TND layout. The first element must be 0, and the last element is equal to T1. Must be passed when `layout_q` is TND; not supported when `layout_q` is not TND. Default value is None. | int32 | ND | (B+1,) |
| cu_seqlens_kv | Tensor | Optional | Cumulative sequence lengths of KV under the TND layout. The first element must be 0, and the last element is equal to T2. Must be passed when `layout_kv` is TND; not supported when `layout_kv` is not TND. Default value is None. | int32 | ND | (B+1,) |
| seqused_q | Tensor | Optional | Actual sequence lengths of Q used by each batch. Default value is None. | int32 | ND | (B,) |
| seqused_kv | Tensor | Optional | Actual sequence lengths of KV used by each batch. Default value is None. | int32 | ND | (B,) |
| sinks | Tensor | Optional | Sink parameter, used to improve the numerical stability of self-attention computation. Default value is None. | float32 | ND | (N1,) |
| attn_mask | Tensor | Optional | Compressed mask template. Default value is None. Must be provided when `mask_mode=3` and when `mask_mode=4`; not supported when `mask_mode=0`. | int8 | ND | (2048, 2048) |
| metadata | Tensor | Optional | FAG task splitting data generated by `flash_attn_metadata`. Optional in the schema, but must be passed in actual calls. | int32 | ND | Shape dynamically computed based on batch size and N2 |
| softmax_scale | float | Optional | Softmax scaling coefficient. Default value is 0.0, indicating use of $1/\sqrt{D}$ | float32 | - | - |
| mask_mode | int/MaskMode | Optional | Mask mode. Supports passing in the enumeration or the corresponding int value. For the enumeration definition, see "mask_mode Enumeration". Default value is 0. | int32 | - | - |
| win_left | int | Optional | Left window of the window mask. The value must be greater than or equal to -1, and -1 indicates positive infinity. Default value is -1. | int32 | - | - |
| win_right | int | Optional | Right window of the window mask. The value must be greater than or equal to -1, and -1 indicates positive infinity. Default value is -1. | int32 | - | - |
| max_seqlen_q | int | Optional | Maximum sequence length of Q. Must be greater than or equal to -1. In BSND/BNSD use cases, -1 infers S1 from the input shape; when seqused is provided, a positive value must equal the physical S1. | int32 | - | - |
| max_seqlen_kv | int | Optional | Maximum sequence length of KV. Must be greater than or equal to -1. In BSND/BNSD use cases, -1 infers S2 from the input shape; when seqused is provided, a positive value must equal the physical S2. | int32 | - | - |
| layout_q | string | Optional | Layout of q. Currently supports BSND, BNSD, and TND. Default value is "BSND". | string | - | - |
| layout_kv | string | Optional | Layout of k and v. Must be the same as `layout_q`. Default value is "BSND". | string | - | - |
| layout_out | string | Optional | Layout of `dout` and `attn_out`. Must be the same as `layout_q`. Default value is "BSND". | string | - | - |
| dropout_p | float | Optional | Drop probability in [0, 1). Use the same value for metadata, forward and backward. Defaults to 0. | float | - | - |
| seed | Tensor | Optional | Philox seed on the query device. Uses zero when omitted. | uint64 | ND | (1,) |
| offset | Tensor | Optional | Philox offset on the query device. Uses zero when omitted. | uint64 | ND | (1,) |

> [!NOTE]
>
> `q`, `k`, `v`, `dout`, and `attn_out`, as well as the outputs `dq`, `dk`, and `dv`, support float16 and bfloat16. The data types must be consistent.

## Return Value Description

| Name | Type | Required/Optional | Description | Data Type | Data Format | Dimension |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dq | Tensor | Required | dQ in the formula, gradient of Query. | bfloat16/float16 | ND | Same shape as `q` |
| dk | Tensor | Required | dK in the formula, gradient of Key. | bfloat16/float16 | ND | Same shape as `k` |
| dv | Tensor | Required | dV in the formula, gradient of Value. | bfloat16/float16 | ND | Same shape as `v` |

## Constraints

- The API supports the following combinations:
  - The data type is float16 or bfloat16.
  - `layout_q`, `layout_kv`, and `layout_out` support BSND, BNSD, and TND, and must be the same.
  - Dense, Causal, and Sliding Window Attention, i.e. `mask_mode=0/3/4`; `attn_mask` and the window values must satisfy "Mask Modes" (`mask_mode=3/4` require `attn_mask`; `mask_mode=0` does not accept it).
  - Under the TND layout, `cu_seqlens_q` and `cu_seqlens_kv` must be passed in; passing them in is not supported under non-TND layouts.
- The data types of `q`, `k`, `v`, `dout`, and `attn_out` must be consistent.
- B, S1, S2, N1, N2, D, and Dv must be positive, and the value range of B is (0, 65536).
- N1 must be divisible by N2. MHA (N1=N2) and GQA (N1>N2) are supported.
- Query and Key share the same head dimension D. Value, `dout`, and `attn_out` share the head dimension Dv. All layouts support `1 <= D <= 768`. Dv must equal D, with one exception: `D=192, Dv=128`.
- When used with `flash_attn` in this repository, the supported (D, Dv) pairs are (64, 64), (72, 72), (128, 128), (256, 256), and (192, 128).
- `softmax_lse` must be float32, with shape (B, N1, S1) for BSND/BNSD cases or (N1, T1) for TND cases.
- The data format of all inputs is ND. The operator has `AutoContiguous` registered. When a non-contiguous tensor is passed in, the framework converts it to a contiguous tensor.
- `metadata` must be generated by `flash_attn_metadata` with `is_grad_enabled=True` set. When generating the metadata and calling this API, the parameters related to N1, N2, D, Dv, B, S1, S2, layout, and mask must be consistent; otherwise, the behavior is undefined. For `D=192, Dv=128`, pass `head_dim_v=128` explicitly when generating metadata.
- The metadata generated with `is_grad_enabled=True` contains both forward and backward task splitting data. The forward `flash_attn` and the backward `flash_attn_grad` can use the same metadata, so no separate generation is required.
- `softmax_lse` and `attn_out` must come from a forward call with the same configuration as this backward computation. In particular, `softmax_scale` and layout must be consistent.
- Currently, only the single-operator mode is supported.

### Migrating from the legacy API

The following API differences apply when migrating from `flash_attention_score_grad` to `flash_attn_grad`. Availability in the legacy API depends on its version and the product.

- **Dropout**. When dropout is enabled, the backward operator regenerates the mask internally using the same `dropout_p`, `seed`, and `offset` as the forward pass.
- **PSE and separate RoPE inputs**. The API has no `pseShiftOptional`, `pseType`, `queryRopeOptional`, or `keyRopeOptional`, and returns no PSE or separate RoPE gradients.
- **Masks and position offsets**. The API has no `prefixOptional`, `qStartIdxOptional`, or `kvStartIdxOptional`. It accepts only `mask_mode=0/3/4`. Legacy `sparseMode` values 1, 2, 5, 6, 7, and 8 and arbitrary custom attention masks are unsupported. See “Mask Modes” for the compressed mask format.
- **Layouts and data types**. BSH and SBH layouts and float32 Q/K/V, upstream gradients, and forward attention outputs are unsupported. The API has no legacy dequantization scales (`dScaleQOptional`, `dScaleKOptional`, `dScaleVOptional`, `dScaleDyOptional`, `dScaleOOptional`) or `outDtype` selector.
- **Saved Softmax values**. Pass the `softmax_lse` returned by the forward call. The API does not accept the legacy `softmaxMaxOptional` and `softmaxSumOptional` tensors or their `softmaxInLayout` selector.

## Related APIs

Before calling `flash_attn_grad`, generate the backward task splitting data using `flash_attn_metadata`.

```python
cann_ops_transformer.flash_attn_metadata(
    num_heads_q,
    num_heads_kv,
    head_dim,
    *,
    head_dim_v=None,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    seqused_q=None,
    seqused_kv=None,
    batch_size=None,
    max_seqlen_q=None,
    max_seqlen_kv=None,
    mask_mode=None,
    win_left=None,
    win_right=None,
    layout_q=None,
    layout_kv=None,
    layout_out=None,
    is_grad_enabled=False,
    dropout_p=0.0,
) -> Tensor
```

The parameters directly related to the backward API are as follows:

| Name | Type | Required/Optional | Description | Data Type | Data Format | Dimension |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| num_heads_q | int | Required | Number of Query heads (N1) | int32 | - | - |
| num_heads_kv | int | Required | Number of Key/Value heads (N2) | int32 | - | - |
| head_dim | int | Required | Head dim of Query/Key (D) | int32 | - | - |
| head_dim_v | int | Optional | Head dim of Value (Dv). Defaults to D. Pass 128 explicitly for the supported D=192, Dv=128 combination. | int32 | - | - |
| cu_seqlens_q | Tensor | Optional | Cumulative sequence length of Q under the TND layout. Must be passed when `layout_q` is TND; not supported when `layout_q` is not TND. The default value is None | int32 | ND | (B+1,) |
| cu_seqlens_kv | Tensor | Optional | Cumulative sequence length of KV under the TND layout. Must be passed when `layout_kv` is TND; not supported when `layout_kv` is not TND. The default value is None | int32 | ND | (B+1,) |
| seqused_q | Tensor | Optional | Actual sequence length of Q used in each batch. The default value is None | int32 | ND | (B,) |
| seqused_kv | Tensor | Optional | Actual sequence length of KV used in each batch. The default value is None | int32 | ND | (B,) |
| batch_size | int | Optional | Batch size. The actual B must be passed in BSND/BNSD scenarios. Value range: (0, 65536) | int32 | - | - |
| max_seqlen_q | int | Optional | Maximum sequence length of Q. The actual S1 must be passed in BSND/BNSD scenarios and must be greater than 0 | int32 | - | - |
| max_seqlen_kv | int | Optional | Maximum sequence length of KV. The actual S2 must be passed in BSND/BNSD scenarios and must be greater than 0 | int32 | - | - |
| mask_mode | int/MaskMode | Optional | Must be consistent with `flash_attn_grad` | int32 | - | - |
| win_left | int | Optional | Must be consistent with `flash_attn_grad` | int32 | - | - |
| win_right | int | Optional | Must be consistent with `flash_attn_grad` | int32 | - | - |
| layout_q | string | Optional | Must be consistent with `flash_attn_grad` | string | - | - |
| layout_kv | string | Optional | Must be consistent with `flash_attn_grad` | string | - | - |
| layout_out | string | Optional | Must be consistent with `flash_attn_grad` | string | - | - |
| is_grad_enabled | bool | Optional | Whether to generate the metadata required by the backward operator. Must be set to True before calling `flash_attn_grad`. The default value is False | bool | - | - |
| dropout_p | float | Optional | Drop probability in [0, 1). Use the same value for metadata, forward and backward. Defaults to 0. | float | - | - |

The returned `metadata` is a 1D tensor of int32 and ND format. The length is dynamically calculated based on the batch size and N2.

## Deterministic Computation

The BSND, BNSD, and TND layouts all support deterministic computation, including the scenario where `seqused` is passed in on one side or both sides. The aforementioned dtype, shape, and mask constraints must still be satisfied.

In a TorchNPU version that supports this API, set the following before calling:

```python
import torch_npu

torch_npu.npu.set_deterministic_level(1)
```

- This setting affects subsequent calls in the current process. It is not a parameter of `flash_attn_grad`. `is_grad_enabled=True` cannot replace this setting.
- Determinism means that, under the same software and hardware environment, when the input Tensor values, parameters, and related configurations are completely consistent, the valid outputs of repeated calls are bitwise identical. The comparison range is `dq`, `dk`, and `dv`, plus `dsink` when `sinks` is provided. Undefined outputs are not included.
- Bitwise consistency between deterministic mode and non-deterministic mode, or between different device models and software versions, is not guaranteed. Setting a random seed and enabling operator determinism are different matters. When comparing repeated calls, the inputs must also be kept unchanged.
- After using `set_deterministic_level`, do not mix in `torch.use_deterministic_algorithms` to switch the state. If determinism is no longer needed later, call `torch_npu.npu.set_deterministic_level(0)` to disable it.

## Relationship with PyTorch Automatic Differentiation

`flash_attn_grad` is an explicit backward API: the caller provides `dout`, the forward output, and LSE, and the API returns gradient Tensors. It will not automatically write the return values into `q.grad`, `k.grad`, or `v.grad`.

`flash_attn_metadata(..., is_grad_enabled=True)` only makes the metadata usable by the backward API. It will not automatically establish a PyTorch automatic differentiation relationship for `flash_attn`. Merely setting `q.requires_grad=True` or `is_grad_enabled=True` cannot turn the following manual backward example into an example that can directly call `.backward()`.

To use this set of APIs via `torch.autograd.grad()` or `.backward()`, the caller needs to provide a `torch.autograd.Function` wrapper: the forward calls `flash_attn` and saves `q/k/v/attn_out/softmax_lse`, metadata, and related parameters. The backward receives the upstream gradient and calls `flash_attn_grad`, mapping the returned gradients to the forward Tensor inputs. When `sinks` is provided, its `dsink` must also be passed correctly. The examples in this document only demonstrate explicit backward calls and do not promise higher-order gradient support.

## Example

- Joint call example of `flash_attn_metadata`, `flash_attn`, and `flash_attn_grad` (BSND)

  `flash_attn_metadata` with `is_grad_enabled=True` generates task splitting data for both forward and backward propagation. The metadata can be used by both the forward and backward operators, so there is no need to generate them separately.

    ```python
    import math
    import torch
    import torch_npu
    import cann_ops_transformer

    torch_npu.npu.set_device(0)

    dtype = torch.float16
    B = 2
    S1 = 128
    S2 = 128
    N1 = 8
    N2 = 2
    D = 128
    Dv = 128
    scale = 1.0 / math.sqrt(D)

    q = torch.randn(B, S1, N1, D, dtype=dtype, device="npu")
    k = torch.randn(B, S2, N2, D, dtype=dtype, device="npu")
    v = torch.randn(B, S2, N2, Dv, dtype=dtype, device="npu")

    metadata = cann_ops_transformer.flash_attn_metadata(
        N1,
        N2,
        D,
        batch_size=B,
        max_seqlen_q=S1,
        max_seqlen_kv=S2,
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        layout_q="BSND",
        layout_kv="BSND",
        layout_out="BSND",
        is_grad_enabled=True,
    )

    attn_out, softmax_lse = cann_ops_transformer.flash_attn(
        q,
        k,
        v,
        metadata=metadata,
        softmax_scale=scale,
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        max_seqlen_q=S1,
        max_seqlen_kv=S2,
        layout_q="BSND",
        layout_kv="BSND",
        layout_out="BSND",
        return_softmax_lse=True,
    )
    dout = torch.randn_like(attn_out)

    dq, dk, dv = cann_ops_transformer.flash_attn_grad(
        q,
        k,
        v,
        dout,
        attn_out,
        softmax_lse,
        metadata=metadata,
        softmax_scale=scale,
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        max_seqlen_q=S1,
        max_seqlen_kv=S2,
        layout_q="BSND",
        layout_kv="BSND",
        layout_out="BSND",
    )
    torch_npu.npu.synchronize()

    assert dq.shape == q.shape
    assert dk.shape == k.shape
    assert dv.shape == v.shape
    ```
