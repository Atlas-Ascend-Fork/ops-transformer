# MlaPrologV4

## Product Support

| Product | Supported |
| --- | --- |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

## Description

Performs Multi-Head Latent Attention (MLA) inference preprocessing, including projection, Root Mean Square Normalization (RMSNorm), Rotary Positional Embedding (RoPE), optional Q/Cache quantization, and in-place Cache updates.

Q denotes the query, KV the shared low-rank key/value vector, and KR the rotary key segment. QA, QB, and KVA denote the three projections. Wkb maps the non-positional (NoPE) query segment to 512 dimensions. ND is a contiguous linear layout; NZ is the FRACTAL_NZ blocked format. BF16 and FP32 denote bfloat16 and float32. HiF8 uses raw uint8 encodings.

The formulas describe mathematical dependencies; the conversion points below remain part of the numerical path. `T` is the token count, `N` the head count, `Dn` the Wkb reduction width, and `Dr` the rotary dimension. The KV low-rank dimension is fixed at 512. `block_num` is the number of Cache blocks. `block_size` is the number of tokens per block.

In the formulas, `wqa`, `wqb`, and `wkva` use the ND weight orientation `(output dimension, input dimension)`. NZ storage represents the same mathematical weights.

$$
\operatorname{RMSNorm}(v,\gamma)_j=\frac{v_j\gamma_j}{\sqrt{\frac{1}{d}\sum_{i=0}^{d-1}v_i^2+\epsilon}}.
$$

$$
R=\operatorname{RMSNorm}(x wqa^{T},\gamma_{qa})\cdot\texttt{qr\_scale}.
$$

$$
U=\operatorname{reshape}_{T,N,Dn+Dr}(R wqb^{T}),\quad
Q^N_{t,n}=U_{t,n,:Dn} wkb_n,\quad Q^R=\operatorname{RoPE}(U_{:,:,Dn:}).
$$

$$
V=x wkva^{T},\quad KV=\operatorname{RMSNorm}(V_{:,:512},\gamma_{kva})\cdot\texttt{kvr\_scale},\quad KR=\operatorname{RoPE}(V_{:,512:}).
$$

Before output encoding, Q concatenates Q-NoPE and Q-RoPE. Both normalization paths share epsilon. KR is neither normalized nor multiplied by `kvr_scale`; Wkb applies only to Q-NoPE.

Matrix projections accumulate in FP32. The QA projection is rounded to BF16 before RMSNorm. The normalized result is multiplied by `qr_scale` and converted to BF16 for the QB projection. With `return_qr=True`, the operator also returns that BF16 result. The implementation preserves intermediate conversions in projection and normalization.

On Ascend 960DT, when the mean square is large, RMSNorm uses a scaled sum of squares for the denominator and restores the magnitude after the square root. This avoids overflow in the sum of squares for large finite values.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| `x` | Input | Hidden states. Shape: `(T,dim)`. | BFLOAT16 | ND |
| `wqa` | Input | Query low-rank projection from dim to q_lora. Logical shape: `ND:(q_lora,dim); NZ:(dim,q_lora)`. | BFLOAT16 | ND/FRACTAL_NZ |
| `wqb` | Input | Query up-projection. Logical shape: `ND:(N*(Dn+Dr),q_lora); NZ:(q_lora,N*(Dn+Dr))`. | BFLOAT16 | ND/FRACTAL_NZ |
| `wkva` | Input | KVA projection. Logical shape: `ND:(512+Dr,dim); NZ:(dim,512+Dr)`. | BFLOAT16 | ND/FRACTAL_NZ |
| `wkb` | Input | Per-head Q-NoPE absorption weight; not used to generate Cache. Shape: `(N,Dn,512)`. | BFLOAT16 | ND |
| `norm_weight_qa` | Input | Gamma for QA RMSNorm. Shape: `(q_lora,)`. | FLOAT | ND |
| `norm_weight_kva` | Input | Gamma for KV RMSNorm. Shape: `(512,)`. | FLOAT | ND |
| `kv_cache` | Input/Output | Combined KV/KR Cache updated in place, only at valid indexed slots. Shape: `(block_num,block_size,1,Dcache)`. `block_num` is the total number of pages. Page `p` starts `p * kv_cache.stride(0)` elements from the first element of `kv_cache`, accounting for gaps between pages. | `qkv_quant_mode=0`: BFLOAT16. `qkv_quant_mode=1/2`: FLOAT8_E4M3FN. `qkv_quant_mode=3`: UINT8. | ND carrier |
| `cache_index` | Input | Linear Cache index for each token. For a nonnegative `cache_index[t]`, the page is `cache_index[t] // block_size` and the token position within the page is `cache_index[t] % block_size`. Negative values skip Cache writes. Shape: `(T,)`. | INT64 | ND |
| `qkv_quant_mode` | Required attribute | Q and Cache output mode. Pass an integer from 0 to 3 or the corresponding `QkvQuantMode` member. See [Mode values](#mode-values). | int or enum | - |
| `quant_scale_kv` | Optional input | Default is `None`. For `qkv_quant_mode=2/3`, pass a finite value. Zero and negative values are allowed. For `qkv_quant_mode=0/1`, pass `None`. Cache quantization multiplies the value by quant_scale_kv. Shape: `(1,)`. | FLOAT | ND |
| `rope_sin` | Optional input | Default: None. Required with rope_cos when RoPE is enabled. Shape: `(T,Dr)`. | BFLOAT16 | ND |
| `rope_cos` | Optional input | Default: None. RoPE cosine values, paired with rope_sin. Shape: `(T,Dr)`. | BFLOAT16 | ND |
| `norm_eps` | Optional attribute | Default: 1e-5. Shared by both RMSNorm paths; must be finite and positive after FP32 conversion. Bool is rejected. | FLOAT | - |
| `cache_mode` | Optional attribute | The Cache page layout is independent of the weight format. `PA_BSND` (0) stores each token's payload contiguously. `PA_NZ` (1) orders each page as `(32-byte chunk, token, byte within chunk)`. Read a token by gathering its bytes from each chunk in order. The default is `PA_BSND` (0). `qkv_quant_mode=1` requires `PA_BSND`. | enum | - |
| `qr_scale` | Optional attribute | Default: 1.0. Multiplier after QA normalization. Must be finite in FP32; zero and negative values are allowed. Bool is rejected. | FLOAT | - |
| `kvr_scale` | Optional attribute | Default: 1.0. Multiplier after KV normalization; does not scale KR. Same value constraints as qr_scale. | FLOAT | - |
| `rope_mode` | Optional attribute | The default is `RopeMode.ROPE_INTERLEAVE_HALF` (1). Supported values are `NO_ROPE` (0), `ROPE_INTERLEAVE_HALF` (1), and `ROPE_HALF` (2). | int or enum | - |
| `return_qr` | Optional attribute | Default: False. Fills the qr output slot when True. | BOOL | - |
| `q` | Output | Concatenated Q-NoPE and Q-RoPE, with 512+Dr values per head. Shape: `(T,N,512+Dr)`. | `qkv_quant_mode=0/1`: BFLOAT16. `qkv_quant_mode=2`: FLOAT8_E4M3FN. `qkv_quant_mode=3`: UINT8. | ND |
| `descale_q` | Output | Q dequantization multiplier. For `qkv_quant_mode=2`, the shape is `(T,N,1)`, including `(0,N,1)` when `T=0`. For `qkv_quant_mode=3` with `T>0`, the shape is `(1,)`. Otherwise, the shape is `(0,)`. | FLOAT | ND |
| `qr` | Output | Filled only when return_qr=True. Shape: `return_qr=True:(T,q_lora); otherwise:(0,)`. | BFLOAT16 | ND |

Weight shapes in this table are Python-visible logical shapes (`Tensor.shape`). All three weights must use ND, or all must use FRACTAL_NZ. Pass ND weights as `(output dimension,input dimension)`. For NZ, pass the transposed weights as `(input dimension,output dimension)` with actual FRACTAL_NZ storage. Transpose or reshape alone does not perform NZ format conversion. Ascend 960DT requires the original FRACTAL_NZ tensors with `storage_offset()` equal to zero. Views are unsupported for these weights.

Cache uses one combined buffer. Q-NoPE and Q-RoPE form one q output.

## Mode values

| Parameter | Enum member | Integer value |
| --- | --- | --- |
| `cache_mode` | `CacheMode.PA_BSND` | 0 |
| `cache_mode` | `CacheMode.PA_NZ` | 1 |
| `qkv_quant_mode` | `QkvQuantMode.A16C16` | 0 |
| `qkv_quant_mode` | `QkvQuantMode.A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE` | 1 |
| `qkv_quant_mode` | `QkvQuantMode.A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR` | 2 |
| `qkv_quant_mode` | `QkvQuantMode.A8C8_QKV_HIFLOAT8_PER_TENSOR` | 3 |
| `rope_mode` | `RopeMode.NO_ROPE` | 0 |
| `rope_mode` | `RopeMode.ROPE_INTERLEAVE_HALF` | 1 |
| `rope_mode` | `RopeMode.ROPE_HALF` | 2 |

## Constraints

- `T >= 0`; `dim` is a multiple of 256 in [1024,8192]; `q_lora` is 640, 1024, 1536, or 2048; `N` is in [1,128]; `(Dn,Dr)` is `(128,64)`, `(192,64)`, or `(256,0)`. The KV low-rank dimension is fixed at 512.
- `kv_cache` has shape `(block_num,block_size,1,Dcache)`. `block_num` must be positive and `block_size` must be a multiple of 16 in [16,1024]. `qkv_quant_mode=1` supports PA_BSND (0) only. Values 0, 2, and 3 support PA_BSND and PA_NZ. The input shape is `(T,dim)`.
- All inputs must be on the same NPU. All inputs except Cache must be contiguous. Cache inner strides must be `(Dcache,Dcache,1)`, with `stride(0) >= block_size*Dcache`. Gaps along axis 0 and nonzero storage offsets are supported. Unwritten slots and page gaps remain byte-for-byte unchanged.
- With `qkv_quant_mode=1`, the FP8 Cache dtype acts as a byte carrier. Each slot stores 512 bytes of E4M3FN NoPE, `2 * Dr` bytes of BF16 RoPE, and 16 bytes of FP32 descales, in that order. Each group of 128 NoPE elements has one descale. Multiply the decoded FP8 values by their group descale.
- The caller must ensure that all nonnegative `cache_index` values are unique and less than `block_num * block_size`. Negative indices skip cache writes only. These tokens still contribute to Q, QR, and the global Q quantization statistics in mode 3. The host does not read back indices. For indices beyond capacity, the Ascend 960DT kernel skips the write and Ascend 950PR/950DT may raise an AICore error. The index requirements apply on both platforms.
- `Dr=0` requires `NO_ROPE`. RoPE requires paired sin/cos inputs. When disabled, both may be None; supplied tensors still undergo shape and type checks.
- `ROPE_INTERLEAVE_HALF (1)` pairs indices `(2i, 2i+1)` and writes the two rotated components into the first and second output halves. `ROPE_HALF (2)` pairs indices `(i, i+Dr/2)` and keeps the two-half layout in the output. In both modes, `rope_sin` and `rope_cos` have shape `(T, Dr)`, with coefficient columns corresponding to output columns.
- `norm_eps` must be finite and positive after FP32 conversion. `qr_scale/kvr_scale` must be finite FP32 values; zero and negative values are allowed. All three reject bool. For `qkv_quant_mode` 2 or 3, the caller must supply a finite `quant_scale_kv`. Zero and negative values are allowed. For `qkv_quant_mode` 0 or 1, the scale must be None. The operator validates tensor metadata only.
- `T=0` still validates metadata, returns empty outputs according to the interface, launches no computation kernel, and leaves Cache unchanged. Cache width is `512+2*Dr+16` for `qkv_quant_mode=1` and `512+Dr` for `qkv_quant_mode=0/2/3`.
- Supports Decode and Prefill inference. Eager, ACLGraph, and NPUGraph-EX update the caller's `kv_cache` in place. Automatic differentiation is unavailable. Outputs and temporary space reused across stages are allocated internally; there are no external out/workspace parameters. Nonempty calls require valid MIX core resources on the current stream.

## Calling the Operator

| Method | Example | Description |
| --- | --- | --- |
| PyTorch API | [Eager/ACLGraph/NPUGraph-EX](docs/torchapi_mla_prolog_v2_en.md#examples) | [mla_prolog_v2](docs/torchapi_mla_prolog_v2_en.md) |

Call the Python wrapper `cann_ops_transformer.ops.mla_prolog_v2` with an explicit `qkv_quant_mode`. The package also exposes the registered Torch operator `torch.ops.cann_ops_transformer.mla_prolog_v2` as `cann_ops_transformer.mla_prolog_v2`. Both entry points require all inputs on the same NPU and update `kv_cache` in place.

## References

- [PyTorch API](docs/torchapi_mla_prolog_v2_en.md)
