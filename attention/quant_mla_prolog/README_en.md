# QuantMlaProlog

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

Q denotes the query, KV the shared low-rank key/value vector, and KR the rotary key segment. QA, QB, and KVA denote the three projections. Wkb maps the non-positional (NoPE) query segment to 512 dimensions. ND is a contiguous linear layout; NZ is the FRACTAL_NZ blocked format. BF16 and FP32 denote bfloat16 and float32. HiF8 uses raw uint8 encodings. HiF4 packs two 4-bit E1M2 values into each byte.

The formulas describe mathematical dependencies; the conversion points below remain part of the numerical path. `T` is the token count, `N` the head count, `Dn` the Wkb reduction width, and `Dr` the rotary dimension. The KV low-rank dimension is fixed at 512. `block_num` is the number of Cache blocks. `block_size` is the number of tokens per block.

In the formulas, `wqa`, `wqb`, and `wkva` use the ND weight orientation `(output dimension, input dimension)`. NZ storage represents the same mathematical weights.

$$
\operatorname{RMSNorm}(v,\gamma)_j=\frac{v_j\gamma_j}{\sqrt{\frac{1}{d}\sum_{i=0}^{d-1}v_i^2+\epsilon}}.
$$

$$
R=\operatorname{RMSNorm}(P(x,wqa),\gamma_{qa})\cdot\texttt{qr\_scale}.
$$

$$
(QR,s_{QR})=\operatorname{DynamicQuant}(R).
$$

$$
U=\operatorname{reshape}_{T,N,Dn+Dr}(P(QR,wqb)),\quad
Q^N_{t,n}=U_{t,n,:Dn} wkb_n,\quad Q^R=\operatorname{RoPE}(U_{:,:,Dn:}).
$$

$$
V=P(x,wkva),\quad KV=\operatorname{RMSNorm}(V_{:,:512},\gamma_{kva})\cdot\texttt{kvr\_scale},\quad KR=\operatorname{RoPE}(V_{:,512:}).
$$

Before output encoding, Q concatenates Q-NoPE and Q-RoPE. Both normalization paths share epsilon. KR is neither normalized nor multiplied by `kvr_scale`; Wkb applies only to Q-NoPE.

MXFP8 decodes E4M3FN data and multiplies each dot product over 32 K elements by the corresponding activation and weight E8M0 descale values:

$$
P(A,W)_{t,o}=\sum_g s_A[t,g]s_W[o,g]\sum_{k=32g}^{32g+31}\operatorname{Decode}(A_{t,k})\operatorname{Decode}(W_{o,k}).
$$

HiF8 accumulates decoded values in FP32, then multiplies by the per-channel weight descale followed by the global activation descale. MXFP8 dynamically quantizes QR to E4M3FN/E8M0 in groups of 32 values per row. HiF8 uses one global HiF8/FLOAT scale for the entire `(T,q_lora)` tensor. For finite normal MX groups:

$$
s_g=2^{\lfloor\log_2(\max |R_g|)\rfloor-8},\qquad QR_g=\operatorname{E4M3FN}(R_g/s_g).
$$

MX QR retains local BF16 rounding/saturation and BF16 rounding after normalization. Zero, subnormal, and special-value groups use explicit exponent handling; zero groups do not directly evaluate log. Finite nonzero FP32 subnormal MX projection results are flushed to positive zero.

HiF4 projections use one 32-bit scale word per 64 elements along K. The low eight bits encode the E6M2 base step `2^(e-48)*(1+m/4)`, where `e` is the six-bit exponent and `m` the two-bit mantissa. Bits 8–15 and 16–31 carry the doubling flags for the eight 8-element subgroups and the sixteen 4-element subgroups, respectively. Each 4-element subgroup uses the base step multiplied by `2^(b8+b4)`, where `b8` and `b4` are its corresponding flags. The projection scales each 4-element dot product by the effective steps of the activation and weight, then accumulates the results.

$$
P(A,W)_{t,o}=\sum_g\sum_{j=0}^{15} s_A[t,16g+j]s_W[o,16g+j]
\sum_{k=64g+4j}^{64g+4j+3}\operatorname{Decode}(A_{t,k})\operatorname{Decode}(W_{o,k}).
$$

Matrix projections accumulate in FP32. In the quantized implementation, Q-NoPE is converted to BF16 before and after Wkb, and RoPE results are converted to BF16. A real-valued matrix chain without these conversions does not reproduce the numerical path.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| `x` | Input | Hidden states. Shapes are `(T,dim)` for MXFP8/HiF8 and `(T,dim/2)` for HiF4. | MXFP8:FLOAT8_E4M3FN, HiF8:UINT8, HiF4:UINT8/INT8 | ND |
| `wqa` | Input | Query low-rank projection from dim to q_lora. MXFP8/HiF8 shapes are `ND:(q_lora,dim)` and `NZ:(dim,q_lora)`. HiF4 shapes are `ND:(q_lora,dim/2)` and `NZ:(dim,q_lora/2)`. | MXFP8:FLOAT8_E4M3FN, HiF8:UINT8, HiF4:UINT8/INT8 | ND/FRACTAL_NZ |
| `wqb` | Input | Query up-projection. MXFP8/HiF8 shapes are `ND:(N*(Dn+Dr),q_lora)` and `NZ:(q_lora,N*(Dn+Dr))`. HiF4 shapes are `ND:(N*(Dn+Dr),q_lora/2)` and `NZ:(q_lora,N*(Dn+Dr)/2)`. | MXFP8:FLOAT8_E4M3FN, HiF8:UINT8, HiF4:UINT8/INT8 | ND/FRACTAL_NZ |
| `wkva` | Input | KVA projection. MXFP8/HiF8 shapes are `ND:(512+Dr,dim)` and `NZ:(dim,512+Dr)`. HiF4 shapes are `ND:(512+Dr,dim/2)` and `NZ:(dim,(512+Dr)/2)`. | MXFP8:FLOAT8_E4M3FN, HiF8:UINT8, HiF4:UINT8/INT8 | ND/FRACTAL_NZ |
| `wkb` | Input | Per-head Q-NoPE absorption weight; not used to generate Cache. Shape: `(N,Dn,512)`. | BFLOAT16 | ND |
| `descale_x` | Input | Activation dequantization scale. Shapes are `(T,dim/32)` for MXFP8, `(1,)` for HiF8, and `(T,dim/64)` for HiF4. | MXFP8:FLOAT8_E8M0, HiF8/HiF4:FLOAT | ND |
| `descale_wqa` | Input | Dequantization scale for `wqa`. MXFP8 shapes are `ND:(q_lora,dim/64,2)` and `NZ:(dim/64,q_lora,2)`. HiF8 uses `(1,q_lora)`. HiF4 shapes are `ND:(q_lora,dim/128,2)` and `NZ:(dim/128,q_lora,2)`. | MXFP8:FLOAT8_E8M0, HiF8/HiF4:FLOAT | MXFP8/HiF4 match the weight (ND/FRACTAL_NZ). HiF8 uses ND. |
| `descale_wqb` | Input | Dequantization scale for `wqb`. MXFP8 shapes are `ND:(N*(Dn+Dr),q_lora/64,2)` and `NZ:(q_lora/64,N*(Dn+Dr),2)`. HiF8 uses `(1,N*(Dn+Dr))`. HiF4 shapes are `ND:(N*(Dn+Dr),q_lora/128,2)` and `NZ:(q_lora/128,N*(Dn+Dr),2)`. | MXFP8:FLOAT8_E8M0, HiF8/HiF4:FLOAT | MXFP8/HiF4 match the weight (ND/FRACTAL_NZ). HiF8 uses ND. |
| `descale_wkva` | Input | Dequantization scale for `wkva`. MXFP8 shapes are `ND:(512+Dr,dim/64,2)` and `NZ:(dim/64,512+Dr,2)`. HiF8 uses `(1,512+Dr)`. HiF4 shapes are `ND:(512+Dr,dim/128,2)` and `NZ:(dim/128,512+Dr,2)`. | MXFP8:FLOAT8_E8M0, HiF8/HiF4:FLOAT | MXFP8/HiF4 match the weight (ND/FRACTAL_NZ). HiF8 uses ND. |
| `norm_weight_qa` | Input | Gamma for QA RMSNorm. Shape: `(q_lora,)`. | FLOAT | ND |
| `norm_weight_kva` | Input | Gamma for KV RMSNorm. Shape: `(512,)`. | FLOAT | ND |
| `kv_cache` | Input/Output | Combined KV/KR Cache updated in place, only at valid indexed slots. Shape: `(block_num,block_size,1,Dcache)`. `block_num` is the total number of pages. Page `p` starts `p * kv_cache.stride(0)` elements from the first element of `kv_cache`, accounting for gaps between pages. | `qkv_quant_mode=0`: BFLOAT16. `qkv_quant_mode=1/2`: FLOAT8_E4M3FN. `qkv_quant_mode=3`: UINT8. | ND carrier |
| `cache_index` | Input | Linear Cache index for each token. For a nonnegative `cache_index[t]`, the page is `cache_index[t] // block_size` and the token position within the page is `cache_index[t] % block_size`. Negative values skip Cache writes. Shape: `(T,)`. | INT64 | ND |
| `w_qr_quant_mode` | Attribute | Input, weight, and QR quantization mode. Pass 1 (MXFP8), 2 (HiFloat8), 3 (HiFloat4), or the corresponding `WQrQuantMode` member. Required. | int or enum | - |
| `qkv_quant_mode` | Required attribute | Q and Cache output mode. Pass an integer from 0 to 3 or the corresponding `QkvQuantMode` member. See [Mode values](#mode-values). | int or enum | - |
| `quant_scale_kv` | Optional input | Default is `None`. For `qkv_quant_mode=2/3`, pass a finite value. Zero and negative values are allowed. For `qkv_quant_mode=0/1`, pass `None`. Cache quantization multiplies the value by quant_scale_kv. Shape: `(1,)`. | FLOAT | ND |
| `rope_sin` | Optional input | Default: None. Required with rope_cos when RoPE is enabled. Shape: `(T,Dr)`. | BFLOAT16 | ND |
| `rope_cos` | Optional input | Default: None. RoPE cosine values, paired with rope_sin. Shape: `(T,Dr)`. | BFLOAT16 | ND |
| `norm_eps` | Optional attribute | Default: 1e-5. Shared by both RMSNorm paths; must be finite and positive after FP32 conversion. Bool is rejected. | FLOAT | - |
| `cache_mode` | Optional attribute | The Cache page layout is independent of the weight format. `PA_BSND` (0) stores each token's payload contiguously. `PA_NZ` (1) orders each page as `(32-byte chunk, token, byte within chunk)`. Read a token by gathering its bytes from each chunk in order. The default is `PA_BSND` (0). `qkv_quant_mode=1` requires `PA_BSND`. | Enum | - |
| `qr_scale` | Optional attribute | Default: 1.0. Multiplier after QA normalization. Must be finite in FP32; zero and negative values are allowed. Bool is rejected. | FLOAT | - |
| `kvr_scale` | Optional attribute | Default: 1.0. Multiplier after KV normalization; does not scale KR. Same value constraints as qr_scale. | FLOAT | - |
| `rope_mode` | Optional attribute | The default is `RopeMode.ROPE_INTERLEAVE_HALF` (1). Supported values are `NO_ROPE` (0), `ROPE_INTERLEAVE_HALF` (1), and `ROPE_HALF` (2). | Enum | - |
| `return_qr` | Optional attribute | Default: False. Fills the qr output slot when True. | BOOL | - |
| `q` | Output | Concatenated Q-NoPE and Q-RoPE, with 512+Dr values per head. Shape: `(T,N,512+Dr)`. | `qkv_quant_mode=0/1`: BFLOAT16. `qkv_quant_mode=2`: FLOAT8_E4M3FN. `qkv_quant_mode=3`: UINT8. | ND |
| `descale_q` | Output | Q dequantization multiplier. For `qkv_quant_mode=2`, the shape is `(T,N,1)`, including `(0,N,1)` when `T=0`. For `qkv_quant_mode=3` with `T>0`, the shape is `(1,)`. Otherwise, the shape is `(0,)`. | FLOAT | ND |
| `qr` | Output | With `return_qr=True`, the shape is `(T,q_lora)` for MXFP8/HiF8 and `(T,q_lora/2)` for HiF4. Otherwise the shape is `(0,)`. | MXFP8:FLOAT8_E4M3FN, HiF8/HiF4:UINT8 | ND |
| `descale_qr` | Output | QR dequantization scale. With `return_qr=True`, the shape is `(T,q_lora/32)` for MXFP8, `(T,q_lora/64)` for HiF4, and `(1,)` for HiF8 when `T>0`. Otherwise the shape is `(0,)`. | MXFP8:FLOAT8_E8M0, HiF8/HiF4:FLOAT | ND |

Weight shapes in this table are Python-visible logical shapes (`Tensor.shape`). All three weights must use ND, or all must use FRACTAL_NZ. Pass ND weights as `(output dimension,input dimension)`. For NZ, pass the transposed weights as `(input dimension,output dimension)` with actual FRACTAL_NZ storage. Transpose or reshape alone does not perform NZ format conversion.

HiF4 activation, weight, and `qr` shapes count packed bytes. ND weights pack along K. NZ weights pack along output channels at the same K position. Activations and `qr` pack along their last dimension. The first value of each pair occupies the low four bits. For HiF4, FLOAT elements in `descale_x`, `descale_wqa`, `descale_wqb`, `descale_wkva`, and `descale_qr` store scale words bit for bit. Preserve their original bit patterns when reading them.

Cache uses one combined buffer. Q-NoPE and Q-RoPE form one q output.

## Mode values

| Parameter | Enum member | Integer value |
| --- | --- | --- |
| `w_qr_quant_mode` | `WQrQuantMode.A8W8_MXFP8` | 1 |
| `w_qr_quant_mode` | `WQrQuantMode.A8W8_HIFLOAT8_PER_TENSOR` | 2 |
| `w_qr_quant_mode` | `WQrQuantMode.A4W4_HIFLOAT4` | 3 |
| `qkv_quant_mode` | `QkvQuantMode.A16C16` | 0 |
| `qkv_quant_mode` | `QkvQuantMode.A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE` | 1 |
| `qkv_quant_mode` | `QkvQuantMode.A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR` | 2 |
| `qkv_quant_mode` | `QkvQuantMode.A8C8_QKV_HIFLOAT8_PER_TENSOR` | 3 |
| `cache_mode` | `CacheMode.PA_BSND` | 0 |
| `cache_mode` | `CacheMode.PA_NZ` | 1 |
| `rope_mode` | `RopeMode.NO_ROPE` | 0 |
| `rope_mode` | `RopeMode.ROPE_INTERLEAVE_HALF` | 1 |
| `rope_mode` | `RopeMode.ROPE_HALF` | 2 |

| `w_qr_quant_mode` | Supported `qkv_quant_mode` values |
| --- | --- |
| MXFP8 (1) | 0, 1, 2 |
| HiF8 (2) | 0, 3 |
| HiF4 (3) | 0, 2 |

## Constraints

- `T >= 0`; `dim` is a multiple of 256 in [1024,8192]; `q_lora` is 640, 1024, 1536, or 2048; `N` is in [1,128]; `(Dn,Dr)` is `(128,64)`, `(192,64)`, or `(256,0)`. The KV low-rank dimension is fixed at 512.
- `kv_cache` has shape `(block_num,block_size,1,Dcache)`. `block_num` must be positive and `block_size` must be a multiple of 16 in [16,1024]. `qkv_quant_mode=1` supports PA_BSND (0) only. Values 0, 2, and 3 support PA_BSND and PA_NZ. See the parameter table for input shapes.
- All inputs must be on the same NPU. All inputs except Cache must be contiguous. Cache inner strides must be `(Dcache,Dcache,1)`, with `stride(0) >= block_size*Dcache`. Gaps along axis 0 and nonzero storage offsets are supported. Unwritten slots and page gaps remain byte-for-byte unchanged.
- With `qkv_quant_mode=1`, the FP8 Cache dtype acts as a byte carrier. Each slot stores 512 bytes of E4M3FN NoPE, `2 * Dr` bytes of BF16 RoPE, and 16 bytes of FP32 descales, in that order. Each group of 128 NoPE elements has one descale. Multiply the decoded FP8 values by their group descale.
- The caller must ensure that nonnegative Cache indices are unique and less than `block_num*block_size`. The operator does not read back or validate index values; out-of-bounds may trigger an AICore error. A negative index skips only the Cache write; the token still contributes to Q/QR and global quantization statistics.
- `Dr=0` requires `NO_ROPE`. RoPE requires paired sin/cos inputs. When disabled, both may be None; supplied tensors still undergo shape and type checks.
- `ROPE_INTERLEAVE_HALF (1)` pairs indices `(2i, 2i+1)` and writes the two rotated components into the first and second output halves. `ROPE_HALF (2)` pairs indices `(i, i+Dr/2)` and keeps the two-half layout in the output. In both modes, `rope_sin` and `rope_cos` have shape `(T, Dr)`, with coefficient columns corresponding to output columns.
- `norm_eps` must be finite and positive after FP32 conversion. `qr_scale/kvr_scale` must be finite FP32 values; zero and negative values are allowed. All three reject bool. For `qkv_quant_mode` 2 or 3, the caller must supply a finite `quant_scale_kv`. Zero and negative values are allowed. For `qkv_quant_mode` 0 or 1, the scale must be None. The operator validates tensor metadata only.
- `T=0` still validates metadata, returns empty outputs according to the interface, launches no computation kernel, and leaves Cache unchanged. Cache width is `512+2*Dr+16` for `qkv_quant_mode=1` and `512+Dr` for `qkv_quant_mode=0/2/3`.
- Supports Decode and Prefill inference with in-place updates to `kv_cache`. Automatic differentiation is unavailable. Outputs and temporary space reused across stages are allocated internally; there are no external out/workspace parameters. Nonempty calls require valid MIX core resources on the current stream.
- MXFP8 activation and weight descale tensors must use E8M0. UINT8 is invalid for these inputs. Each MXFP8 weight descale must have the same format as its weight. An NZ descale must be a standalone FRACTAL_NZ allocation with zero storage offset and backing storage sized for exactly the descale data. HiF8 weight descales must be ND FP32 for both ND and NZ weights.
- HiF4 (`w_qr_quant_mode=3`) is supported only on Ascend 960DT, with `qkv_quant_mode` set to `0` or `2`.

## Calling the Operator

| Method | Example | Description |
| --- | --- | --- |
| PyTorch API | [Eager/ACLGraph/NPUGraph-EX](docs/torchapi_quant_mla_prolog_en.md#examples) | [quant_mla_prolog](docs/torchapi_quant_mla_prolog_en.md) |

Call `cann_ops_transformer.quant_mla_prolog` with explicit `w_qr_quant_mode` and `qkv_quant_mode` values. Inputs and Cache must be on the same NPU. `kv_cache` is updated in place. `torch.compile` with `npugraph_ex` supports both this entry point and `cann_ops_transformer.ops.quant_mla_prolog`.

## References

- [PyTorch API](docs/torchapi_quant_mla_prolog_en.md)
