# quant_mla_prolog

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-03T09:43:18.405Z -->

## Applicable Products

<!-- npu="960" id7 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id7 -->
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

Multi-Head Latent Attention (MLA) preprocessing uses Root Mean Square Normalization (RMSNorm) and Rotary Positional Embedding (RoPE). Q indicates Query, KV indicates the shared low-rank Key/Value vector, and KR indicates the rotary sub-segment of Key. QA/QB/KVA correspond to three projection paths, and Wkb absorbs the non-position-encoding (NoPE) part of Q into 512 dimensions. ND is the linear dense layout, NZ is the FRACTAL_NZ tiled format, BF16/FP32 indicate bfloat16/float32 respectively, HiF8 uses raw uint8 encoding, and HiF4 packs two 4-bit E1M2 values into each byte.

Completes the Multi-Head Latent Attention (MLA) inference preprocessing by fusing projection, Root Mean Square Normalization (RMSNorm), Rotary Positional Embedding (RoPE), optional quantization, and in-place cache update.

<!-- npu="960" id8 -->
- <term>Ascend 960DT products</term>: The input/projection weights use MXFP8, HiF8, or HiF4.
<!-- end id8 -->

<!-- npu="950" id9 -->
- <term>Ascend 950PR&950DT products</term>: The input/projection weights use MXFP8 or HiF8. HiF4 is not supported.
<!-- end id9 -->

## Prototype

`quant_mla_prolog` updates the `kv_cache` passed by the caller in place and returns `q`, `descale_q`, `qr`, and `descale_qr`.

```text
cann_ops_transformer.quant_mla_prolog(
    x,
    wqa,
    wqb,
    wkva,
    wkb,
    descale_x,
    descale_wqa,
    descale_wqb,
    descale_wkva,
    norm_weight_qa,
    norm_weight_kva,
    kv_cache,
    cache_index,
    w_qr_quant_mode,
    qkv_quant_mode,
    *,
    quant_scale_kv=None,
    rope_sin=None,
    rope_cos=None,
    norm_eps=1e-05,
    cache_mode=CacheMode.PA_BSND,
    qr_scale=1.0,
    kvr_scale=1.0,
    rope_mode=RopeMode.ROPE_INTERLEAVE_HALF,
    return_qr=False
) -> (Tensor, Tensor, Tensor, Tensor)
```

## Parameters

Parameters before `*` are required and can be passed by position or keyword. Parameters after `*` are optional and can be passed by keyword only. The mandatory conditions of `quant_scale_kv` and the RoPE parameters in specific modes are described in the following table.

The input and return tables describe MXFP8, HiF8, and HiF4.

<!-- npu="960" id10 -->
- <term>Ascend 960DT products</term>: For HiF4, the following packed shapes apply.
  - `x`, `wqa`, `wqb` and `wkva` use uint8 or int8. Each byte holds two E1M2 values, the first in the low four bits. The shapes of `x` and `descale_x` are `(T,dim/2)` and `(T,dim/64)`.
  - For a projection with input width K and output width O, the weight and its descale share the same format. ND packs along K and uses `(O,K/2)` and `(O,K/128,2)`. NZ packs along O and uses `(K,O/2)` and `(K/128,O,2)`.
  - With `return_qr=True`, `qr` is uint8 with shape `(T,q_lora/2)` and `descale_qr` has shape `(T,q_lora/64)`. When `return_qr=False`, both outputs have shape `(0,)`. Both `x` and `qr` pack along the last axis. HiF4 descales store one 32-bit word per 64 values along the reduction axis. Preserve the float32 bit patterns.
<!-- end id10 -->

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | Required | Input hidden state in ND format. | MXFP8:float8_e4m3fn; HiF8:uint8; HiF4:uint8/int8 | `MXFP8/HiF8:(T,dim); HiF4:(T,dim/2)` |
| `wqa` | Tensor | Required | Query low-rank projection weight that projects the dim-dimension input to the q_lora dimension. Format: ND/FRACTAL_NZ. | MXFP8:float8_e4m3fn; HiF8:uint8; HiF4:uint8/int8 | `MXFP8/HiF8 ND:(q_lora,dim) NZ:(dim,q_lora); HiF4 ND:(q_lora,dim/2) NZ:(dim,q_lora/2)` |
| `wqb` | Tensor | Required | Q up-projection weight. Format: ND/FRACTAL_NZ. | MXFP8:float8_e4m3fn; HiF8:uint8; HiF4:uint8/int8 | `MXFP8/HiF8 ND:(N*(Dn+Dr),q_lora) NZ:(q_lora,N*(Dn+Dr)); HiF4 ND:(N*(Dn+Dr),q_lora/2) NZ:(q_lora,N*(Dn+Dr)/2)` |
| `wkva` | Tensor | Required | KVA projection weight. Format: ND/FRACTAL_NZ. | MXFP8:float8_e4m3fn; HiF8:uint8; HiF4:uint8/int8 | `MXFP8/HiF8 ND:(512+Dr,dim) NZ:(dim,512+Dr); HiF4 ND:(512+Dr,dim/2) NZ:(dim,(512+Dr)/2)` |
| `wkb` | Tensor | Required | Per-head Q-NoPE absorption weight that does not participate in cache generation. Format: ND. | bfloat16 | `(N,Dn,512)` |
| `descale_x` | Tensor | Required | Activation dequantization multiplier. Format: ND. | MXFP8:float8_e8m0fnu; HiF8:float32; HiF4:float32 | `MXFP8:(T,dim/32); HiF8:(1,); HiF4:(T,dim/64)` |
| `descale_wqa` | Tensor | Required | Dequantization multiplier of Wqa. For MXFP8 and HiF4, the format must be consistent with the corresponding weight. For HiF8, ND is used. | MXFP8:float8_e8m0fnu; HiF8:float32; HiF4:float32 | `MXFP8 ND:(q_lora,dim/64,2) NZ:(dim/64,q_lora,2); HiF8:(1,q_lora); HiF4 ND:(q_lora,dim/128,2) NZ:(dim/128,q_lora,2)` |
| `descale_wqb` | Tensor | Required | Dequantization multiplier of Wqb. For MXFP8 and HiF4, the format must be consistent with the corresponding weight. For HiF8, ND is used. | MXFP8:float8_e8m0fnu; HiF8:float32; HiF4:float32 | `MXFP8 ND:(N*(Dn+Dr),q_lora/64,2) NZ:(q_lora/64,N*(Dn+Dr),2); HiF8:(1,N*(Dn+Dr)); HiF4 ND:(N*(Dn+Dr),q_lora/128,2) NZ:(q_lora/128,N*(Dn+Dr),2)` |
| `descale_wkva` | Tensor | Required | Dequantization multiplier of Wkva. For MXFP8 and HiF4, the format must be consistent with the corresponding weight. For HiF8, ND is used. | MXFP8:float8_e8m0fnu; HiF8:float32; HiF4:float32 | `MXFP8 ND:(512+Dr,dim/64,2) NZ:(dim/64,512+Dr,2); HiF8:(1,512+Dr); HiF4 ND:(512+Dr,dim/128,2) NZ:(dim/128,512+Dr,2)` |
| `norm_weight_qa` | Tensor | Required | Gamma of the QA RMSNorm. Format: ND. | float32 | `(q_lora,)` |
| `norm_weight_kva` | Tensor | Required | Gamma of the KV RMSNorm. Format: ND. | float32 | `(512,)` |
| `kv_cache` | Tensor | Required | KV/KR combined cache updated in place. Only the slots corresponding to valid indexes are written. Format: ND carrier. `block_num` is the total number of cache pages. The start of page `p` is offset by `p * kv_cache.stride(0)` elements from the first element of `kv_cache`, including the gap between pages. | qkv_quant_mode=0:bfloat16; qkv_quant_mode=1/2:float8_e4m3fn; qkv_quant_mode=3:uint8 | `(block_num,block_size,1,Dcache)` |
| `cache_index` | Tensor | Required | Linear cache index of each token. When `cache_index[t]` is non-negative, the page number is `cache_index[t] // block_size` and the position within the page is `cache_index[t] % block_size`. A negative value skips the cache write. Format: ND. | int64 | `(T,)` |
| `w_qr_quant_mode` | int or WQrQuantMode | Required | Input/weight/QR quantization mode. Supports integer 1 (MXFP8), 2 (HiFloat8), 3 (HiF4), or the corresponding WQrQuantMode enumeration. Required. | - | - |
| `qkv_quant_mode` | int or QkvQuantMode | Required | Q/Cache output mode. Supports integers 0/1/2/3 or the corresponding QkvQuantMode enumeration. See the mode table. | - | - |
| `quant_scale_kv` | Tensor \| None | Optional | Default None. Required when qkv_quant_mode=2/3, must be finite, and allows 0 and negative values. Must be None when qkv_quant_mode=0/1. The cache is quantized by value*quant_scale_kv. Format: ND. | float32 | `(1,)` |
| `rope_sin` | Tensor \| None | Optional | Default None. Required when RoPE is enabled and passed in pairs with rope_cos. Format: ND. | bfloat16 | `(T,Dr)` |
| `rope_cos` | Tensor \| None | Optional | Default None. RoPE cosine parameter passed in pairs with rope_sin. Format: ND. | bfloat16 | `(T,Dr)` |
| `norm_eps` | float | Optional | Default 1e-5. Shared by the two RMSNorm paths. After conversion to FP32, it must be finite and greater than 0, and bool is rejected. | - | - |
| `cache_mode` | int or CacheMode | Optional | The cache in-page layout is independent of the weight format. `PA_BSND` (0) stores the payload contiguously by token. `PA_NZ` (1) arranges data within a page by `(32-byte fragment, token, bytes within the fragment)`, and when reading a token, its bytes are concatenated in fragment order. The default is `PA_BSND` (0). `qkv_quant_mode=1` supports `PA_BSND` only. | - | - |
| `qr_scale` | float | Optional | Default 1.0. Multiplier after QA normalization. It must be a finite FP32 value, allows 0 and negative values, and bool is rejected. | - | - |
| `kvr_scale` | float | Optional | Default 1.0. Multiplier after KV normalization that does not scale KR. The value requirements are the same as those of qr_scale. | - | - |
| `rope_mode` | int or RopeMode | Optional | Default RopeMode.ROPE_INTERLEAVE_HALF (1). Supports NO_ROPE (0), ROPE_INTERLEAVE_HALF (1), and ROPE_HALF (2). | - | - |
| `return_qr` | bool | Optional | Default False. When True, the qr output slot is filled. | - | - |

The Shape values of `wqa`, `wqb`, and `wkva` in the table refer to the Python-visible logical shape (`Tensor.shape`). The three must all use ND or all use FRACTAL_NZ. ND passes `(output dimension, input dimension)`. NZ passes the same transposed group of weights as `(input dimension, output dimension)` and uses the actual FRACTAL_NZ storage. Transposing or reshaping alone cannot complete the NZ format conversion.

T is the number of tokens, N is the number of heads, block_num is the number of cache blocks, and block_size is the number of tokens that each block holds. Dcache is `512+2*Dr+16` when qkv_quant_mode=1, and `512+Dr` otherwise. HiF8 uses a raw uint8 encoding carrier.

HiF4 activation, weight, and `qr` shapes count packed bytes. ND weights pack along K, NZ weights pack along output channels at the same K position, and activations and `qr` pack along their last dimension. The first value of each pair occupies the low four bits. HiF4 `descale_x`, `descale_wqa`, `descale_wqb`, `descale_wkva`, and `descale_qr` store 32-bit scale words bit for bit as float32 values; preserve the original bit patterns when reading them.

## Return Values

| Return Item | Type | Required/Optional | Description | Data Type | Dimension (shape) |
| --- | --- | --- | --- | --- | --- |
| q | Tensor | Required | Concatenation of Q-NoPE and Q-RoPE, with `512+Dr` values per head. | qkv_quant_mode=0/1:bfloat16; qkv_quant_mode=2:float8_e4m3fn; qkv_quant_mode=3:uint8 | `(T,N,512+Dr)` |
| descale_q | Tensor | Required | Q dequantization multiplier. When qkv_quant_mode=2 and T=0, an empty Tensor with the shape `(0,N,1)` is returned. When qkv_quant_mode=0/1, or qkv_quant_mode=3 and T=0, an empty Tensor with the shape `(0,)` is returned. | float32 | qkv_quant_mode=2:(T,N,1); qkv_quant_mode=3,T>0:(1,); otherwise:(0,) |
| qr | Tensor | Required | Filled only when return_qr=True. Otherwise the shape is (0,). | MXFP8:float8_e4m3fn; HiF8:uint8; HiF4:uint8 | `return_qr=True:MXFP8/HiF8:(T,q_lora); HiF4:(T,q_lora/2); otherwise:(0,)` |
| descale_qr | Tensor | Required | QR dequantization multiplier. Empty when QR is not output or the HiF8 input is empty. | MXFP8:float8_e8m0fnu; HiF8:float32; HiF4:float32 | `QR+MXFP8:(T,q_lora/32); QR+HiF8,T>0:(1,); QR+HiF4:(T,q_lora/64); otherwise:(0,)` |

## Enumerations

| Parameter | Enumeration Member | Actual Value |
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

| `w_qr_quant_mode` | Supported `qkv_quant_mode` Values |
| --- | --- |
| MXFP8 (1) | 0, 1, and 2 |
| HiF8 (2) | 0 and 3 |
| HiF4 (3) | 0 and 2 |

## Constraints

- `T >= 0`; `dim` is a multiple of 256 within 1024 to 8192; `q_lora` is 640, 1024, 1536, or 2048; `N` is 1 to 128; `(Dn,Dr)` is `(128,64)`, `(192,64)`, or `(256,0)`; and the KV low-rank dimension is fixed at 512.
- The shape of `kv_cache` is `(block_num,block_size,1,Dcache)`: `block_num` is the number of cache blocks and must be a positive integer; `block_size` is the number of tokens that each cache block holds, with valid values 16, 32, 48, ..., 1024 (inclusive). qkv_quant_mode=1 supports PA_BSND (0) only, and qkv_quant_mode=0/2/3 support PA_BSND/PA_NZ. The input shape is `(T,dim)` for MXFP8 and HiF8 and `(T,dim/2)` for HiF4.
- All inputs are on the same NPU. All inputs except the cache must be contiguous. The inner stride of the cache is `(Dcache,Dcache,1)`, `stride(0) >= block_size*Dcache`, and the first-axis gap and non-zero storage offset are supported. The bytes of missed slots and inter-page gaps remain unchanged.
- When `qkv_quant_mode=1`, the FP8 dtype of the cache Tensor is used as a byte carrier. Each slot stores 512 bytes of E4M3FN NoPE, `2 * Dr` bytes of BF16 RoPE, and 16 bytes of FP32 descale in sequence. NoPE is grouped by 128 elements, and when reading, the decoded FP8 value is multiplied by the corresponding group descale.
- The caller must ensure that non-negative cache indexes are less than `block_num*block_size` and unique. The operator does not read back or check the index values. A negative index only skips the cache write, and the corresponding token still participates in Q/QR and global quantization statistics.
- `Dr=0` must specify `NO_ROPE`. When RoPE is executed, sin/cos must be passed in pairs. When RoPE is disabled, both can be None at the same time; if passed, the shape and type are still checked.
- `ROPE_INTERLEAVE_HALF (1)` pairs by index `(2i, 2i+1)`, and the two rotated components are written to the first half and the second half of the output respectively. `ROPE_HALF (2)` pairs by index `(i, i+Dr/2)`, and the rotated result is still stored by the first and second halves. For both modes, `rope_sin` and `rope_cos` are `(T, Dr)`, and the columns of the coefficients correspond to the columns of the output.
- `norm_eps` must be finite and greater than 0 after conversion to FP32. `qr_scale/kvr_scale` must be finite FP32 values, allow 0 and negative values, and both reject bool. When qkv_quant_mode=2/3, the caller must ensure that `quant_scale_kv` is finite, and 0 and negative values are allowed. When qkv_quant_mode=0/1, it must be None. The operator checks the Tensor metadata only.
- When `T=0`, the metadata is still verified, empty outputs are returned according to the API, the computation kernel is not started, and the cache remains unchanged. The cache width is `512+Dr` for qkv_quant_mode=0/2/3 and `512+2*Dr+16` for qkv_quant_mode=1.
- Decode/Prefill inference is supported, `kv_cache` is updated in place, and automatic differentiation is not provided. Outputs and temporary space reused by phase are allocated internally, with no external out/workspace parameters. A non-empty call requires the current stream to have valid MIX core resources.
- The descale of MXFP8 activations and weights must be E8M0, and UINT8 is not supported. The format of the MXFP8 and HiF4 weight descale must be consistent with that of the corresponding weight. The NZ descale must be an independently allocated FRACTAL_NZ Tensor with a storage offset of 0, and the underlying storage size must be consistent with the descale data volume. For HiF8 weights, the weight descale is ND FP32 regardless of whether ND or NZ is used. HiF4 weight descales are FLOAT32 and store 32-bit scale words bit for bit; preserve their original bit patterns.

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

The following three examples all use MXFP8 inputs in ND layout. Each includes import, input preparation, and invocation, and can be copied and run separately.

### Eager

```python
import torch
import torch_npu
import cann_ops_transformer
from cann_ops_transformer.ops import quant_mla_prolog as prolog

torch.npu.set_device(0)
device = "npu:0"
T, dim, q_lora, N, Dn, Dr = 3, 1024, 1024, 4, 128, 64
bf16 = torch.bfloat16

# Prepare ND inputs. The E8M0 scale encoding 127 indicates a scale value of 1.
inputs = dict(
    x=torch.full((T, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wqa=torch.full((q_lora, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wqb=torch.full((N * (Dn + Dr), q_lora), 0.125).to(torch.float8_e4m3fn).to(device),
    wkva=torch.full((512 + Dr, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wkb=torch.full((N, Dn, 512), 0.125, dtype=bf16, device=device),
    descale_x=torch.full((T, dim // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wqa=torch.full((q_lora, dim // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wqb=torch.full((N * (Dn + Dr), q_lora // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wkva=torch.full((512 + Dr, dim // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    norm_weight_qa=torch.ones(q_lora, dtype=torch.float32, device=device),
    norm_weight_kva=torch.ones(512, dtype=torch.float32, device=device),
    kv_cache=torch.zeros((2, 128, 1, 512 + Dr), dtype=bf16, device=device),
    cache_index=torch.arange(T, dtype=torch.int64, device=device),
    rope_sin=torch.zeros((T, Dr), dtype=bf16, device=device),
    rope_cos=torch.ones((T, Dr), dtype=bf16, device=device),
)
attrs = {
    "w_qr_quant_mode": prolog.WQrQuantMode.A8W8_MXFP8,
    "qkv_quant_mode": prolog.QkvQuantMode.A16C16,
}
q, descale_q, qr, descale_qr = cann_ops_transformer.quant_mla_prolog(**inputs, **attrs)
torch.npu.synchronize()
print(q.shape, q.dtype)
```

### Graph Mode (ACLGraph)

```python
import torch
import torch_npu
import cann_ops_transformer
from cann_ops_transformer.ops import quant_mla_prolog as prolog

torch.npu.set_device(0)
device = "npu:0"
T, dim, q_lora, N, Dn, Dr = 3, 1024, 1024, 4, 128, 64
bf16 = torch.bfloat16

# Prepare ND inputs. The E8M0 scale encoding 127 indicates a scale value of 1.
inputs = dict(
    x=torch.full((T, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wqa=torch.full((q_lora, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wqb=torch.full((N * (Dn + Dr), q_lora), 0.125).to(torch.float8_e4m3fn).to(device),
    wkva=torch.full((512 + Dr, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wkb=torch.full((N, Dn, 512), 0.125, dtype=bf16, device=device),
    descale_x=torch.full((T, dim // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wqa=torch.full((q_lora, dim // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wqb=torch.full((N * (Dn + Dr), q_lora // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wkva=torch.full((512 + Dr, dim // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    norm_weight_qa=torch.ones(q_lora, dtype=torch.float32, device=device),
    norm_weight_kva=torch.ones(512, dtype=torch.float32, device=device),
    kv_cache=torch.zeros((2, 128, 1, 512 + Dr), dtype=bf16, device=device),
    cache_index=torch.arange(T, dtype=torch.int64, device=device),
    rope_sin=torch.zeros((T, Dr), dtype=bf16, device=device),
    rope_cos=torch.ones((T, Dr), dtype=bf16, device=device),
)
attrs = {
    "w_qr_quant_mode": prolog.WQrQuantMode.A8W8_MXFP8,
    "qkv_quant_mode": prolog.QkvQuantMode.A16C16,
}

# Complete the first call before graph capture.
prepared_outputs = cann_ops_transformer.quant_mla_prolog(**inputs, **attrs)
torch.npu.synchronize()

graph = torch.npu.NPUGraph()
with torch.npu.graph(graph):
    q, descale_q, qr, descale_qr = cann_ops_transformer.quant_mla_prolog(**inputs, **attrs)
graph.replay()
torch.npu.synchronize()
print(q.shape, q.dtype)
```

### Graph Mode (NPUGraph-EX)

Pass `cann_ops_transformer.quant_mla_prolog` or `cann_ops_transformer.ops.quant_mla_prolog` to `torch.compile`. Both entries support MXFP8 graph compilation and in-place `kv_cache` update.

```python
import torch
import torch_npu
import cann_ops_transformer
from cann_ops_transformer.ops import quant_mla_prolog as prolog

torch.npu.set_device(0)
device = "npu:0"
T, dim, q_lora, N, Dn, Dr = 3, 1024, 1024, 4, 128, 64
bf16 = torch.bfloat16

# Prepare ND inputs. The E8M0 scale encoding 127 indicates a scale value of 1.
inputs = dict(
    x=torch.full((T, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wqa=torch.full((q_lora, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wqb=torch.full((N * (Dn + Dr), q_lora), 0.125).to(torch.float8_e4m3fn).to(device),
    wkva=torch.full((512 + Dr, dim), 0.125).to(torch.float8_e4m3fn).to(device),
    wkb=torch.full((N, Dn, 512), 0.125, dtype=bf16, device=device),
    descale_x=torch.full((T, dim // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wqa=torch.full((q_lora, dim // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wqb=torch.full((N * (Dn + Dr), q_lora // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    descale_wkva=torch.full((512 + Dr, dim // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).to(device),
    norm_weight_qa=torch.ones(q_lora, dtype=torch.float32, device=device),
    norm_weight_kva=torch.ones(512, dtype=torch.float32, device=device),
    kv_cache=torch.zeros((2, 128, 1, 512 + Dr), dtype=bf16, device=device),
    cache_index=torch.arange(T, dtype=torch.int64, device=device),
    rope_sin=torch.zeros((T, Dr), dtype=bf16, device=device),
    rope_cos=torch.ones((T, Dr), dtype=bf16, device=device),
)
attrs = {
    "w_qr_quant_mode": prolog.WQrQuantMode.A8W8_MXFP8,
    "qkv_quant_mode": prolog.QkvQuantMode.A16C16,
}

# Complete the first call before graph capture.
prepared_outputs = cann_ops_transformer.quant_mla_prolog(**inputs, **attrs)
torch.npu.synchronize()

compiled = torch.compile(
    cann_ops_transformer.quant_mla_prolog,
    backend="npugraph_ex",
    fullgraph=True,
    dynamic=False,
    options={"force_eager": False, "clone_input": False},
)
compiled(**inputs, **attrs)  # Complete graph capture with the first call.
q, descale_q, qr, descale_qr = compiled(**inputs, **attrs)  # Graph replay.
torch.npu.synchronize()
print(q.shape, q.dtype)
```
