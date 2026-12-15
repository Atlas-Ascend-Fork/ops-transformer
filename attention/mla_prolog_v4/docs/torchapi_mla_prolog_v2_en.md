# mla_prolog_v2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-12-03T09:43:18.405Z -->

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

Multi-Head Latent Attention (MLA) preprocessing uses Root Mean Square Normalization (RMSNorm) and Rotary Positional Embedding (RoPE). Q indicates Query, KV indicates the shared low-rank Key/Value vector, and KR indicates the rotary sub-segment of Key. QA/QB/KVA correspond to three projection paths, and Wkb absorbs the non-position-encoding (NoPE) part of Q into 512 dimensions. ND is the linear dense layout, NZ is the FRACTAL_NZ tiled format, BF16/FP32 indicate bfloat16/float32 respectively, and HiF8 uses raw uint8 encoding.

Completes the Multi-Head Latent Attention (MLA) inference preprocessing by fusing projection, Root Mean Square Normalization (RMSNorm), Rotary Positional Embedding (RoPE), optional quantization, and in-place cache update. The input/projection weights use BF16, and the output can be quantized by mode.

## Prototype

The Python wrapper `cann_ops_transformer.mla_prolog_v2` selects the graph entry point during compilation or graph capture. The package exposes the registered Torch operator `torch.ops.cann_ops_transformer.mla_prolog_v2` as `cann_ops_transformer.mla_prolog_v2`. Both entry points update `kv_cache` in place and return only `(q, descale_q, qr)`.

```text
cann_ops_transformer.mla_prolog_v2(
    x,
    wqa,
    wqb,
    wkva,
    wkb,
    norm_weight_qa,
    norm_weight_kva,
    kv_cache,
    cache_index,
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
) -> (Tensor, Tensor, Tensor)
```

## Parameters

Parameters before `*` are required and can be passed by position or keyword. Parameters after `*` are optional and can be passed by keyword only. The mandatory conditions of `quant_scale_kv` and the RoPE parameters in specific modes are described in the following table.

| Parameter | Type | Required/Optional | Description | Data Type | Dimension (shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | Required | Input hidden state in ND format. | bfloat16 | `(T,dim)` |
| `wqa` | Tensor | Required | Query low-rank projection weight that projects the dim-dimension input to the q_lora dimension. Format: ND/FRACTAL_NZ. | bfloat16 | `ND:(q_lora,dim); NZ:(dim,q_lora)` |
| `wqb` | Tensor | Required | Q up-projection weight. Format: ND/FRACTAL_NZ. | bfloat16 | `ND:(N*(Dn+Dr),q_lora); NZ:(q_lora,N*(Dn+Dr))` |
| `wkva` | Tensor | Required | KVA projection weight. Format: ND/FRACTAL_NZ. | bfloat16 | `ND:(512+Dr,dim); NZ:(dim,512+Dr)` |
| `wkb` | Tensor | Required | Per-head Q-NoPE absorption weight that does not participate in cache generation. Format: ND. | bfloat16 | `(N,Dn,512)` |
| `norm_weight_qa` | Tensor | Required | Gamma of the QA RMSNorm. Format: ND. | float32 | `(q_lora,)` |
| `norm_weight_kva` | Tensor | Required | Gamma of the KV RMSNorm. Format: ND. | float32 | `(512,)` |
| `kv_cache` | Tensor | Required | KV/KR combined cache updated in place. Only the slots corresponding to valid indexes are written. Format: ND carrier. `block_num` is the total number of cache pages. The start of page `p` is offset by `p * kv_cache.stride(0)` elements from the first element of `kv_cache`, including the gap between pages. | qkv_quant_mode=0:bfloat16; qkv_quant_mode=1/2:float8_e4m3fn; qkv_quant_mode=3:uint8 | `(block_num,block_size,1,Dcache)` |
| `cache_index` | Tensor | Required | Linear cache index of each token. When `cache_index[t]` is non-negative, the page number is `cache_index[t] // block_size` and the position within the page is `cache_index[t] % block_size`. A negative value skips the cache write. Format: ND. | int64 | `(T,)` |
| `qkv_quant_mode` | int or QkvQuantMode | Required | Q/Cache output mode. Supports integers 0/1/2/3 or the corresponding QkvQuantMode enumeration. See the mode table. Required and has no default value. | - | - |
| `quant_scale_kv` | Optional[Tensor] | Optional | Default None. Required when qkv_quant_mode=2/3, must be finite, and allows 0 and negative values. Must be None when qkv_quant_mode=0/1. The cache is quantized by value*quant_scale_kv. Format: ND. | float32 | `(1,)` |
| `rope_sin` | Optional[Tensor] | Optional | Default None. Required when RoPE is enabled and passed in pairs with rope_cos. Format: ND. | bfloat16 | `(T,Dr)` |
| `rope_cos` | Optional[Tensor] | Optional | Default None. RoPE cosine parameter passed in pairs with rope_sin. Format: ND. | bfloat16 | `(T,Dr)` |
| `norm_eps` | float | Optional | Default 1e-5. Shared by the two RMSNorm paths. After conversion to FP32, it must be finite and greater than 0, and bool is rejected. | - | - |
| `cache_mode` | int, CacheMode or str | Optional | The cache in-page layout is independent of the weight format. `PA_BSND` (0) stores the payload contiguously by token. `PA_NZ` (1) arranges data within a page by `(32-byte fragment, token, bytes within the fragment)`, and when reading a token, its bytes are concatenated in fragment order. The default is `PA_BSND` (0). `qkv_quant_mode=1` supports `PA_BSND` only. | - | - |
| `qr_scale` | float | Optional | Default 1.0. Multiplier after QA normalization. It must be a finite FP32 value, allows 0 and negative values, and bool is rejected. | - | - |
| `kvr_scale` | float | Optional | Default 1.0. Multiplier after KV normalization that does not scale KR. The value requirements are the same as those of qr_scale. | - | - |
| `rope_mode` | int or RopeMode | Optional | Default RopeMode.ROPE_INTERLEAVE_HALF (1). Supports NO_ROPE (0), ROPE_INTERLEAVE_HALF (1), and ROPE_HALF (2). | - | - |
| `return_qr` | bool | Optional | Default False. When True, the qr output slot is filled. | - | - |

The Shape values of `wqa`, `wqb`, and `wkva` in the table refer to the Python-visible logical shape (`Tensor.shape`). The three must all use ND or all use FRACTAL_NZ. ND passes `(output dimension, input dimension)`. NZ passes the same transposed group of weights as `(input dimension, output dimension)` and uses the actual FRACTAL_NZ storage. Transposing or reshaping alone cannot complete the NZ format conversion.

<!-- npu="960" id8 -->
- <term>Ascend 960DT products</term>: The original FRACTAL_NZ tensors with `storage_offset()` equal to zero are required. Views are unsupported for these weights.
<!-- end id8 -->

T is the number of tokens, N is the number of heads, block_num is the number of cache blocks, and block_size is the number of tokens that each block holds. Dcache is `512+2*Dr+16` when qkv_quant_mode=1, and `512+Dr` otherwise. HiF8 uses a raw uint8 encoding carrier.

## Return Values

| Return Item | Type | Required/Optional | Description | Data Type | Dimension (shape) |
| --- | --- | --- | --- | --- | --- |
| q | Tensor | Required | Concatenation of Q-NoPE and Q-RoPE, with `512+Dr` values per head. | qkv_quant_mode=0/1:bfloat16; qkv_quant_mode=2:float8_e4m3fn; qkv_quant_mode=3:uint8 | `(T,N,512+Dr)` |
| descale_q | Tensor | Required | Q dequantization multiplier. When qkv_quant_mode=2 and T=0, an empty Tensor with the shape `(0,N,1)` is returned. When qkv_quant_mode=0/1, or qkv_quant_mode=3 and T=0, an empty Tensor with the shape `(0,)` is returned. | float32 | qkv_quant_mode=2:(T,N,1); qkv_quant_mode=3,T>0:(1,); otherwise:(0,) |
| qr | Tensor | Required | Filled only when return_qr=True. Otherwise the shape is (0,). | bfloat16 | return_qr=True:(T,q_lora); otherwise:(0,) |

## Enumerations

| Parameter | Enumeration Member | Actual Value |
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

- `T >= 0`; `dim` is a multiple of 256 within 1024 to 8192; `q_lora` is 640, 1024, 1536, or 2048; `N` is 1 to 128; `(Dn,Dr)` is `(128,64)`, `(192,64)`, or `(256,0)`; and the KV low-rank dimension is fixed at 512.
- The shape of `kv_cache` is `(block_num,block_size,1,Dcache)`: `block_num` is the number of cache blocks and must be a positive integer; `block_size` is the number of tokens that each cache block holds, with valid values 16, 32, 48, ..., 1024 (inclusive). qkv_quant_mode=1 supports PA_BSND (0) only, and qkv_quant_mode=0/2/3 support PA_BSND/PA_NZ. The input accepts the combined-axis `(T,dim)` only.
- All inputs are on the same NPU. All inputs except the cache must be contiguous. The inner stride of the cache is `(Dcache,Dcache,1)`, `stride(0) >= block_size*Dcache`, and the first-axis gap and non-zero storage offset are supported. The bytes of missed slots and inter-page gaps remain unchanged.
- When `qkv_quant_mode=1`, the FP8 dtype of the cache Tensor is used as a byte carrier. Each slot stores 512 bytes of E4M3FN NoPE, `2 * Dr` bytes of BF16 RoPE, and 16 bytes of FP32 descale in sequence. NoPE is grouped by 128 elements, and when reading, the decoded FP8 value is multiplied by the corresponding group descale.
- The caller must ensure that all nonnegative `cache_index` values are unique and less than `block_num * block_size`. Negative indices skip cache writes only. These tokens still contribute to Q, QR, and the global Q quantization statistics in mode 3. The host does not read back indices. The index requirements apply on both platforms.
- `Dr=0` must specify `NO_ROPE`. When RoPE is executed, sin/cos must be passed in pairs. When RoPE is disabled, both can be None at the same time; if passed, the shape and type are still checked.
- `ROPE_INTERLEAVE_HALF (1)` pairs by index `(2i, 2i+1)`, and the two rotated components are written to the first half and the second half of the output respectively. `ROPE_HALF (2)` pairs by index `(i, i+Dr/2)`, and the rotated result is still stored by the first and second halves. For both modes, `rope_sin` and `rope_cos` are `(T, Dr)`, and the columns of the coefficients correspond to the columns of the output.
- `norm_eps` must be finite and greater than 0 after conversion to FP32. `qr_scale/kvr_scale` must be finite FP32 values, allow 0 and negative values, and both reject bool. When qkv_quant_mode=2/3, the caller must ensure that `quant_scale_kv` is finite, and 0 and negative values are allowed. When qkv_quant_mode=0/1, it must be None. The operator checks the Tensor metadata only.
- When `T=0`, the metadata is still verified, empty outputs are returned according to the API, the computation kernel is not started, and the cache remains unchanged. The cache width is `512+Dr` for qkv_quant_mode=0/2/3 and `512+2*Dr+16` for qkv_quant_mode=1.
- Decode and Prefill inference are supported. Eager, ACLGraph, and NPUGraph-EX all update the `kv_cache` passed by the caller in place. Automatic differentiation is not provided. Outputs and temporary space reused by phase are allocated internally, with no external out/workspace parameters. A non-empty call requires the current stream to have valid MIX core resources.

<!-- npu="960" id9 -->
- <term>Ascend 960DT products</term>: For indices beyond capacity, the kernel skips the write.
<!-- end id9 -->

<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT products</term>: For indices beyond capacity, the platform may raise an AICore error.
<!-- end id10 -->

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

The following three examples all use non-quantized inputs in ND layout. Each includes import, input preparation, and invocation, and can be copied and run separately.

### Eager

```python
import torch
import torch_npu
import cann_ops_transformer
from cann_ops_transformer.ops import mla_prolog_v2 as prolog

torch.npu.set_device(0)
device = "npu:0"
T, dim, q_lora, N, Dn, Dr = 3, 1024, 1024, 4, 128, 64
bf16 = torch.bfloat16

# Prepare a group of ND inputs.
inputs = dict(
    x=torch.full((T, dim), 0.125, dtype=bf16, device=device),
    wqa=torch.full((q_lora, dim), 0.125, dtype=bf16, device=device),
    wqb=torch.full((N * (Dn + Dr), q_lora), 0.125, dtype=bf16, device=device),
    wkva=torch.full((512 + Dr, dim), 0.125, dtype=bf16, device=device),
    wkb=torch.full((N, Dn, 512), 0.125, dtype=bf16, device=device),
    norm_weight_qa=torch.ones(q_lora, dtype=torch.float32, device=device),
    norm_weight_kva=torch.ones(512, dtype=torch.float32, device=device),
    kv_cache=torch.zeros((2, 128, 1, 512 + Dr), dtype=bf16, device=device),
    cache_index=torch.arange(T, dtype=torch.int64, device=device),
    rope_sin=torch.zeros((T, Dr), dtype=bf16, device=device),
    rope_cos=torch.ones((T, Dr), dtype=bf16, device=device),
)
attrs = {"qkv_quant_mode": prolog.QkvQuantMode.A16C16}
q, descale_q, qr = prolog(**inputs, **attrs)
torch.npu.synchronize()
print(q.shape, q.dtype)
```

### Graph Mode (ACLGraph)

```python
import torch
import torch_npu
import cann_ops_transformer
from cann_ops_transformer.ops import mla_prolog_v2 as prolog

torch.npu.set_device(0)
device = "npu:0"
T, dim, q_lora, N, Dn, Dr = 3, 1024, 1024, 4, 128, 64
bf16 = torch.bfloat16

# Prepare a group of ND inputs.
inputs = dict(
    x=torch.full((T, dim), 0.125, dtype=bf16, device=device),
    wqa=torch.full((q_lora, dim), 0.125, dtype=bf16, device=device),
    wqb=torch.full((N * (Dn + Dr), q_lora), 0.125, dtype=bf16, device=device),
    wkva=torch.full((512 + Dr, dim), 0.125, dtype=bf16, device=device),
    wkb=torch.full((N, Dn, 512), 0.125, dtype=bf16, device=device),
    norm_weight_qa=torch.ones(q_lora, dtype=torch.float32, device=device),
    norm_weight_kva=torch.ones(512, dtype=torch.float32, device=device),
    kv_cache=torch.zeros((2, 128, 1, 512 + Dr), dtype=bf16, device=device),
    cache_index=torch.arange(T, dtype=torch.int64, device=device),
    rope_sin=torch.zeros((T, Dr), dtype=bf16, device=device),
    rope_cos=torch.ones((T, Dr), dtype=bf16, device=device),
)
attrs = {"qkv_quant_mode": prolog.QkvQuantMode.A16C16}

# Complete the first call before graph capture.
prepared_outputs = prolog(**inputs, **attrs)
torch.npu.synchronize()

graph = torch.npu.NPUGraph()
with torch.npu.graph(graph):
    q, descale_q, qr = prolog(**inputs, **attrs)
graph.replay()
torch.npu.synchronize()
print(q.shape, q.dtype)
```

### Graph Mode (NPUGraph-EX)

```python
import torch
import torch_npu
import cann_ops_transformer
from cann_ops_transformer.ops import mla_prolog_v2 as prolog

torch.npu.set_device(0)
device = "npu:0"
T, dim, q_lora, N, Dn, Dr = 3, 1024, 1024, 4, 128, 64
bf16 = torch.bfloat16

# Prepare a group of ND inputs.
inputs = dict(
    x=torch.full((T, dim), 0.125, dtype=bf16, device=device),
    wqa=torch.full((q_lora, dim), 0.125, dtype=bf16, device=device),
    wqb=torch.full((N * (Dn + Dr), q_lora), 0.125, dtype=bf16, device=device),
    wkva=torch.full((512 + Dr, dim), 0.125, dtype=bf16, device=device),
    wkb=torch.full((N, Dn, 512), 0.125, dtype=bf16, device=device),
    norm_weight_qa=torch.ones(q_lora, dtype=torch.float32, device=device),
    norm_weight_kva=torch.ones(512, dtype=torch.float32, device=device),
    kv_cache=torch.zeros((2, 128, 1, 512 + Dr), dtype=bf16, device=device),
    cache_index=torch.arange(T, dtype=torch.int64, device=device),
    rope_sin=torch.zeros((T, Dr), dtype=bf16, device=device),
    rope_cos=torch.ones((T, Dr), dtype=bf16, device=device),
)
attrs = {"qkv_quant_mode": prolog.QkvQuantMode.A16C16}

# Complete the first call before graph capture.
prepared_outputs = prolog(**inputs, **attrs)
torch.npu.synchronize()

compiled = torch.compile(
    prolog,
    backend="npugraph_ex",
    fullgraph=True,
    dynamic=False,
    options={"force_eager": False, "clone_input": False},
)
compiled(**inputs, **attrs)  # Complete graph capture with the first call.
q, descale_q, qr = compiled(**inputs, **attrs)  # Graph replay.
torch.npu.synchronize()
print(q.shape, q.dtype)
```
