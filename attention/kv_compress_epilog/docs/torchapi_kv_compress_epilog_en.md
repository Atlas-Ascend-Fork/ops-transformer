# kv_compress_epilog

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T10:56:15.099Z -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Supported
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

    Updates the cache in place through quantization compression in the Epilog phase of the KV Cache. Encapsulates aclnnKvCompressEpilog. Quantizes and compresses bfloat16 activation values x, and scatters them into cache based on slot_mapping. Tokens with a value of -1 in slot_mapping are skipped, and tokens with out-of-range values are silently skipped. Under quant_mode=0/1/2, the last 64 columns of the trailing axis d of x form the rope segment, and the first d-64 columns form the nope segment; quant_mode=3/4/5/6/7/8 quantizes the entire row (without rope/nope split). Supports nine quantization modes:
  - `"fp8_bf16"`/`"fp8_e8m0"` (internal 0/1): per-group dynamic quantization and compression to FP8 (packed as uint8), with the rope segment remaining bfloat16; the two modes differ only in the representation of each group's scale (bf16 / e8m0);
  - `"hifloat8_fp4"` (internal 2): the rope segment uses hifloat8 **static** quantization (multiplied by x_scale and then cast to hifloat8); the nope segment uses per-group **float4_E2M1 dynamic** quantization (scale = in-group amax/6, written out in bfloat16).
  <!-- npu="A3,910b" id10 -->
  - <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: `"int8_bf16"` (internal 1): the nope segment (first 448 columns, 7 groups of 64 elements each) uses INT8 **symmetric dynamic** quantization (scale = in-group amax/127, written out in bfloat16), and the rope segment remains bfloat16; requires d=512.
  <!-- end id10 -->
  - `"nope_rope_fp8_bf16"` (internal 3, enumeration NOPE_ROPE_FP8_BF16): performs **MXFP8_BF16 full-row** dynamic quantization on the entire row x by quant_group_size (only 32 supported) (cache is float8_e4m3fn/float8_e5m2, scale = in-group amax/FP8_MAX written out in bf16, and when round_scale=True the scale is rounded up to a power of 2), without rope/nope split;
  - `"nope_rope_fp4_bf16"` (internal 4, enumeration NOPE_ROPE_FP4_BF16): performs **MXFP4_BF16 full-row** quantization on the entire row x (every two elements share one E2M1 byte, the shared exponent scale is bit-encoded as bf16, quant_group_size supports 16/32, and 16 is the primary scenario).
  - `"hifloat4"` (5) and `"hifloat8"` (6) quantize the full row to HiF4 and HiF8, respectively. See [product and layout constraints](../README_en.md#constraints).
  - `"nope_rope_fp4_e8m0"` (internal 7, enumeration NOPE_ROPE_FP4_E8M0): quantizes the entire row to MXFP4_E8M0 with one E8M0 scale byte per group.
  - `"nope_rope_fp8_e8m0"` (internal 8, enumeration NOPE_ROPE_FP8_E8M0): quantizes the entire row to MXFP8_E8M0 with one E8M0 scale byte per group.

- Semantics:

    The underlying aclnn API implements cacheRef in place. This Python API has the same in-place semantics: it updates the input cache directly, and rows not hit by slot_mapping retain their original values. In the schema, cache is marked as `Tensor(a!)`. **This API has no return value**. After the call, use the input cache directly.

## Function Prototype

```python
cann_ops_transformer.kv_compress_epilog(cache, x, slot_mapping, *, quant_group_size=64, quant_mode="fp8_e8m0", round_scale=True, x_scale=1.0) -> None
```

## Parameters

<table style="undefined;table-layout: fixed; width:1625px"><colgroup>
<col style="width: 147px">
<col style="width: 132px">
<col style="width: 132px">
<col style="width: 480px">
<col style="width: 330px">
<col style="width: 280px">
</colgroup>
<thead>
<tr>
    <th>Parameter</th>
    <th>Type</th>
    <th>Optional/Required</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Dimension (shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>cache</td>
        <td>Tensor</td>
        <td>required</td>
        <td>KV Cache of the current layer, updated in place. <code>quant_mode=0/1/2</code> supports only four-dimensional paging <code>[blockNum, blockSize, 1, headDim]</code> (num_slots = blockNum × blockSize); <code>quant_mode=3/4/5/6</code> supports two-dimensional tiling <code>[N, concatCol]</code> or four-dimensional paging <code>[blockNum, blockSize, 1, cacheCol]</code>. <b>The trailing axis must be ≥ the number of bytes written per row</b> (see Constraints). The paging layout supports non-contiguity only in the blockNum dimension, and the 2D tiling supports non-contiguous row stride. <br><code>quant_mode=7/8</code>: 2D <code>[N, R]</code> uses strides <code>(s, 1)</code> with s ≥ R when N &gt; 1. 4D <code>[B, H, 1, 8R]</code> uses strides <code>(H*k, k, 8R, 1)</code> with k ≥ 8R. R is the number of bytes per token, including scales. The data format is $ND$.</td>
        <td>uint8, float8_e4m3fn, float8_e5m2</td>
        <td>2D (N, concatCol) or 4D (blockNum, blockSize, 1, cacheCol)<br>quant_mode=7/8: (N, R) or (B, H, 1, 8R)</td>
    </tr>
    <tr>
        <td>x</td>
        <td>Tensor</td>
        <td>required</td>
        <td>Activation input to be quantized. For quant_mode=0/1/2, d must satisfy d % 64 == 0 and 64 &lt; d ≤ 8192; for quant_mode=3/4, d must satisfy 0 &lt; d ≤ 8192, d % quant_group_size == 0, and d % 128 == 0. For quant_mode=7/8, 0 &lt; d ≤ 8192. The dimension d must be a multiple of 64 when quant_group_size=32 and of 128 when quant_group_size=128. The data format is $ND$.</td>
        <td>bfloat16</td>
        <td>(bs, d)</td>
    </tr>
    <tr>
        <td>slot_mapping</td>
        <td>Tensor</td>
        <td>required</td>
        <td>Index mapping from token to cache slot. The value range of elements is [-1, num_slots - 1], where num_slots is the cache capacity in tokens. -1 indicates that the token is skipped. The number of dimensions must equal that of x minus 1. Data format: $ND$.</td>
        <td>int32, int64</td>
        <td>(bs)</td>
    </tr>
    <tr>
        <td>quant_group_size</td>
        <td>int</td>
        <td>optional</td>
        <td>Quantization group size. Default value: 64. When quant_mode=0/1, the kernel uses a fixed value of 64. When quant_mode=2, only 16/32/64 is supported, and (d-64) % quant_group_size == 0 must be satisfied. quant_mode=3 requires 32. quant_mode=4 supports 16 or 32. quant_mode=5 requires 64. quant_mode=6 ignores this attribute. quant_mode=7 requires 32. quant_mode=8 supports 32 or 128. On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, quant_mode=1 must be 64.</td>
        <td>INT</td>
        <td>-</td>
    </tr>
    <tr>
        <td>quant_mode</td>
        <td>str</td>
        <td>Optional</td>
        <td>Quantization mode (string, case-insensitive; TorchNPU internally maps it to the operator-side int via enumeration). The default value is <code>"fp8_e8m0"</code>. Among these modes, <code>"fp8_bf16"</code> and <code>"fp8_e8m0"</code> use the same per-group FP8 quantization method (the nope segment is dynamically quantized per group to FP8(e4m3) and packed into uint8, while the rope segment remains bfloat16), and differ only in the scale representation. Optional values and meanings:
            <ul>
                <li><code>"fp8_bf16"</code> (internal 0): per-group FP8 quantization. The group size is determined by quant_group_size (fixed to 64 in the kernel). Each group has one <b>bf16</b> scale.</li>
                <li><code>"fp8_e8m0"</code> (internal 1): per-group FP8 quantization. Each group has one <b>e8m0</b> (power-of-2 exponent) scale, that is, MX-FP8 microscaling.</li>
                <li><code>"hifloat8_fp4"</code> (internal 2): HiFloat8 <b>static</b> quantization for the rope segment (last 64 columns of the tail axis) (cast to HiFloat8 after multiplying by x_scale); per-group <b>float4_E2M1 dynamic</b> quantization for the nope segment (first d-64 columns) (scale = group amax/6, written out in bf16).</li>
                <li><code>"int8_bf16"</code> (internal 1, carried only by <term>Atlas A2 products</term> and <term>Atlas A3 products</term>): the nope segment (first 448 columns, 7 groups of 64 elements each) uses <b>INT8 symmetric dynamic</b> quantization (scale = in-group amax/127, written out in bf16), and the rope segment retains the original bf16 bit pattern; requires d=512 and headDim≥608, with a fixed length of 608B per token row.</li>
                <li><code>"nope_rope_fp8_bf16"</code> (internal 3): full-row MXFP8_BF16 quantization (enumeration NOPE_ROPE_FP8_BF16=3, covering the entire nope+rope row, x is bf16); cache must be float8_e4m3fn/float8_e5m2, quant_group_size supports only 32, and cache supports 2D tiling/4D paging layout.</li>
                <li><code>"nope_rope_fp4_bf16"</code> (internal 4): full-row MXFP4_BF16 quantization (enumeration NOPE_ROPE_FP4_BF16=4); cache must be uint8, quant_group_size supports 16/32, and cache supports 2D tiling/4D paging layout (primary scenario group=16).</li>
                <li><code>"hifloat4"</code> (5) Packed HiF4, groups of 64, UINT8 cache.</li>
                <li><code>"hifloat8"</code> (6) Static HiF8 with x_scale, UINT8 cache.</li>
                <li><code>"nope_rope_fp4_e8m0"</code> (7) MXFP4_E8M0 full-row quantization. Supports flat 2D and paged 4D caches.</li>
                <li><code>"nope_rope_fp8_e8m0"</code> (8) MXFP8_E8M0 full-row quantization. Supports flat 2D and paged 4D caches.</li>
            </ul>
            quant_mode=0/1/2/3/4/5/6/7/8 used in the following Constraints section refers to the corresponding internal int values listed above (int8_bf16 and fp8_e8m0 are both 1, and are routed by platform).</td>
        <td>STR</td>
        <td>-</td>
    </tr>
    <tr>
        <td>round_scale</td>
        <td>bool</td>
        <td>optional</td>
        <td>Whether to round up the scale of each group to a power of 2 in group mode. Default value: True. Not effective when quant_mode=2/4 or for int8_bf16 on A2/A3.</td>
        <td>BOOL</td>
        <td>-</td>
    </tr>
    <tr>
        <td>x_scale</td>
        <td>float</td>
        <td>optional</td>
        <td>Scaling factor of static hifloat8 quantization in the rope segment when quant_mode=2. Reserved and unused when quant_mode=0/1 (also not effective for int8_bf16 on A2/A3). Default value: 1.0.</td>
        <td>float</td>
        <td>-</td>
    </tr>
</tbody>
</table>

<!-- npu="960" id18 -->
- <term>Ascend 960DT products</term>:
  - Cache data type: uint8 for quant_mode=0/1/2/4/5/6/7 and float8_e4m3fn or float8_e5m2 for quant_mode=3/8.
  - quant_mode supports 0/1/2/3/4/5/6/7/8.
<!-- end id18 -->
<!-- npu="950" id11 -->
- <term>Ascend 950PR&950DT products</term>:
  - cache data type: uint8 when quant_mode=0/1/2/4/6/7, and float8_e4m3fn or float8_e5m2 when quant_mode=3/8.
  - quant_mode supports 0/1/2/3/4/6/7/8.
<!-- end id11 -->
<!-- npu="A3,910b" id12 -->
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term>:
  - cache data type supports only uint8.
  - When quant_mode=1, the last dimension d of x must be 512.
<!-- end id12 -->

## Returns

This API has no return value. The computation result is written back to the input tensor `cache` in place. After computation, the shape and dtype of `cache` remain unchanged; rows not hit by `slot_mapping` retain their original values.

## Constraints

- This API supports use in inference scenarios.
- This API supports calls in both single-operator mode and TorchAir graph mode (the GE converter registered via graph_convert is lowered to the KvCompressEpilog operator, and the results in eager mode and graph mode are consistent).
- `quant_mode=0/1/2`: cache supports only the 4D shape `[blockNum, blockSize, 1, headDim]`, and the second-to-last dimension is fixed to 1 (one compressed vector per token). `quant_mode=3/4`: cache supports 2D tiling or 4D paging. See the parameter table above and the Constraints section for details.
- Non-contiguous cache: for quant_mode=0/1/2, only the blockNum dimension supports non-contiguity, and data within a block (the blockSize and headDim dimensions) must be contiguous. For quant_mode=3/4, the 2D tiling supports non-contiguous row stride, and the 4D paging supports non-contiguity in the blockNum dimension (the inside of a block must be contiguous).
- headDim constraint: headDim, the last dimension of cache, must be ≥ the number of bytes written per row kvCacheCol = align(concatCol). concatCol is calculated by quantization mode:
  - quant_mode=0/1: concatCol = (d−64) + 128 + ⌈(d−64)/64⌉ × scaleBytes, where scaleBytes is 2 for mode 0 and 1 for mode 1;
  - quant_mode=2: concatCol = 64 + (d−64)/2 + (d−64)/quant_group_size × 2;
  - quant_mode=1 (A2/A3): kvCacheCol is always 608 (rope 128B | nope 448B | scale 14B | pad 18B);
  - Alignment rule: for quant_mode=1, no padding is applied and kvCacheCol = concatCol; for quant_mode=0/2, data is aligned to 32 bytes and kvCacheCol = ⌈concatCol / 32⌉ × 32 bytes.
  - Example: d=512, quant_mode=1 → kvCacheCol=583 → headDim ≥ 583 (640 is used in this example); quant_mode=1 (A2/A3) → kvCacheCol=608 → headDim ≥ 608.
- The dimension of slot_mapping should be equal to the dimension of x minus 1. That is, slot_mapping is obtained by flattening all dimensions of x except the last one.
- For modes 0/1/2, the last dimension of x (the d axis) must satisfy d % 64 == 0 and 64 < d ≤ 8192. Per-group quantization is performed with every 64 elements as a group.
- When quant_mode=3/4, the last dimension of x (the d axis) must satisfy 0 < d ≤ 8192, d % quant_group_size == 0, and d % 128 == 0 (whole-row quantization, without rope/nope split).
- When quant_mode=2, quant_group_size supports only 16/32/64, and the length of the nope segment (d-64) must be divisible by quant_group_size.
<!-- npu="960" id19 -->
- On <term>Ascend 960DT products</term>, quant_mode supports 0/1/2/3/4/5/6/7/8. For quant_mode=5, d must be a multiple of 64 with 0 < d ≤ 8192, quant_group_size must be 64, and x_scale must be 1.0. round_scale has no effect.
<!-- end id19 -->
<!-- npu="950" id8 -->
- On <term>Ascend 950PR&950DT products</term>, quant_mode=1 is group (e8m0) quantization, and quant_mode supports 0/1/2/3/4/6/7/8.
<!-- end id8 -->
<!-- npu="A3,910b" id9 -->
- On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, quant_mode supports only 1 (INT8 quantization): d must be 512, quant_group_size must be 64, and headDim must be ≥ 608; round_scale/x_scale are not effective, and other values report an error.
<!-- end id9 -->
- Valid indices in `slot_mapping` must be unique and in the range `[0, num_slots - 1]`. Duplicate indices can produce incorrect results. The operator skips tokens with index `-1`. For `quant_mode=3/4/5/6/7/8`, it skips all out-of-range indices.
- For quant_mode=7/8, explicitly set `quant_group_size` (Q).
  - Both `x[bs, d]` and `slot_mapping[bs]` may be non-contiguous. The input dimensions must satisfy `bs > 0` and `0 < d ≤ 8192`. When `quant_group_size=32`, `d` must be a multiple of 64. When `quant_group_size=128`, `d` must be a multiple of 128.
  - `round_scale` only supports `True`. `x_scale` only supports its default value of `1.0`.
  - Each token occupies `R = V + d/Q` bytes. The last dimension `d` of `x` is the number of elements per token. The quantized data occupies `V` bytes per token, excluding scales. `V = d/2` for `quant_mode=7` and `V = d` for `quant_mode=8`. The scales occupy `d/Q` bytes per token.
  - A 2D cache `[N, R]` must have strides `(s, 1)` with `s ≥ R` when `N > 1`. Gap bytes remain unchanged. A 4D cache `[B, H, 1, 8R]` must have strides `(H*k, k, 8R, 1)` with `k ≥ 8R`. Each row stores eight data records followed by eight scale records. The 2D and 4D layouts hold `N` and `8 × B × H` tokens, respectively.

## Deterministic Computation

Defaults to a deterministic implementation.

## Calling Example

- Single-operator call

    ```python
    import torch
    import torch_npu
    from cann_ops_transformer.ops import kv_compress_epilog

    # cache is 4D [blockNum, blockSize, 1, headDim], num_slots = blockNum*blockSize
    # headDim must be >= kvCacheCol (kvCacheCol=323 when d=256/quant_mode=1, head_dim=384 meets this requirement)
    block_num, block_size, head_dim = 128, 16, 384
    bs, d = 1024, 256

    cache = torch.zeros(block_num, block_size, 1, head_dim, dtype=torch.uint8).npu()
    x = torch.randn(bs, d, dtype=torch.bfloat16).npu()
    slot_mapping = torch.arange(bs, dtype=torch.int32).npu()

    kv_compress_epilog(
        cache, x, slot_mapping, quant_group_size=64, quant_mode="fp8_e8m0", round_scale=True, x_scale=1.0)
    print(cache.shape, cache.dtype)
    ```

- Graph mode (torchair) call

    Reuse cache/x/slot_mapping constructed in the single-operator example above. Compile with the torchair backend and then call:

    ```python
    import torchair

    class KvCompressEpilogModel(torch.nn.Module):
        def forward(self, cache, x, slot_mapping):
            kv_compress_epilog(
                cache, x, slot_mapping,
                quant_group_size=64, quant_mode="fp8_e8m0", round_scale=True, x_scale=1.0)
            return cache

    model = KvCompressEpilogModel().npu()
    npu_backend = torchair.get_npu_backend()
    model = torch.compile(model, backend=npu_backend, dynamic=False)
    model(cache, x, slot_mapping)
    print(cache.shape, cache.dtype)
    ```
