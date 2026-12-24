# aclnnKvCompressEpilog

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T10:55:47.358Z -->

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

- Description: In the epilog phase of the KV Cache, performs in-place compressed updates on the KV Cache. Quantizes and compresses the `bfloat16` activations, and then scatters them into the cache based on `slotMapping`. Tokens with the value -1 are skipped and not processed, and tokens with out-of-range values are silently skipped. For `quantMode=0/1/2`, the last 64 columns of the last dimension `d` of `x` form the rope segment and the first `d-64` columns form the nope segment; `quantMode=3/4/5/6/7/8` quantizes the entire row (without rope/nope split). Supports nine quantization modes: group(bf16 scale), group(e8m0 scale), rope hifloat8 static + nope FLOAT4_E2M1 dynamic, MXFP8_BF16 full-row, MXFP4_BF16 full-row, HiF4, HiF8, MXFP4_E8M0 full-row, and MXFP8_E8M0 full-row.
<!-- npu="A3,910b" id10 -->
- On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, `quantMode=1` carries nope INT8 symmetric dynamic quantization (rope remains bfloat16).
<!-- end id10 -->

- Formula:

  Computes the amax of each group along the last dimension (d axis) of `x` and quantizes each group to the target dtype. Group g is denoted as $x_g$:

  - Scenario 1 (quantMode=0): group(64) is quantized to FP8, `scale` is stored as `bfloat16`; the rope part remains `bfloat16`.

    $$
    scale_g = \frac{\max(|x_g|)}{FP8\_MAX}, \quad q_i = \mathrm{round}\left(\frac{x_i}{scale_g}\right)
    $$

  - Scenario 2 (quantMode=1): Same as scenario 1, but `scale` is stored as `float8_e8m0`. When `roundScale=true`, `scale` is rounded up to a power of 2.

  - Scenario 3 (quantMode=2): The rope part (last 64 columns) applies hifloat8 **static** quantization, and the nope part (first d-64 columns) applies per-group **FLOAT4_E2M1 dynamic** quantization (`FP4\_MAX=6.0`), `scale` is written as `bfloat16`, and `roundScale` does not take effect:

    $$
    rope_i = \mathrm{hifloat8}(x_i \cdot xScale), \qquad
    scale_g = \frac{\max(|x_g|)}{FP4\_MAX}, \quad nope_i = \mathrm{FLOAT4\_E2M1}\left(\frac{x_i}{scale_g}\right)
    $$

  - Scenario 4 (quantMode=1, carried as INT8 on <term>Atlas A2 products</term> and <term>Atlas A3 products</term>): `d` is fixed to 512; the first 448 columns form the nope segment (7 groups of 64 elements each) and undergo INT8 **symmetric dynamic** quantization; the last 64 columns form the rope segment and are written with the original `bfloat16` bit pattern. `scale` is written as `bfloat16`, and `roundScale` and `xScale` do not take effect. Each token row has a fixed length of 608B: rope 128B | nope 448B | scale 14B | pad 18B (written as 0). Rounding follows RNE (round half to even) of the mathematical true value:

    $$
    amax_g = \max(|x_g|), \quad
    scale_g = \begin{cases} 1.0, & amax_g = 0 \\ \frac{amax_g}{127}, & amax_g \neq 0 \end{cases}, \quad
    q_i = \mathrm{clip}\left(\mathrm{RNE}\left(\frac{x_i}{scale_g}\right), -128, 127\right)
    $$

  - Scenario 5 (quantMode=3, MXFP8_BF16 full-row): the entire row is grouped by `quantGroupSize` (only 32 is supported) for MXFP8 dynamic quantization, with the cache being `float8_e4m3fn/float8_e5m2` (`FP8\_MAX` takes 448/57344 respectively):

    $$
    scale_g = \frac{\max(|x_g|, 10^{-4})}{FP8\_MAX}, \quad q_i = \mathrm{round}\left(\frac{x_i}{scale_g}\right)
    $$

    When `roundScale=true`, `scale` is rounded up to a power of 2; `scale` is written as `bfloat16`.

  - Scenario 6 (quantMode=4, MXFP4_BF16 full-row): the entire row undergoes MXFP4 quantization, where every two elements are packed into one E2M1 byte (RNE), and the shared exponent `scale` is bit-encoded as `bfloat16` (with bit-level correction for Inf/NaN/0). `quantGroupSize` supports 16/32.

  - Scenario 7 (quantMode=5, full-row HiF4): Quantize groups of 64 elements to HiF4 and store one FP32 scale per group. Only <term>Ascend 960DT products</term> support this mode.

  - Scenario 8 (quantMode=6, static full-row HiF8): Multiply the entire row by `xScale` and convert it to HiF8. No per-group scales are stored.

  - Scenario 9 (quantMode=7, MXFP4_E8M0 full-row): Quantize each row in groups of $Q=32$ elements to $F=\mathrm{E2M1}$. Pack each pair into one byte, with the even-indexed element in the low four bits. For finite inputs, use $M=6$ and $L=6\times 2^{-126}$ in the following formulas.

    $$
    a_g = \max_{0 \le j < Q} |x_{g,j}|, \qquad
    k_g = \left\lceil \log_2\left(\frac{\max(a_g,L)}{M}\right) \right\rceil
    $$

    $$
    s_g = 2^{k_g}, \qquad b_g = k_g + 127, \qquad
    q_{g,j} = \mathrm{RNE}_{F}\left(\frac{x_{g,j}}{s_g}\right)
    $$

    Here $x_{g,j}$ is element $j$ of group $g$, $M$ is the largest finite value of format $F$, and $L$ is the lower bound applied to the group maximum. Each group stores its scale $s_g$ as one E8M0 byte $b_g$. $\mathrm{RNE}_{F}$ rounds to the nearest value in $F$, breaking ties in favor of the even encoding.

  - Scenario 10 (quantMode=8, MXFP8_E8M0 full-row): Use the same formulas as in Scenario 9 with $Q=32$ or $128$. For E4M3FN, $M=448$. For E5M2, $M=57344$. Both formats use $L=10^{-4}$ and store one byte per quantized element.

<!-- list separator -->

- Cache layout:

  - `quantMode=0/1/2`: Only the 4D layout `[blockNum, blockSize, 1, headDim]` is supported.
  - `quantMode=3/4/5/6`: The flat 2D layout `[N, kvCacheCol]` stores one token per row. The paged 4D layout `[blockNum, blockSize, 1, cacheCol]` stores consecutive per-token `[data|scale]` records. The block stride follows the cache view. Block tails and stride gaps remain unchanged. For each token, FP8 and HiF8 use d data bytes, while FP4 and HiF4 use d/2. Each group has a 2-byte BF16 scale for `quantMode=3/4` or a 4-byte FP32 scale for `quantMode=5`. `quantMode=6` has no scale segment.
  - `quantMode=7/8`: Each token occupies `R = V + d/Q` bytes. The last dimension `d` of `x` is the number of elements per token, and `Q` is the group size specified by `quantGroupSize`. The quantized data for each token occupies `V` bytes, excluding scales. For `quantMode=7`, `V = d/2`. For `quantMode=8`, `V = d`. Each group stores one E8M0 scale byte, for a total of `d/Q` scale bytes per token. In the flat 2D layout `[N, R]`, each row stores one token's data followed by its scales. In the paged 4D layout `[B, H, 1, 8R]`, each row stores eight data records followed by eight scale records.

- Example:

  ```python
  cache shape:        [128, 16, 1, 384]   # 4D [blockNum, blockSize, 1, headDim], num_slots=2048, headDim≥kvCacheCol(=323)
  x shape:            [1024, 256]
  slot_mapping shape: [1024]
  quantGroupSize = 64
  quantMode = 1
  roundScale = true
  xScale = 1.0
  cache out shape:    [128, 16, 1, 384]   (in-place update)

  # Scenario 4 (quantMode=1, carried as INT8 on A2/A3)
  cache shape:        [128, 16, 1, 608]   # headDim≥608
  x shape:            [1024, 512]
  slot_mapping shape: [1024]
  quantGroupSize = 64
  quantMode = 1
  cache out shape:    [128, 16, 1, 608]   (in-place update; the first 608B of the referenced row is overwritten)
  ```

  ```python
  # MXFP4_BF16-g16 main scenario (quantMode=4, flattened 2D cache)
  cache shape:        [4096, 320]         # 2D [N, concatCol], concatCol = d/2 + 2*(d/16) = 320 (no padding)
  x shape:            [1024, 512]
  slot_mapping shape: [1024]
  quantGroupSize = 16
  quantMode = 4
  roundScale = true
  xScale = 1.0
  cache out shape:    [4096, 320]         (in-place update)
  ```

  ```python
  # Scenario 9 (quantMode=7, MXFP4_E8M0, flat 2D cache)
  cache shape:        [4096, 272]         # R = 512/2 + 512/32 = 272
  x shape:            [1024, 512]
  slot_mapping shape: [1024]
  quantGroupSize = 32
  quantMode = 7
  roundScale = true
  xScale = 1.0
  cache out shape:    [4096, 272]         (in-place update)

  # Scenario 10 (quantMode=8, MXFP8_E8M0, paged 4D cache)
  cache shape:        [32, 16, 1, 4128]   # R = 512 + 512/128 = 516, 8R = 4128
  x shape:            [1024, 512]
  slot_mapping shape: [1024]
  quantGroupSize = 128
  quantMode = 8
  roundScale = true
  xScale = 1.0
  cache out shape:    [32, 16, 1, 4128]   (in-place update)
  ```

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnKvCompressEpilogGetWorkspaceSize" API to obtain the workspace size required for the computation and the executor that contains the operator computation flow, and then call the "aclnnKvCompressEpilog" API to execute the computation.

```cpp
aclnnStatus aclnnKvCompressEpilogGetWorkspaceSize(
  aclTensor       *cacheRef,
  const aclTensor *x,
  const aclTensor *slotMapping,
  int64_t          quantGroupSize,
  int64_t          quantMode,
  bool             roundScale,
  float            xScale,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnKvCompressEpilog(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnKvCompressEpilogGetWorkspaceSize

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1500px"><colgroup>
  <col style="width: 200px">
  <col style="width: 110px">
  <col style="width: 320px">
  <col style="width: 320px">
  <col style="width: 180px">
  <col style="width: 100px">
  <col style="width: 120px">
  <col style="width: 110px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>cacheRef (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Indicates the KV Cache vector cache of the current layer, updated in place, corresponding to the quantization target in the formula.</td>
      <td><li>Empty tensors are not supported.</li><li>Serves as both input and output.</li><li>quantMode=0/1/2: only the four-dimension shape [blockNum, blockSize, 1, headDim] is supported, where dim2 is fixed to 1.</li><li>quantMode=3/4: supports the two-dimension [N, concatCol] (flattened, no padding) or the four-dimension [blockNum, blockSize, 1, cacheCol] (paged).</li><li>For quantMode=7/8, the cache supports [N, R] or [B, H, 1, 8R]. See Constraints for R.</li></td>
      <td>UINT8, FLOAT8_E4M3FN, FLOAT8_E5M2</td>
      <td>ND</td>
      <td>See Instruction.</td>
      <td>quantMode=0/1/2 supports non-contiguous only along the blockNum dimension; for quantMode=3/4, the two-dimension flattened layout supports non-contiguous row strides, and the four-dimension paged layout supports non-contiguous blocks (blockNum dimension), with gaps retaining their original values. For quantMode=7/8, the cache allows gaps between rows in both 2D and 4D caches. Gap bytes remain unchanged.</td>
    </tr>
    <tr>
      <td>x (const aclTensor*)</td>
      <td>Input</td>
      <td>Activation input to be quantized, corresponding to x in the formula.</td>
      <td><li>Empty tensors are not supported.</li><li>For modes 0/1/2, the last dimension d must meet d % 64 == 0 and 64 < d ≤ 8192.</li><li>For quantMode=3/4/5/6/7/8, see Constraints for the requirements on d.</li><li>On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, d must be 512 when quantMode=1.</li></td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>[bs, d]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>slotMapping (const aclTensor*)</td>
      <td>Input</td>
      <td>Index mapping from token to cache slot. A value of -1 indicates that the token is skipped.</td>
      <td><li>Empty tensors are not supported.</li><li>The dimension must equal the dimension of x minus 1.</li><li>Value range of elements: [-1, num_slots - 1].</li></td>
      <td>INT32, INT64</td>
      <td>ND</td>
      <td>[bs]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>quantGroupSize (int64_t)</td>
      <td>Input</td>
      <td>Quantization group size.</td>
      <td>The default value is 64. When quantMode=2, only 16/32/64 are supported, and (d-64) % quantGroupSize == 0 must be satisfied. quantMode=3 requires 32. quantMode=4 supports 16 or 32. quantMode=5 requires 64. quantMode=6 ignores this attribute. quantMode=7 requires 32. quantMode=8 supports 32 or 128. On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, it must be 64 when quantMode=1.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode (int64_t)</td>
      <td>Input</td>
      <td>Quantization mode.</td>
      <td>Supported enumeration values are 0, 1, 2, 3, 4, 5, 6, 7, and 8, where 0 indicates group quantization (scale stored as bfloat16), 1 indicates group quantization (scale stored as float8_e8m0), 2 indicates hifloat8 static quantization for the rope part + FLOAT4_E2M1 dynamic quantization for the nope part (scale stored as bfloat16), 3 indicates MXFP8_BF16 full-row quantization (cache is float8_e4m3fn/float8_e5m2, group supports only 32), 4 indicates MXFP4_BF16 full-row quantization (cache is uint8, group supports 16/32), 5 indicates HiF4, 6 indicates static HiF8, 7 indicates MXFP4_E8M0 full-row quantization, and 8 indicates MXFP8_E8M0 full-row quantization. The default value is 1.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundScale (bool)</td>
      <td>Input</td>
      <td>Indicates whether the scale of each group is rounded up to a power of 2 in group mode.</td>
      <td>The default value is true. This parameter does not take effect when quantMode=2, nor for quantMode=1 on <term>Atlas A2 products</term> and <term>Atlas A3 products</term>. For quantMode=7/8, only true is supported.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>xScale (float)</td>
      <td>Input</td>
      <td>Scale factor for static hifloat8 quantization of the rope part when quantMode=2. Reserved and unused when quantMode=0/1 (and also does not take effect for quantMode=1 on <term>Atlas A2 products</term> and <term>Atlas A3 products</term>).</td>
      <td>The default value is 1.0.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the size of the workspace to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

  <!-- npu="960" id18 -->
  - <term>Ascend 960DT products</term>:
    - Cache data type: UINT8 for quantMode=0/1/2/4/5/6/7 and FLOAT8_E4M3FN or FLOAT8_E5M2 for quantMode=3/8.
    - quantMode supports 0/1/2/3/4/5/6/7/8.
  <!-- end id18 -->
  <!-- npu="950" id11 -->
  - <term>Ascend 950PR&950DT products</term>:
    - cache data type: UINT8 for quantMode=0/1/2/4/6/7, and FLOAT8_E4M3FN or FLOAT8_E5M2 for quantMode=3/8.
    - quantMode supports 0/1/2/3/4/6/7/8, where quantMode=1 indicates group quantization (scale stored as float8_e8m0).
  <!-- end id11 -->
  <!-- npu="A3,910b" id12 -->
  - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:
    - cache data type supports only UINT8.
    - quantMode supports only 1, indicating nope-segment INT8 symmetric dynamic quantization + rope segment remains bfloat16 (scale stored as bfloat16, requiring d=512); other values report an error.
  <!-- end id12 -->

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs the basic checks below. Success does not mean all shape, data type, and attribute constraints have been checked; subsequent tiling failures may be reported by the second-phase API:

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>cacheRef, x, or slotMapping contains a null pointer; workspaceSize or executor output parameter is a null pointer.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>cacheRef, x, or slotMapping is empty, or cacheRef fails the first-stage layout check. For quantMode=7/8, this check validates the rank and strides of cacheRef. Both 2D and 4D caches allow gaps between rows.</td>
    </tr>
  </tbody></table>

  <!-- npu="A3,910b" id15 -->
  - On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, the following additional scenarios return 161002:
    - quantMode≠1, or quantGroupSize≠64.
    - x is not 2D, or d≠512, or the data type is not BFLOAT16.
    - cacheRef is not 4D, or dim2≠1, or the data type is not UINT8.
    - blockNum≤0, or headDim&lt;608, or blockStride is smaller than blockSize×headDim.
    - the slotMapping data type is not INT32/INT64, or its dimension is not equal to the dimension of x minus 1.
  <!-- end id15 -->

## aclnnKvCompressEpilog

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr><th>Parameter</th><th>Input/Output</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr><td>workspace</td><td>Input</td><td>Workspace memory address requested on the Device.</td></tr>
    <tr><td>workspaceSize</td><td>Input</td><td>Size of the workspace requested on the Device, obtained by calling the first-phase API aclnnKvCompressEpilogGetWorkspaceSize.</td></tr>
    <tr><td>executor</td><td>Input</td><td>op executor, which contains the operator computation flow.</td></tr>
    <tr><td>stream</td><td>Input</td><td>Stream for task execution.</td></tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status value. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  Violating the constraints below may cause execution preparation or tiling checks to fail with the following internal errors. The exact code depends on the failing stage and runtime version; 161002 is not guaranteed. Consult runtime logs rather than interpreting an internal error code alone as a parameter error.

  | Return Value | Error Code | Description |
  | --- | --- | --- |
  | ACLNN_ERR_INNER_NULLPTR | 561103 | Internal nullptr exception; failures of constraints such as d or quantMode may be reported through this error. |
  | ACLNN_ERR_INNER | 561000 | Internal API exception; execution preparation failures such as unsupported data type combinations may be reported through this error. |

## Constraints

- Deterministic computation: aclnnKvCompressEpilog defaults to a deterministic implementation.
- **cache shape constraint**: quantMode=0/1/2 supports only the four-dimension `[blockNum, blockSize, 1, headDim]` (num_slots = blockNum × blockSize); the second-to-last dimension is fixed to 1, and non-contiguous is supported only along the blockNum dimension. quantMode=3/4 supports the two-dimension flattened `[N, concatCol]` (slot is the row index, the last axis must be ≥ concatCol, and no 32B alignment is required) or the four-dimension paged `[blockNum, blockSize, 1, cacheCol]` (each token interleaves a `[data|scale]` bundle, the last axis must be ≥ concatCol, the block tail / stride gaps are not written, and the block stride is derived from the cache view stride, which is blockSize×cacheCol when contiguous; 32B alignment is a recommended value and is no longer mandatory).
- **Non-contiguous blocks (quantMode=3/4)**: for the four-dimension paged cache, gaps are allowed between blocks; the block stride is taken from the cache view stride(0) and must be no smaller than `blockSize × cacheCol`; 32B alignment is a recommended value and is no longer mandatory. Tokens within a block are compactly arranged as `[data|scale]` bundles, and gaps between blocks are not written.
- **headDim constraint**: the last dimension of cache, headDim, must be ≥ the number of bytes written per row. quantMode=3/4: row width = concatCol (no padding), headDim ≥ concatCol. quantMode=0/1/2: headDim ≥ kvCacheCol = alignment(concatCol); concatCol: (d-64)+128+⌈(d-64)/64⌉×scaleBytes for quantMode=0/1 (mode0=2, mode1=1); 64+(d-64)/2+((d-64)/quantGroupSize)×2 for quantMode=2. Alignment: no padding for quantMode=1, and 32B alignment for quantMode=0/2. Example: d=256, quantMode=1 → kvCacheCol=323 → headDim ≥ 323.
<!-- npu="A3,910b" id13 -->
- On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, the kvCacheCol of quantMode=1 is always 608, and headDim ≥ 608.
<!-- end id13 -->
- The dimension of slotMapping must be the dimension of x minus 1, indicating that slotMapping is obtained by flattening all dimensions of x except the last one.
- The last dimension of x (d axis): quantMode=0/1/2 must satisfy d % 64 == 0 and 64 < d ≤ 8192; quantMode=3/4 must satisfy 0 < d ≤ 8192, d % quantGroupSize == 0, and d % 128 == 0 (no rope/nope split).
- When quantMode=2, quantGroupSize supports only 16/32/64, the length of the nope segment (d-64) must be divisible by quantGroupSize, and x must be bfloat16.
<!-- npu="960" id19 -->
- On <term>Ascend 960DT products</term>, quantMode supports 0/1/2/3/4/5/6/7/8. For quantMode=5, quantGroupSize must be 64 and xScale must be 1.0. roundScale has no effect.
<!-- end id19 -->
<!-- npu="950" id8 -->
- On <term>Ascend 950PR&950DT products</term>, quantMode=1 is group (e8m0) quantization, and quantMode supports 0/1/2/3/4/6/7/8.
<!-- end id8 -->
<!-- npu="A3,910b" id9 -->
- On <term>Atlas A2 products</term> and <term>Atlas A3 products</term>, quantMode supports only 1 (INT8 quantization): d must be 512 (448 columns of nope + 64 columns of rope), quantGroupSize must be 64, and headDim must be ≥ 608; roundScale/xScale do not take effect, and other values report an error.
<!-- end id9 -->
- Valid indices in `slotMapping` must be unique and in the range `[0, num_slots - 1]`. Duplicate indices can produce incorrect results. The operator skips tokens with index `-1`. For `quantMode=3/4/5/6/7/8`, it skips all out-of-range indices.
- For quantMode=7/8, Q denotes `quantGroupSize`.
  - Both `x[bs, d]` and `slotMapping[bs]` may be non-contiguous. The input dimensions must satisfy `bs > 0` and `0 < d ≤ 8192`. When `quantGroupSize=32`, `d` must be a multiple of 64. When `quantGroupSize=128`, `d` must be a multiple of 128.
  - `roundScale` only supports `true`. `xScale` only supports `1.0`.
  - Each token occupies `R = V + d/Q` bytes. V is d/2 for quantMode=7 and d for quantMode=8.
  - A 2D cache `[N, R]` must have strides `(s, 1)` with `s ≥ R` when `N > 1`. Gap bytes remain unchanged. A 4D cache `[B, H, 1, 8R]` must have strides `(H*k, k, 8R, 1)` with `k ≥ 8R`. Each row stores eight data records followed by eight scale records.

## Example

The following sample code is for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_kv_compress_epilog.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    // Boilerplate: resource initialization
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host data to the device memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    // Calculate the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    // Call the aclCreateTensor API to create an aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main() {
    // 1.(boilerplate)Initialize device/stream, refer to the acl API manual.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2.Construct the inputs and outputs. Custom construction is required based on the API.
    std::vector<int64_t> cacheShape = {128, 16, 1, 384};  // 4D KV Cache [blockNum,blockSize,1,headDim], num_slots=2048
    std::vector<int64_t> xShape = {1024, 256};      // Activation to be quantized
    std::vector<int64_t> slotShape = {1024};        // slot index mapping
    void* cacheDeviceAddr = nullptr;
    void* xDeviceAddr = nullptr;
    void* slotDeviceAddr = nullptr;
    aclTensor* cache = nullptr;
    aclTensor* x = nullptr;
    aclTensor* slotMapping = nullptr;
    std::vector<uint8_t> cacheHostData(GetShapeSize(cacheShape), 0);
    std::vector<uint16_t> xHostData(GetShapeSize(xShape), 0);  // bfloat16 carried as uint16
    std::vector<int32_t> slotHostData(GetShapeSize(slotShape), 0);
    // Create the cache aclTensor (in-place input/output).
    ret = CreateAclTensor(cacheHostData, cacheShape, &cacheDeviceAddr, aclDataType::ACL_UINT8, &cache);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the x aclTensor.
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the slotMapping aclTensor.
    ret = CreateAclTensor(slotHostData, slotShape, &slotDeviceAddr, aclDataType::ACL_INT32, &slotMapping);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Attributes
    int64_t quantGroupSize = 64;
    int64_t quantMode = 1;   // group quantization, scale is stored as float8_e8m0
    bool roundScale = true;
    float xScale = 1.0f;

    // 3. Call the CANN operator library API.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // Call the first-phase API of aclnnKvCompressEpilog.
    ret = aclnnKvCompressEpilogGetWorkspaceSize(cache, x, slotMapping, quantGroupSize, quantMode, roundScale, xScale,
                                                &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnKvCompressEpilogGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    // Allocate device memory based on the workspaceSize calculated by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // Call the second-phase API of aclnnKvCompressEpilog.
    ret = aclnnKvCompressEpilog(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnKvCompressEpilog failed. ERROR: %d\n", ret); return ret);
    // 4. (Boilerplate) Synchronously wait for the task execution to complete.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. cache is updated in place, and the result has been written back to cacheDeviceAddr. Copy it back to the host as needed for viewing.

    // 6. Release aclTensor. Modify it based on the definition of the specific API.
    aclDestroyTensor(cache);
    aclDestroyTensor(x);
    aclDestroyTensor(slotMapping);

    // 7. Release device resources.
    aclrtFree(cacheDeviceAddr);
    aclrtFree(xDeviceAddr);
    aclrtFree(slotDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
