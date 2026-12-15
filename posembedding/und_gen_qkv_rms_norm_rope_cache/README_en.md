# UndGenQkvRmsNormRopeCache

English | [简体中文](./README.md)

## Product Support

| Product                                                      | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                     |    √     |
| <term>Ascend 950PR&950DT products</term>                     |    √     |
| <term>Atlas A3 products</term>                               |    ×     |
| <term>Atlas A2 products</term>                               |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>            |    ×     |
| <term>Atlas inference products</term>                        |    ×     |
| <term>Atlas training products</term>                         |    ×     |

## Description

- Operator function: A fused Q/K/V backbone operator for the prefill/decode stages of multimodal large model inference. It assembles the output sequence by indirectly addressing the undecoded segment (und_qkv) and the generated segment (gen_qkv) according to `cat_indices`, and performs the following for each token:

  1. **Split**: Splits each token into Q[Hq, D] / K[Hk, D] / V[Hv, D] along the N dimension;
  2. **RMSNorm**: Normalizes Q/K using the und/gen weight sets respectively (selected by `src_t < und_len`);
  3. **MRoPE**: Obtains the three-axis (time/height/width) cos_sin values according to `positions[3, T]`, merges them into one set based on `mrope_section`, and then applies standard RoPE to Q/K; V does not participate in norm/rope;
  4. **Output**: The float32 computation results of Q/K are converted to BF16; Q is provided as an independent output, and K is written into the paged KV Cache according to `slot_mapping`; V keeps the input BF16 data and is written into the KV Cache directly.

- Computation formulas (for the $t$-th token of the output sequence, $src_t$ is its source position in the input, and $w$ selects the und- or gen-segment weight according to $src_t < und\_len$):

  (1) RMSNorm (computed for Q and K respectively, $n = D$):

  $$
  \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n}\sum_{i=1}^{n} x_i^2 + \epsilon}, \qquad \operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} \cdot w_i
  $$

  (2) MRoPE (let $\hat{x}$ denote the RMSNorm-normalized vector, i.e., the output of formula (1); the $D$-dim vector is split into a low half $lo$ and a high half $hi$; for a low index $l$ ($0 \le l < D/2$), the position $p_l = p[\alpha(l), t]$ is taken from `positions` by the axis mapping $\alpha(l)$, and $\cos_l = C[p_l, l]$, $\sin_l = C[p_l, l + D/2]$ are looked up from `cos_sin_cache`; when `mrope_section` is empty, all positions map to the time axis and it degrades to standard RoPE):

  $$
  \tilde{x}_{lo,l} = \hat{x}_{lo,l} \cdot \cos_l - \hat{x}_{hi,l} \cdot \sin_l, \qquad
  \tilde{x}_{hi,l} = \hat{x}_{hi,l} \cdot \cos_l + \hat{x}_{lo,l} \cdot \sin_l
  $$

  (3) Output: $q_{out}[t] = \tilde{q}_t$ (BF16), $k\_cache[slot\_mapping[t]] = \tilde{k}_t$, $v\_cache[slot\_mapping[t]] = v_t$.


- The inputs and outputs support the following data scenario:

    ```text
    und_qkv:       [und_len, N, D]           N = Hq + Hk + Hv
    gen_qkv:       [gen_len, N, D]           Currently required, gen_len > 0
    und_weights_q: [D]   und_weights_k: [D]
    gen_weights_q: [D]   gen_weights_k: [D]  Optional, provided together with gen_qkv
    cos_sin_cache: [max_pos, D]              First half cos, second half sin
    slot_mapping:  [T]                       slot = block_idx * Bs + row_idx
    positions:     [3, T]
    cat_indices:   [T]                       Currently required (the identity mapping path without it is not supported yet)
    k_cache:       [Bn, Bs, Hk, D]           Pre-allocated by the caller, written in place
    v_cache:       [Bn, Bs, Hv, D]           Pre-allocated by the caller, written in place
    q:             [T, Hq, D]                T = und_len + gen_len
    ```

- **The KV Cache layout is fixed to contiguous BBND** (the K Cache is `[Bn, Bs, Hk, D]`, and the V Cache is `[Bn, Bs, Hv, D]`). Non-contiguous/BNBD physical layouts are not supported.
- Index tensors (`slot_mapping` / `positions` / `cat_indices`) all use int64.
- When `mrope_section` is an empty list, it degrades to `[D/2, 0, 0]`, which is equivalent to standard RoPE.

## Parameter Description

<table style="table-layout: fixed; width: 1920px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 680px">
  <col style="width: 440px">
  <col style="width: 200px">
</colgroup>
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>und_qkv</td>
      <td>Input</td>
      <td>QKV of the undecoded segment, [und_len, N, D]</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>und_weights_q</td>
      <td>Input</td>
      <td>RMSNorm weight of Q in the und segment, [D]</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>und_weights_k</td>
      <td>Input</td>
      <td>RMSNorm weight of K in the und segment, [D]</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>cos_sin_cache</td>
      <td>Input</td>
      <td>cos/sin cache, [max_pos, D]</td>
      <td>FLOAT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>k_cache</td>
      <td>Input/Output</td>
      <td>K Cache, [Bn, Bs, Hk, D], written in place</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>v_cache</td>
      <td>Input/Output</td>
      <td>V Cache, [Bn, Bs, Hv, D], written in place</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>slot_mapping</td>
      <td>Input</td>
      <td>Cache row offset of each token, [T]</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>positions</td>
      <td>Input</td>
      <td>MRoPE three-axis positions, [3, T]</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gen_qkv</td>
      <td>Optional input (currently required)</td>
      <td>QKV of the generated segment, [gen_len, N, D], gen_len > 0</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gen_weights_q</td>
      <td>Optional input (currently required)</td>
      <td>RMSNorm weight of Q in the gen segment, [D]</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>gen_weights_k</td>
      <td>Optional input (currently required)</td>
      <td>RMSNorm weight of K in the gen segment, [D]</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>cat_indices</td>
      <td>Optional input (currently required)</td>
      <td>out_t → src_t mapping, [T]</td>
      <td>INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>q</td>
      <td>Output</td>
      <td>Processed Q, [T, Hq, D]</td>
      <td>BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>num_heads_q</td>
      <td>Attribute</td>
      <td>Number of Q heads Hq</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>num_heads_k</td>
      <td>Attribute</td>
      <td>Number of K heads Hk</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>num_heads_v</td>
      <td>Attribute</td>
      <td>Number of V heads Hv</td>
      <td>INT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>norm_eps</td>
      <td>Attribute</td>
      <td>RMSNorm epsilon, default 1e-6</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>mrope_section</td>
      <td>Attribute</td>
      <td>MRoPE three-axis sections, default []</td>
      <td>LIST_INT</td>
      <td>-</td>
    </tr>
  </tbody>
</table>

## Constraints

- Only <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term> are supported (DAV_3510/DAV_9201, arch35).
- Q and K are processed in float32; V is copied directly in BF16, and the KV Cache is stored in BF16. FP8/INT8 quantization is not supported.
- headDim is fixed to 128.
- (Hq, Hk, Hv) supports the two combinations (8, 1, 1) and (16, 2, 2).
- The cache block_size has no limit: Bs does not participate in any addressing or splitting (the cache is forced to be contiguous BBND, and a slot is directly used as a flattened row number). The only constraint is the capacity. Bs ∈ {16, 64, 100, 128, 256, 512}, including non-powers of 2, has been verified on the device on Ascend 950.
- T = und_len + gen_len has no upper limit, and it only needs to be positive. The actual upper limit is the KV Cache capacity (`Bn * Bs >= T` is required). On-device verification on Ascend 950 has been performed up to T = 64K.
- The values in `slot_mapping` must be unique and within [0, Bn*Bs). Duplicate slots lead to non-deterministic results in multi-core scenarios.
- The values in `positions` must be within [0, max_pos), and the values in `cat_indices` must be within [0, T). These three types of values are runtime data. The host side cannot see the tensor content and cannot validate them, so the caller must guarantee them.
- The first-stage ACLNN API checks pointers, optional input combinations, cache contiguity, and output format, dtype and shape, including input rank. Tiling validates the remaining execution constraints. In particular, non-positive `num_heads_q`/`num_heads_k`/`num_heads_v` (0 or negative) are inference-prerequisite errors and are rejected in the InferShape phase with a host-side log (in graph mode this happens during graph construction; in the aclnn single-operator path it happens inside the first-phase API `aclnnUndGenQkvRmsNormRopeCacheGetWorkspaceSize`).
- **The current implementation requires all four optional inputs `gen_qkv`, `gen_weights_q`, `gen_weights_k`, and `cat_indices` to be provided, and `gen_len > 0`**. The degraded path with missing inputs (pure prefill, single-sequence identity mapping) is not supported yet, and tiling directly blocks it. The OPTIONAL declarations in IR/OpDef are retained. When the restriction is lifted later, you only need to delete the corresponding checks in `CheckSupportRange`.
- `k_cache`/`v_cache` must be memory-contiguous.

## Calling Instructions

| Calling Method | Sample Code    | Description |
| :------------- | :------------- | :---------- |
| PyTorch API | [test_torch_und_gen_qkv_rms_norm_rope_cache.py](./examples/test_torch_und_gen_qkv_rms_norm_rope_cache.py) | Calls the UndGenQkvRmsNormRopeCache operator through the [und_gen_qkv_rms_norm_rope_cache](docs/torchapi_und_gen_qkv_rms_norm_rope_cache_en.md) API. |
| aclnn API | [test_aclnn_und_gen_qkv_rms_norm_rope_cache.cpp](./examples/test_aclnn_und_gen_qkv_rms_norm_rope_cache.cpp) | Calls the UndGenQkvRmsNormRopeCache operator through the [aclnnUndGenQkvRmsNormRopeCache](docs/aclnnUndGenQkvRmsNormRopeCache_en.md) API. Two-phase invocation; the sample includes slot_mapping precomputation. |
| GE graph mode | [test_geir_und_gen_qkv_rms_norm_rope_cache.cpp](./examples/test_geir_und_gen_qkv_rms_norm_rope_cache.cpp) | Calls the UndGenQkvRmsNormRopeCache operator by building a graph through the [operator IR](./op_graph/und_gen_qkv_rms_norm_rope_cache_proto.h). |
