# QuantFlashAttn

## Product Support

| Product | Support |
|:-----|:--------:|
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

For the quantization modes supported by each product, see [Function Description](#function-description). For parameters and constraints, see the [API document](./docs/torchapi_quant_flash_attn_en.md).

## Function Description

- Operator function: Implements quantized self-attention computation based on the FlashAttention algorithm. The operator does not work standalone and must be used with `quant_flash_attn_metadata`. The metadata performs core scheduling and encodes the task range of each core. The main operator executes computation according to the metadata. The input parameters of the two operators must be consistent; otherwise, the behavior is undefined.

- Quantization modes by product:
  - <term>Ascend 960DT products</term>: [MXFP8](#mxfp8-specification-differences) (`quant_mode=1`) and HiF4 (`quant_mode=10`). In HiF4 mode, Q, K, and V use HiF4 quantization, and P uses FP8_E4M3 quantization.
  - <term>Ascend 950PR&950DT products</term>: HIF8, MXFP8, and FP8. In FP8 mode, Q and K use per-token-head quantization, and V uses per-head quantization.
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: INT8.

- Computation formula:

  In the dequantization stage, the quantized inputs are converted to the high-precision floating-point domain:

  $$
  Q_{fp} = Q_{quant} \times q\_descale,\quad K_{fp} = K_{quant} \times k\_descale,\quad V_{fp} = V_{quant} \times v\_descale
  $$

  In the attention computation stage:

  $$
  Attention(Q_{fp},K_{fp},V_{fp}) = Softmax(softmax\_scale \cdot Q_{fp} K_{fp}^{T} + mask) V_{fp}
  $$

  When $softmax\_scale$ is omitted, it is set to $1/\sqrt{d}$. $Q \in (Q_S, Q_N, D)$, $K, V \in (KV_S, KV_N, D)$, and $D$ is the head dim. The FlashAttention algorithm computes the $Q_S \times KV_S$ attention matrix in blocks (tiles). This avoids materializing the full attention matrix and reduces the memory complexity from $O(Q_S \cdot KV_S)$ to $O(tile_M \cdot tile_N)$. Here $tile_M$ and $tile_N$ are the block sizes along the Q and KV directions, respectively (see [§3 Basic Blocks](#3-basic-blocks)).

  Probability quantization stage: the softmax result P is not written to memory but is quantized and directly used in the second matrix multiplication. The way scales are applied depends on the quantization mode:

  - **MXFP8**: The block-wise e8m0 scales of P and V are passed as operands of the matrix multiplication (`MatmulFullMX`) and applied by the hardware during multiply-accumulate. No post-processing restore with `p_scale` and `v_descale` is needed.
  - **HIF8, FP8, and INT8**: The scales do not take effect as matrix multiplication operands (HIF8 reuses the MX API but passes placeholder scales). The accumulation is performed in the low-precision or integer domain, and the result is restored on the vector side with `p_scale` and `v_descale` after being fetched.

  `p_scale` also participates in log-domain computation (the initial softmax offset is `-ln(p_scale)`), so its value must be a finite positive number.

Symbol description:

| Symbol | Description |
|:-----|:-----|
| B | batch size |
| Q_S, Q_N, Q_T | Sequence length and number of heads of Q, and the total number of tokens after variable-length concatenation (TND) |
| KV_S, KV_N, KV_T | Sequence length and number of heads of KV, and the total number of tokens after variable-length concatenation (TND) |
| D, DV | Head dimensions of Q/K and V, respectively. For supported combinations in MXFP8 mode, see [MXFP8 Specification Differences](#mxfp8-specification-differences). |
| g | Q_N / KV_N, that is, the number of Q heads shared by each KV head |
| Q direction, KV direction | Row and column directions of the attention matrix, which correspond to the splitting directions of tile_M and tile_N |

Some figures and code fields still use S1 and S2, which refer to Q_S and KV_S, respectively (for example, the `Config` template parameter `S1Aligned128`).

- Quantization modes:

| quant_mode | Enumeration | Q/K/V quantization granularity and scales | P quantization | Template | Architecture |
|:-----------|:-----|:---------------------|:-------|:-----|:-----|
| 0 | `A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32` | HIF8, per-tensor; FLOAT32 scales, and q/k/v_descale are all 1D | per-tensor, FP32 softmax intermediate | `op_kernel/arch35/quant_flash_attn_kernel_hif8.h` | arch35 |
| 1 | `A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32` | MXFP8, block-wise e8m0; FLOAT8_E8M0 scales, one group per 64 elements (4D to 6D) | per-tensor FP8_E4M3 | `op_kernel/arch35/quant_flash_attn_kernel_mxfp8.h`<br>`op_kernel/arch92/quant_flash_attn_kernel_mxfp8_arch92.h`<br>`op_kernel/arch92/quant_flash_attn_kernel_mxfp8_nd_arch92.h` | arch35, arch92 |
| 6 | `A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32` | Q/K are FP8_E4M3 per-token-head and V is FP8_E4M3 per-head; FLOAT32 scales, q/k_descale are 2D/3D and v_descale is 1D | per-tensor FP8_E4M3 | `op_kernel/arch35/quant_flash_attn_kernel_fp8.h` | arch35 |
| 10 | `A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16` | HiF4; HIFLOAT4_SCALE scales, one group per 64 elements (4D/5D) | per-tensor FP8_E4M3, FP16 softmax intermediate | `op_kernel/arch92/quant_flash_attn_kernel_hifp4.h` | arch92 |
| 12 | `A8C8_QK_INT8_PER_TOKEN_HEAD_V_INT8_PER_HEAD_P_INT8_PER_TENSOR` | Q/K are INT8 per-token-head and V is INT8 per-head; FLOAT scales, q/k_scale has one dimension fewer than the input and v_scale is (KV_N,) | per-tensor INT8 | `op_kernel/arch22/quant_flash_attn_kernel_int8.h` | arch22 |

  This document focuses on arch35 (Ascend 950). For implementation differences on arch92 (Ascend 960DT) and arch22, see [§2.4](#24-kernel-side).

- Supported scope:

| Capability | Value | Description |
|:-----|:-----|:-----|
| `layout_q` / `layout_out` | BSND, BNSD, TND, and NTD | Arrangement of the input and output; `layout_out` must match `layout_q` |
| `layout_kv` | BSND, BNSD, TND, PA_BBND, PA_BNBD, and PA_NZ | The first three are contiguous KV and the last three are paged KV; the supported scope varies by mode, see [§1.2](#12-pagedattention-scenarios-and-layout_kv-values) |
| `mask_mode` | 0 (NO_MASK), 3 (CAUSAL), 4 (SLIDING_WINDOW) | See [MXFP8 Specification Differences](#mxfp8-specification-differences) for mode availability and section 1.5 for mask and window parameters. |
| `sinks` | Optional (depends on the product and quantization mode) | When provided, `sinks` contributes to the maximum and sum used to compute the softmax denominator. For product-specific support in MXFP8 mode, see [MXFP8 Specification Differences](#mxfp8-specification-differences). |
| `return_softmax_lse` | Optional | Outputs the log-sum-exp of each row |
| `v_tail` parameter group | Optional | High-precision V tail blocks for V segment accuracy compensation |
| Dropout parameter group | Optional | `dropout_p`, `seed`, and `offset`. Dropout can be enabled only in the HIF8 forward path with non-paged KV on Ascend 950PR&950DT products. |
| Quantized data types | HIF8, MXFP8, FP8_E4M3, HiF4, and INT8 | Determined by `quant_mode` |

- Prerequisite: Before you call this operator, you must call `quant_flash_attn_metadata` to generate metadata and pass it in. The metadata records the task partitioning result of AICore/AIVCore. In variable-length scenarios with the TND layout or with `seqused_q`/`seqused_kv` passed in, the metadata also carries per-batch scheduling information.

### MXFP8 Specification Differences

- <term>Ascend 960DT products</term>: MXFP8 (`quant_mode=1`) uses arch92. The Q/K and V head dimensions must match (`D=DV`) and be 64, 72, 128, or 256. Attention Sink is unsupported. Set `sinks` to `None`. Only `mask_mode=0` and `mask_mode=3` are supported. Sliding windows are unsupported.
- <term>Ascend 950PR&950DT products</term>: MXFP8 (`quant_mode=1`) uses arch35. The Q/K and V head dimensions can be equal (`D=DV`) at 64, 72, 128, 256, or 512. The asymmetric combination `D=192` and `DV=128` is also supported. `sinks` is optional. Both prefill and decode support `mask_mode` values `0`, `3`, and `4` (sliding window).

## Quick Start

### 1. Compiling and Installing the Custom Package

`quant_flash_attn` and `quant_flash_attn_metadata` must be compiled together because the tiling key of the main operator depends on the metadata encoding:

```bash
# Prerequisites: load the CANN environment
source ${CANN_DIR}/cann/set_env.sh

# Clean up historical build artifacts to avoid affecting incremental compilation
rm -rf ./build ./build_out
rm -rf ${CANN_DIR}/vendors

# Compile (this generates both the metadata operator and the main operator)
bash build.sh --pkg --soc=ascend950 --ops=quant_flash_attn,quant_flash_attn_metadata

# Install
cd build_out
./cann-ops-transformer-*.run --install-path=${CANN_DIR}
```

### 2. Building and Installing the Torch Extension Package

This step is mandatory before you use the torch API. Build the torch extension WHL in the repository root and install it:

```bash
# Prerequisites: load the CANN environment
source ${CANN_DIR}/cann/set_env.sh

# Clean up the torch extension cache (~ is the home directory of the current user and must match the user who installs and runs torch)
rm -rf ~/.cache/torch_extensions/*

# Build the torch extension WHL (package name cann_ops_transformer; the WHL is output to build_out/)
bash build.sh --torch_extension --soc=ascend950

# Install
python3 -m pip install build_out/*.whl --force-reinstall --no-deps
```

**Verify the installation**:

```bash
python3 -c "from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata; print('ok')"
```

### 3. API Invocation

- **torch API** (function prototypes, parameter descriptions, and constraints of `quant_flash_attn_metadata` and `quant_flash_attn`): [torchapi_quant_flash_attn_en.md](./docs/torchapi_quant_flash_attn_en.md)

The invocation consists of two steps: first use `quant_flash_attn_metadata` to generate the load-balancing metadata, and then call the `quant_flash_attn` main operator. For a complete example with code, see [Examples](./docs/torchapi_quant_flash_attn_en.md) in the API document.

The import path matches the installation package name:

```python
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata
```

### 4. Running Operator Accuracy Tests on the NPU

Prerequisites: Load the environments of CANN and the installed custom package:

```bash
source ${CANN_DIR}/cann/set_env.sh
source ${CANN_DIR}/vendors/custom_transformer/bin/set_env.bash
```

Run the pytests in the repository for each quantization mode:

```bash
cd attention/quant_flash_attn/tests/pytest/qfa_mxfp8_test
python3 -m pytest test_quant_flash_attn_func_rdv.py -v

# Other quantization modes
cd ../qfa_hif8_test  && python3 -m pytest test_quant_flash_attn_func_rdv.py -v
cd ../qfa_fp8_test   && python3 -m pytest test_quant_flash_attn_fp8_func_rdv.py -v
cd ../qfa_int8_test  && python3 -m pytest test_quant_flash_attn_int8_func_rdv.py -v
```

For the organization and parameter matrix of each test suite, see `README.md` in the corresponding directory. The expected results are generated by the CPU golden implementation, and the comparison criteria are in `tests/assets/impl/`.

### 5. Performance Testing

The performance test suites are the `*_perf_rdv.py` files in each `qfa_*_test` directory. Select the case range with environment variables and collect data with msprof:

```bash
cd attention/quant_flash_attn/tests/pytest/qfa_mxfp8_test

# msprof collection (for decode scenarios, take the first cold-start run; for prefill scenarios, average the last 4 of 5 runs)
msprof --output=./prof_out python3 -m pytest test_quant_flash_attn_perf_rdv.py
```

Parse the collection results from `Task Duration(us)` in `op_summary_*.csv`, and exclude the AICPU-side `quant_flash_attn_metadata` operator from the statistics.

### 6. Running Tiling Unit Tests

UT cases are not compiled by default and must be enabled explicitly with `-u`. The op_host UT covers tiling and infershape cases:

```bash
# Compile and run the op_host UT
bash build.sh -u --ophost --soc=ascend950

# Compile only without running
bash build.sh -u --noexec --ophost --soc=ascend950
```

On success, gtest prints `[  PASSED  ] n tests.`

Test case definitions:

| Test case file | Coverage |
|:---------|:---------|
| `tests/ut/op_host/arch35/test_quant_flash_attn_tiling.csv` | Tiling case set for Ascend 950 |
| `tests/ut/op_host/arch35/test_quant_flash_attn_vtail_tiling.cpp` | VTail tiling cases for Ascend 950 |
| `tests/ut/op_host/arch92/test_quant_flash_attn_tiling.csv` | Tiling case set for Ascend 960DT |
| `tests/ut/op_host/arch92/test_quant_flash_attn_hifp4_decode_tiling.cpp` | HiF4 decode tiling cases for Ascend 960DT |
| `tests/ut/op_host/arch92/test_quant_flash_attn_vtail_tiling.cpp` | VTail tiling cases for Ascend 960DT |
| `tests/ut/op_host/arch22/test_quant_flash_attn_tiling.csv` | INT8 tiling case set for Atlas A2/A3 |
| `tests/ut/op_host/arch22/test_quant_flash_attn_int8_schedule_tiling.cpp` | INT8 scheduling tiling cases |
| `tests/ut/op_host/test_quant_flash_attn_shape_infershape.cpp` | inferShape cases |
| `tests/ut/op_host/test_quant_flash_attn_dtype_infershape.cpp` | inferDtype cases |

## Developer Guide

### 1. Basic Concepts

#### 1.1 Quantization Modes and Dequantization Granularity

- Quantized attention involves three sets of dequantization scales: the Q/K scales determine the numeric range of `Q·K^T`; the V scale determines the numeric range of the output accumulation; the P scale determines the quantization precision of the softmax result.
- **per-tensor**: The entire tensor shares one scale, and the shape is (1,).
- **per-token-head**: Each (token, head) pair has one scale with a shape such as (Q_T, Q_N), which adapts to the per-row dynamic range of Q/K.
- **per-head**: Each KV head has one scale provided per head and shared by all batches.
- **MXFP8 block-wise e8m0**: Every 64 elements form one group (`⌈D/64⌉` groups) with two e8m0 exponents per group, for example the shape `(Q_T, Q_N, ⌈D/64⌉, 2)`; the scale itself is stored as an exponent. The kernel performs broadcast dequantization per block.
- Scale granularity and type per mode: HIF8 (0) uses per-tensor FLOAT32 for Q/K/V; MXFP8 (1) uses block-wise e8m0 (FLOAT8_E8M0, one group per 64 elements); FP8 (6) uses per-token-head for Q/K and per-head for V with FLOAT32 scales; INT8 (12) uses per-token-head for Q/K and per-head for V with FLOAT scales.
- `p_scale` is the per-tensor scale for P quantization. Its shape is (1,), its data type is FLOAT32, and its value must be a finite positive number; the value participates in log-domain computation (`ln(p_scale)` serves as the initial softmax offset). A non-positive value causes NaN outputs.

#### 1.2 PagedAttention Scenarios and layout_kv Values

- **PagedAttention**: KV cache is stored in pages by block and the physical blocks are indexed by `block_table`. This approach avoids pre-allocating contiguous memory and supports dynamic growth and reuse, and it is typically used in long-sequence decode scenarios.
- Enabling method: Set `layout_kv` to a PA layout and pass `block_table` (INT32, shape (B, max_blocks_per_seq)).
- `layout_kv` values and the corresponding KV shapes:

| layout_kv | KV shape | Description |
|:----------|:---------|:-----|
| BSND / BNSD / TND | (B, S, N, D) / (B, N, S, D) / (T, N, D) | Contiguous KV, non-paged |
| PA_BBND | (num_blocks, block_size, KV_N, D) | The block layout is (block_size, KV_N, D), which is the same order as BSND |
| PA_BNBD | (num_blocks, KV_N, block_size, D) | The block layout is (KV_N, block_size, D), which is the same order as BNSD |
| PA_NZ | (num_blocks, KV_N, D/32, block_size, 32) | The block layout is NZ format with the D axis split into 32-element fractals; this layout is not supported when D=72 |

- PA constraints: In PA scenarios, `seqused_kv` is required, and `block_table` must not be passed in non-PA scenarios. When `layout_kv` is a PA layout, `layout_q` and `layout_out` are not affected.

- The paged layouts supported by each quantization mode differ:

| Quantization mode | Supported `layout_kv` |
|:---------|:-----------------|
| MXFP8 (1) | BSND, BNSD, TND, PA_BBND, PA_BNBD, and PA_NZ (PA_NZ is not supported when D=72, and BSND and BNSD are not supported when D=512) |
| HIF8 (0) | BSND, BNSD, and TND (non-paged) |
| FP8 (6) | PA_BNBD |
| INT8 (12) | BSND, BNSD, and TND (dense prefill), and PA_BBND, PA_BNBD, and PA_NZ (paged, layout_q must be TND) |

- The availability of paged layouts is determined by the template registration of the tiling key (HIF8 registers only `NO_PA` and FP8 registers only `PA_BNBD`). The host side performs only general validity checks and does not reject layouts based on the quantization mode.

#### 1.3 Variable-Length Sequences (TND)

- **TND layout**: The tokens of all sequences in the batch are concatenated into one long sequence (total length Q_T / KV_T) with the shapes (Q_T, Q_N, D) and (KV_T, KV_N, D). This layout eliminates padding waste.
- Enabling method: Set `layout_q` to TND and pass `cu_seqlens_q` (and `cu_seqlens_kv` when KV is contiguous) to describe the boundaries of each sequence.
- In TND scenarios, the `max_seqlen` attribute does not participate in the actual partitioning (cu_seqlens takes precedence), and `layout_out` must be TND.

#### 1.4 cu_seqlens and seqused

- **cu_seqlens_q / cu_seqlens_kv**: 1D INT32 tensors of shape (B+1,) that indicate the cumulative start and end positions of each sequence, used to restore sequence boundaries in TND scenarios.
- The caller must ensure that the first element is 0 and that the values are monotonically non-decreasing. The AICPU side validates this condition when generating metadata and exits with an error if the condition is not met.
- **seqused_q / seqused_kv**: 1D INT32 tensors of shape (B,) that indicate the effective length of each batch, used to truncate redundant padding. In PA scenarios, `seqused_kv` is required.
- When both are present, cu_seqlens locates the sequence boundaries and seqused performs length truncation.

#### 1.5 Mask (mask_mode and attn_mask)

For MXFP8 (`quant_mode=1`), use the same `mask_mode`, `win_left` and `win_right` in `quant_flash_attn_metadata` and `quant_flash_attn`. Only `quant_flash_attn` takes `attn_mask`. The table lists all modes across products. For the modes available on your product, see [MXFP8 Specification Differences](#mxfp8-specification-differences).

| Mode | `attn_mask` | `win_left` and `win_right` |
|:-----|:------------|:---------------------------|
| 0 (NO_MASK) | Omit | Both must be `-1` |
| 3 (CAUSAL) | Required | Both must be `-1` |
| 4 (SLIDING_WINDOW) | Required | Each accepts `-1` (unbounded) or a distance in `[0, INT32_MAX]` |

Modes 3 and 4 use the same `(2048, 2048)` INT8 template with ones strictly above the diagonal and zeros elsewhere. For mode 4, query row `i` is centered at key index `i + Lkv - Lq` using the effective lengths of that batch. The window includes both endpoints. See the [Torch API](docs/torchapi_quant_flash_attn_en.md) for an example and the rules for other quantization modes.

#### 1.6 LSE (softmax_lse)

- **LSE (Log-Sum-Exp)**: When `return_softmax_lse=True`, the log denominator of each softmax row is output.
- Output shape: BSND/BNSD → (B, Q_N, Q_S); TND → (Q_N, Q_T); the dtype is FLOAT32.
- In FlashDecode scenarios, the LSE is produced directly by the cross-split reduction in the FD stage.

#### 1.7 Sink

- **Sink**: An additional term `e^{sink - m}` is added to the softmax denominator (the sink also participates in the max computation of m) to improve numerical stability for some models.
- `sinks` is a FLOAT32 input of shape (Q_N,), with one sink per Q head. When a sink is passed, rows without valid KV output attn_out = 0 and softmax_lse = `sink[head]`.
- The template parameter `HasSink` determines whether the sink branch is instantiated, and no extra overhead is incurred when it is not passed.
- Only the MXFP8, FP8, and HIF8 modes on the DAV_3510 platform support sink; the INT8 template does not register the `HasSink` branch.

#### 1.8 FlashDecode

- **FlashDecode**: An optimization for decode scenarios where S1 is small (for example, 1) and S2 is long. It splits the KV direction (split-K) across multiple AIV cores for parallel computation and then performs a cross-core reduction.
- It has two stages. In the FA stage, each split independently computes its local softmax max/sum and partial output, which is written to the workspace. In the FD stage, the global max/sum is reduced across splits, the scale is recomputed, and the weighted sum produces the final output.
- Whether it is enabled is determined by the scheduling result of the metadata (the template parameter `IsFd`), and you do not need to configure it.

#### 1.9 High-Precision V Tail Block (VTail)

- In some scenarios, the effect of the V quantization error on the output is concentrated in the tail of the sequence. The VTail mechanism allows you to provide a separate BF16 high-precision V block for the tail segment. This block is concatenated with the quantized V for the PV matrix multiplication, which improves the tail output quality without increasing the overall V precision.
- VTail consists of three parameters: `v_tail` (the BF16 high-precision V tail block); `block_table_tail` (an independent block table for tail blocks that indexes the first dimension of v_tail); and `seqused_v_tail` (the effective tail block length of each batch). Pass all three parameters or set all of them to None.
- The template parameter `HasVTail` determines whether the VTail branch is instantiated.
- VTail is supported only in PagedAttention scenarios with `quant_mode=1` (MXFP8), where `layout_kv` can be `PA_BBND`, `PA_BNBD`, or `PA_NZ`, and it is available for both decode and prefill.

#### Dropout

- Dropout applies only to the forward pass and is disabled by default (`dropout_p=0.0`). When Dropout is enabled, the operator generates a mask from `seed` and `offset`, sets selected softmax probabilities to zero, and scales the retained probabilities. The softmax denominator and `softmax_lse` are still computed from the probabilities without Dropout. Only the probabilities used in the multiplication by V are affected by Dropout. For the formulas and mask generation rules, see the [API document](./docs/torchapi_quant_flash_attn_en.md).
- Dropout can be enabled only in the HIF8 (`quant_mode=0`) non-paged KV forward path on Ascend 950PR&950DT products. `dropout_p` must be finite and satisfy `0.0 <= dropout_p < 1.0`. Dropout cannot be enabled with paged KV.
- `seed` and `offset` are optional `uint64` tensors of shape `(1,)`. They may be passed only when `dropout_p > 0.0`.
- Dropout is currently not supported on Ascend 960DT products. Keep `dropout_p` at its default value of 0.0 and do not pass `seed` or `offset` (`None`).

### 2. Code Layering

#### 2.1 Torch API Layer

- Entry file: `torch_extension/quant_flash_attn.py`, which defines the torch operator prototypes, Meta implementations, and PrivateUse1 backend implementations of `quant_flash_attn` and `quant_flash_attn_metadata`.
- Responsibilities: parameter enumeration conversion (`QuantMode`/`MaskMode`), metadata buffer size estimation, and aclnn API invocation. The buffer size is estimated as `(aic_num + aiv_num) × METADATA_STRIDE × batch × num_heads` and aligned to 4096.
- C++ adaptation layer: `torch_extension/csrc/quant_flash_attn.cpp`, which forwards torch tensors to aclnn parameters, validates input dimensions and dtypes, allocates output tensors, and calls `aclnnQuantFlashAttnMetadata` and `aclnnQuantFlashAttn` respectively.

#### 2.2 AICPU Side (quant_flash_attn_metadata)

- Entry: `attention/quant_flash_attn_metadata/op_kernel_aicpu/quant_flash_attn_metadata_aicpu.cpp`, which implements `Compute` dispatch and `ParamsInit` parameter parsing.
- Four generation paths: INT8 packed (`GenInt8MetaData`), INT8 paged (`GenPagedInt8MetaData`), the mxfp8/fp8/hif8 main path (`BalanceSchedule` + `GenMetaData`), and backward scheduling (`GenQuantFagGradMetaData`).
- Scheduling uses `attention/common/op_kernel/load_balance/section_stream_k/`: it partitions the 3D tasks (bN2, gS1, s2) across cores according to the cost model and outputs the FA/FD task ranges and FD workspace indexes of each core.
- The metadata output is an INT32 tensor of shape (2, row_size): row 0 is the scheduling area and row 1 is the backward FAG area; each core occupies 16 words that encode the start and end of the bN2, m, and s2 segments and the FD index start point in order.

#### 2.3 Host Side

- Operator registration and inference: `op_host/quant_flash_attn_def.cpp` and `op_host/quant_flash_attn_infershape.cpp`.
- Parameter validation: `op_host/checkers/` implements validation grouped by feature; `QfaChecker` aggregates the groups and calls them in four stages: `CheckSinglePara` (single-parameter type and value), `CheckParaExistence` (required parameters and mutual exclusion), `CheckMultiPara` (cross-parameter combinations), and `CheckFeature` (feature switches and scenario adaptation). The responsibilities of each group are as follows:

| checker | Coverage |
|:--------|:---------|
| `CommonChecker` | Values of `layout_q`/`layout_kv`/`layout_out`, dtype, and shape dimensions |
| `QuantChecker` | dtype, shape, and combination validity of `quant_mode`, `q/k/v_descale`, and `p_scale` |
| `MaskChecker` | `mask_mode`, `attn_mask`, and `win_left`/`win_right` |
| `PagedAttentionChecker` | `block_table`, `block_size`, and axis non-contiguous support in PA scenarios |
| `SeqLenChecker` | `cu_seqlens_q`/`cu_seqlens_kv` and `seqused_q`/`seqused_kv` |
| `MetadataChecker` | Type, shape, and contiguity of the `metadata` tensor (common parameter group) |
| `SinksChecker` | `sinks` parameter (Sinks parameter group) |
| `SoftmaxLSEChecker` | `return_softmax_lse` and the `softmax_lse` output (SoftmaxLSE parameter group) |
| `DropoutChecker` | Validation of the `dropout_p`, `seed`, and `offset` parameter group, including value ranges, dtype, shape and format, existence, and product, quantization-mode, and scenario constraints |

- Information parsing: `op_host/qfa_tiling_info_parser.cpp` converts framework parameters into `QfaTilingInfo`, and `op_host/qfa_tiling_shape.cpp` handles shape inference and alignment.
- Tiling implementations are organized by architecture: `op_host/arch35/quant_flash_attn_tiling_mxfp8.cpp`, `op_host/arch92/quant_flash_attn_tiling_{mxfp8,hifp4}.cpp`, and `op_host/arch22/quant_flash_attn_tiling_int8.cpp`.

#### 2.4 Kernel Side

- Entries are organized by architecture and quantization mode: `op_kernel/arch35/quant_flash_attn_kernel_{mxfp8,hif8,fp8}.h` covers the three 8-bit quantization modes; `op_kernel/arch92/quant_flash_attn_kernel_mxfp8_arch92.h`, `quant_flash_attn_kernel_mxfp8_nd_arch92.h`, and `quant_flash_attn_kernel_hifp4.h` cover MXFP8 and HiF4; `op_kernel/arch22/quant_flash_attn_kernel_int8.h` covers INT8.
- The arch92 block and FD implementations are in `op_kernel/arch92/quant_flash_attn_block_{cube,vec}_mxfp8*_arch92.h`, `quant_flash_attn_block_{cube,vec}_hifp4*.h`, and `quant_flash_attn_block_vec_flashdecode_arch92.h`.
- Each quantization mode provides two dataflows, DN and ND. They differ in how Q is organized along the M direction: DN expands along Q_S one by one, whereas ND merges the g Q heads that share the same KV head with Q_S (`InnerMLayout::GS1_MERGE_LAYOUT`). The template parameter `useDn` selects the dataflow, and both coexist in the same `block_cube_*`/`block_vec_*` file under `if constexpr (USE_DN)` branches.
- Each kernel file handles only the scheduling framework and task dispatch, and the computation is delegated to three types of blocks:
  - `block_cube_*`: Matrix multiplication implementations of bmm1 (QK^T) and bmm2 (PV), including the L1 buffer partition.
  - `block_vec_*`: softmax, P quantization, LSE computation, and output type conversion.
  - `block_vec_flashdecode`: Cross-split reduction in the FD stage, shared by the three 8-bit modes.

#### 2.5 Relationships Between Layers

torch API → aclnn → Host tiling (selects the tilingKey and block sizes) → metadata (AICPU performs core scheduling by block size) → kernel (the template instantiated by the tilingKey). Each core reads its own task range and executes it.

The metadata and the main operator share the following coupling points: `tile_M`, `tile_N`, `aicNum`/`aivNum`, the number of sections, and the FD switch. Any inconsistency causes task range mismatch.

### 3. Basic Blocks

- **tile_M**: Block size along the Q direction (Q_S), default 128 (`mBaseSize` in the code); `S1Aligned128` in the `Config` template parameter means that this value is aligned to 128.
- **tile_N**: Block size along the KV direction (KV_S), default 512 (`s2BaseSize` in the code); `S2Aligned512` means that this value is aligned to 512.
- **D blocking**: The head dim is aligned to 64 (`DAligned64`); the MXFP8 descale groups every 64 elements with two e8m0 exponents per group.
- **DV blocking**: The V head dim is aligned separately (`DVAligned64`) to support scenarios where the QK dimension and the V dimension differ.
- The block sizes above are determined during Host tiling and written to the metadata header, and both the kernel and the metadata rely on them.

### 4. Load Balancing (SectionStreamK)

- **Task granularity**: A compute task is represented by the triple (bN2, gS1, s2) (field names follow the code): bN2 is the flat index of batch × KV_N, gS1 is the flat index of Q_S × g, and s2 is the block index along the KV direction.
- **Cost model**: The costs of (tile_M, tile_N) blocks are accumulated by a cost function that depends on the number of blocks and the softmax characteristics.
- **Partitioning strategy**: The algorithm enumerates candidate core counts, performs one greedy assignment for each candidate, and selects the one with the minimum maximum per-core cost; the candidate set contains both FA-only and FD-enabled variants.
- **FD gating**: FD is enabled only when it significantly improves parallelism and reduces the maximum per-core cost, which prevents small tasks from being slowed down by the extra workspace and reduction overhead of FD.
- Output: The bN2/m/s2 ranges and the FD workspace index start point of each core, written to row 0 of the metadata.

### 5. TilingKey

The arch35 template has nine dimensions, defined in `op_kernel/arch35/quant_flash_attn_template_tiling_key.h`:

| Dimension | Bit width | Values | Description |
|:-----|:-----|:-----|:-----|
| `InOutLayoutType` | uint8 | BSND, BNSD, TND, and NTD | Input and output arrangement |
| `Config` | uint10 | S1Aligned128_S2Aligned512_DAligned64, S1Aligned128_S2Aligned512_DAligned128, S1Aligned128_S2Aligned256_DAligned256, S1Aligned128_S2Aligned512_DAligned192_DVAligned128, S1Aligned128_S2Aligned512_DAligned512_DVAligned512 and S1Aligned64_S2Aligned512_DAligned512_DVAligned512 | Basic block alignment combinations, covering D=64/128/256/512 and the 192/128 form of MLA |
| `QuantMode` | uint5 | MXFP8_PREFILL, MXFP8_DECODE, HIF8_FP32, and GQA_FP8_FULLQUANT | Quantization mode and its prefill/decode variant (arch35 values) |
| `HasAttenMask` | bool | true and false | Whether to carry a mask |
| `KvLayoutType` | uint2 | NO_PA, PA_BBND, PA_BNBD, and PA_NZ | KV arrangement |
| `IsFd` | bool | true and false | Whether to enable FlashDecode |
| `HasVTail` | bool | true and false | Whether to carry a high-precision V tail block |
| `HasSink` | bool | true and false | Whether to carry a sink |
| `HasDrop` | bool | true and false | Whether to enable Dropout, supported only in the HIF8 forward path. It is appended as the highest bit, so existing key values remain unchanged when it is false |

The `ASCENDC_TPL_SEL` of arch35 expands the valid combinations of (QuantMode, InOutLayoutType, KvLayoutType, HasVTail) with the following constraints:

- `BNSD` generates prefill templates only (decode does not support BNSD), whereas `BSND` and `TND` generate templates for both prefill and decode.
- `HasVTail=true` combinations are limited to PA layouts (`PA_BBND`/`PA_BNBD`/`PA_NZ`) and exist separately for prefill and decode, without `NO_PA`.
- Each combination is further expanded by `Config` (6 values), `HasAttenMask` (2 values), and `HasSink` (2 values) into specific kernel instances. Only the HIF8 forward path allows `HasDrop` to be 0 or 1; other templates fix it to 0.
- The arch92 template parameters are defined in `op_kernel/arch92/quant_flash_attn_template_tiling_key_arch92.h` and have seven dimensions (`InOutLayoutType`, `Config`, `QuantMode`, `HasAttenMask`, `KvLayoutType`, `IsFd`, `HasVTail`; no `HasSink` or `HasDrop`). `QuantMode` covers MXFP8 prefill/decode (`QFA_MXFP8_FP32_PREFILL`/`QFA_MXFP8_FP32_DECODE`) and HiF4 prefill/decode (`QFA_HIFP4_FP16_PREFILL`/`QFA_HIFP4_FP16_DECODE`, plus level1 `QFA_HIF4_LEVEL1_FP16_PREFILL`). `ASCENDC_TPL_SEL` expands MXFP8 DN/ND (`IsFd=1`, optional `HasVTail`) and HiF4 prefill (`BNSD`, `NO_PA`, `IsFd=0`) / decode (`TND`, `PA_NZ`, `IsFd=1`).
- Like MXFP8, HiF4 uses `layout_q_descale` to select the prefill or decode template: `layout_q_descale=N2TGD` selects the decode template (`QFA_HIFP4_FP16_DECODE`), and `layout_q_descale=BNSD` selects the prefill template (`QFA_HIFP4_FP16_PREFILL`).
- The INT8 templates of arch22 are expanded by `Config` (D128/D96/D64), `M`, `TASK_MAP`, and `LSE`.
- The MXFP8 templates of arch35 with `D=512` support only `TND` for `InOutLayoutType`.

### 6. Kernel Entry and Template Scope

- The entry template is `template <typename CubeBlockType, typename VecFaBlockType, typename VecFdBlockType>`, and a partial specialization `template <bool hasVTail>` handles the VTail branch.
- `CubeBlockType` is `BlockCubeMxfp8`, `BlockCubeHif8`, or `BlockCubeFp8` according to the quantization mode; `VecFaBlockType` and `VecFdBlockType` likewise select the FA and FD blocks of the corresponding mode.
- The availability of layouts and KV arrangements is constrained by `ASCENDC_TPL_SEL` in the tiling key: `BNSD` is available for prefill only, `BSND`/`TND` are available for both prefill and decode, and `HasVTail` generates templates only for PA layouts.
- Whether FD actually takes effect is determined at run time by the scheduling result of the metadata, and the templates are instantiated in an FD-capable form.

### 7. Kernel Layer: Scheduling Framework

- After each core reads its own task range from the metadata, it dispatches tasks in the order of (bN2, gS1, s2) and loops over the s2 direction inside a task to compute the local max/sum and output accumulation.
- The buffer manager reuses the UB and L1 buffers between tasks; across tasks, only the state is reset and no reallocation is performed.
- Multi-core synchronization is performed by `SyncAll` in two places: around the FD reduction (to ensure that all cores finish reading the workspace before the next section overwrites the FA data) and after the output is cleared in `needInitOutput` scenarios.
- Code location: The `FlashAttention` and `FlashDecode` member functions in `op_kernel/arch35/quant_flash_attn_kernel_mxfp8.h`.

### 8. Block Cube Layer

- bmm1: Computes QK^T in (tile_M, tile_N) blocks; K is moved from GM/L1 by block, and the result is written to L0C and then moved to L1 for the vector side.
- bmm2: Computes PV in (tile_M, D) blocks; P is quantized on the vector side and written to L1, and V is moved by block.
- The L1 buffer is divided into a fixed number of blocks; the P scale area follows the data area with an offset of `pScaleOffset = tile_M × tile_N` elements, which avoids conflicts with the data area.
- Code location: `op_kernel/arch35/quant_flash_attn_block_cube_{mxfp8,hif8,fp8}.h`.

### 9. Block Vector Layer

- softmax: Computes the max and sum by row, supports sink participation, and outputs the normalization factor and the LSE.
- P quantization: Quantizes the FP32 probabilities to FP8/INT8 by `p_scale` and writes them back to L1 for bmm2.
- Output conversion: Converts the accumulated result by `out_dtype` and writes it back to GM; invalid rows are set to zero or written with the sink value according to the rules.
- `ln(p_scale)` is computed only once per task and broadcast, which avoids computing the logarithm repeatedly for each block.
- Code location: `op_kernel/arch35/quant_flash_attn_block_vec_{mxfp8,hif8,fp8}.h`.

### 10. FD Block

- In the FD stage, the partial max/sum and partial outputs written to the workspace by the FA stage are read; the global max/sum is reduced along the split dimension; the weighted sum is computed after the scale is recomputed.
- The reduction follows the per-core order and corresponds one-to-one to the FD indexes recorded in the metadata; `coreFirstTmpOutWsPos_` gives the start position of the current core in the workspace.
- It also produces the LSE: if `return_softmax_lse=True`, the LSE is computed directly from the global max/sum.
- Code location: `op_kernel/arch35/quant_flash_attn_block_vec_flashdecode.h`.

### 11. Common Layer

- `op_kernel/arch35/quant_flash_attn_common_def.h`: Layout enums, KV layout enums, constants, and type aliases, which are definitions shared by the host side and the kernel side.
- `op_kernel/arch35/quant_flash_attn_tiling_data.h`: Tiling structures and the 16-word-per-core encoding constants of the metadata (such as `QFA_BN2_START_INDEX`).
- `op_kernel/arch35/quant_flash_attn_template_tiling_key.h`: Template parameter declarations and combination selection.
- `op_kernel/arch35/memory_copy_arch35_quant_flash_attn.h`: GM-to-UB/L1 copy wrappers, including address computation for PA layouts.

### 12. Suggestions for Contributors

- **Where to start**: `op_host/quant_flash_attn_def.cpp` → `op_host/checkers/` → `op_host/arch35/quant_flash_attn_tiling_mxfp8.cpp` → `op_kernel/arch35/quant_flash_attn_kernel_mxfp8.h` → `op_kernel/arch35/quant_flash_attn_block_cube_mxfp8.h`/`quant_flash_attn_block_vec_mxfp8.h`.
- **Changing the API**: After you add or remove parameters in `quant_flash_attn_def.cpp`, synchronize `checkers/`, `op_host/quant_flash_attn_infershape.cpp`, torch_extension (`torch_extension/quant_flash_attn.py` and `torch_extension/csrc/quant_flash_attn.cpp`), and the API document; the input parameters of the main operator and `quant_flash_attn_metadata` must be consistent, so the function prototypes and parameter parsing on the metadata side must be updated as well.
- **Changing the partitioning strategy**: `op_host/qfa_adjust_sinner_souter.h` (shared by the main operator and the metadata and must be kept consistent) and `attention/common/op_kernel/load_balance/section_stream_k/`; the scheduling entries on the metadata side are `BalanceSchedule` and `GenMetaData`.
- **Changing kernel computation**: First confirm the template scope in `op_kernel/arch35/quant_flash_attn_template_tiling_key.h`; the AIC side focuses on `quant_flash_attn_block_cube_*`, the AIV side focuses on `quant_flash_attn_block_vec_*`, and the FD reduction is in `quant_flash_attn_block_vec_flashdecode.h`.
- **Adding tests**: Add tiling cases to `tests/ut/op_host/arch35/test_quant_flash_attn_tiling.csv` and VTail-specific cases to `tests/ut/op_host/arch35/test_quant_flash_attn_vtail_tiling.cpp`; add arch92 cases to the corresponding files under `tests/ut/op_host/arch92/` (`test_quant_flash_attn_tiling.csv`, `test_quant_flash_attn_vtail_tiling.cpp`, and `test_quant_flash_attn_hifp4_decode_tiling.cpp`); add e2e cases to the corresponding directories `tests/pytest/qfa_mxfp8_test/`, `qfa_hif8_test/`, `qfa_fp8_test/`, and `qfa_int8_test/`.
- **Precautions**: The kernel side has no standalone unit tests and relies on pytests on real devices; when you modify the 16-word-per-core encoding of the metadata, you must keep it synchronized with the parsing on the kernel side, and the field order follows the index constants in `op_kernel/arch35/quant_flash_attn_tiling_data.h`; the value validation of tensor inputs such as `cu_seqlens` is performed on the AICPU side, not during tiling; adding a quantization mode requires changes to the `QfaQuantMode` enum, `checkers/`, the `ASCENDC_TPL_SEL` combinations in the tiling key, and the kernel/block templates, and the number of compiled combinations grows significantly with the number of modes.

## References

- [torchapi API document](./docs/torchapi_quant_flash_attn_en.md)
- Backward operator: [quant_flash_attn_grad](../quant_flash_attn_grad/README_en.md)
- Paired operator: `quant_flash_attn_metadata` (core scheduling and metadata encoding)
- Load balancing common component: `attention/common/op_kernel/load_balance/section_stream_k/`
