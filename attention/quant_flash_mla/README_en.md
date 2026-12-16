# QuantFlashMla

## Applicable Products

| Product | Supported |
| :----- | :-------- |
| <term>Ascend 960DT products</term> | √ |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |

For product-to-mode mappings and complete parameter and constraint descriptions, see the [API document](./docs/torchapi_quant_flash_mla_en.md).
- <term>Ascend 960DT products</term>: HIF8 and FP8_E4M3.
- <term>Ascend 950PR&950DT products</term>: HIF8 and FP8_E4M3.
- <term>Atlas A3 products</term>: INT8.
- <term>Atlas A2 products</term>: INT8.


## Description

- Operator function: This operator implements quantized MLA (Multi-head Latent Attention) using FlashAttention for fully quantized KV-cache Paged Attention (PA). <term>Ascend 960DT products</term> and <term>Ascend 950PR&950DT products</term> support two 8-bit modes: HIF8 and FP8_E4M3. <term>Atlas A2 products</term> and <term>Atlas A3 products</term> support fully quantized INT8. This operator must work with `quant_flash_mla_metadata`. The metadata operator schedules cores and encodes per-core task ranges. The main operator computes according to the metadata. The inputs of both operators must be consistent. Otherwise, behavior is undefined.

- Computation formulas:

  Dequantization stage, which converts the quantized inputs back to the high-precision floating-point domain:

  $$
  Q_{fp} = Q_{quant} \times q\_descale,\quad K_{fp} = K_{quant} \times k\_descale
  $$

  In MLA, V reuses the nope part of K (DV = 512). The head dimension of K is 576: 512 for nope and 64 for rope. Only nope participates in V computation, while rope is used only for $Q \cdot K^{T}$. The KV cache is stored once, and V is not passed separately. Only one dequantization scale, `k_descale`, is needed.

  Attention computation stage:

  $$
  Attention(Q_{fp},K_{fp},V_{fp}) = Softmax(softmax\_scale \cdot Q_{fp} K_{fp}^{T} + mask) V_{fp}
  $$

  where $V_{fp}$ is the nope part of $K_{fp}$, and $softmax\_scale$ defaults to $1/\sqrt{d}$; for this operator $d$ corresponds to head_dim_qk = 576.

  When `return_softmax_lse` is enabled, the log-sum-exp of each row is output additionally:

  $$
  S = softmax\_scale \cdot Q_{fp} K_{fp}^{T} + mask
  $$

  $$
  softmax\_max = max(S),\quad softmax\_lse = log{\sum e^{S-softmax\_max}} + softmax\_max
  $$

  FlashAttention computes the $Q_S \times KV_S$ attention matrix in tiles without materializing the full matrix. This reduces memory complexity from $O(Q_S \cdot KV_S)$ to $O(tile_M \cdot tile_N)$. The tile sizes along Q and KV are $tile_M$ and $tile_N$, respectively (see [§3 Basic Blocks](#3-basic-blocks)).

Symbol description:

| Symbol | Meaning |
|:-----|:-----|
| B | batch size |
| Q_S, Q_N, Q_T | sequence length and head count of Q, and the total number of tokens after variable-length concatenation (TND) |
| KV_S, KV_N | sequence length and head count of KV |
| D, DV | head dim of QK (576) and head dim of V (512); they differ for this operator |
| g | Q_N / KV_N, the number of Q heads sharing each KV head |
| Q direction, KV direction | row and column directions of the attention matrix, corresponding to the tile_M and tile_N split directions |

- Quantization modes:

| quant_mode | Enum | Q granularity | KV granularity | Descale type | Kernel file | Architecture |
|:-----------|:-----|:---------|:----------|:--------------|:-----------|:-----|
| 0 | `A8C8_Q_HIF8_PER_TOKEN_HEAD_KV_HIF8_PER_TENSOR` | HIF8, per-token-head | HIF8, per-tensor | FLOAT32 | `op_kernel/arch35/quant_flash_mla_kernel.h`<br>`op_kernel/arch92/quant_flash_mla_kernel_arch92.h` | arch35, arch92 |
| 1 | `A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR` | FP8_E4M3, per-token-head | FP8_E4M3, per-tensor | FLOAT32 | `op_kernel/arch35/quant_flash_mla_kernel.h`<br>`op_kernel/arch92/quant_flash_mla_kernel_arch92.h` | arch35, arch92 |
| 2 | `MLA_INT8_FULLQUANT` | INT8, per-token-head (nope dim 512) | INT8, per-tensor (nope dim 512) | FLOAT | `op_kernel/arch22/quant_flash_mla_entry_arch22.h` | arch22 |


- Supported scope:

| Capability | Value | Description |
|:-----|:-----|:-----|
| `layout_q` | BSND, BNSD, TND (BSH additionally supported in the int8 scenario) | layout of the input Q |
| `layout_out` | BSND, BNSD, TND, NTD | layout of the output; must match `layout_q` |
| `layout_kv` | PA_BNBD, PA_BBND, PA_NZ | paged KV only; all three are PA layouts |
| `mask_mode` | 0 (NO_MASK), 3 (CAUSAL) | only these two modes are supported in the current version |
| `return_softmax_lse` | optional | outputs the log-sum-exp of each row |
| Quantized data types | HIF8, FP8_E4M3, INT8 | determined by `quant_mode` together with the product |

- Prerequisite: call `quant_flash_mla_metadata` first to generate metadata, then pass the metadata to this operator. The metadata records task splits across AICore/AIVCore. For TND or variable-length scenarios with `cu_seqlens_q`/`seqused_q`, it also carries per-batch scheduling information.

## Parameters

The table lists the union of parameters and data types across products. Not every product supports every combination; see the applicability notes below.

Parameter names and order follow OpDef. The PyTorch API names `quant_compute_mode` as `quant_mode`.

"Optional input" refers to the OpDef declaration and does not mean the input can be omitted in every scenario. Optional Tensor inputs default to None in the PyTorch API; the conditional requirements in this table and the API document still apply.

| Parameter | Input/output/attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| q | Input | Q in the formula. | FLOAT8_E4M3FN, HIFLOAT8, INT8 | ND |
| k_cache | Input | K (KV cache) in the formula. For non-contiguity constraints, see the Paged Attention parameter group in the [API document](./docs/torchapi_quant_flash_mla_en.md). | FLOAT8_E4M3FN, HIFLOAT8, INT8 | ND |
| q_descale | Input | Per-token-head dynamic dequantization scale of Q. | FLOAT32 | ND |
| k_descale | Input | Per-tensor static dequantization scale shared by K and V. | FLOAT32 | ND |
| block_table | Input | Block index mapping used for paged attention. | INT32 | ND |
| cache_seqlens | Input | KV sequence length of each batch. | INT32 | ND |
| cu_seqlens_q | Optional input | Cumulative sequence lengths of Q for variable-length sequences. The first element must be 0. Required for TND; see the [API document](./docs/torchapi_quant_flash_mla_en.md) for other constraints. | INT32 | ND |
| seqused_q | Optional input | Actual Q sequence length used in each batch to truncate redundant computation. | INT32 | ND |
| attn_mask | Optional input | Mask matrix, required only when mask_mode is 3 (CAUSAL). | INT8 | ND |
| metadata | Optional input | Task splitting data generated by `quant_flash_mla_metadata`. Although optional in OpDef, valid metadata is required when invoking this operator. | INT32 | ND |
| q_rope | Optional input | Separate rope input of Q, required in INT8 mode (quant_compute_mode=2). See the [API document](./docs/torchapi_quant_flash_mla_en.md) for specifications. | BFLOAT16 | ND |
| k_rope | Optional input | Separate rope input of K, required in INT8 mode (quant_compute_mode=2). See the [API document](./docs/torchapi_quant_flash_mla_en.md) for specifications. | BFLOAT16 | ND |
| attn_out | Output | Computation output of quant_flash_mla. | BFLOAT16 | ND |
| softmax_lse | Optional output | LSE result of softmax. Output when `return_softmax_lse` is True; an empty Tensor is output when `return_softmax_lse` is False. | FLOAT32 | ND |
| quant_compute_mode | Attribute | Quantization mode: 0 for HIF8, 1 for FP8_E4M3, and 2 for INT8. No default value. | INT | - |
| softmax_scale | Optional attribute | Explicit scaling factor, which must be greater than 0. When omitted from the PyTorch API, it defaults to 1/sqrt(head_dim_qk); see the [API document](./docs/torchapi_quant_flash_mla_en.md). | FLOAT | - |
| mask_mode | Optional attribute | Mask mode: 0 for full computation or 3 for CAUSAL. Default: 0. | INT | - |
| max_seqlen_q | Optional attribute | Upper limit of the query q sequence length. Default: -1. See the [API document](./docs/torchapi_quant_flash_mla_en.md) for constraints. | INT | - |
| max_seqlen_kv | Optional attribute | Upper limit of the key k and value v sequence lengths. Default: -1. See the [API document](./docs/torchapi_quant_flash_mla_en.md) for constraints. | INT | - |
| head_dim_v | Optional attribute | Attention head dimension of V. Currently only 512 is supported. Default: 512. | INT | - |
| layout_q | Optional attribute | Input Q layout. OpDef default: BSND. Product-specific layouts are described below. | STRING | - |
| layout_kv | Optional attribute | KV cache layout. OpDef default: PA_BNBD. Product-specific layouts are described below. | STRING | - |
| layout_out | Optional attribute | Output layout. OpDef default: BSND. Supported layouts and matching requirements are described below. | STRING | - |
| return_softmax_lse | Optional attribute | Whether to output LSE. True or False. Default: False. | BOOL | - |

### Parameter Applicability

- <term>Ascend 950PR&950DT products</term> and <term>Ascend 960DT products</term>:
  - `quant_compute_mode` is 0 (HIF8) or 1 (FP8_E4M3). The nope and rope parts of Q/K are combined in the input; the INT8 and separate rope input specifications do not apply.
  - `layout_q` supports BSND, BNSD, and TND. `layout_out` supports BSND, BNSD, TND, and NTD, subject to the layout matching requirements in the API document. BSH is not supported.
  - `layout_kv` supports PA_BBND, PA_BNBD, and PA_NZ. The Q/K head dimension is 576 and the V head dimension is 512. `max_seqlen_q` is -1 or an integer in [0,16].
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: INT8 and separate rope input specifications follow the [API document](./docs/torchapi_quant_flash_mla_en.md); the HIF8/FP8_E4M3 specifications above do not apply.

## Invocation

| Invocation method | Sample | Description |
| --- | --- | --- |
| PyTorch API | - | [quant_flash_mla](./docs/torchapi_quant_flash_mla_en.md): the API document includes a joint invocation sample for metadata and the main operator. |

### 1. Build and Install the Custom Package

`quant_flash_mla` and `quant_flash_mla_metadata` must be built together, because the tiling key of the main operator depends on the metadata encoding convention:

```bash
# Prerequisite: load the CANN environment.
source ${CANN_DIR}/cann/set_env.sh

# Clean previous build artifacts (avoid stale results affecting incremental builds).
rm -rf ./build ./build_out

# Build both operators; choose one command for the target product.
# Ascend 950PR&950DT.
bash build.sh --pkg --soc=ascend950 --ops="quant_flash_mla,quant_flash_mla_metadata"
# Ascend 960DT.
bash build.sh --pkg --soc=ascend960dt --ops="quant_flash_mla,quant_flash_mla_metadata"

# Install.
cd build_out
./cann-ops-transformer-*.run --install-path=${CANN_DIR}
```

### 2. Build and Install the Torch Extension Package

This step is required before using the torch API. Build the torch extension wheel at the repository root and install it:

```bash
# Prerequisite: load the CANN environment.
source ${CANN_DIR}/cann/set_env.sh

# Clean the torch extension cache (~ is the current user home, and must belong to the user that installs and runs torch).
rm -rf ~/.cache/torch_extensions/*

# Build the torch extension wheel (package name cann_ops_transformer, wheel written to build_out/).
# Choose one command for the target product.
# Ascend 950PR&950DT.
bash build.sh --torch_extension --soc=ascend950
# Ascend 960DT.
bash build.sh --torch_extension --soc=ascend960dt

# Install.
python3 -m pip install build_out/*.whl --force-reinstall --no-deps
```

**Verification after installation**:

```bash
python3 -c "from cann_ops_transformer.ops import quant_flash_mla, quant_flash_mla_metadata; print('ok')"
```

### 3. API Invocation

- **torch API** (function prototypes, parameter description and constraints of `quant_flash_mla_metadata` and `quant_flash_mla`): [torchapi_quant_flash_mla.md](./docs/torchapi_quant_flash_mla_en.md)

See the [function prototypes](./docs/torchapi_quant_flash_mla_en.md#prototype), [parameters](./docs/torchapi_quant_flash_mla_en.md#quant_flash_mla_metadata) and [return values](./docs/torchapi_quant_flash_mla_en.md#return-values) of `quant_flash_mla_metadata`.

Invocation takes two steps: first call `quant_flash_mla_metadata` to generate the load-balanced metadata, then call the `quant_flash_mla` main operator. A complete sample is available in `tests/pytest/common/qfmla_golden.py`, which is also the CPU reference implementation used for accuracy comparison.

The import path matches the installed package name:

```python
from cann_ops_transformer.ops import quant_flash_mla, quant_flash_mla_metadata
```

### 4. Run Operator Accuracy Tests on the NPU

Prerequisite: load the CANN environment and the operator package environment (make sure the `quant_flash_mla` operator can be loaded; if you use a self-built package, source its environment variables first):

```bash
source ${CANN_DIR}/cann/set_env.sh
source ${CANN_DIR}/vendors/custom_transformer/bin/set_env.bash
```

Run the in-repository pytest suites:

```bash
cd attention/quant_flash_mla/tests/pytest
python3 -m pytest test_qfmla_func_rdv.py -v
```

For how the cases are organized and the parameter matrix, see the [test guide](./tests/README_en.md). The expected results are generated by the CPU golden, with the comparison criteria `rtol=0.0078125`, `atol=0.0001` and `PctThd=99.5%`.

### 5. Performance Tests

The performance cases are located in `tests/perf` and are driven by `run_perf.py`:

```bash
cd attention/quant_flash_mla/tests/perf
python3 run_perf.py
```

Collection results are parsed from `Task Duration(us)` in `op_summary_*.csv`, excluding the `quant_flash_mla_metadata` operator on the AICPU side. Case definitions are in `perf_cases.py`, and the parsing and statistics logic is in `perf_parser.py`.

### 6. Run Tiling Unit Tests

UT cases are not built by default and must be enabled explicitly with `-u`. The op_host UTs cover both tiling and infershape cases:

```bash
# Build and run the op_host UTs; choose the target product.
# Ascend 950PR&950DT.
bash build.sh -u --ophost --soc=ascend950
# Ascend 960DT.
bash build.sh -u --ophost --soc=ascend960dt

# Build only, do not execute; choose the target product.
bash build.sh -u --noexec --ophost --soc=ascend950
bash build.sh -u --noexec --ophost --soc=ascend960dt
```

On success gtest prints `[  PASSED  ] n tests.`.

Case definitions:

| Case file | Scope |
|:---------|:---------|
| `tests/ut/op_host/arch35/test_quant_flash_mla_tiling.csv` | tiling cases for <term>Ascend 950PR&950DT products</term> |
| `tests/ut/op_host/arch35/test_quant_flash_mla_tiling.cpp` | tiling case entry for <term>Ascend 950PR&950DT products</term> |
| `tests/ut/op_host/arch35/test_quant_flash_mla_shape_tiling.cpp` | tiling cases related to shape deduction |
| `tests/ut/op_host/arch92/test_quant_flash_mla_arch92_tiling.csv` | tiling cases for <term>Ascend 960DT products</term> |
| `tests/ut/op_host/arch92/test_quant_flash_mla_arch92_tiling.cpp` | tiling case entry for <term>Ascend 960DT products</term> |
| `tests/ut/op_host/test_quant_flash_mla_shape_infershape.cpp` | inferShape cases |
| `tests/ut/op_host/test_quant_flash_mla_dtype_infershape.cpp` | inferDtype cases |

## Developer Guide

For the following 8-bit implementations, arch35 corresponds to <term>Ascend 950PR&950DT products</term>, and arch92 corresponds to <term>Ascend 960DT products</term>.

### 1. Basic Concepts

#### 1.1 Quantization Modes and Dequantization Granularity

- Quantized attention relies on two groups of dequantization coefficients. Q coefficients determine the numeric range of `Q·K^T`, and KV coefficients determine the range of output accumulation. In MLA, K and V share the same cache, so only one set of coefficients, `k_descale`, is needed.
- **per-tensor**: one scale shared by the whole tensor, with shape (1,), used for the KV cache.
- **per-token-head**: one scale per (token, head), with shape such as (Q_T, Q_N), adapting to the dynamic range of each Q row.
- Granularity and type per mode: HIF8 (0) and FP8_E4M3 (1) use per-token-head FLOAT32 for Q and per-tensor FLOAT32 for KV. INT8 (2) uses per-token-head Q and per-tensor KV coefficients of type FLOAT. It passes rope separately as bfloat16.
- This operator **does not provide a `p_scale` input**: the P quantization coefficient is computed inside the kernel. The operator schema contains no such parameter, so passing it fails directly with `Unknown keyword argument 'p_scale'`.

#### 1.2 PagedAttention Scenario and layout_kv Values

- **PagedAttention**: the KV cache uses paged blocks and indexes physical blocks through `block_table`. This avoids contiguous device-memory preallocation and supports dynamic growth and reuse. It is common in long-sequence inference decode scenarios.
- Enabling: this operator **supports only the PA scenario**, so both `block_table` (INT32) and `cache_seqlens` (INT32) must be passed.
- `layout_kv` values and the corresponding KV shape:

| layout_kv | KV shape | Description |
|:----------|:---------|:-----|
| PA_BNBD (default) | (num_blocks, KV_N, block_size, D) | the block is (KV_N, block_size, D), same order as BNSD |
| PA_BBND | (num_blocks, block_size, KV_N, D) | the block is (block_size, KV_N, D), same order as BSND |
| PA_NZ | (num_blocks, KV_N, D/32, block_size, 32) | the block is in NZ format, with the D axis split into fractals of 32 elements |

- When `layout_kv` is a PA layout, `layout_q`/`layout_out` are unaffected and the three can be chosen independently.

#### 1.3 Variable-Length Sequences (TND)

- **TND layout**: this concatenates tokens from all batch sequences into one sequence (total length Q_T), with shape (Q_T, Q_N, D). This eliminates padding waste.
- Enabling: set `layout_q` to TND and pass `cu_seqlens_q` to describe the sequence boundaries; `layout_out` is TND or NTD.
- In the TND scenario, `max_seqlen_q` does not participate in the actual split (the boundaries follow `cu_seqlens_q`).

#### 1.4 cu_seqlens and seqused

- **cu_seqlens_q**: INT32, 1-D, shape (B+1,), giving the cumulative end of each sequence, used to restore sequence boundaries in the TND scenario.
- The caller must ensure the first element is 0 and values are monotonically non-decreasing. The AICPU validates this condition during metadata generation and reports an error otherwise.
- **seqused_q**: INT32, 1-D, shape (B,), giving the effective Q length of each batch, used to truncate redundant padding.
- The two cannot be passed simultaneously. When `layout_q` is TND, `cu_seqlens_q` is mandatory.

#### 1.5 mask (mask_mode and attn_mask)

- The **mask_mode** attribute selects the mask mode: 0 = full computation (no mask), 3 = causal (lower triangle).
- **attn_mask input**: an INT8 template matrix with fixed shape (2048, 2048). The kernel extracts the required sub-block for each tile, supporting arbitrary Q_S and KV_S.

#### 1.6 LSE (softmax_lse)

- **LSE (Log-Sum-Exp)**: when `return_softmax_lse=True`, the operator outputs the log denominator of softmax for each row.
- Output shape: BSND/BNSD → (B, Q_N, Q_S); TND → (Q_N, Q_T); dtype is FLOAT32.
- In the FlashDecode scenario, the LSE is produced directly by the cross-split reduction in the FD stage.

#### 1.7 FlashDecode

- **FlashDecode**: this optimizes decoding when Q_S is small and KV_S is long. It partitions the KV direction using split-K across multiple AIV cores, then reduces across cores.
- It has two stages. During FA, each split independently computes local softmax max/sum and partial output, and writes them to the workspace. During FD, the operator reduces global max/sum across splits, recomputes the scale, and computes the final output through a weighted sum.
- FD is **always available** in this operator: the `IsFd` tiling key is always true. Metadata scheduling determines at runtime whether FD tasks exist. No user configuration is needed.

### 2. Code Layers

#### 2.1 torch API Layer

- Entry file: `torch_extension/quant_flash_mla.py`, which defines the torch operator prototypes, Meta implementations and PrivateUse1 backend implementations of `quant_flash_mla` and `quant_flash_mla_metadata`.
- Responsibilities: enum conversion (`QuantMode`/`MaskMode`), metadata buffer size estimation, and aclnn API invocation. The buffer size is estimated as `(aic_num + aiv_num) × METADATA_STRIDE × batch × num_heads` and aligned to 4096. Here, `aic_num`/`aiv_num` are the effective core counts of the current stream, supporting stream core control.
- C++ adaptation layer: `torch_extension/csrc/quant_flash_mla.cpp`, responsible for forwarding torch tensors to aclnn arguments, validating input dimensions and dtypes, and allocating output tensors.
- Graph mode adaptation: `torch_extension/graph_convert_quant_flash_mla.py`, which registers the operator for torchair graph mode.

#### 2.2 AICPU Side (quant_flash_mla_metadata)

- Entry: `attention/quant_flash_mla_metadata/op_kernel_aicpu/quant_flash_mla_metadata_aicpu.cpp`, implementing the `Compute` dispatch and `ParamsInit` parameter parsing.
- Two generation paths: the arch35/arch92 8-bit main path (`BalanceSchedule` + `GenMetaData`) and the arch22 INT8 fully quantized path (`Arch22Schedule` + `GenMetaDataArch22`).
- Scheduling uses `attention/common/op_kernel/load_balance/section_stream_k/`. A cost model partitions the three-dimensional (bN2, gS1, s2) tasks across cores. It outputs per-core FA/FD task ranges and FD workspace indices.
- The metadata output is a (2, row_size) INT32 tensor. Its 16-word header records global information, including section count, FD flag, block sizes, and core counts. Each core then has 16 words for FA and 16 words for FD. These encode the bN2/M/S2 ranges and FD workspace index in order.

#### 2.3 Host Side

- Operator registration and deduction: `op_host/quant_flash_mla_def.cpp`, `op_host/quant_flash_mla_infershape.cpp`.
- Parameter validation: `op_host/checkers/` groups checks by feature, and `QfmlaChecker` aggregates them. It invokes four stages: `CheckSinglePara` (single-parameter types and values), `CheckParaExistence` (required and mutually exclusive parameters), `CheckMultiPara` (cross-parameter combinations), and `CheckFeature` (feature switches and scenario adaptation). The groups are:

| checker | Scope |
|:--------|:---------|
| `qfmla_base_checker` | parameter mapping base class and the common check framework |
| `qfmla_common_checker` | `layout_q`/`layout_kv`/`layout_out` values, dtypes, head_dim dimensions |
| `qfmla_quant_checker` | validity of `quant_mode` together with the dtype, shape and combination of `q_descale`/`k_descale`/`q_rope`/`k_rope` |
| `qfmla_mask_checker` | `mask_mode` and `attn_mask` |
| `qfmla_paged_attention_checker` | `block_table`, `cache_seqlens`, and axis non-contiguity support in the PA scenario |
| `qfmla_seq_len_checker` | `cu_seqlens_q`/`seqused_q` and `max_seqlen_q`/`max_seqlen_kv` |
| `qfmla_metadata_checker` | type, shape and contiguity of the `metadata` tensor |
| `qfmla_softmax_lse_checker` | `return_softmax_lse` and the `softmax_lse` output |

- Information parsing: `op_host/qfmla_tiling_info_parser.cpp` converts the framework parameters into `QfmlaTilingInfo`, and `op_host/quant_flash_mla_tiling_common.h` provides the common block size and alignment deduction.
- Tiling implementations are organized by architecture: `op_host/arch35/quant_flash_mla_tiling_arch35.cpp`, `op_host/arch92/quant_flash_mla_tiling_arch92.cpp` and `op_host/arch22/quant_flash_mla_tiling_arch22.cpp`.

#### 2.4 Kernel Side

The kernel is implemented separately for each architecture. The entry handles the scheduling framework and task dispatch, while the corresponding components perform the computation.

- **arch35 (<term>Ascend 950PR&950DT products</term>)**: supports the two 8-bit modes HIF8/FP8_E4M3. They are distinguished by the `QuantMode` template parameter. The entry is `op_kernel/arch35/quant_flash_mla_kernel.h`, with the following blocks in the same directory:
  - `quant_flash_mla_block_cube.h`: bmm1 (QK^T) and bmm2 (PV) matrix multiplication, including L1 buffer partitioning.
  - `quant_flash_mla_block_vec.h`: softmax, P quantization, LSE computation and output type conversion.
  - `quant_flash_mla_block_vec_flashdecode.h`: cross-split reduction in the FD stage.
- **arch92 (<term>Ascend 960DT products</term>)**: supports the two 8-bit modes HIF8/FP8_E4M3. The entry is `op_kernel/arch92/quant_flash_mla_kernel_arch92.h`, with the following blocks in the same directory:
  - `quant_flash_mla_block_cube_arch92.h`: bmm1 (QK^T) and bmm2 (PV) matrix multiplication, including L1 buffer partitioning.
  - `quant_flash_mla_block_vec_arch92.h`: softmax, P quantization, LSE computation and output type conversion.
  - `quant_flash_mla_block_vec_flashdecode_arch92.h`: cross-split reduction in the FD stage.
- The arch22 INT8 mode reuses the IFA scheduling and computation components (`op_kernel/arch22/qfmla_ifa_*`), and maintains `quant_flash_mla_entry_arch22.h` separately as the entry.

#### 2.5 Layer Relationships

torch API → aclnn → Host tiling (selects the tilingKey and block sizes) → metadata (AICPU splits the work per core according to the block sizes) → kernel (the template instantiated by the tilingKey, where each core reads and executes its own task range).

The metadata and the main operator are coupled through: `tile_M`, `tile_N`, `aicNum`/`aivNum`, the section count and the FD flag. Any inconsistency causes mismatched task ranges.

### 3. Basic Blocks

- **tile_M**: the tile size along the Q direction (Q_S), currently 64 (`Config_S1Aligned64_S2Aligned256_DAligned576_DVAligned512`).
- **tile_N**: the tile size along the KV direction (KV_S), currently 256.
- **D blocking**: the head dim is aligned to 576, that is the nope part of 512 plus the rope part of 64.
- **DV blocking**: the head dim of V is aligned to 512; D and DV differ for this operator.
- These block sizes are determined in the Host tiling and written into the metadata header; both the kernel and the metadata follow them.

### 4. Load Balancing (SectionStreamK)

- **Task granularity**: the triple (bN2, gS1, s2) represents a computation task; field names follow the code. bN2 is the flattened batch × KV_N index. gS1 is the flattened Q_S × g index. s2 is the block index along KV.
- **Cost model**: this accumulates costs using the (tile_M, tile_N) block cost function. Costs depend on block counts and softmax properties.
- **Partition strategy**: enumerate candidate core counts, run a greedy assignment for each candidate, and choose the one minimizing the maximum per-core cost.
- **FD gating**: FD is always available in this operator, and whether the split actually happens is decided by the scheduling result.
- Output: per-core bN2/M/S2 ranges and FD workspace index starts. The scheduler writes them to corresponding sections in metadata row 0.

### 5. TilingKey

The arch35 and arch92 8-bit templates both contain the following 6 dimensions, defined in:

- arch35: `op_kernel/arch35/quant_flash_mla_template_tiling_key.h`.
- arch92: `op_kernel/arch92/quant_flash_mla_template_tiling_key_arch92.h`.

| Dimension | Width | Values | Description |
|:-----|:-----|:-----|:-----|
| `InOutLayoutType` | uint8 | TND_TND, TND_NTD, BSND_BSND, BNSD_BNSD | input and output layout combination |
| `Config` | uint10 | S1Aligned64_S2Aligned256_DAligned576_DVAligned512 | basic block alignment combination |
| `QuantMode` | uint5 | HIF8, FP8_E4M3 | 8-bit quantization mode |
| `HasAttenMask` | bool | true, false | Whether a mask is present. |
| `KvLayoutType` | uint2 | PA_BBND, PA_BNBD, PA_NZ | KV layout |
| `IsFd` | bool | true | FD capability is always available; only true is registered. Actual FD tasks are determined by metadata |

On both architectures, `ASCENDC_TPL_SEL` expands these 6 dimensions into concrete kernel instances, and `ASCENDC_TPL_TILING_STRUCT_SEL` binds the corresponding `QuantFlashMlaTilingData`.

The arch22 INT8 template expands over four template parameters: `quantMode`, `inOutLayout`, `kvLayout` and `hasAttenMask` (see `op_kernel/arch22/quant_flash_mla_template_tiling_key_arch22.h`).

### 6. Kernel Entry and Template Scope

- The entry template is `template <typename CubeBlockType, typename VecFaBlockType, typename VecFdBlockType> class QuantFlashMlaKernelFp8`. The three block types correspond to cube computation, FA vector computation, and FD reduction.
- Different quantization modes are distinguished by the block template instantiations, while the scheduling framework and task dispatch logic share the same kernel skeleton.
- Metadata determines at runtime whether FD tasks exist. Templates always instantiate with FD available.

### 7. Kernel Layer: Scheduling Framework

- Each core reads its task range from metadata, then dispatches tasks in (bN2, gS1, s2) order. Within each task, computation loops along s2 and accumulates local max/sum/output.
- UB and L1 buffer reuse across tasks is handled by the buffer manager, which only resets state between tasks without reallocating.
- Multi-core synchronization is performed through `SyncAll`, which appears before and after the FD reduction and after zeroing the output in the `needInitOutput` scenario.
- Code location: arch35 uses `op_kernel/arch35/quant_flash_mla_kernel.h`; arch92 uses `op_kernel/arch92/quant_flash_mla_kernel_arch92.h`, including the `FlashAttention`/`FlashDecode` member functions and the `ExecuteTask` dispatch logic.

### 8. Block Cube Layer

- bmm1: this computes QK^T in (tile_M, tile_N) tiles. It moves K tiles from GM/L1 and writes results to L0C, then L1 for vector computation.
- bmm2: this computes PV in (tile_M, DV) tiles. The vector side quantizes P and writes it to L1. V shares the cache with K and moves by tile.
- Code location: arch35 uses `op_kernel/arch35/quant_flash_mla_block_cube.h`; arch92 uses `op_kernel/arch92/quant_flash_mla_block_cube_arch92.h`.

### 9. Block Vector Layer

- softmax: computes max and sum per row and outputs the normalization factor and the LSE.
- P quantization: this quantizes FP32 probabilities to FP8/HIF8 using the coefficient computed inside the kernel. It writes them to L1 for bmm2.
- Output conversion: converts the accumulation result according to `out_dtype` and writes it back to GM.
- Code location: arch35 uses `op_kernel/arch35/quant_flash_mla_block_vec.h`; arch92 uses `op_kernel/arch92/quant_flash_mla_block_vec_arch92.h`.

### 10. FD block

- The FD stage reads local max/sum and partial outputs written to the workspace during FA. It reduces global max/sum along splits, recomputes scales, then computes a weighted sum.
- The reduction order is per core and corresponds one-to-one with the FD indices recorded in the metadata.
- The LSE is produced here as well: when `return_softmax_lse=True`, the LSE is computed directly from the global max/sum.
- arch35: this stage uses hard-coded absolute offsets for the UB layout, ending at 261120B. The `static_assert` guards keep resident tables, including the vselr index table, outside the FD workspace. Check these guards when changing the UB layout.
- arch92: the UB layout of this stage is organized in hard-coded absolute offsets, ending at 326656B in the current configuration. Check the offsets and capacities of all buffers when changing the UB layout.
- Code location: arch35 uses `op_kernel/arch35/quant_flash_mla_block_vec_flashdecode.h`; arch92 uses `op_kernel/arch92/quant_flash_mla_block_vec_flashdecode_arch92.h`.

### 11. Common Layer

- `op_kernel/arch35/quant_flash_mla_common_def.h`: the layout enums, block size template enums, the `ConfigValue` mapping and the supplementary `ASCENDC_TPL` width definitions, shared between Host and Kernel.
- `op_kernel/arch35/quant_flash_mla_tiling_data.h`: the tiling structure and the 16-word-per-core metadata encoding constants (`QFMLA_HEAD_*`, `QFMLA_FA_*`, `QFMLA_FD_*`).
- `op_kernel/arch35/quant_flash_mla_template_tiling_key.h`: template parameter declarations and combination selection.
- `op_kernel/arch35/quant_flash_mla_public_def.h`: common types and constants.

- `op_kernel/arch92/quant_flash_mla_common_def_arch92.h`: the arch92 layout enums, block size template enums and related configuration definitions.
- `op_kernel/arch92/quant_flash_mla_tiling_data_arch92.h`: the arch92 tiling structure and metadata encoding constants.
- `op_kernel/arch92/quant_flash_mla_template_tiling_key_arch92.h`: the arch92 template parameter declarations and combination selection.
- `op_kernel/arch92/quant_flash_mla_public_def_arch92.h`: the arch92 common types and constants.

- `op_kernel/arch35/memory_copy_arch35_quant_flash_mla.h`: GM to UB/L1 movement wrappers shared by arch35 and arch92, including the address computation for PA layouts.

### 12. Recommendations for Contributors

- **Where to start reading**: read the common entry `op_host/quant_flash_mla_def.cpp` and `op_host/checkers/` first, then follow the target architecture:
  - arch35: `op_host/arch35/quant_flash_mla_tiling_arch35.cpp` → `op_kernel/arch35/quant_flash_mla_kernel.h` → `quant_flash_mla_block_cube.h`/`quant_flash_mla_block_vec.h`.
  - arch92: `op_host/arch92/quant_flash_mla_tiling_arch92.cpp` → `op_kernel/arch92/quant_flash_mla_kernel_arch92.h` → `quant_flash_mla_block_cube_arch92.h`/`quant_flash_mla_block_vec_arch92.h`.
- **Changing the API**: after changing parameters in `quant_flash_mla_def.cpp`, update `checkers/` and `op_host/quant_flash_mla_infershape.cpp`. Also update the torch extension (`torch_extension/quant_flash_mla.py` and `torch_extension/csrc/quant_flash_mla.cpp`) and the API document. Inputs of the main operator and `quant_flash_mla_metadata` must remain consistent. Update the metadata prototype and parameter parsing accordingly.
- **Changing the splitting strategy**: `attention/common/op_kernel/load_balance/section_stream_k/` (shared by the main operator and the metadata, and they must stay consistent); the scheduling entry on the metadata side is `BalanceSchedule` and `GenMetaData`.
- **Changing the kernel computation**: check the template scope for the target architecture before changing the computation blocks:
  - arch35: see `op_kernel/arch35/quant_flash_mla_template_tiling_key.h`; AIC computation, AIV computation and FD reduction are implemented in `quant_flash_mla_block_cube.h`, `quant_flash_mla_block_vec.h` and `quant_flash_mla_block_vec_flashdecode.h` in the same directory, respectively.
  - arch92: see `op_kernel/arch92/quant_flash_mla_template_tiling_key_arch92.h`; AIC computation, AIV computation and FD reduction are implemented in `quant_flash_mla_block_cube_arch92.h`, `quant_flash_mla_block_vec_arch92.h` and `quant_flash_mla_block_vec_flashdecode_arch92.h` in the same directory, respectively.
- **Adding tests**: add tiling cases to `tests/ut/op_host/arch35/test_quant_flash_mla_tiling.csv`, and e2e cases to `tests/pytest/qfmla_paramset_func_rdv.py` and `tests/pytest/qfmla_paramset_debug.py`.
- **Precautions**: there are no standalone kernel UTs; pytests on real devices provide verification. Keep changes to 16-word-per-core metadata encoding synchronized with kernel parsing. Use index constants in `op_kernel/arch35/quant_flash_mla_tiling_data.h` as the reference. AICPU validates tensor values, including `cu_seqlens_q`/`cache_seqlens`; host tiling does not validate values. The FD-stage UB workspace uses absolute offsets. When changing UB allocation, update offset constants in `quant_flash_mla_block_vec_flashdecode.h` and `static_assert` guards in `quant_flash_mla_block_vec.h`.

## References

- [torchapi API document](./docs/torchapi_quant_flash_mla_en.md): function prototypes, enum description, parameter description, return values, constraints and samples
- [Test guide](./tests/README_en.md): organization, parameter matrix and execution commands of the TTK E2E tests and pytest tests
- Companion operator: `quant_flash_mla_metadata` (core scheduling and metadata encoding)
- Common load balancing component: `attention/common/op_kernel/load_balance/section_stream_k/`
