# QuantFlashMla

## Applicable Products

| Product | Supported | Quantization modes of this operator |
|:-----|:--------|:---------------------|
| Ascend 950PR&950DT products | √ | HIF8, FP8_E4M3 |
| Atlas A3 products | √ | INT8 |
| Atlas A2 products | √ | INT8 |
| Atlas 200I/500 A2 inference products | × | - |
| Atlas inference products | × | - |
| Atlas training products | × | - |

For the mapping between products and quantization modes, and for the full description of parameters and constraints, see the [API document](./docs/torchapi_quant_flash_mla.md).

## Description

- Operator function: implements quantized MLA (Multi-head Latent Attention) attention based on the FlashAttention algorithm for the fully quantized KV-cache Paged Attention (PA) scenario. Ascend 950PR&950DT supports two 8-bit quantization modes (HIF8 and FP8_E4M3), and Atlas A2/A3 supports the INT8 fully quantized mode. This operator is not used standalone: it must be paired with `quant_flash_mla_metadata`. The metadata performs core scheduling and per-core task range encoding, and the main operator executes the computation according to the metadata. The inputs of the two operators must be consistent, otherwise the behavior is undefined.

- Computation formulas:

  Dequantization stage, which converts the quantized inputs back to the high-precision floating-point domain:

  $$
  Q_{fp} = Q_{quant} \times q\_descale,\quad K_{fp} = K_{quant} \times k\_descale
  $$

  In the MLA scenario, V reuses the nope part of K (DV = 512): the head dim of K is 576, composed of the nope part (512) and the rope part (64). Only the nope part participates in the V computation, while the rope part is used only for $Q \cdot K^{T}$. Therefore the KV cache is stored once, V is not passed separately, and only one dequantization scale `k_descale` is needed.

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

  The FlashAttention algorithm computes the $Q_S \times KV_S$ attention matrix in tiles, avoiding materializing the full attention matrix and reducing memory complexity from $O(Q_S \cdot KV_S)$ to $O(tile_M \cdot tile_N)$, where $tile_M$ and $tile_N$ are the tile sizes along the Q direction and the KV direction respectively (see [§3 Basic blocks](#3-basic-blocks)).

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
| 0 | `A8C8_Q_HIF8_PER_TOKEN_HEAD_KV_HIF8_PER_TENSOR` | HIF8, per-token-head | HIF8, per-tensor | FLOAT32 | `op_kernel/arch35/quant_flash_mla_kernel.h` | arch35 |
| 1 | `A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR` | FP8_E4M3, per-token-head | FP8_E4M3, per-tensor | FLOAT32 | `op_kernel/arch35/quant_flash_mla_kernel.h` | arch35 |
| 2 | `MLA_INT8_FULLQUANT` | INT8, per-token-head (nope dim 512) | INT8, per-tensor (nope dim 512) | FLOAT | `op_kernel/arch22/quant_flash_mla_entry_arch22.h` | arch22 |

  The main text of this document follows arch35 (Ascend 950). The arch22 INT8 implementation differences are described in [§2.4](#24-kernel-side).

- Supported scope:

| Capability | Value | Description |
|:-----|:-----|:-----|
| `layout_q` | BSND, BNSD, TND (BSH additionally supported in the int8 scenario) | layout of the input Q |
| `layout_out` | BSND, BNSD, TND, NTD | layout of the output; must match `layout_q` |
| `layout_kv` | PA_BNBD, PA_BBND, PA_NZ | paged KV only; all three are PA layouts |
| `mask_mode` | 0 (NO_MASK), 3 (CAUSAL) | only these two modes are supported in the current version |
| `return_softmax_lse` | optional | outputs the log-sum-exp of each row |
| Quantized data types | HIF8, FP8_E4M3, INT8 | determined by `quant_mode` together with the product |

- Prerequisite: `quant_flash_mla_metadata` must be called before this operator to generate the metadata, which is then passed in. The metadata records the task split across AICore/AIVCore; in TND layouts or variable-length scenarios where `cu_seqlens_q`/`seqused_q` are passed, the metadata also carries the per-batch scheduling information.

## Quick Start

### 1. Build and install the custom package

`quant_flash_mla` and `quant_flash_mla_metadata` must be built together, because the tiling key of the main operator depends on the metadata encoding convention:

```bash
# Prerequisite: load the CANN environment
source ${CANN_DIR}/cann/set_env.sh

# Clean previous build artifacts (avoid stale results affecting incremental builds)
rm -rf ./build ./build_out

# Build (generates both the metadata operator and the main operator)
bash build.sh --pkg --soc=ascend950 --ops="quant_flash_mla,quant_flash_mla_metadata"

# Install
cd build_out
./cann-ops-transformer-*.run --install-path=${CANN_DIR}
```

### 2. Build and install the torch extension package

This step is required before using the torch API. Build the torch extension wheel at the repository root and install it:

```bash
# Prerequisite: load the CANN environment
source ${CANN_DIR}/cann/set_env.sh

# Clean the torch extension cache (~ is the current user home, and must belong to the user that installs and runs torch)
rm -rf ~/.cache/torch_extensions/*

# Build the torch extension wheel (package name cann_ops_transformer, wheel written to build_out/)
bash build.sh --torch_extension --soc=ascend950

# Install
python3 -m pip install build_out/*.whl --force-reinstall --no-deps
```

**Verification after installation**:

```bash
python3 -c "from cann_ops_transformer.ops import quant_flash_mla, quant_flash_mla_metadata; print('ok')"
```

### 3. API invocation

- **torch API** (function prototypes, parameter description and constraints of `quant_flash_mla_metadata` and `quant_flash_mla`): [torchapi_quant_flash_mla.md](./docs/torchapi_quant_flash_mla.md)

Invocation takes two steps: first call `quant_flash_mla_metadata` to generate the load-balanced metadata, then call the `quant_flash_mla` main operator. A complete Examples is available in `tests/pytest/common/qfmla_golden.py`, which is also the CPU reference implementation used for accuracy comparison.

The import path matches the installed package name:

```python
from cann_ops_transformer.ops import quant_flash_mla, quant_flash_mla_metadata
```

### 4. Run operator accuracy tests on the NPU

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

For how the cases are organized and the parameter matrix, see the [test guide](./tests/README.md). The expected results are generated by the CPU golden, with the comparison criteria `rtol=0.0078125`, `atol=0.0001` and `PctThd=99.5%`.

### 5. Performance tests

The performance cases are located in `tests/perf` and are driven by `run_perf.py`:

```bash
cd attention/quant_flash_mla/tests/perf
python3 run_perf.py
```

Collection results are parsed from `Task Duration(us)` in `op_summary_*.csv`, excluding the `quant_flash_mla_metadata` operator on the AICPU side. Case definitions are in `perf_cases.py`, and the parsing and statistics logic is in `perf_parser.py`.

### 6. Run tiling unit tests

UT cases are not built by default and must be enabled explicitly with `-u`. The op_host UTs cover both tiling and infershape cases:

```bash
# Build and run the op_host UTs
bash build.sh -u --ophost --soc=ascend950

# Build only, do not execute
bash build.sh -u --noexec --ophost --soc=ascend950
```

On success gtest prints `[  PASSED  ] n tests.`.

Case definitions:

| Case file | Scope |
|:---------|:---------|
| `tests/ut/op_host/arch35/test_quant_flash_mla_tiling.csv` | tiling cases for Ascend 950 |
| `tests/ut/op_host/arch35/test_quant_flash_mla_tiling.cpp` | tiling case entry for Ascend 950 |
| `tests/ut/op_host/arch35/test_quant_flash_mla_shape_tiling.cpp` | tiling cases related to shape deduction |
| `tests/ut/op_host/test_quant_flash_mla_shape_infershape.cpp` | inferShape cases |
| `tests/ut/op_host/test_quant_flash_mla_dtype_infershape.cpp` | inferDtype cases |

## Developer Guide

### 1. Basic concepts

#### 1.1 Quantization modes and dequantization granularity

- Quantized attention relies on two groups of dequantization coefficients: the coefficients of Q determine the numeric range of `Q·K^T`, and the coefficients of KV determine the numeric range of the output accumulation. In the MLA scenario K and V share the same cache, so only one set of coefficients, `k_descale`, is needed.
- **per-tensor**: one scale shared by the whole tensor, with shape (1,), used for the KV cache.
- **per-token-head**: one scale per (token, head), with shape such as (Q_T, Q_N), adapting to the dynamic range of each Q row.
- Granularity and type per mode: for HIF8 (0) and FP8_E4M3 (1), Q is per-token-head FLOAT32 and KV is per-tensor FLOAT32; for INT8 (2), Q is per-token-head and KV is per-tensor, the coefficients are FLOAT, and the rope part is passed separately as bfloat16.
- This operator **does not provide a `p_scale` input**: the P quantization coefficient is computed inside the kernel. The operator schema contains no such parameter, so passing it fails directly with `Unknown keyword argument 'p_scale'`.

#### 1.2 PagedAttention scenario and layout_kv values

- **PagedAttention**: stores the KV cache in paged blocks, indexing physical blocks through `block_table`. It avoids pre-allocating contiguous memory and supports dynamic growth and reuse, which is the common form for long-sequence decode scenarios in inference.
- Enabling: this operator **supports only the PA scenario**, so both `block_table` (INT32) and `cache_seqlens` (INT32) must be passed.
- `layout_kv` values and the corresponding KV shape:

| layout_kv | KV shape | Description |
|:----------|:---------|:-----|
| PA_BNBD (default) | (num_blocks, KV_N, block_size, D) | the block is (KV_N, block_size, D), same order as BNSD |
| PA_BBND | (num_blocks, block_size, KV_N, D) | the block is (block_size, KV_N, D), same order as BSND |
| PA_NZ | (num_blocks, KV_N, D/32, block_size, 32) | the block is in NZ format, with the D axis split into fractals of 32 elements |

- When `layout_kv` is a PA layout, `layout_q`/`layout_out` are unaffected and the three can be chosen independently.

#### 1.3 Variable-length sequences (TND)

- **TND layout**: concatenates the tokens of all sequences in the batch into one long sequence (total length Q_T), with shape (Q_T, Q_N, D), eliminating padding waste.
- Enabling: set `layout_q` to TND and pass `cu_seqlens_q` to describe the sequence boundaries; `layout_out` is TND or NTD.
- In the TND scenario, `max_seqlen_q` does not participate in the actual split (the boundaries follow `cu_seqlens_q`).

#### 1.4 cu_seqlens and seqused

- **cu_seqlens_q**: INT32, 1-D, shape (B+1,), giving the cumulative end of each sequence, used to restore sequence boundaries in the TND scenario.
- The caller must ensure the first element is 0 and the array is monotonically non-decreasing; the AICPU side validates this condition when generating the metadata and exits with an error otherwise.
- **seqused_q**: INT32, 1-D, shape (B,), giving the effective Q length of each batch, used to truncate redundant padding.
- The two cannot be passed at the same time; `cu_seqlens_q` is mandatory when `layout_q` is TND.

#### 1.5 mask (mask_mode and attn_mask)

- The **mask_mode** attribute selects the mask mode: 0 = full computation (no mask), 3 = causal (lower triangle).
- **attn_mask input**: an INT8 template matrix with the fixed shape (2048, 2048); the kernel extracts the required sub-block per tile, adapting to any Q_S and KV_S.

#### 1.6 LSE (softmax_lse)

- **LSE (Log-Sum-Exp)**: when `return_softmax_lse=True`, outputs the log denominator of the softmax of each row.
- Output shape: BSND/BNSD → (B, Q_N, Q_S); TND → (Q_N, Q_T); dtype is FLOAT32.
- In the FlashDecode scenario, the LSE is produced directly by the cross-split reduction in the FD stage.

#### 1.7 FlashDecode

- **FlashDecode**: an optimization for the decode stage, where Q_S is small and KV_S is long: the KV direction is split-K across multiple AIV cores for parallel computation, followed by a cross-core reduction.
- It has two stages: in the FA stage each split independently computes the local softmax max/sum and partial output (written to the workspace); in the FD stage the global max/sum is reduced across splits, the scale is recomputed, and the weighted sum yields the final output.
- FD is **always available** in this operator: the `IsFd` tiling key is always true, and whether FD tasks are actually produced is decided at runtime by the metadata scheduling result, so no user configuration is needed.

### 2. Code layering

#### 2.1 torch API layer

- Entry file: `torch_extension/quant_flash_mla.py`, which defines the torch operator prototypes, Meta implementations and PrivateUse1 backend implementations of `quant_flash_mla` and `quant_flash_mla_metadata`.
- Responsibilities: enum conversion (`QuantMode`/`MaskMode`), metadata buffer size estimation, and aclnn API invocation. The buffer size is estimated as `(aic_num + aiv_num) × METADATA_STRIDE × batch × num_heads` and aligned to 4096, where `aic_num`/`aiv_num` take the effective core counts of the current stream (supporting stream core control).
- C++ adaptation layer: `torch_extension/csrc/quant_flash_mla.cpp`, responsible for forwarding torch tensors to aclnn arguments, validating input dimensions and dtypes, and allocating output tensors.
- Graph mode adaptation: `torch_extension/graph_convert_quant_flash_mla.py`, which registers the operator for torchair graph mode.

#### 2.2 AICPU side (quant_flash_mla_metadata)

- Entry: `attention/quant_flash_mla_metadata/op_kernel_aicpu/quant_flash_mla_metadata_aicpu.cpp`, implementing the `Compute` dispatch and `ParamsInit` parameter parsing.
- Two generation paths: the arch35 8-bit main path (`BalanceSchedule` + `GenMetaData`) and the arch22 INT8 fully quantized path (`Arch22Schedule` + `GenMetaDataArch22`).
- Scheduling is based on `attention/common/op_kernel/load_balance/section_stream_k/`: a cost model splits the three-dimensional (bN2, gS1, s2) task space across cores and outputs each core's FA/FD task ranges and FD workspace index.
- The metadata output is a (2, row_size) INT32 tensor: the 16-word header records global information such as the section count, the FD flag, the block sizes and the core counts, followed by 16 words each for the FA and FD parts of every core, encoding the bN2/M/S2 ranges and the FD workspace index in order.

#### 2.3 Host side

- Operator registration and deduction: `op_host/quant_flash_mla_def.cpp`, `op_host/quant_flash_mla_infershape.cpp`.
- Parameter validation: `op_host/checkers/` implements the checks grouped by feature; `QfmlaChecker` aggregates the groups and invokes them in four stages: `CheckSinglePara` (single-parameter type and value), `CheckParaExistence` (required and mutually exclusive parameters), `CheckMultiPara` (cross-parameter combinations) and `CheckFeature` (feature switches and scenario adaptation). The groups are:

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
- Tiling implementations are organized by architecture: `op_host/arch35/quant_flash_mla_tiling_arch35.cpp` and `op_host/arch22/quant_flash_mla_tiling_arch22.cpp`.

#### 2.4 Kernel side

- The entry is split by architecture: `op_kernel/arch35/quant_flash_mla_kernel.h` corresponds to the two 8-bit modes (HIF8/FP8_E4M3) on Ascend 950 (distinguished by the `QuantMode` parameter within the same template), and `op_kernel/arch22/quant_flash_mla_entry_arch22.h` corresponds to the INT8 fully quantized mode on Atlas A2/A3.
- Each kernel file contains only the scheduling framework and task dispatch; the actual computation is delegated to three block types:
  - `quant_flash_mla_block_cube.h`: the matrix multiplications of bmm1 (QK^T) and bmm2 (PV), including the L1 buffer partitioning.
  - `quant_flash_mla_block_vec.h`: softmax, P quantization, LSE computation and output type conversion.
  - `quant_flash_mla_block_vec_flashdecode.h`: the cross-split reduction of the FD stage.
- The arch22 INT8 mode reuses the IFA scheduling and computation components (`op_kernel/arch22/qfmla_ifa_*`), and maintains `quant_flash_mla_entry_arch22.h` separately as the entry.

#### 2.5 Layer relationships

torch API → aclnn → Host tiling (selects the tilingKey and block sizes) → metadata (AICPU splits the work per core according to the block sizes) → kernel (the template instantiated by the tilingKey, where each core reads and executes its own task range).

The metadata and the main operator are coupled through: `tile_M`, `tile_N`, `aicNum`/`aivNum`, the section count and the FD flag. Any inconsistency causes mismatched task ranges.

### 3. Basic blocks

- **tile_M**: the tile size along the Q direction (Q_S), currently 64 (`Config_S1Aligned64_S2Aligned256_DAligned576_DVAligned512`).
- **tile_N**: the tile size along the KV direction (KV_S), currently 256.
- **D blocking**: the head dim is aligned to 576, i.e. the nope part of 512 plus the rope part of 64.
- **DV blocking**: the head dim of V is aligned to 512; D and DV differ for this operator.
- These block sizes are determined in the Host tiling and written into the metadata header; both the kernel and the metadata follow them.

### 4. Load balancing (SectionStreamK)

- **Task granularity**: a computation task is represented by the triple (bN2, gS1, s2) (field names follow the code): bN2 is the flattened batch × KV_N index, gS1 is the flattened Q_S × g index, and s2 is the block index along the KV direction.
- **Cost model**: the cost is accumulated by the block cost function of (tile_M, tile_N), and depends on the number of blocks and the softmax properties.
- **Partition strategy**: enumerate candidate core counts, run a greedy assignment for each candidate, and choose the one minimizing the maximum per-core cost.
- **FD gating**: FD is always available in this operator, and whether the split actually happens is decided by the scheduling result.
- Output: the bN2/M/S2 ranges and the start of the FD workspace index for each core, written into the corresponding section of row 0 of the metadata.

### 5. TilingKey

There are 6 template dimensions, defined in `op_kernel/arch35/quant_flash_mla_template_tiling_key.h`:

| Dimension | Width | Values | Description |
|:-----|:-----|:-----|:-----|
| `InOutLayoutType` | uint8 | TND_TND, TND_NTD, BSND_BSND, BNSD_BNSD | input and output layout combination |
| `Config` | uint10 | S1Aligned64_S2Aligned256_DAligned576_DVAligned512 | basic block alignment combination |
| `QuantMode` | uint5 | HIF8, FP8_E4M3 | 8-bit quantization mode (arch35 values) |
| `HasAttenMask` | bool | true, false | whether a mask is carried |
| `KvLayoutType` | uint2 | PA_BBND, PA_BNBD, PA_NZ | KV layout |
| `IsFd` | bool | true | FD is always available in this operator, so only true is registered |

On arch35 the `ASCENDC_TPL_SEL` of these six dimensions expands into the concrete kernel instances, and `QuantFlashMlaTilingData` is bound together through `ASCENDC_TPL_TILING_STRUCT_SEL`. The arch22 INT8 template expands over four template parameters: `quantMode`, `inOutLayout`, `kvLayout` and `hasAttenMask` (see `op_kernel/arch22/quant_flash_mla_template_tiling_key_arch22.h`).

### 6. Kernel entry and template scope

- The entry template is `template <typename CubeBlockType, typename VecFaBlockType, typename VecFdBlockType> class QuantFlashMlaKernelFp8`, where the three block types correspond to the cube computation, the FA vector computation and the FD reduction respectively.
- Different quantization modes are distinguished by the block template instantiations, while the scheduling framework and task dispatch logic share the same kernel skeleton.
- Whether FD actually produces tasks is decided by the metadata at runtime, and the templates are always instantiated in a form where FD is available.

### 7. Kernel layer: scheduling framework

- Each core reads its own task range from the metadata and then dispatches tasks in (bN2, gS1, s2) order; within a task the computation loops along the s2 direction, accumulating the local max/sum/output.
- UB and L1 buffer reuse across tasks is handled by the buffer manager, which only resets state between tasks without reallocating.
- Multi-core synchronization is performed through `SyncAll`, which appears before and after the FD reduction and after zeroing the output in the `needInitOutput` scenario.
- Code location: the `FlashAttention`/`FlashDecode` member functions and the `ExecuteTask` dispatch logic in `op_kernel/arch35/quant_flash_mla_kernel.h`.

### 8. block cube layer

- bmm1: computes QK^T in (tile_M, tile_N) tiles, moving K per tile from GM/L1, writing the result from L0C to L1 for the vector side.
- bmm2: computes PV in (tile_M, DV) tiles; P is quantized by the vector side and written to L1, and V (sharing the cache with K) is moved per tile.
- Code location: `op_kernel/arch35/quant_flash_mla_block_cube.h`.

### 9. block vector layer

- softmax: computes max and sum per row and outputs the normalization factor and the LSE.
- P quantization: quantizes the FP32 probabilities to FP8/HIF8 using the quantization coefficient computed inside the kernel, and writes them back to L1 for bmm2.
- Output conversion: converts the accumulation result according to `out_dtype` and writes it back to GM.
- Code location: `op_kernel/arch35/quant_flash_mla_block_vec.h`.

### 10. FD block

- The FD stage reads the local max/sum and partial outputs written to the workspace by the FA stage, reduces them along the split dimension to the global max/sum, and after recomputing the scale performs the weighted sum.
- The reduction order is per core and corresponds one-to-one with the FD indices recorded in the metadata.
- The LSE is produced here as well: when `return_softmax_lse=True`, the LSE is computed directly from the global max/sum.
- The UB layout of this stage is organized in hard-coded absolute offsets, ending at 261120 B; the addresses of resident tables such as the vselr index table are pinned outside the FD workspace by `static_assert`, so any change to the UB layout must be checked against them.
- Code location: `op_kernel/arch35/quant_flash_mla_block_vec_flashdecode.h`.

### 11. common layer

- `op_kernel/arch35/quant_flash_mla_common_def.h`: the layout enums, block size template enums, the `ConfigValue` mapping and the supplementary `ASCENDC_TPL` width definitions, shared between Host and Kernel.
- `op_kernel/arch35/quant_flash_mla_tiling_data.h`: the tiling structure and the 16-word-per-core metadata encoding constants (`QFMLA_HEAD_*`, `QFMLA_FA_*`, `QFMLA_FD_*`).
- `op_kernel/arch35/quant_flash_mla_template_tiling_key.h`: template parameter declarations and combination selection.
- `op_kernel/arch35/quant_flash_mla_public_def.h`: common types and constants.
- `op_kernel/arch35/memory_copy_arch35_quant_flash_mla.h`: the GM to UB/L1 movement wrappers, including the address computation for PA layouts.

### 12. Suggestions for contributors

- **Where to start reading**: `op_host/quant_flash_mla_def.cpp` → `op_host/checkers/` → `op_host/arch35/quant_flash_mla_tiling_arch35.cpp` → `op_kernel/arch35/quant_flash_mla_kernel.h` → `op_kernel/arch35/quant_flash_mla_block_cube.h`/`quant_flash_mla_block_vec.h`.
- **Changing the API**: after adding or removing parameters in `quant_flash_mla_def.cpp`, update `checkers/`, `op_host/quant_flash_mla_infershape.cpp`, the torch extension (`torch_extension/quant_flash_mla.py` and `torch_extension/csrc/quant_flash_mla.cpp`) and the API document accordingly. The inputs of the main operator and of `quant_flash_mla_metadata` must be consistent, so the metadata prototype and parameter parsing must be updated as well.
- **Changing the splitting strategy**: `attention/common/op_kernel/load_balance/section_stream_k/` (shared by the main operator and the metadata, and they must stay consistent); the scheduling entry on the metadata side is `BalanceSchedule` and `GenMetaData`.
- **Changing the kernel computation**: first confirm the template scope in `op_kernel/arch35/quant_flash_mla_template_tiling_key.h`; the AIC side focuses on `quant_flash_mla_block_cube.h`, the AIV side on `quant_flash_mla_block_vec.h`, and the FD reduction on `quant_flash_mla_block_vec_flashdecode.h`.
- **Adding tests**: add tiling cases to `tests/ut/op_host/arch35/test_quant_flash_mla_tiling.csv`, and e2e cases to `tests/pytest/qfmla_paramset_func_rdv.py` and `tests/pytest/qfmla_paramset_debug.py`.
- **Notes**: there are no standalone kernel UTs, so real-device verification relies on the pytests; when changing the 16-word-per-core metadata encoding, stay in sync with the kernel-side parsing, taking the index constants in `op_kernel/arch35/quant_flash_mla_tiling_data.h` as the source of truth; the value validation of tensor inputs such as `cu_seqlens_q`/`cache_seqlens` is done on the AICPU side, and host tiling does not validate values; the FD-stage UB workspace is laid out in absolute offsets, so any change to the UB allocation must also update the offset constants in `quant_flash_mla_block_vec_flashdecode.h` and the `static_assert` guards in `quant_flash_mla_block_vec.h`.

## References

- [torchapi API document](./docs/torchapi_quant_flash_mla.md): function prototypes, enum description, parameter description, return values, constraints and Exampless
- [Test guide](./tests/README.md): organization, parameter matrix and execution commands of the TTK E2E tests and pytest tests
- Companion operator: `quant_flash_mla_metadata` (core scheduling and metadata encoding)
- Common load balancing component: `attention/common/op_kernel/load_balance/section_stream_k/`
