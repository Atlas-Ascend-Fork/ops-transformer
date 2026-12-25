# mla_prolog_v4 TTK

The assets directory contains the TTK end-to-end test resources for this operator: test cases, API adapters, input preparation, CPU Golden references, precision comparison, and graph execution support.

Use the E2E mode of [ops-test-kit](https://gitcode.com/cann/ops-test-kit) to test the public `mla_prolog_v2` operator in this repository. Supports unquantized weights, with `qkv_quant_mode` values 0, 1, 2, and 3.
The operator returns `q`, `descale_q` and `qr` and updates `kv_cache` in place. TTK compares these three outputs and the full cache in mode 0. In modes 1–3 the six slots are `q`, `descale_q`, `qr`, written CKV, written KR and group descales, in that order. See [Precision criteria](#precision-criteria).

Supported platforms are Ascend 950PR/950DTand Ascend 960DT. The build targets are `ascend950` and `ascend960dt`, respectively.

## Source location

Both CSV files use `api_name` `torch.ops.cann_ops_transformer.mla_prolog_v2` and `inplace_input_indexes` `(7,)`. The installed `cann_ops_transformer` package uses `torch_extension` to select the `arch35` or `arch92` implementation for the NPU.

After setting `ASSETS` and `PYTHONPATH` as described below, check the resolved source path:

```bash
python3 -c "import mla_prolog_v4_ttk_ops as adapter; print(adapter._load_under_test().__file__)"
```

## Directory structure

The tree below lists documentation and implementation files. CSV files in the same directory provide the test cases.

```text
attention/mla_prolog_v4/tests/assets/
├── mla_prolog_v4_ttk_ops.py  # Argument validation and tensor conversion
├── spec.py  # TTK plugin and hook registration
├── impl/
│   ├── audit.py  # Contract checks and input restoration before timing
│   ├── audit_reference.py  # Contract check reference helpers
│   ├── eager_compat.py  # Support for TTK versions without eager_outputs
│   ├── golden.py  # CPU Golden input and output adapter
│   ├── golden_reference.py  # Access to ordinary and high-precision references
│   ├── graph.py  # ACLGraph execution entry
│   ├── inputs.py  # Input preparation after generation
│   ├── l2_views.py  # L2 comparison outputs
│   ├── npu_preprocess.py  # Device preprocessing before timing and capture
│   ├── numerics.py  # Numerical helpers
│   ├── reference.py  # Independent numeric references and acceptance rules
│   ├── transport.py  # Data carriers and storage-layout transport
│   └── xpu_reference.py  # XPU reference computation
├── README.md
└── README_en.md
```

## Environment setup

Prepare Python, PyTorch, torch_npu, and cannbotdsl versions compatible with the device and CANN installation.
PyTorch must support the floating-point data types used by the test cases. If using a virtual environment, activate your own environment first.
Install the `cann_ops_transformer` package under test on the NPU host. For three-way comparisons, use matching versions of ops-test-kit and `tests/assets` on the NPU and XPU hosts. Install PyTorch, `ml-dtypes` and `en-dtypes` on both.

Replace the placeholder paths with paths on your machine:

```bash
export CANN_ROOT="/path/to/cann"
export DSL_REPO="/path/to/ops-transformer"
export TTK_REPO="/path/to/ops-test-kit"
source "$CANN_ROOT/set_env.sh"

export ASSETS="$DSL_REPO/attention/mla_prolog_v4/tests/assets"
export PYTHONPATH="$ASSETS:$TTK_REPO${PYTHONPATH:+:$PYTHONPATH}"

cd "$TTK_REPO"
python3 -m pip install -r requirements.txt
python3 -m ttk info
```

Set `CANNBOTDSL_CACHE_DIR` to reuse the compilation cache:

```bash
export CANNBOTDSL_CACHE_DIR="$HOME/.cache/cannbotdsl_compile"
```

Execution can include compilation when neither an installed Native artifact nor a compilation cache entry matches.

Online L2 comparisons require an XPU service. For a remote CPU, set `ASSETS` and `TTK_REPO` to local paths on the XPU host and `XPU_HOST` to its address reachable from the NPU host. Run the following on the XPU host.

```bash
export PYTHONPATH="$ASSETS:$TTK_REPO${PYTHONPATH:+:$PYTHONPATH}"
python3 -m ttk.remote.server.xpu_server --bind "$XPU_HOST" --port 9090 --devices cpu
```

On the NPU host, set `TTK_CONFIG` to the path of the following configuration file. Replace `xpu-host` with the XPU address.

```yaml
remote:
  endpoints:
    - host: xpu-host
      port: 9090
```

## Running tests

Run the commands below from the ops-test-kit repository root, using the environment variables defined above.
Online L2 comparisons use CPU Golden and the remote `torch` reference. Keep the default TTK criteria for each output.

### Validate cases

Check CSV and API declarations without device computation:

```bash
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --plugin "$ASSETS" --validate
```

### Eager mode

```bash
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --config "$TTK_CONFIG" --provider torch \
    --plugin "$ASSETS" --devices 0 --run 1 --warmup false \
    -o mla_prolog_v4_result.csv
```

### ACLGraph mode

Add `--aclgraph` to execute `impl/graph.py::MlaPrologV4NumericalGraph` through the `npugraph_ex` backend of `torch.compile`.
By default, both eager and graph branches run, and each is evaluated using CPU Golden and the XPU reference.

```bash
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --config "$TTK_CONFIG" --provider torch \
    --plugin "$ASSETS" --devices 0 --aclgraph --run 1 --warmup false \
    -o mla_prolog_v4_aclgraph_result.csv
```

To run only the graph branch, append `--eager=false` to the command above.

### Disable Golden

`--golden-mode Disable` skips Golden generation and precision comparison and can be used to observe device execution.
Successful execution does not establish precision correctness; the precision status is `SKIP`.

```bash
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --plugin "$ASSETS" --devices 0 --golden-mode Disable --run 1 --warmup false \
    -o mla_prolog_v4_execution_result.csv
```

This option can also be combined with `--aclgraph`. To profile the operator on Ascend 960DT without the extra L2 comparisons, keep `tests/abi` alongside `tests/assets` and use `--plugin "$ASSETS/../abi"` with `--golden-mode Disable`.

### Select devices

Use `--devices` to specify the TTK device allowlist. For example, `--devices 1` selects device 1.
`--device` specifies the number of devices, not a device ID.

Other useful options:

- `-t <case_name>`: filter cases by name.
- `--seed 42`: fix the random input seed.
- `--dump-on-fail`: save inputs, outputs, and Golden data on failure.

To retest Ascend 960DT redline cases, pass `"$ASSETS/mla_prolog_v4_redline.csv"` to `-i`. Add `--ti=1,9` for the mode 2 cases `…000002` and `…000008_stride_nc_gap_64elem` or `--ti=6,11` for the two HiF8 Q cases. Use the original seed to reproduce the inputs.

## Dump XPU outputs

Start the XPU service as described above. On the NPU host, run the following command to perform online L2 comparisons and save the XPU outputs. Add `--aclgraph` to also test graph execution.

```bash
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --config "$TTK_CONFIG" --provider torch --plugin "$ASSETS" \
    --devices 0 --run 1 --warmup false --seed 42 \
    --dump xpu --dump-format bin -o mla_prolog_v4_xpu_result.csv
```

TTK saves each comparison slot as `dump/<case_directory>/xpu_torch_<slot>_<dtype>_shape_<dims>.bin`. For example, mode 2 saves dequantized FP32 Q as a file such as `xpu_torch_0_float32_shape_2x1x576.bin`. Keep the dtype and shape in each filename for replay.

The default `dump` directory is under the TTK run directory. Set `NPU_DUMP_PATH` to override it. Use `--dump full` to save inputs, NPU outputs, Golden and XPU outputs together.

## Reuse saved inputs, Golden and XPU outputs

Generate and save data first, then load it with the same CSV to avoid regenerating inputs and recomputing the CPU Golden.
`MANUAL_DATA` below must refer to a directory dedicated to the current case set.

```bash
export MANUAL_DATA="$PWD/manual_data/mla_prolog_v4"

# Collect remote XPU outputs and skip local NPU execution
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --config "$TTK_CONFIG" --provider torch \
    --plugin "$ASSETS" --seed 42 --no-prof --manual-data-dirs "$MANUAL_DATA" \
    --dump in,golden,xpu --dump-format bin

# Load data and execute on the device
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --plugin "$ASSETS" --manual-data-dirs "$MANUAL_DATA" --devices 0 \
    -o mla_prolog_v4_manual_result.csv
```

With matching saved inputs and Golden data, replace `--dump in,golden,xpu` in the preparation command with `--dump xpu` to refresh only XPU outputs. Regenerate older seven-slot datasets and mode 3 datasets containing decoded floating-point CKV and KR. Use matching plugins on both hosts and a fresh directory when upgrading. Mode 3 Golden filenames for slots 0, 3 and 4 should contain `hifloat8`. The arch92 MIX64 plugin returns `None` for these three `requant` slots on the XPU, so they have no XPU files. The six positions are preserved. Slot 1 holds `descale_q`, slot 2 holds optional QR and slot 5 is empty.

Keep the default `--golden-mode Enable` when loading data. Do not combine this workflow with `--validate` or `--backend cpu`.
Specify a single output directory for data preparation. When loading, the CSV shapes and data types are checked against the saved files.
Loading saved data does not run the input customization hook; random seeds and generation parameters do not change the saved inputs.
Use a new data directory after changing the case input definitions or reference computation.

## Precision criteria

`spec.py` selects `cross_check/L2` for nonempty BF16 and FP32 outputs. TTK compares the NPU and XPU errors against CPU Golden. When testing ascend950 with a CPU XPU, the XPU reference updates the FP32 accumulator every 16 terms along the reduction dimension for QA and KVA.

On arch92 with 64 MIX pairs, the CPU XPU plans split-K from the full token count for mode 0 WKVA and mode 3 WQA. It updates the FP32 accumulator every 16 terms, merges the partitions, rounds to BF16 and reduces RMSNorm in groups of 64. If finite inputs overflow before normalization, it replays the affected rows with power-of-two scaling and adjusts epsilon accordingly. Mode 3 computes `descale_q` from the global peak in a single pass and skips HiF8 encoding and cache computation. All four modes use `MLA_PROLOG_CPU_THREADS` (default 8), disable CPU autocast and preserve subnormals. The plugin restores the caller's settings on exit.

On a CPU-only host, add `--platform Ascend960DT --core-limit 64,64` to the `--no-prof` preparation command for this target. Check that TTK selects `MlaPrologV2Arch92Mix64Spec`. Update the plugin on both hosts and restart the XPU service. Generate inputs, Golden and XPU results in a fresh directory for each seed.

| Output | Criterion |
|---|---|
| Q | Compare BF16 in modes 0 and 1. In mode 2, convert E4M3FN to FP32, multiply by the per-token, per-head `descale_q` and apply `cross_check/L2`. In mode 3, TTK selects `requant` automatically for `hifloat8`. At most 0.1% of signed codes may differ from Golden by more than 1. |
| descale_q | Compare as FP32 when nonempty. |
| QR | Compare as BF16 when nonempty. |
| kv_cache | Compare the full cache in mode 0. Modes 1–3 compare written CKV, written KR and group descales (nonempty only in mode 1). Mode 2 uses `cross_check/L2` on decoded FP32 CKV and KR. Mode 3 keeps the HiFloat8 codes for CKV and KR (slots 3 and 4) and applies the same `requant` criterion as Q to each slot separately. |

Shapes and data types must satisfy the output contract. Missing comparison context, comparison errors, and unverified results do not establish a precision pass.
In mode 2, divide decoded cache values by `quant_scale_kv`. For a zero scale, compare the decoded values directly with zero. In mode 3, Golden computes CKV and KR at ordinary precision, multiplies by `quant_scale_kv` and encodes the results as HiFloat8 for code comparison. Rows with negative indices use the zero code. In both modes the test plugin checks finiteness before timing and graph capture, allowing zero and negative values. The host side of the operator checks only the tensor metadata.

Check `standard`, `level` and `pass` for nonempty L2 slots in `*_compare_detail.csv`. Check `precision_metrics` in the main report for `requant` results. Use `--plugin "$ASSETS"` and omit the global `--compare` override to retain the per-slot criteria. The separate `tests/abi` plugin supports raw output regression and profiling.
