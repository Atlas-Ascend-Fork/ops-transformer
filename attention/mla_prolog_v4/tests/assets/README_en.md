# mla_prolog_v4 TTK

The assets directory contains the TTK end-to-end test resources for this operator: test cases, API adapters, input preparation, CPU Golden references, precision comparison, and graph execution support.

Use the E2E mode of [ops-test-kit](https://gitcode.com/cann/ops-test-kit) to test the public `mla_prolog_v2` operator in this repository. Supports unquantized weights, with `qkv_quant_mode` values 0, 1, 2, and 3.
The operator returns `q`, `descale_q` and `qr` and updates `kv_cache` in place. TTK compares these three outputs and the full cache in mode 0, and seven plugin outputs in modes 1–3. See [Precision criteria](#precision-criteria).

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
│   ├── pytest_reference.py  # Independent numeric references and acceptance rules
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

## Reuse saved inputs and Golden data

Generate and save data first, then load it with the same CSV to avoid regenerating inputs and recomputing the CPU Golden.
`MANUAL_DATA` below must refer to a directory dedicated to the current case set.

```bash
export MANUAL_DATA="$PWD/manual_data/mla_prolog_v4"

# Prepare data without device execution
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --config "$TTK_CONFIG" --provider torch \
    --plugin "$ASSETS" --no-prof --manual-data-dirs "$MANUAL_DATA" \
    --dump in,golden,xpu --dump-format pt

# Load data and execute on the device
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --plugin "$ASSETS" --manual-data-dirs "$MANUAL_DATA" --devices 0 \
    -o mla_prolog_v4_manual_result.csv
```

Keep the default `--golden-mode Enable` when loading data. Do not combine this workflow with `--validate` or `--backend cpu`.
Specify a single output directory for data preparation. When loading, the CSV shapes and data types are checked against the saved files.
Loading saved data does not run the input customization hook; random seeds and generation parameters do not change the saved inputs.
Use a new data directory after changing the case input definitions or reference computation.

## Precision criteria

`spec.py` selects `cross_check/L2` for nonempty BF16 and FP32 outputs. TTK compares the NPU and XPU errors against CPU Golden. Only when testing ascend950 with a CPU XPU does the XPU reference update the FP32 accumulator every 16 terms along the reduction dimension for QA and KVA.

| Output | Criterion |
|---|---|
| Q | Compare BF16 in modes 0 and 1. In mode 2, dequantize using the per-token, per-head descale. In mode 3, `requant` compares signed HiF8 codes from the NPU and Golden. At most 0.1% may differ by more than 1. |
| descale_q | Compare as FP32 when nonempty. |
| QR | Compare as BF16 when nonempty. |
| kv_cache | Compare the full cache in mode 0. Modes 1–3 use four slots for written CKV, written KR, group descales (nonempty only in mode 1), and a storage guard. The guard checks untouched regions and page gaps byte for byte. TTK compares the guard using `binary_equal`. |

Shapes and data types must satisfy the output contract. Missing comparison context, comparison errors, and unverified results do not establish a precision pass.
In modes 2 and 3, divide decoded cache values by `quant_scale_kv`. For a zero scale, compare the decoded values directly with zero. The test plugin checks finiteness before timing and graph capture, allowing zero and negative values. The host side of the operator checks only the tensor metadata.

Check `standard`, `level` and `pass` for nonempty L2 slots in `*_compare_detail.csv`. Check `precision_metrics` in the main report for `requant` and `binary_equal` results.
