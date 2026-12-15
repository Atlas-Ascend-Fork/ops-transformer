# quant_mla_prolog TTK

The assets directory contains the TTK end-to-end test resources for this operator: test cases, API adapters, input preparation, CPU Golden references, precision comparison, and graph execution support.

Use the E2E mode of [ops-test-kit](https://gitcode.com/cann/ops-test-kit) to test the public `quant_mla_prolog` operator in this repository.
TTK calls `torch.ops.cann_ops_transformer.quant_mla_prolog`. The operator updates `kv_cache` in place. The eight L2 comparison slots are `q`, `descale_q`, `qr`, `descale_qr`, written KV, written KR, KV group descales and the storage guard, in that order.

| Weight quantization | `w_qr_quant_mode` | Supported `qkv_quant_mode` values |
| --- | --- | --- |
| MXFP8 | 1 | 0, 1, 2 |
| HiF8 | 2 | 0, 3 |
| HiF4 | 3 | 0, 2 |

## Source location

Install the Torch extension wheel built from the checkout under test. `quant_mla_ttk_ops.py` uses the installed operator to select the DSL implementation for the input device.

After setting `ASSETS` and `PYTHONPATH` as described below, check the resolved source path:

```bash
python3 -c "import quant_mla_ttk_ops as adapter; print(adapter._resolve_sample_file())"
```

## Directory structure

The tree below lists documentation and implementation files. CSV files in the same directory provide the test cases.

```text
attention/quant_mla_prolog/tests/assets/
├── quant_mla_ttk_ops.py  # Public API adapter and source loader
├── spec.py  # TTK plugin and hook registration
├── impl/
│   ├── audit.py  # Contract checks and input restoration before timing
│   ├── audit_reference.py  # Contract check reference helpers
│   ├── compare.py  # Precision comparison, acceptance, and reporting
│   ├── eager_compat.py  # Support for TTK versions without an eager output hook
│   ├── golden.py  # CPU Golden input and output adapter
│   ├── golden_reference.py  # Access to ordinary and high-precision references
│   ├── graph.py  # ACLGraph execution entry
│   ├── inputs.py  # Input preparation after generation
│   ├── npu_preprocess.py  # Device preprocessing before timing and capture
│   ├── pytest_reference.py  # Independent numeric references and acceptance rules
│   ├── quant_l2_reference.py  # Mathematical Golden and torch peer for L2
│   ├── quant_l2_views.py  # Device numerical views, HiF8 codes and storage guard
│   └── transport.py  # Data carriers and storage-layout transport
├── README.md
└── README_en.md
```

## Environment setup

Prepare Python, PyTorch, torch_npu, and cannbotdsl versions compatible with the device and CANN installation.
PyTorch must support the floating-point data types used by the test cases. If using a virtual environment, activate your own environment first.

Replace the placeholder paths with paths on your machine:

```bash
export CANN_ROOT="/path/to/cann"
export DSL_REPO="/path/to/ops-transformer"
export TTK_REPO="/path/to/ops-test-kit"
source "$CANN_ROOT/set_env.sh"

export ASSETS="$DSL_REPO/attention/quant_mla_prolog/tests/assets"
export PYTHONPATH="$ASSETS:$TTK_REPO${PYTHONPATH:+:$PYTHONPATH}"

cd "$TTK_REPO"
python3 -m pip install -r requirements.txt
python3 -m ttk info
```

The cases use E8M0 and HiFloat8 semantic data types. Install `en-dtypes` to provide the corresponding NumPy data types:

```bash
python3 -m pip install "en-dtypes>=0.0.4"
```

Set `CANNBOTDSL_CACHE_DIR` to reuse the compilation cache:

```bash
export CANNBOTDSL_CACHE_DIR="$HOME/.cache/cannbotdsl_compile"
```

Execution can include compilation when neither an installed Native artifact nor a compilation cache entry matches.

## Running tests

Run the commands below from the ops-test-kit repository root, using the environment variables defined above.
For L2 comparisons, configure the Torch XPU service in `remote.endpoints` in `ttk.conf.yaml`, or pass `--config "$TTK_CONFIG" --provider torch`. Both ends need the same plugin and low-precision data types.

### Validate cases

Check CSV and API declarations without device computation:

```bash
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --validate
```

### Redline cases

`quant_mla_prolog_redline.csv` contains 25 cases. TTK's `--ti` uses zero-based data row indices, excludes the header, and includes both endpoints. Check the indices again if you reorder the cases.

| Cases | Filter | Supported devices |
| --- | --- | --- |
| 15 MXFP8 and 4 HiF8 cases | `--ti=0-18` | Ascend 950PR, 950DT and 960DT |
| 6 HiF4 cases | `--ti=19-24` | Ascend 960DT only |

On Ascend 950PR/950DT, specify `--ti=0-18` to exclude HiF4 cases. On Ascend 960DT, run the following command to select only the six HiF4 cases.

```bash
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog_redline.csv" \
    --plugin "$ASSETS" --ti=19-24 --devices 0 --run 1 --warmup false \
    -o quant_mla_prolog_hif4_redline_result.csv
```

### Eager mode

```bash
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --devices 0 --run 1 --warmup false \
    -o quant_mla_prolog_result.csv
```

### ACLGraph mode

Add `--aclgraph` to execute `impl/graph.py::QuantMlaPrologNumericalGraph` through the `npugraph_ex` backend of `torch.compile`.
By default, both eager and graph branches run with the same L2 comparison criteria.

```bash
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --devices 0 --aclgraph --run 1 --warmup false \
    -o quant_mla_prolog_aclgraph_result.csv
```

To run only the graph branch, append `--eager=false` to the command above.

### Disable Golden

`--golden-mode Disable` skips Golden generation and precision comparison and can be used to observe device execution.
Successful execution does not establish precision correctness; the precision status is `SKIP`.

```bash
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --devices 0 --golden-mode Disable --run 1 --warmup false \
    -o quant_mla_prolog_execution_result.csv
```

This option can also be combined with `--aclgraph`.

### Select devices

Use `--devices` to specify the TTK device allowlist. For example, `--devices 1` selects device 1.
`--device` specifies the number of devices, not a device ID.

Other useful options:

- `-t <case_name>`: filter cases by name.
- `--seed 42`: fix the random input seed.
- `--dump-on-fail`: save inputs, outputs, and Golden data on failure.

## Reuse saved inputs and Golden data

Generate and save data first, then load it with the same CSV to avoid regenerating inputs and recomputing the CPU Golden.
`MANUAL_DATA` below must refer to a directory dedicated to the current case set.

```bash
export MANUAL_DATA="$PWD/manual_data/quant_mla_prolog"

# Prepare data without device execution
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --no-prof --manual-data-dirs "$MANUAL_DATA" \
    --dump in,golden,xpu --dump-format pt

# Load data and execute on the device
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --manual-data-dirs "$MANUAL_DATA" --devices 0 \
    -o quant_mla_prolog_manual_result.csv
```

Keep the default `--golden-mode Enable` when loading data. Do not combine this workflow with `--validate` or `--cpu`.
Specify a single output directory for data preparation. When loading, the CSV shapes and data types are checked against the saved files.
Loading saved data does not run the input customization hook; random seeds and generation parameters do not change the saved inputs.
Use a new data directory after changing the case input definitions or reference computation.

## Precision criteria

For HiF4 with `return_qr=True`, the L2 plugin checks the following two slots. Slot numbers start at 0. With `return_qr=False`, the plugin skips both empty slots.

- Slot 2 (`qr`) unpacks each byte into two signed HiF4 results, low nibble first. The plugin maps the results to comparison codes and applies TTK's HiFloat8 `requant` criterion without requantizing QR to HiFloat8.
- Slot 3 (`descale_qr`) compares dequantized QR values. The NPU and XPU paths each decode their own QR and scale bit patterns in FP32 and cast the result to BF16. The plugin compares both results with the high-precision FP32 CPU reference using three-way `cross_check/L2`. It does not score the scale bit patterns in the FP32 carrier separately.

The plugin uses `requant` for HiF8 Q (`qkv_quant_mode=3`), `binary_equal` for the storage guard and `cross_check/L2` for other nonempty numerical outputs.

In the high-precision CPU Golden path, MXFP8 and HiF8 use FP64 for projections and normalization. HiF4 uses FP32 for the QA and QB projections and for normalization. Its KVA projection accumulates in FP64 and converts the result back to FP32.

## MXFP8 and HiF8 raw output criteria (`--plugin "$ASSETS/../abi"`)

`impl/compare.py` calls `compare_for_acceptance` in `impl/pytest_reference.py` to organize two-way comparison, three-way comparison, and acceptance decisions.
The `descale_qr` criteria use E8M0 raw codes or FP32 scales according to the weight quantization mode.

The numeric decision log records each item, whether it passed, whether it contributes to the final decision, and the acceptance route.
A failed diagnostic item does not necessarily reject the output. Every acceptance item that contributes to the final decision must pass.

| Output | Criterion |
|---|---|
| Q | Modes 0 and 1: BF16 mixed-error criteria; mode 2: E4M3FN code distance; mode 3: HiFloat8 reference before quantization |
| descale_q | FP32 scale mixed-error criteria; verify an empty output when disabled |
| QR | E4M3FN or HiFloat8 criteria according to the weight quantization mode; verify an empty output when disabled |
| descale_qr | MXFP8: E8M0 raw codes; HiFloat8: FP32 scale criteria |
| kv_cache | Compare updated regions using valid indices; mode 1 checks KV, KR, and descale separately; compare untouched logical regions byte for byte |

Shapes and data types must satisfy the output contract. Missing comparison context, comparison errors, and unverified results do not establish a precision pass.
The match rate displayed by TTK and the final acceptance status are recorded separately. A two-way match rate is not a three-way acceptance result.
`--compare close` does not replace the acceptance rules implemented by the plugin.
