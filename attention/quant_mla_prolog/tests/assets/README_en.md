# quant_mla_prolog TTK

The assets directory contains the TTK end-to-end test resources for this operator: test cases, API adapters, input preparation, CPU Golden references, precision comparison, and graph execution support.

Use the E2E mode of [ops-test-kit](https://gitcode.com/cann/ops-test-kit) to test the public `quant_mla_prolog` operator in this repository.
TTK calls `torch.ops.cann_ops_transformer.quant_mla_prolog`. The operator returns four tensors and updates `kv_cache` in place. The L2 plugin exposes seven slots (0–6) in order, `q`, `descale_q`, `qr`, `descale_qr`, written CKV, written KR and per-group KV descales. Slot 6 is populated only for `qkv_quant_mode=1`. Empty slots keep their indices.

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
│   ├── reference.py  # Independent numeric references and acceptance rules
│   ├── quant_l2_reference.py  # Mathematical Golden and torch peer for L2
│   ├── quant_l2_views.py  # Device numerical views and HiF8 codes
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

## Save and replay XPU results, inputs and Golden data

To save just the XPU results during a normal device run, add `--dump xpu --dump-format bin` to the eager or ACLGraph command with a configured Torch XPU service. TTK writes a subdirectory per case under `dump` or `$NPU_DUMP_PATH`.

For offline replay, set `TTK_CONFIG` to the config file with the Torch XPU endpoint. Use a fresh directory for each case set, target and seed. Regenerate older eight-slot or decoded HiF8 data. Dumping inputs again rebuilds the matching case directories.

```bash
export MANUAL_DATA="$PWD/manual_data/quant_mla_prolog_7slots_seed42_bin"

# Save inputs, CPU Golden and remote Torch XPU results without running the DUT
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --seed 42 --config "$TTK_CONFIG" --provider torch \
    --no-prof --dump in,golden,xpu --dump-format bin \
    --manual-data-dirs "$MANUAL_DATA" -o quant_mla_prolog_dump_result.csv

# Replay the same files in eager and ACLGraph
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --manual-data-dirs "$MANUAL_DATA" --devices 0 \
    --aclgraph --run 1 --warmup false -o quant_mla_prolog_manual_result.csv
```

Check each case directory for seven Golden files and seven `xpu_torch_<slot>_<dtype>_shape_<dims>.bin` files. Keep the names and zero-byte files for empty slots. To save PT files instead, use `--dump-format pt`.

Replay with the same CSV, plugin and default `--golden-mode Enable`. Omit `--no-prof` and `--dump`. Stored inputs bypass input customization and seed changes. Remove `--aclgraph` for eager only or add `--eager=false` for graph only. A `PASS` for `manual_xpu_binaries` in `xpu_metrics` confirms file loading. Check precision separately for each execution mode.

## Precision criteria

For HiF4 with `return_qr=True`, the L2 plugin checks the following two slots. Slot numbers start at 0. With `return_qr=False`, the plugin skips both empty slots.

- Slot 2 (`qr`) unpacks each byte into two signed HiF4 results, low nibble first. The plugin maps the results to comparison codes and applies TTK's HiFloat8 `requant` criterion without requantizing QR to HiFloat8.
- Slot 3 (`descale_qr`) compares dequantized QR values. The NPU and XPU paths each decode their own QR and scale bit patterns in FP32 and cast the result to BF16. The plugin compares both results with the high-precision FP32 CPU reference using three-way `cross_check/L2`. It does not score the scale bit patterns in the FP32 carrier separately.

HiF8 QR (slot 2 when enabled) and mode 3 Q, CKV and KR (slots 0, 4 and 5) retain their HiFloat8 codes. TTK selects `requant` by dtype. The FP32 descales and mode 0 BF16 outputs use `cross_check/L2`. MXFP8 keeps its existing L2 numerical views, including E8M0 scales decoded to FP32.

The CPU Golden uses FP64 projections and normalization for MXFP8 and HiF8 L2 references. HiF8 code targets use the ordinary quantized path. HiF4 uses FP32 for the QA and QB projections and for normalization. Its KVA projection accumulates in FP64 and converts the result back to FP32.

## MXFP8 and HiF8 raw output criteria (`--plugin "$ASSETS/../abi"`)

`impl/compare.py` calls `compare_for_acceptance` in `impl/reference.py` to organize two-way comparison, three-way comparison, and acceptance decisions.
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
