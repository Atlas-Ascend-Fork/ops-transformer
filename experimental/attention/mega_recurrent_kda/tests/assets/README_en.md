# Mega TTK suites

All suites use `torch.ops.cann_ops_transformer.mega_recurrent_kda` and the same stock TTK e2e command. The plugin uses a test-only overload to carry case metadata and explicit None inputs. It calls the installed default operator and checks the expected result.

[简体中文](README.md)

TTK uses the CSV catalogues for each architecture. The default [arch35](cases/arch35/) catalogue contains 832 distinct Mega cases.

| Suite | Cases |
|---|---:|
| Interception | 182 |
| Redline | 7 |
| Generalization | 398 |
| STC | 43 |
| Performance shapes | 202 |

The cases cover BSH and TH, S4/S8 and variable-length routing, paged storage and strides, invalid-input atomicity and graph capture. H7168 performance shapes use BSH for TP4, TP8 and TP16 and model batches 1 through 16 and 32. All five CSVs on each architecture use `cores=0`, which selects the largest AIC/AIV quota available on the current stream. The C64 prefix in historical IDs does not set the quota. arch35 selects the fixed-length schedule when the shape and quota support it.

H4096 uses TH, S6 and low-rank Gate with model batches 1 through 50 for both N64 (TP1) and N16 (TP4). The actual batch equals model batch × TP, and the token count equals actual batch × 6. These rows append two Gate weights to the original 19 tensor slots.

Each row uses standard TTK tensor declarations for view shape, dtype, input range, backing
storage shape and view stride. The plugin supplies the declared `input_dtypes` through TTK’s describe hook.
The `cu_seqlens` slot is `None` for BSH. The row's `attributes.case_config` stores the seed,
scalar values, PA mapping and design metadata, including legacy selection aliases.
Keep the tensor declarations and configuration in sync when changing a case.
TTK allocates the declared inputs for every suite. The input hook fills the views without materializing None slots.
The `tensor_formats` column declares ND or FRACTAL_NZ. TTK casts the declared weights on-device.
`input_data_ranges` declares allowed numeric bounds. The input hook reads distribution parameters from `attributes.case_config.input_specs` and checks the generated values against those bounds.

### arch92 catalogue

Enter `tests/assets/cases/arch92` to select the [arch92](cases/arch92/) Mega-only cases. The catalogue includes 7 redline, 182 interception, 45 STC, 398 generalization and 102 performance shapes. arch92 uses one AIV per AIC, selects the launch size using the current stream quota, and schedules uniform S4/S8 inputs according to shape, convolution weight layout and core quota.

With CANN loaded and TTK installed, build from the repository root. The commands use the default vendor `custom` and default installation path. For arch92 replace `ascend950` with `ascend960dt` or `ascend960pr` to match the hardware. For an isolated installation, source `vendors/custom_transformer/bin/set_env.bash` under its installation path.

```bash
python3 -m pip install build
bash build.sh --pkg --experimental --soc=ascend950 --ops=mega_recurrent_kda -j4
bash build_out/cann-ops-transformer-custom_linux-$(uname -m).run --quiet
bash build.sh --torch_extension --experimental --ops=mega_recurrent_kda
python3 -m pip install --no-deps --force-reinstall build_out/cann_ops_transformer_custom-*.whl
```

```bash
# Run in tests/assets/cases/arch35
python3 -m ttk e2e -i ttk_cases_redline.csv --plugin ../.. -t Decode_MegaKDA_4_24_24_8_8_128_L0_01 -a /tmp/m_test.csv
python3 -m ttk e2e -i ttk_cases_redline.csv --plugin ../.. -t Decode_MegaKDA_4_24_24_8_8_128_L0_01

# Run in tests/assets/cases/arch92
python3 -m ttk e2e -i ttk_cases_redline.csv --plugin ../.. -t arch92-Decode_MegaKDA_4_24_24_8_8_128_L0_01 -a /tmp/m_test.csv
python3 -m ttk e2e -i ttk_cases_redline.csv --plugin ../.. -t arch92-Decode_MegaKDA_4_24_24_8_8_128_L0_01
```

Omit `-t` for the full suite. The `-a` option appends results. By default, TTK writes a result file in the current directory. Keep generated files out of commits. Existing XPU endpoints are reused. Otherwise a local service starts automatically and stops on normal exit. Validation with `--validate` does not start a service.

Numeric comparison retains exactly three implementations: the installed operator output, the CPU FP32 golden in `assets/impl/golden.py`, and the independent NPU small-op reference in `assets/impl/npu_peer.py`.
Configure the third-party service with an NPU backend and device. Its output-device assertions reject CPU substitution.
Keep the existing `cross_check/L2` thresholds for all five outputs. Ordinary FP32 accumulation, BF16 Fa/Fb rounding boundaries and replay dtypes remain intact; extra compensated dot products and Conv/SiLU residual correction are removed.
Use `--seed 3 --warmup=false --task-prof=false` for precision-only runs. The UT entry remains in `tests/ut/test_mega_recurrent_kda_ut.py`; all original `pytest_smoke` cases are retained and share the CPU FP32 golden.

Select original CSV cases with `-t`. Exports below are optional delivery utilities:

```bash
python -B experimental/attention/mega_recurrent_kda/tests/assets/impl/inputs.py --suite interception --output /tmp/mega_kda_interception.csv
python -B experimental/attention/mega_recurrent_kda/tests/assets/impl/inputs.py --ids I-015 F-012 --output /tmp/mega_kda_selected.csv
```

Keep logs, results, input manifests and exported subsets outside the source checkout.

## Input distributions and backing storage

Each CSV stores the distribution, seed and bounds used by its input helper. `clipped_normal` draws normal samples with the declared mean and standard deviation, then clamps to the declared bounds; it is neither uniform sampling nor rejection-sampled truncation.

| Input | Standard deviation | Allowed range |
|---|---:|---|
| hidden_states, projection/Conv weights and Conv state | 0.02 | [-0.25, 0.25] |
| checkpoint_state | 0.002 | [-0.03125, 0.03125] |
| output_norm_weight | 0.2 | [-2, 2] |
| A_log and dt_bias | 0.1 | [-1, 1] |

Zero-input cases declare their constant bounds. Replay pools use records_fill, indices and accepted lengths use explicit case values, and TH cu_seqlens uses prefix sums of lengths.

PERF-S4-TP4-MB01 has logical replay shapes [6,24,4,128] and backing shapes [12,24,4,128], [18,24,4,128] and [24,24,4,128]. Their axis-0 strides span 2, 3 and 4 contiguous slots. Both CPU and NPU allocate the complete declared backing and construct the strided views. Guards cover unselected blocks, inter-block gaps and the backing tail after the final logical block.

The CPU FP32 and torch_npu references use the architecture in the `case_config` of each TTK case. The original arch35 cases omit the `architecture` field. The arch92 cases set it to `arch92`. The XPU service does not require `KDA_ARCH`. Both references compute their results independently of operator outputs and intermediate values. Fa uses the complete K reduction without four-segment merging or precision compensation.

- arch35 retains its existing aligned path: QKV/Fa/Fb/Beta output tiles, padding, BF16 boundaries and explicit Conv/activation steps follow its schedule. These NPU projection tiles use full-K mm on 1 AIC/2 AIV; other small operators use the available stream quota.
- arch92 follows the variable-length stages used by its public entry. All projections use 128-by-128 output tiles, globally pad M to a multiple of 128 and pad Beta output columns to 128. Each tile accumulates the complete K dimension before its declared storage cast. Each NPU reference tile uses 1 AIC/1 AIV.
- arch92 Vector steps align the paired Conv multiply-adds, explicit SiLU/gates, two 64-element reduction segments, query scaling before reduction, state dot products after `decay*K`, state update multiply-adds and output RMSNorm order. Gate and output projections also use global M tiles rather than restarting GEMM per sequence.

This serial accuracy reference is not a parallel performance baseline. CPU and NPU retain their own reduction and transcendental implementations. Stage alignment does not guarantee bitwise equality or replace precision validation on the target architecture.

Numeric rows use input_data_ranges as the single source for bounds and input_specs for distribution parameters. In-memory routing injects those bounds into case_config for the input hook. Control-tensor rows keep payload bounds in input_specs.

## Explicit None interception

I-182 through I-200 declare None directly in the corresponding input slot. I-021 and I-022 omit the argument at invocation. A contract passes only when the operator was called, the exception matches, and the protected regions are unchanged.
