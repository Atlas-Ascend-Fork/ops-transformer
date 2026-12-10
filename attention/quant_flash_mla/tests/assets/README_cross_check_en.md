# QuantFlashMla: Three-Way cross_check Comparison

The full FP8 / HiFP8 operator quantizes P between softmax and PV. The high-precision CPU bench does not simulate this quantization rounding. Three-way comparison evaluates both the operator and a quantized reference against the common bench.

| Role | Source | TTK slot |
| --- | --- | --- |
| target | Output of quant_flash_mla under test | `output` |
| bench | High-precision CPU golden from `--golden-mode Promote`, with FP32 output | `golden` |
| third_party | Quantized XPU reference at native precision, without promotion | `third_party` |

## Call Chain

```text
customize_inputs -> inputs.generate_qfmla_inputs()
operator         -> NPU attention and optional LSE
CPU golden       -> impl/golden.cpu_qfmla(), with promotion controlled by TTK
XPU reference    -> spec._xpu_reference(), CPU fixed blocks or NPU metadata sections
comparison       -> cross_check: TTK CrossCheckComparison
                 -> default two-way: impl/compare.py and CSV tolerances
```

`spec.third_party = {"torch": _xpu_reference}` registers the reference. Its function lazily loads `impl/golden.py`; TTK synchronizes the spec and implementation files to the XPU server.

The quantized reference provides an error baseline independent of the high-precision bench. Selecting its CPU or NPU backend does not change the promoted bench.

## XPU Reference Backends

The default is a CPU quantized reference with fixed 256-column blocks. The optional NPU small-operator reference uses the actual TTK inputs and generates metadata on the NPU accessible to the XPU server. It reads m_base, s2_base, and section boundaries from that metadata.

Supported modes are `quant_mode=0` (HiFP8) and `quant_mode=1` (FP8 E4M3FN). QK and PV use `torch_npu.npu_quant_matmul`, and Exp runs on the NPU. The remaining online softmax and FD merging operations reuse CPU numerical code. This is a hybrid reference and does not guarantee bitwise equality with the fused kernel. Backend selection alone does not enable three-way comparison or alter ordinary two-way execution.

### Select in the CSV

Set the following in CSV `attributes`:

```python
'xpu_reference_backend': 'npu_smallop'
```

Set it to `'cpu'` to explicitly select the CPU fixed-block reference.

### Select through an environment variable

Set the variable in the XPU server terminal before starting the service:

```bash
export QFMLA_XPU_REFERENCE_BACKEND=npu_smallop
python3 -m ttk.remote.server.xpu_server --port 9100
```

Priority: explicit CSV `xpu_reference_backend` > server-side `QFMLA_XPU_REFERENCE_BACKEND` > default `cpu`. Supported values are `cpu` and `npu_smallop`, ignoring case and surrounding whitespace. An empty environment variable selects the default; other invalid values raise an error.

Only the XPU third-party entry reads this selection. The CPU promoted bench and ordinary two-way comparison do not read the variable. Explicit CSV `cpu` overrides environment `npu_smallop`.

```text
[XPU_REFERENCE] backend=npu_smallop source=environment
```

Restart the server after changing its environment. Client environment variables are not automatically forwarded to another server. To restore the default, unset `QFMLA_XPU_REFERENCE_BACKEND`, remove explicit CSV selection, and restart the service. Replaying saved XPU outputs does not recompute them when the backend setting changes; generate new artifacts when switching implementations.

### Numerical Behavior and Device Requirements

- Q/K/V are restored from actual inputs.
- FP8 matmul uses group32 unit E8M0 scales; byte 127 represents 1, producing raw FP32 products.
- HiFP8 uses the existing codec and encodes representable values as uint8 before matmul, with `x1_dtype/x2_dtype=torch_npu.hifloat8` and unit FP32 scales. It is not converted to E4M3. HiFP8 P uses `hif8_cast_p`, without multiplication or division by 448.
- Q uses per-token-head descale; K/V share per-tensor descale. Combine `(q_descale * softmax_scale) * k_descale` in FP32 before multiplying QK, matching the operator order. The CPU fixed-block quantized reference uses the same order; the FP64 bench retains high-precision computation.
- For FP8, the denominator uses the exponential sum before P quantization; PV uses P multiplied by 448 and cast to FP8. Output retains division by 448 and V descale.
- Temporary matmul operands pad M/K to multiples of 64 and N to multiples of 32, then crop outputs. Actual CSV tensors and effective sequence lengths are not changed.
- Exp runs on the NPU in the small-operator path, including online updates and section merging. The default CPU reference retains CPU Exp. Other softmax, mask, LSE, and FD merging operations reuse existing code. Zero KV and invalid rows retain existing initialization semantics.
- NPU small operators and CPU matmul can accumulate differently. No tolerance is changed to guarantee a pass.

Reference metadata is generated on the XPU server's device; main-operator metadata is generated on its target device. Both can run on one machine. With separate devices, check device capabilities, effective core counts, input parameters, and sections. Core-count and section changes may change P quantization error; saved references are not guaranteed to match bitwise across devices.

The NPU backend requires matching torch_npu and operator packages and access to an NPU on the reference server. A CPU-only server can use only the CPU backend.

## Generation and Replay

### 0. Paths

| Name | Value |
| --- | --- |
| ASSETS | `ops-transformer/attention/quant_flash_mla/tests/assets` |
| RUN | `qfmla_run/`, the working directory for generated and replay artifacts |
| XPU endpoint | `127.0.0.1:9100` |

Pass the ASSETS directory containing `spec.py` to `--plugin`, rather than a Python file.

### 1. Prepare Both Terminals

Activate an environment with TTK and the PyTorch extension installed. Start from the parent directory of `ops-transformer`. Set `CANN_INSTALL_DIR` to the CANN installation and `QFMLA_OPP_DIR` to the installed custom operator vendor directory.

```bash
source "${CANN_INSTALL_DIR}/set_env.sh"
export ASCEND_CUSTOM_OPP_PATH="${QFMLA_OPP_DIR}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

ASSETS="$PWD/ops-transformer/attention/quant_flash_mla/tests/assets"
RUN="$PWD/qfmla_run"
mkdir -p "$RUN"
```

### 2. Terminal A: Start the XPU Service

```bash
python3 -m ttk.remote.server.xpu_server --port 9100
```

Keep it running during generation. Check the listener:

```bash
ss -lntp | grep 9100
```

XPU is TTK's third-party execution endpoint. The default reference runs on CPU. For the NPU backend, export `QFMLA_XPU_REFERENCE_BACKEND=npu_smallop` before starting the service, or select the backend in CSV attributes.

### 3. Configure the Endpoint

Save as `$RUN/ttk_remote_demo.yaml`:

```yaml
remote:
  endpoints:
    - host: 127.0.0.1
      port: 9100
```

If using TTK's bundled `default.yaml`, enable `remote.endpoints` and match the server port. Commented default endpoints do not establish a connection. `--config` merges the supplied file with the defaults.

### 4. Generate the Case CSV

```bash
cd "$ASSETS/../pytest"
python3 pytest_paramset_to_csv.py --paramset qfmla_paramset_func_rdv \
  --output "$RUN/qfmla_func_rdv_dyn.csv"
```

Input configuration must follow the operator interface:

- Dynamic metadata may use `(-1, -1)` as a placeholder for preprocessing. Explicit metadata must contain valid data and use the appropriate preprocessing policy; allocating a shape with random contents is insufficient.
- TND `cu_seqlens_q` describes physical offsets, while `seqused_q` describes effective lengths. Both must satisfy the interface constraints. The reference restores actual inputs and does not require replacing valid physical padding with a packed prefix sum of effective lengths.
- BSND/BNSD use their corresponding four-dimensional Q layouts. Configure effective lengths and optional length inputs according to the interface documentation.

### 5. Terminal B: Generate Inputs, Promoted Golden, and XPU Together

```bash
cd "$RUN"
ttk e2e -i qfmla_func_rdv_dyn.csv -o fp8_xpu_gen.csv \
  --plugin "$ASSETS" \
  --config "$RUN/ttk_remote_demo.yaml" \
  --compare cross_check --no-prof --golden-mode Promote \
  --dump in,golden,xpu --dump-format bin \
  --manual-data-dirs "$RUN/manual_fp8"
```

With `--no-prof`, `--manual-data-dirs` is the output directory. During replay, omit `--no-prof` and the same option becomes the input directory. Generate in, golden, and xpu together to avoid mismatched random inputs across separate runs. Use a new artifact directory when changing backends.

Select a case with `-t "case_name"` or `--ti=0`, a zero-based case index, not a device ID.

| File | Meaning |
| --- | --- |
| `input_0..8_*.bin` | Nine static input slots |
| `input_9_none.bin` | Dynamic metadata placeholder, zero bytes; generated during preprocessing |
| `golden_0_float32_*.bin` | Promoted CPU golden, the FP32 common baseline |
| `golden_1_*.bin` | LSE golden; zero bytes when LSE is disabled |
| `xpu_torch_0_bfloat16_*.bin` | Native BF16 quantized reference attention |
| `xpu_torch_1_*.bin` | Reference LSE |

### 6. Terminal B: Replay on the NPU

```bash
cd "$RUN"
ttk e2e -i qfmla_func_rdv_dyn.csv -o fp8_cross.csv \
  --plugin "$ASSETS" \
  --manual-data-dirs "$RUN/manual_fp8" \
  --compare cross_check
```

Omit `--no-prof` during replay. That option selects data generation and saving; it can be combined with `--manual-data-dirs`, but does not execute the main operator comparison required here.

### 7. Inspect Results

- `precision_status`: overall PASS or FAIL.
- `precision_metrics`: standard, level, configuration, result, and pass flag for each output.
- `xpu_metrics`: reference source; replay should report `manual_xpu_binaries` with PASS.

The declared level is L2 in `spec.py` tolerance; TTK's code default is L1:

```text
mare_ratio <= 2.0, mere_ratio <= 1.2, rmse_ratio <= 1.2
```

## Decision Method

TTK `CrossCheckComparison` handles each output channel separately (atten bf16 + lse fp32):

1. All three parts are upcast, and shapes must match;
2. Large value range `|bench| >= small_value`:
   - `mare = max|target-bench| / max|third-bench|`
   - `mere = mean|target-bench| / mean|third-bench|`
   - `rmse = sqrt(mean((target-bench)^2)) / sqrt(mean((third-bench)^2))`
3. Small value range `|bench| < small_value`: count points with `|x-bench| > small_value_atol`,
   require `count_target / count_third <= small_value_ratio`;
4. NaN/Inf follows the framework's built-in three-way consistency rules;
5. Denominator protection and lower bounds are implemented inside TTK.

## Thresholds

Standard `cross_check`, level **L2**, `mare/mere/rmse = 2.0/1.2/1.2` (declared as
`"level": "L2"` in `spec.py`'s `tolerance`):

| Output dtype | small_value | small_value_atol | small_value_ratio |
| --- | --- | --- | --- |
| float16 | `2^-10` | `2^-16` | 2 |
| bfloat16 | `2^-10` | `2^-16` | 2 |
| float32 (lse) | `2^-14` | `2^-30` | 2 |

The default two-way comparison still uses the CSV tolerances in `impl/compare.py` and is
unaffected by `level`.
