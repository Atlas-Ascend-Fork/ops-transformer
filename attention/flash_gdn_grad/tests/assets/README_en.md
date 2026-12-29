# flash_gdn_grad × TTK

[中文](README.md) · [Operator overview](../../README_en.md)

## 1. Files and Entry Points

Run the commands below from the repository root. Host tests check argument validation and calling conventions. TTK checks numerical accuracy on device. Torch tests cover the installed package and graph replay.

| Case file | Rows | Coverage |
| --- | --- | --- |
| [`flash_gdn_grad_stc.csv`](cases/flash_gdn_grad_stc.csv) | 112 | 74 saved and 38 recompute cases covering three layouts, fusion flags, empty sequences and partial chunks. |
| [`flash_gdn_grad_exception.csv`](cases/flash_gdn_grad_exception.csv) | 307 | 260 enabled in TTK. Host tests cover 47 additional direct Python calls. |
| [`flash_gdn_grad_perf_profiling.csv`](cases/flash_gdn_grad_perf_profiling.csv) | 30 | 15 shapes. The base case uses saved caches and the `-RECOMPUTE` variant recomputes them. |

| Implementation | Role |
| --- | --- |
| [`flash_gdn_grad_ttk.py`](impl/flash_gdn_grad_ttk.py) | Prepares forward inputs and caches. Eager entry `npu` calls `flash_gdn_grad_npu`. |
| [`flash_gdn_grad_ttk_spec.py`](impl/flash_gdn_grad_ttk_spec.py) | Registers `FlashGdnGradTestSpec`, tolerances and the framework graph module `FlashGdnGradAclGraph`. |
| [`flash_gdn_grad_ttk_golden.py`](impl/flash_gdn_grad_ttk_golden.py) | FP64 token recurrence and autograd backward, plus a chunkwise reference. |
| [`flash_gdn_grad_ttk_fla.py`](impl/flash_gdn_grad_ttk_fla.py) | `third_party` provides the comparison result using CPU chunk simulation by default. |

## 2. Inputs, Outputs and Caches

CSV rows follow the 23 tensor slots in `_TENSOR_NAMES`. Keep shapes, dtypes and input ranges in the same order. Preserve `None` slots for absent tensors. Each `testcase_name` must be unique across files because the plugin uses it to find fixture data in `remark`.

```text
q, k, v, g, beta, do, Akk, metadata, dht, Aqk, initial_state,
chunk_states, w, u, v_new, g_cumsum, q_rstd, k_rstd,
beta_sigmoid, A_log, dt_bias, cu_seqlens, seqused
```

- `_prepare_inputs` fills allocated slots only. The test fixture can construct `Akk`. Production calls require `Akk` in both modes.
- With `disable_recompute=False`, set `Aqk, chunk_states, w, u, v_new, g_cumsum` to `None`. With `True`, supply all six. Fusion flags determine the remaining auxiliary caches.
- The adapter accepts `strategy` for compatibility and does not forward it. The cache mode does not force a scheduling template.
- The output order is `dq, dk, dv, dh0, dg, dbeta, dA, dBias`. Check optional `None` outputs before interpreting numerical differences.

### Negative Cases

`is_enabled` controls the TTK batch. `test_exception_csv_host_contract` also checks `direct_public_call` rows for argument types that CSV conversion or Torch dispatch may change. `_npu_preprocess` monitors negative cases and re-raises the original exception. Check its type, message and `main_backward_launches` in `GDNG_PUBLIC_EXCEPTION`. A rejected call must have zero main backward launches.

## 3. Golden, Peer and Acceptance Criteria

The FP64 golden differentiates a scalar loss built from valid outputs and the final state. The default CPU peer models BF16 rounding and FP32 accumulation in the chunkwise backward pass. The spec sets `cross_check` level L2 for both BF16 and FP32 outputs. Omit `--compare` to keep these criteria. Maximum absolute errors and individual samples are diagnostic. Use the per-output TTK verdicts for acceptance.

## 4. Environment Setup

Load the CANN environment and activate Python with PyTorch, torch_npu, CANNBot DSL and ops-test-kit. Install a matching extension wheel for graph and public Torch tests. See [extension build instructions](../../../../torch_extension/README_en.md).

```bash
bash build.sh --torch_extension --ops=flash_gdn_grad --vendor_name=custom
python3 -m pip install --no-deps --force-reinstall build_out/cann_ops_transformer_custom-*.whl
```

Use Bash and set `TTK_CONFIG` to a TTK configuration with a working peer service. If running TTK from source, add the ops-test-kit root to `PYTHONPATH`. Configure the torch peer environment for the default CPU backend.

```bash
export ASSETS="$PWD/attention/flash_gdn_grad/tests/assets"
export TTK_CONFIG=/path/to/ttk.conf.yaml
export DEVICE=0
export RESULTS="$PWD/gdng_results"
mkdir -p "$RESULTS"

gdng_e2e() {
    python3 -m ttk e2e --plugin "$ASSETS/impl" --config "$TTK_CONFIG" \
        --devices "$DEVICE" --pc 1 --proc-timeout 3000 "$@"
}
```

## 5. Running Tests

### Single Case and Full STC Suite

Run both commands in the same Bash session. The first selects one case. The second runs all enabled STC cases.

```bash
gdng_e2e -i "$ASSETS/cases/flash_gdn_grad_stc.csv" \
    -t gdn_stc_001_b100_saved_bsnd_boundary0 --run 1 --task-prof=false \
    -o "$RESULTS/smoke.csv"

gdng_e2e -i "$ASSETS/cases/flash_gdn_grad_stc.csv" \
    --run 1 --task-prof=false -o "$RESULTS/stc.csv"
```

### ACL Graph

Add `--aclgraph` to enable the framework graph path. The module prepares metadata and warms up outside capture, then calls the registered Torch backward operator inside the graph. Check the graph precision columns as well as eager results.

```bash
gdng_e2e -i "$ASSETS/cases/flash_gdn_grad_stc.csv" \
    --aclgraph --run 1 --task-prof=false -o "$RESULTS/stc_graph.csv"
```

### Performance Cases

Use `-t` to compare saved and recompute modes for the same shape. Remove the entire `-t` option for all 30 cases.

```bash
gdng_e2e -i "$ASSETS/cases/flash_gdn_grad_perf_profiling.csv" \
    -t GDN-GRAD-PERF-012,GDN-GRAD-PERF-012-RECOMPUTE \
    --run 10 --task-prof=true -o "$RESULTS/perf_012.csv"
```

### Host and Torch Unit Tests

The first command runs [host tests](../ut/test_flash_gdn_grad_ut.py) with line and function coverage in the log. Install `pytest` and `coverage`. The second runs [Torch tests](../ut/test_torch_extension.py) for the installed package and graph replay on NPU.

```bash
python3 attention/flash_gdn_grad/tests/ut/test_flash_gdn_grad_ut.py
python3 -m pytest -q attention/flash_gdn_grad/tests/ut/test_torch_extension.py \
    -k 'installed_package_end_to_end or npugraph_ex_backward'
```

## 6. Interpreting Results and Troubleshooting

| Symptom | What to check |
| --- | --- |
| Entry not found | Point `--plugin` to the entire `impl` directory and use `flash_gdn_grad_ttk.npu` as the CSV `api_name`. |
| BNSD shape error | Use BSND for do and BSN for g and beta. |
| TND schedule mismatch | Check the first and last offsets, total tokens and metadata. Rebuild metadata after changing boundaries. |
| Missing peer result | Check the peer service and `GDN_GRAD_CROSS_CHECK_BACKEND`. The default is `cpu`. Selecting `fla` requires a compatible device and FLA installation. |
| Missing graph accuracy | Check compilation and warmup logs, the installed extension, and whether the original metadata was prepared outside capture. |
