# FlashGDN Performance Measurement

Measure forward performance on Ascend 950 using the 15 TND inference cases in the [performance case table](../assets/cases/flash_gdn_perf_profiling.csv). Install the matching RUN package and wheel, then load the CANN and vendor environment settings. Run the commands below from the repository root. Set `GDN_WORK` to an existing writable directory outside the repository.

## Two Metrics

| Metric | Included | Excluded |
| --- | --- | --- |
| Main kernel (`kernel_us`) | Profiler `Duration(us)` for the selected template's main compute kernel | Metadata generation, auxiliary kernels, warmup, and initial compilation |
| End to end (`e2e_us`) | Wall time for regenerating metadata, preparing arguments, running the forward pass, and synchronizing the NPU on each call | Input generation, H2D transfers, warmup, initial compilation, and profiler overhead |

Sample the two metrics separately and serially on the same device and stream. By default, each metric uses 3 rounds of 10 warmup calls and 50 timed calls. The script reports the median of the round means.

## Measure Both Metrics with benchmark.py

Set `SDK_TAG` to identify the RUN package and wheel versions under test. The `--output` directory must be outside the repository and must not already exist.

```bash
GDN_OUT=$(mktemp -d "${GDN_WORK:?Set GDN_WORK first}/gdn-perf.XXXXXX")
export GDN_DUT=package
export CANNBOTDSL_NATIVE_BINARY_MODE=require
python attention/flash_gdn/tests/perf/benchmark.py \
  --sdk-tag "${SDK_TAG:?Set SDK_TAG first}" --templates auto \
  --device 0 --output "$GDN_OUT/measurement"
```

The script selects a template automatically by default. Use `--templates auto staged persistent` to compare templates or append `--cases GDN-PERF-001 GDN-PERF-009` to select cases. In the output directory, see `summary.json` for both metrics and the `template` field in `samples.jsonl` for the actual template.

## TTK Entry Point

Use TTK to call `torch.ops.cann_ops_transformer.flash_gdn` directly. For performance measurements only, pass `--golden-mode Disable` to skip the CPU reference.

```bash
GDN_ASSETS="attention/flash_gdn/tests/assets"
GDN_OUT=$(mktemp -d "${GDN_WORK:?Set GDN_WORK first}/gdn-ttk-perf.XXXXXX")
GDN_PERF_TEMPLATE=auto python -m ttk e2e \
  -i "$GDN_ASSETS/cases/flash_gdn_perf_profiling.csv" \
  --plugin "$GDN_ASSETS" --golden-mode Disable --dev 1 --pc 1 \
  --run 50 --warmup true -o "$GDN_OUT/kernel.csv"
```

Set `GDN_PERF_TEMPLATE` to `staged` or `persistent` to force a template. TTK generates metadata before the timed loop. Use `benchmark.py` to include metadata generation on each call in end-to-end latency.
