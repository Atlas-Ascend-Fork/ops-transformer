# Performance Samples

Run these commands in the configured test environment from the operator directory. Use `-k` to select a sample.

```bash
bash tests/perf_benchmark/test_perf_run.sh
bash tests/perf_benchmark/test_perf_run.sh --collect-only
bash tests/perf_benchmark/test_perf_run.sh -k case2_ORI_SPARSE
SMLA_PERF_DEVICE=1 SMLA_PERF_SAMPLE_OUTPUT_DIR=./result/smla_perf_custom bash tests/perf_benchmark/test_perf_run.sh
```

Run performance samples with `test_perf_run.sh`, which enables NPU execution for these tests.

`BEST_PERF_TEST_PARAMS` in `sparse_flash_mla_paramset_perf.py` contains three BF16 cases with `B=1` and Q shape `(4096, 64, 512)`.

| Case | Q / KV Layout | ORI / CMP Lengths | ORI / CMP TopK |
| --- | --- | --- | --- |
| `case0_CSA` | TND / PA_BBND | 8192 / 2048 | — / 512 |
| `case1_ORI_CMP_SPARSE` | TND / TND | 8192 / 2048 | 128 / 512 |
| `case2_ORI_SPARSE` | TND / TND | 10240 / — | 640 / — |

Only the entries in `BEST_PERF_TEST_PARAMS` are collected. Use `--collect-only` to list their pytest IDs. Case IDs use `case{idx}_{template_mode}`, where `idx` is the zero-based index in `BEST_PERF_TEST_PARAMS`.

Input preparation, device transfers, and metadata generation run before timing. Each case warms up
for 10 launches and measures 10 launches with the NPU profiler. Before each launch, the sample
zeros an 8 GB buffer to flush L2. The reported duration comes from the main operator kernel's
`Duration(us)` field in `kernel_details.csv`. The samples generate inputs and measure performance
without computing CPU reference outputs or requiring PT files.

The default output directory is `./result/perf_sample`, relative to the current working directory. Set `SMLA_PERF_SAMPLE_OUTPUT_DIR` to any writable relative or absolute path. Each case keeps the raw `PROF_*` data and
the exported `ASCEND_PROFILER_OUTPUT` in its own directory. The console prints the case directory.

Each run writes `smla_perf_summary_*.csv` with shapes, effective lengths, TopK, routing, Min, Mean, Max, and Mean MFU. The CSV stores MFU as a fraction, for example 0.95 means 95%. The terminal displays percentages.
