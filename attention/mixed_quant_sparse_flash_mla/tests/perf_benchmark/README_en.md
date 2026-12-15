# Performance Samples

Run these commands in a test environment configured for MQSMLA DSL routing, from the operator directory. Use `-k` to select a sample.

```bash
bash tests/perf_benchmark/test_perf_run.sh
bash tests/perf_benchmark/test_perf_run.sh --collect-only
bash tests/perf_benchmark/test_perf_run.sh -k case0_ORI_CMP_SPARSE
# Choose the visible NPU index and output directory.
MQSMLA_DEVICE_ID=0 MQSMLA_PERF_SAMPLE_OUTPUT_DIR=./result/mqsmla_perf_custom bash tests/perf_benchmark/test_perf_run.sh
```

Run performance samples with `test_perf_run.sh`, which enables NPU execution for these tests.

`test_perf_run.sh` forwards additional arguments to pytest. For example, use `--collect-only` to list the samples. The script uses the CANN installation and Torch extension from the current environment. Load the MQSMLA metadata implementation that matches the Torch extension. If the base CANN installation provides an older version, load a compatible metadata custom package in the current environment.

`BEST_PERF_TEST_PARAMS` in `mixed_quant_sparse_flash_mla_paramset_perf.py` selects the performance sample.

| Case | ORI / CMP KV Format | Q / KV Layout | B | Q Length | N1 / N2 | Head Dim | ORI / CMP KV Lengths | ORI / CMP TopK | ORI / CMP Page Sizes |
| --- | --- | --- | ---: | ---: | --- | ---: | --- | --- | --- |
| `case0_ORI_CMP_SPARSE` | FP8 E4M3FN / FP4 E2M1 | TND / PA_BBND | 1 | 4096 | 64 / 1 | 512 | 4096 / 4096 | 128 / 512 | 128 / 128 |
| `case1_ORI_SPARSE` | FP8 E4M3FN / — | TND / PA_BBND | 1 | 4096 | 64 / 1 | 512 | 4096 / — | 2048 / — | 128 / — |
| `case2_CMP_SPARSE` | — / FP4 E2M1 | TND / PA_BBND | 1 | 4096 | 64 / 1 | 512 | — / 4096 | — / 2048 | — / 128 |

`case2_CMP_SPARSE` uses the CSA template to generate CMP-only sparse input. A dash indicates an absent KV input.

Only the entries in `BEST_PERF_TEST_PARAMS` are collected. Use `--collect-only` to list their pytest IDs. Case IDs use `case{idx}_{template_mode}`, where `idx` is the zero-based index in `BEST_PERF_TEST_PARAMS` and `template_mode` describes which KV sides are sparse.

Input preparation, device transfers, and metadata generation run before timing. The sample warms up for 10 launches and measures 10 launches with the NPU profiler. Before each launch, the sample zeros an 8 GB buffer to flush L2. The reported duration comes from the MQSMLA DSL kernel's `Duration(us)` field in `kernel_details.csv`. The sample generates inputs and measures performance without computing CPU reference outputs or requiring PT files.

The default output directory is `./result/perf_sample`, relative to the current working directory. Set `MQSMLA_PERF_SAMPLE_OUTPUT_DIR` to any writable relative or absolute path. Each case keeps raw `PROF_*` data and the profiler's `ASCEND_PROFILER_OUTPUT` in its own directory. The console prints the path to that directory.

Each run writes `mqsmla_perf_summary_*.csv` with shapes, effective lengths, TopK, routing, Min, Mean, Max, and Mean MFU. The CSV stores MFU as a fraction, for example 0.95 means 95%. The terminal displays percentages.
