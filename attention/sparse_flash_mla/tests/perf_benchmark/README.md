# 性能样例

配置好测试环境后，在算子目录下执行以下命令。通过`-k`可只选择一条样例。

```bash
bash tests/perf_benchmark/test_perf_run.sh
bash tests/perf_benchmark/test_perf_run.sh --collect-only
bash tests/perf_benchmark/test_perf_run.sh -k case2_ORI_SPARSE
SMLA_PERF_DEVICE=1 SMLA_PERF_SAMPLE_OUTPUT_DIR=./result/smla_perf_custom bash tests/perf_benchmark/test_perf_run.sh
```

性能样例通过`test_perf_run.sh`启用上卡执行。

`sparse_flash_mla_paramset_perf.py`中的`BEST_PERF_TEST_PARAMS`包含三条B=1、Q shape为`(4096, 64, 512)`的BF16用例。

| 用例 | Q / KV layout | ORI / CMP长度 | ORI / CMP TopK |
| --- | --- | --- | --- |
| `case0_CSA` | TND / PA_BBND | 8192 / 2048 | — / 512 |
| `case1_ORI_CMP_SPARSE` | TND / TND | 8192 / 2048 | 128 / 512 |
| `case2_ORI_SPARSE` | TND / TND | 10240 / — | 640 / — |

性能入口只收集`BEST_PERF_TEST_PARAMS`中的用例。使用`--collect-only`查看完整pytest用例ID。用例名采用`case{idx}_{template_mode}`，其中`idx`是用例在`BEST_PERF_TEST_PARAMS`中从0开始的索引。

输入准备、上卡和metadata生成在计时前完成。先预热10次，再通过NPU profiler采样10次。
每次调用前将8 GB缓冲区写零以刷L2。统计使用`kernel_details.csv`中主算子kernel的`Duration(us)`。
样例只生成输入和采集性能，无需计算CPU参考输出或准备PT文件。

默认输出目录为当前工作目录下的`./result/perf_sample`。可通过`SMLA_PERF_SAMPLE_OUTPUT_DIR`指定任意可写的相对路径或绝对路径。每条用例在各自的目录保留`PROF_*`原始采集数据和
profiler导出的`ASCEND_PROFILER_OUTPUT`。控制台会打印用例目录的位置。

每次运行结束后会生成`smla_perf_summary_*.csv`，记录shape、有效长度、TopK、路由、Min、Mean、Max和Mean MFU。CSV中的MFU以比例记录，如0.95表示95%，终端按百分比显示。
