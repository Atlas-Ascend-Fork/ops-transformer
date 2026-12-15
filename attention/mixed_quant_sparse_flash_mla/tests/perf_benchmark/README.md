# 性能样例

在已配置好MQSMLA DSL路由的测试环境中，在算子目录下执行以下命令。可通过`-k`选择样例。

```bash
bash tests/perf_benchmark/test_perf_run.sh
bash tests/perf_benchmark/test_perf_run.sh --collect-only
bash tests/perf_benchmark/test_perf_run.sh -k case0_ORI_CMP_SPARSE
# 指定可见NPU序号及结果目录
MQSMLA_DEVICE_ID=0 MQSMLA_PERF_SAMPLE_OUTPUT_DIR=./result/mqsmla_perf_custom bash tests/perf_benchmark/test_perf_run.sh
```

性能样例通过`test_perf_run.sh`启用上卡执行。

`test_perf_run.sh`将后续参数透传给pytest，例如`--collect-only`可查看用例。脚本使用当前环境中的CANN和Torch扩展。请加载与Torch扩展匹配的MQSMLA metadata实现，已有CANN包中的版本较旧时，可以在当前环境中加载匹配的metadata custom包。

`BEST_PERF_TEST_PARAMS`在`mixed_quant_sparse_flash_mla_paramset_perf.py`中引用性能样例。

| 用例 | ORI / CMP KV格式 | Q / KV布局 | B | Q长度 | N1 / N2 | Head Dim | ORI / CMP KV长度 | ORI / CMP TopK | ORI / CMP页长 |
| --- | --- | --- | ---: | ---: | --- | ---: | --- | --- | --- |
| `case0_ORI_CMP_SPARSE` | FP8 E4M3FN / FP4 E2M1 | TND / PA_BBND | 1 | 4096 | 64 / 1 | 512 | 4096 / 4096 | 128 / 512 | 128 / 128 |
| `case1_ORI_SPARSE` | FP8 E4M3FN / — | TND / PA_BBND | 1 | 4096 | 64 / 1 | 512 | 4096 / — | 2048 / — | 128 / — |
| `case2_CMP_SPARSE` | — / FP4 E2M1 | TND / PA_BBND | 1 | 4096 | 64 / 1 | 512 | — / 4096 | — / 2048 | — / 128 |

`case2_CMP_SPARSE`使用CSA模板生成仅含CMP的稀疏输入。表中的「—」表示该侧未传入KV。

性能入口只收集`BEST_PERF_TEST_PARAMS`中的用例。使用`--collect-only`查看完整pytest用例ID。用例名采用`case{idx}_{template_mode}`，其中`idx`是用例在`BEST_PERF_TEST_PARAMS`中从0开始的索引，`template_mode`表示实际稀疏场景。

输入准备、上卡和metadata生成在计时前完成。先预热10次，再通过NPU profiler采样10次。每次调用前将8 GB缓冲区写零以刷L2。统计使用`kernel_details.csv`中MQSMLA DSL kernel的`Duration(us)`。样例只生成输入和采集性能，无需计算CPU参考输出或准备PT文件。

默认输出目录为当前工作目录下的`./result/perf_sample`。可通过`MQSMLA_PERF_SAMPLE_OUTPUT_DIR`指定任意可写的相对路径或绝对路径。每条用例在各自的目录保留`PROF_*`原始采集数据和profiler导出的`ASCEND_PROFILER_OUTPUT`。控制台会打印用例目录的位置。

每次运行结束后会生成`mqsmla_perf_summary_*.csv`，记录shape、有效长度、TopK、路由、Min、Mean、Max和Mean MFU。CSV中的MFU以比例记录，如0.95表示95%，终端按百分比显示。
