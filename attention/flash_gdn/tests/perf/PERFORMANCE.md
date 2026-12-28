# FlashGDN性能测量

在Ascend 950上使用[性能用例表](../assets/cases/flash_gdn_perf_profiling.csv)中的15条TND推理用例测量前向性能。安装配套的RUN包和wheel，加载CANN和vendor环境配置后，在仓库根目录执行以下命令。将`GDN_WORK`设为仓库外已有的可写目录。

## 两项指标

| 指标 | 纳入范围 | 排除范围 |
| --- | --- | --- |
| 主kernel（`kernel_us`） | profiler记录的实际执行模板主计算kernel的`Duration(us)` | metadata生成、辅助kernel、预热和首次编译 |
| 端到端（`e2e_us`） | 每次重新生成metadata、准备参数、执行前向计算和同步NPU的墙钟时间 | 输入构造、H2D、预热、首次编译和profiler开销 |

两项指标在同一设备和流上分别串行采样。默认测量3轮，每轮每项指标预热10次、采样50次，取各轮均值的中位数。

## 使用benchmark.py测量两项指标

将`SDK_TAG`设为本次测试的RUN包和wheel版本标识。`--output`必须指定仓库外尚不存在的目录。

```bash
GDN_OUT=$(mktemp -d "${GDN_WORK:?Set GDN_WORK first}/gdn-perf.XXXXXX")
export GDN_DUT=package
export CANNBOTDSL_NATIVE_BINARY_MODE=require
python attention/flash_gdn/tests/perf/benchmark.py \
  --sdk-tag "${SDK_TAG:?Set SDK_TAG first}" --templates auto \
  --device 0 --output "$GDN_OUT/measurement"
```

默认使用自动选路。比较不同模板时改用`--templates auto staged persistent`；只测指定用例时追加`--cases GDN-PERF-001 GDN-PERF-009`。在输出目录的`summary.json`中查看两项指标，在`samples.jsonl`的`template`字段查看实际执行模板。

## TTK入口

使用TTK直接调用`torch.ops.cann_ops_transformer.flash_gdn`。仅测性能时，传入`--golden-mode Disable`跳过CPU Golden。

```bash
GDN_ASSETS="attention/flash_gdn/tests/assets"
GDN_OUT=$(mktemp -d "${GDN_WORK:?Set GDN_WORK first}/gdn-ttk-perf.XXXXXX")
GDN_PERF_TEMPLATE=auto python -m ttk e2e \
  -i "$GDN_ASSETS/cases/flash_gdn_perf_profiling.csv" \
  --plugin "$GDN_ASSETS" --golden-mode Disable --dev 1 --pc 1 \
  --run 50 --warmup true -o "$GDN_OUT/kernel.csv"
```

可将`GDN_PERF_TEMPLATE`改为`staged`或`persistent`。TTK在计时循环前生成metadata；如需将每次生成metadata的耗时计入端到端时延，请使用`benchmark.py`。
