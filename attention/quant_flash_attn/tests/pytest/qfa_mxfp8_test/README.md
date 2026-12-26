<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# QFA MXFP8 测试用例执行指南

## 1. 环境准备

### 1.1 安装 CANN / PyTorch + TorchNPU

参考根目录 README.md 中的安装指引。

### 1.2 每次执行前加载环境

```bash
source /home/user/Ascend/cann/set_env.sh
conda activate your-env-name
pip install pytest
cd attention/quant_flash_attn/tests/pytest/qfa_mxfp8_test
```

---

## 2. 文件结构

```
qfa_mxfp8_test/
├── pytest.ini                                  # pytest 配置（自定义 marker）
├── conftest.py                                 # pytest 命令行选项（--golden-mode, --cache-dir, --msprof, --parse-prof, --perf-baseline）
├── common/
│   ├── __init__.py
│   ├── quant_flash_attn_golden.py              # CPU golden 参考实现 + NPU 算子调用
│   ├── golden_cache.py                         # .pt 缓存工具模块
│   ├── result_compare_method.py                # 精度对比工具
│   ├── precision_compare_v2.py                 # CV 精度报告工具（check_result / compute_cv_report）
│   ├── perf_parser.py                          # msprof op_summary.csv 解析 + baseline 比较
│   └── test_runner.py                          # 共享测试执行逻辑（apply_params / execute_test / check_results）
├── quant_flash_attn_paramset_common.py         # 参数展开公共逻辑 + 默认值
├── quant_flash_attn_paramset_debug.py          # debug 参数集（少量用例，快速验证）
├── quant_flash_attn_paramset_func_rdv.py       # 功能正确性参数集
├── quant_flash_attn_paramset_perf_rdv.py       # 性能/压力参数集（~100 条）
├── test_quant_flash_attn_debug.py              # debug 测试入口
├── test_quant_flash_attn_func_rdv.py           # 功能正确性测试入口
└── test_quant_flash_attn_perf_rdv.py           # 性能/压力测试入口
```

---

## 3. 执行测试

### 3.1 三个测试入口

| 测试文件 | Marker | 参数集 | 用途 |
|----------|--------|--------|------|
| `test_quant_flash_attn_debug.py` | `@pytest.mark.debug` | debug（2 条） | 快速验证基本功能 |
| `test_quant_flash_attn_func_rdv.py` | `@pytest.mark.func_rdv` `@pytest.mark.ci` | func_rdv | 功能正确性全覆盖 |
| `test_quant_flash_attn_perf_rdv.py` | `@pytest.mark.perf_rdv` | perf_rdv（~100 条） | 性能/压力验证 |

### 3.2 基本执行

```bash
# 运行 debug 用例
pytest test_quant_flash_attn_debug.py -v

# 运行功能正确性用例
pytest test_quant_flash_attn_func_rdv.py -v

# 运行性能/压力用例
pytest test_quant_flash_attn_perf_rdv.py -v

# 按 marker 运行
pytest -m debug -v
pytest -m func_rdv -v
pytest -m perf_rdv -v
pytest -m ci -v
```

### SuperKernel

在命令末尾增加 `--super-kernel`，主算子走 ACLGraph SuperKernel 编译流程（默认关闭）：

```bash
pytest -m func_rdv --super-kernel -v
pytest -m perf_rdv --super-kernel --msprof -v
```

- scope 名：`torch.ops.cann_ops_transformer.quant_flash_attn`；
- metadata 在图外生成，图内只包含主算子；
- 强制在线编译，`op_compiler` 失败会报 `KERNEL_COMPILE_FAILURE`，不会用回退二进制掩盖；
- 开启后走 ACLGraph 图模式，`GRAPH_PATH=0` 也会切到图模式；
- 单算子和 ACLGraph（`GRAPH_PATH=7`）支持 `sinks`。使用 `--super-kernel` 时，pytest 会跳过带 `sinks` 的用例。
- 其他约束与现有 ACLGraph 图模式一致。

### 3.3 过滤用例（-k）

```bash
# 精确指定单个用例
pytest test_quant_flash_attn_func_rdv.py -v -k "PA_NZ_B1_QS1_KVS512_Nq1_Nkv1_D128_SP3"

# 在 Ascend 950PR 或 950DT 上运行 100 条 MXFP8 滑动窗口用例
pytest test_quant_flash_attn_func_rdv.py -v -k "SP4_WL"

# 按 Prefill / Decode 模式
pytest test_quant_flash_attn_perf_rdv.py -v -k "Prefill"
pytest test_quant_flash_attn_perf_rdv.py -v -k "Decode"

# 按 layout 类型
pytest -v -k "PA_NZ"
pytest -v -k "BnNBsD"

# 组合过滤
pytest -v -k "PA_NZ and Prefill"

# 排除某些用例
pytest -v -k "not Decode"
```

### 3.4 常用选项

| 选项 | 作用 |
|------|------|
| `-v` | 详细输出，显示每个用例名 |
| `-s` | 不截断 stdout/stderr |
| `-x` | 遇到失败立即停止 |
| `--tb=long` | 失败时显示完整堆栈 |
| `-m ci` | 只运行 CI 标记的用例 |

---

## 4. Golden 缓存模式（--golden-mode）

测试支持将输入数据、CPU golden 输出、NPU 输出保存为 `.pt` 文件，下次运行时可以跳过数据生成，直接加载缓存执行指定步骤。

### 4.1 模式说明

| 模式 | 作用 |
|------|------|
| `all` | 全流程：生成数据 → CPU → NPU → 精度对比（**默认值**） |
| `gen` | 仅生成并保存输入数据 |
| `cpu` | 加载输入缓存 → 跑 CPU 并保存输出 |
| `npu` | 加载输入缓存 → 跑 NPU 并保存输出 |
| `compare` | 加载 CPU/NPU 缓存输出 → 精度对比 |

### 4.2 组合模式

模式支持逗号分隔组合，按 gen → cpu → npu → compare 顺序执行：

```bash
# 仅生成并保存输入数据（不跑 CPU/NPU）
pytest test_quant_flash_attn_func_rdv.py -v --golden-mode=gen

# 仅跑 NPU + 精度对比（CPU 输出从缓存加载）
pytest test_quant_flash_attn_func_rdv.py -v --golden-mode=npu,compare

# 跑 CPU + NPU（不对比）
pytest test_quant_flash_attn_func_rdv.py -v --golden-mode=cpu,npu

# 全流程（等同于 --golden-mode=all）
pytest test_quant_flash_attn_func_rdv.py -v --golden-mode=gen,cpu,npu,compare
```

### 4.3 典型工作流

**方式一：全流程一次跑完（默认）**

```bash
pytest test_quant_flash_attn_func_rdv.py -v
```

**方式二：分步执行（适合跨机器调试）**

```bash
# 第一步：生成输入数据（不跑 CPU/NPU）
pytest test_quant_flash_attn_func_rdv.py -v --golden-mode=gen

# 第二步：跑 CPU golden
pytest test_quant_flash_attn_func_rdv.py -v --golden-mode=cpu

# 第三步：在 NPU 机器上跑 NPU + 精度对比
pytest test_quant_flash_attn_func_rdv.py -v --golden-mode=npu,compare
```

### 4.4 自定义缓存目录

```bash
pytest test_quant_flash_attn_func_rdv.py -v --cache-dir=/tmp/my_cache
```

默认缓存目录为 `common/golden_cache/`。

### 4.5 缓存文件命名

每个 case 生成 3 个 `.pt` 文件：

```
golden_cache/
├── {case_name}_input.pt        # 输入数据（Q/K/V fp8 + scale + block_table）
├── {case_name}_cpu_output.pt   # CPU golden 输出（atten_out + lse）
└── {case_name}_npu_output.pt   # NPU 算子输出（atten_out + lse）
```

---

## 5. 独立脚本运行

`common/quant_flash_attn_golden.py` 也支持独立运行，同样支持 `--mode` 组合：

```bash
cd common/
python quant_flash_attn_golden.py --mode all --case-name my_case
python quant_flash_attn_golden.py --mode gen --case-name my_case
python quant_flash_attn_golden.py --mode npu,compare --case-name my_case
python quant_flash_attn_golden.py --mode cpu --case-name my_case --cache-dir=/tmp/cache
```

### 5.1 三方精度比对

pytest 侧只保留两方比对（FP32 golden vs NPU，`result_compare_method.check_result`）。
三方 cross_check（bench | third_party 分段量化参考 | NPU）只在 TTK e2e 资产层维护，
生成、回放与阈值说明见 [`tests/assets/README_cross_check.md`](../../assets/README_cross_check.md)。

---

## 6. 用例命名规则

格式：`{LAYOUT}_B{batch}_QS{Q长度}_KVS{KV长度}_Nq{Q头数}_Nkv{KV头数}_D{维度}_SP{掩码模式}[_{模式}]`

| 字段 | 含义 | 示例 |
|------|------|------|
| `PA_NZ` | kv_cache_layout = PA_NZ | `PA_NZ_B1_QS64_KVS64_...` |
| `PA_BNBD` | kv_cache_layout = PA_BNBD | `PA_BNBD_B2_QS48_KVS64_...` |
| `TND` | enable_pa = False | `TND_B1_QS128_KVS128_...` |
| `B` | batch size | `B1`, `B8` |
| `QS` | Q 序列长度 | `QS128` |
| `KVS` | KV 序列长度 | `KVS512` |
| `Nq` | Q 头数 | `Nq80` |
| `Nkv` | KV 头数 | `Nkv8` |
| `D` | Head 维度 | `D128`, `D64` |
| `SP` | `mask_mode` | `SP0`, `SP3`, `SP4` |
| `WL` / `WR` | `win_left` / `win_right` | `SP4_WL64_WR-1` |
| `Prefill` | q_scale_layout = TND | 长序列 prefill 阶段 |
| `Decode` | q_scale_layout = N2TGD | 短序列 decode 阶段 |

用例名末尾的`_SP4_WL{left}_WR{right}`表示实际掩码模式和左右窗口距离。前面的`SP0`或`SP3`来自源用例名。仅运行原有用例时使用`-k "not SP4_WL"`。

`_SP4_WINDOWS`按对称、左宽右窄、右侧无界、左侧无界各选25条。每项按名称引用已展开的源用例，并显式指定两个窗口距离，避免新增其他用例改变覆盖范围。其中 3 条滑窗用例使用 `sinks`，可用 `-k "SINK and SP4"` 筛选。

---

## 7. 参数体系

### 7.1 全部参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `B` | int | 必填 | batch size |
| `N_q` | int | 必填 | Q 头数 |
| `N_kv` | int | 必填 | KV 头数（N_q 需能被 N_kv 整除） |
| `D` | int | 必填 | Q/K头维度（64、72、128、192、256） |
| `D_v` | int | None | V头维度，`D=192`时指定为128 |
| `cu_seqlens_q` / `cu_seqlens_kv` | list或None | 必填 | 对应TND张量从0开始的累积偏移，其他布局填`None` |
| `seqused_q` / `seqused_kv` | list或None | 必填 | 各batch的有效长度，PA场景须提供`seqused_kv` |
| `enable_pa` | bool | 必填 | 是否启用 PagedAttention |
| `kv_cache_layout` | str | 必填 | `TND` / `BNSD` / `BSND` / `PA_NZ` / `PA_BNBD` / `PA_BBND` |
| `block_size` | int | 必填 | PA块大小，单位为token，例如64、128、512、1024 |
| `mask_mode` | int | 必填 | 0为无掩码，3为因果掩码，4为滑动窗口 |
| `win_left` / `win_right` | int | -1 | 模式4的左右窗口距离，-1表示该侧无界。模式0和3均须保持-1 |
| `q_scale_layout` | str | 必填 | `TND` / `N2TGD` / `BSND` / `BN2SGD` / `BNSD` |
| `p_scale` | float / None | 必填 | P 量化系数。配置 `"p_scale": [None]` 时，NPU 侧传入 `None`，CPU Golden 按 1.0 计算。用 `-k PSCALE_NONE` 筛选这些用例。 |
| `data_range_q` | float | 1.0 | Q 数据范围 |
| `data_range_k` | float | 1.0 | K 数据范围 |
| `data_range_v` | float | 1.0 | V 数据范围 |
| `enable_lse` | bool | False | 是否返回 Log-Sum-Exp |
| `enable_v_tail` | bool | False | 是否启用高精V尾块 |
| `max_seqlen_q` / `max_seqlen_kv` | int | -1 | Q与KV序列长度上界 |
| `input_layout` | str | TND | `TND` / `BNSD` / `BSND` |
| `device_id` | int | 0 | NPU 设备 ID |
| `is_contiguous` | bool | True | 输入是否 contiguous |

### 7.2 默认值机制

省略`win_left`、`win_right`、`enable_lse`和`enable_v_tail`等字段时，使用`TEST_PARAMS_DEFAULTS`中的默认值。

如需某个 case 使用非默认值，只需在 paramset 中显式指定：

```python
"MY_CASE": {
    "B": [1],
    ...
    "mask_mode": [4],
    "win_left": [64],
    "win_right": [-1],
},
```

### 7.3 参数展开

`expand_paramset_to_cases()` 对每个配置中的所有维度做笛卡尔积展开。例如：

```python
"MY_CASE": {
    "B": [1, 2],
    "D": [64, 128],
    ...
}
```

会展开为 4 个独立用例（B=1/D=64, B=1/D=128, B=2/D=64, B=2/D=128）。

---

## 8. 新增用例

在对应的 paramset 文件中添加新条目。以 `quant_flash_attn_paramset_func_rdv.py` 为例：

```python
"PA_NZ_B1_QS256_KVS512_Nq4_Nkv1_D128_SP3": {
    "B": [1],
    "N_q": [4],
    "N_kv": [1],
    "D": [128],
    "cu_seqlens_q": [[0, 256]],
    "cu_seqlens_kv": [None],
    "seqused_q": [[256]],
    "seqused_kv": [[512]],
    "max_seqlen_q": [256],
    "max_seqlen_kv": [512],
    "enable_pa": [True],
    "kv_cache_layout": ["PA_NZ"],
    "block_size": [512],
    "mask_mode": [3],
    "q_scale_layout": ["TND"],
    "p_scale": [1.0],
    "enable_lse": [False],
    "input_layout": ["TND"],
},
```

### B>1 不等长序列

Q使用TND布局且KV分页时，`cu_seqlens_q`含`B + 1`个累积偏移，`seqused_q`和`seqused_kv`各含`B`个有效长度。

```python
"PA_NZ_B4_QS160_KVS1280_Nq8_Nkv1_D128_SP3": {
    "B": [4],
    ...
    "cu_seqlens_q": [[0, 96, 224, 384, 496]],
    "cu_seqlens_kv": [None],
    "seqused_q": [[96, 128, 160, 112]],
    "seqused_kv": [[800, 1024, 1280, 960]],
},
```

### SKIP_CASES 机制

对于执行时间过长的用例，可在 paramset 文件中定义 `SKIP_CASES` 集合：

```python
SKIP_CASES = {
    "PA_NZ_B128_QS1_KVS10240_Nq1_Nkv1_D128_SP0",
    "PA_NZ_B128_QS4_KVS16384_Nq1_Nkv1_D128_SP0",
}
```

被标记的用例会自动添加 `pytest.mark.skip`，在 pytest 输出中显示为 `SKIPPED`。

---

## 9. 精度对比标准

使用"双千分之五"标准：

| 指标 | FP16 阈值 | BF16 阈值 |
|------|-----------|-----------|
| rtol（相对容差） | 0.005 | 0.0078125 |
| atol（绝对容差） | 0.000025 | 0.0001 |
| pct_thd（通过率阈值） | 99.5% | 99.5% |
| max_diff_hd（最大相对误差上限） | 10 | 10 |

判定逻辑：通过率 >= 99.5% **且** 最大相对误差 < 10 时为 Pass。

---

## 10. pytest Marker 说明

| Marker | 用途 |
|--------|------|
| `ci` | CI 流水线测试 |
| `func_rdv` | 功能正确性 RDV 测试 |
| `perf_rdv` | 性能/压力 RDV 测试 |
| `debug` | 日常调试测试 |
| `graph` | 图模式编译测试 |
| `npu_only` | 仅 NPU 执行（无 CPU golden 对比） |

---

## 11. 常见问题

| 报错 | 原因 | 解决 |
|------|------|------|
| `Unsupported Q scale layout` | q_scale_layout 值不合法 | 只支持 `"TND"` / `"N2TGD"` |
| `libhccl.so not found` | 未 source CANN 环境变量 | `source /home/user/Ascend/cann/set_env.sh` |
| `No module named 'torch_npu'` | 未安装 TorchNPU | 参考根目录 README.md 安装 PyTorch + TorchNPU |
| `No cached input: xxx_input.pt` | 缓存模式下缺少输入数据 | 先运行 `--golden-mode=gen` 生成数据 |
| `No cached CPU output` | npu/compare 模式下缺少 CPU 缓存 | 先运行 `--golden-mode=cpu` 生成 CPU 输出 |

---

## 12. 性能 Profiling（--msprof / --parse-prof / --perf-baseline）

### 12.1 概述

通过 `msprof` 工具包裹 pytest 运行，自动收集 `FusedInferAttentionScore` 算子的 profiling 数据（Duration、AI Core 时间、Cube 利用率），并支持与基线 log 进行性能回归比较。

### 12.2 一键运行 + Profiling + 报告

```bash
# 运行测试并自动收集 profiling，结束后输出报告
pytest --msprof -v -m debug

# 运行 perf_rdv 用例并收集 profiling
pytest --msprof -v -m perf_rdv
```

`--msprof` 的工作流程：

1. 快照当前目录已有的 `PROF_*` 目录
2. 用 `msprof python -m pytest ...` 包裹运行内层测试
3. 测试完成后找到新生成的 `PROF_*` 目录
4. 解析 `op_summary_*.csv`，提取 `FusedInferAttentionScore` 条目
5. 输出性能报告并归档到 `perf_output/` 目录

### 12.3 事后解析已有 PROF 目录

```bash
# 解析指定的 PROF 目录
pytest --parse-prof=./PROF_000001_20260615113759304_xxx
```

### 12.4 性能基线比较

```bash
# 运行 + profiling + 与 baseline 比较（默认 8% 阈值）
pytest --msprof --perf-baseline=./perf_baseline/perf_report_20260615113640.log -v -m debug

# 自定义阈值（5%）
pytest --msprof --perf-baseline=./perf_baseline/perf_report_xxx.log --perf-threshold=5.0 -v -m debug

# 事后解析 + 比较
pytest --parse-prof=./PROF_xxx --perf-baseline=./perf_baseline/perf_report_xxx.log
```

### 12.5 命令行选项

| 选项 | 作用 |
|------|------|
| `--msprof` | 自动用 msprof 包裹 pytest 运行，测试完成后解析 PROF 并输出报告 |
| `--parse-prof=PROF_DIR` | 解析指定的 PROF 目录（事后分析） |
| `--perf-baseline=LOG_FILE` | 性能基线 log 文件路径，与当前结果比较 Duration |
| `--perf-threshold=PERCENT` | 性能劣化阈值百分比（默认 8.0） |

### 12.6 报告输出格式

```
========================================================================================================================
  #    Duration    AI Core   Cube%  Input Shapes
------------------------------------------------------------------------------------------------------------------------
  1      21.3us     20.5us   22.4%  Q=[4, 64, 128]  K=[2, 8, 4, 512, 32]  V=[2, 8, 4, 512, 32]
  2      27.8us     27.2us   92.4%  Q=[128, 64, 128]  K=[2, 8, 512, 128]  V=[2, 8, 512, 128]
========================================================================================================================

Total: 2 entries
```

### 12.7 Baseline 比较报告

```
============================================================================================================================================
  #     Current   Baseline     Diff   Status  Input Shapes
--------------------------------------------------------------------------------------------------------------------------------------------
  1      21.3us     21.7us    -1.9%     PASS  Q=[4, 64, 128]  K=[2, 8, 4, 512, 32]  V=[2, 8, 4, 512, 32]
  2      27.8us     27.2us    +2.2%     PASS  Q=[128, 64, 128]  K=[2, 8, 512, 128]  V=[2, 8, 512, 128]
============================================================================================================================================

Total: 2 entries | PASS: 2 | FAILED: 0 | IMPROVED: 0 | NEW: 0
Threshold: 8.0%
```

| Status | 含义 |
|--------|------|
| `PASS` | Duration 变化在阈值内 |
| `FAILED` | Duration 劣化超过阈值 → pytest 退出码 1 |
| `IMPROVED` | Duration 提升超过阈值 |
| `NEW` | 当前 case 在 baseline 中不存在 |

匹配方式：按 Input Shapes（Q/K/V 的 shape 字符串）精确匹配。

### 12.8 文件归档

每次运行后，报告 log 和原始 CSV 自动归档到 `perf_output/` 目录，时间戳保持一致：

```
perf_output/
├── perf_report_20260615113640.log    # 格式化报告
└── op_summary_20260615113640.csv     # 原始 profiling 数据
```

### 12.9 建立 Baseline

1. 运行一次 profiling 生成报告：

   ```bash
   pytest --msprof -v -m debug
   ```

2. 将生成的报告拷贝到 `perf_baseline/` 目录作为基线：

   ```bash
   cp perf_output/perf_report_*.log perf_baseline/
   ```

3. 后续运行时指定该基线进行比较：

   ```bash
   pytest --msprof --perf-baseline=./perf_baseline/perf_report_20260615113640.log -v -m debug
   ```
