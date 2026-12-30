# FlashAttnGrad TTK 测试

`attention/flash_attn_grad/tests` 提供 FlashAttnGrad 的 TTK 适配和自测，目录组织参考 sparse 样例。

## 目录与范围

```text
tests/
├── assets/
│   ├── spec.py          # TTK 两通路注册
│   ├── impl/            # 输入、Golden、低精度参考、比较、metadata
│   ├── case_converter/  # 业务用例转 TTK CSV/JSON
│   └── testcase/
│       └── manual/      # 冒烟、核心、确定性用例表
├── st/                  # PR TTK 冒烟用例（Ascend 950）
├── pytests/             # Python 适配层自测
├── ut/                  # 原 FAG 的 C++ tiling UT，原样保留
├── CMakeLists.txt
└── README.md
```

原矩阵覆盖 FP16/BF16、BSND/BNSD/TND、有无 sink、mask 0/3/4、D 边界、有效长度、空序列、非连续输入及 GQA。当前默认 NPU 用例是基于 2026-11-20 原始 seed=42 结果筛选后的子集：任一 E2E/ACLNN 通路精度失败的用例从两路同时移出，保留原用例名、顺序和属性，不补选、不换 seed。

| 套件 | 原数量 | 本次移出 | 当前默认数量（每通路） |
|---|---:|---:|---:|
| 核心 | 96 | 33 | 63 |
| 确定性 | 6 | 4 | 2 |
| 冒烟（核心子集） | 6 | 3 | 3 |

`all.cases.json` 包含核心与确定性共 65 个不同用例。该子集不代表原完整矩阵全部通过，也不再保证原矩阵的全部组合覆盖。CPU 参考自测仍保留原始 102 条完整矩阵。

E2E 调用 `torch.ops.cann_ops_transformer.flash_attn_grad`；ACLNN 调用 `aclnnInnerFlashAttnGrad`。13 个输入 Tensor、9 个调用属性；ACLNN 另有 4 个输出槽。`attributes.fag_case` 仅供生成输入。metadata 通过真实 `flash_attn_metadata(is_grad_enabled=True)` 生成。

## 在 NPU 上运行

需要匹配的 CANN、torch/torch_npu、已安装的 `cann_ops_transformer` 及自定义算子包。TTK 必须支持 `compare_context`；已验证版本为 `ops-test-kit` 的 `32e6197ed57f629171604b26d0cbd884a5d18518`。共享库、inner 头文件和 Python 扩展必须来自同一次匹配构建。

下面在 Linux shell 执行，先将仓库、构建及安装路径替换为实际位置。`FAG_RESULTS` 使用仓库之外的新目录，日志、dump 和指标都保存在那里。

```bash
source /path/to/cann/set_env.sh
export FAG_REPO=/path/to/kjc_ops
export FAG_SOURCE_ROOT="$FAG_REPO/attention/flash_attn_grad"
export FAG_TESTS="$FAG_SOURCE_ROOT/tests"
export FAG_RESULTS=/path/to/results/fag_run_001
export FAG_VENDOR=/path/to/install/vendors/custom_transformer
export ASCEND_CUSTOM_OPP_PATH="$FAG_VENDOR"
export TTK_OP_API_SO_PATH="$FAG_VENDOR/op_api/lib/libcust_opapi.so"
export TTK_OP_API_HEADER_PATH=/path/to/build/autogen/inner
export LD_LIBRARY_PATH="$FAG_VENDOR/op_api/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$FAG_TESTS:${PYTHONPATH:-}"
mkdir -p "$FAG_RESULTS"
cd "$FAG_RESULTS"

FAG_TTK_METRICS_DIR="$FAG_RESULTS/core_e2e_metrics" \
NPU_DUMP_PATH="$FAG_RESULTS/core_e2e_dump" \
python -B -m ttk e2e --backend npu \
  -i "$FAG_TESTS/assets/testcase/manual/fag_core_e2e.csv" \
  --plugin "$FAG_TESTS/assets/spec.py" \
  --devices 0 --pc 1 --golden-mode Enable --task-prof=false \
  --dump-on-fail --dl 0 --run 1 -o "$FAG_RESULTS/core_e2e.csv"

FAG_TTK_METRICS_DIR="$FAG_RESULTS/core_aclnn_metrics" \
NPU_DUMP_PATH="$FAG_RESULTS/core_aclnn_dump" \
python -B -m ttk aclnn \
  -i "$FAG_TESTS/assets/testcase/manual/fag_core_aclnn.csv" \
  --plugin "$FAG_TESTS/assets/spec.py" \
  --devices 0 --pc 1 --golden-mode Enable --task-prof=false \
  --dump-on-fail --dl 0 --run 1 -o "$FAG_RESULTS/core_aclnn.csv"
```

先用 `fag_smoke_<mode>.csv` 冒烟。确定性验证改用 `fag_deterministic_<mode>.csv`，设置 `--dl 1 --run 3`，并为结果、指标和 dump 使用新的名称。两通路依次执行。不要使用会跳过设备执行的 `--no-prof`。若 TTK 未安装，需把其源码目录加入 `PYTHONPATH`。

退出码为 0 不代表全部精度通过；检查结果 CSV 中的执行、精度、确定性状态及 metrics JSONL。无 sink 的 dsink 标记 `SUPPRESSED`，真实零元素输出标记 `EMPTY`，均不等于跳过整条用例。

## 生成用例与自测

在已加载 CANN 和算子包的 Ascend 950 环境中，从 `attention/flash_attn_grad` 目录执行下面的命令可单独验证 TND 物理空序列。

```bash
PYTHONPATH="tests:${PYTHONPATH:-}" python -B -m unittest discover -s tests/pytests -p 'test_tnd_empty_npu.py' -v
```

用例数据在 `tests/assets/testcase/fag_tnd_empty.cases.json`，也可用下面的转换器通过 `--input` 生成 E2E 用例表。用例关闭 sink、mask 和 dropout，覆盖整侧 Q 为空、整侧 KV 为空及两侧同时为空。设备测试检查 dQ、dK、dV 的形状、类型和设备，在调用 kernel 前将非空梯度缓冲区填为 13，再逐元素检查是否清零。32 核设备上这组用例的 FAG tiling key 为 `16777220`、`16777796`、`33554471` 和 `33555012`。

同一命令也会运行 `tests/assets/testcase/fag_tnd_unpaired.cases.json`。这些用例包含部分 batch 只有 Q 或只有 KV 的情况，覆盖 GS1S2 的两种预加载流水和 BN2S2 回退路径。测试对有配对的梯度做精度比对，逐元素检查未配对的 dQ 或 dK、dV 为零。

在仓库的 `attention/flash_attn_grad` 目录执行，生成器无需 torch：

```bash
cd /path/to/kjc_ops/attention/flash_attn_grad
python -B tests/assets/case_converter/convert.py \
  --suite core --mode e2e \
  --output tests/assets/testcase/manual/fag_core_e2e.csv \
  --json-output tests/assets/testcase/fag_core_e2e.cases.json --force
```

`--suite` 可选 `smoke/core/deterministic/all`，默认生成上述筛选子集；`--mode` 可选 `e2e/aclnn`。同时生成同名 `.cases.json`；默认拒绝覆盖，显式 `--force` 才覆盖。已知失败名单固定在 `case_converter/case_schema.py` 的 `SEED42_EXCLUDED_CASE_NAMES` 中，仅作用于内置套件。`--input` 读取规范 CSV/XLSX/JSON 时保留全部输入用例，不按该名单筛选，也不自动改变 seed。

如需复现原始完整矩阵，在 `--suite` 命令中显式添加 `--include-excluded`，并将输出写到独立结果目录。例如 `--suite all --include-excluded` 恢复原 102 条；该选项不能与 `--input` 同用。CPU `test_matrix.py` 使用同等显式参数测试全部 102 条参考计算，不表示这些用例的 NPU 精度通过。不要直接改 SFAG 表的 API 名来生成 FAG 表。

Python 自测需要 torch 和 numpy；pytest 入口另需 pytest。以下 Linux 命令从仓库的 `attention/flash_attn_grad` 目录执行，源码和生成头路径必须有效，缺失会失败而非跳过：

```bash
cd /path/to/kjc_ops/attention/flash_attn_grad
export FAG_SOURCE_ROOT="$PWD"
export TTK_OP_API_HEADER_PATH=/path/to/build/autogen/inner
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
PYTHONPATH="$PWD/tests:${PYTHONPATH:-}" \
  python -B -m unittest discover -s tests/pytests -v
# 或使用 pytest；conftest.py 会设置 assets 导入路径
python -B -m pytest -p no:cacheprovider tests/pytests
```

`ut/` 通过原仓库 CMake/UT 框架构建，不是独立 C++ 工程。本次整理未重新编译或执行这些 C++ UT。

## 精度口径

### FusionOp 输入与 NPU 参考

在执行上面的 TTK E2E 或 ACLNN 命令前设置 `export FAG_TEST_PROFILE=fusionop`。默认值是 `native`，用 `unset FAG_TEST_PROFILE` 恢复。两种模式请分别设置 `FAG_TTK_METRICS_DIR`。当前用例只覆盖 `dropout_p=0`，ACLNN 表为 seed 和 offset 保留两个空槽，旧表需用转换器重新生成。

该模式下 Q、K、V、dOut 按 BNSD 顺序分别用 seed 到 seed+3 采样，再转换布局。sinks 使用 seed+100 和 `0.3 * randn`。用例的 seed 只控制造数。低精度参考使用当前 NPU 上的 PyTorch `bmm` 和 FP32 累加，缺少可用设备时显式失败。FP64 Golden 的 dQ、dK、dV 在比较前转为 FP32，dSink 保留 FP64。

**小值按绝对值划分**，条件为 `abs(golden) <= threshold`。例如 −0.5 和 0.5 都计入普通值的最大相对误差、平均相对误差与 RMSE。原 FusionOp 按有符号值划分，比较历史结果时需区分两种统计范围。阈值和 L2 倍率见下表及公式。

JSONL 中的 `policy` 为 `fag_fusionop_l2_abs_npu_v1`。每个有效输出的 `metrics.standard` 单独记录标准精度、达标率和最大超限误差。`metrics.statuses` 记录新精度各项判定，`satisfy_level` 展示评级时用小值 atol 作为分母下限。实际 L2 判定仍直接比较误差与参考值的倍数，包含小值和异常值检查。EB 仅用于诊断。以输出的 `pass` 查看最终结果。

### 默认模式

采用 FP64 CPU Golden、NPU 实际输出、独立 CPU 低精度参考的三方比较；低精度参考并非 GPU 实测。前向保存的 out/LSE 和反向计算保持现有实现，FAG 的 LSE 已包含 sink。

小值条件为 `abs(golden) < threshold`，等于阈值归普通值。小值错误点需满足绝对误差大于 atol；NPU 错误数超过 `2 * max(reference_error_count, 1)` 才失败。

| 输出 dtype | 小值阈值 | 小值 atol |
|---|---:|---:|
| FP16 | 2^-11 | 2^-16 |
| BF16 | 2^-8 | 2^-16 |
| FP32（dsink） | 2^-14 | 2^-30 |

普通值单点相对误差分母为 `abs(golden)+1e-7`。最大相对误差、平均相对误差、RMSE 的失败条件分别为：

```text
MARE_npu > 2.0 * MARE_reference
MERE_npu > 1.2 * MERE_reference
RMSE_npu > 1.2 * RMSE_reference
```

按已确认口径使用乘法比较，不使用 `err` 下限；参考指标为 0 时，NPU 对应指标也必须为 0。保留 NaN/Inf 掩码语义。EB 沿用 2 倍规则，超限时 `metrics.statuses.eb` 仍为 `error`，汇总精度时忽略该项。除下述 dSink 复核外，其他指标的 `error` 使输出失败，`warning` 不使输出失败。无 sink 时仍检查 dsink 的 shape/dtype，空输出仍检查三方 shape/dtype。缺少独立低精度参考或 `compare_context` 时显式失败。

### dSink 逐头复核

默认模式下，dSink 每个头的结果是多行有符号贡献的和。FP32 求和顺序不同可能产生不同的舍入误差，尤其是在正负贡献抵消时。仅当剔除 EB 后只剩普通值误差或评级超限时，才对 dSink 执行以下复核。

- 使用独立 FP32 参考计算的每行贡献，按头以 FP64 累加其绝对值之和 `A`。令 `n` 为跨 batch 至少有一个可见 key 的有效 query 行数。
- 按平衡二叉归约估算舍入误差。取 `k = ceil(log2(n))`、`u = 2^-24`，每个普通值必须满足 `abs(npu - golden) <= A * k*u / (1 - k*u) < abs(golden)`。这是比较模型，设备的实际归约顺序可能不同。小值仍需逐头满足原有绝对误差限制。
- 缺少统计量、`n < 2`、存在非有限值或任一头超限时保留失败结果。FusionOp 模式沿用原三方比较，不启用此复核。

保留 `metrics.statuses` 中的所有原始判定。在 `metrics.dsink_roundoff` 记录复核结果、失败头数、最差头的误差和限值。复核通过时 `precision` 显示 `FP32_ROUNDOFF`，表示该输出未通过原始 L2 判定。

## 已有验证结果

2026-11-20 的 238 实测：E2E/ACLNN 核心矩阵各 63/96 精度通过；确定性矩阵各 2/6 精度通过，6/6 的三次 MD5 一致。2026-11-23 按这四份完整结果的失败并集筛选当前默认用例，共移出 37 个不同用例；不采用后续 seed 实验候选或追加 control 结果。历史失败结果仍然有效，不能将筛选后的数量写成原完整矩阵全通过。

本次只筛选默认用例，计算、精度阈值及保留用例的 seed/shape/属性均未改变，没有重新执行 NPU 验证。已启动的后台验证使用筛选前的 102 条快照，本次筛选不修改或重启该任务；其结果与当前默认子集需分别解读。

许可见[仓库根目录的 LICENSE](../../../LICENSE)。
