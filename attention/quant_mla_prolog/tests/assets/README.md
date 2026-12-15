# quant_mla_prolog TTK

assets是该算子的TTK端到端测试资源目录，包含用例、接口适配、输入准备、CPU Golden、精度比较和图执行支持。

使用[ops-test-kit](https://gitcode.com/cann/ops-test-kit)的E2E模式测试本仓库的`quant_mla_prolog`公开算子。
TTK调用`torch.ops.cann_ops_transformer.quant_mla_prolog`，算子原位更新`kv_cache`。L2插件依次比较八个槽位，包括`q`、`descale_q`、`qr`、`descale_qr`、已写KV、已写KR、KV组descale和未写存储保护结果。

| 权重量化 | `w_qr_quant_mode` | 支持的`qkv_quant_mode` |
| --- | --- | --- |
| MXFP8 | 1 | 0、1、2 |
| HiF8 | 2 | 0、3 |
| HiF4 | 3 | 0、2 |

## 被测源码定位

请安装待测版本构建的Torch扩展wheel。`quant_mla_ttk_ops.py`通过已安装的算子，按输入所在设备选择DSL实现。

设置下文的`ASSETS`和`PYTHONPATH`后，可检查解析到的源码路径：

```bash
python3 -c "import quant_mla_ttk_ops as adapter; print(adapter._resolve_sample_file())"
```

## 目录结构

下图仅列出说明文档和实现文件，用例由同目录的CSV文件提供。

```text
attention/quant_mla_prolog/tests/assets/
├── quant_mla_ttk_ops.py  # 被测接口适配与源码加载
├── spec.py  # TTK插件及钩子注册
├── impl/
│   ├── audit.py  # 计时前的契约检查与输入恢复
│   ├── audit_reference.py  # 契约检查参考实现
│   ├── compare.py  # 精度比较、接受判定与结果展示
│   ├── eager_compat.py  # 兼容缺少eager输出钩子的TTK版本
│   ├── golden.py  # CPU Golden的输入与输出适配
│   ├── golden_reference.py  # 普通与高精度参考实现的访问入口
│   ├── graph.py  # ACLGraph执行入口
│   ├── inputs.py  # 输入生成后的数据准备
│   ├── npu_preprocess.py  # 计时与图捕获前的设备预处理
│   ├── pytest_reference.py  # 独立数值参考与接受规则
│   ├── quant_l2_reference.py  # L2数学Golden与torch三方参考
│   ├── quant_l2_views.py  # 设备数值视图、HiF8原码和存储保护
│   └── transport.py  # 数据载体与存储布局传输
├── README.md
└── README_en.md
```

## 环境准备

准备与设备及CANN配套的Python、PyTorch、torch_npu和cannbotdsl环境，
并确保PyTorch支持用例所需的浮点数据类型。使用虚拟环境时，先激活自行创建的环境。

以下路径均需替换为本机实际路径：

```bash
export CANN_ROOT="/path/to/cann"
export DSL_REPO="/path/to/ops-transformer"
export TTK_REPO="/path/to/ops-test-kit"
source "$CANN_ROOT/set_env.sh"

export ASSETS="$DSL_REPO/attention/quant_mla_prolog/tests/assets"
export PYTHONPATH="$ASSETS:$TTK_REPO${PYTHONPATH:+:$PYTHONPATH}"

cd "$TTK_REPO"
python3 -m pip install -r requirements.txt
python3 -m ttk info
```

用例使用E8M0和HiFloat8语义数据类型，需要安装提供相应NumPy数据类型的`en-dtypes`：

```bash
python3 -m pip install "en-dtypes>=0.0.4"
```

可设置`CANNBOTDSL_CACHE_DIR`复用编译缓存：

```bash
export CANNBOTDSL_CACHE_DIR="$HOME/.cache/cannbotdsl_compile"
```

未命中已安装的Native产物或编译缓存时，运行可能包含编译耗时。

## 运行

以下命令在ops-test-kit仓库根目录执行，并沿用环境准备中的变量。
L2比较需在`ttk.conf.yaml`的`remote.endpoints`中配置Torch XPU服务，也可通过`--config "$TTK_CONFIG" --provider torch`指定。两端需使用相同的插件和低精度类型依赖。

### 校验用例

仅检查CSV和接口声明，不执行设备计算：

```bash
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --validate
```

### 红线用例

`quant_mla_prolog_redline.csv`共25条用例。TTK 的`--ti` 从0开始按数据行编号，不计表头，区间包含两端。若调整用例顺序，请重新核对索引。

| 用例 | 筛选参数 | 适用设备 |
| --- | --- | --- |
| MXFP8 15条、HiF8 4条 | `--ti=0-18` | Ascend 950PR/950DT、Ascend 960DT |
| HiF4 6条 | `--ti=19-24` | 仅Ascend960DT |

在Ascend 950PR/950DT上运行红线表时，请指定`--ti=0-18`，避免执行HiF4用例。在Ascend 960DT上可用以下命令单独运行6条HiF4用例。

```bash
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog_redline.csv" \
    --plugin "$ASSETS" --ti=19-24 --devices 0 --run 1 --warmup false \
    -o quant_mla_prolog_hif4_redline_result.csv
```

### eager模式

```bash
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --devices 0 --run 1 --warmup false \
    -o quant_mla_prolog_result.csv
```

### ACLGraph模式

追加`--aclgraph`，通过`torch.compile`的`npugraph_ex`后端执行
`impl/graph.py::QuantMlaPrologNumericalGraph`。默认同时执行eager和图分支，
两者分别使用同一套L2精度判据。

```bash
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --devices 0 --aclgraph --run 1 --warmup false \
    -o quant_mla_prolog_aclgraph_result.csv
```

仅执行图分支时，在上述命令中追加`--eager=false`。

### 关闭Golden

`--golden-mode Disable`跳过Golden生成和精度比较，可用于观察设备执行情况。
成功执行不代表精度通过，精度判定显示为`SKIP`。

```bash
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --devices 0 --golden-mode Disable --run 1 --warmup false \
    -o quant_mla_prolog_execution_result.csv
```

该选项也可与`--aclgraph`组合使用。

### 选卡

使用`--devices`指定TTK设备白名单，例如`--devices 1`使用设备1。
`--device`表示使用的设备数量，不能用来指定设备编号。

其他常用参数：

- `-t <用例名>`：筛选用例。
- `--seed 42`：固定随机输入种子。
- `--dump-on-fail`：失败时保存输入、输出和Golden。

## 复用已保存的输入与Golden

先生成并保存数据，再使用相同的CSV从文件加载，避免重复生成输入和计算CPU Golden。
以下`MANUAL_DATA`应指向当前用例集专用的数据目录。

```bash
export MANUAL_DATA="$PWD/manual_data/quant_mla_prolog"

# 准备数据，不执行设备计算
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --no-prof --manual-data-dirs "$MANUAL_DATA" \
    --dump in,golden,xpu --dump-format pt

# 加载数据并执行设备计算
python3 -m ttk e2e -i "$ASSETS/quant_mla_prolog.csv" \
    --plugin "$ASSETS" --manual-data-dirs "$MANUAL_DATA" --devices 0 \
    -o quant_mla_prolog_manual_result.csv
```

加载数据时保持默认`--golden-mode Enable`，不与`--validate`或`--cpu`同用。
数据准备只指定一个输出目录；加载时按CSV的shape和dtype校验文件。
加载已有数据时不再执行输入定制钩子，随机种子和造数参数不会改变已保存的输入。
用例输入定义或参考计算发生变化后，应使用新的数据目录重新生成。

## 精度判据

HiF4在`return_qr=True`时使用以下判据。槽位从0开始编号，`return_qr=False`时跳过两个空槽。

- 槽2（`qr`）按低4位、高4位的顺序，将每个字节拆成两个有符号的HiF4量化结果。插件将结果映射为比较码，直接使用TTK的HiFloat8 `requant`判据，无需将QR重新量化为HiFloat8。
- 槽3（`descale_qr`）比较反量化后的QR。NPU和XPU分别使用各自的QR和scale位模式，以FP32解码后转为BF16，与CPU高精度FP32参考值进行`cross_check/L2`三方比较。FP32载体中的scale位模式不单独判定。

HiF8 Q（`qkv_quant_mode=3`）使用`requant`，未写存储保护结果使用`binary_equal`，其余非空数值输出使用`cross_check/L2`。

CPU Golden的高精度计算中，MXFP8和HiF8均使用FP64执行投影和归一化。HiF4的QA、QB投影和归一化使用FP32，KVA投影使用FP64累加后转回FP32。

## MXFP8和HiF8原始输出的精度判据（`--plugin "$ASSETS/../abi"`）

精度比较由`impl/compare.py`调用`impl/pytest_reference.py`中的
`compare_for_acceptance`，统一组织双方比较、三方比较及接受判定。
`descale_qr`按权重量化模式使用E8M0原始码或FP32 scale判据。

日志中的“数值判定结果”记录名称、通过状态、是否参与最终判定及接受路线。
诊断项不通过不一定否决输出，参与最终判定的接受项必须通过。

| 输出 | 判据 |
|---|---|
| Q | qkv模式0、1使用BF16混合误差判据；模式2使用E4M3FN码距；模式3使用HiFloat8量化前参考 |
| descale_q | FP32 scale混合误差判据；不启用时验证空输出 |
| QR | 按权重量化模式使用E4M3FN或HiFloat8判据；关闭时验证空输出 |
| descale_qr | MXFP8使用E8M0原始码，HiFloat8使用FP32 scale判据 |
| kv_cache | 按有效索引比较更新区域；模式1分别检查KV、KR和descale；未更新逻辑区域逐字节核对 |

形状和dtype必须满足输出契约。缺少比较上下文、比较异常或未验证的结果不能作为精度通过。
TTK展示的匹配率与最终接受状态分别记录；双方匹配率不等于三方接受结果。
`--compare close`不会替换插件内定义的接受规则。
