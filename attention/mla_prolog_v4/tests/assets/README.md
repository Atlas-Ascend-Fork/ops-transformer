# mla_prolog_v4 TTK

assets是该算子的TTK端到端测试资源目录，包含用例、接口适配、输入准备、CPU Golden、精度比较和图执行支持。

使用[ops-test-kit](https://gitcode.com/cann/ops-test-kit)的E2E模式测试本仓库的`mla_prolog_v2`公开算子。支持未量化权重，以及`qkv_quant_mode`为0、1、2、3的配置。
算子返回`q`、`descale_q`和`qr`，并原位更新`kv_cache`。TTK在模式0比较这三个输出和完整Cache，在模式1–3依次比较`q`、`descale_q`、`qr`、已写CKV、已写KR和分组descale六个槽，见[精度判据](#精度判据)。

支持Ascend 950PR/950DT和Ascend 960DT，构建目标分别为`ascend950`和`ascend960dt`。

## 被测源码定位

两份CSV的`api_name`均为`torch.ops.cann_ops_transformer.mla_prolog_v2`，`inplace_input_indexes`为`(7,)`。安装的`cann_ops_transformer`包通过`torch_extension`根据NPU型号选择`arch35`或`arch92`实现。

设置下文的`ASSETS`和`PYTHONPATH`后，可检查解析到的源码路径：

```bash
python3 -c "import mla_prolog_v4_ttk_ops as adapter; print(adapter._load_under_test().__file__)"
```

## 目录结构

下图仅列出说明文档和实现文件，用例由同目录的CSV文件提供。

```text
attention/mla_prolog_v4/tests/assets/
├── mla_prolog_v4_ttk_ops.py  # 接口参数校验和张量转换
├── spec.py  # TTK插件及钩子注册
├── impl/
│   ├── audit.py  # 计时前的契约检查与输入恢复
│   ├── audit_reference.py  # 契约检查参考实现
│   ├── eager_compat.py  # 兼容未提供eager_outputs的TTK
│   ├── golden.py  # CPU Golden的输入与输出适配
│   ├── golden_reference.py  # 普通与高精度参考实现的访问入口
│   ├── graph.py  # ACLGraph执行入口
│   ├── inputs.py  # 输入生成后的数据准备
│   ├── l2_views.py  # L2比较槽生成
│   ├── npu_preprocess.py  # 计时与图捕获前的设备预处理
│   ├── numerics.py  # 数值计算辅助函数
│   ├── reference.py  # 独立数值参考与接受规则
│   ├── transport.py  # 数据载体与存储布局传输
│   └── xpu_reference.py  # XPU参考计算
├── README.md
└── README_en.md
```

## 环境准备

准备与设备及CANN配套的Python、PyTorch、torch_npu和cannbotdsl环境，
并确保PyTorch支持用例所需的浮点数据类型。使用虚拟环境时，先激活自行创建的环境。
NPU端安装与待测版本一致的`cann_ops_transformer`包。三路比对时，NPU和XPU两端使用相同版本的ops-test-kit和`tests/assets`，并安装PyTorch、`ml-dtypes`和`en-dtypes`。

以下路径均需替换为本机实际路径：

```bash
export CANN_ROOT="/path/to/cann"
export DSL_REPO="/path/to/ops-transformer"
export TTK_REPO="/path/to/ops-test-kit"
source "$CANN_ROOT/set_env.sh"

export ASSETS="$DSL_REPO/attention/mla_prolog_v4/tests/assets"
export PYTHONPATH="$ASSETS:$TTK_REPO${PYTHONPATH:+:$PYTHONPATH}"

cd "$TTK_REPO"
python3 -m pip install -r requirements.txt
python3 -m ttk info
```

可设置`CANNBOTDSL_CACHE_DIR`复用编译缓存：

```bash
export CANNBOTDSL_CACHE_DIR="$HOME/.cache/cannbotdsl_compile"
```

未命中已安装的Native产物或编译缓存时，运行可能包含编译耗时。

在线L2比对需启动XPU服务。以下以远端CPU为例，在XPU端设置本机的`ASSETS`、`TTK_REPO`和NPU可访问的`XPU_HOST`后执行。

```bash
export PYTHONPATH="$ASSETS:$TTK_REPO${PYTHONPATH:+:$PYTHONPATH}"
python3 -m ttk.remote.server.xpu_server --bind "$XPU_HOST" --port 9090 --devices cpu
```

在NPU端将`TTK_CONFIG`设为以下配置文件的路径，并把`xpu-host`替换为XPU地址。

```yaml
remote:
  endpoints:
    - host: xpu-host
      port: 9090
```

## 运行

以下命令在ops-test-kit仓库根目录执行，并沿用环境准备中的变量。
在线L2比对使用CPU Golden和远端`torch`参考，保留TTK对各输出的默认判据。

### 校验用例

仅检查CSV和接口声明，不执行设备计算：

```bash
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --plugin "$ASSETS" --validate
```

### eager模式

```bash
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --config "$TTK_CONFIG" --provider torch \
    --plugin "$ASSETS" --devices 0 --run 1 --warmup false \
    -o mla_prolog_v4_result.csv
```

### ACLGraph模式

追加`--aclgraph`，通过`torch.compile`的`npugraph_ex`后端执行
`impl/graph.py::MlaPrologV4NumericalGraph`。默认同时执行eager和图分支，
两者分别使用CPU Golden和XPU参考进行比对。

```bash
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --config "$TTK_CONFIG" --provider torch \
    --plugin "$ASSETS" --devices 0 --aclgraph --run 1 --warmup false \
    -o mla_prolog_v4_aclgraph_result.csv
```

仅执行图分支时，在上述命令中追加`--eager=false`。

### 关闭Golden

`--golden-mode Disable`跳过Golden生成和精度比较，可用于观察设备执行情况。
成功执行不代表精度通过，精度判定显示为`SKIP`。

```bash
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --plugin "$ASSETS" --devices 0 --golden-mode Disable --run 1 --warmup false \
    -o mla_prolog_v4_execution_result.csv
```

该选项也可与`--aclgraph`组合使用。在Ascend 960DT上单独采集算子性能时，保留与`tests/assets`同级的`tests/abi`目录，使用`--plugin "$ASSETS/../abi"`和`--golden-mode Disable`，避免计入L2比较槽的处理开销。

### 选卡

使用`--devices`指定TTK设备白名单，例如`--devices 1`使用设备1。
`--device`表示使用的设备数量，不能用来指定设备编号。

其他常用参数：

- `-t <用例名>`：筛选用例。
- `--seed 42`：固定随机输入种子。
- `--dump-on-fail`：失败时保存输入、输出和Golden。

复测Ascend 960DT红线用例时，将`-i`的参数换为`"$ASSETS/mla_prolog_v4_redline.csv"`。追加`--ti=1,9`可选中模式2的`…000002`和`…000008_stride_nc_gap_64elem`，追加`--ti=6,11`可选中两条HiF8 Q用例。复现原输入时使用原运行种子。

## 保存XPU输出

按[环境准备](#环境准备)启动XPU服务。在NPU端运行以下命令，执行在线L2比对并单独保存XPU返回的结果。追加`--aclgraph`可同时验证图模式。

```bash
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --config "$TTK_CONFIG" --provider torch --plugin "$ASSETS" \
    --devices 0 --run 1 --warmup false --seed 42 \
    --dump xpu --dump-format bin -o mla_prolog_v4_xpu_result.csv
```

TTK按比较槽保存二进制数据，路径为`dump/<用例目录>/xpu_torch_<槽号>_<dtype>_shape_<维度>.bin`。例如模式2的Q反量化后保存为FP32，文件名示例为`xpu_torch_0_float32_shape_2x1x576.bin`。请保留文件名中的dtype和shape以便回放。

默认的`dump`目录位于TTK运行目录下，设置`NPU_DUMP_PATH`可替换该目录。需要同时保存输入、NPU输出、Golden和XPU结果时，将`--dump xpu`换成`--dump full`。

## 复用已保存的输入、Golden和XPU输出

先生成并保存数据，再使用相同的CSV从文件加载，避免重复生成输入和计算CPU Golden。
以下`MANUAL_DATA`应指向当前用例集专用的数据目录。

```bash
export MANUAL_DATA="$PWD/manual_data/mla_prolog_v4"

# 跳过本地NPU执行，采集远端XPU结果
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --config "$TTK_CONFIG" --provider torch \
    --plugin "$ASSETS" --seed 42 --no-prof --manual-data-dirs "$MANUAL_DATA" \
    --dump in,golden,xpu --dump-format bin

# 加载数据并执行设备计算
python3 -m ttk e2e -i "$ASSETS/mla_prolog_v4.csv" \
    --plugin "$ASSETS" --manual-data-dirs "$MANUAL_DATA" --devices 0 \
    -o mla_prolog_v4_manual_result.csv
```

已有匹配的输入和Golden时，可将准备命令中的`--dump in,golden,xpu`改为`--dump xpu`，只更新XPU槽。旧版七槽数据及模式3中已解码为浮点数的CKV、KR均需重新生成。请同步更新两端插件，首次切换版本时使用新目录。模式3的Golden槽0、3、4文件名中应含`hifloat8`。arch92的64对MIX核插件对这三个`requant`槽返回XPU占位`None`，不生成对应XPU文件。仍按六槽顺序读取，槽1为`descale_q`，槽2为可选QR，槽5为空张量。

加载数据时保持默认`--golden-mode Enable`，不与`--validate`或`--backend cpu`同用。
数据准备只指定一个输出目录；加载时按CSV的shape和dtype校验文件。
加载已有数据时不再执行输入定制钩子，随机种子和造数参数不会改变已保存的输入。
用例输入定义或参考计算发生变化后，应使用新的数据目录重新生成。

## 精度判据

`spec.py`为非空BF16和FP32输出指定`cross_check/L2`，分别比较NPU和XPU相对CPU Golden的误差。被测设备为ascend950且XPU为CPU时，XPU参考的QA和KVA投影沿归约维每16项更新一次FP32累加值。

arch92 使用64对MIX核时，CPU XPU对模式0的WKVA和模式3的WQA按完整序列长度确定分段，每16项更新FP32累加值，分段合并后舍入到BF16，再按64个元素一组计算RMSNorm。对有限输入造成的投影溢出，只对归一化涉及的异常行按2的幂缩放重算，同步调整epsilon。模式3只遍历一次Q投影，按整条序列的峰值计算`descale_q`，跳过HiF8编码和Cache计算。四种模式均读取`MLA_PROLOG_CPU_THREADS`（默认8），隔离CPU自动混合精度和次正规数清零，返回时恢复原设置。

仅在CPU主机为该目标离线准备数据时，在`--no-prof`命令中加上`--platform Ascend960DT --core-limit 64,64`。CPU后端无法自行探测目标核数。确认日志选中`MlaPrologV2Arch92Mix64Spec`，同步两端插件并重启XPU服务，每个seed使用独立的新目录生成输入、Golden和XPU。

| 输出 | 判据 |
|---|---|
| Q | 模式0、1比较BF16。模式2将E4M3FN转为FP32，按每个token、每个head乘以`descale_q`后使用`cross_check/L2`。模式3由TTK根据`hifloat8`自动选择`requant`，NPU与Golden的有符号码距大于1的元素占比不超过0.1% |
| descale_q | 非空时按FP32比较 |
| QR | 非空时按BF16比较 |
| kv_cache | 模式0比较完整Cache。模式1–3比较已写CKV、已写KR和分组descale（仅模式1非空）。模式2的CKV和KR解码为FP32后使用`cross_check/L2`。模式3的CKV和KR（槽3、4）保留HiFloat8原码，分别使用与Q相同的`requant`判据 |

形状和dtype必须满足输出契约。缺少比较上下文、比较异常或未验证的结果不能作为精度通过。
模式2按`quant_scale_kv`反量化Cache，scale为0时直接将解码值与0比较。模式3的Golden用普通精度计算CKV和KR，乘以`quant_scale_kv`后编码为HiFloat8，按原码比较。负索引对应的行填零码。两种模式均在计时和图捕获前检查scale的有限性，允许0和负数。算子主机端仅校验该张量的元数据。

在`*_compare_detail.csv`中查看各非空L2槽的`standard`、`level`和`pass`，在主结果表的`precision_metrics`中查看`requant`结果。使用`--plugin "$ASSETS"`并保留逐槽判据，避免用全局`--compare`覆盖。单独的`tests/abi`插件用于原始输出回归和性能测试。
