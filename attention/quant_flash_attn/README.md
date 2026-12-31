# QuantFlashAttn

## 产品支持情况

| 产品 | 是否支持 |
|:-----|:--------:|
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

各产品支持的量化模式见[功能说明](#功能说明)，完整参数与约束见[接口文档](./docs/torchapi_quant_flash_attn.md)。

## 功能说明

- 算子功能：基于FlashAttention算法实现量化self-attention（自注意力）计算。算子不单独使用，须与`quant_flash_attn_metadata`配套：metadata完成分核调度与逐核任务区间编码，主算子按metadata执行计算。两者入参必须保持一致，否则行为未定义。

- 各产品支持的量化模式：
  - <term>Ascend 960DT系列产品</term>：支持[MXFP8](#mxfp8规格差异)（`quant_mode=1`）和HiF4（`quant_mode=10`）。HiF4场景下，Q/K/V均采用HiF4量化，P采用FP8_E4M3量化。
  - <term>Ascend 950PR&950DT系列产品</term>：支持HIF8、MXFP8和FP8。FP8场景下，Q/K采用per-token-head量化，V采用per-head量化。
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：支持INT8。

- 计算公式：

  反量化阶段，将量化输入转换到高精度浮点域：

  $$
  Q_{fp} = Q_{quant} \times q\_descale,\quad K_{fp} = K_{quant} \times k\_descale,\quad V_{fp} = V_{quant} \times v\_descale
  $$

  注意力计算阶段：

  $$
  Attention(Q_{fp},K_{fp},V_{fp}) = Softmax(softmax\_scale \cdot Q_{fp} K_{fp}^{T} + mask) V_{fp}
  $$

  其中$softmax\_scale$省略时取$1/\sqrt{d}$，$Q \in (Q_S, Q_N, D)$，$K, V \in (KV_S, KV_N, D)$，$D$为head dim。FlashAttention算法将$Q_S \times KV_S$的注意力矩阵按块（tile）分块计算，避免实例化完整注意力矩阵，显存复杂度由$O(Q_S \cdot KV_S)$降至$O(tile_M \cdot tile_N)$，其中$tile_M$、$tile_N$分别为Q方向与KV方向的分块大小（见[§3 基本块](#3-基本块)）。

  概率量化阶段：softmax结果P不落盘，量化后直接参与第二次矩阵乘。scale的施加方式随量化模式不同：

  - **MXFP8**：P与V各自的分块e8m0 scale作为矩阵乘入参传入（`MatmulFullMX`），由硬件在乘加过程中应用，无需事后按`p_scale`、`v_descale`还原。
  - **HIF8、FP8、INT8**：scale不作为矩阵乘入参生效（HIF8复用MX接口但传入占位scale），累加在低精度或整型域完成，取回后在vector侧按`p_scale`、`v_descale`还原。

  `p_scale`同时参与对数域计算（softmax初值偏移为`-ln(p_scale)`），其取值须为有限正数。

符号说明：

| 符号 | 含义 |
|:-----|:-----|
| B | batch size |
| Q_S、Q_N、Q_T | Q的序列长度、head数，以及变长拼接后（TND）的总token数 |
| KV_S、KV_N、KV_T | KV的序列长度、head数，以及变长拼接后（TND）的总token数 |
| D、DV | QK的head dim与V的head dim，MXFP8场景下的取值组合见[MXFP8规格差异](#mxfp8规格差异) |
| g | Q_N / KV_N，即每个KV head共享的Q head数 |
| Q方向、KV方向 | 注意力矩阵的行、列方向，对应tile_M与tile_N的切分方向 |

部分图表与代码字段沿用S1、S2的写法，二者分别指Q_S与KV_S（如`Config`模板参数名`S1Aligned128`）。

- 量化模式：

| quant_mode | 枚举 | Q/K/V量化粒度与系数量 | P量化 | 模板 | 架构 |
|:-----------|:-----|:---------------------|:-------|:-----|:-----|
| 0 | `A8C8_QKV_HIF8_P_PER_TENSOR_SOFTMAX_FP32` | HIF8，per-tensor；系数FLOAT32，q/k/v_descale均为1D | per-tensor，softmax中间量FP32 | `op_kernel/arch35/quant_flash_attn_kernel_hif8.h` | arch35 |
| 1 | `A8C8_QKV_MXFP8_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32` | MXFP8，分块e8m0；系数FLOAT8_E8M0，每64元素一组（4D~6D） | per-tensor FP8_E4M3 | `op_kernel/arch35/quant_flash_attn_kernel_mxfp8.h`<br>`op_kernel/arch92/quant_flash_attn_kernel_mxfp8_arch92.h`<br>`op_kernel/arch92/quant_flash_attn_kernel_mxfp8_nd_arch92.h` | arch35、arch92 |
| 6 | `A8C8_QK_FP8_E4M3_PER_TOKEN_HEAD_V_FP8_E4M3_PER_HEAD_P_FP8_E4M3_PER_TENSOR_SOFTMAX_FP32` | Q/K为FP8_E4M3 per-token-head，V为FP8_E4M3 per-head；系数FLOAT32，q/k_descale为2D/3D，v_descale为1D | per-tensor FP8_E4M3 | `op_kernel/arch35/quant_flash_attn_kernel_fp8.h` | arch35 |
| 10 | `A4C4_QKV_HIF4_P_FP8_E4M3_SOFTMAX_FP16` | HiF4；系数HIFLOAT4_SCALE，每64元素一组（4D/5D） | per-tensor FP8_E4M3，softmax中间量FP16 | `op_kernel/arch92/quant_flash_attn_kernel_hifp4.h` | arch92 |
| 12 | `A8C8_QK_INT8_PER_TOKEN_HEAD_V_INT8_PER_HEAD_P_INT8_PER_TENSOR` | Q/K为INT8 per-token-head，V为INT8 per-head；系数FLOAT，q/k_scale比输入少一维，v_scale为(KV_N,) | per-tensor INT8 | `op_kernel/arch22/quant_flash_attn_kernel_int8.h` | arch22 |

  本文正文以arch35（Ascend 950）为主线；arch92（Ascend 960DT）和arch22的实现差异见[§2.4](#24-kernel侧)。

- 支持范围：

| 能力 | 取值 | 说明 |
|:-----|:-----|:-----|
| `layout_q` / `layout_out` | BSND、BNSD、TND、NTD | 输入与输出的排布，`layout_out`须与`layout_q`匹配 |
| `layout_kv` | BSND、BNSD、TND、PA_BBND、PA_BNBD、PA_NZ | 前三种为连续KV，后三种为分页KV；各模式支持范围不同，见[§1.2](#12-pagedattention场景及layout_kv取值) |
| `mask_mode` | 0（NO_MASK）、3（CAUSAL）、4（SLIDING_WINDOW） | 支持的模式见[MXFP8规格差异](#mxfp8规格差异)，掩码和窗口参数的取值见第1.5节。 |
| `sinks` | 可选（受产品和量化模式限制） | 传入时参与softmax分母的max与sum计算。MXFP8场景下各产品的支持情况见[MXFP8规格差异](#mxfp8规格差异) |
| `return_softmax_lse` | 可选 | 输出每行的log-sum-exp |
| `v_tail`参数组 | 可选 | 高精V尾块，用于V分段精度补偿 |
| Dropout参数组 | 可选 | `dropout_p`、`seed`、`offset`。仅Ascend 950PR&950DT系列产品的HIF8非分页KV前向场景支持开启Dropout。 |
| 量化数据类型 | HIF8、MXFP8、FP8_E4M3、HiF4、INT8 | 由`quant_mode`决定 |

- 前置依赖：调用本算子前必须先调用`quant_flash_attn_metadata`生成metadata并传入。metadata记录AICore/AIVCore的任务切分结果；在TND排布或传入`seqused_q`/`seqused_kv`的变长场景下，metadata还携带逐batch的调度信息。

### MXFP8规格差异

- <term>Ascend 960DT系列产品</term>：MXFP8（`quant_mode=1`）对应arch92。Q/K和V的头维度必须相同（`D=DV`），取值为64、72、128或256。不支持Attention Sink，`sinks`须为`None`。仅支持`mask_mode=0`和`mask_mode=3`，不支持滑动窗口。
- <term>Ascend 950PR&950DT系列产品</term>：MXFP8（`quant_mode=1`）对应arch35。支持`D=DV`且取值为64、72、128、256或512，也支持`D=192`、`DV=128`的非对称组合。`sinks`为可选参数。prefill和decode均支持`mask_mode=0`、`3`和`4`（滑动窗口）。

## Quick Start

### 1. custom包编译与安装

`quant_flash_attn`与`quant_flash_attn_metadata`须同时编译，主算子的tiling key依赖metadata的编码口径：

```bash
# 前置：加载 CANN 环境
source ${CANN_DIR}/cann/set_env.sh

# 清理历史构建产物（避免残留影响增量编译）
rm -rf ./build ./build_out
rm -rf ${CANN_DIR}/vendors

# 编译（同时生成 metadata 与主算子）
bash build.sh --pkg --soc=ascend950 --ops=quant_flash_attn,quant_flash_attn_metadata

# 安装
cd build_out
./cann-ops-transformer-*.run --install-path=${CANN_DIR}
```

### 2. torch扩展包构建与安装

使用torch接口前必做。在仓根目录构建torch扩展whl并安装：

```bash
# 前置：加载 CANN 环境
source ${CANN_DIR}/cann/set_env.sh

# 清理 torch 扩展缓存（~ 为当前用户 home，需与安装/运行 torch 的用户一致）
rm -rf ~/.cache/torch_extensions/*

# 构建 torch 扩展 whl（包名 cann_ops_transformer，whl 输出至 build_out/）
bash build.sh --torch_extension --soc=ascend950

# 安装
python3 -m pip install build_out/*.whl --force-reinstall --no-deps
```

**安装后验证**：

```bash
python3 -c "from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata; print('ok')"
```

### 3. 接口调用

- **torch接口**（`quant_flash_attn_metadata` + `quant_flash_attn`的函数原型、参数说明、约束说明）：[torchapi_quant_flash_attn.md](./docs/torchapi_quant_flash_attn.md)

调用分两步：先用`quant_flash_attn_metadata`生成负载均衡metadata，再调用`quant_flash_attn`主算子。完整调用示例（含代码）见接口文档的[调用示例](./docs/torchapi_quant_flash_attn.md)章节。

导入路径与安装包名一致：

```python
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata
```

### 4. NPU上板运行算子精度测试

前置：加载CANN与已安装custom包的环境：

```bash
source ${CANN_DIR}/cann/set_env.sh
source ${CANN_DIR}/vendors/custom_transformer/bin/set_env.bash
```

按量化模式分别执行仓库内pytests：

```bash
cd attention/quant_flash_attn/tests/pytest/qfa_mxfp8_test
python3 -m pytest test_quant_flash_attn_func_rdv.py -v

# 其余量化模式
cd ../qfa_hif8_test  && python3 -m pytest test_quant_flash_attn_func_rdv.py -v
cd ../qfa_fp8_test   && python3 -m pytest test_quant_flash_attn_fp8_func_rdv.py -v
cd ../qfa_int8_test  && python3 -m pytest test_quant_flash_attn_int8_func_rdv.py -v
```

各用例集的组织方式与参数矩阵见对应目录下的`README.md`。用例的期望结果由CPU golden生成，比对判据见`tests/assets/impl/`。

### 5. 性能测试

性能用例集为各`qfa_*_test`目录下的`*_perf_rdv.py`，通过环境变量选择case范围，使用msprof采集：

```bash
cd attention/quant_flash_attn/tests/pytest/qfa_mxfp8_test

# msprof 采集（decode 场景取冷启第一次，prefill 场景取 5 次的后 4 次均值）
msprof --output=./prof_out python3 -m pytest test_quant_flash_attn_perf_rdv.py
```

采集结果解析取`op_summary_*.csv`的`Task Duration(us)`，统计时排除AICPU侧的`quant_flash_attn_metadata`算子。

### 6. 运行tiling单元测试

UT用例默认不参与编译，需通过`-u`显式开启。op_host侧UT包含tiling与infershape两类用例：

```bash
# 编译并执行 op_host 侧 UT
bash build.sh -u --ophost --soc=ascend950

# 仅编译不执行
bash build.sh -u --noexec --ophost --soc=ascend950
```

执行成功时gtest输出`[  PASSED  ] n tests.`。

用例定义：

| 用例文件 | 覆盖范围 |
|:---------|:---------|
| `tests/ut/op_host/arch35/test_quant_flash_attn_tiling.csv` | Ascend 950的tiling用例集 |
| `tests/ut/op_host/arch35/test_quant_flash_attn_vtail_tiling.cpp` | Ascend 950的VTail tiling用例 |
| `tests/ut/op_host/arch92/test_quant_flash_attn_tiling.csv` | Ascend 960DT的tiling用例集 |
| `tests/ut/op_host/arch92/test_quant_flash_attn_hifp4_decode_tiling.cpp` | Ascend 960DT的HiF4 decode tiling用例 |
| `tests/ut/op_host/arch92/test_quant_flash_attn_vtail_tiling.cpp` | Ascend 960DT的VTail tiling用例 |
| `tests/ut/op_host/arch22/test_quant_flash_attn_tiling.csv` | Atlas A2/A3的INT8 tiling用例集 |
| `tests/ut/op_host/arch22/test_quant_flash_attn_int8_schedule_tiling.cpp` | INT8调度tiling用例 |
| `tests/ut/op_host/test_quant_flash_attn_shape_infershape.cpp` | inferShape用例 |
| `tests/ut/op_host/test_quant_flash_attn_dtype_infershape.cpp` | inferDtype用例 |

## 开发者指南

### 1. 基础概念

#### 1.1 量化模式与反量化粒度

- 量化注意力的核心是三组反量化系数：Q/K的系数决定`Q·K^T`的数值域，V的系数决定输出累加的数值域，P的系数决定softmax结果的量化精度。
- **per-tensor**：整张tensor共用一个scale，形状为 (1,)。
- **per-token-head**：每个(token, head)一个scale，形状 (Q_T, Q_N) 等，适配Q/K逐行动态范围。
- **per-head**：每个KV head一个scale，按head提供，各batch共用。
- **MXFP8分块e8m0**：每64个元素（`⌈D/64⌉`块）一组，每组2个e8m0指数，形状如 `(Q_T, Q_N, ⌈D/64⌉, 2)`；scale本身以指数形式存储，kernel按块广播反量化。
- 各模式的系数粒度与类型：HIF8（0）Q/K/V均为per-tensor的FLOAT32；MXFP8（1）为分块e8m0（FLOAT8_E8M0，每64元素一组）；FP8（6）Q/K为per-token-head、V为per-head，系数FLOAT32；INT8（12）Q/K为per-token-head、V为per-head，系数FLOAT。
- `p_scale`为P量化的per-tensor系数，形状 (1,)，数据类型FLOAT32，取值须为有限正数——其值参与对数域计算（`ln(p_scale)`作为softmax初值偏移），非正值会导致输出NaN。

#### 1.2 PagedAttention场景及layout_kv取值

- **PagedAttention**：将KV cache按block分页存储，通过`block_table`索引物理block，避免连续显存预分配，支持动态增长与复用，推理长序列decode场景通常使用。
- 启用方式：`layout_kv`取PA布局，同时传入`block_table`（INT32，shape (B, max_blocks_per_seq)）。
- `layout_kv`取值及对应KV shape：

| layout_kv | KV shape | 说明 |
|:----------|:---------|:-----|
| BSND / BNSD / TND | (B, S, N, D) / (B, N, S, D) / (T, N, D) | 连续KV，非分页 |
| PA_BBND | (num_blocks, block_size, KV_N, D) | 块内为(block_size, KV_N, D)，与BSND同序 |
| PA_BNBD | (num_blocks, KV_N, block_size, D) | 块内为(KV_N, block_size, D)，与BNSD同序 |
| PA_NZ | (num_blocks, KV_N, D/32, block_size, 32) | 块内为NZ格式，D轴按32元素分形；D=72时不支持 |

- PA场景约束：PA时`seqused_kv`必填；非PA场景禁止传入`block_table`。`layout_kv`为PA时，`layout_q`/`layout_out`不受影响。

- 各量化模式支持的分页布局不同：

| 量化模式 | 支持的`layout_kv` |
|:---------|:-----------------|
| MXFP8（1） | BSND、BNSD、TND、PA_BBND、PA_BNBD、PA_NZ（D=72时不支持PA_NZ，D=512时不支持BSND、BNSD） |
| HIF8（0） | BSND、BNSD、TND（不支持分页） |
| FP8（6） | PA_BNBD |
| INT8（12） | BSND、BNSD、TND（dense prefill）与PA_BBND、PA_BNBD、PA_NZ（paged，要求layout_q=TND） |

- 分页布局的可用范围由TilingKey的模板注册决定（HIF8仅注册`NO_PA`、FP8仅注册`PA_BNBD`），host侧只做通用合法性校验，不按量化模式拦截布局。

#### 1.3 变长序列（TND）

- **TND布局**：将batch内所有序列的token拼接为一个长序列（总长度Q_T / KV_T），shape记为 (Q_T, Q_N, D) 与 (KV_T, KV_N, D)，消除padding浪费。
- 启用方式：`layout_q`取TND，同时传入`cu_seqlens_q`（KV连续时还需`cu_seqlens_kv`）描述各序列边界。
- TND场景`max_seqlen`属性不参与实际切分（以cu_seqlens为准），`layout_out`必须为TND。

#### 1.4 cu_seqlens与seqused

- **cu_seqlens_q / cu_seqlens_kv**：INT32一维，shape (B+1,)，表示每个序列的累积起点/终点，用于TND场景恢复序列边界。
- 调用方须保证首元素为0且单调不减；AICPU侧在生成metadata时校验该条件，不满足时报错退出。
- **seqused_q / seqused_kv**：INT32一维，shape (B,)，表示每个batch实际生效的长度，用于截断冗余padding。PA场景下`seqused_kv`必填。
- 两者同时存在时，cu_seqlens定位序列边界，seqused做长度截断。

#### 1.5 mask（mask_mode与attn_mask）

在MXFP8（`quant_mode=1`）场景下，`quant_flash_attn_metadata`与`quant_flash_attn`的`mask_mode`、`win_left`和`win_right`必须一致。仅`quant_flash_attn`接收`attn_mask`。下表列出各产品支持的模式并集，使用前请确认[MXFP8规格差异](#mxfp8规格差异)。

| 模式 | `attn_mask` | `win_left`和`win_right` |
|:-----|:------------|:-------------------------|
| 0（NO_MASK） | 不传 | 均为`-1` |
| 3（CAUSAL） | 必传 | 均为`-1` |
| 4（SLIDING_WINDOW） | 必传 | 每侧可独立取`-1`（无界）或`[0, INT32_MAX]`内的距离 |

模式3和4共用形状为`(2048, 2048)`的INT8模板，严格上三角为1，其余位置为0。模式4按每个batch的实际有效长度右下对齐，第`i`行Q的窗口中心为KV下标`i + Lkv - Lq`，左右端点均包含在内。示例和其他量化模式的约束见[Torch接口文档](docs/torchapi_quant_flash_attn.md)。

#### 1.6 LSE（softmax_lse）

- **LSE（Log-Sum-Exp）**：`return_softmax_lse=True`时输出每行softmax的log分母。
- 输出shape：BSND/BNSD → (B, Q_N, Q_S)；TND → (Q_N, Q_T)；dtype为FLOAT32。
- FlashDecode场景由FD阶段的跨split归约直接产出LSE。

#### 1.7 Sink

- **Sink**：在softmax分母中额外加入一项`e^{sink - m}`（sink同时参与m的max计算），用于提升部分模型的数值稳定性。
- `sinks`输入为FLOAT32，shape为 (Q_N,)，每个Q head对应一个sink。传入sink时，无有效KV的行输出attn_out = 0、softmax_lse = `sink[head]`。
- 模板参数`HasSink`决定是否实例化sink分支，未传入时不产生额外开销。
- 仅DAV_3510平台的MXFP8、FP8、HIF8三种模式支持sink；INT8模板未注册`HasSink`分支。

#### 1.8 FlashDecode

- **FlashDecode**：decode阶段S1很小（如1）、S2很长时的优化——将KV方向split-K切分到多个AIV核并行计算，再跨核归约。
- 分两个阶段：FA阶段每个split独立算局部softmax max/sum与部分输出（写入workspace）；FD阶段跨split归约全局max/sum、重算scale、加权求和得最终输出。
- 是否启用由metadata的调度结果决定（模板参数`IsFd`），用户无需配置。

#### 1.9 V高精尾块（VTail）

- 部分场景下V的量化误差对输出影响集中在序列尾段。VTail机制允许为尾段单独提供BF16高精V块，与量化V拼接参与PV矩阵乘，在不整体提升V精度的前提下改善尾段输出质量。
- 由三个参数组成：`v_tail`（BF16高精V尾块）、`block_table_tail`（尾块独立块表，索引v_tail第0维）、`seqused_v_tail`（每batch的有效尾块长度），三者须同时传入或同时为None。
- 模板参数`HasVTail`决定是否实例化VTail分支。
- 仅`quant_mode=1`（MXFP8）的Paged Attention场景支持，`layout_kv`可为`PA_BBND`、`PA_BNBD`或`PA_NZ`，decode与prefill均可用。

#### Dropout

- Dropout仅在前向计算中生效，默认关闭（`dropout_p=0.0`）。开启Dropout后，算子按`seed`、`offset`生成掩码，将部分softmax概率置零，并缩放保留的概率。softmax分母与`softmax_lse`仍按未应用Dropout的概率计算，仅用于与V相乘的概率受Dropout影响。计算公式与掩码生成规则见[接口文档](./docs/torchapi_quant_flash_attn.md)。
- 仅Ascend 950PR&950DT系列产品的HIF8（`quant_mode=0`）非分页KV前向场景支持开启Dropout。`dropout_p`须为有限值且满足`0.0 <= dropout_p < 1.0`，分页KV场景不支持开启。
- `seed`、`offset`为可选`uint64`张量，shape为`(1,)`，仅`dropout_p > 0.0`时允许传入。
- Ascend 960DT系列产品暂不支持Dropout功能，请保持`dropout_p`为默认值0.0，且不传入`seed`、`offset`（None）。

### 2. 代码分层

#### 2.1 torch API层

- 入口文件：`torch_extension/quant_flash_attn.py`，定义`quant_flash_attn`与`quant_flash_attn_metadata`的torch算子原型、Meta实现与PrivateUse1后端实现。
- 职责：参数枚举转换（`QuantMode`/`MaskMode`）、metadata缓冲区尺寸估算、aclnn接口调用。缓冲区尺寸按 `(aic_num + aiv_num) × METADATA_STRIDE × batch × num_heads` 估算并按4096对齐。
- C++侧适配层：`torch_extension/csrc/quant_flash_attn.cpp`，负责torch张量到aclnn参数的转发、入参维度与dtype校验、输出张量分配，并分别调用`aclnnQuantFlashAttnMetadata`与`aclnnQuantFlashAttn`。

#### 2.2 AICPU侧（quant_flash_attn_metadata）

- 入口：`attention/quant_flash_attn_metadata/op_kernel_aicpu/quant_flash_attn_metadata_aicpu.cpp`，实现`Compute`分发与`ParamsInit`参数解析。
- 四条生成路径：INT8 packed（`GenInt8MetaData`）、INT8分页（`GenPagedInt8MetaData`）、mxfp8/fp8/hif8主路径（`BalanceSchedule` + `GenMetaData`）、反向调度（`GenQuantFagGradMetaData`）。
- 调度基于`attention/common/op_kernel/load_balance/section_stream_k/`：按代价模型把 (bN2, gS1, s2) 三维任务切分到各核，输出每核的FA/FD任务区间与FD workspace索引。
- metadata输出为 (2, row_size) 的INT32张量：第0行为调度区，第1行为反向FAG区；每核16个字，依次编码bN2/m/s2三段起止与FD索引起点。

#### 2.3 Host侧

- 算子注册与推导：`op_host/quant_flash_attn_def.cpp`、`op_host/quant_flash_attn_infershape.cpp`。
- 参数校验：`op_host/checkers/`按特性分组实现，`QfaChecker`聚合各分组后在四个阶段依次调用：`CheckSinglePara`（单参数类型与取值）、`CheckParaExistence`（必选与互斥）、`CheckMultiPara`（跨参数组合）、`CheckFeature`（特性开关与场景适配）。各分组职责如下：

| checker | 覆盖范围 |
|:--------|:---------|
| `CommonChecker` | `layout_q`/`layout_kv`/`layout_out`取值、dtype、shape维度 |
| `QuantChecker` | `quant_mode`与`q/k/v_descale`、`p_scale`的dtype、shape与组合合法性 |
| `MaskChecker` | `mask_mode`、`attn_mask`、`win_left`/`win_right` |
| `PagedAttentionChecker` | `block_table`、`block_size`、PA场景的轴非连续支持 |
| `SeqLenChecker` | `cu_seqlens_q`/`cu_seqlens_kv`、`seqused_q`/`seqused_kv` |
| `MetadataChecker` | `metadata`张量的类型、shape与连续性（公共参数组） |
| `SinksChecker` | `sinks`参数（Sinks参数组） |
| `SoftmaxLSEChecker` | `return_softmax_lse`与`softmax_lse`输出（SoftmaxLSE参数组） |
| `DropoutChecker` | 校验`dropout_p`、`seed`、`offset`参数组，包括取值范围、dtype、shape与格式、存在性，以及产品、量化模式与场景限制 |

- 信息解析：`op_host/qfa_tiling_info_parser.cpp`把框架参数转换为`QfaTilingInfo`，`op_host/qfa_tiling_shape.cpp`负责形状推导与对齐。
- Tiling实现按架构分目录：`op_host/arch35/quant_flash_attn_tiling_mxfp8.cpp`、`op_host/arch92/quant_flash_attn_tiling_{mxfp8,hifp4}.cpp`、`op_host/arch22/quant_flash_attn_tiling_int8.cpp`。

#### 2.4 Kernel侧

- 入口按架构与量化模式分文件：`op_kernel/arch35/quant_flash_attn_kernel_{mxfp8,hif8,fp8}.h`对应三种8bit量化模式；`op_kernel/arch92/quant_flash_attn_kernel_mxfp8_arch92.h`、`quant_flash_attn_kernel_mxfp8_nd_arch92.h`与`quant_flash_attn_kernel_hifp4.h`对应MXFP8和HiF4；`op_kernel/arch22/quant_flash_attn_kernel_int8.h`对应INT8。
- arch92的block与FD实现位于`op_kernel/arch92/`下的`quant_flash_attn_block_{cube,vec}_mxfp8*_arch92.h`、`quant_flash_attn_block_{cube,vec}_hifp4*.h`和`quant_flash_attn_block_vec_flashdecode_arch92.h`。
- 每种量化模式内部又分DN与ND两套数据流，区别在于Q在M方向的组织方式：DN按Q_S方向逐一展开，ND把同一KV head对应的g个Q head与Q_S合并展开（`InnerMLayout::GS1_MERGE_LAYOUT`），由模板参数`useDn`选择；两者在同一`block_cube_*`/`block_vec_*`文件内以`if constexpr (USE_DN)`分支共存。
- 每个kernel文件只负责调度框架与任务派发，具体计算下沉到三类block：
  - `block_cube_*`：bmm1（QK^T）与bmm2（PV）的矩阵乘实现，含L1 buffer划分。
  - `block_vec_*`：softmax、P量化、LSE计算、输出类型转换。
  - `block_vec_flashdecode`：FD阶段的跨split归约，三套8bit模式共用。

#### 2.5 层间关系

torch API → aclnn → Host tiling（选定tilingKey与块大小）→ metadata（AICPU按块大小做分核）→ kernel（按tilingKey实例化的模板，逐核读取自身任务区间执行）。

metadata与主算子的口径耦合点：`tile_M`、`tile_N`、`aicNum`/`aivNum`、section数与FD开关，任一不一致都会导致任务区间错配。

### 3. 基本块

- **tile_M**：Q方向（Q_S）的切块大小，默认128（代码中为`mBaseSize`）；`Config`模板参数中的`S1Aligned128`即指该值对齐到128。
- **tile_N**：KV方向（KV_S）的切块大小，默认512（代码中为`s2BaseSize`）；`S2Aligned512`即指该值对齐到512。
- **D分块**：head dim按64对齐（`DAligned64`）；MXFP8的descale按64元素一组，每组2个e8m0指数。
- **DV分块**：V的head dim单独对齐（`DVAligned64`），以支持QK维与V维不同的场景。
- 上述块大小在Host tiling中确定并写入metadata头部，kernel与metadata均以此为准。

### 4. 负载均衡（SectionStreamK）

- **任务粒度**：以 (bN2, gS1, s2) 三元组表示一个计算任务（字段名沿用代码）：bN2 = batch × KV_N的扁平索引，gS1 = Q_S × g的扁平索引，s2为KV方向的块索引。
- **代价模型**：按 (tile_M, tile_N) 的块代价函数累加，代价与块数、softmax性质相关。
- **划分策略**：对核数做区间枚举，每个候选核数执行一次贪心分配，取最大核代价最小者；候选集合包含FA-only与FD-enabled两类。
- **FD门控**：仅当FD能显著提升并行度且降低最大核代价时才启用FD，避免小任务被FD的额外workspace与归约开销拖慢。
- 输出：每核的bN2/m/s2区间与FD workspace索引起点，写入metadata第0行。

### 5. TilingKey

arch35模板参数共9个维度，定义于`op_kernel/arch35/quant_flash_attn_template_tiling_key.h`：

| 维度 | 位宽 | 取值 | 说明 |
|:-----|:-----|:-----|:-----|
| `InOutLayoutType` | uint8 | BSND、BNSD、TND、NTD | 输入与输出排布 |
| `Config` | uint10 | S1Aligned128_S2Aligned512_DAligned64、S1Aligned128_S2Aligned512_DAligned128、S1Aligned128_S2Aligned256_DAligned256、S1Aligned128_S2Aligned512_DAligned192_DVAligned128、S1Aligned128_S2Aligned512_DAligned512_DVAligned512、S1Aligned64_S2Aligned512_DAligned512_DVAligned512 | 基本块对齐组合，覆盖D=64/128/256/512与MLA的192/128形态 |
| `QuantMode` | uint5 | MXFP8_PREFILL、MXFP8_DECODE、HIF8_FP32、GQA_FP8_FULLQUANT | 量化模式及其prefill/decode档（arch35取值） |
| `HasAttenMask` | bool | true、false | 是否携带mask |
| `KvLayoutType` | uint2 | NO_PA、PA_BBND、PA_BNBD、PA_NZ | KV排布 |
| `IsFd` | bool | true、false | 是否启用FlashDecode |
| `HasVTail` | bool | true、false | 是否携带V高精尾块 |
| `HasSink` | bool | true、false | 是否携带sink |
| `HasDrop` | bool | true、false | 是否启用Dropout，仅HIF8前向支持；追加在最高位，为false时已有key数值不变 |

arch35的`ASCENDC_TPL_SEL`按 (QuantMode, InOutLayoutType, KvLayoutType, HasVTail) 的合法组合展开，约束如下：

- `BNSD`仅生成prefill模板（decode不支持BNSD），`BSND`与`TND`在prefill与decode下均生成。
- `HasVTail=true`的组合仅限PA布局（`PA_BBND`/`PA_BNBD`/`PA_NZ`），且prefill与decode各有一套，不含`NO_PA`。
- 每个组合再乘以`Config`（6种）、`HasAttenMask`（2种）、`HasSink`（2种）展开为具体kernel实例；仅HIF8前向的`HasDrop`可取0/1，其他模板固定为0。
- arch92的模板参数定义于`op_kernel/arch92/quant_flash_attn_template_tiling_key_arch92.h`，共7个维度（`InOutLayoutType`、`Config`、`QuantMode`、`HasAttenMask`、`KvLayoutType`、`IsFd`、`HasVTail`，无`HasSink`、`HasDrop`）；`QuantMode`覆盖MXFP8 prefill/decode（`QFA_MXFP8_FP32_PREFILL`/`QFA_MXFP8_FP32_DECODE`）和HiF4 prefill/decode（`QFA_HIFP4_FP16_PREFILL`/`QFA_HIFP4_FP16_DECODE`，另有level1 `QFA_HIF4_LEVEL1_FP16_PREFILL`）。`ASCENDC_TPL_SEL`按MXFP8 DN/ND（`IsFd=1`，可选`HasVTail`）和HiF4 prefill（`BNSD`、`NO_PA`、`IsFd=0`）/decode（`TND`、`PA_NZ`、`IsFd=1`）展开。
- HiF4与MXFP8一致，由`layout_q_descale`决定prefill/decode模板：`layout_q_descale=N2TGD`时选用decode模板（`QFA_HIFP4_FP16_DECODE`），为`BNSD`时选用prefill模板（`QFA_HIFP4_FP16_PREFILL`）。
- arch22的INT8模板按`Config`（D128/D96/D64）、`M`、`TASK_MAP`、`LSE`展开。
- arch35的MXFP8模板在`D=512`时，`InOutLayoutType`仅支持`TND`。

### 6. kernel入口与模板范围

- 入口模板为 `template <typename CubeBlockType, typename VecFaBlockType, typename VecFdBlockType>`，另有一个 `template <bool hasVTail>` 的偏特化入口处理VTail分支。
- `CubeBlockType` 按量化模式取 `BlockCubeMxfp8` / `BlockCubeHif8` / `BlockCubeFp8`；`VecFaBlockType` 与 `VecFdBlockType` 同理取对应模式下的FA块与FD块。
- 布局与KV排布的可用性由tiling key的`ASCENDC_TPL_SEL`约束：`BNSD`仅prefill可用，`BSND`/`TND`在prefill与decode下均可用；`HasVTail`仅在PA布局下生成模板。
- FD是否实际生效由metadata的调度结果在运行期决定，模板侧统一按FD可用形态实例化。

### 7. kernel层：调度框架

- 每核从metadata读取自身任务区间后，按 (bN2, gS1, s2) 顺序派发任务，任务内按s2方向循环计算局部的max/sum/输出累加。
- 任务之间的UB与L1缓冲区复用由buffer管理器负责，跨任务只重置状态不重新分配。
- 多核同步通过`SyncAll`完成，出现在两处：FD归约前后（保证所有核读完workspace后再进入下一section的FA覆写），以及`needInitOutput`场景下输出清零之后。
- 代码位置：`op_kernel/arch35/quant_flash_attn_kernel_mxfp8.h`的`FlashAttention`与`FlashDecode`成员函数。

### 8. block cube层

- bmm1：按 (tile_M, tile_N) 分块计算QK^T，K按块从GM/L1搬运，结果写入L0C后转L1供vector使用。
- bmm2：按 (tile_M, D) 分块计算PV，P由vector侧量化后写入L1，V按块搬运。
- L1 buffer划分固定为若干块，P的scale区位于数据区之后，偏移为`pScaleOffset = tile_M × tile_N`个元素，避免与数据区冲突。
- 代码位置：`op_kernel/arch35/quant_flash_attn_block_cube_{mxfp8,hif8,fp8}.h`。

### 9. block vector层

- softmax：按行计算max与sum，支持sink参与，输出归一化因子与LSE。
- P量化：把FP32概率按`p_scale`量化为FP8/INT8，写回L1供bmm2使用。
- 输出转换：累加结果按`out_dtype`转换并写回GM；无效行按规则置零或写入sink值。
- `ln(p_scale)`在任务内只计算一次并广播，避免每块重复求对数。
- 代码位置：`op_kernel/arch35/quant_flash_attn_block_vec_{mxfp8,hif8,fp8}.h`。

### 10. FD block

- FD阶段读取FA阶段写入workspace的局部max/sum与部分输出，按split维度归约出全局max/sum，重算scale后加权求和。
- 归约顺序为按核归约，与metadata记录的FD索引一一对应；`coreFirstTmpOutWsPos_`给出本核在workspace中的起始位置。
- 同时产出LSE：若`return_softmax_lse=True`，LSE由全局max/sum直接计算。
- 代码位置：`op_kernel/arch35/quant_flash_attn_block_vec_flashdecode.h`。

### 11. common层

- `op_kernel/arch35/quant_flash_attn_common_def.h`：layout枚举、KvLayout枚举、常量与类型别名，是Host与Kernel共享的口径定义。
- `op_kernel/arch35/quant_flash_attn_tiling_data.h`：tiling结构体与metadata的16字/核编码常量（`QFA_BN2_START_INDEX`等）。
- `op_kernel/arch35/quant_flash_attn_template_tiling_key.h`：模板参数声明与组合选择。
- `op_kernel/arch35/memory_copy_arch35_quant_flash_attn.h`：GM到UB/L1的搬运封装，含PA布局的地址计算。

### 12. 给贡献者的建议

- **从哪读起**：`op_host/quant_flash_attn_def.cpp` → `op_host/checkers/` → `op_host/arch35/quant_flash_attn_tiling_mxfp8.cpp` → `op_kernel/arch35/quant_flash_attn_kernel_mxfp8.h` → `op_kernel/arch35/quant_flash_attn_block_cube_mxfp8.h`/`quant_flash_attn_block_vec_mxfp8.h`。
- **改接口**：`quant_flash_attn_def.cpp`增删参数后，需同步`checkers/`、`op_host/quant_flash_attn_infershape.cpp`、torch_extension（`torch_extension/quant_flash_attn.py`与`torch_extension/csrc/quant_flash_attn.cpp`）及接口文档；主算子与`quant_flash_attn_metadata`的入参必须一致，metadata侧的函数原型与参数解析也需同步修改。
- **改切分策略**：`op_host/qfa_adjust_sinner_souter.h`（主算子与metadata共用，必须保持一致）与`attention/common/op_kernel/load_balance/section_stream_k/`；metadata侧的调度入口为`BalanceSchedule`与`GenMetaData`。
- **改kernel计算**：先在`op_kernel/arch35/quant_flash_attn_template_tiling_key.h`确认模板范围；AIC侧重`quant_flash_attn_block_cube_*`，AIV侧重`quant_flash_attn_block_vec_*`，FD归约在`quant_flash_attn_block_vec_flashdecode.h`。
- **新增测试**：tiling用例加进`tests/ut/op_host/arch35/test_quant_flash_attn_tiling.csv`，VTail专项加进`tests/ut/op_host/arch35/test_quant_flash_attn_vtail_tiling.cpp`；arch92用例加进`tests/ut/op_host/arch92/`对应目录（`test_quant_flash_attn_tiling.csv`、`test_quant_flash_attn_vtail_tiling.cpp`、`test_quant_flash_attn_hifp4_decode_tiling.cpp`）；e2e用例加进`tests/pytest/qfa_mxfp8_test/`、`qfa_hif8_test/`、`qfa_fp8_test/`、`qfa_int8_test/`对应目录。
- **注意事项**：kernel侧无独立单测，依赖pytests真机验证；修改metadata的16字/核编码时必须与kernel侧解析同步，字段顺序以`op_kernel/arch35/quant_flash_attn_tiling_data.h`的索引常量为准；`cu_seqlens`等tensor入参的值校验在AICPU侧完成，tiling侧不校验；新增量化模式需同时改`QfaQuantMode`枚举、`checkers/`、tiling key的`ASCENDC_TPL_SEL`组合与kernel/block模板，编译组合数会随模式数显著增加。

## 参考资源

- [torchapi 接口文档](./docs/torchapi_quant_flash_attn.md)
- 反向算子：[quant_flash_attn_grad](../quant_flash_attn_grad/README.md)
- 配套算子：`quant_flash_attn_metadata`（分核调度与metadata编码）
- 负载均衡公共组件：`attention/common/op_kernel/load_balance/section_stream_k/`
