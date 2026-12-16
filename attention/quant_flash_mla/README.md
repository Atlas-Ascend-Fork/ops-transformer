# QuantFlashMla

## 产品支持情况

| 产品 | 是否支持 |
| :----- | :-------- |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

产品与量化模式的对应关系、参数与约束的完整说明见[接口文档](./docs/torchapi_quant_flash_mla.md)。
- <term>Ascend 960DT系列产品</term>：HIF8、FP8_E4M3。
- <term>Ascend 950PR&950DT系列产品</term>：HIF8、FP8_E4M3。
- <term>Atlas A3系列产品</term>：INT8。
- <term>Atlas A2系列产品</term>：INT8。


## 功能说明

- 算子功能：基于FlashAttention算法实现量化场景下的MLA（Multi-head Latent Attention）注意力计算，面向全量化KV-cache的Paged Attention（PA）场景。<term>Ascend 960DT系列产品</term>与<term>Ascend 950PR&950DT系列产品</term>支持HIF8与FP8_E4M3两种8bit量化模式，<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>支持INT8全量化模式。算子不单独使用，须与`quant_flash_mla_metadata`配套：metadata完成分核调度与逐核任务区间编码，主算子按metadata执行计算。两者入参必须保持一致，否则行为未定义。

- 计算公式：

  反量化阶段，将量化输入转换到高精度浮点域：

  $$
  Q_{fp} = Q_{quant} \times q\_descale,\quad K_{fp} = K_{quant} \times k\_descale
  $$

  MLA场景中V复用K的nope部分（DV=512维）：K的head dim为576，由nope部分（512维）与rope部分（64维）拼成，其中只有nope部分参与V的计算，rope部分仅用于$Q \cdot K^{T}$。因此KV cache只存一份，不单独传入V，反量化系数也只需一份`k_descale`。

  注意力计算阶段：

  $$
  Attention(Q_{fp},K_{fp},V_{fp}) = Softmax(softmax\_scale \cdot Q_{fp} K_{fp}^{T} + mask) V_{fp}
  $$

  其中$V_{fp}$为$K_{fp}$的nope部分，$softmax\_scale$缺省时取$1/\sqrt{d}$，本算子$d$对应head_dim_qk=576。

  开启`return_softmax_lse`时额外输出每行的log-sum-exp：

  $$
  S = softmax\_scale \cdot Q_{fp} K_{fp}^{T} + mask
  $$

  $$
  softmax\_max = max(S),\quad softmax\_lse = log{\sum e^{S-softmax\_max}} + softmax\_max
  $$

  FlashAttention算法将$Q_S \times KV_S$的注意力矩阵按块（tile）分块计算，避免实例化完整注意力矩阵，显存复杂度由$O(Q_S \cdot KV_S)$降至$O(tile_M \cdot tile_N)$，其中$tile_M$、$tile_N$分别为Q方向与KV方向的分块大小（见[§3 基本块](#3-基本块)）。

符号说明：

| 符号 | 含义 |
|:-----|:-----|
| B | batch size |
| Q_S、Q_N、Q_T | Q的序列长度、head数，以及变长拼接后（TND）的总token数 |
| KV_S、KV_N | KV的序列长度与head数 |
| D、DV | QK的head dim（576）与V的head dim（512），本算子两者不同 |
| g | Q_N / KV_N，即每个KV head共享的Q head数 |
| Q方向、KV方向 | 注意力矩阵的行、列方向，对应tile_M与tile_N的切分方向 |

- 量化模式：

| quant_mode | 枚举 | Q量化粒度 | KV量化粒度 | 反量化系数类型 | kernel文件 | 架构 |
|:-----------|:-----|:---------|:----------|:--------------|:-----------|:-----|
| 0 | `A8C8_Q_HIF8_PER_TOKEN_HEAD_KV_HIF8_PER_TENSOR` | HIF8，per-token-head | HIF8，per-tensor | FLOAT32 | `op_kernel/arch35/quant_flash_mla_kernel.h`<br>`op_kernel/arch92/quant_flash_mla_kernel_arch92.h` | arch35、arch92 |
| 1 | `A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR` | FP8_E4M3，per-token-head | FP8_E4M3，per-tensor | FLOAT32 | `op_kernel/arch35/quant_flash_mla_kernel.h`<br>`op_kernel/arch92/quant_flash_mla_kernel_arch92.h` | arch35、arch92 |
| 2 | `MLA_INT8_FULLQUANT` | INT8，per-token-head（nope维度512） | INT8，per-tensor（nope维度512） | FLOAT | `op_kernel/arch22/quant_flash_mla_entry_arch22.h` | arch22 |


- 支持范围：

| 能力 | 取值 | 说明 |
|:-----|:-----|:-----|
| `layout_q` | BSND、BNSD、TND（int8场景额外支持BSH） | 输入Q的排布 |
| `layout_out` | BSND、BNSD、TND、NTD | 输出排布，须与`layout_q`匹配 |
| `layout_kv` | PA_BNBD、PA_BBND、PA_NZ | 仅支持分页KV，三种均为PA布局 |
| `mask_mode` | 0（NO_MASK）、3（CAUSAL） | 当前版本仅支持该两种 |
| `return_softmax_lse` | 可选 | 输出每行的log-sum-exp |
| 量化数据类型 | HIF8、FP8_E4M3、INT8 | 由`quant_mode`与产品共同决定 |

- 前置依赖：调用本算子前必须先调用`quant_flash_mla_metadata`生成metadata并传入。metadata记录AICore/AIVCore的任务切分结果；在TND排布或传入`cu_seqlens_q`/`seqused_q`的变长场景下，metadata还携带逐batch的调度信息。

## 参数说明

下表列出算子各产品的参数和数据类型并集，不表示每个产品均支持所有组合。参数的具体适用范围见表后说明。

参数名和顺序按OpDef定义列出；PyTorch接口将`quant_compute_mode`命名为`quant_mode`。

表中“可选输入”指OpDef的参数声明，不表示所有场景都可省略。PyTorch接口的可选Tensor输入默认为None，实际调用仍需满足下表及[接口文档](./docs/torchapi_quant_flash_mla.md)中的条件必选关系。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| q | 输入 | 公式中的Q | FLOAT8_E4M3FN、HIFLOAT8、INT8 | ND |
| k_cache | 输入 | 公式中的K（KV cache）。非连续性约束见[接口文档](./docs/torchapi_quant_flash_mla.md)的Paged Attention参数组。 | FLOAT8_E4M3FN、HIFLOAT8、INT8 | ND |
| q_descale | 输入 | q的反量化scale，per-token-head动态量化 | FLOAT32 | ND |
| k_descale | 输入 | k/v的反量化scale（K/V统一），per-tensor静态量化 | FLOAT32 | ND |
| block_table | 输入 | 用于分块注意力计算中的块索引映射 | INT32 | ND |
| cache_seqlens | 输入 | 每个batch的KV序列长度 | INT32 | ND |
| cu_seqlens_q | 可选输入 | Q的累积序列长度，用于处理变长序列，第一个元素必须为0；TND场景必须传入，其余约束见[接口文档](./docs/torchapi_quant_flash_mla.md)。 | INT32 | ND |
| seqused_q | 可选输入 | 指定每batch中实际使用的Q序列长度，截断冗余运算。 | INT32 | ND |
| attn_mask | 可选输入 | 掩码矩阵，仅在mask_mode为3（CAUSAL）时需要 | INT8 | ND |
| metadata | 可选输入 | `quant_flash_mla_metadata`生成的任务切分数据。虽在OpDef中声明为可选输入，本算子实际调用要求提供有效metadata。 | INT32 | ND |
| q_rope | 可选输入 | Q的rope分离输入，INT8模式（quant_compute_mode=2）必传；具体规格见[接口文档](./docs/torchapi_quant_flash_mla.md)。 | BFLOAT16 | ND |
| k_rope | 可选输入 | K的rope分离输入，INT8模式（quant_compute_mode=2）必传；具体规格见[接口文档](./docs/torchapi_quant_flash_mla.md)。 | BFLOAT16 | ND |
| attn_out | 输出 | quant_flash_mla的计算输出 | BFLOAT16 | ND |
| softmax_lse | 可选输出 | softmax的LSE结果。`return_softmax_lse`为True时输出；`return_softmax_lse`为False时输出空Tensor | FLOAT32 | ND |
| quant_compute_mode | 属性 | 量化模式，0为HIF8，1为FP8_E4M3，2为INT8；无默认值。 | INT | - |
| softmax_scale | 可选属性 | 可显式设置缩放因子，取值必须大于0。PyTorch接口不传入时默认取1/sqrt(head_dim_qk)，详见[接口文档](./docs/torchapi_quant_flash_mla.md)。 | FLOAT | - |
| mask_mode | 可选属性 | 掩码模式，0为全计算，3为CAUSAL，默认值为0。 | INT | - |
| max_seqlen_q | 可选属性 | 指定查询q序列的长度上限，默认值为-1；具体约束见[接口文档](./docs/torchapi_quant_flash_mla.md)。 | INT | - |
| max_seqlen_kv | 可选属性 | 指定键k和值v序列的长度上限，默认值为-1；具体约束见[接口文档](./docs/torchapi_quant_flash_mla.md)。 | INT | - |
| head_dim_v | 可选属性 | V的每个注意力头维度，当前仅支持512，默认值为512。 | INT | - |
| layout_q | 可选属性 | 输入Q的布局，OpDef默认值为BSND；各产品的有效布局见表后说明。 | STRING | - |
| layout_kv | 可选属性 | KV cache的布局，OpDef默认值为PA_BNBD；各产品的有效布局见表后说明。 | STRING | - |
| layout_out | 可选属性 | 输出布局，OpDef默认值为BSND；各产品的有效布局及匹配关系见表后说明。 | STRING | - |
| return_softmax_lse | 可选属性 | 是否输出LSE，取True或False，默认值为False。 | BOOL | - |

### 参数适用范围

- <term>Ascend 950PR&950DT系列产品</term>、<term>Ascend 960DT系列产品</term>：
  - `quant_compute_mode`取0（HIF8）或1（FP8_E4M3），Q/K的nope与rope合并输入，不使用表中的INT8及独立rope输入规格。
  - `layout_q`支持BSND、BNSD、TND；`layout_out`支持BSND、BNSD、TND、NTD，需满足接口文档的布局匹配关系，不支持BSH。
  - `layout_kv`支持PA_BBND、PA_BNBD、PA_NZ；Q/K的head维度为576，V的head维度为512；`max_seqlen_q`取-1或[0,16]内的整数。
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：INT8及独立rope输入的规格沿用[接口文档](./docs/torchapi_quant_flash_mla.md)中的说明，不套用上述HIF8/FP8_E4M3规格。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| PyTorch API | - | [quant_flash_mla](./docs/torchapi_quant_flash_mla.md)：接口文档包含metadata与主算子的联合调用示例。 |

### 1. custom包编译与安装

`quant_flash_mla`与`quant_flash_mla_metadata`须同时编译，主算子的tiling key依赖metadata的编码口径：

```bash
# 前置：加载 CANN 环境
source ${CANN_DIR}/cann/set_env.sh

# 清理历史构建产物（避免残留影响增量编译）
rm -rf ./build ./build_out

# 编译（同时生成 metadata 与主算子），按目标产品选择一条命令
# Ascend 950PR&950DT
bash build.sh --pkg --soc=ascend950 --ops="quant_flash_mla,quant_flash_mla_metadata"
# Ascend 960DT
bash build.sh --pkg --soc=ascend960dt --ops="quant_flash_mla,quant_flash_mla_metadata"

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
# 按目标产品选择一条命令
# Ascend 950PR&950DT
bash build.sh --torch_extension --soc=ascend950
# Ascend 960DT
bash build.sh --torch_extension --soc=ascend960dt

# 安装
python3 -m pip install build_out/*.whl --force-reinstall --no-deps
```

**安装后验证**：

```bash
python3 -c "from cann_ops_transformer.ops import quant_flash_mla, quant_flash_mla_metadata; print('ok')"
```

### 3. 接口调用

- **torch接口**（`quant_flash_mla_metadata`与`quant_flash_mla`的函数原型、参数说明、约束说明）：[torchapi_quant_flash_mla.md](./docs/torchapi_quant_flash_mla.md)

`quant_flash_mla_metadata`的[函数原型](./docs/torchapi_quant_flash_mla.md#函数原型)、[参数说明](./docs/torchapi_quant_flash_mla.md#quant_flash_mla_metadata)和[返回值说明](./docs/torchapi_quant_flash_mla.md#返回值说明)见对应接口文档小节。

调用分两步：先用`quant_flash_mla_metadata`生成负载均衡metadata，再调用`quant_flash_mla`主算子。完整调用示例见`tests/pytest/common/qfmla_golden.py`，该文件同时是精度比对的CPU参考实现。

导入路径与安装包名一致：

```python
from cann_ops_transformer.ops import quant_flash_mla, quant_flash_mla_metadata
```

### 4. NPU上板运行算子精度测试

前置：加载CANN环境，并确保`quant_flash_mla`算子可被加载（若使用自行编译的包，需先source其环境变量）：

```bash
source ${CANN_DIR}/cann/set_env.sh
source ${CANN_DIR}/vendors/custom_transformer/bin/set_env.bash
```

按用例集执行仓库内pytests：

```bash
cd attention/quant_flash_mla/tests/pytest
python3 -m pytest test_qfmla_func_rdv.py -v
```

用例的组织方式与参数矩阵见[测试指导](./tests/README.md)。用例的期望结果由CPU golden生成，比对判据为`rtol=0.0078125`、`atol=0.0001`、`PctThd=99.5%`。

### 5. 性能测试

性能用例集位于`tests/perf`，通过`run_perf.py`驱动采集：

```bash
cd attention/quant_flash_mla/tests/perf
python3 run_perf.py
```

采集结果解析取`op_summary_*.csv`的`Task Duration(us)`，统计时排除AICPU侧的`quant_flash_mla_metadata`算子。用例定义见`perf_cases.py`，解析与统计逻辑见`perf_parser.py`。

### 6. 运行tiling单元测试

UT用例默认不参与编译，需通过`-u`显式开启。op_host侧UT包含tiling与infershape两类用例：

```bash
# 编译并执行 op_host 侧 UT：按目标产品选择
# Ascend 950PR&950DT
bash build.sh -u --ophost --soc=ascend950
# Ascend 960DT
bash build.sh -u --ophost --soc=ascend960dt

# 仅编译不执行：按目标产品选择
bash build.sh -u --noexec --ophost --soc=ascend950
bash build.sh -u --noexec --ophost --soc=ascend960dt
```

执行成功时gtest输出`[  PASSED  ] n tests.`。

用例定义：

| 用例文件 | 覆盖范围 |
|:---------|:---------|
| `tests/ut/op_host/arch35/test_quant_flash_mla_tiling.csv` | <term>Ascend 950PR&950DT系列产品</term>的tiling用例集 |
| `tests/ut/op_host/arch35/test_quant_flash_mla_tiling.cpp` | <term>Ascend 950PR&950DT系列产品</term>的tiling用例入口 |
| `tests/ut/op_host/arch35/test_quant_flash_mla_shape_tiling.cpp` | shape推导相关tiling用例 |
| `tests/ut/op_host/arch92/test_quant_flash_mla_arch92_tiling.csv` | <term>Ascend 960DT系列产品</term>的tiling用例集 |
| `tests/ut/op_host/arch92/test_quant_flash_mla_arch92_tiling.cpp` | <term>Ascend 960DT系列产品</term>的tiling用例入口 |
| `tests/ut/op_host/test_quant_flash_mla_shape_infershape.cpp` | inferShape用例 |
| `tests/ut/op_host/test_quant_flash_mla_dtype_infershape.cpp` | inferDtype用例 |

## 开发者指南

以下8bit量化实现中，arch35对应<term>Ascend 950PR&950DT系列产品</term>，arch92对应<term>Ascend 960DT系列产品</term>。

### 1. 基础概念

#### 1.1 量化模式与反量化粒度

- 量化注意力的核心是两组反量化系数：Q的系数决定`Q·K^T`的数值域，KV的系数决定输出累加的数值域。MLA场景中K与V共用一份cache，因此只需要`k_descale`一份系数。
- **per-tensor**：整张tensor共用一个scale，形状为(1,)，用于KV cache。
- **per-token-head**：每个(token, head)一个scale，形状如(Q_T, Q_N)，适配Q逐行的动态范围。
- 各模式的系数粒度与类型：HIF8（0）与FP8_E4M3（1）的Q为per-token-head的FLOAT32、KV为per-tensor的FLOAT32；INT8（2）的Q为per-token-head、KV为per-tensor，系数为FLOAT，且rope维度以bfloat16单独传入。
- 本算子**不提供`p_scale`入参**：P的量化系数由kernel内部计算。算子schema中不含该参数，传入会因关键字参数不匹配直接报错（`Unknown keyword argument 'p_scale'`）。

#### 1.2 PagedAttention场景及layout_kv取值

- **PagedAttention**：将KV cache按block分页存储，通过`block_table`索引物理block，避免连续显存预分配，支持动态增长与复用，是推理长序列decode场景的常用形态。
- 启用方式：本算子**仅支持PA场景**，必须同时传入`block_table`（INT32）与`cache_seqlens`（INT32）。
- `layout_kv`取值及对应KV shape：

| layout_kv | KV shape | 说明 |
|:----------|:---------|:-----|
| PA_BNBD（默认） | (num_blocks, KV_N, block_size, D) | 块内为(KV_N, block_size, D)，与BNSD同序 |
| PA_BBND | (num_blocks, block_size, KV_N, D) | 块内为(block_size, KV_N, D)，与BSND同序 |
| PA_NZ | (num_blocks, KV_N, D/32, block_size, 32) | 块内为NZ格式，D轴按32元素分形 |

- `layout_kv`为PA布局时，`layout_q`/`layout_out`不受影响，三者可独立选择。

#### 1.3 变长序列（TND）

- **TND布局**：将batch内所有序列的token拼接为一个长序列（总长度Q_T），shape记为(Q_T, Q_N, D)，消除padding浪费。
- 启用方式：`layout_q`取TND，同时传入`cu_seqlens_q`描述各序列边界；`layout_out`取TND或NTD。
- TND场景`max_seqlen_q`不参与实际切分（以`cu_seqlens_q`为准）。

#### 1.4 cu_seqlens与seqused

- **cu_seqlens_q**：INT32一维，shape (B+1,)，表示每个序列的累积终点，用于TND场景恢复序列边界。
- 调用方须保证首元素为0且单调不减；AICPU侧在生成metadata时校验该条件，不满足时报错退出。
- **seqused_q**：INT32一维，shape (B,)，表示每个batch实际生效的Q长度，用于截断冗余padding。
- 两者不能同时传入；`layout_q`为TND时必须传入`cu_seqlens_q`。

#### 1.5 mask（mask_mode与attn_mask）

- **mask_mode**属性选择掩码模式：0 = 全计算（无掩码）、3 = causal（下三角）。
- **attn_mask输入**：INT8模板矩阵，固定shape (2048, 2048)，kernel按tile从中扣取所需子块，适配任意Q_S、KV_S。

#### 1.6 LSE（softmax_lse）

- **LSE（Log-Sum-Exp）**：`return_softmax_lse=True`时输出每行softmax的log分母。
- 输出shape：BSND/BNSD → (B, Q_N, Q_S)；TND → (Q_N, Q_T)；dtype为FLOAT32。
- FlashDecode场景由FD阶段的跨split归约直接产出LSE。

#### 1.7 FlashDecode

- **FlashDecode**：decode阶段Q_S很小、KV_S很长时的优化——将KV方向split-K切分到多个AIV核并行计算，再跨核归约。
- 分两个阶段：FA阶段每个split独立算局部softmax max/sum与部分输出（写入workspace）；FD阶段跨split归约全局max/sum、重算scale、加权求和得最终输出。
- 本算子的FD是**常开**能力：tiling key的`IsFd`恒为true，是否实际产生FD任务由metadata的调度结果在运行期决定，用户无需配置。

### 2. 代码分层

#### 2.1 torch API层

- 入口文件：`torch_extension/quant_flash_mla.py`，定义`quant_flash_mla`与`quant_flash_mla_metadata`的torch算子原型、Meta实现与PrivateUse1后端实现。
- 职责：参数枚举转换（`QuantMode`/`MaskMode`）、metadata缓冲区尺寸估算、aclnn接口调用。缓冲区尺寸按 `(aic_num + aiv_num) × METADATA_STRIDE × batch × num_heads` 估算并按4096对齐，其中`aic_num`/`aiv_num`取当前stream的有效核数（支持stream控核）。
- C++侧适配层：`torch_extension/csrc/quant_flash_mla.cpp`，负责torch张量到aclnn参数的转发、入参维度与dtype校验、输出张量分配。
- 图模式适配：`torch_extension/graph_convert_quant_flash_mla.py`，提供torchair图模式下的算子注册。

#### 2.2 AICPU侧（quant_flash_mla_metadata）

- 入口：`attention/quant_flash_mla_metadata/op_kernel_aicpu/quant_flash_mla_metadata_aicpu.cpp`，实现`Compute`分发与`ParamsInit`参数解析。
- 两条生成路径：arch35/arch92的8bit主路径（`BalanceSchedule` + `GenMetaData`），arch22的INT8全量化路径（`Arch22Schedule` + `GenMetaDataArch22`）。
- 调度基于`attention/common/op_kernel/load_balance/section_stream_k/`：按代价模型把(bN2, gS1, s2)三维任务切分到各核，输出每核的FA/FD任务区间与FD workspace索引。
- metadata输出为(2, row_size)的INT32张量：头部16个字记录section数、FD标志、块大小、核数等全局信息，其后每核FA、FD各16个字，依次编码bN2/M/S2三段起止与FD workspace索引。

#### 2.3 Host侧

- 算子注册与推导：`op_host/quant_flash_mla_def.cpp`、`op_host/quant_flash_mla_infershape.cpp`。
- 参数校验：`op_host/checkers/`按特性分组实现，`QfmlaChecker`聚合各分组后在四个阶段依次调用：`CheckSinglePara`（单参数类型与取值）、`CheckParaExistence`（必选与互斥）、`CheckMultiPara`（跨参数组合）、`CheckFeature`（特性开关与场景适配）。各分组职责如下：

| checker | 覆盖范围 |
|:--------|:---------|
| `qfmla_base_checker` | 参数映射基类与通用检查框架 |
| `qfmla_common_checker` | `layout_q`/`layout_kv`/`layout_out`取值、dtype、head_dim维度 |
| `qfmla_quant_checker` | `quant_mode`与`q_descale`/`k_descale`/`q_rope`/`k_rope`的dtype、shape与组合合法性 |
| `qfmla_mask_checker` | `mask_mode`、`attn_mask` |
| `qfmla_paged_attention_checker` | `block_table`、`cache_seqlens`、PA场景的轴非连续支持 |
| `qfmla_seq_len_checker` | `cu_seqlens_q`/`seqused_q`、`max_seqlen_q`/`max_seqlen_kv` |
| `qfmla_metadata_checker` | `metadata`张量的类型、shape与连续性 |
| `qfmla_softmax_lse_checker` | `return_softmax_lse`与`softmax_lse`输出 |

- 信息解析：`op_host/qfmla_tiling_info_parser.cpp`把框架参数转换为`QfmlaTilingInfo`，`op_host/quant_flash_mla_tiling_common.h`提供公共的块大小与对齐推导。
- Tiling实现按架构分目录：`op_host/arch35/quant_flash_mla_tiling_arch35.cpp`、`op_host/arch92/quant_flash_mla_tiling_arch92.cpp`、`op_host/arch22/quant_flash_mla_tiling_arch22.cpp`。

#### 2.4 Kernel侧

Kernel按架构分别实现，入口负责调度框架与任务派发，具体计算由对应的计算组件完成。

- **arch35（<term>Ascend 950PR&950DT系列产品</term>）**：支持HIF8/FP8_E4M3两种8bit模式，由`QuantMode`模板参数区分。入口为`op_kernel/arch35/quant_flash_mla_kernel.h`，同目录下的计算块为：
  - `quant_flash_mla_block_cube.h`：bmm1（QK^T）与bmm2（PV）的矩阵乘实现，含L1 buffer划分。
  - `quant_flash_mla_block_vec.h`：softmax、P量化、LSE计算与输出类型转换。
  - `quant_flash_mla_block_vec_flashdecode.h`：FD阶段的跨split归约。
- **arch92（<term>Ascend 960DT系列产品</term>）**：支持HIF8/FP8_E4M3两种8bit模式。入口为`op_kernel/arch92/quant_flash_mla_kernel_arch92.h`，同目录下的计算块为：
  - `quant_flash_mla_block_cube_arch92.h`：bmm1（QK^T）与bmm2（PV）的矩阵乘实现，含L1 buffer划分。
  - `quant_flash_mla_block_vec_arch92.h`：softmax、P量化、LSE计算与输出类型转换。
  - `quant_flash_mla_block_vec_flashdecode_arch92.h`：FD阶段的跨split归约。
- arch22的INT8模式复用IFA的调度与计算组件（`op_kernel/arch22/qfmla_ifa_*`），并单独维护`quant_flash_mla_entry_arch22.h`作为入口。

#### 2.5 层间关系

torch API → aclnn → Host tiling（选定tilingKey与块大小）→ metadata（AICPU按块大小做分核）→ kernel（按tilingKey实例化的模板，逐核读取自身任务区间执行）。

metadata与主算子的口径耦合点：`tile_M`、`tile_N`、`aicNum`/`aivNum`、section数与FD开关，任一不一致都会导致任务区间错配。

### 3. 基本块

- **tile_M**：Q方向（Q_S）的切块大小，当前配置为64（`Config_S1Aligned64_S2Aligned256_DAligned576_DVAligned512`）。
- **tile_N**：KV方向（KV_S）的切块大小，当前配置为256。
- **D分块**：head dim按576对齐，即nope维度512加rope维度64。
- **DV分块**：V的head dim按512对齐，本算子D与DV不同。
- 上述块大小在Host tiling中确定并写入metadata头部，kernel与metadata均以此为准。

### 4. 负载均衡（SectionStreamK）

- **任务粒度**：以(bN2, gS1, s2)三元组表示一个计算任务（字段名沿用代码）：bN2 = batch × KV_N的扁平索引，gS1 = Q_S × g的扁平索引，s2为KV方向的块索引。
- **代价模型**：按(tile_M, tile_N)的块代价函数累加，代价与块数、softmax性质相关。
- **划分策略**：对核数做区间枚举，每个候选核数执行一次贪心分配，取最大核代价最小者。
- **FD门控**：本算子的FD能力常开，实际是否拆分由调度结果决定。
- 输出：每核的bN2/M/S2区间与FD workspace索引起点，写入metadata第0行的对应section。

### 5. TilingKey

arch35与arch92的8bit模板均包含以下6个维度，定义文件分别为：

- arch35：`op_kernel/arch35/quant_flash_mla_template_tiling_key.h`。
- arch92：`op_kernel/arch92/quant_flash_mla_template_tiling_key_arch92.h`。

| 维度 | 位宽 | 取值 | 说明 |
|:-----|:-----|:-----|:-----|
| `InOutLayoutType` | uint8 | TND_TND、TND_NTD、BSND_BSND、BNSD_BNSD | 输入与输出排布组合 |
| `Config` | uint10 | S1Aligned64_S2Aligned256_DAligned576_DVAligned512 | 基本块对齐组合 |
| `QuantMode` | uint5 | HIF8、FP8_E4M3 | 8bit量化模式 |
| `HasAttenMask` | bool | true、false | 是否携带mask |
| `KvLayoutType` | uint2 | PA_BBND、PA_BNBD、PA_NZ | KV排布 |
| `IsFd` | bool | true | FD能力常开，仅注册true；实际FD任务由metadata决定 |

两侧的`ASCENDC_TPL_SEL`均按上述六个维度展开为具体kernel实例，并通过`ASCENDC_TPL_TILING_STRUCT_SEL`绑定各自的`QuantFlashMlaTilingData`。

arch22的INT8模板按`quantMode`、`inOutLayout`、`kvLayout`、`hasAttenMask`四个模板参数展开（见`op_kernel/arch22/quant_flash_mla_template_tiling_key_arch22.h`）。

### 6. kernel入口与模板范围

- 入口模板为`template <typename CubeBlockType, typename VecFaBlockType, typename VecFdBlockType> class QuantFlashMlaKernelFp8`，三类块分别对应cube计算、FA向量计算与FD归约。
- 不同量化模式通过块类型的模板实例化区分，调度框架与任务派发逻辑共用同一份kernel骨架。
- FD是否实际产生任务由metadata在运行期决定，模板侧统一按FD可用形态实例化。

### 7. kernel层：调度框架

- 每核从metadata读取自身任务区间后，按(bN2, gS1, s2)顺序派发任务，任务内按s2方向循环计算局部的max/sum/输出累加。
- 任务之间的UB与L1缓冲区复用由buffer管理器负责，跨任务只重置状态不重新分配。
- 多核同步通过`SyncAll`完成，出现在FD归约前后以及`needInitOutput`场景下输出清零之后。
- 代码位置：arch35对应`op_kernel/arch35/quant_flash_mla_kernel.h`；arch92对应`op_kernel/arch92/quant_flash_mla_kernel_arch92.h`的`FlashAttention`/`FlashDecode`成员函数与`ExecuteTask`派发逻辑。

### 8. block cube层

- bmm1：按(tile_M, tile_N)分块计算QK^T，K按块从GM/L1搬运，结果写入L0C后转L1供vector使用。
- bmm2：按(tile_M, DV)分块计算PV，P由vector侧量化后写入L1，V（与K共用cache）按块搬运。
- 代码位置：arch35对应`op_kernel/arch35/quant_flash_mla_block_cube.h`；arch92对应`op_kernel/arch92/quant_flash_mla_block_cube_arch92.h`。

### 9. block vector层

- softmax：按行计算max与sum，输出归一化因子与LSE。
- P量化：把FP32概率按kernel内部计算的量化系数量化为FP8/HIF8，写回L1供bmm2使用。
- 输出转换：累加结果按`out_dtype`转换并写回GM。
- 代码位置：arch35对应`op_kernel/arch35/quant_flash_mla_block_vec.h`；arch92对应`op_kernel/arch92/quant_flash_mla_block_vec_arch92.h`。

### 10. FD block

- FD阶段读取FA阶段写入workspace的局部max/sum与部分输出，按split维度归约出全局max/sum，重算scale后加权求和。
- 归约顺序为按核归约，与metadata记录的FD索引一一对应。
- 同时产出LSE：若`return_softmax_lse=True`，LSE由全局max/sum直接计算。
- arch35：该阶段的UB布局以硬编码绝对偏移组织，终点为261120B；vselr索引表等常驻表的地址由`static_assert`锁定在FD工作区之外，修改UB布局时须同步检查。
- arch92：该阶段的UB布局以硬编码绝对偏移组织，当前配置下终点为326656B，修改UB布局时须同步检查各缓冲区的偏移及容量。
- 代码位置：arch35对应`op_kernel/arch35/quant_flash_mla_block_vec_flashdecode.h`；arch92对应`op_kernel/arch92/quant_flash_mla_block_vec_flashdecode_arch92.h`。

### 11. common层

- `op_kernel/arch35/quant_flash_mla_common_def.h`：layout枚举、块大小模板枚举、`ConfigValue`映射与`ASCENDC_TPL`位宽补充定义，是Host与Kernel共享的口径定义。
- `op_kernel/arch35/quant_flash_mla_tiling_data.h`：tiling结构体与metadata的16字/核编码常量（`QFMLA_HEAD_*`、`QFMLA_FA_*`、`QFMLA_FD_*`）。
- `op_kernel/arch35/quant_flash_mla_template_tiling_key.h`：模板参数声明与组合选择。
- `op_kernel/arch35/quant_flash_mla_public_def.h`：公共类型与常量。

- `op_kernel/arch92/quant_flash_mla_common_def_arch92.h`：arch92的layout枚举、块大小模板枚举及相关配置定义。
- `op_kernel/arch92/quant_flash_mla_tiling_data_arch92.h`：arch92的tiling结构体与metadata编码常量。
- `op_kernel/arch92/quant_flash_mla_template_tiling_key_arch92.h`：arch92的模板参数声明与组合选择。
- `op_kernel/arch92/quant_flash_mla_public_def_arch92.h`：arch92的公共类型与常量。

- `op_kernel/arch35/memory_copy_arch35_quant_flash_mla.h`：arch35与arch92共用的GM到UB/L1搬运封装，含PA布局的地址计算。

### 12. 给贡献者的建议

- **从哪读起**：先阅读公共入口`op_host/quant_flash_mla_def.cpp`与`op_host/checkers/`，再按架构阅读：
  - arch35：`op_host/arch35/quant_flash_mla_tiling_arch35.cpp` → `op_kernel/arch35/quant_flash_mla_kernel.h` → `quant_flash_mla_block_cube.h`/`quant_flash_mla_block_vec.h`。
  - arch92：`op_host/arch92/quant_flash_mla_tiling_arch92.cpp` → `op_kernel/arch92/quant_flash_mla_kernel_arch92.h` → `quant_flash_mla_block_cube_arch92.h`/`quant_flash_mla_block_vec_arch92.h`。
- **改接口**：`quant_flash_mla_def.cpp`增删参数后，需同步`checkers/`、`op_host/quant_flash_mla_infershape.cpp`、torch_extension（`torch_extension/quant_flash_mla.py`与`torch_extension/csrc/quant_flash_mla.cpp`）及接口文档；主算子与`quant_flash_mla_metadata`的入参必须一致，metadata侧的函数原型与参数解析也需同步修改。
- **改切分策略**：`attention/common/op_kernel/load_balance/section_stream_k/`（主算子与metadata共用，必须保持一致）；metadata侧的调度入口为`BalanceSchedule`与`GenMetaData`。
- **改kernel计算**：先查看对应架构的模板范围，再修改计算块：
  - arch35：模板范围见`op_kernel/arch35/quant_flash_mla_template_tiling_key.h`；AIC计算、AIV计算和FD归约分别位于同目录的`quant_flash_mla_block_cube.h`、`quant_flash_mla_block_vec.h`和`quant_flash_mla_block_vec_flashdecode.h`。
  - arch92：模板范围见`op_kernel/arch92/quant_flash_mla_template_tiling_key_arch92.h`；AIC计算、AIV计算和FD归约分别位于同目录的`quant_flash_mla_block_cube_arch92.h`、`quant_flash_mla_block_vec_arch92.h`和`quant_flash_mla_block_vec_flashdecode_arch92.h`。
- **新增测试**：tiling用例加进`tests/ut/op_host/arch35/test_quant_flash_mla_tiling.csv`，e2e用例加进`tests/pytest/qfmla_paramset_func_rdv.py`与`tests/pytest/qfmla_paramset_debug.py`。
- **注意事项**：kernel侧无独立单测，依赖pytests真机验证；修改metadata的16字/核编码时必须与kernel侧解析同步，字段顺序以`op_kernel/arch35/quant_flash_mla_tiling_data.h`的索引常量为准；`cu_seqlens_q`/`cache_seqlens`等tensor入参的取值校验在AICPU侧完成，host tiling侧不做取值校验；FD阶段的UB工作区按绝对偏移布局，改动UB分配时须同步更新`quant_flash_mla_block_vec_flashdecode.h`中的偏移常量与`quant_flash_mla_block_vec.h`中的`static_assert`护栏。

## 参考资源

- [torchapi 接口文档](./docs/torchapi_quant_flash_mla.md)：函数原型、枚举说明、参数说明、返回值说明、约束说明与调用示例
- [测试指导](./tests/README.md)：TTK E2E测试与pytest测试的组织方式、参数矩阵与执行命令
- 配套算子：`quant_flash_mla_metadata`（分核调度与metadata编码）
- 负载均衡公共组件：`attention/common/op_kernel/load_balance/section_stream_k/`
