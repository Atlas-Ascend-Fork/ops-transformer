# FlashAttnGrad

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | ------ |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：根据前向注意力计算的中间结果（softmax_lse、attn_out）和上游梯度（do），计算Q/K/V的梯度（dq/dk/dv）；提供`sinks`时同时计算sink的梯度`dsink`。
- 计算公式：

  其中，$P = \exp(scale \cdot QK^T - softmax\_lse)$。开启dropout时，反向算子使用与正向相同的`dropout_p`、`seed`和`offset`在内部重建0/1保留掩码`dropout_mask`。关闭dropout时，公式中`dropout_p=0`，掩码全为1。

  $$
  dV = \left(P \odot dropout\_mask / (1 - dropout\_p)\right)^T dO
  $$

  $$
  dQ=scale \cdot (dS \cdot K)
  $$

  $$
  dK=scale \cdot (dS^T \cdot Q)
  $$

  当提供`sinks`时，前向softmax分母额外含sink项（`lse`已包含该贡献），其梯度按batch/S1/S2归约：

  $$
  dSink=-\sum_{b,s1,s2} P \cdot dP \cdot \exp(sink-softmax\_lse)
  $$

  其中，$dP = (dO \cdot V^T) \odot dropout\_mask / (1 - dropout\_p)$。kernel按task（s2块）在块内把`P \cdot dP`逐行乘`\exp(sink-softmax\_lse)`后归约，再归约成`dsink`：每个AIV子核把本task的部分和以fp32 `atomicAdd`累加到workspace中自己独占的槽位行（一行一个AIV，只由本AIV写，无跨核竞争；进主循环前该行已由pre阶段清零）；`sync_all`之后由AIV0按固定行序（aiv 0..aivCount-1）归约成`dsink`。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|-----|-----------|----|---------|------|
| q | 输入 | Query，公式中的Q | BF16、FP16 | ND |
| k | 输入 | Key，公式中的K | BF16、FP16 | ND |
| v | 输入 | Value，公式中的V | BF16、FP16 | ND |
| do | 输入 | 上游梯度，公式中的dO | BF16、FP16 | ND |
| attn_out | 输入 | 前向注意力输出 | BF16、FP16 | ND |
| softmax_lse | 输入 | 前向softmax LSE | FP32 | ND |
| cu_seqlens_q | 可选输入 | TND layout累积序列长度 | INT32 | ND |
| cu_seqlens_kv | 可选输入 | TND layout累积序列长度 | INT32 | ND |
| seqused_q | 可选输入 | 实际使用的Q序列长度 | INT32 | ND |
| seqused_kv | 可选输入 | 实际使用的KV序列长度 | INT32 | ND |
| sinks | 可选输入 | Sink tensor | FP32 | ND |
| attn_mask | 可选输入 | Attention mask，mask_mode=3/4时使用 | INT8 | ND |
| metadata | 可选输入 | 调用反向时传入`flash_attn_metadata(is_grad_enabled=True, dropout_p=p)`的结果。 | INT32 | ND |
| seed | 可选输入 | 正向Philox种子，形状[1]。省略时使用0。 | UINT64 | ND |
| offset | 可选输入 | 正向Philox偏移，形状[1]。省略时使用0。 | UINT64 | ND |
| dq | 输出 | Query梯度 | BF16、FP16 | ND |
| dk | 输出 | Key梯度 | BF16、FP16 | ND |
| dv | 输出 | Value梯度 | BF16、FP16 | ND |
| dsink | 输出 | Sink梯度，shape为(N1,)。torch接口与dq、dk、dv一起返回 | FP32 | ND |
| softmax_scale | 属性 | softmax缩放因子，默认0.0，表示1/sqrt(d) | FLOAT | - |
| mask_mode | 属性 | 默认0。0全计算，3 causal，4 window | INT | - |
| win_left | 属性 | window mask左窗口，默认-1 | INT | - |
| win_right | 属性 | window mask右窗口，默认-1 | INT | - |
| max_seqlen_q | 属性 | Q最大序列长度，默认-1 | INT | - |
| max_seqlen_kv | 属性 | KV最大序列长度，默认-1 | INT | - |
| layout_q | 属性 | Q布局，默认BSND | STRING | - |
| layout_kv | 属性 | KV布局，默认BSND | STRING | - |
| layout_out | 属性 | 输出布局，默认BSND | STRING | - |
| dropout_p | 属性 | 丢弃概率，范围[0, 1)，默认0。创建metadata、正向和反向使用相同的值。 | FLOAT | - |

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---------|---------|------|
| PyTorch API | [调用示例](docs/torchapi_flash_attn_grad.md#调用示例) | 通过[flash_attn_grad](docs/torchapi_flash_attn_grad.md)调用。先用flash_attn_metadata生成metadata（is_grad_enabled=True），再调用本算子。编译安装见下文Quick Start。 |

## Quick Start

### 1. custom包编译与安装

完整脚本（整合编译与安装步骤；`CANN_DIR`为CANN安装根目录，按实际调整）：
```bash
# 前置：加载CANN环境
source ${CANN_DIR}/cann/set_env.sh

# 清理历史构建产物（避免残留影响增量编译）
rm -rf ./build ./build_out
rm -rf ${CANN_DIR}/vendors

# 编译（flash_attn_grad与flash_attn_metadata需同时编译，metadata生成反向分核信息）
Ascend 950PR&950DT系列产品: bash build.sh --pkg --soc=ascend950 --ops=flash_attn_grad,flash_attn_metadata
Ascend 960DT系列产品: bash build.sh --pkg --soc=ascend960dt --ops=flash_attn_grad,flash_attn_metadata

# 安装
cd build_out
./cann-ops-transformer-*.run --install-path=${CANN_DIR}
```

编译产物：`build_out/cann-ops-transformer-custom_linux-x86_64.run`

**可选参数说明**：
- **`-j`（限制并行线程数）**：默认按机器核数并行。当机器内存不足、或cgroup实际限制核数小于`/proc/cpuinfo`报告值导致编译OOM或失败时，需显式指定较小值：

  ```bash
  bash build.sh --pkg --soc=ascend950 --ops=flash_attn_grad,flash_attn_metadata -j16
  ```

  ```bash
  bash build.sh --pkg --soc=ascend960dt --ops=flash_attn_grad,flash_attn_metadata -j16
  ```

### 2. torch扩展包构建与安装

使用torch接口前必做。在仓根目录构建torch扩展whl并安装：

```bash
# 前置：加载CANN环境
source ${CANN_DIR}/cann/set_env.sh

# 清理torch扩展缓存（~为当前用户home，需与安装/运行torch的用户一致，避免加载过期编译产物）
rm -rf ~/.cache/torch_extensions/*

# 构建torch扩展whl（全量包，包名cann_ops_transformer保持不变，whl输出到build_out/）
bash build.sh --torch_extension --soc=ascend950

# 安装
python3 -m pip install build_out/*.whl --force-reinstall --no-deps
```

**安装后验证**：
```bash
python3 -c "from cann_ops_transformer.ops import flash_attn_grad; print('ok')"
```

### 3. 接口调用

- **torch接口**（`flash_attn_grad`的函数原型、参数说明、返回值说明）：[torchapi_flash_attn_grad.md](../../attention/flash_attn_grad/docs/torchapi_flash_attn_grad.md)

调用分两步：先用`flash_attn_metadata`生成反向分核metadata（必须设置`is_grad_enabled=True`，并保证与主算子的shape、layout、mask和序列长度参数一致），再调用`flash_attn_grad`主算子。完整调用示例（含代码）见接口文档的[调用示例](../../attention/flash_attn_grad/docs/torchapi_flash_attn_grad.md#调用示例)章节。

导入路径与安装包名一致（按步骤2构建的全量包）：

```python
from cann_ops_transformer.ops import flash_attn_grad
```

## 算子目录结构

| 文件 | 说明 |
|------|------|
| `op_kernel/arch35/flash_attn_grad.py` | Ascend 950PR&950DT系列产品 pypto-pro kernel实现（BN2GS1S2模板） |
| `op_kernel/arch92/flash_attn_grad.py` | Ascend 960DT系列产品 pypto-pro kernel实现（BN2GS1S2模板） |
| `op_host/flash_attn_grad_tiling.cpp` | tiling实现（tilingkey编码、workspace布局） |
| `op_host/flash_attn_grad_def.cpp` | 算子定义（op_proto/输入输出/属性） |
| `op_host/flash_attn_grad_infershape.cpp` | shape/dtype推导 |
| `op_host/config/ascend950/flash_attn_grad_binary.json` | Ascend 950PR&950DT 二进制算子配置 |
| `op_host/config/ascend960dt/flash_attn_grad_binary.json` | Ascend 960DT 二进制算子配置 |
| `torch_extension/flash_attn_grad.py` | PyTorch算子schema与python绑定 |
| `torch_extension/csrc/flash_attn_grad.cpp` | PyTorch C++扩展 |
