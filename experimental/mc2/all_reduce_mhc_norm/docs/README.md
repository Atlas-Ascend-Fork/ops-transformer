<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See LICENSE in the root of the software repository for the full text of the License.
-->

# AllReduceMhcNorm（URMA 通算融合方案）

本文档介绍 `experimental/mc2/all_reduce_mhc_norm` 中的
AllReduce、mHC Post、mHC Pre v2 和 RMSNorm 融合算子，包括支持范围、接口、详细设计、
编译部署与多 rank 测试方法。

## 1. 方案概览

各 rank 持有 Attention 的局部输出 `h_out[T, 5120]`，算子在一个 MIX Kernel 内完成：

```text
Attention 局部 h_out
  -> UB_CTP/URMA AllReduce(SUM)，FP32 累加
  -> mHC Post，生成四路 residual 状态 z
  -> mHC Pre v2，生成 y 和下一阶段的 mHC 系数
  -> RMSNorm，生成 norm
```

主要计算语义如下，`BF16(...)` 表示舍入到 BF16：

```text
acc[t,d] = Σ_rank FP32(h_out_rank[t,d])
reduced[t,d] = BF16(acc[t,d])

z[t,i,d] = BF16(post[t,i] * acc[t,d]
               + Σ_j comb[t,j,i] * FP32(residual[t,j,d]))
y[t,d] = BF16(Σ_i pre[t,i] * FP32(z[t,i,d]))

norm[t,d] = BF16(FP32(y[t,d]) * weight[d]
                 / sqrt(mean_d(FP32(y[t,d])²) + norm_eps))
```

mHC Pre 的系数投影使用 BF16 `z` 转回 FP32 后的数据：

```text
inv_rms[t] = 1 / sqrt(mean_(i,d)(FP32(z[t,i,d])²) + norm_eps)
dot[t,:] = (flatten(FP32(z[t,:,:])) @ fn.T) * inv_rms[t]
new_pre  = sigmoid(dot[:,0:4] * scale[0] + base[0:4]) + hc_eps
new_post = 2 * sigmoid(dot[:,4:8] * scale[1] + base[4:8])
new_comb = Sinkhorn(reshape(dot[:,8:24] * scale[2] + base[8:24], [T,4,4]))
```

计算时保留以下精度边界：

- AllReduce 为 SUM，不除以 rank 数；mHC Post 直接读取 FP32 `acc`，`reduced` 仅单独发布 BF16 结果。
- `comb[t,j,i]` 表示输入分支 `j` 到输出分支 `i` 的系数，传入时不转置。
- `z` 先舍入为 BF16，再参与 `y`、平方和与系数投影；RMSNorm 读取 BF16 `y`。
- `y` 使用本轮传入的 `pre`；输出 `new_pre` 传递给后续阶段。
- Cube 投影启用 HF32；归约顺序、FMA 和阶段间舍入会影响数值，不承诺与任意参考计算逐位一致。

融合方案通过通信 AIV 与计算 AIV 并行工作，并让 AIC 的 residual、`fn` 预取与
AllReduce 重叠。`norm` 可作为后续 MoE 输入；MoE 计算及其输出后的通信由调用方完成。

## 2. 支持范围

### 2.1 产品与执行模式

| 产品 / 模式 | 支持情况 |
| --- | --- |
| Ascend 950PR / 950DT | 支持；每卡至少提供 28 个可配对的 MIX(1,2) group，即 56 个 AIV |
| Atlas A3 / A2 及其他产品 | 当前算子未配置支持 |
| Python eager | 支持 |
| 公开 ProcessGroup 包装的图编译 / 捕获 | 不支持；内部计算原语提供 TorchAir converter，实际图接入需另行验证 |

### 2.2 shape 与 dtype

| 项目 | 约束 |
| --- | --- |
| Token 数 `T` | 仅支持 6 或 8 |
| 隐藏维度 `D` | 固定 5120 |
| residual 分支数 `hc_mult` | 固定 4 |
| `h_out`、`residual`、`weight` | BF16 |
| `comb`、`post`、`fn`、`scale`、`base`、`pre` | FP32 |
| Tensor 布局 | 连续 ND，全部输入位于同一 NPU |
| rank 数 | 2～8；同轮所有 rank 必须使用相同 `T` 和调用顺序 |
| Sinkhorn 迭代次数 | 1～20 |
| `norm_eps`、`hc_eps` | 有限正数 |

T=6 时，Kernel 内部为 Cube 的 8 行容量补零，只读写有效的 6 行 GM 数据，调用方无需补齐。

### 2.3 通信要求

- 调用方提供已初始化的 HCCL `ProcessGroup`，当前 rank 必须属于该组。
- 所选 NPU 之间必须有可用的 UB_CTP 链路。Host 为每个对端选择首条 UB_CTP link，
  各对端对应的实际本地 endpoint 必须互不相同；不满足时资源准备失败。
- 使用该组内置 HCCL Buffer 的前 `1,311,232B`，首地址要求 32B 对齐。
- 建议为融合算子创建独立通信组，避免并发使用同组通信窗口。
- 同一 Context 的调用须在同一 Stream 上串行提交，资源保持有效直至所有设备访问结束。

## 3. 接口说明

### 3.1 函数原型

选择性构建 Torch wheel 后，默认从 `cann_ops_transformer_custom` 导入：

```python
from cann_ops_transformer_custom.ops.mc2.all_reduce_mhc_norm import (
    npu_all_reduce_mhc_norm,
)

def npu_all_reduce_mhc_norm(
    h_out, residual, comb, post, fn, scale, base, pre, weight, group,
    *, hc_mult=4, sinkhorn_iters=20, norm_eps=1e-20, hc_eps=1e-6,
):
    ...
```

未指定算子的全量 wheel 使用包名 `cann_ops_transformer`，函数参数相同。公开入口根据
`h_out.device` 选择 NPU，从 `group` 获取 world size，并自动准备或复用通信资源。

### 3.2 参数说明

下表所有 Tensor 均为必选，`T` 取 6 或 8。

| 参数 | dtype | shape | 说明 |
| --- | --- | --- | --- |
| `h_out` | BF16 | `[T,5120]` | 每个 rank 的 Attention 局部输出，参与 AllReduce SUM |
| `residual` | BF16 | `[T,4,5120]` | mHC Post 的四路 residual 输入 |
| `comb` | FP32 | `[T,4,4]` | 分支混合系数，维度方向为 `[input_branch, output_branch]` |
| `post` | FP32 | `[T,4]` | 将 AllReduce 结果注入各输出分支的系数 |
| `fn` | FP32 | `[24,20480]` | 四路 `z` 展平后的 24 维系数投影权重 |
| `scale` | FP32 | `[3]` | 分别用于 new_pre、new_post、new_comb 投影的缩放参数 |
| `base` | FP32 | `[24]` | 24 维投影偏置 |
| `pre` | FP32 | `[T,4]` | 本轮生成 `y` 使用的分支加权系数 |
| `weight` | BF16 | `[5120]` | RMSNorm 权重 |
| `group` | - | - | 外部 HCCL ProcessGroup，规模 2～8 |

计算属性：

| 参数 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `hc_mult` | int | 4 | 必须为 4 |
| `sinkhorn_iters` | int | 20 | 1～20 |
| `norm_eps` | float | `1e-20` | 有限正数，用于投影前归一化及 RMSNorm |
| `hc_eps` | float | `1e-6` | 有限正数，用于 new_pre 及 Sinkhorn |

### 3.3 返回值

返回七个 Tensor，顺序固定为：

| 返回值 | dtype | shape | 说明 |
| --- | --- | --- | --- |
| `reduced` | BF16 | `[T,5120]` | FP32 AllReduce 累加结果舍入后的输出 |
| `z` | BF16 | `[T,4,5120]` | mHC Post 的四路输出 |
| `y` | BF16 | `[T,5120]` | 使用传入 `pre` 对 `z` 加权的结果 |
| `new_post` | FP32 | `[T,4]` | 新的 post 系数 |
| `new_comb` | FP32 | `[T,4,4]` | Sinkhorn 行列归一化后的混合系数 |
| `new_pre` | FP32 | `[T,4]` | 新的 pre 系数，本轮 `y` 不使用该输出 |
| `norm` | BF16 | `[T,5120]` | RMSNorm 结果，可作为后续 MoE 输入 |

### 3.4 调用示例（8 rank，T=8）

完成第 5 节安装后，可将以下代码保存为 `run_fused_mhc.py`，通过
`python3 -m torch.distributed.run --standalone --nproc_per_node=8 run_fused_mhc.py` 启动。
运行前需确认所选 8 张卡空闲且互联，并设置匹配的 `ASCEND_RT_VISIBLE_DEVICES`。

```python
import os
import torch
import torch.distributed as dist
import torch_npu
from cann_ops_transformer_custom.ops.mc2.all_reduce_mhc_norm import (
    npu_all_reduce_mhc_norm,
)

local_rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(local_rank)
dist.init_process_group("hccl")
group = dist.new_group(ranks=list(range(dist.get_world_size())))
device = torch.device("npu", local_rank)
t, d = 8, 5120

h_out = torch.randn(t, d, device=device, dtype=torch.bfloat16)
residual = torch.randn(t, 4, d, device=device, dtype=torch.bfloat16)
comb = torch.eye(4, device=device).expand(t, 4, 4).contiguous()
post = torch.full((t, 4), 0.25, device=device)
fn = torch.randn(24, 4 * d, device=device) * 0.001
scale = torch.ones(3, device=device)
base = torch.zeros(24, device=device)
pre = torch.full((t, 4), 0.25, device=device)
weight = torch.ones(d, device=device, dtype=torch.bfloat16)

outputs = npu_all_reduce_mhc_norm(
    h_out, residual, comb, post, fn, scale, base, pre, weight,
    group=group,
)
torch.npu.synchronize()
print(f"rank={dist.get_rank()} shapes={[tuple(x.shape) for x in outputs]}")
dist.barrier(group=group)
dist.destroy_process_group(group)
dist.destroy_process_group()
```

调用方管理 `group` 的生命周期；正常退出前先等待设备任务结束，再销毁通信组。
输入构造、异常处理及精度参考的完整示例见[多 rank 测试脚本](../test/all_reduce_mhc_norm_test.py)。

## 4. 详细方案设计

### 4.1 核分工与计算流水

Kernel 使用 MIX(1,2)。以下以每卡 32 AIC / 64 AIV、`N` 个 rank 为例，`g=N-1`：

| 阶段 | AIC 工作 | AIV 工作 |
| --- | --- | --- |
| AllReduce | 预取 residual 和 `fn` 到 L1，再向本组两个 AIV 推送 residual | 前 `64-g` 个 AIV 分片累加，最后 `g` 个 AIV 各负责一个 peer 的发送及 Drain |
| PostProject | 等待本组 AIV，执行 Cube 系数投影，Fixpipe 写出 partial | 全部 64 AIV 计算 mHC Post，生成投影 NZ 输入；主组同时发布 `z`、`y`、square |
| Finish | 全部 AIC 完成 FIX 后汇合，再逐组放行 AIV | AIV `0..T-1` 生成 mHC 系数，`T..2T-1` 执行 RMSNorm |

AllReduce 将 `40*T` 个 256B segment 均分到计算 AIV，每段含 128 个 BF16 元素。
每个计算 AIV 先用本 rank 数据初始化 FP32 accumulator，再轮询其余 rank 的 notify，
对已到达的数据进行累加并写入 GM workspace。通信 AIV 每个 Channel 提交一次
`WriteWithNotifyNbi`，在 AllReduce 汇合后完成 `Drain`。

PostProject 按隐藏维度分为 `26*192+128=5120` 的 27 个 K tile。32 个 AIC 中，
27 个主组覆盖全部 tile，额外 5 个 helper 组重算前 5 个 tile 的系数列 `[16,24)`；
对应主组计算 `[0,16)`，其余主组独立计算 24 列。helper 使用自己的 AIV 和 L1，
只生成投影输入，不重复发布 `z`、`y` 和 square。

每组两个 AIV 分别处理 token 0～3 和 token 4～7。T=6 时，第二个 AIV 只访问有效的
token 4、5，并为 Cube 的 token 6、7 生成零 NZ 行。两组 2-token VF 调用与 MTE3 写出重叠。
Cube 在四个分支上累加投影，Finish 再汇总全部 27 个 partial 和 square。

Sinkhorn 先按行最大值平移并取 exp。首轮行归一化在除法后加 `hc_eps`，随后列归一化
及后续行列迭代在分母中加 `hc_eps`；该 epsilon 位置是计算语义的一部分。

### 4.2 通信窗口与 Context

公开 Python 接口接收 ProcessGroup，内部根据其 communicator name 取得已有 HCCL 通信域，
通过本地 C++ `create_urma_context` 封装调用公共 `CommChannelBuilder<ChannelMode::URMA>`，
按 tag 创建或复用 HCCL Engine Context，建立数据 Channel 并取得各 Rank 的内置 Buffer 地址。
Python 按通信域名称和 Device 缓存 Context 与 Buffer 容量，不插入额外的 `dist.barrier()`。
算子不创建 Stream，也不拥有外部通信组。

| 资源 | 大小 | 用途 |
| --- | ---:| --- |
| HCCL Buffer 的通信前缀 | `1,311,232B` | 接收数据与 notify 的 ping/pong 窗口 |
| 本地 phase 保留区 | 32B | 位于 HCCL Buffer 偏移 `1,311,232B`，保存跨 launch 的通知序号 |
| URMA CommUdmaContext（AIV） | 1032B | rank、ChannelHandle 和各 Rank HCCL Buffer 地址 |
| CommContext Tensor | 1032B | 258 个 int32 元素的只读 URMA Context 视图 |

通信窗口固定按最大 T=8 分配：

```text
每个 peer / phase 的数据槽：8 * 5120 * sizeof(BF16) = 81920B
recv ping/pong：2 * 8 * 81920B = 1310720B
notify ping/pong：2 * 8 * 32B = 512B
接收与通知区合计：1311232B
加上本地 phase 保留区后，HCCL Buffer 至少需要 1311264B
```

T=6 实际发送 61,440B，T=8 发送 81,920B，数据槽步长和 notify 偏移保持不变。
`baseTag & 1` 选择 ping/pong，通知值为 `0x5A5A5A5A + baseTag`。
每个 peer 的 Channel、data 地址及 notify 地址均按通信域内的 rank 索引。

Python 缓存命中时直接复用 Context，不清零窗口、重建 Channel 或重置 phase。
公共 Builder 在首次创建时清零内置 Buffer；`aivNum` 由 Tiling 提供。
Context Tensor 不拥有底层内存；Buffer、Context 和 Channel 均由 HCCL 通信域管理，
不能对借用的 Buffer 单独调用 `aclrtFree`。

### 4.3 同步与片上内存复用

| 依赖 | 接口 / flag | 作用 |
| --- | --- | --- |
| 全部 AIV 的 FP32 accumulator 写出 → Post 输入搬入 | mode 0，flag 10，MTE3 arrive / MTE2 wait | 保证完整 FP32 `acc` 对后续 AIV 可见 |
| AIC residual 推送 → 本组 AIV Vector 读取 | mode 4，AIC ID 5 / 21，AIV 本地 ID 5 | 一对一保护各 sub-block 的 residual UB 区 |
| 本组两个 AIV 的 Post 写出 → AIC 投影 | mode 2，flag 3，MTE3 arrive / MTE1 wait | 覆盖 NZ、`z`、`y` 和 square 的发布 |
| 全部 AIC 的 FIX 写出完成 | mode 0，flag 9，FIX arrive / Scalar wait | 汇合所有系数 partial 的生产者 |
| 本组 AIC → 两个 AIV 的 Finish 准入 | mode 2，flag 8，FIX arrive / Scalar wait | 允许读取完整 partial / square 并复用 UB |

mode 0/1/2 共用各核的 flag 计数器，各阶段使用独立编号。核内 MTE2→V、V→MTE3
等依赖使用 notify/wait；AR/HCOMM 到 Post 的 UB 前缀复用还需 MTE3→MTE2 交接和
MTE2 排空。AIC 预取通过 MTE2→MTE1 事件和 MTE1 排空完成交接。

各阶段共享一个 Kernel 作用域的 UB pool，容量按最大阶段分配；residual 的专用 UB
区位于 AR 复用前缀之外，允许 AIC 在 AR 期间提前推送。L1 staging 和双缓冲 L0
也由 Kernel 统一分配，避免不同 tile 模板实例重复占用片上存储。

最后一个 AIV 更新本地 phase。phase 写回可能早于其他 AIV 的 Finish 写出完成，
资源回收和下一次执行的完成依据仍是 Kernel / Stream 同步。

### 4.4 workspace 与源码定位

用户 workspace 按最大 T=8 固定分配，大小为 `275328B`，各区按 128B 对齐：

| 区域 | offset（B） | 数据大小（B） |
| --- | ---:| ---:|
| FP32 accumulator | 0 | 163840 |
| 投影 partial | 163840 | 110592 |
| 平方和 square | 274432 | 864 |

末尾补齐至 128B。Host 额外计入 `GetLibApiWorkSpaceSize()` 返回的系统 workspace，
Kernel 按框架传入的用户 workspace 地址使用上述偏移。

| 实现 | 源码 |
| --- | --- |
| Kernel 入口、AllReduce、phase | [all_reduce_mhc_norm.cpp](../op_kernel/all_reduce_mhc_norm.cpp) |
| PostProject、Cube、核间同步 | [mhc_post_project.h](../op_kernel/mhc_post_project.h) |
| 系数计算与 RMSNorm | [mhc_finish.h](../op_kernel/mhc_finish.h) |
| Host Tiling | [tiling.cpp](../op_host/all_reduce_mhc_norm_tiling.cpp) |
| ACLNN 接口转发 | [aclnn_all_reduce_mhc_norm.cpp](../op_api/aclnn_all_reduce_mhc_norm.cpp) |
| Host 通信资源准备 | [Torch C++ 实现](../torch_extension/csrc/all_reduce_mhc_norm.cpp) |
| Python 接口 / TorchAir | [Python 包装与 converter](../torch_extension/all_reduce_mhc_norm.py) |

## 5. 编译、部署与运行

### 5.1 环境要求

- 硬件：满足第 2 节核数与链路要求的 Ascend 950PR / 950DT。
- 软件：匹配的 CANN toolkit / ops、PyTorch、torch_npu，以及提供资源注册、Channel 和
  `WriteWithNotifyNbi` 的 HCCL/HCOMM；TorchAir 仅在使用 converter 时需要。
- 构建依赖：CMake、gcc/g++、Python 开发头文件、`build` 和 `wheel`。
  可通过 `python3 -m pip install build wheel` 准备 wheel 构建依赖。
- 已验证的一组环境：CANN 9.2.3、Python 3.11.6、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post4。

设置实际路径，并在同一环境中完成编译、安装和运行：

```bash
export OPS_TRANSFORMER_ROOT=/path/to/ops-transformer
export CANN_HOME=/path/to/Ascend/cann
export OPP_INSTALL_ROOT=/path/to/custom_opp
source "${CANN_HOME}/set_env.sh"
cd "${OPS_TRANSFORMER_ROOT}"
```

### 5.2 编译并部署自定义算子包

```bash
bash build.sh --pkg --experimental --soc=ascend950 \
  --ops=all_reduce_mhc_norm -j8

bash "./build_out/cann-ops-transformer-custom_linux-$(uname -m).run" \
  --quiet --install-path="${OPP_INSTALL_ROOT}"

source "${OPP_INSTALL_ROOT}/vendors/custom_transformer/bin/set_env.bash"
```

默认 vendor 为 `custom`，对应 `vendors/custom_transformer`。显式指定 `--install-path`
后，安装脚本在该 vendor 下生成上述环境脚本，同时设置 `ASCEND_CUSTOM_OPP_PATH` 和
`LD_LIBRARY_PATH`。前者必须指向包含 `op_api` 的 vendor 根目录。

算子包也可通过 `--vendor_name=<name>` 自定义 vendor，此时安装包名和目录相应变为
`cann-ops-transformer-<name>_linux-<arch>.run`、`vendors/<name>_transformer`。

### 5.3 安装 Torch extension

以下命令在仓库根目录执行，选择性构建本算子的 wheel：

```bash
bash build.sh --torch_extension --experimental \
  --ops=all_reduce_mhc_norm

python3 -m pip install --force-reinstall --no-deps \
  build_out/cann_ops_transformer_custom-*.whl
```

该命令省略 `--vendor_name`，Python 包名为 `cann_ops_transformer_custom`，与示例和测试脚本一致。
若 wheel 构建指定 `--vendor_name=<name>`，包名会变为 `cann_ops_transformer_<name>`，调用方
需相应调整导入；算子包 vendor 与 Python 包名无需相同。

wheel 携带 Python 和 C++ 源码，首次调用由 `OpBuilder` JIT 编译原生扩展。
可设置 `MAX_JOBS=2` 限制编译并发，或通过 `TORCH_EXTENSIONS_DIR` 指定可写缓存目录。
只修改 Torch 包装或测试时，无需重新编译算子包。

### 5.4 运行

确认设备空闲且互联后，设置可见设备，运行第 3.4 节示例或第 6 节精度用例：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MAX_JOBS=2
```

测试新终端中需重新加载 CANN 及 vendor 环境脚本。不得仅因瞬时利用率为 0 就占用仍有进程的卡。

## 6. 测试与验证

### 6.1 多 rank 精度测试

[测试脚本](../test/all_reduce_mhc_norm_test.py) 会创建独立算子 group，
构造非对称 `comb`、非零 residual、覆盖全部 27 个 tile 的稀疏 `fn`，并检查七个输出。
`--tokens` 必须显式指定为 6 或 8，每次运行固定使用该 T：

```bash
cd "${OPS_TRANSFORMER_ROOT}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ALL_REDUCE_MHC_NORM_LAUNCHES=20

python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
  experimental/mc2/all_reduce_mhc_norm/test/all_reduce_mhc_norm_test.py \
  --tokens 6

python3 -m torch.distributed.run --standalone --nproc_per_node=8 \
  experimental/mc2/all_reduce_mhc_norm/test/all_reduce_mhc_norm_test.py \
  --tokens 8
```

2 / 4 rank 测试相应调整可见设备和 `--nproc_per_node`。执行次数为
`max(2, ALL_REDUCE_MHC_NORM_LAUNCHES)`，未设置环境变量时默认 3 次。

精度标准与测试数据的舍入边界配套：

| 输出 | 检查方式 |
| --- | --- |
| `reduced`、`z`、`y` | 精确比较；参考中保留 FP32 `acc` 及 BF16 `z/y` 舍入 |
| `new_post`、`new_comb`、`new_pre` | `atol=2e-6`、`rtol=1e-5`；投影测试权重可精确表示为 HF32 |
| `norm` | 有限值且最多相差 1 个 BF16 ULP |

测试逐轮改变输入以检查 ping/pong 复用，最后同步设备、销毁通信组并退出。
若同机端口冲突，可根据实际环境设置 `HCCL_HOST_SOCKET_PORT_RANGE=auto` 和
`HCCL_NPU_SOCKET_PORT_RANGE=auto`。

### 6.2 已验证结果

2026-12-09，在 aarch64 / openEuler 24.03 SP4、Ascend 950DT_9582（32 AIC / 64 AIV）和
第 5.1 节软件配置下，完成目标仓库的 Host/Tiling、ACLNN、AIC/AIV Kernel 及 Torch 原生扩展编译。
本次验证使用重命名后的 `AllReduceMhcNorm`、`aclnnAllReduceMhcNorm` 和
`npu_all_reduce_mhc_norm` 符号，未使用旧算子名。
同组 8 张卡通过 UB 全互联，测试结果如下：

| Token 数 | Rank 数 | 每 rank 连续轮数 | 七输出校验组数 | 结果 |
| --- | --- | --- | --- | --- |
| 6 | 8 | 20 | 160 | 全部通过 |
| 8 | 8 | 20 | 160 | 全部通过 |

每项测试均以退出码 0 结束，8 个 rank 均记录通信组正常销毁和测试通过；
测试后 8 张卡无运行进程。该结果覆盖固定 T 的单算子 eager 路径。

### 6.3 性能数据采集

多 rank 通算融合场景使用 `msprof`。以下命令采集现有 T=8 精度用例的设备任务：

```bash
msprof --output=./prof_t8 --ai-core=on --aic-mode=task-based \
  --aic-metrics=PipeUtilization --task-time=on --ascendcl=on \
  --application="python3 -m torch.distributed.run --standalone --nproc_per_node=8 experimental/mc2/all_reduce_mhc_norm/test/all_reduce_mhc_norm_test.py --tokens 8"
```

在各设备 `op_summary*.csv` 中按 `OP Type=AllReduceMhcNorm` 读取
`Task Duration(us)`。该数据包含通信及同步等待。精度脚本还会逐轮构造输入、执行 CPU 参考和
H2D 拷贝，可能影响各 rank 的目标提交时刻；其 Host 总耗时不是 Kernel 耗时。

性能对比应单独准备固定输入及通信资源，按每例 10 组相邻的“预热 → 同步 → 目标 → 同步”采样，
逐 rank 核对完整 launch 序列，分别取目标耗时中位数，再取各 rank 的最大值。
当前已有采集存在明显波动，未作为稳定性能基线发布。

## 7. 已知限制与注意事项

1. **固定规模**：仅支持 T=6/8、D=5120、4 路 residual；不替代 MoE、ReduceScatter 或 All-to-All。
2. **资源生命周期**：通信组由外部 owner 创建和销毁。首次准备和销毁前必须确认无在途访问；
   不得单独释放借用的 HCCL Buffer、Channel 或 Context。
3. **串行与窗口隔离**：同一 Context 不支持并发 launch/replay，也不得与同组其他 HCCL collective
   并发使用内置 Buffer。所有 rank 的 T 和调用顺序必须一致。
4. **初始化失败**：部分准备失败后保持 ready=0，不复用不完整资源；调用方应组织各 rank 收敛并重建独立通信组。
5. **拓扑约束**：需要每个 peer 的首条 UB_CTP link 对应不同本地 endpoint；不满足时不搜索替代 link。
6. **数值顺序**：AllReduce 按到达顺序累加，Cube 投影使用 HF32；不能从 BF16 `reduced` 重新构造内部 mHC Post 输入。
7. **图接入**：公开 group 包装只支持 eager。内部图适配需在编译/捕获前准备 Context，作为显式 Tensor 输入，
   并保持通信组有效直至所有 replay 结束；真实图捕获、回放和整网接入尚未验证。
8. **验证边界**：尚未直接校验 phase 精确值或同一 Context 下的 T 切换。phase 更新不能代替 Kernel 完成同步。
