# MegaMoE BF16 反向算子

这个目录可独立复制到 Ascend Linux 环境。核心是一个 CANNBOT-DSL 混合 AIC/AIV kernel。权重、激活和公开输入输出采用 BF16。矩阵乘、SwiGLU 和路由权重梯度先用 FP32 计算或归约，再在对应的 BF16 边界舍入。

## 仓库构建

在 `ops-transformer` 根目录构建 Ascend950 实验算子：

```bash
bash build.sh --opkernel --experimental --soc=ascend950 --ops=mega_moe_bf16_backward
```

环境提供 CANN OpKit 时，使用仓库的 CANNBOT-DSL 构建流程。使用 CANNBOT-DSL 0.8.4 wheel 构建 Python Native 产物时，产物目录为 `build/cannbot_dsl/mega_moe_bf16_backward/native`。Python 进程可通过 `cannbotdsl.aot.register_directory` 注册该目录。

预编译配置为 `H=5120`、`I=2304`、3 个本地专家、32 个 AIC 和 `row_capacity=209715`，使用 256 面板、反向重算和 `activation_clamp=10.0`。每次调用的有效专家行数仍由 `counts` 决定。其他配置可通过 `prepare_grouped` 即时编译。

## 调用

在算子目录下将 `op_dsl` 加入 `PYTHONPATH`。

```bash
export PYTHONPATH="$PWD/op_dsl${PYTHONPATH:+:$PYTHONPATH}"
```

`prepare_grouped(x, dy, alpha, w1, w2, counts, ...)` 接收本执行 rank 按专家顺序拼接的 BF16 行。`x`、`dy` 是 `[M,H]`，`alpha` 是 `[M]`，`w1` 是 `[E,H,2I]`，`w2` 是 `[E,I,H]`。W1 前 `I` 列是 gate，后 `I` 列是 up。`counts` 是长度为 `E` 的有效行数，允许空专家，`sum(counts)` 等于 `M`。当前实现支持 64 对齐的 `H` 和 `I`，每专家 token 数可任意变化。

```python
from mega_moe_backward import prepare_grouped

step = prepare_grouped(x, dy, alpha, w1, w2, counts, activation_clamp=10.0)
dx, dalpha, dw1, dw2 = step()
```

`reserve=(gate, up)` 可传入两份裁剪前的 BF16 `[M,I]` 数据，省去反向第一层矩阵重算。`activation_clamp=None` 关闭 clamp。开启时 gate 只截上界，up 截双侧，边界相等处通过梯度。`dalpha` 用未乘路由权重的激活计算，`alpha=0` 时也可能有梯度。空专家的两项权重梯度为零。

`prepare_grouped` 支持在 CPU 上打包输入。CPU 输入必须显式提供目标 Ascend NPU，例如 `device="npu:0"`。

`mega_moe_backward(...)` 是单 rank 的 token 顺序适配接口。它接受外部 TopK，按原 `(token,k)` 回填 `dalpha`，按 k 顺序和共享专家顺序用 FP32 求和得到 BF16 `dx`，并交付 routed/shared 的权重梯度。多 rank 调用通过 `prepare_grouped` 接入框架传来的本地执行行。EP 收发、跨 rank 合并及路由计划由调用方提供。

同一绑定可在当前流上重复调用。绑定持有已打包的行和权重引用，保存一次调用的权重梯度时应在重放前复制输出。`row_capacity` 可让同一份编译产物接收多个路由分布。

## 正确性验证

在算子目录执行下列命令。从固定种子生成的 BF16 输入出发，分别运行反向重算、保存激活、关闭 clamp 和 CPU 打包四个用例。FP64/autograd 参考显式模拟 BF16 舍入，逐项对拍 token 梯度、TopK 槽位的路由权重梯度及 routed/shared 权重梯度。用例包含 clamp 边界、零路由权重和空专家。

```bash
python3 tests/test_mega_moe_bf16_backward.py --device 0
```

可在预约板机前一次生成共享输入和 Native 产物，随后按设备执行检查。

```bash
python3 tests/test_mega_moe_bf16_backward.py --prepare /tmp/mega-moe-bf16-golden
python3 tests/test_mega_moe_bf16_backward.py --prepared /tmp/mega-moe-bf16-golden --device 0
```

## 调度

每个矩阵输出面板由一个 AIC 负责。调度根据有效专家行数和预估面板代价，把大、小任务分配给所有可用核。`dW1` 和 `dW2` 沿 M 轴在 L0C 归约后一次写出。L1 双缓冲提前接收下一个 K 面板，L0 双缓冲交替供给 MMAD。AIV 将加权激活、SwiGLU 两路梯度和 `dalpha` 合并计算。当前提供 128 和 256 两档方形面板用于同输入对照。

## 8P 性能

Ascend950DT 八卡，CANN 9.2.1，CANNBOT-DSL 0.8.4。H=5120，I=2304，每卡 3 个执行专家，平均 49,152 条专家行，路由种子 41。每卡保留 60 次原生 PMU 采样。计时范围为 BF16 反向 kernel。

| 路由 | Rank 负载峰均比 | 专家负载峰均比 | 最低 MAC Ratio | 平均 MAC Ratio | 平均耗时 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 均衡 | 1.000 | 1.000 | 91.6% | 91.70% | 23.634 |
| 长尾 | 1.304 | 2.134 | 91.3% | 91.52% | 23.687 |
| 极端偏斜 | 4.267 | 12.126 | 89.6% | 91.00% | 23.706 |
