# MegaMoE 训练前向 · Ascend 950

这是一个支持通用 shape 的 EP8 MoE 训练前向算子。模型指定每卡 token 容量、H、I、专家数和 TopK，每次前向可传入容量范围内的实际行数 S。算子将 token 发往持有对应专家的 rank，执行两次矩阵乘和 SwiGLU，再按源 token 顺序合并为 BF16 输出。W16A16 和 W8A8 共用 Python 接口，两路 gate/up 默认保存给反向使用。

[接口定义](#接口定义) · [权重格式](#权重格式) · [安装与调用](#安装与调用) · [八卡验证与性能](#八卡验证与性能) · [目录与代码架构](#目录与代码架构)

## 接口定义

每个 rank 先集体创建一次对称通信缓冲区，再按相同顺序调用前向。缓冲区的容量、专家归属和通信精度在构造时确定。各 rank 的输入应在各自的本地 NPU 上。

```python
def get_symm_buffer_for_mega_moe_train(
    group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
    num_shared_experts=0, *, aic_cores=None, precision="w16a16",
): ...

def mega_moe_forward(
    x, topk_ids, topk_weights, w1, w2, *, sym_buffer,
    shared_weight1=None, shared_weight2=None,
    weight_quant_mode="w16a16", shared_weight_quant_mode="w16a16",
    activation_clamp=10.0, recompute_l1=False, recompute_shared_l1=None,
    deterministic=True, precision=None,
): ...
```

`get_symm_buffer_for_mega_moe_train` 返回本 rank 的对称缓冲区，将它作为 `sym_buffer` 传给前向。一个 buffer 的多次调用串行使用；跨流调用由调用方建立依赖。

### 创建通信缓冲

| 参数 | 接口接受的值 |
| --- | --- |
| `group` | 已初始化的 8-rank 进程组。创建前将当前 NPU 设为本 rank 的设备。各 rank 使用相同的容量配置。 |
| `num_experts` | 全局路由专家数 E，8–2048，8 的倍数。每卡持有连续的 e=E/8 个专家。 |
| `num_max_tokens_per_rank` | 单卡容量 Smax，正整数且小于 2²⁴。还须满足 Smax × TopK < 2³¹ 和 8 × Smax × min(TopK,e) < 2³¹，并受可用设备内存限制。 |
| `num_topk` | 每个源 token 选择的路由专家数 TopK，1–min(32,E)。 |
| `hidden`、`intermediate_hidden` | H 为 256–8192，I 为 256–4096，**两者均须是 256 的倍数**。路由与共享专家共用 H、I。 |
| `num_shared_experts` | 每卡共享专家数 Es，0–4，默认 0。 |
| `aic_cores` | 默认 `None`，取平台报告的矩阵核数。显式值为 1–64 的整数，须有足够的矩阵核，每个矩阵核配两个向量核。 |
| `precision` | `"w16a16"`（默认）或 `"w8a8"`，决定激活通信格式及 buffer 容量。 |

### 执行前向

| 参数 | 形状、类型或取值 |
| --- | --- |
| `x` | 连续 BF16 张量 `[S,H]`，1 ≤ S ≤ Smax。一次调用内各 rank 的 S 相同。 |
| `topk_ids`、`topk_weights` | 连续 int32 与 FP32 张量，形状均为 `[S,TopK]`。调用方提供 [0,E) 内的全局专家编号，同一行内互异。权重取有限值，允许零和负数，直接使用原值。 |
| `w1`、`w2`、`shared_weight1`、`shared_weight2` | 见下方权重表。启用共享时两项共享权重须同时提供，Es=0 时省略共享权重。所有输入位于本 rank 的同一 NPU。 |
| `sym_buffer`、`precision` | 传该进程组创建的 buffer。forward 的可选 `precision` 若显式传入，须与 buffer 一致。 |
| `weight_quant_mode`、`shared_weight_quant_mode` | 路由、共享分支各自默认 `"w16a16"`；W8 使用 `"mxfp8_perblock"`。共享启用时只接受两路均 W8 或均 W16。 |
| `activation_clamp` | 默认 `10.0`。接受非负的 Python `int` 或 `float`，按 FP32 舍入后须为有限值，排除 `bool`。`None` 关闭截断，`0` 使用零阈值。gate 截上界，up 截上下界。八卡数值覆盖的阈值为 **10.0**。 |
| `recompute_l1`、`recompute_shared_l1` | 路由为布尔值，默认 `False`；共享默认 `None`（继承路由），也可单独传布尔值。`False` 保存该分支的 A/B，`True` 交由反向重算。 |
| `deterministic` | 仅接受 `True`（默认）。按原 TopK 槽序、再按共享专家编号顺序累加。 |

**返回** `(y, None, routed_ab, shared_ab)`。Y 为 BF16 `[S,H]`。启用保存的分支返回独立分配的两个 BF16 张量，对应截断前的 gate/up。路由 A/B 各为 `[C,I]`，其中 C=8×Smax×min(TopK,e)，前 N 行有效，N 为本卡实际接收的路由数；有效行按本地专家、源 rank、源 token、TopK 槽排序。共享 A/B 各为 `[Es,S,I]`，关闭共享时 `shared_ab=None`，开启重算的分支返回 `None`。

### 权重格式

下表中 `B` 表示本卡相应分支的专家数，路由取 e，共享取 Es。W1 取 `(N,K)=(2I,H)`，沿 N 先排 gate 再排 up；W2 取 `(N,K)=(H,I)`。这里的 K 是矩阵乘的收缩维。

| 精度与权重格式 | 每份投影权重的 Python 入参 |
| --- | --- |
| W8A8 ND | `(data, scale)`，连续 E4M3FN 数据 `[B,N,K]`。 |
| W8A8 NZ | `(data, scale)`，连续预打包 E4M3FN 数据 `[B,K/32,N,32]`。`data[b,k//32,n,k%32]` 对应 ND 的 `data[b,n,k]`。 |
| W16A16 ND | `(data, None)`，连续 BF16 数据 `[B,N,K]`。 |
| W16A16 NZ | `(packed_bf16, None)`，普通连续四维 BF16 张量 `[B,K/16,N,16]`。打包时令 `packed_bf16[b,k//16,n,k%16] = weight[b,n,k]`。 |

W8 两种格式共用连续 E8M0 scale `[B,N,K/64,2]`，最后两个位置分别对应相邻的两个 32 元素收缩组。FP8 数据与 scale 也可用保存相同编码的 uint8 张量传入。同一专家分支内 W1/W2 格式相同，路由与共享分支可分别选格式。

从连续三维 ND 准备以上四维 NZ 权重时，可在模型准备权重时执行 `weight.reshape(B, N, K // c0, c0).permute(0, 2, 1, 3).contiguous()`。W8 的 `c0=32`，W16 的 `c0=16`。W8 的 scale 沿用原值；权重更新后应使用与新权重对应的打包数据。

## 安装与调用

本算子发布通用 DSL 源码。在目标环境准备与 Ascend 平台匹配的 CANN、Bisheng、CANNBot-DSL、PyTorch 与 torch_npu。确保当前 Python 环境已安装 `build` 模块，然后在仓根构建并安装源码 wheel。

```sh
set -e
python3 -m build --version
op=megamoe_train_forward_no_moonep_dsl
bash build.sh --torch_extension --experimental --ops="$op" --vendor_name=megamoe
python3 -m pip install ./torch_extension/dist/cann_ops_transformer_megamoe-1.0.0-py3-none-any.whl
```

构建产物位于 `torch_extension/dist/`。也可将本算子目录下的 `op_dsl/` 加入 `PYTHONPATH`，使用 `import megamoe_train_forward_no_moonep_dsl as moe` 从源码调用。运行时按配置、实际 S、权重布局、保存开关和 clamp 准备对应程序。同一 buffer 的重复调用可复用已编译程序。首次编译应安排在正式计时或图捕获之前。

### BF16 调用示例

八个进程各自绑定一张 NPU，并加入同一个 HCCL 进程组。示例中的维度和本地权重由模型提供，启用至少一个共享专家。默认保存 routed 和 shared 两路 A/B。

```python
from cann_ops_transformer_megamoe.ops import megamoe_train_forward_no_moonep_dsl as moe

buf = moe.get_symm_buffer_for_mega_moe_train(
    group, num_experts=num_experts, num_max_tokens_per_rank=max_tokens,
    num_topk=topk, hidden=hidden, intermediate_hidden=intermediate,
    num_shared_experts=num_shared_experts,
)
y, _, routed_ab, shared_ab = moe.mega_moe_forward(
    x, topk_ids, topk_weights, (w1, None), (w2, None), sym_buffer=buf,
    shared_weight1=(shared_w1, None), shared_weight2=(shared_w2, None),
)
```

### W8A8 调用示例

使用同一组形状参数，buffer 指定 W8 通信格式，前向分别指定路由和共享的权重模式。ND 和 NZ 共用以下调用，数据与 scale 的排布见权重表。

```python
buf = moe.get_symm_buffer_for_mega_moe_train(
    group, num_experts=num_experts, num_max_tokens_per_rank=max_tokens,
    num_topk=topk, hidden=hidden, intermediate_hidden=intermediate,
    num_shared_experts=num_shared_experts, precision="w8a8",
)
y, _, routed_ab, shared_ab = moe.mega_moe_forward(
    x, topk_ids, topk_weights, (w1, s1), (w2, s2), sym_buffer=buf,
    shared_weight1=(shared_w1, shared_s1), shared_weight2=(shared_w2, shared_s2),
    weight_quant_mode="mxfp8_perblock", shared_weight_quant_mode="mxfp8_perblock",
)
```

关闭共享专家时使用 `num_shared_experts=0`，前向只传路由权重和相应模式。

## 八卡验证与性能

四项专项测试固定 **Ascend 950DT、EP8、每卡 32 AIC、UBMEM 固定专家归属**。每卡 S=Smax=16,384，H=7,168，I=3,072，全局路由专家 192 个（每卡 24 个），每卡 1 个共享专家，TopK=6，均衡路由。所有投影采用该格指定的权重格式，`activation_clamp=10.0`、`deterministic=True`，**路由和共享均关闭重算**。同一精度的 ND/NZ 对照仅改变权重排布。

每个专家收到 4,096 行，每卡核对完整 Y、路由 A/B 各自的前 98,304 行，以及共享 A/B 全部元素。参数范围表描述调用约束，下面的状态标识已完成的专项验证；其他形状、格式组合、保存开关和 clamp 值未获得同等覆盖。

该用例的本地路由权重物理形状如下。共享权重将首维 24 换为 1，其余各维相同。

| 权重张量 | W8 / W16 ND | W8 NZ | W16 NZ | W8 scale（ND 和 NZ 共用） |
| --- | --- | --- | --- | --- |
| W1（gate 和 up） | `[24,6144,7168]` | `[24,224,6144,32]` | `[24,448,6144,16]` | `[24,6144,112,2]` |
| W2 | `[24,7168,3072]` | `[24,96,7168,32]` | `[24,192,7168,16]` | `[24,7168,48,2]` |

下表为通过已安装源码 wheel 的公开入口测得的结果。四个用例均在八卡上对照独立 CPU Golden 验证了 Y 和有效范围内的 A/B。

| 专项配置 | 八卡精度（Y 和有效 A/B） | 整核均值 | 级联 MAC |
| --- | --- | ---: | ---: |
| W8A8 perblock，路由/共享均 ND | 8/8，零失配 | 18.280846 ms | 96.377% |
| W8A8 perblock，路由/共享均 NZ | 8/8，零失配 | 18.191626 ms | 96.856% |
| W16A16，路由/共享均 ND | 8/8，零失配 | 36.790648 ms | 95.649% |
| W16A16，路由/共享均 NZ | 8/8，零失配 | 36.310187 ms | 96.942% |

计时时将公开前向封装为自定义图节点，采用无打点图回放 105×2，每卡 210 次取第 148–207 次，逐轮取八卡最大值，再对 60 轮求均值。四个输出缓冲在捕获前分配，每次前向完整写回，按顺序复用空间并核验末次输出。该指标衡量前向写回耗时，不含每次分配及同时为多次反向持有 A/B 的成本。级联 MAC 按同精度、同工作量的独立两级 GMM 耗时除以融合前向耗时计算。

## 图模式调用

固定 shape 的前向支持手动图捕获和直接整图编译。先在图外创建并持有通信 buffer，用相同的输入规格、权重布局和保存开关预热，再使用 `torch.npu.graph` 或 `torch.compile(forward, backend="npugraph_ex", fullgraph=True, dynamic=False)`。

图回放默认复用输出地址。训练需要跨次保留 Y 和 A/B 时，整图编译可设置 `options={"clone_output": True, "clone_input": False}`；手动图应在下次回放前复制需要保留的输出。上述验证覆盖前向。

## 使用限制

- 当前 UBMEM 实现面向 EP8 固定专家归属。W8 权重配方支持 `mxfp8_perblock`。设计稿中的标准 `mxfp8`、W4A8 和路由、共享分别选不同精度或量化配方，留待后续实现。
- 以参数表中的 H、I 下限和 256 对齐要求为准。四格设备验证覆盖 1 个共享专家、32 个矩阵核、均衡路由、两分支同格式和 clamp 10。零共享、多共享、在同一 buffer 上改变实际 S、两分支分别选 ND/NZ，以及其他 clamp 值仍需各自的泛化验证。
- 同一 token 命中同一远端 rank 的多个专家时，已就绪的本地记录可以复用。记录尚未发布或缓存已满时，Dispatch 可能再次远读。全负零输入的输出符号位尚待专项验证。
- 调用方负责路由值合法、各 rank 同序进入。异常中途退出后，跨 rank 故障通知和原 buffer 安全复用尚未验证。

## 目录与代码架构

```text
README.md
torch_extension/__init__.py              公开 Python 入口
op_dsl/
├── LICENSE                              算子源码许可证，与仓库根目录相同
└── megamoe_train_forward_no_moonep_dsl/
    ├── api.py、runtime.py               入参、对称缓冲区、程序编译与启动
    ├── schedule/                        两种精度共用的 forward 和 routed wave 主循环
    ├── routing/                         Dispatch、Combine、Unpermute 和跨卡通信
    ├── common/                          共享布局、同步、SwiGLU 和 A/B 保存
    ├── w8a8/                            MXFP8 量化、权重与 scale 搬运、矩阵乘
    └── w16a16/                          BF16 激活、权重搬运、矩阵乘
```

先读[公开入口](torch_extension/__init__.py)看如何导入算子，再读[输入和返回约定](op_dsl/megamoe_train_forward_no_moonep_dsl/api.py)。

两种精度在构建时选择各自的权重读取、矩阵乘和激活写回实现，共用固定专家归属、跨卡传输和分批调度。一次前向按下表的依赖推进。

| 阶段 | 做什么 | 在哪里读代码 |
| --- | --- | --- |
| 入口与输入准备 | 检查形状和权重格式，复用八卡通信区。W8A8 对输入量化，W16A16 保留 BF16。 | [Python 接口](op_dsl/megamoe_train_forward_no_moonep_dsl/api.py) · [精度选择](op_dsl/megamoe_train_forward_no_moonep_dsl/schedule/factory.py) |
| 专家计算 | 先启动共享专家的第一层。路由按批推进，预发下一批 Dispatch，并将本批 GMM1、向量核上的 SwiGLU、前一批 GMM2 交叠。routed 分支在激活时乘路由权重。 | [共同前向流程](op_dsl/megamoe_train_forward_no_moonep_dsl/schedule/forward.py) · [路由主循环](op_dsl/megamoe_train_forward_no_moonep_dsl/schedule/waves.py) · [投影调度](op_dsl/megamoe_train_forward_no_moonep_dsl/schedule/stages.py) |
| 回传与合并 | Combine 按 token 的 Top-K 槽位把专家结果送回源卡。Unpermute 按原顺序累加路由与共享结果，再写 BF16 Y。已测的 16K 用例允许向量核随本核 shared GMM2 的输出块开始归并。 | [本核归并](op_dsl/megamoe_train_forward_no_moonep_dsl/routing/local_unpermute.py) · [通用归并](op_dsl/megamoe_train_forward_no_moonep_dsl/routing/unpermute.py) |

## 已验证环境

Ascend 950DT，CANN `9.3.0-weekly.20261104.01`，CANNBot-DSL `0.8.0`，目标 `dav-3510`。独立精度使用 9581，性能使用 9582。DSL 程序在与目标平台匹配的工具链上编译。
