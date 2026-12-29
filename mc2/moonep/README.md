# MoonEP

## 产品支持情况

| 产品 | 是否支持 |
|:------|:----------|
| <term>Ascend 950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

MoonEP是面向EP（Expert Parallelism）的算子库，通过动态冗余专家让各rank的token负载完全均衡。

MoonEP一次MoE层的前向和反向由四个接口组成：

- `dispatch`：前向完成规划并分发token；反向复用规划结果分发梯度。
- `prefetch_weight`：将本rank中被请求的home专家副本推送到对应消费rank的槽位。
- `combine`：按dispatch记录的路由回收并聚合专家输出。
- `reduce_grad`：将副本梯度归并回home专家。

`plan`在`dispatch`内部生成，调用方无需单独调用`plan`步骤。

`dispatch`、`combine`由`cann_ops_transformer`的ElasticBuffer承载。

`prefetch_weight`、`reduce_grad`使用MoonEP私有workspace。

## 核心概念

| 名称 | 说明 |
|:------|:------|
| `S` | 每rank token数 |
| `H` | hidden size，同时是专家FFN输入维 |
| `Hp` | 专家FFN中间维 |
| `K` | 每token top-k |
| `E` | EP组专家总数 |
| `R` | EP组rank数，即`num_ep_ranks` |
| `epn` | 每rank专家数，`epn = E / R` |
| `W` | 单组权重行宽，`W = H × Hp`，须为512的倍数 |
| `cap` | dispatch接收区行数；精确分配为`S × K`，最坏容量为`R × S × min(K, 2·epn)` |
| `H1` | `dispatch`的FP8 scales列宽；`float32`为`ceil(H / 128)`，`float8_e8m0fnu`为`Align2(ceil(H / 32))` |
| `Sg` | 单组mxfp8 scale视图的行宽 |
| `plan` | `dispatch`内部生成的规划结果，包含`cu_seqlens`、`experts_to_copy`、`vtopk` |

## 计算公式

以下公式描述MoonEP的关键规划、分发和归并关系；完整参数定义见[API文档](docs/torchapi_moonep.md)。

### 规划与接收量

本rank的top-k路由条目总数为：

$$N = S \times K$$

专家`e`的原始需求量为：

$$N_e = \sum_{i=0}^{S-1}\sum_{k=0}^{K-1}\mathbf{1}\left[e_{i,k}=e\right]$$

精确分配接收区：

$$cap = S \times K$$

按最坏容量分配：

$$cap = R \times S \times \min(K, 2 \times epn)$$

### reduce_grad归并

home专家的梯度为home种子梯度与所有副本梯度之和：

$$G_{\mathrm{home}}[e,:] = G_{\mathrm{seed}}[e,:] + \sum_{\substack{(r,s)\\ experts\_to\_copy[r,s]=e}} G_{\mathrm{replica}}[r,s,:]$$

归并结果写回原dtype：

$$G_{\mathrm{out}}[e,:] = \operatorname{Cast}_{dtype}\left(G_{\mathrm{home}}[e,:]\right)$$

## 参数说明

`Buffer`构造参数决定MoonEP的输入规模、通信域和权重/梯度类型；完整参数和逐接口说明见[API文档](docs/torchapi_moonep.md)。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
|:------|:------|:------|:------|:------|
| `S` | 输入 | 每rank token数 | `int` | - |
| `H` | 输入 | hidden size，同时是专家FFN输入维 | `int` | - |
| `Hp` | 输入 | 专家FFN中间维，决定权重行宽`W = H × Hp` | `int` | - |
| `K` | 输入 | 每token top-k | `int` | - |
| `E` | 输入 | EP组专家总数 | `int` | - |
| `num_ep_ranks` | 输入 | EP组rank数，须等于`group`的world size | `int` | - |
| `group` | 输入 | MoonEP上下文与ElasticBuffer共用的通信组 | `torch.distributed.ProcessGroup` | - |
| `num_sms` | 输入 | 预留参数，当前仅支持`None` | `int` | - |
| `token_padding` | 输入 | 预留参数，当前不生效 | `int` | - |
| `weight_dtype` | 输入 | 权重数据类型，支持`bf16`、`fp16`、`e4m3fn`、`e5m2` | `str`或`torch.dtype` | - |
| `grad_dtype` | 输入 | 梯度数据类型，支持`bf16`、`fp16`、`fp32` | `str`或`torch.dtype` | - |
| `comm_alg` | 输入 | 通信端口策略，仅支持`"auto"` / `"clos_only"`，默认值为`"auto"`。`"auto"`表示组网中的FullMesh端口和Clos端口都会使用；`"clos_only"`表示只使用Clos端口、不使用FullMesh端口 | `str` | - |

## 处理流程

### 前向

1. `dispatch`读取`topk_experts_sk`和`tokens_per_expert`，生成规划结果并分发token。
2. `prefetch_weight`根据`plan.experts_to_copy`推送权重，返回可用于专家计算的权重视图。
3. 专家网络使用`hidden_nvsh`和权重视图完成计算。
4. `combine`回收专家输出，按路由聚合为`(S, H)`。

### 反向

1. 调用方向`dispatch`传入输出梯度和前向`plan=plan`，复用规划结果分发梯度。
2. `combine`回收专家输入梯度为`(S, H)`。
3. `reduce_grad`根据`plan.experts_to_copy`归并副本梯度，产出home梯度。

## 通信端口策略

`Buffer`构造时通过`comm_alg`选择通信端口策略（构造期绑定，连接注册内存不可变，全EP rank须取相同值）：

- `auto`（默认）：组网中的FullMesh端口和Clos端口都会使用——共享（Clos网络）主平面 + per-pair mesh（FullMesh）第二平面，发射侧按等完成时间预算把部分流量分流到mesh面（双平面形态）。内部为URMA网络语义批路径：单jetty多对端批量读写远端rank数据，`reduce_grad`远端梯度免拷贝直读。共享建连失败（fullmesh-only拓扑等）自动回退per-pair mesh形态，调用方无感。
- `clos_only`：只使用Clos端口、不使用FullMesh端口——不建per-pair mesh第二平面；共享建连失败不回退per-pair而是直接报错。

## 接口概览

| 接口 | 说明 |
|:------|:------|
| `Buffer` | 构造时完成workspace、通信上下文和dtype定型 |
| `dispatch` | 前向token分发或反向梯度重分发 |
| `prefetch_weight` | 将请求的home专家副本预取到对应消费rank槽位 |
| `combine` | 专家输出回收与聚合 |
| `reduce_grad` | 副本梯度归并回home专家 |
| `barrier` | 组内对称堆自旋屏障 |
| `destroy` | 将通信上下文归还进程级缓存 |

## 约束说明

- 构造前完成`dist.init_process_group(backend="hccl")`；一进程一卡并绑定`torch.npu.set_device(local_rank)`。
- `comm_alg`仅支持`"auto"` / `"clos_only"`（默认`"auto"`），构造期绑定；同一EP通信域中的所有rank必须使用相同取值，同一实例的`dispatch`、`prefetch_weight`、`combine`、`reduce_grad`使用同一种端口策略。
- `2 <= num_ep_ranks <= 128`，且等于通信组world size；`E <= 1024`、`E % R == 0`、各rank的`S`一致。
- `S >= 1`、`Hp >= 1`、`1 <= K <= 32`且`K <= E`、`1 <= H <= 8192`；`W = H × Hp`须为512的倍数。
- 权重/梯度支持3组形态或W13交织形态，总宽不超过`3W`。
- `prefetch_weight`的FP8权重必须传scales；权重scale类型固定为`float8_e8m0fnu`，首维为`epn`，尾部展平后行宽须为32字节倍数。
- 规划结果可跨调用、跨前向/反向复用；同方向`dispatch → combine`之间不能再插入同方向dispatch。

完整参数、返回值和调用示例见[API文档](docs/torchapi_moonep.md)。

## 快速开始
以下示例可在单机 2 卡上运行。将代码保存为 `moonep_example.py`，然后执行：

```bash
torchrun --nproc_per_node=2 moonep_example.py
```

```python
import os

import torch
import torch.distributed as dist
import torch_npu
from cann_ops_transformer.ops.mc2.moonep import Buffer


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 2

    S, H, Hp, K, E = 1, 512, 1, 1, 2
    W = H * Hp
    epn = E // world_size
    buf = Buffer(S, H, Hp, K, E, world_size, dist.group.WORLD)

    hidden_sh = torch.full((S, H), float(rank + 1), dtype=torch.bfloat16, device="npu")
    route_weights_sk = torch.ones((S, K), dtype=torch.float32, device="npu")
    topk_experts_sk = torch.tensor([[1 - rank]], dtype=torch.int32, device="npu")
    tokens_per_expert = torch.bincount(topk_experts_sk.flatten().cpu(), minlength=E).to(
        dtype=torch.int32, device="npu"
    )

    hidden_nvsh, route_weights_nvs, _, plan = buf.dispatch(
        hidden_sh,
        route_weights_sk,
        topk_experts_sk,
        tokens_per_expert,
    )

    local_gate_weight = torch.ones((epn, W), dtype=torch.bfloat16, device="npu")
    local_up_weight = torch.ones_like(local_gate_weight)
    local_down_weight = torch.ones_like(local_gate_weight)
    (gate_view, up_view, down_view), _ = buf.prefetch_weight(
        plan=plan,
        local_gate_weight=local_gate_weight,
        local_up_weight=local_up_weight,
        local_down_weight=local_down_weight,
    )

    # Use the identity expert to keep the example focused on MoonEP calls.
    expert_output_nvsh = hidden_nvsh.clone()
    output_sh, _, _ = buf.combine(
        plan=plan,
        hidden_nvsh=expert_output_nvsh,
        route_weights_nvs=route_weights_nvs,
    )

    grad_expert_output_nvsh, _, _, _ = buf.dispatch(
        torch.ones_like(output_sh),
        plan=plan,
    )
    buf.combine(plan=plan, hidden_nvsh=grad_expert_output_nvsh)
    buf.reduce_grad(
        plan=plan,
        local_gate_grad=torch.ones_like(gate_view),
        local_up_grad=torch.ones_like(up_view),
        local_down_grad=torch.ones_like(down_view),
    )

    torch.npu.synchronize()
    print(f"MoonEP 2-card example passed on rank {rank}", flush=True)
    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```
## 调用说明

| 调用方式 | 样例代码 | 说明 |
|:----------|:----------|------|
| PyTorch接口调用 | [快速开始](#快速开始) | 通过`cann_ops_transformer.ops.mc2.moonep.Buffer`调用MoonEP接口 |
| 完整API参考 | [中文API文档](docs/torchapi_moonep.md) | 函数原型、参数、返回值、约束和示例 |
