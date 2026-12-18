# commit_recurrent_kda

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：按每个请求接受的token前缀，将PA replay记录提交到对应的PA checkpoint块，完成KDA递推状态提交。只原地更新checkpoint，所有记录和控制张量保持只读。
- 计算公式：设请求$b$选择物理块$s_b$，第$h$个head的初始状态$S_{0}$从`checkpoint_state`的块$s_b$读取。对第$t$个接受的token（$t$从1开始，至该请求的`num_accepted_tokens`），按原顺序执行：
  $$
  S_{t}=S_{t-1}\operatorname{diag}(d_{t})+u_{t}k_{t}^{\mathsf T}
  $$
  其中$S_{t}$为更新后的状态矩阵（$D\times D$，最终写回checkpoint块$s_b$）；$u_{t}$、$k_{t}$、$d_{t}$依次取自`replay_u`、`replay_k`、`replay_decay`同块的第$t$条记录；$k_{t}^{\mathsf T}$表示行向量转置，$\operatorname{diag}(d_{t})$表示以$d_{t}$为对角线的对角矩阵。

## 函数原型

```python
torch.ops.cann_ops_transformer.commit_recurrent_kda(
    checkpoint_state: torch.Tensor,
    replay_u: torch.Tensor,
    replay_k: torch.Tensor,
    replay_decay: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
) -> None
```

公开接口只有六个Tensor，不接收`block_num`或`max_batch`。扩展通过`torch.library`注册PyTorch算子和Meta实现，包名随构建配置而定。

## 参数说明

维度符号：`B`为本次逻辑batch数，由`state_indices`长度确定；`block_num`为PA池的块数量，由第0轴确定，不是函数入参；`N`为head数，与Mega配合时采用相同N；`D`为head维度，当前实现固定为128；`S`为replay池每块的token容量。

|  参数名   | 参数类型 |  可选/必选 |    描述    |     数据类型    | 数据格式 | 维度(shape) | 非连续Tensor |
|---------|------------|----------|---------------|---------------|------------| --- | --- |
|  checkpoint_state  |  Tensor |  必选  |  表示PA checkpoint池，原地更新，即公式中的状态矩阵$S_{t}$。  |  float32  | ND |  [block_num,N,D,D]（4维）  | 支持第0轴非连续 |
|  replay_u  |  Tensor |  必选  |  表示PA更新向量U记录池，只读，即公式中的$u_{t}$。  |  float32  | ND |  [block_num,N,S,D]（4维）  | 支持第0轴非连续 |
|  replay_k  |  Tensor |  必选  |  表示PA归一化K记录池，只读，即公式中的$k_{t}$。  |  float16  | ND |  [block_num,N,S,D]（4维）  | 支持第0轴非连续 |
|  replay_decay  |  Tensor |  必选  |  表示PA decay记录池，只读，即公式中的$d_{t}$。  |  float32  | ND |  [block_num,N,S,D]（4维）  | 支持第0轴非连续 |
|  num_accepted_tokens  |  Tensor |  必选  |  表示每个请求接受的前缀长度，取值为[0,S]，且不得超过该请求本轮实际生成的有效记录长度。  |  int32  | ND |  [B]（1维）  | × |
|  state_indices  |  Tensor |  必选  |  表示每个请求在checkpoint和三个记录池中共用的PA块号，取值为[0,block_num)。  |  int32  | ND |  [B]（1维）  | × |

四个池的块数一致，三个记录池的完整shape一致。每个池都允许第0轴非连续，其余轴必须连续；各自的`stride(0)`独立传入内核，可以彼此不同。请求$b$读取`replay_u[state_indices[b]]`、`replay_k[state_indices[b]]`、`replay_decay[state_indices[b]]`，并更新`checkpoint_state[state_indices[b]]`。

## 返回值说明

该接口无返回值，计算结果原地写入`checkpoint_state`。

## 约束说明

- 该接口支持推理场景下使用。
- 该接口支持单算子模式调用，注册Meta与PrivateUse1实现，可通过TorchDynamo构图直接调用。
- 所有输入为同一NPU上的普通Tensor，使用ND；Parameter先调用`.detach()`。
- 两个控制张量连续；池只允许第0轴非连续，第0轴步长不得小于一个块的元素数，块之间不能重叠。
- 各维度为正：`B`、`block_num`、`S`等所有维度最小为1，不支持空Tensor。
- 块号范围为[0,block_num)，同次调用互不重复；块0是普通有效块。
- replay必须来自对应checkpoint的同一轮生成，不能使用过期或尚未写入的记录。
- 每个请求按token顺序提交前缀，接受计数为0时，该checkpoint块完全不变；未选checkpoint块、PA间隙、全部replay和控制张量保持不变。
- writable checkpoint不得与其他输入的有效存储区重叠，也不得设置`requires_grad=True`。
- 图捕获指`torch_npu.npu.NPUGraph`/`torch_npu.npu.graph`使用的ACL Graph流捕获机制。捕获期间跳过设备张量的输入值校验，静态参数校验保留；编译须在捕获前完成，调用方负责图及输入输出资源的生命周期和串行使用。

## 确定性/Batch一致性

- 确定性说明：默认支持确定性计算。
- Batch一致性说明：默认不支持Batch一致性；不同批量会选择不同执行路径，数值结果可能不一致。

## 调用示例

- 单算子模式调用：

```python
import torch
import torch_npu
import cann_ops_transformer_custom  # 扩展包名随构建配置而定

block_num, N, D, S = 8, 24, 128, 16
# 构造checkpoint池与三个replay记录池
checkpoint_state = torch.zeros(block_num, N, D, D, dtype=torch.float32).npu()
replay_u = torch.zeros(block_num, N, S, D, dtype=torch.float32).npu()
replay_k = torch.zeros(block_num, N, S, D, dtype=torch.float16).npu()
replay_decay = torch.zeros(block_num, N, S, D, dtype=torch.float32).npu()
# 两个请求分别使用块5和块0，接受前缀长度分别为4和0
state_indices = torch.tensor([5, 0], dtype=torch.int32, device=checkpoint_state.device)
num_accepted_tokens = torch.tensor([4, 0], dtype=torch.int32, device=checkpoint_state.device)

# 将replay记录提交到对应checkpoint块，结果原地写入checkpoint_state
torch.ops.cann_ops_transformer.commit_recurrent_kda(
    checkpoint_state,
    replay_u,
    replay_k,
    replay_decay,
    num_accepted_tokens,
    state_indices,
)
# 读取记录块5并更新checkpoint块5；checkpoint块0不变
```
