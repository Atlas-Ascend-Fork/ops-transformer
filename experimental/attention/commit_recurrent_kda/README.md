# CommitRecurrentKda

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：按每个请求接受的token前缀，将PA replay记录提交到对应的PA checkpoint块，完成KDA递推状态提交。只原地更新checkpoint，所有记录和控制张量保持只读。
- 计算公式：设请求$b$选择物理块$s_b$，第$h$个head的初始状态$S_{0}$从`checkpoint_state`的块$s_b$读取。对第$t$个接受的token（$t$从1开始，至该请求的`num_accepted_tokens`），按原顺序执行：
  $$
  S_{t}=S_{t-1}\operatorname{diag}(d_{t})+u_{t}k_{t}^{\mathsf T}
  $$
  其中$S_{t}$为更新后的状态矩阵（$D\times D$，最终写回checkpoint块$s_b$）；$u_{t}$、$k_{t}$、$d_{t}$依次取自`replay_u`、`replay_k`、`replay_decay`同块的第$t$条记录；$k_{t}^{\mathsf T}$表示行向量转置，$\operatorname{diag}(d_{t})$表示以$d_{t}$为对角线的对角矩阵。

## 参数说明

### 维度符号说明

- `B`本次逻辑batch数，由`state_indices`长度确定。
- `block_num`PA池的块数量，由第0轴确定；不是函数入参。
- `N`head数；与Mega配合时采用相同N。
- `D`head维度，当前实现固定为128。
- `S`replay池每块的token容量。

### 参数表

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| `checkpoint_state` | 输入/输出 | PA checkpoint池，原地更新，形状为`[block_num,N,D,D]`。 | FP32 | ND |
| `replay_u` | 输入 | PA更新向量U记录池，只读，形状为`[block_num,N,S,D]`。 | FP32 | ND |
| `replay_k` | 输入 | PA归一化K记录池，只读，形状为`[block_num,N,S,D]`。 | FP16 | ND |
| `replay_decay` | 输入 | PA指数化衰减系数记录池，只读，形状为`[block_num,N,S,D]`。 | FP32 | ND |
| `num_accepted_tokens` | 输入 | 每个请求接受的前缀长度，取值在`[0,S]`内，形状为`[B]`。 | INT32 | ND |
| `state_indices` | 输入 | 每个请求在checkpoint和三个记录池中共用的PA块号，取值在`[0,block_num)`内，形状为`[B]`。 | INT32 | ND |

四个池的块数一致，三个记录池的完整shape一致。每个池都允许第0轴非连续，其余轴必须连续；各自的`stride(0)`独立传入内核，可以彼此不同。第0轴步长不得小于一个块的元素数，块之间不能重叠。

请求$b$读取`replay_u[state_indices[b]]`、`replay_k[state_indices[b]]`、`replay_decay[state_indices[b]]`，并更新`checkpoint_state[state_indices[b]]`。

## 约束说明

- 所有输入为同一NPU上的普通Tensor，使用ND；Parameter先`.detach()`。
- 两个控制张量连续；池只允许第0轴非连续。
- 各维度为正：`B`、`block_num`、`S`等所有维度最小为1，不支持空Tensor。
- 块号范围为`[0,block_num)`，同次调用互不重复；块0是普通有效块。
- 接受计数在`[0,S]`内，且不得超过该请求本轮实际生成的有效记录长度；后者由调用方保证。
- replay必须来自对应checkpoint的同一轮生成，不能使用过期或尚未写入的记录。
- 每个请求按token顺序提交前缀，接受计数为0时，该checkpoint块完全不变。
- 未选checkpoint块、PA间隙、全部replay和控制张量保持不变。
- writable checkpoint不得与其他输入的有效存储区重叠，也不得设置`requires_grad=True`。
- 接口用于推理。

### aclgraph图模式

支持aclgraph图模式，即`torch_npu.npu.NPUGraph`/`torch_npu.npu.graph`的ACL Graph流捕获。捕获期间跳过设备张量的输入值校验；静态参数校验保留。普通调用（包括捕获前的预热）继续执行原有值校验。编译须在捕获前完成，调用方负责图及输入输出资源的生命周期和串行使用；内核对索引的处理保持不变。扩展通过`torch.library`注册PyTorch算子和Meta实现。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| PyTorch API | - | 通过[torchapi_commit_recurrent_kda](docs/torchapi_commit_recurrent_kda.md)接口调用CommitRecurrentKda算子。 |

在仓库根目录构建算子包和Torch扩展：

```bash
bash build.sh --pkg --experimental --soc=ascend950 --ops=commit_recurrent_kda
bash build.sh --torch_extension --experimental --ops=commit_recurrent_kda
```

每次构建只指定一个SoC。

安装构建产物后，导入Torch扩展以注册算子。

```python
import torch
import cann_ops_transformer_custom

# 池来自同一轮Mega，shape及步长满足上面的约束。
state_indices = torch.tensor([5, 0], dtype=torch.int32, device=checkpoint_state.device)
num_accepted_tokens = torch.tensor([4, 0], dtype=torch.int32, device=checkpoint_state.device)

torch.ops.cann_ops_transformer.commit_recurrent_kda(
    checkpoint_state,
    replay_u,
    replay_k,
    replay_decay,
    num_accepted_tokens,
    state_indices,
)
# 读取记录块5并更新checkpoint块5；checkpoint块0不变。
```

Native导出名保持`commit_recurrent_kda`。

## 测试

在Ascend 950PR&950DT系列产品环境安装上述产物后，从仓库根目录运行：

```bash
python -m pytest experimental/attention/commit_recurrent_kda/tests/ut -q
```

两种架构的调度测试在主机上模拟设备和当前流的 AIV 配额，检查启动任务数。其余测试使用已安装的扩展，优先加载 `cann_ops_transformer_custom`，未安装时加载 `cann_ops_transformer`。请确认扩展包含 `commit_recurrent_kda`。Meta 测试检查算子签名和输入类型。使用 `-m npu` 可单独运行设备测试，检查独立 PA 步长及存储偏移、前缀回放精度和非法控制量拦截。
