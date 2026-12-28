# moe_gating_top_k

## 产品支持情况

- <term>Ascend 960DT系列产品</term>：支持
- <term>Ascend 950PR&950DT系列产品</term>：支持
- <term>Atlas A3系列产品</term>：支持基础TopK功能，additional_bias和token_mask不生效
- <term>Atlas A2系列产品</term>：支持基础TopK功能，additional_bias和token_mask不生效
- <term>Atlas 200I/500 A2推理产品</term>：不支持
- <term>Atlas推理系列产品</term>：不支持
- <term>Atlas训练系列产品</term>：不支持

## 功能说明

MoeGatingTopK根据输入token的专家分数选择TopK个专家。`norm_type`决定归一化方式，`bias`参与专家排序，输出权重取自加偏置前的分数。

当同时传入`additional_bias`和`token_mask`时，`token_mask[t]`为True的token使用`additional_bias`参与排序，否则使用`bias`参与排序。只传入其中一个新增输入时，全部token使用`bias`，未传入`bias`时偏置按0处理。

- <term>Ascend 950PR&950DT系列产品</term>：additional_bias和token_mask生效。
- <term>Ascend 960DT系列产品</term>：additional_bias和token_mask生效。

- <term>Atlas A2系列产品</term>：按基础TopK功能执行，additional_bias和token_mask不生效。
- <term>Atlas A3系列产品</term>：按基础TopK功能执行，additional_bias和token_mask不生效。

## 函数原型

```python
cann_ops_transformer.moe_gating_top_k(
    x: torch.Tensor,
    k: int,
    *,
    bias: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    tid2eid: Optional[torch.Tensor] = None,
    additional_bias: Optional[torch.Tensor] = None,
    token_mask: Optional[torch.Tensor] = None,
    k_group: int = 1,
    group_count: int = 1,
    routed_scaling_factor: float = 1.0,
    eps: float = 1e-20,
    group_select_mode: int = 0,
    renorm: int = 0,
    norm_type: int = 0,
    out_flag: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
|---|---|---|---|---|---|
| x | Tensor | 必选 | token的专家分数输入，其中T为token数，E为专家数。 | float16、bfloat16、float32 | 2，`[T, E]` |
| k | int | 必选 | 每个token选择的专家数量，取值范围为`[1, EXPERT_COUNT / group_count * k_group]`。 | int | - |
| bias | Tensor | 可选 | 基础专家排序偏置，shape为`[EXPERT_COUNT]`。未传入时按零偏置处理。 | 与x相同 | 1 |
| input_ids | Tensor | 可选 | Hash模式的token索引，需与`tid2eid`同时传入。 | int32、int64 | 1 |
| tid2eid | Tensor | 可选 | Hash模式的token到专家映射表，需与`input_ids`同时传入。 | int32、int64 | 2 |
| additional_bias | Tensor | 可选 | token选择additional bias时使用的专家排序偏置，shape为`[E]`，与x的最后一维相等。 | 与x相同 | 1 |
| token_mask | Tensor | 可选 | 选择偏置分支的token掩码，shape为`[T]`，与x的第一维相等，数据类型为bool。 | bool | 1 |
| k_group | int | 可选 | 每个token选择的专家组数量，建议值为1。 | int | - |
| group_count | int | 可选 | 专家组数量，建议值为1。 | int | - |
| routed_scaling_factor | float | 可选 | 输出权重缩放系数，建议值为1.0。 | float | - |
| eps | float | 可选 | 归一化时使用的极小值，建议值为1e-20。 | float | - |
| group_select_mode | int | 可选 | 专家组选择模式，取值范围为0或1，建议值为0。 | int | - |
| renorm | int | 可选 | 是否对选中的权重重新归一化，取值范围为0或1，建议值为0。 | int | - |
| norm_type | int | 可选 | 归一化类型。0为Softmax，1为始终归一化的Sigmoid，2为始终归一化的SqrtSoftplus，3为由renorm控制是否归一化的Sigmoid。建议值为0。 | int | - |
| out_flag | bool | 可选 | 是否输出完整的归一化结果，建议值为False。 | bool | - |

## 约束说明

- `k`满足`1 <= k <= EXPERT_COUNT / group_count * k_group`。
- `1 <= k_group <= group_count`，且`k_group * EXPERT_COUNT / group_count >= k`。
- `additional_bias`和`token_mask`需要同时传入，单独传入其中一个时按基础偏置分支执行。
- `out_flag=False`时不输出有效的第三个结果，第三个输出为与x同形的占位张量，内容无效。

## 返回值说明

| 返回值 | 类型 | 描述 | 维度(shape) |
|---|---|---|---|
| y | Tensor | 选中专家的输出权重。 | `[NUM_ROWS, k]` |
| expert_idx | Tensor | 每个token选中的专家索引。 | `[NUM_ROWS, k]` |
| out | Tensor | 当`out_flag=True`时为完整的归一化结果。当`out_flag=False`时仍返回与`x`同形的占位Tensor，内容无效。 | `[T, E]，其中T为token数，E为专家数` |

## 调用示例

安装CANN ops-transformer PyTorch Extension后，在Ascend NPU上运行以下代码：

```python
import torch
import torch_npu  # noqa: F401
import cann_ops_transformer

device = torch.device("npu")
x = torch.log(torch.tensor([[0.6, 0.4], [0.6, 0.4]], device=device))
bias = torch.tensor([0.1, 0.0], device=device)
additional_bias = torch.tensor([0.0, 0.3], device=device)
token_mask = torch.tensor([True, False], device=device)

y, expert_idx, out = cann_ops_transformer.moe_gating_top_k(
    x,
    1,
    bias=bias,
    additional_bias=additional_bias,
    token_mask=token_mask,
    norm_type=0,
    renorm=0,
    out_flag=True,
)

assert expert_idx.cpu().tolist() == [[1], [0]]
assert torch.allclose(y.cpu(), torch.tensor([[0.4], [0.6]]))
```
