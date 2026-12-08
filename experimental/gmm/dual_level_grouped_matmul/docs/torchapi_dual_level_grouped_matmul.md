# dual_level_grouped_matmul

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

- 接口功能：本接口根据`group_list`沿`x`的行维度分组。每组`x`与`weight`中对应专家的FRACTAL_NZ矩阵相乘，跨K段累加后加入可选的`bias`。

- 计算公式

  先分别用`x_level1_scale`和`weight_level1_scale`还原`x`和`weight`，再计算每个level0 K段的部分和。

  $$
  P_{h,i,j} = \sum_{k \in G_h}
    \left(X_{i,k} \cdot S^{X,1}_{i,k}\right)
    \left(W_{e,k,j} \cdot S^{W,1}_{e,k,j}\right)
  $$

  将各段部分和乘以`x_level0_scale`和`weight_level0_scale`中对应的值，以FP32累加后加入`bias`，再转换为`output_dtype`指定的类型。

  $$
  Y_{i,j} = \operatorname{Cast}_{\mathrm{RINT}}\left(
    \sum_h P_{h,i,j} \cdot S^{X,0}_{i,h} \cdot S^{W,0}_{e,h,j} + B_{e,j}
  \right)
  $$

  $i$和$j$分别索引输入行和输出列，$e$是该行对应的专家。$G_h$是第$h$个level0分组的K范围，由`level0_group_size`决定。$S^{X,1}_{i,k}$和$S^{W,1}_{e,k,j}$分别取`x_level1_scale`和`weight_level1_scale`中覆盖位置$k$的值，分组大小由`level1_group_size`决定。输出公式中的$S^{X,0}$和$S^{W,0}$分别取`x_level0_scale`和`weight_level0_scale`中对应K段的值。省略`bias`时，$B_{e,j}$取0。RINT表示舍入到最近可表示值，等距时取偶数。

## 函数原型

`group_list`是必选参数，对应算子原型中的必选输入`grouplist`。

```python
cann_ops_transformer.dual_level_grouped_matmul(
    x,
    weight,
    x_level0_scale,
    x_level1_scale,
    weight_level0_scale,
    weight_level1_scale,
    group_list,
    *,
    level0_group_size=512,
    level1_group_size=32,
    bias=None,
    split_item=3,
    group_type=0,
    group_list_type=0,
    tuning_config=None,
    output_dtype=torch.bfloat16,
    x_dtype=None,
    weight_dtype=None,
    scale_dtype=None,
    per_token_scale_dtype=None,
) -> List[Tensor]
```

## 参数说明

`x`、`weight`、`x_level1_scale`和`weight_level1_scale`使用8位整型张量（`torch.int8`或`torch.uint8`）承载量化数据，实际数据类型见下表。可分别通过`x_dtype`、`weight_dtype`、`per_token_scale_dtype`和`scale_dtype`显式指定。

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| x | List[Tensor] | 必选 | 输入矩阵，对应公式中的$X$。沿M轴分组，打包前的形状为`(M,K)`。 | `torch_npu.float4_e2m1fn_x2` | (M,K/2) |
| weight | List[Tensor] | 必选 | 专家权重，对应公式中的$W$。E为专家数，N为输出列数。 | `torch_npu.float4_e2m1fn_x2` | 非转置时为`(E,K,N/2)`，转置时为`(E,K/2,N)`。 |
| x_level0_scale | List[Tensor] | 必选 | 输入矩阵的level0缩放因子，对应公式中的$S^{X,0}$。格式为ND。 | `torch.float32` | (M,ceil(K/level0_group_size)) |
| x_level1_scale | List[Tensor] | 必选 | 输入矩阵的level1缩放因子，对应公式中的$S^{X,1}$。格式为ND。 | `torch.float8_e8m0fnu` | (M,ceil(K/(2×level1_group_size)),2) |
| weight_level0_scale | List[Tensor] | 必选 | 专家权重的level0缩放因子，对应公式中的$S^{W,0}$。格式为ND。 | `torch.float32` | (E,ceil(K/level0_group_size),N) |
| weight_level1_scale | List[Tensor] | 必选 | 专家权重的level1缩放因子，对应公式中的$S^{W,1}$。使用ND格式，转置状态须与`weight`一致。 | `torch.float8_e8m0fnu` | (E,ceil(K/(2×level1_group_size)),N,2) |
| group_list | Tensor | 必选 | 专家分组信息。须传入有效张量。 | `torch.int64` | `group_list_type=0`或`group_list_type=1`时为`(E,)`，`group_list_type=2`时为`(E,2)`。 |
| level0_group_size | int | 可选 | `x_level0_scale`和`weight_level0_scale`中每个系数覆盖的K元素数。可省略，省略时取512，显式传入时仅支持512。 | - | - |
| level1_group_size | int | 可选 | `x_level1_scale`和`weight_level1_scale`中每个系数覆盖的K元素数。可省略，省略时取32，显式传入时仅支持32。 | - | - |
| bias | List[Tensor] | 可选 | 专家偏置，对应公式中的$B$。默认值为`None`，省略时按0处理。 | `torch.float32` | (E,N) |
| split_item | int | 可选 | 输出配置，支持2或3，默认值为3。本接口的输入和输出TensorList长度均为1，两种取值等价。 | - | - |
| group_type | int | 可选 | 仅支持0，默认0。 | - | - |
| group_list_type | int | 可选 | 0为累计结束位置，1为各组行数，2为稀疏分组列表。默认值为0，传入`None`时同样按0处理。 | - | - |
| tuning_config | List[int] | 可选 | 默认值为`None`。显式配置时支持`[0]`。 | - | - |
| output_dtype | `torch.dtype` | 可选 | 默认`torch.bfloat16`，传入`None`时也使用默认类型。 | `torch.float16`、`torch.bfloat16` | - |
| x_dtype | int | 可选 | `x`的编码类型。默认值为`None`，按表中类型解析。 | `torch_npu.float4_e2m1fn_x2` | - |
| weight_dtype | int | 可选 | `weight`的编码类型。默认值为`None`，按表中类型解析。 | `torch_npu.float4_e2m1fn_x2` | - |
| scale_dtype | int | 可选 | `weight_level1_scale`的编码类型。默认值为`None`，按表中类型解析。 | `torch_npu.float8_e8m0fnu` | - |
| per_token_scale_dtype | int | 可选 | `x_level1_scale`的编码类型。默认值为`None`，按表中类型解析。 | `torch_npu.float8_e8m0fnu` | - |

## 返回值说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| out | List[Tensor] | 必选 | 分组矩阵乘的结果，对应公式中的$Y$。列表长度为1，唯一元素为ND张量，位于与`x`相同的NPU，类型由`output_dtype`指定。 | `torch.float16`、`torch.bfloat16` | (M,N) |

## 约束说明

- 支持PyTorch单算子模式调用，不支持TorchAir图模式调用。
- 接口中的TensorList在PyTorch中以`List[Tensor]`表示。`x`、`weight`、`x_level0_scale`、`x_level1_scale`、`weight_level0_scale`、`weight_level1_scale`均须为长度为1的列表。传入`bias`时，`bias`也须为长度为1的列表。`x`、`weight`、`x_level0_scale`、`x_level1_scale`、`weight_level0_scale`、`weight_level1_scale`、`group_list`和传入的`bias`须位于同一NPU。
- `weight`须采用FRACTAL_NZ格式，其余张量输入须采用ND格式。`weight_level1_scale`按下文规定转置时可采用非连续排列，其余情况须连续。`x`、`weight`、`x_level0_scale`、`x_level1_scale`、`weight_level0_scale`、`weight_level1_scale`、`group_list`和传入的`bias`的存储偏移均须为0。
- K须为偶数，`weight`不转置时N也须为偶数。当`M > 0`且`N > 0`时，要求`K > 2`、`N > 1`。
- E的取值范围为`[1, 1024]`。M、K、N均不得超过`INT32_MAX - 1`。
- 支持M为0或N为0的空Tensor场景，此时允许K为0。返回值`out`包含一个形状为`(M,N)`的空Tensor。
- `group_list`指定的分组行数可小于或等于`x`的M轴长度，允许专家的行数为0。`out`仍为`(M,N)`。`group_list`中的值约束了输出数据的有效部分，`group_list`未指定的部分将不会参与更新。
  - `group_list_type=0`表示累计结束位置，各项须非负且非递减，最后一项不得超过M。
  - `group_list_type=1`表示各组行数，各项须非负，总和不得超过M。
  - `group_list_type=2`表示稀疏分组，形状为`(E,2)`，每行为`[expert_id, row_count]`。专家编号须在`[0,E)`内，各组行数须非负且总和不得超过M。非零行组在前，零行组在后，两类分组内部均按专家编号递增排列。

- 支持的数据类型组合见下表。

  | 场景 | `x` | `weight` | `x_level0_scale` | `x_level1_scale` | `weight_level0_scale` | `weight_level1_scale` | `group_list` | `bias` | `out` |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | FP16输出 | `torch_npu.float4_e2m1fn_x2` | `torch_npu.float4_e2m1fn_x2` | `torch.float32` | `torch.float8_e8m0fnu` | `torch.float32` | `torch.float8_e8m0fnu` | `torch.int64` | FLOAT32/null | `torch.float16` |
  | BF16输出 | `torch_npu.float4_e2m1fn_x2` | `torch_npu.float4_e2m1fn_x2` | `torch.float32` | `torch.float8_e8m0fnu` | `torch.float32` | `torch.float8_e8m0fnu` | `torch.int64` | FLOAT32/null | `torch.bfloat16` |

- 各张量参数支持的传入形状如下。列表参数对应列表中唯一的张量，`out`对应返回张量。

  | `weight`布局 | `x` | `weight` | `x_level0_scale` | `x_level1_scale` | `weight_level0_scale` | `weight_level1_scale` | `group_list` | `bias` | `out` |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 非转置 | `(M,K/2)` | `(E,K,N/2)` | `(M,ceil(K/level0_group_size))` | `(M,ceil(K/(2×level1_group_size)),2)` | `(E,ceil(K/level0_group_size),N)` | `(E,ceil(K/(2×level1_group_size)),N,2)` | `(E,)`或`(E,2)` | `(E,N)` | `(M,N)` |
  | 转置 | `(M,K/2)` | `(E,K/2,N)` | `(M,ceil(K/level0_group_size))` | `(M,ceil(K/(2×level1_group_size)),2)` | `(E,ceil(K/level0_group_size),N)` | `(E,ceil(K/(2×level1_group_size)),N,2)` | `(E,)`或`(E,2)` | `(E,N)` | `(M,N)` |

## 确定性计算

- 确定性说明：默认支持确定性计算。

## 调用示例

调用示例代码如下，仅供参考，PyTorch扩展的安装及执行过程请参考[运行PyTorch示例](../examples/README.md#运行pytorch示例)。

<!-- npu="950" id12 -->
- <term>Ascend 950PR&950DT系列产品</term>：

  单算子模式调用示例将打包后的`weight`转换为FRACTAL_NZ，显式传入`level0_group_size`和`level1_group_size`，调用PyTorch单算子接口执行分组矩阵乘并校验BF16类型的`out`。完整源码见[仓内示例](../examples/test_torch_dual_level_grouped_matmul.py)。

  ```python
  # Copyright (c) 2026 Huawei Technologies Co., Ltd.
  # Licensed under CANN Open Software License Agreement Version 2.0.
  """Run a dual-level MXFP4 grouped matmul and check both experts' outputs."""

  import importlib
  import os

  import torch
  import torch_npu


  def main():
      ops = importlib.import_module(
          os.environ.get("CANN_TRANSFORMER_PACKAGE", "cann_ops_transformer")
      )
      m, k, n, experts = 32, 640, 128, 2
      level0_group_size, level1_group_size = 512, 32
      fp4_elements_per_byte = 2
      mx_scale_pair = 2
      level1_pairs = k // (mx_scale_pair * level1_group_size)
      level0_groups = (k + level0_group_size - 1) // level0_group_size
      group_rows = m // experts
      packed_fp4_ones = 0x22
      e8m0_one, e8m0_two = 127, 128
      weight_level1_scale = 2
      tail_level0_scale = 2
      bias_step = 16
      format_nz, format_nd = 29, 2
      device = "npu:0"

      x = torch.full(
          (m, k // fp4_elements_per_byte),
          packed_fp4_ones,
          dtype=torch.int8,
          device=device,
      )
      weight = torch_npu.npu_format_cast(
          torch.full(
              (experts, k, n // fp4_elements_per_byte),
              packed_fp4_ones,
              dtype=torch.int8,
              device=device,
          ),
          format_nz,
      )
      x_level0 = torch.ones((m, level0_groups), dtype=torch.float32, device=device)
      x_level0[:, 1] = tail_level0_scale
      weight_level0 = torch.ones(
          (experts, level0_groups, n), dtype=torch.float32, device=device
      )
      weight_level0[:, 1, :] = tail_level0_scale
      x_level1 = torch.full(
          (m, level1_pairs, mx_scale_pair), e8m0_one, dtype=torch.uint8, device=device
      )
      weight_level1 = torch_npu.npu_format_cast(
          torch.full(
              (experts, level1_pairs, n, mx_scale_pair),
              e8m0_two,
              dtype=torch.uint8,
              device=device,
          ),
          format_nd,
      )
      group_list = torch.tensor([group_rows] * experts, dtype=torch.int64, device=device)
      bias = torch.full((experts, n), bias_step, dtype=torch.float32, device=device)
      bias[1, :] = bias_step + bias_step

      (output,) = ops.dual_level_grouped_matmul(
          [x],
          [weight],
          [x_level0],
          [x_level1],
          [weight_level0],
          [weight_level1],
          level0_group_size=level0_group_size,
          level1_group_size=level1_group_size,
          group_list=group_list,
          group_list_type=1,
          bias=[bias],
          output_dtype=torch.bfloat16,
      )

      matmul = weight_level1_scale * (
          level0_group_size
          + (k - level0_group_size) * tail_level0_scale * tail_level0_scale
      )
      expected = torch.arange(1, experts + 1, dtype=torch.float32) * bias_step + matmul
      expected = (
          expected.repeat_interleave(group_rows)
          .unsqueeze(1)
          .expand(m, n)
          .to(torch.bfloat16)
      )
      torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
      print(f"DualLevelGroupedMatmul passed, BF16 shape {tuple(output.shape)}")


  if __name__ == "__main__":
      main()
  ```
<!-- end id12 -->
