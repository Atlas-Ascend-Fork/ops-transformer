# DualLevelGroupedMatmul

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：沿左矩阵的M轴分组，按专家执行MXFP4 E2M1双级量化矩阵乘。`weight`中每个专家的权重矩阵逻辑形状为`(K,N)`，采用FRACTAL_NZ格式。`y`的数据类型为FP16或BF16。
- 计算流程：按`level1_group_size`使用`x_level1_scale`和`weight_level1_scale`还原`x`和`weight`，然后按`level0_group_size`划分K段。每段的FP32部分和乘以`x_level0_scale`和`weight_level0_scale`中对应的值后跨段累加，最后加入可选的`bias`并转换为`dtype`指定的类型。

## 参数说明

下表按算子原型的注册顺序列出参数。分组矩阵乘中，`x`的shape为`(M,K)`，`y`的shape为`(M,N)`，E为专家数。`weight`和`weight_level1_scale`的转置形状为传入算子原型的形状。ACLNN和PyTorch调用方传入的形状、步长及参数名见各自的接口文档。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :---: | :--- | :--- | :---: |
| x | 输入 | 左矩阵，形状为`(M,K)`。 | FLOAT4_E2M1 | ND |
| x_level0_scale | 输入 | 左矩阵的level0 scale，形状为`(M,ceil(K/level0_group_size))`。 | FLOAT | ND |
| x_level1_scale | 输入 | 左矩阵的level1 scale，形状为`(M,ceil(K/(2×level1_group_size)),2)`。 | FLOAT8_E8M0 | ND |
| weight | 输入 | 全部专家的权重。非转置时为`(E,K,N)`，转置时为`(E,N,K)`。 | FLOAT4_E2M1 | FRACTAL_NZ |
| weight_level0_scale | 输入 | 权重的level0 scale，形状固定为`(E,ceil(K/level0_group_size),N)`。 | FLOAT | ND |
| weight_level1_scale | 输入 | 权重的level1 scale。非转置时为`(E,ceil(K/(2×level1_group_size)),N,2)`，转置时为`(E,N,ceil(K/(2×level1_group_size)),2)`。 | FLOAT8_E8M0 | ND |
| grouplist | 输入 | 专家分组信息。`group_list_type=0`或`group_list_type=1`时，形状为`(E,)`。`group_list_type=2`时，形状为`(E,2)`。 | INT64 | ND |
| bias | 可选输入 | 专家偏置，形状为`(E,N)`，缺省时按0处理。 | FLOAT | ND |
| y | 输出 | 矩阵乘结果，形状为`(M,N)`。 | FLOAT16、BF16 | ND |
| transpose_weight | 可选属性 | 权重是否转置，默认值为`false`。 | BOOL | - |
| group_list_type | 可选属性 | 0表示累计结束位置，1表示各组行数，2表示稀疏分组列表，默认值为0。 | INT | - |
| tuning_config | 可选属性 | 调优配置，仅支持`[0]`，默认值为`[0]`。 | LIST_INT | - |
| dtype | 必选属性 | 输出类型对应的GE枚举，支持FLOAT16或BF16。 | INT | - |
| level0_group_size | 可选属性 | 一个FP32 scale覆盖的K元素数，仅支持512，默认值为512。 | INT | - |
| level1_group_size | 可选属性 | 一个E8M0 scale覆盖的K元素数，仅支持32，默认值为32。 | INT | - |

## 约束说明

- 仅支持M轴分组。`x`和`weight`分别为2维和3维，可在秩已知时推导含未知维度的输出形状，实际tiling使用具体维度。E须大于0，K须为偶数，`weight`不转置时N也须为偶数。当`M > 0`且`N > 0`时，要求`K > 2`、`N > 1`。
- ACLNN和PyTorch单算子接口支持M为0或N为0的空输出，此时允许K为0。ACLNN第一段接口在参数校验通过后返回大小为0的workspace，PyTorch接口返回包含一个形状为`(M,N)`的空Tensor的TensorList。
- ACLNN的`x`、`weight`、`xLevel0Scale`、`perTokenScaleOptional`、`weightLevel0Scale`、`scaleOptional`和`out`均为长度为1的TensorList，`groupListOptional`为单个张量。PyTorch的`x`、`weight`、`x_level0_scale`、`x_level1_scale`、`weight_level0_scale`、`weight_level1_scale`和返回值`out`均为长度为1的列表，`group_list`为单个张量。传入`biasOptional`或`bias`时，也须使用长度为1的列表。
- `grouplist`指定的分组行数可小于或等于`x`的M轴长度。`group_list_type=0`时，末项不得超过M。`group_list_type=1`或`group_list_type=2`时，各组行数之和不得超过M。只计算`grouplist`覆盖的行。`group_list_type=2`时，每行为`[专家编号, 行数]`。非零行组在前，零行组在后，两类分组内部均按专家编号递增排列。`x`和`y`按`grouplist`的行顺序分段，`weight`、`weight_level0_scale`、`weight_level1_scale`和`bias`按专家编号索引。完整约束见 [ACLNN约束说明](docs/aclnnDualLevelGroupedMatmulWeightNz.md#约束说明)。
- 支持Torch单算子调用，不支持图模式。

## 调用说明

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| ACLNN API | [C++ 示例](examples/arch35/test_aclnn_dual_level_grouped_matmul_weight_nz.cpp) | 通过 [aclnnDualLevelGroupedMatmulWeightNz](docs/aclnnDualLevelGroupedMatmulWeightNz.md) 两段式接口调用。 |
| PyTorch API | [Python示例](examples/test_torch_dual_level_grouped_matmul.py) | 通过 [dual_level_grouped_matmul](docs/torchapi_dual_level_grouped_matmul.md) 接口调用。 |

构建算子包及运行示例见 [示例说明](examples/README.md)。UT和精度验证见 [测试说明](tests/README.md)。
