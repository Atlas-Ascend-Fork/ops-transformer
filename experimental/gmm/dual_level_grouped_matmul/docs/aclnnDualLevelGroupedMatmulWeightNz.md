# aclnnDualLevelGroupedMatmulWeightNz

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

- 接口功能：本接口根据`groupListOptional`沿`x`的行维度分组。每组`x`与`weight`中对应专家的FRACTAL_NZ矩阵相乘，跨K段累加后加入可选的`biasOptional`。

- 计算公式

  先分别用`perTokenScaleOptional`和`scaleOptional`还原`x`和`weight`，再计算每个level0 K段的部分和。

  $$
  P_{h,i,j} = \sum_{k \in G_h}
    \left(X_{i,k} \cdot S^{X,1}_{i,k}\right)
    \left(W_{e,k,j} \cdot S^{W,1}_{e,k,j}\right)
  $$

  将各段部分和乘以`xLevel0Scale`和`weightLevel0Scale`中对应的值，以FP32累加后加入`biasOptional`，再转换为`out`的元素类型。

  $$
  Y_{i,j} = \operatorname{Cast}_{\mathrm{RINT}}\left(
    \sum_h P_{h,i,j} \cdot S^{X,0}_{i,h} \cdot S^{W,0}_{e,h,j} + B_{e,j}
  \right)
  $$

  $i$和$j$分别索引输入行和输出列，$e$是该行对应的专家。$G_h$是第$h$个level0分组的K范围，由`level0GroupSize`决定。$S^{X,1}_{i,k}$和$S^{W,1}_{e,k,j}$分别取`perTokenScaleOptional`和`scaleOptional`中覆盖位置$k$的值，分组大小由`level1GroupSize`决定。输出公式中的$S^{X,0}$和$S^{W,0}$分别取`xLevel0Scale`和`weightLevel0Scale`中对应K段的值。省略`biasOptional`时，$B_{e,j}$取0。RINT表示舍入到最近可表示值，等距时取偶数。

## 函数原型

本接口采用[两段式调用](../../../../docs/zh/context/two_phase_api.md)。先调用`aclnnDualLevelGroupedMatmulWeightNzGetWorkspaceSize`获取工作空间大小和执行器，再调用`aclnnDualLevelGroupedMatmulWeightNz`执行计算。

```cpp
aclnnStatus aclnnDualLevelGroupedMatmulWeightNzGetWorkspaceSize(
    const aclTensorList *x,
    const aclTensorList *weight,
    const aclTensorList *biasOptional,
    const aclTensorList *scaleOptional,
    const aclTensorList *perTokenScaleOptional,
    const aclTensor     *groupListOptional,
    const aclTensorList *xLevel0Scale,
    const aclTensorList *weightLevel0Scale,
    int64_t             level0GroupSize,
    int64_t             level1GroupSize,
    int64_t             splitItem,
    int64_t             groupType,
    int64_t             groupListType,
    aclIntArray         *tuningConfigOptional,
    aclTensorList       *out,
    uint64_t            *workspaceSize,
    aclOpExecutor       **executor)
```

```cpp
aclnnStatus aclnnDualLevelGroupedMatmulWeightNz(
    void          *workspace,
    uint64_t      workspaceSize,
    aclOpExecutor *executor,
    aclrtStream   stream)
```

## aclnnDualLevelGroupedMatmulWeightNzGetWorkspaceSize

- **参数说明**

    <table style="table-layout: fixed; width: 1483px;">
    <colgroup>
    <col style="width: 220px">
    <col style="width: 90px">
    <col style="width: 240px">
    <col style="width: 370px">
    <col style="width: 150px">
    <col style="width: 110px">
    <col style="width: 190px">
    <col style="width: 113px">
    </colgroup>
    <thead>
    <tr>
    <th>参数名</th>
    <th>输入/输出</th>
    <th>描述</th>
    <th>使用说明</th>
    <th>数据类型</th>
    <th>数据格式</th>
    <th>维度(shape)</th>
    <th>非连续Tensor</th>
    </tr>
    </thead>
    <tbody>
    <tr>
    <td>x（const aclTensorList *）</td>
    <td>输入</td>
    <td>输入矩阵，对应公式中的<code>X</code>。</td>
    <td>TensorList长度为1，按M轴分组。</td>
    <td>FLOAT4_E2M1</td>
    <td>ND</td>
    <td>(M, K)</td>
    <td>×</td>
    </tr>
    <tr>
    <td>weight（const aclTensorList *）</td>
    <td>输入</td>
    <td>各专家的权重矩阵，对应公式中的<code>W</code>。</td>
    <td>根据传入形状、stride和存储排列识别转置。转置布局须满足约束说明。</td>
    <td>FLOAT4_E2M1</td>
    <td>FRACTAL_NZ</td>
    <td>传入形状为 (E,K,N)，原始布局见约束说明。</td>
    <td>√</td>
    </tr>
    <tr>
    <td>biasOptional（const aclTensorList *）</td>
    <td>可选输入</td>
    <td>各专家的偏置，对应公式中的<code>B</code>。</td>
    <td>可选，传入<code>nullptr</code>时按0处理。组内各行共享该专家的偏置。</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>(E, N)</td>
    <td>×</td>
    </tr>
    <tr>
    <td>scaleOptional（const aclTensorList *）</td>
    <td>输入</td>
    <td>权重level1缩放因子，对应公式中的<code>S^{W,1}</code>。</td>
    <td>须传入有效指针。每专家、每输出列、每个level1分组一个系数。仅在与<code>weight</code>同步转置且符合约束说明时，支持非连续排列。</td>
    <td>FLOAT8_E8M0</td>
    <td>ND</td>
    <td>传入形状为 (E,ceil(K/(2×level1GroupSize)),N,2)，转置存储形状为 (E,N,ceil(K/(2×level1GroupSize)),2)。</td>
    <td>√</td>
    </tr>
    <tr>
    <td>perTokenScaleOptional（const aclTensorList *）</td>
    <td>输入</td>
    <td>输入level1缩放因子，对应公式中的<code>S^{X,1}</code>。</td>
    <td>须传入有效指针。每行每个level1分组一个系数。</td>
    <td>FLOAT8_E8M0</td>
    <td>ND</td>
    <td>(M, ceil(K/(2×level1GroupSize)), 2)</td>
    <td>×</td>
    </tr>
    <tr>
    <td>groupListOptional（const aclTensor *）</td>
    <td>输入</td>
    <td>沿M轴的分组信息。</td>
    <td>须传入有效指针。<code>groupListType=0</code>或<code>groupListType=1</code>每专家一个元素；<code>groupListType=2</code>每行为 [expert_id, row_count]，按列表顺序划分输入行。</td>
    <td>INT64</td>
    <td>ND</td>
    <td><code>groupListType=0</code>或<code>groupListType=1</code>为 (E,)，<code>groupListType=2</code>为 (E,2)。</td>
    <td>×</td>
    </tr>
    <tr>
    <td>xLevel0Scale（const aclTensorList *）</td>
    <td>输入</td>
    <td>输入level0缩放因子，对应公式中的<code>S^{X,0}</code>。</td>
    <td>每行每个level0分组一个系数。</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>(M, ceil(K/level0GroupSize))</td>
    <td>×</td>
    </tr>
    <tr>
    <td>weightLevel0Scale（const aclTensorList *）</td>
    <td>输入</td>
    <td>权重level0缩放因子，对应公式中的<code>S^{W,0}</code>。</td>
    <td>每专家、每个level0分组、每输出列一个系数，维度与权重是否转置无关。</td>
    <td>FLOAT32</td>
    <td>ND</td>
    <td>(E, ceil(K/level0GroupSize), N)</td>
    <td>×</td>
    </tr>
    <tr>
    <td>level0GroupSize（int64_t）</td>
    <td>输入</td>
    <td><code>xLevel0Scale</code>和<code>weightLevel0Scale</code>中每个系数覆盖的K元素数。</td>
    <td>当前版本支持512。调用时显式传入。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>level1GroupSize（int64_t）</td>
    <td>输入</td>
    <td><code>perTokenScaleOptional</code>和<code>scaleOptional</code>中每个系数覆盖的K元素数。</td>
    <td>当前版本支持32。调用时显式传入。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>splitItem（int64_t）</td>
    <td>输入</td>
    <td>输出配置。</td>
    <td>调用时显式传入2或3，示例取3。输入和输出TensorList长度均为1，两种取值等价。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>groupType（int64_t）</td>
    <td>输入</td>
    <td>分组轴。</td>
    <td>固定为0，沿M分组。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>groupListType（int64_t）</td>
    <td>输入</td>
    <td>分组信息的表示方式。</td>
    <td>0表示累计结束位置，1表示各组行数，2表示 [专家编号, 行数] 稀疏列表。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>tuningConfigOptional（aclIntArray *）</td>
    <td>可选输入</td>
    <td>性能调优配置。</td>
    <td>支持<code>{0}</code>。传入<code>nullptr</code>等同于传入<code>{0}</code>。</td>
    <td>INT64</td>
    <td>-</td>
    <td>(1,)</td>
    <td>-</td>
    </tr>
    <tr>
    <td>out（aclTensorList *）</td>
    <td>输出</td>
    <td>分组矩阵乘的输出矩阵，对应公式中的<code>Y</code>。</td>
    <td>必传，TensorList长度为1。调用方预分配Device内存，元素类型决定输出类型。</td>
    <td>FLOAT16、BFLOAT16</td>
    <td>ND</td>
    <td>(M, N)</td>
    <td>×</td>
    </tr>
    <tr>
    <td>workspaceSize（uint64_t *）</td>
    <td>输出</td>
    <td>Device侧所需的workspace大小，单位为字节。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>executor（aclOpExecutor **）</td>
    <td>输出</td>
    <td>包含算子计算流程的执行器。</td>
    <td>供第二段接口使用。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    </tbody>
    </table>

- **返回值**

    aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

    第一段接口在以下参数校验失败时返回对应错误码。

    <table>
    <thead>
    <tr>
    <th style="width: 250px">返回码</th>
    <th style="width: 130px">码值</th>
    <th style="width: 850px">描述</th>
    </tr>
    </thead>
    <tbody>
    <tr>
    <td rowspan="2">ACLNN_ERR_PARAM_NULLPTR</td>
    <td rowspan="2">161001</td>
    <td>1. <code>x</code>、<code>weight</code>、<code>xLevel0Scale</code>、<code>perTokenScaleOptional</code>、<code>weightLevel0Scale</code>、<code>scaleOptional</code>、<code>groupListOptional</code>、<code>out</code>、<code>workspaceSize</code>或<code>executor</code>为空指针。</td>
    </tr>
    <tr>
    <td>2. <code>x</code>、<code>weight</code>、<code>xLevel0Scale</code>、<code>perTokenScaleOptional</code>、<code>weightLevel0Scale</code>、<code>scaleOptional</code>、<code>out</code>、<code>biasOptional</code>中，已传入的TensorList长度为1，但其元素为空指针。</td>
    </tr>
    <tr>
    <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
    <td rowspan="3">161002</td>
    <td>1. <code>x</code>、<code>weight</code>、<code>xLevel0Scale</code>、<code>perTokenScaleOptional</code>、<code>weightLevel0Scale</code>、<code>scaleOptional</code>、<code>out</code>、<code>biasOptional</code>中，已传入的TensorList长度不为1。</td>
    </tr>
    <tr>
    <td>2. <code>x</code>、<code>weight</code>、<code>xLevel0Scale</code>、<code>perTokenScaleOptional</code>、<code>weightLevel0Scale</code>、<code>scaleOptional</code>、<code>out</code>、<code>biasOptional</code>或<code>groupListOptional</code>中的张量违反适用的数据类型、秩、形状、格式、步长、存储偏移或存储范围约束。</td>
    </tr>
    <tr>
    <td>3. <code>level0GroupSize</code>、<code>level1GroupSize</code>、<code>groupType</code>、<code>groupListType</code>、<code>splitItem</code>或<code>tuningConfigOptional</code>的取值不符合约束。</td>
    </tr>
    </tbody>
    </table>

## aclnnDualLevelGroupedMatmulWeightNz

- **参数说明**

    | 参数名 | 输入/输出 | 描述 |
    | --- | --- | --- |
    | workspace | 输入 | 在Device侧申请的`workspace`内存地址。`workspaceSize`为0时，`workspace`可传入`nullptr`。 |
    | workspaceSize | 输入 | 由第一段接口`aclnnDualLevelGroupedMatmulWeightNzGetWorkspaceSize`获取的工作空间大小。 |
    | executor | 输入 | 由第一段接口获取的算子执行器。 |
    | stream | 输入 | 指定执行任务的Stream。 |

- **返回值**

    aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性说明：`aclnnDualLevelGroupedMatmulWeightNz`默认采用确定性实现。

- `perTokenScaleOptional`和`scaleOptional`的最内层两个元素分别对应连续的两个level1分组。
- `x`、`weight`、`xLevel0Scale`、`perTokenScaleOptional`、`weightLevel0Scale`、`scaleOptional`、`out`均须为长度为1的TensorList，且其中的张量须有效。传入`biasOptional`时，`biasOptional`也须为长度为1的TensorList，且其中的张量须有效。`groupListOptional`传入单个张量。
- E须大于0，K须为偶数，`weight`不转置时N也须为偶数。当`M > 0`且`N > 0`时，要求`K > 2`、`N > 1`。
- 支持M为0或N为0的空Tensor场景，此时允许K为0。参数校验通过后，第一段接口返回`ACLNN_SUCCESS`，`workspaceSize`为0。当M和N均不为0时，K为0将使第一段接口返回`ACLNN_ERR_PARAM_INVALID`。
- E、M、K、N均不得超过`INT32_MAX - 1`。用于张量寻址的维度乘积及权重补齐后的元素数须可用`int64_t`表示。
- `groupListOptional`按`groupListType`填写。允许专家的行数为0。`out`仍为`(M,N)`。
  - `groupListType=0`表示累计结束位置，各项须非负且非递减，最后一项不得超过M。
  - `groupListType=1`表示各组行数，各项须非负，总和不得超过M。
  - `groupListType=2`表示稀疏分组，形状为`(E,2)`，每行为`[expert_id, row_count]`。专家编号须在`[0,E)`内，行数须非负且总和不得超过M。非零行组在前，零行组在后，两类分组内部均按专家编号递增排列。`x`和`out`按`groupListOptional`的行顺序分段，`weight`、`weightLevel0Scale`、`scaleOptional`、`biasOptional`按专家编号选取。

- MXFP4 E2M1二级量化场景支持`weight`转置和非转置，`biasOptional`可省略。
  - 非空参数支持的数据类型组合见下表。

    | 场景 | x | weight | xLevel0Scale | weightLevel0Scale | perTokenScaleOptional | scaleOptional | biasOptional | groupListOptional | out |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | MXFP4 E2M1二级量化，FP16输出 | FLOAT4_E2M1 | FLOAT4_E2M1 | FLOAT32 | FLOAT32 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT32 | INT64 | FLOAT16 |
    | MXFP4 E2M1二级量化，BF16输出 | FLOAT4_E2M1 | FLOAT4_E2M1 | FLOAT32 | FLOAT32 | FLOAT8_E8M0 | FLOAT8_E8M0 | FLOAT32 | INT64 | BFLOAT16 |

  - 各张量参数支持的传入形状如下。对于TensorList参数，表中列出的是列表中唯一张量的形状。

    | 参数名 | `x` | `weight` | `biasOptional` | `scaleOptional` | `perTokenScaleOptional` | `groupListOptional` | `xLevel0Scale` | `weightLevel0Scale` | `out` |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | 数据格式与形状 | ND，`(M,K)` | FRACTAL_NZ，`(E,K,N)` | ND，`(E,N)`，传入`nullptr`时省略 | ND，`(E,ceil(K/(2×level1GroupSize)),N,2)` | ND，`(M,ceil(K/(2×level1GroupSize)),2)` | ND，`groupListType=0`或`groupListType=1`时为`(E,)`，`groupListType=2`时为`(E,2)` | ND，`(M,ceil(K/level0GroupSize))` | ND，`(E,ceil(K/level0GroupSize),N)` | ND，`(M,N)` |

  - 按下表的NZ存储形状为`weight`分配空间并填充FP4数据。`scaleOptional`的转置状态须与`weight`一致。

    | 布局 | weight的stride | weight的storage shape | scaleOptional的stride |
    | --- | --- | --- | --- |
    | 非转置 | `(K×N,N,1)` | `(E,ceil(N/64),ceil(K/16),16,64)` | `(ceil(K/(2×level1GroupSize))×N×2,N×2,2,1)` |
    | 转置 | `(K×N,1,K)` | `(E,ceil(K/64),ceil(N/16),16,64)` | `(N×ceil(K/(2×level1GroupSize))×2,2,ceil(K/(2×level1GroupSize))×2,1)` |

    非转置时，`weight`转NZ前的形状为`(E,K,N)`，`scaleOptional`的ND存储形状为`(E,ceil(K/(2×level1GroupSize)),N,2)`。转置时，`weight`转NZ前的形状为`(E,N,K)`，`scaleOptional`的ND存储形状为`(E,N,ceil(K/(2×level1GroupSize)),2)`。

## 调用示例

调用示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../../docs/zh/context/compile_and_run_sample.md)。算子包安装和仓内示例命令见[示例说明](../examples/README.md#运行aclnn示例)。

<!-- npu="950" id12 -->
- <term>Ascend 950PR&950DT系列产品</term>：

  以下示例使用两个专家，使用MXFP4 E2M1格式的`x`和FRACTAL_NZ格式的`weight`，传入`xLevel0Scale`、`perTokenScaleOptional`、`weightLevel0Scale`、`scaleOptional`，调用两段式ACLNN接口并校验BF16类型的`out`。完整源码见[仓内示例](../examples/arch35/test_aclnn_dual_level_grouped_matmul_weight_nz.cpp)。

  ```cpp
  /**
   * Copyright (c) 2026 Huawei Technologies Co., Ltd.
   * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
   * CANN Open Software License Agreement Version 2.0 (the "License").
   * Please refer to the License for details. You may not use this file except in compliance with the License.
   * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
   * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
   * See LICENSE in the root of the software repository for the full text of the License.
   */

  #include <cstdint>
  #include <cstring>
  #include <iostream>
  #include <memory>
  #include <stdexcept>
  #include <string>
  #include <vector>

  #include "acl/acl.h"
  #include "aclnnop/aclnn_dual_level_grouped_matmul_weight_nz.h"

  namespace {
  constexpr int32_t DEVICE_ID = 0;
  constexpr int64_t M = 32;
  constexpr int64_t K = 640;
  constexpr int64_t N = 128;
  constexpr int64_t EXPERTS = 2;
  constexpr int64_t GROUP_ROWS = M / EXPERTS;
  constexpr int64_t LEVEL0_GROUP_SIZE = 512;
  constexpr int64_t LEVEL1_GROUP_SIZE = 32;
  constexpr int64_t LEVEL0_GROUPS = (K + LEVEL0_GROUP_SIZE - 1) / LEVEL0_GROUP_SIZE;
  constexpr int64_t FP4_ELEMENTS_PER_BYTE = 2;
  constexpr int64_t MX_SCALE_PAIR = 2;
  constexpr int64_t LEVEL1_PAIRS = K / (MX_SCALE_PAIR * LEVEL1_GROUP_SIZE);
  constexpr float SECOND_LEVEL0_SCALE = 2.0F;
  constexpr float EXPERT_BIAS_STEP = 16.0F;
  constexpr float WEIGHT_LEVEL1_SCALE = 2.0F;
  constexpr uint32_t BF16_TO_FP32_SHIFT = 16;
  constexpr int64_t NZ_K = 16;
  constexpr int64_t NZ_N = 64;
  constexpr uint8_t FP4_ONES = 0x22;
  constexpr uint8_t E8M0_ONE = 127;
  constexpr uint8_t E8M0_TWO = 128;

  void Check(int status, const char* operation)
  {
      if (status != ACL_SUCCESS) {
          throw std::runtime_error(std::string(operation) + " failed, status=" + std::to_string(status));
      }
  }

  struct Runtime {
      aclrtStream stream = nullptr;
      bool initialized = false;
      bool deviceSet = false;

      ~Runtime()
      {
          if (stream != nullptr) {
              aclrtDestroyStream(stream);
          }
          if (deviceSet) {
              aclrtResetDevice(DEVICE_ID);
          }
          if (initialized) {
              aclFinalize();
          }
      }

      void Init()
      {
          Check(aclInit(nullptr), "aclInit");
          initialized = true;
          Check(aclrtSetDevice(DEVICE_ID), "aclrtSetDevice");
          deviceSet = true;
          Check(aclrtCreateStream(&stream), "aclrtCreateStream");
      }
  };

  struct DeviceBuffer {
      void* addr = nullptr;

      ~DeviceBuffer()
      {
          if (addr != nullptr) {
              aclrtFree(addr);
          }
      }

      void Allocate(size_t bytes)
      {
          if (bytes != 0) {
              Check(aclrtMalloc(&addr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
          }
      }
  };

  struct Tensor {
      DeviceBuffer buffer;
      aclTensor* desc = nullptr;
      aclTensorList* list = nullptr;

      ~Tensor()
      {
          if (list != nullptr) {
              aclDestroyTensorList(list);
          } else if (desc != nullptr) {
              aclDestroyTensor(desc);
          }
      }

      template <typename T>
      void Create(const std::vector<T>& host, const std::vector<int64_t>& shape, aclDataType dtype,
                  aclFormat format = ACL_FORMAT_ND, const std::vector<int64_t>& nzShape = {})
      {
          const size_t bytes = host.size() * sizeof(T);
          buffer.Allocate(bytes);
          Check(aclrtMemcpy(buffer.addr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copy input");
          std::vector<int64_t> strides(shape.size(), 1);
          for (size_t i = shape.size() - 1; i > 0; --i) {
              strides[i - 1] = strides[i] * shape[i];
          }
          const auto& storage = nzShape.empty() ? shape : nzShape;
          desc = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, format, storage.data(),
                                 storage.size(), buffer.addr);
          if (desc == nullptr) {
              throw std::runtime_error("aclCreateTensor failed");
          }
      }

      aclTensorList* AsList()
      {
          list = aclCreateTensorList(&desc, 1);
          if (list == nullptr) {
              throw std::runtime_error("aclCreateTensorList failed");
          }
          return list;
      }
  };

  void CheckOutput(const Tensor& y)
  {
      std::vector<uint16_t> output(M * N);
      const size_t bytes = output.size() * sizeof(uint16_t);
      Check(aclrtMemcpy(output.data(), bytes, y.buffer.addr, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy output");
      // Level1 contributes a factor of 2. The two level0 products are 1 and 4.
      constexpr float matmul =
          WEIGHT_LEVEL1_SCALE * (LEVEL0_GROUP_SIZE + (K - LEVEL0_GROUP_SIZE) * SECOND_LEVEL0_SCALE * SECOND_LEVEL0_SCALE);
      for (int64_t row = 0; row < M; ++row) {
          const float expected = matmul + EXPERT_BIAS_STEP * (row / GROUP_ROWS + 1);
          for (int64_t col = 0; col < N; ++col) {
              const uint32_t bits = static_cast<uint32_t>(output[row * N + col]) << BF16_TO_FP32_SHIFT;
              float actual;
              std::memcpy(&actual, &bits, sizeof(actual));
              if (actual != expected) {
                  throw std::runtime_error("Output mismatch at [" + std::to_string(row) + ", " + std::to_string(col) +
                                           "], expected " + std::to_string(expected) + ", got " + std::to_string(actual));
              }
          }
      }
      std::cout << "DualLevelGroupedMatmulWeightNz passed, BF16 shape (" << M << ", " << N << ")\n";
  }

  void RunExample(aclrtStream stream)
  {
      Tensor x, weight, xLevel0, xLevel1, weightLevel0, weightLevel1, groupList, bias, y;
      x.Create(std::vector<uint8_t>(M * K / FP4_ELEMENTS_PER_BYTE, FP4_ONES), {M, K}, ACL_FLOAT4_E2M1);
      // Every FP4 element is 1, so the NZ buffer can be filled directly in storage order.
      weight.Create(std::vector<uint8_t>(EXPERTS * K * N / FP4_ELEMENTS_PER_BYTE, FP4_ONES), {EXPERTS, K, N},
                    ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {EXPERTS, N / NZ_N, K / NZ_K, NZ_K, NZ_N});

      std::vector<float> xLevel0Host(M * LEVEL0_GROUPS, 1.0F);
      for (int64_t row = 0; row < M; ++row) {
          xLevel0Host[row * LEVEL0_GROUPS + 1] = SECOND_LEVEL0_SCALE;
      }
      std::vector<float> weightLevel0Host(EXPERTS * LEVEL0_GROUPS * N, 1.0F);
      std::vector<float> biasHost(EXPERTS * N, EXPERT_BIAS_STEP);
      for (int64_t expert = 0; expert < EXPERTS; ++expert) {
          for (int64_t col = 0; col < N; ++col) {
              weightLevel0Host[(expert * LEVEL0_GROUPS + 1) * N + col] = SECOND_LEVEL0_SCALE;
              biasHost[expert * N + col] = EXPERT_BIAS_STEP * (expert + 1);
          }
      }
      xLevel0.Create(xLevel0Host, {M, LEVEL0_GROUPS}, ACL_FLOAT);
      xLevel1.Create(std::vector<uint8_t>(M * LEVEL1_PAIRS * MX_SCALE_PAIR, E8M0_ONE), {M, LEVEL1_PAIRS, MX_SCALE_PAIR},
                     ACL_FLOAT8_E8M0);
      weightLevel0.Create(weightLevel0Host, {EXPERTS, LEVEL0_GROUPS, N}, ACL_FLOAT);
      weightLevel1.Create(std::vector<uint8_t>(EXPERTS * LEVEL1_PAIRS * N * MX_SCALE_PAIR, E8M0_TWO),
                          {EXPERTS, LEVEL1_PAIRS, N, MX_SCALE_PAIR}, ACL_FLOAT8_E8M0);
      groupList.Create(std::vector<int64_t>{GROUP_ROWS, GROUP_ROWS}, {EXPERTS}, ACL_INT64);
      bias.Create(biasHost, {EXPERTS, N}, ACL_FLOAT);
      y.Create(std::vector<uint16_t>(M * N, 0), {M, N}, ACL_BF16);

      constexpr int64_t splitItem = 3;
      constexpr int64_t groupType = 0;
      constexpr int64_t groupListType = 1;
      uint64_t workspaceSize = 0;
      aclOpExecutor* executor = nullptr;
      Check(aclnnDualLevelGroupedMatmulWeightNzGetWorkspaceSize(
                x.AsList(), weight.AsList(), bias.AsList(), weightLevel1.AsList(), xLevel1.AsList(), groupList.desc,
                xLevel0.AsList(), weightLevel0.AsList(), LEVEL0_GROUP_SIZE, LEVEL1_GROUP_SIZE, splitItem, groupType,
                groupListType, nullptr, y.AsList(), &workspaceSize, &executor),
            "aclnnDualLevelGroupedMatmulWeightNzGetWorkspaceSize");
      std::unique_ptr<aclOpExecutor, decltype(&aclDestroyAclOpExecutor)> plan(executor, aclDestroyAclOpExecutor);
      DeviceBuffer workspace;
      workspace.Allocate(workspaceSize);
      const auto runStatus = aclnnDualLevelGroupedMatmulWeightNz(workspace.addr, workspaceSize, plan.release(), stream);
      const auto syncStatus = aclrtSynchronizeStream(stream);
      Check(runStatus, "aclnnDualLevelGroupedMatmulWeightNz");
      Check(syncStatus, "aclrtSynchronizeStream");
      CheckOutput(y);
  }
  } // namespace

  int main()
  {
      try {
          Runtime runtime;
          runtime.Init();
          RunExample(runtime.stream);
      } catch (const std::exception& error) {
          std::cerr << error.what() << '\n';
          return 1;
      }
      return 0;
  }
  ```
<!-- end id12 -->
