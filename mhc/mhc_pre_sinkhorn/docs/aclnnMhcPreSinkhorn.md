# aclnnMhcPreSinkhorn

## 产品支持情况

<!-- npu="960" id1 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id7 -->

## 功能说明

- 接口功能：基于一系列计算得到mHC架构中hidden层的$\mathbf{H}'_{\text{res}}$和$\mathbf{H}_{\text{post}}$投影矩阵以及Attention或MLP层的输入矩阵$\mathbf{h}_{\text{in}}$。对$\mathbf{H}'_{\text{res}}$矩阵执行Sinkhorn迭代归一化变换，最终得到双随机矩阵$\mathbf{H}_{\text{res}}$；支持输出中间计算结果，用于反向梯度计算，包括sigmoid计算之后的$\mathbf{H^{pre}_l}$矩阵、输入x经RmsNorm归一化后的向量$\hat{z}$及其与$\mathbf{\varphi}$矩阵乘的结果、迭代过程中的中间归一化结果$\mathbf{normOut}$和求和结果$\mathbf{sumOut}$。其中，该接口在Cube中使用的计算模式为HF32。
- 计算公式

  下式中，$\varphi^{pre}_{l}$、$\varphi^{post}_{l}$和$\varphi^{res}_{l}$为$\varphi$沿第0维（输出行）依次按$n$、$n$、$n^2$行拆分得到的子矩阵，shape分别为$(n,nc)$、$(n,nc)$和$(n^2,nc)$。各投影将末维长度为$nc$的$\hat{z}$与对应子矩阵的转置相乘；残差分支的$n^2$个结果按行重排为$(n,n)$后执行Sinkhorn归一化。

  $$
  \begin{aligned}
  D &= n \cdot c,\quad z = \mathrm{flatten}(x,\ \text{最后两维})\\
  \mathbf{invRms} &= \left(\frac{1}{D}\sum_{j=0}^{D-1} z_j^2 + \epsilon_{norm}\right)^{-\frac{1}{2}}\\
  \hat{z} &= z \cdot \mathbf{invRms}\\
  \mathbf{hcBeforeNorm} &= z\varphi^{\mathsf{T}},\quad \mathbf{normalized} = \mathbf{hcBeforeNorm}\cdot\mathbf{invRms} = \hat{z}\varphi^{\mathsf{T}}\\
  p^{pre}_l &= \alpha^{pre}_{l} ·(\hat{z}(\varphi^{pre}_{l})^{\mathsf{T}}) + b^{pre}_{l}\\
  H^{post}_l &= \alpha^{post}_{l} ·(\hat{z}(\varphi^{post}_{l})^{\mathsf{T}}) + b^{post}_{l}\\
  H^{res}_l &= \alpha^{res}_{l} ·(\hat{z}(\varphi^{res}_{l})^{\mathsf{T}}) + b^{res}_{l}\\
  H^{pre}_l &= \sigma (p^{pre}_{l}) + \epsilon_{hc}\\
  H^{post}_l &= 2\sigma (H^{post}_{l})\\
  h_{in} &=\vec{x_{l}}H^{pre}_l
  \end{aligned}
  $$

  - 将$\mathbf{H^{res}_l}$作为输入，Sinkhorn变换共执行$\mathbf{numIters}$次迭代，迭代过程中生成中间归一化结果$\mathbf{normOut}[k]$和求和结果$\mathbf{sumOut}[k]$，最终输出最后一次迭代的$\mathbf{normOut}$作为变换结果。

    第一次迭代（初始化）：

    $$
    \begin{aligned}
        \mathbf{normOut}[0] &= \text{softmax}(\mathbf{H^{res}_l}, \dim=-1) + \epsilon_{hc}, \\
        \mathbf{sumOut}[1] &= \sum_{\dim=-2,\text{keepdim}=\text{True}} \mathbf{normOut}[0] + \epsilon_{hc}, \\
        \mathbf{normOut}[1] &= \frac{\mathbf{normOut}[0]}{\mathbf{sumOut}[1]}, \\
    \end{aligned}
    $$

    第$i$次迭代（$i = 1, 2, \dots, (\mathbf{numIters}-1)$）：

    $$
    \begin{aligned}
        \mathbf{sumOut}[2i] &= \sum_{\dim=-1,\text{keepdim}=\text{True}} \mathbf{normOut}[2i-1] + \epsilon_{hc}, \\
        \mathbf{normOut}[2i] &= \frac{\mathbf{normOut}[2i-1]}{\mathbf{sumOut}[2i]}, \\
        \mathbf{sumOut}[2i+1] &= \sum_{\dim=-2,\text{keepdim}=\text{True}} \mathbf{normOut}[2i] + \epsilon_{hc}, \\
        \mathbf{normOut}[2i+1] &= \frac{\mathbf{normOut}[2i]}{\mathbf{sumOut}[2i+1]}, \\
    \end{aligned}
    $$

  - 最终输出

    $$
    \mathbf{normOut}[2 \times \mathbf{numIters} - 1]
    $$

    $$
    \mathbf{sumOut}[2 \times \mathbf{numIters} - 1]
    $$

  - 符号说明

    | 符号                                       | 含义                                              |
    | ------------------------------------------ | ------------------------------------------------- |
    | $\mathbf{x}$                               | 输入张量（mHC层的输入数据） |
    | $\epsilon_{norm}$                               | RmsNorm的防除零参数，对应入参`normEps`             |
    | $\epsilon_{hc}$                                 | $H^{pre}_l$的sigmoid后偏移量及Sinkhorn归一化稳定项，对应入参`hcEps` |
    | $\text{softmax}(\cdot, \dim=-1)$           | 在最后一维执行softmax归一化                       |
    | $\sum_{\dim=d,\text{keepdim}=\text{True}}$ | 在指定维度$d$上求和并保持维度                     |
    | $\mathbf{normOut}[k]$                      | 第$k$步归一化中间结果                             |
    | $\mathbf{sumOut}[k]$                       | 第$k$步求和中间结果                               |
    | $\mathbf{numIters}$                        | 迭代次数（入参）                                  |

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用`aclnnMhcPreSinkhornGetWorkspaceSize`接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用`aclnnMhcPreSinkhorn`执行实际计算。

```c++
aclnnStatus aclnnMhcPreSinkhornGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *phi,
    const aclTensor *alpha,
    const aclTensor *bias,
    int64_t          hcMult,
    int64_t          numIters,
    double           hcEps,
    double           normEps,
    bool             needBackward,
    aclTensor       *hin,
    aclTensor       *hPost,
    aclTensor       *hRes,
    aclTensor       *hPre,
    aclTensor       *hcBeforeNorm,
    aclTensor       *invRms,
    aclTensor       *sumOut,
    aclTensor       *normOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```c++
aclnnStatus aclnnMhcPreSinkhorn(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnMhcPreSinkhornGetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1435px"><colgroup>
    <col style="width: 250px">
    <col style="width: 120px">
    <col style="width: 250px">
    <col style="width: 250px">
    <col style="width: 100px">
    <col style="width: 120px">
    <col style="width: 200px">
    <col style="width: 145px">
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
      </tr></thead>
    <tbody>
      <tr>
        <td>x（aclTensor*）</td>
        <td>输入</td>
        <td>待计算数据，表示网络中mHC层的输入数据。</td>
        <td>支持空Tensor。当B、S或T为0时跳过计算，主输出为空。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>(bs, seq_len, n, c)<br>(t, n, c)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>phi（aclTensor*）</td>
        <td>输入</td>
        <td>mHC的参数矩阵。沿第0维依次拆分：phi[0:n]对应pre投影，phi[n:2n]对应post投影，phi[2n:n²+2n]对应res投影。</td>
        <td>不支持空Tensor。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>(n * n + 2 * n, n * c)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>alpha（aclTensor*）</td>
        <td>输入</td>
        <td>mHC的缩放参数。alpha[0]、alpha[1]、alpha[2]分别对应pre、post、res投影。</td>
        <td>不支持空Tensor。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>(3)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>bias（aclTensor*）</td>
        <td>输入</td>
        <td>mHC的bias参数。bias[0:n]、bias[n:2n]、bias[2n:n²+2n]分别对应pre、post、res投影。</td>
        <td>不支持空Tensor。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>(n * n + 2 * n)</td>
        <td>√</td>
      </tr>
      <tr>
        <td>hcMult（int64_t）</td>
        <td>输入</td>
        <td>残差流数量，HC维度大小。</td>
        <td>当前仅支持4。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>numIters（int64_t）</td>
        <td>输入</td>
        <td>表示Sinkhorn算法迭代次数。</td>
        <td>当前仅支持20。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>hcEps（double）</td>
        <td>输入</td>
        <td>$H_{pre}$的sigmoid结果上累加的偏移量，同时用于Sinkhorn的softmax结果及行、列归一化分母的稳定项，对应公式中的$\epsilon_{hc}$。</td>
        <td>建议值：1e-6。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>normEps（double）</td>
        <td>输入</td>
        <td>RmsNorm的防除零参数。</td>
        <td>建议值：1e-6。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>needBackward（bool）</td>
        <td>输入</td>
        <td>是否输出反向计算所需的中间结果。</td>
        <td>需要使用中间结果进行反向计算时，须设置为true。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>hin（aclTensor*）</td>
        <td>输出</td>
        <td>输出的h_in作为Attention/MLP层的输入。</td>
        <td>对象指针不可为nullptr。数据类型与x相同。仅当x的B、S或T为0时支持空Tensor，且shape与x的零维度一致；其他场景不支持空Tensor。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>(bs, seq_len, c)<br>(t, c)</td>
        <td>×</td>
      </tr>
      <tr>
        <td>hPost（aclTensor*）</td>
        <td>输出</td>
        <td>输出的mHC的h_post变换矩阵。</td>
        <td>对象指针不可为nullptr。仅当x的B、S或T为0时支持空Tensor，且shape与x的零维度一致；其他场景不支持空Tensor。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>(bs, seq_len, n)<br>(t, n)</td>
        <td>×</td>
      </tr>
      <tr>
        <td>hRes（aclTensor*）</td>
        <td>输出</td>
        <td>输出的mHC的h_res变换矩阵。</td>
        <td>对象指针不可为nullptr。仅当x的B、S或T为0时支持空Tensor，且shape与x的零维度一致；其他场景不支持空Tensor。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>(bs, seq_len, n * n)<br>(t, n * n)</td>
        <td>×</td>
      </tr>
      <tr>
        <td>hPre（aclTensor*）</td>
        <td>输出</td>
        <td>需要反向时输出，做完sigmoid计算之后的hPre矩阵。</td>
        <td>对象指针不可为nullptr。当needBackward为false时，可使用包含0个元素的非空描述符（如shape=(0)）；输出内容无效，不得读取或用于反向计算。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>(bs, seq_len, n)<br>(t, n)</td>
        <td>×</td>
      </tr>
      <tr>
        <td>hcBeforeNorm（aclTensor*）</td>
        <td>输出</td>
        <td>需要反向时输出，x与phi矩阵乘的结果。</td>
        <td>对象指针不可为nullptr。当needBackward为false时，可使用包含0个元素的非空描述符（如shape=(0)）；输出内容无效，不得读取或用于反向计算。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>(bs, seq_len, n*n + 2*n)<br>(t, n*n + 2*n)</td>
        <td>×</td>
      </tr>
      <tr>
        <td>invRms（aclTensor*）</td>
        <td>输出</td>
        <td>需要反向时输出，RmsNorm计算得到的1/r。</td>
        <td>对象指针不可为nullptr。当needBackward为false时，可使用包含0个元素的非空描述符（如shape=(0)）；输出内容无效，不得读取或用于反向计算。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>(bs, seq_len, 1)<br>(t, 1)</td>
        <td>×</td>
      </tr>
      <tr>
        <td>sumOut（aclTensor*）</td>
        <td>输出</td>
        <td>需要反向时输出，每一次迭代的colSum/rowSum结果。</td>
        <td>对象指针不可为nullptr。当needBackward为false时，可使用包含0个元素的非空描述符（如shape=(0)）；输出内容无效，不得读取或用于反向计算。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>(numIters * 2, bs, seq_len, n)<br>(numIters * 2, t, n)</td>
        <td>×</td>
      </tr>
      <tr>
        <td>normOut（aclTensor*）</td>
        <td>输出</td>
        <td>需要反向时输出，每一次colSum/rowSum迭代后的comb结果。</td>
        <td>对象指针不可为nullptr。当needBackward为false时，可使用包含0个元素的非空描述符（如shape=(0)）；输出内容无效，不得读取或用于反向计算。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>(numIters * 2, bs, seq_len, n, n)<br>(numIters * 2, t, n, n)</td>
        <td>×</td>
      </tr>
      <tr>
        <td>workspaceSize（uint64_t*）</td>
        <td>输出</td>
        <td>返回需要在Device侧申请的workspace大小。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor（aclOpExecutor**）</td>
        <td>输出</td>
        <td>返回op执行器，包含了算子计算流程。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody>
  </table>

  说明：4维输入为BSND格式，3维输入为TND格式。其中bs表示Batch大小，seq_len表示单Batch序列长度，t表示所有Batch序列长度的累加和，n表示残差流数量，c表示尾轴隐藏维度大小。

- **返回值**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 1202px"><colgroup>
  <col style="width: 262px">
  <col style="width: 121px">
  <col style="width: 819px">
  </colgroup>
  <thead>
    <tr>
      <th>返回值</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>传入参数是必选输入、输出或者必选属性，且是空指针。needBackward为false时，hPre、hcBeforeNorm、invRms、sumOut和normOut仍为必选输出，传入nullptr也会报此错误。</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>输入、输出变量的数据类型、shape维度和数据格式不在支持的范围内。</td>
    </tr>
    <tr>
      <td>numIters不为20。</td>
    </tr>
    <tr>
      <td>n值非4。</td>
    </tr>
    <tr>
      <td>hcMult不为4。</td>
    </tr>
    <tr>
      <td>输出Tensor为非连续Tensor。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>调用NPU Runtime接口申请内存/创建Tensor失败。</td>
    </tr>
  </tbody>
  </table>

## aclnnMhcPreSinkhorn

- **参数说明**
  <table style="undefined;table-layout: fixed; width: 1154px"><colgroup>
  <col style="width: 153px">
  <col style="width: 121px">
  <col style="width: 880px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnMhcPreSinkhornGetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

- **返回值**

    返回aclnnStatus状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：

  - aclnnMhcPreSinkhorn默认采用确定性实现，相同输入多次调用结果一致。

- Batch一致性说明：
  <!-- npu="A3,910b" id8 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
    - 默认非Batch一致性实现，不支持通过aclrtSetSysParamOpt开启Batch一致性。
  <!-- end id8 -->
  <!-- npu="950" id9 -->
  - <term>Ascend 950PR&950DT系列产品</term>：
    - 默认非Batch一致性实现，支持通过aclrtSetSysParamOpt开启Batch一致性。开启Batch一致性后性能可能会有一定程度的劣化。
  <!-- end id9 -->

- 规格约束

  | 规格项        | 规格 | 规格说明                              |
  | :------------ | :--- | :------------------------------------ |
  | numIters      | 20   | 目前只支持20。                        |
  | n             | 4    | 目前只支持4。                         |

  <!-- npu="A3,910b" id10 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
    - 输入x仅支持4维BSND格式，shape为(bs, seq_len, n, c)。
    - 尾轴c需为128的倍数且取值范围为[1, 100000]；c非128对齐时，第一段接口返回ACLNN_ERR_PARAM_INVALID(161002)。
  <!-- end id10 -->
  <!-- npu="950" id11 -->
  - <term>Ascend 950PR&950DT系列产品</term>：
    - 输入x支持4维BSND格式和3维TND格式，shape分别为(bs, seq_len, n, c)和(t, n, c)。
    - TND格式下，t表示所有Batch序列长度的累加和；对应输出shape按参数说明中的t轴展开。
    - 尾轴c需为128的倍数且取值范围为[1, 100000]；不满足时，tiling阶段校验失败，第一段接口返回ACLNN_ERR_INNER_NULLPTR(561103)。
    - 输入phi的数据范围限定在$\pm \frac{1}{\sqrt{nc}}$范围内；hcEps和normEps取值均为1e-6时，在此范围内具有较好的数值稳定性。
  <!-- end id11 -->

## 调用示例

调用示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

本示例演示mHC正向计算的两段式接口调用：输入x为BF16，phi、alpha和bias为FP32；need_backward取true时，还会输出反向计算所需的中间结果。

```c++
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_mhc_pre_sinkhorn.h"

#define CHECK_RET(cond, return_expr)                                                                                   \
  do {                                                                                                               \
      if (!(cond)) {                                                                                                 \
          return_expr;                                                                                               \
      }                                                                                                              \
  } while (0)

#define LOG_PRINT(message, ...)                                                                                        \
  do {                                                                                                               \
      printf(message, ##__VA_ARGS__);                                                                                \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
  int64_t size = 1;
  for (int64_t dim : shape) {
      size *= dim;
  }
  return size;
}

void PrintTensorDataFloat(const std::vector<int64_t> &shape, void *device_addr)
{
  int64_t size = GetShapeSize(shape);
  std::vector<float> host_data(size, 0.0f);

  aclError ret = aclrtMemcpy(host_data.data(), size * sizeof(float), device_addr, size * sizeof(float),
                              ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Memcpy device to host failed, error: %d\n", ret); return);

  LOG_PRINT("Tensor data (first 10 elements): ");
  for (int64_t i = 0; i < std::min((int64_t)10, size); ++i) {
      LOG_PRINT("%f ", host_data[i]);
  }
  LOG_PRINT("\n");
}

void PrintTensorDataBfloat16(const std::vector<int64_t> &shape, void *device_addr)
{
  int64_t size = GetShapeSize(shape);
  std::vector<uint16_t> host_bf16(size);

  aclError ret = aclrtMemcpy(host_bf16.data(), size * sizeof(uint16_t), device_addr, size * sizeof(uint16_t),
                              ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Memcpy device to host failed, error: %d\n", ret); return);

  LOG_PRINT("Tensor data (first 10 elements, BF16 hex): ");
  for (int64_t i = 0; i < std::min((int64_t)10, size); ++i) {
      LOG_PRINT("0x%04x ", host_bf16[i]);
  }
  LOG_PRINT("\n");
}

// 初始化ACL运行时、Device上下文和执行Stream。
int InitAcl(int32_t device_id, aclrtContext &context, aclrtStream &stream)
{
  aclError ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed, error: %d\n", ret); return -1);

  ret = aclrtSetDevice(device_id);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed, error: %d\n", ret); return -1);

  ret = aclrtCreateContext(&context, device_id);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateContext failed, error: %d\n", ret); return -1);

  ret = aclrtSetCurrentContext(context);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetCurrentContext failed, error: %d\n", ret); return -1);

  ret = aclrtCreateStream(&stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed, error: %d\n", ret); return -1);

  return 0;
}

// 将FP32主机数据复制到Device，并创建连续的ACL Tensor。
int CreateAclTensorFloat32(const std::vector<float> &host_data, const std::vector<int64_t> &shape, void *&device_addr,
                           aclTensor *&tensor)
{
  int64_t size = GetShapeSize(shape) * sizeof(float);

  aclError ret = aclrtMalloc(&device_addr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed, error: %d\n", ret); return -1);

  ret = aclrtMemcpy(device_addr, size, host_data.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed, error: %d\n", ret); return -1);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; --i) {
      strides[i] = strides[i + 1] * shape[i + 1];
  }

  tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                            shape.size(), device_addr);
  CHECK_RET(tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return -1);

  return 0;
}

// 保留FP32位模式的高16位进行BF16截断转换，再创建输入Tensor。
int CreateAclTensorBfloat16(const std::vector<float> &host_data, const std::vector<int64_t> &shape, void *&device_addr,
                            aclTensor *&tensor)
{
  int64_t size = GetShapeSize(shape);
  std::vector<uint16_t> host_data_bf16(size);
  for (int64_t i = 0; i < size; ++i) {
      uint32_t bits = 0;
      std::memcpy(&bits, &host_data[i], sizeof(bits));
      host_data_bf16[i] = static_cast<uint16_t>(bits >> 16);
  }

  int64_t byte_size = size * sizeof(uint16_t);

  aclError ret = aclrtMalloc(&device_addr, byte_size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed, error: %d\n", ret); return -1);

  ret = aclrtMemcpy(device_addr, byte_size, host_data_bf16.data(), byte_size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed, error: %d\n", ret); return -1);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; --i) {
      strides[i] = strides[i + 1] * shape[i + 1];
  }

  tensor = aclCreateTensor(shape.data(), shape.size(), ACL_BF16, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                            shape.size(), device_addr);
  CHECK_RET(tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return -1);

  return 0;
}

// 为BF16输出分配Device内存，数据由算子写入。
int CreateAclTensorBfloat16Output(const std::vector<int64_t> &shape, void *&device_addr, aclTensor *&tensor)
{
  int64_t size = GetShapeSize(shape);
  int64_t byte_size = size * sizeof(uint16_t);

  aclError ret = aclrtMalloc(&device_addr, byte_size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed, error: %d\n", ret); return -1);

  tensor = aclCreateTensor(shape.data(), shape.size(), ACL_BF16, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                            shape.size(), device_addr);
  CHECK_RET(tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return -1);

  return 0;
}

// 为FP32投影矩阵或反向中间结果分配输出Tensor。
int CreateAclTensorFloat32Output(const std::vector<int64_t> &shape, void *&device_addr, aclTensor *&tensor)
{
  int64_t size = GetShapeSize(shape);
  int64_t byte_size = size * sizeof(float);

  aclError ret = aclrtMalloc(&device_addr, byte_size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed, error: %d\n", ret); return -1);

  tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                            shape.size(), device_addr);
  CHECK_RET(tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return -1);

  return 0;
}

struct Tensors {
  void *x_addr = nullptr, *phi_addr = nullptr, *alpha_addr = nullptr, *bias_addr = nullptr;
  void *hin_addr = nullptr, *h_post_addr = nullptr, *h_res_addr = nullptr;
  void *h_pre_addr = nullptr, *hc_before_norm_addr = nullptr, *inv_rms_addr = nullptr;
  void *sum_out_addr = nullptr, *norm_out_addr = nullptr;
  aclTensor *x = nullptr, *phi = nullptr, *alpha = nullptr, *bias = nullptr;
  aclTensor *hin = nullptr, *h_post = nullptr, *h_res = nullptr;
  aclTensor *h_pre = nullptr, *hc_before_norm = nullptr, *inv_rms = nullptr;
  aclTensor *sum_out = nullptr, *norm_out = nullptr;
};

int CreateInputTensors(const std::vector<int64_t> &x_shape, const std::vector<int64_t> &phi_shape,
                       const std::vector<int64_t> &alpha_shape, const std::vector<int64_t> &bias_shape,
                       Tensors &tensors)
{
  std::vector<float> x_host_data(GetShapeSize(x_shape), 1.0f);
  std::vector<float> phi_host_data(GetShapeSize(phi_shape), 1.0f / std::sqrt(static_cast<float>(phi_shape[1])));
  std::vector<float> alpha_host_data(3, 1.0f);
  std::vector<float> bias_host_data(GetShapeSize(bias_shape), 1.0f);

  int ret = CreateAclTensorBfloat16(x_host_data, x_shape, tensors.x_addr, tensors.x);
  CHECK_RET(ret == 0, LOG_PRINT("Create x_tensor failed\n"); return -1);
  ret = CreateAclTensorFloat32(phi_host_data, phi_shape, tensors.phi_addr, tensors.phi);
  CHECK_RET(ret == 0, LOG_PRINT("Create phi_tensor failed\n"); return -1);
  ret = CreateAclTensorFloat32(alpha_host_data, alpha_shape, tensors.alpha_addr, tensors.alpha);
  CHECK_RET(ret == 0, LOG_PRINT("Create alpha_tensor failed\n"); return -1);
  ret = CreateAclTensorFloat32(bias_host_data, bias_shape, tensors.bias_addr, tensors.bias);
  CHECK_RET(ret == 0, LOG_PRINT("Create bias_tensor failed\n"); return -1);
  return 0;
}

int CreateOutputTensors(const std::vector<int64_t> &hin_shape, const std::vector<int64_t> &h_post_shape,
                        const std::vector<int64_t> &h_res_shape, const std::vector<int64_t> &h_pre_shape,
                        const std::vector<int64_t> &hc_before_norm_shape, const std::vector<int64_t> &inv_rms_shape,
                        const std::vector<int64_t> &sum_out_shape, const std::vector<int64_t> &norm_out_shape,
                        Tensors &tensors)
{
  int ret = CreateAclTensorBfloat16Output(hin_shape, tensors.hin_addr, tensors.hin);
  CHECK_RET(ret == 0, LOG_PRINT("Create hin_tensor failed\n"); return -1);
  ret = CreateAclTensorFloat32Output(h_post_shape, tensors.h_post_addr, tensors.h_post);
  CHECK_RET(ret == 0, LOG_PRINT("Create h_post_tensor failed\n"); return -1);
  ret = CreateAclTensorFloat32Output(h_res_shape, tensors.h_res_addr, tensors.h_res);
  CHECK_RET(ret == 0, LOG_PRINT("Create h_res_tensor failed\n"); return -1);
  ret = CreateAclTensorFloat32Output(h_pre_shape, tensors.h_pre_addr, tensors.h_pre);
  CHECK_RET(ret == 0, LOG_PRINT("Create h_pre_tensor failed\n"); return -1);
  ret = CreateAclTensorFloat32Output(hc_before_norm_shape, tensors.hc_before_norm_addr, tensors.hc_before_norm);
  CHECK_RET(ret == 0, LOG_PRINT("Create hc_before_norm_tensor failed\n"); return -1);
  ret = CreateAclTensorFloat32Output(inv_rms_shape, tensors.inv_rms_addr, tensors.inv_rms);
  CHECK_RET(ret == 0, LOG_PRINT("Create inv_rms_tensor failed\n"); return -1);
  ret = CreateAclTensorFloat32Output(sum_out_shape, tensors.sum_out_addr, tensors.sum_out);
  CHECK_RET(ret == 0, LOG_PRINT("Create sum_out_tensor failed\n"); return -1);
  ret = CreateAclTensorFloat32Output(norm_out_shape, tensors.norm_out_addr, tensors.norm_out);
  CHECK_RET(ret == 0, LOG_PRINT("Create norm_out_tensor failed\n"); return -1);
  return 0;
}

void DestroyTensors(Tensors& tensors)
{
  aclTensor* list[] = {tensors.x, tensors.phi, tensors.alpha, tensors.bias, tensors.hin, tensors.h_post, tensors.h_res, tensors.h_pre, tensors.hc_before_norm, tensors.inv_rms, tensors.sum_out, tensors.norm_out};
  for (aclTensor* item : list) {
      if (item != nullptr) {
          aclDestroyTensor(item);
      }
  }
}

void FreeDeviceMemory(Tensors& tensors)
{
  void* list[] = {tensors.x_addr, tensors.phi_addr, tensors.alpha_addr, tensors.bias_addr, tensors.hin_addr, tensors.h_post_addr, tensors.h_res_addr, tensors.h_pre_addr, tensors.hc_before_norm_addr, tensors.inv_rms_addr, tensors.sum_out_addr, tensors.norm_out_addr};
  for (void* item : list) {
      if (item != nullptr) {
          aclrtFree(item);
      }
  }
}

int main()
{
  int32_t device_id = 0;
  aclrtContext context = nullptr;
  aclrtStream stream = nullptr;
  Tensors tensors;

  // BSND输入：Batch大小、序列长度、残差流数量和隐藏维度大小。
  int64_t bs = 2, seq_len = 128, n = 4, c = 4096;
  int64_t hc_mult = n;
  int64_t hc_mix = n * n + 2 * n;
  int64_t num_iters = 20;
  float hc_eps = 1e-6f, norm_eps = 1e-6f;
  bool need_backward = true;

  std::vector<int64_t> x_shape = {bs, seq_len, n, c};
  std::vector<int64_t> phi_shape = {hc_mix, n * c};
  std::vector<int64_t> alpha_shape = {3};
  std::vector<int64_t> bias_shape = {hc_mix};

  std::vector<int64_t> hin_shape = {bs, seq_len, c};
  std::vector<int64_t> h_post_shape = {bs, seq_len, n};
  std::vector<int64_t> h_res_shape = {bs, seq_len, n * n};
  std::vector<int64_t> h_pre_shape = {bs, seq_len, n};
  std::vector<int64_t> hc_before_norm_shape = {bs, seq_len, hc_mix};
  std::vector<int64_t> inv_rms_shape = {bs, seq_len, 1};
  std::vector<int64_t> sum_out_shape = {num_iters * 2, bs, seq_len, n};
  std::vector<int64_t> norm_out_shape = {num_iters * 2, bs, seq_len, n, n};

  int ret = 0;
  int exit_code = -1;
  uint64_t workspace_size = 0;
  void* workspace_addr = nullptr;
  aclOpExecutor* executor = nullptr;
  aclnnStatus aclnn_ret = ACL_SUCCESS;

  // 初始化运行资源，任一步失败都跳转到cleanup统一释放。
  ret = InitAcl(device_id, context, stream);
  if (ret != 0) {
      LOG_PRINT("InitAcl failed, error: %d\n", ret);
      goto cleanup;
  }

  // x使用BF16，phi、alpha、bias使用FP32；随后分配八个输出Tensor。
  ret = CreateInputTensors(x_shape, phi_shape, alpha_shape, bias_shape, tensors);
  if (ret != 0) {
      goto cleanup;
  }

  ret = CreateOutputTensors(hin_shape, h_post_shape, h_res_shape, h_pre_shape, hc_before_norm_shape, inv_rms_shape, sum_out_shape, norm_out_shape, tensors);
  if (ret != 0) {
      goto cleanup;
  }

  // 第一段接口：校验入参，获取workspace大小和执行器。
  aclnn_ret = aclnnMhcPreSinkhornGetWorkspaceSize(tensors.x, tensors.phi, tensors.alpha, tensors.bias, hc_mult, num_iters, hc_eps, norm_eps, need_backward, tensors.hin, tensors.h_post, tensors.h_res, tensors.h_pre, tensors.hc_before_norm, tensors.inv_rms, tensors.sum_out, tensors.norm_out, &workspace_size, &executor);
  if (aclnn_ret != ACL_SUCCESS) {
      LOG_PRINT("aclnnMhcPreSinkhornGetWorkspaceSize failed, error: %d\n", aclnn_ret);
      goto cleanup;
  }

  // 根据第一段接口返回的大小申请Device workspace。
  if (workspace_size > 0) {
      ret = aclrtMalloc(&workspace_addr, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST);
      if (ret != ACL_SUCCESS) {
          LOG_PRINT("aclrtMalloc workspace failed, error: %d\n", ret);
          goto cleanup;
      }
  }

  // 第二段接口：执行计算并同步Stream，等待计算完成。
  aclnn_ret = aclnnMhcPreSinkhorn(workspace_addr, workspace_size, executor, stream);
  if (aclnn_ret != ACL_SUCCESS) {
      LOG_PRINT("aclnnMhcPreSinkhorn failed, error: %d\n", aclnn_ret);
      goto cleanup;
  }

  ret = aclrtSynchronizeStream(stream);
  if (ret != ACL_SUCCESS) {
      LOG_PRINT("aclrtSynchronizeStream failed, error: %d\n", ret);
      goto cleanup;
  }

  exit_code = 0;
  LOG_PRINT("MhcPreSinkhorn compute success!\n");

  cleanup:
  // 释放Tensor描述、Device内存、workspace及ACL运行资源。
  DestroyTensors(tensors);
  FreeDeviceMemory(tensors);
  if (workspace_addr != nullptr) {
      aclrtFree(workspace_addr);
  }
  if (stream != nullptr) {
      aclrtDestroyStream(stream);
  }
  if (context != nullptr) {
      aclrtDestroyContext(context);
  }
  aclrtResetDevice(device_id);
  aclFinalize();
  if (exit_code == 0) {
      LOG_PRINT("All resources released successfully!\n");
      return 0;
  }
  return -1;
}
```
