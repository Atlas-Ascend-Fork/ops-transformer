# mhc_pre_sinkhorn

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

- **接口功能**：

  基于一系列计算得到MHC架构中hidden层的$\mathbf{{H}'_{\text{res}}}$和$\mathbf{{H}_{\text{post}}}$投影矩阵以及Attention或MLP层的输入矩阵$\mathbf{{h}_{\text{in}}}$。对$\mathbf{{H}'_{\text{res}}}$矩阵执行Sinkhorn迭代归一化变换，最终得到近似双随机矩阵$\mathbf{{H}_{\text{res}}}$；自动保存中间计算结果，用于反向梯度计算。其中，该接口在Cube中默认使用HF32计算模式。

  <!-- npu="A3,910b" id14 -->
  <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：HF32模式由全局开关`torch_npu.npu.aclnn.allow_hf32`控制（缺省true），python封装不单独暴露该参数，每次调用自动读取并随调用下发，传入false语义时切换为FP32计算模式。
  <!-- end id14 -->

- **计算公式**：

  下式中，$\varphi^{pre}_{l}$、$\varphi^{post}_{l}$和$\varphi^{res}_{l}$为$\varphi$沿第0维（输出行）依次按$n$、$n$、$n^2$行拆分得到的子矩阵，shape分别为$(n,nc)$、$(n,nc)$和$(n^2,nc)$。各投影将末维长度为$nc$的$\hat{z}$与对应子矩阵的转置相乘；残差分支的$n^2$个结果按行重排为$(n,n)$后执行Sinkhorn归一化。

  $$
  \begin{aligned}
  D &= n \cdot c,\quad z = \mathrm{flatten}(x,\ \text{最后两维})\\
  \mathbf{invRms} &= \left(\frac{1}{D}\sum_{j=0}^{D-1} z_j^2 + \epsilon_{norm}\right)^{-\frac{1}{2}}\\
  \hat{z} &= z \cdot \mathbf{invRms}\\
  \mathbf{hcBeforeNorm} &= z\varphi^{\mathsf{T}},\quad \mathbf{normalized} = \mathbf{hcBeforeNorm}\cdot\mathbf{invRms} = \hat{z}\varphi^{\mathsf{T}}\\
  p^{pre}_l &= \alpha^{pre}_{l} \cdot(\hat{z}(\varphi^{pre}_{l})^{\mathsf{T}}) + b^{pre}_{l}\\
  H^{post}_l &= \alpha^{post}_{l} \cdot(\hat{z}(\varphi^{post}_{l})^{\mathsf{T}}) + b^{post}_{l}\\
  H^{res}_l &= \alpha^{res}_{l} \cdot(\hat{z}(\varphi^{res}_{l})^{\mathsf{T}}) + b^{res}_{l}\\
  H^{pre}_l &= \sigma (p^{pre}_{l}) + \epsilon_{hc}\\
  H^{post}_l &= 2\sigma (H^{post}_{l})\\
  h_{in} &=\vec{x_{l}}H^{pre}_l
  \end{aligned}
  $$

  将$\mathbf{H^{res}_l}$作为输入，Sinkhorn变换共执行$\mathrm{num\_iters}$次迭代，迭代过程中生成中间归一化结果${normOut}[k]$和求和结果${sumOut}[k]$，最终输出最后一次迭代的${normOut}$作为变换结果。

  第一次迭代（初始化）：

  $$
  \begin{aligned}
      {normOut}[0] &= \text{softmax}({H^{res}_l},  \dim=-1) + \epsilon_{hc}, \\
      {sumOut}[1] &= \sum_{\dim=-2,\text{keepdim}=\text{True}} {normOut}[0] + \epsilon_{hc}, \\
      {normOut}[1] &= \frac{{normOut}[0]}{{sumOut}[1]}, \\
  \end{aligned}
  $$

  第$i$次迭代（$i = 1, 2, \dots, {num\_iters}-1$）：

  $$
  \begin{aligned}
      {sumOut}[2i] &= \sum_{\dim=-1,\text{keepdim}=\text{True}} {normOut}[2i-1] + \epsilon_{hc}, \\
      {normOut}[2i] &= \frac{{normOut}[2i-1]}{{sumOut}[2i]}, \\
      {sumOut}[2i+1] &= \sum_{\dim=-2,\text{keepdim}=\text{True}} {normOut}[2i] + \epsilon_{hc}, \\
      {normOut}[2i+1] &= \frac{{normOut}[2i]}{{sumOut}[2i+1]}, \\
  \end{aligned}
  $$

  最终输出：

  $$
  {normOut}[2 \times {num\_iters} - 1]
  $$

  $$
  {sumOut}[2 \times {num\_iters} - 1]
  $$

## 函数原型

```python
def mhc_pre_sinkhorn(
    x, phi, alpha, bias, hc_mult, num_iters,
    hc_eps=1e-6, norm_eps=1e-6, *, pre_mix=None
):
    ...
```

通过`from cann_ops_transformer.ops import mhc_pre_sinkhorn`导入此公开Python封装，反向计算所需的中间结果由封装内部保存。

- 未传入`pre_mix`，或`x`、`phi`、`alpha`、`bias`和`pre_mix`均无需梯度时，返回`(hin, hPost, hRes)`。
- 传入`pre_mix`且上述任一输入的`requires_grad=True`时，返回`(hin, hPost, hRes, hPre)`。

## 参数说明

<table style="undefined;table-layout: fixed; width:1200px"><colgroup>
<col style="width: 120px">
<col style="width: 120px">
<col style="width: 100px">
<col style="width: 300px">
<col style="width: 120px">
<col style="width: 200px">
</colgroup>
<thead>
<tr>
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>x</td>
        <td>Tensor</td>
        <td>必选</td>
        <td><ul><li>MHC层的输入数据。对应公式中x。</li><li>shape支持(B, S, N, C)、(T, N, C)。</li></ul></td>
        <td>float16、bfloat16</td>
        <td>3-4</td>
    </tr>
    <tr>
        <td>phi</td>
        <td>Tensor</td>
        <td>必选</td>
        <td><ul><li>MHC的参数矩阵。对应公式中<span style="font-family: 'Cambria Math', 'Times New Roman', serif;">φ</span><sup>pre</sup>、<span style="font-family: 'Cambria Math', 'Times New Roman', serif;">φ</span><sup>post</sup>、<span style="font-family: 'Cambria Math', 'Times New Roman', serif;">φ</span><sup>res</sup>。使用时沿第0维（输出行）进行拆分，分别是(N, N*C), (N, N*C), (N*N, N*C)。</li><li>shape支持(N*N+2*N, N*C)。</li></ul></td>
        <td>FLOAT32</td>
        <td>2</td>
    </tr>
    <tr>
        <td>alpha</td>
        <td>Tensor</td>
        <td>必选</td>
        <td><ul><li>MHC的缩放参数，包含3个元素分别对应H<sup>pre</sup>、H<sup>post</sup>、H<sup>res</sup>的缩放系数。对应公式中α<sup>pre</sup>、α<sup>post</sup>、α<sup>res</sup></li><li>shape支持(3)。</li></ul></td>
        <td>FLOAT32</td>
        <td>1</td>
    </tr>
    <tr>
        <td>bias</td>
        <td>Tensor</td>
        <td>必选</td>
        <td><ul><li>MHC的bias参数，包含2N+N²个元素。对应公式中β<sup>pre</sup>、β<sup>post</sup>、β<sup>res</sup>，分别对应N, N, N*N</li><li>shape支持(2N+N²)。</li></ul></td>
        <td>FLOAT32</td>
        <td>1</td>
    </tr>
    <tr>
        <td>hc_mult</td>
        <td>int</td>
        <td>必选</td>
        <td>残差流数量、HC维度大小。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>num_iters</td>
        <td>int</td>
        <td>必选</td>
        <td>Sinkhorn算法迭代次数。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>hc_eps</td>
        <td>float</td>
        <td>可选</td>
        <td>H<sup>pre</sup>的sigmoid结果上累加的偏移量，同时用于Sinkhorn的softmax结果及行、列归一化分母的稳定项。对应公式中ε<sub>hc</sub>。默认值：1e-6。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>norm_eps</td>
        <td>float</td>
        <td>可选</td>
        <td>RmsNorm的防除零参数。对应公式中ε<sub>norm</sub>。默认值：1e-6。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>pre_mix</td>
        <td>Tensor</td>
        <td>可选</td>
        <td><ul><li>premix加权系数（通常填上一个折叠点输出的hPre）。传入时hin的y折叠加权使用pre_mix而非内部计算的hPre；不传时行为与原接口完全一致；</li><li>Shape须与 `x.shape[:-1]` 匹配，默认值为None。</li></ul></td>
        <td>FLOAT32</td>
        <td>2-3</td>
    </tr>
</tbody>
</table>

## 输出说明

<table style="undefined;table-layout: fixed; width:1200px"><colgroup>
<col style="width: 120px">
<col style="width: 120px">
<col style="width: 100px">
<col style="width: 300px">
<col style="width: 120px">
<col style="width: 200px">
</colgroup>
<thead>
<tr>
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度(shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>hin</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>输出的h_in，作为Attention/MLP层的输入。对应公式中h<sub>in</sub>，数据类型与输入x保持一致。</td>
        <td>float16、bfloat16</td>
        <td>
            <ul>
                <li>(B, S, C)</li>
                <li>(T, C)</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>hPost</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>输出的MHC的h_post变换矩阵。对应公式中H<sup>post</sup>。</td>
        <td>FLOAT32</td>
        <td>
            <ul>
                <li>(B, S, N)</li>
                <li>(T, N)</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>hRes</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>输出的MHC的h_res变换矩阵（Sinkhorn归一化后的双随机矩阵）。对应公式中H<sup>res</sup>。</td>
        <td>FLOAT32</td>
        <td>
            <ul>
                <li>(B, S, N*N)</li>
                <li>(T, N*N)</li>
            </ul>
        </td>
    </tr>
    <tr>
        <td>hPre</td>
        <td>Tensor</td>
        <td>条件输出</td>
        <td>经过sigmoid并加上hc_eps的H<sup>pre</sup>。仅在传入pre_mix且任一输入需要梯度时，作为第四个返回值输出。</td>
        <td>FLOAT32</td>
        <td>(B, S, N)<br>(T, N)</td>
    </tr>
</tbody>
</table>

> 说明：
>
> 4维输入为BSND格式，3维输入为TND格式。其中B表示Batch大小，S表示单Batch序列长度，T表示所有Batch序列长度的累加和，N表示残差流数量，C表示尾轴隐藏维度大小。

## 约束说明

- 该接口支持训练、推理场景下使用。
- 该接口支持单算子模式和图模式调用。
- 参数约束：`phi`、`alpha`、`bias`须满足参数表中的shape。`x`的B、S或T为0时，主输出为空并跳过算子计算；`pre_mix`如已传入，仍须与`x.shape[:-1]`匹配。
- 数据类型约束：
  - 输出`hin`的数据类型与`x`保持一致。
- 规格约束：
  - num_iters：表示迭代次数，目前仅支持20。
  - N：目前仅支持4。
  - 输入x支持4维BSND格式和3维TND格式，shape分别为(B, S, N, C)和(T, N, C)。
  - TND格式下，T表示所有Batch序列长度的累加和；对应输出shape按参数说明中的T轴展开。
  - 尾轴C需为128的倍数且取值范围为[1, 100000]。
  <!-- npu="950" id9 -->
  - <term>Ascend 950PR&950DT系列产品</term>：
    - 输入phi的数据范围限定在$\pm \frac{1}{\sqrt{NC}}$范围内；hc_eps和norm_eps取值均为1e-6时，在此范围内具有较好的数值稳定性。
  <!-- end id9 -->

## 确定性/Batch一致性

- 确定性计算：
  - 默认支持确定性计算。

- Batch一致性：
  <!-- npu="A3,910b" id10 -->
  - <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：
    - 默认不支持Batch一致性。
  <!-- end id10 -->
  <!-- npu="950" id11 -->
  - <term>Ascend 950PR&950DT系列产品</term>：
    - 默认不支持Batch一致性，可通过PyTorch开关（[《TorchNPU自定义API》](https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/customapi/docs/zh/custom_APIs/overview.md)中torch_npu.npu.set_deterministic_level）支持。开启Batch一致性后性能可能会有一定程度的劣化。
  <!-- end id11 -->

## 调用说明

- 单算子模式调用：

  ```python
  # 单算子模式：构造输入并调用公开mHC封装，计算三个主输出。
  import torch
  import torch_npu
  from cann_ops_transformer.ops import mhc_pre_sinkhorn

  # 输入维度：Batch大小B、序列长度S、残差流数量N和隐藏维度C。
  B = 1
  S = 1024
  N = 4
  C = 4096

  # x使用BF16；phi、alpha和bias使用FP32，投影通道数为N*N + 2*N。
  x = torch.randn(B, S, N, C, dtype=torch.bfloat16).npu()
  phi = torch.randn(N * N + 2 * N, N * C, dtype=torch.float32).npu()
  alpha = torch.randn(3, dtype=torch.float32).npu()
  bias = torch.randn(N * N + 2 * N, dtype=torch.float32).npu()

  # 残差流数量取4，Sinkhorn迭代20次，两类epsilon均取1e-6。
  hc_mult = 4
  num_iters = 20
  hc_eps = 1e-6
  norm_eps = 1e-6

  # 未传pre_mix时返回Attention/MLP输入、post权重和残差变换矩阵。
  hin, hPost, hRes = mhc_pre_sinkhorn(
    x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps
  )
  ```

- 图模式调用：

  ```python
  # 图模式：编译mHC正向计算，并在NPU上执行。
  import torch
  import torch_npu
  import torchair
  from cann_ops_transformer.ops import mhc_pre_sinkhorn

  torch_npu.npu.set_device(0)

  # 输入维度：Batch大小B、序列长度S、残差流数量N和隐藏维度C。
  B = 1
  S = 128
  N = 4
  C = 4096

  class MhcPreSinkhornModel(torch.nn.Module):
      def forward(self, x, phi, alpha, bias):
          hin, hPost, hRes = mhc_pre_sinkhorn(
              x, phi, alpha, bias,
              hc_mult=4,
              num_iters=20,
              hc_eps=1e-6,
              norm_eps=1e-6
          )
          return hin, hPost, hRes

  # 使用NPU后端编译模型，公开接口的关键字参数采用下划线命名。
  model = MhcPreSinkhornModel().npu()
  npu_backend = torchair.get_npu_backend()
  model = torch.compile(model, backend=npu_backend, dynamic=False)

  # x使用BF16；phi、alpha和bias使用FP32，投影通道数为N*N + 2*N。
  x = torch.randn(B, S, N, C, dtype=torch.bfloat16, device="npu")
  phi = torch.randn(N * N + 2 * N, N * C, dtype=torch.float32, device="npu")
  alpha = torch.randn(3, dtype=torch.float32, device="npu")
  bias = torch.randn(N * N + 2 * N, dtype=torch.float32, device="npu")

  hin, hPost, hRes = model(x, phi, alpha, bias)
  ```
