# MhcPreSinkhorn

## 产品支持情况

| 产品                                                     | 是否支持 |
| :------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term>                   |    √    |
| <term>Atlas A3系列产品</term> |    √    |
| <term>Atlas A2系列产品</term> |    √    |
| <term>Atlas 200I/500 A2推理产品</term>                  |    ×    |
| <term>Atlas推理系列产品</term>                          |    ×    |
| <term>Atlas训练系列产品</term>                          |    ×    |

## 功能说明

- **算子功能**：基于一系列计算得到MHC架构中hidden层的$\mathbf{H}'_{\text{res}}$和$\mathbf{H}_{\text{post}}$投影矩阵以及Attention或MLP层的输入矩阵$\mathbf{h}_{\text{in}}$。对$\mathbf{H}'_{\text{res}}$矩阵执行Sinkhorn迭代归一化变换，最终得到双随机矩阵$\mathbf{H}_{\text{res}}$；支持输出中间计算结果，用于反向梯度计算。包括sigmoid计算之后的$\mathbf{H^{pre}_l}$矩阵、输入x经RmsNorm归一化后的向量$\hat{z}$及其与$\mathbf{\varphi}$矩阵乘的结果、迭代过程中的中间归一化结果$\mathbf{normOut}$和求和结果$\mathbf{sumOut}$。可选输入`premix`用于替换$\mathbf{H^{pre}_l}$作为$\mathbf{h}_{\text{in}}$的加权系数（通常填上一层输出的h_pre）；传入`premix`时，即使`need_backward`为false也会输出有效的`h_pre`。算子在Cube中默认使用HF32计算模式；仅在<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>上可通过可选属性`enable_hf32`控制（传入false切换为FP32），在<term>Ascend 950PR&950DT系列产品</term>上该属性无效。

- **计算公式**：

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

  传入可选输入`premix`时，$\mathbf{h}_{\text{in}}$的加权系数替换为`premix`（其余公式不变）：

  $$
  h_{in} =\vec{x_{l}}{premix}_{l}
  $$

  - 将$\mathbf{H^{res}_l}$作为输入，Sinkhorn变换共执行$\mathbf{num\_iters}$次迭代，迭代过程中生成中间归一化结果$\mathbf{normOut}[k]$和求和结果$\mathbf{sumOut}[k]$，最终输出最后一次迭代的$\mathbf{normOut}$作为变换结果。

    第一次迭代（初始化）：

    $$
    \begin{aligned}
        \mathbf{normOut}[0] &= \text{softmax}(\mathbf{H^{res}_l},  \dim=-1) + \epsilon_{hc}, \\
        \mathbf{sumOut}[1] &= \sum_{\dim=-2,\text{keepdim}=\text{True}} \mathbf{normOut}[0] + \epsilon_{hc}, \\
        \mathbf{normOut}[1] &= \frac{\mathbf{normOut}[0]}{\mathbf{sum\_out}[1]}, \\
    \end{aligned}
    $$

    第$i$次迭代（$i = 1, 2, \dots, \mathbf({num\_iters}-1)$）：

    $$
    \begin{aligned}
        \mathbf{sumOut}[2i] &= \sum_{\dim=-1,\text{keepdim}=\text{True}} \mathbf{normOut}[2i-1] + \epsilon_{hc}, \\
        \mathbf{normOut}[2i] &= \frac{\mathbf{normOut}[2i-1]}{\mathbf{sum\_out}[2i]}, \\
        \mathbf{sumOut}[2i+1] &= \sum_{\dim=-2,\text{keepdim}=\text{True}} \mathbf{normOut}[2i] + \epsilon_{hc}, \\
        \mathbf{normOut}[2i+1] &= \frac{\mathbf{normOut}[2i]}{\mathbf{sum\_out}[2i+1]}, \\
    \end{aligned}
    $$

  - 最终输出

  $$
  \mathbf{normOut}[2 \times \mathbf{num\_iters} - 1]
  $$

  $$
  \mathbf{sumOut}[2 \times \mathbf{num\_iters} - 1]
  $$

## 参数说明

  <table style="table-layout: auto; width: 100%">
    <thead>
      <tr>
        <th style="white-space: nowrap">参数名</th>
        <th style="white-space: nowrap">输入/输出/属性</th>
        <th style="white-space: nowrap">描述</th>
        <th style="white-space: nowrap">数据类型</th>
        <th style="white-space: nowrap">数据格式</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>x</td>
        <td>输入</td>
        <td>待计算数据，表示网络中mHC层的输入数据。</td>
        <td>BFLOAT16, FLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>phi</td>
        <td>输入</td>
        <td>mHC的参数矩阵。沿第0维依次拆分：phi[0:n]对应pre投影，phi[n:2n]对应post投影，phi[2n:n²+2n]对应res投影。</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>alpha</td>
        <td>输入</td>
        <td>mHC的缩放参数。alpha[0]、alpha[1]、alpha[2]分别对应pre、post、res投影。</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>bias</td>
        <td>输入</td>
        <td>mHC的bias参数。bias[0:n]、bias[n:2n]、bias[2n:n²+2n]分别对应pre、post、res投影。</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>premix</td>
        <td>可选输入</td>
        <td>premix加权系数（通常填上一层输出的h_pre）。传入时h_in的折叠加权使用premix而非内部计算的h_pre；不传时行为与无premix接口一致。shape须与x.shape[:-1]匹配。</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>hc_mult</td>
        <td>可选属性</td>
        <td>残差流数量，HC维度大小，当前仅支持4，默认值为4。</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>num_iters</td>
        <td>可选属性</td>
        <td>表示sinkhorn算法迭代次数，当前仅支持20，默认值为20。</td>
        <td>INT64</td>
        <td>-</td>
      </tr>
      <tr>
        <td>hc_eps</td>
        <td>可选属性</td>
        <td>H<sup>pre</sup>的sigmoid结果上累加的偏移量，同时用于Sinkhorn的softmax结果及行、列归一化分母的稳定项，对应公式中的$\epsilon_{hc}$。默认值为1e-6。</td>
        <td>FLOAT32</td>
        <td>-</td>
      </tr>
      <tr>
        <td>norm_eps</td>
        <td>可选属性</td>
        <td>RmsNorm的防除零参数，对应公式中的$\epsilon_{norm}$。默认值为1e-6。</td>
        <td>FLOAT32</td>
        <td>-</td>
      </tr>
      <tr>
        <td>need_backward</td>
        <td>可选属性</td>
        <td>是否需要输出反向计算所需的中间结果，默认值为true。</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
      <tr>
        <td>enable_hf32</td>
        <td>可选属性</td>
        <td>Cube计算精度模式。true表示HF32模式（默认），false表示FP32模式。</td>
        <td>BOOL</td>
        <td>-</td>
      </tr>
      <tr>
        <td>hin</td>
        <td>输出</td>
        <td>输出的h_in作为Attention/MLP层的输入，数据类型与输入x保持一致。</td>
        <td>BFLOAT16, FLOAT16</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>h_post</td>
        <td>输出</td>
        <td>输出的mHC的h_post变换矩阵。</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>h_res</td>
        <td>输出</td>
        <td>输出的mHC的h_res变换矩阵。</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>h_pre</td>
        <td>输出</td>
        <td>做完sigmoid计算之后的h_pre矩阵。need_backward为true或传入premix时输出有效值；need_backward为false且未传入premix时输出为空，内容无效。</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>hc_before_norm</td>
        <td>输出</td>
        <td>x与phi矩阵乘的结果。need_backward为true时输出有效值，为false时输出为空，内容无效。</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>inv_rms</td>
        <td>输出</td>
        <td>RmsNorm计算得到的1/r。need_backward为true时输出有效值，为false时输出为空，内容无效。</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>sum_out</td>
        <td>输出</td>
        <td>每一次迭代的colSum/rowSum结果。need_backward为true时输出有效值，为false时输出为空，内容无效。</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
      <tr>
        <td>norm_out</td>
        <td>输出</td>
        <td>每一次colSum/rowSum迭代后的comb结果。need_backward为true时输出有效值，为false时输出为空，内容无效。</td>
        <td>FLOAT32</td>
        <td>ND</td>
      </tr>
    </tbody>
  </table>

## 约束说明

- hc_mult（n）目前支持4。
- num_iters目前仅支持20。

- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
  - 输入x仅支持4维BSND格式，shape为(bs, seq_len, n, c)。
  - 输入x的最后一维c需满足128对齐，且取值范围为[1, 100000]。
- <term>Ascend 950PR&950DT系列产品</term>：
  - 输入x支持4维BSND格式和3维TND格式，shape分别为(bs, seq_len, n, c)和(t, n, c)。
  - TND格式下，t表示所有Batch序列长度的累加和。
  - 输入x的最后一维c需满足128对齐，且取值范围为[1, 100000]。
  - 输入phi的数据范围限定在$\pm \frac{1}{\sqrt{nc}}$范围内；hc_eps和norm_eps取值均为1e-6时，在此范围内具有较好的数值稳定性。
  - enable_hf32属性无效，Cube计算精度模式默认使用HF32。

## 调用说明

| 调用方式      | 样例代码                 | 说明                                                         |
|--------------|-------------------------|--------------------------------------------------------------|
| aclnn API | [test_aclnn_mhc_pre_sinkhorn](examples/test_aclnn_mhc_pre_sinkhorn.cpp) | 通过[aclnnMhcPreSinkhorn](docs/aclnnMhcPreSinkhorn.md)接口方式调用MhcPreSinkhorn算子。 |
| aclnn API | [test_aclnn_mhc_pre_sinkhorn_v2](examples/test_aclnn_mhc_pre_sinkhorn_v2.cpp)| 通过[aclnnMhcPreSinkhornV2](docs/aclnnMhcPreSinkhornV2.md)接口方式调用MhcPreSinkhorn算子。 |
| GE图模式 | [test_geir_mhc_pre_sinkhorn](examples/test_geir_mhc_pre_sinkhorn.cpp) | 通过[算子IR](op_graph/mhc_pre_sinkhorn_proto.h)构图方式调用MhcPreSinkhorn算子。 |
| PyTorch API | - | 通过[cann_ops_transformer.mhc_pre_sinkhorn](../../mhc/mhc_pre_sinkhorn/docs/torchapi_mhc_pre_sinkhorn.md)接口方式调用MhcPreSinkhorn算子。 |
