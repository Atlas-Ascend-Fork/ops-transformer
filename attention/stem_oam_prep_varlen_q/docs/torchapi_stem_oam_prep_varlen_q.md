# stem_oam_prep_varlen_q

## 产品支持情况

<!-- npu="960" id7 -->
- <term>Ascend 960DT系列产品</term>：支持
<!-- end id7 -->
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

- **接口功能**：

  完成Stem OAM block-sparse attention中Q侧预处理计算，将按token维拼接存储的变长Q tensor（shape为[total_tokens, H_q, D]）转换为按stem block分组的flattened qFlat输出，供后续OAM score计算。

- **计算公式**：

  符号说明：B = stem_block_size，表示每个stem block的token数（当前仅支持128）；S = stem_stride，表示每行内的stride group数（当前仅支持16）；R = 128 / 16 = 8，表示每个stem block内的行数；num_Qb[b] = ⌈qSeqLens[b] / B⌉，表示第b个batch的stem block数；r ∈ [0, R-1]为block内行下标，g ∈ [0, S-1]为block内stride group下标。

  阶段1 Scale Fusion：

  $$
  scale[b,h,pos] = qScale[cuSeqLensQ[b]+pos,\ h]
  $$

  其中scale为各token位置的缩放因子（对应接口参数q_scale），pos为Batch内token下标。

  阶段2 Varlen定位：

  $$
  Q\_seg[b] = q[cuSeqLensQ[b]:cuSeqLensQ[b]+qSeqLens[b],\ :,\ :]
  $$

  $$
  q\_padded[b] = num\_Qb[b] \times B
  $$

  $$
  Q\_dense[b] = zeros(q\_padded[b],\ H\_q,\ D,\ \text{FP32});\quad Q\_dense[b][:qSeqLens[b]] = Cast(Q\_seg[b],\ \text{FP32})
  $$

  超出qSeqLens[b]的位置补零。

  阶段3 Weighted Group Sum（自然顺序，NO flip）：

  $$
  Q\_blocks[b,h] = reshape(Q\_dense[b][:num\_Qb[b] \times B,\ h,\ :],\ [num\_Qb[b],\ R,\ S,\ D])
  $$

  $$
  Q\_weighted[b,h,qb,r,g,:] = Q\_blocks[b,h,qb,r,g,:] \times scale[b,\ h,\ qb \times B + r \times S + g]
  $$

  $$
  Q\_group\_sum[b,h,qb,g,:] = \sum_{r=0}^{R-1} Q\_weighted[b,h,qb,r,g,:]
  $$

  阶段4 Flatten：

  $$
  qFlat[b,h,qb,:] = reshape(Q\_group\_sum[b,h,qb,:,:],\ [kflat\_dim = S \times D])
  $$

  展开式：$qFlat[b,h,qb,\ g \times D : (g+1) \times D] = Q\_group\_sum[b,h,qb,g,:]$，其中g ∈ [0, S-1]（自然顺序）。

  阶段5 Cast输出：

  $$
  qFlat\_out = qFlat.to(\text{BF16})
  $$

- **关键特性**：Q侧stride维度为自然顺序（不翻转），与K侧的翻转处理不同。

## 函数原型

```python
cann_ops_transformer.stem_oam_prep_varlen_q(q, q_seq_lens, cu_seq_lens_q, *, q_scale=None, stem_block_size=128, stem_stride=16) -> Tensor
```

## 参数说明

<table style="undefined;table-layout: fixed; width:1200px"><colgroup>
<col style="width: 150px">
<col style="width: 120px">
<col style="width: 100px">
<col style="width: 350px">
<col style="width: 180px">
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
        <td>q</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>表示变长Q Tensor，所有batch的token拼接存储。对应公式中q。最后一维必须等于128。</td>
        <td>float8_e4m3fn</td>
        <td>(total_tokens, H_q, D)，D=128</td>
    </tr>
    <tr>
        <td>q_seq_lens</td>
        <td>List[int]</td>
        <td>必选</td>
        <td>表示每个batch的Q序列长度。对应公式中qSeqLens。长度等于batch，batch取值范围为[0, 1024]，每个值≥0；长度为0时直接返回。</td>
        <td>int64</td>
        <td>(batch,)</td>
    </tr>
    <tr>
        <td>cu_seq_lens_q</td>
        <td>List[int]</td>
        <td>必选</td>
        <td>表示Q的累积序列长度偏移量，用于varlen索引。对应公式中cuSeqLensQ。长度等于batch+1，cu_seq_lens_q[0]必须为0，cu_seq_lens_q[batch]必须等于total_tokens，且满足前缀和关系cu_seq_lens_q[b+1]-cu_seq_lens_q[b]=q_seq_lens[b]（零长序列允许相等）。</td>
        <td>int64</td>
        <td>(batch+1,)</td>
    </tr>
    <tr>
        <td>q_scale</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>表示Q的per-token scale factor。对应公式中qScale。q为float8_e4m3fn时必填，数据类型必须为float32。函数原型中的默认值None仅为签名形式，由于q仅支持float8_e4m3fn，调用时必须显式传入。</td>
        <td>float32</td>
        <td>(total_tokens, H_q)</td>
    </tr>
    <tr>
        <td>stem_block_size</td>
        <td>int</td>
        <td>可选</td>
        <td>表示stem block大小，对应公式中B。控制每个stem block的token数量，决定Q侧预处理的分组粒度。默认值128。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>stem_stride</td>
        <td>int</td>
        <td>可选</td>
        <td>表示stem stride大小，对应公式中S。控制stem block内stride group的token数量，决定qFlat的维度粒度。默认值16。</td>
        <td>-</td>
        <td>-</td>
    </tr>
    </tbody>
</table>

## 返回值说明

<table style="undefined;table-layout: fixed; width:1200px"><colgroup>
<col style="width: 150px">
<col style="width: 120px">
<col style="width: 100px">
<col style="width: 350px">
<col style="width: 180px">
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
        <td>q_flat</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>表示flattened Q输出，供OAM score计算使用。对应公式中qFlat_out。其中max_Qb=ceil(max(q_seq_lens)/stem_block_size)，kflat_dim=stem_stride×D=2048。</td>
        <td>bfloat16</td>
        <td>(batch, H_q, max_Qb, kflat_dim)</td>
    </tr>
</tbody>
</table>

## 约束说明

- 该接口支持推理场景下使用。
- 该接口支持单算子模式和TorchAir图模式调用。
- q的最后一维D必须等于128。
- stem_block_size仅支持128，stem_stride仅支持16。派生值：R = stem_block_size / stem_stride = 8，kflat_dim = stem_stride × D = 2048。
- q仅支持float8_e4m3fn数据类型，q_scale必填且数据类型为float32，q_flat输出固定为bfloat16。
- q_seq_lens长度（batch）取值范围为[0, 1024]，长度为0时直接返回。
- 当q_seq_lens中某batch值为0时，该batch对应的q_flat输出填充为零。
- Q侧stride维度为自然顺序（g ∈ [0, S-1]），不翻转（与K侧处理不同）。
- 支持空Tensor输入：当q为空或q_seq_lens长度为0时，直接返回。

## 确定性计算

默认支持确定性计算。

## 调用示例

已交付的可运行脚本见[test_torch_stem_oam_prep_varlen_q.py](../examples/test_torch_stem_oam_prep_varlen_q.py)。安装`cann_ops_transformer`后，在算子目录下直接运行：

```bash
python examples/test_torch_stem_oam_prep_varlen_q.py
```

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  from cann_ops_transformer.ops import stem_oam_prep_varlen_q

  # total_tokens为所有batch的token总数，H_q为Q头数，D固定为128，batch为变长序列个数
  total_tokens = 256
  H_q = 32
  D = 128
  batch = 2

  # 构造输入：q为float8_e4m3fn的Q数据，q_scale为其per-token缩放因子（float32）
  q = torch.randn(total_tokens, H_q, D, dtype=torch.float32).to(torch.float8_e4m3fn).npu()
  q_scale = torch.randn(total_tokens, H_q, dtype=torch.float32).npu()

  # 变长序列描述：q_seq_lens为每个batch的Q序列长度（每个值≥0，元素个数即batch、上限1024），cu_seq_lens_q为对应前缀和（首元素为0）
  q_seq_lens = [128, 128]
  cu_seq_lens_q = [0, 128, 256]

  # 输出q_flat为bfloat16，形状为(batch, H_q, maxQb, stem_stride*D)，maxQb按最长序列对齐到stem_block_size的块数
  q_flat = stem_oam_prep_varlen_q(
      q, q_seq_lens, cu_seq_lens_q, q_scale=q_scale
  )
  ```

- 图模式调用：

  ```python
  import torch
  import torch_npu
  import torchair
  from cann_ops_transformer.ops import stem_oam_prep_varlen_q

  torch_npu.npu.set_device(0)

  total_tokens = 256
  H_q = 32
  D = 128
  batch = 2

  class StemOamPrepVarlenQModel(torch.nn.Module):
      def forward(self, q, q_scale):
          # q_seq_lens/cu_seq_lens_q以图常量形式传入，与单算子调用语义一致
          return stem_oam_prep_varlen_q(
              q, [128, 128], [0, 128, 256], q_scale=q_scale
          )

  model = StemOamPrepVarlenQModel().npu()
  npu_backend = torchair.get_npu_backend()
  model = torch.compile(model, backend=npu_backend, dynamic=False)

  # 构造输入：q为float8_e4m3fn的Q数据，q_scale为其per-token缩放因子（float32）
  q = torch.randn(total_tokens, H_q, D, dtype=torch.float32).to(torch.float8_e4m3fn).npu()
  q_scale = torch.randn(total_tokens, H_q, dtype=torch.float32).npu()

  # 输出与单算子调用一致：bfloat16，形状为(batch, H_q, maxQb, stem_stride*D)
  output = model(q, q_scale)
  ```
