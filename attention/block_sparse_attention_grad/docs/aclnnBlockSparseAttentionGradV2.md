# BlockSparseAttentionGrad

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3推理系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id4 -->
<!-- npu="910b" id5 -->
- <term>Atlas A2推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="310b" id6 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id6 -->
<!-- npu="310p" id7 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id7 -->
<!-- npu="910" id8 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id8 -->

## 功能说明

- **接口功能**：计算块稀疏注意力的反向梯度dq、dk和dv。通过blockSparseMaskOptional指定每个Q块参与计算的KV块，Q/KV方向独立分块。

  相比于 [aclnnBlockSparseAttentionGrad](aclnnBlockSparseAttentionGrad.md)，本接口新增qDequantScaleOptional、kDequantScaleOptional、vDequantScaleOptional、doDequantScaleOptional、pQuantScaleOptional、dsQuantScaleOptional六个Tensor参数和quantMode模式参数。原接口的参数列表保持不变，仅支持FP16/BF16；所有HiF8量化功能通过V2提供。

  <!-- npu="950" id9 -->
  quantMode=0 使用FP16/BF16，六个scale均传nullptr；quantMode=5 使用HiF8 per-tensor，六个scale均必传。模式必须与输入dtype一致。quantMode经V2 ACLNN、L0传入底层BlockSparseAttentionGrad的同名属性（默认值0）。Tiling校验模式与dtype一致，并据此选择HiF8或非量化内核；六个scale作为Tensor输入传入。原ACLNN内部固定传quantMode=0，原参数列表保持不变。HiF8仅支持 <term>Ascend 950PR&950DT系列产品</term>。
  <!-- end id9 -->

- **计算公式**：记 $Q$、$K$、$V$ 为query、key、value，$O$ 为前向输出attentionOut，$dO$ 为上游梯度dout，$\alpha$ 为scaleValue。在掩码保留的位置，使用前向输出的softmaxLse重构注意力概率 $P$。

  $$
  S = \alpha Q K^{T}, \quad P_{ij} = \exp(S_{ij} - \mathrm{softmaxLse}_i)
  $$

  被掩蔽的位置上 $P_{ij}=0$。对每个Q token，沿headDim求和得到 $\delta_i$，再计算softmax的输入梯度 $dS$。

  $$
  \delta_i = \sum_{h} dO_{ih} O_{ih}, \quad dP = dO V^{T}, \quad dS_{ij} = P_{ij}(dP_{ij} - \delta_i)
  $$

  $$
  dQ = \alpha dS K, \quad dK = \alpha dS^{T}Q, \quad dV = P^{T}dO
  $$

在GQA和MQA场景中，多个Q头共享同一个KV头，dK和dV在共享该KV头的Q头之间累加。

### HiF8量化计算

本节仅适用于V2的`quantMode=5`。原接口不能传入HiF8或量化参数。

以下用Q8、K8、V8、dO8表示HiF8编码对应的数值（尚未乘反量化因子），O表示BF16的attentionOut。qDequantScaleOptional、kDequantScaleOptional、vDequantScaleOptional、doDequantScaleOptional是输入反量化因子，满足：

```text
Q = Q8 * qDequantScaleOptional
K = K8 * kDequantScaleOptional
V = V8 * vDequantScaleOptional
dOut = dO8 * doDequantScaleOptional
```

在blockSparseMask保留的有效位置上，使用与本次输入及稀疏模式对应的softmaxLse重构P，并在FP32中计算softmax梯度：

```text
S = (Q8 @ K8^T) * (scaleValue * qDequantScaleOptional * kDequantScaleOptional)
P = exp(S - softmaxLse)
delta = rowsum((dO8 * doDequantScaleOptional) * O)
dP = (dO8 @ V8^T) * (doDequantScaleOptional * vDequantScaleOptional)
dS = (dP - delta) * P
```

其中`@`表示矩阵乘法，`*`表示逐元素乘法或标量乘法，rowsum沿HeadDim归约。P和dS在送入后续矩阵乘法前转换为HiF8；用于计算dS的P保留FP32数值：

```text
P8 = HiF8(P * pQuantScaleOptional)
dS8 = HiF8(dS * dsScaleUsed)
dV = (P8^T @ dO8) * (doDequantScaleOptional / pQuantScaleOptional)
dQ = (dS8 @ K8) * (scaleValue * kDequantScaleOptional / dsScaleUsed)
dK = (dS8^T @ Q8) * (scaleValue * qDequantScaleOptional / dsScaleUsed)
```

`pQuantScaleOptional`是量化倍率，而非反量化因子。`dsQuantScaleOptional > 0`时，`dsScaleUsed = dsQuantScaleOptional`；`dsQuantScaleOptional == 0`时，内核对每个有效稀疏任务的dS独立归约，当前动态缩放规则为：

```text
amax = max(abs(dS_task))
dsScaleUsed = 16384 / amax    # amax > 1e-12
dsScaleUsed = 1              # amax <= 1e-12
```

动态归约仅包含该任务的有效元素，不包含尾块补齐区域。同一任务的有效元素共用一个量化倍率，缩放粒度为稀疏任务。各任务的dQ/dK/dV贡献恢复尺度并累加，最终输出BF16。

### 数据排布

qInputLayout指定query、dout、attentionOut和dq的轴顺序，kvInputLayout指定key、value、dk和dv的轴顺序。B表示批量大小，N表示注意力头数，S表示序列长度，D表示每个头的维度，T表示沿token轴拼接各样本后的总token数。

<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持BNSD、BSND、TND。
<!-- end id10 -->
<!-- npu="A3,910b" id11 -->
- <term>Atlas A2训练系列产品</term>、<term>Atlas A3训练系列产品</term>：支持BNSD、TND。
<!-- end id11 -->

qInputLayout与kvInputLayout必须一致。softmaxLse的轴顺序见参数表。

## 函数原型

本接口采用[两段式调用](../../../docs/zh/context/two_phase_api.md)。包含头文件 `aclnnop/aclnn_block_sparse_attention_grad_v2.h`，先调用aclnnBlockSparseAttentionGradV2GetWorkspaceSize获取Device侧workspace大小和执行器，再调用aclnnBlockSparseAttentionGradV2执行计算。

```c++
aclnnStatus aclnnBlockSparseAttentionGradV2GetWorkspaceSize(
    const aclTensor* dout, const aclTensor* query, const aclTensor* key, const aclTensor* value,
    const aclTensor* attentionOut, const aclTensor* softmaxLse, const aclTensor* blockSparseMaskOptional,
    const aclTensor* attenMaskOptional, const aclIntArray* blockShapeOptional,
    const aclIntArray* actualSeqLengthsOptional, const aclIntArray* actualSeqLengthsKvOptional,
    const aclTensor* qDequantScaleOptional, const aclTensor* kDequantScaleOptional,
    const aclTensor* vDequantScaleOptional, const aclTensor* doDequantScaleOptional,
    const aclTensor* pQuantScaleOptional, const aclTensor* dsQuantScaleOptional,
    char* qInputLayout, char* kvInputLayout, int64_t numKeyValueHeads, int64_t maskType, double scaleValue,
    int64_t preTokens, int64_t nextTokens, int64_t quantMode, aclTensor* dq, aclTensor* dk, aclTensor* dv,
    uint64_t* workspaceSize, aclOpExecutor** executor);

aclnnStatus aclnnBlockSparseAttentionGradV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, const aclrtStream stream);
```

## aclnnBlockSparseAttentionGradV2GetWorkspaceSize

以下参数均属于V2。名称中的Optional不表示在所有模式下都能省略：quantMode=5 时六个scale均必传；quantMode=0 时六个scale均传nullptr。

- **参数说明**

  <table>
  <colgroup>
      <col style="width: 170px">
      <col style="width: 120px">
      <col style="width: 271px">
      <col style="width: 330px">
      <col style="width: 223px">
      <col style="width: 101px">
      <col style="width: 190px">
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
      </tr>
  </thead>
  <tbody>
      <tr>
        <td>dout（aclTensor*）</td>
        <td>输入</td>
        <td>前向输出attentionOut的上游梯度。</td>
        <td>shape与query一致。</td>
        <td>quantMode=0：FLOAT16、BFLOAT16；quantMode=5：HIFLOAT8</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>query（aclTensor*）</td>
        <td>输入</td>
        <td>注意力计算中的查询向量，即公式中的query。</td>
        <td>不支持空Tensor。<br>支持的shape为：<ul><li>TND: [totalQTokens, headNum, headDim]。</li><li>BNSD: [batch, headNum, maxQSeqLength, headDim]。</li><li>BSND: [batch, maxQSeqLength, headNum, headDim]。</li></ul></td>
        <td>quantMode=0：FLOAT16、BFLOAT16；quantMode=5：HIFLOAT8</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>key（aclTensor*）</td>
        <td>输入</td>
        <td>注意力计算中的键向量，即公式中的key。</td>
        <td>不支持空Tensor。<br>支持的shape为：<ul><li>TND: [totalKTokens, numKeyValueHeads, headDim]。</li><li>BNSD: [batch, numKeyValueHeads, maxKvSeqLength, headDim]。</li><li>BSND: [batch, maxKvSeqLength, numKeyValueHeads, headDim]。</li></ul></td>
        <td>quantMode=0：FLOAT16、BFLOAT16；quantMode=5：HIFLOAT8</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>value（aclTensor*）</td>
        <td>输入</td>
        <td>注意力计算中的值向量，即公式中的value。</td>
        <td>不支持空Tensor。<br>支持的shape为：<ul><li>TND: [totalVTokens, numKeyValueHeads, headDim]。</li><li>BNSD: [batch, numKeyValueHeads, maxKvSeqLength, headDim]。</li><li>BSND: [batch, maxKvSeqLength, numKeyValueHeads, headDim]。</li></ul></td>
        <td>quantMode=0：FLOAT16、BFLOAT16；quantMode=5：HIFLOAT8</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>attentionOut（aclTensor*）</td>
        <td>输入</td>
        <td>前向块稀疏注意力的输出。</td>
        <td>shape与query一致。HiF8路径传BFLOAT16，FP16/BF16路径与query的数据类型相同。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>softmaxLse（aclTensor*）</td>
        <td>输入</td>
        <td>前向计算得到的Softmax log-sum-exp，每个Q token、每个Q头对应一个值。</td>
        <td>TND传 [totalQTokens, headNum]，BNSD传 [batch, headNum, maxQSeqLength]。BSND中，FP16/BF16路径仍按 [batch, headNum, maxQSeqLength] 传入，HiF8路径按前向的 [batch, maxQSeqLength, headNum] 传入。上述shape均可在末尾增加一个大小为1的维度。</td>
        <td>FLOAT</td>
        <td>ND</td>
        <td>2/3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>blockSparseMaskOptional（aclTensor*）</td>
        <td>输入</td>
        <td>块稀疏掩码，指定每个Q块参与计算的KV块。</td>
        <td>两个接口共用同一规格，必传，shape为 [batch, headNum, qBlockNum, kvBlockNum]。headNum是Q头数，GQA时不是KV头数；TND的batch是样本数。块数按对应方向最大单样本长度向上取整，见约束说明。只使用0/1，1保留、0跳过；所有块参与时传全1。它是块级布尔掩码，不是稀疏块索引列表。</td>
        <td>BOOL、UINT8</td>
        <td>ND</td>
        <td>4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>attenMaskOptional（aclTensor*）</td>
        <td>输入</td>
        <td>每个逻辑块的有效前缀长度，与blockSparseMaskOptional一起确定参与计算的token。</td>
        <td>maskType为0时必须传入 <code>nullptr</code>。maskType为1时必须传入 [batch, headNum, M, 2]，其中M ≥ max(qBlockNum, kvBlockNum)。<code>[b, n, i, 0]</code> 和 <code>[b, n, i, 1]</code> 分别为第i个Q块和第i个KV块的有效前缀长度，取值范围为0到对应方向的块大小。尾块仅计算有效token，前缀长度为0的块跳过。<br>某一侧没有对应块时，该侧字段不参与计算，建议填0。例：Q有2块、KV有3块，M=4，若各块有效长度均为16，则一个样本的一个头可填 [[16,16], [16,16], [0,16], [0,0]]。</td>
        <td>INT32</td>
        <td>ND</td>
        <td>4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>blockShapeOptional（aclIntArray*）</td>
        <td>输入</td>
        <td>Q和KV方向的稀疏块大小。</td>
        <td>必传。数组至少包含两个元素，前两个元素分别为blockShapeX和blockShapeY。两者均须大于0。Ascend 950 的FP16/BF16路径要求两者均为16的正整数倍，例如 [48, 80]。HiF8路径中，两者均取32、64、96 或128，例如 [32, 64]。</td>
        <td>INT64</td>
        <td>-</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>actualSeqLengthsOptional（aclIntArray*）</td>
        <td>输入</td>
        <td>TND布局下的Q序列长度信息。</td>
        <td>TND布局时必传。A2/A3传各样本的实际长度，950传从首个样本开始的累计长度。其他布局可传 <code>nullptr</code>。</td>
        <td>INT64</td>
        <td>-</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>actualSeqLengthsKvOptional（aclIntArray*）</td>
        <td>输入</td>
        <td>TND布局下的KV序列长度信息。</td>
        <td>TND布局时必传。编码规则与actualSeqLengthsOptional相同，数组元素数须一致。其他布局可传 <code>nullptr</code>。</td>
        <td>INT64</td>
        <td>-</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>qDequantScaleOptional（aclTensor*）</td>
        <td>输入</td>
        <td>query的反量化因子。</td>
        <td>quantMode=0 传 <code>nullptr</code>；quantMode=5 必传Device Tensor。取有限正数，与产生Q的HiF8编码所用尺度一致，可复用同一次BSA前向的Q反量化因子。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td><code>[1]</code></td>
        <td>√</td>
      </tr>
      <tr>
        <td>kDequantScaleOptional（aclTensor*）</td>
        <td>输入</td>
        <td>key的反量化因子。</td>
        <td>quantMode=0 传 <code>nullptr</code>；quantMode=5 必传Device Tensor。取有限正数，与产生K的HiF8编码所用尺度一致，可复用同一次BSA前向的K反量化因子。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td><code>[1]</code></td>
        <td>√</td>
      </tr>
      <tr>
        <td>vDequantScaleOptional（aclTensor*）</td>
        <td>输入</td>
        <td>value的反量化因子。</td>
        <td>quantMode=0 传 <code>nullptr</code>；quantMode=5 必传Device Tensor。取有限正数，与产生V的HiF8编码所用尺度一致，可复用同一次BSA前向的V反量化因子。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td><code>[1]</code></td>
        <td>√</td>
      </tr>
      <tr>
        <td>doDequantScaleOptional（aclTensor*）</td>
        <td>输入</td>
        <td>dout的反量化因子。</td>
        <td>quantMode=0 传 <code>nullptr</code>；quantMode=5 必传Device Tensor。取有限正数，与产生dO的HiF8编码所用尺度一致。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td><code>[1]</code></td>
        <td>√</td>
      </tr>
      <tr>
        <td>pQuantScaleOptional（aclTensor*）</td>
        <td>输入</td>
        <td>反向重计算概率P的静态量化倍率。</td>
        <td>quantMode=0 传 <code>nullptr</code>；quantMode=5 必传Device Tensor。取有限正数，由调用方指定。量化时对P乘此倍率。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td><code>[1]</code></td>
        <td>√</td>
      </tr>
      <tr>
        <td>dsQuantScaleOptional（aclTensor*）</td>
        <td>输入</td>
        <td>softmax梯度dS的量化模式和静态倍率。</td>
        <td>quantMode=0 传 <code>nullptr</code>；quantMode=5 必传Device Tensor。取有限非负数。大于0时按该值静态量化，等于0时由内核按稀疏计算任务动态计算倍率。动态模式传入shape为 <code>[1]</code>、唯一元素为 <code>0.0f</code> 的Tensor。</td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td><code>[1]</code></td>
        <td>√</td>
      </tr>
      <tr>
        <td>quantMode（int64_t）</td>
        <td>输入</td>
        <td>显式量化模式参数，透传为底层算子的quantMode属性。</td>
        <td>0：FP16/BF16，六个scale为空；5：HiF8 per-tensor，六个scale必传。其他值及dtype不匹配时报错。</td>
        <td>INT64</td><td>-</td><td>-</td><td>-</td>
      </tr>
      <tr>
        <td>qInputLayout（char*）</td>
        <td>输入</td>
        <td>query的数据排布格式。指示输入张量在内存中的具体排布（如连续或合轴排列）。</td>
        <td>与kvInputLayout一致，产品支持的取值见数据排布。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>kvInputLayout（char*）</td>
        <td>输入</td>
        <td>key和value的数据排布格式。指示输入张量在内存中的具体排布。</td>
        <td>与qInputLayout一致，产品支持的取值见数据排布。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>numKeyValueHeads（int64_t）</td>
        <td>输入</td>
        <td>key和value的注意力头数。</td>
        <td>传入与key、value的N轴大小相同的正整数。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>maskType（int64_t）</td>
        <td>输入</td>
        <td>块内掩码类型。</td>
        <td><ul><li>0：仅使用块稀疏掩码，attenMaskOptional传 <code>nullptr</code>。</li><li>1：在块稀疏掩码的基础上按块内有效前缀计算，仅Atlas A2/A3训练系列产品支持，必须传入attenMaskOptional。</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>scaleValue（double）</td>
        <td>输入</td>
        <td>缩放系数，对应公式中的 α。</td>
        <td>与前向计算使用的缩放系数相同，通常取1 / sqrt(headDim)。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>preTokens（int64_t）</td>
        <td>输入</td>
        <td>滑窗左侧范围。</td>
        <td>固定传入2147483647。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>nextTokens（int64_t）</td>
        <td>输入</td>
        <td>滑窗右侧范围。</td>
        <td>固定传入2147483647。</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>dq（aclTensor*）</td>
        <td>输出</td>
        <td>query的梯度输出结果，即公式中的dq。</td>
        <td>shape与query一致，数据类型与attentionOut一致。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>dk（aclTensor*）</td>
        <td>输出</td>
        <td>key的梯度输出结果，即公式中的dk。</td>
        <td>shape与key一致，数据类型与attentionOut一致。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>dv（aclTensor*）</td>
        <td>输出</td>
        <td>value的梯度输出结果，即公式中的dv。</td>
        <td>shape与value一致，数据类型与attentionOut一致。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>3/4</td>
        <td>√</td>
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

- **返回值**

  返回aclnnStatus状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。下表列出ACLNN层直接返回的参数错误。布局支持范围、headDim、HiF8块大小限制、序列长度及Ascend 950 的块大小对齐要求均在ACLNN层校验。

  <table>
    <thead>
      <tr>
        <th>返回码</th>
        <th>错误码</th>
        <th>描述</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td>dout、query、key、value、attentionOut、softmaxLse、blockSparseMaskOptional、blockShapeOptional、dq、dk、dv、workspaceSize或executor为空指针，或HiF8路径缺少任一缩放Tensor。</td>
      </tr>
      <tr>
        <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="4">161002</td>
        <td>输入输出的数据类型或shape校验失败，quantMode不为0/5、与dtype不匹配、mode 0 传入缩放Tensor，或mode 5 的缩放Tensor类型/shape不符合要求，以及产品不支持HiF8。</td>
      </tr>
      <tr>
        <td>qInputLayout或kvInputLayout为空指针、取值非法、两者不一致，在Atlas A2/A3上使用BSND，或TND布局缺少对应的序列长度数组。</td>
      </tr>
      <tr>
        <td>maskType、attenMaskOptional、preTokens或nextTokens的配置不符合要求。</td>
      </tr>
      <tr>
        <td>blockShapeOptional的元素少于两个，数组数据为空，前两个元素存在非正值，或Ascend 950 上任一块大小不是16的整数倍。</td>
      </tr>
    </tbody>
  </table>

## aclnnBlockSparseAttentionGradV2

第二阶段应与同版本的GetWorkspaceSize配套使用。

- **参数说明**

  <table>
  <colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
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
      <td>在Device侧申请的workspace大小，由同版本第一阶段GetWorkspaceSize接口获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>op执行器，包含了算子计算流程。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的AscendCL stream流。</td>
    </tr>
  </tbody>
  </table>

- **返回值**

  返回aclnnStatus状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

| 数据 | quantMode=0：FP16/BF16 | quantMode=5：HiF8 |
| --- | --- | --- |
| dout、query、key、value | 均为FLOAT16或均为BFLOAT16 | 均为HIFLOAT8 |
| attentionOut、dq、dk、dv | 与query一致 | BFLOAT16 |
| softmaxLse | FLOAT（FP32） | FLOAT（FP32） |
| 六个缩放参数 | 均传nullptr | 均为Device侧的FLOAT（FP32）Tensor，shape为 [1] |

- 张量的数据格式为ND。HiF8的六个缩放参数各自为一维Tensor，唯一维度的长度为1。Q/K/V/dO各自使用一个per-tensor反量化因子，P使用一个静态量化倍率；dS为正数时使用一个静态倍率，为0时只表示动态模式开关，实际倍率由每个稀疏任务独立计算，不能将该0值理解为量化倍率。取值范围见参数表。
- Ascend 950 产品要求headDim取128。query的头数必须为KV头数的正整数倍。dq、dk、dv由调用方按query、key、value的shape分别分配。
- attentionOut和softmaxLse须来自同一次前向计算。反向使用相同的Q、K、V、缩放系数和掩码设置。
<!-- npu="950" id12 -->
- 在 <term>Ascend 950PR&950DT系列产品</term>上，BNSD/BSND的Q、K、V序列长度须相等，TND的Q、K、V总token数须相等。
<!-- end id12 -->
<!-- npu="950,A3,910b" id13 -->
- TND布局时，两个长度数组均须包含batch个元素，各样本按batch顺序沿token轴拼接。例如，某一侧的两个样本分别有64、96 个token，Atlas A2/A3训练系列产品传 [64, 96]，Ascend 950PR&950DT系列产品传 [64, 160]。950 的数组恰好包含B个累计结束位置，省略起始偏移0；Q、KV数组的末项分别须等于query、key的T轴长度。BNSD/BSND布局直接使用shape中的S轴长度。
<!-- end id13 -->
- HiF8路径中blockShapeOptional的blockShapeX和blockShapeY均须为 32 的倍数，且在 [32, 128] 范围内。
- 块稀疏掩码的qBlockNum = ceilDiv(maxQSeqLength, blockShapeX)，kvBlockNum = ceilDiv(maxKvSeqLength, blockShapeY)。BNSD/BSND取各自shape的S轴作为最大序列长度，TND取对应方向的最大单样本长度，累计长度须先差分。序列长度无需整除块大小，尾块只覆盖剩余token。

- 原接口与V2的块稀疏mask的shape、0/1 语义及Q头维一致；HiF8不要求更换mask规格。原接口与V2均只接受BOOL、UINT8，不接受INT8；BOOL输入在Host调度中转换为UINT8，底层算子注册类型保持UINT8。
- ND格式的输入Tensor可非连续，ACLNN会先执行连续化；这可能增加拷贝开销。scale仍须满足FLOAT32 `[1]`。输出通过ViewCopy写入调用方提供的Tensor。
- preTokens和nextTokens均固定为2147483647。仅Atlas A2/A3训练系列产品可通过maskType = 1 配置块内有效前缀。
- 与PyTorch配合使用时，CANN与PyTorch相关软件包的版本须匹配。

## 调用示例

### FP16/BF16调用示例

示例使用V2、quantMode=0、BNSD布局、FLOAT16和全1块稀疏掩码演示两段式调用。实际计算应传入配套的前向attentionOut和softmaxLse。编译与运行步骤见[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```c++
#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "acl/acl.h"
#include "aclnn/opdev/fp16_t.h"
#include "aclnnop/aclnn_block_sparse_attention_grad_v2.h"

using namespace std;

#define CHECK_RET(cond, return_expr) \
    do {                               \
        if (!(cond)) {                   \
            return_expr;                   \
        }                                \
    } while (0)

#define LOG_PRINT(message, ...)     \
    do {                              \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    // 固定写法，AscendCL初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
    // 检查shape是否有效
    if (shape.empty()) {
        LOG_PRINT("CreateAclTensor: ERROR - shape is empty\n");
        return -1;
    }
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0) {
            LOG_PRINT("CreateAclTensor: ERROR - shape[%zu]=%ld is invalid\n", i, shape[i]);
            return -1;
        }
    }

    auto size = GetShapeSize(shape) * sizeof(T);

    // 检查hostData大小是否匹配
    if (hostData.size() != static_cast<size_t>(GetShapeSize(shape))) {
        LOG_PRINT("CreateAclTensor: ERROR - hostData size mismatch: %zu vs %ld\n",
                  hostData.size(), GetShapeSize(shape));
        return -1;
    }

    // 调用aclrtMalloc申请device侧内存
    *deviceAddr = nullptr;
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
              aclrtFree(*deviceAddr); *deviceAddr = nullptr; return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    if (shape.size() > 1) {
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
            strides[i] = shape[i + 1] * strides[i + 1];
        }
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = nullptr;
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed - returned nullptr\n");
              aclrtFree(*deviceAddr); *deviceAddr = nullptr; return -1);
    return 0;
}

int main() {
    // 1. device/stream初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 设置核心参数(以BNSD Layout为例)
    int32_t batch = 1;
    int32_t numHeads = 1;
    int32_t numKvHeads = 1;
    int32_t qSeqlen = 161;
    int32_t kvSeqlen = 161;
    int32_t headDim = 128;
    // Q/KV方向采用不同的、均小于128且16对齐的稀疏粒度
    int32_t blockShapeX = 48;
    int32_t blockShapeY = 80;

    // 块数量计算
    int32_t ceilQ = (qSeqlen + blockShapeX - 1) / blockShapeX;
    int32_t ceilKv = (kvSeqlen + blockShapeY - 1) / blockShapeY;

    // 3. 构建张量Shape
    std::vector<int64_t> qShape = {batch, numHeads, qSeqlen, headDim};
    std::vector<int64_t> kvShape = {batch, numKvHeads, kvSeqlen, headDim};
    std::vector<int64_t> lseShape = {batch, numHeads, qSeqlen, 1};
    std::vector<int64_t> maskShape = {batch, numHeads, ceilQ, ceilKv};

    // 4. 分配并初始化Host数据
    int64_t qSize = GetShapeSize(qShape);
    int64_t kvSize = GetShapeSize(kvShape);

    // 将Q, K, V初始化为0.1f等较小的数
    std::vector<op::fp16_t> qData(qSize, 0.1f);
    std::vector<op::fp16_t> kData(kvSize, 0.1f);
    std::vector<op::fp16_t> vData(kvSize, 0.1f);

    // 梯度初始值可以给一个小正数
    std::vector<op::fp16_t> doutData(qSize, 0.01f);
    std::vector<op::fp16_t> outData(qSize, 0.1f);

    // 所有块均参与计算，且每个 key 与 query 的点积分数相同。
    const double scaleValue = 1.0 / std::sqrt(static_cast<double>(headDim));
    const double score = static_cast<float>(qData[0]) * static_cast<float>(kData[0]) * headDim * scaleValue;
    const float lse = static_cast<float>(score + std::log(static_cast<double>(kvSeqlen)));
    std::vector<float> lseData(GetShapeSize(lseShape), lse);
    std::vector<uint8_t> maskData(GetShapeSize(maskShape), 1);

    // 创建所有的前向输入/输出aclTensor
    void *qAddr = nullptr, *kAddr = nullptr, *vAddr = nullptr;
    void *doutAddr = nullptr, *outAddr = nullptr;
    void *lseAddr = nullptr, *maskAddr = nullptr;

    aclTensor *qTensor = nullptr, *kTensor = nullptr, *vTensor = nullptr;
    aclTensor *doutTensor = nullptr, *outTensor = nullptr;
    aclTensor *lseTensor = nullptr, *maskTensor = nullptr;

    CreateAclTensor(qData, qShape, &qAddr, aclDataType::ACL_FLOAT16, &qTensor);
    CreateAclTensor(kData, kvShape, &kAddr, aclDataType::ACL_FLOAT16, &kTensor);
    CreateAclTensor(vData, kvShape, &vAddr, aclDataType::ACL_FLOAT16, &vTensor);
    CreateAclTensor(doutData, qShape, &doutAddr, aclDataType::ACL_FLOAT16, &doutTensor);
    CreateAclTensor(outData, qShape, &outAddr, aclDataType::ACL_FLOAT16, &outTensor);

    CreateAclTensor(lseData, lseShape, &lseAddr, aclDataType::ACL_FLOAT, &lseTensor);     // 严格使用FP32
    CreateAclTensor(maskData, maskShape, &maskAddr, aclDataType::ACL_UINT8, &maskTensor); // 本示例使用 UINT8

    // 5. 创建反向输出梯度(dq, dk, dv)
    std::vector<op::fp16_t> dqData(qSize, 0.0f);
    std::vector<op::fp16_t> dkData(kvSize, 0.0f);
    std::vector<op::fp16_t> dvData(kvSize, 0.0f);

    void *dqAddr = nullptr, *dkAddr = nullptr, *dvAddr = nullptr;
    aclTensor *dqTensor = nullptr, *dkTensor = nullptr, *dvTensor = nullptr;

    CreateAclTensor(dqData, qShape, &dqAddr, aclDataType::ACL_FLOAT16, &dqTensor);
    CreateAclTensor(dkData, kvShape, &dkAddr, aclDataType::ACL_FLOAT16, &dkTensor);
    CreateAclTensor(dvData, kvShape, &dvAddr, aclDataType::ACL_FLOAT16, &dvTensor);

    // 6. 创建块大小数组
    std::vector<int64_t> blockShapeVec = {blockShapeX, blockShapeY};
    aclIntArray *blockShapeArr = aclCreateIntArray(blockShapeVec.data(), blockShapeVec.size());

    // 7. 标量与字符串参数配置
    char qLayoutBuffer[16] = "BNSD";
    char kvLayoutBuffer[16] = "BNSD";
    int64_t maskType = 0;
    // 强制规定滑动窗口极大值
    int64_t preTokens = 2147483647;
    int64_t nextTokens = 2147483647;

    // 8. 调用第一段接口: GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    LOG_PRINT("Calling aclnnBlockSparseAttentionGradV2GetWorkspaceSize...\n");
    ret = aclnnBlockSparseAttentionGradV2GetWorkspaceSize(
        doutTensor,
        qTensor,
        kTensor,
        vTensor,
        outTensor,
        lseTensor,
        maskTensor,                 // blockSparseMaskOptional
        nullptr,                    // attenMaskOptional必须为空
        blockShapeArr,
        nullptr,                    // BNSD 不需要 Q 序列长度数组
        nullptr,                    // BNSD 不需要 KV 序列长度数组
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, // quantMode=0：六个 scale 均为空
        qLayoutBuffer,
        kvLayoutBuffer,
        static_cast<int64_t>(numKvHeads),
        maskType,
        scaleValue,
        preTokens,
        nextTokens,
        0,                          // quantMode=0：FP16/BF16
        dqTensor,
        dkTensor,
        dvTensor,
        &workspaceSize,
        &executor
    );

    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    CHECK_RET(executor != nullptr, LOG_PRINT("executor is null after GetWorkspaceSize\n"); return -1);
    LOG_PRINT("Workspace size required: %lu bytes\n", workspaceSize);

    // 9. 分配workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 10. 调用第二段接口: 执行计算
    LOG_PRINT("Calling aclnnBlockSparseAttentionGradV2...\n");
    ret = aclnnBlockSparseAttentionGradV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBlockSparseAttentionGradV2 failed. ERROR: %d\n", ret); return ret);

    // 11. 同步Stream，等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 12. 将结果拷贝回Host侧打印
    ret = aclrtMemcpy(dqData.data(), qSize * sizeof(op::fp16_t), dqAddr, qSize * sizeof(op::fp16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed.\n"); return ret);

    LOG_PRINT("Execution Success! Output results (first 10 elements of dQ):\n");
    for (uint64_t i = 0; i < 10 && i < dqData.size(); i++) {
        LOG_PRINT("  dQ index %lu: %f\n", i, static_cast<float>(dqData[i]));
    }

    // 13. 释放所有资源
    LOG_PRINT("Cleaning up resources...\n");
    if (workspaceAddr) aclrtFree(workspaceAddr);

    aclrtFree(qAddr); aclrtFree(kAddr); aclrtFree(vAddr);
    aclrtFree(doutAddr); aclrtFree(outAddr);
    aclrtFree(lseAddr); aclrtFree(maskAddr);
    aclrtFree(dqAddr); aclrtFree(dkAddr); aclrtFree(dvAddr);

    aclDestroyTensor(qTensor); aclDestroyTensor(kTensor); aclDestroyTensor(vTensor);
    aclDestroyTensor(doutTensor); aclDestroyTensor(outTensor);
    aclDestroyTensor(lseTensor); aclDestroyTensor(maskTensor);
    aclDestroyTensor(dqTensor); aclDestroyTensor(dkTensor); aclDestroyTensor(dvTensor);

    aclDestroyIntArray(blockShapeArr);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("BlockSparseAttentionGrad Test completed successfully!\n");
    return 0;
}
```

### HiF8调用示例

完整的数据加载、Device Tensor创建、结果比较及资源释放代码见[HiF8 AscendCL示例](../examples/test_aclnn_block_sparse_attention_grad_hif8.cpp)。示例使用BNSD布局，B=1、Nq=4、Nkv=2、Sq=Skv=128、HeadDim=128、blockShape=[32, 32]。

下面展示两段式调用的核心片段。假定已初始化ACL与stream，创建HIFLOAT8的dout/query/key/value、BF16的attentionOut/dq/dk/dv、FP32的softmaxLse，以及UINT8或BOOL的blockSparseMask。六个缩放Tensor均在Device侧创建，数据类型为FLOAT32，shape均为 [1]。dsQuantScaleOptional的唯一元素为正数时使用静态倍率，写入0.0f时启用动态量化。

```c++
int64_t blockDims[] = {32, 32};
aclIntArray* blockShape = aclCreateIntArray(blockDims, 2);
char qLayout[] = "BNSD";
char kvLayout[] = "BNSD";
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;

aclnnStatus ret = aclnnBlockSparseAttentionGradV2GetWorkspaceSize(
    dout, query, key, value, attentionOut, softmaxLse,
    blockSparseMask, nullptr, blockShape, nullptr, nullptr,
    qDequantScaleOptional, kDequantScaleOptional, vDequantScaleOptional, doDequantScaleOptional, pQuantScaleOptional, dsQuantScaleOptional,
    qLayout, kvLayout, 2, 0, 1.0 / std::sqrt(128.0),
    2147483647, 2147483647, 5, dq, dk, dv, &workspaceSize, &executor);
if (ret != ACL_SUCCESS) {
    aclDestroyIntArray(blockShape);
    return ret;
}

void* workspace = nullptr;
if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        aclDestroyIntArray(blockShape);
        return ret;
    }
}
ret = aclnnBlockSparseAttentionGradV2(workspace, workspaceSize, executor, stream);
// 等待stream完成后再读取结果、释放workspace和输入输出Tensor。
aclError syncRet = aclrtSynchronizeStream(stream);
if (workspace != nullptr) {
    aclrtFree(workspace);
}
aclDestroyIntArray(blockShape);
if (ret != ACL_SUCCESS) {
    return ret;
}
if (syncRet != ACL_SUCCESS) {
    return syncRet;
}
// 此时可将BF16的dq/dk/dv拷回Host；其shape分别与query/key/value一致。
```

编译上述片段所在程序时需包含`<cmath>`、ACL头文件和`aclnn_block_sparse_attention_grad_v2.h`，输出内存按BF16元素大小分配。

### PyTorch配套调用

Python函数仍为 `cann_ops_transformer.block_sparse_attention_grad`，没有新增名为V2的Python函数。当前封装的FP16/BF16路径调用原ACLNN，HiF8路径调用本V2接口。`quant_mode=5` 选择HiF8，`quant_mode=0` 选择非量化，省略或传None时按query dtype推断；其他值或dtype不匹配时报错。HiF8需要配套安装包含V2符号的算子包与更新后的Torch扩展。

以下Q/K/V/dO已编码为HiF8字节，Python dtype为 `torch.uint8`；O为 `torch.bfloat16`，LSE为 `torch.float32`，均与本次前向相对应。六个scale为同Device的 `torch.float32`、shape `[1]`。本例使用BSND，LSE为 `[B,Sq,Nq]` 或 `[B,Sq,Nq,1]`；三个返回梯度均为BF16，shape分别与Q/K/V一致。

```python
dq, dk, dv = cann_ops_transformer.block_sparse_attention_grad(
    dout_hif8, query_hif8, key_hif8, value_hif8,
    attention_out, softmax_lse, block_sparse_mask,
    block_shape=block_shape,
    q_input_layout="BSND",
    kv_input_layout="BSND",
    num_key_value_heads=num_kv_heads,
    scale_value=softmax_scale,
    q_dequant_scale=bsa_q_scale,
    k_dequant_scale=bsa_k_scale,
    v_dequant_scale=bsa_v_scale,
    do_dequant_scale=dout_scale,
    p_quant_scale=backward_p_scale,
    ds_quant_scale=torch.zeros((1,), dtype=torch.float32, device=query_hif8.device),
    quant_mode=5,
)
```

`ds_quant_scale=[0]` 选择任务级动态dS量化；改为有限正数时选择静态倍率。`p_quant_scale` 始终显式传入有限正数，没有BSA V3的默认16行为。原 [Torch 接口文档](torchapi_block_sparse_attention_grad.md)保留非量化接口说明。
