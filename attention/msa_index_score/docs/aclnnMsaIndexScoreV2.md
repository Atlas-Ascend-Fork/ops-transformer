# aclnnMsaIndexScoreV2

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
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

- **算子功能**：计算MSA（MiniMax Sparse Attention）Index Branch的KV块分数。通过 `returnChoice` 选择输出完整分数，或TopK块号及每行有效块数，或再附上对应分数。Prefill和Decode使用同一接口。

- **计算公式**：

    $$
    S=\operatorname{MaxPool}_{\mathrm{block}}
    \left(\widehat Q_{idx}\widehat K_{idx}^{T}+\mathrm{atten\_mask}\right)
    $$

    $S$ 是每个query head的块内最大分数。`sparseMode=0` 时不加因果掩码，取3时按右下对齐的因果掩码将不可见位置置为 $-\infty$。同型浮点输入直接做点积，MXFP4的query和key用各自的E8M0系数逐32元素组缩放。

    - **块长128**：按head输出 $S$。由 `initBlocks` 标出的前缀块写入 $10^{30}$，由 `startLoc` 和 `localBlocks` 标出的局部块写入 $10^{29}$，两者重叠时取局部块的值。
    - **块长 16**：在块内 max 后再取 head 间 max，$score=D^{-1/2}\log_2(e)\cdot\max_h S_h$，输出 head 维为 1。跨 head 归约前后均不写入前缀或局部高分。`initBlocks` 和 `localBlocks` 只在归约后的 TopK 选块时生效，不改变 `score` 或 `sparseValues` 中的分数。
    - **压缩key**：每个逻辑块仍覆盖 `poolBlockSize` 个原始token，最多对 `poolBlockSize / compressFactor` 行key取max。例如块长16、压缩倍数4时，每块最多归约4行。有效KV长度仍按原始token计；在因果模式下，以每行覆盖的第一个token判断该行是否可见。
    - **融合TopK和输出顺序**：`returnChoice=0` 输出完整score。取1时输出 `sparseIndices` 和 `sparseCount`，取2时再输出 `sparseValues`。TopK按可见块的分数选取，同分优先取较小块号。

      块长 128 每个 head 最多选 `topk` 个块，按块号升序写出。块长 16 在跨 head 归约后最多选 `topk` 个块。可见块不超过 `topk` 时按块号升序全部写出，否则优先保留可见前缀和局部块，并将最大入选块号移至最后一个有效槽。

      TopK不足的槽位填块号 `-1`。对应分数与score的对齐补位使用相同的填充值，块长128为FLOAT最小有限值，块长16为 $-\infty$。

      `sparseCount` 与TopK结果一起写出。`sparseCount[h,t]` 等于该行 `sparseIndices` 中大于等于0的个数，即该行实际入选的KV块数。块长128的shape为 `[N1, T1]`，块长16为 `[1, T1]`，dtype为INT32。没有入选块时该位置为0。`returnChoice=0` 时传 `nullptr`。

- **参数介绍**：

    > - B（Batch Size）表示输入样本批量大小
    > - S（Sequence Length）表示序列长度，$S1$为query侧、$S2$为key侧
    > - T表示所有Batch序列长度累加和，$T1$为query侧、$T2$为key侧
    > - N（Head Num）表示头数，$N1$为query侧、$N2$为key侧
    > - D（Head Dim）表示单个注意力头维度
    > - PageAttention中 $block\_num$ 为物理页数，$block\_size$ 为每个物理页所存储的key行数，$MB$ 为每条请求的页表宽度。压缩时key的 $S2$、$T2$ 和物理页长按存储行计，传入的KV有效长度按原始token计。

## 函数原型

每个算子分为[两段式接口](https://atomgit.com/cann/ops-transformer/blob/master/docs/zh/context/two_phase_api.md)，必须先调用`aclnnMsaIndexScoreV2GetWorkspaceSize`接口获取入参并计算所需workspace大小，再调用`aclnnMsaIndexScoreV2`接口执行计算。

ACLNN为C接口，调用时须为原型中的每个形参提供实参。下文允许省略的张量须显式传入 `nullptr`，布局和数值属性须显式传入支持的取值。

```cpp
aclnnStatus aclnnMsaIndexScoreV2GetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *key,
    const aclTensor *startLoc,
    const aclTensor *blockTableOptional,
    const aclTensor *queryScaleOptional,
    const aclTensor *keyScaleOptional,
    const aclTensor *attenMaskOptional,
    const aclTensor *actualSeqQlenOptional,
    const aclTensor *actualSeqKlenOptional,
    char            *layoutKeyOptional,
    int64_t          sparseMode,
    int64_t          initBlocks,
    int64_t          localBlocks,
    char            *layoutQueryOptional,
    int64_t          poolBlockSize,
    int64_t          returnChoice,
    int64_t          topk,
    int64_t          compressFactor,
    const aclTensor *score,
    const aclTensor *sparseIndices,
    const aclTensor *sparseValues,
    const aclTensor *sparseCount,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor);
aclnnStatus aclnnMsaIndexScoreV2(
    void           *workspace,
    uint64_t        workspaceSize,
    aclOpExecutor  *executor,
    aclrtStream     stream);
```

## aclnnMsaIndexScoreV2GetWorkspaceSize

- **参数说明**

  <table style="undefined;table-layout: fixed; width: 1700px"><colgroup>
  <col style="width: 200px">
  <col style="width: 100px">
  <col style="width: 280px">
  <col style="width: 420px">
  <col style="width: 280px">
  <col style="width: 100px">
  <col style="width: 220px">
  <col style="width: 100px">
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
      <td>query</td>
      <td>输入</td>
      <td>公式中的Q_idx。</td>
      <td>按 query 布局读取。</td>
      <td>FLOAT16、BFLOAT16、INT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1</td>
      <td>ND</td>
      <td>3（[T1, N1, D]）或4（[B, S1, N1, D]、[B, N1, S1, D]）</td>
      <td>×</td>
    </tr>
    <tr>
      <td>key</td>
      <td>输入</td>
      <td>公式中的K_idx。</td>
      <td>按 key 布局读取。</td>
      <td>与query同型</td>
      <td>ND</td>
      <td>3（[T2, N2, D]）或4（[B, S2, N2, D]、[B, N2, S2, D]、[block_num, block_size, N2, D]、[block_num, N2, block_size, D]）</td>
      <td>仅支持首轴非连续</td>
    </tr>
    <tr>
      <td>startLoc</td>
      <td>输入</td>
      <td>当前query所在逻辑打分块的索引。例如token位置129、块长128时，传入块索引1。</td>
      <td>按请求指定局部窗口位置。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1（[B]）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>blockTableOptional</td>
      <td>输入</td>
      <td>表示当前传入的使用PageAttention存储的block映射表。</td>
      <td>用于分页寻址。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>2（[B, MB]）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>queryScaleOptional</td>
      <td>输入</td>
      <td>Q的A8C8逐token、逐head反量化系数或MXFP4逐组缩放系数。</td>
      <td>与 query 配套使用。</td>
      <td>A8C8为FLOAT，MXFP4为FLOAT8_E8M0</td>
      <td>ND</td>
      <td>A8C8为 [Tq,Hq]；MXFP4与query同布局，末维为D/32</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keyScaleOptional</td>
      <td>输入</td>
      <td>K的A8C8逐token反量化系数或MXFP4逐组缩放系数。</td>
      <td>与 key 配套使用。</td>
      <td>A8C8为FLOAT，MXFP4为FLOAT8_E8M0</td>
      <td>ND</td>
      <td>A8C8 分页为 [NP,1,P]，P 为物理页长，TND 为 [Tk,1] 或 [Tk]；MXFP4 与 key 同布局，末维为 D/32。</td>
      <td>分页布局仅支持首轴非连续</td>
    </tr>
    <tr>
      <td>attenMaskOptional</td>
      <td>输入</td>
      <td>因果模式的占位张量。</td>
      <td>用于右下对齐因果模式。</td>
      <td>INT8</td>
      <td>ND</td>
      <td>2（[2048, 2048]）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>actualSeqQlenOptional</td>
      <td>输入</td>
      <td>每个Batch中，Query的有效token数。</td>
      <td>按请求划分 query。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1（[B+1]）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>actualSeqKlenOptional</td>
      <td>输入</td>
      <td>各请求压缩前的有效KV token数。</td>
      <td>按请求确定有效 KV 范围。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>1（[B]或[B+1]）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutKeyOptional</td>
      <td>输入</td>
      <td>key的数据排布。</td>
      <td>指定 key 的布局。</td>
      <td>CHAR*</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sparseMode</td>
      <td>输入</td>
      <td>表示sparse的模式。</td>
      <td>选择掩码模式。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>initBlocks</td>
      <td>输入</td>
      <td>优先保留的前缀块数。</td>
      <td>设置前缀窗口大小。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>localBlocks</td>
      <td>输入</td>
      <td>优先保留的局部块数。</td>
      <td>设置局部窗口大小。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>layoutQueryOptional</td>
      <td>输入</td>
      <td>query的数据排布。</td>
      <td>指定 query 的布局。</td>
      <td>CHAR*</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>poolBlockSize</td>
      <td>输入</td>
      <td>打分池化块长。</td>
      <td>每块包含 16 或 128 个原始 token。块长 16 要求 N1 整除 128，见<a href="#约束说明">约束说明</a>。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>returnChoice</td>
      <td>输入</td>
      <td>输出模式。</td>
      <td>选择输出组合。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>topk</td>
      <td>输入</td>
      <td>每行的TopK输出槽数。</td>
      <td>设置每行输出槽数。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>compressFactor</td>
      <td>输入</td>
      <td>key的压缩倍数。</td>
      <td>指定每行 key 对应的原始 token 数。</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>score</td>
      <td>输出</td>
      <td>公式中的score。</td>
      <td>接收完整分数。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>3（块长16为[1, T1, RoundUp(maxBlockNumPerSeq, 16)]，块长128为[N1, T1, RoundUp(maxBlockNumPerSeq, 16)]）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sparseIndices</td>
      <td>输出</td>
      <td>TopK的逻辑块号。</td>
      <td>接收入选块号。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>3（块长 128 为 [N1,T1,topk]，块长 16 为 [1,T1,topk]）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sparseValues</td>
      <td>输出</td>
      <td>与sparseIndices同序的块分数。</td>
      <td>接收入选块的分数。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>与sparseIndices相同</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sparseCount</td>
      <td>输出</td>
      <td>每行有效块个数。</td>
      <td>接收每行有效块数。</td>
      <td>INT32</td>
      <td>ND</td>
      <td>2（块长128为 [N1, T1]，块长16为 [1, T1]）</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输出</td>
      <td>返回op执行器，包含算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  **参数约束**

  - `workspaceSize` 和 `executor`：必选，禁止传入 nullptr。

  - `query`：必选，禁止传入nullptr。布局由layoutQueryOptional指定。
  - `key`：必选，禁止传入nullptr。布局由layoutKeyOptional指定。非分页须连续，分页仅允许物理页轴非连续。
  - `startLoc`：必选，禁止传入nullptr。块长128时用于定位局部窗口，块长16的局部窗口由各token的可见长度确定。
  - `blockTableOptional`：BBND / BNBD必选，禁止传入nullptr。第二维须覆盖实际可见的物理页数。TND / BSND / BNSD传nullptr。
  - `queryScaleOptional`：A8C8和MXFP4×MXFP4时必选，禁止传入nullptr。其他场景传nullptr。
  - `keyScaleOptional`：A8C8和MXFP4 key时必选，禁止传入nullptr。其他场景传nullptr。
  - `attenMaskOptional`：sparseMode=3 时必选，固定右下因果规则决定可见性，与张量内容无关，不支持自定义掩码。sparseMode=0 时传nullptr。
  - `actualSeqQlenOptional`：必选，禁止传入nullptr。传入从0开始、单调不减的前缀和。BSND / BNSD时每个请求的长度不能超过S1。
  - `actualSeqKlenOptional`：必选，禁止传入nullptr。TND / BSND / BNSD传从0开始、单调不减的前缀和。分页传各请求的有效长度。
  - `layoutKeyOptional`：只支持"TND"、"BSND"、"BNSD"、"BBND"、"BNBD"。不传或空串时默认"BBND"。取值须与key实际排布一致，布局组合见约束说明。
  - `sparseMode`：只支持0或3。0表示不做因果截断，3表示右下对齐的因果掩码。
  - `initBlocks`：支持0到逻辑块上限的整数，0表示不强制保留前缀块。块长128时用于写入高分，块长16时用于TopK保留。
  - `localBlocks`：支持0到逻辑块上限的整数，0 表示不强制保留局部块。块长128时窗口右端为startLoc，块长16时为当前token的最后一个可见块。
  - `layoutQueryOptional`：支持 `"TND"`、`"BSND"`、`"BNSD"`，分页 key（BBND / BNBD）可搭配这三种布局。传入 `nullptr` 或空串时默认使用 `"TND"`。取值须与 query 实际排布一致，布局组合和块长 16 的头数要求见[约束说明](#约束说明)。
  - `poolBlockSize`：支持 16 或 128，非正数按 128 处理，单位为原始 token。块长 16 要求 `128 % N1 == 0`，具体产品限制见[约束说明](#约束说明)。分页时，每物理页的key行数须是poolBlockSize / compressFactor的正整数倍。
  - `score`：块长 128 时，数据类型为 FLOAT。
  - `returnChoice`：支持 0、1、2。取 0 时输出完整 score，取 1 时输出 TopK 块号和每行有效块数，取 2 时再输出对应分数。
  - `topk`：returnChoice=1 或 2 时取值范围为 1 到 128，具体产品限制见[约束说明](#约束说明)。returnChoice=0 时不参与计算，仍须传入实参。
  - `compressFactor`：支持1、2、4、8、16。1表示未压缩。有效KV长度仍按原始token计，物理页长按key行计。具体支持范围见约束说明。
  - `score`：returnChoice=0 时必选，禁止传入nullptr。returnChoice=1 或2时传nullptr。末维按16对齐。
  - `sparseIndices`：returnChoice=1 或2时必选，禁止传入nullptr。returnChoice=0 时传nullptr。
  - `sparseValues`：returnChoice=2 时必选，禁止传入nullptr。returnChoice=0 或1时传nullptr。
  - `sparseCount`：returnChoice=1 或2时必选，禁止传入nullptr。returnChoice=0 时传nullptr。取值是该行sparseIndices中大于等于0的个数，可直接作为generic_block_sparse_attention的sparseBlockCount。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口会完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
  <col style="width: 319px">
  <col style="width: 144px">
  <col style="width: 671px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_SUCCESS</td>
      <td>0</td>
      <td>执行成功。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>必选的指针入参或出参传入了nullptr。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>数据类型、数据格式、维度或取值不满足约束。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>host tiling失败。入参不满足约束时返回该码；平台信息缺失、AI Core数为0、片上内存不足或workspace溢出也返回该码。取值约束见下方约束说明。</td>
    </tr>
  </tbody>
  </table>

## aclnnMsaIndexScoreV2

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>输入</td>
      <td>在Device侧申请的workspace内存地址。</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输入</td>
      <td>在Device侧申请的workspace大小，由第一段接口aclnnMsaIndexScoreV2GetWorkspaceSize获取。</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输入</td>
      <td>第一段接口返回的op执行器。</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>输入</td>
      <td>指定执行任务的Stream。</td>
    </tr>
  </tbody>
  </table>

  - `workspaceSize` 大于 0 时，`workspace` 禁止传入 nullptr。`executor` 和 `stream` 必须传入非空指针。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
  <col style="width: 319px">
  <col style="width: 144px">
  <col style="width: 671px">
  </colgroup>
  <thead>
    <tr>
      <th>返回码</th>
      <th>错误码</th>
      <th>描述</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_SUCCESS</td>
      <td>0</td>
      <td>执行成功。</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>参数不合法。</td>
    </tr>
  </tbody>
  </table>

## 约束说明

- `poolBlockSize` 只支持16或128。块长16要求 $N1$ 整除128。
- TND key只支持TND query。BSND / BNSD key在块长128时只支持TND query，在块长16时只支持同布局的query。BBND / BNBD key 支持所在产品允许的全部 query 布局。
- BSND / BNSD布局下，每条请求的query长度和按 $\lceil n_k/c\rceil$ 换算的key行数须分别在对应张量的容量内。
- 单条请求或整批请求的有效 query 长度（`actualSeqQlenOptional`）和有效 KV 长度（`actualSeqKlenOptional`）均可为 0。使用前缀和时，相邻元素相等表示对应请求的长度为 0。没有可见的 KV 时，按计算公式填充 `score` 或 TopK 输出。
- 同型浮点输入的两个缩放系数均传 `nullptr`。A8C8通过本V2接口调用，Qscale和Kscale均为FP32。FLOAT16 query配INT8 key为预留组合。MXFP4×MXFP4仅支持 $N2=1$、$D=64$ 或128，两个E8M0缩放系数均必选，禁止传入 `nullptr`。
- BBND 和 BNBD 布局下，`key` 和 `keyScaleOptional` 的物理页轴（第 0 维，`numBlocks`）可独立非连续。各自的页步长不得小于该张量单页的元素数，其余长度大于 1 的轴须为紧凑步长。非分页布局下两者均须连续。
- 分页时，`blockTableOptional` 的第二维 $MB$ 可以大于实际使用的页数。每个物理页包含 $block\_size/(L/c)$ 个逻辑块，按页表容量分配时，score末维为 $\mathrm{RoundUp}(MB\times block\_size/(L/c),16)$。非分页按各请求逻辑块数的最大值分配，并向上对齐到16。整批无KV时，仍分配至少16列。
- 非分页 TND key 按请求连续拼接。设第 $i$ 条请求的原始 KV 长度为 $n_i$，$c$ 为 `compressFactor`，$L$ 为 `poolBlockSize`。每条请求单独向上取整，key 的 $T2$ 至少为 $\sum_i \lceil n_i/c\rceil$。已知有效长度时，score 按 $\max_i \lceil n_i/L\rceil$ 个逻辑块分配。形状推导无法读取有效长度时，按 $\lceil T2/(L/c)\rceil$ 个逻辑块估算容量。两种情况下末维均向上对齐到 16。
- `initBlocks` 和 `localBlocks` 须为非负整数，且各自不超过逻辑块上限。块长 16 的 TopK 模式下，如果任何 token 可能看到超过 `topk` 个逻辑块，两者之和不得超过 `topk`。
- 期望 Host Tiling 可读取 `actualSeqKlenOptional` 的值。不可读取时，按逻辑块容量估算可见块数上界。

<!-- npu="A3,910b" id8 -->
- <term>Atlas A3系列产品</term>、<term>Atlas A2系列产品</term>：
    - query和key支持BFLOAT16、FLOAT16，以及同型INT8的A8C8。A8C8 的 key 仅支持 TND、BBND 和 BNBD，且 N2 为 1。
    - `layoutQueryOptional`：仅支持`"TND"`。
    - `score`：块长128和A8C8块长16的数据类型均为FLOAT。
    - 块长 128 的 BBND / BNBD 物理页长为 128 行，`returnChoice` 支持 0、1、2。`compressFactor` 只支持 1。
    - A8C8 另支持 `poolBlockSize=16`，`returnChoice` 支持 0、1、2。反量化后依次进行块内和跨 head max，取 0 时输出 FLOAT32 的单 head score，取 1 或 2 时直接按 FLOAT32 分数选出最多 `topk` 个逻辑块并输出 `sparseCount`，取 2 时同时输出 FLOAT32 入选分数。`topk` 支持 1 到 128 的任意整数。
    - 块长 16 的 A8C8 score 路径将 INT32 点积乘固定倍率 `2⁻¹⁰` 并舍入到 FLOAT16。在 FLOAT32 中用 `2¹⁰` 恢复倍率后，再应用逐行 K scale 和逐 head Q scale。只返回 indices 且所有可见块都能直接入选时，无需计算 score。
    - A8C8 的块长 16 支持 `compressFactor=1/2/4/8/16`，`returnChoice` 支持 0、1、2。每个逻辑块归约 `16/compressFactor` 行压缩 key，分页支持 16、128 或 `128/compressFactor` 行物理页。Kscale 对应压缩后的物理 key 行，`actualSeqKlenOptional` 按压缩前 token 数传入。
<!-- end id8 -->
<!-- npu="950" id9 -->
- <term>Ascend 950PR&950DT系列产品</term>：
    - query 和 key 须同型，支持 FLOAT16、BFLOAT16、FLOAT8_E5M2、FLOAT8_E4M3FN，以及配有 E8M0 缩放系数的 MXFP4×MXFP4（FLOAT4_E2M1）。
    - `layoutQueryOptional`：支持 `"TND"`、`"BSND"`、`"BNSD"`。
    - 块长 16 时，`returnChoice=0` 输出的 `score` 为 FLOAT16，`returnChoice=1` 或 `2` 时 `topk` 必须为 128。`compressFactor`支持1、2、4、8、16，其余块长只支持1。
    - 块长16只支持FLOAT16、BFLOAT16、FLOAT8_E5M2、FLOAT8_E4M3FN和MXFP4×MXFP4。BBND / BNBD支持16行或128行物理页，且压缩时另支持 $128/c$ 行。
    - 块长128的TopK模式支持FLOAT16、BFLOAT16、FLOAT8_E5M2、FLOAT8_E4M3FN和MXFP4×MXFP4。
<!-- end id9 -->

## 调用示例

以下示例使用TND query、BBND key、块长128，输出完整score。其他布局的shape见示例末尾。含TND、BNBD的验证代码见 [test_aclnn_msa_index_score_v2.cpp](../examples/test_aclnn_msa_index_score_v2.cpp)。

```cpp
#include <iostream>
#include <vector>
#include <cstdint>
#include "acl/acl.h"
#include "aclnnop/aclnn_msa_index_score_v2.h"

using namespace std;

namespace {

#define CHECK_RET(cond) ((cond) ? true : (false))

#define LOG_PRINT(message, ...)         \
  do {                                  \
    (void)printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
  }

int64_t RoundUp(int64_t value, int64_t align) {
  return (value + align - 1) / align * align;
  }

int Init(int32_t deviceId, aclrtStream* stream) {
  auto ret = aclInit(nullptr);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("aclInit failed. ERROR: %d\n", ret);
    return ret;
  }
  ret = aclrtSetDevice(deviceId);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
    return ret;
  }
  ret = aclrtCreateStream(stream);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
    return ret;
  }
  return 0;
  }

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret);
    return ret;
  }

  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
    return ret;
  }

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
  }

struct TensorResources {
  void* queryDeviceAddr = nullptr;
  void* keyDeviceAddr = nullptr;
  void* blockTableDeviceAddr = nullptr;
  void* attenMaskDeviceAddr = nullptr;
  void* actualSeqQlenDeviceAddr = nullptr;
  void* actualSeqKlenDeviceAddr = nullptr;
  void* startLocDeviceAddr = nullptr;
  void* scoreDeviceAddr = nullptr;

  aclTensor* queryTensor = nullptr;
  aclTensor* keyTensor = nullptr;
  aclTensor* blockTableTensor = nullptr;
  aclTensor* attenMaskTensor = nullptr;
  aclTensor* actualSeqQlenTensor = nullptr;
  aclTensor* actualSeqKlenTensor = nullptr;
  aclTensor* startLocTensor = nullptr;
  aclTensor* scoreTensor = nullptr;
};

int InitializeTensors(TensorResources& resources) {
  // TND query + PA_BBND key，sparseMode=3
  constexpr int64_t B = 1;
  constexpr int64_t T1 = 2;
  constexpr int64_t N1 = 2;
  constexpr int64_t N2 = 1;
  constexpr int64_t D = 128;
  constexpr int64_t S2 = 256;
  constexpr int64_t blockSize = 128;
  constexpr int64_t poolBlockSize = 128;
  constexpr int64_t blockNum = 2;
  constexpr int64_t maxBlockNumPerSeq = S2 / poolBlockSize;  // 2
  const int64_t scoreStride = RoundUp(maxBlockNumPerSeq, 16);

  std::vector<int64_t> queryShape = {T1, N1, D};
  std::vector<int64_t> keyShape = {blockNum, blockSize, N2, D};            // BBND
  std::vector<int64_t> blockTableShape = {B, maxBlockNumPerSeq};
  std::vector<int64_t> attenMaskShape = {2048, 2048};
  std::vector<int64_t> actualSeqQlenShape = {B + 1};
  std::vector<int64_t> actualSeqKlenShape = {B};
  std::vector<int64_t> startLocShape = {B};
  std::vector<int64_t> scoreShape = {N1, T1, scoreStride};

  std::vector<uint16_t> queryHostData(GetShapeSize(queryShape), 0x3C00);  // fp16 1.0
  std::vector<uint16_t> keyHostData(GetShapeSize(keyShape), 0x3C00);
  std::vector<int32_t> blockTableHostData = {0, 1};
  std::vector<int8_t> attenMaskHostData(GetShapeSize(attenMaskShape), 0);  // 占位张量
  std::vector<int32_t> actualSeqQlenHostData = {0, static_cast<int32_t>(T1)};
  std::vector<int32_t> actualSeqKlenHostData = {static_cast<int32_t>(S2)};
  std::vector<int32_t> startLocHostData = {1};  // 当前 query 所在逻辑 block 索引
  std::vector<float> scoreHostData(GetShapeSize(scoreShape), 0.0f);

  int ret = CreateAclTensor(queryHostData, queryShape, &resources.queryDeviceAddr,
                            aclDataType::ACL_FLOAT16, &resources.queryTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(keyHostData, keyShape, &resources.keyDeviceAddr,
                        aclDataType::ACL_FLOAT16, &resources.keyTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(blockTableHostData, blockTableShape, &resources.blockTableDeviceAddr,
                        aclDataType::ACL_INT32, &resources.blockTableTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(attenMaskHostData, attenMaskShape, &resources.attenMaskDeviceAddr,
                        aclDataType::ACL_INT8, &resources.attenMaskTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(actualSeqQlenHostData, actualSeqQlenShape,
                        &resources.actualSeqQlenDeviceAddr, aclDataType::ACL_INT32,
                        &resources.actualSeqQlenTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(actualSeqKlenHostData, actualSeqKlenShape,
                        &resources.actualSeqKlenDeviceAddr, aclDataType::ACL_INT32,
                        &resources.actualSeqKlenTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(startLocHostData, startLocShape, &resources.startLocDeviceAddr,
                        aclDataType::ACL_INT32, &resources.startLocTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  ret = CreateAclTensor(scoreHostData, scoreShape, &resources.scoreDeviceAddr,
                        aclDataType::ACL_FLOAT, &resources.scoreTensor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    return ret;
  }
  return ACL_SUCCESS;
  }

int ExecuteMsaIndexScore(TensorResources& resources, aclrtStream stream,
                         void** workspaceAddr, uint64_t* workspaceSize) {
  int64_t sparseMode = 3;
  int64_t initBlocks = 0;
  int64_t localBlocks = 1;
  char layoutKey[] = "BBND";
  char layoutQuery[] = "TND";
  int64_t poolBlockSize = 128;  // 打分池化块长
  aclOpExecutor* executor = nullptr;

  // 非量化：keyScaleOptional、queryScaleOptional 传 nullptr；compressFactor 传 1
  int ret = aclnnMsaIndexScoreV2GetWorkspaceSize(
      resources.queryTensor,
      resources.keyTensor,
      resources.startLocTensor,
      resources.blockTableTensor,
      nullptr,  // queryScaleOptional
      nullptr,  // keyScaleOptional
      resources.attenMaskTensor,
      resources.actualSeqQlenTensor,
      resources.actualSeqKlenTensor,
      layoutKey,
      sparseMode,
      initBlocks,
      localBlocks,
      layoutQuery,
      poolBlockSize,
      0,  // returnChoice: score
      16, // topk ignored in score mode
      1,  // compressFactor
      resources.scoreTensor,
      nullptr, // sparseIndices
      nullptr, // sparseValues
      nullptr, // sparseCount
      workspaceSize,
      &executor);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("aclnnMsaIndexScoreV2GetWorkspaceSize failed. ERROR: %d\n", ret);
    return ret;
  }

  if (*workspaceSize > 0ULL) {
    ret = aclrtMalloc(workspaceAddr, *workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
      LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
    return ret;
  }
  }

  ret = aclnnMsaIndexScoreV2(*workspaceAddr, *workspaceSize, executor, stream);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("aclnnMsaIndexScoreV2 failed. ERROR: %d\n", ret);
    return ret;
  }
  return ACL_SUCCESS;
  }

int PrintScoreOutResult(const std::vector<int64_t>& shape, void** deviceAddr) {
  auto size = GetShapeSize(shape);
  std::vector<float> resultData(size, 0.0f);
  auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                         *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
    return ret;
  }
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("score result[%ld] is: %f\n", i, resultData[i]);
  }
  return ACL_SUCCESS;
  }

void CleanupResources(TensorResources& resources, void* workspaceAddr,
                      aclrtStream stream, int32_t deviceId) {
  if (resources.queryTensor) {
    aclDestroyTensor(resources.queryTensor);
  }
  if (resources.keyTensor) {
    aclDestroyTensor(resources.keyTensor);
  }
  if (resources.blockTableTensor) {
    aclDestroyTensor(resources.blockTableTensor);
  }
  if (resources.attenMaskTensor) {
    aclDestroyTensor(resources.attenMaskTensor);
  }
  if (resources.actualSeqQlenTensor) {
    aclDestroyTensor(resources.actualSeqQlenTensor);
  }
  if (resources.actualSeqKlenTensor) {
    aclDestroyTensor(resources.actualSeqKlenTensor);
  }
  if (resources.startLocTensor) {
    aclDestroyTensor(resources.startLocTensor);
  }
  if (resources.scoreTensor) {
    aclDestroyTensor(resources.scoreTensor);
  }

  if (resources.queryDeviceAddr) {
    aclrtFree(resources.queryDeviceAddr);
  }
  if (resources.keyDeviceAddr) {
    aclrtFree(resources.keyDeviceAddr);
  }
  if (resources.blockTableDeviceAddr) {
    aclrtFree(resources.blockTableDeviceAddr);
  }
  if (resources.attenMaskDeviceAddr) {
    aclrtFree(resources.attenMaskDeviceAddr);
  }
  if (resources.actualSeqQlenDeviceAddr) {
    aclrtFree(resources.actualSeqQlenDeviceAddr);
  }
  if (resources.actualSeqKlenDeviceAddr) {
    aclrtFree(resources.actualSeqKlenDeviceAddr);
  }
  if (resources.startLocDeviceAddr) {
    aclrtFree(resources.startLocDeviceAddr);
  }
  if (resources.scoreDeviceAddr) {
    aclrtFree(resources.scoreDeviceAddr);
  }

  if (workspaceAddr) {
    aclrtFree(workspaceAddr);
  }
  if (stream) {
    aclrtDestroyStream(stream);
  }
  aclrtResetDevice(deviceId);
  aclFinalize();
  }

}  // namespace

int main() {
  int32_t deviceId = 0;
  aclrtStream stream = nullptr;
  TensorResources resources = {};
  void* workspaceAddr = nullptr;
  uint64_t workspaceSize = 0;
  constexpr int64_t T1 = 2;
  constexpr int64_t N1 = 2;
  constexpr int64_t maxBlockNumPerSeq = 2;
  std::vector<int64_t> scoreShape = {N1, T1, RoundUp(maxBlockNumPerSeq, 16)};
  int ret = ACL_SUCCESS;

  ret = Init(deviceId, &stream);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
    return ret;
  }

  ret = InitializeTensors(resources);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("InitializeTensors failed. ERROR: %d\n", ret);
    CleanupResources(resources, workspaceAddr, stream, deviceId);
    return ret;
  }

  ret = ExecuteMsaIndexScore(resources, stream, &workspaceAddr, &workspaceSize);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("ExecuteMsaIndexScore failed. ERROR: %d\n", ret);
    CleanupResources(resources, workspaceAddr, stream, deviceId);
    return ret;
  }

  ret = aclrtSynchronizeStream(stream);
  if (!CHECK_RET(ret == ACL_SUCCESS)) {
    LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
    CleanupResources(resources, workspaceAddr, stream, deviceId);
    return ret;
  }

  PrintScoreOutResult(scoreShape, &resources.scoreDeviceAddr);

    CleanupResources(resources, workspaceAddr, stream, deviceId);
  return 0;
  }
```

TND/BNBD与上面BBND示例的差异如下：

```cpp
// BNBD PageAttention：layoutKey="BNBD"，key 为 [block_num, N2, page_size, D]
char layoutKeyBnbd[] = "BNBD";
std::vector<int64_t> keyShapeBnbd = {blockNum, N2, blockSize, D};

// TND packed key：layoutKey="TND"，blockTableOptional 传 nullptr，actualSeqKlenOptional 为 [B+1] 前缀和
char layoutKeyTnd[] = "TND";
constexpr int64_t T2 = 256;
std::vector<int64_t> keyShapeTnd = {T2, N2, D};
std::vector<int64_t> actualSeqKlenShapeTnd = {B + 1};  // 例如 {0, T2}
aclTensor* blockTableTnd = nullptr;
```

<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT系列产品</term>：以下示例展示块长 16 及不同 query 布局的配置。

```cpp
// BBND 页长 16 示例：key [block_num, 16, N2, D]，blockTableOptional 禁止传入 nullptr。
// 先块内 max，再 head 间 max。score 为 [1, T1, RoundUp(页表宽度 × 每页打分块数, 16)]。query head 数须整除 128。
char layoutKeyBlk16[] = "BBND";
std::vector<int64_t> keyShapeBlk16 = {blockNum, 16, N2, D};

// query BSND + key BBND：layoutQuery="BSND"，query [B, S1, N1, D]，key 仍是分页。
char layoutQueryBsnd[] = "BSND";
std::vector<int64_t> queryShapeBsnd = {B, S1, N1, D};

// query 与 key 同为 BNSD（逻辑块长 16）：blockTableOptional 传 nullptr。
char layoutQueryBnsd[] = "BNSD";
char layoutKeyBnsd[] = "BNSD";
std::vector<int64_t> queryShapeBnsd = {B, N1, S1, D};
std::vector<int64_t> keyShapeBnsd = {B, N2, S2, D};
```

**非分页 TND 压缩示例**（对应 [L0-cf4-packed-tnd](../examples/test_aclnn_msa_index_score_v2.cpp)）

- query 和 key 均为 FLOAT16，`poolBlockSize=16`、`compressFactor=4`、`sparseMode=0`、`returnChoice=0`。两条请求各有一个 query token，`actualSeqQlenOptional=[0,1,2]`，query 的 shape 为 `[2,16,128]`，`blockTableOptional` 传 `nullptr`。
- 两条请求的原始 KV 长度为 257 和 65，传入前缀和 `actualSeqKlenOptional=[0,257,322]`。分别需要 $\lceil257/4\rceil=65$ 行和 $\lceil65/4\rceil=17$ 行，key 的 shape 为 `[82,1,128]`。直接对总长度 322 除以 4 向上取整会少分配一行。
- 每块最多归约 4 行 key。两条请求分别有 17 和 5 个逻辑块，最大值 17 向上对齐到 32，score 的 shape 为 `[1,2,32]`。
- 取 `startLoc=[0,0]`、`initBlocks=1`、`localBlocks=2`。第一条请求的前缀块 0 和局部块 15、16 均保留跨 head 归约并缩放后的分数。
<!-- end id10 -->

调用融合 TopK 时，显式传入 `returnChoice=1` 或 2 及所需的 `topk`，并将 `score` 设为 `nullptr`。按参数表创建 `sparseIndices` 和 `sparseCount`，在 `returnChoice=2` 时同时创建 `sparseValues`。压缩 key 时还须显式传入对应的 `compressFactor`，例如 4。
