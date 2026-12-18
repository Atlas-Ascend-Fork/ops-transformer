# FFNToAttentionV2

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>       |    ×     |
| <term>Atlas A2系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                               |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：将FFN节点上的数据发往Attention节点。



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
    <td>context</td>
    <td>输入</td>
    <td>本卡通信域信息数据。</td>
    <td>INT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>x</td>
    <td>输入</td>
    <td>本卡发送的token数据，2D Tensor，shape为<code>(Y, H)</code>（H=hidden size）。</td>
    <td>FLOAT16、BFLOAT16</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>sessionIds</td>
    <td>输入</td>
    <td>每个token的Attention Worker节点索引，1D Tensor，shape为<code>(Y, )</code>。提供映射表时，sessionIds取值区间为[0, 表长)。省略映射表时，取值区间为[0, worldSize)。</td>
    <td>INT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>microBatchIds</td>
    <td>输入</td>
    <td>每个token的微批次索引，1D Tensor，shape为<code>(Y, )</code>，microBatchIds取值区间为<code>[0, microBatchNum)</code>。</td>
    <td>INT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>tokenIds</td>
    <td>输入</td>
    <td>每个token在microBatch中的token索引，1D Tensor，shape为<code>(Y, )</code>，tokenIds取值区间为[0, Bs-1]</td>
    <td>INT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>expertOffsets</td>
    <td>输入</td>
    <td>每个token在tokenInfoTableShape中PerTokenExpertNum的索引，1D Tensor，shape为<code>(Y, )</code>，expertOffsets取值区间为[0, ExpertNumPerToken-1]。</td>
    <td>INT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>actualTokenNum</td>
    <td>输入</td>
    <td>本卡发送的实际token总数，1D Tensor，shape为<code>(1, )</code>，actualTokenNum的取值为<code>[0, Y]</code>。</td>
    <td>INT64</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>attnRankTable</td>
    <td>可选输入</td>
    <td>映射每一个Attention Worker对应的卡Id。
    <br>提供映射表时，目标卡Id为attnRankTable[sessionId]；表长为[1, worldSize)，各目标rank不得重复且不得为发送rank。
    <br>省略映射表时，目标卡Id为sessionId，且不得为发送rank。</td>
    <td>INT32</td>
    <td>ND（支持非连续Tensor）</td>
    </tr>
    <tr>
    <td>group</td>
    <td>属性</td>
    <td>通信域名称（专家并行），字符串长度[1, 128)。</td>
    <td>STRING</td>
    <td>-</td>
    </tr>
    <tr>
    <td>worldSize</td>
    <td>属性</td>
    <td>通信域大小：取值区间[2, 1024]。</td>
    <td>INT64</td>
    <td>-</td>
    </tr>
    <tr>
    <td>tokenInfoTableShape</td>
    <td>属性</td>
    <td>Token信息列表大小，包含microBatch的大小（microBatchNum）、BatchSize大小（Bs）、以及每个Token对应的Expert数量（ExpertNumPerToken）。</td>
    <td>INT32</td>
    <td>-</td>
    </tr>
    <tr>
    <td>tokenDataShape</td>
    <td>属性</td>
    <td>Token数据列表大小，包含microBatch的大小（microBatchNum）、BatchSize大小（Bs）、每个Token对应的Expert数量（ExpertNumPerToken）、以及用于容量预留的长度（HS）。</td>
    <td>INT32</td>
    <td>-</td>
    </tr>
    <tr>
    <td>cclBufferSize</td>
    <td>属性</td>
    <td>FFN本卡的CCL通信缓冲区总大小（Bytes），必须大于0，并覆盖<code>attention_to_ffn</code>下发的信息表区和数据区。<code>get_ffn_to_attention_ccl_buffer_size</code>返回按2MiB向上对齐的保守估算值。</td>
    <td>INT64</td>
    <td>-</td>
    </tr>

  </tbody>
</table>

## 约束说明

- 各rank使用相同的`group`、`worldSize`、`tokenInfoTableShape`和`tokenDataShape`。各卡按本卡注册的窗口填写`cclBufferSize`。
- FFN本卡的`cclBufferSize`须覆盖`attention_to_ffn`下发的信息表和数据，可通过`get_ffn_to_attention_ccl_buffer_size`估算。自定义Attention侧窗口时，须为FFN工作节点掩码、完成标志和FP16/BF16回传数据预留足够空间。传入`attnRankTable`时，其长度须等于Attention worker数`N`，且满足`0 < N < worldSize`。
- 所有rank必须先完成MC2 context初始化。
- 一次调用可提交同一层的多个微批次。发送端仅向本次实际写入token数据的目标卡和微批次发送完成标志。
- FFN Worker执行算子期间，Attention Worker必须保持context、通信window和通信域有效。
- 通信内存的销毁必须晚于接收算子执行完成，否则URMA写的源地址与目标地址失效，将导致数据丢失、写入异常或业务挂死。本算子通过URMA单向写将token数据与flag异步写入Attention侧窗口，发送侧算子返回不代表对侧已完成数据消费。
- shape取值需满足以下约束：
    - `Y`表示本rank需要分发的最大token数量。
    - `tokenInfoTableShape`为`[microBatchNum, BS, expertNumPerToken]`，`tokenDataShape`为`[microBatchNum, BS, expertNumPerToken, HS]`，两个shape的前三维必须相同。
    - `BS`取值范围为`[1, 512]`。
    - `expertNumPerToken`表示每个token对应的专家总数（含共享专家），取值范围为`[1, 20]`。
    - `H`表示hidden size，取值范围为`[1024, 8192]`。
    - `HS`用于预留payload和通信window容量，需满足`H <= HS <= 8320`。
    - `microBatchNum`取值范围为`[1, 3]`。
    - `worldSize`取值范围为`[2, 1024]`。
- 可选输入`attnRankTable`必须是一维Tensor，其长度取值范围为[1, worldSize)；表中每个目标rank的取值范围为`[0, worldSize)`。
- 同一目标rank内，多个有效token不得映射到相同的`(microBatchId, tokenId, expertOffset)`槽位，否则写入结果存在覆盖风险。

Attention接收窗口的布局如下，单位为字节，`world_size`对应`worldSize`。`AttentionToFfnBuffer.create_schedule_context`校验窗口容量至少为`dataOffset + returnDataSize`。

- `mask_bytes = AlignUp(microBatchNum × world_size, 4)`。每个微批次的每个rank占1字节，整张mask表仅在末尾补齐至4字节边界。
- `flagSize = microBatchNum × world_size × 8 × 4`。完成标志区从偏移`mask_bytes`处开始，形状为`[microBatchNum, world_size, 8]`，元素类型为int32。
- `dataOffset = mask_bytes + AlignUp(flagSize, 512)`。
- `returnDataSize = microBatchNum × BS × expertNumPerToken × H × 2`。回传数据按实际隐藏维度`H`紧凑存放。

例如`microBatchNum=1`、`world_size=64`、`BS=1`、`expertNumPerToken=1`时，mask占64字节，完成区为2048字节，回传数据从第2112字节偏移处开始。

payload区不占用通信window，Python封装在发送前按需扩容。上一轮通信可能仍在读取payload槽位，复用前须由调用方协调。

FFN本卡窗口用于接收`attention_to_ffn`下发的数据。自定义窗口时，须确保容量能容纳下发的信息表和数据，可使用`get_ffn_to_attention_ccl_buffer_size`估算所需容量。


- 通信域使用约束：
    - FFNToAttentionV2算子的通信域中不允许有其他算子。


## 调用说明

| 调用方式  | 样例代码                                  | 说明                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| PyTorch接口调用 | - | 通过[ffn_to_attention](../../mc2/ffn_to_attention_v2/docs/torchapi_ffn_to_attention.md)PyTorch接口方式调用ffn_to_attention算子。 |
