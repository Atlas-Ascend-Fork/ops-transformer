# AttentionToFFN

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

- 算子功能：将Attention节点上数据发往FFN节点。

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
    <td style="white-space: nowrap">context</td>
    <td style="white-space: nowrap">输入</td>
    <td style="white-space: nowrap">本卡通信域信息数据。</td>
    <td style="white-space: nowrap">INT32</td>
    <td style="white-space: nowrap">ND</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">x</td>
    <td style="white-space: nowrap">输入</td>
    <td style="white-space: nowrap">本卡发送的token数据，3D Tensor，shape为<code>(X, Bs, H)</code>。</td>
    <td style="white-space: nowrap">FLOAT16、BFLOAT16</td>
    <td style="white-space: nowrap">ND</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">sessionId</td>
    <td style="white-space: nowrap">输入</td>
    <td style="white-space: nowrap">表示当前Attention Worker节点的Id，1D Tensor，shape为<code>(X, )</code>。</td>
    <td style="white-space: nowrap">INT32</td>
    <td style="white-space: nowrap">ND</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">microBatchId</td>
    <td style="white-space: nowrap">输入</td>
    <td style="white-space: nowrap">表示当前microBatch的Id，1D Tensor，shape为<code>(X, )</code>。</td>
    <td style="white-space: nowrap">INT32</td>
    <td style="white-space: nowrap">ND</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">layerId</td>
    <td style="white-space: nowrap">输入</td>
    <td style="white-space: nowrap">表示当前模型层数的Id，1D Tensor，shape为<code>(X, )</code>。</td>
    <td style="white-space: nowrap">INT32</td>
    <td style="white-space: nowrap">ND</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">expertIds</td>
    <td style="white-space: nowrap">输入</td>
    <td style="white-space: nowrap">每个micro batch组中每个token的topK个专家索引，3D Tensor，shape为<code>(X, Bs, K)</code>，expertIds取值区间为[0, moeExpertNum)。</td>
    <td style="white-space: nowrap">INT32</td>
    <td style="white-space: nowrap">ND</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">expertRankTable</td>
    <td style="white-space: nowrap">输入</td>
    <td style="white-space: nowrap">每个micro batch组中专家Id到FFN卡专家部署的映射表（外部需保证值正确），3D Tensor，shape为<code>(L, moeExpertNum + sharedExpertNum, M)</code>。</td>
    <td style="white-space: nowrap">INT32</td>
    <td style="white-space: nowrap">ND</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">scalesOptional</td>
    <td style="white-space: nowrap">输入</td>
    <td style="white-space: nowrap">可选参数，表示每个专家的量化平滑参数，3D Tensor，shape为<code>(L, moeExpertNum + sharedExpertNum, H)</code>。</td>
    <td style="white-space: nowrap">FLOAT32</td>
    <td style="white-space: nowrap">ND</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">activeMaskOptional</td>
    <td style="white-space: nowrap">输入</td>
    <td style="white-space: nowrap">可选参数，表示有效token前缀，可传有效数据或空指针，2D Tensor，shape为<code>(X, Bs)</code>，有效token须前置，mask须为连续True后接连续False（允许全True或全False）。</td>
    <td style="white-space: nowrap">BOOL</td>
    <td style="white-space: nowrap">ND</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">group</td>
    <td style="white-space: nowrap">属性</td>
    <td style="white-space: nowrap">通信域名称（专家并行），字符串长度[1, 128)。</td>
    <td style="white-space: nowrap">STRING</td>
    <td style="white-space: nowrap">-</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">worldSize</td>
    <td style="white-space: nowrap">属性</td>
    <td style="white-space: nowrap">通信域大小，取值区间[2, 1024]。</td>
    <td style="white-space: nowrap">INT64</td>
    <td style="white-space: nowrap">-</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">ffnTokenInfoTableShape</td>
    <td style="white-space: nowrap">属性</td>
    <td style="white-space: nowrap">表示FFN节点上token信息表格shape大小的列表，长度为3。</td>
    <td style="white-space: nowrap">INT32</td>
    <td style="white-space: nowrap">-</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">ffnTokenDataShape</td>
    <td style="white-space: nowrap">属性</td>
    <td style="white-space: nowrap">表示FFN节点上token数据表格shape大小的列表，长度为5。</td>
    <td style="white-space: nowrap">INT32</td>
    <td style="white-space: nowrap">-</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">attnTokenInfoTableShape</td>
    <td style="white-space: nowrap">属性</td>
    <td style="white-space: nowrap">表示Attention节点上token信息表格shape大小的列表，长度为3。</td>
    <td style="white-space: nowrap">INT32</td>
    <td style="white-space: nowrap">-</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">moeExpertNum</td>
    <td style="white-space: nowrap">属性</td>
    <td style="white-space: nowrap">MoE专家数量，取值范围(0, 1024]。</td>
    <td style="white-space: nowrap">INT64</td>
    <td style="white-space: nowrap">-</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">quantMode</td>
    <td style="white-space: nowrap">属性</td>
    <td style="white-space: nowrap">表示量化模式，值同时编码算法和输出类型。支持0（非量化）、2（PERTOKEN+INT8）、3（MX+FP8_E5M2）、4（MX+FP8_E4M3）、5（MX+FP4_E2M1）、6（MX_CLIP+FP8_E5M2）、7（MX_CLIP+FP8_E4M3）。</td>
    <td style="white-space: nowrap">INT64</td>
    <td style="white-space: nowrap">-</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">syncFlag</td>
    <td style="white-space: nowrap">属性</td>
    <td style="white-space: nowrap">表示FFN节点同步模式，支持0（同步）、1（异步）。</td>
    <td style="white-space: nowrap">INT64</td>
    <td style="white-space: nowrap">-</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">ffnStartrankId</td>
    <td style="white-space: nowrap">属性</td>
    <td style="white-space: nowrap">表示FFN节点的起始Id。</td>
    <td style="white-space: nowrap">INT64</td>
    <td style="white-space: nowrap">-</td>
    </tr>
    <tr>
    <td style="white-space: nowrap">cclBufferSize</td>
    <td style="white-space: nowrap">属性</td>
    <td style="white-space: nowrap">FFN侧下发接收区的容量（字节），由<code>get_buffer_for_attention_to_ffn</code>自动计算，须满足下文窗口大小约束。</td>
    <td style="white-space: nowrap">INT64</td>
    <td style="white-space: nowrap">-</td>
    </tr>
  </tbody>
</table>

## 量化模式说明

`quantMode`值同时编码量化算法和输出数据类型：

| quantMode | 算法 | 输出类型 | 说明 |
| :--------: | :--: | :------: | :---: |
| 0 | 非量化 | 跟随输入 | FP16/BF16直接传输 |
| 2 | PERTOKEN | INT8 | 每个token动态计算scale并量化为INT8 |
| 3 | MX | FP8_E5M2 | 每32个元素为一组计算MX scale（E8M0格式），输出FP8_E5M2 |
| 4 | MX | FP8_E4M3 | 每32个元素为一组计算MX scale（E8M0格式），输出FP8_E4M3 |
| 5 | MX | FP4_E2M1 | 每32个元素为一组计算MX scale（E8M0格式），输出FP4_E2M1 |
| 6 | MX_CLIP | FP8_E5M2 | 每32个元素为一组计算MX scale（带1e-4下限clipping），输出FP8_E5M2 |
| 7 | MX_CLIP | FP8_E4M3 | 每32个元素为一组计算MX scale（带1e-4下限clipping），输出FP8_E4M3 |

## 约束说明

- 各Attention卡和网络各层的`group`、`worldSize`、`ffnTokenInfoTableShape`、`ffnTokenDataShape`、`attnTokenInfoTableShape`和`cclBufferSize`须保持一致。

- `ccl_buffer_size`描述FFN侧下发接收区的容量（字节），需满足以下下限。

$$ccl\_buffer\_size \ge \mathrm{CeilAlign}(\mathrm{CeilAlign}(\mathrm{tokenInfoSize},\ 512) + \mathrm{CeilAlign}(\mathrm{tokenDataSize},\ 512),\ 2\,\mathrm{MB})$$

其中：

  - `tokenInfoSize = attentionWorkerNum × microBatchNum × infoTableLastDim × 4B`
  - `tokenDataSize = attentionWorkerNum × microBatchNum × BS × (K+shared) × HS × bytesPerElem`
  - `infoTableLastDim`：FFN侧token信息表最后一维长度，即`ffnTokenInfoTableShape`的最后一维，等于`9 + BS × expertNumPerToken`（`expertNumPerToken = K + sharedExpertNum`；前9个int32为8个ready flag和1个layer ID，其余为每个token按专家存放的信息表项，每项4B）。
  - `bytesPerElem`：token数据每个元素的传输字节数，由quantMode决定：非量化模式（quantMode=0）为2B（FP16/BF16按原始精度传输）；量化模式（quantMode=2~7，含INT8/FP8/FP4）为1B，其中FP4模式下2个元素打包为1B，`HS`为按打包折算后的字节数。

`get_buffer_for_attention_to_ffn`自动计算`ccl_buffer_size`。同时省略`window_addr`和`window_size`时，框架自动计算容量并分配、注册本卡Attention接收窗口。自定义窗口时，两个参数须成对提供。

Attention接收窗口须满足`window_size >= dataOffset + returnDataSize`。以下大小和偏移量的单位均为字节，`world_size`对应`worldSize`。

- `mask_bytes = AlignUp(microBatchNum × world_size, 4)`。每个微批次的每个rank占1字节，整张mask表仅在末尾补齐至4字节边界。
- `flagSize = microBatchNum × world_size × 8 × 4`。完成标志区从偏移`mask_bytes`处开始，形状为`[microBatchNum, world_size, 8]`，元素类型为int32。
- `dataOffset = mask_bytes + AlignUp(flagSize, 512)`。
- `returnDataSize = microBatchNum × BS × expertNumPerToken × H × 2`。回传数据按实际隐藏维度`H`紧凑存放。

- MX/MX_CLIP量化约束：
  - MX模式（quantMode 3/4/5）及MX_CLIP模式（quantMode 6/7）不支持传入scales参数。
  - FP4输出（quantMode=5）时H维度需为偶数。
  - MX_CLIP模式（quantMode 6/7）仅支持FP8输出（E5M2/E4M3），不支持FP4。

- 专家部署约束：每行须满足`M ≥ 1 + 2 × rankCnt`；所有会命中的专家（含启用的共享专家）须有有效部署且`rankCnt > 0`，不能通过`rankCnt=0`跳过路由。
  对本层该专家的部署记录，选择第`sessionId % rankCnt`对`(toRankId, localExpId)`（从0计）。

- 参数说明里shape格式说明：
    - `X`：表示micro batch sequence size（token组数），当前版本只支持`X` = 1。
    - `microBatchNum`：表示通信窗口布局中的micro batch数量，即`ffnTokenDataShape`第1维（与`ffnTokenInfoTableShape`第1维、`attnTokenInfoTableShape`第0维相等），取值范围为[1, 3]；运行时`microBatchId`取值需位于`[0, microBatchNum)`内。
    - `BS`：表示batch sequence size（本卡最终输出的token数量）取值范围为0 < `BS` ≤ 512。
    - `K`：表示选取topK个专家，取值范围为0 < `K` ≤ 16且满足0 < `K` ≤ moeExpertNum。
    - `H`：表示hidden size（隐藏层大小），取值范围为1024 ≤ `H` ≤ 8192。
    - `HS`：`ffnTokenDataShape[4]`，须满足[通信槽位的容量约束](./docs/torchapi_attention_to_ffn.md#约束说明)。远端槽位步长为`HS × bytesPerElem`字节，仅本地发送暂存行按32字节向上对齐。
    - `L`：表示模型层数，取值范围为[1, 43]，且运行时`LayerId`取值需小于`L`。
    - `M`：表示expertRankTable最后一维的长度，具体体现为部署在FFN节点上数量最多的专家部署信息列表的长度，取值范围为0 < `M` ≤ 2049（每行布局为`[rankCnt, (toRankId, localExpId) × rankCnt]`，rankCnt不超过worldSize）。
    - `moeExpertNum`：表示MoE专家数量，取值范围为0 < `moeExpertNum` ≤ 1024。

- 通信域使用约束：
    - AttentionToFFN算子的通信域中不允许有其他算子。

## 调用说明

| 调用方式  | 样例代码                                  | 说明                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| PyTorch接口调用 | - | 通过[attention_to_ffn](../../mc2/attention_to_ffn_v2/docs/torchapi_attention_to_ffn.md)PyTorch接口方式调用attention_to_ffn_v2算子。 |
