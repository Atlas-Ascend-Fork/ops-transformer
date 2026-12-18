# aclnnBandwidthTest

本接口使用调用方已创建的通信 `context` 和注册窗口大小 `cclBufferSize`，
支持 MTE、URMA 及其有效模式组合。接口不创建、替换或释放 context；
调用方必须保持 context、注册窗口及通信资源存活，直到异步执行和所有图重放完成。
context 的构建方式见 [README 使用说明](../README.md)：
普通模式（mte/urma）经 `Mc2Context::GetMc2ContextTensor` 创建，共享 URMA 使用独立 context
（测试工具内置的纯 C++ 共享 Jetty 构建器）。

本版第一段新增 `context`、`cclBufferSize`、`batchTokens`、`drainThreshold`、`peersPerJetty`，
改变了公开接口的二进制签名。调用方与算子包必须同步重新编译安装，不能混用旧版 `.so`。

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term>                       |    √     |

## 功能说明

- 接口功能：实现MOE（Mixture of Experts）场景下的`AlltoAll Dispatch`通信带宽测试。该算子用于测试NPU设备间的通信带宽性能，每个rank根据`dst_rank_id`将token发送到对应的目标rank，实现数据的分布式分发。

    执行流程（mode=0 完整流程）：
    1. SendToMoeExpert：根据`dst_rank_id`将token写入目标rank的通信窗口
    2. SetStatus：统计发送到各rank的token数量，写入状态区通知对端
    3. WaitDispatch：等待所有rank完成数据发送并写入状态
    4. LocalWindowCopy：从本地窗口读取接收到的数据，拷贝到输出tensor

    mode=1 执行发送、通知和等待，不回收输出；mode=2 直接读取注册窗口进行打流。
    mode=3/4 使用共享 URMA Jetty，详细行为见 [README 使用说明](../README.md)。
    mode=5 为RTT时延测量：MTE测DataCopy到MTE3结束，URMA测WriteNbi到Drain结束，结果写入y前12字节。

- 计算公式：

    ```
    y = AlltoAllV(x, dst_rank_id)
    receiveCnt = 统计从各rank接收的token数量
    ```

    其中：
    - 每个token根据`dst_rank_id`指定的目标rank进行分发
    - 数据通过HCCL通信窗口在rank间传输
    - `receiveCnt`记录从每个rank接收到的token数量

## 函数原型

每个算子分为两段式接口，必须先调用 "aclnnBandwidthTestGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnBandwidthTest"接口执行计算。

```cpp
aclnnStatus aclnnBandwidthTestGetWorkspaceSize(
    const aclTensor* context,
    const aclTensor* x,
    const aclTensor* dstRankId,
    char*            group,
    char*            group,
    int64_t          worldSize,
    int64_t          maxBs,
    int64_t          mode,
    int64_t          cclBufferSize,
    char*            commAlg,
    int64_t          aivNum,
    int64_t          batchTokens,
    bool             sharedJetty,
    int64_t          sharedJettyNum,
    int64_t          drainThreshold,
    int64_t          peersPerJetty,
    aclTensor*       y,
    aclTensor*       receiveCnt,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnBandwidthTest(
    void            *workspace,
    uint64_t        workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream     stream)
```

## aclnnBandwidthTestGetWorkspaceSize

- **参数说明**

    <table style="undefined;table-layout: fixed; width: 1200px"> <colgroup>
    <col style="width: 120px">
    <col style="width: 100px">
    <col style="width: 200px">
    <col style="width: 280px">
    <col style="width: 150px">
    <col style="width: 80px">
    <col style="width: 150px">
    <col style="width: 120px">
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
    <td>context</td>
    <td>输入</td>
    <td>调用方创建并持有的通信上下文。</td>
    <td>必须与group、commAlg及共享Jetty配置一致，存活到执行和图重放完成。</td>
    <td>INT32</td>
    <td>ND</td>
    <td>1维，至少4100个元素，使用对应context manager生成的完整布局。</td>
    <td>-</td>
    </tr>
    <tr>
    <td>x</td>
    <td>输入</td>
    <td>本卡发送的token数据。</td>
    <td>要求为2D Tensor。</td>
    <td>FLOAT16 / BF16</td>
    <td>ND</td>
    <td><code>(BS, H)</code>（BS=batch size，H=hidden size）</td>
    <td>-</td>
    </tr>
    <tr>
    <td>dstRankId</td>
    <td>输入</td>
    <td>每个token的目标rank索引。</td>
    <td>要求为1D Tensor。每个元素表示对应token要发送到哪个rank。</td>
    <td>INT32</td>
    <td>ND</td>
    <td><code>(BS,)</code></td>
    <td>-</td>
    </tr>
    <tr>
    <td>group</td>
    <td>输入</td>
    <td>通信域名称。</td>
    <td>字符串长度范围为<code>[1, 128)</code>。</td>
    <td>STRING</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>worldSize</td>
    <td>输入</td>
    <td>通信域大小（rank总数）。</td>
    <td>取值范围<code>[1, 1024]</code>。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>maxBs</td>
    <td>输入</td>
    <td>最大batch size大小。</td>
    <td>等于输入BS，且<code>maxBs * worldSize &lt;= INT32_MAX</code>。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>mode</td>
    <td>输入</td>
    <td>执行模式。</td>
    <td>0/1为业务模式；2为Win打流；3/4为共享URMA模式；5为RTT时延测量（MTE：DataCopy到MTE3结束；URMA：WriteNbi到Drain结束）。MTE仅支持0/1/5，Win打流与共享模式要求URMA，mode 5要求worldSize&gt;1且不支持共享Jetty。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>cclBufferSize</td>
    <td>输入</td>
    <td>context注册的通信窗口大小，单位字节。</td>
    <td>必须大于0且与实际窗口一致；tiling校验容量。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>commAlg</td>
    <td>输入</td>
    <td>通信算法。</td>
    <td>空字符串或mte、urma，必须与context一致。</td>
    <td>STRING</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>aivNum</td>
    <td>输入</td>
    <td>AIV核数量。</td>
    <td>可选参数，默认为-1（自动获取）。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>batchTokens</td>
    <td>输入</td>
    <td>每批token/WQE数量。</td>
    <td>非负，0为自动选择；MTE必须为0，mode 3忽略该值并按UB容量选择。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>sharedJetty</td>
    <td>输入</td>
    <td>是否启用共享Jetty。</td>
    <td>仅在commAlg为urma时生效。</td>
    <td>BOOL</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>sharedJettyNum</td>
    <td>输入</td>
    <td>共享Jetty数量。</td>
    <td>取值范围由tiling校验：不超过56且不大于所选AIV核数。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>drainThreshold</td>
    <td>输入</td>
    <td>每次Drain前最多提交的WQE数量。</td>
    <td>范围<code>[1, UINT32_MAX]</code>，并满足实际SQ/CQ容量。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>peersPerJetty</td>
    <td>输入</td>
    <td>每个共享Jetty轮转的远端数量。</td>
    <td>仅共享URMA mode 3允许非零，范围<code>[1, worldSize)</code>；0表示所有远端。</td>
    <td>INT64</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>y</td>
    <td>输出</td>
    <td>输出的token数据；mode 5时前12字节复用为RTT结果（[0..1]为uint64原始cycle数，[2]为单次写入字节数）。</td>
    <td>要求为2D Tensor。数据类型与输入x一致。</td>
    <td>FLOAT16 / BF16</td>
    <td>ND</td>
    <td><code>(maxBs * worldSize, H)</code>，mode 0的有效行数为receiveCnt之和；mode 5要求<code>H * dtypeSize &gt;= 16</code>字节。</td>
    <td>√</td>
    </tr>
    <tr>
    <td>receiveCnt</td>
    <td>输出</td>
    <td>从各rank接收的token数量。</td>
    <td>要求为1D Tensor。</td>
    <td>INT32</td>
    <td>ND</td>
    <td><code>(worldSize,)</code></td>
    <td>√</td>
    </tr>
    <tr>
    <td>workspaceSize</td>
    <td>输出</td>
    <td>返回Device侧需申请的workspace大小。</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    <tr>
    <td>executor</td>
    <td>输出</td>
    <td>返回包含算子计算流程的op执行器。</td>
    <td>-</td>
    <td>aclOpExecutor*</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    <td>-</td>
    </tr>
    </tbody>
    </table>

- **返回值**

    aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

    第一段接口完成入参校验，出现以下场景时报错：

    <table style="undefined;table-layout: fixed; width: 800px"><colgroup>
    <col style="width: 200px">
    <col style="width: 100px">
    <col style="width: 500px">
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
    <td>必选Tensor、workspaceSize或executor为空，或group为空/长度非法。</td>
    </tr>
    <tr>
    <td>ACLNN_ERR_PARAM_INVALID</td>
    <td>161002</td>
    <td>worldSize、maxBs、mode或cclBufferSize非法，或数据类型不受支持。</td>
    </tr>
    <tr>
    <td rowspan="2">ACLNN_ERR_INNER_TILING_ERROR</td>
    <td rowspan="2">561002</td>
    <td>输入和输出的shape不在支持的范围内。</td>
    </tr>
    <tr>
        <td>参数的取值不在支持的范围内（如worldSize、maxBs、mode等）。</td>
    </tr>
    </tbody>
    </table>

## aclnnBandwidthTest

- **参数说明**

    <table style="undefined;table-layout: fixed; width: 800px"><colgroup>
    <col style="width: 150px">
    <col style="width: 100px">
    <col style="width: 550px">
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
    <td>在Device侧申请的workspace大小，由第一段接口<code>aclnnBandwidthTestGetWorkspaceSize</code>获取。</td>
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

    返回aclnnStatus状态码，具体参见[aclnn返回码](../../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- **确定性计算**：
  - aclnnBandwidthTest默认确定性实现。

- **驱动约束**：
  - 算子通信域各节点的驱动版本应当相同。

- **Shape变量约束**：

    | 变量         | 定义与取值范围                                                                 |
    | :----------- | :----------------------------------------------------------------------------- |
    | worldSize    | 表示通信域中rank总数，取值范围<code>[1, 1024]</code>。                         |

- **数据类型约束**：
    - 输入`x`和输出`y`的数据类型必须为FLOAT16或BF16，且x与y须为同一数据类型。
    - 输入`context`的数据类型必须为INT32，布局须与对应通信实现匹配。
    - 输入`dstRankId`的数据类型必须为INT32。
    - 输出`receiveCnt`的数据类型必须为INT32。

- **参数约束**：
    - `dstRankId`中每个元素的取值范围必须为<code>[0, worldSize)</code>。
    - `mode`取值为0/1/2/3/4/5；MTE仅支持0/1/5，2/3/4要求URMA，其中3/4要求共享URMA；mode 5要求`worldSize > 1`且不支持共享URMA，MTE的mode 5仅限同一UB内存域（同一超节点内可跨机）。
    - `bs == maxBs`，hidden是16的倍数且小于32768。
    - `group`字符串长度必须小于128。

- **窗口容量约束**：
    - `cclBufferSize`为调用方实际注册的完整窗口字节数，本接口不根据环境变量重新申请窗口。
    - mode 0/1至少需要<code>1 MiB + 2 * (worldSize + 1) * maxBs * align_up(H * 2, 512)</code>。
    - mode 2/3/4至少需要<code>1 MiB + 2 * maxBs * H * 2</code>。
    - 共享 Jetty 的调用方通常使用`2 * HCCL_BUFFSIZE` MiB创建注册窗口。

- **通信域使用约束**：
    - MTE要求所有rank处于同一UB内存域；URMA须由调用方按对应拓扑建立context和channel。

- **其他约束**：
    - 公式中的"×"表示乘法。
