# aclnnRecurrentKda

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

- 接口功能：aclnnRecurrentKda是基于Gated Delta Rule的线性注意力前向计算接口的递归（recurrent）实现，面向decode / MTP（Multi-Token Prediction）短序列场景。该接口按token逐步推进递归状态 $S_t$，支持变长输入（配合 `cuSeqlensOptional`）、MTP槽位复用（配合 `ssmStateIndicesOptional` 与 `numAcceptedTokensOptional`；同一序列内多个token可复用同一状态槽，跨调用可复用序列自身的槽位，不同序列不得共享同一状态槽），并可选在kernel内将 `gate` 解释为raw gate、对q/k做L2 normalize、对beta做sigmoid等数值稳定处理。
- 计算公式：

  设内部状态矩阵按 `[V_dim, K_dim]` 参与计算。`useQkL2normInKernel=true` 时，算子先对每个token的 $q_t$、$k_t$ 做L2 normalize；随后仅对 $q_t$ 乘缩放系数 `scale`，得到 $\bar q_t$、$\bar k_t$。

  当 `useGateInKernel=false` 时，输入 `gate` 已经是step log gate，即 $\ell_t=gate_t$。当 `useGateInKernel=true` 时，令 $x_t=gate_t+dtBias$（未传 `dtBiasOptional` 时不加偏置）、$a=\exp(A_{\log})$，则：

  $$
  \ell_t =
  \begin{cases}
  lowerBound\cdot\sigma(a x_t), & safeGate=true \\
  -a\cdot\operatorname{softplus}(x_t), & safeGate=false
  \end{cases},
  \qquad
  d_t=\exp(\ell_t)
  $$

  beta的有效值为：

  $$
  \bar\beta_t =
  \begin{cases}
  \beta_t, & useBetaSigmoidInKernel=false \\
  \sigma(\beta_t), & useBetaSigmoidInKernel=true,\ allowNegEigval=false \\
  2\sigma(\beta_t), & useBetaSigmoidInKernel=true,\ allowNegEigval=true
  \end{cases}
  $$

  每个token的递归更新为：

  $$
  \begin{aligned}
  \bar S_t &= S_{t-1}\odot d_t \\
  \Delta_t &= \bar\beta_t\left(v_t-\bar S_t\bar k_t\right) \\
  S_t &= \bar S_t+\Delta_t\bar k_t^T \\
  o_t &= S_t\bar q_t
  \end{aligned}
  $$

  其中，$S_{t-1},S_t \in R^{V_{dim}\times K_{dim}}$，$q_t,k_t\in R^{K_{dim}}$，$v_t,o_t\in R^{V_{dim}}$。$d_t$ 沿状态矩阵的K维广播。多个value head可以共享同一个query/key head，要求 $H_v$ 能被 $H_k$ 整除。

- 符号说明

  | 符号        | 含义                                                                               |
  | ----------- | ---------------------------------------------------------------------------------- |
  | B           | Batch Size，输入样本批量大小                                                       |
  | T           | Token Capacity，BSND为B*T，TND为输入首维；有效token数可以小于T              |
  | H_k         | Query/Key头数                                                                     |
  | H_v         | Value/Gate头数（要求H_v能被H_k整除）                                          |
  | K_dim       | Key每一个头的维度                                                                 |
  | V_dim       | Value每一个头的维度                                                               |
  | seq_num     | 逻辑序列数。传入 `cuSeqlensOptional` 时，等于其长度减1。未传入时，BSND布局下等于 `B`，TND布局下等于 `1`。 |
  | scale       | 缩放系数，通常为K_dim**-0.5                                                       |
  | gate        | gate张量。`useGateInKernel=true` 时为raw gate输入，由算子内部转换为step log gate $\ell_t$；`useGateInKernel=false` 时为外部已预计算好的step log gate |
  | $d_t$       | 递归衰减系数，$d_t=\exp(\ell_t)$，沿状态矩阵的K维广播                           |
  | A_log       | raw gate分支参数，算子使用 $\exp(A_{\log})$ 参与gate计算                      |
  | dtBias      | raw gate偏置                                                                      |
  | beta        | Delta更新系数                                                                     |
  | $S_t$       | 递归状态矩阵，按 `stateVFirst=True` 布局存储为 `[state_capacity, H_v, V_dim, K_dim]`，`stateVFirst=False` 布局存储为 `[state_capacity, H_v, K_dim, V_dim]` |
  | $\bar S_t$  | 衰减后的状态，$\bar S_t=S_{t-1}\odot d_t$                                        |
  | $\Delta_t$  | Delta更新量，$\Delta_t=\bar\beta_t(v_t-\bar S_t\bar k_t)$                    |

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/two_phase_api.md)，必须先调用“aclnnRecurrentKdaGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnRecurrentKda”接口执行计算。

```cpp
aclnnStatus aclnnRecurrentKdaGetWorkspaceSize(
    const aclTensor     *query,
    const aclTensor     *key,
    const aclTensor     *value,
    const aclTensor     *gate,
    const aclTensor     *beta,
    aclTensor           *initialStateRef,
    const aclTensor     *cuSeqlensOptional,
    const aclTensor     *ssmStateIndicesOptional,
    const aclTensor     *aLogOptional,
    const aclTensor     *dtBiasOptional,
    const aclTensor     *numAcceptedTokensOptional,
    const char          *layout,
    double               scale,
    bool                 outputFinalState,
    bool                 inplaceFinalState,
    bool                 useQkL2normInKernel,
    bool                 useGateInKernel,
    bool                 useBetaSigmoidInKernel,
    bool                 allowNegEigval,
    bool                 safeGate,
    double               lowerBound,
    bool                 stateVFirst,
    const aclTensor     *attnOut,
    const aclTensor     *finalState,
    uint64_t            *workspaceSize,
    aclOpExecutor      **executor)
```

```cpp
aclnnStatus aclnnRecurrentKda(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    aclrtStream       stream)
```

## aclnnRecurrentKdaGetWorkspaceSize

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 1494px"><colgroup>
  <col style="width: 146px">
  <col style="width: 110px">
  <col style="width: 301px">
  <col style="width: 500px">
  <col style="width: 328px">
  <col style="width: 101px">
  <col style="width: 400px">
  <col style="width: 146px">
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
      <th>非连续的Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>query（aclTensor）</td>
      <td>输入</td>
      <td>Query张量。</td>
      <td>按layout为BSND: [B,T,H_k,K_dim] 或TND: [T,H_k,K_dim]。</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>[B,T,H_k,K_dim] 或 [T,H_k,K_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>key（aclTensor）</td>
      <td>输入</td>
      <td>Key张量。</td>
      <td>与query形状相同，数据类型与query相同。</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>[B,T,H_k,K_dim] 或 [T,H_k,K_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>value（aclTensor）</td>
      <td>输入</td>
      <td>Value张量。</td>
      <td>按layout为BSND: [B,T,H_v,V_dim] 或TND: [T,H_v,V_dim]。</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>[B,T,H_v,V_dim] 或 [T,H_v,V_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gate（aclTensor）</td>
      <td>输入</td>
      <td>预计算step log gate或raw gate。</td>
      <td>按layout为BSND: [B,T,H_v,K_dim] 或TND: [T,H_v,K_dim]。</td>
      <td>FLOAT、BFLOAT16、FLOAT16</td>
      <td>ND</td>
      <td>[B,T,H_v,K_dim] 或 [T,H_v,K_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beta（aclTensor）</td>
      <td>输入</td>
      <td>Delta更新系数。</td>
      <td>按layout为BSND: [B,T,H_v] 或TND: [T,H_v]。</td>
      <td>FLOAT、BFLOAT16、FLOAT16</td>
      <td>ND</td>
      <td>[B,T,H_v] 或 [T,H_v]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>initialStateRef（aclTensor）</td>
      <td>输入/输出</td>
      <td>初始状态或state pool。</td>
      <td>stateVFirst=true时Shape: [state_capacity,H_v,V_dim,K_dim]；stateVFirst=false时Shape: [state_capacity,H_v,K_dim,V_dim]。未传ssmStateIndicesOptional时state_capacity必须等于seq_num。</td>
      <td>BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>[state_capacity,H_v,V_dim,K_dim] 或 [state_capacity,H_v,K_dim,V_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>cuSeqlensOptional（aclTensor）</td>
      <td>输入</td>
      <td>变长序列累计token offset。</td>
      <td>可选；设备侧一维Tensor，Shape: [seq_num+1]，长度至少为2。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>[seq_num+1]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>ssmStateIndicesOptional（aclTensor）</td>
      <td>输入</td>
      <td>每个token对应的state slot索引。</td>
      <td>可选；支持packed一维 [>=T] 或speculative二维 [seq_num,max_step]，可以不传numAcceptedTokensOptional。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>[>=T] 或 [seq_num,max_step]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>aLogOptional（aclTensor）</td>
      <td>输入</td>
      <td>A_log参数。</td>
      <td>useGateInKernel=True时必选；Shape: [H_v]。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[H_v]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dtBiasOptional（aclTensor）</td>
      <td>输入</td>
      <td>raw gate偏置。</td>
      <td>Shape: [H_v*K_dim] 或 [H_v,K_dim]。</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[H_v*K_dim] 或 [H_v,K_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>numAcceptedTokensOptional（aclTensor）</td>
      <td>输入</td>
      <td>每条序列已接受的token数量。</td>
      <td>可选；传入时必须同时传ssmStateIndicesOptional；Shape: [seq_num]，每个值须位于对应序列的 [1,seq_len]，用于选择初始State槽位。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
      <td>[seq_num]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>layout（char）</td>
      <td>输入</td>
      <td>query、key、value的数据Layout格式。</td>
      <td>枚举值：BSND | TND。</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale（double）</td>
      <td>输入</td>
      <td>缩放系数。</td>
      <td>乘到query上，通常为K_dim**-0.5。</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputFinalState（bool）</td>
      <td>输入</td>
      <td>是否输出有效最终状态。</td>
      <td>为true时finalState返回有效最终状态；是否原地更新由inplaceFinalState决定。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>inplaceFinalState（bool）</td>
      <td>输入</td>
      <td>状态是否原地更新。</td>
      <td>为true时最终状态写回initialStateRef；为false时initialStateRef不更新。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>useQkL2normInKernel（bool）</td>
      <td>输入</td>
      <td>是否对q/k做L2 normalize。</td>
      <td>-</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>useGateInKernel（bool）</td>
      <td>输入</td>
      <td>是否将gate解释为raw gate。</td>
      <td>为true时aLogOptional必选。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>useBetaSigmoidInKernel（bool）</td>
      <td>输入</td>
      <td>是否在kernel内计算sigmoid(beta)。</td>
      <td>-</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>allowNegEigval（bool）</td>
      <td>输入</td>
      <td>useBetaSigmoidInKernel为true时，beta sigmoid 后是否乘 2；为false时此参数不影响结果。</td>
      <td>-</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>safeGate（bool）</td>
      <td>输入</td>
      <td>raw gate的safe分支开关。</td>
      <td>与useGateInKernel配合使用。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>lowerBound（double）</td>
      <td>输入</td>
      <td>safe gate下界。</td>
      <td>safeGate=True时生效，取值范围 [-5,0)。</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>stateVFirst（bool）</td>
      <td>输入</td>
      <td>状态布局标志。</td>
      <td>支持true（[state_capacity,H_v,V_dim,K_dim]）/ false（[state_capacity,H_v,K_dim,V_dim]），默认为false。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>attnOut（aclTensor）</td>
      <td>输出</td>
      <td>Recurrent KDA输出。</td>
      <td>Shape与value相同。</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>[B,T,H_v,V_dim] 或 [T,H_v,V_dim]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>finalState（aclTensor）</td>
      <td>输出</td>
      <td>最终状态。</td>
      <td>Shape和数据类型必须与initialStateRef一致；outputFinalState=true时内容有效。</td>
      <td>BFLOAT16、FLOAT</td>
      <td>ND</td>
      <td>[state_capacity,H_v,V_dim,K_dim] 或 [state_capacity,H_v,K_dim,V_dim]</td>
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
      <td>executor（aclOpExecutor）</td>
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
- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

  第一段接口会完成入参校验，出现以下场景时报错：

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
    <col style="width: 319px">
    <col style="width: 144px">
    <col style="width: 671px">
    </colgroup>
        <thead>
            <th>返回值</th>
            <th>错误码</th>
            <th>描述</th>
        </thead>
        <tbody>
            <tr>
                <td>ACLNN_ERR_PARAM_NULLPTR</td>
                <td>161001</td>
                <td>如果传入参数是必选输入，输出或者必选属性，且是空指针，则返回161001。</td>
            </tr>
            <tr>
                <td rowspan="20">ACLNN_ERR_PARAM_INVALID</td>
                <td rowspan="20">161002</td>
            </tr>
            <tr><td>query/key/value dtype不属于 {BFLOAT16}</td></tr>
            <tr><td>gate/beta dtype不在 {FLOAT, BFLOAT16, FLOAT16} 范围内</td></tr>
            <tr><td>initialState/finalState dtype不在 {BFLOAT16, FLOAT} 范围内或两者不一致</td></tr>
            <tr><td>cuSeqlensOptional/ssmStateIndicesOptional/numAcceptedTokensOptional dtype不在 {INT32, INT64} 范围内</td></tr>
            <tr><td>aLogOptional/dtBiasOptional dtype不为FLOAT</td></tr>
            <tr><td>layout为空指针，或不在 {BSND, TND} 集合内，或与rank不匹配</td></tr>
            <tr><td>K_dim不等于128；V_dim不属于 {128, 256}</td></tr>
            <tr><td>H_v不能被H_k整除</td></tr>
            <tr><td>query/key shape不一致，或query/key/value/gate/beta的shape关系不满足对应layout要求</td></tr>
            <tr><td>cuSeqlensOptional不是一维Tensor，或长度小于2</td></tr>
            <tr><td>initialState/finalState shape与stateVFirst不匹配；未传ssmStateIndicesOptional时state_capacity不等于seq_num</td></tr>
            <tr><td>ssmStateIndicesOptional既不是长度大于等于token capacity的一维Tensor，也不是 [seq_num,max_step] 二维Tensor</td></tr>
            <tr><td>numAcceptedTokensOptional长度不等于seq_num</td></tr>
            <tr><td>useGateInKernel=true时aLogOptional为空</td></tr>
            <tr><td>useGateInKernel=false时传入了aLogOptional/dtBiasOptional或safeGate=true</td></tr>
            <tr><td>aLogOptional shape不为 [H_v]</td></tr>
            <tr><td>dtBiasOptional shape不为 [H_v*K_dim] 或 [H_v,K_dim]</td></tr>
            <tr><td>safeGate=true时lowerBound不在 [-5,0) 范围内</td></tr>
            <tr><td>numAcceptedTokensOptional未与ssmStateIndicesOptional同时提供</td></tr>
        </tbody>
    </table>

## aclnnRecurrentKda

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
      <td>在Device侧申请的workspace大小，由第一段接口aclnnRecurrentKdaGetWorkspaceSize获取。</td>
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
- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn_return_code.md)。

## 约束说明

- 确定性计算：满足包括不同序列引用的状态槽互不重叠在内的输入约束时，aclnnRecurrentKda默认确定性实现。
- dense和varlen序列按固定大小的token窗口递归计算。
- query、key、value数据类型必须保持一致，且仅支持BFLOAT16；out与value同dtype。
- gate、beta支持FLOAT、BFLOAT16、FLOAT16（接口内部会转换为FLOAT参与计算）。
- initialState与finalState数据类型必须一致，支持BFLOAT16或FLOAT；out与value同dtype。finalState必须提供，仅在outputFinalState=true时保证内容有效。
- cuSeqlensOptional、ssmStateIndicesOptional、numAcceptedTokensOptional支持INT32或INT64，kernel按实际dtype读取。
- aLogOptional、dtBiasOptional必须为FLOAT。
- layout取值仅支持BSND、TND（必须大写）。
- K_dim仅支持128，V_dim仅支持128或256。
- H_k、H_v必须为正整数且均不超过256（1 ≤ H_k,H_v ≤ 256），并且H_v % H_k = 0（即H_v能被H_k整除）。
- stateVFirst支持true和false（默认false）：为true时initialState与finalState的shape必须满足 `[state_capacity, H_v, V_dim, K_dim]`；为false时必须满足 `[state_capacity, H_v, K_dim, V_dim]`。未传ssmStateIndicesOptional时state_capacity必须等于逻辑序列数；传入后state_capacity可以与seq_num不同，由索引选择有效槽位。
- cuSeqlensOptional首元素必须为0、各offset必须非递减且不得超过输入token capacity。末元素可以小于token capacity，此时padding tail输出不保证有效且不更新state。该值域由kernel校验，违反时会返回失败状态，不会静默返回成功。
- ssmStateIndicesOptional支持长度大于等于token capacity的一维Tensor，或shape为 [seq_num,max_step] 的二维Tensor；二维形式的max_step必须覆盖每条实际序列长度，索引值必须位于 [0,state_capacity)。numAcceptedTokensOptional必须为长度等于seq_num的1D tensor，且每个值位于对应序列的 [1,seq_len]；它依赖ssmStateIndicesOptional，但ssmStateIndicesOptional可以单独提供。
- 同一次调用中，不同序列引用的状态槽集合必须互不重叠；同一序列内的多个token可复用同一槽位，跨调用可复用序列自身的槽位。违反该约束时写回顺序不保证，finalState内容不确定。
- useGateInKernel=true时aLogOptional必选；useGateInKernel=false时传入了aLogOptional、dtBiasOptional或safeGate=true均会报错。
- aLogOptional shape必须为 [H_v]；dtBiasOptional shape必须为 [H_v*K_dim] 或 [H_v,K_dim]。
- safeGate=true时lowerBound必须落在 [-5, 0) 区间内。
- inplaceFinalState=true时最终状态写回initialState；outputFinalState=true时finalState返回有效最终状态，两个开关可独立组合。
- inplaceFinalState=false时，finalState只有本次被序列引用的槽位内容有效；未被引用的槽位内容不保证，调用方不应依赖。
- query/key/value/gate/beta及可选metadata tensor支持非连续，接口内部会调用Contiguous处理。initialState/finalState直接支持非连续view，但内部二维state矩阵必须稠密：stride[3]=1、stride[2]=shape[3]，slot/head外层stride不得造成地址区间重叠。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/compile_and_run_sample.md)。

```cpp
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_recurrent_kda.h"

#define CHECK_RET(cond, returnExpr) \
    do { \
        if (!(cond)) { \
            returnExpr; \
        } \
    } while (0)

namespace {
constexpr int64_t BATCH = 1;
constexpr int64_t SEQ_LEN = 2;
constexpr int64_t KEY_HEADS = 2;
constexpr int64_t VALUE_HEADS = 4;
constexpr int64_t KEY_DIM = 128;
constexpr int64_t VALUE_DIM = 128;
constexpr int64_t PRINT_COUNT = 5;
constexpr float TOLERANCE = 1.0e-6F;

struct TensorResource {
    void* deviceAddr = nullptr;
    aclTensor* tensor = nullptr;
};

struct Resources {
    int32_t deviceId = 0;
    bool aclInitialized = false;
    bool deviceInitialized = false;
    aclrtContext context = nullptr;
    aclrtStream stream = nullptr;
    void* workspaceAddr = nullptr;
    std::vector<TensorResource> tensors;

    ~Resources()
    {
        if (stream != nullptr) {
            (void)aclrtSynchronizeStream(stream);
        }
        for (const auto& tensor : tensors) {
            if (tensor.tensor != nullptr) {
                (void)aclDestroyTensor(tensor.tensor);
            }
            if (tensor.deviceAddr != nullptr) {
                (void)aclrtFree(tensor.deviceAddr);
            }
        }
        if (workspaceAddr != nullptr) {
            (void)aclrtFree(workspaceAddr);
        }
        if (stream != nullptr) {
            (void)aclrtDestroyStream(stream);
        }
        if (context != nullptr) {
            (void)aclrtDestroyContext(context);
        }
        if (deviceInitialized) {
            (void)aclrtResetDevice(deviceId);
        }
        if (aclInitialized) {
            (void)aclFinalize();
        }
    }
};

bool CheckAcl(aclError ret, const char* operation)
{
    if (ret == ACL_SUCCESS) {
        return true;
    }
    const char* message = aclGetRecentErrMsg();
    std::printf("%s failed. ERROR: %d. %s\n", operation, ret, message == nullptr ? "" : message);
    return false;
}

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

// The example values 0, 1/16 and 1 are represented exactly by BF16.
uint16_t FloatToBfloat16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16U);
}

float Bfloat16ToFloat(uint16_t value)
{
    uint32_t bits = static_cast<uint32_t>(value) << 16U;
    float result = 0.0F;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

bool Init(Resources& resources)
{
    CHECK_RET(CheckAcl(aclInit(nullptr), "aclInit"), return false);
    resources.aclInitialized = true;
    CHECK_RET(CheckAcl(aclrtSetDevice(resources.deviceId), "aclrtSetDevice"), return false);
    resources.deviceInitialized = true;
    CHECK_RET(CheckAcl(aclrtCreateContext(&resources.context, resources.deviceId), "aclrtCreateContext"), return false);
    CHECK_RET(CheckAcl(aclrtSetCurrentContext(resources.context), "aclrtSetCurrentContext"), return false);
    CHECK_RET(CheckAcl(aclrtCreateStream(&resources.stream), "aclrtCreateStream"), return false);
    return true;
}

template <typename T>
bool CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, aclDataType dataType,
                     Resources& resources, TensorResource& result)
{
    CHECK_RET(static_cast<int64_t>(hostData.size()) == GetShapeSize(shape), return false);
    resources.tensors.emplace_back();
    auto& tensor = resources.tensors.back();
    const size_t bytes = hostData.size() * sizeof(T);
    CHECK_RET(CheckAcl(aclrtMalloc(&tensor.deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc"), return false);
    CHECK_RET(CheckAcl(aclrtMemcpy(tensor.deviceAddr, bytes, hostData.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                       "aclrtMemcpy H2D"),
              return false);
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size() - 1; i > 0; --i) {
        strides[i - 1] = strides[i] * shape[i];
    }
    tensor.tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND,
                                    shape.data(), shape.size(), tensor.deviceAddr);
    CHECK_RET(tensor.tensor != nullptr, std::printf("aclCreateTensor failed.\n"); return false);
    result = tensor;
    return true;
}

template <typename T>
bool CopyToHost(const TensorResource& tensor, std::vector<T>& result)
{
    const size_t bytes = result.size() * sizeof(T);
    return CheckAcl(aclrtMemcpy(result.data(), bytes, tensor.deviceAddr, bytes, ACL_MEMCPY_DEVICE_TO_HOST),
                    "aclrtMemcpy D2H");
}

bool CheckResults(const TensorResource& out, const TensorResource& finalState, const TensorResource& initialState)
{
    const int64_t valuesPerToken = VALUE_HEADS * VALUE_DIM;
    const int64_t stateSize = BATCH * VALUE_HEADS * VALUE_DIM * KEY_DIM;
    std::vector<uint16_t> outData(BATCH * SEQ_LEN * valuesPerToken);
    std::vector<float> finalStateData(stateSize);
    std::vector<float> initialStateData(stateSize);
    CHECK_RET(CopyToHost(out, outData), return false);
    CHECK_RET(CopyToHost(finalState, finalStateData), return false);
    CHECK_RET(CopyToHost(initialState, initialStateData), return false);

    // S0=0, k=q=1/16, v=1, gate=0, beta=1/2, scale=1.
    // S1=1/32, S2=7/128; o1=1/4, o2=7/16 for every head and value element.
    const float expectedOut[SEQ_LEN] = {0.25F, 0.4375F};
    const float expectedState = 0.0546875F;
    for (size_t i = 0; i < outData.size(); ++i) {
        const float actual = Bfloat16ToFloat(outData[i]);
        const int64_t token = (i / valuesPerToken) % SEQ_LEN;
        if (!std::isfinite(actual) || std::fabs(actual - expectedOut[token]) > TOLERANCE) {
            std::printf("out[%zu] mismatch: actual=%f, expected=%f\n", i, actual, expectedOut[token]);
            return false;
        }
    }
    for (size_t i = 0; i < finalStateData.size(); ++i) {
        if (!std::isfinite(finalStateData[i]) || !std::isfinite(initialStateData[i]) ||
            std::fabs(finalStateData[i] - expectedState) > TOLERANCE ||
            std::fabs(initialStateData[i] - expectedState) > TOLERANCE) {
            std::printf("state[%zu] mismatch: final=%f, inplace=%f, expected=%f\n", i, finalStateData[i],
                        initialStateData[i], expectedState);
            return false;
        }
    }
    for (int64_t token = 0; token < SEQ_LEN; ++token) {
        for (int64_t i = 0; i < PRINT_COUNT; ++i) {
            std::printf("out token[%ld] result[%ld] is: %f\n", token, i,
                        Bfloat16ToFloat(outData[token * valuesPerToken + i]));
        }
    }
    for (int64_t i = 0; i < PRINT_COUNT; ++i) {
        std::printf("finalState result[%ld] is: %.7f\n", i, finalStateData[i]);
    }
    std::printf("RecurrentKda example passed: out, finalState and inplace state match expected values.\n");
    return true;
}

bool RunExample(Resources& resources)
{
    // BSND: q/k [B,T,Hk,K], value/out [B,T,Hv,V], gate [B,T,Hv,K], beta [B,T,Hv].
    // stateVFirst=true: state [B,Hv,V,K]. Hv/Hk=2 demonstrates shared query/key heads.
    const std::vector<int64_t> qkShape = {BATCH, SEQ_LEN, KEY_HEADS, KEY_DIM};
    const std::vector<int64_t> valueShape = {BATCH, SEQ_LEN, VALUE_HEADS, VALUE_DIM};
    const std::vector<int64_t> gateShape = {BATCH, SEQ_LEN, VALUE_HEADS, KEY_DIM};
    const std::vector<int64_t> betaShape = {BATCH, SEQ_LEN, VALUE_HEADS};
    const std::vector<int64_t> stateShape = {BATCH, VALUE_HEADS, VALUE_DIM, KEY_DIM};
    const std::vector<uint16_t> qkData(GetShapeSize(qkShape), FloatToBfloat16(0.0625F));
    const std::vector<uint16_t> valueData(GetShapeSize(valueShape), FloatToBfloat16(1.0F));
    const std::vector<float> gateData(GetShapeSize(gateShape), 0.0F);
    const std::vector<float> betaData(GetShapeSize(betaShape), 0.5F);
    const std::vector<float> stateData(GetShapeSize(stateShape), 0.0F);
    const std::vector<uint16_t> outData(GetShapeSize(valueShape), FloatToBfloat16(0.0F));
    TensorResource query, key, value, gate, beta, initialState, out, finalState;
    CHECK_RET(CreateAclTensor(qkData, qkShape, ACL_BF16, resources, query), return false);
    CHECK_RET(CreateAclTensor(qkData, qkShape, ACL_BF16, resources, key), return false);
    CHECK_RET(CreateAclTensor(valueData, valueShape, ACL_BF16, resources, value), return false);
    CHECK_RET(CreateAclTensor(gateData, gateShape, ACL_FLOAT, resources, gate), return false);
    CHECK_RET(CreateAclTensor(betaData, betaShape, ACL_FLOAT, resources, beta), return false);
    CHECK_RET(CreateAclTensor(stateData, stateShape, ACL_FLOAT, resources, initialState), return false);
    CHECK_RET(CreateAclTensor(outData, valueShape, ACL_BF16, resources, out), return false);
    CHECK_RET(CreateAclTensor(stateData, stateShape, ACL_FLOAT, resources, finalState), return false);

    // 1. First phase: validate inputs and obtain the workspace size and executor.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    const char layout[] = "BSND";
    const double scale = 1.0;
    const bool outputFinalState = true;
    const bool inplaceFinalState = true;
    const bool useQkL2normInKernel = false;
    const bool useGateInKernel = false;
    const bool useBetaSigmoidInKernel = false;
    const bool allowNegEigval = false;
    const bool safeGate = false;
    const double lowerBound = -5.0;
    const bool stateVFirst = true;
    auto ret = aclnnRecurrentKdaGetWorkspaceSize(
        query.tensor, key.tensor, value.tensor, gate.tensor, beta.tensor, initialState.tensor, nullptr, nullptr,
        nullptr, nullptr, nullptr, layout, scale, outputFinalState, inplaceFinalState, useQkL2normInKernel,
        useGateInKernel, useBetaSigmoidInKernel, allowNegEigval, safeGate, lowerBound, stateVFirst, out.tensor,
        finalState.tensor, &workspaceSize, &executor);
    CHECK_RET(CheckAcl(ret, "aclnnRecurrentKdaGetWorkspaceSize"), return false);
    if (workspaceSize > 0) {
        CHECK_RET(CheckAcl(aclrtMalloc(&resources.workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST),
                           "allocate workspace"),
                  return false);
    }

    // 2. Second phase: launch the operator and wait for completion before reading results.
    ret = aclnnRecurrentKda(resources.workspaceAddr, workspaceSize, executor, resources.stream);
    CHECK_RET(CheckAcl(ret, "aclnnRecurrentKda"), return false);
    CHECK_RET(CheckAcl(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream"), return false);
    return CheckResults(out, finalState, initialState);
}
} // namespace

int main(int argc, char* argv[])
{
    Resources resources;
    if (argc > 2) {
        std::printf("Usage: %s [deviceId]\n", argv[0]);
        return 1;
    }
    if (argc == 2) {
        char* end = nullptr;
        errno = 0;
        const long deviceId = std::strtol(argv[1], &end, 10);
        if (errno != 0 || end == argv[1] || *end != '\0' || deviceId < 0 ||
            deviceId > std::numeric_limits<int32_t>::max()) {
            std::printf("Invalid deviceId: %s\n", argv[1]);
            return 1;
        }
        resources.deviceId = static_cast<int32_t>(deviceId);
    }
    CHECK_RET(Init(resources), return 1);
    CHECK_RET(RunExample(resources), return 1);
    return 0;
}
```
