# aclnnRecurrentKda

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T12:56:09.515Z -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: aclnnRecurrentKda is the recurrent implementation of the linear attention forward computation API based on the Gated Delta Rule, designed for short-sequence use cases such as decode / MTP (Multi-Token Prediction). The API advances the recurrent state $S_t$ token by token, supports variable-length inputs (with `cuSeqlensOptional`) and MTP slot reuse (with `ssmStateIndicesOptional` and `numAcceptedTokensOptional`; multiple tokens of the same sequence may reuse one state slot, a sequence may reuse its own slots across calls, and different sequences must not share a state slot), and optionally performs numerical stabilization in the kernel, such as interpreting `gate` as raw gate, applying L2 normalization to q/k, and applying sigmoid to beta.
- Formula:

  Assume the internal state matrix participates in the computation in the `[V_dim, K_dim]` layout. When `useQkL2normInKernel=true`, the operator first applies L2 normalization to each token's $q_t$ and $k_t$; then only $q_t$ is multiplied by the scaling factor `scale`, yielding $\bar q_t$, $\bar k_t$.

  When `useGateInKernel=false`, the input `gate` is already the step log gate, i.e. $\ell_t=gate_t$. When `useGateInKernel=true`, let $x_t=gate_t+dtBias$ (no bias is added when `dtBiasOptional` is not passed) and $a=\exp(A_{\log})$. Then:

  $$
  \ell_t =
  \begin{cases}
  lowerBound\cdot\sigma(a x_t), & safeGate=true \\
  -a\cdot\operatorname{softplus}(x_t), & safeGate=false
  \end{cases},
  \qquad
  d_t=\exp(\ell_t)
  $$

  The effective value of beta is:

  $$
  \bar\beta_t =
  \begin{cases}
  \beta_t, & useBetaSigmoidInKernel=false \\
  \sigma(\beta_t), & useBetaSigmoidInKernel=true,\ allowNegEigval=false \\
  2\sigma(\beta_t), & useBetaSigmoidInKernel=true,\ allowNegEigval=true
  \end{cases}
  $$

  The recurrent update of each token is:

  $$
  \begin{aligned}
  \bar S_t &= S_{t-1}\odot d_t \\
  \Delta_t &= \bar\beta_t\left(v_t-\bar S_t\bar k_t\right) \\
  S_t &= \bar S_t+\Delta_t\bar k_t^T \\
  o_t &= S_t\bar q_t
  \end{aligned}
  $$

  where $S_{t-1},S_t \in R^{V_{dim}\times K_{dim}}$, $q_t,k_t\in R^{K_{dim}}$, $v_t,o_t\in R^{V_{dim}}$. $d_t$ is broadcast along the K dimension of the state matrix. Multiple value heads can share the same query/key head, and $H_v$ must be divisible by $H_k$.

- Symbol Description

  | Symbol      | Meaning |
  | ----------- | ----------- |
  | B           | Batch Size, the batch size of input samples. |
  | T           | Token Capacity, B*T in BSND and the first input dimension in TND; the number of valid tokens can be less than T. |
  | H_k         | Number of Query/Key heads. |
  | H_v         | Number of Value/Gate heads (H_v must be divisible by H_k). |
  | K_dim       | Dimension of each Key head. |
  | V_dim       | Dimension of each Value head. |
  | seq_num     | Number of logical sequences. When `cuSeqlensOptional` is passed, it equals its length minus 1. When it is not passed, it equals `B` in the BSND layout and `1` in the TND layout. |
  | scale       | Scaling coefficient, usually K_dim**-0.5. |
  | gate        | gate tensor. When `useGateInKernel=true`, it is the raw gate input, which is converted to the step log gate $\ell_t$ inside the operator; when `useGateInKernel=false`, it is the step log gate precomputed externally. |
  | $d_t$       | Recurrent decay coefficient, $d_t=\exp(\ell_t)$, broadcast along the K dimension of the state matrix. |
  | A_log       | Raw gate branch parameter. The operator uses $\exp(A_{\log})$ in the gate computation. |
  | dtBias      | Raw gate bias. |
  | beta        | Delta update coefficient. |
  | $S_t$       | Recurrent state matrix, stored as `[state_capacity, H_v, V_dim, K_dim]` in the `stateVFirst=True` layout, and as `[state_capacity, H_v, K_dim, V_dim]` in the `stateVFirst=False` layout. |
  | $\bar S_t$  | Decayed state, $\bar S_t=S_{t-1}\odot d_t$. |
  | $\Delta_t$  | Delta update amount, $\Delta_t=\bar\beta_t(v_t-\bar S_t\bar k_t)$. |

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First, call the "aclnnRecurrentKdaGetWorkspaceSize" API to obtain the workspace size required for the computation and the executor that contains the operator computation process. Then, call the "aclnnRecurrentKda" API to perform the computation.

```Cpp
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

```Cpp
aclnnStatus aclnnRecurrentKda(
    void             *workspace,
    uint64_t          workspaceSize,
    aclOpExecutor    *executor,
    aclrtStream       stream)
```

## aclnnRecurrentKdaGetWorkspaceSize

- **Parameters:**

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
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>query (aclTensor)</td>
      <td>Input</td>
      <td>Query tensor.</td>
      <td>With layout BSND: [B,T,H_k,K_dim] or TND: [T,H_k,K_dim].</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>[B,T,H_k,K_dim] or [T,H_k,K_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>key (aclTensor)</td>
      <td>Input</td>
      <td>Key tensor.</td>
      <td>Same shape and data type as query.</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>[B,T,H_k,K_dim] or [T,H_k,K_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>value (aclTensor)</td>
      <td>Input</td>
      <td>Value tensor.</td>
      <td>Depending on layout: BSND: [B,T,H_v,V_dim] or TND: [T,H_v,V_dim].</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>[B,T,H_v,V_dim] or [T,H_v,V_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gate (aclTensor)</td>
      <td>Input</td>
      <td>Precomputed step log gate or raw gate.</td>
      <td>Layout is BSND: [B,T,H_v,K_dim] or TND: [T,H_v,K_dim].</td>
      <td>FLOAT, BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>[B,T,H_v,K_dim] or [T,H_v,K_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beta (aclTensor)</td>
      <td>Input</td>
      <td>Delta update coefficient.</td>
      <td>BSND: [B,T,H_v] or TND: [T,H_v]</td>
      <td>FLOAT, BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>[B,T,H_v] or [T,H_v]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>initialStateRef (aclTensor)</td>
      <td>Input/Output</td>
      <td>Initial state or state pool.</td>
      <td>Shape: [state_capacity,H_v,V_dim,K_dim] when stateVFirst=true; Shape: [state_capacity,H_v,K_dim,V_dim] when stateVFirst=false. state_capacity must be equal to seq_num when ssmStateIndicesOptional is not passed.</td>
      <td>BFLOAT16, FLOAT</td>
      <td>ND</td>
      <td>[state_capacity,H_v,V_dim,K_dim] or [state_capacity,H_v,K_dim,V_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>cuSeqlensOptional (aclTensor)</td>
      <td>Input</td>
      <td>Cumulative token offset of variable-length sequences.</td>
      <td>Optional; a device-side 1-D Tensor, Shape: [seq_num+1], with a length of at least 2.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
      <td>[seq_num+1]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>ssmStateIndicesOptional (aclTensor)</td>
      <td>Input</td>
      <td>Index of the state slot corresponding to each token.</td>
      <td>Optional; supports a packed 1-D shape [>=T] or a speculative 2-D shape [seq_num,max_step], and numAcceptedTokensOptional can be omitted.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
      <td>[>=T] or [seq_num,max_step]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>aLogOptional (aclTensor)</td>
      <td>Input</td>
      <td>A_log parameter.</td>
      <td>Required when useGateInKernel=True; Shape: [H_v].</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[H_v]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dtBiasOptional (aclTensor)</td>
      <td>Input</td>
      <td>Raw gate bias.</td>
      <td>Shape: [H_v*K_dim] or [H_v,K_dim].</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>[H_v*K_dim] or [H_v,K_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>numAcceptedTokensOptional (aclTensor)</td>
      <td>Input</td>
      <td>Number of accepted tokens for each sequence.</td>
      <td>Optional; if passed, ssmStateIndicesOptional must also be passed; Shape: [seq_num], each value must be in [1,seq_len] of the corresponding sequence and selects the initial State slot.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
      <td>[seq_num]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>layout (char)</td>
      <td>Input</td>
      <td>Data Layout format of query, key, and value.</td>
      <td>Enum values: BSND | TND.</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scale (double)</td>
      <td>Input</td>
      <td>Scaling factor.</td>
      <td>Multiplied to query, usually K_dim**-0.5.</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputFinalState (bool)</td>
      <td>Input</td>
      <td>Whether to output a valid final state.</td>
      <td>When true, finalState returns a valid final state; whether it is updated in place is determined by inplaceFinalState.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>inplaceFinalState (bool)</td>
      <td>Input</td>
      <td>Whether the state is updated in place.</td>
      <td>If true, the final state is written back to initialStateRef; if false, initialStateRef is not updated.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>useQkL2normInKernel (bool)</td>
      <td>Input</td>
      <td>Whether to perform L2 normalization on q/k.</td>
      <td>-</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>useGateInKernel (bool)</td>
      <td>Input</td>
      <td>Whether to interpret gate as a raw gate.</td>
      <td>If true, aLogOptional is required.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>useBetaSigmoidInKernel (bool)</td>
      <td>Input</td>
      <td>Whether to compute sigmoid(beta) in the kernel.</td>
      <td>-</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>allowNegEigval (bool)</td>
      <td>Input</td>
      <td>Whether to multiply by 2 after beta sigmoid when useBetaSigmoidInKernel is true. This parameter does not affect the result when it is false.</td>
      <td>-</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>safeGate (bool)</td>
      <td>Input</td>
      <td>Switch for the safe branch of the raw gate.</td>
      <td>Used together with useGateInKernel.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>lowerBound (double)</td>
      <td>Input</td>
      <td>Lower bound of the safe gate.</td>
      <td>Effective when safeGate=True. Value range: [-5,0).</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>stateVFirst (bool)</td>
      <td>Input</td>
      <td>State layout flag.</td>
      <td>Supports true ([state_capacity,H_v,V_dim,K_dim]) / false ([state_capacity,H_v,K_dim,V_dim]); defaults to false.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>attnOut (aclTensor)</td>
      <td>Output</td>
      <td>Recurrent KDA output.</td>
      <td>Same shape as value.</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>[B,T,H_v,V_dim] or [T,H_v,V_dim]</td>
      <td>×</td>
    </tr>
    <tr>
      <td>finalState (aclTensor)</td>
      <td>Output</td>
      <td>Final state.</td>
      <td>The shape and data type must be the same as those of initialStateRef; the content is valid when outputFinalState=true.</td>
      <td>BFLOAT16, FLOAT</td>
      <td>ND</td>
      <td>[state_capacity,H_v,V_dim,K_dim] or [state_capacity,H_v,K_dim,V_dim]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>
- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
    <col style="width: 319px">
    <col style="width: 144px">
    <col style="width: 671px">
    </colgroup>
        <thead>
            <th>Return Value</th>
            <th>Error Code</th>
            <th>Description</th>
        </thead>
        <tbody>
            <tr>
                <td>ACLNN_ERR_PARAM_NULLPTR</td>
                <td>161001</td>
                <td>If a passed parameter is a required input, output, or required attribute and is a null pointer, 161001 is returned.</td>
            </tr>
            <tr>
                <td rowspan="20">ACLNN_ERR_PARAM_INVALID</td>
                <td rowspan="20">161002</td>
            </tr>
            <tr><td>query/key/value dtype is not {BFLOAT16}.</td></tr>
            <tr><td>gate/beta dtype is not in {FLOAT, BFLOAT16, FLOAT16}.</td></tr>
            <tr><td>initialState/finalState dtype is not in {BFLOAT16, FLOAT}, or the two are inconsistent.</td></tr>
            <tr><td>cuSeqlensOptional/ssmStateIndicesOptional/numAcceptedTokensOptional dtype is not in {INT32, INT64}.</td></tr>
            <tr><td>The dtype of aLogOptional/dtBiasOptional is not FLOAT.</td></tr>
            <tr><td>layout is a null pointer, is not in the {BSND, TND} set, or does not match rank.</td></tr>
            <tr><td>K_dim is not equal to 128; V_dim is not in {128, 256}.</td></tr>
            <tr><td>H_v is not divisible by H_k.</td></tr>
            <tr><td>The shapes of query/key are inconsistent, or the shape relationships of query/key/value/gate/beta do not meet the requirements of the corresponding layout.</td></tr>
            <tr><td>cuSeqlensOptional is not a one-dimensional tensor, or its length is less than 2.</td></tr>
            <tr><td>The shapes of initialState/finalState do not match stateVFirst; state_capacity is not equal to seq_num when ssmStateIndicesOptional is not passed.</td></tr>
            <tr><td>ssmStateIndicesOptional is neither a one-dimensional tensor whose length is greater than or equal to token capacity, nor a two-dimensional tensor of shape [seq_num,max_step].</td></tr>
            <tr><td>The length of numAcceptedTokensOptional is not equal to seq_num.</td></tr>
            <tr><td>aLogOptional is null when useGateInKernel=true.</td></tr>
            <tr><td>aLogOptional/dtBiasOptional is passed or safeGate=true is set when useGateInKernel=false.</td></tr>
            <tr><td>The shape of aLogOptional is not [H_v].</td></tr>
            <tr><td>The shape of dtBiasOptional is not [H_v*K_dim] or [H_v,K_dim].</td></tr>
            <tr><td>lowerBound is not in [-5,0) when safeGate=true.</td></tr>
            <tr><td>numAcceptedTokensOptional is not provided together with ssmStateIndicesOptional.</td></tr>
        </tbody>
    </table>

## aclnnRecurrentKda

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Size of the workspace allocated on the Device side, obtained by the first-phase API aclnnRecurrentKdaGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>
- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation: subject to the input constraints, including that different sequences reference non-overlapping state slots, aclnnRecurrentKda defaults to a deterministic implementation.
- Dense and variable-length sequences are processed recurrently in fixed-size token windows.
- The data types of query, key, and value must be the same, and only BFLOAT16 is supported; out has the same dtype as value.
- gate and beta support FLOAT, BFLOAT16, and FLOAT16 (internally converted to FLOAT for computation).
- initialState and finalState must be of the same data type, either BFLOAT16 or FLOAT; out has the same dtype as value. finalState must be provided, and its content is valid only when outputFinalState=true.
- cuSeqlensOptional, ssmStateIndicesOptional, and numAcceptedTokensOptional support INT32 or INT64, and are read by the kernel based on the actual dtype.
- aLogOptional and dtBiasOptional must be FLOAT.
- layout supports only BSND and TND (uppercase required).
- K_dim supports only 128, and V_dim supports only 128 or 256.
- H_k and H_v must be positive integers, neither of which exceeds 256 (1 ≤ H_k, H_v ≤ 256), and H_v % H_k = 0 (i.e., H_v is divisible by H_k).
- stateVFirst supports true and false (defaults to false): if true, the shapes of initialState and finalState must be `[state_capacity, H_v, V_dim, K_dim]`; if false, they must be `[state_capacity, H_v, K_dim, V_dim]`. If ssmStateIndicesOptional is not passed, state_capacity must be equal to the number of logical sequences; if it is passed, state_capacity can differ from seq_num, and valid slots are selected by indices.
- The first element of cuSeqlensOptional must be 0, and each offset must be non-decreasing and must not exceed the input token capacity. The last element can be less than the token capacity. In this case, the padding tail output is not guaranteed to be valid and the state is not updated. This domain is validated by the kernel; a violation returns a failure status instead of silently reporting success.
- ssmStateIndicesOptional supports a 1D tensor whose length is greater than or equal to the token capacity, or a 2D tensor with the shape of [seq_num,max_step]; in the 2D form, max_step must cover the length of each actual sequence, and each index must be in [0,state_capacity). numAcceptedTokensOptional must be a 1D tensor with a length equal to seq_num, and each value must be in [1,seq_len] of the corresponding sequence; it depends on ssmStateIndicesOptional, but ssmStateIndicesOptional can be provided alone.
- Within one call, the state slots referenced by different sequences must be mutually disjoint; multiple tokens of the same sequence may reuse one slot, and a sequence may reuse its own slots across calls. If this constraint is violated, the write-back order is unspecified and the finalState content is indeterminate.
- aLogOptional is required when useGateInKernel=true; when useGateInKernel=false, an error is reported if aLogOptional or dtBiasOptional is passed in or safeGate=true is set.
- The shape of aLogOptional must be [H_v]; the shape of dtBiasOptional must be [H_v*K_dim] or [H_v,K_dim].
- When safeGate=true, lowerBound must be in the range [-5, 0).
- When inplaceFinalState=true, the final state is written back to initialState; when outputFinalState=true, finalState returns a valid final state. The two switches can be combined independently.
- When inplaceFinalState=false, only the slots that this call actually references in finalState hold valid content; the remaining slots are not guaranteed and must not be relied on.
- query/key/value/gate/beta and the optional metadata tensors support non-contiguous formats, and the API internally calls Contiguous for processing. initialState/finalState directly support non-contiguous views, but the internal 2D state matrix must be dense: stride[3]=1 and stride[2]=shape[3]; the outer strides of slot/head must not cause overlapping address ranges.

## Example

The following sample code is for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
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
