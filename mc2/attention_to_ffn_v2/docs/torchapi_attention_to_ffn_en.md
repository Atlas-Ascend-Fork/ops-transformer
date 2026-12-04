# attention_to_ffn

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-22T13:12:07.292Z -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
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

- **Description**:

  - The attention_to_ffn operator sends token data on the Attention node to the FFN node. It is used for forward data communication when Attention and FFN are deployed separately in MoE (Mixture of Experts) use cases. Based on the expert index selected by each token and the mapping table from experts to FFN devices, the operator routes token data to the target FFN device. It supports optional quantized transmission to reduce communication bandwidth overhead.
  - This operator provides APIs such as attention_to_ffn and get_buffer_for_attention_to_ffn, which are used together.
  - get_buffer_for_attention_to_ffn: Encapsulates input parameters and creates a communication context (context). It generates information required for running the attention_to_ffn operator, such as `context` and `ccl_buffer_size`, and returns a buffer object.

- **Formula**:

  - Input:
    - $\mathbf{X} \in \mathbb{R}^{\text{X} \times \text{BS} \times \text{H}}$: Token data matrix on the Attention node, corresponding to input parameter `x`. $\text{X}$ is the micro batch sequence size, $\text{BS}$ is the batch sequence size, $\text{H}$ is the hidden dimension.
    - $\mathbf{E} \in \mathbb{Z}^{\text{X} \times \text{BS} \times \text{K}}$: Index matrix of the topK experts selected by each token, corresponding to input parameter `expert_ids`. $\text{K}$ is the quantity of experts selected by each token.
    - $\mathbf{R} \in \mathbb{Z}^{\text{L} \times (\text{moeExpertNum} + \text{sharedExpertNum}) \times \text{M}}$: Deployment mapping table from experts to FFN devices, corresponding to input parameter `expert_rank_table`. $\text{L}$ is the number of model layers, $\text{M}$ is the length of the last dimension of the mapping table.
    - $\text{sessionId}$: Id of the current Attention Worker node, corresponding to input parameter `session_id`.
    - $\text{microBatchId}$: Id of the current micro batch, corresponding to input parameter `micro_batch_id`.
    - $\text{layerId}$: Id of the current model layer, corresponding to input parameter `layer_id`.
  - Output:
    - No host-visible output. Data is sent to the target FFN device through the HCCL window, and the FFN device reads token data from its CCL window.
  - Conventions:
    - $\text{expertNumPerToken} = \text{K} + \text{sharedExpertNum}$, indicating the total number of experts (including shared experts) corresponding to each token.
    - $\text{attnWorkerNum}$: quantity of Attention Workers.
    - $\text{ffnWorkerNum}$: quantity of FFN Workers.
    - $\text{ffnStartRankId}$: starting Rank Id of FFN nodes.

- Computation description:

    **Data routing**

    For each token $\text{token}_i$ on the Attention Worker ($i \in \{0, 1, \dots, \text{BS}-1\}$), based on its selected $k$-th expert $e_{i,k} = \mathbf{E}[\text{microBatchId}, i, k]$ ($k \in \{0, \dots, \text{K}-1\}$), find the FFN device $\text{toRankId}_{i,k}$ where the expert resides through the expert-to-FFN-device mapping table $\mathbf{R}$.

    <details>
    <summary> Non-quantization scenario (quantMode=0)</summary>

    In the non-quantization scenario, token data is transmitted directly at the original precision (FP16/BF16). For each token $\text{token}_i$ and its selected $k$-th expert, write the token data $\mathbf{x}_i$ to the corresponding token data area in the CCL window of the target FFN device $\text{toRankId}_{i,k}$, and write the metadata (sessionId, microBatchId, tokenId, expertOffset, etc.) to the information table area of the FFN device.

    $$\text{sendData}_{i,k} = \mathbf{x}_i \quad \in \mathbb{R}^{1 \times \text{H}}$$

    </details>

    <details>
    <summary> PERTOKEN+INT8 quantization scenario (quantMode=2)</summary>

    In the PERTOKEN quantization scenario, a scaling factor is dynamically computed for the hidden state vector of each token. The vector is then quantized to INT8 and transmitted.

    For token $\text{token}_i$, compute its per-token scaling factor:

    $$s^{X}_i = \frac{\max(|\mathbf{X}[\text{microBatchId}, i, :]|)}{127} \in \mathbb{R}$$

    Then quantize to obtain the INT8 representation:

    $$\mathbf{q}_i = \left\lfloor \frac{\mathbf{X}[\text{microBatchId}, i, :]}{s^{X}_i} \right\rceil \quad \in \left(\mathbb{Z}_8^{\text{sym}}\right)^{1 \times \text{H}}$$

    Send the quantized data $\mathbf{q}_i$ and the scaling factor $s^{X}_i$ together to the target FFN device.

    </details>

    <details>
    <summary> MXFP quantization scenario (quantMode=3/4/5)</summary>

    In the MX (Microscaling) quantization scenario, token data is divided into groups of 32 consecutive elements. A shared exponent scaling factor (E8M0 format) is computed for each group, and the data is quantized to the target low-precision type.

    For the hidden state vector $\mathbf{x}_i \in \mathbb{R}^{1 \times \text{H}}$ of token $\text{token}_i$, group the elements with group size = 32:

    $$\text{shared\_exp}_g = \text{floor}(\log_2(\max(|\mathbf{x}_{i,g}|))) - \text{emax}, \quad g \in \{0, 1, \dots, \lceil \text{H}/32 \rceil - 1\}$$

    $$s^{X}_{i,g} = 2^{\text{shared\_exp}_g}$$

    where $\text{emax}$ is the maximum exponent value of the target data type (7 for FP8_E5M2, 3 for FP8_E4M3, and 1 for FP4_E2M1), and $\mathbf{x}_{i,g}$ indicates the 32 elements in group $g$.

    The quantization result is:

    $$\mathbf{q}_{i,g} = \text{Cast}\left(\frac{\mathbf{x}_{i,g}}{s^{X}_{i,g}}, \text{dstType}\right)$$

    Output data type for each quantMode:

    | quantMode | Output Data Type | Description |
    | :-------: | :----------: | :---: |
    | 3 | FLOAT8_E5M2 | MX quantization, output FP8_E5M2. |
    | 4 | FLOAT8_E4M3 | MX quantization, output FP8_E4M3. |
    | 5 | FLOAT4_E2M1 | MX quantization, output FP4_E2M1. |

    </details>

    <details>
    <summary> MX_CLIP quantization scenario (quantMode=6/7)</summary>

    The MX_CLIP mode introduces 1e-4 lower-limit clipping based on MX quantization to prevent precision loss caused by excessively small scale factors.

    $$\text{max\_abs}_g = \max(|\mathbf{x}_{i,g}|)$$

    $$\text{max\_abs\_clamp}_g = \max(\text{max\_abs}_g, 10^{-4})$$

    $$\text{shared\_exp}_g = \text{ceil}(\log_2(\text{max\_abs\_clamp}_g / \text{fp8\_max}))$$

    $$s^{X}_{i,g} = 2^{\text{shared\_exp}_g}$$

    $$\mathbf{q}_{i,g} = \text{Cast}\left(\frac{\mathbf{x}_{i,g}}{s^{X}_{i,g}}, \text{dstType}\right)$$

    Output data types corresponding to each quantMode:

    | quantMode | Output Data Type | Description |
    | :-------: | :----------: | :---: |
    | 6 | FLOAT8_E5M2 | MX_CLIP quantization, output FP8_E5M2. |
    | 7 | FLOAT8_E4M3 | MX_CLIP quantization, output FP8_E4M3. |

    > In MX_CLIP mode, only FP8 output is supported; FP4 is not supported.

    </details>

## Function Prototype

Use the get_buffer_for_attention_to_ffn API to encapsulate input parameters and create a communication context (buffer). Then, call the attention_to_ffn API to send data.

```python
get_buffer_for_attention_to_ffn(group, world_size, ffn_token_info_table_shape, ffn_token_data_shape, *, quant_mode=0, window_addr=None, window_size=None) -> AttentionToFfnBuffer
```

```python
attention_to_ffn(buffer, x, session_id, micro_batch_id, layer_id, expert_ids, expert_rank_table, attn_token_info_table_shape, moe_expert_num, *, sync_flag=0, ffn_start_rank_id=0, scales=None, active_mask=None) -> None
```

## Parameters

### get_buffer_for_attention_to_ffn

<table style="undefined;table-layout: fixed; width:840px"><colgroup>
<col style="width: 180px">
<col style="width: 140px">
<col style="width: 80px">
<col style="width: 440px">
</colgroup>
<thead>
<tr>
    <th>Parameter</th>
    <th>Parameter Type</th>
    <th>Optional/Required</th>
    <th>Description</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>group</td>
        <td>torch.distributed.ProcessGroup</td>
        <td>required</td>
        <td>ProcessGroup object of the EP communicator.</td>
    </tr>
    <tr>
        <td>world_size</td>
        <td>int</td>
        <td>Required</td>
        <td>Size of the communicator.</td>
    </tr>
    <tr>
        <td>ffn_token_info_table_shape</td>
        <td>List[int]</td>
        <td>Required</td>
        <td>Shape of the token info table on the FFN node. The length is 3, and the format is <code>[attnWorkerNum, microBatchNum, infoTableLastDim]</code>. Each dimension must meet the constraints described later.</td>
    </tr>
    <tr>
        <td>ffn_token_data_shape</td>
        <td>List[int]</td>
        <td>Required</td>
        <td>Shape of the token data table on the FFN node. The length is 5, and the format is <code>[attnWorkerNum, microBatchNum, BS, K+sharedExpertNum, HS]</code>.</td>
    </tr>
    <tr>
        <td>quant_mode</td>
        <td>int</td>
        <td>Optional</td>
        <td>Quantization mode. 0 indicates non-quantization, 2 indicates PERTOKEN+INT8, 3 indicates MX+FP8_E5M2, 4 indicates MX+FP8_E4M3, 5 indicates MX+FP4_E2M1, 6 indicates MX_CLIP+FP8_E5M2, and 7 indicates MX_CLIP+FP8_E4M3. The default value is 0.</td>
    </tr>
    <tr>
        <td>window_addr</td>
        <td>int</td>
        <td>Optional</td>
        <td>Device address of the communication window memory on the current device (attention side). It is passed in pairs with <code>window_size</code> and must meet the custom communication window constraints described later. The default value is None, indicating that the framework allocates it internally.</td>
    </tr>
    <tr>
        <td>window_size</td>
        <td>int</td>
        <td>Optional</td>
        <td>Size of the communication window on the current device (attention side), in Bytes. It must meet the custom communication window constraints described later. It is passed in pairs with <code>window_addr</code>. The default value is None, indicating that the framework allocates it internally.</td>
    </tr>
</tbody>
</table>

This API returns an <code>AttentionToFfnBuffer</code> object. Internally, it automatically computes the CCL communication buffer size on the FFN side based on the token shape of the FFN side (that is, the communication window size of the peer FFN device, which is exposed as the <code>ccl_buffer_size</code> attribute of the operator), and creates a communication context for use by <code>attention_to_ffn</code>. When <code>window_addr</code>/<code>window_size</code> is passed in, the communication window of the current device is registered with that address and size.

### attention_to_ffn

<table style="undefined;table-layout: fixed; width:1400px"><colgroup>
<col style="width: 120px">
<col style="width: 120px">
<col style="width: 90px">
<col style="width: 320px">
<col style="width: 160px">
<col style="width: 120px">
<col style="width: 260px">
</colgroup>
<thead>
<tr>
    <th>Parameter</th>
    <th>Parameter Type</th>
    <th>Optional/Required</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Data Format</th>
    <th>Dimension (shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>buffer</td>
        <td>AttentionToFfnBuffer</td>
        <td>Required</td>
        <td>Communication buffer created by <a href="#get_buffer_for_attention_to_ffn">get_buffer_for_attention_to_ffn</a>, which internally encapsulates <code>context</code>, <code>group</code>, <code>world_size</code>, <code>ffn_token_info_table_shape</code>, <code>ffn_token_data_shape</code>, <code>quant_mode</code>, and <code>ccl_buffer_size</code>.</td>
        <td>int32</td>
        <td>ND</td>
        <td>(contextSize,)</td>
    </tr>
    <tr>
        <td>x</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Token data sent by the current device.</td>
        <td>float16, bfloat16</td>
        <td>ND</td>
        <td>(X, BS, H)</td>
    </tr>
    <tr>
        <td>session_id</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>The ID of the current Attention Worker node.</td>
        <td>int32</td>
        <td>ND</td>
        <td>(X,)</td>
    </tr>
    <tr>
        <td>micro_batch_id</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>ID of the current micro batch.</td>
        <td>int32</td>
        <td>ND</td>
        <td>(X,)</td>
    </tr>
    <tr>
        <td>layer_id</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>ID of the current model layer.</td>
        <td>int32</td>
        <td>ND</td>
        <td>(X,)</td>
    </tr>
    <tr>
        <td>expert_ids</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Indices of topK experts for each token. The value range of each element is <code>[0, moe_expert_num)</code>.</td>
        <td>int32</td>
        <td>ND</td>
        <td>(X, BS, K)</td>
    </tr>
    <tr>
        <td>expert_rank_table</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Mapping table from expert IDs to FFN device deployment (the caller must ensure the values are correct).</td>
        <td>int32</td>
        <td>ND</td>
        <td>(L, moeExpertNum + sharedExpertNum, M)</td>
    </tr>
    <tr>
        <td>attn_token_info_table_shape</td>
        <td>List[int]</td>
        <td>Required</td>
        <td>Shape of the token information table on the Attention node. The length is 3.</td>
        <td>int</td>
        <td>-</td>
        <td>[microBatchNum, BS, expertNumPerToken]</td>
    </tr>
    <tr>
        <td>moe_expert_num</td>
        <td>int</td>
        <td>Required</td>
        <td>Quantity of MoE routing experts.</td>
        <td>int</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>sync_flag</td>
        <td>int</td>
        <td>Optional</td>
        <td>Sync mode. 0 indicates synchronous, and 1 indicates asynchronous. The default value is 0.</td>
        <td>int</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>ffn_start_rank_id</td>
        <td>int</td>
        <td>Optional</td>
        <td>Start Rank Id of the FFN node. Default value is 0.</td>
        <td>int</td>
        <td>-</td>
        <td>-</td>
    </tr>
    <tr>
        <td>scales</td>
        <td>Tensor</td>
        <td>Optional</td>
        <td>Quantization smoothing parameter of each expert. Passing in values is not supported in MX/MX_CLIP quantization modes; the value must be None. Default value is None.</td>
        <td>float32</td>
        <td>ND</td>
        <td>(L, moeExpertNum + sharedExpertNum, H)</td>
    </tr>
    <tr>
        <td>active_mask</td>
        <td>Tensor</td>
        <td>Optional</td>
        <td>Indicates the valid token prefix. Valid tokens must be placed at the front. The mask must be a continuous run of True followed by a continuous run of False (all True or all False is allowed). The default value is None.</td>
        <td>bool</td>
        <td>ND</td>
        <td>(X, BS)</td>
    </tr>
</tbody>
</table>

## Return Values

No return value. Data is sent to the target FFN device through the HCCL window. There is no host-visible output tensor.

## Constraints

- During the operator call, the `group`, `world_size`, `ffn_token_info_table_shape`, `ffn_token_data_shape`, and `attn_token_info_table_shape` parameters and the `ccl_buffer_size` value must be consistent across all devices and also across different layers in the network. The buffer created by `get_buffer_for_attention_to_ffn` encapsulates `group`, `world_size`, `ffn_token_info_table_shape`, `ffn_token_data_shape`, `quant_mode`, and `ccl_buffer_size`. These parameters do not need to be passed separately when calling `attention_to_ffn`.

- `ccl_buffer_size` is the **total size** (Bytes) of the CCL communication buffer allocated on HBM. It is internally and automatically computed by `get_buffer_for_attention_to_ffn` and must meet the following requirement:

$$ccl\_buffer\_size \ge \mathrm{CeilAlign}(\mathrm{CeilAlign}(\mathrm{tokenInfoSize},\ 512) + \mathrm{CeilAlign}(\mathrm{tokenDataSize},\ 512),\ 2\,\mathrm{MB})$$

Where:

  - `tokenInfoSize = attnWorkerNum × microBatchNum × infoTableLastDim × 4B`
  - `tokenDataSize = attnWorkerNum × microBatchNum × BS × (K+shared) × HS × bytesPerElem`
  - `infoTableLastDim`: length of the last dimension of the token information table on the FFN side, that is, the last dimension of `ffn_token_info_table_shape`. It is equal to `2 + BS × expertNumPerToken` (`expertNumPerToken = K + sharedExpertNum`; the first two int32 values are reserved table entries, and the rest are information table entries stored per token and per expert, each 4 Bytes).
  - The `BS`, `K`, and `sharedExpertNum` values used to compute `infoTableLastDim` must be consistent with the corresponding dimensions in `ffn_token_data_shape`.
  - `bytesPerElem`: number of Bytes transmitted for each element of token data, determined by `quant_mode`. In non-quantization mode (quantMode=0), it is 2 Bytes (FP16/BF16 is transmitted at original precision). In quantization mode (quantMode=2~7, including INT8/FP8/FP4), it is 1 Byte. In FP4 mode, 2 elements are packed into 1 Byte, and `HS` is the byte count after packing.

This size is internally and automatically computed by `get_buffer_for_attention_to_ffn`. You do not need to calculate or set `ccl_buffer_size` yourself. `ccl_buffer_size` describes the communication window size of the peer FFN device. The communication window size of the current device (attention side) is specified by `window_size`. The window only retains the token information table and the token data area.

- Alignment and capacity constraint of the communication slot: Let `b = bytesPerElem`. The number of Bytes per slot, `HS × b`, must meet the following two independent conditions at the same time: it must be a multiple of 32 (checked when creating the buffer), and it must be no less than the complete payload byte count in the following table (URMA tiling check).

| Mode | b (Byte) | Minimum payload byte count |
| :--- | :---: | :--- |
| Non-quantization (quantMode=0) | 2 | `2 × H` |
| PERTOKEN INT8 (quantMode=2) | 1 | `H + 128` |
| MX / MX_CLIP FP8 (quantMode=3/4/6/7) | 1 | `align_256(H) + align_2(ceil(H / 32))` |
| MX FP4 (quantMode=5) | 1 | `align_256(ceil(H / 2)) + align_2(ceil(H / 32))`, and H is even |

Where `align_n(x) = ceil(x / n) × n` means aligning up to a multiple of n. The quantization payload includes data, scale, and their padding, and HS must be computed according to the corresponding mode. For example, when `H=1024`, the `HS=1024` of PERTOKEN INT8 meets the 32-Byte alignment but is smaller than the required 1152 Bytes; the `HS=544` of MX FP4 meets both the alignment and capacity requirements.

- Lifecycle constraint of the resident payload area:
    - The relay WQEs (including data/flag/layer-flag WQEs) still asynchronously read the payload area after the kernel returns. Therefore, this area must be resident (held by the buffer and valid before `destroy()`), and cannot use the workspace automatically allocated for each call (the framework reuses it after the operator returns).
    - Different `microBatchId` values use different slots. The sending of adjacent micro batches can overlap without any drain. The same slot is reused only after a complete pipeline round. The caller must ensure that the `attention_to_ffn` of the next round with the same `microBatchId` happens after the previous round's data is consumed by the peer (in a normal pipeline, this is naturally satisfied by data dependency: the input of the next round depends on the `ffn_to_attention` return). Sending back-to-back for the same `microBatchId` is forbidden when `x` is unrelated to the return data, and concurrent calls from multiple streams on the same buffer are forbidden.
    - `buffer.destroy()` first performs device synchronization (waiting for the last round of in-flight WQEs to complete) before releasing the payload area. Do not release the buffer while sending is still in flight.

- Cross constraint on sharing the window with `ffn_to_attention`: The return data of `ffn_to_attention` (single session, 2-Byte elements) is placed at the head of the current device's window (in the token data area). In non-quantization mode, the N-session data area can always cover the return data area. In quantization mode, `attnWorkerNum × 1B ≥ 2B` (that is, `attnWorkerNum ≥ 2`) must be satisfied; otherwise, tiling rejects the configuration (the data area cannot accommodate the return data area when a single session is dispatched in quantization mode).

- Custom communication window constraint (`window_addr`/`window_size`):
  - The two parameters must be passed in pairs, and `window_addr > 0` and `window_size > 0`. `window_size` is the actual size of the current device's window memory (in Bytes).
  - The value passed in on the attention device is the attention-side memory size, which must be no less than the window size required by the attention side to receive the `ffn_to_attention` return data. The FFN-side memory size (the window size that the FFN device needs to register) is computed internally by this API and can be obtained through the `ccl_buffer_size` attribute of the returned buffer.
  - The information area size of the return window is `microBatchNum × BS × expertNumPerToken × 4B`, and the data area size is `microBatchNum × BS × expertNumPerToken × HS × 2B`. The two areas are aligned up to 512 Bytes separately, and the sum is then aligned up to 2 MB.
  - The window memory is managed by the caller and must remain valid before `buffer.destroy()`. The framework only clears it once and does not allocate or release it.
  - Only one communication buffer should be created under the same group in the same process (the attention device creates the buffer of `attention_to_ffn`, and the FFN device creates the buffer of `ffn_to_attention`).

- Quantization mode description:

| quantMode | Algorithm | Output Type | Description |
| :--------: | :--: | :------: | :---: |
| 0 | Non-quantized | Follows the input | FP16/BF16 data is transmitted directly. |
| 2 | PERTOKEN | INT8 | The scale is dynamically computed for each token and quantized to INT8. |
| 3 | MX | FP8_E5M2 | The MX scale (E8M0 format) is computed for each group of 32 elements, and the output is FP8_E5M2. |
| 4 | MX | FP8_E4M3 | The MX scale (E8M0 format) is computed for each group of 32 elements, and the output is FP8_E4M3. |
| 5 | MX | FP4_E2M1 | The MX scale (E8M0 format) is computed for each group of 32 elements, and the output is FP4_E2M1. |
| 6 | MX_CLIP | FP8_E5M2 | The MX scale (with 1e-4 lower limit clipping) is computed for each group of 32 elements, and the output is FP8_E5M2. |
| 7 | MX_CLIP | FP8_E4M3 | The MX scale (with 1e-4 lower limit clipping) is computed for each group of 32 elements, and the output is FP8_E4M3. |

- MX/MX_CLIP quantization constraints:
  - The scales parameter is not supported in MX mode (quantMode 3/4/5) or MX_CLIP mode (quantMode 6/7) and must be None.
  - For FP4 output (quantMode=5), the H dimension must be even.
  - MX_CLIP mode (quantMode 6/7) supports only FP8 output (E5M2/E4M3), not FP4.

- Expert deployment constraint: Each row must satisfy `M ≥ 1 + 2 × rankCnt`. All experts that will be hit (including enabled shared experts) must have valid deployment and `rankCnt > 0`. Routing cannot be skipped through `rankCnt=0`.

- Description of the shape format in Parameters:
    - `X`: micro batch sequence size (number of token groups). The current version supports only `X` = 1.
    - `microBatchNum`: number of micro batches in the communication window layout, that is, the first dimension of `ffn_token_data_shape` (equal to the first dimension of `ffn_token_info_table_shape` and the 0th dimension of `attn_token_info_table_shape`). The value range is [1, 3]. At runtime, the value of `micro_batch_id` must be within `[0, microBatchNum)`.
    - `BS`: batch sequence size (number of tokens finally output on the current device). The value range is 0 < `BS` ≤ 512.
    - `K`: number of topK experts to select. The value range is 0 < `K` ≤ 16 and 0 < `K` ≤ moeExpertNum.
    - `H`: hidden size (hidden layer dimension). The value range is 1024 ≤ `H` ≤ 8192.
    - `HS`: last dimension of the communication slot, that is, `ffn_token_data_shape[4]`. It must meet the alignment and capacity constraints of the communication slot described above.
    - `L`: number of model layers. The value range is [1, 43]. At runtime, the value of `LayerId` must be smaller than `L`.
    - `M`: length of the last dimension of expertRankTable, specifically the length of the deployment information list of the expert deployed in the largest quantity on the FFN node. The value range is 0 < `M` ≤ 2049 (the layout of each row is `[rankCnt, (toRankId, localExpId) × rankCnt]`, and rankCnt does not exceed worldSize).
    - `moeExpertNum`: quantity of MoE routing experts. The value range is 0 < `moeExpertNum` ≤ 1024.
    - `sharedExpertNum`: quantity of shared experts. The value range is 0 ≤ `sharedExpertNum` ≤ 4.
    - `worldSize`: Communicator size. The value range is [2, 1024].

- Communication domain usage constraints:
    - No other operators are allowed in the communicator of the attention_to_ffn operator.
    - All nodes in the communicator must have the same driver version.

## Deterministic Computation

Defaults to a deterministic implementation.

## Example

- Call in single-operator mode:

  The following example shows the complete call flow of attention_to_ffn: first initialize the communicator and explicitly initialize the HCCL communicator of the EP communicator, then create the communication buffer by using get_buffer_for_attention_to_ffn (all devices must call it to complete window registration and address exchange), the Attention device calls attention_to_ffn to send token data, the FFN device waits for the data to land in the window, and finally all devices destroy the communication buffer in a unified manner.

  ```python
import torch
import torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.multiprocessing import Process
from cann_ops_transformer.ops import (
    attention_to_ffn,
    get_buffer_for_attention_to_ffn,
)

WORLD_SIZE = 8
RANK_PER_SERVER = 8  # Number of NPU devices on each server. For a single-server 8-device scenario, it is 8.
FFN_WORKER_NUM = 5
ATTENTION_WORKER_NUM = WORLD_SIZE - FFN_WORKER_NUM
X = 1
BS = 8
H = 7168
K = 4
sharedExpertNum = 1
moeExpertNum = 8
expertNumPerToken = K + sharedExpertNum
quantMode = 0
syncFlag = 0
ffnStartRankId = 0


def set_device(rank):
    torch_npu.npu.set_device(rank % RANK_PER_SERVER)


def init_hccl_comm(rank):
    dist.init_process_group(
        backend="hccl",
        rank=rank,
        world_size=WORLD_SIZE,
        init_method="tcp://127.0.0.1:50001",
    )
    ep_group = dist.new_group(backend="hccl", ranks=list(range(WORLD_SIZE)))
    # You must explicitly initialize the HCCL communicator of the EP communicator and obtain the communicator name:
    # get_buffer_for_attention_to_ffn internally queries this name with init_comm=False.
    # If this step is not performed first, an empty name is obtained and the following error is reported:
    # "RuntimeError: Get HCCL handle failed, group: , ret: 1".
    if torch.__version__ > "2.0.1":
        ep_hcomm_info = ep_group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    else:
        ep_hcomm_info = ep_group.get_hccl_comm_name(rank)
    print(f"[INFO] rank {rank} ep comm name: {ep_hcomm_info}")
    return ep_group


def run_attention_to_ffn(rank):
    set_device(rank)
    ep_group = init_hccl_comm(rank)

    ffn_token_info_table_shape = [ATTENTION_WORKER_NUM, X, 2 + BS * expertNumPerToken]
    ffn_token_data_shape = [ATTENTION_WORKER_NUM, X, BS, expertNumPerToken, H]
    attn_token_info_table_shape = [X, BS, expertNumPerToken]

    # rank[0, FFN_WORKER_NUM) are FFN devices (receiving side), and the rest are Attention devices (sending side).
    is_attention_rank = rank >= FFN_WORKER_NUM

    # Step 1: Create the communication buffer. All devices (including FFN devices) must call this to complete window registration and address exchange.
    if is_attention_rank:
        # The attention side prepares the communication window memory of the current device and creates the communication buffer.
        # The information area and data area are aligned up to 512 Bytes separately, and the sum is then aligned up to 2 MB, where
        #   tokenInfoSize = microBatchNum × BS × expertNumPerToken × 4B
        #   tokenDataSize = microBatchNum × BS × expertNumPerToken × HS × 2B
        # window_addr/window_size are passed in only on the attention device (must be passed in pairs).
        # The window memory of the current device is managed by the caller and must remain valid before the buffer is destroyed.
        info_size = X * BS * expertNumPerToken * 4
        data_size = X * BS * expertNumPerToken * H * 2
        info_size = (info_size + 511) // 512 * 512
        data_size = (data_size + 511) // 512 * 512
        attn_window_size = info_size + data_size
        attn_window_size = (
            attn_window_size + 2 * 1024 * 1024 - 1
        ) // (2 * 1024 * 1024) * (2 * 1024 * 1024)
        window = torch.empty(attn_window_size, dtype=torch.uint8, device="npu")
        buffer = get_buffer_for_attention_to_ffn(
            ep_group,
            WORLD_SIZE,
            ffn_token_info_table_shape,
            ffn_token_data_shape,
            quant_mode=quantMode,
            window_addr=window.data_ptr(),
            window_size=attn_window_size,
        )
    else:
        # The FFN device does not pass window parameters: the FFN-side receiving window is allocated by the framework internally,
        # and its size is buffer.ccl_buffer_size (automatically computed by the API based on the FFN-side token shape).
        buffer = get_buffer_for_attention_to_ffn(
            ep_group,
            WORLD_SIZE,
            ffn_token_info_table_shape,
            ffn_token_data_shape,
            quant_mode=quantMode,
        )

    if is_attention_rank:
        # Step 2: Construct the input data.
        x = torch.randn((X, BS, H), dtype=torch.bfloat16, device="npu")
        session_id = torch.tensor([rank - FFN_WORKER_NUM], dtype=torch.int32, device="npu")
        micro_batch_id = torch.tensor([0], dtype=torch.int32, device="npu")
        layer_id = torch.tensor([0], dtype=torch.int32, device="npu")
        expert_ids = torch.randint(0, moeExpertNum, (X, BS, K), dtype=torch.int32, device="npu")
        # The layout of each row of expert_rank_table is [rankCnt, (toRankId, localExpId) × rankCnt].
        # The values must be correct (guaranteed externally). In this example, each expert is deployed on one FFN device, so M = 2 * 1 + 1.
        M = 3
        expert_rank_table = torch.zeros((1, moeExpertNum + sharedExpertNum, M), dtype=torch.int32, device="npu")
        for expert in range(moeExpertNum + sharedExpertNum):
            expert_rank_table[0, expert, 0] = 1  # rankCnt: number of FFN devices where this expert is deployed.
            expert_rank_table[0, expert, 1] = expert % FFN_WORKER_NUM  # toRankId
            expert_rank_table[0, expert, 2] = expert  # localExpId

        # Step 3: Call attention_to_ffn to send token data.
        attention_to_ffn(
            buffer,
            x,
            session_id,
            micro_batch_id,
            layer_id,
            expert_ids,
            expert_rank_table,
            attn_token_info_table_shape,
            moeExpertNum,
            sync_flag=syncFlag,
            ffn_start_rank_id=ffnStartRankId,
        )

    # Step 4: Finish. First call barrier to wait for all devices to complete communication, then destroy the communication buffer.
    # destroy performs device-level synchronization internally and releases resources after the communication is completed.
    dist.barrier(group=ep_group)
    buffer.destroy()
    dist.destroy_process_group()
    print(f"[INFO] rank {rank} attention_to_ffn finished")


if __name__ == "__main__":
    mp.set_start_method("forkserver", force=True)
    proc_list = []
    for rank in range(WORLD_SIZE):
        proc = Process(target=run_attention_to_ffn, args=(rank,))
        proc.start()
        proc_list.append(proc)
    for proc in proc_list:
        proc.join()
  ```
