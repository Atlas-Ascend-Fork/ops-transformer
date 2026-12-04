# ffn_to_attention

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-22T13:26:13.206Z -->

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

  - The ffn_to_attention operator sends token data on the FFN node to the Attention node. It is used for backward data communication when Attention and FFN are deployed separately in MoE (Mixture of Experts) use cases. Based on the index of the Attention Worker belonging to each token, the operator routes token data back to the target Attention device after the FFN calculation is complete. This completes the data transmission from FFN to Attention.
  - This operator provides APIs such as ffn_to_attention and get_buffer_for_ffn_to_attention for use together.
  - get_buffer_for_ffn_to_attention: encapsulates input parameters and creates the communication context (context), generates information required for running the ffn_to_attention operator, such as `context` and `ccl_buffer_size`, and returns a buffer object.

- **Formula**:

  - Input:
    - $\mathbf{X} \in \mathbb{R}^{\text{Y} \times \text{H}}$: token data matrix on the FFN node, corresponding to the input parameter `x`. $\text{Y}$ is the maximum quantity of tokens that the local device needs to dispatch, and $\text{H}$ is the hidden layer size.
    - $\mathbf{S} \in \mathbb{Z}^{\text{Y}}$: index of the Attention Worker that each token belongs to, corresponding to the input parameter `session_ids`. Value range: $[0, \text{attnRankNum}-1]$.
    - $\mathbf{MB} \in \mathbb{Z}^{\text{Y}}$: microBatch index of each token, corresponding to the input parameter `micro_batch_ids`. Value range: $[0, \text{microBatchNum}-1]$.
    - $\mathbf{T} \in \mathbb{Z}^{\text{Y}}$: token index of each token in the microBatch, corresponding to the input parameter `token_ids`. Value range: $[0, \text{BS}-1]$.
    - $\mathbf{EO} \in \mathbb{Z}^{\text{Y}}$: offset of each token in the expert dimension, corresponding to the input parameter `expert_offsets`. Value range: $[0, \text{expertNumPerToken}-1]$.
    - $\text{N}$: actual total quantity of tokens in the local card transmission, corresponding to the input parameter `actual_token_num`. Value range: $[0, \text{Y}]$.
  - Output:
    - No host-visible output. Data is sent to the target Attention device through the HCCL window, and the Attention device reads token data from its CCL window.
  - Conventions:
    - $\text{attnRankNum}$: Quantity of Attention Workers.
    - $\text{ffnRankNum}$: Quantity of FFN Workers.
    - $\text{microBatchNum}$: Quantity of micro batches.
    - $\text{expertNumPerToken}$: Total number of experts for each token (including shared experts).
    - $\text{HS}$: Hidden layer size of the token data table (including scale storage space), satisfying $\text{HS} \ge \text{H}$.

- Calculation description:

    **Data routing**

    For each token $\text{token}_i$ on the FFN Worker ($i \in \{0, 1, \dots, \text{N}-1\}$), the token data $\mathbf{x}_i$ is routed to the target Attention device based on the index $\mathbf{S}[i]$ of the Attention Worker it belongs to.

    The Rank Id of the target Attention device is determined as follows:
    - If `attn_rank_table` is provided: $\text{toRankId}_i = \text{attnRankTable}[\mathbf{S}[i]]$
    - If `attn_rank_table` is not provided (default): $\text{toRankId}_i = \mathbf{S}[i]$, that is, the Attention Worker index equals the Rank Id

    The token data is written to the corresponding data area in the CCL window of the target Attention device. The location is jointly determined by $\mathbf{MB}[i]$ (microBatch index), $\mathbf{T}[i]$ (token index), and $\mathbf{EO}[i]$ (expert offset).

    $$\text{sendData}_i = \mathbf{x}_i \quad \in \mathbb{R}^{1 \times \text{H}}$$

    The token data is directly transmitted at the original precision (FP16/BF16). Quantization is not supported.

## Function Prototype

Use the get_buffer_for_ffn_to_attention API to encapsulate the input parameters and create the communication context (buffer). Then call the ffn_to_attention API to send data.

```python
get_buffer_for_ffn_to_attention(group, world_size, token_info_table_shape, token_data_shape, *, window_addr=None, window_size=None) -> FFNToAttentionBuffer
```

```python
ffn_to_attention(buffer, x, session_ids, micro_batch_ids, token_ids, expert_offsets, actual_token_num, *, attn_rank_table=None) -> None
```

## Parameters

### get_buffer_for_ffn_to_attention

<table style="undefined;table-layout: fixed; width:840px"><colgroup>
<col style="width: 180px">
<col style="width: 140px">
<col style="width: 80px">
<col style="width: 440px">
</colgroup>
<thead>
<tr>
    <th>Parameter</th>
    <th>Type</th>
    <th>Optional/Required</th>
    <th>Description</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>group</td>
        <td>torch.distributed.ProcessGroup</td>
        <td>Required</td>
        <td>ProcessGroup object of the EP communicator.</td>
    </tr>
    <tr>
        <td>world_size</td>
        <td>int</td>
        <td>Required</td>
        <td>Communicator size.</td>
    </tr>
    <tr>
        <td>token_info_table_shape</td>
        <td>List[int]</td>
        <td>Required</td>
        <td>Shape of the token information table. The length is 3. The format is <code>[microBatchNum, BS, expertNumPerToken]</code>.</td>
    </tr>
    <tr>
        <td>token_data_shape</td>
        <td>List[int]</td>
        <td>Required</td>
        <td>Shape of the Token data table. The length is 4. The format is <code>[microBatchNum, BS, expertNumPerToken, HS]</code>.</td>
    </tr>
    <tr>
        <td>window_addr</td>
        <td>int</td>
        <td>Optional</td>
        <td>Device address of the communication window memory on the local device (FFN side). It is passed in pairs with <code>window_size</code> and must meet the custom communication window constraints described later. The default value is None, indicating that the framework allocates the memory internally.</td>
    </tr>
    <tr>
        <td>window_size</td>
        <td>int</td>
        <td>Optional</td>
        <td>Size of the communication window on the local device (FFN side), in Bytes. It must meet the custom communication window constraints described later. It is passed in pairs with <code>window_addr</code>. The default value is None, indicating that the framework allocates the memory internally.</td>
    </tr>
</tbody>
</table>

<code>microBatchNum</code> must be 1, 2, or 3, and the first three dimensions of the two shapes must be consistent. Each token is written to the corresponding slot based on the input <code>micro_batch_ids[i]</code>. A single call can contain multiple micro batches. Before reusing a slot, the caller must confirm that the previous round of communication no longer reads that slot. The public Python API automatically expands capacity. Only when directly calling the underlying <code>torch.ops.cann_ops_transformer.npu_ffn_to_attention</code> do you need to call <code>buffer.ensure_payload_capacity(x.shape[0])</code> before capturing or sending.

This API returns an <code>FFNToAttentionBuffer</code> object. It internally and automatically calculates the size of the CCL communication buffer on the FFN side (covering the downlink receive area of <code>attention_to_ffn</code>, serving as the operator's <code>ccl_buffer_size</code> attribute, equal to the actually registered window size; the payload area does not occupy the window) and creates the communication context for <code>ffn_to_attention</code> to use. When <code>window_addr</code> and <code>window_size</code> are passed in, the local communication window is registered with that address and size. This API shares the same registration tag with <code>attention_to_ffn</code> so that the peer rank can query the local window.

### ffn_to_attention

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
    <th>Type</th>
    <th>Optional/Required</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Data Format</th>
    <th>Shape</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>buffer</td>
        <td>FFNToAttentionBuffer</td>
        <td>Required</td>
        <td>Communication buffer created by <a href="#get_buffer_for_ffn_to_attention">get_buffer_for_ffn_to_attention</a>. It internally encapsulates <code>context</code>, <code>group</code>, <code>world_size</code>, <code>token_info_table_shape</code>, <code>token_data_shape</code>, and <code>ccl_buffer_size</code>.</td>
        <td>int32</td>
        <td>ND</td>
        <td>(contextSize,)</td>
    </tr>
    <tr>
        <td>x</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Token data for local card transmission.</td>
        <td>float16, bfloat16</td>
        <td>ND</td>
        <td>(Y, H)</td>
    </tr>
    <tr>
        <td>session_ids</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Index of the Attention Worker belonging to each token. The element value range is <code>[0, attnRankNum-1]</code>.</td>
        <td>int32</td>
        <td>ND</td>
        <td>(Y,)</td>
    </tr>
    <tr>
        <td>micro_batch_ids</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Index of the microBatch that each token belongs to. The element value range is <code>[0, microBatchNum-1]</code>.</td>
        <td>int32</td>
        <td>ND</td>
        <td>(Y,)</td>
    </tr>
    <tr>
        <td>token_ids</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Token index of each token in the microBatch. The element value range is <code>[0, BS-1]</code>.</td>
        <td>int32</td>
        <td>ND</td>
        <td>(Y,)</td>
    </tr>
    <tr>
        <td>expert_offsets</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Offset of each token in the expert dimension. Element value range is <code>[0, expertNumPerToken-1]</code>.</td>
        <td>int32</td>
        <td>ND</td>
        <td>(Y,)</td>
    </tr>
    <tr>
        <td>actual_token_num</td>
        <td>Tensor</td>
        <td>Required</td>
        <td>Actual total number of tokens sent by local card transmission. The value range is <code>[0, Y]</code>.</td>
        <td>int64</td>
        <td>ND</td>
        <td>(1,)</td>
    </tr>
    <tr>
        <td>attn_rank_table</td>
        <td>Tensor</td>
        <td>Optional</td>
        <td>Maps the device ID corresponding to each Attention Worker. If it is None, the default policy is used: the ID of each device is used as the ID of the corresponding Attention Worker. Default value: None.</td>
        <td>int32</td>
        <td>ND</td>
        <td>(attnRankNum,)</td>
    </tr>
</tbody>
</table>

## Return Values

No return value. Data is sent to the target Attention device through the HCCL window. There is no host-visible output tensor.

## Constraints

- The `group`, `world_size`, `token_info_table_shape`, `token_data_shape` parameters and the `ccl_buffer_size` value used during the operator call must be the same on all devices and across different layers of the network. `group`, `world_size`, `token_info_table_shape`, `token_data_shape`, and `ccl_buffer_size` are encapsulated in the buffer created by `get_buffer_for_ffn_to_attention`. You do not need to pass them separately when calling `ffn_to_attention`.

- `ccl_buffer_size` is the **total size** (Bytes) of the CCL communication buffer allocated on HBM, equal to the actually registered window size: it is `window_size` when custom memory is used, and otherwise it is automatically calculated by `get_buffer_for_ffn_to_attention` based on the conservative capacity. The following is the lower bound of the attention-side write-back area checked by the operator tiling. It is not the allocation formula for the complete receive window of the local FFN device:

$$ccl\_buffer\_size \ge \mathrm{CeilAlign}\big(\mathrm{CeilAlign}(\mathrm{flagSize},\,512) + \mathrm{CeilAlign}(\mathrm{returnDataSize},\,512),\ 2\,\mathrm{MB}\big)$$

Where:

  - `flagSize = microBatchNum × BS × expertNumPerToken × 4B` (the per-token flag area written by this operator to the attention-side window)
  - `returnDataSize = microBatchNum × BS × expertNumPerToken × HS × 2B` (the single-session compact FP16/BF16 write-back data area written by this operator to the attention-side window; the write offset is independent of the number of attention workers)

When the framework allocates the local FFN window by default, let `W = world_size - 1`, `M = microBatchNum`, `B = BS`, `E = expertNumPerToken`, and `align_n` denotes upward alignment to n bytes. The conservative capacity (in Bytes) is:

- Information area: `I = align_512(W × M × (B × E + 2) × 4)`.
- Data area: `D = align_512(W × M × B × E × HS × 2)`.
- Registered capacity: `align_2097152(I + D)`. Here `+2` is the reserved item of the information table. A custom window must still cover the receive layout actually delivered by the peer.

The payload area does not occupy the communication window. The previous round of communication may still be reading a slot, so the caller must coordinate before reuse.

The communication window size of the peer attention device is calculated by `get_buffer_for_attention_to_ffn` on the attention side. In quantization mode, its result (1B per element) is above the lower bound acceptable by this operator, and the tiling only checks the landing area described above. Therefore, both sides can share the same window size.

- Custom communication window constraints (`window_addr` and `window_size`):
  - The two parameters must be passed in pairs, with `window_addr > 0` and `window_size > 0`. `window_size` is the actual size of the local window memory (Bytes), and also serves as the operator's `ccl_buffer_size`.
  - The value passed in on the FFN device is the FFN-side memory size, which must be no smaller than the required FFN-side window size (to hold the downlink receive area of `attention_to_ffn`, based on the peer's actual quant_mode: 1B for quantization and 2B for non-quantization). When the peer's quantization mode cannot be determined, the conservative capacity estimated by the default allocation above can be used.
  - The window memory is managed by the caller and must remain valid before `buffer.destroy()`. The framework only clears it once and is not responsible for allocation and release.
  - Only one communication buffer should be created for the same group in the same process (the attention device creates the buffer of `attention_to_ffn`, and the FFN device creates the buffer of `ffn_to_attention`).

- Description of the shape format in Parameters:
    - `Y`: indicates the maximum quantity of tokens to be dispatched on the local device.
    - `BS`: indicates the token quantity on each Attention node. The value range is 0 < `BS` ≤ 512.
    - `H`: indicates the hidden size (hidden layer size). The value range is 1024 ≤ `H` ≤ 8192.
    - `HS`: indicates the length of each token slot in the communication window. It must satisfy `H ≤ HS ≤ 8320`.
    - `microBatchNum`: Indicates the quantity of micro batches. The value range is 1 ≤ `microBatchNum` ≤ 3.
    - `expertNumPerToken`: Indicates the total quantity of experts corresponding to each token (including shared experts). The value range is 1 ≤ `expertNumPerToken` ≤ 20.
    - `attnRankNum`: Indicates the quantity of Attention Workers. The value range is 0 < `attnRankNum` < `worldSize`.
    - `ffnRankNum`: Indicates the quantity of FFN Workers. The value range is 0 < `ffnRankNum` < `worldSize`.
    - `sharedExpertNum`: Indicates the quantity of shared experts. The value range is 0 ≤ `sharedExpertNum` ≤ 4.
    - `worldSize`: Size of the communicator. The value range is [2, 1024].

- Communication domain usage constraints:
    - The communicator of the ffn_to_attention operator must not contain other operators.
    - The driver versions of all nodes in the communicator must be the same.

## Deterministic Computation

Defaults to a deterministic implementation.

## Example

- Call in single-operator mode:

  The following example shows the complete call flow of ffn_to_attention: first initialize the communicator, then create the communication buffer with get_buffer_for_ffn_to_attention, and finally call ffn_to_attention to send token data.

  ```python
  import os
  import torch
  import torch_npu
  import torch.distributed as dist
  import torch.multiprocessing as mp
  from torch.multiprocessing import Process
  from cann_ops_transformer.ops import (
      ffn_to_attention,
      get_buffer_for_ffn_to_attention,
  )

  WORLD_SIZE = 8
  ATTENTION_WORKER_NUM = 3
  FFN_WORKER_NUM = WORLD_SIZE - ATTENTION_WORKER_NUM
  SERVER_NUM = 1
  BS = 8
  H = 7168
  HS = 7168
  K = 4
  sharedExpertNum = 1
  expertNumPerToken = K + sharedExpertNum
  microBatchNum = 1


  def set_device(rank):
      torch_npu.npu.set_device(rank % (WORLD_SIZE // SERVER_NUM))


  def init_hccl_comm(rank):
      dist.init_process_group(
          backend="hccl",
          rank=rank,
          world_size=WORLD_SIZE,
          init_method="tcp://127.0.0.1:50001",
      )
      ep_group = dist.new_group(backend="hccl", ranks=list(range(WORLD_SIZE)))
      ep_hcomm_info = ep_group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
      return ep_hcomm_info, ep_group


  def run_ffn_to_attention(rank):
      set_device(rank)
      _, ep_group = init_hccl_comm(rank)

      token_info_table_shape = [microBatchNum, BS, expertNumPerToken]
      token_data_shape = [microBatchNum, BS, expertNumPerToken, HS]

      # Step 1: Prepare the local device communication window memory and create the communication buffer.
      # The attention device window needs to hold the data returned by ffn_to_attention: the
      # single-session FP16/BF16 data area and the flag area.
      # The FFN device window needs to hold the downlink receive area of attention_to_ffn.
      # Here it is calculated manually based on the conservative capacity
      # (world_size - 1 sessions, non-quantization width).
      if rank < ATTENTION_WORKER_NUM:
          info_size = microBatchNum * BS * expertNumPerToken * 4
          data_size = microBatchNum * BS * expertNumPerToken * HS * 2
      else:
          # infoTableLastDim is consistent with the last dimension of ffn_token_info_table_shape of attention_to_ffn.
          max_sessions = WORLD_SIZE - 1
          info_table_last_dim = 2 + BS * expertNumPerToken
          info_size = max_sessions * microBatchNum * info_table_last_dim * 4
          data_size = max_sessions * microBatchNum * BS * expertNumPerToken * HS * 2
      # The information area and the data area are aligned upward to 512B respectively,
      # and the total size is then aligned upward to 2 MiB.
      info_size = (info_size + 511) // 512 * 512
      data_size = (data_size + 511) // 512 * 512
      window_size = info_size + data_size
      window_size = (
          (window_size + 2 * 1024 * 1024 - 1) // (2 * 1024 * 1024) * (2 * 1024 * 1024)
      )
      # The local device window memory is managed by the caller and must remain
      # valid before the buffer is destroyed.
      window = torch.empty(window_size, dtype=torch.uint8, device="npu")
      window_addr = window.data_ptr()
      buffer = get_buffer_for_ffn_to_attention(
          ep_group,
          WORLD_SIZE,
          token_info_table_shape,
          token_data_shape,
          window_addr=window_addr,
          window_size=window_size,
      )

      # The FFN Worker sends token data to the Attention Worker.
      if rank >= ATTENTION_WORKER_NUM:
          # Step 2: Construct the input data.
          tokens_per_rank = (
              BS
              * microBatchNum
              * ATTENTION_WORKER_NUM
              * expertNumPerToken
              // FFN_WORKER_NUM
          )
          x = torch.randn((tokens_per_rank, H), dtype=torch.bfloat16, device="npu")
          session_ids = torch.randint(
              0, ATTENTION_WORKER_NUM, (tokens_per_rank,), dtype=torch.int32, device="npu"
          )
          micro_batch_ids = torch.zeros(tokens_per_rank, dtype=torch.int32, device="npu")
          token_ids = torch.randint(
              0, BS, (tokens_per_rank,), dtype=torch.int32, device="npu"
          )
          expert_offsets = torch.randint(
              0, expertNumPerToken, (tokens_per_rank,), dtype=torch.int32, device="npu"
          )
          actual_token_num = torch.tensor(
              [tokens_per_rank], dtype=torch.int64, device="npu"
          )
          attn_rank_table = torch.arange(
              ATTENTION_WORKER_NUM, dtype=torch.int32, device="npu"
          )

          # Step 3: Call ffn_to_attention to send token data.
          ffn_to_attention(
              buffer,
              x,
              session_ids,
              micro_batch_ids,
              token_ids,
              expert_offsets,
              actual_token_num,
              attn_rank_table=attn_rank_table,
          )

      # Step 4: Clean up. Before destroying the buffer, the caller must ensure
      # that the payload slot is no longer read by the communication.
      buffer.destroy()
      dist.barrier()
      dist.destroy_process_group()
      print(f"[INFO] rank {rank} ffn_to_attention finished")


  if __name__ == "__main__":
      mp.set_start_method("forkserver", force=True)
      proc_list = []
      for rank in range(WORLD_SIZE):
          proc = Process(target=run_ffn_to_attention, args=(rank,))
          proc.start()
          proc_list.append(proc)
      for proc in proc_list:
          proc.join()
  ```
