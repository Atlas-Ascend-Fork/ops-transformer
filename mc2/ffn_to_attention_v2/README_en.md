# FFNToAttentionV2

English | [简体中文](./README.md)

## Product Support

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>       |    ×     |
| <term>Atlas A2 products</term> |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                               |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Description

- Operator function: Sends data on the FFN node to the Attention node.



## Parameter Description

<table style="table-layout: auto; width: 100%">
  <thead>
    <tr>
      <th style="white-space: nowrap">Parameter Name</th>
      <th style="white-space: nowrap">Input/Output/Attribute</th>
      <th style="white-space: nowrap">Description</th>
      <th style="white-space: nowrap">Data Type</th>
      <th style="white-space: nowrap">Data Format</th>
    </tr>
  </thead>
  <tbody>
    <tr>
    <td>context</td>
    <td>Input</td>
    <td>Communicator information data of the current card.</td>
    <td>INT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>x</td>
    <td>Input</td>
    <td>Token data sent by the current card. This is a 2D Tensor with shape <code>(Y, H)</code> (H=hidden size).</td>
    <td>FLOAT16, BFLOAT16</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>sessionIds</td>
    <td>Input</td>
    <td>Attention worker index for each token, shape <code>(Y,)</code>. With a rank table, session IDs are in [0, table length). Without a table, they are in [0, worldSize).</td>
    <td>INT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>microBatchIds</td>
    <td>Input</td>
    <td>Micro-batch index of each token. This is a 1D tensor of shape <code>(Y, )</code>. Each index must be in the range <code>[0, microBatchNum)</code>.</td>
    <td>INT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>tokenIds</td>
    <td>Input</td>
    <td>Token index of each token in the microBatch. This is a 1D Tensor with shape <code>(Y, )</code>. The value range of tokenIds is [0, Bs-1]</td>
    <td>INT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>expertOffsets</td>
    <td>Input</td>
    <td>Index of each token in PerTokenExpertNum of tokenInfoTableShape. This is a 1D Tensor with shape <code>(Y, )</code>. The value range of expertOffsets is [0, ExpertNumPerToken-1].</td>
    <td>INT32</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>actualTokenNum</td>
    <td>Input</td>
    <td>Total number of tokens actually sent by the current card. This is a 1D Tensor with shape <code>(1, )</code>. The value of actualTokenNum is in [0, Y].</td>
    <td>INT64</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>attnRankTable</td>
    <td>Optional input</td>
    <td>Maps each Attention Worker to its card ID.
    <br>With a mapping table, the target rank is attnRankTable[sessionId]. The table length is in [1, worldSize), and target ranks must be distinct and different from the sender.
    <br>Without a table, the target rank is sessionId and must differ from the sender.</td>
    <td>INT32</td>
    <td>ND (non-contiguous Tensors supported)</td>
    </tr>
    <tr>
    <td>group</td>
    <td>Attribute</td>
    <td>Communicator name (expert parallelism). The string length is in [1, 128).</td>
    <td>STRING</td>
    <td>-</td>
    </tr>
    <tr>
    <td>worldSize</td>
    <td>Attribute</td>
    <td>Communicator size. The value range is [2, 1024].</td>
    <td>INT64</td>
    <td>-</td>
    </tr>
    <tr>
    <td>tokenInfoTableShape</td>
    <td>Attribute</td>
    <td>Size of the token information list, including the number of microBatches (microBatchNum), the batch size (Bs), and the number of experts per token (ExpertNumPerToken).</td>
    <td>INT32</td>
    <td>-</td>
    </tr>
    <tr>
    <td>tokenDataShape</td>
    <td>Attribute</td>
    <td>Token data shape (microBatchNum, Bs, ExpertNumPerToken, HS). HS determines the reserved capacity.</td>
    <td>INT32</td>
    <td>-</td>
    </tr>
    <tr>
    <td>cclBufferSize</td>
    <td>Attribute</td>
    <td>Total size of the local FFN CCL buffer in bytes. It must be positive and large enough to hold the information table and data sent by <code>attention_to_ffn</code>. The <code>get_ffn_to_attention_ccl_buffer_size</code> function returns a conservative estimate rounded up to a multiple of 2 MiB.</td>
    <td>INT64</td>
    <td>-</td>
    </tr>

  </tbody>
</table>

## Constraints

- All ranks use the same `group`, `worldSize`, `tokenInfoTableShape`, and `tokenDataShape`. Each rank sets `cclBufferSize` to its registered local window size.
- On each FFN rank, `cclBufferSize` must cover the information table and data sent by `attention_to_ffn`. Use `get_ffn_to_attention_ccl_buffer_size` to estimate the required size. A custom Attention window must have room for the FFN worker mask, completion flags, and returned FP16/BF16 data. If supplied, `attnRankTable` must have one entry per Attention worker, with `0 < N < worldSize` for `N` workers.
- All ranks must initialize their MC2 contexts before the first call.
- A call may submit several micro-batches for one layer. The sender sets completion flags only for the destination ranks and micro-batches for which it writes token data in that call.
- The Attention worker must keep its context, window, and communicator valid while the FFN worker executes.
- The communication memory must be destroyed only after the receiving operator finishes execution. Otherwise, the source and destination addresses of the URMA write become invalid, causing data loss, write exceptions, or service hangs. This operator asynchronously writes token data and flags into the window on the Attention side through a one-way URMA write. The return of the operator on the sending side does not indicate that the peer has finished consuming the data.
- The shape values must satisfy the following constraints:
    - `Y` indicates the maximum number of tokens that the current rank needs to dispatch.
    - `tokenInfoTableShape` is `[microBatchNum, BS, expertNumPerToken]`, and `tokenDataShape` is `[microBatchNum, BS, expertNumPerToken, HS]`. The first three dimensions of the two shapes must be identical.
    - The value range of `BS` is `[1, 512]`.
    - `expertNumPerToken` indicates the total number of experts per token (including shared experts), with the value range `[1, 20]`.
    - `H` indicates the hidden size, with the value range `[1024, 8192]`.
    - `HS` determines the capacity reserved for the payload and communication window, with `H <= HS <= 8320`.
    - The value range of `microBatchNum` is `[1, 3]`.
    - The value range of `worldSize` is `[2, 1024]`.
- The optional `attnRankTable` is one-dimensional, with length in `[1, worldSize)` and target ranks in `[0, worldSize)`.
- Within the same target rank, multiple valid tokens must not map to the same `(microBatchId, tokenId, expertOffset)` slot. Otherwise, the written results may overwrite each other.

The Attention receive window uses the following byte layout. In these formulas, `world_size` denotes `worldSize`. `AttentionToFfnBuffer.create_schedule_context` checks that the window holds at least `dataOffset + returnDataSize` bytes.

- `mask_bytes = AlignUp(microBatchNum × world_size, 4)`. The mask uses one byte per rank per micro-batch. Padding is added only at the end of the entire mask to reach a 4-byte boundary.
- `flagSize = microBatchNum × world_size × 8 × 4`. The completion flags start at offset `mask_bytes` and form an int32 array of shape `[microBatchNum, world_size, 8]`.
- `dataOffset = mask_bytes + AlignUp(flagSize, 512)`.
- `returnDataSize = microBatchNum × BS × expertNumPerToken × H × 2`. Returned rows are stored contiguously using the actual hidden size `H`.

For `microBatchNum=1`, `world_size=64`, `BS=1`, and `expertNumPerToken=1`, the mask occupies 64 bytes and the completion slots occupy 2048 bytes. Return data starts at byte 2112.

The payload region does not occupy the communication window, and the Python wrapper grows it as needed before sending. Communication from a previous invocation may still be reading a payload slot, so the caller must coordinate slot reuse.

The local FFN window receives data from `attention_to_ffn`. If you supply a custom window, allocate enough space for the incoming information table and data. Use `get_ffn_to_attention_ccl_buffer_size` to estimate the required capacity.


- Communicator usage constraints:
    - No other operators are allowed in the communicator of the FFNToAttentionV2 operator.


## Calling Instructions

| Calling Method  | Sample Code                                  | Description                                                     |
| :--------: | :----------------------------------------: | :-------------------------------------------------------: |
| PyTorch API call | - | Calls the ffn_to_attention operator through the [ffn_to_attention](docs/torchapi_ffn_to_attention_en.md) PyTorch API. |
