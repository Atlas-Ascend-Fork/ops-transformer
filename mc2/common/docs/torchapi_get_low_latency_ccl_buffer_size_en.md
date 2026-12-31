# get_low_latency_ccl_buffer_size

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-22T13:12:03.516Z -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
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

    This API must be used together with [low_latency_dispatch](torchapi_low_latency_dispatch_en.md) and [low_latency_combine](torchapi_low_latency_combine_en.md) to compute the size (unit: MB) of the HCCL communication buffer required by the dispatch_v3 and combine_v3 operators. This API is a static method and can be called before `MoeDistributeBuffer` is initialized.

<!-- npu="950" id7 -->
- For <term>Ascend 950PR&950DT products</term>, passing `comm_alg="hierarchy"` to `get_low_latency_ccl_buffer_size` raises `ValueError`.
<!-- end id7 -->

- **Formula**:

  - Compute the actual token length:

        $$token\_actual\_len = Align32(hidden * max\_out\_dtype\_size) + scale\_expand\_index\_buffer$$

        where max_out_dtype_size is the size of the token data type in bytes, and scale_expand_index_buffer is scale (32B) + expand_idx (3 × 4B)

        For <term>Ascend 950PR&950DT products</term>, use the larger of the result above and `Align32(Align32(hidden * max_out_dtype_size) + hidden * 4) + 12B(expand_idx) + 4B(expert scale)`.

  - Compute the size required for each token in the dispatch phase based on `comm_alg`:

        Use this formula when `comm_alg` is "fullmesh_v2" or when it is "" on <term>Ascend 950PR&950DT products</term>.

        $$token\_need\_size\_dispatch = Align480(token\_actual\_len) / full\_mesh\_data\_align * win\_addr\_align$$

        Use this formula when `comm_alg` is "fullmesh_v1" or when it is "" on other platforms.

        $$token\_need\_size\_dispatch = Align512(token\_actual\_len)$$

  - Compute the size required for each token in the combine phase:

        $$token\_need\_size\_combine = Align512(hidden * max\_out\_dtype\_size)$$

        For <term>Ascend 950PR&950DT products</term>, use 480B data alignment in the combine phase.

        $$token\_need\_size\_combine = Align480(hidden * max\_out\_dtype\_size) / full\_mesh\_data\_align * win\_addr\_align$$

        where full_mesh_data_align is 480B alignment and win_addr_align is 512B alignment

  - Compute the ccl_buffer_size:

        $$dispatch\_buffer\_size = 2 * num\_max\_dispatch\_tokens\_per\_rank * token\_need\_size\_dispatch * world\_size * local\_moe\_expert\_num$$
        $$combine\_buffer\_size = 2 * num\_max\_dispatch\_tokens\_per\_rank * token\_need\_size\_combine * (topk + num\_shared\_expert)$$
        $$ccl\_buffer\_size = Align2(Align1MB(dispatch\_buffer\_size + combine\_buffer\_size + 1MB) / 1MB) / 2$$

        For <term>Ascend 950PR&950DT products</term>, add `world_size * 1024B` to the total before rounding to reserve space for rank offsets.
  <!-- npu="950" id17 -->
  - For <term>Ascend 950PR&950DT products</term>, when `max_bs > 512`:
    $$
    ccl\_buffer\_size = Ceil(dispatch\_window\_size + combine\_window\_size + rank\_offset\_size, 2 * 1MB)
    $$
    where `rank_offset_size = world_size * 1024`, `1MB = 1024 * 1024 B`, `peers = world_size - 1`, `Ceil(x, N) = (x + N - 1) // N`, and `AlignN(x) = Ceil(x, N) * N`; `ccl_buffer_size` is the HCCL communicator buffer configuration size in MB, and the actual allocated window is twice this value. The default window reserves `rank_offset_size` only once. Each rank starts at a byte offset of `rank_id * 1024`. A custom window uses the same estimate with no address offset.
    - Dispatch region:
      $$
      dispatch\_window\_size = Align512(1MB + count\_window\_size + peers * (768 * hidden + peer\_overhead\_bytes))
      $$
      where `1KB = 1024 B`, `count_window_size = 32KB` reserves two expert count banks, and `peer_overhead_bytes = 20KB` covers polling, routing, notifications, and padding per peer. Each peer has 3 slots of 128 rows. Each token and its scales together must fit in `2 * hidden` bytes per row (`768 = 3 * 128 * 2`).
    - Combine region:
      $$
      \begin{aligned}
      routes &= \begin{cases}
          topk + num\_shared\_expert, & num\_shared\_expert\_ranks > 0 \\
          topk, & num\_shared\_expert\_ranks = 0
      \end{cases} \\
      rows &= max\_bs * routes \\
      peers &= world\_size - 1 \\
      progress\_bytes &= 64 * world\_size * Ceil(rows, 1024) \\
      flag\_bytes &= 32 * peers * Ceil(rows, 128) \\
      index\_bytes &= 4 * rows * peers \\
      combine\_state\_window\_size &= max(32 * rows, progress\_bytes + flag\_bytes + index\_bytes) \\
      combine\_window\_size &= Align512(combine\_state\_window\_size) + rows * Align32(2 * hidden)
      \end{aligned}
      $$
      The state area uses the larger of the per-row flags (`32 * rows` bytes) and the combined storage for progress, block flags, and routing indices. The data area uses the FP16/BF16 upper bound of `2 * hidden` bytes per row, which also covers INT8/MXFP8 data and scales.
  <!-- end id17 -->

## Function Prototype

```python
MoeDistributeBuffer.get_low_latency_ccl_buffer_size(world_size, num_max_dispatch_tokens_per_rank, hidden, num_moe_expert, topk, num_shared_expert=0, num_shared_expert_ranks=0, comm_alg="") -> int
```

## Mandatory

<table style="undefined;table-layout: fixed; width:1200px"><colgroup>
<col style="width: 120px">
<col style="width: 120px">
<col style="width: 100px">
<col style="width: 300px">
<col style="width: 120px">
<col style="width: 200px">
</colgroup>
<thead>
<tr>
    <th>Parameter</th>
    <th>Type</th>
    <th>Optional/Required</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Dimension (shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>world_size</td>
        <td>int</td>
        <td>Required</td>
        <td>Size of the communicator. The range is [2, 768] on <term>Atlas A3 products</term> and [2, 1024] on <term>Ascend 950PR&950DT products</term>.</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>num_max_dispatch_tokens_per_rank</td>
        <td>int</td>
        <td>required</td>
        <td>Number of tokens on each device. If BS differs across ranks, this parameter indicates the maximum BS size.</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>hidden</td>
        <td>int</td>
        <td>required</td>
        <td>Hidden size of the hidden layer. Value range: [1024, 8192].</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>num_moe_expert</td>
        <td>int</td>
        <td>Required</td>
        <td>Number of MoE experts. The range is [1, 1024] on <term>Atlas A3 products</term> and [1, 2048] on <term>Ascend 950PR&950DT products</term>. The value must satisfy num_moe_expert % (world_size - num_shared_expert_ranks) = 0.</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>topk</td>
        <td>int</td>
        <td>Required</td>
        <td>Number of experts selected by topK. On <term>Ascend 950PR&950DT products</term>, 0 < K ≤ 32 when `comm_alg` is "fullmesh_v2" or "". In other cases, 0 < K ≤ 16. Calls to the paired operators also require 0 < K ≤ num_moe_expert + zero_expert_num + copy_expert_num + const_expert_num.</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>num_shared_expert</td>
        <td>int</td>
        <td>Optional</td>
        <td>Indicates the number of shared experts. A shared expert can be replicated and deployed on multiple devices. Value range: [0, 4]. 0 indicates no shared expert. Default value: 0.</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>num_shared_expert_ranks</td>
        <td>int</td>
        <td>optional</td>
        <td>Number of shared expert devices. The value must satisfy world_size - num_shared_expert_ranks > 0. Default value: 0.</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>comm_alg</td>
        <td>str</td>
        <td>optional</td>
        <td>Communication algorithm. Value range: "fullmesh_v1", "fullmesh_v2", or "" (default).</td>
        <td>str</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## Returns

<table style="undefined;table-layout: fixed; width:1200px"><colgroup>
<col style="width: 120px">
<col style="width: 120px">
<col style="width: 100px">
<col style="width: 300px">
<col style="width: 120px">
<col style="width: 200px">
</colgroup>
<thead>
<tr>
    <th>Parameter</th>
    <th>Parameter Type</th>
    <th>Optional/Required</th>
    <th>Description</th>
    <th>Data Type</th>
    <th>Dimension (shape)</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>ccl_buffer_size</td>
        <td>int</td>
        <td>Required</td>
        <td>Represents the size of the computed ccl_buffer_size, in MB.</td>
        <td>int</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## Constraints

- This API is supported in training and inference use cases.
- This API can be called in single-operator mode and torchair graph mode.
- get_low_latency_ccl_buffer_size, low_latency_dispatch, and low_latency_combine must be used together.
- The "/" in the formulas in this document indicates integer division.

Variables:

- BS: batch sequence size, that is, the number of tokens finally output by the local device.
    <!-- npu="A3" id15 -->
    - <term>Atlas A3 products</term>: 0<BS≤512; when comm_alg is "fullmesh_v2", 0<BS≤256.
    <!-- end id15 -->
    <!-- npu="950" id16 -->
    - <term>Ascend 950PR&950DT products</term>: BS>0.
    <!-- end id16 -->
- max_bs: single-device BS capacity upper bound, equal to `num_max_dispatch_tokens_per_rank`.

list[Tensor] length / transpose or not / non-contiguous tensor support:

This API has no tensor inputs.

## Deterministic Computation

Defaults to a deterministic implementation.

## Example

- Call in single-operator mode:

  ```python
  import os
  import torch
  import torch_npu
  from cann_ops_transformer.ops import MoeDistributeBuffer

  # 1. Prepare the communicator and operator specification parameters.
  server_num = 1
  dev_num = 16
  world_size = server_num * dev_num
  shared_expert_num = 1
  shared_expert_rank_num = 1  # Number of shared expert devices.
  num_experts = 30  # Number of MoE experts.
  bs = 8  # Number of tokens.
  h = 7168  # Length of each token.
  k = 8
  comm_alg = "fullmesh_v1"

  # 2. Call the static method to compute the CCL communication buffer size required by dispatch/combine (in MB).
  buffer_size = MoeDistributeBuffer.get_low_latency_ccl_buffer_size(world_size, bs, h, num_experts, k,\
      shared_expert_num, shared_expert_rank_num, comm_alg)

  # 3. Write the computation result to the HCCL_BUFFSIZE environment variable for use in subsequent low_latency_dispatch/low_latency_combine calls.
  os.environ['HCCL_BUFFSIZE'] = str(buffer_size)
  print(f"buffer_size is {buffer_size}")
  print("run ccl_buffer_size success.")
  ```
