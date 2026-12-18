# ffn_to_attention

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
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

- **接口功能**：

  - ffn_to_attention算子将FFN Worker上的token数据发送至Attention Worker，用于MoE（Mixture of Experts）场景下Attention与FFN分离部署时的反向数据通信。算子根据每个token所属的Attention Worker索引，将FFN计算完成后的token数据路由回目标Attention Worker，完成FFN到Attention的数据回传。
  - 该算子提供了ffn_to_attention与get_buffer_for_ffn_to_attention等接口配套使用。
  - get_buffer_for_ffn_to_attention：用于封装输入参数并创建通信上下文（context），生成`context`、`ccl_buffer_size`等ffn_to_attention算子运行所需信息，返回buffer对象。

- **计算公式**：

  - 输入：
    - $\mathbf{X} \in \mathbb{R}^{\text{Y} \times \text{H}}$：FFN节点上的token数据矩阵，对应入参`x`。$\text{Y}$是本卡需要分发的最大token数量，$\text{H}$是隐藏层大小。
    - $\mathbf{S} \in \mathbb{Z}^{\text{Y}}$：每个token所属的Attention Worker索引，对应入参`session_ids`。提供映射表时，取值范围为[0, 表长)。省略映射表时，取值范围为[0, world_size)。
    - $\mathbf{MB} \in \mathbb{Z}^{\text{Y}}$：每个token的microBatch索引，对应入参`micro_batch_ids`。取值范围为$[0, \text{microBatchNum}-1]$。
    - $\mathbf{T} \in \mathbb{Z}^{\text{Y}}$：每个token在microBatch中的token索引，对应入参`token_ids`。取值范围为$[0, \text{BS}-1]$。
    - $\mathbf{EO} \in \mathbb{Z}^{\text{Y}}$：每个token在专家维度的偏移，对应入参`expert_offsets`。取值范围为$[0, \text{expertNumPerToken}-1]$。
    - $\text{N}$：本卡发送的实际token总数，对应入参`actual_token_num`。取值范围为$[0, \text{Y}]$。
  - 输出：
    - 无Host可见输出。数据通过HCCL窗口发送至目标Attention Worker，Attention Worker从该HCCL窗口中读取token数据。
  - 约定：
    - $\text{attnRankNum}$：Attention Worker数量。
    - $\text{ffnRankNum}$：FFN Worker数量。
    - $\text{microBatchNum}$：micro Batch数量。
    - $\text{expertNumPerToken}$：每个token对应的专家总数（含共享专家）。
    - $\text{HS}$：用于预留payload和通信窗口容量的隐藏层大小，满足$\text{HS} \ge \text{H}$。
- **计算说明**：

    **数据路由**

    对于FFN Worker上的每个token $\text{token}_i$（$i \in \{0, 1, \dots, \text{N}-1\}$），根据其所属的Attention Worker索引$\mathbf{S}[i]$，将token数据$\mathbf{x}_i$路由至目标Attention Worker。

    目标Attention Worker的Rank Id通过以下方式确定：
    - 若提供了`attn_rank_table`：$\text{toRankId}_i = \text{attnRankTable}[\mathbf{S}[i]]$。
    - 若未提供`attn_rank_table`（默认）：$\text{toRankId}_i = \mathbf{S}[i]$，即Attention Worker索引等于Rank Id。

    token数据写入目标Attention Worker CCL窗口中对应的数据区域，位置由$\mathbf{MB}[i]$（microBatch索引）、$\mathbf{T}[i]$（token索引）和$\mathbf{EO}[i]$（专家偏移）共同确定。

    $$\text{sendData}_i = \mathbf{x}_i \quad \in \mathbb{R}^{1 \times \text{H}}$$

    token数据以原始精度（FP16/BF16）直接传输，不支持量化。

## 函数原型

先用get_buffer_for_ffn_to_attention接口封装输入参数并创建通信上下文（buffer），再调用ffn_to_attention接口进行数据发送。

```python
get_buffer_for_ffn_to_attention(group, world_size, token_info_table_shape, token_data_shape, *, window_addr=None, window_size=None) -> FFNToAttentionBuffer
```

```python
ffn_to_attention(buffer, x, session_ids, micro_batch_ids, token_ids, expert_offsets, actual_token_num, *, attn_rank_table=None) -> None
```

## 参数说明

### get_buffer_for_ffn_to_attention

<table style="undefined;table-layout: fixed; width:840px"><colgroup>
<col style="width: 180px">
<col style="width: 140px">
<col style="width: 80px">
<col style="width: 440px">
</colgroup>
<thead>
<tr>
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>group</td>
        <td>torch.distributed.ProcessGroup</td>
        <td>必选</td>
        <td>EP通信域的ProcessGroup对象。</td>
    </tr>
    <tr>
        <td>world_size</td>
        <td>int</td>
        <td>必选</td>
        <td>通信域大小。</td>
    </tr>
    <tr>
        <td>token_info_table_shape</td>
        <td>List[int]</td>
        <td>必选</td>
        <td>Token信息表格的shape，长度为3，格式为<code>[microBatchNum, BS, expertNumPerToken]</code>。</td>
    </tr>
    <tr>
        <td>token_data_shape</td>
        <td>List[int]</td>
        <td>必选</td>
        <td>Token数据表格的shape，长度为4，格式为<code>[microBatchNum, BS, expertNumPerToken, HS]</code>。</td>
    </tr>
    <tr>
        <td>window_addr</td>
        <td>int</td>
        <td>可选</td>
        <td>本卡（FFN侧）通信窗口内存的设备地址，与<code>window_size</code>成对传入，须满足下文自定义通信窗口约束。默认值为None，表示由框架内部分配。</td>
    </tr>
    <tr>
        <td>window_size</td>
        <td>int</td>
        <td>可选</td>
        <td>本卡（FFN侧）通信窗口大小，单位为Bytes，须满足下文自定义通信窗口约束。与<code>window_addr</code>成对传入，默认值为None，表示由框架内部分配。</td>
    </tr>
</tbody>
</table>

`microBatchNum`须为1、2或3，且两个shape的前三维必须一致。每个token根据输入`micro_batch_ids[i]`写入对应槽位；一次调用可以包含多个microbatch。槽位复用前须由调用方确认上一轮通信不再读取该槽位。公开Python接口自动扩容；仅直接调用底层`torch.ops.cann_ops_transformer.npu_ffn_to_attention`时，需在捕获或发送前调用`buffer.ensure_payload_capacity(x.shape[0])`。

该接口返回<code>FFNToAttentionBuffer</code>对象，内部自动计算FFN侧CCL通信缓冲区大小（覆盖<code>attention_to_ffn</code>的下发接收区，作为算子<code>ccl_buffer_size</code>属性，等于实际注册的窗口大小；payload区不占用窗口），并创建通信上下文，供<code>ffn_to_attention</code>使用；传入<code>window_addr</code>和<code>window_size</code>时，本卡通信窗口以该地址和大小注册。本接口与<code>attention_to_ffn</code>共用注册tag以便对端rank查询本卡窗口。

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
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>数据格式</th>
    <th>维度（shape）</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>buffer</td>
        <td>FFNToAttentionBuffer</td>
        <td>必选</td>
        <td>由<a href="#get_buffer_for_ffn_to_attention">get_buffer_for_ffn_to_attention</a>创建的通信buffer。</td>
        <td>int32</td>
        <td>ND</td>
        <td>(contextSize,)</td>
    </tr>
    <tr>
        <td>x</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>本卡发送的token数据。</td>
        <td>FLOAT16、BFLOAT16</td>
        <td>ND</td>
        <td>(Y, H)</td>
    </tr>
    <tr>
        <td>session_ids</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>每个token所属的Attention Worker索引。提供映射表时，取值范围为<code>[0, 表长)</code>。省略映射表时，取值范围为<code>[0, world_size)</code>。</td>
        <td>int32</td>
        <td>ND</td>
        <td>(Y,)</td>
    </tr>
    <tr>
        <td>micro_batch_ids</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>每个token的microBatch索引。元素取值范围为<code>[0, microBatchNum-1]</code>。</td>
        <td>int32</td>
        <td>ND</td>
        <td>(Y,)</td>
    </tr>
    <tr>
        <td>token_ids</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>每个token在microBatch中的token索引。元素取值范围为<code>[0, BS-1]</code>。</td>
        <td>int32</td>
        <td>ND</td>
        <td>(Y,)</td>
    </tr>
    <tr>
        <td>expert_offsets</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>每个token在专家维度的偏移。元素取值范围为<code>[0, expertNumPerToken-1]</code>。</td>
        <td>int32</td>
        <td>ND</td>
        <td>(Y,)</td>
    </tr>
    <tr>
        <td>actual_token_num</td>
        <td>Tensor</td>
        <td>必选</td>
        <td>本卡发送的实际token总数。取值范围为<code>[0, Y]</code>。</td>
        <td>int64</td>
        <td>ND</td>
        <td>(1,)</td>
    </tr>
    <tr>
        <td>attn_rank_table</td>
        <td>Tensor</td>
        <td>可选</td>
        <td>映射每个Attention Worker对应的卡Id。传入时，表长为[1, world_size)，各目标rank不得重复。默认值为None，此时session_ids直接表示目标rank。</td>
        <td>int32</td>
        <td>ND</td>
        <td>(attnRankNum,)</td>
    </tr>
</tbody>
</table>

## 返回值说明

无返回值。数据通过HCCL窗口发送至目标Attention Worker，无host可见的输出Tensor。

## 约束说明

- 一次调用可提交同一层的多个微批次。发送端仅向本次实际写入token数据的目标卡和微批次发送完成标志。
- 各rank使用相同的`group`、`world_size`、`token_info_table_shape`和`token_data_shape`，不同层之间也须保持一致。`get_buffer_for_ffn_to_attention`将这些参数和本卡的`ccl_buffer_size`封装在buffer中。
- `ffn_to_attention`与`attention_to_ffn`使用相同的窗口注册标签。传入`attn_rank_table`时，其第0维须等于对端Attention工作节点数`N`，且满足`0 < N < world_size`。

**Attention侧接收窗口**

窗口依次存放`attention_to_ffn`写入的FFN工作节点掩码、`ffn_to_attention`写入的完成标志和FP16/BF16回传数据。以下大小和偏移量的单位均为字节。

- `mask_bytes = AlignUp(microBatchNum × world_size, 4)`。每个微批次的每个rank占1字节，整张mask表仅在末尾补齐至4字节边界。
- `flagSize = microBatchNum × world_size × 8 × 4`。完成标志区从偏移`mask_bytes`处开始，形状为`[microBatchNum, world_size, 8]`，元素类型为int32。
- `dataOffset = mask_bytes + AlignUp(flagSize, 512)`。
- `returnDataSize = microBatchNum × BS × expertNumPerToken × H × 2`。回传数据按实际隐藏维度`H`紧凑存放。

Attention侧窗口容量须满足`window_size >= dataOffset + returnDataSize`。`AttentionToFfnBuffer.create_schedule_context`按回传数据的实际隐藏维度`H`校验容量。

**FFN侧接收窗口**

`ccl_buffer_size`等于FFN本卡实际注册的窗口大小（字节），须覆盖`attention_to_ffn`下发的token信息表和数据区。`ffn_to_attention`的tiling仅检查该属性为正数。自定义窗口时，调用方须根据对端实际下发的布局保证容量充足。

同时省略`window_addr`和`window_size`时，框架按以下公式估算容量并分配、注册FFN本卡窗口。设`W = world_size - 1`、`M = microBatchNum`、`B = BS`、`E = expertNumPerToken`，`AlignUp(x, n)`表示将x向上对齐到n的倍数。

- 信息区大小为`I = AlignUp(W × M × (9 + B × E) × 4, 512)`。每个会话的每个微批次预留8个就绪标志和1个层索引。
- 数据区大小为`D = AlignUp(W × M × B × E × HS × 2, 512)`，按非量化模式下每个元素2字节估算。
- 注册容量为`ccl_buffer_size = AlignUp(I + D, 2 × 1024 × 1024)`，即按2MiB向上对齐。

payload区不占用通信窗口。复用槽位前，调用方须确认上一轮通信已结束对该槽位的读取。

- 自定义通信窗口约束（`window_addr`和`window_size`）：
  - 两个参数必须成对传入，且`window_addr > 0`、`window_size > 0`，`window_size`为本卡窗口内存的实际大小（字节），同时作为算子`ccl_buffer_size`。
  - FFN侧自定义窗口须覆盖对端下发的信息表和数据区。量化模式下每个元素占1字节，非量化模式下占2字节。无法确定对端量化模式时，可采用上述保守容量估算。
  - 窗口内存由调用方管理，需在`buffer.destroy()`之前保持有效；框架仅负责清零一次，不负责分配与释放。
  - 同一进程同一group下只应创建一个通信buffer（Attention Worker创建`attention_to_ffn`的buffer，FFN Worker创建`ffn_to_attention`的buffer）。

- 参数说明里shape格式说明：
  - `Y`：表示本卡需要分发的最大token数量。
  - `BS`：表示各Attention Worker上的token数，取值范围为0 < `BS` ≤ 512。
  - `H`：表示hidden size（隐藏层大小），取值范围为1024 ≤ `H` ≤ 8192。
  - `HS`：表示通信窗口中每个token槽位的长度，需满足`H ≤ HS ≤ 8320`。
  - `microBatchNum`：表示micro Batch数量，取值范围为1 ≤ `microBatchNum` ≤ 3。
  - `expertNumPerToken`：表示每个token对应的专家总数（含共享专家），取值范围为1 ≤ `expertNumPerToken` ≤ 20。
  - `attnRankNum`：表示Attention Worker数量，取值范围为0 < `attnRankNum` < `worldSize`。
  - `ffnRankNum`：表示FFN Worker数量，取值范围为0 < `ffnRankNum` < `worldSize`。
  - `sharedExpertNum`：表示共享专家数量，取值范围为0 ≤ `sharedExpertNum` ≤ 4。
  - `worldSize`：通信域大小，取值区间[2, 1024]。

- 通信域使用约束：
  - ffn_to_attention算子的通信域中不允许有其他算子。
  - 通信域各节点的驱动版本应当相同。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用：

  下面示例展示了ffn_to_attention的完整调用流程：先初始化通信域，再用get_buffer_for_ffn_to_attention创建通信buffer，最后调用ffn_to_attention发送token数据。

  ```python
  import os
  import time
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
  microBatchNum = 3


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
      slots_per_micro_batch = BS * expertNumPerToken
      slots_per_rank = microBatchNum * slots_per_micro_batch
      mask_bytes = (microBatchNum * WORLD_SIZE + 3) // 4 * 4
      flag_offset = mask_bytes
      flag_bytes = microBatchNum * WORLD_SIZE * 8 * 4
      data_offset = flag_offset + (flag_bytes + 511) // 512 * 512

      # 步骤1：准备本卡通信窗口内存并创建通信buffer。
      # Attention卡窗口依次存放attention_to_ffn写入的掩码、ffn_to_attention写入的完成标志和回传数据。
      # FFN卡窗口需容纳attention_to_ffn的下发接收区，此处按保守容量
      # （world_size - 1个会话、非量化宽度）手工计算。
      if rank < ATTENTION_WORKER_NUM:
          info_size = flag_bytes
          data_size = microBatchNum * BS * expertNumPerToken * H * 2
      else:
          # infoTableLastDim与attention_to_ffn的ffn_token_info_table_shape最后一维一致。
          max_sessions = WORLD_SIZE - 1
          info_table_last_dim = 9 + BS * expertNumPerToken
          info_size = max_sessions * microBatchNum * info_table_last_dim * 4
          data_size = max_sessions * microBatchNum * BS * expertNumPerToken * HS * 2
      # 信息区和数据区分别按512B向上对齐，再将总量按2MiB向上对齐。
      info_size = (info_size + 511) // 512 * 512
      data_size = (data_size + 511) // 512 * 512
      window_size = info_size + data_size
      if rank < ATTENTION_WORKER_NUM:
          window_size += flag_offset
      window_size = (
          (window_size + 2 * 1024 * 1024 - 1) // (2 * 1024 * 1024) * (2 * 1024 * 1024)
      )
      # 本卡窗口内存由调用方管理，需在buffer销毁前保持有效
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
      dist.barrier(group=ep_group)

      # FFN Worker发送token数据至Attention Worker
      if rank >= ATTENTION_WORKER_NUM:
          # 步骤2：构造输入数据
          # 为每张目标卡的每个微批次指定一个FFN发送端，覆盖部分rank无数据的情况。
          route_indices = torch.arange(
              ATTENTION_WORKER_NUM * slots_per_rank, dtype=torch.int64, device="npu",
          )
          source_workers = (route_indices // slots_per_micro_batch) % FFN_WORKER_NUM
          route_indices = route_indices[source_workers == rank - ATTENTION_WORKER_NUM]
          tokens_per_rank = route_indices.numel()
          x = torch.full((tokens_per_rank, H), rank, dtype=torch.bfloat16, device="npu")
          session_ids = (route_indices // slots_per_rank).to(torch.int32)
          local_slots = route_indices % slots_per_rank
          micro_batch_ids = (local_slots // (BS * expertNumPerToken)).to(torch.int32)
          token_ids = ((local_slots // expertNumPerToken) % BS).to(torch.int32)
          expert_offsets = (local_slots % expertNumPerToken).to(torch.int32)
          actual_token_num = torch.tensor(
              [tokens_per_rank], dtype=torch.int64, device="npu"
          )
          attn_rank_table = torch.arange(
              ATTENTION_WORKER_NUM, dtype=torch.int32, device="npu"
          )

          # 步骤3：调用ffn_to_attention发送token数据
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
          torch_npu.npu.synchronize()
      else:
          flags = window[flag_offset:flag_offset + flag_bytes].view(torch.int32)
          flags = flags.reshape(microBatchNum, WORLD_SIZE, 8)
          micro_batches = torch.arange(slots_per_rank) // slots_per_micro_batch
          sources = (rank * microBatchNum + micro_batches) % FFN_WORKER_NUM + ATTENTION_WORKER_NUM
          expected_flags = torch.zeros((microBatchNum, WORLD_SIZE), dtype=torch.int64)
          expected_flags[micro_batches, sources] = 8
          deadline = time.monotonic() + 120
          while not torch.equal(flags.cpu().sum(dim=2), expected_flags):
              if time.monotonic() >= deadline:
                  raise TimeoutError(f"rank {rank}: completion flags did not match expected senders")
              time.sleep(0.001)
          received = window[data_offset:data_offset + slots_per_rank * H * 2]
          received = received.view(torch.bfloat16).reshape(slots_per_rank, H).cpu()
          expected = sources.to(torch.bfloat16).unsqueeze(1).expand(-1, H)
          torch.testing.assert_close(received, expected, rtol=0, atol=0)

      # 步骤4：收尾。销毁buffer前，调用方需确保通信不再读取payload槽位。
      dist.barrier(group=ep_group)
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
