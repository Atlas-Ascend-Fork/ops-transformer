# get_low_latency_ccl_buffer_size

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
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

    需与[low_latency_dispatch](torchapi_low_latency_dispatch.md)和[low_latency_combine](torchapi_low_latency_combine.md)配套使用，用于计算dispatch_v3和combine_v3算子所需的HCCL通信buffer_size大小（单位：MB）。该接口为静态方法，可在初始化`MoeDistributeBuffer`前调用。

<!-- npu="950" id7 -->
- 对于<term>Ascend 950PR&950DT系列产品</term>，`get_low_latency_ccl_buffer_size` 的 `comm_alg` 不支持取值 `"hierarchy"`。传入该取值会抛出 `ValueError`。
<!-- end id7 -->

- **计算公式**：

  - 计算token实际长度：

      $$
      token\_actual\_len = Align32(hidden * max\_out\_dtype\_size) + scale\_expand\_index\_buffer
      $$

    其中max_out_dtype_size为token类型转换为字节数，scale_expand_index_buffer为scale（32Byte）+ expand_idx（3 × 4Byte）。

    <!-- npu="950" id8 -->
    对于<term>Ascend 950PR&950DT系列产品</term>，按scales最大占位（`hidden * 4B`）计算，`token_actual_len`取上式与`Align32(Align32(hidden * max_out_dtype_size) + hidden * 4) + 12B(expand_idx) + 4B(expert scale)`中的较大值。
    <!-- end id8 -->

  - 根据`comm_alg`计算dispatch阶段每个token所需大小：

     <!-- npu="950" id9 -->
     若`comm_alg`为“fullmesh_v2”，或在<term>Ascend 950PR&950DT系列产品</term>上为“”：
     <!-- end id9 -->

      $$
      token\_need\_size\_dispatch = Align480(token\_actual\_len) / full\_mesh\_data\_align * win\_addr\_align
      $$

     若`comm_alg`为“fullmesh_v1”，或在其他平台上为“”：

      $$
      token\_need\_size\_dispatch = Align512(token\_actual\_len)
      $$

  - 计算combine阶段每个token所需大小：

      $$
      token\_need\_size\_combine = Align512(hidden * max\_out\_dtype\_size)
      $$

      <!-- npu="950" id10 -->
      对于<term>Ascend 950PR&950DT系列产品</term>，combine阶段按480B对齐：
      <!-- end id10 -->

      $$
      token\_need\_size\_combine = Align480(hidden * max\_out\_dtype\_size) / full\_mesh\_data\_align * win\_addr\_align
      $$

      其中，full_mesh_data_align为480Byte对齐，win_addr_align为512Byte对齐。

  - 计算ccl_buffer_size大小：

      $$
      dispatch\_buffer\_size = 2 * num\_max\_dispatch\_tokens\_per\_rank * token\_need\_size\_dispatch * world\_size * local\_moe\_expert\_num
      $$

      $$
      combine\_buffer\_size = 2 * num\_max\_dispatch\_tokens\_per\_rank * token\_need\_size\_combine * (topk + num\_shared\_expert)
      $$

      $$
      ccl\_buffer\_size = Align2(Align1MB(dispatch\_buffer\_size + combine\_buffer\_size + 1MB) / 1MB) / 2
      $$

      <!-- npu="950" id11 -->
      对于<term>Ascend 950PR&950DT系列产品</term>，上式中还需加入 `world_size * 1024B` 的 rank offset 预留。
      <!-- end id11 -->
  <!-- npu="950" id17 -->
  - 对于<term>Ascend 950PR&950DT系列产品</term>，当`max_bs > 512`时：
    $$
    ccl\_buffer\_size = Ceil(dispatch\_window\_size + combine\_window\_size + rank\_offset\_size, 2 * 1MB)
    $$
    其中，`rank_offset_size = world_size * 1024`，`1MB = 1024 * 1024 B`，`peers = world_size - 1`，`Ceil(x, N) = (x + N - 1) // N`，`AlignN(x) = Ceil(x, N) * N`；`ccl_buffer_size`为HCCL通信缓存区配置大小（单位MB，实际窗口大小为该值的2倍）。默认窗口只扣除一次`rank_offset_size`，各rank实际偏移为`rank_id * 1024`字节。自建窗口沿用该容量估算，起始地址不偏移。
    - Dispatch区：
      $$
      dispatch\_window\_size = Align512(1MB + count\_window\_size + peers * (768 * hidden + peer\_overhead\_bytes))
      $$
      其中，`1KB = 1024 B`，`count_window_size = 32KB`为两组专家计数的预留大小，`peer_overhead_bytes = 20KB`为每个远端rank的轮询状态、路由信息、通知和对齐预留大小。每个远端rank有3个槽，每槽128行，每行token与随行scales合计不得超过`2 * hidden`字节，因此`768 = 3 * 128 * 2`。
    - Combine区：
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
      其中，`32 * rows`为逐行标记区大小，`progress_bytes`、`flag_bytes`和`index_bytes`分别为进度、分块标记和路由下标所需的字节数。两种布局共用状态区，取较大值。数据区按FP16/BF16每行`2 * hidden`字节的上界预留，包含INT8/MXFP8数据及其scale。
  <!-- end id17 -->

## 函数原型

```python
MoeDistributeBuffer.get_low_latency_ccl_buffer_size(world_size, num_max_dispatch_tokens_per_rank, hidden, num_moe_expert, topk, num_shared_expert=0, num_shared_expert_ranks=0, comm_alg="") -> int
```

## 参数说明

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
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度（shape）</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>world_size</td>
        <td>int</td>
        <td>必选</td>
        <td>表示通信域的大小。</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>num_max_dispatch_tokens_per_rank</td>
        <td>int</td>
        <td>必选</td>
        <td>表示每张卡上的token数量。当每个rank的BS不同时，最大的BS大小。</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>hidden</td>
        <td>int</td>
        <td>必选</td>
        <td>表示hidden size隐藏层大小。取值范围[1024, 8192]。</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>num_moe_expert</td>
        <td>int</td>
        <td>必选</td>
        <td>MoE专家数量。并且满足以下条件：num_moe_expert % (world_size - num_shared_expert_ranks) = 0。</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>topk</td>
        <td>int</td>
        <td>必选</td>
        <td>表示选取topK个专家。配套算子调用还需满足0 < K ≤ num_experts + zero_expert_num + copy_expert_num + const_expert_num。</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>num_shared_expert</td>
        <td>int</td>
        <td>可选</td>
        <td>表示共享专家数量，一个共享专家可以复制部署到多个卡上。取值范围[0, 4]，0表示无共享专家，默认值为0。</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>num_shared_expert_ranks</td>
        <td>int</td>
        <td>可选</td>
        <td>表示共享专家卡数量。必须满足world_size - num_shared_expert_ranks > 0，默认值为0。</td>
        <td>int</td>
        <td>-</td>
    </tr>
    <tr>
        <td>comm_alg</td>
        <td>str</td>
        <td>可选</td>
        <td>表示通信算法。支持取值：“fullmesh_v1”、“fullmesh_v2”或“”（默认）。</td>
        <td>str</td>
        <td>-</td>
    </tr>
</tbody>
</table>

<!-- npu="A3" id14 -->
- 对于<term>Atlas A3系列产品</term>：
  - world_size：取值范围为[2, 768]。
  - num_moe_expert：取值范围为[1, 1024]。
  - topk：`comm_alg`为“fullmesh_v1”或“”时，取值范围为0 < K ≤ 16。`comm_alg`为“fullmesh_v2”时，取值范围为0 < K ≤ 12。
<!-- end id14 -->
<!-- npu="950" id12 -->
- 对于<term>Ascend 950PR&950DT系列产品</term>：
  - world_size：取值范围为[2, 1024]。
  - num_moe_expert：取值范围为[1, 2048]。
  - topk：`comm_alg`为“fullmesh_v1”时，取值范围为0 < K ≤ 16。`comm_alg`为“fullmesh_v2”或“”时，取值范围为0 < K ≤ 32。
<!-- end id12 -->

## 返回值说明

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
    <th>参数名</th>
    <th>参数类型</th>
    <th>可选/必选</th>
    <th>描述</th>
    <th>数据类型</th>
    <th>维度（shape）</th>
</tr>
</thead>
<tbody>
    <tr>
        <td>ccl_buffer_size</td>
        <td>int</td>
        <td>必选</td>
        <td>表示计算得到的ccl_buffer_size大小，单位为MB。</td>
        <td>int</td>
        <td>-</td>
    </tr>
</tbody>
</table>

## 约束说明

- 该接口支持训练、推理场景下使用。
- 该接口支持单算子模式和torchair图模式调用。
- get_low_latency_ccl_buffer_size、low_latency_dispatch和low_latency_combine必须配套使用。
- 本文公式中的“/”表示整除。
<!-- npu="950" id13 -->
- 对于<term>Ascend 950PR&950DT系列产品</term>，local_moe_expert_num \* world_size应满足0 < local_moe_expert_num \* world_size ≤ 4096；其他平台应满足0 < local_moe_expert_num * world_size ≤ 2048。
<!-- end id13 -->

变量说明：

- BS：表示batch sequence size，即本卡最终输出的token数量。
    <!-- npu="A3" id15 -->
    - <term>Atlas A3系列产品</term>：取值范围为 0< BS ≤ 512；`comm_alg`取值“fullmesh\_v2”时，取值范围为 0< BS ≤ 256。
    <!-- end id15 -->
    <!-- npu="950" id16 -->
    - <term>Ascend 950PR&950DT系列产品</term>：BS > 0。
    <!-- end id16 -->
- max_bs：表示单卡BS容量上限，取`num_max_dispatch_tokens_per_rank`。

- list[Tensor]长度 / 是否转置 / 是否支持非连续Tensor：本接口无张量入参。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用：

  ```python
  import os
  import torch
  import torch_npu
  from cann_ops_transformer.ops import MoeDistributeBuffer

  # 1. 准备通信域与算子规格参数
  server_num = 1
  dev_num = 16
  world_size = server_num * dev_num
  shared_expert_num = 1
  shared_expert_rank_num = 1  # 共享专家卡数
  num_experts = 30  # moe专家数
  bs = 8  # token数量
  h = 7168  # 每个token的长度
  k = 8
  comm_alg = "fullmesh_v1"

  # 2. 静态方法调用，计算dispatch/combine所需的CCL通信buffer大小（单位MB）
  buffer_size = MoeDistributeBuffer.get_low_latency_ccl_buffer_size(world_size, bs, h, num_experts, k,\
      shared_expert_num, shared_expert_rank_num, comm_alg)

  # 3. 将计算结果写入HCCL_BUFFSIZE环境变量，供后续low_latency_dispatch/low_latency_combine使用
  os.environ['HCCL_BUFFSIZE'] = str(buffer_size)
  print(f"buffer_size is {buffer_size}")
  print("run ccl_buffer_size success.")
  ```
