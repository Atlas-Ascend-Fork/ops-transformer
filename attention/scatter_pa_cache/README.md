# ScatterPaCache

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                             |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                             |    √     |
| <term>Atlas A3系列产品</term>     |    ×     |
| <term>Atlas A2系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2推理产品</term>                      |    ×     |
| <term>Atlas推理系列产品</term>                             |    ×     |
| <term>Atlas训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：更新KCache中指定位置的key。

- 输入输出场景根据构造的参数来区别，支持以下场景，其中场景一没有compress_lens、seq_lens、compress_seq_offset这三个可选参数，场景三没有compress_seq_offset可选参数。

- 计算公式：
  - 场景一：

    ```python
    key:[batch * seq_len, num_head, k_head_size]
    key_cache:[num_blocks, block_size, num_head, k_head_size]
    slot_mapping:[batch * seq_len]
    cache_mode:"Norm"
    ```

    $$
    key_cache = slot_mapping(key)
    $$

  - 场景二：

    ```python
    key:[batch, seq_len, num_head, k_head_size]
    key_cache:[num_blocks, block_size, 1, k_head_size]
    slot_mapping:[batch, num_head]
    compress_lens:[batch, num_head]
    compress_seq_offset:[batch * num_head]
    seq_lens:[batch]
    cache_mode:"Norm"
    ```

    $$
    \begin{aligned}
    key_cache =\ & slot_mapping(key[: compress_seq_offset], \\
    & ReduceMean(key[compress_seq_offset : compress_seq_offset + compress_lens]), \\
    & key[compress_seq_offset + compress_lens : seq_lens])
    \end{aligned}
    $$

  - 场景三：

    ```python
    key:[batch, seq_len, num_head, k_head_size]
    key_cache:[num_blocks, block_size, 1, k_head_size]
    slot_mapping:[batch, num_head]
    compress_lens:[batch * num_head]
    seq_lens:[batch]
    cache_mode:"Norm"
    ```

    $$
    key_cache = slot_mapping(key[seq_lens - compress_lens : seq_lens])
    $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>key</td>
      <td>输入</td>
      <td>待更新的key值，公式中的key。</td>
      <td>FLOAT16、FLOAT、BFLOAT16、INT8、UINT8、INT16、UINT16、INT32、UINT32、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1、FLOAT4_E1M2</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>key_cache</td>
      <td>输入/输出</td>
      <td>需要更新的key_cache，公式中的key_cache。</td>
      <td>与key一致。</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>slot_mapping</td>
      <td>输入</td>
      <td>key的每个token在cache中的存储偏移，公式中的slot_mapping。</td>
      <td>INT32、INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>compress_lens</td>
      <td>可选输入</td>
      <td>压缩量，公式中的compress_lens。</td>
      <td>与slot_mapping一致。</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>compress_seq_offset</td>
      <td>可选输入</td>
      <td>每个batch中每个head的压缩起点，公式中的compress_seq_offset。</td>
      <td>与slot_mapping一致。</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seq_lens</td>
      <td>可选输入</td>
      <td>每个batch的实际seq_lens，公式中的seq_lens。</td>
      <td>与slot_mapping一致。</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>cache_mode</td>
      <td>可选属性</td>
      <td>表示key_cache的内存排布格式，默认值为Norm，取值含义见约束说明。</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 参数说明中shape使用的变量说明如下：
  - batch：当前输入的序列数量（一次处理的样本数），取值为正整数。
  - seq_len：序列的长度，取值为正整数。
  - num_head：多头注意力中“头”的数量，取值为正整数。
  - k_head_size：每个注意力头中key的特征维度（单头key的长度），取值为正整数。
  - num_blocks：key_cache中预分配的块总数，用于存储所有序列的key数据，取值为正整数。
  - block_size：每个缓存块包含的token数量，取值为正整数。
- 输入shape限制：
  - slot_mapping支持空Tensor。当key是3维时，shape为[batch * seq_len]；当key是4维时，shape为[batch, num_head]。
- 输入值域限制（以下公式中的求和均覆盖所有batch和head对应的元素）：
  - slot_mapping的取值范围[0, num_blocks * block_size - 1]，且slot_mapping内的元素值不能重复，重复时不保证正确性。
  - 场景二：seq_lens和compress_lens里面的每个元素值必须满足公式：`reduceSum(seq_lens[i] - compress_lens[i] + 1) <= num_blocks * block_size`，且每个写入区间需满足：`slot_mapping[b][h] >= 0`，`slot_mapping[b][h] + seq_lens[b] - compress_lens[b][h] + 1 <= num_blocks * block_size`。
  - 场景三：compress_lens里面的每个元素值必须满足公式：`reduceSum(compress_lens[i]) <= num_blocks * block_size`，且每个写入区间需满足：`slot_mapping[b][h] >= 0`，`slot_mapping[b][h] + compress_lens[b * num_head + h] <= num_blocks * block_size`。
- 输入数据类型限制：HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E2M1、FLOAT4_E1M2仅支持key是3维的场景（对应场景一）。
- 输入属性限制：
  - key和key_cache的数据类型必须一致。
  - slot_mapping、compress_lens、compress_seq_offset、seq_lens的数据类型必须一致。
  - cache_mode为"Norm"（默认值）时，仅支持ND内存排布格式。
- 非连续场景：key、key_cache支持非连续tensor，但要求最后一维（尾轴）连续。

## 调用说明

| 调用方式  | 样例代码                                                     | 说明                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn接口 | [test_aclnn_ScatterPaCache](./examples/test_aclnn_scatter_pa_cache.cpp) | 通过[aclnnScatterPaCache](./docs/aclnnScatterPaCache.md)调用ScatterPaCache算子 |
