# ScatterPaCache

English | [简体中文](./README.md)

## Product Support

| Product                                                         | Support Status |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                             |    √     |
| <term>Ascend 950PR&950DT products</term>                             |    √     |
| <term>Atlas A3 products</term>     |    ×     |
| <term>Atlas A2 products</term> |    ×     |
| <term>Atlas 200I/500 A2 inference products</term>                      |    ×     |
| <term>Atlas inference products</term>                             |    ×     |
| <term>Atlas training products</term>                              |    ×     |

## Description

- Operator function: Updates the key at the specified position in KCache.

- The input and output scenarios are distinguished by the constructed parameters. The following scenarios are supported. Scenario 1 does not include the three optional parameters compress_lens, seq_lens, and compress_seq_offset, and Scenario 3 does not include the optional parameter compress_seq_offset.

- Computation formula:
  - Scenario 1:

    ```python
    key:[batch * seq_len, num_head, k_head_size]
    key_cache:[num_blocks, block_size, num_head, k_head_size]
    slot_mapping:[batch * seq_len]
    cache_mode:"Norm"
    ```

    $$
    key_cache = slot_mapping(key)
    $$

  - Scenario 2:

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

  - Scenario 3:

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

## Parameter Description

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter Name</th>
      <th>Input/Output/Attribute</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Data Format</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>key</td>
      <td>Input</td>
      <td>Key value to be updated, which is key in the formula.</td>
      <td>FLOAT16, FLOAT, BFLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, FLOAT4_E1M2</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>key_cache</td>
      <td>Input/Output</td>
      <td>key_cache to be updated, which is key_cache in the formula.</td>
      <td>Consistent with key.</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>slot_mapping</td>
      <td>Input</td>
      <td>Storage offset of each token of key in the cache, which is slot_mapping in the formula.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>compress_lens</td>
      <td>Optional Input</td>
      <td>Compression length, which is compress_lens in the formula.</td>
      <td>Consistent with slot_mapping.</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>compress_seq_offset</td>
      <td>Optional Input</td>
      <td>Compression start point of each head in each batch, which is compress_seq_offset in the formula.</td>
      <td>Consistent with slot_mapping.</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seq_lens</td>
      <td>Optional Input</td>
      <td>Actual seq_lens of each batch, which is seq_lens in the formula.</td>
      <td>Consistent with slot_mapping.</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>cache_mode</td>
      <td>Optional attribute</td>
      <td>Indicates the memory layout format of key_cache. The default value is Norm. For the meaning of each value, see the constraints.</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
  </tbody></table>

## Constraints

- The variables used in the shapes in Parameter Description are described as follows:
  - batch: number of currently input sequences (number of samples processed at a time); the value is a positive integer.
  - seq_len: length of a sequence; the value is a positive integer.
  - num_head: number of heads in multi-head attention; the value is a positive integer.
  - k_head_size: feature dimension of key in each attention head (length of the key of a single head); the value is a positive integer.
  - num_blocks: total number of pre-allocated blocks in key_cache, used to store the key data of all sequences; the value is a positive integer.
  - block_size: number of tokens contained in each cache block; the value is a positive integer.
- Input shape restrictions:
  - slot_mapping supports empty tensors. When key is three-dimensional, the shape is [batch * seq_len]; when key is four-dimensional, the shape is [batch, num_head].
- Input value range restriction (the summation in the following formulas covers the elements of all batches and heads):
  - The value range of slot_mapping is [0, num_blocks * block_size - 1], and the element values in slot_mapping must be unique; correctness is not guaranteed when values are duplicated.
  - Scenario 2: each element value in seq_lens and compress_lens must satisfy the formula: `reduceSum(seq_lens[i] - compress_lens[i] + 1) <= num_blocks * block_size`, and each write range must satisfy: `slot_mapping[b][h] >= 0`, `slot_mapping[b][h] + seq_lens[b] - compress_lens[b][h] + 1 <= num_blocks * block_size`.
  - Scenario 3: each element value in compress_lens must satisfy the formula: `reduceSum(compress_lens[i]) <= num_blocks * block_size`, and each write range must satisfy: `slot_mapping[b][h] >= 0`, `slot_mapping[b][h] + compress_lens[b * num_head + h] <= num_blocks * block_size`.
- Input data type restriction: HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, and FLOAT4_E1M2 support only the scenario where key is three-dimensional (corresponding to Scenario 1).
- Input attribute restrictions:
  - The data types of key and key_cache must be consistent.
  - The data types of slot_mapping, compress_lens, compress_seq_offset, and seq_lens must be consistent.
  - When cache_mode is "Norm" (the default value), only the ND memory layout format is supported.
- Non-contiguous scenario: key and key_cache support non-contiguous tensors, but the last dimension (the last axis) must be contiguous.

## Calling Description

| Calling Method  | Sample Code                                                     | Description                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn API | [test_aclnn_ScatterPaCache](./examples/test_aclnn_scatter_pa_cache.cpp) | Call the ScatterPaCache operator through [aclnnScatterPaCache](docs/aclnnScatterPaCache_en.md) |
