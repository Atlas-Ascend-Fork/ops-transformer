# ScatterPaKvCache

English | [简体中文](./README.md)

## Product Support

| Product                                                         | Support Status |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                 |    √     |
| <term>Ascend 950PR&950DT products</term>                 |    √     |
| <term>Atlas A3 products</term> |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term> |      ×     |
| <term>Atlas inference products</term> |      ×     |
| <term>Atlas training products</term> |      ×     |

## Function Description

- Operator function: Updates the key and value at the specified positions in KvCache.

- The input and output scenarios are distinguished by the constructed parameters. The inputs and outputs support the following scenarios. Scenario 1, Scenario 2, and Scenario 6 do not include the three optional parameters compress_lens, seq_lens, and compress_seq_offset, and Scenario 4 does not include the optional parameter compress_seq_offset:

  - Scenario 1:

    ```python
    key:[batch * seq_len, num_head, k_head_size]
    value:[batch * seq_len, num_head, v_head_size]
    key_cache:[num_blocks, num_head * k_head_size // last_dim_k, block_size, last_dim_k]/[num_blocks, num_head, k_head_size // last_dim_k, block_size, last_dim_k]
    value_cache:[num_blocks, num_head * v_head_size // last_dim_v, block_size, last_dim_v]/[num_blocks, num_head, v_head_size // last_dim_v, block_size, last_dim_v]
    slot_mapping:[batch * seq_len]
    cache_mode:"PA_NZ"

    last_dim_k = 32 / sizeof(dtypeKey)
    last_dim_v = 32 / sizeof(dtypeValue)
    (k_head_size * sizeof(dtypeKey)) % 32 == 0
    (v_head_size * sizeof(dtypeValue)) % 32 == 0
    ```

  - Scenario 2:

    ```python
    key:[batch * seq_len, num_head, k_head_size]
    value:[batch * seq_len, num_head, v_head_size]
    key_cache:[num_blocks, block_size, num_head, k_head_size]
    value_cache:[num_blocks, block_size, num_head, v_head_size]
    slot_mapping:[batch * seq_len]
    cache_mode:"Norm"
    scatter_mode:"None"/"Nct"
    ```

    k_head_size and v_head_size can differ or be the same.

  - Scenario 3:

    ```python
    key:[batch, seq_len, num_head, k_head_size]
    value:[batch, seq_len, num_head, v_head_size]
    key_cache:[num_blocks, block_size, 1, k_head_size]
    value_cache:[num_blocks, block_size, 1, v_head_size]
    slot_mapping:[batch, num_head]
    compress_lens:[batch, num_head]
    seq_lens:[batch]
    compress_seq_offset:[batch * num_head]
    cache_mode:"Norm"
    ```

  - Scenario 4:

    ```python
    key:[num_tokens, num_head, k_head_size]
    value:[num_tokens, num_head, v_head_size]
    key_cache:[num_blocks, block_size, 1, k_head_size]
    value_cache:[num_blocks, block_size, 1, v_head_size]
    slot_mapping:[batch * num_head]
    compress_lens:[batch * num_head]
    seq_lens:[batch]
    cache_mode:"Norm"
    scatter_mode:"Alibi"
    ```

  - Scenario 5:

    ```python
    key:[num_tokens, num_head, k_head_size]
    value:[num_tokens, num_head, v_head_size]
    key_cache:[num_blocks, block_size, 1, k_head_size]
    value_cache:[num_blocks, block_size, 1, v_head_size]
    slot_mapping:[batch * num_head]
    compress_lens:[batch * num_head]
    seq_lens:[batch]
    compress_seq_offset:[batch * num_head]
    cache_mode:"Norm"
    scatter_mode:"Rope"/"Omni"
    ```

  - Scenario 6:

    ```python
    key:[batch * seq_len, num_head, k_head_size]
    value:[]
    key_cache:[num_blocks, block_size, num_head, k_head_size]
    value_cache:[]
    slot_mapping:[batch * seq_len]
    cache_mode:"Norm"
    scatter_mode:"None"/"Nct"
    ```

  - Scenario 7:

    ```python
    key:[num_tokens, num_head, k_head_size]
    value:[num_tokens, num_head, v_head_size]
    key_cache:[num_blocks, num_head, block_size, k_head_size]
    value_cache:[num_blocks, num_head, block_size, v_head_size]
    slot_mapping:[num_tokens]
    cache_mode:"Norm"
    scatter_mode:"NHSD"
    ```

- <term>Atlas A3 products</term> and <term>Atlas A2 products</term>: Only Scenarios 1, 2, 4, 5, 6, and 7 are supported.
- <term>Ascend 960DT products</term> and <term>Ascend 950PR&950DT products</term>: Only Scenarios 1, 2, 3, 4, and 5 are supported.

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
      <td>Key value to be updated, the key of multiple tokens in the current step.</td>
      <td>FLOAT16, FLOAT, BFLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E1M2, FLOAT4_E2M1, HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>key_cache</td>
      <td>Input/Output</td>
      <td>Key cache to be updated, the key cache of the current layer.</td>
      <td>FLOAT16, FLOAT, BFLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E1M2, FLOAT4_E2M1, HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>slot_mapping</td>
      <td>Input</td>
      <td>Storage offset of the key or value of each token in the cache.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value</td>
      <td>Input</td>
      <td>Value to be updated, the value of multiple tokens in the current step.</td>
      <td>FLOAT16, FLOAT, BFLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E1M2, FLOAT4_E2M1, HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value_cache</td>
      <td>Input/Output</td>
      <td>Value cache to be updated, the value cache of the current layer.</td>
      <td>FLOAT16, FLOAT, BFLOAT16, INT8, UINT8, INT16, UINT16, INT32, UINT32, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E1M2, FLOAT4_E2M1, HIFLOAT4</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>compress_lens</td>
      <td>Optional input</td>
      <td>Compression length.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>compress_seq_offset</td>
      <td>Optional input</td>
      <td>Compression start point of each head in each batch.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>seq_lens</td>
      <td>Optional input</td>
      <td>Actual seq_lens of each batch.</td>
      <td>INT32, INT64</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>cache_mode</td>
      <td>Optional attribute</td>
      <td>Indicates the memory layout format of key_cache and value_cache. The default value is Norm. For the meaning of each value, see the constraints.</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scatter_mode</td>
      <td>Optional attribute</td>
      <td>Indicates the state of the updated key and value. The default value is None. For the meaning of each value, see the constraints.</td>
      <td>STRING</td>
      <td>-</td>
    </tr>
    <tr>
      <td>strides</td>
      <td>Optional attribute</td>
      <td>Strides of key and value in the non-contiguous state, with an array length of 2. The value must be greater than 0. The default value is [1, 1].</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
    <tr>
      <td>offsets</td>
      <td>Optional attribute</td>
      <td>Offsets of key and value in the non-contiguous state, with an array length of 2. The value must be greater than or equal to 0. The default value is [0, 0].</td>
      <td>INT64</td>
      <td>-</td>
    </tr>
  </tbody></table>

- Support ranges of the data types of key/value/key_cache/value_cache for each product:
  - <term>Ascend 960DT products</term>: All data types listed in the parameter table are supported; among them, FLOAT4_E1M2, FLOAT4_E2M1, and HIFLOAT4 are supported only in Scenario 1 and Scenario 2 where scatter_mode is "None", and k_head_size and v_head_size must be even numbers.
  - <term>Ascend 950PR&950DT products</term>: The HIFLOAT4 data type is not supported; the other data types listed in the parameter table are supported, among which FLOAT4_E1M2 and FLOAT4_E2M1 are supported only in Scenario 1 and Scenario 2 where scatter_mode is "None", and k_head_size and v_head_size must be even numbers.
  - <term>Atlas A3 products</term> and <term>Atlas A2 products</term>: Only FLOAT16, BFLOAT16, and INT8 are supported.

## Constraints

  * Input shape restrictions:
      * Except key and value, the input parameters do not support non-contiguous inputs.
      * When both key and value are three-dimensional, the shapes of the first two dimensions of key and value must be the same.
      * When both key and value are four-dimensional, the shapes of the first three dimensions of key and value must be the same, and the third dimension of key_cache and value_cache must be 1.
      * When key and value are four-dimensional, compress_lens and seq_lens are required parameters; when key and value are three-dimensional, compress_lens, compress_seq_offset, and seq_lens are optional parameters.
      * When cache_mode is "PA_NZ", the penultimate dimension of key_cache and value_cache must be less than UINT16_MAX (corresponding to Scenario 1).
      * The 32-byte alignment constraints of k_head_size and v_head_size are as follows:
        * Scenario 7: `(k_head_size * sizeof(dtypeKey)) % 32 == 0` and `(v_head_size * sizeof(dtypeValue)) % 32 == 0` must be satisfied.
        * Scenario 4 and Scenario 5: <term>Atlas A2 products</term> and <term>Atlas A3 products</term> must satisfy the preceding 32-byte alignment constraints.
      * num_head must be less than 4095 (corresponding to Scenario 7).
  * Input value range restrictions:
      * The value range of slot_mapping is [0,num_blocks*block_size-1], and the element values in slot_mapping must be unique; correctness is not guaranteed when values are duplicated.
      * When both key and value are four-dimensional, slot_mapping is two-dimensional; the first dimension of slot_mapping equals the first dimension of key, which is batch, and the second dimension of slot_mapping equals the third dimension of key, which is num_head (corresponding to Scenario 3).
      * When both key and value are four-dimensional, seq_lens is one-dimensional, the shape[0] of seq_lens equals the first dimension of key, which is batch, and each element indicates the actual sequence length of the corresponding batch (corresponding to Scenario 3).
      * When key and value are three-dimensional and seq_lens exists, the sum of all values in seq_lens equals the first dimension of key, which is num_tokens (corresponding to Scenario 4 and Scenario 5).
      * The cache capacity of compression scenarios is calculated by mode, and the summation in the formulas covers the elements of all batches and heads. Each write range must satisfy slot_mapping >= 0 and slot_mapping + write length <= num_blocks * block_size:
        * Scenario 3 and Scenario 5 (when scatter_mode is "Rope"): the write length of each batch/head is seq_lens[i] - compress_lens[i] + 1 (including one mean token), and each element value must satisfy the formula: reduceSum(seq_lens[i] - compress_lens[i] + 1) <= num_blocks * block_size.
        * Scenario 4 (when scatter_mode is "Alibi"): the write length of each batch/head is compress_lens[i], and each element value must satisfy the formula: reduceSum(compress_lens[i]) <= num_blocks * block_size.
        * Scenario 5 (when scatter_mode is "Omni"): the write length of each batch/head is seq_lens[i] - compress_lens[i], and each element value must satisfy the formula: reduceSum(seq_lens[i] - compress_lens[i]) <= num_blocks * block_size.
      * block_size * k_head_size and block_size * v_head_size must be less than UINT32_MAX (corresponding to Scenario 7).
  * Input attribute restrictions:
      * The data types of key, value, key_cache, and value_cache must be consistent.
      * When cache_mode is "PA_NZ", the data types of key and key_cache, and of value and value_cache, can be inconsistent.
      * The data types of slot_mapping, compress_lens, compress_seq_offset, and seq_lens must be consistent.
      * When cache_mode is "Norm" (the default value), only the ND memory layout format is supported; when it is "PA_NZ", only the FRACTAL_NZ memory layout format is supported.
      * When scatter_mode is "None" (the default value), the updated key and value are uncompressed and contiguous; when it is "Alibi", the updated key and value are in a compressed state based on the Alibi structure; when it is "Rope", the updated key and value are in a compressed state based on the Rope structure; when it is "Omni", the updated key and value are in a compressed state based on the Omni structure; when it is "Nct", the updated key and value are uncompressed but non-contiguous.
      * strides and offsets take effect only when scatter_mode is "Nct"; they represent strideK and strideV, and offsetK and offsetV, respectively.

## Calling Instructions

| Calling Method  | Sample Code                                                     | Description                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn API | [test_aclnn_ScatterPaKvCache](./examples/test_aclnn_scatter_pa_kv_cache.cpp) | Call the ScatterPaKvCache operator through [aclnnScatterPaKvCache](docs/aclnnScatterPaKvCache_en.md) |
| Graph Mode | [test_geir_ScatterPaKvCache](./examples/test_geir_scatter_pa_kv_cache.cpp) | Call the ScatterPaKvCache operator through the [operator IR](./op_graph/scatter_pa_kv_cache_proto.h) |
