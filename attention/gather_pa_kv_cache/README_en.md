# GatherPaKvCache

English | [简体中文](./README.md)

## Product Support

| Product                                                         | Supported |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT products</term>                 |    √     |
| <term>Ascend 950PR&950DT products</term>                 |    √     |
| <term>Atlas A3 products</term> |    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term> |      ×     |
| <term>Atlas inference products</term> |      ×     |
| <term>Atlas training products</term> |      ×     |

## Function Description

- Operator function: Based on the blockId values in block_tables and the seqLen of key/value in seq_lens, the operator moves and concatenates the memory-discontinuous tokens from key_cache/value_cache into continuous key/value sequences.

- Example:

  ```python
    key_cache_shape: [128, 128, 16, 144]
    value_cache_shape: [128, 128, 16, 128]
    block_tables_shape: [16, 12]
    seq_lens_shape: [16]
    key_shape: [8931, 16, 144]
    value_shape: [8931, 16, 128]
    seq_offset_shape: [16]
  ```

## Formula/Algorithm Description

- The operator locates tokens in `key_cache` and `value_cache` based on the physical block indexes in `block_tables`, and moves the tokens to `key` and `value` in batch order. The operator does not perform numerical computation or data type conversion.
- When `is_seq_lens_cumsum` is `true`, `seq_lens` is a cumulative sum, `seq_lens[0]` is 0, the sequence length of the i-th batch is `seq_lens[i + 1] - seq_lens[i]`, and the total number of output tokens is `seq_lens[-1]`.
- When `is_seq_lens_cumsum` is `false`, `seq_lens[i]` is the sequence length of the i-th batch, and the total number of output tokens is `sum(seq_lens)`.

## Parameter Description

| Parameter                     | Input/Output/Attribute | Description  | Data Type       | Data Format   |
|----------------------------|-----------|----------------------------------------------------------------------|----------------|------------|
| key_cache                     | Input | Key vector cache stored in the current layer | INT8, FLOAT16, BFLOAT16, FLOAT, UINT8, INT16, UINT16, INT32, UINT32, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E1M2, FLOAT4_E2M1, HIFLOAT4 | ND, FRACTAL_NZ |
| value_cache                     | Input | Value vector cache stored in the current layer | INT8, FLOAT16, BFLOAT16, FLOAT, UINT8, INT16, UINT16, INT32, UINT32, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E1M2, FLOAT4_E2M1, HIFLOAT4 | ND, FRACTAL_NZ |
| block_tables                     | Input | Mapping between logical blocks and physical blocks of the KV cache in each batch | INT32, INT64       | ND         |
| seq_lens                     | Input | Sequence length corresponding to each batch | INT32, INT64       | ND         |
| key                     | Input/Output | Key vector of the current layer | INT8, FLOAT16, BFLOAT16, FLOAT, UINT8, INT16, UINT16, INT32, UINT32, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E1M2, FLOAT4_E2M1, HIFLOAT4       | ND         |
| value                     | Input/Output | Value vector of the current layer | INT8, FLOAT16, BFLOAT16, FLOAT, UINT8, INT16, UINT16, INT32, UINT32, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E1M2, FLOAT4_E2M1, HIFLOAT4       | ND         |
| seq_offset                     | Optional input | First offset that exists when block_tables obtains the blockId; if this parameter is not passed, no first offset exists | INT32, INT64       | ND         |
| cache_mode                     | Optional attribute | Data layout format of the input. The value can be `Norm` or `PA_NZ`. The default value is `Norm`. | STRING      | -         |
| is_seq_lens_cumsum                     | Optional attribute | Whether `seq_lens` is a cumulative sum. The value can be `true` or `false`. The default value is `true`. | BOOL       | -         |

Note: When the operator is invoked through the aclnn API, the API parameter names correspond to the parameter names in the table above as follows: `key_cache` corresponds to `keyCache`, `value_cache` to `valueCache`, `block_tables` to `blockTables`, `seq_lens` to `seqLens`, `key` to `keyRef`, `value` to `valueRef`, `seq_offset` to `seqOffsetOptional`, `cache_mode` to `cacheMode`, and `is_seq_lens_cumsum` to `isSeqLensCumsum`. The table above lists the union of data types and data formats supported by all products. For product-specific constraints, see the following text.

## Constraints

- When `cache_mode` is `Norm`, the data formats of `key_cache` and `value_cache` are both ND, with shapes `[num_blocks, block_size, num_heads, head_size_k]` and `[num_blocks, block_size, num_heads, head_size_v]` respectively; the shapes of `key` and `value` are `[num_tokens, num_heads, head_size_k]` and `[num_tokens, num_heads, head_size_v]` respectively.
- When `cache_mode` is `PA_NZ`, the data formats of `key_cache` and `value_cache` are both FRACTAL_NZ, with shapes `[num_blocks, num_heads * head_size_k / elenum_aligned, block_size, elenum_aligned]` and `[num_blocks, num_heads * head_size_v / elenum_aligned, block_size, elenum_aligned]` respectively; the shapes of `key` and `value` are `[num_tokens, num_heads * head_size_k]` and `[num_tokens, num_heads * head_size_v]` respectively. The values of `elenum_aligned` corresponding to 8bit, 16bit, and 32bit data types are 32, 16, and 8 respectively.
- The shape of `block_tables` is `[batch, block_indices]`, and the value range of elements is `[0, num_blocks)`; the shape of `seq_lens` is one-dimensional. When `is_seq_lens_cumsum` is `false`, the length of `seq_lens` is `batch`; when `is_seq_lens_cumsum` is `true`, the length of `seq_lens` is `batch + 1` and the first element is 0.
- `block_tables` must meet the full coverage condition: for each batch `i`, let `length[i]` be the request sequence length of this batch (`length[i] = seq_lens[i]` when `is_seq_lens_cumsum` is `false`, and `length[i] = seq_lens[i + 1] - seq_lens[i]` when it is `true`), and let `tableStart[i]` be the start column offset in the table (0 when `seq_offset` is not passed; `seq_offset[i] / block_size` with the quotient of the integer division when it is passed). The conditions `tableStart[i] >= 0` and `tableStart[i] + ceil(length[i] / block_size) <= block_indices` must be met. Then all elements of the output `key`/`value` come from the actual elements in the Cache.
- `seq_offset` may not be passed. When it is passed, its shape is `[batch]` and its data type must be the same as that of `block_tables`.
- The data type of `key` is the same as that of `key_cache`, and the data type of `value` is the same as that of `value_cache`; the data types of `block_tables`, `seq_lens`, and `seq_offset` are the same.
- The data volume of a single key or value token does not exceed 148KiB. For example, in the FLOAT16 or BFLOAT16 scenario, `num_heads * head_size` can be `128 * 576`.
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term>:
  - `cache_mode` supports only `Norm`, and `key_cache` and `value_cache` support only the ND format.
  - `key_cache`, `value_cache`, `key`, and `value` support only INT8, FLOAT16, and BFLOAT16; `block_tables`, `seq_lens`, and `seq_offset` support only INT32.
- <term>Ascend 960DT products</term> and <term>Ascend 950PR&950DT products</term>:
  - `cache_mode` supports `Norm` and `PA_NZ`; in `Norm` mode, `key_cache` and `value_cache` are both in ND format, and in `PA_NZ` mode, both are in FRACTAL_NZ format.
  - When `key_cache` is FLOAT8_E4M3FN, `value_cache` can also use FLOAT16 or BFLOAT16; in other scenarios, the data types of key and value are the same.
  - <term>Ascend 960DT products</term>: `key_cache`, `value_cache`, `key`, and `value` support the FLOAT4_E1M2, FLOAT4_E2M1, and HIFLOAT4 data types. When these three data types are used, the last dimension of `key` and `value` must be an even number, and when `cache_mode` is `PA_NZ`, `elenum_aligned` is 64.
  - <term>Ascend 950PR&950DT products</term>: `key_cache`, `value_cache`, `key`, and `value` do not support the FLOAT4_E1M2, FLOAT4_E2M1, or HIFLOAT4 data types.
  - When the width of `block_tables` does not meet the preceding coverage condition, the tokens corresponding to logical blocks whose `blockTableOffset` exceeds the range of `block_indices` are filled with zeros before being written to the output, and blocks whose `blockId` is out of range (beyond `[0, num_blocks)`) are also filled with zeros. This behavior is undefined on other product paths, and the caller must ensure that `block_tables` meets the preceding coverage condition.

## Accuracy Description

GatherPaKvCache only moves data in the cache and does not perform numerical computation or data type conversion. When the inputs meet the constraints, each element in `key` and `value` is bitwise identical to its corresponding element in `key_cache` and `value_cache`.

## Calling Instructions

| Invocation Method  | Sample Code                                                     | Description                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn API | [test_aclnn_gather_pa_kv_cache](./examples/test_aclnn_gather_pa_kv_cache.cpp) | Invokes the GatherPaKvCache operator through [aclnnGatherPaKvCache](docs/aclnnGatherPaKvCache_en.md) |
| Graph mode | - | Invokes the GatherPaKvCache operator in graph mode through the [operator IR](./op_graph/gather_pa_kv_cache_proto.h). |
