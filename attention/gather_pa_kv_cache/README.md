# GatherPaKvCache

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 960DT系列产品</term>                 |    √     |
| <term>Ascend 950PR&950DT系列产品</term>                 |    √     |
| <term>Atlas A3系列产品</term> |    √     |
| <term>Atlas A2系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term> |      ×     |
| <term>Atlas推理系列产品</term> |      ×     |
| <term>Atlas训练系列产品</term> |      ×     |

## 功能说明

- 算子功能：根据block_tables中的blockId值、seq_lens中key/value的seqLen从key_cache/value_cache中将内存不连续的token搬运、拼接成连续的key/value序列。

- 示例：

  ```python
    key_cache_shape: [128, 128, 16, 144]
    value_cache_shape: [128, 128, 16, 128]
    block_tables_shape: [16, 12]
    seq_lens_shape: [16]
    key_shape: [8931, 16, 144]
    value_shape: [8931, 16, 128]
    seq_offset_shape: [16]
  ```

## 公式/算法说明

- 算子根据`block_tables`中的物理块索引定位`key_cache`和`value_cache`中的token，并按batch顺序将token搬运到`key`和`value`。算子不执行数值计算或数据类型转换。
- `is_seq_lens_cumsum`为`true`时，`seq_lens`为累加和，`seq_lens[0]`为0，第`i`个batch的序列长度为`seq_lens[i + 1] - seq_lens[i]`，输出token总数为`seq_lens[-1]`。
- `is_seq_lens_cumsum`为`false`时，`seq_lens[i]`为第`i`个batch的序列长度，输出token总数为`sum(seq_lens)`。

## 参数说明

| 参数名                     | 输入/输出/属性 | 描述  | 数据类型       | 数据格式   |
|----------------------------|-----------|----------------------------------------------------------------------|----------------|------------|
| key_cache                     | 输入 | 当前层存储的key向量缓存 | INT8、FLOAT16、BFLOAT16、FLOAT、UINT8、INT16、UINT16、INT32、UINT32、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E1M2、FLOAT4_E2M1、HIFLOAT4 | ND、FRACTAL_NZ |
| value_cache                     | 输入 | 当前层存储的value向量缓存 | INT8、FLOAT16、BFLOAT16、FLOAT、UINT8、INT16、UINT16、INT32、UINT32、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E1M2、FLOAT4_E2M1、HIFLOAT4 | ND、FRACTAL_NZ |
| block_tables                     | 输入 | 每个batch中KV Cache的逻辑块到物理块的映射关系 | INT32、INT64       | ND         |
| seq_lens                     | 输入 | 每个batch对应的序列长度 | INT32、INT64       | ND         |
| key                     | 输入/输出 | 当前层的key向量 | INT8、FLOAT16、BFLOAT16、FLOAT、UINT8、INT16、UINT16、INT32、UINT32、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E1M2、FLOAT4_E2M1、HIFLOAT4       | ND         |
| value                     | 输入/输出 | 当前层的value向量 | INT8、FLOAT16、BFLOAT16、FLOAT、UINT8、INT16、UINT16、INT32、UINT32、HIFLOAT8、FLOAT8_E5M2、FLOAT8_E4M3FN、FLOAT4_E1M2、FLOAT4_E2M1、HIFLOAT4       | ND         |
| seq_offset                     | 可选输入 | block_tables获取blockId时存在的首偏移；不传表示无首偏移 | INT32、INT64       | ND         |
| cache_mode                     | 可选属性 | 表示输入的数据排布格式，取值为`Norm`、`PA_NZ`，默认值为`Norm` | STRING      | -         |
| is_seq_lens_cumsum                     | 可选属性 | 表示`seq_lens`是否为累加和，取值为`true`、`false`，默认值为`true` | BOOL       | -         |

说明：通过aclnn接口调用时，接口参数名与上表参数名的对应关系为：`key_cache`对应`keyCache`，`value_cache`对应`valueCache`，`block_tables`对应`blockTables`，`seq_lens`对应`seqLens`，`key`对应`keyRef`，`value`对应`valueRef`，`seq_offset`对应`seqOffsetOptional`，`cache_mode`对应`cacheMode`，`is_seq_lens_cumsum`对应`isSeqLensCumsum`。上表列出所有支持产品的数据类型和数据格式并集，具体产品约束见下文。

## 约束说明

- `cache_mode`为`Norm`时，`key_cache`和`value_cache`的数据格式均为ND，shape分别为`[num_blocks, block_size, num_heads, head_size_k]`和`[num_blocks, block_size, num_heads, head_size_v]`；`key`和`value`的shape分别为`[num_tokens, num_heads, head_size_k]`和`[num_tokens, num_heads, head_size_v]`。
- `cache_mode`为`PA_NZ`时，`key_cache`和`value_cache`的数据格式均为FRACTAL_NZ，shape分别为`[num_blocks, num_heads * head_size_k / elenum_aligned, block_size, elenum_aligned]`和`[num_blocks, num_heads * head_size_v / elenum_aligned, block_size, elenum_aligned]`；`key`和`value`的shape分别为`[num_tokens, num_heads * head_size_k]`和`[num_tokens, num_heads * head_size_v]`。8bit、16bit、32bit数据类型对应的`elenum_aligned`分别为32、16、8。
- `block_tables`的shape为`[batch, block_indices]`，元素取值范围为`[0, num_blocks)`；`seq_lens`的shape为一维。`is_seq_lens_cumsum`为`false`时，`seq_lens`长度为`batch`；为`true`时，`seq_lens`长度为`batch + 1`且首元素为0。
- `block_tables`需满足完整覆盖条件：对每个batch `i`，设该batch的请求序列长度`length[i]`（`is_seq_lens_cumsum`为`false`时，`length[i] = seq_lens[i]`；为`true`时，`length[i] = seq_lens[i + 1] - seq_lens[i]`），并设表列起始偏移`tableStart[i]`（不传`seq_offset`时为0；传入时为`seq_offset[i] / block_size`，整数除法取商），需满足`tableStart[i] >= 0`且`tableStart[i] + ceil(length[i] / block_size) <= block_indices`，此时输出`key`/`value`全部来自Cache中的实际元素。
- `seq_offset`可不传；传入时shape为`[batch]`，数据类型与`block_tables`保持一致。
- `key`与`key_cache`的数据类型保持一致，`value`与`value_cache`的数据类型保持一致；`block_tables`、`seq_lens`和`seq_offset`的数据类型保持一致。
- 单个key或value token的数据量不超过148KiB。例如FLOAT16或BFLOAT16场景下，`num_heads * head_size`可取`128 * 576`。
- <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：
  - `cache_mode`仅支持`Norm`，`key_cache`和`value_cache`仅支持ND格式。
  - `key_cache`、`value_cache`、`key`和`value`仅支持INT8、FLOAT16、BFLOAT16；`block_tables`、`seq_lens`和`seq_offset`仅支持INT32。
- <term>Ascend 960DT系列产品</term>、<term>Ascend 950PR&950DT系列产品</term>：
  - `cache_mode`支持`Norm`和`PA_NZ`；`Norm`模式下`key_cache`和`value_cache`均为ND格式，`PA_NZ`模式下均为FRACTAL_NZ格式。
  - `key_cache`为FLOAT8_E4M3FN时，`value_cache`还允许使用FLOAT16或BFLOAT16；其他场景下key和value的数据类型保持一致。
  - <term>Ascend 960DT系列产品</term>：`key_cache`、`value_cache`、`key`和`value`支持FLOAT4_E1M2、FLOAT4_E2M1、HIFLOAT4数据类型；使用这三种数据类型时，`key`和`value`的最后一维必须为偶数，`cache_mode`为`PA_NZ`时`elenum_aligned`为64。
  - <term>Ascend 950PR&950DT系列产品</term>：`key_cache`、`value_cache`、`key`和`value`不支持FLOAT4_E1M2、FLOAT4_E2M1、HIFLOAT4数据类型。
  - 当`block_tables`宽度不满足上述覆盖条件时，`blockTableOffset`越出`block_indices`范围的逻辑块对应的token将被填零后写入输出，`blockId`越界（超出`[0, num_blocks)`范围）的块同样填零；其他产品路径未定义该行为，调用方应保证`block_tables`满足上述覆盖条件。

## 精度说明

GatherPaKvCache仅搬运缓存中的数据，不执行数值运算或数据类型转换。输入满足约束时，`key`和`value`中的每个元素与其在`key_cache`和`value_cache`中对应的元素按位一致。

## 调用说明

| 调用方式  | 样例代码                                                     | 说明                                                         |
| --------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| aclnn接口 | [test_aclnn_gather_pa_kv_cache](./examples/test_aclnn_gather_pa_kv_cache.cpp) | 通过[aclnnGatherPaKvCache](./docs/aclnnGatherPaKvCache.md)调用GatherPaKvCache算子 |
| 图模式 | - | 通过[算子IR](./op_graph/gather_pa_kv_cache_proto.h)构图方式调用GatherPaKvCache算子 |
