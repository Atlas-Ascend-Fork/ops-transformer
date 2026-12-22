# sparse_flash_attention

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:16:42.463Z pushedAt=2026-11-25T07:56:01.973Z nl=2 -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 inference products</term>: Not supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 inference products</term>: Not support
<!-- end id4 -->

## Function

- **Description**: `sparse_flash_attention` (SFA) is an efficient sparse attention computation API for large sequence length inference use cases. It greatly reduces the computation by "computing only the key parts". This API is a `cann_ops_transformer` extension of the torch API. It schedules the `SparseFlashAttention` operator at the underlying layer. It supports sparse selection, MLA-absorb, and Paged Attention. It also optimizes instruction reduction and transfer aggregation for discrete memory access.

- **Formula**:

  $$
  O = \text{softmax}\left(\frac{Q@\tilde{K}^{T}}{\sqrt{d_k}}\right)@\tilde{V}
  $$

  Here $\tilde{K},\tilde{V}$ is the Key and Value with higher importance obtained by a selection algorithm (such as `lightning_indexer`). It generally has sparse or block-sparse characteristics. $d_k$ is the dimension of each head of $Q,\tilde{K}$. The index value `b` in `sparse_indices` represents a segment of consecutive tokens starting from `b * sparse_block_size` in the KV sequence. After collecting `key/value` according to `sparse_indices`, $\tilde{K},\tilde{V}$ in the formula is obtained.

  When `attention_mode = 2`, it represents the MLA-absorb mode. In this case, $Q$ and $\tilde{K}$ in the original formula are formed by concatenating the `nope` part and the `rope` part:

  $$
  Q = [Q_{nope}, Q_{rope}], \quad \tilde{K} = [\tilde{K}_{nope}, \tilde{K}_{rope}]
  $$

  Here `query/key` provides $Q_{nope}, \tilde{K}_{nope}$, and `query_rope/key_rope` provides $Q_{rope}, \tilde{K}_{rope}$. The key and value share the same underlying tensor data.

  Under different `sparse_mode`, the "valid KV set" corresponding to $\tilde{K},\tilde{V}$ in the formula differs:

  - When `sparse_mode = 0`, $\tilde{K},\tilde{V}$ is constructed only from the KV positions selected by `sparse_indices`. That is, only sparse selection is performed, and no additional causal mask is applied.
  - When `sparse_mode = 3`, the `rightDownCausal` constraint is further applied on top of the KV positions selected by `sparse_indices`. It limits the causal range that the current query can access. If the valid lengths of query and kv in the current batch are $L_q$ and $L_{kv}$ respectively, then for the $i$-th query position, the accessible kv position $j$ satisfies:

    $$
    j \le (L_{kv} - L_q) + i
    $$

- **Typical usage flow**:

  1. Use a selection algorithm (such as `lightning_indexer`) to compute the indices of important tokens based on Query and Key.
  2. Fill the indices into the format required by the `sparse_indices` parameter.
  3. Pass `sparse_indices` into this API to complete the sparse attention computation.

  > [!NOTE]
  >
  > `lightning_indexer` is a sparse KV selection algorithm. It identifies the Key/Value blocks most relevant to the current query in long sequence inference. Its output is the `sparse_indices` tensor required by this API. If `lightning_indexer` is not used, implement the index selection logic yourself and ensure that `sparse_indices` satisfies the format requirements in [Parameters](#parameters).

## Prototype

```python
cann_ops_transformer.sparse_flash_attention(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    *,
    block_table=None,
    actual_seq_lengths_query=None,
    actual_seq_lengths_kv=None,
    query_rope=None,
    key_rope=None,
    sinks=None,
    sparse_block_size=1,
    layout_query="BSND",
    layout_kv="BSND",
    sparse_mode=3,
    pre_tokens=9223372036854775807,
    next_tokens=9223372036854775807,
    attention_mode=0,
    return_softmax_lse=False,
) -> (Tensor, Tensor, Tensor)
```

> [!NOTE]
>
> - `query`, `key`, `value`, `sparse_indices`, and `scale_value` are required positional parameters. They must be passed in order. Parameters after `*` are optional keyword parameters. If not assigned, the default values are used.
> - `value` is a required positional parameter of type `Tensor`. It supports passing in `None`.

## Parameters

### Common Field Definitions

|    Name     |                           Meaning                           |
| :---------: | :------------------------------------------------------: |
|      b      |                Batch size of the input samples                          |
|     q_s     |                Sequence length of the input query                        |
|    kv_s     |                Sequence length of the input key/value                    |
|     q_n     |                Number of heads of the input query                            |
|    kv_n     |                Number of heads of the input key/value                        |
|      d      |                nope dimension of the attention head                         |
|     d_r      |                rope dimension of the attention head                         |
|     q_t     |     Cumulative sum of the sequence lengths of all batches of the input query     |
|    kv_t     |  Cumulative sum of the sequence lengths of all batches of the input key/value    |
| sparse_size |              Number of blocks selected in one discrete selection                        |
|  block_num  |            Total number of blocks in the PageAttention use case                 |
| block_size  |      Number of tokens per block in the PageAttention use case                |

### sparse_flash_attention

| Parameter | Type | Required/Optional | Description | Data Type | Data Format | Dimension |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| query | Tensor | Required | Represents the Q input of the attention structure, corresponding to $Q$ in the formula. Empty tensors and non-contiguous tensors are not supported. q_n supports 1-128. | float16, bfloat16 | ND | `BSND`: (b, q_s, q_n, d)<br>`TND`: (q_t, q_n, d) |
| key | Tensor | Required | Represents the K input of the attention structure, corresponding to $\tilde{K}$ in the formula. Empty tensors are not supported. When `layout_kv` is `PA_BSND`, a non-contiguous axis 0 is supported. block_num is the total number of blocks in Paged Attention. block_size is the number of tokens in one block. Its value is a multiple of 16, with a maximum of 1024. kv_n supports only 1. | float16, bfloat16 | ND | `BSND`: (b, kv_s, kv_n, d)<br>`TND`: (kv_t, kv_n, d)<br>`PA_BSND`: (block_num, block_size, kv_n, d) |
| value | Tensor | Required | Represents the V input of the attention structure, corresponding to $\tilde{V}$ in the formula. Supports `value=None` (when `value=None`, key is used as value). Empty tensors are not supported. When `layout_kv` is `PA_BSND`, a non-contiguous axis 0 is supported. block_size is a multiple of 16, with a maximum of 1024. | float16, bfloat16 | ND | `BSND`: (b, kv_s, kv_n, d)<br>`TND`: (kv_t, kv_n, d)<br>`PA_BSND`: (block_num, block_size, kv_n, d) |
| sparse_indices | Tensor | Required | Represents the indices for discretely fetching kvCache. It is usually generated by a sparse selection algorithm (such as `lightning_indexer`). Empty tensors and non-contiguous tensors are not supported. sparse_size is the number of blocks selected in one discrete selection. In each row, valid values are in the first half and invalid values are in the second half. sparse_size must be greater than 0. | int32 | ND | `BSND`: (b, q_s, kv_n, sparse_size)<br>`TND`: (q_t, kv_n, sparse_size) |
| scale_value | double | Required | Represents the scaling factor, corresponding to the reciprocal of the square root of $d_k$ in the formula. It is used as the scalar value of Muls after the query and key matrix multiplication. | double | - | - |
| block_table | Tensor | Optional | Represents the block mapping table used for kvCache storage in PageAttention. The length of the first dimension of the shape is b. The length of the second dimension is not less than the number of blocks corresponding to the largest kv_s among all batches, that is, `kv_s_max/block_size` rounded up. The default value is `None`. | int32 | ND | (b, ceil(kv_s_max/block_size)) |
| actual_seq_lengths_query | Tensor | Optional | Represents the number of valid tokens of query in different batches. If not passed, it means the length is the same as q_s of query. The number of valid tokens in each batch does not exceed q_s and is not less than 0. When `layout_query` is `TND`, this input parameter must be passed in, and the number of elements of this input parameter is used as the value of b. The value of each element of this input parameter represents the total number of tokens of the current and all previous batches (prefix sum). The value of a later element must be greater than or equal to the value of the previous element. The default value is `None`. | int32 | ND | (b,) |
| actual_seq_lengths_kv | Tensor | Optional | Represents the number of valid tokens of key and value in different batches. If not passed, it means the length is the same as kv_s of key. The number of valid tokens in each batch does not exceed kv_s and is not less than 0. When `layout_kv` is `TND` or `PA_BSND`, this input parameter must be passed in. When `layout_kv` is `TND`, the value of each element of this input parameter represents a prefix sum. The value of a later element must be greater than or equal to the value of the previous element. The default value is `None`. | int32 | ND | (b,) |
| query_rope | Tensor | Optional | Represents the rope information of query in the MLA structure. Non-contiguous tensors are not supported. The shape is aligned with b/q_s/q_n of query. The last dimension is the rope dimension. The default value is `None`. | float16, bfloat16 | ND | `BSND`: (b, q_s, q_n, d_r)<br>`TND`: (q_t, q_n, d_r) |
| key_rope | Tensor | Optional | Represents the rope information of key in the MLA structure. The shape is aligned with the layout of key. The last dimension is the rope dimension. The default value is `None`. | float16, bfloat16 | ND | `BSND`: (b, kv_s, kv_n, d_r)<br>`TND`: (kv_t, kv_n, d_r)<br>`PA_BSND`: (block_num, block_size, kv_n, d_r) |
| sinks | Tensor | Optional | Represents the sinks information in the attention structure. Each query head uses the corresponding sink value to participate in the global max and denominator sum of Online Softmax. Empty tensors and non-contiguous tensors are not supported. The default value is `None`. | float32 | ND | (q_n,) |
| sparse_block_size | int64 | Optional | Represents the block size in the sparse stage. It is used when computing the importance score. Only the default value 1 is supported, which represents the token-wise sparsification use case where each token is treated as an independent unit. | int64 | - | - |
| layout_query | string | Optional | Identifies the data layout format of the input query. Supports passing in `BSND` and `TND`. The default value is `BSND`. | string | - | - |
| layout_kv | string | Optional | Identifies the data layout format of the input key and value. Supports passing in `BSND`, `TND`, and `PA_BSND`. `PA_BSND` is used when PageAttention is enabled. The default value is `BSND`. | string | - | - |
| sparse_mode | int64 | Optional | Represents the sparse mode. 0 represents full computation. 3 represents the mask of the rightDownCausal mode, corresponding to the lower-triangular use case divided by the line from the lower-right vertex to the upper-left. The default value is 3. | int64 | - | - |
| pre_tokens | int64 | Optional | Used for sparse computation. Represents how many previous tokens the attention needs to compute association with. Only the default value $2^{63}-1$ is supported. | int64 | - | - |
| next_tokens | int64 | Optional | Used for sparse computation. Represents how many following tokens the attention needs to compute association with. Only the default value $2^{63}-1$ is supported. | int64 | - | - |
| attention_mode | int64 | Optional | Represents the attention mode. Only 2 is supported, which represents the MLA-absorb mode. In this mode, during computation, the nope parts of query and key are concatenated with the rope parts of query_rope and key_rope respectively along the head dimension d to form the final query and key for subsequent computation. The key and value share the same underlying tensor data. The default value is 0. | int64 | - | - |
| return_softmax_lse | bool | Optional | Represents whether to return softmax_max and softmax_sum. When True, they are returned. When False, empty placeholder tensors are returned. The default value is False. | bool | - | - |

## Return Values

### sparse_flash_attention

| Parameter | Type | Required/Optional | Description | Data Type | Data Format | Dimension |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| attention_out | Tensor | Required | Represents the output $O$ in the formula. The shape remains consistent with the input parameter query. d is the nope dimension of query and does not include the rope part. | float16, bfloat16 | ND | `BSND`: (b, q_s, q_n, d)<br>`TND`: (q_t, q_n, d) |
| softmax_max | Tensor | Optional | The attention algorithm takes the max of the result of query multiplied by key to obtain softmax_max. When `return_softmax_lse=True`, a valid result is returned. Otherwise, an empty tensor with shape [0] is returned. | float32 | ND | `BSND`: (b, kv_n, q_s, q_n/kv_n)<br>`TND`: (kv_n, q_t, q_n/kv_n) |
| softmax_sum | Tensor | Optional | The attention algorithm subtracts softmax_max from the result of query multiplied by key, then takes exp and computes the sum to obtain softmax_sum. When `return_softmax_lse=True`, a valid result is returned. Otherwise, an empty tensor with shape [0] is returned. | float32 | ND | `BSND`: (b, kv_n, q_s, q_n/kv_n)<br>`TND`: (kv_n, q_t, q_n/kv_n) |

## Constraints

- This API supports single-operator mode and aclgraph graph mode calls. It does not support static graphs and dynamic graphs.
- The d values in the query, key, and value parameters are equal and are 512. The d_r values of the query_rope and key_rope parameters are equal and are 64.
- The data types of the query, key, and value parameters must remain consistent.
- When `layout_kv` is PA_BSND, `layout_query` and `layout_kv` do not need to be consistent. When `layout_kv` is BSND or TND, `layout_query` and `layout_kv` must remain consistent.
- Only when `layout_kv` is PA_BSND, key, value, and key_rope support a non-contiguous axis 0.
- When `layout_kv` is PA_BSND, each cache axis-0 stride must be divisible by its number of elements per token. The physical page pitches, measured in token rows, must be at least the logical page size.
- Currently only query_rope and key_rope can be passed in. An empty rope is not supported.

## Deterministic Computation

- Deterministic computation is supported by default.

## Examples

- Call in single-operator mode

    ```python
    import torch
    import torch_npu
    import cann_ops_transformer
    import numpy as np
    import random

    torch_npu.npu.set_device(0)

    query_type = torch.float16
    scale_value = 1.0 / ((512 + 64) ** 0.5)
    sparse_block_size = 1
    sparse_block_count = 2048
    b = 4
    s1 = 1
    s2 = 8192
    n1 = 128
    n2 = 1
    dn = 512
    dr = 64
    s2_act = 4096
    attention_mode = 2
    return_softmax_lse = False

    query = torch.tensor(np.random.uniform(-10, 10, (b, s1, n1, dn))).to(query_type).npu()
    key = torch.tensor(np.random.uniform(-5, 10, (b, s2, n2, dn))).to(query_type).npu()
    value = key.clone()
    idxs = random.sample(range(s2_act - s1 + 1), sparse_block_count)
    sparse_indices = torch.tensor([idxs for _ in range(b * s1 * n2)]).reshape(b, s1, n2, sparse_block_count).to(torch.int32).npu()
    query_rope = torch.tensor(np.random.uniform(-10, 10, (b, s1, n1, dr))).to(query_type).npu()
    key_rope = torch.tensor(np.random.uniform(-10, 10, (b, s2, n2, dr))).to(query_type).npu()
    act_seq_q = torch.tensor([s1] * b).to(torch.int32).npu()
    act_seq_kv = torch.tensor([s2_act] * b).to(torch.int32).npu()

    attention_out, softmax_max, softmax_sum = cann_ops_transformer.sparse_flash_attention(
        query, key, value, sparse_indices, scale_value,
        actual_seq_lengths_query=act_seq_q, actual_seq_lengths_kv=act_seq_kv,
        query_rope=query_rope, key_rope=key_rope,
        sparse_block_size=sparse_block_size,
        layout_query="BSND", layout_kv="BSND", sparse_mode=3,
        pre_tokens=9223372036854775807, next_tokens=9223372036854775807,
        attention_mode=attention_mode, return_softmax_lse=return_softmax_lse)
    ```

- aclgraph graph mode call

    ```python
    import torch
    import cann_ops_transformer
    import torchair
    import torch.nn as nn
    import numpy as np
    import random

    query_type = torch.float16
    scale_value = 1.0 / ((512 + 64) ** 0.5)
    sparse_block_size = 1
    sparse_block_count = 2048
    b = 1
    s1 = 1
    s2 = 8192
    n1 = 128
    n2 = 1
    dn = 512
    dr = 64
    s2_act = 4096

    query = torch.tensor(np.random.uniform(-10, 10, (b, s1, n1, dn))).to(query_type).npu()
    key = torch.tensor(np.random.uniform(-5, 10, (b, s2, n2, dn))).to(query_type).npu()
    value = key.clone()
    idxs = random.sample(range(s2_act - s1 + 1), sparse_block_count)
    sparse_indices = torch.tensor([idxs for _ in range(b * s1 * n2)]).reshape(b, s1, n2, sparse_block_count).to(torch.int32).npu()
    query_rope = torch.tensor(np.random.uniform(-10, 10, (b, s1, n1, dr))).to(query_type).npu()
    key_rope = torch.tensor(np.random.uniform(-10, 10, (b, s2, n2, dr))).to(query_type).npu()
    act_seq_q = torch.tensor([s1] * b).to(torch.int32).npu()
    act_seq_kv = torch.tensor([s2_act] * b).to(torch.int32).npu()


    class Network(nn.Module):
        def forward(self, query, key, value, sparse_indices, scale_value,
                    actual_seq_lengths_query, actual_seq_lengths_kv,
                    query_rope, key_rope, sparse_block_size, attention_mode):
            attention_out, softmax_max, softmax_sum = cann_ops_transformer.sparse_flash_attention(
                query, key, value, sparse_indices, scale_value,
                actual_seq_lengths_query=actual_seq_lengths_query,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
                query_rope=query_rope, key_rope=key_rope,
                sparse_block_size=sparse_block_size,
                layout_query="BSND", layout_kv="BSND", sparse_mode=3,
                pre_tokens=9223372036854775807, next_tokens=9223372036854775807,
                attention_mode=attention_mode, return_softmax_lse=False)
            return attention_out, softmax_max, softmax_sum

    from torchair.configs.compiler_config import CompilerConfig
    torch._dynamo.reset()
    config = CompilerConfig()
    config.mode = "reduce-overhead"
    npu_backend = torchair.get_npu_backend(compiler_config=config)

    mod = torch.compile(Network().npu(), backend=npu_backend, fullgraph=True, dynamic=False)
    attention_out, softmax_max, softmax_sum = mod(query, key, value, sparse_indices, scale_value,
                        act_seq_q, act_seq_kv, query_rope, key_rope,
                        sparse_block_size, 2)
    print("attention_out=", attention_out)
    print("softmax_max=", softmax_max,softmax_max.shape)
    print("softmax_sum=", softmax_sum, softmax_sum.shape)
    ```
