# block_sparse_attention_grad

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:35:49.962Z pushedAt=2026-11-25T07:56:01.726Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Not supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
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

  `block_sparse_attention_grad` is an extended API of `cann_ops_transformer` based on `TorchNPU`. It calls the `BlockSparseAttentionGrad` operator to perform block-level sparse attention backward computation. It uses `block_sparse_mask` to specify the KV blocks that each Q block needs to participate in computation, implementing efficient sparse attention backward computation and returning `dq`, `dk`, and `dv` at once.

  This API is the backward propagation of the forward API `block_sparse_attention`: the forward outputs `attentionOut` and `softmax_lse` are used as backward inputs to participate in computation.

- **Formula**:

  Self-attention builds an attention model using the relationships within the input sample itself. The sparse block size is $blockShapeX \times blockShapeY$, where $blockShapeX$ indicates the Q-directional sparsity granularity and $blockShapeY$ indicates the KV-directional sparsity granularity. The granularities in the two directions are independent and can be configured to different values. `block_sparse_mask` defines the sparse pattern at the logical block granularity. Each mask element controls whether a contiguous block of $blockShapeX \times blockShapeY$ participates in computation.

  The forward formula is:

  $$
  attentionOut = Softmax(scale \cdot query \cdot key_{sparse}^T + atten\_mask) \cdot value_{sparse}
  $$

  For ease of expression, variables $S$ and $P$ are used to represent the formulas:

  $$
  S = scale \cdot query \cdot key_{sparse}^T + atten\_mask
  $$

  $$
  P = SoftMax(S)
  $$

  $$
  V = value_{sparse}
  $$

  $$
  Out = PV
  $$

  where $scale$ is the scaling coefficient, generally $scale = D^{-0.5}$, and $key_{sparse}$ and $value_{sparse}$ are the KV blocks selected by `block_sparse_mask`. The backward formula is:

  $$
  softmax\_grad = softmaxGrad(dOut, attentionOut)
  $$

  $$
  dP = dOut \cdot V^T
  $$

  $$
  dS = P \cdot (dP - softmax\_grad)
  $$

  $$
  dV = P^T \cdot dOut
  $$

  $$
  dQ = (dS \cdot K) \cdot scale
  $$

  $$
  dK = (dS^T \cdot Q) \cdot scale
  $$

> [!NOTE]
>
> The data layout formats of dOut, query, key, value, and attentionOut can be interpreted from multiple dimensions. B (Batch) indicates the input sample batch size batch_size. S (Seq-Length) indicates the input sample sequence length. H (Hidden-Size) indicates the hidden layer size. N (Head-Num) indicates the number of heads. D (Head-Dim) indicates the smallest unit size HeadDim of the hidden layer, and D=H/N is satisfied. T indicates the tightly arranged length of the combined B and S axes (Total tokens). Tq indicates the total number of tokens of the input query tensor. Nq indicates the number of heads of the input query tensor. Tkv indicates the total number of tokens of the input key/value tensor. Nkv indicates the number of heads of the input key/value tensor.

## Prototype

```python
cann_ops_transformer.block_sparse_attention_grad(
    d_out,
    query,
    key,
    value,
    attention_out,
    softmax_lse,
    block_sparse_mask,
    block_shape=None,
    *,
    q_input_layout="BNSD",
    kv_input_layout="BNSD",
    num_key_value_heads=1,
    scale_value=1.0,
    actual_seq_lengths=None,
    actual_seq_lengths_kv=None,
    atten_mask=None,
    mask_type=0
) -> (Tensor, Tensor, Tensor)
```

> [!NOTE]
>
> All parameters following `*` can be transferred only in keyword mode.

## Parameters

| Parameter | Type | Required/Optional | Description | Data Type | Data Format | Dimension | Non-contiguous Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| d_out | Tensor | Required | dOut in the formula, that is, the gradient of the final output to the forward attentionOut.<br>Supported shapes: <ul><li>TND: [Tq, Nq, D]</li><li>BNSD: [B, Nq, Sq, D]</li></ul> | float16/bfloat16 | ND | 3-4 | × |
| query | Tensor | Required | query in the formula.<br>Supported shapes: <ul><li>TND: [Tq, Nq, D]</li><li>BNSD: [B, Nq, Sq, D]</li></ul> | float16/bfloat16 | ND | 3-4 | × |
| key | Tensor | Required | key in the formula.<br>Supported shapes: <ul><li>TND: [Tq, Nq, D]</li><li>BNSD: [B, Nq, Sq, D]</li></ul> | float16/bfloat16 | ND | 3-4 | × |
| value | Tensor | Required | value in the formula.<br>Supported shapes: <ul><li>TND: [Tq, Nq, D]</li><li>BNSD: [B, Nq, Sq, D]</li></ul> | float16/bfloat16 | ND | 3-4 | × |
| attention_out | Tensor | Required | Output of the forward BlockSparseAttention, that is, attentionOut in the formula.<br>Supported shapes: <ul><li>TND: [Tq, Nq, D]</li><li>BNSD: [B, Nq, Sq, D]</li></ul> | float16/bfloat16 | ND | 3-4 | × |
| softmax_lse | Tensor | Required | Log-sum-exp intermediate result of the Softmax computation, used to reverse the logarithm and exponent in backward computation.<br>Supported shapes: <ul><li>TND: [Tq, Nq, 1]</li><li>BNSD: [B, Nq, Sq, 1]</li></ul> | float32 | ND | 3-4 | × |
| block_sparse_mask | Tensor | Required | Block-level sparse mask. 1 indicates that the block is kept to participate in computation, and 0 indicates that the block is skipped. It determines which blocks actually participate in attention computation.<br>Supported shape: [B, Nq, ceil(Sq/block_x), ceil(Skv/block_y)] | uint8/bool | ND | 4 | × |
| block_shape | list[int] | Optional | Sparse block shape. It must contain two elements [block_x, block_y], which indicate the Q-directional and KV-directional sparsity granularity respectively. When not passed in, it is handled as [128, 128]. | int64 | - | length is 2 | - |
| q_input_layout | string | Optional | Data layout format of the input query tensor. Default: "BNSD". | string | - | - | - |
| kv_input_layout | string | Optional | Data layout format of the input key/value tensor. Default: "BNSD". | string | - | - | - |
| num_key_value_heads | int | Optional | Number of key/value heads. Default: 1. Used to support the head ratio mapping under the GQA (grouped query attention) mechanism. | int64 | - | - | - |
| scale_value | float | Optional | scale in the formula. The default value is 1.0. Generally, the value is D^-0.5. | double | - | - | - |
| actual_seq_lengths | list[int] | Required for TND/Optional for others | Actual length of the query sequence corresponding to each batch | int64 | - | The length is B. | - |
| actual_seq_lengths_kv | list[int] | Required for TND/Optional for others | Actual sequence length of the key/value corresponding to each batch | int64 | - | The length is B. | - |
| atten_mask | Tensor | Optional | atten_mask in the formula.<ul><li>Mandatory when `mask_type=1`. It is a block-level variable-length mask (INT32 counts).<br>Supported shape: [B, Nq, maxBlockNum, 2], where $maxBlockNum=\max(\lceil Sq/block\_x\rceil, \lceil Skv/block\_y\rceil)$;</li><li>Must be None when `mask_type=0`.</li></ul> | int32 | ND | 4 | × |
| mask_type | int | Optional | Mask type in attention computation. Default: 0.<ul><li>When mask_type=0, it is the no-mask scenario (default value). `atten_mask` is ignored, and computation is performed according to the block-level sparse pattern given by `block_sparse_mask`.</li><li>When mask_type=1, it is the block-level variable-length mask scenario. Computation is performed according to the block-level variable-length mask, and `atten_mask` (INT32 counts) must be configured.</li></ul> | int64 | - | - | - |

## Return Values

| Parameter | Type | Required/Optional | Description | Data Type | Data Format | Dimension | Non-contiguous Tensor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| dq | Tensor | Required | dQ in the formula, that is, the gradient of query. | float16/bfloat16 | ND | Consistent with query | √ |
| dk | Tensor | Required | dK in the formula, that is, the gradient of key. | float16/bfloat16 | ND | Consistent with key | √ |
| dv | Tensor | Required | dV in the formula, that is, the gradient of value. | float16/bfloat16 | ND | Consistent with value | √ |

## Constraints

- q_input_layout and kv_input_layout must remain consistent, and only "TND" and "BNSD" are supported.
- The data types of d_out, query, key, value, and attention_out must be consistent. float16 and bfloat16 are supported. The data types of dq, dk, and dv must be consistent with query.
- The data type of softmax_lse must be float32, and its layout must be consistent with the layout of query.
- The D axis (HeadDim) of query, key, and value must be equal to 128.
- The number of query headers N1 (determined by the query shape and not explicitly transferred by the interface) and num_key_value_heads (N2) must meet the N1 > = N2 && N1% N2 = = 0 requirement.
- block_shape is an optional parameter. When passed in, it must contain two elements [block_x, block_y]. The element requirements are as follows:
  - block_x and block_y are the sparse block sizes in the Q and KV directions respectively. Both must be greater than 0. Ascend 950 additionally requires both to be multiples of 16.
  - When not passed in, the operator kernel API handles it as [128, 128].
- block_sparse_mask must be passed in currently, and its shape is [B, Nq, qBlockNum, kvBlockNum], where qBlockNum = ceilDiv(Sq, block_x) and kvBlockNum = ceilDiv(Skv, block_y). Its data type supports uint8 or bool:
  - 1 indicates that the block participates in computation, and 0 indicates that the block does not participate in computation.
  - When actual_seq_lengths and actual_seq_lengths_kv are passed in for BNSD, the last two dimensions can be computed according to the maximum actual length or the S in the Q/K shape, rounded up by block_x and block_y respectively.
- qSeqlen and kvSeqlen do not need to be divisible by block_shape. Non-aligned scenarios are supported. The actual number of blocks is computed by rounding up. When the sequence length is not divisible by the blockShape in the corresponding direction, the last logical block covers the remaining valid tokens in that direction.
- actual_seq_lengths is mandatory when q_input_layout is "TND". actual_seq_lengths_kv is mandatory when kv_input_layout is "TND". The two parameters must be configured at the same time or not configured at the same time. If only one of them is configured, the request will be intercepted.
- Under the TND layout, query, key, value, attention_out, and d_out are 3-dimensional. Under the BNSD layout, they are 4-dimensional, and block_sparse_mask is 4-dimensional.
- mask_type only supports 0 or 1:
  - `mask_type=0`: no-mask scenario. atten_mask is ignored. In this case, atten_mask must be None.
  - `mask_type=1`: PerBlockSizeMask scenario. Computation is performed according to the block-level variable-length mask. In this case, atten_mask is mandatory, and it must be int32 with shape [B, Nq, M, 2]:
    - $M$ is the maximum number of blocks of the block-level variable-length mask, taken as $M=\max(\lceil Sq/block\_x\rceil, \lceil Skv/block\_y\rceil)$.
    - The 0th dimension B must be consistent with the batch of query. When q_input_layout is "TND", B is equal to the length of actual_seq_lengths.
    - The 1st dimension Nq must be equal to the number of heads of query.
    - [..., 0] is actualSizeX in the Q direction, and [..., 1] is actualSizeY in the KV direction. They must satisfy 0 ≤ actualSize ≤ the corresponding blockShape.
    - Within the block, [0, actualSize) is valid and participates in computation, and [actualSize, blockShape) is treated as padding. actualSize=0 indicates that the block does not participate in computation.
    - The 3rd dimension is fixed to 2.

## Deterministic Computation

- Deterministic computation is not supported by default. It can be enabled via the PyTorch switch (torch.use_deterministic_algorithms).

## Examples

- Basic example (BNSD layout, float16, mask_type=0)

    ```python
    import torch
    import torch_npu
    import cann_ops_transformer

    torch_npu.npu.set_device(0)
    torch.manual_seed(0)

    B, Nq, Nkv, Sq, Skv, D = 1, 32, 32, 128, 128, 128
    block_x, block_y = 128, 128
    scale = 1.0 / (D ** 0.5)

    # BNSD layout
    query = torch.randn(B, Nq, Sq, D, dtype=torch.float16)
    key = torch.randn(B, Nkv, Skv, D, dtype=torch.float16)
    value = torch.randn(B, Nkv, Skv, D, dtype=torch.float16)

    # Gradient of the final output to attentionOut
    d_out = torch.randn(B, Nq, Sq, D, dtype=torch.float16)

    # block_sparse_mask: [B, Nq, ceil(Sq/block_x), ceil(Skv/block_y)]
    block_sparse_mask = torch.ones(B, Nq, Sq // block_x, Skv // block_y, dtype=torch.uint8)

    block_shape = [block_x, block_y]

    # attention_out and softmax_lse are the outputs of the forward operator. In actual use, take them from the block_sparse_attention forward API
    # (return_softmax_lse=True). Here, construct them with an equivalent reference implementation to ensure the example can run independently and the three input parameters are self-consistent.
    scores = (query.float() @ key.float().transpose(-1, -2)) * scale
    attention_out = (torch.softmax(scores, dim=-1) @ value.float()).to(torch.float16)
    softmax_lse = torch.logsumexp(scores, dim=-1, keepdim=True)

    dq, dk, dv = cann_ops_transformer.block_sparse_attention_grad(
        d_out.npu(), query.npu(), key.npu(), value.npu(),
        attention_out.npu(), softmax_lse.npu(), block_sparse_mask.npu(),
        block_shape,
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
        num_key_value_heads=Nkv,
        scale_value=scale,
        mask_type=0,
    )
    torch_npu.npu.synchronize()
    assert dq.shape == query.shape
    assert dk.shape == key.shape
    assert dv.shape == value.shape
    ```

- Block-level variable-length mask example (BNSD layout, float16, mask_type=1)

    ```python
    import torch
    import torch_npu
    import cann_ops_transformer

    torch_npu.npu.set_device(0)
    torch.manual_seed(0)

    B, Nq, Nkv, Sq, Skv, D = 1, 32, 32, 128, 128, 128
    block_x, block_y = 64, 64
    max_block_num = max((Sq + block_x - 1) // block_x, (Skv + block_y - 1) // block_y)
    scale = 1.0 / (D ** 0.5)

    query = torch.randn(B, Nq, Sq, D, dtype=torch.float16)
    key = torch.randn(B, Nkv, Skv, D, dtype=torch.float16)
    value = torch.randn(B, Nkv, Skv, D, dtype=torch.float16)

    d_out = torch.randn(B, Nq, Sq, D, dtype=torch.float16)

    block_sparse_mask = torch.ones(
        B, Nq, (Sq + block_x - 1) // block_x, (Skv + block_y - 1) // block_y,
        dtype=torch.uint8
    )

    # atten_mask: valid length table within the block (INT32), shape [B, Nq, max_block_num, 2]
    # [..., 0] is actualSizeX in the Q direction, [..., 1] is actualSizeY in the KV direction, must satisfy 0 <= actualSize <= the corresponding blockShape
    # This example uses the full block length. actualSize=0 indicates that the block does not participate in computation
    atten_mask = torch.full((B, Nq, max_block_num, 2), block_x, dtype=torch.int32)
    atten_mask[..., 1] = block_y

    block_shape = [block_x, block_y]

    # attention_out and softmax_lse are the outputs of the forward operator. In actual use, take them from the block_sparse_attention forward API
    # (return_softmax_lse=True). Here, construct them with an equivalent reference implementation to ensure the example can run independently and the three input parameters are self-consistent.
    scores = (query.float() @ key.float().transpose(-1, -2)) * scale
    attention_out = (torch.softmax(scores, dim=-1) @ value.float()).to(torch.float16)
    softmax_lse = torch.logsumexp(scores, dim=-1, keepdim=True)

    dq, dk, dv = cann_ops_transformer.block_sparse_attention_grad(
        d_out.npu(), query.npu(), key.npu(), value.npu(),
        attention_out.npu(), softmax_lse.npu(), block_sparse_mask.npu(),
        block_shape,
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
        num_key_value_heads=Nkv,
        scale_value=scale,
        atten_mask=atten_mask.npu(),
        mask_type=1,
    )
    torch_npu.npu.synchronize()
    assert dq.shape == query.shape
    assert dk.shape == key.shape
    assert dv.shape == value.shape
    ```

> [!NOTE]
>
> - `attention_out` and `softmax_lse` must be self-consistent with `query`/`key`/`value`. In actual use, directly use the return values of the `block_sparse_attention` forward API when `return_softmax_lse=True`. The reference implementation in the example is only used to ensure the example can run independently.
