# engram_hash

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:23:04.801Z pushedAt=2026-11-25T07:56:02.027Z nl=2 -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Not supported
<!-- end id7 -->

## Function

- **Description**:

  API for computing the n-gram hash index of the Engram gate. For each layer `l`, each token `t`, and each output column `c`, compute the int64 polynomial hash level by level according to the n-gram length, take modulo vocab, add the embedding table offset, and output an INT32 index.

- **Formula** (for each output element `[l, t, c]`, `last = c / tables + 1`, `tb = c % tables`):

  $$
  \begin{aligned}
  hash &= \mathrm{int64}(ids[t, 0]) \times mult[l, 0] \\
  hash &\mathrel{\oplus}= \mathrm{int64}(ids[t, k]) \times mult[l, k], \quad k = 1 \dots last \\
  r &= hash \bmod \mathrm{int64}(vocab[l, last-1, tb]) \\
  out[l, t, c] &= \mathrm{int32}(r) + offs[l, c]
  \end{aligned}
  $$

  The intermediate hash value is int64 (the product can reach $2^{62}$). `%` is truncated modulo (truncmod). When the remainder is negative, add `V` to correct it.

## Prototype

```python
cann_ops_transformer.engram_hash(ngram_token_ids, multipliers, vocab_sizes, offsets) -> Tensor
```

## Parameters

<table style="undefined;table-layout: fixed; width:1200px"><colgroup>
<col style="width: 140px">
<col style="width: 100px">
<col style="width: 100px">
<col style="width: 480px">
<col style="width: 140px">
<col style="width: 240px">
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
        <td>ngram_token_ids</td>
        <td>Tensor</td>
        <td>required</td>
        <td>N-gram token IDs.</td>
        <td>int32</td>
        <td>(T, N)</td>
    </tr>
    <tr>
        <td>multipliers</td>
        <td>Tensor</td>
        <td>required</td>
        <td>Hash multiplier of each layer. Corresponds to $mult[l, k]$ in the corresponding formula.</td>
        <td>int64</td>
        <td>(L, N)</td>
    </tr>
    <tr>
        <td>vocab_sizes</td>
        <td>Tensor</td>
        <td>required</td>
        <td>Size of each embedding table (prime bucket) for each n-gram length in each layer. Corresponds to $vocab[l, last-1, tb]$ in the corresponding formula.</td>
        <td>int32</td>
        <td>(L, N-1, tables)</td>
    </tr>
    <tr>
        <td>offsets</td>
        <td>Tensor</td>
        <td>required</td>
        <td>Embedding table offset of each hash bucket in each layer (prefix sum of vocabulary sizes). Corresponds to $offsets[l, c]$ in the corresponding formula.</td>
        <td>int32</td>
        <td>(L, C)</td>
    </tr>
    </tbody>
</table>

## Outputs

<table style="undefined;table-layout: fixed; width:1200px"><colgroup>
<col style="width: 140px">
<col style="width: 100px">
<col style="width: 100px">
<col style="width: 480px">
<col style="width: 140px">
<col style="width: 240px">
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
        <td>hash_indices</td>
        <td>Tensor</td>
        <td>required</td>
        <td>Embedding index after hashing. It is a newly allocated tensor. Corresponds to $out[l, t, c]$ in the corresponding formula.</td>
        <td>int32</td>
        <td>(L, T, C)</td>
    </tr>
    </tbody>
</table>

> Description: T indicates the number of tokens (num_tokens). N indicates the maximum n-gram length (max_ngram_size, not less than 2). L indicates the number of hash layers (num_ngram_layers). tables indicates the number of hash tables per n-gram (num_embed_table_per_ngram). C = (N - 1) × tables indicates the number of output columns (num_out_cols).

## Constraints

- This API supports use in inference scenarios.
- This API supports calls in single-operator mode and graph mode.
- Parameter constraints: The input and output support empty tensors. For non-empty tensors, each dimension must follow the specification constraints.
- Specification constraints:
  <!-- npu="950" id8 -->
  - <term>Ascend 950PR&950DT products</term>:
    - ngram_token_ids only supports the 2D format, and N cannot be less than 2.
    - vocab_sizes only supports the 3D format, the second dimension must be N-1, and L and tables cannot be less than 1.
    - The shape of multipliers must be (L, N), and the shape of offsets must be (L, C).
    - N has an upper limit and must fit the UB window of full-load SIMT.
    - T has no scale limit.
  <!-- end id8 -->

## Deterministic Computation

It defaults to a deterministic implementation.

## Examples

- Single-operator mode call:

  ```python
  import torch
  import torch_npu
  from cann_ops_transformer.ops import engram_hash

  torch_npu.npu.set_device(0)

  T = 4096
  N = 3
  L = 2
  tables = 8

  ngram_token_ids = torch.randint(0, 100000, (T, N), dtype=torch.int32, device="npu")
  multipliers = torch.randint(0, 100000, (L, N), dtype=torch.int64, device="npu")
  vocab_sizes = torch.randint(100000, 1000000, (L, N - 1, tables), dtype=torch.int32, device="npu")
  offsets = torch.randint(0, 1000, (L, (N - 1) * tables), dtype=torch.int32, device="npu")

  hash_indices = engram_hash(ngram_token_ids, multipliers, vocab_sizes, offsets)

  print(f"Output shape: {hash_indices.shape}")
  ```

- Graph mode call:

  ```python
  import torch
  import torch_npu
  import torchair
  from cann_ops_transformer.ops import engram_hash

  torch_npu.npu.set_device(0)

  T = 4096
  N = 3
  L = 2
  tables = 8

  class EngramHashModel(torch.nn.Module):
      def forward(self, ngram_token_ids, multipliers, vocab_sizes, offsets):
          return engram_hash(ngram_token_ids, multipliers, vocab_sizes, offsets)

  model = EngramHashModel().npu()
  npu_backend = torchair.get_npu_backend()
  model = torch.compile(model, backend=npu_backend, dynamic=False)

  ngram_token_ids = torch.randint(0, 100000, (T, N), dtype=torch.int32, device="npu")
  multipliers = torch.randint(0, 100000, (L, N), dtype=torch.int64, device="npu")
  vocab_sizes = torch.randint(100000, 1000000, (L, N - 1, tables), dtype=torch.int32, device="npu")
  offsets = torch.randint(0, 1000, (L, (N - 1) * tables), dtype=torch.int32, device="npu")

  hash_indices = model(ngram_token_ids, multipliers, vocab_sizes, offsets)
  ```
