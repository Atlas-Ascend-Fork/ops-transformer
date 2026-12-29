# FlashMla

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| <term>Ascend 960DT系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term> | × |
| <term>Atlas A2系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

`FlashMla` 使用分页 KV 缓存计算非量化的多头潜在注意力（Multi-head Latent Attention，MLA）。输入 `q` 和缓存中的 Key 均为 576 维，前 512 维不参与旋转位置编码（RoPE），后 64 维已应用 RoPE。算子使用全部 576 维计算注意力分数，取同一缓存的前 512 维作为 Value，因此无需单独传入 Value。

- **计算公式**：

  对每个batch，按`block_table`取出有效KV缓存，计算：

  $$
  K = K_{cache},\qquad V = K_{cache}[..., :DV]
  $$

  $$
  S = softmax\_scale \cdot QK^T + Mask
  $$

  $$
  Attention(Q,K,V) = Softmax(S)V
  $$

  开启`return_softmax_lse`后，算子还会返回每行注意力分数的指数和的对数（Log-Sum-Exp，简称LSE）。

  $$
  softmax\_lse = \log\sum_j e^{S_j}
  $$

  `Mask`在允许访问的位置为0，在屏蔽位置为负无穷。

> [!NOTE]
>
> B表示batch数，Q_T表示所有batch物理Query序列长度之和，Q_N表示Query头数，KV_N表示KV头数，D表示Query/Key逻辑头维，DV表示Value头维。

### 跨核归约时的行分批

当多个计算核分别处理不同的KV分片时，FlashDecode（FD）阶段按行归约各分片的结果。内核从调度信息`metadata`中读取当前任务的KV分片数`fdS2SplitNum`（记为`N`），自动确定每批处理的行数。

内核将计算LSE所需的局部最大值和指数和分别存入临时缓冲区。每个缓冲区的容量为6KB（6144字节），每个分片的每行数据占32字节。即使尾批不足8行，向量指令仍会从最后一个分片的起点加载256字节。因此，每批行数`r`需满足`(N - 1) × r × 32 + 256 ≤ 6144`。

`1 ≤ N ≤ 24`时每批最多处理8行，`25 ≤ N ≤ 185`时每批最多处理`⌊184 / (N - 1)⌋`行。例如，25份时每批最多处理7行，32份时最多处理5行。每批都对全部分片进行归约，尾批只处理剩余行。若分片数为0或缓冲区容不下一行，当前FD任务直接返回。

## 参数说明

默认值以公开的 PyTorch 接口为准。

### `flash_mla`

| 参数名 | 类别 | 数据类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `q` | 必选输入 | Tensor (FP16/BF16) | — | Query，头数为 1～128，头维为 576。轴顺序由 `layout_q` 指定。 |
| `k_cache` | 必选输入 | Tensor (FP16/BF16) | — | 分页 KV 缓存，与 `q` 同类型。KV 头数为 1，逻辑头维为 576。 |
| `block_table` | 必选输入 | Tensor (INT32) | `None` | 分页场景必传。形状为 `(B, max_num_blocks_per_seq)`，每行将该序列的逻辑页映射到物理缓存块。 |
| `cache_seqlens` | 必选输入 | Tensor (INT32) | `None` | 分页场景必传。形状为 `(B,)`，每项是该序列的有效 KV token 数。 |
| `cu_seqlens_q` | 条件输入 | Tensor (INT32) | `None` | 累积 Query 长度，形状为 `(B+1,)`，首项为 0，末项为 `Q_T`。`TND` 必传，其他布局不能传；不支持空 Tensor。 |
| `seqused_q` | 可选输入 | Tensor (INT32) | `None` | 每条序列实际使用的 Query 长度，形状为 `(B,)`。不支持空 Tensor。 |
| `sinks` | 可选输入 | Tensor (FP32) | `None` | 每个 Query 头的 sink logit，形状为 `(Q_N,)`。不传（`None`）表示关闭；不支持空 Tensor，传入空 Tensor 将被拦截。 |
| `attn_mask` | 条件输入 | Tensor (INT8) | `None` | 模式 3、4 必传形状为 `(2048, 2048)` 的掩码模板。模式 0 不能传。 |
| `metadata` | 输入 | Tensor (INT32) | `None` | 调用时须传入 `flash_mla_metadata` 返回的一维调度张量。生成时使用的序列长度、头数、头维、Query 布局和掩码配置须与本次调用一致。 |
| `head_dim_v` | 可选属性 | int | `512` | Value 和输出的头维，固定为 512。 |
| `softmax_scale` | 可选属性 | float | `1.0` | 点积的缩放系数。默认不按头维自动缩放。 |
| `mask_mode` | 可选属性 | int | `0` | 0 为无掩码，3 为右对齐因果掩码，4 为右对齐滑动窗口。 |
| `win_left` | 可选属性 | int | `-1` | 模式 4 的左窗口大小，`-1` 表示左侧无界。其他模式须为 `-1`。 |
| `win_right` | 可选属性 | int | `-1` | 模式 4 的右窗口大小，`-1` 表示右侧无界。其他模式须为 `-1`。 |
| `max_seqlen_q` | 可选属性 | int | `-1` | 最大 Query 长度。未提供有效的 `cu_seqlens_q` 和 `seqused_q` 时，须等于 Query 的 S 维长度。 |
| `max_seqlen_kv` | 可选属性 | int | `-1` | 最大 KV 长度。`-1` 表示未指定，其他取值须非负，仍须传 `cache_seqlens`。 |
| `layout_q` | 可选属性 | str | `"BSND"` | Query 布局，支持 `BSND`、`BNSD` 和 `TND`。 |
| `layout_kv` | 可选属性 | str | `"PA_BBND"` | 分页缓存布局，支持 `PA_BBND`、`PA_BNBD` 和 `PA_NZ`。 |
| `layout_out` | 可选属性 | str | `"BSND"` | 输出布局。`BSND`、`BNSD` 输入须保持相同布局，`TND` 输入可选 `TND` 或 `NTD`。 |
| `return_softmax_lse` | 可选属性 | bool | `False` | 是否返回有效的 `softmax_lse`。 |
| `attn_out` | 输出 | Tensor (FP16/BF16) | — | 注意力输出，与 `q` 同类型，按 `layout_out` 排布，头维为 512。 |
| `softmax_lse` | 输出 | Tensor (FP32) | — | 返回元组的第二项。开启时，`TND` 输入返回 `(Q_N, Q_T)`，其他输入返回 `(B, Q_N, Q_S)`。关闭时返回形状 `(0,)` 的空张量。 |

### `flash_mla_metadata`

| 参数名 | 类别 | 数据类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `cache_seqlens` | 必选输入 | Tensor (INT32) | — | 各序列的有效 KV 长度，形状为 `(B,)`，须与主算子一致。 |
| `num_heads_q` | 必选属性 | int | — | Query 头数，范围为 1～128。 |
| `num_heads_kv` | 必选属性 | int | — | KV 头数，配合 `flash_mla` 使用时为 1。 |
| `cu_seqlens_q` | 条件输入 | Tensor (INT32) | `None` | 累积 Query 长度，形状为 `(B+1,)`，首项为 0，末项为 `Q_T`。`TND` 必传，其他布局不能传；不支持空 Tensor。 |
| `seqused_q` | 可选输入 | Tensor (INT32) | `None` | 每条序列实际使用的 Query 长度，形状为 `(B,)`；不支持空 Tensor。 |
| `max_seqlen_q` | 可选属性 | int | `None` | 最大 Query 长度。`None` 按 `-1` 处理。两个 Query 长度张量均未传入时，须显式传入非负值。 |
| `max_seqlen_kv` | 可选属性 | int | `None` | 最大 KV 长度。`None` 按 `-1` 处理，表示未指定，也可传非负值。 |
| `head_dim_qk` | 可选属性 | int | `576` | Query 和 Key 的逻辑头维，固定为 576，包含旋转位置编码部分。 |
| `head_dim_v` | 可选属性 | int | `512` | Value 和输出的头维，固定为 512。 |
| `mask_mode` | 可选属性 | int | `None` | 掩码模式须与主算子一致。`None` 按 0 处理，支持 0、3、4。 |
| `win_left` | 可选属性 | int | `-1` | 模式 4 的左窗口大小，`-1` 表示左侧无界。其他模式须为 `-1`。 |
| `win_right` | 可选属性 | int | `-1` | 模式 4 的右窗口大小，`-1` 表示右侧无界。其他模式须为 `-1`。 |
| `layout_q` | 可选属性 | str | `"BSND"` | Query 布局，支持 `BSND`、`BNSD` 和 `TND`。 |
| `metadata` | 输出 | Tensor (INT32) | — | metadata的shape根据batch数和设备核数动态计算。 |

## 约束说明

- `flash_mla_metadata` 和 `flash_mla` 必须配套使用。先用 `flash_mla_metadata` 生成 `metadata`，再将返回值传给 `flash_mla`。两次调用的序列长度、头数、头维、Query 布局和掩码配置须一致。
- Query 为 `BSND` 或 `BNSD` 时，输出布局须与 Query 相同。省略 `seqused_q` 时，`max_seqlen_q` 须等于 Query 的 S 维长度。
- Query 为 `TND` 时，须传入以 0 开头的累积长度 `cu_seqlens_q`，输出布局须设为 `TND` 或 `NTD`。
- `sinks`、`cu_seqlens_q`、`seqused_q` 等可选 Tensor 入参不支持空 Tensor：省略时请使用 `None`（ACLNN/GE 使用 `nullptr`），传入空 Tensor 将被拦截报错。
- `mask_mode=0` 时不传 `attn_mask`。右对齐因果掩码（模式 3）和右对齐滑动窗口（模式 4）均使用 `2048 × 2048` 的 INT8 掩码模板，上三角为 1，对角线及下三角为 0。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| PyTorch API | [PyTorch 调用示例](./docs/torchapi_flash_mla.md#调用示例) | 先调用 `cann_ops_transformer.ops.flash_mla_metadata` 生成 `metadata`，再调用 `cann_ops_transformer.ops.flash_mla`，通过 `metadata=metadata` 传入上一步的返回值。 |
