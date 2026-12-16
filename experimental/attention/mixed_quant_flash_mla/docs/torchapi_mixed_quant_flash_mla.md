# MixedQuantFlashMla：A16C4（quant_mode=3）

A16C4 是 KV 缓存伪量化模式，适用于 Ascend950 的 arch35（DAV_3510），调用配套的 `mixed_quant_flash_mla_metadata` 和 `mixed_quant_flash_mla` 接口。Torch 调用时使用 `QuantMode.A16C4_Q_BF16_KV_FP4_E2M1_PER_BLOCK` 或 `3`。本节示例使用直接调用。

| 项目 | 要求 |
| :--- | :--- |
| `q` / `attn_out` | `layout_q=layout_out="TND"`；BF16 Q 为 `[T, Nq, 512+Dr]`，BF16 输出为 `[T, Nq, 512]`，`head_dim_v=512`。`Nq` 支持 `1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128`。 |
| KV 分页 | `Nkv=1`，页大小 128；`PA_BNBD` 或 `PA_BBND`，不支持 `PA_NZ`。`P` 为物理页数。 |
| `k_cache` | 连续 `uint8`，每行 256 字节打包 512 个 E2M1 FP4 NoPE 值。`PA_BNBD` 为 `[P, 1, 128, 256]`，`PA_BBND` 为 `[P, 128, 1, 256]`。 |
| `k_descale` | BF16，数值须由调用方保证有限且非负（算子不做逐元素数值校验）。每个 KV token/head 沿 NoPE 的 head_dim 每 32 个值共用 1 个 scale。两种布局分别为 `[P, 1, 128, 16]` 和 `[P, 128, 1, 16]`。|
| `q_descale` | 保留参数位置。Torch 传 `None`，ACLNN 直调传 `nullptr`；直调仍兼容 FP32 `[0]`。A16C4 不读取这个输入。 |
| `q_rope` / `k_rope` | `q_rope` 始终为 `None`。`Dr=0` 时 Q 为 D512，`k_rope=None`；`Dr=64` 时 Q 为 D576，末 64 维为 RoPE，`k_rope` 必须是连续 BF16，对应 `[P, 1, 128, 64]` 或 `[P, 128, 1, 64]`。RoPE 由上游计算，不对其施加 D32 scale。 |
| 序列和页表 | `block_table` 为 `[B, max_pages]` 的 INT32，有效逻辑页映射到 `[0,P)`；`cache_seqlens` 为 `[B]` 的 INT32，实际 KV 长度可为 0，不超过 `max_seqlen_kv` 和页表容量；必须传 INT32 `cu_seqlens_q`（`[B+1]`，首项 0、末项 T），相邻前缀和之差不超过 `max_seqlen_q`；可选 INT32 `seqused_q`（`[B]`，不超过对应前缀和区间长度）。 |
| 长度和掩码 | 显式传 `1 <= max_seqlen_q <= 16`、`1 <= max_seqlen_kv <= max_pages * 128`。支持 `mask_mode=0`（所有有效 Query 看完整有效 KV）和 `mask_mode=3`（右下对齐因果掩码）。两种模式均须传 `attn_mask=None`。 |
| `metadata` | 由同版本 `mixed_quant_flash_mla_metadata` 生成，为 INT32 `[2, max_schedule_size]`。模式、布局、Q/KV 长度与上限、head 数及维度须与主算子一致；`head_dim_qk` 取 Q 的实际 512 或 576，`head_dim_v=512`。调度相关输入变化时重新生成。主算子会校验 metadata 行容量及头部版本/规格（mBaseSize、s2BaseSize、version 等），其余与主算子参数的一致性由调用方保证。 |
| `softmax_scale` / `softmax_lse` | 省略 scale 时使用 `1/sqrt(512+Dr)`；显式值须为有限正数。`return_softmax_lse=True` 时返回形状 `[Nq, T]` 的 FP32 LSE，否则返回形状 `[0]` 的空 FP32 Tensor。 |

每个 `uint8` 的低 4 位对应偶数 D，下一个奇数 D 放在高 4 位。E2M1 nibble 的最高位为符号位，低三位对应绝对值 `[0, 0.5, 1, 1.5, 2, 3, 4, 6]`。沿 512 个 NoPE 通道取 `k_descale[..., d // 32]`，在矩阵乘之前将 `FP4 值 × scale` 还原为 BF16。Torch 调用传入打包后的 `torch.uint8`，C++ 封装会将同一块存储描述为 `ACL_FLOAT4_E2M1`，不重新打包。直接调用 `aclnnMixedQuantFlashMla` 时，`kCache` 须使用 `ACL_FLOAT4_E2M1`：`PA_BNBD` 的逻辑形状为 `[P, 1, 128, 512]`，`PA_BBND` 为 `[P, 128, 1, 512]`。描述符的 shape、stride 和 storage offset 均以 4 bit 元素为单位，每行物理存储仍是 256 字节。这里的伪量化是指 FP4 用于存储 KV 的 NoPE 分量；AIV 在计算前将其反量化，Cube 不直接读取 FP4。Q 和可选的 K RoPE 始终保持 BF16。

```text
Knope[token, d] = BF16(E2M1(code[token, d]) × k_descale[token, d // 32])
score = (Qnope × Knopeᵀ + Qrope × Kropeᵀ) × softmax_scale
attn_out = softmax(score) × Knope
```

`Dr=0` 时省略 RoPE 项。V 共用反量化后的 `Knope`，不单独传 `v_cache`，也不使用 K 的 RoPE 分量。算子使用 FP32 统计和输出累积，送入 PV 矩阵乘的中间概率经 BF16 转换。页号映射范围、`k_descale` 数值以及 metadata 内部调度内容须符合调用方契约，不逐元素校验；`cu_seqlens_q`/`seqused_q`/`cache_seqlens` 的合法取值由 metadata 接口和主算子校验。

`mask_mode=3` 根据每个请求的有效 Q 长度 `Q` 与 KV 长度 `K` 隐式计算掩码，不需要 `2048×2048` 模板。请求内第 `i` 条 Query（从 0 开始）可访问 `clamp(K - Q + i + 1, 0, K)` 个 KV；如提供 `seqused_q`，以它作为有效 Q 长度。没有可见 KV 的 Query 行输出全零，请求 LSE 时该行的值为 `+inf`。主算子和 metadata 必须传相同的 `mask_mode`。例如 `Q=8, K=32768` 时，第 0 条与第 7 条分别可访问 32761 和 32768 条 KV。

直接使用 ACLNN 时，使用 `aclnnMixedQuantFlashMlaGetWorkspaceSize` / `aclnnMixedQuantFlashMla`。`qDescale` 和 `qRopeOptional` 传 `nullptr`，`kDescale` 传 BF16 D32 scale，`kRopeOptional` 按 D512/D576 选择。调用主算子前用配套 metadata 接口生成调度表。

### A16C4 Torch 调用示例

```python
import torch
import torch_npu
from cann_ops_transformer import ops

torch.npu.set_device(0)
dev = "npu:0"
q = torch.zeros(1, 1, 576, dtype=torch.bfloat16, device=dev)
# 0x22 两个 nibble 都是 E2M1 的 1.0，scale=1，V 恒为 1。
k = torch.full((1, 1, 128, 256), 0x22, dtype=torch.uint8, device=dev)
sc = torch.ones(1, 1, 128, 16, dtype=torch.bfloat16, device=dev)
kr = torch.zeros(1, 1, 128, 64, dtype=torch.bfloat16, device=dev)
bt = torch.tensor([[0]], dtype=torch.int32, device=dev)
lens = torch.tensor([128], dtype=torch.int32, device=dev)
cu = torch.tensor([0, 1], dtype=torch.int32, device=dev)
md = ops.mixed_quant_flash_mla_metadata(
    lens, 1, 1, 3, cu_seqlens_q=cu, max_seqlen_q=1,
    max_seqlen_kv=128, head_dim_qk=576, head_dim_v=512, layout_q='TND')
out, lse = ops.mixed_quant_flash_mla(
    q, k, None, sc, bt, lens, 3, cu_seqlens_q=cu, metadata=md,
    k_rope=kr, max_seqlen_q=1, max_seqlen_kv=128,
    layout_q="TND", layout_kv="PA_BNBD", layout_out="TND",
    return_softmax_lse=True)
torch.npu.synchronize()
assert out.shape == (1, 1, 512) and out.dtype == torch.bfloat16
assert lse.shape == (1, 1) and lse.dtype == torch.float32
torch.testing.assert_close(out.cpu().float(), torch.ones((1, 1, 512)))
```

对于无 RoPE 输入，将例中的 Q 改为 `[1, 1, 512]`，将 metadata 的 `head_dim_qk` 改为 `512`，主算子省略 `k_rope`。


### 构建和测试

```bash
bash build.sh --pkg --experimental --soc=ascend950 \
    --ops=mixed_quant_flash_mla,mixed_quant_flash_mla_metadata \
    --vendor_name=mixed_qfmla
```

安装到测试 vendor 后，构建对应的 experimental Torch 扩展。测试通过
`MIXED_QFMLA_TEST_PACKAGE` 指定已安装的 Python 包，通过 `MIXED_QFMLA_TEST_DEVICE`
指定进程可见的设备编号。

```bash
MIXED_QFMLA_TEST_PACKAGE=cann_ops_transformer_mixed_qfmla MIXED_QFMLA_TEST_DEVICE=0 \
    python3 -m pytest -q experimental/attention/mixed_quant_flash_mla/tests
```

测试覆盖 RoPE 0/64、两种分页布局、FP4 storage offset、空 KV、异常输入和 FD。
