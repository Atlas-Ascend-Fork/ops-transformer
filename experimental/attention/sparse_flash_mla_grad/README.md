# SparseFlashMlaGrad（GLM 5.4，arch22）

Ascend C 实现，适用于 Atlas A2 和 A3。目录基于常规版
[arch22 SMLAG](../../../attention/sparse_flash_mla_grad) 和
[PR 17908](https://gitcode.com/cann/ops-transformer/pull/17908) 的
`7d581a57f7bc92fa04f66e3ea87a2592bca2a248`。
实验版与常规版使用同一算子名，构建和运行时请单独选用实验包。

## 接口与约束

`sparse_flash_mla_grad` 保留六个输出，依次为 dq、dori_kv、dcmp_kv、dsinks、
ori_softmax_l1_norm 和 cmp_softmax_l1_norm。未提供的分支返回空张量。
arch22 不需要 metadata，也不产生 ori_softmax_l1_norm。

| 模式 | 输入 | 掩码 |
| --- | --- | --- |
| SWA | ori_kv | ori_mask_mode=4，左窗口 127，右窗口 0 |
| CFA | 再传 cmp_kv 和 cmp_residual_kv | 原始窗口加压缩因果掩码，cmp_mask_mode=3 |
| SCFA | CFA 输入加 cmp_sparse_indices | 只访问可见前缀内选出的压缩 KV |
| 原始 KV 稀疏 | ori_kv、ori_sparse_indices、ori_topk_length | ori_mask_mode=0，不传压缩分支 |

仅 SCFA 支持额外 64 维 Q/K RoPE。使用下列接口时传入前向已旋转的分量。
算子不计算旋转角度，梯度对应旋转后的输入。正向分数为
`scale * (Q @ K.T + Q_rope @ K_rope.T)`，两个分支共同归一化。
V 只使用 KV 的前 512 维，因此内容梯度包含 dK 和 dV，RoPE 梯度只包含 dK 的后 64 维。
直接调用 ACLNN 时将三组内容和 RoPE 沿末维拼为 576 维，按相同顺序拆分返回的梯度。

```python
import cann_ops_transformer_custom as ops

result = ops.sparse_flash_mla_grad_scfa_rope(
    q, dout, attn_out, softmax_lse,
    ori_kv=ori_kv, cmp_kv=cmp_kv,
    q_rope=q_rope, ori_k_rope=ori_k_rope, cmp_k_rope=cmp_k_rope,
    cmp_sparse_indices=indices, cmp_residual_kv=residual,
    softmax_scale=scale, cmp_ratio=4,
)
dq, dk_ori, dk_cmp = result.dq, result.dori_kv, result.dcmp_kv
dq_r, dk_ori_r, dk_cmp_r = result.dq_rope, result.dori_k_rope, result.dcmp_k_rope
```

命名元组在上述六个输出后追加三路 RoPE 梯度。拆分结果为视图，后续算子要求连续内存时可调用 `.contiguous()`。

| 输入 | BSND | TND | 类型 |
| --- | --- | --- | --- |
| q、dout、attn_out | [B,S1,H,512] | [T1,H,512] | FP16 或 BF16 |
| ori_kv、cmp_kv | [B,S2或S3,1,512] | [T2或T3,1,512] | 同 q |
| 三路 RoPE | 各自内容的末维换成 64 | 同左 | 同 q |
| softmax_lse | [B,1,S1,H] | [1,T1,H] | FP32 |
| cmp_sparse_indices | [B,S1,1,K] | [T1,1,K] | INT32 |
| cmp_residual_kv | [B] | [B] | INT32 |

H 为 1 到 128。scale、压缩比、残余长度、索引和联合 LSE 必须与前向一致。
每个样本的压缩残余长度在 [0, cmp_ratio) 内。每行把有效索引放在前面，使用样本内下标，
有效部分不能包含负数或越界值。TND 需同时设置 `layout_q="TND", layout_kv="TND"`，
并为 q、ori_kv、cmp_kv 分别提供 `cu_seqlens_q`、`cu_seqlens_ori_kv`、`cu_seqlens_cmp_kv`，
均为从 0 开始、长度 B+1 的 INT32 累计长度。

## 构建和验证

在仓库根目录加载 CANN 环境，使用与 torch_npu 匹配的 PyTorch。A2 将 SoC 改为 ascend910b。
以下示例将 OPP 安装在独立目录，避免和常规版混用。

```bash
bash build.sh --pkg --experimental --soc=ascend910_93 --ops=sparse_flash_mla_grad -j32
mkdir -p "$PWD/.cache/opp"
bash build_out/cann-ops-transformer-custom_linux-aarch64.run --quiet --install-path="$PWD/.cache/opp"
source "$PWD/.cache/opp/vendors/custom_transformer/bin/set_env.bash"
export LD_LIBRARY_PATH="$PWD/.cache/opp/vendors/custom_transformer/op_api/lib:$LD_LIBRARY_PATH"
(cd torch_extension && TORCH_EXTENSION_EXPERIMENTAL=TRUE TORCH_EXTENSION_OPS=sparse_flash_mla_grad \
    TORCH_EXTENSION_VENDOR=custom python setup.py bdist_wheel)
python -m pip install --no-deps --upgrade --target=.cache/pta torch_extension/dist/cann_ops_transformer_custom-*.whl
PYTHONPATH="$PWD/.cache/pta:$PYTHONPATH" python -m pytest -q experimental/attention/sparse_flash_mla_grad/tests/pytest
```

测试使用 CPU FP64 自动求导对照 NPU 输出，包含不同头数、压缩长度、稀疏索引、
多样本变长输入、确定性重复运行以及错误维度检查。
