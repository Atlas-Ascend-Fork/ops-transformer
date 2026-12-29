# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""CANNBotDSL FlashGDN 反向的 Torch 注册与分派适配层。"""

from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Optional

import torch
from cann_ops_transformer.op_builder import OpBuilder, get_as_library
from torch.library import impl


@lru_cache(None)
def _kernel_module(name):
    # 安装包将 op_dsl 放在适配器同级；源码目录放在 torch_extension 旁。
    # 只加载生产代码，不能导入测试辅助模块。
    prefix = ".op_dsl" if (Path(__file__).parent / "op_dsl").is_dir() else "..op_dsl"
    return import_module(f"{prefix}.{name}", __package__)


class FlashGdnGradOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("flash_gdn_grad", category="attention")

    def sources(self):
        # 此算子使用 DSL Host 启动器，无需 ACLNN 包装源文件。
        return []

    def schema(self):
        return [
            (
                "flash_gdn_grad(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
                "Tensor do, Tensor Akk, Tensor metadata, *, Tensor? dht=None, Tensor? Aqk=None, "
                "Tensor? initial_state=None, Tensor? chunk_states=None, Tensor? w=None, "
                "Tensor? u=None, Tensor? v_new=None, "
                "Tensor? g_cumsum=None, Tensor? q_rstd=None, Tensor? k_rstd=None, "
                "Tensor? beta_sigmoid=None, Tensor? A_log=None, Tensor? dt_bias=None, "
                "Tensor? cu_seqlens=None, int[]? cu_seqlens_cpu=None, Tensor? seqused=None, "
                "float? scale=None, "
                "bool use_qk_l2norm_in_kernel=False, bool use_gate_in_kernel=False, "
                "bool use_beta_sigmoid_in_kernel=False, bool allow_neg_eigval=False, "
                "bool disable_recompute=False, "
                'str layout="TND") -> (Tensor, Tensor, Tensor, Tensor?, Tensor, Tensor, '
                "Tensor?, Tensor?)"
            ),
            (
                "flash_gdn_grad_metadata(int batch_size, int n_heads_qk, int n_heads_v, int seqlens, *, "
                "Tensor? cu_seqlens=None, Tensor? seqused=None, "
                "int headdim_qk=128, int headdim_v=128, str layout='TND') -> Tensor"
            ),
        ]

    def register_meta(self):
        impl(get_as_library(), self.name, "Meta")(_flash_gdn_grad_meta)
        torch.library.register_fake("cann_ops_transformer::flash_gdn_grad_metadata")(
            _metadata_meta
        )


def _flash_gdn_grad_meta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    Akk: torch.Tensor,
    metadata: torch.Tensor,
    *,
    dht: Optional[torch.Tensor] = None,
    Aqk: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    chunk_states: Optional[torch.Tensor] = None,
    w: Optional[torch.Tensor] = None,
    u: Optional[torch.Tensor] = None,
    v_new: Optional[torch.Tensor] = None,
    g_cumsum: Optional[torch.Tensor] = None,
    q_rstd: Optional[torch.Tensor] = None,
    k_rstd: Optional[torch.Tensor] = None,
    beta_sigmoid: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[list[int]] = None,
    seqused: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    disable_recompute: bool = False,
    layout: str = "TND",
):
    shape, _ = _kernel_module("flash_gdn_grad_check").validate_public_backward_inputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        do=do,
        dht=dht,
        Aqk=Aqk,
        Akk=Akk,
        metadata=metadata,
        initial_state=initial_state,
        chunk_states=chunk_states,
        w=w,
        u=u,
        v_new=v_new,
        g_cumsum=g_cumsum,
        q_rstd=q_rstd,
        k_rstd=k_rstd,
        beta_sigmoid=beta_sigmoid,
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        layout=layout,
        _is_meta=True,
    )
    heads = v.shape[2 if layout == "BSND" else 1]
    length = v.shape[0 if layout == "TND" else 1 if layout == "BSND" else 2]
    batch = shape.batch
    padded_length = length + length % 2
    if layout == "TND":
        dbeta = torch.empty(
            (heads, padded_length), dtype=beta.dtype, device=beta.device
        )[:, :length].t()
    else:
        dbeta = torch.empty(
            (v.shape[0], heads, padded_length), dtype=beta.dtype, device=beta.device
        )[:, :, :length]
        dbeta = dbeta.transpose(1, 2)
    gate_shape = tuple(g.shape)
    if layout == "TND":
        gate_strides = (1, gate_shape[0])
    else:
        gate_strides = (gate_shape[1] * gate_shape[2], 1, gate_shape[1])
    public_d_gate = torch.empty_strided(
        gate_shape, gate_strides, dtype=g.dtype, device=g.device
    )
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty(
            (batch, heads, v.shape[-1], q.shape[-1]),
            dtype=torch.float32,
            device=q.device,
        )
        if initial_state is not None
        else None,
        public_d_gate,
        dbeta,
        torch.empty((heads,), dtype=torch.float32, device=q.device)
        if use_gate_in_kernel
        else None,
        torch.empty((heads,), dtype=torch.float32, device=q.device)
        if use_gate_in_kernel and dt_bias is not None
        else None,
    )


def _metadata_meta(
    batch_size,
    n_heads_qk,
    n_heads_v,
    seqlens,
    *,
    cu_seqlens=None,
    seqused=None,
    headdim_qk=128,
    headdim_v=128,
    layout="TND",
):
    capacity, device = _kernel_module("flash_gdn_grad_check").validate_metadata_inputs(
        cu_seqlens,
        seqused,
        batch_size,
        n_heads_qk,
        n_heads_v,
        seqlens,
        headdim_qk,
        headdim_v,
        layout,
        _is_meta=True,
    )
    return torch.empty(
        (capacity,),
        dtype=torch.int32,
        device=device if device is not None else torch.device("npu"),
    )


_builder = FlashGdnGradOpBuilder()
_builder.ensure_initialized()


@impl(get_as_library(), "flash_gdn_grad", "PrivateUse1")
def _flash_gdn_grad(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    Akk: torch.Tensor,
    metadata: torch.Tensor,
    *,
    dht: Optional[torch.Tensor] = None,
    Aqk: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    chunk_states: Optional[torch.Tensor] = None,
    w: Optional[torch.Tensor] = None,
    u: Optional[torch.Tensor] = None,
    v_new: Optional[torch.Tensor] = None,
    g_cumsum: Optional[torch.Tensor] = None,
    q_rstd: Optional[torch.Tensor] = None,
    k_rstd: Optional[torch.Tensor] = None,
    beta_sigmoid: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[list[int]] = None,
    seqused: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    disable_recompute: bool = False,
    layout: str = "TND",
):
    return _kernel_module("flash_gdn_grad").flash_gdn_grad_npu(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        do=do,
        dht=dht,
        Aqk=Aqk,
        Akk=Akk,
        metadata=metadata,
        initial_state=initial_state,
        chunk_states=chunk_states,
        w=w,
        u=u,
        v_new=v_new,
        g_cumsum=g_cumsum,
        q_rstd=q_rstd,
        k_rstd=k_rstd,
        beta_sigmoid=beta_sigmoid,
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        layout=layout,
    )


@torch.library.register_kernel("cann_ops_transformer::flash_gdn_grad_metadata", None)
def _metadata(
    batch_size,
    n_heads_qk,
    n_heads_v,
    seqlens,
    *,
    cu_seqlens=None,
    seqused=None,
    headdim_qk=128,
    headdim_v=128,
    layout="TND",
):
    return _kernel_module("flash_gdn_grad_metadata").flash_gdn_grad_metadata(
        batch_size=batch_size,
        n_heads_qk=n_heads_qk,
        n_heads_v=n_heads_v,
        seqlens=seqlens,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        headdim_qk=headdim_qk,
        headdim_v=headdim_v,
        layout=layout,
    )


def flash_gdn_grad(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    Akk: torch.Tensor,
    metadata: torch.Tensor,
    *,
    dht: Optional[torch.Tensor] = None,
    Aqk: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    chunk_states: Optional[torch.Tensor] = None,
    w: Optional[torch.Tensor] = None,
    u: Optional[torch.Tensor] = None,
    v_new: Optional[torch.Tensor] = None,
    g_cumsum: Optional[torch.Tensor] = None,
    q_rstd: Optional[torch.Tensor] = None,
    k_rstd: Optional[torch.Tensor] = None,
    beta_sigmoid: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[list[int]] = None,
    seqused: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    disable_recompute: bool = False,
    layout: str = "TND",
):
    """公开 Torch 反向接口，固定返回八项梯度元组。

    q/k/v/g/beta/do/Akk/metadata 始终必传，其余仅按关键字传入。
    反向按传入的 metadata 调度，不逐条核对 cu_seqlens 或 seqused 的值。
    调用方须在维度或序列边界变化后重新调用 flash_gdn_grad_metadata 生成快照。
    Q/K 的 Dk 和 V/do 的 Dv 均固定为 128，状态矩阵的末两维为 [128,128]。
    do 跟随前向 out：padded 固定为 BSND [B,S,Hv,Dv]，TND 为 [T,Hv,Dv]；dv 仍跟随 v。
    Torch dispatcher 按输入设备把 NPU 调用交给注册的 _flash_gdn_grad；
    Meta/Fake 仅校验张量属性并推导输出，不执行设备计算。
    重算模式禁止传入 Aqk/w/u/v_new/g_cumsum/chunk_states，保存模式要求这些缓存齐全。
    归一化融合开启时 q_rstd/k_rstd 两项必传且为 FP32，关闭时两项禁传。
    beta sigmoid 融合开启时 beta_sigmoid 必传；gate 开启时 A_log 必传，关闭时 A_log/dt_bias 禁传。
    禁传参数在 shape/dtype/device 检查前拒绝；cu_seqlens_cpu 预留且只能为 None。
    g 在 gate 开启时允许 BF16/FP32 原值，BF16 在设备运算中提升至 FP32；关闭时仅允许 FP32 有效值。
    beta 在 sigmoid 开启时允许 BF16/FP32，关闭时要求 FP32。
    dht/initial_state 可为 BF16 或 FP32，同时提供时 dtype 必须相同；内部使用 FP32 状态与累加。
    dht=None 表示零终态梯度，initial_state=None 表示零初态并返回 dh0=None；否则 dh0 为 FP32。
    g/beta/dg/dbeta 固定为 TND [T,Hv] 或 padded [B,S,Hv]。
    ACL Graph：图外生成原始 metadata，按相同配置预热后捕获；重放期间保持调度不变。
    数据更新使用原缓冲区 copy_；图 reset/销毁会等待设备任务，再释放图独占资源。
    TND 主输入和 dq/dk/dv 为 [T,H,D]，不支持 NTD 主输入。
    TND token 缓存为 [Hv,T,D]，g_cumsum/beta_sigmoid 为 [Hv,T]，逆范数为 [Hq,T]。
    chunk_states 为 BF16：padded 使用 [B,C,Hv,Dv,Dk]，TND 使用 [chunk_capacity,Hv,Dv,Dk]。
    """
    # torch.ops 会把整数转换为 bool，必须在分派前检查开关的原始类型。
    for name, value in (
        ("use_qk_l2norm_in_kernel", use_qk_l2norm_in_kernel),
        ("use_gate_in_kernel", use_gate_in_kernel),
        ("use_beta_sigmoid_in_kernel", use_beta_sigmoid_in_kernel),
        ("allow_neg_eigval", allow_neg_eigval),
        ("disable_recompute", disable_recompute),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"Parameter {name} must be bool")
    return torch.ops.cann_ops_transformer.flash_gdn_grad(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        do=do,
        dht=dht,
        Aqk=Aqk,
        Akk=Akk,
        metadata=metadata,
        initial_state=initial_state,
        chunk_states=chunk_states,
        w=w,
        u=u,
        v_new=v_new,
        g_cumsum=g_cumsum,
        q_rstd=q_rstd,
        k_rstd=k_rstd,
        beta_sigmoid=beta_sigmoid,
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        seqused=seqused,
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        disable_recompute=disable_recompute,
        layout=layout,
    )


def flash_gdn_grad_metadata(
    batch_size: int,
    n_heads_qk: int,
    n_heads_v: int,
    seqlens: int,
    *,
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
    headdim_qk: int = 128,
    headdim_v: int = 128,
    layout: str = "TND",
) -> torch.Tensor:
    """通过四个必选维度生成反向 metadata。

    headdim_qk 和 headdim_v 均固定为 128。cu_seqlens、seqused 及其他可选项只能按关键字传入。
    """
    return torch.ops.cann_ops_transformer.flash_gdn_grad_metadata(
        batch_size=batch_size,
        n_heads_qk=n_heads_qk,
        n_heads_v=n_heads_v,
        seqlens=seqlens,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        headdim_qk=headdim_qk,
        headdim_v=headdim_v,
        layout=layout,
    )
