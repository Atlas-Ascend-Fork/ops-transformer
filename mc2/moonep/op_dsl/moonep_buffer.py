# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Buffer：MoonEP 对外接口统一封装（dispatch / prefetch_weight / combine /
reduce_grad）；plan 在 dispatch 内部完成，不单独对外。

一个 ``Buffer`` 同时持有 MoonEP 通信上下文与 ElasticBuffer：构造时按形状
精算 workspace、按 ``comm_alg`` 端口策略建立传输连接（URMA 连接——
``auto`` 双平面 / ``clos_only`` 共享单平面）、定型窗口与 dtype；``dispatch`` 前向
内部生成 plan，后续 ``prefetch_weight`` / ``combine`` / ``reduce_grad``
复用同一 plan，反向 ``dispatch`` 直接传 ``plan=`` 免重规划。

用法：

    buf = Buffer(S, H, Hp, K, E, num_ep_ranks, group=group)

    # 前向
    hidden_nvsh, route_weights_nvs, cu_seqlens, plan = buf.dispatch(
        hidden_sh, route_weights_sk, topk_experts_sk, tokens_per_expert,
    )
    gate_pb, up_pb, down_pb = buf.prefetch_weight(
        plan=plan,
        local_gate_weight=w1, local_up_weight=w3, local_down_weight=w2,
    )
    output_sh, gathered_route_weights_sk, _ = buf.combine(
        plan=plan,
        hidden_nvsh=expert_output_nvsh,
        route_weights_nvs=route_weights_nvs,
    )

    # 反向：复用前向 plan
    grad_expert_output_nvsh, _, _, _ = buf.dispatch(grad_output_sh, plan=plan)
    grad_hidden_sh, _, _ = buf.combine(
        plan=plan, hidden_nvsh=grad_hidden_nvsh,
    )
    gate_rb, up_rb, down_rb = buf.reduce_grad(
        plan=plan,
        local_gate_grad=dw1, local_up_grad=dw3, local_down_grad=dw2,
    )
    buf.destroy()

W13 交织形态用 ``local_gate_up_weight`` + ``local_down_weight``（prefetch
返回 ``(views, scales)``，其中 views 为 ``(gate_up, down)``）；``local_*_scales``
同理成对传入。
"""

from __future__ import annotations

import threading
import warnings

import moonep_plan
import moonep_prefetch_weight as prefetch_weight
import moonep_reduce_grad as reduce_grad
import torch
import torch.distributed as dist
from moonep_comm import (
    URMA_MAX_ROW_SLICES,
    URMA_MAX_WRITE_BYTES,
    launch_urma_pack_tables,
)
from moonep_layout import PACK_TABLE_MAX_RANKS
from moonep_context import (
    HEAP_BASE,
    LAYOUT_TAIL_BYTES,
    MAX_E,
    MAX_R,
    SCALE_ALIGN_BYTES,
    check_heap_capacity,
    create_moonep_context,
    pick_weight_chunk,
    reduce_urma_region_end,
    sym_barrier,
    sync_transport_stream,
    urma_reduce_ring_plan,
    urma_ring_budget,
)
from moonep_plan import MoonepPlan

# 与 mc2/moe_ep_dispatch / moe_ep_combine 的 H_MAX / K_MAX 同源
MAX_H = 8192
MAX_K = 32
# W 行宽对齐约束（与归并合并 chunk 下限 512 对齐——合并组整除前提）
_W_ALIGN = 512
_UE8M0_BLOCK = 32  # mxfp8 block scale 粒度（每 32 权重元素 1 个 ue8m0 字节）
# UB 分块 fail-fast 试算界（fp32 更严口径——bf16 更宽，取严者构造期报错）
_CHUNK_TRIAL_UB = 16384
# 公开构造接受的通信端口策略值（comm_alg 枚举）：``"auto"`` = 组网中
# FullMesh 端口和 Clos 端口都会使用（共享主平面 + per-pair mesh 第二平面，
# 即双平面形态）；``"clos_only"`` = 只使用 Clos 端口、不使用 FullMesh
# 端口（不建 mesh 第二平面）。
_VALID_COMM_ALGS = ("auto", "clos_only")


def _normalize_comm_alg(comm_alg):
    """归一化通信端口策略为 ``"auto"`` / ``"clos_only"``。"""
    value = str(comm_alg).strip()
    if value not in _VALID_COMM_ALGS:
        raise ValueError(f"comm_alg supports only {_VALID_COMM_ALGS}, got {comm_alg!r}")
    return value


def _workspace_need(epn, w, gdtype, wdtype, rank_size):
    """moonep workspace（通信 buffer）实际容量的唯一真源（URMA 形态）。

    ``HEAP_BASE + reduce_urma_region_end(...) + LAYOUT_TAIL_BYTES``——
    公共区（权重/scale 发布区）+ reduce 直读控制面（``RING_HEAD_BYTES``）+
    落点环预算（满块域预留；贡献段留在用户张量原位免拷贝直读）+ 尾部对齐。
    3 组等宽与 W13 交织的窗口步长不同（LCM 对齐），按两者较大者预留。
    """
    grad_elem = 2 if gdtype in (torch.bfloat16, torch.float16) else 4
    weight_elem = int(wdtype.itemsize)
    scale_upper = _scale_upper_bytes(w)
    fp8 = prefetch_weight._is_fp8_weight(wdtype)
    if fp8:
        layouts = [
            ((w, w, w), (scale_upper,) * 3),
            ((2 * w, w), (_scale_upper_bytes(2 * w), scale_upper)),
        ]
    else:
        layouts = [((w, w, w), None), ((2 * w, w), None)]
    need = 0
    for widths, scale_widths in layouts:
        region_end = reduce_urma_region_end(
            epn,
            w,
            len(widths),
            grad_bytes_per_elem=grad_elem,
            rank_size=rank_size,
            widths=widths,
            scale_widths=scale_widths,
            weight_bytes=weight_elem,
        )
        need = max(need, HEAP_BASE + region_end + LAYOUT_TAIL_BYTES)
    return need


def _normalize_grad_dtype(grad_dtype):
    """grad_dtype 归一化："bf16"/"fp16"/"fp32"（或 torch.dtype）-> torch dtype。"""
    if isinstance(grad_dtype, str):
        if grad_dtype == "bf16":
            return torch.bfloat16
        if grad_dtype == "fp16":
            return torch.float16
        if grad_dtype == "fp32":
            return torch.float32
        raise TypeError(
            f"grad_dtype supports only 'bf16'/'fp16'/'fp32'"
            f" (or torch.bfloat16/torch.float16/torch.float32), "
            f"got {grad_dtype!r}"
        )
    if grad_dtype in (torch.bfloat16, torch.float16, torch.float32):
        return grad_dtype
    raise TypeError(
        f"grad_dtype supports only 'bf16'/'fp16'/'fp32'"
        f" (or torch.bfloat16/torch.float16/torch.float32), "
        f"got {grad_dtype!r}"
    )


def _normalize_weight_dtype(weight_dtype):
    """weight_dtype 归一化："bf16"/"fp16"/"e4m3fn"/"e5m2"（或 torch.dtype）-> torch dtype。"""
    if isinstance(weight_dtype, str):
        if weight_dtype == "bf16":
            return torch.bfloat16
        if weight_dtype == "fp16":
            return torch.float16
        if weight_dtype == "e4m3fn":
            return torch.float8_e4m3fn
        if weight_dtype == "e5m2":
            return torch.float8_e5m2
        raise TypeError(
            "weight_dtype supports only 'bf16'/'fp16'/'e4m3fn'/'e5m2' (or the corresponding torch"
            " dtype; uint8 is not supported — mxfp8 uses e4m3fn/e5m2), "
            f"got {weight_dtype!r}"
        )
    if weight_dtype in (
        torch.bfloat16,
        torch.float16,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ):
        return weight_dtype
    raise TypeError(
        "weight_dtype supports only 'bf16'/'fp16'/'e4m3fn'/'e5m2' (or the corresponding torch"
        f" dtype; uint8 is not supported — mxfp8 uses e4m3fn/e5m2), got {weight_dtype!r}"
    )


def _fp8_scale_width(hidden: int, dtype: torch.dtype) -> int:
    """dispatch FP8 直通形态的 scale 行宽（H1）。"""
    if dtype == torch.float32:
        return (int(hidden) + 127) // 128
    return ((int(hidden) + 31) // 32 + 1) // 2 * 2


def _scale_upper_bytes(w_elems):
    """单组 scale 行宽（字节）上界：ceil(W/32) 个 ue8m0 block scale，32B 对齐。"""
    raw = (int(w_elems) + _UE8M0_BLOCK - 1) // _UE8M0_BLOCK
    return (raw + SCALE_ALIGN_BYTES - 1) // SCALE_ALIGN_BYTES * SCALE_ALIGN_BYTES


def _validate_group(group, num_ep_ranks):
    """校验通信组与 EP rank 数，返回通信组 world size。"""
    if not isinstance(group, torch.distributed.ProcessGroup):
        raise TypeError(
            f"group must be a torch.distributed.ProcessGroup, got {type(group).__name__}"
        )
    rank_size = dist.get_world_size(group)
    if rank_size > MAX_R:
        raise ValueError(f"EP group size {rank_size} exceeds MAX_R={MAX_R}")
    if (
        not isinstance(num_ep_ranks, int)
        or isinstance(num_ep_ranks, bool)
        or not 2 <= num_ep_ranks <= MAX_R
    ):
        raise ValueError(
            f"num_ep_ranks must be an integer in 2–{MAX_R}, got {num_ep_ranks!r}"
        )
    if num_ep_ranks != rank_size:
        raise ValueError(
            f"num_ep_ranks={num_ep_ranks} does not match group world size={rank_size}"
        )
    return rank_size


def _validate_shape(S, H, Hp, K, E, rank_size):
    """校验 MoonEP 形状参数，返回权重行宽 W。"""
    if S < 1:
        raise ValueError(f"S must be >= 1, got {S}")
    if not 1 <= K <= MAX_K:
        raise ValueError(
            f"K must be in [1, {MAX_K}] (the moe_ep operator topK limit), got {K}"
        )
    if not 1 <= E <= MAX_E:
        raise ValueError(
            f"E must be in [1, {MAX_E}] (MoonEP uses a 2E virtual expert space), got {E}"
        )
    if E % rank_size != 0:
        raise ValueError(
            f"E={E} must be divisible by rank_size={rank_size} (epn = E // rank_size)"
        )
    if K > E:
        raise ValueError(
            f"K={K} cannot be greater than E={E} (the moe_ep operator requires top_k <= num_experts)"
        )
    if not 1 <= H <= MAX_H:
        raise ValueError(
            f"H must be in [1, {MAX_H}] (the moe_ep operator H_MAX), got {H}"
        )
    if Hp < 1:
        raise ValueError(f"Hp must be >= 1, got {Hp}")
    w = int(H) * int(Hp)
    if w % _W_ALIGN != 0:
        raise ValueError(
            f"W={w} must be a multiple of {_W_ALIGN} (row-width alignment constraint)"
        )
    return w


class Buffer:
    """MoonEP 统一对外接口（dispatch / prefetch_weight / combine /
    reduce_grad；plan 在 dispatch 内部完成）的 host 类。

    构造内化：workspace 精算 → 单通信组解析（moonep ctx 与 ElasticBuffer
    复用同一 ``ProcessGroup``）→ MoonepContext → dtype 定型。
    ``num_sms`` / ``token_padding`` 为预留参数，当前分别只接受 None 与缺省值。

    单 group 说明：MoonEP 数据面使用本 rank 私有注册 workspace，EB 自建
    注册内存；两者共用同一 HCCL communicator 是有意为之。``_ensure_eb`` 锁仅
    保护 EB 懒构造（防并发重复构造），不改变集合操作的流序——调用方须在常规
    HCCL 约束下，保证自身 ``dist.*`` 集合操作不与 MoonEP 建连/EB 操作并发。
    """

    def __init__(
        self,
        S: int,
        H: int,
        Hp: int,
        K: int,
        E: int,
        num_ep_ranks: int,
        group: torch.distributed.ProcessGroup,
        num_sms: int | None = None,
        token_padding: int = 128,
        *,
        weight_dtype: str | torch.dtype = "bf16",
        grad_dtype: str | torch.dtype = "bf16",
        comm_alg: str = "auto",
    ) -> None:
        """构造（集体调用）。

        Args:
            S: 每 rank token 数。
            H: hidden size（EB token 维，同时是专家 FFN 输入维）。
            Hp: 专家 FFN 中间维；权重行宽上界 ``W = H × Hp``。
            K: 每 token top-k。
            E: EP 组专家总数（``E % R == 0``）。
            num_ep_ranks: EP rank 数，取值 2–128，须等于 ``group`` 的 world
                size。
            group: 通信组（必选）。同一个组同时用于 MoonEP ctx 与
                ElasticBuffer。
            num_sms: 预留参数：计划开放的语义是 MoonEP kernel 使用的 AIV
                核数；当前仅支持 None。
            token_padding: 预留参数（当前不生效）。
            weight_dtype: 权重 dtype（bf16/fp16/e4m3fn/e5m2）。
            grad_dtype: 梯度 dtype（bf16/fp16/fp32）。
            comm_alg: 通信端口策略（仅支持 ``"auto"``/``"clos_only"``，
                缺省 ``"auto"``）。``"auto"`` 表示组网中的 FullMesh 端口和
                Clos 端口都会使用——共享（Clos）主平面 + per-pair mesh
                （FullMesh）第二平面，发射侧按等完成时间预算把部分流量分
                流到 mesh 面（双平面形态）；共享建连失败（fullmesh-only
                拓扑等）自动回退 per-pair mesh 形态（经
                ``effective_comm_model`` 对算子可见，调用方无感）。
                ``"clos_only"`` 表示只使用 Clos 端口、不使用 FullMesh
                端口——不建 mesh 第二平面；共享建连失败不回退 per-pair
                而是直接报错。
                端口策略为构造期绑定（连接注册内存不可变），全 rank 须
                一致（调用方保证）。
        """
        rank_size = _validate_group(group, num_ep_ranks)
        if num_sms is not None:
            raise NotImplementedError(
                f"num_sms is a reserved parameter; currently only None is supported, got {num_sms!r}"
            )
        if (
            not isinstance(token_padding, int)
            or isinstance(token_padding, bool)
            or token_padding <= 0
        ):
            raise ValueError(
                f"token_padding must be a positive integer, got {token_padding!r}"
            )
        w = _validate_shape(S, H, Hp, K, E, rank_size)
        gdtype = _normalize_grad_dtype(grad_dtype)
        wdtype = _normalize_weight_dtype(weight_dtype)
        pick_weight_chunk(w, _CHUNK_TRIAL_UB)
        epn = E // rank_size
        comm_alg = _normalize_comm_alg(comm_alg)
        # 单笔写上限防御位：组行宽超 URMA 单笔写上限由行内切片路径
        # （urma_fill_write_row 编译期展开）；切片数超展开上限时
        # 构造期报错——超限行静默发射超限 WQE 属引擎未定义行为。
        # 构造期按等宽三组最宽行（W）校验；W13 交织（2W 行）在
        # prefetch 按实际组形态校验（用户可能不用 W13，不得按 2W
        # 提前拒绝）
        row_bytes = w * wdtype.itemsize
        slices = (row_bytes + URMA_MAX_WRITE_BYTES - 1) // URMA_MAX_WRITE_BYTES
        if slices > URMA_MAX_ROW_SLICES:
            raise ValueError(
                f"URMA weight row width {row_bytes} B needs {slices} in-row slice(s), "
                f"exceeding the compile-time expansion cap of {URMA_MAX_ROW_SLICES} slices "
                f"(single-write upper bound {URMA_MAX_WRITE_BYTES} B) — "
                "please reduce H/Hp"
            )
        # 构造期预校验（URMA 形态 reduce 落点环契约——urma_reduce_
        # ring_plan 单一真源）：两种标准形态（等宽 3 组 / W13 交织，
        # 含变宽组的逐组环子区布局）的单块环需求，对照构造期预留
        # 预算复验（预算按最坏形态预留、必过，防御位——源公式漂移
        # 即报错）。W13 形态行宽无法分块（窄奇数行）时该形态不可用，
        # 跳过预校验（首次 reduce 按实际形状报错）。
        grad_16bit = gdtype in (torch.bfloat16, torch.float16)
        grad_elem = 2 if grad_16bit else 4
        ring_budget = urma_ring_budget(rank_size, grad_elem, w_elems=w)
        urma_reduce_ring_plan(
            (w, w, w), rank_size, grad_16bit, budget_bytes=ring_budget
        )
        try:
            urma_reduce_ring_plan(
                (2 * w, w), rank_size, grad_16bit, budget_bytes=ring_budget
            )
        except ValueError:
            pass
        heap_need = _workspace_need(epn, w, gdtype, wdtype, rank_size)

        self._group = group
        self._ctx = create_moonep_context(
            group=self._group,
            workspace_bytes=heap_need,
            comm_alg=comm_alg,
        )
        self._ctx.weight_dtype = wdtype
        self._ctx.grad_dtype = gdtype
        check_heap_capacity(self._ctx, heap_need, "Buffer construction")
        # URMA 族形态：构造期一次写 SQE 不变字打包表（连接不变字——
        # push/pull kernel 头 MTE2 整表装载为唯一装载形态）。R 超
        # PACK_TABLE_MAX_RANKS 或分组兜底形态不建表（pack_tables_valid
        # = False）——此类上下文的 prefetch/reduce 调用在算子入口显式
        # 报错（无 kernel 内逐 peer 打包回退路径）。
        self._ctx.pack_tables_valid = False
        if (
            str(self._ctx.effective_comm_model)
            in ("CLOS_ONLY", "FULLMESH_ONLY", "CLOS_FULLMESH_DUALPLANE")
            and 2 <= int(self._ctx.rank_size) <= PACK_TABLE_MAX_RANKS
            and (
                str(self._ctx.effective_comm_model) != "CLOS_ONLY"
                or (
                    self._ctx.connection_table is None
                    and len(self._ctx.urma_connections or ()) == 1
                )
            )
        ):
            try:
                launch_urma_pack_tables(self._ctx.ctx_tensor, self._ctx.rank_size)
            except Exception:
                # 构造失败路径显式断连：已建连接不留进程级活连接表（调用
                # 方拿不到对象、无法执行 destroy——atexit 兜底之外的即时
                # 清理；重复构造不累积泄漏）
                self._ctx.close()
                raise
            self._ctx.pack_tables_valid = True
        if not self._ctx.pack_tables_valid:
            # 构造期显式告警：不支持形态的失败面从「首次调 prefetch/reduce
            # 才报错」前移到构造点（plan 与 EB 委托路径不受影响，故不硬拒）
            if not 2 <= int(self._ctx.rank_size) <= PACK_TABLE_MAX_RANKS:
                why = (
                    f"rank_size={int(self._ctx.rank_size)} outside the "
                    f"pack-table range [2, {PACK_TABLE_MAX_RANKS}]"
                )
            else:
                why = "group-fallback or multi-connection Clos connection form"
            warnings.warn(
                "URMA pack tables were not built at construction ("
                + why
                + "); prefetch_weight/reduce_grad will raise on call — "
                "plan and the ElasticBuffer delegate paths remain available",
                stacklevel=2,
            )
        self._eb = None  # 懒构造（首调 dispatch/combine）
        self._eb_lock = threading.Lock()  # 首调并发守卫（EB 构造不可重入）
        self._nmtr = int(S)
        self._S, self._K, self._E = int(S), int(K), int(E)
        self._H = int(H)
        self._epn = epn
        self._Hp = int(Hp)
        self._weight_dtype = wdtype
        self._grad_dtype = gdtype
        self._comm_alg = comm_alg
        self._heap_need = heap_need
        self._heap_bytes = self._ctx.workspace_bytes
        self._rank = self._ctx.rank
        self._rank_size = self._ctx.rank_size
        self._num_sms = num_sms
        self._token_padding = token_padding
        self._handle_fwd = None
        self._handle_bwd = None
        self._handle_fwd_plan = None
        self._handle_bwd_plan = None
        self._destroyed = False

    # ------------------------------------------------------------------
    # 内部守卫
    # ------------------------------------------------------------------

    def _require_alive(self):
        if self._destroyed or self._ctx is None:
            raise RuntimeError(
                "Buffer has been destroyed: use of view/plan tensors must precede destroy"
            )
        return self._ctx

    def _ensure_eb(self):
        if self._eb is not None:
            return
        with self._eb_lock:
            if self._eb is not None:
                return
            try:
                from cann_ops_transformer.ops import ElasticBuffer
            except ImportError as exc:
                raise ImportError(
                    "dispatch/combine requires cann_ops_transformer (ElasticBuffer). "
                    "Install: pip install <cann_ops_transformer whl>"
                ) from exc
            eb_kwargs = {}
            if self._comm_alg is not None:
                # 端口策略传导到 dispatch/combine 载体（EB 的 comm_alg 同
                # 枚举同语义——同一实例全部通信走同一端口策略）；未指定
                # （含旧 URMA 别名）保持 EB 缺省
                eb_kwargs["comm_alg"] = self._comm_alg
            self._eb = ElasticBuffer(
                self._group,
                num_max_tokens_per_rank=self._nmtr,
                hidden=self._H,
                num_topk=self._K,
                **eb_kwargs,
            )

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def _plan(
        self, tokens_per_expert: torch.Tensor, topk_experts_sk: torch.Tensor
    ) -> MoonepPlan:
        """内部规划入口（由正向 dispatch 调用）；不公开。"""
        ctx = self._require_alive()
        if tokens_per_expert.shape[0] != self._E:
            raise ValueError(
                f"tokens_per_expert.shape[0]={tokens_per_expert.shape[0]} "
                f"!= construction-time E={self._E}"
            )
        if tuple(topk_experts_sk.shape) != (self._S, self._K):
            raise ValueError(
                f"topk_experts_sk.shape={tuple(topk_experts_sk.shape)} "
                f"!= construction-time (S, K)=({self._S}, {self._K})"
            )
        return moonep_plan.moonep_plan(ctx, tokens_per_expert, topk_experts_sk)

    def dispatch(
        self,
        hidden_sh: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        route_weights_sk: torch.Tensor | None = None,
        topk_experts_sk: torch.Tensor | None = None,
        tokens_per_expert: torch.Tensor | None = None,
        *,
        plan: MoonepPlan | None = None,
        do_cpu_sync: bool = True,
    ) -> tuple[
        torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        torch.Tensor | None,
        torch.Tensor,
        MoonepPlan,
    ]:
        """正向（建 plan）或反向（复用 plan）pass 的 token dispatch。

        正向：传 ``topk_experts_sk`` + ``tokens_per_expert``（``plan`` 留空），plan 在
        内部构建；返回 ``(hidden_nvsh, route_weights_nvs, cu_seqlens, plan)``。
        plan 复用：传 ``plan=`` + ``route_weights_sk`` 做同路由正向再 dispatch；只传
        ``plan=``（不带权重）做反向梯度再 dispatch。

        ``hidden_sh`` 接受 ``bf16/fp16`` 张量，或 FP8 透传 ``(x_fp8, scales)`` 元组；FP8
        元组格式与 scales 约束由本层校验。
        """
        self._require_alive()
        if isinstance(hidden_sh, tuple):
            if len(hidden_sh) != 2 or not all(
                isinstance(item, torch.Tensor) for item in hidden_sh
            ):
                raise TypeError(
                    "hidden_sh must be a Tensor or an (x_fp8, scales) tuple"
                )
            hidden_tensor, hidden_scales = hidden_sh
            if hidden_tensor.dtype not in (
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            ):
                raise TypeError(
                    "the first element of the hidden_sh tuple must be float8_e4m3fn/float8_e5m2,"
                    f"got {hidden_tensor.dtype}"
                )
            if hidden_scales.dtype not in (
                torch.float32,
                torch.float8_e8m0fnu,
                torch.uint8,
            ):
                raise TypeError(
                    "hidden_sh scales must be float32/float8_e8m0/uint8,"
                    f"got {hidden_scales.dtype}"
                )
            if not hidden_tensor.is_contiguous():
                raise ValueError("hidden_sh x_fp8 must be a contiguous tensor")
            if not hidden_scales.is_contiguous():
                raise ValueError("hidden_sh scales must be a contiguous tensor")
            if tuple(hidden_tensor.shape) != (self._S, self._H):
                raise ValueError(
                    f"hidden_sh x_fp8.shape={tuple(hidden_tensor.shape)} "
                    f"must be (S, H)=({self._S}, {self._H})"
                )
            expected_h1 = _fp8_scale_width(self._H, hidden_scales.dtype)
            if tuple(hidden_scales.shape) != (self._S, expected_h1):
                raise ValueError(
                    f"hidden_sh scales.shape={tuple(hidden_scales.shape)} "
                    f"must be (S, H1)=({self._S}, {expected_h1})"
                )
        else:
            if hidden_sh.dtype not in (torch.bfloat16, torch.float16):
                raise TypeError(
                    "hidden_sh dtype must be bfloat16/float16, or an FP8 tuple,"
                    f"got {hidden_sh.dtype}"
                )
            if not hidden_sh.is_contiguous():
                raise ValueError("hidden_sh must be a contiguous tensor")
            if tuple(hidden_sh.shape) != (self._S, self._H):
                raise ValueError(
                    f"hidden_sh.shape={tuple(hidden_sh.shape)} must be (S, H)="
                    f"({self._S}, {self._H})"
                )
        if plan is not None:
            if topk_experts_sk is not None or tokens_per_expert is not None:
                raise ValueError(
                    "when passing plan (plan reuse), topk/tpe must not be passed"
                )
            if not isinstance(plan, MoonepPlan):
                raise TypeError(f"plan must be a MoonepPlan, got {type(plan).__name__}")
            # 提供 route_weights_sk = 正向 plan 复用（同路由再 dispatch，带权重）；
            # 不带权重 = 反向梯度再 dispatch（recv_w 为 None）。
            return self._dispatch_and_return(
                hidden_sh,
                plan,
                do_cpu_sync,
                route_weights_sk,
                forward=route_weights_sk is not None,
            )
        if topk_experts_sk is None or tokens_per_expert is None:
            raise ValueError(
                "forward dispatch requires topk_experts_sk and tokens_per_expert"
            )
        if tokens_per_expert.shape[0] != self._E:
            raise ValueError(
                f"tokens_per_expert.shape[0]={tokens_per_expert.shape[0]} "
                f"!= construction-time E={self._E}"
            )
        if tuple(topk_experts_sk.shape) != (self._S, self._K):
            raise ValueError(
                f"topk_experts_sk.shape={tuple(topk_experts_sk.shape)} "
                f"!= construction-time (S, K)=({self._S}, {self._K})"
            )
        if route_weights_sk is not None and tuple(route_weights_sk.shape) != (
            self._S,
            self._K,
        ):
            raise ValueError(
                f"route_weights_sk.shape={tuple(route_weights_sk.shape)} "
                f"!= construction-time (S, K)=({self._S}, {self._K})"
            )
        plan = moonep_plan.moonep_plan(self._ctx, tokens_per_expert, topk_experts_sk)
        return self._dispatch_and_return(
            hidden_sh, plan, do_cpu_sync, route_weights_sk, forward=True
        )

    def _dispatch_and_return(self, x, plan, do_cpu_sync, topk_weights, forward):
        expected_epn = self._E // self._rank_size
        etc_shape = tuple(plan.experts_to_copy.shape)
        if etc_shape != (self._rank_size, expected_epn):
            raise ValueError(
                f"plan expert space does not match the current Buffer: "
                f"etc.shape={etc_shape}, expected=({self._rank_size}, {expected_epn})"
            )
        if plan.cu_seqlens.numel() != 2 * expected_epn:
            raise ValueError(
                f"plan.cu_seqlens.numel()={plan.cu_seqlens.numel()} "
                f"!= 2*epn={2 * expected_epn}"
            )
        if tuple(plan.vtopk.shape) != (self._S, self._K):
            raise ValueError(
                f"plan.vtopk.shape={tuple(plan.vtopk.shape)} "
                f"!= construction-time (S, K)=({self._S}, {self._K})"
            )
        self._ensure_eb()
        dispatch_kwargs = {
            "topk_weights": (
                topk_weights.float() if topk_weights is not None else None
            ),
            "do_cpu_sync": do_cpu_sync,
        }
        dispatch_kwargs.update(
            {
                "topk_idx": plan.vtopk,
                "num_experts": 2 * self._E,
                "num_max_tokens_per_rank": self._nmtr,
            }
        )
        recv_x, _meta, recv_w, handle = self._eb.dispatch(x, **dispatch_kwargs)
        if forward:
            self._handle_fwd = handle
            self._handle_fwd_plan = plan
        else:
            self._handle_bwd = handle
            self._handle_bwd_plan = plan
        return recv_x, recv_w, plan.cu_seqlens, plan

    def _dispatch_cached(
        self,
        hidden_sh: torch.Tensor,
        *,
        plan: MoonepPlan,
        handle,
        route_weights_sk: torch.Tensor | None = None,
        do_cpu_sync: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, MoonepPlan]:
        """Replay a caller-managed ElasticBuffer dispatch handle."""
        self._require_alive()
        self._ensure_eb()
        if hidden_sh.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(
                f"hidden_sh dtype must be bfloat16/float16, got {hidden_sh.dtype}"
            )
        if not hidden_sh.is_contiguous():
            raise ValueError("hidden_sh must be a contiguous tensor")
        if tuple(hidden_sh.shape) != (self._S, self._H):
            raise ValueError(
                f"hidden_sh.shape={tuple(hidden_sh.shape)} must be (S, H)="
                f"({self._S}, {self._H})"
            )
        if not isinstance(plan, MoonepPlan):
            raise TypeError(f"plan must be a MoonepPlan, got {type(plan).__name__}")
        if route_weights_sk is not None and tuple(route_weights_sk.shape) != (
            self._S,
            self._K,
        ):
            raise ValueError(
                f"route_weights_sk.shape={tuple(route_weights_sk.shape)} "
                f"!= construction-time (S, K)=({self._S}, {self._K})"
            )
        recv_x, _meta, recv_w, _handle = self._eb.dispatch(
            hidden_sh,
            handle=handle,
            topk_weights=(
                route_weights_sk.float() if route_weights_sk is not None else None
            ),
            do_cpu_sync=do_cpu_sync,
        )
        return recv_x, recv_w, plan.cu_seqlens, plan

    def prefetch_weight(
        self,
        *,
        plan: MoonepPlan,
        local_gate_weight: torch.Tensor | None = None,
        local_up_weight: torch.Tensor | None = None,
        local_down_weight: torch.Tensor | None = None,
        local_gate_up_weight: torch.Tensor | None = None,
        local_gate_scales: torch.Tensor | None = None,
        local_up_scales: torch.Tensor | None = None,
        local_down_scales: torch.Tensor | None = None,
        local_gate_up_scales: torch.Tensor | None = None,
        async_finish: bool = False,
    ):
        """将本家权重推送到各 rank 的 prefetch 槽位。

        返回 ``(views, scales)``：3 组形态 views 为 ``(gate, up, down)``，W13
        交织形态为 ``(gate_up, down)``；scales 逐组对应权重，未量化时为空
        元组。``async_finish=True`` 时返回 ``((views, scales), event)``。
        """
        ctx = self._require_alive()
        if not isinstance(plan, MoonepPlan):
            raise TypeError(
                f"prefetch_weight requires a MoonepPlan, got {type(plan).__name__}"
            )
        if local_gate_up_weight is None:
            if any(
                x is None
                for x in (local_gate_weight, local_up_weight, local_down_weight)
            ):
                raise ValueError(
                    "prefetch_weight: the 3-group form requires gate/up/down together; "
                    "the W13 form takes local_gate_up_weight + local_down_weight"
                )
            if local_gate_up_scales is not None:
                raise ValueError(
                    "prefetch_weight: W13 scales cannot be used for the 3-group form"
                )
            weights = (local_gate_weight, local_up_weight, local_down_weight)
            scale_args = (local_gate_scales, local_up_scales, local_down_scales)
        else:
            if local_gate_weight is not None or local_up_weight is not None:
                raise ValueError(
                    "prefetch_weight: the W13 form does not accept separate gate/up arguments"
                )
            if local_gate_scales is not None or local_up_scales is not None:
                raise ValueError(
                    "prefetch_weight: the W13 form does not accept separate gate/up scales; "
                    "pass local_gate_up_scales"
                )
            if local_down_weight is None:
                raise ValueError(
                    "prefetch_weight: the W13 form requires local_down_weight together"
                )
            weights = (local_gate_up_weight, local_down_weight)
            scale_args = (local_gate_up_scales, local_down_scales)
        provided = [s is not None for s in scale_args]
        if any(provided) and not all(provided):
            raise ValueError(
                "prefetch_weight: scales must be provided as a whole group or all omitted"
            )
        scales = tuple(scale_args) if all(provided) else None

        result = prefetch_weight.prefetch_weight(
            ctx,
            plan.experts_to_copy,
            weights,
            self._epn,
            local_scales=scales,
            async_finish=async_finish,
        )
        if async_finish:
            (views, scale_views), event = result
        else:
            views, scale_views = result
        out = (
            (views[0], views[1], views[2]) if len(views) == 3 else (views[0], views[1])
        )
        if async_finish:
            return (out, scale_views), event
        return out, scale_views

    def combine(
        self,
        *,
        plan: MoonepPlan,
        hidden_nvsh: torch.Tensor,
        route_weights_nvs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, object]:
        """聚合专家输出。

        传 ``route_weights_nvs`` 做正向加权；省略时按最近一次 dispatch 的方向
        （支持正向不带权重 / 推理 combine 不带权重的形态）。
        """
        self._require_alive()
        self._ensure_eb()
        if not isinstance(plan, MoonepPlan):
            raise TypeError(f"combine requires a MoonepPlan, got {type(plan).__name__}")
        if not isinstance(hidden_nvsh, torch.Tensor):
            raise TypeError(
                f"hidden_nvsh must be a torch.Tensor, got {type(hidden_nvsh).__name__}"
            )
        if route_weights_nvs is not None and not isinstance(
            route_weights_nvs, torch.Tensor
        ):
            raise TypeError(
                "route_weights_nvs must be a torch.Tensor or None, "
                f"got {type(route_weights_nvs).__name__}"
            )
        if hidden_nvsh.dim() != 2 or hidden_nvsh.shape[1] != self._H:
            raise ValueError(
                f"hidden_nvsh.shape={tuple(hidden_nvsh.shape)} must be [cap, H={self._H}]"
            )
        if hidden_nvsh.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(
                f"hidden_nvsh dtype must be bfloat16/float16, got {hidden_nvsh.dtype}"
            )
        if not hidden_nvsh.is_contiguous():
            raise ValueError("hidden_nvsh must be a contiguous tensor")
        if route_weights_nvs is not None:
            if (
                route_weights_nvs.dim() != 1
                or route_weights_nvs.dtype != torch.float32
                or not route_weights_nvs.is_contiguous()
            ):
                raise ValueError(
                    "route_weights_nvs must be a contiguous 1D float32 tensor whose row count equals the recv row count of the corresponding dispatch"
                )
            if route_weights_nvs.numel() != hidden_nvsh.shape[0]:
                raise ValueError(
                    f"route_weights_nvs.numel()={route_weights_nvs.numel()} "
                    f"!= hidden_nvsh.shape[0]={hidden_nvsh.shape[0]}"
                )
        have_fwd = self._handle_fwd is not None
        have_bwd = self._handle_bwd is not None
        if route_weights_nvs is not None:
            fwd = True
        elif have_fwd and have_bwd:
            raise RuntimeError(
                "combine direction ambiguity: both forward and reverse have unconsumed dispatch handles; "
                "combine one direction first (or pass route_weights_nvs to indicate forward)"
            )
        elif have_fwd:
            fwd = True
        elif have_bwd:
            fwd = False
        else:
            raise RuntimeError(
                "combine requires one dispatch call first (forward or reverse)"
            )
        handle = self._handle_fwd if fwd else self._handle_bwd
        bound_plan = self._handle_fwd_plan if fwd else self._handle_bwd_plan
        if handle is None:
            raise RuntimeError(
                "combine cannot find a handle for the corresponding dispatch — call the same-direction "
                "dispatch first (single direction, single in-flight)"
            )
        if plan is not bound_plan:
            raise RuntimeError(
                "combine's plan does not match the most recent same-direction dispatch "
                "(another plan cannot be inserted between a same-direction dispatch and combine)"
            )
        out, out_w = self._eb.combine(
            hidden_nvsh, handle, topk_weights=route_weights_nvs
        )
        # 用后即清：重复 combine / 复用旧 handle 立即报错
        if fwd:
            self._handle_fwd = None
            self._handle_fwd_plan = None
        else:
            self._handle_bwd = None
            self._handle_bwd_plan = None
        return out, out_w, None

    def _combine_cached(
        self,
        *,
        plan: MoonepPlan,
        hidden_nvsh: torch.Tensor,
        route_weights_nvs: torch.Tensor | None,
        handle,
    ) -> tuple[torch.Tensor, torch.Tensor | None, object]:
        """Combine with a caller-managed cached dispatch handle."""
        self._require_alive()
        self._ensure_eb()
        if not isinstance(plan, MoonepPlan):
            raise TypeError(f"combine requires a MoonepPlan, got {type(plan).__name__}")
        if not isinstance(hidden_nvsh, torch.Tensor):
            raise TypeError(
                f"hidden_nvsh must be a torch.Tensor, got {type(hidden_nvsh).__name__}"
            )
        if route_weights_nvs is not None and not isinstance(
            route_weights_nvs, torch.Tensor
        ):
            raise TypeError(
                "route_weights_nvs must be a torch.Tensor or None, "
                f"got {type(route_weights_nvs).__name__}"
            )
        if hidden_nvsh.dim() != 2 or hidden_nvsh.shape[1] != self._H:
            raise ValueError(
                f"hidden_nvsh.shape={tuple(hidden_nvsh.shape)} must be [cap, H={self._H}]"
            )
        if hidden_nvsh.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(
                f"hidden_nvsh dtype must be bfloat16/float16, got {hidden_nvsh.dtype}"
            )
        if not hidden_nvsh.is_contiguous():
            raise ValueError("hidden_nvsh must be a contiguous tensor")
        if route_weights_nvs is not None:
            if (
                route_weights_nvs.dim() != 1
                or route_weights_nvs.dtype != torch.float32
                or not route_weights_nvs.is_contiguous()
            ):
                raise ValueError(
                    "route_weights_nvs must be a contiguous 1D float32 tensor whose row count equals the recv row count of the corresponding dispatch"
                )
            if route_weights_nvs.numel() != hidden_nvsh.shape[0]:
                raise ValueError(
                    f"route_weights_nvs.numel()={route_weights_nvs.numel()} "
                    f"!= hidden_nvsh.shape[0]={hidden_nvsh.shape[0]}"
                )
        out, out_w = self._eb.combine(
            hidden_nvsh, handle, topk_weights=route_weights_nvs
        )
        return out, out_w, None

    def reduce_grad(
        self,
        *,
        plan: MoonepPlan,
        local_gate_grad: torch.Tensor | None = None,
        local_up_grad: torch.Tensor | None = None,
        local_down_grad: torch.Tensor | None = None,
        local_gate_up_grad: torch.Tensor | None = None,
        async_finish: bool = False,
    ):
        """将副本梯度归并回本家。

        3 组形态返回 ``(gate, up, down)``；W13 交织形态返回 ``(gate_up, down)``；
        ``async_finish=True`` 时附带下发流事件。
        """
        ctx = self._require_alive()
        if not isinstance(plan, MoonepPlan):
            raise TypeError(
                f"reduce_grad requires a MoonepPlan, got {type(plan).__name__}"
            )
        if local_gate_up_grad is None:
            if any(
                x is None for x in (local_gate_grad, local_up_grad, local_down_grad)
            ):
                raise ValueError(
                    "reduce_grad: the 3-group form requires gate/up/down together; "
                    "the W13 form takes local_gate_up_grad + local_down_grad"
                )
            grads = (local_gate_grad, local_up_grad, local_down_grad)
        else:
            if local_gate_grad is not None or local_up_grad is not None:
                raise ValueError(
                    "reduce_grad: the W13 form does not accept separate gate/up arguments"
                )
            if local_down_grad is None:
                raise ValueError(
                    "reduce_grad: the W13 form requires local_down_grad together"
                )
            grads = (local_gate_up_grad, local_down_grad)

        result = reduce_grad.reduce_grad(
            ctx,
            plan.experts_to_copy,
            grads,
            self._epn,
            async_finish=async_finish,
        )
        if async_finish:
            home_views, event = result
        else:
            home_views = result
        out = (
            (home_views[0], home_views[1], home_views[2])
            if len(home_views) == 3
            else (home_views[0], home_views[1])
        )
        return (out, event) if async_finish else out

    def barrier(self) -> None:
        """workspace flag 自旋屏障：返回即意味着全组 stream 上此前所有工作已完成。

        多 stream 情形：stream A 尚有未落地的异步算子时，切到 stream B 调本方法
        会先经 ``sync_transport_stream`` 等 stream A 并入后再下发屏障——否则本
        rank 的到达 flag 会先于 stream A 的工作落地，peer 先看到 flag 会读到
        stream A 的陈旧数据。
        """
        ctx = self._require_alive()
        sync_transport_stream(ctx)
        sym_barrier(ctx)

    # ------------------------------------------------------------------
    # 只读属性
    # ------------------------------------------------------------------

    @property
    def rank(self) -> int:
        """本 rank 在通信组内的 id。"""
        return self._rank

    @property
    def rank_size(self) -> int:
        """通信组内 rank 数。"""
        return self._rank_size

    @property
    def epn(self) -> int:
        """每 rank 本地专家数（E // R）。"""
        return self._epn

    @property
    def Hp(self) -> int:
        """专家 FFN 中间维（W = H × Hp）。"""
        return self._Hp

    @property
    def weight_dtype(self) -> torch.dtype:
        """固定权重 dtype 值。"""
        return self._weight_dtype

    @property
    def layout_groups(self) -> int | None:
        """运行时组数（首次 prefetch/reduce 后固定）。"""
        ctx = self._require_alive()
        return ctx.layout_groups

    @property
    def grad_dtype(self) -> torch.dtype:
        """固定梯度 dtype 值。"""
        return self._grad_dtype

    @property
    def comm_alg(self) -> str | None:
        """通信端口策略定型值（auto/clos_only；None=未指定——仅共享
        单平面，不建 mesh 第二平面）。"""
        return self._comm_alg

    @property
    def H(self) -> int:
        """hidden size。"""
        return self._H

    @property
    def num_sms(self) -> int | None:
        """预留参数：计划暴露为 MoonEP kernel 使用的 AIV 核数；当前恒为 None。"""
        return self._num_sms

    @property
    def token_padding(self) -> int:
        """token padding 参数（当前仅保留、不生效）。"""
        return self._token_padding

    @property
    def heap_required_bytes(self) -> int:
        """构造期布局需求（按通信模型，与 ``_workspace_need`` 两个分支同公式）。

        URMA：``HEAP_BASE + reduce_urma_region_end(...) +
        LAYOUT_TAIL_BYTES``。
        """
        return self._heap_need

    @property
    def heap_bytes(self) -> int:
        """实际 workspace 字节数（按构造期 sizing 分配）。"""
        return self._heap_bytes

    @property
    def destroyed(self) -> bool:
        """是否已被显式销毁。"""
        return self._destroyed

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def destroy(self, *, release_group: bool = False, release_eb: bool = False) -> None:
        """显式释放逻辑资源（幂等）。

        ``release_group=False`` 不销毁通信组（池中保活；WORLD 永不销毁）；``release_eb=False``
        不销毁 EB（其 Destroy 有分钟级屏障，默认跳过）；仅 ``True`` 显式回收。
        """
        if self._destroyed:
            return
        self._destroyed = True
        if self._ctx is not None:
            self._ctx.close()
        self._ctx = None
        if release_eb and self._eb is not None:
            self._eb.destroy()

    def __del__(self):
        if getattr(self, "_destroyed", True):
            return
        warnings.warn(
            "Buffer was reclaimed without destroy(): the subgroup/communication connection and EB are left for process exit or GC "
            "reclamation (no dist/comm API calls inside __del__; for the hard-exit cost of EB destruction see "
            "the release_eb description of destroy)",
            ResourceWarning,
            stacklevel=2,
        )
