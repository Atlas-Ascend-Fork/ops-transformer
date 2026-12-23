# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Buffer：MoonEP 的对外统一入口（dispatch / prefetch_weight / combine / reduce_grad）

构造时按形状分配 workspace、建立 URMA 连接，并固定权重/梯度 dtype 与窗口布局。
前向 dispatch 生成 plan，后续 prefetch_weight、combine、reduce_grad
及反向 dispatch 复用该 plan。规划、权重推送、梯度归并和跨 rank 搬运
分别由对应模块实现，dispatch/combine 委托 ElasticBuffer。

全 EP 组须以相同参数和顺序调用；plan 的 (S, K, E, R) 须与 Buffer 匹配。
``destroy()`` 后，返回视图和 plan 均不可再使用。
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
    acquire_moonep_context,
    check_heap_capacity,
    pick_weight_chunk,
    release_moonep_context,
    reduce_urma_region_end,
    sym_barrier,
    sync_transport_stream,
    urma_reduce_ring_plan,
    urma_ring_budget,
)
from moonep_plan import MoonepPlan
from _moonep_errors import _moonep_error

# MAX_H / MAX_K 与 moe_ep_dispatch / moe_ep_combine 同源，修改需两侧同步。
MAX_H = 8192
MAX_K = 32
# W 须为 512 的倍数，满足归并 chunk 下限及合并组整除约束。
_W_ALIGN = 512
_UE8M0_BLOCK = 32  # MXFP8 每 32 个权重元素对应 1 个 UE8M0 scale 字节
# 按 bf16 口径的元素上限试算分块，仅校验行宽可被 2 的幂整除。
_CHUNK_TRIAL_UB = 16384
_VALID_COMM_ALGS = ("auto", "clos_only")


def _normalize_comm_alg(comm_alg):
    """校验并返回 ``auto`` 或 ``clos_only``。"""
    value = str(comm_alg).strip()
    if value not in _VALID_COMM_ALGS:
        raise ValueError(
            _moonep_error(
                f"comm_alg supports only {_VALID_COMM_ALGS}, got {comm_alg!r}",
                "Pass comm_alg='auto' or comm_alg='clos_only'",
            ),
        )
    return value


def _workspace_need(epn, w, gdtype, wdtype, rank_size):
    """返回 URMA 各布局所需的最大 workspace 字节数。"""
    # 同时覆盖等宽三组和 W13 交织布局，按最坏情况预留。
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
    """将字符串或 torch.dtype 规范为支持的梯度 dtype。"""
    if isinstance(grad_dtype, str):
        if grad_dtype == "bf16":
            return torch.bfloat16
        if grad_dtype == "fp16":
            return torch.float16
        if grad_dtype == "fp32":
            return torch.float32
        raise TypeError(
            _moonep_error(
                f"grad_dtype supports only 'bf16'/'fp16'/'fp32' (or torch.bfloat16/torch.float16/torch.float32), got {grad_dtype!r}",
                "Pass grad_dtype='bf16' (default), 'fp16' or 'fp32' and convert the gradients to the same dtype",
            ),
        )
    if grad_dtype in (torch.bfloat16, torch.float16, torch.float32):
        return grad_dtype
    raise TypeError(
        _moonep_error(
            f"grad_dtype supports only 'bf16'/'fp16'/'fp32' (or torch.bfloat16/torch.float16/torch.float32), got {grad_dtype!r}",
            "Pass grad_dtype='bf16' (default), 'fp16' or 'fp32' and convert the gradients to the same dtype",
        ),
    )


def _normalize_weight_dtype(weight_dtype):
    """将字符串或 torch.dtype 规范为支持的权重 dtype。"""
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
            _moonep_error(
                f"weight_dtype supports only 'bf16'/'fp16'/'e4m3fn'/'e5m2' (or the corresponding torch dtype; uint8 is not supported — mxfp8 uses e4m3fn/e5m2), got {weight_dtype!r}",
                "Pass weight_dtype='bf16', 'fp16', 'e4m3fn' or 'e5m2' and supply weights of that dtype",
            ),
        )
    if weight_dtype in (
        torch.bfloat16,
        torch.float16,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ):
        return weight_dtype
    raise TypeError(
        _moonep_error(
            f"weight_dtype supports only 'bf16'/'fp16'/'e4m3fn'/'e5m2' (or the corresponding torch dtype; uint8 is not supported — mxfp8 uses e4m3fn/e5m2), got {weight_dtype!r}",
            "Pass weight_dtype='bf16', 'fp16', 'e4m3fn' or 'e5m2' and supply weights of that dtype",
        ),
    )


def _fp8_scale_width(hidden: int, dtype: torch.dtype) -> int:
    """返回 dispatch FP8 直通布局的 scale 行宽 H1。"""
    if dtype == torch.float32:
        return (int(hidden) + 127) // 128
    return ((int(hidden) + 31) // 32 + 1) // 2 * 2


def _scale_upper_bytes(w_elems):
    """返回单组 UE8M0 block scale 的 32B 对齐字节数上界。"""
    raw = (int(w_elems) + _UE8M0_BLOCK - 1) // _UE8M0_BLOCK
    return (raw + SCALE_ALIGN_BYTES - 1) // SCALE_ALIGN_BYTES * SCALE_ALIGN_BYTES


def _validate_group(group, num_ep_ranks):
    """校验通信组与 EP rank 数，返回通信组 world size。"""
    if not isinstance(group, torch.distributed.ProcessGroup):
        raise TypeError(
            _moonep_error(
                f"group should be a torch.distributed.ProcessGroup, but got {type(group).__name__}",
                "Create the EP process group with torch.distributed.new_group(...) and pass it to Buffer",
            ),
        )
    rank_size = dist.get_world_size(group)
    if rank_size > MAX_R:
        raise ValueError(
            _moonep_error(
                f"EP group size {rank_size} exceeds MAX_R={MAX_R}",
                "Create the EP group with at most MAX_R ranks",
            ),
        )
    if (
        not isinstance(num_ep_ranks, int)
        or isinstance(num_ep_ranks, bool)
        or not 2 <= num_ep_ranks <= MAX_R
    ):
        raise ValueError(
            _moonep_error(
                f"num_ep_ranks should be an integer in 2–{MAX_R}, but got {num_ep_ranks!r}",
                "Pass num_ep_ranks as an integer in [2, MAX_R]",
            ),
        )
    if num_ep_ranks != rank_size:
        raise ValueError(
            _moonep_error(
                f"num_ep_ranks should be {rank_size}, but got {num_ep_ranks}",
                "Pass num_ep_ranks equal to the group world size, or pass the matching ProcessGroup",
            ),
        )
    return rank_size


def _validate_shape(S, H, Hp, K, E, rank_size):
    """校验 MoonEP 形状参数，返回权重行宽 W。"""
    if S < 1:
        raise ValueError(
            _moonep_error(
                f"S should be >= 1, but got {S}",
                "Pass S >= 1: the number of tokens processed per rank",
            ),
        )
    if not 1 <= K <= MAX_K:
        raise ValueError(
            _moonep_error(
                f"K should be in [1, {MAX_K}] (the moe_ep operator topK limit), but got {K}",
                "Pass K in [1, MAX_K]; K must not exceed the moe_ep topK limit",
            ),
        )
    if not 1 <= E <= MAX_E:
        raise ValueError(
            _moonep_error(
                f"E should be in [1, {MAX_E}] (MoonEP uses a 2E virtual expert space), but got {E}",
                "Pass E in [1, MAX_E] (MoonEP uses a 2E virtual expert space)",
            ),
        )
    if E % rank_size != 0:
        raise ValueError(
            _moonep_error(
                f"E should be divisible by the number of ranks ({rank_size}), "
                f"but got E={E}",
                "Choose E as a multiple of the group world size so that E // R experts are assigned per rank",
            ),
        )
    if K > E:
        raise ValueError(
            _moonep_error(
                f"K={K} cannot be greater than E={E} (the moe_ep operator requires top_k <= num_experts)",
                "Choose K <= E (the moe_ep operator requires top_k <= num_experts)",
            ),
        )
    if not 1 <= H <= MAX_H:
        raise ValueError(
            _moonep_error(
                f"H should be in [1, {MAX_H}] (the moe_ep operator H_MAX), but got {H}",
                "Pass H in [1, MAX_H] (the moe_ep H_MAX limit)",
            ),
        )
    if Hp < 1:
        raise ValueError(
            _moonep_error(
                f"Hp should be >= 1, but got {Hp}",
                "Pass Hp >= 1: the expert FFN intermediate size",
            ),
        )
    w = int(H) * int(Hp)
    if w % _W_ALIGN != 0:
        raise ValueError(
            _moonep_error(
                f"W={w} must be a multiple of {_W_ALIGN} (row-width alignment constraint)",
                "Choose H and Hp so that H x Hp is a multiple of 512",
            ),
        )
    return w


class Buffer:
    """MoonEP 通信与算子调度接口。

    构造及通信接口均为集体调用，全 EP 组须使用相同参数和调用顺序。

    参数：
        S: 本 rank 的 token 数，即 dispatch 输入的 hidden 行数。
        H: hidden size，取值 [1, 8192]。
        Hp: 专家 FFN 中间维；W = H * Hp 须为 512 的倍数。
        K: 每 token 的 top-k，取值 [1, 32]，且 K <= E。
        E: EP 组专家总数，取值 [1, 1024]，须能被 num_ep_ranks 整除。
        num_ep_ranks: EP rank 数，取值 [2, 128]，须等于 group 的 world size。
        group: MoonEP 与 ElasticBuffer 使用的 ProcessGroup。
        num_sms: 预留参数，仅支持 None（使用全部 AIV 核）。
        token_padding: 预留参数，当前不生效。
        weight_dtype: 权重 dtype：bf16、fp16、e4m3fn 或 e5m2。
        grad_dtype: 梯度 dtype：bf16、fp16 或 fp32。
        comm_alg: auto 使用共享主平面，可按需建立或回退 per-pair mesh；
            clos_only 仅使用 Clos 端口，失败时不回退。

    约束：
        - plan 必须来自同一 Buffer；前向 plan 可供反向 dispatch 复用。
        - 权重/梯度形状为 [epn, ...] 或 [2*epn, ...]（epn = E // R），
          dtype 必须与构造时一致。
        - W13 交织布局使用 local_gate_up_weight 和 local_down_weight。
        - destroy() 后，返回视图和 plan 均不可再使用。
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
        workspace_bytes: int | None = None,
    ) -> None:
        """校验构造参数并初始化通信上下文、工作区和调度状态。

        自动从进程级上下文池复用同 group/comm_alg 且 workspace 足够大的空闲
        通信上下文（URMA 连接 + workspace，行为对齐 ElasticBuffer 的资源池）；
        没有可用条目时新建。前一个 Buffer 需已 destroy() 才会归还池中。

        workspace_bytes 可显式指定申请的 workspace 容量（须 >= 当前 shape 的
        workspace_requirement）；批量场景可传入全用例最大值，使不同 shape 共用
        同一大容量上下文，避免容量增长导致的重建。
        """
        for var, name in zip(
            (S, H, Hp, K, E, num_ep_ranks), ("S", "H", "Hp", "K", "E", "num_ep_ranks")
        ):
            if not isinstance(var, int) or isinstance(var, bool):
                raise TypeError(f"{name} should be an integer, but got a {type(var)}.")

        rank_size = _validate_group(group, num_ep_ranks)
        if num_sms is not None:
            raise NotImplementedError(
                _moonep_error(
                    f"num_sms is a reserved parameter; currently only None is supported, got {num_sms!r}",
                    "Omit num_sms (or pass num_sms=None) to use all AIV cores",
                ),
            )
        if (
            not isinstance(token_padding, int)
            or isinstance(token_padding, bool)
            or token_padding <= 0
        ):
            raise ValueError(
                _moonep_error(
                    f"token_padding should be a positive integer, but got {token_padding!r}",
                    "Leave token_padding at its default (128); it is reserved and currently has no effect",
                ),
            )
        w = _validate_shape(S, H, Hp, K, E, rank_size)
        gdtype = _normalize_grad_dtype(grad_dtype)
        wdtype = _normalize_weight_dtype(weight_dtype)
        pick_weight_chunk(w, _CHUNK_TRIAL_UB)
        epn = E // rank_size
        comm_alg = _normalize_comm_alg(comm_alg)
        # URMA 单笔写有长度上限；超宽行拆为行内 WQE 切片，
        # 切片数受编译期展开上限约束。
        # W13 的 2W 行由 prefetch 按实际布局校验，构造期不提前拒绝。
        row_bytes = w * wdtype.itemsize
        slices = (row_bytes + URMA_MAX_WRITE_BYTES - 1) // URMA_MAX_WRITE_BYTES
        if slices > URMA_MAX_ROW_SLICES:
            raise ValueError(
                _moonep_error(
                    f"URMA weight row width {row_bytes} B needs {slices} in-row slice(s), exceeding the compile-time expansion cap of {URMA_MAX_ROW_SLICES} slices (single-write upper bound {URMA_MAX_WRITE_BYTES} B) — please reduce H/Hp",
                    "Reduce H/Hp so that one weight row fits the URMA single-write slice limit",
                ),
            )
        # 按等宽三组和 W13 交织的最坏布局复核归约环预算。
        # W13 窄奇数行无法分块时留待首次 reduce 按实际形状报错。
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
        if workspace_bytes is not None:
            if not isinstance(workspace_bytes, int) or isinstance(
                workspace_bytes, bool
            ):
                raise TypeError(
                    _moonep_error(
                        f"workspace_bytes should be an integer, but got a {type(workspace_bytes)} with value {workspace_bytes}.",
                        "Pass workspace_bytes >= the value returned by Buffer.workspace_requirement(...), or omit it",
                    ),
                )
            if workspace_bytes < heap_need:
                raise ValueError(
                    _moonep_error(
                        f"workspace_bytes={workspace_bytes} is smaller than the {heap_need} B required by this shape",
                        "Pass workspace_bytes >= Buffer.workspace_requirement(...) for the current shape",
                    ),
                )
            request_bytes = workspace_bytes
        else:
            request_bytes = heap_need

        self._group = group
        self._ctx = acquire_moonep_context(
            group=self._group,
            workspace_bytes=request_bytes,
            comm_alg=comm_alg,
        )
        self._ctx.weight_dtype = wdtype
        self._ctx.grad_dtype = gdtype
        check_heap_capacity(self._ctx, heap_need, "Buffer construction")
        # 构造期写入 SQE 不变字 pack table，
        # push/pull kernel 整表装载，避免逐 peer 重复解析。
        # 复用共享上下文时 pack table 只依赖 rank_size/连接，可跳过重复写入。
        if not getattr(self._ctx, "pack_tables_valid", False):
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
                    release_moonep_context(self._ctx, release_comm=True)
                    self._ctx = None
                    raise
                self._ctx.pack_tables_valid = True
        if not self._ctx.pack_tables_valid:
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
        self._eb = None
        self._eb_lock = threading.Lock()  # 仅保护非重入的 EB 懒构造，不改变集合通信流序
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

    @staticmethod
    def workspace_requirement(
        S: int,
        H: int,
        Hp: int,
        K: int,
        E: int,
        num_ep_ranks: int,
        *,
        weight_dtype: str | torch.dtype = "bf16",
        grad_dtype: str | torch.dtype = "bf16",
    ) -> int:
        """返回构造该 shape 的 Buffer 所需的最小 workspace 字节数。

        批量场景可对全部用例取最大值，作为 workspace_bytes 传入每个 Buffer，
        使同一通信域内不同 shape 共用大 workspace 上下文，避免容量增长重建。
        """
        rank_size = int(num_ep_ranks)
        w = _validate_shape(S, H, Hp, K, E, rank_size)
        gdtype = _normalize_grad_dtype(grad_dtype)
        wdtype = _normalize_weight_dtype(weight_dtype)
        epn = int(E) // rank_size
        return _workspace_need(epn, w, gdtype, wdtype, rank_size)

    def _require_alive(self):
        """确认 Buffer 未销毁并返回内部通信上下文。"""
        if self._destroyed or self._ctx is None:
            raise RuntimeError(
                _moonep_error(
                    "Buffer has been destroyed: use of view/plan tensors must precede destroy",
                    "Finish all operations and stop using returned views before calling Buffer.destroy()",
                ),
            )
        return self._ctx

    def _ensure_eb(self):
        """线程安全地按需创建 ElasticBuffer 实例。"""
        if self._eb is not None:
            return
        with self._eb_lock:
            if self._eb is not None:
                return
            try:
                from cann_ops_transformer.ops import ElasticBuffer
            except ImportError as exc:
                raise ImportError(
                    _moonep_error(
                        "dispatch/combine requires cann_ops_transformer (ElasticBuffer). Install: pip install <cann_ops_transformer whl>",
                        "Install the matching cann_ops_transformer wheel for the same CANN version",
                    ),
                ) from exc
            eb_kwargs = {}
            if self._comm_alg is not None:
                eb_kwargs["comm_alg"] = self._comm_alg
            self._eb = ElasticBuffer(
                self._group,
                num_max_tokens_per_rank=self._nmtr,
                hidden=self._H,
                num_topk=self._K,
                **eb_kwargs,
            )

    def _plan(
        self, tokens_per_expert: torch.Tensor, topk_experts_sk: torch.Tensor
    ) -> MoonepPlan:
        """校验前向 dispatch 输入并生成内部 plan。"""
        ctx = self._require_alive()
        if tokens_per_expert.shape[0] != self._E:
            raise ValueError(
                _moonep_error(
                    f"the first dimension of tokens_per_expert should be E={self._E}, but got {tokens_per_expert.shape[0]}",
                    "Pass tokens_per_expert of length E (the bincount of routed experts for this rank)",
                ),
            )
        if tuple(topk_experts_sk.shape) != (self._S, self._K):
            raise ValueError(
                _moonep_error(
                    f"the shape of topk_experts_sk should be (S, K)=({self._S}, {self._K}), but got {tuple(topk_experts_sk.shape)}",
                    "Pass topk_experts_sk of shape (S, K) matching the Buffer construction",
                ),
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
        """前向生成 plan，或复用 plan 执行反向 token dispatch。"""
        self._require_alive()
        if isinstance(hidden_sh, tuple):
            if len(hidden_sh) != 2 or not all(
                isinstance(item, torch.Tensor) for item in hidden_sh
            ):
                raise TypeError(
                    _moonep_error(
                        "hidden_sh must be a Tensor or a (float8_e4m3fn/float8_e5m2, scales) tuple",
                        "Pass hidden_sh as either a bf16/fp16 tensor, or a (float8_e4m3fn/float8_e5m2, scales) tuple of tensors",
                    ),
                )
            hidden_tensor, hidden_scales = hidden_sh
            if hidden_tensor.dtype not in (
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            ):
                raise TypeError(
                    _moonep_error(
                        f"the first element of hidden_sh should be float8_e4m3fn/float8_e5m2, but got {hidden_tensor.dtype}",
                        "Cast the hidden states to float8_e4m3fn/e5m2, or pass a plain bf16/fp16 tensor",
                    ),
                )
            if hidden_scales.dtype not in (
                torch.float32,
                torch.float8_e8m0fnu,
                torch.uint8,
            ):
                raise TypeError(
                    _moonep_error(
                        f"the scales element of hidden_sh should be float32/float8_e8m0fnu/uint8, but got {hidden_scales.dtype}",
                        "Pass the FP8 block scales as float32, float8_e8m0fnu or uint8",
                    ),
                )
            if not hidden_tensor.is_contiguous():
                raise ValueError(
                    _moonep_error(
                        "the first element of hidden_sh must be a contiguous tensor",
                        "Call .contiguous() on the first element of hidden_sh before dispatch()",
                    ),
                )
            if not hidden_scales.is_contiguous():
                raise ValueError(
                    _moonep_error(
                        "the scales element of hidden_sh must be a contiguous tensor",
                        "Call .contiguous() on the scales element of hidden_sh before dispatch()",
                    ),
                )
            if tuple(hidden_tensor.shape) != (self._S, self._H):
                raise ValueError(
                    _moonep_error(
                        f"the first element of hidden_sh should have shape (S, H)=({self._S}, {self._H}), but got {tuple(hidden_tensor.shape)}",
                        "Reshape the first element of hidden_sh to (S, H), or construct Buffer with the matching S and H",
                    ),
                )
            expected_h1 = _fp8_scale_width(self._H, hidden_scales.dtype)
            if tuple(hidden_scales.shape) != (self._S, expected_h1):
                raise ValueError(
                    _moonep_error(
                        f"the scales element of hidden_sh should have shape (S, H1)=({self._S}, {expected_h1}), but got {tuple(hidden_scales.shape)}",
                        "Pass one block scale per 32 hidden elements (padded for the scale dtype), shaped (S, H1)",
                    ),
                )
        else:
            if hidden_sh.dtype not in (torch.bfloat16, torch.float16):
                raise TypeError(
                    _moonep_error(
                        f"hidden_sh dtype should be bfloat16/float16, or a (float8_e4m3fn/float8_e5m2, scales) tuple, but got {hidden_sh.dtype}",
                        "Cast hidden_sh to bfloat16/float16, or pass a (float8_e4m3fn/float8_e5m2, scales) tuple",
                    ),
                )
            if not hidden_sh.is_contiguous():
                raise ValueError(
                    _moonep_error(
                        "hidden_sh must be a contiguous tensor",
                        "Call .contiguous() on hidden_sh before dispatch()",
                    ),
                )
            if tuple(hidden_sh.shape) != (self._S, self._H):
                raise ValueError(
                    _moonep_error(
                        f"the shape of hidden_sh should be (S, H)=({self._S}, {self._H}), but got {tuple(hidden_sh.shape)}",
                        "Reshape hidden_sh to (S, H), or construct Buffer with the matching S and H",
                    ),
                )
        if plan is not None:
            if topk_experts_sk is not None or tokens_per_expert is not None:
                raise ValueError(
                    _moonep_error(
                        "when passing plan (plan reuse), topk/tpe must not be passed",
                        "When reusing a plan pass only plan= (and optionally route_weights_sk); omit topk_experts_sk and tokens_per_expert",
                    ),
                )
            if not isinstance(plan, MoonepPlan):
                raise TypeError(
                    _moonep_error(
                        f"plan should be a MoonepPlan, but got {type(plan).__name__}",
                        "Pass the MoonepPlan object returned by dispatch()",
                    ),
                )
            return self._dispatch_and_return(
                hidden_sh,
                plan,
                do_cpu_sync,
                route_weights_sk,
                forward=route_weights_sk is not None,
            )
        if topk_experts_sk is None or tokens_per_expert is None:
            missing = [
                name
                for name, value in (
                    ("topk_experts_sk", topk_experts_sk),
                    ("tokens_per_expert", tokens_per_expert),
                )
                if value is None
            ]
            raise ValueError(
                _moonep_error(
                    f"forward dispatch requires topk_experts_sk and tokens_per_expert; missing: {', '.join(missing)}",
                    "Pass topk_experts_sk and tokens_per_expert for the forward dispatch",
                ),
            )
        if tokens_per_expert.shape[0] != self._E:
            raise ValueError(
                _moonep_error(
                    f"the first dimension of tokens_per_expert should be E={self._E}, but got {tokens_per_expert.shape[0]}",
                    "Pass tokens_per_expert of length E (the bincount of routed experts for this rank)",
                ),
            )
        if tuple(topk_experts_sk.shape) != (self._S, self._K):
            raise ValueError(
                _moonep_error(
                    f"the shape of topk_experts_sk should be (S, K)=({self._S}, {self._K}), but got {tuple(topk_experts_sk.shape)}",
                    "Pass topk_experts_sk of shape (S, K) matching the Buffer construction",
                ),
            )
        if route_weights_sk is not None and tuple(route_weights_sk.shape) != (
            self._S,
            self._K,
        ):
            raise ValueError(
                _moonep_error(
                    f"the shape of route_weights_sk should be (S, K)=({self._S}, {self._K}), but got {tuple(route_weights_sk.shape)}",
                    "Pass route_weights_sk of shape (S, K)",
                ),
            )
        plan = moonep_plan.moonep_plan(self._ctx, tokens_per_expert, topk_experts_sk)
        return self._dispatch_and_return(
            hidden_sh, plan, do_cpu_sync, route_weights_sk, forward=True
        )

    def _dispatch_and_return(self, x, plan, do_cpu_sync, topk_weights, forward):
        """校验 plan 与路由权重，执行 dispatch 并保存对应方向的 handle。"""
        if topk_weights is not None:
            if not isinstance(topk_weights, torch.Tensor):
                raise TypeError(
                    f"topk_weights should be a torch.Tensor, but got {type(topk_weights)}"
                )
            if topk_weights.dtype != torch.float32:
                raise TypeError(
                    f"topk_weights should be a torch.float32 tensor, but got {topk_weights.dtype}"
                )
        expected_epn = self._E // self._rank_size
        etc_shape = tuple(plan.experts_to_copy.shape)
        if etc_shape != (self._rank_size, expected_epn):
            raise ValueError(
                _moonep_error(
                    f"the routing table of the plan you passed should be ({self._rank_size}, {expected_epn}), but got {etc_shape}",
                    "Pass the plan returned by dispatch() on this Buffer; do "
                    "not reuse a plan from a Buffer with a different E or EP "
                    "group size",
                ),
            )
        if plan.cu_seqlens.numel() != 2 * expected_epn:
            raise ValueError(
                _moonep_error(
                    f"the plan you passed should have {2 * expected_epn} row offsets, but got {plan.cu_seqlens.numel()}",
                    "Pass the plan returned by dispatch() on this Buffer; do "
                    "not reuse a plan from a Buffer with a different E or EP "
                    "group size",
                ),
            )
        if tuple(plan.vtopk.shape) != (self._S, self._K):
            raise ValueError(
                _moonep_error(
                    f"the virtual expert ids of the plan you passed should have shape (S, K)=({self._S}, {self._K}), but got {tuple(plan.vtopk.shape)}",
                    "Pass the plan returned by dispatch() on this Buffer; do "
                    "not reuse a plan from a Buffer with a different S or K",
                ),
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
        """使用调用方管理的 ElasticBuffer handle 重放 dispatch。"""
        self._require_alive()
        self._ensure_eb()
        if hidden_sh.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(
                _moonep_error(
                    f"hidden_sh dtype should be bfloat16/float16, but got {hidden_sh.dtype}",
                    "Cast hidden_sh to bfloat16/float16 before re-dispatching",
                ),
            )
        if not hidden_sh.is_contiguous():
            raise ValueError(
                _moonep_error(
                    "hidden_sh must be a contiguous tensor",
                    "Call .contiguous() on hidden_sh before dispatching",
                ),
            )
        if tuple(hidden_sh.shape) != (self._S, self._H):
            raise ValueError(
                _moonep_error(
                    f"the shape of hidden_sh should be (S, H)=({self._S}, {self._H}), but got {tuple(hidden_sh.shape)}",
                    "Reshape hidden_sh to (S, H), or construct Buffer with the matching S and H",
                ),
            )
        if not isinstance(plan, MoonepPlan):
            raise TypeError(
                _moonep_error(
                    f"plan should be a MoonepPlan, but got {type(plan).__name__}",
                    "Pass the MoonepPlan object returned by dispatch()",
                ),
            )
        if route_weights_sk is not None and tuple(route_weights_sk.shape) != (
            self._S,
            self._K,
        ):
            raise ValueError(
                _moonep_error(
                    f"the shape of route_weights_sk should be (S, K)=({self._S}, {self._K}), but got {tuple(route_weights_sk.shape)}",
                    "Pass route_weights_sk of shape (S, K)",
                ),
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
        """将本地权重推送至各 rank 的 prefetch 槽位；异步模式同时返回完成事件。"""
        if not isinstance(async_finish, bool):
            raise TypeError(
                f"async_finish should be a bool, but got a {type(async_finish)} with value {async_finish}."
            )

        ctx = self._require_alive()
        if not isinstance(plan, MoonepPlan):
            raise TypeError(
                _moonep_error(
                    f"plan should be a MoonepPlan, but got {type(plan).__name__}",
                    "Pass the MoonepPlan object returned by dispatch()",
                ),
            )
        if local_gate_up_weight is None:
            weight_args = (
                ("local_gate_weight", local_gate_weight),
                ("local_up_weight", local_up_weight),
                ("local_down_weight", local_down_weight),
            )
            missing = [name for name, value in weight_args if value is None]
            if missing:
                raise ValueError(
                    _moonep_error(
                        f"prefetch_weight() requires local_gate_weight, "
                        f"local_up_weight and local_down_weight when "
                        f"local_gate_up_weight is not given; missing: "
                        f"{', '.join(missing)}",
                        "Pass all three separate weights, or pass "
                        "local_gate_up_weight together with local_down_weight",
                    ),
                )
            if local_gate_up_scales is not None:
                raise ValueError(
                    _moonep_error(
                        "local_gate_up_scales cannot be combined with the "
                        "separate local_gate_weight/local_up_weight/"
                        "local_down_weight arguments",
                        "Pass local_gate_scales, local_up_scales and "
                        "local_down_scales with the separate weights, or use "
                        "local_gate_up_scales only with local_gate_up_weight",
                    ),
                )
            weights = (local_gate_weight, local_up_weight, local_down_weight)
            scale_args = (local_gate_scales, local_up_scales, local_down_scales)
        else:
            if local_gate_weight is not None or local_up_weight is not None:
                raise ValueError(
                    _moonep_error(
                        "prefetch_weight() does not accept local_gate_weight or "
                        "local_up_weight together with local_gate_up_weight",
                        "Pass either local_gate_up_weight with local_down_weight, "
                        "or the three separate weights",
                    ),
                )
            if local_gate_scales is not None or local_up_scales is not None:
                raise ValueError(
                    _moonep_error(
                        "prefetch_weight() does not accept local_gate_scales or "
                        "local_up_scales together with local_gate_up_weight",
                        "Pass local_gate_up_scales with local_down_scales, or "
                        "the three separate scale arguments",
                    ),
                )
            if local_down_weight is None:
                raise ValueError(
                    _moonep_error(
                        "prefetch_weight() requires local_down_weight when "
                        "local_gate_up_weight is given",
                        "Pass local_down_weight together with local_gate_up_weight",
                    ),
                )
            weights = (local_gate_up_weight, local_down_weight)
            scale_args = (local_gate_up_scales, local_down_scales)
        provided = [s is not None for s in scale_args]
        if any(provided) and not all(provided):
            raise ValueError(
                _moonep_error(
                    "local_*_scales must be provided for every weight argument "
                    "or omitted for all of them",
                    "Pass one scale tensor per weight argument in the same "
                    "order, or omit all scales",
                ),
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
        """聚合专家输出；plan 必须匹配同方向最近一次 dispatch。"""
        self._require_alive()
        self._ensure_eb()
        if not isinstance(plan, MoonepPlan):
            raise TypeError(
                _moonep_error(
                    f"plan should be a MoonepPlan, but got {type(plan).__name__}",
                    "Pass the MoonepPlan used for the matching dispatch()",
                ),
            )
        if not isinstance(hidden_nvsh, torch.Tensor):
            raise TypeError(
                _moonep_error(
                    f"hidden_nvsh should be a torch.Tensor, but got {type(hidden_nvsh).__name__}",
                    "Pass the expert-output tensor returned by the corresponding dispatch()",
                ),
            )
        if route_weights_nvs is not None and not isinstance(
            route_weights_nvs, torch.Tensor
        ):
            raise TypeError(
                _moonep_error(
                    f"route_weights_nvs should be a torch.Tensor or None, but got {type(route_weights_nvs).__name__}",
                    "Pass the float32 routing weights returned by the forward dispatch(), or None",
                ),
            )
        if hidden_nvsh.dim() != 2 or hidden_nvsh.shape[1] != self._H:
            raise ValueError(
                _moonep_error(
                    f"hidden_nvsh.shape should be [cap, H={self._H}], but got {tuple(hidden_nvsh.shape)}",
                    "Pass a 2-D tensor of shape [num_recv_rows, H]",
                ),
            )
        if hidden_nvsh.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(
                _moonep_error(
                    f"hidden_nvsh dtype should be bfloat16/float16, but got {hidden_nvsh.dtype}",
                    "Cast hidden_nvsh to bfloat16/float16 before combine()",
                ),
            )
        if not hidden_nvsh.is_contiguous():
            raise ValueError(
                _moonep_error(
                    "hidden_nvsh must be a contiguous tensor",
                    "Call .contiguous() on hidden_nvsh before combine()",
                ),
            )
        if route_weights_nvs is not None:
            if (
                route_weights_nvs.dim() != 1
                or route_weights_nvs.dtype != torch.float32
                or not route_weights_nvs.is_contiguous()
            ):
                raise ValueError(
                    _moonep_error(
                        "route_weights_nvs must be a contiguous 1D float32 tensor",
                        "Pass a contiguous 1-D float32 routing-weight vector",
                    ),
                )
            if route_weights_nvs.numel() != hidden_nvsh.shape[0]:
                raise ValueError(
                    _moonep_error(
                        f"route_weights_nvs.numel() should be {hidden_nvsh.shape[0]}, but got {route_weights_nvs.numel()}",
                        "Pass exactly one routing weight per expert-output row",
                    ),
                )
        have_fwd = self._handle_fwd is not None
        have_bwd = self._handle_bwd is not None
        if route_weights_nvs is not None:
            fwd = True
        elif have_fwd and have_bwd:
            raise RuntimeError(
                _moonep_error(
                    "combine direction ambiguity: both forward and reverse have unconsumed dispatch handles; combine one direction first (or pass route_weights_nvs to indicate forward)",
                    "Combine the pending dispatch of one direction first, or pass route_weights_nvs to select forward",
                ),
            )
        elif have_fwd:
            fwd = True
        elif have_bwd:
            fwd = False
        else:
            raise RuntimeError(
                _moonep_error(
                    "combine requires one dispatch call first (forward or reverse)",
                    "Call dispatch() (forward or backward) before combine()",
                ),
            )
        handle = self._handle_fwd if fwd else self._handle_bwd
        bound_plan = self._handle_fwd_plan if fwd else self._handle_bwd_plan
        if handle is None:
            raise RuntimeError(
                _moonep_error(
                    "combine cannot find a handle for the corresponding dispatch — call the same-direction dispatch first (single direction, single in-flight)",
                    "Call dispatch() in the same direction right before combine()",
                ),
            )
        if plan is not bound_plan:
            raise RuntimeError(
                _moonep_error(
                    "combine's plan does not match the most recent same-direction dispatch (another plan cannot be inserted between a same-direction dispatch and combine)",
                    "Pass the plan returned by the dispatch being combined; do not interleave different plans",
                ),
            )
        out, out_w = self._eb.combine(
            hidden_nvsh, handle, topk_weights=route_weights_nvs
        )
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
        """使用调用方提供的 dispatch handle 聚合专家输出。"""
        self._require_alive()
        self._ensure_eb()
        if not isinstance(plan, MoonepPlan):
            raise TypeError(
                _moonep_error(
                    f"plan should be a MoonepPlan, but got {type(plan).__name__}",
                    "Pass the MoonepPlan used for the matching dispatch()",
                ),
            )
        if not isinstance(hidden_nvsh, torch.Tensor):
            raise TypeError(
                _moonep_error(
                    f"hidden_nvsh should be a torch.Tensor, but got {type(hidden_nvsh).__name__}",
                    "Pass the expert-output tensor returned by the corresponding dispatch()",
                ),
            )
        if route_weights_nvs is not None and not isinstance(
            route_weights_nvs, torch.Tensor
        ):
            raise TypeError(
                _moonep_error(
                    f"route_weights_nvs should be a torch.Tensor or None, but got {type(route_weights_nvs).__name__}",
                    "Pass the float32 routing weights returned by the forward dispatch(), or None",
                ),
            )
        if hidden_nvsh.dim() != 2 or hidden_nvsh.shape[1] != self._H:
            raise ValueError(
                _moonep_error(
                    f"hidden_nvsh.shape should be [cap, H={self._H}], but got {tuple(hidden_nvsh.shape)}",
                    "Pass a 2-D tensor of shape [num_recv_rows, H]",
                ),
            )
        if hidden_nvsh.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(
                _moonep_error(
                    f"hidden_nvsh dtype should be bfloat16/float16, but got {hidden_nvsh.dtype}",
                    "Cast hidden_nvsh to bfloat16/float16 before combine()",
                ),
            )
        if not hidden_nvsh.is_contiguous():
            raise ValueError(
                _moonep_error(
                    "hidden_nvsh must be a contiguous tensor",
                    "Call .contiguous() on hidden_nvsh before combine()",
                ),
            )
        if route_weights_nvs is not None:
            if (
                route_weights_nvs.dim() != 1
                or route_weights_nvs.dtype != torch.float32
                or not route_weights_nvs.is_contiguous()
            ):
                raise ValueError(
                    _moonep_error(
                        "route_weights_nvs must be a contiguous 1D float32 tensor",
                        "Pass a contiguous 1-D float32 routing-weight vector",
                    ),
                )
            if route_weights_nvs.numel() != hidden_nvsh.shape[0]:
                raise ValueError(
                    _moonep_error(
                        f"route_weights_nvs.numel() should be {hidden_nvsh.shape[0]}, but got {route_weights_nvs.numel()}",
                        "Pass exactly one routing weight per expert-output row",
                    ),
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
        """将副本梯度归并到属主 rank；异步模式同时返回完成事件。"""
        if not isinstance(async_finish, bool):
            raise TypeError(
                f"async_finish should be a bool, but got a {type(async_finish)} with value {async_finish}."
            )

        ctx = self._require_alive()
        if not isinstance(plan, MoonepPlan):
            raise TypeError(
                _moonep_error(
                    f"plan should be a MoonepPlan, but got {type(plan).__name__}",
                    "Pass the MoonepPlan used for the matching forward dispatch()",
                ),
            )
        if local_gate_up_grad is None:
            grad_args = (
                ("local_gate_grad", local_gate_grad),
                ("local_up_grad", local_up_grad),
                ("local_down_grad", local_down_grad),
            )
            missing = [name for name, value in grad_args if value is None]
            if missing:
                raise ValueError(
                    _moonep_error(
                        f"reduce_grad() requires local_gate_grad, local_up_grad "
                        f"and local_down_grad when local_gate_up_grad is not "
                        f"given; missing: {', '.join(missing)}",
                        "Pass all three separate gradients, or pass "
                        "local_gate_up_grad together with local_down_grad",
                    ),
                )
            grads = (local_gate_grad, local_up_grad, local_down_grad)
        else:
            if local_gate_grad is not None or local_up_grad is not None:
                raise ValueError(
                    _moonep_error(
                        "reduce_grad() does not accept local_gate_grad or "
                        "local_up_grad together with local_gate_up_grad",
                        "Pass either local_gate_up_grad with local_down_grad, "
                        "or the three separate gradients",
                    ),
                )
            if local_down_grad is None:
                raise ValueError(
                    _moonep_error(
                        "reduce_grad() requires local_down_grad when "
                        "local_gate_up_grad is given",
                        "Pass local_down_grad together with local_gate_up_grad",
                    ),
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
        """同步跨流工作并执行全组屏障，返回前此前工作均已完成。"""
        ctx = self._require_alive()
        # 先汇入传输流，避免屏障越过未完成的异步工作或让对端读取陈旧数据。
        sync_transport_stream(ctx)
        sym_barrier(ctx)

    @property
    def rank(self) -> int:
        """通信组内的 rank ID。"""
        return self._rank

    @property
    def rank_size(self) -> int:
        """通信组的 rank 总数。"""
        return self._rank_size

    @property
    def epn(self) -> int:
        """本地专家数，即 E // R。"""
        return self._epn

    @property
    def Hp(self) -> int:
        """专家 FFN 中间维，满足 W = H * Hp。"""
        return self._Hp

    @property
    def weight_dtype(self) -> torch.dtype:
        """构造时固定的权重 dtype。"""
        return self._weight_dtype

    @property
    def layout_groups(self) -> int | None:
        """首次 prefetch/reduce 后固定的运行时布局组数。"""
        ctx = self._require_alive()
        return ctx.layout_groups

    @property
    def grad_dtype(self) -> torch.dtype:
        """构造时固定的梯度 dtype。"""
        return self._grad_dtype

    @property
    def comm_alg(self) -> str | None:
        """构造时固定的通信端口策略：auto 或 clos_only。"""
        return self._comm_alg

    @property
    def H(self) -> int:
        """隐藏维大小。"""
        return self._H

    @property
    def num_sms(self) -> int | None:
        """预留的 AIV 核数参数，当前恒为 None。"""
        return self._num_sms

    @property
    def token_padding(self) -> int:
        """预留的 token padding 参数，当前不生效。"""
        return self._token_padding

    @property
    def heap_required_bytes(self) -> int:
        """构造期按最大布局需求计算的 workspace 字节数。"""
        return self._heap_need

    @property
    def heap_bytes(self) -> int:
        """实际分配的 workspace 字节数。"""
        return self._heap_bytes

    @property
    def destroyed(self) -> bool:
        """是否已显式销毁。"""
        return self._destroyed

    def destroy(
        self,
        *,
        release_group: bool = False,
        release_eb: bool = False,
        release_comm: bool = False,
    ) -> None:
        """幂等释放通信资源；调用后返回视图和 plan 均不可再使用。

        release_comm=True 时关闭并移除可复用的共享通信上下文缓存；
        默认只归还进程级上下文池，保留连接/workspace 供后续同 group/comm_alg
        的 Buffer 复用（与 ElasticBuffer 回收策略一致）。
        """
        if self._destroyed:
            return
        self._destroyed = True
        if self._ctx is not None:
            release_moonep_context(self._ctx, release_comm=release_comm)
        self._ctx = None
        if release_eb and self._eb is not None:
            self._eb.destroy()

    def __del__(self):
        """在对象未调用 destroy() 即被回收时发出 ResourceWarning。"""
        if getattr(self, "_destroyed", True):
            return
        warnings.warn(
            "Buffer was reclaimed without destroy(): the subgroup/communication connection and EB are left for process exit or GC "
            "reclamation (no dist/comm API calls inside __del__; for the hard-exit cost of EB destruction see "
            "the release_eb description of destroy)",
            ResourceWarning,
            stacklevel=2,
        )
