# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MoonEP 通信上下文：workspace、URMA 连接与设备上下文字节。

MoonepContext 管理本 rank 的 uint8 workspace、
共享或 per-pair mesh URMA 连接及打包后的 StructRef[MoonepCommCtx]，
并提供组内自旋屏障、跨流同步、epoch 分配和布局容量校验。

各算子 workspace 由调用方按形状计算（Buffer 路径自动派生）；
所有 rank 使用相同布局公式独立分配。workspace 为本 rank 私有注册内存，
不受 HCCL_BUFFSIZE 限制。
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
import warnings

import cannbotdsl
import torch

try:
    import torch.distributed as dist
except Exception:
    dist = None

try:
    import torch_npu
except Exception:
    torch_npu = None

from cannbotdsl import TensorSpec, dtypes
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.ops.arch import get_block_idx, get_block_num

from moonep_layout import (  # noqa: F401
    BAR_FLAGS_OFF,
    DEM_ALL_OFF,
    HEAP_BASE,
    LAYOUT_TAIL_BYTES,
    MAX_E,
    MAX_R,
    NOTIFY_STRIDE,
    PLAN_REGION_END,
    READY_OFF,
    RING_HEAD_BYTES,
    ROWS_PER_EXPERT,
    SCALE_ALIGN_BYTES,
    URMA_FOLD_STAGING_SLOTS,
    URMA_MAX_BLOCKS,
    URMA_WQE_MERGE_K,
    WEIGHT_BYTES,
    WEIGHT_DTYPE,
    fold_chunk_limit,
    grad_slot_off,
    group_row_offsets,
    lcm_window_stride,
    pick_weight_chunk,
    prefetch_weight_off,
    reduce_stg_off,
    reduce_urma_region_end,
    urma_reduce_ring_plan,
    urma_ring_budget,
    window_stride_bytes,
)
from moonep_comm import (
    DOORBELL_EVERY,
    _JQ_HEAD_T,
    _JQ_JETTY,
    URMA_FLAG_FINAL,
    URMA_FLAG_INNER,
    _unregister_connection,
    _CTX_LOCAL_WS,
    _CTX_MESH_TABLE,
    _CTX_RANK_ID,
    _CTX_URMA_CONN,
    CTX_BYTES,
    check_urma_block_limit,
    connect_moonep_comm,
    ctx_field_u64,
    make_urma_pack_table,
    make_wqe_rb,
    marshal_ctx,
    urma_cover_nop,
    urma_ctx_open_addr,
    urma_drain,
    urma_drain_cover,
    urma_ensure_space,
    urma_fill_write,
    urma_flush,
    urma_mesh_open_addr,
    urma_pack_mesh_peers_addr,
    urma_pack_peers_addr,
    urma_submit,
)
from _moonep_errors import _moonep_error
from moonep_epoch import (
    _EPOCH_FLAG_BYTES,
    epoch_slot_advance_addr,
    init_epoch_state,
    next_barrier_epoch,
    spin_u32_ge_ws,
    tensor_address,
)

# 公开构造接受的通信端口策略；须与 moonep_buffer._VALID_COMM_ALGS 保持一致。
_VALID_COMM_ALGS = ("auto", "clos_only")
_RESIDENT_BLOCKS = None
_FALLBACK_BLOCKS = 16  # 平台信息不可用时使用保守并行度，避免屏障永久等待
_BARRIER_BLOCK_CAP = 64


def _device_ready() -> bool:
    """返回是否已选定 NPU 设备，不触发惰性初始化。"""
    if torch_npu is None:
        return False
    return torch_npu._C._npu_getDeviceWithoutSet() >= 0


def _vector_core_num(ready: bool) -> int:
    """返回 AIV 核数；设备未就绪时使用静态平台规格。"""
    if ready:
        return int(cannbotdsl.get_platform_info().vector_core_num)
    return int(cannbotdsl.get_platform_info(stream=False).vector_core_num)


def resident_blocks(cap: int = 64) -> int:
    """返回本机可同时常驻的 AIV block 数上限，含 grid 级同步屏障 kernel 的硬上限。"""
    global _RESIDENT_BLOCKS
    if _RESIDENT_BLOCKS is not None:
        return min(cap, _RESIDENT_BLOCKS)
    ready = _device_ready()
    cores = _vector_core_num(ready)
    if cores <= 0:
        warnings.warn(
            f"cannot obtain AIV core count, block count falls back to the "
            f"conservative value {_FALLBACK_BLOCKS} (using conservative parallelism)",
            RuntimeWarning,
            stacklevel=2,
        )
        _RESIDENT_BLOCKS = _FALLBACK_BLOCKS
    elif ready:
        _RESIDENT_BLOCKS = cores
    else:
        # 设备未初始化时不缓存静态规格；运行时再按流配额复核。
        return min(cap, cores)
    return min(cap, _RESIDENT_BLOCKS)


def finish_op(context, async_finish=False, stream=None):
    """记录传输事件；异步模式返回完成事件，否则检查待处理溢出。"""
    if not async_finish:
        record_transport_event(context, stream)
        check_pending_overflow(context)
        return None
    event = torch.npu.Event()
    event.record(stream if stream is not None else torch.npu.current_stream())
    record_transport_event(context, stream)
    return event


def _grad_arg_label(g, names):
    """返回用于形状校验报错的参数标签。"""
    if names is not None and g < len(names):
        return f"{names[g]} tensor"
    return f"tensor at local_grads[{g}]"


def normalize_group_list(
    context,
    tensors,
    op_name,
    *,
    min_groups=2,
    max_groups=3,
    names=None,
):
    """归一化 Tensor、list 或 tuple 输入，并校验组数、形状及布局一致性。

    ``names`` 提供各组参数名，用于在形状报错中定位参数。
    """
    if isinstance(tensors, torch.Tensor):
        tensors = [tensors]
    if not tensors:
        raise ValueError(
            _moonep_error(
                "local_grads is empty; reduce_grad() expects a list of 2 or 3 "
                "gradient tensors",
                "Pass (local_gate_grad, local_up_grad, local_down_grad) or "
                "(local_gate_up_grad, local_down_grad)",
            ),
        )
    if not (min_groups <= len(tensors) <= max_groups):
        raise ValueError(
            _moonep_error(
                f"local_grads should contain 2 or 3 tensors, but got {len(tensors)}",
                "Pass (local_gate_grad, local_up_grad, local_down_grad) or "
                "(local_gate_up_grad, local_down_grad)",
            ),
        )
    if context.layout_groups is None:
        context.layout_groups = len(tensors)
    elif context.layout_groups != len(tensors):
        raise RuntimeError(
            _moonep_error(
                f"the number of tensors in local_grads should be {context.layout_groups}, but got {len(tensors)}",
                "Pass the same set of gradient arguments on every call, or "
                "re-create the Buffer",
            ),
        )
    widths = []
    for g, t in enumerate(tensors):
        if t.dim() < 2 or t.shape[0] == 0:
            raise ValueError(
                _moonep_error(
                    f"the {_grad_arg_label(g, names)} must have at least 2 "
                    f"dimensions with a non-empty first dimension, got shape "
                    f"{tuple(t.shape)}",
                    "Pass each gradient tensor as [rows, ...] where rows = "
                    "2 * experts_per_rank",
                ),
            )
        w = int(t.numel() // t.shape[0])
        if w <= 0:
            raise ValueError(
                _moonep_error(
                    f"the {_grad_arg_label(g, names)} should have a positive row width, but got {w}",
                    "Make sure every tensor in local_grads is non-empty, e.g. "
                    "[2 * experts_per_rank, H, Hp]",
                ),
            )
        widths.append(w)
    widths = tuple(widths)
    if context.layout_widths is None:
        context.layout_widths = widths
    elif widths != context.layout_widths:
        raise RuntimeError(
            _moonep_error(
                f"the shapes of the tensors in local_grads should be {context.layout_widths}, but got {widths}",
                "Pass gradients with the same shapes on every call, or "
                "re-create the Buffer",
            ),
        )
    if context.last_plan_shape is None:
        raise RuntimeError(
            _moonep_error(
                f"{op_name} was called before dispatch() created a plan for "
                "this Buffer",
                "Call dispatch() first and pass the plan it returns",
            ),
        )
    return tensors, widths


def _parse_alloc_conf(conf_str):
    """将 PYTORCH_NPU_ALLOC_CONF 解析为字典。"""
    result = {}
    if not conf_str:
        return result
    for item in conf_str.split(","):
        item = item.strip()
        if not item or ":" not in item:
            continue
        k, v = item.split(":", 1)
        result[k.strip()] = v.strip()
    return result


@contextmanager
def _allocator_config_guard(**kwargs):
    """临时覆盖 NPU allocator 配置，并在退出时恢复。"""
    env_conf = _parse_alloc_conf(os.environ.get("PYTORCH_NPU_ALLOC_CONF", ""))
    old = {k: env_conf.get(k, "False") for k in kwargs}
    try:
        for k, v in kwargs.items():
            torch.npu.memory._set_allocator_settings(f"{k}:{v}")
        yield
    finally:
        for k, old_v in old.items():
            torch.npu.memory._set_allocator_settings(f"{k}:{old_v}")


class MoonepContext:
    def __init__(
        self,
        group_name: str,
        *,
        op_name: str = "moonep",
        rank=None,
        rank_size=None,
        workspace_bytes=None,
        comm_alg=None,
        group=None,
    ):
        """初始化 MoonEP 上下文、workspace、epoch 状态及 URMA 连接。"""
        self.group_name = group_name
        # group 必须在建连 barrier 前设置，用于确定 barrier 的通信域。
        self.group = group
        self.comm_alg = None if comm_alg is None else str(comm_alg)

        self.rank = dist.get_rank() if rank is None else rank
        self.rank_size = dist.get_world_size() if rank_size is None else rank_size
        if self.rank_size > MAX_R:
            # MAX_R 由布局定宽区域决定；引擎侧上限尚未在 >64 卡环境实机验证。
            raise ValueError(
                _moonep_error(
                    f"moonep supports EP group rank count <= MAX_R={MAX_R}, currently {self.rank_size}",
                    "Create the EP group with at most MAX_R ranks",
                ),
            )
        # 各 rank 按同一布局独立分配私有注册 workspace。
        if workspace_bytes is None:
            workspace_bytes = HEAP_BASE + PLAN_REGION_END
        workspace_bytes = int(workspace_bytes)
        if workspace_bytes < HEAP_BASE + PLAN_REGION_END:
            raise ValueError(
                _moonep_error(
                    f"workspace {workspace_bytes} B is insufficient to hold the plan exchange region (requires >= {HEAP_BASE + PLAN_REGION_END} B) — please pass a larger workspace_bytes (see Buffer._workspace_need())",
                    "Pass workspace_bytes >= the plan exchange region size, or omit it to use the default lower bound",
                ),
            )
        # 必须清零，避免回收页中的旧值被 epoch 轮询误判为已到达。
        with _allocator_config_guard(expandable_segments=False):
            self.workspace = torch.zeros(
                workspace_bytes, dtype=torch.uint8, device="npu"
            )
        # 初始化双槽及 host 视图；消费 kernel 读当前槽，block 0 预推进配偶槽。
        init_epoch_state(self)
        self.workspace_bytes = workspace_bytes
        # 单 rank 无需交换副本，不建立连接；算子在 R==1 时提前返回。
        if self.rank_size >= 2:
            # 建连前执行通信域内 barrier，确保所有 rank 就绪；
            # EP 子组禁止使用 WORLD barrier。
            if dist.is_available() and dist.is_initialized():
                if self.group is None:
                    dist.barrier()
                else:
                    dist.barrier(group=self.group)
            (
                self.ctx_tensor,
                self.urma_connections,
                self.connection_table,
                self.mesh_connections,
                self.mesh_connection_table,
            ) = connect_moonep_comm(
                group_name,
                self.rank,
                self.rank_size,
                self.workspace,
                tag=op_name,
                comm_alg=self.comm_alg,
                group=self.group,
            )
        else:
            self.ctx_tensor = marshal_single_rank_ctx(self.rank, self.rank_size)
            self.urma_connections = []
            self.connection_table = None
            self.mesh_connections = []
            self.mesh_connection_table = None
        self.plan_workspace = None
        self.transport_stream = None
        self.transport_event = None
        self.last_plan_shape = None
        self.reduce_copy_plan_token = 0
        self.layout_groups = None
        self.layout_widths = None
        self.layout_scale_widths = None
        self.weight_dtype = None
        self.grad_dtype = None
        self.pending_overflow = None
        self.pending_probe = None
        self.weight_views = {}
        self.barrier_epoch = 0

    def close(self):
        """幂等断开全部 URMA 连接；workspace 及其视图由张量引用管理生命周期。"""
        for connection in getattr(self, "urma_connections", None) or []:
            connection.disconnect()
            _unregister_connection(connection)
        self.urma_connections = []
        self.connection_table = None
        for connection in getattr(self, "mesh_connections", None) or []:
            connection.disconnect()
            _unregister_connection(connection)
        self.mesh_connections = []
        self.mesh_connection_table = None

    @property
    def effective_comm_model(self):
        """返回拓扑与端口策略确定的有效传输形态。"""
        if self.mesh_connection_table is not None and self.rank_size >= 2:
            if self.urma_connections:
                return "CLOS_FULLMESH_DUALPLANE"
            return "FULLMESH_ONLY"
        return "CLOS_ONLY"


def marshal_single_rank_ctx(rank, rank_size):
    """构造 R==1 的无连接占位上下文；算子在该模式下不访问通信面。"""
    return marshal_ctx(rank, rank_size, 0)


def workspace_base(context):
    """返回本 rank workspace 基址，作为视图与寻址基点。"""
    return int(context.workspace.data_ptr())


def check_heap_capacity(context, need_bytes, what):
    """预先校验 workspace 容量。"""
    heap_bytes = context.workspace_bytes
    if need_bytes > heap_bytes:
        raise RuntimeError(
            _moonep_error(
                f"{what} exceeds the workspace: needs {need_bytes} B ({need_bytes / 2**20:.1f} MiB), available {heap_bytes} B ({heap_bytes / 2**20:.1f} MiB). Please explicitly pass a shape-computed workspace_bytes (same formula as Buffer._workspace_need()).",
                "Size the workspace from the exact layout formulas (Buffer._workspace_need()), or reduce the problem shape",
            ),
        )


def arm_pending_overflow_probe(context, cu_seqlens, bad_topk, stream):
    """在 plan 发射后发起异步 D2H 读回并记录完成事件，用于溢出检查。"""
    probe = context.pending_probe
    if probe is None:
        try:
            probe = (
                torch.npu.Event(),
                torch.empty(1, dtype=torch.int32, pin_memory=True),
                torch.empty(1, dtype=torch.bool, pin_memory=True),
            )
        except Exception:  # noqa: BLE001 - 不支持 pinned memory 时降级为同步路径
            context.pending_probe = False
            return
        context.pending_probe = probe
    if probe is False:
        return
    event, cu_pin, bad_pin = probe
    cu_pin.copy_(cu_seqlens[-1:], non_blocking=True)
    bad_pin.copy_(bad_topk.reshape(1), non_blocking=True)
    event.record(stream)


def check_pending_overflow(context):
    """校验待处理的布局容量与路由状态。"""
    pending = context.pending_overflow
    if pending is None:
        return
    context.pending_overflow = None
    cu_seqlens, num_rows, *extra = pending
    cu_tail = None
    bad_value = None
    probe = getattr(context, "pending_probe", None)
    if probe and probe is not False and probe[0].query():
        cu_tail = int(probe[1][0])
        if extra:
            bad_value = bool(probe[2][0])
    if cu_tail is None:
        cu_tail = int(cu_seqlens[-1].item())
    if cu_tail != num_rows:
        raise RuntimeError(
            _moonep_error(
                "The current routing assigns this rank more replicated experts "
                "than its reserved space (experts per rank = E / R)",
                "Make sure topk_experts_sk and tokens_per_expert were computed "
                "with the same E and EP group size as this Buffer, then call "
                "dispatch() again",
            ),
        )
    if extra and (bad_value if bad_value is not None else bool(extra[0].item())):
        raise RuntimeError(
            _moonep_error(
                "topk_experts_sk contains expert ids outside [0, E); the ids were "
                "clamped, so this plan cannot be used",
                "Make sure every routed expert id is in [0, E), then call "
                "dispatch() again",
            ),
        )


# rank 自旋屏障：向全部 peer 写入 epoch flag 后等待收齐；
# 单调 epoch 防止陈旧 flag 提前放行。
_BAR_PROGRAMS = {}
_BAR_LOCK = threading.Lock()


@kernel
class _MoonepUrmaBarrierKernel:
    def __init__(self, rank_size):
        """保存屏障内核使用的 rank 数。"""
        self._r = int(rank_size)

    def __call__(self, gm_epoch, ctx):
        """通过共享 URMA 连接写入各 peer 的 epoch 标志，并自旋等待屏障收齐。"""
        # ctx 为 64B u8 视图，按偏移读取标量字段；
        # 全 tensor 操作数以启用 c-exchange 快路径。
        rank_size = self._r
        my_rank_u64 = ctx_field_u64(ctx, _CTX_RANK_ID)
        ws_base = ctx_field_u64(ctx, _CTX_LOCAL_WS)
        urma_conn = ctx_field_u64(ctx, _CTX_URMA_CONN)
        epoch = dtypes.uint32(gm_epoch[dtypes.int64(0)])
        epoch_addr = tensor_address(gm_epoch)
        block_id = get_block_idx()
        num_blocks = get_block_num()
        if block_id == (dtypes.int64(0)):
            epoch_slot_advance_addr(ws_base, gm_epoch)
        flag_off = dtypes.uint64(BAR_FLAGS_OFF) + my_rank_u64 * dtypes.uint64(4)
        jq, head, cq_tail, sq_tail = urma_ctx_open_addr(urma_conn)
        pack_table = make_urma_pack_table()
        urma_pack_peers_addr(urma_conn, my_rank_u64, pack_table, rank_size)
        wqe_rb = make_wqe_rb()
        head_start = head
        batched = dtypes.int64(0)
        for p in cannbotdsl.range(
            dtypes.int64(block_id), dtypes.int64(rank_size), dtypes.int64(num_blocks)
        ):
            if dtypes.uint64(p) != my_rank_u64:
                wqe = wqe_rb.next_write()
                slot_head = head
                head = urma_fill_write(
                    wqe,
                    pack_table,
                    p,
                    flag_off,
                    epoch_addr,
                    _EPOCH_FLAG_BYTES,
                    head,
                    jq,
                    URMA_FLAG_INNER,
                )
                urma_submit(jq, wqe, slot_head)
                batched = batched + dtypes.int64(1)
                if batched == dtypes.int64(DOORBELL_EVERY):
                    urma_flush(jq[_JQ_JETTY], head)
                    batched = dtypes.int64(0)
                head, cq_tail, sq_tail = urma_ensure_space(
                    jq, wqe_rb, head, cq_tail, sq_tail
                )
        if head != head_start:
            head = urma_cover_nop(jq, wqe_rb.next_write(), head)
            urma_flush(jq[_JQ_JETTY], head)
            cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
            cannbotdsl.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
        for p in cannbotdsl.range(
            dtypes.int64(block_id), dtypes.int64(rank_size), dtypes.int64(num_blocks)
        ):
            if dtypes.uint64(p) != my_rank_u64:
                spin_u32_ge_ws(
                    ws_base,
                    dtypes.uint64(BAR_FLAGS_OFF) + dtypes.uint64(p) * dtypes.uint64(4),
                    epoch,
                )


@kernel
class _MoonepUrmaPairBarrierKernel:
    def __init__(self, rank_size):
        """保存 pair 屏障内核使用的 rank 数。"""
        self._r = int(rank_size)

    def __call__(self, gm_epoch, ctx):
        """通过 per-pair mesh URMA 连接写入各 peer 的 epoch 标志，并自旋等待屏障收齐。"""
        rank_size = self._r
        my_rank_u64 = ctx_field_u64(ctx, _CTX_RANK_ID)
        ws_base = ctx_field_u64(ctx, _CTX_LOCAL_WS)
        mesh_table = ctx_field_u64(ctx, _CTX_MESH_TABLE)
        epoch = dtypes.uint32(gm_epoch[dtypes.int64(0)])
        epoch_addr = tensor_address(gm_epoch)
        block_id = get_block_idx()
        num_blocks = get_block_num()
        if block_id == (dtypes.int64(0)):
            epoch_slot_advance_addr(ws_base, gm_epoch)
        mesh_pack_table = make_urma_pack_table()
        urma_pack_mesh_peers_addr(mesh_table, my_rank_u64, mesh_pack_table, rank_size)
        wqe_rb = make_wqe_rb()
        flag_off = dtypes.uint64(BAR_FLAGS_OFF) + my_rank_u64 * dtypes.uint64(4)
        for p in cannbotdsl.range(
            dtypes.int64(block_id), dtypes.int64(rank_size), dtypes.int64(num_blocks)
        ):
            if dtypes.uint64(p) != my_rank_u64:
                jq_p, head_p, cq_p, sq_p = urma_mesh_open_addr(mesh_table, p)
                wqe = wqe_rb.next_write()
                slot_head = head_p
                head_p = urma_fill_write(
                    wqe,
                    mesh_pack_table,
                    p,
                    flag_off,
                    epoch_addr,
                    _EPOCH_FLAG_BYTES,
                    head_p,
                    jq_p,
                    URMA_FLAG_FINAL,
                )
                urma_submit(jq_p, wqe, slot_head)
                urma_flush(jq_p[_JQ_JETTY], head_p)
                cq_p, sq_p = urma_drain(jq_p[_JQ_JETTY], 1, cq_p, sq_p)
                cannbotdsl.scalar.vec_store_bypass(jq_p[_JQ_HEAD_T].ptr(0), head_p)
        for p in cannbotdsl.range(
            dtypes.int64(block_id), dtypes.int64(rank_size), dtypes.int64(num_blocks)
        ):
            if dtypes.uint64(p) != my_rank_u64:
                spin_u32_ge_ws(
                    ws_base,
                    dtypes.uint64(BAR_FLAGS_OFF) + dtypes.uint64(p) * dtypes.uint64(4),
                    epoch,
                )


def _make_barrier_host(rank_size, block_count, transport):
    """按传输形态选择屏障内核，并构造对应的 host 启动函数。"""
    transport = str(transport).strip().upper()
    if transport == "FULLMESH_ONLY":
        kernel_cls = _MoonepUrmaPairBarrierKernel
    else:
        kernel_cls = _MoonepUrmaBarrierKernel

    @host
    def _barrier_host(gm_epoch, ctx):
        """以指定 block 数启动选定的 URMA 屏障内核。"""
        kernel_cls(rank_size)[block_count](gm_epoch, ctx)

    return _barrier_host


def record_transport_event(context, stream=None):
    """在算子 wrapper 发射后记录完成事件，作为跨流依赖起点。"""
    event = context.transport_event
    if event is None:
        event = context.transport_event = torch.npu.Event()
    event.record(stream if stream is not None else torch.npu.current_stream())


def _barrier_blocks(world_size):
    """返回对称屏障的并行写 block 数，不超过常驻核数。"""
    count = int(world_size)
    if count < 1:
        raise ValueError(
            _moonep_error(
                f"the EP group size should be >= 1, but got {world_size}",
                "Create the EP group with at least one rank",
            ),
        )
    return min(count, resident_blocks(_BARRIER_BLOCK_CAP))


def _get_barrier_program(world_size, transport):
    """返回按 world size、block 数和传输形态缓存的屏障 program。"""
    block_count = _barrier_blocks(world_size)
    transport = str(transport).strip().upper()
    if transport in ("CLOS_ONLY", "FULLMESH_ONLY", "CLOS_FULLMESH_DUALPLANE"):
        check_urma_block_limit(block_count, "barrier blocks")
    key = (world_size, block_count, transport)
    with _BAR_LOCK:
        prog = _BAR_PROGRAMS.get(key)
        ctx_spec = TensorSpec((CTX_BYTES,), dtypes.uint8)
        if prog is None:
            prog = cannbotdsl.compile(
                _make_barrier_host(world_size, block_count, transport),
                TensorSpec((1,), dtypes.int32),
                ctx_spec,
            )
            _BAR_PROGRAMS[key] = prog
        return prog


def sym_barrier(context, *, sync=True, gm_epoch=None):
    """通过 workspace flag 执行 rank 自旋屏障；sync=True 时同步当前流。"""
    if context.rank_size < 2:
        if sync:
            torch.npu.current_stream().synchronize()
        return
    if context.effective_comm_model == "CLOS_ONLY":
        # CLOS_ONLY barrier 仅支持共享单连接，显式拒绝分组兜底形态。
        shared_form = (
            context.connection_table is None
            and len(context.urma_connections or ()) == 1
        )
        if not shared_form:
            raise RuntimeError(
                _moonep_error(
                    "The current transport setup does not use one shared "
                    "connection for all ranks (a grouped fallback was selected)",
                    "Re-create the Buffer with MOONEP_URMA_BATCH=1, or use the "
                    "default transport setup",
                ),
            )
    if gm_epoch is None:
        gm_epoch = next_barrier_epoch(context)
    _get_barrier_program(context.rank_size, context.effective_comm_model)(
        gm_epoch, context.ctx_tensor
    )
    if not sync:
        return
    record_transport_event(context)
    torch.npu.current_stream().synchronize()


def sync_transport_stream(context):
    """建立跨流依赖，确保算子握手状态机严格按发起顺序执行。"""
    cur = torch.npu.current_stream()
    transport_stream = context.transport_stream
    if transport_stream is None or transport_stream == cur:
        context.transport_stream = cur
        return cur
    if context.transport_event is not None:
        cur.wait_event(context.transport_event)
    context.transport_stream = cur
    return cur


def _hccl_comm_name(group, rank):
    """从 ProcessGroup 解析 HCCL 通信器名称。"""
    backend = group._get_backend(torch.device("npu"))
    return backend.get_hccl_comm_name(rank)


def create_moonep_context(
    group_name: str | None = None,
    *,
    group=None,
    workspace_bytes: int | None = None,
    comm_alg: str | None = None,
) -> MoonepContext:
    """创建包含 workspace 与 URMA 连接的 MoonEP 通信上下文。"""
    if comm_alg is not None and str(comm_alg) not in _VALID_COMM_ALGS:
        raise ValueError(
            _moonep_error(
                f"comm_alg supports only {_VALID_COMM_ALGS}, got {comm_alg!r}",
                "Pass comm_alg='auto' or comm_alg='clos_only'",
            ),
        )
    if group is not None:
        rank = dist.get_rank(group)
        rank_size = dist.get_world_size(group)
        if group_name is None:
            group_name = _hccl_comm_name(group, rank)
        ctx = MoonepContext(
            group_name,
            rank=rank,
            rank_size=rank_size,
            workspace_bytes=workspace_bytes,
            comm_alg=comm_alg,
            group=group,
        )
        check_heap_capacity(ctx, HEAP_BASE + PLAN_REGION_END, "plan exchange region")
        return ctx
    if group_name is None:
        group_name = _hccl_comm_name(dist.group.WORLD, dist.get_rank())
    ctx = MoonepContext(
        group_name,
        workspace_bytes=workspace_bytes,
        comm_alg=comm_alg,
    )
    check_heap_capacity(ctx, HEAP_BASE + PLAN_REGION_END, "plan exchange region")
    return ctx
