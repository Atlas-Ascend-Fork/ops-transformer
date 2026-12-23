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

try:
    _current_stream_fn = torch.npu.current_stream
except Exception:  # noqa: BLE001
    _current_stream_fn = None
try:
    _raw_stream_fn = torch_npu._C._npu_getCurrentStream
    _current_device_fn = torch_npu._C._npu_getDeviceWithoutSet
except Exception:  # noqa: BLE001
    _raw_stream_fn = None
    _current_device_fn = None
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
    """记录传输事件；异步模式返回完成事件。"""
    if not async_finish:
        record_transport_event(context, stream)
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
        if self.rank_size < 2 or self.rank_size > MAX_R:
            # MAX_R 由布局定宽区域决定；引擎侧上限尚未在 >64 卡环境实机验证。
            raise ValueError(
                _moonep_error(
                    f"moonep supports EP group rank count in [2, MAX_R={MAX_R}], currently {self.rank_size}",
                    "Create the EP group with between 2 and MAX_R ranks",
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
        self.plan_workspace = None
        self.transport_stream = None
        self.transport_event = None
        self.last_plan_shape = None
        self.layout_groups = None
        self.layout_widths = None
        self.layout_scale_widths = None
        self.weight_dtype = None
        self.grad_dtype = None
        self.weight_views = {}
        self.barrier_epoch = 0
        self.plan_shape_cache = None
        self._shared_key = None

    def reset_buffer_state(self):
        """清空与 shape 绑定的每 Buffer 状态，保留 workspace/连接/epoch。"""
        self.plan_workspace = None
        self.last_plan_shape = None
        self.layout_groups = None
        self.layout_widths = None
        self.layout_scale_widths = None
        self.weight_dtype = None
        self.grad_dtype = None
        self.weight_views = {}
        self.plan_shape_cache = None
        for attr in (
            "plan_ws_slots",
            "_pfw_weighted_active",
            "_pull_layout_cache",
            "_pull_ws_views",
            "_pull_block_bounds_cache",
            "_pull_dualplane_cache",
            "_pull_rt_params",
            "_pull_prog_memo",
        ):
            if hasattr(self, attr):
                delattr(self, attr)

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
        if self.mesh_connection_table is not None:
            if self.urma_connections:
                return "CLOS_FULLMESH_DUALPLANE"
            return "FULLMESH_ONLY"
        return "CLOS_ONLY"


# 同进程内可复用的通信上下文池：键为 (group_name, rank, rank_size, comm_alg)。
# 复用粒度是 URMA 连接 + workspace + epoch 状态；shape 相关状态由
# reset_buffer_state() 在每次借出前清空。
# 与 ElasticBuffer 的进程级资源池一致：destroy() 默认把上下文归还池中，
# 保留连接/workspace 供后续同 group/comm_alg 的 Buffer 复用；可用
# release_comm=True 关闭单个条目，或调用 clear_moonep_context_cache() 清空。
_SHARED_CONTEXT_LOCK = threading.RLock()
_SHARED_CONTEXTS = {}  # key -> [{"ctx": MoonepContext, "in_use": bool}]


def _shared_context_key(group_name, rank, rank_size, comm_alg):
    """返回共享上下文的缓存键。"""
    return (
        str(group_name),
        int(rank),
        int(rank_size),
        None if comm_alg is None else str(comm_alg),
    )


def _close_pool_entry(key, entry):
    """关闭并移除一个池条目（调用方需持有共享锁）。"""
    entries = _SHARED_CONTEXTS.get(key)
    if entries is not None:
        try:
            entries.remove(entry)
        except ValueError:
            pass
        if not entries:
            _SHARED_CONTEXTS.pop(key, None)
    ctx = entry["ctx"]
    ctx._shared_key = None
    ctx.close()


def _collective_max_int(group, value):
    """组内协商整数请求的最大值（Buffer 构造按全组一致顺序执行）。"""
    if not (dist.is_available() and dist.is_initialized()):
        return int(value)
    tensor = torch.tensor([int(value)], dtype=torch.int64, device="npu")
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=group)
    return int(tensor.item())


def _collective_all_true(group, ok):
    """组内协商布尔条件是否全为真；任一 rank 为假时全组一起走重建路径。"""
    if not (dist.is_available() and dist.is_initialized()):
        return bool(ok)
    tensor = torch.tensor([1 if ok else 0], dtype=torch.int64, device="npu")
    dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=group)
    return bool(int(tensor.item()))


def _acquire_shared_context(
    group_name, *, group, rank, rank_size, workspace_bytes, comm_alg
):
    """借出可复用的 MoonepContext；容量不足或任一同组 rank 需重建时全组重建。"""
    key = _shared_context_key(group_name, rank, rank_size, comm_alg)
    with _SHARED_CONTEXT_LOCK:
        entries = _SHARED_CONTEXTS.setdefault(key, [])
        candidates = [
            entry
            for entry in entries
            if not entry["in_use"] and entry["ctx"].workspace_bytes >= workspace_bytes
        ]
        allow_reuse = _collective_all_true(group, bool(candidates))
        if allow_reuse and candidates:
            # best-fit：选满足容量要求的最小 workspace，避免大 context 被小 shape 占住。
            entry = min(candidates, key=lambda e: e["ctx"].workspace_bytes)
            entry["in_use"] = True
            ctx = entry["ctx"]
            ctx._shared_key = key
            ctx.reset_buffer_state()
            return ctx
        # 全组一致重建：清理全部空闲条目，避免各 rank 的池容量/条目顺序分叉。
        for entry in list(entries):
            if not entry["in_use"]:
                _close_pool_entry(key, entry)
        entries = _SHARED_CONTEXTS.setdefault(key, [])
        ctx = MoonepContext(
            group_name,
            rank=rank,
            rank_size=rank_size,
            workspace_bytes=workspace_bytes,
            comm_alg=comm_alg,
            group=group,
        )
        ctx._shared_key = key
        entries.append({"ctx": ctx, "in_use": True})
        return ctx


def acquire_moonep_context(*, group, workspace_bytes=None, comm_alg=None):
    """从进程级缓存借出同 group/comm_alg 的上下文（进程内 Buffer 默认路径）。

    workspace 请求大小在组内取最大值后统一按同一目标容量复用/重建，
    避免各 rank 因容量需求不同而分别命中复用与重建导致的集体操作失配。
    """
    if comm_alg is not None and str(comm_alg) not in _VALID_COMM_ALGS:
        raise ValueError(
            _moonep_error(
                f"comm_alg supports only {_VALID_COMM_ALGS}, got {comm_alg!r}",
                "Pass comm_alg='auto' or comm_alg='clos_only'",
            ),
        )
    rank = dist.get_rank(group)
    rank_size = dist.get_world_size(group)
    ref_group = dist.group.WORLD if group is None else group
    group_name = _hccl_comm_name(ref_group, rank)
    need_bytes = (
        HEAP_BASE + PLAN_REGION_END if workspace_bytes is None else int(workspace_bytes)
    )
    need_bytes = _collective_max_int(group, need_bytes)
    ctx = _acquire_shared_context(
        group_name,
        group=group,
        rank=rank,
        rank_size=rank_size,
        workspace_bytes=need_bytes,
        comm_alg=comm_alg,
    )
    check_heap_capacity(ctx, HEAP_BASE + PLAN_REGION_END, "plan exchange region")
    return ctx


def _trim_idle_entries(key):
    """同一 key 只保留一个空闲条目（优先保留 workspace 最大者）。"""
    entries = _SHARED_CONTEXTS.get(key)
    if not entries:
        return
    idle = [entry for entry in entries if not entry["in_use"]]
    if len(idle) <= 1:
        return
    keep = max(idle, key=lambda e: e["ctx"].workspace_bytes)
    for entry in idle:
        if entry is not keep:
            _close_pool_entry(key, entry)


def release_moonep_context(context, *, release_comm=False):
    """归还共享上下文；默认保留连接缓存，release_comm=True 时关闭并移除。"""
    if context is None:
        return
    key = getattr(context, "_shared_key", None)
    if key is None:
        if release_comm:
            context.close()
        return
    with _SHARED_CONTEXT_LOCK:
        entries = _SHARED_CONTEXTS.get(key)
        if not entries:
            if release_comm:
                context.close()
            return
        entry = next((e for e in entries if e["ctx"] is context), None)
        if entry is None:
            if release_comm:
                context.close()
            return
        if release_comm:
            _close_pool_entry(key, entry)
        else:
            entry["in_use"] = False
            context.reset_buffer_state()
            _trim_idle_entries(key)


def clear_moonep_context_cache():
    """关闭并清空共享上下文缓存；应在没有活跃共享 Buffer 时调用。"""
    with _SHARED_CONTEXT_LOCK:
        entries = [entry for bucket in _SHARED_CONTEXTS.values() for entry in bucket]
        if any(entry["in_use"] for entry in entries):
            raise RuntimeError(
                _moonep_error(
                    "cannot clear the shared MoonEP context cache while a Buffer is still alive",
                    "Destroy all Buffers before clearing the cache",
                ),
            )
        _SHARED_CONTEXTS.clear()
    for entry in entries:
        ctx = entry["ctx"]
        ctx._shared_key = None
        ctx.close()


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
    """建立跨流依赖，确保算子握手状态机严格按发起顺序执行。

    同一流直接返回（无需 record/wait）；换流时在旧流上记录完成事件并由
    新流等待，等价于原先“每拍 record、换流 wait”的协议但同流零发射。
    """
    transport_stream = context.transport_stream
    if transport_stream is not None and _raw_stream_fn is not None:
        dev = _current_device_fn()
        if dev >= 0:
            raw = _raw_stream_fn(dev)
            if (
                raw[0] == transport_stream.stream_id
                and raw[1] == transport_stream.device_index
                and raw[2] == transport_stream.device_type
            ):
                return transport_stream
    cur = (
        _current_stream_fn()
        if _current_stream_fn is not None
        else torch.npu.current_stream()
    )
    if transport_stream is cur:
        return cur
    if transport_stream is None or transport_stream == cur:
        context.transport_stream = cur
        return cur
    event = context.transport_event
    if event is None:
        event = context.transport_event = torch.npu.Event()
    event.record(transport_stream)
    cur.wait_event(event)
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
    """创建包含 workspace 与 URMA 连接的 MoonEP 通信上下文（独立新连接）。"""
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
