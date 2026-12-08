# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MoonEP 的通信上下文与对称 workspace。

MoonepContext 手里攥着本 rank 的 workspace（uint8 NPU 张量）、按通信模型
建立的传输连接和设备侧上下文字节（StructRef[MoonepCommCtx]）：URMA 形态持
共享单连接（拓扑自适应降级后为 per-pair mesh 连接表）。

全组用同一套公式各自分配，区域偏移一致，moonep_layout 是唯一的尺子。
workspace 是本 rank 私有的注册内存，不受 HCCL_BUFFSIZE 约束。
"""

from __future__ import annotations

import os
import threading
from collections import deque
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
from cannbotdsl.types.datastruct import StructRef

# --------------------------------------------------------------------------
# 布局常量统一从 moonep_layout 导出
# --------------------------------------------------------------------------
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
    URMA_FLAG_FINAL,
    URMA_FLAG_INNER,
    MoonepCommCtx,
    _unregister_connection,
    check_urma_block_limit,
    connect_moonep_comm,
    make_urma_pack_table,
    make_wqe_rb,
    marshal_ctx,
    spin_u32_ge,
    tensor_address,
    urma_cover_nop,
    urma_ctx_open,
    urma_drain,
    urma_drain_cover,
    urma_ensure_space,
    urma_fill_write,
    urma_flush,
    urma_mesh_open,
    urma_pack_mesh_peers,
    urma_pack_peers,
    urma_submit,
)

# 公开构造接受的通信模型值（与 moonep_buffer._VALID_COMM_MODELS 同源约定：
# 仅 URMA 为受支持的公开形态）
_VALID_COMM_MODELS = ("URMA",)
_RESIDENT_BLOCKS = None  # 本机有效 AIV 核数（首次查询后缓存）
_FALLBACK_BLOCKS = 16  # 平台信息不可用时的保守值（小核数机型也不会卡死在同步屏障）
_BARRIER_BLOCK_CAP = 64


def _device_ready() -> bool:
    """torch 侧是否已选定 NPU 设备（不触发惰性初始化）。

    `_npu_getDeviceWithoutSet()` 只读当前设备号：未选设备返回 -1，且不建
    流、不初始化设备（torch_npu 的 device 上下文管理器就是用它保存现场）。
    """
    if torch_npu is None:
        return False
    return torch_npu._C._npu_getDeviceWithoutSet() >= 0


def _vector_core_num(ready: bool) -> int:
    """AIV 核数；设备未就绪时走不碰设备的静态规格查询。

    `get_platform_info()` 缺省会取 torch 当前流以叠管控核配额；torch_npu
    尚未选设备时，这一步会做设备初始化——卡被占用/不可用时是分钟级重试，
    被误当成"编译慢"。编译期只需要一个 block 上界，静态 SoC 规格足够：
    传 `stream=False` 跳过当前流查询（拿不到 handle 时不叠配额），
    完全不触发 NPU 惰性初始化。
    """
    if ready:
        return int(cannbotdsl.get_platform_info().vector_core_num)
    return int(cannbotdsl.get_platform_info(stream=False).vector_core_num)


def resident_blocks(cap: int = 64) -> int:
    """本机可同时常驻的 AIV block 数（含 grid 级同步屏障 kernel 的硬上限）。

    `global_sync_all()` 要求全部 block 同时常驻：block_dim 超过本机有效
    AIV 核数（例如 56 核机型上排 64 块）时，调度器只能分时复用，grid 级同步屏障永远
    收不齐 → 死循环挂死。核数取 `get_platform_info().vector_core_num`
    （设备已初始化时含流的控核配额）；查询报错直接抛出，只有核数为 0 时
    退保守值而不是猜硬件规格。设备未初始化时只读静态 SoC 规格，不触发
    设备初始化；该结果不缓存，运行期设备就绪后再按流配额复核，保证
    实启块数不超过配额。

    cap 是"核数再多也不加块"的经验上限（块数收益递减）；返回值 ≤ cap。
    进程内只在设备已初始化时缓存，保证同一进程内编译期与运行期的 block
    数一致——二者不一致会让 kernel 的角色分派与实启块数错位（不一致时
    按新配置重新编译一次，不会用旧网格启动）。
    """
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
        # 设备未初始化：静态规格不缓存，运行期初始化后再按配额复核
        return min(cap, cores)
    return min(cap, _RESIDENT_BLOCKS)


def finish_op(context, async_finish=False):
    """完成算子的同步收尾。

    数据到达证明由 kernel 内到达槽自旋收齐承担（尾部等待内联在
    各算子 kernel 中），本函数不追加独立 sym_barrier。同步模式记录
    发起流事件并检查布局容量状态；异步模式仅返回事件。"""
    if not async_finish:
        record_transport_event(context)  # 跨流护栏 fork 点（只等我方算子）
        check_pending_overflow(context)
        return None
    event = torch.npu.Event()
    event.record(torch.npu.current_stream())
    record_transport_event(context)
    return event


def normalize_group_list(context, tensors, op_name, *, min_groups=2, max_groups=3):
    """将 Tensor、list 或 tuple 归一化为列表，并检查组数、形状和布局元数据。

    返回 ``(tensors, widths)``（组数/组宽定型守卫，
    布局错位的防线上移到首调）。
    """
    if isinstance(tensors, torch.Tensor):
        tensors = [tensors]
    if not tensors:
        raise ValueError(
            f"{op_name} group list is empty (requires {min_groups}~{max_groups} groups)"
        )
    if not (min_groups <= len(tensors) <= max_groups):
        raise ValueError(
            f"{op_name} supports {min_groups} groups or {max_groups} groups (the "
            f"kernel entry is fixed by group count), got {len(tensors)} groups"
        )
    if context.layout_groups is None:
        context.layout_groups = len(tensors)
    elif context.layout_groups != len(tensors):
        raise RuntimeError(
            f"weight group count inconsistent (existing {context.layout_groups}, "
            f"this time {len(tensors)}), which would cause publish-region/slot-region "
            f"overlap"
        )
    widths = []
    for g, t in enumerate(tensors):
        if t.dim() < 2 or t.shape[0] == 0:
            raise ValueError(
                f"{op_name} group {g} must be (rows, ...) >= 2 dims, got {tuple(t.shape)}"
            )
        w = int(t.numel() // t.shape[0])
        if w <= 0:
            raise ValueError(
                f"{op_name} group {g} row width must be positive (tail-dim flattened "
                f"width), got {w} (tensor shape {tuple(t.shape)})"
            )
        widths.append(w)
    widths = tuple(widths)
    if context.layout_widths is None:
        context.layout_widths = widths
    elif widths != context.layout_widths:
        raise RuntimeError(
            f"{op_name} group width inconsistent (existing {context.layout_widths}, "
            f"this time {widths}) -- a width change would misalign the gradient "
            f"slot-region base address and cause publish/slot-region overlap"
        )
    if context.last_plan_shape is None:
        raise RuntimeError(
            f"{op_name} requires context.last_plan_shape to be set first (input "
            f"shape and window layout)"
        )
    return tensors, widths


def _parse_alloc_conf(conf_str):
    """将 PYTORCH_NPU_ALLOC_CONF 解析为 dict。"""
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
    """临时覆盖 NPU allocator 设置（``key: value`` 形式），退出时恢复原值。

    基于 ``PYTORCH_NPU_ALLOC_CONF`` 环境变量读取原值，不依赖
    ``_get_allocator_settings``（该接口在部分 torch_npu 版本中缺失）。

    workspace 等须注册（URMA 注册内存）供对端访问的张量，
    分配期间用本守卫强制 ``expandable_segments=False``——可扩展段分配的
    设备虚拟地址无进程间通信能力，注册内存建连会得到不可用的地址。
    """
    env_conf = _parse_alloc_conf(os.environ.get("PYTORCH_NPU_ALLOC_CONF", ""))
    # 记录每个键的原始值；缺失时按 torch_npu 默认值（expandable_segments 默认 False）
    old = {k: env_conf.get(k, "False") for k in kwargs}
    try:
        for k, v in kwargs.items():
            torch.npu.memory._set_allocator_settings(f"{k}:{v}")
        yield
    finally:
        for k, old_v in old.items():
            torch.npu.memory._set_allocator_settings(f"{k}:{old_v}")


class MoonepContext:
    """EP 组级通信上下文句柄：workspace + 传输连接 + 设备侧上下文字节。

    Attributes:
        ctx_tensor: torch.uint8 NPU 张量，MoonepCommCtx 的设备侧字节（传给
            算子的 ``StructRef[MoonepCommCtx]`` 入参）。
        rank: 本 rank 在 EP 组内的 id。
        rank_size: EP 组 rank 数。
        group: EP 子通信域 ProcessGroup（WORLD 缺省形态为 None）；建连前
            组内 barrier 与一致性校验按本字段走组内集合通信。
        workspace: 本 rank 私有 workspace（uint8 NPU 张量；对称布局约定）。
        connection: 遗留的单连接句柄（URMA-only 数据面下恒为 None；跨 rank
            读写全部经 URMA 连接）。
        urma_connections: URMA 传输连接列表——``comm_model="URMA"``
            时为共享单连接（或分组兜底的多组连接），其余形态为空表。
        connection_table: URMA 连接地址表张量——逐 peer 表路径为逐
            peer 连接地址（紧凑序索引）；分组兜底为组连接地址表
            （原始 rank 索引）；共享单连接形态为 None。
        mesh_connections: mesh per-pair 连接列表（双平面第二平面；
            ``MOONEP_URMA_DUALPLANE=1`` 时建，其余形态为空表）。
        mesh_connection_table: mesh per-pair 连接地址表张量
            （``(MAX_R,)`` int64，原始 rank 索引）；双平面未启用时为
            None——prefetch 双平面路径的形态守卫以此判非空。
    """

    def __init__(
        self,
        group_name: str,
        *,
        op_name: str = "moonep",
        rank=None,
        rank_size=None,
        workspace_bytes=None,
        comm_model="URMA",
        group=None,
    ):
        self.group_name = group_name
        # EP 子通信域（EP 为 WORLD 子集时由 create_moonep_context(group=...)
        # 传入）；建连前组内 barrier 依赖本字段——须在 barrier 前赋值
        self.group = group
        # 通信模型（传输选择唯一真源：Buffer 构造参数传导；
        # "URMA"=网络语义批路径）。算子 host 入口与建连层一律读
        # 本字段，不再读环境变量
        self.comm_model = str(comm_model).strip().upper()

        # rank/rank_size 缺省回退 WORLD；EP 为子通信域时由 create_moonep_context(group=...) 显式传入
        self.rank = dist.get_rank() if rank is None else rank
        self.rank_size = dist.get_world_size() if rank_size is None else rank_size
        if self.rank_size > MAX_R:
            # MAX_R 为布局定宽区域上限；引擎侧 COMM_MAX_RANK_NUM 的同级
            # 上限尚未实机核对（>64 卡环境未验证）
            raise ValueError(
                f"moonep supports EP group rank count <= MAX_R={MAX_R}, currently {self.rank_size}"
            )
        # workspace：本 rank 私有注册内存（全组对称布局约定）。
        # 容量：本张量即通信 buffer（本 rank 私有注册内存——分配字节即
        # 实际容量）。数据面不占通信域 HCCL 外部 buffer——hccl_buffer_size
        # 由通信域创建方自理（默认/显式值均可），库不感知。
        # 缺省 = 本 context 自知的唯一硬需求（plan 交换区下界）——不做
        # 环境变量级粗预留（2048MiB 缺省的额外预留）；reduce/prefetch
        # 的形状相关区域（权重/scale 发布区 + 梯度副本区）由调用方显式
        # 传入（Buffer 按形状精算；裸 API 用 _workspace_need() 同式）。
        if workspace_bytes is None:
            workspace_bytes = HEAP_BASE + PLAN_REGION_END
        workspace_bytes = int(workspace_bytes)
        if workspace_bytes < HEAP_BASE + PLAN_REGION_END:
            raise ValueError(
                f"workspace {workspace_bytes} B is insufficient to hold the plan "
                f"exchange region (requires >= {HEAP_BASE + PLAN_REGION_END} B) — "
                "please pass a larger workspace_bytes (see Buffer._workspace_need())"
            )
        # 清零必做：到达槽/flags 区被轮询（≥ epoch 判定）——未清零的回收页
        # 垃圾值会造成假到达（2GiB 新页恰好全零会掩盖该缺陷；A5 上小
        # workspace 必现）。NPU memset ~1TB/s，2GiB ≈ 2ms。
        # 分配期间强制非可扩展段（注册内存的地址须具备进程间通信能力，
        # 见 _allocator_config_guard）。
        with _allocator_config_guard(expandable_segments=False):
            self.workspace = torch.zeros(
                workspace_bytes, dtype=torch.uint8, device="npu"
            )
        self.workspace_bytes = workspace_bytes
        # 单 rank 无副本可交换：不建连（算子侧 R==1 早退）
        if self.rank_size >= 2:
            # 建连前全组 barrier（对端协商要求全 rank 就绪——全 rank 同序
            # 构造 ⇒ barrier 集体安全）。EP 子组场景只在组内 barrier——组
            # 外 rank 不参与，WORLD 级 barrier 会挂死子组构造
            if dist.is_available() and dist.is_initialized():
                if self.group is None:
                    dist.barrier()
                else:
                    dist.barrier(group=self.group)
            (
                self.connection,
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
                comm_model=self.comm_model,
            )
        else:
            self.connection = None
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
        self.weight_views = {}
        self.barrier_epoch = 0
        self.bar_epoch_tensors = deque(maxlen=128)

    def close(self):
        """断开连接（幂等；workspace/视图随张量引用回收）。"""
        if getattr(self, "connection", None) is not None:
            self.connection.disconnect()
            _unregister_connection(self.connection)
            self.connection = None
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
        """实际传输形态（拓扑自适应后的通信模型键，供算子 transport 选择）。

        ``comm_model`` 为用户意图唯一真源；建连层把「URMA 共享建连被端点
        一致性拒绝 → 降级 per-pair mesh」的连接形态事实记录在
        mesh_connection_table。本属性把该事实折算回通信模型键：
        per-pair 形态（显式 URMA_PAIR 或自适应降级）返回 "URMA_PAIR"，
        算子据此进入逐 peer 连接路径（编译键显式分流），其余原样返回。
        """
        if (
            self.comm_model == "URMA"
            and self.mesh_connection_table is not None
            and self.rank_size >= 2
        ):
            return "URMA_PAIR"
        return self.comm_model


def marshal_single_rank_ctx(rank, rank_size):
    """单 rank（R==1）的占位上下文（无连接；算子侧早退不触通信面）。"""

    # connection 地址填 0：kernel 侧 R==1 路径在建连分支之前早退
    return marshal_ctx(rank, rank_size, _NullConnection(), 0)


class _NullConnection:
    """R==1 占位（get_address 返回 0；不进入设备侧使用路径）。"""

    def get_address(self):
        return 0


def workspace_base(context):
    """本 rank workspace 基址（视图/寻址唯一基点）。"""
    return int(context.workspace.data_ptr())


def check_heap_capacity(context, need_bytes, what):
    """workspace 容量前置校验：不足即报所需/现有。"""
    heap_bytes = context.workspace_bytes
    if need_bytes > heap_bytes:
        raise RuntimeError(
            f"{what} exceeds the workspace: needs {need_bytes} B "
            f"({need_bytes / 2**20:.1f} MiB), available {heap_bytes} B "
            f"({heap_bytes / 2**20:.1f} MiB). Please explicitly pass a "
            f"shape-computed workspace_bytes (same formula as Buffer._workspace_need())."
        )


def check_pending_overflow(context):
    """检查上下文中待验证的布局容量状态；没有待验证状态时直接返回。"""
    pending = context.pending_overflow
    if pending is None:
        return
    context.pending_overflow = None
    cu_seqlens, num_rows, *extra = pending
    cu_tail = int(cu_seqlens[-1].item())
    if cu_tail != num_rows:
        raise RuntimeError(
            f"copy-slot overflow: under extreme routing, the single-rank copy count "
            f"exceeds the epn={cu_seqlens.shape[0] // 2} reserved slots (cu_seqlens "
            f"tail value={cu_tail} != N={num_rows}). Please check the expert list and "
            f"layout metadata."
        )
    if extra and bool(extra[0].item()):
        raise RuntimeError(
            "topk expert id out of range: requires 0 <= topk_experts_sk < E; "
            "out-of-range entries have been clamped to the legal range, the result "
            "is unusable."
        )


# ---------------------------------------------------------------------------
# rank 自旋同步屏障（epoch flag 直推全部 peer + 自旋收齐；传输按形态分流）
# ---------------------------------------------------------------------------
# 依据链：①流级设备序保证强于 host 侧集合
# 通信（kernel 返回即全组本轮此前流上工作完成）；②无 host 往返；③epoch
# 单调防陈旧 flag 提前放行。flag 推送的载体随通信模型分流：
# URMA / URMA_PAIR 走 URMA Write WQE（同 SQ 引擎内 compOrder + 收尾笔
# Strong+fence 保序——flag 落地即本批此前 WQE 全部落地）。
_BAR_EPOCH_MAX = (1 << 31) - 1  # 单 context epoch 上限（int32 正值域）
_BAR_PROGRAMS = {}
_BAR_LOCK = threading.Lock()


@kernel
class _MoonepUrmaBarrierKernel:
    """共享单连接形态：epoch flag 经共享 URMA 连接的 Write WQE 直推
    分管 peer（INNER 批 + NOP 盖帽收批——Strong 单 CQE 覆盖全部前序），
    再自旋收齐（多 block 对称分担；block i 独占 jetty i）。"""

    def __init__(self, rank_size):
        self._r = int(rank_size)

    def __call__(self, gm_epoch, ctx: StructRef[MoonepCommCtx]):
        rank_size = self._r
        my_rank_u64 = dtypes.uint64(ctx.rankId)
        epoch = dtypes.uint32(gm_epoch[dtypes.int64(0)])
        epoch_addr = tensor_address(gm_epoch)
        block_id = get_block_idx()
        num_blocks = get_block_num()
        flag_off = dtypes.uint64(BAR_FLAGS_OFF) + my_rank_u64 * dtypes.uint64(4)
        jq, head, cq_tail, sq_tail = urma_ctx_open(ctx)
        pack_table = make_urma_pack_table()
        urma_pack_peers(ctx, pack_table, rank_size)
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
                    4,
                    head,
                    jq,
                    URMA_FLAG_INNER,
                )
                urma_submit(jq, wqe, slot_head)
                batched = batched + dtypes.int64(1)
                if batched == dtypes.int64(DOORBELL_EVERY):
                    urma_flush(jq[4], head)
                    batched = dtypes.int64(0)
                head, cq_tail, sq_tail = urma_ensure_space(
                    jq, wqe_rb, head, cq_tail, sq_tail
                )
        if head != head_start:
            head = urma_cover_nop(jq, wqe_rb.next_write(), head)
            urma_flush(jq[4], head)
            cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
            cannbotdsl.scalar.vec_store_bypass(jq[3].ptr(0), head)
        for p in cannbotdsl.range(
            dtypes.int64(block_id), dtypes.int64(rank_size), dtypes.int64(num_blocks)
        ):
            if dtypes.uint64(p) != my_rank_u64:
                spin_u32_ge(
                    ctx,
                    dtypes.uint64(BAR_FLAGS_OFF) + dtypes.uint64(p) * dtypes.uint64(4),
                    epoch,
                )


@kernel
class _MoonepUrmaPairBarrierKernel:
    """per-pair 连接形态：epoch flag 经各分管 peer 的单 peer 连接直推
    （FINAL 单笔 + 单 CQE drain + head 写回），再自旋收齐（多 block 对称
    分担；block i 独占各连接 jetty i）。"""

    def __init__(self, rank_size):
        self._r = int(rank_size)

    def __call__(self, gm_epoch, ctx: StructRef[MoonepCommCtx]):
        rank_size = self._r
        my_rank_u64 = dtypes.uint64(ctx.rankId)
        epoch = dtypes.uint32(gm_epoch[dtypes.int64(0)])
        epoch_addr = tensor_address(gm_epoch)
        block_id = get_block_idx()
        num_blocks = get_block_num()
        mesh_pack_table = make_urma_pack_table()
        urma_pack_mesh_peers(ctx, mesh_pack_table, rank_size)
        wqe_rb = make_wqe_rb()
        flag_off = dtypes.uint64(BAR_FLAGS_OFF) + my_rank_u64 * dtypes.uint64(4)
        for p in cannbotdsl.range(
            dtypes.int64(block_id), dtypes.int64(rank_size), dtypes.int64(num_blocks)
        ):
            if dtypes.uint64(p) != my_rank_u64:
                jq_p, head_p, cq_p, sq_p = urma_mesh_open(ctx, p)
                wqe = wqe_rb.next_write()
                slot_head = head_p
                head_p = urma_fill_write(
                    wqe,
                    mesh_pack_table,
                    p,
                    flag_off,
                    epoch_addr,
                    4,
                    head_p,
                    jq_p,
                    URMA_FLAG_FINAL,
                )
                urma_submit(jq_p, wqe, slot_head)
                urma_flush(jq_p[4], head_p)
                cq_p, sq_p = urma_drain(jq_p[4], 1, cq_p, sq_p)
                cannbotdsl.scalar.vec_store_bypass(jq_p[3].ptr(0), head_p)
        for p in cannbotdsl.range(
            dtypes.int64(block_id), dtypes.int64(rank_size), dtypes.int64(num_blocks)
        ):
            if dtypes.uint64(p) != my_rank_u64:
                spin_u32_ge(
                    ctx,
                    dtypes.uint64(BAR_FLAGS_OFF) + dtypes.uint64(p) * dtypes.uint64(4),
                    epoch,
                )


def _make_barrier_host(rank_size, block_count, transport):
    transport = str(transport).strip().upper()
    if transport == "URMA_PAIR":
        kernel_cls = _MoonepUrmaPairBarrierKernel
    else:
        kernel_cls = _MoonepUrmaBarrierKernel

    @host
    def _barrier_host(gm_epoch, ctx: StructRef[MoonepCommCtx]):
        kernel_cls(rank_size)[block_count](gm_epoch, ctx)

    return _barrier_host


def record_transport_event(context, stream=None):
    """各算子 wrapper 发射后记录完成事件（跨流护栏的 fork 点）。"""
    event = context.transport_event
    if event is None:
        event = context.transport_event = torch.npu.Event()
    event.record(stream if stream is not None else torch.npu.current_stream())


def _barrier_blocks(world_size):
    """对称屏障的并行写 block 数（封顶常驻核数）。"""
    count = int(world_size)
    if count < 1:
        raise ValueError(
            f"barrier blocks={count} must be >= 1 for world_size={world_size}"
        )
    return min(count, resident_blocks(_BARRIER_BLOCK_CAP))


def _get_barrier_program(world_size, transport):
    """(world/block count/传输形态) 键控的 rank 同步屏障 program。

    URMA 形态 block i 独占 jetty i（共享连接 / 各 peer 连接同款一一对应），
    block 数不越界经 ``check_urma_block_limit`` 断言。
    """
    block_count = _barrier_blocks(world_size)
    transport = str(transport).strip().upper()
    if transport in ("URMA", "URMA_PAIR"):
        check_urma_block_limit(block_count, "barrier blocks")
    key = (world_size, block_count, transport)
    with _BAR_LOCK:
        prog = _BAR_PROGRAMS.get(key)
        if prog is None:
            prog = cannbotdsl.compile(
                _make_barrier_host(world_size, block_count, transport),
                TensorSpec((1,), dtypes.int32),
                StructRef[MoonepCommCtx],
            )
            _BAR_PROGRAMS[key] = prog
        return prog


def next_barrier_epoch(context):
    """推进本轮 epoch 并返回 epoch 张量（1 元素 int32）。

    epoch 计数归属 context（per-context）：多个通信组互不消费彼此的
    次数——新组首轮各 rank 一致从 1 起（全局计数会被先建组的消费量
    污染，首轮即错位）。每轮独立设备张量：新地址天然隔离在飞轮次
    （零分配语义外推），``deque`` 仅作在飞张量 keep-alive。
    """
    epoch = context.barrier_epoch + 1
    if epoch > _BAR_EPOCH_MAX:
        raise RuntimeError(
            "barrier epoch has reached the int32 limit, please rebuild the MoonEP context"
        )
    context.barrier_epoch = epoch
    gm_epoch = torch.full((1,), epoch, dtype=torch.int32, device="npu")
    context.bar_epoch_tensors.append(gm_epoch)
    return gm_epoch


def sym_barrier(context, *, sync=True):
    """workspace flag 自旋 barrier：dist.barrier 的流级强化替代。

    多 block kernel（块数 = world_size，封顶常驻核数）把 epoch flag 直推
    全部 peer 的 flag 槽（各 block 对称分担 peer），自旋收齐后返回——
    返回即全组本轮此前流上工作全部完成。flag 推送载体随通信模型分流
    （``effective_comm_model``）：URMA / URMA_PAIR 走 URMA Write WQE
    （收尾 Strong+fence 保序）。

    sync=False 为"只发射"形态（跨 rank 保序由 kernel 自身
    的自旋协议保证，host 立即返回）。
    """
    if context.rank_size < 2:
        if sync:
            torch.npu.current_stream().synchronize()
        return
    if context.effective_comm_model == "URMA":
        # 共享形态 barrier kernel 侧 urma_ctx_open 只认共享单连接
        # （ctx.urmaConnection）；分组兜底形态（connectionTable 承载、
        # urmaConnection 为 0）与其不兼容——与 plan/prefetch/reduce 三处
        # 入口的建连形态守卫同款（URMA_PAIR 形态经 mesh 表，不受本守卫）
        shared_form = (
            context.connection_table is None
            and len(context.urma_connections or ()) == 1
        )
        if not shared_form:
            raise RuntimeError(
                "URMA only supports the shared single-connection form "
                "(ctx.urmaConnection carries all peers); the current setup is the "
                "grouped fallback form — please confirm shared connection setup succeeded"
            )
    gm_epoch = next_barrier_epoch(context)
    _get_barrier_program(context.rank_size, context.effective_comm_model)(
        gm_epoch, context.ctx_tensor
    )
    record_transport_event(context)
    if not sync:
        return
    # 等待范围为发起流而非整卡（避免封死跨层/跨流流水）
    torch.npu.current_stream().synchronize()


def sync_transport_stream(context):
    """跨流安全护栏（算子握手状态机要求调用严格按发起序执行）。"""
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
    """由 ProcessGroup 解析 HCCL comm name（新 API get_comm_by_name 的名字源）。"""
    backend = group._get_backend(torch.device("npu"))
    return backend.get_hccl_comm_name(rank)


def create_moonep_context(
    group_name: str | None = None,
    *,
    group=None,
    workspace_bytes: int | None = None,
    comm_model: str = "URMA",
) -> MoonepContext:
    """创建 moonep 通信上下文（workspace + 按通信模型建立的传输连接）。

    group_name 缺省时用 torch.distributed 默认组；EP 为子通信域时传 ``group``
    （ProcessGroup），rank/rank_size 与 HCCL comm name 均按组内取值。
    workspace_bytes 缺省 = plan 交换区下界（HEAP_BASE + PLAN_REGION_END，
    分配即所需——不做粗预留）；跑 reduce/prefetch 的裸 API 调用方须按形状
    精算显式传入（``Buffer._workspace_need()``；Buffer 路径
    构造期已自动注入）。
    裸 API 的形状在首调算子时才确定，按上界预留；Buffer 构造路径
    按形状精算注入。
    comm_model：通信模型（``"URMA"`` 网络语义批路径——传输选择唯一真源
    （构造期绑定，连接注册内存不可变，形态生命周期内固定；改模型须重建
    context 含建连）。共享建连失败（fullmesh-only 拓扑等）时建连层
    自动回退 per-pair mesh 形态，实际传输形态经 ``effective_comm_model``
    对算子可见（调用方无感）。
    """
    comm_model = str(comm_model).strip().upper()
    if comm_model not in _VALID_COMM_MODELS:
        raise ValueError(
            f"comm_model only supports 'URMA' (case-insensitive), got {comm_model!r}"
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
            comm_model=comm_model,
            group=group,
        )
        check_heap_capacity(ctx, HEAP_BASE + PLAN_REGION_END, "plan exchange region")
        return ctx
    if group_name is None:
        group_name = _hccl_comm_name(dist.group.WORLD, dist.get_rank())
    ctx = MoonepContext(
        group_name, workspace_bytes=workspace_bytes, comm_model=comm_model
    )
    check_heap_capacity(ctx, HEAP_BASE + PLAN_REGION_END, "plan exchange region")
    return ctx
