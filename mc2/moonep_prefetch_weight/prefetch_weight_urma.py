# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

"""prefetch_weight 的 URMA 推送 kernel（comm_model="CLOS_ONLY" / "FULLMESH_ONLY" / "CLOS_FULLMESH_DUALPLANE"）。

单一 ``_MoonepPrefetchPushKernel`` 以 ``pair_form`` 编译期形态位分流
（``@kernel`` 元类不支持子类化，独立文件持有 kernel 副本）：

- ``CLOS_ONLY``（共享单连接多 jetty 批路径，pair_form=False）：block i 独占
  共享连接 jetty i，head/游标跨 peer 累积、kernel 尾写回；加权分区
  （块领 kernel 侧直出的连续有效行段）或等数布局（per_block 逐 peer）；
- ``FULLMESH_ONLY``（per-pair 连接批路径，pair_form=True——fullmesh-only 拓
  扑，共享建连被端点一致性结构性拒绝时建连层自动降级）：每 peer 一条
  单 peer 连接（``urma_mesh_open_addr``），块内逐 peer「开-推-写回」，
  行 WQE 批协议（fill/submit/doorbell 档 + 行内切片 + ensure_space 流
  控）与共享形态同款；
- ``CLOS_FULLMESH_DUALPLANE``（双平面，与加权分区互斥）：共享 Clos 主平面 +
  per-pair mesh 第二平面并存——per-pair mesh 预算 = 等完成时间模型
  （``_dualplane_stats`` 全局统计，与 reduce 侧配比层同式）的纯函数，
  预算边界行行内分流（mesh 前缀 + 共享面后缀写同一行不相交字节段）。

行 WQE 全部 INNER + DOORBELL_EVERY 档 doorbell + ``urma_ensure_space``
流控；批收尾为 FINAL WQE（Strong+compOrder+fence+CQE——单 CQE 蕴含本批
全部前序 Relax WQE 已完成，payload→flag 保序由 Strong 盖帽语义承担），
接收侧 ``spin_u32_ge`` 口径两形态一致。程序缓存 ``get_urma_program``
（``_PushConfig`` 键控——契约/派发见 ``prefetch_weight.py``）。
"""

import threading

import cannbotdsl
from cannbotdsl import TensorSpec, dtypes
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_vf_len
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    mask_and,
    mask_counter,
    update_mask,
    vadds,
    vdups,
    vges,
    vload,
    vlts,
    vselect,
    vstore,
)
from cannbotdsl.ops.sync import PIPE, vec_sync_notify, vec_sync_wait
from cannbotdsl.tensor import (
    make_tiler,
    tile_slice,
)
from moonep_context import (
    HEAP_BASE,
    ROWS_PER_EXPERT,
    prefetch_weight_off,
)
from moonep_layout import (
    NOTIFY_STRIDE,
    PREFETCH_BLOCK_FLAGS_OFF,
)
from moonep_comm import (
    CTX_BYTES,
    _JQ_HEAD_T,
    _JQ_JETTY,
    DOORBELL_EVERY,
    URMA_FLAG_FINAL,
    URMA_FLAG_INNER,
    URMA_MESH_FLAG_OFF,
    URMA_MAX_WRITE_BYTES,
    _gm_view,
    ctx_load_view,
    load_urma_pack_table_ub as _load_pack_table_ub,
    make_urma_pack_table,
    make_wqe_rb,
    tensor_address,
    urma_cover_nop,
    urma_ctx_open_addr,
    urma_drain_cover,
    urma_ensure_space,
    urma_fill_write,
    urma_fill_write_row,
    urma_flush,
    urma_mesh_open_addr,
    urma_submit,
)
from moonep_epoch import (
    _EPOCH_FLAG_BYTES,
    epoch_slot_advance_addr,
    spin_u32_ge_ws,
)
from moonep_prefetch_weight import (
    _MAX_EPN,
    _MAX_GROUPS,
    _dsl_dtype,
    _etc_row_capacity,
    make_ub_assign,
    make_ub_epoch,
    make_ub_scan,
    make_ub_scan_rows,
)

_URMA_PROGRAMS = {}
_URMA_LOCK = threading.Lock()
_MAX_URMA_PROGRAMS = 64

# 双平面推送配比（r_mesh:r_clos 链路速率对，模块内常量；E1 标定
# mesh 单链 53 GB/s 对 Clos 共享连接 296 GB/s）。配比进
# 等完成时间预算模型（与 reduce 侧配比层同式）：T* = v_total/(h·r_m +
# r_c)，per-pair mesh 字节 = min(V_p, r_m·T*)——按实际出向流量分流，
# 与扫描窗上限无关。
_DUALPLANE_SHARE = (53, 296)


_PUSH_EVENT_ID = 4
_SCAN_EVENT_ID = 5
_SNAP_EVENT_ID = 6  # epoch 快照 MTE2→S（旗语会合单读）
_BITS_PER_BYTE = 8
# 双平面行内分流点向下对齐（字节）：流送边界避引擎窄粒度写，且残余
# < 32B 时整行走共享面（免零碎 WQE）
_SPLIT_ALIGN = 32


@kernel
class _MoonepPrefetchPushKernel:
    """按组推送：窗口是一维 uint8 workspace 视图，每组以“本组一行”为瓦片。

    控制面在算子内：rank 取自 ``MoonepCommCtx``，组起始行号由编译期
    ``sizes`` 计算，收尾（对端回执自旋）内联在推送 kernel 里。单一入口
    固定 6 个张量槽（3 权重 + 3 scale），``ngroups``（权重组数 + scale 组
    数，2..6）在 trace 阶段裁剪实际推送组数；缺组槽由 host 填入重复
    值、不读取。

    组宽 ``sizes``（元素数）与逐组要素字节宽 ``elem_bytes``（权重 bf16
    2B / fp8 1B；scale 恒 1B）均为编译期常量（tile_slice 的瓦片尺寸必须
    静态）；组基址用“本组一行字节宽”为单位的行号表示。各槽区按
    (sizes × elem_bytes) 字节前缀和紧密排布，组宽可以不同（交织型
    W13=2W、down=W；scale 组 Sg 与权重组 Wg 独立）。

    加权分区模式（``weighted``）：块领 ``_derive_assign`` 直出五元组（按 etc 每紧
    凑 peer 数据量比例分配的连续行段——激活条件（host 侧）= 共享批形态
    且 R>1 且 nblk >= 紧凑 peer 数（每 peer 至少一块，spare >= 0 是
    ``_derive_assign`` 配额的输入不变量）；etc 全表读走整块 MTE2 装载 +
    UB 读（与 ``_dualplane_stats`` 同款读法——原逐槽串行 GM 标量读是
    kernel 头 WQE 发射路径上的临界段，整表装载后 derive 段板测
    ~102µs → ~6µs）；双平面形态恒关（行内字节配比分流与块分区同为分
    配机制，并存使行写者归属交叠））。多块共伺一个
    peer 的到达证明为
    本地块完成标志 + 首块聚合（对端 per-sender flag 口径不变）。激活条
    件（host 侧）= 共享批形态且 R>1——kernel 侧不再重复形态守卫。

    双平面模式（``dualplane``）：共享 Clos 主平面 + per-pair mesh 第二
    平面并存（与加权分区互斥，host 侧守卫）。per-pair mesh 预算 = 等
    完成时间模型（``_dualplane_stats`` 全局统计 + min-clamp——与 reduce
    侧配比层同式）的纯函数：扫描序累计字节对照预算，行超界处行内分流
    （mesh 前缀 + 共享面后缀，同一行两 WQE 写不相交字节段——不改行序
    与字节内容，仅改承载平面）；预算是 etc 的纯函数（无运行期时序依
    赖）。收尾双 flag：两平面各发 FINAL 盖帽 + 批口径 drain_cover，
    接收侧两槽（+0 Clos / +4 mesh）各自自旋到达。
    """

    def __init__(
        self,
        rank_size,
        epn,
        sizes,
        elem_bytes,
        ngroups,
        nblk,
        per_block,
        weighted,
        pair_form,
        dualplane,
        mesh_link_rate,
        clos_link_rate,
    ):
        self._r = int(rank_size)
        # epn 占位值：运行期在 ``__call__`` 内从 ``gm_etc.shape[1]`` 重绑
        self._epn = int(epn)
        # 固定 6 槽，缺省槽用末组占位、不推送
        self._sizes = tuple(int(s) for s in sizes)
        self._elem_bytes = tuple(int(b) for b in elem_bytes)
        self._ngroups = int(ngroups)
        # 逐组一行字节数
        self._row_bytes = tuple(s * b for s, b in zip(self._sizes, self._elem_bytes))
        # 组起始行的 epn 无关前缀（字节单位）：运行期组基行 =
        # ``grp_num[g] * epn // row_bytes[g]``（与 host ``group_row_offsets``
        # 同式——整除性由 host 视图创建时校验）
        grp_num = []
        base = 0
        for g in range(_MAX_GROUPS):
            grp_num.append(base)
            base += self._row_bytes[g] * ROWS_PER_EXPERT
        self._grp_num = tuple(grp_num)
        # 每有效槽一行的全组总字节（双平面预算模型的行单位）
        self._row_total_bytes = int(sum(self._row_bytes[: self._ngroups]))
        self._nblk = int(nblk)
        self._per_block = int(per_block)
        self._weighted = bool(weighted)
        # 连接形态编译期位（进编译键）：False = 共享单连接多 jetty 批路径；
        # True = per-pair 连接批路径（fullmesh-only 拓扑自动降级形态）
        self._pair_form = bool(pair_form)
        # 双平面推送编译期位（进编译键）：共享 Clos 主平面 + per-pair mesh
        # 第二平面并存——per-pair mesh 预算 = 等完成时间模型（etc 纯函数）
        # + 扫描序累计对照，超界行行内分流（不改行序/字节内容，仅改承载
        # 平面）
        self._dualplane = bool(dualplane)
        # r_mesh:r_clos 链路速率对（预算模型输入：T* = v/(h·r_m + r_c)）
        self._mesh_link_rate = int(mesh_link_rate)
        self._clos_link_rate = int(clos_link_rate)

    def __call__(
        self,
        k0,
        k1,
        k2,
        k3,
        k4,
        k5,
        gm_etc,
        gm_epoch,
        ctx,
    ):
        """推送 kernel 入口（ctx 为 u8 上下文视图张量）。

        ctx 以 u8 张量传入（非 StructRef）——launch 操作数全 tensor 使
        c-exchange 快路径可用（struct 操作数走 invoke_provider_call 慢
        路径）。字段按 ``ctx_load_view`` 偏移标量读，数值与 StructRef
        字段访问同源。

        性能原理与效果：StructRef 操作数使每次 launch 走
        invoke_provider_call 慢路径（结构体 marshaling + 慢路由）；改传
        同一字节的 u8 张量后操作数全为 tensor，launch 走 c-exchange
        快路径（参数直拷不经结构体封装）。实测单次 launch 263→124µs
        （每拍 prefetch/reduce 各一次 launch，host 稳态链直接受益）。
        """
        world_size = self._r
        # 真实组在前、pad 槽在后
        reals = (k0, k1, k2, k3, k4, k5)
        # epn 为运行期值（gm_etc 形状 [R, epn] 的第 1 维）——构造期值仅为
        # 占位；此处重绑后，全部 @jit 辅助方法按运行期 epn trace。组起始
        # 行随 epn 缩放（grp_num 前缀 × epn ÷ 组行宽——与 host
        # ``group_row_offsets`` 同式，整除性由 host 视图创建时校验）
        self._epn = gm_etc.shape[1]
        epn64 = dtypes.int64(self._epn)
        self._group_rows = tuple(
            (dtypes.int64(self._grp_num[g]) * epn64) // dtypes.int64(self._row_bytes[g])
            for g in range(_MAX_GROUPS)
        )
        # rank 从 ctx 读，不进编译键。三态类型分流（值同、类型按用途）：
        # int64 用于行号/块号等索引算术（与循环变量同型）；int32 用于
        # UB 表槽写与 int32 比较（ub_etc/ub_row 等窄型存储）；uint64
        # 用于地址/位打包算术（基址 + rank×stride、SQE word 位域）
        my_rank_u64, ws_addr, urma_conn, mesh_table = ctx_load_view(ctx)
        my_rank = dtypes.int64(my_rank_u64)
        my_rank_i32 = dtypes.int32(my_rank_u64)
        epoch_addr = tensor_address(gm_epoch)
        push_base = dtypes.uint64(HEAP_BASE + prefetch_weight_off())

        blk = dtypes.int64(get_block_idx())
        if blk == (dtypes.int64(0)):
            epoch_slot_advance_addr(ws_addr, gm_epoch)
        n_rem = dtypes.int64(world_size - 1)
        # 扫描缓冲按 _MAX_EPN 容量静态分配（UB 分配须编译期尺寸），
        # 运行期经 ``_scan_peer`` 的动态 tile 收窄到实际 epn
        ub_etc = make_ub_scan(_MAX_EPN)
        ub_row = make_ub_scan(_MAX_EPN)
        if const_expr(self._dualplane):
            # 双平面推送形态（host 保证与加权分区互斥）：共享 Clos 主
            # 平面 + per-pair mesh 第二平面并存。主平面 kernel 级一次
            # open + pack（block i 独占 jetty i）；第二平面 kernel 级装
            # mesh pack 表，块内逐 peer「开-推-写回」（per-pair 连接行级
            # 生命周期——每 peer 的 head 生命周期不跨 peer）。
            jq, head, cq_tail, sq_tail = urma_ctx_open_addr(urma_conn)
            pack_table = make_urma_pack_table()
            mesh_pack_table = make_urma_pack_table()
            # 构造期打包表整表装载（MTE2 + 管同步——值与逐 peer
            # 指针追逐形态逐位同源）
            _load_pack_table_ub(pack_table, ws_addr, world_size, 0)
            _load_pack_table_ub(mesh_pack_table, ws_addr, world_size, 1)
            vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
            vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
            wqe_rb = make_wqe_rb()
            v_total, h_active = self._dualplane_stats(
                gm_etc, my_rank, my_rank_i32, mesh_pack_table
            )
            for peer_slot in range_constexpr(self._per_block):
                peer_id = blk + dtypes.int64(peer_slot * self._nblk)
                if peer_id < n_rem:
                    # 无 mesh 连接的 peer（本机化后跨机行常态零值）恒共享
                    # 面——双平面分流只对有连接 peer 激活；纯共享面路径与
                    # 单平面批形态同款（mesh 发射/收尾/flag 自旋整体不触
                    # 达，零行连接不解引用）
                    peer_chk = (
                        peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
                    )
                    if dtypes.uint64(mesh_pack_table[peer_chk, 0]) != dtypes.uint64(0):
                        head, cq_tail, sq_tail = self._push_one_urma_batch_dual(
                            ws_addr,
                            mesh_table,
                            gm_etc,
                            ub_etc,
                            ub_row,
                            my_rank,
                            my_rank_i32,
                            my_rank_u64,
                            epoch_addr,
                            push_base,
                            reals,
                            peer_id,
                            blk,
                            jq,
                            pack_table,
                            mesh_pack_table,
                            wqe_rb,
                            head,
                            cq_tail,
                            sq_tail,
                            v_total,
                            h_active,
                        )
                    else:
                        head, cq_tail, sq_tail = self._push_one_urma_batch(
                            ws_addr,
                            gm_etc,
                            ub_etc,
                            ub_row,
                            my_rank,
                            my_rank_i32,
                            my_rank_u64,
                            epoch_addr,
                            push_base,
                            reals,
                            peer_id,
                            blk,
                            jq,
                            pack_table,
                            wqe_rb,
                            head,
                            cq_tail,
                            sq_tail,
                        )
            # 主平面 head GM 写回（跨 kernel 的 urma_ctx_open 续读依赖）
            cannbotdsl.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
        elif const_expr(self._weighted):
            # 加权分区（共享单连接批形态——host 侧激活条件即共享形态且
            # R>1）：块归属由 kernel 侧直出（``_derive_assign``——同 etc
            # 纯函数），host assignment 层（~34 个小 op + 一次 .tolist()
            # D2H 同步）不进调用路径；分派与消费保持在同一 const_expr
            # 分支（赋值不跨分支逃逸）
            peer_id, seg_begin, seg_end, first_blk, peer_blks = self._derive_assign(
                gm_etc, blk, my_rank, my_rank_i32, n_rem
            )
            jq, head, cq_tail, sq_tail = urma_ctx_open_addr(urma_conn)
            pack_table = make_urma_pack_table()
            _load_pack_table_ub(pack_table, ws_addr, world_size, 0)
            vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
            vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
            wqe_rb = make_wqe_rb()
            head, cq_tail, sq_tail = self._push_one_urma_weighted(
                ws_addr,
                gm_etc,
                ub_etc,
                ub_row,
                my_rank,
                my_rank_i32,
                my_rank_u64,
                epoch_addr,
                push_base,
                reals,
                peer_id,
                seg_begin,
                seg_end,
                first_blk,
                peer_blks,
                blk,
                jq,
                pack_table,
                wqe_rb,
                head,
                cq_tail,
                sq_tail,
            )
            # 批形态 head GM 写回——跨 kernel 的 urma_ctx_open 续读依赖
            cannbotdsl.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
        elif const_expr(world_size > 1):
            if const_expr(not self._pair_form):
                # 共享单连接批形态：kernel 级一次 open + pack，head/游标
                # 跨 peer 累积（urma_ctx_open 的 block i 独占 jetty i）。
                # 赋值与消费保持在同一 const_expr 分支（前端不接受跨分支
                # 变量逃逸——FE201：jq/pack_table 在本分支解包，消费循环
                # 必须同分支展开）。
                jq, head, cq_tail, sq_tail = urma_ctx_open_addr(urma_conn)
                pack_table = make_urma_pack_table()
                _load_pack_table_ub(pack_table, ws_addr, world_size, 0)
                vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
                vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
                wqe_rb = make_wqe_rb()
                for peer_slot in range_constexpr(self._per_block):
                    peer_id = blk + dtypes.int64(peer_slot * self._nblk)
                    if peer_id < n_rem:
                        head, cq_tail, sq_tail = self._push_one_urma_batch(
                            ws_addr,
                            gm_etc,
                            ub_etc,
                            ub_row,
                            my_rank,
                            my_rank_i32,
                            my_rank_u64,
                            epoch_addr,
                            push_base,
                            reals,
                            peer_id,
                            blk,
                            jq,
                            pack_table,
                            wqe_rb,
                            head,
                            cq_tail,
                            sq_tail,
                        )
                # 批形态 head GM 写回——fill/submit 不落 head，跨 kernel
                # 的 urma_ctx_open 续读 head 依赖该写回（head 为 uint64，
                # 直传——head 指针存储型 u32 强转会被前端类型拒绝）
                cannbotdsl.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
            else:
                # per-pair 连接形态：mesh pack 表一次装载，块内逐 peer
                # 「开-推-写回」（urma_mesh_open_addr——每 peer 一条单 peer 连
                # 接，本 block 独占其 jetty）
                mesh_pack_table = make_urma_pack_table()
                _load_pack_table_ub(mesh_pack_table, ws_addr, world_size, 1)
                vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
                vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
                wqe_rb = make_wqe_rb()
                for peer_slot in range_constexpr(self._per_block):
                    peer_id = blk + dtypes.int64(peer_slot * self._nblk)
                    if peer_id < n_rem:
                        self._push_one_urma_pair(
                            ws_addr,
                            mesh_table,
                            gm_etc,
                            ub_etc,
                            ub_row,
                            my_rank,
                            my_rank_i32,
                            my_rank_u64,
                            epoch_addr,
                            push_base,
                            reals,
                            peer_id,
                            mesh_pack_table,
                            wqe_rb,
                        )
        # world_size == 1：无 peer 可推（宿主侧单 rank 早退路径不发射）

    @jit
    def _push_one_urma_batch(
        self,
        ws_addr,
        gm_etc,
        ub_etc,
        ub_row,
        my_rank,
        my_rank_i32,
        my_rank_u64,
        epoch_addr,
        push_base,
        reals,
        peer_id,
        blk,
        jq,
        pack_table,
        wqe_rb,
        head,
        cq_tail,
        sq_tail,
    ):
        """向单个 peer 批量推送本 block 分管的行（共享单连接批形态）。

        jetty/游标由调用方 kernel 级 ``urma_ctx_open`` 传入（head 跨 peer
        累积）；行/组 WQE 全部 INNER，每 ``DOORBELL_EVERY`` 笔只敲
        doorbell 不 drain（SQ 将满时 ``urma_ensure_space`` 提前封批
        回收）；末尾 epoch flag 笔取 FINAL（Strong+compOrder+fence+CQE
        ——其 CQE 蕴含本批全部前序 Relax WQE 已完成，payload→flag 保序
        由 Strong 盖帽语义承担），单次 flush + 批口径 drain；接收侧
        ``spin_u32_ge`` 口径不变。返回推进后的 (head, cq_tail,
        sq_tail) 供调用方跨 peer 续用。

        """
        epn, ngroups = self._epn, self._ngroups
        row_bytes = self._row_bytes
        epn64 = dtypes.int64(epn)
        peer = peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
        ub_epoch = make_ub_epoch()
        mem_copy(ub_epoch, _gm_view(epoch_addr, 1, dtypes.uint32))
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        epoch = dtypes.uint32(ub_epoch[dtypes.int64(0)])
        self._scan_peer(gm_etc, peer, ub_etc, ub_row, my_rank_i32)

        batched = dtypes.int64(0)
        for i in cannbotdsl.range(dtypes.int64(0), epn64, dtypes.int64(1)):
            row = dtypes.int64(ub_row[dtypes.int64(0), i])
            if row >= dtypes.int64(0):
                slot_row = epn64 + i
                for g in range_constexpr(_MAX_GROUPS):
                    if g < ngroups:
                        dst = self._group_rows[g] + slot_row
                        remote_off = push_base + dtypes.uint64(dst) * dtypes.uint64(
                            row_bytes[g]
                        )
                        src_addr = tensor_address(reals[g]) + dtypes.uint64(
                            row
                        ) * dtypes.uint64(row_bytes[g])
                        head, cq_tail, sq_tail, batched = urma_fill_write_row(
                            wqe_rb,
                            pack_table,
                            peer,
                            remote_off,
                            src_addr,
                            row_bytes[g],
                            head,
                            jq,
                            batched,
                            cq_tail,
                            sq_tail,
                            URMA_MAX_WRITE_BYTES,
                        )
        # 末尾 epoch flag：天然批覆盖笔（FINAL，含 CQE）——单次 flush +
        # 批覆盖 drain 的强序口径
        wqe = wqe_rb.next_write()
        slot_head = head
        head = urma_fill_write(
            wqe,
            pack_table,
            peer,
            my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
            epoch_addr,
            _EPOCH_FLAG_BYTES,
            head,
            jq,
            URMA_FLAG_FINAL,
        )
        urma_submit(jq, wqe, slot_head)
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        spin_u32_ge_ws(
            ws_addr,
            dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
            epoch,
        )
        return head, cq_tail, sq_tail

    @jit
    def _push_one_urma_batch_dual(
        self,
        ws_addr,
        mesh_table,
        gm_etc,
        ub_etc,
        ub_row,
        my_rank,
        my_rank_i32,
        my_rank_u64,
        epoch_addr,
        push_base,
        reals,
        peer_id,
        blk,
        jq,
        pack_table,
        mesh_pack_table,
        wqe_rb,
        head,
        cq_tail,
        sq_tail,
        v_total,
        h_active,
    ):
        """向单个 peer 双平面推送本 block 分管的行（共享 Clos 主平面 +
        per-pair mesh 第二平面）。

        per-pair mesh 预算 = 等完成时间模型（与 reduce 侧配比层同式）：
        ``v_total`` 出向总量按 ``h_active`` 条 mesh 独立链 + Clos 共享管
        道均分完成时间——本 pair mesh 字节 = min(V_p, r_m·v_total//(h·r_m
        + r_c))（肥 pair clamp 自身流量；本 peer 无 mesh 连接或零出向恒共
        享面）。预算与扫描序累计均为 etc 纯函数（不依赖运行期负载/时序）；
        累计超界的行做行内分流：mesh 前缀 + 共享面后缀写同一行不相交字节
        段（分流点 32B 向下对齐），平面承载不影响行序与字节内容。收尾双
        flag：两平面各发 FINAL 盖帽（含 CQE——其 CQE 蕴含本批全部前序
        Relax WQE 已完成）+ 单次 flush + 批口径 drain_cover；接收侧两槽
        （+0 Clos / +4 mesh）各自自旋——两平面 payload 各自落地的到达证
        明。返回推进后的 (head, cq_tail, sq_tail)（主平面跨 peer 续用；
        第二平面 per-peer 行级生命周期，head 已在 GM 写回）。
        """
        epn, ngroups = self._epn, self._ngroups
        row_bytes = self._row_bytes
        epn64 = dtypes.int64(epn)
        peer = peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
        ub_epoch = make_ub_epoch()
        mem_copy(ub_epoch, _gm_view(epoch_addr, 1, dtypes.uint32))
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        epoch = dtypes.uint32(ub_epoch[dtypes.int64(0)])
        self._scan_peer(gm_etc, peer, ub_etc, ub_row, my_rank_i32)

        # 第二平面 per-peer 连接（本 block 独占其 jetty）——行级生命周期
        jq_mesh, head_mesh, cq_mesh, sq_mesh = urma_mesh_open_addr(mesh_table, peer)
        head_mesh_open = head_mesh

        # per-pair mesh 预算（等完成时间模型）：V_p = 本 peer 有效槽数 ×
        # 全组行字节；cap = r_m·v_total//(h·r_m + r_c)。本 peer 无 mesh 连
        # 接强制共享面（与全局统计的 h 口径一致——无连接 peer 不占链数）
        n_p = dtypes.int64(0)
        for i in cannbotdsl.range(dtypes.int64(0), epn64, dtypes.int64(1)):
            if dtypes.int64(ub_row[dtypes.int64(0), i]) >= dtypes.int64(0):
                n_p = n_p + dtypes.int64(1)
        v_pair = dtypes.uint64(n_p) * dtypes.uint64(self._row_total_bytes)
        mesh_budget = dtypes.uint64(0)
        if v_total > dtypes.int64(0) and h_active > dtypes.int64(0):
            cap = (
                dtypes.uint64(self._mesh_link_rate)
                * dtypes.uint64(v_total)
                // (
                    dtypes.uint64(
                        h_active * self._mesh_link_rate + self._clos_link_rate
                    )
                )
            )
            if v_pair < cap:
                mesh_budget = v_pair
            else:
                mesh_budget = cap
        if dtypes.uint64(mesh_pack_table[peer, 0]) == dtypes.uint64(0):
            mesh_budget = dtypes.uint64(0)

        batched = dtypes.int64(0)
        batched_mesh = dtypes.int64(0)
        mesh_bytes = dtypes.uint64(0)
        for g in range_constexpr(_MAX_GROUPS):
            if g < ngroups:
                for i in cannbotdsl.range(dtypes.int64(0), epn64, dtypes.int64(1)):
                    row = dtypes.int64(ub_row[dtypes.int64(0), i])
                    if row >= dtypes.int64(0):
                        slot_row = epn64 + i
                        dst = self._group_rows[g] + slot_row
                        remote_off = push_base + dtypes.uint64(dst) * dtypes.uint64(
                            row_bytes[g]
                        )
                        src_addr = tensor_address(reals[g]) + dtypes.uint64(
                            row
                        ) * dtypes.uint64(row_bytes[g])
                        row_b = dtypes.uint64(row_bytes[g])
                        # 行内 mesh 前缀：预算剩余与行宽取小，32B 向下对齐
                        # （残余不足 32B 整行共享面——免零碎 WQE）
                        mesh_part = dtypes.uint64(0)
                        if mesh_bytes < mesh_budget:
                            mesh_part = mesh_budget - mesh_bytes
                            if mesh_part > row_b:
                                mesh_part = row_b
                            mesh_part = (
                                mesh_part
                                // dtypes.uint64(_SPLIT_ALIGN)
                                * dtypes.uint64(_SPLIT_ALIGN)
                            )
                        mesh_bytes = mesh_bytes + mesh_part
                        if mesh_part > dtypes.uint64(0):
                            (
                                head_mesh,
                                cq_mesh,
                                sq_mesh,
                                batched_mesh,
                            ) = self._fill_write_range(
                                wqe_rb,
                                mesh_pack_table,
                                peer,
                                remote_off,
                                src_addr,
                                mesh_part,
                                head_mesh,
                                jq_mesh,
                                batched_mesh,
                                cq_mesh,
                                sq_mesh,
                            )
                        if row_b > mesh_part:
                            head, cq_tail, sq_tail, batched = self._fill_write_range(
                                wqe_rb,
                                pack_table,
                                peer,
                                remote_off + mesh_part,
                                src_addr + mesh_part,
                                row_b - mesh_part,
                                head,
                                jq,
                                batched,
                                cq_tail,
                                sq_tail,
                            )
        # mesh 面数据 WQE 提前发布（doorbell）——head 推进即有本平面载荷
        # 笔；不发布则引擎要等收尾段 mesh FINAL 的 flush 才见到 WQE（door
        # bell 是引擎消费界），clos 回收期 mesh 引擎空转、两平面退化为串
        # 行（MV0.2 实测 1.63ms = 0.58+0.58+0.46 与串行模型逐位吻合）。
        # FINAL 盖帽仍按批口径在其后提交——SQ 序保证盖帽晚于全部载荷笔
        if head_mesh != head_mesh_open:
            urma_flush(jq_mesh[_JQ_JETTY], head_mesh)
        # 主平面收尾 epoch flag（+0 槽）：FINAL 盖帽含 CQE——单次 flush +
        # 批口径 drain_cover 回收
        wqe = wqe_rb.next_write()
        slot_head = head
        head = urma_fill_write(
            wqe,
            pack_table,
            peer,
            my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
            epoch_addr,
            _EPOCH_FLAG_BYTES,
            head,
            jq,
            URMA_FLAG_FINAL,
        )
        urma_submit(jq, wqe, slot_head)
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        # 第二平面收尾 epoch flag（+4 槽）：本平面 SQ 的 FINAL 盖帽 + 批
        # 口径回收 + head GM 写回（per-pair 连接行级生命周期）
        wqe = wqe_rb.next_write()
        slot_head = head_mesh
        head_mesh = urma_fill_write(
            wqe,
            mesh_pack_table,
            peer,
            my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE)
            + dtypes.uint64(URMA_MESH_FLAG_OFF),
            epoch_addr,
            _EPOCH_FLAG_BYTES,
            head_mesh,
            jq_mesh,
            URMA_FLAG_FINAL,
        )
        urma_submit(jq_mesh, wqe, slot_head)
        urma_flush(jq_mesh[_JQ_JETTY], head_mesh)
        cq_mesh, sq_mesh = urma_drain_cover(jq_mesh, head_mesh, cq_mesh, sq_mesh)
        cannbotdsl.scalar.vec_store_bypass(jq_mesh[_JQ_HEAD_T].ptr(0), head_mesh)
        # 接收侧：两槽均达标（两平面 payload 各自落地的到达证明）
        spin_u32_ge_ws(
            ws_addr,
            dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
            epoch,
        )
        spin_u32_ge_ws(
            ws_addr,
            dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE)
            + dtypes.uint64(URMA_MESH_FLAG_OFF),
            epoch,
        )
        return head, cq_tail, sq_tail

    @jit
    def _dualplane_stats(self, gm_etc, my_rank, my_rank_i32, mesh_pack_table):
        """双平面配比全局统计：``(v_total, h_active)``（每 block 冗余同算）。

        ``v_total`` = 本 rank 出向总字节（etc 全表扫描——每 peer 行落在
        本 rank 专家区间的槽数 × 全组行字节，与 ``_scan_peer`` 判据逐位
        同源）；``h_active`` = 出向非零且有 mesh 连接的 peer 数（mesh 第
        二平面独立链数——无连接 peer 不占链）。两者均为 etc 的纯函数
        （同 etc 同统计，无运行期时序依赖）。

        etc 全表按行整块 ``mem_copy`` 进 UB 表后从 UB 标量读计数（与
        ``_scan_peer`` 的行装载同款 MTE2→同步形态）：逐槽 ``load_bypass``
        GM 标量读是 R×epn 次串行访存（8P/16P 形态均 384 次），全部
        落在 kernel 头的 WQE 发射路径上；整表 4KB 内一次装载把该段
        压缩为 R 笔 MTE2 行拷贝 + UB 读计数。读法变化不改变任何被
        读值与统计算术（``v_total``/``h_active`` 逐位同值）。
        """
        epn = self._epn
        lo_e = my_rank_i32 * dtypes.int32(epn)
        hi_e = lo_e + dtypes.int32(epn)
        row_total = dtypes.int64(self._row_total_bytes)
        # 行表容量按编译期 rank 域取（ceil(MAX_E/R) ≥ 任意运行期 epn；
        # 行距按容量 32B 对齐补齐），运行期动态 tile 收窄到实际 epn 列
        ub_etc_rows = make_ub_scan_rows(self._r, _etc_row_capacity(self._r))
        stats_tiler = make_tiler((1, epn), alignment=(1, 1))
        for p in range_constexpr(self._r):
            mem_copy(
                tile_slice(ub_etc_rows, stats_tiler, (p, 0)),
                tile_slice(gm_etc, stats_tiler, (p, 0)),
            )
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        v_total = dtypes.int64(0)
        h_active = dtypes.int64(0)
        for p in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(self._r), dtypes.int64(1)
        ):
            if p != my_rank:
                cnt = dtypes.int64(0)
                for e in cannbotdsl.range(
                    dtypes.int64(0), dtypes.int64(epn), dtypes.int64(1)
                ):
                    expert = dtypes.int32(ub_etc_rows[dtypes.int64(p), dtypes.int64(e)])
                    if expert >= lo_e and expert < hi_e:
                        cnt = cnt + dtypes.int64(1)
                if cnt > dtypes.int64(0):
                    v_total = v_total + cnt * row_total
                    if dtypes.uint64(mesh_pack_table[p, 0]) != dtypes.uint64(0):
                        h_active = h_active + dtypes.int64(1)
        return v_total, h_active

    @jit
    def _fill_write_range(
        self,
        wqe_rb,
        pack_table,
        peer,
        remote_off,
        src_addr,
        nbytes,
        head,
        jq,
        batched,
        cq_tail,
        sq_tail,
    ):
        """发射行内一段字节区间（``nbytes`` 运行期值——动态切片）。

        与 ``urma_fill_write_row`` 的差异：``nbytes`` 为运行期值（双平面
        行内分流点在预算边界，非编译期常量），超 ``URMA_MAX_WRITE_BYTES``
        的切片循环改运行期 while；每片走 fill + submit + DOORBELL_EVERY
        档 doorbell + ensure_space 流控（与行级路径同款，全部 INNER——
        批末 FINAL 盖帽的 Strong 语义覆盖前序 Relax WQE）。返回
        (head, cq_tail, sq_tail, batched)。
        """
        pos = dtypes.uint64(0)
        remaining = dtypes.uint64(nbytes)
        limit = dtypes.uint64(URMA_MAX_WRITE_BYTES)
        while remaining > dtypes.uint64(0):
            chunk = remaining
            if chunk > limit:
                chunk = limit
            wqe = wqe_rb.next_write()
            slot_head = head
            head = urma_fill_write(
                wqe,
                pack_table,
                peer,
                remote_off + pos,
                src_addr + pos,
                chunk,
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
            pos = pos + chunk
            remaining = remaining - chunk
        return head, cq_tail, sq_tail, batched

    @jit
    def _push_one_urma_weighted(
        self,
        ws_addr,
        gm_etc,
        ub_etc,
        ub_row,
        my_rank,
        my_rank_i32,
        my_rank_u64,
        epoch_addr,
        push_base,
        reals,
        peer_id,
        seg_begin,
        seg_end,
        first_blk,
        peer_blks,
        blk,
        jq,
        pack_table,
        wqe_rb,
        head,
        cq_tail,
        sq_tail,
    ):
        """向单个 peer 推送本块领得的连续有效行段（加权分区批形态）。

        与 ``_push_one_urma_batch`` 的差异：本块只推 ``_derive_assign`` 分派的
        行段（段边界是 etc 的纯函数，段并集恰覆盖该 peer 全部有效槽一次，
        行单写者）；行/组 WQE 全 INNER + DOORBELL_EVERY 档 doorbell +
        ``urma_ensure_space`` 流控同款。多块共伺一个 peer 时每块以 NOP
        盖帽（FINAL 头，单 CQE 覆盖本块全部前序 Relax WQE——CQE 即数据
        到达）+ 批口径 drain 证明本块行落地，再写本地块完成标志（block
        号槽）；peer 块区间首块等齐本 peer 全部块标志后写对端 per-sender
        flag（FINAL WQE + 盖帽 drain）并等对端回执。单块独伺 peer 时该链
        自写标志自旋即过，与批形态原口径一致。返回推进后的 (head,
        cq_tail, sq_tail) 供调用方写回。

        """
        epn, ngroups = self._epn, self._ngroups
        row_bytes = self._row_bytes
        epn64 = dtypes.int64(epn)
        peer = peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
        ub_epoch = make_ub_epoch()
        mem_copy(ub_epoch, _gm_view(epoch_addr, 1, dtypes.uint32))
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        epoch = dtypes.uint32(ub_epoch[dtypes.int64(0)])
        self._scan_peer(gm_etc, peer, ub_etc, ub_row, my_rank_i32)

        batched = dtypes.int64(0)
        for i in cannbotdsl.range(seg_begin, seg_end, dtypes.int64(1)):
            row = dtypes.int64(ub_row[dtypes.int64(0), i])
            if row >= dtypes.int64(0):
                slot_row = epn64 + i
                for g in range_constexpr(_MAX_GROUPS):
                    if g < ngroups:
                        dst = self._group_rows[g] + slot_row
                        remote_off = push_base + dtypes.uint64(dst) * dtypes.uint64(
                            row_bytes[g]
                        )
                        src_addr = tensor_address(reals[g]) + dtypes.uint64(
                            row
                        ) * dtypes.uint64(row_bytes[g])
                        head, cq_tail, sq_tail, batched = urma_fill_write_row(
                            wqe_rb,
                            pack_table,
                            peer,
                            remote_off,
                            src_addr,
                            row_bytes[g],
                            head,
                            jq,
                            batched,
                            cq_tail,
                            sq_tail,
                            URMA_MAX_WRITE_BYTES,
                        )
        # 本块批收尾：NOP 盖帽（FINAL 头单 CQE 覆盖本块前序）+ flush + 批
        # 口径 drain——drain 返回即本块全部行已落地对端
        head = urma_cover_nop(jq, wqe_rb.next_write(), head)
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        # 本地块完成标志（drain 已证数据落地；标志值为 epoch 快照）
        flag_addr = dtypes.uint64(ws_addr) + (
            dtypes.uint64(PREFETCH_BLOCK_FLAGS_OFF)
            + dtypes.uint64(blk) * dtypes.uint64(4)
        )
        mem_copy(_gm_view(flag_addr, 1, dtypes.uint32), ub_epoch)
        if blk == first_blk:
            for b in cannbotdsl.range(
                first_blk, first_blk + peer_blks, dtypes.int64(1)
            ):
                spin_u32_ge_ws(
                    ws_addr,
                    PREFETCH_BLOCK_FLAGS_OFF + dtypes.uint64(b) * dtypes.uint64(4),
                    epoch,
                )
            # 对端 per-sender flag（FINAL WQE）+ 盖帽 drain + 等对端回执
            wqe = wqe_rb.next_write()
            slot_head = head
            head = urma_fill_write(
                wqe,
                pack_table,
                peer,
                my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
                epoch_addr,
                _EPOCH_FLAG_BYTES,
                head,
                jq,
                URMA_FLAG_FINAL,
            )
            urma_submit(jq, wqe, slot_head)
            urma_flush(jq[_JQ_JETTY], head)
            cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
            # 对端回执验证：本轮 epoch（kernel 返回即本轮数据到达证明）
            spin_u32_ge_ws(
                ws_addr,
                dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
                epoch,
            )
        return head, cq_tail, sq_tail

    @jit
    def _push_one_urma_pair(
        self,
        ws_addr,
        mesh_table,
        gm_etc,
        ub_etc,
        ub_row,
        my_rank,
        my_rank_i32,
        my_rank_u64,
        epoch_addr,
        push_base,
        reals,
        peer_id,
        mesh_pack_table,
        wqe_rb,
    ):
        """向单个 peer 批量推送本 block 分管的行（per-pair 连接形态）。

        与 ``_push_one_urma_batch`` 的差异：连接按 peer 解析（``urma_mesh_
        open``——每 peer 一条单 peer 连接，本 block 独占其 jetty），head/
        游标按连接独立、本函数内开-推-写回；行 WQE 批协议（fill/submit/
        doorbell 档 + 行内切片 + ensure_space 流控）与共享形态同款；末尾
        epoch flag 笔取 FINAL（批覆盖收尾），单次 flush + 批口径 drain +
        head 写回 GM（跨 kernel 的 urma_mesh_open_addr 续读依赖）。接收侧
        ``spin_u32_ge`` 口径不变。
        """
        epn, ngroups = self._epn, self._ngroups
        row_bytes = self._row_bytes
        epn64 = dtypes.int64(epn)
        peer = peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
        ub_epoch = make_ub_epoch()
        mem_copy(ub_epoch, _gm_view(epoch_addr, 1, dtypes.uint32))
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        epoch = dtypes.uint32(ub_epoch[dtypes.int64(0)])
        self._scan_peer(gm_etc, peer, ub_etc, ub_row, my_rank_i32)

        jq, head, cq_tail, sq_tail = urma_mesh_open_addr(mesh_table, peer)
        batched = dtypes.int64(0)
        for i in cannbotdsl.range(dtypes.int64(0), epn64, dtypes.int64(1)):
            row = dtypes.int64(ub_row[dtypes.int64(0), i])
            if row >= dtypes.int64(0):
                slot_row = epn64 + i
                for g in range_constexpr(_MAX_GROUPS):
                    if g < ngroups:
                        dst = self._group_rows[g] + slot_row
                        remote_off = push_base + dtypes.uint64(dst) * dtypes.uint64(
                            row_bytes[g]
                        )
                        src_addr = tensor_address(reals[g]) + dtypes.uint64(
                            row
                        ) * dtypes.uint64(row_bytes[g])
                        head, cq_tail, sq_tail, batched = urma_fill_write_row(
                            wqe_rb,
                            mesh_pack_table,
                            peer,
                            remote_off,
                            src_addr,
                            row_bytes[g],
                            head,
                            jq,
                            batched,
                            cq_tail,
                            sq_tail,
                            URMA_MAX_WRITE_BYTES,
                        )
        # 末尾 epoch flag（FINAL 批覆盖笔）+ flush + 批口径 drain + head
        # 写回 GM
        wqe = wqe_rb.next_write()
        slot_head = head
        head = urma_fill_write(
            wqe,
            mesh_pack_table,
            peer,
            my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
            epoch_addr,
            _EPOCH_FLAG_BYTES,
            head,
            jq,
            URMA_FLAG_FINAL,
        )
        urma_submit(jq, wqe, slot_head)
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        cannbotdsl.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
        spin_u32_ge_ws(
            ws_addr,
            dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
            epoch,
        )

    @jit
    def _derive_assign(self, gm_etc, blk, my_rank, my_rank_i32, n_rem):
        """本块加权分派五元组（紧凑 peer / 段界 / 块区间首块 / 块数）。

        host assignment 层的 kernel 侧直出（三步全在本方法内，纯确定性
        函数——同 etc 同结果）：

        1. 每紧凑 peer 的有效槽数扫描（etc 行 × 本 rank 专家区间判定，
           与 ``_scan_peer`` 同谓词）；
        2. largest-remainder 配额（余数大者优先、同余数 peer 序小者优
           先——O(n_rem²) 秩计算免排序原语）；
        3. 本块段界（块区间前缀定位 → 有效序号段 → 行内位置扫描映射）。

        加权激活域保证 ``blocks >= n_rem``（每 peer 至少一块）。

        性能原理与效果：原 host 层实现（assignment 张量逐元素组装）为
        ~34 个 NPU 小 op（aten dispatch 链——语义多为零操作但每次付
        解析→分发→选核全链）+ 每次 plan 一次 ``.tolist()`` D2H 同步
        （板测 assignment 阶段 ~865µs/plan，tolist 把 host 链钉成全串
        行）。kernel 侧直出把该链整体移入 kernel（等价性：纯逻辑对拍
        27360 例五元组 + 41973 例位置映射逐位一致——覆盖全零行/单
        peer 全量/空段等边界档）。etc 全表按行整块 ``mem_copy`` 进
        UB 表后从 UB 读（与 ``_dualplane_stats`` 的整表装载同款读法）：
        原逐槽 ``load_bypass`` GM 标量读是两遍 R×epn 次串行访存（8P
        加权形态 336 笔/块），全部落在 kernel 头的 WQE 发射路径上——
        整表一次装载把该段压缩为 R 笔 MTE2 行拷贝 + UB 读（板测
        derive 段 ~102µs → ~6µs，e2e −82~98µs）。读法变化不改变任何
        被读值（五元组逐位同值）。
        """
        epn = self._epn
        lo_e = my_rank_i32 * dtypes.int32(epn)
        hi_e = lo_e + dtypes.int32(epn)
        # etc 全表按行整块 MTE2 进 UB 表（容量按编译期 rank 域取
        # ceil(MAX_E/R) ≥ 任意运行期 epn，行距按容量 32B 对齐补齐，运行
        # 期动态 tile 收窄到实际 epn 列——与 ``_dualplane_stats`` 的整表
        # 装载同款读法）
        ub_etc_rows = make_ub_scan_rows(self._r, _etc_row_capacity(self._r))
        etc_tiler = make_tiler((1, epn), alignment=(1, 1))
        for p in range_constexpr(self._r):
            mem_copy(
                tile_slice(ub_etc_rows, etc_tiler, (p, 0)),
                tile_slice(gm_etc, etc_tiler, (p, 0)),
            )
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        # 计数/余数/配额 UB：尺寸取编译期常量（make_ub_scan 同式——运行期
        # 标量不能进 make_layout 的 int()）
        n_ub = self._r - 1
        ub_cnt = make_ub_assign(n_ub)
        ub_rem = make_ub_assign(n_ub)
        ub_quota = make_ub_assign(n_ub)
        # —— ① 每紧凑 peer 有效槽数（紧凑序跳过本 rank）——
        for p in cannbotdsl.range(n_rem):
            peer = p if p < my_rank else p + dtypes.int64(1)
            cnt = dtypes.int64(0)
            for e in cannbotdsl.range(epn):
                expert = dtypes.int32(ub_etc_rows[dtypes.int64(peer), dtypes.int64(e)])
                if expert >= lo_e and expert < hi_e:
                    cnt = cnt + dtypes.int64(1)
            ub_cnt[p] = cnt
        # —— ② largest-remainder 配额（O(n_rem²) 秩，免排序）——
        blocks = dtypes.int64(self._nblk)
        spare = blocks - n_rem
        total = dtypes.int64(0)
        for p in cannbotdsl.range(n_rem):
            total = total + ub_cnt[p]
        per_rot = spare // n_rem
        rem_rot = spare % n_rem
        total_safe = total if total > dtypes.int64(0) else dtypes.int64(1)
        left = spare
        for p in cannbotdsl.range(n_rem):
            c_p = ub_cnt[p]
            ub_rem[p] = spare * c_p % total_safe
            q_rot = (
                dtypes.int64(1)
                + per_rot
                + (dtypes.int64(1) if p < rem_rot else dtypes.int64(0))
            )
            if total > dtypes.int64(0):
                ub_quota[p] = dtypes.int64(1) + spare * c_p // total_safe
                left = left - spare * c_p // total_safe
            else:
                ub_quota[p] = q_rot
        for p in cannbotdsl.range(n_rem):
            rank = dtypes.int64(0)
            for q in cannbotdsl.range(n_rem):
                if ub_rem[q] > ub_rem[p] or (ub_rem[q] == ub_rem[p] and q < p):
                    rank = rank + dtypes.int64(1)
            if total > dtypes.int64(0) and rank < left:
                ub_quota[p] = ub_quota[p] + dtypes.int64(1)
        # —— ③ 本块段界（前缀定位 → 有效序号段 → 行内位置映射）——
        first = dtypes.int64(0)
        p_mine = dtypes.int64(0)
        j_mine = dtypes.int64(0)
        k_mine = dtypes.int64(1)
        first_mine = dtypes.int64(0)
        for q in cannbotdsl.range(n_rem):
            k_q = ub_quota[q]
            hit = blk >= first and blk < first + k_q
            p_mine = q if hit else p_mine
            j_mine = (blk - first) if hit else j_mine
            k_mine = k_q if hit else k_mine
            first_mine = first if hit else first_mine
            first = first + k_q
        c_mine = ub_cnt[p_mine]
        v0 = j_mine * c_mine // k_mine
        v1 = (j_mine + dtypes.int64(1)) * c_mine // k_mine
        peer_row = p_mine if p_mine < my_rank else p_mine + dtypes.int64(1)
        seg_begin = dtypes.int64(epn)
        seg_end = dtypes.int64(epn)
        cnt = dtypes.int64(0)
        for e in cannbotdsl.range(epn):
            expert = dtypes.int32(ub_etc_rows[dtypes.int64(peer_row), dtypes.int64(e)])
            if expert >= lo_e and expert < hi_e:
                if cnt == v0:
                    seg_begin = e
                if v1 > v0 and cnt == v1 - dtypes.int64(1):
                    seg_end = e + dtypes.int64(1)
                cnt = cnt + dtypes.int64(1)
        if v1 == v0:
            seg_end = seg_begin
        return p_mine, seg_begin, seg_end, first_mine, k_mine

    @jit
    def _scan_peer(self, gm_etc, peer, ub_etc, ub_row, my_rank_i32):
        epn = self._epn
        # VL 按 int32 lane 数换算
        vl = (
            get_vf_len()
            * dtypes.int64(_BITS_PER_BYTE)
            // dtypes.int64(dtypes.int32.bits)
        )
        # 按 VL 分块，保持硬件循环
        n_chunks = (dtypes.int64(epn) + vl - 1) // vl
        lo_e = my_rank_i32 * dtypes.int32(epn)  # 本 rank 负责的专家区间 [lo, hi)
        hi_e = lo_e + dtypes.int32(epn)
        # 动态 tile（运行期 epn）：UB 侧为 _MAX_EPN 容量缓冲、GM 侧为
        # 实际 [R, epn] 行——alignment=1 允许任意 epn（含非 32B 倍数行宽）
        scan_tiler = make_tiler((1, epn), alignment=(1, 1))
        mem_copy(
            tile_slice(ub_etc, scan_tiler, (0, 0)),
            tile_slice(gm_etc, scan_tiler, (peer, 0)),
        )
        vec_sync_notify(PIPE.MTE2, PIPE.V, _SCAN_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.V, _SCAN_EVENT_ID)
        with vf(mode="simd"):
            minus_one = vdups(dtypes.int32(-1), dtypes.int32)
            remaining = mask_counter(epn)
            for chunk in cannbotdsl.range(n_chunks):
                off = chunk * vl
                lanes, remaining = update_mask(remaining, elem_bits=32)
                expert = vload(ub_etc, off)
                in_range = mask_and(
                    vges(expert, lo_e, mask=lanes),
                    vlts(expert, hi_e, mask=lanes),
                    exec_mask=lanes,
                )
                row = vadds(expert, -lo_e, mask=lanes)
                vstore(
                    ub_row,
                    off,
                    vselect(row, minus_one, cond_mask=in_range),
                    mask=lanes,
                )
        vec_sync_notify(PIPE.V, PIPE.S, _PUSH_EVENT_ID)
        vec_sync_wait(PIPE.V, PIPE.S, _PUSH_EVENT_ID)


def _make_urma_push_host(cfg):
    transport = str(cfg.transport).strip().upper()
    pair_form = transport == "FULLMESH_ONLY"
    dualplane = transport == "CLOS_FULLMESH_DUALPLANE"
    if dualplane and cfg.weighted:
        # 守卫为断言性 raise：host 侧 weighted 激活判定已排除双平面形态
        # （互斥不可达——双平面行内分流与加权块分区同为 block 分配机制，
        # 并存会使行写者归属交叠）
        raise ValueError(
            "CLOS_FULLMESH_DUALPLANE push does not coexist with the "
            "weighted partition (mutually exclusive with the host-side "
            "activation gate — dual-plane forms always use the "
            "equal-block layout)"
        )
    mesh_link_rate, clos_link_rate = _DUALPLANE_SHARE if dualplane else (1, 1)

    @host
    def _push_host(
        k0,
        k1,
        k2,
        k3,
        k4,
        k5,
        gm_etc,
        gm_epoch,
        ctx,
    ):
        # epn 占位 1：运行期在 kernel ``__call__`` 内从 ``gm_etc.shape[1]``
        # 重绑（epn 不进编译键——同 rank/sizes 不同 epn 共享 program）
        _MoonepPrefetchPushKernel(
            cfg.rank_size,
            1,
            cfg.sizes,
            cfg.elem_bytes,
            cfg.ngroups,
            cfg.nblk,
            cfg.per_block,
            cfg.weighted,
            pair_form,
            dualplane,
            mesh_link_rate,
            clos_link_rate,
        )[cfg.nblk](
            k0,
            k1,
            k2,
            k3,
            k4,
            k5,
            gm_etc,
            gm_epoch,
            ctx,
        )

    return _push_host


def get_urma_program(cfg):
    """URMA / FULLMESH_ONLY / CLOS_FULLMESH_DUALPLANE 推送 program 缓存（``_PushConfig``
    键控——锁内原子烘焙；cfg.transport 已含形态键，缓存天然分形态）。

    epn 为运行期 Dim（``MOONEP_PREFETCH_EPN``，1.._MAX_EPN）——不进键，
    同 rank/sizes 不同 epn 共享同一 program（kernel 从 ``gm_etc.shape[1]``
    运行期读取；6 个权重槽的第 0 维与 gm_etc 的第 1 维共享同一 Dim）。
    """
    with _URMA_LOCK:
        prog = _URMA_PROGRAMS.get(cfg)
        if prog is not None:
            return prog
        epn = cannbotdsl.Dim("MOONEP_PREFETCH_EPN", min=1, max=_MAX_EPN)
        specs = [
            TensorSpec((epn, s), _dsl_dtype(b))
            for s, b in zip(cfg.sizes, cfg.elem_bytes)
        ]
        specs.append(TensorSpec((cfg.rank_size, epn), dtypes.int32))
        specs.append(TensorSpec((1,), dtypes.int32))  # barrier epoch
        specs.append(TensorSpec((CTX_BYTES,), dtypes.uint8))  # u8 ctx 视图
        prog = cannbotdsl.compile(_make_urma_push_host(cfg), *specs)
        if len(_URMA_PROGRAMS) >= _MAX_URMA_PROGRAMS:
            _URMA_PROGRAMS.pop(next(iter(_URMA_PROGRAMS)))
        _URMA_PROGRAMS[cfg] = prog
    return prog
