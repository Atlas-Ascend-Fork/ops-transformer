# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
"""reduce_grad 的 URMA 直累 kernel（comm_model="CLOS_ONLY" / "FULLMESH_ONLY"）。

确定性归并 kernel（行单写者放宽为 tile 单写者 + 固定 peer 升序 + UB
fp32 累加 + 单次写回）的 URMA 免拷贝直读数据面。两种连接形态共享
确定性归并序（seed → peer 升序贡献 → 单次 RN 的折叠消费体、加权 tile
分区、落点环槽分配与发射-消费滞后窗论证逐位同构），差异仅在发射/回
收的队列面——单类 ``_UrmaReduceAccKernel`` 以 ``pair_form`` 编译期
形态位分流：

- ``CLOS_ONLY``（共享单连接多 jetty 批路径，pair_form=False）：block i 独
  占共享连接 jetty i；
- ``FULLMESH_ONLY``（per-pair 连接族批路径，pair_form=True——fullmesh-only
  拓扑，共享建连被端点一致性结构性拒绝时建连层自动降级）：每 peer 一
  条单 peer 连接，连接族状态经 UB 表携带；贡献读全 INNER，per-peer 攒
  批 DOORBELL_EVERY 才 NOP 盖帽 + 全管栅栏 + doorbell，per-(window,
  peer) covered 账本记目标盖帽序，消费边界截止冲刷（与双平面 mesh 面
  同款批化协议）。

共用方法（发布/寻址/折叠消费体等）单源化；队列面方法按形态成对
（``_fetch_peer_bases_batch``/``_fetch_peer_bases_pair``、
``_det_tile_issue_wdp``/``_det_tile_issue_pair``、
``_det_tile_consume_fold``/``_det_tile_consume_fold_pair``、
``_det_merge_tiles_wdp``/``_det_merge_tiles_pair``），``__call__`` 内
const_expr(pair_form) 分流。

共享形态（pair_form=False）协议要点：

- 发送侧零拷贝：``[epn, 2epn)`` 贡献段留在调用方 ``[2*epn, Wg]`` 梯度
  张量原位（不拷入 workspace 副本区）；每 rank 把 per-group 贡献段基址
  发布进副本区头部的基址表（轮次标记 + 3 基址，32B），头部屏障的 flag
  fence 保证表先于 flag 全局可见；
- 拉取侧：收齐全部 peer flag 后「全发-全等」拉表（逐 peer INNER +
  末笔 FINAL，单 flush 单覆盖 drain，轮次标记门确认落地），归并读以
  绝对地址直读 sender 张量（URMA 对未注册远端显存可读）；block i 独占
  共享连接 jetty i（一 jetty 一 SQ 一驱动者），blocks=N 多块归并；
- 加权 tile 分区：host 按 weight = n_valid×R + 1 前缀和切 blocks 个
  等负载连续 tile 区间（逐值预计算界表随调用传递——kernel 块界 2 笔
  直读），kernel 侧块领区间、
  (row, group, chunk) tile 为调度单位——行单写者放宽为 tile 单写者
  （同行不同 chunk 落点互异）；
- 落点环：每笔贡献读的落点为独立环槽（副本区 ``ring_off`` 起的块私有
  环区，槽数 = (W+2K)×(rank_size−1)——槽随消费回收，发射领先恰 W 个
  tile ⇒ 新发射复用的槽恒属已完成消费的 tile，跨管序安全）。等宽组
  （全组槽距一致）为块私有单区、块内全局贡献计数取模；变宽组（W13
  交织等组间 chunk 不一致形态）为按组子区——组子区互不重叠（组间
  碰撞构造性消除）、组内独立计数取模（组内 pitch 恒一致，回绕安全
  论证组内完整恢复），块私有区步长 = Σ_g S_ring×pitch_g；
- CQE 批到达证明：发射侧 tile 内攒批发射（INNER fill+submit +
  doorbell 攒批 + ensure_space 流控），tile 边界 NOP 盖帽 + 单次
  flush + 批覆盖 drain——1 个 CQE 即本 tile 全部 Read 的数据到达证
  明；tile 首 seed 全栅栏保留（环槽跨 tile 复用的跨管序约束与种子自
  身正确性独立于到达证明形态）；
- 发射领先窗 W（=32）：发射侧领先消费 W 个 tile 跨 tile 连续推进，
  drain 后置到消费边界；主循环滑窗化（prologue 先发 W 个 tile，稳态
  每迭代消费 1 个旧 tile 后发 1 个新 tile，epilogue 排空）——读通信
  被消费计算掩盖（稳态吞吐 = max(通信, 消费)）；空 tile 整段跳过
  （n_valid=0 的 tile 不 seed/消费/写回——home 值即终值，逐位等价）；
- 消费段折叠：拉贡献 MTE2 全量前置入连续暂存槽（S = 3 按 rank 收缩；
  贡献数超槽的 tile 走批次接力——批内槽序为全局贡献序的连续段，逐元
  素加法序不变）→ vf 逐 ``_VL`` 块折叠累加（累加器驻留矢量寄存器不
  经 UB 往返）→ 单次 RN cast + pack → 搬出；chunk 上限按暂存区预算
  收缩（host 侧 ``urma_reduce_ring_plan`` 经 ``fold_chunk_limit``，
  moonep_layout 单一真源）；
- WQE 合并 K（=4，窄行降 1）：同行同 peer 的 K 个连续 tile 贡献并单
  笔 URMA 读——远端行段天然连续（同 peer 行内相邻 tile 源地址相邻），
  落点为 K 连续槽（组槽布局 t×K+j）；组首 tile 发射（组内非首 tile
  不发射不盖帽——其贡献由组首 WQE 携带），组分配按组对齐回绕；块界
  由 host 上取整到 K（组不跨块）。WQE/NOP 笔数随 K 缩减（RTT 主导区
  按笔数计费）。

仅 compact 归并路径（R ≤ MAX_R 全局上限——host 侧同源校验）。
"""

import threading

import cannbotdsl
import cannbotdsl as cbd
from cannbotdsl import TensorSpec, dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    RoundingMode,
    UnpackMode,
    full_mask,
    vadd,
    vcast,
    vload,
    vload_unpack,
    vstore,
    vstore_pack,
)
from cannbotdsl.tensor import (
    MemLoc,
    from_tensor,
    make_layout,
    make_pointer,
    make_tensor,
    make_tiler,
    tile_slice,
)
from moonep_context import (
    BAR_FLAGS_OFF,
    HEAP_BASE,
)
from moonep_layout import (
    MAX_E,
    MAX_R,
    REDUCE_BLK_DONE_OFF,
    URMA_WQE_MERGE_K,
    _TABLE_RING,
    _TABLE_STRIDE,
)
from moonep_plan import _ORDER_FIRST_REPLICA
from moonep_epoch import (
    _EPOCH_FLAG_BYTES,
    epoch_slot_advance_addr,
    epoch_slot_advance_fold,
    spin_u32_ge_ws,
)
from moonep_comm import (
    CTX_BYTES,
    _JQ_HEAD_T,
    _JQ_JETTY,
    DOORBELL_EVERY,
    URMA_FLAG_FINAL,
    URMA_FLAG_INNER,
    _CTX_LOCAL_WS,
    _CTX_MESH_TABLE,
    _CTX_RANK_ID,
    _CTX_URMA_CONN,
    check_urma_block_limit,
    ctx_field_u64,
    load_urma_pack_table_ub as _load_pack_table_ub,
    make_urma_pack_table,
    make_wqe_rb,
    tensor_address,
    urma_cover_nop,
    urma_ctx_open_addr,
    urma_drain,
    urma_drain_cover,
    urma_ensure_space,
    urma_fill_write,
    urma_flush,
    urma_mesh_open_addr,
    urma_pair_cover_nop,
    urma_pair_doorbell,
    urma_pair_drain_one,
    urma_pair_head_writeback_addr,
    urma_pair_pack_state_addr,
    urma_pair_read_fill,
    urma_pair_submit,
    urma_read_fill,
    urma_submit,
)
from moonep_reduce_grad import _MAX_GRAD_GROUPS, _VL

# 运行期 epn 维度上限（E=MAX_E、R=2 最小编组）——双平面配比表 UB 镜像
# 按 epn×6×_MAX_EPN 容量静态分配，运行期实际占 epn×6 槽；Dim 上限同源
_MAX_EPN = MAX_E // 2

# 副本区头部的直读控制区布局（全 rank 对称——偏移公式一致）：
#   [copy_off, +32)          本 rank 基址表（4×u64：epoch + 3 组贡献段基址）
#   [copy_off+32*(p+1))      peer p（紧凑序）基址表的 landing 槽（32B/peer）
#   [copy_off+RING_HEAD_BYTES)  保留（控制面容量随 MAX_R 定容，见 moonep_layout）
# 折叠累加的元素块分组展开因子：每组 _FOLD_UNROLL 个 _VL 块各持独立
# 累加器（元素块互不相交），组内贡献序不变——组间也无合并（分块即
# 并行维度）；矢量寄存器预算 32×256B 内峰值占用约 4 累加器 + 4 在飞
# 载入 + 掩码
_FOLD_UNROLL = 4


@kernel
class _UrmaReduceAccKernel:
    """确定性归并 kernel（行单写者放宽为 tile 单写者 + 固定 peer 升序 +
    UB fp32 累加 + 单次写回）的 URMA 免拷贝直读数据面。

    ``pair_form`` 为连接形态编译期位：False = 共享单连接多 jetty 批路
    径（block i 独占 jetty i）；True = per-pair 连接族批路径（fullmesh-
    only 拓扑——每 peer 一条单 peer 连接，连接族状态经 UB 表携带，每笔
    贡献读即 FINAL WQE）。两形态的确定性归并序逐位同构（加法序与环复
    用安全不依赖连接形态），差异仅在发射/回收的队列面方法（成对方法
    + ``__call__`` 内 const_expr 分流）。

    加权 tile 分区：块领等负载连续区间（host 加权前缀和逐值预计算界
    表——kernel 块界 2 笔直读），(row, group, chunk) tile 为调度单位、行变更才重建 peer
    表——行单写者放宽为 tile 单写者（同 tile 恰一块；tile 内序不动，
    确定性保持）。block i 独占共享连接 jetty i（一 SQ 一驱动者），多
    块并发驱动同一连接的共享 SQ/CQ 环会踩环（507035）。

    远读免拷贝：发布基址表（``_publish_base_table``）→ 头部屏障 →
    批口径拉取各 peer 表（``_fetch_peer_bases_batch``，全发-全等）→
    逐贡献以绝对地址直读 peer 张量 ``[epn, 2epn)`` 贡献段。

    发射领先窗（``cqe_window`` = W）：发射侧领先消费 W 个 tile 连续推
    进——tile 边界 NOP 盖帽只记 covered head 不等待（UB 环形账本
    ``W+1`` 项按 tile 序号取槽），drain 后置到消费边界。主循环滑窗
    化：prologue 先发 W 个 tile，稳态每迭代消费 1 个旧 tile（drain →
    seed → 折叠消费 → 写回）再发 1 个新 tile，epilogue 排空——读通
    信与消费计算重叠（稳态吞吐 = max(通信, 消费)）。环槽按贡献计数
    ``s mod S_ring``（S_ring = (W+2K)×(rank_size−1)）分配，槽随消费
    回收（发射领先恰 W 个 tile ⇒ 新发射复用的槽恒属已完成消费的
    tile——跨管序安全）。等宽组为块私有单区 + 块内全局计数；变宽组
    （组间 chunk×elem 槽距不一致——W13 交织等形态）为按组子区 + 组内
    独立计数（发射/消费两侧镜像，组基 ``s_grp`` 同组持有）：组子区
    互不重叠（跨组碰撞构造性消除），组内 pitch 恒一致（回绕安全论证
    组内完整恢复）。

    空 tile 整段跳过：``n_valid=0`` 的 tile 不做 seed/消费/写回——home
    行无任何远端贡献，本地值即终值（原路径的 seed→写回为逐位恒等往
    返：16 位值 fp32 展开后 RN 回原 dtype 逐位复原、fp32 直拷，跳过逐
    位等价）。窗推进仍按遍历序号——covered 账本发射/消费两侧同判
    ``n_valid>0`` 取/记，配对精确；环槽计数 ``s`` 仅在实际发射的贡献
    上推进，空 tile 两侧零推进（跳过前后一致）——环复用安全论证不受
    影响（空 tile 只会把复用者推得更远）。
    """

    def __init__(
        self,
        rank_size,
        epn,
        sizes,
        elem_bytes,
        ngroups,
        copy_off,
        chunks,
        blocks,
        grad_bf16,
        grad_fp16=False,
        depth=2,
        ring_off=0,
        cqe_window=0,
        fold_staging_slots=0,
        pair_form=False,
        dualplane_split=False,
    ):
        self._rank_size = int(rank_size)
        # epn/copy_off/ring_off 均为占位值：运行期在 ``__call__`` 内重绑
        # （epn 取 ``gm_rep_slot.shape[1]``；copy_off/ring_off 经 gm_params
        # int64 张量传入——三者随 epn 缩放，不进程序缓存键）
        self._epn = int(epn)
        self._sizes = tuple(int(s) for s in sizes)
        self._elem_bytes = tuple(int(b) for b in elem_bytes)
        self._ngroups = int(ngroups)
        self._copy_off = int(copy_off)
        self._row_bytes = tuple(s * b for s, b in zip(self._sizes, self._elem_bytes))
        self._chunks = tuple(int(c) for c in chunks)
        self._blocks = int(blocks)
        # 每 real 行的 tile 数（tile 线性序的行基；仅 ngroups 实组——
        # pad 槽不参与）
        self._tiles_per_row = sum(
            (int(self._sizes[g]) + int(self._chunks[g]) - 1) // int(self._chunks[g])
            for g in range(int(self._ngroups))
        )
        self._depth = int(depth)
        # 连接形态编译期位（进编译键）：False = 共享单连接多 jetty 批路径；
        # True = per-pair 连接族批路径（fullmesh-only 拓扑——共享建连被
        # 端点一致性结构性拒绝时建连层自动降级）。两形态的确定性归并序
        # 逐位同构，差异仅在发射/回收的队列面——共用方法单源化，队列面
        # 按 const_expr(pair_form) 分流
        self._pair_form = bool(pair_form)
        # 双平面编译期位（进编译键；仅共享形态叠加——pair_form 与本位
        # 互斥）：共享 L1 主平面 + per-pair mesh 第二平面并存，组级平面
        # 位由 host 配比表（gm_plane 的 UB 镜像）承载——kernel 不感知形
        # 态选择，仅按表分流发射/回收队列面
        self._dualplane = bool(dualplane_split)
        # 落点环基址（副本区内偏移，运行期经 gm_params[1] 重绑）：槽距 =
        # 组 chunk 字节宽；块私有区布局形态（等宽单区 / 变宽组子区）见
        # _slot_pitch 处推导
        self._ring_off = int(ring_off)
        # 发射领先窗（cqe_window = W）：drain 后置 + 滑窗主循环——槽随
        # 消费回收，环区步长随窗扩容
        self._cqe_window = int(cqe_window)
        # 折叠暂存槽数：暂存区槽上限收缩（有效值 ≤ rank_size-1）；贡献
        # 数超槽的 tile 走批次接力（fp32 acc UB 往返保值，加法序不变）
        fold_slots = int(fold_staging_slots)
        if fold_slots >= 1:
            fold_slots = min(fold_slots, max(self._rank_size - 1, 1))
        else:
            fold_slots = max(self._rank_size - 1, 1)
        self._fold_staging_slots = fold_slots
        # WQE 合并段数 K（形状派生，与 host 侧同式：各组 chunk 数整除
        # K，不可整除时降 1——可达 K 由形状 chunk 数的 2 的幂次结构性
        # 决定，host 侧派生同判并负责告警）：
        # 同行同 peer 的 K 个连续 tile 贡献并单笔 URMA 读（远端行段天
        # 然连续，落点为 K 连续槽）——RTT 主导区按笔数计费，WQE/NOP 数
        # 随 K 缩减
        wqe_merge_k = URMA_WQE_MERGE_K
        for g in range(self._ngroups):
            if (self._sizes[g] // self._chunks[g]) % wqe_merge_k:
                wqe_merge_k = 1
                break
        self._wqe_merge_k = wqe_merge_k
        # 消费侧 mesh 分流门：发射侧 mesh 分流整体在 wqe_merge_k >= 2
        # 门内（K 合并 WQE 是 mesh 段的载荷形态）——消费侧 go_mesh 判定
        # 同扇，K=1（组宽不可整除降档）时双平面形态恒走共享面（发射侧
        # 无 mesh WQE/账本写者，消费侧等 mesh 盖帽 CQE 即挂死）
        self._dualplane_merge = bool(dualplane_split) and wqe_merge_k >= 2
        self._slot_pitch = tuple(
            self._chunks[g] * self._elem_bytes[g] for g in range(_MAX_GRAD_GROUPS)
        )
        # 落点环布局（两形态，槽数同式）：领先窗环槽数 = 窗口因子 × 行
        # 内贡献上限（(W + 2K)×(R−1)——合并形态组覆盖超前 + 回绕裕量；
        # 与 host ring_need 同式）。等宽组（全组槽距一致）：块私有单区，
        # 步长 = 环槽数 × 最大槽距（组间共用同一环内存——tile 串行复
        # 用，跨 tile 复用由 tile 首 seed 全栅栏排序）；变宽组（组间
        # chunk×elem 不一致——W13 交织等）：块私有区按组切互不重叠
        # 子区（组基 = 前缀和 Σ S_ring×pitch_h），步长 = Σ_g S_ring×
        # pitch_g（与 host ring_need 同式）
        if self._wqe_merge_k >= 2:
            window_slots = self._cqe_window + 2 * self._wqe_merge_k
        else:
            window_slots = self._cqe_window
        self._s_ring = window_slots * max(self._rank_size - 1, 0)
        self._var_ring = len({self._slot_pitch[g] for g in range(self._ngroups)}) > 1
        if self._var_ring:
            grp_ring_off = []
            grp_off = 0
            for g in range(_MAX_GRAD_GROUPS):
                grp_ring_off.append(grp_off)
                grp_off += self._s_ring * self._slot_pitch[g]
            self._grp_ring_off = tuple(grp_ring_off)
            self._ring_stride = self._s_ring * sum(
                self._slot_pitch[g] for g in range(self._ngroups)
            )
        else:
            self._grp_ring_off = (0,) * _MAX_GRAD_GROUPS
            self._ring_stride = self._s_ring * max(self._slot_pitch)
        # tile 调度布局（加权分区）：tiles_per_row = Σ_g ceil(W_g/chunk_g)，
        # group_tile_starts 三段前缀——tile_in_row → (g, c) 分派
        chunks_per_group = tuple(
            (self._sizes[g] + self._chunks[g] - 1) // self._chunks[g]
            if g < self._ngroups
            else 0
            for g in range(_MAX_GRAD_GROUPS)
        )
        self._tiles_per_row = sum(chunks_per_group)
        group_tile_starts = []
        tile_start = 0
        for chunks_in_group in chunks_per_group:
            group_tile_starts.append(tile_start)
            tile_start += chunks_in_group
        self._group_tile_starts = tuple(group_tile_starts)
        # 读块布局（确定性归并——行单写者分区）：块 b 归并行
        #   {b, b+blocks, ...}（同行恰一块，逐 peer 升序远读）；全部启动
        #   块都是读块（块数多于行数时高位块空转退出）。flag 写者块独立
        #   取前 n_writer 个（peer 轮转分管）。
        n_rem = max(self._rank_size - 1, 0)
        self._n_writer = min(n_rem, self._blocks)
        self._per_writer = (
            (n_rem + self._n_writer - 1) // self._n_writer if self._n_writer else 0
        )
        self._n_read = self._blocks
        self._grad_bf16 = bool(grad_bf16)
        self._grad_fp16 = bool(grad_fp16)

    def __call__(
        self,
        k0,
        k1,
        k2,
        gm_order,
        gm_rep_slot,
        gm_epoch,
        gm_params,
        ctx,
        gm_plane,
        gm_bounds,
    ):
        # ctx 为 64B u8 上下文视图张量：kernel 序首按偏移一次读字段
        # （冷位点）；深层 @jit 链签名不变——ctx 张量原样下传，热叶子
        # 就地按偏移读（与 StructRef 字段访问同为单次 GM 标量读——
        # 生成码负载点不变）。launch 操作数全 tensor 使 c-exchange
        # 快路径可用（见 moonep_comm u8 上下文视图族）
        #
        # epn/copy_off/ring_off 运行期重绑（三者随 epn 缩放、不进程序
        # 缓存键——同 shape/rank 不同 epn 共享同一 program）：epn 取
        # ``gm_rep_slot``（[R, epn]）第 1 维；copy_off/ring_off 经
        # ``gm_params`` int64[2] 张量传入（host 侧按实际 epn 布局算好）
        rank_size = self._rank_size
        reals = (k0, k1, k2)
        self._epn = gm_rep_slot.shape[1]
        self._copy_off = dtypes.int64(gm_params[dtypes.int64(0)])
        self._ring_off = dtypes.int64(gm_params[dtypes.int64(1)])
        my_rank_u64 = ctx_field_u64(ctx, _CTX_RANK_ID)
        my_rank = dtypes.int64(my_rank_u64)
        urma_conn = ctx_field_u64(ctx, _CTX_URMA_CONN)
        mesh_table = ctx_field_u64(ctx, _CTX_MESH_TABLE)
        ws_addr = ctx_field_u64(ctx, _CTX_LOCAL_WS)
        if get_block_idx() == (dtypes.int64(0)):
            # epoch 预推进步长按尾屏障形态分流：折入形态（共享/双平面）
            # 单 kernel 消耗 e 与 e+1 两值——预推进 +2（跨轮间隙载荷）；
            # per-pair 形态保留独立尾屏障 kernel（acc +1、barrier +1）。
            if const_expr(not self._pair_form):
                epoch_slot_advance_fold(ws_addr, gm_epoch)
            else:
                epoch_slot_advance_addr(ws_addr, gm_epoch)
        epoch = dtypes.uint32(gm_epoch[dtypes.int64(0)])
        grad_dt = (
            dtypes.float16
            if self._grad_fp16
            else (dtypes.bfloat16 if self._grad_bf16 else dtypes.float32)
        )
        max_chunk = max(self._chunks)
        # UB 预算（16 位 @chunk=16K）：acc fp32 64K + seed 32K + out 32K +
        # 暂存 S×chunk（S = fold_staging_slots）≈ 224K < 248K @S=3；
        # fp32：acc 32K + 暂存（seed/out 直通 acc 别名）。
        ub_acc = Buffer(MemLoc.UB, dtypes.float32, make_layout((max_chunk,)))
        if const_expr(self._grad_bf16 or self._grad_fp16):
            ub_seed = Buffer(MemLoc.UB, grad_dt, make_layout((max_chunk,)))
            ub_out = Buffer(MemLoc.UB, grad_dt, make_layout((max_chunk,)))
        else:
            # fp32：seed 入/结果出都直通 acc（MTE2/MTE3），无 16 位转换
            ub_seed = ub_acc
            ub_out = ub_acc
        ub_peer_compact = Buffer(
            MemLoc.UB, dtypes.int32, make_layout((self._rank_size,))
        )
        ub_peer_j = Buffer(MemLoc.UB, dtypes.int32, make_layout((self._rank_size,)))
        # 发射领先窗盖帽账本：W+1 项 u64（issue 序号 k 的写恒晚于
        # k−(W+1) 的 drain 一个迭代——写读不重叠，同 AIV 软件序天然一致）
        ub_covered = Buffer(
            MemLoc.UB, dtypes.uint64, make_layout((self._cqe_window + 1,))
        )
        # 消费段折叠的拉贡献暂存区：块内每 tile 最多 rank_size-1 笔贡献
        # （fold_staging_slots 收缩为 S 槽——贡献数超槽的 tile 走批次接
        # 力，加法序不变），逐笔落连续槽——折叠遍按 k 序直读（flat
        # offset），无环游标
        ub_s0 = Buffer(
            MemLoc.UB,
            grad_dt,
            make_layout((int(self._fold_staging_slots) * max_chunk,)),
        )
        blk = dtypes.int64(get_block_idx())
        if blk < dtypes.int64(self._n_read):
            # —— ① 发布本 rank 贡献段基址表（[epn,2epn) 段免拷贝直读的
            #     寻址真源；先于头部屏障发布——屏障 WQE 发布前的
            #     data_barrier 保证表先于 flag 全局可见）
            self._publish_base_table(ctx, reals, epoch)
            order_base = tensor_address(gm_order)
            rep_base = tensor_address(gm_rep_slot)
            bounds_base = tensor_address(gm_bounds)
            # —— ② 头部屏障写者提前：flag 写仅需发布表 + 本形态的最小
            #     前置（WQE 组装的 pack words 整表装载 + 队列游标
            #     open）——发布得越早，等它的对端 head
            #     越短；块界直读（纯读，仅 merge 段消费）与队列面装载
            #     挪到 flag 写之后
            if const_expr(self._pair_form):
                # per-pair 形态：mesh pack 表（per-pair 连接的 SQE 不变字
                # 一次进 UB）+ 连接族状态与三游标表（urma_pair_pack_state_addr
                # 逐 peer 解析本 block 独占 jetty——发射/回收原语全程查
                # 表，连接对象不跨函数域）
                mesh_pack_table = make_urma_pack_table()
                # 构造期打包表整表装载（MTE2 + 完成屏障——值与逐
                # peer 指针追逐形态逐位同源）；装载先于头部屏障
                # flag 写（flag WQE 组装读表）
                _load_pack_table_ub(mesh_pack_table, ws_addr, rank_size, 1)
                cbd.vec_sync_pipe(cbd.PIPE.MTE2)
                ub_pair_q = Buffer(
                    MemLoc.UB, dtypes.uint64, make_layout((int(rank_size), 10))
                )
                ub_pair_head = Buffer(
                    MemLoc.UB, dtypes.uint64, make_layout((int(rank_size),))
                )
                ub_pair_cq_tail = Buffer(
                    MemLoc.UB, dtypes.uint64, make_layout((int(rank_size),))
                )
                ub_pair_sq_tail = Buffer(
                    MemLoc.UB, dtypes.uint64, make_layout((int(rank_size),))
                )
                urma_pair_pack_state_addr(
                    mesh_table,
                    my_rank,
                    ub_pair_q,
                    ub_pair_head,
                    ub_pair_cq_tail,
                    ub_pair_sq_tail,
                    rank_size,
                )
                wqe_rb = make_wqe_rb()
                # —— ② 头部屏障写者（per-pair 形态）：my flag 经各分管
                #     peer 的连接写（p_slot < n_peer 折叠写者守卫——全部
                #     启动块安全调用；写者块先写完分管 peer 再进合并等
                #     待，不会分波互等）
                self._barrier_flags_put_pair(
                    ctx,
                    blk,
                    my_rank,
                    my_rank_u64,
                    rank_size - 1,
                    self._n_writer,
                    self._per_writer,
                    mesh_pack_table,
                    wqe_rb,
                    ub_pair_head,
                    ub_pair_cq_tail,
                    ub_pair_sq_tail,
                    gm_epoch,
                )
                # —— 加权 tile 分区：host 等负载前缀和切分逐值预计算界表
                #    （gm_bounds[blk..blk+1]）——本块直读 2 笔替代逐核扫描；
                #    分区等价保逐位归并序——行单写者放宽为 tile 单写者
                #    （同行不同 chunk 落点互异）——发射领先窗滑窗归并
                #    （drain 后置 + 跨 tile 发射窗，读通信被消费计算掩盖）
                tile_begin, tile_end = self._det_bounds_read(bounds_base, blk)
                # pair 面窗口 covered 账本（per-(window, peer) 展开：(W+1)×R
                # 一维——发射按 (tile 序 mod (W+1))×R + peer 记目标盖帽序，
                # 消费同键逐 peer 对齐 drain）与批化发射状态表（per-peer
                # 四槽：0 批内计数 / 2 盖帽计数 / 3 消费侧已 drain 盖帽序）
                # ——与双平面 mesh 面同款批化协议状态
                ub_mesh_covered = Buffer(
                    MemLoc.UB,
                    dtypes.uint64,
                    make_layout(((int(self._cqe_window) + 1) * int(self._rank_size),)),
                )
                ub_mesh_batch = Buffer(
                    MemLoc.UB,
                    dtypes.int64,
                    make_layout((int(self._rank_size) * 4,)),
                )
                for pi in cannbotdsl.range(
                    dtypes.int64(0),
                    dtypes.int64(int(self._rank_size) * 4),
                    dtypes.int64(1),
                ):
                    ub_mesh_batch[pi] = dtypes.int64(0)
                self._det_merge_tiles_pair(
                    reals,
                    ctx,
                    my_rank,
                    epoch,
                    order_base,
                    rep_base,
                    tile_begin,
                    tile_end,
                    ub_acc,
                    ub_s0,
                    ub_seed,
                    ub_out,
                    ub_peer_compact,
                    ub_peer_j,
                    mesh_pack_table,
                    wqe_rb,
                    ub_pair_q,
                    ub_pair_head,
                    ub_pair_cq_tail,
                    ub_pair_sq_tail,
                    ub_mesh_covered,
                    ub_mesh_batch,
                )
            else:
                # 共享形态：pack 表（全 peer SQE 不变字一次进 UB）+ WQE
                # 暂存环 + 本 block 独占 jetty（block i ↔ jetty i；launch
                # 侧 check_urma_block_limit 断言不越界）
                pack_table = make_urma_pack_table()
                # 构造期打包表整表装载（MTE2 + 完成屏障——值与逐
                # peer 指针追逐形态逐位同源）；装载先于头部屏障
                # flag 写（flag WQE 组装读表）
                _load_pack_table_ub(pack_table, ws_addr, rank_size, 0)
                cbd.vec_sync_pipe(cbd.PIPE.MTE2)
                wqe_rb = make_wqe_rb()
                jq, head, cq_tail, sq_tail = urma_ctx_open_addr(urma_conn)
                # —— ② 头部屏障写者（共享形态）：my flag 以 INNER 批 +
                #     NOP 盖帽写到本块分管的全部 peer（p_slot < n_peer
                #     折叠写者守卫——全部启动块安全调用）；head/游标推
                #     进后交合并主循环续用
                head, cq_tail, sq_tail = self._barrier_flags_put_urma(
                    ctx,
                    blk,
                    my_rank,
                    my_rank_u64,
                    rank_size - 1,
                    self._n_writer,
                    self._per_writer,
                    pack_table,
                    wqe_rb,
                    jq,
                    head,
                    cq_tail,
                    sq_tail,
                    gm_epoch,
                )
                # —— 加权 tile 分区：host 等负载前缀和切分逐值预计算界表
                #    （gm_bounds[blk..blk+1]）——本块直读 2 笔替代逐核扫描；
                #    分区等价保逐位归并序——行单写者放宽为 tile 单写者
                #    （同行不同 chunk 落点互异）——发射领先窗滑窗归并
                #    （drain 后置 + 跨 tile 发射窗，读通信被消费计算掩盖）
                tile_begin, tile_end = self._det_bounds_read(bounds_base, blk)
                # 双平面第二平面状态：mesh pack 表 + per-pair 连接族状
                # 态/游标表（urma_pair_pack_state_addr 逐 peer 解析本 block 独占
                # jetty）+ host 配比表 UB 镜像（(i, g) 行 (m, s) 的
                # Bresenham 段级交错——发射/回收逐组查表）。普通形态传占
                # 位（const 分支不触达——发射/回收 mesh 代码整体不 trace，
                # 占位类型不参与、UB 零开销）
                if const_expr(self._dualplane):
                    mesh_pack_table = make_urma_pack_table()
                    # 构造期打包表整表装载（值与逐 peer 指针追逐
                    # 形态逐位同源）；完成屏障由本分支尾部 plane 表
                    # 装载后的 vec_sync_pipe 统一收口（两笔 MTE2
                    # 同管）——首个消费读在全栅栏之后的滑窗主循环
                    _load_pack_table_ub(mesh_pack_table, ws_addr, rank_size, 1)
                    ub_pair_q = Buffer(
                        MemLoc.UB, dtypes.uint64, make_layout((int(rank_size), 10))
                    )
                    ub_pair_head = Buffer(
                        MemLoc.UB, dtypes.uint64, make_layout((int(rank_size),))
                    )
                    ub_pair_cq_tail = Buffer(
                        MemLoc.UB, dtypes.uint64, make_layout((int(rank_size),))
                    )
                    ub_pair_sq_tail = Buffer(
                        MemLoc.UB, dtypes.uint64, make_layout((int(rank_size),))
                    )
                    urma_pair_pack_state_addr(
                        mesh_table,
                        my_rank,
                        ub_pair_q,
                        ub_pair_head,
                        ub_pair_cq_tail,
                        ub_pair_sq_tail,
                        rank_size,
                    )
                    # 配比表 UB 镜像按 _MAX_EPN 容量静态分配（UB 分配须
                    # 编译期尺寸），实际占 epn×6 槽——读按下标
                    # plane_off < epn×6 恒在容量内
                    ub_plane = Buffer(
                        MemLoc.UB,
                        dtypes.int32,
                        make_layout((_MAX_EPN * _MAX_GRAD_GROUPS * 2,)),
                    )
                    # mesh 面窗口 covered 账本（per-(window, peer) 展开：
                    # (W+1)×R 一维——发射按 (tile 序 mod (W+1))×R + peer 记
                    # 目标盖帽序，消费同键逐 peer 对齐 drain_cover；多贡献
                    # 者组每贡献者独立账本行（drain 仅至本 peer 目标序，
                    # 不跨 peer 等待——无 v0 互等死锁类））
                    ub_mesh_covered = Buffer(
                        MemLoc.UB,
                        dtypes.uint64,
                        make_layout(
                            ((int(self._cqe_window) + 1) * int(self._rank_size),)
                        ),
                    )
                    # mesh 批化发射状态表（per-peer 四槽一维展开：
                    # 槽距 4——0 批内组计数 / 1 批首 tile 序 / 2 盖帽
                    # 计数 / 3 消费侧已 drain 盖帽序；2-D 下标首轴用
                    # range 归纳变量无编译先例，一律 1-D 计算下标）
                    ub_mesh_batch = Buffer(
                        MemLoc.UB,
                        dtypes.int64,
                        make_layout((int(self._rank_size) * 4,)),
                    )
                    for pi in cannbotdsl.range(
                        dtypes.int64(0),
                        dtypes.int64(int(self._rank_size) * 4),
                        dtypes.int64(1),
                    ):
                        ub_mesh_batch[pi] = dtypes.int64(0)
                    # 配比表 GM→UB 一次装载（MTE2 管栅栏保证先于滑窗主
                    # 循环的标量读）：源侧 gm_plane（[epn, 3, 2]）重绑为
                    # 动态扁平布局，与容量 UB 的动态 tile 同形（运行期
                    # epn×6 元素）——mem_copy 双侧动态 tile 形态
                    plane_src = from_tensor(
                        gm_plane,
                        layout=make_layout((self._epn * _MAX_GRAD_GROUPS * 2,)),
                    )
                    plane_tiler = make_tiler(
                        (self._epn * _MAX_GRAD_GROUPS * 2,), alignment=(1,)
                    )
                    cbd.mem_copy(tile_slice(ub_plane, plane_tiler, (0,)), plane_src)
                    cbd.vec_sync_pipe(cbd.PIPE.MTE2)
                else:
                    mesh_pack_table = pack_table
                    ub_pair_q = ub_covered
                    ub_pair_head = ub_covered
                    ub_pair_cq_tail = ub_covered
                    ub_pair_sq_tail = ub_covered
                    ub_plane = ub_peer_j
                    ub_mesh_covered = ub_covered
                    ub_mesh_batch = ub_covered
                self._det_merge_tiles_wdp(
                    reals,
                    ctx,
                    my_rank,
                    epoch,
                    order_base,
                    rep_base,
                    tile_begin,
                    tile_end,
                    ub_acc,
                    ub_s0,
                    ub_seed,
                    ub_out,
                    ub_peer_compact,
                    ub_peer_j,
                    ub_covered,
                    pack_table,
                    wqe_rb,
                    jq,
                    head,
                    cq_tail,
                    sq_tail,
                    mesh_pack_table,
                    ub_pair_q,
                    ub_pair_head,
                    ub_pair_cq_tail,
                    ub_pair_sq_tail,
                    ub_plane,
                    ub_mesh_covered,
                    ub_mesh_batch,
                )

    @jit
    def _publish_base_table(self, ctx, reals, epoch):
        """把 per-group 贡献段基址发布进 workspace 副本区头部（每轮环槽）。

        免拷贝直读的寻址真源：本 rank 的 ``[2*epn, Wg]`` 梯度张量不再
        拷入副本区——``[epn, 2epn)`` 贡献段留在调用方张量原位，peer 经
        本表以绝对地址直读。表 = ``[epoch, base_g0, base_g1, base_g2]``
        （4×u64，32B）：word0 为本轮次标记（单调 epoch——拉取侧的落地
        门），word1..3 为各组贡献段基址（``tensor_address + epn*行宽``）。

        第 ``epoch`` 轮表落 ``copy_off + 32*(epoch % _TABLE_RING)`` 环槽
        ——对端最晚 ``_TABLE_RING`` 轮后才覆写同槽，拉取侧按同式取槽后
        其精确等值门（``word0 == epoch``）恒可终止且不受对端领先轮次
        的部分写干扰（对端领先轮写异槽）。发布序：基址字（word1..3）
        先写、轮次字（word0）末写——``word0 == epoch`` 即整行基址已落
        地；本表 vec_store_bypass 直写 GM 后，随后的头部屏障 flag WQE
        发布（urma_flush 的管栅栏 + data_barrier）保证表先于 flag 全局
        可见。
        """
        ring_slot = epoch - (epoch // dtypes.uint32(_TABLE_RING)) * dtypes.uint32(
            _TABLE_RING
        )
        table = make_tensor(
            make_pointer(
                dtypes.uint64,
                dtypes.int64(
                    ctx_field_u64(ctx, _CTX_LOCAL_WS)
                    + dtypes.uint64(HEAP_BASE)
                    + dtypes.uint64(self._copy_off)
                    + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(ring_slot)
                ),
                MemLoc.GM,
            ),
            make_layout((4,)),
        )
        for g in range_constexpr(_MAX_GRAD_GROUPS):
            if g < int(self._ngroups):
                base = tensor_address(reals[g]) + dtypes.uint64(
                    dtypes.int64(self._epn) * dtypes.int64(self._row_bytes[g])
                )
                cbd.scalar.vec_store_bypass(table.ptr(dtypes.int64(g + 1)), base)
        cbd.scalar.vec_store_bypass(table.ptr(0), dtypes.uint64(epoch))

    @jit
    def _barrier_flags_put_urma(
        self,
        ctx,
        blk,
        my_rank,
        my_rank_u64,
        n_peer,
        n_writer,
        per_writer,
        pack_table,
        wqe_rb,
        jq,
        head,
        cq_tail,
        sq_tail,
        gm_epoch,
    ):
        """头部屏障写者（共享单连接批形态）：my flag 以批协议写分管 peer。

        每笔 4B Write（INNER）后走 ensure_space 流控，末尾 NOP 盖帽
        （Strong+fence+CQE）+ 单次 flush + 批覆盖 drain——CQE 即本块全
        部 flag 笔的到达证明。写者守卫折叠进 ``p_slot < n_peer``（n_writer
        = min(n_peer, blocks)：块数 ≤ n_peer 时全部块都是写者，块数 >
        n_peer 时高位块的 p_slot ≥ n_peer 恒跳过）。基址表发布（scalar
        store）先于本调用，urma_flush 的 data_barrier 保证表先于 WQE
        发布全局可见。返回推进后的 (head, cq_tail, sq_tail) 供合并主
        循环续用。
        """
        epoch_addr = tensor_address(gm_epoch)
        flag_off = dtypes.uint64(HEAP_BASE + BAR_FLAGS_OFF) + my_rank_u64 * (
            dtypes.uint64(4)
        )
        head_start = head
        for slot in range_constexpr(int(per_writer)):
            p_slot = blk + dtypes.int64(slot * int(n_writer))
            if p_slot < dtypes.int64(n_peer):
                peer = p_slot if p_slot < my_rank else p_slot + dtypes.int64(1)
                wqe = wqe_rb.next_write()
                slot_head = head
                head = urma_fill_write(
                    wqe,
                    pack_table,
                    peer,
                    flag_off,
                    epoch_addr,
                    _EPOCH_FLAG_BYTES,
                    head,
                    jq,
                    URMA_FLAG_INNER,
                )
                urma_submit(jq, wqe, slot_head)
                head, cq_tail, sq_tail = urma_ensure_space(
                    jq, wqe_rb, head, cq_tail, sq_tail
                )
        if head != head_start:
            head = urma_cover_nop(jq, wqe_rb.next_write(), head)
            urma_flush(jq[_JQ_JETTY], head)
            cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        return head, cq_tail, sq_tail

    @jit
    def _barrier_flags_put_pair(
        self,
        ctx,
        blk,
        my_rank,
        my_rank_u64,
        n_peer,
        n_writer,
        per_writer,
        mesh_pack_table,
        wqe_rb,
        ub_pair_head,
        ub_pair_cq_tail,
        ub_pair_sq_tail,
        gm_epoch,
    ):
        """头部屏障写者（per-pair 连接形态）：my flag 经各分管 peer 的单
        peer 连接写（FINAL 单笔 + 单 CQE drain）。

        写者守卫折叠进 ``p_slot < n_peer``（与共享形态同式）。head/两
        tail 写回 GM（跨 kernel 持久化）并同步 UB 表——本块后续发射从
        推进后的 head 续写（同 jetty 上先 flag 后读请求，不覆写）。
        """
        epoch_addr = tensor_address(gm_epoch)
        flag_off = dtypes.uint64(HEAP_BASE + BAR_FLAGS_OFF) + my_rank_u64 * (
            dtypes.uint64(4)
        )
        for slot in range_constexpr(int(per_writer)):
            p_slot = blk + dtypes.int64(slot * int(n_writer))
            if p_slot < dtypes.int64(n_peer):
                peer = p_slot if p_slot < my_rank else p_slot + dtypes.int64(1)
                jq_p, head_p, cq_p, sq_p = urma_mesh_open_addr(
                    ctx_field_u64(ctx, _CTX_MESH_TABLE), peer
                )
                wqe = wqe_rb.next_write()
                slot_head = head_p
                head_p = urma_fill_write(
                    wqe,
                    mesh_pack_table,
                    peer,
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
                ub_pair_head[peer] = head_p
                ub_pair_cq_tail[peer] = cq_p
                ub_pair_sq_tail[peer] = sq_p

    @jit
    def _fetch_peer_bases_batch(
        self, ctx, my_rank, epoch, pack_table, wqe_rb, jq, head, cq_tail, sq_tail
    ):
        """批路径表拉取：全部 peer「先发后等」（单 flush + 批覆盖 drain）。

        每 peer 一笔 32B Read（INNER、末 peer FINAL）落各自 landing 槽
        ——落点互异（``copy_off + 32*(_TABLE_RING + compact + 1)``），整批
        在飞；单次 flush 发布全部 WQE 后以 ``urma_drain_cover`` 回收（CQ
        恰 1 CQE）。SQE 不变字查 pack 表（peer 原始 rank 行——紧凑序在
        本函数换算）。读源为对端第 ``epoch % _TABLE_RING`` 环槽（发布侧
        同式落槽——对端领先轮写异槽，本轮槽至多 ``_TABLE_RING`` 轮后才
        被覆写）。轮次标记门随后逐 peer 轮询（全发-全等，RTT 重叠）：
        word0 == 本轮 epoch 方为本轮表——环槽化后该精确等值门恒可终止
        （本轮槽保持本轮标记直至对端领先逾环深），且发布侧基址先写、
        轮次字末写——word0 命中即整行基址同轮落地。返回携带后的队列
        游标。

        发射侧为动态循环 + 末笔剥离（不随 peer 数编译期展开——展开量随
        R 线性增长，大 R 下 kernel 体积与编译时长失控）：循环体与末笔
        各自单点持固定 Constexpr flag（INNER / FINAL），避免同调用点两
        Constexpr 特化的 if-join（前端 FE201）。
        """
        n_peer = int(self._rank_size - 1)
        ring_slot = epoch - (epoch // dtypes.uint32(_TABLE_RING)) * dtypes.uint32(
            _TABLE_RING
        )
        ws_base = (
            ctx_field_u64(ctx, _CTX_LOCAL_WS)
            + dtypes.uint64(HEAP_BASE)
            + dtypes.uint64(self._copy_off)
        )
        table_off = (
            dtypes.uint64(HEAP_BASE)
            + dtypes.uint64(self._copy_off)
            + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(ring_slot)
        )
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_peer - 1), dtypes.int64(1)
        ):
            peer_rank = t
            if peer_rank >= my_rank:
                peer_rank = peer_rank + dtypes.int64(1)
            landing = ws_base + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(
                t + dtypes.int64(1 + _TABLE_RING)
            )
            slot = wqe_rb.next_write()
            next_head = urma_read_fill(
                slot,
                pack_table,
                peer_rank,
                table_off,
                landing,
                _TABLE_STRIDE,
                head,
                jq,
                URMA_FLAG_INNER,
                False,
            )
            urma_submit(jq, slot, head)
            head = next_head
        if n_peer >= 1:
            # 末笔（t = n_peer-1）FINAL 盖帽：批内唯一 CQE 产生者
            last = dtypes.int64(n_peer - 1)
            peer_rank = last
            if peer_rank >= my_rank:
                peer_rank = peer_rank + dtypes.int64(1)
            landing = ws_base + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(
                last + dtypes.int64(1 + _TABLE_RING)
            )
            slot = wqe_rb.next_write()
            next_head = urma_read_fill(
                slot,
                pack_table,
                peer_rank,
                table_off,
                landing,
                _TABLE_STRIDE,
                head,
                jq,
                URMA_FLAG_FINAL,
                False,
            )
            urma_submit(jq, slot, head)
            head = next_head
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_peer), dtypes.int64(1)
        ):
            landing = ws_base + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(
                t + dtypes.int64(1 + _TABLE_RING)
            )
            marker = make_tensor(
                make_pointer(dtypes.uint32, dtypes.int64(landing), MemLoc.GM),
                make_layout((1,)),
            )
            word = dtypes.uint32(cbd.scalar.load_bypass(marker.ptr(0)))
            while word != epoch:
                cbd.vec_busy_wait(marker[0], word, cmp=cbd.CmpOp.EQ)
                word = dtypes.uint32(cbd.scalar.load_bypass(marker.ptr(0)))
        return head, cq_tail, sq_tail

    @jit
    def _peer_base(self, ctx, peer_compact, g):
        """landing 槽内对端 peer 的第 g 组贡献段基址（u64 GM 读）。"""
        landing = (
            ctx_field_u64(ctx, _CTX_LOCAL_WS)
            + dtypes.uint64(HEAP_BASE)
            + dtypes.uint64(self._copy_off)
            + dtypes.uint64(_TABLE_STRIDE)
            * dtypes.uint64(peer_compact + 1 + _TABLE_RING)
        )
        slot = make_tensor(
            make_pointer(dtypes.uint64, dtypes.int64(landing), MemLoc.GM),
            make_layout((4,)),
        )
        return dtypes.uint64(slot[dtypes.int64(g) + dtypes.int64(1)])

    @jit
    def _ws_read_i64(self, base, elem_off):
        """plan workspace 表 i64 元素的 GM 标量读（load_bypass）。"""
        t = make_tensor(
            make_pointer(
                dtypes.int64,
                base + dtypes.uint64(elem_off) * dtypes.uint64(8),
                MemLoc.GM,
            ),
            make_layout((1,)),
        )
        return dtypes.int64(cbd.scalar.load_bypass(t.ptr(0)))

    @jit
    def _det_bounds_read(self, bounds_base, blk):
        """本块的等负载 tile 区间 [begin, end)。

        host 加权 tile 分区（_weighted_block_bounds + WQE 合并对齐）逐值
        预计算的界表（(blocks+1) 个 int64 界）直读 2 笔——分区等价是归并
        序逐位等价的前提（区间改变会改 tile→块归属从而改折叠序），界表
        由 host 按同构公式切出（reduce_grad.py，etc 键缓存）。
        """
        begin = self._ws_read_i64(bounds_base, blk)
        end = self._ws_read_i64(bounds_base, blk + dtypes.int64(1))
        return begin, end

    @jit
    def _det_read_j(self, order_base, rep_base, i, p_actual, my_rank, rank_size):
        """etc_inv[i, p_actual] 的 plan workspace 双表直读（load_bypass）。

        返回 int64 的 j（<0 = 无映射）：order[e, p] ≥ _ORDER_FIRST_REPLICA
        时取 rep_slot[p, i]，否则 -1（与 host etc_inv 构建逐位同构——
        8/8 rank 逐位全等板上实证）。逐 tile 消费/发射侧各查一次——
        GM 标量读 ~百 ns 级，全表 DCache 驻留后随查随取。
        """
        epn = dtypes.int64(self._epn)
        e = my_rank * epn + i
        o_t = make_tensor(
            make_pointer(
                dtypes.int32,
                order_base + dtypes.uint64(e * rank_size + p_actual) * dtypes.uint64(4),
                MemLoc.GM,
            ),
            make_layout((1,)),
        )
        ord_val = dtypes.int32(cbd.scalar.load_bypass(o_t.ptr(0)))
        j = dtypes.int64(-1)
        if ord_val >= dtypes.int32(_ORDER_FIRST_REPLICA):
            r_t = make_tensor(
                make_pointer(
                    dtypes.int32,
                    rep_base + dtypes.uint64(p_actual * epn + i) * dtypes.uint64(4),
                    MemLoc.GM,
                ),
                make_layout((1,)),
            )
            j = dtypes.int64(cbd.scalar.load_bypass(r_t.ptr(0)))
        return j

    @jit
    def _det_build_peer_row(
        self,
        order_base,
        rep_base,
        i,
        my_rank,
        rank_size,
        ub_peer_compact,
        ub_peer_j,
    ):
        """压缩本行的贡献 peer 集合（保持 rank 升序）。"""
        count = dtypes.int32(0)
        for p_actual in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(rank_size), dtypes.int64(1)
        ):
            if p_actual != my_rank:
                j = self._det_read_j(
                    order_base, rep_base, i, p_actual, my_rank, rank_size
                )
                if j >= dtypes.int64(0):
                    if p_actual < my_rank:
                        ub_peer_compact[dtypes.int64(count)] = dtypes.int32(p_actual)
                    else:
                        ub_peer_compact[dtypes.int64(count)] = dtypes.int32(
                            p_actual - dtypes.int64(1)
                        )
                    ub_peer_j[dtypes.int64(count)] = dtypes.int32(j)
                    count = count + dtypes.int32(1)
        return count

    @jit
    def _det_wait_peer_flags(self, ctx, my_rank, epoch):
        """等全部 peer 的入槽 flag（本块逐 peer 远读：对端 kernel 启动即
        其流序在前的 host 副本区写入已完成——保护上轮远读与本轮覆写
        不重叠）。"""
        rank_size = int(self._rank_size)
        for p in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(rank_size), dtypes.int64(1)
        ):
            if p != my_rank:
                spin_u32_ge_ws(
                    ctx_field_u64(ctx, _CTX_LOCAL_WS),
                    dtypes.uint64(HEAP_BASE + BAR_FLAGS_OFF)
                    + dtypes.uint64(p) * dtypes.uint64(4),
                    epoch,
                )

    @jit
    def _det_ring_slot_addr_w(self, ctx, g, s):
        """落点环槽的 GM 绝对地址（u64）——贡献计数取模。

        槽序号 ``s`` 为贡献计数（发射侧先发、消费侧同序重放，两侧计数
        天然对齐），``s mod S_ring``（S_ring = (W+2K)×(rank_size−1)）。
        等宽组：计数为块内跨 tile 全局值，落点 = 块私有单区 + 槽号 × 统
        一槽距——发射领先恰 W 个 tile ⇒ 计数回绕复用的槽恒属已完成消
        费的 tile（vf 消费先于引擎覆写——跨管序由 tile 首 seed 全栅栏
        与 pipe 依赖共同保证）。变宽组：计数为本组独立值（发射/消费两
        侧镜像），落点 = 块私有区组子区基（grp_ring_off[g]）+ 槽号 ×
        组槽距——组子区互不重叠（跨组碰撞构造性消除），组内 pitch 恒
        一致（原回绕安全论证组内完整恢复）。
        """
        ring_base = (
            ctx_field_u64(ctx, _CTX_LOCAL_WS)
            + dtypes.uint64(HEAP_BASE)
            + dtypes.uint64(self._ring_off)
        )
        blk = dtypes.int64(get_block_idx())
        s_ring = dtypes.int64(int(self._s_ring))
        slot = s - (s // s_ring) * s_ring
        addr = (
            ring_base
            + dtypes.uint64(blk) * dtypes.uint64(int(self._ring_stride))
            + dtypes.uint64(slot) * dtypes.uint64(int(self._slot_pitch[g]))
        )
        if const_expr(bool(self._var_ring)):
            addr = addr + dtypes.uint64(int(self._grp_ring_off[g]))
        return addr

    @jit
    def _det_tile_issue_wdp(
        self,
        ctx,
        c,
        g,
        n_valid,
        ub_peer_compact,
        ub_peer_j,
        my_rank,
        pack_table,
        wqe_rb,
        jq,
        head,
        batched,
        s_issue0,
        s_issue1,
        s_issue2,
        i,
        mesh_pack_table,
        ub_pair_q,
        ub_pair_head,
        ub_plane,
        win_seq,
        ub_mesh_covered,
        ub_mesh_batch,
    ):
        """发射领先窗的 tile 发射侧：INNER 直读落计数环槽 + NOP 盖帽不等待。

        ``t < n_valid`` 且 ``j ≥ 0`` 才发射、t 升序、SQE 编码同批口径；
        收口时机：NOP 盖帽后单次 flush 发布即返回——CQE 等待（drain）
        后置到该 tile 的消费
        边界（``ub_covered`` 账本记盖帽后 head，主循环消费侧取用）。
        环槽数按贡献计数分配（``s_issue`` 单调推进，消费侧 ``s_consume``
        同序重放对齐；等宽组为块内全局计数、变宽组为本组计数——计数
        入参/返回按组三槽携带，g 槽位读写）。``urma_ensure_space`` 不调
        用——滑窗形态的 SQ 在飞上界为 W 个 tile 的 WQE（W × (n_valid+1)/K，
        上限 W=128 时 1024 笔），远低于回收阈值。无贡献 tile（n_valid=0）
        不发射不盖帽不产 CQE。返回携带后的发射游标与计数。

        WQE 合并（``wqe_merge_k = K ≥ 2``）：组首 tile（块内 tile 序对
        齐到 K——host 侧块界上取整保证组不跨块）把本组 K 个 tile 的同
        peer 贡献并单笔 URMA 读：远端行段天然连续（同 peer 行内
        c..c+K−1 tile 相邻），落点为 K 连续槽（槽距 = 组 chunk 字节宽，
        组内槽布局为 t×K+j）；组内非首 tile 不发射不盖帽不推进——其贡
        献已由组首 WQE 携带、到达证明由组首 NOP 的 CQE 覆盖（发射先于
        盖帽）。组分配按组对齐回绕（组槽 span = n_valid×K ≤ S_ring，
        不跨环尾）。WQE 笔数与 NOP 数随 K 缩减（RTT 主导区按笔数计
        费）。返回携带后的发射游标与计数。
        """

        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_issue = s_issue0
            elif const_expr(g == 1):
                s_issue = s_issue1
            else:
                s_issue = s_issue2
        else:
            s_issue = s_issue0
        if const_expr(int(self._wqe_merge_k) >= 2):
            merge_k = int(self._wqe_merge_k)
            j_grp = c - (c // merge_k) * merge_k
            if n_valid > dtypes.int32(0) and j_grp == dtypes.int64(0):
                s_ring = dtypes.int64(int(self._s_ring))
                span = dtypes.int64(n_valid) * dtypes.int64(merge_k)
                if s_issue + span > s_ring:
                    s_issue = dtypes.int64(0)
                # —— per-contributor 双平面分流（候选法则放宽）：
                # 组头内逐贡献者 t 独立判定平面位——段位 seg_t =
                # grp×n_valid + t 的 Bresenham 段级交错（host 配比表
                # (i, g) 行 s 序 = segs_g×n_valid：每 (组, 贡献者) 胞一
                # 段，段体积 = 组 chunk×K 字节，每段唯一源 peer）。
                # mesh 命中且 peer 有 mesh 连接 → per-t K 合并 WQE 走该
                # peer 的 per-pair 连接（落点环槽与共享形态同式
                # s_issue+t×K——两平面写同一槽布局，消费侧折叠序与平面
                # 选择无关＝加法序不变）；否则共享面 per-t 批。covered
                # 账本 per-(window, peer)：发射按 (tile 序 mod (W+1))×R
                # + peer 记目标盖帽序，消费同键逐 peer drain 至本 peer
                # 目标序（不跨 peer 等待——无互等死锁）。
                any_shared = dtypes.int64(0)
                plane_m = dtypes.int64(0)
                plane_s = dtypes.int64(1)
                if const_expr(self._dualplane):
                    plane_off = dtypes.int64((i * 3 + g) * 2)
                    plane_m = dtypes.int64(ub_plane[plane_off])
                    plane_s = dtypes.int64(ub_plane[plane_off + dtypes.int64(1)])
                for t in cannbotdsl.range(
                    dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
                ):
                    j_i = dtypes.int64(ub_peer_j[t])
                    go_mesh_t = False
                    if const_expr(self._dualplane):
                        if plane_m > dtypes.int64(0) and j_i >= dtypes.int64(0):
                            seg_t = (c // dtypes.int64(merge_k)) * dtypes.int64(
                                n_valid
                            ) + dtypes.int64(t)
                            hi = ((seg_t + dtypes.int64(1)) * plane_m) // plane_s
                            lo = (seg_t * plane_m) // plane_s
                            if hi > lo:
                                go_mesh_t = True
                                # 无 mesh 连接的贡献者段强制共享面
                                # （host 模型与 kernel 双侧一致）——表行
                                # 序为原始 rank（pack_state 契约），compact
                                # 段序先换算
                                peer_chk = dtypes.int64(ub_peer_compact[t])
                                if peer_chk >= my_rank:
                                    peer_chk = peer_chk + dtypes.int64(1)
                                if dtypes.uint64(
                                    ub_pair_q[peer_chk, 1]
                                ) == dtypes.uint64(0):
                                    go_mesh_t = False
                    if go_mesh_t:
                        # mesh 面（第二平面）：per-t K 合并 WQE（INNER
                        # 批内笔——盖帽按 (peer) 攒批：批内计数满
                        # DOORBELL_EVERY 组盖帽 + 全管栅栏 + doorbell 一
                        # 次；covered 记目标盖帽序，消费边界截止冲刷兜
                        # 底悬置批——批龄无发射侧守卫，消费即 deadline）
                        chunk = int(self._chunks[g])
                        elem = 2 if (self._grad_bf16 or self._grad_fp16) else 4
                        slot_addr = self._det_ring_slot_addr_w(
                            ctx, g, s_issue + t * merge_k
                        )
                        peer_compact = dtypes.int64(ub_peer_compact[t])
                        base = self._peer_base(ctx, peer_compact, g)
                        remote_addr = base + dtypes.uint64(
                            j_i * int(self._row_bytes[g]) + c * chunk * elem
                        )
                        peer_rank = peer_compact
                        if peer_rank >= my_rank:
                            peer_rank = peer_rank + dtypes.int64(1)
                        head_m = dtypes.uint64(ub_pair_head[peer_rank])
                        sq_depth = dtypes.uint64(ub_pair_q[peer_rank, 1])
                        wqe = wqe_rb.next_write()
                        # slot_head_m = 本笔 WQE 的 SQ 槽位（submit 按笔
                        # 槽寻址；fill 返回推进后的 head——两变量约定）
                        slot_head_m = head_m
                        head_m = urma_pair_read_fill(
                            wqe,
                            mesh_pack_table,
                            peer_rank,
                            remote_addr,
                            slot_addr,
                            chunk * elem * merge_k,
                            slot_head_m,
                            sq_depth,
                            URMA_FLAG_INNER,
                            True,
                        )
                        urma_pair_submit(ub_pair_q, peer_rank, wqe, slot_head_m)
                        window_mod_m = dtypes.int64(int(self._cqe_window) + 1)
                        idx_m = win_seq - (win_seq // window_mod_m) * window_mod_m
                        ub_pair_head[peer_rank] = head_m
                        b4 = peer_rank * dtypes.int64(4)
                        cnt_m = dtypes.int64(ub_mesh_batch[b4]) + dtypes.int64(1)
                        if cnt_m == dtypes.int64(DOORBELL_EVERY):
                            head_m = urma_pair_cover_nop(
                                ub_pair_q, peer_rank, wqe_rb.next_write(), head_m
                            )
                            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                            cbd.scalar.data_barrier()
                            urma_pair_doorbell(ub_pair_q, peer_rank, head_m)
                            ub_pair_head[peer_rank] = head_m
                            ub_mesh_batch[b4] = dtypes.int64(0)
                            ub_mesh_batch[b4 + dtypes.int64(2)] = dtypes.int64(
                                ub_mesh_batch[b4 + dtypes.int64(2)]
                            ) + dtypes.int64(1)
                        else:
                            ub_mesh_batch[b4] = cnt_m
                        target_m = dtypes.int64(ub_mesh_batch[b4 + dtypes.int64(2)])
                        if dtypes.int64(ub_mesh_batch[b4]) > dtypes.int64(0):
                            target_m = target_m + dtypes.int64(1)
                        ub_mesh_covered[idx_m * int(self._rank_size) + peer_rank] = (
                            dtypes.uint64(target_m)
                        )
                    else:
                        if j_i >= dtypes.int64(0):
                            any_shared = dtypes.int64(1)
                            chunk = int(self._chunks[g])
                            elem = 2 if (self._grad_bf16 or self._grad_fp16) else 4
                            slot_addr = self._det_ring_slot_addr_w(
                                ctx, g, s_issue + t * merge_k
                            )
                            peer_compact = dtypes.int64(ub_peer_compact[t])
                            base = self._peer_base(ctx, peer_compact, g)
                            remote_addr = base + dtypes.uint64(
                                j_i * int(self._row_bytes[g]) + c * chunk * elem
                            )
                            peer_rank = peer_compact
                            if peer_rank >= my_rank:
                                peer_rank = peer_rank + dtypes.int64(1)
                            wqe = wqe_rb.next_write()
                            next_head = urma_read_fill(
                                wqe,
                                pack_table,
                                peer_rank,
                                remote_addr,
                                slot_addr,
                                chunk * elem * merge_k,
                                head,
                                jq,
                                URMA_FLAG_INNER,
                                True,
                            )
                            urma_submit(jq, wqe, head)
                            head = next_head
                            batched = batched + dtypes.int64(1)
                            if batched == dtypes.int64(DOORBELL_EVERY):
                                urma_flush(jq[_JQ_JETTY], head)
                                batched = dtypes.int64(0)
                if any_shared == dtypes.int64(1):
                    # 共享面贡献者存在才组尾盖帽（全 mesh 组无 NOP——
                    # CQE 产消平衡：消费侧 any_shared 同式复算跳过 drain）
                    head = urma_cover_nop(jq, wqe_rb.next_write(), head)
                    urma_flush(jq[_JQ_JETTY], head)
                s_issue = s_issue + dtypes.int64(n_valid) * dtypes.int64(merge_k)
        elif n_valid > dtypes.int32(0):
            for t in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
            ):
                j_i = dtypes.int64(ub_peer_j[t])
                if j_i >= dtypes.int64(0):
                    chunk = int(self._chunks[g])
                    elem = 2 if (self._grad_bf16 or self._grad_fp16) else 4
                    slot_addr = self._det_ring_slot_addr_w(ctx, g, s_issue)
                    peer_compact = dtypes.int64(ub_peer_compact[t])
                    base = self._peer_base(ctx, peer_compact, g)
                    remote_addr = base + dtypes.uint64(
                        j_i * int(self._row_bytes[g]) + c * chunk * elem
                    )
                    peer_rank = peer_compact
                    if peer_rank >= my_rank:
                        peer_rank = peer_rank + dtypes.int64(1)
                    wqe = wqe_rb.next_write()
                    next_head = urma_read_fill(
                        wqe,
                        pack_table,
                        peer_rank,
                        remote_addr,
                        slot_addr,
                        chunk * elem,
                        head,
                        jq,
                        URMA_FLAG_INNER,
                        True,
                    )
                    urma_submit(jq, wqe, head)
                    head = next_head
                    s_issue = s_issue + dtypes.int64(1)
                    batched = batched + dtypes.int64(1)
                    if batched == dtypes.int64(DOORBELL_EVERY):
                        urma_flush(jq[_JQ_JETTY], head)
                        batched = dtypes.int64(0)
            head = urma_cover_nop(jq, wqe_rb.next_write(), head)
            urma_flush(jq[_JQ_JETTY], head)
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_issue0 = s_issue
            elif const_expr(g == 1):
                s_issue1 = s_issue
            else:
                s_issue2 = s_issue
        else:
            s_issue0 = s_issue
        return head, batched, s_issue0, s_issue1, s_issue2

    @jit
    def _det_fold_blocks(
        self, ub_stage, ub_seed, ub_out, elem_base, slot_pitch, n_blocks, k_n
    ):
        """折叠累加单遍（多累加器分组展开）：``_FOLD_UNROLL`` 个 ``_VL``
        元素块一组，组内各块各持独立累加器。

        元素块是并行维度：块间元素互不相交，每块内加法序列恒为
        ``r = fp32(seed) → fp32(cast(slot_0)) → … → fp32(cast(slot_{k_n-1}))
        → 单次 RN``——与单块循环逐位一致（分块不重排任何元素的贡献
        序，组间无合并步骤）。分组展开的调度形态：组内 ``_FOLD_UNROLL``
        笔 seed/贡献载入先于对应 vadd 连发（载入延迟被组内其余块的
        vadd 流水掩盖，独立 vadd 链双发）。

        ``ub_stage`` 槽距 ``slot_pitch`` 元素（全量形态 = chunk，分段形
        态 = 段长）；``ub_seed``/``ub_out`` 以 ``elem_base`` 为本折叠段
        元素基（全量形态 = 0，分段形态 = 段基）。``n_blocks`` 为本段
        ``_VL`` 块数（编译期），``k_n`` 为贡献数（运行期）。尾块（非
        ``_FOLD_UNROLL`` 整数倍）走单块循环（同序单累加器）。
        """
        n_groups = int(n_blocks) // _FOLD_UNROLL
        n_main = n_groups * _FOLD_UNROLL
        n_tail = int(n_blocks) - n_main
        group_span = _FOLD_UNROLL * _VL
        base_elem = dtypes.int64(int(elem_base))
        pitch = dtypes.int64(int(slot_pitch))
        out_dt = dtypes.float16 if self._grad_fp16 else dtypes.bfloat16
        with vf(mode="simd"):
            full = full_mask()
            for grp in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_groups), dtypes.int64(1)
            ):
                loc = grp * dtypes.int64(group_span)
                seed0 = base_elem + loc
                seed1 = seed0 + dtypes.int64(_VL)
                seed2 = seed0 + dtypes.int64(2 * _VL)
                seed3 = seed0 + dtypes.int64(3 * _VL)
                slot0 = loc
                slot1 = loc + dtypes.int64(_VL)
                slot2 = loc + dtypes.int64(2 * _VL)
                slot3 = loc + dtypes.int64(3 * _VL)
                if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                    r0 = vload(ub_seed, seed0)
                    r1 = vload(ub_seed, seed1)
                    r2 = vload(ub_seed, seed2)
                    r3 = vload(ub_seed, seed3)
                else:
                    r0 = vcast(
                        vload_unpack(ub_seed, seed0, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    r1 = vcast(
                        vload_unpack(ub_seed, seed1, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    r2 = vcast(
                        vload_unpack(ub_seed, seed2, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    r3 = vcast(
                        vload_unpack(ub_seed, seed3, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                for k in cannbotdsl.range(dtypes.int64(0), k_n, dtypes.int64(1)):
                    if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                        koff0 = k * pitch + slot0
                        koff1 = k * pitch + slot1
                        koff2 = k * pitch + slot2
                        koff3 = k * pitch + slot3
                        r0 = vadd(r0, vload(ub_stage, koff0), mask=full)
                        r1 = vadd(r1, vload(ub_stage, koff1), mask=full)
                        r2 = vadd(r2, vload(ub_stage, koff2), mask=full)
                        r3 = vadd(r3, vload(ub_stage, koff3), mask=full)
                    else:
                        koff0 = k * pitch + slot0
                        koff1 = k * pitch + slot1
                        koff2 = k * pitch + slot2
                        koff3 = k * pitch + slot3
                        l0 = vload_unpack(
                            ub_stage, koff0, unpack_mode=UnpackMode.B16_TO_B32
                        )
                        l1 = vload_unpack(
                            ub_stage, koff1, unpack_mode=UnpackMode.B16_TO_B32
                        )
                        l2 = vload_unpack(
                            ub_stage, koff2, unpack_mode=UnpackMode.B16_TO_B32
                        )
                        l3 = vload_unpack(
                            ub_stage, koff3, unpack_mode=UnpackMode.B16_TO_B32
                        )
                        r0 = vadd(r0, vcast(l0, dtypes.float32, mask=full), mask=full)
                        r1 = vadd(r1, vcast(l1, dtypes.float32, mask=full), mask=full)
                        r2 = vadd(r2, vcast(l2, dtypes.float32, mask=full), mask=full)
                        r3 = vadd(r3, vcast(l3, dtypes.float32, mask=full), mask=full)
                if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                    vstore(ub_out, seed0, r0, full)
                    vstore(ub_out, seed1, r1, full)
                    vstore(ub_out, seed2, r2, full)
                    vstore(ub_out, seed3, r3, full)
                else:
                    vstore_pack(
                        ub_out,
                        dtypes.int32(seed0),
                        vcast(r0, out_dt, mask=full, rounding=RoundingMode.RN),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        ub_out,
                        dtypes.int32(seed1),
                        vcast(r1, out_dt, mask=full, rounding=RoundingMode.RN),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        ub_out,
                        dtypes.int32(seed2),
                        vcast(r2, out_dt, mask=full, rounding=RoundingMode.RN),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vstore_pack(
                        ub_out,
                        dtypes.int32(seed3),
                        vcast(r3, out_dt, mask=full, rounding=RoundingMode.RN),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
            for blk in cannbotdsl.range(
                dtypes.int64(n_main), dtypes.int64(n_main + n_tail), dtypes.int64(1)
            ):
                loc = blk * dtypes.int64(_VL)
                seed0 = base_elem + loc
                if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                    r = vload(ub_seed, seed0)
                else:
                    r = vcast(
                        vload_unpack(ub_seed, seed0, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                for k in cannbotdsl.range(dtypes.int64(0), k_n, dtypes.int64(1)):
                    koff = k * pitch + loc
                    if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                        r = vadd(r, vload(ub_stage, koff), mask=full)
                    else:
                        r = vadd(
                            r,
                            vcast(
                                vload_unpack(
                                    ub_stage, koff, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            ),
                            mask=full,
                        )
                if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                    vstore(ub_out, seed0, r, full)
                else:
                    vstore_pack(
                        ub_out,
                        dtypes.int32(seed0),
                        vcast(r, out_dt, mask=full, rounding=RoundingMode.RN),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )

    @jit
    def _det_fold_seed_expand(self, ub_seed, ub_acc, n_elems):
        """批次接力形态的 seed 展开：grad dtype seed → fp32 acc（逐元素
        保值——与折叠遍 seed 载入同款 unpack+vcast 转换）。

        仅 16 位路径调用（fp32 下 acc 与 seed 同 buffer 别名，无需展开）；
        ``n_elems`` 为编译期元素数（= 组 chunk）。
        """
        with vf(mode="simd"):
            full = full_mask()
            for off in range_constexpr(0, int(n_elems), _VL):
                vstore(
                    ub_acc,
                    dtypes.int64(off),
                    vcast(
                        vload_unpack(
                            ub_seed,
                            dtypes.int64(off),
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    ),
                    full,
                )

    @jit
    def _det_fold_acc_batch(self, ub_stage, ub_acc, slot_pitch, n_blocks, n_b):
        """批次接力形态的单批折叠：acc fp32 + 本批贡献（k 升序）→ acc。

        槽距 ``slot_pitch`` 元素（= 组 chunk）；``n_b`` 为本批贡献数
        （运行期 ≤ 暂存槽数）。逐元素加法序列与本批在全量折叠中的片段
        完全一致（fp32 vadd 链按槽序）；acc 批间经 UB 往返保值（fp32
        存取无损），fp32 路径 acc 即 seed/out 别名（读改写同址、程序序
        保序）。
        """
        pitch = dtypes.int64(int(slot_pitch))
        with vf(mode="simd"):
            full = full_mask()
            for blk in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(int(n_blocks)), dtypes.int64(1)
            ):
                loc = blk * dtypes.int64(_VL)
                r = vload(ub_acc, loc)
                for k in cannbotdsl.range(dtypes.int64(0), n_b, dtypes.int64(1)):
                    koff = k * pitch + loc
                    if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                        r = vadd(r, vload(ub_stage, koff), mask=full)
                    else:
                        r = vadd(
                            r,
                            vcast(
                                vload_unpack(
                                    ub_stage, koff, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            ),
                            mask=full,
                        )
                vstore(ub_acc, loc, r, full)

    @jit
    def _det_fold_acc_rn(self, ub_acc, ub_out, n_elems):
        """批次接力形态的终轮收口：fp32 acc → 单次 RN → grad dtype
        ``ub_out``（与全量折叠的终轮同款舍入——逐位一致）。

        仅 16 位路径调用（fp32 下 out 与 acc 别名，无需收口）。
        """
        out_dt = dtypes.float16 if self._grad_fp16 else dtypes.bfloat16
        with vf(mode="simd"):
            full = full_mask()
            for off in range_constexpr(0, int(n_elems), _VL):
                vstore_pack(
                    ub_out,
                    dtypes.int32(off),
                    vcast(
                        vload(ub_acc, dtypes.int64(off)),
                        out_dt,
                        mask=full,
                        rounding=RoundingMode.RN,
                    ),
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def _det_tile_consume_fold(
        self,
        reals,
        ctx,
        i,
        g,
        c,
        seq,
        n_valid,
        ub_s0,
        ub_acc,
        ub_seed,
        ub_out,
        ub_peer_j,
        ub_covered,
        jq,
        cq_tail,
        sq_tail,
        s_consume0,
        s_consume1,
        s_consume2,
        s_grp0,
        s_grp1,
        s_grp2,
        my_rank,
        ub_peer_compact,
        ub_pair_q,
        ub_pair_head,
        ub_pair_cq_tail,
        ub_pair_sq_tail,
        ub_plane,
        ub_mesh_covered,
        ub_mesh_batch,
        wqe_rb,
    ):
        """发射领先窗的 tile 消费侧（折叠形态）：drain → 拉贡献批 →
        寄存器驻留单遍累加 → 单次写回。

        ``n_valid > 0`` 才 drain；贡献按 t 升序 = peer 升序入暂存槽，折
        叠遍按槽序累加；``s_consume`` 仅有效 t 推进——与发射侧逐 tile
        对齐（WQE 合并形态下计数由主循环按组持有——组首依发射侧同款
        回绕规则分配 ``n_valid×K`` 槽，``s_grp`` 为组基镜像；等宽组为
        块内全局计数、变宽组为本组计数——计数/组基入参按组三槽携带，
        g 槽位读写）。消费体：

        - 拉贡献 MTE2 批前置：逐笔 GM 计数环槽 → 暂存区连续槽（``k_n``
          槽，槽序即贡献序），全栅栏后单遍折叠；贡献数超出暂存槽数
          （``fold_staging_slots`` 收缩时）走批次接力——逐批「拉 ≤ S 笔
          入槽 → 全栅栏 → 折叠入 fp32 acc」（``_det_fold_acc_batch``），
          批间 acc 经 UB 往返保值（fp32 存取无损），批内槽序为全局贡献
          序的连续段——逐元素加法序与单批全量逐位一致，末批后单次 RN
          收口（``_det_fold_acc_rn``）；
        - seed / 累加 / 写回三段折叠为一条 vf 链（``_det_fold_blocks``
          多累加器分组展开）：逐 ``_VL`` 元素块 ``r = fp32(seed)`` → 逐
          贡献 ``fp32(cast(unpack(slot_k)))`` 升序累加 → 单次 RN cast +
          pack 写出——累加器全程驻留矢量寄存器不经 UB 往返。

        逐元素算术序：seed → peer 升序贡献 → 终轮一次 RN 舍入；UB 往
        返（fp32 存取）保值，寄存器驻留仅消除往返开销不改加法序列。全
        栅栏位点：拉拷贝落定先于 vf 读；前一 tile 的 MTE3 写回读毕先于
        本 tile vf 对 ``ub_out`` 的写。WQE 合并形态下 drain 仅组首 tile
        执行（组内非首 tile 无 NOP——CQE 产消平衡）。返回携带后的队列
        游标与消费计数。
        """

        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_consume = s_consume0
                s_grp = s_grp0
            elif const_expr(g == 1):
                s_consume = s_consume1
                s_grp = s_grp1
            else:
                s_consume = s_consume2
                s_grp = s_grp2
        else:
            s_consume = s_consume0
            s_grp = s_grp0
        # 携带量与取点基准均函数顶初始化）
        window_mod = dtypes.int64(int(self._cqe_window) + 1)
        idx = seq - (seq // window_mod) * window_mod
        # WQE 合并形态：组内非首 tile 无 NOP（盖帽由组首承担）——CQE 产
        # 消平衡要求 drain 仅组首执行（每 NOP 一 CQE、每 drain 消一；
        # 非首 tile 的数据到达已由组首 drain 的 CQE 证明）
        drain_ok = const_expr(int(self._wqe_merge_k) < 2)
        if not drain_ok:
            mk_drain = int(self._wqe_merge_k)
            j_grp_drain = c - (c // mk_drain) * mk_drain
            drain_ok = j_grp_drain == dtypes.int64(0)
        if n_valid > dtypes.int32(0) and drain_ok:
            # —— per-contributor drain（候选法则放宽，发射侧同式复算）：
            # 逐贡献者 t 独立判定平面位（段位 grp×n_valid + t 的
            # Bresenham + mesh 连接校验——与发射侧逐字同式，两侧决策
            # 同表同序恒一致）；mesh 段逐 peer drain 至本 peer 目标盖帽
            # 序（per-(window, peer) covered 账本同键读），共享段组尾
            # drain_cover。全 mesh 组无共享 WQE——跳过共享 drain（CQE
            # 产消平衡）。
            any_shared = dtypes.int64(0)
            plane_m = dtypes.int64(0)
            plane_s = dtypes.int64(1)
            mk_dp = int(self._wqe_merge_k)
            # 组相对 c（与发射侧同式——Bresenham 段序在组内；消费入参 c
            # 已为组相对（调用点按组区间传 tile_in_row−start_g），直用不
            # 再减组起点——双减会使 g≥1 组段位落入负值区间，与发射侧
            # 同计数不同位置（平面判定错位：mesh 段 CQE 漏 drain 的在飞
            # 堆积 / 错段冲刷两链均指向 SQ/CQ 编址违规）
            c_grp = c
            if const_expr(self._dualplane):
                plane_off = dtypes.int64((i * 3 + g) * 2)
                plane_m = dtypes.int64(ub_plane[plane_off])
                plane_s = dtypes.int64(ub_plane[plane_off + dtypes.int64(1)])
            for t in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
            ):
                j_i = dtypes.int64(ub_peer_j[t])
                go_mesh_t = False
                # K≥2 同扇门：发射侧 mesh 分流在 wqe_merge_k >= 2 门内，
                # 消费侧判定同扇（K=1 双平面恒共享面——两侧一致，见
                # __init__ _dualplane_merge 注释）
                if const_expr(self._dualplane_merge):
                    if plane_m > dtypes.int64(0) and j_i >= dtypes.int64(0):
                        seg_dp_t = (c_grp // dtypes.int64(mk_dp)) * dtypes.int64(
                            n_valid
                        ) + dtypes.int64(t)
                        hi_dp = ((seg_dp_t + dtypes.int64(1)) * plane_m) // plane_s
                        lo_dp = (seg_dp_t * plane_m) // plane_s
                        if hi_dp > lo_dp:
                            go_mesh_t = True
                            # 无 mesh 连接的贡献者段强制共享面——表行序
                            # 为原始 rank（pack_state 契约），compact 段
                            # 序先换算
                            peer_chk = dtypes.int64(ub_peer_compact[t])
                            if peer_chk >= my_rank:
                                peer_chk = peer_chk + dtypes.int64(1)
                            if dtypes.uint64(ub_pair_q[peer_chk, 1]) == dtypes.uint64(
                                0
                            ):
                                go_mesh_t = False
                if go_mesh_t:
                    if const_expr(self._dualplane):
                        # mesh 段消费侧：到达证明 = 本段所在批的盖帽 CQE
                        # （covered per-(window, peer) 同键读目标盖帽序）；
                        # 批悬置未盖帽时消费边界截止冲刷（发射/消费同块
                        # UB 状态，零发射路径开销；消费即 deadline 无死
                        # 锁）。const 门隔离共享形态构建（go_mesh 运行期
                        # 分支在 while 体下不可折叠——占位 ub_pair_q 的
                        # 2-D 访问不得进共享形态编译）。
                        peer_compact = dtypes.int64(ub_peer_compact[t])
                        peer_rank = peer_compact
                        if peer_rank >= my_rank:
                            peer_rank = peer_rank + dtypes.int64(1)
                        target_m = dtypes.int64(
                            ub_mesh_covered[idx * int(self._rank_size) + peer_rank]
                        )
                        b4c = peer_rank * dtypes.int64(4)
                        if target_m > dtypes.int64(
                            ub_mesh_batch[b4c + dtypes.int64(2)]
                        ):
                            # 批悬置未盖帽——截止冲刷（NOP 盖帽 + 全管栅
                            # 栏 + doorbell + 盖帽计数入账；批悬置计数归零）
                            head_c = dtypes.uint64(ub_pair_head[peer_rank])
                            head_c = urma_pair_cover_nop(
                                ub_pair_q, peer_rank, wqe_rb.next_write(), head_c
                            )
                            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                            cbd.scalar.data_barrier()
                            urma_pair_doorbell(ub_pair_q, peer_rank, head_c)
                            ub_pair_head[peer_rank] = head_c
                            ub_mesh_batch[b4c] = dtypes.int64(0)
                            ub_mesh_batch[b4c + dtypes.int64(2)] = target_m
                        cq_p = dtypes.uint64(ub_pair_cq_tail[peer_rank])
                        sq_p = dtypes.uint64(ub_pair_sq_tail[peer_rank])
                        while (
                            dtypes.int64(ub_mesh_batch[b4c + dtypes.int64(3)])
                            < target_m
                        ):
                            cq_p, sq_p = urma_pair_drain_one(
                                ub_pair_q, peer_rank, cq_p, sq_p
                            )
                            ub_mesh_batch[b4c + dtypes.int64(3)] = dtypes.int64(
                                ub_mesh_batch[b4c + dtypes.int64(3)]
                            ) + dtypes.int64(1)
                        ub_pair_cq_tail[peer_rank] = cq_p
                        ub_pair_sq_tail[peer_rank] = sq_p
                else:
                    if j_i >= dtypes.int64(0):
                        any_shared = dtypes.int64(1)
            if any_shared == dtypes.int64(1):
                covered = ub_covered[idx]
                cq_tail, sq_tail = urma_drain_cover(jq, covered, cq_tail, sq_tail)
        chunk = int(self._chunks[g])
        n_c = int(self._sizes[g]) // chunk
        tile_idx = i * dtypes.int64(n_c) + c
        grad_dt = (
            dtypes.float16
            if self._grad_fp16
            else (dtypes.bfloat16 if self._grad_bf16 else dtypes.float32)
        )
        home_tile = tile_slice(reals[g], (chunk,), (tile_idx,))
        # 读策略 NOTALLOC_CI（GM→UB load 方向）：绕 L2 分配并丢弃同地址
        # 陈旧行——引擎写的环槽行不被陈旧 L2 行遮蔽
        _pull_opts = cbd.copy_options(l2_cache_ctl=6)
        # 全量前置形态：seed 入 UB（16 位经 seed 缓冲；fp32 直通
        # ——ub_seed/ub_out 在 fp32 下同为 acc 别名，折叠遍内先读
        # 后写同址、程序序保序）
        mem_copy(tile_slice(ub_seed, (chunk,), (0,)), home_tile, options=_pull_opts)
        # 有效贡献计数（拉取判同源：j_i ≥ 0）——槽数判定前置（贡
        # 献数 ≤ 暂存槽数走单批全量；超出走批次接力）
        k_total = dtypes.int64(0)
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
        ):
            j_i = dtypes.int64(ub_peer_j[t])
            if j_i >= dtypes.int64(0):
                k_total = k_total + dtypes.int64(1)
        if k_total <= dtypes.int64(int(self._fold_staging_slots)):
            # 单批全量：拉贡献批逐笔 GM 环槽 → 暂存区连续槽
            # （k_n = 有效贡献数；槽序 = t 升序 = peer 升序）
            k_n = dtypes.int64(0)
            for t in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
            ):
                j_i = dtypes.int64(ub_peer_j[t])
                if j_i >= dtypes.int64(0):
                    if const_expr(int(self._wqe_merge_k) >= 2):
                        mk = int(self._wqe_merge_k)
                        jg = c - (c // mk) * mk
                        slot_addr = self._det_ring_slot_addr_w(
                            ctx, g, s_grp + k_n * mk + jg
                        )
                    else:
                        slot_addr = self._det_ring_slot_addr_w(ctx, g, s_consume)
                    scratch = make_tensor(
                        make_pointer(grad_dt, dtypes.int64(slot_addr), MemLoc.GM),
                        make_layout((chunk,)),
                    )
                    mem_copy(
                        tile_slice(ub_s0, (chunk,), (k_n,)),
                        scratch,
                        options=_pull_opts,
                    )
                    if const_expr(int(self._wqe_merge_k) < 2):
                        s_consume = s_consume + dtypes.int64(1)
                    k_n = k_n + dtypes.int64(1)
            # 全栅栏：拉拷贝（MTE2）先于折叠 vf 读；前一 tile 写回
            # （MTE3）读毕先于本 tile vf 对 ub_out 的写——跨管序约束
            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
            cbd.scalar.data_barrier()
            # 折叠累加（多累加器分组展开）：r 驻留寄存器，逐块
            # seed → peer 升序贡献 → 单次 RN
            self._det_fold_blocks(ub_s0, ub_seed, ub_out, 0, chunk, chunk // _VL, k_n)
        else:
            # 批次接力（贡献数 > 暂存槽数）：逐批「拉 ≤ S 笔入槽 →
            # 全栅栏 → 折叠入 fp32 acc」——批内槽序与全局贡献序一
            # 致（批次窗口为贡献序列的连续段），acc 批间经 UB 往
            # 返保值（fp32 存取无损），逐元素加法序与单批全量折
            # 叠逐位一致；末批后单次 RN 收口
            if const_expr(self._grad_bf16 or self._grad_fp16):
                # seed 展开 → fp32 acc（16 位；fp32 下 acc 即
                # seed 别名，无需展开）
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                self._det_fold_seed_expand(ub_seed, ub_acc, chunk)
            stage_s = dtypes.int64(int(self._fold_staging_slots))
            n_batches = (k_total + stage_s - dtypes.int64(1)) // stage_s
            for b in cannbotdsl.range(dtypes.int64(0), n_batches, dtypes.int64(1)):
                k_lo = b * stage_s
                k_hi = k_lo + stage_s
                if k_hi > k_total:
                    k_hi = k_total
                # 全栅栏：前批折叠 vf（读暂存槽）与 seed 展开
                # （写 acc）排空先于本批 MTE2 覆写暂存槽
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                # 拉本批窗口 [k_lo, k_hi) 的贡献 → 暂存槽
                # [0, k_hi-k_lo)；K=1 时 s_consume 仅实际拉取笔
                # 推进（各贡献恰拉一次——全局计数与发射侧对齐不
                # 变），合并形态槽址由组基直接表达（无计数推进）
                k_cnt = dtypes.int64(0)
                for t in cannbotdsl.range(
                    dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
                ):
                    j_i = dtypes.int64(ub_peer_j[t])
                    if j_i >= dtypes.int64(0):
                        if k_cnt >= k_lo and k_cnt < k_hi:
                            if const_expr(int(self._wqe_merge_k) >= 2):
                                mk = int(self._wqe_merge_k)
                                jg = c - (c // mk) * mk
                                slot_addr = self._det_ring_slot_addr_w(
                                    ctx, g, s_grp + k_cnt * mk + jg
                                )
                            else:
                                slot_addr = self._det_ring_slot_addr_w(
                                    ctx, g, s_consume
                                )
                            scratch = make_tensor(
                                make_pointer(
                                    grad_dt,
                                    dtypes.int64(slot_addr),
                                    MemLoc.GM,
                                ),
                                make_layout((chunk,)),
                            )
                            mem_copy(
                                tile_slice(ub_s0, (chunk,), (k_cnt - k_lo,)),
                                scratch,
                                options=_pull_opts,
                            )
                            if const_expr(int(self._wqe_merge_k) < 2):
                                s_consume = s_consume + dtypes.int64(1)
                        k_cnt = k_cnt + dtypes.int64(1)
                # 全栅栏：本批拉拷贝（MTE2）先于折叠 vf 读
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                self._det_fold_acc_batch(
                    ub_s0, ub_acc, chunk, chunk // _VL, k_hi - k_lo
                )
            if const_expr(self._grad_bf16 or self._grad_fp16):
                # 终轮单次 RN：acc fp32 → grad dtype → ub_out
                self._det_fold_acc_rn(ub_acc, ub_out, chunk)
        # 单次写回 home chunk（折叠遍内已完成终轮 RN——此处纯搬出）
        mem_copy(home_tile, tile_slice(ub_out, (chunk,), (0,)))
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_consume0 = s_consume
            elif const_expr(g == 1):
                s_consume1 = s_consume
            else:
                s_consume2 = s_consume
        else:
            s_consume0 = s_consume
        return (cq_tail, sq_tail, s_consume0, s_consume1, s_consume2)

    @jit
    def _mesh_flush_pending(self, ub_pair_q, ub_pair_head, ub_mesh_batch, wqe_rb):
        """双平面 mesh 面残批盖帽（发射前沿耗尽/kernel 尾的批尾冲刷）。

        per-peer 批内计数非零即补一笔 NOP 盖帽 + 全管栅栏 + doorbell +
        盖帽计数入账——消费侧目标盖帽序（批悬置中的 tile 目标 = 盖帽
        计数+1）的到达保证。幂等：计数归零后本函数为 no-op。
        """
        rank_size = int(self._rank_size)
        for pi in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(rank_size), dtypes.int64(1)
        ):
            b4 = pi * dtypes.int64(4)
            cnt_m = dtypes.int64(ub_mesh_batch[b4])
            if cnt_m > dtypes.int64(0):
                head_m = dtypes.uint64(ub_pair_head[pi])
                head_m = urma_pair_cover_nop(ub_pair_q, pi, wqe_rb.next_write(), head_m)
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                urma_pair_doorbell(ub_pair_q, pi, head_m)
                ub_pair_head[pi] = head_m
                ub_mesh_batch[b4] = dtypes.int64(0)
                ub_mesh_batch[b4 + dtypes.int64(2)] = dtypes.int64(
                    ub_mesh_batch[b4 + dtypes.int64(2)]
                ) + dtypes.int64(1)

    @jit
    def _det_merge_tiles_wdp(
        self,
        reals,
        ctx,
        my_rank,
        epoch,
        order_base,
        rep_base,
        tile_begin,
        tile_end,
        ub_acc,
        ub_s0,
        ub_seed,
        ub_out,
        ub_peer_compact,
        ub_peer_j,
        ub_covered,
        pack_table,
        wqe_rb,
        jq,
        head,
        cq_tail,
        sq_tail,
        mesh_pack_table,
        ub_pair_q,
        ub_pair_head,
        ub_pair_cq_tail,
        ub_pair_sq_tail,
        ub_plane,
        ub_mesh_covered,
        ub_mesh_batch,
    ):
        """发射领先窗滑窗主循环（W 深）：prologue 发 W → 稳态消费 1 发 1
        → epilogue 排空。

        确定性归并序（头部屏障 → 批口径表拉取 → seed → peer 升序折叠
        → 单次写回 → kernel 尾收口）；相位拆分：发射侧跨 tile 领先 W
        连续推进（tile 边界 NOP 盖
        帽只记 head 进 ``ub_covered`` 环形账本，``W+1`` 项按 tile 序号取
        槽——issue 序号 k 的写恒晚于 k−(W+1) 的 drain 一个迭代），消费侧
        每迭代 drain 本 tile CQE → seed → 逐拍消费 → 写回，之后发射下
        一 tile（引擎在飞恒 ≤ W 个 tile——环槽复用只落在已消费 tile 上）。
        稳态吞吐 = max(通信, 消费+发射)。tile 序跨行时 compact peer 表按
        发射/消费各自行号重建（表内容仅依赖 etc_inv 行与 my_rank）。队列
        游标 ``(head, cq_tail, sq_tail)`` 跨 tile 循环携带（本 block 独占
        jetty）。
        kernel 尾收口同基线（NOP 盖帽 + 单次发布 + 批覆盖回收 + head
        写回）。
        """
        rank_size = int(self._rank_size)
        window = int(self._cqe_window)
        # ① 等全部 peer 的入槽 flag
        self._det_wait_peer_flags(ctx, my_rank, epoch)
        # —— 全 peer flag 收齐 ⇒ 对端表已发布——拉基址表进 landing 槽
        #    （批口径：全发-全等）
        head, cq_tail, sq_tail = self._fetch_peer_bases_batch(
            ctx, my_rank, epoch, pack_table, wqe_rb, jq, head, cq_tail, sq_tail
        )
        # ② tile 分区：tile_id 线性空间 [tile_begin, tile_end)，三段分派
        #    g/c（ngroups < 3 时尾段 start == tiles_per_row 恒不命中）
        tiles_per_row = dtypes.int64(self._tiles_per_row)
        window_mod = dtypes.int64(window + 1)
        start1 = dtypes.int64(self._group_tile_starts[1])
        start2 = dtypes.int64(self._group_tile_starts[2])
        total = tile_end - tile_begin
        row_in_buf = dtypes.int64(-1)
        n_valid_buf = dtypes.int32(0)
        # 贡献计数三槽（组位）：等宽组仅槽 0 活跃（块内全局计数——单
        # 环区共享计数流）；变宽组全槽活跃（组内独立计数——组子区独立
        # 计数流，发射/消费两侧镜像）。组基 s_grp 同布局（合并形态的组
        # 首槽基镜像，组内非首 tile 只读）。
        s_issue0 = dtypes.int64(0)
        s_issue1 = dtypes.int64(0)
        s_issue2 = dtypes.int64(0)
        s_consume0 = dtypes.int64(0)
        s_consume1 = dtypes.int64(0)
        s_consume2 = dtypes.int64(0)
        s_grp0 = dtypes.int64(0)
        s_grp1 = dtypes.int64(0)
        s_grp2 = dtypes.int64(0)
        batched = dtypes.int64(0)
        # —— prologue：先发 min(W, total) 个 tile（盖帽记账不等待）——
        prologue_n = dtypes.int64(window)
        if total < prologue_n:
            prologue_n = total
        for k in cannbotdsl.range(dtypes.int64(0), prologue_n, dtypes.int64(1)):
            tile_id = tile_begin + k
            i = tile_id // tiles_per_row
            tile_in_row = tile_id - i * tiles_per_row
            if i != row_in_buf:
                row_in_buf = i
                n_valid_buf = self._det_build_peer_row(
                    order_base,
                    rep_base,
                    i,
                    my_rank,
                    rank_size,
                    ub_peer_compact,
                    ub_peer_j,
                )
            if tile_in_row < start1:
                head, batched, s_issue0, s_issue1, s_issue2 = self._det_tile_issue_wdp(
                    ctx,
                    tile_in_row,
                    0,
                    n_valid_buf,
                    ub_peer_compact,
                    ub_peer_j,
                    my_rank,
                    pack_table,
                    wqe_rb,
                    jq,
                    head,
                    batched,
                    s_issue0,
                    s_issue1,
                    s_issue2,
                    i,
                    mesh_pack_table,
                    ub_pair_q,
                    ub_pair_head,
                    ub_plane,
                    k,
                    ub_mesh_covered,
                    ub_mesh_batch,
                )
            if tile_in_row >= start1 and tile_in_row < start2:
                head, batched, s_issue0, s_issue1, s_issue2 = self._det_tile_issue_wdp(
                    ctx,
                    tile_in_row - start1,
                    1,
                    n_valid_buf,
                    ub_peer_compact,
                    ub_peer_j,
                    my_rank,
                    pack_table,
                    wqe_rb,
                    jq,
                    head,
                    batched,
                    s_issue0,
                    s_issue1,
                    s_issue2,
                    i,
                    mesh_pack_table,
                    ub_pair_q,
                    ub_pair_head,
                    ub_plane,
                    k,
                    ub_mesh_covered,
                    ub_mesh_batch,
                )
            if tile_in_row >= start2:
                head, batched, s_issue0, s_issue1, s_issue2 = self._det_tile_issue_wdp(
                    ctx,
                    tile_in_row - start2,
                    2,
                    n_valid_buf,
                    ub_peer_compact,
                    ub_peer_j,
                    my_rank,
                    pack_table,
                    wqe_rb,
                    jq,
                    head,
                    batched,
                    s_issue0,
                    s_issue1,
                    s_issue2,
                    i,
                    mesh_pack_table,
                    ub_pair_q,
                    ub_pair_head,
                    ub_plane,
                    k,
                    ub_mesh_covered,
                    ub_mesh_batch,
                )
            if n_valid_buf > dtypes.int32(0):
                idx = k - (k // window_mod) * window_mod
                ub_covered[idx] = head
        # ③ 稳态 + epilogue：每迭代 drain/消费 1 个旧 tile，消费后再发
        #    1 个新 tile（在飞 ≤ W——环槽复用只落在已消费 tile）；末 W 迭
        #    代无新发（epilogue 排空）。
        for seq in cannbotdsl.range(dtypes.int64(0), total, dtypes.int64(1)):
            tile_id = tile_begin + seq
            i = tile_id // tiles_per_row
            tile_in_row = tile_id - i * tiles_per_row
            if i != row_in_buf:
                row_in_buf = i
                n_valid_buf = self._det_build_peer_row(
                    order_base,
                    rep_base,
                    i,
                    my_rank,
                    rank_size,
                    ub_peer_compact,
                    ub_peer_j,
                )
            # 折叠消费：drain 并入折叠体（CQE 等待后批拉贡献）；空 tile
            # 全跳（home 值即终值，逐位等价）
            if const_expr(int(self._wqe_merge_k) >= 2):
                # 合并形态组计数（主循环持有，消费体内只读）：组首
                # tile 按发射侧同款回绕规则分配本组 n_valid×K 槽——
                # 两侧计数同规则推进，组基/槽布局镜像一致（等宽组为全
                # 局计数；变宽组按本 tile 所属组的三槽计数持有）
                mk_c = int(self._wqe_merge_k)
                jg_c = tile_id - (tile_id // mk_c) * mk_c
                if n_valid_buf > dtypes.int32(0) and jg_c == dtypes.int64(0):
                    s_ring_c = dtypes.int64(int(self._s_ring))
                    span_c = dtypes.int64(n_valid_buf) * dtypes.int64(mk_c)
                    if const_expr(bool(self._var_ring)):
                        if tile_in_row < start1:
                            if s_consume0 + span_c > s_ring_c:
                                s_consume0 = dtypes.int64(0)
                            s_grp0 = s_consume0
                            s_consume0 = s_consume0 + span_c
                        if tile_in_row >= start1 and tile_in_row < start2:
                            if s_consume1 + span_c > s_ring_c:
                                s_consume1 = dtypes.int64(0)
                            s_grp1 = s_consume1
                            s_consume1 = s_consume1 + span_c
                        if tile_in_row >= start2:
                            if s_consume2 + span_c > s_ring_c:
                                s_consume2 = dtypes.int64(0)
                            s_grp2 = s_consume2
                            s_consume2 = s_consume2 + span_c
                    else:
                        if s_consume0 + span_c > s_ring_c:
                            s_consume0 = dtypes.int64(0)
                        s_grp0 = s_consume0
                        s_consume0 = s_consume0 + span_c
            if n_valid_buf > dtypes.int32(0):
                if tile_in_row < start1:
                    (
                        cq_tail,
                        sq_tail,
                        s_consume0,
                        s_consume1,
                        s_consume2,
                    ) = self._det_tile_consume_fold(
                        reals,
                        ctx,
                        i,
                        0,
                        tile_in_row,
                        seq,
                        n_valid_buf,
                        ub_s0,
                        ub_acc,
                        ub_seed,
                        ub_out,
                        ub_peer_j,
                        ub_covered,
                        jq,
                        cq_tail,
                        sq_tail,
                        s_consume0,
                        s_consume1,
                        s_consume2,
                        s_grp0,
                        s_grp1,
                        s_grp2,
                        my_rank,
                        ub_peer_compact,
                        ub_pair_q,
                        ub_pair_head,
                        ub_pair_cq_tail,
                        ub_pair_sq_tail,
                        ub_plane,
                        ub_mesh_covered,
                        ub_mesh_batch,
                        wqe_rb,
                    )
                if tile_in_row >= start1 and tile_in_row < start2:
                    (
                        cq_tail,
                        sq_tail,
                        s_consume0,
                        s_consume1,
                        s_consume2,
                    ) = self._det_tile_consume_fold(
                        reals,
                        ctx,
                        i,
                        1,
                        tile_in_row - start1,
                        seq,
                        n_valid_buf,
                        ub_s0,
                        ub_acc,
                        ub_seed,
                        ub_out,
                        ub_peer_j,
                        ub_covered,
                        jq,
                        cq_tail,
                        sq_tail,
                        s_consume0,
                        s_consume1,
                        s_consume2,
                        s_grp0,
                        s_grp1,
                        s_grp2,
                        my_rank,
                        ub_peer_compact,
                        ub_pair_q,
                        ub_pair_head,
                        ub_pair_cq_tail,
                        ub_pair_sq_tail,
                        ub_plane,
                        ub_mesh_covered,
                        ub_mesh_batch,
                        wqe_rb,
                    )
                if tile_in_row >= start2:
                    (
                        cq_tail,
                        sq_tail,
                        s_consume0,
                        s_consume1,
                        s_consume2,
                    ) = self._det_tile_consume_fold(
                        reals,
                        ctx,
                        i,
                        2,
                        tile_in_row - start2,
                        seq,
                        n_valid_buf,
                        ub_s0,
                        ub_acc,
                        ub_seed,
                        ub_out,
                        ub_peer_j,
                        ub_covered,
                        jq,
                        cq_tail,
                        sq_tail,
                        s_consume0,
                        s_consume1,
                        s_consume2,
                        s_grp0,
                        s_grp1,
                        s_grp2,
                        my_rank,
                        ub_peer_compact,
                        ub_pair_q,
                        ub_pair_head,
                        ub_pair_cq_tail,
                        ub_pair_sq_tail,
                        ub_plane,
                        ub_mesh_covered,
                        ub_mesh_batch,
                        wqe_rb,
                    )
            nxt = seq + dtypes.int64(window)
            if nxt < total:
                tile_id_n = tile_begin + nxt
                i_n = tile_id_n // tiles_per_row
                tir_n = tile_id_n - i_n * tiles_per_row
                if i_n != row_in_buf:
                    row_in_buf = i_n
                    n_valid_buf = self._det_build_peer_row(
                        order_base,
                        rep_base,
                        i_n,
                        my_rank,
                        rank_size,
                        ub_peer_compact,
                        ub_peer_j,
                    )
                if tir_n < start1:
                    head, batched, s_issue0, s_issue1, s_issue2 = (
                        self._det_tile_issue_wdp(
                            ctx,
                            tir_n,
                            0,
                            n_valid_buf,
                            ub_peer_compact,
                            ub_peer_j,
                            my_rank,
                            pack_table,
                            wqe_rb,
                            jq,
                            head,
                            batched,
                            s_issue0,
                            s_issue1,
                            s_issue2,
                            i_n,
                            mesh_pack_table,
                            ub_pair_q,
                            ub_pair_head,
                            ub_plane,
                            nxt,
                            ub_mesh_covered,
                            ub_mesh_batch,
                        )
                    )
                if tir_n >= start1 and tir_n < start2:
                    head, batched, s_issue0, s_issue1, s_issue2 = (
                        self._det_tile_issue_wdp(
                            ctx,
                            tir_n - start1,
                            1,
                            n_valid_buf,
                            ub_peer_compact,
                            ub_peer_j,
                            my_rank,
                            pack_table,
                            wqe_rb,
                            jq,
                            head,
                            batched,
                            s_issue0,
                            s_issue1,
                            s_issue2,
                            i_n,
                            mesh_pack_table,
                            ub_pair_q,
                            ub_pair_head,
                            ub_plane,
                            nxt,
                            ub_mesh_covered,
                            ub_mesh_batch,
                        )
                    )
                if tir_n >= start2:
                    head, batched, s_issue0, s_issue1, s_issue2 = (
                        self._det_tile_issue_wdp(
                            ctx,
                            tir_n - start2,
                            2,
                            n_valid_buf,
                            ub_peer_compact,
                            ub_peer_j,
                            my_rank,
                            pack_table,
                            wqe_rb,
                            jq,
                            head,
                            batched,
                            s_issue0,
                            s_issue1,
                            s_issue2,
                            i_n,
                            mesh_pack_table,
                            ub_pair_q,
                            ub_pair_head,
                            ub_plane,
                            nxt,
                            ub_mesh_covered,
                            ub_mesh_batch,
                        )
                    )
                if n_valid_buf > dtypes.int32(0):
                    idx_n = nxt - (nxt // window_mod) * window_mod
                    ub_covered[idx_n] = head
            else:
                # 发射前沿耗尽：mesh 残批冲刷（批龄守卫的前沿外补充——
                # 消费侧尾段 tile 的批盖帽保证；幂等——计数归零后 no-op；
                # const 门隔离共享形态构建——占位 ub_pair_q 不得进 2-D
                # pair 原语编译）
                if const_expr(self._dualplane):
                    self._mesh_flush_pending(
                        ub_pair_q, ub_pair_head, ub_mesh_batch, wqe_rb
                    )
        # ④ kernel 尾收口：NOP 盖帽后单次发布 + 批覆盖回收 + head 写回
        head = urma_cover_nop(jq, wqe_rb.next_write(), head)
        urma_flush(jq[_JQ_JETTY], head)
        cq_tail, sq_tail = urma_drain_cover(jq, head, cq_tail, sq_tail)
        cbd.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
        if const_expr(self._dualplane):
            # ⑤ 双平面 mesh 面尾收口：残批冲刷（前沿耗尽冲刷的防御重复
            # ——幂等）+ per-peer SQ tail 尾跳（批内 INNER 槽随批末 head
            # 一次回收——跨 kernel SQ 在飞不累积）+ per-peer head 写回 GM
            # （下次 launch 的 urma_pair_pack_state_addr 读回续用）。CQ 侧残余
            # 无存——消费侧按目标盖帽序逐笔 drain 全量对齐（末段 tile
            # 的目标即末批盖帽序）。
            self._mesh_flush_pending(ub_pair_q, ub_pair_head, ub_mesh_batch, wqe_rb)
            # per-peer SQ tail 尾跳（writeback 同款结构——jetty API 取
            # 尾槽指针，1-D UB 表访问全先例模式）。无连接行（sq_depth
            # 零值）跳过：零地址连接不解引用，零行无在飞 SQ 无 tail
            # 可跳——守卫键与发射/回收侧无连接判定同款
            for p in range_constexpr(MAX_R):
                if p < rank_size and dtypes.int64(p) != my_rank:
                    if dtypes.uint64(ub_pair_q[p, 1]) != dtypes.uint64(0):
                        jq_m, _h, _cq, _sq = urma_mesh_open_addr(
                            ctx_field_u64(ctx, _CTX_MESH_TABLE), dtypes.int64(p)
                        )
                        sq_tail_tensor = make_tensor(
                            jq_m[_JQ_JETTY].get_sq_tail_ptr(), make_layout((1,))
                        )
                        cbd.scalar.vec_store_bypass(
                            sq_tail_tensor.ptr(0),
                            dtypes.uint32(ub_pair_head[p]),
                        )
                        ub_pair_sq_tail[p] = dtypes.uint64(ub_pair_head[p])
            urma_pair_head_writeback_addr(
                ctx_field_u64(ctx, _CTX_MESH_TABLE),
                my_rank,
                ub_pair_q,
                ub_pair_head,
                rank_size,
            )
        # ⑥ 尾屏障折入（共享/双平面形态）：块完成会合 + 会合块写尾
        # flag/自旋——kernel 完成即全组完成（跨轮覆写保护等价）
        if const_expr(not self._pair_form):
            self._det_tail_barrier_fold(
                ctx,
                epoch,
                my_rank,
                rank_size,
                pack_table,
                wqe_rb,
                jq,
                head,
                cq_tail,
                sq_tail,
            )

    @jit
    def _det_tail_barrier_fold(
        self,
        ctx,
        epoch,
        my_rank,
        rank_size,
        pack_table,
        wqe_rb,
        jq,
        head,
        cq_tail,
        sq_tail,
    ):
        """尾屏障折入（共享连接形态）：块完成会合 + 会合块写尾 flag/自旋。

        跨轮覆写保护（独立 barrier kernel 的等价内联）：本 kernel 完成
        ⟺ 全组本轮 pull 完成。机制——每读块尾把 ``epoch+1`` 写入本 rank
        的块完成槽（``REDUCE_BLK_DONE_OFF`` 起 per-block 4B 槽，epoch 单调
        值——陈旧轮值天然不满足会合判据，免逐轮初始化）；会合块（块 0，
        只读轮询全部读块槽）收齐后经共享连接以 INNER WQE 把尾屏障
        ``epoch+1`` 直推全 peer 的 flag 槽（值源 = 槽 0——块 0 序首已写
        e+1）+ 单次 doorbell 发布 + head 再写回（含 flag WQE），随后
        自旋收齐全 peer 尾 flag（``≥ epoch+1``——头屏障写 e 恒不满足，
        跨轮间隙由计数推进 2 保证：tail_n = e+1 < head_{n+1} = e+2）。
        全部读块槽收齐 ⟹ 本 rank 全部拉取 WQE 已 drain（块尾收口先于
        槽写）；peer 尾 flag 落地 ⟹ peer 的全部拉取完成。无原子（槽单
        写者 + 会合者只读轮询）、无 kernel 内 grid 同步（仅 GM 槽轮询）。
        尾 flag 不落地则对端自旋空转——doorbell 后 flush 保证引擎可见。
        """
        ws = ctx_field_u64(ctx, _CTX_LOCAL_WS)
        my_rank_u64 = dtypes.uint64(my_rank)
        blk = dtypes.int64(get_block_idx())
        n_read = int(self._n_read)
        tail_epoch = epoch + dtypes.uint32(1)
        done_base = ws + dtypes.uint64(HEAP_BASE + REDUCE_BLK_DONE_OFF)
        # ① 块完成槽（bypass 写——多块同 cache line 不同 4B 槽，行回写
        #    互覆须 bypass；load_bypass 读者直取 L2）
        done_self = make_tensor(
            make_pointer(
                dtypes.uint32,
                dtypes.int64(done_base + dtypes.uint64(blk) * dtypes.uint64(4)),
                MemLoc.GM,
            ),
            make_layout((1,)),
        )
        cbd.scalar.vec_store_bypass(done_self.ptr(0), tail_epoch)
        if blk == dtypes.int64(0):
            # ② 会合：逐读块收齐（顺序自旋——迟到者主导，早到者即时通过）
            for j in cannbotdsl.range(
                dtypes.int64(1), dtypes.int64(n_read), dtypes.int64(1)
            ):
                slot_j = make_tensor(
                    make_pointer(
                        dtypes.uint32,
                        dtypes.int64(done_base + dtypes.uint64(j) * dtypes.uint64(4)),
                        MemLoc.GM,
                    ),
                    make_layout((1,)),
                )
                v = dtypes.uint32(cbd.scalar.load_bypass(slot_j.ptr(0)))
                while dtypes.int32(v - tail_epoch) < 0:
                    cbd.vec_busy_wait(slot_j[0], v, cmp=cbd.CmpOp.EQ)
                    v = dtypes.uint32(cbd.scalar.load_bypass(slot_j.ptr(0)))
            # ③ 尾 flag INNER 批写全 peer（值源 = 槽 0 的设备地址——已写
            #    e+1；4B 读由引擎执行，bypass 落 L2 后可见）
            flag_off = dtypes.uint64(HEAP_BASE + BAR_FLAGS_OFF) + my_rank_u64 * (
                dtypes.uint64(4)
            )
            epoch_src = dtypes.int64(done_base)
            head_start_fold = head
            for p in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(rank_size), dtypes.int64(1)
            ):
                if dtypes.uint64(p) != my_rank_u64:
                    head, cq_tail, sq_tail = urma_ensure_space(
                        jq, wqe_rb, head, cq_tail, sq_tail
                    )
                    wqe = wqe_rb.next_write()
                    slot_head = head
                    head = urma_fill_write(
                        wqe,
                        pack_table,
                        p,
                        flag_off,
                        epoch_src,
                        _EPOCH_FLAG_BYTES,
                        head,
                        jq,
                        URMA_FLAG_INNER,
                    )
                    urma_submit(jq, wqe, slot_head)
            if head != head_start_fold:
                urma_flush(jq[_JQ_JETTY], head)
                cbd.scalar.vec_store_bypass(jq[_JQ_HEAD_T].ptr(0), head)
            # ④ 自旋收齐全 peer 尾 flag（spin 复用——阈值 epoch+1）
            for p in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(rank_size), dtypes.int64(1)
            ):
                if dtypes.uint64(p) != my_rank_u64:
                    spin_u32_ge_ws(
                        ws,
                        dtypes.uint64(HEAP_BASE + BAR_FLAGS_OFF)
                        + dtypes.uint64(p) * dtypes.uint64(4),
                        tail_epoch,
                    )

    # ------------------------------------------------------------------
    # 队列面（per-pair 连接族形态，pair_form=True 经 __call__ 分流）——
    # 确定性归并序与共享形态逐位同构（折叠消费体/加权 tile 分区/落点
    # 环槽分配全部同式），仅发射/回收的队列面按连接族改写。
    # ------------------------------------------------------------------
    @jit
    def _fetch_peer_bases_pair(
        self,
        ctx,
        my_rank,
        epoch,
        mesh_pack_table,
        wqe_rb,
        ub_pair_q,
        ub_pair_head,
        ub_pair_cq_tail,
        ub_pair_sq_tail,
    ):
        """per-pair 表拉取：全部 peer「先发后等」（逐 peer FINAL 读 + 批发布）。

        每 peer 一笔 32B Read（FINAL——单笔即批、CQE 自含）落各自
        landing 槽（落点互异 ``copy_off + 32*(_TABLE_RING + compact + 1)``）；
        读源为对端第 ``epoch % _TABLE_RING`` 环槽（与共享形态同式）；
        发射侧一轮逐 peer fill+submit（head 经 UB 表按 peer 携带）后一次
        全管栅栏 + 逐 peer doorbell——全部读并发在飞；回收侧逐 peer
        urma_pair_drain_one 等各自 CQE。SQE 不变字查 mesh pack 表
        （peer 原始 rank 行——紧凑序在本函数换算）。轮次标记门随后逐
        peer 轮询（word0 == 本轮 epoch 方为本轮表——环槽化后精确等值
        门恒可终止；发布侧基址先写、轮次字末写，word0 命中即整行同轮
        落地）。发射侧为动态循环（不随 peer 数编译期展开——与共享形
        态同款防 kernel 体积失控）。
        """
        n_peer = int(self._rank_size - 1)
        ring_slot = epoch - (epoch // dtypes.uint32(_TABLE_RING)) * dtypes.uint32(
            _TABLE_RING
        )
        ws_base = (
            ctx_field_u64(ctx, _CTX_LOCAL_WS)
            + dtypes.uint64(HEAP_BASE)
            + dtypes.uint64(self._copy_off)
        )
        table_off = (
            dtypes.uint64(HEAP_BASE)
            + dtypes.uint64(self._copy_off)
            + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(ring_slot)
        )
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_peer), dtypes.int64(1)
        ):
            peer_rank = t
            if peer_rank >= my_rank:
                peer_rank = peer_rank + dtypes.int64(1)
            landing = ws_base + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(
                t + dtypes.int64(1 + _TABLE_RING)
            )
            head = dtypes.uint64(ub_pair_head[peer_rank])
            sq_depth = dtypes.uint64(ub_pair_q[peer_rank, 1])
            slot = wqe_rb.next_write()
            next_head = urma_pair_read_fill(
                slot,
                mesh_pack_table,
                peer_rank,
                table_off,
                landing,
                _TABLE_STRIDE,
                head,
                sq_depth,
                URMA_FLAG_FINAL,
                False,
            )
            urma_pair_submit(ub_pair_q, peer_rank, slot, head)
            ub_pair_head[peer_rank] = next_head
        # 批发布：全部 WQE 落 GM 后一次全管栅栏 + 逐 peer doorbell
        cbd.vec_pipe_barrier(cbd.PIPE.ALL)
        cbd.scalar.data_barrier()
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_peer), dtypes.int64(1)
        ):
            peer_rank = t
            if peer_rank >= my_rank:
                peer_rank = peer_rank + dtypes.int64(1)
            urma_pair_doorbell(ub_pair_q, peer_rank, ub_pair_head[peer_rank])
        # 回收侧：逐 peer 等本笔 CQE（每连接独立 CQ）
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_peer), dtypes.int64(1)
        ):
            peer_rank = t
            if peer_rank >= my_rank:
                peer_rank = peer_rank + dtypes.int64(1)
            cq_tail = dtypes.uint64(ub_pair_cq_tail[peer_rank])
            sq_tail = dtypes.uint64(ub_pair_sq_tail[peer_rank])
            cq_tail, sq_tail = urma_pair_drain_one(
                ub_pair_q, peer_rank, cq_tail, sq_tail
            )
            ub_pair_cq_tail[peer_rank] = cq_tail
            ub_pair_sq_tail[peer_rank] = sq_tail
        # 轮次标记门：word0 == epoch 即整行到达（与共享形态同判据）
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_peer), dtypes.int64(1)
        ):
            landing = ws_base + dtypes.uint64(_TABLE_STRIDE) * dtypes.uint64(
                t + dtypes.int64(1 + _TABLE_RING)
            )
            marker = make_tensor(
                make_pointer(dtypes.uint32, dtypes.int64(landing), MemLoc.GM),
                make_layout((1,)),
            )
            word = dtypes.uint32(cbd.scalar.load_bypass(marker.ptr(0)))
            while word != epoch:
                cbd.vec_busy_wait(marker[0], word, cmp=cbd.CmpOp.EQ)
                word = dtypes.uint32(cbd.scalar.load_bypass(marker.ptr(0)))

    @jit
    def _det_tile_issue_pair(
        self,
        ctx,
        c,
        g,
        n_valid,
        ub_peer_compact,
        ub_peer_j,
        my_rank,
        mesh_pack_table,
        wqe_rb,
        ub_pair_q,
        ub_pair_head,
        ub_mesh_covered,
        ub_mesh_batch,
        win_seq,
        s_issue0,
        s_issue1,
        s_issue2,
    ):
        """发射领先窗的 tile 发射侧（per-pair，INNER 批化）：每 (组, peer)
        一笔 K 合并 INNER 读，per-peer 攒批 DOORBELL_EVERY 盖帽发布。

        ``t < n_valid`` 且 ``j ≥ 0`` 才发射、t 升序；SQE 编码与共享形态
        逐字同式（K 合并段宽 / 环槽布局 s_issue + t*K / 组对齐回绕——
        加法序与环复用安全不受连接形态影响；等宽组为块内全局计数、变
        宽组为本组计数——计数入参/返回按组三槽携带，g 槽位读写）。批化
        协议（与双平面 mesh 面同款）：读全 INNER（零 CQE），per-peer 批
        内计数满 DOORBELL_EVERY 才 NOP 盖帽（单 CQE 覆盖批内前序 Relax
        WQE）+ 全管栅栏 + doorbell；盖帽计数入账，本 tile 目标盖帽序记
        per-(window, peer) covered 账本（``ub_mesh_covered``）——批悬置
        时目标 = 盖帽计数 + 1。批龄无发射侧守卫：低密度悬置批由消费边
        界截止冲刷兜底（``_det_tile_consume_fold_pair``），发射前沿耗尽
        与 kernel 尾另有幂等冲刷。SQ 深度 32768 对窗内 W 上界远裕。head
        游标经 UB 表按 peer 携带。返回推进后的发射计数。
        """

        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_issue = s_issue0
            elif const_expr(g == 1):
                s_issue = s_issue1
            else:
                s_issue = s_issue2
        else:
            s_issue = s_issue0
        window_mod_m = dtypes.int64(int(self._cqe_window) + 1)
        idx_m = win_seq - (win_seq // window_mod_m) * window_mod_m
        if const_expr(int(self._wqe_merge_k) >= 2):
            merge_k = int(self._wqe_merge_k)
            j_grp = c - (c // merge_k) * merge_k
            if n_valid > dtypes.int32(0) and j_grp == dtypes.int64(0):
                s_ring = dtypes.int64(int(self._s_ring))
                span = dtypes.int64(n_valid) * dtypes.int64(merge_k)
                if s_issue + span > s_ring:
                    s_issue = dtypes.int64(0)
                for t in cannbotdsl.range(
                    dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
                ):
                    j_i = dtypes.int64(ub_peer_j[t])
                    if j_i >= dtypes.int64(0):
                        chunk = int(self._chunks[g])
                        elem = 2 if (self._grad_bf16 or self._grad_fp16) else 4
                        slot_addr = self._det_ring_slot_addr_w(
                            ctx, g, s_issue + t * merge_k
                        )
                        peer_compact = dtypes.int64(ub_peer_compact[t])
                        base = self._peer_base(ctx, peer_compact, g)
                        remote_addr = base + dtypes.uint64(
                            j_i * int(self._row_bytes[g]) + c * chunk * elem
                        )
                        peer_rank = peer_compact
                        if peer_rank >= my_rank:
                            peer_rank = peer_rank + dtypes.int64(1)
                        head = dtypes.uint64(ub_pair_head[peer_rank])
                        sq_depth = dtypes.uint64(ub_pair_q[peer_rank, 1])
                        wqe = wqe_rb.next_write()
                        next_head = urma_pair_read_fill(
                            wqe,
                            mesh_pack_table,
                            peer_rank,
                            remote_addr,
                            slot_addr,
                            chunk * elem * merge_k,
                            head,
                            sq_depth,
                            URMA_FLAG_INNER,
                            True,
                        )
                        urma_pair_submit(ub_pair_q, peer_rank, wqe, head)
                        ub_pair_head[peer_rank] = next_head
                        b4 = peer_rank * dtypes.int64(4)
                        cnt_m = dtypes.int64(ub_mesh_batch[b4]) + dtypes.int64(1)
                        if cnt_m == dtypes.int64(DOORBELL_EVERY):
                            head_m = urma_pair_cover_nop(
                                ub_pair_q,
                                peer_rank,
                                wqe_rb.next_write(),
                                next_head,
                            )
                            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                            cbd.scalar.data_barrier()
                            urma_pair_doorbell(ub_pair_q, peer_rank, head_m)
                            ub_pair_head[peer_rank] = head_m
                            ub_mesh_batch[b4] = dtypes.int64(0)
                            ub_mesh_batch[b4 + dtypes.int64(2)] = dtypes.int64(
                                ub_mesh_batch[b4 + dtypes.int64(2)]
                            ) + dtypes.int64(1)
                        else:
                            ub_mesh_batch[b4] = cnt_m
                        target_m = dtypes.int64(ub_mesh_batch[b4 + dtypes.int64(2)])
                        if dtypes.int64(ub_mesh_batch[b4]) > dtypes.int64(0):
                            target_m = target_m + dtypes.int64(1)
                        ub_mesh_covered[idx_m * int(self._rank_size) + peer_rank] = (
                            dtypes.uint64(target_m)
                        )
                s_issue = s_issue + dtypes.int64(n_valid) * dtypes.int64(merge_k)
        elif n_valid > dtypes.int32(0):
            for t in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
            ):
                j_i = dtypes.int64(ub_peer_j[t])
                if j_i >= dtypes.int64(0):
                    chunk = int(self._chunks[g])
                    elem = 2 if (self._grad_bf16 or self._grad_fp16) else 4
                    slot_addr = self._det_ring_slot_addr_w(ctx, g, s_issue)
                    peer_compact = dtypes.int64(ub_peer_compact[t])
                    base = self._peer_base(ctx, peer_compact, g)
                    remote_addr = base + dtypes.uint64(
                        j_i * int(self._row_bytes[g]) + c * chunk * elem
                    )
                    peer_rank = peer_compact
                    if peer_rank >= my_rank:
                        peer_rank = peer_rank + dtypes.int64(1)
                    head = dtypes.uint64(ub_pair_head[peer_rank])
                    sq_depth = dtypes.uint64(ub_pair_q[peer_rank, 1])
                    wqe = wqe_rb.next_write()
                    next_head = urma_pair_read_fill(
                        wqe,
                        mesh_pack_table,
                        peer_rank,
                        remote_addr,
                        slot_addr,
                        chunk * elem,
                        head,
                        sq_depth,
                        URMA_FLAG_INNER,
                        True,
                    )
                    urma_pair_submit(ub_pair_q, peer_rank, wqe, head)
                    ub_pair_head[peer_rank] = next_head
                    b4 = peer_rank * dtypes.int64(4)
                    cnt_m = dtypes.int64(ub_mesh_batch[b4]) + dtypes.int64(1)
                    if cnt_m == dtypes.int64(DOORBELL_EVERY):
                        head_m = urma_pair_cover_nop(
                            ub_pair_q,
                            peer_rank,
                            wqe_rb.next_write(),
                            next_head,
                        )
                        cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                        cbd.scalar.data_barrier()
                        urma_pair_doorbell(ub_pair_q, peer_rank, head_m)
                        ub_pair_head[peer_rank] = head_m
                        ub_mesh_batch[b4] = dtypes.int64(0)
                        ub_mesh_batch[b4 + dtypes.int64(2)] = dtypes.int64(
                            ub_mesh_batch[b4 + dtypes.int64(2)]
                        ) + dtypes.int64(1)
                    else:
                        ub_mesh_batch[b4] = cnt_m
                    target_m = dtypes.int64(ub_mesh_batch[b4 + dtypes.int64(2)])
                    if dtypes.int64(ub_mesh_batch[b4]) > dtypes.int64(0):
                        target_m = target_m + dtypes.int64(1)
                    ub_mesh_covered[idx_m * int(self._rank_size) + peer_rank] = (
                        dtypes.uint64(target_m)
                    )
                    s_issue = s_issue + dtypes.int64(1)
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_issue0 = s_issue
            elif const_expr(g == 1):
                s_issue1 = s_issue
            else:
                s_issue2 = s_issue
        else:
            s_issue0 = s_issue
        return s_issue0, s_issue1, s_issue2

    @jit
    def _det_tile_consume_fold_pair(
        self,
        reals,
        ctx,
        my_rank,
        i,
        g,
        c,
        seq,
        n_valid,
        ub_s0,
        ub_acc,
        ub_seed,
        ub_out,
        ub_peer_j,
        ub_peer_compact,
        ub_pair_q,
        ub_pair_head,
        ub_pair_cq_tail,
        ub_pair_sq_tail,
        ub_mesh_covered,
        ub_mesh_batch,
        wqe_rb,
        s_consume0,
        s_consume1,
        s_consume2,
        s_grp0,
        s_grp1,
        s_grp2,
    ):
        """发射领先窗的 tile 消费侧（折叠形态）：drain → 拉贡献批 →
        寄存器驻留单遍累加 → 单次写回（per-pair，批化回收）。

        ``n_valid > 0`` 才 drain；贡献按 t 升序 = peer 升序入暂存槽，折
        叠遍按槽序累加；``s_consume`` 仅有效 t 推进——与发射侧逐 tile
        对齐（WQE 合并形态下计数由主循环按组持有——组首依发射侧同款
        回绕规则分配 ``n_valid×K`` 槽，``s_grp`` 为组基镜像；等宽组为
        块内全局计数、变宽组为本组计数——计数/组基入参按组三槽携带，
        g 槽位读写）。消费体：

        - 拉贡献 MTE2 批前置：逐笔 GM 计数环槽 → 暂存区连续槽（``k_n``
          槽，槽序即贡献序），全栅栏后单遍折叠；贡献数超出暂存槽数
          （``fold_staging_slots`` 收缩时）走批次接力——逐批「拉 ≤ S 笔
          入槽 → 全栅栏 → 折叠入 fp32 acc」（``_det_fold_acc_batch``），
          批间 acc 经 UB 往返保值（fp32 存取无损），批内槽序为全局贡献
          序的连续段——逐元素加法序与单批全量逐位一致，末批后单次 RN
          收口（``_det_fold_acc_rn``）；
        - seed / 累加 / 写回三段折叠为一条 vf 链（``_det_fold_blocks``
          多累加器分组展开）：逐 ``_VL`` 元素块 ``r = fp32(seed)`` → 逐
          贡献 ``fp32(cast(unpack(slot_k)))`` 升序累加 → 单次 RN cast +
          pack 写出——累加器全程驻留矢量寄存器不经 UB 往返。

        逐元素算术序：seed → peer 升序贡献 → 终轮一次 RN 舍入；UB 往
        返（fp32 存取）保值，寄存器驻留仅消除往返开销不改加法序列。全
        栅栏位点：拉拷贝落定先于 vf 读；前一 tile 的 MTE3 写回读毕先于
        本 tile vf 对 ``ub_out`` 的写。WQE 合并形态下 drain 仅组首 tile
        执行（组内非首 tile 无发射——CQE 产消平衡；每 (组, peer) 一笔
        INNER 读由所在批的 NOP 盖帽覆盖）。批化回收（与双平面 mesh 面
        同款）：逐贡献 peer 读本 tile 目标盖帽序（per-(window, peer)
        covered 账本同键），批悬置未盖帽时消费边界截止冲刷（发射/消费
        同块 UB 状态——消费即 deadline 无死锁），再逐笔 ``urma_pair_
        drain_one`` 对齐到目标序（每连接独立 CQ，drain 至本 peer 目标
        ——不跨 peer 等待）。返回推进后的消费计数。
        """
        # WQE 合并形态：组内非首 tile 无发射（读由组首携带）——CQE 产
        # 消平衡要求 drain 仅组首执行（非首 tile 的数据到达已由组首
        # drain 的 CQE 证明）
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_consume = s_consume0
                s_grp = s_grp0
            elif const_expr(g == 1):
                s_consume = s_consume1
                s_grp = s_grp1
            else:
                s_consume = s_consume2
                s_grp = s_grp2
        else:
            s_consume = s_consume0
            s_grp = s_grp0
        drain_ok = const_expr(int(self._wqe_merge_k) < 2)
        if not drain_ok:
            mk_drain = int(self._wqe_merge_k)
            j_grp_drain = c - (c // mk_drain) * mk_drain
            drain_ok = j_grp_drain == dtypes.int64(0)
        if n_valid > dtypes.int32(0) and drain_ok:
            window_mod = dtypes.int64(int(self._cqe_window) + 1)
            idx = seq - (seq // window_mod) * window_mod
            for t in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
            ):
                peer_compact = dtypes.int64(ub_peer_compact[t])
                peer_rank = peer_compact
                if peer_rank >= my_rank:
                    peer_rank = peer_rank + dtypes.int64(1)
                target_m = dtypes.int64(
                    ub_mesh_covered[idx * int(self._rank_size) + peer_rank]
                )
                b4c = peer_rank * dtypes.int64(4)
                if target_m > dtypes.int64(ub_mesh_batch[b4c + dtypes.int64(2)]):
                    # 批悬置未盖帽——截止冲刷（NOP 盖帽 + 全管栅栏 +
                    # doorbell + 盖帽计数入账；批悬置计数归零）
                    head_c = dtypes.uint64(ub_pair_head[peer_rank])
                    head_c = urma_pair_cover_nop(
                        ub_pair_q, peer_rank, wqe_rb.next_write(), head_c
                    )
                    cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                    cbd.scalar.data_barrier()
                    urma_pair_doorbell(ub_pair_q, peer_rank, head_c)
                    ub_pair_head[peer_rank] = head_c
                    ub_mesh_batch[b4c] = dtypes.int64(0)
                    ub_mesh_batch[b4c + dtypes.int64(2)] = target_m
                cq_p = dtypes.uint64(ub_pair_cq_tail[peer_rank])
                sq_p = dtypes.uint64(ub_pair_sq_tail[peer_rank])
                while dtypes.int64(ub_mesh_batch[b4c + dtypes.int64(3)]) < target_m:
                    cq_p, sq_p = urma_pair_drain_one(ub_pair_q, peer_rank, cq_p, sq_p)
                    ub_mesh_batch[b4c + dtypes.int64(3)] = dtypes.int64(
                        ub_mesh_batch[b4c + dtypes.int64(3)]
                    ) + dtypes.int64(1)
                ub_pair_cq_tail[peer_rank] = cq_p
                ub_pair_sq_tail[peer_rank] = sq_p
        chunk = int(self._chunks[g])
        n_c = int(self._sizes[g]) // chunk
        tile_idx = i * dtypes.int64(n_c) + c
        grad_dt = (
            dtypes.float16
            if self._grad_fp16
            else (dtypes.bfloat16 if self._grad_bf16 else dtypes.float32)
        )
        home_tile = tile_slice(reals[g], (chunk,), (tile_idx,))
        # 读策略 NOTALLOC_CI（GM→UB load 方向）：绕 L2 分配并丢弃同地址
        # 陈旧行——引擎写的环槽行不被陈旧 L2 行遮蔽
        _pull_opts = cbd.copy_options(l2_cache_ctl=6)
        # 全量前置形态：seed 入 UB（16 位经 seed 缓冲；fp32 直通
        # ——ub_seed/ub_out 在 fp32 下同为 acc 别名，折叠遍内先读
        # 后写同址、程序序保序）
        mem_copy(tile_slice(ub_seed, (chunk,), (0,)), home_tile, options=_pull_opts)
        # 有效贡献计数（拉取判同源：j_i ≥ 0）——槽数判定前置（贡
        # 献数 ≤ 暂存槽数走单批全量；超出走批次接力）
        k_total = dtypes.int64(0)
        for t in cannbotdsl.range(
            dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
        ):
            j_i = dtypes.int64(ub_peer_j[t])
            if j_i >= dtypes.int64(0):
                k_total = k_total + dtypes.int64(1)
        if k_total <= dtypes.int64(int(self._fold_staging_slots)):
            # 单批全量：拉贡献批逐笔 GM 环槽 → 暂存区连续槽
            # （k_n = 有效贡献数；槽序 = t 升序 = peer 升序）
            k_n = dtypes.int64(0)
            for t in cannbotdsl.range(
                dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
            ):
                j_i = dtypes.int64(ub_peer_j[t])
                if j_i >= dtypes.int64(0):
                    if const_expr(int(self._wqe_merge_k) >= 2):
                        mk = int(self._wqe_merge_k)
                        jg = c - (c // mk) * mk
                        slot_addr = self._det_ring_slot_addr_w(
                            ctx, g, s_grp + k_n * mk + jg
                        )
                    else:
                        slot_addr = self._det_ring_slot_addr_w(ctx, g, s_consume)
                    scratch = make_tensor(
                        make_pointer(grad_dt, dtypes.int64(slot_addr), MemLoc.GM),
                        make_layout((chunk,)),
                    )
                    mem_copy(
                        tile_slice(ub_s0, (chunk,), (k_n,)),
                        scratch,
                        options=_pull_opts,
                    )
                    if const_expr(int(self._wqe_merge_k) < 2):
                        s_consume = s_consume + dtypes.int64(1)
                    k_n = k_n + dtypes.int64(1)
            # 全栅栏：拉拷贝（MTE2）先于折叠 vf 读；前一 tile 写回
            # （MTE3）读毕先于本 tile vf 对 ub_out 的写——跨管序约束
            cbd.vec_pipe_barrier(cbd.PIPE.ALL)
            cbd.scalar.data_barrier()
            # 折叠累加（多累加器分组展开）：r 驻留寄存器，逐块
            # seed → peer 升序贡献 → 单次 RN
            self._det_fold_blocks(ub_s0, ub_seed, ub_out, 0, chunk, chunk // _VL, k_n)
        else:
            # 批次接力（贡献数 > 暂存槽数）：逐批「拉 ≤ S 笔入槽 →
            # 全栅栏 → 折叠入 fp32 acc」——批内槽序与全局贡献序一
            # 致（批次窗口为贡献序列的连续段），acc 批间经 UB 往
            # 返保值（fp32 存取无损），逐元素加法序与单批全量折
            # 叠逐位一致；末批后单次 RN 收口
            if const_expr(self._grad_bf16 or self._grad_fp16):
                # seed 展开 → fp32 acc（16 位；fp32 下 acc 即
                # seed 别名，无需展开）
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                self._det_fold_seed_expand(ub_seed, ub_acc, chunk)
            stage_s = dtypes.int64(int(self._fold_staging_slots))
            n_batches = (k_total + stage_s - dtypes.int64(1)) // stage_s
            for b in cannbotdsl.range(dtypes.int64(0), n_batches, dtypes.int64(1)):
                k_lo = b * stage_s
                k_hi = k_lo + stage_s
                if k_hi > k_total:
                    k_hi = k_total
                # 全栅栏：前批折叠 vf（读暂存槽）与 seed 展开
                # （写 acc）排空先于本批 MTE2 覆写暂存槽
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                # 拉本批窗口 [k_lo, k_hi) 的贡献 → 暂存槽
                # [0, k_hi-k_lo)；K=1 时 s_consume 仅实际拉取笔
                # 推进（各贡献恰拉一次——全局计数与发射侧对齐不
                # 变），合并形态槽址由组基直接表达（无计数推进）
                k_cnt = dtypes.int64(0)
                for t in cannbotdsl.range(
                    dtypes.int64(0), dtypes.int64(n_valid), dtypes.int64(1)
                ):
                    j_i = dtypes.int64(ub_peer_j[t])
                    if j_i >= dtypes.int64(0):
                        if k_cnt >= k_lo and k_cnt < k_hi:
                            if const_expr(int(self._wqe_merge_k) >= 2):
                                mk = int(self._wqe_merge_k)
                                jg = c - (c // mk) * mk
                                slot_addr = self._det_ring_slot_addr_w(
                                    ctx, g, s_grp + k_cnt * mk + jg
                                )
                            else:
                                slot_addr = self._det_ring_slot_addr_w(
                                    ctx, g, s_consume
                                )
                            scratch = make_tensor(
                                make_pointer(
                                    grad_dt,
                                    dtypes.int64(slot_addr),
                                    MemLoc.GM,
                                ),
                                make_layout((chunk,)),
                            )
                            mem_copy(
                                tile_slice(ub_s0, (chunk,), (k_cnt - k_lo,)),
                                scratch,
                                options=_pull_opts,
                            )
                            if const_expr(int(self._wqe_merge_k) < 2):
                                s_consume = s_consume + dtypes.int64(1)
                        k_cnt = k_cnt + dtypes.int64(1)
                # 全栅栏：本批拉拷贝（MTE2）先于折叠 vf 读
                cbd.vec_pipe_barrier(cbd.PIPE.ALL)
                cbd.scalar.data_barrier()
                self._det_fold_acc_batch(
                    ub_s0, ub_acc, chunk, chunk // _VL, k_hi - k_lo
                )
            if const_expr(self._grad_bf16 or self._grad_fp16):
                # 终轮单次 RN：acc fp32 → grad dtype → ub_out
                self._det_fold_acc_rn(ub_acc, ub_out, chunk)
        # 单次写回 home chunk（折叠遍内已完成终轮 RN——此处纯搬出）
        mem_copy(home_tile, tile_slice(ub_out, (chunk,), (0,)))
        if const_expr(bool(self._var_ring)):
            if const_expr(g == 0):
                s_consume0 = s_consume
            elif const_expr(g == 1):
                s_consume1 = s_consume
            else:
                s_consume2 = s_consume
        else:
            s_consume0 = s_consume
        return s_consume0, s_consume1, s_consume2

    @jit
    def _det_merge_tiles_pair(
        self,
        reals,
        ctx,
        my_rank,
        epoch,
        order_base,
        rep_base,
        tile_begin,
        tile_end,
        ub_acc,
        ub_s0,
        ub_seed,
        ub_out,
        ub_peer_compact,
        ub_peer_j,
        mesh_pack_table,
        wqe_rb,
        ub_pair_q,
        ub_pair_head,
        ub_pair_cq_tail,
        ub_pair_sq_tail,
        ub_mesh_covered,
        ub_mesh_batch,
    ):
        """发射领先窗滑窗主循环（W 深，per-pair，INNER 批化）：prologue 发
        W → 稳态消费 1 发 1 → epilogue 排空。

        确定性归并序与共享形态同构（头部屏障 → 批口径表拉取 → seed →
        peer 升序折叠 → 单次写回 → kernel 尾收口）；相位拆分同式：发射
        侧跨 tile 领先 W 连续推进，消费侧每迭代逐 peer drain 本 tile 的
        目标盖帽序（per-(window, peer) covered 账本）→ seed → 逐拍消费
        → 写回，之后发射下一 tile（引擎在飞恒 ≤ W 个 tile——环槽复用
        只落在已消费 tile 上）。差异仅在队列面状态的携带方式：head/
        cq_tail/sq_tail 游标经 UB 表按 peer 持有（每 SQ 一连接），批化
        发射状态（批内计数/盖帽计数/已 drain 序）与 covered 账本随主循
        环携带——与双平面 mesh 面同款批化协议（读全 INNER + DOORBELL_
        EVERY 盖帽 + 消费边界截止冲刷）。tile 序跨行时 compact peer 表
        按发射/消费各自行号重建。kernel 尾收口：残批冲刷（幂等）+
        per-peer SQ tail 尾跳（批内 INNER 槽随批末 head 一次回收）+
        逐 peer head 写回 GM。
        """
        rank_size = int(self._rank_size)
        window = int(self._cqe_window)
        # ① 等全部 peer 的入槽 flag
        self._det_wait_peer_flags(ctx, my_rank, epoch)
        # —— 全 peer flag 收齐 ⇒ 对端表已发布——拉基址表进 landing 槽
        #    （per-pair 批口径：全发-全等）
        self._fetch_peer_bases_pair(
            ctx,
            my_rank,
            epoch,
            mesh_pack_table,
            wqe_rb,
            ub_pair_q,
            ub_pair_head,
            ub_pair_cq_tail,
            ub_pair_sq_tail,
        )
        # ② tile 分区：tile_id 线性空间 [tile_begin, tile_end)，三段分派
        #    g/c（ngroups < 3 时尾段 start == tiles_per_row 恒不命中）
        tiles_per_row = dtypes.int64(self._tiles_per_row)
        start1 = dtypes.int64(self._group_tile_starts[1])
        start2 = dtypes.int64(self._group_tile_starts[2])
        total = tile_end - tile_begin
        row_in_buf = dtypes.int64(-1)
        n_valid_buf = dtypes.int32(0)
        # 贡献计数三槽（组位）：等宽组仅槽 0 活跃（块内全局计数——单
        # 环区共享计数流）；变宽组全槽活跃（组内独立计数——组子区独立
        # 计数流，发射/消费两侧镜像）。组基 s_grp 同布局（合并形态的组
        # 首槽基镜像，组内非首 tile 只读）。
        s_issue0 = dtypes.int64(0)
        s_issue1 = dtypes.int64(0)
        s_issue2 = dtypes.int64(0)
        s_consume0 = dtypes.int64(0)
        s_consume1 = dtypes.int64(0)
        s_consume2 = dtypes.int64(0)
        s_grp0 = dtypes.int64(0)
        s_grp1 = dtypes.int64(0)
        s_grp2 = dtypes.int64(0)
        # —— prologue：先发 min(W, total) 个 tile（INNER 攒批、满
        #    DOORBELL_EVERY 盖帽——低密度悬置批由消费边界冲刷兜底）——
        prologue_n = dtypes.int64(window)
        if total < prologue_n:
            prologue_n = total
        for k in cannbotdsl.range(dtypes.int64(0), prologue_n, dtypes.int64(1)):
            tile_id = tile_begin + k
            i = tile_id // tiles_per_row
            tile_in_row = tile_id - i * tiles_per_row
            if i != row_in_buf:
                row_in_buf = i
                n_valid_buf = self._det_build_peer_row(
                    order_base,
                    rep_base,
                    i,
                    my_rank,
                    rank_size,
                    ub_peer_compact,
                    ub_peer_j,
                )
            if tile_in_row < start1:
                s_issue0, s_issue1, s_issue2 = self._det_tile_issue_pair(
                    ctx,
                    tile_in_row,
                    0,
                    n_valid_buf,
                    ub_peer_compact,
                    ub_peer_j,
                    my_rank,
                    mesh_pack_table,
                    wqe_rb,
                    ub_pair_q,
                    ub_pair_head,
                    ub_mesh_covered,
                    ub_mesh_batch,
                    k,
                    s_issue0,
                    s_issue1,
                    s_issue2,
                )
            if tile_in_row >= start1 and tile_in_row < start2:
                s_issue0, s_issue1, s_issue2 = self._det_tile_issue_pair(
                    ctx,
                    tile_in_row - start1,
                    1,
                    n_valid_buf,
                    ub_peer_compact,
                    ub_peer_j,
                    my_rank,
                    mesh_pack_table,
                    wqe_rb,
                    ub_pair_q,
                    ub_pair_head,
                    ub_mesh_covered,
                    ub_mesh_batch,
                    k,
                    s_issue0,
                    s_issue1,
                    s_issue2,
                )
            if tile_in_row >= start2:
                s_issue0, s_issue1, s_issue2 = self._det_tile_issue_pair(
                    ctx,
                    tile_in_row - start2,
                    2,
                    n_valid_buf,
                    ub_peer_compact,
                    ub_peer_j,
                    my_rank,
                    mesh_pack_table,
                    wqe_rb,
                    ub_pair_q,
                    ub_pair_head,
                    ub_mesh_covered,
                    ub_mesh_batch,
                    k,
                    s_issue0,
                    s_issue1,
                    s_issue2,
                )
        # ③ 稳态 + epilogue：每迭代 drain/消费 1 个旧 tile，消费后再发
        #    1 个新 tile（在飞 ≤ W——环槽复用只落在已消费 tile）；末 W 迭
        #    代无新发（epilogue 排空）。
        for seq in cannbotdsl.range(dtypes.int64(0), total, dtypes.int64(1)):
            tile_id = tile_begin + seq
            i = tile_id // tiles_per_row
            tile_in_row = tile_id - i * tiles_per_row
            if i != row_in_buf:
                row_in_buf = i
                n_valid_buf = self._det_build_peer_row(
                    order_base,
                    rep_base,
                    i,
                    my_rank,
                    rank_size,
                    ub_peer_compact,
                    ub_peer_j,
                )
            # 折叠消费：drain 并入折叠体（CQE 等待后批拉贡献）；空 tile
            # 全跳（home 值即终值，逐位等价）
            if const_expr(int(self._wqe_merge_k) >= 2):
                # 合并形态组计数（主循环持有，消费体内只读）：组首
                # tile 按发射侧同款回绕规则分配本组 n_valid×K 槽——
                # 两侧计数同规则推进，组基/槽布局镜像一致（等宽组为全
                # 局计数；变宽组按本 tile 所属组的三槽计数持有）
                mk_c = int(self._wqe_merge_k)
                jg_c = tile_id - (tile_id // mk_c) * mk_c
                if n_valid_buf > dtypes.int32(0) and jg_c == dtypes.int64(0):
                    s_ring_c = dtypes.int64(int(self._s_ring))
                    span_c = dtypes.int64(n_valid_buf) * dtypes.int64(mk_c)
                    if const_expr(bool(self._var_ring)):
                        if tile_in_row < start1:
                            if s_consume0 + span_c > s_ring_c:
                                s_consume0 = dtypes.int64(0)
                            s_grp0 = s_consume0
                            s_consume0 = s_consume0 + span_c
                        if tile_in_row >= start1 and tile_in_row < start2:
                            if s_consume1 + span_c > s_ring_c:
                                s_consume1 = dtypes.int64(0)
                            s_grp1 = s_consume1
                            s_consume1 = s_consume1 + span_c
                        if tile_in_row >= start2:
                            if s_consume2 + span_c > s_ring_c:
                                s_consume2 = dtypes.int64(0)
                            s_grp2 = s_consume2
                            s_consume2 = s_consume2 + span_c
                    else:
                        if s_consume0 + span_c > s_ring_c:
                            s_consume0 = dtypes.int64(0)
                        s_grp0 = s_consume0
                        s_consume0 = s_consume0 + span_c
            if n_valid_buf > dtypes.int32(0):
                if tile_in_row < start1:
                    s_consume0, s_consume1, s_consume2 = (
                        self._det_tile_consume_fold_pair(
                            reals,
                            ctx,
                            my_rank,
                            i,
                            0,
                            tile_in_row,
                            seq,
                            n_valid_buf,
                            ub_s0,
                            ub_acc,
                            ub_seed,
                            ub_out,
                            ub_peer_j,
                            ub_peer_compact,
                            ub_pair_q,
                            ub_pair_head,
                            ub_pair_cq_tail,
                            ub_pair_sq_tail,
                            ub_mesh_covered,
                            ub_mesh_batch,
                            wqe_rb,
                            s_consume0,
                            s_consume1,
                            s_consume2,
                            s_grp0,
                            s_grp1,
                            s_grp2,
                        )
                    )
                if tile_in_row >= start1 and tile_in_row < start2:
                    s_consume0, s_consume1, s_consume2 = (
                        self._det_tile_consume_fold_pair(
                            reals,
                            ctx,
                            my_rank,
                            i,
                            1,
                            tile_in_row - start1,
                            seq,
                            n_valid_buf,
                            ub_s0,
                            ub_acc,
                            ub_seed,
                            ub_out,
                            ub_peer_j,
                            ub_peer_compact,
                            ub_pair_q,
                            ub_pair_head,
                            ub_pair_cq_tail,
                            ub_pair_sq_tail,
                            ub_mesh_covered,
                            ub_mesh_batch,
                            wqe_rb,
                            s_consume0,
                            s_consume1,
                            s_consume2,
                            s_grp0,
                            s_grp1,
                            s_grp2,
                        )
                    )
                if tile_in_row >= start2:
                    s_consume0, s_consume1, s_consume2 = (
                        self._det_tile_consume_fold_pair(
                            reals,
                            ctx,
                            my_rank,
                            i,
                            2,
                            tile_in_row - start2,
                            seq,
                            n_valid_buf,
                            ub_s0,
                            ub_acc,
                            ub_seed,
                            ub_out,
                            ub_peer_j,
                            ub_peer_compact,
                            ub_pair_q,
                            ub_pair_head,
                            ub_pair_cq_tail,
                            ub_pair_sq_tail,
                            ub_mesh_covered,
                            ub_mesh_batch,
                            wqe_rb,
                            s_consume0,
                            s_consume1,
                            s_consume2,
                            s_grp0,
                            s_grp1,
                            s_grp2,
                        )
                    )
            nxt = seq + dtypes.int64(window)
            if nxt < total:
                tile_id_n = tile_begin + nxt
                i_n = tile_id_n // tiles_per_row
                tir_n = tile_id_n - i_n * tiles_per_row
                if i_n != row_in_buf:
                    row_in_buf = i_n
                    n_valid_buf = self._det_build_peer_row(
                        order_base,
                        rep_base,
                        i_n,
                        my_rank,
                        rank_size,
                        ub_peer_compact,
                        ub_peer_j,
                    )
                if tir_n < start1:
                    s_issue0, s_issue1, s_issue2 = self._det_tile_issue_pair(
                        ctx,
                        tir_n,
                        0,
                        n_valid_buf,
                        ub_peer_compact,
                        ub_peer_j,
                        my_rank,
                        mesh_pack_table,
                        wqe_rb,
                        ub_pair_q,
                        ub_pair_head,
                        ub_mesh_covered,
                        ub_mesh_batch,
                        nxt,
                        s_issue0,
                        s_issue1,
                        s_issue2,
                    )
                if tir_n >= start1 and tir_n < start2:
                    s_issue0, s_issue1, s_issue2 = self._det_tile_issue_pair(
                        ctx,
                        tir_n - start1,
                        1,
                        n_valid_buf,
                        ub_peer_compact,
                        ub_peer_j,
                        my_rank,
                        mesh_pack_table,
                        wqe_rb,
                        ub_pair_q,
                        ub_pair_head,
                        ub_mesh_covered,
                        ub_mesh_batch,
                        nxt,
                        s_issue0,
                        s_issue1,
                        s_issue2,
                    )
                if tir_n >= start2:
                    s_issue0, s_issue1, s_issue2 = self._det_tile_issue_pair(
                        ctx,
                        tir_n - start2,
                        2,
                        n_valid_buf,
                        ub_peer_compact,
                        ub_peer_j,
                        my_rank,
                        mesh_pack_table,
                        wqe_rb,
                        ub_pair_q,
                        ub_pair_head,
                        ub_mesh_covered,
                        ub_mesh_batch,
                        nxt,
                        s_issue0,
                        s_issue1,
                        s_issue2,
                    )
            else:
                # 发射前沿耗尽：残批冲刷（消费边界截止冲刷的前沿外补
                # 充——尾段 tile 的批盖帽保证；幂等——计数归零后 no-op）
                self._mesh_flush_pending(ub_pair_q, ub_pair_head, ub_mesh_batch, wqe_rb)
        # ④ kernel 尾收口：残批冲刷（幂等——消费边界冲刷已覆盖全部
        #    已发射 tile，稳态产消平衡下悬置恒空）+ per-peer SQ tail 尾
        #    跳（批内 INNER 槽随批末 head 一次回收——跨 kernel SQ 在飞
        #    不累积）+ 逐 peer head 写回 GM（软件游标，下次 kernel 开头
        #    urma_pair_pack_state_addr 读回续用）。CQ 侧残余无存——消费侧
        #    按目标盖帽序逐笔 drain 全量对齐（末段 tile 的目标即末批
        #    盖帽序）
        self._mesh_flush_pending(ub_pair_q, ub_pair_head, ub_mesh_batch, wqe_rb)
        # per-peer SQ tail 尾跳——无连接行（sq_depth 零值）跳过：零地址
        # 连接不解引用，零行无在飞 SQ 无 tail 可跳（守卫键与发射/回收侧
        # 无连接判定同款；全连接形态守卫恒真零行为变化）
        for p in range_constexpr(MAX_R):
            if p < rank_size and dtypes.int64(p) != my_rank:
                if dtypes.uint64(ub_pair_q[p, 1]) != dtypes.uint64(0):
                    jq_m, _h, _cq, _sq = urma_mesh_open_addr(
                        ctx_field_u64(ctx, _CTX_MESH_TABLE), dtypes.int64(p)
                    )
                    sq_tail_tensor = make_tensor(
                        jq_m[_JQ_JETTY].get_sq_tail_ptr(), make_layout((1,))
                    )
                    cbd.scalar.vec_store_bypass(
                        sq_tail_tensor.ptr(0),
                        dtypes.uint32(ub_pair_head[p]),
                    )
                    ub_pair_sq_tail[p] = dtypes.uint64(ub_pair_head[p])
        urma_pair_head_writeback_addr(
            ctx_field_u64(ctx, _CTX_MESH_TABLE),
            my_rank,
            ub_pair_q,
            ub_pair_head,
            rank_size,
        )


# ---------------------------------------------------------------------------
# URMA reduce host 入口与 program 缓存
# ---------------------------------------------------------------------------
_URMA_PROGRAMS = {}
_UR_LOCK = threading.Lock()  # program 缓存写入互斥锁
# ★ 编译烘焙走模块级全局（get_urma_program 锁内赋值）：
#   声明行 + 赋值行成对改，漏 global 声明则局部遮蔽、按缺省值 trace
_UR_R = 4
_UR_EPN = 1
_UR_SIZES = (1,)
_UR_ELEM = (2,)
_UR_NGROUPS = 2
_UR_COPY_OFF = 0
_UR_CHUNKS = (1,)
_UR_BF16 = True
_UR_FP16 = False  # fp16 梯度（16 位路径同 bf16——dtype 三选一）
_UR_BLOCKS = 1  # 归并块数（block i 独占共享连接 jetty i）
_UR_DEPTH = 1  # 落点环发射-消费滞后窗（= min(rank_size, 16)）
_UR_RING_OFF = 0  # 落点环基址（副本区内偏移）
_UR_CQE_WINDOW = 0  # 发射领先窗 W（URMA 形态恒 32）
_UR_FOLD_STAGING_SLOTS = 0  # 折叠暂存槽数（= 3 按 rank 收缩）
_UR_PAIR_FORM = False  # 连接形态烘焙位（FULLMESH_ONLY = per-pair 连接族形态）
_UR_DUALPLANE = False  # 双平面烘焙位（共享主平面 + mesh 第二平面并存）


@host
def _reduce_urma_host(
    k0,
    k1,
    k2,
    gm_order,
    gm_rep_slot,
    gm_epoch,
    gm_params,
    ctx,
    gm_bounds,
):
    """reduce host entry（CLOS_ONLY / FULLMESH_ONLY）：单 kernel——行单写者确定性
    归并（固定 peer 升序 URMA 直读 + UB fp32 累加 + 单次写回；连接形态
    经 pair_form 烘焙位分流）。gm_bounds 为 host 预计算加权 tile 分区界
    表（(blocks+1,) int64）；epn/copy_off/ring_off 运行期化（经
    gm_rep_slot.shape[1] 与 gm_params int64[2]）——三者不进程序缓存键。"""
    _UrmaReduceAccKernel(
        _UR_R,
        _UR_EPN,
        _UR_SIZES,
        _UR_ELEM,
        _UR_NGROUPS,
        _UR_COPY_OFF,
        _UR_CHUNKS,
        _UR_BLOCKS,
        _UR_BF16,
        _UR_FP16,
        depth=_UR_DEPTH,
        ring_off=_UR_RING_OFF,
        cqe_window=_UR_CQE_WINDOW,
        fold_staging_slots=_UR_FOLD_STAGING_SLOTS,
        pair_form=_UR_PAIR_FORM,
    )[_UR_BLOCKS](
        k0, k1, k2, gm_order, gm_rep_slot, gm_epoch, gm_params, ctx, gm_epoch, gm_bounds
    )


@host
def _reduce_urma_host_dual(
    k0,
    k1,
    k2,
    gm_order,
    gm_rep_slot,
    gm_epoch,
    gm_params,
    ctx,
    gm_plane,
    gm_bounds,
):
    """reduce host entry（CLOS_FULLMESH_DUALPLANE）：共享主平面 + mesh 第二平面。

    与 ``_reduce_urma_host`` 同一 kernel 类——组级平面位由 ``gm_plane``
    （(epn, 3, 2) int32 配比表）承载：单源行的 (m, s) 段交错把部分组分
    流到 per-pair mesh 面（E1 实证两平面带宽可叠加）；多源行/无源行与
    m=0 的组恒走共享面。确定性归并序（peer 升序 + 块内 tile 线性序）与
    单平面形态逐位同构。gm_bounds 为 host 预计算加权 tile 分区界表
    ((blocks+1,) int64)；epn/copy_off/ring_off 运行期化（经
    gm_rep_slot.shape[1] 与 gm_params int64[2]）——三者不进程序缓存键。"""
    _UrmaReduceAccKernel(
        _UR_R,
        _UR_EPN,
        _UR_SIZES,
        _UR_ELEM,
        _UR_NGROUPS,
        _UR_COPY_OFF,
        _UR_CHUNKS,
        _UR_BLOCKS,
        _UR_BF16,
        _UR_FP16,
        depth=_UR_DEPTH,
        ring_off=_UR_RING_OFF,
        cqe_window=_UR_CQE_WINDOW,
        fold_staging_slots=_UR_FOLD_STAGING_SLOTS,
        pair_form=False,
        dualplane_split=_UR_DUALPLANE,
    )[_UR_BLOCKS](
        k0, k1, k2, gm_order, gm_rep_slot, gm_epoch, gm_params, ctx, gm_plane, gm_bounds
    )


def get_urma_program(spec):
    """URMA / FULLMESH_ONLY / CLOS_FULLMESH_DUALPLANE 直累 program 缓存（键控——锁内
    原子烘焙；spec.transport 已含形态键，缓存天然分形态）。

    epn/copy_off/ring_off 三字段运行期化（kernel 经 ``gm_rep_slot.shape[1]``
    与 ``gm_params`` int64[2] 读运行期值）——缓存键经 ``_replace`` 置零
    折叠：同 shape/rank/blocks 不同 epn 共享同一 program（编译产物跨
    epn 命中，新 epn 形态免冷编译）。
    """
    transport = str(getattr(spec, "transport", "CLOS_ONLY")).strip().upper()
    # 批路径：block i 独占 jetty i（共享连接或各 per-pair 连接——一
    # jetty 一 SQ 一驱动者）
    check_urma_block_limit(int(spec.blocks), f"reduce_grad {transport} 归并")
    # 程序缓存侧兜底（host reduce_grad 入口同款校验——直连 spec 的调用
    # 方也拦住）：compact 归并的 pack 表/紧凑 peer 表按 MAX_R 定宽
    if int(spec.rank_size) > MAX_R:
        raise ValueError(
            f"{transport} compact merge supports R <= MAX_R={MAX_R}, "
            f"got {int(spec.rank_size)}"
        )
    fold_staging_slots = int(getattr(spec, "fold_staging_slots", 0))
    if fold_staging_slots > int(spec.rank_size) - 1:
        raise ValueError(
            f"{transport} fold staging slots fold_staging_slots="
            f"{fold_staging_slots} must be <= rank_size-1="
            f"{int(spec.rank_size) - 1}"
        )
    # epn/copy_off/ring_off 为运行期值（gm_rep_slot.shape[1] / gm_params），
    # 三字段折叠置零后做键——仅 epn 维度差异的 spec 命中同一 program
    key = spec._replace(epn=0, copy_off=0, ring_off=0)
    with _UR_LOCK:
        prog = _URMA_PROGRAMS.get(key)
        if prog is not None:
            return prog
        global _UR_R, _UR_EPN, _UR_SIZES, _UR_ELEM
        global _UR_NGROUPS, _UR_COPY_OFF, _UR_CHUNKS
        global _UR_BF16, _UR_BLOCKS, _UR_FP16
        global _UR_DEPTH, _UR_RING_OFF
        global _UR_CQE_WINDOW, _UR_FOLD_STAGING_SLOTS
        global _UR_PAIR_FORM, _UR_DUALPLANE
        _UR_R = spec.rank_size
        _UR_EPN = spec.epn
        _UR_SIZES = spec.sizes
        _UR_ELEM = spec.elem_bytes
        _UR_NGROUPS = spec.ngroups
        _UR_COPY_OFF = spec.copy_off
        _UR_CHUNKS = spec.chunks
        _UR_BF16 = spec.grad_bf16
        _UR_FP16 = spec.grad_fp16
        _UR_BLOCKS = spec.blocks
        _UR_DEPTH = spec.depth
        _UR_RING_OFF = int(getattr(spec, "ring_off", 0))
        _UR_CQE_WINDOW = int(getattr(spec, "cqe_window", 0))
        _UR_FOLD_STAGING_SLOTS = fold_staging_slots
        _UR_PAIR_FORM = transport == "FULLMESH_ONLY"
        _UR_DUALPLANE = transport == "CLOS_FULLMESH_DUALPLANE"
        i32 = dtypes.int32
        i64 = dtypes.int64
        dt = (
            dtypes.float16
            if spec.grad_fp16
            else (dtypes.bfloat16 if spec.grad_bf16 else dtypes.float32)
        )
        # epn 运行期 Dim（1.._MAX_EPN）：梯度 3 槽第 0 维（2×epn×W）、
        # order（[epn×R, R]）、rep_slot（[R, epn]）与双平面配比表
        # （[epn, 3, 2]）共享同一 Dim
        epn = cannbotdsl.Dim("MOONEP_REDUCE_EPN", min=1, max=_MAX_EPN)
        specs = [TensorSpec((2 * epn * s,), dt) for s in spec.sizes]
        specs.append(TensorSpec((epn * spec.rank_size, spec.rank_size), i32))  # order
        specs.append(TensorSpec((spec.rank_size, epn), i32))  # rep_slot
        specs.append(TensorSpec((1,), i32))  # epoch
        specs.append(TensorSpec((2,), i64))  # [copy_off, ring_off] 运行期基址
        specs.append(TensorSpec((CTX_BYTES,), dtypes.uint8))  # ctx u8 视图
        if _UR_DUALPLANE:
            specs.append(TensorSpec((epn, 3, 2), i32))  # 双平面配比表
            specs.append(
                TensorSpec((int(spec.blocks) + 1,), dtypes.int64)
            )  # 加权 tile 分区界表（host 预计算直读）
            prog = cannbotdsl.compile(_reduce_urma_host_dual, *specs)
        else:
            # 普通形态的 host 入参 8 个（kernel 的 gm_plane 死参由 host
            # 以 gm_epoch 占位喂入——spec 列表只描述 host 入参，不含
            # kernel 内部实参）
            specs.append(
                TensorSpec((int(spec.blocks) + 1,), dtypes.int64)
            )  # 加权 tile 分区界表（host 预计算直读）
            prog = cannbotdsl.compile(_reduce_urma_host, *specs)
        _URMA_PROGRAMS[key] = prog
        return prog
