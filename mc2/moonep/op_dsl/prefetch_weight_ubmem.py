# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

"""prefetch_weight 的 UBMEM 推送 kernel（comm_model="UBMEM"）。

UbMem 映射内存两跳写（GM→UB staging 环→对端 mapped GM）逐行直推；
行分片模式（每 peer ``n_slices`` 个 block 并发驱动同一链路，slice 完
成标志 + slice-0 汇总）或 block-per-peer 模式。程序缓存
``get_ubmem_program``（``_PushConfig`` 键控——契约/派发见
``prefetch_weight.py``）。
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
from cannbotdsl.tensor import tile_slice
from cannbotdsl.types.datastruct import StructRef
from moonep_context import (
    HEAP_BASE,
    group_row_offsets,
    prefetch_weight_off,
)
from moonep_layout import NOTIFY_STRIDE, PREFETCH_SLICE_FLAGS_OFF
from moonep_comm import (
    MoonepCommCtx,
    _gm_view,
    make_xfer_rb,
    spin_u32_ge,
    tensor_address,
    ub_flag_write_snapshot,
    ub_write,
    xfer_open,
)
from prefetch_weight import (
    _ASSIGN_COLS,
    _MAX_GROUPS,
    _dsl_dtype,
    make_ub_epoch,
    make_ub_scan,
)

_UBMEM_PROGRAMS = {}
_UBMEM_LOCK = threading.Lock()
_MAX_UBMEM_PROGRAMS = 64

# UbMem 深环承载在飞量，prefetch 侧 UB 占用小。
_PREFETCH_XFER_DEPTH = 6
_PUSH_EVENT_ID = 4
_SCAN_EVENT_ID = 5
_SNAP_EVENT_ID = 6  # epoch 快照 MTE2→S（旗语会合单读）
_BITS_PER_BYTE = 8


@kernel
class _MoonepPrefetchPushKernel:
    """按组推送：窗口是一维 uint8 workspace 视图，每组以“本组一行”为瓦片。

    控制面在算子内：rank 取自 ``MoonepCommCtx``，组
    起始行号由编译期 ``sizes`` 计算，收尾 barrier 内联在推送 kernel
    里（flag 与数据同通道保序）。单一入口固定 6 个张量槽（3 权重 + 3
    scale），``ngroups``（权重组数 + scale 组数，2..6）在 trace 阶段裁剪实际
    推送组数；缺组槽由 host 填入重复值、不读取。

    组宽 ``sizes``（元素数）与逐组要素字节宽 ``elem_bytes``（权重 bf16 2B /
    fp8 1B；scale 恒 1B）均为编译期常量（tile_slice 的瓦片尺寸必须静态）；
    tile_slice 的坐标是瓦片序号，因此组基址用“本组一行字节宽”为单位的行号
    表示。各槽区按 (sizes × elem_bytes) 字节前缀和紧密排布，组宽可以不同
    （交织型 W13=2W、down=W；scale 组 Sg 与权重组 Wg 独立）。

    行分片模式（``n_slices > 1``）：每 peer n_slices 个 block 并发驱动同
    一条链路，分片完成后写本地 (peer, slice) 完成标志，slice-0 汇总本
    peer 全部分片后再发远端 per-sender flag。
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
        n_slices,
    ):
        self._r = int(rank_size)
        self._epn = int(epn)
        # 固定 6 槽，缺省槽用末组占位、不推送
        self._sizes = tuple(int(s) for s in sizes)
        self._elem_bytes = tuple(int(b) for b in elem_bytes)
        self._ngroups = int(ngroups)
        # 逐组一行字节数
        self._row_bytes = tuple(s * b for s, b in zip(self._sizes, self._elem_bytes))
        ngroups = self._ngroups
        actual = self._row_bytes[:ngroups]
        self._group_rows = group_row_offsets(self._epn, actual)
        self._nblk = int(nblk)
        self._per_block = int(per_block)
        self._n_slices = int(n_slices)

    def __call__(
        self,
        k0,
        k1,
        k2,
        k3,
        k4,
        k5,
        gm_etc,
        gm_assign,
        gm_epoch,
        ctx: StructRef[MoonepCommCtx],
    ):
        world_size = self._r
        # 真实组在前、pad 槽在后
        reals = (k0, k1, k2, k3, k4, k5)
        # rank 从 ctx 读，不进编译键。三态类型分流（值同、类型按用途）：
        # int64 用于行号/块号等索引算术（与循环变量同型）；int32 用于
        # UB 表槽写与 int32 比较（ub_etc/ub_row 等窄型存储）；uint64
        # 用于地址/位打包算术（基址 + rank×stride、SQE word 位域）
        my_rank = dtypes.int64(ctx.rankId)
        my_rank_i32 = dtypes.int32(ctx.rankId)
        my_rank_u64 = dtypes.uint64(ctx.rankId)
        xfer_rb = make_xfer_rb(_PREFETCH_XFER_DEPTH)
        epoch_addr = tensor_address(gm_epoch)
        push_base = dtypes.uint64(HEAP_BASE + prefetch_weight_off())

        blk = dtypes.int64(get_block_idx())
        n_rem = dtypes.int64(world_size - 1)
        ub_etc = make_ub_scan(self._epn)
        ub_row = make_ub_scan(self._epn)
        if const_expr(self._n_slices > 1):
            # 行分片模式：每 peer n_slices 个 block 并发驱动同一条链路。
            self._push_one(
                ctx,
                gm_etc,
                ub_etc,
                ub_row,
                my_rank,
                my_rank_i32,
                my_rank_u64,
                epoch_addr,
                push_base,
                reals,
                xfer_rb,
                blk % n_rem,
                blk // n_rem,
            )
        else:
            for peer_slot in range_constexpr(self._per_block):
                peer_id = blk + dtypes.int64(peer_slot * self._nblk)
                if peer_id < n_rem:
                    self._push_one(
                        ctx,
                        gm_etc,
                        ub_etc,
                        ub_row,
                        my_rank,
                        my_rank_i32,
                        my_rank_u64,
                        epoch_addr,
                        push_base,
                        reals,
                        xfer_rb,
                        peer_id,
                        dtypes.int64(0),
                    )

    @jit
    def _push_one(
        self,
        ctx,
        gm_etc,
        ub_etc,
        ub_row,
        my_rank,
        my_rank_i32,
        my_rank_u64,
        epoch_addr,
        push_base,
        reals,
        xfer_rb,
        peer_id,
        slice_id,
    ):
        """向单个 peer 推送本 block 分管的行（peer_id 为紧凑序号）。

        分片模式下 ``slice_id`` 为行分片号；slice-0 block 等本 peer 全部分片
        的本地完成标志后，才向对端写原有的 per-sender flag。
        """
        epn, ngroups = self._epn, self._ngroups
        row_bytes = self._row_bytes
        epn64 = dtypes.int64(epn)
        peer = peer_id if peer_id < my_rank else peer_id + dtypes.int64(1)
        # peer 索引按排序非自身 rank 紧凑编号（peer_id 本身即紧凑序号）
        peerh = xfer_open(ctx, dtypes.uint32(dtypes.uint64(peer_id)))
        # epoch 单读快照：自旋阈值、本地分片完成标志与远端 flag 写值
        # 必须来自同一代。epoch 输入可能跨流异步更新；同一 kernel 内
        # 分开读 GM 会在读写时点漂移时得到不同代。
        ub_epoch = make_ub_epoch()
        mem_copy(ub_epoch, _gm_view(epoch_addr, 1, dtypes.uint32))
        vec_sync_notify(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _SNAP_EVENT_ID)
        epoch = dtypes.uint32(ub_epoch[dtypes.int64(0)])
        self._scan_peer(gm_etc, peer, ub_etc, ub_row, my_rank_i32)

        # 逐行直推，每行 ngroups 笔（分片模式以 slice_id 起步、n_slices 步进）
        for i in cannbotdsl.range(slice_id, epn64, dtypes.int64(self._n_slices)):
            row = dtypes.int64(ub_row[dtypes.int64(0), i])
            if row >= dtypes.int64(0):
                # 目的槽行号 = epn + i
                slot_row = epn64 + i
                for g in range_constexpr(_MAX_GROUPS):
                    if g < ngroups:  # 编译期裁剪：缺组槽不发射
                        dst = dtypes.int64(self._group_rows[g]) + slot_row
                        remote_off = push_base + dtypes.uint64(dst) * dtypes.uint64(
                            row_bytes[g]
                        )
                        src_addr = tensor_address(reals[g]) + dtypes.uint64(
                            row
                        ) * dtypes.uint64(row_bytes[g])
                        ub_write(
                            peerh,
                            remote_off,
                            src_addr,
                            self._row_bytes[g],
                            xfer_rb,
                        )
        if const_expr(self._n_slices > 1):
            # 每个分片完成后写本地 (peer, slice) 标志（MTE3 同 pipe，数据
            # 先于标志）；slice-0 汇总本 peer 全部分片后再发远端 flag。
            slice_idx = dtypes.uint64(peer_id) * dtypes.uint64(
                int(self._n_slices)
            ) + dtypes.uint64(slice_id)
            slice_flag_addr = dtypes.uint64(ctx.localWsAddr) + (
                dtypes.uint64(PREFETCH_SLICE_FLAGS_OFF) + slice_idx * dtypes.uint64(4)
            )
            mem_copy(_gm_view(slice_flag_addr, 1, dtypes.uint32), ub_epoch)
            if slice_id == dtypes.int64(0):
                for k in range_constexpr(self._n_slices):
                    k_idx = dtypes.uint64(peer_id) * dtypes.uint64(
                        int(self._n_slices)
                    ) + dtypes.uint64(k)
                    spin_u32_ge(
                        ctx,
                        PREFETCH_SLICE_FLAGS_OFF + k_idx * dtypes.uint64(4),
                        epoch,
                    )
                ub_flag_write_snapshot(
                    peerh,
                    my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
                    ub_epoch,
                )
                spin_u32_ge(
                    ctx,
                    dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
                    epoch,
                )
        else:
            # 尾部 flag 与数据同通道保序（快照写首尾 fence——
            # MTE3 同 pipe：flag 落地即此前全部行已到对端）
            ub_flag_write_snapshot(
                peerh,
                my_rank_u64 * dtypes.uint64(NOTIFY_STRIDE),
                ub_epoch,
            )
            # 等对端收到本轮 flag
            spin_u32_ge(
                ctx,
                dtypes.uint64(peer) * dtypes.uint64(NOTIFY_STRIDE),
                epoch,
            )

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
        mem_copy(
            tile_slice(ub_etc, (1, epn), (0, 0)),
            tile_slice(gm_etc, (1, epn), (peer, 0)),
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


def _make_ubmem_push_host(cfg):
    @host
    def _push_host(
        k0,
        k1,
        k2,
        k3,
        k4,
        k5,
        gm_etc,
        gm_assign,
        gm_epoch,
        ctx: StructRef[MoonepCommCtx],
    ):
        # gm_assign 为签名统一占位（与 URMA 形态共用实参表；UBMEM 形态
        # 不读取）
        _MoonepPrefetchPushKernel(
            cfg.rank_size,
            cfg.epn,
            cfg.sizes,
            cfg.elem_bytes,
            cfg.ngroups,
            cfg.nblk,
            cfg.per_block,
            cfg.n_slices,
        )[cfg.nblk](
            k0,
            k1,
            k2,
            k3,
            k4,
            k5,
            gm_etc,
            gm_assign,
            gm_epoch,
            ctx,
        )

    return _push_host


def get_ubmem_program(cfg):
    """UBMEM 推送 program 缓存（``_PushConfig`` 键控——锁内原子烘焙）。"""
    with _UBMEM_LOCK:
        prog = _UBMEM_PROGRAMS.get(cfg)
        if prog is not None:
            return prog
        specs = [
            TensorSpec((cfg.epn, s), _dsl_dtype(b))
            for s, b in zip(cfg.sizes, cfg.elem_bytes)
        ]
        specs.append(TensorSpec((cfg.rank_size, cfg.epn), dtypes.int32))
        specs.append(TensorSpec((_ASSIGN_COLS * cfg.nblk,), dtypes.int32))
        specs.append(TensorSpec((1,), dtypes.int32))  # barrier epoch
        specs.append(StructRef[MoonepCommCtx])
        prog = cannbotdsl.compile(_make_ubmem_push_host(cfg), *specs)
        if len(_UBMEM_PROGRAMS) >= _MAX_UBMEM_PROGRAMS:
            _UBMEM_PROGRAMS.pop(next(iter(_UBMEM_PROGRAMS)))
        _UBMEM_PROGRAMS[cfg] = prog
    return prog
