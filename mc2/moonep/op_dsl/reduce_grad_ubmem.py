# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

"""reduce_grad 的 UbMem 直累 kernel（comm_model="UBMEM" 内存语义形态）。

确定性归并 kernel（tile 单写者 + 固定 peer 升序流水远读 + UB fp32 累加 + 单次
写回）：owner 经 UbMem 映射直读 peer 副本区。归并路径按 (row, group, chunk)
tile 分区——同一行的不同 chunk 写地址不重叠，可由不同 block 并行处理；
每个 chunk 内仍由一个 block 完成 seed → peer 升序远读 → UB fp32 累加 →
单次写回。全部 rank 规模复用 compact peer 压缩表（避免逐 tile 全 peer
扫描）。发射侧
``_det_issue`` 逐笔映射远读入流水环（零显式同步——完成追踪由 RingBuffer
按实际访问自动插入数据依赖），消费侧 ``_det_consume`` 以 depth 滞后窗
SIMD 累加。共享协议原语与 ``reduce_grad_urma.py`` 保持独立副本
（``@kernel`` 元类不支持子类化）。
"""

import threading

import cannbotdsl
import cannbotdsl as cbd
from cannbotdsl import TensorSpec, dtypes
from cannbotdsl.buffer import Buffer
from cannbotdsl.ring_buffer import RingBuffer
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
from cannbotdsl.tensor import MemLoc, make_layout, make_pointer, make_tensor, tile_slice
from cannbotdsl.types.datastruct import StructRef
from moonep_context import (
    BAR_FLAGS_OFF,
    HEAP_BASE,
)
from moonep_comm import (
    MoonepCommCtx,
    connection_from_address,
    spin_u32_ge,
    tensor_address,
)
from reduce_grad import _MAX_GRAD_GROUPS, _VL
from reduce_grad import _barrier_flags_put


@kernel
class _UbmemReduceAccKernel:
    """确定性归并 kernel（chunk 单写者 + 固定 peer 升序流水远读 + UB fp32
    累加 + 单次写回）。

    归并路径按 (row, group, chunk) tile 分区：同一行的不同 chunk 写地址
    不重叠，可由不同 block 并行处理；每个 chunk 内仍由一个 block 完成
    seed → peer 升序远读 → UB fp32 累加 → 单次写回。逐元素加法序列恒定，
    跨 run 逐位可重复，bf16/fp16 舍入从 R-1 次降为 1 次；R>8 也复用
    compact peer list，避免逐 tile 全 peer 扫描。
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
    ):
        self._rank_size = int(rank_size)
        self._epn = int(epn)
        self._sizes = tuple(int(s) for s in sizes)
        self._elem_bytes = tuple(int(b) for b in elem_bytes)
        self._ngroups = int(ngroups)
        self._copy_off = int(copy_off)
        self._row_bytes = tuple(s * b for s, b in zip(self._sizes, self._elem_bytes))
        self._chunks = tuple(int(c) for c in chunks)
        self._blocks = int(blocks)
        self._depth = int(depth)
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
        # 读块按连续 tile 区间分片。flag 写者块独立取前 n_writer 个
        # （peer 轮转分管）。
        n_rem = max(self._rank_size - 1, 0)
        self._n_writer = min(n_rem, self._blocks)
        self._per_writer = (
            (n_rem + self._n_writer - 1) // self._n_writer if self._n_writer else 0
        )
        self._n_read = self._blocks
        self._grad_bf16 = bool(grad_bf16)
        self._grad_fp16 = bool(grad_fp16)
        group_off = []
        gbase = int(copy_off)
        for g in range(3):
            group_off.append(gbase)
            gbase += self._epn * self._row_bytes[g]
        self._group_off = tuple(group_off)

    def __call__(
        self,
        k0,
        k1,
        k2,
        gm_etc_inv,
        gm_block_bounds,
        gm_epoch,
        ctx: StructRef[MoonepCommCtx],
    ):
        rank_size = self._rank_size
        reals = (k0, k1, k2)
        my_rank = dtypes.int64(ctx.rankId)
        my_rank_u64 = dtypes.uint64(ctx.rankId)
        epoch = dtypes.uint32(gm_epoch[dtypes.int64(0)])
        grad_dt = (
            dtypes.float16
            if self._grad_fp16
            else (dtypes.bfloat16 if self._grad_bf16 else dtypes.float32)
        )
        max_chunk = max(self._chunks)
        # grad dtype 流水环：读 k+1（MTE2 入环槽）∥ 消费 k
        # 出上一槽——换单槽 ub_tmp 的 WAW 串行；槽深
        # depth（≥2）越高在读腿上的在飞 chunk 越多（WAR 间隔 = depth-1）
        ub_pipe = RingBuffer(
            MemLoc.UB, grad_dt, make_layout((max_chunk,)), depth=self._depth
        )
        # UB 预算：16 位为 depth×2×chunk + 6×chunk；fp32 为
        # depth×4×chunk + 4×chunk。默认 depth16 会把 chunk 收敛到 4K，
        # 总占用约 164K，低于 depth3 + 16K 的 224K。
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
        blk = dtypes.int64(get_block_idx())
        tile_begin = dtypes.int64(gm_block_bounds[blk])
        tile_end = dtypes.int64(gm_block_bounds[blk + 1])
        if blk < dtypes.int64(self._n_read):
            # —— ① 头部屏障写者：my flag 写到本块分管的全部 peer
            #     （写者块 ≤ 常驻核数，先写完再等，不会分波互等）
            if blk < dtypes.int64(self._n_writer):
                _barrier_flags_put(
                    ctx,
                    blk,
                    my_rank_u64,
                    rank_size - 1,
                    self._n_writer,
                    self._per_writer,
                    gm_epoch,
                )
            connection = connection_from_address(dtypes.uint64(ctx.connection))
            inv_base = tensor_address(gm_etc_inv)
            # —— 确定性归并：行单写者 + 固定 peer 升序 + UB fp32 累加 +
            #     单次写（逐位可重复）——
            self._det_merge_compact(
                connection,
                reals,
                ctx,
                my_rank,
                epoch,
                inv_base,
                tile_begin,
                tile_end,
                ub_pipe,
                ub_acc,
                ub_seed,
                ub_out,
                ub_peer_compact,
                ub_peer_j,
            )

    @jit
    def _det_read_j(self, inv_base, i, p_actual, rank_size):
        """etc_inv[i, p_actual] 的 GM 标量读（load_bypass）。

        返回 int64 的 j（<0 = 无映射）。逐 tile 消费/发射侧各查一次——
        GM 标量读 ~百 ns 级，DCache 行内命中后随查随取。
        """
        j_t = make_tensor(
            make_pointer(
                dtypes.int32,
                inv_base + dtypes.uint64(i * rank_size + p_actual) * dtypes.uint64(4),
                MemLoc.GM,
            ),
            make_layout((1,)),
        )
        return dtypes.int64(cbd.scalar.load_bypass(j_t.ptr(0)))

    @jit
    def _det_build_peer_row(
        self,
        inv_base,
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
                j = self._det_read_j(inv_base, i, p_actual, rank_size)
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
                spin_u32_ge(
                    ctx,
                    dtypes.uint64(HEAP_BASE + BAR_FLAGS_OFF)
                    + dtypes.uint64(p) * dtypes.uint64(4),
                    epoch,
                )

    @jit
    def _det_seed_acc(self, reals, g, tile_idx, ub_acc, ub_seed):
        """seed 入 fp32 累加器（fp32 直通 acc；16 位经 seed 缓冲 + vf
        展开成 fp32）。"""
        chunk = int(self._chunks[g])
        home_tile = tile_slice(reals[g], (chunk,), (tile_idx,))
        if const_expr(not (self._grad_bf16 or self._grad_fp16)):
            mem_copy(tile_slice(ub_acc, (chunk,), (0,)), home_tile)
        else:
            mem_copy(tile_slice(ub_seed, (chunk,), (0,)), home_tile)
            with vf(mode="simd"):
                full = full_mask()
                for off in range_constexpr(0, chunk, _VL):
                    vstore(
                        ub_acc,
                        off,
                        vcast(
                            vload_unpack(
                                ub_seed,
                                off,
                                unpack_mode=UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=full,
                        ),
                        full,
                    )

    @jit
    def _det_consume(self, t, g, ub_peer_j, ub_pipe, ub_acc):
        """滞后窗消费侧：peer tc = t-depth 的贡献入 fp32 累加器
        （先消费后发射——环在飞数恒 ≤ depth）。"""
        depth = int(self._depth)
        chunk = int(self._chunks[g])
        tc = t - dtypes.int64(depth)
        if tc >= dtypes.int64(0):
            j_c = dtypes.int64(ub_peer_j[tc])
            if j_c >= dtypes.int64(0):
                slot = ub_pipe.next_read()
                # vf: acc += slot（fp32 直加；16 位 unpack+cast 后加）
                with vf(mode="simd"):
                    full = full_mask()
                    if const_expr(not (self._grad_bf16 or self._grad_fp16)):
                        for off in range_constexpr(0, chunk, _VL):
                            acc_v = vadd(
                                vload(ub_acc, off), vload(slot, off), mask=full
                            )
                            vstore(ub_acc, off, acc_v, full)
                    else:
                        for off in range_constexpr(0, chunk, _VL):
                            contrib = vcast(
                                vload_unpack(
                                    slot, off, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                            vstore(
                                ub_acc,
                                off,
                                vadd(vload(ub_acc, off), contrib, mask=full),
                                full,
                            )

    @jit
    def _det_issue(
        self,
        connection,
        i,
        t,
        c,
        g,
        n_valid,
        ub_peer_compact,
        ub_peer_j,
        ub_pipe,
    ):
        """滞后窗发射侧：peer t 的副本 chunk 映射远读入环下一槽。

        get_peer 取 compact 序号（连接表 0..R-2）；etc_inv 列取 actual
        rank（pa_i）——两者域不同，混用则 get_peer 越界 → mapped 野值 →
        远读地址无效（MTE 507035）。
        """
        if t < n_valid:
            j_i = dtypes.int64(ub_peer_j[t])
            if j_i >= dtypes.int64(0):
                chunk = int(self._chunks[g])
                elem = 2 if (self._grad_bf16 or self._grad_fp16) else 4
                grad_dt = (
                    dtypes.float16
                    if self._grad_fp16
                    else (dtypes.bfloat16 if self._grad_bf16 else dtypes.float32)
                )
                slot_w = ub_pipe.next_write()
                peer_compact = dtypes.int64(ub_peer_compact[t])
                peer = connection.get_peer(dtypes.uint32(dtypes.uint64(peer_compact)))
                mapped = dtypes.uint64(peer.get_mapped_addr(0))
                j64 = dtypes.int64(j_i)
                row_base = dtypes.uint64(
                    HEAP_BASE + int(self._group_off[g]) + j64 * int(self._row_bytes[g])
                )
                remote_src = make_tensor(
                    make_pointer(
                        grad_dt,
                        dtypes.int64(
                            mapped + row_base + dtypes.uint64(c * chunk * elem)
                        ),
                        MemLoc.GM,
                    ),
                    make_layout((chunk,)),
                )
                mem_copy(tile_slice(slot_w, (chunk,), (0,)), remote_src)

    @jit
    def _det_writeback(self, reals, g, tile_idx, ub_acc, ub_out):
        """单次写回 home chunk（终轮一次 dtype 舍入——逐位可重复的
        关键）。"""
        chunk = int(self._chunks[g])
        home_tile = tile_slice(reals[g], (chunk,), (tile_idx,))
        if const_expr(not (self._grad_bf16 or self._grad_fp16)):
            mem_copy(home_tile, tile_slice(ub_acc, (chunk,), (0,)))
        else:
            grad_dt = (
                dtypes.float16
                if self._grad_fp16
                else (dtypes.bfloat16 if self._grad_bf16 else dtypes.float32)
            )
            with vf(mode="simd"):
                full = full_mask()
                for off in range_constexpr(0, chunk, _VL):
                    vstore_pack(
                        ub_out,
                        off,
                        vcast(
                            vload(ub_acc, off),
                            grad_dt,
                            mask=full,
                            rounding=RoundingMode.RN,
                        ),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
            mem_copy(home_tile, tile_slice(ub_out, (chunk,), (0,)))

    @jit
    def _det_merge_compact(
        self,
        connection,
        reals,
        ctx,
        my_rank,
        epoch,
        inv_base,
        tile_begin,
        tile_end,
        ub_pipe,
        ub_acc,
        ub_seed,
        ub_out,
        ub_peer_compact,
        ub_peer_j,
    ):
        """compact 路径：按连续 tile 区间分配 block。

        每 (行, 组, chunk) tile：seed（home chunk，本地快读）入 fp32
        累加器 → peer 升序流水累加（读块内环深滞后窗，MTE2 读 ∥ vf 加）→
        单次写回 home chunk（一次 dtype 舍入）。行变更时重建该行的有效
        peer 压缩表（保持实际 rank 升序，因此逐元素加法顺序与全 peer
        扫描完全一致——逐位可重复）。
        """
        rank_size = int(self._rank_size)
        self._det_wait_peer_flags(ctx, my_rank, epoch)
        tiles_per_row = dtypes.int64(self._tiles_per_row)
        previous_row = dtypes.int64(-1)
        n_valid = dtypes.int32(0)
        for tile_id in cannbotdsl.range(tile_begin, tile_end, dtypes.int64(1)):
            i = tile_id // tiles_per_row
            tile_in_row = tile_id - i * tiles_per_row
            if i != previous_row:
                previous_row = i
                n_valid = self._det_build_peer_row(
                    inv_base,
                    i,
                    my_rank,
                    rank_size,
                    ub_peer_compact,
                    ub_peer_j,
                )
            if n_valid > dtypes.int32(0):
                start1 = dtypes.int64(self._group_tile_starts[1])
                start2 = dtypes.int64(self._group_tile_starts[2])
                if tile_in_row < start1:
                    self._det_merge_tile(
                        connection,
                        reals,
                        i,
                        0,
                        tile_in_row,
                        n_valid,
                        ub_pipe,
                        ub_acc,
                        ub_seed,
                        ub_out,
                        ub_peer_compact,
                        ub_peer_j,
                    )
                if tile_in_row >= start1 and tile_in_row < start2:
                    self._det_merge_tile(
                        connection,
                        reals,
                        i,
                        1,
                        tile_in_row - start1,
                        n_valid,
                        ub_pipe,
                        ub_acc,
                        ub_seed,
                        ub_out,
                        ub_peer_compact,
                        ub_peer_j,
                    )
                if tile_in_row >= start2:
                    self._det_merge_tile(
                        connection,
                        reals,
                        i,
                        2,
                        tile_in_row - start2,
                        n_valid,
                        ub_pipe,
                        ub_acc,
                        ub_seed,
                        ub_out,
                        ub_peer_compact,
                        ub_peer_j,
                    )

    @jit
    def _det_merge_tile(
        self,
        connection,
        reals,
        i,
        g,
        c,
        n_valid,
        ub_pipe,
        ub_acc,
        ub_seed,
        ub_out,
        ub_peer_compact,
        ub_peer_j,
    ):
        """Merge one deterministic (row, group, chunk) tile.

        t 遍历 [0, n_valid+depth)：发射侧读 peer t 入环，消费侧累加
        peer t-depth（issue t ∥ consume t-depth——发射-消费滞后窗使
        读腿在飞 depth 笔；t ≥ n_valid 后发射侧空转、消费侧收尾）。
        """
        chunk = int(self._chunks[g])
        n_c = int(self._sizes[g]) // chunk
        tile_idx = i * dtypes.int64(n_c) + c
        self._det_seed_acc(reals, g, tile_idx, ub_acc, ub_seed)
        n_iter = dtypes.int64(n_valid) + dtypes.int64(int(self._depth))
        for t in cannbotdsl.range(dtypes.int64(0), n_iter, dtypes.int64(1)):
            self._det_consume(t, g, ub_peer_j, ub_pipe, ub_acc)
            self._det_issue(
                connection,
                i,
                t,
                c,
                g,
                n_valid,
                ub_peer_compact,
                ub_peer_j,
                ub_pipe,
            )
        self._det_writeback(reals, g, tile_idx, ub_acc, ub_out)


# ---------------------------------------------------------------------------
_UBMEM_PROGRAMS = {}
_ACC_LOCK = threading.Lock()  # program 缓存写入互斥锁
# ★ 编译烘焙走模块级全局（get_ubmem_program 锁内赋值）：
#   声明行 + 赋值行成对改，漏 global 声明则局部遮蔽、按缺省值 trace
_ACC_R = 4
_ACC_EPN = 1
_ACC_SIZES = (1,)
_ACC_ELEM = (2,)
_ACC_NGROUPS = 2
_ACC_COPY_OFF = 0
_ACC_CHUNKS = (1,)
_ACC_BF16 = True
_ACC_FP16 = False  # fp16 梯度（16 位路径同 bf16——dtype 三选一）
_ACC_BLOCKS = 8
_ACC_DEPTH = 3  # 流水环槽深（UB = depth×max_chunk；2=issue#16 基线）


@host
def _reduce_ubmem_host(
    k0,
    k1,
    k2,
    gm_etc_inv,
    gm_block_bounds,
    gm_epoch,
    ctx: StructRef[MoonepCommCtx],
):
    """reduce host entry（仅 UbMem）：单 kernel——tile 单写者确定性归并
    （固定 peer 升序远读 + UB fp32 累加 + 单次写回）。"""
    _UbmemReduceAccKernel(
        _ACC_R,
        _ACC_EPN,
        _ACC_SIZES,
        _ACC_ELEM,
        _ACC_NGROUPS,
        _ACC_COPY_OFF,
        _ACC_CHUNKS,
        _ACC_BLOCKS,
        _ACC_BF16,
        _ACC_FP16,
        depth=_ACC_DEPTH,
    )[_ACC_BLOCKS](k0, k1, k2, gm_etc_inv, gm_block_bounds, gm_epoch, ctx)


def get_ubmem_program(spec):
    """直累 program 缓存（_ReduceSpec 键控——锁内原子烘焙）。"""
    with _ACC_LOCK:
        prog = _UBMEM_PROGRAMS.get(spec)
        if prog is not None:
            return prog
        global _ACC_R, _ACC_EPN, _ACC_SIZES, _ACC_ELEM
        global _ACC_NGROUPS, _ACC_COPY_OFF, _ACC_CHUNKS
        global _ACC_BF16, _ACC_BLOCKS, _ACC_FP16
        global _ACC_DEPTH
        _ACC_R = spec.rank_size
        _ACC_EPN = spec.epn
        _ACC_SIZES = spec.sizes
        _ACC_ELEM = spec.elem_bytes
        _ACC_NGROUPS = spec.ngroups
        _ACC_COPY_OFF = spec.copy_off
        _ACC_CHUNKS = spec.chunks
        _ACC_BF16 = spec.grad_bf16
        _ACC_FP16 = spec.grad_fp16
        _ACC_BLOCKS = spec.blocks
        _ACC_DEPTH = spec.depth
        i32 = dtypes.int32
        dt = (
            dtypes.float16
            if spec.grad_fp16
            else (dtypes.bfloat16 if spec.grad_bf16 else dtypes.float32)
        )
        specs = [TensorSpec((2 * spec.epn * s,), dt) for s in spec.sizes]
        specs.append(TensorSpec((spec.epn, spec.rank_size), i32))
        specs.append(TensorSpec((spec.blocks + 1,), i32))  # tile 分区 bounds
        specs.append(TensorSpec((1,), i32))  # epoch
        specs.append(StructRef[MoonepCommCtx])
        prog = cannbotdsl.compile(_reduce_ubmem_host, *specs)
        _UBMEM_PROGRAMS[spec] = prog
        return prog
