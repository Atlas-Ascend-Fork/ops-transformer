# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FlashGDNGrad 公共块内因果计算层（ScalarCausalMatmul 与因果向量操作数/结果原语）。"""

from __future__ import annotations

from cannbotdsl import (
    Buffer,
    Constexpr,
    MemLoc,
    PIPE,
    RoundingMode,
    const_expr,
    dtypes,
    from_tensor,
    make_layout,
    range_constexpr,
)
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import (
    get_block_idx,
    get_block_num,
    get_subblock_dim,
    get_subblock_id,
)
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    create_mask,
    update_mask,
    vadd,
    varange,
    vcast,
    vdup,
    vdups,
    vexp,
    vgather,
    vges,
    vload,
    vload_broadcast,
    vload_unpack,
    vlts,
    vmem_bar,
    vmul,
    vmuls,
    vneg,
    vnes,
    vpack,
    vreduce_sum,
    vreinterpret,
    vreinterpret_lanes,
    vselect,
    vstore,
    vstore_first,
    vstore_pack,
    vstore_strided,
    vsub,
)
from cannbotdsl.ops.sync import (
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

if __package__:
    from . import flash_gdn_grad as _flash_gdn_grad
    from .flash_gdn_grad_outputs import (
        _round_head_gradient,
        StageOneVector,
        _ROWS_PER_VECTOR,
        _StagedStageOneVector,
    )
else:
    import flash_gdn_grad as _flash_gdn_grad
    from flash_gdn_grad_outputs import (
        _round_head_gradient,
        StageOneVector,
        _ROWS_PER_VECTOR,
        _StagedStageOneVector,
    )


class ScalarCausalMatmul:
    """标量 gate 的局部因果收缩：系数驻留 L1，结果暂存在已有 GM 槽。"""

    def __init__(self, shared, stream_results=False):
        self.shared = shared
        self.stream_results = stream_results
        self.stream_result = None
        c, d = _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM
        # 预取下一块时 Q/K 两个 L1 面板用于高、低位；尾项使用同一缓冲区的第三个面板。
        planes = 3 if stream_results else 2
        operands = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((planes * c, d)), depth=1
        ).next_write()
        self.query_l1 = operands[:c, None]
        self.key_l1 = operands[c : 2 * c, None]
        self.tail_l1 = operands[2 * c : 3 * c, None] if stream_results else None
        # R、C 与 BF16(beta*K) 一起发布到连续的 L1 空间，共用一个同步编号。
        # 以 NZ 物理布局独立划分三个矩阵，不能沿逻辑行切片后再改宽度。
        width = _flash_gdn_grad.NZ_BLOCK_WIDTH
        matrix_bytes = c * c * _flash_gdn_grad.BF16_ELEMENT_BYTES
        coefficients = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((2 * c + d, c)), depth=1
        ).next_write()
        self.r_l1 = from_tensor(
            coefficients,
            data_format="nz",
            layout=make_layout((c, c)),
            physical_layout=make_layout((c // width, c // width, width, width)),
        )
        self.c_l1 = from_tensor(
            coefficients,
            offset=matrix_bytes,
            data_format="nz",
            layout=make_layout((c, c)),
            physical_layout=make_layout((c // width, c // width, width, width)),
        )
        self.beta_key_l1 = from_tensor(
            coefficients,
            offset=2 * matrix_bytes,
            data_format="nz",
            layout=make_layout((c, d)),
            physical_layout=make_layout((d // width, c // width, width, width)),
        )
        # gamma 已被折入 R/C；同一 16 KiB UB 先打包，再接收列向梯度。
        gamma = shared.batch_fp32[2]
        nz_layout = make_layout(
            (c // 16, c // 32, 16, 16),
            stride=((c // 32) * 256 + 16, 256, 16, 1),
        )
        self.high = from_tensor(
            gamma[: c // 4, None],
            dtype=dtypes.bfloat16,
            layout=make_layout((c // 2, c)),
            data_format="nz",
            physical_layout=nz_layout,
        )
        self.column = from_tensor(gamma, layout=make_layout((c, d // 2)))
        self.left = _flash_gdn_grad._cube_ring(
            MemLoc.L0A, dtypes.bfloat16, make_layout((c, c)), depth=1
        )
        self.right = _flash_gdn_grad._cube_ring(
            MemLoc.L0B, dtypes.bfloat16, make_layout((d, c)), depth=1
        )
        self.result = _flash_gdn_grad._cube_ring(
            MemLoc.L0C, dtypes.float32, make_layout((c, d)), depth=1
        )

    @jit
    def publish_packed_coefficients(
        self, gamma, coeff, lower, scale: dtypes.float32, valid
    ):
        # 每个 AIV 只生成自己负责的 32 行。R 含对角线，C 只取严格下三角。
        # 在原 32×128 FP32 槽内保留开头的 gate 表，其余空间放两块互不重叠的 NZ 数据。
        c = _flash_gdn_grad.CHUNK_SIZE
        pool = self.shared.batch_fp32[2]
        high_r = from_tensor(
            pool[4:16, None],
            dtype=dtypes.bfloat16,
            layout=make_layout((c // 2, c)),
            data_format="nz",
            physical_layout=self.high.physical_layout,
        )
        high_c = from_tensor(
            pool[16:28, None],
            dtype=dtypes.bfloat16,
            layout=make_layout((c // 2, c)),
            data_format="nz",
            physical_layout=self.high.physical_layout,
        )
        first = get_subblock_id() * (c // 2)
        stride = self.high.physical_layout.stride[0] // _flash_gdn_grad.NZ_BLOCK_WIDTH
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            packed, _ = update_mask(c, elem_bits=16)
            zero = vdups(0.0, dtypes.float32, mask=full)
            columns = vload(gamma, 0)
            for i in range(c // 2):
                row = first + i
                strict, _ = update_mask(row, elem_bits=32)
                inclusive, _ = update_mask(row + 1, elem_bits=32)
                live, _ = update_mask(c * max(0, min(1, valid - row)), elem_bits=32)
                # 衰减只求一次，两路乘法保持 FP32 运算顺序，最后统一舍入到 BF16。
                weight = vexp(
                    vsub(vload_broadcast(gamma, row), columns, mask=strict), mask=strict
                )
                r = vmuls(
                    vmul(vload(coeff, row * c), weight, mask=strict), scale, mask=strict
                )
                diagonal = vmuls(
                    vload_broadcast(coeff, row * c + row), scale, mask=full
                )
                r = vselect(
                    vselect(r, diagonal, cond_mask=strict), zero, cond_mask=inclusive
                )
                col = vmul(
                    vneg(vload(lower, row * c), mask=strict), weight, mask=strict
                )
                col = vselect(col, zero, cond_mask=strict)
                for plane in range_constexpr(2):
                    value = vselect(r if plane == 0 else col, zero, cond_mask=live)
                    low = vcast(
                        value, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    bits = vreinterpret(
                        vpack(vreinterpret_lanes(low, dtypes.uint32), dtypes.uint16),
                        dtypes.bfloat16,
                    )
                    vstore_strided(
                        high_r if plane == 0 else high_c,
                        i * _flash_gdn_grad.NZ_BLOCK_WIDTH,
                        bits,
                        packed,
                        block_stride=stride,
                        repeat_stride=0,
                    )
        mem_copy(self.r_l1.partition(dim=0, part_id=get_subblock_id()), high_r)
        mem_copy(self.c_l1.partition(dim=0, part_id=get_subblock_id()), high_c)

    @jit
    def _publish_coefficients(
        self, r, c_matrix, scale: dtypes.float32, kind: Constexpr[int], valid
    ):
        """R 包含对角线，C 只保留严格下三角。"""
        first = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
        nz_stride = self.high.physical_layout.stride[0]
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            packed, _ = update_mask(_flash_gdn_grad.CHUNK_SIZE, elem_bits=16)
            zero = vdups(0.0, dtypes.float32, mask=full)
            for local_row in range(_flash_gdn_grad.CHUNK_SIZE // 2):
                row = first + local_row
                strict, _ = update_mask(row, elem_bits=32)
                if const_expr(kind == 0):
                    inclusive, _ = update_mask(row + 1, elem_bits=32)
                    diagonal = vmuls(
                        vload_broadcast(r, row * _flash_gdn_grad.CHUNK_SIZE + row),
                        scale,
                        mask=full,
                    )
                    value = vselect(
                        vload(r, row * _flash_gdn_grad.CHUNK_SIZE),
                        diagonal,
                        cond_mask=strict,
                    )
                    value = vselect(value, zero, cond_mask=inclusive)
                else:
                    value = vselect(
                        vload(c_matrix, row * _flash_gdn_grad.CHUNK_SIZE),
                        zero,
                        cond_mask=strict,
                    )
                # 尾块补齐到 64 行；下三角约束同时屏蔽无效列。
                live, _ = update_mask(
                    _flash_gdn_grad.CHUNK_SIZE * max(0, min(1, valid - row)),
                    elem_bits=32,
                )
                value = vselect(value, zero, cond_mask=live)
                high = vcast(
                    value, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                )
                high_bits = vreinterpret(
                    vpack(vreinterpret_lanes(high, dtypes.uint32), dtypes.uint16),
                    dtypes.bfloat16,
                )
                vstore_strided(
                    self.high,
                    local_row * 16,
                    high_bits,
                    packed,
                    block_stride=nz_stride // 16,
                    repeat_stride=0,
                )
        destination = self.r_l1 if kind == 0 else self.c_l1
        mem_copy(destination.partition(dim=0, part_id=get_subblock_id()), self.high)

    @jit
    def _publish_beta_key(self, retired_r, k, gm_k, chunk):
        # 列向项要求 C.T @ BF16(beta * K)。把 beta 移到 C 上会改变舍入点。
        # R 已送入 L1，复用它的 UB 空间存放每个 AIV 负责的半块加权 K。
        c, d = _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.KEY_DIM
        panel = from_tensor(
            retired_r,
            dtype=dtypes.bfloat16,
            layout=make_layout((c // 2, d)),
            data_format="nz",
        )
        first = get_subblock_id() * (c // 2)
        if const_expr(not self.stream_results):
            # staged 的寄存器按特征分片，按行分片的 K 从已补零的缓存读取。
            mem_copy(
                self.shared.transfer_bf16,
                tile_slice(gm_k, (c // 2, d), (chunk * 2 + get_subblock_id(), 0)),
            )
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(c // 2):
                beta = vload_broadcast(self.shared.beta_tile, first + row)
                for half in range_constexpr(2):
                    offset = row * d + half * _flash_gdn_grad.LANES
                    if const_expr(self.stream_results):
                        key = vload(k, offset)
                    else:
                        key = vcast(
                            vload_unpack(
                                self.shared.transfer_bf16,
                                offset,
                                unpack_mode=UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                    low = vcast(
                        vmul(key, beta, mask=full),
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    )
                    self.shared._store_nz_half_row(panel, row, half, low)
        mem_copy(self.beta_key_l1.partition(dim=0, part_id=get_subblock_id()), panel)

    @jit
    def _multiply(
        self, matrix, feature, transpose: Constexpr[bool], initialize: Constexpr[bool]
    ):
        if const_expr(transpose):
            mem_copy(self.left.next_write(), matrix.permute((1, 0)))
        else:
            mem_copy(self.left.next_write(), matrix)
        mem_copy(self.right.next_write(), feature.permute((1, 0)))
        matmul(
            self.result.next_write(),
            self.left.next_read(),
            self.right.next_read(),
            init=initialize,
        )

    @jit
    def run(
        self,
        gm_q,
        gm_k,
        q,
        k,
        r,
        c_matrix,
        dq,
        dk,
        dgate,
        dbeta,
        scale: dtypes.float32,
        chunk,
        valid,
        gm_dq,
        gm_dk,
        gm_dg,
        raw_qk=None,
        write_pair=True,
    ):
        if const_expr(self.stream_results):
            self._run_row_results(
                gm_q,
                gm_k,
                q,
                k,
                r,
                c_matrix,
                dq,
                dk,
                dgate,
                dbeta,
                scale,
                chunk,
                valid,
                gm_dq,
                raw_qk,
                write_pair,
            )
        else:
            c, d = _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM
            mem_copy(self.query_l1, tile_slice(gm_q, (c, d), (chunk, 0)))
            mem_copy(self.key_l1, tile_slice(gm_k, (c, d), (chunk, 0)))
            self._publish_coefficients(r, c_matrix, scale, 0, valid)
            self._publish_coefficients(r, c_matrix, scale, 1, valid)
            self._publish_beta_key(r, k, gm_k, chunk)
            # 同一 L1 Tensor 的生产消费由编译器建立依赖，不在此重置存活的片上缓冲。
            # dQ=R@K，KR=C@K。
            self._multiply(self.r_l1, self.key_l1, False, True)
            mem_copy(tile_slice(gm_dq, (c, d), (chunk, 0)), self.result.next_read())
            self._multiply(self.c_l1, self.key_l1, False, True)
            mem_copy(tile_slice(gm_dg, (c, d), (chunk, 0)), self.result.next_read())
            # 列向贡献 COL=R.T@Q + C.T@BF16(beta*K)，两项在 FP32 L0C 中累加。
            self._multiply(self.r_l1, self.query_l1, True, True)
            self._multiply(self.c_l1, self.beta_key_l1, True, False)
            mem_copy(tile_slice(gm_dk, (c, d), (chunk, 0)), self.result.next_read())
            # 仅 Cube 写入三个 GM 结果；通知 AIV 的搬入流水，避免反向握手阻塞下一段。
            _flash_gdn_grad.cube_sync_all()
            _flash_gdn_grad.cube_sync_block_arrive(PIPE.MTE3, 11, mode=2)
            vec_sync_block_wait(PIPE.MTE2, 11, mode=2)
            # 三个 GM 槽由当前 task/chunk 独占，外层稍后才消费最终结果。
            # 暂存 DQ/KR/COL，AIV 取回后覆盖为最终 DQ/DK/DG；不新增 GM 分配。
            mem_copy(dq, tile_slice(gm_dq, (c, d // 2), (chunk, get_subblock_id())))
            mem_copy(dk, tile_slice(gm_dg, (c, d // 2), (chunk, get_subblock_id())))
            mem_copy(
                self.column, tile_slice(gm_dk, (c, d // 2), (chunk, get_subblock_id()))
            )
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                for row in range(c):
                    offset = row * _flash_gdn_grad.D_HALF
                    qi, ki = vload(q, offset), vload(k, offset)
                    qr, kr = vload(dq, offset), vload(dk, offset)
                    krow = vmul(
                        vload_broadcast(self.shared.beta_tile, row), kr, mask=full
                    )
                    total = vadd(krow, vload(self.column, offset), mask=full)
                    # dK=beta*KR+COL；dG=Q*dQ+2*K*(beta*KR)-K*dK。
                    dg = vsub(
                        vadd(
                            vmul(qi, qr, mask=full),
                            vmuls(vmul(ki, krow, mask=full), 2.0, mask=full),
                            mask=full,
                        ),
                        vmul(ki, total, mask=full),
                        mask=full,
                    )
                    vstore(dk, offset, total, full)
                    vstore(dgate, offset, dg, full)
                    # 两个 AIV 分别归约 64 个 feature；后续沿用原 beta 合并逻辑。
                    vstore_first(
                        dbeta, row, vreduce_sum(vmul(ki, kr, mask=full), mask=full)
                    )

    @jit
    def _run_row_results(
        self,
        gm_q,
        gm_k,
        q,
        k,
        r,
        c_matrix,
        dq,
        dk,
        dgate,
        dbeta,
        scale,
        chunk,
        valid,
        gm_dq,
        raw_qk,
        write_pair,
    ):
        c, d = _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM
        if const_expr(raw_qk is not None) and valid == c:
            mem_copy(
                self.query_l1, _flash_gdn_grad._full_token_tile(raw_qk[0], raw_qk[2], d)
            )
            mem_copy(
                self.key_l1, _flash_gdn_grad._full_token_tile(raw_qk[1], raw_qk[2], d)
            )
        else:
            mem_copy(self.query_l1, tile_slice(gm_q, (c, d), (chunk, 0)))
            mem_copy(self.key_l1, tile_slice(gm_k, (c, d), (chunk, 0)))
        if const_expr(raw_qk is None):
            self._publish_coefficients(r, c_matrix, scale, 0, valid)
            self._publish_coefficients(r, c_matrix, scale, 1, valid)
        self._publish_beta_key(r, k, gm_k, chunk)
        _flash_gdn_grad.cube_sync_all()
        vec_sync_all()
        _flash_gdn_grad._state_cache_rewind(reset_sync_id=True)
        uf_prefix = Buffer(
            MemLoc.UB, dtypes.uint8, make_layout((196608,)), data_format="nd"
        )
        stream = Buffer(MemLoc.UB, dtypes.float32, make_layout((c // 2, d)))
        # 先消费DQ再复用同一依赖资源接收KR，避免三个结果排队等待同一次VF。
        self._multiply(self.r_l1, self.key_l1, False, True)
        mem_copy(stream, self.result.next_read().partition(dim=0))
        if write_pair:
            mem_copy(
                tile_slice(gm_dq, (c // 2, d), (chunk * 2 + get_subblock_id(), 0)),
                stream,
            )
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for i in range(c):
                offset = i * _flash_gdn_grad.D_HALF
                row_grad = vload(stream, offset)
                if const_expr(raw_qk is not None):
                    vstore(dq, offset, row_grad, full)
                vstore(q, offset, vmul(vload(q, offset), row_grad, mask=full), full)
        self._multiply(self.c_l1, self.key_l1, False, True)
        mem_copy(stream, self.result.next_read().partition(dim=0))
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            first = get_subblock_id() * (c // 2)
            for row in range(c // 2):
                half0 = vdups(0.0, dtypes.float32, mask=full)
                for half in range_constexpr(2):
                    offset = row * d + half * _flash_gdn_grad.D_HALF
                    ki = vload(k, offset)
                    kr = vload(stream, offset)
                    krow = vmul(
                        vload_broadcast(self.shared.beta_tile, first + row),
                        kr,
                        mask=full,
                    )
                    vstore(dk, offset, krow, full)
                    vstore(
                        q,
                        offset,
                        vadd(
                            vload(q, offset),
                            vmuls(vmul(ki, krow, mask=full), 2.0, mask=full),
                            mask=full,
                        ),
                        full,
                    )
                    subtotal = vreduce_sum(vmul(ki, kr, mask=full), mask=full)
                    if const_expr(half == 0):
                        half0 = subtotal
                    else:
                        vstore_first(dbeta, row, vadd(half0, subtotal, mask=full))
        self._multiply(self.r_l1, self.query_l1, True, True)
        self._multiply(self.c_l1, self.beta_key_l1, True, False)
        mem_copy(stream, self.result.next_read().partition(dim=0))
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for i in range(c):
                offset = i * _flash_gdn_grad.D_HALF
                total = vadd(vload(dk, offset), vload(stream, offset), mask=full)
                dg = vsub(
                    vload(q, offset),
                    vmul(vload(k, offset), total, mask=full),
                    mask=full,
                )
                vstore(dk, offset, total, full)
                vstore(dgate, offset, dg, full)


class DirectCausalDeltaVector:
    """计算相对 gate 矩阵乘，每个 AIV 负责 64 个 feature 通道。"""

    def __init__(
        self,
        shared,
        adjacent_decay=False,
        row_results=False,
        defer_beta=False,
        direct_tiles=False,
        packed_gate=False,
    ):
        self.packed_gate = packed_gate
        self.direct_tiles = direct_tiles
        self.shared = shared
        self.defer_beta = defer_beta
        self.row_results = row_results
        self.adjacent_decay = adjacent_decay
        self.query = shared.batch_fp32[0]
        self.key = shared.batch_fp32[1]
        self.gamma = shared.batch_fp32[2]
        self.dq = shared.wy_diagonal_residual[0]
        self.dk = shared.wy_diagonal_residual[1]
        self.beta = shared.beta_tile
        self.partial_beta = shared.partial_beta
        self.scalar_cube_enabled = not adjacent_decay and not shared.direct_results
        self.scalar_cube = (
            ScalarCausalMatmul(shared, row_results)
            if self.scalar_cube_enabled
            else None
        )

    @jit
    def process_chunk(
        self,
        gm_q,
        gm_k,
        gm_g,
        gm_b,
        gm_a,
        gm_l,
        gm_dq,
        gm_dk,
        gm_dg,
        gm_db,
        gm_partial,
        scale,
        chunk,
        valid,
        scalar_gate: Constexpr[bool] = False,
        raw_qk=None,
        write_pair=True,
    ):
        feature = get_subblock_id()
        row_result = (
            self.row_results
            and scalar_gate
            and gm_q.dtype == dtypes.bfloat16
            and gm_k.dtype == dtypes.bfloat16
        )
        if const_expr(row_result):
            q = from_tensor(
                self.query,
                layout=make_layout(
                    (
                        _flash_gdn_grad.CHUNK_SIZE // 2,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    )
                ),
            )
            k = from_tensor(
                self.key,
                layout=make_layout(
                    (
                        _flash_gdn_grad.CHUNK_SIZE // 2,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    )
                ),
            )
            raw_q = from_tensor(
                self.shared.batch_bf16[0],
                dtype=dtypes.bfloat16,
                layout=make_layout(
                    (
                        _flash_gdn_grad.CHUNK_SIZE // 2,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    )
                ),
            )
            raw_k = from_tensor(
                self.shared.batch_bf16[1],
                dtype=dtypes.bfloat16,
                layout=make_layout(
                    (
                        _flash_gdn_grad.CHUNK_SIZE // 2,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                    )
                ),
            )
            if const_expr(raw_qk is not None) and valid == _flash_gdn_grad.CHUNK_SIZE:
                rows = _flash_gdn_grad.CHUNK_SIZE // 2
                mem_copy(
                    raw_q,
                    _flash_gdn_grad._token_rows_tile(
                        raw_qk[0],
                        raw_qk[2] + rows * feature,
                        rows,
                        _flash_gdn_grad.KEY_DIM,
                    ),
                )
            else:
                mem_copy(
                    raw_q,
                    tile_slice(
                        gm_q,
                        (
                            _flash_gdn_grad.CHUNK_SIZE // 2,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (chunk * 2 + feature, 0),
                    ),
                )
            if const_expr(not self.packed_gate):
                mem_copy(
                    raw_k,
                    tile_slice(
                        gm_k,
                        (
                            _flash_gdn_grad.CHUNK_SIZE // 2,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        ),
                        (chunk * 2 + feature, 0),
                    ),
                )
            self._convert_qk(raw_q, raw_k, q, k)
            g = from_tensor(
                self.gamma,
                layout=make_layout(
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
                ),
            )
        else:
            q = from_tensor(
                self.query,
                layout=make_layout(
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
                ),
            )
            k = from_tensor(
                self.key,
                layout=make_layout(
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
                ),
            )
            g = from_tensor(
                self.gamma,
                layout=make_layout(
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
                ),
            )
            if const_expr(gm_q.dtype == dtypes.float32):
                mem_copy(
                    q,
                    tile_slice(
                        gm_q,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF),
                        (chunk, feature),
                    ),
                )
                mem_copy(
                    k,
                    tile_slice(
                        gm_k,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF),
                        (chunk, feature),
                    ),
                )
            else:
                raw_q = from_tensor(
                    self.shared.batch_bf16[0],
                    dtype=dtypes.bfloat16,
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
                    ),
                )
                raw_k = from_tensor(
                    self.shared.batch_bf16[1],
                    dtype=dtypes.bfloat16,
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
                    ),
                )
                mem_copy(
                    raw_q,
                    tile_slice(
                        gm_q,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF),
                        (chunk, feature),
                    ),
                )
                mem_copy(
                    raw_k,
                    tile_slice(
                        gm_k,
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF),
                        (chunk, feature),
                    ),
                )
                self._convert_qk(raw_q, raw_k, q, k)
        if const_expr(not self.packed_gate):
            mem_copy(
                g,
                tile_slice(
                    gm_g,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF),
                    (chunk, feature),
                ),
            )
        if const_expr(gm_b.dtype == dtypes.float32):
            mem_copy(
                self.beta, tile_slice(gm_b, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,))
            )
        else:
            mem_copy(
                self.shared.bf16_scalars.next_write(),
                tile_slice(gm_b, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
            )
            self._convert_beta(self.shared.bf16_scalars.next_read())
        work = from_tensor(
            self.shared.value_gradient.next_write(),
            layout=make_layout(
                (2 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
            ),
        )
        lower = tile_slice(
            work, (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF), (0, 0)
        )
        dg = tile_slice(
            work, (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF), (1, 0)
        )
        coefficients = from_tensor(
            self.shared.value_output.next_write(),
            dtype=dtypes.float32,
            layout=make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
            ),
        )
        if const_expr(row_result and raw_qk is not None):
            # 两个 AIV 按行分工，dAqk 与 d_lower 各读半块。UB 保留原来的行号和后续复用位置。
            dims = (_ROWS_PER_VECTOR, _flash_gdn_grad.CHUNK_SIZE)
            mem_copy(
                tile_slice(coefficients, dims, (feature, 0)),
                tile_slice(gm_a, dims, (feature, 0)),
            )
            mem_copy(
                tile_slice(lower, dims, (feature, 0)),
                tile_slice(gm_l, dims, (chunk * 2 + feature, 0)),
            )
        else:
            mem_copy(
                coefficients,
                tile_slice(
                    gm_a,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                    (0 if self.direct_tiles else chunk, 0),
                ),
            )
            mem_copy(
                lower,
                tile_slice(
                    gm_l,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE),
                    (chunk, 0),
                ),
            )
        coefficients = from_tensor(
            self.shared.value_output.next_read(),
            dtype=dtypes.float32,
            layout=make_layout(
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.CHUNK_SIZE)
            ),
        )
        if const_expr(self.adjacent_decay):
            self._prepare_lower(lower, valid)
        elif const_expr(row_result and raw_qk is not None):
            self.scalar_cube.publish_packed_coefficients(
                g, coefficients, lower, scale, valid
            )
        else:
            self._prepare_causal_coefficients(
                g,
                coefficients,
                lower,
                scale,
                valid,
                owned_rows=const_expr(
                    self.scalar_cube_enabled
                    and scalar_gate
                    and gm_q.dtype == dtypes.bfloat16
                    and gm_k.dtype == dtypes.bfloat16
                ),
            )
        # 相邻衰减分支保留原递推；其余路径使用按 token 对预计算的因果系数。
        if const_expr(
            self.scalar_cube_enabled
            and scalar_gate
            and gm_q.dtype == dtypes.bfloat16
            and gm_k.dtype == dtypes.bfloat16
        ):
            result_shape = (
                (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                if self.row_results
                else (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
            )
            self.scalar_cube.run(
                gm_q,
                gm_k,
                q,
                k,
                coefficients,
                lower,
                from_tensor(self.dq, layout=make_layout(result_shape)),
                from_tensor(self.dk, layout=make_layout(result_shape)),
                from_tensor(dg, layout=make_layout(result_shape)),
                self.partial_beta,
                scale,
                chunk,
                valid,
                gm_dq,
                gm_dk,
                gm_dg,
                raw_qk,
                write_pair,
            )
        else:
            self._compute(
                q,
                k,
                g,
                coefficients,
                lower,
                dg,
                self.partial_beta,
                scale,
                valid,
                self.adjacent_decay,
            )
        if const_expr(row_result):
            shape = (
                _flash_gdn_grad.CHUNK_SIZE // 2,
                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
            )
            output_tile = (chunk * 2 + feature, 0)
            if write_pair:
                mem_copy(
                    tile_slice(gm_dk, shape, output_tile),
                    from_tensor(self.dk, layout=make_layout(shape)),
                )
            # pair 按行生产，按特征半区消费。每个 AIV 发布两个半区各 32 个标量。
            if self.compact:
                rows = _flash_gdn_grad.CHUNK_SIZE // 2
                packed = self.shared.fp32_rows[6]
                with vf(mode="simd"):
                    full = create_mask(pattern="all")
                    for half in range_constexpr(2):
                        for r in range(rows):
                            value = vload(
                                dg,
                                r * _flash_gdn_grad.KEY_DIM
                                + half * _flash_gdn_grad.D_HALF,
                            )
                            vstore_first(
                                packed, half * rows + r, vreduce_sum(value, mask=full)
                            )
                    vmem_bar("vst_vld")
                for half in range_constexpr(2):
                    mem_copy(
                        tile_slice(
                            gm_dg,
                            (1, rows),
                            (chunk * _flash_gdn_grad.CHUNK_SIZE, half * 2 + feature),
                        ),
                        tile_slice(packed, (1, rows), (0, half)),
                    )
            else:
                mem_copy(
                    tile_slice(gm_dg, shape, output_tile),
                    from_tensor(dg, layout=make_layout(shape)),
                )
            # 每个 AIV 拥有32个完整token，无需借GM交换feature部分和。
            mem_copy(
                tile_slice(
                    gm_db, (_flash_gdn_grad.CHUNK_SIZE // 2,), (chunk * 2 + feature,)
                ),
                from_tensor(
                    self.partial_beta,
                    layout=make_layout((_flash_gdn_grad.CHUNK_SIZE // 2,)),
                ),
            )
            if const_expr(not self.defer_beta):
                vec_sync_all()
                vec_sync_block_arrive(PIPE.MTE3, 1, mode=1)
                vec_sync_block_wait(PIPE.MTE2, 1, mode=1)
                _flash_gdn_grad._state_cache_rewind(reset_sync_id=True)
        else:
            mem_copy(
                tile_slice(
                    gm_dq,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF),
                    (chunk, feature),
                ),
                from_tensor(
                    self.dq,
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
                    ),
                ),
            )
            mem_copy(
                tile_slice(
                    gm_dk,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF),
                    (chunk, feature),
                ),
                from_tensor(
                    self.dk,
                    layout=make_layout(
                        (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
                    ),
                ),
            )
            mem_copy(
                tile_slice(
                    gm_dg,
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF),
                    (chunk, feature),
                ),
                tile_slice(
                    from_tensor(
                        self.shared.value_gradient.next_read(),
                        layout=make_layout(
                            (2 * _flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF)
                        ),
                    ),
                    (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.D_HALF),
                    (1, 0),
                ),
            )
            mem_copy(
                tile_slice(
                    gm_partial,
                    (1, _flash_gdn_grad.CHUNK_SIZE),
                    (chunk * _flash_gdn_grad.CHUNK_SIZE, feature),
                ),
                self.partial_beta,
            )
            if const_expr(self.shared.fuse_base):
                # WY 汇合处 Cube 已结束，仅需配对 AIV 的 feature 部分和用于当前归约及行交换。
                vec_sync_all()
                vec_sync_block_arrive(PIPE.MTE3, 1, mode=1)
                vec_sync_block_wait(PIPE.S, 1, mode=1)
                _flash_gdn_grad._state_cache_rewind(reset_sync_id=True)
            else:
                _flash_gdn_grad._sync_cube_vector_handoff(1, reset_sync_id=True)
            if get_subblock_id() == 0:
                mem_copy(
                    self.shared.fp32_rows[0],
                    tile_slice(
                        gm_partial,
                        (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                        (chunk * _flash_gdn_grad.CHUNK_SIZE, 0),
                    ),
                )
                self._sum_beta(
                    self.shared.fp32_rows[0], self.shared.beta_gradient.next_write()
                )
                mem_copy(
                    tile_slice(gm_db, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
                    self.shared.beta_gradient.next_read(),
                )

    @jit
    def _convert_qk(self, raw_q, raw_k, q, k):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(_flash_gdn_grad.CHUNK_SIZE):
                qr = vcast(
                    vload_unpack(
                        raw_q,
                        row * _flash_gdn_grad.D_HALF,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    ),
                    dtypes.float32,
                    mask=full,
                )
                kr = vcast(
                    vload_unpack(
                        raw_k,
                        row * _flash_gdn_grad.D_HALF,
                        unpack_mode=UnpackMode.B16_TO_B32,
                    ),
                    dtypes.float32,
                    mask=full,
                )
                vstore(q, row * _flash_gdn_grad.D_HALF, qr, full)
                vstore(k, row * _flash_gdn_grad.D_HALF, kr, full)

    @jit
    def _convert_beta(self, source):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            value = vcast(
                vload_unpack(source, 0, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=full,
            )
            vstore(self.beta, 0, value, full)

    @jit
    def _prepare_lower(self, lower, valid):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for row in range(valid):
                causal, _ = update_mask(row, elem_bits=32)
                # 只保留 j < i，在此对 d_lower 取一次负号。
                lower_value = vselect(
                    vneg(vload(lower, row * _flash_gdn_grad.CHUNK_SIZE), mask=full),
                    vdups(0.0, dtypes.float32, mask=full),
                    cond_mask=causal,
                )
                vstore(lower, row * _flash_gdn_grad.CHUNK_SIZE, lower_value, full)

    @jit
    def _prepare_causal_coefficients(
        self, gamma, coeff, lower, scale, valid, owned_rows: Constexpr[bool] = False
    ):
        # 仅对 j < i 计算指数以避免溢出，所有特征通道共用系数缓冲。
        first_row = 1
        last_row = valid
        if const_expr(owned_rows):
            # Cube系数本就由两个AIV各发布32行，只计算本AIV会发布的行，避免重复构造整张矩阵。
            first_row = max(1, get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2))
            last_row = min(
                valid, (get_subblock_id() + 1) * (_flash_gdn_grad.CHUNK_SIZE // 2)
            )
        with vf(mode="simd"):
            active, _ = update_mask(valid, elem_bits=32)
            if const_expr(self.packed_gate):
                columns = vload(gamma, 0)
            else:
                indices = vmuls(
                    varange(0, dtypes.uint32), _flash_gdn_grad.D_HALF, mask=active
                )
                columns = vgather(gamma, indices, mask=active)
            for row in range(first_row, last_row):
                causal, _ = update_mask(row, elem_bits=32)
                weight = vexp(
                    vsub(
                        vload_broadcast(
                            gamma,
                            row if self.packed_gate else row * _flash_gdn_grad.D_HALF,
                        ),
                        columns,
                        mask=causal,
                    ),
                    mask=causal,
                )
                # R_ij仅依赖token对，先按列并行做原顺序的乘法与BF16舍入。
                # 严格下三角原地覆盖；对角线保留原始dAqk，仍由原对角代码处理。
                a = vmuls(
                    vmul(
                        vload(coeff, row * _flash_gdn_grad.CHUNK_SIZE),
                        weight,
                        mask=causal,
                    ),
                    scale,
                    mask=causal,
                )
                if const_expr(not owned_rows):
                    a = vcast(
                        vcast(
                            a, dtypes.bfloat16, mask=causal, rounding=RoundingMode.RN
                        ),
                        dtypes.float32,
                        mask=causal,
                    )
                vstore(coeff, row * _flash_gdn_grad.CHUNK_SIZE, a, causal)
                # 先施加门控衰减，再舍入到 BF16，所有特征共用同一个因果系数。
                c = vmul(
                    vneg(vload(lower, row * _flash_gdn_grad.CHUNK_SIZE), mask=causal),
                    weight,
                    mask=causal,
                )
                c = vcast(
                    vcast(c, dtypes.bfloat16, mask=causal, rounding=RoundingMode.RN),
                    dtypes.float32,
                    mask=causal,
                )
                vstore(lower, row * _flash_gdn_grad.CHUNK_SIZE, c, causal)

    @jit
    def _compute(
        self,
        query,
        key,
        gamma,
        coeff,
        lower,
        dgate,
        dbeta,
        scale: dtypes.float32,
        valid,
        adjacent_decay: Constexpr[bool],
    ):
        # QK 分支贡献 dQ 和 dK，KK 分支的 dK 需要累加行端与列端两项。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in range(valid, _flash_gdn_grad.CHUNK_SIZE):
                vstore(self.dq, row * _flash_gdn_grad.D_HALF, zero, full)
                vstore(self.dk, row * _flash_gdn_grad.D_HALF, zero, full)
                vstore(dgate, row * _flash_gdn_grad.D_HALF, zero, full)
                vstore_first(dbeta, row, zero)
            vmem_bar("vst_vld")
            if const_expr(adjacent_decay):
                # 私有 g_cumsum 存储此时结束使用；倒序转换会在复用原相邻元素前先读完二者。
                for index in range(1, valid):
                    row = valid - index
                    step = vexp(
                        vsub(
                            vload(gamma, row * _flash_gdn_grad.D_HALF),
                            vload(gamma, (row - 1) * _flash_gdn_grad.D_HALF),
                            mask=full,
                        ),
                        mask=full,
                    )
                    vstore(gamma, row * _flash_gdn_grad.D_HALF, step, full)
                vmem_bar("vst_vld")
            for row in range(valid):
                if const_expr(query.dtype == dtypes.float32):
                    qi = vload(query, row * _flash_gdn_grad.D_HALF)
                    ki = vload(key, row * _flash_gdn_grad.D_HALF)
                else:
                    qi = vcast(
                        vload_unpack(
                            query,
                            row * _flash_gdn_grad.D_HALF,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                    ki = vcast(
                        vload_unpack(
                            key,
                            row * _flash_gdn_grad.D_HALF,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                bi = vload_broadcast(self.beta, row)
                # 将 beta 加权后的 K 舍入为 BF16，再用于列方向的梯度计算。
                bki = vcast(
                    vcast(
                        vmul(bi, ki, mask=full),
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    ),
                    dtypes.float32,
                    mask=full,
                )
                dq = zero
                kr = zero
                weight = vdups(1.0, dtypes.float32, mask=full)
                for index in range(row):
                    if const_expr(adjacent_decay):
                        col = row - 1 - index
                    else:
                        col = index
                    if const_expr(key.dtype == dtypes.float32):
                        kj = vload(key, col * _flash_gdn_grad.D_HALF)
                    else:
                        kj = vcast(
                            vload_unpack(
                                key,
                                col * _flash_gdn_grad.D_HALF,
                                unpack_mode=UnpackMode.B16_TO_B32,
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                    if const_expr(adjacent_decay):
                        # exp(G_i-G_j)=连乘 exp(G_t-G_(t-1))，t 从 j+1 到 i。
                        # 沿列倒序只乘有界衰减，无需逆指数或 gate 跨度拆分。
                        weight = vmul(
                            weight,
                            vload(gamma, (col + 1) * _flash_gdn_grad.D_HALF),
                            mask=full,
                        )
                    if const_expr(adjacent_decay):
                        a = vmuls(
                            vmul(
                                vload_broadcast(
                                    coeff, row * _flash_gdn_grad.CHUNK_SIZE + col
                                ),
                                weight,
                                mask=full,
                            ),
                            scale,
                            mask=full,
                        )
                        # 与 FLA 一致，query 和 key 矩阵乘之前，均先舍入经过 gate 加权和 scale 缩放的因果系数。
                        a = vcast(
                            vcast(
                                a, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                    else:
                        # 每个feature共用同一R_ij，不再逐feature重复缩放和类型转换。
                        a = vload_broadcast(
                            coeff, row * _flash_gdn_grad.CHUNK_SIZE + col
                        )
                    lower_value = vload_broadcast(
                        lower, row * _flash_gdn_grad.CHUNK_SIZE + col
                    )
                    if const_expr(adjacent_decay):
                        # d_lower 先乘衰减并舍入为 BF16，再与 K 相乘。
                        lower_value = vcast(
                            vcast(
                                vmul(lower_value, weight, mask=full),
                                dtypes.bfloat16,
                                mask=full,
                                rounding=RoundingMode.RN,
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                    dq = vadd(dq, vmul(a, kj, mask=full), mask=full)
                    kr = vadd(kr, vmul(lower_value, kj, mask=full), mask=full)
                    column_term = vadd(
                        vmul(a, qi, mask=full),
                        vmul(lower_value, bki, mask=full),
                        mask=full,
                    )
                    kc = vadd(
                        vload(self.dk, col * _flash_gdn_grad.D_HALF),
                        column_term,
                        mask=full,
                    )
                    vstore(self.dk, col * _flash_gdn_grad.D_HALF, kc, full)
                # 前面的行不影响当前对角 key 行，可直接初始化；行尾单个屏障同时发布之前列的更新，供下一行使用。
                diagonal = vmuls(
                    vload_broadcast(coeff, row * _flash_gdn_grad.CHUNK_SIZE + row),
                    scale,
                    mask=full,
                )
                diagonal = vcast(
                    vcast(
                        diagonal, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    ),
                    dtypes.float32,
                    mask=full,
                )
                dq = vadd(dq, vmul(diagonal, ki, mask=full), mask=full)
                diagonal_key = vmul(diagonal, qi, mask=full)
                # 行端贡献为 dβ = <K, kr>，dK = β * kr。
                db = vreduce_sum(vmul(ki, kr, mask=full), mask=full)
                krow = vmul(bi, kr, mask=full)
                dk = vadd(diagonal_key, krow, mask=full)
                vstore(self.dq, row * _flash_gdn_grad.D_HALF, dq, full)
                vstore(self.dk, row * _flash_gdn_grad.D_HALF, dk, full)
                # 等待所有后续行到达后，再累计列方向 gate 贡献。
                dg = vadd(
                    vmul(qi, dq, mask=full),
                    vmuls(vmul(ki, krow, mask=full), 2.0, mask=full),
                    mask=full,
                )
                vstore(dgate, row * _flash_gdn_grad.D_HALF, dg, full)
                vstore_first(dbeta, row, db)
                vmem_bar("vst_vld")
            for row in range(valid):
                if const_expr(key.dtype == dtypes.float32):
                    ki = vload(key, row * _flash_gdn_grad.D_HALF)
                else:
                    ki = vcast(
                        vload_unpack(
                            key,
                            row * _flash_gdn_grad.D_HALF,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=full,
                    )
                # 指数差对行端取正、列端取负，归约后得到行和减列和。
                dg = vsub(
                    vload(dgate, row * _flash_gdn_grad.D_HALF),
                    vmul(ki, vload(self.dk, row * _flash_gdn_grad.D_HALF), mask=full),
                    mask=full,
                )
                vstore(dgate, row * _flash_gdn_grad.D_HALF, dg, full)

    @jit
    def _sum_beta(self, partial, output):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            vstore(
                output,
                0,
                vadd(
                    vload(partial, 0),
                    vload(partial, _flash_gdn_grad.CHUNK_SIZE),
                    mask=full,
                ),
                full,
            )


class StageOneInverseMaskVector:
    """对 Cube 结果施加负号和严格下三角掩码。"""

    def __init__(self, shared: StageOneVector | None = None):
        self.batch_rows = shared is not None and shared.batch_rows
        self.direct_result = shared is not None and shared.direct_results
        self.inverse_channel = shared.causal_results[2] if self.direct_result else None
        if self.batch_rows:
            self.block_source, self.block_result = shared.batch_fp32[:2]
            if self.direct_result:
                # WY 和基础梯度的读取者已结束使用该 tile。
                self.block_result = shared.batch_fp32[2]
        if shared is None:
            self.source = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.CHUNK_SIZE)),
                depth=1,
            )
            self.result = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.CHUNK_SIZE)),
                depth=1,
            )
        else:
            self.source, self.result = shared.fp32_rows[:2]

    @jit
    def run(self, gm_product, gm_lengths, gm_d_lower):
        for chunk in range(get_block_idx(), gm_lengths.shape[0], get_block_num()):
            self.process_chunk(gm_product, gm_d_lower, chunk, gm_lengths[chunk])

    @jit
    def process_chunk(self, gm_product, gm_d_lower, chunk, valid):
        if const_expr(self.batch_rows):
            half_rows = _flash_gdn_grad.CHUNK_SIZE // 2
            row_tile = chunk * 2 + get_subblock_id()
            source = from_tensor(
                self.block_source,
                layout=make_layout((half_rows, _flash_gdn_grad.CHUNK_SIZE)),
            )
            result = from_tensor(
                self.block_result,
                layout=make_layout((half_rows, _flash_gdn_grad.CHUNK_SIZE)),
            )
            if const_expr(self.direct_result):
                source = from_tensor(
                    self.inverse_channel,
                    layout=make_layout((half_rows, _flash_gdn_grad.CHUNK_SIZE)),
                )
            else:
                mem_copy(
                    source,
                    tile_slice(
                        gm_product,
                        (half_rows, _flash_gdn_grad.CHUNK_SIZE),
                        (row_tile, 0),
                    ),
                )
            with vf(mode="simd"):
                full = create_mask(pattern="all")
                zero = vdups(0.0, dtypes.float32, mask=full)
                for local_row in range(half_rows):
                    token = get_subblock_id() * half_rows + local_row
                    value = zero
                    row_valid = vlts(
                        vdups(token, dtypes.int32, mask=full), valid, mask=full
                    )
                    row_valid_value = value
                    causal, _ = update_mask(token, elem_bits=32)
                    value = vselect(
                        vneg(
                            vload(source, local_row * _flash_gdn_grad.CHUNK_SIZE),
                            mask=full,
                        ),
                        zero,
                        cond_mask=causal,
                    )
                    value = vselect(value, row_valid_value, cond_mask=row_valid)
                    vstore(result, local_row * _flash_gdn_grad.CHUNK_SIZE, value, full)
            if const_expr(not self.direct_result):
                mem_copy(
                    tile_slice(
                        gm_d_lower,
                        (half_rows, _flash_gdn_grad.CHUNK_SIZE),
                        (row_tile, 0),
                    ),
                    from_tensor(
                        self.block_result,
                        layout=make_layout((half_rows, _flash_gdn_grad.CHUNK_SIZE)),
                    ),
                )
        else:
            self.process_rows(gm_product, gm_d_lower, chunk, valid)

    @jit
    def process_rows(self, gm_product, gm_d_lower, chunk, valid):
        for row in range(
            get_subblock_id(), _flash_gdn_grad.CHUNK_SIZE, get_subblock_dim()
        ):
            index = chunk * _flash_gdn_grad.CHUNK_SIZE + row
            mem_copy(
                tile_slice(self.source, (1, _flash_gdn_grad.CHUNK_SIZE), (0, 0)),
                tile_slice(gm_product, (1, _flash_gdn_grad.CHUNK_SIZE), (index, 0)),
            )
            self._mask(self.source, self.result, row, valid)
            mem_copy(
                tile_slice(gm_d_lower, (1, _flash_gdn_grad.CHUNK_SIZE), (index, 0)),
                tile_slice(self.result, (1, _flash_gdn_grad.CHUNK_SIZE), (0, 0)),
            )

    @jit
    def _mask(self, source, result, row, valid):
        # 逆矩阵的单位对角线不参与求导，d_lower 仅保留 j < i < valid。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            value = zero
            row_valid = vlts(vdups(row, dtypes.int32, mask=full), valid, mask=full)
            row_valid_value = value
            causal, _ = update_mask(row, elem_bits=32)
            value = vselect(vneg(vload(source, 0), mask=full), zero, cond_mask=causal)
            value = vselect(value, row_valid_value, cond_mask=row_valid)
            vstore(result, 0, value, full)


class StageOneCausalOperandVector:
    """为因果矩阵乘构造按行缩放的 BF16 操作数。"""

    def __init__(self, fp32: bool, shared: StageOneVector | None = None):
        input_dtype = dtypes.float32 if fp32 else dtypes.bfloat16
        self.cached_inputs = (
            shared is not None and not fp32 and shared.cache_causal_inputs
        )
        self.resident_inverse = shared is not None and shared.direct_results
        self.operand_batch_rows = (
            32 if self.resident_inverse else _flash_gdn_grad.CAUSAL_BATCH_ROWS
        )
        self.inverse_mask = shared.batch_fp32[2] if self.resident_inverse else None
        self.causal_l1 = shared.causal_l1 if self.resident_inverse else None

        if self.cached_inputs:
            self.cached_query, self.cached_key = shared.batch_bf16
            self.cached_gamma = shared.wy_diagonal_residual[0]
            self.cached_forward = shared.wy_diagonal_residual[1]
        self.batch_operands = (not fp32) and (shared is not None)
        if self.batch_operands:
            self.batch_float = shared.value_gradient
            self.batch_low = shared.value_output
        # 当前块操作数发布后不再修改共享 beta_tile；两个 AIV 各刷新全部 64 项，结果 epilogue 不依赖另一 AIV 的私有 UB。
        self.beta_cache = (
            Buffer(
                MemLoc.UB, dtypes.float32, make_layout((_flash_gdn_grad.CHUNK_SIZE,))
            )
            if shared is None
            else shared.beta_tile
        )
        if shared is None:
            self.query = RingBuffer(
                MemLoc.UB,
                input_dtype,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.key = RingBuffer(
                MemLoc.UB,
                input_dtype,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.gamma = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.reference = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.beta = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((_flash_gdn_grad.CHUNK_SIZE,)),
                depth=1,
            )
            self.d_Aqk = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.CHUNK_SIZE)),
                depth=1,
            )
            self.d_lower = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.CHUNK_SIZE)),
                depth=1,
            )
            self.query_exp = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.key_exp = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.key_inverse_exp = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_output_matrix = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, _flash_gdn_grad.CHUNK_SIZE)),
                depth=1,
            )
            self.d_inverse_unweighted = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, _flash_gdn_grad.CHUNK_SIZE)),
                depth=1,
            )
        else:
            if fp32:
                self.query, self.key = shared.fp32_rows[4:6]
            else:
                self.query, self.key = shared.bf16_rows[:2]
            self.gamma, self.reference, self.d_Aqk, self.d_lower = shared.fp32_rows[:4]
            self.beta = shared.beta_values
            (
                self.query_exp,
                self.key_exp,
                self.key_inverse_exp,
                self.d_output_matrix,
            ) = shared.bf16_rows[2:6]
            self.d_inverse_unweighted = shared.bf16_rows[7]

    @jit
    def run(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_beta,
        gm_d_Aqk,
        gm_d_lower,
        gm_lengths,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_d_output_matrix,
        gm_d_inverse_unweighted,
        scale: dtypes.float32,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
    ):
        for chunk in range(get_block_idx(), gm_lengths.shape[0], get_block_num()):
            self.process_chunk(
                gm_query,
                gm_key,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                gm_d_lower,
                gm_query_exp,
                gm_key_exp,
                gm_key_inverse_exp,
                gm_d_output_matrix,
                gm_d_inverse_unweighted,
                scale,
                chunk,
                gm_lengths[chunk],
                block_start,
                block_end,
            )

    @jit
    def process_chunk(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_beta,
        gm_d_Aqk,
        gm_d_lower,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_d_output_matrix,
        gm_d_inverse_unweighted,
        scale: dtypes.float32,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        residual_features: Constexpr[bool] = False,
    ):
        mem_copy(
            self.beta.next_write(),
            tile_slice(gm_beta, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
        )
        beta = self.beta.next_read()
        mem_copy(self.beta_cache, beta)
        _flash_gdn_grad._load_gate_cache(
            self.reference,
            gm_gamma,
            chunk * _flash_gdn_grad.CHUNK_SIZE + block_start,
            1,
            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
            0,
        )
        reference = self.reference
        if const_expr(self.batch_operands):
            self._process_chunk_batch(
                gm_query,
                gm_key,
                gm_gamma,
                gm_d_Aqk,
                gm_d_lower,
                gm_query_exp,
                gm_key_exp,
                gm_key_inverse_exp,
                gm_d_output_matrix,
                gm_d_inverse_unweighted,
                beta,
                reference,
                scale,
                chunk,
                valid,
                block_start,
                block_end,
                residual_features,
            )
        else:
            self._process_chunk_rows(
                gm_query,
                gm_key,
                gm_gamma,
                gm_d_Aqk,
                gm_d_lower,
                gm_query_exp,
                gm_key_exp,
                gm_key_inverse_exp,
                gm_d_output_matrix,
                gm_d_inverse_unweighted,
                beta,
                reference,
                scale,
                chunk,
                valid,
                block_start,
                block_end,
                residual_features,
            )

    @jit
    def process_chunk_pair(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_beta,
        gm_d_Aqk,
        gm_d_lower,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_query_exp_low,
        gm_key_exp_low,
        gm_key_inverse_exp_low,
        gm_d_output_matrix,
        gm_d_inverse_unweighted,
        scale: dtypes.float32,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        midpoint: dtypes.int64 = 0,
    ):
        reference_row = block_start
        if midpoint != 0:
            reference_row = block_start + (block_end - block_start) // 2
        if const_expr(self.batch_operands):
            mem_copy(
                self.beta.next_write(),
                tile_slice(gm_beta, (_flash_gdn_grad.CHUNK_SIZE,), (chunk,)),
            )
            beta = self.beta.next_read()
            mem_copy(self.beta_cache, beta)
            _flash_gdn_grad._load_gate_cache(
                self.reference,
                gm_gamma,
                chunk * _flash_gdn_grad.CHUNK_SIZE + reference_row,
                1,
                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                0,
            )
            reference = self.reference
            self._process_chunk_batch_pair(
                gm_query,
                gm_key,
                gm_gamma,
                gm_d_Aqk,
                gm_d_lower,
                gm_query_exp,
                gm_key_exp,
                gm_key_inverse_exp,
                gm_query_exp_low,
                gm_key_exp_low,
                gm_key_inverse_exp_low,
                gm_d_output_matrix,
                gm_d_inverse_unweighted,
                beta,
                reference,
                scale,
                chunk,
                valid,
                block_start,
                block_end,
            )
        else:
            self.process_chunk(
                gm_query,
                gm_key,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                gm_d_lower,
                gm_query_exp,
                gm_key_exp,
                gm_key_inverse_exp,
                gm_d_output_matrix,
                gm_d_inverse_unweighted,
                scale,
                chunk,
                valid,
                block_start,
                block_end,
            )
            self.process_chunk(
                gm_query,
                gm_key,
                gm_gamma,
                gm_beta,
                gm_d_Aqk,
                gm_d_lower,
                gm_query_exp_low,
                gm_key_exp_low,
                gm_key_inverse_exp_low,
                gm_d_output_matrix,
                gm_d_inverse_unweighted,
                scale,
                chunk,
                valid,
                block_start,
                block_end,
                True,
            )

    @jit
    def _process_chunk_rows(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_Aqk,
        gm_d_lower,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_d_output_matrix,
        gm_d_inverse_unweighted,
        beta,
        reference,
        scale: dtypes.float32,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        residual_features: Constexpr[bool],
    ):
        for token in range(
            get_subblock_id(), _flash_gdn_grad.CHUNK_SIZE, get_subblock_dim()
        ):
            row = chunk * _flash_gdn_grad.CHUNK_SIZE + token
            mem_copy(
                self.query,
                tile_slice(gm_query, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (row, 0)),
            )
            mem_copy(
                self.key,
                tile_slice(gm_key, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (row, 0)),
            )
            _flash_gdn_grad._load_gate_cache(
                self.gamma, gm_gamma, row, 1, _flash_gdn_grad.SUPPORTED_HEAD_DIM, 0
            )
            self._gate_rows(
                self.query,
                self.key,
                self.gamma,
                reference,
                beta,
                token,
                valid,
                block_start,
                block_end,
                self.query_exp,
                self.key_exp,
                self.key_inverse_exp,
                residual_features,
            )
            mem_copy(
                tile_slice(
                    gm_query_exp, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (row, 0)
                ),
                self.query_exp,
            )
            mem_copy(
                tile_slice(
                    gm_key_exp, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (row, 0)
                ),
                self.key_exp,
            )
            mem_copy(
                tile_slice(
                    gm_key_inverse_exp,
                    (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                    (row, 0),
                ),
                self.key_inverse_exp,
            )
            mem_copy(
                tile_slice(self.d_Aqk, (1, _flash_gdn_grad.CHUNK_SIZE), (0, 0)),
                tile_slice(gm_d_Aqk, (1, _flash_gdn_grad.CHUNK_SIZE), (row, 0)),
            )
            mem_copy(
                tile_slice(self.d_lower, (1, _flash_gdn_grad.CHUNK_SIZE), (0, 0)),
                tile_slice(gm_d_lower, (1, _flash_gdn_grad.CHUNK_SIZE), (row, 0)),
            )
            self._mask_matrices(
                self.d_Aqk,
                self.d_lower,
                token,
                valid,
                block_start,
                block_end,
                self.d_output_matrix,
                self.d_inverse_unweighted,
                scale,
            )
            mem_copy(
                tile_slice(
                    gm_d_output_matrix, (1, _flash_gdn_grad.CHUNK_SIZE), (row, 0)
                ),
                tile_slice(
                    self.d_output_matrix, (1, _flash_gdn_grad.CHUNK_SIZE), (0, 0)
                ),
            )
            mem_copy(
                tile_slice(
                    gm_d_inverse_unweighted, (1, _flash_gdn_grad.CHUNK_SIZE), (row, 0)
                ),
                tile_slice(
                    self.d_inverse_unweighted, (1, _flash_gdn_grad.CHUNK_SIZE), (0, 0)
                ),
            )

    @jit
    def _process_chunk_batch_pair(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_Aqk,
        gm_d_lower,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_query_exp_low,
        gm_key_exp_low,
        gm_key_inverse_exp_low,
        gm_d_output_matrix,
        gm_d_inverse_unweighted,
        beta,
        reference,
        scale: dtypes.float32,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
    ):
        if const_expr(self.resident_inverse):
            # 完整 chunk 使用缓存 q/k/G；紧凑 32 行 NZ 输出平面恰好占用已有 32 KiB float 和 low 槽位。
            token_start = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
            feature_shape = (
                _flash_gdn_grad.CHUNK_SIZE // 2,
                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
            )
            matrix_shape = (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.CHUNK_SIZE)
            fp_write = self.batch_float.next_write()
            mem_copy(
                from_tensor(fp_write, layout=make_layout(matrix_shape)),
                tile_slice(gm_d_Aqk, matrix_shape, (chunk * 2 + get_subblock_id(), 0)),
            )
            low_write = self.batch_low.next_write()
            fp_read = self.batch_float.next_read()
            low_read = self.batch_low.next_read()
            d_aqk = from_tensor(fp_read, layout=make_layout(matrix_shape))
            d_lower = from_tensor(self.inverse_mask, layout=make_layout(matrix_shape))
            query_exp = from_tensor(
                low_read, offset=0, data_format="nz", layout=make_layout(feature_shape)
            )
            key_exp = from_tensor(
                low_read,
                offset=8192,
                data_format="nz",
                layout=make_layout(feature_shape),
            )
            key_inverse = from_tensor(
                low_read,
                offset=16384,
                data_format="nz",
                layout=make_layout(feature_shape),
            )
            d_output = from_tensor(
                low_read,
                offset=24576,
                data_format="nz",
                layout=make_layout(matrix_shape),
            )
            d_unweighted = from_tensor(
                low_read,
                offset=28672,
                data_format="nz",
                layout=make_layout(matrix_shape),
            )
            query_low = from_tensor(
                fp_read,
                dtype=dtypes.bfloat16,
                offset=8192,
                data_format="nz",
                layout=make_layout(feature_shape),
            )
            key_low = from_tensor(
                fp_read,
                dtype=dtypes.bfloat16,
                offset=16384,
                data_format="nz",
                layout=make_layout(feature_shape),
            )
            inverse_low = from_tensor(
                fp_read,
                dtype=dtypes.bfloat16,
                offset=24576,
                data_format="nz",
                layout=make_layout(feature_shape),
            )
            self._gate_rows_pair_batch(
                self.cached_query,
                self.cached_key,
                self.cached_gamma,
                reference,
                beta,
                token_start,
                valid,
                block_start,
                block_end,
                query_exp,
                key_exp,
                key_inverse,
                query_low,
                key_low,
                inverse_low,
                1,
            )
            self._mask_matrices_batch(
                d_aqk,
                d_lower,
                token_start,
                valid,
                block_start,
                block_end,
                d_output,
                d_unweighted,
                scale,
                1,
            )
            mem_copy(
                tile_slice(self.causal_l1[0], feature_shape, (get_subblock_id(), 0)),
                query_exp,
            )
            mem_copy(
                tile_slice(self.causal_l1[1], feature_shape, (get_subblock_id(), 0)),
                key_exp,
            )
            mem_copy(
                tile_slice(self.causal_l1[2], feature_shape, (get_subblock_id(), 0)),
                key_inverse,
            )
            mem_copy(
                tile_slice(self.causal_l1[3], feature_shape, (get_subblock_id(), 0)),
                query_low,
            )
            mem_copy(
                tile_slice(self.causal_l1[4], feature_shape, (get_subblock_id(), 0)),
                key_low,
            )
            mem_copy(
                tile_slice(self.causal_l1[5], feature_shape, (get_subblock_id(), 0)),
                inverse_low,
            )
            mem_copy(
                tile_slice(self.causal_l1[6], matrix_shape, (get_subblock_id(), 0)),
                d_output,
            )
            mem_copy(
                tile_slice(self.causal_l1[7], matrix_shape, (get_subblock_id(), 0)),
                d_unweighted,
            )
        else:
            # 共享通道前 8 KiB 留给输入，三个 BF16 残差平面复用尾部空间。
            for group in range(
                _flash_gdn_grad.CHUNK_SIZE // (2 * self.operand_batch_rows)
            ):
                token_start = (
                    get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
                    + group * self.operand_batch_rows
                )
                row_tile = (
                    chunk * (_flash_gdn_grad.CHUNK_SIZE // self.operand_batch_rows)
                    + token_start // self.operand_batch_rows
                )
                feature_shape = (
                    self.operand_batch_rows,
                    _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                )
                matrix_shape = (self.operand_batch_rows, _flash_gdn_grad.CHUNK_SIZE)
                low_write = self.batch_low.next_write()
                if const_expr(not self.cached_inputs):
                    mem_copy(
                        tile_slice(low_write, feature_shape, (0, 0)),
                        tile_slice(gm_query, feature_shape, (row_tile, 0)),
                    )
                if const_expr(not self.cached_inputs):
                    mem_copy(
                        tile_slice(low_write, feature_shape, (1, 0)),
                        tile_slice(gm_key, feature_shape, (row_tile, 0)),
                    )
                fp_write = self.batch_float.next_write()
                if const_expr(not self.cached_inputs):
                    _flash_gdn_grad._load_gate_cache(
                        tile_slice(fp_write, feature_shape, (0, 0)),
                        gm_gamma,
                        row_tile * feature_shape[0],
                        feature_shape[0],
                        feature_shape[1],
                        0,
                    )
                mem_copy(
                    from_tensor(
                        fp_write,
                        offset=self.operand_batch_rows
                        * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                        layout=make_layout(matrix_shape),
                    ),
                    tile_slice(gm_d_Aqk, matrix_shape, (row_tile, 0)),
                )
                if const_expr(not self.resident_inverse):
                    mem_copy(
                        from_tensor(
                            fp_write,
                            offset=(
                                self.operand_batch_rows
                                * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                                + self.operand_batch_rows * _flash_gdn_grad.CHUNK_SIZE
                            )
                            * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                            layout=make_layout(matrix_shape),
                        ),
                        tile_slice(gm_d_lower, matrix_shape, (row_tile, 0)),
                    )

                low_read = self.batch_low.next_read()
                fp_read = self.batch_float.next_read()
                if const_expr(self.cached_inputs):
                    query = tile_slice(self.cached_query, feature_shape, (group, 0))
                    key = tile_slice(self.cached_key, feature_shape, (group, 0))
                    gamma = tile_slice(self.cached_gamma, feature_shape, (group, 0))
                else:
                    query = tile_slice(low_read, feature_shape, (0, 0))
                    key = tile_slice(low_read, feature_shape, (1, 0))
                    gamma = tile_slice(fp_read, feature_shape, (0, 0))
                d_aqk = from_tensor(
                    fp_read,
                    offset=self.operand_batch_rows
                    * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                    * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                )
                d_lower = from_tensor(
                    fp_read,
                    offset=(
                        self.operand_batch_rows * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + self.operand_batch_rows * _flash_gdn_grad.CHUNK_SIZE
                    )
                    * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                )
                if const_expr(self.resident_inverse):
                    d_lower = tile_slice(
                        from_tensor(
                            self.inverse_mask,
                            layout=make_layout(
                                (
                                    _flash_gdn_grad.CHUNK_SIZE // 2,
                                    _flash_gdn_grad.CHUNK_SIZE,
                                )
                            ),
                        ),
                        matrix_shape,
                        (group, 0),
                    )
                query_exp = tile_slice(low_read, feature_shape, (2, 0))
                key_exp = tile_slice(low_read, feature_shape, (3, 0))
                key_inverse = tile_slice(low_read, feature_shape, (4, 0))
                # 矩阵输出为紧凑 batch×64 视图，不是 stride=128 的切片。
                d_output = from_tensor(
                    low_read,
                    offset=5
                    * self.operand_batch_rows
                    * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                    * _flash_gdn_grad.BF16_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                )
                d_unweighted = from_tensor(
                    low_read,
                    offset=(
                        5 * self.operand_batch_rows * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + 2 * self.operand_batch_rows * _flash_gdn_grad.CHUNK_SIZE
                    )
                    * _flash_gdn_grad.BF16_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                )
                residual = from_tensor(
                    fp_read,
                    dtype=dtypes.bfloat16,
                    offset=(
                        self.operand_batch_rows * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + 2 * self.operand_batch_rows * _flash_gdn_grad.CHUNK_SIZE
                    )
                    * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout(
                        (
                            3 * self.operand_batch_rows,
                            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        )
                    ),
                )
                query_low = tile_slice(residual, feature_shape, (0, 0))
                key_low = tile_slice(residual, feature_shape, (1, 0))
                inverse_low = tile_slice(residual, feature_shape, (2, 0))
                if const_expr(self.resident_inverse):
                    query_exp = from_tensor(
                        query_exp, data_format="nz", layout=make_layout(feature_shape)
                    )
                    key_exp = from_tensor(
                        key_exp, data_format="nz", layout=make_layout(feature_shape)
                    )
                    key_inverse = from_tensor(
                        key_inverse, data_format="nz", layout=make_layout(feature_shape)
                    )
                    query_low = from_tensor(
                        query_low, data_format="nz", layout=make_layout(feature_shape)
                    )
                    key_low = from_tensor(
                        key_low, data_format="nz", layout=make_layout(feature_shape)
                    )
                    inverse_low = from_tensor(
                        inverse_low, data_format="nz", layout=make_layout(feature_shape)
                    )
                    d_output = from_tensor(
                        d_output, data_format="nz", layout=make_layout(matrix_shape)
                    )
                    d_unweighted = from_tensor(
                        d_unweighted, data_format="nz", layout=make_layout(matrix_shape)
                    )
                if (
                    token_start >= block_start
                    and token_start + self.operand_batch_rows <= block_end
                    and token_start + self.operand_batch_rows <= valid
                ):
                    self._gate_rows_pair_batch(
                        query,
                        key,
                        gamma,
                        reference,
                        beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        query_exp,
                        key_exp,
                        key_inverse,
                        query_low,
                        key_low,
                        inverse_low,
                        1,
                    )
                    self._mask_matrices_batch(
                        d_aqk,
                        d_lower,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        d_output,
                        d_unweighted,
                        scale,
                        1,
                    )
                elif (
                    token_start + self.operand_batch_rows <= block_start
                    and token_start + self.operand_batch_rows <= valid
                ):
                    self._gate_rows_pair_batch(
                        query,
                        key,
                        gamma,
                        reference,
                        beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        query_exp,
                        key_exp,
                        key_inverse,
                        query_low,
                        key_low,
                        inverse_low,
                        2,
                    )
                    self._mask_matrices_batch(
                        d_aqk,
                        d_lower,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        d_output,
                        d_unweighted,
                        scale,
                        2,
                    )
                elif token_start >= block_end or token_start >= valid:
                    self._gate_rows_pair_batch(
                        query,
                        key,
                        gamma,
                        reference,
                        beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        query_exp,
                        key_exp,
                        key_inverse,
                        query_low,
                        key_low,
                        inverse_low,
                        3,
                    )
                    self._mask_matrices_batch(
                        d_aqk,
                        d_lower,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        d_output,
                        d_unweighted,
                        scale,
                        3,
                    )
                else:
                    self._gate_rows_pair_batch(
                        query,
                        key,
                        gamma,
                        reference,
                        beta,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        query_exp,
                        key_exp,
                        key_inverse,
                        query_low,
                        key_low,
                        inverse_low,
                        0,
                    )
                    self._mask_matrices_batch(
                        d_aqk,
                        d_lower,
                        token_start,
                        valid,
                        block_start,
                        block_end,
                        d_output,
                        d_unweighted,
                        scale,
                        0,
                    )
                if const_expr(self.resident_inverse):
                    mem_copy(
                        tile_slice(
                            self.causal_l1[0],
                            feature_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        query_exp,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[1],
                            feature_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        key_exp,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[2],
                            feature_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        key_inverse,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[3],
                            feature_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        query_low,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[4],
                            feature_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        key_low,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[5],
                            feature_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        inverse_low,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[6],
                            matrix_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        d_output,
                    )
                    mem_copy(
                        tile_slice(
                            self.causal_l1[7],
                            matrix_shape,
                            (token_start // self.operand_batch_rows, 0),
                        ),
                        d_unweighted,
                    )
                else:
                    mem_copy(
                        tile_slice(gm_query_exp, feature_shape, (row_tile, 0)),
                        tile_slice(low_read, feature_shape, (2, 0)),
                    )
                    mem_copy(
                        tile_slice(gm_key_exp, feature_shape, (row_tile, 0)),
                        tile_slice(low_read, feature_shape, (3, 0)),
                    )
                    mem_copy(
                        tile_slice(gm_key_inverse_exp, feature_shape, (row_tile, 0)),
                        tile_slice(low_read, feature_shape, (4, 0)),
                    )
                    mem_copy(
                        tile_slice(gm_query_exp_low, feature_shape, (row_tile, 0)),
                        query_low,
                    )
                    mem_copy(
                        tile_slice(gm_key_exp_low, feature_shape, (row_tile, 0)),
                        key_low,
                    )
                    mem_copy(
                        tile_slice(
                            gm_key_inverse_exp_low, feature_shape, (row_tile, 0)
                        ),
                        inverse_low,
                    )
                    mem_copy(
                        tile_slice(gm_d_output_matrix, matrix_shape, (row_tile, 0)),
                        from_tensor(
                            low_read,
                            offset=5
                            * self.operand_batch_rows
                            * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                            * _flash_gdn_grad.BF16_ELEMENT_BYTES,
                            layout=make_layout(matrix_shape),
                        ),
                    )
                    mem_copy(
                        tile_slice(
                            gm_d_inverse_unweighted, matrix_shape, (row_tile, 0)
                        ),
                        from_tensor(
                            low_read,
                            offset=(
                                5
                                * self.operand_batch_rows
                                * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                                + 2
                                * self.operand_batch_rows
                                * _flash_gdn_grad.CHUNK_SIZE
                            )
                            * _flash_gdn_grad.BF16_ELEMENT_BYTES,
                            layout=make_layout(matrix_shape),
                        ),
                    )

    @jit
    def _process_chunk_batch(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_Aqk,
        gm_d_lower,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_d_output_matrix,
        gm_d_inverse_unweighted,
        beta,
        reference,
        scale: dtypes.float32,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        residual_features: Constexpr[bool],
    ):
        # 参考值和 beta 向量由 process_chunk 一次加载，后续批次复用。
        for group in range(_flash_gdn_grad.CHUNK_SIZE // (2 * self.operand_batch_rows)):
            token_start = (
                get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
                + group * self.operand_batch_rows
            )
            row_tile = (
                chunk * (_flash_gdn_grad.CHUNK_SIZE // self.operand_batch_rows)
                + token_start // self.operand_batch_rows
            )
            feature_shape = (
                self.operand_batch_rows,
                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
            )
            matrix_shape = (self.operand_batch_rows, _flash_gdn_grad.CHUNK_SIZE)
            low_write = self.batch_low.next_write()
            mem_copy(
                tile_slice(low_write, feature_shape, (0, 0)),
                tile_slice(gm_query, feature_shape, (row_tile, 0)),
            )
            mem_copy(
                tile_slice(low_write, feature_shape, (1, 0)),
                tile_slice(gm_key, feature_shape, (row_tile, 0)),
            )
            fp_write = self.batch_float.next_write()
            _flash_gdn_grad._load_gate_cache(
                tile_slice(fp_write, feature_shape, (0, 0)),
                gm_gamma,
                row_tile * feature_shape[0],
                feature_shape[0],
                feature_shape[1],
                0,
            )
            mem_copy(
                from_tensor(
                    fp_write,
                    offset=self.operand_batch_rows
                    * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                    * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                ),
                tile_slice(gm_d_Aqk, matrix_shape, (row_tile, 0)),
            )
            mem_copy(
                from_tensor(
                    fp_write,
                    offset=(
                        self.operand_batch_rows * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + self.operand_batch_rows * _flash_gdn_grad.CHUNK_SIZE
                    )
                    * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                ),
                tile_slice(gm_d_lower, matrix_shape, (row_tile, 0)),
            )

            low_read = self.batch_low.next_read()
            fp_read = self.batch_float.next_read()
            query = tile_slice(low_read, feature_shape, (0, 0))
            key = tile_slice(low_read, feature_shape, (1, 0))
            gamma = tile_slice(fp_read, feature_shape, (0, 0))
            d_aqk = from_tensor(
                fp_read,
                offset=self.operand_batch_rows
                * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                layout=make_layout(matrix_shape),
            )
            d_lower = from_tensor(
                fp_read,
                offset=(
                    self.operand_batch_rows * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                    + self.operand_batch_rows * _flash_gdn_grad.CHUNK_SIZE
                )
                * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                layout=make_layout(matrix_shape),
            )
            query_exp = tile_slice(low_read, feature_shape, (2, 0))
            key_exp = tile_slice(low_read, feature_shape, (3, 0))
            key_inverse = tile_slice(low_read, feature_shape, (4, 0))
            # 矩阵输出为紧凑 batch×64 视图，不是 stride=128 的切片。
            d_output = from_tensor(
                low_read,
                offset=5
                * self.operand_batch_rows
                * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                * _flash_gdn_grad.BF16_ELEMENT_BYTES,
                layout=make_layout(matrix_shape),
            )
            d_unweighted = from_tensor(
                low_read,
                offset=(
                    5 * self.operand_batch_rows * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                    + 2 * self.operand_batch_rows * _flash_gdn_grad.CHUNK_SIZE
                )
                * _flash_gdn_grad.BF16_ELEMENT_BYTES,
                layout=make_layout(matrix_shape),
            )
            for row in range(self.operand_batch_rows):
                token = token_start + row
                self._gate_rows(
                    tile_slice(
                        query, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (row, 0)
                    ),
                    tile_slice(key, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (row, 0)),
                    tile_slice(
                        gamma, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (row, 0)
                    ),
                    reference,
                    beta,
                    token,
                    valid,
                    block_start,
                    block_end,
                    tile_slice(
                        query_exp, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (row, 0)
                    ),
                    tile_slice(
                        key_exp, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (row, 0)
                    ),
                    tile_slice(
                        key_inverse, (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM), (row, 0)
                    ),
                    residual_features,
                )
                self._mask_matrices(
                    tile_slice(d_aqk, (1, _flash_gdn_grad.CHUNK_SIZE), (row, 0)),
                    tile_slice(d_lower, (1, _flash_gdn_grad.CHUNK_SIZE), (row, 0)),
                    token,
                    valid,
                    block_start,
                    block_end,
                    tile_slice(d_output, (1, _flash_gdn_grad.CHUNK_SIZE), (row, 0)),
                    tile_slice(d_unweighted, (1, _flash_gdn_grad.CHUNK_SIZE), (row, 0)),
                    scale,
                )
            mem_copy(
                tile_slice(gm_query_exp, feature_shape, (row_tile, 0)),
                tile_slice(low_read, feature_shape, (2, 0)),
            )
            mem_copy(
                tile_slice(gm_key_exp, feature_shape, (row_tile, 0)),
                tile_slice(low_read, feature_shape, (3, 0)),
            )
            mem_copy(
                tile_slice(gm_key_inverse_exp, feature_shape, (row_tile, 0)),
                tile_slice(low_read, feature_shape, (4, 0)),
            )
            mem_copy(
                tile_slice(gm_d_output_matrix, matrix_shape, (row_tile, 0)),
                from_tensor(
                    low_read,
                    offset=5
                    * self.operand_batch_rows
                    * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                    * _flash_gdn_grad.BF16_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                ),
            )
            mem_copy(
                tile_slice(gm_d_inverse_unweighted, matrix_shape, (row_tile, 0)),
                from_tensor(
                    low_read,
                    offset=(
                        5 * self.operand_batch_rows * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + 2 * self.operand_batch_rows * _flash_gdn_grad.CHUNK_SIZE
                    )
                    * _flash_gdn_grad.BF16_ELEMENT_BYTES,
                    layout=make_layout(matrix_shape),
                ),
            )

    @jit
    def _gate_rows_pair_batch(
        self,
        query,
        key,
        gamma,
        reference,
        beta,
        token_start,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        query_exp,
        key_exp,
        key_inverse_exp,
        query_exp_low,
        key_exp_low,
        key_inverse_exp_low,
        row_kind: Constexpr[int] = 0,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in range(self.operand_batch_rows):
                token = token_start + row
                for half in range(2):
                    offset = (
                        row * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + half * _flash_gdn_grad.D_HALF
                    )
                    q_out = zero
                    k_out = zero
                    ki_out = zero
                    if const_expr(row_kind == 1 or row_kind == 2):
                        if const_expr(query.dtype == dtypes.float32):
                            q = vload(query, offset)
                            k = vload(key, offset)
                        else:
                            q = vcast(
                                vload_unpack(
                                    query, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                            k = vcast(
                                vload_unpack(
                                    key, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                        g = vload(gamma, offset)
                        reference_g = vload(reference, half * _flash_gdn_grad.D_HALF)
                        inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                        if const_expr(self.cached_inputs):
                            vstore(
                                self.cached_gamma,
                                (token % (_flash_gdn_grad.CHUNK_SIZE // 2))
                                * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                                + half * _flash_gdn_grad.D_HALF,
                                inverse,
                                full,
                            )
                        ki_out = vmul(k, inverse, mask=full)
                        if const_expr(row_kind == 1):
                            forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                            if const_expr(self.cached_inputs):
                                vstore(
                                    self.cached_forward,
                                    (token % (_flash_gdn_grad.CHUNK_SIZE // 2))
                                    * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                                    + half * _flash_gdn_grad.D_HALF,
                                    forward,
                                    full,
                                )
                            q_out = vmul(q, forward, mask=full)
                            k_out = vmul(k, forward, mask=full)
                            k_out = vmul(k_out, vload_broadcast(beta, token), mask=full)
                    elif const_expr(row_kind == 0):
                        column_valid = vlts(
                            vdups(block_start, dtypes.int32, mask=full),
                            valid,
                            mask=full,
                        )
                        column_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            valid,
                            mask=column_valid,
                        )
                        column_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            block_end,
                            mask=column_valid,
                        )
                        column_valid_q_out = q_out
                        column_valid_k_out = k_out
                        column_valid_ki_out = ki_out
                        if const_expr(query.dtype == dtypes.float32):
                            q = vload(query, offset)
                            k = vload(key, offset)
                        else:
                            q = vcast(
                                vload_unpack(
                                    query, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                            k = vcast(
                                vload_unpack(
                                    key, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                        g = vload(gamma, offset)
                        reference_g = vload(reference, half * _flash_gdn_grad.D_HALF)
                        inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                        if const_expr(self.cached_inputs):
                            vstore(
                                self.cached_gamma,
                                (token % (_flash_gdn_grad.CHUNK_SIZE // 2))
                                * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                                + half * _flash_gdn_grad.D_HALF,
                                inverse,
                                column_valid,
                            )
                        ki_out = vmul(k, inverse, mask=full)
                        row_valid = vges(
                            vdups(token, dtypes.int32, mask=full),
                            block_start,
                            mask=column_valid,
                        )
                        row_valid_q_out = q_out
                        row_valid_k_out = k_out
                        forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                        if const_expr(self.cached_inputs):
                            vstore(
                                self.cached_forward,
                                (token % (_flash_gdn_grad.CHUNK_SIZE // 2))
                                * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                                + half * _flash_gdn_grad.D_HALF,
                                forward,
                                row_valid,
                            )
                        q_out = vmul(q, forward, mask=full)
                        k_out = vmul(k, forward, mask=full)
                        k_out = vmul(k_out, vload_broadcast(beta, token), mask=full)
                        q_out = vselect(q_out, row_valid_q_out, cond_mask=row_valid)
                        k_out = vselect(k_out, row_valid_k_out, cond_mask=row_valid)
                        q_out = vselect(
                            q_out, column_valid_q_out, cond_mask=column_valid
                        )
                        k_out = vselect(
                            k_out, column_valid_k_out, cond_mask=column_valid
                        )
                        ki_out = vselect(
                            ki_out, column_valid_ki_out, cond_mask=column_valid
                        )
                    q_high = vcast(
                        q_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    q_low = vcast(
                        vsub(
                            q_out, vcast(q_high, dtypes.float32, mask=full), mask=full
                        ),
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    )
                    if const_expr(self.resident_inverse):
                        packed_mask, _ = update_mask(
                            _flash_gdn_grad.D_HALF, elem_bits=16
                        )
                        packed_value = vreinterpret(
                            vpack(
                                vreinterpret_lanes(q_high, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            query_exp,
                            row * 16 + half * 4 * query_exp.physical_layout.stride[0],
                            packed_value,
                            packed_mask,
                            block_stride=query_exp.physical_layout.stride[0] // 16,
                            repeat_stride=0,
                        )
                    else:
                        vstore_pack(
                            query_exp,
                            offset,
                            q_high,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    if const_expr(self.resident_inverse):
                        packed_mask, _ = update_mask(
                            _flash_gdn_grad.D_HALF, elem_bits=16
                        )
                        packed_value = vreinterpret(
                            vpack(
                                vreinterpret_lanes(q_low, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            query_exp_low,
                            row * 16
                            + half * 4 * query_exp_low.physical_layout.stride[0],
                            packed_value,
                            packed_mask,
                            block_stride=query_exp_low.physical_layout.stride[0] // 16,
                            repeat_stride=0,
                        )
                    else:
                        vstore_pack(
                            query_exp_low,
                            offset,
                            q_low,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    k_high = vcast(
                        k_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    k_low = vcast(
                        vsub(
                            k_out, vcast(k_high, dtypes.float32, mask=full), mask=full
                        ),
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    )
                    if const_expr(self.resident_inverse):
                        packed_mask, _ = update_mask(
                            _flash_gdn_grad.D_HALF, elem_bits=16
                        )
                        packed_value = vreinterpret(
                            vpack(
                                vreinterpret_lanes(k_high, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            key_exp,
                            row * 16 + half * 4 * key_exp.physical_layout.stride[0],
                            packed_value,
                            packed_mask,
                            block_stride=key_exp.physical_layout.stride[0] // 16,
                            repeat_stride=0,
                        )
                    else:
                        vstore_pack(
                            key_exp, offset, k_high, full, pack_mode=PackMode.B32_TO_B16
                        )
                    if const_expr(self.resident_inverse):
                        packed_mask, _ = update_mask(
                            _flash_gdn_grad.D_HALF, elem_bits=16
                        )
                        packed_value = vreinterpret(
                            vpack(
                                vreinterpret_lanes(k_low, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            key_exp_low,
                            row * 16 + half * 4 * key_exp_low.physical_layout.stride[0],
                            packed_value,
                            packed_mask,
                            block_stride=key_exp_low.physical_layout.stride[0] // 16,
                            repeat_stride=0,
                        )
                    else:
                        vstore_pack(
                            key_exp_low,
                            offset,
                            k_low,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    ki_high = vcast(
                        ki_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    ki_low = vcast(
                        vsub(
                            ki_out, vcast(ki_high, dtypes.float32, mask=full), mask=full
                        ),
                        dtypes.bfloat16,
                        mask=full,
                        rounding=RoundingMode.RN,
                    )
                    if const_expr(self.resident_inverse):
                        packed_mask, _ = update_mask(
                            _flash_gdn_grad.D_HALF, elem_bits=16
                        )
                        packed_value = vreinterpret(
                            vpack(
                                vreinterpret_lanes(ki_high, dtypes.uint32),
                                dtypes.uint16,
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            key_inverse_exp,
                            row * 16
                            + half * 4 * key_inverse_exp.physical_layout.stride[0],
                            packed_value,
                            packed_mask,
                            block_stride=key_inverse_exp.physical_layout.stride[0]
                            // 16,
                            repeat_stride=0,
                        )
                    else:
                        vstore_pack(
                            key_inverse_exp,
                            offset,
                            ki_high,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    if const_expr(self.resident_inverse):
                        packed_mask, _ = update_mask(
                            _flash_gdn_grad.D_HALF, elem_bits=16
                        )
                        packed_value = vreinterpret(
                            vpack(
                                vreinterpret_lanes(ki_low, dtypes.uint32), dtypes.uint16
                            ),
                            dtypes.bfloat16,
                        )
                        vstore_strided(
                            key_inverse_exp_low,
                            row * 16
                            + half * 4 * key_inverse_exp_low.physical_layout.stride[0],
                            packed_value,
                            packed_mask,
                            block_stride=key_inverse_exp_low.physical_layout.stride[0]
                            // 16,
                            repeat_stride=0,
                        )
                    else:
                        vstore_pack(
                            key_inverse_exp_low,
                            offset,
                            ki_low,
                            full,
                            pack_mode=PackMode.B32_TO_B16,
                        )

            if const_expr(self.cached_inputs):
                vmem_bar("vst_vld")

    @jit
    def _gate_rows(
        self,
        query,
        key,
        gamma,
        reference,
        beta,
        token,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        query_exp,
        key_exp,
        key_inverse_exp,
        residual_features: Constexpr[bool],
    ):
        # 行、列指数分别减去和加上同一参考值，乘积仍为 exp(g_i - g_j)。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for half in range(2):
                offset = half * _flash_gdn_grad.D_HALF
                q_out = zero
                k_out = zero
                ki_out = zero
                column_valid = vlts(
                    vdups(block_start, dtypes.int32, mask=full), valid, mask=full
                )
                column_valid = vlts(
                    vdups(token, dtypes.int32, mask=full), valid, mask=column_valid
                )
                column_valid = vlts(
                    vdups(token, dtypes.int32, mask=full), block_end, mask=column_valid
                )
                column_valid_q_out = q_out
                column_valid_k_out = k_out
                column_valid_ki_out = ki_out
                if const_expr(query.dtype == dtypes.float32):
                    q = vload(query, offset)
                    k = vload(key, offset)
                else:
                    q = vcast(
                        vload_unpack(query, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    k = vcast(
                        vload_unpack(key, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                g = vload(gamma, offset)
                reference_g = vload(reference, offset)
                inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                ki_out = vmul(k, inverse, mask=full)
                row_valid = vges(
                    vdups(token, dtypes.int32, mask=full),
                    block_start,
                    mask=column_valid,
                )
                row_valid_q_out = q_out
                row_valid_k_out = k_out
                forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                q_out = vmul(q, forward, mask=full)
                k_out = vmul(k, forward, mask=full)
                k_out = vmul(k_out, vload_broadcast(beta, token), mask=full)
                q_out = vselect(q_out, row_valid_q_out, cond_mask=row_valid)
                k_out = vselect(k_out, row_valid_k_out, cond_mask=row_valid)
                q_out = vselect(q_out, column_valid_q_out, cond_mask=column_valid)
                k_out = vselect(k_out, column_valid_k_out, cond_mask=column_valid)
                ki_out = vselect(ki_out, column_valid_ki_out, cond_mask=column_valid)
                if const_expr(residual_features):
                    # 高位轮次保持相同 RN 舍入；第二轮保留 exp 缩放后丢弃的 feature 位，三个 BF16 行通道均在首次 DMA 后复用。
                    q_high = vcast(
                        q_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    k_high = vcast(
                        k_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    ki_high = vcast(
                        ki_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    q_out = vsub(
                        q_out, vcast(q_high, dtypes.float32, mask=full), mask=full
                    )
                    k_out = vsub(
                        k_out, vcast(k_high, dtypes.float32, mask=full), mask=full
                    )
                    ki_out = vsub(
                        ki_out, vcast(ki_high, dtypes.float32, mask=full), mask=full
                    )
                vstore_pack(
                    query_exp,
                    offset,
                    vcast(q_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN),
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    key_exp,
                    offset,
                    vcast(k_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN),
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
                vstore_pack(
                    key_inverse_exp,
                    offset,
                    vcast(ki_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN),
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )

    @jit
    def _mask_matrices_batch(
        self,
        d_Aqk,
        d_lower,
        token_start,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        d_output_matrix,
        d_inverse_unweighted,
        scale: dtypes.float32,
        row_kind: Constexpr[int] = 0,
    ):
        # Aqk 保留 j ≤ i 并乘 scale，lower_kk 只保留 j < i，beta 在行端加权。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in range(self.operand_batch_rows):
                token = token_start + row
                output = zero
                inverse = zero
                if const_expr(row_kind == 1):
                    output_mask, _ = update_mask(token + 1, elem_bits=32)
                    inverse_mask, _ = update_mask(token, elem_bits=32)
                    output = vselect(
                        vmuls(
                            vload(d_Aqk, row * _flash_gdn_grad.CHUNK_SIZE),
                            scale,
                            mask=full,
                        ),
                        zero,
                        cond_mask=output_mask,
                    )
                    inverse = vselect(
                        vload(d_lower, row * _flash_gdn_grad.CHUNK_SIZE),
                        zero,
                        cond_mask=inverse_mask,
                    )
                elif const_expr(row_kind == 0):
                    row_valid = vlts(
                        vdups(token, dtypes.int32, mask=full), valid, mask=full
                    )
                    row_valid = vges(
                        vdups(token, dtypes.int32, mask=full),
                        block_start,
                        mask=row_valid,
                    )
                    row_valid = vlts(
                        vdups(token, dtypes.int32, mask=full), block_end, mask=row_valid
                    )
                    row_valid_output = output
                    row_valid_inverse = inverse
                    output_mask, _ = update_mask(token + 1, elem_bits=32)
                    inverse_mask, _ = update_mask(token, elem_bits=32)
                    output = vselect(
                        vmuls(
                            vload(d_Aqk, row * _flash_gdn_grad.CHUNK_SIZE),
                            scale,
                            mask=full,
                        ),
                        zero,
                        cond_mask=output_mask,
                    )
                    inverse = vselect(
                        vload(d_lower, row * _flash_gdn_grad.CHUNK_SIZE),
                        zero,
                        cond_mask=inverse_mask,
                    )
                    output = vselect(output, row_valid_output, cond_mask=row_valid)
                    inverse = vselect(inverse, row_valid_inverse, cond_mask=row_valid)
                if const_expr(self.resident_inverse):
                    packed_mask, _ = update_mask(_flash_gdn_grad.D_HALF, elem_bits=16)
                    packed_value = vreinterpret(
                        vpack(
                            vreinterpret_lanes(
                                vcast(output, dtypes.bfloat16, mask=full), dtypes.uint32
                            ),
                            dtypes.uint16,
                        ),
                        dtypes.bfloat16,
                    )
                    vstore_strided(
                        d_output_matrix,
                        row * 16,
                        packed_value,
                        packed_mask,
                        block_stride=d_output_matrix.physical_layout.stride[0] // 16,
                        repeat_stride=0,
                    )
                else:
                    vstore_pack(
                        d_output_matrix,
                        row * _flash_gdn_grad.CHUNK_SIZE,
                        vcast(output, dtypes.bfloat16, mask=full),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )
                if const_expr(self.resident_inverse):
                    packed_mask, _ = update_mask(_flash_gdn_grad.D_HALF, elem_bits=16)
                    packed_value = vreinterpret(
                        vpack(
                            vreinterpret_lanes(
                                vcast(inverse, dtypes.bfloat16, mask=full),
                                dtypes.uint32,
                            ),
                            dtypes.uint16,
                        ),
                        dtypes.bfloat16,
                    )
                    vstore_strided(
                        d_inverse_unweighted,
                        row * 16,
                        packed_value,
                        packed_mask,
                        block_stride=d_inverse_unweighted.physical_layout.stride[0]
                        // 16,
                        repeat_stride=0,
                    )
                else:
                    vstore_pack(
                        d_inverse_unweighted,
                        row * _flash_gdn_grad.CHUNK_SIZE,
                        vcast(inverse, dtypes.bfloat16, mask=full),
                        full,
                        pack_mode=PackMode.B32_TO_B16,
                    )

    @jit
    def _mask_matrices(
        self,
        d_Aqk,
        d_lower,
        token,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        d_output_matrix,
        d_inverse_unweighted,
        scale: dtypes.float32,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            output = zero
            inverse = zero
            row_valid = vlts(vdups(token, dtypes.int32, mask=full), valid, mask=full)
            row_valid = vges(
                vdups(token, dtypes.int32, mask=full), block_start, mask=row_valid
            )
            row_valid = vlts(
                vdups(token, dtypes.int32, mask=full), block_end, mask=row_valid
            )
            row_valid_output = output
            row_valid_inverse = inverse
            output_mask, _ = update_mask(token + 1, elem_bits=32)
            inverse_mask, _ = update_mask(token, elem_bits=32)
            output = vselect(
                vmuls(vload(d_Aqk, 0), scale, mask=full),
                zero,
                cond_mask=output_mask,
            )
            inverse = vselect(vload(d_lower, 0), zero, cond_mask=inverse_mask)
            output = vselect(output, row_valid_output, cond_mask=row_valid)
            inverse = vselect(inverse, row_valid_inverse, cond_mask=row_valid)
            vstore_pack(
                d_output_matrix,
                0,
                vcast(output, dtypes.bfloat16, mask=full),
                full,
                pack_mode=PackMode.B32_TO_B16,
            )
            vstore_pack(
                d_inverse_unweighted,
                0,
                vcast(inverse, dtypes.bfloat16, mask=full),
                full,
                pack_mode=PackMode.B32_TO_B16,
            )


class StageOneCausalResultVector:
    """根据 Cube 结果稳定累加块内 Q/K/G/beta 导数。"""

    def __init__(self, fp32: bool, shared: StageOneVector | None = None):
        self.direct_results = shared is not None and shared.direct_results
        self.fuse_base = shared is not None and shared.fuse_base
        self.causal_results = None if shared is None else shared.causal_results
        input_dtype = dtypes.float32 if fp32 else dtypes.bfloat16
        self.cached_inputs = (
            shared is not None and not fp32 and shared.cache_causal_inputs
        )
        self.result_batch_rows = (
            _flash_gdn_grad.CHUNK_SIZE // 2
            if self.direct_results and self.cached_inputs
            else _flash_gdn_grad.CAUSAL_BATCH_ROWS
        )
        if self.cached_inputs:
            self.cached_query, self.cached_key = shared.batch_bf16
            self.cached_gamma = shared.wy_diagonal_residual[0]
            self.cached_forward = shared.wy_diagonal_residual[1]
        self.batch_result = (not fp32) and (shared is not None)
        if self.batch_result:
            # 已有 value epilogue 通道在本阶段结束前处于空闲。
            # 八行时 11 个 FP32 [8,128] 平面占 44 KiB，共享池为 48 KiB；BF16 q/k 使用 16 KiB 中的 4 KiB。
            self.batch_float = shared.value_gradient
            self.batch_low = shared.value_output
        self.resident_gradients = self.batch_result and shared.batch_rows
        if self.resident_gradients:
            # 因果轮次前 WY 归约已完成，将其三个私有 32 行 tile 保留到最后一个因果轮次发布。
            self.resident_q, self.resident_k, self.resident_g = shared.batch_fp32
            self.resident_beta = shared.batch_scalar
        self.beta_cache = (
            Buffer(
                MemLoc.UB, dtypes.float32, make_layout((_flash_gdn_grad.CHUNK_SIZE,))
            )
            if shared is None
            else shared.beta_tile
        )
        if shared is None:
            self.query = RingBuffer(
                MemLoc.UB,
                input_dtype,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.key = RingBuffer(
                MemLoc.UB,
                input_dtype,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.gamma = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.reference = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_query_exp = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_key_col_output = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_beta_matrix = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_query = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_key = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_gate = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_beta = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1,)), depth=1
            )
            self.prior_d_query = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.prior_d_key = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.prior_d_gate = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.prior_d_beta = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1,)), depth=1
            )
        else:
            if fp32:
                self.query, self.key = shared.fp32_rows[13:15]
            else:
                self.query, self.key = shared.bf16_rows[:2]
            (
                self.gamma,
                self.reference,
                self.d_query_exp,
            ) = shared.fp32_rows[:3]
            self.d_key_col_output = shared.fp32_rows[4]
            (
                self.d_beta_matrix,
                self.prior_d_query,
                self.prior_d_key,
                self.prior_d_gate,
                self.d_query,
                self.d_key,
                self.d_gate,
            ) = shared.fp32_rows[6:13]
            self.prior_d_beta, self.d_beta = shared.fp32_scalars

    @jit
    def run(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_beta,
        gm_d_query_exp,
        gm_d_key_col_output,
        gm_d_beta_matrix,
        gm_lengths,
        gm_d_query,
        gm_d_key,
        gm_d_gate,
        gm_d_beta,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
    ):
        for row in range(get_block_idx(), gm_query.shape[0], get_block_num()):
            mem_copy(
                self.beta_cache,
                tile_slice(
                    gm_beta,
                    (_flash_gdn_grad.CHUNK_SIZE,),
                    (row // _flash_gdn_grad.CHUNK_SIZE,),
                ),
            )
            self.process_row(
                gm_query,
                gm_key,
                gm_gamma,
                gm_d_query_exp,
                gm_d_key_col_output,
                gm_d_beta_matrix,
                gm_d_query,
                gm_d_key,
                gm_d_gate,
                gm_d_beta,
                row,
                gm_lengths[row // _flash_gdn_grad.CHUNK_SIZE],
                block_start,
                block_end,
            )

    @jit
    def _batch_plane(self, slot, plane: Constexpr[int]):
        return tile_slice(
            slot,
            (self.result_batch_rows, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
            (plane, 0),
        )

    @jit
    def _process_chunk_resident(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_query_exp,
        gm_d_key_col_output,
        gm_d_beta_matrix,
        gm_d_query,
        gm_d_key,
        gm_d_gate,
        gm_d_beta,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        midpoint: dtypes.int64 = 0,
        retain_head: Constexpr[bool] = False,
    ):
        if const_expr(self.direct_results):
            direct_q = self.causal_results[0]
            direct_k = self.causal_results[1]
            direct_beta = self.causal_results[2]
        if const_expr(self.direct_results and self.cached_inputs):
            # 完整块分派保证一轮因果计算覆盖全部行；输入和结果已在 UB，
            # 无需暂存通道、参考 g_cumsum DMA，也无需初始化随后会被覆盖的输出。
            self._combine_batch(
                self.cached_query,
                self.cached_key,
                self.cached_gamma,
                self.cached_gamma,
                direct_q,
                direct_beta,
                direct_k,
                direct_beta,
                self.resident_q,
                self.resident_k,
                self.resident_g,
                self.resident_beta,
                self.resident_q,
                self.resident_k,
                self.resident_g,
                self.resident_beta,
                get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2),
                valid,
                block_start,
                block_end,
                1,
            )
        else:
            reference_row = block_start
            if midpoint != 0:
                reference_row = block_start + (block_end - block_start) // 2
            if block_start == 0:
                self._zero_resident()
            # 两个 AIV 各负责连续 32 行；八个 FP32 beta 写入组成一个对齐 32 字节块，且仅有一个写入者。
            for group in range(
                _flash_gdn_grad.CHUNK_SIZE // (2 * self.result_batch_rows)
            ):
                token_start = (
                    get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
                    + group * self.result_batch_rows
                )
                row_tile = (
                    chunk * (_flash_gdn_grad.CHUNK_SIZE // self.result_batch_rows)
                    + token_start // self.result_batch_rows
                )
                shape = (self.result_batch_rows, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                if token_start < block_end:
                    low_write = self.batch_low.next_write()
                    if const_expr(not self.cached_inputs):
                        mem_copy(
                            self._batch_plane(low_write, 0),
                            tile_slice(gm_query, shape, (row_tile, 0)),
                        )
                    if const_expr(not self.cached_inputs):
                        mem_copy(
                            self._batch_plane(low_write, 1),
                            tile_slice(gm_key, shape, (row_tile, 0)),
                        )
                    fp_write = self.batch_float.next_write()
                    if const_expr(not self.cached_inputs):
                        _flash_gdn_grad._load_gate_cache(
                            self._batch_plane(fp_write, 0),
                            gm_gamma,
                            row_tile * shape[0],
                            shape[0],
                            shape[1],
                            0,
                        )
                    _flash_gdn_grad._load_gate_cache(
                        tile_slice(
                            self._batch_plane(fp_write, 1),
                            (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                            (0, 0),
                        ),
                        gm_gamma,
                        chunk * _flash_gdn_grad.CHUNK_SIZE + reference_row,
                        1,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        0,
                    )
                    if const_expr(not self.direct_results):
                        mem_copy(
                            self._batch_plane(fp_write, 2),
                            tile_slice(gm_d_query_exp, shape, (row_tile, 0)),
                        )
                    if const_expr(not self.direct_results):
                        mem_copy(
                            self._batch_plane(fp_write, 4),
                            tile_slice(gm_d_key_col_output, shape, (row_tile, 0)),
                        )
                    if const_expr(not self.direct_results):
                        mem_copy(
                            self._batch_plane(fp_write, 6),
                            tile_slice(gm_d_beta_matrix, shape, (row_tile, 0)),
                        )

                    low_read = self.batch_low.next_read()
                    fp_read = self.batch_float.next_read()
                    if const_expr(self.cached_inputs):
                        q = tile_slice(self.cached_query, shape, (group, 0))
                        k = tile_slice(self.cached_key, shape, (group, 0))
                        gamma = tile_slice(self.cached_gamma, shape, (group, 0))
                    else:
                        q = self._batch_plane(low_read, 0)
                        k = self._batch_plane(low_read, 1)
                        gamma = self._batch_plane(fp_read, 0)
                    reference = tile_slice(
                        self._batch_plane(fp_read, 1),
                        (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                        (0, 0),
                    )
                    dq_exp = self._batch_plane(fp_read, 2)
                    dk_row = self._batch_plane(fp_read, 6)
                    dk_col = self._batch_plane(fp_read, 4)
                    db_matrix = self._batch_plane(fp_read, 6)
                    if const_expr(self.direct_results):
                        dq_exp = tile_slice(direct_q, shape, (group, 0))
                        dk_col = tile_slice(direct_k, shape, (group, 0))
                        db_matrix = tile_slice(direct_beta, shape, (group, 0))
                        dk_row = db_matrix
                    prior_q = tile_slice(self.resident_q, shape, (group, 0))
                    prior_k = tile_slice(self.resident_k, shape, (group, 0))
                    prior_g = tile_slice(self.resident_g, shape, (group, 0))
                    prior_beta = tile_slice(
                        self.resident_beta, (self.result_batch_rows,), (group,)
                    )
                    # 各行保持原双半区 beta 归约；所有行的初始化和累加在同一次 VF 内完成。
                    if (
                        token_start >= block_start
                        and token_start + self.result_batch_rows <= block_end
                        and token_start + self.result_batch_rows <= valid
                    ):
                        self._combine_batch(
                            q,
                            k,
                            gamma,
                            reference,
                            dq_exp,
                            dk_row,
                            dk_col,
                            db_matrix,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            token_start,
                            valid,
                            block_start,
                            block_end,
                            1,
                        )
                    elif (
                        token_start + self.result_batch_rows <= block_start
                        and token_start + self.result_batch_rows <= valid
                    ):
                        self._combine_batch(
                            q,
                            k,
                            gamma,
                            reference,
                            dq_exp,
                            dk_row,
                            dk_col,
                            db_matrix,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            token_start,
                            valid,
                            block_start,
                            block_end,
                            2,
                        )
                    else:
                        self._combine_batch(
                            q,
                            k,
                            gamma,
                            reference,
                            dq_exp,
                            dk_row,
                            dk_col,
                            db_matrix,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            token_start,
                            valid,
                            block_start,
                            block_end,
                            0,
                        )
        if block_end == valid:
            half_shape = (
                _flash_gdn_grad.CHUNK_SIZE // 2,
                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
            )
            half_tile = chunk * 2 + get_subblock_id()
            if const_expr(not retain_head):
                mem_copy(
                    tile_slice(gm_d_query, half_shape, (half_tile, 0)), self.resident_q
                )
            if const_expr(not retain_head):
                mem_copy(
                    tile_slice(gm_d_key, half_shape, (half_tile, 0)), self.resident_k
                )
            if const_expr(not self.fuse_base):
                mem_copy(
                    tile_slice(gm_d_gate, half_shape, (half_tile, 0)), self.resident_g
                )
            mem_copy(
                tile_slice(gm_d_beta, (_flash_gdn_grad.CHUNK_SIZE // 2,), (half_tile,)),
                self.resident_beta,
            )

    @jit
    def _zero_resident(self):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for offset in range(
                0,
                (_flash_gdn_grad.CHUNK_SIZE // 2) * _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                _flash_gdn_grad.D_HALF,
            ):
                vstore(self.resident_q, offset, zero, full)
                vstore(self.resident_k, offset, zero, full)
                vstore(self.resident_g, offset, zero, full)
            mask, _ = update_mask(_flash_gdn_grad.CHUNK_SIZE // 2, elem_bits=32)
            vstore(self.resident_beta, 0, zero, mask)

    @jit
    def process_chunk(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_query_exp,
        gm_d_key_col_output,
        gm_d_beta_matrix,
        gm_d_query,
        gm_d_key,
        gm_d_gate,
        gm_d_beta,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        midpoint: dtypes.int64 = 0,
        retain_head: Constexpr[bool] = False,
    ):
        reference_row = block_start
        if midpoint != 0:
            reference_row = block_start + (block_end - block_start) // 2
        if const_expr(self.resident_gradients):
            self._process_chunk_resident(
                gm_query,
                gm_key,
                gm_gamma,
                gm_d_query_exp,
                gm_d_key_col_output,
                gm_d_beta_matrix,
                gm_d_query,
                gm_d_key,
                gm_d_gate,
                gm_d_beta,
                chunk,
                valid,
                block_start,
                block_end,
                midpoint,
                retain_head,
            )
        elif const_expr(self.batch_result):
            # 两个 AIV 各负责连续 32 行；八个 FP32 beta 写入组成一个对齐 32 字节块，且仅有一个写入者。
            for group in range(
                _flash_gdn_grad.CHUNK_SIZE // (2 * self.result_batch_rows)
            ):
                token_start = (
                    get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
                    + group * self.result_batch_rows
                )
                row_tile = (
                    chunk * (_flash_gdn_grad.CHUNK_SIZE // self.result_batch_rows)
                    + token_start // self.result_batch_rows
                )
                full_row = chunk * _flash_gdn_grad.CHUNK_SIZE + token_start
                shape = (self.result_batch_rows, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
                if token_start < block_end:
                    low_write = self.batch_low.next_write()
                    mem_copy(
                        self._batch_plane(low_write, 0),
                        tile_slice(gm_query, shape, (row_tile, 0)),
                    )
                    mem_copy(
                        self._batch_plane(low_write, 1),
                        tile_slice(gm_key, shape, (row_tile, 0)),
                    )
                    fp_write = self.batch_float.next_write()
                    _flash_gdn_grad._load_gate_cache(
                        self._batch_plane(fp_write, 0),
                        gm_gamma,
                        row_tile * shape[0],
                        shape[0],
                        shape[1],
                        0,
                    )
                    _flash_gdn_grad._load_gate_cache(
                        tile_slice(
                            self._batch_plane(fp_write, 1),
                            (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                            (0, 0),
                        ),
                        gm_gamma,
                        chunk * _flash_gdn_grad.CHUNK_SIZE + reference_row,
                        1,
                        _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                        0,
                    )
                    mem_copy(
                        self._batch_plane(fp_write, 2),
                        tile_slice(gm_d_query_exp, shape, (row_tile, 0)),
                    )
                    mem_copy(
                        self._batch_plane(fp_write, 4),
                        tile_slice(gm_d_key_col_output, shape, (row_tile, 0)),
                    )
                    mem_copy(
                        self._batch_plane(fp_write, 6),
                        tile_slice(gm_d_beta_matrix, shape, (row_tile, 0)),
                    )
                    if block_start != 0:
                        mem_copy(
                            self._batch_plane(fp_write, 7),
                            tile_slice(gm_d_query, shape, (row_tile, 0)),
                        )
                        mem_copy(
                            self._batch_plane(fp_write, 8),
                            tile_slice(gm_d_key, shape, (row_tile, 0)),
                        )
                        mem_copy(
                            self._batch_plane(fp_write, 9),
                            tile_slice(gm_d_gate, shape, (row_tile, 0)),
                        )
                        mem_copy(
                            from_tensor(
                                fp_write,
                                offset=10
                                * self.result_batch_rows
                                * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                                * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                                layout=make_layout((self.result_batch_rows,)),
                            ),
                            tile_slice(
                                gm_d_beta,
                                (self.result_batch_rows,),
                                (full_row // self.result_batch_rows,),
                            ),
                        )

                    low_read = self.batch_low.next_read()
                    fp_read = self.batch_float.next_read()
                    q = self._batch_plane(low_read, 0)
                    k = self._batch_plane(low_read, 1)
                    gamma = self._batch_plane(fp_read, 0)
                    reference = tile_slice(
                        self._batch_plane(fp_read, 1),
                        (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                        (0, 0),
                    )
                    dq_exp = self._batch_plane(fp_read, 2)
                    dk_row = self._batch_plane(fp_read, 6)
                    dk_col = self._batch_plane(fp_read, 4)
                    db_matrix = self._batch_plane(fp_read, 6)
                    prior_q = self._batch_plane(fp_read, 7)
                    prior_k = self._batch_plane(fp_read, 8)
                    prior_g = self._batch_plane(fp_read, 9)
                    prior_beta = from_tensor(
                        fp_read,
                        offset=10
                        * self.result_batch_rows
                        * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                        layout=make_layout((self.result_batch_rows,)),
                    )
                    # 各行保持原双半区 beta 归约；所有行的初始化和累加在同一次 VF 内完成。
                    if (
                        token_start >= block_start
                        and token_start + self.result_batch_rows <= block_end
                        and token_start + self.result_batch_rows <= valid
                    ):
                        self._combine_batch(
                            q,
                            k,
                            gamma,
                            reference,
                            dq_exp,
                            dk_row,
                            dk_col,
                            db_matrix,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            token_start,
                            valid,
                            block_start,
                            block_end,
                            1,
                        )
                    elif (
                        token_start + self.result_batch_rows <= block_start
                        and token_start + self.result_batch_rows <= valid
                    ):
                        self._combine_batch(
                            q,
                            k,
                            gamma,
                            reference,
                            dq_exp,
                            dk_row,
                            dk_col,
                            db_matrix,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            token_start,
                            valid,
                            block_start,
                            block_end,
                            2,
                        )
                    else:
                        self._combine_batch(
                            q,
                            k,
                            gamma,
                            reference,
                            dq_exp,
                            dk_row,
                            dk_col,
                            db_matrix,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            prior_q,
                            prior_k,
                            prior_g,
                            prior_beta,
                            token_start,
                            valid,
                            block_start,
                            block_end,
                            0,
                        )
                    mem_copy(
                        tile_slice(gm_d_query, shape, (row_tile, 0)),
                        self._batch_plane(fp_read, 7),
                    )
                    mem_copy(
                        tile_slice(gm_d_key, shape, (row_tile, 0)),
                        self._batch_plane(fp_read, 8),
                    )
                    mem_copy(
                        tile_slice(gm_d_gate, shape, (row_tile, 0)),
                        self._batch_plane(fp_read, 9),
                    )
                    mem_copy(
                        tile_slice(
                            gm_d_beta,
                            (self.result_batch_rows,),
                            (full_row // self.result_batch_rows,),
                        ),
                        from_tensor(
                            fp_read,
                            offset=10
                            * self.result_batch_rows
                            * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                            * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                            layout=make_layout((self.result_batch_rows,)),
                        ),
                    )
                elif block_start == 0:
                    # 当前因果块的后续行没有贡献，只初始化一次暂存；后续块在其前缀生效前保持这些值，避免读取旧槽内容。
                    fp_write = self.batch_float.next_write()
                    prior_q = self._batch_plane(fp_write, 7)
                    prior_k = self._batch_plane(fp_write, 8)
                    prior_g = self._batch_plane(fp_write, 9)
                    prior_beta = from_tensor(
                        fp_write,
                        offset=10
                        * self.result_batch_rows
                        * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                        layout=make_layout((self.result_batch_rows,)),
                    )
                    for row in range(self.result_batch_rows):
                        self._zero_prior(
                            tile_slice(
                                prior_q,
                                (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                                (row, 0),
                            ),
                            tile_slice(
                                prior_k,
                                (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                                (row, 0),
                            ),
                            tile_slice(
                                prior_g,
                                (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                                (row, 0),
                            ),
                            tile_slice(prior_beta, (1,), (row,)),
                        )
                    fp_read = self.batch_float.next_read()
                    mem_copy(
                        tile_slice(gm_d_query, shape, (row_tile, 0)),
                        self._batch_plane(fp_read, 7),
                    )
                    mem_copy(
                        tile_slice(gm_d_key, shape, (row_tile, 0)),
                        self._batch_plane(fp_read, 8),
                    )
                    mem_copy(
                        tile_slice(gm_d_gate, shape, (row_tile, 0)),
                        self._batch_plane(fp_read, 9),
                    )
                    mem_copy(
                        tile_slice(
                            gm_d_beta,
                            (self.result_batch_rows,),
                            (full_row // self.result_batch_rows,),
                        ),
                        from_tensor(
                            fp_read,
                            offset=10
                            * self.result_batch_rows
                            * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                            * _flash_gdn_grad.FP32_ELEMENT_BYTES,
                            layout=make_layout((self.result_batch_rows,)),
                        ),
                    )
        else:
            for token in range(
                get_subblock_id(), _flash_gdn_grad.CHUNK_SIZE, get_subblock_dim()
            ):
                self.process_row(
                    gm_query,
                    gm_key,
                    gm_gamma,
                    gm_d_query_exp,
                    gm_d_key_col_output,
                    gm_d_beta_matrix,
                    gm_d_query,
                    gm_d_key,
                    gm_d_gate,
                    gm_d_beta,
                    chunk * _flash_gdn_grad.CHUNK_SIZE + token,
                    valid,
                    block_start,
                    block_end,
                )

    @jit
    def process_row(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_query_exp,
        gm_d_key_col_output,
        gm_d_beta_matrix,
        gm_d_query,
        gm_d_key,
        gm_d_gate,
        gm_d_beta,
        row,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
    ):
        shape = (1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)
        token = row % _flash_gdn_grad.CHUNK_SIZE
        mem_copy(self.query, tile_slice(gm_query, shape, (row, 0)))
        mem_copy(self.key, tile_slice(gm_key, shape, (row, 0)))
        _flash_gdn_grad._load_gate_cache(
            self.gamma, gm_gamma, row * shape[0], shape[0], shape[1], 0
        )
        _flash_gdn_grad._load_gate_cache(
            self.reference,
            gm_gamma,
            (
                row // _flash_gdn_grad.CHUNK_SIZE * _flash_gdn_grad.CHUNK_SIZE
                + block_start
            )
            * shape[0],
            shape[0],
            shape[1],
            0,
        )
        mem_copy(self.d_query_exp, tile_slice(gm_d_query_exp, shape, (row, 0)))
        mem_copy(
            self.d_key_col_output,
            tile_slice(gm_d_key_col_output, shape, (row, 0)),
        )
        mem_copy(self.d_beta_matrix, tile_slice(gm_d_beta_matrix, shape, (row, 0)))
        if block_start == 0:
            self._zero_prior(
                self.prior_d_query,
                self.prior_d_key,
                self.prior_d_gate,
                self.prior_d_beta.next_write(),
            )
        else:
            mem_copy(self.prior_d_query, tile_slice(gm_d_query, shape, (row, 0)))
            mem_copy(self.prior_d_key, tile_slice(gm_d_key, shape, (row, 0)))
            mem_copy(self.prior_d_gate, tile_slice(gm_d_gate, shape, (row, 0)))
            mem_copy(
                self.prior_d_beta.next_write(), tile_slice(gm_d_beta, (1,), (row,))
            )
        beta_matrix = self.d_beta_matrix
        row_key_matrix = beta_matrix
        column_output = self.d_key_col_output
        self._combine(
            self.query,
            self.key,
            self.gamma,
            self.reference,
            self.d_query_exp,
            row_key_matrix,
            column_output,
            beta_matrix,
            self.prior_d_query,
            self.prior_d_key,
            self.prior_d_gate,
            self.prior_d_beta.next_read(),
            self.d_query,
            self.d_key,
            self.d_gate,
            self.d_beta.next_write(),
            token,
            valid,
            block_start,
            block_end,
        )
        mem_copy(tile_slice(gm_d_query, shape, (row, 0)), self.d_query)
        mem_copy(tile_slice(gm_d_key, shape, (row, 0)), self.d_key)
        mem_copy(tile_slice(gm_d_gate, shape, (row, 0)), self.d_gate)
        mem_copy(tile_slice(gm_d_beta, (1,), (row,)), self.d_beta.next_read())

    @jit
    def _zero_prior(self, d_query, d_key, d_gate, d_beta):
        with vf(mode="simd"):
            mask = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=mask)
            for half in range(2):
                offset = half * _flash_gdn_grad.D_HALF
                vstore(d_query, offset, zero, mask)
                vstore(d_key, offset, zero, mask)
                vstore(d_gate, offset, zero, mask)
            vstore_first(d_beta, 0, zero)
            if const_expr(self.batch_result):
                vmem_bar("vst_vld")

    @jit
    def _combine_batch(
        self,
        query,
        key,
        gamma,
        reference,
        d_query_exp,
        d_key_row_exp,
        d_key_col_output,
        d_beta_matrix,
        prior_d_query,
        prior_d_key,
        prior_d_gate,
        prior_d_beta,
        d_query,
        d_key,
        d_gate,
        d_beta,
        token_start,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        row_kind: Constexpr[int] = 0,
    ):
        # 还原相对 gate 时合并行、列梯度，g_cumsum 的列端贡献取负。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            for row in range(self.result_batch_rows):
                token = token_start + row
                beta_total = vdups(0.0, dtypes.float32, mask=one)
                for half in range(2):
                    offset = (
                        row * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + half * _flash_gdn_grad.D_HALF
                    )
                    if const_expr(query.dtype == dtypes.float32):
                        q = vload(query, offset)
                        k = vload(key, offset)
                    else:
                        q = vcast(
                            vload_unpack(
                                query, offset, unpack_mode=UnpackMode.B16_TO_B32
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                        k = vcast(
                            vload_unpack(
                                key, offset, unpack_mode=UnpackMode.B16_TO_B32
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                    g = vload(gamma, offset)
                    reference_g = vload(reference, half * _flash_gdn_grad.D_HALF)
                    q_grad = vdups(0.0, dtypes.float32, mask=full)
                    k_row_grad = vdups(0.0, dtypes.float32, mask=full)
                    beta_term = vdups(0.0, dtypes.float32, mask=full)
                    if const_expr(row_kind == 1):
                        if const_expr(self.cached_inputs):
                            forward = vload(
                                self.cached_forward,
                                (token % (_flash_gdn_grad.CHUNK_SIZE // 2))
                                * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                                + half * _flash_gdn_grad.D_HALF,
                            )
                        else:
                            forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                        q_grad = vmul(forward, vload(d_query_exp, offset), mask=full)
                        k_row_grad = vmul(
                            forward, vload(d_key_row_exp, offset), mask=full
                        )
                        k_row_grad = vmul(
                            k_row_grad,
                            vload_broadcast(self.beta_cache, token),
                            mask=full,
                        )
                        beta_term = vmul(
                            vmul(forward, k, mask=full),
                            vload(d_beta_matrix, offset),
                            mask=full,
                        )
                    elif const_expr(row_kind == 0):
                        row_valid = vlts(
                            vdups(block_start, dtypes.int32, mask=full),
                            valid,
                            mask=full,
                        )
                        row_valid = vges(
                            vdups(token, dtypes.int32, mask=full),
                            block_start,
                            mask=row_valid,
                        )
                        row_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            block_end,
                            mask=row_valid,
                        )
                        row_valid = vlts(
                            vdups(token, dtypes.int32, mask=full), valid, mask=row_valid
                        )
                        row_valid_q_grad = q_grad
                        row_valid_k_row_grad = k_row_grad
                        row_valid_beta_term = beta_term
                        if const_expr(self.cached_inputs):
                            forward = vload(
                                self.cached_forward,
                                (token % (_flash_gdn_grad.CHUNK_SIZE // 2))
                                * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                                + half * _flash_gdn_grad.D_HALF,
                            )
                        else:
                            forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                        q_grad = vmul(forward, vload(d_query_exp, offset), mask=full)
                        k_row_grad = vmul(
                            forward, vload(d_key_row_exp, offset), mask=full
                        )
                        k_row_grad = vmul(
                            k_row_grad,
                            vload_broadcast(self.beta_cache, token),
                            mask=full,
                        )
                        beta_term = vmul(
                            vmul(forward, k, mask=full),
                            vload(d_beta_matrix, offset),
                            mask=full,
                        )
                        q_grad = vselect(q_grad, row_valid_q_grad, cond_mask=row_valid)
                        k_row_grad = vselect(
                            k_row_grad, row_valid_k_row_grad, cond_mask=row_valid
                        )
                        beta_term = vselect(
                            beta_term, row_valid_beta_term, cond_mask=row_valid
                        )
                    k_col_grad = vdups(0.0, dtypes.float32, mask=full)
                    if const_expr(row_kind != 0):
                        if const_expr(self.cached_inputs):
                            inverse = g
                        else:
                            inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                        column_sum = vload(d_key_col_output, offset)
                        k_col_grad = vmul(inverse, column_sum, mask=full)
                    else:
                        column_valid = vlts(
                            vdups(block_start, dtypes.int32, mask=full),
                            valid,
                            mask=full,
                        )
                        column_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            block_end,
                            mask=column_valid,
                        )
                        column_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            valid,
                            mask=column_valid,
                        )
                        column_valid_k_col_grad = k_col_grad
                        if const_expr(self.cached_inputs):
                            inverse = g
                        else:
                            inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                        column_sum = vload(d_key_col_output, offset)
                        k_col_grad = vmul(inverse, column_sum, mask=full)
                        k_col_grad = vselect(
                            k_col_grad, column_valid_k_col_grad, cond_mask=column_valid
                        )
                    k_grad = vadd(k_row_grad, k_col_grad, mask=full)
                    g_grad = vsub(
                        vadd(
                            vmul(q, q_grad, mask=full),
                            vmul(k, k_row_grad, mask=full),
                            mask=full,
                        ),
                        vmul(k, k_col_grad, mask=full),
                        mask=full,
                    )
                    beta_total = vadd(
                        beta_total, vreduce_sum(beta_term, mask=full), mask=one
                    )
                    prior_q = vdups(0.0, dtypes.float32, mask=full)
                    prior_k = prior_q
                    prior_g = prior_q
                    has_prior = vnes(
                        vdups(block_start, dtypes.int32, mask=full), 0, mask=full
                    )
                    has_prior_prior_q = prior_q
                    has_prior_prior_k = prior_k
                    has_prior_prior_g = prior_g
                    prior_q = vload(prior_d_query, offset)
                    prior_k = vload(prior_d_key, offset)
                    prior_g = vload(prior_d_gate, offset)
                    prior_q = vselect(prior_q, has_prior_prior_q, cond_mask=has_prior)
                    prior_k = vselect(prior_k, has_prior_prior_k, cond_mask=has_prior)
                    prior_g = vselect(prior_g, has_prior_prior_g, cond_mask=has_prior)
                    vstore(
                        d_query,
                        offset,
                        vadd(prior_q, q_grad, mask=full),
                        full,
                    )
                    vstore(
                        d_key,
                        offset,
                        vadd(prior_k, k_grad, mask=full),
                        full,
                    )
                    vstore(
                        d_gate,
                        offset,
                        vadd(prior_g, g_grad, mask=full),
                        full,
                    )
                prior_beta = vdups(0.0, dtypes.float32, mask=one)
                has_prior_beta = vnes(
                    vdups(block_start, dtypes.int32, mask=one), 0, mask=one
                )
                has_prior_beta_prior_beta = prior_beta
                prior_beta = vload_broadcast(prior_d_beta, row)
                prior_beta = vselect(
                    prior_beta, has_prior_beta_prior_beta, cond_mask=has_prior_beta
                )
                vstore_first(d_beta, row, vadd(prior_beta, beta_total, mask=one))

    @jit
    def _combine(
        self,
        query,
        key,
        gamma,
        reference,
        d_query_exp,
        d_key_row_exp,
        d_key_col_output,
        d_beta_matrix,
        prior_d_query,
        prior_d_key,
        prior_d_gate,
        prior_d_beta,
        d_query,
        d_key,
        d_gate,
        d_beta,
        token,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
    ):
        # prior_d_* 含之前分块或基础分支的贡献，需要累加。
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            beta_total = vdups(0.0, dtypes.float32, mask=one)
            for half in range(2):
                offset = half * _flash_gdn_grad.D_HALF
                if const_expr(query.dtype == dtypes.float32):
                    q = vload(query, offset)
                    k = vload(key, offset)
                else:
                    q = vcast(
                        vload_unpack(query, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                    k = vcast(
                        vload_unpack(key, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full,
                    )
                g = vload(gamma, offset)
                reference_g = vload(reference, offset)
                q_grad = vdups(0.0, dtypes.float32, mask=full)
                k_row_grad = vdups(0.0, dtypes.float32, mask=full)
                beta_term = vdups(0.0, dtypes.float32, mask=full)
                row_valid = vlts(
                    vdups(block_start, dtypes.int32, mask=full), valid, mask=full
                )
                row_valid = vges(
                    vdups(token, dtypes.int32, mask=full), block_start, mask=row_valid
                )
                row_valid = vlts(
                    vdups(token, dtypes.int32, mask=full), block_end, mask=row_valid
                )
                row_valid = vlts(
                    vdups(token, dtypes.int32, mask=full), valid, mask=row_valid
                )
                row_valid_q_grad = q_grad
                row_valid_k_row_grad = k_row_grad
                row_valid_beta_term = beta_term
                forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                q_grad = vmul(forward, vload(d_query_exp, offset), mask=full)
                k_row_grad = vmul(forward, vload(d_key_row_exp, offset), mask=full)
                k_row_grad = vmul(
                    k_row_grad,
                    vload_broadcast(self.beta_cache, token),
                    mask=full,
                )
                beta_term = vmul(
                    vmul(forward, k, mask=full),
                    vload(d_beta_matrix, offset),
                    mask=full,
                )
                q_grad = vselect(q_grad, row_valid_q_grad, cond_mask=row_valid)
                k_row_grad = vselect(
                    k_row_grad, row_valid_k_row_grad, cond_mask=row_valid
                )
                beta_term = vselect(beta_term, row_valid_beta_term, cond_mask=row_valid)
                k_col_grad = vdups(0.0, dtypes.float32, mask=full)
                column_valid = vlts(
                    vdups(block_start, dtypes.int32, mask=full), valid, mask=full
                )
                column_valid = vlts(
                    vdups(token, dtypes.int32, mask=full), block_end, mask=column_valid
                )
                column_valid = vlts(
                    vdups(token, dtypes.int32, mask=full), valid, mask=column_valid
                )
                column_valid_k_col_grad = k_col_grad
                inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                column_sum = vload(d_key_col_output, offset)
                k_col_grad = vmul(inverse, column_sum, mask=full)
                k_col_grad = vselect(
                    k_col_grad, column_valid_k_col_grad, cond_mask=column_valid
                )
                k_grad = vadd(k_row_grad, k_col_grad, mask=full)
                g_grad = vsub(
                    vadd(
                        vmul(q, q_grad, mask=full),
                        vmul(k, k_row_grad, mask=full),
                        mask=full,
                    ),
                    vmul(k, k_col_grad, mask=full),
                    mask=full,
                )
                beta_total = vadd(
                    beta_total, vreduce_sum(beta_term, mask=full), mask=one
                )
                vstore(
                    d_query,
                    offset,
                    vadd(vload(prior_d_query, offset), q_grad, mask=full),
                    full,
                )
                vstore(
                    d_key,
                    offset,
                    vadd(vload(prior_d_key, offset), k_grad, mask=full),
                    full,
                )
                vstore(
                    d_gate,
                    offset,
                    vadd(vload(prior_d_gate, offset), g_grad, mask=full),
                    full,
                )
            vstore_first(
                d_beta, 0, vadd(vload_broadcast(prior_d_beta, 0), beta_total, mask=one)
            )
            if const_expr(self.batch_result):
                vmem_bar("vst_vld")


class _StagedStageOneCausalOperandVector(StageOneCausalOperandVector):
    """为因果矩阵乘构造按行缩放的 BF16 操作数。"""

    def __init__(self, fp32: bool, shared: _StagedStageOneVector | None = None):
        input_dtype = dtypes.float32 if fp32 else dtypes.bfloat16
        self.cached_inputs = (
            shared is not None and not fp32 and shared.cache_causal_inputs
        )
        self.resident_inverse = shared is not None and shared.direct_results
        self.staged_scalar = shared is not None and shared.staged_scalar
        self.operand_batch_rows = (
            32 if self.resident_inverse else _flash_gdn_grad.CAUSAL_BATCH_ROWS
        )
        self.inverse_mask = (
            shared.causal_results[2] if self.staged_scalar else shared.batch_fp32[2]
        )
        self.causal_l1 = shared.causal_l1 if self.resident_inverse else None

        self.cached_query, self.cached_key = shared.batch_bf16
        self.cached_gamma = shared.wy_diagonal_residual[0]
        self.cached_forward = shared.wy_diagonal_residual[1]
        self.batch_operands = (not fp32) and (shared is not None)
        self.batch_float = shared.value_gradient
        self.batch_low = shared.value_output
        # 当前块操作数发布后不再修改共享 beta_tile；两个 AIV 各刷新全部 64 项，结果 epilogue 不依赖另一 AIV 的私有 UB。
        self.beta_cache = (
            Buffer(
                MemLoc.UB, dtypes.float32, make_layout((_flash_gdn_grad.CHUNK_SIZE,))
            )
            if shared is None
            else shared.beta_tile
        )
        if shared is None:
            self.query = RingBuffer(
                MemLoc.UB,
                input_dtype,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.key = RingBuffer(
                MemLoc.UB,
                input_dtype,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.gamma = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.reference = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.beta = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((_flash_gdn_grad.CHUNK_SIZE,)),
                depth=1,
            )
            self.d_Aqk = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.CHUNK_SIZE)),
                depth=1,
            )
            self.d_lower = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.CHUNK_SIZE)),
                depth=1,
            )
            self.query_exp = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.key_exp = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.key_inverse_exp = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_output_matrix = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, _flash_gdn_grad.CHUNK_SIZE)),
                depth=1,
            )
            self.d_inverse_matrix = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, _flash_gdn_grad.CHUNK_SIZE)),
                depth=1,
            )
            self.d_inverse_unweighted = RingBuffer(
                MemLoc.UB,
                dtypes.bfloat16,
                make_layout((1, _flash_gdn_grad.CHUNK_SIZE)),
                depth=1,
            )
        else:
            if fp32:
                self.query, self.key = shared.fp32_rows[4:6]
            else:
                self.query, self.key = shared.bf16_rows[:2]
            self.gamma, self.reference, self.d_Aqk, self.d_lower = shared.fp32_rows[:4]
            self.beta = shared.beta_values
            (
                self.query_exp,
                self.key_exp,
                self.key_inverse_exp,
                self.d_output_matrix,
                self.d_inverse_matrix,
                self.d_inverse_unweighted,
            ) = shared.bf16_rows[2:8]

    @jit
    def process_chunk_pair(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_beta,
        gm_d_Aqk,
        gm_d_lower,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_query_exp_low,
        gm_key_exp_low,
        gm_key_inverse_exp_low,
        gm_d_output_matrix,
        gm_d_inverse_matrix,
        gm_d_inverse_unweighted,
        scale: dtypes.float32,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        midpoint: dtypes.int64 = 0,
        packed_gamma=None,
    ):
        reference_row = block_start
        if midpoint != 0:
            reference_row = block_start + (block_end - block_start) // 2
        beta = self.beta.next_read()
        mem_copy(self.beta_cache, beta)
        if const_expr(packed_gamma is not None):
            reference = packed_gamma
        elif const_expr(self.staged_scalar):
            gate_rows = tile_slice(
                gm_gamma,
                (_flash_gdn_grad.CHUNK_SIZE, _flash_gdn_grad.SUPPORTED_HEAD_DIM),
                (chunk, 0),
            )[None, :1]
            gate_vector = from_tensor(
                self.reference, layout=make_layout((1, _flash_gdn_grad.CHUNK_SIZE))
            )
            mem_copy(
                gate_vector,
                gate_rows.permute((1, 0)),
                options=copy_options(engine="nddma"),
            )
            reference = gate_vector
        else:
            _flash_gdn_grad._load_gate_cache(
                self.reference,
                gm_gamma,
                chunk * _flash_gdn_grad.CHUNK_SIZE + reference_row,
                1,
                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
                0,
            )
            reference = self.reference
        self._process_chunk_batch_pair(
            gm_query,
            gm_key,
            gm_gamma,
            gm_d_Aqk,
            gm_d_lower,
            gm_query_exp,
            gm_key_exp,
            gm_key_inverse_exp,
            gm_query_exp_low,
            gm_key_exp_low,
            gm_key_inverse_exp_low,
            gm_d_output_matrix,
            gm_d_inverse_matrix,
            gm_d_inverse_unweighted,
            beta,
            reference,
            scale,
            chunk,
            valid,
            block_start,
            block_end,
        )

    @jit
    def _process_chunk_batch_pair(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_Aqk,
        gm_d_lower,
        gm_query_exp,
        gm_key_exp,
        gm_key_inverse_exp,
        gm_query_exp_low,
        gm_key_exp_low,
        gm_key_inverse_exp_low,
        gm_d_output_matrix,
        gm_d_inverse_matrix,
        gm_d_inverse_unweighted,
        beta,
        reference,
        scale: dtypes.float32,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
    ):
        token_start = get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2)
        feature_shape = (
            _flash_gdn_grad.CHUNK_SIZE // 2,
            _flash_gdn_grad.SUPPORTED_HEAD_DIM,
        )
        matrix_shape = (_flash_gdn_grad.CHUNK_SIZE // 2, _flash_gdn_grad.CHUNK_SIZE)
        aqk_row_tile = get_subblock_id()
        fp_write = self.batch_float.next_write()
        if const_expr(not self.local_aqk):
            mem_copy(
                from_tensor(fp_write, layout=make_layout(matrix_shape)),
                tile_slice(gm_d_Aqk, matrix_shape, (aqk_row_tile, 0)),
            )
        _ = self.batch_low.next_write()
        fp_read = self.batch_float.next_read()
        low_read = self.batch_low.next_read()
        d_aqk = from_tensor(fp_read, layout=make_layout(matrix_shape))
        if const_expr(self.local_aqk):
            d_aqk = from_tensor(self.cached_gamma, layout=make_layout(matrix_shape))
        d_lower = from_tensor(self.inverse_mask, layout=make_layout(matrix_shape))
        query_exp = from_tensor(
            low_read, offset=0, data_format="nz", layout=make_layout(feature_shape)
        )
        key_exp = from_tensor(
            low_read,
            offset=8192,
            data_format="nz",
            layout=make_layout(feature_shape),
        )
        key_inverse = from_tensor(
            low_read,
            offset=16384,
            data_format="nz",
            layout=make_layout(feature_shape),
        )
        # 掩码结果占 value_gradient[16:24 KiB]，避开 dAqk、dKβ 和正在写出的 dV。
        d_output = from_tensor(
            fp_read,
            dtype=dtypes.bfloat16,
            offset=16384,
            data_format="nz",
            layout=make_layout(matrix_shape),
        )
        d_unweighted = from_tensor(
            fp_read,
            dtype=dtypes.bfloat16,
            offset=20480,
            data_format="nz",
            layout=make_layout(matrix_shape),
        )
        query_low = from_tensor(
            fp_read,
            dtype=dtypes.bfloat16,
            offset=8192,
            data_format="nz",
            layout=make_layout(feature_shape),
        )
        key_low = from_tensor(
            fp_read,
            dtype=dtypes.bfloat16,
            offset=16384,
            data_format="nz",
            layout=make_layout(feature_shape),
        )
        inverse_low = from_tensor(
            fp_read,
            dtype=dtypes.bfloat16,
            offset=24576,
            data_format="nz",
            layout=make_layout(feature_shape),
        )
        # 标量 gate 已折入因果系数，BF16 Q 无低位，复用 query_low 的 UB 和 L1。
        d_tail = from_tensor(
            fp_read,
            dtype=dtypes.bfloat16,
            offset=8192,
            data_format="nz",
            layout=make_layout(matrix_shape),
        )
        self._mask_matrices_batch(
            d_aqk,
            d_lower,
            beta,
            token_start,
            valid,
            block_start,
            block_end,
            d_output,
            d_tail,
            d_unweighted,
            scale,
            1,
            scalar_gamma=reference if self.staged_scalar else None,
        )
        coeff, pair, raw_key = self.causal_l1
        index = get_subblock_id() * 2
        mem_copy(tile_slice(coeff, matrix_shape, (index, 0)), d_output)
        mem_copy(tile_slice(coeff, matrix_shape, (index + 1, 0)), d_unweighted)

    @jit
    def _gate_rows_pair_batch(
        self,
        query,
        key,
        gamma,
        reference,
        beta,
        token_start,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        query_exp,
        key_exp,
        key_inverse_exp,
        query_exp_low,
        key_exp_low,
        key_inverse_exp_low,
        row_kind: Constexpr[int] = 0,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in range(self.operand_batch_rows):
                token = token_start + row
                for half in range(2):
                    offset = (
                        row * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + half * _flash_gdn_grad.D_HALF
                    )
                    q_out = zero
                    k_out = zero
                    ki_out = zero
                    g = zero
                    reference_g = zero
                    if const_expr(row_kind == 1 or row_kind == 2):
                        if const_expr(query.dtype == dtypes.float32):
                            q = vload(query, offset)
                            k = vload(key, offset)
                        else:
                            q = vcast(
                                vload_unpack(
                                    query, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                            k = vcast(
                                vload_unpack(
                                    key, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                        inverse = vdups(1.0, dtypes.float32, mask=full)
                        ki_out = k
                        if const_expr(row_kind == 1):
                            q_out = q
                            k_out = k
                            k_out = vmul(k_out, vload_broadcast(beta, token), mask=full)
                    elif const_expr(row_kind == 0):
                        column_valid = vlts(
                            vdups(block_start, dtypes.int32, mask=full),
                            valid,
                            mask=full,
                        )
                        column_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            valid,
                            mask=column_valid,
                        )
                        column_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            block_end,
                            mask=column_valid,
                        )
                        column_valid_q_out = q_out
                        column_valid_k_out = k_out
                        column_valid_ki_out = ki_out
                        if const_expr(query.dtype == dtypes.float32):
                            q = vload(query, offset)
                            k = vload(key, offset)
                        else:
                            q = vcast(
                                vload_unpack(
                                    query, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                            k = vcast(
                                vload_unpack(
                                    key, offset, unpack_mode=UnpackMode.B16_TO_B32
                                ),
                                dtypes.float32,
                                mask=full,
                            )
                        g = vload(gamma, offset)
                        reference_g = vload(reference, half * _flash_gdn_grad.D_HALF)
                        inverse = vexp(vsub(reference_g, g, mask=full), mask=full)
                        vstore(
                            self.cached_gamma,
                            (token % (_flash_gdn_grad.CHUNK_SIZE // 2))
                            * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                            + half * _flash_gdn_grad.D_HALF,
                            inverse,
                            column_valid,
                        )
                        ki_out = vmul(k, inverse, mask=full)
                        row_valid = vges(
                            vdups(token, dtypes.int32, mask=full),
                            block_start,
                            mask=column_valid,
                        )
                        row_valid_q_out = q_out
                        row_valid_k_out = k_out
                        forward = vexp(vsub(g, reference_g, mask=full), mask=full)
                        vstore(
                            self.cached_forward,
                            (token % (_flash_gdn_grad.CHUNK_SIZE // 2))
                            * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                            + half * _flash_gdn_grad.D_HALF,
                            forward,
                            row_valid,
                        )
                        q_out = vmul(q, forward, mask=full)
                        k_out = vmul(k, forward, mask=full)
                        k_out = vmul(k_out, vload_broadcast(beta, token), mask=full)
                        q_out = vselect(q_out, row_valid_q_out, cond_mask=row_valid)
                        k_out = vselect(k_out, row_valid_k_out, cond_mask=row_valid)
                        q_out = vselect(
                            q_out, column_valid_q_out, cond_mask=column_valid
                        )
                        k_out = vselect(
                            k_out, column_valid_k_out, cond_mask=column_valid
                        )
                        ki_out = vselect(
                            ki_out, column_valid_ki_out, cond_mask=column_valid
                        )
                    k_high = vcast(
                        k_out, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN
                    )
                    packed_mask, _ = update_mask(_flash_gdn_grad.D_HALF, elem_bits=16)
                    packed_value = vreinterpret(
                        vpack(vreinterpret_lanes(k_high, dtypes.uint32), dtypes.uint16),
                        dtypes.bfloat16,
                    )
                    vstore_strided(
                        key_exp,
                        row * 16 + half * 4 * key_exp.physical_layout.stride[0],
                        packed_value,
                        packed_mask,
                        block_stride=key_exp.physical_layout.stride[0] // 16,
                        repeat_stride=0,
                    )
            vmem_bar("vst_vld")

    @jit
    def _mask_matrices_batch(
        self,
        d_Aqk,
        d_lower,
        beta,
        token_start,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        d_output_matrix,
        d_inverse_matrix,
        d_inverse_unweighted,
        scale: dtypes.float32,
        row_kind: Constexpr[int] = 0,
        scalar_gamma=None,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            for row in range(self.operand_batch_rows):
                token = token_start + row
                output = zero
                inverse = zero
                if const_expr(row_kind == 1):
                    output_mask, _ = update_mask(token + 1, elem_bits=32)
                    inverse_mask, _ = update_mask(token, elem_bits=32)
                    aqk = vload(d_Aqk, row * _flash_gdn_grad.CHUNK_SIZE)
                    lower = vload(d_lower, row * _flash_gdn_grad.CHUNK_SIZE)
                    if const_expr(scalar_gamma is not None):
                        output_mask = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            valid,
                            mask=output_mask,
                        )
                        inverse_mask = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            valid,
                            mask=inverse_mask,
                        )
                        difference = vsub(
                            vload_broadcast(scalar_gamma, token),
                            vload(scalar_gamma, 0),
                            mask=output_mask,
                        )
                        difference = vselect(difference, zero, cond_mask=output_mask)
                        weight = vexp(difference, mask=full)
                        aqk = vmul(aqk, weight, mask=full)
                        lower = vmul(lower, weight, mask=full)
                    output = vselect(
                        vmuls(aqk, scale, mask=full), zero, cond_mask=output_mask
                    )
                    inverse = vselect(lower, zero, cond_mask=inverse_mask)
                elif const_expr(row_kind == 0):
                    row_valid = vlts(
                        vdups(token, dtypes.int32, mask=full), valid, mask=full
                    )
                    row_valid = vges(
                        vdups(token, dtypes.int32, mask=full),
                        block_start,
                        mask=row_valid,
                    )
                    row_valid = vlts(
                        vdups(token, dtypes.int32, mask=full), block_end, mask=row_valid
                    )
                    row_valid_output = output
                    row_valid_inverse = inverse
                    output_mask, _ = update_mask(token + 1, elem_bits=32)
                    inverse_mask, _ = update_mask(token, elem_bits=32)
                    output = vselect(
                        vmuls(
                            vload(d_Aqk, row * _flash_gdn_grad.CHUNK_SIZE),
                            scale,
                            mask=full,
                        ),
                        zero,
                        cond_mask=output_mask,
                    )
                    inverse = vselect(
                        vload(d_lower, row * _flash_gdn_grad.CHUNK_SIZE),
                        zero,
                        cond_mask=inverse_mask,
                    )
                    output = vselect(output, row_valid_output, cond_mask=row_valid)
                    inverse = vselect(inverse, row_valid_inverse, cond_mask=row_valid)
                packed_mask, _ = update_mask(_flash_gdn_grad.D_HALF, elem_bits=16)
                packed_value = vreinterpret(
                    vpack(
                        vreinterpret_lanes(
                            vcast(
                                output,
                                dtypes.bfloat16,
                                mask=full,
                                rounding=RoundingMode.RN,
                            ),
                            dtypes.uint32,
                        ),
                        dtypes.uint16,
                    ),
                    dtypes.bfloat16,
                )
                vstore_strided(
                    d_output_matrix,
                    row * 16,
                    packed_value,
                    packed_mask,
                    block_stride=d_output_matrix.physical_layout.stride[0] // 16,
                    repeat_stride=0,
                )
                packed_mask, _ = update_mask(_flash_gdn_grad.D_HALF, elem_bits=16)
                packed_value = vreinterpret(
                    vpack(
                        vreinterpret_lanes(
                            vcast(inverse, dtypes.bfloat16, mask=full),
                            dtypes.uint32,
                        ),
                        dtypes.uint16,
                    ),
                    dtypes.bfloat16,
                )
                vstore_strided(
                    d_inverse_unweighted,
                    row * 16,
                    packed_value,
                    packed_mask,
                    block_stride=d_inverse_unweighted.physical_layout.stride[0] // 16,
                    repeat_stride=0,
                )


class _StagedStageOneCausalResultVector(StageOneCausalResultVector):
    """根据 Cube 结果稳定累加块内 Q/K/G/beta 导数。"""

    def __init__(self, fp32: bool, shared: _StagedStageOneVector | None = None):
        self.direct_results = shared is not None and shared.direct_results
        self.staged_scalar = shared is not None and shared.staged_scalar
        self.compact_gate = shared.fp32_rows[6] if shared is not None else None
        self.fuse_base = shared is not None and shared.fuse_base
        self.causal_results = None if shared is None else shared.causal_results
        input_dtype = dtypes.float32 if fp32 else dtypes.bfloat16
        self.cached_inputs = (
            shared is not None and not fp32 and shared.cache_causal_inputs
        )
        self.result_batch_rows = (
            _flash_gdn_grad.CHUNK_SIZE // 2
            if self.direct_results and self.cached_inputs
            else _flash_gdn_grad.CAUSAL_BATCH_ROWS
        )
        self.head_batch_rows = shared.head_batch_rows
        self.cached_query, self.cached_key = shared.batch_bf16
        self.cached_gamma = shared.wy_diagonal_residual[0]
        self.cached_forward = shared.wy_diagonal_residual[1]
        self.batch_result = (not fp32) and (shared is not None)
        self.batch_float = shared.value_gradient
        self.batch_low = shared.value_output
        self.resident_gradients = self.batch_result and shared.batch_rows
        # causal 收尾时这两块 WY 临时区已经空闲，保留本 head 梯度供本 AIV 归并。
        self.resident_q = shared.batch_fp32[0]
        self.resident_k = shared.wy_diagonal_residual[1]
        self.resident_g = shared.batch_fp32[2]
        self.resident_beta = shared.batch_scalar
        self.beta_cache = (
            Buffer(
                MemLoc.UB, dtypes.float32, make_layout((_flash_gdn_grad.CHUNK_SIZE,))
            )
            if shared is None
            else shared.beta_tile
        )
        if shared is None:
            self.query = RingBuffer(
                MemLoc.UB,
                input_dtype,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.key = RingBuffer(
                MemLoc.UB,
                input_dtype,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.gamma = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.reference = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_query_exp = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_key_row_exp = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_key_col_output = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_key_col_inverse = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_beta_matrix = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_query = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_key = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_gate = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.d_beta = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1,)), depth=1
            )
            self.prior_d_query = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.prior_d_key = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.prior_d_gate = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((1, _flash_gdn_grad.SUPPORTED_HEAD_DIM)),
                depth=1,
            )
            self.prior_d_beta = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((1,)), depth=1
            )
        else:
            if fp32:
                self.query, self.key = shared.fp32_rows[13:15]
            else:
                self.query, self.key = shared.bf16_rows[:2]
            (
                self.gamma,
                self.reference,
                self.d_query_exp,
                self.d_key_row_exp,
                self.d_key_col_output,
                self.d_key_col_inverse,
                self.d_beta_matrix,
                self.prior_d_query,
                self.prior_d_key,
                self.prior_d_gate,
                self.d_query,
                self.d_key,
                self.d_gate,
            ) = shared.fp32_rows[:13]
            self.prior_d_beta, self.d_beta = shared.fp32_scalars

    @jit
    def _load_pair_norm(self, qs, ks, start, valid_rows, complete: Constexpr[bool]):
        rows = _ROWS_PER_VECTOR
        first = get_subblock_id() * rows
        scales = from_tensor(self.cached_gamma, layout=make_layout((2 * rows, 8)))
        sq = tile_slice(scales, (rows, 8), (0, 0))
        sk = tile_slice(scales, (rows, 8), (1, 0))
        live = max(0, min(rows, valid_rows - first))
        if const_expr(complete):
            mem_copy(
                sq[None, :1],
                _flash_gdn_grad._token_rows_tile(qs, start + first, rows, 1),
            )
            mem_copy(
                sk[None, :1],
                _flash_gdn_grad._token_rows_tile(ks, start + first, rows, 1),
            )
        elif live > 0:
            mem_copy(
                sq[:live, :1],
                _flash_gdn_grad._token_rows_tile(qs, start + first, rows, 1)[
                    :live, None
                ],
            )
            mem_copy(
                sk[:live, :1],
                _flash_gdn_grad._token_rows_tile(ks, start + first, rows, 1)[
                    :live, None
                ],
            )

    @jit
    def _normalized_rows(
        self,
        dq,
        dk,
        start,
        valid_rows,
        complete: Constexpr[bool],
        single: Constexpr[bool] = False,
    ):
        rows = _ROWS_PER_VECTOR
        first = get_subblock_id() * rows
        shape = (rows, _flash_gdn_grad.KEY_DIM)
        low = self.batch_low.next_write()
        scales = from_tensor(self.cached_gamma, layout=make_layout((2 * rows, 8)))
        sq = tile_slice(scales, (rows, 8), (0, 0))
        sk = tile_slice(scales, (rows, 8), (1, 0))
        oq = tile_slice(low, shape, (2, 0))
        ok = tile_slice(low, shape, (3, 0))
        base = self.batch_float.next_read()
        count = rows
        if const_expr(not complete):
            count = max(0, min(rows, valid_rows - first))
        with vf(mode="simd"):
            m = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            part, _ = update_mask(rows, elem_bits=32)
            vstore(
                self.compact_gate,
                rows - first,
                vdups(0.0, dtypes.float32, mask=part),
                part,
            )
            for row in range(count):
                token = first + row
                beta = vload_broadcast(self.beta_cache, token)
                o = row * _flash_gdn_grad.KEY_DIM
                gb = vdups(0.0, dtypes.float32, mask=one)
                gg = gb
                q0 = gb
                k0 = gb
                x0 = gb
                y0 = gb
                for h in range_constexpr(2):
                    j = o + h * _flash_gdn_grad.D_HALF
                    q = vcast(
                        vload_unpack(
                            self.cached_query, j, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=m,
                    )
                    k = vcast(
                        vload_unpack(
                            self.cached_key, j, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=m,
                    )
                    u = vload(self.causal_results[0], j)
                    v = vload(self.causal_results[1], j)
                    w = vload(self.causal_results[2], j)
                    t = vmul(v, beta, mask=m)
                    gb = vadd(gb, vreduce_sum(vmul(k, v, mask=m), mask=m), mask=one)
                    g = vsub(
                        vadd(
                            vmul(q, u, mask=m),
                            vmuls(vmul(k, t, mask=m), 2.0, mask=m),
                            mask=m,
                        ),
                        vmul(k, vadd(t, w, mask=m), mask=m),
                        mask=m,
                    )
                    gg = vadd(gg, vreduce_sum(g, mask=m), mask=one)
                    xx = _round_head_gradient(
                        vadd(
                            _round_head_gradient(
                                vadd(vload(base, 4096 + j), u, mask=m), m
                            ),
                            _round_head_gradient(vload(self.resident_q, j), m),
                            mask=m,
                        ),
                        m,
                    )
                    yy = _round_head_gradient(
                        vadd(
                            _round_head_gradient(
                                vadd(vload(base, j), vadd(t, w, mask=m), mask=m), m
                            ),
                            _round_head_gradient(vload(self.resident_g, j), m),
                            mask=m,
                        ),
                        m,
                    )
                    if const_expr(h == 0):
                        q0 = q
                        k0 = k
                        x0 = xx
                        y0 = yy
                    else:
                        for axis in range_constexpr(2):
                            if const_expr(axis == 0):
                                n0 = q0
                                n1 = q
                                z0 = x0
                                z1 = xx
                                scale = vload_broadcast(sq, row * 8)
                            else:
                                n0 = k0
                                n1 = k
                                z0 = y0
                                z1 = yy
                                scale = vload_broadcast(sk, row * 8)
                            dot = vdup(
                                vadd(
                                    vreduce_sum(vmul(n0, z0, mask=m), mask=m),
                                    vreduce_sum(vmul(n1, z1, mask=m), mask=m),
                                    mask=m,
                                ),
                                mask=m,
                            )
                            lo = vcast(
                                vmul(
                                    vsub(z0, vmul(n0, dot, mask=m), mask=m),
                                    scale,
                                    mask=m,
                                ),
                                dtypes.bfloat16,
                                mask=m,
                            )
                            hi = vcast(
                                vmul(
                                    vsub(z1, vmul(n1, dot, mask=m), mask=m),
                                    scale,
                                    mask=m,
                                ),
                                dtypes.bfloat16,
                                mask=m,
                            )
                            if const_expr(axis == 0):
                                vstore_pack(oq, o, lo, m, pack_mode=PackMode.B32_TO_B16)
                                vstore_pack(oq, j, hi, m, pack_mode=PackMode.B32_TO_B16)
                            else:
                                vstore_pack(ok, o, lo, m, pack_mode=PackMode.B32_TO_B16)
                                vstore_pack(ok, j, hi, m, pack_mode=PackMode.B32_TO_B16)
                vstore_first(self.resident_beta, row, gb)
                vstore_first(self.compact_gate, token, gg)
            vmem_bar("vst_vld")
        live = max(0, min(rows, valid_rows - first))
        if const_expr(complete):
            mem_copy(
                _flash_gdn_grad._token_rows_tile(
                    dq, start + first, rows, _flash_gdn_grad.KEY_DIM
                ),
                oq,
            )
            mem_copy(
                _flash_gdn_grad._token_rows_tile(
                    dk, start + first, rows, _flash_gdn_grad.KEY_DIM
                ),
                ok,
            )
        elif live > 0:
            mem_copy(
                _flash_gdn_grad._token_rows_tile(
                    dq, start + first, rows, _flash_gdn_grad.KEY_DIM
                )[:live, None],
                oq[:live, None],
            )
            mem_copy(
                _flash_gdn_grad._token_rows_tile(
                    dk, start + first, rows, _flash_gdn_grad.KEY_DIM
                )[:live, None],
                ok[:live, None],
            )

    @jit
    def _process_chunk_resident(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_query_exp,
        gm_d_key_row_exp,
        gm_d_key_col_output,
        gm_d_key_col_inverse,
        gm_d_beta_matrix,
        gm_d_query,
        gm_d_key,
        gm_d_gate,
        gm_d_beta,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        midpoint: dtypes.int64 = 0,
        retain_head: dtypes.int64 = 0,
        keep_beta: dtypes.int64 = 0,
        compact_gate: dtypes.int64 = 0,
        row_path: dtypes.int64 = 0,
    ):
        direct_q = self.causal_results[0]
        direct_k = self.causal_results[2]
        direct_beta = self.causal_results[1]
        if row_path:
            if retain_head == 1:
                self._combine_batch(
                    self.cached_query,
                    self.cached_key,
                    self.cached_gamma,
                    self.cached_gamma,
                    direct_q,
                    direct_beta,
                    direct_k,
                    direct_k,
                    direct_beta,
                    self.resident_q,
                    self.resident_g,
                    self.cached_gamma,
                    self.resident_beta,
                    self.resident_q,
                    self.resident_g,
                    self.cached_gamma,
                    self.resident_beta,
                    get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2),
                    valid,
                    block_start,
                    block_end,
                    1,
                    base=self.batch_float.next_read(),
                )
            else:
                self._combine_batch(
                    self.cached_query,
                    self.cached_key,
                    self.cached_gamma,
                    self.cached_gamma,
                    direct_q,
                    direct_beta,
                    direct_k,
                    direct_k,
                    direct_beta,
                    self.second_q,
                    self.second_k,
                    self.cached_gamma,
                    self.resident_beta,
                    self.second_q,
                    self.second_k,
                    self.cached_gamma,
                    self.resident_beta,
                    get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2),
                    valid,
                    block_start,
                    block_end,
                    1,
                    base=self.batch_float.next_read(),
                )
        else:
            self._combine_batch(
                self.cached_query,
                self.cached_key,
                self.cached_gamma,
                self.cached_gamma,
                direct_q,
                direct_beta,
                direct_k,
                direct_k,
                direct_beta,
                self.resident_q,
                self.resident_k,
                self.resident_g,
                self.resident_beta,
                self.resident_q,
                self.resident_k,
                self.resident_g,
                self.resident_beta,
                get_subblock_id() * (_flash_gdn_grad.CHUNK_SIZE // 2),
                valid,
                block_start,
                block_end,
                1,
            )
        if block_end == valid or (
            const_expr(self.staged_scalar) and block_end == _flash_gdn_grad.CHUNK_SIZE
        ):
            half_shape = (
                _flash_gdn_grad.CHUNK_SIZE // 2,
                _flash_gdn_grad.SUPPORTED_HEAD_DIM,
            )
            half_tile = chunk * 2 + get_subblock_id()
            if not retain_head:
                mem_copy(
                    tile_slice(gm_d_query, half_shape, (half_tile, 0)), self.resident_q
                )
                mem_copy(
                    tile_slice(gm_d_key, half_shape, (half_tile, 0)), self.resident_k
                )
            if compact_gate:
                if not row_path:
                    self._publish_compact_gate(gm_d_gate, chunk)
            else:
                mem_copy(
                    tile_slice(gm_d_gate, half_shape, (half_tile, 0)), self.resident_g
                )
            if not keep_beta:
                mem_copy(
                    tile_slice(
                        gm_d_beta, (_flash_gdn_grad.CHUNK_SIZE // 2,), (half_tile,)
                    ),
                    self.resident_beta,
                )

    @jit
    def _publish_compact_gate(self, destination, chunk):
        rows = _flash_gdn_grad.CHUNK_SIZE // 2
        features = _flash_gdn_grad.SUPPORTED_HEAD_DIM
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            for half in range_constexpr(2):
                for row in range(rows):
                    value = vload(
                        self.resident_g, row * features + half * _flash_gdn_grad.D_HALF
                    )
                    vstore_first(
                        self.compact_gate,
                        half * rows + row,
                        vreduce_sum(value, mask=full),
                    )
            vmem_bar("vst_vld")
        for half in range_constexpr(2):
            mem_copy(
                tile_slice(
                    destination,
                    (1, rows),
                    (chunk * _flash_gdn_grad.CHUNK_SIZE, half * 2 + get_subblock_id()),
                ),
                tile_slice(self.compact_gate, (1, rows), (0, half)),
            )

    @jit
    def process_chunk(
        self,
        gm_query,
        gm_key,
        gm_gamma,
        gm_d_query_exp,
        gm_d_key_row_exp,
        gm_d_key_col_output,
        gm_d_key_col_inverse,
        gm_d_beta_matrix,
        gm_d_query,
        gm_d_key,
        gm_d_gate,
        gm_d_beta,
        chunk,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        midpoint: dtypes.int64 = 0,
        retain_head: dtypes.int64 = 0,
        keep_beta: dtypes.int64 = 0,
        compact_gate: dtypes.int64 = 0,
        row_path: dtypes.int64 = 0,
    ):
        self._process_chunk_resident(
            gm_query,
            gm_key,
            gm_gamma,
            gm_d_query_exp,
            gm_d_key_row_exp,
            gm_d_key_col_output,
            gm_d_key_col_inverse,
            gm_d_beta_matrix,
            gm_d_query,
            gm_d_key,
            gm_d_gate,
            gm_d_beta,
            chunk,
            valid,
            block_start,
            block_end,
            midpoint,
            retain_head,
            keep_beta,
            compact_gate,
            row_path,
        )

    @jit
    def _combine_batch(
        self,
        query,
        key,
        gamma,
        reference,
        d_query_exp,
        d_key_row_exp,
        d_key_col_output,
        d_key_col_inverse,
        d_beta_matrix,
        prior_d_query,
        prior_d_key,
        prior_d_gate,
        prior_d_beta,
        d_query,
        d_key,
        d_gate,
        d_beta,
        token_start,
        valid,
        block_start: dtypes.int32,
        block_end: dtypes.int32,
        row_kind: Constexpr[int] = 0,
        base=None,
    ):
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            one, _ = update_mask(1, elem_bits=32)
            if const_expr(base is not None):
                part, _ = update_mask(self.result_batch_rows, elem_bits=32)
                vstore(
                    self.compact_gate,
                    self.result_batch_rows - token_start,
                    vdups(0.0, dtypes.float32, mask=part),
                    part,
                )
            for row in range(self.result_batch_rows):
                token = token_start + row
                gate_total = vdups(0.0, dtypes.float32, mask=one)
                beta_total = vdups(0.0, dtypes.float32, mask=one)
                for half in range(2):
                    offset = (
                        row * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                        + half * _flash_gdn_grad.D_HALF
                    )
                    if const_expr(query.dtype == dtypes.float32):
                        q = vload(query, offset)
                        k = vload(key, offset)
                    else:
                        q = vcast(
                            vload_unpack(
                                query, offset, unpack_mode=UnpackMode.B16_TO_B32
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                        k = vcast(
                            vload_unpack(
                                key, offset, unpack_mode=UnpackMode.B16_TO_B32
                            ),
                            dtypes.float32,
                            mask=full,
                        )
                    g = vload(gamma, offset)
                    q_grad = vdups(0.0, dtypes.float32, mask=full)
                    k_row_grad = vdups(0.0, dtypes.float32, mask=full)
                    beta_term = vdups(0.0, dtypes.float32, mask=full)
                    if const_expr(row_kind == 1):
                        q_grad = vload(d_query_exp, offset)
                        k_row_grad = vmul(
                            vload(d_key_row_exp, offset),
                            vload_broadcast(self.beta_cache, token),
                            mask=full,
                        )
                        beta_term = vmul(k, vload(d_beta_matrix, offset), mask=full)
                    elif const_expr(row_kind == 0):
                        row_valid = vlts(
                            vdups(block_start, dtypes.int32, mask=full),
                            valid,
                            mask=full,
                        )
                        row_valid = vges(
                            vdups(token, dtypes.int32, mask=full),
                            block_start,
                            mask=row_valid,
                        )
                        row_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            block_end,
                            mask=row_valid,
                        )
                        row_valid = vlts(
                            vdups(token, dtypes.int32, mask=full), valid, mask=row_valid
                        )
                        row_valid_q_grad = q_grad
                        row_valid_k_row_grad = k_row_grad
                        row_valid_beta_term = beta_term
                        forward = vload(
                            self.cached_forward,
                            (token % (_flash_gdn_grad.CHUNK_SIZE // 2))
                            * _flash_gdn_grad.SUPPORTED_HEAD_DIM
                            + half * _flash_gdn_grad.D_HALF,
                        )
                        q_grad = vmul(forward, vload(d_query_exp, offset), mask=full)
                        k_row_grad = vmul(
                            forward, vload(d_key_row_exp, offset), mask=full
                        )
                        k_row_grad = vmul(
                            k_row_grad,
                            vload_broadcast(self.beta_cache, token),
                            mask=full,
                        )
                        beta_term = vmul(
                            vmul(forward, k, mask=full),
                            vload(d_beta_matrix, offset),
                            mask=full,
                        )
                        q_grad = vselect(q_grad, row_valid_q_grad, cond_mask=row_valid)
                        k_row_grad = vselect(
                            k_row_grad, row_valid_k_row_grad, cond_mask=row_valid
                        )
                        beta_term = vselect(
                            beta_term, row_valid_beta_term, cond_mask=row_valid
                        )
                    k_col_grad = vdups(0.0, dtypes.float32, mask=full)
                    if const_expr(row_kind != 0):
                        k_col_grad = vload(d_key_col_output, offset)
                    else:
                        column_valid = vlts(
                            vdups(block_start, dtypes.int32, mask=full),
                            valid,
                            mask=full,
                        )
                        column_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            block_end,
                            mask=column_valid,
                        )
                        column_valid = vlts(
                            vdups(token, dtypes.int32, mask=full),
                            valid,
                            mask=column_valid,
                        )
                        column_valid_k_col_grad = k_col_grad
                        inverse = g
                        column_sum = vload(d_key_col_output, offset)
                        k_col_grad = vmul(inverse, column_sum, mask=full)
                        k_col_grad = vselect(
                            k_col_grad, column_valid_k_col_grad, cond_mask=column_valid
                        )
                    k_grad = vadd(k_row_grad, k_col_grad, mask=full)
                    # 与 DirectCausalDelta 的 FP32 顺序一致，先加两倍行项，再扣除完整 dK 项。
                    g_grad = vsub(
                        vadd(
                            vmul(q, q_grad, mask=full),
                            vmuls(vmul(k, k_row_grad, mask=full), 2.0, mask=full),
                            mask=full,
                        ),
                        vmul(k, k_grad, mask=full),
                        mask=full,
                    )
                    beta_total = vadd(
                        beta_total, vreduce_sum(beta_term, mask=full), mask=one
                    )
                    if const_expr(base is not None):
                        q_grad = vadd(vload(base, 4096 + offset), q_grad, mask=full)
                        k_grad = vadd(vload(base, offset), k_grad, mask=full)
                    vstore(d_query, offset, q_grad, full)
                    vstore(d_key, offset, k_grad, full)
                    if const_expr(base is not None):
                        gate_total = vadd(
                            gate_total, vreduce_sum(g_grad, mask=full), mask=one
                        )
                    else:
                        vstore(d_gate, offset, g_grad, full)
                if const_expr(base is not None):
                    vstore_first(self.compact_gate, token, gate_total)
                vstore_first(d_beta, row, beta_total)
            vmem_bar("vst_vld")
