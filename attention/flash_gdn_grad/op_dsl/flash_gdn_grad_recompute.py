# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""按前向的舍入边界重建缓存，共用反向 metadata 和任务分配。

Persistent 按序列和 Q/K 头分核。Staged 对适合逐头递推的单序列直接重建，
其它形状先并行重建独立缓存，再按值维分片递推。重算和反向共用一个 kernel。
W、U 均按 BF16 舍入，状态按 FP32 递推。逐头路径在片上消费 U，分阶段路径将 U 写入 GM。
逐头路径将下一块 QK 插入当前块的状态递推，分阶段路径在独立重建阶段计算 Aqk。
历史状态按反向入口的要求存储，Staged 为 BF16，Persistent 为 FP32。
"""

from cannbotdsl import (
    Constexpr,
    MemLoc,
    PIPE,
    RoundingMode,
    dtypes,
    from_tensor,
    make_layout,
)
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang import vf
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import cube_fill_l1_zero, copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    create_mask,
    varange,
    vgather,
    update_mask,
    vabs,
    vadd,
    vadds,
    vcast,
    vdiv,
    vdups,
    vexp,
    vload,
    vload_broadcast,
    vload_unpack,
    vlog,
    vmaxs,
    vmem_bar,
    vmul,
    vmuls,
    vpack,
    vreinterpret,
    vreinterpret_lanes,
    vstore,
    vstore_first,
    vstore_pack,
    vstore_strided,
    vsub,
)
from cannbotdsl.ops.reg import vselect as vselect_raw
from cannbotdsl.ops.sync import (
    cube_sync_all,
    cube_sync_pipe,
    vec_sync_all,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.tensor import tile_slice
from cannbotdsl.ring_buffer import RingBuffer

if __package__:
    from . import flash_gdn_grad as grad
else:
    import flash_gdn_grad as grad

# 跨核传输使用配对的单槽通道，同核暂存使用普通 Buffer；每个 chunk 在递推前消费其操作数。
C, D, HALF = 64, 128, 64
_GATE_BATCH = 8
_GATE_PITCH = 8  # FP32 前缀按 32 字节对齐，批量块数不超过该行跨度。
CHUNK_SIZE, SUPPORTED_HEAD_DIM, D_HALF = C, D, HALF
_ROWS_PER_VECTOR = C // 2
# Cube 读取原始 K，Vector 将加权后的 X 和 Y 打包为两个列面板。
OPERAND_PLANES = 2


def _activate_gate(
    raw_gate, offset, negative_exp_a, dt_bias, bound, gate_mode, lane_mask
):
    if const_expr(raw_gate.dtype == dtypes.float32):
        gate_value = vload(raw_gate, offset)
    else:
        gate_value = vcast(
            vload_unpack(raw_gate, offset, unpack_mode=UnpackMode.B16_TO_B32),
            dtypes.float32,
            mask=lane_mask,
        )
    gate = gate_value
    if const_expr(gate_mode != 0):
        biased_gate = vadd(gate_value, dt_bias, mask=lane_mask)
        if const_expr(gate_mode == 2):
            logit = vmul(negative_exp_a, biased_gate, mask=lane_mask)
            # 与保存缓存的 FP32 激活边界一致：先舍入 sigmoid，再乘边界系数。
            sigmoid = vdiv(
                vdups(1.0, dtypes.float32, mask=lane_mask),
                vadds(vexp(logit, mask=lane_mask), 1.0, mask=lane_mask),
                mask=lane_mask,
            )
            gate = vmuls(sigmoid, bound, mask=lane_mask)
        else:
            softplus_tail = vlog(
                vadds(
                    vexp(
                        vmuls(
                            vabs(biased_gate, mask=lane_mask),
                            -1.0,
                            mask=lane_mask,
                        ),
                        mask=lane_mask,
                    ),
                    1.0,
                    mask=lane_mask,
                ),
                mask=lane_mask,
            )
            softplus = vadd(
                vmaxs(biased_gate, 0.0, mask=lane_mask),
                softplus_tail,
                mask=lane_mask,
            )
            gate = vmul(negative_exp_a, softplus, mask=lane_mask)
    return gate


def _accumulate_gate(prefix, prefix_low, gate, lane_mask):
    # 顺序累积 FP32 高低两部分，保留每步舍入残差。
    summed = vadd(prefix, gate, mask=lane_mask)
    carried = vsub(summed, prefix, mask=lane_mask)
    roundoff = vadd(
        vsub(prefix, vsub(summed, carried, mask=lane_mask), mask=lane_mask),
        vsub(gate, carried, mask=lane_mask),
        mask=lane_mask,
    )
    tail = vadd(prefix_low, roundoff, mask=lane_mask)
    next_prefix = vadd(summed, tail, mask=lane_mask)
    prefix_low = vsub(tail, vsub(next_prefix, summed, mask=lane_mask), mask=lane_mask)
    prefix = next_prefix
    return prefix, prefix_low


def cast_and_pack_bf16(value, lane_mask):
    value_bf16 = vcast(value, dtypes.bfloat16, mask=lane_mask)
    packed_value = vpack(vreinterpret_lanes(value_bf16, dtypes.uint32), dtypes.uint16)
    return vreinterpret(packed_value, dtypes.bfloat16)


def _store_state_snapshot(state_nz, snapshot, row, value, lane_mask, low_mask):
    # 同一次 BF16 舍入同时供分阶段状态历史和 Cube 的 NZ 面板使用。
    low = vcast(value, dtypes.bfloat16, mask=lane_mask)
    if const_expr(snapshot is not None):
        vstore_pack(
            snapshot,
            row * HALF,
            low,
            lane_mask,
            pack_mode=PackMode.B32_TO_B16,
        )
    state_bf16 = vreinterpret(
        vpack(vreinterpret_lanes(low, dtypes.uint32), dtypes.uint16),
        dtypes.bfloat16,
    )
    vstore_strided(
        state_nz,
        row * 16,
        state_bf16,
        low_mask,
        block_stride=state_nz.physical_layout.stride[0] // 16,
    )


@jit
def load_sequence_tile(
    dst, src, tile_idx, column_idx, sequence_length, has_tail, cache_policy=0
):
    """加载一个 ND tile，显式清零部分序列中的无效行。"""
    rows, cols = dst.shape
    source_tile = tile_slice(src, (rows, cols), (tile_idx, column_idx))
    if const_expr(has_tail):
        first_row = tile_idx * rows
        if first_row + rows <= sequence_length:
            mem_copy(dst, source_tile, options=copy_options(l2_cache_ctl=cache_policy))
        else:
            with vf(mode="simd"):
                for offset in range(0, rows * cols, D_HALF):
                    lane_mask, _ = update_mask(rows * cols - offset, elem_bits=32)
                    zero_fp32 = vdups(0.0, dtypes.float32, mask=lane_mask)
                    if const_expr(dst.dtype == dtypes.float32):
                        vstore(dst, offset, zero_fp32, lane_mask)
                    else:
                        zero_bf16 = vcast(zero_fp32, dtypes.bfloat16, mask=lane_mask)
                        vstore_pack(
                            dst,
                            offset,
                            zero_bf16,
                            lane_mask,
                            pack_mode=PackMode.B32_TO_B16,
                        )
            if first_row < sequence_length:
                valid_rows = sequence_length - first_row
                mem_copy(
                    dst[:valid_rows, None],
                    source_tile[:valid_rows, None],
                    options=copy_options(l2_cache_ctl=cache_policy),
                )
    else:
        mem_copy(dst, source_tile, options=copy_options(l2_cache_ctl=cache_policy))


@jit
def _zero_fp32(tensor, elements: Constexpr[int]):
    with vf(mode="simd"):
        mask, _ = update_mask(HALF, elem_bits=32)
        zero = vdups(0.0, dtypes.float32, mask=mask)
        for offset in range(0, elements, HALF):
            vstore(tensor, offset, zero, mask)


@jit
def _clear_padded_caches(
    w, u, v_new, gamma, batch, head, length, capacity, part, low=None, high=None
):
    """反向 chunk 消费前，发布确定的 padding 值。"""
    if const_expr(low is None):
        low = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((C, HALF)))
        high = Buffer(MemLoc.UB, dtypes.float32, make_layout((C, 1)))
    with vf(mode="simd"):
        mask, _ = update_mask(HALF, elem_bits=32)
        zero = vdups(0.0, dtypes.float32, mask=mask)
        zero_low = vcast(zero, dtypes.bfloat16, mask=mask)
        vstore(high, 0, zero, mask)
        for offset in range(0, C * HALF, HALF):
            vstore_pack(low, offset, zero_low, mask, pack_mode=PackMode.B32_TO_B16)
    for start in range(length, capacity, C):
        rows = min(C, capacity - start)
        for destination in (w, u, v_new):
            window = destination[batch, head, start : start + rows, None]
            mem_copy(tile_slice(window, (C, HALF), (0, part)), low[:rows, None])
        if part == 0:
            window = gamma[batch, head, start : start + rows, None]
            mem_copy(
                tile_slice(window, (C, 1), (0, 0)),
                high[:rows, :1],
            )


# 这里使用前向有效 Q/K 和已激活的 beta。
class _Preprocess:
    def __init__(self, part, gate_dtype, beta_dtype, operands, split_rows=False):
        # 逐头模式下每个 AIV 处理连续的 32 行，分阶段模式下每个 AIV 处理 64 列。
        self.split_rows = split_rows
        input_shape = (_ROWS_PER_VECTOR, D) if split_rows else (C, HALF)
        xy_shape = (
            (_ROWS_PER_VECTOR, OPERAND_PLANES * D)
            if split_rows
            else (OPERAND_PLANES * C, HALF)
        )
        self.subblock_idx = part
        self.ub_g_raw = Buffer(MemLoc.UB, gate_dtype, make_layout((1, C)))
        self.ub_gate_delta = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, C)))
        self.ub_v_raw = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout(input_shape))
        self.ub_k_norm = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout(input_shape))
        self.ub_k_odd = None
        self.ub_v_odd = None
        self.ub_beta_odd = None
        self.ub_beta_raw = Buffer(MemLoc.UB, beta_dtype, make_layout((C, 1)))
        self.ub_beta = Buffer(MemLoc.UB, dtypes.float32, make_layout((C, 1)))
        self.ub_dt_bias = Buffer(MemLoc.UB, dtypes.float32, make_layout((HALF,)))
        self.ub_neg_exp_a = Buffer(MemLoc.UB, dtypes.float32, make_layout((1,)))
        # 每个 token 仅存一个标量前缀，按需广播至特征维。
        self.ub_g_cumsum = Buffer(MemLoc.UB, dtypes.float32, make_layout((C, 1)))
        self.ub_recurrent_operands_nz = Buffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout(xy_shape),
            data_format="nz",
            physical_layout=make_layout(
                (xy_shape[1] // 16, xy_shape[0] // 16, 16, 16),
                stride=(xy_shape[0] * 16 + 16, 256, 16, 1),
            ),
        )
        self.l1_recurrent_operands = operands
        self.xy_l1 = None
        self.has_tail = True
        self.sequence_length = None
        self.has_dt_bias = None
        self.use_gate_in_kernel = None
        self.has_lower_bound = None
        self.batch_raw = Buffer(MemLoc.UB, gate_dtype, make_layout((_GATE_BATCH, C)))
        self.batch_delta = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((_GATE_BATCH, C))
        )
        self.batch_prefix = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((C, _GATE_PITCH))
        )

    @jit
    def prepare(self, k, v, g, beta, chunk, bound):
        index = chunk * 2 + self.subblock_idx if const_expr(self.split_rows) else chunk
        part = 0 if const_expr(self.split_rows) else self.subblock_idx
        load_sequence_tile(
            self.ub_k_norm, k, index, part, self.sequence_length, True, 4
        )
        load_sequence_tile(self.ub_v_raw, v, index, part, self.sequence_length, True, 4)
        grad._load_scalar_gate(
            self.ub_g_raw,
            g,
            chunk * CHUNK_SIZE,
            min(CHUNK_SIZE, self.sequence_length - chunk * CHUNK_SIZE),
            CHUNK_SIZE,
            D_HALF,
            broadcast=False,
        )
        load_sequence_tile(
            self.ub_beta_raw, beta, chunk, 0, self.sequence_length, True, 4
        )
        vec_sync_notify(PIPE.MTE2, PIPE.V, 3)
        self.activate_gate_and_beta(bound, chunk)

    @jit
    def pack_chunk_inputs(
        self,
        key,
        value,
        gate,
        beta,
        gamma_out,
        chunk,
        rows,
        full_chunks,
        bound,
        prefetched: Constexpr[bool] = False,
    ):
        gate_slot = chunk % _GATE_BATCH
        if chunk < full_chunks:
            if const_expr(not prefetched):
                count = min(_GATE_BATCH, full_chunks - chunk)
                self.prepare_group(gate, chunk, 1, bound, count)
            self.prepare_group_item(
                key, value, beta, chunk, gate_slot, False, prefetched
            )
        else:
            # 短尾不预取。若与完整块同组，前缀已算好；独占一组时仍走单块路径。
            vec_sync_all()
            if gate_slot != 0:
                self.prepare_group_item(key, value, beta, chunk, gate_slot, True)
            else:
                self.prepare(key, value, gate, beta, chunk, bound)
        if self.subblock_idx == 0:
            mem_copy(
                tile_slice(gamma_out, (C, 1), (chunk, 0))[:rows, None],
                self.ub_g_cumsum[:rows, :1],
                options=copy_options(l2_cache_ctl=4),
            )
        # 下一次状态更新仍需上一块的 gamma_ub。这里只重用前缀和门控权重槽。
        self.prepare_recurrent_operands(chunk)
        # 偶数块和随后的奇数块打包完后，两页才能一起复用。短尾入口单独排空。
        if chunk % 2 != 0:
            vec_sync_notify(PIPE.V, PIPE.MTE2, 6)
            vec_sync_wait(PIPE.V, PIPE.MTE2, 6)

    @jit
    def read_gate_rows(self, g, chunk, stride, count):
        # 这里只搬当前核负责的同一头的完整块。按头递推的步长为 1，
        # 独立重建的步长为核数。pitch 保留原始布局中相邻 token 的地址差。
        pitch = g.physical_layout.stride[-2]
        scalars = from_tensor(
            g, layout=make_layout((g.shape[-2], 1), stride=(pitch, 1))
        )
        window = scalars[chunk * C : (chunk + (count - 1) * stride + 1) * C, None]
        matrix = from_tensor(
            window,
            layout=make_layout((count, C), stride=(stride * C * pitch, pitch)),
        )
        mem_copy(
            self.batch_raw[:count, None], matrix, options=copy_options(engine="nddma")
        )

    @jit
    def prepare_group(
        self, g, chunk, stride, bound, count, prefetched: Constexpr[bool] = False
    ):
        if const_expr(not prefetched):
            self.read_gate_rows(g, chunk, stride, count)
        # 分阶段分支只传整组。逐头分支若有空位，将同一头的末尾有效门控一并扫描。
        active = count
        if count < _GATE_BATCH and self.sequence_length % C != 0:
            tail = self.sequence_length % C
            grad._load_scalar_gate(
                self.batch_raw[count : count + 1, None],
                g,
                self.sequence_length - tail,
                tail,
                C,
                D_HALF,
                broadcast=False,
            )
            active = count + 1
        vec_sync_notify(PIPE.MTE2, PIPE.V, 3)
        vec_sync_wait(PIPE.MTE2, PIPE.V, 3)
        if self.use_gate_in_kernel != 0:
            if self.has_lower_bound != 0:
                self._group_bias(bound, 2, active)
            else:
                self._group_bias(bound, 1, active)
        else:
            self._group_activate(bound, 0, False, active)
        self._group_scan(active)

    @jit
    def _group_bias(self, bound, gate_mode, count):
        if self.has_dt_bias:
            self._group_activate(bound, gate_mode, True, count)
        else:
            self._group_activate(bound, gate_mode, False, count)

    @jit
    def _group_activate(self, bound, gate_mode, has_dt_bias, count):
        raw_gate = self.batch_raw
        with vf(mode="simd"):
            lane_mask, _ = update_mask(C, elem_bits=32)
            negative_exp_a = vdups(0.0, dtypes.float32, mask=lane_mask)
            dt_bias = vdups(0.0, dtypes.float32, mask=lane_mask)
            if const_expr(gate_mode != 0):
                negative_exp_a = vload_broadcast(self.ub_neg_exp_a, 0)
                if const_expr(has_dt_bias):
                    dt_bias = vload(self.ub_dt_bias, 0)
            for slot in dsl_range(0, count, 1):
                gate = _activate_gate(
                    raw_gate,
                    slot * C,
                    negative_exp_a,
                    dt_bias,
                    bound,
                    gate_mode,
                    lane_mask,
                )
                vstore(self.batch_delta, slot * C, gate, lane_mask)

    @jit
    def _group_scan(self, count):
        # 每个 lane 对应一个独立块，以 [token, slot] 布局保存结果。
        # 只并行不同块，同一块内的补偿求和顺序与单块路径相同。
        with vf(mode="simd"):
            lane_mask, _ = update_mask(count, elem_bits=32)
            prefix = vdups(0.0, dtypes.float32, mask=lane_mask)
            prefix_low = vdups(0.0, dtypes.float32, mask=lane_mask)
            base_index = vmuls(varange(0, dtypes.uint32), C, mask=lane_mask)
            for row in dsl_range(0, C, 1):
                index = vadds(base_index, row, mask=lane_mask)
                gate = vgather(self.batch_delta, index, mask=lane_mask)
                prefix, prefix_low = _accumulate_gate(
                    prefix, prefix_low, gate, lane_mask
                )
                vstore(self.batch_prefix, row * _GATE_PITCH, prefix, lane_mask)

    @jit
    def load_operands(
        self,
        k,
        v,
        beta,
        chunk,
        tail: Constexpr[bool] = False,
        odd: Constexpr[bool] = False,
    ):
        index = chunk * 2 + self.subblock_idx if const_expr(self.split_rows) else chunk
        part = 0 if const_expr(self.split_rows) else self.subblock_idx
        # 短尾和分阶段任务只用原页。逐头路径额外为完整奇数块保留一页。
        raw_beta = self.ub_beta_odd if const_expr(odd) else self.ub_beta_raw
        raw_v = self.ub_v_odd if const_expr(odd) else self.ub_v_raw
        raw_k = self.ub_k_odd if const_expr(odd) else self.ub_k_norm
        load_sequence_tile(raw_k, k, index, part, self.sequence_length, tail, 0)
        load_sequence_tile(raw_v, v, index, part, self.sequence_length, tail, 4)
        load_sequence_tile(raw_beta, beta, chunk, 0, self.sequence_length, tail, 4)

    @jit
    def prepare_group_item(
        self,
        k,
        v,
        beta,
        chunk,
        slot,
        tail: Constexpr[bool] = False,
        prefetched: Constexpr[bool] = False,
    ):
        if const_expr(not prefetched):
            self.load_operands(k, v, beta, chunk, tail)
            vec_sync_notify(PIPE.MTE2, PIPE.V, 3)
        vec_sync_wait(PIPE.MTE2, PIPE.V, 3)
        valid_rows = C
        if const_expr(tail):
            valid_rows = self.sequence_length - chunk * C
        if const_expr(self.ub_beta_odd is None or tail):
            self.activate_item(self.ub_beta_raw, valid_rows, slot, tail)
        else:
            if chunk % 2 == 0:
                self.activate_item(self.ub_beta_raw, valid_rows, slot, tail)
            else:
                self.activate_item(self.ub_beta_odd, valid_rows, slot, tail)

    @jit
    def activate_item(self, raw_beta, valid_rows, slot, tail: Constexpr[bool]):
        with vf(mode="simd"):
            beta_mask, _ = update_mask(C, elem_bits=32)
            index = vmuls(varange(0, dtypes.uint32), _GATE_PITCH, mask=beta_mask)
            index = vadds(index, slot, mask=beta_mask)
            prefix = vgather(self.batch_prefix, index, mask=beta_mask)
            if const_expr(tail):
                # 无效行必须重复最后一个有效前缀，不能让补零的门控参与其后计算。
                last = vload_broadcast(
                    self.batch_prefix, (valid_rows - 1) * _GATE_PITCH + slot
                )
                valid, _ = update_mask(valid_rows, elem_bits=32)
                prefix = vselect_raw(prefix, last, cond_mask=valid)
            vstore(self.ub_g_cumsum, 0, prefix, beta_mask)
            if const_expr(raw_beta.dtype == dtypes.float32):
                beta_value = vload(raw_beta, 0)
            else:
                beta_value = vcast(
                    vload_unpack(raw_beta, 0, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=beta_mask,
                )
            # 原始 beta 与激活值保持公开精度；加权 Cube 操作数只舍入一次为 BF16，与前向一致。
            vstore(self.ub_beta, 0, beta_value, beta_mask)

    @jit
    def load_head(self, a_log, dt_bias, value_head_idx):
        # 这些普通 UB Buffer 贯穿前面的 gate/操作数 VF；无归属的 staged 任务可不经 Cube 交接直接进入下一 head。
        # MTE2 覆盖 A_log/bias 前，必须先结束原读取。
        vec_sync_all()
        mem_copy(self.ub_neg_exp_a, tile_slice(a_log, (1,), (value_head_idx,)))
        if self.has_dt_bias:
            grad._load_scalar_gate(
                self.ub_dt_bias.view(1, D_HALF), dt_bias, value_head_idx, 1, 1, D_HALF
            )
        # 首次 VF 消费前，A_log 和 bias 必须都已就绪。
        vec_sync_all()
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            exp_a = vexp(vload_broadcast(self.ub_neg_exp_a, 0), mask=lane_mask)
            vstore_first(self.ub_neg_exp_a, 0, vmuls(exp_a, -1.0, mask=lane_mask))

    @jit
    def activate_gate_and_beta(self, bound, chunk_idx):
        vec_sync_wait(PIPE.MTE2, PIPE.V, 3)
        valid_rows = CHUNK_SIZE
        if const_expr(self.has_tail):
            valid_rows = self.sequence_length - chunk_idx * CHUNK_SIZE
            if valid_rows > CHUNK_SIZE:
                valid_rows = CHUNK_SIZE
        if self.use_gate_in_kernel != 0:
            if self.has_lower_bound != 0:
                self._vf_select_dt_bias_mode(bound, valid_rows, 2)
            else:
                self._vf_select_dt_bias_mode(bound, valid_rows, 1)
        else:
            self._vf_activate_gate_beta(bound, valid_rows, 0, False)

    @jit
    def _vf_select_dt_bias_mode(self, bound, valid_rows, gate_mode):
        if self.has_dt_bias:
            self._vf_activate_gate_beta(bound, valid_rows, gate_mode, True)
        else:
            self._vf_activate_gate_beta(bound, valid_rows, gate_mode, False)

    @jit
    def _vf_activate_gate_beta(self, bound, valid_rows, gate_mode, has_dt_bias):
        # 每个 chunk 重置 gate 前缀和，prefix_low 保存 FP32 加法残差。raw_beta 已是有效值。
        raw_gate = self.ub_g_raw
        raw_beta = self.ub_beta_raw
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            beta_mask, _ = update_mask(CHUNK_SIZE, elem_bits=32)
            negative_exp_a = vdups(0.0, dtypes.float32, mask=lane_mask)
            dt_bias = vdups(0.0, dtypes.float32, mask=lane_mask)
            if const_expr(gate_mode != 0):
                negative_exp_a = vload_broadcast(self.ub_neg_exp_a, 0)
                if const_expr(has_dt_bias):
                    dt_bias = vload(self.ub_dt_bias, 0)
            if const_expr(raw_beta.dtype == dtypes.float32):
                beta_value = vload(raw_beta, 0)
            else:
                beta_value = vcast(
                    vload_unpack(raw_beta, 0, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=beta_mask,
                )
            # 原始 beta 与激活值保持公开精度；加权 Cube 操作数只舍入一次为 BF16，与前向一致。
            valid_beta_mask, _ = update_mask(valid_rows, elem_bits=32)
            beta_value = vselect_raw(
                beta_value,
                vdups(0.0, dtypes.float32, mask=beta_mask),
                cond_mask=valid_beta_mask,
            )
            vstore(self.ub_beta, 0, beta_value, beta_mask)
            # 标量门控每个 token 只有一个值，整块一次激活，避免沿特征维重复计算。
            gate = _activate_gate(
                raw_gate, 0, negative_exp_a, dt_bias, bound, gate_mode, lane_mask
            )
            vstore(self.ub_gate_delta, 0, gate, lane_mask)
            # 屏障后同一个 VF 顺序读取有效 token 的激活值，补偿求和顺序不变。
            vmem_bar("vst_vld")
            prefix = vdups(0.0, dtypes.float32, mask=lane_mask)
            prefix_low = vdups(0.0, dtypes.float32, mask=lane_mask)
            for row in dsl_range(0, valid_rows, 1):
                gate = vload_broadcast(self.ub_gate_delta, row)
                prefix, prefix_low = _accumulate_gate(
                    prefix, prefix_low, gate, lane_mask
                )
                vstore_first(self.ub_g_cumsum, row, prefix)
            if const_expr(self.has_tail):
                for row in dsl_range(valid_rows, CHUNK_SIZE, 1):
                    vstore_first(self.ub_g_cumsum, row, prefix)

    @jit
    def prepare_recurrent_operands(self, chunk=None):
        if const_expr(chunk is None):
            self._vf_pack_recurrent_operands(self.ub_k_norm, self.ub_v_raw)
        else:
            if chunk % 2 != 0 and (chunk + 1) * C <= self.sequence_length:
                self._vf_pack_recurrent_operands(self.ub_k_odd, self.ub_v_odd)
            else:
                self._vf_pack_recurrent_operands(self.ub_k_norm, self.ub_v_raw)
        target = self.l1_recurrent_operands.next_write()
        if const_expr(self.split_rows):
            # 每个子核拥有连续 32 行，X/Y 在 UB 和 L1 都沿列拼接。
            mem_copy(
                target.partition(dim=0, part_id=self.subblock_idx),
                self.ub_recurrent_operands_nz,
            )
        else:
            for plane in grad.range_constexpr(0, OPERAND_PLANES, 1):
                panel = tile_slice(target, (C, D), (0, plane))
                src = tile_slice(self.ub_recurrent_operands_nz, (C, HALF), (plane, 0))
                mem_copy(panel.partition(dim=1, part_id=self.subblock_idx), src)

    def acquire_recurrent_operands(self):
        self.xy_l1 = self.l1_recurrent_operands.next_read()

    @jit
    def _vf_pack_recurrent_operands(self, raw_key, raw_value):
        rows, width = self.ub_k_norm.shape
        first_token = self.subblock_idx * rows if const_expr(self.split_rows) else 0
        nz_stride = self.ub_recurrent_operands_nz.physical_layout.stride[0]
        half_stride = HALF // 16 * nz_stride
        # 逐头按行分片，Y 位于 X 右侧。分阶段按列分片，Y 位于 X 下方。
        panel_stride = D // 16 * nz_stride if const_expr(self.split_rows) else C * 16
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            low_mask, _ = update_mask(D_HALF, elem_bits=16)
            # 前缀与 beta 各有 64 个标量。门控增量寿命已经结束，复用这块 UB 保存权重。
            decay_scale = vexp(vload(self.ub_g_cumsum, 0), mask=lane_mask)
            weights = vmul(vload(self.ub_beta, 0), decay_scale, mask=lane_mask)
            vstore(self.ub_gate_delta, 0, weights, lane_mask)
            vmem_bar("vst_vld")
            for row in dsl_range(0, rows, 1):
                token = first_token + row
                raw_beta = vload_broadcast(self.ub_beta, token)
                weight = vload_broadcast(self.ub_gate_delta, token)
                for side in grad.range_constexpr(0, width // HALF, 1):
                    element_offset = row * width + side * HALF
                    k_value = vcast(
                        vload_unpack(
                            raw_key,
                            element_offset,
                            unpack_mode=UnpackMode.B16_TO_B32,
                        ),
                        dtypes.float32,
                        mask=lane_mask,
                    )
                    v_value = vcast(
                        vload_unpack(
                            raw_value, element_offset, unpack_mode=UnpackMode.B16_TO_B32
                        ),
                        dtypes.float32,
                        mask=lane_mask,
                    )
                    operand_values = (
                        vmul(k_value, weight, mask=lane_mask),
                        vmul(v_value, raw_beta, mask=lane_mask),
                    )
                    for operand_idx in grad.range_constexpr(0, OPERAND_PLANES, 1):
                        operand_bf16 = cast_and_pack_bf16(
                            operand_values[operand_idx], lane_mask
                        )
                        vstore_strided(
                            self.ub_recurrent_operands_nz,
                            row * 16 + operand_idx * panel_stride + side * half_stride,
                            operand_bf16,
                            low_mask,
                            block_stride=nz_stride // 16,
                        )


class _Matmul:
    def __init__(self):
        self.save_decay = False
        self.resident_inv_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((C, C)))
        self.l0a_recurrent = grad._cube_buffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((C, D))
        )
        self.l0b_recurrent = grad._cube_buffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((D, D))
        )
        # 第 1 槽的 128×128 空间可容纳一个 64×256 的 NZ 面板。
        wu_slot = grad._cube_buffer(
            MemLoc.L0C, dtypes.float32, make_layout((D, D)), _slot=1
        )
        self.l0c_wu = from_tensor(
            wu_slot,
            data_format="nz",
            layout=make_layout((C, 2 * D)),
            physical_layout=make_layout((2 * D // 16, C // 16, 16, 16)),
        )
        self.l0c_w = tile_slice(self.l0c_wu, (C, D), (0, 0))
        self.l0c_u = tile_slice(self.l0c_wu, (C, D), (0, 1))
        self.l0c_state = grad._cube_buffer(
            MemLoc.L0C, dtypes.float32, make_layout((D, D))
        )
        self.w_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((C, D)))
        self.q_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((C, D)))
        self.aqk_high = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((_ROWS_PER_VECTOR, C))
        )
        self.aqk_low = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((_ROWS_PER_VECTOR, C))
        )
        self.saved_w = None
        self.saved_u = None
        self.saved_v_new = None
        self.chunk_idx = None
        self.valid_rows = None

    @jit
    def load_inverse(self, inverse, rows):
        # 保存的三角逆矩阵为 BF16；完整 64×64 Cube 加载前先清零无效尾行，不能越界读取源。
        if rows < C:
            self.zero_fp16_l1(self.resident_inv_l1)
            # 先完成填零，再用 DMA 将保存的逆矩阵写入 L1。
            cube_sync_pipe(PIPE.MTE2)
        source = tile_slice(inverse, (C, C), (0, 0))
        mem_copy(self.resident_inv_l1[:rows, None], source[:rows, None])

    @jit
    def project_chunk(self, prep, inverse, aqk_out, scale, chunk, rows):
        self.chunk_idx = chunk
        self.valid_rows = rows
        # 事件 4 标记 H 等先前写出，更新状态前要等它；Aqk 写出由事件 5 单独保护。
        vec_sync_notify(PIPE.MTE3, PIPE.V, 4)
        self.store_aqk(prep, aqk_out, scale, prep.subblock_idx)
        prep.acquire_recurrent_operands()
        self.load_inverse(tile_slice(inverse, (C, C), (chunk, 0)), rows)
        self.compute_w_and_u(prep)

    @jit
    def finish_chunk(self, prep, state, caches, chunk, rows, advance: Constexpr[bool]):
        # U 送出后，右半面板复用于 (-W)@H.T。左半面板的 W 保留到修正项发出后。
        self.chunk_idx = chunk
        self.valid_rows = rows
        shape = make_layout((C, HALF))
        mem_copy(
            from_tensor(state.ub_state_delta.next_write(), layout=shape),
            self.l0c_u.partition(dim=1),
        )
        mem_copy(self.l0a_recurrent, self.w_l1)
        state.publish_state_snapshot()
        if const_expr(state.snapshot is not None):
            caches.store_bf16_entry(state, chunk)
        else:
            caches.store_entry_state(state, chunk)
        state_l0b = self.l0b_recurrent
        mem_copy(state_l0b, state.state_l1.next_read())
        matmul(self.l0c_u, self.l0a_recurrent, state_l0b, init=True)
        # 先按 BF16 舍入 U，再与 FP32 的 (-W)@H.T 相加。该传输槽随后复用于修正项和状态增量。
        raw = from_tensor(state.ub_state_delta.next_read(), layout=shape)
        with vf(mode="simd"):
            mask, _ = update_mask(HALF, elem_bits=32)
            for row in dsl_range(0, C, 1):
                vstore_pack(
                    state.ub_u,
                    row * HALF,
                    vcast(vload(raw, row * HALF), dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
        mem_copy(
            from_tensor(state.ub_state_delta.next_write(), layout=shape),
            self.l0c_u.partition(dim=1),
        )
        # 修正项发往 Vector 后，再将左半面板 W 写回 GM。
        self.store_panel(self.saved_w, self.l0c_w)
        delta = from_tensor(state.ub_state_delta.next_read(), layout=shape)
        with vf(mode="simd"):
            mask, _ = update_mask(HALF, elem_bits=32)
            low_mask, _ = update_mask(HALF, elem_bits=16)
            # 在下块前缀覆盖当前槽前，单独保留本块状态衰减。
            last_gate = vload_broadcast(prep.ub_g_cumsum, C - 1)
            vstore(state.gamma_ub, 0, vexp(last_gate, mask=mask), mask)
            for row in dsl_range(0, C, 1):
                x = vcast(
                    vload_unpack(
                        state.ub_u, row * HALF, unpack_mode=UnpackMode.B16_TO_B32
                    ),
                    dtypes.float32,
                    mask=mask,
                )
                y = vadd(x, vload(delta, row * HALF), mask=mask)
                # 公开 v_new 直接舍入，递推使用未舍入的修正值乘衰减后再转 BF16。
                decay = vload_broadcast(prep.ub_gate_delta, row)
                packed = cast_and_pack_bf16(vmul(y, decay, mask=mask), mask)
                vstore_strided(
                    state.ub_corrected_nz,
                    row * 16,
                    packed,
                    low_mask,
                    block_stride=state.ub_corrected_nz.physical_layout.stride[0] // 16,
                )
                vstore_pack(
                    state.ub_u,
                    row * HALF,
                    vcast(y, dtypes.bfloat16, mask=mask),
                    mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
        if const_expr(advance):
            mem_copy(
                state.u_l1.next_write().partition(dim=1, part_id=state.subblock_idx),
                state.ub_corrected_nz,
            )
        mem_copy(
            tile_slice(
                self.saved_v_new, (C, HALF), (self.chunk_idx, state.subblock_idx)
            )[: self.valid_rows, None],
            state.ub_u[: self.valid_rows, None],
            options=copy_options(l2_cache_ctl=4),
        )

    @jit
    def state_delta(self, key_l1, state):
        # state.u_l1 已包含衰减，状态递推时再加上 exp(gamma_last) * H。
        k_panel = from_tensor(
            self.l0b_recurrent, data_format="nz", layout=make_layout((D, HALF))
        )
        mem_copy(k_panel, key_l1.permute((1, 0)))
        values = state.u_l1.next_read()
        u_l0a = from_tensor(
            self.l0a_recurrent, data_format="nz", layout=make_layout((D, C))
        )
        mem_copy(u_l0a, values.permute((1, 0)))
        matmul(self.l0c_state, u_l0a, k_panel, init=True)
        mem_copy(state.ub_state_delta.next_write(), self.l0c_state.partition(dim=1))

    @staticmethod
    def zero_fp16_l1(l1):
        cube_fill_l1_zero(l1, repeat=256, blk_num=1, dst_gap=0)

    @jit
    # W = Akk @ (beta * exp(gamma) * K)，U = Akk @ (beta * V)。内部保留 -W 供后续修正。
    def compute_w_and_u(self, preprocessing):
        inverse_l0a = self._load_resident_inv_to_l0a()
        # 共享左侧 Akk，沿输出列维合并 X 和 Y，归约长度仍为 C。
        right = from_tensor(
            self.l0b_recurrent,
            data_format="nz",
            layout=make_layout((2 * D, C)),
            physical_layout=make_layout((C // 16, 2 * D // 16, 16, 16)),
        )
        mem_copy(right, preprocessing.xy_l1.permute((1, 0)))
        matmul(
            self.l0c_wu,
            from_tensor(inverse_l0a, offset=0, layout=make_layout((C, C))),
            right,
            init=True,
        )
        # 仅分阶段入口绑定 saved_u，发布 W/U 供后续递推回读。逐头路径在片上消费 U 和 -W。
        if const_expr(self.saved_u is None):
            mem_copy(self.w_l1, self.l0c_w.convert(self.w_l1.dtype, scale=-1.0))
        else:
            self.store_panel(self.saved_u, self.l0c_u)
            self.store_panel(self.saved_w, self.l0c_w)

    @jit
    def store_panel(self, destination, product):
        mem_copy(
            tile_slice(destination, (C, D), (self.chunk_idx, 0))[
                : self.valid_rows, None
            ],
            product[: self.valid_rows, None],
            options=copy_options(l2_cache_ctl=4),
        )

    @jit
    def compute_aqk(self, prep, query, key_l1, destination, scale, part):
        # 分阶段路径在同一块内发起并消费 QK。
        self.load_query(query, self.chunk_idx, self.valid_rows)
        self.issue_qk(key_l1)
        self.store_aqk(prep, destination, scale, part)

    @jit
    def load_query(self, query, chunk, rows):
        source = tile_slice(query, (C, D), (chunk, 0))
        mem_copy(self.q_l1[:rows, None], source[:rows, None])

    @jit
    def issue_qk(self, key_l1):
        # QK 借用 W 的左半面板。若已有上一块 W，须先写回。状态增量使用独立的 L0C 槽。
        left = self.l0a_recurrent
        right = from_tensor(self.l0b_recurrent, offset=0, layout=make_layout((C, D)))
        product = from_tensor(self.l0c_w, offset=0, layout=make_layout((C, C)))
        mem_copy(left, self.q_l1)
        mem_copy(right, key_l1)
        matmul(product, left, right, init=True)
        mem_copy(self.aqk_high, product.partition(dim=0))

    @jit
    def store_aqk(self, prep, destination, scale, part):
        live = self.valid_rows
        row = self.chunk_idx * C
        high, low = self.aqk_high, self.aqk_low
        prefix = prep.ub_g_cumsum
        local_rows = max(
            0,
            min(
                _ROWS_PER_VECTOR,
                live - part * (_ROWS_PER_VECTOR),
            ),
        )
        with vf(mode="simd"):
            full = create_mask(pattern="all")
            zero = vdups(0.0, dtypes.float32, mask=full)
            columns = vload(prefix, 0)
            if const_expr(self.save_decay):
                # X/Y 已发布，复用权重槽保存衰减。尾块最后一列已复制最后一个有效前缀。
                last = vload_broadcast(prefix, C - 1)
                decay = vexp(vsub(last, columns, mask=full), mask=full)
                vstore(prep.ub_gate_delta, 0, decay, full)
            # 只遍历有效行，因果掩码上界 global_row + 1 不会超过 live。
            for local_row in range(local_rows):
                global_row = part * (_ROWS_PER_VECTOR) + local_row
                causal, _ = update_mask(global_row + 1, elem_bits=32)
                delta = vsub(vload_broadcast(prefix, global_row), columns, mask=full)
                delta = vselect_raw(delta, zero, cond_mask=causal)
                value = vmuls(
                    vmul(
                        vload(high, local_row * C),
                        vexp(delta, mask=full),
                        mask=full,
                    ),
                    scale,
                    mask=full,
                )
                value = vselect_raw(value, zero, cond_mask=causal)
                vstore_pack(
                    low,
                    local_row * C,
                    vcast(value, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN),
                    full,
                    pack_mode=PackMode.B32_TO_B16,
                )
        if local_rows > 0:
            start = row + part * (_ROWS_PER_VECTOR)
            window = destination[None, None, start : start + local_rows, None]
            mem_copy(
                tile_slice(window, (_ROWS_PER_VECTOR, C), (0, 0))[:local_rows, None],
                low[:local_rows, None],
            )
        if const_expr(self.save_decay):
            # 完成先前写出即可更新 H。Aqk 槽在状态更新后才复用，不阻塞这次更新。
            vec_sync_notify(PIPE.MTE3, PIPE.V, 5)
            vec_sync_wait(PIPE.MTE3, PIPE.V, 4)
        else:
            vec_sync_all()

    def _load_resident_inv_to_l0a(self):
        l0a_write = self.l0a_recurrent
        mem_copy(
            from_tensor(
                l0a_write, offset=0, layout=make_layout((CHUNK_SIZE, CHUNK_SIZE))
            ),
            self.resident_inv_l1,
        )
        return l0a_write


class _State:
    """FP32 状态驻留 UB，为 Cube 乘法发布 BF16 快照。"""

    def __init__(self, subblock_idx):
        self.subblock_idx = subblock_idx
        self.ub_state_fp32 = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((SUPPORTED_HEAD_DIM, D_HALF))
        )
        self.ub_state_delta = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((SUPPORTED_HEAD_DIM, D_HALF)),
            depth=1,
        )
        self.ub_state_nz = Buffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((SUPPORTED_HEAD_DIM, D_HALF)),
            data_format="nz",
            physical_layout=make_layout(
                (
                    ((SUPPORTED_HEAD_DIM, D_HALF)[1] + 15) // 16,
                    ((SUPPORTED_HEAD_DIM, D_HALF)[0] + 15) // 16,
                    16,
                    16,
                ),
                stride=(
                    ((SUPPORTED_HEAD_DIM, D_HALF)[0] + 15) // 16 * 256 + 16,
                    256,
                    16,
                    1,
                ),
            ),
        )
        self.state_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((SUPPORTED_HEAD_DIM, SUPPORTED_HEAD_DIM)),
            depth=1,
        )
        self.gamma_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((D_HALF,)))
        self.u_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((C, D)), depth=1)
        self.ub_u = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((C, HALF)))
        self.ub_corrected_nz = Buffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((C, HALF)),
            data_format="nz",
            physical_layout=make_layout(
                (HALF // 16, C // 16, 16, 16), stride=(C * 16 + 16, 256, 16, 1)
            ),
        )

    def load(self, gm_state_rows):
        mem_copy(
            self.ub_state_fp32,
            tile_slice(
                gm_state_rows, (SUPPORTED_HEAD_DIM, D_HALF), (0, self.subblock_idx)
            ),
        )
        vec_sync_notify(PIPE.MTE2, PIPE.V, 7)
        vec_sync_wait(PIPE.MTE2, PIPE.V, 7)
        self.cast_state_snapshot_to_bf16_nz()

    @jit
    def cast_state_snapshot_to_bf16_nz(self):
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            low_mask, _ = update_mask(D_HALF, elem_bits=16)
            for row in dsl_range(0, SUPPORTED_HEAD_DIM, 1):
                value = vload(self.ub_state_fp32, row * D_HALF)
                _store_state_snapshot(
                    self.ub_state_nz, self.snapshot, row, value, lane_mask, low_mask
                )

    def publish_state_snapshot(self):
        mem_copy(
            self.state_l1.next_write().partition(dim=1, part_id=self.subblock_idx),
            self.ub_state_nz,
        )

    @jit
    def update_recurrent_state(self):
        # 下一块继续使用 FP32 状态，仅发布给 Cube 的面板舍入为 BF16。
        chunk_decay = self.gamma_ub
        delta = self.ub_state_delta.next_read()
        with vf(mode="simd"):
            lane_mask, _ = update_mask(D_HALF, elem_bits=32)
            gamma_c = vload(chunk_decay, 0)
            low_mask, _ = update_mask(D_HALF, elem_bits=16)
            # 两行互不依赖。先加载两行再分别乘加，保留每行的 FP32 舍入顺序。
            for row in dsl_range(0, SUPPORTED_HEAD_DIM, 2):
                state_value_0 = vload(self.ub_state_fp32, row * D_HALF)
                state_delta_0 = vload(delta, row * D_HALF)
                state_value_1 = vload(self.ub_state_fp32, (row + 1) * D_HALF)
                state_delta_1 = vload(delta, (row + 1) * D_HALF)
                scaled_0 = vmul(state_value_0, gamma_c, mask=lane_mask)
                scaled_1 = vmul(state_value_1, gamma_c, mask=lane_mask)
                state_next_0 = vadd(scaled_0, state_delta_0, mask=lane_mask)
                state_next_1 = vadd(scaled_1, state_delta_1, mask=lane_mask)
                vstore(self.ub_state_fp32, row * D_HALF, state_next_0, lane_mask)
                _store_state_snapshot(
                    self.ub_state_nz,
                    self.snapshot,
                    row,
                    state_next_0,
                    lane_mask,
                    low_mask,
                )
                vstore(self.ub_state_fp32, (row + 1) * D_HALF, state_next_1, lane_mask)
                _store_state_snapshot(
                    self.ub_state_nz,
                    self.snapshot,
                    row + 1,
                    state_next_1,
                    lane_mask,
                    low_mask,
                )


class _Caches:
    def __init__(self, subblock_idx):
        self.subblock_idx = subblock_idx
        self.ub_cast_bf16 = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((CHUNK_SIZE, D_HALF))
        )

        # 由任务分派器在对应阶段开始前绑定。
        self.h = None

    @jit
    def store_bf16_entry(self, recurrent_state, chunk_idx):
        mem_copy(
            tile_slice(
                self.h[0, 0, chunk_idx, None, None], (D, HALF), (0, self.subblock_idx)
            ),
            recurrent_state.snapshot,
            options=copy_options(l2_cache_ctl=4),
        )

    @jit
    def store_entry_state(self, recurrent_state, chunk_idx):
        mem_copy(
            tile_slice(
                self.h[0, 0, chunk_idx, None, None],
                (SUPPORTED_HEAD_DIM, D_HALF),
                (0, self.subblock_idx),
            ),
            recurrent_state.ub_state_fp32,
            options=copy_options(l2_cache_ctl=4),
        )


@jit
def recompute_tracks(
    q,
    k,
    v,
    g,
    beta,
    inverse,
    states,
    a_log,
    bias,
    metadata,
    sequence_lengths,
    w,
    u,
    v_new,
    gamma,
    aqk,
    scale: dtypes.float32,
    initial_state,
    padded: dtypes.int64,
    fused_gate: dtypes.int64,
    has_bias: dtypes.int64,
    softplus: dtypes.int64,
    bound: dtypes.float32,
    has_initial_state: dtypes.int64,
    gm_owner_schedule,
    staged: Constexpr[bool] = False,
):
    # staged 按 value head 取任务，persistent 复用反向的 Q/K head 调度。
    part = get_subblock_id()
    heads_per_key_head = v.shape[1] // q.shape[1]
    task_count = metadata[grad.HEADER_BATCH] * metadata[grad.HEADER_VALUE_HEADS]
    if (
        metadata[grad.HEADER_STATUS] != grad.STATUS_OK
        or metadata[grad.HEADER_MAGIC] != grad.MAGIC
        or metadata[grad.HEADER_ABI_VERSION] != grad.ABI_VERSION
    ):
        task_count = 0
    if const_expr(staged):
        begin, end, step = get_block_idx(), task_count, get_block_num()
        local_heads = 1
    else:
        begin, end, step = grad._owner_loop_bounds(
            gm_owner_schedule, task_count // heads_per_key_head
        )
        local_heads = heads_per_key_head
    for slot in range(begin, end, step):
        if const_expr(staged):
            owner = slot
        else:
            owner = grad._scheduled_owner(gm_owner_schedule, slot)
        for local_head in range(local_heads):
            # 重算资源仅属于当前任务，不能在后续反向扫描中成为跨循环存活的通道状态。
            # 两页 K 按块交替，下一页预取期间仍可用当前页计算状态增量。
            key_pair = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((C, 2 * D)))
            operands = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((C, OPERAND_PLANES * D)),
                depth=1,
            )
            prep = _Preprocess(part, g.dtype, beta.dtype, operands, split_rows=True)
            state = _State(part)
            state.snapshot = None
            if const_expr(states.dtype == dtypes.bfloat16):
                state.snapshot = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((D, HALF))
                )
            cube = _Matmul()
            cube.save_decay = True
            caches = _Caches(part)
            # 补零发生在整头排空之后。此前这块 UB 可以存放奇数完整块的 K。
            prep.ub_k_odd = from_tensor(
                caches.ub_cast_bf16, layout=make_layout((_ROWS_PER_VECTOR, D))
            )
            prep.ub_v_odd = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((_ROWS_PER_VECTOR, D))
            )
            prep.ub_beta_odd = Buffer(MemLoc.UB, beta.dtype, make_layout((C, 1)))
            prep.has_dt_bias = has_bias != 0
            prep.use_gate_in_kernel = fused_gate
            prep.has_lower_bound = softplus == 0
            sequence, compact_start, _, chunks, length, head, _ = (
                grad._metadata._task_info(
                    metadata, sequence_lengths, owner * local_heads + local_head
                )
            )
            batch, origin, state_batch, state_base = (
                0,
                compact_start,
                0,
                compact_start // C + sequence,
            )
            if padded:
                batch, origin, state_batch, state_base = sequence, 0, sequence, 0
            stop = origin + length
            q_head = head // heads_per_key_head
            key = k[batch, q_head, origin:stop, None]
            value = v[batch, head, origin:stop, None]
            gate = g[batch, head, origin:stop, None]
            activated_beta = beta[batch, head, origin:stop, None]
            full_chunks = length // C
            prep.sequence_length = length
            caches.h = states[state_batch, head, state_base:, None, None]
            cube.saved_w = w[batch, head, origin:stop, None]
            cube.saved_v_new = v_new[batch, head, origin:stop, None]
            if fused_gate:
                prep.load_head(a_log, bias, head)
            if chunks > 0:
                if has_initial_state:
                    state.load(initial_state[sequence, head, None, None])
                else:
                    _zero_fp32(state.ub_state_fp32, D * HALF)
                    state.cast_state_snapshot_to_bf16_nz()
                query = q[batch, q_head, origin:stop, None]
                gamma_out = gamma[batch, head, origin:stop, None]
                aqk_out = aqk[batch, head, origin:stop, None]
                inv = inverse[batch, head, origin:stop, None]

                # 构造与 chunks 同类型的设备标量 0，首块也使用常规分组和尾块逻辑。
                first = chunks - chunks
                rows = min(C, length)
                # 末块的无效 K 行只影响 QK 的掩码外列，末块不做状态归约。两页仅在任务开始时清零。
                cube_fill_l1_zero(key_pair, repeat=2 * C * D // 16)
                cube_sync_pipe(PIPE.MTE2)
                first_key = tile_slice(key_pair, (C, D), (0, 0))
                key_tile = tile_slice(key, (C, D), (first, 0))
                mem_copy(first_key[:rows, None], key_tile[:rows, None])
                prep.pack_chunk_inputs(
                    key,
                    value,
                    gate,
                    activated_beta,
                    gamma_out,
                    first,
                    rows,
                    full_chunks,
                    bound,
                )
                cube.load_query(query, first, rows)
                cube.issue_qk(first_key)
                if first + 1 < full_chunks:
                    prep.load_operands(key, value, activated_beta, first + 1, odd=True)
                cube.project_chunk(prep, inv, aqk_out, scale, first, rows)
                vec_sync_wait(PIPE.MTE3, PIPE.V, 5)

                for chunk in range(chunks - 1):
                    next_idx = chunk + 1
                    rows = min(C, length - next_idx * C)
                    current_key = tile_slice(key_pair, (C, D), (0, chunk % 2))
                    next_key = tile_slice(key_pair, (C, D), (0, next_idx % 2))
                    cube.load_query(query, next_idx, rows)
                    key_tile = tile_slice(key, (C, D), (next_idx, 0))
                    mem_copy(next_key[:rows, None], key_tile[:rows, None])
                    # 组末预读下一组原始门控。用与块号同类型的设备标量 0 表示无需扫描。
                    next_count = first
                    if next_idx < full_chunks:
                        if (
                            next_idx % _GATE_BATCH == _GATE_BATCH - 1
                            and next_idx + 1 < full_chunks
                        ):
                            next_count = min(_GATE_BATCH, full_chunks - next_idx - 1)
                            prep.read_gate_rows(gate, next_idx + 1, 1, next_count)
                        # 偶页的事件 3 只等当前页，下一次奇页搬运可以与当前计算重叠。
                        # 奇页已在前一轮发出，仍要等对应的事件 3 后才能读取。
                        if next_idx % 2 == 0:
                            prep.load_operands(key, value, activated_beta, next_idx)
                            vec_sync_notify(PIPE.MTE2, PIPE.V, 3)
                            if next_idx + 1 < full_chunks:
                                prep.load_operands(
                                    key, value, activated_beta, next_idx + 1, odd=True
                                )
                        else:
                            vec_sync_notify(PIPE.MTE2, PIPE.V, 3)
                    cube.finish_chunk(
                        prep, state, caches, chunk, min(C, length - chunk * C), True
                    )

                    # 下一块 QK 使用预取页，当前块 ΔH 仍读原页。打包下一块 X/Y 后再将 ΔH 加入状态。
                    cube.issue_qk(next_key)
                    cube.state_delta(current_key, state)
                    prep.pack_chunk_inputs(
                        key,
                        value,
                        gate,
                        activated_beta,
                        gamma_out,
                        next_idx,
                        rows,
                        full_chunks,
                        bound,
                        True,
                    )
                    cube.project_chunk(prep, inv, aqk_out, scale, next_idx, rows)
                    state.update_recurrent_state()
                    vec_sync_wait(PIPE.MTE3, PIPE.V, 5)
                    # 最后一槽的前缀已复制，下一批才可覆盖 batch_prefix。
                    if next_count > 0:
                        prep.prepare_group(
                            gate, next_idx + 1, 1, bound, next_count, True
                        )

                # 反向只需各块的入口状态。末块仍写 H、W 和 v_new，跳过 E 的 L1 发布及状态更新。
                last = chunks - 1
                cube.finish_chunk(
                    prep, state, caches, last, min(C, length - last * C), False
                )
                # 末块之后没有下一次 Aqk 写回等待，在下一任务或补零复用 UB 前排空。
                vec_sync_all()
            if padded:
                _clear_padded_caches(
                    w,
                    u,
                    v_new,
                    gamma,
                    batch,
                    head,
                    length,
                    v.shape[2],
                    part,
                    caches.ub_cast_bf16,
                    prep.ub_g_cumsum,
                )
                vec_sync_all()
    cube_sync_all()
    vec_sync_all()


class _StagedState:
    """按独立 value 行分片执行前向 staged 递推。

    用 FP32 计算 U-W@BF16(H)，状态递推先对修正值施加衰减，再舍入到 BF16 参与矩阵乘。
    两个 AIV 对 H 拆分 key 列，对 v_new 拆分 token 行。
    """

    def __init__(self, value_rows, operands, result, shared=None):
        self.value_rows = value_rows
        if shared is not None:
            self.state = from_tensor(
                shared.state, layout=make_layout((value_rows, HALF))
            )
            self.state_nz = from_tensor(
                shared.state_nz,
                data_format="nz",
                layout=make_layout((value_rows, HALF)),
                physical_layout=make_layout(
                    (
                        ((value_rows, HALF)[1] + 15) // 16,
                        ((value_rows, HALF)[0] + 15) // 16,
                        16,
                        16,
                    ),
                    stride=(
                        ((value_rows, HALF)[0] + 15) // 16 * 256 + 16,
                        256,
                        16,
                        1,
                    ),
                ),
            )
            self.snapshot = from_tensor(
                shared.snapshot, layout=make_layout((value_rows, HALF))
            )
            self.steps = shared.steps
            self.u = from_tensor(shared.u, layout=make_layout((C // 2, value_rows)))
            self.new = from_tensor(shared.new, layout=make_layout((C // 2, value_rows)))
            self.new_nz = from_tensor(
                shared.new_nz,
                data_format="nz",
                layout=make_layout((C // 2, value_rows)),
                physical_layout=make_layout(
                    (
                        ((C // 2, value_rows)[1] + 15) // 16,
                        ((C // 2, value_rows)[0] + 15) // 16,
                        16,
                        16,
                    ),
                    stride=(
                        ((C // 2, value_rows)[0] + 15) // 16 * 256 + 16,
                        256,
                        16,
                        1,
                    ),
                ),
            )
            self.correction, self.delta = result, result
            self.state_l1, self.new_l1 = operands, operands
            self.w_l1, self.kg_l1 = shared.w_l1, shared.kg_l1
            self.w_l0a = shared.w_l0a
            self.new_l0a = from_tensor(
                shared.new_l0a, data_format="nz", layout=make_layout((value_rows, C))
            )
            self.state_l0b = from_tensor(
                shared.state_l0b, data_format="nz", layout=make_layout((value_rows, D))
            )
            self.kg_l0b = shared.kg_l0b
            self.correction_l0c = from_tensor(
                shared.correction_l0c,
                data_format="nz",
                layout=make_layout((C, value_rows)),
            )
            self.delta_l0c = from_tensor(
                shared.delta_l0c, data_format="nz", layout=make_layout((value_rows, D))
            )
            return
        self.state = Buffer(MemLoc.UB, dtypes.float32, make_layout((value_rows, HALF)))
        self.state_nz = Buffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((value_rows, HALF)),
            data_format="nz",
            physical_layout=make_layout(
                (
                    ((value_rows, HALF)[1] + 15) // 16,
                    ((value_rows, HALF)[0] + 15) // 16,
                    16,
                    16,
                ),
                stride=(((value_rows, HALF)[0] + 15) // 16 * 256 + 16, 256, 16, 1),
            ),
        )
        self.snapshot = Buffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((value_rows, HALF))
        )
        self.steps = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, C)))
        self.u = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((C // 2, value_rows)))
        self.new = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((C // 2, value_rows)))
        self.new_nz = Buffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((C // 2, value_rows)),
            data_format="nz",
            physical_layout=make_layout(
                (
                    ((C // 2, value_rows)[1] + 15) // 16,
                    ((C // 2, value_rows)[0] + 15) // 16,
                    16,
                    16,
                ),
                stride=(((C // 2, value_rows)[0] + 15) // 16 * 256 + 16, 256, 16, 1),
            ),
        )
        self.correction = result
        self.delta = result
        self.state_l1 = operands
        self.new_l1 = operands
        self.w_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((C, D)))
        self.kg_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((C, D)))
        self.w_l0a = grad._cube_buffer(MemLoc.L0A, dtypes.bfloat16, make_layout((C, D)))
        self.new_l0a = grad._cube_buffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((value_rows, C))
        )
        self.state_l0b = grad._cube_buffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((value_rows, D))
        )
        self.kg_l0b = from_tensor(
            self.state_l0b, data_format="nz", layout=make_layout((D, C))
        )
        self.correction_l0c = grad._cube_buffer(
            MemLoc.L0C, dtypes.float32, make_layout((C, value_rows))
        )
        self.delta_l0c = grad._cube_buffer(
            MemLoc.L0C, dtypes.float32, make_layout((value_rows, D))
        )

    @jit
    def publish_state(self, part, destination):
        # Publish the same rounded value to both Cube and the backward history.
        with vf(mode="simd"):
            mask, _ = update_mask(HALF, elem_bits=32)
            low_mask, _ = update_mask(HALF, elem_bits=16)
            for row in range(self.value_rows):
                low = vcast(vload(self.state, row * HALF), dtypes.bfloat16, mask=mask)
                vstore_pack(
                    self.snapshot, row * HALF, low, mask, pack_mode=PackMode.B32_TO_B16
                )
                packed = vreinterpret(
                    vpack(vreinterpret_lanes(low, dtypes.uint32), dtypes.uint16),
                    dtypes.bfloat16,
                )
                vstore_strided(
                    self.state_nz,
                    row * 16,
                    packed,
                    low_mask,
                    block_stride=self.state_nz.physical_layout.stride[0] // 16,
                )
        mem_copy(destination, self.snapshot, options=copy_options(l2_cache_ctl=4))
        mem_copy(
            from_tensor(
                self.state_l1.next_write(),
                data_format="nz",
                layout=make_layout((self.value_rows, D)),
            ).partition(dim=1, part_id=part),
            self.state_nz,
        )

    @jit
    def load_panel(self, destination, source, rows):
        if rows < C:
            cube_fill_l1_zero(destination, repeat=C * D // 16)
            cube_sync_pipe(PIPE.MTE2)
        source_tile = tile_slice(source, (C, D), (0, 0))
        mem_copy(destination[:rows, None], source_tile[:rows, None])

    @jit
    def correct_values(self, destination, rows, part):
        # new 保存 BF16(E)，new_l1 先对 E 施加衰减再舍入。无效行清零。
        correction = from_tensor(
            self.correction.next_read(), layout=make_layout((C // 2, self.value_rows))
        )
        live_rows = min(C // 2, max(0, rows - part * (C // 2)))
        with vf(mode="simd"):
            mask, _ = update_mask(min(self.value_rows, HALF), elem_bits=32)
            low_mask, _ = update_mask(min(self.value_rows, HALF), elem_bits=16)
            last = vload_broadcast(self.steps, rows - 1)
            for row in range(live_rows):
                step = vload_broadcast(self.steps, part * _ROWS_PER_VECTOR + row)
                factor = vexp(vsub(last, step, mask=mask), mask=mask)
                for column in grad.range_constexpr(0, self.value_rows, HALF):
                    offset = row * self.value_rows + column
                    raw = vcast(
                        vload_unpack(self.u, offset, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=mask,
                    )
                    value = vsub(raw, vload(correction, offset), mask=mask)
                    recurrent = cast_and_pack_bf16(vmul(value, factor, mask=mask), mask)
                    vstore_strided(
                        self.new_nz,
                        row * 16
                        + (column // 16) * self.new_nz.physical_layout.stride[0],
                        recurrent,
                        low_mask,
                        block_stride=self.new_nz.physical_layout.stride[0] // 16,
                    )
                    low = vcast(value, dtypes.bfloat16, mask=mask)
                    vstore_pack(
                        self.new, offset, low, mask, pack_mode=PackMode.B32_TO_B16
                    )
            # Invalid rows enter only the Cube operand, never the public store.
            zero = cast_and_pack_bf16(vdups(0.0, dtypes.float32, mask=mask), mask)
            for row in range(live_rows, C // 2):
                for column in grad.range_constexpr(0, self.value_rows, HALF):
                    vstore_strided(
                        self.new_nz,
                        row * 16
                        + (column // 16) * self.new_nz.physical_layout.stride[0],
                        zero,
                        low_mask,
                        block_stride=self.new_nz.physical_layout.stride[0] // 16,
                    )
        mem_copy(
            from_tensor(
                self.new_l1.next_write(),
                data_format="nz",
                layout=make_layout((C, self.value_rows)),
            ).partition(dim=0, part_id=part),
            self.new_nz,
        )
        if live_rows > 0:
            mem_copy(
                tile_slice(destination, (C // 2, self.value_rows), (part, 0))[
                    :live_rows, None
                ],
                self.new[:live_rows, None],
                options=copy_options(l2_cache_ctl=4),
            )

    @jit
    # H_next = exp(gamma_last) * H + BF16(E * exp(gamma_last - gamma)).T @ K。
    def update_state(self, rows):
        delta = from_tensor(
            self.delta.next_read(), layout=make_layout((self.value_rows, HALF))
        )
        with vf(mode="simd"):
            mask, _ = update_mask(HALF, elem_bits=32)
            decay = vexp(vload_broadcast(self.steps, rows - 1), mask=mask)
            for row in range(self.value_rows):
                offset = row * HALF
                scaled = vmul(vload(self.state, offset), decay, mask=mask)
                value = vadd(scaled, vload(delta, offset), mask=mask)
                vstore(self.state, offset, value, mask)


@jit
def _recompute_staged_states(
    w,
    u,
    raw_k,
    gamma,
    states,
    v_new,
    initial_state,
    metadata,
    sequence_lengths,
    padded,
    has_initial_state,
    task_count,
    value_rows: Constexpr[int],
    operands,
    result,
    resources,
):
    # E = U - W @ H.T 依赖入口状态，按时间正序递推并在更新前保存 H。
    part = get_subblock_id()
    begin, end, step = grad._metadata._staged_reverse_loop_bounds(
        task_count, (D // value_rows)
    )
    for owner in range(begin, end, step):
        recurrence = _StagedState(value_rows, operands, result, resources)
        task, value_part = grad._metadata._staged_reverse_owner(
            owner, (D // value_rows)
        )
        sequence, origin, _, chunks, length, head, _ = grad._metadata._task_info(
            metadata, sequence_lengths, task
        )
        batch, state_batch, state_base = 0, 0, origin // C + sequence
        if padded:
            batch, origin, state_batch, state_base = sequence, 0, sequence, 0
        if chunks > 0:
            if has_initial_state:
                mem_copy(
                    recurrence.state,
                    tile_slice(
                        initial_state[sequence, head, None, None],
                        (recurrence.value_rows, HALF),
                        (value_part, part),
                    ),
                )
            else:
                _zero_fp32(recurrence.state, recurrence.value_rows * HALF)
            for chunk in range(chunks):
                start = origin + chunk * C
                rows = min(C, length - chunk * C)
                state_tile = tile_slice(
                    states[state_batch, head, state_base + chunk, None, None],
                    (recurrence.value_rows, HALF),
                    (value_part, part),
                )
                # Overlap U and gate DMA with the independent W @ H.T product.
                load_sequence_tile(
                    recurrence.u,
                    u[batch, head, origin : origin + length, None],
                    chunk * 2 + part,
                    value_part,
                    length,
                    True,
                )
                # Both subblocks need the final prefix, including short tails.
                grad._load_scalar_gate(
                    recurrence.steps,
                    gamma[batch, head, None, None],
                    start,
                    rows,
                    C,
                    HALF,
                    broadcast=False,
                )
                recurrence.publish_state(part, state_tile)
                recurrence.load_panel(
                    recurrence.w_l1, w[batch, head, start : start + rows, None], rows
                )
                recurrence.load_panel(
                    recurrence.kg_l1,
                    raw_k[
                        batch,
                        head // (w.shape[1] // raw_k.shape[1]),
                        start : start + rows,
                        None,
                    ],
                    rows,
                )
                mem_copy(recurrence.w_l0a, recurrence.w_l1)
                state_panels = from_tensor(
                    recurrence.state_l1.next_read(),
                    data_format="nz",
                    layout=make_layout((value_rows, D)),
                )
                mem_copy(
                    recurrence.state_l0b,
                    tile_slice(state_panels, (value_rows, D), (0, 0)),
                )
                matmul(
                    recurrence.correction_l0c,
                    recurrence.w_l0a,
                    recurrence.state_l0b,
                    init=True,
                )
                mem_copy(
                    from_tensor(
                        recurrence.correction.next_write(),
                        layout=make_layout((C // 2, value_rows)),
                    ),
                    from_tensor(
                        recurrence.correction_l0c, layout=make_layout((C, value_rows))
                    ).partition(dim=0),
                )
                destination = tile_slice(
                    v_new[batch, head, start : start + rows, None],
                    (C, recurrence.value_rows),
                    (0, value_part),
                )
                recurrence.correct_values(destination, rows, part)
                mem_copy(
                    recurrence.new_l0a,
                    from_tensor(
                        recurrence.new_l1.next_read(),
                        data_format="nz",
                        layout=make_layout((C, value_rows)),
                    ).permute(
                        (1, 0),
                    ),
                )
                mem_copy(recurrence.kg_l0b, recurrence.kg_l1.permute((1, 0)))
                matmul(
                    recurrence.delta_l0c,
                    recurrence.new_l0a,
                    recurrence.kg_l0b,
                    init=True,
                )
                mem_copy(
                    from_tensor(
                        recurrence.delta.next_write(),
                        layout=make_layout((value_rows, HALF)),
                    ),
                    from_tensor(
                        recurrence.delta_l0c, layout=make_layout((value_rows, D))
                    ).partition(dim=1),
                )
                recurrence.update_state(rows)
    cube_sync_all()
    vec_sync_all()


@jit
# 单序列按值头利用率选择逐头递推或分阶段重建。
def recompute_staged_tracks(
    q,
    k,
    v,
    g,
    beta,
    inverse,
    states,
    a_log,
    bias,
    metadata,
    sequence_lengths,
    w,
    u,
    v_new,
    gamma,
    aqk,
    scale: dtypes.float32,
    initial_state,
    padded: dtypes.int64,
    fused_gate: dtypes.int64,
    has_bias: dtypes.int64,
    softplus: dtypes.int64,
    bound: dtypes.float32,
    has_initial_state: dtypes.int64,
):
    """按有效任务数和序列长度选择重算分核，公开缓存布局保持不变。"""
    cores = get_block_num()
    task_count = metadata[grad.HEADER_BATCH] * metadata[grad.HEADER_VALUE_HEADS]
    # 保留整轮调度。单轮 TND 长序列即使有少量空闲核，省去缓存回读仍有收益。
    # 对带 padding 的输入，存储长度可能远大于实际长度，不扩大融合范围。
    if task_count == v.shape[1] and (
        (task_count % cores == 0 and v.shape[2] >= 1024)
        or (
            padded == 0
            and v.shape[2] >= 2048
            and task_count < cores
            and task_count * 4 >= cores * 3
        )
    ):
        recompute_tracks(
            q,
            k,
            v,
            g,
            beta,
            inverse,
            states,
            a_log,
            bias,
            metadata,
            sequence_lengths,
            w,
            u,
            v_new,
            gamma,
            aqk,
            scale,
            initial_state,
            padded,
            fused_gate,
            has_bias,
            softplus,
            bound,
            has_initial_state,
            None,
            True,
        )
        # 此分支已排空 Cube 和 Vector，释放重算的片上空间；保留同步编号以隔离后续反向通道。
        grad.onchip_rewind(reset_sync_id=False)
    else:
        _recompute_staged_split(
            q,
            k,
            v,
            g,
            beta,
            inverse,
            states,
            a_log,
            bias,
            metadata,
            sequence_lengths,
            w,
            u,
            v_new,
            gamma,
            aqk,
            scale,
            initial_state,
            padded,
            fused_gate,
            has_bias,
            softplus,
            bound,
            has_initial_state,
        )


class _ReshapedRingBuffer:
    """复用底层 RingBuffer 及其硬件 sync_id，按目标逻辑视图透传 next_write/next_read。"""

    def __init__(self, ring, layout, data_format="nz"):
        self._ring = ring
        self._layout = layout
        self._data_format = data_format

    def next_write(self):
        return from_tensor(
            self._ring.next_write(), data_format=self._data_format, layout=self._layout
        )

    def next_read(self):
        return from_tensor(
            self._ring.next_read(), data_format=self._data_format, layout=self._layout
        )


@jit
def _recompute_staged_split(
    q,
    k,
    v,
    g,
    beta,
    inverse,
    states,
    a_log,
    bias,
    metadata,
    sequence_lengths,
    w,
    u,
    v_new,
    gamma,
    aqk,
    scale: dtypes.float32,
    initial_state,
    padded: dtypes.int64,
    fused_gate: dtypes.int64,
    has_bias: dtypes.int64,
    softplus: dtypes.int64,
    bound: dtypes.float32,
    has_initial_state: dtypes.int64,
):
    """先计算前向各 chunk 的独立矩阵乘，再按 value 分片递推状态。

    反向已为各 chunk 分配完整 GM 缓存，阶段 1 可全部发布后再执行阶段 2，
    无需前向 workspace 分轮或第二套 metadata ABI；调度复用反向 staged 辅助函数。
    """
    part, block, cores = get_subblock_id(), get_block_idx(), get_block_num()
    heads_per_key_head = v.shape[1] // q.shape[1]
    task_count = metadata[grad.HEADER_BATCH] * metadata[grad.HEADER_VALUE_HEADS]
    if (
        metadata[grad.HEADER_STATUS] != grad.STATUS_OK
        or metadata[grad.HEADER_MAGIC] != grad.MAGIC
        or metadata[grad.HEADER_ABI_VERSION] != grad.ABI_VERSION
    ):
        task_count = 0
    # 重算资源统一放在 metadata 有效的控制区域内。
    if task_count > 0:
        # 两个阶段共用的 L1 跨核缓冲（64 KiB），阶段 1 按 32 KiB 视图透传同步读写，阶段 2 整块复用，节省 1 个 sync_id。
        stage_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((2 * D, D)), depth=1
        )
        operands = _ReshapedRingBuffer(stage_l1, make_layout((C, OPERAND_PLANES * D)))
        prep = _Preprocess(part, g.dtype, beta.dtype, operands)
        cube = _Matmul()
        # Staged 由 Cube 直接预取原始 K，与 Vector 准备两块加权操作数并行。
        key_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((C, D)))
        caches = _Caches(part)
        for task in range(task_count):
            sequence, origin, _, chunks, length, head, phase = (
                grad._metadata._task_info(metadata, sequence_lengths, task)
            )
            batch = 0
            if padded:
                batch, origin = sequence, 0
            stop = origin + length
            # 独立重算按展平的 chunk 轮转，不受反向 GQA 归属限制。
            first = (block + cores - phase % cores) % cores
            full_chunks = length // C
            prep.sequence_length = length
            prep.has_dt_bias = has_bias != 0
            prep.use_gate_in_kernel = fused_gate
            prep.has_lower_bound = softplus == 0
            cube.saved_w = w[batch, head, origin:stop, None]
            cube.saved_u = u[batch, head, origin:stop, None]
            # 无归属或空任务不能覆盖仍存活 head 的参数。
            if fused_gate and first < chunks:
                prep.load_head(a_log, bias, head)
            for chunk in range(first, chunks, cores):
                rows = min(C, length - chunk * C)
                key = k[batch, head // heads_per_key_head, origin:stop, None]
                key_tile = tile_slice(key, (C, D), (chunk, 0))
                mem_copy(key_l1[:rows, None], key_tile[:rows, None])
                slot = ((chunk - first) // cores) % _GATE_BATCH
                if chunk + (_GATE_BATCH - 1 - slot) * cores < full_chunks:
                    if slot == 0:
                        prep.prepare_group(
                            g[batch, head, origin:stop, None],
                            chunk,
                            cores,
                            bound,
                            _GATE_BATCH,
                        )
                    prep.prepare_group_item(
                        key,
                        v[batch, head, origin:stop, None],
                        beta[batch, head, origin:stop, None],
                        chunk,
                        slot,
                    )
                else:
                    prep.prepare(
                        key,
                        v[batch, head, origin:stop, None],
                        g[batch, head, origin:stop, None],
                        beta[batch, head, origin:stop, None],
                        chunk,
                        bound,
                    )
                if part == 0:
                    mem_copy(
                        tile_slice(
                            gamma[batch, head, origin:stop, None], (C, 1), (chunk, 0)
                        )[:rows, None],
                        prep.ub_g_cumsum[:rows, :1],
                        options=copy_options(l2_cache_ctl=4),
                    )
                prep.prepare_recurrent_operands()
                cube.chunk_idx, cube.valid_rows = chunk, rows
                cube.compute_aqk(
                    prep,
                    q[batch, head // heads_per_key_head, origin:stop, None],
                    key_l1,
                    aqk[batch, head, origin:stop, None],
                    scale,
                    part,
                )
                prep.acquire_recurrent_operands()
                cube.load_inverse(
                    inverse[
                        batch,
                        head,
                        origin + chunk * C : origin + chunk * C + rows,
                        None,
                    ],
                    rows,
                )
                cube.compute_w_and_u(prep)
        if padded:
            for task in range(block, task_count, cores):
                sequence, _, _, _, length, head, _ = grad._metadata._task_info(
                    metadata, sequence_lengths, task
                )
                _clear_padded_caches(
                    w,
                    u,
                    v_new,
                    gamma,
                    sequence,
                    head,
                    length,
                    v.shape[2],
                    part,
                    caches.ub_cast_bf16,
                    prep.ub_g_cumsum,
                )
        # 阶段 1 只发布 GM 缓存；rewind 会将 L1 分配游标归零，须先占住存活的 stage_l1（64 KiB）前缀，
        # 防止阶段 2 的 w_l1 / kg_l1 与 stage_l1 发生物理地址重叠。
        grad._sync_cube_vector_handoff(1, grid=True)
        Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((2 * D, D)))
        operands = stage_l1
        result = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((D, D)), depth=1)
        resources = _StagedState(D, operands, result)
        if grad._metadata._staged_reverse_is_unsplit(task_count, cores):
            _recompute_staged_states(
                w,
                u,
                k,
                gamma,
                states,
                v_new,
                initial_state,
                metadata,
                sequence_lengths,
                padded,
                has_initial_state,
                task_count,
                D,
                operands,
                result,
                resources,
            )
        else:
            _recompute_staged_states(
                w,
                u,
                k,
                gamma,
                states,
                v_new,
                initial_state,
                metadata,
                sequence_lengths,
                padded,
                has_initial_state,
                task_count,
                grad._metadata.STAGED_SPLIT_VALUE_ROWS,
                operands,
                result,
                resources,
            )
